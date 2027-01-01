//! Document-backed inspection, state mutation, dynamic file/row feeds, and
//! observation wrappers over [`crate::observe`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::{Event, SourcePlace};
use entelechy_graph::{EvaluateError, Report};
use entelechy_kernel::{Context, Handle, KernelId};

use super::{Backing, Session, no_scene};
use crate::{SessionError, Traced, observe};

impl Session {
    /// The declarations `kernel` shares with its document's other Kernels,
    /// as that document writes them (its `struct`s, `type`s and `fn`s),
    /// and the document; none for a Kernel no document publishes.
    pub fn shared_with(&self, kernel: &KernelId) -> Option<(PathBuf, String)> {
        use entelechy_language::StatementKind;
        let path = self
            .world
            .backing
            .docs()
            .kernels
            .owner(kernel)?
            .to_path_buf();
        let text = self.store().read_text(&path).ok()?;
        let outline = entelechy_language::outline(&text).ok()?;
        let shared: Vec<&str> = outline
            .statements
            .iter()
            .filter(|s| {
                matches!(
                    s.kind,
                    StatementKind::Struct | StatementKind::Type | StatementKind::Fn
                )
            })
            .filter_map(|s| text.get(s.range.clone()))
            .collect();
        Some((path, shared.join("\n\n")))
    }

    /// Why `node`'s `port` has no value to read: not a node, placed as
    /// several, folded into its reader, or not run since it was placed.
    pub fn why_no_value(&self, node: &entelechy_graph::NodeId, port: &str) -> String {
        let (node, port) = self.producer(node, port);
        observe::why_no_value(
            self.graph(),
            &self.world.evaluator,
            self.failing.as_deref(),
            &node,
            &port,
        )
    }

    pub(super) fn place_by_rows(&mut self) {
        let resized = match &mut self.world.backing {
            Backing::Documents(docs) => std::mem::take(&mut docs.resized),
            Backing::Bundled(_) => false,
        };
        if resized {
            let said = self.sync_apart(false);
            self.world.backing.docs_mut().later.extend(said);
        }
    }

    pub(super) fn follow_rows(&mut self) {
        let rows = match &self.world.backing {
            Backing::Documents(docs) => {
                if !self.scene_waiting()
                    && docs
                        .scene
                        .graph()
                        .is_none_or(|graph| graph.times_rows.is_empty())
                {
                    return;
                }
                docs.scene.times_rows()
            }
            Backing::Bundled(_) => return,
        };
        for (row, held) in rows {
            let source = entelechy_graph::NodeId(row.source.0.as_str().into());
            let read = match self.cached(&source, &row.source.1) {
                None => Ok(0),
                Some(handle) => self.row_count(handle, row.row),
            };
            let docs = self.world.backing.docs_mut();
            match read {
                Ok(count) if count == held => {}
                Ok(count) => {
                    docs.scene.set_count(&row.node, count);
                    docs.resized = true;
                }
                Err(why) => {
                    let said = format!(
                        "`{}`'s `times = value({}.{}, {})`: {why}",
                        row.node, row.source.0, row.source.1, row.row
                    );
                    let event = Event::SceneRejected(crate::Diagnostic::new(said));
                    if !docs.later.contains(&event) {
                        docs.later.push(event);
                    }
                }
            }
        }
    }

    fn row_count(&mut self, handle: Handle, row: u32) -> Result<u32, String> {
        let count = self
            .runtime
            .host()
            .domain(handle)
            .map_err(|error| error.to_string())?
            .count();
        if row as usize >= count {
            return Err(format!("it has {count} element(s)"));
        }
        let whole = self
            .runtime
            .host()
            .schema(handle)
            .map_err(|error| error.to_string())?
            .scalars()
            .first()
            .is_some_and(|scalar| *scalar == entelechy_kernel::Scalar::Int);
        if !whole {
            return Err("a count is an `Int`".into());
        }
        self.runtime
            .materialize(handle)
            .map_err(|error| error.to_string())?;
        let word = self
            .runtime
            .host()
            .element(handle, row)
            .map_err(|error| error.to_string())?[0];
        u32::try_from(word as i32).map_err(|_| format!("it holds {}, less than 0", word as i32))
    }

    pub(super) fn write_confirmed(&mut self) {
        let writes = match &self.world.backing {
            Backing::Documents(docs) => {
                if docs.scene.files().writes.is_empty() {
                    return;
                }
                docs.scene.files().writes.clone()
            }
            Backing::Bundled(_) => return,
        };
        let named: Vec<(String, Result<Vec<String>, String>)> = writes
            .iter()
            .filter(|write| {
                entelechy_formats::table::is_table(&entelechy_formats::extension(&write.path))
            })
            .map(|write| {
                let output = entelechy_graph::NodeId(write.output.clone().into());
                (write.output.clone(), self.element_names(&output, "result"))
            })
            .collect();
        let names = |output: &str| {
            named.iter().find(|(name, _)| name == output).map_or_else(
                || Err(format!("no output `{output}`")),
                |(_, names)| names.clone(),
            )
        };
        let docs = self.world.backing.docs_mut();
        let store = Arc::clone(docs.scene.store());
        docs.writes.after(
            store.as_ref(),
            &writes,
            self.world.evaluator.confirmed(),
            &mut self.runtime,
            &names,
        );
    }

    /// Evaluates only what `demand` needs; see
    /// [`entelechy_graph::Evaluator::evaluate_for`].
    pub fn evaluate_for(
        &mut self,
        context: &Context,
        demand: &BTreeSet<entelechy_graph::NodeId>,
    ) -> Result<Report, EvaluateError> {
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.before_tick(context.time, true);
        let mut demand = demand.clone();
        demand.extend(self.fed_sources());
        demand.extend(self.written_sources());
        let demand = &demand;
        self.last_context = *context;
        let graph = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(no_scene)?;
        let (graph, merged_externals) = self.apply_port_overrides(graph);
        let handles = merged_externals
            .as_ref()
            .unwrap_or_else(|| self.world.backing.handles());
        let report = self
            .world
            .evaluator
            .evaluate_for(
                &graph,
                &mut self.runtime,
                handles,
                context,
                self.world.backing.params(),
                demand,
            )
            .map_err(|error| self.with_refusal(error));
        self.failing = report.as_ref().err().map(|error| self.told(error));
        let report = report?;
        self.after_tick_committed();
        self.written_after(&report);
        self.follow_rows();
        self.last_report = Some(report.clone());
        Ok(report)
    }

    /// Replaces the committed state of `node.port` with `words`; see
    /// [`entelechy_graph::Evaluator::write`].
    pub fn write(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        words: Vec<u32>,
    ) -> Result<(), EvaluateError> {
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
        self.world
            .evaluator
            .write(&graph, &mut self.runtime, node, port, words)?;
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.changed(
                crate::Change::Written {
                    node: node.to_string(),
                    port: port.to_owned(),
                },
                docs.origin.clone(),
            );
        }
        Ok(())
    }

    /// Forgets the committed state of the state port `node.port` alone;
    /// its `<~` readers restart on the next evaluation.
    pub fn reset_port(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<(), EvaluateError> {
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
        self.world
            .evaluator
            .reset_port(&graph, &mut self.runtime, node, port)?;
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.changed(
                crate::Change::ResetPort {
                    node: node.to_string(),
                    port: port.to_owned(),
                },
                docs.origin.clone(),
            );
        }
        Ok(())
    }

    /// Returns structured UI/tool metadata parsed from the Kernel's `@tool`,
    /// `@param`, `@color`, `@range`, and `enum` declarations.
    pub fn kernel_ui_meta(&self, id: &entelechy_kernel::KernelId) -> crate::KernelUiMeta {
        let Some(version) = self.runtime.kernel(id) else {
            return crate::KernelUiMeta::default();
        };
        let kernel = match &self.world.backing {
            Backing::Documents(docs) => docs
                .kernels
                .ast(id, version.source())
                .cloned()
                .or_else(|| {
                    docs.scene
                        .resolve_source_with_owner(version.source(), docs.kernels.owner(id))
                        .ok()
                })
                .or_else(|| {
                    entelechy_language::parse_document(version.source())
                        .ok()
                        .and_then(|mut d| d.kernels.pop())
                }),
            Backing::Bundled(_) => entelechy_language::parse_document(version.source())
                .ok()
                .and_then(|mut d| d.kernels.pop()),
        };
        let mut meta = kernel
            .as_ref()
            .map(extract_kernel_ui_meta)
            .unwrap_or_default();
        if let Some(module) = version.module() {
            for param in &module.manifest.params {
                if let entelechy_ir::Type::Struct(sid) = param.ty
                    && let Some(def) = module.structs.get(sid as usize)
                    && def.element.is_none()
                    && !def.fields.is_empty()
                {
                    let entry = meta.params.entry(param.name.clone()).or_default();
                    if entry.struct_name.is_none() {
                        entry.struct_name = Some(def.name.clone());
                    }
                    if entry.struct_fields.is_empty() {
                        entry.struct_fields = def.fields.iter().map(|f| f.name.clone()).collect();
                    }
                }
            }
        }
        meta
    }

    pub(super) fn feed_field_nodes(&mut self) {
        let count = match &self.world.backing {
            Backing::Documents(docs) => docs.scene.files().field_nodes.len(),
            Backing::Bundled(_) => return,
        };
        for idx in 0..count {
            let handle = match &self.world.backing.docs().scene.files().field_nodes[idx].paths {
                entelechy_graph::Source::Node { node, port } => self.cached(node, port),
                entelechy_graph::Source::External(name) => self
                    .world
                    .backing
                    .docs()
                    .inputs
                    .handles()
                    .get(name)
                    .copied(),
            };
            let Some(handle) = handle else {
                continue;
            };
            let docs = self.world.backing.docs();
            let node = &docs.scene.files().field_nodes[idx];
            if docs.inputs.field_node_saw(node, handle) {
                continue;
            }
            let node = node.clone();
            let store = Arc::clone(docs.scene.store());
            let reads = Arc::clone(&docs.reads);
            let readable =
                |path: &Path| entelechy_documents::reads::lock(&reads).check(store.as_ref(), path);
            let paths = self
                .runtime
                .materialize(handle)
                .map_err(|e| e.to_string())
                .and_then(|()| self.runtime.host().data(handle).map_err(|e| e.to_string()))
                .and_then(|data| {
                    if data.schema().scalars() == [entelechy_kernel::Scalar::Int] {
                        entelechy_documents::inputs::paths_spelled(data.storage())
                    } else {
                        Err(
                            "its `paths` are a `Rows<Int>` of each path's bytes, ended by a 0"
                                .to_owned(),
                        )
                    }
                });
            let docs = self.world.backing.docs_mut();
            docs.inputs.give_field_paths(
                store.as_ref(),
                &readable,
                &node,
                handle,
                paths,
                &mut self.runtime,
            );
        }
    }

    pub(super) fn feed_file_nodes(&mut self) {
        let count = match &self.world.backing {
            Backing::Documents(docs) => docs.scene.files().file_nodes.len(),
            Backing::Bundled(_) => return,
        };
        for idx in 0..count {
            let handle = match &self.world.backing.docs().scene.files().file_nodes[idx].paths {
                entelechy_graph::Source::Node { node, port } => self.cached(node, port),
                entelechy_graph::Source::External(name) => self
                    .world
                    .backing
                    .docs()
                    .inputs
                    .handles()
                    .get(name)
                    .copied(),
            };
            let Some(handle) = handle else {
                continue;
            };
            let docs = self.world.backing.docs();
            let node = &docs.scene.files().file_nodes[idx];
            if docs.inputs.file_node_saw(node, handle) {
                continue;
            }
            let node = node.clone();
            let store = Arc::clone(docs.scene.store());
            let reads = Arc::clone(&docs.reads);
            let readable =
                |path: &Path| entelechy_documents::reads::lock(&reads).check(store.as_ref(), path);
            let paths = self
                .runtime
                .materialize(handle)
                .map_err(|e| e.to_string())
                .and_then(|()| self.runtime.host().data(handle).map_err(|e| e.to_string()))
                .and_then(|data| {
                    if data.schema().scalars() == [entelechy_kernel::Scalar::Int] {
                        entelechy_documents::inputs::paths_spelled(data.storage())
                    } else {
                        Err(
                            "its `paths` are a `Rows<Int>` of each path's bytes, ended by a 0"
                                .to_owned(),
                        )
                    }
                });
            let docs = self.world.backing.docs_mut();
            docs.inputs.give_paths(
                store.as_ref(),
                &readable,
                &node,
                handle,
                paths,
                self.runtime.host_mut(),
            );
        }
    }

    pub(super) fn feed_document_fonts(&mut self) {
        let count = match &self.world.backing {
            Backing::Documents(docs) => docs.scene.files().fonts.len(),
            Backing::Bundled(_) => return,
        };
        for idx in 0..count {
            let handle = match &self.world.backing.docs().scene.files().fonts[idx].codes {
                entelechy_graph::Source::Node { node, port } => self.cached(node, port),
                entelechy_graph::Source::External(name) => self
                    .world
                    .backing
                    .docs()
                    .inputs
                    .handles()
                    .get(name)
                    .copied(),
            };
            let Some(handle) = handle else {
                continue;
            };
            let docs = self.world.backing.docs();
            let font = &docs.scene.files().fonts[idx];
            if docs.inputs.font_saw(font, handle) {
                continue;
            }
            let font = font.clone();
            let codes = self
                .runtime
                .materialize(handle)
                .map_err(|e| e.to_string())
                .and_then(|()| self.runtime.host().data(handle).map_err(|e| e.to_string()))
                .and_then(|data| {
                    if data.schema().scalars() == [entelechy_kernel::Scalar::Int] {
                        Ok(data.storage().iter().map(|&w| w as i32).collect())
                    } else {
                        Err("its `codes` are a `Rows<Int>` of characters".to_owned())
                    }
                });
            let docs = self.world.backing.docs_mut();
            docs.inputs
                .give_codes(&font, handle, codes, self.runtime.host_mut());
        }
    }

    /// Encodes an evaluated, pinned node's output in the format `path`'s
    /// extension names, without writing to disk.
    pub fn encode_node(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        path: &Path,
    ) -> Result<Vec<u8>, String> {
        self.confirm().map_err(|error| error.to_string())?;
        self.warm(node, port).map_err(|error| self.told(&error))?;
        let (producer, out) = self.producer(node, port);
        if self.world.evaluator.cached(&producer, &out).is_none() {
            return Err(self.why_no_value(node, port));
        }
        let docs = self.world.backing.docs();
        observe::encode(
            docs.scene.graph(),
            &self.world.evaluator,
            &mut self.runtime,
            node,
            port,
            path,
        )
    }

    /// Writes an evaluated, pinned node's output as a file: `.field` for
    /// any Field, `.png`/`.ppm` for pixels (a `Grid<Float>` as gray),
    /// `.pgm` for a `Grid<Float>`, `.wav` at 48 kHz for rows of one or two
    /// floats, `.mid` for rows of notes, `.csv`/`.json` for rows as the
    /// data table a scene's input reads, a column for each number of the
    /// element the node's Kernel declares. Only where
    /// [`Session::allowed_write`] allows, whoever asks.
    pub fn save(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        path: &Path,
    ) -> Result<(), String> {
        let path = self.allowed_write(path)?;
        self.confirm().map_err(|error| error.to_string())?;
        self.warm(node, port).map_err(|error| self.told(&error))?;
        let (producer, out) = self.producer(node, port);
        if self.world.evaluator.cached(&producer, &out).is_none() {
            return Err(self.why_no_value(node, port));
        }
        let docs = self.world.backing.docs();
        observe::save(
            docs.scene.store().as_ref(),
            docs.scene.graph(),
            &self.world.evaluator,
            &mut self.runtime,
            node,
            port,
            &path,
        )
    }

    /// How many elements a node's output holds.
    pub fn element_count(
        &self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<usize, String> {
        let (node, port) = self.producer(node, port);
        observe::element_count(&self.world.evaluator, &self.runtime, &node, &port)
    }

    /// Runs one element of `node`'s Kernel on the interpreter and returns
    /// every binding: element `at` of a map, step `at[0]` of a scan. What
    /// the node reads is evaluated first under `context` with its sources
    /// pinned, the node itself not run, so a node that fails is traced up
    /// to its failure. The trace commits nothing and removes the pins it
    /// added.
    pub fn trace(
        &mut self,
        node: &entelechy_graph::NodeId,
        at: [u32; 3],
        context: &Context,
    ) -> Result<Traced, String> {
        let (target, version) = observe::trace_target(self.graph(), &self.runtime, node)?;
        let pinned: Vec<entelechy_graph::NodeId> = observe::trace_sources(&target)
            .into_iter()
            .filter(|source| !self.world.evaluator.pins().contains(source))
            .collect();
        for source in &pinned {
            self.world.evaluator.pin(source.clone());
        }
        if let Backing::Documents(docs) = &mut self.world.backing {
            let store = Arc::clone(docs.scene.store());
            docs.inputs
                .select_frames(store.as_ref(), self.runtime.host_mut(), context.time);
        }
        self.hold_progress();
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.repin();
        let readers = BTreeSet::from([target.id.clone()]);
        let tried = match self.world.backing.shared_graph().cloned() {
            Some(graph) => self.world.evaluator.evaluate_trial_reading(
                &graph,
                &mut self.runtime,
                self.world.backing.handles(),
                context,
                self.world.backing.params(),
                &readers,
            ),
            None => Err(no_scene()),
        };
        let written = match &self.world.backing {
            Backing::Documents(docs) => docs
                .kernels
                .unoptimized(&target.kernel, version.source())
                .or_else(|| {
                    let kernel = docs
                        .scene
                        .resolve_source_with_owner(
                            version.source(),
                            docs.kernels.owner(&target.kernel),
                        )
                        .ok()?;
                    entelechy_documents::kernels::Written::compiled(&kernel, &target.kernel, None)
                }),
            Backing::Bundled(_) => None,
        };
        let traced = tried.map_err(|error| error.to_string()).and_then(|_| {
            let graph = self
                .world
                .backing
                .shared_graph()
                .ok_or("no scene is loaded")?;
            observe::trace_element(
                graph,
                &self.world.evaluator,
                &mut self.runtime,
                self.world.backing.handles(),
                self.world.backing.params(),
                written.as_ref().map(|written| written.module()),
                (&target, &version),
                context,
                at,
            )
        });
        for source in pinned {
            self.world.evaluator.unpin(&source);
        }
        self.repin_at = None;
        traced.map(|(trace, module)| Traced {
            place: trace
                .fault
                .as_ref()
                .zip(written.as_ref())
                .and_then(|(fault, written)| {
                    written.place_of(fault.function.as_deref(), fault.value?)
                }),
            trace,
            module,
            kernel: target.kernel.clone(),
        })
    }

    /// Where in its source an evaluation's failure at one element is
    /// written, found by tracing that element again; `None` for any other
    /// failure, or when the trace does not fail there (a group of fused
    /// nodes failing in one it absorbed) or no document owns the Kernel.
    pub fn failure_place(
        &mut self,
        error: &EvaluateError,
        context: &Context,
    ) -> Option<SourcePlace> {
        let EvaluateError::Execution { node, error } = error else {
            return None;
        };
        let (x, y) = match error {
            entelechy_kernel::ExecutionError::Arithmetic { x, y, .. }
            | entelechy_kernel::ExecutionError::Exhausted { x, y, .. } => (*x, *y),
            _ => return None,
        };
        let fused = self.world.evaluator.fused_parts(node);
        fused
            .iter()
            .chain(std::iter::once(node))
            .find_map(|traced| self.trace(traced, [x, y, 0], context).ok()?.place)
    }

    /// Traces the exact element that caused `error`, returning `(node_name, Traced)`
    /// with local bindings, calls, and fault source place when available.
    pub fn failure_trace(
        &mut self,
        error: &EvaluateError,
        context: &Context,
    ) -> Option<(String, Traced)> {
        let EvaluateError::Execution { node, error } = error else {
            return None;
        };
        let (x, y) = match error {
            entelechy_kernel::ExecutionError::Arithmetic { x, y, .. }
            | entelechy_kernel::ExecutionError::Exhausted { x, y, .. } => (*x, *y),
            _ => return None,
        };
        let fused = self.world.evaluator.fused_parts(node);
        for candidate in fused.iter().chain(std::iter::once(node)) {
            if let Ok(traced) = self.trace(candidate, [x, y, 0], context)
                && traced.trace.fault.is_some()
            {
                return Some((candidate.to_string(), traced));
            }
        }
        None
    }

    /// One element field of a node's output: its type and words. Named
    /// `node.port[index].field.field` ([`crate::observe::parse_target_index`]).
    pub fn element_field_at(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        index: crate::ElementIndex,
        path: &[String],
    ) -> Result<(entelechy_ir::Type, Vec<u32>), String> {
        let (node, port) = self.producer(node, port);
        observe::element_field_at(
            self.world.backing.graph(),
            &self.world.evaluator,
            &mut self.runtime,
            (&node, &port),
            index,
            path,
        )
    }

    /// One element field of a node's output: its type and words. Named
    /// `node.port[index].field.field` ([`crate::observe::parse_target`]).
    pub fn element_field(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        index: u32,
        path: &[String],
    ) -> Result<(entelechy_ir::Type, Vec<u32>), String> {
        self.element_field_at(node, port, crate::ElementIndex::Flat(index), path)
    }

    /// The name of each number in an element of what `node.port` names,
    /// in the order a read gives them: `hp`, `pos.x`; one number alone
    /// is `""`.
    pub fn element_names(
        &self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<Vec<String>, String> {
        let (node, port) = self.producer(node, port);
        observe::element_names(self.world.backing.graph(), &self.runtime, (&node, &port))
    }

    /// The fields of the struct `path` names in `node.port`'s element, in
    /// order; none for a value that is not a struct.
    pub fn element_fields(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        path: &[String],
    ) -> Result<Vec<String>, String> {
        let (node, port) = self.producer(node, port);
        observe::element_fields(
            self.world.backing.graph(),
            &self.runtime,
            (&node, &port),
            path,
        )
    }

    /// The names of the scene inputs currently loaded on this session, sorted.
    pub fn input_names(&self) -> Vec<String> {
        self.world.backing.handles().keys().cloned().collect()
    }

    fn loaded_input(&self, name: &str) -> Result<Handle, String> {
        if let Some(handle) = self.world.backing.handles().get(name).copied() {
            return Ok(handle);
        }
        let known = self.input_names();
        let near = entelechy_language::nearest(name, known.iter().map(String::as_str));
        Err(format!(
            "`{name}` is not a loaded input of this scene{}",
            entelechy_language::suggestion(near)
        ))
    }

    /// Encodes a loaded scene input into the format `path`'s extension names,
    /// without writing to disk.
    pub fn encode_input(&mut self, name: &str, path: &Path) -> Result<Vec<u8>, String> {
        let handle = self.loaded_input(name)?;
        observe::encode_input(
            self.world.backing.graph(),
            &mut self.runtime,
            handle,
            name,
            path,
        )
    }

    /// How many elements a loaded scene input holds.
    pub fn input_element_count(&self, name: &str) -> Result<usize, String> {
        let handle = self.loaded_input(name)?;
        observe::input_element_count(&self.runtime, handle)
    }

    /// One element field of a loaded scene input: its type and words.
    pub fn input_element_field_at(
        &mut self,
        name: &str,
        index: crate::ElementIndex,
        path: &[String],
    ) -> Result<(entelechy_ir::Type, Vec<u32>), String> {
        let handle = self.loaded_input(name)?;
        observe::input_element_field_at(
            self.world.backing.graph(),
            &mut self.runtime,
            handle,
            name,
            index,
            path,
        )
    }

    /// The fields of the struct `path` names in a loaded scene input's element,
    /// in order; none for a value that is not a struct.
    pub fn input_element_fields(&self, name: &str, path: &[String]) -> Result<Vec<String>, String> {
        let handle = self.loaded_input(name)?;
        observe::input_element_fields(
            self.world.backing.graph(),
            &self.runtime,
            handle,
            name,
            path,
        )
    }

    /// The name of each number in an element of a loaded scene input, in the
    /// order a read gives them; one number alone is `""`.
    pub fn input_element_names(&self, name: &str) -> Result<Vec<String>, String> {
        let handle = self.loaded_input(name)?;
        observe::input_element_names(self.world.backing.graph(), &self.runtime, handle, name)
    }

    /// Writes a Field to a file in the format its extension names, as
    /// [`Session::save`] does, but for a data table, whose columns only a
    /// node's Kernel names. Only where [`Session::allowed_write`] allows,
    /// whoever asks.
    pub fn export(&mut self, handle: Handle, path: &Path) -> Result<(), SessionError> {
        let path = self.allowed_write(path).map_err(SessionError::Observe)?;
        let store = Arc::clone(self.world.backing.docs().scene.store());
        observe::write(store.as_ref(), &mut self.runtime, handle, &path, None).map_err(|why| {
            match why {
                observe::Written::Io(path, e) => SessionError::Io(path, e),
                observe::Written::Observe(why) => SessionError::Observe(why),
                other => SessionError::Unwritable(path.clone(), other.to_string()),
            }
        })
    }

    /// Reads one pixel of a cached image, materializing it if needed.
    pub fn read_pixel(
        &mut self,
        image: Handle,
        x: u32,
        y: u32,
    ) -> Result<entelechy_kernel::Pixel, SessionError> {
        observe::read_pixel(&mut self.runtime, image, x, y)
    }

    /// Searches available packages, Kernels, and preset graphs reachable from
    /// this session's store and scene directory without loading them.
    pub fn catalog(
        &self,
        query: &entelechy_documents::catalog::CatalogQuery,
    ) -> entelechy_documents::catalog::CatalogResult {
        entelechy_documents::catalog::query(self.store(), self.root().parent(), query)
    }

    /// Returns a thread-safe `(store, scene_dir)` handle for background
    /// Catalog indexing without blocking the UI thread, or `None` on bundled
    /// sessions without a document store.
    pub fn catalog_source(&self) -> Option<(Arc<dyn crate::Store>, Option<PathBuf>)> {
        let docs = self.world.backing.try_docs()?;
        Some((
            Arc::clone(docs.scene.store()),
            docs.scene.root().parent().map(Path::to_path_buf),
        ))
    }
}

fn ann_str(val: &entelechy_language::AnnotationValue) -> Option<String> {
    match val {
        entelechy_language::AnnotationValue::Str(s)
        | entelechy_language::AnnotationValue::Ident(s) => Some(s.clone()),
        _ => None,
    }
}

fn ann_num(val: &entelechy_language::AnnotationValue) -> Option<f64> {
    match val {
        entelechy_language::AnnotationValue::Int(i) => Some(*i as f64),
        entelechy_language::AnnotationValue::Float(f) => Some(*f),
        _ => None,
    }
}

fn extract_kernel_ui_meta(kernel: &entelechy_language::Kernel) -> crate::KernelUiMeta {
    let mut meta = crate::KernelUiMeta::default();
    for ann in &kernel.annotations {
        if ann.name.value.eq_ignore_ascii_case("internal")
            || ann.name.value.eq_ignore_ascii_case("hidden")
        {
            meta.is_internal = true;
        } else if ann.name.value.eq_ignore_ascii_case("domain") {
            if let Some(arg) = ann.args.first() {
                meta.default_domain = match &arg.value {
                    entelechy_language::AnnotationValue::Int(i) => Some(i.to_string()),
                    entelechy_language::AnnotationValue::Str(s)
                    | entelechy_language::AnnotationValue::Ident(s) => Some(s.clone()),
                    _ => None,
                };
            }
        } else if ann.name.value.eq_ignore_ascii_case("tool") {
            meta.is_tool = true;
            for arg in &ann.args {
                match arg.key.as_ref().map(|k| k.value.as_str()) {
                    Some("category") | Some("cat") => meta.tool_category = ann_str(&arg.value),
                    Some("icon") => meta.tool_icon = ann_str(&arg.value),
                    None if meta.tool_category.is_none() => {
                        meta.tool_category = ann_str(&arg.value);
                    }
                    _ => {}
                }
            }
        }
    }

    for inp in &kernel.inputs {
        for ann in &inp.annotations {
            let aname = ann.name.value.to_ascii_lowercase();
            let target_param =
                ann.args
                    .iter()
                    .find_map(|arg| match arg.key.as_ref().map(|k| k.value.as_str()) {
                        Some("param") | Some("target") | None => ann_str(&arg.value),
                        _ => None,
                    });
            match aname.as_str() {
                "palette" | "swatches" => {
                    let param = target_param.unwrap_or_else(|| "color_idx".to_owned());
                    meta.palette_input = Some((inp.name.value.clone(), param));
                }
                "toolbox" | "tools" => {
                    let param = target_param.unwrap_or_else(|| "tool_slot".to_owned());
                    meta.toolbox_input = Some((inp.name.value.clone(), param));
                }
                _ => {}
            }
        }
    }

    let mut enum_map: std::collections::BTreeMap<&str, Vec<(String, i32)>> =
        std::collections::BTreeMap::new();
    for ty_alias in &kernel.types {
        if let Some(vars) = ty_alias.variants() {
            enum_map.insert(
                ty_alias.name.value.as_str(),
                vars.into_iter().map(|(n, v)| (n.to_owned(), v)).collect(),
            );
        }
    }

    for param in &kernel.params {
        let mut pmeta = crate::ParamUiMeta::default();
        if let Some(vars) = enum_map.get(param.ty.value.as_str()) {
            pmeta.enum_variants = vars.clone();
        }
        for ann in &param.annotations {
            let aname = ann.name.value.to_ascii_lowercase();
            match aname.as_str() {
                "color" => {
                    pmeta.widget = Some("color".to_owned());
                }
                "range" => {
                    let mut pos = ann.args.iter().filter(|a| a.key.is_none());
                    if let Some(a0) = pos.next().and_then(|a| ann_num(&a.value)) {
                        pmeta.min = Some(a0);
                    }
                    if let Some(a1) = pos.next().and_then(|a| ann_num(&a.value)) {
                        pmeta.max = Some(a1);
                    }
                    if let Some(a2) = pos.next().and_then(|a| ann_num(&a.value)) {
                        pmeta.step = Some(a2);
                    }
                    for arg in &ann.args {
                        match arg.key.as_ref().map(|k| k.value.as_str()) {
                            Some("min") => pmeta.min = ann_num(&arg.value),
                            Some("max") => pmeta.max = ann_num(&arg.value),
                            Some("step") => pmeta.step = ann_num(&arg.value),
                            _ => {}
                        }
                    }
                }
                "group" => {
                    if let Some(g) = ann.args.first().and_then(|a| ann_str(&a.value)) {
                        pmeta.group = Some(g);
                    }
                }
                "handle" | "gizmo" => {
                    for arg in &ann.args {
                        match arg.key.as_ref().map(|k| k.value.as_str()) {
                            Some("kind") | Some("type") => pmeta.handle = ann_str(&arg.value),
                            Some("at") | Some("origin") | Some("anchor") => {
                                pmeta.handle_anchor = ann_str(&arg.value);
                            }
                            None if pmeta.handle.is_none() => {
                                pmeta.handle = ann_str(&arg.value);
                            }
                            _ => {}
                        }
                    }
                }
                "param" | "ui" | "tool" => {
                    for arg in &ann.args {
                        match arg.key.as_ref().map(|k| k.value.as_str()) {
                            Some("widget") | Some("ui") => pmeta.widget = ann_str(&arg.value),
                            Some("icon") => pmeta.icon = ann_str(&arg.value),
                            Some("group") => pmeta.group = ann_str(&arg.value),
                            Some("min") => pmeta.min = ann_num(&arg.value),
                            Some("max") => pmeta.max = ann_num(&arg.value),
                            Some("step") => pmeta.step = ann_num(&arg.value),
                            Some("options") | Some("choices") | Some("labels") => {
                                if let Some(raw) = ann_str(&arg.value) {
                                    let parsed = parse_param_options(&raw);
                                    if !parsed.is_empty() {
                                        pmeta.enum_variants = parsed;
                                    }
                                }
                            }
                            None if pmeta.widget.is_none() => {
                                pmeta.widget = ann_str(&arg.value);
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        let has_any = pmeta.widget.is_some()
            || pmeta.handle.is_some()
            || pmeta.handle_anchor.is_some()
            || pmeta.icon.is_some()
            || pmeta.group.is_some()
            || pmeta.min.is_some()
            || pmeta.max.is_some()
            || pmeta.step.is_some()
            || !pmeta.enum_variants.is_empty();
        if has_any {
            meta.params.insert(param.name.value.clone(), pmeta);
        }
    }
    meta
}

/// Parses declarative `@param(options = "auto=-1,idle=0,smile=1")` or
/// `"low,medium,high"` option strings into `(label, int_value)` pairs.
fn parse_param_options(raw: &str) -> Vec<(String, i32)> {
    let mut out = Vec::new();
    let mut next_val = 0i32;
    for part in raw.split([',', '|', ';']) {
        let entry = part.trim();
        if entry.is_empty() {
            continue;
        }
        if let Some((label, val_str)) = entry.split_once('=').or_else(|| entry.split_once(':')) {
            let label = label.trim();
            if !label.is_empty()
                && let Ok(v) = val_str.trim().parse::<i32>()
            {
                out.push((label.to_owned(), v));
                next_val = v.saturating_add(1);
            }
        } else {
            out.push((entry.to_owned(), next_val));
            next_val = next_val.saturating_add(1);
        }
    }
    out
}
