//! Live Typed Field encoding, `.field` baking, declared data/field checks,
//! and one-click self-verified replay locking (`lock_replay`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::Event;

use super::project::{
    is_binary_asset_extension, is_code_document, is_field_file, project_path_within,
};
use super::{Backing, Session};
use crate::Limits;

impl Session {
    /// Whether `landed` is a declared scene-local text data input (e.g.
    /// `input pasted = bytes "recipe.txt"`, a `.csv`/`.json`/`.cad` input, or
    /// an organ's `editable_defaults`), never a binary asset.
    pub fn is_declared_text_input(&self, landed: &Path) -> bool {
        if is_code_document(landed) || is_binary_asset_extension(landed) {
            return false;
        }
        let docs = self.world.backing.docs();
        let store = self.store();
        let root = docs.scene.root();
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        if let Some(organ) = &docs.organ {
            for rel in &organ.editable_defaults {
                let cand = store.whole(&home.join(rel));
                let cand_canon = store.canonical(&cand).unwrap_or(cand);
                if cand_canon == landed {
                    return true;
                }
            }
        }
        for asset in &docs.scene.files().assets {
            let cand_canon = store
                .canonical(&asset.path)
                .unwrap_or_else(|_| store.whole(&asset.path));
            if cand_canon == landed {
                return true;
            }
            // Existing sibling `.csv`/`.json` lookup tables beside a declared
            // `.csv`/`.json` table input (referenced via `table:name` cells).
            let is_table_ext = |p: &Path| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("json")
                })
            };
            if is_table_ext(&cand_canon)
                && is_table_ext(landed)
                && cand_canon.parent() == landed.parent()
                && store.exists(landed)
            {
                return true;
            }
        }
        false
    }

    /// Whether `landed` is a declared scene-local binary Typed Field (`.field`) input.
    pub fn is_declared_field_input(&self, landed: &Path) -> bool {
        if !is_field_file(landed) {
            return false;
        }
        let docs = self.world.backing.docs();
        let store = self.store();
        for asset in &docs.scene.files().assets {
            if asset.bytes {
                continue;
            }
            let cand_canon = store
                .canonical(&asset.path)
                .unwrap_or_else(|_| store.whole(&asset.path));
            if cand_canon == landed {
                return true;
            }
        }
        false
    }

    /// Resolves `path` strictly inside the scene directory (outside package
    /// directories) as a `.field` Typed Field asset target.
    pub fn composable_field_path(&self, path: &Path) -> Result<PathBuf, String> {
        if !is_field_file(path) {
            return Err(format!(
                "`{}` is not a `.field` file: frozen Typed Field assets must use the `.field` extension",
                path.display()
            ));
        }
        let docs = self.world.backing.docs();
        let store = self.store();
        let dir = docs.scene.root().parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let package_dirs: Vec<PathBuf> = store
            .packages()
            .iter()
            .map(|p| store.canonical(p).unwrap_or_else(|_| store.whole(p)))
            .collect();
        project_path_within(store, dir, &home, &package_dirs, path)
    }

    /// Returns the default output port name of `node`: `"result"` when the
    /// Kernel declares one (or is unavailable), otherwise its first declared
    /// output port name (e.g. `"out"`, `"frame"`, `"state"`).
    pub fn primary_output_port(&self, node: &entelechy_graph::NodeId) -> String {
        if let Some(graph) = self.graph()
            && let Some(n) = graph.nodes.iter().find(|n| n.id == *node)
            && let Some(ver) = self.runtime.kernel(&n.kernel)
        {
            let ports = &ver.manifest().outputs;
            if ports.iter().any(|o| o.name == "result") {
                return "result".to_owned();
            }
            if let Some(first) = ports.first() {
                return first.name.clone();
            }
        }
        "result".to_owned()
    }

    /// Encodes a live Host Typed Field from a scene `input`, `output`, or
    /// `node[.port]` directly into canonical `.field` bytes without passing
    /// binary payloads through external text/LLM channels.
    pub fn encode_live_field(
        &mut self,
        node: Option<&str>,
        port: Option<&str>,
        output: Option<&str>,
        input: Option<&str>,
    ) -> Result<(Vec<u8>, String), String> {
        if self.graph().is_none() {
            return Err("no scene is loaded".to_owned());
        }
        let handle = if let Some(name) = input {
            self.external(name).ok_or_else(|| {
                let known = self.input_names();
                let near = entelechy_language::nearest(name, known.iter().map(String::as_str));
                format!(
                    "`{name}` is not a loaded input of this scene{}",
                    entelechy_language::suggestion(near)
                )
            })?
        } else if let Some(name) = output {
            if !self.has_evaluated {
                let ctx = self.last_context();
                self.evaluate(&ctx).map_err(|e| self.told(&e))?;
            } else if let Some((out_node, out_port)) = self.output_source(Some(name)) {
                self.warm(&out_node, &out_port).map_err(|e| self.told(&e))?;
            }
            self.output(Some(name)).map_err(|e| e.to_string())?
        } else if let Some(node_name) = node {
            let id = entelechy_graph::NodeId(node_name.to_owned().into());
            let resolved_port = port
                .map(str::to_owned)
                .unwrap_or_else(|| self.primary_output_port(&id));
            let port_name = resolved_port.as_str();
            let mut temp_pinned = false;
            if self.has_evaluated && self.world.evaluator.outputs_deferred() {
                self.warm(&id, port_name).map_err(|e| self.told(&e))?;
            }
            if self.cached(&id, port_name).is_none() {
                if !self.has_evaluated {
                    let ctx = self.last_context();
                    self.evaluate(&ctx).map_err(|e| self.told(&e))?;
                }
                if self.cached(&id, port_name).is_none() {
                    let _ = self.warm(&id, port_name);
                }
                if self.cached(&id, port_name).is_none()
                    && self
                        .graph()
                        .is_some_and(|g| g.nodes.iter().any(|n| n.id == id))
                {
                    if !self.pins.contains(&id) {
                        self.pin(id.clone());
                        temp_pinned = true;
                    }
                    let (producer, _) = self.producer(&id, port_name);
                    let refresh = BTreeSet::new();
                    let context = self.last_context;
                    let mat_res = {
                        let graph = self
                            .world
                            .backing
                            .graph()
                            .ok_or_else(|| "no scene is loaded".to_owned())?;
                        self.world.evaluator.materialize_for_reading(
                            graph,
                            &mut self.runtime,
                            self.world.backing.handles(),
                            &context,
                            self.world.backing.params(),
                            &producer,
                            &refresh,
                        )
                    };
                    if let Err(err) = mat_res {
                        if temp_pinned {
                            self.unpin(&id);
                        }
                        return Err(self.told(&err));
                    }
                }
            }
            let handle = match self.cached(&id, port_name) {
                Some(h) => h,
                None => {
                    if temp_pinned {
                        self.unpin(&id);
                    }
                    return Err(self.why_no_value(&id, port_name));
                }
            };
            let encoded = self.field(handle).map_err(|e| e.to_string()).map(|data| {
                let bytes = entelechy_formats::file::encode_data(data);
                let desc = format!(
                    "{} {} {} ({} B)",
                    data.domain().shape(),
                    data.domain().count(),
                    data.schema(),
                    bytes.len()
                );
                (bytes, desc)
            });
            if temp_pinned {
                self.unpin(&id);
            }
            return encoded;
        } else {
            return Err("specify `node`, `output`, or `input` to freeze a Typed Field".to_owned());
        };
        let data = self.field(handle).map_err(|e| e.to_string())?;
        let bytes = entelechy_formats::file::encode_data(data);
        let desc = format!(
            "{} {} {} ({} B)",
            data.domain().shape(),
            data.domain().count(),
            data.schema(),
            bytes.len()
        );
        Ok((bytes, desc))
    }

    /// Ensures `node.port` (including fused intermediate nodes) has a live
    /// cached [`Handle`] without committing `<~` state; returns whether `node`
    /// was temporarily pinned so the caller can [`Session::unpin`] after reading.
    pub fn materialize_node_for_read(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<bool, String> {
        if self.has_evaluated && self.world.evaluator.outputs_deferred() {
            self.warm(node, port).map_err(|e| self.told(&e))?;
        }
        if self.cached(node, port).is_some() {
            return Ok(false);
        }
        let _ = self.warm(node, port);
        if self.cached(node, port).is_some() {
            return Ok(false);
        }
        let temp_pinned = if !self.pins.contains(node) {
            self.pin(node.clone());
            true
        } else {
            false
        };
        let (producer, _) = self.producer(node, port);
        let refresh = BTreeSet::new();
        let context = self.last_context;
        let mat_res = {
            let graph = self
                .world
                .backing
                .graph()
                .ok_or_else(|| "no scene is loaded".to_owned())?;
            self.world.evaluator.materialize_for_reading(
                graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
                &refresh,
            )
        };
        if let Err(err) = mat_res {
            if temp_pinned {
                self.unpin(node);
            }
            return Err(self.told(&err));
        }
        Ok(temp_pinned)
    }

    /// Freezes a live node's Typed Field output directly into a scene-local
    /// `.field` file in the active store (disk or live CoW overlay). Hot-reloads
    /// immediately if `scene.esn` already declares it as an input.
    pub fn bake_field_to_path(
        &mut self,
        node: &str,
        port: Option<&str>,
        path: &Path,
    ) -> Result<(PathBuf, String, bool), String> {
        let target = self.composable_field_path(path)?;
        let (bytes, desc) = self.encode_live_field(Some(node), port, None, None)?;
        self.store()
            .write(&target, &bytes)
            .map_err(|e| format!("{}: {e}", target.display()))?;
        let declared = self.is_declared_field_input(&target);
        if declared {
            let _ = self.sync_settled();
        }
        Ok((target, desc, declared))
    }

    /// Snapshots the active scene, declared parameter overrides, and verified
    /// live outputs into a declarative regression test (`tests/<name>.replay`,
    /// defaulting to `tests/lock.replay`), self-verifies it on a clean shadow
    /// run, and writes it into the active universe's workspace store.
    pub fn lock_replay(&mut self, name: Option<&str>) -> Result<crate::ReplayLockResult, String> {
        let raw_name = name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("lock");
        let clean = raw_name.strip_suffix(".replay").unwrap_or(raw_name);
        if clean.is_empty()
            || !clean
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!(
                "invalid replay lock name `{raw_name}`: use letters, digits, `-`, or `_` (e.g. `:lock smoke`)"
            ));
        }

        if self.graph().is_none() {
            return Err("no scene is loaded to lock".into());
        }
        if self.multiverse.is_active() {
            self.sync_head_if_dirty()?;
            if let Some(head) = self.multiverse.head_branch.clone() {
                self.ensure_branch_isolated(&head)?;
            }
        }

        let (
            root,
            base_dir,
            root_file_name,
            library,
            store,
            overrides,
            params,
            grants,
            fusion,
            words,
        ) = match &self.world.backing {
            Backing::Documents(docs) => {
                let root = docs.scene.root().to_path_buf();
                let base_dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
                let root_file_name = root
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scene.esn".to_owned());
                (
                    root,
                    base_dir,
                    root_file_name,
                    docs.scene.library().map(Path::to_path_buf),
                    Arc::clone(docs.scene.store()),
                    docs.scene.overrides().clone(),
                    docs.scene.params().clone(),
                    *self.runtime.grants(),
                    self.fusion(),
                    self.runtime.host().budget_words(),
                )
            }
            Backing::Bundled(_) => {
                return Err(
                    "cannot write a `.replay` lock into a read-only bundled session".into(),
                );
            }
        };

        let (stateful, primary_producer) = {
            let graph = self
                .graph()
                .ok_or_else(|| "no scene is loaded".to_owned())?;
            let stateful = graph.nodes.iter().any(|n| {
                n.inputs
                    .values()
                    .any(|b| matches!(b, entelechy_graph::Binding::Previous { .. }))
            });
            let producer = graph.primary_output().and_then(|(_, src)| match src {
                entelechy_graph::Source::Node { node, port } => {
                    Some((node.0.to_string(), port.clone()))
                }
                entelechy_graph::Source::External(_) => None,
            });
            (stateful, producer)
        };

        let ([raw_w, raw_h], raw_scale) = self.window.unwrap_or(([320.0, 180.0], 1.0));
        let (win_w, win_h) = if raw_w > 0.0 && raw_h > 0.0 {
            if raw_w <= 320.0 && raw_h <= 180.0 {
                (raw_w.round().max(16.0), raw_h.round().max(16.0))
            } else {
                let s = (320.0 / raw_w).min(180.0 / raw_h);
                ((raw_w * s).round().max(16.0), (raw_h * s).round().max(16.0))
            }
        } else {
            (320.0, 180.0)
        };
        let win_scale = if raw_scale > 0.0 && raw_scale.is_finite() {
            raw_scale
        } else {
            1.0
        };

        let limits = Limits {
            words,
            ..Limits::default()
        };
        let built = Self::build("jit", limits, entelechy_gpu::Wait::blocking())
            .or_else(|_| Self::build("cpu", limits, entelechy_gpu::Wait::blocking()))?;
        let mut shadow =
            Self::open_in(Arc::clone(&store), &root, library.as_deref(), built.runtime);
        shadow.runtime.set_grants(grants);
        shadow.set_fusion(fusion);
        shadow.set_window(Some(([win_w, win_h], win_scale)));
        shadow.start_from_nothing_saved();
        if !overrides.inputs.is_empty() || !overrides.outputs.is_empty() {
            let _ = shadow.place(overrides);
        }
        let events = shadow.sync_settled();
        if shadow.graph().is_none() {
            let why = events
                .iter()
                .find_map(|e| match e {
                    Event::SceneRejected(d) => Some(d.to_string()),
                    Event::Rejected { path, error } => Some(format!("{}: {error}", path.display())),
                    _ => None,
                })
                .unwrap_or_else(|| "scene failed to compile in shadow replay lock".to_owned());
            return Err(why);
        }

        let mut applied_params = Vec::new();
        for (k, v) in &params {
            if shadow.set_param(k, v.clone()).is_ok() {
                applied_params.push((k.clone(), v.clone()));
            }
        }
        if !applied_params.is_empty() {
            let _ = shadow.sync_settled();
        }
        if let Some((node, port)) = &primary_producer {
            let prod = shadow
                .producer(&entelechy_graph::NodeId(node.clone().into()), port)
                .0;
            shadow.pin(prod);
        }

        let second_time = if stateful { 0.1 } else { 1.0 };
        let frame_times = [0.0_f64, second_time];
        let mut last_report = None;
        for &t in &frame_times {
            let ctx = entelechy_kernel::Context {
                time: t,
                rate: 0.0,
                queued: 0,
                input: entelechy_kernel::InputState::default(),
                window: [win_w, win_h],
                scale: win_scale,
            };
            last_report = Some(
                shadow
                    .evaluate(&ctx)
                    .map_err(|e| format!("frame at {t}: {e}"))?,
            );
        }
        let report = last_report.expect("evaluated two frames");
        let output = report.output;
        let is_pixel = shadow
            .runtime()
            .host()
            .schema(output)
            .map(|s| s.is_pixel())
            .unwrap_or(false);

        let mut expect_lines = Vec::new();
        if is_pixel {
            let domain = shadow
                .runtime()
                .host()
                .domain(output)
                .map_err(|e| e.to_string())?;
            let w = domain.width();
            let h = domain.height() * domain.depth();
            if w > 0 && h > 0 {
                let raw_pts = [
                    (w / 2, h / 2),
                    (w / 4, h / 4),
                    ((3 * w) / 4, h / 4),
                    (w / 4, (3 * h) / 4),
                    ((3 * w) / 4, (3 * h) / 4),
                ];
                let mut seen_pts = BTreeSet::new();
                for (rx, ry) in raw_pts {
                    let x = rx.min(w - 1);
                    let y = ry.min(h - 1);
                    if !seen_pts.insert((x, y)) {
                        continue;
                    }
                    let px = shadow.read_pixel(output, x, y).map_err(|e| e.to_string())?;
                    if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
                        return Err(format!(
                            "cannot lock replay: non-finite pixel at ({x}, {y})"
                        ));
                    }
                    expect_lines.push(format!(
                        "expect {x} {y} = {:.3} {:.3} {:.3} 0.02",
                        px[0], px[1], px[2]
                    ));
                }
            }
        }
        if let Some((node, port)) = &primary_producer
            && let Ok(count) =
                shadow.element_count(&entelechy_graph::NodeId(node.clone().into()), port)
        {
            expect_lines.push(format!("expect count {node}.{port} = {count}"));
        }
        if expect_lines.is_empty() {
            return Err("cannot lock replay: scene produced no inspectable output".into());
        }

        let branch_label = self
            .multiverse_head()
            .and_then(|(b, ..)| b.map(str::to_owned))
            .unwrap_or_else(|| "main".to_owned());
        let mut lines = Vec::new();
        lines.push(format!(
            "# Regression lock captured from universe `{branch_label}`"
        ));
        lines.push(format!("scene ../{root_file_name}"));
        if (win_scale - 1.0).abs() > 1e-4 {
            lines.push(format!(
                "window {} {} {:.3}",
                win_w as u32, win_h as u32, win_scale
            ));
        } else {
            lines.push(format!("window {} {}", win_w as u32, win_h as u32));
        }
        for (k, v) in &applied_params {
            lines.push(format!("param {k} {v}"));
        }
        lines.push(String::new());
        lines.push("frame 0.0".to_owned());
        lines.push(format!("frame {second_time:.1}"));
        lines.extend(expect_lines);
        let text = format!("{}\n", lines.join("\n"));

        let tests_dir = base_dir.join("tests");
        let parsed = crate::replay::parse(&text, &tests_dir)
            .map_err(|e| format!("generated replay failed to parse: {e}"))?;
        let outcome = crate::replay::verify_on(&parsed, &mut shadow)?;
        if !outcome.failures.is_empty() {
            return Err(format!(
                "replay lock self-check failed: {}",
                outcome.failures.join("; ")
            ));
        }

        let relative = format!("tests/{clean}.replay");
        let dest = tests_dir.join(format!("{clean}.replay"));
        self.store()
            .write(&dest, text.as_bytes())
            .map_err(|e| format!("{}: {e}", dest.display()))?;
        let _ = self.sync_head_if_dirty();

        Ok(crate::ReplayLockResult {
            relative,
            path: dest,
            checks: outcome.checks,
            frames: outcome.frames,
            text,
        })
    }
}
