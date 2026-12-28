//! Atomic multi-document composition, validation, and graph shape/placement sync.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::Event;
use entelechy_documents::store::Store;
use entelechy_kernel::KernelId;

use super::Session;
use super::project::{
    is_binary_asset_extension, is_code_document, project_path_within, reached_documents,
};
use super::publish::{mended_in, placed};
use crate::SessionError;

type CheckedBatch = (Vec<(PathBuf, String)>, Vec<(PathBuf, Vec<u8>)>);

/// Resolves `path` (relative to `dir` or whole) as a code document a compose may
/// write under `home` and outside every directory in `package_dirs`.
pub(super) fn composable_within(
    store: &dyn Store,
    dir: &Path,
    home: &Path,
    package_dirs: &[PathBuf],
    path: &Path,
) -> Result<PathBuf, String> {
    if !is_code_document(path) {
        return Err(format!(
            "`{}` is not a document: a compose writes `.ent`, `.esn` and `.replay` files",
            path.display()
        ));
    }
    project_path_within(store, dir, home, package_dirs, path)
}

impl Session {
    /// Where `path`, spelled from the scene's directory or whole, lands as
    /// a document a compose may write: a `.ent`, `.esn`, `.replay`, or a
    /// declared scene-local text input (such as an organ's `recipe.txt` or
    /// `data/*.csv`) under the scene's directory, judged where it lands after
    /// its links, and in no package directory. A package is the person's, kept
    /// as found.
    pub fn composable(&self, path: &Path) -> Result<PathBuf, String> {
        self.composable_in_batch(path, false)
    }

    /// [`Session::composable`], optionally allowing a brand-new scene-local
    /// non-binary text data input (`.csv`, `.json`, `.txt`, ...) when the same
    /// atomic compose/trial batch also writes the root scene that declares it.
    pub fn composable_in_batch(
        &self,
        path: &Path,
        allow_pending_text_input: bool,
    ) -> Result<PathBuf, String> {
        let store = self.store();
        let dir = self
            .world
            .backing
            .docs()
            .scene
            .root()
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let package_dirs: Vec<PathBuf> = store
            .packages()
            .iter()
            .map(|packages| {
                store
                    .canonical(packages)
                    .unwrap_or_else(|_| store.whole(packages))
            })
            .collect();
        let landed = project_path_within(store, dir, &home, &package_dirs, path)?;
        if is_code_document(&landed)
            || self.is_declared_text_input(&landed)
            || (allow_pending_text_input && !is_binary_asset_extension(&landed))
        {
            return Ok(landed);
        }
        Err(format!(
            "`{}` is not a document: a compose writes `.ent`, `.esn`, `.replay`, or a declared text input of this scene",
            path.display()
        ))
    }

    /// The document a compose names by `path` ([`Session::composable`]):
    /// where it lands, and its text, none when it is new.
    pub fn composed_document(&self, path: &Path) -> Result<(PathBuf, Option<String>), String> {
        self.composed_document_in_batch(path, false)
    }

    /// [`Session::composed_document`] for a multi-document batch that may also
    /// update the root scene to declare new text data inputs in the same step.
    pub fn composed_document_in_batch(
        &self,
        path: &Path,
        allow_pending_text_input: bool,
    ) -> Result<(PathBuf, Option<String>), String> {
        let landed = self.composable_in_batch(path, allow_pending_text_input)?;
        if self.store().kind(&landed).is_none() {
            return Ok((landed, None));
        }
        self.allowed_read(&landed)?;
        let text = self
            .store()
            .read_text(&landed)
            .map_err(|e| format!("{}: {e}", landed.display()))?;
        Ok((landed, Some(text)))
    }

    /// Replaces documents of the scene, each whole, all or none: each where
    /// a compose may write ([`Session::composable`]), each the scene uses or
    /// places once all are written (a new one is used by the same change)
    /// or a replay that parses and names a scene there,
    /// and the scene with all of them checked as `entelechy check` checks
    /// it, their Kernels compiled and granted, before any reaches the
    /// store. The scene is written last. A refusal names the document at
    /// fault, leaves every document as it was, and is recorded as an
    /// attempt. The outer error is the store's.
    pub fn write_documents(
        &mut self,
        changes: &[(PathBuf, String)],
    ) -> Result<Result<(), crate::Refusal>, SessionError> {
        self.write_documents_with_fields(changes, &[])
    }

    /// Like [`Session::write_documents`], additionally writing binary `.field`
    /// Typed Field assets atomically in the same checked transaction (all or none).
    pub fn write_documents_with_fields(
        &mut self,
        changes: &[(PathBuf, String)],
        fields: &[(PathBuf, Vec<u8>)],
    ) -> Result<Result<(), crate::Refusal>, SessionError> {
        let checked = self.check_documents_with_fields(changes, fields);
        let (landed, landed_fields) = match checked {
            Ok(pair) => pair,
            Err(refusal) => {
                let text = changes
                    .iter()
                    .find(|(path, _)| {
                        self.composable_in_batch(path, true).ok().as_deref()
                            == Some(refusal.path.as_path())
                    })
                    .map(|(_, text)| text.as_str());
                let docs = self.world.backing.docs_mut();
                docs.history.refused(
                    refusal.path.display().to_string(),
                    refusal.diagnostic.to_string(),
                    text,
                    docs.origin.clone(),
                );
                return Ok(Err(refusal));
            }
        };
        let root = self
            .store()
            .canonical(self.world.backing.docs().scene.root())
            .unwrap_or_else(|_| self.world.backing.docs().scene.root().to_path_buf());
        for (path, bytes) in &landed_fields {
            self.store()
                .write(path, bytes)
                .map_err(|e| SessionError::Io(path.clone(), e))?;
        }
        let (scene, others): (Vec<_>, Vec<_>) =
            landed.into_iter().partition(|(path, _)| *path == root);
        for (path, text) in others.iter().chain(&scene) {
            self.store()
                .write(path, text.as_bytes())
                .map_err(|e| SessionError::Io(path.clone(), e))?;
        }
        let written: Vec<(PathBuf, String)> = others.into_iter().chain(scene).collect();
        let docs = self.world.backing.docs_mut();
        docs.compose_draft = None;
        if !written.is_empty() {
            docs.history.documents(&written, docs.origin.clone());
        }
        Ok(Ok(()))
    }

    /// Checks a batch of candidate document texts against the full scene and
    /// all used Kernels without writing anything to the store.
    pub fn check_documents(
        &self,
        changes: &[(PathBuf, String)],
    ) -> Result<Vec<(PathBuf, String)>, crate::Refusal> {
        self.check_documents_with_fields(changes, &[])
            .map(|(texts, _)| texts)
    }

    pub(super) fn check_documents_with_fields(
        &self,
        changes: &[(PathBuf, String)],
        fields: &[(PathBuf, Vec<u8>)],
    ) -> Result<CheckedBatch, crate::Refusal> {
        let store = self.store();
        let refused = |path: PathBuf, message: String| crate::Refusal {
            path,
            diagnostic: crate::Diagnostic::new(message),
        };
        let root = store
            .canonical(self.world.backing.docs().scene.root())
            .unwrap_or_else(|_| self.world.backing.docs().scene.root().to_path_buf());
        let batch_touches_scene = changes.iter().any(|(path, _)| {
            self.composable_in_batch(path, false).ok().as_deref() == Some(root.as_path())
        });
        let mut landed: Vec<(PathBuf, String)> = Vec::new();
        for (path, text) in changes {
            let at = self
                .composable_in_batch(path, batch_touches_scene)
                .map_err(|why| refused(path.clone(), why))?;
            if landed.iter().any(|(seen, _)| *seen == at) {
                return Err(refused(
                    at,
                    "this document is named twice in one compose".into(),
                ));
            }
            landed.push((at, text.clone()));
        }
        let mut landed_fields: Vec<(PathBuf, Vec<u8>)> = Vec::new();
        for (path, bytes) in fields {
            let at = self
                .composable_field_path(path)
                .map_err(|why| refused(path.clone(), why))?;
            if landed.iter().any(|(seen, _)| *seen == at)
                || landed_fields.iter().any(|(seen, _)| *seen == at)
            {
                return Err(refused(
                    at,
                    "this document is named twice in one compose".into(),
                ));
            }
            entelechy_formats::file::header_info(bytes)
                .map_err(|e| refused(at.clone(), format!("invalid Typed Field bytes: {e}")))?;
            if !batch_touches_scene && !self.is_declared_field_input(&at) {
                let rel = self.relative_document_path(&at);
                return Err(refused(
                    at,
                    format!(
                        "`{rel}` is not declared as a `.field` input of the scene: declare `input <name>: <Type> = \"{rel}\";` in `scene.esn` in the same compose"
                    ),
                ));
            }
            landed_fields.push((at, bytes.clone()));
        }
        // Fast path: pure updates to declared scene-local text data inputs and/or
        // declared `.field` inputs without touching any `.ent`, `.esn`, or `.replay`
        // document need no full Kernel re-check.
        if landed
            .iter()
            .all(|(path, _)| !is_code_document(path) && self.is_declared_text_input(path))
            && landed_fields
                .iter()
                .all(|(path, _)| self.is_declared_field_input(path))
        {
            return Ok((landed, landed_fields));
        }
        let overlay =
            entelechy_documents::store::Overlay::new_with_bytes(store, &landed, &landed_fields);
        let root_text = match landed.iter().find(|(path, _)| *path == root) {
            Some((_, text)) => text.clone(),
            None => (&overlay as &dyn Store)
                .read_text(&root)
                .map_err(|e| refused(root.clone(), e.to_string()))?,
        };
        let is_replay = |path: &Path| path.extension().is_some_and(|e| e == "replay");
        for (path, text) in landed.iter().filter(|(path, _)| is_replay(path)) {
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            let replay = crate::replay::parse(text, base).map_err(|error| crate::Refusal {
                path: path.clone(),
                diagnostic: crate::Diagnostic {
                    message: error.message.clone(),
                    at: Some((error.line, 1)),
                    fix: None,
                },
            })?;
            let scene_written = overlay.kind(&overlay.whole(&replay.scene))
                == Some(entelechy_documents::store::Kind::File)
                && replay.scene.extension().is_some_and(|e| e == "esn");
            if !scene_written {
                return Err(refused(
                    path.clone(),
                    format!(
                        "the scene it names, `{}`, is not a scene document there",
                        replay.scene.display()
                    ),
                ));
            }
            if let Some(kernels) = &replay.kernels
                && overlay.kind(&overlay.whole(kernels)).is_none()
            {
                return Err(refused(
                    path.clone(),
                    format!(
                        "the Kernels it names, `{}`, are not there",
                        kernels.display()
                    ),
                ));
            }
        }
        let extra = self.world.backing.docs().scene.library();
        let reached = reached_documents(&overlay, &root, &root_text, extra);
        for (path, _) in &landed {
            if let Some(reached) = &reached
                && *path != root
                && is_code_document(path)
                && !is_replay(path)
                && !reached.contains(path)
            {
                return Err(refused(
                    path.clone(),
                    format!(
                        "`{}` is written but the scene neither uses nor places it: a document a compose adds is used in the same compose",
                        path.display()
                    ),
                ));
            }
        }
        let checked = entelechy_documents::check::check_document(&overlay, &root, false);
        if let Some((_, line)) = checked.lines.iter().find(|(problem, _)| *problem) {
            let mut refusal = placed(&overlay, line, &root, &landed);
            refusal.diagnostic.fix = checked
                .fixes
                .iter()
                .find(|(said, _)| said == line)
                .map(|(_, fix)| Box::new(mended_in(&overlay, fix, &landed)));
            return Err(refusal);
        }
        let readable = |path: &Path| self.allowed_read(path);
        let granted = |module: &entelechy_ir::Validated| {
            self.runtime
                .granted(module)
                .map_err(|why| crate::Diagnostic::new(why.to_string()))
        };
        let checked_files = self
            .world
            .backing
            .docs()
            .scene
            .check_in_files(&overlay, &root_text, &readable, &granted)
            .map_err(|diagnostic| {
                if diagnostic.at.is_none() {
                    placed(&overlay, &diagnostic.message, &root, &landed)
                } else {
                    crate::Refusal {
                        path: root.clone(),
                        diagnostic,
                    }
                }
            })?;
        // Zero-orphan text data rule: every non-code file in this batch must be
        // declared as an input by the current or candidate scene (or be a sibling
        // `.csv`/`.json` lookup table beside a declared table input).
        let candidate_assets: Vec<PathBuf> = checked_files
            .assets
            .iter()
            .map(|a| {
                (&overlay as &dyn Store)
                    .canonical(&a.path)
                    .unwrap_or_else(|_| (&overlay as &dyn Store).whole(&a.path))
            })
            .collect();
        let table_dirs: BTreeSet<PathBuf> = candidate_assets
            .iter()
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("json")
                })
            })
            .filter_map(|p| p.parent().map(Path::to_path_buf))
            .collect();
        for (path, _) in landed.iter().filter(|(p, _)| !is_code_document(p)) {
            let is_declared = self.is_declared_text_input(path)
                || candidate_assets.iter().any(|a| a == path)
                || (path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("json")
                }) && path.parent().is_some_and(|d| table_dirs.contains(d)));
            if !is_declared {
                let rel = self.relative_document_path(path);
                return Err(refused(
                    path.clone(),
                    format!(
                        "`{rel}` is written but the scene does not declare it as a text input: declare it with `input <name>: Rows<T> = \"{rel}\";` (or `bytes \"{rel}\"`) in the same compose"
                    ),
                ));
            }
        }
        for (path, _) in &landed_fields {
            let is_declared =
                self.is_declared_field_input(path) || candidate_assets.iter().any(|a| a == path);
            if !is_declared {
                let rel = self.relative_document_path(path);
                return Err(refused(
                    path.clone(),
                    format!(
                        "`{rel}` is frozen but the scene does not declare it: declare `input <name>: <Type> = \"{rel}\";` in the same compose"
                    ),
                ));
            }
        }
        for (path, _) in landed.iter().filter(|(path, _)| *path != root) {
            if path.extension().and_then(|e| e.to_str()) != Some("ent") {
                continue;
            }
            let mut document = (&overlay as &dyn Store)
                .document(path)
                .map(|document| (*document).clone())
                .map_err(|why| refused(path.clone(), why))?;
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            let entelechy_language::Declarations {
                structs,
                types,
                functions,
                qualified,
            } = entelechy_documents::sources::declarations_for(
                &overlay,
                dir,
                &document.uses,
                entelechy_language::Own::of(&document),
            )
            .map_err(|why| refused(path.clone(), why))?;
            document.unqualify(&qualified);
            document.resolve((&structs, &types, &functions));
            for kernel in &document.kernels {
                let id = entelechy_documents::sources::named_id(kernel).map_err(|diagnostic| {
                    crate::Refusal {
                        path: path.clone(),
                        diagnostic,
                    }
                })?;
                let module =
                    entelechy_compiler::compile_kernel(kernel, Some(&id)).map_err(|error| {
                        crate::Refusal {
                            path: path.clone(),
                            diagnostic: crate::Diagnostic::from(&error),
                        }
                    })?;
                granted(&module).map_err(|diagnostic| crate::Refusal {
                    path: path.clone(),
                    diagnostic,
                })?;
            }
        }
        Ok((landed, landed_fields))
    }

    pub(super) fn sync_shape(&mut self, events: &mut Vec<Event>) {
        let large: Vec<Event> = events
            .iter()
            .filter_map(|event| match event {
                Event::Published { path, id, .. } => {
                    let version = self.runtime.kernel(id)?;
                    let why = crate::large(version.module()?)?;
                    Some(Event::Large {
                        path: path.clone(),
                        id: id.clone(),
                        why,
                    })
                }
                _ => None,
            })
            .collect();
        events.extend(large);
        let Some(graph) = self.world.backing.docs().scene.shared_graph().cloned() else {
            return;
        };
        let revision = self.runtime.revision();
        if self
            .world
            .backing
            .docs()
            .shaped
            .as_ref()
            .is_some_and(|(known, at)| Arc::ptr_eq(known, &graph) && *at == revision)
        {
            return;
        }
        let docs = self.world.backing.docs_mut();
        let published = docs.kernels.documents().into_iter().map(|path| {
            let ids = docs.kernels.ids_of(&path);
            (path, ids)
        });
        let idle: BTreeMap<PathBuf, Vec<KernelId>> =
            entelechy_documents::check::idle(docs.scene.store().as_ref(), &graph, published)
                .into_iter()
                .collect();
        for (path, ids) in &idle {
            if docs.idle.get(path) != Some(ids) {
                events.push(Event::Idle {
                    path: path.clone(),
                    ids: ids.clone(),
                });
            }
        }
        docs.idle = idle;
        let unrun: BTreeMap<String, String> = graph
            .nodes
            .iter()
            .filter_map(|node| {
                let version = self.runtime.kernel(&node.kernel)?;
                let module = version.module()?;
                let why = entelechy_documents::check::defaulted_domain(
                    node,
                    &module.manifest,
                    entelechy_documents::check::first_counted_against(module),
                )?;
                Some((node.id.to_string(), why))
            })
            .collect();
        for (node, why) in &unrun {
            if docs.unrun.get(node) != Some(why) {
                events.push(Event::Unrun {
                    node: node.clone(),
                    why: why.clone(),
                });
            }
        }
        docs.unrun = unrun;
        docs.shaped = Some((graph, revision));
    }

    pub(super) fn sync_placements(&mut self, events: &mut Vec<Event>) {
        let Some(graph) = self.world.backing.docs().scene.shared_graph().cloned() else {
            let docs = self.world.backing.docs_mut();
            docs.placed.clear();
            docs.placed_at = None;
            return;
        };
        let revision = self.runtime.revision();
        let handed = self.handed.len();
        let shown = self.shown_while_building;
        // Acquire before observing placements so `building_before == false`
        // proves every spawned background finish completed before we read.
        let building_before = self
            .in_flight_finishes
            .load(std::sync::atomic::Ordering::Acquire)
            > 0;
        if !building_before
            && self.world.backing.docs().placed_at.as_ref().is_some_and(
                |(known, at, known_handed, known_shown, known_building)| {
                    !*known_building
                        && Arc::ptr_eq(known, &graph)
                        && *at == revision
                        && *known_handed == handed
                        && *known_shown == shown
                },
            )
        {
            return;
        }
        let now = self.placements();
        let docs = self.world.backing.docs_mut();
        for (node, placement) in &now {
            let before = docs.placed.get(node);
            if before == Some(&placement.routed) {
                continue;
            }
            if let Some(why) = &placement.routed {
                events.push(Event::Routed {
                    node: node.clone(),
                    backend: placement.backend,
                    why: why.to_string(),
                });
            }
        }
        docs.placed = now
            .into_iter()
            .map(|(node, placement)| (node, placement.routed))
            .collect();
        docs.placed_at = Some((graph, revision, handed, shown, building_before));
    }

    /// Atomically validates, writes, claims, and hot-syncs a replacement root
    /// `.esn` scene document. Isolates the active Multiverse branch workspace
    /// first when branching is active so edits never leak into sibling worlds.
    pub fn apply_scene_text(&mut self, next_text: &str) -> Result<String, String> {
        if !self.scene_is_writable() {
            return Err(if self.capsule_trust().is_some() {
                "read-only capsule: click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let active_branch = self.multiverse.head_branch.clone();
        if let Some(branch) = active_branch.as_deref()
            && self.multiverse.is_active()
        {
            self.ensure_branch_isolated(branch)?;
        }
        match self.write_scene(next_text).map_err(|e| e.to_string())? {
            Ok(()) => {
                self.claim_scene();
                let _ = self.sync();
                if let Some(branch) = active_branch.as_deref()
                    && self.multiverse.is_active()
                {
                    let _ = self.sync_head_if_dirty();
                    self.multiverse_invalidate_tile_output(branch);
                }
                Ok(next_text.to_owned())
            }
            Err(diag) => Err(diag.to_string()),
        }
    }

    /// Atomically validates, writes, and hot-syncs a single sibling `.ent` or
    /// `.esn` document inside the active workspace. Isolates the active
    /// Multiverse branch first when branching is active so edits never leak
    /// into sibling universes.
    pub fn apply_document_text(&mut self, path: &Path, next_text: &str) -> Result<(), String> {
        self.apply_documents_batch(&[(path.to_path_buf(), next_text.to_owned())])
            .map_err(|(_, msg)| msg)
    }

    /// Atomically validates, writes, and hot-syncs one or more workspace
    /// documents (root `.esn`, sibling `.ent`, `.replay`, or declared text data)
    /// in a single all-or-nothing transaction. Isolates the active Multiverse
    /// branch before writing so sibling universes stay untouched.
    ///
    /// On compiler refusal, returns `Err((Some(offending_path), diagnostic))`
    /// while leaving every live document and running Kernel intact.
    pub fn apply_documents_batch(
        &mut self,
        changes: &[(PathBuf, String)],
    ) -> Result<(), (Option<PathBuf>, String)> {
        if !self.scene_is_writable() {
            return Err((
                None,
                if self.capsule_trust().is_some() {
                    "read-only capsule: click [fork] or run :fork to edit".to_owned()
                } else {
                    "session has no editable workspace".to_owned()
                },
            ));
        }
        let active_branch = self.multiverse.head_branch.clone();
        if let Some(branch) = active_branch.as_deref()
            && self.multiverse.is_active()
        {
            self.ensure_branch_isolated(branch)
                .map_err(|msg| (None, msg))?;
        }
        let root_canon = self
            .store()
            .canonical(self.world.backing.docs().scene.root())
            .unwrap_or_else(|_| self.world.backing.docs().scene.root().to_path_buf());
        let touches_root = changes.iter().any(|(p, _)| {
            self.store()
                .canonical(p)
                .unwrap_or_else(|_| self.store().whole(p))
                == root_canon
        });
        // Snapshot prior bytes of any edited non-code text data inputs so that if
        // `sync()` rejects malformed CSV/JSON data, we roll back atomically and
        // leave the workspace and live world 100% untouched.
        let data_backups: Vec<(PathBuf, Option<Vec<u8>>)> = changes
            .iter()
            .filter_map(|(p, _)| {
                let landed = self.composable_in_batch(p, false).ok()?;
                if !is_code_document(&landed) && self.is_declared_text_input(&landed) {
                    let prev = self.store().read(&landed).ok();
                    Some((landed, prev))
                } else {
                    None
                }
            })
            .collect();
        match self
            .write_documents(changes)
            .map_err(|e| (None, e.to_string()))?
        {
            Ok(()) => {
                if touches_root {
                    self.claim_scene();
                }
                let events = self.sync();
                if !data_backups.is_empty()
                    && let Some((rej_path, diag)) = events.iter().find_map(|ev| match ev {
                        Event::Rejected { path, error } => {
                            let canon = self
                                .store()
                                .canonical(path)
                                .unwrap_or_else(|_| self.store().whole(path));
                            let matches_edited = data_backups
                                .iter()
                                .any(|(bp, _)| *bp == canon || *bp == *path || bp.ends_with(path));
                            matches_edited.then(|| (path.clone(), error.to_string()))
                        }
                        _ => None,
                    })
                {
                    for (bp, prev) in &data_backups {
                        if let Some(bytes) = prev {
                            let _ = self.store().write(bp, bytes);
                        }
                    }
                    let _ = self.sync();
                    return Err((Some(rej_path), diag));
                }
                if let Some(branch) = active_branch.as_deref()
                    && self.multiverse.is_active()
                {
                    let _ = self.sync_head_if_dirty();
                    self.multiverse_invalidate_tile_output(branch);
                }
                Ok(())
            }
            Err(refusal) => Err((Some(refusal.path), refusal.diagnostic.to_string())),
        }
    }

    /// Applies ordered structured [`entelechy_scene::edit::Edit`] operations to
    /// the active root `.esn` scene document and hot-syncs the running graph
    /// atomically. Leaves the live world untouched if any edit or check fails.
    pub fn apply_scene_edits(
        &mut self,
        edits: &[entelechy_scene::edit::Edit],
    ) -> Result<String, String> {
        if !self.scene_is_writable() {
            return Err(if self.capsule_trust().is_some() {
                "read-only capsule: click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let current = self.scene_text().map_err(|e| e.to_string())?;
        let next_text = entelechy_scene::edit::edit(&current, edits).map_err(|e| e.to_string())?;
        self.apply_scene_text(&next_text)
    }
}
