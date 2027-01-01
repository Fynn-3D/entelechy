//! The session in time: position, history, snapshot and restore. A
//! change lands whole or not at all; a refused one leaves world, laws,
//! structure and history as they were, and records the attempt.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::store::{Overlay, Stamp};
use entelechy_graph::Report;
use entelechy_kernel::{Context, Expect, FieldData, KernelId, KernelVersion};

use super::Session;
use crate::Event;

impl Session {
    /// Sets the origin of what the session is asked next (a protocol
    /// request's channel while it is answered), returning the previous
    /// one. Records carry it.
    pub fn act_for(&mut self, origin: crate::Origin) -> crate::Origin {
        match self.world.backing.try_docs_mut() {
            Some(docs) => std::mem::replace(&mut docs.origin, origin),
            None => origin,
        }
    }

    /// Records the next scene loaded as the current request's change (a
    /// `compose`, a param that resizes the graph).
    pub fn claim_scene(&mut self) {
        if let Some(docs) = self.world.backing.try_docs_mut() {
            docs.claim = super::Claim::Asked;
        }
    }

    /// The world's position: its revision (moved by every change but
    /// running) and the frames committed since.
    pub fn position(&self) -> (u64, u64) {
        self.world
            .backing
            .try_docs()
            .map_or((0, self.eval_frames), |docs| docs.history.position())
    }

    /// The remembered changes after revision `since`, oldest first.
    pub fn changes_since(&self, since: u64) -> Vec<crate::Record> {
        self.world.backing.try_docs().map_or_else(Vec::new, |docs| {
            docs.history.changes(since).cloned().collect()
        })
    }

    /// The attempts refused at or after revision `since`, oldest first.
    pub fn attempts_since(&self, since: u64) -> Vec<crate::Attempt> {
        self.world.backing.try_docs().map_or_else(Vec::new, |docs| {
            docs.history.attempts(since).cloned().collect()
        })
    }

    /// Total number of refused attempts remembered by this session (O(1), zero allocation).
    pub fn attempt_count(&self) -> usize {
        self.world
            .backing
            .try_docs()
            .map_or(0, |docs| docs.history.attempt_count())
    }

    /// Why no scene is loaded, when none is: the scene document's last
    /// refusal the history keeps, or that it has not loaded.
    pub fn why_no_scene(&self) -> Option<String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return if self.graph().is_some() {
                None
            } else {
                Some("bundled capsule has not loaded".to_owned())
            };
        };
        if docs.scene.graph().is_some() {
            return None;
        }
        let root = docs.scene.root().display().to_string();
        Some(
            docs.history
                .attempts(0)
                .filter(|attempt| attempt.subject == root)
                .last()
                .map_or_else(
                    || "its document has not loaded".to_owned(),
                    |a| a.why.clone(),
                ),
        )
    }

    /// A Kernel's source at `generation`, from the registry or the
    /// history.
    pub fn source_at(
        &self,
        id: &KernelId,
        generation: entelechy_kernel::Generation,
    ) -> Option<String> {
        match self.runtime.kernel(id) {
            Some(version) if version.generation() == generation => {
                Some(version.source().to_owned())
            }
            _ => self
                .world
                .backing
                .docs()
                .history
                .source_of(id, generation)
                .map(str::to_owned),
        }
    }

    /// A scene document a remembered change loaded, by its digest.
    pub fn scene_at(&self, digest: u64) -> Option<String> {
        self.world
            .backing
            .docs()
            .history
            .scene_text(digest)
            .map(str::to_owned)
    }

    /// The text the scene's document at `path` (as a compose names it,
    /// [`Session::composable`]) had at version `digest`, when the session
    /// remembers a compose that wrote it, or for the scene, a change that
    /// loaded it.
    pub fn document_at(&self, path: &Path, digest: u64) -> Result<String, String> {
        let landed = self.composable(path)?;
        let docs = self.world.backing.docs();
        let root = self
            .store()
            .canonical(docs.scene.root())
            .unwrap_or_else(|_| docs.scene.root().to_path_buf());
        docs.history
            .document_text(&landed, digest, landed == root)
            .map(str::to_owned)
            .ok_or_else(|| {
                format!(
                    "version {digest:016x} of `{}` is not one the session remembers",
                    landed.display()
                )
            })
    }

    /// The world as it stands, taken whole: position, published Kernels,
    /// every port's committed state (uncommitted outputs excluded), the scene
    /// document, and every other local `.ent` or `.esn` document under the
    /// scene's directory that the running scene uses or places. Device Fields
    /// are brought back first.
    pub fn snapshot(&mut self) -> Result<crate::Snapshot, String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Err(
                "snapshot requires a document-backed session; run `:fork [name]` first".into(),
            );
        };
        let (revision, frame) = docs.history.position();
        let laws = self
            .runtime
            .kernels()
            .filter(|version| version.native().is_none())
            .map(|version| {
                (
                    version.id().clone(),
                    version.generation(),
                    version.source().to_owned(),
                )
            })
            .collect();
        let mut states = Vec::new();
        for (node, port, handle) in self.world.evaluator.committed_states() {
            self.runtime
                .materialize(handle)
                .map_err(|e| format!("{node}.{port}: {e}"))?;
            let data = self
                .runtime
                .host()
                .data(handle)
                .map_err(|e| format!("{node}.{port}: {e}"))?;
            states.push(crate::StateCopy {
                node: node.to_string(),
                port,
                schema: data.schema().clone(),
                domain: data.domain(),
                words: data.values().into_owned(),
            });
        }
        let documents = self.snapshot_documents();
        Ok(crate::Snapshot {
            revision,
            frame,
            laws,
            states,
            scene: self.world.backing.docs().scene.text().map(str::to_owned),
            documents,
        })
    }

    /// Restores a snapshot as one change: its scene and local documents
    /// written back together ([`crate::Structure::Snapshot`]), its Kernels
    /// published together ([`crate::Laws::Snapshot`]), then its state
    /// installed and proved by one uncommitted frame under `context`
    /// ([`entelechy_graph::Evaluator::restore`]). On failure, every touched
    /// document on disk, the exact running versions, the state and the
    /// history stay as they were, and the attempt is recorded.
    pub fn restore(
        &mut self,
        snapshot: &crate::Snapshot,
        laws: crate::Laws,
        structure: crate::Structure,
        context: &Context,
    ) -> Result<Report, String> {
        // Disk edits are part of the world a refused restore returns to.
        self.sync_settled();
        let (history, scene_kept, kernels_kept, accepted_kept, origin) = {
            let docs = self.world.backing.docs();
            (
                docs.history.clone(),
                docs.scene.keep(),
                docs.kernels.keep(),
                docs.accepted.clone(),
                docs.origin.clone(),
            )
        };
        let registry: Vec<(KernelId, Arc<KernelVersion>)> = self
            .runtime
            .kernels()
            .map(|version| (version.id().clone(), Arc::clone(version)))
            .collect();
        let mut docs_before: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
        let mut published = Vec::new();
        let restored = self.restore_steps(
            snapshot,
            laws,
            structure,
            context,
            &mut docs_before,
            &mut published,
        );
        match restored {
            Ok(report) => {
                self.clear_port_overrides();
                let docs = self.world.backing.docs_mut();
                docs.compose_draft = None;
                for id in &published {
                    if let Some(version) = self.runtime.kernel(id) {
                        docs.history.published(
                            id,
                            version.generation(),
                            version.source(),
                            origin.clone(),
                        );
                    }
                }
                docs.history.changed(
                    crate::Change::Restored {
                        revision: snapshot.revision,
                        laws: laws == crate::Laws::Snapshot,
                    },
                    origin,
                );
                Ok(report)
            }
            Err(why) => {
                let mut why = why;
                let root = self.world.backing.docs().scene.root().to_path_buf();
                let dir = root.parent().unwrap_or_else(|| Path::new("."));
                let home = self
                    .store()
                    .canonical(dir)
                    .unwrap_or_else(|_| self.store().whole(dir));
                for (path, before) in docs_before.into_iter().rev() {
                    match before {
                        Some(bytes) => {
                            if let Err(also) = self.store().write(&path, &bytes) {
                                why = format!(
                                    "{why}; and `{}` could not be written back: {also}",
                                    path.display()
                                );
                            }
                        }
                        None => {
                            let _ = self.store().remove(&path);
                            let mut cur = path.parent().map(Path::to_path_buf);
                            while let Some(parent) = cur {
                                if parent == home || !parent.starts_with(&home) {
                                    break;
                                }
                                if self.store().remove_empty(&parent).is_err() {
                                    break;
                                }
                                cur = parent.parent().map(Path::to_path_buf);
                            }
                        }
                    }
                }
                let store = Arc::clone(self.world.backing.docs().scene.store());
                let stamp = store.stamp(&root);
                {
                    let docs = self.world.backing.docs_mut();
                    docs.scene.put_back(scene_kept, stamp);
                    docs.scene.restamp_documents();
                    docs.kernels.put_back(kernels_kept, &mut self.runtime);
                    docs.kernels.restamp(store.as_ref());
                    docs.accepted = accepted_kept;
                }
                let mut back: Vec<(KernelId, Option<Arc<KernelVersion>>)> = self
                    .runtime
                    .kernels()
                    .filter(|version| !registry.iter().any(|(id, _)| id == version.id()))
                    .map(|version| (version.id().clone(), None))
                    .collect();
                back.extend(
                    registry
                        .into_iter()
                        .map(|(id, version)| (id, Some(version))),
                );
                self.runtime.reinstate(back);
                self.sync();
                let docs = self.world.backing.docs_mut();
                docs.history = history;
                docs.history.refused(
                    format!("the snapshot of revision {}", snapshot.revision),
                    why.clone(),
                    None,
                    origin,
                );
                Err(why)
            }
        }
    }

    fn restore_steps(
        &mut self,
        snapshot: &crate::Snapshot,
        laws: crate::Laws,
        structure: crate::Structure,
        context: &Context,
        docs_before: &mut Vec<(PathBuf, Option<Vec<u8>>)>,
        published: &mut Vec<KernelId>,
    ) -> Result<Report, String> {
        if structure == crate::Structure::Snapshot {
            let text = snapshot
                .scene
                .as_deref()
                .ok_or("the snapshot holds no scene to restore")?;
            let root = self.world.backing.docs().scene.root().to_path_buf();
            let root_canon = self
                .store()
                .canonical(&root)
                .unwrap_or_else(|_| self.store().whole(&root));
            let mut all_docs: Vec<(PathBuf, String)> = Vec::new();
            let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
            for (rel, doc_text) in &snapshot.documents {
                if rel.as_os_str().is_empty()
                    || rel.is_absolute()
                    || rel.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    return Err(format!(
                        "`{}` is not a relative document path under the scene's directory",
                        rel.display()
                    ));
                }
                let landed = self.composable(rel)?;
                if landed.extension().is_some_and(|e| e == "replay") {
                    return Err(format!(
                        "`{}` is a replay: a snapshot restores scene and Kernel documents, not replays",
                        rel.display()
                    ));
                }
                if landed == root_canon {
                    return Err(format!(
                        "`{}` is the scene document, which stands in `scene` rather than `documents`",
                        rel.display()
                    ));
                }
                if !seen.insert(landed.clone()) {
                    return Err(format!(
                        "`{}` is named twice in the snapshot",
                        rel.display()
                    ));
                }
                all_docs.push((landed, doc_text.clone()));
            }
            all_docs.push((root_canon.clone(), text.to_owned()));

            let mut to_write: Vec<(PathBuf, Option<Vec<u8>>, String)> = Vec::new();
            for (path, target) in &all_docs {
                let before = if self.store().kind(path).is_some() {
                    Some(
                        self.store()
                            .read(path)
                            .map_err(|e| format!("{}: {e}", path.display()))?,
                    )
                } else {
                    None
                };
                if before.as_deref() != Some(target.as_bytes()) {
                    to_write.push((path.clone(), before, target.clone()));
                }
            }
            if !to_write.is_empty() {
                self.check_documents(&all_docs).map_err(|refusal| {
                    format!(
                        "its scene does not load: {}: {}",
                        refusal.path.display(),
                        refusal.diagnostic
                    )
                })?;
                let (scene_write, other_writes): (Vec<_>, Vec<_>) = to_write
                    .into_iter()
                    .partition(|(path, _, _)| *path == root_canon);
                let ordered: Vec<(PathBuf, Option<Vec<u8>>, String)> =
                    other_writes.into_iter().chain(scene_write).collect();
                let mut written_paths: BTreeSet<PathBuf> = BTreeSet::new();
                for (path, before, target) in ordered {
                    docs_before.push((path.clone(), before));
                    self.store()
                        .write(&path, target.as_bytes())
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                    written_paths.insert(path);
                }
                self.claim_scene();
                let events = self.sync_settled();
                let refused = events.iter().find(|event| match event {
                    Event::SceneRejected(_) => true,
                    Event::Rejected { path, .. } => {
                        let canon = self
                            .store()
                            .canonical(path)
                            .unwrap_or_else(|_| self.store().whole(path));
                        written_paths.contains(&canon) || *path == root
                    }
                    _ => false,
                });
                if let Some(refused) = refused {
                    return Err(refused.to_string());
                }
                let docs = self.world.backing.docs_mut();
                for (path, doc_text) in &all_docs {
                    if *path != root_canon {
                        docs.accepted.insert(path.clone(), doc_text.clone());
                    }
                }
            }
        }
        if self.world.backing.docs().scene.graph().is_none() {
            return Err("no scene is loaded".into());
        }
        if laws == crate::Laws::Snapshot {
            let mut candidates = Vec::new();
            for (id, _, source) in &snapshot.laws {
                let current = self.runtime.kernel(id);
                if current
                    .as_ref()
                    .is_some_and(|version| version.source() == source)
                {
                    continue;
                }
                let candidate = self
                    .prepare_source(source)
                    .map_err(|e| format!("its {id} does not prepare: {e}"))?;
                let expect = match &current {
                    Some(version) => Expect::Generation(version.generation()),
                    None => Expect::Absent,
                };
                published.push(id.clone());
                candidates.push((candidate, expect));
            }
            self.runtime
                .publish_all(candidates)
                .map_err(|e| e.to_string())?;
        }
        let mut states = Vec::new();
        for copy in &snapshot.states {
            let adopted = FieldData::from_values(copy.schema.clone(), copy.domain, &copy.words)
                .and_then(|data| self.runtime.host_mut().adopt(data));
            match adopted {
                Ok(handle) => {
                    states.push((
                        entelechy_graph::NodeId(copy.node.clone().into()),
                        copy.port.clone(),
                        handle,
                    ));
                }
                Err(error) => {
                    for (_, _, handle) in states {
                        let _ = self.runtime.host_mut().release(handle);
                    }
                    return Err(format!("{}.{}: {error}", copy.node, copy.port));
                }
            }
        }
        let docs = self.world.backing.docs();
        let graph = docs.scene.graph().ok_or("no scene is loaded")?;
        self.world
            .evaluator
            .restore(
                graph,
                &mut self.runtime,
                docs.inputs.handles(),
                context,
                docs.scene.params(),
                states,
            )
            .map_err(|error| format!("the restored world does not run: {error}"))
    }

    /// Syncs and waits until the documents being compiled, the scene's
    /// Kernels being prepared, and the scene waiting for them, are
    /// published or refused.
    pub fn sync_settled(&mut self) -> Vec<Event> {
        if self.world.backing.try_docs().is_none() {
            return Vec::new();
        }
        let mut events = self.sync();
        while self.world.backing.docs().scene.compiling() {
            self.world.backing.docs_mut().scene.wait_compiled();
            events.extend(self.sync());
        }
        let mut landed = Vec::new();
        {
            let docs = self.world.backing.docs_mut();
            docs.scene
                .wait(&mut docs.kernels, &mut self.runtime, &mut landed);
        }
        self.remember(&landed);
        events.extend(landed);
        events
    }

    /// Records what a sync's events changed or refused. Disk changes are
    /// their document's; a claimed scene ([`Session::claim_scene`]) is the
    /// request's. One sync is at most one scene change.
    pub(super) fn remember(&mut self, events: &[Event]) {
        use super::Claim;
        let waiting_now = self.scene_waiting();
        let superseded = self.world.backing.docs_mut().scene.take_superseded();
        let (claimant, landed) = match std::mem::take(&mut self.world.backing.docs_mut().claim) {
            Claim::Asked => (Some(self.world.backing.docs().origin.clone()), None),
            Claim::Waiting(origin, mut gathered) if !superseded => {
                gathered.extend(events.iter().cloned());
                (Some(origin), Some(gathered))
            }
            Claim::Landed(events) => (None, Some(events)),
            Claim::Waiting(..) | Claim::None => (None, None),
        };
        self.world.backing.docs_mut().claim = match (&claimant, landed) {
            (Some(origin), gathered) if waiting_now => {
                Claim::Waiting(origin.clone(), gathered.unwrap_or_default())
            }
            (_, Some(events)) => Claim::Landed(events),
            _ => Claim::None,
        };
        let scene_origin = claimant.unwrap_or_else(|| {
            crate::Origin::Document(self.world.backing.docs().scene.root().to_path_buf())
        });
        let mut scene_loaded = false;
        let mut published_paths: Vec<PathBuf> = Vec::new();
        let mut seen_published: BTreeSet<PathBuf> = BTreeSet::new();
        let mut rejected_paths: BTreeSet<PathBuf> = BTreeSet::new();
        {
            let docs = self.world.backing.docs_mut();
            let store = Arc::clone(docs.scene.store());
            let writes = &docs.writes;
            let document = |path: &Path| match writes.author(store.as_ref(), path) {
                Some(output) => crate::Origin::Output(output.to_owned()),
                None => crate::Origin::Document(path.to_path_buf()),
            };
            for event in events {
                match event {
                    Event::Published {
                        path,
                        id,
                        generation,
                    } => {
                        let source = self
                            .runtime
                            .kernel(id)
                            .map(|version| version.source().to_owned())
                            .unwrap_or_default();
                        docs.history
                            .published(id, *generation, &source, document(path));
                        if seen_published.insert(path.clone()) {
                            published_paths.push(path.clone());
                        }
                    }
                    Event::Retired { path, id } => docs.history.retired(id, document(path)),
                    Event::SceneLoaded => scene_loaded = true,
                    Event::Rejected { path, error } => {
                        let canon = store.canonical(path).unwrap_or_else(|_| store.whole(path));
                        rejected_paths.insert(canon);
                        docs.history.refused(
                            path.display().to_string(),
                            error.to_string(),
                            None,
                            document(path),
                        );
                    }
                    Event::SceneRejected(error) => {
                        let subject = docs.scene.root().display().to_string();
                        docs.history.refused(
                            subject,
                            error.to_string(),
                            None,
                            scene_origin.clone(),
                        );
                    }
                    _ => {}
                }
            }
        }
        if !published_paths.is_empty() {
            let store = self.store();
            let root = self.world.backing.docs().scene.root();
            let dir = root.parent().unwrap_or_else(|| Path::new("."));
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
            let root_canon = store.canonical(root).unwrap_or_else(|_| store.whole(root));
            let mut updated: Vec<(PathBuf, String)> = Vec::new();
            let mut seen_landed: BTreeSet<PathBuf> = BTreeSet::new();
            let mut skipped_whole: BTreeSet<PathBuf> = BTreeSet::new();
            let mut accepted_whole: BTreeSet<PathBuf> = BTreeSet::new();
            let mut note = |path: &Path, expected: Option<Option<Stamp>>| {
                let whole = store.whole(path);
                if skipped_whole.contains(&whole) || accepted_whole.contains(&whole) {
                    return;
                }
                let Ok(landed) =
                    super::compose::composable_within(store, dir, &home, &package_dirs, &whole)
                else {
                    skipped_whole.insert(whole);
                    return;
                };
                if landed == root_canon
                    || landed.extension().and_then(|e| e.to_str()) == Some("replay")
                    || rejected_paths.contains(&landed)
                    || seen_landed.contains(&landed)
                {
                    skipped_whole.insert(whole);
                    return;
                }
                if let Some(stamp) = expected
                    && store.stamp(path) != stamp
                {
                    return;
                }
                if let Ok((text, _)) = store.document_with_text(&landed) {
                    seen_landed.insert(landed.clone());
                    accepted_whole.insert(whole);
                    updated.push((landed, (*text).clone()));
                }
            };
            let mut root_published = false;
            for path in &published_paths {
                let canon = store.canonical(path).unwrap_or_else(|_| store.whole(path));
                if canon == root_canon {
                    root_published = true;
                } else {
                    note(path, None);
                    for (dep, stamp) in self.world.backing.docs().scene.depends_of(path) {
                        note(dep, Some(stamp));
                    }
                }
            }
            if root_published
                && let Some(scene_text) = self.world.backing.docs().scene.text()
                && let Some(reached) = super::project::reached_documents(
                    store,
                    &root_canon,
                    scene_text,
                    self.world.backing.docs().scene.library(),
                )
            {
                let docs = self.world.backing.docs();
                for dep in reached {
                    let has_refused = docs
                        .kernels
                        .ids_of(&dep)
                        .iter()
                        .any(|id| docs.kernels.refused(id).is_some());
                    if !has_refused {
                        note(&dep, None);
                    }
                }
            }
            let docs = self.world.backing.docs_mut();
            for (path, text) in updated {
                docs.accepted.insert(path, text);
            }
        }
        if scene_loaded {
            let text = self
                .world
                .backing
                .docs()
                .scene
                .text()
                .unwrap_or_default()
                .to_owned();
            let loaded = self.loaded_documents();
            let placed_set: BTreeSet<PathBuf> = {
                let store = self.store();
                self.world
                    .backing
                    .docs()
                    .scene
                    .placed()
                    .filter_map(|(path, _)| self.composable(&store.whole(path)).ok())
                    .collect()
            };
            let docs = self.world.backing.docs_mut();
            for (path, body) in &loaded {
                if rejected_paths.contains(path) {
                    continue;
                }
                if placed_set.contains(path) || !docs.accepted.contains_key(path) {
                    docs.accepted.insert(path.clone(), body.clone());
                }
            }
            docs.history.scene(&text, &loaded, scene_origin);
        }
    }

    fn loaded_documents(&self) -> Vec<(PathBuf, String)> {
        let store = self.store();
        let docs = self.world.backing.docs();
        let root = docs.scene.root();
        let root_canon = store.canonical(root).unwrap_or_else(|_| store.whole(root));
        let mut loaded: Vec<(PathBuf, String)> = docs
            .scene
            .placed()
            .chain(docs.kernels.stamps())
            .chain(docs.scene.depends())
            .filter(|(path, stamp)| *path != root && stamp.is_some())
            .filter_map(|(path, stamp)| {
                let landed = self.composable(&store.whole(path)).ok()?;
                if landed == root_canon {
                    return None;
                }
                let text = store.read_text(path).ok()?;
                let unchanged = store.stamp(path) == stamp;
                let parses = store.document(path).is_ok();
                (unchanged && parses).then_some((landed, text))
            })
            .collect();
        if let Some(scene_text) = docs.scene.text()
            && let Some(reached) = super::project::reached_documents(
                store,
                &root_canon,
                scene_text,
                docs.scene.library(),
            )
        {
            for path in reached {
                if let Ok(landed) = self.composable(&store.whole(&path))
                    && landed != root_canon
                    && landed.extension().and_then(|e| e.to_str()) != Some("replay")
                    && !loaded.iter().any(|(seen, _)| *seen == landed)
                    && store.document(&landed).is_ok()
                    && let Ok(text) = store.read_text(&landed)
                {
                    loaded.push((landed, text));
                }
            }
        }
        loaded.sort_by(|a, b| a.0.cmp(&b.0));
        loaded.dedup_by(|a, b| a.0 == b.0);
        loaded
    }

    /// Every local `.ent` or `.esn` document under the scene's directory
    /// (other than the root scene itself) reached by the running scene, as
    /// `(relative_path, text)` sorted by path. Uses the last accepted text
    /// when an unread or refused edit waits on disk.
    fn snapshot_documents(&self) -> Vec<(PathBuf, String)> {
        let docs = self.world.backing.docs();
        let Some(scene_text) = docs.scene.text() else {
            return Vec::new();
        };
        let store = self.store();
        let root = docs.scene.root();
        let root_canon = store.canonical(root).unwrap_or_else(|_| store.whole(root));
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));

        let mut stamps: BTreeMap<PathBuf, Option<Stamp>> = BTreeMap::new();
        for (path, stamp) in docs
            .scene
            .placed()
            .chain(docs.kernels.stamps())
            .chain(docs.scene.depends())
        {
            if let Ok(landed) = self.composable(&store.whole(path))
                && landed != root_canon
                && landed.extension().and_then(|e| e.to_str()) != Some("replay")
            {
                stamps.entry(landed).or_insert(stamp);
            }
        }

        // Walk the running scene's transitive `use` and placed-graph closure
        // over accepted texts so pure-helper `.ent` files are always included
        // even when a broken edit waits on disk.
        let mut candidates: BTreeSet<PathBuf> = stamps.keys().cloned().collect();
        let overlay_entries: Vec<(PathBuf, String)> = docs
            .accepted
            .iter()
            .map(|(p, t)| (p.clone(), t.clone()))
            .collect();
        let overlay = Overlay::new(store, &overlay_entries);
        if let Some(reached) = super::project::reached_documents(
            &overlay,
            &root_canon,
            scene_text,
            docs.scene.library(),
        ) {
            for path in reached {
                if let Ok(landed) = self.composable(&store.whole(&path))
                    && landed != root_canon
                    && landed.extension().and_then(|e| e.to_str()) != Some("replay")
                {
                    candidates.insert(landed);
                }
            }
        }

        let mut out: Vec<(PathBuf, String)> = Vec::new();
        for landed in candidates {
            let Ok(rel) = landed.strip_prefix(&home) else {
                continue;
            };
            let stale_on_disk = stamps
                .get(&landed)
                .is_some_and(|known| known.is_some() && store.stamp(&landed) != *known);
            let text = docs
                .accepted
                .get(&landed)
                .cloned()
                .or_else(|| docs.history.latest_text(&landed).map(str::to_owned))
                .or_else(|| {
                    (!stale_on_disk && store.document(&landed).is_ok())
                        .then(|| store.read_text(&landed).ok())
                        .flatten()
                });
            if let Some(text) = text {
                out.push((rel.to_path_buf(), text));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.dedup_by(|a, b| a.0 == b.0);
        out
    }
}
