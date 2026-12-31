//! Incremental and batch Kernel hot-publishing, retirement, shadow trial
//! sandboxing, and source diagnostic placement.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::Event;
use entelechy_documents::store::Store;
use entelechy_kernel::{Expect, KernelId};

use super::project::is_code_document;
use super::{Claim, Session};
use crate::{Limits, Publishing, PublishingBatch, PublishingItem};

impl Session {
    /// The events of the later sync on which a request's claimed scene
    /// landed, taken once. Empty when it landed on the request's own sync.
    pub fn take_landing(&mut self) -> Option<Vec<Event>> {
        let docs = self.world.backing.docs_mut();
        match std::mem::take(&mut docs.claim) {
            Claim::Landed(events) => Some(events),
            other => {
                docs.claim = other;
                None
            }
        }
    }

    /// Starts [`Session::publish_source`] without waiting: compiles (or
    /// refuses) now, prepares where replacements prepare
    /// ([`Session::set_background`]). [`Session::publishing`] finishes it.
    pub fn publish_later(
        &mut self,
        source: &str,
        expect: Expect,
    ) -> Result<Publishing, crate::Diagnostic> {
        let compiled = {
            let docs = self.world.backing.docs();
            docs.scene.compile_source(source, &docs.kernels)
        };
        match compiled {
            Ok(module) => Ok(Publishing {
                ticket: self.runtime.prepare_later(module, source.to_owned()),
                expect,
                source: source.to_owned(),
            }),
            Err(error) => {
                self.refused_source(source, &error);
                Err(error)
            }
        }
    }

    /// Finishes [`Session::publish_later`] once prepared: published under
    /// its expectation, or refused; `None` while preparing.
    pub fn publishing(
        &mut self,
        publishing: &Publishing,
    ) -> Option<Result<Arc<entelechy_kernel::KernelVersion>, crate::Diagnostic>> {
        let prepared = self.runtime.poll(publishing.ticket)?;
        let published = prepared
            .map_err(|e| crate::Diagnostic::new(e.to_string()))
            .and_then(|candidate| {
                self.runtime
                    .publish(candidate, publishing.expect)
                    .map_err(|e| crate::Diagnostic::new(e.to_string()))
            });
        match &published {
            Ok(version) => {
                let docs = self.world.backing.docs_mut();
                docs.history.published(
                    version.id(),
                    version.generation(),
                    &publishing.source,
                    docs.origin.clone(),
                );
            }
            Err(error) => self.refused_source(&publishing.source, error),
        }
        Some(published)
    }

    fn refused_source(&mut self, source: &str, error: &crate::Diagnostic) {
        let subject = entelechy_language::parse_document(source)
            .ok()
            .and_then(|document| document.kernels.first().and_then(|k| k.id.clone()))
            .map_or_else(|| "a Kernel".to_owned(), |id| id.value);
        let docs = self.world.backing.docs_mut();
        docs.history.refused(
            subject,
            error.to_string(),
            Some(source),
            docs.origin.clone(),
        );
    }

    /// Publishes a source holding exactly one Kernel, outside any
    /// document. Documents own ids: one that later defines the id
    /// republishes it.
    pub fn publish_source(
        &mut self,
        source: &str,
        expect: Expect,
    ) -> Result<Arc<entelechy_kernel::KernelVersion>, crate::Diagnostic> {
        let publishing = self.publish_later(source, expect)?;
        loop {
            if let Some(published) = self.publishing(&publishing) {
                return published;
            }
            self.wait_a_turn();
        }
    }

    /// Starts an atomic multi-Kernel publish without waiting: compiles every
    /// source up-front (refusing the whole batch if any fails or duplicates a
    /// Kernel id) and prepares all modules off the frame thread.
    /// [`Session::publishing_batch`] finishes the atomic swap once every item
    /// has prepared.
    pub fn publish_batch_later(
        &mut self,
        sources: &[(String, Expect)],
    ) -> Result<PublishingBatch, crate::Diagnostic> {
        if sources.is_empty() {
            return Err(crate::Diagnostic::new(
                "`sources` must contain at least one Kernel source",
            ));
        }
        let mut compiled = Vec::with_capacity(sources.len());
        let mut seen_ids = std::collections::BTreeSet::new();
        for (source, expect) in sources {
            let res = {
                let docs = self.world.backing.docs();
                docs.scene.compile_source(source, &docs.kernels)
            };
            match res {
                Ok(module) => {
                    if !seen_ids.insert(module.manifest.id.clone()) {
                        let err = crate::Diagnostic::new(format!(
                            "duplicate Kernel `{}` in atomic publish batch",
                            module.manifest.id
                        ));
                        self.refused_source(source, &err);
                        return Err(err);
                    }
                    compiled.push((module, source.clone(), *expect));
                }
                Err(error) => {
                    self.refused_source(source, &error);
                    return Err(error);
                }
            }
        }
        let items = compiled
            .into_iter()
            .map(|(module, source, expect)| {
                let ticket = self.runtime.prepare_later(module, source.clone());
                PublishingItem {
                    ticket,
                    expect,
                    source,
                    prepared: None,
                }
            })
            .collect();
        Ok(PublishingBatch { items })
    }

    /// Polls an in-flight [`PublishingBatch`]; returns `None` while any item
    /// is still preparing. Once every item finishes preparing, either swaps
    /// every Kernel atomically via [`Runtime::publish_all`] or refuses the
    /// entire batch leaving all previously running versions intact.
    pub fn publishing_batch(
        &mut self,
        batch: &mut PublishingBatch,
    ) -> Option<Result<Vec<Arc<entelechy_kernel::KernelVersion>>, crate::Diagnostic>> {
        for item in &mut batch.items {
            if item.prepared.is_none()
                && let Some(res) = self.runtime.poll(item.ticket)
            {
                item.prepared = Some(res.map_err(|e| e.to_string()));
            }
        }
        if batch.items.iter().any(|item| item.prepared.is_none()) {
            return None;
        }
        let mut candidates = Vec::with_capacity(batch.items.len());
        let mut sources = Vec::with_capacity(batch.items.len());
        for item in &mut batch.items {
            match item.prepared.take().expect("all items prepared") {
                Ok(candidate) => {
                    candidates.push((candidate, item.expect));
                    sources.push(item.source.clone());
                }
                Err(msg) => {
                    let err = crate::Diagnostic::new(msg);
                    self.refused_source(&item.source, &err);
                    return Some(Err(err));
                }
            }
        }
        match self.runtime.publish_all(candidates) {
            Ok(versions) => {
                let docs = self.world.backing.docs_mut();
                for (version, source) in versions.iter().zip(&sources) {
                    docs.history.published(
                        version.id(),
                        version.generation(),
                        source,
                        docs.origin.clone(),
                    );
                }
                Some(Ok(versions))
            }
            Err(stale) => {
                let err = crate::Diagnostic::new(stale.to_string());
                if let Some(first) = sources.first() {
                    self.refused_source(first, &err);
                }
                Some(Err(err))
            }
        }
    }

    /// Compiles, validates, prepares, and atomically publishes several Kernels
    /// together: all swap in one revision or none do.
    pub fn publish_sources(
        &mut self,
        sources: &[(String, Expect)],
    ) -> Result<Vec<Arc<entelechy_kernel::KernelVersion>>, crate::Diagnostic> {
        let mut batch = self.publish_batch_later(sources)?;
        loop {
            if let Some(published) = self.publishing_batch(&mut batch) {
                return published;
            }
            self.wait_a_turn();
        }
    }

    /// Prepares `source`, one Kernel, without publishing it. It sees its
    /// own and `use`d declarations, then the scene's shared ones.
    pub fn prepare_source(
        &self,
        source: &str,
    ) -> Result<entelechy_kernel::Candidate, crate::Diagnostic> {
        let docs = self.world.backing.docs();
        docs.scene
            .prepare_source(source, &docs.kernels, &self.runtime)
    }

    /// Retires a published Kernel; returns whether one was registered.
    pub fn retire_kernel(&mut self, id: &KernelId) -> bool {
        let docs = self.world.backing.docs_mut();
        let retired = docs.kernels.retire_kernel(id, &mut self.runtime);
        if retired {
            docs.history.retired(id, docs.origin.clone());
        }
        retired
    }

    /// Opens an isolated shadow session over in-memory document `changes`
    /// without touching the underlying store or mutating this session.
    ///
    /// Changes are checked first; a compile/check refusal returns
    /// `Ok(Err(refusal))` before opening a shadow runtime. When
    /// `!fresh_state` and this session has already evaluated, its committed
    /// `<~` state is restored into the shadow under `context`.
    pub fn shadow_for(
        &mut self,
        changes: &[(PathBuf, String)],
        fresh_state: bool,
        context: &entelechy_kernel::Context,
    ) -> Result<Result<crate::ShadowOpen, crate::Refusal>, String> {
        let (snapshot, snap_err) = if !fresh_state && self.has_evaluated {
            match self.snapshot() {
                Ok(snap) => (Some(snap), None),
                Err(why) => (None, Some(why)),
            }
        } else {
            (None, None)
        };
        let opened = self.shadow_for_with_snapshot(changes, snapshot.as_ref(), context)?;
        Ok(opened.map(|mut shadow| {
            if shadow.state_warning.is_none() {
                shadow.state_warning = snap_err;
            }
            shadow
        }))
    }

    /// Opens an isolated in-memory shadow session like [`Session::shadow_for`],
    /// reusing a caller-captured `snapshot` so multi-branch speculative trials
    /// fork from the exact same live `<~` world state without re-snapshotting.
    pub fn shadow_for_with_snapshot(
        &mut self,
        changes: &[(PathBuf, String)],
        snapshot: Option<&crate::Snapshot>,
        context: &entelechy_kernel::Context,
    ) -> Result<Result<crate::ShadowOpen, crate::Refusal>, String> {
        self.shadow_for_with_snapshot_and_fields(changes, &[], snapshot, context)
    }

    /// Like [`Session::shadow_for_with_snapshot`], additionally staging binary
    /// `.field` Typed Field assets into the shadow overlay before verification.
    pub fn shadow_for_with_snapshot_and_fields(
        &mut self,
        changes: &[(PathBuf, String)],
        fields: &[(PathBuf, Vec<u8>)],
        snapshot: Option<&crate::Snapshot>,
        context: &entelechy_kernel::Context,
    ) -> Result<Result<crate::ShadowOpen, crate::Refusal>, String> {
        let (landed, landed_fields) = if changes.is_empty() && fields.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            match self.check_documents_with_fields(changes, fields) {
                Ok(pair) => pair,
                Err(refusal) => return Ok(Err(refusal)),
            }
        };

        let (base_store, root, library, overrides, params, grants, fusion, window, backend, words) = {
            let docs = self.world.backing.docs();
            (
                Arc::clone(docs.scene.store()),
                docs.scene.root().to_path_buf(),
                docs.scene.library().map(Path::to_path_buf),
                docs.scene.overrides().clone(),
                docs.scene.params().clone(),
                *self.runtime.grants(),
                self.fusion(),
                self.window(),
                self.runtime.backend_name(),
                self.runtime.host().budget_words(),
            )
        };

        let kept = Arc::new(entelechy_documents::store::Kept::new(base_store));
        for (path, text) in &landed {
            kept.write(path, text.as_bytes())
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        for (path, bytes) in &landed_fields {
            kept.write(path, bytes)
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let store: Arc<dyn Store> = kept;

        let backend_choice = match backend {
            "cpu" | "jit" | "native" | "aot" | "gpu" => backend,
            _ => "best",
        };
        let limits = Limits {
            words,
            ..Limits::default()
        };
        let built = Self::build(backend_choice, limits, entelechy_gpu::Wait::blocking())?;
        let mut shadow = Self::open_in(store, &root, library.as_deref(), built.runtime);
        shadow.runtime.set_grants(grants);
        shadow.set_fusion(fusion);
        shadow.set_window(window);
        shadow.start_from_nothing_saved();
        if !overrides.inputs.is_empty() || !overrides.outputs.is_empty() {
            let _ = shadow.place(overrides);
        }

        let events = shadow.sync_settled();
        if shadow.graph().is_none() {
            let refusal = events
                .into_iter()
                .find_map(|event| match event {
                    Event::SceneRejected(diagnostic) => Some(crate::Refusal {
                        path: root.clone(),
                        diagnostic,
                    }),
                    Event::Rejected { path, error } => Some(crate::Refusal {
                        path,
                        diagnostic: error,
                    }),
                    _ => None,
                })
                .unwrap_or_else(|| crate::Refusal {
                    path: root.clone(),
                    diagnostic: crate::Diagnostic::new("shadow scene failed to load"),
                });
            return Ok(Err(refusal));
        }
        // Reject malformed data-input edits (e.g. bad CSV/JSON columns, types,
        // or sibling lookup tables) in shadow before they touch disk or live.
        let shadow_store = shadow.store();
        for event in &events {
            if let Event::Rejected { path, error } = event {
                let rej_canon = shadow_store
                    .canonical(path)
                    .unwrap_or_else(|_| shadow_store.whole(path));
                let matches_changed = landed.iter().any(|(changed, _)| {
                    let ch_canon = shadow_store
                        .canonical(changed)
                        .unwrap_or_else(|_| shadow_store.whole(changed));
                    ch_canon == rej_canon
                        || (!is_code_document(&ch_canon)
                            && ch_canon.parent().is_some()
                            && ch_canon.parent() == rej_canon.parent())
                }) || landed_fields.iter().any(|(changed, _)| {
                    let ch_canon = shadow_store
                        .canonical(changed)
                        .unwrap_or_else(|_| shadow_store.whole(changed));
                    ch_canon == rej_canon
                });
                if matches_changed {
                    let mut diagnostic = error.clone();
                    if diagnostic.at.is_none()
                        && let Some(line_no) = parse_leading_line_number(&diagnostic.message)
                    {
                        diagnostic.at = Some((line_no, 1));
                    }
                    return Ok(Err(crate::Refusal {
                        path: path.clone(),
                        diagnostic,
                    }));
                }
            }
        }

        // Carry over only live parameter overrides that the candidate scene still
        // declares with a compatible type (matching live hot-reload retention in
        // `Scene::sync`, so clearing or replacing a scene never fails compile on
        // removed params).
        let mut carried_param = false;
        for (name, value) in params {
            if shadow.set_param(&name, value).is_ok() {
                carried_param = true;
            }
        }
        if carried_param {
            shadow.claim_scene();
            let _ = shadow.sync_settled();
        }

        let mut state_warning = None;
        if let Some(snap) = snapshot
            && let Err(why) = shadow.restore(
                snap,
                crate::Laws::Current,
                crate::Structure::Current,
                context,
            )
        {
            state_warning = Some(why);
        }

        Ok(Ok(crate::ShadowOpen {
            session: shadow,
            state_warning,
        }))
    }
}

pub(super) fn mended_in(
    store: &dyn Store,
    fix: &crate::Fix,
    landed: &[(PathBuf, String)],
) -> crate::Fix {
    let at = store
        .canonical(&fix.document)
        .unwrap_or_else(|_| fix.document.clone());
    let text = landed
        .iter()
        .find(|(path, _)| *path == at)
        .and_then(|(_, text)| {
            let edit = entelechy_scene::edit::Edit {
                target: entelechy_scene::edit::Target::Statement {
                    kind: entelechy_scene::edit::StatementKind::Use,
                    name: fix.using.clone(),
                },
                text: Some(fix.item()),
            };
            entelechy_scene::edit::edit(text, &[edit]).ok()
        });
    crate::Fix {
        text,
        ..fix.clone()
    }
}

pub(super) fn placed(
    store: &dyn Store,
    line: &str,
    root: &Path,
    written: &[(PathBuf, String)],
) -> crate::Refusal {
    let resolve = |candidate: &str| -> Option<PathBuf> {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            return None;
        }
        let raw = Path::new(trimmed);
        let path = store.whole(raw);
        if store.kind(&path) == Some(entelechy_documents::store::Kind::File) {
            return Some(store.canonical(&path).unwrap_or(path));
        }
        if raw.is_relative()
            && let Some(base) = root.parent()
        {
            let relative = store.whole(&base.join(raw));
            if store.kind(&relative) == Some(entelechy_documents::store::Kind::File) {
                return Some(store.canonical(&relative).unwrap_or(relative));
            }
        }
        None
    };
    let document = |named: &str| {
        if let Some(found) = resolve(named) {
            return found;
        }
        // A document that failed while `use`d by another is prefixed as
        // `user.esn:/path/used.ent` or `user.esn: /path/used.ent`. Scan
        // right-to-left so Windows drive colons (`C:\...`) inside the used
        // path are skipped.
        if let Some(found) = named
            .rmatch_indices(':')
            .find_map(|(colon, _)| resolve(&named[colon + 1..]))
        {
            return found;
        }
        written
            .iter()
            .map(|(path, _)| path)
            .find(|path| {
                path.extension().is_some_and(|e| e == "esn")
                    && path.file_stem().is_some_and(|stem| stem == named.trim())
            })
            .cloned()
            .unwrap_or_else(|| root.to_path_buf())
    };
    // Scan the whole line for `:line:column:` before peeling `<file>: `
    // prefixes so chained `scene.esn: used.ent:151:9: msg` resolves `used.ent`.
    let bytes = line.as_bytes();
    let mut at = None;
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let rest = &line[i + 1..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() && rest[digits.len()..].starts_with(':') {
                let after = &rest[digits.len() + 1..];
                let column: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !column.is_empty() && after[column.len()..].starts_with(':') {
                    at = Some((
                        i,
                        digits.parse().unwrap_or(1),
                        column.parse().unwrap_or(1),
                        after[column.len() + 1..].trim().to_owned(),
                    ));
                    break;
                }
            }
        }
    }
    if let Some((end, line_no, column, message)) = at {
        return crate::Refusal {
            path: document(&line[..end]),
            diagnostic: crate::Diagnostic {
                message,
                at: Some((line_no, column)),
                fix: None,
            },
        };
    }
    let mut best: Option<(PathBuf, &str)> = None;
    for (i, _) in line.match_indices(": ") {
        if i == 0 {
            continue;
        }
        let prefix = &line[..i];
        let found = resolve(prefix).or_else(|| {
            prefix
                .rmatch_indices(':')
                .find_map(|(colon, _)| resolve(&prefix[colon + 1..]))
        });
        if let Some(path) = found {
            best = Some((path, line[i + 2..].trim()));
        }
    }
    if let Some((path, message)) = best {
        return crate::Refusal {
            path,
            diagnostic: crate::Diagnostic::new(message),
        };
    }
    crate::Refusal {
        path: root.to_path_buf(),
        diagnostic: crate::Diagnostic::new(line),
    }
}

fn parse_leading_line_number(msg: &str) -> Option<u32> {
    let rest = msg.trim_start().strip_prefix("line ")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let n = digits.parse::<u32>().ok()?;
    (n >= 1).then_some(n)
}
