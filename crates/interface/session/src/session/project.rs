//! Living project/capsule directory inspection, storage mode & display URIs,
//! staged drafts, and project-scoped path helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::store::Store;
use entelechy_kernel::KernelId;

use super::Session;
use crate::{Event, SessionError};

/// Resolves `path` (relative to `dir` or whole) strictly under `home` and
/// outside every directory in `package_dirs`.
pub(super) fn project_path_within(
    store: &dyn Store,
    dir: &Path,
    home: &Path,
    package_dirs: &[PathBuf],
    path: &Path,
) -> Result<PathBuf, String> {
    let joined = if path.is_absolute()
        || (!home.as_os_str().is_empty() && home != Path::new(".") && path.starts_with(home))
    {
        path.to_path_buf()
    } else {
        dir.join(path)
    };
    let wanted = store.whole(&joined);
    let mut existing = wanted.clone();
    let mut rest = Vec::new();
    while store.kind(&existing).is_none() {
        let (Some(up), Some(name)) = (existing.parent(), existing.file_name()) else {
            break;
        };
        rest.push(name.to_owned());
        existing = up.to_path_buf();
    }
    let mut landed = store.canonical(&existing).unwrap_or(existing);
    for name in rest.iter().rev() {
        landed.push(name);
    }
    if !landed.starts_with(home) {
        return Err(format!(
            "`{}` is outside the scene's directory `{}`: a compose writes the scene's documents there and nowhere else",
            path.display(),
            home.display()
        ));
    }
    for packages in package_dirs {
        if landed.starts_with(packages) {
            return Err(format!(
                "`{}` is in the package directory `{}`: a package is kept as it was found, not composed",
                path.display(),
                packages.display()
            ));
        }
    }
    Ok(landed)
}

pub(super) fn is_code_document(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ent" | "esn" | "replay")
    )
}

pub(super) fn is_field_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("field"))
}

pub(super) fn is_binary_asset_extension(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some(
            "png"
                | "jpg"
                | "jpeg"
                | "ktx2"
                | "dds"
                | "ppm"
                | "pgm"
                | "field"
                | "wav"
                | "mp3"
                | "ogg"
                | "flac"
                | "aac"
                | "m4a"
                | "mid"
                | "midi"
                | "ttf"
                | "otf"
                | "woff"
                | "woff2"
                | "glb"
                | "gltf"
                | "bin"
                | "bundle"
                | "ebnpz"
        )
    )
}

impl Session {
    /// Relative paths (forward slashes) currently written in the topmost
    /// writable [`crate::Kept`] overlay.
    pub fn overlay_relative_paths(&self) -> Vec<String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Vec::new();
        };
        let store = self.store();
        let Some(paths) = store.overlay_paths() else {
            return Vec::new();
        };
        let root = docs.scene.root();
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let mut out: Vec<String> = paths
            .into_iter()
            .filter_map(|p| {
                let canon = store.canonical(&p).unwrap_or_else(|_| store.whole(&p));
                let rel = canon.strip_prefix(&home).ok()?;
                relative_forward(rel)
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Returns the store path of the document that owns published Kernel `id`,
    /// if the session is document-backed and a document defines it.
    pub fn kernel_owner(&self, id: &KernelId) -> Option<PathBuf> {
        self.world
            .backing
            .try_docs()?
            .kernels
            .owner(id)
            .map(Path::to_path_buf)
    }

    /// Returns the scene-relative document path (e.g. `"kernels/fx.ent"` or
    /// `"scene.esn"`) that owns published Kernel `id`, when the session is
    /// document-backed and the owner sits inside the project directory.
    pub fn kernel_owner_relative(&self, id: &KernelId) -> Option<String> {
        let docs = self.world.backing.try_docs()?;
        let store = self.store();
        let dir = docs.scene.root().parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let owner_path = docs.kernels.owner(id)?;
        let canon = store
            .canonical(owner_path)
            .unwrap_or_else(|_| store.whole(owner_path));
        let rel = canon.strip_prefix(&home).ok()?;
        relative_forward(rel)
    }

    /// Reads a UTF-8 file strictly inside the active scene directory by
    /// scene-relative path (including newly adopted or locked overlay files).
    pub fn read_project_relative(&self, relative: &str) -> Result<String, String> {
        let docs = self
            .world
            .backing
            .try_docs()
            .ok_or_else(|| "bundled session has no editable project store".to_owned())?;
        let rel_path = Path::new(relative);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
        {
            return Err(format!("invalid project-relative path `{relative}`"));
        }
        let store = self.store();
        let dir = docs.scene.root().parent().unwrap_or_else(|| Path::new("."));
        let cand = store.whole(&dir.join(rel_path));
        store
            .read_text(&cand)
            .map_err(|e| format!("{relative}: {e}"))
    }

    /// Live non-native Kernels in the runtime whose source differs from (or
    /// has no) owning document — i.e., Kernels live-patched in memory via
    /// [`Session::publish_source`] / `publish`.
    pub fn in_memory_kernels(&self) -> Vec<crate::InMemoryKernel> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Vec::new();
        };
        let store = self.store();
        let root = docs.scene.root();
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let mut out = Vec::new();
        for version in self.runtime.kernels() {
            if version.native().is_some() {
                continue;
            }
            let id = version.id();
            if docs.kernels.published_source(id).map(str::trim) == Some(version.source().trim()) {
                continue;
            }
            let owner = docs.kernels.owner(id).and_then(|owner_path| {
                let canon = store
                    .canonical(owner_path)
                    .unwrap_or_else(|_| store.whole(owner_path));
                let rel = canon.strip_prefix(&home).ok()?;
                relative_forward(rel)
            });
            out.push(crate::InMemoryKernel {
                id: id.to_string(),
                generation: version.generation().0,
                owner,
                source: version.source().to_owned(),
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// Complete portable snapshot of all project documents (`.esn`, `.ent`,
    /// `.replay`) under the scene directory, local asset paths referenced by
    /// the scene, and any live in-memory `publish`ed Kernels.
    ///
    /// When `include_published` is true, any live in-memory `publish`ed Kernel
    /// whose owner belongs to the project is AST-accurately folded into that
    /// document's returned text; any Kernel that cannot be folded (e.g.
    /// unowned) stays in `in_memory_kernels`.
    pub fn project_documents(
        &self,
        include_published: bool,
    ) -> Result<crate::ProjectSnapshot, String> {
        struct SyncGuard<'a>(&'a dyn Store);
        impl Drop for SyncGuard<'_> {
            fn drop(&mut self) {
                self.0.sync_ends();
            }
        }

        let Some(docs) = self.world.backing.try_docs() else {
            return Err("bundled session has no editable project store".to_owned());
        };
        let store = self.store();
        store.sync_begins();
        let _sync_guard = SyncGuard(store);
        let root = docs.scene.root();
        let root_canon = store.canonical(root).unwrap_or_else(|_| store.whole(root));
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let package_dirs: Vec<PathBuf> = store
            .packages()
            .iter()
            .map(|p| store.canonical(p).unwrap_or_else(|_| store.whole(p)))
            .collect();
        let accept_composable = |path: &Path| -> Option<PathBuf> {
            let whole = store.whole(path);
            let landed = project_path_within(store, dir, &home, &package_dirs, &whole).ok()?;
            if is_code_document(&landed) || self.is_declared_text_input(&landed) {
                Some(landed)
            } else {
                None
            }
        };
        let root_relative = root_canon
            .strip_prefix(&home)
            .ok()
            .and_then(relative_forward)
            .unwrap_or_else(|| {
                root.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scene.esn".to_owned())
            });
        let scene_text = self
            .scene_text()
            .map_err(|e| format!("{}: {e}", root.display()))?;
        let memory_backed = self.is_memory_backed();

        let mut candidates: BTreeSet<PathBuf> = BTreeSet::new();
        candidates.insert(root_canon.clone());
        for (path, _) in docs
            .scene
            .placed()
            .chain(docs.kernels.stamps())
            .chain(docs.scene.depends())
        {
            if let Some(landed) = accept_composable(path) {
                candidates.insert(landed);
            }
        }
        if let Some(reached) =
            reached_documents(store, &root_canon, &scene_text, docs.scene.library())
        {
            for path in reached {
                if let Some(landed) = accept_composable(&path) {
                    candidates.insert(landed);
                }
            }
        }
        // Collect `.replay` files in the project root or `tests/` that belong
        // to this scene (or all replays under an in-memory stage).
        let mut replay_dirs = vec![home.clone()];
        let tests_dir = home.join("tests");
        if store.kind(&tests_dir) == Some(entelechy_documents::store::Kind::Dir) {
            replay_dirs.push(tests_dir);
        }
        for rdir in replay_dirs {
            let Ok(entries) = store.list(&rdir) else {
                continue;
            };
            for entry in entries {
                if entry.extension().and_then(|e| e.to_str()) != Some("replay") {
                    continue;
                }
                if store.kind(&entry) != Some(entelechy_documents::store::Kind::File) {
                    continue;
                }
                let Some(landed) = accept_composable(&entry) else {
                    continue;
                };
                if memory_backed {
                    candidates.insert(landed);
                    continue;
                }
                if let Ok(text) = store.read_text(&landed) {
                    let base = landed.parent().unwrap_or(&home);
                    if let Ok(rep) = crate::replay::parse(&text, base) {
                        let target = store
                            .canonical(&rep.scene)
                            .unwrap_or_else(|_| store.whole(&rep.scene));
                        if target == root_canon {
                            candidates.insert(landed);
                        }
                    }
                }
            }
        }

        let mut documents: Vec<crate::ProjectDocument> = Vec::new();
        for landed in candidates {
            let Ok(rel_path) = landed.strip_prefix(&home) else {
                continue;
            };
            let Some(relative) = relative_forward(rel_path) else {
                continue;
            };
            if self.allowed_read(&landed).is_err() {
                continue;
            }
            let Ok(text) = store.read_text(&landed) else {
                continue;
            };
            documents.push(crate::ProjectDocument {
                relative,
                path: landed,
                text,
            });
        }
        // Put the root scene document first, then sort the rest deterministically.
        documents.sort_by(|a, b| {
            let a_root = a.relative == root_relative;
            let b_root = b.relative == root_relative;
            b_root
                .cmp(&a_root)
                .then_with(|| a.relative.cmp(&b.relative))
        });

        // Collect local data assets (inside `home`, outside package dirs).
        let files = docs.scene.files();
        let asset_paths = files
            .assets
            .iter()
            .map(|a| &a.path)
            .chain(files.fonts.iter().map(|f| &f.path))
            .chain(files.sequences.iter().map(|(_, p, _, _)| p))
            .chain(files.checks.iter().map(|(_, p)| p))
            .chain(files.files.iter().map(|(_, p)| p))
            .chain(files.outlines.iter().map(|(_, p)| p))
            .chain(files.file_nodes.iter().map(|n| &n.dir))
            .chain(files.field_nodes.iter().map(|n| &n.dir));
        let mut assets_set: BTreeSet<String> = BTreeSet::new();
        for p in asset_paths {
            let canon = store.canonical(p).unwrap_or_else(|_| store.whole(p));
            if package_dirs.iter().any(|pkg| canon.starts_with(pkg)) {
                continue;
            }
            if let Ok(rel) = canon.strip_prefix(&home)
                && let Some(rel_str) = relative_forward(rel)
                && !rel_str.is_empty()
                && !documents.iter().any(|d| d.relative == rel_str)
            {
                assets_set.insert(rel_str);
            }
        }
        let assets: Vec<String> = assets_set.into_iter().collect();

        // Collect declared scene-local editable text inputs (e.g. `recipe.txt`,
        // `data/themes.csv`, organ `editable_defaults`) for inspection & export.
        let mut editable_paths: BTreeSet<PathBuf> = BTreeSet::new();
        if let Some(organ) = &docs.organ {
            for rel in &organ.editable_defaults {
                let cand = store.whole(&home.join(rel));
                let canon = store.canonical(&cand).unwrap_or(cand);
                if canon.starts_with(&home)
                    && !package_dirs.iter().any(|pkg| canon.starts_with(pkg))
                    && !is_code_document(&canon)
                    && !is_binary_asset_extension(&canon)
                {
                    editable_paths.insert(canon);
                }
            }
        }
        for asset in &files.assets {
            let canon = store
                .canonical(&asset.path)
                .unwrap_or_else(|_| store.whole(&asset.path));
            if canon.starts_with(&home)
                && !package_dirs.iter().any(|pkg| canon.starts_with(pkg))
                && !is_code_document(&canon)
                && !is_binary_asset_extension(&canon)
            {
                editable_paths.insert(canon);
            }
        }
        let mut editable_inputs: Vec<crate::ProjectDocument> = Vec::new();
        for canon in editable_paths {
            let Ok(rel) = canon.strip_prefix(&home) else {
                continue;
            };
            let Some(relative) = relative_forward(rel) else {
                continue;
            };
            if self.allowed_read(&canon).is_err() {
                continue;
            }
            if let Ok(text) = store.read_text(&canon) {
                editable_inputs.push(crate::ProjectDocument {
                    relative,
                    path: canon,
                    text,
                });
            }
        }
        editable_inputs.sort_by(|a, b| a.relative.cmp(&b.relative));

        // Collect declared scene-local binary Typed Field (`.field`) inputs.
        let mut field_inputs: Vec<crate::ProjectFieldInput> = Vec::new();
        let mut seen_fields: BTreeSet<String> = BTreeSet::new();
        for asset in &files.assets {
            if asset.bytes {
                continue;
            }
            let canon = store
                .canonical(&asset.path)
                .unwrap_or_else(|_| store.whole(&asset.path));
            if is_field_file(&canon)
                && canon.starts_with(&home)
                && !package_dirs.iter().any(|pkg| canon.starts_with(pkg))
                && let Ok(rel) = canon.strip_prefix(&home)
                && let Some(relative) = relative_forward(rel)
                && seen_fields.insert(relative.clone())
            {
                field_inputs.push(crate::ProjectFieldInput {
                    name: asset.name.clone(),
                    relative,
                    path: canon,
                });
            }
        }
        field_inputs.sort_by(|a, b| a.relative.cmp(&b.relative));

        // Detect live in-memory `publish`ed Kernels and optionally fold owned ones.
        let mut folded_kernels = Vec::new();
        let mut in_memory_kernels = Vec::new();
        for kernel in self.in_memory_kernels() {
            let mut folded = false;
            if include_published
                && let Some(owner) = &kernel.owner
                && let Some(doc) = documents.iter_mut().find(|d| d.relative == *owner)
            {
                let edit = entelechy_scene::edit::Edit {
                    target: entelechy_scene::edit::Target::Statement {
                        kind: entelechy_scene::edit::StatementKind::Kernel,
                        name: kernel.id.clone(),
                    },
                    text: Some(kernel.source.clone()),
                };
                if let Ok(updated) = entelechy_scene::edit::edit(&doc.text, &[edit])
                    && entelechy_language::parse_document(&updated).is_ok()
                {
                    doc.text = updated;
                    folded_kernels.push(kernel.id.clone());
                    folded = true;
                }
            }
            if !folded {
                in_memory_kernels.push(kernel);
            }
        }

        let overlay_files = self.overlay_relative_paths();
        let organ = docs.organ.clone();

        Ok(crate::ProjectSnapshot {
            root: root.to_path_buf(),
            root_relative,
            memory_backed,
            organ,
            overlay_files,
            documents,
            editable_inputs,
            field_inputs,
            assets,
            folded_kernels,
            in_memory_kernels,
        })
    }

    /// Reads `path` where the session may read ([`Session::allowed_read`]).
    pub fn read_file(&self, path: &Path) -> Result<String, String> {
        self.allowed_read(path)?;
        self.store()
            .read_text(path)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Writes `bytes` to `path`, whole, where the session may write
    /// ([`Session::allowed_write`]); answers where they landed.
    pub fn write_file(&self, path: &Path, bytes: &[u8]) -> Result<PathBuf, String> {
        let target = self.allowed_write(path)?;
        self.store()
            .write(&target, bytes)
            .map_err(|e| format!("{}: {e}", target.display()))?;
        Ok(target)
    }

    /// Replaces the scene document with `text`, whole, once
    /// [`Session::check_scene`] accepts it; a refusal leaves the document
    /// as it is and is recorded as an attempt
    /// ([`Session::attempts_since`]). The outer error is the store's; the
    /// inner, the refusal.
    pub fn write_scene(
        &mut self,
        text: &str,
    ) -> Result<Result<(), crate::Diagnostic>, SessionError> {
        if let Err(why) = self.check_scene(text) {
            let docs = self.world.backing.docs_mut();
            let subject = docs.scene.root().display().to_string();
            docs.history
                .refused(subject, why.to_string(), Some(text), docs.origin.clone());
            return Ok(Err(why));
        }
        let root = self.world.backing.docs().scene.root().to_path_buf();
        self.store()
            .write(&root, text.as_bytes())
            .map_err(|e| SessionError::Io(root, e))?;
        self.world.backing.docs_mut().compose_draft = None;
        Ok(Ok(()))
    }

    /// Returns the staged candidate documents from the most recent refused
    /// `compose`, if any.
    pub fn compose_draft(&self) -> Option<&crate::ComposeDraft> {
        self.world.backing.try_docs()?.compose_draft.as_ref()
    }

    /// Replaces the in-memory `compose` draft with `documents` (clearing it
    /// when empty) and returns the stored draft with its content-derived id.
    pub fn set_compose_draft(
        &mut self,
        documents: BTreeMap<PathBuf, crate::DraftDocument>,
    ) -> Option<crate::ComposeDraft> {
        let docs = self.world.backing.try_docs_mut()?;
        if documents.is_empty() {
            docs.compose_draft = None;
            return None;
        }
        let mut combined = String::new();
        for (path, doc) in &documents {
            combined.push_str(&path.to_string_lossy());
            combined.push('\0');
            combined.push_str(&doc.base_version);
            combined.push('\0');
            combined.push_str(&doc.text);
            combined.push('\0');
        }
        let id = format!("{:016x}", entelechy_documents::history::digest(&combined));
        let draft = crate::ComposeDraft { id, documents };
        docs.compose_draft = Some(draft.clone());
        Some(draft)
    }

    /// Clears any staged `compose` draft, returning whether one was active.
    pub fn clear_compose_draft(&mut self) -> bool {
        let Some(docs) = self.world.backing.try_docs_mut() else {
            return false;
        };
        docs.compose_draft.take().is_some()
    }

    /// Wraps this document-backed session's store in an in-memory [`Kept`]
    /// working buffer (if not already wrapped) so subsequent `compose` edits
    /// apply live in memory without overwriting files on disk until
    /// [`Session::save_working_buffer`] is called. Untouched files (such as
    /// external `.ent` edits) continue to hot-reload live from the underlying
    /// store.
    pub fn enable_working_buffer(&mut self) -> bool {
        let Some(docs) = self.world.backing.try_docs_mut() else {
            return false;
        };
        if docs.working_buffer.is_some() {
            return true;
        }
        let base = Arc::clone(docs.scene.store());
        let kept = Arc::new(entelechy_documents::store::Kept::new(base));
        docs.scene
            .replace_store(Arc::clone(&kept) as Arc<dyn Store>);
        docs.kernels.restamp(kept.as_ref());
        docs.working_buffer = Some(kept);
        true
    }

    /// Whether an in-memory [`Kept`] working buffer currently intercepts writes
    /// before explicit [`Session::save_working_buffer`].
    pub fn has_working_buffer(&self) -> bool {
        self.world
            .backing
            .try_docs()
            .is_some_and(|docs| docs.working_buffer.is_some())
    }

    /// Whether the active working buffer holds unsaved in-memory edits that
    /// differ from the underlying disk/base store.
    pub fn is_dirty(&self) -> bool {
        self.world
            .backing
            .try_docs()
            .and_then(|docs| docs.working_buffer.as_ref())
            .is_some_and(|kept| kept.is_dirty())
    }

    /// Flushes all staged in-memory edits from the working buffer back to the
    /// underlying disk/base store, returning the saved paths.
    pub fn save_working_buffer(&mut self) -> Result<Vec<PathBuf>, String> {
        let Some(docs) = self.world.backing.try_docs_mut() else {
            return Err("cannot save: session is bundled or read-only".to_owned());
        };
        let Some(kept) = docs.working_buffer.as_ref().map(Arc::clone) else {
            return Ok(Vec::new());
        };
        let saved = kept
            .flush_to_base()
            .map_err(|e| format!("save failed: {e}"))?;
        docs.scene.restamp_all();
        docs.kernels.restamp(kept.as_ref());
        Ok(saved)
    }

    /// Discards all unsaved edits in the working buffer and reloads the clean
    /// scene from the underlying disk/base store.
    pub fn revert_working_buffer(&mut self) -> Vec<Event> {
        if let Some(kept) = self
            .world
            .backing
            .try_docs()
            .and_then(|docs| docs.working_buffer.as_ref())
            .map(Arc::clone)
        {
            kept.discard();
        }
        self.sync_settled()
    }

    fn relative_under_root(&self, path: &Path) -> Option<String> {
        let docs = self.world.backing.try_docs()?;
        let dir = docs.scene.root().parent().unwrap_or_else(|| Path::new("."));
        let store = self.store();
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
        let rel = path
            .strip_prefix(&home)
            .or_else(|_| path.strip_prefix(dir))
            .ok()?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    }

    /// Formats `path` relative to the scene directory when under it, matching
    /// the path form accepted by `compose` and `document`.
    pub fn relative_document_path(&self, path: &Path) -> String {
        self.relative_under_root(path)
            .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"))
    }

    fn virtual_memory_prefix(&self) -> Option<String> {
        let docs = self.world.backing.try_docs()?;
        self.store().overlay_paths()?;
        let parent = docs.scene.root().parent()?;
        let leaf = parent.file_name().and_then(|s| s.to_str())?;
        if leaf == "__stage__" {
            return Some("mem://stage".to_owned());
        }
        let is_virtual = docs.scene.root().components().any(|c| {
            matches!(
                c,
                std::path::Component::Normal(name)
                    if name == "__memory__"
                        || name == "entelechy-memory"
                        || name == "__universe__"
                        || name == "entelechy-universe"
            )
        });
        is_virtual.then(|| format!("mem://{leaf}"))
    }

    /// Backing storage mode of the active session: `"capsule"`, `"fork"`,
    /// `"organ"`, `"memory"`, `"bundle"`, or `"disk"`.
    pub fn storage_mode(&self) -> &'static str {
        if self.world.capsule_trust.is_some() {
            "capsule"
        } else if self.world.forked_from.is_some() {
            "fork"
        } else if self.organ_info().is_some() {
            "organ"
        } else if self.virtual_memory_prefix().is_some() {
            "memory"
        } else if self.world.backing.try_docs().is_none() {
            "bundle"
        } else {
            "disk"
        }
    }

    /// Canonical URI or path identifying the active root scene across read-only
    /// capsules (`ent://...`), live-forked capsule overlays (`fork://ent/...`),
    /// pure-memory sessions/stages (`mem://...`), and disk-backed projects.
    pub fn scene_display_uri(&self) -> String {
        if let Some(trust) = self.capsule_trust() {
            return format!("ent://{}", trust.world_hash_hex());
        }
        self.display_path(self.root())
    }

    /// Formats `path` honestly for external consumers: paths inside a
    /// live-forked capsule overlay become `fork://ent/<world_hash>/<rel>`,
    /// paths inside a pure-memory stage or session become `mem://<name>/<rel>`,
    /// and disk-backed paths remain unchanged.
    pub fn display_path(&self, path: &Path) -> String {
        if let Some(parent) = self.world.forked_from
            && let Some(rel) = self.relative_under_root(path)
        {
            return format!("fork://ent/{}/{rel}", crate::pq::encode_hex(&parent));
        }
        if let Some(prefix) = self.virtual_memory_prefix()
            && let Some(rel) = self.relative_under_root(path)
        {
            return format!("{prefix}/{rel}");
        }
        path.display().to_string()
    }
}

pub(super) fn reached_documents(
    store: &dyn Store,
    root: &Path,
    text: &str,
    extra: Option<&Path>,
) -> Option<BTreeSet<PathBuf>> {
    let mut reached = BTreeSet::new();
    let mut graphs = vec![(root.to_path_buf(), text.to_owned())];
    let one = |path: &Path| store.canonical(path).unwrap_or_else(|_| store.whole(path));
    if let Some(extra) = extra {
        let extra_use = entelechy_language::Use {
            path: entelechy_language::Spanned {
                value: store.whole(extra).to_string_lossy().into_owned(),
                span: entelechy_language::Span::default(),
            },
        };
        let base = root.parent().unwrap_or_else(|| Path::new("."));
        if let Ok(used) = entelechy_documents::sources::used_documents(store, base, &[extra_use]) {
            reached.extend(used.iter().map(|used| one(used)));
        }
    }
    while let Some((path, text)) = graphs.pop() {
        if !reached.insert(one(&path)) {
            continue;
        }
        let document = entelechy_language::parse_document(&text).ok()?;
        let base = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let used =
            entelechy_documents::sources::used_documents(store, &base, &document.uses).ok()?;
        reached.extend(used.iter().map(|used| one(used)));
        for node in &document.nodes {
            if let entelechy_language::NodeKind::SubGraph(placed) = &node.kind {
                let at = entelechy_documents::sources::file_at(store, &base.join(&placed.value));
                if let Ok(text) = store.read_text(&at) {
                    graphs.push((at, text));
                }
            }
        }
    }
    Some(reached)
}

fn relative_forward(rel: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            std::path::Component::Normal(s) => parts.push(s.to_str()?.to_owned()),
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}
