//! Full-topology per-branch workspaces: isolated CoW `Kept` document overlays,
//! O(1) `(Backing, Evaluator)` swapping, multi-project `spawn`, scoped
//! `"universe"` routing (`with_universe`), cross-workspace atomic `merge`, and
//! Store-backed `save`.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "documents")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "documents")]
use entelechy_documents::store::Store;
use entelechy_graph::NodeId;
use entelechy_kernel::{Context, Expect, Handle, KernelId, KernelVersion};

use crate::Session;
use crate::bundle::Bundle;
use crate::capsule::{SandboxPolicy, VerifiedCapsule};
use crate::session::Backing;

use super::diff::validate_branch_name;
use super::stage::StageConfig;
use super::{
    BranchWorkspace, DEFAULT_BRANCH, UniverseId, UniverseNode, UniverseSleepResult, UniverseSummary,
};
#[cfg(feature = "documents")]
use super::{UniverseAdoptResult, UniverseSaveResult, UniverseSpawnRequest};

#[cfg(feature = "documents")]
fn validate_relative_doc_path(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("document path must not be empty".into());
    }
    if path.is_absolute() {
        return Err(format!(
            "document path `{}` must be relative to the scene directory",
            path.display()
        ));
    }
    for comp in path.components() {
        match comp {
            std::path::Component::Normal(_) | std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(format!(
                    "document path `{}` may not traverse outside the scene directory",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

impl Session {
    /// Spawns a verified Post-Quantum `.entc` World Capsule into its own
    /// read-only `Backing::Bundled` universe workspace sharing this `Session`'s
    /// GPU device, Host memory, and `IrHash` pipeline cache.
    ///
    /// Enforces `policy` (capability denial, stripping saves/clipboard, and
    /// marking `trust.sandboxed = true`) before adopting inputs or publishing
    /// Kernels. Atomic: on any failure, the previous `HEAD` workspace and
    /// Kernels are restored and all adopted handles are released.
    pub fn universe_spawn_capsule(
        &mut self,
        name: &str,
        mut verified: VerifiedCapsule,
        policy: &SandboxPolicy,
        checkout: bool,
        stage: bool,
        label: Option<String>,
    ) -> Result<UniverseSummary, String> {
        validate_branch_name(name)?;
        self.ensure_multiverse()?;
        if self.multiverse.branches.contains_key(name) {
            return Err(format!("branch `{name}` already exists"));
        }
        self.sync_head_if_dirty()?;

        let (_clamped_words, clamped_work) = policy.enforce_bounds(
            &mut verified,
            self.runtime.host().budget_words(),
            self.base_work,
        )?;

        let VerifiedCapsule {
            bundle,
            trust,
            sources,
        } = verified;
        let Bundle {
            modules,
            graph,
            params,
            inputs,
            dct_sources: _,
            presented,
            feeds,
            fonts,
            saves,
        } = bundle;

        let mut validated = Vec::with_capacity(modules.len());
        for module in modules {
            validated.push(entelechy_ir::validate(module).map_err(|e| e.to_string())?);
        }
        validated
            .iter()
            .try_for_each(|m| self.runtime.granted(m).map_err(|e| e.to_string()))?;

        let (bundled_scene, on_device) = Self::build_bundled_scene(
            &mut self.runtime,
            &validated,
            graph,
            params,
            inputs,
            presented,
            feeds,
            fonts,
            saves,
            false,
        )?;

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        let mut ws_key = name.to_owned();
        if self.multiverse.workspaces.contains_key(&ws_key) {
            let mut n = 2usize;
            while self
                .multiverse
                .workspaces
                .contains_key(&format!("{name}#{n}"))
            {
                n += 1;
            }
            ws_key = format!("{name}#{n}");
        }

        let mut world = crate::session::World::new(Backing::Bundled(Box::new(bundled_scene)));
        world.capsule_trust = Some(trust);
        world.capsule_sources = sources;
        world.sandbox_work = Some(clamped_work);
        self.multiverse.workspaces.insert(
            ws_key.clone(),
            BranchWorkspace {
                world: Some(world),
                #[cfg(feature = "documents")]
                overlay: None,
            },
        );

        let spawned = (|| -> Result<UniverseId, String> {
            self.switch_workspace_to(&ws_key)?;
            // Retire non-native Kernels from previous workspace before publishing
            // so the spawned capsule captures only its own Kernel laws cleanly.
            let clear_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = self
                .runtime
                .kernels()
                .filter(|v| v.native().is_none())
                .map(|v| (v.id().clone(), None))
                .collect();
            if !clear_diff.is_empty() {
                self.runtime.reinstate(clear_diff);
            }
            let mut candidates = Vec::with_capacity(validated.len());
            for m in &validated {
                let candidate = self
                    .runtime
                    .prepare_module(m.clone(), "")
                    .map_err(|e| e.to_string())?;
                candidates.push((candidate, Expect::Absent));
            }
            self.runtime
                .publish_all(candidates)
                .map(|_| ())
                .map_err(|e| e.to_string())?;

            self.eval_frames = 0;
            self.last_context = Context::default();
            self.has_evaluated = false;
            self.last_report = None;
            self.failing = None;
            self.copies_let_go.extend(on_device);
            self.land_pending_bundle()?;

            let label = label.or_else(|| Some(format!("capsule {name}")));
            self.capture_live_as_node(None, None, label)
        })();

        match spawned {
            Ok(node_id) => {
                self.multiverse.branches.insert(name.to_owned(), node_id);
                if checkout {
                    self.multiverse.head_branch = Some(name.to_owned());
                    self.multiverse.head_node = Some(node_id);
                } else {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch;
                    self.multiverse.head_node = Some(prev_node);
                }
                if stage {
                    let _ = self.universe_stage(StageConfig {
                        add: Some(name.to_owned()),
                        ..StageConfig::default()
                    });
                }
                Ok(self.multiverse.summary(&self.multiverse.nodes[&node_id]))
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                if let Some(ws) = self.multiverse.workspaces.remove(&ws_key)
                    && let Some(world) = ws.world
                {
                    world.release_handles(&mut self.runtime);
                }
                Err(err)
            }
        }
    }

    /// Spawns a new full-topology universe branch (`op: "universe", action: "spawn"`)
    /// with its own `.esn` graph, document store (either an independent project
    /// directory on disk or a zero-disk RAM `Kept` overlay), and warm
    /// [`entelechy_graph::Evaluator`], sharing the active `Session`'s GPU device,
    /// Host memory, and `IrHash` pipeline cache.
    ///
    /// When `req.scene` points to a `.entc` World Capsule (or `ent://` / capsule
    /// URL on native), verifies its Post-Quantum signature and proof certificates
    /// and mounts it under [`SandboxPolicy::zero_trust`] via
    /// [`Self::universe_spawn_capsule`].
    #[cfg(feature = "documents")]
    pub fn universe_spawn(&mut self, req: UniverseSpawnRequest) -> Result<UniverseSummary, String> {
        if let Some(scene_path) = &req.scene
            && let Some(spec) = scene_path.to_str()
            && crate::capsule::transport::WorldUri::is_capsule_target(spec)
        {
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            let bytes = match &self.world.backing {
                Backing::Documents(docs) => docs
                    .scene
                    .store()
                    .read(scene_path)
                    .map_err(|e| format!("{}: {e}", scene_path.display()))?,
                Backing::Bundled(_) => {
                    return Err(format!(
                        "{}: cannot read capsule path from a bundled browser session",
                        scene_path.display()
                    ));
                }
            };
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            let bytes = {
                let uri = crate::capsule::transport::WorldUri::parse(spec)?;
                match crate::capsule::transport::fetch_capsule(&uri)? {
                    crate::capsule::transport::FetchOutcome::Ready(bytes) => bytes,
                    crate::capsule::transport::FetchOutcome::PaymentRequired(ch) => {
                        return Err(ch.summary());
                    }
                }
            };
            let verified = crate::capsule::Capsule::verify(&bytes)?;
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            let _ = crate::capsule::transport::cache_put(&verified, &bytes);
            return self.universe_spawn_capsule(
                &req.name,
                verified,
                &SandboxPolicy::zero_trust(),
                req.checkout,
                req.stage,
                req.label,
            );
        }

        validate_branch_name(&req.name)?;
        self.ensure_multiverse()?;
        if self.multiverse.branches.contains_key(&req.name) {
            return Err(format!("branch `{}` already exists", req.name));
        }
        self.sync_head_if_dirty()?;

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        let parent_restricted = self.reads_restricted();
        let parent_allowed_reads = self.allowed_read_dirs();
        for (rel, _) in &req.documents {
            validate_relative_doc_path(rel)?;
        }
        if parent_restricted {
            if let Some(scene_path) = &req.scene {
                self.allowed_read(scene_path)?;
            }
            if let Some(dir_path) = &req.dir {
                if req.overlay {
                    self.allowed_read(dir_path)?;
                } else {
                    self.allowed_write(&dir_path.join("scene.esn"))?;
                }
            }
        }

        // Collect package search directories from the active session or env so
        // spawned universes can immediately `use` all standard `.entpkg` packages.
        let mut packages = match &self.world.backing {
            Backing::Documents(docs) => docs.scene.store().packages().to_vec(),
            Backing::Bundled(_) => Vec::new(),
        };
        if packages.is_empty() {
            packages = crate::environment_packages();
        }

        let make_base_store = |pkgs: Vec<PathBuf>| -> Arc<dyn Store> {
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                let _ = pkgs;
                match &self.world.backing {
                    Backing::Documents(docs) => Arc::clone(docs.scene.store()),
                    Backing::Bundled(_) => Arc::new(crate::Memory::default()),
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                Arc::new(entelechy_documents::store::Disk::with_packages(pkgs))
            }
        };

        let (store, overlay, root): (
            Arc<dyn Store>,
            Option<Arc<entelechy_documents::store::Kept>>,
            PathBuf,
        ) = if let Some(scene_path) = &req.scene {
            let base = make_base_store(packages);
            let resolved = if !cfg!(all(target_arch = "wasm32", target_os = "unknown"))
                && scene_path.is_dir()
            {
                scene_path.join("scene.esn")
            } else {
                scene_path.clone()
            };
            if req.overlay {
                let kept = Arc::new(entelechy_documents::store::Kept::new(base));
                let s: Arc<dyn Store> = kept.clone();
                (s, Some(kept), resolved)
            } else {
                (base, None, resolved)
            }
        } else if let Some(dir_path) = &req.dir {
            let root = dir_path.join("scene.esn");
            let base = make_base_store(packages);
            if req.overlay {
                let kept = Arc::new(entelechy_documents::store::Kept::new(base));
                let s: Arc<dyn Store> = kept.clone();
                (s, Some(kept), root)
            } else {
                (base, None, root)
            }
        } else {
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            let virtual_dir = PathBuf::from("__universe__").join(req.name.replace('/', "_"));
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            let virtual_dir = std::env::temp_dir()
                .join("entelechy-universe")
                .join(std::process::id().to_string())
                .join(req.name.replace('/', "_"));
            let root = virtual_dir.join("scene.esn");
            let base = make_base_store(packages);
            let kept = Arc::new(entelechy_documents::store::Kept::new(base));
            let s: Arc<dyn Store> = kept.clone();
            (s, Some(kept), root)
        };

        // Write optional sibling documents and root scene text into the new store.
        let home = root.parent().unwrap_or(Path::new("."));
        let writes_to_disk = overlay.is_none();
        for (rel, text) in &req.documents {
            let target = home.join(rel);
            if writes_to_disk && parent_restricted {
                self.allowed_write(&target)?;
            }
            store
                .write(&target, text.as_bytes())
                .map_err(|e| format!("{}: {e}", target.display()))?;
        }
        if let Some(scene_text) = &req.text {
            if writes_to_disk && parent_restricted {
                self.allowed_write(&root)?;
            }
            store
                .write(&root, scene_text.as_bytes())
                .map_err(|e| format!("{}: {e}", root.display()))?;
        } else if store.kind(&root).is_none() {
            if writes_to_disk && parent_restricted {
                self.allowed_write(&root)?;
            }
            const BLANK_UNIVERSE_SCENE: &str = "\
node void: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(64, 64);\n\
    compute { return vec4(0.03, 0.035, 0.045, 1.0); }\n\
}\n\
output result <- void.result;\n";
            store
                .write(&root, BLANK_UNIVERSE_SCENE.as_bytes())
                .map_err(|e| format!("{}: {e}", root.display()))?;
        }

        let new_backing = Self::make_docs_backing(store, &root, None);
        if parent_restricted {
            let docs = new_backing.docs();
            let mut reads = entelechy_documents::reads::lock(&docs.reads);
            let _ = reads.restrict();
            for allowed in &parent_allowed_reads {
                let _ = reads.allow(docs.scene.store().as_ref(), allowed);
            }
        }
        let mut ws_key = req.name.clone();
        if self.multiverse.workspaces.contains_key(&ws_key) {
            let mut n = 2usize;
            while self
                .multiverse
                .workspaces
                .contains_key(&format!("{}#{n}", req.name))
            {
                n += 1;
            }
            ws_key = format!("{}#{n}", req.name);
        }
        self.multiverse.workspaces.insert(
            ws_key.clone(),
            BranchWorkspace {
                world: Some(crate::session::World::new(new_backing)),
                overlay,
            },
        );

        let spawned = (|| -> Result<UniverseId, String> {
            self.switch_workspace_to(&ws_key)?;
            // Retire non-native Kernels from previous workspace before syncing so
            // the spawned universe captures only its own Kernel laws cleanly.
            let clear_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = self
                .runtime
                .kernels()
                .filter(|v| v.native().is_none())
                .map(|v| (v.id().clone(), None))
                .collect();
            if !clear_diff.is_empty() {
                self.runtime.reinstate(clear_diff);
            }
            self.eval_frames = 0;
            self.last_context = Context::default();
            self.has_evaluated = false;
            self.last_report = None;
            self.failing = None;
            let events = self.sync_settled();
            if let Some(why) = events.iter().find_map(|e| match e {
                crate::Event::SceneRejected(d) => Some(d.to_string()),
                crate::Event::Rejected { path, error } => {
                    Some(format!("{}: {error}", self.display_path(path)))
                }
                _ => None,
            }) {
                return Err(why);
            }
            if self.graph().is_none() {
                let why = self
                    .why_no_scene()
                    .unwrap_or_else(|| format!("spawned universe `{}` failed to load", req.name));
                return Err(why);
            }
            let label = req
                .label
                .clone()
                .or_else(|| Some(format!("spawn {}", req.name)));
            self.capture_live_as_node(None, None, label)
        })();

        match spawned {
            Ok(node_id) => {
                self.multiverse.branches.insert(req.name.clone(), node_id);
                if req.checkout {
                    self.multiverse.head_branch = Some(req.name.clone());
                    self.multiverse.head_node = Some(node_id);
                } else {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch;
                    self.multiverse.head_node = Some(prev_node);
                }
                if req.stage {
                    let _ = self.universe_stage(StageConfig {
                        add: Some(req.name.clone()),
                        ..StageConfig::default()
                    });
                }
                Ok(self.multiverse.summary(&self.multiverse.nodes[&node_id]))
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                if let Some(ws) = self.multiverse.workspaces.remove(&ws_key)
                    && let Some(world) = ws.world
                {
                    world.release_handles(&mut self.runtime);
                }
                Err(err)
            }
        }
    }

    /// Ensures `branch` owns its own isolated CoW `Kept` document workspace so
    /// subsequent `.esn`/`.ent` `compose` edits never mutate disk or sibling
    /// branches sharing `"main"`'s workspace.
    #[cfg(feature = "documents")]
    pub fn ensure_branch_isolated(&mut self, branch: &str) -> Result<(), String> {
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            return Err(format!("unknown universe branch `{branch}`"));
        }
        self.flush_branch_live_to_dag(branch)?;
        let tip_id = self.multiverse.branches[branch];
        let ws_key = self.multiverse.nodes[&tip_id].workspace.clone();
        let shared_with_other = self
            .multiverse
            .branches
            .iter()
            .any(|(other_name, &other_tip)| {
                other_name != branch && self.multiverse.nodes[&other_tip].workspace == ws_key
            });
        if branch == DEFAULT_BRANCH {
            return Ok(());
        }
        if ws_key == branch && !shared_with_other {
            return Ok(());
        }
        self.isolate_branch_workspace(branch)
    }

    /// Ensures `branch` owns its own isolated workspace (no-op on bundled sessions).
    #[cfg(not(feature = "documents"))]
    pub fn ensure_branch_isolated(&mut self, _branch: &str) -> Result<(), String> {
        Ok(())
    }

    /// Executes `f(self)` scoped to universe branch `branch` without stealing
    /// the human's active `HEAD` branch (unless `branch` is already `HEAD`).
    ///
    /// - When `isolate_for_compose` is `true`, auto-isolates shared forked
    ///   branches into a private CoW `Kept` overlay before running `f` and
    ///   commits the composed topology onto `branch`.
    /// - When `isolate_for_compose` is `false` (e.g., AI `frame` / `evaluate` /
    ///   `read` / `status` / `graph` queries), switches via ephemeral
    ///   `live_states` so high-frequency agent inspection never bloats the
    ///   persistent DAG.
    pub fn with_universe<T>(
        &mut self,
        branch: &str,
        isolate_for_compose: bool,
        f: impl FnOnce(&mut Session) -> T,
    ) -> Result<T, String> {
        if !self.multiverse.is_active()
            && branch == DEFAULT_BRANCH
            && (self.graph().is_none()
                || matches!(self.world.backing, crate::session::Backing::Bundled(_)))
        {
            return Ok(f(self));
        }
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            let known = self.multiverse.branch_names();
            return Err(format!(
                "unknown universe `{branch}`; live branches are [{}]",
                known.join(", ")
            ));
        }

        if isolate_for_compose {
            self.ensure_branch_isolated(branch)?;
        }

        let same_as_head = self.multiverse.head_branch.as_deref() == Some(branch);
        if same_as_head {
            let result = f(self);
            if isolate_for_compose {
                let _ = self.sync_head_if_dirty();
            }
            self.multiverse_invalidate_tile_output(branch);
            return Ok(result);
        }

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        if let Some(prev_b) = prev_branch {
            self.switch_branch_live(branch)?;
            let result = f(self);
            if isolate_for_compose {
                let _ = self.sync_head_if_dirty();
            }
            self.multiverse_invalidate_tile_output(branch);
            self.switch_branch_live(&prev_b)?;
            Ok(result)
        } else {
            // Detached HEAD fallback.
            self.sync_head_if_dirty()?;
            self.flush_branch_live_to_dag(branch)?;
            let target_tip = self.multiverse.branches[branch];
            self.install_universe_node(target_tip)?;
            self.multiverse.head_branch = Some(branch.to_owned());
            self.multiverse.head_node = Some(target_tip);

            let result = f(self);

            if isolate_for_compose {
                let _ = self.sync_head_if_dirty();
            } else {
                let _ = self.park_live_head_ephemeral(branch);
            }
            self.multiverse_invalidate_tile_output(branch);

            self.install_universe_node(prev_node)?;
            self.multiverse.head_branch = None;
            self.multiverse.head_node = Some(prev_node);
            Ok(result)
        }
    }

    /// Materializes a universe branch's documents (including CoW overlay edits
    /// and in-memory `publish`ed Kernel sources) onto disk in `dir` (or the
    /// branch's own root directory when `dir` is `None`), writing atomically
    /// through the [`entelechy_documents::store::Disk`] Store boundary.
    #[cfg(feature = "documents")]
    pub fn universe_save(
        &mut self,
        target: Option<&str>,
        dir: Option<&Path>,
    ) -> Result<UniverseSaveResult, String> {
        self.ensure_multiverse()?;
        let branch = match target {
            Some(name) => name.to_owned(),
            None => self
                .multiverse
                .head_branch
                .clone()
                .ok_or_else(|| "detached HEAD: specify `target` branch to save".to_owned())?,
        };
        let (dest_dir, to_write) = self.with_universe(&branch, false, |session| {
            let Backing::Documents(docs) = &session.world.backing else {
                return Err("cannot save documents from a bundled session".to_owned());
            };
            let root = docs.scene.root().to_path_buf();
            let base_dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
            let dest_dir = dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| base_dir.clone());

            let mut to_write: BTreeMap<String, String> = BTreeMap::new();
            if let Ok(snap) = session.project_documents(true) {
                for doc in snap.documents {
                    to_write.insert(doc.relative, doc.text);
                }
            }
            if let Some(root_text) = docs.scene.text() {
                let rel = root
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scene.esn".to_owned());
                to_write.entry(rel).or_insert_with(|| root_text.to_owned());
            }
            // Include any overlay files written into this branch's `Kept` store.
            let ws_key = session.multiverse.active_workspace.clone();
            if let Some(kept) = session
                .multiverse
                .workspaces
                .get(&ws_key)
                .and_then(|ws| ws.overlay.as_ref())
            {
                let canon_base = session
                    .store()
                    .canonical(&base_dir)
                    .unwrap_or_else(|_| base_dir.clone());
                for p in kept.written_paths() {
                    if let Ok(bytes) = kept.read(&p)
                        && let Ok(text) = String::from_utf8(bytes)
                    {
                        let rel = p
                            .strip_prefix(&canon_base)
                            .or_else(|_| p.strip_prefix(&base_dir))
                            .unwrap_or(&p)
                            .to_string_lossy()
                            .replace('\\', "/");
                        to_write.insert(rel, text);
                    }
                }
            }
            Ok((dest_dir, to_write))
        })??;

        // Validate every relative path and check host write authority BEFORE
        // creating or overwriting any file on disk.
        let mut resolved_targets = Vec::with_capacity(to_write.len());
        for (rel, text) in &to_write {
            validate_relative_doc_path(Path::new(rel))?;
            let out_path = dest_dir.join(rel);
            let checked = self.allowed_write(&out_path)?;
            resolved_targets.push((rel.clone(), checked, text.as_bytes()));
        }

        let disk = entelechy_documents::store::Disk::default();
        let mut written = Vec::with_capacity(resolved_targets.len());
        for (rel, out_path, bytes) in resolved_targets {
            disk.write(&out_path, bytes)
                .map_err(|e| format!("{}: {e}", out_path.display()))?;
            written.push(rel);
        }
        Ok(UniverseSaveResult {
            branch,
            directory: dest_dir,
            written,
        })
    }

    /// Copies `.ent` Kernels, subgraphs, or scene-local data assets (`.csv`,
    /// `.json`, `.txt`, `.field`, ...) from sibling universe `from` into the
    /// active `HEAD` branch's workspace store so `HEAD` can `use` or bind them
    /// immediately without disk round-trips.
    ///
    /// When `path_filter` is `None`, adopts all non-root, non-replay files from
    /// `from` (skipping `from`'s root `scene.esn`). When `path_filter` is given,
    /// matches an exact relative path, directory prefix (e.g. `"kernels/"`), or
    /// filename (e.g. `"fx.ent"`).
    #[cfg(feature = "documents")]
    pub fn universe_adopt(
        &mut self,
        from: &str,
        path_filter: Option<&str>,
    ) -> Result<UniverseAdoptResult, String> {
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;
        if !self.multiverse.branches.contains_key(from) {
            let known = self.multiverse.branch_names();
            return Err(format!(
                "unknown universe `{from}`; live branches are [{}]",
                known.join(", ")
            ));
        }
        let into_branch =
            self.multiverse.head_branch.clone().ok_or_else(|| {
                "detached HEAD: checkout a branch before adopting files".to_owned()
            })?;
        if into_branch == from {
            return Err(format!("cannot adopt from `{from}` into itself"));
        }

        self.flush_branch_live_to_dag(from)?;
        let filter = path_filter
            .map(|s| {
                s.trim()
                    .replace('\\', "/")
                    .trim_start_matches("./")
                    .trim_start_matches('/')
                    .to_owned()
            })
            .filter(|s| !s.is_empty());

        let selected: BTreeMap<String, Vec<u8>> = self.with_universe(from, false, |session| {
            let Backing::Documents(docs) = &session.world.backing else {
                return Err("cannot adopt files from a bundled session".into());
            };
            let root = docs.scene.root().to_path_buf();
            let base_dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
            let mut root_relative = root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "scene.esn".to_owned());

            let mut candidates: BTreeMap<String, Vec<u8>> = BTreeMap::new();
            if let Ok(snap) = session.project_documents(true) {
                root_relative = snap.root_relative.clone();
                for doc in snap.documents {
                    candidates.insert(doc.relative, doc.text.into_bytes());
                }
                for inp in snap.editable_inputs {
                    candidates.insert(inp.relative, inp.text.into_bytes());
                }
                for field in snap.field_inputs {
                    if let Ok(bytes) = session.store().read(&field.path) {
                        candidates.insert(field.relative, bytes);
                    }
                }
            }
            let ws_key = session.multiverse.active_workspace.clone();
            if let Some(kept) = session
                .multiverse
                .workspaces
                .get(&ws_key)
                .and_then(|ws| ws.overlay.as_ref())
            {
                let canon_base = session
                    .store()
                    .canonical(&base_dir)
                    .unwrap_or_else(|_| base_dir.clone());
                for p in kept.written_paths() {
                    if let Ok(bytes) = kept.read(&p)
                        && let Ok(stripped) = p
                            .strip_prefix(&canon_base)
                            .or_else(|_| p.strip_prefix(&base_dir))
                    {
                        let rel = stripped.to_string_lossy().replace('\\', "/");
                        if !rel.is_empty() && !rel.starts_with("..") {
                            candidates.insert(rel, bytes);
                        }
                    }
                }
            }

            let mut chosen = BTreeMap::new();
            for (rel, bytes) in &candidates {
                let matched = match &filter {
                    None => rel != &root_relative && !rel.ends_with(".replay"),
                    Some(f) => {
                        let dir_prefix = format!("{}/", f.trim_end_matches('/'));
                        let bare_name = !f.contains('/');
                        rel == f
                            || rel.starts_with(&dir_prefix)
                            || (bare_name
                                && Path::new(rel).file_name().and_then(|n| n.to_str())
                                    == Some(f.as_str()))
                    }
                };
                if matched {
                    chosen.insert(rel.clone(), bytes.clone());
                }
            }

            if chosen.is_empty() {
                let available: Vec<&str> = candidates
                    .keys()
                    .filter(|k| *k != &root_relative)
                    .map(String::as_str)
                    .collect();
                let avail_hint = if available.is_empty() {
                    format!("`{from}` has no sibling `.ent` kernels or data assets outside `{root_relative}`")
                } else {
                    format!("available in `{from}`: {}", available.join(", "))
                };
                return Err(match &filter {
                    Some(f) => format!("no files in `{from}` matched `{f}`; {avail_hint}"),
                    None => avail_hint,
                });
            }
            Ok(chosen)
        })??;

        self.ensure_branch_isolated(&into_branch)?;
        let (into_dir, store) = match &self.world.backing {
            Backing::Documents(docs) => {
                let dir = docs
                    .scene
                    .root()
                    .parent()
                    .unwrap_or(Path::new("."))
                    .to_path_buf();
                (dir, Arc::clone(docs.scene.store()))
            }
            Backing::Bundled(_) => {
                return Err("cannot adopt files into a bundled session".into());
            }
        };

        let mut copied = Vec::with_capacity(selected.len());
        for (rel, bytes) in &selected {
            let rel_path = Path::new(rel);
            if rel_path.is_absolute()
                || rel_path
                    .components()
                    .any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
                return Err(format!("refusing unsafe relative adopt path `{rel}`"));
            }
            let dest = into_dir.join(rel_path);
            store
                .write(&dest, bytes)
                .map_err(|e| format!("{}: {e}", dest.display()))?;
            copied.push(rel.clone());
        }

        let _ = self.sync_settled();
        let _ = self.sync_head_if_dirty();
        self.multiverse_invalidate_tile_output(&into_branch);

        Ok(UniverseAdoptResult {
            from_branch: from.to_owned(),
            into_branch,
            copied,
        })
    }

    /// Atomically merges `from` (branch name or `uN` node id) into `into`
    /// (branch name; defaults to active `HEAD` branch, or `"main"` if on
    /// another branch / detached), propagating full-topology overlay documents
    /// across workspaces and retaining `from`'s winning laws, params, and
    /// GPU-resident state handles with zero copies.
    pub fn universe_merge(
        &mut self,
        from: &str,
        into: Option<&str>,
        label: Option<String>,
        checkout: bool,
    ) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;
        if self.multiverse.branches.contains_key(from) {
            self.flush_branch_live_to_dag(from)?;
        }

        let (_, from_id) = self.multiverse.resolve_target(from)?;
        let into_branch = match into {
            Some(name) => {
                if !self.multiverse.branches.contains_key(name) {
                    return Err(format!("target merge branch `{name}` does not exist"));
                }
                name.to_owned()
            }
            None => self
                .multiverse
                .head_branch
                .clone()
                .filter(|b| self.multiverse.branches.get(b) != Some(&from_id))
                .or_else(|| {
                    self.multiverse
                        .branches
                        .contains_key(DEFAULT_BRANCH)
                        .then(|| DEFAULT_BRANCH.to_owned())
                })
                .ok_or_else(|| "specify `into` branch for merge".to_owned())?,
        };
        self.flush_branch_live_to_dag(&into_branch)?;
        let into_tip = self.multiverse.branches[&into_branch];
        if into_tip == from_id {
            return Ok(self.multiverse.summary(&self.multiverse.nodes[&into_tip]));
        }

        let src = &self.multiverse.nodes[&from_id];
        let src_workspace = src.workspace.clone();
        let src_graph_hash = src.graph_hash;
        let src_scene_root = src.scene_root.clone();
        let src_overlay_docs = src.overlay_docs.clone();
        let kernels = src.kernels.clone();
        let params = src.params.clone();
        let frame = src.frame;
        let context = src.context;
        let world_hash = src.world_hash;
        let src_states: Vec<((NodeId, String), Handle)> =
            src.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

        let into_workspace = self.multiverse.nodes[&into_tip].workspace.clone();
        let into_scene_root = self.multiverse.nodes[&into_tip].scene_root.clone();
        let cross_workspace = src_workspace != into_workspace;
        let into_is_bundled = if self.multiverse.active_workspace == into_workspace {
            matches!(self.world.backing, Backing::Bundled(_))
        } else {
            self.multiverse
                .workspaces
                .get(&into_workspace)
                .and_then(|ws| ws.world.as_ref())
                .is_some_and(|w| matches!(w.backing, Backing::Bundled(_)))
        };
        if cross_workspace && into_is_bundled {
            return Err(
                "cannot merge into a read-only compiled capsule; run `:fork [name]` first".into(),
            );
        }

        let mut retained = Vec::with_capacity(src_states.len());
        let mut states = BTreeMap::new();
        for (key, handle) in src_states {
            if let Err(err) = self.runtime.retain(handle) {
                for h in retained {
                    let _ = self.runtime.release(h);
                }
                return Err(format!("failed to retain merged state handle: {err}"));
            }
            retained.push(handle);
            states.insert(key, handle);
        }

        #[cfg(feature = "documents")]
        let (final_workspace, final_scene_root, final_graph_hash, final_overlay_docs) =
            if cross_workspace {
                if let Some(docs_map) = &src_overlay_docs
                    && !docs_map.is_empty()
                {
                    let prev_head_branch = self.multiverse.head_branch.clone();
                    let prev_head_node = self.multiverse.head_node;
                    self.switch_workspace_to(&into_workspace)?;
                    if let Backing::Documents(into_docs) = &self.world.backing {
                        let into_root = into_docs.scene.root().to_path_buf();
                        let into_dir = into_root.parent().unwrap_or(Path::new(".")).to_path_buf();
                        let src_dir = src_scene_root
                            .as_ref()
                            .and_then(|p| p.parent())
                            .map(Path::to_path_buf);
                        let store = Arc::clone(into_docs.scene.store());
                        for (src_path, text) in docs_map {
                            let dest = if let Some(ref sd) = src_dir
                                && let Ok(rel) = src_path.strip_prefix(sd)
                            {
                                into_dir.join(rel)
                            } else if let Some(name) = src_path.file_name() {
                                into_dir.join(name)
                            } else {
                                src_path.clone()
                            };
                            store
                                .write(&dest, text.as_bytes())
                                .map_err(|e| format!("{}: {e}", dest.display()))?;
                        }
                    }
                    let _ = self.sync_settled();
                    let next_graph_hash = self.current_graph_hash();
                    let next_overlay = self.capture_active_overlay_docs();
                    if !checkout
                        && prev_head_branch.as_deref() != Some(into_branch.as_str())
                        && let Some(prev_id) = prev_head_node
                    {
                        let _ = self.install_universe_node(prev_id);
                    }
                    (
                        into_workspace,
                        into_scene_root,
                        next_graph_hash,
                        next_overlay,
                    )
                } else {
                    (
                        src_workspace,
                        src_scene_root,
                        src_graph_hash,
                        src_overlay_docs,
                    )
                }
            } else {
                (
                    into_workspace,
                    into_scene_root,
                    src_graph_hash,
                    src_overlay_docs,
                )
            };

        #[cfg(not(feature = "documents"))]
        let (final_workspace, final_scene_root, final_graph_hash, final_overlay_docs) = {
            let _ = (cross_workspace, src_workspace, into_scene_root);
            (
                into_workspace,
                src_scene_root,
                src_graph_hash,
                src_overlay_docs,
            )
        };

        let merge_id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            merge_id,
            UniverseNode {
                id: merge_id,
                parent: Some(into_tip),
                merged_from: Some(from_id),
                label: label.or_else(|| Some(format!("merge {from} into {into_branch}"))),
                world_hash,
                frame,
                context,
                kernels,
                params,
                states,
                workspace: final_workspace,
                graph_hash: final_graph_hash,
                scene_root: final_scene_root,
                overlay_docs: final_overlay_docs,
            },
        );
        self.drop_branch_live_state(&into_branch);
        self.multiverse
            .branches
            .insert(into_branch.clone(), merge_id);
        self.multiverse_invalidate_tile_output(&into_branch);

        if checkout || self.multiverse.head_branch.as_deref() == Some(into_branch.as_str()) {
            self.install_universe_node(merge_id)?;
            self.multiverse.head_branch = Some(into_branch);
            self.multiverse.head_node = Some(merge_id);
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&merge_id]))
    }

    #[cfg(feature = "documents")]
    pub(super) fn isolate_branch_workspace(&mut self, branch: &str) -> Result<(), String> {
        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let tip_id = self.multiverse.branches[branch];
        let src_ws_key = self.multiverse.nodes[&tip_id].workspace.clone();

        let switched_for_read = self.multiverse.active_workspace != src_ws_key;
        if switched_for_read {
            self.switch_workspace_to(&src_ws_key)?;
        }

        let (base_store, root, library, overrides, params, accepted) = match &self.world.backing {
            Backing::Documents(docs) => (
                Arc::clone(docs.scene.store()),
                docs.scene.root().to_path_buf(),
                docs.scene.library().map(Path::to_path_buf),
                docs.scene.overrides().clone(),
                docs.scene.params().clone(),
                docs.accepted.clone(),
            ),
            Backing::Bundled(_) => {
                if switched_for_read {
                    let _ = self.install_universe_node(prev_node);
                }
                return Err(
                    "running a read-only compiled capsule; run `:fork [name]` first to edit or branch"
                        .into(),
                );
            }
        };

        let kept = Arc::new(entelechy_documents::store::Kept::new(base_store));
        let store: Arc<dyn Store> = kept.clone();
        let mut new_backing = Self::make_docs_backing(store, &root, library.as_deref());
        if let Backing::Documents(docs) = &mut new_backing {
            docs.accepted = accepted;
            if !overrides.inputs.is_empty() || !overrides.outputs.is_empty() {
                let _ = docs.scene.place(overrides);
            }
            for (k, v) in params {
                let _ = docs.scene.set_param(&k, v);
            }
        }

        let mut ws_key = branch.to_owned();
        if self.multiverse.workspaces.contains_key(&ws_key) {
            let mut n = 2usize;
            while self
                .multiverse
                .workspaces
                .contains_key(&format!("{branch}#{n}"))
            {
                n += 1;
            }
            ws_key = format!("{branch}#{n}");
        }

        let forked_from = self.world.forked_from;
        let sandbox_work = self.world.sandbox_work;
        let mut isolated_world = crate::session::World::new(new_backing);
        isolated_world.forked_from = forked_from;
        isolated_world.sandbox_work = sandbox_work;
        self.multiverse.workspaces.insert(
            ws_key.clone(),
            BranchWorkspace {
                world: Some(isolated_world),
                overlay: Some(kept),
            },
        );

        let isolated_node = (|| -> Result<UniverseId, String> {
            self.switch_workspace_to(&ws_key)?;
            let _ = self.sync_settled();
            let (kernels, node_params, states, frame, context) = {
                let n = &self.multiverse.nodes[&tip_id];
                (
                    n.kernels.clone(),
                    n.params.clone(),
                    n.states.clone(),
                    n.frame,
                    n.context,
                )
            };
            self.world
                .evaluator
                .install_committed_handles(&states, &mut self.runtime)
                .map_err(|e| e.to_string())?;
            let reinstate_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = kernels
                .iter()
                .map(|(id, v)| (id.clone(), Some(Arc::clone(v))))
                .collect();
            if !reinstate_diff.is_empty() {
                self.runtime.reinstate(reinstate_diff);
            }
            self.replace_params_direct(&node_params)?;
            self.eval_frames = frame;
            self.last_context = context;
            self.has_evaluated = frame > 0 || !states.is_empty();
            self.capture_live_as_node(Some(tip_id), None, Some(format!("isolate {branch}")))
        })();

        match isolated_node {
            Ok(new_id) => {
                self.multiverse.branches.insert(branch.to_owned(), new_id);
                if prev_branch.as_deref() == Some(branch) {
                    self.multiverse.head_node = Some(new_id);
                } else {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch;
                    self.multiverse.head_node = Some(prev_node);
                }
                Ok(())
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                if let Some(ws) = self.multiverse.workspaces.remove(&ws_key)
                    && let Some(world) = ws.world
                {
                    world.release_handles(&mut self.runtime);
                }
                Err(err)
            }
        }
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn isolate_branch_workspace(&mut self, _branch: &str) -> Result<(), String> {
        Err("isolated document workspaces require the `documents` feature".into())
    }

    pub(super) fn current_scene_root(&self) -> Option<PathBuf> {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => Some(docs.scene.root().to_path_buf()),
            Backing::Bundled(_) => self
                .world
                .capsule_trust
                .as_ref()
                .map(|trust| PathBuf::from(&trust.title)),
        }
    }

    #[cfg(feature = "documents")]
    pub(super) fn capture_active_overlay_docs(&self) -> Option<BTreeMap<PathBuf, Arc<String>>> {
        let ws = self
            .multiverse
            .workspaces
            .get(&self.multiverse.active_workspace)?;
        let kept = ws.overlay.as_ref()?;
        let mut docs = BTreeMap::new();
        for p in kept.written_paths() {
            if let Ok(bytes) = kept.read(&p)
                && let Ok(text) = String::from_utf8(bytes)
            {
                docs.insert(p, Arc::new(text));
            }
        }
        Some(docs)
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn capture_active_overlay_docs(&self) -> Option<BTreeMap<PathBuf, Arc<String>>> {
        None
    }

    /// Places one named branch (`target = Some(branch)`) or every off-stage
    /// parked universe (`target = None`) into a low-VRAM dormant state,
    /// evicting intermediate node output caches and off-stage tile thumbnails
    /// while keeping all committed `<~` state and compiled pipelines warm for
    /// instant resumption.
    pub fn universe_sleep(&mut self, target: Option<&str>) -> Result<UniverseSleepResult, String> {
        self.ensure_multiverse()?;
        let before = self.runtime().host().census();
        let bytes_before = before.host + before.kept + before.device;

        let mut slept = BTreeSet::new();
        let mut released_handles = 0usize;

        if let Some(branch) = target {
            if !self.multiverse.has_branch(branch) {
                let known = self.multiverse.branch_names();
                return Err(format!(
                    "unknown universe `{branch}`; live branches are [{}]",
                    known.join(", ")
                ));
            }
            let ws_key = self
                .multiverse
                .branch_workspace_key(branch)
                .map(str::to_owned)
                .unwrap_or_else(|| DEFAULT_BRANCH.to_owned());
            if let Some(tc) = self.multiverse.tile_cache.get_mut(branch)
                && let Some(h) = tc.last_output.take()
            {
                let _ = self.runtime.release(h);
                released_handles += 1;
            }
            if ws_key == self.multiverse.active_workspace {
                released_handles += self.world.evaluator.evict_outputs(&mut self.runtime);
            } else if let Some(ws) = self.multiverse.workspaces.get_mut(&ws_key)
                && let Some(world) = ws.world.as_mut()
            {
                released_handles += world.evaluator.evict_outputs(&mut self.runtime);
            }
            slept.insert(branch.to_owned());
        } else {
            let (slept_off, count) = self.sleep_offstage_workspaces();
            slept.extend(slept_off);
            released_handles += count;
        }

        let after = self.runtime().host().census();
        let bytes_after = after.host + after.kept + after.device;
        let freed_bytes = bytes_before.saturating_sub(bytes_after);

        Ok(UniverseSleepResult {
            slept_branches: slept.into_iter().collect(),
            released_handles,
            freed_bytes,
            sharing: self.compute_sharing(),
        })
    }

    /// Evicts intermediate node outputs and cached tile thumbnails for every
    /// branch/workspace not currently mounted on the visible Multiverse Stage
    /// page (and not currently active as `Session.world`).
    pub(super) fn sleep_offstage_workspaces(&mut self) -> (Vec<String>, usize) {
        let mut visible_branches = BTreeSet::new();
        if self.multiverse.stage.is_grid_active() {
            for b in self.multiverse.stage.visible_branches() {
                visible_branches.insert(b.clone());
            }
        } else if let Some(head) = self.multiverse.head_branch.as_ref() {
            visible_branches.insert(head.clone());
        }

        let mut visible_workspaces = BTreeSet::new();
        if !self.multiverse.active_workspace.is_empty() {
            visible_workspaces.insert(self.multiverse.active_workspace.clone());
        }
        for b in &visible_branches {
            if let Some(ws) = self.multiverse.branch_workspace_key(b) {
                visible_workspaces.insert(ws.to_owned());
            }
        }

        let all_branches = self.multiverse.branch_names();
        let mut slept = BTreeSet::new();
        let mut released_handles = 0usize;

        for branch in &all_branches {
            if visible_branches.contains(branch) {
                continue;
            }
            if let Some(tc) = self.multiverse.tile_cache.get_mut(branch)
                && let Some(h) = tc.last_output.take()
            {
                let _ = self.runtime.release(h);
                released_handles += 1;
                slept.insert(branch.clone());
            }
        }

        let parked_keys: Vec<String> = self
            .multiverse
            .workspaces
            .keys()
            .filter(|k| !visible_workspaces.contains(*k))
            .cloned()
            .collect();
        for ws_key in parked_keys {
            let freed = if let Some(ws) = self.multiverse.workspaces.get_mut(&ws_key)
                && let Some(world) = ws.world.as_mut()
            {
                world.evaluator.evict_outputs(&mut self.runtime)
            } else {
                0
            };
            if freed > 0 {
                released_handles += freed;
                for branch in &all_branches {
                    if !visible_branches.contains(branch)
                        && self.multiverse.branch_workspace_key(branch) == Some(ws_key.as_str())
                    {
                        slept.insert(branch.clone());
                    }
                }
            }
        }

        (slept.into_iter().collect(), released_handles)
    }

    /// Swaps `self.world` (backing, warm evaluator, and PQ capsule provenance)
    /// with the workspace named `target_ws` in a single O(1) exchange.
    pub(super) fn switch_workspace_to(&mut self, target_ws: &str) -> Result<(), String> {
        if self.multiverse.active_workspace == target_ws {
            return Ok(());
        }
        let next_ws = self
            .multiverse
            .workspaces
            .get_mut(target_ws)
            .ok_or_else(|| format!("universe workspace `{target_ws}` does not exist"))?;
        let next_world = next_ws
            .world
            .take()
            .ok_or_else(|| format!("workspace `{target_ws}` world is not parked"))?;

        let prev_key =
            std::mem::replace(&mut self.multiverse.active_workspace, target_ws.to_owned());
        let prev_world = std::mem::replace(&mut self.world, next_world);
        self.multiverse
            .workspaces
            .entry(prev_key)
            .or_default()
            .world = Some(prev_world);

        self.repin_at = None;
        self.clear_finish_used_key();
        self.set_audio_offload(None);
        self.apply_active_world_work_limit();
        Ok(())
    }
}
