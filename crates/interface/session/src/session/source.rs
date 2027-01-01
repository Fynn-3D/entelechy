//! Source-backed session operations: opening over a [`Store`], syncing `.esn`
//! and `.ent` files, folder bindings, and read/write/delete allowances.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::store::Store;
use entelechy_documents::{Event, inputs, kernels, scene, writes};
use entelechy_formats::ppm;
use entelechy_kernel::{KernelId, Runtime};

use super::{BEST, Backing, Claim, Docs, Session, TURN};
use crate::{Limits, SessionError};

impl Session {
    /// Creates a CPU-backed session; [`Session::sync`] loads files.
    /// `library` is an extra directory or file of Kernels.
    pub fn open(scene: &Path, library: Option<&Path>, budget_words: usize) -> Self {
        Self::open_with(
            scene,
            library,
            Runtime::with_backend(budget_words, Box::new(entelechy_cpu::CpuBackend)),
        )
    }

    /// Creates a session over a runtime the caller built.
    pub fn open_with(scene: &Path, library: Option<&Path>, runtime: Runtime) -> Self {
        Self::open_in(Arc::new(crate::Disk::default()), scene, library, runtime)
    }

    /// Builds a fresh document-backed [`Backing`] over `store` and `scene`.
    pub(crate) fn make_docs_backing(
        store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
    ) -> Backing {
        let reads = Arc::new(std::sync::Mutex::new(
            entelechy_documents::reads::Reads::default(),
        ));
        let store: Arc<dyn Store> = Arc::new(entelechy_documents::reads::Held::new(
            store,
            Arc::clone(&reads),
        ));
        Backing::Documents(Box::new(Docs {
            scene: scene::Scene::new(store, scene, library),
            kernels: kernels::Kernels::default(),
            inputs: inputs::Inputs::default(),
            reads,
            writes: writes::Writes::default(),
            nothing_saved: false,
            placed: BTreeMap::new(),
            placed_at: None,
            idle: BTreeMap::new(),
            unrun: BTreeMap::new(),
            shaped: None,
            history: entelechy_documents::history::History::default(),
            origin: crate::Origin::Local,
            claim: Claim::None,
            later: Vec::new(),
            resized: false,
            bound: BTreeMap::new(),
            chosen: None,
            accepted: BTreeMap::new(),
            organ: None,
            compose_draft: None,
            working_buffer: None,
        }))
    }

    /// Creates a session whose documents are in `store`: the disk, or
    /// files handed in ([`crate::Memory`]).
    pub fn open_in(
        store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
        runtime: Runtime,
    ) -> Self {
        Self::from_backing(runtime, Self::make_docs_backing(store, scene, library))
    }

    /// Where the session's documents are. Callers acting for others go
    /// through [`Session::read_file`], [`Session::write_file`] and
    /// [`Session::write_scene`], which check allowances first.
    pub(crate) fn store(&self) -> &dyn Store {
        self.world.backing.docs().scene.store().as_ref()
    }

    /// Opens `scene` in `store` on `backend` and reads it, reads
    /// restricted from the start when `hold_reads`
    /// ([`Session::restrict_reads`]). With `best`, the first of GPU, JIT,
    /// interpreter on which the runtime opens and the scene loads; each
    /// passed over is listed with why. The error is why the scene failed
    /// on the last tried.
    pub fn open_loaded(
        store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
        hold_reads: bool,
    ) -> Result<crate::Loaded, String> {
        let one = [backend];
        let named: &[&str] = match backend {
            "best" => BEST,
            _ => &one,
        };
        let mut passed_over = Vec::new();
        let mut last = String::new();
        for name in named {
            let (main, ordered, display) = match Self::opened(name, wait) {
                Ok(opened) => opened,
                Err(why) if named.len() > 1 => {
                    passed_over.push(format!("{name}: {why}"));
                    continue;
                }
                Err(why) => return Err(why),
            };
            let warm = crate::Warm::over(main, ordered, limits);
            let mut session = Self::open_in(Arc::clone(&store), scene, library, warm.runtime());
            if hold_reads {
                session.restrict_reads()?;
            }
            // In a page (no thread can start) the Kernels prepare in turns
            // from the first load: it is opened waiting for them, and the
            // frames prepare them a few at a time instead of one long sync.
            let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
            if turns {
                session.set_background(true);
            }
            let events = session.sync_a_turn();
            let refused = events
                .iter()
                .any(|event| matches!(event, Event::SceneRejected(_) | Event::Rejected { .. }));
            if session.graph().is_some() || (turns && session.scene_waiting() && !refused) {
                return Ok(crate::Loaded {
                    session,
                    warm,
                    display,
                    events,
                    passed_over,
                });
            }
            last = events
                .iter()
                .find_map(|event| match event {
                    Event::SceneRejected(error) => Some(error.to_string()),
                    Event::Rejected { path, error } => Some(format!("{}: {error}", path.display())),
                    _ => None,
                })
                .unwrap_or_else(|| format!("{} did not load", scene.display()));
            passed_over.push(format!("{name}: the scene did not load: {last}"));
        }
        Err(if last.is_empty() {
            format!("no backend opens: {}", passed_over.join("; "))
        } else {
            last
        })
    }

    /// The scene's font nodes, every level's: each the externals its
    /// glyphs, outlines and metrics are in, and where its codes come from.
    pub fn fonts(&self) -> &[entelechy_scene::FontNode] {
        self.world
            .backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().fonts)
    }

    /// The outputs the scene gives Host devices (`to sound`, `to pointer`,
    /// ...), one a device.
    pub fn devices(&self) -> &[entelechy_scene::Present] {
        self.world
            .backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().presented)
    }

    /// The scene's files nodes, at every level.
    pub fn file_nodes(&self) -> &[entelechy_scene::FilesNode] {
        self.world
            .backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().file_nodes)
    }

    /// The scene's fields nodes, at every level.
    pub fn field_nodes(&self) -> &[entelechy_scene::FieldsNode] {
        self.world
            .backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().field_nodes)
    }

    /// The scene document (empty path for compiled bundle/capsule sessions).
    pub fn root(&self) -> &Path {
        self.world
            .backing
            .try_docs()
            .map_or_else(|| Path::new(""), |docs| docs.scene.root())
    }

    /// The type of the param `name` the scene declares, as written; an
    /// undeclared one is refused, saying where it lives instead. `None`
    /// before a scene loads, which holds any name.
    pub fn param_type(&mut self, name: &str) -> Result<Option<String>, String> {
        self.settle_lowering();
        let Some(docs) = self.world.backing.try_docs() else {
            return Ok(self
                .graph()
                .and_then(|g| g.params.iter().find(|p| p.name == name))
                .map(|p| p.ty.to_string()));
        };
        docs.scene
            .declared_param(name)
            .map(|param| param.map(|param| param.ty.to_string()))
    }

    /// Reads on a scene being lowered on another thread, waiting for it:
    /// a param is judged by the newest scene read, whatever the thread's
    /// timing. What it says is said by the next sync.
    pub(crate) fn settle_lowering(&mut self) {
        let Some(docs) = self.world.backing.try_docs_mut() else {
            return;
        };
        let mut events = Vec::new();
        docs.scene
            .land_lowering(&mut docs.kernels, &mut self.runtime, &mut events);
        docs.later.extend(events);
    }

    /// Starts the world over as the scene opened it, the Kernels and the
    /// documents kept: every `async` run landed, every pin dropped, every
    /// port's committed state forgotten, every parameter back at its
    /// default, what the frames gave the font and files nodes forgotten
    /// (their codes, their paths and the files read for them), and the
    /// documents read again. What a replay needs before
    /// it plays on a session another played on: the session's Kernels,
    /// prepared and compiled, and the outputs no state feeds, stay as
    /// they were.
    pub fn start_over(&mut self) -> Vec<Event> {
        let _ = self.settle();
        for pin in std::mem::take(&mut self.pins) {
            for inner in self.pinned_by(&pin) {
                self.world.evaluator.unpin(&inner);
            }
        }
        self.repin_at = None;
        self.reset_state();
        if let Some(b) = self.world.backing.bundled_mut() {
            b.params.clear();
            return Vec::new();
        }
        {
            let docs = self.world.backing.docs_mut();
            docs.inputs
                .start_fed_over(docs.scene.files(), self.runtime.host_mut());
        }
        self.settle_lowering();
        {
            let docs = self.world.backing.docs_mut();
            let overridden: Vec<String> = docs.scene.params().keys().cloned().collect();
            docs.scene.clear_params();
            for name in overridden {
                docs.history
                    .changed(crate::Change::Param { name }, docs.origin.clone());
            }
        }
        self.sync()
    }

    /// Every document the session currently watches.
    pub fn watched(&self) -> Vec<PathBuf> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Vec::new();
        };
        docs.kernels
            .documents()
            .into_iter()
            .chain(docs.inputs.watched())
            .collect()
    }

    /// Imports a PPM file as the external image `name`.
    pub fn bind_external(&mut self, name: &str, path: &Path) -> Result<(), SessionError> {
        let image = ppm::read(path).map_err(|e| SessionError::Image(path.to_path_buf(), e))?;
        let host = self.runtime.host_mut();
        let handle = host.adopt_image(image).map_err(SessionError::Host)?;
        self.world
            .backing
            .docs_mut()
            .inputs
            .hold(host, name, handle);
        Ok(())
    }

    /// Reconciles the runtime with its store and reports what changed, in
    /// order: finished replacements, documents, inputs, placements. A
    /// changed scene is read and said by this sync.
    pub fn sync(&mut self) -> Vec<Event> {
        let mut events = self.sync_apart(false);
        // Asked for, a sync lands what it read: in turns (a page), what
        // waits is prepared now. Frames and loading take a turn at a time
        // ([`Session::sync_a_turn`]).
        if self.runtime.prepares_in_turns() && self.preparing_left() > 0 {
            self.runtime.prepare_turn(usize::MAX);
            events.extend(self.sync_apart(false));
            self.finish_all_turns();
        }
        events
    }

    /// A sync that, where Kernels prepare in turns (a page), prepares only
    /// a turn's few: what loading a scene, frame by frame, gives the page
    /// between. Elsewhere it is [`Session::sync`].
    pub fn sync_a_turn(&mut self) -> Vec<Event> {
        self.sync_apart(false)
    }

    /// [`Session::sync`] for a frame: where replacements prepare off the
    /// frames, a changed scene is lowered on another thread while the
    /// running one goes on, and said by the sync it lands on.
    pub fn sync_on_frame(&mut self) -> Vec<Event> {
        self.sync_apart(true)
    }

    pub(super) fn sync_apart(&mut self, apart: bool) -> Vec<Event> {
        if self.world.backing.try_docs().is_none() {
            return Vec::new();
        }
        let mut events = std::mem::take(&mut self.world.backing.docs_mut().later);
        // Where no thread can start (a page), the Kernels waiting are
        // prepared for a moment each sync ([`TURN`]), so the page and its
        // device get their turns between them; elsewhere the workers do.
        let began = entelechy_kernel::clock::now();
        while self.runtime.prepare_turn(1) > 0 && entelechy_kernel::clock::since(began) < TURN {}
        let store = Arc::clone(self.world.backing.docs().scene.store());
        // Every document walks the files it reaches; a path is looked at
        // once a sync.
        store.sync_begins();
        let reads = Arc::clone(&self.world.backing.docs().reads);
        let readable =
            |path: &Path| entelechy_documents::reads::lock(&reads).check(store.as_ref(), path);
        {
            let docs = self.world.backing.docs_mut();
            docs.scene.sync(
                &mut docs.kernels,
                &mut self.runtime,
                &mut events,
                &readable,
                apart,
            );
        }
        // Externals the caller's overrides bind to files, bound when new.
        let bound_now = self.world.backing.docs().scene.bound().to_vec();
        for (name, path) in bound_now {
            if self.world.backing.docs().bound.get(&name) == Some(&path) {
                continue;
            }
            match self.bind_external(&name, &path) {
                Ok(()) => {
                    events.push(Event::Loaded {
                        name: name.clone(),
                        path: path.clone(),
                        detail: "bound by the caller".into(),
                    });
                    self.world.backing.docs_mut().bound.insert(name, path);
                }
                Err(error) => events.push(Event::Rejected {
                    path: path.clone(),
                    error: crate::Diagnostic::new(error.to_string()),
                }),
            }
        }
        // The first-loaded scene's own documents and input files, worked
        // out only while reads wait for them. A first load whose Kernels
        // still prepare in turns (a page) has no scene running yet: it reads
        // freely until it lands, and is fixed then.
        let landing = self.world.backing.docs().scene.graph().is_none() && self.scene_waiting();
        let read_from: Vec<PathBuf> =
            if entelechy_documents::reads::lock(&reads).wants_directories() && !landing {
                let docs = self.world.backing.docs();
                let files = docs.scene.files();
                docs.scene
                    .read_from()
                    .into_iter()
                    .chain(
                        files
                            .assets
                            .iter()
                            .filter_map(|asset| asset.path.parent().map(Path::to_path_buf)),
                    )
                    .chain(files.sequences.iter().map(|(_, dir, ..)| dir.clone()))
                    .chain(files.checks.iter().map(|(_, path)| path.clone()))
                    .chain(files.files.iter().map(|(_, dir)| dir.clone()))
                    .chain(files.outlines.iter().map(|(_, path)| path.clone()))
                    .chain(
                        files
                            .fonts
                            .iter()
                            .filter_map(|font| font.path.parent().map(Path::to_path_buf)),
                    )
                    .chain(files.file_nodes.iter().map(|node| node.dir.clone()))
                    .chain(files.field_nodes.iter().map(|node| node.dir.clone()))
                    .collect()
            } else {
                Vec::new()
            };
        if !landing {
            entelechy_documents::reads::lock(&reads).settle(store.as_ref(), &read_from);
        }
        let on_device = {
            let docs = self.world.backing.docs_mut();
            let tables =
                entelechy_documents::inputs::table_elements(docs.scene.graph(), &self.runtime);
            let unread: Vec<PathBuf> = if docs.nothing_saved {
                docs.scene
                    .files()
                    .writes
                    .iter()
                    .filter(|write| docs.writes.author(store.as_ref(), &write.path).is_none())
                    .map(|write| write.path.clone())
                    .collect()
            } else {
                Vec::new()
            };
            let declared = entelechy_documents::inputs::Declared {
                graph: docs.scene.graph(),
                files: docs.scene.files(),
                tables: &tables,
                unread: &unread,
            };
            docs.inputs
                .sync(&store, &declared, &readable, &mut self.runtime, &mut events)
        };
        self.copies_let_go.extend(on_device);
        {
            let docs = self.world.backing.docs_mut();
            let clipboards = docs.scene.files().fed_by(crate::devices::CLIPBOARD);
            let already = clipboards.iter().all(|name| docs.inputs.holds(name));
            let inputs = &mut docs.inputs;
            let said = self.board.sync(
                &clipboards,
                already,
                self.runtime.host_mut(),
                |host, name, h| {
                    inputs.hold(host, name, h);
                },
            );
            events.extend(said.into_iter().map(|why| Event::Rejected {
                path: PathBuf::from(crate::devices::CLIPBOARD),
                error: crate::Diagnostic::new(why),
            }));
        }
        self.seed_shell_devices();
        self.finish_used();
        if self.runtime.prepares_in_turns() && entelechy_kernel::clock::since(began) < TURN {
            self.finish_turn();
        }
        self.sync_placements(&mut events);
        self.sync_shape(&mut events);
        {
            let docs = self.world.backing.docs_mut();
            events.append(&mut docs.inputs.take_frame_events());
            events.append(&mut docs.writes.take_events());
        }
        self.remember(&events);
        store.sync_ends();
        events
    }

    /// Reads what the scene saved for itself on disk as if it were not
    /// there, until this run writes it: a replay starts from the same
    /// files whoever has played the scene before it.
    pub fn start_from_nothing_saved(&mut self) {
        self.world.backing.docs_mut().nothing_saved = true;
    }

    /// Allows the scene's outputs to be written to files in `dir` and
    /// under it (`output name <- source to "file";`). Outputs are written
    /// only where allowed.
    pub fn allow_writes(&mut self, dir: &Path) -> Result<(), String> {
        let docs = self.world.backing.docs_mut();
        docs.writes.allow(docs.scene.store().as_ref(), dir)
    }

    /// Allows an output `to files` to remove and rename files in `dir` and
    /// under it; writing them still needs [`Session::allow_writes`].
    pub fn allow_deletes(&mut self, dir: &Path) -> Result<(), String> {
        let docs = self.world.backing.docs_mut();
        docs.writes.allow_deletes(docs.scene.store().as_ref(), dir)
    }

    /// Restricts input reads to the scene's own directories (its own, its
    /// placed graphs', its libraries' and packages') and those
    /// [`Session::allow_reads`] allowed; for sessions an agent drives
    /// (`serve`, `--serve`, `entelechy_request`). Refused after the first
    /// sync; the directories are fixed as the scene first loads.
    pub fn restrict_reads(&mut self) -> Result<(), String> {
        entelechy_documents::reads::lock(&self.world.backing.docs().reads).restrict()
    }

    /// Allows the scene's inputs to be read from files in `dir` and under
    /// it, where reads are restricted ([`Session::restrict_reads`]).
    pub fn allow_reads(&mut self, dir: &Path) -> Result<(), String> {
        entelechy_documents::reads::lock(&self.world.backing.docs().reads).allow(self.store(), dir)
    }

    /// Allows a write to the one file `path`, named by the person running
    /// the session (`--save`, `--out`). Its directory stays closed.
    pub fn allow_write_to(&mut self, path: &Path) -> Result<(), String> {
        let docs = self.world.backing.docs_mut();
        docs.writes.allow_file(docs.scene.store().as_ref(), path)
    }

    /// Places the scene's inputs and outputs where `overrides` say: the
    /// running scene's at once (read again at the next sync), every scene
    /// read after. A name the scene does not read or write from a file is
    /// refused, and nothing changes.
    pub fn place(
        &mut self,
        overrides: entelechy_documents::overrides::Overrides,
    ) -> Result<(), String> {
        self.world.backing.docs_mut().scene.place(overrides)?;
        self.repin_at = None;
        Ok(())
    }

    /// Where the caller places the scene's inputs and outputs.
    pub fn overrides(&self) -> &entelechy_documents::overrides::Overrides {
        self.world.backing.docs().scene.overrides()
    }

    /// A folder the person chose for the scene: each of `names`, an input
    /// or an output that reads or writes a directory (`files`, `checks`,
    /// `outline`, `to files`), placed there, and the folder given each of
    /// `grants` (`file.read`, `file.write`, `file.delete`), reads always.
    /// A folder chosen before gives back what it was given. Refused,
    /// nothing changes.
    pub fn choose_folder(
        &mut self,
        names: &[String],
        dir: &Path,
        grants: &[String],
    ) -> Result<(), String> {
        if self.world.backing.docs().scene.graph().is_none() {
            return Err("no scene runs to take a folder".into());
        }
        if !self.store().is_dir(dir) {
            return Err(format!("{} is not a directory", dir.display()));
        }
        let mut overrides = self.world.backing.docs().scene.overrides().clone();
        for name in names {
            match entelechy_documents::overrides::kind_of(
                self.world.backing.docs().scene.written(),
                name,
            ) {
                Some(entelechy_documents::overrides::Kind::Directory) => {}
                Some(entelechy_documents::overrides::Kind::File) => {
                    return Err(format!(
                        "`{name}` reads or writes a file, not a directory: a folder cannot be chosen for it"
                    ));
                }
                None => {
                    return Err(format!(
                        "the scene reads and writes nothing named `{name}` from files"
                    ));
                }
            }
            if self
                .world
                .backing
                .docs()
                .scene
                .written()
                .writes
                .iter()
                .any(|w| &w.output == name)
            {
                overrides.outputs.insert(name.clone(), dir.to_path_buf());
            } else {
                overrides.inputs.insert(name.clone(), dir.to_path_buf());
            }
        }
        let allowances = std::iter::once("file.read")
            .chain(grants.iter().map(String::as_str))
            .map(|grant| crate::parse_allow(&format!("{grant}={}", dir.display())))
            .collect::<Result<Vec<_>, _>>()?;
        self.world.backing.docs_mut().scene.place(overrides)?;
        self.repin_at = None;
        if let Some((before, _)) = self.world.backing.docs_mut().chosen.take() {
            let docs = self.world.backing.docs_mut();
            let store = Arc::clone(docs.scene.store());
            docs.writes.revoke(store.as_ref(), &before);
            entelechy_documents::reads::lock(&docs.reads).revoke(store.as_ref(), &before);
        }
        for allowance in &allowances {
            self.allow(allowance)?;
        }
        self.world.backing.docs_mut().chosen = Some((dir.to_path_buf(), allowances));
        Ok(())
    }

    /// The folder last chosen ([`Session::choose_folder`]).
    pub fn chosen_folder(&self) -> Option<&Path> {
        self.world
            .backing
            .try_docs()?
            .chosen
            .as_ref()
            .map(|(dir, _)| dir.as_path())
    }

    /// Grants what a command line's `--allow` said.
    pub fn allow(&mut self, allowance: &crate::Allowance) -> Result<(), String> {
        match allowance {
            crate::Allowance::FileRead(dir) => self.allow_reads(dir),
            crate::Allowance::FileWrite(dir) => self.allow_writes(dir),
            crate::Allowance::FileDelete(dir) => self.allow_deletes(dir),
            crate::Allowance::ClipboardRead => {
                self.board.allow_read();
                Ok(())
            }
            crate::Allowance::ClipboardWrite => {
                self.board.allow_write();
                Ok(())
            }
        }
    }

    /// Whether `text`, as the scene document, would be taken whole: it
    /// lowers, its placed documents load, and each Kernel it defines
    /// compiles within the session's grants. Side-effect free; callers ask
    /// before replacing the document.
    pub fn check_scene(&self, text: &str) -> Result<(), crate::Diagnostic> {
        let granted = |module: &entelechy_ir::Validated| {
            self.runtime
                .granted(module)
                .map_err(|why| crate::Diagnostic::new(why.to_string()))
        };
        let readable = |path: &Path| self.allowed_read(path);
        self.world
            .backing
            .docs()
            .scene
            .check(text, &readable, &granted)
    }

    /// Whether this session restricts reads to allowed directories (always true
    /// for bundled/capsule sessions and any served session after `restrict_reads`).
    pub fn reads_restricted(&self) -> bool {
        let Some(docs) = self.world.backing.try_docs() else {
            return true;
        };
        entelechy_documents::reads::lock(&docs.reads).is_restricted()
    }

    /// Resolved directories explicitly allowed via [`Session::allow_reads`].
    pub(crate) fn allowed_read_dirs(&self) -> Vec<PathBuf> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Vec::new();
        };
        entelechy_documents::reads::lock(&docs.reads)
            .allowed_dirs()
            .to_vec()
    }

    /// Whether `path` may be read on the session's behalf: anywhere,
    /// unless reads are restricted ([`Session::restrict_reads`]), and then
    /// where the scene's documents are or use, in a package directory, or
    /// where allowed. Bundled/capsule sessions refuse arbitrary host reads.
    pub fn allowed_read(&self, path: &Path) -> Result<(), String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Err(format!(
                "cannot read {}: bundled/capsule session has no host filesystem read authority",
                path.display()
            ));
        };
        entelechy_documents::reads::lock(&docs.reads).check(self.store(), path)
    }

    /// Where a write to `path` lands, if inside an allowed directory
    /// ([`Session::allow_writes`]). Callers acting for an agent ask this
    /// before every write. Bundled/capsule sessions refuse arbitrary host writes.
    pub fn allowed_write(&self, path: &Path) -> Result<PathBuf, String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Err(format!(
                "cannot write {}: bundled/capsule session has no host filesystem write authority",
                path.display()
            ));
        };
        docs.writes.place(docs.scene.store().as_ref(), path)
    }

    /// The scene document's text as it stands in the store.
    pub fn scene_text(&self) -> std::io::Result<String> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "bundled session has no scene document",
            ));
        };
        self.store().read_text(docs.scene.root())
    }

    /// Whether the active scene root is held in memory (`Kept` / `Memory`)
    /// rather than backed directly by disk.
    pub fn is_memory_backed(&self) -> bool {
        let Some(docs) = self.world.backing.try_docs() else {
            return true;
        };
        let root = docs.scene.root();
        self.store()
            .stamp(root)
            .is_some_and(|stamp| stamp.is_in_memory())
    }

    /// Attaches metadata describing the mounted read-only Creation Organ base
    /// backing this session's editable overlay.
    pub fn set_organ_info(&mut self, info: Option<crate::OrganInfo>) {
        self.world.backing.docs_mut().organ = info;
    }

    /// Mounted read-only Creation Organ metadata, if this session runs over
    /// an organ overlay.
    pub fn organ_info(&self) -> Option<&crate::OrganInfo> {
        self.world.backing.try_docs()?.organ.as_ref()
    }

    /// Exports a deterministic pre-linked binary IR pack containing every
    /// cached validated IR module for this session's published non-native
    /// Kernels. The returned bytes can be saved as `organ.ir` or embedded in a
    /// `.json` organ archive's `ir_cache` field for instant zero-compile mounts.
    pub fn export_ir_pack(&self) -> (Vec<u8>, usize) {
        let ids: BTreeSet<KernelId> = self
            .runtime
            .kernels()
            .filter(|v| v.native().is_none())
            .map(|v| v.id().clone())
            .collect();
        if ids.is_empty() {
            return (entelechy_documents::ir_cache::export_pack(&[]), 0);
        }
        entelechy_documents::ir_cache::export_pack_for_ids(Some(&ids))
    }
}
