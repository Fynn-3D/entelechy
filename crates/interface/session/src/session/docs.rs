//! Document-backed session operations: opening over a [`Store`], syncing
//! `.esn` and `.ent` sources, input/output allowances, live composition and
//! Kernel publishing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_documents::store::Store;
use entelechy_documents::{Event, inputs, kernels, scene, writes};
use entelechy_formats::ppm;
use entelechy_kernel::{Expect, KernelId, Runtime};

use super::{BEST, Backing, Claim, Docs, Session, TURN};
use crate::{Limits, Publishing, PublishingBatch, PublishingItem, SessionError};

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

type CheckedBatch = (Vec<(PathBuf, String)>, Vec<(PathBuf, Vec<u8>)>);

fn is_code_document(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ent" | "esn" | "replay")
    )
}

fn is_field_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("field"))
}

fn is_binary_asset_extension(path: &Path) -> bool {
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

/// Resolves `path` (relative to `dir` or whole) as a document a compose may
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
        self.backing.docs().scene.store().as_ref()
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
            let built = match Self::build(name, limits, wait) {
                Ok(built) => built,
                Err(why) if named.len() > 1 => {
                    passed_over.push(format!("{name}: {why}"));
                    continue;
                }
                Err(why) => return Err(why),
            };
            let mut session = Self::open_in(Arc::clone(&store), scene, library, built.runtime);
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
                    display: built.display,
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
        self.backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().fonts)
    }

    /// The outputs the scene gives Host devices (`to sound`, `to pointer`,
    /// ...), one a device.
    pub fn devices(&self) -> &[entelechy_scene::Present] {
        self.backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().presented)
    }

    /// The scene's files nodes, at every level.
    pub fn file_nodes(&self) -> &[entelechy_scene::FilesNode] {
        self.backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().file_nodes)
    }

    /// The scene's fields nodes, at every level.
    pub fn field_nodes(&self) -> &[entelechy_scene::FieldsNode] {
        self.backing
            .try_docs()
            .map_or(&[], |docs| &docs.scene.files().field_nodes)
    }

    /// The scene document (empty path for compiled bundle/capsule sessions).
    pub fn root(&self) -> &Path {
        self.backing
            .try_docs()
            .map_or_else(|| Path::new(""), |docs| docs.scene.root())
    }

    /// The type of the param `name` the scene declares, as written; an
    /// undeclared one is refused, saying where it lives instead. `None`
    /// before a scene loads, which holds any name.
    pub fn param_type(&mut self, name: &str) -> Result<Option<String>, String> {
        self.settle_lowering();
        let Some(docs) = self.backing.try_docs() else {
            return Ok(None);
        };
        docs.scene
            .declared_param(name)
            .map(|param| param.map(|param| param.ty.to_string()))
    }

    /// Reads on a scene being lowered on another thread, waiting for it:
    /// a param is judged by the newest scene read, whatever the thread's
    /// timing. What it says is said by the next sync.
    pub(crate) fn settle_lowering(&mut self) {
        let mut events = Vec::new();
        let docs = self.backing.docs_mut();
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
                self.evaluator.unpin(&inner);
            }
        }
        self.repin_at = None;
        self.reset_state();
        {
            let docs = self.backing.docs_mut();
            docs.inputs
                .start_fed_over(docs.scene.files(), self.runtime.host_mut());
        }
        self.settle_lowering();
        {
            let docs = self.backing.docs_mut();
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
        let Some(docs) = self.backing.try_docs() else {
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
        self.backing.docs_mut().inputs.hold(host, name, handle);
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
        let mut events = std::mem::take(&mut self.backing.docs_mut().later);
        // Where no thread can start (a page), the Kernels waiting are
        // prepared for a moment each sync ([`TURN`]), so the page and its
        // device get their turns between them; elsewhere the workers do.
        let began = entelechy_kernel::clock::now();
        while self.runtime.prepare_turn(1) > 0 && entelechy_kernel::clock::since(began) < TURN {}
        let store = Arc::clone(self.backing.docs().scene.store());
        // Every document walks the files it reaches; a path is looked at
        // once a sync.
        store.sync_begins();
        let reads = Arc::clone(&self.backing.docs().reads);
        let readable =
            |path: &Path| entelechy_documents::reads::lock(&reads).check(store.as_ref(), path);
        {
            let docs = self.backing.docs_mut();
            docs.scene.sync(
                &mut docs.kernels,
                &mut self.runtime,
                &mut events,
                &readable,
                apart,
            );
        }
        // Externals the caller's overrides bind to files, bound when new.
        let bound_now = self.backing.docs().scene.bound().to_vec();
        for (name, path) in bound_now {
            if self.backing.docs().bound.get(&name) == Some(&path) {
                continue;
            }
            match self.bind_external(&name, &path) {
                Ok(()) => {
                    events.push(Event::Loaded {
                        name: name.clone(),
                        path: path.clone(),
                        detail: "bound by the caller".into(),
                    });
                    self.backing.docs_mut().bound.insert(name, path);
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
        let landing = self.backing.docs().scene.graph().is_none() && self.scene_waiting();
        let read_from: Vec<PathBuf> =
            if entelechy_documents::reads::lock(&reads).wants_directories() && !landing {
                let docs = self.backing.docs();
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
            let docs = self.backing.docs_mut();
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
            let docs = self.backing.docs_mut();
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
        self.finish_used();
        if self.runtime.prepares_in_turns() && entelechy_kernel::clock::since(began) < TURN {
            self.finish_turn();
        }
        self.sync_placements(&mut events);
        self.sync_shape(&mut events);
        {
            let docs = self.backing.docs_mut();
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
        self.backing.docs_mut().nothing_saved = true;
    }

    /// Allows the scene's outputs to be written to files in `dir` and
    /// under it (`output name <- source to "file";`). Outputs are written
    /// only where allowed.
    pub fn allow_writes(&mut self, dir: &Path) -> Result<(), String> {
        let docs = self.backing.docs_mut();
        docs.writes.allow(docs.scene.store().as_ref(), dir)
    }

    /// Allows an output `to files` to remove and rename files in `dir` and
    /// under it; writing them still needs [`Session::allow_writes`].
    pub fn allow_deletes(&mut self, dir: &Path) -> Result<(), String> {
        let docs = self.backing.docs_mut();
        docs.writes.allow_deletes(docs.scene.store().as_ref(), dir)
    }

    /// Restricts input reads to the scene's own directories (its own, its
    /// placed graphs', its libraries' and packages') and those
    /// [`Session::allow_reads`] allowed; for sessions an agent drives
    /// (`serve`, `--serve`, `entelechy_request`). Refused after the first
    /// sync; the directories are fixed as the scene first loads.
    pub fn restrict_reads(&mut self) -> Result<(), String> {
        entelechy_documents::reads::lock(&self.backing.docs().reads).restrict()
    }

    /// Allows the scene's inputs to be read from files in `dir` and under
    /// it, where reads are restricted ([`Session::restrict_reads`]).
    pub fn allow_reads(&mut self, dir: &Path) -> Result<(), String> {
        entelechy_documents::reads::lock(&self.backing.docs().reads).allow(self.store(), dir)
    }

    /// Allows a write to the one file `path`, named by the person running
    /// the session (`--save`, `--out`). Its directory stays closed.
    pub fn allow_write_to(&mut self, path: &Path) -> Result<(), String> {
        let docs = self.backing.docs_mut();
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
        self.backing.docs_mut().scene.place(overrides)?;
        self.repin_at = None;
        Ok(())
    }

    /// Where the caller places the scene's inputs and outputs.
    pub fn overrides(&self) -> &entelechy_documents::overrides::Overrides {
        self.backing.docs().scene.overrides()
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
        if self.backing.docs().scene.graph().is_none() {
            return Err("no scene runs to take a folder".into());
        }
        if !self.store().is_dir(dir) {
            return Err(format!("{} is not a directory", dir.display()));
        }
        let mut overrides = self.backing.docs().scene.overrides().clone();
        for name in names {
            match entelechy_documents::overrides::kind_of(self.backing.docs().scene.written(), name)
            {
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
        self.backing.docs_mut().scene.place(overrides)?;
        self.repin_at = None;
        if let Some((before, _)) = self.backing.docs_mut().chosen.take() {
            let docs = self.backing.docs_mut();
            let store = Arc::clone(docs.scene.store());
            docs.writes.revoke(store.as_ref(), &before);
            entelechy_documents::reads::lock(&docs.reads).revoke(store.as_ref(), &before);
        }
        for allowance in &allowances {
            self.allow(allowance)?;
        }
        self.backing.docs_mut().chosen = Some((dir.to_path_buf(), allowances));
        Ok(())
    }

    /// The folder last chosen ([`Session::choose_folder`]).
    pub fn chosen_folder(&self) -> Option<&Path> {
        self.backing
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
        self.backing.docs().scene.check(text, &readable, &granted)
    }

    /// Whether `path` may be read on the session's behalf: anywhere,
    /// unless reads are restricted ([`Session::restrict_reads`]), and then
    /// where the scene's documents are or use, in a package directory, or
    /// where allowed.
    pub fn allowed_read(&self, path: &Path) -> Result<(), String> {
        entelechy_documents::reads::lock(&self.backing.docs().reads).check(self.store(), path)
    }

    /// Where a write to `path` lands, if inside an allowed directory
    /// ([`Session::allow_writes`]). Callers acting for an agent ask this
    /// before every write.
    pub fn allowed_write(&self, path: &Path) -> Result<PathBuf, String> {
        let docs = self.backing.docs();
        docs.writes.place(docs.scene.store().as_ref(), path)
    }

    /// The scene document's text as it stands in the store.
    pub fn scene_text(&self) -> std::io::Result<String> {
        self.store().read_text(self.backing.docs().scene.root())
    }

    /// Whether the active scene root is held in memory (`Kept` / `Memory`)
    /// rather than backed directly by disk.
    pub fn is_memory_backed(&self) -> bool {
        let Some(docs) = self.backing.try_docs() else {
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
        self.backing.docs_mut().organ = info;
    }

    /// Mounted read-only Creation Organ metadata, if this session runs over
    /// an organ overlay.
    pub fn organ_info(&self) -> Option<&crate::OrganInfo> {
        self.backing.try_docs()?.organ.as_ref()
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

    /// Relative paths (forward slashes) currently written in the topmost
    /// writable [`crate::Kept`] overlay.
    pub fn overlay_relative_paths(&self) -> Vec<String> {
        let Some(docs) = self.backing.try_docs() else {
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

    /// Whether `landed` is a declared scene-local text data input (e.g.
    /// `input pasted = bytes "recipe.txt"`, a `.csv`/`.json`/`.cad` input, or
    /// an organ's `editable_defaults`), never a binary asset.
    pub fn is_declared_text_input(&self, landed: &Path) -> bool {
        if is_code_document(landed) || is_binary_asset_extension(landed) {
            return false;
        }
        let docs = self.backing.docs();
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
        let docs = self.backing.docs();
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
        let docs = self.backing.docs();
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
            let outputs = &ver.manifest().outputs;
            if outputs.iter().any(|o| o.name == "result") {
                return "result".to_owned();
            }
            if let Some(first) = outputs.first() {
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
            }
            self.output(Some(name)).map_err(|e| e.to_string())?
        } else if let Some(node_name) = node {
            let id = entelechy_graph::NodeId(node_name.to_owned().into());
            let resolved_port = port
                .map(str::to_owned)
                .unwrap_or_else(|| self.primary_output_port(&id));
            let port_name = resolved_port.as_str();
            let mut temp_pinned = false;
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
                            .backing
                            .graph()
                            .ok_or_else(|| "no scene is loaded".to_owned())?;
                        self.evaluator.materialize_for_reading(
                            graph,
                            &mut self.runtime,
                            self.backing.handles(),
                            &context,
                            self.backing.params(),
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
                .backing
                .graph()
                .ok_or_else(|| "no scene is loaded".to_owned())?;
            self.evaluator.materialize_for_reading(
                graph,
                &mut self.runtime,
                self.backing.handles(),
                &context,
                self.backing.params(),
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
        ) = match &self.backing {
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
            let producer = graph.outputs.first().and_then(|(_, src)| match src {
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

    /// Returns the scene-relative document path (e.g. `"kernels/fx.ent"` or
    /// `"scene.esn"`) that owns published Kernel `id`, when the session is
    /// document-backed and the owner sits inside the project directory.
    pub fn kernel_owner_relative(&self, id: &KernelId) -> Option<String> {
        let docs = self.backing.try_docs()?;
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
        let docs = self.backing.docs();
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
        let docs = self.backing.docs();
        let store = self.store();
        let root = docs.scene.root();
        let root_canon = store.canonical(root).unwrap_or_else(|_| store.whole(root));
        let dir = root.parent().unwrap_or_else(|| Path::new("."));
        let home = store.canonical(dir).unwrap_or_else(|_| store.whole(dir));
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
            if let Ok(landed) = self.composable(&store.whole(path)) {
                candidates.insert(landed);
            }
        }
        if let Some(reached) =
            reached_documents(store, &root_canon, &scene_text, docs.scene.library())
        {
            for path in reached {
                if let Ok(landed) = self.composable(&store.whole(&path)) {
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
                let Ok(landed) = self.composable(&store.whole(&entry)) else {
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
        let package_dirs: Vec<PathBuf> = store
            .packages()
            .iter()
            .map(|p| store.canonical(p).unwrap_or_else(|_| store.whole(p)))
            .collect();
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
            let docs = self.backing.docs_mut();
            let subject = docs.scene.root().display().to_string();
            docs.history
                .refused(subject, why.to_string(), Some(text), docs.origin.clone());
            return Ok(Err(why));
        }
        let root = self.backing.docs().scene.root().to_path_buf();
        self.store()
            .write(&root, text.as_bytes())
            .map_err(|e| SessionError::Io(root, e))?;
        self.backing.docs_mut().compose_draft = None;
        Ok(Ok(()))
    }

    /// Returns the staged candidate documents from the most recent refused
    /// `compose`, if any.
    pub fn compose_draft(&self) -> Option<&crate::ComposeDraft> {
        self.backing.try_docs()?.compose_draft.as_ref()
    }

    /// Replaces the in-memory `compose` draft with `documents` (clearing it
    /// when empty) and returns the stored draft with its content-derived id.
    pub fn set_compose_draft(
        &mut self,
        documents: BTreeMap<PathBuf, crate::DraftDocument>,
    ) -> Option<crate::ComposeDraft> {
        let docs = self.backing.try_docs_mut()?;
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
        let Some(docs) = self.backing.try_docs_mut() else {
            return false;
        };
        docs.compose_draft.take().is_some()
    }

    fn relative_under_root(&self, path: &Path) -> Option<String> {
        let docs = self.backing.try_docs()?;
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

    fn is_virtual_stage(&self) -> bool {
        let Some(docs) = self.backing.try_docs() else {
            return false;
        };
        if self.store().overlay_paths().is_none() {
            return false;
        }
        docs.scene
            .root()
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "__stage__")
    }

    /// Backing storage mode of the active session: `"capsule"`, `"fork"`,
    /// `"organ"`, `"memory"`, `"bundle"`, or `"disk"`.
    pub fn storage_mode(&self) -> &'static str {
        if self.capsule_trust.is_some() {
            "capsule"
        } else if self.forked_from.is_some() {
            "fork"
        } else if self.organ_info().is_some() {
            "organ"
        } else if self.is_virtual_stage() {
            "memory"
        } else if self.backing.try_docs().is_none() {
            "bundle"
        } else {
            "disk"
        }
    }

    /// Canonical URI or path identifying the active root scene across read-only
    /// capsules (`ent://...`), live-forked capsule overlays (`fork://ent/...`),
    /// pure-memory stages (`mem://stage/...`), and disk-backed projects.
    pub fn scene_display_uri(&self) -> String {
        if let Some(trust) = self.capsule_trust() {
            return format!("ent://{}", trust.world_hash_hex());
        }
        self.display_path(self.root())
    }

    /// Formats `path` honestly for external consumers: paths inside a
    /// live-forked capsule overlay become `fork://ent/<world_hash>/<rel>`,
    /// paths inside the pure-memory stage become `mem://stage/<rel>`, and
    /// disk-backed paths remain unchanged.
    pub fn display_path(&self, path: &Path) -> String {
        if let Some(parent) = self.forked_from
            && let Some(rel) = self.relative_under_root(path)
        {
            return format!("fork://ent/{}/{rel}", crate::pq::encode_hex(&parent));
        }
        if self.is_virtual_stage()
            && let Some(rel) = self.relative_under_root(path)
        {
            return format!("mem://stage/{rel}");
        }
        path.display().to_string()
    }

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
                let docs = self.backing.docs_mut();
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
            .canonical(self.backing.docs().scene.root())
            .unwrap_or_else(|_| self.backing.docs().scene.root().to_path_buf());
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
        let docs = self.backing.docs_mut();
        docs.compose_draft = None;
        if !written.is_empty() {
            docs.history.documents(&written, docs.origin.clone());
        }
        Ok(Ok(()))
    }

    pub(super) fn check_documents(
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
            .canonical(self.backing.docs().scene.root())
            .unwrap_or_else(|_| self.backing.docs().scene.root().to_path_buf());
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
        let extra = self.backing.docs().scene.library();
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

    fn sync_shape(&mut self, events: &mut Vec<Event>) {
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
        let Some(graph) = self.backing.docs().scene.shared_graph().cloned() else {
            return;
        };
        let revision = self.runtime.revision();
        if self
            .backing
            .docs()
            .shaped
            .as_ref()
            .is_some_and(|(known, at)| Arc::ptr_eq(known, &graph) && *at == revision)
        {
            return;
        }
        let docs = self.backing.docs_mut();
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

    fn sync_placements(&mut self, events: &mut Vec<Event>) {
        let Some(graph) = self.backing.docs().scene.shared_graph().cloned() else {
            let docs = self.backing.docs_mut();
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
            && self.backing.docs().placed_at.as_ref().is_some_and(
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
        let docs = self.backing.docs_mut();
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

    /// The events of the later sync on which a request's claimed scene
    /// landed, taken once. Empty when it landed on the request's own sync.
    pub fn take_landing(&mut self) -> Option<Vec<Event>> {
        let docs = self.backing.docs_mut();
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
            let docs = self.backing.docs();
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
                let docs = self.backing.docs_mut();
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
        let docs = self.backing.docs_mut();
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
                let docs = self.backing.docs();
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
                let docs = self.backing.docs_mut();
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
        let docs = self.backing.docs();
        docs.scene
            .prepare_source(source, &docs.kernels, &self.runtime)
    }

    /// Retires a published Kernel; returns whether one was registered.
    pub fn retire_kernel(&mut self, id: &KernelId) -> bool {
        let docs = self.backing.docs_mut();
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
            let docs = self.backing.docs();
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
            "cpu" | "jit" | "gpu" => backend,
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

fn mended_in(store: &dyn Store, fix: &crate::Fix, landed: &[(PathBuf, String)]) -> crate::Fix {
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

fn placed(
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
