//! The flags every session-opening command shares, read in one place:
//! scene, library, inputs and outputs, params, backend, fusion, limits, allowances
//! and grants. Commands read their own flags beside these.

use std::path::{Path, PathBuf};

use entelechy_kernel::{Runtime, Value};

use crate::{Allowance, Limits, Session, parse_allow};

/// What a command line says of the session it opens.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// The scene document.
    pub scene: Option<PathBuf>,
    /// A directory or file of Kernels the scene uses beside its own.
    pub library: Option<PathBuf>,
    /// Where the scene's inputs read and its outputs write, by name
    /// (`--input`, `--output`): a file-backed input or output placed at
    /// the path given, an external the scene leaves to its caller bound
    /// to the file.
    pub overrides: entelechy_documents::overrides::Overrides,
    /// Graph parameters set, by name.
    pub params: Vec<(String, Value)>,
    /// The backend asked for; the command's own default otherwise.
    pub backend: Option<String>,
    /// Whether pointwise producers fuse into their consumers.
    pub fusion: bool,
    /// What the Host may hold and spend.
    pub limits: Limits,
    /// Directories the scene may read from and write into.
    pub allow: Vec<Allowance>,
    /// The capabilities a Kernel may be given (`--grant`); `None` grants
    /// every capability.
    pub grants: Option<entelechy_kernel::Capabilities>,
    /// Where a `use` by name finds a package; see [`environment_packages`].
    pub packages: Vec<PathBuf>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            scene: None,
            library: None,
            overrides: entelechy_documents::overrides::Overrides::default(),
            params: Vec::new(),
            backend: None,
            fusion: true,
            limits: Limits::default(),
            allow: Vec::new(),
            grants: None,
            packages: Vec::new(),
        }
    }
}

/// Directory holding the built-in standard atom packages materialized under
/// [`crate::capsule::transport::pkg_cache_dir`] for native document-enabled
/// builds, or `None` when the package cache is disabled or on `wasm32`.
pub fn builtin_std_packages_dir() -> Option<PathBuf> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if crate::capsule::transport::pkg_cache_disabled() {
            return None;
        }
        let root = crate::capsule::transport::pkg_cache_dir();
        Some(root.join(entelechy_std_packages::shelf_dir_name()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

/// The package directories a front takes from where it runs: each
/// `:`-separated `ENTELECHY_PACKAGES` directory, then the `packages` directory
/// installed beside its executable's `bin` (a release's), then verified
/// packages installed in `<pkg_cache>/shelf`, and finally the built-in
/// standard atom packages bundled with native builds when no release
/// `packages` directory sits beside the executable. A front passes them to
/// the session it opens; the session reads no environment of its own.
pub fn environment_packages() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("ENTELECHY_PACKAGES")
        .map(|dirs| std::env::split_paths(&dirs).collect())
        .unwrap_or_default();
    let installed = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.parent()?.join("packages")))
        .filter(|dir| dir.is_dir());
    let has_installed = installed.is_some();
    dirs.extend(installed);
    if !crate::capsule::transport::pkg_cache_disabled() {
        let cached_shelf = crate::capsule::transport::pkg_shelf_dir();
        if cached_shelf.is_dir() && !dirs.contains(&cached_shelf) {
            dirs.push(cached_shelf);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !has_installed
            && let Some(std_shelf) =
                entelechy_std_packages::ensure_shelf(&crate::capsule::transport::pkg_cache_dir())
            && !dirs.contains(&std_shelf)
        {
            dirs.push(std_shelf);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = has_installed;
    dirs
}

impl SessionOptions {
    /// The defaults, with the packages of [`environment_packages`].
    pub fn from_environment() -> Self {
        Self {
            packages: environment_packages(),
            ..Self::default()
        }
    }

    /// The store the session's documents are read from: the disk, finding
    /// packages in [`SessionOptions::packages`].
    pub fn store(&self) -> std::sync::Arc<dyn crate::Store> {
        std::sync::Arc::new(crate::Disk::with_packages(self.packages.clone()))
    }

    /// Reads `arg` if it is one of these flags or the scene, taking a
    /// value from `next`; returns whether it was. Other flags are the
    /// caller's.
    pub fn read(
        &mut self,
        arg: &str,
        next: &mut dyn FnMut() -> Option<String>,
    ) -> Result<bool, String> {
        let mut value = |flag: &str| next().ok_or_else(|| format!("{flag} needs a value"));
        match arg {
            "--library" => self.library = Some(PathBuf::from(value(arg)?)),
            "--backend" => self.backend = Some(value(arg)?),
            "--no-fusion" => self.fusion = false,
            "--allow" => self.allow.push(parse_allow(&value(arg)?)?),
            // `--grant field.read,field.write`: the only capabilities a
            // Kernel may be given; repeats accumulate.
            "--grant" => {
                let grants = self.grants.get_or_insert_with(Default::default);
                for name in value(arg)?.split(',').filter(|name| !name.is_empty()) {
                    let capability: entelechy_kernel::Capability =
                        name.trim().parse().map_err(|_| {
                            format!(
                                "--grant takes capabilities ({}), not `{name}`",
                                entelechy_kernel::Capability::ALL
                                    .map(|c| c.name())
                                    .join(", ")
                            )
                        })?;
                    grants.insert(capability);
                }
            }
            flag if Limits::takes(flag) => self.limits.read(flag, &value(flag)?)?,
            "--param" => {
                let binding = value(arg)?;
                let (name, text) = binding
                    .split_once('=')
                    .ok_or_else(|| "--param needs <name>=<literal>".to_string())?;
                let expr = entelechy_language::parse_literal(text).map_err(|e| e.to_string())?;
                let literal = entelechy_compiler::literal(&expr).map_err(|e| e.to_string())?;
                self.params.push((name.to_owned(), literal));
            }
            "--input" => {
                let (name, path) =
                    entelechy_documents::overrides::parse_binding(arg, &value(arg)?)?;
                self.overrides.inputs.insert(name, path);
            }
            "--output" => {
                let (name, path) =
                    entelechy_documents::overrides::parse_binding(arg, &value(arg)?)?;
                self.overrides.outputs.insert(name, path);
            }
            flag if flag.starts_with("--") => return Ok(false),
            scene => {
                if self.scene.replace(PathBuf::from(scene)).is_some() {
                    return Err("exactly one scene file is expected".into());
                }
            }
        }
        Ok(true)
    }

    /// The scene, which every command needs.
    pub fn scene(&self) -> Result<&Path, String> {
        self.scene
            .as_deref()
            .ok_or_else(|| "a scene file is required".to_string())
    }

    /// Opens the described session on the named backend, else `default`.
    pub fn open(&self, default: &str) -> Result<Session, String> {
        let backend = self.backend.as_deref().unwrap_or(default);
        self.open_over(Session::runtime_for(backend, self.limits)?)
    }

    /// Opens the described session over `runtime`, unsynced.
    pub fn open_over(&self, runtime: Runtime) -> Result<Session, String> {
        self.open_over_in(runtime, self.store())
    }

    /// [`SessionOptions::open_over`], its documents in `store`: the
    /// options' own, or one over it ([`crate::replay::store_for`]).
    pub fn open_over_in(
        &self,
        runtime: Runtime,
        store: std::sync::Arc<dyn crate::Store>,
    ) -> Result<Session, String> {
        let mut runtime = runtime;
        if let Some(grants) = &self.grants {
            runtime.set_grants(*grants);
        }
        let mut session = Session::open_in(store, self.scene()?, self.library.as_deref(), runtime);
        session.place(self.overrides.clone())?;
        for (name, value) in &self.params {
            session.set_param(name, value.clone())?;
        }
        session.set_fusion(self.fusion);
        for allowance in &self.allow {
            session.allow(allowance)?;
        }
        Ok(session)
    }
}
