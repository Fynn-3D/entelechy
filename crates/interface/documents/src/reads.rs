//! What a session may read. Where reads are held (an agent composes the
//! scene), every read the session makes goes through [`Held`]: the path is
//! resolved as the store follows it, links and `..` included, and read
//! only where it lands inside a readable directory. Documents, placed
//! graphs, inputs and frames are all read there, so no reader checks
//! apart from the others.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use crate::store::{Kind, Parsed, Stamp, Store};

/// The directories a session may read under.
#[derive(Debug, Default)]
pub struct Reads {
    /// Whether reads are held (an agent composes the scene).
    restricted: bool,
    /// Resolved directories the person allowed reads from.
    allowed: Vec<PathBuf>,
    /// Resolved directories the scene's documents are in or use, those of
    /// the files its inputs read, and the package directories.
    /// Where reads are held, these are fixed at the opened scene's first
    /// load: an agent composing the scene cannot grant itself reads by
    /// what it writes.
    beside: Vec<PathBuf>,
    /// Whether `beside` is fixed.
    settled: bool,
    /// Whether a sync has read the scene, fixing whether reads are held.
    synced: bool,
}

impl Reads {
    /// Holds reads to the documents' directories, the package directories
    /// and those [`Reads::allow`] allowed. Callable only before the first
    /// sync, so the readable set is the first-loaded scene's directories.
    pub fn restrict(&mut self) -> Result<(), String> {
        if self.synced && !self.restricted {
            return Err("reads are held from before the scene is first read, or not at all".into());
        }
        self.restricted = true;
        Ok(())
    }

    /// Allows files in `dir` and under it to be read.
    pub fn allow(&mut self, store: &dyn Store, dir: &Path) -> Result<(), String> {
        let resolved = store
            .canonical(dir)
            .map_err(|e| format!("cannot allow reads from {}: {e}", dir.display()))?;
        if !store.is_dir(&resolved) {
            return Err(format!(
                "cannot allow reads from {}: not a directory",
                dir.display()
            ));
        }
        self.allowed.push(resolved);
        Ok(())
    }

    /// Takes back reads from `dir` that [`Reads::allow`] gave.
    pub fn revoke(&mut self, store: &dyn Store, dir: &Path) {
        if let Ok(resolved) = store.canonical(dir) {
            self.allowed.retain(|allowed| *allowed != resolved);
        }
    }

    /// Whether reads are currently restricted (`restrict_reads` was enabled).
    pub fn is_restricted(&self) -> bool {
        self.restricted
    }

    /// Resolved directories explicitly allowed via [`Reads::allow`].
    pub fn allowed_dirs(&self) -> &[PathBuf] {
        &self.allowed
    }

    /// Whether a sync is to hand [`Reads::settle`] the scene's
    /// directories: where reads are held, until they are fixed. Where they
    /// are not, no read is checked against them, so they are not worked
    /// out at all.
    pub fn wants_directories(&self) -> bool {
        self.restricted && !self.settled
    }

    /// Takes the directories the scene's documents are in or use and its
    /// inputs read from, once a sync has read it; where reads are held,
    /// only the first time, and where they are not, never, as nothing is
    /// checked against them.
    pub fn settle(&mut self, store: &dyn Store, read_from: &[PathBuf]) {
        if !self.wants_directories() {
            self.synced = true;
            return;
        }
        self.beside = outermost(
            read_from
                .iter()
                .chain(store.packages())
                .filter_map(|dir| store.canonical(dir).ok())
                .collect(),
        );
        self.settled = self.restricted;
        self.synced = true;
    }

    /// Whether `path` may be read: where it resolves to is inside a
    /// directory the first-loaded scene's documents are in or use or its
    /// inputs read from, a package directory, or an allowed directory.
    pub fn check(&self, store: &dyn Store, path: &Path) -> Result<(), String> {
        // The opened scene's first load reads freely; later reads are held.
        if !self.restricted || !self.settled {
            return Ok(());
        }
        let target = crate::writes::resolve(store, path)?;
        if self
            .beside
            .iter()
            .chain(&self.allowed)
            .any(|dir| target.starts_with(dir))
        {
            return Ok(());
        }
        // A package reached by path from elsewhere is one to name.
        let package = target.ancestors().find_map(|dir| {
            let name = dir.file_name()?.to_str()?;
            name.ends_with(".entpkg")
                .then(|| (name.to_owned(), dir.parent()))
        });
        let hint = match package {
            Some((name, Some(parent))) => format!(
                "; a package elsewhere is used by name, `use \"{name}\";`, with its directory in `ENTELECHY_PACKAGES` ({})",
                parent.display()
            ),
            _ => String::new(),
        };
        Err(format!(
            "{} is outside the directories the scene's documents are in or use or its inputs read from, every package directory, and every directory allowed with `--allow file.read`{hint}",
            target.display()
        ))
    }
}

/// The directories of `dirs` no other one holds, each once: every read
/// is checked against them, so a scene of many inputs in a few
/// directories checks a few.
fn outermost(mut dirs: Vec<PathBuf>) -> Vec<PathBuf> {
    dirs.sort();
    dirs.dedup();
    let mut kept: Vec<PathBuf> = Vec::with_capacity(dirs.len());
    // Sorted, a directory comes before every one under it.
    for dir in dirs {
        if !kept.iter().any(|held| dir.starts_with(held)) {
            kept.push(dir);
        }
    }
    kept
}

/// A store whose reads are held to [`Reads`].
pub struct Held {
    inner: Arc<dyn Store>,
    reads: Arc<Mutex<Reads>>,
    /// Paths already verified readable during an active sync (`sync_begins`..`sync_ends`).
    checked_ok: RwLock<Option<HashSet<OsString>>>,
    runs: std::sync::atomic::AtomicUsize,
}

impl Held {
    /// `inner`, read where `reads` allows.
    pub fn new(inner: Arc<dyn Store>, reads: Arc<Mutex<Reads>>) -> Self {
        Self {
            inner,
            reads,
            checked_ok: RwLock::default(),
            runs: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn check(&self, path: &Path) -> io::Result<()> {
        let caching = self.runs.load(std::sync::atomic::Ordering::Acquire) > 0;
        if caching
            && self
                .checked_ok
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .is_some_and(|set| set.contains(path.as_os_str()))
        {
            return Ok(());
        }
        let settled = {
            let guard = lock(&self.reads);
            guard
                .check(self.inner.as_ref(), path)
                .map_err(|why| io::Error::new(io::ErrorKind::PermissionDenied, why))?;
            guard.settled
        };
        if caching
            && settled
            && let Some(set) = self
                .checked_ok
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .as_mut()
        {
            set.insert(path.as_os_str().to_os_string());
        }
        Ok(())
    }
}

/// The reads, whatever a panicking holder left.
pub fn lock(reads: &Mutex<Reads>) -> MutexGuard<'_, Reads> {
    reads.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Store for Held {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.check(path)?;
        self.inner.read(path)
    }
    fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        self.check(path)?;
        self.inner.read_start(path, bytes)
    }
    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        self.check(path)?;
        self.inner.read_words(path, from)
    }
    fn read_later(&self, path: &Path) -> Box<dyn crate::store::Later> {
        match self.check(path) {
            Ok(()) => self.inner.read_later(path),
            Err(why) => crate::store::read_now(Err(why)),
        }
    }
    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.inner.write(path, bytes)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove_empty(&self, dir: &Path) -> io::Result<()> {
        self.inner.remove_empty(dir)
    }
    fn kind(&self, path: &Path) -> Option<Kind> {
        self.inner.kind(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        self.check(dir)?;
        self.inner.list(dir)
    }
    /// No stamp where the file may not be read, so no document parsed
    /// before reads were held is taken from the parsed documents.
    fn stamp(&self, path: &Path) -> Option<Stamp> {
        self.check(path).ok()?;
        self.inner.stamp(path)
    }
    fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
        self.inner.canonical(path)
    }
    fn whole(&self, path: &Path) -> PathBuf {
        self.inner.whole(path)
    }
    fn packages(&self) -> &[PathBuf] {
        self.inner.packages()
    }
    fn parsed(&self) -> Option<&Parsed> {
        self.inner.parsed()
    }
    fn package_trust(&self, dir: &Path) -> Option<entelechy_capsule::PackageTrust> {
        self.inner.package_trust(dir)
    }
    fn stamps_directories(&self) -> bool {
        self.inner.stamps_directories()
    }
    fn overlay_paths(&self) -> Option<Vec<PathBuf>> {
        self.inner.overlay_paths()
    }
    fn sync_begins(&self) {
        if self.runs.fetch_add(1, std::sync::atomic::Ordering::AcqRel) == 0 {
            *self
                .checked_ok
                .write()
                .unwrap_or_else(PoisonError::into_inner) = Some(HashSet::new());
        }
        self.inner.sync_begins();
    }
    fn sync_ends(&self) {
        self.inner.sync_ends();
        #[allow(deprecated)]
        let ended = self.runs.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |runs| runs.checked_sub(1),
        );
        if ended == Ok(1) {
            *self
                .checked_ok
                .write()
                .unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
}
