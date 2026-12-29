//! Where a session's documents are. Every session read and write goes
//! through a [`Store`]: the [`Disk`], or [`Memory`], files the caller
//! handed in (a page). The caller chooses; the session behaves the same.

#[cfg(feature = "documents")]
use std::collections::BTreeSet;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

/// What is at a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A file.
    File,
    /// A directory.
    Dir,
}

/// A file's version as read; it changes whenever the file does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp(Seen);

impl Stamp {
    /// Whether this file is held in memory (`Memory` or `Kept` overlay)
    /// rather than backed directly by disk.
    pub fn is_in_memory(&self) -> bool {
        matches!(self.0, Seen::Memory(_))
    }

    /// Monotonic in-memory write generation when this entry lives in (or is
    /// overlaid by) a writable in-memory store (`Memory` / `Kept`).
    pub fn memory_write_gen(&self) -> Option<u64> {
        match self.0 {
            Seen::Memory(g) | Seen::Overlaid(_, _, g) => Some(g),
            Seen::Disk(_, _) => None,
        }
    }

    /// The file's length in bytes, where the stamp holds it (a file on
    /// disk's does).
    #[cfg(feature = "documents")]
    pub(crate) fn length(&self) -> Option<u64> {
        match self.0 {
            Seen::Disk(_, length) | Seen::Overlaid(_, length, _) => Some(length),
            Seen::Memory(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// A file on disk: its modification time and length.
    Disk(Option<std::time::SystemTime>, u64),
    /// A file handed in: the number of the write that made it.
    Memory(u64),
    /// A disk directory/entry overlaid by a [`Kept`] write generation.
    Overlaid(Option<std::time::SystemTime>, u64, u64),
}

fn mix_stamp_write(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

/// The bytes a file read as words is read in at a time
/// ([`Store::read_words`]).
const WORDS_PIECE: usize = 1 << 20;

/// Appends little-endian words of `bytes`, the last padded with zeros.
fn extend_words(words: &mut Vec<u32>, bytes: &[u8]) {
    let (chunks, rem) = bytes.as_chunks::<4>();
    words.extend(chunks.iter().map(|w| u32::from_le_bytes(*w)));
    if !rem.is_empty() {
        let mut word = [0u8; 4];
        word[..rem.len()].copy_from_slice(rem);
        words.push(u32::from_le_bytes(word));
    }
}

/// A file being read off the caller's thread ([`Store::read_later`]).
pub trait Later: Send {
    /// The file once it is in, or why it is not; `None` while it is
    /// still on its way. Answers once.
    fn poll(&mut self) -> Option<io::Result<Box<dyn Arrived>>>;
    /// Signals that the caller no longer needs this read so pending
    /// background I/O can be skipped before touching disk.
    fn cancel(&mut self) {}
}

/// A file read whole, held where it was read into, its bytes taken as
/// they are needed.
pub trait Arrived: Send {
    /// Its length in bytes.
    fn len(&self) -> usize;
    /// Whether it holds no bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Its first `bytes` bytes, or all of it when it is shorter.
    fn start(&self, bytes: usize) -> Vec<u8>;
    /// Its bytes from `from` on as little-endian words, the last padded
    /// with zeros, and how many bytes they are.
    fn words(&self, from: usize) -> (Vec<u32>, usize);
    /// Contiguous slice of all bytes when held in memory without copying.
    fn as_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// A file's bytes in hand, as an [`Arrived`].
struct Bytes(Vec<u8>);

impl Arrived for Bytes {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn start(&self, bytes: usize) -> Vec<u8> {
        self.0[..bytes.min(self.0.len())].to_vec()
    }

    fn words(&self, from: usize) -> (Vec<u32>, usize) {
        let body = self.0.get(from..).unwrap_or_default();
        let mut words = Vec::with_capacity(body.len().div_ceil(4));
        extend_words(&mut words, body);
        (words, body.len())
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

/// A file read already: a [`Later`] that answers at once.
struct Now(Option<io::Result<Box<dyn Arrived>>>);

impl Later for Now {
    fn poll(&mut self) -> Option<io::Result<Box<dyn Arrived>>> {
        self.0.take()
    }
}

/// A [`Later`] of a read finished now.
pub(crate) fn read_now(read: io::Result<Vec<u8>>) -> Box<dyn Later> {
    Box::new(Now(Some(
        read.map(|bytes| Box::new(Bytes(bytes)) as Box<dyn Arrived>),
    )))
}

/// Bounded background worker pool for [`Disk::read_later`] with per-request
/// cancellation so evicted large-world streaming reads skip disk I/O cleanly
/// without spawning unbounded OS threads.
#[cfg(not(target_arch = "wasm32"))]
mod io_pool {
    use std::collections::VecDeque;
    use std::io;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};

    /// Fixed worker threads servicing background disk reads.
    const WORKERS: usize = 4;

    struct Job {
        path: PathBuf,
        cancelled: Arc<AtomicBool>,
        reply: mpsc::Sender<io::Result<Vec<u8>>>,
    }

    struct Queue {
        jobs: Mutex<VecDeque<Job>>,
        wake: Condvar,
    }

    struct Reading {
        receiver: mpsc::Receiver<io::Result<Vec<u8>>>,
        cancelled: Arc<AtomicBool>,
    }

    impl Drop for Reading {
        fn drop(&mut self) {
            self.cancelled.store(true, Ordering::Relaxed);
        }
    }

    impl super::Later for Reading {
        fn poll(&mut self) -> Option<io::Result<Box<dyn super::Arrived>>> {
            match self.receiver.try_recv() {
                Ok(read) => super::read_now(read).poll(),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err(io::Error::other("the read stopped")))
                }
            }
        }

        fn cancel(&mut self) {
            self.cancelled.store(true, Ordering::Relaxed);
        }
    }

    fn pool() -> &'static Arc<Queue> {
        static POOL: OnceLock<Arc<Queue>> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue = Arc::new(Queue {
                jobs: Mutex::new(VecDeque::new()),
                wake: Condvar::new(),
            });
            for index in 0..WORKERS {
                let worker_queue = Arc::clone(&queue);
                let _ = std::thread::Builder::new()
                    .name(format!("entelechy-io-{index}"))
                    .spawn(move || {
                        loop {
                            let job = {
                                let mut guard = worker_queue
                                    .jobs
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                while guard.is_empty() {
                                    guard = worker_queue
                                        .wake
                                        .wait(guard)
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                }
                                guard.pop_front()
                            };
                            let Some(job) = job else { continue };
                            if job.cancelled.load(Ordering::Relaxed) {
                                continue;
                            }
                            let read = std::fs::read(&job.path);
                            if !job.cancelled.load(Ordering::Relaxed) {
                                let _ = job.reply.send(read);
                            }
                        }
                    });
            }
            queue
        })
    }

    pub(super) fn read_later(path: PathBuf) -> Box<dyn super::Later> {
        let (reply, receiver) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let queue = pool();
        {
            let mut guard = queue
                .jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push_back(Job {
                path,
                cancelled: Arc::clone(&cancelled),
                reply,
            });
        }
        queue.wake.notify_one();
        Box::new(Reading {
            receiver,
            cancelled,
        })
    }
}

/// Files by path, read and written whole.
pub trait Store: Send + Sync {
    /// The file's bytes.
    fn read(&self, path: &Path) -> io::Result<Vec<u8>>;
    /// The file's first `bytes` bytes, or all of it when shorter: what
    /// its header says, before the rest is read.
    fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        let mut all = self.read(path)?;
        all.truncate(bytes);
        Ok(all)
    }
    /// The file's bytes from `from` on as little-endian words, the last
    /// padded with zeros, and how many bytes they are: a body of words
    /// read as words, never held as bytes beside them where the store
    /// can read it a piece at a time.
    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        let all = self.read(path)?;
        let body = all.get(from..).unwrap_or_default();
        let mut words = Vec::with_capacity(body.len().div_ceil(4));
        extend_words(&mut words, body);
        Ok((words, body.len()))
    }
    /// Reads the file off the caller's thread where the store can, else
    /// now: what the caller asks after says when it is in.
    fn read_later(&self, path: &Path) -> Box<dyn Later> {
        read_now(self.read(path))
    }
    /// Replaces the file atomically, making the directories it needs.
    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()>;
    /// Removes the file.
    fn remove(&self, path: &Path) -> io::Result<()>;
    /// Renames the file `from` to `to`, making the directories `to` needs.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;
    /// Removes the directory when it holds nothing; leaves it otherwise.
    fn remove_empty(&self, dir: &Path) -> io::Result<()>;
    /// What is at `path`, if anything.
    fn kind(&self, path: &Path) -> Option<Kind>;
    /// What a directory holds, unordered.
    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>>;
    /// The file's stamp now, if it exists.
    fn stamp(&self, path: &Path) -> Option<Stamp>;
    /// The file's one name under any spelling; an error when absent.
    fn canonical(&self, path: &Path) -> io::Result<PathBuf>;
    /// `path` made whole: absolute where the store has a current
    /// directory, `.` and `..` folded, links unread.
    fn whole(&self, path: &Path) -> PathBuf;
    /// The directories a `use` by name looks for a package in, in order;
    /// none unless the store was given some.
    fn packages(&self) -> &[PathBuf] {
        &[]
    }
    /// Where the store keeps documents it has parsed, if it keeps them.
    #[cfg(feature = "documents")]
    fn parsed(&self) -> Option<&Parsed> {
        None
    }
    /// Verified trust metadata when `dir` is a mounted single-file `.entpkg`
    /// archive. Returns `None` for ordinary directories or non-package paths.
    #[cfg(feature = "documents")]
    fn package_trust(&self, _dir: &Path) -> Option<entelechy_capsule::PackageTrust> {
        None
    }
    /// Whether a directory's stamp changes whenever what it holds does
    /// (an entry added, removed or renamed).
    fn stamps_directories(&self) -> bool {
        false
    }
    /// Paths currently held in this store's topmost writable overlay (e.g.
    /// [`Kept`]), excluding removed entries and anything read solely from a
    /// read-only base. `None` when the store is not a differential overlay.
    fn overlay_paths(&self) -> Option<Vec<PathBuf>> {
        None
    }
    /// A sync begins, or another run that walks the same files from every
    /// document (a check): until it ends, the store may answer a path's
    /// kind, stamp and resolved path as it first found them. A file
    /// changed meanwhile is seen by the next run. Runs nest; the last to
    /// end ends them.
    fn sync_begins(&self) {}
    /// The run ends: every path is looked at afresh.
    fn sync_ends(&self) {}
}

/// Documents parsed once per stamp: a document read again unchanged is
/// not parsed again; and what is worked out of them once, by content,
/// for every session reading through the store.
#[cfg(feature = "documents")]
#[derive(Clone, Debug, Default)]
pub struct Parsed {
    documents: std::sync::Arc<RwLock<HashMap<OsString, ParsedAt>>>,
    /// Each function body's hash, while the body is held
    /// ([`crate::sources::declarations_key`]).
    pub(crate) bodies: std::sync::Arc<RwLock<crate::sources::BodyHashes>>,
    /// Kernels compiled, by what they were compiled from
    /// ([`crate::kernels::Compiled`]).
    pub(crate) compiled: std::sync::Arc<RwLock<crate::kernels::Compiled>>,
    /// What the compiler found wrong in a document's functions, by the
    /// document, its stamp and the declarations it inherits
    /// ([`crate::check`]): a check of many documents sharing one checks it
    /// once.
    pub(crate) functions_checked:
        std::sync::Arc<RwLock<HashMap<String, Vec<entelechy_compiler::CompileError>>>>,
    /// What checking a document a checked document uses found, by the
    /// document, its stamp, its reach's key
    /// ([`crate::sources::declarations_keyed`]) and how it is said
    /// ([`crate::check`]): each document used by many is checked once a
    /// sync, and again only when it or what it reaches changes.
    pub(crate) used_checked: std::sync::Arc<RwLock<HashMap<String, crate::check::UsedChecked>>>,
}

/// A document as parsed, its source text, and the stamp of the text it was parsed from.
#[cfg(feature = "documents")]
type ParsedAt = (
    Stamp,
    std::sync::Arc<String>,
    std::sync::Arc<entelechy_language::Document>,
);

/// Why [`Store::document_with_text`] could not return a parsed document.
#[cfg(feature = "documents")]
#[derive(Debug)]
pub enum DocumentError {
    /// Reading the file failed.
    Io(io::Error),
    /// Parsing the file's text failed.
    Parse(entelechy_language::ParseError),
}

impl dyn Store + '_ {
    /// The document at `path` together with its source text, parsed once per
    /// stamp when the store keeps [`Parsed`] documents.
    #[cfg(feature = "documents")]
    pub fn document_with_text(
        &self,
        path: &Path,
    ) -> Result<
        (
            std::sync::Arc<String>,
            std::sync::Arc<entelechy_language::Document>,
        ),
        DocumentError,
    > {
        let stamp = self.stamp(path);
        if let (Some(parsed), Some(stamp)) = (self.parsed(), stamp)
            && let Some((seen, text, document)) = parsed
                .documents
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(path.as_os_str())
            && *seen == stamp
        {
            return Ok((std::sync::Arc::clone(text), std::sync::Arc::clone(document)));
        }
        let text = std::sync::Arc::new(self.read_text(path).map_err(DocumentError::Io)?);
        let document = std::sync::Arc::new(
            entelechy_language::parse_document(&text).map_err(DocumentError::Parse)?,
        );
        if let (Some(parsed), Some(stamp)) = (self.parsed(), stamp) {
            parsed
                .documents
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    path.as_os_str().to_os_string(),
                    (
                        stamp,
                        std::sync::Arc::clone(&text),
                        std::sync::Arc::clone(&document),
                    ),
                );
        }
        Ok((text, document))
    }

    /// The document at `path`, parsed; an error names the path. A store
    /// that keeps parsed documents parses a file once per stamp.
    #[cfg(feature = "documents")]
    pub fn document(
        &self,
        path: &Path,
    ) -> Result<std::sync::Arc<entelechy_language::Document>, String> {
        self.document_with_text(path)
            .map(|(_, document)| document)
            .map_err(|error| match error {
                DocumentError::Io(e) => format!("{}: {e}", path.display()),
                DocumentError::Parse(e) => format!("{}:{e}", path.display()),
            })
    }

    /// The file's text.
    pub fn read_text(&self, path: &Path) -> io::Result<String> {
        String::from_utf8(self.read(path)?)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "not UTF-8 text"))
    }

    /// Whether anything is at `path`.
    pub fn exists(&self, path: &Path) -> bool {
        self.kind(path).is_some()
    }

    /// Whether a file is at `path`.
    pub fn is_file(&self, path: &Path) -> bool {
        self.kind(path) == Some(Kind::File)
    }

    /// Whether a directory is at `path`.
    pub fn is_dir(&self, path: &Path) -> bool {
        self.kind(path) == Some(Kind::Dir)
    }
}

/// `path` with its `.` and `..` folded away; a `..` past the start is
/// kept.
pub(crate) fn folded(path: &Path) -> PathBuf {
    let mut plain = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                let up = matches!(
                    plain.components().next_back(),
                    None | Some(Component::ParentDir)
                );
                if up || !plain.pop() {
                    plain.push("..");
                }
            }
            Component::CurDir => {}
            other => plain.push(other),
        }
    }
    plain
}

/// A verified single-file `.entpkg` archive mounted read-only as a virtual
/// directory tree inside [`Disk`].
#[cfg(feature = "documents")]
#[derive(Debug)]
struct MountedArchive {
    trust: entelechy_capsule::PackageTrust,
    files: BTreeMap<String, Vec<u8>>,
    dirs: BTreeSet<String>,
}

#[cfg(feature = "documents")]
type MountedResult = Result<(Stamp, Arc<MountedArchive>), (Stamp, String)>;

#[cfg(feature = "documents")]
#[derive(Clone, Debug)]
enum MountedEntry {
    Valid {
        stamp: Stamp,
        archive: Arc<MountedArchive>,
    },
    Invalid {
        stamp: Stamp,
        error: String,
    },
    NotArchive {
        stamp: Stamp,
    },
}

/// If `path` passes through a regular file whose name ends in `.entpkg`,
/// splits it into `(archive_file_path, normalized_inner_relative_path)`.
/// Performs zero syscalls when no path component ends in `.entpkg`.
#[cfg(feature = "documents")]
fn split_archive_path(path: &Path) -> Option<(PathBuf, String)> {
    let has_entpkg = path.components().any(|c| {
        matches!(c, Component::Normal(seg) if Path::new(seg).extension().is_some_and(|e| e == "entpkg"))
    });
    if !has_entpkg {
        return None;
    }
    let mut prefix = PathBuf::new();
    let mut archive: Option<PathBuf> = None;
    let mut inner_parts: Vec<String> = Vec::new();
    for component in path.components() {
        if archive.is_none() {
            prefix.push(component);
            if matches!(component, Component::Normal(seg) if Path::new(seg).extension().is_some_and(|e| e == "entpkg"))
                && std::fs::metadata(&prefix).is_ok_and(|m| m.is_file())
            {
                archive = Some(prefix.clone());
            }
        } else {
            match component {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    inner_parts.push(seg.to_string_lossy().into_owned());
                }
                Component::ParentDir => {
                    inner_parts.pop()?;
                }
                Component::RootDir | Component::Prefix(_) => return None,
            }
        }
    }
    archive.map(|a| (a, inner_parts.join("/")))
}

/// The process's file system, and the directories packages are found in
/// by name, as whoever opened the session gave them.
#[derive(Clone, Debug, Default)]
pub struct Disk {
    packages: Vec<PathBuf>,
    #[cfg(feature = "documents")]
    parsed: Parsed,
    /// Verified single-file `.entpkg` archives mounted transparently as
    /// read-only directories, keyed by `whole(archive_path)`.
    #[cfg(feature = "documents")]
    archives: Arc<RwLock<HashMap<PathBuf, MountedEntry>>>,
    /// What a sync found of each path, while one runs.
    found: std::sync::Arc<RwLock<Option<Found>>>,
    /// The runs open ([`Store::sync_begins`]).
    runs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// What a sync found of the file system, keyed by raw `OsString` bytes to
/// avoid `Path::Components` hashing and comparison overhead on every lookup.
#[derive(Debug, Default)]
struct Found {
    lists: HashMap<OsString, Vec<PathBuf>>,
    meta: HashMap<OsString, Option<(Kind, Stamp)>>,
    resolved: HashMap<OsString, Option<PathBuf>>,
    cwd: Option<PathBuf>,
}

impl Disk {
    /// Forgets what the running sync found: the file system is changing.
    fn forget_found(&self) {
        if self.runs.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        if let Some(found) = self
            .found
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            *found = Found::default();
        }
    }

    #[cfg(feature = "documents")]
    fn mount_archive(&self, archive_path: &Path) -> Option<MountedResult> {
        let meta = std::fs::metadata(archive_path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let stamp = Stamp(Seen::Disk(meta.modified().ok(), meta.len()));
        let key = self.whole(archive_path);
        if let Some(entry) = self
            .archives
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
        {
            match entry {
                MountedEntry::Valid { stamp: s, archive } if s == stamp => {
                    return Some(Ok((stamp, archive)));
                }
                MountedEntry::Invalid { stamp: s, error } if s == stamp => {
                    return Some(Err((stamp, error)));
                }
                MountedEntry::NotArchive { stamp: s } if s == stamp => {
                    return None;
                }
                _ => {}
            }
        }
        let bytes = std::fs::read(archive_path).ok()?;
        if !entelechy_capsule::is_package_archive_bytes(&bytes) {
            self.archives
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key, MountedEntry::NotArchive { stamp });
            return None;
        }
        match entelechy_capsule::PackageArchive::verify(&bytes) {
            Ok(verified) => {
                let mut files = BTreeMap::new();
                let mut dirs = BTreeSet::new();
                dirs.insert(String::new());
                for (rel, data) in verified.files {
                    let mut cur = Path::new(&rel);
                    while let Some(parent) = cur.parent() {
                        let p = parent.to_string_lossy().replace('\\', "/");
                        dirs.insert(p);
                        if parent.as_os_str().is_empty() {
                            break;
                        }
                        cur = parent;
                    }
                    files.insert(rel, data);
                }
                let mounted = Arc::new(MountedArchive {
                    trust: verified.trust,
                    files,
                    dirs,
                });
                self.archives
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(
                        key,
                        MountedEntry::Valid {
                            stamp,
                            archive: Arc::clone(&mounted),
                        },
                    );
                Some(Ok((stamp, mounted)))
            }
            Err(error) => {
                self.archives
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(
                        key,
                        MountedEntry::Invalid {
                            stamp,
                            error: error.clone(),
                        },
                    );
                Some(Err((stamp, error)))
            }
        }
    }

    #[cfg(feature = "documents")]
    fn read_mounted(&self, path: &Path) -> Option<io::Result<Vec<u8>>> {
        let (archive_path, inner) = split_archive_path(path)?;
        if inner.is_empty() {
            return None;
        }
        match self.mount_archive(&archive_path)? {
            Ok((_, mounted)) => Some(
                mounted
                    .files
                    .get(&inner)
                    .cloned()
                    .ok_or_else(|| io::ErrorKind::NotFound.into()),
            ),
            Err((_, why)) => Some(Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "invalid .entpkg archive `{}`: {why}",
                    archive_path.display()
                ),
            ))),
        }
    }

    /// Reads both [`Kind`] and [`Stamp`] from one `metadata` syscall, cached
    /// per path for the active sync without holding any lock across syscalls.
    fn meta(&self, path: &Path) -> Option<(Kind, Stamp)> {
        let probe = || {
            #[cfg(feature = "documents")]
            if let Some((archive_path, inner)) = split_archive_path(path)
                && let Some(mounted) = self.mount_archive(&archive_path)
            {
                return match mounted {
                    Ok((stamp, archive)) => {
                        if inner.is_empty() || archive.dirs.contains(&inner) {
                            Some((Kind::Dir, stamp))
                        } else if archive.files.contains_key(&inner) {
                            Some((Kind::File, stamp))
                        } else {
                            None
                        }
                    }
                    Err((stamp, _)) => {
                        // Surface archive verification failures when the session reads `package.esn`
                        // rather than hiding them behind a generic "package not found" error.
                        if inner.is_empty() {
                            Some((Kind::Dir, stamp))
                        } else if inner == "package.esn" {
                            Some((Kind::File, stamp))
                        } else {
                            None
                        }
                    }
                };
            }
            let metadata = std::fs::metadata(path).ok()?;
            let kind = if metadata.is_dir() {
                Kind::Dir
            } else {
                Kind::File
            };
            let stamp = Stamp(Seen::Disk(metadata.modified().ok(), metadata.len()));
            Some((kind, stamp))
        };
        if self.runs.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return probe();
        }
        let key = path.as_os_str();
        if let Some(cached) = self
            .found
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|found| found.meta.get(key).copied())
        {
            return cached;
        }
        let value = probe();
        if let Some(found) = self
            .found
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            found.meta.entry(key.to_os_string()).or_insert(value);
        }
        value
    }
}

impl Disk {
    /// The file system, finding packages by name in `packages`.
    pub fn with_packages(packages: Vec<PathBuf>) -> Self {
        Self {
            packages,
            #[cfg(feature = "documents")]
            parsed: Parsed::default(),
            #[cfg(feature = "documents")]
            archives: Default::default(),
            found: Default::default(),
            runs: Default::default(),
        }
    }
}

impl Store for Disk {
    fn packages(&self) -> &[PathBuf] {
        &self.packages
    }

    /// A directory's modification time changes with its entries.
    fn stamps_directories(&self) -> bool {
        true
    }

    #[cfg(feature = "documents")]
    fn parsed(&self) -> Option<&Parsed> {
        Some(&self.parsed)
    }

    #[cfg(feature = "documents")]
    fn package_trust(&self, dir: &Path) -> Option<entelechy_capsule::PackageTrust> {
        let (archive_path, inner) = split_archive_path(dir)?;
        if !inner.is_empty() {
            return None;
        }
        match self.mount_archive(&archive_path)? {
            Ok((_, mounted)) => Some(mounted.trust.clone()),
            Err(_) => None,
        }
    }

    fn sync_begins(&self) {
        if self.runs.fetch_add(1, std::sync::atomic::Ordering::AcqRel) == 0 {
            *self
                .found
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Found::default());
        }
    }

    fn sync_ends(&self) {
        // Keep `fetch_update` for the workspace's 1.93 MSRV (`try_update`
        // stabilized in Rust 1.99).
        #[allow(deprecated)]
        let ended = self.runs.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |runs| runs.checked_sub(1),
        );
        if ended == Ok(1) {
            *self
                .found
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        #[cfg(feature = "documents")]
        if let Some(result) = self.read_mounted(path) {
            return result;
        }
        std::fs::read(path)
    }

    fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        #[cfg(feature = "documents")]
        if let Some(result) = self.read_mounted(path) {
            return result.map(|mut all| {
                all.truncate(bytes);
                all
            });
        }
        use std::io::Read;
        let mut start = Vec::with_capacity(bytes);
        std::fs::File::open(path)?
            .take(bytes as u64)
            .read_to_end(&mut start)?;
        Ok(start)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_later(&self, path: &Path) -> Box<dyn Later> {
        #[cfg(feature = "documents")]
        if let Some(result) = self.read_mounted(path) {
            return read_now(result);
        }
        io_pool::read_later(path.to_path_buf())
    }

    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        #[cfg(feature = "documents")]
        if let Some(result) = self.read_mounted(path) {
            let all = result?;
            let body = all.get(from..).unwrap_or_default();
            let mut words = Vec::with_capacity(body.len().div_ceil(4));
            extend_words(&mut words, body);
            return Ok((words, body.len()));
        }
        use std::io::{Read, Seek};
        let mut file = std::fs::File::open(path)?;
        let length = file.metadata()?.len() as usize;
        let body = length.saturating_sub(from);
        file.seek(io::SeekFrom::Start(from as u64))?;
        let mut words = Vec::with_capacity(body.div_ceil(4));
        let mut piece = vec![0u8; body.min(WORDS_PIECE)];
        let mut read = 0;
        while read < body {
            let want = (body - read).min(WORDS_PIECE);
            file.read_exact(&mut piece[..want])?;
            extend_words(&mut words, &piece[..want]);
            read += want;
        }
        Ok((words, body))
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        #[cfg(feature = "documents")]
        if let Some((_, inner)) = split_archive_path(path)
            && !inner.is_empty()
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot write inside a mounted .entpkg archive",
            ));
        }
        static WRITE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let pid = std::process::id();
        // Each write uses a private working name created with `create_new`,
        // so concurrent threads/processes never unlink each other's in-flight
        // file and no pre-existing symlink can be written through.
        let beside = loop {
            let seq = WRITE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let candidate = parent.join(format!(".{name}.{pid}.{seq}.writing"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(mut file) => {
                    std::io::Write::write_all(&mut file, bytes).inspect_err(|_| {
                        let _ = std::fs::remove_file(&candidate);
                    })?;
                    break candidate;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        self.forget_found();
        std::fs::rename(&beside, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&beside);
        })
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.forget_found();
        std::fs::remove_file(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        if let Some(dir) = to.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        self.forget_found();
        std::fs::rename(from, to)
    }

    fn remove_empty(&self, dir: &Path) -> io::Result<()> {
        if std::fs::read_dir(dir)?.next().is_some() {
            return Ok(());
        }
        self.forget_found();
        std::fs::remove_dir(dir)
    }

    fn kind(&self, path: &Path) -> Option<Kind> {
        self.meta(path).map(|(kind, _)| kind)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        #[cfg(feature = "documents")]
        if let Some((archive_path, inner)) = split_archive_path(dir)
            && let Some(mounted) = self.mount_archive(&archive_path)
        {
            return match mounted {
                Ok((_, archive)) => {
                    if !archive.dirs.contains(&inner) {
                        return Err(io::ErrorKind::NotFound.into());
                    }
                    let prefix = if inner.is_empty() {
                        String::new()
                    } else {
                        format!("{inner}/")
                    };
                    let mut children = BTreeSet::new();
                    for rel in archive.files.keys() {
                        if let Some(rest) = rel.strip_prefix(&prefix)
                            && let Some(first) = rest.split('/').next()
                            && !first.is_empty()
                        {
                            children.insert(first.to_owned());
                        }
                    }
                    Ok(children.into_iter().map(|c| dir.join(c)).collect())
                }
                Err((_, why)) => Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "invalid .entpkg archive `{}`: {why}",
                        archive_path.display()
                    ),
                )),
            };
        }
        // What a directory holds, as its kind and stamp, is looked at once
        // a sync; a failed read is not kept.
        if self.runs.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return std::fs::read_dir(dir).map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .collect()
            });
        }
        let key = dir.as_os_str();
        if let Some(listed) = self
            .found
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|found| found.lists.get(key).cloned())
        {
            return Ok(listed);
        }
        let listed: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .collect();
        if let Some(found) = self
            .found
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            found.lists.insert(key.to_os_string(), listed.clone());
        }
        Ok(listed)
    }

    fn stamp(&self, path: &Path) -> Option<Stamp> {
        self.meta(path).map(|(_, stamp)| stamp)
    }

    /// The platform's resolved path; under WASI, whose sandbox keeps links
    /// inside its directories, the path made whole.
    fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
        if self.runs.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return self.resolved(path);
        }
        let key = path.as_os_str();
        if let Some(cached) = self
            .found
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|found| found.resolved.get(key).cloned())
        {
            return cached.ok_or_else(|| io::ErrorKind::NotFound.into());
        }
        match self.resolved(path) {
            Ok(resolved) => {
                if let Some(found) = self
                    .found
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
                {
                    if resolved.as_os_str() != key {
                        found
                            .resolved
                            .entry(resolved.as_os_str().to_os_string())
                            .or_insert_with(|| Some(resolved.clone()));
                    }
                    found
                        .resolved
                        .insert(key.to_os_string(), Some(resolved.clone()));
                }
                Ok(resolved)
            }
            Err(err) => {
                if err.kind() == io::ErrorKind::NotFound
                    && let Some(found) = self
                        .found
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_mut()
                {
                    found.resolved.insert(key.to_os_string(), None);
                }
                Err(err)
            }
        }
    }

    fn whole(&self, path: &Path) -> PathBuf {
        if path.is_relative() {
            if self.runs.load(std::sync::atomic::Ordering::Acquire) > 0 {
                let cached = self
                    .found
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_ref()
                    .and_then(|f| f.cwd.clone());
                if let Some(dir) = cached {
                    return folded(&dir.join(path));
                }
                if let Ok(dir) = std::env::current_dir() {
                    if let Some(found) = self
                        .found
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_mut()
                    {
                        found.cwd = Some(dir.clone());
                    }
                    return folded(&dir.join(path));
                }
            } else if let Ok(dir) = std::env::current_dir() {
                return folded(&dir.join(path));
            }
        }
        folded(path)
    }
}

impl Disk {
    fn resolved(&self, path: &Path) -> io::Result<PathBuf> {
        #[cfg(feature = "documents")]
        if let Some((archive_path, inner)) = split_archive_path(path)
            && let Some(mounted) = self.mount_archive(&archive_path)
        {
            let canon_archive = match archive_path.canonicalize() {
                Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                    self.whole(&archive_path)
                }
                Ok(resolved) => strip_verbatim(resolved),
                Err(error) => return Err(error),
            };
            if inner.is_empty() {
                return Ok(canon_archive);
            }
            return match mounted {
                Ok((_, archive)) => {
                    if archive.files.contains_key(&inner) || archive.dirs.contains(&inner) {
                        Ok(canon_archive.join(&inner))
                    } else {
                        Err(io::ErrorKind::NotFound.into())
                    }
                }
                Err(_) if inner == "package.esn" => Ok(canon_archive.join(&inner)),
                Err(_) => Err(io::ErrorKind::NotFound.into()),
            };
        }
        match path.canonicalize() {
            Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                if !path.exists() {
                    return Err(io::ErrorKind::NotFound.into());
                }
                Ok(self.whole(path))
            }
            Ok(resolved) => Ok(strip_verbatim(resolved)),
            Err(error) => Err(error),
        }
    }
}

/// Drops the Windows verbatim drive prefix (`\\?\C:\...` -> `C:\...`) returned
/// by `std::fs::canonicalize`, leaving UNC paths and other OS paths untouched.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(text) = path.to_str()
        && let Some(rest) = text.strip_prefix(r"\\?\")
        && rest.as_bytes().get(1) == Some(&b':')
    {
        return PathBuf::from(rest);
    }
    path
}

/// Files handed in by the caller, kept in memory. A path is its name with
/// `.` and `..` folded; a directory is any path a file is under; every
/// file has one name. A package named alone is found in `packages/`.
#[derive(Debug, Default)]
pub struct Memory {
    held: Mutex<Held>,
    #[cfg(feature = "documents")]
    parsed: Parsed,
    /// Where the files kept elsewhere are read from.
    fetch: Option<Fetch>,
    /// Where they are read from off the caller's thread, if anywhere.
    fetch_later: Option<FetchLater>,
}

/// Reads a file kept elsewhere into `out` from byte `from` on, answering
/// the bytes read (fewer where the file ends first), or an error. A read
/// from the start reads the file anew; one further on may be answered
/// from what the last read of that file found, as such a file does not
/// change.
pub type FetchFn = dyn Fn(&Path, usize, &mut [u8]) -> io::Result<usize> + Send + Sync;

/// Starts reading a file kept elsewhere off the caller's thread
/// ([`Store::read_later`]).
pub type FetchLaterFn = dyn Fn(&Path) -> Box<dyn Later> + Send + Sync;

/// A [`FetchFn`], shown by name alone.
struct Fetch(Arc<FetchFn>);

/// A [`FetchLaterFn`], shown by name alone.
struct FetchLater(Arc<FetchLaterFn>);

impl std::fmt::Debug for FetchLater {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FetchLater")
    }
}

impl std::fmt::Debug for Fetch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Fetch")
    }
}

/// What a file holds: its bytes, or the count of them, kept elsewhere
/// and read through the store's [`FetchFn`] each time.
#[derive(Debug)]
enum Content {
    Bytes(Vec<u8>),
    Elsewhere(usize),
}

/// The files, each with the number of the write that made it (its stamp).
#[derive(Debug, Default)]
struct Held {
    /// By [`key`]: a string compares far faster than a path, and the
    /// files under a directory lie together in its order.
    files: BTreeMap<String, (Content, u64)>,
    /// Each directory some file is under, with how many files are: what
    /// `kind` answers without walking the files.
    dirs: std::collections::HashMap<String, usize>,
    writes: u64,
}

/// A path as the store keys it: folded, its parts joined by `/`.
fn key(path: &Path) -> String {
    folded(path).to_string_lossy().replace('\\', "/")
}

/// The directories `key` lies under, innermost first.
fn dirs_of(key: &str) -> impl Iterator<Item = &str> {
    key.match_indices('/')
        .rev()
        .map(|(at, _)| &key[..at])
        .filter(|dir| !dir.is_empty())
}

impl Held {
    /// Puts `content` at `key` as a new write.
    fn put(&mut self, key: String, content: Content) {
        self.writes += 1;
        let version = self.writes;
        for dir in dirs_of(&key) {
            if !self.files.contains_key(&key) {
                *self.dirs.entry(dir.to_owned()).or_default() += 1;
            }
        }
        self.files.insert(key, (content, version));
    }

    /// Takes the file at `key` out.
    fn take(&mut self, key: &str) -> Option<Content> {
        let (content, _) = self.files.remove(key)?;
        for dir in dirs_of(key) {
            if let Some(count) = self.dirs.get_mut(dir) {
                *count -= 1;
                if *count == 0 {
                    self.dirs.remove(dir);
                }
            }
        }
        Some(content)
    }
}

impl Memory {
    /// A store whose files may be kept elsewhere, read through `fetch`.
    pub fn with_fetch(fetch: Arc<FetchFn>) -> Self {
        Self {
            fetch: Some(Fetch(fetch)),
            ..Self::default()
        }
    }

    /// This store reading its files kept elsewhere off the caller's thread
    /// through `later` ([`Store::read_later`]).
    pub fn fetching_later(mut self, later: Arc<FetchLaterFn>) -> Self {
        self.fetch_later = Some(FetchLater(later));
        self
    }

    /// Puts a file at `path`; the next sync reads it as a changed file.
    pub fn put(&self, path: &Path, bytes: Vec<u8>) {
        self.insert(path, Content::Bytes(bytes));
    }

    /// Puts a file of `bytes` bytes at `path` whose bytes stay where they
    /// are kept, read through the store's fetch whenever the file is; the
    /// next sync reads it as a changed file.
    pub fn put_elsewhere(&self, path: &Path, bytes: usize) {
        self.insert(path, Content::Elsewhere(bytes));
    }

    fn insert(&self, path: &Path, content: Content) {
        self.held().put(key(path), content);
    }

    /// The first `bytes` bytes of the file (or all of it), wherever kept.
    fn read_up_to(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        let key = key(path);
        let elsewhere = match self.held().files.get(&key) {
            Some((Content::Bytes(held), _)) => return Ok(held[..held.len().min(bytes)].to_vec()),
            Some((Content::Elsewhere(count), _)) => (*count).min(bytes),
            None => return Err(io::ErrorKind::NotFound.into()),
        };
        match &self.fetch {
            Some(Fetch(fetch)) => {
                let mut out = vec![0u8; elsewhere];
                let got = fetch(Path::new(&key), 0, &mut out)?;
                out.truncate(got);
                Ok(out)
            }
            None => Err(io::Error::other(
                "the file is kept elsewhere and the store reads nothing there",
            )),
        }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Where `path` lands in `base`: its nearest directory that exists by its
/// one name, and the rest of the path after it, so every spelling of a
/// file not yet written names it alike.
fn landed(base: &dyn Store, path: &Path) -> PathBuf {
    let mut existing = base.whole(path);
    let mut rest = Vec::new();
    while base.kind(&existing).is_none() {
        let (Some(up), Some(name)) = (existing.parent(), existing.file_name()) else {
            break;
        };
        rest.push(name.to_owned());
        existing = up.to_path_buf();
    }
    let mut at = base.canonical(&existing).unwrap_or(existing);
    for name in rest.iter().rev() {
        at.push(name);
    }
    at
}

/// What a [`Kept`] store holds, indexed by where each path lands:
/// - `files`: written files as `Arc<[u8]>` (never cloned on metadata checks) or
///   `None` tombstones for removals,
/// - `dirs`: live virtual descendant count per ancestor directory (`O(1)` lookup),
/// - `dir_stamps`: latest write generation touching direct entries of a directory
///   so [`Store::stamps_directories`] stays exact without re-listing unchanged dirs,
/// - `removals`: count of `None` tombstones so `list` skips filtering when zero.
type KeptEntry = Option<(Arc<[u8]>, u64)>;

#[derive(Default)]
struct KeptState {
    files: BTreeMap<PathBuf, KeptEntry>,
    dirs: HashMap<PathBuf, usize>,
    dir_stamps: HashMap<PathBuf, u64>,
    removals: usize,
}

/// Process-wide monotonic write counter for [`Kept`] stores so nested
/// `Kept(Kept(Disk))` overlays never collide stamps across layers.
static NEXT_KEPT_WRITE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 63);

/// A store whose writes are kept beside `base` and never reach it: each
/// file written, removed or renamed through it is held here, everything
/// else read as `base` has it. What a replay that allows writes runs
/// over, so a run changes nothing on disk and every run starts from the
/// same files.
pub struct Kept {
    base: Arc<dyn Store>,
    /// By where each path lands ([`landed`]).
    held: RwLock<KeptState>,
    /// Per-sync cache of `path -> landed(base, path)` avoiding repeated
    /// ancestor walks across nested `Kept` layers during `Session::sync`.
    landed_cache: RwLock<Option<HashMap<OsString, PathBuf>>>,
    /// Open sync runs ([`Store::sync_begins`]).
    runs: std::sync::atomic::AtomicUsize,
}

impl Kept {
    /// `base`, its writes to be kept.
    pub fn new(base: Arc<dyn Store>) -> Self {
        Self {
            base,
            held: RwLock::default(),
            landed_cache: RwLock::default(),
            runs: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Landed paths currently written into this [`Kept`] overlay (excluding
    /// removals and files read untouched from `base`).
    pub fn written_paths(&self) -> Vec<PathBuf> {
        self.held_read()
            .files
            .iter()
            .filter_map(|(path, held)| held.as_ref().map(|_| path.clone()))
            .collect()
    }

    /// Whether any file staged in this [`Kept`] overlay currently differs from
    /// `base` (returns `false` immediately when empty, and also returns `false`
    /// if staged bytes match `base` again, e.g. after undoing back to disk).
    pub fn is_dirty(&self) -> bool {
        let held = self.held_read();
        if held.files.is_empty() {
            return false;
        }
        for (path, entry) in &held.files {
            match entry {
                Some((bytes, _)) => {
                    if self.base.read(path).ok().as_deref() != Some(bytes.as_ref()) {
                        return true;
                    }
                }
                None => {
                    if self.base.stamp(path).is_some() {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Persists every file currently staged in this [`Kept`] overlay back to
    /// `base`, clears the overlay, and returns the persisted paths.
    pub fn flush_to_base(&self) -> std::io::Result<Vec<PathBuf>> {
        let pending: Vec<(PathBuf, Option<Arc<[u8]>>)> = {
            let held = self.held_read();
            held.files
                .iter()
                .map(|(path, entry)| (path.clone(), entry.as_ref().map(|(b, _)| Arc::clone(b))))
                .collect()
        };
        let mut flushed = Vec::with_capacity(pending.len());
        for (path, entry) in pending {
            match entry {
                Some(bytes) => {
                    self.base.write(&path, bytes.as_ref())?;
                    flushed.push(path);
                }
                None => {
                    let _ = self.base.remove(&path);
                    flushed.push(path);
                }
            }
        }
        {
            let mut held = self.held_write();
            held.files.clear();
            held.dirs.clear();
            held.dir_stamps.clear();
            held.removals = 0;
        }
        self.forget_landed();
        Ok(flushed)
    }

    /// Discards every in-memory edit staged in this [`Kept`] overlay without
    /// touching `base`, returning how many staged file entries were dropped.
    pub fn discard(&self) -> usize {
        let dropped = {
            let mut held = self.held_write();
            let n = held.files.len();
            held.files.clear();
            held.dirs.clear();
            held.dir_stamps.clear();
            held.removals = 0;
            n
        };
        self.forget_landed();
        dropped
    }

    fn held_read(&self) -> std::sync::RwLockReadGuard<'_, KeptState> {
        self.held
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn held_write(&self) -> std::sync::RwLockWriteGuard<'_, KeptState> {
        self.held
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn forget_landed(&self) {
        if self.runs.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        if let Some(cache) = self
            .landed_cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            cache.clear();
        }
    }

    fn landed(&self, path: &Path) -> PathBuf {
        // Fast zero-syscall hit: if the folded path is already a known landed
        // file or virtual directory in this overlay, return it directly without
        // recursing into `base`.
        let whole = self.base.whole(path);
        {
            let held = self.held_read();
            if held.files.contains_key(&whole) || held.dirs.contains_key(&whole) {
                return whole;
            }
        }
        let caching = self.runs.load(std::sync::atomic::Ordering::Acquire) > 0;
        if caching
            && let Some(cached) = self
                .landed_cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .and_then(|map| map.get(path.as_os_str()).cloned())
        {
            return cached;
        }
        let at = landed(self.base.as_ref(), path);
        if caching
            && let Some(cache) = self
                .landed_cache
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_mut()
        {
            cache
                .entry(path.as_os_str().to_os_string())
                .or_insert_with(|| at.clone());
        }
        at
    }

    /// Cheap metadata-only lookup for `at`: `Some(Some(write))` written here,
    /// `Some(None)` removed here, `None` untouched here. Never clones bytes.
    fn found_stamp_at(&self, at: &Path) -> Option<Option<u64>> {
        self.held_read()
            .files
            .get(at)
            .map(|entry| entry.as_ref().map(|(_, write)| *write))
    }

    /// Shared-buffer lookup for `path`: bumps an `Arc` refcount, never copies
    /// payload bytes until a caller requires an owned `Vec<u8>`.
    fn found_bytes(&self, path: &Path) -> Option<Option<Arc<[u8]>>> {
        let at = self.landed(path);
        self.held_read()
            .files
            .get(&at)
            .map(|entry| entry.as_ref().map(|(bytes, _)| Arc::clone(bytes)))
    }

    fn put(&self, path: &Path, bytes: Option<Vec<u8>>) {
        let write = NEXT_KEPT_WRITE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let at = self.landed(path);
        {
            let mut held = self.held_write();
            let is_live = bytes.is_some();
            let prev = held
                .files
                .insert(at.clone(), bytes.map(|b| (Arc::<[u8]>::from(b), write)));
            let was_live = prev.as_ref().is_some_and(Option::is_some);
            let was_removed = matches!(prev, Some(None));
            if was_removed && is_live {
                held.removals = held.removals.saturating_sub(1);
            } else if !was_removed && !is_live {
                held.removals += 1;
            }
            if !was_live && is_live {
                let mut cur = at.parent();
                while let Some(dir) = cur {
                    if dir.as_os_str().is_empty() {
                        break;
                    }
                    let count = held.dirs.entry(dir.to_path_buf()).or_insert(0);
                    let created = *count == 0;
                    *count += 1;
                    if created {
                        held.dir_stamps.insert(dir.to_path_buf(), write);
                        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                            held.dir_stamps.insert(parent.to_path_buf(), write);
                        }
                    }
                    cur = dir.parent();
                }
            } else if was_live && !is_live {
                let mut cur = at.parent();
                while let Some(dir) = cur {
                    if dir.as_os_str().is_empty() {
                        break;
                    }
                    let removed = if let Some(count) = held.dirs.get_mut(dir) {
                        *count = count.saturating_sub(1);
                        *count == 0
                    } else {
                        false
                    };
                    if removed {
                        held.dirs.remove(dir);
                        held.dir_stamps.insert(dir.to_path_buf(), write);
                        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                            held.dir_stamps.insert(parent.to_path_buf(), write);
                        }
                    }
                    cur = dir.parent();
                }
            }
            if let Some(parent) = at.parent().filter(|p| !p.as_os_str().is_empty()) {
                held.dir_stamps.insert(parent.to_path_buf(), write);
            }
        }
        self.forget_landed();
    }
}

impl Store for Kept {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        match self.found_bytes(path) {
            Some(Some(bytes)) => Ok(bytes.to_vec()),
            Some(None) => Err(io::ErrorKind::NotFound.into()),
            None => self.base.read(path),
        }
    }

    fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        match self.found_bytes(path) {
            Some(Some(buf)) => Ok(buf[..bytes.min(buf.len())].to_vec()),
            Some(None) => Err(io::ErrorKind::NotFound.into()),
            None => self.base.read_start(path, bytes),
        }
    }

    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        match self.found_bytes(path) {
            Some(Some(bytes)) => {
                let body = bytes.get(from..).unwrap_or_default();
                let mut words = Vec::with_capacity(body.len().div_ceil(4));
                extend_words(&mut words, body);
                Ok((words, body.len()))
            }
            Some(None) => Err(io::ErrorKind::NotFound.into()),
            None => self.base.read_words(path, from),
        }
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.put(path, Some(bytes.to_vec()));
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        if self.kind(path) != Some(Kind::File) {
            return Err(io::ErrorKind::NotFound.into());
        }
        self.put(path, None);
        Ok(())
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let bytes = self.read(from)?;
        self.put(to, Some(bytes));
        self.put(from, None);
        Ok(())
    }

    fn remove_empty(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }

    fn kind(&self, path: &Path) -> Option<Kind> {
        let at = self.landed(path);
        {
            let held = self.held_read();
            match held.files.get(&at) {
                Some(Some(_)) => return Some(Kind::File),
                Some(None) => return None,
                None => {}
            }
            if held.dirs.contains_key(&at) {
                return Some(Kind::Dir);
            }
        }
        self.base.kind(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        let at = self.landed(dir);
        let mut found = self.base.list(dir).unwrap_or_default();
        let has_removals = self.held_read().removals > 0;
        if has_removals {
            found.retain(|entry| {
                let entry_at = self.landed(entry);
                !matches!(self.found_stamp_at(&entry_at), Some(None))
            });
        }
        let is_vdir = {
            let held = self.held_read();
            for (file, entry) in held.files.range(at.clone()..) {
                if !file.starts_with(&at) {
                    break;
                }
                if entry.is_none() {
                    continue;
                }
                if let Ok(rest) = file.strip_prefix(&at)
                    && let Some(first) = rest.components().next()
                {
                    let child = dir.join(first);
                    if !found.contains(&child) {
                        found.push(child);
                    }
                }
            }
            held.dirs.contains_key(&at)
        };
        if found.is_empty() && !is_vdir && self.base.kind(dir).is_none() {
            return Err(io::ErrorKind::NotFound.into());
        }
        Ok(found)
    }

    fn stamp(&self, path: &Path) -> Option<Stamp> {
        let at = self.landed(path);
        let (dir_write, is_vdir) = {
            let held = self.held_read();
            match held.files.get(&at) {
                Some(Some((_, write))) => return Some(Stamp(Seen::Memory(*write))),
                Some(None) => return None,
                None => {}
            }
            (
                held.dir_stamps.get(&at).copied(),
                held.dirs.contains_key(&at),
            )
        };
        let base_stamp = self.base.stamp(path);
        if let Some(write) = dir_write {
            return Some(match base_stamp {
                Some(Stamp(Seen::Disk(m, l))) => Stamp(Seen::Overlaid(m, l, write)),
                Some(Stamp(Seen::Memory(bw))) => Stamp(Seen::Memory(mix_stamp_write(bw, write))),
                Some(Stamp(Seen::Overlaid(m, l, bw))) => {
                    Stamp(Seen::Overlaid(m, l, mix_stamp_write(bw, write)))
                }
                None => Stamp(Seen::Memory(write)),
            });
        }
        if is_vdir {
            return base_stamp.or(Some(Stamp(Seen::Memory(0))));
        }
        base_stamp
    }

    fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
        let at = self.landed(path);
        {
            let held = self.held_read();
            match held.files.get(&at) {
                Some(Some(_)) => return Ok(at),
                Some(None) => return Err(io::ErrorKind::NotFound.into()),
                None => {}
            }
            if held.dirs.contains_key(&at) {
                return Ok(at);
            }
        }
        self.base.canonical(path)
    }

    fn whole(&self, path: &Path) -> PathBuf {
        self.base.whole(path)
    }

    fn packages(&self) -> &[PathBuf] {
        self.base.packages()
    }

    #[cfg(feature = "documents")]
    fn parsed(&self) -> Option<&Parsed> {
        self.base.parsed()
    }

    #[cfg(feature = "documents")]
    fn package_trust(&self, dir: &Path) -> Option<entelechy_capsule::PackageTrust> {
        self.base.package_trust(dir)
    }

    fn stamps_directories(&self) -> bool {
        self.base.stamps_directories()
    }

    fn overlay_paths(&self) -> Option<Vec<PathBuf>> {
        Some(self.written_paths())
    }

    fn sync_begins(&self) {
        if self.runs.fetch_add(1, std::sync::atomic::Ordering::AcqRel) == 0 {
            *self
                .landed_cache
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(HashMap::new());
        }
        self.base.sync_begins();
    }

    fn sync_ends(&self) {
        self.base.sync_ends();
        #[allow(deprecated)]
        let ended = self.runs.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |runs| runs.checked_sub(1),
        );
        if ended == Ok(1) {
            *self
                .landed_cache
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
}

/// A store seen through texts not yet written: each of `texts` read as
/// if it stood at its path (new files and the directories they would
/// make included), everything else as `base` has it. What a compose of
/// several documents is checked against before any reaches `base`;
/// nothing is written through it.
#[cfg(feature = "documents")]
pub struct Overlay<'a> {
    base: &'a dyn Store,
    /// Each text by where its path lands ([`Overlay::landed`]).
    texts: BTreeMap<PathBuf, (Vec<u8>, u64)>,
}

#[cfg(feature = "documents")]
impl<'a> Overlay<'a> {
    /// `base` seen through `texts`.
    pub fn new(base: &'a dyn Store, texts: &[(PathBuf, String)]) -> Self {
        Self::new_with_bytes(base, texts, &[])
    }

    /// `base` seen through `texts` and binary `files` (such as staged `.field`
    /// assets checked atomically alongside a scene edit).
    pub fn new_with_bytes(
        base: &'a dyn Store,
        texts: &[(PathBuf, String)],
        files: &[(PathBuf, Vec<u8>)],
    ) -> Self {
        let mut overlay = Self {
            base,
            texts: BTreeMap::new(),
        };
        for (path, text) in texts {
            let at = overlay.landed(path);
            overlay
                .texts
                .insert(at, (text.as_bytes().to_vec(), crate::history::digest(text)));
        }
        for (path, bytes) in files {
            let at = overlay.landed(path);
            overlay
                .texts
                .insert(at, (bytes.clone(), digest_bytes(bytes)));
        }
        overlay
    }

    fn landed(&self, path: &Path) -> PathBuf {
        landed(self.base, path)
    }

    fn held(&self, path: &Path) -> Option<&(Vec<u8>, u64)> {
        self.texts.get(&self.landed(path))
    }
}

#[cfg(feature = "documents")]
fn digest_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(feature = "documents")]
impl Store for Overlay<'_> {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        match self.held(path) {
            Some((bytes, _)) => Ok(bytes.clone()),
            None => self.base.read(path),
        }
    }

    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        match self.held(path) {
            Some((bytes, _)) => {
                let body = bytes.get(from..).unwrap_or_default();
                let mut words = Vec::with_capacity(body.len().div_ceil(4));
                extend_words(&mut words, body);
                Ok((words, body.len()))
            }
            None => self.base.read_words(path, from),
        }
    }

    fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        Err(io::Error::other("texts being checked are not written"))
    }

    fn remove(&self, _: &Path) -> io::Result<()> {
        Err(io::Error::other("texts being checked are not removed"))
    }

    fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
        Err(io::Error::other("texts being checked are not renamed"))
    }

    fn remove_empty(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }

    fn kind(&self, path: &Path) -> Option<Kind> {
        if self.held(path).is_some() {
            return Some(Kind::File);
        }
        self.base.kind(path).or_else(|| {
            let at = self.landed(path);
            self.texts
                .keys()
                .any(|file| file.starts_with(&at))
                .then_some(Kind::Dir)
        })
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        let at = self.landed(dir);
        let mut found = self.base.list(dir).unwrap_or_default();
        for file in self.texts.keys() {
            if let Ok(rest) = file.strip_prefix(&at)
                && let Some(first) = rest.components().next()
            {
                let entry = dir.join(first);
                if !found.contains(&entry) {
                    found.push(entry);
                }
            }
        }
        if found.is_empty() && self.base.kind(dir).is_none() {
            return Err(io::ErrorKind::NotFound.into());
        }
        Ok(found)
    }

    fn stamp(&self, path: &Path) -> Option<Stamp> {
        match self.held(path) {
            Some((_, version)) => Some(Stamp(Seen::Memory(*version))),
            None => self.base.stamp(path),
        }
    }

    fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
        match self.base.kind(path) {
            Some(_) => self.base.canonical(path),
            None if self.kind(path).is_some() => Ok(self.landed(path)),
            None => Err(io::ErrorKind::NotFound.into()),
        }
    }

    fn whole(&self, path: &Path) -> PathBuf {
        self.base.whole(path)
    }

    fn packages(&self) -> &[PathBuf] {
        self.base.packages()
    }

    #[cfg(feature = "documents")]
    fn package_trust(&self, dir: &Path) -> Option<entelechy_capsule::PackageTrust> {
        self.base.package_trust(dir)
    }
}

impl Store for Memory {
    #[cfg(feature = "documents")]
    fn parsed(&self) -> Option<&Parsed> {
        Some(&self.parsed)
    }

    /// Files handed in have no program to be beside: a package named
    /// alone is looked for in `packages/` among them.
    fn packages(&self) -> &[PathBuf] {
        static AMONG: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
        AMONG.get_or_init(|| vec![PathBuf::from("packages")])
    }

    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.read_up_to(path, usize::MAX)
    }

    fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
        self.read_up_to(path, bytes)
    }

    fn read_later(&self, path: &Path) -> Box<dyn Later> {
        let key = key(path);
        let elsewhere = matches!(
            self.held().files.get(&key),
            Some((Content::Elsewhere(_), _))
        );
        match &self.fetch_later {
            Some(FetchLater(later)) if elsewhere => later(Path::new(&key)),
            _ => read_now(self.read(path)),
        }
    }

    fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
        let key = key(path);
        let length = match self.held().files.get(&key) {
            Some((Content::Bytes(held), _)) => {
                let body = held.get(from..).unwrap_or_default();
                let mut words = Vec::with_capacity(body.len().div_ceil(4));
                extend_words(&mut words, body);
                return Ok((words, body.len()));
            }
            Some((Content::Elsewhere(count), _)) => *count,
            None => return Err(io::ErrorKind::NotFound.into()),
        };
        let Some(Fetch(fetch)) = &self.fetch else {
            return Err(io::Error::other(
                "the file is kept elsewhere and the store reads nothing there",
            ));
        };
        // A piece at a time, each into the words as it comes.
        let body = length.saturating_sub(from);
        let mut words = Vec::with_capacity(body.div_ceil(4));
        let mut piece = vec![0u8; body.min(WORDS_PIECE)];
        let mut at = from;
        while at < length {
            let want = (length - at).min(WORDS_PIECE);
            let got = fetch(Path::new(&key), at, &mut piece[..want])?;
            if got < want {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            extend_words(&mut words, &piece[..want]);
            at += want;
        }
        Ok((words, body))
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.insert(path, Content::Bytes(bytes.to_vec()));
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.held()
            .take(&key(path))
            .map(drop)
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut held = self.held();
        let content = held.take(&key(from)).ok_or(io::ErrorKind::NotFound)?;
        held.put(key(to), content);
        Ok(())
    }

    fn remove_empty(&self, _: &Path) -> io::Result<()> {
        // A directory is there while a file under it is.
        Ok(())
    }

    fn kind(&self, path: &Path) -> Option<Kind> {
        let key = key(path);
        let held = self.held();
        if held.files.contains_key(&key) {
            return Some(Kind::File);
        }
        let dir = if key.is_empty() {
            !held.files.is_empty()
        } else {
            held.dirs.contains_key(&key)
        };
        dir.then_some(Kind::Dir)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        let dir = key(dir);
        let prefix = if dir.is_empty() {
            dir
        } else {
            format!("{dir}/")
        };
        let held = self.held();
        // The files under `dir` lie together in the map's order.
        let mut found: Vec<PathBuf> = held
            .files
            .range::<str, _>((
                std::ops::Bound::Included(prefix.as_str()),
                std::ops::Bound::Unbounded,
            ))
            .map(|(file, _)| file)
            .take_while(|file| file.starts_with(&prefix))
            .filter_map(|file| {
                let first = file[prefix.len()..].split('/').next()?;
                Some(PathBuf::from(format!("{prefix}{first}")))
            })
            .collect();
        // In a path's order, which a string's differs from.
        found.sort();
        found.dedup();
        if found.is_empty() {
            return Err(io::ErrorKind::NotFound.into());
        }
        Ok(found)
    }

    fn stamp(&self, path: &Path) -> Option<Stamp> {
        self.held()
            .files
            .get(&key(path))
            .map(|(_, version)| Stamp(Seen::Memory(*version)))
    }

    fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
        match self.kind(path) {
            Some(_) => Ok(folded(path)),
            None => Err(io::ErrorKind::NotFound.into()),
        }
    }

    fn whole(&self, path: &Path) -> PathBuf {
        folded(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_knows_its_directories_as_files_come_and_go() {
        let files = Memory::default();
        files.put(Path::new("a/b/one.ent"), b"1".to_vec());
        files.put(Path::new("a/b-x/two.ent"), b"2".to_vec());
        files.put(Path::new("a/three.ent"), b"3".to_vec());
        assert_eq!(files.kind(Path::new("a")), Some(Kind::Dir));
        assert_eq!(files.kind(Path::new("a/b")), Some(Kind::Dir));
        assert_eq!(files.kind(Path::new("a/b/one.ent")), Some(Kind::File));
        assert_eq!(files.kind(Path::new("a/c")), None);
        assert_eq!(files.kind(Path::new("")), Some(Kind::Dir));
        assert_eq!(
            files.list(Path::new("a")).unwrap(),
            vec![
                PathBuf::from("a/b"),
                PathBuf::from("a/b-x"),
                PathBuf::from("a/three.ent")
            ]
        );
        assert_eq!(
            files.list(Path::new("a/b")).unwrap(),
            vec![PathBuf::from("a/b/one.ent")]
        );
        assert!(files.list(Path::new("a/three.ent")).is_err());
        files
            .rename(Path::new("a/b/one.ent"), Path::new("c/one.ent"))
            .unwrap();
        assert_eq!(
            files.kind(Path::new("a/b")),
            None,
            "nothing is under it now"
        );
        assert_eq!(files.kind(Path::new("c")), Some(Kind::Dir));
        files.remove(Path::new("a/b-x/two.ent")).unwrap();
        files.remove(Path::new("a/three.ent")).unwrap();
        assert_eq!(files.kind(Path::new("a")), None);
        files.put(Path::new("c/one.ent"), b"again".to_vec());
        files.remove(Path::new("c/one.ent")).unwrap();
        assert_eq!(
            files.kind(Path::new("c")),
            None,
            "a file put twice is counted once"
        );
        assert_eq!(files.kind(Path::new("")), None);
    }

    #[test]
    fn a_file_kept_elsewhere_is_read_through_the_fetch_each_time() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&asked);
        let files =
            Memory::with_fetch(Arc::new(move |path: &Path, from: usize, out: &mut [u8]| {
                seen.lock()
                    .unwrap()
                    .push((path.to_path_buf(), from, out.len()));
                let got = &b"0123456789"[from.min(10)..(from + out.len()).min(10)];
                out[..got.len()].copy_from_slice(got);
                Ok(got.len())
            }));
        files.put_elsewhere(Path::new("a/../big.field"), 10);
        assert_eq!(files.kind(Path::new("big.field")), Some(Kind::File));
        assert_eq!(files.read(Path::new("big.field")).unwrap(), b"0123456789");
        assert_eq!(
            files.read_start(Path::new("big.field"), 4).unwrap(),
            b"0123"
        );
        // Read as words from a byte on, the last padded with zeros.
        let (words, bytes) = files.read_words(Path::new("big.field"), 3).unwrap();
        assert_eq!(bytes, 7);
        assert_eq!(
            words,
            [u32::from_le_bytes(*b"3456"), u32::from_le_bytes(*b"789\0")]
        );
        assert_eq!(
            *asked.lock().unwrap(),
            vec![
                (PathBuf::from("big.field"), 0, 10),
                (PathBuf::from("big.field"), 0, 4),
                (PathBuf::from("big.field"), 3, 7)
            ]
        );
        let before = files.stamp(Path::new("big.field"));
        files.put_elsewhere(Path::new("big.field"), 10);
        assert_ne!(
            files.stamp(Path::new("big.field")),
            before,
            "a new put is a change"
        );
        let plain = Memory::default();
        plain.put_elsewhere(Path::new("big.field"), 10);
        assert!(
            plain.read(Path::new("big.field")).is_err(),
            "nothing reads it there"
        );
    }

    #[test]
    fn a_files_start_is_read_alone() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-store-start-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("f.txt");
        std::fs::write(&file, "0123456789").unwrap();
        assert_eq!(Disk::default().read_start(&file, 4).unwrap(), b"0123");
        assert_eq!(
            Disk::default().read_start(&file, 64).unwrap(),
            b"0123456789"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_at_the_working_name_is_not_written_through() {
        let dir = std::env::temp_dir().join(format!("entelechy-store-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let elsewhere = dir.join("elsewhere.txt");
        std::fs::write(&elsewhere, "kept").unwrap();
        std::os::unix::fs::symlink(&elsewhere, dir.join(".out.txt.writing")).unwrap();
        Disk::default()
            .write(&dir.join("out.txt"), b"written")
            .unwrap();
        assert_eq!(std::fs::read_to_string(&elsewhere).unwrap(), "kept");
        assert_eq!(
            std::fs::read_to_string(dir.join("out.txt")).unwrap(),
            "written"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writes_to_the_same_path_never_collide() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-store-concurrent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("shared.bin");
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'A' + i; 4096];
                    for _ in 0..16 {
                        Disk::default().write(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".writing"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_spellings_fold_to_one_name() {
        assert_eq!(
            folded(Path::new("/a/b/../c/./d/../e")),
            PathBuf::from("/a/c/e")
        );
        assert_eq!(folded(Path::new("a/../../b")), PathBuf::from("../b"));
        assert_eq!(folded(Path::new("../../b")), PathBuf::from("../../b"));
    }

    /// Files are found by any spelling, imply their directories, and get a
    /// new stamp when put again.
    #[test]
    fn memory_holds_files_and_the_directories_they_imply() {
        let memory = Memory::default();
        memory.put(Path::new("scene/main.esn"), b"a".to_vec());
        memory.put(Path::new("scene/kernels/k.ent"), b"k".to_vec());
        let store: &dyn Store = &memory;
        assert_eq!(
            store
                .read_text(Path::new("scene/kernels/../main.esn"))
                .unwrap(),
            "a"
        );
        assert!(store.is_dir(Path::new("scene/kernels")));
        assert!(store.is_file(Path::new("./scene/main.esn")));
        assert!(!store.exists(Path::new("scene/other")));
        let mut listed = store.list(Path::new("scene")).unwrap();
        listed.sort();
        assert_eq!(
            listed,
            [
                PathBuf::from("scene/kernels"),
                PathBuf::from("scene/main.esn")
            ]
        );
        let before = store.stamp(Path::new("scene/main.esn"));
        memory.put(Path::new("scene/main.esn"), b"b".to_vec());
        assert_ne!(store.stamp(Path::new("scene/main.esn")), before);
    }
}

#[cfg(all(test, feature = "documents"))]
mod parsed_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Files held in memory, counting how often each is read.
    #[derive(Default)]
    struct Counting {
        files: Memory,
        reads: AtomicUsize,
        parsed: Parsed,
    }

    impl Store for Counting {
        fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.files.read(path)
        }
        fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
            self.files.write(path, bytes)
        }
        fn remove(&self, path: &Path) -> io::Result<()> {
            self.files.remove(path)
        }
        fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
            self.files.rename(from, to)
        }
        fn remove_empty(&self, dir: &Path) -> io::Result<()> {
            self.files.remove_empty(dir)
        }
        fn kind(&self, path: &Path) -> Option<Kind> {
            self.files.kind(path)
        }
        fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
            self.files.list(dir)
        }
        fn stamp(&self, path: &Path) -> Option<Stamp> {
            self.files.stamp(path)
        }
        fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
            self.files.canonical(path)
        }
        fn whole(&self, path: &Path) -> PathBuf {
            self.files.whole(path)
        }
        fn parsed(&self) -> Option<&Parsed> {
            Some(&self.parsed)
        }
    }

    /// A document is parsed once while its file is unchanged, and again
    /// once it changes.
    #[test]
    fn a_document_is_parsed_once_per_stamp() {
        let store = Counting::default();
        let path = Path::new("/s/lib.ent");
        store
            .files
            .put(path, b"fn f(x: Float) -> Float { return x; }".to_vec());
        let store: &dyn Store = &store;
        let first = store.document(path).unwrap();
        let again = store.document(path).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        store
            .write(path, b"fn g(x: Float) -> Float { return x; }")
            .unwrap();
        let changed = store.document(path).unwrap();
        assert_eq!(changed.functions[0].name.value, "g");
    }

    #[test]
    fn document_with_text_shares_cached_text_and_ast_without_rereading() {
        let counting = Counting::default();
        let path = Path::new("/s/lib.ent");
        counting
            .files
            .put(path, b"fn f(x: Float) -> Float { return x; }".to_vec());
        let store: &dyn Store = &counting;
        let (text1, doc1) = store.document_with_text(path).unwrap();
        let (text2, doc2) = store.document_with_text(path).unwrap();
        assert!(std::sync::Arc::ptr_eq(&text1, &text2));
        assert!(std::sync::Arc::ptr_eq(&doc1, &doc2));
        assert_eq!(counting.reads.load(Ordering::Relaxed), 1);

        let disk = Disk::default();
        #[cfg(windows)]
        assert_eq!(
            disk.whole(Path::new(r"C:\a\b\..\c\.\lib.ent")),
            PathBuf::from(r"C:\a\c\lib.ent")
        );
        #[cfg(not(windows))]
        assert_eq!(
            disk.whole(Path::new("/a/b/../c/./lib.ent")),
            PathBuf::from("/a/c/lib.ent")
        );
    }

    #[test]
    fn disk_sync_caches_meta_and_canonical_across_concurrent_readers() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-store-sync-rwlock-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let file = dir.join("sub").join("a.ent");
        std::fs::write(&file, "fn f(x: Float) -> Float { return x; }").unwrap();

        let disk = Disk::default();
        disk.sync_begins();
        let via_dot = dir.join("sub").join(".").join("a.ent");
        let canon = disk.canonical(&via_dot).unwrap();
        assert_eq!(disk.canonical(&canon).unwrap(), canon);
        assert_eq!(disk.kind(&canon), Some(Kind::File));
        let stamp_before = disk.stamp(&canon);
        assert!(stamp_before.is_some());

        // Concurrent readers share the read lock cleanly without blocking.
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let disk = &disk;
                let canon = &canon;
                scope.spawn(move || {
                    for _ in 0..32 {
                        assert_eq!(disk.kind(canon), Some(Kind::File));
                        assert_eq!(disk.stamp(canon), stamp_before);
                        assert_eq!(disk.canonical(canon).unwrap(), *canon);
                    }
                });
            }
        });

        // Writing invalidates the sync cache immediately so new length is visible.
        disk.write(&canon, b"fn f(x: Float) -> Float { return x + 1.0; }")
            .unwrap();
        assert_ne!(disk.stamp(&canon), stamp_before);
        disk.sync_ends();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_mounts_signed_entpkg_archive_read_only_and_rejects_tampering() {
        use entelechy_capsule::pq::{PqKeyPair, SuiteId};
        use entelechy_capsule::{PackageArchive, PackageMeta};

        let dir = std::env::temp_dir().join(format!(
            "entelechy-store-entpkg-mount-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x31; 48]);
        let files = vec![
            (
                "package.esn".to_owned(),
                b"//! Sample mounted organ.\npackage organ@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n".to_vec(),
            ),
            (
                "kernels/op.ent".to_owned(),
                b"/// Adds one.\nkernel organ.inc@1 {\n  requires { field.read; field.write; }\n  input x: Grid<Float>;\n  output y: Grid<Float>;\n  compute { return sample(x) + 1.0; }\n}\n".to_vec(),
            ),
            (
                "graphs/pass.esn".to_owned(),
                b"use \"../kernels/\";\ninput x: Grid<Float>;\nnode n: organ.inc@1 { x <- x; }\noutput y <- n.y;\n".to_vec(),
            ),
        ];
        let meta = PackageMeta {
            name: "organ".into(),
            edition: 1,
            language: 1,
            ir: 1,
            capabilities: vec!["field.read".into(), "field.write".into()],
        };
        let wire = PackageArchive::pack(meta, files, Some(&kp))
            .unwrap()
            .encode();
        let archive_path = dir.join("organ.entpkg");
        std::fs::write(&archive_path, &wire).unwrap();

        let disk = Disk::with_packages(vec![dir.clone()]);
        assert_eq!(disk.kind(&archive_path), Some(Kind::Dir));
        assert_eq!(
            disk.kind(&archive_path.join("package.esn")),
            Some(Kind::File)
        );
        assert_eq!(disk.kind(&archive_path.join("kernels")), Some(Kind::Dir));
        assert_eq!(
            disk.kind(&archive_path.join("kernels/op.ent")),
            Some(Kind::File)
        );
        let listed = disk.list(&archive_path).unwrap();
        assert!(listed.iter().any(|p| p.ends_with("package.esn")));
        assert!(listed.iter().any(|p| p.ends_with("kernels")));

        let trust = disk.package_trust(&archive_path).expect("mounted trust");
        assert_eq!(trust.name, "organ");
        assert_eq!(
            trust.author_fingerprint.as_deref(),
            Some(kp.public.fingerprint().as_str())
        );

        // Catalog discovers the mounted single-file archive with hash & PQ fingerprint.
        let cat = crate::catalog::query(&disk, None, &crate::catalog::CatalogQuery::default());
        let summary = cat
            .packages
            .iter()
            .find(|p| p.name == "organ")
            .expect("catalog indexed mounted organ");
        assert_eq!(summary.kernels, 1);
        assert_eq!(summary.graphs, 1);
        assert_eq!(
            summary.pkg_hash.as_deref(),
            Some(trust.pkg_hash_hex().as_str())
        );
        assert_eq!(
            summary.author_fingerprint.as_deref(),
            Some(kp.public.fingerprint().as_str())
        );

        // Writing inside a mounted archive must be refused.
        assert_eq!(
            disk.write(&archive_path.join("kernels/evil.ent"), b"bad")
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // A tampered archive is rejected on read with a verification error.
        let mut tampered = wire;
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        let evil_path = dir.join("evil.entpkg");
        std::fs::write(&evil_path, &tampered).unwrap();
        let err = disk.read(&evil_path.join("package.esn")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(err.to_string().contains("invalid .entpkg archive"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
