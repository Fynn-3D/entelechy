//! In-memory virtual file stores (`EntelechyFiles`) and browser page fetch glue.

#[cfg(feature = "full")]
use std::ffi::{c_char, c_int};
#[cfg(feature = "full")]
use std::path::Path;

#[cfg(feature = "full")]
use crate::{EntelechySession, OPEN_ERROR, c_string, open, text};

/// An in-memory file store a session opened on it reads instead of a disk.
/// Files put after opening are read on the session's next evaluate.
#[cfg(feature = "full")]
pub struct EntelechyFiles {
    pub(crate) files: std::sync::Arc<entelechy_session::Memory>,
}

/// A new, empty set of files. In a page, a file put elsewhere
/// ([`entelechy_files_put_elsewhere`]) is read through `entelechy.fetch`.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_files() -> *mut EntelechyFiles {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let files = entelechy_session::Memory::with_fetch(std::sync::Arc::new(page_fetch))
        .fetching_later(std::sync::Arc::new(page_fetch_later));
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let files = entelechy_session::Memory::default();
    Box::into_raw(Box::new(EntelechyFiles {
        files: std::sync::Arc::new(files),
    }))
}

// In a page, a file kept by the page: `entelechy.fetch` copies up to
// `bytes` of its bytes from byte `from` on to `out` and answers how many,
// or -1.
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn fetch(path: *const u8, path_len: usize, from: usize, out: *mut u8, bytes: usize) -> isize;
}

// In a page, a file kept by the page read off the frames: `fetch_start`
// asks for it and answers a ticket; `fetch_state` answers -2 while it is
// on its way, -1 when it could not be read, else its length;
// `fetch_copy` copies up to `bytes` of it from byte `from` on to `out` and
// answers how many; `fetch_end` lets it go.
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn fetch_start(path: *const u8, path_len: usize) -> u32;
    fn fetch_state(ticket: u32) -> isize;
    fn fetch_copy(ticket: u32, from: usize, out: *mut u8, bytes: usize) -> isize;
    fn fetch_end(ticket: u32);
}

/// A file the page keeps, on its way ([`entelechy_session::Later`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
struct PageLater(Option<u32>);

/// A file the page keeps, in, held by the page until let go
/// ([`entelechy_session::Arrived`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
struct PageArrived {
    ticket: u32,
    len: usize,
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl entelechy_session::Later for PageLater {
    fn poll(&mut self) -> Option<std::io::Result<Box<dyn entelechy_session::Arrived>>> {
        let ticket = self.0?;
        let state = unsafe { fetch_state(ticket) };
        if state == -2 {
            return None;
        }
        self.0 = None;
        if state < 0 {
            unsafe { fetch_end(ticket) };
            return Some(Err(std::io::ErrorKind::NotFound.into()));
        }
        Some(Ok(Box::new(PageArrived {
            ticket,
            len: state as usize,
        })))
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl Drop for PageLater {
    fn drop(&mut self) {
        if let Some(ticket) = self.0 {
            unsafe { fetch_end(ticket) };
        }
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl entelechy_session::Arrived for PageArrived {
    fn len(&self) -> usize {
        self.len
    }

    fn start(&self, bytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; bytes.min(self.len)];
        let got = unsafe { fetch_copy(self.ticket, 0, out.as_mut_ptr(), out.len()) };
        out.truncate(got.max(0) as usize);
        out
    }

    fn words(&self, from: usize) -> (Vec<u32>, usize) {
        // Copied straight into the words: little-endian, as a page is.
        let bytes = self.len.saturating_sub(from);
        let mut words = vec![0u32; bytes.div_ceil(4)];
        let got = unsafe { fetch_copy(self.ticket, from, words.as_mut_ptr().cast::<u8>(), bytes) };
        (words, got.max(0) as usize)
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl Drop for PageArrived {
    fn drop(&mut self) {
        unsafe { fetch_end(self.ticket) };
    }
}

/// A file the page keeps, asked for off the frames
/// ([`entelechy_session::FetchLaterFn`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
fn page_fetch_later(path: &Path) -> Box<dyn entelechy_session::Later> {
    let name = path.to_string_lossy();
    Box::new(PageLater(Some(unsafe {
        fetch_start(name.as_ptr(), name.len())
    })))
}

/// A file the page keeps, from byte `from` on into `out`
/// ([`entelechy_session::FetchFn`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
fn page_fetch(path: &Path, from: usize, out: &mut [u8]) -> std::io::Result<usize> {
    let name = path.to_string_lossy();
    let got = unsafe { fetch(name.as_ptr(), name.len(), from, out.as_mut_ptr(), out.len()) };
    if got < 0 {
        return Err(std::io::Error::other(format!(
            "the page could not fetch `{name}`"
        )));
    }
    Ok(got as usize)
}

/// Puts a file of `len` bytes at `path` whose bytes the caller keeps: in a
/// page, read through `entelechy.fetch` whenever the file is read, so they
/// are not held twice. Elsewhere such a file cannot be read.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `path` is a
/// NUL-terminated string.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_put_elsewhere(
    files: *mut EntelechyFiles,
    path: *const c_char,
    len: usize,
) -> c_int {
    let (Some(files), Some(path)) = (unsafe { files.as_ref() }, unsafe { text(path) }) else {
        return -1;
    };
    files.files.put_elsewhere(Path::new(path), len);
    0
}

/// Puts a file's bytes at `path`, replacing what was there.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `path` is a
/// NUL-terminated string; `data` is NULL when `len` is 0, or points to
/// `len` bytes.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_put(
    files: *mut EntelechyFiles,
    path: *const c_char,
    data: *const u8,
    len: usize,
) -> c_int {
    let (Some(files), Some(path)) = (unsafe { files.as_ref() }, unsafe { text(path) }) else {
        return -1;
    };
    let bytes = match (data.is_null(), len) {
        (_, 0) => Vec::new(),
        (true, _) => return -1,
        (false, len) => unsafe { std::slice::from_raw_parts(data, len) }.to_vec(),
    };
    files.files.put(Path::new(path), bytes);
    0
}

/// Releases the caller's hold on a set of files; a session opened on them
/// keeps its own.
///
/// # Safety
/// `files` is NULL or a pointer `entelechy_files` returned, not freed yet.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_free(files: *mut EntelechyFiles) {
    if !files.is_null() {
        drop(unsafe { Box::from_raw(files) });
    }
}

/// Opens a scene whose documents are `files`, as `entelechy_open` without the
/// disk.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `scene`
/// and `backend` are NULL or NUL-terminated strings.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_files(
    files: *mut EntelechyFiles,
    scene: *const c_char,
    backend: *const c_char,
) -> *mut EntelechySession {
    let Some(files) = (unsafe { files.as_ref() }) else {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string("entelechy_open_files needs files"));
        return std::ptr::null_mut();
    };
    let store: std::sync::Arc<dyn entelechy_session::Store> = files.files.clone();
    unsafe { open(Some(store), scene, backend, std::ptr::null()) }
}
