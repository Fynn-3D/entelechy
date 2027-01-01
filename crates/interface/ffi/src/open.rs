//! Session construction, bundle/capsule opening, and save-slot C ABI exports.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::ffi::{CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "full")]
use std::path::Path;

use entelechy_session::Session;

use crate::{
    EntelechySession, Held, OPEN_ERROR, c_string, entelechy_free, enter, format_capsule_trust_json,
    guarded, text,
};

/// Opens a scene on a backend; NULL with `entelechy_open_error` set on failure.
///
/// # Safety
/// `scene`, `backend` and `library` are NULL or NUL-terminated strings.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open(
    scene: *const c_char,
    backend: *const c_char,
    library: *const c_char,
) -> *mut EntelechySession {
    unsafe { open(None, scene, backend, library) }
}

// In a page, Entelechy waits for the device by parking: `entelechy.wait` suspends
// Entelechy (JavaScript Promise Integration) until the device calls `entelechy.wake`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn wait();
    fn wake();
}

// A page's clock: `performance.now()`, in milliseconds.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn now() -> f64;
}

/// This process's clock, in seconds.
pub(crate) fn clock() -> f64 {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        unsafe { now() / 1000.0 }
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
    }
}

/// How this process waits for a device.
fn waiting() -> entelechy_session::Wait {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        fn park() {
            unsafe { wait() }
        }
        fn woken() {
            unsafe { wake() }
        }
        entelechy_session::Wait::parks(park, woken)
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        entelechy_session::Wait::blocking()
    }
}

fn new_session(
    session: Session,
    display: Option<entelechy_gpu::present::Display>,
    play: entelechy_stage::Play,
) -> *mut EntelechySession {
    let progress = session.progress();
    let backend_name = session.runtime().backend_name();
    let backend = c_string(
        if backend_name == "gpu" && !session.runtime().has_compute_device() {
            "webgl2"
        } else {
            backend_name
        },
    );
    let capsule_trust = session
        .capsule_trust()
        .map(|trust| c_string(&format_capsule_trust_json(trust)));
    Box::into_raw(Box::new(EntelechySession {
        inside: Cell::new(false),
        progress,
        backend,
        capsule_trust,
        loading_detail: RefCell::new(CString::default()),
        held: UnsafeCell::new(Held {
            session,
            error: CString::default(),
            #[cfg(feature = "full")]
            report: RefCell::new(CString::default()),
            #[cfg(feature = "full")]
            last_report: None,
            #[cfg(feature = "full")]
            response: CString::default(),
            schema: CString::default(),
            #[cfg(feature = "full")]
            widened: std::collections::BTreeMap::new(),
            display,
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            presenter: None,
            play,
            shown: None,
            sound_fresh: false,
            said: CString::default(),
            pixels: Vec::new(),
            picture: (Vec::new(), (0, 0)),
            sound: Vec::new(),
            pointer_look: None,
            pointer_rgba: Vec::new(),
            queued: 0,
            save_slot: CString::default(),
            save_bytes: Vec::new(),
            #[cfg(feature = "full")]
            stage_frame: None,
            #[cfg(feature = "full")]
            last_view: (0.0, 0.0, 1.0),
            #[cfg(feature = "full")]
            last_pointer: (0.0, 0.0),
            #[cfg(feature = "full")]
            blank_stage_sig: None,
        }),
    }))
}

/// Returns the `index`-th relative save slot path declared by a bundled scene,
/// or NULL once `index` reaches the slot count.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_slot(
    session: *mut EntelechySession,
    index: usize,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    let slot = s.session.save_slots().get(index).map(|v| (*v).to_owned());
    match slot {
        Some(name) => {
            s.save_slot = c_string(&name);
            s.save_slot.as_ptr()
        }
        None => std::ptr::null(),
    }
}

/// Loads `len` bytes previously saved for `slot` into a bundled session.
///
/// # Safety
/// `session` is a live session; `slot` is a NUL-terminated string; `data`
/// points to `len` bytes (or may be NULL when `len` is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_load(
    session: *mut EntelechySession,
    slot: *const c_char,
    data: *const u8,
    len: usize,
) -> c_int {
    let (Some(mut s), Some(slot)) = (unsafe { enter(session) }, unsafe { text(slot) }) else {
        return -1;
    };
    if data.is_null() && len > 0 {
        return s.fail("entelechy_save_load needs data bytes");
    }
    let slot = slot.to_owned();
    let bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    guarded(&mut s, |s| {
        s.clear();
        match s.session.load_save(&slot, bytes) {
            Ok(()) => 0,
            Err(why) => s.fail(why),
        }
    })
}

/// Confirms the frame in flight so any pending save output is ready to take.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_flush(session: *mut EntelechySession) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        match s.session.confirm() {
            Ok(()) => 0,
            Err(error) => {
                let told = s.session.told(&error);
                s.fail(told)
            }
        }
    })
}

/// Takes the latest confirmed bytes written to the `index`-th declared save
/// slot since the last call, or NULL when unchanged.
///
/// # Safety
/// `session` is NULL or a live session; `out_len` is a valid writable `usize`
/// pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_take(
    session: *mut EntelechySession,
    index: usize,
    out_len: *mut usize,
) -> *const u8 {
    if out_len.is_null() {
        return std::ptr::null();
    }
    unsafe { *out_len = 0 };
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    match s.session.take_dirty_save(index) {
        Some(bytes) => {
            s.save_bytes = bytes;
            unsafe { *out_len = s.save_bytes.len() };
            s.save_bytes.as_ptr()
        }
        None => std::ptr::null(),
    }
}

/// Compiles the `index`-th static, position-independent WebAssembly Kernel
/// module of a binary scene bundle (`Bundle::encode`).
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `out_len` is
/// a valid writable pointer to a `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_bundle_wasm(
    data: *const u8,
    len: usize,
    index: usize,
    out_len: *mut usize,
) -> *const u8 {
    if out_len.is_null() {
        return std::ptr::null();
    }
    let fail = |message: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        unsafe { *out_len = usize::MAX };
        std::ptr::null()
    };
    if data.is_null() && len > 0 {
        return fail("entelechy_bundle_wasm needs bundle bytes".to_owned());
    }
    let bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Option<*const u8>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            use std::hash::{Hash, Hasher};
            type CachedBundle = Option<(u64, usize, Vec<entelechy_ir::Validated>)>;
            thread_local! {
                static CACHED: RefCell<CachedBundle> = const { RefCell::new(None) };
                static MODULE_BYTES: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut hasher);
            let digest = hasher.finish();
            CACHED.with(|slot| {
                let reuse = slot
                    .borrow()
                    .as_ref()
                    .is_some_and(|(d, l, _)| *d == digest && *l == len);
                if !reuse {
                    let bundle = decode_bundle_or_capsule(bytes)?;
                    let mut validated = Vec::with_capacity(bundle.modules.len());
                    for module in bundle.modules {
                        validated.push(entelechy_ir::validate(module).map_err(|e| e.to_string())?);
                    }
                    *slot.borrow_mut() = Some((digest, len, validated));
                }
                let borrow = slot.borrow();
                let (_, _, validated) = borrow.as_ref().expect("populated above");
                let Some(module) = validated.get(index).cloned() else {
                    drop(borrow);
                    *slot.borrow_mut() = None;
                    unsafe { *out_len = 0 };
                    return Ok(None);
                };
                drop(borrow);
                let accounted = entelechy_ir::account(&module).map_err(|e| e.to_string())?;
                let wasm = entelechy_jit::wasm_bytes(&accounted)?;
                Ok(Some(MODULE_BYTES.with(|buf| {
                    let mut buf = buf.borrow_mut();
                    *buf = wasm;
                    unsafe { *out_len = buf.len() };
                    buf.as_ptr()
                })))
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = index;
            let bundle = decode_bundle_or_capsule(bytes)?;
            for module in bundle.modules {
                let validated = entelechy_ir::validate(module).map_err(|e| e.to_string())?;
                let _ = entelechy_ir::account(&validated).map_err(|e| e.to_string())?;
            }
            unsafe { *out_len = 0 };
            Ok(None)
        }
    }));
    match outcome {
        Ok(Ok(Some(ptr))) => ptr,
        Ok(Ok(None)) => std::ptr::null(),
        Ok(Err(message)) => fail(message),
        Err(_) => fail("a panic inside Entelechy while compiling bundle WebAssembly".to_owned()),
    }
}

/// Opens a compiled binary scene bundle (`Bundle::encode`) or Post-Quantum
/// `.entc` World Capsule on `backend` ("gpu", "jit", or "best"; NULL for
/// "best"); `.entc` capsules are PQ-verified and zero-trust sandboxed
/// automatically. NULL with `entelechy_open_error` set on failure.
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `backend`
/// is NULL or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_bundle(
    data: *const u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data.cast_mut(), len, backend, false, false) }
}

/// Opens a compiled binary scene bundle (`Bundle::encode`) or Post-Quantum
/// `.entc` World Capsule from buffer `data` allocated by [`entelechy_alloc`],
/// freeing `(data, len)` immediately after decoding/verifying so the session
/// and device uploads reuse its memory.
///
/// # Safety
/// `data` is NULL (when `len` is 0) or a pointer returned by
/// `entelechy_alloc(len)`, not freed yet; ownership passes to this call
/// whether opening succeeds or fails. `backend` is NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_bundle_owned(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data, len, backend, true, false) }
}

/// Verifies a Post-Quantum `.entc` World Capsule (NIST FIPS 204/205 signature,
/// IR validation, canonical `world_hash`, and IR proof certificates), enforces
/// the zero-trust sandbox (`SandboxPolicy::zero_trust()`), and opens it on
/// `backend`. Refuses unsigned bundles; returns NULL with
/// `entelechy_open_error` set on failure.
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `backend`
/// is NULL or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_capsule(
    data: *const u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data.cast_mut(), len, backend, false, true) }
}

/// As [`entelechy_open_capsule`], taking ownership of `data` (from
/// [`entelechy_alloc`]) and freeing it immediately after verification.
///
/// # Safety
/// `data` is NULL (when `len` is 0) or a pointer returned by
/// `entelechy_alloc(len)`, not freed yet; ownership passes to this call
/// whether opening succeeds or fails. `backend` is NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_capsule_owned(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data, len, backend, true, true) }
}

/// Returns verified Post-Quantum `.entc` capsule provenance as a NUL-terminated
/// JSON object (suite, standard, author fingerprint, `world_hash`, `ent://`
/// URI, parent hash, capabilities, budget, proof certificates, and sandbox
/// status), valid for the lifetime of `session`; returns NULL when `session`
/// is NULL or was not opened from a verified PQ capsule.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_capsule_trust_json(
    session: *const EntelechySession,
) -> *const c_char {
    let Some(session) = (unsafe { session.as_ref() }) else {
        return std::ptr::null();
    };
    if !session.inside.get()
        && unsafe { &*session.held.get() }
            .session
            .capsule_trust()
            .is_none()
    {
        return std::ptr::null();
    }
    match &session.capsule_trust {
        Some(json) => json.as_ptr(),
        None => std::ptr::null(),
    }
}

fn decode_bundle_or_capsule(bytes: &[u8]) -> Result<entelechy_session::bundle::Bundle, String> {
    if entelechy_session::capsule::is_capsule_bytes(bytes) {
        let mut verified = entelechy_session::capsule::Capsule::verify(bytes)?;
        let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
        let _ = entelechy_session::capsule::enforce_limits(
            &policy,
            &mut verified,
            entelechy_session::Limits::default(),
        )?;
        Ok(verified.bundle)
    } else {
        entelechy_session::bundle::Bundle::decode(bytes)
    }
}

enum DecodedWorld {
    Bundle(Box<entelechy_session::bundle::Bundle>),
    Capsule(Box<entelechy_session::capsule::VerifiedCapsule>),
}

unsafe fn open_bundle_inner(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
    owned: bool,
    capsule_only: bool,
) -> *mut EntelechySession {
    struct OwnedAllocation {
        ptr: *mut u8,
        len: usize,
    }
    impl Drop for OwnedAllocation {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { entelechy_free(self.ptr, self.len) };
            }
        }
    }

    let mut guard = owned.then(|| OwnedAllocation { ptr: data, len });
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        entelechy_kernel::clock::give(clock);
    }
    let set_error = |message: String| {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        std::ptr::null_mut()
    };
    if data.is_null() && len > 0 {
        return set_error(if capsule_only {
            "entelechy_open_capsule needs capsule bytes".to_owned()
        } else {
            "entelechy_open_bundle needs bundle bytes".to_owned()
        });
    }
    let backend = unsafe { text(backend) }.unwrap_or("best");
    let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
    let made = catch_unwind(AssertUnwindSafe(|| {
        let decoded = {
            let bytes = if len == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast_const(), len) }
            };
            if capsule_only || entelechy_session::capsule::is_capsule_bytes(bytes) {
                entelechy_session::capsule::Capsule::verify(bytes)
                    .map(|v| DecodedWorld::Capsule(Box::new(v)))
            } else {
                entelechy_session::bundle::Bundle::decode(bytes)
                    .map(|b| DecodedWorld::Bundle(Box::new(b)))
            }
        };
        drop(guard.take());
        let loaded = match decoded? {
            DecodedWorld::Capsule(verified) => Session::open_verified_capsule(
                *verified,
                backend,
                entelechy_session::Limits::default(),
                waiting(),
                turns,
                &entelechy_session::capsule::SandboxPolicy::zero_trust(),
            )?,
            DecodedWorld::Bundle(bundle) => Session::open_bundle(
                *bundle,
                backend,
                entelechy_session::Limits::default(),
                waiting(),
                turns,
            )?,
        };
        let mut play = entelechy_stage::Play::new(clock);
        for passed in loaded.passed_over {
            play.say(format!("backend passed over: {passed}"));
        }
        for line in loaded.said {
            play.say(line);
        }
        Ok::<_, String>((loaded.session, loaded.display, play))
    }));
    drop(guard);
    match made {
        Ok(Ok((session, display, play))) => new_session(session, display, play),
        Ok(Err(message)) => set_error(message),
        Err(_) => set_error("a panic inside Entelechy while opening".to_owned()),
    }
}

/// Opens a scene over `store`, the disk when `None`.
///
/// # Safety
/// As `entelechy_open`.
#[cfg(feature = "full")]
pub(crate) unsafe fn open(
    store: Option<std::sync::Arc<dyn entelechy_session::Store>>,
    scene: *const c_char,
    backend: *const c_char,
    library: *const c_char,
) -> *mut EntelechySession {
    let backend = unsafe { text(backend) }.unwrap_or("best");
    let library = unsafe { text(library) }.map(Path::new);
    match unsafe { text(scene) } {
        Some(scene) => opened(store, Opening::Scene(Path::new(scene), library), backend),
        None => {
            OPEN_ERROR
                .with(|slot| *slot.borrow_mut() = c_string("entelechy_open needs a scene path"));
            std::ptr::null_mut()
        }
    }
}

/// What a session opens on: a scene and a library, or a replay that names
/// both and is played.
#[cfg(feature = "full")]
pub(crate) enum Opening<'a> {
    Scene(&'a Path, Option<&'a Path>),
    Replay(&'a Path),
}

/// Opens a session; NULL with `entelechy_open_error` set on failure.
#[cfg(feature = "full")]
pub(crate) fn opened(
    store: Option<std::sync::Arc<dyn entelechy_session::Store>>,
    opening: Opening<'_>,
    backend: &str,
) -> *mut EntelechySession {
    // A page's Entelechy times by the page's clock.
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        entelechy_kernel::clock::give(clock);
    }
    let set_error = |message: String| {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        std::ptr::null_mut()
    };
    let made = catch_unwind(AssertUnwindSafe(|| {
        // The disk, finding packages where every front finds them
        // (`ENTELECHY_PACKAGES`, then a release's own); a page hands its files in.
        let store =
            store.unwrap_or_else(|| entelechy_session::SessionOptions::from_environment().store());
        let (scene, library, replay) = match opening {
            Opening::Scene(scene, library) => {
                (scene.to_path_buf(), library.map(Path::to_path_buf), None)
            }
            Opening::Replay(path) => {
                let text = store
                    .read_text(path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let base = path.parent().unwrap_or(Path::new(""));
                let replay = entelechy_session::replay::parse(&text, base)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                (replay.scene.clone(), replay.kernels.clone(), Some(replay))
            }
        };
        // A replay that lets its scene write keeps what it writes for the
        // play alone.
        let store = match &replay {
            Some(replay) => entelechy_session::replay::store_for(replay, store),
            None => store,
        };
        // Every session here answers `entelechy_request`, so its reads are held
        // from the start to the directories of the scene as first loaded,
        // plus what `entelechy_allow` allows.
        let limits = entelechy_session::Limits::default();
        let loaded = Session::open_loaded(
            store,
            &scene,
            library.as_deref(),
            backend,
            limits,
            waiting(),
            true,
        )?;
        let (mut session, display, passed_over) =
            (loaded.session, loaded.display, loaded.passed_over);
        // The first load publishes inline (in a page, it waits for its
        // Kernels, which prepare in turns); later replacements are prepared
        // off the caller's thread so frames go on.
        session.set_background(true);
        let mut play = entelechy_stage::Play::new(clock);
        for passed in passed_over {
            play.say(format!("backend passed over: {passed}"));
        }
        if let Some(replay) = &replay {
            entelechy_session::replay::allow_on(replay, &mut session)?;
            play.replay(replay, &mut session);
        }
        Ok((session, display, play))
    }));
    match made {
        Ok(Ok((session, display, play))) => new_session(session, display, play),
        Ok(Err(message)) => set_error(message),
        Err(_) => set_error("a panic inside Entelechy while opening".to_owned()),
    }
}
