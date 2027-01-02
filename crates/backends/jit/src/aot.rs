//! Ahead-of-Time (AOT) static native execution and object emission.
//!
//! - **Runtime (always available on native targets, zero external dependencies)**:
//!   [`AotTable`], [`AotKernelRecord`], [`register_aot_table`], and
//!   [`AotBackend`] execute statically linked machine code produced at export
//!   time through the exact same execution engine, SIMD path, resident
//!   work-stealing thread pool, and C ABI math/field helpers as
//!   [`crate::JitBackend`], with zero runtime executable page mapping (W^X
//!   compliant for iOS and minimal standalone runners). Any Kernel not present
//!   in the registered AOT tables transparently falls back to an optional
//!   fallback [`Backend`] (such as `entelechy-cpu`).
//! - **Compiler (`feature = "aot-compile"`)**:
//!   [`compile_object`] lowers a scene's validated Kernels through the first-party
//!   native scalar + SIMD + proof-elision pipeline into a single relocatable
//!   native object file (Mach-O `.o`, ELF64 `.o`, or COFF `.obj`) exporting
//!   `entelechy_aot_registry`.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use entelechy_abi::{Handle, Invocation, Scope};
use entelechy_ir::{Mode, Validated};
use entelechy_rules::{Backend, CompileNote, ExecutionError, NativeOp, Prepared, check_invocation};

use crate::{
    NoteLog, check_ports, collect_mipmapped_inputs, run, run_prefix, run_reduce, run_scan,
    run_scatter,
};

/// Current C-ABI layout version of [`AotTable`] and [`AotKernelRecord`].
pub const AOT_ABI_VERSION: u32 = 1;

/// C symbol name exported by [`compile_object`] for its [`AotTable`].
pub const AOT_REGISTRY_SYMBOL: &str = "entelechy_aot_registry";

/// One statically compiled Kernel record in an [`AotTable`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AotKernelRecord {
    /// Canonical 32-byte IR semantic hash (`Validated::semantic_hash().as_bytes()`).
    pub hash: [u8; 32],
    /// Scalar entry function pointer (`Entry` for map/group/reduce/prefix/scatter,
    /// `ScanEntry` for scan).
    pub entry: usize,
    /// Optional 4-wide SPMD SIMD entry pointer (`SimdEntry`), or `0` if scalar-only.
    pub entry_simd: usize,
    /// Optional `Mode::Scan` `init` entry pointer (`Init`), or `0` if absent.
    pub init: usize,
    /// Optional `Mode::Reduce` `merge` entry pointer (`Merge`), or `0` if absent.
    pub merge: usize,
}

/// Process-linkable C-ABI table exported as `entelechy_aot_registry`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AotTable {
    /// Must equal [`AOT_ABI_VERSION`].
    pub abi_version: u32,
    /// Number of entries in `records`.
    pub count: u32,
    /// Pointer to `count` contiguous [`AotKernelRecord`] values.
    pub records: *const AotKernelRecord,
}

/// Resolved native pointers for one AOT-compiled Kernel.
#[derive(Clone, Copy, Debug)]
pub struct AotEntry {
    /// Scalar entry function address.
    pub entry: usize,
    /// Optional 4-wide SPMD SIMD entry address.
    pub entry_simd: Option<usize>,
    /// Optional scan `init` address.
    pub init: Option<usize>,
    /// Optional reduction `merge` address.
    pub merge: Option<usize>,
}

static AOT_REGISTRY: OnceLock<Mutex<HashMap<[u8; 32], AotEntry>>> = OnceLock::new();
static AOT_COUNT: AtomicUsize = AtomicUsize::new(0);

fn registry() -> &'static Mutex<HashMap<[u8; 32], AotEntry>> {
    AOT_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Upper bound on records accepted from one AOT table to reject corrupt counts.
const MAX_AOT_RECORDS: usize = 65_536;

/// Registers every Kernel record in a statically linked [`AotTable`].
///
/// # Safety
/// `table` must point to a valid [`AotTable`] whose `records` array remains
/// live (and whose code pointers remain mapped and executable) for the rest
/// of the process lifetime.
pub unsafe fn register_aot_table(table: *const AotTable) -> Result<usize, String> {
    crate::anchor_runtime_helpers();
    if table.is_null() {
        return Err("AOT table pointer is null".into());
    }
    if !(table as usize).is_multiple_of(std::mem::align_of::<AotTable>()) {
        return Err("AOT table pointer is misaligned".into());
    }
    let header = unsafe { *table };
    if header.abi_version != AOT_ABI_VERSION {
        return Err(format!(
            "AOT ABI version mismatch: object is v{}, runtime expects v{}",
            header.abi_version, AOT_ABI_VERSION
        ));
    }
    let count = header.count as usize;
    if count == 0 {
        return Ok(0);
    }
    if count > MAX_AOT_RECORDS {
        return Err(format!(
            "AOT table record count {count} exceeds safety limit {MAX_AOT_RECORDS}"
        ));
    }
    if header.records.is_null() {
        return Err("AOT table has non-zero count with null records pointer".into());
    }
    if !(header.records as usize).is_multiple_of(std::mem::align_of::<AotKernelRecord>()) {
        return Err("AOT records pointer is misaligned".into());
    }
    let slice = unsafe { std::slice::from_raw_parts(header.records, count) };
    let mut map = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut added = 0usize;
    for rec in slice {
        if rec.entry == 0 {
            continue;
        }
        map.insert(
            rec.hash,
            AotEntry {
                entry: rec.entry,
                entry_simd: (rec.entry_simd != 0).then_some(rec.entry_simd),
                init: (rec.init != 0).then_some(rec.init),
                merge: (rec.merge != 0).then_some(rec.merge),
            },
        );
        added += 1;
    }
    AOT_COUNT.store(map.len(), Ordering::Release);
    Ok(added)
}

/// Number of unique AOT-compiled Kernels currently registered in this process.
#[inline]
pub fn registered_aot_count() -> usize {
    AOT_COUNT.load(Ordering::Acquire)
}

/// Looks up precompiled native entry points by canonical IR semantic hash.
pub fn lookup_aot(hash: &[u8; 32]) -> Option<AotEntry> {
    if registered_aot_count() == 0 {
        return None;
    }
    let map = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(hash).copied()
}

/// Dynamically loads a trusted sidecar shared library (`.dylib`, `.so`, or
/// `.dll`) exporting [`AOT_REGISTRY_SYMBOL`] (`entelechy_aot_registry`) and
/// registers its precompiled native Kernels into this process's AOT registry.
///
/// The caller must ensure `path` points to an AOT binary trusted by the host
/// (such as a sidecar installed beside an exported standalone runner). The
/// loaded library remains mapped on success so registered function pointers
/// stay valid, and is unloaded immediately on symbol lookup or ABI failure.
#[cfg(unix)]
pub fn load_aot_library(path: &std::path::Path) -> Result<usize, String> {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    if !path.is_file() {
        return Err(format!(
            "cannot load AOT library {}: not a regular file",
            path.display()
        ));
    }

    crate::anchor_runtime_helpers();

    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("{}: path contains an interior NUL byte", path.display()))?;
    let _ = unsafe { dlerror() };
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        let err_ptr = unsafe { dlerror() };
        let why = if err_ptr.is_null() {
            "unknown dlopen failure".to_owned()
        } else {
            unsafe { CStr::from_ptr(err_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        return Err(format!("cannot load AOT library {}: {why}", path.display()));
    }
    let sym_name = CString::new(AOT_REGISTRY_SYMBOL).expect("static C symbol");
    let _ = unsafe { dlerror() };
    let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
    if sym.is_null() {
        let err_ptr = unsafe { dlerror() };
        let why = if err_ptr.is_null() {
            format!("symbol `{AOT_REGISTRY_SYMBOL}` not found")
        } else {
            unsafe { CStr::from_ptr(err_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        let _ = unsafe { dlclose(handle) };
        return Err(format!("{}: {why}", path.display()));
    }
    match unsafe { register_aot_table(sym.cast::<AotTable>()) } {
        Ok(added) => {
            // Intentionally keep `handle` open for the process lifetime because
            // registered AOT code pointers remain mapped in `AOT_REGISTRY`.
            Ok(added)
        }
        Err(why) => {
            let _ = unsafe { dlclose(handle) };
            Err(format!("{}: {why}", path.display()))
        }
    }
}

/// Dynamically loads a trusted sidecar shared library (`.dll`) exporting
/// [`AOT_REGISTRY_SYMBOL`] (`entelechy_aot_registry`) and registers its
/// precompiled native Kernels into this process's AOT registry.
#[cfg(windows)]
pub fn load_aot_library(path: &std::path::Path) -> Result<usize, String> {
    use std::ffi::{CString, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    if !path.is_file() {
        return Err(format!(
            "cannot load AOT library {}: not a regular file",
            path.display()
        ));
    }

    crate::anchor_runtime_helpers();

    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(format!("{}: path contains an interior NUL", path.display()));
    }
    wide.push(0);
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        return Err(format!(
            "cannot load AOT library {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    let sym_name = CString::new(AOT_REGISTRY_SYMBOL).expect("static C symbol");
    let sym = unsafe { GetProcAddress(handle, sym_name.as_ptr()) };
    if sym.is_null() {
        let _ = unsafe { FreeLibrary(handle) };
        return Err(format!(
            "{}: symbol `{AOT_REGISTRY_SYMBOL}` not found",
            path.display()
        ));
    }
    match unsafe { register_aot_table(sym.cast::<AotTable>()) } {
        Ok(added) => Ok(added),
        Err(why) => {
            let _ = unsafe { FreeLibrary(handle) };
            Err(format!("{}: {why}", path.display()))
        }
    }
}

/// Fallback when dynamic AOT library loading is unsupported on this target.
#[cfg(not(any(unix, windows)))]
pub fn load_aot_library(path: &std::path::Path) -> Result<usize, String> {
    Err(format!(
        "dynamic AOT library loading is unsupported on this platform ({})",
        path.display()
    ))
}

/// Ahead-of-time native CPU backend.
///
/// Dispatches any Kernel whose `semantic_hash` appears in the registered
/// [`AotTable`]s directly to precompiled native (and 4-wide SIMD) machine code
/// with zero JIT compilation and zero executable memory allocation. Any Kernel
/// not present in the AOT tables transparently delegates to `fallback` (such as
/// `entelechy-cpu`), when provided.
pub struct AotBackend {
    fallback: Option<Box<dyn Backend>>,
    notes: Arc<NoteLog>,
}

impl std::fmt::Debug for AotBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AotBackend(registered={}, fallback={})",
            registered_aot_count(),
            self.fallback.as_ref().map_or("none", |b| b.name())
        )
    }
}

impl AotBackend {
    /// Creates an AOT backend with an optional fallback for Kernels not found
    /// in the statically linked AOT tables.
    pub fn new(fallback: Option<Box<dyn Backend>>) -> Self {
        Self {
            fallback,
            notes: Arc::default(),
        }
    }

    fn record_note(&self, kernel: &str, path: &str, reason: &str) {
        let mut map = self
            .notes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= 512 && !map.contains_key(&(kernel.to_owned(), "aot".to_owned())) {
            return;
        }
        map.insert(
            (kernel.to_owned(), "aot".to_owned()),
            CompileNote {
                kernel: kernel.to_owned(),
                path: path.to_owned(),
                loss: None,
                pass: "aot.registry".to_owned(),
                reason: reason.to_owned(),
                elided_checks: 0,
                const_match_tables: 0,
            },
        );
    }
}

enum AotPrepared {
    Native {
        entry: AotEntry,
        mipmapped_inputs: Box<[bool]>,
    },
    Fallback(Box<dyn Prepared>),
}

impl Prepared for AotPrepared {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Backend for AotBackend {
    fn name(&self) -> &'static str {
        "aot"
    }

    fn repeats_exactly(&self) -> bool {
        true
    }

    fn shares_prepared_by_semantic_hash(&self) -> bool {
        true
    }

    fn compile_notes(&self) -> Vec<CompileNote> {
        let mut out: Vec<CompileNote> = self
            .notes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        out.sort_by(|a, b| a.kernel.cmp(&b.kernel).then_with(|| a.path.cmp(&b.path)));
        out
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        let hash = *module.semantic_hash().as_bytes();
        let kernel_id = module.manifest.id.to_string();
        if let Some(entry) = lookup_aot(&hash) {
            check_ports(module)?;
            let mipmapped_inputs = collect_mipmapped_inputs(module);
            let path = if entry.entry_simd.is_some() {
                "aot.simd_4wide"
            } else {
                "aot.scalar"
            };
            self.record_note(
                &kernel_id,
                path,
                "resolved from statically linked AOT table",
            );
            return Ok(Box::new(AotPrepared::Native {
                entry,
                mipmapped_inputs,
            }));
        }
        if let Some(fallback) = &self.fallback {
            let inner = fallback.prepare(module)?;
            self.record_note(
                &kernel_id,
                "aot.fallback",
                &format!("not in AOT table; delegated to `{}`", fallback.name()),
            );
            return Ok(Box::new(AotPrepared::Fallback(inner)));
        }
        Err(format!(
            "kernel `{kernel_id}` is not present in any registered AOT table and no fallback backend is configured"
        ))
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let Some(prep) = prepared.as_any().downcast_ref::<AotPrepared>() else {
            return Err(ExecutionError::Device(
                "kernel was prepared by a different backend".into(),
            ));
        };
        match prep {
            AotPrepared::Fallback(inner) => {
                let fallback = self
                    .fallback
                    .as_ref()
                    .ok_or_else(|| ExecutionError::Device("AOT fallback missing".into()))?;
                fallback.execute(inner.as_ref(), module, invocation, scope)
            }
            AotPrepared::Native {
                entry,
                mipmapped_inputs,
            } => {
                check_invocation(module, invocation, scope)?;
                match module.manifest.mode {
                    Mode::Map => run(
                        entry.entry,
                        entry.entry_simd,
                        module,
                        mipmapped_inputs,
                        invocation,
                        scope,
                        None,
                    ),
                    Mode::Group { size } => run(
                        entry.entry,
                        None,
                        module,
                        mipmapped_inputs,
                        invocation,
                        scope,
                        Some(size),
                    ),
                    Mode::Scan => {
                        let init = entry.init.ok_or_else(|| {
                            ExecutionError::Device("AOT scan kernel missing init symbol".into())
                        })?;
                        run_scan(
                            entry.entry,
                            init,
                            module,
                            mipmapped_inputs,
                            invocation,
                            scope,
                        )
                    }
                    Mode::Reduce => {
                        let merge = entry.merge.ok_or_else(|| {
                            ExecutionError::Device(
                                "AOT reduction kernel missing merge symbol".into(),
                            )
                        })?;
                        run_reduce(
                            entry.entry,
                            entry.entry_simd,
                            merge,
                            module,
                            mipmapped_inputs,
                            invocation,
                            scope,
                        )
                    }
                    Mode::Prefix { combine } => run_prefix(
                        entry.entry,
                        entry.entry_simd,
                        module,
                        mipmapped_inputs,
                        invocation,
                        scope,
                        combine,
                    ),
                    Mode::Scatter { base, combine } => run_scatter(
                        entry.entry,
                        entry.entry_simd,
                        module,
                        mipmapped_inputs,
                        invocation,
                        scope,
                        base as usize,
                        combine,
                    ),
                }
            }
        }
    }

    fn execute_native(
        &self,
        op: NativeOp,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        crate::execute_native_op(op, invocation, scope)
    }
}

/// Ahead-of-Time object file output produced by [`compile_object`].
#[cfg(feature = "aot-compile")]
#[derive(Clone, Debug)]
pub struct AotObject {
    /// Relocatable native object file bytes (Mach-O `.o`, ELF `.o`, or COFF `.obj`).
    pub bytes: Vec<u8>,
    /// Target triple the object file was compiled for.
    pub target: String,
    /// Number of unique Kernels compiled into `entelechy_aot_registry`.
    pub kernels: usize,
    /// Number of Kernels compiled with a 4-wide SPMD SIMD entry point.
    pub simd_kernels: usize,
    /// Number of Kernels compiled as scalar-only.
    pub scalar_kernels: usize,
    /// Total statically proved runtime check elisions applied across all Kernels.
    pub elided_checks: usize,
    /// Total pure-constant dense `Match` tables lowered to read-only loads.
    pub const_match_tables: usize,
}

/// Compiles `modules` into a single relocatable native object file (`.o` / `.obj`)
/// exporting [`AOT_REGISTRY_SYMBOL`] (`entelechy_aot_registry`) for `target_triple`
/// (or the host machine when `None`).
///
/// Deduplicates modules by canonical IR [`Validated::semantic_hash`] and runs
/// the first-party CPU-inlining, proof-elision, constant-match-LUT,
/// and native SIMD (AArch64 NEON / x86-64 AVX2 & SSE4.1) compilation pipeline.
#[cfg(feature = "aot-compile")]
pub fn compile_object(
    modules: &[&Validated],
    target_triple: Option<&str>,
) -> Result<AotObject, String> {
    crate::native::compile_aot_object(modules, target_triple)
}
