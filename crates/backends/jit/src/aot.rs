//! Ahead-of-Time (AOT) static native execution and object emission.
//!
//! - **Runtime (always available on native targets, zero Cranelift dependency)**:
//!   [`AotTable`], [`AotKernelRecord`], [`register_aot_table`], and
//!   [`AotBackend`] execute statically linked machine code produced at export
//!   time through the exact same execution engine, 4-wide SIMD path, resident
//!   work-stealing thread pool, and C ABI math/field helpers as [`crate::JitBackend`],
//!   with zero runtime executable page mapping (W^X compliant for iOS and
//!   minimal standalone runners). Any Kernel not present in the registered AOT
//!   tables transparently falls back to an optional fallback [`Backend`] (such
//!   as `entelechy-cpu`).
//! - **Compiler (`feature = "aot-compile"`)**:
//!   [`compile_object`] lowers a scene's validated Kernels through the exact
//!   same Cranelift scalar + 4-wide SIMD + proof-elision pipeline into a single
//!   relocatable native object file (`.o`) exporting `entelechy_aot_registry`.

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
    if header.records.is_null() {
        return Err("AOT table has non-zero count with null records pointer".into());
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

/// Zero-Cranelift ahead-of-time native CPU backend.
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
                            merge,
                            module,
                            mipmapped_inputs,
                            invocation,
                            scope,
                        )
                    }
                    Mode::Prefix { combine } => run_prefix(
                        entry.entry,
                        module,
                        mipmapped_inputs,
                        invocation,
                        scope,
                        combine,
                    ),
                    Mode::Scatter { base, combine } => run_scatter(
                        entry.entry,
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

/// Compiles `modules` into a single relocatable native object file (`.o`)
/// exporting [`AOT_REGISTRY_SYMBOL`] (`entelechy_aot_registry`) for `target_triple`
/// (or the host machine when `None`).
///
/// Deduplicates modules by canonical IR [`Validated::semantic_hash`] and runs
/// the exact same CPU-inlining, proof-elision, constant-match-LUT, and 4-wide
/// SIMD compilation pipeline as [`crate::JitBackend`].
#[cfg(feature = "aot-compile")]
pub fn compile_object(
    modules: &[&Validated],
    target_triple: Option<&str>,
) -> Result<AotObject, String> {
    use std::collections::HashSet;

    use cranelift_codegen::ir::Endianness;
    use cranelift_codegen::isa;
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_module::{DataDescription, Linkage, Module as CraneliftModule};
    use cranelift_object::{ObjectBuilder, ObjectModule};

    let mut flags = settings::builder();
    flags
        .set("opt_level", "speed")
        .map_err(|error| error.to_string())?;
    flags
        .set("is_pic", "true")
        .map_err(|error| error.to_string())?;
    flags
        .set("enable_probestack", "true")
        .map_err(|error| error.to_string())?;
    flags
        .set("probestack_strategy", "inline")
        .map_err(|error| error.to_string())?;
    let shared = settings::Flags::new(flags);

    let isa = match target_triple {
        Some(triple) => isa::lookup_by_name(triple)
            .map_err(|error| format!("unsupported AOT target `{triple}`: {error}"))?
            .finish(shared)
            .map_err(|error| format!("configuring AOT target `{triple}`: {error}"))?,
        None => cranelift_native::builder()
            .map_err(|why| format!("native AOT target unavailable: {why}"))?
            .finish(shared)
            .map_err(|error| format!("configuring native AOT target: {error}"))?,
    };
    let target = isa.triple().to_string();
    let ptr_bytes = usize::from(isa.pointer_bytes());
    let endian = isa.endianness();

    let builder = ObjectBuilder::new(
        isa,
        "entelechy_aot".to_owned(),
        cranelift_module::default_libcall_names(),
    )
    .map_err(|error| format!("initializing AOT object builder: {error}"))?;
    let mut object = ObjectModule::new(builder);
    let imports = crate::codegen::declare_imports(&mut object)
        .map_err(|error| format!("declaring AOT runtime helper imports: {error}"))?;

    struct CompiledRec {
        hash: [u8; 32],
        entry_id: cranelift_module::FuncId,
        entry_simd_id: Option<cranelift_module::FuncId>,
        init_id: Option<cranelift_module::FuncId>,
        merge_id: Option<cranelift_module::FuncId>,
    }

    let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut records: Vec<CompiledRec> = Vec::new();
    let mut simd_kernels = 0usize;
    let mut scalar_kernels = 0usize;
    let mut elided_checks = 0usize;
    let mut const_match_tables = 0usize;

    for (idx, module) in modules.iter().enumerate() {
        let hash = *module.semantic_hash().as_bytes();
        if !seen_hashes.insert(hash) {
            continue;
        }
        let laned = entelechy_ir::lanes(module).map_err(|error| error.to_string())?;
        check_ports(&laned)?;

        let cpu_opt;
        let (primary, conservative) =
            if !laned.functions.is_empty() && !matches!(laned.manifest.mode, Mode::Group { .. }) {
                let opt = entelechy_ir::optimize_for_cpu((*laned).clone());
                match entelechy_ir::validate(opt) {
                    Ok(validated)
                        if crate::frame::bound(&validated) <= crate::frame::MAX_FRAME_BYTES =>
                    {
                        cpu_opt = validated;
                        (&cpu_opt, Some(&laned))
                    }
                    _ => (&laned, None),
                }
            } else {
                (&laned, None)
            };

        let mut built =
            crate::codegen::compile_into(primary, &mut object, &imports, &format!("k{idx}_"))
                .map_err(|error| format!("{}: {error}", module.manifest.id))?;
        if let Some(reason) = crate::frame::refusal(primary, built.frames.as_ref()) {
            return Err(format!("{}: {reason}", module.manifest.id));
        }

        // Mirror Tier-1 conservative SIMD rescue when aggressive inlining caused
        // 4-wide SIMD register-spill or frame bloat.
        if built.entry_simd_id.is_none()
            && built.simd_outcome.outgrown
            && let Some(cons) = conservative
            && let Ok(retry) =
                crate::codegen::compile_into(cons, &mut object, &imports, &format!("k{idx}_cons_"))
            && retry.entry_simd_id.is_some()
            && crate::frame::refusal(cons, retry.frames.as_ref()).is_none()
        {
            built = retry;
        }

        if built.entry_simd_id.is_some() {
            simd_kernels += 1;
        } else {
            scalar_kernels += 1;
        }
        elided_checks += built.elided_checks;
        const_match_tables += built.const_match_tables;

        records.push(CompiledRec {
            hash,
            entry_id: built.entry_id,
            entry_simd_id: built.entry_simd_id,
            init_id: built.init_id,
            merge_id: built.merge_id,
        });
    }

    // Emit the `AotKernelRecord` array in writable data so PIC relocations on
    // Mach-O (macOS/iOS), ELF, and COFF link cleanly without text relocations.
    let rec_size = 32 + 4 * ptr_bytes;
    let records_id = if !records.is_empty() {
        let id = object
            .declare_data("entelechy_aot_records", Linkage::Local, true, false)
            .map_err(|error| format!("declaring AOT records data: {error}"))?;
        let mut desc = DataDescription::new();
        desc.set_align(ptr_bytes as u64);
        let mut buf = vec![0u8; records.len() * rec_size];
        for (i, rec) in records.iter().enumerate() {
            let base = i * rec_size;
            buf[base..base + 32].copy_from_slice(&rec.hash);
        }
        desc.define(buf.into_boxed_slice());
        for (i, rec) in records.iter().enumerate() {
            let base = i * rec_size;
            let entry_ref = object.declare_func_in_data(rec.entry_id, &mut desc);
            desc.write_function_addr((base + 32) as u32, entry_ref);
            if let Some(simd_id) = rec.entry_simd_id {
                let simd_ref = object.declare_func_in_data(simd_id, &mut desc);
                desc.write_function_addr((base + 32 + ptr_bytes) as u32, simd_ref);
            }
            if let Some(init_id) = rec.init_id {
                let init_ref = object.declare_func_in_data(init_id, &mut desc);
                desc.write_function_addr((base + 32 + 2 * ptr_bytes) as u32, init_ref);
            }
            if let Some(merge_id) = rec.merge_id {
                let merge_ref = object.declare_func_in_data(merge_id, &mut desc);
                desc.write_function_addr((base + 32 + 3 * ptr_bytes) as u32, merge_ref);
            }
        }
        object
            .define_data(id, &desc)
            .map_err(|error| format!("defining AOT records data: {error}"))?;
        Some(id)
    } else {
        None
    };

    // Emit the exported `entelechy_aot_registry` (`AotTable`) descriptor.
    let reg_id = object
        .declare_data(AOT_REGISTRY_SYMBOL, Linkage::Export, true, false)
        .map_err(|error| format!("declaring {AOT_REGISTRY_SYMBOL}: {error}"))?;
    let mut reg_desc = DataDescription::new();
    reg_desc.set_align(ptr_bytes as u64);
    let mut reg_buf = vec![0u8; 8 + ptr_bytes];
    let write_u32 = |dst: &mut [u8], val: u32| match endian {
        Endianness::Little => dst.copy_from_slice(&val.to_le_bytes()),
        Endianness::Big => dst.copy_from_slice(&val.to_be_bytes()),
    };
    write_u32(&mut reg_buf[0..4], AOT_ABI_VERSION);
    write_u32(&mut reg_buf[4..8], records.len() as u32);
    reg_desc.define(reg_buf.into_boxed_slice());
    if let Some(recs_id) = records_id {
        let recs_ref = object.declare_data_in_data(recs_id, &mut reg_desc);
        reg_desc.write_data_addr(8, recs_ref, 0);
    }
    object
        .define_data(reg_id, &reg_desc)
        .map_err(|error| format!("defining {AOT_REGISTRY_SYMBOL}: {error}"))?;

    let product = object.finish();
    let bytes = product
        .emit()
        .map_err(|error| format!("emitting AOT object bytes: {error}"))?;

    Ok(AotObject {
        bytes,
        target,
        kernels: records.len(),
        simd_kernels,
        scalar_kernels,
        elided_checks,
        const_match_tables,
    })
}
