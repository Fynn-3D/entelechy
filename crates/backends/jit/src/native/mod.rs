//! First-party zero-dependency native machine-code JIT backend (`NativeJitBackend`).
//!
//! Compiles Entelechy IR directly to native machine code (AArch64 + 4-wide NEON
//! and x86-64 + 8-wide AVX2 / 4-wide SSE4.1/4.2) with **zero third-party compiler
//! dependencies**, reusing the shared multi-threaded work-stealing executors
//! and C-ABI runtime helpers in `entelechy-jit`.

#[cfg(all(
    not(target_arch = "wasm32"),
    any(target_arch = "aarch64", feature = "aot-compile")
))]
pub(crate) mod aarch64;
pub(crate) mod analysis;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod mem;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod object;
#[cfg(all(
    not(target_arch = "wasm32"),
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        feature = "aot-compile"
    )
))]
pub(crate) mod simd_common;
#[cfg(all(
    not(target_arch = "wasm32"),
    any(target_arch = "x86_64", feature = "aot-compile")
))]
pub(crate) mod x86_64;

use std::any::Any;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use entelechy_abi::{Handle, Invocation, Scope};
use entelechy_ir::{Mode, Validated};
use entelechy_rules::{Backend, CompileNote, ExecutionError, NativeOp, Prepared, check_invocation};

use crate::frame;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::tier2;
use crate::{
    NoteLog, check_ports, collect_mipmapped_inputs, execute_native_op, run, run_prefix, run_reduce,
    run_scan, run_scatter,
};

#[cfg(target_arch = "aarch64")]
use aarch64::compile::{NativeCode, compile_module};
#[cfg(target_arch = "x86_64")]
use x86_64::compile::{NativeCode, compile_module};

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
struct CompiledNative {
    _arena: mem::CodeArena,
    entry: usize,
    entry_simd: Option<usize>,
    init: Option<usize>,
    merge: Option<usize>,
    path_suffix: &'static str,
    loss: Option<String>,
    pass: String,
    reason: String,
    elided_checks: usize,
    const_match_tables: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
unsafe impl Send for CompiledNative {}
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
unsafe impl Sync for CompiledNative {}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
type NativeSlot = OnceLock<Result<Arc<CompiledNative>, String>>;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
type NativeEntry = (entelechy_ir::Module, Vec<u32>, Weak<NativeSlot>);
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
type NativeMemo = Mutex<HashMap<u64, Vec<NativeEntry>>>;

/// First-party zero-dependency native machine-code JIT backend.
pub struct NativeJitBackend {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    memo: Arc<NativeMemo>,
    notes: Arc<NoteLog>,
}

impl std::fmt::Debug for NativeJitBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NativeJitBackend({})", self.target())
    }
}

impl NativeJitBackend {
    /// Opens the first-party native JIT backend for the host architecture.
    pub fn new() -> Result<Self, String> {
        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        ))]
        {
            Ok(Self {
                memo: Arc::default(),
                notes: Arc::default(),
            })
        }
        #[cfg(not(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )))]
        {
            Err(
                "the first-party native JIT supports aarch64 and x86_64 (macOS/Linux/Windows)"
                    .into(),
            )
        }
    }

    /// Target architecture triple/label for diagnostics.
    pub fn target(&self) -> &'static str {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            "aarch64-apple-darwin (native)"
        }
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            "aarch64-unknown-linux (native)"
        }
        #[cfg(all(target_arch = "aarch64", target_os = "windows"))]
        {
            "aarch64-pc-windows (native)"
        }
        #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
        {
            "x86_64-apple-darwin (native)"
        }
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            "x86_64-unknown-linux (native)"
        }
        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        {
            "x86_64-pc-windows (native)"
        }
        #[cfg(not(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )))]
        {
            "unsupported"
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
struct PreparedNative {
    kernel_id: String,
    memo: Arc<NativeMemo>,
    notes: Arc<NoteLog>,
    module: Mutex<Option<Validated>>,
    source: Option<Arc<Validated>>,
    tier2: Arc<tier2::Tier2State<CompiledNative>>,
    mipmapped_inputs: Box<[bool]>,
    compiled: OnceLock<Arc<NativeSlot>>,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl PreparedNative {
    fn is_built(&self) -> bool {
        self.compiled.get().is_some_and(|slot| slot.get().is_some()) || self.tier2.has_published()
    }

    fn select_for_map(
        &self,
        params: &[entelechy_abi::Value],
        elements: usize,
    ) -> Result<Arc<CompiledNative>, ExecutionError> {
        if let Some(source) = &self.source {
            let memo = Arc::clone(&self.memo);
            let notes = Arc::clone(&self.notes);
            let kernel_id = self.kernel_id.clone();
            if let Some(upgraded) = self.tier2.lookup_or_schedule(
                source,
                params,
                elements,
                move |current, conservative| {
                    let compiled = compile_memoized_native(&memo, current, conservative).ok()?;
                    record_native_note(&notes, &kernel_id, "native_tier2", &compiled);
                    Some(compiled)
                },
            ) {
                return Ok(upgraded);
            }
        }
        self.built()
    }

    fn built(&self) -> Result<Arc<CompiledNative>, ExecutionError> {
        let slot = self.compiled.get_or_init(|| {
            let Some(module) = self
                .module
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            else {
                let failed = Arc::new(OnceLock::new());
                let _ = failed.set(Err("kernel was left unbuilt by a failed build".to_owned()));
                return failed;
            };
            let slot = memo_slot_for(&self.memo, &module);
            let _ = slot.get_or_init(|| compile_checked(&module, None).map(Arc::new));
            if let Some(Ok(compiled)) = slot.get() {
                record_native_note(&self.notes, &self.kernel_id, "native", compiled);
            }
            slot
        });
        match slot.get() {
            Some(Ok(compiled)) => Ok(Arc::clone(compiled)),
            Some(Err(error)) => Err(ExecutionError::Device(error.clone())),
            None => Err(ExecutionError::Device(
                "kernel was left unbuilt by a failed build".into(),
            )),
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn memo_slot_for(memo: &Arc<NativeMemo>, module: &Validated) -> Arc<NativeSlot> {
    let (hash, key, consts) = structural_key(module);
    let mut map = memo
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bucket = map.entry(hash).or_default();
    bucket.retain(|(_, _, weak)| weak.strong_count() > 0);
    if let Some(found) = bucket.iter().find_map(|(k, c, weak)| {
        (k == &key && c == &consts)
            .then(|| weak.upgrade())
            .flatten()
    }) {
        found
    } else {
        let fresh = Arc::new(OnceLock::new());
        bucket.push((key, consts, Arc::downgrade(&fresh)));
        if map.len() > 256 {
            map.retain(|_, entries| {
                entries.retain(|(_, _, weak)| weak.strong_count() > 0);
                !entries.is_empty()
            });
        }
        fresh
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn compile_memoized_native(
    memo: &Arc<NativeMemo>,
    module: &Validated,
    conservative: Option<&Validated>,
) -> Result<Arc<CompiledNative>, String> {
    let slot = memo_slot_for(memo, module);
    slot.get_or_init(|| compile_checked(module, conservative).map(Arc::new))
        .clone()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl Prepared for PreparedNative {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn compile_checked(
    module: &Validated,
    conservative: Option<&Validated>,
) -> Result<CompiledNative, String> {
    let cpu_module;
    let target =
        if !module.functions.is_empty() && !matches!(module.manifest.mode, Mode::Group { .. }) {
            let opt = entelechy_ir::optimize_for_cpu((**module).clone());
            match entelechy_ir::validate(opt) {
                Ok(validated) if frame::bound(&validated) <= frame::MAX_FRAME_BYTES => {
                    cpu_module = validated;
                    &cpu_module
                }
                _ => module,
            }
        } else {
            module
        };
    let compiled = match compile_module(target) {
        Ok(c) => c,
        Err(err) => {
            if let Some(fallback) = conservative {
                compile_module(fallback)?
            } else if !std::ptr::eq(target, module) {
                compile_module(module)?
            } else {
                return Err(err);
            }
        }
    };
    let NativeCode {
        arena,
        entry,
        entry_simd,
        init,
        merge,
        elided_checks,
        const_match_tables,
        simd_outcome,
    } = compiled;
    Ok(CompiledNative {
        _arena: arena,
        entry,
        entry_simd,
        init,
        merge,
        path_suffix: if entry_simd.is_some() {
            simd_outcome.pass.strip_prefix("native.").unwrap_or("simd")
        } else {
            "scalar"
        },
        loss: simd_outcome.loss.map(str::to_owned),
        pass: simd_outcome.pass.to_owned(),
        reason: simd_outcome.reason,
        elided_checks,
        const_match_tables,
    })
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn record_native_note(notes: &NoteLog, kernel_id: &str, tier: &str, compiled: &CompiledNative) {
    let mut map = notes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= 512 && !map.contains_key(&(kernel_id.to_owned(), tier.to_owned())) {
        return;
    }
    map.insert(
        (kernel_id.to_owned(), tier.to_owned()),
        CompileNote {
            kernel: kernel_id.to_owned(),
            path: format!("{tier}.{}", compiled.path_suffix),
            loss: compiled.loss.clone(),
            pass: compiled.pass.clone(),
            reason: compiled.reason.clone(),
            elided_checks: compiled.elided_checks,
            const_match_tables: compiled.const_match_tables,
        },
    );
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl Backend for NativeJitBackend {
    fn name(&self) -> &'static str {
        "jit"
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

    fn declines(&self, module: &Validated) -> Option<String> {
        if matches!(module.manifest.mode, Mode::Group { .. }) {
            let Ok(laned) = entelechy_ir::lanes(module) else {
                return None;
            };
            if frame::bound(&laned) <= frame::MAX_FRAME_BYTES {
                return None;
            }
            return compile_checked(&laned, None).err();
        }
        if frame::bound(module) <= frame::MAX_FRAME_BYTES {
            return None;
        }
        compile_checked(module, None).err()
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        let laned = entelechy_ir::lanes(module).map_err(|error| error.to_string())?;
        check_ports(&laned)?;
        let kernel_id = laned.manifest.id.to_string();
        let mipmapped_inputs = collect_mipmapped_inputs(&laned);
        let source = (laned.manifest.mode == Mode::Map).then(|| Arc::new(laned.clone()));
        let tier2 = Arc::new(tier2::Tier2State::new());
        if frame::bound(&laned) > frame::MAX_FRAME_BYTES {
            let compiled = compile_checked(&laned, None)?;
            record_native_note(&self.notes, &kernel_id, "native", &compiled);
            let slot = Arc::new(OnceLock::new());
            let _ = slot.set(Ok(Arc::new(compiled)));
            let cell = OnceLock::new();
            let _ = cell.set(slot);
            return Ok(Box::new(PreparedNative {
                kernel_id,
                memo: Arc::clone(&self.memo),
                notes: Arc::clone(&self.notes),
                module: Mutex::new(None),
                source,
                tier2,
                mipmapped_inputs,
                compiled: cell,
            }));
        }
        Ok(Box::new(PreparedNative {
            kernel_id,
            memo: Arc::clone(&self.memo),
            notes: Arc::clone(&self.notes),
            module: Mutex::new(Some(laned)),
            source,
            tier2,
            mipmapped_inputs,
            compiled: OnceLock::new(),
        }))
    }

    fn finish(&self, prepared: &dyn Prepared) {
        if let Some(p) = prepared.as_any().downcast_ref::<PreparedNative>() {
            let _ = p.built();
        }
    }

    fn finished(&self, prepared: &dyn Prepared) -> bool {
        prepared
            .as_any()
            .downcast_ref::<PreparedNative>()
            .is_none_or(PreparedNative::is_built)
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let Some(p) = prepared.as_any().downcast_ref::<PreparedNative>() else {
            return Err(ExecutionError::Device(
                "kernel was prepared by a different backend".into(),
            ));
        };
        let mipmapped = &p.mipmapped_inputs;
        check_invocation(module, invocation, scope)?;
        let compiled = match module.manifest.mode {
            Mode::Map | Mode::Scatter { .. } => {
                p.select_for_map(&invocation.params, invocation.domain.count())?
            }
            Mode::Reduce | Mode::Prefix { .. } => {
                let count = scope.size(invocation.inputs[0])?.count();
                p.select_for_map(&invocation.params, count)?
            }
            Mode::Group { .. } | Mode::Scan => p.built()?,
        };
        match module.manifest.mode {
            Mode::Map => run(
                compiled.entry,
                compiled.entry_simd,
                module,
                mipmapped,
                invocation,
                scope,
                None,
            ),
            Mode::Group { size } => run(
                compiled.entry,
                None,
                module,
                mipmapped,
                invocation,
                scope,
                Some(size),
            ),
            Mode::Scan => {
                let init = compiled.init.expect("a scan compiles its init");
                run_scan(compiled.entry, init, module, mipmapped, invocation, scope)
            }
            Mode::Reduce => {
                let merge = compiled.merge.expect("a reduction compiles its merge");
                run_reduce(
                    compiled.entry,
                    compiled.entry_simd,
                    merge,
                    module,
                    mipmapped,
                    invocation,
                    scope,
                )
            }
            Mode::Prefix { combine } => run_prefix(
                compiled.entry,
                compiled.entry_simd,
                module,
                mipmapped,
                invocation,
                scope,
                combine,
            ),
            Mode::Scatter { base, combine } => run_scatter(
                compiled.entry,
                compiled.entry_simd,
                module,
                mipmapped,
                invocation,
                scope,
                base as usize,
                combine,
            ),
        }
    }

    fn execute_native(
        &self,
        op: NativeOp,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        execute_native_op(op, invocation, scope)
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
impl Backend for NativeJitBackend {
    fn name(&self) -> &'static str {
        "jit"
    }

    fn repeats_exactly(&self) -> bool {
        true
    }

    fn prepare(&self, _module: &Validated) -> Result<Box<dyn Prepared>, String> {
        Err("first-party native JIT is unavailable on this architecture".into())
    }

    fn execute(
        &self,
        _prepared: &dyn Prepared,
        _module: &Validated,
        _invocation: &Invocation,
        _scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        Err(ExecutionError::Device(
            "first-party native JIT is unavailable on this architecture".into(),
        ))
    }

    fn execute_native(
        &self,
        op: NativeOp,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        execute_native_op(op, invocation, scope)
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn structural_key(module: &entelechy_ir::Module) -> (u64, entelechy_ir::Module, Vec<u32>) {
    fn strip_fn(function: &entelechy_ir::Function) -> entelechy_ir::Function {
        entelechy_ir::Function {
            name: String::new(),
            args: function.args.clone(),
            body: function.body.clone(),
            results: function.results.clone(),
            bindings: Vec::new(),
        }
    }
    fn collect_consts(body: &[entelechy_ir::Instruction], out: &mut Vec<u32>) {
        for inst in body {
            if let entelechy_ir::Op::Const(value) = &inst.op {
                value.push_words(out);
            }
            for block in inst.op.blocks() {
                collect_consts(&block.body, out);
            }
        }
    }
    let key = entelechy_ir::Module {
        manifest: entelechy_ir::Manifest {
            id: entelechy_ir::KernelId::new("k.k", 1).expect("canonical id"),
            mode: module.manifest.mode,
            requires: entelechy_abi::Capabilities::default(),
            inputs: module
                .manifest
                .inputs
                .iter()
                .map(|p| entelechy_ir::Port {
                    name: String::new(),
                    ty: p.ty.clone(),
                })
                .collect(),
            params: module
                .manifest
                .params
                .iter()
                .map(|p| entelechy_ir::Param {
                    name: String::new(),
                    ty: p.ty,
                    default: entelechy_abi::Value::Int(0),
                })
                .collect(),
            outputs: module
                .manifest
                .outputs
                .iter()
                .map(|p| entelechy_ir::Port {
                    name: String::new(),
                    ty: p.ty.clone(),
                })
                .collect(),
            memories: Vec::new(),
            budget: module.manifest.budget,
        },
        structs: module
            .structs
            .iter()
            .map(|def| entelechy_ir::StructDef {
                name: String::new(),
                fields: def
                    .fields
                    .iter()
                    .map(|f| entelechy_ir::Field {
                        name: String::new(),
                        ty: f.ty,
                    })
                    .collect(),
                element: def.element,
            })
            .collect(),
        functions: module.functions.iter().map(strip_fn).collect(),
        entry: strip_fn(&module.entry),
        merge: module.merge.as_ref().map(strip_fn),
        init: module.init.as_ref().map(strip_fn),
    };
    let mut consts = Vec::new();
    for func in key
        .functions
        .iter()
        .chain(std::iter::once(&key.entry))
        .chain(key.merge.as_ref())
        .chain(key.init.as_ref())
    {
        collect_consts(&func.body, &mut consts);
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::mem::discriminant(&key.manifest.mode).hash(&mut hasher);
    key.manifest.budget.hash(&mut hasher);
    key.manifest.inputs.len().hash(&mut hasher);
    key.manifest.outputs.len().hash(&mut hasher);
    key.manifest.params.len().hash(&mut hasher);
    key.structs.len().hash(&mut hasher);
    key.functions.len().hash(&mut hasher);
    key.entry.body.len().hash(&mut hasher);
    for inst in &key.entry.body {
        std::mem::discriminant(&inst.op).hash(&mut hasher);
    }
    consts.hash(&mut hasher);
    (hasher.finish(), key, consts)
}

/// First-party ahead-of-time native object compiler (`Mach-O 64` / `ELF64` / `COFF`).
///
/// Compiles `modules` for `target_triple` (or the host architecture when `None`)
/// through the native AArch64 NEON or x86-64 AVX2/SSE4.1 pipeline and packages
/// all unique Kernels into a single linkable relocatable object file exporting
/// [`crate::aot::AOT_REGISTRY_SYMBOL`].
#[cfg(all(not(target_arch = "wasm32"), feature = "aot-compile"))]
pub(crate) fn compile_aot_object(
    modules: &[&Validated],
    target_triple: Option<&str>,
) -> Result<crate::aot::AotObject, String> {
    use std::collections::HashSet;

    let target = object::parse_aot_target(target_triple)?;
    let x64_target = if target.host_native && cfg!(target_arch = "x86_64") {
        x86_64::asm::X64Target::host()
    } else {
        x86_64::asm::X64Target::portable(target.win64)
    };

    let compile_one = |m: &Validated| -> Result<object::RawNativeCode, String> {
        match target.arch {
            object::NativeArch::Aarch64 => aarch64::compile::compile_module_raw(m, true),
            object::NativeArch::X86_64 => x86_64::compile::compile_module_raw(m, x64_target, true),
        }
    };

    let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut compiled_mods: Vec<object::AotModuleInput> = Vec::new();
    let mut simd_kernels = 0usize;
    let mut scalar_kernels = 0usize;
    let mut elided_checks = 0usize;
    let mut const_match_tables = 0usize;

    for module in modules {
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
                    Ok(validated) if frame::bound(&validated) <= frame::MAX_FRAME_BYTES => {
                        cpu_opt = validated;
                        (&cpu_opt, Some(&laned))
                    }
                    _ => (&laned, None),
                }
            } else {
                (&laned, None)
            };

        let mut built = match compile_one(primary) {
            Ok(c) => c,
            Err(err) => {
                if let Some(cons) = conservative {
                    compile_one(cons).map_err(|e| format!("{}: {e}", module.manifest.id))?
                } else {
                    return Err(format!("{}: {err}", module.manifest.id));
                }
            }
        };

        // Mirror Tier-1 conservative SIMD rescue when aggressive inlining caused
        // SIMD frame bloat.
        if built.entry_simd_off.is_none()
            && built.simd_outgrown
            && let Some(cons) = conservative
            && let Ok(retry) = compile_one(cons)
            && retry.entry_simd_off.is_some()
        {
            built = retry;
        }

        if built.entry_simd_off.is_some() {
            simd_kernels += 1;
        } else {
            scalar_kernels += 1;
        }
        elided_checks += built.elided_checks;
        const_match_tables += built.const_match_tables;

        compiled_mods.push(object::AotModuleInput { hash, code: built });
    }

    let bytes = object::emit_object_file(&target, &compiled_mods)?;
    Ok(crate::aot::AotObject {
        bytes,
        target: target.triple,
        kernels: compiled_mods.len(),
        simd_kernels,
        scalar_kernels,
        elided_checks,
        const_match_tables,
    })
}

#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    any(target_arch = "aarch64", target_arch = "x86_64"),
    any(target_os = "macos", target_os = "linux", target_os = "windows")
))]
mod tests {
    use super::*;
    use entelechy_abi::Domain;
    use entelechy_rules::ArithmeticError;

    fn valid(source: &str) -> Validated {
        entelechy_compiler::compile(source).expect("valid kernel")
    }

    #[test]
    fn structurally_identical_modules_share_compiled_code_until_dropped() {
        let jit = NativeJitBackend::new().expect("native jit");
        let a = valid(
            "kernel alpha.one@1 {
                requires { field.read; field.write; }
                input src_a: Rows<Float>;
                param gain_a: Float = 1.0;
                output out_a: Rows<Float>;
                struct PairA { lo: Float; hi: Float; }
                fn mix_a(p: PairA, k: Float) -> Float { return p.lo * k + p.hi; }
                compute {
                    let v = sample(src_a);
                    return mix_a(PairA { lo: v, hi: 2.5 }, gain_a);
                }
            }",
        );
        let b = valid(
            "kernel beta.two@7 {
                requires { field.read; field.write; }
                input src_b: Rows<Float>;
                param gain_b: Float = 99.0;
                output out_b: Rows<Float>;
                struct PairB { first: Float; second: Float; }
                fn blend_b(q: PairB, scale: Float) -> Float { return q.first * scale + q.second; }
                compute {
                    let x = sample(src_b);
                    return blend_b(PairB { first: x, second: 2.5 }, gain_b);
                }
            }",
        );

        let prep_a = jit.prepare(&a).expect("prepare a");
        let prep_b = jit.prepare(&b).expect("prepare b");
        jit.finish(prep_a.as_ref());
        jit.finish(prep_b.as_ref());

        let slot_a = prep_a
            .as_any()
            .downcast_ref::<PreparedNative>()
            .and_then(|p| p.compiled.get())
            .expect("built a")
            .clone();
        let slot_b = prep_b
            .as_any()
            .downcast_ref::<PreparedNative>()
            .and_then(|p| p.compiled.get())
            .expect("built b")
            .clone();
        assert!(Arc::ptr_eq(&slot_a, &slot_b));

        let weak = Arc::downgrade(&slot_a);
        drop(slot_a);
        drop(slot_b);
        drop(prep_a);
        assert_eq!(weak.strong_count(), 1);
        drop(prep_b);
        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn precomputed_mipmapped_inputs_match_lod_and_grad_reads_only() {
        let jit = NativeJitBackend::new().expect("native jit");
        let module = valid(
            "kernel test.mips_mask@1 {
                requires { field.read; field.write; }
                input plain_at: Grid<Float>;
                input repeat_2: Grid<Float>;
                input with_lod: Grid<Float>;
                input with_grad: Grid<Float>;
                output out: Grid<Float>;
                fn sample_lod(uv: Vec2) -> Float {
                    return at_linear(with_lod, uv, 1.0);
                }
                compute {
                    let c = coord();
                    let a = at(plain_at, c);
                    let b = at_repeat(repeat_2, c);
                    let d = sample_lod(c);
                    let e = at_repeat(with_grad, c, vec2(1.0, 0.0), vec2(0.0, 1.0));
                    return a + b + d + e;
                }
            }",
        );
        let prep = jit.prepare(&module).expect("prepare");
        let native = prep
            .as_any()
            .downcast_ref::<PreparedNative>()
            .expect("native prepared");
        assert_eq!(
            native.mipmapped_inputs.as_ref(),
            &[false, false, true, true]
        );
    }

    #[test]
    fn simd_trap_replay_reports_exact_failing_lane() {
        let jit = NativeJitBackend::new().expect("native jit");
        let module = valid(
            "kernel test.simd_trap@1 {
                requires { field.write; }
                output out: Grid<Int>;
                compute {
                    let c = coord();
                    let ix = int(c.x);
                    let iy = int(c.y);
                    // Trigger overflow specifically at lane 1 of quad x=12..15 on row y=2.
                    let big = if ix == 13 && iy == 2 { 2147483647 } else { 10 };
                    return big + 1;
                }
            }",
        );
        let jit_prep = jit.prepare(&module).expect("jit prepare");
        let domain = Domain::Grid(32, 8);
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let mut host = entelechy_abi::Host::new(1 << 20);
        let inv = Invocation {
            inputs: vec![],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain,
        };
        let j_err = {
            let mut scope = Scope::new(&mut host, all_caps);
            jit.execute(jit_prep.as_ref(), &module, &inv, &mut scope)
                .expect_err("jit must fail")
        };
        let c_err = {
            let mut scope = Scope::new(&mut host, all_caps);
            entelechy_cpu::CpuBackend
                .execute(&module, &inv, &mut scope)
                .expect_err("cpu must fail")
        };
        assert_eq!(j_err, c_err);
        assert_eq!(
            j_err,
            ExecutionError::Arithmetic {
                x: 13,
                y: 2,
                error: ArithmeticError::Overflow
            }
        );
    }

    #[test]
    fn non_uniform_key_and_button_queries_stay_lane_accurate() {
        let jit = NativeJitBackend::new().expect("native jit");
        let module = valid(
            "kernel test.non_uniform_input@1 {
                requires { field.write; input.read; }
                output out: Grid<Int>;
                compute {
                    let ix = int(coord().x);
                    let k = if key(ix) { 10 } else { 0 };
                    let b = if button(ix) { 1 } else { 0 };
                    return k + b;
                }
            }",
        );
        let jit_prep = jit.prepare(&module).expect("jit prepare");
        let domain = Domain::Grid(16, 2);
        let mut ctx = entelechy_abi::Context::default();
        ctx.input.set_key(1, true);
        ctx.input.set_key(7, true);
        ctx.input.set_key(13, true);
        ctx.input.set_button(0, true);
        ctx.input.set_button(2, true);
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let mut host = entelechy_abi::Host::new(1 << 20);
        let inv = Invocation {
            inputs: vec![],
            params: vec![],
            context: ctx,
            domain,
        };
        let j_out = {
            let mut scope = Scope::new(&mut host, all_caps);
            jit.execute(jit_prep.as_ref(), &module, &inv, &mut scope)
                .expect("jit run")[0]
        };
        let c_out = {
            let mut scope = Scope::new(&mut host, all_caps);
            entelechy_cpu::CpuBackend
                .execute(&module, &inv, &mut scope)
                .expect("cpu run")[0]
        };
        assert_eq!(
            host.data(j_out).expect("j").storage(),
            host.data(c_out).expect("c").storage()
        );
    }
}
