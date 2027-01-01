#![warn(missing_docs)]
//! JIT backend.
//!
//! Compiles a [`Validated`] module's functions with Cranelift on first
//! need (or when [`Backend::finish`] asks) and runs them on as many threads
//! as pay off. The contract is the CPU interpreter's, bit for bit: word
//! layout, integer checks, reads through the scope's gate, and libm. Native
//! operations run on the wrapped CPU backend.
//!
//! When Entelechy is itself WebAssembly, the code is WebAssembly (`wasm`),
//! loaded into Entelechy's function table; a table index stands for a
//! function pointer.

#[cfg(target_arch = "wasm32")]
#[path = "native/analysis.rs"]
#[allow(dead_code)]
mod analysis;
#[cfg(not(target_arch = "wasm32"))]
pub mod aot;
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
mod codegen;
mod failure;
#[cfg(any(target_arch = "wasm32", feature = "cranelift", feature = "native"))]
mod frame;
#[cfg(any(target_arch = "wasm32", feature = "cranelift", feature = "native"))]
mod layout;
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub mod native;
mod pool;
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
mod simd;
#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "cranelift", feature = "native")
))]
mod tier2;
#[cfg(target_arch = "wasm32")]
mod wasm;

#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use std::any::Any;
use std::collections::HashMap;
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use std::sync::{Arc, OnceLock, Weak};

#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
use cranelift_codegen::isa::TargetIsa;
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
use cranelift_codegen::settings::{self, Configurable};
use entelechy_abi::{Domain, Handle, Invocation, Scope};
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use entelechy_ir::Mode;
use entelechy_ir::{Combine, Validated};
use entelechy_rules::NativeOp;
use entelechy_rules::{ArithmeticError, CompileNote, ExecutionError};
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use entelechy_rules::{Backend, Prepared, check_invocation};

/// One input as the compiled code sees it: its memory and its extent.
#[repr(C)]
pub struct View {
    /// The memory as kept, packed where the Field keeps scalars narrow.
    words: *const u32,
    width: u32,
    height: u32,
    depth: u32,
    /// Precomputed element count (`width * height * depth`).
    count: u32,
    /// The Kernel's words per element.
    stride: u32,
    /// Bytes an element takes in memory: `stride * 4` when it is wide.
    bytes: u32,
    /// Words of memory behind `words`.
    len: usize,
    /// The layout, when it keeps scalars narrow; null when the memory
    /// holds the Kernel's words. What the helpers widen and narrow by.
    schema: *const entelechy_abi::Schema,
    /// For a memory, the pages its writes have changed; null for an input.
    changed: *mut Changed,
    /// Pre-sized dirty-page bitset (`1` bit per `PAGE_WORDS` storage words)
    /// for inline wide & narrow `Op::Put`; null for read-only inputs.
    changed_bits: *mut u64,
    /// Heap-allocated cached mipmap pyramid (`Box<MipPyramid>` inside the
    /// Host's `FieldData`, stable even when `Host::slots` reallocates); null
    /// when this input needs no mipmaps or is a mutable scan memory.
    pyramid: *const entelechy_abi::MipPyramid,
    /// Logical extent shape (0 = Rows, 1 = Grid, 2 = Volume).
    shape: u32,
}

/// The pages of a memory a scan's writes changed, and whether those are
/// all of them: a write into a memory kept narrow is not followed word by
/// word, and makes the memory's change unknown.
struct Changed {
    pages: entelechy_abi::Pages,
    /// Flat bitset updated directly by inline wide `Op::Put` and drained into
    /// `pages` once at the end of `run_scan`.
    page_bits: Vec<u64>,
    known: bool,
}

/// What the compiled entry reads besides its arguments: inputs,
/// parameters as words, context, output domain, and the failure slot.
#[repr(C)]
pub struct Ctx {
    views: *const View,
    params: *const u32,
    /// The clock whole (`clock()`); `time` is it rounded (`time()`).
    clock: f64,
    time: f32,
    rate: f32,
    /// The samples the sound device holds (`queued()`), at most `i32::MAX`.
    queued: u32,
    pointer: [f32; 2],
    wheel: [f32; 2],
    /// A pad's axis pairs: the left stick, the right, the triggers.
    sticks: [[f32; 2]; 3],
    /// How many pads are connected.
    pads: u32,
    window: [f32; 2],
    scale: f32,
    buttons: u32,
    keys: [u32; 8],
    /// The characters typed since the last evaluation, 0 after the last.
    typed: [u32; entelechy_abi::TYPED],
    width: u32,
    height: u32,
    depth: u32,
    /// Zero, or the first failure code (see `failure`).
    error: u32,
    /// Loop iterations the running element has run, when the module
    /// counts them.
    work: u32,
    /// The element's count at its last look; blocks up to it are
    /// already the run's.
    looked: u32,
    /// The run's count of blocks, which the element adds a block to at
    /// a time, and the most it may reach ([`entelechy_rules::Run`]).
    run_blocks: *const std::sync::atomic::AtomicU32,
    run_limit: u32,
    /// The partial blocks of this thread's finished elements, summed and
    /// held back from the run's total.
    left: u64,
    /// The failing element's `x`, written by a map's entry as it leaves
    /// its run, the caller holding the other coordinates; a group's entry
    /// writes the failing element's linear index.
    error_at: u32,
    /// Where a scatter's `emit` keeps its pairs, each after its element;
    /// null where nothing emits.
    emitted: *mut Pieces,
    /// The run's hold against the Host's room, covering emitted pairs.
    held: *const entelechy_rules::Held,
    /// Per-thread 16-byte-aligned scratch buffer for WebAssembly compiled code.
    #[cfg(target_arch = "wasm32")]
    scratch: *mut u8,
}

/// A map entry's native signature: the context, a run's first element
/// (`x`, and the shared `y`, `z`), its length, and where its output
/// words go, element after element. The entry walks the run itself.
type Entry = unsafe extern "C" fn(*mut Ctx, u32, u32, u32, u32, *mut u32);
/// A 4-wide SPMD SIMD map entry: returns the count of elements completed
/// (multiple of 4, <= `count`), stopping before storing if any active lane
/// traps so scalar replay reports the exact failing coordinate.
type SimdEntry = unsafe extern "C" fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32;
/// A scan entry's: the context, the step's index, the carried words,
/// and where the next carried words go.
type ScanEntry = unsafe extern "C" fn(*mut Ctx, u32, *const u32, *mut u32);
/// A scan's `init`: the context and where the first carried words go.
type Init = unsafe extern "C" fn(*mut Ctx, *mut u32);
/// A reduction's `merge`: the context, the two values' words, and where
/// the merged words go.
type Merge = unsafe extern "C" fn(*mut Ctx, *const u32, *const u32, *mut u32);

/// Shared compiled code keyed by nameless structural IR so repeated fused
/// groups, sibling graph nodes, and Tier-2 specialized variants compile once
/// and share one hot L1i instruction footprint while any version holds them.
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
type SharedSlot = OnceLock<Result<Arc<Compiled>, String>>;
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
type CodeEntry = (entelechy_ir::Module, Vec<u32>, Weak<SharedSlot>);
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
pub(crate) type CodeMemo = Mutex<HashMap<u64, Vec<CodeEntry>>>;

/// Bounded per-backend compilation diagnostic ledger keyed by `(kernel_id, tier)`.
pub(crate) type NoteLog = Mutex<HashMap<(String, String), CompileNote>>;

/// Kernel-agnostic compilation summary stored on [`Compiled`] so structurally
/// deduplicated modules in [`CodeMemo`] stamp accurate notes per Kernel id.
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
#[derive(Clone, Debug)]
pub(crate) struct CompileReport {
    pub(crate) path_suffix: &'static str,
    pub(crate) loss: Option<String>,
    pub(crate) pass: String,
    pub(crate) reason: String,
    pub(crate) elided_checks: usize,
    pub(crate) const_match_tables: usize,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
pub(crate) fn record_compile_note(
    notes: &NoteLog,
    kernel_id: &str,
    tier: &str,
    report: &CompileReport,
) {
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
            path: format!("{tier}.{}", report.path_suffix),
            loss: report.loss.clone(),
            pass: report.pass.clone(),
            reason: report.reason.clone(),
            elided_checks: report.elided_checks,
            const_match_tables: report.const_match_tables,
        },
    );
}

/// The JIT backend: a target ISA to compile for, and a weak table of live
/// compiled code shared across structurally identical modules.
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
pub struct JitBackend {
    #[cfg(not(target_arch = "wasm32"))]
    isa: Arc<dyn TargetIsa>,
    memo: Arc<CodeMemo>,
    notes: Arc<NoteLog>,
}

#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
impl std::fmt::Debug for JitBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JitBackend({})", self.target())
    }
}

#[cfg(target_arch = "wasm32")]
impl JitBackend {
    /// Opens the backend where the host loads WebAssembly.
    pub fn new() -> Result<Self, String> {
        if cfg!(feature = "wasm-host") {
            Ok(Self {
                memo: Arc::default(),
                notes: Arc::default(),
            })
        } else {
            Err("the JIT makes code the host loads, and this build has no such host".into())
        }
    }

    /// The target the code is compiled for, for diagnostics.
    pub fn target(&self) -> String {
        "wasm32".into()
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
impl JitBackend {
    /// Opens the backend for this machine.
    pub fn new() -> Result<Self, String> {
        let mut flags = settings::builder();
        flags
            .set("opt_level", "speed")
            .map_err(|error| error.to_string())?;
        // Frames past one 4 KiB guard page touch each page inline as they
        // open, matching Windows stack growth without an external helper.
        flags
            .set("enable_probestack", "true")
            .map_err(|error| error.to_string())?;
        flags
            .set("probestack_strategy", "inline")
            .map_err(|error| error.to_string())?;
        let isa = cranelift_native::builder()
            .map_err(|error| error.to_string())?
            .finish(settings::Flags::new(flags))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            isa,
            memo: Arc::default(),
            notes: Arc::default(),
        })
    }

    /// The target the code is compiled for, for diagnostics.
    pub fn target(&self) -> String {
        self.isa.triple().to_string()
    }
}

/// A module's compiled code. Its function pointers are valid while the
/// JIT module lives, which is as long as the Kernel version.
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
pub(crate) struct Compiled {
    module: Option<cranelift_jit::JITModule>,
    entry: usize,
    entry_simd: Option<usize>,
    /// A scan's `init`.
    init: Option<usize>,
    /// A reduction's `merge`.
    merge: Option<usize>,
    /// Structured compilation diagnostic report (`--jit-notes` / `status`).
    pub(crate) report: CompileReport,
}

// The module is read-only after `prepare`; its code is called from any
// thread.
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
unsafe impl Send for Compiled {}
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
unsafe impl Sync for Compiled {}

#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
impl Drop for Compiled {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // The runtime drops prepared code after its last executing
            // thread lets go.
            unsafe { module.free_memory() };
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
impl Compiled {
    fn simd_entry(&self) -> Option<usize> {
        self.entry_simd
    }
}

#[cfg(target_arch = "wasm32")]
impl Compiled {
    fn simd_entry(&self) -> Option<usize> {
        self.entry_simd
    }
}

#[cfg(target_arch = "wasm32")]
use wasm::Compiled;

/// Emits position-independent WebAssembly bytes for an accounted [`Validated`]
/// module (`entelechy_ir::account`), linked against this WebAssembly build's
/// helper table indices.
#[cfg(target_arch = "wasm32")]
pub fn wasm_bytes(module: &Validated) -> Result<Vec<u8>, String> {
    let laned = entelechy_ir::lanes(module).map_err(|error| error.to_string())?;
    check_ports(&laned)?;
    if let Some(reason) = frame::refusal(&laned, None) {
        return Err(reason);
    }
    wasm::bytes(&laned)
}

/// Checks that every narrow port keeps its scalars in one encoding.
fn check_ports(module: &Validated) -> Result<(), String> {
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if port.ty.schema.uniform_encoding().is_none() && !port.ty.schema.is_wide() {
            return Err(format!(
                "`{}` keeps its scalars in more than one encoding ({}); a port keeps them one way",
                port.name, port.ty.schema
            ));
        }
    }
    Ok(())
}

/// Compiles an already-optimized `module` to native code and verifies its
/// measured stack frames. When 4-wide SIMD fails strictly due to `Outgrown`
/// (frame size or NEON register-spill bloat) and a conservative un-inlined
/// `fallback` module is available, retries once conservatively to rescue SIMD.
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
pub(crate) fn compile_raw(
    module: &Validated,
    conservative: Option<&Validated>,
    isa: Arc<dyn TargetIsa>,
) -> Result<Compiled, String> {
    let code = codegen::compile(module, isa.clone())?;
    let refused = frame::refusal(module, code.frames.as_ref());
    if let Some(reason) = refused {
        drop(code);
        return Err(reason);
    }

    // Adaptive outgrown retry: if aggressive inlining bloated the
    // 4-wide SIMD frame past budget, try the un-inlined conservative module
    // once before conceding to scalar.
    let mut final_code = code;
    let mut rescued_reason: Option<String> = None;
    let mut retry_note: Option<String> = None;
    if final_code.entry_simd.is_none()
        && final_code.simd_outcome.outgrown
        && let Some(cons) = conservative
        && let Ok(retry) = codegen::compile(cons, isa)
    {
        if retry.entry_simd.is_some() && frame::refusal(cons, retry.frames.as_ref()).is_none() {
            rescued_reason = Some(format!(
                "rescued 4-wide SIMD via conservative un-inlined retry after: {}",
                final_code.simd_outcome.reason
            ));
            final_code = retry;
        } else {
            retry_note = Some(format!(
                "{} (conservative retry also remained scalar: {})",
                final_code.simd_outcome.reason, retry.simd_outcome.reason
            ));
        }
    }

    let report = if let Some(rescued) = rescued_reason {
        CompileReport {
            path_suffix: "simd_4wide",
            loss: Some("simd_outgrown_retry".to_owned()),
            pass: "simd.budget".to_owned(),
            reason: rescued,
            elided_checks: final_code.elided_checks,
            const_match_tables: final_code.const_match_tables,
        }
    } else {
        CompileReport {
            path_suffix: if final_code.entry_simd.is_some() {
                "simd_4wide"
            } else {
                "scalar"
            },
            loss: final_code.simd_outcome.loss.map(str::to_owned),
            pass: final_code.simd_outcome.pass.to_owned(),
            reason: retry_note.unwrap_or_else(|| final_code.simd_outcome.reason.clone()),
            elided_checks: final_code.elided_checks,
            const_match_tables: final_code.const_match_tables,
        }
    };

    Ok(Compiled {
        module: Some(final_code.module),
        entry: final_code.entry,
        entry_simd: final_code.entry_simd,
        init: final_code.init,
        merge: final_code.merge,
        report,
    })
}

/// Compiles an already-optimized Tier-2 module through the shared structural
/// `CodeMemo` so identical specialized sibling nodes share one executable image.
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
pub(crate) fn compile_memoized(
    memo: &CodeMemo,
    module: &Validated,
    conservative: Option<&Validated>,
    isa: &Arc<dyn TargetIsa>,
) -> Result<Arc<Compiled>, String> {
    let (hash, key, consts) = structural_key(module);
    let slot = {
        let mut map = memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bucket = map.entry(hash).or_default();
        bucket.retain(|(_, _, weak)| weak.strong_count() > 0);
        if let Some(found) = bucket.iter().find_map(|(seen_key, seen_consts, weak)| {
            (seen_key == &key && seen_consts == &consts)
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
    };
    let result =
        slot.get_or_init(|| compile_raw(module, conservative, Arc::clone(isa)).map(Arc::new));
    match result {
        Ok(compiled) => Ok(Arc::clone(compiled)),
        Err(error) => Err(error.clone()),
    }
}

/// Tier-1 compiler entry: flattens helper functions with CPU-oriented
/// inlining limits when safe, then emits native + 4-wide SIMD code (with
/// conservative `Outgrown` retry when aggressive inlining bloats SIMD spills).
#[cfg(all(not(target_arch = "wasm32"), feature = "cranelift"))]
fn compile_checked(module: &Validated, isa: Arc<dyn TargetIsa>) -> Result<Compiled, String> {
    let cpu_module;
    let (target, conservative) =
        if !module.functions.is_empty() && !matches!(module.manifest.mode, Mode::Group { .. }) {
            let opt = entelechy_ir::optimize_for_cpu((**module).clone());
            match entelechy_ir::validate(opt) {
                Ok(validated) if frame::bound(&validated) <= frame::MAX_FRAME_BYTES => {
                    cpu_module = validated;
                    (&cpu_module, Some(module))
                }
                _ => (module, None),
            }
        } else {
            (module, None)
        };
    compile_raw(target, conservative, isa)
}

/// Strips diagnostic names and defaults that machine-code generation never
/// reads, so structurally identical modules compare equal.
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
fn nameless(module: &entelechy_ir::Module) -> entelechy_ir::Module {
    fn strip_fn(function: &entelechy_ir::Function) -> entelechy_ir::Function {
        entelechy_ir::Function {
            name: String::new(),
            args: function.args.clone(),
            body: function.body.clone(),
            results: function.results.clone(),
            bindings: Vec::new(),
        }
    }
    entelechy_ir::Module {
        manifest: entelechy_ir::Manifest {
            id: entelechy_ir::KernelId::new("k.k", 1).expect("canonical id"),
            mode: module.manifest.mode,
            requires: entelechy_abi::Capabilities::default(),
            inputs: module
                .manifest
                .inputs
                .iter()
                .map(|port| entelechy_ir::Port {
                    name: String::new(),
                    ty: port.ty.clone(),
                })
                .collect(),
            params: module
                .manifest
                .params
                .iter()
                .map(|param| entelechy_ir::Param {
                    name: String::new(),
                    ty: param.ty,
                    default: entelechy_abi::Value::Int(0),
                })
                .collect(),
            outputs: module
                .manifest
                .outputs
                .iter()
                .map(|port| entelechy_ir::Port {
                    name: String::new(),
                    ty: port.ty.clone(),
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
                    .map(|field| entelechy_ir::Field {
                        name: String::new(),
                        ty: field.ty,
                    })
                    .collect(),
                element: def.element,
            })
            .collect(),
        functions: module.functions.iter().map(strip_fn).collect(),
        entry: strip_fn(&module.entry),
        merge: module.merge.as_ref().map(strip_fn),
        init: module.init.as_ref().map(strip_fn),
    }
}

/// Raw bit words of every constant in `module` (keeping `-0.0` distinct from
/// `+0.0`) and a structural hash for bucket lookup.
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
fn structural_key(module: &entelechy_ir::Module) -> (u64, entelechy_ir::Module, Vec<u32>) {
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
    let key = nameless(module);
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

/// A prepared module, compiled on first run or when [`Backend::finish`]
/// asks, and kept from then on. Hot `Mode::Map` kernels also track parameter
/// stability and asynchronously upgrade to a Tier-2 specialized + E-Graph +
/// 4-wide SIMD build.
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
struct Lazy {
    #[cfg(not(target_arch = "wasm32"))]
    kernel_id: String,
    #[cfg(not(target_arch = "wasm32"))]
    isa: Arc<dyn TargetIsa>,
    memo: Arc<CodeMemo>,
    #[cfg(not(target_arch = "wasm32"))]
    notes: Arc<NoteLog>,
    module: Mutex<Option<Validated>>,
    /// Retained validated IR for `Mode::Map` kernels so background Tier-2 can
    /// specialize on newly stable live parameters at any time.
    #[cfg(not(target_arch = "wasm32"))]
    source: Option<Arc<Validated>>,
    #[cfg(not(target_arch = "wasm32"))]
    tier2: Arc<tier2::Tier2State<Compiled>>,
    /// Per-input-port flag indicating whether the module samples that input
    /// with explicit `lod` or `grad`, precomputed once in [`Backend::prepare`]
    /// so `shared()` never rescans the IR per invocation.
    mipmapped_inputs: Box<[bool]>,
    compiled: OnceLock<Arc<SharedSlot>>,
}

#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
impl Lazy {
    fn is_built(&self) -> bool {
        let tier1 = self.compiled.get().is_some_and(|slot| slot.get().is_some());
        #[cfg(not(target_arch = "wasm32"))]
        {
            tier1 || self.tier2.has_published()
        }
        #[cfg(target_arch = "wasm32")]
        {
            tier1
        }
    }

    fn select_for_map(
        &self,
        params: &[entelechy_abi::Value],
        elements: usize,
    ) -> Result<Arc<Compiled>, ExecutionError> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(source) = &self.source {
            let isa = Arc::clone(&self.isa);
            let memo = Arc::clone(&self.memo);
            let notes = Arc::clone(&self.notes);
            let kernel_id = self.kernel_id.clone();
            if let Some(upgraded) = self.tier2.lookup_or_schedule(
                source,
                params,
                elements,
                move |current, conservative| {
                    let compiled = compile_memoized(&memo, current, conservative, &isa).ok()?;
                    record_compile_note(&notes, &kernel_id, "tier2", &compiled.report);
                    Some(compiled)
                },
            ) {
                return Ok(upgraded);
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (params, elements);
        self.built_arc()
    }

    fn built_arc(&self) -> Result<Arc<Compiled>, ExecutionError> {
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
            let (hash, key, consts) = structural_key(&module);
            let slot = {
                let mut map = self
                    .memo
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let bucket = map.entry(hash).or_default();
                bucket.retain(|(_, _, weak)| weak.strong_count() > 0);
                if let Some(found) = bucket.iter().find_map(|(seen_key, seen_consts, weak)| {
                    (seen_key == &key && seen_consts == &consts)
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
            };
            let _ = slot.get_or_init(|| {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    compile_checked(&module, self.isa.clone()).map(Arc::new)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    wasm::compile(&module).map(Arc::new)
                }
            });
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(Ok(compiled)) = slot.get() {
                record_compile_note(&self.notes, &self.kernel_id, "tier1", &compiled.report);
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

    fn built(&self) -> Result<&Compiled, ExecutionError> {
        let _ = self.built_arc()?;
        match self.compiled.get().and_then(|s| s.get()) {
            Some(Ok(compiled)) => Ok(compiled.as_ref()),
            Some(Err(error)) => Err(ExecutionError::Device(error.clone())),
            None => Err(ExecutionError::Device(
                "kernel was left unbuilt by a failed build".into(),
            )),
        }
    }
}

#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
impl Prepared for Lazy {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
impl Backend for JitBackend {
    fn name(&self) -> &'static str {
        "jit"
    }

    /// Work is split by count alone and joined in order: the same words
    /// each run.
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

    /// A module whose estimated frames fit is taken unseen; one whose
    /// estimate passes the bound is compiled, and its frames as compiled
    /// decide.
    #[cfg(not(target_arch = "wasm32"))]
    fn declines(&self, module: &Validated) -> Option<String> {
        if matches!(module.manifest.mode, Mode::Group { .. }) {
            let Ok(laned) = entelechy_ir::lanes(module) else {
                return None;
            };
            if frame::bound(&laned) <= frame::MAX_FRAME_BYTES {
                return None;
            }
            return compile_checked(&laned, self.isa.clone()).err();
        }
        if frame::bound(module) <= frame::MAX_FRAME_BYTES {
            return None;
        }
        compile_checked(module, self.isa.clone()).err()
    }

    #[cfg(target_arch = "wasm32")]
    fn declines(&self, module: &Validated) -> Option<String> {
        if matches!(module.manifest.mode, Mode::Group { .. }) {
            let Ok(laned) = entelechy_ir::lanes(module) else {
                return None;
            };
            return frame::refusal(&laned, None);
        }
        frame::refusal(module, None)
    }

    /// Validates `module`'s lanes and frame bound; machine code is compiled
    /// when [`Backend::finish`] or the first run needs it, unless the
    /// estimated frame bound requires measuring the compiled frames up front.
    #[cfg(not(target_arch = "wasm32"))]
    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        // A group's entry runs its lanes ([`entelechy_ir::lanes`]).
        let laned = entelechy_ir::lanes(module).map_err(|error| error.to_string())?;
        check_ports(&laned)?;
        let kernel_id = laned.manifest.id.to_string();
        let mipmapped_inputs = collect_mipmapped_inputs(&laned);
        let source = (laned.manifest.mode == Mode::Map).then(|| Arc::new(laned.clone()));
        let tier2 = Arc::new(tier2::Tier2State::new());
        if frame::bound(&laned) > frame::MAX_FRAME_BYTES {
            let compiled = compile_checked(&laned, self.isa.clone())?;
            record_compile_note(&self.notes, &kernel_id, "tier1", &compiled.report);
            let slot = Arc::new(OnceLock::new());
            let _ = slot.set(Ok(Arc::new(compiled)));
            let cell = OnceLock::new();
            let _ = cell.set(slot);
            return Ok(Box::new(Lazy {
                kernel_id,
                isa: self.isa.clone(),
                memo: Arc::clone(&self.memo),
                notes: Arc::clone(&self.notes),
                module: Mutex::new(None),
                source,
                tier2,
                mipmapped_inputs,
                compiled: cell,
            }));
        }
        Ok(Box::new(Lazy {
            kernel_id,
            isa: self.isa.clone(),
            memo: Arc::clone(&self.memo),
            notes: Arc::clone(&self.notes),
            module: Mutex::new(Some(laned)),
            source,
            tier2,
            mipmapped_inputs,
            compiled: OnceLock::new(),
        }))
    }

    #[cfg(target_arch = "wasm32")]
    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        let laned = entelechy_ir::lanes(module).map_err(|error| error.to_string())?;
        check_ports(&laned)?;
        if let Some(reason) = frame::refusal(&laned, None) {
            return Err(reason);
        }
        let mipmapped_inputs = collect_mipmapped_inputs(&laned);
        let lazy = Lazy {
            memo: Arc::clone(&self.memo),
            module: Mutex::new(Some(laned)),
            mipmapped_inputs,
            compiled: OnceLock::new(),
        };
        if wasm::aot_only() {
            lazy.built().map_err(|error| error.to_string())?;
        }
        Ok(Box::new(lazy))
    }

    /// Compiles `prepared`'s code, if it is not yet compiled.
    fn finish(&self, prepared: &dyn Prepared) {
        if let Some(lazy) = prepared.as_any().downcast_ref::<Lazy>() {
            let _ = lazy.built();
        }
    }

    /// Whether `prepared`'s code is compiled, or failed to be.
    fn finished(&self, prepared: &dyn Prepared) -> bool {
        prepared
            .as_any()
            .downcast_ref::<Lazy>()
            .is_none_or(Lazy::is_built)
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let Some(lazy) = prepared.as_any().downcast_ref::<Lazy>() else {
            return Err(ExecutionError::Device(
                "kernel was prepared by a different backend".into(),
            ));
        };
        let mipmapped = &lazy.mipmapped_inputs;
        check_invocation(module, invocation, scope)?;
        if module.manifest.mode == Mode::Map {
            let compiled = lazy.select_for_map(&invocation.params, invocation.domain.count())?;
            return run(
                compiled.entry,
                compiled.simd_entry(),
                #[cfg(target_arch = "wasm32")]
                compiled.scratch_bytes,
                module,
                mipmapped,
                invocation,
                scope,
                None,
            );
        }
        let compiled = lazy.built()?;
        match module.manifest.mode {
            Mode::Group { size } => run(
                compiled.entry,
                None,
                #[cfg(target_arch = "wasm32")]
                compiled.scratch_bytes,
                module,
                mipmapped,
                invocation,
                scope,
                Some(size),
            ),
            Mode::Map => unreachable!("handled above"),
            Mode::Scan => {
                let init = compiled.init.expect("a scan compiles its init");
                run_scan(
                    compiled.entry,
                    init,
                    #[cfg(target_arch = "wasm32")]
                    compiled.scratch_bytes,
                    module,
                    mipmapped,
                    invocation,
                    scope,
                )
            }
            Mode::Reduce => {
                let merge = compiled.merge.expect("a reduction compiles its merge");
                run_reduce(
                    compiled.entry,
                    merge,
                    #[cfg(target_arch = "wasm32")]
                    compiled.scratch_bytes,
                    module,
                    mipmapped,
                    invocation,
                    scope,
                )
            }
            Mode::Prefix { combine } => run_prefix(
                compiled.entry,
                #[cfg(target_arch = "wasm32")]
                compiled.scratch_bytes,
                module,
                mipmapped,
                invocation,
                scope,
                combine,
            ),
            Mode::Scatter { base, combine } => run_scatter(
                compiled.entry,
                #[cfg(target_arch = "wasm32")]
                compiled.scratch_bytes,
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

/// Executes a Host-provided native operation (`native.rasterize`, `native.trace`,
/// `native.cover`, `native.veil`), shared by both [`JitBackend`] and [`aot::AotBackend`].
pub(crate) fn execute_native_op(
    op: NativeOp,
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    match op {
        NativeOp::Rasterize => entelechy_rules::raster::rasterize(invocation, scope),
        NativeOp::RasterizeCutout => entelechy_rules::raster::rasterize_cutout(invocation, scope),
        NativeOp::Cover => entelechy_rules::raster::cover(invocation, scope),
        NativeOp::RasterizeCanvas => entelechy_rules::raster::rasterize_canvas(invocation, scope),
        NativeOp::RasterizeCutoutCanvas => {
            entelechy_rules::raster::rasterize_cutout_canvas(invocation, scope)
        }
        NativeOp::Trace => entelechy_rules::trace::trace(invocation, scope),
        NativeOp::TraceInstances => entelechy_rules::trace::trace_instances(invocation, scope),
        NativeOp::Veil => entelechy_rules::veil::veil(invocation, scope),
        NativeOp::VeilTextured => entelechy_rules::veil::veil_textured(invocation, scope),
    }
}

/// Read-only data the threads' contexts point into, and the context
/// they start from. The vectors live here to outlive the run and are
/// read through the context's pointers.
#[allow(dead_code)]
struct Shared {
    views: Vec<View>,
    params: Vec<u32>,
    /// The memories' working copies and what the run changed of them, by
    /// input index; views point here. Boxed so a view's pointer stays good.
    #[allow(clippy::type_complexity)]
    memories: Vec<(usize, Vec<u32>, Box<Changed>)>,
    /// The layouts of the inputs kept narrow; the views point at them. The
    /// vector holds room for every input from the start, so it never moves
    /// what it holds.
    schemas: Vec<entelechy_abi::Schema>,
    template: Ctx,
    /// The loop iterations an element may run, for naming a failure.
    budget: u32,
    /// The run's total; boxed so the contexts' pointer to it stays good.
    run: Box<entelechy_rules::Run>,
    /// The run's hold beyond its Fields against the Host's room; boxed
    /// for the same reason.
    held: Box<entelechy_rules::Held>,
    /// Per-thread mutable scratch size required by WebAssembly compiled code.
    #[cfg(target_arch = "wasm32")]
    scratch_bytes: usize,
}

// The views point into the scope's Fields, borrowed for the run, and the
// params are this run's; both are read-only.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// Precomputes which input ports `module` samples with explicit `lod` or
/// `grad`, so `shared()` checks each input in O(1) without walking the IR.
fn collect_mipmapped_inputs(module: &Validated) -> Box<[bool]> {
    let mut flags = vec![false; module.manifest.inputs.len()];
    if flags.is_empty() {
        return flags.into_boxed_slice();
    }
    fn walk(body: &[entelechy_ir::Instruction], flags: &mut [bool]) {
        for instr in body {
            if let entelechy_ir::Op::AtFiltered {
                input,
                lod: Some(_),
                ..
            }
            | entelechy_ir::Op::AtFiltered {
                input,
                grad: Some(_),
                ..
            } = instr.op
                && let Some(slot) = flags.get_mut(input as usize)
            {
                *slot = true;
            }
            for block in instr.op.blocks() {
                walk(&block.body, flags);
            }
        }
    }
    for func in module
        .functions
        .iter()
        .chain([&module.entry])
        .chain(module.merge.iter())
        .chain(module.init.iter())
    {
        walk(&func.body, &mut flags);
    }
    flags.into_boxed_slice()
}

/// The inputs' views and their context for a run over `domain`. Named
/// memories get working copies the views point at, so steps read their
/// own writes and the inputs stay intact.
fn shared(
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    domain: Domain,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
) -> Result<Shared, ExecutionError> {
    let mut views = Vec::with_capacity(invocation.inputs.len());
    let mut memories = Vec::new();
    let narrow_count = invocation
        .inputs
        .iter()
        .filter(|h| !scope.schema(**h).map_or(true, |s| s.is_wide()))
        .count();
    let mut schemas = Vec::with_capacity(narrow_count);
    for (index, handle) in invocation.inputs.iter().enumerate() {
        let port = &module.manifest.inputs[index];
        let extent = scope.size(*handle)?;
        let layout = scope.schema(*handle)?;
        let stride = layout.value_words() as u32;
        let bytes = layout.element_bytes() as u32;
        let (words, len, changed, changed_bits, pyramid) =
            if module.manifest.memories.contains(&port.name) {
                // A working copy the steps write: the bound Field stays as it is.
                let mut copy = scope.working(*handle)?;
                let len = copy.len();
                let pointer = copy.as_mut_ptr();
                let num_pages = len.div_ceil(entelechy_abi::PAGE_WORDS);
                let page_bits = vec![0u64; num_pages.div_ceil(64)];
                let mut changed = Box::new(Changed {
                    pages: entelechy_abi::Pages::new(),
                    page_bits,
                    known: true,
                });
                let changed_bits = if !changed.page_bits.is_empty() {
                    changed.page_bits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let changed_at: *mut Changed = &mut *changed;
                memories.push((index, copy, changed));
                (
                    pointer.cast_const(),
                    len,
                    changed_at,
                    changed_bits,
                    std::ptr::null(),
                )
            } else {
                let pyramid_ptr = if mipmapped_inputs.get(index).copied().unwrap_or(false) {
                    scope
                        .field_data(*handle)?
                        .mip_pyramid()
                        .map_or(std::ptr::null(), |p| p as *const entelechy_abi::MipPyramid)
                } else {
                    std::ptr::null()
                };
                let words = scope.storage(*handle)?;
                (
                    words.as_ptr(),
                    words.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    pyramid_ptr,
                )
            };
        let shape = match extent.shape() {
            entelechy_abi::Shape::Rows => 0,
            entelechy_abi::Shape::Grid => 1,
            entelechy_abi::Shape::Volume => 2,
        };
        // The vector has room for every input: what it holds stays put.
        let schema = if layout.is_wide() {
            std::ptr::null()
        } else {
            schemas.push(layout);
            let pointer: *const entelechy_abi::Schema = schemas.last().expect("just pushed");
            pointer
        };
        let width = extent.width();
        let height = extent.height();
        let depth = extent.depth();
        views.push(View {
            words,
            width,
            height,
            depth,
            count: width.wrapping_mul(height).wrapping_mul(depth),
            stride,
            bytes,
            len,
            schema,
            changed,
            changed_bits,
            pyramid,
            shape,
        });
    }
    let mut params: Vec<u32> = Vec::new();
    for value in &invocation.params {
        value.push_words(&mut params);
    }
    let input = &invocation.context.input;
    let run = Box::new(entelechy_rules::Run::new(scope.work()));
    let held = Box::new(entelechy_rules::Held::new(scope.room()));
    // The vectors' heap buffers stay put when the vectors move into `Shared`.
    let template = Ctx {
        views: views.as_ptr(),
        params: params.as_ptr(),
        clock: invocation.context.time,
        time: invocation.context.float_time(),
        rate: invocation.context.rate,
        queued: invocation.context.queued.min(i32::MAX as u32),
        pointer: input.pointer,
        wheel: input.wheel,
        sticks: input.sticks,
        pads: input.pads,
        window: invocation.context.window,
        scale: invocation.context.scale,
        buttons: input.button_bits(),
        keys: input.key_words(),
        typed: input.typed_words(),
        width: domain.width(),
        height: domain.height(),
        depth: domain.depth(),
        error: 0,
        work: 0,
        looked: 0,
        run_blocks: run.blocks(),
        run_limit: run.limit(),
        left: 0,
        error_at: 0,
        emitted: std::ptr::null_mut(),
        held: &*held,
        #[cfg(target_arch = "wasm32")]
        scratch: std::ptr::null_mut(),
    };
    Ok(Shared {
        views,
        params,
        memories,
        schemas,
        template,
        budget: module.manifest.budget,
        run,
        held,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    })
}

/// Runs the entry over every element of `domain` and returns `stride`
/// words per element, in element order (rows of every layer in turn).
fn compute(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
) -> Result<Vec<u32>, ExecutionError> {
    let mut results = vec![0u32; domain.count() * stride];
    compute_map_into(entry, entry_simd, shared, domain, stride, &mut results)?;
    Ok(results)
}

/// The same, with a scatter's emitted pairs as [`Emitted`] runs, in
/// order.
fn compute_emitting(
    entry: Entry,
    shared: &Shared,
    domain: Domain,
    stride: usize,
) -> Result<(Vec<u32>, Vec<Emitted>), ExecutionError> {
    let mut results = vec![0u32; domain.count() * stride];
    let emitted = compute_into(entry, None, shared, domain, stride, &mut results)?;
    Ok((results, emitted))
}

/// A run of elements' first element, the element after its last, and
/// the pairs its elements emitted, each after the element it came from.
type Emitted = (usize, usize, Pieces);

/// Records of words kept in blocks of a bounded size, each record whole
/// in one block: what a scatter's elements emit, however many, kept
/// without being copied as it grows or held in one piece.
#[derive(Default)]
struct Pieces {
    blocks: Vec<Vec<u32>>,
    words: usize,
}

impl Pieces {
    /// The words a block is made for.
    const BLOCK: usize = 1 << 16;

    /// Keeps a record: `first`, then `rest`.
    fn push(&mut self, first: u32, rest: &[u32]) {
        let n = rest.len() + 1;
        if self
            .blocks
            .last()
            .is_none_or(|block| block.capacity() - block.len() < n)
        {
            self.blocks.push(Vec::with_capacity(Self::BLOCK.max(n)));
        }
        let block = self.blocks.last_mut().expect("a block with room");
        block.push(first);
        block.extend_from_slice(rest);
        self.words += n;
    }

    /// The words kept.
    fn len(&self) -> usize {
        self.words
    }

    /// The records in order, each `n` words.
    fn records(&self, n: usize) -> impl Iterator<Item = &[u32]> {
        self.blocks
            .iter()
            .flat_map(move |block| block.chunks_exact(n))
    }
}

/// A context for a thread's run, from the run's template: nothing failed,
/// nothing counted, nothing emitted.
fn fresh(t: &Ctx) -> Ctx {
    Ctx {
        views: t.views,
        params: t.params,
        clock: t.clock,
        time: t.time,
        rate: t.rate,
        queued: t.queued,
        pointer: t.pointer,
        wheel: t.wheel,
        sticks: t.sticks,
        pads: t.pads,
        window: t.window,
        scale: t.scale,
        buttons: t.buttons,
        keys: t.keys,
        typed: t.typed,
        width: t.width,
        height: t.height,
        depth: t.depth,
        error: 0,
        work: 0,
        looked: 0,
        run_blocks: t.run_blocks,
        run_limit: t.run_limit,
        left: 0,
        error_at: 0,
        emitted: std::ptr::null_mut(),
        held: t.held,
        #[cfg(target_arch = "wasm32")]
        scratch: std::ptr::null_mut(),
    }
}

/// Allocates a thread-local 16-byte-aligned scratch buffer and binds it to
/// `ctx.scratch` for the duration of a worker's execution on WebAssembly.
#[cfg(target_arch = "wasm32")]
fn bind_wasm_scratch(ctx: &mut Ctx, bytes: usize) -> Vec<u128> {
    let mut buf = vec![0u128; bytes.div_ceil(16).max(1)];
    ctx.scratch = buf.as_mut_ptr().cast::<u8>();
    buf
}

/// The place of element `element` in `domain`, `x` fastest; past the end
/// the place whose linear index is that element.
fn place(element: usize, domain: Domain) -> (u32, u32, u32) {
    let width = (domain.width() as usize).max(1);
    let height = (domain.height() as usize).max(1);
    let row = element / width;
    (
        (element % width) as u32,
        (row % height) as u32,
        (row / height) as u32,
    )
}

/// A group Kernel's elements into `results`, `strides` words an output,
/// a group of `size` at a time, its entry running the group's lanes
/// ([`entelechy_ir::lanes`]) and giving each output's array of lanes. A
/// group past the domain's end runs whole; its lanes past the end write
/// nothing. A failure names the element the entry wrote.
fn compute_group_into(
    entry: Entry,
    shared: &Shared,
    domain: Domain,
    strides: &[usize],
    size: usize,
    results: &mut [u32],
) -> Result<(), ExecutionError> {
    let stride: usize = strides.iter().sum();
    let count = domain.count();
    let groups = count.div_ceil(size);
    let threads = pool::jit_workers(count, 512);
    let per_thread = groups.div_ceil(threads).max(1);
    let run_groups = |first: usize, chunk: &mut [u32]| -> Result<(), ExecutionError> {
        let mut ctx = fresh(&shared.template);
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let mut lanes = vec![0u32; size * stride.max(1)];
        let group_words = size * stride.max(1);
        for (offset, at) in (0..chunk.len()).step_by(group_words).enumerate() {
            let (x, y, z) = place((first + offset) * size, domain);
            // The entry writes each output's array of lanes at `lanes`,
            // reads the inputs through the views, and writes nothing else.
            unsafe { entry(&mut ctx, x, y, z, 1, lanes.as_mut_ptr()) };
            if ctx.error != 0 {
                let (x, y, z) = place(ctx.error_at as usize, domain);
                return Err(failure::failure(
                    ctx.error,
                    x,
                    z * domain.height() + y,
                    shared,
                ));
            }
            lay_lanes(&lanes, strides, size, &mut chunk[at..]);
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
        }
        hand_left(&mut ctx, shared, 1)
    };
    let chunk_len = per_thread * size * stride.max(1);
    if threads == 1 || stride == 0 {
        return run_groups(0, results);
    }
    let outcomes: Vec<Result<(), ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_groups(index * per_thread, chunk)
        });
    outcomes.into_iter().collect()
}

/// A group's outputs, each its array of lanes one after another in
/// `lanes`, laid element after element into `out`, as far as it reaches.
fn lay_lanes(lanes: &[u32], strides: &[usize], size: usize, out: &mut [u32]) {
    let stride: usize = strides.iter().sum();
    if let [_] = strides {
        let n = out.len().min(lanes.len());
        out[..n].copy_from_slice(&lanes[..n]);
        return;
    }
    let mut base = 0;
    let mut within = 0;
    for words in strides {
        for lane in 0..size {
            let to = lane * stride + within;
            if to + words > out.len() {
                break;
            }
            let from = base + lane * words;
            out[to..to + words].copy_from_slice(&lanes[from..from + words]);
        }
        base += size * words;
        within += words;
    }
}

/// Fast zero-alloc map execution into caller-owned output words with L1-cache-
/// aware 2D strip tiling and 4-wide SPMD SIMD dispatch.
fn compute_map_into(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
    results: &mut [u32],
) -> Result<(), ExecutionError> {
    let width = domain.width() as usize;
    let height = domain.height();
    let rows = height as usize * domain.depth() as usize;
    let element_count = width * rows;
    let threads = pool::jit_workers(element_count, 512);
    let run_elements = |first: usize, chunk: &mut [u32]| -> Result<(), ExecutionError> {
        let mut ctx = fresh(&shared.template);
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let elements = chunk.len() / stride.max(1);
        let mut done = 0usize;
        while done < elements {
            let element = first + done;
            let x = (element % width.max(1)) as u32;
            let row = (element / width.max(1)) as u32;
            let (y, z) = (row % height, row / height);
            let run = (width.max(1) - x as usize).min(elements - done);
            let mut simd_done = 0usize;
            if let Some(simd_fn) = entry_simd
                && run >= 4
            {
                simd_done = unsafe {
                    simd_fn(
                        &mut ctx,
                        x,
                        y,
                        z,
                        run as u32,
                        chunk[done * stride.max(1)..].as_mut_ptr(),
                    )
                } as usize;
            }
            if simd_done < run {
                unsafe {
                    entry(
                        &mut ctx,
                        x + simd_done as u32,
                        y,
                        z,
                        (run - simd_done) as u32,
                        chunk[(done + simd_done) * stride.max(1)..].as_mut_ptr(),
                    )
                };
                if ctx.error != 0 {
                    return Err(failure::failure(
                        ctx.error,
                        ctx.error_at,
                        z * height + y,
                        shared,
                    ));
                }
            }
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
            done += run;
        }
        hand_left(&mut ctx, shared, 1)
    };
    if threads == 1 || stride == 0 {
        return run_elements(0, results);
    }
    // Target ~48 KiB per 2D horizontal strip tile (rounded up to whole rows)
    // so 3-row stencil windows stay L1D-warm with clean row alignment and no
    // tiny uneven tail strips.
    let target_l1_elems = (48 * 1024) / (stride * 4).max(4);
    let min_tasks = (threads * 4).min(element_count.div_ceil(256)).max(threads);
    let mut per_task = element_count
        .div_ceil(min_tasks)
        .min(target_l1_elems.max(256))
        .max(1);
    if width > 0 && rows > 1 && per_task >= width {
        per_task = per_task.div_ceil(width) * width;
    } else {
        per_task = per_task.next_multiple_of(4);
    }
    let chunk_len = per_task * stride;
    let outcomes: Vec<Result<(), ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_elements(index * per_task, chunk)
        });
    outcomes.into_iter().collect()
}

/// The same, into words the caller owns, such as a new Field's.
fn compute_into(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
    results: &mut [u32],
) -> Result<Vec<Emitted>, ExecutionError> {
    let width = domain.width() as usize;
    let height = domain.height();
    let rows = height as usize * domain.depth() as usize;
    let element_count = width * rows;
    // Split by elements using the resident work-stealing pool with fine-grained
    // chunks so uneven workloads (raymarching sky vs geometry) balance evenly.
    let threads = pool::jit_workers(element_count, 512);
    // One call per run of elements sharing a row.
    let run_elements = |first: usize, chunk: &mut [u32]| -> Result<Emitted, ExecutionError> {
        let mut ctx = fresh(&shared.template);
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let mut emitted = Pieces::default();
        ctx.emitted = &mut emitted;
        let elements = chunk.len() / stride.max(1);
        let mut done = 0usize;
        while done < elements {
            let element = first + done;
            let x = (element % width.max(1)) as u32;
            let row = (element / width.max(1)) as u32;
            let (y, z) = (row % height, row / height);
            let run = (width.max(1) - x as usize).min(elements - done);
            let mut simd_done = 0usize;
            if let Some(simd_fn) = entry_simd
                && run >= 4
            {
                simd_done = unsafe {
                    simd_fn(
                        &mut ctx,
                        x,
                        y,
                        z,
                        run as u32,
                        chunk[done * stride.max(1)..].as_mut_ptr(),
                    )
                } as usize;
            }
            if simd_done < run {
                // The entry writes exactly `stride` words an element at
                // `out`, element after element, reads the inputs through the
                // views, and writes nothing else.
                unsafe {
                    entry(
                        &mut ctx,
                        x + simd_done as u32,
                        y,
                        z,
                        (run - simd_done) as u32,
                        chunk[(done + simd_done) * stride.max(1)..].as_mut_ptr(),
                    )
                };
                if ctx.error != 0 {
                    return Err(failure::failure(
                        ctx.error,
                        ctx.error_at,
                        z * height + y,
                        shared,
                    ));
                }
            }
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
            done += run;
        }
        hand_left(&mut ctx, shared, 1)?;
        Ok((first, first + elements, emitted))
    };
    if threads == 1 || stride == 0 {
        return Ok(vec![run_elements(0, results)?]);
    }
    let tasks = (threads * 4).min(element_count.div_ceil(256)).max(threads);
    let mut per_task = element_count.div_ceil(tasks).max(1);
    if width > 0 && rows > 1 && per_task >= width {
        per_task = per_task.div_ceil(width) * width;
    } else {
        per_task = per_task.next_multiple_of(4);
    }
    let chunk_len = per_task * stride;
    let outcomes: Vec<Result<Emitted, ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_elements(index * per_task, chunk)
        });
    outcomes.into_iter().collect()
}

/// A map: the entry over the invocation's domain, its words split into
/// the outputs.
#[allow(clippy::too_many_arguments)]
fn run(
    entry: usize,
    entry_simd: Option<usize>,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    group: Option<u32>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let entry_simd: Option<SimdEntry> =
        entry_simd.map(|addr| unsafe { std::mem::transmute::<usize, SimdEntry>(addr) });
    let domain = invocation.domain;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let strides: Vec<usize> = module
        .manifest
        .outputs
        .iter()
        .map(|port| port.ty.schema.value_words())
        .collect();
    let stride: usize = strides.iter().sum();
    let count = domain.count();
    // A single output is written straight into its Field. The views
    // made earlier stay valid because each Field's words are their own
    // allocation, which creating another Field leaves in place.
    if let [port] = &module.manifest.outputs[..]
        && port.ty.schema.is_wide()
    {
        let handle = scope.create_for_fill(port.ty.schema.clone(), domain)?;
        let outcome = scope
            .storage_mut(handle)
            .map_err(ExecutionError::from)
            .and_then(|words| match group {
                Some(size) => {
                    compute_group_into(entry, &shared, domain, &strides, size as usize, words)
                }
                None => compute_map_into(entry, entry_simd, &shared, domain, stride, words),
            })
            .and_then(|_| shared.run.outcome());
        return match outcome {
            Ok(()) => Ok(vec![handle]),
            Err(error) => {
                let _ = scope.release(handle);
                Err(error)
            }
        };
    }
    entelechy_rules::outputs_fit_words(module, domain, scope)?;
    let results = match group {
        Some(size) => {
            let mut results = vec![0u32; domain.count() * stride];
            compute_group_into(
                entry,
                &shared,
                domain,
                &strides,
                size as usize,
                &mut results,
            )?;
            results
        }
        None => compute(entry, entry_simd, &shared, domain, stride)?,
    };
    shared.run.outcome()?;
    let mut outputs = Vec::with_capacity(module.manifest.outputs.len());
    let mut offset = 0;
    for (port, words) in module.manifest.outputs.iter().zip(&strides) {
        let mut own: Vec<u32> = Vec::with_capacity(count * words);
        for element in 0..count {
            let base = element * stride + offset;
            own.extend_from_slice(&results[base..base + words]);
        }
        offset += words;
        let created = scope
            .create(port.ty.schema.clone(), domain)
            .and_then(|handle| scope.write_values(handle, &own).map(|()| handle));
        match created {
            Ok(handle) => outputs.push(handle),
            Err(error) => {
                for output in outputs {
                    let _ = scope.release(output);
                }
                return Err(error.into());
            }
        }
    }
    Ok(outputs)
}

/// A reduction: the entry over the first input's domain, then a
/// pairwise fold with `merge` in the CPU's fixed tree, so the result is
/// thread-count independent. One `Rows` element.
fn run_reduce(
    entry: usize,
    merge: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let merge: Merge = unsafe { std::mem::transmute::<usize, Merge>(merge) };
    let domain = scope.size(invocation.inputs[0])?;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let count = domain.count();
    if !shared
        .held
        .take(entelechy_rules::held_values(true, count, stride))
    {
        return Err(shared.held.over());
    }
    let mut level = compute(entry, None, &shared, domain, stride)?;
    let mut count = count;
    // The tree is fixed, level by level; a level's pairs are split among
    // workers, and the reported failure is the earliest pair's.
    while count > 1 {
        let pairs = count / 2;
        let mut next = vec![0u32; count.div_ceil(2) * stride];
        let per = pairs.div_ceil(entelechy_rules::workers(pairs)).max(1);
        let merge_run = |first: usize, outs: &mut [u32]| -> Result<(), (usize, ExecutionError)> {
            let mut ctx = Ctx { ..shared.template };
            #[cfg(target_arch = "wasm32")]
            let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
            for (k, out) in outs.chunks_exact_mut(stride).enumerate() {
                let pair = first + k;
                let a = level[2 * pair * stride..].as_ptr();
                let b = level[(2 * pair + 1) * stride..].as_ptr();
                // `merge` reads `stride` words at `a` and `b` and writes
                // `stride` words at `out`.
                ctx.work = 0;
                unsafe { merge(&mut ctx, a, b, out.as_mut_ptr()) };
                if ctx.error != 0 {
                    return Err((pair, failure::failure(ctx.error, 0, 0, &shared)));
                }
                keep_left(&mut ctx, &shared).map_err(|error| (pair, error))?;
            }
            hand_left(&mut ctx, &shared, 1).map_err(|error| (first, error))
        };
        let merged = &mut next[..pairs * stride];
        let reduce_threads = pool::jit_workers(pairs, 512);
        let outcomes: Vec<Result<(), (usize, ExecutionError)>> = if per >= pairs {
            vec![merge_run(0, merged)]
        } else {
            pool::parallel_chunks_mut(merged, per * stride, reduce_threads, |run, outs| {
                merge_run(run * per, outs)
            })
        };
        if let Some((_, error)) = outcomes
            .into_iter()
            .filter_map(Result::err)
            .min_by_key(|(pair, _)| *pair)
        {
            return Err(error);
        }
        if count % 2 == 1 {
            next[pairs * stride..].copy_from_slice(&level[(count - 1) * stride..count * stride]);
        }
        level = next;
        count = count.div_ceil(2);
    }
    shared.run.outcome()?;
    let output = scope.create(port.ty.schema.clone(), Domain::Rows(1))?;
    if let Err(error) = scope.write_values(output, &level) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// A prefix: the entry over every element of the first input, then
/// each element folded with all before it, by the CPU's rule. The rule
/// is associative, so any grouping gives the reference's words.
fn run_prefix(
    entry: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let domain = scope.size(invocation.inputs[0])?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    if !shared
        .held
        .take(entelechy_rules::held_values(false, domain.count(), stride))
    {
        return Err(shared.held.over());
    }
    let mut values = compute(entry, None, &shared, domain, stride)?;
    shared.run.outcome()?;
    drop(shared);
    let scalars = port.ty.schema.scalars();
    // One `Int` an element folds on the words directly, anything else by
    // the CPU's rule; both are the same arithmetic, overflow included.
    let int = |f: fn(i32, i32) -> Option<i32>| {
        move |running: &mut [u32], value: &[u32]| -> Result<(), ArithmeticError> {
            let folded = f(running[0] as i32, value[0] as i32).ok_or(ArithmeticError::Overflow)?;
            running[0] = folded as u32;
            Ok(())
        }
    };
    let folded = match (scalars, combine) {
        ([entelechy_abi::Scalar::Int], Combine::Sum) => {
            fold_prefix(&mut values, stride, int(i32::checked_add))
        }
        ([entelechy_abi::Scalar::Int], Combine::Min) => {
            fold_prefix(&mut values, stride, int(|a, b| Some(a.min(b))))
        }
        ([entelechy_abi::Scalar::Int], Combine::Max) => {
            fold_prefix(&mut values, stride, int(|a, b| Some(a.max(b))))
        }
        _ => fold_prefix(&mut values, stride, |running, value| {
            entelechy_rules::combine_words(combine, scalars, running, value)
        }),
    };
    folded.map_err(|(element, error)| ExecutionError::Arithmetic {
        x: element as u32,
        y: 0,
        error,
    })?;
    let output = scope.create(port.ty.schema.clone(), domain)?;
    if let Err(error) = scope.write_values(output, &values) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// Folds each element of `values` (`stride` words each) with all
/// before it, in place, failing where an in-order walk first fails.
/// In parallel: each run's total, the totals folded into each run's
/// start, then each run walked from its start. A failure in the totals
/// hands the whole to the sequential walk, which names the true one.
fn fold_prefix<E: Send>(
    values: &mut [u32],
    stride: usize,
    combine: impl Fn(&mut [u32], &[u32]) -> Result<(), E> + Sync,
) -> Result<(), (usize, E)> {
    let count = values.len() / stride.max(1);
    let walk = |values: &mut [u32], start: Option<&[u32]>, first: usize| {
        let mut running = match start {
            Some(start) => start.to_vec(),
            None => values[..stride].to_vec(),
        };
        let from = usize::from(start.is_none());
        for (k, value) in values.chunks_exact_mut(stride).enumerate().skip(from) {
            combine(&mut running, value).map_err(|error| (first + k, error))?;
            value.copy_from_slice(&running);
        }
        Ok(())
    };
    let prefix_threads = pool::jit_workers(count, 1024);
    let per = count.div_ceil(prefix_threads).max(1);
    if count <= 1 || per >= count {
        return walk(values, None, 0);
    }
    // Each run's total, from its own first element.
    let totals: Vec<Result<Vec<u32>, E>> =
        pool::parallel_chunks(values, per * stride, prefix_threads, |_, run| {
            let mut total = run[..stride].to_vec();
            for value in run.chunks_exact(stride).skip(1) {
                combine(&mut total, value)?;
            }
            Ok(total)
        });
    // Where each run after the first starts: the totals before it.
    let mut starts: Vec<Vec<u32>> = Vec::with_capacity(totals.len());
    let mut running: Option<Vec<u32>> = None;
    for total in totals {
        let Ok(total) = total else {
            return walk(values, None, 0);
        };
        running = Some(match running {
            None => total,
            Some(mut sum) => {
                if combine(&mut sum, &total).is_err() {
                    return walk(values, None, 0);
                }
                sum
            }
        });
        starts.push(running.clone().expect("set above"));
    }
    let outcomes: Vec<Result<(), (usize, E)>> =
        pool::parallel_chunks_mut(values, per * stride, prefix_threads, |run, slice| {
            let start = run.checked_sub(1).map(|before| &starts[before][..]);
            walk(slice, start, run * per)
        });
    // With the walk's starts, every run folds the walk's words up to its
    // first failure; the earliest is the walk's.
    match outcomes
        .into_iter()
        .filter_map(Result::err)
        .min_by_key(|(element, _)| *element)
    {
        Some(failure) => Err(failure),
        None => Ok(()),
    }
}

/// A scatter: the entry over the first input into address-value pairs,
/// applied to a copy of the target in element order by the CPU's rule.
#[allow(clippy::too_many_arguments)]
fn run_scatter(
    entry: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    base: usize,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let target = entelechy_rules::check_scatter(invocation, scope, base)?;
    let sources = invocation.domain;
    let address = entelechy_rules::address_words(target);
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        sources,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let pair_words = address + stride;
    // Held against the Host's room: the returned pairs (one an element)
    // before the run, emitted pairs as they come, and the parts' copies
    // of landing pairs before sorting.
    if !shared.held.take(sources.count() * pair_words) {
        return Err(shared.held.over());
    }
    let (pairs, runs) = compute_emitting(entry, &shared, sources, pair_words)?;
    shared.run.outcome()?;
    let mut words = scope.values(invocation.inputs[base])?.into_owned();
    let scalars = port.ty.schema.scalars();
    // The target is cut into one part a worker. Each run sorts its pairs
    // in element order (emitted before returned, as the interpreter does)
    // into the part each lands in. Each part takes its pairs run by run,
    // so every target element sees the sequential order and has one
    // writer.
    let count = target.count();
    let pair_count = pairs.len() / pair_words.max(1)
        + runs
            .iter()
            .map(|(_, _, emitted)| emitted.len() / (pair_words + 1))
            .sum::<usize>();
    let parts = entelechy_rules::workers(pair_count).min(count.max(1));
    let span = count.div_ceil(parts).max(1);
    // A record: where the pair lands, the element it came from, the value.
    let record = stride + 2;
    if !shared.held.take(pair_count * record) {
        return Err(shared.held.over());
    }
    // A sum's whole totals, one a target integer, held too.
    let summed = combine == Combine::Sum;
    if summed
        && !shared
            .held
            .take(entelechy_rules::Sums::held_words(scalars, count))
    {
        return Err(shared.held.over());
    }
    drop(shared);
    // Each pair of a run where it lands, in element order (emitted before
    // returned, as the interpreter does): the target element, the source
    // element and the value. A pair landing outside is dropped.
    type Landed<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<(), (usize, ArithmeticError)> + 'a;
    let landed = |(first, end, emitted): &Emitted, put: &mut Landed<'_>| {
        let mut land = |pair: &[u32], index: usize| match entelechy_rules::scatter_index(
            target,
            &pair[..address],
        ) {
            Some(at) => put(at, index, &pair[address..]),
            None => Ok(()),
        };
        let mut kept = emitted.records(pair_words + 1).peekable();
        for index in *first..*end {
            while let Some(emitted) = kept.next_if(|emitted| emitted[0] as usize == index) {
                land(&emitted[1..], index)?;
            }
            land(&pairs[index * pair_words..(index + 1) * pair_words], index)?;
        }
        Ok(())
    };
    // One part takes each run's pairs where they land, the copies of
    // them kept for sorting made only where there are parts to sort for.
    if parts == 1 {
        let outcome = if summed {
            let mut sums = entelechy_rules::Sums::new(scalars, &words);
            runs.iter()
                .try_for_each(|run| {
                    landed(run, &mut |at, _, value| {
                        sums.add(&mut words, at, value);
                        Ok(())
                    })
                })
                .and_then(|()| sums.finish(&mut words))
        } else {
            runs.iter().try_for_each(|run| {
                landed(run, &mut |at, index, value| {
                    entelechy_rules::combine_words(
                        combine,
                        scalars,
                        &mut words[at * stride..(at + 1) * stride],
                        value,
                    )
                    .map_err(|error| (index, error))
                })
            })
        };
        return scattered(scope, port, target, sources, summed, words, outcome.err());
    }
    let sort = |run: &Emitted| -> Vec<Vec<u32>> {
        // Made at their size, a part's share of the run's records.
        let records = (run.1 - run.0 + run.2.len() / (pair_words + 1)) * record;
        let mut buckets: Vec<Vec<u32>> = (0..parts)
            .map(|_| Vec::with_capacity(records.div_ceil(parts)))
            .collect();
        let _ = landed(run, &mut |at, index, value| {
            let bucket = &mut buckets[at / span];
            bucket.push(at as u32);
            bucket.push(index as u32);
            bucket.extend_from_slice(value);
            Ok(())
        });
        buckets
    };
    let sorted: Vec<Vec<Vec<u32>>> = if runs.len() == 1 {
        vec![sort(&runs[0])]
    } else {
        pool::parallel_for(runs.len(), entelechy_rules::cores(), |idx| sort(&runs[idx]))
    };
    let apply = |part: usize, slice: &mut [u32]| -> Result<(), (usize, ArithmeticError)> {
        // A sum is each element's whole total; the failure is the first
        // target element whose total overflows.
        if summed {
            let mut sums = entelechy_rules::Sums::new(scalars, slice);
            for run in &sorted {
                for pair in run[part].chunks_exact(record) {
                    sums.add(slice, pair[0] as usize - part * span, &pair[2..]);
                }
            }
            return sums
                .finish(slice)
                .map_err(|(element, error)| (part * span + element, error));
        }
        for run in &sorted {
            for pair in run[part].chunks_exact(record) {
                let at = pair[0] as usize - part * span;
                entelechy_rules::combine_words(
                    combine,
                    scalars,
                    &mut slice[at * stride..(at + 1) * stride],
                    &pair[2..],
                )
                .map_err(|error| (pair[1] as usize, error))?;
            }
        }
        Ok(())
    };
    let outcomes: Vec<Result<(), (usize, ArithmeticError)>> =
        pool::parallel_chunks_mut(&mut words, span * stride, parts, |part, slice| {
            apply(part, slice)
        });
    // The failure is the one the sequential order meets first: the
    // earliest source element's, or under a sum the target's.
    let failure = outcomes
        .into_iter()
        .filter_map(Result::err)
        .min_by_key(|(index, _)| *index);
    scattered(scope, port, target, sources, summed, words, failure)
}

/// A scatter's end: its first failure in the sequential order, or the
/// target as written, kept as its own words where they are kept whole.
fn scattered(
    scope: &mut Scope<'_>,
    port: &entelechy_ir::Port,
    target: Domain,
    sources: Domain,
    summed: bool,
    words: Vec<u32>,
    failure: Option<(usize, ArithmeticError)>,
) -> Result<Vec<Handle>, ExecutionError> {
    if let Some((index, error)) = failure {
        let width = if summed {
            target.width()
        } else {
            sources.width()
        } as usize;
        return Err(ExecutionError::Arithmetic {
            x: (index % width) as u32,
            y: (index / width) as u32,
            error,
        });
    }
    let schema = port.ty.schema.clone();
    if schema.is_wide() {
        return Ok(vec![scope.adopt_storage(schema, target, words)?]);
    }
    let output = scope.create(schema, target)?;
    if let Err(error) = scope.write_values(output, &words) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// Hands a context's held partial-block work to the run once it is
/// `at_least`; fails once the run is past its total.
fn hand_left(ctx: &mut Ctx, shared: &Shared, at_least: u64) -> Result<(), ExecutionError> {
    if ctx.left < at_least.max(1) {
        return Ok(());
    }
    match shared.run.settle(std::mem::take(&mut ctx.left)) {
        true => Err(shared.run.overrun()),
        false => Ok(()),
    }
}

/// Holds the partial block of a merge, step or `init`, as the map's code
/// does for its elements, and resets the work count.
fn keep_left(ctx: &mut Ctx, shared: &Shared) -> Result<(), ExecutionError> {
    ctx.left += u64::from(ctx.work % entelechy_ir::WORK_BLOCK);
    ctx.work = 0;
    ctx.looked = 0;
    hand_left(ctx, shared, entelechy_rules::Run::LEFT_HANDED)
}

/// Runs a scan on one thread: `init` for the first carried words, then
/// the entry once per element of the first input in order, each step
/// reading the previous result. Returns the output and the memories, in
/// the manifest's order.
fn run_scan(
    entry: usize,
    init: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: ScanEntry = unsafe { std::mem::transmute::<usize, ScanEntry>(entry) };
    let init: Init = unsafe { std::mem::transmute::<usize, Init>(init) };
    let domain = entelechy_rules::check_scan(invocation, scope)?;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let count = domain.count();
    let mut ctx = Ctx { ..shared.template };
    #[cfg(target_arch = "wasm32")]
    let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
    let mut carried = vec![0u32; stride];
    let failure = |ctx: &Ctx, index: u32| -> Result<(), ExecutionError> {
        if ctx.error == 0 {
            return Ok(());
        }
        Err(failure::failure(ctx.error, index, 0, &shared))
    };
    // `init` writes exactly `stride` words; each step reads `stride` words
    // of the carried value and writes `stride` words of the next.
    ctx.work = 0;
    unsafe { init(&mut ctx, carried.as_mut_ptr()) };
    failure(&ctx, 0)?;
    keep_left(&mut ctx, &shared)?;
    let mut words = vec![0u32; count * stride];
    for index in 0..count {
        let out = &mut words[index * stride..(index + 1) * stride];
        ctx.work = 0;
        unsafe { entry(&mut ctx, index as u32, carried.as_ptr(), out.as_mut_ptr()) };
        failure(&ctx, index as u32)?;
        keep_left(&mut ctx, &shared)?;
        carried.copy_from_slice(out);
    }
    hand_left(&mut ctx, &shared, 1)?;
    shared.run.outcome()?;
    let output = scope.create(port.ty.schema.clone(), domain)?;
    if let Err(error) = scope.write_values(output, &words) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    let mut outputs = vec![output];
    // Each memory as the steps left it, given to the Host as made from the
    // bound Field but on the pages they changed, where those are known.
    let Shared { memories, .. } = shared;
    for (input, words, mut changed) in memories {
        if changed.known && !changed.page_bits.is_empty() {
            for (word_idx, &bits) in changed.page_bits.iter().enumerate() {
                let mut b = bits;
                while b != 0 {
                    let tz = b.trailing_zeros() as usize;
                    let page = word_idx * 64 + tz;
                    changed.pages.mark(page * entelechy_abi::PAGE_WORDS);
                    b &= b - 1;
                }
            }
        }
        let port = &module.manifest.inputs[input];
        let base = invocation.inputs[input];
        let schema = port.ty.schema.clone();
        let created = scope.size(base).and_then(|extent| {
            if changed.known {
                scope.adopt_derived(schema, extent, words, base, changed.pages)
            } else {
                scope.adopt_storage(schema, extent, words)
            }
        });
        match created {
            Ok(handle) => outputs.push(handle),
            Err(error) => {
                for output in outputs {
                    let _ = scope.release(output);
                }
                return Err(error.into());
            }
        }
    }
    Ok(outputs)
}

// ---- Helpers the compiled code calls by symbol. Each resolves an
// input's address as the CPU interpreter does. ----

unsafe fn view<'a>(ctx: *const Ctx, input: u32) -> &'a View {
    unsafe { &*(*ctx).views.add(input as usize) }
}

/// Element `index` of a view as the Kernel's words, widened when it is
/// kept narrow.
unsafe fn copy_out(view: &View, index: usize, out: *mut u32) {
    let stride = view.stride as usize;
    if view.schema.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(view.words.add(index * stride), out, stride) };
        return;
    }
    let schema = unsafe { &*view.schema };
    let storage = unsafe { std::slice::from_raw_parts(view.words, view.len) };
    for k in 0..stride {
        unsafe { *out.add(k) = schema.load(storage, index, k) };
    }
}

/// The Kernel's words written as element `index` of a view's memory,
/// narrowed when it is kept narrow.
unsafe fn copy_in(view: &View, index: usize, value: *const u32) {
    let stride = view.stride as usize;
    let words = view.words.cast_mut();
    if view.schema.is_null() {
        // The pages the element spans marked where a word of it changes.
        let at = index * stride;
        let differs = (0..stride).any(|k| unsafe { *words.add(at + k) != *value.add(k) });
        if differs && !view.changed.is_null() {
            unsafe { &mut *view.changed }.pages.mark_words(at, stride);
        }
        unsafe { std::ptr::copy_nonoverlapping(value, words.add(at), stride) };
        return;
    }
    let schema = unsafe { &*view.schema };
    let storage = unsafe { std::slice::from_raw_parts_mut(words, view.len) };
    let elem_bytes = schema.element_bytes();
    let first_word = (index * elem_bytes) / 4;
    let last_word = (index * elem_bytes + elem_bytes.saturating_sub(1)) / 4;
    let span_words = last_word.saturating_sub(first_word) + 1;
    if !view.changed.is_null() && span_words <= 64 && last_word < view.len {
        let mut before = [0u32; 64];
        before[..span_words].copy_from_slice(&storage[first_word..=last_word]);
        for k in 0..stride {
            schema.store(storage, index, k, unsafe { *value.add(k) });
        }
        if storage[first_word..=last_word] != before[..span_words] {
            unsafe { &mut *view.changed }
                .pages
                .mark_words(first_word, span_words);
        }
    } else {
        for k in 0..stride {
            schema.store(storage, index, k, unsafe { *value.add(k) });
        }
        if !view.changed.is_null() && elem_bytes > 0 {
            unsafe { &mut *view.changed }
                .pages
                .mark_words(first_word, span_words);
        }
    }
}

/// `at` on rows: the index clamped into range.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_read_rows(
    ctx: *const Ctx,
    input: u32,
    i: i32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let count = (view.width as usize)
        .saturating_mul(view.height as usize)
        .saturating_mul(view.depth as usize);
    if count == 0 {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, view.stride as usize) };
        out_slice.fill(0);
        return;
    }
    let index = (i.max(0) as usize).min(count - 1);
    unsafe { copy_out(view, index, out) };
}

/// `sample`: this element's coordinates, clamped into the input.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_sample(
    ctx: *const Ctx,
    input: u32,
    x: u32,
    y: u32,
    z: u32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let (cx, cy, cz) = (
        x.min(view.width - 1),
        y.min(view.height - 1),
        z.min(view.depth - 1),
    );
    let index = ((cz * view.height + cy) * view.width + cx) as usize;
    unsafe { copy_out(view, index, out) };
}

/// `at_linear`: the CPU interpreter's blend of the neighboring elements.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_linear(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let axis = |v: f32, limit: u32| -> (usize, usize, f32) {
        let (lower, upper, weight) = entelechy_rules::linear_axis(v, limit);
        (lower as usize, upper as usize, weight)
    };
    let (x0, x1, fx) = axis(x, view.width);
    let (y0, y1, fy) = axis(y, view.height);
    let (z0, z1, fz) = axis(z, view.depth);
    let stride = view.stride as usize;
    let (width, height) = (view.width as usize, view.height as usize);
    // An element of up to 64 words blends on the stack, a wider one on
    // the heap.
    let (mut sums_here, mut sums_heap, mut element_here, mut element_heap);
    let (sums, element): (&mut [f32], &mut [u32]) = if stride <= 64 {
        sums_here = [0.0f32; 64];
        element_here = [0u32; 64];
        (&mut sums_here[..stride], &mut element_here[..stride])
    } else {
        sums_heap = vec![0.0f32; stride];
        element_heap = vec![0u32; stride];
        (&mut sums_heap, &mut element_heap)
    };
    for (corner, weight) in [
        ((x0, y0, z0), (1.0 - fx) * (1.0 - fy) * (1.0 - fz)),
        ((x1, y0, z0), fx * (1.0 - fy) * (1.0 - fz)),
        ((x0, y1, z0), (1.0 - fx) * fy * (1.0 - fz)),
        ((x1, y1, z0), fx * fy * (1.0 - fz)),
        ((x0, y0, z1), (1.0 - fx) * (1.0 - fy) * fz),
        ((x1, y0, z1), fx * (1.0 - fy) * fz),
        ((x0, y1, z1), (1.0 - fx) * fy * fz),
        ((x1, y1, z1), fx * fy * fz),
    ] {
        if weight == 0.0 {
            continue;
        }
        let (cx, cy, cz) = corner;
        let index = (cz * height + cy) * width + cx;
        // Words kept whole are read in place; narrow ones are widened first.
        let words: &[u32] = if view.schema.is_null() {
            unsafe { std::slice::from_raw_parts(view.words.add(index * stride), stride) }
        } else {
            unsafe { copy_out(view, index, element.as_mut_ptr()) };
            element
        };
        for (slot, word) in sums.iter_mut().zip(words) {
            *slot += f32::from_bits(*word) * weight;
        }
    }
    for (k, v) in sums.iter().enumerate() {
        unsafe { *out.add(k) = v.to_bits() };
    }
}

/// `at_linear` (with lod or gradients) and `at_repeat`: shares the Host's exact
/// [`entelechy_abi::mip::sample_filtered`] implementation with the CPU backend.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_filtered(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    flags: u32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let stride = view.stride as usize;
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, stride) };
    let repeat = (flags & 1) != 0;
    let mode = (flags >> 1) & 3;
    let lod = (mode == 1).then_some(a0);
    let grad = (mode == 2).then_some(([a0, a1], [a2, a3]));
    let domain = match view.shape {
        0 => Domain::Rows(view.width),
        1 => Domain::Grid(view.width, view.height),
        _ => Domain::Volume(view.width, view.height, view.depth),
    };
    if mode == 0 {
        let storage = unsafe { std::slice::from_raw_parts(view.words, view.len) };
        if view.schema.is_null() {
            let wide = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; stride]);
            entelechy_abi::mip::sample_mip0_raw(
                &wide,
                storage,
                domain,
                [x, y, z],
                repeat,
                out_slice,
            );
        } else {
            let schema = unsafe { &*view.schema };
            entelechy_abi::mip::sample_mip0_raw(
                schema,
                storage,
                domain,
                [x, y, z],
                repeat,
                out_slice,
            );
        }
        return;
    }
    if !view.pyramid.is_null() {
        let pyramid = unsafe { &*view.pyramid };
        entelechy_abi::mip::sample_pyramid_words(
            pyramid,
            domain.shape(),
            [x, y, z],
            repeat,
            lod,
            grad,
            out_slice,
        );
        return;
    }
    let schema = if view.schema.is_null() {
        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; stride])
    } else {
        unsafe { (*view.schema).clone() }
    };
    let words = unsafe { std::slice::from_raw_parts(view.words, view.len) };
    let Ok(tmp) = entelechy_abi::FieldData::from_storage(schema, domain, words.to_vec()) else {
        out_slice.fill(0);
        return;
    };
    entelechy_abi::mip::sample_filtered(&tmp, [x, y, z], repeat, lod, grad, out_slice);
}

/// Whether a key is held, by code.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_key(ctx: *const Ctx, code: i32) -> i32 {
    if !(0..256).contains(&code) {
        return 0;
    }
    let keys = unsafe { &(*ctx).keys };
    ((keys[(code >> 5) as usize] >> (code & 31)) & 1) as i32
}

/// The character typed at place `k` since the last evaluation, 0 after
/// the last.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_typed(ctx: *const Ctx, k: i32) -> i32 {
    if !(0..entelechy_abi::TYPED as i32).contains(&k) {
        return 0;
    }
    (unsafe { &(*ctx).typed })[k as usize] as i32
}

/// Whether a button is held: 0 left, 1 right, 2 middle of a pointer,
/// then a pad's from 8.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_button(ctx: *const Ctx, code: i32) -> i32 {
    if !(0..entelechy_abi::BUTTONS).contains(&code) {
        return 0;
    }
    let bits = unsafe { (*ctx).buttons };
    ((bits >> code) & 1) as i32
}

/// `emit`: the element's index and the pair's `n` words, kept in the
/// order they come.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_emit(ctx: *mut Ctx, element: u32, pair: *const u32, n: u32) {
    let ctx = unsafe { &mut *ctx };
    if ctx.emitted.is_null() || ctx.error != 0 {
        return;
    }
    // Held with the word naming its element; past the room, the element
    // stops as a failure does.
    if !ctx.held.is_null() && !unsafe { &*ctx.held }.take(n as usize + 1) {
        ctx.error = failure::HELD_OVER;
        return;
    }
    let emitted = unsafe { &mut *ctx.emitted };
    emitted.push(element, unsafe {
        std::slice::from_raw_parts(pair, n as usize)
    });
}

/// `put` into a rows memory: the element's words replaced; an index
/// outside the memory is dropped.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_put_rows(
    ctx: *const Ctx,
    input: u32,
    i: i32,
    value: *const u32,
) {
    let view = unsafe { view(ctx, input) };
    let count = view.width * view.height * view.depth;
    if i < 0 || i as u32 >= count {
        return;
    }
    unsafe { copy_in(view, i as usize, value) };
}

/// `put` into a grid or volume memory: an address outside it (NaN
/// included) is dropped unclamped, as in the interpreter.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_put(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    value: *const u32,
) {
    let view = unsafe { view(ctx, input) };
    let axis =
        |v: f32, limit: u32| -> Option<u32> { (v >= 0.0 && v < limit as f32).then_some(v as u32) };
    let (Some(cx), Some(cy), Some(cz)) = (
        axis(x, view.width),
        axis(y, view.height),
        axis(z, view.depth),
    ) else {
        return;
    };
    let index = ((cz * view.height + cy) * view.width + cx) as usize;
    unsafe { copy_in(view, index, value) };
}

/// The float error flag: the first failure wins.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_fail(ctx: *mut Ctx, code: u32) {
    unsafe {
        if (*ctx).error == 0 {
            (*ctx).error = code;
        }
    }
}

macro_rules! unary_math {
    ($($name:ident => $method:ident),* $(,)?) => {
        $(
            /// Rust's `f32` math, so the JIT rounds as the interpreter does.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub extern "C" fn $name(x: f32) -> f32 {
                x.$method()
            }
        )*
    };
}

unary_math! {
    entelechy_jit_sinf => sin,
    entelechy_jit_cosf => cos,
    entelechy_jit_tanf => tan,
    entelechy_jit_asinf => asin,
    entelechy_jit_acosf => acos,
    entelechy_jit_atanf => atan,
    entelechy_jit_expf => exp,
    entelechy_jit_logf => ln,
    entelechy_jit_exp2f => exp2,
    entelechy_jit_log2f => log2,
    entelechy_jit_sinhf => sinh,
    entelechy_jit_coshf => cosh,
    entelechy_jit_tanhf => tanh,
}

macro_rules! unary_math64 {
    ($($name:ident => $method:ident),* $(,)?) => {
        $(
            /// Rust's `f64` math, so the JIT rounds as the interpreter does.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub extern "C" fn $name(x: f64) -> f64 {
                x.$method()
            }
        )*
    };
}

unary_math64! {
    entelechy_jit_sin => sin,
    entelechy_jit_cos => cos,
    entelechy_jit_tan => tan,
    entelechy_jit_asin => asin,
    entelechy_jit_acos => acos,
    entelechy_jit_atan => atan,
    entelechy_jit_exp => exp,
    entelechy_jit_log => ln,
    entelechy_jit_exp2 => exp2,
    entelechy_jit_log2 => log2,
    entelechy_jit_sinh => sinh,
    entelechy_jit_cosh => cosh,
    entelechy_jit_tanh => tanh,
}

/// `pow` on doubles.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

/// `atan2` on doubles.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `%` on doubles: the remainder, truncated.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmod(a: f64, b: f64) -> f64 {
    a % b
}

/// `pow` on floats.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}

/// `atan2` on floats.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}

/// `%` on floats: the remainder, truncated.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmodf(a: f32, b: f32) -> f32 {
    a % b
}

/// `fma` on floats and doubles: one rounding, as the interpreter's
/// `mul_add`. WebAssembly code calls this.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmaf(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// A half float's bits widened to a float's by the Host's rule.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_half(h: u32) -> u32 {
    entelechy_abi::encoding::f16_to_f32(h)
}

macro_rules! unary_math4 {
    ($($name:ident => $method:ident),* $(,)?) => {
        $(
            /// Direct in-place 4-lane `f32` math matching `entelechy-cpu`
            /// bit-for-bit with one pointer argument and zero tag dispatch.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub unsafe extern "C" fn $name(lanes: *mut f32) {
                let v = unsafe { &mut *(lanes as *mut [f32; 4]) };
                v[0] = v[0].$method();
                v[1] = v[1].$method();
                v[2] = v[2].$method();
                v[3] = v[3].$method();
            }
        )*
    };
}

unary_math4! {
    entelechy_jit_sin4f => sin,
    entelechy_jit_cos4f => cos,
    entelechy_jit_tan4f => tan,
    entelechy_jit_asin4f => asin,
    entelechy_jit_acos4f => acos,
    entelechy_jit_atan4f => atan,
    entelechy_jit_exp4f => exp,
    entelechy_jit_log4f => ln,
    entelechy_jit_exp2_4f => exp2,
    entelechy_jit_log2_4f => log2,
    entelechy_jit_sinh4f => sinh,
    entelechy_jit_cosh4f => cosh,
    entelechy_jit_tanh4f => tanh,
}

/// Direct in-place 4-lane `powf` matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_pow4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    va[0] = va[0].powf(vb[0]);
    va[1] = va[1].powf(vb[1]);
    va[2] = va[2].powf(vb[2]);
    va[3] = va[3].powf(vb[3]);
}

/// Direct in-place 4-lane `atan2f` matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_atan2_4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    va[0] = va[0].atan2(vb[0]);
    va[1] = va[1].atan2(vb[1]);
    va[2] = va[2].atan2(vb[2]);
    va[3] = va[3].atan2(vb[3]);
}

/// Direct in-place 4-lane float remainder matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_fmod4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    va[0] %= vb[0];
    va[1] %= vb[1];
    va[2] %= vb[2];
    va[3] %= vb[3];
}

/// Keeps every `#[unsafe(no_mangle)]` C-ABI helper symbol reachable so linkers
/// (including iOS `-dead_strip` and host binaries loading AOT shared objects)
/// always retain the symbols imported by AOT `.o` files.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn anchor_runtime_helpers() {
    let fns: [*const u8; 53] = [
        entelechy_jit_read_rows as *const u8,
        entelechy_jit_sample as *const u8,
        entelechy_jit_linear as *const u8,
        entelechy_jit_filtered as *const u8,
        entelechy_jit_key as *const u8,
        entelechy_jit_typed as *const u8,
        entelechy_jit_button as *const u8,
        entelechy_jit_put as *const u8,
        entelechy_jit_put_rows as *const u8,
        entelechy_jit_emit as *const u8,
        entelechy_jit_fail as *const u8,
        entelechy_jit_sinf as *const u8,
        entelechy_jit_cosf as *const u8,
        entelechy_jit_tanf as *const u8,
        entelechy_jit_asinf as *const u8,
        entelechy_jit_acosf as *const u8,
        entelechy_jit_atanf as *const u8,
        entelechy_jit_expf as *const u8,
        entelechy_jit_logf as *const u8,
        entelechy_jit_exp2f as *const u8,
        entelechy_jit_log2f as *const u8,
        entelechy_jit_sinhf as *const u8,
        entelechy_jit_coshf as *const u8,
        entelechy_jit_tanhf as *const u8,
        entelechy_jit_powf as *const u8,
        entelechy_jit_atan2f as *const u8,
        entelechy_jit_fmodf as *const u8,
        entelechy_jit_half as *const u8,
        entelechy_jit_sin4f as *const u8,
        entelechy_jit_cos4f as *const u8,
        entelechy_jit_tan4f as *const u8,
        entelechy_jit_asin4f as *const u8,
        entelechy_jit_acos4f as *const u8,
        entelechy_jit_atan4f as *const u8,
        entelechy_jit_exp4f as *const u8,
        entelechy_jit_log4f as *const u8,
        entelechy_jit_exp2_4f as *const u8,
        entelechy_jit_log2_4f as *const u8,
        entelechy_jit_sinh4f as *const u8,
        entelechy_jit_cosh4f as *const u8,
        entelechy_jit_tanh4f as *const u8,
        entelechy_jit_pow4f as *const u8,
        entelechy_jit_atan2_4f as *const u8,
        entelechy_jit_fmod4f as *const u8,
        entelechy_jit_sin as *const u8,
        entelechy_jit_cos as *const u8,
        entelechy_jit_tan as *const u8,
        entelechy_jit_asin as *const u8,
        entelechy_jit_acos as *const u8,
        entelechy_jit_atan as *const u8,
        entelechy_jit_exp as *const u8,
        entelechy_jit_log as *const u8,
        entelechy_jit_pow as *const u8,
    ];
    let fns2: [*const u8; 9] = [
        entelechy_jit_exp2 as *const u8,
        entelechy_jit_log2 as *const u8,
        entelechy_jit_sinh as *const u8,
        entelechy_jit_cosh as *const u8,
        entelechy_jit_tanh as *const u8,
        entelechy_jit_atan2 as *const u8,
        entelechy_jit_fmod as *const u8,
        entelechy_jit_fmaf as *const u8,
        entelechy_jit_fma as *const u8,
    ];
    std::hint::black_box((fns, fns2));
}

/// Resolves a runtime helper function address back to its exported C symbol name
/// for zero-Cranelift native AOT relocations.
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub(crate) fn helper_symbol_name(addr: usize) -> Option<&'static str> {
    static BY_ADDR: std::sync::OnceLock<HashMap<usize, &'static str>> = std::sync::OnceLock::new();
    let map = BY_ADDR.get_or_init(|| {
        symbols()
            .into_iter()
            .map(|(name, ptr)| (ptr as usize, name))
            .collect()
    });
    map.get(&addr).copied()
}

/// The helpers by symbol name, for the JIT and native AOT emitter to import.
#[cfg(any(target_arch = "wasm32", feature = "cranelift", feature = "native"))]
pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (
            "entelechy_jit_read_rows",
            entelechy_jit_read_rows as *const u8,
        ),
        ("entelechy_jit_sample", entelechy_jit_sample as *const u8),
        ("entelechy_jit_linear", entelechy_jit_linear as *const u8),
        (
            "entelechy_jit_filtered",
            entelechy_jit_filtered as *const u8,
        ),
        ("entelechy_jit_key", entelechy_jit_key as *const u8),
        ("entelechy_jit_typed", entelechy_jit_typed as *const u8),
        ("entelechy_jit_button", entelechy_jit_button as *const u8),
        ("entelechy_jit_put", entelechy_jit_put as *const u8),
        (
            "entelechy_jit_put_rows",
            entelechy_jit_put_rows as *const u8,
        ),
        ("entelechy_jit_emit", entelechy_jit_emit as *const u8),
        ("entelechy_jit_fail", entelechy_jit_fail as *const u8),
        ("entelechy_jit_sinf", entelechy_jit_sinf as *const u8),
        ("entelechy_jit_cosf", entelechy_jit_cosf as *const u8),
        ("entelechy_jit_tanf", entelechy_jit_tanf as *const u8),
        ("entelechy_jit_asinf", entelechy_jit_asinf as *const u8),
        ("entelechy_jit_acosf", entelechy_jit_acosf as *const u8),
        ("entelechy_jit_atanf", entelechy_jit_atanf as *const u8),
        ("entelechy_jit_expf", entelechy_jit_expf as *const u8),
        ("entelechy_jit_logf", entelechy_jit_logf as *const u8),
        ("entelechy_jit_exp2f", entelechy_jit_exp2f as *const u8),
        ("entelechy_jit_log2f", entelechy_jit_log2f as *const u8),
        ("entelechy_jit_sinhf", entelechy_jit_sinhf as *const u8),
        ("entelechy_jit_coshf", entelechy_jit_coshf as *const u8),
        ("entelechy_jit_tanhf", entelechy_jit_tanhf as *const u8),
        ("entelechy_jit_powf", entelechy_jit_powf as *const u8),
        ("entelechy_jit_atan2f", entelechy_jit_atan2f as *const u8),
        ("entelechy_jit_fmodf", entelechy_jit_fmodf as *const u8),
        ("entelechy_jit_half", entelechy_jit_half as *const u8),
        ("entelechy_jit_sin4f", entelechy_jit_sin4f as *const u8),
        ("entelechy_jit_cos4f", entelechy_jit_cos4f as *const u8),
        ("entelechy_jit_tan4f", entelechy_jit_tan4f as *const u8),
        ("entelechy_jit_asin4f", entelechy_jit_asin4f as *const u8),
        ("entelechy_jit_acos4f", entelechy_jit_acos4f as *const u8),
        ("entelechy_jit_atan4f", entelechy_jit_atan4f as *const u8),
        ("entelechy_jit_exp4f", entelechy_jit_exp4f as *const u8),
        ("entelechy_jit_log4f", entelechy_jit_log4f as *const u8),
        ("entelechy_jit_exp2_4f", entelechy_jit_exp2_4f as *const u8),
        ("entelechy_jit_log2_4f", entelechy_jit_log2_4f as *const u8),
        ("entelechy_jit_sinh4f", entelechy_jit_sinh4f as *const u8),
        ("entelechy_jit_cosh4f", entelechy_jit_cosh4f as *const u8),
        ("entelechy_jit_tanh4f", entelechy_jit_tanh4f as *const u8),
        ("entelechy_jit_pow4f", entelechy_jit_pow4f as *const u8),
        (
            "entelechy_jit_atan2_4f",
            entelechy_jit_atan2_4f as *const u8,
        ),
        ("entelechy_jit_fmod4f", entelechy_jit_fmod4f as *const u8),
        ("entelechy_jit_sin", entelechy_jit_sin as *const u8),
        ("entelechy_jit_cos", entelechy_jit_cos as *const u8),
        ("entelechy_jit_tan", entelechy_jit_tan as *const u8),
        ("entelechy_jit_asin", entelechy_jit_asin as *const u8),
        ("entelechy_jit_acos", entelechy_jit_acos as *const u8),
        ("entelechy_jit_atan", entelechy_jit_atan as *const u8),
        ("entelechy_jit_exp", entelechy_jit_exp as *const u8),
        ("entelechy_jit_log", entelechy_jit_log as *const u8),
        ("entelechy_jit_exp2", entelechy_jit_exp2 as *const u8),
        ("entelechy_jit_log2", entelechy_jit_log2 as *const u8),
        ("entelechy_jit_sinh", entelechy_jit_sinh as *const u8),
        ("entelechy_jit_cosh", entelechy_jit_cosh as *const u8),
        ("entelechy_jit_tanh", entelechy_jit_tanh as *const u8),
        ("entelechy_jit_pow", entelechy_jit_pow as *const u8),
        ("entelechy_jit_atan2", entelechy_jit_atan2 as *const u8),
        ("entelechy_jit_fmod", entelechy_jit_fmod as *const u8),
        ("entelechy_jit_fmaf", entelechy_jit_fmaf as *const u8),
        ("entelechy_jit_fma", entelechy_jit_fma as *const u8),
    ]
}

/// Byte offsets of the context's fields, for the compiled code's loads.
#[cfg(any(target_arch = "wasm32", feature = "cranelift", feature = "native"))]
pub(crate) mod offsets {
    use super::{Ctx, View};
    pub const VIEWS: i32 = std::mem::offset_of!(Ctx, views) as i32;
    pub const PARAMS: i32 = std::mem::offset_of!(Ctx, params) as i32;
    pub const CLOCK: i32 = std::mem::offset_of!(Ctx, clock) as i32;
    pub const TIME: i32 = std::mem::offset_of!(Ctx, time) as i32;
    pub const RATE: i32 = std::mem::offset_of!(Ctx, rate) as i32;
    pub const QUEUED: i32 = std::mem::offset_of!(Ctx, queued) as i32;
    pub const POINTER: i32 = std::mem::offset_of!(Ctx, pointer) as i32;
    pub const WHEEL: i32 = std::mem::offset_of!(Ctx, wheel) as i32;
    pub const STICKS: i32 = std::mem::offset_of!(Ctx, sticks) as i32;
    pub const PADS: i32 = std::mem::offset_of!(Ctx, pads) as i32;
    pub const WINDOW: i32 = std::mem::offset_of!(Ctx, window) as i32;
    pub const SCALE: i32 = std::mem::offset_of!(Ctx, scale) as i32;
    pub const WIDTH: i32 = std::mem::offset_of!(Ctx, width) as i32;
    pub const HEIGHT: i32 = std::mem::offset_of!(Ctx, height) as i32;
    pub const DEPTH: i32 = std::mem::offset_of!(Ctx, depth) as i32;
    pub const ERROR: i32 = std::mem::offset_of!(Ctx, error) as i32;
    pub const ERROR_AT: i32 = std::mem::offset_of!(Ctx, error_at) as i32;
    pub const WORK: i32 = std::mem::offset_of!(Ctx, work) as i32;
    pub const LOOKED: i32 = std::mem::offset_of!(Ctx, looked) as i32;
    pub const RUN_BLOCKS: i32 = std::mem::offset_of!(Ctx, run_blocks) as i32;
    pub const RUN_LIMIT: i32 = std::mem::offset_of!(Ctx, run_limit) as i32;
    pub const LEFT: i32 = std::mem::offset_of!(Ctx, left) as i32;
    #[cfg(target_arch = "wasm32")]
    pub const SCRATCH: i32 = std::mem::offset_of!(Ctx, scratch) as i32;
    pub const VIEW_SIZE: i64 = std::mem::size_of::<View>() as i64;
    pub const VIEW_WORDS: i32 = std::mem::offset_of!(View, words) as i32;
    pub const VIEW_BYTES: i32 = std::mem::offset_of!(View, bytes) as i32;
    pub const VIEW_WIDTH: i32 = std::mem::offset_of!(View, width) as i32;
    pub const VIEW_HEIGHT: i32 = std::mem::offset_of!(View, height) as i32;
    pub const VIEW_DEPTH: i32 = std::mem::offset_of!(View, depth) as i32;
    pub const VIEW_COUNT: i32 = std::mem::offset_of!(View, count) as i32;
    #[cfg(not(target_arch = "wasm32"))]
    pub const VIEW_CHANGED_BITS: i32 = std::mem::offset_of!(View, changed_bits) as i32;
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "cranelift"))]
mod tests {
    use super::*;

    fn valid(source: &str) -> Validated {
        entelechy_compiler::compile(source).expect("valid kernel")
    }

    #[test]
    fn structurally_identical_modules_share_compiled_code_until_dropped() {
        let jit = JitBackend::new().expect("jit");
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
            .downcast_ref::<Lazy>()
            .and_then(|lazy| lazy.compiled.get())
            .expect("built a")
            .clone();
        let slot_b = prep_b
            .as_any()
            .downcast_ref::<Lazy>()
            .and_then(|lazy| lazy.compiled.get())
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
        let jit = JitBackend::new().expect("jit");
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
        let lazy = prep
            .as_any()
            .downcast_ref::<Lazy>()
            .expect("jit lazy prepared");
        assert_eq!(lazy.mipmapped_inputs.as_ref(), &[false, false, true, true]);
    }

    #[test]
    fn tier2_live_param_specialization_and_dynamic_retarget_match_cpu_bit_for_bit() {
        let jit = JitBackend::new().expect("jit");
        let module = valid(
            "kernel test.tier2_spec@1 {
                requires { field.read; field.write; }
                input src: Grid<Float>;
                param mode: Int = 0;
                param gain: Float = 1.5;
                output out: Grid<Float>;
                compute {
                    let c = coord();
                    let a = sample(src);
                    let r = at(src, c + vec2(1.0, 0.0));
                    let l = at(src, c - vec2(1.0, 0.0));
                    let u = at(src, c + vec2(0.0, 1.0));
                    let d = at(src, c - vec2(0.0, 1.0));
                    return if mode == 0 {
                        (a + r + l + u + d) * (0.2 * gain)
                    } else {
                        (r - l) * gain + (u - d) * (gain * 0.5)
                    };
                }
            }",
        );
        let jit_prep = jit.prepare(&module).expect("jit prepare");
        let domain = Domain::Grid(64, 64);
        let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]);
        let input_vals: Vec<u32> = (0..64 * 64)
            .map(|i| (((i * 17 + 3) % 97) as f32 * 0.01).to_bits())
            .collect();
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();

        let run_both = |mode: i32, gain: f32| -> (Vec<u32>, Vec<u32>) {
            let mut host = entelechy_abi::Host::new(1 << 22);
            let h_in = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        schema.clone(),
                        domain,
                        input_vals.clone(),
                    )
                    .expect("field data"),
                )
                .expect("adopt");
            let inv = Invocation {
                inputs: vec![h_in],
                params: vec![
                    entelechy_abi::Value::Int(mode),
                    entelechy_abi::Value::Float(gain),
                ],
                context: entelechy_abi::Context::default(),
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
            let jw = host.data(j_out).expect("j vals").storage().to_vec();
            let cw = host.data(c_out).expect("c vals").storage().to_vec();
            (jw, cw)
        };

        // Run several frames with stable params so async/sync Tier-2 triggers
        // and specializes, verifying exact bit-for-bit parity throughout.
        for _ in 0..8 {
            let (jw, cw) = run_both(0, 1.5);
            assert_eq!(jw, cw);
        }
        // Poll briefly for background Tier-2 publish in async mode.
        let lazy = jit_prep.as_any().downcast_ref::<Lazy>().expect("lazy");
        for _ in 0..40 {
            if lazy.tier2.has_published() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            tier2::tier2_mode() == tier2::Tier2Mode::Off || lazy.tier2.has_published(),
            "Tier-2 should publish for hot Grid<64,64>"
        );
        let (jw_after, cw_after) = run_both(0, 1.5);
        assert_eq!(jw_after, cw_after);

        // Now change parameters mid-flight (slider drag / mode switch) and
        // verify instant zero-stutter fallback + re-specialization parity.
        for _ in 0..6 {
            let (jw, cw) = run_both(1, 2.25);
            assert_eq!(jw, cw);
        }
        // Switching back to original params hits the cached Tier-2 variant.
        let (jw_back, cw_back) = run_both(0, 1.5);
        assert_eq!(jw_back, cw_back);
    }

    #[test]
    fn simd_4wide_trap_replay_reports_exact_failing_lane() {
        let jit = JitBackend::new().expect("jit");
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
    fn phase5_simd_fast_paths_match_cpu_bit_for_bit() {
        let jit = JitBackend::new().expect("jit");
        // Exercises every Phase 5 fast path together on odd + edge dimensions:
        // - Row-invariant hoisting (y-dependent trig, uniform At from Rows<Float>)
        // - Uniform If, Match, and non-until Loop with uniform bound
        // - Generalized lane-invariant-y Vec4 2D stencil (dynamic offset + OOB + NaN)
        // - 4x4 AoS<->SoA SIMD transpose loads & stores (Vec4 + Vec3 + Vec2)
        // - Row-aligned AtLinear zero-weight corner skipping + contiguous loads
        // - Direct in-place 4-lane transcendentals (exp, sin, cos, pow, atan2, %)
        let module = valid(
            "kernel test.phase5_simd@1 {
                requires { field.read; field.write; }
                input grid4: Grid<Vec4>;
                input state: Rows<Float>;
                param mode: Int = 1;
                param step: Float = 3.0;
                output out4: Grid<Vec4>;
                output out3: Grid<Vec3>;
                fn row_gain(y: Float, s: Float) -> Float {
                    return sin(y * 0.25 + s) * 0.5 + cos(s);
                }
                compute {
                    let c = coord();
                    let s0 = at(state, 0);
                    let g = row_gain(c.y, s0);
                    let mode_scale = match mode {
                        0 => 0.5,
                        1 => 1.25,
                        _ => 2.0,
                    };
                    let branch_bias = if mode == 1 { g * mode_scale } else { -g };
                    // Uniform-bound fixed loop with dynamic step stencil (Jump Flood style).
                    let rounds = if mode == 0 { 2 } else { 3 };
                    let acc = loop rounds with cur = sample(grid4) {
                        let i = index();
                        let off = vec2(step * float(i - 1), float(i - 1));
                        let nb = at(grid4, c + off);
                        let lin = at_linear(grid4, vec2(c.x + 0.5, c.y + 0.5));
                        // Exercise edge/OOB/NaN lane clamping on dynamic uniform-y address.
                        let bad_x = if int(c.x) == 5 { 0.0 / 0.0 } else { c.x - 2.0 };
                        let edge = at(grid4, vec2(bad_x, c.y));
                        cur * 0.5 + (nb + lin + edge) * 0.16
                    };
                    let r = exp(acc.x * 0.1) + sin(c.x * 0.3) + branch_bias;
                    let gr = pow(abs(acc.y) + 0.25, 0.75) + cos(c.x * 0.2);
                    let b = atan2(acc.z, acc.w + 0.5) + (c.x % 3.5);
                    let a = acc.w + g;
                    return { out4: vec4(r, gr, b, a), out3: vec3(r - b, gr * 0.5, a) };
                }
            }",
        );
        let jit_prep = jit.prepare(&module).expect("jit prepare");
        // Width 19 exercises 4 full 4-wide quads (incl. border quads x=0..3 and
        // x=12..15) PLUS 3 scalar tail elements (x=16..18).
        let domain = Domain::Grid(19, 11);
        let grid4_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]);
        let rows_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]);
        let grid4_words: Vec<u32> = (0..19 * 11 * 4)
            .map(|i| (((i * 31 + 7) % 101) as f32 * 0.02 - 1.0).to_bits())
            .collect();
        let state_words = vec![0.37_f32.to_bits(), 1.25_f32.to_bits()];
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();

        let mut host = entelechy_abi::Host::new(1 << 22);
        let h_grid4 = host
            .adopt(
                entelechy_abi::FieldData::from_storage(grid4_schema, domain, grid4_words)
                    .expect("grid4"),
            )
            .expect("adopt grid4");
        let h_state = host
            .adopt(
                entelechy_abi::FieldData::from_storage(rows_schema, Domain::Rows(2), state_words)
                    .expect("state"),
            )
            .expect("adopt state");

        for (mode, step) in [(0, 1.0_f32), (1, 3.0_f32), (2, -2.0_f32)] {
            let inv = Invocation {
                inputs: vec![h_grid4, h_state],
                params: vec![
                    entelechy_abi::Value::Int(mode),
                    entelechy_abi::Value::Float(step),
                ],
                context: entelechy_abi::Context::default(),
                domain,
            };
            let j_outs = {
                let mut scope = Scope::new(&mut host, all_caps);
                jit.execute(jit_prep.as_ref(), &module, &inv, &mut scope)
                    .expect("jit run")
            };
            let c_outs = {
                let mut scope = Scope::new(&mut host, all_caps);
                entelechy_cpu::CpuBackend
                    .execute(&module, &inv, &mut scope)
                    .expect("cpu run")
            };
            for (jh, ch) in j_outs.into_iter().zip(c_outs) {
                let jw = host.data(jh).expect("j").storage().to_vec();
                let cw = host.data(ch).expect("c").storage().to_vec();
                assert_eq!(jw, cw, "mode={mode} step={step}");
            }
        }
    }

    #[test]
    fn non_uniform_key_and_button_queries_stay_lane_accurate() {
        let jit = JitBackend::new().expect("jit");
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

    #[test]
    fn inline_scan_put_wide_and_narrow_preserve_exact_values_and_dirty_pages() {
        let jit = JitBackend::new().expect("jit");
        let module = valid(
            "kernel test.inline_scan_put@1 {
                budget 200000;
                requires { field.read; field.write; }
                input steps: Rows<Int>;
                memory ram_u8: Rows<Int as u8>;
                memory ram_i16: Rows<Int as i16>;
                memory bus: Rows<Int>;
                memory vecs: Rows<Vec2>;
                output result: Rows<Int>;
                fn read_u8(ram_u8: Rows<Int as u8>, addr: Int) -> Int {
                    return at(ram_u8, addr) & 0xFF;
                }
                fn step_hw(
                    ram_u8: Rows<Int as u8>,
                    ram_i16: Rows<Int as i16>,
                    bus: Rows<Int>,
                    vecs: Rows<Vec2>,
                    k: Int
                ) -> Int {
                    // In-bounds writes across multiple 4096-word pages plus OOB writes.
                    let addr8 = k * 5000;
                    put(ram_u8, addr8, k * 13 + 7);
                    put(ram_u8, -1, 99);
                    put(ram_u8, 40000, 99);
                    // No-op rewrite of identical value must keep pages clean.
                    put(ram_u8, 1, read_u8(ram_u8, 1));
                    put(ram_i16, k * 2500, -1000 + k * 37);
                    put(bus, k * 4100, k * 101 + 3);
                    put(bus, -5, 777);
                    put(vecs, k * 2100, vec2(float(k), float(k) * 0.5));
                    return read_u8(ram_u8, addr8) + at(bus, k * 4100);
                }
                scan over steps with acc = 0 {
                    let s = step_hw(ram_u8, ram_i16, bus, vecs, index());
                    return acc + s;
                }
            }",
        );
        let jit_prep = jit.prepare(&module).expect("jit prepare");
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();

        let run_frames = |use_jit: bool| -> Vec<Vec<u32>> {
            let mut host = entelechy_abi::Host::new(1 << 23);
            let h_steps = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(6),
                        vec![0, 1, 2, 3, 4, 5],
                    )
                    .expect("steps"),
                )
                .expect("adopt steps");
            let u8_schema = entelechy_abi::Schema::encoded(
                vec![entelechy_abi::Scalar::Int],
                vec![entelechy_abi::Encoding::U8],
            )
            .expect("u8 schema");
            let i16_schema = entelechy_abi::Schema::encoded(
                vec![entelechy_abi::Scalar::Int],
                vec![entelechy_abi::Encoding::I16],
            )
            .expect("i16 schema");
            let int_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
            let vec2_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 2]);

            let mut h_u8 = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        u8_schema.clone(),
                        Domain::Rows(32000),
                        vec![0u32; u8_schema.storage_words(32000)],
                    )
                    .expect("u8"),
                )
                .expect("adopt u8");
            let mut h_i16 = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        i16_schema.clone(),
                        Domain::Rows(16000),
                        vec![0u32; i16_schema.storage_words(16000)],
                    )
                    .expect("i16"),
                )
                .expect("adopt i16");
            let mut h_bus = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        int_schema,
                        Domain::Rows(25000),
                        vec![0u32; 25000],
                    )
                    .expect("bus"),
                )
                .expect("adopt bus");
            let mut h_vecs = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        vec2_schema,
                        Domain::Rows(12000),
                        vec![0u32; 24000],
                    )
                    .expect("vecs"),
                )
                .expect("adopt vecs");

            // Run 3 consecutive frames releasing prior buffers to exercise
            // `Host::working` spare-buffer page-diff reuse on both wide & narrow!
            let mut last_outs = Vec::new();
            for _ in 0..3 {
                let inv = Invocation {
                    inputs: vec![h_steps, h_u8, h_i16, h_bus, h_vecs],
                    params: vec![],
                    context: entelechy_abi::Context::default(),
                    domain: Domain::Rows(6),
                };
                let outs = {
                    let mut scope = Scope::new(&mut host, all_caps);
                    if use_jit {
                        jit.execute(jit_prep.as_ref(), &module, &inv, &mut scope)
                            .expect("jit run")
                    } else {
                        entelechy_cpu::CpuBackend
                            .execute(&module, &inv, &mut scope)
                            .expect("cpu run")
                    }
                };
                for old in [h_u8, h_i16, h_bus, h_vecs] {
                    host.release(old).expect("release prior");
                }
                h_u8 = outs[1];
                h_i16 = outs[2];
                h_bus = outs[3];
                h_vecs = outs[4];
                last_outs = outs;
            }
            last_outs
                .into_iter()
                .map(|h| host.data(h).expect("out").storage().to_vec())
                .collect()
        };

        assert_eq!(run_frames(true), run_frames(false));
    }

    #[test]
    fn const_match_tables_no_overflow_int_and_compile_notes_match_cpu() {
        let jit = JitBackend::new().expect("jit");
        let all_caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();

        // 1. Dense pure-constant `match` (both 1-word Int and 4-word Vec4) +
        //    masked bitwise arithmetic (`no_overflow_int`) running on 4-wide SIMD
        //    AND scalar tail (width 13 = 3 quads + 1 scalar tail), including
        //    negative / out-of-range / `i32::MIN` scrutinees.
        let module = valid(
            "kernel demo.lut_ovf@1 {
                requires { field.read; field.write; }
                input ops: Rows<Int>;
                output color: Rows<Vec4>;
                compute {
                    let raw = sample(ops);
                    let cycles = match raw {
                        -2 => 11,
                        -1 => 22,
                        0 => 4,
                        1 => 7,
                        2 | 3 => 12,
                        5 => 16,
                        _ => 99,
                    };
                    let pal = match raw & 7 {
                        0 => vec4(0.1, 0.2, 0.3, 1.0),
                        1 => vec4(0.4, 0.5, 0.6, 1.0),
                        2 => vec4(0.7, 0.8, 0.9, 1.0),
                        3 => vec4(1.0, 0.0, 0.5, 1.0),
                        _ => vec4(0.0, 0.0, 0.0, 1.0),
                    };
                    let lo = raw & 255;
                    let hi = (raw >>> 8) & 255;
                    let packed = (hi << 8) | lo;
                    let prod = packed * 3 - lo + (cycles & 255);
                    return pal + vec4(float(prod), float(-lo), 0.0, 0.0);
                }
            }",
        );
        let prep = jit.prepare(&module).expect("prepare");
        let inputs_raw: Vec<i32> = vec![i32::MIN, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 1024, i32::MAX];
        let words: Vec<u32> = inputs_raw.iter().map(|&v| v as u32).collect();

        let run_one = |use_jit: bool| -> Vec<u32> {
            let mut host = entelechy_abi::Host::new(1 << 20);
            let h_in = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(words.len() as u32),
                        words.clone(),
                    )
                    .expect("field"),
                )
                .expect("adopt");
            let inv = Invocation {
                inputs: vec![h_in],
                params: vec![],
                context: entelechy_abi::Context::default(),
                domain: Domain::Rows(words.len() as u32),
            };
            let outs = {
                let mut scope = Scope::new(&mut host, all_caps);
                if use_jit {
                    jit.execute(prep.as_ref(), &module, &inv, &mut scope)
                        .expect("jit run")
                } else {
                    entelechy_cpu::CpuBackend
                        .execute(&module, &inv, &mut scope)
                        .expect("cpu run")
                }
            };
            host.data(outs[0]).expect("out").storage().to_vec()
        };

        assert_eq!(run_one(true), run_one(false));

        // 2. Verify structured `CompileNote` reports 4-wide SIMD, elided checks,
        //    and lowered pure-constant match tables.
        let notes = jit.compile_notes();
        let note = notes
            .iter()
            .find(|n| n.kernel == "demo.lut_ovf@1")
            .expect("compile note recorded for demo.lut_ovf@1");
        assert_eq!(note.path, "tier1.simd_4wide");
        assert!(
            note.loss.is_none(),
            "expected clean SIMD path, got {note:?}"
        );
        assert!(
            note.elided_checks >= 3,
            "expected no_overflow_int elisions, got {}",
            note.elided_checks
        );
        assert!(
            note.const_match_tables >= 2,
            "expected both pure-constant matches lowered to lookup tables, got {}",
            note.const_match_tables
        );
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;

    #[test]
    fn wasm_bytes_are_position_independent_and_export_mutable_frame() {
        let raw = entelechy_compiler::compile(
            "kernel demo.pic@1 {
                requires { field.read; field.write; }
                input xs: Rows<Float>;
                output ys: Rows<Float>;
                compute {
                    let table = [1.0, 2.0, 3.0, 4.0];
                    let i = element() & 3;
                    return sample(xs) + table[i];
                }
            }",
        )
        .expect("valid kernel");
        let accounted = entelechy_ir::account(&raw).expect("accounted");
        let first = wasm_bytes(&accounted).expect("first wasm_bytes");
        let _heap_shift = vec![0xdead_beef_u32; 4096];
        let second = wasm_bytes(&accounted).expect("second wasm_bytes");
        assert_eq!(first, second);
        assert!(first.starts_with(b"\0asm\x01\0\0\0"));
        assert!(first.windows(7).any(|w| w == b"\x05frame\x03"));
        // Eligible 32-bit Map kernel exports both scalar "0" and 4-wide v128 SIMD "1".
        assert!(first.windows(3).any(|w| w == b"\x010\x00"));
        assert!(first.windows(3).any(|w| w == b"\x011\x00"));
        assert!(first.contains(&0xfd), "expected v128 SIMD instructions");
    }

    #[test]
    fn wasm_v128_simd_entry_activates_for_map_and_skips_64bit() {
        let map32 = entelechy_compiler::compile(
            "kernel demo.v128@1 {
                requires { field.read; field.write; }
                input xs: Rows<Float>;
                output ys: Rows<Vec4>;
                compute {
                    let x = sample(xs);
                    let k = element() & 3;
                    let w = match k { 0 => 1.0, 1 => 2.0, 2 => 3.0, _ => 4.0 };
                    return vec4(sin(x), cos(x), pow(abs(x) + 0.5, 1.25), x * w);
                }
            }",
        )
        .expect("valid 32-bit map");
        let laned32 = entelechy_ir::lanes(&map32).expect("laned");
        let compiled32 = wasm::compile(&laned32).expect("compile v128 map");
        assert!(
            compiled32.entry_simd.is_some(),
            "expected 4-wide v128 SIMD entry for 32-bit Map kernel"
        );

        // Execute a compute-heavy 4-wide kernel on both scalar and v128 entries
        // and verify bit-exact parity plus real V8 v128 throughput.
        let shader = entelechy_compiler::compile(
            "kernel demo.v128_bench@1 {
                requires { field.read; field.write; }
                input xs: Rows<Float>;
                output ys: Rows<Vec4>;
                compute {
                    let x = sample(xs);
                    let a = loop 16 with v = vec4(x, x * 0.5 + 1.0, x * 0.25 - 0.5, 1.0) {
                        let d = v.x * v.x + v.y * v.y + v.z * v.z + 0.1;
                        let inv = 1.0 / sqrt(d);
                        vec4(
                            v.x * 0.9 - v.y * 0.3 + inv * 0.1,
                            v.y * 0.9 + v.z * 0.3 - inv * 0.05,
                            v.z * 0.85 - v.x * 0.25 + float(index()) * 0.01,
                            v.w + d * 0.01
                        )
                    };
                    return a;
                }
            }",
        )
        .expect("valid v128 shader");
        let laned_s = entelechy_ir::lanes(&shader).expect("laned shader");
        let comp_s = wasm::compile(&laned_s).expect("compile shader");
        assert!(comp_s.entry_simd.is_some());
        let n = 4096usize;
        let schema = shader.manifest.inputs[0].ty.schema.clone();
        let in_words: Vec<u32> = (0..n)
            .map(|i| ((i as f32) * 0.003 - 4.0).to_bits())
            .collect();
        let mut host = entelechy_abi::Host::new(1 << 20);
        let h = host
            .adopt(
                entelechy_abi::FieldData::from_storage(schema, Domain::Rows(n as u32), in_words)
                    .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(n as u32),
        };
        let caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let mipmapped = collect_mipmapped_inputs(&laned_s);

        let mut scope = Scope::new(&mut host, caps);
        let out_scalar = run(
            comp_s.entry,
            None,
            comp_s.scratch_bytes,
            &laned_s,
            &mipmapped,
            &inv,
            &mut scope,
            None,
        )
        .expect("scalar run")[0];
        let scalar_words = host.data(out_scalar).unwrap().storage().to_vec();

        let mut scope = Scope::new(&mut host, caps);
        let out_simd = run(
            comp_s.entry,
            comp_s.entry_simd,
            comp_s.scratch_bytes,
            &laned_s,
            &mipmapped,
            &inv,
            &mut scope,
            None,
        )
        .expect("v128 run")[0];
        let simd_words = host.data(out_simd).unwrap().storage().to_vec();
        assert_eq!(
            scalar_words, simd_words,
            "WASM v128 must match WASM scalar bit-for-bit"
        );

        let map64 = entelechy_compiler::compile(
            "kernel demo.f64@1 {
                requires { field.read; field.write; }
                input xs: Rows<Double>;
                output ys: Rows<Double>;
                compute { return sample(xs) * 2.0d; }
            }",
        )
        .expect("valid 64-bit map");
        let laned64 = entelechy_ir::lanes(&map64).expect("laned");
        let compiled64 = wasm::compile(&laned64).expect("compile scalar f64 map");
        assert!(
            compiled64.entry_simd.is_none(),
            "64-bit Double Map kernel must stay scalar"
        );
    }

    #[test]
    fn wasm_v128_inline_linear_branchless_if_and_inlined_helpers_match_scalar() {
        let src = entelechy_compiler::compile(
            "kernel demo.v128_bilinear@1 {
                requires { field.read; field.write; }
                input tex_f: Grid<Vec4>;
                input tex_u8: Grid<Vec4 as unorm8>;
                input coords: Rows<Vec2>;
                output out: Rows<Vec4>;
                fn shade(a: Vec4, b: Vec4, t: Float) -> Vec4 {
                    let k = if t > 0.5 { t * 1.25 - 0.125 } else { t * 0.75 + 0.125 };
                    return mix(a, b, k);
                }
                compute {
                    let uv = sample(coords);
                    let a = at_linear(tex_f, uv);
                    let b = at_linear(tex_u8, uv);
                    return shade(a, b, fract(uv.x));
                }
            }",
        )
        .expect("valid bilinear kernel");
        let laned = entelechy_ir::lanes(&src).expect("laned");
        let compiled = wasm::compile(&laned).expect("compile bilinear kernel");
        assert!(
            compiled.entry_simd.is_some(),
            "expected v128 SIMD entry for inline bilinear + helper kernel"
        );

        let (tw, th) = (4u32, 4u32);
        let tex_domain = Domain::Grid(tw, th);
        let mut tex_f_words = Vec::with_capacity((tw * th * 4) as usize);
        let mut tex_u8_vals = Vec::with_capacity((tw * th * 4) as usize);
        for y in 0..th {
            for x in 0..tw {
                let r = (x as f32 + 0.25) / 4.0;
                let g = (y as f32 + 0.5) / 4.0;
                let b = ((x ^ y) as f32) / 4.0;
                let a = if x == 0 && y == 0 { -0.0f32 } else { 1.0 };
                tex_f_words.extend([r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]);
                tex_u8_vals.extend([r.to_bits(), g.to_bits(), b.to_bits(), 1.0f32.to_bits()]);
            }
        }
        let coords: Vec<[f32; 2]> = vec![
            [-1.5, -0.5],
            [0.0, 0.0],
            [0.5, 0.5],
            [1.25, 2.75],
            [2.5, 1.5],
            [3.5, 3.5],
            [4.5, 4.5],
            [10.0, -3.0],
            [f32::NAN, 1.5],
            [1.5, f32::NAN],
            [f32::NEG_INFINITY, 2.25],
            [2.25, f32::NEG_INFINITY],
            [f32::INFINITY, 1.25],
            [0.5, f32::INFINITY],
            [1.0, 2.0],
            [2.999, 0.001],
        ];
        let coord_words: Vec<u32> = coords
            .iter()
            .flat_map(|c| [c[0].to_bits(), c[1].to_bits()])
            .collect();

        let mut host = entelechy_abi::Host::new(1 << 20);
        let h_tex_f = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    src.manifest.inputs[0].ty.schema.clone(),
                    tex_domain,
                    tex_f_words,
                )
                .unwrap(),
            )
            .unwrap();
        let h_tex_u8 = host
            .adopt(
                entelechy_abi::FieldData::from_values(
                    src.manifest.inputs[1].ty.schema.clone(),
                    tex_domain,
                    &tex_u8_vals,
                )
                .unwrap(),
            )
            .unwrap();
        let h_coords = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    src.manifest.inputs[2].ty.schema.clone(),
                    Domain::Rows(coords.len() as u32),
                    coord_words,
                )
                .unwrap(),
            )
            .unwrap();

        let inv = Invocation {
            inputs: vec![h_tex_f, h_tex_u8, h_coords],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(coords.len() as u32),
        };
        let caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let mipmapped = collect_mipmapped_inputs(&laned);

        let mut scope = Scope::new(&mut host, caps);
        let out_scalar = run(
            compiled.entry,
            None,
            compiled.scratch_bytes,
            &laned,
            &mipmapped,
            &inv,
            &mut scope,
            None,
        )
        .expect("scalar bilinear")[0];
        let scalar_words = host.data(out_scalar).unwrap().storage().to_vec();

        let mut scope = Scope::new(&mut host, caps);
        let out_simd = run(
            compiled.entry,
            compiled.entry_simd,
            compiled.scratch_bytes,
            &laned,
            &mipmapped,
            &inv,
            &mut scope,
            None,
        )
        .expect("simd bilinear")[0];
        let simd_words = host.data(out_simd).unwrap().storage().to_vec();

        assert_eq!(scalar_words.len(), simd_words.len());
        for (i, (&a, &b)) in scalar_words.iter().zip(&simd_words).enumerate() {
            let fa = f32::from_bits(a);
            let fb = f32::from_bits(b);
            if fa.is_nan() && fb.is_nan() {
                continue;
            }
            assert_eq!(
                a, b,
                "word {i} mismatch: scalar={fa} (0x{a:08x}) vs simd={fb} (0x{b:08x})"
            );
        }
    }
}
