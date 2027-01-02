#![warn(missing_docs)]
//! JIT backend.
//!
//! Compiles a [`Validated`] module's functions directly to native machine code
//! (AArch64 NEON / x86-64 AVX2 & SSE4.1) on first need (or when
//! [`entelechy_rules::Backend::finish`] asks) and runs them on as many threads
//! as pay off, with zero external compiler dependencies. The contract is the
//! CPU interpreter's, bit for bit: word layout, integer checks, reads through
//! the scope's gate, and libm. Native operations run on the shared rules
//! helpers.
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
mod exec;
mod failure;
#[cfg(any(target_arch = "wasm32", feature = "native"))]
mod frame;
mod helpers;
#[cfg(any(target_arch = "wasm32", feature = "native"))]
mod layout;
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub mod native;
mod pool;
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
mod tier2;
mod vmath;
#[cfg(target_arch = "wasm32")]
mod wasm;

#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub use native::NativeJitBackend as JitBackend;

pub(crate) use exec::{
    Pieces, Shared, collect_mipmapped_inputs, execute_native_op, run, run_prefix, run_reduce,
    run_scan, run_scatter,
};
pub use helpers::*;

#[cfg(target_arch = "wasm32")]
use std::any::Any;
use std::collections::HashMap;
#[cfg(target_arch = "wasm32")]
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
#[cfg(target_arch = "wasm32")]
use std::sync::{Arc, OnceLock, Weak};

#[cfg(target_arch = "wasm32")]
use entelechy_abi::{Handle, Invocation, Scope};
#[cfg(target_arch = "wasm32")]
use entelechy_ir::Mode;
use entelechy_ir::Validated;
use entelechy_rules::CompileNote;
#[cfg(target_arch = "wasm32")]
use entelechy_rules::{Backend, ExecutionError, NativeOp, Prepared, check_invocation};

/// One input as the compiled code sees it: its memory and its extent.
#[repr(C)]
pub struct View {
    /// The memory as kept, packed where the Field keeps scalars narrow.
    pub(crate) words: *const u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    /// Precomputed element count (`width * height * depth`).
    pub(crate) count: u32,
    /// The Kernel's words per element.
    pub(crate) stride: u32,
    /// Bytes an element takes in memory: `stride * 4` when it is wide.
    pub(crate) bytes: u32,
    /// Words of memory behind `words`.
    pub(crate) len: usize,
    /// The layout, when it keeps scalars narrow; null when the memory
    /// holds the Kernel's words. What the helpers widen and narrow by.
    pub(crate) schema: *const entelechy_abi::Schema,
    /// For a memory, the pages its writes have changed; null for an input.
    pub(crate) changed: *mut Changed,
    /// Pre-sized dirty-page bitset (`1` bit per `PAGE_WORDS` storage words)
    /// for inline wide & narrow `Op::Put`; null for read-only inputs.
    pub(crate) changed_bits: *mut u64,
    /// Heap-allocated cached mipmap pyramid (`Box<MipPyramid>` inside the
    /// Host's `FieldData`, stable even when `Host::slots` reallocates); null
    /// when this input needs no mipmaps or is a mutable scan memory.
    pub(crate) pyramid: *const entelechy_abi::MipPyramid,
    /// Logical extent shape (0 = Rows, 1 = Grid, 2 = Volume).
    pub(crate) shape: u32,
}

/// The pages of a memory a scan's writes changed, and whether those are
/// all of them: a write into a memory kept narrow is not followed word by
/// word, and makes the memory's change unknown.
pub(crate) struct Changed {
    pub(crate) pages: entelechy_abi::Pages,
    /// Flat bitset updated directly by inline wide `Op::Put` and drained into
    /// `pages` once at the end of `run_scan`.
    pub(crate) page_bits: Vec<u64>,
    pub(crate) known: bool,
}

/// What the compiled entry reads besides its arguments: inputs,
/// parameters as words, context, output domain, and the failure slot.
#[repr(C)]
pub struct Ctx {
    pub(crate) views: *const View,
    pub(crate) params: *const u32,
    /// The clock whole (`clock()`); `time` is it rounded (`time()`).
    pub(crate) clock: f64,
    pub(crate) time: f32,
    pub(crate) rate: f32,
    /// The samples the sound device holds (`queued()`), at most `i32::MAX`.
    pub(crate) queued: u32,
    pub(crate) pointer: [f32; 2],
    pub(crate) wheel: [f32; 2],
    /// A pad's axis pairs: the left stick, the right, the triggers.
    pub(crate) sticks: [[f32; 2]; 3],
    /// How many pads are connected.
    pub(crate) pads: u32,
    pub(crate) window: [f32; 2],
    pub(crate) scale: f32,
    pub(crate) buttons: u32,
    pub(crate) keys: [u32; 8],
    /// The characters typed since the last evaluation, 0 after the last.
    pub(crate) typed: [u32; entelechy_abi::TYPED],
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    /// Zero, or the first failure code (see `failure`).
    pub(crate) error: u32,
    /// Loop iterations the running element has run, when the module
    /// counts them.
    pub(crate) work: u32,
    /// The element's count at its last look; blocks up to it are
    /// already the run's.
    pub(crate) looked: u32,
    /// The run's count of blocks, which the element adds a block to at
    /// a time, and the most it may reach ([`entelechy_rules::Run`]).
    pub(crate) run_blocks: *const std::sync::atomic::AtomicU32,
    pub(crate) run_limit: u32,
    /// The partial blocks of this thread's finished elements, summed and
    /// held back from the run's total.
    pub(crate) left: u64,
    /// The failing element's `x`, written by a map's entry as it leaves
    /// its run, the caller holding the other coordinates; a group's entry
    /// writes the failing element's linear index.
    pub(crate) error_at: u32,
    /// Where a scatter's `emit` keeps its pairs, each after its element;
    /// null where nothing emits.
    pub(crate) emitted: *mut Pieces,
    /// The run's hold against the Host's room, covering emitted pairs.
    pub(crate) held: *const entelechy_rules::Held,
    /// Per-thread 16-byte-aligned scratch buffer for WebAssembly compiled code.
    #[cfg(target_arch = "wasm32")]
    pub(crate) scratch: *mut u8,
}

/// A map entry's native signature: the context, a run's first element
/// (`x`, and the shared `y`, `z`), its length, and where its output
/// words go, element after element. The entry walks the run itself.
pub(crate) type Entry = unsafe extern "C" fn(*mut Ctx, u32, u32, u32, u32, *mut u32);
/// A 4-wide SPMD SIMD map entry: returns the count of elements completed
/// (multiple of 4, <= `count`), stopping before storing if any active lane
/// traps so scalar replay reports the exact failing coordinate.
pub(crate) type SimdEntry = unsafe extern "C" fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32;
/// A scan entry's: the context, the step's index, the carried words,
/// and where the next carried words go.
pub(crate) type ScanEntry = unsafe extern "C" fn(*mut Ctx, u32, *const u32, *mut u32);
/// A scan's `init`: the context and where the first carried words go.
pub(crate) type Init = unsafe extern "C" fn(*mut Ctx, *mut u32);
/// A reduction's `merge`: the context, the two values' words, and where
/// the merged words go.
pub(crate) type Merge = unsafe extern "C" fn(*mut Ctx, *const u32, *const u32, *mut u32);

/// Shared compiled code keyed by nameless structural IR so repeated fused
/// groups and sibling graph nodes compile once and share one compiled module
/// while any version holds them.
#[cfg(target_arch = "wasm32")]
type SharedSlot = OnceLock<Result<Arc<Compiled>, String>>;
#[cfg(target_arch = "wasm32")]
type CodeEntry = (entelechy_ir::Module, Vec<u32>, Weak<SharedSlot>);
#[cfg(target_arch = "wasm32")]
pub(crate) type CodeMemo = Mutex<HashMap<u64, Vec<CodeEntry>>>;

/// Bounded per-backend compilation diagnostic ledger keyed by `(kernel_id, tier)`.
pub(crate) type NoteLog = Mutex<HashMap<(String, String), CompileNote>>;

/// The WebAssembly JIT backend: a weak table of live compiled WebAssembly
/// modules shared across structurally identical IR modules.
#[cfg(target_arch = "wasm32")]
pub struct JitBackend {
    memo: Arc<CodeMemo>,
    notes: Arc<NoteLog>,
}

#[cfg(target_arch = "wasm32")]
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

/// Strips diagnostic names and defaults that machine-code generation never
/// reads, so structurally identical modules compare equal.
#[cfg(target_arch = "wasm32")]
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
#[cfg(target_arch = "wasm32")]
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

/// A prepared WebAssembly module, compiled on first run or when
/// [`Backend::finish`] asks, and kept from then on.
#[cfg(target_arch = "wasm32")]
struct Lazy {
    memo: Arc<CodeMemo>,
    module: Mutex<Option<Validated>>,
    /// Per-input-port flag indicating whether the module samples that input
    /// with explicit `lod` or `grad`, precomputed once in [`Backend::prepare`]
    /// so `shared()` never rescans the IR per invocation.
    mipmapped_inputs: Box<[bool]>,
    compiled: OnceLock<Arc<SharedSlot>>,
}

#[cfg(target_arch = "wasm32")]
impl Lazy {
    fn is_built(&self) -> bool {
        self.compiled.get().is_some_and(|slot| slot.get().is_some())
    }

    fn select_for_map(
        &self,
        _params: &[entelechy_abi::Value],
        _elements: usize,
    ) -> Result<Arc<Compiled>, ExecutionError> {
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
            let _ = slot.get_or_init(|| wasm::compile(&module).map(Arc::new));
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

#[cfg(target_arch = "wasm32")]
impl Prepared for Lazy {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(target_arch = "wasm32")]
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

    fn declines(&self, module: &Validated) -> Option<String> {
        if matches!(module.manifest.mode, Mode::Group { .. }) {
            let Ok(laned) = entelechy_ir::lanes(module) else {
                return None;
            };
            return frame::refusal(&laned, None);
        }
        frame::refusal(module, None)
    }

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
                    compiled.entry_simd,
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
                compiled.entry_simd,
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
                compiled.entry_simd,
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

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use entelechy_abi::Domain;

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
