//! Entelechy IR to Cranelift.
//!
//! Every IR value is its words in the ABI's element layout, one
//! Cranelift value per lane (a `Bool` is an `i32` of 0 or 1). `if` and
//! `loop` are blocks with block parameters; calls pass words. Integer
//! arithmetic is checked as the interpreter checks it, the first
//! failure recorded in the context. Memory writes, grid reads and
//! transcendental functions call the crate root's helpers by symbol, so
//! they round as the CPU does.

use std::collections::HashMap;
use std::sync::Arc;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block, BlockArg, BlockCall, FuncRef, InstBuilder, JumpTableData,
    MemFlags, Signature, StackSlot, StackSlotData, StackSlotKind, Value, types,
};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{ArenaMemoryProvider, JITBuilder, JITModule};
use cranelift_module::{DataDescription, FuncId, Linkage, Module as CraneliftModule, ModuleError};
use entelechy_abi::{Encoding, Scalar, Type, encoding};
use entelechy_ir::{BinaryOp, Function, Instruction, Intrinsic, Module, Op, UnaryOp, Validated};

use crate::failure;
use crate::frame;
use crate::layout::{self, Lane, byte_offsets, byte_size, field_offset, holds_wide};
use crate::offsets;

/// The failure codes ([`crate::failure`]) as this code stores them.
const DIVISION_BY_ZERO: i64 = failure::DIVISION_BY_ZERO as i64;
const OVERFLOW: i64 = failure::OVERFLOW as i64;
const EXHAUSTED: i64 = failure::EXHAUSTED as i64;
const OVERRUN: i64 = failure::OVERRUN as i64;

/// The imported helpers, by function id.
pub(crate) struct Imports {
    pub(crate) linear: FuncId,
    pub(crate) filtered: FuncId,
    pub(crate) key: FuncId,
    pub(crate) typed: FuncId,
    pub(crate) button: FuncId,
    pub(crate) put: FuncId,
    pub(crate) put_rows: FuncId,
    pub(crate) emit: FuncId,
    pub(crate) unary: Vec<(Intrinsic, FuncId)>,
    pub(crate) powf: FuncId,
    pub(crate) atan2f: FuncId,
    pub(crate) fmodf: FuncId,
    pub(crate) half: FuncId,
    pub(crate) unary4: Vec<(Intrinsic, FuncId)>,
    pub(crate) pow4f: FuncId,
    pub(crate) atan2_4f: FuncId,
    pub(crate) fmod4f: FuncId,
    /// The same math on doubles.
    pub(crate) unary64: Vec<(Intrinsic, FuncId)>,
    pub(crate) pow: FuncId,
    pub(crate) atan2: FuncId,
    pub(crate) fmod: FuncId,
}

/// A module's native code: the JIT module holding it, the entry's
/// address, an optional 4-wide SPMD SIMD entry, a scan's `init`, and a
/// reduction's `merge`.
pub struct Code {
    pub module: JITModule,
    pub entry: usize,
    pub entry_simd: Option<usize>,
    pub init: Option<usize>,
    pub merge: Option<usize>,
    /// Each function's frame as compiled; `None` when the compiler did
    /// not report one.
    pub frames: Option<frame::Measured>,
    /// Total statically proved runtime check elisions applied across this module.
    pub elided_checks: usize,
    /// Total pure-constant dense `Op::Match` tables lowered to read-only loads.
    pub const_match_tables: usize,
    /// Structured SIMD fallback/acceptance diagnostic from `simd::compile_into_module`.
    pub(crate) simd_outcome: crate::simd::SimdOutcome,
}

/// The bytes of stack the function just defined in `context` takes as
/// compiled: its frame below the frame pointer, and the frame pointer and
/// return address it saves.
pub(crate) fn frame_bytes(context: &cranelift_codegen::Context) -> Option<usize> {
    let layout = context.compiled_code()?.buffer.frame_layout()?;
    Some(layout.frame_to_fp_offset as usize + 16)
}

/// What the function being translated is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A module helper function: context, optional output pointer (when not
    /// returning in registers), then its arguments' words.
    Function(usize),
    /// A scan's `init`: context and output pointer (called from Rust FFI).
    Init,
    /// A map's entry: the context, the run's first `x`, its `y` and
    /// `z`, its length, and where its words go.
    Map,
    /// A scan's entry: the context, the index, the carried words, the
    /// output slot.
    Scan,
    /// A reduction's `merge`: the context, pointers to the two values'
    /// words, the output slot.
    Merge,
}

/// Maximum address space one module's machine code and data may take.
/// On Unix `ArenaMemoryProvider` maps with `PROT_NONE` and commits only
/// touched pages; on Windows `region::alloc` commits the full reservation
/// up front, so Windows starts from [`initial_reserve`] and grows only if
/// a module needs more room.
const MODULE_RESERVE: usize = 1 << 30;

#[cfg(not(target_os = "windows"))]
fn initial_reserve(_module: &Module) -> usize {
    MODULE_RESERVE
}

#[cfg(target_os = "windows")]
fn initial_reserve(module: &Module) -> usize {
    estimate_reserve(module)
}

#[cfg_attr(not(any(target_os = "windows", test)), allow(dead_code))]
fn estimate_reserve(module: &Module) -> usize {
    const GRANULARITY: usize = 64 * 1024;
    fn count_body(module: &Module, body: &[Instruction]) -> (usize, usize) {
        let mut insts = body.len();
        let mut constructed_words = 0usize;
        for inst in body {
            if matches!(inst.op, Op::Construct(_)) {
                constructed_words =
                    constructed_words.saturating_add(entelechy_ir::words(&module.structs, inst.ty));
            }
            for block in inst.op.blocks() {
                let (b_insts, b_words) = count_body(module, &block.body);
                insts = insts.saturating_add(b_insts);
                constructed_words = constructed_words.saturating_add(b_words);
            }
        }
        (insts, constructed_words)
    }
    let mut insts = 0usize;
    let mut constructed_words = 0usize;
    for func in module
        .functions
        .iter()
        .chain(std::iter::once(&module.entry))
        .chain(module.init.as_ref())
        .chain(module.merge.as_ref())
    {
        let (f_insts, f_words) = count_body(module, &func.body);
        insts = insts.saturating_add(f_insts);
        constructed_words = constructed_words.saturating_add(f_words);
    }
    let raw = GRANULARITY
        .saturating_add(insts.saturating_mul(128))
        .saturating_add(constructed_words.saturating_mul(8));
    let aligned = (raw + GRANULARITY - 1) & !(GRANULARITY - 1);
    aligned.min(MODULE_RESERVE)
}

pub(crate) enum CompileFailure {
    Exhausted(String),
    Fatal(String),
}

impl std::fmt::Display for CompileFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exhausted(msg) | Self::Fatal(msg) => f.write_str(msg),
        }
    }
}

pub(crate) fn map_module_err(label: &str, error: ModuleError) -> CompileFailure {
    match error {
        ModuleError::Allocation { err } => CompileFailure::Exhausted(format!("{label}: {err}")),
        other => CompileFailure::Fatal(format!("{label}: {other}")),
    }
}

/// Flattened read-only lookup table derived from a pure-constant dense
/// `Op::Match`, with `otherwise` stored in every
/// gap slot and at the trailing sentinel index `span`.
pub(crate) struct ConstMatchTable {
    pub(crate) lo: i32,
    pub(crate) span: usize,
    pub(crate) nwords: usize,
    pub(crate) words: Vec<u32>,
}

/// Evaluates a pure-constant dense `Op::Match` into a branchless read-only
/// lookup table when every arm and `otherwise` yield compile-time 32-bit
/// constants (1..=4 words) over a compact scrutinee range (`3..=512` slots).
pub(crate) fn const_match_table(
    module: &Module,
    ty: Type,
    arms: &[(Vec<i32>, entelechy_ir::Block)],
    otherwise: &entelechy_ir::Block,
    outer_constants: &HashMap<u32, Vec<u32>>,
    outer_types: &[Type],
) -> Option<ConstMatchTable> {
    let tys = word_types(module, ty);
    let nwords = tys.len();
    if nwords == 0 || nwords > 4 || tys.iter().any(|t| t.bytes() != 4) {
        return None;
    }

    let eval_block = |block: &entelechy_ir::Block| -> Option<Vec<u32>> {
        let mut local_consts: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut local_types: HashMap<u32, Type> = HashMap::new();
        fn lookup<'a>(
            id: entelechy_ir::ValueId,
            locals: &'a HashMap<u32, Vec<u32>>,
            outer: &'a HashMap<u32, Vec<u32>>,
        ) -> Option<&'a [u32]> {
            locals
                .get(&id.0)
                .or_else(|| outer.get(&id.0))
                .map(Vec::as_slice)
        }
        let lookup_ty = |id: entelechy_ir::ValueId, locals: &HashMap<u32, Type>| -> Option<Type> {
            locals
                .get(&id.0)
                .copied()
                .or_else(|| outer_types.get(id.0 as usize).copied())
        };
        for inst in &block.body {
            if holds_wide(module, inst.ty) {
                return None;
            }
            let words = match &inst.op {
                Op::Const(value) => value.words(),
                Op::Construct(parts) => {
                    let float_vec = inst.ty.components().is_some();
                    let mut out = Vec::new();
                    for part in parts {
                        let pw = lookup(*part, &local_consts, outer_constants)?;
                        if float_vec {
                            let pt = lookup_ty(*part, &local_types)?;
                            match pt {
                                Type::Float => out.extend_from_slice(pw),
                                Type::Int | Type::Bool => {
                                    let iv = pw.first().copied()? as i32;
                                    out.push((iv as f32).to_bits());
                                }
                                _ => return None,
                            }
                        } else {
                            out.extend_from_slice(pw);
                        }
                    }
                    out
                }
                Op::Extract(source, component) => {
                    let sw = lookup(*source, &local_consts, outer_constants)?;
                    let st = lookup_ty(*source, &local_types)?;
                    let (start, n) = match st {
                        Type::Struct(index) => (
                            field_offset(module, index, *component as usize),
                            word_types(module, inst.ty).len(),
                        ),
                        other if other.order().is_some() => {
                            let n = usize::from(other.order().unwrap_or(1));
                            (*component as usize * n, n)
                        }
                        _ => (*component as usize, 1),
                    };
                    sw.get(start..start + n)?.to_vec()
                }
                Op::Unary(UnaryOp::Neg, a) => {
                    let aw = lookup(*a, &local_consts, outer_constants)?;
                    let at = lookup_ty(*a, &local_types)?;
                    if at.is_int_kind() {
                        let mut out = Vec::with_capacity(aw.len());
                        for &w in aw {
                            let v = w as i32;
                            out.push(v.checked_neg()? as u32);
                        }
                        out
                    } else if at.is_float_kind() {
                        aw.iter().map(|&w| (-f32::from_bits(w)).to_bits()).collect()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            local_types.insert(inst.id.0, inst.ty);
            local_consts.insert(inst.id.0, words);
        }
        let res = lookup(block.result, &local_consts, outer_constants)?;
        (res.len() == nwords).then(|| res.to_vec())
    };

    let all: Vec<(i32, usize)> = arms
        .iter()
        .enumerate()
        .flat_map(|(index, (values, _))| values.iter().map(move |v| (*v, index)))
        .collect();
    if all.len() < 3 {
        return None;
    }
    let (lo, hi) = all
        .iter()
        .fold(None, |bounds: Option<(i32, i32)>, (v, _)| {
            Some(bounds.map_or((*v, *v), |(lo, hi)| (lo.min(*v), hi.max(*v))))
        })?;
    let span_i64 = hi as i64 - lo as i64 + 1;
    if !(3..=512).contains(&span_i64) {
        return None;
    }
    let span = span_i64 as usize;
    if span > all.len() * 4 + 16 {
        return None;
    }

    let default_words = eval_block(otherwise)?;
    let mut arm_words = Vec::with_capacity(arms.len());
    for (_, arm) in arms {
        arm_words.push(eval_block(arm)?);
    }

    let mut words = Vec::with_capacity((span + 1) * nwords);
    for _ in 0..=span {
        words.extend_from_slice(&default_words);
    }
    for (v, arm_idx) in &all {
        let slot = (*v as i64 - lo as i64) as usize;
        let base = slot * nwords;
        words[base..base + nwords].copy_from_slice(&arm_words[*arm_idx]);
    }
    Some(ConstMatchTable {
        lo,
        span,
        nwords,
        words,
    })
}

/// Compiles the module.
pub fn compile(module: &Validated, isa: Arc<dyn TargetIsa>) -> Result<Code, String> {
    compile_from_reserve(module, isa, initial_reserve(module))
}

fn compile_from_reserve(
    module: &Validated,
    isa: Arc<dyn TargetIsa>,
    initial: usize,
) -> Result<Code, String> {
    // A port keeps every scalar in one encoding, the one generated for.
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
    let mut reserve = initial.clamp(4096, MODULE_RESERVE);
    loop {
        match compile_once(module, isa.clone(), reserve) {
            Ok(code) => return Ok(code),
            Err(CompileFailure::Exhausted(_)) if reserve < MODULE_RESERVE => {
                reserve = reserve.saturating_mul(4).min(MODULE_RESERVE);
            }
            Err(CompileFailure::Exhausted(err) | CompileFailure::Fatal(err)) => return Err(err),
        }
    }
}

/// Function ids and diagnostics produced when lowering one validated module
/// into any [`CraneliftModule`] (`JITModule` or AOT `ObjectModule`).
#[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
pub(crate) struct ModuleCompiledIds {
    pub(crate) entry_id: FuncId,
    pub(crate) entry_simd_id: Option<FuncId>,
    pub(crate) init_id: Option<FuncId>,
    pub(crate) merge_id: Option<FuncId>,
    pub(crate) frames: Option<frame::Measured>,
    pub(crate) elided_checks: usize,
    pub(crate) const_match_tables: usize,
    pub(crate) simd_outcome: crate::simd::SimdOutcome,
}

/// Declares all imported `entelechy_jit_*` runtime helper symbols once inside
/// `target` (shared by both runtime JIT and ahead-of-time object emission).
pub(crate) fn declare_imports<M: CraneliftModule>(
    target: &mut M,
) -> Result<Imports, CompileFailure> {
    let ptr = target.target_config().pointer_type();
    let call_conv = target.target_config().default_call_conv;
    let sig = move |params: &[types::Type], returns: &[types::Type]| {
        let mut signature = Signature::new(call_conv);
        signature.params = params.iter().map(|t| AbiParam::new(*t)).collect();
        signature.returns = returns.iter().map(|t| AbiParam::new(*t)).collect();
        signature
    };
    let declare = |m: &mut M, name: &str, signature: &Signature| {
        m.declare_function(name, Linkage::Import, signature)
            .map_err(|error| CompileFailure::Fatal(error.to_string()))
    };
    let (f, i) = (types::F32, types::I32);
    let linear_sig = sig(&[ptr, i, f, f, f, ptr], &[]);
    let filtered_sig = sig(&[ptr, i, f, f, f, i, f, f, f, f, ptr], &[]);
    let key_sig = sig(&[ptr, i], &[i]);
    let put_sig = sig(&[ptr, i, f, f, f, ptr], &[]);
    let put_rows_sig = sig(&[ptr, i, i, ptr], &[]);
    let emit_sig = sig(&[ptr, i, ptr, i], &[]);
    let unary_sig = sig(&[f], &[f]);
    let binary_sig = sig(&[f, f], &[f]);
    let unary64_sig = sig(&[types::F64], &[types::F64]);
    let binary64_sig = sig(&[types::F64, types::F64], &[types::F64]);
    let unary4_sig = sig(&[ptr], &[]);
    let binary4_sig = sig(&[ptr, ptr], &[]);
    Ok(Imports {
        linear: declare(target, "entelechy_jit_linear", &linear_sig)?,
        filtered: declare(target, "entelechy_jit_filtered", &filtered_sig)?,
        key: declare(target, "entelechy_jit_key", &key_sig)?,
        typed: declare(target, "entelechy_jit_typed", &key_sig)?,
        button: declare(target, "entelechy_jit_button", &key_sig)?,
        put: declare(target, "entelechy_jit_put", &put_sig)?,
        put_rows: declare(target, "entelechy_jit_put_rows", &put_rows_sig)?,
        emit: declare(target, "entelechy_jit_emit", &emit_sig)?,
        unary: [
            (Intrinsic::Sin, "entelechy_jit_sinf"),
            (Intrinsic::Cos, "entelechy_jit_cosf"),
            (Intrinsic::Tan, "entelechy_jit_tanf"),
            (Intrinsic::Asin, "entelechy_jit_asinf"),
            (Intrinsic::Acos, "entelechy_jit_acosf"),
            (Intrinsic::Atan, "entelechy_jit_atanf"),
            (Intrinsic::Exp, "entelechy_jit_expf"),
            (Intrinsic::Log, "entelechy_jit_logf"),
            (Intrinsic::Exp2, "entelechy_jit_exp2f"),
            (Intrinsic::Log2, "entelechy_jit_log2f"),
            (Intrinsic::Sinh, "entelechy_jit_sinhf"),
            (Intrinsic::Cosh, "entelechy_jit_coshf"),
            (Intrinsic::Tanh, "entelechy_jit_tanhf"),
        ]
        .into_iter()
        .map(|(intrinsic, name)| declare(target, name, &unary_sig).map(|id| (intrinsic, id)))
        .collect::<Result<Vec<_>, _>>()?,
        powf: declare(target, "entelechy_jit_powf", &binary_sig)?,
        atan2f: declare(target, "entelechy_jit_atan2f", &binary_sig)?,
        fmodf: declare(target, "entelechy_jit_fmodf", &binary_sig)?,
        half: declare(target, "entelechy_jit_half", &sig(&[i], &[i]))?,
        unary4: [
            (Intrinsic::Sin, "entelechy_jit_sin4f"),
            (Intrinsic::Cos, "entelechy_jit_cos4f"),
            (Intrinsic::Tan, "entelechy_jit_tan4f"),
            (Intrinsic::Asin, "entelechy_jit_asin4f"),
            (Intrinsic::Acos, "entelechy_jit_acos4f"),
            (Intrinsic::Atan, "entelechy_jit_atan4f"),
            (Intrinsic::Exp, "entelechy_jit_exp4f"),
            (Intrinsic::Log, "entelechy_jit_log4f"),
            (Intrinsic::Exp2, "entelechy_jit_exp2_4f"),
            (Intrinsic::Log2, "entelechy_jit_log2_4f"),
            (Intrinsic::Sinh, "entelechy_jit_sinh4f"),
            (Intrinsic::Cosh, "entelechy_jit_cosh4f"),
            (Intrinsic::Tanh, "entelechy_jit_tanh4f"),
        ]
        .into_iter()
        .map(|(intrinsic, name)| declare(target, name, &unary4_sig).map(|id| (intrinsic, id)))
        .collect::<Result<Vec<_>, _>>()?,
        pow4f: declare(target, "entelechy_jit_pow4f", &binary4_sig)?,
        atan2_4f: declare(target, "entelechy_jit_atan2_4f", &binary4_sig)?,
        fmod4f: declare(target, "entelechy_jit_fmod4f", &binary4_sig)?,
        unary64: [
            (Intrinsic::Sin, "entelechy_jit_sin"),
            (Intrinsic::Cos, "entelechy_jit_cos"),
            (Intrinsic::Tan, "entelechy_jit_tan"),
            (Intrinsic::Asin, "entelechy_jit_asin"),
            (Intrinsic::Acos, "entelechy_jit_acos"),
            (Intrinsic::Atan, "entelechy_jit_atan"),
            (Intrinsic::Exp, "entelechy_jit_exp"),
            (Intrinsic::Log, "entelechy_jit_log"),
            (Intrinsic::Exp2, "entelechy_jit_exp2"),
            (Intrinsic::Log2, "entelechy_jit_log2"),
            (Intrinsic::Sinh, "entelechy_jit_sinh"),
            (Intrinsic::Cosh, "entelechy_jit_cosh"),
            (Intrinsic::Tanh, "entelechy_jit_tanh"),
        ]
        .into_iter()
        .map(|(intrinsic, name)| declare(target, name, &unary64_sig).map(|id| (intrinsic, id)))
        .collect::<Result<Vec<_>, _>>()?,
        pow: declare(target, "entelechy_jit_pow", &binary64_sig)?,
        atan2: declare(target, "entelechy_jit_atan2", &binary64_sig)?,
        fmod: declare(target, "entelechy_jit_fmod", &binary64_sig)?,
    })
}

/// Lowers `module` (all helpers, optional `init`/`merge`, scalar `entry`, and
/// optional 4-wide SIMD `entry_simd`) into `target`, prefixing local symbol
/// names with `sym_prefix` so multiple kernels coexist cleanly in one object.
pub(crate) fn compile_into<M: CraneliftModule>(
    module: &Validated,
    target: &mut M,
    imports: &Imports,
    sym_prefix: &str,
) -> Result<ModuleCompiledIds, CompileFailure> {
    let ptr = target.target_config().pointer_type();
    let call_conv = target.target_config().default_call_conv;
    let sig = move |params: &[types::Type], returns: &[types::Type]| {
        let mut signature = Signature::new(call_conv);
        signature.params = params.iter().map(|t| AbiParam::new(*t)).collect();
        signature.returns = returns.iter().map(|t| AbiParam::new(*t)).collect();
        signature
    };
    let i = types::I32;

    // Single-word helpers return directly in a CPU register (no stack slot or
    // output pointer); multi-word helpers write through an output pointer.
    let fn_uses_work = functions_use_work(module);
    let mut fn_reg_return = Vec::with_capacity(module.functions.len());
    let mut functions = Vec::with_capacity(module.functions.len());
    for (index, function) in module.functions.iter().enumerate() {
        let ret_tys = word_types(module, function.result_type());
        let reg_ret = ret_tys.len() == 1;
        fn_reg_return.push(reg_ret);
        let mut params = if reg_ret { vec![ptr] } else { vec![ptr, ptr] };
        for arg in &function.args {
            params.extend(word_types(module, *arg));
        }
        let signature = if reg_ret {
            sig(&params, &ret_tys)
        } else {
            sig(&params, &[])
        };
        let id = target
            .declare_function(&format!("{sym_prefix}f{index}"), Linkage::Local, &signature)
            .map_err(|error| map_module_err(&function.name, error))?;
        functions.push((id, signature));
    }
    let scan = module.manifest.mode == entelechy_ir::Mode::Scan;
    let entry_signature = if scan {
        sig(&[ptr, i, ptr, ptr], &[])
    } else {
        sig(&[ptr, i, i, i, i, ptr], &[])
    };
    let entry_name = format!("{sym_prefix}entry");
    let entry_id = target
        .declare_function(&entry_name, Linkage::Local, &entry_signature)
        .map_err(|error| map_module_err(&entry_name, error))?;
    let init_signature = sig(&[ptr, ptr], &[]);
    let init_name = format!("{sym_prefix}init");
    let init_id = match &module.init {
        Some(_) if scan => Some(
            target
                .declare_function(&init_name, Linkage::Local, &init_signature)
                .map_err(|error| map_module_err(&init_name, error))?,
        ),
        _ => None,
    };
    let merge_signature = sig(&[ptr, ptr, ptr, ptr], &[]);
    let merge_name = format!("{sym_prefix}merge");
    let merge_id = match &module.merge {
        Some(_) if module.manifest.mode == entelechy_ir::Mode::Reduce => Some(
            target
                .declare_function(&merge_name, Linkage::Local, &merge_signature)
                .map_err(|error| map_module_err(&merge_name, error))?,
        ),
        _ => None,
    };
    let pair = match module.manifest.mode {
        entelechy_ir::Mode::Scatter { base, .. } => {
            module.manifest.inputs[base as usize]
                .ty
                .schema
                .value_words()
                + 3
        }
        _ => 0,
    };
    let max_stride = module
        .manifest
        .inputs
        .iter()
        .map(|port| port.ty.schema.value_words())
        .max()
        .unwrap_or(1)
        .max(pair)
        .max(1);
    let mut context = target.make_context();
    let mut fbc = FunctionBuilderContext::new();
    let safety = entelechy_ir::proof::derive_safety_facts(module);
    let mut functions_bytes = Vec::with_capacity(module.functions.len());
    let mut init_bytes = Some(0);
    let mut merge_bytes = Some(0);
    let mut const_match_tables = 0usize;
    let elided_checks = safety.total_elided();
    for (index, function) in module.functions.iter().enumerate() {
        let fn_name = format!("{sym_prefix}f{index}");
        context.func.signature = functions[index].1.clone();
        {
            let builder = FunctionBuilder::new(&mut context.func, &mut fbc);
            const_match_tables += Fx::new(
                module,
                &safety.functions[index],
                target,
                builder,
                imports,
                &functions,
                &fn_reg_return,
                &fn_uses_work,
                ptr,
                max_stride,
            )
            .function(function, Kind::Function(index), &fn_name)?;
        }
        target
            .define_function(functions[index].0, &mut context)
            .map_err(|error| map_module_err(&function.name, error))?;
        functions_bytes.push(frame_bytes(&context));
        target.clear_context(&mut context);
    }
    if let (Some(init_id), Some(init)) = (init_id, &module.init) {
        context.func.signature = init_signature;
        {
            let builder = FunctionBuilder::new(&mut context.func, &mut fbc);
            const_match_tables += Fx::new(
                module,
                &safety.init,
                target,
                builder,
                imports,
                &functions,
                &fn_reg_return,
                &fn_uses_work,
                ptr,
                max_stride,
            )
            .function(init, Kind::Init, &init_name)?;
        }
        target
            .define_function(init_id, &mut context)
            .map_err(|error| map_module_err(&init_name, error))?;
        init_bytes = frame_bytes(&context);
        target.clear_context(&mut context);
    }
    if let (Some(merge_id), Some(merge)) = (merge_id, &module.merge) {
        context.func.signature = merge_signature;
        {
            let builder = FunctionBuilder::new(&mut context.func, &mut fbc);
            const_match_tables += Fx::new(
                module,
                &safety.merge,
                target,
                builder,
                imports,
                &functions,
                &fn_reg_return,
                &fn_uses_work,
                ptr,
                max_stride,
            )
            .function(merge, Kind::Merge, &merge_name)?;
        }
        target
            .define_function(merge_id, &mut context)
            .map_err(|error| map_module_err(&merge_name, error))?;
        merge_bytes = frame_bytes(&context);
        target.clear_context(&mut context);
    }
    context.func.signature = entry_signature;
    {
        let builder = FunctionBuilder::new(&mut context.func, &mut fbc);
        const_match_tables += Fx::new(
            module,
            &safety.entry,
            target,
            builder,
            imports,
            &functions,
            &fn_reg_return,
            &fn_uses_work,
            ptr,
            max_stride,
        )
        .function(
            &module.entry,
            if scan { Kind::Scan } else { Kind::Map },
            &entry_name,
        )?;
    }
    target
        .define_function(entry_id, &mut context)
        .map_err(|error| map_module_err(&entry_name, error))?;
    let entry_bytes = frame_bytes(&context);
    target.clear_context(&mut context);
    let simd_outcome = crate::simd::compile_into_module(
        module,
        &safety,
        target,
        &mut context,
        &mut fbc,
        imports,
        ptr,
        max_stride,
        entry_bytes,
        sym_prefix,
    )?;
    let frames = (|| {
        Some(frame::Measured {
            functions: functions_bytes.into_iter().collect::<Option<Vec<_>>>()?,
            entry: entry_bytes?,
            init: init_bytes?,
            merge: merge_bytes?,
        })
    })();
    Ok(ModuleCompiledIds {
        entry_id,
        entry_simd_id: simd_outcome.entry_id,
        init_id,
        merge_id,
        frames,
        elided_checks,
        const_match_tables,
        simd_outcome,
    })
}

fn compile_once(
    module: &Validated,
    isa: Arc<dyn TargetIsa>,
    reserve: usize,
) -> Result<Code, CompileFailure> {
    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    for (name, address) in crate::symbols() {
        builder.symbol(name, address);
    }
    // A module's code and read-only data lie in one reserved region, so the
    // page-relative address of a table from the code that reads it is in
    // reach (±2 GiB), however far apart the process's other memory lies.
    let arena = ArenaMemoryProvider::new_with_size(reserve).map_err(|error| {
        CompileFailure::Fatal(format!("reserving room for machine code: {error}"))
    })?;
    builder.memory_provider(Box::new(arena));
    let mut jit = JITModule::new(builder);
    let imports = declare_imports(&mut jit)?;
    let built = compile_into(module, &mut jit, &imports, "")?;
    jit.finalize_definitions()
        .map_err(|error| map_module_err("finalize", error))?;
    let entry = jit.get_finalized_function(built.entry_id) as usize;
    let entry_simd = built
        .entry_simd_id
        .map(|id| jit.get_finalized_function(id) as usize);
    let init = built
        .init_id
        .map(|id| jit.get_finalized_function(id) as usize);
    let merge = built
        .merge_id
        .map(|id| jit.get_finalized_function(id) as usize);
    Ok(Code {
        module: jit,
        entry,
        entry_simd,
        init,
        merge,
        frames: built.frames,
        elided_checks: built.elided_checks,
        const_match_tables: built.const_match_tables,
        simd_outcome: built.simd_outcome,
    })
}
/// The Cranelift type of each scalar of a value of `ty`, in layout
/// order ([`layout::lanes`]).
pub(crate) fn word_types(module: &Module, ty: Type) -> Vec<types::Type> {
    layout::lanes(module, ty)
        .into_iter()
        .map(|lane| match lane {
            Lane::F32 => types::F32,
            Lane::F64 => types::F64,
            Lane::I32 => types::I32,
            Lane::I64 => types::I64,
        })
        .collect()
}

impl layout::Width for types::Type {
    fn width(self) -> u32 {
        self.bytes()
    }
}

/// An input's view as fixed for the length of a run.
#[derive(Clone, Copy)]
struct ViewOnce {
    /// The first word of the Field.
    words: Value,
    /// Bytes an element takes.
    element: Value,
    /// Extent along `x` and `y`.
    width: Value,
    height: Value,
    /// Largest valid coordinate on each axis.
    last_x: Value,
    last_y: Value,
    last_z: Value,
    /// The first element of the row this run is on, clamped into the
    /// Field as `sample` clamps.
    row: Value,
    /// Precomputed total elements (`width * height * depth`).
    count: Value,
    /// The last element, for an address over rows.
    last: Value,
    /// Where this element's words are, carried from element to element:
    /// `sample` steps along the row and stops at its end, the clamp.
    at: Option<Value>,
    /// The last element of the row, as an address: where `at` stops.
    end: Value,
}

/// Compact hoisted input view for `Kind::Scan` and `Kind::Function` where
/// hot `Rows` reads and inline `Op::Put` memory writes dominate (e.g. CPU/bus
/// simulators). Keeps register pressure minimal (`words`, `count`, `last`, and
/// dirty-tracking pointer only for writable memories).
#[derive(Clone, Copy)]
struct LightView {
    words: Value,
    element: Value,
    count: Value,
    last: Value,
    changed_bits: Option<Value>,
}

/// One function being translated.
struct Fx<'a, 'b, M: CraneliftModule> {
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    jit: &'a mut M,
    b: FunctionBuilder<'b>,
    ptr: types::Type,
    /// The function's place in the module (`f0`, `entry`), which names
    /// the tables it defines.
    name: String,
    /// The words of every value known at compile time, by id: literals
    /// and vectors, structs and arrays built from them.
    constants: HashMap<u32, Vec<u32>>,
    /// Values in the module's read-only data, by id: their address. An
    /// array taken from a constant table is one, so nested tables index
    /// in place.
    pointers: HashMap<u32, Value>,
    /// Where an array's words were stored to be indexed, and the block
    /// that stored them; later indexes in that block reuse the store.
    spilled: HashMap<u32, (Block, Value)>,
    /// The values the function indexes at a computed place, by id.
    indexed: std::collections::HashSet<u32>,
    /// Where each indexed value made by an instruction was stored, once,
    /// where it is made: its definition is above every index of it, so
    /// every index reads the one store, a loop's too.
    stored: HashMap<u32, Value>,
    /// The tables defined so far, by the id of the array they hold.
    tables: HashMap<u32, cranelift_codegen::ir::GlobalValue>,
    /// The words of every value, by id.
    values: Vec<Vec<Value>>,
    types: Vec<Type>,
    /// The words of each argument.
    args: Vec<Vec<Value>>,
    /// Enclosing loops: the carried words and the index.
    loops: Vec<(Vec<Value>, Value)>,
    /// A scan entry's carried words and step index, read by `Carried`
    /// and `Index` outside loops.
    scan: Option<(Vec<Value>, Value)>,
    ctx: Value,
    /// The entry's coordinates and output pointer.
    coords: Option<(Value, Value, Value, Value)>,
    calls: Vec<FuncRef>,
    fn_reg_return: &'a [bool],
    fn_uses_work: &'a [bool],
    linear: FuncRef,
    filtered: FuncRef,
    key: FuncRef,
    typed: FuncRef,
    button: FuncRef,
    put: FuncRef,
    put_rows: FuncRef,
    emit: FuncRef,
    unary: Vec<(Intrinsic, FuncRef)>,
    powf: FuncRef,
    atan2f: FuncRef,
    fmodf: FuncRef,
    /// `entelechy_jit_half`, which widens a half float.
    half: FuncRef,
    unary64: Vec<(Intrinsic, FuncRef)>,
    pow: FuncRef,
    atan2: FuncRef,
    fmod: FuncRef,
    /// Every input's view, read once before a map's run: words, element
    /// bytes, last `x`, and the run's row start. A read is then a clamp,
    /// a multiply and an add.
    settled_views: Vec<Option<ViewOnce>>,
    /// Compact hoisted views for hot inputs in `Kind::Scan` and `Kind::Function`.
    light_views: Vec<Option<LightView>>,
    /// Hoisted `ctx.views` pointer for `Kind::Scan` / `Kind::Function`.
    hoisted_views: Option<Value>,
    /// Run-invariant context values hoisted before `map_run`'s element loop.
    hoisted_ctx: Option<HoistedCtx>,
    /// Run-invariant `Op::Param(index)` values hoisted before `map_run`'s loop.
    hoisted_params: HashMap<u32, Vec<Value>>,
    /// Whether any instruction lowered into the current `map_run` body may
    /// record a failure into `ctx.error`. When false, the hot per-element loop
    /// skips the per-element error load and branch completely.
    may_fail: bool,
    scratch: StackSlot,
    flags: MemFlags,
    /// Memory flags for the context and views, which are read-only during
    /// an execution, so loops hoist their loads.
    settled: MemFlags,
    /// The loop iterations an element may run, when the module counts
    /// them; see [`entelechy_ir::Module::counts_work`].
    budget: Option<u32>,
    /// When the module counts: the element's iterations, in a register
    /// and written to the context around calls; the next count that
    /// needs a look (budget passed or block full); and the count at the
    /// last look, up to which blocks are the run's.
    work: Option<(Variable, Variable, Variable)>,
    /// Each finished loop's body iterations, by the loop's value, added
    /// by the spend after it.
    ran: HashMap<u32, Value>,
    /// A group's entry running its lanes: where each lane's state is.
    group: Option<GroupSlots>,
    /// In a group's lanes, the lane running.
    running: Option<Value>,
    /// First data-table allocation failure seen while lowering a function.
    failed: Option<CompileFailure>,
    /// Number of pure-constant dense `Op::Match` instructions lowered into
    /// branchless read-only lookup tables in this function.
    const_match_tables: usize,
}

/// Run-invariant context scalars loaded once before `map_run`'s element loop.
#[derive(Clone, Copy)]
struct HoistedCtx {
    views: Value,
    width: Value,
    height: Value,
    depth: Value,
    time: Value,
    clock: Value,
    rate: Value,
    window_x: Value,
    window_y: Value,
    scale: Value,
}

/// A group's lanes in stack slots, lane after lane: each lane's work and
/// work at its last look (a word each), whether it failed (a word), and
/// the lowest lane failed in the stretch with its failure's code and
/// element (three words); and lane 0's element.
#[derive(Clone, Copy)]
struct GroupSlots {
    size: u32,
    work: StackSlot,
    seen: StackSlot,
    failed: StackSlot,
    held: StackSlot,
    first: Value,
}

impl<'a, 'b, M: CraneliftModule> Fx<'a, 'b, M> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        module: &'a Module,
        safety: &'a entelechy_ir::proof::FunctionSafety,
        jit: &'a mut M,
        mut b: FunctionBuilder<'b>,
        imports: &Imports,
        functions: &[(FuncId, Signature)],
        fn_reg_return: &'a [bool],
        fn_uses_work: &'a [bool],
        ptr: types::Type,
        max_stride: usize,
    ) -> Self {
        let calls = functions
            .iter()
            .map(|(id, _)| jit.declare_func_in_func(*id, b.func))
            .collect();
        let import = |jit: &mut M, b: &mut FunctionBuilder<'b>, id: FuncId| {
            jit.declare_func_in_func(id, b.func)
        };
        let linear = import(jit, &mut b, imports.linear);
        let filtered = import(jit, &mut b, imports.filtered);
        let key = import(jit, &mut b, imports.key);
        let typed = import(jit, &mut b, imports.typed);
        let button = import(jit, &mut b, imports.button);
        let put = import(jit, &mut b, imports.put);
        let put_rows = import(jit, &mut b, imports.put_rows);
        let emit = import(jit, &mut b, imports.emit);
        let unary = imports
            .unary
            .iter()
            .map(|(intrinsic, id)| (*intrinsic, import(jit, &mut b, *id)))
            .collect();
        let powf = import(jit, &mut b, imports.powf);
        let atan2f = import(jit, &mut b, imports.atan2f);
        let fmodf = import(jit, &mut b, imports.fmodf);
        let half = import(jit, &mut b, imports.half);
        let unary64 = imports
            .unary64
            .iter()
            .map(|(intrinsic, id)| (*intrinsic, import(jit, &mut b, *id)))
            .collect();
        let pow = import(jit, &mut b, imports.pow);
        let atan2 = import(jit, &mut b, imports.atan2);
        let fmod = import(jit, &mut b, imports.fmod);
        let scratch = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_stride * 4) as u32,
            2,
        ));
        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        b.switch_to_block(entry_block);
        b.seal_block(entry_block);
        let ctx = b.block_params(entry_block)[0];
        Self {
            module,
            safety,
            jit,
            b,
            ptr,
            name: String::new(),
            constants: HashMap::new(),
            pointers: HashMap::new(),
            spilled: HashMap::new(),
            indexed: std::collections::HashSet::new(),
            stored: HashMap::new(),
            tables: HashMap::new(),
            values: Vec::new(),
            types: Vec::new(),
            args: Vec::new(),
            loops: Vec::new(),
            scan: None,
            ctx,
            coords: None,
            calls,
            fn_reg_return,
            fn_uses_work,
            linear,
            filtered,
            key,
            typed,
            button,
            put,
            put_rows,
            emit,
            unary,
            powf,
            atan2f,
            fmodf,
            half,
            unary64,
            pow,
            atan2,
            fmod,
            settled_views: Vec::new(),
            light_views: Vec::new(),
            hoisted_views: None,
            hoisted_ctx: None,
            hoisted_params: HashMap::new(),
            may_fail: false,
            scratch,
            flags: MemFlags::trusted(),
            settled: MemFlags::trusted().with_readonly(),
            budget: module.accounted().then_some(module.manifest.budget),
            work: None,
            ran: HashMap::new(),
            group: None,
            running: None,
            failed: None,
            const_match_tables: 0,
        }
    }

    /// Sets the count and the count at the last look, and from them the
    /// next look: the end of that block, or one past the budget.
    fn count_from(&mut self, work: Value, looked: Value) {
        let (Some(budget), Some((count, next, seen))) = (self.budget, self.work) else {
            return;
        };
        self.b.def_var(count, work);
        self.b.def_var(seen, looked);
        let block = self
            .b
            .ins()
            .bor_imm(looked, i64::from(entelechy_ir::WORK_BLOCK - 1));
        let block_end = self.b.ins().iadd_imm(block, 1);
        let past = self.i32c(i64::from(budget) + 1);
        let at = self.b.ins().umin(block_end, past);
        self.b.def_var(next, at);
    }

    /// Reads the count and the count at the last look from the context.
    fn load_count(&mut self) {
        if self.work.is_none() {
            return;
        }
        let work = self
            .b
            .ins()
            .load(types::I32, self.flags, self.ctx, offsets::WORK);
        let looked = self
            .b
            .ins()
            .load(types::I32, self.flags, self.ctx, offsets::LOOKED);
        self.count_from(work, looked);
    }

    /// Declares the count's registers and reads the count.
    fn begin_count(&mut self) {
        if self.budget.is_none() {
            return;
        }
        let count = self.b.declare_var(types::I32);
        let next = self.b.declare_var(types::I32);
        let looked = self.b.declare_var(types::I32);
        self.work = Some((count, next, looked));
        self.load_count();
    }

    /// The address of word `index` of a lane slot.
    fn lane_word(&mut self, slot: StackSlot, index: Value) -> Value {
        let base = self.b.ins().stack_addr(self.ptr, slot, 0);
        let wide = self.b.ins().uextend(self.ptr, index);
        let offset = self.b.ins().imul_imm(wide, 4);
        self.b.ins().iadd(base, offset)
    }

    /// A word stack slot of `words`.
    fn word_slot(&mut self, words: u32) -> StackSlot {
        self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            words * 4,
            2,
        ))
    }

    /// Runs `each` once for every lane, its index the block's parameter:
    /// a loop over the group's lanes.
    fn over_lanes(&mut self, size: u32, each: impl FnOnce(&mut Self, Value)) {
        let header = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(header, types::I32);
        let zero = self.i32c(0);
        self.b.ins().jump(header, &[zero.into()]);
        self.b.switch_to_block(header);
        let lane = self.b.block_params(header)[0];
        each(self, lane);
        let next = self.b.ins().iadd_imm(lane, 1);
        let last = self.i32c(i64::from(size));
        let done = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, next, last);
        self.b.ins().brif(done, exit, &[], header, &[next.into()]);
        self.b.seal_block(header);
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
    }

    /// A group's lanes laid out for its entry: none has worked or failed,
    /// none is held; lane 0 is the element the entry was called at.
    fn open_lanes(&mut self, size: u32) {
        let work = self.word_slot(size);
        let seen = self.word_slot(size);
        let failed = self.word_slot(size);
        let held = self.word_slot(3);
        let first = self.element_index();
        self.over_lanes(size, |fx, lane| {
            let zero = fx.i32c(0);
            for slot in [work, seen, failed] {
                let at = fx.lane_word(slot, lane);
                fx.b.ins().store(fx.flags, zero, at, 0);
            }
        });
        let none = self.i32c(i64::from(size));
        self.b.ins().stack_store(none, held, 0);
        self.group = Some(GroupSlots {
            size,
            work,
            seen,
            failed,
            held,
            first,
        });
    }

    /// Each lane's work short of a block, handed to the run as an
    /// element's is when it ends.
    fn settle_lanes(&mut self) {
        let Some(group) = self.group else {
            return;
        };
        if self.work.is_none() {
            return;
        }
        let mask = i64::from(entelechy_ir::WORK_BLOCK - 1);
        self.over_lanes(group.size, |fx, lane| {
            let at = fx.lane_word(group.work, lane);
            let work = fx.b.ins().load(types::I32, fx.flags, at, 0);
            let short = fx.b.ins().band_imm(work, mask);
            let short = fx.b.ins().uextend(types::I64, short);
            let left = fx.b.ins().load(types::I64, fx.flags, fx.ctx, offsets::LEFT);
            let left = fx.b.ins().iadd(left, short);
            fx.b.ins().store(fx.flags, left, fx.ctx, offsets::LEFT);
        });
    }

    /// [`Op::Lanes`]: the body once for each lane not failed, as that lane
    /// (its element's place, its work), its result the lane's element of
    /// the array; a lane that fails is marked, the lowest held with its
    /// failure, and the context's failure cleared for the next.
    fn lanes(
        &mut self,
        id: entelechy_ir::ValueId,
        ty: Type,
        body: &entelechy_ir::Block,
    ) -> Vec<Value> {
        let group = self.group.expect("lanes run in a group's entry");
        let size = group.size;
        let array_types = word_types(self.module, ty);
        let element_types = array_types[..array_types.len() / size as usize].to_vec();
        let stride = byte_size(&element_types) as i64;
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            byte_size(&array_types).max(4),
            3,
        ));
        let header = self.b.create_block();
        let run = self.b.create_block();
        let failed = self.b.create_block();
        let latch = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(header, types::I32);
        self.b.append_block_param(latch, types::I32);
        let zero = self.i32c(0);
        self.b.ins().jump(header, &[zero.into()]);
        self.b.switch_to_block(header);
        let lane = self.b.block_params(header)[0];
        let flag_at = self.lane_word(group.failed, lane);
        let flag = self.b.ins().load(types::I32, self.flags, flag_at, 0);
        self.b.ins().brif(flag, latch, &[lane.into()], run, &[]);
        self.b.switch_to_block(run);
        self.b.seal_block(run);
        // The lane's place: its element in the domain, `x` fastest.
        let element = self.b.ins().iadd(group.first, lane);
        let width = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::WIDTH);
        let height = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::HEIGHT);
        let x = self.b.ins().urem(element, width);
        let row = self.b.ins().udiv(element, width);
        let y = self.b.ins().urem(row, height);
        let z = self.b.ins().udiv(row, height);
        let around = self.coords;
        let out = around.expect("the entry's place").3;
        self.coords = Some((x, y, z, out));
        let running = self.running.replace(lane);
        let counted = self.work.is_some();
        let (work_at, seen_at) = if counted {
            let work_at = self.lane_word(group.work, lane);
            let seen_at = self.lane_word(group.seen, lane);
            let work = self.b.ins().load(types::I32, self.flags, work_at, 0);
            let seen = self.b.ins().load(types::I32, self.flags, seen_at, 0);
            self.count_from(work, seen);
            (Some(work_at), Some(seen_at))
        } else {
            (None, None)
        };
        self.block(&body.body);
        let words = self.words(&body.result);
        let base = self.b.ins().stack_addr(self.ptr, slot, 0);
        let wide = self.b.ins().uextend(self.ptr, lane);
        let offset = self.b.ins().imul_imm(wide, stride);
        let at = self.b.ins().iadd(base, offset);
        for (word, offset) in words.iter().zip(byte_offsets(&element_types)) {
            self.b.ins().store(self.flags, *word, at, offset as i32);
        }
        if let (Some((count, _, seen)), Some(work_at), Some(seen_at)) =
            (self.work, work_at, seen_at)
        {
            let work = self.b.use_var(count);
            let looked = self.b.use_var(seen);
            self.b.ins().store(self.flags, work, work_at, 0);
            self.b.ins().store(self.flags, looked, seen_at, 0);
        }
        let error = self
            .b
            .ins()
            .load(types::I32, self.flags, self.ctx, offsets::ERROR);
        self.b.ins().brif(error, failed, &[], latch, &[lane.into()]);
        self.b.switch_to_block(failed);
        self.b.seal_block(failed);
        let one = self.i32c(1);
        self.b.ins().store(self.flags, one, flag_at, 0);
        let held_lane = self.b.ins().stack_load(types::I32, group.held, 0);
        let held_code = self.b.ins().stack_load(types::I32, group.held, 4);
        let held_element = self.b.ins().stack_load(types::I32, group.held, 8);
        let lower = self.b.ins().icmp(IntCC::UnsignedLessThan, lane, held_lane);
        let lane_kept = self.b.ins().select(lower, lane, held_lane);
        let code_kept = self.b.ins().select(lower, error, held_code);
        let element_kept = self.b.ins().select(lower, element, held_element);
        self.b.ins().stack_store(lane_kept, group.held, 0);
        self.b.ins().stack_store(code_kept, group.held, 4);
        self.b.ins().stack_store(element_kept, group.held, 8);
        let clear = self.i32c(0);
        self.b
            .ins()
            .store(self.flags, clear, self.ctx, offsets::ERROR);
        self.b.ins().jump(latch, &[lane.into()]);
        self.b.switch_to_block(latch);
        self.b.seal_block(latch);
        let lane = self.b.block_params(latch)[0];
        let next = self.b.ins().iadd_imm(lane, 1);
        let last = self.i32c(i64::from(size));
        let done = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, next, last);
        self.b.ins().brif(done, exit, &[], header, &[next.into()]);
        self.b.seal_block(header);
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
        self.coords = around;
        self.running = running;
        // Indexed where the lanes left it.
        let base = self.b.ins().stack_addr(self.ptr, slot, 0);
        self.stored.insert(id.0, base);
        array_types
            .iter()
            .zip(byte_offsets(&array_types))
            .map(|(word_type, offset)| self.b.ins().stack_load(*word_type, slot, offset as i32))
            .collect()
    }

    /// [`Op::Meet`]: once a lane is held, the run fails with it, its
    /// element named, and the entry returns.
    fn meet(&mut self) -> Vec<Value> {
        let group = self.group.expect("a group's entry meets");
        let held_lane = self.b.ins().stack_load(types::I32, group.held, 0);
        let last = self.i32c(i64::from(group.size));
        let any = self.b.ins().icmp(IntCC::UnsignedLessThan, held_lane, last);
        let fail = self.b.create_block();
        let go_on = self.b.create_block();
        self.b.ins().brif(any, fail, &[], go_on, &[]);
        self.b.switch_to_block(fail);
        self.b.seal_block(fail);
        let code = self.b.ins().stack_load(types::I32, group.held, 4);
        let element = self.b.ins().stack_load(types::I32, group.held, 8);
        self.b
            .ins()
            .store(self.flags, code, self.ctx, offsets::ERROR);
        self.b
            .ins()
            .store(self.flags, element, self.ctx, offsets::ERROR_AT);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(go_on);
        self.b.seal_block(go_on);
        vec![self.i32c(1)]
    }

    /// [`Op::Spend`]: adds the finished loop's body iterations to the
    /// count.
    fn spend(&mut self, ran: Value) -> Value {
        if let Some((count, _, _)) = self.work {
            let before = self.b.use_var(count);
            let work = self.b.ins().iadd(before, ran);
            self.b.def_var(count, work);
        }
        ran
    }

    /// [`Op::Look`]: a compare until the count reaches the end of the
    /// last block looked in or passes the budget. Past the budget the
    /// element fails; blocks filled since the last look are added to the
    /// run's total, and past that total the run fails and the count is
    /// set past the budget so later looks fail too. Gives the `Bool`
    /// word of whether the element must stop.
    fn look(&mut self) -> Value {
        let (Some(budget), Some((count, next, seen))) = (self.budget, self.work) else {
            return self.i32c(0);
        };
        let work = self.b.use_var(count);
        let look_at = self.b.use_var(next);
        let due = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, work, look_at);
        let (slow, spend, spent, resume, after) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.append_block_param(after, types::I32);
        let (no, yes) = (self.i32c(0), self.i32c(1));
        self.b.ins().brif(due, slow, &[], after, &[no.into()]);
        self.b.switch_to_block(slow);
        self.b.seal_block(slow);
        let over = self
            .b
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, work, i64::from(budget));
        self.fail_if(over, EXHAUSTED);
        self.b.ins().brif(over, after, &[yes.into()], spend, &[]);
        self.b.switch_to_block(spend);
        self.b.seal_block(spend);
        let looked = self.b.use_var(seen);
        let shift = i64::from(entelechy_ir::WORK_BLOCK.trailing_zeros());
        let filled_now = self.b.ins().ushr_imm(work, shift);
        let filled_before = self.b.ins().ushr_imm(looked, shift);
        let filled = self.b.ins().isub(filled_now, filled_before);
        let blocks = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::RUN_BLOCKS);
        let limit = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::RUN_LIMIT);
        let handed = self.b.ins().atomic_rmw(
            types::I32,
            MemFlags::trusted(),
            AtomicRmwOp::Add,
            blocks,
            filled,
        );
        let total = self.b.ins().iadd(handed, filled);
        let passed = self.b.ins().icmp(IntCC::UnsignedGreaterThan, total, limit);
        self.fail_if(passed, OVERRUN);
        self.b.ins().brif(passed, spent, &[], resume, &[]);
        self.b.switch_to_block(spent);
        self.b.seal_block(spent);
        let past = self.i32c(i64::from(budget) + 1);
        self.b.def_var(count, past);
        let yes = self.i32c(1);
        self.b.ins().jump(after, &[yes.into()]);
        self.b.switch_to_block(resume);
        self.b.seal_block(resume);
        self.count_from(work, work);
        let no = self.i32c(0);
        self.b.ins().jump(after, &[no.into()]);
        self.b.switch_to_block(after);
        self.b.seal_block(after);
        self.b.block_params(after)[0]
    }

    /// Writes the count and the count at the last look to the context.
    fn store_count(&mut self) {
        if let Some((count, _, seen)) = self.work {
            let held = self.b.use_var(count);
            self.b
                .ins()
                .store(self.flags, held, self.ctx, offsets::WORK);
            let looked = self.b.use_var(seen);
            self.b
                .ins()
                .store(self.flags, looked, self.ctx, offsets::LOOKED);
        }
    }

    /// Translates a whole function: arguments, body and return. `place`
    /// is its name in the module (`f0`, `entry`), its tables' names begin
    /// with it: two functions of one name each define their own.
    fn function(
        mut self,
        function: &Function,
        kind: Kind,
        place: &str,
    ) -> Result<usize, CompileFailure> {
        let slots = function.slot_count();
        self.name = place.to_string();
        self.values = vec![Vec::new(); slots];
        self.types = vec![Type::Float; slots];
        self.indexed = indexed(&function.body);
        let block = self.b.current_block().expect("entry block");
        let params: Vec<Value> = self.b.block_params(block).to_vec();
        let needs_work = match kind {
            Kind::Function(index) => self.fn_uses_work[index],
            _ => true,
        };
        if needs_work {
            self.begin_count();
        }
        if kind == Kind::Map {
            return self.map_run(function, &params);
        }
        let mut reg_return = false;
        let out = match kind {
            Kind::Map => unreachable!("a map's entry walks its run"),
            Kind::Scan => {
                // The step's coordinates are its index, as in the
                // interpreter; the carried words are loaded once.
                let zero = self.i32c(0);
                self.coords = Some((params[1], zero, zero, params[3]));
                let carried_types = word_types(self.module, function.result_type());
                let carried = self.loads(&carried_types, self.flags, params[2], 0);
                self.scan = Some((carried, params[1]));
                self.settle_light_views(&function.body, true);
                Some(params[3])
            }
            Kind::Function(index) => {
                reg_return = self.fn_reg_return[index];
                let mut cursor = if reg_return { 1 } else { 2 };
                for arg in &function.args {
                    let n = word_types(self.module, *arg).len();
                    self.args.push(params[cursor..cursor + n].to_vec());
                    cursor += n;
                }
                self.settle_light_views(&function.body, false);
                if reg_return { None } else { Some(params[1]) }
            }
            Kind::Init => Some(params[1]),
            Kind::Merge => {
                for (arg, pointer) in function.args.iter().zip([params[1], params[2]]) {
                    let tys = word_types(self.module, *arg);
                    let words = self.loads(&tys, self.flags, pointer, 0);
                    self.args.push(words);
                }
                Some(params[3])
            }
        };
        self.block(&function.body);
        if reg_return {
            let ret: Vec<Value> = function
                .results
                .iter()
                .flat_map(|r| self.values[r.0 as usize].iter().copied())
                .collect();
            self.store_count();
            self.b.ins().return_(&ret);
        } else {
            let out = out.expect("non-register-return function has output pointer");
            let mut offset = 0i32;
            for result in &function.results {
                for word in self.values[result.0 as usize].clone() {
                    self.b.ins().store(self.flags, word, out, offset);
                    offset += self.b.func.dfg.value_type(word).bytes() as i32;
                }
            }
            self.store_count();
            self.b.ins().return_(&[]);
        }
        self.b.finalize();
        match self.failed {
            Some(err) => Err(err),
            None => Ok(self.const_match_tables),
        }
    }

    /// A map's entry: the body in a loop over the given run of elements,
    /// with loop-invariant reads hoisted.
    fn map_run(mut self, function: &Function, params: &[Value]) -> Result<usize, CompileFailure> {
        let (x0, y, z, count, out0) = (params[1], params[2], params[3], params[4], params[5]);
        // A group's lanes are elements in rows of their own: each reads
        // at its own place.
        let group = match self.module.manifest.mode {
            entelechy_ir::Mode::Group { size } => Some(size),
            _ => None,
        };
        let exit = self.b.create_block();
        let mut row_hoisted = std::collections::HashSet::new();
        if group.is_none() {
            // Skip pre-loop setup and row-invariant hoisting when `count == 0`.
            let setup_block = self.b.create_block();
            let non_empty = self.b.ins().icmp_imm(IntCC::NotEqual, count, 0);
            self.b.ins().brif(non_empty, setup_block, &[], exit, &[]);
            self.b.switch_to_block(setup_block);
            self.b.seal_block(setup_block);
            self.settle_views(y, z);
            self.hoist_map_invariants(&function.body);
            row_hoisted = self.hoist_row_invariants(&function.body, y, z);
        } else {
            self.may_fail = true;
        }
        if self.work.is_some() {
            self.may_fail = true;
        }
        let header = self.b.create_block();
        let body_block = self.b.create_block();
        self.b.append_block_param(header, types::I32);
        self.b.append_block_param(header, self.ptr);
        // Where each input's first element is, for the run's first `x`.
        let mut first: Vec<BlockArg> = vec![self.i32c(0).into(), out0.into()];
        let settled = self.settled_views.clone();
        for view in settled.iter().flatten() {
            self.b.append_block_param(header, self.ptr);
            let cx = self.b.ins().umin(x0, view.last_x);
            let index = self.b.ins().iadd(view.row, cx);
            let bytes = self.b.ins().imul(index, view.element);
            let offset = self.b.ins().uextend(self.ptr, bytes);
            let at = self.b.ins().iadd(view.words, offset);
            first.push(at.into());
        }
        self.b.ins().jump(header, &first);
        self.b.switch_to_block(header);
        let header_params = self.b.block_params(header).to_vec();
        let taken = header_params[0];
        let out = header_params[1];
        for (slot, at) in self
            .settled_views
            .iter_mut()
            .flatten()
            .zip(header_params[2..].iter())
        {
            slot.at = Some(*at);
        }
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, taken, count);
        self.b.ins().brif(more, body_block, &[], exit, &[]);
        self.b.switch_to_block(body_block);
        self.b.seal_block(body_block);
        let x = self.b.ins().iadd(x0, taken);
        self.coords = Some((x, y, z, out));
        // Every element starts its work anew.
        if self.budget.is_some() {
            let zero = self.i32c(0);
            self.count_from(zero, zero);
        }
        if let Some(size) = group {
            self.open_lanes(size);
        }
        if row_hoisted.is_empty() {
            self.block(&function.body);
        } else {
            for instruction in &function.body {
                if row_hoisted.contains(&instruction.id.0) {
                    continue;
                }
                self.lower_and_record(instruction);
            }
        }
        let mut offset = 0i32;
        for result in &function.results {
            for word in self.values[result.0 as usize].clone() {
                self.b.ins().store(self.flags, word, out, offset);
                offset += self.b.func.dfg.value_type(word).bytes() as i32;
            }
        }
        // The element's partial block after its last look is held for the
        // run; a group's, each lane's.
        if group.is_some() {
            self.settle_lanes();
        } else if let Some((count, _, _)) = self.work {
            let held = self.b.use_var(count);
            let short = self
                .b
                .ins()
                .band_imm(held, i64::from(entelechy_ir::WORK_BLOCK - 1));
            let short = self.b.ins().uextend(types::I64, short);
            let left = self
                .b
                .ins()
                .load(types::I64, self.flags, self.ctx, offsets::LEFT);
            let left = self.b.ins().iadd(left, short);
            self.b
                .ins()
                .store(self.flags, left, self.ctx, offsets::LEFT);
        }
        // A failure stops the run at the failing element, which the
        // caller names. When no instruction in the body can fail, skip the
        // per-element `ctx.error` load and branch completely.
        let next = self.b.ins().iadd_imm(taken, 1);
        let step = self.b.ins().iadd_imm(out, i64::from(offset));
        // Every input steps one element and stops at its row's end, the
        // clamp of an `x` past the edge.
        let views = self.settled_views.clone();
        let mut again: Vec<BlockArg> = vec![next.into(), step.into()];
        for view in views.iter().flatten() {
            let at = view.at.expect("the run carries every input's place");
            let element = self.b.ins().uextend(self.ptr, view.element);
            let moved = self.b.ins().iadd(at, element);
            let held = self.b.ins().umin(moved, view.end);
            again.push(held.into());
        }
        if self.may_fail {
            let failed = self.b.create_block();
            self.b.append_block_param(failed, types::I32);
            let error = self
                .b
                .ins()
                .load(types::I32, self.flags, self.ctx, offsets::ERROR);
            let stop = self.b.ins().icmp_imm(IntCC::NotEqual, error, 0);
            self.b.ins().brif(stop, failed, &[x.into()], header, &again);
            self.b.seal_block(header);
            self.b.switch_to_block(failed);
            self.b.seal_block(failed);
            // A group's failure names its element where its lanes met.
            if group.is_none() {
                let at = self.b.block_params(failed)[0];
                self.b
                    .ins()
                    .store(self.flags, at, self.ctx, offsets::ERROR_AT);
            }
            self.b.ins().jump(exit, &[]);
        } else {
            self.b.ins().jump(header, &again);
            self.b.seal_block(header);
        }
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
        self.b.ins().return_(&[]);
        self.b.finalize();
        match self.failed {
            Some(err) => Err(err),
            None => Ok(self.const_match_tables),
        }
    }

    fn block(&mut self, instructions: &[Instruction]) {
        for instruction in instructions {
            self.lower_and_record(instruction);
        }
    }

    fn lower_and_record(&mut self, instruction: &Instruction) {
        self.types[instruction.id.0 as usize] = instruction.ty;
        let words = self.instruction(instruction);
        self.values[instruction.id.0 as usize] = words;
        self.note_constant(instruction);
        let id = instruction.id.0;
        // In memory already: a table, a constant record, or stored.
        let in_memory = self.pointers.contains_key(&id)
            || self.stored.contains_key(&id)
            || (self.constants.contains_key(&id) && matches!(instruction.ty, Type::Struct(_)));
        if self.indexed.contains(&id) && !in_memory {
            let address = self.store_words(instruction.id);
            self.stored.insert(id, address);
        }
    }

    /// Computes and emits top-level pure, fault-free `x`-invariant instructions
    /// once before `map_run`'s scanline loop (e.g. `at(state, 0)`, camera basis
    /// `sin`/`cos`/`cross`/`normalize`, `coord().y`/`coord().z` row math).
    fn hoist_row_invariants(
        &mut self,
        body: &[Instruction],
        y: Value,
        z: Value,
    ) -> std::collections::HashSet<u32> {
        let pure_fns = pure_row_inv_functions(self.module);
        let mut row_inv = std::collections::HashSet::<u32>::new();
        let mut coord_ids = std::collections::HashSet::<u32>::new();
        let mut icoord_ids = std::collections::HashSet::<u32>::new();
        let mut coord_yz = HashMap::<u32, (u32, bool)>::new();
        let mut hoisted = std::collections::HashSet::<u32>::new();
        let mut total_words = 0usize;
        const MAX_INST_WORDS: usize = 32;
        const MAX_TOTAL_WORDS: usize = 128;

        for inst in body {
            let id = inst.id.0;
            if matches!(inst.op, Op::Coord) {
                coord_ids.insert(id);
                continue;
            }
            if let Op::Intrinsic(Intrinsic::ToInt, ref args) = inst.op
                && args.len() == 1
                && coord_ids.contains(&args[0].0)
            {
                icoord_ids.insert(id);
                continue;
            }
            if let Op::Extract(src, field @ (1 | 2)) = inst.op
                && (coord_ids.contains(&src.0) || icoord_ids.contains(&src.0))
                && total_words < MAX_TOTAL_WORDS
            {
                row_inv.insert(id);
                coord_yz.insert(id, (field, icoord_ids.contains(&src.0)));
                total_words += 1;
                continue;
            }
            let nwords = word_types(self.module, inst.ty).len();
            if nwords > MAX_INST_WORDS || total_words + nwords > MAX_TOTAL_WORDS {
                continue;
            }
            if inst_is_row_invariant(inst, &row_inv, &pure_fns) {
                row_inv.insert(id);
                total_words += nwords;
            }
        }

        if row_inv.is_empty() {
            return hoisted;
        }
        let mut y_f32: Option<Value> = None;
        let mut z_f32: Option<Value> = None;
        let mut y_i32: Option<Value> = None;
        let mut z_i32: Option<Value> = None;
        for inst in body {
            let id = inst.id.0;
            if !row_inv.contains(&id) {
                continue;
            }
            if let Some(&(field, is_int)) = coord_yz.get(&id) {
                self.types[id as usize] = inst.ty;
                let v = if field == 1 {
                    let yf = *y_f32.get_or_insert_with(|| self.u32_to_f32(y));
                    if is_int {
                        *y_i32.get_or_insert_with(|| self.b.ins().fcvt_to_sint_sat(types::I32, yf))
                    } else {
                        yf
                    }
                } else {
                    let zf = *z_f32.get_or_insert_with(|| self.u32_to_f32(z));
                    if is_int {
                        *z_i32.get_or_insert_with(|| self.b.ins().fcvt_to_sint_sat(types::I32, zf))
                    } else {
                        zf
                    }
                };
                self.values[id as usize] = vec![v];
                hoisted.insert(id);
                continue;
            }
            self.lower_and_record(inst);
            hoisted.insert(id);
        }
        hoisted
    }

    /// A value's words stored in a stack slot of their own, and its
    /// address.
    fn store_words(&mut self, id: entelechy_ir::ValueId) -> Value {
        let words = self.words(&id);
        let types = word_types(self.module, self.ty(&id));
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            byte_size(&types).max(4),
            3,
        ));
        for (word, at) in words.iter().zip(byte_offsets(&types)) {
            self.b.ins().stack_store(*word, slot, at as i32);
        }
        self.b.ins().stack_addr(self.ptr, slot, 0)
    }

    /// Records a value's words when known at compile time: a literal, or
    /// a construction or extraction of known words.
    fn note_constant(&mut self, instruction: &Instruction) {
        let id = instruction.id.0;
        // Tables hold 32-bit words; a value with a 64-bit lane is built
        // in registers.
        if holds_wide(self.module, instruction.ty) || instruction_reads_wide(self, &instruction.op)
        {
            return;
        }
        let words = match &instruction.op {
            Op::Const(value) => Some(value.words()),
            // A float vector from Int literals converts them, so only
            // all-float parts give known words.
            Op::Construct(parts)
                if instruction.ty.components().is_none()
                    || parts.iter().all(|part| self.ty(part) == Type::Float) =>
            {
                parts
                    .iter()
                    .map(|part| self.constants.get(&part.0).cloned())
                    .collect::<Option<Vec<_>>>()
                    .map(|parts| parts.concat())
            }
            Op::Extract(source, component) => self.constants.get(&source.0).and_then(|words| {
                let (start, n) = match self.ty(source) {
                    Type::Struct(index) => (
                        field_offset(self.module, index, *component as usize),
                        word_types(self.module, instruction.ty).len(),
                    ),
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        (*component as usize * n, n)
                    }
                    _ => (*component as usize, 1),
                };
                words.get(start..start + n).map(<[u32]>::to_vec)
            }),
            _ => None,
        };
        if let Some(words) = words {
            self.constants.insert(id, words);
        }
    }

    /// The address of a constant array's words in read-only data,
    /// defined once per array, named after the function's place in the
    /// module and the value.
    fn table(&mut self, id: u32) -> Value {
        let global = match self.tables.get(&id) {
            Some(global) => *global,
            None => {
                let words = self.constants.get(&id).cloned().unwrap_or_default();
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let name = format!("{}.{id}", self.name);
                let data = match self.jit.declare_data(&name, Linkage::Local, false, false) {
                    Ok(data) => data,
                    Err(error) => {
                        if self.failed.is_none() {
                            self.failed = Some(map_module_err(&name, error));
                        }
                        return self.b.ins().iconst(self.ptr, 0);
                    }
                };
                let mut description = DataDescription::new();
                description.define(bytes.into_boxed_slice());
                if let Err(error) = self.jit.define_data(data, &description) {
                    if self.failed.is_none() {
                        self.failed = Some(map_module_err(&name, error));
                    }
                    return self.b.ins().iconst(self.ptr, 0);
                }
                let global = self.jit.declare_data_in_func(data, self.b.func);
                self.tables.insert(id, global);
                global
            }
        };
        self.b.ins().global_value(self.ptr, global)
    }

    /// Emits a read-only lookup table for a pure-constant dense `Op::Match`
    /// and returns its base address.
    fn emit_const_match_table(&mut self, id: u32, table: &ConstMatchTable) -> Value {
        let bytes: Vec<u8> = table.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let name = format!("{}.m{id}", self.name);
        let data = match self.jit.declare_data(&name, Linkage::Local, false, false) {
            Ok(data) => data,
            Err(error) => {
                if self.failed.is_none() {
                    self.failed = Some(map_module_err(&name, error));
                }
                return self.b.ins().iconst(self.ptr, 0);
            }
        };
        let mut description = DataDescription::new();
        description.set_align(4);
        description.define(bytes.into_boxed_slice());
        if let Err(error) = self.jit.define_data(data, &description) {
            if self.failed.is_none() {
                self.failed = Some(map_module_err(&name, error));
            }
            return self.b.ins().iconst(self.ptr, 0);
        }
        let global = self.jit.declare_data_in_func(data, self.b.func);
        self.b.ins().global_value(self.ptr, global)
    }

    fn words(&self, id: &entelechy_ir::ValueId) -> Vec<Value> {
        self.values[id.0 as usize].clone()
    }

    fn ty(&self, id: &entelechy_ir::ValueId) -> Type {
        self.types[id.0 as usize]
    }

    fn f32c(&mut self, v: f32) -> Value {
        self.b.ins().f32const(v)
    }

    fn i32c(&mut self, v: i64) -> Value {
        self.b.ins().iconst(types::I32, v)
    }

    /// `Bool` word from a condition.
    fn word_of(&mut self, cond: Value) -> Value {
        self.b.ins().uextend(types::I32, cond)
    }

    /// Condition from a `Bool` word.
    fn cond_of(&mut self, word: Value) -> Value {
        self.b.ins().icmp_imm(IntCC::NotEqual, word, 0)
    }

    /// Records the first integer failure when `cond` holds.
    /// Routes the rare failure store through a cold out-of-line block so the
    /// hot non-failing path executes zero memory traffic to `ctx.error` and
    /// breaks cross-instruction store-to-load forwarding stalls across `+`/`-`/`*`.
    fn fail_if(&mut self, cond: Value, code: i64) {
        self.may_fail = true;
        let fail_blk = self.b.create_block();
        let cont_blk = self.b.create_block();
        self.b.set_cold_block(fail_blk);
        self.b.ins().brif(cond, fail_blk, &[], cont_blk, &[]);
        self.b.switch_to_block(fail_blk);
        self.b.seal_block(fail_blk);
        let current = self
            .b
            .ins()
            .load(types::I32, self.flags, self.ctx, offsets::ERROR);
        let none = self.b.ins().icmp_imm(IntCC::Equal, current, 0);
        let code_v = self.i32c(code);
        let next = self.b.ins().select(none, code_v, current);
        self.b
            .ins()
            .store(self.flags, next, self.ctx, offsets::ERROR);
        self.b.ins().jump(cont_blk, &[]);
        self.b.switch_to_block(cont_blk);
        self.b.seal_block(cont_blk);
    }

    /// `float`, `int`, `double` or `long` where a 64-bit kind is on
    /// either side, componentwise.
    fn conversion(
        &mut self,
        intrinsic: Intrinsic,
        args: &[entelechy_ir::ValueId],
        words: &[Value],
    ) -> Vec<Value> {
        let from = self.ty(&args[0]).scalar().unwrap_or(Type::Float);
        let to = match intrinsic {
            Intrinsic::ToFloat => types::F32,
            Intrinsic::ToInt => types::I32,
            Intrinsic::ToDouble => types::F64,
            _ => types::I64,
        };
        words.iter().map(|v| self.convert(*v, from, to)).collect()
    }

    /// A scalar of kind `from` as one of Cranelift type `to`: a float
    /// truncates toward zero and saturates (a NaN is zero), a long wraps
    /// to an int, and a `Bool` is 0 or 1.
    fn convert(&mut self, v: Value, from: Type, to: types::Type) -> Value {
        let have = self.b.func.dfg.value_type(v);
        let float = matches!(from, Type::Float | Type::Double);
        match (float, to.is_float()) {
            (true, true) if have == to => v,
            (true, true) if to == types::F64 => self.b.ins().fpromote(to, v),
            (true, true) => self.b.ins().fdemote(to, v),
            (true, false) => self.b.ins().fcvt_to_sint_sat(to, v),
            (false, true) => self.b.ins().fcvt_from_sint(to, v),
            (false, false) if have == to => v,
            (false, false) if to.bits() > have.bits() => self.b.ins().sextend(to, v),
            (false, false) => self.b.ins().ireduce(to, v),
        }
    }

    fn is_nan(&mut self, v: Value) -> Value {
        self.b.ins().fcmp(FloatCC::Unordered, v, v)
    }

    /// `min` by `entelechy_rules::min_f32`: the other operand when one is NaN,
    /// and of two equal zeros the negative (Cranelift's `fmin` orders the
    /// zeros; the NaN is replaced here).
    fn fmin(&mut self, a: Value, b: Value) -> Value {
        let m = self.b.ins().fmin(a, b);
        self.nan_gives_way(a, b, m)
    }

    /// `max` by `entelechy_rules::max_f32`: of two equal zeros the positive.
    fn fmax(&mut self, a: Value, b: Value) -> Value {
        let m = self.b.ins().fmax(a, b);
        self.nan_gives_way(a, b, m)
    }

    /// `m`, unless `a` or `b` is NaN: then the other.
    fn nan_gives_way(&mut self, a: Value, b: Value, m: Value) -> Value {
        let b_nan = self.is_nan(b);
        let m = self.b.ins().select(b_nan, a, m);
        let a_nan = self.is_nan(a);
        self.b.ins().select(a_nan, b, m)
    }

    /// Componentwise over two operands, a one-word operand broadcast.
    fn zip2(
        &mut self,
        a: &[Value],
        b: &[Value],
        mut f: impl FnMut(&mut Self, Value, Value) -> Value,
    ) -> Vec<Value> {
        let n = a.len().max(b.len());
        (0..n)
            .map(|k| {
                let x = if a.len() == 1 { a[0] } else { a[k] };
                let y = if b.len() == 1 { b[0] } else { b[k] };
                f(self, x, y)
            })
            .collect()
    }

    fn zip3(
        &mut self,
        a: &[Value],
        b: &[Value],
        c: &[Value],
        mut f: impl FnMut(&mut Self, Value, Value, Value) -> Value,
    ) -> Vec<Value> {
        let n = a.len().max(b.len()).max(c.len());
        (0..n)
            .map(|k| {
                let x = if a.len() == 1 { a[0] } else { a[k] };
                let y = if b.len() == 1 { b[0] } else { b[k] };
                let z = if c.len() == 1 { c[0] } else { c[k] };
                f(self, x, y, z)
            })
            .collect()
    }

    /// Loads scalars of the given types from the scratch slot.
    fn load_scratch(&mut self, tys: &[types::Type]) -> Vec<Value> {
        let base = self.b.ins().stack_addr(self.ptr, self.scratch, 0);
        self.loads(tys, self.flags, base, 0)
    }

    /// Scalars of the given types laid end to end at `base + offset`.
    fn loads(
        &mut self,
        tys: &[types::Type],
        flags: MemFlags,
        base: Value,
        offset: i32,
    ) -> Vec<Value> {
        tys.iter()
            .zip(byte_offsets(tys))
            .map(|(t, at)| self.b.ins().load(*t, flags, base, offset + at as i32))
            .collect()
    }

    /// Stores values end to end at `base`, each at its own size.
    fn stores(&mut self, words: &[Value], flags: MemFlags, base: Value) {
        let mut at = 0i32;
        for word in words {
            self.b.ins().store(flags, *word, base, at);
            at += self.b.func.dfg.value_type(*word).bytes() as i32;
        }
    }

    /// A float constant of `like`'s width.
    fn fconst(&mut self, like: Value, v: f64) -> Value {
        if self.b.func.dfg.value_type(like) == types::F64 {
            self.b.ins().f64const(v)
        } else {
            self.b.ins().f32const(v as f32)
        }
    }

    /// An integer constant of `like`'s width.
    fn iconst(&mut self, like: Value, v: i64) -> Value {
        let t = self.b.func.dfg.value_type(like);
        self.b.ins().iconst(t, v)
    }

    /// The running element's index over the domain, `element()`: rows of
    /// every layer in turn.
    fn element_index(&mut self) -> Value {
        let (x, y, z, _) = self.coords.expect("entry point");
        let (w, h) = match self.hoisted_ctx {
            Some(c) => (c.width, c.height),
            None => (
                self.b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::WIDTH),
                self.b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::HEIGHT),
            ),
        };
        let zh = self.b.ins().imul(z, h);
        let row = self.b.ins().iadd(zh, y);
        let base = self.b.ins().imul(row, w);
        self.b.ins().iadd(base, x)
    }

    /// Loads run-invariant context fields and referenced `Op::Param` scalars
    /// once before `map_run`'s element loop.
    fn hoist_map_invariants(&mut self, body: &[Instruction]) {
        fn collect_params(body: &[Instruction], used: &mut Vec<(u32, Type)>) {
            for inst in body {
                if let Op::Param(index) = inst.op
                    && !used.iter().any(|(i, _)| *i == index)
                {
                    used.push((index, inst.ty));
                }
                inst.op
                    .for_each_block(|block| collect_params(&block.body, used));
            }
        }
        let views = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::VIEWS);
        let width = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::WIDTH);
        let height = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::HEIGHT);
        let depth = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::DEPTH);
        let time = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::TIME);
        let clock = self
            .b
            .ins()
            .load(types::F64, self.settled, self.ctx, offsets::CLOCK);
        let rate = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::RATE);
        let window_x = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WINDOW);
        let window_y = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WINDOW + 4);
        let scale = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::SCALE);
        self.hoisted_ctx = Some(HoistedCtx {
            views,
            width,
            height,
            depth,
            time,
            clock,
            rate,
            window_x,
            window_y,
            scale,
        });

        let mut used_params = Vec::new();
        collect_params(body, &mut used_params);
        if used_params.is_empty() {
            return;
        }
        let base = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::PARAMS);
        for (index, ty) in used_params {
            let tys = word_types(self.module, ty);
            // Only hoist compact parameters (<= 16 words) into registers to
            // avoid inflating register pressure on huge struct parameters.
            if tys.len() > 16 {
                continue;
            }
            let offset: usize = self.module.manifest.params[..index as usize]
                .iter()
                .map(|p| byte_size(&word_types(self.module, p.ty)) as usize)
                .sum();
            let vals = self.loads(&tys, self.settled, base, offset as i32);
            self.hoisted_params.insert(index, vals);
        }
    }

    fn scratch_addr(&mut self) -> Value {
        self.b.ins().stack_addr(self.ptr, self.scratch, 0)
    }

    /// Reads every input's view before the run: words, element bytes,
    /// and the run's row, whose first element is computed once.
    fn settle_views(&mut self, y: Value, z: Value) {
        let inputs = self.module.manifest.inputs.len();
        let mut settled = Vec::with_capacity(inputs);
        for input in 0..inputs as u32 {
            let view = self.view(input);
            let field =
                |fx: &mut Self, offset: i32| fx.b.ins().load(types::I32, fx.settled, view, offset);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
            let width = field(self, offsets::VIEW_WIDTH);
            let height = field(self, offsets::VIEW_HEIGHT);
            let depth = field(self, offsets::VIEW_DEPTH);
            let count = field(self, offsets::VIEW_COUNT);
            let element = field(self, offsets::VIEW_BYTES);
            let last_x = self.b.ins().iadd_imm(width, -1);
            let last_y = self.b.ins().iadd_imm(height, -1);
            let last_z = self.b.ins().iadd_imm(depth, -1);
            let cy = self.b.ins().umin(y, last_y);
            let cz = self.b.ins().umin(z, last_z);
            let layer = self.b.ins().imul(cz, height);
            let row = self.b.ins().iadd(layer, cy);
            let row = self.b.ins().imul(row, width);
            let last = self.b.ins().iadd_imm(count, -1);
            let end_index = self.b.ins().iadd(row, last_x);
            let end_bytes = self.b.ins().imul(end_index, element);
            let end_offset = self.b.ins().uextend(self.ptr, end_bytes);
            let end = self.b.ins().iadd(words, end_offset);
            settled.push(Some(ViewOnce {
                words,
                element,
                width,
                height,
                last_x,
                last_y,
                last_z,
                row,
                count,
                last,
                at: None,
                end,
            }));
        }
        self.settled_views = settled;
    }

    /// Hoists compact `LightView` fields (`words`, `count`, `last`, and dirty
    /// pointers for writable memories) once at the entry of `Kind::Scan` and
    /// `Kind::Function` for hot referenced inputs so `at`/`put`/`count` avoid
    /// repeating `ctx->views->w*h*d` loads across thousands of bus operations.
    fn settle_light_views(&mut self, body: &[Instruction], hoist_all_used: bool) {
        let n_inputs = self.module.manifest.inputs.len();
        if n_inputs == 0 {
            return;
        }
        fn tally(
            body: &[Instruction],
            in_loop: bool,
            counts: &mut [u32],
            puts: &mut [bool],
            in_loops: &mut [bool],
        ) {
            for inst in body {
                match &inst.op {
                    Op::At(i, _)
                    | Op::Count(i)
                    | Op::Size(i)
                    | Op::Sample(i)
                    | Op::Part { input: i, .. }
                    | Op::AtLinear(i, _)
                    | Op::AtFiltered { input: i, .. } => {
                        let idx = *i as usize;
                        if idx < counts.len() {
                            counts[idx] = counts[idx].saturating_add(1);
                            if in_loop {
                                in_loops[idx] = true;
                            }
                        }
                    }
                    Op::Put(i, _, _) => {
                        let idx = *i as usize;
                        if idx < counts.len() {
                            counts[idx] = counts[idx].saturating_add(2);
                            puts[idx] = true;
                            if in_loop {
                                in_loops[idx] = true;
                            }
                        }
                    }
                    Op::Loop { until, body, .. } => {
                        if let Some(u) = until {
                            tally(&u.body, true, counts, puts, in_loops);
                        }
                        tally(&body.body, true, counts, puts, in_loops);
                    }
                    Op::Each { body, .. } => {
                        tally(&body.body, true, counts, puts, in_loops);
                    }
                    op => {
                        for b in op.blocks() {
                            tally(&b.body, in_loop, counts, puts, in_loops);
                        }
                    }
                }
            }
        }
        let mut counts = vec![0u32; n_inputs];
        let mut puts = vec![false; n_inputs];
        let mut in_loops = vec![false; n_inputs];
        tally(body, false, &mut counts, &mut puts, &mut in_loops);

        let any_used = counts.iter().any(|&c| c > 0);
        if !any_used {
            return;
        }
        let views_ptr = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::VIEWS);
        self.hoisted_views = Some(views_ptr);

        let mut light = vec![None; n_inputs];
        for i in 0..n_inputs {
            let hot = if hoist_all_used {
                counts[i] > 0
            } else {
                counts[i] >= 2 || puts[i] || in_loops[i]
            };
            if !hot {
                continue;
            }
            let vp = self
                .b
                .ins()
                .iadd_imm(views_ptr, offsets::VIEW_SIZE * i as i64);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, vp, offsets::VIEW_WORDS);
            let element = self
                .b
                .ins()
                .load(types::I32, self.settled, vp, offsets::VIEW_BYTES);
            let count = self
                .b
                .ins()
                .load(types::I32, self.settled, vp, offsets::VIEW_COUNT);
            let last = self.b.ins().iadd_imm(count, -1);
            let port = &self.module.manifest.inputs[i];
            let is_mem = puts[i] && self.module.manifest.memories.contains(&port.name);
            let changed_bits = is_mem.then(|| {
                self.b
                    .ins()
                    .load(self.ptr, self.settled, vp, offsets::VIEW_CHANGED_BITS)
            });
            light[i] = Some(LightView {
                words,
                element,
                count,
                last,
                changed_bits,
            });
        }
        self.light_views = light;
    }

    fn light_view(&self, input: u32) -> Option<LightView> {
        self.light_views.get(input as usize).copied().flatten()
    }

    /// An input's view as read before the run, if it was.
    fn settled_view(&self, input: u32) -> Option<ViewOnce> {
        self.settled_views.get(input as usize).copied().flatten()
    }

    /// Multiplies element `index` by the input's byte stride using a
    /// compile-time shift (`ishl_imm`) or constant multiply when known.
    fn scale_element_bytes(&mut self, input: u32, index: Value, fallback: Value) -> Value {
        let schema = &self.module.manifest.inputs[input as usize].ty.schema;
        let stride = if schema.is_wide() {
            Some((schema.value_words() * 4) as u64)
        } else {
            schema
                .uniform_encoding()
                .map(|enc| (schema.scalars().len() * enc.bytes()) as u64)
        };
        if let Some(stride) = stride
            && stride > 0
        {
            if stride.is_power_of_two() {
                return self
                    .b
                    .ins()
                    .ishl_imm(index, i64::from(stride.trailing_zeros()));
            }
            return self.b.ins().imul_imm(index, stride as i64);
        }
        self.b.ins().imul(index, fallback)
    }

    /// One element of an input, loaded inline: extent and stride from the
    /// view, the element clamped exactly as `entelechy_jit_sample` and
    /// `entelechy_jit_read_rows` clamp.
    fn element_words(
        &mut self,
        input: u32,
        index: Value,
        ty: Type,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let (words, element) = if let Some(view) = self.settled_view(input) {
            (view.words, view.element)
        } else if let Some(view) = self.light_view(input) {
            (view.words, view.element)
        } else {
            let view = self.view(input);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
            let bytes = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_BYTES);
            (words, bytes)
        };
        let bytes = self.scale_element_bytes(input, index, element);
        let offset = self.b.ins().uextend(self.ptr, bytes);
        let at = self.b.ins().iadd(words, offset);
        self.field_loads(input, at, ty, tys)
    }

    /// The Kernel's words of a read of `input` at `base`, one per scalar
    /// of `ty`: whole words when the input is wide, else each scalar at
    /// its size, widened by the Host's rule for its encoding.
    fn field_loads(
        &mut self,
        input: u32,
        base: Value,
        ty: Type,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let schema = &self.module.manifest.inputs[input as usize].ty.schema;
        let encoding = schema.uniform_encoding().unwrap_or(Encoding::Word);
        if encoding == Encoding::Word {
            return self.loads(tys, self.flags, base, 0);
        }
        let kinds: Vec<Scalar> = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|schema| schema.scalars().to_vec())
            .unwrap_or_default();
        let size = encoding.bytes() as i32;
        (0..tys.len())
            .map(|k| {
                let word = self.narrow_load(encoding, base, k as i32 * size);
                if kinds.get(k) == Some(&Scalar::Bool) {
                    let set = self.b.ins().icmp_imm(IntCC::NotEqual, word, 0);
                    self.b.ins().uextend(types::I32, set)
                } else {
                    word
                }
            })
            .collect()
    }

    /// One narrow scalar at `base + offset`, widened to the Kernel's word.
    fn narrow_load(&mut self, encoding: Encoding, base: Value, offset: i32) -> Value {
        let (i, f, flags) = (types::I32, types::F32, self.flags);
        let unit = |fx: &mut Self, raw: Value, signed: bool, scale: f32| {
            let x = if signed {
                fx.b.ins().fcvt_from_sint(f, raw)
            } else {
                fx.b.ins().fcvt_from_uint(f, raw)
            };
            let scale = fx.f32c(scale);
            fx.b.ins().fmul(x, scale)
        };
        match encoding {
            Encoding::U8 => self.b.ins().uload8(i, flags, base, offset),
            Encoding::I8 => self.b.ins().sload8(i, flags, base, offset),
            Encoding::U16 => self.b.ins().uload16(i, flags, base, offset),
            Encoding::I16 => self.b.ins().sload16(i, flags, base, offset),
            Encoding::Unorm8 => {
                let raw = self.b.ins().uload8(i, flags, base, offset);
                unit(self, raw, false, encoding::UNORM8)
            }
            Encoding::Unorm16 => {
                let raw = self.b.ins().uload16(i, flags, base, offset);
                unit(self, raw, false, encoding::UNORM16)
            }
            Encoding::Snorm8 => {
                let raw = self.b.ins().sload8(i, flags, base, offset);
                let x = unit(self, raw, true, encoding::SNORM8);
                let floor = self.f32c(-1.0);
                self.b.ins().fmax(x, floor)
            }
            Encoding::F16 => {
                let raw = self.b.ins().uload16(i, flags, base, offset);
                let call = self.b.ins().call(self.half, &[raw]);
                let bits = self.b.inst_results(call)[0];
                self.b.ins().bitcast(f, MemFlags::new(), bits)
            }
            Encoding::Word => self.b.ins().load(i, flags, base, offset),
        }
    }

    /// A field or array element of an input's element: its words,
    /// `within` bytes in.
    fn part_words(
        &mut self,
        input: u32,
        index: Value,
        within: Value,
        ty: Type,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let (words, element) = if let Some(view) = self.settled_view(input) {
            (view.words, view.element)
        } else if let Some(view) = self.light_view(input) {
            (view.words, view.element)
        } else {
            let view = self.view(input);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
            let bytes = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_BYTES);
            (words, bytes)
        };
        let bytes = self.scale_element_bytes(input, index, element);
        let total = self.b.ins().iadd(bytes, within);
        let offset = self.b.ins().uextend(self.ptr, total);
        let at = self.b.ins().iadd(words, offset);
        self.field_loads(input, at, ty, tys)
    }

    /// A path's byte offset into an element at `unit` bytes a scalar: the
    /// compile-time part, then each index clamped and scaled by its
    /// width. The last word stays inside the element. `unit` is that of
    /// the input's memory or of the widened words in the scratch slot.
    fn part_offset(
        &mut self,
        input: u32,
        path: &[entelechy_ir::Step],
        words: usize,
        unit: i64,
    ) -> Value {
        let element = self.module.manifest.inputs[input as usize].element();
        let layout = entelechy_ir::part_layout(&self.module.structs, element, path)
            .expect("a path validation walked");
        let mut offset = self.i32c(layout.base as i64);
        for (index, count, stride) in layout.steps {
            let at = self.words(&index)[0];
            let zero = self.i32c(0);
            let last = self.i32c(count as i64 - 1);
            let floored = self.b.ins().smax(at, zero);
            let clamped = self.b.ins().smin(floored, last);
            let scaled = self.b.ins().imul_imm(clamped, stride as i64);
            offset = self.b.ins().iadd(offset, scaled);
        }
        let stride = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let last = self.i32c(stride.saturating_sub(words) as i64);
        let held = self.b.ins().smin(offset, last);
        let zero = self.i32c(0);
        let inside = self.b.ins().smax(held, zero);
        self.b.ins().imul_imm(inside, unit)
    }

    /// This element's place in an input, clamped: what `sample` reads.
    fn sample_index(&mut self, input: u32, x: Value, y: Value, z: Value) -> Value {
        // The run's row is fixed: one clamp and one add.
        if let Some(view) = self.settled_view(input) {
            let cx = self.b.ins().umin(x, view.last_x);
            return self.b.ins().iadd(view.row, cx);
        }
        let view = self.view(input);
        let extent =
            |fx: &mut Self, offset: i32| fx.b.ins().load(types::I32, fx.flags, view, offset);
        let width = extent(self, offsets::VIEW_WIDTH);
        let height = extent(self, offsets::VIEW_HEIGHT);
        let depth = extent(self, offsets::VIEW_DEPTH);
        let last = |fx: &mut Self, size: Value, at: Value| {
            let end = fx.b.ins().iadd_imm(size, -1);
            fx.b.ins().umin(at, end)
        };
        let cx = last(self, width, x);
        let cy = last(self, height, y);
        let cz = last(self, depth, z);
        let layer = self.b.ins().imul(cz, height);
        let row = self.b.ins().iadd(layer, cy);
        let scaled = self.b.ins().imul(row, width);
        self.b.ins().iadd(scaled, cx)
    }

    /// A float address into a grid or volume, each axis floored, NaN as
    /// zero, and clamped into the Field as an integer: `entelechy_rules::clamp_axis`
    /// inline.
    fn float_index(&mut self, input: u32, x: Value, y: Value, z: Value) -> Value {
        let (width, height, last_x, last_y, last_z) = match self.settled_view(input) {
            Some(view) => (
                view.width,
                view.height,
                view.last_x,
                view.last_y,
                view.last_z,
            ),
            None => {
                let view = self.view(input);
                let extent = |fx: &mut Self, offset: i32| {
                    fx.b.ins().load(types::I32, fx.settled, view, offset)
                };
                let width = extent(self, offsets::VIEW_WIDTH);
                let height = extent(self, offsets::VIEW_HEIGHT);
                let depth = extent(self, offsets::VIEW_DEPTH);
                let last_x = self.b.ins().iadd_imm(width, -1);
                let last_y = self.b.ins().iadd_imm(height, -1);
                let last_z = self.b.ins().iadd_imm(depth, -1);
                (width, height, last_x, last_y, last_z)
            }
        };
        let axis = |fx: &mut Self, v: Value, last: Value| {
            // `floor(NaN)` is `NaN`, and `fcvt_to_uint_sat` maps `NaN`, `-Inf`,
            // and negative values to `0`, and values past `last` saturate to
            // `u32::MAX` then clamp to `last` via `umin`.
            let floored = fx.b.ins().floor(v);
            let whole = fx.b.ins().fcvt_to_uint_sat(types::I32, floored);
            fx.b.ins().umin(whole, last)
        };
        let cx = axis(self, x, last_x);
        let cy = axis(self, y, last_y);
        let cz = axis(self, z, last_z);
        let layer = self.b.ins().imul(cz, height);
        let row = self.b.ins().iadd(layer, cy);
        let scaled = self.b.ins().imul(row, width);
        self.b.ins().iadd(scaled, cx)
    }

    /// One axis of `entelechy_rules::linear_axis` inline: lower neighbor,
    /// upper neighbor, and upper weight, matching the interpreter's NaN,
    /// infinity, and clamp rules bit for bit.
    fn linear_axis(&mut self, value: Value, last: Value) -> (Value, Value, Value) {
        let zero = self.f32c(0.0);
        let half = self.f32c(0.5);
        let one = self.f32c(1.0);
        let nan = self.is_nan(value);
        let sub = self.b.ins().fsub(value, half);
        let t = self.b.ins().select(nan, zero, sub);
        let fl = self.b.ins().floor(t);
        let whole = self.b.ins().fcvt_to_uint_sat(types::I32, fl);
        let lower = self.b.ins().umin(whole, last);
        let below = self.b.ins().icmp(IntCC::UnsignedLessThan, lower, last);
        let step = self.b.ins().uextend(types::I32, below);
        let upper = self.b.ins().iadd(lower, step);
        let diff = self.b.ins().fsub(t, fl);
        let lt0 = self.b.ins().fcmp(FloatCC::LessThan, diff, zero);
        let c0 = self.b.ins().select(lt0, zero, diff);
        let gt1 = self.b.ins().fcmp(FloatCC::GreaterThan, c0, one);
        let c1 = self.b.ins().select(gt1, one, c0);
        let neg = self.b.ins().fcmp(FloatCC::LessThan, t, zero);
        let weight = self.b.ins().select(neg, zero, c1);
        (lower, upper, weight)
    }

    /// Linearly blends 1D, 2D, or 3D neighbors of `input` inline, skipping
    /// zero-weight corners so untouched `NaN` or infinite neighbors match
    /// `entelechy_jit_linear` bit for bit.
    fn linear_words(
        &mut self,
        input: u32,
        position: &entelechy_ir::ValueId,
        ty: Type,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let pos = self.words(position);
        let pos_ty = self.ty(position);
        let (words, element, width, height, last_x, last_y, last_z) = match self.settled_view(input)
        {
            Some(view) => (
                view.words,
                view.element,
                view.width,
                view.height,
                view.last_x,
                view.last_y,
                view.last_z,
            ),
            None => {
                let view = self.view(input);
                let words = self
                    .b
                    .ins()
                    .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
                let element =
                    self.b
                        .ins()
                        .load(types::I32, self.settled, view, offsets::VIEW_BYTES);
                let width = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let height =
                    self.b
                        .ins()
                        .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let depth = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                let last_x = self.b.ins().iadd_imm(width, -1);
                let last_y = self.b.ins().iadd_imm(height, -1);
                let last_z = self.b.ins().iadd_imm(depth, -1);
                (words, element, width, height, last_x, last_y, last_z)
            }
        };
        let one = self.f32c(1.0);
        let zero = self.f32c(0.0);
        let corners: Vec<(Value, Value)> = match pos_ty {
            Type::Float => {
                let (x0, x1, fx) = self.linear_axis(pos[0], last_x);
                let ox = self.b.ins().fsub(one, fx);
                vec![(x0, ox), (x1, fx)]
            }
            Type::Vec2 => {
                let (x0, x1, fx) = self.linear_axis(pos[0], last_x);
                let (y0, y1, fy) = self.linear_axis(pos[1], last_y);
                let ox = self.b.ins().fsub(one, fx);
                let oy = self.b.ins().fsub(one, fy);
                let r0 = self.b.ins().imul(y0, width);
                let r1 = self.b.ins().imul(y1, width);
                vec![
                    (self.b.ins().iadd(r0, x0), self.b.ins().fmul(ox, oy)),
                    (self.b.ins().iadd(r0, x1), self.b.ins().fmul(fx, oy)),
                    (self.b.ins().iadd(r1, x0), self.b.ins().fmul(ox, fy)),
                    (self.b.ins().iadd(r1, x1), self.b.ins().fmul(fx, fy)),
                ]
            }
            _ => {
                let (x0, x1, fx) = self.linear_axis(pos[0], last_x);
                let (y0, y1, fy) = self.linear_axis(pos[1], last_y);
                let (z0, z1, fz) = self.linear_axis(pos[2], last_z);
                let ox = self.b.ins().fsub(one, fx);
                let oy = self.b.ins().fsub(one, fy);
                let oz = self.b.ins().fsub(one, fz);
                let b00 = self.b.ins().fmul(ox, oy);
                let b10 = self.b.ins().fmul(fx, oy);
                let b01 = self.b.ins().fmul(ox, fy);
                let b11 = self.b.ins().fmul(fx, fy);
                let l0 = self.b.ins().imul(z0, height);
                let l1 = self.b.ins().imul(z1, height);
                let r00 = self.b.ins().iadd(l0, y0);
                let r00 = self.b.ins().imul(r00, width);
                let r01 = self.b.ins().iadd(l0, y1);
                let r01 = self.b.ins().imul(r01, width);
                let r10 = self.b.ins().iadd(l1, y0);
                let r10 = self.b.ins().imul(r10, width);
                let r11 = self.b.ins().iadd(l1, y1);
                let r11 = self.b.ins().imul(r11, width);
                vec![
                    (self.b.ins().iadd(r00, x0), self.b.ins().fmul(b00, oz)),
                    (self.b.ins().iadd(r00, x1), self.b.ins().fmul(b10, oz)),
                    (self.b.ins().iadd(r01, x0), self.b.ins().fmul(b01, oz)),
                    (self.b.ins().iadd(r01, x1), self.b.ins().fmul(b11, oz)),
                    (self.b.ins().iadd(r10, x0), self.b.ins().fmul(b00, fz)),
                    (self.b.ins().iadd(r10, x1), self.b.ins().fmul(b10, fz)),
                    (self.b.ins().iadd(r11, x0), self.b.ins().fmul(b01, fz)),
                    (self.b.ins().iadd(r11, x1), self.b.ins().fmul(b11, fz)),
                ]
            }
        };
        let mut sums = vec![zero; tys.len()];
        for (index, weight) in corners {
            let bytes = self.b.ins().imul(index, element);
            let offset = self.b.ins().uextend(self.ptr, bytes);
            let at = self.b.ins().iadd(words, offset);
            let vals = self.field_loads(input, at, ty, tys);
            // `NotEqual` is `UN | LT | GT`, the exact inverse of `weight == 0.0`.
            let active = self.b.ins().fcmp(FloatCC::NotEqual, weight, zero);
            for (sum, val) in sums.iter_mut().zip(vals) {
                let prod = self.b.ins().fmul(val, weight);
                let added = self.b.ins().fadd(*sum, prod);
                *sum = self.b.ins().select(active, added, *sum);
            }
        }
        sums
    }

    /// The element `at` reads at `address`: an `Int` over rows, a `Vec2`
    /// or `Vec3` over a grid or volume.
    fn address_index(&mut self, input: u32, address: &entelechy_ir::ValueId) -> Value {
        let words = self.words(address);
        match self.ty(address) {
            Type::Int => self.rows_index(input, words[0]),
            Type::Vec2 => {
                let zero = self.f32c(0.0);
                self.float_index(input, words[0], words[1], zero)
            }
            _ => self.float_index(input, words[0], words[1], words[2]),
        }
    }

    /// An `Int` address into a Field, clamped to its elements: what `at`
    /// reads over rows.
    fn rows_index(&mut self, input: u32, address: Value) -> Value {
        let last = if let Some(view) = self.settled_view(input) {
            view.last
        } else if let Some(view) = self.light_view(input) {
            view.last
        } else {
            let view = self.view(input);
            let count = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_COUNT);
            self.b.ins().iadd_imm(count, -1)
        };
        let zero = self.i32c(0);
        let floored = self.b.ins().smax(address, zero);
        self.b.ins().smin(floored, last)
    }

    /// The address of an input's view.
    fn view(&mut self, input: u32) -> Value {
        let views = if let Some(c) = self.hoisted_ctx {
            c.views
        } else if let Some(v) = self.hoisted_views {
            v
        } else {
            self.b
                .ins()
                .load(self.ptr, self.settled, self.ctx, offsets::VIEWS)
        };
        self.b
            .ins()
            .iadd_imm(views, offsets::VIEW_SIZE * input as i64)
    }

    fn u32_to_f32(&mut self, v: Value) -> Value {
        self.b.ins().fcvt_from_uint(types::F32, v)
    }

    fn instruction(&mut self, instruction: &Instruction) -> Vec<Value> {
        let ty = instruction.ty;
        let id = instruction.id;
        match &instruction.op {
            Op::Lane => vec![self.running.expect("a lane is read in a group's lanes")],
            Op::Exchange(..) => unreachable!("a group's entry runs its lanes, its exchanges taken"),
            Op::Lanes { body } => self.lanes(instruction.id, ty, body),
            Op::Meet(_) => self.meet(),
            Op::Const(value) => {
                // A constant is its scalars, each as the type lays it out.
                let _ = ty;
                value
                    .numbers()
                    .into_iter()
                    .map(|number| match number {
                        entelechy_ir::Number::Float(v) => self.f32c(v),
                        entelechy_ir::Number::Int(v) => self.i32c(i64::from(v)),
                        entelechy_ir::Number::Bool(v) => self.i32c(i64::from(v)),
                        entelechy_ir::Number::Double(v) => self.b.ins().f64const(v),
                        entelechy_ir::Number::Long(v) => self.b.ins().iconst(types::I64, v),
                    })
                    .collect()
            }
            Op::Param(index) => {
                if let Some(vals) = self.hoisted_params.get(index) {
                    return vals.clone();
                }
                let offset: usize = self.module.manifest.params[..*index as usize]
                    .iter()
                    .map(|p| byte_size(&word_types(self.module, p.ty)) as usize)
                    .sum();
                let base = self
                    .b
                    .ins()
                    .load(self.ptr, self.settled, self.ctx, offsets::PARAMS);
                let tys = word_types(self.module, ty);
                self.loads(&tys, self.settled, base, offset as i32)
            }
            Op::Arg(index) => self.args[*index as usize].clone(),
            Op::Unary(UnaryOp::Neg, a) => {
                let words = self.words(a);
                if self.ty(a).is_int_kind() {
                    if self.safety.no_overflow_int.contains(&id) {
                        words.iter().map(|w| self.b.ins().ineg(*w)).collect()
                    } else {
                        words
                            .iter()
                            .map(|w| {
                                let zero = self.iconst(*w, 0);
                                let (v, overflow) = self.b.ins().ssub_overflow(zero, *w);
                                self.fail_if(overflow, OVERFLOW);
                                v
                            })
                            .collect()
                    }
                } else {
                    words.iter().map(|w| self.b.ins().fneg(*w)).collect()
                }
            }
            Op::Unary(UnaryOp::Not, a) => {
                let word = self.words(a)[0];
                let flipped = self.b.ins().icmp_imm(IntCC::Equal, word, 0);
                vec![self.word_of(flipped)]
            }
            Op::Binary(op, a, b) => self.binary(id, *op, a, b),
            Op::Construct(parts) => {
                // A float vector's components may widen from integers;
                // anything else is its parts' scalars end to end.
                if ty.components().is_none() {
                    parts.iter().flat_map(|part| self.words(part)).collect()
                } else {
                    parts
                        .iter()
                        .map(|part| {
                            let word = self.words(part)[0];
                            match self.ty(part) {
                                Type::Int | Type::Bool => {
                                    self.b.ins().fcvt_from_sint(types::F32, word)
                                }
                                _ => word,
                            }
                        })
                        .collect()
                }
            }
            Op::Extract(source, component) => {
                let words = self.words(source);
                match self.ty(source) {
                    Type::Struct(index) => {
                        let start = field_offset(self.module, index, *component as usize);
                        let n = word_types(self.module, ty).len();
                        words[start..start + n].to_vec()
                    }
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        let start = *component as usize * n;
                        words[start..start + n].to_vec()
                    }
                    _ => vec![words[*component as usize]],
                }
            }
            Op::Subscript(array, index) => {
                // The element is loaded at the clamped index times its
                // width from the array's words: a read-only table, a
                // table's inner array in place, or a stack slot stored
                // first.
                let count = match self.ty(array) {
                    Type::Struct(struct_index) => {
                        self.module.structs[struct_index as usize].fields.len()
                    }
                    other => other
                        .order()
                        .or(other.lanes().map(|(n, _)| n))
                        .map_or(1, usize::from),
                };
                let tys = word_types(self.module, ty);
                let (base, flags) = if let Some(pointer) = self.pointers.get(&array.0) {
                    (*pointer, self.flags.with_readonly())
                } else if self.constants.contains_key(&array.0)
                    && matches!(self.ty(array), Type::Struct(_))
                {
                    (self.table(array.0), self.flags.with_readonly())
                } else if let Some(address) = self.stored.get(&array.0).copied() {
                    (address, self.flags)
                } else if let Some((block, address)) = self.spilled.get(&array.0).copied()
                    && Some(block) == self.b.current_block()
                {
                    // The same array indexed again in the block that
                    // stored it reuses the slot.
                    (address, self.flags)
                } else {
                    let address = self.store_words(*array);
                    if let Some(block) = self.b.current_block() {
                        self.spilled.insert(array.0, (block, address));
                    }
                    (address, self.flags)
                };
                let raw = self.words(index)[0];
                let clamped = if self.safety.in_bounds_subscript.contains(&id) {
                    raw
                } else {
                    let zero = self.i32c(0);
                    let last = self.i32c(count as i64 - 1);
                    let low = self.b.ins().smax(raw, zero);
                    self.b.ins().smin(low, last)
                };
                let scaled = self.b.ins().imul_imm(clamped, byte_size(&tys) as i64);
                let offset = self.b.ins().uextend(self.ptr, scaled);
                let address = self.b.ins().iadd(base, offset);
                if flags.readonly()
                    && matches!(ty, Type::Struct(index) if self.module.structs[index as usize].is_array())
                {
                    self.pointers.insert(id.0, address);
                }
                self.loads(&tys, flags, address, 0)
            }
            Op::Call(callee, args) => {
                self.may_fail = true;
                let callee_idx = *callee as usize;
                let sync_work = self.fn_uses_work[callee_idx];
                if self.fn_reg_return[callee_idx] {
                    let mut passed = vec![self.ctx];
                    for arg in args {
                        passed.extend(self.words(arg));
                    }
                    if sync_work {
                        self.store_count();
                    }
                    let call = self.b.ins().call(self.calls[callee_idx], &passed);
                    if sync_work {
                        self.load_count();
                    }
                    self.b.inst_results(call).to_vec()
                } else {
                    // Multi-word callees write their result's words to a stack slot.
                    let tys = word_types(self.module, ty);
                    let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        byte_size(&tys).max(4),
                        3,
                    ));
                    let out = self.b.ins().stack_addr(self.ptr, slot, 0);
                    let mut passed = vec![self.ctx, out];
                    for arg in args {
                        passed.extend(self.words(arg));
                    }
                    if sync_work {
                        self.store_count();
                    }
                    self.b.ins().call(self.calls[callee_idx], &passed);
                    if sync_work {
                        self.load_count();
                    }
                    self.loads(&tys, self.flags, out, 0)
                }
            }
            Op::Intrinsic(intrinsic, args) => self.intrinsic(*intrinsic, args),
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let cond_word = self.words(condition)[0];
                let cond = self.cond_of(cond_word);
                // Convert tiny pure, fault-free `if`/`else` chains (including
                // DDA raymarch selects and short-circuit `&&`/`||` checks)
                // into straight-line `select` (`csel`/`fcsel`/`cmov`) to
                // eliminate branch mispredictions inside tight loops.
                if scalar_if_is_select_safe(&then.body, &otherwise.body) {
                    self.block(&then.body);
                    let then_words = self.words(&then.result);
                    self.block(&otherwise.body);
                    let else_words = self.words(&otherwise.result);
                    return then_words
                        .into_iter()
                        .zip(else_words)
                        .map(|(t, e)| self.b.ins().select(cond, t, e))
                        .collect();
                }
                let then_block = self.b.create_block();
                let else_block = self.b.create_block();
                let join = self.b.create_block();
                let result_types = word_types(self.module, ty);
                for t in &result_types {
                    self.b.append_block_param(join, *t);
                }
                self.b.ins().brif(cond, then_block, &[], else_block, &[]);
                self.b.switch_to_block(then_block);
                self.b.seal_block(then_block);
                self.block(&then.body);
                let then_words = self.words(&then.result);
                let then_args: Vec<_> = then_words.iter().map(|v| (*v).into()).collect();
                self.b.ins().jump(join, &then_args);
                self.b.switch_to_block(else_block);
                self.b.seal_block(else_block);
                self.block(&otherwise.body);
                let else_words = self.words(&otherwise.result);
                let else_args: Vec<_> = else_words.iter().map(|v| (*v).into()).collect();
                self.b.ins().jump(join, &else_args);
                self.b.switch_to_block(join);
                self.b.seal_block(join);
                self.b.block_params(join).to_vec()
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                // Columns-table lowering: a dense pure-constant match
                // compiles to one branchless read-only table load with a
                // trailing default sentinel instead of a `br_table` jump tree.
                if let Some(tbl) = const_match_table(
                    self.module,
                    ty,
                    arms,
                    otherwise,
                    &self.constants,
                    &self.types,
                ) {
                    let base = self.emit_const_match_table(id.0, &tbl);
                    let value = self.words(scrutinee)[0];
                    let offset = if tbl.lo == 0 {
                        value
                    } else {
                        self.b
                            .ins()
                            .iadd_imm(value, i64::from(tbl.lo.wrapping_neg()))
                    };
                    let in_range =
                        self.b
                            .ins()
                            .icmp_imm(IntCC::UnsignedLessThan, offset, tbl.span as i64);
                    let sentinel = self.i32c(tbl.span as i64);
                    let idx = self.b.ins().select(in_range, offset, sentinel);
                    let idx_p = self.b.ins().uextend(self.ptr, idx);
                    let byte_off = self.b.ins().imul_imm(idx_p, (tbl.nwords * 4) as i64);
                    let addr = self.b.ins().iadd(base, byte_off);
                    let tys = word_types(self.module, ty);
                    self.const_match_tables += 1;
                    return self.loads(&tys, self.settled, addr, 0);
                }
                // A dense table when the values are close, else a chain of
                // compares; each arm jumps to one join with its words.
                let value = self.words(scrutinee)[0];
                let join = self.b.create_block();
                for t in &word_types(self.module, ty) {
                    self.b.append_block_param(join, *t);
                }
                let arm_blocks: Vec<_> = arms.iter().map(|_| self.b.create_block()).collect();
                let default_block = self.b.create_block();
                let all: Vec<(i32, usize)> = arms
                    .iter()
                    .enumerate()
                    .flat_map(|(index, (values, _))| values.iter().map(move |v| (*v, index)))
                    .collect();
                let bounds = all.iter().fold(None, |bounds: Option<(i32, i32)>, (v, _)| {
                    Some(bounds.map_or((*v, *v), |(lo, hi)| (lo.min(*v), hi.max(*v))))
                });
                let dense = bounds.is_some_and(|(lo, hi)| {
                    (hi as i64 - lo as i64 + 1) as usize <= all.len() * 4 + 16
                });
                if let (true, Some((lo, hi))) = (dense, bounds) {
                    let span = (hi as i64 - lo as i64 + 1) as usize;
                    let mut targets = vec![default_block; span];
                    for (v, index) in &all {
                        targets[(*v as i64 - lo as i64) as usize] = arm_blocks[*index];
                    }
                    let none: [BlockArg; 0] = [];
                    let default_call = self.b.func.dfg.block_call(default_block, &none);
                    let calls: Vec<BlockCall> = targets
                        .iter()
                        .map(|block| self.b.func.dfg.block_call(*block, &none))
                        .collect();
                    let table = self
                        .b
                        .create_jump_table(JumpTableData::new(default_call, &calls));
                    // Unsigned, so a value below the lowest lands on the
                    // default.
                    let index = if lo == 0 {
                        value
                    } else {
                        self.b.ins().iadd_imm(value, -(lo as i64))
                    };
                    self.b.ins().br_table(index, table);
                } else {
                    for (v, index) in &all {
                        let next = self.b.create_block();
                        let hit = self.b.ins().icmp_imm(IntCC::Equal, value, *v as i64);
                        self.b.ins().brif(hit, arm_blocks[*index], &[], next, &[]);
                        self.b.switch_to_block(next);
                        self.b.seal_block(next);
                    }
                    self.b.ins().jump(default_block, &[]);
                }
                for (block, (_, arm)) in arm_blocks.iter().zip(arms) {
                    self.b.switch_to_block(*block);
                    self.b.seal_block(*block);
                    self.block(&arm.body);
                    let words = self.words(&arm.result);
                    let args: Vec<_> = words.iter().map(|v| (*v).into()).collect();
                    self.b.ins().jump(join, &args);
                }
                self.b.switch_to_block(default_block);
                self.b.seal_block(default_block);
                self.block(&otherwise.body);
                let words = self.words(&otherwise.result);
                let args: Vec<_> = words.iter().map(|v| (*v).into()).collect();
                self.b.ins().jump(join, &args);
                self.b.switch_to_block(join);
                self.b.seal_block(join);
                self.b.block_params(join).to_vec()
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                // The run-time count, clamped to 0..=count, read before
                // the loop; the literal bound otherwise.
                let limit = match bound {
                    Some(bound) => {
                        let given = self.words(bound)[0];
                        let zero = self.i32c(0);
                        let most = self.i32c(*count as i64);
                        let floored = self.b.ins().smax(given, zero);
                        self.b.ins().smin(floored, most)
                    }
                    None => self.i32c(*count as i64),
                };
                let carried_types = word_types(self.module, ty);
                let header = self.b.create_block();
                let body_block = self.b.create_block();
                let exit = self.b.create_block();
                for t in &carried_types {
                    self.b.append_block_param(header, *t);
                    self.b.append_block_param(exit, *t);
                }
                self.b.append_block_param(header, types::I32);
                // The exit also takes the body iterations, for the spend
                // after the loop.
                let counting = self.work.is_some();
                if counting {
                    self.b.append_block_param(exit, types::I32);
                }
                let leave = |carried: &[Value], ran: Value| -> Vec<BlockArg> {
                    let mut args: Vec<BlockArg> = carried.iter().map(|v| (*v).into()).collect();
                    if counting {
                        args.push(ran.into());
                    }
                    args
                };
                let init_words = self.words(init);
                let zero = self.i32c(0);
                let mut init_args: Vec<_> = init_words.iter().map(|v| (*v).into()).collect();
                let carried_args_from_init = leave(&init_words, zero);
                init_args.push(zero.into());
                match bound {
                    // A run-time count of zero yields the carried values,
                    // as in the interpreter.
                    Some(_) => {
                        let runs = self.b.ins().icmp(IntCC::SignedGreaterThan, limit, zero);
                        self.b
                            .ins()
                            .brif(runs, header, &init_args, exit, &carried_args_from_init);
                    }
                    None => {
                        self.b.ins().jump(header, &init_args);
                    }
                }
                self.b.switch_to_block(header);
                let header_params = self.b.block_params(header).to_vec();
                let carried = header_params[..carried_types.len()].to_vec();
                let index = header_params[carried_types.len()];
                self.loops.push((carried.clone(), index));
                if let Some(until) = until {
                    self.block(&until.body);
                    let done_word = self.words(&until.result)[0];
                    let done = self.cond_of(done_word);
                    // The iteration `until` stops at does not count as run.
                    let args = leave(&carried, index);
                    self.b.ins().brif(done, exit, &args, body_block, &[]);
                } else {
                    self.b.ins().jump(body_block, &[]);
                }
                self.b.switch_to_block(body_block);
                self.b.seal_block(body_block);
                self.block(&body.body);
                let next = self.words(&body.result);
                let next_index = self.b.ins().iadd_imm(index, 1);
                let exhausted =
                    self.b
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, next_index, limit);
                let next_args = leave(&next, next_index);
                let mut again: Vec<BlockArg> = next.iter().map(|v| (*v).into()).collect();
                again.push(next_index.into());
                self.b
                    .ins()
                    .brif(exhausted, exit, &next_args, header, &again);
                self.b.seal_block(header);
                self.loops.pop();
                self.b.switch_to_block(exit);
                self.b.seal_block(exit);
                let params = self.b.block_params(exit).to_vec();
                if counting {
                    self.ran.insert(id.0, params[carried_types.len()]);
                }
                params[..carried_types.len()].to_vec()
            }
            Op::Each { count, body } => {
                // The array in a stack slot: each run of the body stores
                // its element at its position, and the words are read
                // back once all are made.
                let array_types = word_types(self.module, ty);
                let element_types = array_types[..array_types.len() / *count as usize].to_vec();
                let stride = byte_size(&element_types) as i64;
                let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    byte_size(&array_types).max(4),
                    3,
                ));
                let base = self.b.ins().stack_addr(self.ptr, slot, 0);
                let header = self.b.create_block();
                let body_block = self.b.create_block();
                let exit = self.b.create_block();
                self.b.append_block_param(header, types::I32);
                let zero = self.i32c(0);
                self.b.ins().jump(header, &[zero.into()]);
                self.b.switch_to_block(header);
                let index = self.b.block_params(header)[0];
                // Its position is the innermost index; what it reads as
                // carried is the enclosing loop's (or the scan's).
                let carried = self
                    .loops
                    .last()
                    .or(self.scan.as_ref())
                    .map(|(carried, _)| carried.clone())
                    .unwrap_or_default();
                self.loops.push((carried, index));
                self.b.ins().jump(body_block, &[]);
                self.b.switch_to_block(body_block);
                self.b.seal_block(body_block);
                self.block(&body.body);
                let element = self.words(&body.result);
                let wide = self.b.ins().uextend(self.ptr, index);
                let offset = self.b.ins().imul_imm(wide, stride);
                let at = self.b.ins().iadd(base, offset);
                for (word, offset) in element.iter().zip(byte_offsets(&element_types)) {
                    self.b.ins().store(self.flags, *word, at, offset as i32);
                }
                let next = self.b.ins().iadd_imm(index, 1);
                let last = self.i32c(i64::from(*count));
                let done = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, next, last);
                self.b.ins().brif(done, exit, &[], header, &[next.into()]);
                self.b.seal_block(header);
                self.loops.pop();
                self.b.switch_to_block(exit);
                self.b.seal_block(exit);
                array_types
                    .iter()
                    .zip(byte_offsets(&array_types))
                    .map(|(word_type, offset)| {
                        self.b.ins().stack_load(*word_type, slot, offset as i32)
                    })
                    .collect()
            }
            Op::Carried => self
                .loops
                .last()
                .or(self.scan.as_ref())
                .expect("a loop or a scan")
                .0
                .clone(),
            Op::Index => vec![
                self.loops
                    .last()
                    .or(self.scan.as_ref())
                    .expect("a loop or a scan")
                    .1,
            ],
            Op::Coord => {
                let (x, y, z, _) = self.coords.expect("entry point");
                let mut words = vec![self.u32_to_f32(x), self.u32_to_f32(y)];
                if ty == Type::Vec3 {
                    words.push(self.u32_to_f32(z));
                }
                words
            }
            Op::Domain => {
                let (w, h, d) = match self.hoisted_ctx {
                    Some(c) => (c.width, c.height, c.depth),
                    None => (
                        self.b
                            .ins()
                            .load(types::I32, self.settled, self.ctx, offsets::WIDTH),
                        self.b
                            .ins()
                            .load(types::I32, self.settled, self.ctx, offsets::HEIGHT),
                        self.b
                            .ins()
                            .load(types::I32, self.settled, self.ctx, offsets::DEPTH),
                    ),
                };
                match ty {
                    Type::Int => vec![w],
                    Type::Vec2 => vec![self.u32_to_f32(w), self.u32_to_f32(h)],
                    _ => vec![self.u32_to_f32(w), self.u32_to_f32(h), self.u32_to_f32(d)],
                }
            }
            Op::Element => vec![self.element_index()],
            Op::Time => vec![match self.hoisted_ctx {
                Some(c) => c.time,
                None => self
                    .b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::TIME),
            }],
            Op::Clock => {
                vec![match self.hoisted_ctx {
                    Some(c) => c.clock,
                    None => self
                        .b
                        .ins()
                        .load(types::F64, self.settled, self.ctx, offsets::CLOCK),
                }]
            }
            Op::Rate => vec![match self.hoisted_ctx {
                Some(c) => c.rate,
                None => self
                    .b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::RATE),
            }],
            Op::Queued => {
                vec![
                    self.b
                        .ins()
                        .load(types::I32, self.settled, self.ctx, offsets::QUEUED),
                ]
            }
            Op::Pointer => vec![
                self.b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::POINTER),
                self.b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::POINTER + 4),
            ],
            Op::Stick(which) => {
                // Three pairs in the context, eight bytes apart; the number
                // is clamped to them.
                let which = self.words(which)[0];
                let zero = self.i32c(0);
                let last = self.i32c(2);
                let floored = self.b.ins().smax(which, zero);
                let held = self.b.ins().smin(floored, last);
                let off = self.b.ins().imul_imm(held, 8);
                let wide = self.b.ins().sextend(self.ptr, off);
                let base = self.b.ins().iadd_imm(self.ctx, offsets::STICKS as i64);
                let at = self.b.ins().iadd(base, wide);
                // A number outside the three is a pair of zeros.
                let inside = self.b.ins().icmp(IntCC::Equal, which, held);
                let x = self.b.ins().load(types::F32, self.settled, at, 0);
                let y = self.b.ins().load(types::F32, self.settled, at, 4);
                let none = self.f32c(0.0);
                vec![
                    self.b.ins().select(inside, x, none),
                    self.b.ins().select(inside, y, none),
                ]
            }
            Op::Wheel => vec![
                self.b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::WHEEL),
                self.b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::WHEEL + 4),
            ],
            Op::Pads => vec![
                self.b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::PADS),
            ],
            Op::Window => match self.hoisted_ctx {
                Some(c) => vec![c.window_x, c.window_y],
                None => vec![
                    self.b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::WINDOW),
                    self.b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::WINDOW + 4),
                ],
            },
            Op::Scale => {
                vec![match self.hoisted_ctx {
                    Some(c) => c.scale,
                    None => self
                        .b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::SCALE),
                }]
            }
            Op::PointerDown => {
                let zero = self.i32c(0);
                let call = self.b.ins().call(self.button, &[self.ctx, zero]);
                vec![self.b.inst_results(call)[0]]
            }
            Op::Button(code) => {
                let code = self.words(code)[0];
                let call = self.b.ins().call(self.button, &[self.ctx, code]);
                vec![self.b.inst_results(call)[0]]
            }
            Op::Key(code) => {
                let code = self.words(code)[0];
                let call = self.b.ins().call(self.key, &[self.ctx, code]);
                vec![self.b.inst_results(call)[0]]
            }
            Op::Typed(k) => {
                let k = self.words(k)[0];
                let call = self.b.ins().call(self.typed, &[self.ctx, k]);
                vec![self.b.inst_results(call)[0]]
            }
            Op::Count(input) => {
                let count = if let Some(view) = self.settled_view(*input) {
                    view.count
                } else if let Some(view) = self.light_view(*input) {
                    view.count
                } else {
                    let view = self.view(*input);
                    self.b
                        .ins()
                        .load(types::I32, self.settled, view, offsets::VIEW_COUNT)
                };
                vec![count]
            }
            Op::Size(input) => {
                let view = self.view(*input);
                let w = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let h = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let d = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                match ty {
                    Type::Int => vec![w],
                    Type::Vec2 => vec![self.u32_to_f32(w), self.u32_to_f32(h)],
                    _ => vec![self.u32_to_f32(w), self.u32_to_f32(h), self.u32_to_f32(d)],
                }
            }
            Op::Sample(input) => {
                let tys = word_types(self.module, ty);
                // The run carries this element's place in every input, so
                // a `sample` is the loads alone.
                if let Some(at) = self.settled_view(*input).and_then(|view| view.at) {
                    return self.field_loads(*input, at, ty, &tys);
                }
                let (x, y, z, _) = self.coords.expect("entry point");
                let index = self.sample_index(*input, x, y, z);
                self.element_words(*input, index, ty, &tys)
            }
            Op::At(input, address) => {
                let at = if self.ty(address) == Type::Int
                    && self.safety.in_bounds_rows_at.contains(&id)
                {
                    self.words(address)[0]
                } else {
                    self.address_index(*input, address)
                };
                let tys = word_types(self.module, ty);
                self.element_words(*input, at, ty, &tys)
            }
            Op::Part { input, at, path } => {
                let tys = word_types(self.module, ty);
                // A scalar is its encoding's size in the input's memory,
                // a word in the scratch slot.
                let unit = self.module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .uniform_encoding()
                    .map_or(4, |encoding| encoding.bytes() as i64);
                // With no address, the part is loaded at its offset from
                // the place the run carries.
                let Some(at) = at else {
                    let within = self.part_offset(*input, path, byte_size(&tys) as usize / 4, unit);
                    if let Some(base) = self.settled_view(*input).and_then(|view| view.at) {
                        let offset = self.b.ins().uextend(self.ptr, within);
                        let base = self.b.ins().iadd(base, offset);
                        return self.field_loads(*input, base, ty, &tys);
                    }
                    let (x, y, z, _) = self.coords.expect("entry point");
                    let index = self.sample_index(*input, x, y, z);
                    return self.part_words(*input, index, within, ty, &tys);
                };
                let within = self.part_offset(*input, path, byte_size(&tys) as usize / 4, unit);
                let index =
                    if self.ty(at) == Type::Int && self.safety.in_bounds_rows_at.contains(&id) {
                        self.words(at)[0]
                    } else {
                        self.address_index(*input, at)
                    };
                self.part_words(*input, index, within, ty, &tys)
            }
            Op::AtLinear(input, position) => {
                let tys = word_types(self.module, ty);
                let encoding = self.module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .uniform_encoding()
                    .unwrap_or(Encoding::Word);
                let max_lanes = if self.ty(position) == Type::Vec3 {
                    8
                } else {
                    16
                };
                if encoding != Encoding::F16 && tys.len() <= max_lanes {
                    return self.linear_words(*input, position, ty, &tys);
                }
                let words = self.words(position);
                let out = self.scratch_addr();
                let index = self.i32c(*input as i64);
                let half = self.f32c(0.5);
                let (x, y, z) = match self.ty(position) {
                    Type::Float => (words[0], half, half),
                    Type::Vec2 => (words[0], words[1], half),
                    _ => (words[0], words[1], words[2]),
                };
                self.b
                    .ins()
                    .call(self.linear, &[self.ctx, index, x, y, z, out]);
                self.load_scratch(&tys)
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                let tys = word_types(self.module, ty);
                let words = self.words(at);
                let out = self.scratch_addr();
                let index = self.i32c(*input as i64);
                let half = self.f32c(0.5);
                let zero = self.f32c(0.0);
                let (x, y, z) = match self.ty(at) {
                    Type::Float => (words[0], half, half),
                    Type::Vec2 => (words[0], words[1], half),
                    _ => (words[0], words[1], words[2]),
                };
                let (mode, a0, a1, a2, a3) = if let Some(lod_id) = lod {
                    let lw = self.words(lod_id);
                    (1i64, lw[0], zero, zero, zero)
                } else if let Some((dx_id, dy_id)) = grad {
                    let dx = self.words(dx_id);
                    let dy = self.words(dy_id);
                    (2i64, dx[0], dx[1], dy[0], dy[1])
                } else {
                    (0i64, zero, zero, zero, zero)
                };
                let flags = self.i32c((mode << 1) | i64::from(*repeat));
                self.b.ins().call(
                    self.filtered,
                    &[self.ctx, index, x, y, z, flags, a0, a1, a2, a3, out],
                );
                self.load_scratch(&tys)
            }
            Op::Spend(counted) => {
                let ran = match self.ran.get(&counted.0) {
                    Some(ran) => *ran,
                    None => self.i32c(0),
                };
                vec![self.spend(ran)]
            }
            Op::Look => vec![self.look()],
            Op::Emit(pair) => {
                self.may_fail = true;
                // The pair's words go to the scratch slot; the helper keeps
                // them after the element's index, so the caller orders them
                // before the element's returned pair.
                let words = self.words(pair);
                let slot = self.scratch_addr();
                self.stores(&words, self.flags, slot);
                let element = self.element_index();
                // Counted in words: a 64-bit value is two.
                let bytes: u32 = words
                    .iter()
                    .map(|word| self.b.func.dfg.value_type(*word).bytes())
                    .sum();
                let n = self.i32c(i64::from(bytes / 4));
                self.b.ins().call(self.emit, &[self.ctx, element, slot, n]);
                words
            }
            Op::Put(input, address, value) => {
                let words = self.words(value);
                let port = &self.module.manifest.inputs[*input as usize];
                let encoding = port.ty.schema.uniform_encoding().unwrap_or(Encoding::Word);
                let is_memory = self.module.manifest.memories.contains(&port.name);
                let all_32bit = words
                    .iter()
                    .all(|w| self.b.func.dfg.value_type(*w).bytes() == 4);
                let inline_wide = encoding == Encoding::Word && words.len() <= 4 && all_32bit;
                let inline_narrow = cfg!(target_endian = "little")
                    && matches!(
                        encoding,
                        Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
                    )
                    && words.len() <= 4
                    && all_32bit;

                // Inline `Rows` memory writes to eliminate per-write C ABI
                // transitions and register clobbers on tight scan loops (e.g.
                // CPU/bus simulators writing bytes/words into persistent RAM)
                // while preserving exact dirty-page lineage for zero-copy reuse.
                if is_memory && self.ty(address) == Type::Int && (inline_wide || inline_narrow) {
                    let idx = self.words(address)[0];
                    let (base_words, count, element, changed_bits) = if let Some(lv) =
                        self.light_view(*input)
                    {
                        (lv.words, lv.count, lv.element, lv.changed_bits)
                    } else {
                        let vp = self.view(*input);
                        let bw = self
                            .b
                            .ins()
                            .load(self.ptr, self.settled, vp, offsets::VIEW_WORDS);
                        let cnt =
                            self.b
                                .ins()
                                .load(types::I32, self.settled, vp, offsets::VIEW_COUNT);
                        let elem =
                            self.b
                                .ins()
                                .load(types::I32, self.settled, vp, offsets::VIEW_BYTES);
                        let cb = Some(self.b.ins().load(
                            self.ptr,
                            self.settled,
                            vp,
                            offsets::VIEW_CHANGED_BITS,
                        ));
                        (bw, cnt, elem, cb)
                    };
                    // Unsigned `idx < count` checks both `idx >= 0` and `< count`.
                    let in_bounds = self.b.ins().icmp(IntCC::UnsignedLessThan, idx, count);
                    let write_blk = self.b.create_block();
                    let done_blk = self.b.create_block();
                    self.b.ins().brif(in_bounds, write_blk, &[], done_blk, &[]);
                    self.b.switch_to_block(write_blk);
                    self.b.seal_block(write_blk);

                    let byte_off = self.scale_element_bytes(*input, idx, element);
                    let off_ptr = self.b.ins().uextend(self.ptr, byte_off);
                    let dst = self.b.ins().iadd(base_words, off_ptr);

                    const PAGE_SHIFT: i64 = entelechy_abi::PAGE_WORDS.trailing_zeros() as i64;
                    let mark_page = |fx: &mut Self, cb: Value, word_idx: Value| {
                        let page = fx.b.ins().ushr_imm(word_idx, PAGE_SHIFT);
                        let slot = fx.b.ins().ushr_imm(page, 6);
                        let slot_bytes = fx.b.ins().ishl_imm(slot, 3);
                        let slot_off = if fx.ptr == types::I64 {
                            slot_bytes
                        } else {
                            fx.b.ins().ireduce(fx.ptr, slot_bytes)
                        };
                        let bit_addr = fx.b.ins().iadd(cb, slot_off);
                        let bit_pos = fx.b.ins().band_imm(page, 63);
                        let one64 = fx.b.ins().iconst(types::I64, 1);
                        let mask = fx.b.ins().ishl(one64, bit_pos);
                        let prev = fx.b.ins().load(types::I64, fx.flags, bit_addr, 0);
                        let next = fx.b.ins().bor(prev, mask);
                        fx.b.ins().store(fx.flags, next, bit_addr, 0);
                    };

                    if inline_narrow {
                        let unit = encoding.bytes() as i32;
                        let mask_bits = if unit == 1 { 0xFFi64 } else { 0xFFFFi64 };
                        let mut differs: Option<Value> = None;
                        for (k, &w) in words.iter().enumerate() {
                            let off = k as i32 * unit;
                            let old_u = if unit == 1 {
                                self.b.ins().uload8(types::I32, self.flags, dst, off)
                            } else {
                                self.b.ins().uload16(types::I32, self.flags, dst, off)
                            };
                            let new_u = self.b.ins().band_imm(w, mask_bits);
                            let ne = self.b.ins().icmp(IntCC::NotEqual, old_u, new_u);
                            differs = Some(match differs {
                                Some(prev) => self.b.ins().bor(prev, ne),
                                None => ne,
                            });
                        }
                        let mark_blk = self.b.create_block();
                        self.b.ins().brif(
                            differs.expect("at least one scalar"),
                            mark_blk,
                            &[],
                            done_blk,
                            &[],
                        );
                        self.b.switch_to_block(mark_blk);
                        self.b.seal_block(mark_blk);
                        for (k, &w) in words.iter().enumerate() {
                            let off = k as i32 * unit;
                            if unit == 1 {
                                self.b.ins().istore8(self.flags, w, dst, off);
                            } else {
                                self.b.ins().istore16(self.flags, w, dst, off);
                            }
                        }
                        if let Some(cb) = changed_bits {
                            let elem_bytes = (words.len() * encoding.bytes()) as i64;
                            let byte_off64 = self.b.ins().uextend(types::I64, byte_off);
                            let first_word = self.b.ins().ushr_imm(byte_off64, 2);
                            mark_page(self, cb, first_word);
                            if elem_bytes > 1 {
                                let last_byte = self.b.ins().iadd_imm(byte_off64, elem_bytes - 1);
                                let last_word = self.b.ins().ushr_imm(last_byte, 2);
                                mark_page(self, cb, last_word);
                            }
                        }
                        self.b.ins().jump(done_blk, &[]);
                    } else {
                        let mut differs: Option<Value> = None;
                        for (k, &w) in words.iter().enumerate() {
                            let off = (k * 4) as i32;
                            let new_i = if self.b.func.dfg.value_type(w) == types::F32 {
                                self.b.ins().bitcast(types::I32, MemFlags::new(), w)
                            } else {
                                w
                            };
                            let old_i = self.b.ins().load(types::I32, self.flags, dst, off);
                            let ne = self.b.ins().icmp(IntCC::NotEqual, old_i, new_i);
                            differs = Some(match differs {
                                Some(prev) => self.b.ins().bor(prev, ne),
                                None => ne,
                            });
                        }
                        let mark_blk = self.b.create_block();
                        self.b.ins().brif(
                            differs.expect("at least one word"),
                            mark_blk,
                            &[],
                            done_blk,
                            &[],
                        );
                        self.b.switch_to_block(mark_blk);
                        self.b.seal_block(mark_blk);
                        for (k, &w) in words.iter().enumerate() {
                            self.b.ins().store(self.flags, w, dst, (k * 4) as i32);
                        }
                        if let Some(cb) = changed_bits {
                            let stride = words.len() as i64;
                            let idx64 = self.b.ins().uextend(types::I64, idx);
                            let first_word = if stride == 1 {
                                idx64
                            } else {
                                self.b.ins().imul_imm(idx64, stride)
                            };
                            mark_page(self, cb, first_word);
                            if stride > 1 {
                                let last_word = self.b.ins().iadd_imm(first_word, stride - 1);
                                mark_page(self, cb, last_word);
                            }
                        }
                        self.b.ins().jump(done_blk, &[]);
                    }
                    self.b.switch_to_block(done_blk);
                    self.b.seal_block(done_blk);
                    return words;
                }

                // Fallback: store to scratch slot and call the C ABI helper.
                let slot = self.scratch_addr();
                self.stores(&words, self.flags, slot);
                let index = self.i32c(*input as i64);
                let address_words = self.words(address);
                match self.ty(address) {
                    Type::Int => {
                        self.b
                            .ins()
                            .call(self.put_rows, &[self.ctx, index, address_words[0], slot]);
                    }
                    ty => {
                        let zero = self.f32c(0.0);
                        let (x, y, z) = match ty {
                            Type::Vec2 => (address_words[0], address_words[1], zero),
                            _ => (address_words[0], address_words[1], address_words[2]),
                        };
                        self.b
                            .ins()
                            .call(self.put, &[self.ctx, index, x, y, z, slot]);
                    }
                }
                words
            }
        }
    }

    fn binary(
        &mut self,
        id: entelechy_ir::ValueId,
        op: BinaryOp,
        a: &entelechy_ir::ValueId,
        b: &entelechy_ir::ValueId,
    ) -> Vec<Value> {
        let (ta, tb) = (self.ty(a), self.ty(b));
        let (wa, wb) = (self.words(a), self.words(b));
        let int_like = ta.is_int_kind() || tb.is_int_kind();
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul if int_like => {
                if self.safety.no_overflow_int.contains(&id) {
                    return self.zip2(&wa, &wb, |fx, x, y| match op {
                        BinaryOp::Add => fx.b.ins().iadd(x, y),
                        BinaryOp::Sub => fx.b.ins().isub(x, y),
                        _ => fx.b.ins().imul(x, y),
                    });
                }
                self.zip2(&wa, &wb, |fx, x, y| {
                    let (v, overflow) = match op {
                        BinaryOp::Add => fx.b.ins().sadd_overflow(x, y),
                        BinaryOp::Sub => fx.b.ins().ssub_overflow(x, y),
                        _ => fx.b.ins().smul_overflow(x, y),
                    };
                    fx.fail_if(overflow, OVERFLOW);
                    v
                })
            }
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                if self.safety.safe_div_rem.contains(&id) {
                    return self.zip2(&wa, &wb, |fx, x, y| {
                        if op == BinaryOp::Div {
                            fx.b.ins().sdiv(x, y)
                        } else {
                            fx.b.ins().srem(x, y)
                        }
                    });
                }
                // A zero divisor and MIN / -1 fail; the division runs on a
                // safe divisor so it cannot trap.
                self.zip2(&wa, &wb, |fx, x, y| {
                    let zero = fx.b.ins().icmp_imm(IntCC::Equal, y, 0);
                    fx.fail_if(zero, DIVISION_BY_ZERO);
                    let min = if fx.b.func.dfg.value_type(x) == types::I64 {
                        i64::MIN
                    } else {
                        i64::from(i32::MIN)
                    };
                    let is_min = fx.b.ins().icmp_imm(IntCC::Equal, x, min);
                    let minus_one = fx.b.ins().icmp_imm(IntCC::Equal, y, -1);
                    let overflow = fx.b.ins().band(is_min, minus_one);
                    fx.fail_if(overflow, OVERFLOW);
                    let unsafe_ = fx.b.ins().bor(zero, overflow);
                    let one = fx.iconst(y, 1);
                    let divisor = fx.b.ins().select(unsafe_, one, y);
                    if op == BinaryOp::Div {
                        fx.b.ins().sdiv(x, divisor)
                    } else {
                        fx.b.ins().srem(x, divisor)
                    }
                })
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                self.zip2(&wa, &wb, |fx, x, y| match op {
                    BinaryOp::Add => fx.b.ins().fadd(x, y),
                    BinaryOp::Sub => fx.b.ins().fsub(x, y),
                    BinaryOp::Mul => fx.b.ins().fmul(x, y),
                    _ => fx.b.ins().fdiv(x, y),
                })
            }
            BinaryOp::Rem => self.zip2(&wa, &wb, |fx, x, y| {
                let fmod = if fx.b.func.dfg.value_type(x) == types::F64 {
                    fx.fmod
                } else {
                    fx.fmodf
                };
                let call = fx.b.ins().call(fmod, &[x, y]);
                fx.b.inst_results(call)[0]
            }),
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let cond = if ta.is_int_kind() {
                    let cc = match op {
                        BinaryOp::Less => IntCC::SignedLessThan,
                        BinaryOp::LessEqual => IntCC::SignedLessThanOrEqual,
                        BinaryOp::Greater => IntCC::SignedGreaterThan,
                        _ => IntCC::SignedGreaterThanOrEqual,
                    };
                    self.b.ins().icmp(cc, wa[0], wb[0])
                } else {
                    let cc = match op {
                        BinaryOp::Less => FloatCC::LessThan,
                        BinaryOp::LessEqual => FloatCC::LessThanOrEqual,
                        BinaryOp::Greater => FloatCC::GreaterThan,
                        _ => FloatCC::GreaterThanOrEqual,
                    };
                    self.b.ins().fcmp(cc, wa[0], wb[0])
                };
                vec![self.word_of(cond)]
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let mut all: Option<Value> = None;
                for (x, y) in wa.iter().zip(&wb) {
                    let same = if (ta.is_int_kind() || ta == Type::Bool) && tb == ta {
                        self.b.ins().icmp(IntCC::Equal, *x, *y)
                    } else {
                        self.b.ins().fcmp(FloatCC::Equal, *x, *y)
                    };
                    all = Some(match all {
                        Some(prior) => self.b.ins().band(prior, same),
                        None => same,
                    });
                }
                let equal = all.expect("an operand has words");
                let word = self.word_of(equal);
                if op == BinaryOp::NotEqual {
                    vec![self.b.ins().bxor_imm(word, 1)]
                } else {
                    vec![word]
                }
            }
            BinaryOp::And => vec![self.b.ins().band(wa[0], wb[0])],
            BinaryOp::Or => vec![self.b.ins().bor(wa[0], wb[0])],
            BinaryOp::BitAnd => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().band(x, y)),
            BinaryOp::BitOr => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().bor(x, y)),
            BinaryOp::BitXor => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().bxor(x, y)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => self.zip2(&wa, &wb, |fx, x, y| {
                // The count modulo the width: 32, or 64 for a long.
                let bits = i64::from(fx.b.func.dfg.value_type(x).bits());
                let count = fx.b.ins().band_imm(y, bits - 1);
                match op {
                    BinaryOp::Shl => fx.b.ins().ishl(x, count),
                    BinaryOp::Shr => fx.b.ins().sshr(x, count),
                    _ => fx.b.ins().ushr(x, count),
                }
            }),
        }
    }

    fn intrinsic(&mut self, intrinsic: Intrinsic, args: &[entelechy_ir::ValueId]) -> Vec<Value> {
        let w: Vec<Vec<Value>> = args.iter().map(|a| self.words(a)).collect();
        let is_int = |fx: &Self, k: usize| fx.ty(&args[k]).is_int_kind();
        let map1 = |fx: &mut Self, f: &mut dyn FnMut(&mut Self, Value) -> Value| -> Vec<Value> {
            w[0].iter().map(|v| f(fx, *v)).collect()
        };
        match intrinsic {
            Intrinsic::Floor => map1(self, &mut |fx, v| fx.b.ins().floor(v)),
            Intrinsic::Ceil => map1(self, &mut |fx, v| fx.b.ins().ceil(v)),
            Intrinsic::Round => map1(self, &mut |fx, v| fx.b.ins().nearest(v)),
            Intrinsic::Sqrt => map1(self, &mut |fx, v| fx.b.ins().sqrt(v)),
            Intrinsic::Fract => map1(self, &mut |fx, v| {
                let f = fx.b.ins().floor(v);
                fx.b.ins().fsub(v, f)
            }),
            Intrinsic::Abs if is_int(self, 0) => map1(self, &mut |fx, v| fx.b.ins().iabs(v)),
            Intrinsic::Abs => map1(self, &mut |fx, v| fx.b.ins().fabs(v)),
            Intrinsic::Sign if is_int(self, 0) => map1(self, &mut |fx, v| {
                let pos = fx.b.ins().icmp_imm(IntCC::SignedGreaterThan, v, 0);
                let neg = fx.b.ins().icmp_imm(IntCC::SignedLessThan, v, 0);
                let one = fx.iconst(v, 1);
                let minus = fx.iconst(v, -1);
                let zero = fx.iconst(v, 0);
                let low = fx.b.ins().select(neg, minus, zero);
                fx.b.ins().select(pos, one, low)
            }),
            Intrinsic::Sign => map1(self, &mut |fx, v| {
                let zero = fx.fconst(v, 0.0);
                let pos = fx.b.ins().fcmp(FloatCC::GreaterThan, v, zero);
                let neg = fx.b.ins().fcmp(FloatCC::LessThan, v, zero);
                let one = fx.fconst(v, 1.0);
                let minus = fx.fconst(v, -1.0);
                let low = fx.b.ins().select(neg, minus, zero);
                fx.b.ins().select(pos, one, low)
            }),
            Intrinsic::Trunc => map1(self, &mut |fx, v| fx.b.ins().trunc(v)),
            Intrinsic::Fma => self.zip3(&w[0], &w[1], &w[2], |fx, a, b, c| fx.b.ins().fma(a, b, c)),
            Intrinsic::Popcount => vec![self.b.ins().popcnt(w[0][0])],
            Intrinsic::Clz => vec![self.b.ins().clz(w[0][0])],
            Intrinsic::Ctz => vec![self.b.ins().ctz(w[0][0])],
            Intrinsic::Rotl => {
                let count = self.b.ins().band_imm(w[1][0], 31);
                vec![self.b.ins().rotl(w[0][0], count)]
            }
            Intrinsic::Rotr => {
                let count = self.b.ins().band_imm(w[1][0], 31);
                vec![self.b.ins().rotr(w[0][0], count)]
            }
            Intrinsic::Ult => {
                let below = self.b.ins().icmp(IntCC::UnsignedLessThan, w[0][0], w[1][0]);
                vec![self.word_of(below)]
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let zero = self.b.ins().icmp_imm(IntCC::Equal, w[1][0], 0);
                self.fail_if(zero, DIVISION_BY_ZERO);
                // A zero divisor is reported above and replaced by one so
                // the division cannot trap.
                let one = self.i32c(1);
                let divisor = self.b.ins().select(zero, one, w[1][0]);
                if intrinsic == Intrinsic::Udiv {
                    vec![self.b.ins().udiv(w[0][0], divisor)]
                } else {
                    vec![self.b.ins().urem(w[0][0], divisor)]
                }
            }
            Intrinsic::Mulhi => vec![self.b.ins().smulhi(w[0][0], w[1][0])],
            Intrinsic::Umulhi => vec![self.b.ins().umulhi(w[0][0], w[1][0])],
            Intrinsic::Bits => vec![self.b.ins().bitcast(types::I32, MemFlags::new(), w[0][0])],
            Intrinsic::FromBits => vec![self.b.ins().bitcast(types::F32, MemFlags::new(), w[0][0])],
            Intrinsic::StopGrad => w[0].clone(),
            Intrinsic::Sin
            | Intrinsic::Cos
            | Intrinsic::Tan
            | Intrinsic::Asin
            | Intrinsic::Acos
            | Intrinsic::Atan
            | Intrinsic::Exp
            | Intrinsic::Log
            | Intrinsic::Exp2
            | Intrinsic::Log2
            | Intrinsic::Sinh
            | Intrinsic::Cosh
            | Intrinsic::Tanh => {
                let table = if self.ty(&args[0]).is_64bit() {
                    &self.unary64
                } else {
                    &self.unary
                };
                let func = table
                    .iter()
                    .find(|(i, _)| *i == intrinsic)
                    .map(|(_, f)| *f)
                    .expect("declared");
                map1(self, &mut |fx, v| {
                    let call = fx.b.ins().call(func, &[v]);
                    fx.b.inst_results(call)[0]
                })
            }
            Intrinsic::Min if is_int(self, 0) => {
                self.zip2(&w[0], &w[1], |fx, x, y| fx.b.ins().smin(x, y))
            }
            Intrinsic::Max if is_int(self, 0) => {
                self.zip2(&w[0], &w[1], |fx, x, y| fx.b.ins().smax(x, y))
            }
            Intrinsic::AddWrap => vec![self.b.ins().iadd(w[0][0], w[1][0])],
            Intrinsic::ToFloat | Intrinsic::ToInt if self.ty(&args[0]).is_64bit() => {
                self.conversion(intrinsic, args, &w[0])
            }
            Intrinsic::ToDouble | Intrinsic::ToLong => self.conversion(intrinsic, args, &w[0]),
            Intrinsic::SubWrap => vec![self.b.ins().isub(w[0][0], w[1][0])],
            Intrinsic::MulWrap => vec![self.b.ins().imul(w[0][0], w[1][0])],
            Intrinsic::Min => self.zip2(&w[0], &w[1], |fx, x, y| fx.fmin(x, y)),
            Intrinsic::Max => self.zip2(&w[0], &w[1], |fx, x, y| fx.fmax(x, y)),
            Intrinsic::Clamp if is_int(self, 0) => {
                self.zip3(&w[0], &w[1], &w[2], |fx, v, low, high| {
                    let floored = fx.b.ins().smax(v, low);
                    fx.b.ins().smin(floored, high)
                })
            }
            Intrinsic::Clamp => self.zip3(&w[0], &w[1], &w[2], |fx, v, low, high| {
                let floored = fx.fmax(v, low);
                fx.fmin(floored, high)
            }),
            Intrinsic::Mix => self.zip3(&w[0], &w[1], &w[2], |fx, a, b, t| {
                let span = fx.b.ins().fsub(b, a);
                let scaled = fx.b.ins().fmul(span, t);
                fx.b.ins().fadd(a, scaled)
            }),
            Intrinsic::ToFloat => map1(self, &mut |fx, v| fx.b.ins().fcvt_from_sint(types::F32, v)),
            Intrinsic::ToInt => {
                if matches!(self.ty(&args[0]), Type::Int | Type::Bool) {
                    vec![w[0][0]]
                } else {
                    map1(self, &mut |fx, v| {
                        fx.b.ins().fcvt_to_sint_sat(types::I32, v)
                    })
                }
            }
            Intrinsic::Pow => self.zip2(&w[0], &w[1], |fx, x, y| {
                let pow = if fx.b.func.dfg.value_type(x) == types::F64 {
                    fx.pow
                } else {
                    fx.powf
                };
                let call = fx.b.ins().call(pow, &[x, y]);
                fx.b.inst_results(call)[0]
            }),
            Intrinsic::Step => self.zip2(&w[0], &w[1], |fx, edge, x| {
                let ge = fx.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x, edge);
                let one = fx.fconst(x, 1.0);
                let zero = fx.fconst(x, 0.0);
                fx.b.ins().select(ge, one, zero)
            }),
            Intrinsic::Smoothstep => self.zip3(&w[0], &w[1], &w[2], |fx, low, high, x| {
                let num = fx.b.ins().fsub(x, low);
                let den = fx.b.ins().fsub(high, low);
                let t = fx.b.ins().fdiv(num, den);
                let zero = fx.fconst(t, 0.0);
                let one = fx.fconst(t, 1.0);
                // The same NaN-handling clamp as `clamp`, so the two agree.
                let t = fx.fmax(t, zero);
                let t = fx.fmin(t, one);
                let two = fx.fconst(t, 2.0);
                let three = fx.fconst(t, 3.0);
                let tt = fx.b.ins().fmul(t, t);
                let twice = fx.b.ins().fmul(two, t);
                let rest = fx.b.ins().fsub(three, twice);
                fx.b.ins().fmul(tt, rest)
            }),
            Intrinsic::Atan2 => {
                let atan2 = if self.ty(&args[0]) == Type::Double {
                    self.atan2
                } else {
                    self.atan2f
                };
                let call = self.b.ins().call(atan2, &[w[0][0], w[1][0]]);
                vec![self.b.inst_results(call)[0]]
            }
        }
    }
}

/// Whether an extraction reads out of a value holding a 64-bit scalar,
/// whose words a table would misplace.
fn instruction_reads_wide<M: CraneliftModule>(fx: &Fx<'_, '_, M>, op: &Op) -> bool {
    match op {
        Op::Extract(source, _) => holds_wide(fx.module, fx.ty(source)),
        _ => false,
    }
}

/// Whether both arms of a scalar `Op::If` are leaf-only, tiny (`<= 2` ops
/// per arm), strictly pure, fault-free, memory-free, and call-free so lowering
/// to `select` (`csel`/`fcsel`/`cmov`) avoids branch mispredictions without
/// ever executing dead heavy work on coherent outer branches.
fn scalar_if_is_select_safe(then_body: &[Instruction], else_body: &[Instruction]) -> bool {
    if then_body.len() > 2 || else_body.len() > 2 {
        return false;
    }
    let arm_safe = |body: &[Instruction]| {
        body.iter().all(|inst| {
            !op_can_fail(inst.ty, &inst.op)
                && matches!(
                    &inst.op,
                    Op::Const(_)
                        | Op::Param(_)
                        | Op::Arg(_)
                        | Op::Carried
                        | Op::Index
                        | Op::Unary(..)
                        | Op::Binary(..)
                        | Op::Construct(_)
                        | Op::Extract(..)
                        | Op::Intrinsic(
                            Intrinsic::Abs
                                | Intrinsic::Sign
                                | Intrinsic::Floor
                                | Intrinsic::Ceil
                                | Intrinsic::Round
                                | Intrinsic::Trunc
                                | Intrinsic::Fract
                                | Intrinsic::Min
                                | Intrinsic::Max
                                | Intrinsic::Clamp
                                | Intrinsic::Mix
                                | Intrinsic::Step
                                | Intrinsic::Fma
                                | Intrinsic::ToFloat
                                | Intrinsic::ToInt
                                | Intrinsic::ToDouble
                                | Intrinsic::ToLong
                                | Intrinsic::Bits
                                | Intrinsic::FromBits
                                | Intrinsic::AddWrap
                                | Intrinsic::SubWrap
                                | Intrinsic::MulWrap
                                | Intrinsic::Ult
                                | Intrinsic::StopGrad,
                            _,
                        )
                )
        })
    };
    arm_safe(then_body) && arm_safe(else_body)
}

/// Whether an instruction can trigger a runtime arithmetic fault.
pub(crate) fn op_can_fail(ty: Type, op: &Op) -> bool {
    match op {
        Op::Unary(UnaryOp::Neg, _) => ty.is_int_kind(),
        Op::Binary(
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem,
            _,
            _,
        ) => ty.is_int_kind(),
        Op::Intrinsic(Intrinsic::Udiv | Intrinsic::Urem, _) => true,
        _ => false,
    }
}

/// Computes which helper functions in `module.functions` read or update work
/// accounting (`Op::Spend`, `Op::Look`, or transitive calls to such helpers).
/// Leaf/loop-free helpers return `false` and skip `ctx.work`/`ctx.looked` sync.
fn functions_use_work(module: &Module) -> Vec<bool> {
    fn body_uses_work(body: &[Instruction], fn_work: &[bool]) -> bool {
        for inst in body {
            match &inst.op {
                Op::Spend(_) | Op::Look => return true,
                Op::Call(callee, _) => {
                    if fn_work.get(*callee as usize).copied().unwrap_or(true) {
                        return true;
                    }
                }
                op => {
                    if op.blocks().iter().any(|b| body_uses_work(&b.body, fn_work)) {
                        return true;
                    }
                }
            }
        }
        false
    }
    let mut uses = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        uses.push(body_uses_work(&func.body, &uses));
    }
    uses
}

/// Computes which helper functions in `module.functions` are pure, fault-free,
/// loop-free, and independent of per-element `x` coordinates (`Coord`/`Element`/
/// `Sample`/`Part{at:None}`), so calls with row-invariant arguments can hoist
/// out of `map_run`'s scanline loop.
pub(crate) fn pure_row_inv_functions(module: &Module) -> Vec<bool> {
    fn body_pure(body: &[Instruction], pure_fns: &[bool]) -> bool {
        for inst in body {
            if op_can_fail(inst.ty, &inst.op) {
                return false;
            }
            match &inst.op {
                Op::Coord
                | Op::Element
                | Op::Sample(_)
                | Op::Part { at: None, .. }
                | Op::Lane
                | Op::Carried
                | Op::Index
                | Op::Put(..)
                | Op::Emit(_)
                | Op::Spend(_)
                | Op::Look
                | Op::Exchange(..)
                | Op::Loop { .. }
                | Op::Each { .. }
                | Op::Lanes { .. } => return false,
                Op::Call(callee, _) => {
                    if !pure_fns.get(*callee as usize).copied().unwrap_or(false) {
                        return false;
                    }
                }
                op => {
                    if !op.blocks().iter().all(|b| body_pure(&b.body, pure_fns)) {
                        return false;
                    }
                }
            }
        }
        true
    }
    let mut pure = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        let ok = body_pure(&func.body, &pure);
        pure.push(ok);
    }
    pure
}

/// Whether `inst` is pure, fault-free, and depends only on values in `known`
/// (safe to evaluate once per scanline before `map_run`'s `x` loop).
pub(crate) fn inst_is_row_invariant(
    inst: &Instruction,
    known: &std::collections::HashSet<u32>,
    pure_fns: &[bool],
) -> bool {
    fn block_ok(
        block: &entelechy_ir::Block,
        outer: &std::collections::HashSet<u32>,
        pure_fns: &[bool],
    ) -> bool {
        let mut local = outer.clone();
        for inner in &block.body {
            if !inst_is_row_invariant(inner, &local, pure_fns) {
                return false;
            }
            local.insert(inner.id.0);
        }
        local.contains(&block.result.0)
    }
    if op_can_fail(inst.ty, &inst.op) {
        return false;
    }
    match &inst.op {
        Op::Coord
        | Op::Element
        | Op::Sample(_)
        | Op::Part { at: None, .. }
        | Op::Lane
        | Op::Carried
        | Op::Index
        | Op::Put(..)
        | Op::Emit(_)
        | Op::Spend(_)
        | Op::Look
        | Op::Exchange(..)
        | Op::Loop { .. }
        | Op::Each { .. }
        | Op::Lanes { .. } => false,
        Op::Call(callee, args) => {
            pure_fns.get(*callee as usize).copied().unwrap_or(false)
                && args.iter().all(|a| known.contains(&a.0))
        }
        Op::If {
            condition,
            then,
            otherwise,
        } => {
            known.contains(&condition.0)
                && block_ok(then, known, pure_fns)
                && block_ok(otherwise, known, pure_fns)
        }
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            known.contains(&scrutinee.0)
                && arms.iter().all(|(_, b)| block_ok(b, known, pure_fns))
                && block_ok(otherwise, known, pure_fns)
        }
        op => {
            let mut all_known = true;
            op.for_each_operand(|v| {
                if !known.contains(&v.0) {
                    all_known = false;
                }
            });
            all_known
        }
    }
}

/// The values `body` indexes at a computed place, nested blocks included.
fn indexed(body: &[Instruction]) -> std::collections::HashSet<u32> {
    fn walk(body: &[Instruction], out: &mut std::collections::HashSet<u32>) {
        for instruction in body {
            if let Op::Subscript(array, _) = instruction.op {
                out.insert(array.0);
            }
            for block in instruction.op.blocks() {
                walk(&block.body, out);
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(body, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_initial_reserve_grows_across_code_and_tables() {
        let mut tables = String::new();
        for k in 0..8 {
            let elems: Vec<String> = (0..128)
                .map(|i| format!("{:.1}", (i + k * 7) as f32))
                .collect();
            tables.push_str(&format!(
                "fn t{k}(i: Int) -> Float {{ let a = [{}]; return a[i % 128]; }}\n",
                elems.join(", ")
            ));
        }
        let source = format!(
            "kernel test.grow@1 {{
                requires {{ field.write; }}
                output out: Rows<Float>;
                {tables}
                compute {{
                    let e = element();
                    return t0(e) + t1(e) + t2(e) + t3(e) + t4(e) + t5(e) + t6(e) + t7(e);
                }}
            }}"
        );
        let module = entelechy_compiler::compile(&source).unwrap();
        let estimated = estimate_reserve(&module);
        assert!((64 * 1024..=4 * 1024 * 1024).contains(&estimated));
        let backend = crate::JitBackend::new().unwrap();
        // Force at least one exhaustion retry by starting at a single 4 KiB page.
        let code = compile_from_reserve(&module, backend.isa.clone(), 4096).unwrap();
        assert_ne!(code.entry, 0);
        unsafe { code.module.free_memory() };
    }
}
