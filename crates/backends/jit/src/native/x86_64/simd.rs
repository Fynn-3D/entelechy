//! First-party width-polymorphic x86-64 SPMD native compiler (`8-wide AVX2` / `4-wide SSE4.1/4.2`) for `Mode::Map`.
//!
//! Emits a `SimdEntry` (`fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32`)
//! and any called SIMD helper functions directly into the module's [`Asm`]
//! buffer (supporting both SysV AMD64 on macOS/Linux and Win64 ABI on Windows).
//! Dispatches at compile time via [`CpuFeatures::host().avx2`]:
//! - **AVX2 hosts**: 8 horizontally adjacent elements per iteration in 256-bit
//!   `YMM1..YMM13` with 3-operand VEX instructions, hardware 8-wide variable
//!   shifts (`VPSLLVD`/`VPSRLVD`/`VPSRAVD`), 256-bit `VFMADD213PS`, 4-byte
//!   RIP-relative `VBROADCASTSS`, `VPMOVZXBD`/`SXBD`/`ZXWD`/`SXWD` narrow loads,
//!   8-wide AoS<->SoA transposes, and clean `VZEROUPPER` ABI transitions;
//! - **SSE4.1/4.2 hosts**: 100% bit-identical 4-wide 128-bit `XMM1..XMM13`
//!   fallback.
//!
//! - Shared `native/analysis.rs` passes: Row-Invariant LICM scanline hoisting,
//!   path-insensitive global integer interval proofs (`collect_global_safe_ints`),
//!   lane-uniform propagation (uniform `If`/`Match`/`Loop`/1D `At`/LUT), and
//!   `SignedDivMagic` 4-wide constant division/remainder via SSE4.1 `PMULDQ`;
//! - Zero-copy SSA aliasing (`Op::Carried`, `Op::Extract`, non-converting
//!   `Op::Construct`) and multi-lane `VLoc::Const32` literals;
//! - 4×4 SSE matrix transpose for contiguous `Vec4` loads/stores (`LD1`/`LD2`/`LD4`
//!   & `ST1`/`ST2`/`ST4`) plus inline 2D bilinear `Op::AtLinear`;
//! - Speculative 4-lane integer fault tracking into pinned `XMM13` (`trap_vec`)
//!   with exact clean bailout to scalar replay on fault;
//! - Predicated `active_mask` control flow with `PTEST` coherent branch/arm
//!   skipping and SSE4.1 `BLENDVPS`, plus 4-wide helper functions & work budget.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{
    BinaryOp, Function, Instruction, Intrinsic, Module, Op, Step, UnaryOp, Validated, ValueId,
};

use super::asm::{Asm, Cc, Label, Reg, X64Target, Xmm, cmp_ps, round_mode};
use crate::layout::{self, ConstMatchTable, const_match_table, field_offset, holds_wide};
use crate::native::analysis::{
    RowInvariantPlan, SignedDivMagic, can_inline_linear, collect_called_fns,
    collect_const_fn_words, collect_constants, collect_global_safe_ints, collect_mask_bools,
    collect_row_invariant, collect_stencil_2d, collect_types, collect_uniform_vals,
    find_divergent_wide_loop, port_encoding, pure_row_inv_functions, signed_div_magic,
};
use crate::offsets;

/// Diagnostic summary of whether x86-64 SIMD (`AVX2 8-wide` or `SSE4.1 4-wide`) was emitted.
#[derive(Clone, Debug)]
pub(crate) struct NativeSimdOutcome {
    pub(crate) loss: Option<&'static str>,
    pub(crate) pass: &'static str,
    pub(crate) reason: String,
    #[allow(dead_code)]
    pub(crate) elided_checks_extra: Option<usize>,
}

impl NativeSimdOutcome {
    pub(crate) fn accepted(avx2: bool) -> Self {
        if avx2 {
            Self {
                loss: None,
                pass: "native.avx2_8wide",
                reason: "compiled 8-wide x86-64 AVX2 SPMD entry".to_owned(),
                elided_checks_extra: None,
            }
        } else {
            Self {
                loss: None,
                pass: "native.sse41_4wide",
                reason: "compiled 4-wide x86-64 SSE4.1 SPMD entry".to_owned(),
                elided_checks_extra: None,
            }
        }
    }

    pub(crate) fn not_map() -> Self {
        Self {
            loss: None,
            pass: "native.scalar",
            reason: "non-Map mode uses scalar native x86-64 code".to_owned(),
            elided_checks_extra: None,
        }
    }

    fn declined(avx2: bool, loss: &'static str, reason: impl Into<String>) -> Self {
        Self {
            loss: Some(loss),
            pass: if avx2 {
                "native.avx2_8wide"
            } else {
                "native.sse41_4wide"
            },
            reason: reason.into(),
            elided_checks_extra: None,
        }
    }
}

/// Where one SIMD vector lane (`8 x 32-bit` AVX2 YMM or `4 x 32-bit` SSE4.1 XMM) lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VLoc {
    /// Physical vector register (`YMM1..YMM13` in AVX2, `XMM1..XMM13` in SSE4.1).
    Reg(Xmm),
    /// RSP-relative stack slot (`[RSP + off]`, 32 B in AVX2 / 16 B in SSE4.1).
    Stack(i32),
    /// Compile-time uniform 32-bit scalar constant broadcast on demand.
    Const32(u32),
}

#[derive(Clone, Copy)]
struct SimdLoopSlots {
    idx_scalar_off: i32,
    limit_scalar_off: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalesceKind {
    KeepElse,
    KeepThen,
    PureThenHeavyElse,
}

#[derive(Clone, Copy)]
struct SimdView {
    words_off: i32,
    element_off: i32,
    width_off: i32,
    height_off: i32,
    last_x_off: i32,
    last_y_off: i32,
    last_z_off: i32,
    count_off: i32,
    row_off: i32,
    stencil_excl_off: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimdFnKind {
    Entry,
    Helper(usize),
}

struct FnMeta {
    types: Vec<Type>,
    uniform: Vec<bool>,
    mask_bools: Vec<bool>,
    global_safe_arith: HashSet<u32>,
    global_safe_div: HashSet<u32>,
    stencil_2d: HashMap<u32, (i32, i32)>,
    read_inputs: HashSet<u32>,
    const_tables: HashMap<u32, ConstMatchTable>,
    const_arrays: HashMap<u32, Vec<u32>>,
    max_subscript_lanes: usize,
    loop_ids: Vec<u32>,
    max_cf_depth: usize,
    has_inline_linear_2d: bool,
    max_fallback_linear_words: usize,
    max_call_arg_lanes: usize,
    max_call_ret_lanes: usize,
    max_loop_carried_lanes: usize,
    has_trap: bool,
}

/// Attempts to emit an x86-64 `SimdEntry` (`8-wide AVX2` when supported by the
/// host CPU, falling back cleanly to `4-wide SSE4.1/4.2`) plus any called SIMD
/// helper functions for `module` into `asm`.
pub(crate) fn compile_simd_into(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
    target: X64Target,
) -> (Option<usize>, NativeSimdOutcome) {
    let want_avx2 = target.features.avx2;
    let (entry, outcome) = compile_simd_with_mode(asm, module, safety, target, want_avx2);
    if entry.is_none() && want_avx2 && outcome.loss == Some("simd_frame_budget") {
        // If a large kernel exceeds the 256-bit frame budget, fall back to
        // 4-wide SSE4.1 rather than dropping all the way to scalar.
        return compile_simd_with_mode(asm, module, safety, target, false);
    }
    (entry, outcome)
}

fn compile_simd_with_mode(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
    target: X64Target,
    avx2: bool,
) -> (Option<usize>, NativeSimdOutcome) {
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return (
                None,
                NativeSimdOutcome::declined(avx2, "simd_wide_port", "64-bit port uses scalar path"),
            );
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_param",
                    "64-bit param uses scalar path",
                ),
            );
        }
    }

    let mut called_fns = HashSet::new();
    collect_called_fns(module, &module.entry.body, &mut called_fns);

    for &idx in &called_fns {
        if let Some((count, words)) = find_divergent_wide_loop(module, &module.functions[idx].body)
        {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_divergent_wide_loop",
                    format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
                ),
            );
        }
    }
    if let Some((count, words)) = find_divergent_wide_loop(module, &module.entry.body) {
        return (
            None,
            NativeSimdOutcome::declined(
                avx2,
                "simd_divergent_wide_loop",
                format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
            ),
        );
    }

    let pure_fns = pure_row_inv_functions(module, safety);
    let const_fn_words = collect_const_fn_words(module);
    let mut helper_metas: Vec<Option<FnMeta>> = (0..module.functions.len()).map(|_| None).collect();
    let mut any_trap = false;

    for (idx, slot) in helper_metas.iter_mut().enumerate() {
        if !called_fns.contains(&idx) {
            continue;
        }
        let func = &module.functions[idx];
        if func.args.iter().any(|&t| holds_wide(module, t))
            || holds_wide(module, func.result_type())
        {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_helper",
                    "64-bit helper uses scalar path",
                ),
            );
        }
        let arg_lanes: usize = func
            .args
            .iter()
            .map(|&t| layout::lanes(module, t).len())
            .sum();
        if arg_lanes > 48 {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_helper",
                    "helper exceeds SIMD arg budget",
                ),
            );
        }
        match analyze_function(module, func, &safety.functions[idx], &pure_fns, true) {
            Ok(meta) => {
                any_trap |= meta.has_trap;
                *slot = Some(meta);
            }
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(avx2, loss, why)),
        }
    }

    let mut entry_meta =
        match analyze_function(module, &module.entry, &safety.entry, &pure_fns, false) {
            Ok(m) => m,
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(avx2, loss, why)),
        };
    any_trap |= entry_meta.has_trap || (module.counts_work() && !called_fns.is_empty());

    let entry_row_inv = collect_row_invariant(
        module,
        &module.entry,
        &safety.entry,
        &entry_meta.global_safe_arith,
        &entry_meta.global_safe_div,
        &pure_fns,
        &entry_meta.types,
        96,
    );

    let mut helper_plans: Vec<Option<VRegPlan>> =
        (0..module.functions.len()).map(|_| None).collect();
    let mut max_helper_frame = 0u32;
    let width_label = if avx2 { "8-wide AVX2" } else { "4-wide SSE4.1" };
    for idx in 0..module.functions.len() {
        let Some(meta) = &helper_metas[idx] else {
            continue;
        };
        let plan = allocate_vregs(
            target,
            module,
            &module.functions[idx],
            &meta.types,
            &meta.uniform,
            &meta.global_safe_arith,
            &const_fn_words,
            &meta.const_tables,
            None,
            any_trap,
            avx2,
        );
        let est = estimate_frame(
            target,
            meta,
            &plan,
            SimdFnKind::Helper(idx),
            any_trap,
            module.counts_work(),
            avx2,
        );
        if est > 64 * 1024 {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_frame_budget",
                    format!("{width_label} helper frame ({est} B) exceeded budget"),
                ),
            );
        }
        max_helper_frame = max_helper_frame.max(est);
        helper_plans[idx] = Some(plan);
    }

    let entry_plan = allocate_vregs(
        target,
        module,
        &module.entry,
        &entry_meta.types,
        &entry_meta.uniform,
        &entry_meta.global_safe_arith,
        &const_fn_words,
        &entry_meta.const_tables,
        Some(&entry_row_inv),
        any_trap,
        avx2,
    );
    let entry_est = estimate_frame(
        target,
        &entry_meta,
        &entry_plan,
        SimdFnKind::Entry,
        any_trap,
        module.counts_work(),
        avx2,
    );
    if (entry_est + max_helper_frame) as usize > crate::frame::MAX_FRAME_BYTES / 2 {
        return (
            None,
            NativeSimdOutcome::declined(
                avx2,
                "simd_frame_budget",
                format!("{width_label} frame ({entry_est} B) exceeded budget"),
            ),
        );
    }

    let vfn_labels: Vec<Label> = (0..module.functions.len()).map(|_| asm.label()).collect();
    let mut rodata_tables: Vec<(Label, Vec<u32>)> = Vec::new();

    for idx in 0..module.functions.len() {
        let (Some(mut meta), Some(plan)) = (helper_metas[idx].take(), helper_plans[idx].take())
        else {
            continue;
        };
        asm.align(16);
        asm.bind(vfn_labels[idx]);
        emit_simd_function(
            target,
            asm,
            module,
            &module.functions[idx],
            &safety.functions[idx],
            SimdFnKind::Helper(idx),
            &mut meta,
            &plan,
            None,
            any_trap,
            avx2,
            &vfn_labels,
            &mut rodata_tables,
        );
    }

    asm.align(16);
    let entry_off = asm.pos();
    emit_simd_function(
        target,
        asm,
        module,
        &module.entry,
        &safety.entry,
        SimdFnKind::Entry,
        &mut entry_meta,
        &entry_plan,
        Some(&entry_row_inv),
        any_trap,
        avx2,
        &vfn_labels,
        &mut rodata_tables,
    );

    for (lbl, words) in rodata_tables {
        asm.align_zero(8);
        asm.bind(lbl);
        for w in words {
            asm.emit_u32(w);
        }
    }

    (Some(entry_off), NativeSimdOutcome::accepted(avx2))
}

fn estimate_frame(
    target: X64Target,
    meta: &FnMeta,
    plan: &VRegPlan,
    kind: SimdFnKind,
    any_trap: bool,
    counts_work: bool,
    avx2: bool,
) -> u32 {
    let vb = if avx2 { 32u32 } else { 16u32 };
    let mut bytes = target.outgoing_arg_bytes() + ((plan.stack_bytes + 15) & !15);
    bytes += 19 * vb;
    bytes += (meta.max_cf_depth as u32) * (3 * vb);
    if meta.has_inline_linear_2d {
        bytes += 18 * vb;
    }
    if meta.max_fallback_linear_words > 0 {
        bytes += ((meta.max_fallback_linear_words as u32 * 4).max(16) + 15) & !15;
        bytes += 3 * vb;
    }
    bytes += (meta.max_call_arg_lanes as u32) * vb;
    bytes += (meta.max_call_ret_lanes as u32) * vb;
    bytes += (meta.max_loop_carried_lanes as u32) * vb;
    bytes += (meta.max_subscript_lanes as u32) * vb;
    bytes += (plan.max_ext_live as u32) * vb;
    bytes += (meta.loop_ids.len() as u32) * 48;
    bytes += (meta.read_inputs.len() as u32) * 48;
    if kind == SimdFnKind::Entry {
        bytes += 128;
    } else {
        bytes += 8 * vb;
    }
    if any_trap || counts_work {
        bytes += vb * 2;
    }
    bytes + 256
}

fn analyze_function(
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    pure_fns: &[bool],
    is_helper: bool,
) -> Result<FnMeta, (&'static str, String)> {
    let slots = func.slot_count();
    let mut types = vec![Type::Float; slots];
    collect_types(&func.body, &mut types);

    let mut uniform = vec![false; slots];
    collect_uniform_vals(&func.body, is_helper, pure_fns, &mut uniform);
    let mask_bools = collect_mask_bools(func, &types);

    let mut constants: HashMap<u32, Vec<u32>> = HashMap::new();
    collect_constants(module, &func.body, &types, &mut constants);
    let (global_safe_arith, global_safe_div) = collect_global_safe_ints(module, func, &types);
    let stencil_2d = if is_helper {
        HashMap::new()
    } else {
        collect_stencil_2d(&func.body)
    };

    let mut meta = FnMeta {
        types,
        uniform,
        mask_bools,
        global_safe_arith,
        global_safe_div,
        stencil_2d,
        read_inputs: HashSet::new(),
        const_tables: HashMap::new(),
        const_arrays: HashMap::new(),
        max_subscript_lanes: 0,
        loop_ids: Vec::new(),
        max_cf_depth: 0,
        has_inline_linear_2d: false,
        max_fallback_linear_words: 0,
        max_call_arg_lanes: 0,
        max_call_ret_lanes: 0,
        max_loop_carried_lanes: 0,
        has_trap: false,
    };

    check_eligible(
        module, safety, &func.body, &constants, is_helper, 0, &mut meta,
    )?;
    Ok(meta)
}

#[allow(clippy::too_many_arguments)]
fn check_eligible(
    module: &Module,
    safety: &entelechy_ir::proof::FunctionSafety,
    body: &[Instruction],
    constants: &HashMap<u32, Vec<u32>>,
    predicated: bool,
    cf_depth: usize,
    meta: &mut FnMeta,
) -> Result<(), (&'static str, String)> {
    for inst in body {
        if holds_wide(module, inst.ty) {
            return Err((
                "simd_wide_scalar",
                "64-bit scalar requires scalar path".into(),
            ));
        }
        match &inst.op {
            Op::Const(_)
            | Op::Param(_)
            | Op::Arg(_)
            | Op::Coord
            | Op::Domain
            | Op::Element
            | Op::Time
            | Op::Rate
            | Op::Queued
            | Op::Pointer
            | Op::PointerDown
            | Op::Key(_)
            | Op::Button(_)
            | Op::Typed(_)
            | Op::Stick(_)
            | Op::Wheel
            | Op::Pads
            | Op::Window
            | Op::Scale
            | Op::Construct(_)
            | Op::Extract(..)
            | Op::Carried
            | Op::Index
            | Op::Spend(_)
            | Op::Look => {}
            Op::Subscript(arr, _) => {
                let arr_ty = meta.types[arr.0 as usize];
                if let Some(words) = constants.get(&arr.0) {
                    if words.len() > 4096 {
                        return Err((
                            "simd_large_const_array",
                            "oversized constant array uses scalar path".into(),
                        ));
                    }
                    meta.const_arrays
                        .entry(arr.0)
                        .or_insert_with(|| words.clone());
                } else {
                    let total_lanes = layout::lanes(module, arr_ty).len();
                    if total_lanes > 64 {
                        return Err((
                            "simd_large_array",
                            "large dynamic array subscript uses scalar path".into(),
                        ));
                    }
                    meta.max_subscript_lanes = meta.max_subscript_lanes.max(total_lanes);
                }
            }
            Op::Count(i) | Op::Size(i) => {
                meta.read_inputs.insert(*i);
            }
            Op::Sample(i) | Op::At(i, _) => {
                if port_encoding(module, *i) == Encoding::F16 {
                    return Err(("simd_f16_port", "F16 input uses scalar path".into()));
                }
                meta.read_inputs.insert(*i);
            }
            Op::Part { input, path, .. } => {
                if port_encoding(module, *input) == Encoding::F16 {
                    return Err(("simd_f16_port", "F16 input uses scalar path".into()));
                }
                let elem_ty = module.manifest.inputs[*input as usize].element();
                let part = entelechy_ir::part_layout(&module.structs, elem_ty, path).ok_or((
                    "simd_part_layout",
                    "dynamic part path uses scalar path".into(),
                ))?;
                if !part.steps.is_empty() {
                    return Err((
                        "simd_dynamic_part",
                        "dynamic indexed part path uses scalar path".into(),
                    ));
                }
                meta.read_inputs.insert(*input);
            }
            Op::AtLinear(input, pos) => {
                let enc = port_encoding(module, *input);
                let w = module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .value_words();
                let pos_ty = meta.types[pos.0 as usize];
                if can_inline_linear(enc, pos_ty, inst.ty, w) {
                    meta.has_inline_linear_2d = true;
                    meta.read_inputs.insert(*input);
                } else {
                    meta.max_fallback_linear_words = meta.max_fallback_linear_words.max(w);
                }
            }
            Op::Call(callee, _) => {
                let f = &module.functions[*callee as usize];
                let arg_lanes: usize = f.args.iter().map(|&t| layout::lanes(module, t).len()).sum();
                let ret_lanes = layout::lanes(module, f.result_type()).len();
                meta.max_call_arg_lanes = meta.max_call_arg_lanes.max(arg_lanes);
                meta.max_call_ret_lanes = meta.max_call_ret_lanes.max(ret_lanes);
            }
            Op::Unary(UnaryOp::Neg, a) => {
                if meta.types[a.0 as usize].is_int_kind()
                    && !meta.global_safe_arith.contains(&inst.id.0)
                    && (predicated || !safety.no_overflow_int.contains(&inst.id))
                {
                    meta.has_trap = true;
                }
            }
            Op::Unary(UnaryOp::Not, _) => {}
            Op::Binary(op, a, b) => {
                let ta = meta.types[a.0 as usize];
                let tb = meta.types[b.0 as usize];
                let int_like = ta.is_int_kind() || tb.is_int_kind();
                match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul if int_like => {
                        if !meta.global_safe_arith.contains(&inst.id.0)
                            && (predicated || !safety.no_overflow_int.contains(&inst.id))
                        {
                            meta.has_trap = true;
                        }
                    }
                    BinaryOp::Div | BinaryOp::Rem if int_like => {
                        if !meta.global_safe_div.contains(&inst.id.0)
                            && (predicated || !safety.safe_div_rem.contains(&inst.id))
                        {
                            meta.has_trap = true;
                        }
                    }
                    BinaryOp::Equal | BinaryOp::NotEqual => {
                        if !ta.is_float_kind() && !ta.is_int_kind() && ta != Type::Bool {
                            return Err((
                                "simd_struct_eq",
                                "mixed-type equality uses scalar path".into(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            Op::Intrinsic(intrinsic, _) => match intrinsic {
                Intrinsic::Floor
                | Intrinsic::Ceil
                | Intrinsic::Round
                | Intrinsic::Trunc
                | Intrinsic::Sqrt
                | Intrinsic::Fract
                | Intrinsic::Abs
                | Intrinsic::Sign
                | Intrinsic::Fma
                | Intrinsic::AddWrap
                | Intrinsic::SubWrap
                | Intrinsic::MulWrap
                | Intrinsic::Mulhi
                | Intrinsic::Umulhi
                | Intrinsic::Popcount
                | Intrinsic::Clz
                | Intrinsic::Ctz
                | Intrinsic::Rotl
                | Intrinsic::Rotr
                | Intrinsic::Ult
                | Intrinsic::Min
                | Intrinsic::Max
                | Intrinsic::Clamp
                | Intrinsic::Mix
                | Intrinsic::Step
                | Intrinsic::Smoothstep
                | Intrinsic::ToFloat
                | Intrinsic::ToInt
                | Intrinsic::Bits
                | Intrinsic::FromBits
                | Intrinsic::StopGrad
                | Intrinsic::Sin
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
                | Intrinsic::Tanh
                | Intrinsic::Pow
                | Intrinsic::Atan2 => {}
                Intrinsic::Udiv | Intrinsic::Urem => {
                    if !meta.global_safe_div.contains(&inst.id.0)
                        && (predicated || !safety.safe_div_rem.contains(&inst.id))
                    {
                        meta.has_trap = true;
                    }
                }
                _ => {
                    return Err((
                        "simd_unsupported_intrinsic",
                        format!("intrinsic {intrinsic:?} uses scalar path"),
                    ));
                }
            },
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let uniform_cond = meta.uniform[condition.0 as usize]
                    && (!then.body.is_empty() || !otherwise.body.is_empty());
                let child_pred = if uniform_cond { predicated } else { true };
                let child_depth = if uniform_cond { cf_depth } else { cf_depth + 1 };
                meta.max_cf_depth = meta.max_cf_depth.max(child_depth);
                check_eligible(
                    module,
                    safety,
                    &then.body,
                    constants,
                    child_pred,
                    child_depth,
                    meta,
                )?;
                check_eligible(
                    module,
                    safety,
                    &otherwise.body,
                    constants,
                    child_pred,
                    child_depth,
                    meta,
                )?;
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                if let Some(tbl) =
                    const_match_table(module, inst.ty, arms, otherwise, constants, &meta.types)
                {
                    meta.const_tables.insert(inst.id.0, tbl);
                } else {
                    let uniform_scr = meta.uniform[scrutinee.0 as usize];
                    let child_pred = if uniform_scr { predicated } else { true };
                    let child_depth = if uniform_scr { cf_depth } else { cf_depth + 1 };
                    meta.max_cf_depth = meta.max_cf_depth.max(child_depth);
                    for (_, arm) in arms {
                        check_eligible(
                            module,
                            safety,
                            &arm.body,
                            constants,
                            child_pred,
                            child_depth,
                            meta,
                        )?;
                    }
                    check_eligible(
                        module,
                        safety,
                        &otherwise.body,
                        constants,
                        child_pred,
                        child_depth,
                        meta,
                    )?;
                }
            }
            Op::Loop {
                bound, until, body, ..
            } => {
                meta.loop_ids.push(inst.id.0);
                let carried_lanes = layout::lanes(module, inst.ty).len();
                meta.max_loop_carried_lanes = meta.max_loop_carried_lanes.max(carried_lanes);
                let uniform_bound = bound.is_none_or(|b| meta.uniform[b.0 as usize]);
                let loop_pred = predicated || until.is_some() || !uniform_bound;
                if let Some(u) = until {
                    check_eligible(
                        module, safety, &u.body, constants, loop_pred, cf_depth, meta,
                    )?;
                }
                check_eligible(
                    module, safety, &body.body, constants, loop_pred, cf_depth, meta,
                )?;
            }
            _ => {
                return Err((
                    "simd_unsupported_op",
                    "control flow or host call uses scalar path".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Returns whether `body` is a tiny, pure, fault-free expression tree (allowing
/// nested pure `Op::If` such as Perlin `slope3`) safe to execute speculatively
/// without any mask-stack spills or `PTEST` branches.
fn is_pure_branchless_safe(
    body: &[Instruction],
    types: &[Type],
    global_safe_arith: &HashSet<u32>,
    has_fma: bool,
) -> bool {
    fn walk(
        body: &[Instruction],
        types: &[Type],
        global_safe_arith: &HashSet<u32>,
        has_fma: bool,
        budget: &mut usize,
    ) -> bool {
        for inst in body {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let ok = match &inst.op {
                Op::Const(_)
                | Op::Param(_)
                | Op::Arg(_)
                | Op::Coord
                | Op::Domain
                | Op::Element
                | Op::Time
                | Op::Rate
                | Op::Queued
                | Op::Pointer
                | Op::Wheel
                | Op::Pads
                | Op::Window
                | Op::Scale
                | Op::Count(_)
                | Op::Size(_)
                | Op::Construct(_)
                | Op::Extract(..)
                | Op::Carried
                | Op::Index
                | Op::Unary(UnaryOp::Not, _) => true,
                Op::Unary(UnaryOp::Neg, a) => {
                    !types[a.0 as usize].is_int_kind() || global_safe_arith.contains(&inst.id.0)
                }
                Op::Binary(op, a, b) => {
                    let int_like =
                        types[a.0 as usize].is_int_kind() || types[b.0 as usize].is_int_kind();
                    match op {
                        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                            !int_like || global_safe_arith.contains(&inst.id.0)
                        }
                        BinaryOp::Div | BinaryOp::Rem => false,
                        _ => true,
                    }
                }
                Op::Intrinsic(intrinsic, _) => {
                    if matches!(intrinsic, Intrinsic::Fma) {
                        has_fma
                    } else {
                        matches!(
                            intrinsic,
                            Intrinsic::Floor
                                | Intrinsic::Ceil
                                | Intrinsic::Round
                                | Intrinsic::Trunc
                                | Intrinsic::Sqrt
                                | Intrinsic::Fract
                                | Intrinsic::Abs
                                | Intrinsic::Sign
                                | Intrinsic::AddWrap
                                | Intrinsic::SubWrap
                                | Intrinsic::MulWrap
                                | Intrinsic::Popcount
                                | Intrinsic::Clz
                                | Intrinsic::Ctz
                                | Intrinsic::Rotl
                                | Intrinsic::Rotr
                                | Intrinsic::Mulhi
                                | Intrinsic::Umulhi
                                | Intrinsic::Ult
                                | Intrinsic::Min
                                | Intrinsic::Max
                                | Intrinsic::Clamp
                                | Intrinsic::Mix
                                | Intrinsic::Step
                                | Intrinsic::Smoothstep
                                | Intrinsic::ToFloat
                                | Intrinsic::ToInt
                                | Intrinsic::Bits
                                | Intrinsic::FromBits
                                | Intrinsic::StopGrad
                        )
                    }
                }
                Op::If {
                    then, otherwise, ..
                } => {
                    walk(&then.body, types, global_safe_arith, has_fma, budget)
                        && walk(&otherwise.body, types, global_safe_arith, has_fma, budget)
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }
    let mut budget = 8usize;
    walk(body, types, global_safe_arith, has_fma, &mut budget)
}

fn is_branchless_safe(body: &[Instruction]) -> bool {
    if body.len() > 4 {
        return false;
    }
    body.iter().all(|inst| {
        matches!(
            &inst.op,
            Op::Const(_)
                | Op::Param(_)
                | Op::Arg(_)
                | Op::Coord
                | Op::Domain
                | Op::Element
                | Op::Time
                | Op::Rate
                | Op::Queued
                | Op::Pointer
                | Op::Wheel
                | Op::Pads
                | Op::Window
                | Op::Scale
                | Op::Count(_)
                | Op::Size(_)
                | Op::Construct(_)
                | Op::Extract(..)
                | Op::Carried
                | Op::Index
                | Op::Unary(..)
                | Op::Binary(
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Less
                        | BinaryOp::LessEqual
                        | BinaryOp::Greater
                        | BinaryOp::GreaterEqual
                        | BinaryOp::Equal
                        | BinaryOp::NotEqual
                        | BinaryOp::And
                        | BinaryOp::Or
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr
                        | BinaryOp::Ushr,
                    ..
                )
        ) || matches!(
            &inst.op,
            Op::Intrinsic(
                Intrinsic::Floor
                    | Intrinsic::Ceil
                    | Intrinsic::Round
                    | Intrinsic::Trunc
                    | Intrinsic::Sqrt
                    | Intrinsic::Fract
                    | Intrinsic::Abs
                    | Intrinsic::Sign
                    | Intrinsic::AddWrap
                    | Intrinsic::SubWrap
                    | Intrinsic::MulWrap
                    | Intrinsic::Ult
                    | Intrinsic::Min
                    | Intrinsic::Max
                    | Intrinsic::Clamp
                    | Intrinsic::Mix
                    | Intrinsic::Step
                    | Intrinsic::Smoothstep
                    | Intrinsic::ToFloat
                    | Intrinsic::ToInt
                    | Intrinsic::Bits
                    | Intrinsic::FromBits
                    | Intrinsic::StopGrad,
                _
            )
        )
    })
}

struct VRegPlan {
    vlocs: Vec<Vec<VLoc>>,
    aliased: Vec<bool>,
    stack_bytes: u32,
    used_callee_xmms: Vec<Xmm>,
    has_ext_calls: bool,
    /// Live allocated `Xmm`s to save/restore around each `ext_call` instruction id.
    ext_live_xmms: HashMap<u32, Vec<Xmm>>,
    /// Maximum number of live `Xmm`s saved at any single `ext_call` site.
    max_ext_live: usize,
    loop_active: HashMap<u32, VLoc>,
    loop_idx_vec: HashMap<u32, VLoc>,
    loop_limit: HashMap<u32, VLoc>,
    loop_ran: HashMap<u32, VLoc>,
    if_coalesce: HashMap<u32, CoalesceKind>,
}

const CALLER_XMMS_5: [Xmm; 5] = [Xmm::XMM1, Xmm::XMM2, Xmm::XMM3, Xmm::XMM4, Xmm::XMM5];
const CALLEE_XMMS_8: [Xmm; 8] = [
    Xmm::XMM6,
    Xmm::XMM7,
    Xmm::XMM8,
    Xmm::XMM9,
    Xmm::XMM10,
    Xmm::XMM11,
    Xmm::XMM12,
    Xmm::XMM13,
];
const TRAP_XMM: Xmm = Xmm::XMM13;

/// Returns whether `body` reads `Op::Index` belonging to its immediately
/// enclosing `Op::Loop` (recursing into `If`/`Match`, stopping at nested `Loop`).
fn block_uses_own_index(body: &[Instruction]) -> bool {
    for inst in body {
        match &inst.op {
            Op::Index => return true,
            Op::If {
                then, otherwise, ..
            } => {
                if block_uses_own_index(&then.body) || block_uses_own_index(&otherwise.body) {
                    return true;
                }
            }
            Op::Match {
                arms, otherwise, ..
            } => {
                if arms.iter().any(|(_, arm)| block_uses_own_index(&arm.body))
                    || block_uses_own_index(&otherwise.body)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn until_zero_lane(until: &entelechy_ir::Block, module: &Module, types: &[Type]) -> Option<usize> {
    let mut base_lane: HashMap<u32, (usize, usize)> = HashMap::new();
    for inst in &until.body {
        let nlanes = layout::lanes(module, inst.ty).len();
        match &inst.op {
            Op::Carried => {
                base_lane.insert(inst.id.0, (0, nlanes));
            }
            Op::Extract(src, comp) => {
                if let Some(&(parent_start, _)) = base_lane.get(&src.0) {
                    let delta = match types[src.0 as usize] {
                        Type::Struct(si) => field_offset(module, si, *comp as usize),
                        other if other.order().is_some() => {
                            *comp as usize * usize::from(other.order().unwrap_or(1))
                        }
                        _ => *comp as usize,
                    };
                    base_lane.insert(inst.id.0, (parent_start + delta, nlanes));
                }
            }
            _ => {}
        }
    }
    base_lane
        .get(&until.result.0)
        .and_then(|&(start, len)| (len == 1).then_some(start))
}

#[allow(clippy::too_many_arguments)]
fn allocate_vregs(
    target: X64Target,
    module: &Module,
    func: &Function,
    types: &[Type],
    uniform: &[bool],
    global_safe_arith: &HashSet<u32>,
    const_fn_words: &[Option<Vec<u32>>],
    const_tables: &HashMap<u32, ConstMatchTable>,
    row_inv: Option<&RowInvariantPlan>,
    reserve_trap_reg: bool,
    avx2: bool,
) -> VRegPlan {
    let vec_bytes: u32 = if avx2 { 32 } else { 16 };
    // Under AVX2, C-ABI calls clobber upper 128 bits of ALL YMM0..YMM15 even on Win64!
    let ext_call_clobbers_all = avx2 || !target.win64;
    let slots = func.slot_count();
    let mut nlanes_of = vec![0usize; slots];
    let mut def_pos = vec![u32::MAX; slots];
    let mut last_use: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut lane_weight: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut alias_of: Vec<Option<Vec<(u32, usize)>>> = vec![None; slots];
    let mut zero_copy_alias = vec![false; slots];
    let mut const32_vals: Vec<Option<Vec<u32>>> = vec![None; slots];
    let mut ext_calls: Vec<u32> = Vec::new();
    let mut ext_call_sites: Vec<(u32, u32, u32)> = Vec::new();
    let mut vfn_calls: Vec<u32> = Vec::new();
    let mut vfn_call_sites: Vec<(u32, u32)> = Vec::new();
    let mut if_coalesce: HashMap<u32, CoalesceKind> = HashMap::new();
    let mut spend_end: HashMap<u32, u32> = HashMap::new();

    #[derive(Clone, Copy)]
    struct LoopAllocMeta {
        id: u32,
        start: u32,
        end: u32,
        weight: u32,
        need_active: bool,
        need_idx_vec: bool,
        need_limit: bool,
    }
    let mut loop_metas: Vec<LoopAllocMeta> = Vec::new();

    #[inline]
    fn weight_for(depth: u32, cond_depth: u32) -> u32 {
        let base = 1u32.checked_shl(depth.min(5) * 2).unwrap_or(1024);
        (base >> cond_depth.min(4)).max(1)
    }

    struct Walk<'a> {
        target: X64Target,
        module: &'a Module,
        types: &'a [Type],
        uniform: &'a [bool],
        global_safe_arith: &'a HashSet<u32>,
        const_fn_words: &'a [Option<Vec<u32>>],
        const_tables: &'a HashMap<u32, ConstMatchTable>,
        pos: u32,
        nlanes_of: &'a mut [usize],
        def_pos: &'a mut [u32],
        last_use: &'a mut [Vec<u32>],
        lane_weight: &'a mut [Vec<u32>],
        alias_of: &'a mut [Option<Vec<(u32, usize)>>],
        zero_copy_alias: &'a mut [bool],
        const32_vals: &'a mut [Option<Vec<u32>>],
        ext_calls: &'a mut Vec<u32>,
        ext_call_sites: &'a mut Vec<(u32, u32, u32)>,
        vfn_calls: &'a mut Vec<u32>,
        vfn_call_sites: &'a mut Vec<(u32, u32)>,
        if_coalesce: &'a mut HashMap<u32, CoalesceKind>,
        loop_metas: &'a mut Vec<LoopAllocMeta>,
        spend_end: &'a mut HashMap<u32, u32>,
        loop_stack: Vec<u32>,
    }

    impl Walk<'_> {
        #[inline]
        fn resolve(&self, id: u32, lane: usize) -> (u32, usize) {
            if let Some(roots) = &self.alias_of[id as usize] {
                roots[lane]
            } else {
                (id, lane)
            }
        }

        #[inline]
        fn const32_lane(&self, id: u32, lane: usize) -> Option<u32> {
            let (rid, rlane) = self.resolve(id, lane);
            self.const32_vals[rid as usize]
                .as_ref()
                .and_then(|w| w.get(rlane).copied())
        }

        #[inline]
        fn matches_target(
            &self,
            val: ValueId,
            target_root: u32,
            nlanes: usize,
            zero_lane: Option<usize>,
        ) -> bool {
            nlanes > 0
                && self.nlanes_of[val.0 as usize] == nlanes
                && (0..nlanes).all(|k| {
                    self.resolve(val.0, k) == self.resolve(target_root, k)
                        || (zero_lane == Some(k) && self.const32_lane(val.0, k) == Some(0))
                })
        }

        fn mark_use(&mut self, id: ValueId, p: u32, depth: u32, cond_depth: u32) {
            let idx = id.0 as usize;
            if idx >= self.last_use.len() {
                return;
            }
            let boost = weight_for(depth, cond_depth);
            if let Some(roots) = &self.alias_of[idx] {
                for &(rid, rlane) in roots {
                    let r = rid as usize;
                    if let Some(lu) = self.last_use[r].get_mut(rlane) {
                        *lu = (*lu).max(p);
                    }
                    if let Some(w) = self.lane_weight[r].get_mut(rlane) {
                        *w = w.saturating_add(boost);
                    }
                }
            } else {
                for lu in &mut self.last_use[idx] {
                    *lu = (*lu).max(p);
                }
                for w in &mut self.lane_weight[idx] {
                    *w = w.saturating_add(boost);
                }
            }
        }

        fn init_lanes(&mut self, id: usize, n: usize, p: u32, weight: u32) {
            self.def_pos[id] = p;
            self.last_use[id].resize(n, p);
            for lu in &mut self.last_use[id] {
                *lu = (*lu).max(p);
            }
            self.lane_weight[id].resize(n, weight);
            for w in &mut self.lane_weight[id] {
                *w = (*w).max(weight);
            }
        }

        fn walk_block_into(
            &mut self,
            block: &entelechy_ir::Block,
            depth: u32,
            cond_depth: u32,
            coalesce_dst: Option<(u32, bool, Option<usize>)>,
        ) {
            let last_idx = block.body.len().checked_sub(1);
            for (i, inst) in block.body.iter().enumerate() {
                let target = if last_idx == Some(i) && inst.id == block.result {
                    coalesce_dst
                } else {
                    None
                };
                self.walk_inst(inst, None, depth, cond_depth, target);
            }
        }

        fn walk_slice(&mut self, body: &[Instruction], depth: u32, cond_depth: u32) {
            for inst in body {
                self.walk_inst(inst, None, depth, cond_depth, None);
            }
        }

        fn walk_inst(
            &mut self,
            inst: &Instruction,
            coord_yz: Option<&HashMap<u32, (u32, bool)>>,
            depth: u32,
            cond_depth: u32,
            coalesce_dst: Option<(u32, bool, Option<usize>)>,
        ) {
            let base_w = weight_for(depth, cond_depth);
            let id = inst.id.0 as usize;
            let nlanes = layout::lanes(self.module, inst.ty).len();
            self.nlanes_of[id] = nlanes;

            if coord_yz.is_some_and(|m| m.contains_key(&inst.id.0)) {
                self.pos += 1;
                self.init_lanes(id, nlanes, self.pos, base_w);
                return;
            }

            if nlanes > 0 {
                match &inst.op {
                    Op::Carried => {
                        if let Some(&lid) = self.loop_stack.last() {
                            let roots: Vec<(u32, usize)> =
                                (0..nlanes).map(|k| self.resolve(lid, k)).collect();
                            self.alias_of[id] = Some(roots);
                            self.zero_copy_alias[id] = true;
                            return;
                        }
                    }
                    Op::Extract(source, component) => {
                        let (start, n) = match self.types[source.0 as usize] {
                            Type::Struct(si) => {
                                (field_offset(self.module, si, *component as usize), nlanes)
                            }
                            other if other.order().is_some() => {
                                let n = usize::from(other.order().unwrap_or(1));
                                (*component as usize * n, n)
                            }
                            _ => (*component as usize, 1),
                        };
                        let roots: Vec<(u32, usize)> = (start..start + n)
                            .map(|k| self.resolve(source.0, k))
                            .collect();
                        self.alias_of[id] = Some(roots);
                        self.zero_copy_alias[id] = true;
                        return;
                    }
                    Op::Construct(parts) => {
                        let needs_cvt = inst.ty.components().is_some()
                            && parts.iter().any(|p| {
                                matches!(self.types[p.0 as usize], Type::Int | Type::Bool)
                            });
                        if !needs_cvt {
                            let mut roots = Vec::with_capacity(nlanes);
                            for p in parts {
                                let pn = self.nlanes_of[p.0 as usize];
                                for k in 0..pn {
                                    roots.push(self.resolve(p.0, k));
                                }
                            }
                            if roots.len() == nlanes {
                                self.alias_of[id] = Some(roots);
                                self.zero_copy_alias[id] = true;
                                return;
                            }
                        }
                    }
                    _ => {}
                }
            }

            self.pos += 1;
            match &inst.op {
                Op::Const(v) if nlanes > 0 => {
                    self.const32_vals[id] = Some(v.words());
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    return;
                }
                Op::Call(callee, args)
                    if args.is_empty()
                        && nlanes > 0
                        && self.const_fn_words[*callee as usize].is_some() =>
                {
                    self.const32_vals[id] = self.const_fn_words[*callee as usize].clone();
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    return;
                }
                Op::Spend(lid) => {
                    self.spend_end
                        .entry(lid.0)
                        .and_modify(|e| *e = (*e).max(self.pos))
                        .or_insert(self.pos);
                }
                Op::Unary(_, a)
                | Op::Extract(a, _)
                | Op::At(_, a)
                | Op::AtLinear(_, a)
                | Op::Key(a)
                | Op::Button(a)
                | Op::Typed(a)
                | Op::Stick(a) => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                }
                Op::Part { at: Some(a), .. } => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                }
                Op::Binary(_, a, b) | Op::Subscript(a, b) => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                    self.mark_use(*b, self.pos, depth, cond_depth);
                }
                Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
                    for p in parts {
                        self.mark_use(*p, self.pos, depth, cond_depth);
                    }
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    self.mark_use(*condition, self.pos, depth, cond_depth);
                    let pure_branchless = is_pure_branchless_safe(
                        &then.body,
                        self.types,
                        self.global_safe_arith,
                        self.target.features.fma,
                    ) && is_pure_branchless_safe(
                        &otherwise.body,
                        self.types,
                        self.global_safe_arith,
                        self.target.features.fma,
                    );
                    let uniform_cond = self.uniform[condition.0 as usize];
                    let mut pure_then_heavy_else = false;
                    let (coalesced, child_then_target, child_else_target) =
                        if let Some((target_root, masked, zero_lane)) = coalesce_dst {
                            let keep_else = otherwise.body.is_empty()
                                && self.matches_target(
                                    otherwise.result,
                                    target_root,
                                    nlanes,
                                    zero_lane,
                                );
                            let keep_then = then.body.is_empty()
                                && self.matches_target(then.result, target_root, nlanes, zero_lane);
                            if keep_else || keep_then {
                                let roots: Vec<(u32, usize)> =
                                    (0..nlanes).map(|k| self.resolve(target_root, k)).collect();
                                self.alias_of[id] = Some(roots);
                                self.if_coalesce.insert(
                                    inst.id.0,
                                    if keep_else {
                                        CoalesceKind::KeepElse
                                    } else {
                                        CoalesceKind::KeepThen
                                    },
                                );
                                let next_target = (!pure_branchless).then_some((
                                    target_root,
                                    masked || !uniform_cond,
                                    zero_lane,
                                ));
                                (
                                    true,
                                    if keep_else { next_target } else { None },
                                    if keep_then { next_target } else { None },
                                )
                            } else if !pure_branchless
                                && !uniform_cond
                                && is_pure_branchless_safe(
                                    &then.body,
                                    self.types,
                                    self.global_safe_arith,
                                    self.target.features.fma,
                                )
                                && !otherwise.body.is_empty()
                                && !is_branchless_safe(&otherwise.body)
                            {
                                let roots: Vec<(u32, usize)> =
                                    (0..nlanes).map(|k| self.resolve(target_root, k)).collect();
                                self.alias_of[id] = Some(roots);
                                self.if_coalesce
                                    .insert(inst.id.0, CoalesceKind::PureThenHeavyElse);
                                pure_then_heavy_else = true;
                                (true, None, Some((target_root, true, zero_lane)))
                            } else {
                                (false, None, None)
                            }
                        } else {
                            (false, None, None)
                        };
                    if !coalesced {
                        self.pos += 1;
                        self.init_lanes(id, nlanes, self.pos, base_w);
                    }
                    self.pos += 1;
                    let branch_cd = cond_depth.saturating_add(1);
                    if pure_then_heavy_else {
                        self.walk_block_into(otherwise, depth, branch_cd, child_else_target);
                        self.mark_use(otherwise.result, self.pos, depth, branch_cd);
                        self.pos += 1;
                        self.walk_block_into(then, depth, branch_cd, None);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.mark_use(*condition, self.pos, depth, cond_depth);
                    } else {
                        self.walk_block_into(then, depth, branch_cd, child_then_target);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.pos += 1;
                        self.walk_block_into(otherwise, depth, branch_cd, child_else_target);
                        self.mark_use(otherwise.result, self.pos, depth, branch_cd);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.mark_use(*condition, self.pos, depth, cond_depth);
                    }
                    self.pos += 1;
                    if !coalesced {
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(self.pos);
                        }
                    }
                    return;
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    self.mark_use(*scrutinee, self.pos, depth, cond_depth);
                    if !self.const_tables.contains_key(&inst.id.0) {
                        self.pos += 1;
                        self.init_lanes(id, nlanes, self.pos, base_w);
                        self.pos += 1;
                        let arm_cd = cond_depth.saturating_add(1);
                        for (_, arm) in arms {
                            self.mark_use(*scrutinee, self.pos, depth, cond_depth);
                            self.walk_slice(&arm.body, depth, arm_cd);
                            self.mark_use(arm.result, self.pos, depth, arm_cd);
                            self.pos += 1;
                        }
                        self.walk_slice(&otherwise.body, depth, arm_cd);
                        self.mark_use(otherwise.result, self.pos, depth, arm_cd);
                        self.pos += 1;
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(self.pos);
                        }
                        return;
                    }
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    let loop_start = self.pos;
                    if let Some(b) = bound {
                        self.mark_use(*b, loop_start, depth, cond_depth);
                    }
                    self.mark_use(*init, loop_start, depth, cond_depth);
                    let carry_w = base_w.saturating_add(16u32 << (depth.min(4) * 2));
                    self.init_lanes(id, nlanes, loop_start, carry_w);
                    self.loop_stack.push(inst.id.0);
                    self.pos += 1;
                    if let Some(u) = until {
                        self.walk_slice(&u.body, depth + 1, cond_depth);
                        self.mark_use(u.result, self.pos, depth + 1, cond_depth);
                        self.pos += 1;
                    }
                    let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
                    let loop_is_masked = until.is_some() || !uniform_bound;
                    let zero_lane = until
                        .as_ref()
                        .and_then(|u| until_zero_lane(u, self.module, self.types));
                    let loop_target =
                        (nlanes > 0).then_some((inst.id.0, loop_is_masked, zero_lane));
                    self.walk_block_into(body, depth + 1, cond_depth, loop_target);
                    self.mark_use(body.result, self.pos, depth + 1, cond_depth);
                    self.pos += 1;
                    let loop_end = self.pos;
                    self.loop_stack.pop();
                    for slot in 0..self.def_pos.len() {
                        if self.def_pos[slot] < loop_start {
                            for lu in &mut self.last_use[slot] {
                                if *lu >= loop_start {
                                    *lu = (*lu).max(loop_end);
                                }
                            }
                        }
                    }
                    for lu in &mut self.last_use[id] {
                        *lu = (*lu).max(loop_end);
                    }
                    let uses_index = block_uses_own_index(&body.body)
                        || until
                            .as_ref()
                            .is_some_and(|u| block_uses_own_index(&u.body));
                    self.loop_metas.push(LoopAllocMeta {
                        id: inst.id.0,
                        start: loop_start,
                        end: loop_end,
                        weight: carry_w,
                        need_active: loop_is_masked,
                        need_idx_vec: uses_index || (loop_is_masked && bound.is_some()),
                        need_limit: loop_is_masked && bound.is_some(),
                    });
                    return;
                }
                _ => {}
            }

            let is_fallback_linear = matches!(
                &inst.op,
                Op::AtLinear(input, pos_id)
                    if !can_inline_linear(
                        port_encoding(self.module, *input),
                        self.types[pos_id.0 as usize],
                        inst.ty,
                        self.module.manifest.inputs[*input as usize].ty.schema.value_words(),
                    )
            );
            let is_vfn_call = matches!(inst.op, Op::Call(..));
            let is_fma_call =
                matches!(&inst.op, Op::Intrinsic(Intrinsic::Fma, _)) && !self.target.features.fma;
            let is_ext_call = is_fallback_linear
                || is_fma_call
                || matches!(
                    &inst.op,
                    Op::PointerDown | Op::Key(..) | Op::Button(..) | Op::Typed(..)
                )
                || matches!(
                    &inst.op,
                    Op::Intrinsic(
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
                            | Intrinsic::Tanh
                            | Intrinsic::Pow
                            | Intrinsic::Atan2,
                        _
                    )
                )
                || matches!(
                    &inst.op,
                    Op::Binary(BinaryOp::Rem, a, _) if !self.types[a.0 as usize].is_int_kind()
                );

            if is_vfn_call {
                self.pos += 1;
                self.vfn_calls.push(self.pos);
                self.vfn_call_sites.push((inst.id.0, self.pos));
                self.pos += 1;
            } else if is_ext_call {
                self.pos += 1;
                let c_lo = self.pos;
                self.ext_calls.push(c_lo);
                self.pos += 1;
                let multi_call = is_fallback_linear
                    || is_fma_call
                    || matches!(inst.op, Op::Key(..) | Op::Button(..) | Op::Typed(..))
                    || nlanes > 1;
                if multi_call {
                    match &inst.op {
                        Op::AtLinear(_, a) | Op::Key(a) | Op::Button(a) | Op::Typed(a) => {
                            self.mark_use(*a, self.pos, depth, cond_depth)
                        }
                        Op::Binary(_, a, b) => {
                            self.mark_use(*a, self.pos, depth, cond_depth);
                            self.mark_use(*b, self.pos, depth, cond_depth);
                        }
                        Op::Intrinsic(_, parts) => {
                            for p in parts {
                                self.mark_use(*p, self.pos, depth, cond_depth);
                            }
                        }
                        _ => {}
                    }
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    self.pos += 1;
                    let c_hi = self.pos;
                    self.ext_calls.push(c_hi);
                    self.pos += 1;
                    for lu in &mut self.last_use[id] {
                        *lu = (*lu).max(self.pos);
                    }
                    self.ext_call_sites.push((inst.id.0, c_lo, c_hi));
                    return;
                }
                self.ext_call_sites.push((inst.id.0, c_lo, c_lo));
            }
            self.init_lanes(id, nlanes, self.pos, base_w);
        }
    }

    let mut w = Walk {
        target,
        module,
        types,
        uniform,
        global_safe_arith,
        const_fn_words,
        const_tables,
        pos: 1,
        nlanes_of: &mut nlanes_of,
        def_pos: &mut def_pos,
        last_use: &mut last_use,
        lane_weight: &mut lane_weight,
        alias_of: &mut alias_of,
        zero_copy_alias: &mut zero_copy_alias,
        const32_vals: &mut const32_vals,
        ext_calls: &mut ext_calls,
        ext_call_sites: &mut ext_call_sites,
        vfn_calls: &mut vfn_calls,
        vfn_call_sites: &mut vfn_call_sites,
        if_coalesce: &mut if_coalesce,
        loop_metas: &mut loop_metas,
        spend_end: &mut spend_end,
        loop_stack: Vec::new(),
    };
    let row_loop_start = if let Some(ri) = row_inv
        && !ri.hoisted.is_empty()
    {
        for inst in &func.body {
            if ri.hoisted.contains(&inst.id.0) {
                w.walk_inst(inst, Some(&ri.coord_yz), 0, 0, None);
            }
        }
        w.pos += 1;
        let ls = w.pos;
        for inst in &func.body {
            if !ri.hoisted.contains(&inst.id.0) {
                w.walk_inst(inst, None, 1, 0, None);
            }
        }
        Some(ls)
    } else {
        w.walk_slice(&func.body, 0, 0);
        None
    };
    w.pos += 1;
    let final_pos = w.pos;
    for res in &func.results {
        w.mark_use(*res, final_pos, 1, 0);
    }
    if let Some(ls) = row_loop_start {
        for slot in 0..def_pos.len() {
            if def_pos[slot] < ls {
                for lu in &mut last_use[slot] {
                    if *lu >= ls {
                        *lu = (*lu).max(final_pos);
                    }
                }
            }
        }
    }

    let has_in = |list: &[u32], start: u32, end: u32| -> bool {
        if start >= end || list.is_empty() {
            return false;
        }
        let idx = list.partition_point(|&c| c <= start);
        list.get(idx).is_some_and(|&c| c < end)
    };

    #[derive(Clone, Copy)]
    enum VTarget {
        Value { id: u32, lane: usize },
        LoopActive(u32),
        LoopIdxVec(u32),
        LoopLimit(u32),
        LoopRan(u32),
    }

    #[derive(Clone, Copy)]
    struct VInterval {
        target: VTarget,
        start: u32,
        end: u32,
        crosses_ext: bool,
        crosses_vfn: bool,
        weight: u32,
    }

    let mut vlocs: Vec<Vec<VLoc>> = vec![Vec::new(); slots];
    let mut loop_active: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_idx_vec: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_limit: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_ran: HashMap<u32, VLoc> = HashMap::new();
    let mut intervals: Vec<VInterval> = Vec::new();
    for id in 0..slots {
        if alias_of[id].is_some() {
            continue;
        }
        if let Some(words) = &const32_vals[id] {
            vlocs[id] = words.iter().map(|&w| VLoc::Const32(w)).collect();
            continue;
        }
        let n = if def_pos[id] == u32::MAX {
            0
        } else {
            nlanes_of[id]
        };
        vlocs[id] = vec![VLoc::Stack(0); n];
        if n > 0 {
            let start = def_pos[id];
            for lane in 0..n {
                let end = last_use[id].get(lane).copied().unwrap_or(start).max(start);
                let weight = lane_weight[id].get(lane).copied().unwrap_or(1);
                intervals.push(VInterval {
                    target: VTarget::Value {
                        id: id as u32,
                        lane,
                    },
                    start,
                    end,
                    crosses_ext: has_in(&ext_calls, start, end),
                    crosses_vfn: has_in(&vfn_calls, start, end),
                    weight,
                });
            }
        }
    }

    let counts_work = module.counts_work();
    for lm in &loop_metas {
        if lm.need_active {
            intervals.push(VInterval {
                target: VTarget::LoopActive(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(128),
            });
        }
        if lm.need_idx_vec {
            intervals.push(VInterval {
                target: VTarget::LoopIdxVec(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(96),
            });
        }
        if lm.need_limit {
            intervals.push(VInterval {
                target: VTarget::LoopLimit(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(64),
            });
        }
        if counts_work {
            let ran_end = spend_end.get(&lm.id).copied().unwrap_or(lm.end).max(lm.end);
            intervals.push(VInterval {
                target: VTarget::LoopRan(lm.id),
                start: lm.start,
                end: ran_end,
                crosses_ext: has_in(&ext_calls, lm.start, ran_end),
                crosses_vfn: has_in(&vfn_calls, lm.start, ran_end),
                weight: lm.weight.saturating_add(80),
            });
        }
    }

    let set_loc = |target: VTarget,
                   loc: VLoc,
                   vlocs: &mut [Vec<VLoc>],
                   loop_active: &mut HashMap<u32, VLoc>,
                   loop_idx_vec: &mut HashMap<u32, VLoc>,
                   loop_limit: &mut HashMap<u32, VLoc>,
                   loop_ran: &mut HashMap<u32, VLoc>| {
        match target {
            VTarget::Value { id, lane } => vlocs[id as usize][lane] = loc,
            VTarget::LoopActive(id) => {
                loop_active.insert(id, loc);
            }
            VTarget::LoopIdxVec(id) => {
                loop_idx_vec.insert(id, loc);
            }
            VTarget::LoopLimit(id) => {
                loop_limit.insert(id, loc);
            }
            VTarget::LoopRan(id) => {
                loop_ran.insert(id, loc);
            }
        }
    };

    intervals.sort_by_key(|iv| (iv.start, std::cmp::Reverse(iv.weight)));
    let callee_slice = if reserve_trap_reg {
        &CALLEE_XMMS_8[..7] // XMM13 pinned as `trap_vec`!
    } else {
        &CALLEE_XMMS_8[..]
    };
    let mut free_caller: Vec<Xmm> = CALLER_XMMS_5.iter().rev().copied().collect();
    let mut free_callee: Vec<Xmm> = callee_slice.iter().rev().copied().collect();
    let mut active: Vec<(VInterval, Xmm, bool)> = Vec::new();
    let mut active_spills: Vec<(u32, i32)> = Vec::new();
    let mut free_spills: Vec<(u32, i32)> = Vec::new();
    let mut stack_cursor = (target.outgoing_arg_bytes() + 15) & !15;
    let mut used_callee_xmms: Vec<Xmm> = Vec::new();

    for &iv in &intervals {
        let mut i = 0;
        while i < active.len() {
            if active[i].0.end < iv.start {
                let (_, r, is_callee) = active.swap_remove(i);
                if is_callee {
                    free_callee.push(r);
                } else {
                    free_caller.push(r);
                }
            } else {
                i += 1;
            }
        }
        let mut si = 0;
        while si < active_spills.len() {
            if active_spills[si].0 < iv.start {
                let (end, off) = active_spills.swap_remove(si);
                free_spills.push((end, off));
            } else {
                si += 1;
            }
        }

        // Values spanning internal `vfn` or external C-ABI calls stay in vector registers!
        // Prefer callee-saved `XMM6..XMM12` for `crosses_vfn` (and Win64 SSE `crosses_ext`),
        // falling back to `XMM1..XMM5` (saved only at the rare call site!) before spilling.
        let prefer_callee = iv.crosses_vfn || (iv.crosses_ext && !ext_call_clobbers_all);
        let picked = if prefer_callee {
            free_callee
                .pop()
                .map(|r| (r, true))
                .or_else(|| free_caller.pop().map(|r| (r, false)))
        } else {
            free_caller
                .pop()
                .map(|r| (r, false))
                .or_else(|| free_callee.pop().map(|r| (r, true)))
        };

        if let Some((reg, is_callee)) = picked {
            if is_callee && !used_callee_xmms.contains(&reg) {
                used_callee_xmms.push(reg);
            }
            active.push((iv, reg, is_callee));
            set_loc(
                iv.target,
                VLoc::Reg(reg),
                &mut vlocs,
                &mut loop_active,
                &mut loop_idx_vec,
                &mut loop_limit,
                &mut loop_ran,
            );
        } else {
            let victim = active
                .iter()
                .enumerate()
                .filter(|(_, (act, _, _))| act.weight < iv.weight)
                .min_by_key(|(_, (act, _, _))| (act.weight, std::cmp::Reverse(act.end)))
                .map(|(idx, _)| idx);

            if let Some(vidx) = victim {
                let (v_iv, reg, is_callee) = active.swap_remove(vidx);
                let off = free_spills
                    .iter()
                    .position(|&(last_end, _)| last_end < v_iv.start)
                    .map(|idx| free_spills.swap_remove(idx).1)
                    .unwrap_or_else(|| {
                        let o = stack_cursor as i32;
                        stack_cursor += vec_bytes;
                        o
                    });
                active_spills.push((v_iv.end, off));
                set_loc(
                    v_iv.target,
                    VLoc::Stack(off),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
                active.push((iv, reg, is_callee));
                set_loc(
                    iv.target,
                    VLoc::Reg(reg),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
            } else {
                let off = free_spills
                    .iter()
                    .position(|&(last_end, _)| last_end < iv.start)
                    .map(|idx| free_spills.swap_remove(idx).1)
                    .unwrap_or_else(|| {
                        let o = stack_cursor as i32;
                        stack_cursor += vec_bytes;
                        o
                    });
                active_spills.push((iv.end, off));
                set_loc(
                    iv.target,
                    VLoc::Stack(off),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
            }
        }
    }

    // Compute exact live clobbered vector regs spanning each external C-ABI call site
    // (AVX2 or SysV: `1..13`; Win64 SSE: `1..5`) and each internal `vfn` call site (`1..5`).
    let mut ext_live_xmms: HashMap<u32, Vec<Xmm>> = HashMap::new();
    let mut max_ext_live: usize = 0;
    if !ext_call_sites.is_empty() || !vfn_call_sites.is_empty() {
        let mut reg_intervals: Vec<(u32, u32, Xmm)> = Vec::new();
        for iv in &intervals {
            let loc = match iv.target {
                VTarget::Value { id, lane } => vlocs[id as usize][lane],
                VTarget::LoopActive(id) => loop_active[&id],
                VTarget::LoopIdxVec(id) => loop_idx_vec[&id],
                VTarget::LoopLimit(id) => loop_limit[&id],
                VTarget::LoopRan(id) => loop_ran[&id],
            };
            if let VLoc::Reg(r) = loc {
                reg_intervals.push((iv.start, iv.end, r));
            }
        }
        for &(inst_id, c_lo, c_hi) in &ext_call_sites {
            let mut mask: u16 = 0;
            for &(s, e, r) in &reg_intervals {
                if (ext_call_clobbers_all || r.0 <= 5)
                    && ((s < c_lo && c_lo < e) || (s < c_hi && c_hi < e))
                {
                    mask |= 1u16 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 1..14u8 {
                    if (mask & (1u16 << bit)) != 0 {
                        regs.push(Xmm(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_xmms.insert(inst_id, regs);
            }
        }
        for &(inst_id, c_pos) in &vfn_call_sites {
            let mut mask: u16 = 0;
            for &(s, e, r) in &reg_intervals {
                if r.0 <= 5 && s < c_pos && c_pos < e {
                    mask |= 1u16 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 1..=5u8 {
                    if (mask & (1u16 << bit)) != 0 {
                        regs.push(Xmm(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_xmms.insert(inst_id, regs);
            }
        }
    }

    for (id, roots_opt) in alias_of.iter().enumerate() {
        if let Some(roots) = roots_opt {
            vlocs[id] = roots
                .iter()
                .map(|&(rid, rlane)| vlocs[rid as usize][rlane])
                .collect();
        }
    }
    let aliased = zero_copy_alias;

    used_callee_xmms.sort_by_key(|r| r.0);

    VRegPlan {
        vlocs,
        aliased,
        stack_bytes: stack_cursor,
        used_callee_xmms,
        has_ext_calls: !ext_calls.is_empty(),
        ext_live_xmms,
        max_ext_live,
        loop_active,
        loop_idx_vec,
        loop_limit,
        loop_ran,
        if_coalesce,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_function(
    target: X64Target,
    asm: &mut Asm,
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    kind: SimdFnKind,
    meta: &mut FnMeta,
    plan: &VRegPlan,
    row_inv: Option<&RowInvariantPlan>,
    any_trap: bool,
    avx2: bool,
    vfn_labels: &[Label],
    rodata_tables: &mut Vec<(Label, Vec<u32>)>,
) {
    let counts_work = module.counts_work();
    let budget = module.manifest.budget;
    let is_entry = kind == SimdFnKind::Entry;
    let lanes: usize = if avx2 { 8 } else { 4 };
    let vbytes: i32 = if avx2 { 32 } else { 16 };
    let vb = vbytes as u32;
    let vshift: u8 = if avx2 { 3 } else { 2 };

    let mut cursor = (plan.stack_bytes + 15) & !15;
    let mut alloc16 = |bytes: u32| -> i32 {
        cursor = (cursor + 15) & !15;
        let off = cursor as i32;
        cursor += (bytes + 15) & !15;
        off
    };

    let math_a_off = alloc16(vb);
    let math_b_off = alloc16(vb);
    let math_c_off = alloc16(vb);
    let ramp_vec_off = alloc16(vb);
    let all_ones_off = alloc16(vb);
    let trap_vec_off = alloc16(vb);
    let work_vec_off = alloc16(vb);
    let init_active_off = alloc16(vb);
    let scratch_vec_off = alloc16(vb);

    let mask_stack_base = if meta.max_cf_depth > 0 {
        alloc16((meta.max_cf_depth as u32) * (3 * vb))
    } else {
        all_ones_off
    };
    let linear_2d_off = if meta.has_inline_linear_2d {
        alloc16(17 * vb)
    } else {
        math_a_off
    };
    let linear_tmp_off = if meta.max_fallback_linear_words > 0 {
        alloc16((meta.max_fallback_linear_words as u32 * 4).max(16))
    } else {
        math_a_off
    };
    let linear_save_x_off = alloc16(vb);
    let linear_save_y_off = alloc16(vb);
    let linear_save_z_off = alloc16(vb);

    let call_arg_off = if meta.max_call_arg_lanes > 0 {
        alloc16((meta.max_call_arg_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let call_ret_off = if meta.max_call_ret_lanes > 0 {
        alloc16((meta.max_call_ret_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let loop_stage_off = if meta.max_loop_carried_lanes > 1 {
        alloc16((meta.max_loop_carried_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let subscript_slot_off = if meta.max_subscript_lanes > 0 {
        alloc16((meta.max_subscript_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let ext_save_off = if plan.max_ext_live > 0 {
        alloc16((plan.max_ext_live as u32) * vb)
    } else {
        math_a_off
    };

    let x_vec_off = alloc16(vb);
    let y_vec_off = alloc16(vb);
    let z_vec_off = alloc16(vb);
    let coord_x_off = alloc16(vb);
    let coord_y_off = alloc16(vb);
    let coord_z_off = alloc16(vb);

    // Control state slots (16-byte block: +0=vecs_rem / trap_ptr, +8=total_vecs / work_ptr).
    let ctrl_off = alloc16(16);
    let gather_ptrs_off = alloc16((lanes * 8) as u32); // `lanes` × u64 element base pointers

    let call_active_off = alloc16(vb);
    let mut loop_slots: HashMap<u32, SimdLoopSlots> = HashMap::new();
    for &lid in &meta.loop_ids {
        loop_slots.insert(
            lid,
            SimdLoopSlots {
                idx_scalar_off: alloc16(16),
                limit_scalar_off: alloc16(16),
            },
        );
    }

    let mut views: Vec<Option<SimdView>> = vec![None; module.manifest.inputs.len()];
    for (i, slot) in views.iter_mut().enumerate() {
        if meta.read_inputs.contains(&(i as u32)) {
            let base = alloc16(48);
            *slot = Some(SimdView {
                words_off: base,
                element_off: base + 8,
                width_off: base + 12,
                height_off: base + 16,
                last_x_off: base + 20,
                last_y_off: base + 24,
                last_z_off: base + 28,
                count_off: base + 32,
                row_off: base + 36,
                stencil_excl_off: base + 40,
            });
        }
    }

    // Callee-saved GPRs & vector registers.
    let saved_gprs: &[Reg] = if is_entry {
        &[Reg::RBX, Reg::R12, Reg::R13, Reg::R14, Reg::R15]
    } else {
        &[Reg::RBX, Reg::R15]
    };

    let saved_xmms: Vec<Xmm> = if is_entry {
        if target.win64 {
            let mut v = plan.used_callee_xmms.clone();
            if any_trap && !v.contains(&TRAP_XMM) {
                v.push(TRAP_XMM);
            }
            v.push(Xmm::XMM14);
            v.push(Xmm::XMM15);
            v
        } else {
            Vec::new()
        }
    } else if plan.has_ext_calls && (avx2 || !target.win64) {
        // C-ABI calls clobber upper YMM bits on ALL OSes (and full XMM6..XMM13 on SysV).
        let end = if any_trap { 7 } else { 8 };
        CALLEE_XMMS_8[..end].to_vec()
    } else {
        plan.used_callee_xmms.clone()
    };

    // Win64 entry only preserves low 128-bit XMM6..XMM15; internal helpers preserve full YMMs.
    let save_stride: i32 = if is_entry { 16 } else { vbytes };
    let xmm_save_off = if !saved_xmms.is_empty() {
        alloc16((saved_xmms.len() as u32) * (save_stride as u32))
    } else {
        0
    };

    let push_bytes = (saved_gprs.len() as u32) * 8;
    let mut sub_bytes = (cursor + 15) & !15;
    if !(push_bytes + sub_bytes).is_multiple_of(16) {
        sub_bytes += 8;
    }

    // Entry early check: if `count < lanes`, return 0 immediately before allocating frame!
    if is_entry {
        let do_run = asm.label();
        if target.win64 {
            // Before `push rbp`, arg 4 (`count`) is at `[RSP + 40]`.
            asm.mov_rm(false, Reg::RAX, Reg::RSP, 40);
            asm.cmp_ri(false, Reg::RAX, lanes as i32);
        } else {
            asm.cmp_ri(false, Reg::R8, lanes as i32);
        }
        asm.jcc(Cc::Ae, do_run);
        asm.xor_rr(false, Reg::RAX, Reg::RAX);
        asm.ret();
        asm.bind(do_run);
    }

    // Prologue with inline 4 KiB stack probing.
    asm.push(Reg::RBP);
    asm.mov_rr(true, Reg::RBP, Reg::RSP);
    for &r in saved_gprs {
        asm.push(r);
    }
    if sub_bytes <= 4096 {
        asm.sub_ri(true, Reg::RSP, sub_bytes as i32);
    } else {
        let pages = sub_bytes / 4096;
        let rem = sub_bytes % 4096;
        asm.mov_imm32(Reg::R10, pages);
        let probe = asm.label();
        asm.bind(probe);
        asm.sub_ri(true, Reg::RSP, 4096);
        asm.mov_mr(false, Reg::RSP, 0, Reg::RAX);
        asm.sub_ri(false, Reg::R10, 1);
        asm.jcc(Cc::Ne, probe);
        if rem > 0 {
            asm.sub_ri(true, Reg::RSP, rem as i32);
        }
    }
    for (i, &xr) in saved_xmms.iter().enumerate() {
        let off = xmm_save_off + (i as i32) * save_stride;
        if avx2 {
            if is_entry {
                asm.vmovdqu128_mr(Reg::RSP, off, xr);
            } else {
                asm.vmovdqu_mr(Reg::RSP, off, xr);
            }
        } else {
            asm.movdqu_mr(Reg::RSP, off, xr);
        }
    }

    // Initialize `[0..lanes]` ramp and `[0xFFFF_FFFF; lanes]` all-ones once per invocation.
    if avx2 {
        asm.vpxor(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
        asm.mov_imm32(Reg::R11, 1);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 2);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 3);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 3);
        asm.mov_imm32(Reg::R11, 4);
        asm.vmovd_xmm_r(Xmm::XMM15, Reg::R11);
        asm.mov_imm32(Reg::R11, 5);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 6);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 7);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 3);
        asm.vinserti128_rr(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15, 1);
        asm.vmovdqu_mr(Reg::RSP, ramp_vec_off, Xmm::XMM14);

        asm.vpcmpeqd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
        asm.vmovdqu_mr(Reg::RSP, all_ones_off, Xmm::XMM14);
    } else {
        asm.pxor(Xmm::XMM14, Xmm::XMM14);
        asm.mov_imm32(Reg::R11, 1);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 2);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 3);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 3);
        asm.movdqu_mr(Reg::RSP, ramp_vec_off, Xmm::XMM14);

        asm.pcmpeqd(Xmm::XMM14, Xmm::XMM14);
        asm.movdqu_mr(Reg::RSP, all_ones_off, Xmm::XMM14);
    }

    let mut arg_lane_offsets = Vec::new();
    let bail_lbl = asm.label();
    let loop_hdr = asm.label();

    if is_entry {
        // Save pinned state: R12=ctx, R13=views, R14=params, R15=out_ptr, EBX=x_cur.
        // Put y -> R10D, z -> R11D, count -> RAX temporarily.
        if target.win64 {
            // RCX=ctx, EDX=x0, R8D=y, R9D=z, [RBP+48]=count, [RBP+56]=out0
            asm.mov_rr(true, Reg::R12, Reg::RCX);
            asm.mov_rr(false, Reg::RBX, Reg::RDX); // x_cur
            asm.mov_rr(false, Reg::R10, Reg::R8); // y
            asm.mov_rr(false, Reg::R11, Reg::R9); // z
            asm.mov_rm(false, Reg::RAX, Reg::RBP, 48); // count
            asm.mov_rm(true, Reg::R15, Reg::RBP, 56); // out_ptr
        } else {
            // RDI=ctx, ESI=x0, EDX=y, ECX=z, R8D=count, R9=out0
            asm.mov_rr(true, Reg::R12, Reg::RDI);
            asm.mov_rr(false, Reg::RBX, Reg::RSI); // x_cur
            asm.mov_rr(false, Reg::R10, Reg::RDX); // y
            asm.mov_rr(false, Reg::R11, Reg::RCX); // z
            asm.mov_rr(false, Reg::RAX, Reg::R8); // count
            asm.mov_rr(true, Reg::R15, Reg::R9); // out_ptr
        }
        asm.mov_rm(true, Reg::R13, Reg::R12, offsets::VIEWS);
        asm.mov_rm(true, Reg::R14, Reg::R12, offsets::PARAMS);

        // vecs_rem = count >> vshift, total_vecs = vecs_rem
        asm.shr_ri(false, Reg::RAX, vshift);
        asm.mov_mr(false, Reg::RSP, ctrl_off, Reg::RAX); // vecs_rem
        asm.mov_mr(false, Reg::RSP, ctrl_off + 4, Reg::RAX); // total_vecs

        // Broadcast y and z vectors (+ float versions).
        if avx2 {
            asm.vmovd_xmm_r(Xmm::XMM14, Reg::R10);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, y_vec_off, Xmm::XMM14);
            asm.vcvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, coord_y_off, Xmm::XMM14);

            asm.vmovd_xmm_r(Xmm::XMM14, Reg::R11);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, z_vec_off, Xmm::XMM14);
            asm.vcvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, coord_z_off, Xmm::XMM14);
        } else {
            asm.movd_xmm_r(Xmm::XMM14, Reg::R10);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_mr(Reg::RSP, y_vec_off, Xmm::XMM14);
            asm.cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.movdqu_mr(Reg::RSP, coord_y_off, Xmm::XMM14);

            asm.movd_xmm_r(Xmm::XMM14, Reg::R11);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_mr(Reg::RSP, z_vec_off, Xmm::XMM14);
            asm.cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.movdqu_mr(Reg::RSP, coord_z_off, Xmm::XMM14);
        }

        let (st_min_last, st_span, st_sub) = if avx2 {
            (7i32, 8_388_601u32, 6i32)
        } else {
            (3i32, 8_388_605u32, 2i32)
        };
        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            asm.lea(Reg::R8, Reg::R13, (i as i32) * (offsets::VIEW_SIZE as i32));
            asm.mov_rm(true, Reg::RAX, Reg::R8, offsets::VIEW_WORDS);
            asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_BYTES);
            asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_COUNT);
            asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);

            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_WIDTH);
            asm.mov_mr(false, Reg::RSP, v.width_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_x_off, Reg::RAX);

            asm.mov_rm(false, Reg::RCX, Reg::R8, offsets::VIEW_HEIGHT);
            asm.mov_mr(false, Reg::RSP, v.height_off, Reg::RCX);
            asm.sub_ri(false, Reg::RCX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_y_off, Reg::RCX);

            // Stencil fast-path upper bound: `(last_x >= lanes-1 && last_x < 2^23 && last_y < 2^23) ? (last_x - (lanes-2)) : 0`.
            // EAX = last_x, ECX = last_y.
            asm.mov_rr(false, Reg::R9, Reg::RAX);
            asm.sub_ri(false, Reg::R9, st_min_last);
            asm.mov_imm32(Reg::RDX, st_span);
            asm.cmp_rr(false, Reg::R9, Reg::RDX);
            asm.mov_rr(false, Reg::R9, Reg::RAX);
            asm.sub_ri(false, Reg::R9, st_sub);
            asm.xor_rr(false, Reg::RDX, Reg::RDX);
            asm.cmov(false, Cc::Ae, Reg::R9, Reg::RDX);
            asm.mov_imm32(Reg::RAX, 8_388_608);
            asm.cmp_rr(false, Reg::RCX, Reg::RAX);
            asm.cmov(false, Cc::Ae, Reg::R9, Reg::RDX);
            asm.mov_mr(false, Reg::RSP, v.stencil_excl_off, Reg::R9);

            asm.mov_rm(false, Reg::RDX, Reg::R8, offsets::VIEW_DEPTH);
            asm.sub_ri(false, Reg::RDX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_z_off, Reg::RDX);

            // cz = umin(z=R11D, last_z=EDX), cy = umin(y=R10D, last_y=ECX)
            asm.mov_rr(false, Reg::RAX, Reg::R11);
            asm.cmp_rr(false, Reg::RAX, Reg::RDX);
            asm.cmov(false, Cc::A, Reg::RAX, Reg::RDX);
            asm.mov_rm(false, Reg::RDX, Reg::RSP, v.height_off);
            asm.imul_rr(false, Reg::RAX, Reg::RDX);
            asm.mov_rr(false, Reg::RDX, Reg::R10);
            asm.cmp_rr(false, Reg::RDX, Reg::RCX);
            asm.cmov(false, Cc::A, Reg::RDX, Reg::RCX);
            asm.add_rr(false, Reg::RAX, Reg::RDX);
            asm.mov_rm(false, Reg::RCX, Reg::RSP, v.width_off);
            asm.imul_rr(false, Reg::RAX, Reg::RCX);
            asm.mov_mr(false, Reg::RSP, v.row_off, Reg::RAX);
        }

        // Initial `[x0, x0+1, ..., x0+lanes-1]`.
        if avx2 {
            asm.vmovd_xmm_r(Xmm::XMM14, Reg::RBX);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, ramp_vec_off);
            asm.vpaddd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15);
            asm.vmovdqu_mr(Reg::RSP, x_vec_off, Xmm::XMM14);

            if any_trap {
                asm.vpxor(TRAP_XMM, TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.vpxor(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
                asm.vmovdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        } else {
            asm.movd_xmm_r(Xmm::XMM14, Reg::RBX);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_rm(Xmm::XMM15, Reg::RSP, ramp_vec_off);
            asm.paddd(Xmm::XMM14, Xmm::XMM15);
            asm.movdqu_mr(Reg::RSP, x_vec_off, Xmm::XMM14);

            if any_trap {
                asm.pxor(TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.pxor(Xmm::XMM14, Xmm::XMM14);
                asm.movdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        }
    } else {
        // Helper ABI: RAX=arg_buf, RCX=ret_buf, RDX=active_ptr, R8=trap_ptr, R9=work_ptr.
        asm.mov_rr(true, Reg::RBX, Reg::RAX); // arg_buf
        asm.mov_rr(true, Reg::R15, Reg::RCX); // ret_buf
        asm.mov_mr(true, Reg::RSP, ctrl_off, Reg::R8); // trap_ptr
        asm.mov_mr(true, Reg::RSP, ctrl_off + 8, Reg::R9); // work_ptr

        if avx2 {
            asm.vmovdqu_rm(Xmm::XMM14, Reg::RDX, 0);
            asm.vmovdqu_mr(Reg::RSP, init_active_off, Xmm::XMM14);
            if any_trap {
                asm.vpxor(TRAP_XMM, TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.vmovdqu_rm(Xmm::XMM14, Reg::R9, 0);
                asm.vmovdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        } else {
            asm.movdqu_rm(Xmm::XMM14, Reg::RDX, 0);
            asm.movdqu_mr(Reg::RSP, init_active_off, Xmm::XMM14);
            if any_trap {
                asm.pxor(TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.movdqu_rm(Xmm::XMM14, Reg::R9, 0);
                asm.movdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        }

        let mut cur_arg_off = 0i32;
        for &arg_ty in &func.args {
            arg_lane_offsets.push(cur_arg_off);
            cur_arg_off += (layout::lanes(module, arg_ty).len() as i32) * vbytes;
        }

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            asm.lea(Reg::R8, Reg::R13, (i as i32) * (offsets::VIEW_SIZE as i32));
            asm.mov_rm(true, Reg::RAX, Reg::R8, offsets::VIEW_WORDS);
            asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_BYTES);
            asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_COUNT);
            asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_WIDTH);
            asm.mov_mr(false, Reg::RSP, v.width_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_x_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_HEIGHT);
            asm.mov_mr(false, Reg::RSP, v.height_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_y_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_DEPTH);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_z_off, Reg::RAX);
            asm.xor_rr(false, Reg::RAX, Reg::RAX);
            asm.mov_mr(false, Reg::RSP, v.row_off, Reg::RAX);
            asm.mov_mr(false, Reg::RSP, v.stencil_excl_off, Reg::RAX);
        }
    }

    let mut const_table_labels: HashMap<u32, (Label, usize, u32, u32)> = HashMap::new();
    let mut const_array_labels: HashMap<u32, Label> = HashMap::new();
    for (&arr_id, words) in &meta.const_arrays {
        let lbl = asm.label();
        rodata_tables.push((lbl, words.clone()));
        const_array_labels.insert(arr_id, lbl);
    }
    let mut xmm_lit_map: HashMap<u32, Label> = HashMap::new();
    let mut xmm_lits: Vec<(Label, u32)> = Vec::new();

    let mut sfx = Sfx {
        target,
        avx2,
        lanes,
        vbytes,
        module,
        safety,
        global_safe_arith: &meta.global_safe_arith,
        global_safe_div: &meta.global_safe_div,
        stencil_2d: &meta.stencil_2d,
        asm,
        xmm_lit_map: &mut xmm_lit_map,
        xmm_lits: &mut xmm_lits,
        types: &meta.types,
        uniform: &meta.uniform,
        mask_bools: &meta.mask_bools,
        vlocs: &plan.vlocs,
        aliased: &plan.aliased,
        ext_live_xmms: &plan.ext_live_xmms,
        ext_save_off,
        const_tables: &mut meta.const_tables,
        const_table_labels: &mut const_table_labels,
        const_array_labels: &const_array_labels,
        rodata_tables,
        views: &views,
        loop_slots: &loop_slots,
        loop_active: &plan.loop_active,
        loop_idx_vec: &plan.loop_idx_vec,
        loop_limit: &plan.loop_limit,
        loop_ran: &plan.loop_ran,
        if_coalesce: &plan.if_coalesce,
        loops: Vec::new(),
        vfn_labels,
        arg_lane_offsets: &arg_lane_offsets,
        is_entry,
        predicated: !is_entry,
        cur_active: VLoc::Stack(if is_entry {
            all_ones_off
        } else {
            init_active_off
        }),
        call_active_off,
        mask_stack_base,
        mask_depth: 0,
        any_trap,
        counts_work,
        budget,
        bail_lbl,
        math_a_off,
        math_b_off,
        math_c_off,
        ramp_vec_off,
        all_ones_off,
        trap_vec_off,
        work_vec_off,
        scratch_vec_off,
        gather_ptrs_off,
        linear_2d_off,
        linear_tmp_off,
        linear_save_x_off,
        linear_save_y_off,
        linear_save_z_off,
        call_arg_off,
        call_ret_off,
        loop_stage_off,
        subscript_slot_off,
        x_vec_off,
        y_vec_off,
        z_vec_off,
        coord_x_off,
        coord_y_off,
        coord_z_off,
    };

    if is_entry {
        // Emit row-invariant LICM preamble ONCE per scanline before `loop_hdr`.
        if let Some(ri) = row_inv {
            for inst in &func.body {
                if !ri.hoisted.contains(&inst.id.0) {
                    continue;
                }
                if let Some(&(axis, is_int)) = ri.coord_yz.get(&inst.id.0) {
                    let src_off = match (axis, is_int) {
                        (1, true) => y_vec_off,
                        (1, false) => coord_y_off,
                        (2, true) => z_vec_off,
                        _ => coord_z_off,
                    };
                    let d0 = plan.vlocs[inst.id.0 as usize][0];
                    let vd = Sfx::dst_v(d0, Xmm::XMM14);
                    sfx.v_load_m(vd, Reg::RSP, src_off);
                    sfx.commit_v(d0, vd);
                } else {
                    sfx.emit_inst(inst);
                }
            }
        }

        sfx.asm.bind(loop_hdr);
        sfx.v_load_m(Xmm::XMM14, Reg::RSP, x_vec_off);
        sfx.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
        sfx.v_store_m(Reg::RSP, coord_x_off, Xmm::XMM14);
        if any_trap {
            sfx.v_zero(TRAP_XMM);
        }
        if counts_work {
            sfx.v_zero(Xmm::XMM14);
            sfx.v_store_m(Reg::RSP, work_vec_off, Xmm::XMM14);
        }

        for inst in &func.body {
            if row_inv.is_some_and(|ri| ri.hoisted.contains(&inst.id.0)) {
                continue;
            }
            sfx.emit_inst(inst);
        }
    } else {
        sfx.emit_block(&func.body);
    }

    if is_entry {
        // 1. Check pinned speculative trap register `XMM13`/`YMM13` BEFORE committing output/work!
        if any_trap {
            sfx.v_ptest(TRAP_XMM, TRAP_XMM);
            sfx.asm.jcc(Cc::Ne, bail_lbl);
        }

        // 2. Check vector work < threshold & accumulate into `ctx.left`.
        if counts_work {
            let threshold = entelechy_ir::WORK_BLOCK.min(budget.wrapping_add(1));
            sfx.v_load_m(Xmm::XMM14, Reg::RSP, work_vec_off);
            sfx.v_hmax_u32(Reg::RAX, Xmm::XMM14);
            sfx.asm.mov_imm32(Reg::RCX, threshold);
            sfx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            sfx.asm.jcc(Cc::Ae, bail_lbl);

            if avx2 {
                sfx.asm.vpextrd(Reg::RAX, Xmm::XMM14, 0);
                for lane_i in 1..4u8 {
                    sfx.asm.vpextrd(Reg::RCX, Xmm::XMM14, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
                sfx.asm.vextracti128_rr(Xmm::XMM15, Xmm::XMM14, 1);
                for lane_i in 0..4u8 {
                    sfx.asm.vpextrd(Reg::RCX, Xmm::XMM15, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
            } else {
                sfx.asm.pextrd(Reg::RAX, Xmm::XMM14, 0);
                for lane_i in 1..4u8 {
                    sfx.asm.pextrd(Reg::RCX, Xmm::XMM14, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
            }
            sfx.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            sfx.asm.mov_rm(true, Reg::RCX, Reg::R12, offsets::LEFT);
            sfx.asm.add_rr(true, Reg::RCX, Reg::RAX);
            sfx.asm.mov_mr(true, Reg::R12, offsets::LEFT, Reg::RCX);
        }

        // 3. Store de-interleaved vector results (`ST1`/`ST2`/`ST4` or general scatter).
        let mut out_locs: Vec<VLoc> = Vec::new();
        for res in &func.results {
            out_locs.extend_from_slice(&plan.vlocs[res.0 as usize]);
        }
        let out_words = out_locs.len();
        sfx.emit_st_n(Reg::R15, &out_locs);

        if out_words > 0 {
            sfx.asm.add_ri(true, Reg::R15, (out_words as i32) * vbytes);
        }
        sfx.asm.add_ri(false, Reg::RBX, lanes as i32);
        sfx.v_load_m(Xmm::XMM14, Reg::RSP, x_vec_off);
        sfx.splat_u32(Xmm::XMM15, lanes as u32);
        sfx.v_add_i(Xmm::XMM14, Xmm::XMM15);
        sfx.v_store_m(Reg::RSP, x_vec_off, Xmm::XMM14);
        sfx.asm.mov_rm(false, Reg::RAX, Reg::RSP, ctrl_off);
        sfx.asm.sub_ri(false, Reg::RAX, 1);
        sfx.asm.mov_mr(false, Reg::RSP, ctrl_off, Reg::RAX);
        sfx.asm.jcc(Cc::Ne, loop_hdr);

        asm.bind(bail_lbl);
        asm.mov_rm(false, Reg::RAX, Reg::RSP, ctrl_off + 4); // total_vecs
        asm.mov_rm(false, Reg::RCX, Reg::RSP, ctrl_off); // vecs_rem
        asm.sub_rr(false, Reg::RAX, Reg::RCX);
        asm.shl_ri(false, Reg::RAX, vshift);
    } else {
        let mut out_off = 0i32;
        for res in &func.results {
            for &loc in &plan.vlocs[res.0 as usize] {
                let vr = sfx.read_v(loc, Xmm::XMM14);
                sfx.v_store_m(Reg::R15, out_off, vr);
                out_off += vbytes;
            }
        }
        if any_trap {
            sfx.asm.mov_rm(true, Reg::RAX, Reg::RSP, ctrl_off);
            sfx.v_load_m(Xmm::XMM14, Reg::RAX, 0);
            sfx.v_or(Xmm::XMM14, TRAP_XMM);
            sfx.v_store_m(Reg::RAX, 0, Xmm::XMM14);
        }
        if counts_work {
            sfx.asm.mov_rm(true, Reg::RAX, Reg::RSP, ctrl_off + 8);
            sfx.v_load_m(Xmm::XMM14, Reg::RSP, work_vec_off);
            sfx.v_store_m(Reg::RAX, 0, Xmm::XMM14);
        }
    }

    // Shared epilogue.
    for (i, &xr) in saved_xmms.iter().enumerate() {
        let off = xmm_save_off + (i as i32) * save_stride;
        if avx2 {
            if is_entry {
                asm.vmovdqu128_rm(xr, Reg::RSP, off);
            } else {
                asm.vmovdqu_rm(xr, Reg::RSP, off);
            }
        } else {
            asm.movdqu_rm(xr, Reg::RSP, off);
        }
    }
    asm.add_ri(true, Reg::RSP, sub_bytes as i32);
    for &r in saved_gprs.iter().rev() {
        asm.pop(r);
    }
    asm.pop(Reg::RBP);
    if is_entry && avx2 {
        asm.vzeroupper();
    }
    asm.ret();

    // Emit per-function RIP-relative literal pool right after epilogue:
    // - AVX2: 4-byte-aligned 32-bit scalar literals via `VBROADCASTSS ymm, [rip + lit]`.
    // - SSE4.1: 16-byte-aligned 128-bit literals via `MOVUPS xmm, [rip + lit]`.
    if !xmm_lits.is_empty() {
        if avx2 {
            asm.align_zero(4);
            for (lbl, bits) in xmm_lits {
                asm.bind(lbl);
                asm.emit_u32(bits);
            }
        } else {
            asm.align_zero(16);
            for (lbl, bits) in xmm_lits {
                asm.bind(lbl);
                for _ in 0..4 {
                    asm.emit_u32(bits);
                }
            }
        }
    }
}

struct Sfx<'a> {
    target: X64Target,
    avx2: bool,
    lanes: usize,
    vbytes: i32,
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &'a HashSet<u32>,
    global_safe_div: &'a HashSet<u32>,
    stencil_2d: &'a HashMap<u32, (i32, i32)>,
    asm: &'a mut Asm,
    xmm_lit_map: &'a mut HashMap<u32, Label>,
    xmm_lits: &'a mut Vec<(Label, u32)>,
    types: &'a [Type],
    uniform: &'a [bool],
    mask_bools: &'a [bool],
    vlocs: &'a [Vec<VLoc>],
    aliased: &'a [bool],
    ext_live_xmms: &'a HashMap<u32, Vec<Xmm>>,
    ext_save_off: i32,
    const_tables: &'a mut HashMap<u32, ConstMatchTable>,
    const_table_labels: &'a mut HashMap<u32, (Label, usize, u32, u32)>,
    const_array_labels: &'a HashMap<u32, Label>,
    rodata_tables: &'a mut Vec<(Label, Vec<u32>)>,
    views: &'a [Option<SimdView>],
    loop_slots: &'a HashMap<u32, SimdLoopSlots>,
    loop_active: &'a HashMap<u32, VLoc>,
    loop_idx_vec: &'a HashMap<u32, VLoc>,
    loop_limit: &'a HashMap<u32, VLoc>,
    loop_ran: &'a HashMap<u32, VLoc>,
    if_coalesce: &'a HashMap<u32, CoalesceKind>,
    loops: Vec<(Vec<VLoc>, VLoc)>,
    vfn_labels: &'a [Label],
    arg_lane_offsets: &'a [i32],
    is_entry: bool,
    predicated: bool,
    cur_active: VLoc,
    call_active_off: i32,
    mask_stack_base: i32,
    mask_depth: usize,
    any_trap: bool,
    counts_work: bool,
    budget: u32,
    bail_lbl: Label,
    math_a_off: i32,
    math_b_off: i32,
    math_c_off: i32,
    ramp_vec_off: i32,
    all_ones_off: i32,
    trap_vec_off: i32,
    work_vec_off: i32,
    scratch_vec_off: i32,
    gather_ptrs_off: i32,
    linear_2d_off: i32,
    linear_tmp_off: i32,
    linear_save_x_off: i32,
    linear_save_y_off: i32,
    linear_save_z_off: i32,
    call_arg_off: i32,
    call_ret_off: i32,
    loop_stage_off: i32,
    subscript_slot_off: i32,
    x_vec_off: i32,
    y_vec_off: i32,
    z_vec_off: i32,
    coord_x_off: i32,
    coord_y_off: i32,
    coord_z_off: i32,
}

impl Sfx<'_> {
    #[inline]
    fn mask_slot(&self, depth: usize, which: usize) -> i32 {
        self.mask_stack_base + (depth as i32) * (3 * self.vbytes) + (which as i32) * self.vbytes
    }

    // -------------------------------------------------------------------------
    // Width-Polymorphic Vector Primitives (256-bit AVX2 YMM vs 128-bit SSE4.1 XMM)
    // -------------------------------------------------------------------------

    #[inline]
    fn v_load_m(&mut self, dst: Xmm, base: Reg, disp: i32) {
        if self.avx2 {
            self.asm.vmovdqu_rm(dst, base, disp);
        } else {
            self.asm.movdqu_rm(dst, base, disp);
        }
    }

    #[inline]
    fn v_store_m(&mut self, base: Reg, disp: i32, src: Xmm) {
        if self.avx2 {
            self.asm.vmovdqu_mr(base, disp, src);
        } else {
            self.asm.movdqu_mr(base, disp, src);
        }
    }

    #[inline]
    fn v_mov(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        if self.avx2 {
            self.asm.vmovaps_rr(dst, src);
        } else {
            self.asm.movaps_rr(dst, src);
        }
    }

    #[inline]
    fn v_zero(&mut self, dst: Xmm) {
        if self.avx2 {
            self.asm.vpxor(dst, dst, dst);
        } else {
            self.asm.pxor(dst, dst);
        }
    }

    #[inline]
    fn v_all_ones(&mut self, dst: Xmm) {
        if self.avx2 {
            self.asm.vpcmpeqd(dst, dst, dst);
        } else {
            self.asm.pcmpeqd(dst, dst);
        }
    }

    #[inline]
    fn v_bcast_r32(&mut self, dst: Xmm, src: Reg) {
        if self.avx2 {
            self.asm.vmovd_xmm_r(dst, src);
            self.asm.vpbroadcastd_xmm(dst, dst);
        } else {
            self.asm.movd_xmm_r(dst, src);
            self.asm.pshufd(dst, dst, 0x00);
        }
    }

    #[inline]
    fn v_bcast_lane0(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpbroadcastd_xmm(dst, src);
        } else {
            self.asm.pshufd(dst, src, 0x00);
        }
    }

    #[inline]
    fn v_extract_lane0(&mut self, dst: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vmovd_r_xmm(dst, src);
        } else {
            self.asm.movd_r_xmm(dst, src);
        }
    }

    #[inline]
    fn v_ptest(&mut self, a: Xmm, b: Xmm) {
        if self.avx2 {
            self.asm.vptest(a, b);
        } else {
            self.asm.ptest(a, b);
        }
    }

    #[inline]
    fn v_movmskps(&mut self, dst: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vmovmskps(dst, src);
        } else {
            self.asm.movmskps(dst, src);
        }
    }

    /// `dst[i] = (XMM0[i] < 0) ? true_src[i] : dst[i]`.
    #[inline]
    fn v_blendv(&mut self, dst: Xmm, true_src: Xmm) {
        if self.avx2 {
            self.asm.vblendvps(dst, dst, true_src, Xmm::XMM0);
        } else {
            self.asm.blendvps(dst, true_src);
        }
    }

    #[inline]
    fn v_add_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vaddps(dst, dst, src);
        } else {
            self.asm.addps(dst, src);
        }
    }
    #[inline]
    fn v_sub_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vsubps(dst, dst, src);
        } else {
            self.asm.subps(dst, src);
        }
    }
    #[inline]
    fn v_mul_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vmulps(dst, dst, src);
        } else {
            self.asm.mulps(dst, src);
        }
    }
    #[inline]
    fn v_div_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vdivps(dst, dst, src);
        } else {
            self.asm.divps(dst, src);
        }
    }
    #[inline]
    fn v_min_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vminps(dst, dst, src);
        } else {
            self.asm.minps(dst, src);
        }
    }
    #[inline]
    fn v_max_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vmaxps(dst, dst, src);
        } else {
            self.asm.maxps(dst, src);
        }
    }
    #[inline]
    fn v_sqrt_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vsqrtps(dst, src);
        } else {
            self.asm.sqrtps(dst, src);
        }
    }
    #[inline]
    fn v_round_f(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        if self.avx2 {
            self.asm.vroundps(dst, src, mode);
        } else {
            self.asm.roundps(dst, src, mode);
        }
    }
    #[inline]
    fn v_cmp_f(&mut self, dst: Xmm, src: Xmm, pred: u8) {
        if self.avx2 {
            self.asm.vcmpps(dst, dst, src, pred);
        } else {
            self.asm.cmpps(dst, src, pred);
        }
    }
    #[inline]
    fn v_and_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vandps(dst, dst, src);
        } else {
            self.asm.andps(dst, src);
        }
    }
    #[inline]
    fn v_or_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vorps(dst, dst, src);
        } else {
            self.asm.orps(dst, src);
        }
    }
    #[inline]
    fn v_xor_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vxorps(dst, dst, src);
        } else {
            self.asm.xorps(dst, src);
        }
    }
    #[inline]
    fn v_fmadd213_f(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        if self.avx2 {
            self.asm.vfmadd213ps_256(dst, s1, s2);
        } else {
            self.asm.vfmadd213ps(dst, s1, s2);
        }
    }
    #[inline]
    fn v_cvtdq2ps(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vcvtdq2ps(dst, src);
        } else {
            self.asm.cvtdq2ps(dst, src);
        }
    }
    #[inline]
    fn v_cvttps2dq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vcvttps2dq(dst, src);
        } else {
            self.asm.cvttps2dq(dst, src);
        }
    }

    #[inline]
    fn v_add_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpaddd(dst, dst, src);
        } else {
            self.asm.paddd(dst, src);
        }
    }
    #[inline]
    fn v_sub_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpsubd(dst, dst, src);
        } else {
            self.asm.psubd(dst, src);
        }
    }
    #[inline]
    fn v_mul_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmulld(dst, dst, src);
        } else {
            self.asm.pmulld(dst, src);
        }
    }
    #[inline]
    fn v_muldq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmuldq(dst, dst, src);
        } else {
            self.asm.pmuldq(dst, src);
        }
    }
    #[inline]
    fn v_muludq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmuludq(dst, dst, src);
        } else {
            self.asm.pmuludq(dst, src);
        }
    }
    #[inline]
    fn v_min_si(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpminsd(dst, dst, src);
        } else {
            self.asm.pminsd(dst, src);
        }
    }
    #[inline]
    fn v_max_si(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmaxsd(dst, dst, src);
        } else {
            self.asm.pmaxsd(dst, src);
        }
    }
    #[inline]
    fn v_min_ui(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpminud(dst, dst, src);
        } else {
            self.asm.pminud(dst, src);
        }
    }
    #[inline]
    fn v_abs_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpabsd(dst, src);
        } else {
            self.asm.pabsd(dst, src);
        }
    }
    #[inline]
    fn v_and(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpand(dst, dst, src);
        } else {
            self.asm.pand(dst, src);
        }
    }
    /// `dst = (~dst) & src`.
    #[inline]
    fn v_andn(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpandn(dst, dst, src);
        } else {
            self.asm.pandn(dst, src);
        }
    }
    #[inline]
    fn v_or(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpor(dst, dst, src);
        } else {
            self.asm.por(dst, src);
        }
    }
    #[inline]
    fn v_xor(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpxor(dst, dst, src);
        } else {
            self.asm.pxor(dst, src);
        }
    }
    #[inline]
    fn v_cmpeq_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpcmpeqd(dst, dst, src);
        } else {
            self.asm.pcmpeqd(dst, src);
        }
    }
    #[inline]
    fn v_cmpgt_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpcmpgtd(dst, dst, src);
        } else {
            self.asm.pcmpgtd(dst, src);
        }
    }
    #[inline]
    fn v_shl_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpslld_i(dst, dst, imm);
        } else {
            self.asm.pslld_i(dst, imm);
        }
    }
    #[inline]
    fn v_shr_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpsrad_i(dst, dst, imm);
        } else {
            self.asm.psrad_i(dst, imm);
        }
    }
    #[inline]
    fn v_ushr_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpsrld_i(dst, dst, imm);
        } else {
            self.asm.psrld_i(dst, imm);
        }
    }
    #[inline]
    fn v_pshufd_inlane(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpshufd(dst, src, imm);
        } else {
            self.asm.pshufd(dst, src, imm);
        }
    }
    #[inline]
    fn v_shufps_inlane(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vshufps(dst, dst, src, imm);
        } else {
            self.asm.shufps(dst, src, imm);
        }
    }

    /// Unsigned horizontal max across all `lanes` (`4` or `8`) of `src` into `dst_gpr`.
    /// Clobbers `XMM15` and `XMM0`.
    fn v_hmax_u32(&mut self, dst_gpr: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vextracti128_rr(Xmm::XMM15, src, 1);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, src);
            self.asm.vpshufd_128(Xmm::XMM0, Xmm::XMM15, 0x4E);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, Xmm::XMM0);
            self.asm.vpshufd_128(Xmm::XMM0, Xmm::XMM15, 0xB1);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, Xmm::XMM0);
            self.asm.vmovd_r_xmm(dst_gpr, Xmm::XMM15);
        } else {
            self.asm.pshufd(Xmm::XMM15, src, 0x4E);
            self.asm.pmaxud(Xmm::XMM15, src);
            self.asm.pshufd(Xmm::XMM0, Xmm::XMM15, 0xB1);
            self.asm.pmaxud(Xmm::XMM15, Xmm::XMM0);
            self.asm.movd_r_xmm(dst_gpr, Xmm::XMM15);
        }
    }

    /// Inserts `src_gpr` into lane `lane_i` of `dst` when writing lanes sequentially
    /// `0, 1, ..., lanes-1`. Clobbers `XMM14` (or `XMM0` if `dst == XMM14`) in AVX2.
    fn v_insert_lane_in_order(&mut self, dst: Xmm, src_gpr: Reg, lane_i: u8) {
        if !self.avx2 {
            self.asm.pinsrd(dst, src_gpr, lane_i);
        } else if lane_i < 4 {
            self.asm.vpinsrd(dst, dst, src_gpr, lane_i);
        } else {
            let tmp = if dst == Xmm::XMM14 {
                Xmm::XMM0
            } else {
                Xmm::XMM14
            };
            if lane_i == 4 {
                self.asm.vmovd_xmm_r(tmp, src_gpr);
            } else {
                self.asm.vextracti128_rr(tmp, dst, 1);
                self.asm.vpinsrd(tmp, tmp, src_gpr, lane_i - 4);
            }
            self.asm.vinserti128_rr(dst, dst, tmp, 1);
        }
    }

    #[inline]
    fn read_v(&mut self, loc: VLoc, tmp: Xmm) -> Xmm {
        match loc {
            VLoc::Reg(r) => r,
            VLoc::Stack(off) => {
                self.v_load_m(tmp, Reg::RSP, off);
                tmp
            }
            VLoc::Const32(bits) => {
                self.splat_u32(tmp, bits);
                tmp
            }
        }
    }

    #[inline]
    fn dst_v(loc: VLoc, tmp: Xmm) -> Xmm {
        match loc {
            VLoc::Reg(r) => r,
            _ => tmp,
        }
    }

    #[inline]
    fn commit_v(&mut self, loc: VLoc, reg: Xmm) {
        match loc {
            VLoc::Reg(r) if r == reg => {}
            VLoc::Reg(r) => self.v_mov(r, reg),
            VLoc::Stack(off) => self.v_store_m(Reg::RSP, off, reg),
            VLoc::Const32(_) => unreachable!("cannot commit to Const32"),
        }
    }

    #[inline]
    fn load_v(&mut self, dst: Xmm, loc: VLoc) {
        match loc {
            VLoc::Reg(r) => self.v_mov(dst, r),
            VLoc::Stack(off) => self.v_load_m(dst, Reg::RSP, off),
            VLoc::Const32(bits) => self.splat_u32(dst, bits),
        }
    }

    /// Materializes a uniform 32-bit constant across all lanes with ZERO
    /// GP->XMM cross-domain stalls:
    /// 1. 1-cycle `VPXOR`/`PXOR` for `0` and `VPCMPEQD`/`PCMPEQD` for `0xFFFF_FFFF`;
    /// 2. 1-instruction RIP-relative `VBROADCASTSS` (4B literal in AVX2) or `MOVUPS` (16B in SSE4.1).
    #[inline]
    fn splat_u32(&mut self, dst: Xmm, bits: u32) {
        if bits == 0 {
            self.v_zero(dst);
        } else if bits == 0xFFFF_FFFF {
            self.v_all_ones(dst);
        } else {
            let lbl = *self.xmm_lit_map.entry(bits).or_insert_with(|| {
                let l = self.asm.label();
                self.xmm_lits.push((l, bits));
                l
            });
            if self.avx2 {
                self.asm.vbroadcastss_rip(dst, lbl);
            } else {
                self.asm.movups_rip(dst, lbl);
            }
        }
    }

    /// Computes `XMM14 = blend(mask_in_xmm0, true_v, false_v)`.
    /// `mask` MUST ALREADY be in `XMM0`. `true_v` and `false_v` must not be `XMM0`.
    fn emit_blend_into_xmm14(&mut self, true_v: VLoc, false_v: VLoc) {
        let vt = self.read_v(true_v, Xmm::XMM15);
        self.load_v(Xmm::XMM14, false_v);
        self.v_blendv(Xmm::XMM14, vt);
    }

    /// ORs active fault bits from `ovf_reg` into pinned `TRAP_XMM`. Clobbers `XMM0` & `ovf_reg`.
    fn record_trap_mask(&mut self, ovf_reg: Xmm) {
        debug_assert!(self.any_trap);
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM0);
            self.v_and(ovf_reg, va);
        }
        self.v_or(TRAP_XMM, ovf_reg);
    }

    /// Saves all live clobbered vector regs for `inst_id` (plus pinned `TRAP_XMM`),
    /// and executes `VZEROUPPER` under AVX2 before entering C-ABI code.
    fn save_ext_xmms(&mut self, inst_id: u32) {
        let vbytes = self.vbytes;
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_mr(Reg::RSP, off, r);
                } else {
                    self.asm.movdqu_mr(Reg::RSP, off, r);
                }
            }
        }
        if self.any_trap && (self.avx2 || !self.target.win64) {
            self.v_store_m(Reg::RSP, self.trap_vec_off, TRAP_XMM);
        }
        if self.avx2 {
            self.asm.vzeroupper();
        }
    }

    /// Restores all live clobbered vector regs for `inst_id` (plus pinned `TRAP_XMM`).
    fn restore_ext_xmms(&mut self, inst_id: u32) {
        let vbytes = self.vbytes;
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_rm(r, Reg::RSP, off);
                } else {
                    self.asm.movdqu_rm(r, Reg::RSP, off);
                }
            }
        }
        if self.any_trap && (self.avx2 || !self.target.win64) {
            self.v_load_m(TRAP_XMM, Reg::RSP, self.trap_vec_off);
        }
    }

    /// Invokes a C-ABI helper (using only GPR args) while preserving live vector
    /// registers at `inst_id` and pinned `TRAP_XMM`.
    fn call_ext(&mut self, inst_id: u32, addr: usize) {
        self.save_ext_xmms(inst_id);
        self.asm.call_abs(addr, Reg::R11);
        self.restore_ext_xmms(inst_id);
    }

    /// Cycle-safe parallel copy of vector locations (`dst[k] <- src[k]`).
    fn copy_vlocs_parallel(&mut self, dst: &[VLoc], src: &[VLoc]) {
        let mut pending: Vec<(VLoc, VLoc)> = dst
            .iter()
            .zip(src)
            .filter_map(|(&d, &s)| (d != s).then_some((d, s)))
            .collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.swap_remove(pos);
                let vr = self.read_v(s, Xmm::XMM14);
                self.commit_v(d, vr);
            } else {
                let (_, s0) = pending[0];
                let vr = self.read_v(s0, Xmm::XMM14);
                self.v_store_m(Reg::RSP, self.scratch_vec_off, vr);
                let temp = VLoc::Stack(self.scratch_vec_off);
                for pair in &mut pending {
                    if pair.1 == s0 {
                        pair.1 = temp;
                    }
                }
            }
        }
    }

    /// Emits exact IEEE-754 `minNum` / `maxNum` (NaN-giving-way + signed-zero exact)
    /// into `XMM14`. Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`, and `math_c_off`.
    fn emit_fminmax_4s(&mut self, is_max: bool, sa: VLoc, sb: VLoc) {
        self.load_v(Xmm::XMM14, sa);
        self.load_v(Xmm::XMM15, sb);
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save `a`
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save `b`

        // 1. Hardware `minps`/`maxps`: returns `b` when `a == b` (including `±0.0`) or either is NaN.
        if is_max {
            self.v_max_f(Xmm::XMM14, Xmm::XMM15);
        } else {
            self.v_min_f(Xmm::XMM14, Xmm::XMM15);
        }

        // 2. Signed-zero exact tie-break when `a == b`: `XMM14` holds `b`, `XMM15` gets `a`.
        //    For `min`: `a | b` chooses `-0.0` over `+0.0`. For `max`: `a & b` chooses `+0.0`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off); // a
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::EQ); // XMM0 = (a == b)
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // a
        if is_max {
            self.v_and_f(Xmm::XMM15, Xmm::XMM14);
        } else {
            self.v_or_f(Xmm::XMM15, Xmm::XMM14);
        }
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);

        // 3. NaN-giving-way: if `b` is NaN, take `a`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_c_off); // b
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM0, cmp_ps::UNORD); // XMM0 = is_nan(b)
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // a
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
    }

    /// Computes exact signed 32×32->64 multiply across all lanes: `XMM14 = low 32`, `XMM15 = high 32`.
    /// Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`, `math_c_off`.
    fn emit_smul_hi_lo_4s(&mut self, sa: VLoc, sb: VLoc) {
        self.load_v(Xmm::XMM14, sa);
        self.load_v(Xmm::XMM15, sb);
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save a
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save b

        // Even lanes (0,2[,4,6]): `XMM14 = [lo0, hi0, lo2, hi2 | lo4, hi4, lo6, hi6]`.
        self.v_muldq(Xmm::XMM14, Xmm::XMM15);
        // Odd lanes (1,3[,5,7]): `XMM0 = [lo1, hi1, lo3, hi3 | lo5, hi5, lo7, hi7]`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
        self.v_pshufd_inlane(Xmm::XMM0, Xmm::XMM0, 0xF5);
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
        self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xF5);
        self.v_muldq(Xmm::XMM0, Xmm::XMM15);

        // Extract `XMM15 = hi = [hi0..hi(lanes-1)]` and `XMM14 = lo = [lo0..lo(lanes-1)]`
        // (in-lane 128-bit shuffles produce exact contiguous lanes for both 4-wide and 8-wide!).
        self.v_mov(Xmm::XMM15, Xmm::XMM14);
        self.v_shufps_inlane(Xmm::XMM15, Xmm::XMM0, 0xDD);
        self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xD8);

        self.v_shufps_inlane(Xmm::XMM14, Xmm::XMM0, 0x88);
        self.v_pshufd_inlane(Xmm::XMM14, Xmm::XMM14, 0xD8);
    }

    /// Exact saturating `f32 -> i32` (`src` in `XMM14` -> result in `XMM14`).
    /// Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`.
    fn emit_fcvtzs_4s(&mut self) {
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save src
        self.v_cvttps2dq(Xmm::XMM14, Xmm::XMM14);
        // Clamp `>= 2^31` (`0x4F00_0000`) -> `i32::MAX` (`0x7FFF_FFFF`).
        self.splat_u32(Xmm::XMM0, 0x4F00_0000);
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LE); // 2^31 <= src (false for NaN)
        self.splat_u32(Xmm::XMM15, i32::MAX as u32);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
        // Map `NaN` -> `0`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM0, cmp_ps::ORD);
        self.v_and(Xmm::XMM14, Xmm::XMM0);
    }

    /// Exact `umin(fcvtzu(floor(XMM14)), last_off)` -> result in `XMM14`.
    fn emit_clamp_floor_u32_4s(&mut self, last_off: i32) {
        self.v_round_f(Xmm::XMM14, Xmm::XMM14, round_mode::FLOOR);
        self.v_zero(Xmm::XMM15);
        self.v_max_f(Xmm::XMM14, Xmm::XMM15); // NaN & negatives -> 0.0
        self.splat_u32(Xmm::XMM0, 0x4F00_0000); // 2^31
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LE); // >= 2^31
        self.v_cvttps2dq(Xmm::XMM14, Xmm::XMM14);
        self.splat_u32(Xmm::XMM15, i32::MAX as u32);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, last_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
    }

    fn zip2(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, Xmm, Xmm),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            self.load_v(Xmm::XMM14, sa);
            let vb = self.read_v(sb, Xmm::XMM15);
            f(self, Xmm::XMM14, vb);
            self.commit_v(d, Xmm::XMM14);
        }
    }

    fn emit_block(&mut self, body: &[Instruction]) {
        for inst in body {
            self.emit_inst(inst);
        }
    }

    fn emit_inst(&mut self, inst: &Instruction) {
        let id = inst.id.0 as usize;
        if self.aliased[id] {
            return;
        }
        let ty = inst.ty;
        let dst = self.vlocs[id].clone();

        match &inst.op {
            Op::Const(value) => {
                if dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
                    return;
                }
                for (&loc, word) in dst.iter().zip(value.words()) {
                    let vd = Self::dst_v(loc, Xmm::XMM14);
                    self.splat_u32(vd, word);
                    self.commit_v(loc, vd);
                }
            }
            Op::Param(index) => {
                let mut byte_off = 0i32;
                for p in &self.module.manifest.params[..*index as usize] {
                    byte_off += (entelechy_ir::words(&self.module.structs, p.ty) * 4) as i32;
                }
                for (k, &loc) in dst.iter().enumerate() {
                    self.asm
                        .mov_rm(false, Reg::RAX, Reg::R14, byte_off + (k as i32) * 4);
                    let vd = Self::dst_v(loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(loc, vd);
                }
            }
            Op::Arg(index) => {
                debug_assert!(!self.is_entry);
                let base = self.arg_lane_offsets[*index as usize];
                let vbytes = self.vbytes;
                for (k, &loc) in dst.iter().enumerate() {
                    let vd = Self::dst_v(loc, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RBX, base + (k as i32) * vbytes);
                    self.commit_v(loc, vd);
                }
            }
            Op::Coord => {
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_load_m(d0, Reg::RSP, self.coord_x_off);
                self.commit_v(dst[0], d0);
                let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                self.v_load_m(d1, Reg::RSP, self.coord_y_off);
                self.commit_v(dst[1], d1);
                if ty == Type::Vec3 {
                    let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                    self.v_load_m(d2, Reg::RSP, self.coord_z_off);
                    self.commit_v(dst[2], d2);
                }
            }
            Op::Element => {
                self.v_load_m(Xmm::XMM14, Reg::RSP, self.z_vec_off);
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.y_vec_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WIDTH);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.x_vec_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Op::Domain => {
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WIDTH);
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(d0, Reg::RAX);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.v_cvtdq2ps(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::RAX);
                    self.v_cvtdq2ps(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::DEPTH);
                        let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                        self.v_bcast_r32(d2, Reg::RAX);
                        self.v_cvtdq2ps(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Time => self.splat_ctx_u32(offsets::TIME, dst[0]),
            Op::Rate => self.splat_ctx_u32(offsets::RATE, dst[0]),
            Op::Queued => self.splat_ctx_u32(offsets::QUEUED, dst[0]),
            Op::Pads => self.splat_ctx_u32(offsets::PADS, dst[0]),
            Op::Scale => self.splat_ctx_u32(offsets::SCALE, dst[0]),
            Op::Pointer => {
                self.splat_ctx_u32(offsets::POINTER, dst[0]);
                self.splat_ctx_u32(offsets::POINTER + 4, dst[1]);
            }
            Op::Wheel => {
                self.splat_ctx_u32(offsets::WHEEL, dst[0]);
                self.splat_ctx_u32(offsets::WHEEL + 4, dst[1]);
            }
            Op::Window => {
                self.splat_ctx_u32(offsets::WINDOW, dst[0]);
                self.splat_ctx_u32(offsets::WINDOW + 4, dst[1]);
            }
            Op::PointerDown => {
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm.xor_rr(false, a1, a1);
                self.call_ext(inst.id.0, crate::entelechy_jit_button as *const () as usize);
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(dst[0], vd);
            }
            Op::Key(code) | Op::Button(code) | Op::Typed(code) => {
                let addr = match inst.op {
                    Op::Key(_) => crate::entelechy_jit_key as *const () as usize,
                    Op::Button(_) => crate::entelechy_jit_button as *const () as usize,
                    _ => crate::entelechy_jit_typed as *const () as usize,
                };
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                let c_loc = self.vlocs[code.0 as usize][0];
                if self.uniform[code.0 as usize] {
                    match c_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(a1, bits),
                        _ => {
                            let vc = self.read_v(c_loc, Xmm::XMM14);
                            self.v_extract_lane0(a1, vc);
                        }
                    }
                    self.asm.mov_rr(true, a0, Reg::R12);
                    self.call_ext(inst.id.0, addr);
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(dst[0], vd);
                } else {
                    let vc = self.read_v(c_loc, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, vc);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm
                            .mov_rm(false, a1, Reg::RSP, self.math_a_off + lane_i * 4);
                        self.asm.mov_rr(true, a0, Reg::R12);
                        self.call_ext(inst.id.0, addr);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                }
            }
            Op::Stick(which) => {
                let w_loc = self.vlocs[which.0 as usize][0];
                if self.uniform[which.0 as usize] {
                    match w_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::RAX, bits),
                        _ => {
                            let vw = self.read_v(w_loc, Xmm::XMM14);
                            self.v_extract_lane0(Reg::RAX, vw);
                        }
                    }
                    let oob = self.asm.label();
                    let done = self.asm.label();
                    self.asm.cmp_ri(false, Reg::RAX, 3);
                    self.asm.jcc(Cc::Ae, oob);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm
                        .lea_sib(Reg::RDX, Reg::R12, Reg::RAX, 3, offsets::STICKS);
                    self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 0);
                    self.asm.mov_rm(false, Reg::R8, Reg::RDX, 4);
                    self.asm.jmp(done);
                    self.asm.bind(oob);
                    self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                    self.asm.xor_rr(false, Reg::R8, Reg::R8);
                    self.asm.bind(done);
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_bcast_r32(d0, Reg::RCX);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::R8);
                    self.commit_v(dst[1], d1);
                } else {
                    let vw = self.read_v(w_loc, Xmm::XMM0);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, vw);
                    self.v_zero(Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    for lane_i in 0..self.lanes as i32 {
                        let skip = self.asm.label();
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.cmp_ri(false, Reg::RAX, 3);
                        self.asm.jcc(Cc::Ae, skip);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm
                            .lea_sib(Reg::RDX, Reg::R12, Reg::RAX, 3, offsets::STICKS);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 0);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_a_off + lane_i * 4, Reg::RCX);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 4);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RCX);
                        self.asm.bind(skip);
                    }
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(d0, Reg::RSP, self.math_a_off);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM15);
                    self.v_load_m(d1, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[1], d1);
                }
            }
            Op::Subscript(array, index) => self.emit_subscript(*array, *index, &dst),
            Op::Count(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.count_off);
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(dst[0], vd);
            }
            Op::Size(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(d0, Reg::RAX);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.v_cvtdq2ps(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.height_off);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::RAX);
                    self.v_cvtdq2ps(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.last_z_off);
                        self.asm.add_ri(false, Reg::RAX, 1);
                        let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                        self.v_bcast_r32(d2, Reg::RAX);
                        self.v_cvtdq2ps(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Construct(parts) => {
                for (k, part) in parts.iter().enumerate() {
                    let s = self.vlocs[part.0 as usize][0];
                    let vr = self.read_v(s, Xmm::XMM14);
                    if matches!(self.types[part.0 as usize], Type::Int | Type::Bool) {
                        let vd = Self::dst_v(dst[k], Xmm::XMM14);
                        self.v_cvtdq2ps(vd, vr);
                        self.commit_v(dst[k], vd);
                    } else {
                        self.commit_v(dst[k], vr);
                    }
                }
            }
            Op::Extract(source, component) => {
                let src = self.vlocs[source.0 as usize].clone();
                let (start, n) = match self.types[source.0 as usize] {
                    Type::Struct(si) => (
                        field_offset(self.module, si, *component as usize),
                        dst.len(),
                    ),
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        (*component as usize * n, n)
                    }
                    _ => (*component as usize, 1),
                };
                self.copy_vlocs_parallel(&dst, &src[start..start + n]);
            }
            Op::Unary(op, a) => {
                let wa = self.vlocs[a.0 as usize].clone();
                let a_ty = self.types[a.0 as usize];
                match op {
                    UnaryOp::Neg if a_ty.is_int_kind() => {
                        let safe = self.global_safe_arith.contains(&inst.id.0)
                            || (!self.predicated && self.safety.no_overflow_int.contains(&inst.id));
                        for (&d, &s) in dst.iter().zip(&wa) {
                            let va = self.read_v(s, Xmm::XMM15);
                            self.v_zero(Xmm::XMM14);
                            self.v_sub_i(Xmm::XMM14, va);
                            if !safe {
                                self.splat_u32(Xmm::XMM0, 0x8000_0000);
                                self.v_cmpeq_i(Xmm::XMM0, va);
                                self.v_mov(Xmm::XMM15, Xmm::XMM0);
                                self.record_trap_mask(Xmm::XMM15);
                            }
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                    UnaryOp::Neg => {
                        for (&d, &s) in dst.iter().zip(&wa) {
                            self.load_v(Xmm::XMM14, s);
                            self.splat_u32(Xmm::XMM15, 0x8000_0000);
                            self.v_xor_f(Xmm::XMM14, Xmm::XMM15);
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                    UnaryOp::Not => {
                        self.load_v(Xmm::XMM14, wa[0]);
                        if self.mask_bools[id] {
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        } else {
                            self.v_zero(Xmm::XMM15);
                            self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15);
                            self.v_ushr_i(Xmm::XMM14, 31);
                        }
                        self.commit_v(dst[0], Xmm::XMM14);
                    }
                }
            }
            Op::Binary(op, a, b) => self.emit_binary(inst.id, *op, *a, *b, &dst),
            Op::Intrinsic(intrinsic, args) => self.emit_intrinsic(inst.id, *intrinsic, args, &dst),
            Op::Call(callee, args) => self.emit_call(inst.id.0, *callee as usize, args, &dst),
            Op::Sample(input) => self.emit_sample(*input, &dst),
            Op::At(input, address) => self.emit_at(inst.id, *input, *address, &dst),
            Op::Part { input, at, path } => self.emit_part(inst.id, *input, *at, path, &dst),
            Op::AtLinear(input, position) => {
                self.emit_at_linear(inst.id.0, *input, *position, ty, &dst)
            }
            Op::Carried => {
                let carried = self.loops.last().expect("carried in loop").0.clone();
                self.copy_vlocs_parallel(&dst, &carried);
            }
            Op::Index => {
                let idx_loc = self.loops.last().expect("index in loop").1;
                let vi = self.read_v(idx_loc, Xmm::XMM14);
                self.commit_v(dst[0], vi);
            }
            Op::Spend(loop_id) => {
                let ran_loc = self.loop_ran[&loop_id.0];
                self.load_v(Xmm::XMM14, ran_loc);
                if self.counts_work {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(Xmm::XMM14, va);
                    }
                    self.v_load_m(Xmm::XMM15, Reg::RSP, self.work_vec_off);
                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.work_vec_off, Xmm::XMM15);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Op::Look => {
                if self.counts_work {
                    let threshold = entelechy_ir::WORK_BLOCK.min(self.budget.wrapping_add(1));
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.work_vec_off);
                    self.v_hmax_u32(Reg::RAX, Xmm::XMM14);
                    self.asm.mov_imm32(Reg::RCX, threshold);
                    self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                    if self.is_entry {
                        self.asm.jcc(Cc::Ae, self.bail_lbl);
                    } else {
                        let ok = self.asm.label();
                        self.asm.jcc(Cc::B, ok);
                        self.v_all_ones(TRAP_XMM);
                        self.asm.bind(ok);
                    }
                }
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_zero(vd);
                self.commit_v(dst[0], vd);
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => self.emit_loop(id as u32, *count, *bound, *init, until.as_ref(), body, &dst),
            Op::If {
                condition,
                then,
                otherwise,
            } => self.emit_if(id as u32, *condition, then, otherwise, &dst),
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.emit_match(id as u32, *scrutinee, arms, otherwise, &dst),
            _ => unreachable!("checked eligible"),
        }
    }

    fn splat_ctx_u32(&mut self, offset: i32, dst: VLoc) {
        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offset);
        let vd = Self::dst_v(dst, Xmm::XMM14);
        self.v_bcast_r32(vd, Reg::RAX);
        self.commit_v(dst, vd);
    }

    fn emit_call(&mut self, inst_id: u32, callee: usize, args: &[ValueId], dst: &[VLoc]) {
        if !dst.is_empty() && dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
            return;
        }
        let vbytes = self.vbytes;
        let mut arg_off = self.call_arg_off;
        for a in args {
            for &loc in &self.vlocs[a.0 as usize].clone() {
                let vr = self.read_v(loc, Xmm::XMM14);
                self.v_store_m(Reg::RSP, arg_off, vr);
                arg_off += vbytes;
            }
        }
        let act_off = if self.predicated {
            match self.cur_active {
                VLoc::Stack(off) => off,
                VLoc::Reg(r) => {
                    self.v_store_m(Reg::RSP, self.call_active_off, r);
                    self.call_active_off
                }
                VLoc::Const32(bits) => {
                    self.splat_u32(Xmm::XMM14, bits);
                    self.v_store_m(Reg::RSP, self.call_active_off, Xmm::XMM14);
                    self.call_active_off
                }
            }
        } else {
            self.all_ones_off
        };
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_mr(Reg::RSP, off, r);
                } else {
                    self.asm.movdqu_mr(Reg::RSP, off, r);
                }
            }
        }
        if self.any_trap {
            self.v_store_m(Reg::RSP, self.trap_vec_off, TRAP_XMM);
        }
        self.asm.lea(Reg::RAX, Reg::RSP, self.call_arg_off);
        self.asm.lea(Reg::RCX, Reg::RSP, self.call_ret_off);
        self.asm.lea(Reg::RDX, Reg::RSP, act_off);
        self.asm.lea(Reg::R8, Reg::RSP, self.trap_vec_off);
        self.asm.lea(Reg::R9, Reg::RSP, self.work_vec_off);
        self.asm.call(self.vfn_labels[callee]);
        if self.any_trap {
            self.v_load_m(TRAP_XMM, Reg::RSP, self.trap_vec_off);
        }
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_rm(r, Reg::RSP, off);
                } else {
                    self.asm.movdqu_rm(r, Reg::RSP, off);
                }
            }
        }

        for (k, &d) in dst.iter().enumerate() {
            let vd = Self::dst_v(d, Xmm::XMM14);
            self.v_load_m(vd, Reg::RSP, self.call_ret_off + (k as i32) * vbytes);
            self.commit_v(d, vd);
        }
    }

    /// Blends `dst[k] = blend(XMM0, true_locs[k], false_locs[k])` for every lane `k`,
    /// skipping no-op lanes (`true_locs[k] == dst[k] && false_locs[k] == dst[k]`)
    /// and staging through `loop_stage_off` if any cross-lane alias exists.
    fn emit_blend_dst(&mut self, true_locs: &[VLoc], false_locs: &[VLoc], dst: &[VLoc]) {
        let vbytes = self.vbytes;
        let has_cross_alias = dst.len() > 1
            && (0..dst.len()).any(|k| {
                (0..dst.len())
                    .any(|j| j != k && (true_locs[j] == dst[k] || false_locs[j] == dst[k]))
            });
        if has_cross_alias {
            for k in 0..dst.len() {
                self.emit_blend_into_xmm14(true_locs[k], false_locs[k]);
                self.v_store_m(
                    Reg::RSP,
                    self.loop_stage_off + (k as i32) * vbytes,
                    Xmm::XMM14,
                );
            }
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::RSP, self.loop_stage_off + (k as i32) * vbytes);
                self.commit_v(d, vd);
            }
        } else {
            for k in 0..dst.len() {
                if true_locs[k] == dst[k] && false_locs[k] == dst[k] {
                    continue;
                }
                if self.avx2
                    && let VLoc::Reg(vd) = dst[k]
                {
                    let vf = self.read_v(false_locs[k], Xmm::XMM14);
                    let vt = self.read_v(true_locs[k], Xmm::XMM15);
                    self.asm.vblendvps(vd, vf, vt, Xmm::XMM0);
                } else {
                    self.emit_blend_into_xmm14(true_locs[k], false_locs[k]);
                    self.commit_v(dst[k], Xmm::XMM14);
                }
            }
        }
    }

    fn emit_if(
        &mut self,
        id: u32,
        condition: ValueId,
        then: &entelechy_ir::Block,
        otherwise: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        let c_loc = self.vlocs[condition.0 as usize][0];
        let coalesce = self.if_coalesce.get(&id).copied();

        // Fast branchless select for empty or small pure fault-free `if/else`.
        if is_pure_branchless_safe(
            &then.body,
            self.types,
            self.global_safe_arith,
            self.target.features.fma,
        ) && is_pure_branchless_safe(
            &otherwise.body,
            self.types,
            self.global_safe_arith,
            self.target.features.fma,
        ) {
            self.emit_block(&then.body);
            self.emit_block(&otherwise.body);
            if self.mask_bools[condition.0 as usize] {
                self.load_v(Xmm::XMM0, c_loc);
            } else {
                let vc = self.read_v(c_loc, Xmm::XMM14);
                self.v_zero(Xmm::XMM0);
                self.v_sub_i(Xmm::XMM0, vc); // 0xFFFF_FFFF where true, 0 where false
            }
            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            match coalesce {
                Some(CoalesceKind::KeepElse) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(Xmm::XMM0, va);
                    }
                    self.emit_blend_dst(&tr, dst, dst);
                }
                Some(CoalesceKind::KeepThen) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_andn(Xmm::XMM0, va);
                    } else {
                        self.v_all_ones(Xmm::XMM15);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15);
                    }
                    self.emit_blend_dst(&er, dst, dst);
                }
                _ => {
                    self.emit_blend_dst(&tr, &er, dst);
                }
            }
            return;
        }

        // Uniform fast path: single scalar test+jump, unchanged `predicated`!
        if self.uniform[condition.0 as usize] {
            let vc = self.read_v(c_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vc);
            if coalesce == Some(CoalesceKind::KeepElse) {
                let done_lbl = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_lbl);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                if self.predicated {
                    if tr.iter().zip(dst).any(|(t, d)| t != d) {
                        self.load_v(Xmm::XMM0, self.cur_active);
                        self.emit_blend_dst(&tr, dst, dst);
                    }
                } else {
                    self.copy_vlocs_parallel(dst, &tr);
                }
                self.asm.bind(done_lbl);
                return;
            }
            if coalesce == Some(CoalesceKind::KeepThen) {
                let done_lbl = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::Ne, done_lbl);
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if self.predicated {
                    if er.iter().zip(dst).any(|(e, d)| e != d) {
                        self.load_v(Xmm::XMM0, self.cur_active);
                        self.emit_blend_dst(&er, dst, dst);
                    }
                } else {
                    self.copy_vlocs_parallel(dst, &er);
                }
                self.asm.bind(done_lbl);
                return;
            }
            let else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.jcc(Cc::E, else_lbl);

            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &tr);
            self.asm.jmp(done_lbl);

            self.asm.bind(else_lbl);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &er);
            self.asm.bind(done_lbl);
            return;
        }

        let depth = self.mask_depth;
        let then_mask_off = self.mask_slot(depth, 0);
        let else_mask_off = self.mask_slot(depth, 1);

        // Compute `then_mask = cur_active & cond_mask` and (when needed) `else_mask = cur_active & !cond_mask`.
        let fast_skip_to_else =
            !then.body.is_empty() && otherwise.body.is_empty() && !is_branchless_safe(&then.body);
        if self.mask_bools[condition.0 as usize] {
            self.load_v(Xmm::XMM14, c_loc);
        } else {
            let vc = self.read_v(c_loc, Xmm::XMM15);
            self.v_zero(Xmm::XMM14);
            self.v_sub_i(Xmm::XMM14, vc); // cond_mask
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM15);
            self.v_mov(Xmm::XMM0, Xmm::XMM14);
            self.v_and(Xmm::XMM0, va); // then_mask
            if !fast_skip_to_else {
                self.v_andn(Xmm::XMM14, va); // (~cond_mask) & cur_active = else_mask
            }
        } else {
            self.v_mov(Xmm::XMM0, Xmm::XMM14); // then_mask
            if !fast_skip_to_else {
                self.v_all_ones(Xmm::XMM15);
                self.v_xor(Xmm::XMM14, Xmm::XMM15); // else_mask
            }
        }

        if coalesce == Some(CoalesceKind::PureThenHeavyElse) {
            let flag_off = self.mask_slot(depth, 2);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;

            if self.predicated
                && let VLoc::Reg(r_act) = self.cur_active
            {
                let run_else_lbl = self.asm.label();
                let run_then_lbl = self.asm.label();
                let done_lbl = self.asm.label();

                self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
                self.asm.mov_mr(false, Reg::RSP, flag_off, Reg::RAX);
                self.v_ptest(Xmm::XMM0, Xmm::XMM0);
                self.asm.jcc(Cc::E, run_else_lbl);

                self.asm.mov_imm32(Reg::RAX, 1);
                self.asm.mov_mr(false, Reg::RSP, flag_off, Reg::RAX);
                self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
                self.v_store_m(Reg::RSP, else_mask_off, r_act);
                self.v_mov(r_act, Xmm::XMM14); // else_mask
                self.v_ptest(r_act, r_act);
                self.asm.jcc(Cc::E, run_then_lbl);

                self.asm.bind(run_else_lbl);
                self.mask_depth = depth + 1;
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.v_mov(Xmm::XMM0, r_act);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, flag_off);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_lbl);

                self.asm.bind(run_then_lbl);
                self.v_load_m(r_act, Reg::RSP, else_mask_off);
                self.cur_active = VLoc::Stack(then_mask_off);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                self.emit_blend_dst(&tr, dst, dst);

                self.asm.bind(done_lbl);
                self.predicated = saved_pred;
                self.cur_active = saved_active;
                self.mask_depth = depth;
                return;
            }

            self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
            self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);

            self.predicated = true;
            self.mask_depth = depth + 1;

            let skip_else_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, skip_else_lbl);
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if er.iter().zip(dst).any(|(e, d)| e != d) {
                self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                self.emit_blend_dst(&er, dst, dst);
            }
            self.asm.bind(skip_else_lbl);

            let done_lbl = self.asm.label();
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, done_lbl);
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
            self.asm.bind(done_lbl);

            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;
            return;
        }

        // Fast skip when `otherwise` is empty and no lane enters `then`.
        if fast_skip_to_else {
            let all_else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            if coalesce == Some(CoalesceKind::KeepElse) {
                self.asm.jcc(Cc::E, done_lbl);
            } else {
                self.asm.jcc(Cc::E, all_else_lbl);
            }

            self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;
            self.predicated = true;
            self.mask_depth = depth + 1;
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;

            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if coalesce == Some(CoalesceKind::KeepElse) {
                if tr.iter().zip(dst).any(|(t, d)| t != d) {
                    self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                    self.emit_blend_dst(&tr, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                self.emit_blend_dst(&tr, &er, dst);
                self.asm.jmp(done_lbl);

                self.asm.bind(all_else_lbl);
                self.copy_vlocs_parallel(dst, &er);
                self.asm.bind(done_lbl);
            }
            return;
        }

        // Mirror fast skip when `then` is empty and no lane enters `otherwise`.
        let fast_skip_to_then = then.body.is_empty()
            && !otherwise.body.is_empty()
            && !is_branchless_safe(&otherwise.body);
        if fast_skip_to_then {
            let all_then_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            if coalesce == Some(CoalesceKind::KeepThen) {
                self.asm.jcc(Cc::E, done_lbl);
            } else {
                self.asm.jcc(Cc::E, all_then_lbl);
            }

            self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;
            self.predicated = true;
            self.mask_depth = depth + 1;
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;

            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if coalesce == Some(CoalesceKind::KeepThen) {
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                self.emit_blend_dst(&er, &tr, dst);
                self.asm.jmp(done_lbl);

                self.asm.bind(all_then_lbl);
                self.copy_vlocs_parallel(dst, &tr);
                self.asm.bind(done_lbl);
            }
            return;
        }

        self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
        self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let skip_then_check = !then.body.is_empty() && !is_branchless_safe(&then.body);
        let skip_then_lbl = self.asm.label();
        if skip_then_check {
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, skip_then_lbl);
        }
        self.cur_active = VLoc::Stack(then_mask_off);
        self.emit_block(&then.body);
        if skip_then_check {
            self.asm.bind(skip_then_lbl);
        }

        let skip_else_check = !otherwise.body.is_empty() && !is_branchless_safe(&otherwise.body);
        let skip_else_lbl = self.asm.label();
        if skip_else_check {
            self.v_load_m(Xmm::XMM14, Reg::RSP, else_mask_off);
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, skip_else_lbl);
        }
        self.cur_active = VLoc::Stack(else_mask_off);
        self.emit_block(&otherwise.body);
        if skip_else_check {
            self.asm.bind(skip_else_lbl);
        }

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;

        let tr = self.vlocs[then.result.0 as usize].clone();
        let er = self.vlocs[otherwise.result.0 as usize].clone();
        if coalesce == Some(CoalesceKind::KeepThen) {
            self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
            self.emit_blend_dst(&er, dst, dst);
        } else if coalesce == Some(CoalesceKind::KeepElse) {
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
        } else if then.body.is_empty() {
            self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
            self.emit_blend_dst(&er, &tr, dst);
        } else {
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, &er, dst);
        }
    }

    fn emit_match(
        &mut self,
        id: u32,
        scrutinee: ValueId,
        arms: &[(Vec<i32>, entelechy_ir::Block)],
        otherwise: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        if self.const_table_labels.contains_key(&id) || self.const_tables.contains_key(&id) {
            let (lut_lbl, nwords, lo, span) =
                if let Some(&cached) = self.const_table_labels.get(&id) {
                    cached
                } else {
                    let tbl = self.const_tables.remove(&id).expect("const_match_table");
                    let lbl = self.asm.label();
                    let meta = (lbl, tbl.nwords, tbl.lo as u32, tbl.span as u32);
                    self.rodata_tables.push((lbl, tbl.words));
                    self.const_table_labels.insert(id, meta);
                    meta
                };

            self.load_v(Xmm::XMM14, self.vlocs[scrutinee.0 as usize][0]);
            if lo != 0 {
                self.splat_u32(Xmm::XMM15, lo);
                self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
            }
            self.splat_u32(Xmm::XMM15, span);
            self.v_min_ui(Xmm::XMM14, Xmm::XMM15);

            self.asm.lea_rip(Reg::RDX, lut_lbl);
            let stride = (nwords * 4) as u32;
            let shift = (stride.is_power_of_two() && stride <= 8).then(|| stride.trailing_zeros());
            if self.uniform[scrutinee.0 as usize] {
                self.v_extract_lane0(Reg::RAX, Xmm::XMM14);
                self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                if let Some(s) = shift {
                    self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                } else {
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                    self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                }
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                    let vd = Self::dst_v(d, Xmm::XMM15);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(d, vd);
                }
                return;
            }
            if self.avx2 {
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        if let Some(s) = shift {
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                        } else {
                            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                        }
                        self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_a_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(d, Xmm::XMM15);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            } else {
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        if let Some(s) = shift {
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                        } else {
                            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                        }
                        self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                        self.asm.pinsrd(Xmm::XMM15, Reg::RAX, lane_i);
                    }
                    self.commit_v(d, Xmm::XMM15);
                }
            }
            return;
        }

        // Uniform fast path: scalar compare-branch with ZERO mask/blend overhead!
        if self.uniform[scrutinee.0 as usize] {
            let scr_loc = self.vlocs[scrutinee.0 as usize][0];
            let vs = self.read_v(scr_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vs);
            let arm_lbls: Vec<Label> = (0..arms.len()).map(|_| self.asm.label()).collect();
            let done_lbl = self.asm.label();
            for (i, (vals, _)) in arms.iter().enumerate() {
                for &v in vals {
                    self.asm.cmp_ri(false, Reg::RAX, v);
                    self.asm.jcc(Cc::E, arm_lbls[i]);
                }
            }
            self.emit_block(&otherwise.body);
            let ores = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &ores);
            if !arms.is_empty() {
                self.asm.jmp(done_lbl);
            }
            for (i, (_, arm)) in arms.iter().enumerate() {
                self.asm.bind(arm_lbls[i]);
                self.emit_block(&arm.body);
                let ares = self.vlocs[arm.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &ares);
                if i + 1 < arms.len() {
                    self.asm.jmp(done_lbl);
                }
            }
            self.asm.bind(done_lbl);
            return;
        }

        // General predicated `Op::Match` with `PTEST`/`VPTEST` arm skipping.
        let depth = self.mask_depth;
        let rem_mask_off = self.mask_slot(depth, 0);
        let arm_mask_off = self.mask_slot(depth, 1);

        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM14);
            self.v_store_m(Reg::RSP, rem_mask_off, va);
        } else {
            self.v_load_m(Xmm::XMM14, Reg::RSP, self.all_ones_off);
            self.v_store_m(Reg::RSP, rem_mask_off, Xmm::XMM14);
        }

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let scr_loc = self.vlocs[scrutinee.0 as usize][0];
        for (vals, arm) in arms {
            let vs = self.read_v(scr_loc, Xmm::XMM15);
            for (vi, &v) in vals.iter().enumerate() {
                self.splat_u32(Xmm::XMM0, v as u32);
                self.v_cmpeq_i(Xmm::XMM0, vs);
                if vi == 0 {
                    self.v_mov(Xmm::XMM14, Xmm::XMM0);
                } else {
                    self.v_or(Xmm::XMM14, Xmm::XMM0);
                }
            }
            // XMM14 = hit_mask; rem = [rem_mask_off]
            self.v_load_m(Xmm::XMM15, Reg::RSP, rem_mask_off);
            self.v_mov(Xmm::XMM0, Xmm::XMM14);
            self.v_and(Xmm::XMM0, Xmm::XMM15); // arm_mask = hit & rem
            self.v_store_m(Reg::RSP, arm_mask_off, Xmm::XMM0);
            self.v_andn(Xmm::XMM14, Xmm::XMM15); // (~hit) & rem = new rem
            self.v_store_m(Reg::RSP, rem_mask_off, Xmm::XMM14);

            let skip_arm = self.asm.label();
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, skip_arm);

            self.cur_active = VLoc::Stack(arm_mask_off);
            self.emit_block(&arm.body);
            let res = self.vlocs[arm.result.0 as usize].clone();
            self.v_load_m(Xmm::XMM0, Reg::RSP, arm_mask_off);
            for k in 0..dst.len() {
                self.emit_blend_into_xmm14(res[k], dst[k]);
                self.commit_v(dst[k], Xmm::XMM14);
            }
            self.asm.bind(skip_arm);
        }

        let skip_other = self.asm.label();
        self.v_load_m(Xmm::XMM0, Reg::RSP, rem_mask_off);
        self.v_ptest(Xmm::XMM0, Xmm::XMM0);
        self.asm.jcc(Cc::E, skip_other);

        self.cur_active = VLoc::Stack(rem_mask_off);
        self.emit_block(&otherwise.body);
        let res = self.vlocs[otherwise.result.0 as usize].clone();
        self.v_load_m(Xmm::XMM0, Reg::RSP, rem_mask_off);
        for k in 0..dst.len() {
            self.emit_blend_into_xmm14(res[k], dst[k]);
            self.commit_v(dst[k], Xmm::XMM14);
        }
        self.asm.bind(skip_other);

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_loop(
        &mut self,
        id: u32,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        until: Option<&entelechy_ir::Block>,
        body: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        let vbytes = self.vbytes;
        let ls = self.loop_slots[&id];
        let init_locs = self.vlocs[init.0 as usize].clone();
        self.copy_vlocs_parallel(dst, &init_locs);
        let uses_index = block_uses_own_index(&body.body)
            || until.is_some_and(|u| block_uses_own_index(&u.body));

        let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
        if until.is_none() && uniform_bound {
            let idx_vec_loc = self
                .loop_idx_vec
                .get(&id)
                .copied()
                .unwrap_or(VLoc::Const32(0));
            if let Some(b_id) = bound {
                let vb = self.read_v(self.vlocs[b_id.0 as usize][0], Xmm::XMM14);
                self.v_extract_lane0(Reg::RAX, vb);
                self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                self.asm.mov_imm32(Reg::RCX, count);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.limit_scalar_off, Reg::RAX);
                if self.counts_work {
                    let ran_loc = self.loop_ran[&id];
                    let vd = Self::dst_v(ran_loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(vd, va);
                    }
                    self.commit_v(ran_loc, vd);
                }
                let done_u = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_u);
                self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                    self.v_zero(vd);
                    self.commit_v(idx_vec_loc, vd);
                }

                let hdr = self.asm.label();
                self.asm.bind(hdr);
                self.loops.push((dst.to_vec(), idx_vec_loc));
                self.emit_block(&body.body);
                let next_locs = self.vlocs[body.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &next_locs);
                self.loops.pop();

                self.asm
                    .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
                self.asm.add_ri(false, Reg::RAX, 1);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(idx_vec_loc, vd);
                }
                self.asm
                    .mov_rm(false, Reg::RCX, Reg::RSP, ls.limit_scalar_off);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.jcc(Cc::B, hdr);
                self.asm.bind(done_u);
                return;
            }
            if self.counts_work {
                let ran_loc = self.loop_ran[&id];
                let vd = Self::dst_v(ran_loc, Xmm::XMM14);
                self.splat_u32(vd, count);
                if self.predicated {
                    let va = self.read_v(self.cur_active, Xmm::XMM15);
                    self.v_and(vd, va);
                }
                self.commit_v(ran_loc, vd);
            }
            if count == 0 {
                return;
            }
            self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            self.asm
                .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                self.v_zero(vd);
                self.commit_v(idx_vec_loc, vd);
            }

            let hdr = self.asm.label();
            self.asm.bind(hdr);
            self.loops.push((dst.to_vec(), idx_vec_loc));
            self.emit_block(&body.body);
            let next_locs = self.vlocs[body.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &next_locs);
            self.loops.pop();

            self.asm
                .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
            self.asm.add_ri(false, Reg::RAX, 1);
            self.asm
                .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(idx_vec_loc, vd);
            }
            self.asm.cmp_ri(false, Reg::RAX, count as i32);
            self.asm.jcc(Cc::B, hdr);
            return;
        }

        // General masked SIMD loop with register-promoted control vectors!
        let active_loc = self.loop_active[&id];
        let need_idx_vec = uses_index || bound.is_some();
        let idx_vec_loc = self
            .loop_idx_vec
            .get(&id)
            .copied()
            .unwrap_or(VLoc::Const32(0));
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        self.asm
            .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
        if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
            self.v_zero(vd);
            self.commit_v(idx_vec_loc, vd);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let vd = Self::dst_v(ran_loc, Xmm::XMM14);
            self.v_zero(vd);
            self.commit_v(ran_loc, vd);
        }

        let exit = self.asm.label();
        if count == 0 {
            self.asm.jmp(exit);
        }
        if let Some(b_id) = bound {
            let limit_loc = self.loop_limit[&id];
            self.load_v(Xmm::XMM14, self.vlocs[b_id.0 as usize][0]);
            self.v_zero(Xmm::XMM15);
            self.v_max_si(Xmm::XMM14, Xmm::XMM15);
            self.splat_u32(Xmm::XMM0, count);
            self.v_min_si(Xmm::XMM14, Xmm::XMM0);
            self.commit_v(limit_loc, Xmm::XMM14);
            self.v_cmpgt_i(Xmm::XMM14, Xmm::XMM15); // limit > 0
        } else {
            self.v_all_ones(Xmm::XMM14);
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM15);
            self.v_and(Xmm::XMM14, va);
        }
        self.commit_v(active_loc, Xmm::XMM14);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.cur_active = active_loc;

        let hdr = self.asm.label();
        if until.is_some() {
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, exit);
            self.asm.bind(hdr);
        } else {
            self.asm.bind(hdr);
            let va = self.read_v(active_loc, Xmm::XMM14);
            self.v_ptest(va, va);
            self.asm.jcc(Cc::E, exit);
        }

        self.loops.push((dst.to_vec(), idx_vec_loc));

        if let Some(u_block) = until {
            self.emit_block(&u_block.body);
            let u_res = u_block.result.0 as usize;
            if self.mask_bools[u_res] {
                self.load_v(Xmm::XMM14, self.vlocs[u_res][0]);
            } else {
                let vu = self.read_v(self.vlocs[u_res][0], Xmm::XMM0);
                self.v_zero(Xmm::XMM14);
                self.v_sub_i(Xmm::XMM14, vu); // stop_mask
            }
            let va = self.read_v(active_loc, Xmm::XMM15);
            self.v_andn(Xmm::XMM14, va); // (~stop_mask) & active
            self.commit_v(active_loc, Xmm::XMM14);
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, exit);
        }

        self.emit_block(&body.body);
        let next_locs = self.vlocs[body.result.0 as usize].clone();

        let any_diff = next_locs.iter().zip(dst).any(|(n, d)| n != d);
        if any_diff {
            let has_cross_alias = dst.len() > 1
                && (0..dst.len()).any(|k| (0..dst.len()).any(|j| j != k && next_locs[j] == dst[k]));
            self.load_v(Xmm::XMM0, active_loc);
            if has_cross_alias {
                for k in 0..dst.len() {
                    self.emit_blend_into_xmm14(next_locs[k], dst[k]);
                    self.v_store_m(
                        Reg::RSP,
                        self.loop_stage_off + (k as i32) * vbytes,
                        Xmm::XMM14,
                    );
                }
                for (k, &d) in dst.iter().enumerate() {
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.loop_stage_off + (k as i32) * vbytes);
                    self.commit_v(d, vd);
                }
            } else {
                for k in 0..dst.len() {
                    if next_locs[k] == dst[k] {
                        continue;
                    }
                    self.emit_blend_into_xmm14(next_locs[k], dst[k]);
                    self.commit_v(dst[k], Xmm::XMM14);
                }
            }
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let va = if any_diff {
                Xmm::XMM0
            } else {
                self.read_v(active_loc, Xmm::XMM0)
            };
            let vr = self.read_v(ran_loc, Xmm::XMM14);
            let vd = Self::dst_v(ran_loc, Xmm::XMM14);
            self.v_mov(vd, vr);
            self.v_sub_i(vd, va); // subtracting -1 adds +1 per active lane!
            self.commit_v(ran_loc, vd);
        }
        self.loops.pop();

        self.asm
            .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
        self.asm.add_ri(false, Reg::RAX, 1);
        self.asm
            .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
        let next_idx_v = if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
            self.v_bcast_r32(vd, Reg::RAX);
            self.commit_v(idx_vec_loc, vd);
            vd
        } else {
            Xmm::XMM14
        };

        if bound.is_some() {
            let limit_loc = self.loop_limit[&id];
            self.load_v(Xmm::XMM15, limit_loc);
            self.v_cmpgt_i(Xmm::XMM15, next_idx_v); // limit > next_idx
            let va = self.read_v(active_loc, Xmm::XMM0);
            self.v_and(Xmm::XMM15, va);
            self.commit_v(active_loc, Xmm::XMM15);
            if until.is_some() {
                self.v_ptest(Xmm::XMM15, Xmm::XMM15);
                self.asm.jcc(Cc::E, exit);
            }
        }
        self.asm.cmp_ri(false, Reg::RAX, count as i32);
        self.asm.jcc(Cc::B, hdr);
        self.asm.bind(exit);

        self.predicated = saved_pred;
        self.cur_active = saved_active;
    }

    fn emit_binary(&mut self, id: ValueId, op: BinaryOp, a: ValueId, b: ValueId, dst: &[VLoc]) {
        let ta = self.types[a.0 as usize];
        let tb = self.types[b.0 as usize];
        let wa = self.vlocs[a.0 as usize].clone();
        let wb = self.vlocs[b.0 as usize].clone();
        let int_like = ta.is_int_kind() || tb.is_int_kind();

        match op {
            BinaryOp::Add if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x| s.v_add_i(d, x));
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.load_v(Xmm::XMM14, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // a
                        self.v_add_i(Xmm::XMM14, Xmm::XMM15); // sum
                        // ovf = ((sum ^ a) & (sum ^ b)) >> 31
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15); // sum ^ b
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
                        self.v_xor(Xmm::XMM15, Xmm::XMM14); // sum ^ a
                        self.v_and(Xmm::XMM15, Xmm::XMM0);
                        self.v_shr_i(Xmm::XMM15, 31);
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
                    }
                }
            }
            BinaryOp::Sub if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x| s.v_sub_i(d, x));
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.load_v(Xmm::XMM14, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // a
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15); // a ^ b
                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15); // diff
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
                        self.v_xor(Xmm::XMM15, Xmm::XMM14); // a ^ diff
                        self.v_and(Xmm::XMM15, Xmm::XMM0);
                        self.v_shr_i(Xmm::XMM15, 31);
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
                    }
                }
            }
            BinaryOp::Mul if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let pow2 = match (sa, sb) {
                            (_, VLoc::Const32(c))
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sa, c.trailing_zeros() as u8))
                            }
                            (VLoc::Const32(c), _)
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sb, c.trailing_zeros() as u8))
                            }
                            _ => None,
                        };
                        if let Some((sv, sh)) = pow2 {
                            self.load_v(Xmm::XMM14, sv);
                            if sh > 0 {
                                self.v_shl_i(Xmm::XMM14, sh);
                            }
                            self.commit_v(d, Xmm::XMM14);
                        } else {
                            self.load_v(Xmm::XMM14, sa);
                            let vb = self.read_v(sb, Xmm::XMM15);
                            self.v_mul_i(Xmm::XMM14, vb);
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.emit_smul_hi_lo_4s(sa, sb); // XMM14=lo, XMM15=hi
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_shr_i(Xmm::XMM0, 31); // sign-ext of lo
                        self.v_cmpeq_i(Xmm::XMM15, Xmm::XMM0); // hi == sign(lo)
                        self.v_all_ones(Xmm::XMM0);
                        self.v_xor(Xmm::XMM15, Xmm::XMM0); // ovf
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
                    }
                }
            }
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let divisor = bits as i32;
                        if divisor == 1 {
                            if op == BinaryOp::Div {
                                let va = self.read_v(sa, Xmm::XMM14);
                                self.commit_v(d, va);
                            } else {
                                let vd = Self::dst_v(d, Xmm::XMM14);
                                self.v_zero(vd);
                                self.commit_v(d, vd);
                            }
                            continue;
                        }
                        if let Some(recipe) = signed_div_magic(divisor) {
                            match recipe {
                                SignedDivMagic::Pow2Pos { shift } => {
                                    self.load_v(Xmm::XMM14, sa);
                                    self.v_mov(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, 31);
                                    self.v_ushr_i(Xmm::XMM15, (32 - shift) as u8);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, shift as u8);
                                    if op == BinaryOp::Rem {
                                        self.v_shl_i(Xmm::XMM15, shift as u8);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                        self.commit_v(d, Xmm::XMM14);
                                    } else {
                                        self.commit_v(d, Xmm::XMM15);
                                    }
                                }
                                SignedDivMagic::Pow2Neg { shift } => {
                                    self.load_v(Xmm::XMM14, sa);
                                    self.v_mov(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, 31);
                                    self.v_ushr_i(Xmm::XMM15, (32 - shift) as u8);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, shift as u8);
                                    if op == BinaryOp::Div {
                                        self.v_zero(Xmm::XMM14);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                    } else {
                                        self.v_shl_i(Xmm::XMM15, shift as u8);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                    }
                                    self.commit_v(d, Xmm::XMM14);
                                }
                                SignedDivMagic::Magic {
                                    multiplier,
                                    shift,
                                    add_dividend,
                                    sub_dividend,
                                } => {
                                    self.emit_smul_hi_lo_4s(sa, VLoc::Const32(multiplier as u32));
                                    // `XMM15 = hi`, `scratch_vec_off = original n`!
                                    if add_dividend {
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    }
                                    if sub_dividend {
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_sub_i(Xmm::XMM15, Xmm::XMM14);
                                    }
                                    if shift > 0 {
                                        self.v_shr_i(Xmm::XMM15, shift as u8);
                                    }
                                    self.v_mov(Xmm::XMM0, Xmm::XMM15);
                                    self.v_ushr_i(Xmm::XMM0, 31);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM0); // q
                                    if op == BinaryOp::Rem {
                                        self.splat_u32(Xmm::XMM0, divisor as u32);
                                        self.v_mul_i(Xmm::XMM15, Xmm::XMM0);
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                        self.commit_v(d, Xmm::XMM14);
                                    } else {
                                        self.commit_v(d, Xmm::XMM15);
                                    }
                                }
                            }
                            continue;
                        }
                    }

                    // Dynamic 32-bit signed division/remainder (guarded against #DE!).
                    self.load_v(Xmm::XMM14, sa);
                    self.load_v(Xmm::XMM15, sb);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);

                    if !safe {
                        // Compute trap mask: `(b == 0) | ((a == MIN) & (b == -1))`.
                        self.splat_u32(Xmm::XMM0, 0x8000_0000);
                        self.v_cmpeq_i(Xmm::XMM0, Xmm::XMM14); // a == MIN
                        self.v_all_ones(Xmm::XMM14); // -1
                        self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15); // b == -1
                        self.v_and(Xmm::XMM0, Xmm::XMM14);
                        self.v_zero(Xmm::XMM14);
                        self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15); // b == 0
                        self.v_or(Xmm::XMM14, Xmm::XMM0); // bad_mask
                        // Replace unsafe divisors with 1 so x86 `IDIV` NEVER raises hardware SIGFPE!
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.splat_u32(Xmm::XMM15, 1);
                        self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.math_c_off);
                        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // safe_b
                        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM14);
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_b_off);
                        self.record_trap_mask(Xmm::XMM15);
                    }

                    if both_uniform {
                        self.asm
                            .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off);
                        self.asm.cdq();
                        self.asm.idiv(false, Reg::RCX);
                        let res = if op == BinaryOp::Div {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.v_bcast_r32(Xmm::XMM0, res);
                    } else if self.avx2 {
                        for lane_i in 0..self.lanes as i32 {
                            self.asm.mov_rm(
                                false,
                                Reg::RAX,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                            );
                            self.asm.mov_rm(
                                false,
                                Reg::RCX,
                                Reg::RSP,
                                self.math_c_off + lane_i * 4,
                            );
                            self.asm.cdq();
                            self.asm.idiv(false, Reg::RCX);
                            let res = if op == BinaryOp::Div {
                                Reg::RAX
                            } else {
                                Reg::RDX
                            };
                            self.asm
                                .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, res);
                        }
                        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_b_off);
                    } else {
                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                        for lane_i in 0..4u8 {
                            self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                            self.asm.pextrd(Reg::RCX, Xmm::XMM15, lane_i);
                            self.asm.cdq();
                            self.asm.idiv(false, Reg::RCX);
                            let res = if op == BinaryOp::Div {
                                Reg::RAX
                            } else {
                                Reg::RDX
                            };
                            self.asm.pinsrd(Xmm::XMM0, res, lane_i);
                        }
                    }
                    self.commit_v(d, Xmm::XMM0);
                }
            }
            BinaryOp::Add => self.zip2(&wa, &wb, dst, |s, d, x| s.v_add_f(d, x)),
            BinaryOp::Sub => self.zip2(&wa, &wb, dst, |s, d, x| s.v_sub_f(d, x)),
            BinaryOp::Mul => self.zip2(&wa, &wb, dst, |s, d, x| s.v_mul_f(d, x)),
            BinaryOp::Div => self.zip2(&wa, &wb, dst, |s, d, x| s.v_div_f(d, x)),
            BinaryOp::Rem => {
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if both_uniform {
                        self.load_v(Xmm::XMM0, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.save_ext_xmms(id.0);
                        self.asm.movaps_rr(Xmm::XMM1, Xmm::XMM15);
                        self.asm
                            .call_abs(crate::entelechy_jit_fmodf as *const () as usize, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                        continue;
                    }
                    let va = self.read_v(sa, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.math_b_off, vb);
                    let (a0, a1) = if self.target.win64 {
                        (Reg::RCX, Reg::RDX)
                    } else {
                        (Reg::RDI, Reg::RSI)
                    };
                    let addr = crate::entelechy_jit_fmod4f as *const () as usize;
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    self.asm.lea(a1, Reg::RSP, self.math_b_off);
                    self.asm.call_abs(addr, Reg::R11);
                    if self.avx2 {
                        self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                        self.asm.lea(a1, Reg::RSP, self.math_b_off + 16);
                        self.asm.call_abs(addr, Reg::R11);
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                if ta.is_int_kind() {
                    match op {
                        BinaryOp::Less => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, va); // b > a
                        }
                        BinaryOp::Greater => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, vb); // a > b
                        }
                        BinaryOp::LessEqual => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, vb); // !(a > b)
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                        _ => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, va); // !(b > a)
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                    }
                } else {
                    match op {
                        BinaryOp::Less => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::LT);
                        }
                        BinaryOp::LessEqual => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::LE);
                        }
                        BinaryOp::Greater => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, va, cmp_ps::LT);
                        }
                        _ => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, va, cmp_ps::LE);
                        }
                    }
                }
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM14, 31);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let float_cmp = ta.is_float_kind();
                if wa.len() == 1 {
                    self.load_v(Xmm::XMM14, wa[0]);
                    let vb = self.read_v(wb[0], Xmm::XMM15);
                    if float_cmp {
                        let pred = if op == BinaryOp::Equal {
                            cmp_ps::EQ
                        } else {
                            cmp_ps::NEQ
                        };
                        self.v_cmp_f(Xmm::XMM14, vb, pred);
                    } else {
                        self.v_cmpeq_i(Xmm::XMM14, vb);
                        if op == BinaryOp::NotEqual {
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                    }
                    if !self.mask_bools[id.0 as usize] {
                        self.v_ushr_i(Xmm::XMM14, 31);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                    return;
                }
                self.v_all_ones(Xmm::XMM0);
                for (&sa, &sb) in wa.iter().zip(&wb) {
                    self.load_v(Xmm::XMM14, sa);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    if float_cmp {
                        self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::EQ);
                    } else {
                        self.v_cmpeq_i(Xmm::XMM14, vb);
                    }
                    self.v_and(Xmm::XMM0, Xmm::XMM14);
                }
                if op == BinaryOp::NotEqual {
                    self.v_all_ones(Xmm::XMM15);
                    self.v_xor(Xmm::XMM0, Xmm::XMM15);
                }
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM0, 31);
                }
                self.commit_v(dst[0], Xmm::XMM0);
            }
            BinaryOp::And | BinaryOp::BitAnd => self.zip2(&wa, &wb, dst, |s, d, x| s.v_and(d, x)),
            BinaryOp::Or | BinaryOp::BitOr => self.zip2(&wa, &wb, dst, |s, d, x| s.v_or(d, x)),
            BinaryOp::BitXor => self.zip2(&wa, &wb, dst, |s, d, x| s.v_xor(d, x)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                let b_uniform = self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let sh = (bits & 31) as u8;
                        self.load_v(Xmm::XMM14, sa);
                        if sh > 0 {
                            match op {
                                BinaryOp::Shl => self.v_shl_i(Xmm::XMM14, sh),
                                BinaryOp::Shr => self.v_shr_i(Xmm::XMM14, sh),
                                _ => self.v_ushr_i(Xmm::XMM14, sh),
                            }
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    if self.avx2 {
                        // AVX2 hardware 8-wide per-lane variable shifts (`VPSLLVD`/`VPSRAVD`/`VPSRLVD`).
                        // Must mask shift counts `& 31` because AVX2 saturates counts >= 32!
                        self.load_v(Xmm::XMM14, sa);
                        let vb = self.read_v(sb, Xmm::XMM15);
                        self.splat_u32(Xmm::XMM0, 31);
                        self.asm.vpand(Xmm::XMM15, vb, Xmm::XMM0);
                        match op {
                            BinaryOp::Shl => self.asm.vpsllvd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                            BinaryOp::Shr => self.asm.vpsravd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                            _ => self.asm.vpsrlvd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    if b_uniform {
                        self.load_v(Xmm::XMM14, sa);
                        let vb = self.read_v(sb, Xmm::XMM15);
                        self.asm.movd_r_xmm(Reg::RAX, vb);
                        self.asm.and_ri(false, Reg::RAX, 31);
                        self.asm.movd_xmm_r(Xmm::XMM0, Reg::RAX);
                        match op {
                            BinaryOp::Shl => self.asm.pslld_x(Xmm::XMM14, Xmm::XMM0),
                            BinaryOp::Shr => self.asm.psrad_x(Xmm::XMM14, Xmm::XMM0),
                            _ => self.asm.psrld_x(Xmm::XMM14, Xmm::XMM0),
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    // General divergent per-lane shift on baseline SSE4.1.
                    let va = self.read_v(sa, Xmm::XMM14);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, va, lane_i);
                        self.asm.pextrd(Reg::RCX, vb, lane_i);
                        match op {
                            BinaryOp::Shl => self.asm.shl_cl(false, Reg::RAX),
                            BinaryOp::Shr => self.asm.sar_cl(false, Reg::RAX),
                            _ => self.asm.shr_cl(false, Reg::RAX),
                        }
                        self.asm.pinsrd(Xmm::XMM0, Reg::RAX, lane_i);
                    }
                    self.commit_v(d, Xmm::XMM0);
                }
            }
        }
    }

    fn emit_intrinsic(
        &mut self,
        id: ValueId,
        intrinsic: Intrinsic,
        args: &[ValueId],
        dst: &[VLoc],
    ) {
        let w: Vec<Vec<VLoc>> = args
            .iter()
            .map(|a| self.vlocs[a.0 as usize].clone())
            .collect();
        let is_int0 = self.types[args[0].0 as usize].is_int_kind();

        match intrinsic {
            Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Round
            | Intrinsic::Trunc
            | Intrinsic::Sqrt => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    match intrinsic {
                        Intrinsic::Floor => self.v_round_f(vd, va, round_mode::FLOOR),
                        Intrinsic::Ceil => self.v_round_f(vd, va, round_mode::CEIL),
                        Intrinsic::Round => self.v_round_f(vd, va, round_mode::NEAREST),
                        Intrinsic::Trunc => self.v_round_f(vd, va, round_mode::TRUNC),
                        _ => self.v_sqrt_f(vd, va),
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Fract => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.v_round_f(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
                    self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Abs if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_abs_i(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.splat_u32(Xmm::XMM15, 0x7FFF_FFFF);
                    self.v_and_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Sign if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM15);
                    self.v_zero(Xmm::XMM14);
                    self.v_cmpgt_i(Xmm::XMM14, va); // 0 > a (-1 if neg)
                    self.v_mov(Xmm::XMM0, va);
                    self.v_zero(Xmm::XMM15);
                    self.v_cmpgt_i(Xmm::XMM0, Xmm::XMM15); // a > 0 (-1 if pos)
                    self.v_sub_i(Xmm::XMM14, Xmm::XMM0); // (-1 if neg) - (-1 if pos)
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Sign => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.v_zero(Xmm::XMM15);
                    // XMM0 = (a < 0.0)
                    self.v_mov(Xmm::XMM0, Xmm::XMM14);
                    self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT);
                    self.splat_u32(Xmm::XMM14, (-1.0f32).to_bits());
                    self.v_blendv(Xmm::XMM15, Xmm::XMM14); // -1.0 if < 0 else 0.0
                    // XMM0 = (0.0 < a) = (a > 0.0)
                    self.v_zero(Xmm::XMM0);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                    self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LT);
                    self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                    self.v_blendv(Xmm::XMM15, Xmm::XMM14);
                    self.commit_v(d, Xmm::XMM15);
                }
            }
            Intrinsic::Fma => {
                if self.target.features.fma {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        let sc = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                        let vb = self.read_v(sb, Xmm::XMM15);
                        let vc = self.read_v(sc, Xmm::XMM0);
                        let vd = match d {
                            VLoc::Reg(r) if r != vb && r != vc => r,
                            _ => Xmm::XMM14,
                        };
                        self.load_v(vd, sa);
                        self.v_fmadd213_f(vd, vb, vc);
                        self.commit_v(d, vd);
                    }
                } else {
                    let addr = crate::entelechy_jit_fmaf as *const () as usize;
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        let sc = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                        let va = self.read_v(sa, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_a_off, va);
                        let vb = self.read_v(sb, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_b_off, vb);
                        let vc = self.read_v(sc, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_c_off, vc);
                        self.save_ext_xmms(id.0);
                        for lane_i in 0..self.lanes as i32 {
                            let off = lane_i * 4;
                            self.asm
                                .movss_rm(Xmm::XMM0, Reg::RSP, self.math_a_off + off);
                            self.asm
                                .movss_rm(Xmm::XMM1, Reg::RSP, self.math_b_off + off);
                            self.asm
                                .movss_rm(Xmm::XMM2, Reg::RSP, self.math_c_off + off);
                            self.asm.call_abs(addr, Reg::R11);
                            self.asm
                                .movss_mr(Reg::RSP, self.math_a_off + off, Xmm::XMM0);
                        }
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_load_m(vd, Reg::RSP, self.math_a_off);
                        self.commit_v(d, vd);
                    }
                }
            }
            Intrinsic::AddWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_add_i(d, x)),
            Intrinsic::SubWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_sub_i(d, x)),
            Intrinsic::MulWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_mul_i(d, x)),
            Intrinsic::Popcount => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.popcnt(false, Reg::RAX, Reg::RAX);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.popcnt(false, Reg::RAX, Reg::RAX);
                        self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Clz => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_imm32(Reg::RDX, 32);
                        self.asm.bsr(false, Reg::RCX, Reg::RAX);
                        self.asm.xor_ri(false, Reg::RCX, 31);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RDX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.mov_imm32(Reg::RDX, 32);
                        self.asm.bsr(false, Reg::RCX, Reg::RAX);
                        self.asm.xor_ri(false, Reg::RCX, 31);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                        self.asm.pinsrd(Xmm::XMM14, Reg::RDX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Ctz => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                let has_bmi1 = self.target.features.bmi1;
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        if has_bmi1 {
                            self.asm.tzcnt(false, Reg::RAX, Reg::RAX);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.math_b_off + lane_i * 4,
                                Reg::RAX,
                            );
                        } else {
                            self.asm.mov_imm32(Reg::RDX, 32);
                            self.asm.bsf(false, Reg::RCX, Reg::RAX);
                            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                            self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.math_b_off + lane_i * 4,
                                Reg::RDX,
                            );
                        }
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        if has_bmi1 {
                            self.asm.tzcnt(false, Reg::RAX, Reg::RAX);
                            self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                        } else {
                            self.asm.mov_imm32(Reg::RDX, 32);
                            self.asm.bsf(false, Reg::RCX, Reg::RAX);
                            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                            self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                            self.asm.pinsrd(Xmm::XMM14, Reg::RDX, lane_i);
                        }
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                if self.avx2 {
                    let va = self.read_v(w[0][0], Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    let vb = self.read_v(w[1][0], Xmm::XMM0);
                    self.v_store_m(Reg::RSP, self.math_c_off, vb);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off + lane_i * 4);
                        if intrinsic == Intrinsic::Rotl {
                            self.asm.rol_cl(false, Reg::RAX);
                        } else {
                            self.asm.ror_cl(false, Reg::RAX);
                        }
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.load_v(Xmm::XMM15, w[0][0]);
                    self.load_v(Xmm::XMM0, w[1][0]);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.pextrd(Reg::RCX, Xmm::XMM0, lane_i);
                        if intrinsic == Intrinsic::Rotl {
                            self.asm.rol_cl(false, Reg::RAX);
                        } else {
                            self.asm.ror_cl(false, Reg::RAX);
                        }
                        self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Mulhi => {
                self.emit_smul_hi_lo_4s(w[0][0], w[1][0]);
                self.commit_v(dst[0], Xmm::XMM15);
            }
            Intrinsic::Umulhi => {
                self.load_v(Xmm::XMM14, w[0][0]);
                self.load_v(Xmm::XMM15, w[1][0]);
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);
                self.v_muludq(Xmm::XMM14, Xmm::XMM15); // even lanes [lo, hi]
                self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
                self.v_pshufd_inlane(Xmm::XMM0, Xmm::XMM0, 0xF5);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xF5);
                self.v_muludq(Xmm::XMM0, Xmm::XMM15); // odd lanes [lo, hi]
                self.v_shufps_inlane(Xmm::XMM14, Xmm::XMM0, 0xDD);
                self.v_pshufd_inlane(Xmm::XMM14, Xmm::XMM14, 0xD8);
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                self.load_v(Xmm::XMM14, w[0][0]);
                self.load_v(Xmm::XMM15, w[1][0]);
                // Mask `b == 0` lanes to `1` so x86 `DIV` never raises hardware `#DE`!
                self.v_zero(Xmm::XMM0);
                self.v_cmpeq_i(Xmm::XMM0, Xmm::XMM15); // b == 0
                if !safe {
                    self.v_mov(Xmm::XMM14, Xmm::XMM0);
                    self.record_trap_mask(Xmm::XMM14);
                    self.load_v(Xmm::XMM14, w[0][0]);
                }
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.splat_u32(Xmm::XMM14, 1);
                self.v_blendv(Xmm::XMM15, Xmm::XMM14); // safe divisor in XMM15
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off + lane_i * 4);
                        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                        self.asm.div(false, Reg::RCX);
                        let res = if intrinsic == Intrinsic::Udiv {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, res);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM0);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.pextrd(Reg::RCX, Xmm::XMM15, lane_i);
                        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                        self.asm.div(false, Reg::RCX);
                        let res = if intrinsic == Intrinsic::Udiv {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.asm.pinsrd(Xmm::XMM0, res, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM0);
                }
            }
            Intrinsic::Ult => {
                self.splat_u32(Xmm::XMM0, 0x8000_0000);
                self.load_v(Xmm::XMM14, w[1][0]); // b
                self.load_v(Xmm::XMM15, w[0][0]); // a
                self.v_xor(Xmm::XMM14, Xmm::XMM0);
                self.v_xor(Xmm::XMM15, Xmm::XMM0);
                self.v_cmpgt_i(Xmm::XMM14, Xmm::XMM15); // b >_u a
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM14, 31);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Intrinsic::Min if is_int0 => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_min_si(d, x)),
            Intrinsic::Max if is_int0 => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_max_si(d, x)),
            Intrinsic::Min => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.emit_fminmax_4s(false, sa, sb);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Max => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.emit_fminmax_4s(true, sa, sb);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Clamp if is_int0 => {
                for (k, &d) in dst.iter().enumerate() {
                    let sv = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let slo = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let shi = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM14, sv);
                    let vlo = self.read_v(slo, Xmm::XMM15);
                    self.v_max_si(Xmm::XMM14, vlo);
                    let vhi = self.read_v(shi, Xmm::XMM15);
                    self.v_min_si(Xmm::XMM14, vhi);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Clamp => {
                for (k, &d) in dst.iter().enumerate() {
                    let sv = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let slo = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let shi = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.emit_fminmax_4s(true, sv, slo);
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(false, VLoc::Stack(self.math_b_off), shi);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Mix => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let st = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM14, sa);
                    self.load_v(Xmm::XMM15, sb);
                    let vt = self.read_v(st, Xmm::XMM0);
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM14);
                    self.v_mul_f(Xmm::XMM15, vt);
                    self.v_add_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Step => {
                for (k, &d) in dst.iter().enumerate() {
                    let sedge = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sx = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.load_v(Xmm::XMM0, sedge);
                    let vx = self.read_v(sx, Xmm::XMM15);
                    self.v_cmp_f(Xmm::XMM0, vx, cmp_ps::LE); // edge <= x (false for NaN)
                    self.v_zero(Xmm::XMM14);
                    self.splat_u32(Xmm::XMM15, 1.0f32.to_bits());
                    self.v_blendv(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Smoothstep => {
                for (k, &d) in dst.iter().enumerate() {
                    let slo = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let shi = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let sx = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM0, slo);
                    self.load_v(Xmm::XMM15, shi);
                    self.load_v(Xmm::XMM14, sx);
                    self.v_sub_f(Xmm::XMM14, Xmm::XMM0);
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM0);
                    self.v_div_f(Xmm::XMM14, Xmm::XMM15); // t
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(true, VLoc::Stack(self.math_b_off), VLoc::Const32(0));
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(
                        false,
                        VLoc::Stack(self.math_b_off),
                        VLoc::Const32(1.0f32.to_bits()),
                    );
                    // XMM14 = t clamped; compute t * t * (3.0 - 2.0 * t).
                    self.v_mov(Xmm::XMM0, Xmm::XMM14);
                    self.v_mul_f(Xmm::XMM0, Xmm::XMM14); // t*t
                    self.splat_u32(Xmm::XMM15, 2.0f32.to_bits());
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15); // 2*t
                    self.splat_u32(Xmm::XMM15, 3.0f32.to_bits());
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM14); // 3 - 2*t
                    self.v_mul_f(Xmm::XMM0, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM0);
                }
            }
            Intrinsic::ToFloat => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    if matches!(
                        self.types[args[0].0 as usize].scalar(),
                        Some(Type::Int | Type::Bool)
                    ) {
                        self.v_cvtdq2ps(vd, va);
                    } else {
                        self.v_mov(vd, va);
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::ToInt => {
                let from_float = self.types[args[0].0 as usize].is_float_kind();
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    if from_float {
                        self.load_v(Xmm::XMM14, s);
                        self.emit_fcvtzs_4s();
                        self.commit_v(d, Xmm::XMM14);
                    } else {
                        let va = self.read_v(s, Xmm::XMM14);
                        self.commit_v(d, va);
                    }
                }
            }
            Intrinsic::Bits | Intrinsic::FromBits | Intrinsic::StopGrad => {
                self.copy_vlocs_parallel(dst, &w[0]);
            }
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
                if self.uniform[args[0].0 as usize] {
                    let addr = unary1_addr(intrinsic);
                    for (&d, &s) in dst.iter().zip(&w[0]) {
                        self.load_v(Xmm::XMM0, s);
                        self.save_ext_xmms(id.0);
                        self.asm.call_abs(addr, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = unary4_addr(intrinsic);
                let a0 = if self.target.win64 {
                    Reg::RCX
                } else {
                    Reg::RDI
                };
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    self.asm.call_abs(addr, Reg::R11);
                    if self.avx2 {
                        self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                        self.asm.call_abs(addr, Reg::R11);
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let both_uniform =
                    self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                if both_uniform {
                    let addr = if intrinsic == Intrinsic::Pow {
                        crate::entelechy_jit_powf as *const () as usize
                    } else {
                        crate::entelechy_jit_atan2f as *const () as usize
                    };
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        self.load_v(Xmm::XMM0, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.save_ext_xmms(id.0);
                        self.asm.movaps_rr(Xmm::XMM1, Xmm::XMM15);
                        self.asm.call_abs(addr, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = if intrinsic == Intrinsic::Pow {
                    crate::entelechy_jit_pow4f as *const () as usize
                } else {
                    crate::entelechy_jit_atan2_4f as *const () as usize
                };
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let va = self.read_v(sa, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.math_b_off, vb);
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    self.asm.lea(a1, Reg::RSP, self.math_b_off);
                    self.asm.call_abs(addr, Reg::R11);
                    if self.avx2 {
                        self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                        self.asm.lea(a1, Reg::RSP, self.math_b_off + 16);
                        self.asm.call_abs(addr, Reg::R11);
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            _ => unreachable!("ineligible intrinsic"),
        }
    }

    fn emit_sample(&mut self, input: u32, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let elem_bytes = (port_words * enc.bytes()) as u32;

        let fast_word =
            enc == Encoding::Word && dst.len() == port_words && matches!(dst.len(), 1 | 2 | 4);
        let fast_narrow = self.avx2 && enc != Encoding::Word && port_words == 1 && dst.len() == 1;
        if fast_word || fast_narrow {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.lea(Reg::RAX, Reg::RBX, (self.lanes - 1) as i32);
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.last_x_off);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.jcc(Cc::A, slow_lbl);

            self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.row_off);
            self.asm.add_rr(false, Reg::RAX, Reg::RBX);
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            if fast_word {
                self.emit_ld_n(Reg::RDX, dst);
            } else {
                self.emit_ld_narrow_8(Reg::RDX, enc, dst[0]);
            }
            self.asm.jmp(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_sample_indices(v);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }

        self.compute_sample_indices(v);
        self.gather_4_elements(input, v, enc, 0, false, dst);
    }

    /// AVX2 8-wide hardware widening load for contiguous narrow 1-word ports.
    fn emit_ld_narrow_8(&mut self, ptr_reg: Reg, enc: Encoding, dst0: VLoc) {
        debug_assert!(self.avx2);
        match enc {
            Encoding::U8 | Encoding::Unorm8 => {
                self.asm.vpmovzxbd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::I8 | Encoding::Snorm8 => {
                self.asm.vpmovsxbd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::U16 | Encoding::Unorm16 => {
                self.asm.vpmovzxwd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::I16 => {
                self.asm.vpmovsxwd_256(Xmm::XMM14, ptr_reg, 0);
            }
            _ => unreachable!("narrow load only"),
        }
        self.decode_narrow_4s(enc);
        self.commit_v(dst0, Xmm::XMM14);
    }

    /// `base_reg += u64(idx_reg) * elem_bytes`. Clobbers `idx_reg` and `RCX`.
    fn emit_index_ptr(&mut self, base_reg: Reg, idx_reg: Reg, v: SimdView, elem_bytes: u32) {
        self.asm.mov_rr(false, idx_reg, idx_reg);
        if elem_bytes.is_power_of_two() && elem_bytes <= 8 {
            self.asm.lea_sib(
                base_reg,
                base_reg,
                idx_reg,
                elem_bytes.trailing_zeros() as u8,
                0,
            );
        } else if elem_bytes == 16 {
            self.asm.shl_ri(true, idx_reg, 4);
            self.asm.add_rr(true, base_reg, idx_reg);
        } else {
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.element_off);
            self.asm.imul_rr(true, idx_reg, Reg::RCX);
            self.asm.add_rr(true, base_reg, idx_reg);
        }
    }

    /// De-interleaving SIMD loads for contiguous 1-, 2-, or 4-word elements (`8-wide AVX2` or `4-wide SSE4.1`).
    fn emit_ld_n(&mut self, ptr_reg: Reg, dst: &[VLoc]) {
        if self.avx2 {
            match dst.len() {
                1 => {
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.asm.vmovdqu_rm(d0, ptr_reg, 0);
                    self.commit_v(dst[0], d0);
                }
                2 => {
                    // Load 8 Vec2s = 64B -> X=[x0..x7], Y=[y0..y7] with ZERO stack spills!
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 0); // [x0,y0,x1,y1 | x2,y2,x3,y3]
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 32); // [x4,y4,x5,y5 | x6,y6,x7,y7]
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15, 0x88);
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15, 0xDD);
                    self.commit_v(dst[0], Xmm::XMM14);
                    self.commit_v(dst[1], Xmm::XMM0);
                }
                4 => {
                    // 8-wide Vec4 (128B) AoS -> SoA transpose using 3 YMMs + 2 temp slots.
                    // Pair (p0, p2) -> A=[px0|px4], B=[px1|px5] -> t0, t2
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 0);
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 64);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vunpcklps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15); // t0
                    self.asm.vunpckhps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15); // t2
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.asm.vmovdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                    // Pair (p1, p3) -> C=[px2|px6], D=[px3|px7] -> t1, t3
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 32);
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 96);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vunpcklps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15); // t1
                    self.asm.vunpckhps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15); // t3

                    self.asm
                        .vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM14, 0x44); // X
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM14, 0xEE); // Y
                    self.commit_v(dst[0], Xmm::XMM0);
                    self.commit_v(dst[1], Xmm::XMM14);

                    self.asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                    self.asm
                        .vmovdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM14, 0x44); // Z
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM14, 0xEE); // W
                    self.commit_v(dst[2], Xmm::XMM0);
                    self.commit_v(dst[3], Xmm::XMM14);
                }
                _ => unreachable!(),
            }
            return;
        }
        match dst.len() {
            1 => {
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.asm.movups_rm(d0, ptr_reg, 0);
                self.commit_v(dst[0], d0);
            }
            2 => {
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 0); // [x0, y0, x1, y1]
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 16); // [x2, y2, x3, y3]
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.shufps(Xmm::XMM14, Xmm::XMM15, 0x88); // [x0, x1, x2, x3]
                self.asm.shufps(Xmm::XMM0, Xmm::XMM15, 0xDD); // [y0, y1, y2, y3]
                self.commit_v(dst[0], Xmm::XMM14);
                self.commit_v(dst[1], Xmm::XMM0);
            }
            4 => {
                // 4×4 SSE matrix transpose using 3 scratch XMMs + 2 temp stack slots.
                // Load r0, r1 -> t0 = unpcklps(r0, r1), t2 = unpckhps(r0, r1)
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 0);
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 16);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t0
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t2
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.asm.movdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                // Load r2, r3 -> t1 = unpcklps(r2, r3), t3 = unpckhps(r2, r3)
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 32);
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 48);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t1
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t3

                // out0 = movlhps(t0, t1), out1 = movhlps(t1, t0)
                self.asm
                    .movdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // out0
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // out1
                self.commit_v(dst[0], Xmm::XMM0);
                self.commit_v(dst[1], Xmm::XMM14);

                // out2 = movlhps(t2, t3), out3 = movhlps(t3, t2)
                self.asm.movdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                self.asm
                    .movdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // out2
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // out3
                self.commit_v(dst[2], Xmm::XMM0);
                self.commit_v(dst[3], Xmm::XMM14);
            }
            _ => unreachable!(),
        }
    }

    /// Interleaving SIMD stores (`ST1`, `ST2`, `ST4`, or general scalar scatter).
    fn emit_st_n(&mut self, ptr_reg: Reg, out_locs: &[VLoc]) {
        if self.avx2 {
            match out_locs.len() {
                0 => {}
                1 => {
                    let v0 = self.read_v(out_locs[0], Xmm::XMM14);
                    self.asm.vmovdqu_mr(ptr_reg, 0, v0);
                }
                2 => {
                    self.load_v(Xmm::XMM14, out_locs[0]);
                    self.load_v(Xmm::XMM15, out_locs[1]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15);
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM0, Xmm::XMM14, 0x20);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM0, Xmm::XMM14, 0x31);
                    self.asm.vmovdqu_mr(ptr_reg, 0, Xmm::XMM15);
                    self.asm.vmovdqu_mr(ptr_reg, 32, Xmm::XMM0);
                }
                4 => {
                    // 8-wide SoA -> 8 contiguous RGBA pixels (128B)!
                    self.load_v(Xmm::XMM14, out_locs[0]);
                    self.load_v(Xmm::XMM15, out_locs[1]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15); // t0
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15); // t2
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0);
                    self.asm.vmovdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM14);

                    self.load_v(Xmm::XMM14, out_locs[2]);
                    self.load_v(Xmm::XMM15, out_locs[3]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15); // t1
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15); // t3

                    self.asm
                        .vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save t3
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM0, 0x44); // r0=[px0|px4]
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM0, 0xEE); // r1=[px1|px5]
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x20); // [px0|px1]
                    self.asm.vmovdqu_mr(ptr_reg, 0, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x31); // [px4|px5]
                    self.asm.vmovdqu_mr(ptr_reg, 64, Xmm::XMM15);

                    self.asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                    self.asm
                        .vmovdqu_rm(Xmm::XMM0, Reg::RSP, self.scratch_vec_off); // t3
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM0, 0x44); // r2=[px2|px6]
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM0, 0xEE); // r3=[px3|px7]
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x20); // [px2|px3]
                    self.asm.vmovdqu_mr(ptr_reg, 32, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x31); // [px6|px7]
                    self.asm.vmovdqu_mr(ptr_reg, 96, Xmm::XMM15);
                }
                out_words => {
                    let elem_stride = (out_words * 4) as i32;
                    for (k, &loc) in out_locs.iter().enumerate() {
                        let vk = self.read_v(loc, Xmm::XMM14);
                        self.asm.vmovdqu_mr(Reg::RSP, self.scratch_vec_off, vk);
                        for lane_i in 0..8i32 {
                            self.asm.mov_rm(
                                false,
                                Reg::RAX,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                            );
                            self.asm.mov_mr(
                                false,
                                ptr_reg,
                                lane_i * elem_stride + (k * 4) as i32,
                                Reg::RAX,
                            );
                        }
                    }
                }
            }
            return;
        }
        match out_locs.len() {
            0 => {}
            1 => {
                let v0 = self.read_v(out_locs[0], Xmm::XMM14);
                self.asm.movups_mr(ptr_reg, 0, v0);
            }
            2 => {
                self.load_v(Xmm::XMM14, out_locs[0]);
                self.load_v(Xmm::XMM15, out_locs[1]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // [x0, y0, x1, y1]
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // [x2, y2, x3, y3]
                self.asm.movups_mr(ptr_reg, 0, Xmm::XMM14);
                self.asm.movups_mr(ptr_reg, 16, Xmm::XMM0);
            }
            4 => {
                // 4×4 transpose `[xs, ys, zs, ws]` -> 4 contiguous RGBA pixels!
                self.load_v(Xmm::XMM14, out_locs[0]);
                self.load_v(Xmm::XMM15, out_locs[1]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t0
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t2
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.asm.movdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                self.load_v(Xmm::XMM14, out_locs[2]);
                self.load_v(Xmm::XMM15, out_locs[3]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t1
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t3

                self.asm
                    .movdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // px0
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // px1
                self.asm.movups_mr(ptr_reg, 0, Xmm::XMM0);
                self.asm.movups_mr(ptr_reg, 16, Xmm::XMM14);

                self.asm.movdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                self.asm
                    .movdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // px2
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // px3
                self.asm.movups_mr(ptr_reg, 32, Xmm::XMM0);
                self.asm.movups_mr(ptr_reg, 48, Xmm::XMM14);
            }
            out_words => {
                let elem_stride = (out_words * 4) as i32;
                for (k, &loc) in out_locs.iter().enumerate() {
                    let vk = self.read_v(loc, Xmm::XMM14);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, vk, lane_i);
                        self.asm.mov_mr(
                            false,
                            ptr_reg,
                            (lane_i as i32) * elem_stride + (k * 4) as i32,
                            Reg::RAX,
                        );
                    }
                }
            }
        }
    }

    fn compute_sample_indices(&mut self, v: SimdView) {
        self.v_load_m(Xmm::XMM14, Reg::RSP, self.x_vec_off);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.last_x_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.row_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_add_i(Xmm::XMM14, Xmm::XMM15);
    }

    fn compute_at_indices(&mut self, id: ValueId, v: SimdView, address: ValueId) {
        let addr_ty = self.types[address.0 as usize];
        let addr = self.vlocs[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                self.load_v(Xmm::XMM14, addr[0]);
                if self.predicated || !self.safety.in_bounds_rows_at.contains(&id) {
                    self.v_zero(Xmm::XMM15);
                    self.v_max_si(Xmm::XMM14, Xmm::XMM15);
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.count_off);
                    self.asm.sub_ri(false, Reg::RAX, 1);
                    self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                    self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
                }
            }
            Type::Vec2 | Type::Vec3 => {
                self.load_v(Xmm::XMM14, addr[0]);
                self.emit_clamp_floor_u32_4s(v.last_x_off);
                self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14); // cx

                self.load_v(Xmm::XMM14, addr[1]);
                self.emit_clamp_floor_u32_4s(v.last_y_off); // cy
                if addr_ty == Type::Vec3 {
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM14); // save cy
                    self.load_v(Xmm::XMM14, addr[2]);
                    self.emit_clamp_floor_u32_4s(v.last_z_off); // cz
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.height_off);
                    self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                    self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                    self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_b_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
            }
            _ => unreachable!(),
        }
    }

    fn emit_subscript(&mut self, array: ValueId, index: ValueId, dst: &[VLoc]) {
        let count = match self.types[array.0 as usize] {
            Type::Struct(si) => self.module.structs[si as usize].fields.len(),
            other => other
                .order()
                .or(other.lanes().map(|(n, _)| n))
                .map_or(1, usize::from),
        };
        let elem_lanes = dst.len();
        if count == 0 || elem_lanes == 0 {
            return;
        }
        let vbytes = self.vbytes;
        let arr_locs = self.vlocs[array.0 as usize].clone();
        let idx_loc = self.vlocs[index.0 as usize][0];

        // 1. Compile-time constant index: zero memory traffic!
        if let VLoc::Const32(bits) = idx_loc {
            let clamped = (bits as i32).clamp(0, (count - 1) as i32) as usize;
            let start = clamped * elem_lanes;
            self.copy_vlocs_parallel(dst, &arr_locs[start..start + elem_lanes]);
            return;
        }

        // 2. Compile-time constant array: RIP-relative rodata table (0 stack bytes)!
        if let Some(&lbl) = self.const_array_labels.get(&array.0) {
            let elem_bytes = (elem_lanes * 4) as i32;
            self.asm.lea_rip(Reg::R8, lbl);
            if self.uniform[index.0 as usize] {
                let vi = self.read_v(idx_loc, Xmm::XMM14);
                self.v_extract_lane0(Reg::RAX, vi);
                self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                self.asm.mov_imm32(Reg::RCX, (count - 1) as u32);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
                self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                self.asm.add_rr(true, Reg::R8, Reg::RAX);
                for (k, &d) in dst.iter().enumerate() {
                    self.asm.mov_rm(false, Reg::RAX, Reg::R8, (k * 4) as i32);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(d, vd);
                }
            } else {
                self.load_v(Xmm::XMM14, idx_loc);
                self.v_zero(Xmm::XMM15);
                self.v_max_si(Xmm::XMM14, Xmm::XMM15);
                self.splat_u32(Xmm::XMM15, (count - 1) as u32);
                self.v_min_si(Xmm::XMM14, Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                        self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                        self.asm.mov_mr(
                            true,
                            Reg::RSP,
                            self.gather_ptrs_off + lane_i * 8,
                            Reg::RDX,
                        );
                    }
                    for (k, &d) in dst.iter().enumerate() {
                        for lane_i in 0..self.lanes as i32 {
                            self.asm.mov_rm(
                                true,
                                Reg::RDX,
                                Reg::RSP,
                                self.gather_ptrs_off + lane_i * 8,
                            );
                            self.asm.mov_rm(false, Reg::RCX, Reg::RDX, (k * 4) as i32);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                                Reg::RCX,
                            );
                        }
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_load_m(vd, Reg::RSP, self.scratch_vec_off);
                        self.commit_v(d, vd);
                    }
                } else {
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                        self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                        for (k, &d) in dst.iter().enumerate() {
                            self.asm.mov_rm(false, Reg::RCX, Reg::RDX, (k * 4) as i32);
                            match d {
                                VLoc::Reg(r) => self.asm.pinsrd(r, Reg::RCX, lane_i),
                                VLoc::Stack(off) => {
                                    self.asm.mov_mr(
                                        false,
                                        Reg::RSP,
                                        off + (lane_i as i32) * 4,
                                        Reg::RCX,
                                    );
                                }
                                VLoc::Const32(_) => unreachable!(),
                            }
                        }
                    }
                }
            }
            return;
        }

        // 3. Dynamic array: materialize contiguously into `subscript_slot_off`, then index.
        let base = self.subscript_slot_off;
        for (j, &loc) in arr_locs.iter().enumerate() {
            let vr = self.read_v(loc, Xmm::XMM14);
            self.v_store_m(Reg::RSP, base + (j as i32) * vbytes, vr);
        }
        let elem_stride = (elem_lanes as i32) * vbytes;
        self.asm.lea(Reg::R8, Reg::RSP, base);
        if self.uniform[index.0 as usize] {
            let vi = self.read_v(idx_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vi);
            self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
            self.asm.mov_imm32(Reg::RCX, (count - 1) as u32);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
            self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
            self.asm.add_rr(true, Reg::R8, Reg::RAX);
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::R8, (k as i32) * vbytes);
                self.commit_v(d, vd);
            }
        } else {
            self.load_v(Xmm::XMM14, idx_loc);
            self.v_zero(Xmm::XMM15);
            self.v_max_si(Xmm::XMM14, Xmm::XMM15);
            self.splat_u32(Xmm::XMM15, (count - 1) as u32);
            self.v_min_si(Xmm::XMM14, Xmm::XMM15);
            if self.avx2 {
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                for lane_i in 0..self.lanes as i32 {
                    self.asm
                        .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off + lane_i * 4);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
                    self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                    self.asm
                        .mov_mr(true, Reg::RSP, self.gather_ptrs_off + lane_i * 8, Reg::RDX);
                }
                for (k, &d) in dst.iter().enumerate() {
                    for lane_i in 0..self.lanes as i32 {
                        let lane_byte = lane_i * 4;
                        self.asm.mov_rm(
                            true,
                            Reg::RDX,
                            Reg::RSP,
                            self.gather_ptrs_off + lane_i * 8,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RDX, (k as i32) * vbytes + lane_byte);
                        self.asm.mov_mr(
                            false,
                            Reg::RSP,
                            self.scratch_vec_off + lane_byte,
                            Reg::RCX,
                        );
                    }
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.scratch_vec_off);
                    self.commit_v(d, vd);
                }
            } else {
                for lane_i in 0..4u8 {
                    self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
                    self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                    let lane_byte = (lane_i as i32) * 4;
                    for (k, &d) in dst.iter().enumerate() {
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RDX, (k as i32) * 16 + lane_byte);
                        match d {
                            VLoc::Reg(r) => self.asm.pinsrd(r, Reg::RCX, lane_i),
                            VLoc::Stack(off) => {
                                self.asm.mov_mr(false, Reg::RSP, off + lane_byte, Reg::RCX);
                            }
                            VLoc::Const32(_) => unreachable!(),
                        }
                    }
                }
            }
        }
    }

    fn emit_at(&mut self, id: ValueId, input: u32, address: ValueId, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        // Zero-gather 2D affine stencil fast path (`at(src, coord() + vec2(dx, dy))`):
        // single unsigned bounds check + direct SIMD transpose `LD1/LD2/LD4`!
        if self.is_entry
            && enc == Encoding::Word
            && self.types[address.0 as usize] == Type::Vec2
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4)
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
        {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.mov_rr(false, Reg::RAX, Reg::RBX);
            if dx != 0 {
                self.asm.add_ri(false, Reg::RAX, dx);
            }
            self.asm
                .mov_rm(false, Reg::RCX, Reg::RSP, v.stencil_excl_off);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.jcc(Cc::Ae, slow_lbl);

            if dy == 0 {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.row_off);
            } else {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, self.y_vec_off);
                self.asm.add_ri(false, Reg::RCX, dy);
                self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                self.asm.test_rr(false, Reg::RCX, Reg::RCX);
                self.asm.cmov(false, Cc::S, Reg::RCX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, v.last_y_off);
                self.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
                self.asm.cmov(false, Cc::A, Reg::RCX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, v.width_off);
                self.asm.imul_rr(false, Reg::RCX, Reg::RDX);
            }
            self.asm.add_rr(false, Reg::RAX, Reg::RCX);
            let elem_bytes = (port_words * 4) as u32;
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            self.emit_ld_n(Reg::RDX, dst);
            self.asm.jmp(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_at_indices(id, v, address);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }
        if self.uniform[address.0 as usize] && self.types[address.0 as usize] == Type::Int {
            let in_bounds = !self.predicated && self.safety.in_bounds_rows_at.contains(&id);
            let addr_loc = self.vlocs[address.0 as usize][0];
            match addr_loc {
                VLoc::Const32(bits) => {
                    self.asm.mov_imm32(Reg::RAX, (bits as i32).max(0) as u32);
                }
                _ => {
                    let va = self.read_v(addr_loc, Xmm::XMM14);
                    self.v_extract_lane0(Reg::RAX, va);
                    if !in_bounds {
                        self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                    }
                }
            }
            if !in_bounds {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.count_off);
                self.asm.sub_ri(false, Reg::RCX, 1);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
            }

            let port_words = self.module.manifest.inputs[input as usize]
                .ty
                .schema
                .value_words();
            let elem_bytes = (port_words * enc.bytes()) as u32;
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = (k as i32) * unit;
                match enc {
                    Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => {
                        self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::I8 | Encoding::Snorm8 => {
                        self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::U16 | Encoding::Unorm16 => {
                        self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                self.v_bcast_r32(Xmm::XMM14, Reg::RAX);
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
            return;
        }
        self.compute_at_indices(id, v, address);
        self.gather_4_elements(input, v, enc, 0, true, dst);
    }

    fn emit_part(
        &mut self,
        id: ValueId,
        input: u32,
        at: Option<ValueId>,
        path: &[Step],
        dst: &[VLoc],
    ) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let elem_ty = self.module.manifest.inputs[input as usize].element();
        let part = entelechy_ir::part_layout(&self.module.structs, elem_ty, path)
            .expect("validated part path");
        debug_assert!(part.steps.is_empty());
        match at {
            None => self.compute_sample_indices(v),
            Some(addr) => self.compute_at_indices(id, v, addr),
        }
        let base_bytes = (part.base * enc.bytes()) as i32;
        self.gather_4_elements(input, v, enc, base_bytes, false, dst);
    }

    /// Converts narrow-encoded `XMM14` (`Unorm8`/`Unorm16`/`Snorm8`) to normalized `f32xN`.
    fn decode_narrow_4s(&mut self, enc: Encoding) {
        match enc {
            Encoding::Unorm8 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::UNORM8.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
            }
            Encoding::Unorm16 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::UNORM16.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
            }
            Encoding::Snorm8 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::SNORM8.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                self.splat_u32(Xmm::XMM15, (-1.0f32).to_bits());
                self.v_max_f(Xmm::XMM14, Xmm::XMM15); // non-NaN finite, maxps is exact!
            }
            _ => {}
        }
    }

    fn emit_linear_axis(&mut self, val_loc: VLoc, last_off: i32, out_off: i32) {
        let vb = self.vbytes;
        self.load_v(Xmm::XMM15, val_loc);
        // `ord = (v == v)`, `t = ord ? (v - 0.5) : 0.0`
        self.v_mov(Xmm::XMM0, Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::ORD);
        self.splat_u32(Xmm::XMM14, 0.5f32.to_bits());
        self.v_sub_f(Xmm::XMM15, Xmm::XMM14); // v - 0.5
        self.v_zero(Xmm::XMM14);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // XMM14 = t
        self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14); // save t

        // `fl = floor(t)` -> `lower = umin(fcvtzu(fl), last)`
        self.v_round_f(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save fl
        self.emit_clamp_floor_u32_4s(last_off); // XMM14 = lower
        self.v_store_m(Reg::RSP, out_off, Xmm::XMM14);

        // `upper = lower + ((last > lower) >> 31)` (both <= i32::MAX -> signed `pcmpgtd` exact!)
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, last_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_cmpgt_i(Xmm::XMM15, Xmm::XMM14);
        self.v_ushr_i(Xmm::XMM15, 31);
        self.v_add_i(Xmm::XMM14, Xmm::XMM15);
        self.v_store_m(Reg::RSP, out_off + vb, Xmm::XMM14);

        // `diff = t - fl`, clamp to `[0, 1]`, zero if `t < 0`.
        self.v_load_m(Xmm::XMM14, Reg::RSP, self.math_b_off); // t
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off); // fl
        self.v_sub_f(Xmm::XMM14, Xmm::XMM15); // diff
        self.v_zero(Xmm::XMM15);
        self.v_mov(Xmm::XMM0, Xmm::XMM14);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT); // diff < 0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // c0
        self.splat_u32(Xmm::XMM15, 1.0f32.to_bits());
        self.v_mov(Xmm::XMM0, Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LT); // 1.0 < c0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // c1
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_b_off); // t
        self.v_zero(Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT); // t < 0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // weight
        self.v_store_m(Reg::RSP, out_off + 2 * vb, Xmm::XMM14);
    }

    fn emit_at_linear(
        &mut self,
        inst_id: u32,
        input: u32,
        position: ValueId,
        ty: Type,
        dst: &[VLoc],
    ) {
        let vb = self.vbytes;
        let enc = port_encoding(self.module, input);
        let pos_ty = self.types[position.0 as usize];
        let words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();

        if can_inline_linear(enc, pos_ty, ty, words) {
            let v = self.views[input as usize].expect("settled view");
            let pos = self.vlocs[position.0 as usize].clone();
            let base = self.linear_2d_off;
            // Layout at `base` (17 * vb):
            //   +0*vb: x0, +1*vb: x1, +2*vb: fx
            //   +3*vb: y0/r0, +4*vb: y1/r1, +5*vb: fy
            //   +6*vb: corner_w, +7*vb: xw0
            //   +8*vb..+11*vb: sum[0..4]
            //   +12*vb: z0/l0, +13*vb: z1/l1, +14*vb: fz
            //   +15*vb: yw0, +16*vb: zw0
            self.emit_linear_axis(pos[0], v.last_x_off, base);
            self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
            self.v_load_m(Xmm::XMM15, Reg::RSP, base + 2 * vb);
            self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
            self.v_store_m(Reg::RSP, base + 7 * vb, Xmm::XMM14); // xw0

            if pos_ty != Type::Float {
                self.emit_linear_axis(pos[1], v.last_y_off, base + 3 * vb);
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 3 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 3 * vb, Xmm::XMM14); // r0
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 4 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 4 * vb, Xmm::XMM14); // r1
                self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                self.v_load_m(Xmm::XMM15, Reg::RSP, base + 5 * vb);
                self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 15 * vb, Xmm::XMM14); // yw0
            }
            if pos_ty == Type::Vec3 {
                self.emit_linear_axis(pos[2], v.last_z_off, base + 12 * vb);
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.height_off);
                self.asm.imul_rr(false, Reg::RAX, Reg::RCX); // width * height
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 12 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 12 * vb, Xmm::XMM14); // l0
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 13 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 13 * vb, Xmm::XMM14); // l1
                self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                self.v_load_m(Xmm::XMM15, Reg::RSP, base + 14 * vb);
                self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 16 * vb, Xmm::XMM14); // zw0
            }

            self.v_zero(Xmm::XMM14);
            let ncomp = dst.len();
            for k in 0..ncomp {
                self.v_store_m(Reg::RSP, base + (8 + k as i32) * vb, Xmm::XMM14);
            }

            type LinearCorner = (i32, Option<i32>, Option<i32>, i32, Option<i32>, Option<i32>);
            let corners: Vec<LinearCorner> = match pos_ty {
                Type::Float => vec![
                    (base, None, None, base + 7 * vb, None, None),
                    (base + vb, None, None, base + 2 * vb, None, None),
                ],
                Type::Vec2 => vec![
                    (
                        base,
                        Some(base + 3 * vb),
                        None,
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        None,
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        None,
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        None,
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        None,
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        None,
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        None,
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        None,
                    ),
                ],
                _ => vec![
                    (
                        base,
                        Some(base + 3 * vb),
                        Some(base + 12 * vb),
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        Some(base + 12 * vb),
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        Some(base + 12 * vb),
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        Some(base + 12 * vb),
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base,
                        Some(base + 3 * vb),
                        Some(base + 13 * vb),
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        Some(base + 13 * vb),
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        Some(base + 13 * vb),
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        Some(base + 13 * vb),
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        Some(base + 14 * vb),
                    ),
                ],
            };
            let tmp_locs: [VLoc; 4] = [
                VLoc::Stack(self.math_a_off),
                VLoc::Stack(self.math_b_off),
                VLoc::Stack(self.linear_save_x_off),
                VLoc::Stack(self.linear_save_y_off),
            ];
            let check_skip_and_contig = pos_ty != Type::Vec3;
            for (x_off, r_off, l_off, wx_off, wy_off, wz_off) in corners {
                self.v_load_m(Xmm::XMM14, Reg::RSP, wx_off);
                if let Some(wy) = wy_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, wy);
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                }
                if let Some(wz) = wz_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, wz);
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                }
                self.v_store_m(Reg::RSP, base + 6 * vb, Xmm::XMM14);

                let skip_corner = self.asm.label();
                if check_skip_and_contig {
                    self.v_zero(Xmm::XMM15);
                    self.v_cmp_f(Xmm::XMM14, Xmm::XMM15, cmp_ps::NEQ); // w != 0.0
                    self.v_ptest(Xmm::XMM14, Xmm::XMM14);
                    self.asm.jcc(Cc::E, skip_corner);
                }

                self.v_load_m(Xmm::XMM14, Reg::RSP, x_off);
                if let Some(r) = r_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, r);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                if let Some(l) = l_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, l);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                self.gather_4_elements(input, v, enc, 0, check_skip_and_contig, &tmp_locs[..ncomp]);

                // active = (w != 0.0) in XMM0
                self.v_load_m(Xmm::XMM0, Reg::RSP, base + 6 * vb);
                self.v_zero(Xmm::XMM15);
                self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::NEQ);
                for (k, &tmp_loc) in tmp_locs.iter().enumerate().take(ncomp) {
                    let sum_off = base + (8 + k as i32) * vb;
                    self.load_v(Xmm::XMM15, tmp_loc);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, base + 6 * vb); // w
                    self.v_mul_f(Xmm::XMM15, Xmm::XMM14);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, sum_off); // old sum
                    self.v_add_f(Xmm::XMM15, Xmm::XMM14); // new sum
                    self.v_blendv(Xmm::XMM14, Xmm::XMM15); // blend(w != 0, new, old)
                    self.v_store_m(Reg::RSP, sum_off, Xmm::XMM14);
                }
                if check_skip_and_contig {
                    self.asm.bind(skip_corner);
                }
            }

            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::RSP, base + (8 + k as i32) * vb);
                self.commit_v(d, vd);
            }
            return;
        }

        // Fallback: non-inline `AtLinear` via `lanes` calls to `entelechy_jit_linear`.
        let pos = self.vlocs[position.0 as usize].clone();
        let vx = self.read_v(pos[0], Xmm::XMM14);
        self.v_store_m(Reg::RSP, self.linear_save_x_off, vx);
        if pos_ty != Type::Float {
            let vy = self.read_v(pos[1], Xmm::XMM14);
            self.v_store_m(Reg::RSP, self.linear_save_y_off, vy);
        }
        if pos_ty == Type::Vec3 {
            let vz = self.read_v(pos[2], Xmm::XMM14);
            self.v_store_m(Reg::RSP, self.linear_save_z_off, vz);
        }

        let ncomp = dst.len();
        for lane_i in 0..self.lanes as u8 {
            let lane_off = (lane_i as i32) * 4;
            self.save_ext_xmms(inst_id);
            if self.target.win64 {
                self.asm
                    .movss_rm(Xmm::XMM2, Reg::RSP, self.linear_save_x_off + lane_off);
                if pos_ty != Type::Float {
                    self.asm
                        .movss_rm(Xmm::XMM3, Reg::RSP, self.linear_save_y_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM3, Xmm::XMM3);
                }
                if pos_ty == Type::Vec3 {
                    self.asm
                        .movss_rm(Xmm::XMM14, Reg::RSP, self.linear_save_z_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                }
                self.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
                self.asm.lea(Reg::RAX, Reg::RSP, self.linear_tmp_off);
                self.asm.mov_mr(true, Reg::RSP, 40, Reg::RAX);
                self.asm.mov_rr(true, Reg::RCX, Reg::R12);
                self.asm.mov_imm32(Reg::RDX, input);
            } else {
                self.asm
                    .movss_rm(Xmm::XMM0, Reg::RSP, self.linear_save_x_off + lane_off);
                if pos_ty != Type::Float {
                    self.asm
                        .movss_rm(Xmm::XMM1, Reg::RSP, self.linear_save_y_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM1, Xmm::XMM1);
                }
                if pos_ty == Type::Vec3 {
                    self.asm
                        .movss_rm(Xmm::XMM2, Reg::RSP, self.linear_save_z_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM2, Xmm::XMM2);
                }
                self.asm.mov_rr(true, Reg::RDI, Reg::R12);
                self.asm.mov_imm32(Reg::RSI, input);
                self.asm.lea(Reg::RDX, Reg::RSP, self.linear_tmp_off);
            }
            self.asm
                .call_abs(crate::entelechy_jit_linear as *const () as usize, Reg::R11);
            self.restore_ext_xmms(inst_id);

            for (k, &d) in dst.iter().enumerate().take(ncomp) {
                self.asm.mov_rm(
                    false,
                    Reg::RAX,
                    Reg::RSP,
                    self.linear_tmp_off + (k as i32) * 4,
                );
                match d {
                    VLoc::Stack(off) => {
                        self.asm.mov_mr(false, Reg::RSP, off + lane_off, Reg::RAX);
                    }
                    VLoc::Reg(r) => {
                        self.v_insert_lane_in_order(r, Reg::RAX, lane_i);
                    }
                    VLoc::Const32(_) => unreachable!(),
                }
            }
        }
    }

    /// Gathers `lanes` (`8` in AVX2 or `4` in SSE4.1) elements whose clamped linear indices are in `XMM14`.
    fn gather_4_elements(
        &mut self,
        input: u32,
        v: SimdView,
        enc: Encoding,
        extra_byte_off: i32,
        check_contig: bool,
        dst: &[VLoc],
    ) {
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let elem_bytes = (port_words * enc.bytes()) as u32;

        let can_contig_word = check_contig
            && enc == Encoding::Word
            && extra_byte_off == 0
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4);
        let can_contig_narrow = check_contig
            && self.avx2
            && enc != Encoding::Word
            && extra_byte_off == 0
            && port_words == 1
            && dst.len() == 1;
        let can_contig = can_contig_word || can_contig_narrow;
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();
        if can_contig {
            let full_mask: i32 = if self.avx2 { 0xFF } else { 0x0F };
            self.v_bcast_lane0(Xmm::XMM15, Xmm::XMM14);
            self.v_load_m(Xmm::XMM0, Reg::RSP, self.ramp_vec_off);
            self.v_add_i(Xmm::XMM15, Xmm::XMM0);
            self.v_cmpeq_i(Xmm::XMM15, Xmm::XMM14);
            self.v_movmskps(Reg::RAX, Xmm::XMM15);
            self.asm.cmp_ri(false, Reg::RAX, full_mask);
            self.asm.jcc(Cc::Ne, slow_lbl);

            self.v_extract_lane0(Reg::RAX, Xmm::XMM14);
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            if can_contig_word {
                self.emit_ld_n(Reg::RDX, dst);
            } else {
                self.emit_ld_narrow_8(Reg::RDX, enc, dst[0]);
            }
            self.asm.jmp(done_lbl);
            self.asm.bind(slow_lbl);
        }

        // Precompute the `lanes` element base pointers into `[RSP + gather_ptrs_off]`.
        self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
        if self.avx2 {
            self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
            for lane_i in 0..self.lanes as i32 {
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off + lane_i * 4);
                self.asm.mov_rr(true, Reg::R11, Reg::RDX);
                self.emit_index_ptr(Reg::R11, Reg::RAX, v, elem_bytes);
                self.asm
                    .mov_mr(true, Reg::RSP, self.gather_ptrs_off + lane_i * 8, Reg::R11);
            }

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = extra_byte_off + (k as i32) * unit;
                for lane_i in 0..self.lanes as i32 {
                    self.asm
                        .mov_rm(true, Reg::RDX, Reg::RSP, self.gather_ptrs_off + lane_i * 8);
                    match enc {
                        Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                        Encoding::U8 | Encoding::Unorm8 => {
                            self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I8 | Encoding::Snorm8 => {
                            self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::U16 | Encoding::Unorm16 => {
                            self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                        Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                    }
                    self.asm
                        .mov_mr(false, Reg::RSP, self.scratch_vec_off + lane_i * 4, Reg::RAX);
                }
                self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
        } else {
            for lane_i in 0..4u8 {
                self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                self.asm.mov_rr(true, Reg::R11, Reg::RDX);
                self.emit_index_ptr(Reg::R11, Reg::RAX, v, elem_bytes);
                self.asm.mov_mr(
                    true,
                    Reg::RSP,
                    self.gather_ptrs_off + (lane_i as i32) * 8,
                    Reg::R11,
                );
            }

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = extra_byte_off + (k as i32) * unit;
                for lane_i in 0..4u8 {
                    self.asm.mov_rm(
                        true,
                        Reg::RDX,
                        Reg::RSP,
                        self.gather_ptrs_off + (lane_i as i32) * 8,
                    );
                    match enc {
                        Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                        Encoding::U8 | Encoding::Unorm8 => {
                            self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I8 | Encoding::Snorm8 => {
                            self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::U16 | Encoding::Unorm16 => {
                            self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                        Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                    }
                    self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                }
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
        }

        if can_contig {
            self.asm.bind(done_lbl);
        }
    }
}

fn unary1_addr(intrinsic: Intrinsic) -> usize {
    match intrinsic {
        Intrinsic::Sin => crate::entelechy_jit_sinf as *const () as usize,
        Intrinsic::Cos => crate::entelechy_jit_cosf as *const () as usize,
        Intrinsic::Tan => crate::entelechy_jit_tanf as *const () as usize,
        Intrinsic::Asin => crate::entelechy_jit_asinf as *const () as usize,
        Intrinsic::Acos => crate::entelechy_jit_acosf as *const () as usize,
        Intrinsic::Atan => crate::entelechy_jit_atanf as *const () as usize,
        Intrinsic::Exp => crate::entelechy_jit_expf as *const () as usize,
        Intrinsic::Log => crate::entelechy_jit_logf as *const () as usize,
        Intrinsic::Exp2 => crate::entelechy_jit_exp2f as *const () as usize,
        Intrinsic::Log2 => crate::entelechy_jit_log2f as *const () as usize,
        Intrinsic::Sinh => crate::entelechy_jit_sinhf as *const () as usize,
        Intrinsic::Cosh => crate::entelechy_jit_coshf as *const () as usize,
        _ => crate::entelechy_jit_tanhf as *const () as usize,
    }
}

fn unary4_addr(intrinsic: Intrinsic) -> usize {
    match intrinsic {
        Intrinsic::Sin => crate::entelechy_jit_sin4f as *const () as usize,
        Intrinsic::Cos => crate::entelechy_jit_cos4f as *const () as usize,
        Intrinsic::Tan => crate::entelechy_jit_tan4f as *const () as usize,
        Intrinsic::Asin => crate::entelechy_jit_asin4f as *const () as usize,
        Intrinsic::Acos => crate::entelechy_jit_acos4f as *const () as usize,
        Intrinsic::Atan => crate::entelechy_jit_atan4f as *const () as usize,
        Intrinsic::Exp => crate::entelechy_jit_exp4f as *const () as usize,
        Intrinsic::Log => crate::entelechy_jit_log4f as *const () as usize,
        Intrinsic::Exp2 => crate::entelechy_jit_exp2_4f as *const () as usize,
        Intrinsic::Log2 => crate::entelechy_jit_log2_4f as *const () as usize,
        Intrinsic::Sinh => crate::entelechy_jit_sinh4f as *const () as usize,
        Intrinsic::Cosh => crate::entelechy_jit_cosh4f as *const () as usize,
        _ => crate::entelechy_jit_tanh4f as *const () as usize,
    }
}
