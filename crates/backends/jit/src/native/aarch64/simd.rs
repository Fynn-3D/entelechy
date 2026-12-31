//! First-party 4-wide SPMD NEON (`4S` / `16B`) native compiler for `Mode::Map`.
//!
//! Emits a `SimdEntry` (`fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32`)
//! and any called 4-wide NEON helper functions directly into the module's
//! [`Asm`] buffer. Evaluates 4 horizontally adjacent elements per iteration
//! using direct-register 128-bit ARM64 NEON (`V0..V27`):
//!
//! - Zero-copy SSA aliasing (`Op::Carried`, `Op::Extract`, non-converting
//!   `Op::Construct`) and multi-lane `VLoc::Const32` literals;
//! - Hardware `LD1..LD4`/`ST1..ST4` de-interleaving loads/stores for both
//!   `Op::Sample` and runtime-contiguous `Op::At` / inline 2D `Op::AtLinear`;
//! - Speculative 4-lane integer fault tracking (`SQADD`/`SQSUB`/`SMULL`/`SDIV`
//!   -> `trap_v4`) with exact clean bailout to scalar replay on fault;
//! - Predicated `active_mask` control flow with coherent `UMAXV` branch/arm
//!   skipping (`Op::If`, non-const `Op::Match`, `Op::Loop` fixed & `bound`/`until`);
//! - 4-wide NEON helper functions (`Op::Call` / `Op::Arg`), 4-lane batch
//!   transcendentals, exact per-quad work accounting, and `ConstMatchTable` LUTs.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{
    BinaryOp, Function, Instruction, Intrinsic, Module, Op, Step, UnaryOp, Validated, ValueId,
};

use super::asm::{Asm, Cond, Label, Reg, VReg};
use crate::layout::{self, ConstMatchTable, const_match_table, field_offset, holds_wide};
use crate::native::analysis::{
    RowInvariantPlan, SignedDivMagic, can_inline_linear, collect_called_fns,
    collect_const_fn_words, collect_constants, collect_global_safe_ints, collect_mask_bools,
    collect_row_invariant, collect_stencil_2d, collect_types, collect_uniform_vals,
    find_divergent_wide_loop, port_encoding, pure_row_inv_functions, signed_div_magic,
};
use crate::offsets;

/// Diagnostic summary of whether 4-wide NEON SIMD was emitted for a module.
#[derive(Clone, Debug)]
pub(crate) struct NativeSimdOutcome {
    pub(crate) loss: Option<&'static str>,
    pub(crate) pass: &'static str,
    pub(crate) reason: String,
    pub(crate) elided_checks_extra: Option<usize>,
}

impl NativeSimdOutcome {
    pub(crate) fn accepted() -> Self {
        Self {
            loss: None,
            pass: "native.neon_4wide",
            reason: "compiled 4-wide AArch64 NEON SPMD entry".to_owned(),
            elided_checks_extra: None,
        }
    }

    pub(crate) fn not_map() -> Self {
        Self {
            loss: None,
            pass: "native.scalar",
            reason: "non-Map mode uses scalar native AArch64 code".to_owned(),
            elided_checks_extra: None,
        }
    }

    fn declined(loss: &'static str, reason: impl Into<String>) -> Self {
        Self {
            loss: Some(loss),
            pass: "native.neon_4wide",
            reason: reason.into(),
            elided_checks_extra: None,
        }
    }
}

/// Where one 4-wide (`4 x 32-bit`) vector lane lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VLoc {
    /// Physical 128-bit NEON register (`V0..V27`).
    Reg(VReg),
    /// 16-byte-aligned SP-relative stack slot (`[SP, #off]`).
    Stack(i32),
    /// Compile-time uniform 32-bit scalar constant broadcast on demand (0 regs/stack).
    Const32(u32),
}

#[derive(Clone, Copy)]
struct SimdLoopSlots {
    idx_scalar_off: i32,
    limit_scalar_off: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalesceKind {
    /// `otherwise` is empty and matches `dst` (modulo `until`-guarded zero lane).
    KeepElse,
    /// `then` is empty and matches `dst` (modulo `until`-guarded zero lane).
    KeepThen,
    /// `then` is tiny & pure, `otherwise` is heavy and writes directly into `dst`;
    /// execute `otherwise` first, skip `then` + blend when `then_mask == 0`.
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

/// Attempts to emit a 4-wide NEON `SimdEntry` (plus any called 4-wide helper
/// functions) for `module` into `asm`.
pub(crate) fn compile_simd_into(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
) -> (Option<usize>, NativeSimdOutcome) {
    // Reject modules with 64-bit ports or params up front.
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_port", "64-bit port uses scalar path"),
            );
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_param", "64-bit param uses scalar path"),
            );
        }
    }

    // Collect transitively called helpers from `module.entry`.
    let mut called_fns = HashSet::new();
    collect_called_fns(module, &module.entry.body, &mut called_fns);

    // Check profitability gate: long-tail divergent `until` loops carrying wide structs
    // suffer lockstep stalls and heavy NEON spill pressure; keep scalar.
    for &idx in &called_fns {
        if let Some((count, words)) = find_divergent_wide_loop(module, &module.functions[idx].body)
        {
            return (
                None,
                NativeSimdOutcome::declined(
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
                "simd_divergent_wide_loop",
                format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
            ),
        );
    }

    let pure_fns = pure_row_inv_functions(module, safety);
    let const_fn_words = collect_const_fn_words(module);

    // Analyze every called helper first, then `module.entry`.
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
                NativeSimdOutcome::declined("simd_wide_helper", "64-bit helper uses scalar path"),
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
                NativeSimdOutcome::declined("simd_wide_helper", "helper exceeds SIMD arg budget"),
            );
        }
        match analyze_function(module, func, &safety.functions[idx], &pure_fns, true) {
            Ok(meta) => {
                any_trap |= meta.has_trap;
                *slot = Some(meta);
            }
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(loss, why)),
        }
    }

    let mut entry_meta =
        match analyze_function(module, &module.entry, &safety.entry, &pure_fns, false) {
            Ok(m) => m,
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(loss, why)),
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

    // Pre-check estimated stack frames before mutating `asm`!
    let mut helper_plans: Vec<Option<VRegPlan>> =
        (0..module.functions.len()).map(|_| None).collect();
    let mut max_helper_frame = 0u32;
    for idx in 0..module.functions.len() {
        let Some(meta) = &helper_metas[idx] else {
            continue;
        };
        let plan = allocate_vregs(
            module,
            &module.functions[idx],
            &meta.types,
            &meta.uniform,
            &meta.global_safe_arith,
            &const_fn_words,
            &meta.const_tables,
            None,
            any_trap,
        );
        let est = estimate_frame(
            meta,
            &plan,
            SimdFnKind::Helper(idx),
            any_trap,
            module.counts_work(),
        );
        if est > 64 * 1024 {
            return (
                None,
                NativeSimdOutcome::declined(
                    "simd_frame_budget",
                    format!("4-wide NEON helper frame ({est} B) exceeded budget"),
                ),
            );
        }
        max_helper_frame = max_helper_frame.max(est);
        helper_plans[idx] = Some(plan);
    }

    let entry_plan = allocate_vregs(
        module,
        &module.entry,
        &entry_meta.types,
        &entry_meta.uniform,
        &entry_meta.global_safe_arith,
        &const_fn_words,
        &entry_meta.const_tables,
        Some(&entry_row_inv),
        any_trap,
    );
    let entry_est = estimate_frame(
        &entry_meta,
        &entry_plan,
        SimdFnKind::Entry,
        any_trap,
        module.counts_work(),
    );
    if (entry_est + max_helper_frame) as usize > crate::frame::MAX_FRAME_BYTES / 2 {
        return (
            None,
            NativeSimdOutcome::declined(
                "simd_frame_budget",
                format!("4-wide NEON frame ({entry_est} B) exceeded budget"),
            ),
        );
    }

    // All eligibility and frame checks passed! Now emit helper vfns and entry into `asm`.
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
            asm,
            module,
            &module.functions[idx],
            &safety.functions[idx],
            SimdFnKind::Helper(idx),
            &mut meta,
            &plan,
            &pure_fns,
            None,
            any_trap,
            &vfn_labels,
            &mut rodata_tables,
        );
    }

    asm.align(16);
    let entry_off = asm.pos();
    emit_simd_function(
        asm,
        module,
        &module.entry,
        &safety.entry,
        SimdFnKind::Entry,
        &mut entry_meta,
        &entry_plan,
        &pure_fns,
        Some(&entry_row_inv),
        any_trap,
        &vfn_labels,
        &mut rodata_tables,
    );

    for (lbl, words) in rodata_tables {
        asm.align(8);
        asm.bind(lbl);
        for w in words {
            asm.emit_u32(w);
        }
    }

    (Some(entry_off), NativeSimdOutcome::accepted())
}

fn estimate_frame(
    meta: &FnMeta,
    plan: &VRegPlan,
    kind: SimdFnKind,
    any_trap: bool,
    counts_work: bool,
) -> u32 {
    let mut bytes = (plan.stack_bytes + 15) & !15;
    bytes += 128; // math_a, math_b, ramp, all_ones, trap, work, init_active, x/y/z coords
    bytes += (meta.max_cf_depth as u32) * 48;
    if meta.has_inline_linear_2d {
        bytes += 272;
    }
    if meta.max_fallback_linear_words > 0 {
        bytes += ((meta.max_fallback_linear_words as u32 * 4).max(16) + 15) & !15;
        bytes += 48;
    }
    bytes += (meta.max_call_arg_lanes as u32) * 16;
    bytes += (meta.max_call_ret_lanes as u32) * 16;
    bytes += (meta.max_loop_carried_lanes as u32) * 16;
    bytes += (meta.max_subscript_lanes as u32) * 16;
    bytes += (meta.loop_ids.len() as u32) * 80;
    bytes += (meta.read_inputs.len() as u32) * 48;
    bytes += (plan.max_ext_live as u32) * 16;
    if kind == SimdFnKind::Entry {
        bytes += 96;
    }
    if any_trap || counts_work {
        bytes += 32;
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
                let enc = port_encoding(module, *i);
                if enc == Encoding::F16 {
                    return Err(("simd_f16_port", "F16 input uses scalar path".into()));
                }
                meta.read_inputs.insert(*i);
            }
            Op::Part { input, path, .. } => {
                let enc = port_encoding(module, *input);
                if enc == Encoding::F16 {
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

/// Returns whether a short branch body is strictly pure, fault-free, and
/// cheap enough to evaluate speculatively without `UMAXV` + `CBZ` skip jumps
/// or stack mask saves (handles nested pure `Op::If`, e.g. Perlin `slope3`!).
fn is_pure_branchless_safe(
    body: &[Instruction],
    types: &[Type],
    global_safe_arith: &HashSet<u32>,
) -> bool {
    fn walk(
        body: &[Instruction],
        types: &[Type],
        global_safe_arith: &HashSet<u32>,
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
                Op::Intrinsic(intrinsic, _) => matches!(
                    intrinsic,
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
                ),
                Op::If {
                    then, otherwise, ..
                } => {
                    walk(&then.body, types, global_safe_arith, budget)
                        && walk(&otherwise.body, types, global_safe_arith, budget)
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
    walk(body, types, global_safe_arith, &mut budget)
}

/// Returns whether a short branch body is pure and cheap enough to execute
/// unconditionally without `UMAXV` + `CBZ` skip jumps.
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
                    | Intrinsic::Fma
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
    used_d_callee: Vec<VReg>,
    used_q_callee: Vec<VReg>,
    /// Live allocated `VReg`s to save/restore around each `ext_call` instruction id.
    ext_live_regs: HashMap<u32, Vec<VReg>>,
    /// Maximum number of live `VReg`s saved at any single `ext_call` site.
    max_ext_live: usize,
    /// Register-promoted SIMD loop control vectors (spill cleanly to stack under pressure).
    loop_active: HashMap<u32, VLoc>,
    loop_idx_vec: HashMap<u32, VLoc>,
    loop_limit: HashMap<u32, VLoc>,
    loop_ran: HashMap<u32, VLoc>,
    /// Coalesced loop-tail `Op::If` classifications keyed by `Op::If` `ValueId`.
    if_coalesce: HashMap<u32, CoalesceKind>,
}

// 12 caller-saved vector registers (`V27` reserved for `trap_vec` when `any_trap`).
const CALLER_VREGS_12: [VReg; 12] = [
    VReg::V0,
    VReg::V1,
    VReg::V2,
    VReg::V3,
    VReg::V4,
    VReg::V5,
    VReg::V6,
    VReg::V7,
    VReg::V24,
    VReg::V25,
    VReg::V26,
    VReg::V27,
];
// 16 vfn-callee-saved vector registers! `V16..V23` are listed first so `.pop()`
// picks them before `V8..V15` (saving zero `D8..D15` in `Entry`'s prologue unless >8 used).
const CALLEE_VREGS_16: [VReg; 16] = [
    VReg::V16,
    VReg::V17,
    VReg::V18,
    VReg::V19,
    VReg::V20,
    VReg::V21,
    VReg::V22,
    VReg::V23,
    VReg::V8,
    VReg::V9,
    VReg::V10,
    VReg::V11,
    VReg::V12,
    VReg::V13,
    VReg::V14,
    VReg::V15,
];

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

/// Returns `Some(lane_idx)` when `until` directly extracts a single carried
/// scalar lane (e.g. compiler-lowered early-`break` flag `carried.1`) so every
/// active lane entering the loop body is guaranteed `carried[lane_idx] == 0`.
fn until_zero_lane(until: &entelechy_ir::Block, module: &Module, types: &[Type]) -> Option<usize> {
    let mut base_lane: HashMap<u32, (usize, usize)> = HashMap::new(); // id -> (start_lane, nlanes)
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

/// Allocates 128-bit NEON vector registers (`V0..V27`, with `V27` reserved for
/// in-register `trap_vec` when `reserve_trap_reg` is true) or 16B stack slots
/// using weight-based linear scan with victim spilling, full 128-bit `Q8..Q15`
/// preservation across internal `vfn` calls, zero-copy SSA aliasing, register
/// promotion of SIMD loop control vectors, and early-break `Op::If` coalescing.
#[allow(clippy::too_many_arguments)]
fn allocate_vregs(
    module: &Module,
    func: &Function,
    types: &[Type],
    uniform: &[bool],
    global_safe_arith: &HashSet<u32>,
    const_fn_words: &[Option<Vec<u32>>],
    const_tables: &HashMap<u32, ConstMatchTable>,
    row_inv: Option<&RowInvariantPlan>,
    reserve_trap_reg: bool,
) -> VRegPlan {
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

            // Hoisted `coord.y` / `coord.z` extracts are populated directly from
            // `y_vec_off`/`coord_y_off`/`z_vec_off`/`coord_z_off` before `loop_hdr`;
            // never alias them to `Op::Coord` (which lives inside `loop_hdr`).
            if coord_yz.is_some_and(|m| m.contains_key(&inst.id.0)) {
                self.pos += 1;
                self.init_lanes(id, nlanes, self.pos, base_w);
                return;
            }

            // Zero-copy SSA aliasing for `Carried`, `Extract`, and non-converting `Construct`.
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
                    let pure_branchless =
                        is_pure_branchless_safe(&then.body, self.types, self.global_safe_arith)
                            && is_pure_branchless_safe(
                                &otherwise.body,
                                self.types,
                                self.global_safe_arith,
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
                                )
                                && !otherwise.body.is_empty()
                                && !is_branchless_safe(&otherwise.body)
                            {
                                // Early-break loop head pattern (`if broken { pure_then } else { heavy }`):
                                // alias `dst` to `target_root`, execute `otherwise` first under `else_mask`,
                                // and skip `then` + blend completely when `then_mask == 0`!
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
                        // Mirror execution order (`otherwise` first, then `then`) so operands of
                        // `then.body` stay live across `otherwise.body`!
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
            let is_ext_call = is_fallback_linear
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
        // Phase A: walk hoisted preamble instructions first (run once per scanline).
        for inst in &func.body {
            if ri.hoisted.contains(&inst.id.0) {
                w.walk_inst(inst, Some(&ri.coord_yz), 0, 0, None);
            }
        }
        w.pos += 1;
        let ls = w.pos;
        // Phase B: walk non-hoisted instructions (run inside horizontal `x` loop).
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
        // Any hoisted value live into the horizontal `x` loop stays live across the backedge!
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
                    crosses_vfn: has_in(&vfn_calls, start, end),
                    weight,
                });
            }
        }
    }

    // Promote SIMD loop control vectors (`active`, `idx_vec`, `limit`, `ran`) to
    // physical NEON registers via the same weight-ordered linear-scan allocator!
    let counts_work = module.counts_work();
    for lm in &loop_metas {
        if lm.need_active {
            intervals.push(VInterval {
                target: VTarget::LoopActive(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(128),
            });
        }
        if lm.need_idx_vec {
            intervals.push(VInterval {
                target: VTarget::LoopIdxVec(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(96),
            });
        }
        if lm.need_limit {
            intervals.push(VInterval {
                target: VTarget::LoopLimit(lm.id),
                start: lm.start,
                end: lm.end,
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
    let caller_slice = if reserve_trap_reg {
        &CALLER_VREGS_12[..11] // keep V27 dedicated to in-register `trap_vec`!
    } else {
        &CALLER_VREGS_12[..]
    };
    let mut free_caller: Vec<VReg> = caller_slice.iter().rev().copied().collect();
    let mut free_callee: Vec<VReg> = CALLEE_VREGS_16.iter().rev().copied().collect();
    let mut active: Vec<(VInterval, VReg, bool)> = Vec::new(); // (iv, reg, is_callee_q)
    let mut active_spills: Vec<(u32, i32)> = Vec::new(); // (end, stack_off)
    let mut free_spills: Vec<(u32, i32)> = Vec::new(); // (last_end, stack_off)
    let mut stack_bytes = 0u32;
    let mut used_callee_all: Vec<VReg> = Vec::new();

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

        // Prefer `V8..V23` (vfn-callee-saved) for `crosses_vfn`, falling back to
        // caller-saved `V0..V7, V24..V26` (saved only at the rare `emit_call` site!)
        // before ever spilling to the stack!
        let picked = if iv.crosses_vfn {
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
            if is_callee && !used_callee_all.contains(&reg) {
                used_callee_all.push(reg);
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
            // Victim spill: evict the coldest active interval!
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
                        let o = stack_bytes as i32;
                        stack_bytes += 16;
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
                        let o = stack_bytes as i32;
                        stack_bytes += 16;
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

    // Compute exact live clobbered `VReg`s spanning each external C-ABI call site
    // (all live regs) and each internal `vfn` call site (caller-saved `V0..V7, V24..V27`)
    // so hot loops keep all 27 NEON registers live across rare calls!
    let mut ext_live_regs: HashMap<u32, Vec<VReg>> = HashMap::new();
    let mut max_ext_live: usize = 0;
    if !ext_call_sites.is_empty() || !vfn_call_sites.is_empty() {
        let mut reg_intervals: Vec<(u32, u32, VReg)> = Vec::new();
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
            let mut mask: u32 = 0;
            for &(s, e, r) in &reg_intervals {
                if (s < c_lo && c_lo < e) || (s < c_hi && c_hi < e) {
                    mask |= 1u32 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 0..28u8 {
                    if (mask & (1u32 << bit)) != 0 {
                        regs.push(VReg(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_regs.insert(inst_id, regs);
            }
        }
        for &(inst_id, c_pos) in &vfn_call_sites {
            let mut mask: u32 = 0;
            for &(s, e, r) in &reg_intervals {
                if !(8..=23).contains(&r.0) && s < c_pos && c_pos < e {
                    mask |= 1u32 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 0..28u8 {
                    if (mask & (1u32 << bit)) != 0 {
                        regs.push(VReg(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_regs.insert(inst_id, regs);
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

    used_callee_all.sort_by_key(|r| r.0);
    // `Entry` only needs to save AAPCS64 callee-saved `D8..D15`!
    let used_d_callee: Vec<VReg> = used_callee_all
        .iter()
        .copied()
        .filter(|r| (8..=15).contains(&r.0))
        .collect();
    // Internal `vfn` helpers save every used register in `V8..V23` (or all 16 if making C calls).
    let used_q_callee = if !ext_calls.is_empty() {
        let mut all = CALLEE_VREGS_16.to_vec();
        all.sort_by_key(|r| r.0);
        all
    } else {
        used_callee_all
    };

    VRegPlan {
        vlocs,
        aliased,
        stack_bytes,
        used_d_callee,
        used_q_callee,
        ext_live_regs,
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
    asm: &mut Asm,
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    kind: SimdFnKind,
    meta: &mut FnMeta,
    plan: &VRegPlan,
    pure_fns: &[bool],
    row_inv: Option<&RowInvariantPlan>,
    any_trap: bool,
    vfn_labels: &[Label],
    rodata_tables: &mut Vec<(Label, Vec<u32>)>,
) {
    let counts_work = module.counts_work();
    let budget = module.manifest.budget;
    let is_entry = kind == SimdFnKind::Entry;

    let mut cursor = (plan.stack_bytes + 15) & !15;
    let mut alloc16 = |bytes: u32| -> i32 {
        cursor = (cursor + 15) & !15;
        let off = cursor as i32;
        cursor += (bytes + 15) & !15;
        off
    };

    let math_a_off = alloc16(16);
    let math_b_off = alloc16(16);
    let ramp_vec_off = alloc16(16);
    let all_ones_off = alloc16(16);
    let trap_vec_off = alloc16(16);
    let work_vec_off = alloc16(16);
    let init_active_off = alloc16(16);

    let mask_stack_base = if meta.max_cf_depth > 0 {
        alloc16((meta.max_cf_depth as u32) * 48)
    } else {
        all_ones_off
    };
    let linear_2d_off = if meta.has_inline_linear_2d {
        alloc16(17 * 16)
    } else {
        math_a_off
    };
    let linear_tmp_off = if meta.max_fallback_linear_words > 0 {
        alloc16((meta.max_fallback_linear_words as u32 * 4).max(16))
    } else {
        math_a_off
    };
    let linear_save_x_off = alloc16(16);
    let linear_save_y_off = alloc16(16);
    let linear_save_z_off = alloc16(16);

    let call_arg_off = if meta.max_call_arg_lanes > 0 {
        alloc16((meta.max_call_arg_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let call_ret_off = if meta.max_call_ret_lanes > 0 {
        alloc16((meta.max_call_ret_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let loop_stage_off = if meta.max_loop_carried_lanes > 1 {
        alloc16((meta.max_loop_carried_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let subscript_slot_off = if meta.max_subscript_lanes > 0 {
        alloc16((meta.max_subscript_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let ext_save_off = if plan.max_ext_live > 0 {
        alloc16((plan.max_ext_live as u32) * 16)
    } else {
        math_a_off
    };

    let x_vec_off = alloc16(16);
    let y_vec_off = alloc16(16);
    let z_vec_off = alloc16(16);
    let coord_x_off = alloc16(16);
    let coord_y_off = alloc16(16);
    let coord_z_off = alloc16(16);

    let call_active_off = alloc16(16);
    let mut loop_slots: HashMap<u32, SimdLoopSlots> = HashMap::new();
    for &lid in &meta.loop_ids {
        let idx_scalar_off = alloc16(16);
        let limit_scalar_off = alloc16(16);
        loop_slots.insert(
            lid,
            SimdLoopSlots {
                idx_scalar_off,
                limit_scalar_off,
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

    // Entry saves X19..X25 (`ctx, views, params, out_ptr, x_cur, quads_rem, total_quads`),
    // plus `X26, X27` for register-promoted loop scalar counters when loops are present.
    // Helper saves X23..X26 (`arg_buf, ret_buf, trap_ptr, work_ptr`), plus `X27` for loops.
    let has_loops = !meta.loop_ids.is_empty();
    let saved_gprs: &[Reg] = if is_entry {
        if has_loops {
            &[
                Reg::X19,
                Reg::X20,
                Reg::X21,
                Reg::X22,
                Reg::X23,
                Reg::X24,
                Reg::X25,
                Reg::X26,
                Reg::X27,
            ]
        } else {
            &[
                Reg::X19,
                Reg::X20,
                Reg::X21,
                Reg::X22,
                Reg::X23,
                Reg::X24,
                Reg::X25,
            ]
        }
    } else if has_loops {
        &[Reg::X23, Reg::X24, Reg::X25, Reg::X26, Reg::X27]
    } else {
        &[Reg::X23, Reg::X24, Reg::X25, Reg::X26]
    };
    let loop_idx_gprs: &'static [Reg] = if !has_loops {
        &[]
    } else if is_entry {
        &[Reg::X26, Reg::X27]
    } else {
        &[Reg::X27]
    };

    let gpr_save_bytes = (saved_gprs.len().div_ceil(2) * 16) as u32;
    let fpr_save_bytes = if is_entry {
        (plan.used_d_callee.len().div_ceil(2) * 16) as u32
    } else {
        (plan.used_q_callee.len() * 16) as u32
    };
    let save_base = (cursor + 15) & !15;
    let fp_lr_off = save_base + gpr_save_bytes + fpr_save_bytes;
    let frame_size = (fp_lr_off + 16 + 15) & !15;

    if is_entry {
        let do_run = asm.label();
        asm.cmp_imm(false, Reg::X4, 4);
        asm.b_cond(Cond::Hs, do_run);
        asm.mov_imm32(Reg::X0, 0);
        asm.ret();
        asm.bind(do_run);
    }

    // Prologue with 4 KiB stack probing when frame > 4096 bytes.
    if frame_size <= 4096 {
        asm.add_signed_imm(true, Reg::SP, Reg::SP, -(frame_size as i64), Reg::X16);
    } else {
        let pages = frame_size / 4096;
        let rem = frame_size % 4096;
        asm.mov_imm32(Reg::X16, pages);
        let probe = asm.label();
        asm.bind(probe);
        asm.sub_imm_lsl12(true, Reg::SP, Reg::SP, 1);
        asm.str(true, Reg::XZR, Reg::SP, 0);
        asm.sub_imm(false, Reg::X16, Reg::X16, 1);
        asm.cbnz(false, Reg::X16, probe);
        if rem > 0 {
            asm.add_signed_imm(true, Reg::SP, Reg::SP, -(rem as i64), Reg::X16);
        }
    }
    if fp_lr_off <= 504 {
        asm.stp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
        asm.add_signed_imm(true, Reg::FP, Reg::SP, i64::from(fp_lr_off), Reg::X16);
    } else {
        asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
        asm.stp_x(Reg::FP, Reg::LR, Reg::X17, 0);
        asm.mov(true, Reg::FP, Reg::X17);
    }
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 && pair.len() == 2 {
            asm.stp_x(pair[0], pair[1], Reg::SP, off);
        } else {
            asm.str(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.str(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    if is_entry {
        for pair in plan.used_d_callee.chunks(2) {
            if off <= 504 && pair.len() == 2 {
                asm.stp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.str_fp(true, pair[0], Reg::SP, off);
                if pair.len() == 2 {
                    asm.str_fp(true, pair[1], Reg::SP, off + 8);
                }
            }
            off += 16;
        }
    } else {
        asm.save_q_regs(&plan.used_q_callee, Reg::SP, off);
    }

    // Initialize `[0, 1, 2, 3]` ramp and `[0xFFFF_FFFF; 4]` all-ones once per invocation.
    asm.vdup_4s_w(VReg::V28, Reg::XZR);
    asm.mov_imm32(Reg::X6, 1);
    asm.vins_s_w(VReg::V28, 1, Reg::X6);
    asm.mov_imm32(Reg::X6, 2);
    asm.vins_s_w(VReg::V28, 2, Reg::X6);
    asm.mov_imm32(Reg::X6, 3);
    asm.vins_s_w(VReg::V28, 3, Reg::X6);
    asm.str_q(VReg::V28, Reg::SP, ramp_vec_off);

    asm.mov_imm32(Reg::X6, 0xFFFF_FFFF);
    asm.vdup_4s_w(VReg::V28, Reg::X6);
    asm.str_q(VReg::V28, Reg::SP, all_ones_off);

    let mut arg_lane_offsets = Vec::new();
    let bail_lbl = asm.label();
    let loop_hdr = asm.label();

    if is_entry {
        asm.mov(true, Reg::X19, Reg::X0);
        asm.ldr(true, Reg::X20, Reg::X19, offsets::VIEWS);
        asm.ldr(true, Reg::X21, Reg::X19, offsets::PARAMS);
        asm.mov(true, Reg::X22, Reg::X5);
        asm.mov(false, Reg::X23, Reg::X1);
        asm.lsr_imm(false, Reg::X24, Reg::X4, 2);
        asm.mov(false, Reg::X25, Reg::X24);

        asm.vdup_4s_w(VReg::V28, Reg::X2);
        asm.str_q(VReg::V28, Reg::SP, y_vec_off);
        asm.vucvtf_4s(VReg::V28, VReg::V28);
        asm.str_q(VReg::V28, Reg::SP, coord_y_off);

        asm.vdup_4s_w(VReg::V28, Reg::X3);
        asm.str_q(VReg::V28, Reg::SP, z_vec_off);
        asm.vucvtf_4s(VReg::V28, VReg::V28);
        asm.str_q(VReg::V28, Reg::SP, coord_z_off);

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            let v_off = (i as i64) * offsets::VIEW_SIZE;
            asm.add_signed_imm(true, Reg::X6, Reg::X20, v_off, Reg::X16);
            asm.ldr(true, Reg::X7, Reg::X6, offsets::VIEW_WORDS);
            asm.ldr(false, Reg::X8, Reg::X6, offsets::VIEW_BYTES);
            asm.ldr(false, Reg::X9, Reg::X6, offsets::VIEW_WIDTH);
            asm.ldr(false, Reg::X10, Reg::X6, offsets::VIEW_HEIGHT);
            asm.ldr(false, Reg::X11, Reg::X6, offsets::VIEW_DEPTH);
            asm.ldr(false, Reg::X12, Reg::X6, offsets::VIEW_COUNT);

            asm.str(true, Reg::X7, Reg::SP, v.words_off);
            asm.str(false, Reg::X8, Reg::SP, v.element_off);
            asm.str(false, Reg::X9, Reg::SP, v.width_off);
            asm.str(false, Reg::X10, Reg::SP, v.height_off);
            asm.str(false, Reg::X12, Reg::SP, v.count_off);

            asm.sub_imm(false, Reg::X13, Reg::X9, 1);
            asm.sub_imm(false, Reg::X14, Reg::X10, 1);
            asm.sub_imm(false, Reg::X15, Reg::X11, 1);
            asm.str(false, Reg::X13, Reg::SP, v.last_x_off);
            asm.str(false, Reg::X14, Reg::SP, v.last_y_off);
            asm.str(false, Reg::X15, Reg::SP, v.last_z_off);

            // Stencil fast-path upper bound: `(last_x >= 3 && last_x < 2^23 && last_y < 2^23) ? (last_x - 2) : 0`.
            asm.sub_imm(false, Reg::X6, Reg::X13, 3);
            asm.mov_imm32(Reg::X7, 8_388_605);
            asm.cmp(false, Reg::X6, Reg::X7);
            asm.sub_imm(false, Reg::X8, Reg::X13, 2);
            asm.csel(false, Reg::X8, Reg::X8, Reg::XZR, Cond::Lo);
            asm.mov_imm32(Reg::X7, 8_388_608);
            asm.cmp(false, Reg::X14, Reg::X7);
            asm.csel(false, Reg::X8, Reg::X8, Reg::XZR, Cond::Lo);
            asm.str(false, Reg::X8, Reg::SP, v.stencil_excl_off);

            asm.cmp(false, Reg::X3, Reg::X15);
            asm.csel(false, Reg::X15, Reg::X3, Reg::X15, Cond::Lo);
            asm.cmp(false, Reg::X2, Reg::X14);
            asm.csel(false, Reg::X14, Reg::X2, Reg::X14, Cond::Lo);
            asm.madd(false, Reg::X14, Reg::X15, Reg::X10, Reg::X14);
            asm.mul(false, Reg::X14, Reg::X14, Reg::X9);
            asm.str(false, Reg::X14, Reg::SP, v.row_off);
        }

        // Initial `[x0, x0+1, x0+2, x0+3]`.
        asm.vdup_4s_w(VReg::V28, Reg::X23);
        asm.ldr_q(VReg::V29, Reg::SP, ramp_vec_off);
        asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
        asm.str_q(VReg::V28, Reg::SP, x_vec_off);

        // Zero `V27`/`work_vec_off` before any hoisted preamble helper calls.
        if any_trap {
            asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            asm.vdup_4s_w(VReg::V28, Reg::XZR);
            asm.str_q(VReg::V28, Reg::SP, work_vec_off);
        }
    } else {
        // Helper ABI: X0=arg_buf, X1=ret_buf, X2=active_ptr, X3=trap_ptr, X4=work_ptr.
        asm.mov(true, Reg::X23, Reg::X0);
        asm.mov(true, Reg::X24, Reg::X1);
        asm.mov(true, Reg::X25, Reg::X3);
        asm.mov(true, Reg::X26, Reg::X4);

        asm.ldr_q(VReg::V28, Reg::X2, 0);
        asm.str_q(VReg::V28, Reg::SP, init_active_off);
        if any_trap {
            asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            asm.ldr_q(VReg::V28, Reg::X26, 0);
            asm.str_q(VReg::V28, Reg::SP, work_vec_off);
        }

        let mut cur_arg_off = 0i32;
        for &arg_ty in &func.args {
            arg_lane_offsets.push(cur_arg_off);
            cur_arg_off += (layout::lanes(module, arg_ty).len() as i32) * 16;
        }

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            let v_off = (i as i64) * offsets::VIEW_SIZE;
            asm.add_signed_imm(true, Reg::X6, Reg::X20, v_off, Reg::X16);
            asm.ldr(true, Reg::X7, Reg::X6, offsets::VIEW_WORDS);
            asm.ldr(false, Reg::X8, Reg::X6, offsets::VIEW_BYTES);
            asm.ldr(false, Reg::X9, Reg::X6, offsets::VIEW_WIDTH);
            asm.ldr(false, Reg::X10, Reg::X6, offsets::VIEW_HEIGHT);
            asm.ldr(false, Reg::X11, Reg::X6, offsets::VIEW_DEPTH);
            asm.ldr(false, Reg::X12, Reg::X6, offsets::VIEW_COUNT);

            asm.str(true, Reg::X7, Reg::SP, v.words_off);
            asm.str(false, Reg::X8, Reg::SP, v.element_off);
            asm.str(false, Reg::X9, Reg::SP, v.width_off);
            asm.str(false, Reg::X10, Reg::SP, v.height_off);
            asm.str(false, Reg::X12, Reg::SP, v.count_off);

            asm.sub_imm(false, Reg::X13, Reg::X9, 1);
            asm.sub_imm(false, Reg::X14, Reg::X10, 1);
            asm.sub_imm(false, Reg::X15, Reg::X11, 1);
            asm.str(false, Reg::X13, Reg::SP, v.last_x_off);
            asm.str(false, Reg::X14, Reg::SP, v.last_y_off);
            asm.str(false, Reg::X15, Reg::SP, v.last_z_off);
            asm.str(false, Reg::XZR, Reg::SP, v.row_off);
            asm.str(false, Reg::XZR, Reg::SP, v.stencil_excl_off);
        }
    }

    let _ = pure_fns;
    let mut const_table_labels: HashMap<u32, (Label, usize, u32, u32)> = HashMap::new();
    let mut const_array_labels: HashMap<u32, Label> = HashMap::new();
    for (&arr_id, words) in &meta.const_arrays {
        let lbl = asm.label();
        rodata_tables.push((lbl, words.clone()));
        const_array_labels.insert(arr_id, lbl);
    }
    let mut q_lit_map: HashMap<u32, Label> = HashMap::new();
    let mut q_lits: Vec<(Label, u32)> = Vec::new();

    let mut sfx = Sfx {
        module,
        safety,
        global_safe_arith: &meta.global_safe_arith,
        global_safe_div: &meta.global_safe_div,
        stencil_2d: &meta.stencil_2d,
        asm,
        first_q_lit_pos: None,
        q_lit_map: &mut q_lit_map,
        q_lits: &mut q_lits,
        types: &meta.types,
        uniform: &meta.uniform,
        mask_bools: &meta.mask_bools,
        vlocs: &plan.vlocs,
        aliased: &plan.aliased,
        ext_live_regs: &plan.ext_live_regs,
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
        loop_idx_gprs,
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
        ramp_vec_off,
        all_ones_off,
        trap_vec_off,
        work_vec_off,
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
        // Emit row-invariant LICM preamble ONCE per scanline before `loop_hdr`!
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
                    let vd = Sfx::dst_v(d0, VReg::V28);
                    sfx.asm.ldr_q(vd, Reg::SP, src_off);
                    sfx.commit_v(d0, vd);
                } else {
                    sfx.emit_inst(inst);
                }
            }
        }

        sfx.asm.bind(loop_hdr);
        sfx.asm.ldr_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.asm.vucvtf_4s(VReg::V28, VReg::V28);
        sfx.asm.str_q(VReg::V28, Reg::SP, coord_x_off);
        if any_trap {
            sfx.asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            sfx.asm.vdup_4s_w(VReg::V28, Reg::XZR);
            sfx.asm.str_q(VReg::V28, Reg::SP, work_vec_off);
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
        // 1. Check speculative integer/helper trap register `V27` BEFORE committing `ctx.left` or output!
        if any_trap {
            sfx.asm.vumaxv_4s(VReg::V29, VReg::V27);
            sfx.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            sfx.asm.cbnz(false, Reg::X0, bail_lbl);
        }

        // 2. Check final quad work < threshold & accumulate into `ctx.left`.
        if counts_work {
            let threshold = entelechy_ir::WORK_BLOCK.min(budget.wrapping_add(1));
            sfx.asm.ldr_q(VReg::V28, Reg::SP, work_vec_off);
            sfx.asm.vumaxv_4s(VReg::V29, VReg::V28);
            sfx.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            sfx.asm.mov_imm32(Reg::X1, threshold);
            sfx.asm.cmp(false, Reg::X0, Reg::X1);
            sfx.asm.b_cond(Cond::Hs, bail_lbl);

            sfx.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 1);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 2);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 3);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.uxtw(Reg::X0, Reg::X0);
            sfx.asm.ldr(true, Reg::X1, Reg::X19, offsets::LEFT);
            sfx.asm.add(true, Reg::X1, Reg::X1, Reg::X0);
            sfx.asm.str(true, Reg::X1, Reg::X19, offsets::LEFT);
        }

        // 3. Store de-interleaved 4-wide results via hardware `ST1..ST4`.
        let mut out_locs: Vec<VLoc> = Vec::new();
        for res in &func.results {
            out_locs.extend_from_slice(&plan.vlocs[res.0 as usize]);
        }
        let out_words = out_locs.len();
        match out_words {
            0 => {}
            1 => {
                let v0 = sfx.read_v(out_locs[0], VReg::V28);
                sfx.asm.st1_4s(v0, Reg::X22);
            }
            2 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.asm.st2_4s(VReg::V28, Reg::X22);
            }
            3 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.load_v(VReg::V30, out_locs[2]);
                sfx.asm.st3_4s(VReg::V28, Reg::X22);
            }
            4 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.load_v(VReg::V30, out_locs[2]);
                sfx.load_v(VReg::V31, out_locs[3]);
                sfx.asm.st4_4s(VReg::V28, Reg::X22);
            }
            _ => {
                let elem_stride = (out_words * 4) as i32;
                for (k, &loc) in out_locs.iter().enumerate() {
                    let vk = sfx.read_v(loc, VReg::V28);
                    for lane_i in 0..4u32 {
                        sfx.asm.vumov_w_s(Reg::X0, vk, lane_i);
                        sfx.asm.str(
                            false,
                            Reg::X0,
                            Reg::X22,
                            (lane_i as i32) * elem_stride + (k * 4) as i32,
                        );
                    }
                }
            }
        }

        if out_words > 0 {
            sfx.asm
                .add_signed_imm(true, Reg::X22, Reg::X22, (out_words * 16) as i64, Reg::X16);
        }
        sfx.asm.add_imm(false, Reg::X23, Reg::X23, 4);
        sfx.asm.ldr_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.splat_u32(VReg::V29, 4);
        sfx.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
        sfx.asm.str_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.asm.sub_imm(false, Reg::X24, Reg::X24, 1);
        sfx.asm.cbnz(false, Reg::X24, loop_hdr);

        asm.bind(bail_lbl);
        asm.sub(false, Reg::X0, Reg::X25, Reg::X24);
        asm.lsl_imm(false, Reg::X0, Reg::X0, 2);
    } else {
        // Helper epilogue: store results into `[X24 + k * 16]`, propagate trap & work.
        let mut out_off = 0i32;
        for res in &func.results {
            for &loc in &plan.vlocs[res.0 as usize] {
                let vr = sfx.read_v(loc, VReg::V28);
                sfx.asm.str_q(vr, Reg::X24, out_off);
                out_off += 16;
            }
        }
        if any_trap {
            sfx.asm.ldr_q(VReg::V29, Reg::X25, 0);
            sfx.asm.vorr_16b(VReg::V29, VReg::V29, VReg::V27);
            sfx.asm.str_q(VReg::V29, Reg::X25, 0);
        }
        if counts_work {
            sfx.asm.ldr_q(VReg::V28, Reg::SP, work_vec_off);
            sfx.asm.str_q(VReg::V28, Reg::X26, 0);
        }
    }

    // Shared epilogue.
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 && pair.len() == 2 {
            asm.ldp_x(pair[0], pair[1], Reg::SP, off);
        } else {
            asm.ldr(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.ldr(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    if is_entry {
        for pair in plan.used_d_callee.chunks(2) {
            if off <= 504 && pair.len() == 2 {
                asm.ldp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.ldr_fp(true, pair[0], Reg::SP, off);
                if pair.len() == 2 {
                    asm.ldr_fp(true, pair[1], Reg::SP, off + 8);
                }
            }
            off += 16;
        }
    } else {
        asm.restore_q_regs(&plan.used_q_callee, Reg::SP, off);
    }
    if fp_lr_off <= 504 {
        asm.ldp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
    } else {
        asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
        asm.ldp_x(Reg::FP, Reg::LR, Reg::X17, 0);
    }
    asm.add_signed_imm(true, Reg::SP, Reg::SP, i64::from(frame_size), Reg::X16);
    asm.ret();

    // Emit 16-byte-aligned per-function 128-bit NEON literal pool immediately after
    // epilogue so PC-relative `LDR Qt, lit` stays well inside ±1 MiB range.
    if !q_lits.is_empty() {
        asm.align(16);
        for (lbl, bits) in q_lits {
            asm.bind(lbl);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
        }
    }
}

struct Sfx<'a> {
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &'a HashSet<u32>,
    global_safe_div: &'a HashSet<u32>,
    stencil_2d: &'a HashMap<u32, (i32, i32)>,
    asm: &'a mut Asm,
    first_q_lit_pos: Option<usize>,
    q_lit_map: &'a mut HashMap<u32, Label>,
    q_lits: &'a mut Vec<(Label, u32)>,
    types: &'a [Type],
    uniform: &'a [bool],
    mask_bools: &'a [bool],
    vlocs: &'a [Vec<VLoc>],
    aliased: &'a [bool],
    ext_live_regs: &'a HashMap<u32, Vec<VReg>>,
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
    loop_idx_gprs: &'static [Reg],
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
    ramp_vec_off: i32,
    all_ones_off: i32,
    trap_vec_off: i32,
    work_vec_off: i32,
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
        self.mask_stack_base + (depth as i32) * 48 + (which as i32) * 16
    }

    #[inline]
    fn read_v(&mut self, loc: VLoc, tmp: VReg) -> VReg {
        match loc {
            VLoc::Reg(r) => r,
            VLoc::Stack(off) => {
                self.asm.ldr_q(tmp, Reg::SP, off);
                tmp
            }
            VLoc::Const32(bits) => {
                self.splat_u32(tmp, bits);
                tmp
            }
        }
    }

    #[inline]
    fn dst_v(loc: VLoc, tmp: VReg) -> VReg {
        match loc {
            VLoc::Reg(r) => r,
            _ => tmp,
        }
    }

    #[inline]
    fn commit_v(&mut self, loc: VLoc, reg: VReg) {
        match loc {
            VLoc::Reg(r) if r == reg => {}
            VLoc::Reg(r) => self.asm.vmov_16b(r, reg),
            VLoc::Stack(off) => self.asm.str_q(reg, Reg::SP, off),
            VLoc::Const32(_) => unreachable!("cannot commit to Const32"),
        }
    }

    #[inline]
    fn load_v(&mut self, dst: VReg, loc: VLoc) {
        match loc {
            VLoc::Reg(r) => self.asm.vmov_16b(dst, r),
            VLoc::Stack(off) => self.asm.ldr_q(dst, Reg::SP, off),
            VLoc::Const32(bits) => self.splat_u32(dst, bits),
        }
    }

    /// Materializes a uniform 4-wide 32-bit constant into `dst` with ZERO
    /// GP->NEON cross-domain stalls:
    /// 1. 1-cycle `MOVI.4S` / `MVNI.4S` / `MOVI.4S MSL` for byte-shifted / inverted patterns;
    /// 2. 1-cycle `FMOV.4S #imm8` for common IEEE-754 floats (`±0.125..±31.0`);
    /// 3. 1-instruction PC-relative `LDR Qt, [PC, #lit]` from per-function 16B literal pool!
    fn splat_u32(&mut self, dst: VReg, bits: u32) {
        // 1. `MOVI.4S #imm8, LSL #{0,8,16,24}` (includes 0x0, 1..255, 0x8000_0000, etc.)
        if bits == 0 {
            self.asm.vmovi_4s(dst, 0, 0);
            return;
        }
        if (bits & 0xFFFF_FF00) == 0 {
            self.asm.vmovi_4s(dst, bits, 0);
            return;
        }
        if (bits & 0xFFFF_00FF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 8) & 0xFF, 1);
            return;
        }
        if (bits & 0xFF00_FFFF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 16) & 0xFF, 2);
            return;
        }
        if (bits & 0x00FF_FFFF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 24) & 0xFF, 3);
            return;
        }
        // 2. `MVNI.4S #imm8, LSL #{0,8,16,24}` (includes `0xFFFF_FFFF`, `-256..-1`, etc.)
        let inv = !bits;
        if inv == 0 {
            self.asm.vmvni_4s(dst, 0, 0);
            return;
        }
        if (inv & 0xFFFF_FF00) == 0 {
            self.asm.vmvni_4s(dst, inv, 0);
            return;
        }
        if (inv & 0xFFFF_00FF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 8) & 0xFF, 1);
            return;
        }
        if (inv & 0xFF00_FFFF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 16) & 0xFF, 2);
            return;
        }
        if (inv & 0x00FF_FFFF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 24) & 0xFF, 3);
            return;
        }
        // 3. `MOVI.4S #imm8, MSL #{8,16}` (includes `0xFFFF`, `0x00FF_FFFF`, etc.)
        if (bits & 0xFFFF_00FF) == 0x0000_00FF {
            self.asm.vmovi_4s_msl(dst, (bits >> 8) & 0xFF, false);
            return;
        }
        if (bits & 0xFF00_FFFF) == 0x0000_FFFF {
            self.asm.vmovi_4s_msl(dst, (bits >> 16) & 0xFF, true);
            return;
        }
        // 4. `FMOV.4S #imm8` (1-cycle float splat for ±0.125..±31.0!)
        if let Some(imm8) = Asm::encode_fmov_imm8(bits) {
            self.asm.vfmov_4s_imm8(dst, imm8);
            return;
        }
        // 5. PC-relative `LDR Qt, [PC, #lit]` from per-function deduplicated literal pool
        //    (flushed automatically by `maybe_flush_q_lits` well inside ARM64's ±1 MiB window).
        if self.first_q_lit_pos.is_none() {
            self.first_q_lit_pos = Some(self.asm.pos());
        }
        let lbl = *self.q_lit_map.entry(bits).or_insert_with(|| {
            let l = self.asm.label();
            self.q_lits.push((l, bits));
            l
        });
        self.asm.ldr_q_lit(dst, lbl);
    }

    /// Emits and resets pending 128-bit NEON literals behind an unconditional
    /// skip branch whenever the earliest pending `LDR Qt, lit` reaches half of
    /// ARM64's ±1 MiB `Branch19` PC-relative window.
    fn maybe_flush_q_lits(&mut self) {
        let Some(first) = self.first_q_lit_pos else {
            return;
        };
        let span = self
            .asm
            .pos()
            .saturating_sub(first)
            .saturating_add(self.q_lits.len() * 16);
        if span < 512 * 1024 {
            return;
        }
        let skip = self.asm.label();
        self.asm.b(skip);
        self.asm.align(16);
        for (lbl, bits) in self.q_lits.drain(..) {
            self.asm.bind(lbl);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
        }
        self.q_lit_map.clear();
        self.first_q_lit_pos = None;
        self.asm.bind(skip);
    }

    /// ORs active fault bits from `ovf_reg` (`0xFFFF_FFFF` in faulting lanes)
    /// into pinned trap register `V27`. Clobbers `V29` and `ovf_reg`.
    fn record_trap_mask(&mut self, ovf_reg: VReg) {
        debug_assert!(self.any_trap);
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(ovf_reg, ovf_reg, va);
        }
        self.asm.vorr_16b(VReg::V27, VReg::V27, ovf_reg);
    }

    /// Saves all live allocated `VReg`s for `inst_id` (plus pinned `V27` when `any_trap`).
    fn save_ext_regs(&mut self, inst_id: u32) {
        if let Some(regs) = self.ext_live_regs.get(&inst_id) {
            self.asm.save_q_regs(regs, Reg::SP, self.ext_save_off);
        }
        if self.any_trap {
            self.asm.str_q(VReg::V27, Reg::SP, self.trap_vec_off);
        }
    }

    /// Restores all live allocated `VReg`s for `inst_id` (plus pinned `V27` when `any_trap`).
    fn restore_ext_regs(&mut self, inst_id: u32) {
        if let Some(regs) = self.ext_live_regs.get(&inst_id) {
            self.asm.restore_q_regs(regs, Reg::SP, self.ext_save_off);
        }
        if self.any_trap {
            self.asm.ldr_q(VReg::V27, Reg::SP, self.trap_vec_off);
        }
    }

    /// Invokes a C-ABI helper (using only `X` argument registers) while preserving
    /// every live vector register at `inst_id` and pinned `V27` when `any_trap`.
    fn call_ext(&mut self, inst_id: u32, addr: usize) {
        self.save_ext_regs(inst_id);
        self.asm.call_abs(addr);
        self.restore_ext_regs(inst_id);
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
                let vr = self.read_v(s, VReg::V28);
                self.commit_v(d, vr);
            } else {
                // Break a permutation cycle via `math_a_off`.
                let (_, s0) = pending[0];
                let vr = self.read_v(s0, VReg::V28);
                self.asm.str_q(vr, Reg::SP, self.math_a_off);
                let temp = VLoc::Stack(self.math_a_off);
                for pair in &mut pending {
                    if pair.1 == s0 {
                        pair.1 = temp;
                    }
                }
            }
        }
    }

    fn zip2(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, VReg, VReg, VReg),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            let va = self.read_v(sa, VReg::V28);
            let vb = self.read_v(sb, VReg::V29);
            let vd = Self::dst_v(d, VReg::V28);
            f(self, vd, va, vb);
            self.commit_v(d, vd);
        }
    }

    fn zip3(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        wc: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, VReg, VReg, VReg, VReg),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            let sc = if wc.len() == 1 { wc[0] } else { wc[k] };
            let va = self.read_v(sa, VReg::V28);
            let vb = self.read_v(sb, VReg::V29);
            let vc = self.read_v(sc, VReg::V30);
            let vd = Self::dst_v(d, VReg::V28);
            f(self, vd, va, vb, vc);
            self.commit_v(d, vd);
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
        self.maybe_flush_q_lits();
        let ty = inst.ty;
        let dst = self.vlocs[id].clone();

        match &inst.op {
            Op::Const(value) => {
                if dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
                    return;
                }
                for (&loc, word) in dst.iter().zip(value.words()) {
                    let vd = Self::dst_v(loc, VReg::V28);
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
                        .ldr(false, Reg::X0, Reg::X21, byte_off + (k as i32) * 4);
                    let vd = Self::dst_v(loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    self.commit_v(loc, vd);
                }
            }
            Op::Arg(index) => {
                debug_assert!(!self.is_entry);
                let base = self.arg_lane_offsets[*index as usize];
                for (k, &loc) in dst.iter().enumerate() {
                    let vd = Self::dst_v(loc, VReg::V28);
                    self.asm.ldr_q(vd, Reg::X23, base + (k as i32) * 16);
                    self.commit_v(loc, vd);
                }
            }
            Op::Coord => {
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.ldr_q(d0, Reg::SP, self.coord_x_off);
                self.commit_v(dst[0], d0);
                let d1 = Self::dst_v(dst[1], VReg::V28);
                self.asm.ldr_q(d1, Reg::SP, self.coord_y_off);
                self.commit_v(dst[1], d1);
                if ty == Type::Vec3 {
                    let d2 = Self::dst_v(dst[2], VReg::V28);
                    self.asm.ldr_q(d2, Reg::SP, self.coord_z_off);
                    self.commit_v(dst[2], d2);
                }
            }
            Op::Element => {
                self.asm.ldr_q(VReg::V28, Reg::SP, self.z_vec_off);
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr_q(VReg::V29, Reg::SP, self.y_vec_off);
                self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WIDTH);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr_q(VReg::V29, Reg::SP, self.x_vec_off);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vadd_4s(vd, VReg::V28, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Op::Domain => {
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WIDTH);
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(d0, Reg::X0);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.asm.vucvtf_4s(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X0);
                    self.asm.vucvtf_4s(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::DEPTH);
                        let d2 = Self::dst_v(dst[2], VReg::V28);
                        self.asm.vdup_4s_w(d2, Reg::X0);
                        self.asm.vucvtf_4s(d2, d2);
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
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm.mov_imm32(Reg::X1, 0);
                self.call_ext(inst.id.0, crate::entelechy_jit_button as *const () as usize);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(vd, Reg::X0);
                self.commit_v(dst[0], vd);
            }
            Op::Key(code) | Op::Button(code) | Op::Typed(code) => {
                let addr = match inst.op {
                    Op::Key(_) => crate::entelechy_jit_key as *const () as usize,
                    Op::Button(_) => crate::entelechy_jit_button as *const () as usize,
                    _ => crate::entelechy_jit_typed as *const () as usize,
                };
                let c_loc = self.vlocs[code.0 as usize][0];
                if self.uniform[code.0 as usize] {
                    match c_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::X1, bits),
                        _ => {
                            let vc = self.read_v(c_loc, VReg::V28);
                            self.asm.vumov_w_s(Reg::X1, vc, 0);
                        }
                    }
                    self.asm.mov(true, Reg::X0, Reg::X19);
                    self.call_ext(inst.id.0, addr);
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    self.commit_v(dst[0], vd);
                } else {
                    let vc = self.read_v(c_loc, VReg::V28);
                    self.asm.str_q(vc, Reg::SP, self.math_a_off);
                    for lane_i in 0..4i32 {
                        self.asm
                            .ldr(false, Reg::X1, Reg::SP, self.math_a_off + lane_i * 4);
                        self.asm.mov(true, Reg::X0, Reg::X19);
                        self.call_ext(inst.id.0, addr);
                        self.asm
                            .str(false, Reg::X0, Reg::SP, self.math_b_off + lane_i * 4);
                    }
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                }
            }
            Op::Stick(which) => {
                let w_loc = self.vlocs[which.0 as usize][0];
                if self.uniform[which.0 as usize] {
                    match w_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::X0, bits),
                        _ => {
                            let vw = self.read_v(w_loc, VReg::V28);
                            self.asm.vumov_w_s(Reg::X0, vw, 0);
                        }
                    }
                    let oob = self.asm.label();
                    let done = self.asm.label();
                    self.asm.cmp_imm(false, Reg::X0, 3);
                    self.asm.b_cond(Cond::Hs, oob);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::X19,
                        i64::from(offsets::STICKS),
                        Reg::X16,
                    );
                    self.asm.add_lsl(true, Reg::X1, Reg::X1, Reg::X0, 3);
                    self.asm.ldr(false, Reg::X2, Reg::X1, 0);
                    self.asm.ldr(false, Reg::X3, Reg::X1, 4);
                    self.asm.b(done);
                    self.asm.bind(oob);
                    self.asm.mov_imm32(Reg::X2, 0);
                    self.asm.mov_imm32(Reg::X3, 0);
                    self.asm.bind(done);
                    let d0 = Self::dst_v(dst[0], VReg::V28);
                    self.asm.vdup_4s_w(d0, Reg::X2);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X3);
                    self.commit_v(dst[1], d1);
                } else {
                    let vw = self.read_v(w_loc, VReg::V28);
                    self.asm.vmov_16b(VReg::V30, vw);
                    self.asm.vdup_4s_w(VReg::V28, Reg::XZR);
                    self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X4,
                        Reg::X19,
                        i64::from(offsets::STICKS),
                        Reg::X16,
                    );
                    for lane_i in 0..4u32 {
                        let skip = self.asm.label();
                        self.asm.vumov_w_s(Reg::X0, VReg::V30, lane_i);
                        self.asm.cmp_imm(false, Reg::X0, 3);
                        self.asm.b_cond(Cond::Hs, skip);
                        self.asm.uxtw(Reg::X0, Reg::X0);
                        self.asm.add_lsl(true, Reg::X1, Reg::X4, Reg::X0, 3);
                        self.asm.ldr(false, Reg::X2, Reg::X1, 0);
                        self.asm.ldr(false, Reg::X3, Reg::X1, 4);
                        self.asm.vins_s_w(VReg::V28, lane_i, Reg::X2);
                        self.asm.vins_s_w(VReg::V29, lane_i, Reg::X3);
                        self.asm.bind(skip);
                    }
                    self.commit_v(dst[0], VReg::V28);
                    self.commit_v(dst[1], VReg::V29);
                }
            }
            Op::Subscript(array, index) => self.emit_subscript(*array, *index, &dst),
            Op::Count(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.ldr(false, Reg::X0, Reg::SP, v.count_off);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(vd, Reg::X0);
                self.commit_v(dst[0], vd);
            }
            Op::Size(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(d0, Reg::X0);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.asm.vucvtf_4s(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.height_off);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X0);
                    self.asm.vucvtf_4s(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.ldr(false, Reg::X0, Reg::SP, v.last_z_off);
                        self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                        let d2 = Self::dst_v(dst[2], VReg::V28);
                        self.asm.vdup_4s_w(d2, Reg::X0);
                        self.asm.vucvtf_4s(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Construct(parts) => {
                // Only converting float-vector constructors reach here (non-converting are aliased).
                for (k, part) in parts.iter().enumerate() {
                    let s = self.vlocs[part.0 as usize][0];
                    let vr = self.read_v(s, VReg::V28);
                    if matches!(self.types[part.0 as usize], Type::Int | Type::Bool) {
                        let vd = Self::dst_v(dst[k], VReg::V28);
                        self.asm.vscvtf_4s(vd, vr);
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
                            let va = self.read_v(s, VReg::V28);
                            if safe {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.asm.vneg_4s(vd, va);
                                self.commit_v(d, vd);
                            } else {
                                self.asm.vneg_4s(VReg::V30, va);
                                self.splat_u32(VReg::V31, 0x8000_0000);
                                self.asm.vcmeq_4s(VReg::V31, va, VReg::V31);
                                self.record_trap_mask(VReg::V31);
                                self.commit_v(d, VReg::V30);
                            }
                        }
                    }
                    UnaryOp::Neg => {
                        for (&d, &s) in dst.iter().zip(&wa) {
                            let va = self.read_v(s, VReg::V28);
                            let vd = Self::dst_v(d, VReg::V28);
                            self.asm.vfneg_4s(vd, va);
                            self.commit_v(d, vd);
                        }
                    }
                    UnaryOp::Not => {
                        let va = self.read_v(wa[0], VReg::V28);
                        let vd = Self::dst_v(dst[0], VReg::V28);
                        if self.mask_bools[id] {
                            self.asm.vmvn_16b(vd, va);
                        } else {
                            self.splat_u32(VReg::V29, 0);
                            self.asm.vcmeq_4s(vd, va, VReg::V29);
                            self.asm.vushr_imm_4s(vd, vd, 31);
                        }
                        self.commit_v(dst[0], vd);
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
                let vi = self.read_v(idx_loc, VReg::V28);
                self.commit_v(dst[0], vi);
            }
            Op::Spend(loop_id) => {
                let ran_loc = self.loop_ran[&loop_id.0];
                self.load_v(VReg::V28, ran_loc);
                if self.counts_work {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(VReg::V28, VReg::V28, va);
                    }
                    self.asm.ldr_q(VReg::V29, Reg::SP, self.work_vec_off);
                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V28);
                    self.asm.str_q(VReg::V29, Reg::SP, self.work_vec_off);
                }
                self.commit_v(dst[0], VReg::V28);
            }
            Op::Look => {
                if self.counts_work {
                    let threshold = entelechy_ir::WORK_BLOCK.min(self.budget.wrapping_add(1));
                    self.asm.ldr_q(VReg::V28, Reg::SP, self.work_vec_off);
                    self.asm.vumaxv_4s(VReg::V29, VReg::V28);
                    self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
                    self.asm.mov_imm32(Reg::X1, threshold);
                    self.asm.cmp(false, Reg::X0, Reg::X1);
                    if self.is_entry {
                        self.asm.b_cond(Cond::Hs, self.bail_lbl);
                    } else {
                        let ok = self.asm.label();
                        self.asm.b_cond(Cond::Lo, ok);
                        self.asm.ldr_q(VReg::V27, Reg::SP, self.all_ones_off);
                        self.asm.bind(ok);
                    }
                }
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.splat_u32(vd, 0);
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
        self.asm.ldr(false, Reg::X0, Reg::X19, offset);
        let vd = Self::dst_v(dst, VReg::V28);
        self.asm.vdup_4s_w(vd, Reg::X0);
        self.commit_v(dst, vd);
    }

    fn emit_call(&mut self, inst_id: u32, callee: usize, args: &[ValueId], dst: &[VLoc]) {
        if !dst.is_empty() && dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
            return;
        }
        let mut arg_off = self.call_arg_off;
        for a in args {
            for &loc in &self.vlocs[a.0 as usize].clone() {
                let vr = self.read_v(loc, VReg::V28);
                self.asm.str_q(vr, Reg::SP, arg_off);
                arg_off += 16;
            }
        }
        self.save_ext_regs(inst_id);
        self.asm.add_signed_imm(
            true,
            Reg::X0,
            Reg::SP,
            i64::from(self.call_arg_off),
            Reg::X16,
        );
        self.asm.add_signed_imm(
            true,
            Reg::X1,
            Reg::SP,
            i64::from(self.call_ret_off),
            Reg::X16,
        );
        let act_off = if self.predicated {
            match self.cur_active {
                VLoc::Stack(off) => off,
                VLoc::Reg(r) => {
                    self.asm.str_q(r, Reg::SP, self.call_active_off);
                    self.call_active_off
                }
                VLoc::Const32(bits) => {
                    self.splat_u32(VReg::V28, bits);
                    self.asm.str_q(VReg::V28, Reg::SP, self.call_active_off);
                    self.call_active_off
                }
            }
        } else {
            self.all_ones_off
        };
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(act_off), Reg::X16);
        self.asm.add_signed_imm(
            true,
            Reg::X3,
            Reg::SP,
            i64::from(self.trap_vec_off),
            Reg::X16,
        );
        self.asm.add_signed_imm(
            true,
            Reg::X4,
            Reg::SP,
            i64::from(self.work_vec_off),
            Reg::X16,
        );
        self.asm.bl(self.vfn_labels[callee]);
        self.restore_ext_regs(inst_id);

        for (k, &d) in dst.iter().enumerate() {
            let vd = Self::dst_v(d, VReg::V28);
            self.asm
                .ldr_q(vd, Reg::SP, self.call_ret_off + (k as i32) * 16);
            self.commit_v(d, vd);
        }
    }

    /// Blends `dst[k] = BSL(V31, true_locs[k], false_locs[k])` for every lane `k`,
    /// skipping no-op lanes (`true_locs[k] == dst[k] && false_locs[k] == dst[k]`)
    /// and staging through `loop_stage_off` if any cross-lane alias exists.
    fn emit_blend_dst(&mut self, true_locs: &[VLoc], false_locs: &[VLoc], dst: &[VLoc]) {
        let has_cross_alias = dst.len() > 1
            && (0..dst.len()).any(|k| {
                (0..dst.len())
                    .any(|j| j != k && (true_locs[j] == dst[k] || false_locs[j] == dst[k]))
            });
        if has_cross_alias {
            for k in 0..dst.len() {
                let vt = self.read_v(true_locs[k], VReg::V28);
                let vf = self.read_v(false_locs[k], VReg::V29);
                self.asm.vmov_16b(VReg::V30, VReg::V31);
                self.asm.vbsl_16b(VReg::V30, vt, vf);
                self.asm
                    .str_q(VReg::V30, Reg::SP, self.loop_stage_off + (k as i32) * 16);
            }
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V28);
                self.asm
                    .ldr_q(vd, Reg::SP, self.loop_stage_off + (k as i32) * 16);
                self.commit_v(d, vd);
            }
        } else {
            for k in 0..dst.len() {
                if true_locs[k] == dst[k] && false_locs[k] == dst[k] {
                    continue;
                }
                if false_locs[k] == dst[k]
                    && let VLoc::Reg(vd) = dst[k]
                {
                    // In-place 1-instruction `BIT Vd, Vt, V31`: Vd = (V31 & Vt) | (!V31 & Vd).
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    self.asm.vbit_16b(vd, vt, VReg::V31);
                } else if true_locs[k] == dst[k]
                    && let VLoc::Reg(vd) = dst[k]
                {
                    // In-place 1-instruction `BIF Vd, Vf, V31`: Vd = (!V31 & Vf) | (V31 & Vd).
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vbif_16b(vd, vf, VReg::V31);
                } else if let VLoc::Reg(vd) = dst[k]
                    && true_locs[k] != dst[k]
                    && false_locs[k] != dst[k]
                {
                    // Direct 2-instruction `VMOV + BSL` into `vd` (no final copy!).
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vmov_16b(vd, VReg::V31);
                    self.asm.vbsl_16b(vd, vt, vf);
                } else {
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vmov_16b(VReg::V30, VReg::V31);
                    self.asm.vbsl_16b(VReg::V30, vt, vf);
                    self.commit_v(dst[k], VReg::V30);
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

        // Fast branchless select for empty or small pure fault-free `if/else`
        // (zero branches, zero `UMAXV`, and ZERO stack mask spills — hits Perlin `slope3`!).
        // When coalesced (`KeepElse`/`KeepThen`) under predication, mask the blend by
        // `cur_active` so inactive lanes preserve `dst` untouched!
        if is_pure_branchless_safe(&then.body, self.types, self.global_safe_arith)
            && is_pure_branchless_safe(&otherwise.body, self.types, self.global_safe_arith)
        {
            self.emit_block(&then.body);
            self.emit_block(&otherwise.body);
            if self.mask_bools[condition.0 as usize] {
                self.load_v(VReg::V31, c_loc);
            } else {
                let vc = self.read_v(c_loc, VReg::V28);
                self.asm.vneg_4s(VReg::V31, vc);
            }
            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            match coalesce {
                Some(CoalesceKind::KeepElse) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(VReg::V31, VReg::V31, va);
                    }
                    self.emit_blend_dst(&tr, dst, dst);
                }
                Some(CoalesceKind::KeepThen) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vbic_16b(VReg::V31, va, VReg::V31);
                    } else {
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                    }
                    self.emit_blend_dst(&er, dst, dst);
                }
                _ => {
                    self.emit_blend_dst(&tr, &er, dst);
                }
            }
            return;
        }

        // Uniform fast path: when `condition` is lane-invariant, all 4 lanes take
        // the exact same arm via a single scalar `CBZ`/`CBNZ` with ZERO `UMAXV`
        // and unchanged `predicated` state! When coalesced (`KeepElse`/`KeepThen`),
        // the keep arm emits ZERO instructions and blends active writes with `cur_active`.
        if self.uniform[condition.0 as usize] {
            let vc = self.read_v(c_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vc, 0);
            if coalesce == Some(CoalesceKind::KeepElse) {
                let done_lbl = self.asm.label();
                self.asm.cbz(false, Reg::X0, done_lbl);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                if self.predicated {
                    if tr.iter().zip(dst).any(|(t, d)| t != d) {
                        self.load_v(VReg::V31, self.cur_active);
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
                self.asm.cbnz(false, Reg::X0, done_lbl);
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if self.predicated {
                    if er.iter().zip(dst).any(|(e, d)| e != d) {
                        self.load_v(VReg::V31, self.cur_active);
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
            self.asm.cbz(false, Reg::X0, else_lbl);

            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &tr);
            self.asm.b(done_lbl);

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
        let cond_mask_reg = if self.mask_bools[condition.0 as usize] {
            self.read_v(c_loc, VReg::V28)
        } else {
            let vc = self.read_v(c_loc, VReg::V28);
            self.asm.vneg_4s(VReg::V28, vc); // `0xFFFF_FFFF` where true, `0` where false
            VReg::V28
        };
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(VReg::V30, va, cond_mask_reg); // then_mask
            if !fast_skip_to_else {
                self.asm.vbic_16b(VReg::V31, va, cond_mask_reg); // else_mask
            }
        } else {
            self.asm.vmov_16b(VReg::V30, cond_mask_reg);
            if !fast_skip_to_else {
                self.asm.vmvn_16b(VReg::V31, cond_mask_reg);
            }
        }

        // Early-break coalesced loop-head pattern (`if broken { pure_then } else { heavy }`):
        // fast-path check `then_mask == 0` skips ALL vector mask spills, keeps `cur_active`
        // directly in its physical register when `VLoc::Reg`, and skips `then` + all blends!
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

                self.asm.vumaxv_4s(VReg::V28, VReg::V30);
                self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
                self.asm.str(false, Reg::X0, Reg::SP, flag_off);
                self.asm.cbz(false, Reg::X0, run_else_lbl);

                // Divergent / broken path: preserve original `r_act` & `then_mask`,
                // narrow `r_act` in place to `else_mask = r_act & ~then_mask`.
                self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
                self.asm.str_q(r_act, Reg::SP, else_mask_off);
                self.asm.vbic_16b(r_act, r_act, VReg::V30);
                self.asm.vumaxv_4s(VReg::V28, r_act);
                self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
                self.asm.cbz(false, Reg::X0, run_then_lbl);

                self.asm.bind(run_else_lbl);
                self.mask_depth = depth + 1;
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.asm.vmov_16b(VReg::V31, r_act);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.ldr(false, Reg::X0, Reg::SP, flag_off);
                self.asm.cbz(false, Reg::X0, done_lbl);

                self.asm.bind(run_then_lbl);
                self.asm.ldr_q(r_act, Reg::SP, else_mask_off);
                self.cur_active = VLoc::Stack(then_mask_off);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                self.emit_blend_dst(&tr, dst, dst);

                self.asm.bind(done_lbl);
                self.predicated = saved_pred;
                self.cur_active = saved_active;
                self.mask_depth = depth;
                return;
            }

            self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
            self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);

            self.predicated = true;
            self.mask_depth = depth + 1;

            let skip_else_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_else_lbl);
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if er.iter().zip(dst).any(|(e, d)| e != d) {
                self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                self.emit_blend_dst(&er, dst, dst);
            }
            self.asm.bind(skip_else_lbl);

            let done_lbl = self.asm.label();
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, done_lbl);
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
            self.asm.bind(done_lbl);

            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;
            return;
        }

        // Fast skip when `otherwise` is empty and NO lane takes `then`!
        if fast_skip_to_else {
            let all_else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V30);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            if coalesce == Some(CoalesceKind::KeepElse) {
                self.asm.cbz(false, Reg::X0, done_lbl);
            } else {
                self.asm.cbz(false, Reg::X0, all_else_lbl);
            }

            self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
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
                    self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                    self.emit_blend_dst(&tr, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                self.emit_blend_dst(&tr, &er, dst);
                self.asm.b(done_lbl);

                self.asm.bind(all_else_lbl);
                self.copy_vlocs_parallel(dst, &er);
                self.asm.bind(done_lbl);
            }
            return;
        }

        // Mirror fast skip when `then` is empty and NO lane takes `otherwise`
        // (hits early-return culling in `eval_splat_alpha` and `neural_demo.render`!).
        let fast_skip_to_then = then.body.is_empty()
            && !otherwise.body.is_empty()
            && !is_branchless_safe(&otherwise.body);
        if fast_skip_to_then {
            let all_then_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            if coalesce == Some(CoalesceKind::KeepThen) {
                self.asm.cbz(false, Reg::X0, done_lbl);
            } else {
                self.asm.cbz(false, Reg::X0, all_then_lbl);
            }

            self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);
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
                    self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                // Blend with `else_mask` so inactive lanes preserve `tr`.
                self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                self.emit_blend_dst(&er, &tr, dst);
                self.asm.b(done_lbl);

                self.asm.bind(all_then_lbl);
                self.copy_vlocs_parallel(dst, &tr);
                self.asm.bind(done_lbl);
            }
            return;
        }

        self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
        self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        // Emit `then` once, skipping via `UMAXV` when no lane is active (unless tiny & pure).
        let skip_then_check = !then.body.is_empty() && !is_branchless_safe(&then.body);
        let skip_then_lbl = self.asm.label();
        if skip_then_check {
            self.asm.vumaxv_4s(VReg::V28, VReg::V30);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_then_lbl);
        }
        self.cur_active = VLoc::Stack(then_mask_off);
        self.emit_block(&then.body);
        if skip_then_check {
            self.asm.bind(skip_then_lbl);
        }

        // Emit `otherwise` once, skipping via `UMAXV` when no lane is active (unless tiny & pure).
        let skip_else_check = !otherwise.body.is_empty() && !is_branchless_safe(&otherwise.body);
        let skip_else_lbl = self.asm.label();
        if skip_else_check {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_else_lbl);
        }
        self.cur_active = VLoc::Stack(else_mask_off);
        self.emit_block(&otherwise.body);
        if skip_else_check {
            self.asm.bind(skip_else_lbl);
        }

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;

        // Blend `dst`: preserve `dst` on keep-arm lanes when coalesced.
        let tr = self.vlocs[then.result.0 as usize].clone();
        let er = self.vlocs[otherwise.result.0 as usize].clone();
        if coalesce == Some(CoalesceKind::KeepThen) {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.emit_blend_dst(&er, dst, dst);
        } else if coalesce == Some(CoalesceKind::KeepElse) {
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
        } else if then.body.is_empty() {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.emit_blend_dst(&er, &tr, dst);
        } else {
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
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
        // Fast path: pure-constant `Op::Match` -> branchless rodata LUT gather!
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

            let vs = self.read_v(self.vlocs[scrutinee.0 as usize][0], VReg::V28);
            self.splat_u32(VReg::V29, lo);
            self.asm.vsub_4s(VReg::V28, vs, VReg::V29);
            self.splat_u32(VReg::V29, span);
            self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);

            self.asm.adr(Reg::X3, lut_lbl);
            let stride = (nwords * 4) as u32;
            let shift = (stride.is_power_of_two() && stride <= 16).then(|| stride.trailing_zeros());
            if self.uniform[scrutinee.0 as usize] {
                self.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
                self.asm.uxtw(Reg::X0, Reg::X0);
                if let Some(s) = shift {
                    self.asm.add_lsl(true, Reg::X2, Reg::X3, Reg::X0, s);
                } else {
                    self.asm.mov_imm32(Reg::X1, stride);
                    self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
                    self.asm.add(true, Reg::X2, Reg::X3, Reg::X0);
                }
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    self.asm.ldr(false, Reg::X1, Reg::X2, (k * 4) as i32);
                    let vd = Self::dst_v(d, VReg::V29);
                    self.asm.vdup_4s_w(vd, Reg::X1);
                    self.commit_v(d, vd);
                }
                return;
            }
            for (k, &d) in dst.iter().enumerate().take(nwords) {
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    if let Some(s) = shift {
                        self.asm.add_lsl(true, Reg::X2, Reg::X3, Reg::X0, s);
                    } else {
                        self.asm.mov_imm32(Reg::X1, stride);
                        self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
                        self.asm.add(true, Reg::X2, Reg::X3, Reg::X0);
                    }
                    self.asm.ldr(false, Reg::X1, Reg::X2, (k * 4) as i32);
                    self.asm.vins_s_w(VReg::V29, lane_i, Reg::X1);
                }
                self.commit_v(d, VReg::V29);
            }
            return;
        }

        // Uniform fast path: when `scrutinee` is lane-invariant, all 4 lanes take
        // the exact same arm via scalar compare-branch with ZERO mask/BSL overhead!
        if self.uniform[scrutinee.0 as usize] {
            let scr_loc = self.vlocs[scrutinee.0 as usize][0];
            let vs = self.read_v(scr_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vs, 0);
            let arm_lbls: Vec<Label> = (0..arms.len()).map(|_| self.asm.label()).collect();
            let done_lbl = self.asm.label();
            for (i, (vals, _)) in arms.iter().enumerate() {
                for &v in vals {
                    if (0..4096).contains(&v) {
                        self.asm.cmp_imm(false, Reg::X0, v as u32);
                    } else {
                        self.asm.mov_imm32(Reg::X1, v as u32);
                        self.asm.cmp(false, Reg::X0, Reg::X1);
                    }
                    self.asm.b_cond(Cond::Eq, arm_lbls[i]);
                }
            }
            self.emit_block(&otherwise.body);
            let ores = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &ores);
            if !arms.is_empty() {
                self.asm.b(done_lbl);
            }
            for (i, (_, arm)) in arms.iter().enumerate() {
                self.asm.bind(arm_lbls[i]);
                self.emit_block(&arm.body);
                let ares = self.vlocs[arm.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &ares);
                if i + 1 < arms.len() {
                    self.asm.b(done_lbl);
                }
            }
            self.asm.bind(done_lbl);
            return;
        }

        // General predicated 4-wide NEON `Op::Match` with coherent `UMAXV` arm skipping!
        let depth = self.mask_depth;
        let rem_mask_off = self.mask_slot(depth, 0);
        let arm_mask_off = self.mask_slot(depth, 1);

        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V28);
            self.asm.str_q(va, Reg::SP, rem_mask_off);
        } else {
            self.asm.ldr_q(VReg::V28, Reg::SP, self.all_ones_off);
            self.asm.str_q(VReg::V28, Reg::SP, rem_mask_off);
        }

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let scr_loc = self.vlocs[scrutinee.0 as usize][0];
        for (vals, arm) in arms {
            let vs = self.read_v(scr_loc, VReg::V28);
            for (vi, &v) in vals.iter().enumerate() {
                self.splat_u32(VReg::V29, v as u32);
                if vi == 0 {
                    self.asm.vcmeq_4s(VReg::V30, vs, VReg::V29);
                } else {
                    self.asm.vcmeq_4s(VReg::V31, vs, VReg::V29);
                    self.asm.vorr_16b(VReg::V30, VReg::V30, VReg::V31);
                }
            }
            self.asm.ldr_q(VReg::V29, Reg::SP, rem_mask_off);
            self.asm.vand_16b(VReg::V31, VReg::V29, VReg::V30); // arm_mask
            self.asm.vbic_16b(VReg::V29, VReg::V29, VReg::V31); // rem_mask &= !arm_mask
            self.asm.str_q(VReg::V29, Reg::SP, rem_mask_off);
            self.asm.str_q(VReg::V31, Reg::SP, arm_mask_off);

            let skip_arm = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_arm);

            self.cur_active = VLoc::Stack(arm_mask_off);
            self.emit_block(&arm.body);
            let res = self.vlocs[arm.result.0 as usize].clone();
            self.asm.ldr_q(VReg::V31, Reg::SP, arm_mask_off);
            for k in 0..dst.len() {
                let va = self.read_v(res[k], VReg::V28);
                let vo = self.read_v(dst[k], VReg::V29);
                self.asm.vmov_16b(VReg::V30, VReg::V31);
                self.asm.vbsl_16b(VReg::V30, va, vo);
                self.commit_v(dst[k], VReg::V30);
            }
            self.asm.bind(skip_arm);
        }

        // Default `otherwise` arm for remaining active lanes.
        let skip_other = self.asm.label();
        self.asm.ldr_q(VReg::V31, Reg::SP, rem_mask_off);
        self.asm.vumaxv_4s(VReg::V28, VReg::V31);
        self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
        self.asm.cbz(false, Reg::X0, skip_other);

        self.cur_active = VLoc::Stack(rem_mask_off);
        self.emit_block(&otherwise.body);
        let res = self.vlocs[otherwise.result.0 as usize].clone();
        self.asm.ldr_q(VReg::V31, Reg::SP, rem_mask_off);
        for k in 0..dst.len() {
            let va = self.read_v(res[k], VReg::V28);
            let vo = self.read_v(dst[k], VReg::V29);
            self.asm.vmov_16b(VReg::V30, VReg::V31);
            self.asm.vbsl_16b(VReg::V30, va, vo);
            self.commit_v(dst[k], VReg::V30);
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
        let ls = self.loop_slots[&id];
        let depth = self.loops.len();
        let idx_gpr = self.loop_idx_gprs.get(depth).copied();
        let init_locs = self.vlocs[init.0 as usize].clone();
        self.copy_vlocs_parallel(dst, &init_locs);
        let uses_index = block_uses_own_index(&body.body)
            || until.is_some_and(|u| block_uses_own_index(&u.body));

        // Fast path: uniform fixed/bounded loop with no `until` — zero per-iteration mask overhead!
        let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
        if until.is_none() && uniform_bound {
            let idx_vec_loc = self
                .loop_idx_vec
                .get(&id)
                .copied()
                .unwrap_or(VLoc::Const32(0));
            if let Some(b_id) = bound {
                let vb = self.read_v(self.vlocs[b_id.0 as usize][0], VReg::V28);
                self.asm.vumov_w_s(Reg::X0, vb, 0);
                self.asm.cmp_imm(false, Reg::X0, 0);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                self.asm.mov_imm32(Reg::X1, count);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
                self.asm.str(false, Reg::X0, Reg::SP, ls.limit_scalar_off);
                if self.counts_work {
                    let ran_loc = self.loop_ran[&id];
                    let vd = Self::dst_v(ran_loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(vd, vd, va);
                    }
                    self.commit_v(ran_loc, vd);
                }
                let done_u = self.asm.label();
                self.asm.cbz(false, Reg::X0, done_u);
                if let Some(r_idx) = idx_gpr {
                    self.asm.mov_imm32(r_idx, 0);
                } else {
                    self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
                }
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                    self.splat_u32(vd, 0);
                    self.commit_v(idx_vec_loc, vd);
                }

                let hdr = self.asm.label();
                self.asm.bind(hdr);
                self.loops.push((dst.to_vec(), idx_vec_loc));
                self.emit_block(&body.body);
                let next_locs = self.vlocs[body.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &next_locs);
                self.loops.pop();

                let r_cnt = if let Some(r_idx) = idx_gpr {
                    self.asm.add_imm(false, r_idx, r_idx, 1);
                    r_idx
                } else {
                    self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                    self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                    self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                    Reg::X0
                };
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, r_cnt);
                    self.commit_v(idx_vec_loc, vd);
                }
                self.asm.ldr(false, Reg::X1, Reg::SP, ls.limit_scalar_off);
                self.asm.cmp(false, r_cnt, Reg::X1);
                self.asm.b_cond(Cond::Lo, hdr);
                self.asm.bind(done_u);
                return;
            }
            if self.counts_work {
                let ran_loc = self.loop_ran[&id];
                let vd = Self::dst_v(ran_loc, VReg::V28);
                self.splat_u32(vd, count);
                if self.predicated {
                    let va = self.read_v(self.cur_active, VReg::V29);
                    self.asm.vand_16b(vd, vd, va);
                }
                self.commit_v(ran_loc, vd);
            }
            if count == 0 {
                return;
            }
            if let Some(r_idx) = idx_gpr {
                self.asm.mov_imm32(r_idx, 0);
            } else {
                self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
            }
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                self.splat_u32(vd, 0);
                self.commit_v(idx_vec_loc, vd);
            }

            let hdr = self.asm.label();
            self.asm.bind(hdr);
            self.loops.push((dst.to_vec(), idx_vec_loc));
            self.emit_block(&body.body);
            let next_locs = self.vlocs[body.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &next_locs);
            self.loops.pop();

            let r_cnt = if let Some(r_idx) = idx_gpr {
                self.asm.add_imm(false, r_idx, r_idx, 1);
                r_idx
            } else {
                self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                Reg::X0
            };
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                self.asm.vdup_4s_w(vd, r_cnt);
                self.commit_v(idx_vec_loc, vd);
            }
            if count < 4096 {
                self.asm.cmp_imm(false, r_cnt, count);
            } else {
                self.asm.mov_imm32(Reg::X1, count);
                self.asm.cmp(false, r_cnt, Reg::X1);
            }
            self.asm.b_cond(Cond::Lo, hdr);
            return;
        }

        // General masked 4-wide NEON loop (`bound` and/or `until`) with register-promoted
        // `active`, `idx_vec`, `limit`, `ran`, and `idx_scalar`!
        let active_loc = self.loop_active[&id];
        let need_idx_vec = uses_index || bound.is_some();
        let idx_vec_loc = self
            .loop_idx_vec
            .get(&id)
            .copied()
            .unwrap_or(VLoc::Const32(0));
        if let Some(r_idx) = idx_gpr {
            self.asm.mov_imm32(r_idx, 0);
        } else {
            self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
        }
        if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, VReg::V28);
            self.splat_u32(vd, 0);
            self.commit_v(idx_vec_loc, vd);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let vd = Self::dst_v(ran_loc, VReg::V28);
            self.splat_u32(vd, 0);
            self.commit_v(ran_loc, vd);
        }

        let exit = self.asm.label();
        if count == 0 {
            self.asm.b(exit);
        }
        let init_act_reg = Self::dst_v(active_loc, VReg::V28);
        if let Some(b_id) = bound {
            let limit_loc = self.loop_limit[&id];
            let vb = self.read_v(self.vlocs[b_id.0 as usize][0], VReg::V28);
            self.splat_u32(VReg::V29, 0);
            let vlim = Self::dst_v(limit_loc, VReg::V30);
            self.asm.vsmax_4s(vlim, vb, VReg::V29);
            self.splat_u32(VReg::V28, count);
            self.asm.vsmin_4s(vlim, vlim, VReg::V28);
            self.commit_v(limit_loc, vlim);
            self.asm.vcmgt_4s(init_act_reg, vlim, VReg::V29);
        } else {
            self.splat_u32(init_act_reg, 0xFFFF_FFFF);
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(init_act_reg, init_act_reg, va);
        }
        self.commit_v(active_loc, init_act_reg);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.cur_active = active_loc;

        let hdr = self.asm.label();
        if until.is_some() {
            // Check initial active mask once before entering loop (`bound == 0` / inactive outer mask).
            self.asm.vumaxv_4s(VReg::V29, init_act_reg);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, exit);
            self.asm.bind(hdr);
        } else {
            self.asm.bind(hdr);
            let va = self.read_v(active_loc, VReg::V28);
            self.asm.vumaxv_4s(VReg::V29, va);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, exit);
        }

        self.loops.push((dst.to_vec(), idx_vec_loc));

        if let Some(u_block) = until {
            self.emit_block(&u_block.body);
            let u_res = u_block.result.0 as usize;
            let stop_mask = if self.mask_bools[u_res] {
                self.read_v(self.vlocs[u_res][0], VReg::V28)
            } else {
                let vu = self.read_v(self.vlocs[u_res][0], VReg::V28);
                self.asm.vneg_4s(VReg::V28, vu);
                VReg::V28
            };
            let va = self.read_v(active_loc, VReg::V29);
            let vd_act = Self::dst_v(active_loc, VReg::V29);
            self.asm.vbic_16b(vd_act, va, stop_mask);
            self.commit_v(active_loc, vd_act);
            self.asm.vumaxv_4s(VReg::V30, vd_act);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V30);
            self.asm.cbz(false, Reg::X0, exit);
        }

        self.emit_block(&body.body);
        let next_locs = self.vlocs[body.result.0 as usize].clone();

        let any_diff = next_locs.iter().zip(dst).any(|(n, d)| n != d);
        if any_diff {
            self.load_v(VReg::V31, active_loc);
            self.emit_blend_dst(&next_locs, dst, dst);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let va = if any_diff {
                VReg::V31
            } else {
                self.read_v(active_loc, VReg::V31)
            };
            let vr = self.read_v(ran_loc, VReg::V28);
            let vd = Self::dst_v(ran_loc, VReg::V28);
            self.asm.vsub_4s(vd, vr, va);
            self.commit_v(ran_loc, vd);
        }
        self.loops.pop();

        let r_cnt = if let Some(r_idx) = idx_gpr {
            self.asm.add_imm(false, r_idx, r_idx, 1);
            r_idx
        } else {
            self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
            self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
            self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
            Reg::X0
        };
        let next_idx_v = if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, VReg::V28);
            self.asm.vdup_4s_w(vd, r_cnt);
            self.commit_v(idx_vec_loc, vd);
            vd
        } else {
            VReg::V28
        };

        if bound.is_some() {
            let limit_loc = self.loop_limit[&id];
            let vlim = self.read_v(limit_loc, VReg::V29);
            self.asm.vcmgt_4s(VReg::V29, vlim, next_idx_v);
            let va = self.read_v(active_loc, VReg::V30);
            let vd_act = Self::dst_v(active_loc, VReg::V30);
            self.asm.vand_16b(vd_act, va, VReg::V29);
            self.commit_v(active_loc, vd_act);
            if until.is_some() {
                self.asm.vumaxv_4s(VReg::V29, vd_act);
                self.asm.fmov_s_to_w(Reg::X1, VReg::V29);
                self.asm.cbz(false, Reg::X1, exit);
            }
        }
        if count < 4096 {
            self.asm.cmp_imm(false, r_cnt, count);
        } else {
            self.asm.mov_imm32(Reg::X1, count);
            self.asm.cmp(false, r_cnt, Reg::X1);
        }
        self.asm.b_cond(Cond::Lo, hdr);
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
                    self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vadd_4s(d, x, y));
                } else {
                    // Checked 4-wide signed add via ARM64 hardware `SQADD.4S` vs `ADD.4S`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vadd_4s(VReg::V30, va, vb);
                        self.asm.vsqadd_4s(VReg::V31, va, vb);
                        self.asm.vcmeq_4s(VReg::V31, VReg::V30, VReg::V31);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31);
                        self.commit_v(d, VReg::V30);
                    }
                }
            }
            BinaryOp::Sub if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vsub_4s(d, x, y));
                } else {
                    // Checked 4-wide signed sub via ARM64 hardware `SQSUB.4S` vs `SUB.4S`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vsub_4s(VReg::V30, va, vb);
                        self.asm.vsqsub_4s(VReg::V31, va, vb);
                        self.asm.vcmeq_4s(VReg::V31, VReg::V30, VReg::V31);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31);
                        self.commit_v(d, VReg::V30);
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
                                Some((sa, c.trailing_zeros()))
                            }
                            (VLoc::Const32(c), _)
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sb, c.trailing_zeros()))
                            }
                            _ => None,
                        };
                        if let Some((sv, sh)) = pow2 {
                            let vx = self.read_v(sv, VReg::V28);
                            if sh == 0 {
                                self.commit_v(d, vx);
                            } else {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.asm.vshl_imm_4s(vd, vx, sh);
                                self.commit_v(d, vd);
                            }
                        } else {
                            let va = self.read_v(sa, VReg::V28);
                            let vb = self.read_v(sb, VReg::V29);
                            let vd = Self::dst_v(d, VReg::V28);
                            self.asm.vmul_4s(vd, va, vb);
                            self.commit_v(d, vd);
                        }
                    }
                } else {
                    // Checked 4-wide signed mul via `SMULL`/`SMULL2` + `UZP1`/`UZP2` + `SSHR #31`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vsmull_2d(VReg::V30, va, vb);
                        self.asm.vsmull2_2d(VReg::V31, va, vb);
                        self.asm.vuzp1_4s(VReg::V28, VReg::V30, VReg::V31); // low 32
                        self.asm.vuzp2_4s(VReg::V29, VReg::V30, VReg::V31); // high 32
                        self.asm.vsshr_imm_4s(VReg::V30, VReg::V28, 31); // sign-ext of low 32
                        self.asm.vcmeq_4s(VReg::V31, VReg::V29, VReg::V30);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31); // clobbers V29 & V31, preserves V28!
                        self.commit_v(d, VReg::V28);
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
                                let va = self.read_v(sa, VReg::V28);
                                self.commit_v(d, va);
                            } else {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.splat_u32(vd, 0);
                                self.commit_v(d, vd);
                            }
                            continue;
                        }
                        if let Some(recipe) = signed_div_magic(divisor) {
                            let va = self.read_v(sa, VReg::V28);
                            match recipe {
                                SignedDivMagic::Pow2Pos { shift } => {
                                    self.asm.vsshr_imm_4s(VReg::V29, va, 31);
                                    self.asm.vushr_imm_4s(VReg::V29, VReg::V29, 32 - shift);
                                    self.asm.vadd_4s(VReg::V29, va, VReg::V29);
                                    self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    if op == BinaryOp::Rem {
                                        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, shift);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V29);
                                    }
                                }
                                SignedDivMagic::Pow2Neg { shift } => {
                                    self.asm.vsshr_imm_4s(VReg::V29, va, 31);
                                    self.asm.vushr_imm_4s(VReg::V29, VReg::V29, 32 - shift);
                                    self.asm.vadd_4s(VReg::V29, va, VReg::V29);
                                    self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    if op == BinaryOp::Div {
                                        self.asm.vneg_4s(VReg::V29, VReg::V29);
                                    } else {
                                        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, shift);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V29);
                                    }
                                }
                                SignedDivMagic::Magic {
                                    multiplier,
                                    shift,
                                    add_dividend,
                                    sub_dividend,
                                } => {
                                    self.splat_u32(VReg::V29, multiplier as u32);
                                    self.asm.vsmull_2d(VReg::V30, va, VReg::V29);
                                    self.asm.vsmull2_2d(VReg::V31, va, VReg::V29);
                                    self.asm.vuzp2_4s(VReg::V29, VReg::V30, VReg::V31);
                                    if add_dividend {
                                        self.asm.vadd_4s(VReg::V29, VReg::V29, va);
                                    }
                                    if sub_dividend {
                                        self.asm.vsub_4s(VReg::V29, VReg::V29, va);
                                    }
                                    if shift > 0 {
                                        self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    }
                                    self.asm.vushr_imm_4s(VReg::V30, VReg::V29, 31);
                                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
                                    if op == BinaryOp::Rem {
                                        self.splat_u32(VReg::V30, divisor as u32);
                                        self.asm.vmul_4s(VReg::V30, VReg::V29, VReg::V30);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V30);
                                    }
                                }
                            }
                            self.commit_v(d, VReg::V29);
                            continue;
                        }
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    if both_uniform {
                        self.asm.vumov_w_s(Reg::X0, va, 0);
                        self.asm.vumov_w_s(Reg::X1, vb, 0);
                        if op == BinaryOp::Div {
                            self.asm.sdiv(false, Reg::X0, Reg::X0, Reg::X1);
                        } else {
                            self.asm.sdiv(false, Reg::X2, Reg::X0, Reg::X1);
                            self.asm.msub(false, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
                        }
                        self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                    } else {
                        for lane_i in 0..4u32 {
                            self.asm.vumov_w_s(Reg::X0, va, lane_i);
                            self.asm.vumov_w_s(Reg::X1, vb, lane_i);
                            if op == BinaryOp::Div {
                                self.asm.sdiv(false, Reg::X0, Reg::X0, Reg::X1);
                            } else {
                                self.asm.sdiv(false, Reg::X2, Reg::X0, Reg::X1);
                                self.asm.msub(false, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
                            }
                            self.asm.vins_s_w(VReg::V30, lane_i, Reg::X0);
                        }
                    }
                    self.commit_v(d, VReg::V30);
                    if !safe {
                        // Record trap if `b == 0 || (a == i32::MIN && b == -1)`.
                        self.splat_u32(VReg::V30, 0x8000_0000);
                        self.asm.vcmeq_4s(VReg::V30, va, VReg::V30);
                        self.splat_u32(VReg::V31, 0xFFFF_FFFF);
                        self.asm.vcmeq_4s(VReg::V31, vb, VReg::V31);
                        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
                        self.splat_u32(VReg::V31, 0);
                        self.asm.vcmeq_4s(VReg::V31, vb, VReg::V31);
                        self.asm.vorr_16b(VReg::V31, VReg::V31, VReg::V30);
                        self.record_trap_mask(VReg::V31);
                    }
                }
            }
            BinaryOp::Add => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfadd_4s(d, x, y)),
            BinaryOp::Sub => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfsub_4s(d, x, y)),
            BinaryOp::Mul => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfmul_4s(d, x, y)),
            BinaryOp::Div => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfdiv_4s(d, x, y)),
            BinaryOp::Rem => {
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if both_uniform {
                        self.save_ext_regs(id.0);
                        let va = self.read_v(sa, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V28, va);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.fmov_reg(false, VReg::V29, vb);
                        self.asm.fmov_reg(false, VReg::V0, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V1, VReg::V29);
                        self.asm
                            .call_abs(crate::entelechy_jit_fmodf as *const () as usize);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                        continue;
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    self.asm.str_q(va, Reg::SP, self.math_a_off);
                    self.asm.str_q(vb, Reg::SP, self.math_b_off);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X0,
                        Reg::SP,
                        i64::from(self.math_a_off),
                        Reg::X16,
                    );
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::SP,
                        i64::from(self.math_b_off),
                        Reg::X16,
                    );
                    self.call_ext(id.0, crate::entelechy_jit_fmod4f as *const () as usize);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let va = self.read_v(wa[0], VReg::V28);
                let vb = self.read_v(wb[0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                if ta.is_int_kind() {
                    match op {
                        BinaryOp::Less => self.asm.vcmgt_4s(vd, vb, va),
                        BinaryOp::LessEqual => self.asm.vcmge_4s(vd, vb, va),
                        BinaryOp::Greater => self.asm.vcmgt_4s(vd, va, vb),
                        _ => self.asm.vcmge_4s(vd, va, vb),
                    }
                } else {
                    match op {
                        BinaryOp::Less => self.asm.vfcmgt_4s(vd, vb, va),
                        BinaryOp::LessEqual => self.asm.vfcmge_4s(vd, vb, va),
                        BinaryOp::Greater => self.asm.vfcmgt_4s(vd, va, vb),
                        _ => self.asm.vfcmge_4s(vd, va, vb),
                    }
                }
                if !self.mask_bools[id.0 as usize] {
                    self.asm.vushr_imm_4s(vd, vd, 31);
                }
                self.commit_v(dst[0], vd);
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let float_cmp = ta.is_float_kind();
                if wa.len() == 1 {
                    let va = self.read_v(wa[0], VReg::V28);
                    let vb = self.read_v(wb[0], VReg::V29);
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    if float_cmp {
                        self.asm.vfcmeq_4s(vd, va, vb);
                    } else {
                        self.asm.vcmeq_4s(vd, va, vb);
                    }
                    if op == BinaryOp::NotEqual {
                        self.asm.vmvn_16b(vd, vd);
                    }
                    if !self.mask_bools[id.0 as usize] {
                        self.asm.vushr_imm_4s(vd, vd, 31);
                    }
                    self.commit_v(dst[0], vd);
                    return;
                }
                self.splat_u32(VReg::V30, 0xFFFF_FFFF);
                for (&sa, &sb) in wa.iter().zip(&wb) {
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    if float_cmp {
                        self.asm.vfcmeq_4s(VReg::V28, va, vb);
                    } else {
                        self.asm.vcmeq_4s(VReg::V28, va, vb);
                    }
                    self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V28);
                }
                if op == BinaryOp::NotEqual {
                    self.asm.vmvn_16b(VReg::V30, VReg::V30);
                }
                let vd = Self::dst_v(dst[0], VReg::V30);
                if self.mask_bools[id.0 as usize] {
                    self.commit_v(dst[0], VReg::V30);
                } else {
                    self.asm.vushr_imm_4s(vd, VReg::V30, 31);
                    self.commit_v(dst[0], vd);
                }
            }
            BinaryOp::And | BinaryOp::BitAnd => {
                self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vand_16b(d, x, y))
            }
            BinaryOp::Or | BinaryOp::BitOr => {
                self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vorr_16b(d, x, y))
            }
            BinaryOp::BitXor => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.veor_16b(d, x, y)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let sh = bits & 31;
                        let va = self.read_v(sa, VReg::V28);
                        if sh == 0 {
                            self.commit_v(d, va);
                        } else {
                            let vd = Self::dst_v(d, VReg::V28);
                            match op {
                                BinaryOp::Shl => self.asm.vshl_imm_4s(vd, va, sh),
                                BinaryOp::Shr => self.asm.vsshr_imm_4s(vd, va, sh),
                                _ => self.asm.vushr_imm_4s(vd, va, sh),
                            }
                            self.commit_v(d, vd);
                        }
                        continue;
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.splat_u32(VReg::V30, 31);
                    self.asm.vand_16b(VReg::V30, vb, VReg::V30);
                    match op {
                        BinaryOp::Shl => self.asm.vsshl_4s(vd, va, VReg::V30),
                        BinaryOp::Shr => {
                            self.asm.vneg_4s(VReg::V30, VReg::V30);
                            self.asm.vsshl_4s(vd, va, VReg::V30);
                        }
                        _ => {
                            self.asm.vneg_4s(VReg::V30, VReg::V30);
                            self.asm.vushl_4s(vd, va, VReg::V30);
                        }
                    }
                    self.commit_v(d, vd);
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
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    match intrinsic {
                        Intrinsic::Floor => self.asm.vfrintm_4s(vd, va),
                        Intrinsic::Ceil => self.asm.vfrintp_4s(vd, va),
                        Intrinsic::Round => self.asm.vfrintn_4s(vd, va),
                        Intrinsic::Trunc => self.asm.vfrintz_4s(vd, va),
                        _ => self.asm.vfsqrt_4s(vd, va),
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Fract => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.asm.vfrintm_4s(VReg::V29, va);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vfsub_4s(vd, va, VReg::V29);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vabs_4s(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vfabs_4s(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Sign if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vcmgt_4s(VReg::V30, va, VReg::V29);
                    self.asm.vcmgt_4s(VReg::V31, VReg::V29, va);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vsub_4s(vd, VReg::V31, VReg::V30);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Sign => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vfcmgt_4s(VReg::V30, va, VReg::V29);
                    self.asm.vfcmgt_4s(VReg::V31, VReg::V29, va);
                    self.splat_u32(VReg::V28, (-1.0f32).to_bits());
                    self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V29);
                    self.splat_u32(VReg::V28, 1.0f32.to_bits());
                    self.asm.vbsl_16b(VReg::V30, VReg::V28, VReg::V31);
                    self.commit_v(d, VReg::V30);
                }
            }
            Intrinsic::Fma => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, a, b, c| {
                    s.asm.vmov_16b(VReg::V31, c);
                    s.asm.vfmla_4s(VReg::V31, a, b);
                    s.asm.vmov_16b(d, VReg::V31);
                });
            }
            Intrinsic::AddWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vadd_4s(d, x, y)),
            Intrinsic::SubWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsub_4s(d, x, y)),
            Intrinsic::MulWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vmul_4s(d, x, y)),
            Intrinsic::Popcount => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vcnt_16b(VReg::V29, va);
                self.asm.vuaddlp_8h(VReg::V29, VReg::V29);
                self.asm.vuaddlp_4s(vd, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Clz => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vclz_4s(vd, va);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Ctz => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vrev32_16b(VReg::V29, va);
                self.asm.vrbit_16b(VReg::V29, VReg::V29);
                self.asm.vclz_4s(vd, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                self.splat_u32(VReg::V30, 31);
                self.asm.vand_16b(VReg::V30, vb, VReg::V30); // s = b & 31
                self.splat_u32(VReg::V31, 32);
                self.asm.vsub_4s(VReg::V31, VReg::V31, VReg::V30); // 32 - s
                self.splat_u32(VReg::V29, 31);
                self.asm.vand_16b(VReg::V31, VReg::V31, VReg::V29); // r = (32 - s) & 31
                if intrinsic == Intrinsic::Rotl {
                    self.asm.vushl_4s(VReg::V29, va, VReg::V30); // a << s
                    self.asm.vneg_4s(VReg::V31, VReg::V31);
                    self.asm.vushl_4s(VReg::V30, va, VReg::V31); // a >>> r
                } else {
                    self.asm.vneg_4s(VReg::V30, VReg::V30);
                    self.asm.vushl_4s(VReg::V29, va, VReg::V30); // a >>> s
                    self.asm.vushl_4s(VReg::V30, va, VReg::V31); // a << r
                }
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vorr_16b(vd, VReg::V29, VReg::V30);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Mulhi | Intrinsic::Umulhi => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                if intrinsic == Intrinsic::Mulhi {
                    self.asm.vsmull_2d(VReg::V30, va, vb);
                    self.asm.vsmull2_2d(VReg::V31, va, vb);
                } else {
                    self.asm.vumull_2d(VReg::V30, va, vb);
                    self.asm.vumull2_2d(VReg::V31, va, vb);
                }
                self.asm.vuzp2_4s(vd, VReg::V30, VReg::V31);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                if !safe {
                    self.asm.vdup_4s_w(VReg::V30, Reg::XZR);
                    self.asm.vcmeq_4s(VReg::V31, vb, VReg::V30);
                    self.record_trap_mask(VReg::V31);
                }
                let vd = Self::dst_v(dst[0], VReg::V30);
                self.asm.vmov_16b(VReg::V28, va);
                self.asm.vmov_16b(VReg::V29, vb);
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.vumov_w_s(Reg::X1, VReg::V29, lane_i);
                    self.asm.udiv(false, Reg::X2, Reg::X0, Reg::X1);
                    if intrinsic == Intrinsic::Urem {
                        self.asm.msub(false, Reg::X2, Reg::X2, Reg::X1, Reg::X0);
                    }
                    self.asm.vins_s_w(vd, lane_i, Reg::X2);
                }
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Ult => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vcmhi_4s(vd, vb, va);
                if !self.mask_bools[id.0 as usize] {
                    self.asm.vushr_imm_4s(vd, vd, 31);
                }
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Min if is_int0 => {
                self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsmin_4s(d, x, y))
            }
            Intrinsic::Max if is_int0 => {
                self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsmax_4s(d, x, y))
            }
            Intrinsic::Min => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vfminnm_4s(d, x, y)),
            Intrinsic::Max => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vfmaxnm_4s(d, x, y)),
            Intrinsic::Clamp if is_int0 => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, v, lo, hi| {
                    s.asm.vsmax_4s(VReg::V31, v, lo);
                    s.asm.vsmin_4s(d, VReg::V31, hi);
                });
            }
            Intrinsic::Clamp => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, v, lo, hi| {
                    s.asm.vfmaxnm_4s(VReg::V31, v, lo);
                    s.asm.vfminnm_4s(d, VReg::V31, hi);
                });
            }
            Intrinsic::Mix => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, a, b, t| {
                    s.asm.vfsub_4s(VReg::V31, b, a);
                    s.asm.vfmul_4s(VReg::V31, VReg::V31, t);
                    s.asm.vfadd_4s(d, a, VReg::V31);
                });
            }
            Intrinsic::Step => {
                self.zip2(&w[0], &w[1], dst, |s, d, edge, x| {
                    s.asm.vfcmge_4s(VReg::V30, x, edge);
                    s.splat_u32(VReg::V31, 1.0f32.to_bits());
                    s.splat_u32(d, 0);
                    s.asm.vbsl_16b(VReg::V30, VReg::V31, d);
                    s.asm.vmov_16b(d, VReg::V30);
                });
            }
            Intrinsic::Smoothstep => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, lo, hi, x| {
                    s.asm.vfsub_4s(VReg::V31, x, lo);
                    s.asm.vfsub_4s(VReg::V29, hi, lo);
                    s.asm.vfdiv_4s(VReg::V28, VReg::V31, VReg::V29);
                    s.splat_u32(VReg::V29, 0);
                    s.splat_u32(VReg::V30, 1.0f32.to_bits());
                    s.asm.vfmaxnm_4s(VReg::V28, VReg::V28, VReg::V29);
                    s.asm.vfminnm_4s(VReg::V28, VReg::V28, VReg::V30);
                    s.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V28);
                    s.splat_u32(VReg::V30, 2.0f32.to_bits());
                    s.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V28);
                    s.splat_u32(VReg::V31, 3.0f32.to_bits());
                    s.asm.vfsub_4s(VReg::V30, VReg::V31, VReg::V30);
                    s.asm.vfmul_4s(d, VReg::V29, VReg::V30);
                });
            }
            Intrinsic::ToFloat => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    if matches!(
                        self.types[args[0].0 as usize].scalar(),
                        Some(Type::Int | Type::Bool)
                    ) {
                        self.asm.vscvtf_4s(vd, va);
                    } else {
                        self.asm.vmov_16b(vd, va);
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::ToInt => {
                let from_float = self.types[args[0].0 as usize].is_float_kind();
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    if from_float {
                        self.asm.vfcvtzs_4s(vd, va);
                    } else {
                        self.asm.vmov_16b(vd, va);
                    }
                    self.commit_v(d, vd);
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
                    let s_addr = scalar_unary_addr(intrinsic);
                    for (&d, &s) in dst.iter().zip(&w[0]) {
                        self.save_ext_regs(id.0);
                        let va = self.read_v(s, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V0, va);
                        self.asm.call_abs(s_addr);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = unary4_addr(intrinsic);
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.asm.str_q(va, Reg::SP, self.math_a_off);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X0,
                        Reg::SP,
                        i64::from(self.math_a_off),
                        Reg::X16,
                    );
                    self.call_ext(id.0, addr);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let both_uniform =
                    self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                if both_uniform {
                    let s_addr = if intrinsic == Intrinsic::Pow {
                        crate::entelechy_jit_powf as *const () as usize
                    } else {
                        crate::entelechy_jit_atan2f as *const () as usize
                    };
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        self.save_ext_regs(id.0);
                        let va = self.read_v(sa, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V28, va);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.fmov_reg(false, VReg::V29, vb);
                        self.asm.fmov_reg(false, VReg::V0, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V1, VReg::V29);
                        self.asm.call_abs(s_addr);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = if intrinsic == Intrinsic::Pow {
                    crate::entelechy_jit_pow4f as *const () as usize
                } else {
                    crate::entelechy_jit_atan2_4f as *const () as usize
                };
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    self.asm.str_q(va, Reg::SP, self.math_a_off);
                    self.asm.str_q(vb, Reg::SP, self.math_b_off);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X0,
                        Reg::SP,
                        i64::from(self.math_a_off),
                        Reg::X16,
                    );
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::SP,
                        i64::from(self.math_b_off),
                        Reg::X16,
                    );
                    self.call_ext(id.0, addr);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            _ => unreachable!("ineligible intrinsic"),
        }
    }

    fn emit_sample(&mut self, input: u32, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let elem_bytes = (self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words()
            * enc.bytes()) as u32;

        if enc == Encoding::Word && (1..=4).contains(&dst.len()) {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.add_imm(false, Reg::X0, Reg::X23, 3);
            self.asm.ldr(false, Reg::X1, Reg::SP, v.last_x_off);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.b_cond(Cond::Hi, slow_lbl);

            self.asm.ldr(false, Reg::X2, Reg::SP, v.row_off);
            self.asm.add(false, Reg::X2, Reg::X2, Reg::X23);
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X2, v, elem_bytes);
            self.emit_ld_n(Reg::X4, dst);
            self.asm.b(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_sample_indices(v);
            self.gather_4_elements(input, v, enc, 0, true, dst);
            self.asm.bind(done_lbl);
            return;
        }

        self.compute_sample_indices(v);
        self.gather_4_elements(input, v, enc, 0, true, dst);
    }

    /// Computes `base_reg += u64(idx_reg) * elem_bytes` using compile-time shift when power of 2.
    fn emit_index_ptr(&mut self, base_reg: Reg, idx_reg: Reg, v: SimdView, elem_bytes: u32) {
        self.asm.uxtw(idx_reg, idx_reg);
        if elem_bytes.is_power_of_two() && elem_bytes <= 16 {
            self.asm.add_lsl(
                true,
                base_reg,
                base_reg,
                idx_reg,
                elem_bytes.trailing_zeros(),
            );
        } else {
            self.asm.ldr(false, Reg::X3, Reg::SP, v.element_off);
            self.asm.umull(idx_reg, idx_reg, Reg::X3);
            self.asm.add(true, base_reg, base_reg, idx_reg);
        }
    }

    fn emit_ld_n(&mut self, ptr_reg: Reg, dst: &[VLoc]) {
        match dst.len() {
            1 => {
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.ld1_4s(d0, ptr_reg);
                self.commit_v(dst[0], d0);
            }
            2 => {
                self.asm.ld2_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
            }
            3 => {
                self.asm.ld3_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
                self.commit_v(dst[2], VReg::V30);
            }
            4 => {
                self.asm.ld4_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
                self.commit_v(dst[2], VReg::V30);
                self.commit_v(dst[3], VReg::V31);
            }
            _ => unreachable!(),
        }
    }

    fn compute_sample_indices(&mut self, v: SimdView) {
        self.asm.ldr_q(VReg::V28, Reg::SP, self.x_vec_off);
        self.asm.ldr(false, Reg::X0, Reg::SP, v.last_x_off);
        self.asm.vdup_4s_w(VReg::V29, Reg::X0);
        self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);
        self.asm.ldr(false, Reg::X0, Reg::SP, v.row_off);
        self.asm.vdup_4s_w(VReg::V29, Reg::X0);
        self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
    }

    fn compute_at_indices(&mut self, id: ValueId, v: SimdView, address: ValueId) {
        let addr_ty = self.types[address.0 as usize];
        let addr = self.vlocs[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                if !self.predicated && self.safety.in_bounds_rows_at.contains(&id) {
                    self.load_v(VReg::V28, addr[0]);
                } else {
                    let va = self.read_v(addr[0], VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vsmax_4s(VReg::V28, va, VReg::V29);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.count_off);
                    self.asm.sub_imm(false, Reg::X0, Reg::X0, 1);
                    self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                    self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);
                }
            }
            Type::Vec2 | Type::Vec3 => {
                let vx = self.read_v(addr[0], VReg::V28);
                self.asm.vfrintm_4s(VReg::V28, vx);
                self.asm.vfcvtzu_4s(VReg::V28, VReg::V28);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.last_x_off);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);

                let vy = self.read_v(addr[1], VReg::V29);
                self.asm.vfrintm_4s(VReg::V29, vy);
                self.asm.vfcvtzu_4s(VReg::V29, VReg::V29);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.last_y_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.vumin_4s(VReg::V29, VReg::V29, VReg::V30);

                if addr_ty == Type::Vec3 {
                    let vz = self.read_v(addr[2], VReg::V30);
                    self.asm.vfrintm_4s(VReg::V30, vz);
                    self.asm.vfcvtzu_4s(VReg::V30, VReg::V30);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.last_z_off);
                    self.asm.vdup_4s_w(VReg::V31, Reg::X0);
                    self.asm.vumin_4s(VReg::V30, VReg::V30, VReg::V31);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.height_off);
                    self.asm.vdup_4s_w(VReg::V31, Reg::X0);
                    self.asm.vmul_4s(VReg::V30, VReg::V30, VReg::V31);
                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.vmul_4s(VReg::V29, VReg::V29, VReg::V30);
                self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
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
        let arr_locs = self.vlocs[array.0 as usize].clone();
        let idx_loc = self.vlocs[index.0 as usize][0];

        // 1. Compile-time constant index: zero memory traffic, direct register copy!
        if let VLoc::Const32(bits) = idx_loc {
            let clamped = (bits as i32).clamp(0, (count - 1) as i32) as usize;
            let start = clamped * elem_lanes;
            self.copy_vlocs_parallel(dst, &arr_locs[start..start + elem_lanes]);
            return;
        }

        // 2. Compile-time constant array: PC-relative rodata table (0 stack bytes)!
        if let Some(&lbl) = self.const_array_labels.get(&array.0) {
            let elem_bytes = (elem_lanes * 4) as u32;
            self.asm.adr(Reg::X4, lbl);
            if self.uniform[index.0 as usize] {
                let vi = self.read_v(idx_loc, VReg::V28);
                self.asm.vumov_w_s(Reg::X0, vi, 0);
                self.asm.cmp_imm(false, Reg::X0, 0);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                self.asm.mov_imm32(Reg::X1, (count - 1) as u32);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
                self.asm.uxtw(Reg::X0, Reg::X0);
                self.asm.mov_imm32(Reg::X1, elem_bytes);
                self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                self.asm.add(true, Reg::X4, Reg::X4, Reg::X0);
                for (k, &d) in dst.iter().enumerate() {
                    self.asm.ldr(false, Reg::X2, Reg::X4, (k * 4) as i32);
                    let vd = Self::dst_v(d, VReg::V29);
                    self.asm.vdup_4s_w(vd, Reg::X2);
                    self.commit_v(d, vd);
                }
            } else {
                let vi = self.read_v(idx_loc, VReg::V28);
                self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
                self.asm.vsmax_4s(VReg::V28, vi, VReg::V29);
                self.splat_u32(VReg::V29, (count - 1) as u32);
                self.asm.vsmin_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.mov_imm32(Reg::X1, elem_bytes);
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                    self.asm.add(true, Reg::X5, Reg::X4, Reg::X0);
                    for (k, &d) in dst.iter().enumerate() {
                        self.asm.ldr(false, Reg::X2, Reg::X5, (k * 4) as i32);
                        match d {
                            VLoc::Reg(r) => self.asm.vins_s_w(r, lane_i, Reg::X2),
                            VLoc::Stack(off) => {
                                self.asm
                                    .str(false, Reg::X2, Reg::SP, off + (lane_i as i32) * 4);
                            }
                            VLoc::Const32(_) => unreachable!(),
                        }
                    }
                }
            }
            return;
        }

        // 3. Dynamic array: materialize contiguously into `subscript_slot_off`, then index.
        let base = self.subscript_slot_off;
        for (j, &loc) in arr_locs.iter().enumerate() {
            let vr = self.read_v(loc, VReg::V28);
            self.asm.str_q(vr, Reg::SP, base + (j as i32) * 16);
        }
        let elem_stride = (elem_lanes * 16) as u32;
        self.asm
            .add_signed_imm(true, Reg::X4, Reg::SP, i64::from(base), Reg::X16);
        if self.uniform[index.0 as usize] {
            let vi = self.read_v(idx_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vi, 0);
            self.asm.cmp_imm(false, Reg::X0, 0);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
            self.asm.mov_imm32(Reg::X1, (count - 1) as u32);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.mov_imm32(Reg::X1, elem_stride);
            self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
            self.asm.add(true, Reg::X4, Reg::X4, Reg::X0);
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V29);
                self.asm.ldr_q(vd, Reg::X4, (k * 16) as i32);
                self.commit_v(d, vd);
            }
        } else {
            let vi = self.read_v(idx_loc, VReg::V28);
            self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
            self.asm.vsmax_4s(VReg::V28, vi, VReg::V29);
            self.splat_u32(VReg::V29, (count - 1) as u32);
            self.asm.vsmin_4s(VReg::V28, VReg::V28, VReg::V29);
            self.asm.mov_imm32(Reg::X1, elem_stride);
            for lane_i in 0..4u32 {
                self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                self.asm.uxtw(Reg::X0, Reg::X0);
                self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                self.asm.add(true, Reg::X5, Reg::X4, Reg::X0);
                let lane_byte = (lane_i as i32) * 4;
                for (k, &d) in dst.iter().enumerate() {
                    self.asm
                        .ldr(false, Reg::X2, Reg::X5, (k as i32) * 16 + lane_byte);
                    match d {
                        VLoc::Reg(r) => self.asm.vins_s_w(r, lane_i, Reg::X2),
                        VLoc::Stack(off) => {
                            self.asm.str(false, Reg::X2, Reg::SP, off + lane_byte);
                        }
                        VLoc::Const32(_) => unreachable!(),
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
        // single unsigned bounds check + direct hardware `LD1/LD2/LD4`!
        if self.is_entry
            && enc == Encoding::Word
            && self.types[address.0 as usize] == Type::Vec2
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4)
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
        {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            if dx == 0 {
                self.asm.mov(false, Reg::X0, Reg::X23);
            } else {
                self.asm
                    .add_signed_imm(false, Reg::X0, Reg::X23, i64::from(dx), Reg::X16);
            }
            self.asm.ldr(false, Reg::X1, Reg::SP, v.stencil_excl_off);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.b_cond(Cond::Hs, slow_lbl);

            if dy == 0 {
                self.asm.ldr(false, Reg::X1, Reg::SP, v.row_off);
            } else {
                self.asm.ldr(false, Reg::X1, Reg::SP, self.y_vec_off);
                self.asm
                    .add_signed_imm(false, Reg::X1, Reg::X1, i64::from(dy), Reg::X16);
                self.asm.cmp_imm(false, Reg::X1, 0);
                self.asm.csel(false, Reg::X1, Reg::X1, Reg::XZR, Cond::Gt);
                self.asm.ldr(false, Reg::X2, Reg::SP, v.last_y_off);
                self.asm.cmp(false, Reg::X1, Reg::X2);
                self.asm.csel(false, Reg::X1, Reg::X1, Reg::X2, Cond::Lo);
                self.asm.ldr(false, Reg::X2, Reg::SP, v.width_off);
                self.asm.mul(false, Reg::X1, Reg::X1, Reg::X2);
            }
            self.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            let elem_bytes = (port_words * 4) as u32;
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X0, v, elem_bytes);
            self.emit_ld_n(Reg::X4, dst);
            self.asm.b(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_at_indices(id, v, address);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }
        // Ultra-fast uniform scalar load + `LD1R.4S` for 1D uniform addresses
        // (hits every scanline register, `ProjectedSplat`, and OAM read!).
        if self.uniform[address.0 as usize] && self.types[address.0 as usize] == Type::Int {
            let addr_loc = self.vlocs[address.0 as usize][0];
            let in_bounds = !self.predicated && self.safety.in_bounds_rows_at.contains(&id);
            match addr_loc {
                VLoc::Const32(bits) => {
                    let idx = (bits as i32).max(0) as u32;
                    self.asm.mov_imm32(Reg::X0, idx);
                }
                _ => {
                    let va = self.read_v(addr_loc, VReg::V28);
                    self.asm.vumov_w_s(Reg::X0, va, 0);
                    if !in_bounds {
                        self.asm.cmp_imm(false, Reg::X0, 0);
                        self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                    }
                }
            }
            if !in_bounds {
                self.asm.ldr(false, Reg::X1, Reg::SP, v.count_off);
                self.asm.sub_imm(false, Reg::X1, Reg::X1, 1);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
            }

            let port_words = self.module.manifest.inputs[input as usize]
                .ty
                .schema
                .value_words();
            let elem_bytes = (port_words * enc.bytes()) as u32;
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X0, v, elem_bytes);

            let unit = enc.bytes() as i32;
            if enc == Encoding::Word {
                // Single-instruction NEON load-and-replicate (`LD1R {Vd.4S}, [X4], #4`):
                // zero GP->NEON cross-domain penalty (2x faster for 12-float `ProjectedSplat`!).
                for (k, &d) in dst.iter().enumerate() {
                    let vd = Self::dst_v(d, VReg::V29);
                    if k + 1 < dst.len() {
                        self.asm.ld1r_4s_post4(vd, Reg::X4);
                    } else {
                        self.asm.ld1r_4s(vd, Reg::X4);
                    }
                    self.commit_v(d, vd);
                }
                return;
            }
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = (k as i32) * unit;
                match enc {
                    Encoding::Word => self.asm.ldr(false, Reg::X2, Reg::X4, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => self.asm.ldrb(Reg::X2, Reg::X4, comp_off),
                    Encoding::I8 | Encoding::Snorm8 => self.asm.ldrsb(Reg::X2, Reg::X4, comp_off),
                    Encoding::U16 | Encoding::Unorm16 => self.asm.ldrh(Reg::X2, Reg::X4, comp_off),
                    Encoding::I16 => self.asm.ldrsh(Reg::X2, Reg::X4, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                let vd = Self::dst_v(d, VReg::V29);
                self.asm.vdup_4s_w(vd, Reg::X2);
                match enc {
                    Encoding::Unorm8 => {
                        self.asm.vucvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::UNORM8.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                    }
                    Encoding::Unorm16 => {
                        self.asm.vucvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::UNORM16.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                    }
                    Encoding::Snorm8 => {
                        self.asm.vscvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::SNORM8.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                        self.splat_u32(VReg::V30, (-1.0f32).to_bits());
                        self.asm.vfmaxnm_4s(vd, vd, VReg::V30);
                    }
                    _ => {}
                }
                self.commit_v(d, vd);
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

    /// Computes exact Entelechy `linear_axis` on `val_loc` with `last_off` and stores
    /// `(lower_i32x4, upper_i32x4, weight_f32x4)` into the 3 consecutive 16B slots at `out_off`.
    fn emit_linear_axis(&mut self, val_loc: VLoc, last_off: i32, out_off: i32) {
        let v = self.read_v(val_loc, VReg::V28);
        // `ord = (v == v)`, `sub = v - 0.5`, `t = bsl(ord, sub, 0.0)`
        self.asm.vfcmeq_4s(VReg::V30, v, v);
        self.splat_u32(VReg::V29, 0.5f32.to_bits());
        self.asm.vfsub_4s(VReg::V29, v, VReg::V29);
        self.splat_u32(VReg::V31, 0);
        self.asm.vbsl_16b(VReg::V30, VReg::V29, VReg::V31); // V30 = t

        self.asm.vfrintm_4s(VReg::V28, VReg::V30); // V28 = fl = floor(t)
        self.asm.vfcvtzu_4s(VReg::V29, VReg::V28); // V29 = fcvtzu(fl)
        self.asm.ldr(false, Reg::X0, Reg::SP, last_off);
        self.asm.vdup_4s_w(VReg::V31, Reg::X0); // V31 = last_v4
        self.asm.vumin_4s(VReg::V29, VReg::V29, VReg::V31); // V29 = lower
        self.asm.str_q(VReg::V29, Reg::SP, out_off);

        // `below = (last > lower) >> 31`; `upper = lower + below`
        self.asm.vcmhi_4s(VReg::V31, VReg::V31, VReg::V29);
        self.asm.vushr_imm_4s(VReg::V31, VReg::V31, 31);
        self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V31);
        self.asm.str_q(VReg::V29, Reg::SP, out_off + 16);

        // `diff = t - fl`; clamp to `[0.0, 1.0]` preserving NaN semantics, then `if t < 0 { 0 } else { c1 }`.
        self.asm.vfsub_4s(VReg::V28, VReg::V30, VReg::V28); // diff
        self.splat_u32(VReg::V31, 0); // 0.0
        self.asm.vfcmgt_4s(VReg::V29, VReg::V31, VReg::V28); // lt0 = (0 > diff)
        self.asm.vbsl_16b(VReg::V29, VReg::V31, VReg::V28); // c0
        self.splat_u32(VReg::V28, 1.0f32.to_bits()); // 1.0
        self.asm.vfcmgt_4s(VReg::V31, VReg::V29, VReg::V28); // gt1 = (c0 > 1.0)
        self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V29); // c1
        self.splat_u32(VReg::V28, 0); // 0.0
        self.asm.vfcmgt_4s(VReg::V29, VReg::V28, VReg::V30); // neg = (0 > t)
        self.asm.vbsl_16b(VReg::V29, VReg::V28, VReg::V31); // weight
        self.asm.str_q(VReg::V29, Reg::SP, out_off + 32);
    }

    fn emit_at_linear(
        &mut self,
        inst_id: u32,
        input: u32,
        position: ValueId,
        ty: Type,
        dst: &[VLoc],
    ) {
        let enc = port_encoding(self.module, input);
        let pos_ty = self.types[position.0 as usize];
        let words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();

        // Fast inline 4-wide NEON 1D/2D/3D linear/bilinear/trilinear sampling with
        // zero-weight corner skipping + contiguous `LD1..4`!
        if can_inline_linear(enc, pos_ty, ty, words) {
            let v = self.views[input as usize].expect("settled view");
            let pos = self.vlocs[position.0 as usize].clone();
            let base = self.linear_2d_off;
            // Layout at `base` (17 * 16 = 272 B):
            //   +0: x0, +16: x1, +32: fx
            //   +48: y0/r0, +64: y1/r1, +80: fy
            //   +96: corner_w, +112: xw0
            //   +128..+176: sum[0..4] (up to 4 components)
            //   +192: z0/l0, +208: z1/l1, +224: fz
            //   +240: yw0, +256: zw0
            self.emit_linear_axis(pos[0], v.last_x_off, base);
            self.splat_u32(VReg::V29, 1.0f32.to_bits());
            self.asm.ldr_q(VReg::V28, Reg::SP, base + 32); // fx
            self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
            self.asm.str_q(VReg::V28, Reg::SP, base + 112); // xw0

            if pos_ty != Type::Float {
                self.emit_linear_axis(pos[1], v.last_y_off, base + 48);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 48);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 48); // r0 = y0 * width
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 64);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 64); // r1 = y1 * width
                self.splat_u32(VReg::V29, 1.0f32.to_bits());
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 80); // fy
                self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
                self.asm.str_q(VReg::V28, Reg::SP, base + 240); // yw0 = 1.0 - fy
            }
            if pos_ty == Type::Vec3 {
                self.emit_linear_axis(pos[2], v.last_z_off, base + 192);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.ldr(false, Reg::X1, Reg::SP, v.height_off);
                self.asm.mul(false, Reg::X0, Reg::X0, Reg::X1); // width * height
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 192);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 192); // l0 = z0 * w * h
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 208);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 208); // l1 = z1 * w * h
                self.splat_u32(VReg::V29, 1.0f32.to_bits());
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 224); // fz
                self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
                self.asm.str_q(VReg::V28, Reg::SP, base + 256); // zw0 = 1.0 - fz
            }

            // Initialize `sum[0..words]` = 0.0.
            self.splat_u32(VReg::V28, 0);
            let ncomp = dst.len();
            for k in 0..ncomp {
                self.asm
                    .str_q(VReg::V28, Reg::SP, base + 128 + (k as i32) * 16);
            }

            // `(x_off, opt_r_off, opt_l_off, wx_off, opt_wy_off, opt_wz_off)` in exact
            // `entelechy_jit_linear` summation & FP multiplication order.
            type LinearCorner = (i32, Option<i32>, Option<i32>, i32, Option<i32>, Option<i32>);
            let corners: Vec<LinearCorner> = match pos_ty {
                Type::Float => vec![
                    (base, None, None, base + 112, None, None),
                    (base + 16, None, None, base + 32, None, None),
                ],
                Type::Vec2 => vec![
                    (
                        base,
                        Some(base + 48),
                        None,
                        base + 112,
                        Some(base + 240),
                        None,
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        None,
                        base + 32,
                        Some(base + 240),
                        None,
                    ),
                    (
                        base,
                        Some(base + 64),
                        None,
                        base + 112,
                        Some(base + 80),
                        None,
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        None,
                        base + 32,
                        Some(base + 80),
                        None,
                    ),
                ],
                _ => vec![
                    (
                        base,
                        Some(base + 48),
                        Some(base + 192),
                        base + 112,
                        Some(base + 240),
                        Some(base + 256),
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        Some(base + 192),
                        base + 32,
                        Some(base + 240),
                        Some(base + 256),
                    ),
                    (
                        base,
                        Some(base + 64),
                        Some(base + 192),
                        base + 112,
                        Some(base + 80),
                        Some(base + 256),
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        Some(base + 192),
                        base + 32,
                        Some(base + 80),
                        Some(base + 256),
                    ),
                    (
                        base,
                        Some(base + 48),
                        Some(base + 208),
                        base + 112,
                        Some(base + 240),
                        Some(base + 224),
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        Some(base + 208),
                        base + 32,
                        Some(base + 240),
                        Some(base + 224),
                    ),
                    (
                        base,
                        Some(base + 64),
                        Some(base + 208),
                        base + 112,
                        Some(base + 80),
                        Some(base + 224),
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        Some(base + 208),
                        base + 32,
                        Some(base + 80),
                        Some(base + 224),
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
                self.asm.ldr_q(VReg::V28, Reg::SP, wx_off);
                if let Some(wy) = wy_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, wy);
                    self.asm.vfmul_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                if let Some(wz) = wz_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, wz);
                    self.asm.vfmul_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                self.asm.str_q(VReg::V28, Reg::SP, base + 96);

                // For 1D/2D sampling skip zero-weight corners completely; for 3D
                // warped volumes run straight branchless gathers to avoid 16
                // mispredicted branches per trilinear read (preserving NaN-safe BSL).
                let skip_corner = self.asm.label();
                if check_skip_and_contig {
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vfcmeq_4s(VReg::V29, VReg::V28, VReg::V29);
                    self.asm.vmvn_16b(VReg::V29, VReg::V29); // active = (w != 0.0)
                    self.asm.vumaxv_4s(VReg::V30, VReg::V29);
                    self.asm.fmov_s_to_w(Reg::X0, VReg::V30);
                    self.asm.cbz(false, Reg::X0, skip_corner);
                }

                // Compute `idx = l + r + x` into `V28` and fetch via `gather_4_elements`.
                self.asm.ldr_q(VReg::V28, Reg::SP, x_off);
                if let Some(r) = r_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, r);
                    self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                if let Some(l) = l_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, l);
                    self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                self.gather_4_elements(input, v, enc, 0, check_skip_and_contig, &tmp_locs[..ncomp]);

                // Accumulate `sum[k] = bsl(w != 0.0, sum[k] + val[k] * w, sum[k])`.
                self.asm.ldr_q(VReg::V31, Reg::SP, base + 96); // w
                self.splat_u32(VReg::V29, 0);
                self.asm.vfcmeq_4s(VReg::V29, VReg::V31, VReg::V29);
                self.asm.vmvn_16b(VReg::V29, VReg::V29); // active
                for (k, &tmp_loc) in tmp_locs.iter().enumerate().take(ncomp) {
                    let sum_off = base + 128 + (k as i32) * 16;
                    let val_v = self.read_v(tmp_loc, VReg::V28);
                    self.asm.vfmul_4s(VReg::V28, val_v, VReg::V31);
                    self.asm.ldr_q(VReg::V30, Reg::SP, sum_off);
                    self.asm.vfadd_4s(VReg::V28, VReg::V30, VReg::V28);
                    self.asm.vmov_16b(VReg::V31, VReg::V29);
                    self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V30);
                    self.asm.str_q(VReg::V31, Reg::SP, sum_off);
                    if k + 1 < ncomp {
                        self.asm.ldr_q(VReg::V31, Reg::SP, base + 96);
                    }
                }
                if check_skip_and_contig {
                    self.asm.bind(skip_corner);
                }
            }

            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V28);
                self.asm.ldr_q(vd, Reg::SP, base + 128 + (k as i32) * 16);
                self.commit_v(d, vd);
            }
            return;
        }

        // Fallback: 1D/3D/F16 `AtLinear` via 4 calls to `entelechy_jit_linear`.
        let pos = self.vlocs[position.0 as usize].clone();
        let vx = self.read_v(pos[0], VReg::V28);
        self.asm.str_q(vx, Reg::SP, self.linear_save_x_off);
        if pos_ty != Type::Float {
            let vy = self.read_v(pos[1], VReg::V28);
            self.asm.str_q(vy, Reg::SP, self.linear_save_y_off);
        }
        if pos_ty == Type::Vec3 {
            let vz = self.read_v(pos[2], VReg::V28);
            self.asm.str_q(vz, Reg::SP, self.linear_save_z_off);
        }

        let ncomp = dst.len();
        for lane_i in 0..4u32 {
            let lane_off = (lane_i as i32) * 4;
            self.save_ext_regs(inst_id);
            self.asm
                .ldr_fp(false, VReg::V0, Reg::SP, self.linear_save_x_off + lane_off);
            if pos_ty != Type::Float {
                self.asm
                    .ldr_fp(false, VReg::V1, Reg::SP, self.linear_save_y_off + lane_off);
            } else {
                self.asm.fmov_imm32(VReg::V1, 0);
            }
            if pos_ty == Type::Vec3 {
                self.asm
                    .ldr_fp(false, VReg::V2, Reg::SP, self.linear_save_z_off + lane_off);
            } else {
                self.asm.fmov_imm32(VReg::V2, 0);
            }
            self.asm.mov(true, Reg::X0, Reg::X19);
            self.asm.mov_imm32(Reg::X1, input);
            self.asm.add_signed_imm(
                true,
                Reg::X2,
                Reg::SP,
                i64::from(self.linear_tmp_off),
                Reg::X16,
            );
            self.asm
                .call_abs(crate::entelechy_jit_linear as *const () as usize);
            self.restore_ext_regs(inst_id);

            for (k, &d) in dst.iter().enumerate().take(ncomp) {
                self.asm.ldr(
                    false,
                    Reg::X0,
                    Reg::SP,
                    self.linear_tmp_off + (k as i32) * 4,
                );
                match d {
                    VLoc::Stack(off) => {
                        self.asm.str(false, Reg::X0, Reg::SP, off + lane_off);
                    }
                    VLoc::Reg(r) => {
                        self.asm.vins_s_w(r, lane_i, Reg::X0);
                    }
                    VLoc::Const32(_) => unreachable!(),
                }
            }
        }
    }

    /// Gathers 4 elements whose clamped linear indices are in `V28`.
    ///
    /// When `check_contig` is true for `Encoding::Word` with `extra_byte_off == 0`
    /// and `1..=4` components, tests `[i0, i0+1, i0+2, i0+3]` at runtime and uses
    /// a single hardware `LD1..LD4` de-interleaving load whenever contiguous!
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
        self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);

        let can_contig = check_contig
            && enc == Encoding::Word
            && extra_byte_off == 0
            && dst.len() == port_words
            && (1..=4).contains(&dst.len());
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();
        if can_contig {
            self.asm.vdup_4s_lane(VReg::V29, VReg::V28, 0);
            self.asm.ldr_q(VReg::V30, Reg::SP, self.ramp_vec_off);
            self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
            self.asm.vcmeq_4s(VReg::V29, VReg::V28, VReg::V29);
            self.asm.vuminv_4s(VReg::V29, VReg::V29);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, slow_lbl);

            // Fast path: 1 base pointer + 1 hardware `LD1..LD4`!
            self.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
            self.asm.mov(true, Reg::X1, Reg::X4);
            self.emit_index_ptr(Reg::X1, Reg::X0, v, elem_bytes);
            self.emit_ld_n(Reg::X1, dst);
            self.asm.b(done_lbl);
            self.asm.bind(slow_lbl);
        }

        // Slow path: precompute the 4 element base pointers once into `X6..X9`!
        let ptr_regs = [Reg::X6, Reg::X7, Reg::X8, Reg::X9];
        let pow2_shift =
            (elem_bytes.is_power_of_two() && elem_bytes <= 16).then(|| elem_bytes.trailing_zeros());
        if pow2_shift.is_none() {
            self.asm.ldr(false, Reg::X5, Reg::SP, v.element_off);
        }
        for (lane_i, &pr) in ptr_regs.iter().enumerate() {
            self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i as u32);
            self.asm.uxtw(Reg::X0, Reg::X0);
            if let Some(s) = pow2_shift {
                self.asm.add_lsl(true, pr, Reg::X4, Reg::X0, s);
            } else {
                self.asm.umull(Reg::X0, Reg::X0, Reg::X5);
                self.asm.add(true, pr, Reg::X4, Reg::X0);
            }
        }

        let unit = enc.bytes() as i32;
        for (k, &d) in dst.iter().enumerate() {
            let comp_off = extra_byte_off + (k as i32) * unit;
            for (lane_i, &pr) in ptr_regs.iter().enumerate() {
                match enc {
                    Encoding::Word => self.asm.ldr(false, Reg::X2, pr, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => self.asm.ldrb(Reg::X2, pr, comp_off),
                    Encoding::I8 | Encoding::Snorm8 => self.asm.ldrsb(Reg::X2, pr, comp_off),
                    Encoding::U16 | Encoding::Unorm16 => self.asm.ldrh(Reg::X2, pr, comp_off),
                    Encoding::I16 => self.asm.ldrsh(Reg::X2, pr, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                self.asm.vins_s_w(VReg::V29, lane_i as u32, Reg::X2);
            }
            match enc {
                Encoding::Unorm8 => {
                    self.asm.vucvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::UNORM8.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                Encoding::Unorm16 => {
                    self.asm.vucvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::UNORM16.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                Encoding::Snorm8 => {
                    self.asm.vscvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::SNORM8.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                    self.splat_u32(VReg::V30, (-1.0f32).to_bits());
                    self.asm.vfmaxnm_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                _ => {}
            }
            self.commit_v(d, VReg::V29);
        }

        if can_contig {
            self.asm.bind(done_lbl);
        }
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

fn scalar_unary_addr(intrinsic: Intrinsic) -> usize {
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
