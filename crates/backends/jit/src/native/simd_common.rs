//! Shared architecture-independent analysis and metadata for first-party
//! native SPMD SIMD backends (AArch64 4-wide NEON and x86-64 AVX2/SSE4.1).

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{BinaryOp, Function, Instruction, Intrinsic, Module, Op, UnaryOp};

use crate::layout::{self, ConstMatchTable, const_match_table, field_offset, holds_wide};
use crate::native::analysis::{
    can_inline_linear, collect_constants, collect_global_safe_ints, collect_mask_bools,
    collect_stencil_2d, collect_types, collect_uniform_vals, port_encoding,
};

#[derive(Clone, Copy)]
pub(crate) struct SimdLoopSlots {
    pub(crate) idx_scalar_off: i32,
    pub(crate) limit_scalar_off: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoalesceKind {
    /// `otherwise` is empty and matches `dst` (modulo `until`-guarded zero lane).
    KeepElse,
    /// `then` is empty and matches `dst` (modulo `until`-guarded zero lane).
    KeepThen,
    /// `then` is tiny & pure, `otherwise` is heavy and writes directly into `dst`;
    /// execute `otherwise` first, skip `then` + blend when `then_mask == 0`.
    PureThenHeavyElse,
}

#[derive(Clone, Copy)]
pub(crate) struct SimdView {
    pub(crate) words_off: i32,
    pub(crate) element_off: i32,
    pub(crate) width_off: i32,
    pub(crate) height_off: i32,
    pub(crate) last_x_off: i32,
    pub(crate) last_y_off: i32,
    pub(crate) last_z_off: i32,
    pub(crate) count_off: i32,
    pub(crate) row_off: i32,
    pub(crate) stencil_excl_off: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdFnKind {
    Entry,
    Helper(usize),
}

pub(crate) struct FnMeta {
    pub(crate) types: Vec<Type>,
    pub(crate) uniform: Vec<bool>,
    pub(crate) mask_bools: Vec<bool>,
    pub(crate) global_safe_arith: HashSet<u32>,
    pub(crate) global_safe_div: HashSet<u32>,
    pub(crate) stencil_2d: HashMap<u32, (i32, i32)>,
    pub(crate) read_inputs: HashSet<u32>,
    pub(crate) const_tables: HashMap<u32, ConstMatchTable>,
    pub(crate) const_arrays: HashMap<u32, Vec<u32>>,
    pub(crate) max_subscript_lanes: usize,
    pub(crate) loop_ids: Vec<u32>,
    pub(crate) max_cf_depth: usize,
    pub(crate) has_inline_linear_2d: bool,
    pub(crate) max_fallback_linear_words: usize,
    pub(crate) max_call_arg_lanes: usize,
    pub(crate) max_call_ret_lanes: usize,
    pub(crate) max_loop_carried_lanes: usize,
    pub(crate) has_trap: bool,
}

pub(crate) fn analyze_function(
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
                    BinaryOp::Equal | BinaryOp::NotEqual
                        if !ta.is_float_kind() && !ta.is_int_kind() && ta != Type::Bool =>
                    {
                        return Err((
                            "simd_struct_eq",
                            "mixed-type equality uses scalar path".into(),
                        ));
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
pub(crate) fn is_pure_branchless_safe(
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

pub(crate) fn is_branchless_safe(body: &[Instruction]) -> bool {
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

/// Returns whether `body` reads `Op::Index` belonging to its immediately
/// enclosing `Op::Loop` (recursing into `If`/`Match`, stopping at nested `Loop`).
pub(crate) fn block_uses_own_index(body: &[Instruction]) -> bool {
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
            } if arms.iter().any(|(_, arm)| block_uses_own_index(&arm.body))
                || block_uses_own_index(&otherwise.body) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Returns `Some(lane_idx)` when `until` directly extracts a single carried
/// scalar lane (e.g. compiler-lowered early-`break` flag `carried.1`) so every
/// active lane entering the loop body is guaranteed `carried[lane_idx] == 0`.
pub(crate) fn until_zero_lane(
    until: &entelechy_ir::Block,
    module: &Module,
    types: &[Type],
) -> Option<usize> {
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

pub(crate) fn unary4_addr(intrinsic: Intrinsic) -> usize {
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

#[cfg(all(
    not(target_arch = "wasm32"),
    any(target_arch = "x86_64", feature = "aot-compile")
))]
pub(crate) fn unary8_addr(intrinsic: Intrinsic) -> Option<usize> {
    match intrinsic {
        Intrinsic::Sin => Some(crate::entelechy_jit_sin8f as *const () as usize),
        Intrinsic::Cos => Some(crate::entelechy_jit_cos8f as *const () as usize),
        Intrinsic::Exp => Some(crate::entelechy_jit_exp8f as *const () as usize),
        Intrinsic::Exp2 => Some(crate::entelechy_jit_exp2_8f as *const () as usize),
        Intrinsic::Log => Some(crate::entelechy_jit_log8f as *const () as usize),
        _ => None,
    }
}

pub(crate) fn scalar_unary_addr(intrinsic: Intrinsic) -> usize {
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
