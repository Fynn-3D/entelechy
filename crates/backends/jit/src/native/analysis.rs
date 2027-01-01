//! Architecture-independent IR analyses shared across native JIT backends
//! (`aarch64` and `x86_64`):
//!
//! - Signed 32-bit constant division/remainder strength reduction (`SignedDivMagic`
//!   via Granlund–Montgomery / *Hacker's Delight* magic multipliers and signed
//!   power-of-two bias shifts);
//! - Row-invariant LICM analysis (`pure_row_inv_functions`, `collect_row_invariant`)
//!   for hoisting `y`/`z`-only scanline computations above the horizontal `x` loop;
//! - Lane-uniform value propagation (`collect_uniform_vals`) across 4-wide SPMD quads;
//! - Common IR walks (`collect_types`, `collect_constants`, `collect_called_fns`,
//!   `find_divergent_wide_loop`).

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{BinaryOp, Block, Function, Instruction, Intrinsic, Module, Op, Step, UnaryOp};

use crate::layout::{self, holds_wide};

// -----------------------------------------------------------------------------
// Signed 32-Bit Constant Division / Remainder Strength Reduction
// -----------------------------------------------------------------------------

/// Strength-reduced recipe for truncating signed 32-bit `n / d` and `n % d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SignedDivMagic {
    /// `d = 2^shift` (`1 <= shift <= 30`):
    /// `bias = (n >> 31) >>> (32 - shift)`, `q = (n + bias) >> shift`.
    Pow2Pos { shift: u32 },
    /// `d = -(2^shift)` (`1 <= shift <= 30`):
    /// compute `q_pos` for `2^shift`, then `q = -q_pos`.
    Pow2Neg { shift: u32 },
    /// General non-power-of-2 constant (`|d| >= 3`):
    /// - `q = mulhs(n, multiplier)` (`high 32 bits of (n as i64) * (multiplier as i64)`)
    /// - if `add_dividend`: `q = q.wrapping_add(n)` (for `d > 0` with `m < 0`)
    /// - if `sub_dividend`: `q = q.wrapping_sub(n)` (for `d < 0` with `m > 0`)
    /// - `q = q >> shift` (arithmetic right shift)
    /// - `q = q.wrapping_add((q as u32 >> 31) as i32)`
    Magic {
        multiplier: i32,
        shift: u32,
        add_dividend: bool,
        sub_dividend: bool,
    },
}

/// Computes the exact Granlund–Montgomery / *Hacker's Delight* (Ch. 10)
/// strength-reduction recipe for signed 32-bit division by constant `d`.
///
/// Returns `None` for `d == 0`, `1`, `-1`, or `i32::MIN` (which are either
/// trivial or need special overflow handling).
pub(crate) fn signed_div_magic(d: i32) -> Option<SignedDivMagic> {
    if matches!(d, 0 | 1 | -1 | i32::MIN) {
        return None;
    }
    let ad = d.unsigned_abs();
    if ad.is_power_of_two() {
        let shift = ad.trailing_zeros();
        return Some(if d > 0 {
            SignedDivMagic::Pow2Pos { shift }
        } else {
            SignedDivMagic::Pow2Neg { shift }
        });
    }

    // *Hacker's Delight* 2nd ed., Fig. 10-1 (`magic(int d)`).
    let two31: u32 = 0x8000_0000;
    let t = two31.wrapping_add((d as u32) >> 31);
    let anc = t.wrapping_sub(1).wrapping_sub(t % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31.wrapping_sub(q1.wrapping_mul(anc));
    let mut q2 = two31 / ad;
    let mut r2 = two31.wrapping_sub(q2.wrapping_mul(ad));

    loop {
        p += 1;
        q1 = q1.wrapping_shl(1);
        r1 = r1.wrapping_shl(1);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_shl(1);
        r2 = r2.wrapping_shl(1);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad.wrapping_sub(r2);
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }

    let mut mag = q2.wrapping_add(1) as i32;
    if d < 0 {
        mag = mag.wrapping_neg();
    }
    let shift = p - 32;
    let add_dividend = d > 0 && mag < 0;
    let sub_dividend = d < 0 && mag > 0;
    Some(SignedDivMagic::Magic {
        multiplier: mag,
        shift,
        add_dividend,
        sub_dividend,
    })
}

// -----------------------------------------------------------------------------
// Row-Invariant LICM & Uniform Value Analysis
// -----------------------------------------------------------------------------

/// Row-invariant values safe to evaluate once per scanline before a `Map`
/// kernel's horizontal `x` loop.
pub(crate) struct RowInvariantPlan {
    /// Top-level instruction `ValueId`s hoisted above the `x` loop.
    pub(crate) hoisted: HashSet<u32>,
    /// `Op::Extract(coord/icoord, 1 | 2)` ids mapped to `(axis 1|2, is_int)`.
    pub(crate) coord_yz: HashMap<u32, (u32, bool)>,
}

/// Returns whether `inst` cannot trap or fail at runtime given `safety` and
/// path-insensitive global interval proofs.
fn op_is_fault_free(
    inst: &Instruction,
    types: &[Type],
    safety: &entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &HashSet<u32>,
    global_safe_div: &HashSet<u32>,
) -> bool {
    match &inst.op {
        Op::Unary(UnaryOp::Neg, a) => {
            !types[a.0 as usize].is_int_kind()
                || safety.no_overflow_int.contains(&inst.id)
                || global_safe_arith.contains(&inst.id.0)
        }
        Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, a, b) => {
            let int_like = types[a.0 as usize].is_int_kind() || types[b.0 as usize].is_int_kind();
            !int_like
                || safety.no_overflow_int.contains(&inst.id)
                || global_safe_arith.contains(&inst.id.0)
        }
        Op::Binary(BinaryOp::Div | BinaryOp::Rem, a, b) => {
            let int_like = types[a.0 as usize].is_int_kind() || types[b.0 as usize].is_int_kind();
            !int_like
                || safety.safe_div_rem.contains(&inst.id)
                || global_safe_div.contains(&inst.id.0)
        }
        Op::Intrinsic(Intrinsic::Udiv | Intrinsic::Urem, _) => {
            safety.safe_div_rem.contains(&inst.id)
        }
        _ => true,
    }
}

/// Evaluates pure, fault-free 0-argument helper functions whose bodies fold
/// strictly to compile-time 32-bit constant words (e.g. `fn b_oam() -> Int { 0x0800 }`).
///
/// Folding these constant helpers directly into `Loc::Const32` / `VLoc::Const32`
/// eliminates millions of trivial helper calls per frame and removes spurious
/// call-clobber register barriers inside hot scalar and 4-wide SIMD loops.
pub(crate) fn collect_const_fn_words(module: &Module) -> Vec<Option<Vec<u32>>> {
    let n = module.functions.len();
    let mut out: Vec<Option<Vec<u32>>> = vec![None; n];
    if n == 0 {
        return out;
    }

    let eval_fn = |func: &Function, known_fns: &[Option<Vec<u32>>]| -> Option<Vec<u32>> {
        if !func.args.is_empty() || func.results.len() != 1 {
            return None;
        }
        let ret_ty = func.result_type();
        if holds_wide(module, ret_ty) || layout::lanes(module, ret_ty).is_empty() {
            return None;
        }
        let mut vals: HashMap<u32, (Type, Vec<u32>)> = HashMap::new();
        for inst in &func.body {
            let id = inst.id.0;
            if holds_wide(module, inst.ty) {
                return None;
            }
            let words = match &inst.op {
                Op::Const(v) => v.words(),
                Op::Call(callee, args) if args.is_empty() => {
                    known_fns.get(*callee as usize)?.as_ref()?.clone()
                }
                Op::Unary(UnaryOp::Neg, a) if inst.ty == Type::Int => {
                    let (_, wa) = vals.get(&a.0)?;
                    vec![(wa[0] as i32).checked_neg()? as u32]
                }
                Op::Binary(op, a, b) if inst.ty == Type::Int => {
                    let (ta, wa) = vals.get(&a.0)?;
                    let (tb, wb) = vals.get(&b.0)?;
                    if *ta != Type::Int || *tb != Type::Int {
                        return None;
                    }
                    let x = wa[0] as i32;
                    let y = wb[0] as i32;
                    let r = match op {
                        BinaryOp::Add => x.checked_add(y)?,
                        BinaryOp::Sub => x.checked_sub(y)?,
                        BinaryOp::Mul => x.checked_mul(y)?,
                        BinaryOp::BitAnd => x & y,
                        BinaryOp::BitOr => x | y,
                        BinaryOp::BitXor => x ^ y,
                        BinaryOp::Shl => x.wrapping_shl((y as u32) & 31),
                        BinaryOp::Shr => x.wrapping_shr((y as u32) & 31),
                        BinaryOp::Ushr => ((x as u32).wrapping_shr((y as u32) & 31)) as i32,
                        _ => return None,
                    };
                    vec![r as u32]
                }
                Op::Construct(parts) => {
                    let needs_cvt = inst.ty.components().is_some()
                        && parts.iter().any(|p| {
                            vals.get(&p.0)
                                .is_none_or(|(t, _)| matches!(*t, Type::Int | Type::Bool))
                        });
                    if needs_cvt {
                        return None;
                    }
                    let mut w = Vec::new();
                    for p in parts {
                        w.extend_from_slice(&vals.get(&p.0)?.1);
                    }
                    w
                }
                Op::Extract(src, comp) => {
                    let (src_ty, sw) = vals.get(&src.0)?;
                    let nlanes = layout::lanes(module, inst.ty).len();
                    let (start, len) = match *src_ty {
                        Type::Struct(si) => {
                            (layout::field_offset(module, si, *comp as usize), nlanes)
                        }
                        other if other.order().is_some() => {
                            let ord = usize::from(other.order().unwrap_or(1));
                            (*comp as usize * ord, ord)
                        }
                        _ => (*comp as usize, 1),
                    };
                    sw.get(start..start + len)?.to_vec()
                }
                _ => return None,
            };
            vals.insert(id, (inst.ty, words));
        }
        vals.remove(&func.results[0].0).map(|(_, w)| w)
    };

    for _ in 0..n.min(8) {
        let mut changed = false;
        for (idx, func) in module.functions.iter().enumerate() {
            if out[idx].is_some() {
                continue;
            }
            if let Some(words) = eval_fn(func, &out) {
                out[idx] = Some(words);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out
}

/// Identifies helper functions that are pure, fault-free, and independent of `x`
/// (safe to hoist above `Map`'s horizontal loop and to propagate `uniform`).
pub(crate) fn pure_row_inv_functions(
    module: &Module,
    safety: &entelechy_ir::proof::SafetyFacts,
) -> Vec<bool> {
    fn body_pure(
        body: &[Instruction],
        types: &[Type],
        fn_safety: &entelechy_ir::proof::FunctionSafety,
        global_safe_arith: &HashSet<u32>,
        global_safe_div: &HashSet<u32>,
        pure_fns: &[bool],
    ) -> bool {
        for inst in body {
            if !op_is_fault_free(inst, types, fn_safety, global_safe_arith, global_safe_div) {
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
                    if !op.blocks().iter().all(|b| {
                        body_pure(
                            &b.body,
                            types,
                            fn_safety,
                            global_safe_arith,
                            global_safe_div,
                            pure_fns,
                        )
                    }) {
                        return false;
                    }
                }
            }
        }
        true
    }

    let mut pure = Vec::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        let mut types = vec![Type::Float; func.slot_count()];
        collect_types(&func.body, &mut types);
        let (ga, gd) = collect_global_safe_ints(module, func, &types);
        let ok = body_pure(&func.body, &types, &safety.functions[idx], &ga, &gd, &pure);
        pure.push(ok);
    }
    pure
}

/// Computes top-level row-invariant instructions of a `Map` entry function that
/// are safe to evaluate once per scanline before the horizontal `x` loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_row_invariant(
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &HashSet<u32>,
    global_safe_div: &HashSet<u32>,
    pure_fns: &[bool],
    types: &[Type],
    max_total_words: usize,
) -> RowInvariantPlan {
    // Cap hoisted footprint so scanline hoisting never inflates stack frames.
    const MAX_INST_WORDS: usize = 48;

    #[allow(clippy::too_many_arguments)]
    fn block_ok(
        block: &Block,
        known: &HashSet<u32>,
        types: &[Type],
        safety: &entelechy_ir::proof::FunctionSafety,
        global_safe_arith: &HashSet<u32>,
        global_safe_div: &HashSet<u32>,
        pure_fns: &[bool],
    ) -> bool {
        let mut local = known.clone();
        for inst in &block.body {
            if !inst_ok(
                inst,
                &local,
                types,
                safety,
                global_safe_arith,
                global_safe_div,
                pure_fns,
            ) {
                return false;
            }
            local.insert(inst.id.0);
        }
        local.contains(&block.result.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn inst_ok(
        inst: &Instruction,
        known: &HashSet<u32>,
        types: &[Type],
        safety: &entelechy_ir::proof::FunctionSafety,
        global_safe_arith: &HashSet<u32>,
        global_safe_div: &HashSet<u32>,
        pure_fns: &[bool],
    ) -> bool {
        if !op_is_fault_free(inst, types, safety, global_safe_arith, global_safe_div) {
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
                    && block_ok(
                        then,
                        known,
                        types,
                        safety,
                        global_safe_arith,
                        global_safe_div,
                        pure_fns,
                    )
                    && block_ok(
                        otherwise,
                        known,
                        types,
                        safety,
                        global_safe_arith,
                        global_safe_div,
                        pure_fns,
                    )
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                known.contains(&scrutinee.0)
                    && arms.iter().all(|(_, b)| {
                        block_ok(
                            b,
                            known,
                            types,
                            safety,
                            global_safe_arith,
                            global_safe_div,
                            pure_fns,
                        )
                    })
                    && block_ok(
                        otherwise,
                        known,
                        types,
                        safety,
                        global_safe_arith,
                        global_safe_div,
                        pure_fns,
                    )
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

    let mut coord_ids = HashSet::new();
    let mut icoord_ids = HashSet::new();
    let mut hoisted = HashSet::new();
    let mut coord_yz = HashMap::new();
    let mut total_words = 0usize;

    for inst in &func.body {
        let id = inst.id.0;
        if matches!(inst.op, Op::Coord) {
            coord_ids.insert(id);
            continue;
        }
        if let Op::Intrinsic(Intrinsic::ToInt, args) = &inst.op
            && args.len() == 1
            && coord_ids.contains(&args[0].0)
        {
            icoord_ids.insert(id);
            continue;
        }
        if let Op::Extract(src, field @ (1 | 2)) = inst.op
            && (coord_ids.contains(&src.0) || icoord_ids.contains(&src.0))
            && total_words < max_total_words
        {
            hoisted.insert(id);
            coord_yz.insert(id, (field, icoord_ids.contains(&src.0)));
            total_words += 1;
            continue;
        }
        let nwords = layout::lanes(module, inst.ty).len();
        if nwords > MAX_INST_WORDS || total_words + nwords > max_total_words {
            continue;
        }
        if inst_ok(
            inst,
            &hoisted,
            types,
            safety,
            global_safe_arith,
            global_safe_div,
            pure_fns,
        ) {
            hoisted.insert(id);
            // Constants cost zero stack/register space (`VLoc::Const32`).
            if !matches!(inst.op, Op::Const(_)) {
                total_words += nwords;
            }
        }
    }

    RowInvariantPlan { hoisted, coord_yz }
}

/// Computes which SSA values are guaranteed lane-invariant (identical across all
/// 4 horizontal lanes in a quad, including inactive lanes under predication) so
/// uniform `Op::At`, `Op::If`/`Op::Match` scalar branches, and integer `Div`/`Rem`
/// may safely read lane 0 and broadcast across all 4 lanes.
pub(crate) fn collect_uniform_vals(
    body: &[Instruction],
    is_helper: bool,
    pure_fns: &[bool],
    uniform: &mut [bool],
) {
    let mut coord_like = vec![false; uniform.len()];
    fn walk(
        body: &[Instruction],
        is_helper: bool,
        predicated: bool,
        pure_fns: &[bool],
        uniform: &mut [bool],
        coord_like: &mut [bool],
        loop_uniform: &mut Vec<bool>,
    ) {
        for inst in body {
            let id = inst.id.0 as usize;
            if !is_helper {
                match &inst.op {
                    Op::Coord => coord_like[id] = true,
                    Op::Intrinsic(Intrinsic::ToInt, args)
                        if args.len() == 1 && coord_like[args[0].0 as usize] =>
                    {
                        coord_like[id] = true;
                    }
                    _ => {}
                }
            }
            let u = match &inst.op {
                Op::Const(_)
                | Op::Param(_)
                | Op::Domain
                | Op::Time
                | Op::Rate
                | Op::Queued
                | Op::Pointer
                | Op::PointerDown
                | Op::Wheel
                | Op::Pads
                | Op::Window
                | Op::Scale
                | Op::Count(_)
                | Op::Size(_)
                | Op::Index => true,
                Op::Extract(a, comp) if !is_helper && coord_like[a.0 as usize] && *comp >= 1 => {
                    true
                }
                Op::Unary(_, a)
                | Op::Extract(a, _)
                | Op::At(_, a)
                | Op::Key(a)
                | Op::Button(a)
                | Op::Typed(a)
                | Op::Stick(a) => uniform[a.0 as usize],
                Op::Part {
                    at: Some(a), path, ..
                } => {
                    uniform[a.0 as usize]
                        && path.iter().all(|s| match s {
                            Step::Field(_) => true,
                            Step::Index(i) => uniform[i.0 as usize],
                        })
                }
                Op::Binary(_, a, b) | Op::Subscript(a, b) => {
                    uniform[a.0 as usize] && uniform[b.0 as usize]
                }
                Op::Construct(parts) | Op::Intrinsic(_, parts) => {
                    parts.iter().all(|p| uniform[p.0 as usize])
                }
                Op::Call(callee, args) => {
                    // Under an active lane predicate, a helper may branch on its `Op::Arg`
                    // (which is non-uniform inside the helper) and blend with `cur_active`,
                    // leaving inactive lane 0 distinct from active lanes.
                    !predicated
                        && pure_fns.get(*callee as usize).copied().unwrap_or(false)
                        && args.iter().all(|p| uniform[p.0 as usize])
                }
                Op::Carried => loop_uniform.last().copied().unwrap_or(false),
                _ => false,
            };
            uniform[id] = u;
            match &inst.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let child_pred = predicated || !uniform[condition.0 as usize];
                    walk(
                        &then.body,
                        is_helper,
                        child_pred,
                        pure_fns,
                        uniform,
                        coord_like,
                        loop_uniform,
                    );
                    walk(
                        &otherwise.body,
                        is_helper,
                        child_pred,
                        pure_fns,
                        uniform,
                        coord_like,
                        loop_uniform,
                    );
                    uniform[id] = uniform[condition.0 as usize]
                        && uniform[then.result.0 as usize]
                        && uniform[otherwise.result.0 as usize];
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    let child_pred = predicated || !uniform[scrutinee.0 as usize];
                    let mut all_u = uniform[scrutinee.0 as usize];
                    for (_, arm) in arms {
                        walk(
                            &arm.body,
                            is_helper,
                            child_pred,
                            pure_fns,
                            uniform,
                            coord_like,
                            loop_uniform,
                        );
                        all_u &= uniform[arm.result.0 as usize];
                    }
                    walk(
                        &otherwise.body,
                        is_helper,
                        child_pred,
                        pure_fns,
                        uniform,
                        coord_like,
                        loop_uniform,
                    );
                    all_u &= uniform[otherwise.result.0 as usize];
                    uniform[id] = all_u;
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    let b_u = bound.is_none_or(|b| uniform[b.0 as usize]);
                    let i_u = uniform[init.0 as usize];
                    if !predicated && b_u && i_u {
                        // Speculate uniform carried if unpredicated and init/bound are uniform, then verify!
                        loop_uniform.push(true);
                        if let Some(ub) = until {
                            walk(
                                &ub.body,
                                is_helper,
                                false,
                                pure_fns,
                                uniform,
                                coord_like,
                                loop_uniform,
                            );
                        }
                        walk(
                            &body.body,
                            is_helper,
                            false,
                            pure_fns,
                            uniform,
                            coord_like,
                            loop_uniform,
                        );
                        let u_u = until
                            .as_ref()
                            .is_none_or(|ub| uniform[ub.result.0 as usize]);
                        let body_u = uniform[body.result.0 as usize];
                        loop_uniform.pop();
                        if u_u && body_u {
                            uniform[id] = true;
                        } else {
                            // Re-walk conservatively with non-uniform carried and active predicate since lanes diverge.
                            loop_uniform.push(false);
                            if let Some(ub) = until {
                                walk(
                                    &ub.body,
                                    is_helper,
                                    true,
                                    pure_fns,
                                    uniform,
                                    coord_like,
                                    loop_uniform,
                                );
                            }
                            walk(
                                &body.body,
                                is_helper,
                                true,
                                pure_fns,
                                uniform,
                                coord_like,
                                loop_uniform,
                            );
                            loop_uniform.pop();
                            uniform[id] = false;
                        }
                    } else {
                        // Either already under a lane predicate (masked loops preserve `init`
                        // in inactive lanes such as lane 0 while active lanes iterate) or
                        // init/bound are non-uniform.
                        loop_uniform.push(false);
                        if let Some(ub) = until {
                            walk(
                                &ub.body,
                                is_helper,
                                true,
                                pure_fns,
                                uniform,
                                coord_like,
                                loop_uniform,
                            );
                        }
                        walk(
                            &body.body,
                            is_helper,
                            true,
                            pure_fns,
                            uniform,
                            coord_like,
                            loop_uniform,
                        );
                        loop_uniform.pop();
                        uniform[id] = false;
                    }
                }
                _ => {}
            }
        }
    }
    let mut loop_uniform = Vec::new();
    // Helper functions may be invoked under any active lane mask (including lane 0 inactive).
    walk(
        body,
        is_helper,
        is_helper,
        pure_fns,
        uniform,
        &mut coord_like,
        &mut loop_uniform,
    );
}

/// Identifies 2D affine stencil coordinates of the form `coord() + vec2(dx, dy)`
/// (or `coord() - vec2(dx, dy)`, or `vec2(coord().x + dx, coord().y + dy)`)
/// with exact small integer offsets `dx, dy` in `-1024..=1024`.
///
/// Lets 4-wide SIMD backends lower stencil `Op::At(input, addr)` directly to
/// contiguous `LD1/2/4` (`MOVUPS` + transpose) with a single unsigned bounds
/// check, eliminating per-sample float `floor`, clamping, and index multiplies.
pub(crate) fn collect_stencil_2d(body: &[Instruction]) -> HashMap<u32, (i32, i32)> {
    #[inline]
    fn exact_i32_offset(f: f32) -> Option<i32> {
        if f.is_finite() && f.fract() == 0.0 && (-1024.0..=1024.0).contains(&f) {
            Some(f as i32)
        } else {
            None
        }
    }

    let mut const_f: HashMap<u32, i32> = HashMap::new();
    let mut const_v2: HashMap<u32, (i32, i32)> = HashMap::new();
    let mut cx_off: HashMap<u32, i32> = HashMap::new();
    let mut cy_off: HashMap<u32, i32> = HashMap::new();
    let mut stencil: HashMap<u32, (i32, i32)> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn walk(
        body: &[Instruction],
        const_f: &mut HashMap<u32, i32>,
        const_v2: &mut HashMap<u32, (i32, i32)>,
        cx_off: &mut HashMap<u32, i32>,
        cy_off: &mut HashMap<u32, i32>,
        stencil: &mut HashMap<u32, (i32, i32)>,
    ) {
        for inst in body {
            let id = inst.id.0;
            match &inst.op {
                Op::Coord if inst.ty == Type::Vec2 => {
                    stencil.insert(id, (0, 0));
                }
                Op::Const(entelechy_ir::Value::Float(v)) => {
                    if let Some(i) = exact_i32_offset(*v) {
                        const_f.insert(id, i);
                    }
                }
                Op::Const(entelechy_ir::Value::Vec2([dx, dy])) => {
                    if let (Some(ix), Some(iy)) = (exact_i32_offset(*dx), exact_i32_offset(*dy)) {
                        const_v2.insert(id, (ix, iy));
                    }
                }
                Op::Extract(src, 0) => {
                    if let Some(&(dx, _)) = stencil.get(&src.0) {
                        cx_off.insert(id, dx);
                    }
                }
                Op::Extract(src, 1) => {
                    if let Some(&(_, dy)) = stencil.get(&src.0) {
                        cy_off.insert(id, dy);
                    }
                }
                Op::Construct(parts) if inst.ty == Type::Vec2 && parts.len() == 2 => {
                    if let (Some(&dx), Some(&dy)) =
                        (cx_off.get(&parts[0].0), cy_off.get(&parts[1].0))
                    {
                        stencil.insert(id, (dx, dy));
                    } else if let (Some(&dx), Some(&dy)) =
                        (const_f.get(&parts[0].0), const_f.get(&parts[1].0))
                    {
                        const_v2.insert(id, (dx, dy));
                    }
                }
                Op::Binary(BinaryOp::Add, a, b) => {
                    if let (Some(&(x0, y0)), Some(&(dx, dy))) =
                        (stencil.get(&a.0), const_v2.get(&b.0))
                    {
                        if let (Some(nx), Some(ny)) = (x0.checked_add(dx), y0.checked_add(dy))
                            && (-1024..=1024).contains(&nx)
                            && (-1024..=1024).contains(&ny)
                        {
                            stencil.insert(id, (nx, ny));
                        }
                    } else if let (Some(&(dx, dy)), Some(&(x0, y0))) =
                        (const_v2.get(&a.0), stencil.get(&b.0))
                    {
                        if let (Some(nx), Some(ny)) = (x0.checked_add(dx), y0.checked_add(dy))
                            && (-1024..=1024).contains(&nx)
                            && (-1024..=1024).contains(&ny)
                        {
                            stencil.insert(id, (nx, ny));
                        }
                    } else if let (Some(&x0), Some(&dx)) = (cx_off.get(&a.0), const_f.get(&b.0)) {
                        if let Some(nx) = x0.checked_add(dx)
                            && (-1024..=1024).contains(&nx)
                        {
                            cx_off.insert(id, nx);
                        }
                    } else if let (Some(&dx), Some(&x0)) = (const_f.get(&a.0), cx_off.get(&b.0)) {
                        if let Some(nx) = x0.checked_add(dx)
                            && (-1024..=1024).contains(&nx)
                        {
                            cx_off.insert(id, nx);
                        }
                    } else if let (Some(&y0), Some(&dy)) = (cy_off.get(&a.0), const_f.get(&b.0)) {
                        if let Some(ny) = y0.checked_add(dy)
                            && (-1024..=1024).contains(&ny)
                        {
                            cy_off.insert(id, ny);
                        }
                    } else if let (Some(&dy), Some(&y0)) = (const_f.get(&a.0), cy_off.get(&b.0))
                        && let Some(ny) = y0.checked_add(dy)
                        && (-1024..=1024).contains(&ny)
                    {
                        cy_off.insert(id, ny);
                    }
                }
                Op::Binary(BinaryOp::Sub, a, b) => {
                    if let (Some(&(x0, y0)), Some(&(dx, dy))) =
                        (stencil.get(&a.0), const_v2.get(&b.0))
                    {
                        if let (Some(nx), Some(ny)) = (x0.checked_sub(dx), y0.checked_sub(dy))
                            && (-1024..=1024).contains(&nx)
                            && (-1024..=1024).contains(&ny)
                        {
                            stencil.insert(id, (nx, ny));
                        }
                    } else if let (Some(&x0), Some(&dx)) = (cx_off.get(&a.0), const_f.get(&b.0)) {
                        if let Some(nx) = x0.checked_sub(dx)
                            && (-1024..=1024).contains(&nx)
                        {
                            cx_off.insert(id, nx);
                        }
                    } else if let (Some(&y0), Some(&dy)) = (cy_off.get(&a.0), const_f.get(&b.0))
                        && let Some(ny) = y0.checked_sub(dy)
                        && (-1024..=1024).contains(&ny)
                    {
                        cy_off.insert(id, ny);
                    }
                }
                op => {
                    for blk in op.blocks() {
                        walk(&blk.body, const_f, const_v2, cx_off, cy_off, stencil);
                    }
                }
            }
        }
    }

    walk(
        body,
        &mut const_f,
        &mut const_v2,
        &mut cx_off,
        &mut cy_off,
        &mut stencil,
    );
    stencil
}

/// Returns true when both branches of a scalar `Op::If` are small, pure,
/// unconditionally fault-free expressions safe to evaluate speculatively and
/// select branchlessly via `CSEL`/`FCSEL` (`CMOV`/`BLEND`).
pub(crate) fn scalar_if_is_select_safe(
    _module: &Module,
    then_body: &[Instruction],
    else_body: &[Instruction],
    types: &[Type],
    allow_fma: bool,
) -> bool {
    if then_body.len() + else_body.len() > 6 {
        return false;
    }
    let ok = |body: &[Instruction]| -> bool {
        body.iter().all(|inst| match &inst.op {
            Op::Const(_)
            | Op::Param(_)
            | Op::Arg(_)
            | Op::Construct(_)
            | Op::Extract(..)
            | Op::Carried
            | Op::Index
            | Op::Coord
            | Op::Domain
            | Op::Element
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Pointer
            | Op::Wheel
            | Op::Pads
            | Op::Window
            | Op::Scale
            | Op::Count(_)
            | Op::Size(_) => true,
            Op::Unary(UnaryOp::Not, _) => true,
            Op::Unary(UnaryOp::Neg, a) => !types[a.0 as usize].is_int_kind(),
            Op::Binary(op, a, b) => {
                let int_like =
                    types[a.0 as usize].is_int_kind() || types[b.0 as usize].is_int_kind();
                match op {
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem => !int_like && *op != BinaryOp::Rem,
                    _ => true,
                }
            }
            Op::Intrinsic(intrinsic, _) => {
                matches!(
                    intrinsic,
                    Intrinsic::Abs
                        | Intrinsic::Sign
                        | Intrinsic::Floor
                        | Intrinsic::Ceil
                        | Intrinsic::Round
                        | Intrinsic::Trunc
                        | Intrinsic::Fract
                        | Intrinsic::Sqrt
                        | Intrinsic::Min
                        | Intrinsic::Max
                        | Intrinsic::Clamp
                        | Intrinsic::Mix
                        | Intrinsic::Step
                        | Intrinsic::AddWrap
                        | Intrinsic::SubWrap
                        | Intrinsic::MulWrap
                        | Intrinsic::Ult
                        | Intrinsic::ToFloat
                        | Intrinsic::ToInt
                        | Intrinsic::ToDouble
                        | Intrinsic::ToLong
                        | Intrinsic::Bits
                        | Intrinsic::FromBits
                        | Intrinsic::StopGrad
                        | Intrinsic::Popcount
                        | Intrinsic::Clz
                        | Intrinsic::Ctz
                        | Intrinsic::Rotl
                        | Intrinsic::Rotr
                        | Intrinsic::Mulhi
                        | Intrinsic::Umulhi
                ) || (allow_fma && *intrinsic == Intrinsic::Fma)
            }
            _ => false,
        })
    };
    ok(then_body) && ok(else_body)
}

// -----------------------------------------------------------------------------
// Shared IR Queries
// -----------------------------------------------------------------------------

#[inline]
/// Returns whether `Op::AtLinear` can be lowered inline in 4-wide SIMD
/// (1D linear, 2D bilinear, or 3D trilinear over up to 4 float words).
pub(crate) fn can_inline_linear(
    enc: Encoding,
    pos_ty: Type,
    result_ty: Type,
    words: usize,
) -> bool {
    enc != Encoding::F16
        && matches!(pos_ty, Type::Float | Type::Vec2 | Type::Vec3)
        && result_ty.is_float_kind()
        && (1..=4).contains(&words)
}

#[inline]
pub(crate) fn port_encoding(module: &Module, input: u32) -> Encoding {
    module.manifest.inputs[input as usize]
        .ty
        .schema
        .uniform_encoding()
        .unwrap_or(Encoding::Word)
}

pub(crate) fn collect_types(body: &[Instruction], types: &mut [Type]) {
    for inst in body {
        types[inst.id.0 as usize] = inst.ty;
        inst.op.for_each_block(|b| collect_types(&b.body, types));
    }
}

/// Counts total IR operand and block-result references to every `ValueId` in a function.
pub(crate) fn count_value_uses(
    body: &[Instruction],
    results: &[entelechy_ir::ValueId],
    counts: &mut [u32],
) {
    fn bump(id: entelechy_ir::ValueId, counts: &mut [u32]) {
        if let Some(c) = counts.get_mut(id.0 as usize) {
            *c = c.saturating_add(1);
        }
    }
    fn walk(body: &[Instruction], counts: &mut [u32]) {
        for inst in body {
            match &inst.op {
                Op::Unary(_, a)
                | Op::Extract(a, _)
                | Op::At(_, a)
                | Op::AtLinear(_, a)
                | Op::Emit(a)
                | Op::Spend(a)
                | Op::Key(a)
                | Op::Button(a)
                | Op::Typed(a)
                | Op::Stick(a) => bump(*a, counts),
                Op::Binary(_, a, b) | Op::Subscript(a, b) | Op::Exchange(a, b) => {
                    bump(*a, counts);
                    bump(*b, counts);
                }
                Op::Construct(ps) | Op::Call(_, ps) | Op::Intrinsic(_, ps) => {
                    for p in ps {
                        bump(*p, counts);
                    }
                }
                Op::Put(_, a, v) => {
                    bump(*a, counts);
                    bump(*v, counts);
                }
                Op::Part { at, path, .. } => {
                    if let Some(a) = at {
                        bump(*a, counts);
                    }
                    for s in path {
                        if let entelechy_ir::Step::Index(i) = s {
                            bump(*i, counts);
                        }
                    }
                }
                Op::AtFiltered { at, lod, grad, .. } => {
                    bump(*at, counts);
                    if let Some(l) = lod {
                        bump(*l, counts);
                    }
                    if let Some((gx, gy)) = grad {
                        bump(*gx, counts);
                        bump(*gy, counts);
                    }
                }
                Op::Meet(Some(v)) => bump(*v, counts),
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    bump(*condition, counts);
                    walk(&then.body, counts);
                    bump(then.result, counts);
                    walk(&otherwise.body, counts);
                    bump(otherwise.result, counts);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    bump(*scrutinee, counts);
                    for (_, arm) in arms {
                        walk(&arm.body, counts);
                        bump(arm.result, counts);
                    }
                    walk(&otherwise.body, counts);
                    bump(otherwise.result, counts);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(b) = bound {
                        bump(*b, counts);
                    }
                    bump(*init, counts);
                    if let Some(u) = until {
                        walk(&u.body, counts);
                        bump(u.result, counts);
                    }
                    walk(&body.body, counts);
                    bump(body.result, counts);
                }
                Op::Each { body, .. } | Op::Lanes { body } => {
                    walk(&body.body, counts);
                    bump(body.result, counts);
                }
                _ => {}
            }
        }
    }
    walk(body, counts);
    for r in results {
        bump(*r, counts);
    }
}

/// Identifies `Type::Bool` SSA values in a SIMD function that can stay in raw
/// all-bits vector mask representation (`0xFFFF_FFFF` for true, `0x0000_0000`
/// for false) instead of normalizing to `0`/`1` and negating back at every
/// `Op::If` or `Op::Loop::until`.
///
/// A `ValueId` is marked `true` iff it is produced by a vector comparison
/// (`<, <=, >, >=, ==, !=, Ult`) or logical op (`Not`, `And`, `Or`) on masks,
/// and EVERY reference to it across the entire function consumes a raw mask
/// (`Op::If.condition`, `Op::Loop.until.result`, or another mask `Not`/`And`/`Or`).
pub(crate) fn collect_mask_bools(func: &Function, types: &[Type]) -> Vec<bool> {
    let slots = func.slot_count();
    let mut is_mask = vec![false; slots];
    // Candidate ops: (id, kind): 0 = leaf cmp, 1 = Not(a), 2 = And/Or(a, b)
    let mut producers: Vec<(u32, u8, u32, u32)> = Vec::new();
    // Non-mask-consuming references clear `is_mask[v]` immediately.
    let mut non_mask_uses = vec![false; slots];
    // Mask-op dependencies: if `consumer` loses `is_mask`, its operand `op_val` also loses `is_mask`.
    let mut mask_deps: Vec<(u32, u32)> = Vec::new();

    #[inline]
    fn mark_plain(non_mask_uses: &mut [bool], id: entelechy_ir::ValueId) {
        if let Some(slot) = non_mask_uses.get_mut(id.0 as usize) {
            *slot = true;
        }
    }

    fn scan(
        body: &[Instruction],
        types: &[Type],
        is_mask: &mut [bool],
        producers: &mut Vec<(u32, u8, u32, u32)>,
        non_mask_uses: &mut [bool],
        mask_deps: &mut Vec<(u32, u32)>,
    ) {
        for inst in body {
            let id = inst.id.0;
            let is_bool = types.get(id as usize) == Some(&Type::Bool);
            match &inst.op {
                Op::Binary(
                    BinaryOp::Less
                    | BinaryOp::LessEqual
                    | BinaryOp::Greater
                    | BinaryOp::GreaterEqual
                    | BinaryOp::Equal
                    | BinaryOp::NotEqual,
                    a,
                    b,
                ) => {
                    mark_plain(non_mask_uses, *a);
                    mark_plain(non_mask_uses, *b);
                    if is_bool {
                        is_mask[id as usize] = true;
                        producers.push((id, 0, 0, 0));
                    }
                }
                Op::Intrinsic(Intrinsic::Ult, ps) => {
                    for p in ps {
                        mark_plain(non_mask_uses, *p);
                    }
                    if is_bool {
                        is_mask[id as usize] = true;
                        producers.push((id, 0, 0, 0));
                    }
                }
                Op::Unary(UnaryOp::Not, a) if is_bool => {
                    is_mask[id as usize] = true;
                    producers.push((id, 1, a.0, 0));
                    mask_deps.push((id, a.0));
                }
                Op::Binary(BinaryOp::And | BinaryOp::Or, a, b) if is_bool => {
                    is_mask[id as usize] = true;
                    producers.push((id, 2, a.0, b.0));
                    mask_deps.push((id, a.0));
                    mask_deps.push((id, b.0));
                }
                Op::If {
                    condition: _,
                    then,
                    otherwise,
                } => {
                    // `condition` is a valid mask consumer! Branch results are plain values.
                    scan(
                        &then.body,
                        types,
                        is_mask,
                        producers,
                        non_mask_uses,
                        mask_deps,
                    );
                    mark_plain(non_mask_uses, then.result);
                    scan(
                        &otherwise.body,
                        types,
                        is_mask,
                        producers,
                        non_mask_uses,
                        mask_deps,
                    );
                    mark_plain(non_mask_uses, otherwise.result);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    mark_plain(non_mask_uses, *scrutinee);
                    for (_, arm) in arms {
                        scan(
                            &arm.body,
                            types,
                            is_mask,
                            producers,
                            non_mask_uses,
                            mask_deps,
                        );
                        mark_plain(non_mask_uses, arm.result);
                    }
                    scan(
                        &otherwise.body,
                        types,
                        is_mask,
                        producers,
                        non_mask_uses,
                        mask_deps,
                    );
                    mark_plain(non_mask_uses, otherwise.result);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(b) = bound {
                        mark_plain(non_mask_uses, *b);
                    }
                    mark_plain(non_mask_uses, *init);
                    if let Some(u) = until {
                        // `u.result` is a valid mask consumer!
                        scan(&u.body, types, is_mask, producers, non_mask_uses, mask_deps);
                    }
                    scan(
                        &body.body,
                        types,
                        is_mask,
                        producers,
                        non_mask_uses,
                        mask_deps,
                    );
                    mark_plain(non_mask_uses, body.result);
                }
                Op::Each { body, .. } | Op::Lanes { body } => {
                    scan(
                        &body.body,
                        types,
                        is_mask,
                        producers,
                        non_mask_uses,
                        mask_deps,
                    );
                    mark_plain(non_mask_uses, body.result);
                }
                Op::Unary(_, a)
                | Op::Extract(a, _)
                | Op::At(_, a)
                | Op::AtLinear(_, a)
                | Op::Emit(a)
                | Op::Spend(a)
                | Op::Key(a)
                | Op::Button(a)
                | Op::Typed(a)
                | Op::Stick(a) => mark_plain(non_mask_uses, *a),
                Op::Binary(_, a, b) | Op::Subscript(a, b) | Op::Exchange(a, b) => {
                    mark_plain(non_mask_uses, *a);
                    mark_plain(non_mask_uses, *b);
                }
                Op::Construct(ps) | Op::Call(_, ps) | Op::Intrinsic(_, ps) => {
                    for p in ps {
                        mark_plain(non_mask_uses, *p);
                    }
                }
                Op::Put(_, a, v) => {
                    mark_plain(non_mask_uses, *a);
                    mark_plain(non_mask_uses, *v);
                }
                Op::Part { at, path, .. } => {
                    if let Some(a) = at {
                        mark_plain(non_mask_uses, *a);
                    }
                    for s in path {
                        if let entelechy_ir::Step::Index(i) = s {
                            mark_plain(non_mask_uses, *i);
                        }
                    }
                }
                Op::AtFiltered { at, lod, grad, .. } => {
                    mark_plain(non_mask_uses, *at);
                    if let Some(l) = lod {
                        mark_plain(non_mask_uses, *l);
                    }
                    if let Some((gx, gy)) = grad {
                        mark_plain(non_mask_uses, *gx);
                        mark_plain(non_mask_uses, *gy);
                    }
                }
                Op::Meet(Some(v)) => mark_plain(non_mask_uses, *v),
                _ => {}
            }
        }
    }

    scan(
        &func.body,
        types,
        &mut is_mask,
        &mut producers,
        &mut non_mask_uses,
        &mut mask_deps,
    );
    for r in &func.results {
        if let Some(slot) = non_mask_uses.get_mut(r.0 as usize) {
            *slot = true;
        }
    }
    for i in 0..slots {
        if non_mask_uses[i] {
            is_mask[i] = false;
        }
    }

    // Fixed-point propagation: clear any mask producer whose operands aren't masks,
    // and clear any operand of a non-mask `Not`/`And`/`Or`.
    loop {
        let mut changed = false;
        for &(id, kind, a, b) in &producers {
            if !is_mask[id as usize] {
                continue;
            }
            let ok = match kind {
                0 => true,
                1 => is_mask[a as usize],
                _ => is_mask[a as usize] && is_mask[b as usize],
            };
            if !ok {
                is_mask[id as usize] = false;
                changed = true;
            }
        }
        for &(consumer, operand) in &mask_deps {
            if !is_mask[consumer as usize] && is_mask[operand as usize] {
                is_mask[operand as usize] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    is_mask
}

pub(crate) fn collect_constants(
    module: &Module,
    body: &[Instruction],
    types: &[Type],
    out: &mut HashMap<u32, Vec<u32>>,
) {
    for inst in body {
        if !holds_wide(module, inst.ty) {
            let words = match &inst.op {
                Op::Const(v) => Some(v.words()),
                Op::Construct(parts) => {
                    let float_vec = inst.ty.components().is_some();
                    let mut acc = Vec::new();
                    let mut ok = true;
                    for p in parts {
                        let Some(pw) = out.get(&p.0) else {
                            ok = false;
                            break;
                        };
                        if float_vec {
                            match types[p.0 as usize] {
                                Type::Float => acc.extend_from_slice(pw),
                                Type::Int | Type::Bool => {
                                    acc.push(((pw[0] as i32) as f32).to_bits());
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        } else {
                            acc.extend_from_slice(pw);
                        }
                    }
                    ok.then_some(acc)
                }
                _ => None,
            };
            if let Some(w) = words {
                out.insert(inst.id.0, w);
            }
        }
        inst.op
            .for_each_block(|b| collect_constants(module, &b.body, types, out));
    }
}

pub(crate) fn collect_called_fns(module: &Module, body: &[Instruction], out: &mut HashSet<usize>) {
    for inst in body {
        if let Op::Call(callee, _) = &inst.op {
            let idx = *callee as usize;
            if out.insert(idx) {
                collect_called_fns(module, &module.functions[idx].body, out);
            }
        }
        inst.op
            .for_each_block(|b| collect_called_fns(module, &b.body, out));
    }
}

pub(crate) fn find_divergent_wide_loop(
    module: &Module,
    body: &[Instruction],
) -> Option<(u32, usize)> {
    for inst in body {
        if let Op::Loop {
            count,
            until: Some(_),
            ..
        } = &inst.op
            && *count >= 64
        {
            let words = layout::lanes(module, inst.ty).len();
            if words >= 8 {
                return Some((*count, words));
            }
        }
        for block in inst.op.blocks() {
            if let Some(hit) = find_divergent_wide_loop(module, &block.body) {
                return Some(hit);
            }
        }
    }
    None
}

// -----------------------------------------------------------------------------
// Path-Insensitive Global Integer Interval Prover (Sound Under Predication)
// -----------------------------------------------------------------------------

/// Derives `ValueId`s whose 32-bit integer arithmetic (`+`, `-`, `*`, unary `-`,
/// `/`, `%`) is **globally** incapable of overflowing or dividing by zero for
/// ALL possible inputs on ALL lanes — even inactive lanes inside predicated
/// `if` / `match` / `until` loops!
///
/// Never uses branch conditions, so every proved `ValueId` is 100% sound under
/// arbitrary 4-wide SPMD predication.
pub(crate) fn collect_global_safe_ints(
    module: &Module,
    func: &Function,
    types: &[Type],
) -> (HashSet<u32>, HashSet<u32>) {
    // Precompute exact constant return values for zero-arg / constant-returning helpers
    // (such as `b_oam() -> 0x0800`, `b_scan() -> ...`).
    let mut fn_const_int: Vec<Option<i64>> = Vec::with_capacity(module.functions.len());
    for f in &module.functions {
        let val = if f.results.len() == 1 && f.result_type() == Type::Int {
            let mut local_c: HashMap<u32, i64> = HashMap::new();
            for inst in &f.body {
                if let Op::Const(v) = &inst.op
                    && inst.ty == Type::Int
                {
                    local_c.insert(inst.id.0, i64::from(v.words()[0] as i32));
                }
            }
            local_c.get(&f.results[0].0).copied()
        } else {
            None
        };
        fn_const_int.push(val);
    }

    let mut bounds: HashMap<u32, (i64, i64)> = HashMap::new();
    let mut safe_arith = HashSet::new();
    let mut safe_div = HashSet::new();

    const I32_LO: i64 = i32::MIN as i64;
    const I32_HI: i64 = i32::MAX as i64;

    #[allow(clippy::too_many_arguments)]
    fn walk(
        body: &[Instruction],
        types: &[Type],
        fn_const_int: &[Option<i64>],
        loop_counts: &mut Vec<u32>,
        bounds: &mut HashMap<u32, (i64, i64)>,
        safe_arith: &mut HashSet<u32>,
        safe_div: &mut HashSet<u32>,
    ) {
        for inst in body {
            let id = inst.id.0;
            let ty = inst.ty;
            match &inst.op {
                Op::Const(v) if ty == Type::Int => {
                    let c = i64::from(v.words()[0] as i32);
                    bounds.insert(id, (c, c));
                }
                Op::Const(v) if ty == Type::Bool => {
                    let c = i64::from(u32::from(v.words()[0] != 0));
                    bounds.insert(id, (c, c));
                }
                Op::Index => {
                    if let Some(&cnt) = loop_counts.last() {
                        let hi = i64::from(cnt.saturating_sub(1));
                        bounds.insert(id, (0, hi));
                    }
                }
                Op::Call(callee, _) => {
                    if let Some(c) = fn_const_int.get(*callee as usize).copied().flatten() {
                        bounds.insert(id, (c, c));
                    }
                }
                Op::Unary(UnaryOp::Neg, a) if types[a.0 as usize] == Type::Int => {
                    if let Some(&(lo, hi)) = bounds.get(&a.0) {
                        let nlo = -hi;
                        let nhi = -lo;
                        if nlo >= I32_LO && nhi <= I32_HI {
                            safe_arith.insert(id);
                            bounds.insert(id, (nlo, nhi));
                        }
                    }
                }
                Op::Binary(op, a, b)
                    if types[a.0 as usize] == Type::Int && types[b.0 as usize] == Type::Int =>
                {
                    let ba = bounds.get(&a.0).copied();
                    let bb = bounds.get(&b.0).copied();
                    match op {
                        BinaryOp::BitAnd => {
                            let mask_hi = match (ba, bb) {
                                (Some((0, ha)), Some((0, hb))) => Some(ha.min(hb)),
                                (Some((0, ha)), _) => Some(ha),
                                (_, Some((0, hb))) => Some(hb),
                                (Some((la, ha)), _) if la >= 0 => Some(ha),
                                (_, Some((lb, hb))) if lb >= 0 => Some(hb),
                                _ => None,
                            };
                            if let Some(hi) = mask_hi {
                                bounds.insert(id, (0, hi));
                            }
                        }
                        BinaryOp::BitOr | BinaryOp::BitXor => {
                            if let (Some((la, ha)), Some((lb, hb))) = (ba, bb)
                                && la >= 0
                                && lb >= 0
                            {
                                let max_v = ha.max(hb) as u64;
                                let hi = if max_v == 0 {
                                    0
                                } else {
                                    ((1u64 << (64 - max_v.leading_zeros())) - 1) as i64
                                };
                                bounds.insert(id, (0, hi.min(I32_HI)));
                            }
                        }
                        BinaryOp::Ushr => {
                            if let Some((lb, hb)) = bb
                                && lb == hb
                                && (1..=31).contains(&lb)
                            {
                                let s = lb as u32;
                                let hi = ((1u64 << (32 - s)) - 1) as i64;
                                let lo = if let Some((la, ha)) = ba
                                    && la >= 0
                                {
                                    let _ = ha;
                                    (la as u32 >> s) as i64
                                } else {
                                    0
                                };
                                let real_hi = if let Some((la, ha)) = ba
                                    && la >= 0
                                {
                                    (ha as u32 >> s) as i64
                                } else {
                                    hi
                                };
                                bounds.insert(id, (lo, real_hi));
                            }
                        }
                        BinaryOp::Shr => {
                            if let Some((lb, hb)) = bb
                                && lb == hb
                                && (0..=31).contains(&lb)
                            {
                                let s = lb as u32;
                                let (la, ha) = ba.unwrap_or((I32_LO, I32_HI));
                                bounds.insert(id, (la >> s, ha >> s));
                            }
                        }
                        BinaryOp::Shl => {
                            if let (Some((la, ha)), Some((lb, hb))) = (ba, bb)
                                && lb == hb
                                && (0..=30).contains(&lb)
                            {
                                let s = lb as u32;
                                let nlo = la << s;
                                let nhi = ha << s;
                                if nlo >= I32_LO && nhi <= I32_HI {
                                    bounds.insert(id, (nlo, nhi));
                                }
                            }
                        }
                        BinaryOp::Add => {
                            if let (Some((la, ha)), Some((lb, hb))) = (ba, bb) {
                                let nlo = la + lb;
                                let nhi = ha + hb;
                                if nlo >= I32_LO && nhi <= I32_HI {
                                    safe_arith.insert(id);
                                    bounds.insert(id, (nlo, nhi));
                                }
                            }
                        }
                        BinaryOp::Sub => {
                            if let (Some((la, ha)), Some((lb, hb))) = (ba, bb) {
                                let nlo = la - hb;
                                let nhi = ha - lb;
                                if nlo >= I32_LO && nhi <= I32_HI {
                                    safe_arith.insert(id);
                                    bounds.insert(id, (nlo, nhi));
                                }
                            }
                        }
                        BinaryOp::Mul => {
                            if let (Some((la, ha)), Some((lb, hb))) = (ba, bb) {
                                let p1 = la.saturating_mul(lb);
                                let p2 = la.saturating_mul(hb);
                                let p3 = ha.saturating_mul(lb);
                                let p4 = ha.saturating_mul(hb);
                                let nlo = p1.min(p2).min(p3).min(p4);
                                let nhi = p1.max(p2).max(p3).max(p4);
                                if nlo >= I32_LO && nhi <= I32_HI {
                                    safe_arith.insert(id);
                                    bounds.insert(id, (nlo, nhi));
                                }
                            }
                        }
                        BinaryOp::Div | BinaryOp::Rem => {
                            if let Some((lb, hb)) = bb
                                && (lb >= 1 || hb <= -2 || (lb == hb && lb != 0 && lb != -1))
                            {
                                // Divisor can never be 0 or -1 -> strictly fault-free!
                                safe_div.insert(id);
                                if lb == hb && lb > 0 {
                                    if *op == BinaryOp::Rem {
                                        let lo = if ba.is_some_and(|(la, _)| la >= 0) {
                                            0
                                        } else {
                                            -(lb - 1)
                                        };
                                        bounds.insert(id, (lo, lb - 1));
                                    } else {
                                        let (la, ha) = ba.unwrap_or((I32_LO, I32_HI));
                                        bounds.insert(id, (la / lb, ha / lb));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Op::Intrinsic(Intrinsic::Clamp, args) if ty == Type::Int && args.len() == 3 => {
                    if let (Some((lo, _)), Some((_, hi))) = (
                        bounds.get(&args[1].0).copied(),
                        bounds.get(&args[2].0).copied(),
                    ) && lo <= hi
                    {
                        bounds.insert(id, (lo, hi));
                    }
                }
                Op::Intrinsic(Intrinsic::Min, args) if ty == Type::Int && args.len() == 2 => {
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        bounds.get(&args[0].0).copied(),
                        bounds.get(&args[1].0).copied(),
                    ) {
                        bounds.insert(id, (la.min(lb), ha.min(hb)));
                    }
                }
                Op::Intrinsic(Intrinsic::Max, args) if ty == Type::Int && args.len() == 2 => {
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        bounds.get(&args[0].0).copied(),
                        bounds.get(&args[1].0).copied(),
                    ) {
                        bounds.insert(id, (la.max(lb), ha.max(hb)));
                    }
                }
                Op::If {
                    then, otherwise, ..
                } => {
                    walk(
                        &then.body,
                        types,
                        fn_const_int,
                        loop_counts,
                        bounds,
                        safe_arith,
                        safe_div,
                    );
                    walk(
                        &otherwise.body,
                        types,
                        fn_const_int,
                        loop_counts,
                        bounds,
                        safe_arith,
                        safe_div,
                    );
                    if ty == Type::Int
                        && let (Some((l1, h1)), Some((l2, h2))) = (
                            bounds.get(&then.result.0).copied(),
                            bounds.get(&otherwise.result.0).copied(),
                        )
                    {
                        bounds.insert(id, (l1.min(l2), h1.max(h2)));
                    }
                }
                Op::Match {
                    arms, otherwise, ..
                } => {
                    for (_, arm) in arms {
                        walk(
                            &arm.body,
                            types,
                            fn_const_int,
                            loop_counts,
                            bounds,
                            safe_arith,
                            safe_div,
                        );
                    }
                    walk(
                        &otherwise.body,
                        types,
                        fn_const_int,
                        loop_counts,
                        bounds,
                        safe_arith,
                        safe_div,
                    );
                    if ty == Type::Int
                        && let Some((mut lo, mut hi)) = bounds.get(&otherwise.result.0).copied()
                    {
                        let mut ok = true;
                        for (_, arm) in arms {
                            if let Some((la, ha)) = bounds.get(&arm.result.0).copied() {
                                lo = lo.min(la);
                                hi = hi.max(ha);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            bounds.insert(id, (lo, hi));
                        }
                    }
                }
                Op::Loop {
                    count, until, body, ..
                } => {
                    loop_counts.push(*count);
                    if let Some(u) = until {
                        walk(
                            &u.body,
                            types,
                            fn_const_int,
                            loop_counts,
                            bounds,
                            safe_arith,
                            safe_div,
                        );
                    }
                    walk(
                        &body.body,
                        types,
                        fn_const_int,
                        loop_counts,
                        bounds,
                        safe_arith,
                        safe_div,
                    );
                    loop_counts.pop();
                }
                _ => {}
            }
        }
    }

    let mut loop_counts = Vec::new();
    walk(
        &func.body,
        types,
        &fn_const_int,
        &mut loop_counts,
        &mut bounds,
        &mut safe_arith,
        &mut safe_div,
    );
    (safe_arith, safe_div)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_magic(n: i32, recipe: SignedDivMagic) -> i32 {
        match recipe {
            SignedDivMagic::Pow2Pos { shift } => {
                let bias = ((n >> 31) as u32) >> (32 - shift);
                (n.wrapping_add(bias as i32)) >> shift
            }
            SignedDivMagic::Pow2Neg { shift } => {
                let bias = ((n >> 31) as u32) >> (32 - shift);
                let q = (n.wrapping_add(bias as i32)) >> shift;
                q.wrapping_neg()
            }
            SignedDivMagic::Magic {
                multiplier,
                shift,
                add_dividend,
                sub_dividend,
            } => {
                let prod = (i64::from(n)) * (i64::from(multiplier));
                let mut q = (prod >> 32) as i32;
                if add_dividend {
                    q = q.wrapping_add(n);
                }
                if sub_dividend {
                    q = q.wrapping_sub(n);
                }
                if shift > 0 {
                    q >>= shift;
                }
                q.wrapping_add(((q as u32) >> 31) as i32)
            }
        }
    }

    #[test]
    fn signed_div_magic_matches_exact_i32_division_and_remainder() {
        let divisors = [
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            12,
            15,
            16,
            24,
            32,
            60,
            100,
            240,
            255,
            256,
            480,
            512,
            1000,
            65535,
            65536,
            1_000_000,
            i32::MAX,
            -2,
            -3,
            -4,
            -5,
            -7,
            -10,
            -16,
            -240,
            -480,
            -512,
            -1000,
            -i32::MAX,
        ];
        let mut dividends = vec![
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + 2,
            -1_000_000,
            -65537,
            -65536,
            -481,
            -480,
            -479,
            -241,
            -240,
            -239,
            i32::MAX - 2,
            i32::MAX - 1,
            i32::MAX,
            1_000_000,
            65535,
            65536,
            479,
            480,
            481,
            239,
            240,
            241,
        ];
        for v in -128..=128 {
            dividends.push(v);
        }

        for d in divisors {
            let recipe = signed_div_magic(d).expect("valid divisor");
            for &n in &dividends {
                let q = eval_magic(n, recipe);
                let exp_q = n / d;
                assert_eq!(q, exp_q, "n={n} d={d} recipe={recipe:?}");
                let r = n.wrapping_sub(q.wrapping_mul(d));
                let exp_r = n % d;
                assert_eq!(r, exp_r, "rem n={n} d={d} recipe={recipe:?}");
            }
        }
    }
}
