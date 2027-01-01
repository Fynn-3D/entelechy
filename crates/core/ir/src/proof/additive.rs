//! Affine and additive loop-bound synthesis for fixed-trip loops.

use std::collections::{HashMap, HashSet};

use crate::{BinaryOp, Block, Op, StructDef, Type, UnaryOp, ValueId};

use super::interp::IntervalInterp;
use super::interval::{AbsVal, Interval};

#[derive(Clone, Copy, Debug)]
struct LaneAffine {
    /// Sound over-approximation of carried-independent reset values on paths
    /// that overwrite this lane without reading `Op::Carried`.
    reset: Option<Interval>,
    /// Sound over-approximation of additive deltas (`carried[lane] + d`) on
    /// paths that preserve or shift this lane.
    delta: Option<Interval>,
}

impl LaneAffine {
    fn join(self, other: Self) -> Self {
        let reset = match (self.reset, other.reset) {
            (Some(a), Some(b)) => Some(a.join(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let delta = match (self.delta, other.delta) {
            (Some(a), Some(b)) => Some(a.join(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Self { reset, delta }
    }

    fn shift(self, offset: Interval) -> Option<Self> {
        if !offset.is_finite() {
            return None;
        }
        let reset = match self.reset {
            Some(r) => {
                let s = r.add(offset);
                if !s.is_finite() {
                    return None;
                }
                Some(s)
            }
            None => None,
        };
        let delta = match self.delta {
            Some(d) => {
                let s = d.add(offset);
                if !s.is_finite() {
                    return None;
                }
                Some(s)
            }
            None => None,
        };
        Some(Self { reset, delta })
    }
}

struct AdditiveCtx<'a> {
    body_env: &'a HashMap<ValueId, AbsVal>,
    block_ops: HashMap<ValueId, &'a Op>,
    carried_dep: HashSet<ValueId>,
    carried_lane: HashMap<ValueId, Vec<usize>>,
}

fn collect_loop_block_ops<'a>(
    block: &'a Block,
    block_ops: &mut HashMap<ValueId, &'a Op>,
    carried_dep: &mut HashSet<ValueId>,
    carried_lane: &mut HashMap<ValueId, Vec<usize>>,
) {
    for inst in &block.body {
        block_ops.insert(inst.id, &inst.op);
        match &inst.op {
            Op::Carried => {
                carried_dep.insert(inst.id);
                carried_lane.insert(inst.id, Vec::new());
            }
            Op::Extract(src, idx) => {
                if carried_dep.contains(src) {
                    carried_dep.insert(inst.id);
                }
                if let Some(path) = carried_lane.get(src) {
                    let mut next = path.clone();
                    next.push(*idx as usize);
                    carried_lane.insert(inst.id, next);
                }
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                collect_loop_block_ops(then, block_ops, carried_dep, carried_lane);
                collect_loop_block_ops(otherwise, block_ops, carried_dep, carried_lane);
                if carried_dep.contains(condition)
                    || carried_dep.contains(&then.result)
                    || carried_dep.contains(&otherwise.result)
                {
                    carried_dep.insert(inst.id);
                }
            }
            other => {
                if op_depends_on_set(other, carried_dep) {
                    carried_dep.insert(inst.id);
                }
            }
        }
    }
}

/// Computes exact closed-form sound bounds for loop-carried scalar lanes whose
/// update on every control-flow path either resets to a carried-independent
/// value `r ∈ R`, preserves `carried[lane]`, or shifts `carried[lane] ± d`
/// where `d ∈ D` has zero transitive dependency on `Op::Carried`:
/// `base = init ⊔ R`, `bound = [base.lo + N * min(0, D.lo), base.hi + N * max(0, D.hi)]`.
/// Non-affine lanes are marked with `Interval::top()` so normal Tarski widening handles them.
pub(super) fn extract_additive_loop_bounds(
    block: &Block,
    ty: Type,
    count: u32,
    init: &AbsVal,
    body_env: &HashMap<ValueId, AbsVal>,
    structs: &[StructDef],
    strict_wrapping: bool,
) -> Option<AbsVal> {
    let mut ctx = AdditiveCtx {
        body_env,
        block_ops: HashMap::new(),
        carried_dep: HashSet::new(),
        carried_lane: HashMap::new(),
    };
    collect_loop_block_ops(
        block,
        &mut ctx.block_ops,
        &mut ctx.carried_dep,
        &mut ctx.carried_lane,
    );

    let mut any_additive = false;
    let out = build_additive_tree(
        block.result,
        ty,
        &mut Vec::new(),
        count,
        init,
        &ctx,
        structs,
        strict_wrapping,
        &mut any_additive,
    );
    if any_additive { Some(out) } else { None }
}

fn op_depends_on_set(op: &Op, dep: &HashSet<ValueId>) -> bool {
    match op {
        Op::Carried => true,
        Op::Unary(_, a) | Op::Extract(a, _) | Op::Emit(a) | Op::Exchange(a, _) => dep.contains(a),
        Op::Binary(_, a, b) | Op::Subscript(a, b) => dep.contains(a) || dep.contains(b),
        Op::At(_, a) | Op::AtLinear(_, a) => dep.contains(a),
        Op::AtFiltered { at, .. } => dep.contains(at),
        Op::Part { path, .. } => path
            .iter()
            .any(|s| matches!(s, crate::Step::Index(v) if dep.contains(v))),
        Op::Put(_, a, b) => dep.contains(a) || dep.contains(b),
        Op::Construct(xs) | Op::Call(_, xs) | Op::Intrinsic(_, xs) => {
            xs.iter().any(|x| dep.contains(x))
        }
        Op::If {
            condition,
            then,
            otherwise,
        } => {
            dep.contains(condition)
                || block_depends_on_set(then, dep)
                || block_depends_on_set(otherwise, dep)
        }
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            dep.contains(scrutinee)
                || block_depends_on_set(otherwise, dep)
                || arms.iter().any(|(_, b)| block_depends_on_set(b, dep))
        }
        Op::Loop {
            bound,
            init,
            until,
            body,
            ..
        } => {
            bound.is_some_and(|b| dep.contains(&b))
                || dep.contains(init)
                || until.as_ref().is_some_and(|u| block_depends_on_set(u, dep))
                || block_depends_on_set(body, dep)
        }
        Op::Each { body, .. } | Op::Lanes { body } => block_depends_on_set(body, dep),
        _ => false,
    }
}

fn block_depends_on_set(block: &Block, outer_dep: &HashSet<ValueId>) -> bool {
    let mut local = outer_dep.clone();
    for inst in &block.body {
        if op_depends_on_set(&inst.op, &local) {
            local.insert(inst.id);
        }
    }
    local.contains(&block.result)
}

fn eval_carried_indep_scalar(
    val_id: ValueId,
    extract_path: &[usize],
    ctx: &AdditiveCtx<'_>,
    depth: u32,
) -> Option<Interval> {
    if depth > 16 || ctx.carried_dep.contains(&val_id) {
        return None;
    }
    if let Some(mut v) = ctx.body_env.get(&val_id).cloned() {
        for &idx in extract_path {
            v = v.extract(idx);
        }
        let iv = v.as_interval();
        return iv.is_finite().then_some(iv);
    }
    match ctx.block_ops.get(&val_id).copied()? {
        Op::Const(v) => {
            let mut av = IntervalInterp::abs_const(v);
            for &idx in extract_path {
                av = av.extract(idx);
            }
            let iv = av.as_interval();
            iv.is_finite().then_some(iv)
        }
        Op::Construct(parts) if !extract_path.is_empty() => {
            let part = *parts.get(extract_path[0])?;
            eval_carried_indep_scalar(part, &extract_path[1..], ctx, depth + 1)
        }
        Op::Extract(src, idx) => {
            let mut next = Vec::with_capacity(extract_path.len() + 1);
            next.push(*idx as usize);
            next.extend_from_slice(extract_path);
            eval_carried_indep_scalar(*src, &next, ctx, depth + 1)
        }
        Op::Unary(UnaryOp::Neg, a) if extract_path.is_empty() => {
            let iv = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?.neg();
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Add, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.add(ib);
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Sub, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.sub(ib);
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Mul, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.mul(ib);
            iv.is_finite().then_some(iv)
        }
        Op::If {
            then, otherwise, ..
        } => {
            let ta = eval_carried_indep_scalar(then.result, extract_path, ctx, depth + 1)?;
            let tb = eval_carried_indep_scalar(otherwise.result, extract_path, ctx, depth + 1)?;
            let iv = ta.join(tb);
            iv.is_finite().then_some(iv)
        }
        _ => None,
    }
}

fn classify_lane_step(
    val_id: ValueId,
    extract_path: &[usize],
    target_lane: &[usize],
    ctx: &AdditiveCtx<'_>,
    depth: u32,
) -> Option<LaneAffine> {
    if depth > 24 {
        return None;
    }
    if let Some(prefix) = ctx.carried_lane.get(&val_id)
        && prefix.len() + extract_path.len() == target_lane.len()
        && target_lane[..prefix.len()] == prefix[..]
        && target_lane[prefix.len()..] == *extract_path
    {
        return Some(LaneAffine {
            reset: None,
            delta: Some(Interval::point(0.0)),
        });
    }
    if !ctx.carried_dep.contains(&val_id) {
        let iv = eval_carried_indep_scalar(val_id, extract_path, ctx, 0)?;
        return Some(LaneAffine {
            reset: Some(iv),
            delta: None,
        });
    }
    match ctx.block_ops.get(&val_id).copied()? {
        Op::Construct(parts) if !extract_path.is_empty() => {
            let part = *parts.get(extract_path[0])?;
            classify_lane_step(part, &extract_path[1..], target_lane, ctx, depth + 1)
        }
        Op::Extract(src, idx) => {
            let mut next = Vec::with_capacity(extract_path.len() + 1);
            next.push(*idx as usize);
            next.extend_from_slice(extract_path);
            classify_lane_step(*src, &next, target_lane, ctx, depth + 1)
        }
        Op::If {
            then, otherwise, ..
        } => {
            let a = classify_lane_step(then.result, extract_path, target_lane, ctx, depth + 1)?;
            let b =
                classify_lane_step(otherwise.result, extract_path, target_lane, ctx, depth + 1)?;
            Some(a.join(b))
        }
        Op::Binary(BinaryOp::Add, a, b) if extract_path.is_empty() => {
            if !ctx.carried_dep.contains(b) {
                let d = eval_carried_indep_scalar(*b, &[], ctx, 0)?;
                classify_lane_step(*a, &[], target_lane, ctx, depth + 1)?.shift(d)
            } else if !ctx.carried_dep.contains(a) {
                let d = eval_carried_indep_scalar(*a, &[], ctx, 0)?;
                classify_lane_step(*b, &[], target_lane, ctx, depth + 1)?.shift(d)
            } else {
                None
            }
        }
        Op::Binary(BinaryOp::Sub, a, b) if extract_path.is_empty() => {
            if !ctx.carried_dep.contains(b) {
                let d = eval_carried_indep_scalar(*b, &[], ctx, 0)?;
                classify_lane_step(*a, &[], target_lane, ctx, depth + 1)?.shift(d.neg())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_additive_tree(
    result_id: ValueId,
    ty: Type,
    path: &mut Vec<usize>,
    count: u32,
    init: &AbsVal,
    ctx: &AdditiveCtx<'_>,
    structs: &[StructDef],
    strict_wrapping: bool,
    any_additive: &mut bool,
) -> AbsVal {
    match (ty, init) {
        (Type::Vector(s, n), AbsVal::Aggregate(init_parts))
            if init_parts.len() == usize::from(n) =>
        {
            let elem_ty = Type::Scalar(s);
            let mut out = Vec::with_capacity(init_parts.len());
            for (i, init_p) in init_parts.iter().enumerate() {
                path.push(i);
                out.push(build_additive_tree(
                    result_id,
                    elem_ty,
                    path,
                    count,
                    init_p,
                    ctx,
                    structs,
                    strict_wrapping,
                    any_additive,
                ));
                path.pop();
            }
            AbsVal::Aggregate(out)
        }
        (Type::Struct(idx), AbsVal::Aggregate(init_parts)) => {
            if let Some(def) = structs.get(idx as usize)
                && def.fields.len() == init_parts.len()
            {
                let mut out = Vec::with_capacity(init_parts.len());
                for (i, (field, init_p)) in def.fields.iter().zip(init_parts).enumerate() {
                    path.push(i);
                    out.push(build_additive_tree(
                        result_id,
                        field.ty,
                        path,
                        count,
                        init_p,
                        ctx,
                        structs,
                        strict_wrapping,
                        any_additive,
                    ));
                    path.pop();
                }
                return AbsVal::Aggregate(out);
            }
            AbsVal::scalar(Interval::top())
        }
        (Type::Float | Type::Double | Type::Int | Type::Long, AbsVal::Scalar(init_s)) => {
            if init_s.iv.is_finite()
                && let Some(affine) = classify_lane_step(result_id, path, path, ctx, 0)
            {
                let base = match affine.reset {
                    Some(r) if r.is_finite() => init_s.iv.join(r),
                    Some(_) => return AbsVal::scalar(Interval::top()),
                    None => init_s.iv,
                };
                let d = match affine.delta {
                    Some(d) if d.is_finite() => d,
                    Some(_) => return AbsVal::scalar(Interval::top()),
                    None => Interval::point(0.0),
                };
                let n = f64::from(count);
                let lo = base.lo + (d.lo * n).min(0.0);
                let hi = base.hi + (d.hi * n).max(0.0);
                let raw = Interval {
                    lo,
                    hi,
                    may_be_nan: false,
                    may_be_inf: Interval::exceeds_f32(lo) || Interval::exceeds_f32(hi),
                };
                let iv = match ty {
                    Type::Int => {
                        if strict_wrapping
                            && (raw.lo < f64::from(i32::MIN) || raw.hi > f64::from(i32::MAX))
                        {
                            Interval::i32_range()
                        } else {
                            raw.clamp_i32()
                        }
                    }
                    Type::Long => {
                        if strict_wrapping
                            && (raw.lo < i64::MIN as f64 || raw.hi > i64::MAX as f64)
                        {
                            Interval::i64_range()
                        } else {
                            raw.clamp_i64()
                        }
                    }
                    _ => raw,
                };
                *any_additive = true;
                return AbsVal::scalar(iv);
            }
            AbsVal::scalar(Interval::top())
        }
        (Type::Vector(_, n), _) => {
            AbsVal::Aggregate(vec![AbsVal::scalar(Interval::top()); usize::from(n)])
        }
        _ => AbsVal::scalar(Interval::top()),
    }
}

/// Replaces scalar lanes where an exact closed-form additive bound was proved
/// (`!may_be_nan`), leaving all non-additive lanes (`top()`) untouched.
pub(super) fn apply_additive_bounds(cur: &AbsVal, add_b: &AbsVal) -> AbsVal {
    match (cur, add_b) {
        (AbsVal::Scalar(_), AbsVal::Scalar(b)) if !b.iv.may_be_nan => AbsVal::Scalar(*b),
        (AbsVal::Aggregate(xs), AbsVal::Aggregate(ys)) if xs.len() == ys.len() => {
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| apply_additive_bounds(x, y))
                    .collect(),
            )
        }
        _ => cur.clone(),
    }
}

pub(super) fn intervals_equal(a: &AbsVal, b: &AbsVal) -> bool {
    let fa = a.flatten_intervals();
    let fb = b.flatten_intervals();
    fa.len() == fb.len()
        && fa.iter().zip(&fb).all(|(x, y)| {
            x.lo.to_bits() == y.lo.to_bits()
                && x.hi.to_bits() == y.hi.to_bits()
                && x.may_be_nan == y.may_be_nan
                && x.may_be_inf == y.may_be_inf
        })
}
