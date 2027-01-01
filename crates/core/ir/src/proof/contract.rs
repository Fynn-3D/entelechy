//! Compile-time verification of `fn` `requires` preconditions and `ensures`
//! postconditions using Octagon relational analysis, path-sensitive interval
//! abstract interpretation, and E-Graph algebraic saturation.

use std::collections::{BTreeSet, HashMap};

use crate::egraph::{
    ConstVal, EGraph, ENode, Id, RewriteMode, SaturateLimits, lift_function, probe_disagreement,
    saturate_until,
};
use crate::{BinaryOp, Function, Intrinsic, Module, Type, UnaryOp, Validated, ValueId};

use super::ProofAssumptions;
use super::interp::{CallRelContext, FnScope, IntervalInterp};
use super::interval::{AbsScalar, AbsVal, Interval};
use super::invariant::{
    InvExpr, ParsedInvariant, RelOp, coerce_inv_pair, field_index_and_type, parse_conjunction,
    project_egraph,
};
use super::octagon::{OctVar, Octagon};

/// One function's compile-time `requires` / `ensures` contract clauses,
/// attached by IR function index (`module.functions[fn_index]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnContractSpec {
    /// Index into `module.functions`.
    pub fn_index: usize,
    /// Human-readable function name for diagnostics.
    pub name: String,
    /// Parameter names in order matching `module.functions[fn_index].args`.
    pub arg_names: Vec<String>,
    /// Precondition clause texts (e.g. `"b > 0.0"`, `"lo <= hi"`, `"b != 0"`).
    pub requires: Vec<String>,
    /// Postcondition clause texts (e.g. `"result >= 0.0"`, `"result == a + b"`).
    pub ensures: Vec<String>,
}

/// Which side of a function contract failed static verification.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContractViolationKind {
    /// Caller could not prove a `requires` precondition at `call_site`.
    PreconditionAtCall {
        /// `None` for `module.entry`, `Some(i)` for `module.functions[i]`.
        caller_fn: Option<usize>,
        /// Instruction `ValueId` of the `Op::Call` inside the caller.
        call_site: ValueId,
        /// Index into `spec.requires`.
        clause_index: usize,
    },
    /// Function body could not prove an `ensures` postcondition.
    Postcondition {
        /// Index into `spec.ensures`.
        clause_index: usize,
    },
}

/// A compile-time function contract violation reported by [`verify_fn_contracts`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractViolation {
    /// Index into the caller's `specs` slice.
    pub spec_index: usize,
    /// Function name.
    pub fn_name: String,
    /// The violated clause text.
    pub clause: String,
    /// Where the violation occurred.
    pub kind: ContractViolationKind,
    /// Machine-checked reason or counterexample.
    pub reason: String,
}

/// Verifies every function's `ensures` postconditions under its `requires`
/// assumptions, and checks every reachable `Op::Call` to contracted functions
/// against their `requires` preconditions using path-sensitive abstract
/// interpretation and Octagon relational constraints.
pub fn verify_fn_contracts(
    module: &Validated,
    assumptions: &ProofAssumptions,
    specs: &[FnContractSpec],
    limits: SaturateLimits,
) -> Vec<ContractViolation> {
    if specs.is_empty() {
        return Vec::new();
    }
    let mut by_fn: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, spec) in specs.iter().enumerate() {
        by_fn.entry(spec.fn_index).or_default().push(idx);
    }

    // Iterate to a fixed point so no function's `ensures` is ever trusted while
    // its own `requires` (or a transitive callee's) fails at a reachable call.
    let mut revoked: BTreeSet<usize> = BTreeSet::new();
    let max_rounds = specs.len().saturating_add(1);
    let mut final_violations = Vec::new();

    for _ in 0..max_rounds {
        let mut violations = Vec::new();
        let mut all_calls = Vec::new();
        let mut verified_ensures: Vec<FnContractSpec> = Vec::new();

        // 1. Verify each contracted function's `ensures` postconditions under its
        //    `requires` assumptions, using only non-revoked callee `ensures`.
        for (spec_index, spec) in specs.iter().enumerate() {
            let Some(func) = module.functions.get(spec.fn_index) else {
                continue;
            };
            let mut interp = IntervalInterp::new(module, assumptions)
                .with_strict_wrapping()
                .with_record_calls()
                .with_verified_contracts(&verified_ensures);
            let (arg_vals, rel) = seed_fn_args(&interp, func, spec);
            let (results, arg_ids, oct) = interp.eval_function_detailed(
                FnScope::Helper(spec.fn_index),
                func,
                &arg_vals,
                &rel,
            );
            all_calls.extend(interp.take_observed_calls());

            let Some(ret_abs) = results.first() else {
                continue;
            };
            let ret_id = func.results.first().copied();
            let before_violations = violations.len();
            for (clause_index, clause_text) in spec.ensures.iter().enumerate() {
                if let Err(reason) = check_postcondition(
                    module,
                    func,
                    spec,
                    &interp,
                    &arg_vals,
                    ret_abs,
                    &arg_ids,
                    ret_id,
                    &oct,
                    clause_text,
                    limits,
                ) {
                    violations.push(ContractViolation {
                        spec_index,
                        fn_name: spec.name.clone(),
                        clause: clause_text.clone(),
                        kind: ContractViolationKind::Postcondition { clause_index },
                        reason,
                    });
                }
            }
            if violations.len() == before_violations
                && !revoked.contains(&spec_index)
                && !spec.ensures.is_empty()
            {
                verified_ensures.push(FnContractSpec {
                    fn_index: spec.fn_index,
                    name: spec.name.clone(),
                    arg_names: spec.arg_names.clone(),
                    requires: Vec::new(),
                    ensures: spec.ensures.clone(),
                });
            }
        }

        // 2. Observe every reachable `Op::Call` from `entry`, `init`, and `merge`
        //    under `strict_wrapping` using only admitted non-revoked `ensures`.
        let mut entry_interp = IntervalInterp::new(module, assumptions)
            .with_strict_wrapping()
            .with_record_calls()
            .with_verified_contracts(&verified_ensures);
        let _ = entry_interp.eval_function_in(
            FnScope::Entry,
            &module.entry,
            &[],
            &CallRelContext::default(),
        );
        if let Some(init) = &module.init {
            let _ =
                entry_interp.eval_function_in(FnScope::Init, init, &[], &CallRelContext::default());
        }
        if let Some(merge) = &module.merge {
            let merge_args: Vec<_> = merge
                .args
                .iter()
                .map(|&ty| entry_interp.unconstrained_for_type(ty))
                .collect();
            let _ = entry_interp.eval_function_in(
                FnScope::Merge,
                merge,
                &merge_args,
                &CallRelContext::default(),
            );
        }
        all_calls.extend(entry_interp.take_observed_calls());

        // 3. Verify every observed call against the callee's `requires` clauses.
        let mut seen: BTreeSet<(usize, ContractViolationKind)> = BTreeSet::new();
        let mut newly_revoked = false;
        for call in &all_calls {
            let Some(spec_indices) = by_fn.get(&call.callee) else {
                continue;
            };
            let Some(callee_fn) = module.functions.get(call.callee) else {
                continue;
            };
            let caller_fn = match call.caller {
                FnScope::Helper(i) => Some(i),
                FnScope::Entry | FnScope::Init | FnScope::Merge => None,
            };
            for &spec_index in spec_indices {
                let spec = &specs[spec_index];
                for (clause_index, clause_text) in spec.requires.iter().enumerate() {
                    if let Err(reason) = check_precondition(
                        module,
                        callee_fn,
                        spec,
                        &entry_interp,
                        &call.args,
                        &call.rel,
                        clause_text,
                    ) {
                        let kind = ContractViolationKind::PreconditionAtCall {
                            caller_fn,
                            call_site: call.call_site,
                            clause_index,
                        };
                        if seen.insert((spec_index, kind.clone())) {
                            if revoked.insert(spec_index) {
                                newly_revoked = true;
                            }
                            violations.push(ContractViolation {
                                spec_index,
                                fn_name: spec.name.clone(),
                                clause: clause_text.clone(),
                                kind,
                                reason,
                            });
                        }
                    }
                }
            }
        }

        final_violations = violations;
        if !newly_revoked {
            break;
        }
    }

    final_violations
}

/// Tightens incoming abstract arguments and relational context with a
/// statically verified function's `requires` clauses.
pub(super) fn apply_verified_requires_to_args(
    func: &Function,
    spec: &FnContractSpec,
    args: &mut [AbsVal],
    rel: &mut CallRelContext,
) {
    if args.len() != func.args.len() {
        return;
    }
    for clause_text in &spec.requires {
        let Ok(clauses) = parse_conjunction(clause_text) else {
            continue;
        };
        for clause in clauses {
            apply_requires_clause(func, spec, &clause, args, rel);
        }
    }
}

/// Tightens a scalar call result with a statically verified callee's `ensures`
/// constant-bound clauses (e.g. `result >= 0`, `result <= 255`, `result != 0`).
pub(super) fn apply_verified_ensures_to_result(
    ty: Type,
    spec: &FnContractSpec,
    result: &mut AbsVal,
) {
    if !matches!(ty, Type::Int | Type::Long | Type::Float | Type::Double) {
        return;
    }
    for clause_text in &spec.ensures {
        let Ok(clauses) = parse_conjunction(clause_text) else {
            continue;
        };
        for clause in clauses {
            if is_result_ref(&clause.lhs)
                && let Some(c) = eval_const(&clause.rhs)
            {
                refine_arg_const(ty, result, clause.rel, c);
            } else if is_result_ref(&clause.rhs)
                && let Some(c) = eval_const(&clause.lhs)
            {
                refine_arg_const(ty, result, flip_rel(clause.rel), c);
            }
        }
    }
}

fn is_result_ref(expr: &InvExpr) -> bool {
    matches!(expr, InvExpr::Ref(parts) if parts.len() == 1 && parts[0] == "result")
}

/// Seeds abstract argument values and relational constraints from a function's
/// `requires` clauses.
fn seed_fn_args(
    interp: &IntervalInterp<'_>,
    func: &Function,
    spec: &FnContractSpec,
) -> (Vec<AbsVal>, CallRelContext) {
    let mut args: Vec<AbsVal> = func
        .args
        .iter()
        .map(|&ty| interp.abstract_of_type(ty, Interval::any_finite()))
        .collect();
    let mut rel = CallRelContext::default();

    for clause_text in &spec.requires {
        let Ok(clauses) = parse_conjunction(clause_text) else {
            continue;
        };
        for clause in clauses {
            apply_requires_clause(func, spec, &clause, &mut args, &mut rel);
        }
    }
    (args, rel)
}

fn find_arg_index(spec: &FnContractSpec, expr: &InvExpr) -> Option<usize> {
    let InvExpr::Ref(parts) = expr else {
        return None;
    };
    if parts.len() != 1 {
        return None;
    }
    spec.arg_names.iter().position(|n| n == &parts[0])
}

fn eval_const(expr: &InvExpr) -> Option<f64> {
    match expr {
        InvExpr::Num(v) => Some(*v),
        InvExpr::Neg(inner) => eval_const(inner).map(|v| -v),
        InvExpr::Bin(op, a, b) => {
            let x = eval_const(a)?;
            let y = eval_const(b)?;
            match op {
                BinaryOp::Add => Some(x + y),
                BinaryOp::Sub => Some(x - y),
                BinaryOp::Mul => Some(x * y),
                BinaryOp::Div if y != 0.0 => Some(x / y),
                _ => None,
            }
        }
        _ => None,
    }
}

fn flip_rel(rel: RelOp) -> RelOp {
    match rel {
        RelOp::Eq => RelOp::Eq,
        RelOp::Ne => RelOp::Ne,
        RelOp::Ge => RelOp::Le,
        RelOp::Le => RelOp::Ge,
        RelOp::Gt => RelOp::Lt,
        RelOp::Lt => RelOp::Gt,
    }
}

fn apply_requires_clause(
    func: &Function,
    spec: &FnContractSpec,
    clause: &ParsedInvariant,
    args: &mut [AbsVal],
    rel: &mut CallRelContext,
) {
    // 1. Unary bound on a single argument against a constant: `a >= c` or `c <= a`.
    if let (Some(idx), Some(c)) = (find_arg_index(spec, &clause.lhs), eval_const(&clause.rhs)) {
        refine_arg_const(func.args[idx], &mut args[idx], clause.rel, c);
        return;
    }
    if let (Some(c), Some(idx)) = (eval_const(&clause.lhs), find_arg_index(spec, &clause.rhs)) {
        refine_arg_const(func.args[idx], &mut args[idx], flip_rel(clause.rel), c);
        return;
    }

    // 2. Pairwise integer relation between two arguments: `a <= b`, `a < b`, `a == b`, etc.
    if let (Some(ia), Some(ib)) = (
        find_arg_index(spec, &clause.lhs),
        find_arg_index(spec, &clause.rhs),
    ) && ia != ib
        && func.args.get(ia) == Some(&Type::Int)
        && func.args.get(ib) == Some(&Type::Int)
    {
        match clause.rel {
            RelOp::Le => rel.arg_diffs.push((ia, ib, 0)),
            RelOp::Lt => rel.arg_diffs.push((ia, ib, -1)),
            RelOp::Ge => rel.arg_diffs.push((ib, ia, 0)),
            RelOp::Gt => rel.arg_diffs.push((ib, ia, -1)),
            RelOp::Eq => {
                rel.arg_diffs.push((ia, ib, 0));
                rel.arg_diffs.push((ib, ia, 0));
            }
            RelOp::Ne => {}
        }
    }
}

fn refine_arg_const(ty: Type, slot: &mut AbsVal, rel: RelOp, c: f64) {
    let prev = slot.as_scalar();
    let is_int = matches!(ty, Type::Int | Type::Long);
    let next = match rel {
        RelOp::Ge => {
            let mut s =
                AbsScalar::from_interval(prev.iv.intersect(Interval::range(c, f64::INFINITY)));
            if prev.nonzero {
                s.nonzero = true;
                s.min_abs = s.min_abs.max(prev.min_abs);
            }
            s
        }
        RelOp::Gt => {
            let lo = if is_int { c.floor() + 1.0 } else { c };
            let mut s =
                AbsScalar::from_interval(prev.iv.intersect(Interval::range(lo, f64::INFINITY)));
            if c >= 0.0 || prev.nonzero {
                s.nonzero = true;
                s.min_abs = s.min_abs.max(prev.min_abs);
                if c > 0.0 {
                    s.min_abs = s.min_abs.max(c);
                }
            }
            s
        }
        RelOp::Le => {
            let mut s =
                AbsScalar::from_interval(prev.iv.intersect(Interval::range(f64::NEG_INFINITY, c)));
            if prev.nonzero {
                s.nonzero = true;
                s.min_abs = s.min_abs.max(prev.min_abs);
            }
            s
        }
        RelOp::Lt => {
            let hi = if is_int { c.ceil() - 1.0 } else { c };
            let mut s =
                AbsScalar::from_interval(prev.iv.intersect(Interval::range(f64::NEG_INFINITY, hi)));
            if c <= 0.0 || prev.nonzero {
                s.nonzero = true;
                s.min_abs = s.min_abs.max(prev.min_abs);
                if c < 0.0 {
                    s.min_abs = s.min_abs.max(-c);
                }
            }
            s
        }
        RelOp::Eq => AbsScalar::from_interval(prev.iv.intersect(Interval::point(c))),
        RelOp::Ne if c == 0.0 => prev.with_nonzero(is_int),
        RelOp::Ne => prev,
    };
    *slot = AbsVal::Scalar(next);
}

#[allow(clippy::too_many_arguments)]
fn check_precondition(
    module: &Module,
    callee: &Function,
    spec: &FnContractSpec,
    interp: &IntervalInterp<'_>,
    call_args: &[AbsVal],
    call_rel: &CallRelContext,
    clause_text: &str,
) -> Result<(), String> {
    let clauses = parse_conjunction(clause_text)
        .map_err(|msg| format!("invalid precondition syntax `{clause_text}`: {msg}"))?;
    for clause in &clauses {
        if proves_call_rel(spec, call_rel, clause) {
            continue;
        }
        let ls = eval_fn_clause_scalar(module, callee, spec, interp, call_args, None, &clause.lhs)?;
        let rs = eval_fn_clause_scalar(module, callee, spec, interp, call_args, None, &clause.rhs)?;
        if proves_scalar_rel(ls, rs, clause.rel) {
            continue;
        }
        return Err(format!(
            "cannot prove `{clause_text}` at call to `{}` (lhs in [{}, {}], rhs in [{}, {}])",
            spec.name, ls.iv.lo, ls.iv.hi, rs.iv.lo, rs.iv.hi
        ));
    }
    Ok(())
}

fn proves_call_rel(
    spec: &FnContractSpec,
    call_rel: &CallRelContext,
    clause: &ParsedInvariant,
) -> bool {
    let (Some(ia), Some(ib)) = (
        find_arg_index(spec, &clause.lhs),
        find_arg_index(spec, &clause.rhs),
    ) else {
        return false;
    };
    let diff_le = |a: usize, b: usize, bound: i64| -> bool {
        call_rel
            .arg_diffs
            .iter()
            .any(|&(x, y, c)| x == a && y == b && c <= bound)
    };
    match clause.rel {
        RelOp::Le => diff_le(ia, ib, 0),
        RelOp::Lt => diff_le(ia, ib, -1),
        RelOp::Ge => diff_le(ib, ia, 0),
        RelOp::Gt => diff_le(ib, ia, -1),
        RelOp::Eq => diff_le(ia, ib, 0) && diff_le(ib, ia, 0),
        RelOp::Ne => diff_le(ia, ib, -1) || diff_le(ib, ia, -1),
    }
}

#[allow(clippy::too_many_arguments)]
fn check_postcondition(
    module: &Module,
    func: &Function,
    spec: &FnContractSpec,
    interp: &IntervalInterp<'_>,
    arg_vals: &[AbsVal],
    ret_abs: &AbsVal,
    arg_ids: &HashMap<usize, ValueId>,
    ret_id: Option<ValueId>,
    oct: &Octagon,
    clause_text: &str,
    limits: SaturateLimits,
) -> Result<(), String> {
    let clauses = parse_conjunction(clause_text)
        .map_err(|msg| format!("invalid postcondition syntax `{clause_text}`: {msg}"))?;
    for clause in &clauses {
        // 1. Direct Octagon check for relational integer postconditions (`result >= lo`, `result <= hi`, etc.).
        if proves_fn_oct(spec, arg_ids, ret_id, oct, clause) {
            continue;
        }
        // 2. Sound scalar interval + nonzero check.
        if clause.rel != RelOp::Eq {
            let ls = eval_fn_clause_scalar(
                module,
                func,
                spec,
                interp,
                arg_vals,
                Some(ret_abs),
                &clause.lhs,
            )?;
            let rs = eval_fn_clause_scalar(
                module,
                func,
                spec,
                interp,
                arg_vals,
                Some(ret_abs),
                &clause.rhs,
            )?;
            if proves_scalar_rel(ls, rs, clause.rel) {
                continue;
            }
        }
        // 3. E-Graph algebraic equality / symbolic difference check over `func`.
        match proves_fn_egraph(module, func, spec, clause, limits) {
            Ok(()) => continue,
            Err(reason) => return Err(reason),
        }
    }
    Ok(())
}

fn oct_var_for_ref(
    spec: &FnContractSpec,
    arg_ids: &HashMap<usize, ValueId>,
    ret_id: Option<ValueId>,
    expr: &InvExpr,
) -> Option<OctVar> {
    let InvExpr::Ref(parts) = expr else {
        return None;
    };
    if parts.len() != 1 {
        return None;
    }
    if parts[0] == "result" {
        return ret_id.map(OctVar::Value);
    }
    let idx = spec.arg_names.iter().position(|n| n == &parts[0])?;
    arg_ids.get(&idx).copied().map(OctVar::Value)
}

fn proves_fn_oct(
    spec: &FnContractSpec,
    arg_ids: &HashMap<usize, ValueId>,
    ret_id: Option<ValueId>,
    oct: &Octagon,
    clause: &ParsedInvariant,
) -> bool {
    let mut oct = oct.clone();
    // Unary var vs int constant
    if let (Some(v), Some(c)) = (
        oct_var_for_ref(spec, arg_ids, ret_id, &clause.lhs),
        eval_const(&clause.rhs),
    ) && c.fract() == 0.0
    {
        let ci = c as i64;
        let (lo, hi) = oct.bounds(v);
        return match clause.rel {
            RelOp::Ge => lo.is_some_and(|l| l >= ci),
            RelOp::Gt => lo.is_some_and(|l| l > ci),
            RelOp::Le => hi.is_some_and(|h| h <= ci),
            RelOp::Lt => hi.is_some_and(|h| h < ci),
            RelOp::Eq => lo == Some(ci) && hi == Some(ci),
            RelOp::Ne => {
                (ci == 0 && oct.proves_nonzero(v))
                    || lo.is_some_and(|l| l > ci)
                    || hi.is_some_and(|h| h < ci)
            }
        };
    }
    if let (Some(va), Some(vb)) = (
        oct_var_for_ref(spec, arg_ids, ret_id, &clause.lhs),
        oct_var_for_ref(spec, arg_ids, ret_id, &clause.rhs),
    ) {
        return match clause.rel {
            RelOp::Le => oct.proves_diff_le(va, vb, 0),
            RelOp::Lt => oct.proves_diff_le(va, vb, -1),
            RelOp::Ge => oct.proves_diff_le(vb, va, 0),
            RelOp::Gt => oct.proves_diff_le(vb, va, -1),
            RelOp::Eq => oct.proves_diff_le(va, vb, 0) && oct.proves_diff_le(vb, va, 0),
            RelOp::Ne => oct.proves_diff_le(va, vb, -1) || oct.proves_diff_le(vb, va, -1),
        };
    }
    false
}

fn proves_scalar_rel(ls: AbsScalar, rs: AbsScalar, rel: RelOp) -> bool {
    let diff = ls.iv.sub(rs.iv);
    if diff.is_finite() {
        let by_diff = match rel {
            RelOp::Eq => diff.lo == 0.0 && diff.hi == 0.0,
            RelOp::Ne => diff.lo > 0.0 || diff.hi < 0.0,
            RelOp::Ge => diff.lo >= 0.0,
            RelOp::Gt => diff.lo > 0.0,
            RelOp::Le => diff.hi <= 0.0,
            RelOp::Lt => diff.hi < 0.0,
        };
        if by_diff {
            return true;
        }
    } else if !ls.iv.may_be_nan && !rs.iv.may_be_nan {
        let (llo, lhi) = (ls.iv.eff_lo(), ls.iv.eff_hi());
        let (rlo, rhi) = (rs.iv.eff_lo(), rs.iv.eff_hi());
        let by_ends = match rel {
            RelOp::Eq => llo == lhi && rlo == rhi && llo == rlo,
            RelOp::Ne => llo > rhi || lhi < rlo,
            RelOp::Ge => llo >= rhi,
            RelOp::Gt => llo > rhi,
            RelOp::Le => lhi <= rlo,
            RelOp::Lt => lhi < rlo,
        };
        if by_ends {
            return true;
        }
    }
    // Check strict nonzero comparisons against literal 0.
    let rhs_zero = rs.iv.is_finite() && rs.iv.lo == 0.0 && rs.iv.hi == 0.0;
    let lhs_zero = ls.iv.is_finite() && ls.iv.lo == 0.0 && ls.iv.hi == 0.0;
    match rel {
        RelOp::Ne => (rhs_zero && ls.nonzero) || (lhs_zero && rs.nonzero),
        RelOp::Gt => rhs_zero && ls.nonzero && !ls.iv.may_be_nan && ls.iv.lo >= 0.0,
        RelOp::Lt => rhs_zero && ls.nonzero && !ls.iv.may_be_nan && ls.iv.hi <= 0.0,
        _ => false,
    }
}

fn eval_fn_clause_scalar(
    module: &Module,
    func: &Function,
    spec: &FnContractSpec,
    interp: &IntervalInterp<'_>,
    arg_vals: &[AbsVal],
    ret_abs: Option<&AbsVal>,
    expr: &InvExpr,
) -> Result<AbsScalar, String> {
    match expr {
        InvExpr::Num(v) => Ok(AbsScalar::from_interval(Interval::point(*v))),
        InvExpr::Ref(parts) => {
            resolve_fn_ref_scalar(module, func, spec, interp, arg_vals, ret_abs, parts)
        }
        InvExpr::Neg(inner) => {
            Ok(eval_fn_clause_scalar(module, func, spec, interp, arg_vals, ret_abs, inner)?.neg())
        }
        InvExpr::Bin(op, a, b) => {
            let sa = eval_fn_clause_scalar(module, func, spec, interp, arg_vals, ret_abs, a)?;
            let sb = eval_fn_clause_scalar(module, func, spec, interp, arg_vals, ret_abs, b)?;
            Ok(match op {
                BinaryOp::Add => AbsScalar::from_interval(sa.iv.add(sb.iv)),
                BinaryOp::Sub => AbsScalar::from_interval(sa.iv.sub(sb.iv)),
                BinaryOp::Mul => sa.mul(sb),
                BinaryOp::Div => sa.div(sb).0,
                _ => AbsScalar::from_interval(Interval::top()),
            })
        }
        InvExpr::Call(name, args) => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_fn_clause_scalar(
                    module, func, spec, interp, arg_vals, ret_abs, a,
                )?);
            }
            Ok(match (name.as_str(), vals.as_slice()) {
                ("abs", [x]) => x.abs(),
                ("min", [a, b]) => AbsScalar::from_interval(a.iv.min(b.iv)),
                ("max", [a, b]) => AbsScalar::from_interval(a.iv.max(b.iv)),
                ("sin" | "cos", [x]) if x.iv.is_finite() => {
                    AbsScalar::from_interval(Interval::range(-1.0, 1.0))
                }
                ("sqrt", [x]) if x.iv.is_finite() && x.iv.lo >= 0.0 => {
                    AbsScalar::from_interval(Interval::range(x.iv.lo.sqrt(), x.iv.hi.sqrt()))
                }
                _ => AbsScalar::from_interval(Interval::top()),
            })
        }
    }
}

fn func_return_type(func: &Function) -> Option<Type> {
    let ret_id = *func.results.first()?;
    func.body
        .iter()
        .find(|inst| inst.id == ret_id)
        .map(|inst| inst.ty)
}

fn resolve_fn_ref_scalar(
    module: &Module,
    func: &Function,
    spec: &FnContractSpec,
    interp: &IntervalInterp<'_>,
    arg_vals: &[AbsVal],
    ret_abs: Option<&AbsVal>,
    parts: &[String],
) -> Result<AbsScalar, String> {
    if parts.is_empty() {
        return Err("empty identifier in contract".into());
    }
    let head = parts[0].as_str();
    let tail = &parts[1..];
    let project = |mut cur: AbsVal, mut ty: Type| -> Result<AbsScalar, String> {
        for seg in tail {
            let (idx, next_ty) = field_index_and_type(&module.structs, ty, seg)?;
            cur = cur.extract(idx as usize);
            ty = next_ty;
        }
        Ok(cur.as_scalar())
    };
    if head == "result"
        && let Some(ret) = ret_abs
        && let Some(ret_ty) = func_return_type(func)
    {
        return project(ret.clone(), ret_ty);
    }
    if let Some(idx) = spec.arg_names.iter().position(|n| n == head)
        && let (Some(val), Some(&ty)) = (arg_vals.get(idx), func.args.get(idx))
    {
        return project(val.clone(), ty);
    }
    if let Some((idx, param)) = module
        .manifest
        .params
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(interp.param_abs(idx as u32), param.ty);
    }
    if let Some((idx, port)) = module
        .manifest
        .inputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(interp.input_abs(idx as u32), port.ty.element);
    }
    Err(format!("unknown symbol `{}` in contract", parts.join(".")))
}

fn proves_fn_egraph(
    module: &Module,
    func: &Function,
    spec: &FnContractSpec,
    clause: &ParsedInvariant,
    limits: SaturateLimits,
) -> Result<(), String> {
    let mut eg = EGraph::new();
    let lifted = lift_function(
        &mut eg,
        func,
        &module.structs,
        &module.manifest.inputs,
        None,
        0,
    );
    let lhs = lower_fn_inv_to_egraph(&mut eg, module, func, spec, &lifted.results, &clause.lhs)?;
    let rhs = lower_fn_inv_to_egraph(&mut eg, module, func, spec, &lifted.results, &clause.rhs)?;
    let ta = eg.class(lhs).ty;
    let tb = eg.class(rhs).ty;
    let (lhs, rhs) = coerce_inv_pair(&mut eg, lhs, ta, rhs, tb);

    if clause.rel == RelOp::Eq {
        let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
            g.equiv(lhs, rhs)
        });
        if eg.equiv(lhs, rhs) {
            return Ok(());
        }
        if let Some(reason) =
            probe_disagreement(&eg, &module.structs, &module.structs, lhs, rhs, &[])
        {
            return Err(reason);
        }
        return Err(format!(
            "equality postcondition did not unify within {} iterations ({} e-classes)",
            rep.iterations, rep.eclasses
        ));
    }

    if let Some(sub_ty) = BinaryOp::Sub.result_type(eg.class(lhs).ty, eg.class(rhs).ty) {
        let sub_id = eg.add(sub_ty, ENode::Binary(BinaryOp::Sub, lhs, rhs));
        let _ = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
            g.equiv(lhs, rhs) || g.class(sub_id).constant.is_some()
        });
        let const_diff = if eg.equiv(lhs, rhs) {
            Some(0.0)
        } else {
            eg.class(sub_id).constant.and_then(|c| match c {
                ConstVal::Float(b) => Some(f64::from(f32::from_bits(b))),
                ConstVal::Double(b) => Some(f64::from_bits(b)),
                ConstVal::Int(i) => Some(f64::from(i)),
                ConstVal::Long(i) => Some(i as f64),
                ConstVal::Bool(_) => None,
            })
        };
        if let Some(d) = const_diff
            && d.is_finite()
        {
            let holds = match clause.rel {
                RelOp::Ne => d != 0.0,
                RelOp::Ge => d >= 0.0,
                RelOp::Gt => d > 0.0,
                RelOp::Le => d <= 0.0,
                RelOp::Lt => d < 0.0,
                RelOp::Eq => unreachable!(),
            };
            if holds {
                return Ok(());
            }
            return Err(format!(
                "symbolic difference simplified identically to {d}, violating postcondition"
            ));
        }
    }

    Err("postcondition could not be proved from the function body and preconditions".into())
}

fn lower_fn_inv_to_egraph(
    eg: &mut EGraph,
    module: &Module,
    func: &Function,
    spec: &FnContractSpec,
    results: &[Id],
    expr: &InvExpr,
) -> Result<Id, String> {
    match expr {
        InvExpr::Num(v) => Ok(eg.add(
            Type::Float,
            ENode::Const(ConstVal::Float((*v as f32).to_bits())),
        )),
        InvExpr::Ref(parts) => {
            if parts.is_empty() {
                return Err("empty identifier in contract".into());
            }
            let head = parts[0].as_str();
            let tail = &parts[1..];
            if head == "result"
                && let (Some(&res_id), Some(ret_ty)) = (results.first(), func_return_type(func))
            {
                return project_egraph(eg, &module.structs, res_id, ret_ty, tail);
            }
            if let Some(idx) = spec.arg_names.iter().position(|n| n == head)
                && let Some(&arg_ty) = func.args.get(idx)
            {
                let base = eg.add(arg_ty, ENode::Arg(idx as u32));
                return project_egraph(eg, &module.structs, base, arg_ty, tail);
            }
            if let Some((idx, param)) = module
                .manifest
                .params
                .iter()
                .enumerate()
                .find(|(_, p)| p.name == head)
            {
                let base = eg.add(param.ty, ENode::Param(idx as u32));
                return project_egraph(eg, &module.structs, base, param.ty, tail);
            }
            Err(format!("unknown symbol `{}` in contract", parts.join(".")))
        }
        InvExpr::Neg(inner) => {
            let id = lower_fn_inv_to_egraph(eg, module, func, spec, results, inner)?;
            let ty = eg.class(id).ty;
            Ok(eg.add(ty, ENode::Unary(UnaryOp::Neg, id)))
        }
        InvExpr::Bin(op, a, b) => {
            let ea = lower_fn_inv_to_egraph(eg, module, func, spec, results, a)?;
            let eb = lower_fn_inv_to_egraph(eg, module, func, spec, results, b)?;
            let ta = eg.class(ea).ty;
            let tb = eg.class(eb).ty;
            let (ea, eb) = coerce_inv_pair(eg, ea, ta, eb, tb);
            let res_ty = op
                .result_type(eg.class(ea).ty, eg.class(eb).ty)
                .ok_or_else(|| {
                    format!(
                        "type mismatch in contract `{}` between {} and {}",
                        op.symbol(),
                        eg.class(ea).ty,
                        eg.class(eb).ty
                    )
                })?;
            Ok(eg.add(res_ty, ENode::Binary(*op, ea, eb)))
        }
        InvExpr::Call(name, args) => {
            let mut eargs = Vec::with_capacity(args.len());
            for a in args {
                eargs.push(lower_fn_inv_to_egraph(eg, module, func, spec, results, a)?);
            }
            let intr = Intrinsic::from_name(name)
                .ok_or_else(|| format!("unknown function `{name}` in contract"))?;
            let arg_tys: Vec<Type> = eargs.iter().map(|&id| eg.class(id).ty).collect();
            let res_ty = intr
                .result_type(&arg_tys)
                .ok_or_else(|| format!("bad arguments to `{name}` in contract"))?;
            Ok(eg.add(res_ty, ENode::Intrinsic(intr, eargs)))
        }
    }
}
