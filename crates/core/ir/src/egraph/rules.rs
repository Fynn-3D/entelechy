//! Equality saturation rewrite suites (`Exact` and `Algebraic`) for Entelechy IR.
//!
//! - [`RewriteMode::Exact`] applies only identities guaranteed to preserve every
//!   output bit pattern on CPU, JIT, and GPU (no floating-point reassociation).
//! - [`RewriteMode::Algebraic`] adds real-number field/ring axioms, factoring &
//!   distribution, FMA/mix equivalence, Pythagorean trig identities
//!   (`sin(x)^2 + cos(x)^2 = 1`), log/exp cancellation, and vector/struct
//!   componentwise algebraic expansion for symbolic equivalence & conservation
//!   proofs and opt-in algebraic synthesis.

use crate::{BinaryOp, Intrinsic, Scalar, Type, UnaryOp};

use super::core::{ConstVal, EGraph, ENode, Id, SaturateLimits, SaturationReport};

/// Rewrite soundness mode for equality saturation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RewriteMode {
    /// Strictly bit-exact identities (preserves IEEE-754 rounding order).
    Exact,
    /// Real-number algebraic identities (associativity, distributivity,
    /// factoring, FMA/mix, trig/exp/log, componentwise projection).
    Algebraic,
}

/// Action collected during the read phase of one saturation iteration.
enum Action {
    Union(Id, Id, &'static str),
    AddAndUnion(Id, Type, ENode, &'static str),
    /// Build `Binary(op, Binary(op2, ...))` etc. via a tiny two-step tree.
    Build2 {
        target: Id,
        inner_ty: Type,
        inner: ENode,
        outer_ty: Type,
        outer_kind: Outer2,
        rule: &'static str,
    },
    BuildPair {
        target: Id,
        ty_a: Type,
        node_a: ENode,
        ty_b: Type,
        node_b: ENode,
        outer_ty: Type,
        outer_op: BinaryOp,
        rule: &'static str,
    },
    /// `mix(a, b, t) -> a + (b - a) * t`
    MixExpand {
        target: Id,
        ty: Type,
        a: Id,
        b: Id,
        t: Id,
    },
}

enum Outer2 {
    BinaryLeft(BinaryOp, Id),
    BinaryRight(BinaryOp, Id),
    Unary(UnaryOp),
    Intrinsic1(Intrinsic),
}

/// Runs bounded equality saturation on `eg` under `mode`.
pub fn saturate(eg: &mut EGraph, mode: RewriteMode, limits: SaturateLimits) -> SaturationReport {
    saturate_until(eg, mode, limits, |_| false)
}

/// Runs bounded equality saturation on `eg` under `mode`, stopping early as
/// soon as `goal(eg)` holds.
pub fn saturate_until(
    eg: &mut EGraph,
    mode: RewriteMode,
    limits: SaturateLimits,
    goal: impl Fn(&EGraph) -> bool,
) -> SaturationReport {
    let mut iterations = 0usize;
    let mut saturated = false;

    for _ in 0..limits.max_iters {
        if goal(eg) {
            saturated = true;
            break;
        }
        if eg.enode_count() >= limits.max_nodes || eg.eclass_count() >= limits.max_eclasses {
            break;
        }
        iterations += 1;
        let before_rewrites = eg.rewrites_applied();
        let before_nodes = eg.enode_count();

        let actions = collect_actions(eg, mode);
        for action in actions {
            if eg.enode_count() >= limits.max_nodes || eg.eclass_count() >= limits.max_eclasses {
                break;
            }
            apply_action(eg, action);
        }
        eg.rebuild();

        if goal(eg)
            || (eg.rewrites_applied() == before_rewrites && eg.enode_count() == before_nodes)
        {
            saturated = true;
            break;
        }
    }

    SaturationReport {
        iterations,
        saturated,
        rewrites_applied: eg.rewrites_applied(),
        eclasses: eg.eclass_count(),
        enodes: eg.enode_count(),
        rules_fired: eg.rules_fired(),
    }
}

fn apply_action(eg: &mut EGraph, action: Action) {
    match action {
        Action::Union(a, b, rule) => {
            eg.union(a, b, rule);
        }
        Action::AddAndUnion(target, ty, node, rule) => {
            let added = eg.add(ty, node);
            eg.union(target, added, rule);
        }
        Action::Build2 {
            target,
            inner_ty,
            inner,
            outer_ty,
            outer_kind,
            rule,
        } => {
            let mid = eg.add(inner_ty, inner);
            let outer = match outer_kind {
                Outer2::BinaryLeft(op, rhs) => ENode::Binary(op, mid, rhs),
                Outer2::BinaryRight(op, lhs) => ENode::Binary(op, lhs, mid),
                Outer2::Unary(op) => ENode::Unary(op, mid),
                Outer2::Intrinsic1(intr) => ENode::Intrinsic(intr, vec![mid]),
            };
            let added = eg.add(outer_ty, outer);
            eg.union(target, added, rule);
        }
        Action::BuildPair {
            target,
            ty_a,
            node_a,
            ty_b,
            node_b,
            outer_ty,
            outer_op,
            rule,
        } => {
            let a = eg.add(ty_a, node_a);
            let b = eg.add(ty_b, node_b);
            let added = eg.add(outer_ty, ENode::Binary(outer_op, a, b));
            eg.union(target, added, rule);
        }
        Action::MixExpand {
            target,
            ty,
            a,
            b,
            t,
        } => {
            let diff = eg.add(ty, ENode::Binary(BinaryOp::Sub, b, a));
            let scaled = eg.add(ty, ENode::Binary(BinaryOp::Mul, diff, t));
            let sum = eg.add(ty, ENode::Binary(BinaryOp::Add, a, scaled));
            eg.union(target, sum, "mix_expand");
        }
    }
}

fn zero_of(ty: Type) -> Option<ConstVal> {
    match ty {
        Type::Float => Some(ConstVal::Float(0.0f32.to_bits())),
        Type::Double => Some(ConstVal::Double(0.0f64.to_bits())),
        Type::Int => Some(ConstVal::Int(0)),
        Type::Long => Some(ConstVal::Long(0)),
        _ => None,
    }
}

fn one_of(ty: Type) -> Option<ConstVal> {
    match ty {
        Type::Float => Some(ConstVal::Float(1.0f32.to_bits())),
        Type::Double => Some(ConstVal::Double(1.0f64.to_bits())),
        Type::Int => Some(ConstVal::Int(1)),
        Type::Long => Some(ConstVal::Long(1)),
        _ => None,
    }
}

fn is_int_like(ty: Type) -> bool {
    matches!(ty.scalar(), Some(Type::Int | Type::Long))
}

fn is_float_like(ty: Type) -> bool {
    matches!(ty.scalar(), Some(Type::Float | Type::Double))
}

fn collect_actions(eg: &EGraph, mode: RewriteMode) -> Vec<Action> {
    let mut out = Vec::new();
    let ids = eg.class_ids();

    for cid in ids {
        let class = eg.class(cid);
        let ty = class.ty;

        for node in &class.nodes {
            // ── Exact structural rules (all modes) ──────────────────────────
            match node {
                ENode::Extract(src, idx) => {
                    let src_class = eg.class(*src);
                    let idx_u = *idx as usize;
                    for sn in &src_class.nodes {
                        match sn {
                            // extract(construct(p0, ..., pk, ...), k) -> pk
                            ENode::Construct(parts) if idx_u < parts.len() => {
                                out.push(Action::Union(cid, parts[idx_u], "extract_construct"));
                            }
                            // Componentwise projection of vector arithmetic!
                            ENode::Binary(op, a, b)
                                if matches!(
                                    op,
                                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
                                ) && (mode == RewriteMode::Algebraic || is_int_like(ty)) =>
                            {
                                let ta = eg.class(*a).ty;
                                let tb = eg.class(*b).ty;
                                if ta == src_class.ty && tb == src_class.ty {
                                    out.push(Action::BuildPair {
                                        target: cid,
                                        ty_a: ty,
                                        node_a: ENode::Extract(*a, *idx),
                                        ty_b: ty,
                                        node_b: ENode::Extract(*b, *idx),
                                        outer_ty: ty,
                                        outer_op: *op,
                                        rule: "extract_vec_binop",
                                    });
                                } else if ta == src_class.ty && tb == ty {
                                    out.push(Action::Build2 {
                                        target: cid,
                                        inner_ty: ty,
                                        inner: ENode::Extract(*a, *idx),
                                        outer_ty: ty,
                                        outer_kind: Outer2::BinaryLeft(*op, *b),
                                        rule: "extract_vec_broadcast_rhs",
                                    });
                                } else if ta == ty && tb == src_class.ty {
                                    out.push(Action::Build2 {
                                        target: cid,
                                        inner_ty: ty,
                                        inner: ENode::Extract(*b, *idx),
                                        outer_ty: ty,
                                        outer_kind: Outer2::BinaryRight(*op, *a),
                                        rule: "extract_vec_broadcast_lhs",
                                    });
                                }
                            }
                            ENode::Unary(UnaryOp::Neg, a)
                                if eg.class(*a).ty == src_class.ty
                                    && (mode == RewriteMode::Algebraic || is_int_like(ty)) =>
                            {
                                out.push(Action::Build2 {
                                    target: cid,
                                    inner_ty: ty,
                                    inner: ENode::Extract(*a, *idx),
                                    outer_ty: ty,
                                    outer_kind: Outer2::Unary(UnaryOp::Neg),
                                    rule: "extract_vec_neg",
                                });
                            }
                            _ => {}
                        }
                    }
                }
                // construct(extract(v, 0), ..., extract(v, n-1)) -> v
                ENode::Construct(parts) if !parts.is_empty() => {
                    if let Some(first_src) = parts.first().and_then(|&p0| {
                        eg.class(p0).nodes.iter().find_map(|n| match n {
                            ENode::Extract(src, 0) if eg.class(*src).ty == ty => Some(*src),
                            _ => None,
                        })
                    }) {
                        let all_match = parts.iter().enumerate().all(|(k, &pk)| {
                            eg.class(pk)
                                .nodes
                                .iter()
                                .any(|n| matches!(n, ENode::Extract(s, idx) if eg.equiv(*s, first_src) && *idx as usize == k))
                        });
                        if all_match {
                            out.push(Action::Union(cid, first_src, "construct_extract"));
                        }
                    }
                }
                // Double negation & double logical not.
                ENode::Unary(UnaryOp::Neg, a) => {
                    for an in &eg.class(*a).nodes {
                        if let ENode::Unary(UnaryOp::Neg, x) = an {
                            out.push(Action::Union(cid, *x, "neg_neg"));
                        }
                        if mode == RewriteMode::Algebraic {
                            // -(x - y) -> y - x
                            if let ENode::Binary(BinaryOp::Sub, x, y) = an {
                                out.push(Action::AddAndUnion(
                                    cid,
                                    ty,
                                    ENode::Binary(BinaryOp::Sub, *y, *x),
                                    "neg_sub",
                                ));
                            }
                            // -(x + y) -> (-x) + (-y)
                            if let ENode::Binary(BinaryOp::Add, x, y) = an {
                                out.push(Action::BuildPair {
                                    target: cid,
                                    ty_a: eg.class(*x).ty,
                                    node_a: ENode::Unary(UnaryOp::Neg, *x),
                                    ty_b: eg.class(*y).ty,
                                    node_b: ENode::Unary(UnaryOp::Neg, *y),
                                    outer_ty: ty,
                                    outer_op: BinaryOp::Add,
                                    rule: "neg_add",
                                });
                            }
                        }
                    }
                }
                ENode::Unary(UnaryOp::Not, a) => {
                    for an in &eg.class(*a).nodes {
                        if let ENode::Unary(UnaryOp::Not, x) = an {
                            out.push(Action::Union(cid, *x, "not_not"));
                        }
                    }
                }
                // Bit-exact idempotent intrinsics.
                ENode::Intrinsic(intr, args) => {
                    collect_intrinsic_rules(eg, mode, cid, ty, *intr, args, &mut out);
                }
                // Binary operations (exact integer/bitwise/bool + algebraic float).
                ENode::Binary(op, a, b) => {
                    collect_binary_rules(eg, mode, cid, ty, *op, *a, *b, &mut out);
                }
                _ => {}
            }
        }
    }

    out
}

fn collect_intrinsic_rules(
    eg: &EGraph,
    mode: RewriteMode,
    cid: Id,
    ty: Type,
    intr: Intrinsic,
    args: &[Id],
    out: &mut Vec<Action>,
) {
    match (intr, args) {
        (
            Intrinsic::Abs
            | Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Round
            | Intrinsic::Trunc,
            [x],
        ) => {
            for xn in &eg.class(*x).nodes {
                if let ENode::Intrinsic(inner, iargs) = xn
                    && *inner == intr
                    && iargs.len() == 1
                {
                    out.push(Action::Union(cid, *x, "idempotent_intrinsic"));
                }
                if intr == Intrinsic::Abs
                    && let ENode::Unary(UnaryOp::Neg, inner) = xn
                {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Intrinsic(Intrinsic::Abs, vec![*inner]),
                        "abs_neg",
                    ));
                }
            }
        }
        (Intrinsic::Min | Intrinsic::Max, [a, b]) => {
            if eg.equiv(*a, *b) {
                out.push(Action::Union(cid, *a, "minmax_same"));
            }
            if (mode == RewriteMode::Algebraic || is_int_like(ty))
                && eg.class(*a).ty == eg.class(*b).ty
            {
                out.push(Action::AddAndUnion(
                    cid,
                    ty,
                    ENode::Intrinsic(intr, vec![*b, *a]),
                    "minmax_comm",
                ));
            }
        }
        (Intrinsic::Clamp, [x, lo, hi]) => {
            for xn in &eg.class(*x).nodes {
                if let ENode::Intrinsic(Intrinsic::Clamp, cargs) = xn
                    && cargs.len() == 3
                    && eg.equiv(cargs[1], *lo)
                    && eg.equiv(cargs[2], *hi)
                {
                    out.push(Action::Union(cid, *x, "clamp_idempotent"));
                }
            }
        }
        // Algebraic-mode FMA, mix, pow, log/exp, sqrt!
        (Intrinsic::Fma, [a, b, c]) if mode == RewriteMode::Algebraic => {
            // fma(a, b, c) -> (a * b) + c
            out.push(Action::Build2 {
                target: cid,
                inner_ty: ty,
                inner: ENode::Binary(BinaryOp::Mul, *a, *b),
                outer_ty: ty,
                outer_kind: Outer2::BinaryLeft(BinaryOp::Add, *c),
                rule: "fma_expand",
            });
        }
        (Intrinsic::Mix, [a, b, t]) if mode == RewriteMode::Algebraic => {
            if eg.equiv(*a, *b) {
                out.push(Action::Union(cid, *a, "mix_same"));
            }
            if let Some(tc) = eg.class(*t).constant {
                if tc.is_zero() {
                    out.push(Action::Union(cid, *a, "mix_zero"));
                } else if tc.is_one() {
                    out.push(Action::Union(cid, *b, "mix_one"));
                }
            }
            if eg.class(*a).ty == ty && eg.class(*b).ty == ty {
                out.push(Action::MixExpand {
                    target: cid,
                    ty,
                    a: *a,
                    b: *b,
                    t: *t,
                });
            }
        }
        (Intrinsic::Pow, [x, exp]) if mode == RewriteMode::Algebraic => {
            if let Some(ec) = eg.class(*exp).constant {
                if ec.is_zero()
                    && let Some(one) = one_of(ty)
                {
                    out.push(Action::AddAndUnion(cid, ty, ENode::Const(one), "pow_zero"));
                } else if ec.is_one() {
                    out.push(Action::Union(cid, *x, "pow_one"));
                } else if ec.as_finite_f32() == Some(2.0) || ec.as_finite_f64() == Some(2.0) {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Binary(BinaryOp::Mul, *x, *x),
                        "pow_two_sq",
                    ));
                }
            }
        }
        (Intrinsic::Log, [x]) if mode == RewriteMode::Algebraic => {
            for xn in &eg.class(*x).nodes {
                if let ENode::Intrinsic(Intrinsic::Exp, eargs) = xn
                    && eargs.len() == 1
                {
                    out.push(Action::Union(cid, eargs[0], "log_exp"));
                }
            }
        }
        (Intrinsic::Sqrt, [x]) if mode == RewriteMode::Algebraic => {
            for xn in &eg.class(*x).nodes {
                if let ENode::Binary(BinaryOp::Mul, a, b) = xn
                    && eg.equiv(*a, *b)
                {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Intrinsic(Intrinsic::Abs, vec![*a]),
                        "sqrt_sq_abs",
                    ));
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_binary_rules(
    eg: &EGraph,
    mode: RewriteMode,
    cid: Id,
    ty: Type,
    op: BinaryOp,
    a: Id,
    b: Id,
    out: &mut Vec<Action>,
) {
    let ta = eg.class(a).ty;
    let tb = eg.class(b).ty;
    let ca = eg.class(a).constant;
    let cb = eg.class(b).constant;
    let same_ty = ta == ty && tb == ty;
    let allow_ac = is_int_like(ty) || (mode == RewriteMode::Algebraic && is_float_like(ty));

    match op {
        BinaryOp::Add => {
            // Commutativity (for integer exact, or float algebraic).
            if allow_ac && same_ty {
                out.push(Action::AddAndUnion(
                    cid,
                    ty,
                    ENode::Binary(BinaryOp::Add, b, a),
                    "add_comm",
                ));
            }
            // Identity: a + 0 -> a, 0 + b -> b.
            if allow_ac {
                if cb.is_some_and(ConstVal::is_zero) && ta == ty {
                    out.push(Action::Union(cid, a, "add_zero"));
                }
                if ca.is_some_and(ConstVal::is_zero) && tb == ty {
                    out.push(Action::Union(cid, b, "zero_add"));
                }
            }
            // Associativity: (x + y) + b <-> x + (y + b)
            if allow_ac && same_ty {
                for an in &eg.class(a).nodes {
                    if let ENode::Binary(BinaryOp::Add, x, y) = an
                        && eg.class(*x).ty == ty
                        && eg.class(*y).ty == ty
                    {
                        out.push(Action::Build2 {
                            target: cid,
                            inner_ty: ty,
                            inner: ENode::Binary(BinaryOp::Add, *y, b),
                            outer_ty: ty,
                            outer_kind: Outer2::BinaryRight(BinaryOp::Add, *x),
                            rule: "add_assoc_r",
                        });
                    }
                    // Cancellation: (x - y) + y -> x
                    if let ENode::Binary(BinaryOp::Sub, x, y) = an {
                        if eg.equiv(*y, b) {
                            out.push(Action::Union(cid, *x, "sub_add_cancel"));
                        } else if eg.class(*x).ty == ty && eg.class(*y).ty == ty {
                            // (x - y) + b -> (x + b) - y  (fast linear conservation normalization!)
                            out.push(Action::Build2 {
                                target: cid,
                                inner_ty: ty,
                                inner: ENode::Binary(BinaryOp::Add, *x, b),
                                outer_ty: ty,
                                outer_kind: Outer2::BinaryLeft(BinaryOp::Sub, *y),
                                rule: "sub_add_reassoc",
                            });
                        }
                    }
                    // Cancellation: (-x) + x -> 0
                    if let ENode::Unary(UnaryOp::Neg, x) = an
                        && eg.equiv(*x, b)
                        && let Some(z) = zero_of(ty)
                    {
                        out.push(Action::AddAndUnion(
                            cid,
                            ty,
                            ENode::Const(z),
                            "neg_add_cancel",
                        ));
                    }
                    // Algebraic FMA synthesis: (x * y) + b -> fma(x, y, b)
                    if mode == RewriteMode::Algebraic
                        && is_float_like(ty)
                        && let ENode::Binary(BinaryOp::Mul, x, y) = an
                        && eg.class(*x).ty == ty
                        && eg.class(*y).ty == ty
                    {
                        out.push(Action::AddAndUnion(
                            cid,
                            ty,
                            ENode::Intrinsic(Intrinsic::Fma, vec![*x, *y, b]),
                            "add_mul_to_fma",
                        ));
                    }
                }
                for bn in &eg.class(b).nodes {
                    if let ENode::Binary(BinaryOp::Add, y, z) = bn
                        && eg.class(*y).ty == ty
                        && eg.class(*z).ty == ty
                    {
                        out.push(Action::Build2 {
                            target: cid,
                            inner_ty: ty,
                            inner: ENode::Binary(BinaryOp::Add, a, *y),
                            outer_ty: ty,
                            outer_kind: Outer2::BinaryLeft(BinaryOp::Add, *z),
                            rule: "add_assoc_l",
                        });
                    }
                    // x + (-x) -> 0
                    if let ENode::Unary(UnaryOp::Neg, x) = bn
                        && eg.equiv(*x, a)
                        && let Some(z) = zero_of(ty)
                    {
                        out.push(Action::AddAndUnion(
                            cid,
                            ty,
                            ENode::Const(z),
                            "add_neg_cancel",
                        ));
                    }
                    // x + (-y) -> x - y
                    if mode == RewriteMode::Algebraic
                        && let ENode::Unary(UnaryOp::Neg, y) = bn
                    {
                        out.push(Action::AddAndUnion(
                            cid,
                            ty,
                            ENode::Binary(BinaryOp::Sub, a, *y),
                            "add_neg_to_sub",
                        ));
                    }
                }
                // Factoring: (k * x) + (k * y) -> k * (x + y)
                for an in &eg.class(a).nodes {
                    if let ENode::Binary(BinaryOp::Mul, k1, x) = an {
                        for bn in &eg.class(b).nodes {
                            if let ENode::Binary(BinaryOp::Mul, k2, y) = bn
                                && eg.equiv(*k1, *k2)
                                && eg.class(*x).ty == eg.class(*y).ty
                            {
                                out.push(Action::Build2 {
                                    target: cid,
                                    inner_ty: eg.class(*x).ty,
                                    inner: ENode::Binary(BinaryOp::Add, *x, *y),
                                    outer_ty: ty,
                                    outer_kind: Outer2::BinaryRight(BinaryOp::Mul, *k1),
                                    rule: "factor_add",
                                });
                            }
                        }
                    }
                }
                // Pythagorean trigonometric identity: sin(t)^2 + cos(t)^2 -> 1.0!
                if mode == RewriteMode::Algebraic
                    && let Some(one) = one_of(ty)
                {
                    let sin_arg = |class_id: Id| -> Option<Id> {
                        eg.class(class_id).nodes.iter().find_map(|n| {
                            if let ENode::Binary(BinaryOp::Mul, p, q) = n
                                && eg.equiv(*p, *q)
                            {
                                eg.class(*p).nodes.iter().find_map(|sn| match sn {
                                    ENode::Intrinsic(Intrinsic::Sin, sargs) if sargs.len() == 1 => {
                                        Some(sargs[0])
                                    }
                                    _ => None,
                                })
                            } else {
                                None
                            }
                        })
                    };
                    let cos_arg = |class_id: Id| -> Option<Id> {
                        eg.class(class_id).nodes.iter().find_map(|n| {
                            if let ENode::Binary(BinaryOp::Mul, p, q) = n
                                && eg.equiv(*p, *q)
                            {
                                eg.class(*p).nodes.iter().find_map(|cn| match cn {
                                    ENode::Intrinsic(Intrinsic::Cos, cargs) if cargs.len() == 1 => {
                                        Some(cargs[0])
                                    }
                                    _ => None,
                                })
                            } else {
                                None
                            }
                        })
                    };
                    if let (Some(sa), Some(ca_arg)) = (sin_arg(a), cos_arg(b))
                        && eg.equiv(sa, ca_arg)
                    {
                        out.push(Action::AddAndUnion(
                            cid,
                            ty,
                            ENode::Const(one),
                            "pythagorean_trig",
                        ));
                    }
                }
            }
        }
        BinaryOp::Sub => {
            if allow_ac {
                if cb.is_some_and(ConstVal::is_zero) && ta == ty {
                    out.push(Action::Union(cid, a, "sub_zero"));
                }
                if ca.is_some_and(ConstVal::is_zero) && tb == ty {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Unary(UnaryOp::Neg, b),
                        "zero_sub",
                    ));
                }
                if eg.equiv(a, b)
                    && let Some(z) = zero_of(ty)
                {
                    out.push(Action::AddAndUnion(cid, ty, ENode::Const(z), "sub_self"));
                }
                // Direct cancellations: (x + b) - b -> x, (b + x) - b -> x
                if same_ty {
                    for an in &eg.class(a).nodes {
                        if let ENode::Binary(BinaryOp::Add, x, y) = an {
                            if eg.equiv(*y, b) {
                                out.push(Action::Union(cid, *x, "add_sub_cancel"));
                            } else if eg.equiv(*x, b) {
                                out.push(Action::Union(cid, *y, "add_sub_cancel_l"));
                            }
                        }
                    }
                }
                // a - b <-> a + (-b) so all AC cancellation laws apply uniformly!
                if same_ty {
                    out.push(Action::Build2 {
                        target: cid,
                        inner_ty: ty,
                        inner: ENode::Unary(UnaryOp::Neg, b),
                        outer_ty: ty,
                        outer_kind: Outer2::BinaryRight(BinaryOp::Add, a),
                        rule: "sub_to_add_neg",
                    });
                }
                // Factoring: (k * x) - (k * y) -> k * (x - y)
                if same_ty {
                    for an in &eg.class(a).nodes {
                        if let ENode::Binary(BinaryOp::Mul, k1, x) = an {
                            for bn in &eg.class(b).nodes {
                                if let ENode::Binary(BinaryOp::Mul, k2, y) = bn
                                    && eg.equiv(*k1, *k2)
                                    && eg.class(*x).ty == eg.class(*y).ty
                                {
                                    out.push(Action::Build2 {
                                        target: cid,
                                        inner_ty: eg.class(*x).ty,
                                        inner: ENode::Binary(BinaryOp::Sub, *x, *y),
                                        outer_ty: ty,
                                        outer_kind: Outer2::BinaryRight(BinaryOp::Mul, *k1),
                                        rule: "factor_sub",
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        BinaryOp::Mul => {
            if allow_ac {
                // Commutativity (including scalar * vec <-> vec * scalar).
                if same_ty
                    || (ta == ty && Some(tb) == ty.scalar())
                    || (tb == ty && Some(ta) == ty.scalar())
                {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Binary(BinaryOp::Mul, b, a),
                        "mul_comm",
                    ));
                }
                if cb.is_some_and(ConstVal::is_one) && ta == ty {
                    out.push(Action::Union(cid, a, "mul_one"));
                }
                if ca.is_some_and(ConstVal::is_one) && tb == ty {
                    out.push(Action::Union(cid, b, "one_mul"));
                }
                if (cb.is_some_and(ConstVal::is_zero) || ca.is_some_and(ConstVal::is_zero))
                    && let Some(z) = zero_of(ty)
                {
                    out.push(Action::AddAndUnion(cid, ty, ENode::Const(z), "mul_zero"));
                }
                if cb.is_some_and(ConstVal::is_neg_one) && ta == ty {
                    out.push(Action::AddAndUnion(
                        cid,
                        ty,
                        ENode::Unary(UnaryOp::Neg, a),
                        "mul_neg_one",
                    ));
                }
                // Associativity: (x * y) * b <-> x * (y * b)
                if same_ty {
                    for an in &eg.class(a).nodes {
                        if let ENode::Binary(BinaryOp::Mul, x, y) = an
                            && eg.class(*x).ty == ty
                            && eg.class(*y).ty == ty
                        {
                            out.push(Action::Build2 {
                                target: cid,
                                inner_ty: ty,
                                inner: ENode::Binary(BinaryOp::Mul, *y, b),
                                outer_ty: ty,
                                outer_kind: Outer2::BinaryRight(BinaryOp::Mul, *x),
                                rule: "mul_assoc_r",
                            });
                        }
                        // (-x) * b -> -(x * b)
                        if let ENode::Unary(UnaryOp::Neg, x) = an {
                            out.push(Action::Build2 {
                                target: cid,
                                inner_ty: ty,
                                inner: ENode::Binary(BinaryOp::Mul, *x, b),
                                outer_ty: ty,
                                outer_kind: Outer2::Unary(UnaryOp::Neg),
                                rule: "neg_mul",
                            });
                        }
                        // exp(u) * exp(v) -> exp(u + v)
                        if mode == RewriteMode::Algebraic
                            && let ENode::Intrinsic(Intrinsic::Exp, ea) = an
                            && ea.len() == 1
                        {
                            for bn in &eg.class(b).nodes {
                                if let ENode::Intrinsic(Intrinsic::Exp, eb) = bn
                                    && eb.len() == 1
                                {
                                    out.push(Action::Build2 {
                                        target: cid,
                                        inner_ty: ty,
                                        inner: ENode::Binary(BinaryOp::Add, ea[0], eb[0]),
                                        outer_ty: ty,
                                        outer_kind: Outer2::Intrinsic1(Intrinsic::Exp),
                                        rule: "exp_mul",
                                    });
                                }
                            }
                        }
                    }
                    // Distribution: a * (x + y) -> (a * x) + (a * y), a * (x - y) -> (a * x) - (a * y)
                    for bn in &eg.class(b).nodes {
                        if let ENode::Binary(BinaryOp::Mul, y, z) = bn
                            && eg.class(*y).ty == ty
                            && eg.class(*z).ty == ty
                        {
                            out.push(Action::Build2 {
                                target: cid,
                                inner_ty: ty,
                                inner: ENode::Binary(BinaryOp::Mul, a, *y),
                                outer_ty: ty,
                                outer_kind: Outer2::BinaryLeft(BinaryOp::Mul, *z),
                                rule: "mul_assoc_l",
                            });
                        }
                        if let ENode::Binary(inner_op @ (BinaryOp::Add | BinaryOp::Sub), x, y) = bn
                            && eg.class(*x).ty == ty
                            && eg.class(*y).ty == ty
                        {
                            out.push(Action::BuildPair {
                                target: cid,
                                ty_a: ty,
                                node_a: ENode::Binary(BinaryOp::Mul, a, *x),
                                ty_b: ty,
                                node_b: ENode::Binary(BinaryOp::Mul, a, *y),
                                outer_ty: ty,
                                outer_op: *inner_op,
                                rule: "mul_distrib",
                            });
                        }
                    }
                }
            }
        }
        BinaryOp::Div => {
            if allow_ac && cb.is_some_and(ConstVal::is_one) && ta == ty {
                out.push(Action::Union(cid, a, "div_one"));
            }
            if mode == RewriteMode::Algebraic
                && is_float_like(ty)
                && let Some(cb_val) = cb
                && cb_val.is_nonzero_finite()
            {
                // a / c -> a * (1 / c) for exact/finite non-zero float constants.
                if let Some(c_f32) = cb_val.as_finite_f32()
                    && (1.0f32 / c_f32).is_finite()
                    && ty.scalar() == Some(Type::Float)
                {
                    let inv = ConstVal::Float((1.0f32 / c_f32).to_bits());
                    out.push(Action::Build2 {
                        target: cid,
                        inner_ty: Type::Float,
                        inner: ENode::Const(inv),
                        outer_ty: ty,
                        outer_kind: Outer2::BinaryRight(BinaryOp::Mul, a),
                        rule: "div_const_to_mul_recip",
                    });
                }
            }
        }
        BinaryOp::BitAnd | BinaryOp::BitOr => {
            if eg.equiv(a, b) {
                out.push(Action::Union(cid, a, "bit_idempotent"));
            }
            if same_ty {
                out.push(Action::AddAndUnion(
                    cid,
                    ty,
                    ENode::Binary(op, b, a),
                    "bit_comm",
                ));
            }
        }
        BinaryOp::BitXor => {
            if eg.equiv(a, b)
                && let Some(z) = zero_of(ty)
            {
                out.push(Action::AddAndUnion(cid, ty, ENode::Const(z), "xor_self"));
            }
            if cb.is_some_and(ConstVal::is_zero) && ta == ty {
                out.push(Action::Union(cid, a, "xor_zero"));
            }
            if same_ty {
                out.push(Action::AddAndUnion(
                    cid,
                    ty,
                    ENode::Binary(BinaryOp::BitXor, b, a),
                    "xor_comm",
                ));
            }
        }
        BinaryOp::And | BinaryOp::Or => {
            if eg.equiv(a, b) {
                out.push(Action::Union(cid, a, "bool_idempotent"));
            }
            out.push(Action::AddAndUnion(
                cid,
                ty,
                ENode::Binary(op, b, a),
                "bool_comm",
            ));
        }
        BinaryOp::Equal | BinaryOp::NotEqual if ta == tb => {
            out.push(Action::AddAndUnion(
                cid,
                ty,
                ENode::Binary(op, b, a),
                "eq_comm",
            ));
        }
        _ => {}
    }
    let _ = Scalar::Float;
}
