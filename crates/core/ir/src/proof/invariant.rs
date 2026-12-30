//! Symbolic invariant parser and E-Graph conservation prover.

use crate::egraph::{
    ConstVal, EGraph, ENode, Id, ProofVerdict, RewriteMode, SaturateLimits, lift_function,
    probe_disagreement, saturate_until,
};
use crate::{BinaryOp, Intrinsic, Module, StructDef, Type, UnaryOp};

use super::ProofAssumptions;
use super::interp::IntervalInterp;
use super::interval::{AbsVal, Interval};

// ── Symbolic Invariant Parser & Conservation Prover ────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RelOp {
    Eq,
    Ne,
    Ge,
    Le,
    Gt,
    Lt,
}

#[derive(Clone, Debug)]
pub(super) enum InvExpr {
    Num(f64),
    Ref(Vec<String>),
    Neg(Box<InvExpr>),
    Bin(BinaryOp, Box<InvExpr>, Box<InvExpr>),
    Call(String, Vec<InvExpr>),
}

#[derive(Clone, Debug)]
pub(super) struct ParsedInvariant {
    pub(super) rel: RelOp,
    pub(super) lhs: InvExpr,
    pub(super) rhs: InvExpr,
}

pub(super) fn prove_invariant(
    module: &Module,
    output_abs: &[AbsVal],
    assumptions: &ProofAssumptions,
    text: &str,
    limits: SaturateLimits,
) -> ProofVerdict {
    let clauses = match parse_conjunction(text) {
        Ok(c) => c,
        Err(msg) => {
            return ProofVerdict::Unknown {
                reason: format!("invalid invariant syntax: {msg}"),
            };
        }
    };
    let mut all_rules = Vec::new();
    let mut total_iters = 0usize;
    let mut total_eclasses = 0usize;
    for parsed in &clauses {
        match prove_single_invariant(module, output_abs, assumptions, parsed, text, limits) {
            ProofVerdict::Proved {
                rules_used,
                iterations,
                eclasses,
            } => {
                for r in rules_used {
                    if !all_rules.contains(&r) {
                        all_rules.push(r);
                    }
                }
                total_iters += iterations;
                total_eclasses += eclasses;
            }
            other => return other,
        }
    }
    ProofVerdict::Proved {
        rules_used: all_rules,
        iterations: total_iters,
        eclasses: total_eclasses,
    }
}

fn prove_single_invariant(
    module: &Module,
    output_abs: &[AbsVal],
    assumptions: &ProofAssumptions,
    parsed: &ParsedInvariant,
    text: &str,
    limits: SaturateLimits,
) -> ProofVerdict {
    match parsed.rel {
        RelOp::Eq => {
            let mut eg = EGraph::new();
            let lifted = lift_function(
                &mut eg,
                &module.entry,
                &module.structs,
                &module.manifest.inputs,
                None,
                0,
            );
            let lhs = match lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.lhs) {
                Ok(id) => id,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let rhs = match lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.rhs) {
                Ok(id) => id,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
                g.equiv(lhs, rhs)
            });
            if eg.equiv(lhs, rhs) {
                ProofVerdict::Proved {
                    rules_used: rep.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
                    iterations: rep.iterations,
                    eclasses: rep.eclasses,
                }
            } else if let Some(reason) =
                probe_disagreement(&eg, &module.structs, &module.structs, lhs, rhs, &[])
            {
                ProofVerdict::Disproved { reason }
            } else {
                ProofVerdict::Unknown {
                    reason: format!(
                        "equality did not unify within {} iterations ({} e-classes)",
                        rep.iterations, rep.eclasses
                    ),
                }
            }
        }
        RelOp::Ne | RelOp::Ge | RelOp::Le | RelOp::Gt | RelOp::Lt => {
            // Evaluate interval bounds of both sides using our sound abstract outputs!
            let interp = IntervalInterp::new(module, assumptions);
            let li = match eval_inv_interval(&interp, module, output_abs, &parsed.lhs) {
                Ok(iv) => iv,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let ri = match eval_inv_interval(&interp, module, output_abs, &parsed.rhs) {
                Ok(iv) => iv,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let diff = li.sub(ri);
            if diff.is_finite() {
                let holds = match parsed.rel {
                    RelOp::Ne => diff.lo > 0.0 || diff.hi < 0.0,
                    RelOp::Ge => diff.lo >= 0.0,
                    RelOp::Gt => diff.lo > 0.0,
                    RelOp::Le => diff.hi <= 0.0,
                    RelOp::Lt => diff.hi < 0.0,
                    RelOp::Eq => unreachable!(),
                };
                if holds {
                    return ProofVerdict::Proved {
                        rules_used: vec!["interval_inequality_bound".to_owned()],
                        iterations: 1,
                        eclasses: 2,
                    };
                }
                let impossible = match parsed.rel {
                    RelOp::Ne => diff.lo == 0.0 && diff.hi == 0.0,
                    RelOp::Ge => diff.hi < 0.0,
                    RelOp::Gt => diff.hi <= 0.0,
                    RelOp::Le => diff.lo > 0.0,
                    RelOp::Lt => diff.lo >= 0.0,
                    RelOp::Eq => unreachable!(),
                };
                if impossible {
                    return ProofVerdict::Disproved {
                        reason: format!(
                            "proven difference interval [{}, {}] violates `{text}`",
                            diff.lo, diff.hi
                        ),
                    };
                }
            }
            // Fallback: try E-Graph symbolic simplification of `lhs - rhs`!
            // This catches exact identities like `sin(x)^2 + cos(x)^2 >= 1.0`
            // or `out.a + out.b >= in.a + in.b` where interval subtraction loses correlation.
            let mut eg = EGraph::new();
            let lifted = lift_function(
                &mut eg,
                &module.entry,
                &module.structs,
                &module.manifest.inputs,
                None,
                0,
            );
            if let (Ok(lhs), Ok(rhs)) = (
                lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.lhs),
                lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.rhs),
            ) {
                let ta = eg.class(lhs).ty;
                let tb = eg.class(rhs).ty;
                let (lhs, rhs) = coerce_inv_pair(&mut eg, lhs, ta, rhs, tb);
                if let Some(sub_ty) = BinaryOp::Sub.result_type(eg.class(lhs).ty, eg.class(rhs).ty)
                {
                    let sub_id = eg.add(sub_ty, ENode::Binary(BinaryOp::Sub, lhs, rhs));
                    let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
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
                        let holds = match parsed.rel {
                            RelOp::Ne => d != 0.0,
                            RelOp::Ge => d >= 0.0,
                            RelOp::Gt => d > 0.0,
                            RelOp::Le => d <= 0.0,
                            RelOp::Lt => d < 0.0,
                            RelOp::Eq => unreachable!(),
                        };
                        if holds {
                            let mut rules: Vec<String> =
                                rep.rules_fired.iter().map(|s| (*s).to_owned()).collect();
                            rules.push("egraph_symbolic_difference".to_owned());
                            return ProofVerdict::Proved {
                                rules_used: rules,
                                iterations: rep.iterations,
                                eclasses: rep.eclasses,
                            };
                        } else {
                            return ProofVerdict::Disproved {
                                reason: format!(
                                    "symbolic difference simplified identically to {d}, violating `{text}`"
                                ),
                            };
                        }
                    }
                }
            }
            ProofVerdict::Unknown {
                reason: format!(
                    "proven difference interval [{}, {}] does not strictly decide `{text}`",
                    diff.lo, diff.hi
                ),
            }
        }
    }
}

fn resolve_path_egraph(
    eg: &mut EGraph,
    module: &Module,
    results: &[Id],
    parts: &[String],
) -> Result<Id, String> {
    if parts.is_empty() {
        return Err("empty identifier in invariant".into());
    }
    let head = parts[0].as_str();
    let tail = &parts[1..];

    // 1. `out` / `out.<field>` or explicit output port name.
    if head == "out" && results.len() == 1 {
        let base_ty = module.manifest.outputs[0].ty.element;
        return project_egraph(eg, &module.structs, results[0], base_ty, tail);
    }
    if let Some((idx, port)) = module
        .manifest
        .outputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project_egraph(eg, &module.structs, results[idx], port.ty.element, tail);
    }
    // 2. `in` / `in.<field>` or explicit input port name.
    if head == "in" && module.manifest.inputs.len() == 1 {
        let base_ty = module.manifest.inputs[0].ty.element;
        let base = eg.add(base_ty, ENode::Sample(0));
        return project_egraph(eg, &module.structs, base, base_ty, tail);
    }
    if let Some((idx, port)) = module
        .manifest
        .inputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        let base = eg.add(port.ty.element, ENode::Sample(idx as u32));
        return project_egraph(eg, &module.structs, base, port.ty.element, tail);
    }
    // 3. `param.<name>` or direct param name.
    if head == "param"
        && !tail.is_empty()
        && let Some((idx, param)) = module
            .manifest
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == tail[0])
    {
        let base = eg.add(param.ty, ENode::Param(idx as u32));
        return project_egraph(eg, &module.structs, base, param.ty, &tail[1..]);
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

    Err(format!("unknown symbol `{}` in invariant", parts.join(".")))
}

pub(super) fn project_egraph(
    eg: &mut EGraph,
    structs: &[StructDef],
    mut cur: Id,
    mut ty: Type,
    tail: &[String],
) -> Result<Id, String> {
    for seg in tail {
        let (idx, next_ty) = field_index_and_type(structs, ty, seg)?;
        cur = eg.add(next_ty, ENode::Extract(cur, idx));
        ty = next_ty;
    }
    Ok(cur)
}

pub(super) fn field_index_and_type(
    structs: &[StructDef],
    ty: Type,
    seg: &str,
) -> Result<(u32, Type), String> {
    match ty {
        Type::Struct(sidx) => {
            let def = structs
                .get(sidx as usize)
                .ok_or_else(|| format!("undefined struct {sidx}"))?;
            if let Some((i, field)) = def.fields.iter().enumerate().find(|(_, f)| f.name == seg) {
                return Ok((i as u32, field.ty));
            }
            if let Ok(i) = seg.parse::<usize>()
                && let Some(field) = def.fields.get(i)
            {
                return Ok((i as u32, field.ty));
            }
            Err(format!("struct `{}` has no field `{seg}`", def.name))
        }
        Type::Vector(s, n) => {
            let idx = match seg {
                "x" | "r" | "0" => 0,
                "y" | "g" | "1" => 1,
                "z" | "b" | "2" => 2,
                "w" | "a" | "3" => 3,
                _ => return Err(format!("invalid vector component `{seg}`")),
            };
            if idx >= u32::from(n) {
                return Err(format!("component `{seg}` out of range for {ty}"));
            }
            Ok((idx, Type::Scalar(s)))
        }
        _ => Err(format!("cannot index scalar type {ty} with `.{seg}`")),
    }
}

fn lower_inv_to_egraph(
    eg: &mut EGraph,
    module: &Module,
    results: &[Id],
    expr: &InvExpr,
) -> Result<Id, String> {
    match expr {
        InvExpr::Num(v) => Ok(eg.add(
            Type::Float,
            ENode::Const(ConstVal::Float((*v as f32).to_bits())),
        )),
        InvExpr::Ref(parts) => resolve_path_egraph(eg, module, results, parts),
        InvExpr::Neg(inner) => {
            let id = lower_inv_to_egraph(eg, module, results, inner)?;
            let ty = eg.class(id).ty;
            Ok(eg.add(ty, ENode::Unary(UnaryOp::Neg, id)))
        }
        InvExpr::Bin(op, a, b) => {
            let ea = lower_inv_to_egraph(eg, module, results, a)?;
            let eb = lower_inv_to_egraph(eg, module, results, b)?;
            let ta = eg.class(ea).ty;
            let tb = eg.class(eb).ty;
            // Coerce scalar float literal to match Int/Double sibling when needed!
            let (ea, eb) = coerce_inv_pair(eg, ea, ta, eb, tb);
            let res_ty = op
                .result_type(eg.class(ea).ty, eg.class(eb).ty)
                .ok_or_else(|| {
                    format!(
                        "type mismatch in invariant `{}` between {} and {}",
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
                eargs.push(lower_inv_to_egraph(eg, module, results, a)?);
            }
            let intr = Intrinsic::from_name(name)
                .ok_or_else(|| format!("unknown function `{name}` in invariant"))?;
            let arg_tys: Vec<Type> = eargs.iter().map(|&id| eg.class(id).ty).collect();
            let res_ty = intr
                .result_type(&arg_tys)
                .ok_or_else(|| format!("bad arguments to `{name}` in invariant"))?;
            Ok(eg.add(res_ty, ENode::Intrinsic(intr, eargs)))
        }
    }
}

pub(super) fn coerce_inv_pair(eg: &mut EGraph, ea: Id, ta: Type, eb: Id, tb: Type) -> (Id, Id) {
    if ta == tb {
        return (ea, eb);
    }
    if let Some(ConstVal::Float(bits)) = eg.class(ea).constant {
        let v = f32::from_bits(bits);
        if tb == Type::Int && v.fract() == 0.0 {
            return (eg.add(Type::Int, ENode::Const(ConstVal::Int(v as i32))), eb);
        }
        if tb == Type::Double {
            return (
                eg.add(
                    Type::Double,
                    ENode::Const(ConstVal::Double(f64::from(v).to_bits())),
                ),
                eb,
            );
        }
    }
    if let Some(ConstVal::Float(bits)) = eg.class(eb).constant {
        let v = f32::from_bits(bits);
        if ta == Type::Int && v.fract() == 0.0 {
            return (ea, eg.add(Type::Int, ENode::Const(ConstVal::Int(v as i32))));
        }
        if ta == Type::Double {
            return (
                ea,
                eg.add(
                    Type::Double,
                    ENode::Const(ConstVal::Double(f64::from(v).to_bits())),
                ),
            );
        }
    }
    (ea, eb)
}

fn eval_inv_interval(
    interp: &IntervalInterp<'_>,
    module: &Module,
    output_abs: &[AbsVal],
    expr: &InvExpr,
) -> Result<Interval, String> {
    match expr {
        InvExpr::Num(v) => Ok(Interval::point(*v)),
        InvExpr::Ref(parts) => resolve_path_interval(interp, module, output_abs, parts),
        InvExpr::Neg(a) => Ok(eval_inv_interval(interp, module, output_abs, a)?.neg()),
        InvExpr::Bin(op, a, b) => {
            let ia = eval_inv_interval(interp, module, output_abs, a)?;
            let ib = eval_inv_interval(interp, module, output_abs, b)?;
            Ok(match op {
                BinaryOp::Add => ia.add(ib),
                BinaryOp::Sub => ia.sub(ib),
                BinaryOp::Mul => ia.mul(ib),
                BinaryOp::Div => ia.div(ib).0,
                _ => Interval::top(),
            })
        }
        InvExpr::Call(name, args) => {
            let mut ivs = Vec::with_capacity(args.len());
            for a in args {
                ivs.push(eval_inv_interval(interp, module, output_abs, a)?);
            }
            Ok(match (name.as_str(), ivs.as_slice()) {
                ("abs", [x]) => x.abs(),
                ("min", [a, b]) => a.min(*b),
                ("max", [a, b]) => a.max(*b),
                ("sin" | "cos", [x]) if x.is_finite() => Interval::range(-1.0, 1.0),
                ("sqrt", [x]) if x.is_finite() && x.lo >= 0.0 => {
                    Interval::range(x.lo.sqrt(), x.hi.sqrt())
                }
                _ => Interval::top(),
            })
        }
    }
}

fn resolve_path_interval(
    interp: &IntervalInterp<'_>,
    module: &Module,
    output_abs: &[AbsVal],
    parts: &[String],
) -> Result<Interval, String> {
    if parts.is_empty() {
        return Err("empty identifier in invariant".into());
    }
    let head = parts[0].as_str();
    let tail = &parts[1..];
    let project = |mut cur: AbsVal, mut ty: Type| -> Result<Interval, String> {
        for seg in tail {
            let (idx, next_ty) = field_index_and_type(&module.structs, ty, seg)?;
            cur = cur.extract(idx as usize);
            ty = next_ty;
        }
        Ok(cur.as_interval())
    };
    if head == "out" && output_abs.len() == 1 {
        return project(output_abs[0].clone(), module.manifest.outputs[0].ty.element);
    }
    if let Some((idx, port)) = module
        .manifest
        .outputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(output_abs[idx].clone(), port.ty.element);
    }
    if head == "in" && module.manifest.inputs.len() == 1 {
        return project(interp.input_abs(0), module.manifest.inputs[0].ty.element);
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
    if head == "param"
        && !tail.is_empty()
        && let Some((idx, param)) = module
            .manifest
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == tail[0])
    {
        let mut cur = interp.param_abs(idx as u32);
        let mut ty = param.ty;
        for seg in &tail[1..] {
            let (i, nty) = field_index_and_type(&module.structs, ty, seg)?;
            cur = cur.extract(i as usize);
            ty = nty;
        }
        return Ok(cur.as_interval());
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
    Err(format!("unknown symbol `{}` in invariant", parts.join(".")))
}

// ── Minimal Recursive-Descent Invariant Parser ─────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Dot,
    Comma,
    LParen,
    RParen,
    EqEq,
    BangEq,
    Ge,
    Le,
    Gt,
    Lt,
    AmpAmp,
}

fn tokenize_inv(s: &str) -> Result<Vec<Tok>, String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::EqEq);
                i += 2;
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::BangEq);
                i += 2;
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                out.push(Tok::AmpAmp);
                i += 2;
            }
            b'>' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Ge);
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Le);
                i += 2;
            }
            b'>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            b'<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    // Stop before `.field` if previous token was `.`!
                    if bytes[i] == b'.' && out.last() == Some(&Tok::Dot) {
                        break;
                    }
                    i += 1;
                }
                let text = &s[start..i];
                let val = text
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number `{text}`"))?;
                out.push(Tok::Num(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(s[start..i].to_owned()));
            }
            other => return Err(format!("unexpected character `{}`", other as char)),
        }
    }
    Ok(out)
}

struct InvParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl InvParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Result<InvExpr, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Plus => BinaryOp::Add,
                Tok::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_term()?;
            lhs = InvExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<InvExpr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Star => BinaryOp::Mul,
                Tok::Slash => BinaryOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = InvExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<InvExpr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(InvExpr::Neg(Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<InvExpr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(InvExpr::Num(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if self.next() != Some(Tok::RParen) {
                    return Err("expected `)`".into());
                }
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if self.next() != Some(Tok::RParen) {
                        return Err(format!("expected `)` after call `{name}(...)`"));
                    }
                    return Ok(InvExpr::Call(name, args));
                }
                let mut parts = vec![name];
                while self.peek() == Some(&Tok::Dot) {
                    self.next();
                    match self.next() {
                        Some(Tok::Ident(seg)) => parts.push(seg),
                        Some(Tok::Num(v)) if v >= 0.0 && v.fract() == 0.0 => {
                            parts.push((v as u32).to_string());
                        }
                        other => {
                            return Err(format!("expected field name after `.`, got {other:?}"));
                        }
                    }
                }
                Ok(InvExpr::Ref(parts))
            }
            other => Err(format!("expected expression, got {other:?}")),
        }
    }

    fn parse_relation(&mut self) -> Result<ParsedInvariant, String> {
        let lhs = self.parse_expr()?;
        let rel = match self.next() {
            Some(Tok::EqEq) => RelOp::Eq,
            Some(Tok::BangEq) => RelOp::Ne,
            Some(Tok::Ge) => RelOp::Ge,
            Some(Tok::Le) => RelOp::Le,
            Some(Tok::Gt) => RelOp::Gt,
            Some(Tok::Lt) => RelOp::Lt,
            other => {
                return Err(format!(
                    "expected `==`, `!=`, `>=`, `<=`, `>`, or `<`, got {other:?}"
                ));
            }
        };
        let rhs = self.parse_expr()?;
        Ok(ParsedInvariant { rel, lhs, rhs })
    }
}

pub(super) fn parse_conjunction(s: &str) -> Result<Vec<ParsedInvariant>, String> {
    let toks = tokenize_inv(s)?;
    let mut p = InvParser { toks, pos: 0 };
    let mut clauses = vec![p.parse_relation()?];
    while p.peek() == Some(&Tok::AmpAmp) {
        p.next();
        clauses.push(p.parse_relation()?);
    }
    if p.peek().is_some() {
        return Err("unexpected trailing tokens in invariant".into());
    }
    Ok(clauses)
}
