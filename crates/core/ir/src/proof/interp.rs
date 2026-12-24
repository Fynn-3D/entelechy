//! Path-sensitive interval abstract interpreter over Entelechy IR.

use std::collections::HashMap;

use crate::{
    BinaryOp, Block, Encoding, Function, Instruction, Intrinsic, Module, Op, StructDef, Type,
    UnaryOp, Value, ValueId,
};

use super::ProofAssumptions;
use super::additive::{apply_additive_bounds, extract_additive_loop_bounds, intervals_equal};
use super::interval::{AbsBool, AbsScalar, AbsVal, Interval};

pub(super) struct IntervalInterp<'a> {
    pub(super) module: &'a Module,
    pub(super) assumptions: &'a ProofAssumptions,
    pub(super) div_sites_checked: usize,
    pub(super) div_zero_risks: Vec<String>,
    pub(super) domain_faults: Vec<String>,
    unroll_budget: usize,
}

impl<'a> IntervalInterp<'a> {
    pub(super) fn new(module: &'a Module, assumptions: &'a ProofAssumptions) -> Self {
        Self {
            module,
            assumptions,
            div_sites_checked: 0,
            div_zero_risks: Vec::new(),
            domain_faults: Vec::new(),
            unroll_budget: 2048,
        }
    }

    pub(super) fn abstract_of_type(&self, ty: Type, base_interval: Interval) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Int => AbsVal::scalar(base_interval.clamp_i32()),
            Type::Long => AbsVal::scalar(base_interval.clamp_i64()),
            Type::Float | Type::Double => AbsVal::scalar(base_interval),
            Type::Vector(s, n) => {
                let elem = self.abstract_of_type(Type::Scalar(s), base_interval);
                AbsVal::Aggregate(vec![elem; usize::from(n)])
            }
            Type::Matrix(s, n) => {
                let col = self.abstract_of_type(Type::Vector(s, n), base_interval);
                AbsVal::Aggregate(vec![col; usize::from(n)])
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    AbsVal::Aggregate(
                        def.fields
                            .iter()
                            .map(|f| self.abstract_of_type(f.ty, base_interval))
                            .collect(),
                    )
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    fn encoding_interval(enc: Encoding, ty: Type) -> Interval {
        match enc {
            Encoding::Unorm8 | Encoding::Unorm16 => Interval::range(0.0, 1.0),
            Encoding::Snorm8 => Interval::range(-1.0, 1.0),
            Encoding::U8 => Interval::range(0.0, 255.0),
            Encoding::I8 => Interval::range(-128.0, 127.0),
            Encoding::U16 => Interval::range(0.0, 65535.0),
            Encoding::I16 => Interval::range(-32768.0, 32767.0),
            Encoding::F16 => Interval::range(-65504.0, 65504.0),
            Encoding::Word if ty == Type::Int => Interval::i32_range(),
            Encoding::Word => Interval::any_finite(),
        }
    }

    pub(super) fn input_abs(&self, input_idx: u32) -> AbsVal {
        let Some(port) = self.module.manifest.inputs.get(input_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        let encodings = port.ty.schema.encodings();
        let mut cursor = 0usize;
        self.build_named_abs(port.ty.element, &port.name, &mut |full_name, leaf_ty| {
            let enc = encodings.get(cursor).copied().unwrap_or(Encoding::Word);
            cursor += 1;
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&port.name))
            {
                Interval::range(lo, hi)
            } else {
                Self::encoding_interval(enc, leaf_ty)
            }
        })
    }

    pub(super) fn param_abs(&self, param_idx: u32) -> AbsVal {
        let Some(param) = self.module.manifest.params.get(param_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        self.build_named_abs(param.ty, &param.name, &mut |full_name, leaf_ty| {
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&param.name))
            {
                Interval::range(lo, hi)
            } else if leaf_ty == Type::Int {
                Interval::i32_range()
            } else {
                Interval::any_finite()
            }
        })
    }

    fn build_named_abs(
        &self,
        ty: Type,
        prefix: &str,
        leaf: &mut impl FnMut(&str, Type) -> Interval,
    ) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Float | Type::Double | Type::Int | Type::Long => AbsVal::scalar(leaf(prefix, ty)),
            Type::Vector(s, n) => {
                let lanes = ["x", "y", "z", "w"];
                let mut parts = Vec::with_capacity(usize::from(n));
                for &lane in lanes.iter().take(usize::from(n)) {
                    let sub = format!("{prefix}.{lane}");
                    parts.push(self.build_named_abs(Type::Scalar(s), &sub, leaf));
                }
                AbsVal::Aggregate(parts)
            }
            Type::Matrix(s, n) => {
                let mut cols = Vec::with_capacity(usize::from(n));
                for c in 0..usize::from(n) {
                    let sub = format!("{prefix}.{c}");
                    cols.push(self.build_named_abs(Type::Vector(s, n), &sub, leaf));
                }
                AbsVal::Aggregate(cols)
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    let mut parts = Vec::with_capacity(def.fields.len());
                    for field in &def.fields {
                        let sub = format!("{prefix}.{}", field.name);
                        parts.push(self.build_named_abs(field.ty, &sub, leaf));
                    }
                    AbsVal::Aggregate(parts)
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    pub(super) fn abs_const(val: &Value) -> AbsVal {
        match val {
            Value::Float(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Double(v) => AbsVal::scalar(Interval::point(*v)),
            Value::Int(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Long(v) => AbsVal::scalar(Interval::point(*v as f64)),
            Value::Bool(b) => AbsVal::Bool(if *b {
                AbsBool::AlwaysTrue
            } else {
                AbsBool::AlwaysFalse
            }),
            Value::Vec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Record(fields) => {
                AbsVal::Aggregate(fields.iter().map(Self::abs_const).collect())
            }
            _ => AbsVal::scalar(Interval::any_finite()),
        }
    }

    pub(super) fn eval_function(&mut self, func: &Function, args: &[AbsVal]) -> Vec<AbsVal> {
        let mut env: HashMap<ValueId, AbsVal> = HashMap::new();
        let mut ops: HashMap<ValueId, Op> = HashMap::new();
        let mut types: HashMap<ValueId, Type> = HashMap::new();
        self.eval_slice(&func.body, args, None, None, &mut env, &mut ops, &mut types);
        func.results
            .iter()
            .map(|r| {
                env.get(r)
                    .cloned()
                    .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_block(
        &mut self,
        block: &Block,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) -> AbsVal {
        self.eval_slice(&block.body, args, carried, index, env, ops, types);
        env.get(&block.result)
            .cloned()
            .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_slice(
        &mut self,
        instructions: &[Instruction],
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) {
        for inst in instructions {
            ops.insert(inst.id, inst.op.clone());
            types.insert(inst.id, inst.ty);
            let val = self.eval_inst(inst, args, carried, index, env, ops, types);
            env.insert(inst.id, val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_inst(
        &mut self,
        inst: &Instruction,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) -> AbsVal {
        let get = |env: &HashMap<ValueId, AbsVal>, id: ValueId| -> AbsVal {
            env.get(&id)
                .cloned()
                .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
        };
        match &inst.op {
            Op::Const(v) => Self::abs_const(v),
            Op::Param(i) => self.param_abs(*i),
            Op::Arg(i) => args
                .get(*i as usize)
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite())),
            Op::Sample(i) | Op::At(i, _) | Op::AtLinear(i, _) | Op::AtFiltered { input: i, .. } => {
                self.input_abs(*i)
            }
            Op::Part { input, path, .. } => {
                let mut cur = self.input_abs(*input);
                for step in path {
                    match step {
                        crate::Step::Field(k) => cur = cur.extract(*k as usize),
                        crate::Step::Index(_) => {
                            cur = self.abstract_of_type(inst.ty, Interval::any_finite());
                            break;
                        }
                    }
                }
                cur
            }
            Op::Domain => self.abstract_of_type(inst.ty, Interval::positive_extent()),
            Op::Coord
            | Op::Element
            | Op::Count(_)
            | Op::Size(_)
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Scale
            | Op::Window
            | Op::Pads
            | Op::Lane => self.abstract_of_type(inst.ty, Interval::non_negative()),
            Op::Pointer | Op::Wheel | Op::Stick(_) => {
                self.abstract_of_type(inst.ty, Interval::any_finite())
            }
            Op::PointerDown | Op::Button(_) | Op::Key(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Typed(_) => AbsVal::scalar(Interval::range(0.0, 1_114_111.0)),
            Op::Carried => carried
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite())),
            Op::Index => AbsVal::scalar(index.unwrap_or_else(Interval::non_negative)),
            Op::Unary(UnaryOp::Neg, a) => get(env, *a).map_abs(&mut |s| s.neg()),
            Op::Unary(UnaryOp::Not, a) => AbsVal::Bool(get(env, *a).as_bool().not()),
            Op::Binary(op, a, b) => {
                let va = get(env, *a);
                let vb = get(env, *b);
                if a == b {
                    match op {
                        BinaryOp::Mul => return va.map_abs(&mut |x| x.square()),
                        BinaryOp::Sub => {
                            return va.map_scalars(&mut |x| {
                                if x.is_finite() {
                                    Interval::point(0.0)
                                } else {
                                    Interval::top()
                                }
                            });
                        }
                        _ => {}
                    }
                }
                if *op == BinaryOp::Mul {
                    if matches!(ops.get(a), Some(Op::Unary(UnaryOp::Neg, x)) if x == b) {
                        return vb.map_abs(&mut |x| x.square().neg());
                    }
                    if matches!(ops.get(b), Some(Op::Unary(UnaryOp::Neg, x)) if x == a) {
                        return va.map_abs(&mut |x| x.square().neg());
                    }
                }
                self.eval_binary(inst.id, inst.ty, *op, &va, &vb)
            }
            Op::Construct(parts) => AbsVal::Aggregate(parts.iter().map(|&p| get(env, p)).collect()),
            Op::Extract(src, idx) => get(env, *src).extract(*idx as usize),
            Op::Subscript(_, _) => self.abstract_of_type(inst.ty, Interval::any_finite()),
            Op::Call(callee, cargs) => {
                let cv: Vec<AbsVal> = cargs.iter().map(|&a| get(env, a)).collect();
                if let Some(func) = self.module.functions.get(*callee as usize) {
                    let res = self.eval_function(func, &cv);
                    res.into_iter()
                        .next()
                        .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
                } else {
                    self.abstract_of_type(inst.ty, Interval::top())
                }
            }
            Op::Intrinsic(intr, iargs) => {
                let ivs: Vec<AbsVal> = iargs.iter().map(|&a| get(env, a)).collect();
                self.eval_intrinsic(inst.id, inst.ty, *intr, &ivs)
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let cval = get(env, *condition).as_bool();
                match cval {
                    AbsBool::AlwaysTrue => {
                        let mut then_env = env.clone();
                        refine_for_condition(*condition, true, ops, types, &mut then_env);
                        self.eval_block(then, args, carried, index, &mut then_env, ops, types)
                    }
                    AbsBool::AlwaysFalse => {
                        let mut else_env = env.clone();
                        refine_for_condition(*condition, false, ops, types, &mut else_env);
                        self.eval_block(otherwise, args, carried, index, &mut else_env, ops, types)
                    }
                    AbsBool::Unknown => {
                        let mut then_env = env.clone();
                        refine_for_condition(*condition, true, ops, types, &mut then_env);
                        let t_res =
                            self.eval_block(then, args, carried, index, &mut then_env, ops, types);

                        let mut else_env = env.clone();
                        refine_for_condition(*condition, false, ops, types, &mut else_env);
                        let e_res = self.eval_block(
                            otherwise,
                            args,
                            carried,
                            index,
                            &mut else_env,
                            ops,
                            types,
                        );
                        t_res.join(&e_res)
                    }
                }
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let mut acc = {
                    let mut e = env.clone();
                    self.eval_block(otherwise, args, carried, index, &mut e, ops, types)
                };
                for (vals, block) in arms {
                    let mut e = env.clone();
                    if let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max())
                        && let Some(prev) = e.get(scrutinee).cloned()
                    {
                        let refined = prev
                            .as_interval()
                            .intersect(Interval::range(f64::from(lo), f64::from(hi)));
                        e.insert(*scrutinee, AbsVal::scalar(refined));
                    }
                    let arm_val = self.eval_block(block, args, carried, index, &mut e, ops, types);
                    acc = acc.join(&arm_val);
                }
                acc
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                let mut state = get(env, *init);
                let eff_count = match bound {
                    Some(b_id) => {
                        let biv = get(env, *b_id).as_interval();
                        if biv.is_finite() {
                            let b_hi = biv.hi.max(0.0).floor();
                            if b_hi < f64::from(*count) {
                                b_hi as u32
                            } else {
                                *count
                            }
                        } else {
                            *count
                        }
                    }
                    None => *count,
                };
                let count_usize = eff_count as usize;
                if count_usize <= 256 && count_usize <= self.unroll_budget {
                    self.unroll_budget -= count_usize;
                    let mut exited: Option<AbsVal> = if bound.is_some() {
                        Some(state.clone())
                    } else {
                        None
                    };
                    let mut reachable = true;
                    for iter in 0..eff_count {
                        let idx = Interval::point(f64::from(iter));
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let uval = self.eval_block(
                                until_block,
                                args,
                                Some(&state),
                                Some(idx),
                                &mut ue,
                                ops,
                                types,
                            );
                            match uval.as_bool() {
                                AbsBool::AlwaysTrue => {
                                    exited = Some(match exited {
                                        Some(prev) => prev.join(&state),
                                        None => state.clone(),
                                    });
                                    reachable = false;
                                    break;
                                }
                                AbsBool::AlwaysFalse => {}
                                AbsBool::Unknown => {
                                    exited = Some(match exited {
                                        Some(prev) => prev.join(&state),
                                        None => state.clone(),
                                    });
                                }
                            }
                        }
                        let mut e = env.clone();
                        state = self.eval_block(
                            body,
                            args,
                            Some(&state),
                            Some(idx),
                            &mut e,
                            ops,
                            types,
                        );
                        if bound.is_some() {
                            exited = Some(match exited {
                                Some(prev) => prev.join(&state),
                                None => state.clone(),
                            });
                        }
                    }
                    match (exited, reachable) {
                        (Some(ex), true) => ex.join(&state),
                        (Some(ex), false) => ex,
                        (None, _) => state,
                    }
                } else {
                    let max_idx = Interval::range(0.0, f64::from(eff_count.saturating_sub(1)));
                    let mut widened = state.clone();
                    let mut converged = false;
                    let mut additive_bounds: Option<AbsVal> = None;
                    for step in 0..10 {
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let _ = self.eval_block(
                                until_block,
                                args,
                                Some(&widened),
                                Some(max_idx),
                                &mut ue,
                                ops,
                                types,
                            );
                        }
                        let mut e = env.clone();
                        let next = self.eval_block(
                            body,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut e,
                            ops,
                            types,
                        );
                        if step == 0 {
                            additive_bounds = extract_additive_loop_bounds(
                                body,
                                inst.ty,
                                eff_count,
                                &state,
                                &e,
                                &self.module.structs,
                            );
                        }
                        let mut joined = widened.join(&next);
                        if let Some(add_b) = &additive_bounds {
                            joined = apply_additive_bounds(&joined, add_b);
                        }
                        if intervals_equal(&widened, &joined) {
                            widened = joined;
                            converged = true;
                            break;
                        }
                        widened = if step < 3 {
                            joined
                        } else {
                            let w =
                                widen_for_type(inst.ty, &widened, &joined, &self.module.structs);
                            if let Some(add_b) = &additive_bounds {
                                apply_additive_bounds(&w, add_b)
                            } else {
                                w
                            }
                        };
                    }
                    if !converged {
                        widened = fallback_top_for_type(inst.ty, &self.module.structs);
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let _ = self.eval_block(
                                until_block,
                                args,
                                Some(&widened),
                                Some(max_idx),
                                &mut ue,
                                ops,
                                types,
                            );
                        }
                        let mut e = env.clone();
                        let _ = self.eval_block(
                            body,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut e,
                            ops,
                            types,
                        );
                    }
                    widened
                }
            }
            Op::Each { count, body } => {
                let idx_iv = Interval::range(0.0, f64::from((*count).saturating_sub(1)));
                let mut e = env.clone();
                let elem = self.eval_block(body, args, carried, Some(idx_iv), &mut e, ops, types);
                AbsVal::Aggregate(vec![elem; *count as usize])
            }
            Op::Put(_, _, v) | Op::Emit(v) | Op::Exchange(v, _) => get(env, *v),
            Op::Spend(_) => AbsVal::scalar(Interval::non_negative()),
            Op::Look | Op::Meet(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Lanes { body } => {
                let mut e = env.clone();
                self.eval_block(body, args, carried, index, &mut e, ops, types)
            }
        }
    }

    fn eval_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a: &AbsVal,
        b: &AbsVal,
    ) -> AbsVal {
        let clamp_int = |iv: Interval| -> Interval {
            match ty.scalar() {
                Some(Type::Int) => iv.clamp_i32(),
                Some(Type::Long) => iv.clamp_i64(),
                _ => iv,
            }
        };
        match op {
            BinaryOp::Add => a.zip_scalars(b, &mut |x, y| clamp_int(x.add(y))),
            BinaryOp::Sub => a.zip_scalars(b, &mut |x, y| clamp_int(x.sub(y))),
            BinaryOp::Mul => a.zip_abs(b, &mut |x, y| {
                let mut m = x.mul(y);
                m.iv = clamp_int(m.iv);
                if m.iv.contains_zero() && !m.nonzero {
                    m.min_abs = 0.0;
                }
                m
            }),
            BinaryOp::Div | BinaryOp::Rem => {
                self.div_sites_checked += 1;
                let mut any_zero = false;
                let res = a.zip_abs(b, &mut |x, y| {
                    let (q, safe) = x.div(y);
                    if !safe {
                        any_zero = true;
                    }
                    if op == BinaryOp::Rem && safe && y.iv.is_finite() {
                        let bound = y.iv.abs().hi;
                        AbsScalar::from_interval(Interval::range(-bound, bound))
                    } else {
                        q
                    }
                });
                if any_zero {
                    let bi = b.as_interval();
                    self.record_div_zero_risk(format!(
                        "{id}: divisor interval [{}, {}] contains 0",
                        bi.lo, bi.hi
                    ));
                }
                res
            }
            BinaryOp::BitAnd => a.zip_scalars(b, &mut |x, y| {
                let x_nn = x.is_finite() && x.lo >= 0.0;
                let y_nn = y.is_finite() && y.lo >= 0.0;
                match (x_nn, y_nn) {
                    (true, true) => Interval::range(0.0, x.hi.min(y.hi)),
                    (true, false) => Interval::range(0.0, x.hi),
                    (false, true) => Interval::range(0.0, y.hi),
                    (false, false) => Interval::any_finite(),
                }
            }),
            BinaryOp::Shl => a.zip_scalars(b, &mut |x, y| {
                if x.is_finite() && y.is_finite() && x.lo >= 0.0 && y.lo >= 0.0 && y.hi <= 30.0 {
                    let lo = x.lo.trunc() * (1u64 << (y.lo.trunc() as u32)) as f64;
                    let hi = x.hi.trunc() * (1u64 << (y.hi.trunc() as u32)) as f64;
                    if hi <= i32::MAX as f64 {
                        return Interval::range(lo, hi);
                    }
                }
                Interval::any_finite()
            }),
            BinaryOp::Shr => a.zip_scalars(b, &mut |x, y| {
                if x.is_finite()
                    && y.is_finite()
                    && x.lo >= 0.0
                    && x.hi <= i32::MAX as f64
                    && y.lo >= 0.0
                    && y.hi <= 31.0
                {
                    let lo = ((x.lo.trunc() as i64) >> (y.hi.trunc() as u32)) as f64;
                    let hi = ((x.hi.trunc() as i64) >> (y.lo.trunc() as u32)) as f64;
                    return Interval::range(lo, hi);
                }
                Interval::any_finite()
            }),
            BinaryOp::Ushr => a.zip_scalars(b, &mut |_, y| {
                if y.is_finite() && y.lo >= 1.0 && y.hi <= 31.0 {
                    Interval::range(0.0, f64::from(u32::MAX >> (y.lo.trunc() as u32)))
                } else {
                    Interval::any_finite()
                }
            }),
            BinaryOp::Less => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi < y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo >= y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::LessEqual => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi <= y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo > y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::Greater => self.eval_binary(id, ty, BinaryOp::Less, b, a),
            BinaryOp::GreaterEqual => self.eval_binary(id, ty, BinaryOp::LessEqual, b, a),
            BinaryOp::Equal => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.lo == x.hi && y.lo == y.hi && x.lo == y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.hi < y.lo || y.hi < x.lo {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::NotEqual => AbsVal::Bool(
                self.eval_binary(id, ty, BinaryOp::Equal, a, b)
                    .as_bool()
                    .not(),
            ),
            BinaryOp::And => AbsVal::Bool(a.as_bool().and(b.as_bool())),
            BinaryOp::Or => AbsVal::Bool(a.as_bool().or(b.as_bool())),
            _ => a.zip_scalars(b, &mut |_, _| Interval::any_finite()),
        }
    }

    fn eval_intrinsic(
        &mut self,
        id: ValueId,
        ty: Type,
        intr: Intrinsic,
        args: &[AbsVal],
    ) -> AbsVal {
        match (intr, args) {
            (Intrinsic::StopGrad, [x]) => x.clone(),
            (Intrinsic::Abs, [x]) => x.map_abs(&mut |s| s.abs()),
            (Intrinsic::Sin | Intrinsic::Cos, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Tanh | Intrinsic::Sign, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Cosh, [x]) => x.map_scalars(&mut |iv| {
                let max_abs = iv.lo.abs().max(iv.hi.abs());
                if iv.is_finite() && max_abs <= 80.0 {
                    let min_abs = if iv.lo <= 0.0 && iv.hi >= 0.0 {
                        0.0
                    } else {
                        iv.lo.abs().min(iv.hi.abs())
                    };
                    Interval::range(min_abs.cosh(), max_abs.cosh())
                } else {
                    Interval {
                        lo: 1.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Atan, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan {
                    Interval::range(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Atan2, [y, x]) => y.zip_scalars(x, &mut |yi, xi| {
                if !yi.may_be_nan && !xi.may_be_nan {
                    Interval::range(-std::f64::consts::PI, std::f64::consts::PI)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Fract, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(0.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Floor, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.floor(), iv.hi.floor())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Ceil, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.ceil(), iv.hi.ceil())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Round, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.round(), iv.hi.round())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Trunc, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.trunc(), iv.hi.trunc())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Sqrt, [x]) => {
                let mut neg_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo < 0.0 {
                        neg_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        Interval {
                            lo: iv.lo.sqrt(),
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else {
                        Interval::range(iv.lo.sqrt(), iv.hi.sqrt())
                    }
                });
                if neg_risk {
                    self.record_domain_fault(format!("{id}: sqrt operand may be negative"));
                }
                res
            }
            (Intrinsic::Log | Intrinsic::Log2, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo <= 0.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        let lo = if intr == Intrinsic::Log {
                            iv.lo.ln()
                        } else {
                            iv.lo.log2()
                        };
                        Interval {
                            lo,
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else if intr == Intrinsic::Log {
                        Interval::range(iv.lo.ln(), iv.hi.ln())
                    } else {
                        Interval::range(iv.lo.log2(), iv.hi.log2())
                    }
                });
                if dom_risk {
                    self.record_domain_fault(format!("{id}: log operand may be <= 0"));
                }
                res
            }
            (Intrinsic::Asin | Intrinsic::Acos, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if !iv.is_finite() || iv.lo < -1.0 || iv.hi > 1.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if intr == Intrinsic::Asin {
                        Interval::range(iv.lo.asin(), iv.hi.asin())
                    } else {
                        Interval::range(iv.hi.acos(), iv.lo.acos())
                    }
                });
                if dom_risk {
                    self.record_domain_fault(format!(
                        "{id}: inverse trig operand may exceed [-1, 1]"
                    ));
                }
                res
            }
            (Intrinsic::Exp, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 80.0 {
                    Interval::range(iv.lo.exp(), iv.hi.exp())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Exp2, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 120.0 {
                    Interval::range(iv.lo.exp2(), iv.hi.exp2())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Pow, [base, exp]) => base.zip_scalars(exp, &mut |b, e| {
                if b.is_finite() && e.is_finite() {
                    if b.lo >= 0.0 && e.lo == 0.0 && e.hi == 0.0 {
                        return Interval::point(1.0);
                    }
                    if b.lo > 0.0 || (b.lo >= 0.0 && e.lo > 0.0) {
                        let c1 = b.lo.powf(e.lo);
                        let c2 = b.lo.powf(e.hi);
                        let c3 = b.hi.powf(e.lo);
                        let c4 = b.hi.powf(e.hi);
                        let lo = c1.min(c2).min(c3).min(c4);
                        let hi = c1.max(c2).max(c3).max(c4);
                        if lo.is_finite()
                            && hi.is_finite()
                            && lo.abs() <= f32::MAX as f64
                            && hi.abs() <= f32::MAX as f64
                        {
                            return Interval::range(lo, hi);
                        }
                        return Interval {
                            lo: if lo.is_finite() { lo } else { 0.0 },
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        };
                    }
                }
                Interval::any_finite()
            }),
            (Intrinsic::Min, [a, b]) => a.zip_scalars(b, &mut |x, y| x.min(y)),
            (Intrinsic::Max, [a, b]) => a.zip_scalars(b, &mut |x, y| x.max(y)),
            (Intrinsic::Step, [_, _]) => self.abstract_of_type(ty, Interval::range(0.0, 1.0)),
            (Intrinsic::Smoothstep, [_, _, _]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 1.0))
            }
            (Intrinsic::Clamp, [x, lo, hi]) => {
                let lo_x = x.zip_scalars(lo, &mut |a, l| a.max(l));
                lo_x.zip_scalars(hi, &mut |a, h| a.min(h))
            }
            (Intrinsic::Fma, [a, b, c]) => {
                let prod = a.zip_scalars(b, &mut |x, y| x.mul(y));
                prod.zip_scalars(c, &mut |x, y| x.add(y))
            }
            (Intrinsic::Mix, [a, b, t]) => {
                let ti = t.as_interval();
                if ti.is_finite() && ti.lo >= 0.0 && ti.hi <= 1.0 {
                    a.zip_scalars(b, &mut |x, y| x.join(y))
                } else {
                    let diff = b.zip_scalars(a, &mut |x, y| x.sub(y));
                    let scaled = diff.zip_scalars(t, &mut |x, y| x.mul(y));
                    a.zip_scalars(&scaled, &mut |x, y| x.add(y))
                }
            }
            (Intrinsic::Popcount | Intrinsic::Clz | Intrinsic::Ctz, [_]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 32.0))
            }
            (Intrinsic::Udiv | Intrinsic::Urem, [_, b]) => {
                self.div_sites_checked += 1;
                let bs = b.as_scalar();
                if bs.iv.contains_zero() && !bs.nonzero && bs.min_abs == 0.0 {
                    self.record_div_zero_risk(format!("{id}: unsigned divisor may be 0"));
                }
                self.abstract_of_type(ty, Interval::non_negative())
            }
            (
                Intrinsic::ToFloat | Intrinsic::ToDouble | Intrinsic::ToInt | Intrinsic::ToLong,
                [x],
            ) => x.clone(),
            _ => self.abstract_of_type(ty, Interval::any_finite()),
        }
    }

    fn record_div_zero_risk(&mut self, msg: String) {
        if !self.div_zero_risks.contains(&msg) {
            self.div_zero_risks.push(msg);
        }
    }

    fn record_domain_fault(&mut self, msg: String) {
        if !self.domain_faults.contains(&msg) {
            self.domain_faults.push(msg);
        }
    }
}

fn is_integer_value(id: ValueId, types: &HashMap<ValueId, Type>) -> bool {
    matches!(types.get(&id).copied(), Some(Type::Int | Type::Long))
}

fn refine_abs_operand(
    abs_val_id: ValueId,
    eff: BinaryOp,
    bound: Interval,
    ops: &HashMap<ValueId, Op>,
    env: &mut HashMap<ValueId, AbsVal>,
) {
    let Some(Op::Intrinsic(Intrinsic::Abs, iargs)) = ops.get(&abs_val_id) else {
        return;
    };
    let Some(&inner_id) = iargs.first() else {
        return;
    };
    let Some(inner_prev) = env.get(&inner_id).map(AbsVal::as_scalar) else {
        return;
    };
    const EPS: f64 = 1.0e-12;
    match eff {
        BinaryOp::Greater if bound.lo >= 0.0 => {
            env.insert(
                inner_id,
                AbsVal::Scalar(inner_prev.with_min_abs(bound.lo + EPS)),
            );
        }
        BinaryOp::GreaterEqual if bound.lo > 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_min_abs(bound.lo)));
        }
        BinaryOp::Less | BinaryOp::LessEqual if bound.hi >= 0.0 => {
            let narrowed = inner_prev
                .iv
                .intersect(Interval::range(-bound.hi, bound.hi));
            let mut next = AbsScalar::from_interval(narrowed);
            if inner_prev.nonzero {
                next.nonzero = true;
                next.min_abs = next.min_abs.max(inner_prev.min_abs);
            }
            env.insert(inner_id, AbsVal::Scalar(next));
        }
        BinaryOp::NotEqual if bound.lo == 0.0 && bound.hi == 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_nonzero(false)));
        }
        _ => {}
    }
}

/// Path-sensitive branch refinement: narrows operand intervals in `env` based
/// on the truth (`taken`) of a comparison or `&&` conjunction.
fn refine_for_condition(
    cond: ValueId,
    taken: bool,
    ops: &HashMap<ValueId, Op>,
    types: &HashMap<ValueId, Type>,
    env: &mut HashMap<ValueId, AbsVal>,
) {
    let Some(op) = ops.get(&cond).cloned() else {
        return;
    };
    match op {
        Op::Unary(UnaryOp::Not, inner) => {
            refine_for_condition(inner, !taken, ops, types, env);
        }
        Op::Binary(BinaryOp::And, a, b) if taken => {
            refine_for_condition(a, true, ops, types, env);
            refine_for_condition(b, true, ops, types, env);
        }
        Op::Binary(BinaryOp::Or, a, b) if !taken => {
            refine_for_condition(a, false, ops, types, env);
            refine_for_condition(b, false, ops, types, env);
        }
        Op::Binary(cmp, lhs, rhs) => {
            let eff = if taken {
                cmp
            } else {
                match cmp {
                    BinaryOp::Less => BinaryOp::GreaterEqual,
                    BinaryOp::LessEqual => BinaryOp::Greater,
                    BinaryOp::Greater => BinaryOp::LessEqual,
                    BinaryOp::GreaterEqual => BinaryOp::Less,
                    BinaryOp::Equal => BinaryOp::NotEqual,
                    BinaryOp::NotEqual => BinaryOp::Equal,
                    other => other,
                }
            };
            let lv = env.get(&lhs).map(AbsVal::as_scalar);
            let rv = env.get(&rhs).map(AbsVal::as_scalar);
            let (Some(ls), Some(rs)) = (lv, rv) else {
                return;
            };
            let (li, ri) = (ls.iv, rs.iv);
            if li.may_be_nan || ri.may_be_nan {
                return;
            }
            const EPS: f64 = 1.0e-12;
            let update_scalar = |prev: AbsScalar, iv: Interval| -> AbsVal {
                let mut next = AbsScalar::from_interval(iv);
                if prev.nonzero {
                    next.nonzero = true;
                    next.min_abs = next.min_abs.max(prev.min_abs);
                }
                AbsVal::Scalar(next)
            };
            match eff {
                BinaryOp::Greater => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo() + EPS, f64::INFINITY));
                    let new_r = ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi() - EPS));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::Greater, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Less, li, ops, env);
                }
                BinaryOp::GreaterEqual => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo(), f64::INFINITY));
                    let new_r = ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi()));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::GreaterEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::LessEqual, li, ops, env);
                }
                BinaryOp::Less => {
                    let new_l = li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi() - EPS));
                    let new_r = ri.intersect(Interval::range(li.eff_lo() + EPS, f64::INFINITY));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::Less, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Greater, li, ops, env);
                }
                BinaryOp::LessEqual => {
                    let new_l = li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi()));
                    let new_r = ri.intersect(Interval::range(li.eff_lo(), f64::INFINITY));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::LessEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::GreaterEqual, li, ops, env);
                }
                BinaryOp::Equal => {
                    let inter = li.intersect(ri);
                    env.insert(lhs, update_scalar(ls, inter));
                    env.insert(rhs, update_scalar(rs, inter));
                }
                BinaryOp::NotEqual => {
                    if ri.is_finite() && ri.lo == 0.0 && ri.hi == 0.0 {
                        let is_int = is_integer_value(lhs, types);
                        env.insert(lhs, AbsVal::Scalar(ls.with_nonzero(is_int)));
                        refine_abs_operand(lhs, BinaryOp::NotEqual, ri, ops, env);
                    }
                    if li.is_finite() && li.lo == 0.0 && li.hi == 0.0 {
                        let is_int = is_integer_value(rhs, types);
                        env.insert(rhs, AbsVal::Scalar(rs.with_nonzero(is_int)));
                        refine_abs_operand(rhs, BinaryOp::NotEqual, li, ops, env);
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

/// Sound type-aware widening operator:
/// - `Int` widens to `[i32::MIN, i32::MAX]` (integers have no Inf/NaN).
/// - `Long` widens to `[i64::MIN, i64::MAX]` (finite in f64/f32).
/// - `Float` / `Double` widen growing endpoints directly to `±Inf` (`may_be_inf = true`),
///   preserving stable endpoints, already-converged sibling fields, and `!may_be_nan`.
fn widen_for_type(ty: Type, prev: &AbsVal, joined: &AbsVal, structs: &[StructDef]) -> AbsVal {
    match (ty, prev, joined) {
        (Type::Int, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                f64::from(i32::MIN)
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                f64::from(i32::MAX)
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i32())
        }
        (Type::Long, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                i64::MIN as f64
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                i64::MAX as f64
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i64())
        }
        (_, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            if b.iv.may_be_nan {
                return AbsVal::scalar(Interval::top());
            }
            let lo = if b.iv.lo < a.iv.lo || b.iv.may_be_neg_inf() {
                f64::NEG_INFINITY
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || b.iv.may_be_pos_inf() {
                f64::INFINITY
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval {
                lo,
                hi,
                may_be_nan: false,
                may_be_inf: b.iv.may_be_inf
                    || Interval::exceeds_f32(lo)
                    || Interval::exceeds_f32(hi),
            })
        }
        (_, AbsVal::Bool(a), AbsVal::Bool(b)) => {
            if a == b {
                AbsVal::Bool(*a)
            } else {
                AbsVal::Bool(AbsBool::Unknown)
            }
        }
        (Type::Vector(s, _), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let elem_ty = Type::Scalar(s);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(elem_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Matrix(s, n), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let col_ty = Type::Vector(s, n);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(col_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Struct(idx), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .zip(xs.iter().zip(ys))
                        .map(|(f, (x, y))| widen_for_type(f.ty, x, y, structs))
                        .collect(),
                )
            } else {
                joined.clone()
            }
        }
        _ => joined.clone(),
    }
}

/// Conservative type-aware top element when fixed-point iteration exhausts its
/// step budget: integers remain within their exact hardware bit-width, while
/// floating-point scalars fall back to `Interval::top()`.
fn fallback_top_for_type(ty: Type, structs: &[StructDef]) -> AbsVal {
    match ty {
        Type::Bool => AbsVal::Bool(AbsBool::Unknown),
        Type::Int => AbsVal::scalar(Interval::i32_range()),
        Type::Long => AbsVal::scalar(Interval::i64_range()),
        Type::Float | Type::Double => AbsVal::scalar(Interval::top()),
        Type::Vector(s, n) => {
            let elem = fallback_top_for_type(Type::Scalar(s), structs);
            AbsVal::Aggregate(vec![elem; usize::from(n)])
        }
        Type::Matrix(s, n) => {
            let col = fallback_top_for_type(Type::Vector(s, n), structs);
            AbsVal::Aggregate(vec![col; usize::from(n)])
        }
        Type::Struct(idx) => {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .map(|f| fallback_top_for_type(f.ty, structs))
                        .collect(),
                )
            } else {
                AbsVal::scalar(Interval::top())
            }
        }
    }
}
