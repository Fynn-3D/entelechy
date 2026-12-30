//! Single-pass simplification: alias forwarding, construct/extract
//! cancellation, constant & bounded-loop folding, branch elimination,
//! short-circuit simplification, and scoped CSE.

use std::collections::HashMap;

use crate::{BinaryOp, Block, Instruction, Intrinsic, Op, Type, UnaryOp, Value, ValueId};

use super::tables::{CseKey, CseOp, IdDefs, IdMap};
use super::{Ctx, rename};

/// How many operations one compile may run while folding a function's
/// loops.
const LOOP_BUDGET: u32 = 20_000;

/// The first pass: operands renamed through the aliases so far, parts
/// taken straight from constructions, literals folded, repeats shared.
pub(super) struct Simplify<'a> {
    ctx: &'a Ctx<'a>,
    /// A value that is another value, by id.
    alias: IdMap,
    /// What each kept value is, for the rewrites that look at it.
    /// Each value's type, and its operation when a rewrite reads it (a
    /// literal, a construction, an extraction); a nested block's
    /// operation is not copied.
    defs: IdDefs,
    /// Flat CSE table across all enclosing blocks, paired with `cse_trail` for
    /// O(1) lookup regardless of nesting depth and exact scope rollback.
    cse: HashMap<CseKey, u32>,
    cse_trail: Vec<CseKey>,
    /// Current `Op::Loop` nesting depth for loop-scoped `Op::Carried` CSE.
    loop_depth: u32,
    /// Current `Op::Loop` / `Op::Each` nesting depth for loop-scoped `Op::Index` CSE.
    index_depth: u32,
}

impl<'a> Simplify<'a> {
    pub(super) fn new(ctx: &'a Ctx<'a>, cap: usize) -> Self {
        Self {
            ctx,
            alias: IdMap::new(cap),
            defs: IdDefs::new(cap),
            cse: HashMap::new(),
            cse_trail: Vec::new(),
            loop_depth: 0,
            index_depth: 0,
        }
    }

    #[inline]
    pub(super) fn map(&self, id: ValueId) -> ValueId {
        ValueId(self.alias.get(id.0).unwrap_or(id.0))
    }

    #[inline]
    fn cse_in_scope(&self, op: &Op) -> bool {
        self.ctx.cse_safe(op) || matches!(op, Op::Carried | Op::Index)
    }

    fn register_cse(&mut self, instructions: &[Instruction]) {
        for instruction in instructions {
            if self.cse_in_scope(&instruction.op)
                && let Some(cse_op) = CseOp::of(&instruction.op, self.loop_depth, self.index_depth)
            {
                let key = CseKey(instruction.ty, cse_op);
                if !self.cse.contains_key(&key) {
                    self.cse.insert(key.clone(), instruction.id.0);
                    self.cse_trail.push(key);
                }
            }
        }
    }

    /// An `if`, simplified, and written as one `and` or `or` when it is a
    /// short-circuit whose other side is pure and cannot fail: that side
    /// is emitted before it.
    fn folded_if(
        &mut self,
        condition: ValueId,
        then: Block,
        otherwise: Block,
        out: &mut Vec<Instruction>,
    ) -> Result<ValueId, Op> {
        let condition = self.map(condition);
        let then = self.nested(then);
        let otherwise = self.nested(otherwise);
        if then.body.is_empty() && otherwise.body.is_empty() && then.result == otherwise.result {
            return Ok(then.result);
        }
        let settled = |block: &Block| {
            if block.body.is_empty() {
                return match self.defs.get(block.result.0) {
                    Some((_, Some(Op::Const(Value::Bool(value))))) => Some(*value),
                    _ => None,
                };
            }
            match (block.body.len(), block.body.first()) {
                (1, Some(instruction)) if instruction.id == block.result => match instruction.op {
                    Op::Const(Value::Bool(value)) => Some(value),
                    _ => None,
                },
                _ => None,
            }
        };
        match (settled(&then), settled(&otherwise)) {
            (Some(true), Some(false)) => Ok(condition),
            (Some(false), Some(true)) => Err(Op::Unary(UnaryOp::Not, condition)),
            // `a || b`: true where `a` holds, else what `b` says.
            (Some(true), None) if self.ctx.is_cheap_short_circuit(&otherwise) => {
                let result = otherwise.result;
                self.register_cse(&otherwise.body);
                out.extend(otherwise.body);
                Err(Op::Binary(BinaryOp::Or, condition, result))
            }
            // `a && b`: what `b` says where `a` holds, else false.
            (None, Some(false)) if self.ctx.is_cheap_short_circuit(&then) => {
                let result = then.result;
                self.register_cse(&then.body);
                out.extend(then.body);
                Err(Op::Binary(BinaryOp::And, condition, result))
            }
            _ => Err(Op::If {
                condition,
                then,
                otherwise,
            }),
        }
    }

    pub(super) fn block(&mut self, instructions: Vec<Instruction>) -> Vec<Instruction> {
        let scope_mark = self.cse_trail.len();
        let mut out = Vec::with_capacity(instructions.len());
        for instruction in instructions {
            let id = instruction.id;
            let ty = instruction.ty;
            // A branch on a literal is the block it takes, which joins
            // this one: only that block would have run.
            let op = match self.taken(instruction.op) {
                Ok(taken) => {
                    let taken = self.nested(taken);
                    self.register_cse(&taken.body);
                    out.extend(taken.body);
                    self.alias.insert(id.0, taken.result.0);
                    continue;
                }
                Err(op) => op,
            };
            let op = match op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => match self.folded_if(condition, then, otherwise, &mut out) {
                    Ok(same) => {
                        self.alias.insert(id.0, same.0);
                        continue;
                    }
                    Err(folded @ Op::If { .. }) => {
                        self.defs.insert(id.0, (ty, read_later(&folded)));
                        out.push(Instruction { id, ty, op: folded });
                        continue;
                    }
                    Err(folded) => folded,
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee: self.map(scrutinee),
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.nested(block)))
                        .collect(),
                    otherwise: self.nested(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    let bound = bound.map(|bound| self.map(bound));
                    let init = self.map(init);
                    let prev_loop = self.loop_depth;
                    let prev_index = self.index_depth;
                    self.loop_depth += 1;
                    self.index_depth += 1;
                    let until = until.map(|block| self.nested(block));
                    let body = self.nested(body);
                    self.loop_depth = prev_loop;
                    self.index_depth = prev_index;
                    let loop_op = Op::Loop {
                        count,
                        bound,
                        init,
                        until,
                        body,
                    };
                    // A pure loop over a known count and initial value
                    // runs here, once.
                    match self.run_loop(&loop_op) {
                        Some(value) => Op::Const(value),
                        None => loop_op,
                    }
                }
                Op::Each { count, body } => {
                    let prev_index = self.index_depth;
                    self.index_depth += 1;
                    let body = self.nested(body);
                    self.index_depth = prev_index;
                    Op::Each { count, body }
                }
                mut other => {
                    rename(&mut other, &|v| self.map(v));
                    other
                }
            };
            // A subscript at a literal index is a static `Extract` at the clamped
            // slot, eliminating stack-spilled dynamic indexing and exposing
            // `Construct` -> `Extract` cancellation immediately below.
            let op = if let Op::Subscript(array, index) = &op
                && let Some((_, Some(Op::Const(Value::Int(k))))) = self.defs.get(index.0)
                && let Some((arr_ty, _)) = self.defs.get(array.0)
            {
                let count = match *arr_ty {
                    Type::Struct(s) => self
                        .ctx
                        .structs
                        .get(s as usize)
                        .filter(|d| d.is_array())
                        .map_or(0, |d| d.fields.len()),
                    other => other
                        .order()
                        .or(other.lanes().map(|(n, _)| n))
                        .map_or(0, usize::from),
                };
                if count > 0 {
                    Op::Extract(*array, (*k).clamp(0, count as i32 - 1) as u32)
                } else {
                    op
                }
            } else {
                op
            };
            // A part straight out of its construction is that part.
            if let Op::Extract(source, k) = &op
                && let Some((_, Some(Op::Construct(parts)))) = self.defs.get(source.0)
                && let Some(part) = parts.get(*k as usize)
                && self
                    .defs
                    .get(part.0)
                    .is_some_and(|(part_ty, _)| *part_ty == ty)
            {
                self.alias.insert(id.0, part.0);
                continue;
            }
            // A vector rebuilt from all of its own components is the vector.
            if let Op::Construct(parts) = &op
                && let Some(whole) = self.rebuilt(parts, ty)
            {
                self.alias.insert(id.0, whole);
                continue;
            }
            // Literals fold when the backends' arithmetic gives one value.
            let op = match self.fold(&op, ty) {
                Some(value) => Op::Const(value),
                None => op,
            };
            // A repeat of a pure operation is the first one.
            if self.cse_in_scope(&op)
                && let Some(cse_op) = CseOp::of(&op, self.loop_depth, self.index_depth)
            {
                let key = CseKey(ty, cse_op);
                if let Some(&first) = self.cse.get(&key) {
                    self.alias.insert(id.0, first);
                    continue;
                }
                self.cse.insert(key.clone(), id.0);
                self.cse_trail.push(key);
            }
            self.defs.insert(id.0, (ty, read_later(&op)));
            out.push(Instruction { id, ty, op });
        }
        for key in self.cse_trail.drain(scope_mark..) {
            self.cse.remove(&key);
        }
        out
    }

    /// The block an `if` or a `match` takes when what it tests is a
    /// literal.
    fn taken(&self, op: Op) -> Result<Block, Op> {
        let literal = |id: ValueId| match self.defs.get(self.map(id).0) {
            Some((_, Some(Op::Const(value)))) => Some(value),
            _ => None,
        };
        match op {
            Op::If {
                condition,
                then,
                otherwise,
            } => match literal(condition) {
                Some(Value::Bool(true)) => Ok(then),
                Some(Value::Bool(false)) => Ok(otherwise),
                _ => Err(Op::If {
                    condition,
                    then,
                    otherwise,
                }),
            },
            Op::Match {
                scrutinee,
                mut arms,
                otherwise,
            } => match literal(scrutinee) {
                Some(&Value::Int(value)) => {
                    if let Some(pos) = arms.iter().position(|(values, _)| values.contains(&value)) {
                        Ok(arms.swap_remove(pos).1)
                    } else {
                        Ok(otherwise)
                    }
                }
                _ => Err(Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                }),
            },
            other => Err(other),
        }
    }

    fn nested(&mut self, block: Block) -> Block {
        let body = self.block(block.body);
        Block {
            body,
            result: self.map(block.result),
        }
    }

    /// The vector, matrix, array or struct these parts are all of, in
    /// order, if any.
    fn rebuilt(&self, parts: &[ValueId], ty: Type) -> Option<u32> {
        let (Some(Op::Extract(first, 0)), _) = (&self.defs.get(parts[0].0)?.1, ()) else {
            return None;
        };
        let whole = first.0;
        let (whole_ty, _) = self.defs.get(whole)?;
        if *whole_ty != ty {
            return None;
        }
        let count = match ty {
            Type::Struct(index) => self.ctx.structs[index as usize].fields.len(),
            other => other
                .order()
                .or(other.lanes().map(|(n, _)| n))
                .map(usize::from)?,
        };
        if parts.len() != count {
            return None;
        }
        let all = parts.iter().enumerate().all(|(k, part)| {
            matches!(self.defs.get(part.0), Some((_, Some(Op::Extract(source, at)))) if source.0 == whole && *at as usize == k)
        });
        all.then_some(whole)
    }

    /// A loop with a known count, a literal initial value and a pure,
    /// infallible body without Field reads or calls, run to a literal
    /// within [`LOOP_BUDGET`].
    fn run_loop(&self, op: &Op) -> Option<Value> {
        let Op::Loop {
            count,
            bound: None,
            init,
            until,
            body,
        } = op
        else {
            return None;
        };
        let mut env: HashMap<u32, Value> = HashMap::new();
        let mut carried = self.known(*init, &env)?;
        let mut budget = LOOP_BUDGET;
        for index in 0..*count {
            if let Some(until) = until
                && self.run_block(until, &carried, index, &mut env, &mut budget)?
                    == Value::Bool(true)
            {
                return Some(carried);
            }
            carried = self.run_block(body, &carried, index, &mut env, &mut budget)?;
        }
        Some(carried)
    }

    /// Runs a block of the loop: every instruction in order, then its yield.
    fn run_block(
        &self,
        block: &Block,
        carried: &Value,
        index: u32,
        env: &mut HashMap<u32, Value>,
        budget: &mut u32,
    ) -> Option<Value> {
        for instruction in &block.body {
            *budget = budget.checked_sub(1)?;
            let value = self.run_op(&instruction.op, carried, index, env, budget)?;
            env.insert(instruction.id.0, value);
        }
        self.known(block.result, env)
    }

    /// One operation of the loop being run.
    fn run_op(
        &self,
        op: &Op,
        carried: &Value,
        index: u32,
        env: &mut HashMap<u32, Value>,
        budget: &mut u32,
    ) -> Option<Value> {
        match op {
            Op::Const(value) => Some(value.clone()),
            Op::Carried => Some(carried.clone()),
            Op::Index => Some(Value::Int(index as i32)),
            Op::Unary(unary, a) => fold_unary(*unary, self.known(*a, env)?),
            Op::Binary(binary, a, b) => {
                fold_binary(*binary, self.known(*a, env)?, self.known(*b, env)?)
            }
            Op::Intrinsic(intrinsic, args) => {
                let values: Option<Vec<Value>> =
                    args.iter().map(|arg| self.known(*arg, env)).collect();
                fold_intrinsic(*intrinsic, &values?)
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let taken = match self.known(*condition, env)? {
                    Value::Bool(true) => then,
                    Value::Bool(false) => otherwise,
                    _ => return None,
                };
                self.run_block(taken, carried, index, env, budget)
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let Value::Int(value) = self.known(*scrutinee, env)? else {
                    return None;
                };
                let taken = arms
                    .iter()
                    .find(|(values, _)| values.contains(&value))
                    .map(|(_, block)| block)
                    .unwrap_or(otherwise);
                self.run_block(taken, carried, index, env, budget)
            }
            // An inner loop has its own carried value and index.
            Op::Loop {
                count,
                bound: None,
                init,
                until,
                body,
            } => {
                let mut inner = self.known(*init, env)?;
                for step in 0..*count {
                    *budget = budget.checked_sub(1)?;
                    if let Some(until) = until
                        && self.run_block(until, &inner, step, env, budget)? == Value::Bool(true)
                    {
                        return Some(inner);
                    }
                    inner = self.run_block(body, &inner, step, env, budget)?;
                }
                Some(inner)
            }
            _ => None,
        }
    }

    /// A value during the run: computed by it, or a literal from outside.
    fn known(&self, id: ValueId, env: &HashMap<u32, Value>) -> Option<Value> {
        if let Some(value) = env.get(&id.0) {
            return Some(value.clone());
        }
        match self.defs.get(id.0) {
            Some((_, Some(Op::Const(value)))) => Some(value.clone()),
            _ => None,
        }
    }

    /// The literal an operation on literals gives, when it cannot fail.
    fn fold(&self, op: &Op, ty: Type) -> Option<Value> {
        if !matches!(
            ty,
            Type::Float
                | Type::Int
                | Type::Bool
                | Type::Vec2
                | Type::Vec3
                | Type::Vec4
                | Type::IVec2
                | Type::IVec3
                | Type::IVec4
        ) {
            return None;
        }
        let literal = |id: &ValueId| match self.defs.get(id.0) {
            Some((_, Some(Op::Const(value)))) => Some(value.clone()),
            _ => None,
        };
        match op {
            Op::Unary(unary, a) => fold_unary(*unary, literal(a)?),
            Op::Binary(binary, a, b) => fold_binary(*binary, literal(a)?, literal(b)?),
            Op::Intrinsic(intrinsic, args) => {
                let values: Option<Vec<Value>> = args.iter().map(literal).collect();
                fold_intrinsic(*intrinsic, &values?)
            }
            Op::Construct(parts) => match (ty, parts.as_slice()) {
                (Type::Vec2, [a, b]) => match (literal(a)?, literal(b)?) {
                    (Value::Float(x), Value::Float(y)) => Some(Value::Vec2([x, y])),
                    _ => None,
                },
                (Type::Vec3, [a, b, c]) => match (literal(a)?, literal(b)?, literal(c)?) {
                    (Value::Float(x), Value::Float(y), Value::Float(z)) => {
                        Some(Value::Vec3([x, y, z]))
                    }
                    _ => None,
                },
                (Type::Vec4, [a, b, c, d]) => {
                    match (literal(a)?, literal(b)?, literal(c)?, literal(d)?) {
                        (Value::Float(x), Value::Float(y), Value::Float(z), Value::Float(w)) => {
                            Some(Value::Vec4([x, y, z, w]))
                        }
                        _ => None,
                    }
                }
                (Type::IVec2, [a, b]) => match (literal(a)?, literal(b)?) {
                    (Value::Int(x), Value::Int(y)) => Some(Value::IVec2([x, y])),
                    _ => None,
                },
                (Type::IVec3, [a, b, c]) => match (literal(a)?, literal(b)?, literal(c)?) {
                    (Value::Int(x), Value::Int(y), Value::Int(z)) => Some(Value::IVec3([x, y, z])),
                    _ => None,
                },
                (Type::IVec4, [a, b, c, d]) => {
                    match (literal(a)?, literal(b)?, literal(c)?, literal(d)?) {
                        (Value::Int(x), Value::Int(y), Value::Int(z), Value::Int(w)) => {
                            Some(Value::IVec4([x, y, z, w]))
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            Op::Extract(source, k) => match literal(source)? {
                Value::Vec2(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::Vec3(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::Vec4(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::IVec2(v) => v.get(*k as usize).copied().map(Value::Int),
                Value::IVec3(v) => v.get(*k as usize).copied().map(Value::Int),
                Value::IVec4(v) => v.get(*k as usize).copied().map(Value::Int),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The components of a literal as floats, and back.
fn floats(value: Value) -> Option<Vec<f32>> {
    match value {
        Value::Float(v) => Some(vec![v]),
        Value::Vec2(v) => Some(v.to_vec()),
        Value::Vec3(v) => Some(v.to_vec()),
        Value::Vec4(v) => Some(v.to_vec()),
        _ => None,
    }
}

fn from_floats(parts: &[f32]) -> Option<Value> {
    match parts {
        [x] => Some(Value::Float(*x)),
        [x, y] => Some(Value::Vec2([*x, *y])),
        [x, y, z] => Some(Value::Vec3([*x, *y, *z])),
        [x, y, z, w] => Some(Value::Vec4([*x, *y, *z, *w])),
        _ => None,
    }
}

/// Two float literals componentwise, a `Float` beside a vector broadcast.
fn zip(a: Value, b: Value, f: impl Fn(f32, f32) -> f32) -> Option<Value> {
    let (a, b) = (floats(a)?, floats(b)?);
    let n = a.len().max(b.len());
    if a.len() != 1 && b.len() != 1 && a.len() != b.len() {
        return None;
    }
    let parts: Vec<f32> = (0..n)
        .map(|k| {
            let x = if a.len() == 1 { a[0] } else { a[k] };
            let y = if b.len() == 1 { b[0] } else { b[k] };
            f(x, y)
        })
        .collect();
    from_floats(&parts)
}

fn map(a: Value, f: impl Fn(f32) -> f32) -> Option<Value> {
    let parts: Vec<f32> = floats(a)?.into_iter().map(f).collect();
    from_floats(&parts)
}

fn fold_unary(op: UnaryOp, a: Value) -> Option<Value> {
    match (op, a) {
        (UnaryOp::Neg, Value::Int(v)) => v.checked_neg().map(Value::Int),
        (UnaryOp::Neg, other) => map(other, |v| -v),
        (UnaryOp::Not, Value::Bool(v)) => Some(Value::Bool(!v)),
        _ => None,
    }
}

fn fold_binary(op: BinaryOp, a: Value, b: Value) -> Option<Value> {
    use BinaryOp::*;
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => match op {
            Add => x.checked_add(y).map(Value::Int),
            Sub => x.checked_sub(y).map(Value::Int),
            Mul => x.checked_mul(y).map(Value::Int),
            Div if y != 0 => x.checked_div(y).map(Value::Int),
            Rem if y != 0 => x.checked_rem(y).map(Value::Int),
            Less => Some(Value::Bool(x < y)),
            LessEqual => Some(Value::Bool(x <= y)),
            Greater => Some(Value::Bool(x > y)),
            GreaterEqual => Some(Value::Bool(x >= y)),
            Equal => Some(Value::Bool(x == y)),
            NotEqual => Some(Value::Bool(x != y)),
            BitAnd => Some(Value::Int(x & y)),
            BitOr => Some(Value::Int(x | y)),
            BitXor => Some(Value::Int(x ^ y)),
            // The count modulo 32, as every backend takes it.
            Shl => Some(Value::Int(x.wrapping_shl(y as u32))),
            Shr => Some(Value::Int(x.wrapping_shr(y as u32))),
            Ushr => Some(Value::Int((x as u32).wrapping_shr(y as u32) as i32)),
            _ => None,
        },
        (Value::Bool(x), Value::Bool(y)) => match op {
            And => Some(Value::Bool(x && y)),
            Or => Some(Value::Bool(x || y)),
            Equal => Some(Value::Bool(x == y)),
            NotEqual => Some(Value::Bool(x != y)),
            _ => None,
        },
        (a, b) => match op {
            Add => zip(a, b, |x, y| x + y),
            Sub => zip(a, b, |x, y| x - y),
            Mul => zip(a, b, |x, y| x * y),
            Div => zip(a, b, |x, y| x / y),
            Rem => zip(a, b, |x, y| x % y),
            Less | LessEqual | Greater | GreaterEqual => {
                let (Value::Float(x), Value::Float(y)) = (a, b) else {
                    return None;
                };
                Some(Value::Bool(match op {
                    Less => x < y,
                    LessEqual => x <= y,
                    Greater => x > y,
                    _ => x >= y,
                }))
            }
            Equal | NotEqual => {
                let (x, y) = (floats(a)?, floats(b)?);
                if x.len() != y.len() {
                    return None;
                }
                let same = x.iter().zip(&y).all(|(p, q)| p == q);
                Some(Value::Bool(if op == Equal { same } else { !same }))
            }
            _ => None,
        },
    }
}

fn fold_intrinsic(intrinsic: Intrinsic, args: &[Value]) -> Option<Value> {
    use Intrinsic::*;
    let sign = |v: f32| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    match (intrinsic, args) {
        (StopGrad, [a]) => Some(a.clone()),
        (Floor, [a]) => map(a.clone(), f32::floor),
        (Ceil, [a]) => map(a.clone(), f32::ceil),
        (Round, [a]) => map(a.clone(), f32::round_ties_even),
        (Trunc, [a]) => map(a.clone(), f32::trunc),
        (Fract, [a]) => map(a.clone(), |v| v - v.floor()),
        (Abs, [Value::Int(v)]) => Some(Value::Int(v.wrapping_abs())),
        (Abs, [a]) => map(a.clone(), f32::abs),
        (Sign, [Value::Int(v)]) => Some(Value::Int(v.signum())),
        (Sign, [a]) => map(a.clone(), sign),
        (Min, [Value::Int(x), Value::Int(y)]) => Some(Value::Int((*x).min(*y))),
        (Max, [Value::Int(x), Value::Int(y)]) => Some(Value::Int((*x).max(*y))),
        (Min, [a, b]) => zip(a.clone(), b.clone(), f32::min),
        (Max, [a, b]) => zip(a.clone(), b.clone(), f32::max),
        (Clamp, [Value::Int(v), Value::Int(low), Value::Int(high)]) => {
            Some(Value::Int((*v).max(*low).min(*high)))
        }
        (Clamp, [v, low, high]) => {
            let floored = zip(v.clone(), low.clone(), f32::max)?;
            zip(floored, high.clone(), f32::min)
        }
        (ToFloat, [Value::Int(v)]) => Some(Value::Float(*v as f32)),
        (ToFloat, [Value::Bool(v)]) => Some(Value::Float(if *v { 1.0 } else { 0.0 })),
        (ToInt, [Value::Float(v)]) => Some(Value::Int(*v as i32)),
        (ToInt, [Value::Bool(v)]) => Some(Value::Int(i32::from(*v))),
        _ => None,
    }
}

/// The operation a later rewrite may read: a literal, a construction or an
/// extraction, which hold no block.
fn read_later(op: &Op) -> Option<Op> {
    matches!(op, Op::Const(_) | Op::Construct(_) | Op::Extract(..)).then(|| op.clone())
}
