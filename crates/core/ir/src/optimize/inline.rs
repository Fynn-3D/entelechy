//! Builder unrolling, carried-array lowering, and bounded function inlining.

use std::collections::HashMap;

use crate::{BinaryOp, Block, Function, Instruction, Op, StructDef, Type, Value, ValueId};

use super::{InlineLimits, UNROLL_LIMIT, highest, rename, size};

/// `body` with each short `each` builder written out, innermost first:
/// its body once per element under fresh ids, the body's own `Index`
/// that element's position, and the array built from the elements.
///
/// With `carry`, only the long builders that hold a loop counted at run
/// time are rewritten: each as a loop carrying its array, or written out
/// where its element has no zero ([`super::carried_builders`]).
pub(super) fn unrolled(
    body: &[Instruction],
    structs: &[StructDef],
    next: &mut u32,
    carry: bool,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());
    for instruction in body {
        let mut instruction = instruction.clone();
        instruction.op.for_each_block_mut(|block| {
            block.body = unrolled(&block.body, structs, next, carry);
        });
        let long_and_timed = |count: u32, body: &Block| {
            count as usize * size(&body.body) > UNROLL_LIMIT && counts_at_run_time(&body.body)
        };
        match &instruction.op {
            Op::Each { count, body }
                if carry
                    && long_and_timed(*count, body)
                    && carried_loop(&instruction, *count, body, structs, next, &mut out) => {}
            Op::Each { count, body }
                if match carry {
                    true => long_and_timed(*count, body),
                    false => *count as usize * size(&body.body) <= UNROLL_LIMIT,
                } =>
            {
                let mut elements = Vec::with_capacity(*count as usize);
                for position in 0..*count {
                    let mut ids = HashMap::new();
                    out.extend(copied(&body.body, position as i32, true, &mut ids, next));
                    elements.push(*ids.get(&body.result.0).unwrap_or(&body.result));
                }
                out.push(Instruction {
                    id: instruction.id,
                    ty: instruction.ty,
                    op: Op::Construct(elements),
                });
            }
            _ => out.push(instruction),
        }
    }
    out
}

/// Whether a block holds a loop whose count is read at run time.
pub(super) fn counts_at_run_time(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::Loop { bound: Some(_), .. })
            || instruction
                .op
                .any_block(|block| counts_at_run_time(&block.body))
    })
}

/// `builder`, an `each` of `count` elements, as a loop carrying its
/// array: the body once a turn, its element taking the turn's place, the
/// rest kept. The enclosing loop's value, which the body read as
/// `Carried`, is read before it. False, writing nothing, for an element
/// with no zero to start the array from.
fn carried_loop(
    builder: &Instruction,
    count: u32,
    body: &Block,
    structs: &[StructDef],
    next: &mut u32,
    out: &mut Vec<Instruction>,
) -> bool {
    let fresh = |next: &mut u32| {
        let id = ValueId(*next);
        *next += 1;
        id
    };
    let Type::Struct(index) = builder.ty else {
        return false;
    };
    let Some(element) = structs.get(index as usize).and_then(|def| def.element) else {
        return false;
    };
    let mut before = Vec::new();
    let mark = *next;
    let Some(zero) = zero_of(element, structs, next, &mut before) else {
        *next = mark;
        return false;
    };
    let init = fresh(next);
    before.push(Instruction {
        id: init,
        ty: builder.ty,
        op: Op::Construct(vec![zero; count as usize]),
    });
    let outer = fresh(next);
    let mut outer_ty = None;
    let mut map = HashMap::new();
    let mut turn = rehoisted(&body.body, true, outer, &mut map, &mut outer_ty);
    if let Some(ty) = outer_ty {
        before.push(Instruction {
            id: outer,
            ty,
            op: Op::Carried,
        });
    }
    let made = *map.get(&body.result.0).unwrap_or(&body.result);
    let index = fresh(next);
    turn.push(Instruction {
        id: index,
        ty: Type::Int,
        op: Op::Index,
    });
    let held = fresh(next);
    turn.push(Instruction {
        id: held,
        ty: builder.ty,
        op: Op::Carried,
    });
    let mut parts = Vec::with_capacity(count as usize);
    for place in 0..count {
        let at = fresh(next);
        turn.push(Instruction {
            id: at,
            ty: Type::Int,
            op: Op::Const(Value::Int(place as i32)),
        });
        let here = fresh(next);
        turn.push(Instruction {
            id: here,
            ty: Type::Bool,
            op: Op::Binary(BinaryOp::Equal, index, at),
        });
        let kept = fresh(next);
        let part = fresh(next);
        turn.push(Instruction {
            id: part,
            ty: element,
            op: Op::If {
                condition: here,
                then: Block {
                    body: Vec::new(),
                    result: made,
                },
                otherwise: Block {
                    body: vec![Instruction {
                        id: kept,
                        ty: element,
                        op: Op::Extract(held, place),
                    }],
                    result: kept,
                },
            },
        });
        parts.push(part);
    }
    let array = fresh(next);
    turn.push(Instruction {
        id: array,
        ty: builder.ty,
        op: Op::Construct(parts),
    });
    out.extend(before);
    out.push(Instruction {
        id: builder.id,
        ty: builder.ty,
        op: Op::Loop {
            count,
            bound: None,
            init,
            until: None,
            body: Block {
                body: turn,
                result: array,
            },
        },
    });
    true
}

/// `body` with its own `Carried` (outside any loop in it) read as
/// `outer`, whose type is recorded; uses of them renamed.
fn rehoisted(
    body: &[Instruction],
    own: bool,
    outer: ValueId,
    map: &mut HashMap<u32, ValueId>,
    outer_ty: &mut Option<Type>,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());
    for instruction in body {
        if own && matches!(instruction.op, Op::Carried) {
            *outer_ty = Some(instruction.ty);
            map.insert(instruction.id.0, outer);
            continue;
        }
        let named = map.clone();
        let renamed = |id: ValueId| *named.get(&id.0).unwrap_or(&id);
        let mut op = instruction.op.clone();
        match &mut op {
            Op::If { condition, .. } => *condition = renamed(*condition),
            Op::Match { scrutinee, .. } => *scrutinee = renamed(*scrutinee),
            Op::Loop { init, bound, .. } => {
                *init = renamed(*init);
                if let Some(bound) = bound {
                    *bound = renamed(*bound);
                }
            }
            other => rename(other, &renamed),
        }
        let inner = own && !matches!(op, Op::Loop { .. });
        op.for_each_block_mut(|block| {
            block.body = rehoisted(&block.body, inner, outer, map, outer_ty);
            block.result = *map.get(&block.result.0).unwrap_or(&block.result);
        });
        out.push(Instruction {
            id: instruction.id,
            ty: instruction.ty,
            op,
        });
    }
    out
}

/// A value of `ty` with every word zero, made in `out`; `None` for a type
/// with no such literal.
fn zero_of(
    ty: Type,
    structs: &[StructDef],
    next: &mut u32,
    out: &mut Vec<Instruction>,
) -> Option<ValueId> {
    use crate::Scalar::{Bool, Double, Float, Int, Long};
    let value = match ty {
        Type::Scalar(Float) => Value::Float(0.0),
        Type::Scalar(Int) => Value::Int(0),
        Type::Scalar(Bool) => Value::Bool(false),
        Type::Scalar(Double) => Value::Double(0.0),
        Type::Scalar(Long) => Value::Long(0),
        Type::Vector(Float, 2) => Value::Vec2([0.0; 2]),
        Type::Vector(Float, 3) => Value::Vec3([0.0; 3]),
        Type::Vector(Float, 4) => Value::Vec4([0.0; 4]),
        Type::Vector(Int, 2) => Value::IVec2([0; 2]),
        Type::Vector(Int, 3) => Value::IVec3([0; 3]),
        Type::Vector(Int, 4) => Value::IVec4([0; 4]),
        Type::Vector(Double, 2) => Value::DVec2([0.0; 2]),
        Type::Vector(Double, 3) => Value::DVec3(Box::new([0.0; 3])),
        Type::Vector(Double, 4) => Value::DVec4(Box::new([0.0; 4])),
        Type::Vector(Long, 2) => Value::LVec2([0; 2]),
        Type::Vector(Long, 3) => Value::LVec3(Box::new([0; 3])),
        Type::Matrix(Float, 2) => Value::Mat2([0.0; 4]),
        Type::Matrix(Float, 3) => Value::Mat3(Box::new([0.0; 9])),
        Type::Matrix(Float, 4) => Value::Mat4(Box::new([0.0; 16])),
        Type::Matrix(Double, 2) => Value::DMat2(Box::new([0.0; 4])),
        Type::Matrix(Double, 3) => Value::DMat3(Box::new([0.0; 9])),
        Type::Matrix(Double, 4) => Value::DMat4(Box::new([0.0; 16])),
        Type::Struct(index) => {
            let def = structs.get(index as usize)?;
            let parts = def
                .fields
                .iter()
                .map(|field| zero_of(field.ty, structs, next, out))
                .collect::<Option<Vec<_>>>()?;
            let id = ValueId(*next);
            *next += 1;
            out.push(Instruction {
                id,
                ty,
                op: Op::Construct(parts),
            });
            return Some(id);
        }
        _ => return None,
    };
    let id = ValueId(*next);
    *next += 1;
    out.push(Instruction {
        id,
        ty,
        op: Op::Const(value),
    });
    Some(id)
}

/// A copy of `body` under fresh ids, recorded in `ids`; where `own`, an
/// `Index` is `position`, and inside a nested loop or builder it is that
/// one's.
fn copied(
    body: &[Instruction],
    position: i32,
    own: bool,
    ids: &mut HashMap<u32, ValueId>,
    next: &mut u32,
) -> Vec<Instruction> {
    let mut copy = Vec::with_capacity(body.len());
    for instruction in body {
        let fresh = ValueId(*next);
        *next += 1;
        let map = |ids: &HashMap<u32, ValueId>, id: ValueId| *ids.get(&id.0).unwrap_or(&id);
        let mut op = match &instruction.op {
            Op::Index if own => Op::Const(Value::Int(position)),
            other => other.clone(),
        };
        match &mut op {
            Op::If { condition, .. } => *condition = map(ids, *condition),
            Op::Match { scrutinee, .. } => *scrutinee = map(ids, *scrutinee),
            Op::Loop { init, bound, .. } => {
                *init = map(ids, *init);
                if let Some(bound) = bound {
                    *bound = map(ids, *bound);
                }
            }
            other => rename(other, &|id| map(ids, id)),
        }
        let inner = own && !matches!(op, Op::Loop { .. } | Op::Each { .. });
        op.for_each_block_mut(|block| {
            block.body = copied(&block.body, position, inner, ids, next);
            block.result = map(ids, block.result);
        });
        ids.insert(instruction.id.0, fresh);
        copy.push(Instruction {
            id: fresh,
            ty: instruction.ty,
            op,
        });
    }
    copy
}

/// Whether a call to `callee` is written out where it is made: it gives
/// one value and is short, or takes a wide argument and is not long.
pub(super) fn writes_out(
    callee: &Function,
    body_size: usize,
    structs: &[StructDef],
    limits: InlineLimits,
) -> bool {
    if callee.results.len() != 1 {
        return false;
    }
    let widest = callee
        .args
        .iter()
        .map(|ty| crate::words(structs, *ty))
        .max()
        .unwrap_or(0);
    body_size <= limits.limit || (widest >= limits.big_arg_words && body_size <= limits.big_limit)
}

fn count_calls(body: &[Instruction], counts: &mut HashMap<u32, usize>) {
    for instruction in body {
        if let Op::Call(callee, _) = &instruction.op {
            *counts.entry(*callee).or_insert(0) += 1;
        }
        instruction
            .op
            .for_each_block(|block| count_calls(&block.body, counts));
    }
}

/// Counts calls in `body` to callees with index `< limit`.
pub(super) fn count_calls_slice(body: &[Instruction], limit: usize, counts: &mut [usize]) {
    for instruction in body {
        if let Op::Call(callee, _) = &instruction.op {
            let idx = *callee as usize;
            if idx < limit
                && let Some(slot) = counts.get_mut(idx)
            {
                *slot = slot.saturating_add(1);
            }
        }
        instruction
            .op
            .for_each_block(|block| count_calls_slice(&block.body, limit, counts));
    }
}

/// `function` with its calls to short functions written out: callee
/// values take fresh ids, `Arg(i)` reads become the call's operands, and
/// the return value takes the call's place.
pub(super) fn inline_calls(
    function: Function,
    functions: &[Function],
    inlinable: &[bool],
    sizes: &[usize],
    limits: InlineLimits,
) -> Function {
    if !inlinable.iter().any(|yes| *yes) {
        return function;
    }
    let mut call_counts = HashMap::new();
    count_calls(&function.body, &mut call_counts);
    if !call_counts
        .keys()
        .any(|&callee| inlinable.get(callee as usize).copied().unwrap_or(false))
    {
        return function;
    }
    let mut pass = Inline {
        functions,
        inlinable,
        sizes,
        limits,
        call_counts: &call_counts,
        grown: size(&function.body),
        alias: HashMap::new(),
        next: highest(&function.body).saturating_add(1),
    };
    let body = pass.block(function.body);
    Function {
        name: function.name,
        args: function.args,
        body,
        results: function
            .results
            .into_iter()
            .map(|id| pass.map(id))
            .collect(),
        bindings: function
            .bindings
            .into_iter()
            .map(|(id, name)| (pass.map(id), name))
            .collect(),
    }
}

/// Writing short functions out where they are called.
struct Inline<'a> {
    functions: &'a [Function],
    inlinable: &'a [bool],
    sizes: &'a [usize],
    limits: InlineLimits,
    call_counts: &'a HashMap<u32, usize>,
    grown: usize,
    /// Values standing for others: a call's value for what the body
    /// returned, an argument read for its operand.
    alias: HashMap<u32, ValueId>,
    /// The next free value id; the numbering is made dense again later.
    next: u32,
}

impl Inline<'_> {
    fn should_inline(&mut self, callee: u32) -> bool {
        let idx = callee as usize;
        if !self.inlinable.get(idx).copied().unwrap_or(false) {
            return false;
        }
        let callee_size = self.sizes.get(idx).copied().unwrap_or(usize::MAX);
        if callee_size <= self.limits.tiny {
            return true;
        }
        let calls = self.call_counts.get(&callee).copied().unwrap_or(1);
        if callee_size > self.limits.limit
            && calls.saturating_mul(callee_size) > self.limits.big_limit
        {
            return false;
        }
        let next_size = self.grown.saturating_add(callee_size.saturating_sub(1));
        if next_size > self.limits.caller_limit {
            return false;
        }
        self.grown = next_size;
        true
    }

    fn map(&self, id: ValueId) -> ValueId {
        match self.alias.get(&id.0) {
            Some(other) if *other != id => self.map(*other),
            _ => id,
        }
    }

    fn fresh(&mut self) -> ValueId {
        let id = ValueId(self.next);
        self.next += 1;
        id
    }

    fn nested_in_place(&mut self, block: &mut Block) {
        let body = std::mem::take(&mut block.body);
        block.body = self.block(body);
        block.result = self.map(block.result);
    }

    fn block(&mut self, instructions: Vec<Instruction>) -> Vec<Instruction> {
        let mut out = Vec::with_capacity(instructions.len());
        for instruction in instructions {
            if let Op::Call(callee, ref args) = instruction.op
                && self.should_inline(callee)
            {
                let operands: Vec<ValueId> = args.iter().map(|id| self.map(*id)).collect();
                let callee_fn = &self.functions[callee as usize];
                let mut ids: HashMap<u32, ValueId> = HashMap::new();
                self.written(&callee_fn.body, &operands, &mut ids, &mut out);
                let result = Self::renamed(callee_fn.results[0], &ids, &operands, callee_fn);
                self.alias.insert(instruction.id.0, result);
                continue;
            }
            let mut op = instruction.op;
            match &mut op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    *condition = self.map(*condition);
                    self.nested_in_place(then);
                    self.nested_in_place(otherwise);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    *scrutinee = self.map(*scrutinee);
                    for (_, block) in arms {
                        self.nested_in_place(block);
                    }
                    self.nested_in_place(otherwise);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(bound) = bound {
                        *bound = self.map(*bound);
                    }
                    *init = self.map(*init);
                    if let Some(until) = until {
                        self.nested_in_place(until);
                    }
                    self.nested_in_place(body);
                }
                Op::Each { body, .. } => self.nested_in_place(body),
                other => rename(other, &|id| self.map(id)),
            }
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    /// A callee value as the caller names it: an argument read is its
    /// operand, anything else its fresh id.
    fn renamed(
        id: ValueId,
        ids: &HashMap<u32, ValueId>,
        operands: &[ValueId],
        callee: &Function,
    ) -> ValueId {
        if let Some(fresh) = ids.get(&id.0) {
            return *fresh;
        }
        if let Some(Op::Arg(index)) = find_op(&callee.body, id) {
            return operands[*index as usize];
        }
        id
    }

    /// The callee's body written into `out` with fresh ids.
    fn written(
        &mut self,
        body: &[Instruction],
        operands: &[ValueId],
        ids: &mut HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) {
        for instruction in body {
            if let Op::Arg(index) = &instruction.op {
                ids.insert(instruction.id.0, operands[*index as usize]);
                continue;
            }
            let id = self.fresh();
            let mut op = instruction.op.clone();
            let take = |value: ValueId, ids: &HashMap<u32, ValueId>| -> ValueId {
                ids.get(&value.0).copied().unwrap_or(value)
            };
            match &mut op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    *condition = take(*condition, ids);
                    *then = self.written_block(then, operands, ids);
                    *otherwise = self.written_block(otherwise, operands, ids);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    *scrutinee = take(*scrutinee, ids);
                    for (_, block) in arms.iter_mut() {
                        *block = self.written_block(block, operands, ids);
                    }
                    *otherwise = self.written_block(otherwise, operands, ids);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    *bound = bound.map(|value| take(value, ids));
                    *init = take(*init, ids);
                    *until = until
                        .as_ref()
                        .map(|block| self.written_block(block, operands, ids));
                    *body = self.written_block(body, operands, ids);
                }
                Op::Each { body, .. } => *body = self.written_block(body, operands, ids),
                other => rename(other, &|value| take(value, ids)),
            }
            ids.insert(instruction.id.0, id);
            out.push(Instruction {
                id,
                ty: instruction.ty,
                op,
            });
        }
    }

    fn written_block(
        &mut self,
        block: &Block,
        operands: &[ValueId],
        ids: &mut HashMap<u32, ValueId>,
    ) -> Block {
        let mut body = Vec::with_capacity(block.body.len());
        self.written(&block.body, operands, ids, &mut body);
        Block {
            body,
            result: ids.get(&block.result.0).copied().unwrap_or(block.result),
        }
    }
}

/// The operation a body gives an id, nested blocks included.
fn find_op(body: &[Instruction], id: ValueId) -> Option<&Op> {
    for instruction in body {
        if instruction.id == id {
            return Some(&instruction.op);
        }
        if let Some(nested) = instruction
            .op
            .find_map_block(|block| find_op(&block.body, id))
        {
            return Some(nested);
        }
    }
    None
}
