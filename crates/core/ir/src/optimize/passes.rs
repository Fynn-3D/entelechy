//! Per-function structural IR passes: read narrowing, short-circuit folding,
//! loop-invariant hoisting, dead-code sweep, and post-sweep live-load reuse.

use std::collections::{HashMap, HashSet};

use crate::{BinaryOp, Block, Instruction, Op, Step, StructDef, Type, Value, ValueId};

use super::tables::IdSet;
use super::{BIG_ARG_WORDS, Ctx, can_fail};

/// Where a part of one input element comes from: the input, the address,
/// the element's type and the path from the whole.
#[derive(Clone)]
struct Read {
    input: u32,
    at: Option<ValueId>,
    element: Type,
    /// The read of the whole element this part came out of.
    whole: ValueId,
    path: Vec<Step>,
}

impl Ctx<'_> {
    pub(super) fn has_narrowable_read(&self, body: &[Instruction]) -> bool {
        body.iter().any(|instruction| {
            let own = match &instruction.op {
                Op::At(input, _) | Op::Sample(input) => self.narrowable(*input, instruction.ty),
                _ => false,
            };
            own || instruction
                .op
                .any_block(|block| self.has_narrowable_read(&block.body))
        })
    }

    /// The body reading only the words it uses: a part taken out of a
    /// whole input element becomes a read of that part alone. The whole
    /// read stays while anything wants it; the sweep drops it otherwise.
    /// Memories are left alone, since a `put` would split part from copy.
    /// Returns the body and the whole reads left unused.
    pub(super) fn narrowed(&self, body: Vec<Instruction>) -> (Vec<Instruction>, HashSet<u32>) {
        let mut reads: HashMap<u32, Read> = HashMap::new();
        let mut narrowed: HashSet<u32> = HashSet::new();
        let body = self.narrow_body(body, &mut reads, &mut narrowed);
        (body, narrowed)
    }

    fn narrow_body(
        &self,
        body: Vec<Instruction>,
        reads: &mut HashMap<u32, Read>,
        narrowed: &mut HashSet<u32>,
    ) -> Vec<Instruction> {
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            // A part of something already known to be part of an element.
            let step = match &instruction.op {
                Op::Extract(source, k) => reads
                    .get(&source.0)
                    .map(|read| (read.clone(), Step::Field(*k))),
                Op::Subscript(array, index) => reads
                    .get(&array.0)
                    .map(|read| (read.clone(), Step::Index(*index))),
                _ => None,
            };
            if let Some((read, step)) = step {
                let mut path = read.path;
                path.push(step);
                // Only a path naming this very value is rewritten.
                let leads = crate::part_layout(self.structs, read.element, &path)
                    .is_some_and(|layout| layout.ty == instruction.ty);
                if leads {
                    narrowed.insert(read.whole.0);
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input: read.input,
                            at: read.at,
                            element: read.element,
                            whole: read.whole,
                            path: path.clone(),
                        },
                    );
                    out.push(Instruction {
                        id: instruction.id,
                        ty: instruction.ty,
                        op: Op::Part {
                            input: read.input,
                            at: read.at,
                            path,
                        },
                    });
                    continue;
                }
            }
            let op = match instruction.op {
                Op::At(input, at) if self.narrowable(input, instruction.ty) => {
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input,
                            at: Some(at),
                            element: instruction.ty,
                            whole: instruction.id,
                            path: Vec::new(),
                        },
                    );
                    Op::At(input, at)
                }
                Op::Sample(input) if self.narrowable(input, instruction.ty) => {
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input,
                            at: None,
                            element: instruction.ty,
                            whole: instruction.id,
                            path: Vec::new(),
                        },
                    );
                    Op::Sample(input)
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => Op::If {
                    condition,
                    then: self.narrow_block(then, reads, narrowed),
                    otherwise: self.narrow_block(otherwise, reads, narrowed),
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.narrow_block(block, reads, narrowed)))
                        .collect(),
                    otherwise: self.narrow_block(otherwise, reads, narrowed),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => Op::Loop {
                    count,
                    bound,
                    init,
                    until: until.map(|block| self.narrow_block(block, reads, narrowed)),
                    body: self.narrow_block(body, reads, narrowed),
                },
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.narrow_block(body, reads, narrowed),
                },
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn narrow_block(
        &self,
        block: Block,
        reads: &mut HashMap<u32, Read>,
        narrowed: &mut HashSet<u32>,
    ) -> Block {
        Block {
            body: self.narrow_body(block.body, reads, narrowed),
            result: block.result,
        }
    }

    /// Whether a read of this input is worth narrowing: a record or array
    /// element outside the memories.
    fn narrowable(&self, input: u32, element: Type) -> bool {
        matches!(element, Type::Struct(_))
            && !self.memories.get(input as usize).copied().unwrap_or(true)
    }

    /// Whether a short-circuit branch body is cheap, pure, and infallible
    /// enough to evaluate eagerly ahead of a boolean `And`/`Or`.
    pub(super) fn is_cheap_short_circuit(&self, block: &Block) -> bool {
        block.body.len() <= 4
            && block.body.iter().all(|instruction| {
                !matches!(
                    instruction.op,
                    Op::If { .. }
                        | Op::Match { .. }
                        | Op::Loop { .. }
                        | Op::Each { .. }
                        | Op::Call(..)
                ) && !self.has_effects(&instruction.op)
                    && (self.cse_safe(&instruction.op)
                        || matches!(instruction.op, Op::Carried | Op::Index))
                    && !can_fail(instruction.ty, &instruction.op)
            })
    }

    /// The body with every short-circuit whose other side is free and
    /// cannot fail written as one operation (`a && b` evaluates `b` always).
    pub(super) fn folded(&self, body: Vec<Instruction>) -> Vec<Instruction> {
        let settled = |block: &Block| match (block.body.len(), block.body.first()) {
            (1, Some(instruction)) if instruction.id == block.result => match instruction.op {
                Op::Const(Value::Bool(value)) => Some(value),
                _ => None,
            },
            _ => None,
        };
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let then = self.folded_block(then);
                    let otherwise = self.folded_block(otherwise);
                    match (settled(&then), settled(&otherwise)) {
                        (Some(true), None) if self.is_cheap_short_circuit(&otherwise) => {
                            let result = otherwise.result;
                            out.extend(otherwise.body);
                            Op::Binary(BinaryOp::Or, condition, result)
                        }
                        (None, Some(false)) if self.is_cheap_short_circuit(&then) => {
                            let result = then.result;
                            out.extend(then.body);
                            Op::Binary(BinaryOp::And, condition, result)
                        }
                        _ => Op::If {
                            condition,
                            then,
                            otherwise,
                        },
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.folded_block(block)))
                        .collect(),
                    otherwise: self.folded_block(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => Op::Loop {
                    count,
                    bound,
                    init,
                    until: until.map(|block| self.folded_block(block)),
                    body: self.folded_block(body),
                },
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.folded_block(body),
                },
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn folded_block(&self, block: Block) -> Block {
        Block {
            body: self.folded(block.body),
            result: block.result,
        }
    }

    /// The body with each loop's invariant instructions (all operands from
    /// outside the loop) lifted before it. Only operations that cannot fail
    /// move, so a failing run reports the same failure.
    pub(super) fn hoisted(&self, body: Vec<Instruction>) -> Vec<Instruction> {
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => Op::If {
                    condition,
                    then: self.hoisted_block(then),
                    otherwise: self.hoisted_block(otherwise),
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.hoisted_block(block)))
                        .collect(),
                    otherwise: self.hoisted_block(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    // Innermost first, so lifted work can leave outer loops.
                    let inner = self.hoisted_block(body);
                    let extra = until.as_ref().map(|b| b.body.as_slice());
                    let kept = self.hoist_invariants(inner.body, extra, &mut out);
                    Op::Loop {
                        count,
                        bound,
                        init,
                        until: until.map(|block| self.hoisted_block(block)),
                        body: Block {
                            body: kept,
                            result: inner.result,
                        },
                    }
                }
                Op::Each { count, body } => {
                    // As a loop's: what is the same for every element is
                    // made once, before it.
                    let inner = self.hoisted_block(body);
                    let kept = self.hoist_invariants(inner.body, None, &mut out);
                    Op::Each {
                        count,
                        body: Block {
                            body: kept,
                            result: inner.result,
                        },
                    }
                }
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn hoist_invariants(
        &self,
        body: Vec<Instruction>,
        extra_within: Option<&[Instruction]>,
        out: &mut Vec<Instruction>,
    ) -> Vec<Instruction> {
        let mut kept = Vec::with_capacity(body.len());
        // The loop's values are inside it until lifted out.
        let mut within = defined(&body);
        if let Some(extra) = extra_within {
            within.extend(defined(extra));
        }
        for instruction in body {
            let liftable = !self.has_effects(&instruction.op)
                && self.cse_safe(&instruction.op)
                && !can_fail(instruction.ty, &instruction.op)
                && !matches!(
                    instruction.op,
                    Op::If { .. }
                        | Op::Match { .. }
                        | Op::Loop { .. }
                        | Op::Each { .. }
                        | Op::Call(..)
                )
                && !instruction
                    .op
                    .any_operand(|operand| within.contains(&operand.0));
            if liftable {
                within.remove(&instruction.id.0);
                out.push(instruction);
            } else {
                kept.push(instruction);
            }
        }
        kept
    }

    fn hoisted_block(&self, block: Block) -> Block {
        Block {
            body: self.hoisted(block.body),
            result: block.result,
        }
    }

    /// Whether an instruction must run for what it does, not for its value.
    pub(super) fn has_effects(&self, op: &Op) -> bool {
        match op {
            // An exchange is where every lane of a group meets: kept where
            // it is written, never moved into a branch or shared.
            Op::Put(..) | Op::Emit(_) | Op::Spend(_) | Op::Look | Op::Exchange(..) => true,
            Op::Call(callee, _) => self.writers.get(*callee as usize).copied().unwrap_or(false),
            other => other.any_block(|block| self.block_has_effects(block)),
        }
    }

    fn block_has_effects(&self, block: &Block) -> bool {
        block.body.iter().any(|i| self.has_effects(&i.op))
    }

    /// Whether two instances of an operation on the same operands give the
    /// same value: pure operations outside blocks, loop state and memories.
    pub(super) fn cse_safe(&self, op: &Op) -> bool {
        match op {
            Op::Put(..)
            | Op::Emit(_)
            | Op::Spend(_)
            | Op::Look
            | Op::Carried
            | Op::Index
            | Op::Exchange(..) => false,
            Op::If { .. }
            | Op::Match { .. }
            | Op::Loop { .. }
            | Op::Each { .. }
            | Op::Lanes { .. } => false,
            Op::Call(callee, _) => !self.writers.get(*callee as usize).copied().unwrap_or(false),
            Op::Sample(input)
            | Op::At(input, _)
            | Op::AtLinear(input, _)
            | Op::AtFiltered { input, .. }
            | Op::Part { input, .. } => {
                !self.memories.get(*input as usize).copied().unwrap_or(true)
            }
            _ => true,
        }
    }

    /// Drops unneeded instructions of a block, marking what the kept ones
    /// need; visited last to first, so a use precedes its definition.
    pub(super) fn sweep(&self, body: Vec<Instruction>, used: &mut IdSet) -> Vec<Instruction> {
        let mut kept: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body.into_iter().rev() {
            if !used.contains(instruction.id.0) && !self.has_effects(&instruction.op) {
                continue;
            }
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    used.insert(condition.0);
                    Op::If {
                        condition,
                        then: self.sweep_block(then, used),
                        otherwise: self.sweep_block(otherwise, used),
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    used.insert(scrutinee.0);
                    Op::Match {
                        scrutinee,
                        arms: arms
                            .into_iter()
                            .map(|(values, block)| (values, self.sweep_block(block, used)))
                            .collect(),
                        otherwise: self.sweep_block(otherwise, used),
                    }
                }
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    used.insert(init.0);
                    if let Some(bound) = bound {
                        used.insert(bound.0);
                    }
                    Op::Loop {
                        count,
                        bound,
                        init,
                        until: until.map(|block| self.sweep_block(block, used)),
                        body: self.sweep_block(body, used),
                    }
                }
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.sweep_block(body, used),
                },
                other => {
                    other.for_each_operand(|operand| used.insert(operand.0));
                    other
                }
            };
            kept.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        kept.reverse();
        kept
    }

    fn sweep_block(&self, block: Block, used: &mut IdSet) -> Block {
        used.insert(block.result.0);
        Block {
            body: self.sweep(block.body, used),
            result: block.result,
        }
    }

    /// Replaces `Op::Part` reads whose parent immutable `Op::At`/`Op::Sample`
    /// or prefix `Op::Part` survived `sweep` in a dominating scope with direct
    /// `Op::Extract` projections from that live value, eliminating redundant
    /// global memory reads without ever reviving dead wide loads.
    pub(super) fn reuse_live_loads(&self, body: &mut [Instruction]) {
        type LoadKey = (u32, Option<ValueId>, Vec<Step>);
        struct State<'a> {
            structs: &'a [StructDef],
            memories: &'a [bool],
            live: HashMap<LoadKey, (ValueId, Type)>,
            trail: Vec<LoadKey>,
        }
        impl State<'_> {
            fn is_immutable(&self, input: u32) -> bool {
                !self.memories.get(input as usize).copied().unwrap_or(true)
            }

            fn record(&mut self, key: LoadKey, val: (ValueId, Type)) {
                if !self.live.contains_key(&key) {
                    self.live.insert(key.clone(), val);
                    self.trail.push(key);
                }
            }

            fn walk(&mut self, body: &mut [Instruction]) {
                let mark = self.trail.len();
                for instruction in body.iter_mut() {
                    match &instruction.op {
                        Op::At(input, at) if self.is_immutable(*input) => {
                            self.record(
                                (*input, Some(*at), Vec::new()),
                                (instruction.id, instruction.ty),
                            );
                        }
                        Op::Sample(input) if self.is_immutable(*input) => {
                            self.record(
                                (*input, None, Vec::new()),
                                (instruction.id, instruction.ty),
                            );
                        }
                        Op::Part { input, at, path } if self.is_immutable(*input) => {
                            let input = *input;
                            let at = *at;
                            let mut replaced = None;
                            if crate::words(self.structs, instruction.ty) < BIG_ARG_WORDS
                                && let Some((Step::Field(k), prefix)) = path.split_last()
                            {
                                let parent_key = (input, at, prefix.to_vec());
                                if let Some(&(parent_id, parent_ty)) = self.live.get(&parent_key)
                                    && extract_field_ty(self.structs, parent_ty, *k)
                                        == Some(instruction.ty)
                                {
                                    replaced = Some(Op::Extract(parent_id, *k));
                                }
                            }
                            let key = (input, at, path.clone());
                            if let Some(op) = replaced {
                                instruction.op = op;
                            }
                            self.record(key, (instruction.id, instruction.ty));
                        }
                        _ => {}
                    }
                    instruction
                        .op
                        .for_each_block_mut(|block| self.walk(&mut block.body));
                }
                for key in self.trail.drain(mark..) {
                    self.live.remove(&key);
                }
            }
        }
        let mut state = State {
            structs: self.structs,
            memories: self.memories,
            live: HashMap::new(),
            trail: Vec::new(),
        };
        state.walk(body);
    }
}

/// Every value id a body defines, nested blocks counted.
fn defined(body: &[Instruction]) -> HashSet<u32> {
    let mut ids = HashSet::new();
    fn walk(body: &[Instruction], ids: &mut HashSet<u32>) {
        for instruction in body {
            ids.insert(instruction.id.0);
            instruction
                .op
                .for_each_block(|block| walk(&block.body, ids));
        }
    }
    walk(body, &mut ids);
    ids
}

/// Result type of `Op::Extract(source, k)` for a struct, matrix, or vector.
fn extract_field_ty(structs: &[StructDef], source: Type, k: u32) -> Option<Type> {
    if let Type::Struct(index) = source {
        structs
            .get(index as usize)?
            .fields
            .get(k as usize)
            .map(|f| f.ty)
    } else if let (Some(order), Some(column)) = (source.order(), source.column()) {
        (k < u32::from(order)).then_some(column)
    } else {
        let (count, lane) = source.lanes()?;
        (k < u32::from(count)).then_some(lane)
    }
}
