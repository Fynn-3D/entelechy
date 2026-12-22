//! Straight-line multi-call outlining for WGSL compute shaders.
//!
//! Shader compilers targeting non-call-stack IRs such as DXIL (Windows DX12 and
//! Chrome/Edge WebGPU Dawn) inline every WGSL helper call into `main()`. When a
//! heavy shader calls the same helper repeatedly in straight-line code (e.g.
//! 4-tap finite-difference normals, 4-octave FBM, or 4/6-tap SDF gradients),
//! nested call DAGs explode exponentially in DXIL instruction count and trigger
//! quadratic/cubic compile-time blowups.
//!
//! For modules whose flattened call-tree size exceeds [`OUTLINE_MODULE_MIN`],
//! this pass groups multiple straight-line calls to the same pure helper into
//! an [`OPAQUE_ONE`]-bounded loop with a single call site, preserving exact
//! evaluation order, failure order, and register-friendly `switch` dispatch.

use std::collections::{HashMap, HashSet};

use super::*;

/// Minimum flattened call-tree instructions before a module activates WGSL
/// multi-call outlining; small shaders keep direct calls with zero overhead.
const OUTLINE_MODULE_MIN: u64 = 2_000;
/// Minimum flattened instruction size of a callee eligible for batching.
const OUTLINE_FN_MIN: u64 = 60;
/// Minimum total expanded instructions across a batch (`calls * expanded[fn]`).
const OUTLINE_BATCH_MIN: u64 = 240;
/// Maximum calls grouped into one switch-dispatched loop.
const OUTLINE_MAX_CALLS: usize = 32;
/// Maximum argument count of an outlined callee.
const OUTLINE_MAX_ARGS: usize = 12;
/// Maximum combined scalar words of arguments + return value of an outlined
/// callee so temporaries stay in registers without wide struct copies.
const OUTLINE_MAX_WORDS: usize = 32;
/// Maximum intervening instructions scanned between consecutive calls to the
/// same callee.
const OUTLINE_MAX_GAP: usize = 64;

/// Per-module eligibility metadata for WGSL multi-call outlining.
pub(crate) struct OutlineInfo {
    enabled: bool,
    expanded: Vec<u64>,
    eligible: Vec<bool>,
}

impl OutlineInfo {
    /// Computes outlining eligibility once per emitted module.
    pub(crate) fn compute(module: &Module) -> Self {
        let n = module.functions.len();
        if n == 0 || entelechy_ir::flattened_instructions(module) < OUTLINE_MODULE_MIN {
            return Self {
                enabled: false,
                expanded: Vec::new(),
                eligible: Vec::new(),
            };
        }
        let expanded = entelechy_ir::expanded_function_sizes(module);
        let mut pure = vec![false; n];
        for (f, func) in module.functions.iter().enumerate() {
            pure[f] = entelechy_ir::tile_fn_radius(&func.name).is_none()
                && body_is_pure_non_barrier(&func.body, &pure);
        }
        let mut eligible = vec![false; n];
        for (f, func) in module.functions.iter().enumerate() {
            if !pure[f]
                || func.results.len() != 1
                || func.args.len() > OUTLINE_MAX_ARGS
                || expanded[f] < OUTLINE_FN_MIN
            {
                continue;
            }
            let arg_words: usize = func.args.iter().map(|&ty| type_words(module, ty)).sum();
            let ret_words = type_words(module, func.result_type());
            if arg_words.saturating_add(ret_words) <= OUTLINE_MAX_WORDS {
                eligible[f] = true;
            }
        }
        let any = eligible.iter().any(|&ok| ok);
        Self {
            enabled: any,
            expanded,
            eligible,
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn is_eligible(&self, callee: u32) -> bool {
        self.enabled && self.eligible.get(callee as usize).copied().unwrap_or(false)
    }

    fn expanded_of(&self, callee: u32) -> u64 {
        self.expanded.get(callee as usize).copied().unwrap_or(0)
    }
}

/// One validated straight-line batch of `>= 2` calls to the same helper
/// function, covering `instructions[start..=end]`.
pub(crate) struct CallBatch {
    pub(crate) callee: u32,
    pub(crate) ret_ty: Type,
    pub(crate) end: usize,
    /// Non-failing independent instructions hoisted before the batch loop.
    pub(crate) hoisted: Vec<usize>,
    /// Per-call `(result_id, args, private_setup_indices)` in program order.
    pub(crate) calls: Vec<(ValueId, Vec<ValueId>, Vec<usize>)>,
    /// Non-failing post-processing instructions deferred right after the loop.
    pub(crate) deferred: Vec<usize>,
}

/// Counts total references to every `ValueId` across `function` (including
/// nested blocks, `block.result`, control-flow headers, and `function.results`).
pub(crate) fn count_function_uses(function: &Function) -> HashMap<u32, usize> {
    fn walk(body: &[Instruction], uses: &mut HashMap<u32, usize>) {
        for inst in body {
            inst.op
                .for_each_operand(|id| *uses.entry(id.0).or_default() += 1);
            match &inst.op {
                Op::If { condition, .. } => {
                    *uses.entry(condition.0).or_default() += 1;
                }
                Op::Match { scrutinee, .. } => {
                    *uses.entry(scrutinee.0).or_default() += 1;
                }
                Op::Loop { bound, init, .. } => {
                    if let Some(bound) = bound {
                        *uses.entry(bound.0).or_default() += 1;
                    }
                    *uses.entry(init.0).or_default() += 1;
                }
                _ => {}
            }
            inst.op.for_each_block(|block| {
                walk(&block.body, uses);
                *uses.entry(block.result.0).or_default() += 1;
            });
        }
    }
    let mut uses = HashMap::new();
    walk(&function.body, &mut uses);
    for result in &function.results {
        *uses.entry(result.0).or_default() += 1;
    }
    uses
}

/// Attempts to form a sound multi-call batch starting at `instructions[start]`.
pub(crate) fn find_batch(
    instructions: &[Instruction],
    start: usize,
    info: &OutlineInfo,
    total_uses: &HashMap<u32, usize>,
) -> Option<CallBatch> {
    let first = instructions.get(start)?;
    let Op::Call(callee, first_args) = &first.op else {
        return None;
    };
    let callee = *callee;
    if !info.is_eligible(callee) {
        return None;
    }

    let mut calls: Vec<(ValueId, Vec<ValueId>, Vec<usize>)> =
        vec![(first.id, first_args.clone(), Vec::new())];
    let mut hoisted: Vec<usize> = Vec::new();
    let mut deferred: Vec<usize> = Vec::new();
    let mut post_ids: HashSet<u32> = HashSet::new();
    post_ids.insert(first.id.0);
    let mut last_call = start;

    while calls.len() < OUTLINE_MAX_CALLS {
        // Look ahead for the next call to `callee` across flat pure ops.
        let mut next_call = None;
        let limit = (last_call + 1 + OUTLINE_MAX_GAP).min(instructions.len());
        for (idx, inst) in instructions
            .iter()
            .enumerate()
            .take(limit)
            .skip(last_call + 1)
        {
            match &inst.op {
                Op::Call(c, _) if *c == callee => {
                    next_call = Some(idx);
                    break;
                }
                op if is_flat_gap_op(op) => {}
                _ => break,
            }
        }
        let Some(next_idx) = next_call else {
            break;
        };
        let Op::Call(_, next_args) = &instructions[next_idx].op else {
            unreachable!("matched Op::Call above");
        };

        // Pass 1 (forward): separate instructions in `last_call + 1 .. next_idx`
        // that depend on earlier call results / deferred values from those
        // independent of them.
        let mut gap_post: Vec<usize> = Vec::new();
        let mut gap_post_ids: HashSet<u32> = HashSet::new();
        let mut gap_indep: Vec<usize> = Vec::new();
        let mut gap_indep_ids: HashSet<u32> = HashSet::new();
        let mut abort = false;

        for (idx, inst) in instructions
            .iter()
            .enumerate()
            .take(next_idx)
            .skip(last_call + 1)
        {
            let depends_post = inst.op.any_operand(|op_id| {
                post_ids.contains(&op_id.0) || gap_post_ids.contains(&op_id.0)
            });
            if depends_post {
                if fails(&inst.op, inst.ty) {
                    abort = true;
                    break;
                }
                gap_post.push(idx);
                gap_post_ids.insert(inst.id.0);
            } else {
                gap_indep.push(idx);
                gap_indep_ids.insert(inst.id.0);
            }
        }
        if abort {
            break;
        }
        if next_args
            .iter()
            .any(|arg| post_ids.contains(&arg.0) || gap_post_ids.contains(&arg.0))
        {
            break;
        }

        // Pass 2 (backward over `gap_indep`): instructions private to this
        // call's setup stay inside `case j:`; instructions that escape (or are
        // required by an escaping instruction) hoist before the loop if
        // non-failing, otherwise abort extending the batch.
        let mut setup_uses: HashMap<u32, usize> = HashMap::new();
        for arg in next_args {
            if gap_indep_ids.contains(&arg.0) {
                *setup_uses.entry(arg.0).or_default() += 1;
            }
        }
        let mut must_hoist: HashSet<u32> = HashSet::new();
        let mut gap_setup_rev: Vec<usize> = Vec::new();
        let mut gap_hoisted_rev: Vec<usize> = Vec::new();

        for &idx in gap_indep.iter().rev() {
            let inst = &instructions[idx];
            let total = total_uses.get(&inst.id.0).copied().unwrap_or(0);
            let local = setup_uses.get(&inst.id.0).copied().unwrap_or(0);
            if local < total || local == 0 || must_hoist.contains(&inst.id.0) {
                if fails(&inst.op, inst.ty) {
                    abort = true;
                    break;
                }
                gap_hoisted_rev.push(idx);
                inst.op.for_each_operand(|op_id| {
                    if gap_indep_ids.contains(&op_id.0) {
                        must_hoist.insert(op_id.0);
                    }
                });
            } else {
                gap_setup_rev.push(idx);
                inst.op.for_each_operand(|op_id| {
                    if gap_indep_ids.contains(&op_id.0) {
                        *setup_uses.entry(op_id.0).or_default() += 1;
                    }
                });
            }
        }
        if abort {
            break;
        }

        gap_hoisted_rev.reverse();
        gap_setup_rev.reverse();
        hoisted.extend(gap_hoisted_rev);
        deferred.extend(gap_post);
        post_ids.extend(gap_post_ids);
        let next_id = instructions[next_idx].id;
        post_ids.insert(next_id.0);
        calls.push((next_id, next_args.clone(), gap_setup_rev));
        last_call = next_idx;
    }

    let count = calls.len();
    if count < 2 || (count as u64).saturating_mul(info.expanded_of(callee)) < OUTLINE_BATCH_MIN {
        return None;
    }

    Some(CallBatch {
        callee,
        ret_ty: first.ty,
        end: last_call,
        hoisted,
        calls,
        deferred,
    })
}

fn body_is_pure_non_barrier(body: &[Instruction], pure: &[bool]) -> bool {
    body.iter().all(|inst| match &inst.op {
        Op::Put(..)
        | Op::Emit(_)
        | Op::Exchange(..)
        | Op::Meet(_)
        | Op::Lanes { .. }
        | Op::Look
        | Op::Spend(_) => false,
        Op::Call(callee, _) => pure.get(*callee as usize).copied().unwrap_or(false),
        op => !op.any_block(|b| !body_is_pure_non_barrier(&b.body, pure)),
    })
}

fn is_flat_gap_op(op: &Op) -> bool {
    !matches!(
        op,
        Op::If { .. }
            | Op::Match { .. }
            | Op::Loop { .. }
            | Op::Each { .. }
            | Op::Call(..)
            | Op::Put(..)
            | Op::Emit(_)
            | Op::Exchange(..)
            | Op::Meet(_)
            | Op::Lanes { .. }
            | Op::Look
            | Op::Spend(_)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use entelechy_ir::{BinaryOp, Block, Function, Instruction, Op, Scalar, Type, Value, ValueId};

    #[test]
    fn count_function_uses_counts_if_match_and_loop_headers_and_hoists_from_batch() {
        let f32_ty = Type::Scalar(Scalar::Float);
        let i32_ty = Type::Scalar(Scalar::Int);
        let bool_ty = Type::Scalar(Scalar::Bool);
        let zero_f = ValueId(0);
        let one_f = ValueId(1);
        let call0 = ValueId(2);
        // Interleaved values between batched calls used only in control-flow headers:
        let cond_val = ValueId(3);
        let scr_val = ValueId(4);
        let bound_val = ValueId(5);
        let init_val = ValueId(6);
        let arg1 = ValueId(7);
        let call1 = ValueId(8);
        let if_res = ValueId(9);
        let match_res = ValueId(10);
        let loop_res = ValueId(11);
        let sum = ValueId(12);

        let body = vec![
            Instruction {
                id: zero_f,
                ty: f32_ty,
                op: Op::Const(Value::Float(0.0)),
            },
            Instruction {
                id: one_f,
                ty: f32_ty,
                op: Op::Const(Value::Float(1.0)),
            },
            Instruction {
                id: call0,
                ty: f32_ty,
                op: Op::Call(0, vec![zero_f]),
            },
            Instruction {
                id: cond_val,
                ty: bool_ty,
                op: Op::Binary(BinaryOp::Less, zero_f, one_f),
            },
            Instruction {
                id: scr_val,
                ty: i32_ty,
                op: Op::Const(Value::Int(1)),
            },
            Instruction {
                id: bound_val,
                ty: i32_ty,
                op: Op::Const(Value::Int(2)),
            },
            Instruction {
                id: init_val,
                ty: f32_ty,
                op: Op::Binary(BinaryOp::Add, zero_f, one_f),
            },
            // Private setup for call1 only.
            Instruction {
                id: arg1,
                ty: f32_ty,
                op: Op::Binary(BinaryOp::Add, one_f, one_f),
            },
            Instruction {
                id: call1,
                ty: f32_ty,
                op: Op::Call(0, vec![arg1]),
            },
            Instruction {
                id: if_res,
                ty: f32_ty,
                op: Op::If {
                    condition: cond_val,
                    then: Block {
                        body: vec![],
                        result: call0,
                    },
                    otherwise: Block {
                        body: vec![],
                        result: call1,
                    },
                },
            },
            Instruction {
                id: match_res,
                ty: f32_ty,
                op: Op::Match {
                    scrutinee: scr_val,
                    arms: vec![(
                        vec![1],
                        Block {
                            body: vec![],
                            result: if_res,
                        },
                    )],
                    otherwise: Block {
                        body: vec![],
                        result: zero_f,
                    },
                },
            },
            Instruction {
                id: loop_res,
                ty: f32_ty,
                op: Op::Loop {
                    count: 4,
                    bound: Some(bound_val),
                    init: init_val,
                    until: None,
                    body: Block {
                        body: vec![],
                        result: match_res,
                    },
                },
            },
            Instruction {
                id: sum,
                ty: f32_ty,
                op: Op::Binary(BinaryOp::Add, loop_res, call1),
            },
        ];
        let func = Function {
            name: "main".into(),
            args: vec![],
            body,
            results: vec![sum],
            bindings: vec![],
        };
        let uses = count_function_uses(&func);
        assert_eq!(uses.get(&cond_val.0), Some(&1));
        assert_eq!(uses.get(&scr_val.0), Some(&1));
        assert_eq!(uses.get(&bound_val.0), Some(&1));
        assert_eq!(uses.get(&init_val.0), Some(&1));
        assert_eq!(uses.get(&arg1.0), Some(&1));

        let info = OutlineInfo {
            enabled: true,
            expanded: vec![200],
            eligible: vec![true],
        };
        let batch = find_batch(&func.body, 2, &info, &uses).expect("should form 2-call batch");
        let hoisted_ids: HashSet<u32> = batch.hoisted.iter().map(|&i| func.body[i].id.0).collect();
        let setup_ids: HashSet<u32> = batch.calls[1]
            .2
            .iter()
            .map(|&i| func.body[i].id.0)
            .collect();
        assert!(hoisted_ids.contains(&cond_val.0), "If condition must hoist");
        assert!(
            hoisted_ids.contains(&scr_val.0),
            "Match scrutinee must hoist"
        );
        assert!(hoisted_ids.contains(&bound_val.0), "Loop bound must hoist");
        assert!(hoisted_ids.contains(&init_val.0), "Loop init must hoist");
        assert!(
            setup_ids.contains(&arg1.0),
            "call-private arg setup stays inside switch case"
        );
        assert!(
            !setup_ids.contains(&cond_val.0)
                && !setup_ids.contains(&scr_val.0)
                && !setup_ids.contains(&bound_val.0)
                && !setup_ids.contains(&init_val.0),
            "escaping control-flow headers must never enter switch case scope"
        );
    }
}
