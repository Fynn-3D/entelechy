//! Reverse-mode SSA differentiation over structured Entelechy IR blocks,
//! supporting branches (`If`/`Match`), array builders (`Each`), three-tier
//! adaptive loops (zero-tape additive, small array tape, and two-level
//! `sqrt(N)` checkpointing), and exact bilinear/trilinear `AtLinear` adjoints.

use std::collections::{BTreeSet, HashMap};

use entelechy_abi::{Scalar, Shape, Type};

use crate::{
    BinaryOp, Block, Field, Instruction, Intrinsic, Op, Param, Port, Step, UnaryOp, ValueId,
    elements_of, part_at,
};

use super::AdjointError;
use super::AdjointTarget;
use super::builder::{IrBuilder, is_diff};

/// Maximum iteration count for Tier-2 direct array taping before automatically
/// upgrading to Tier-3 two-level `sqrt(N)` checkpointing.
const DIRECT_TAPE_MAX_COUNT: u32 = 32;
/// Maximum total scalar words in a Tier-2 direct array tape.
const DIRECT_TAPE_MAX_WORDS: usize = 256;

/// What outer-scope gradient quantities a nested block (`If`, `Match`, `Loop`,
/// `Each`) can contribute to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum GradSlot {
    /// Cotangent of an outer-scope forward SSA value (`fwd_id`).
    Value(u32),
    /// Cotangent of the target `Op::Param`.
    Param,
    /// Cotangent of the target `Op::Sample` (in `PointwiseMap` mode).
    Sample,
    /// Cotangent of the enclosing loop's `Op::Carried` state.
    Carried,
}

/// Forward-pass metadata captured for an `Op::Loop` so the reverse pass can
/// invert it cleanly.
#[derive(Clone, Debug)]
pub(crate) enum LoopTape {
    /// Tier 1: pure additive accumulation `Carried +/- delta(index)` where
    /// `delta` does not depend on `Carried` (`O(1)` register memory).
    Additive {
        ran: Option<ValueId>,
        delta_id: ValueId,
        subtract: bool,
    },
    /// Tier 2: direct fixed-size array tape `[State; count]`.
    Direct {
        tape: ValueId,
        ran: ValueId,
        state_ty: Type,
    },
    /// Tier 3: two-level Griewank `sqrt(N)` checkpoint array `[State; num_ckpts]`.
    Checkpointed {
        ckpts: ValueId,
        ran: ValueId,
        stride: u32,
        num_ckpts: u32,
        state_ty: Type,
    },
}

/// Substitutions active while replaying a forward block.
#[derive(Clone, Default)]
pub(crate) struct ReplaySubst {
    /// Forward `ValueId` -> already-live `ValueId` in the synthesized IR.
    pub values: HashMap<u32, ValueId>,
    /// Replacement for `Op::Carried` at the current loop depth (`None` keeps `Op::Carried`).
    pub carried: Option<ValueId>,
    /// Replacement for `Op::Index` at the current loop depth (`None` keeps `Op::Index`).
    pub index: Option<ValueId>,
}

/// Result of differentiating one block in reverse order.
pub(crate) struct BlockAdjoints {
    /// Accumulated cotangents for outer-scope forward `ValueId`s (and local ids).
    pub values: HashMap<u32, ValueId>,
    /// Accumulated cotangent for the target `Op::Param` (if any).
    pub param: Option<ValueId>,
    /// Accumulated cotangent for the target `Op::Sample` in `PointwiseMap` mode.
    pub sample: Option<ValueId>,
    /// Accumulated cotangent for `Op::Carried` inside the current loop body.
    pub carried: Option<ValueId>,
}

impl BlockAdjoints {
    pub(crate) fn empty() -> Self {
        Self {
            values: HashMap::new(),
            param: None,
            sample: None,
            carried: None,
        }
    }

    fn accum_value(
        &mut self,
        b: &mut IrBuilder,
        out: &mut Vec<Instruction>,
        fwd_id: u32,
        delta: ValueId,
    ) {
        let ty = b.ty(delta);
        if !is_diff(&b.structs, ty) {
            return;
        }
        match self.values.get(&fwd_id).copied() {
            None => {
                self.values.insert(fwd_id, delta);
            }
            Some(prev) => {
                let sum = b.add(out, ty, prev, delta);
                self.values.insert(fwd_id, sum);
            }
        }
    }

    fn accum_param(&mut self, b: &mut IrBuilder, out: &mut Vec<Instruction>, delta: ValueId) {
        let ty = b.ty(delta);
        if !is_diff(&b.structs, ty) {
            return;
        }
        self.param = Some(match self.param {
            None => delta,
            Some(prev) => b.add(out, ty, prev, delta),
        });
    }

    fn accum_sample(&mut self, b: &mut IrBuilder, out: &mut Vec<Instruction>, delta: ValueId) {
        let ty = b.ty(delta);
        if !is_diff(&b.structs, ty) {
            return;
        }
        self.sample = Some(match self.sample {
            None => delta,
            Some(prev) => b.add(out, ty, prev, delta),
        });
    }

    fn accum_carried(&mut self, b: &mut IrBuilder, out: &mut Vec<Instruction>, delta: ValueId) {
        let ty = b.ty(delta);
        if !is_diff(&b.structs, ty) {
            return;
        }
        self.carried = Some(match self.carried {
            None => delta,
            Some(prev) => b.add(out, ty, prev, delta),
        });
    }
}

/// Reverse-mode differentiator context for one forward module and one target.
pub(crate) struct RevEnv<'a> {
    pub b: &'a mut IrBuilder,
    /// Original forward inputs (before any input index shifting).
    pub fwd_inputs: &'a [Port],
    /// Original forward parameters.
    pub fwd_params: &'a [Param],
    /// Offset added to forward input indices inside the synthesized VJP module.
    pub input_shift: u32,
    /// Target being differentiated.
    pub target: AdjointTarget,
    /// When differentiating a randomly-read input in `FixedPointScatter` mode,
    /// the `(Int, IVec4)` pair struct type used by `Op::Emit`.
    pub scatter_pair_ty: Option<Type>,
    /// Differentiable float-word count per element of `target` (when input).
    pub target_float_words: u32,
    /// Types of every forward instruction in the flattened entry (`fwd_id -> Type`).
    pub fwd_types: HashMap<u32, Type>,
    /// Forward instruction ids reachable backward from entry outputs without
    /// crossing `Intrinsic::StopGrad`; loops outside this set skip tape
    /// recording completely (unlocking zero-tape implicit differentiation!).
    pub grad_active: std::collections::HashSet<u32>,
}

/// `(live_map, loop_tapes)` returned by [`RevEnv::replay_instructions`].
pub(crate) type ReplayOutput = (HashMap<u32, ValueId>, HashMap<u32, LoopTape>);

impl<'a> RevEnv<'a> {
    /// Collects `fwd_id -> Type` across all instructions in `body` (recursively).
    pub(crate) fn index_types(body: &[Instruction], out: &mut HashMap<u32, Type>) {
        for inst in body {
            out.insert(inst.id.0, inst.ty);
            inst.op
                .for_each_block(|blk| Self::index_types(&blk.body, out));
        }
    }

    /// Computes all forward `ValueId`s reachable backward from `entry.results`
    /// without crossing `Intrinsic::StopGrad`.
    pub(crate) fn compute_grad_active(entry: &crate::Function) -> std::collections::HashSet<u32> {
        fn index_defs<'b>(body: &'b [Instruction], out: &mut HashMap<u32, &'b Instruction>) {
            for inst in body {
                out.insert(inst.id.0, inst);
                inst.op.for_each_block(|blk| index_defs(&blk.body, out));
            }
        }
        let mut defs: HashMap<u32, &Instruction> = HashMap::new();
        index_defs(&entry.body, &mut defs);

        let mut active = std::collections::HashSet::new();
        let mut stack: Vec<u32> = entry.results.iter().map(|v| v.0).collect();
        while let Some(id) = stack.pop() {
            if !active.insert(id) {
                continue;
            }
            let Some(inst) = defs.get(&id) else {
                continue;
            };
            if matches!(inst.op, Op::Intrinsic(Intrinsic::StopGrad, _)) {
                continue;
            }
            inst.op.for_each_operand(|v| stack.push(v.0));
            match &inst.op {
                Op::Loop { init, body, .. } => {
                    stack.push(init.0);
                    stack.push(body.result.0);
                }
                Op::If {
                    then, otherwise, ..
                } => {
                    stack.push(then.result.0);
                    stack.push(otherwise.result.0);
                }
                Op::Match {
                    arms, otherwise, ..
                } => {
                    for (_, blk) in arms {
                        stack.push(blk.result.0);
                    }
                    stack.push(otherwise.result.0);
                }
                Op::Each { body, .. } => stack.push(body.result.0),
                _ => {}
            }
        }
        active
    }

    /// Replays a forward instruction slice into `out`, returning:
    /// - `live`: mapping from forward `ValueId` to live `ValueId` in `out`
    /// - `loop_tapes`: recorded forward loop metadata keyed by loop `fwd_id`
    pub(crate) fn replay_instructions(
        &mut self,
        fwd_body: &[Instruction],
        subst: &ReplaySubst,
        out: &mut Vec<Instruction>,
    ) -> Result<ReplayOutput, AdjointError> {
        let mut live = subst.values.clone();
        let mut tapes = HashMap::new();
        for inst in fwd_body {
            let live_id = self.replay_inst(inst, subst, &mut live, &mut tapes, out)?;
            live.insert(inst.id.0, live_id);
        }
        Ok((live, tapes))
    }

    fn replay_inst(
        &mut self,
        inst: &Instruction,
        subst: &ReplaySubst,
        live: &mut HashMap<u32, ValueId>,
        tapes: &mut HashMap<u32, LoopTape>,
        out: &mut Vec<Instruction>,
    ) -> Result<ValueId, AdjointError> {
        let map = |id: ValueId, live: &HashMap<u32, ValueId>| -> ValueId {
            live.get(&id.0).copied().unwrap_or(id)
        };
        let shift = self.input_shift;
        match &inst.op {
            Op::Carried => {
                if let Some(c) = subst.carried {
                    return Ok(c);
                }
                Ok(self.b.push(out, inst.ty, Op::Carried))
            }
            Op::Index => {
                if let Some(i) = subst.index {
                    return Ok(i);
                }
                Ok(self.b.push(out, inst.ty, Op::Index))
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let cond = map(*condition, live);
                let mut then_out = Vec::new();
                let then_subst = ReplaySubst {
                    values: live.clone(),
                    carried: subst.carried,
                    index: subst.index,
                };
                let (then_live, _) =
                    self.replay_instructions(&then.body, &then_subst, &mut then_out)?;
                let then_res = map(then.result, &then_live);

                let mut else_out = Vec::new();
                let (else_live, _) =
                    self.replay_instructions(&otherwise.body, &then_subst, &mut else_out)?;
                let else_res = map(otherwise.result, &else_live);

                Ok(self.b.push(
                    out,
                    inst.ty,
                    Op::If {
                        condition: cond,
                        then: Block {
                            body: then_out,
                            result: then_res,
                        },
                        otherwise: Block {
                            body: else_out,
                            result: else_res,
                        },
                    },
                ))
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let scr = map(*scrutinee, live);
                let arm_subst = ReplaySubst {
                    values: live.clone(),
                    carried: subst.carried,
                    index: subst.index,
                };
                let mut rev_arms = Vec::with_capacity(arms.len());
                for (vals, blk) in arms {
                    let mut arm_out = Vec::new();
                    let (arm_live, _) =
                        self.replay_instructions(&blk.body, &arm_subst, &mut arm_out)?;
                    let arm_res = map(blk.result, &arm_live);
                    rev_arms.push((
                        vals.clone(),
                        Block {
                            body: arm_out,
                            result: arm_res,
                        },
                    ));
                }
                let mut else_out = Vec::new();
                let (else_live, _) =
                    self.replay_instructions(&otherwise.body, &arm_subst, &mut else_out)?;
                let else_res = map(otherwise.result, &else_live);
                Ok(self.b.push(
                    out,
                    inst.ty,
                    Op::Match {
                        scrutinee: scr,
                        arms: rev_arms,
                        otherwise: Block {
                            body: else_out,
                            result: else_res,
                        },
                    },
                ))
            }
            Op::Each { count, body } => {
                let mut each_out = Vec::new();
                let each_subst = ReplaySubst {
                    values: live.clone(),
                    carried: subst.carried,
                    index: None,
                };
                let (each_live, _) =
                    self.replay_instructions(&body.body, &each_subst, &mut each_out)?;
                let each_res = map(body.result, &each_live);
                Ok(self.b.push(
                    out,
                    inst.ty,
                    Op::Each {
                        count: *count,
                        body: Block {
                            body: each_out,
                            result: each_res,
                        },
                    },
                ))
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => self.replay_loop(
                inst.id.0,
                inst.ty,
                *count,
                *bound,
                *init,
                until.as_ref(),
                body,
                live,
                tapes,
                out,
            ),
            Op::Sample(i) => Ok(self.b.push(out, inst.ty, Op::Sample(*i + shift))),
            Op::At(i, a) => {
                let a = map(*a, live);
                Ok(self.b.push(out, inst.ty, Op::At(*i + shift, a)))
            }
            Op::AtLinear(i, a) => {
                let a = map(*a, live);
                Ok(self.b.push(out, inst.ty, Op::AtLinear(*i + shift, a)))
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                let at = map(*at, live);
                let lod = lod.map(|l| map(l, live));
                let grad = grad.map(|(dx, dy)| (map(dx, live), map(dy, live)));
                Ok(self.b.push(
                    out,
                    inst.ty,
                    Op::AtFiltered {
                        input: *input + shift,
                        at,
                        repeat: *repeat,
                        lod,
                        grad,
                    },
                ))
            }
            Op::Part { input, at, path } => {
                let at = at.map(|a| map(a, live));
                let path = path
                    .iter()
                    .map(|s| match s {
                        Step::Field(k) => Step::Field(*k),
                        Step::Index(v) => Step::Index(map(*v, live)),
                    })
                    .collect();
                Ok(self.b.push(
                    out,
                    inst.ty,
                    Op::Part {
                        input: *input + shift,
                        at,
                        path,
                    },
                ))
            }
            Op::Count(i) => Ok(self.b.push(out, inst.ty, Op::Count(*i + shift))),
            Op::Size(i) => Ok(self.b.push(out, inst.ty, Op::Size(*i + shift))),
            Op::Call(_, _) => Err(AdjointError::new(
                "internal error: Op::Call was not flattened before adjoint pass",
            )),
            Op::Put(..) | Op::Emit(_) | Op::Exchange(..) | Op::Lanes { .. } | Op::Meet(_) => {
                Err(AdjointError::new(format!(
                    "adjoint does not yet support stateful or workgroup op `{:?}`",
                    inst.op
                )))
            }
            other => {
                let mut cloned = other.clone();
                remap_simple_op(&mut cloned, &|id| map(id, live));
                Ok(self.b.push(out, inst.ty, cloned))
            }
        }
    }

    /// Replays a forward `Op::Loop`, automatically selecting Tier 1 (zero-tape
    /// additive), Tier 2 (direct fixed array tape), or Tier 3 (`sqrt(N)`
    /// checkpointing) when the loop can carry gradients.
    #[allow(clippy::too_many_arguments)]
    fn replay_loop(
        &mut self,
        fwd_id: u32,
        state_ty: Type,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        until: Option<&Block>,
        body: &Block,
        live: &HashMap<u32, ValueId>,
        tapes: &mut HashMap<u32, LoopTape>,
        out: &mut Vec<Instruction>,
    ) -> Result<ValueId, AdjointError> {
        let map = |id: ValueId| live.get(&id.0).copied().unwrap_or(id);
        let init_live = map(init);
        let bound_live = bound.map(map);

        // If the loop state is non-differentiable or isolated behind
        // `stop_grad`, replay verbatim with zero tape or reverse loop!
        let need_diff = is_diff(&self.b.structs, state_ty) && self.grad_active.contains(&fwd_id);

        // Tier 1: pure additive accumulation `Carried +/- delta` with no `until`
        // and no other uses of `Carried`.
        if need_diff
            && until.is_none()
            && let Some((delta_id, subtract)) = detect_additive_loop(body)
        {
            let mut body_out = Vec::new();
            let body_subst = ReplaySubst {
                values: live.clone(),
                carried: None,
                index: None,
            };
            let (body_live, _) =
                self.replay_instructions(&body.body, &body_subst, &mut body_out)?;
            let body_res = body_live
                .get(&body.result.0)
                .copied()
                .unwrap_or(body.result);
            let res = self.b.push(
                out,
                state_ty,
                Op::Loop {
                    count,
                    bound: bound_live,
                    init: init_live,
                    until: None,
                    body: Block {
                        body: body_out,
                        result: body_res,
                    },
                },
            );
            let ran = bound_live.map(|b_val| {
                let zero_i = self.b.i32(out, 0);
                let max_i = self.b.i32(out, count as i32);
                self.b
                    .intr(out, Intrinsic::Clamp, vec![b_val, zero_i, max_i])
            });
            tapes.insert(
                fwd_id,
                LoopTape::Additive {
                    ran,
                    delta_id,
                    subtract,
                },
            );
            return Ok(res);
        }

        if !need_diff {
            // Replay verbatim (non-differentiable loop).
            let mut until_out = None;
            if let Some(u) = until {
                let mut u_body = Vec::new();
                let u_subst = ReplaySubst {
                    values: live.clone(),
                    carried: None,
                    index: None,
                };
                let (u_live, _) = self.replay_instructions(&u.body, &u_subst, &mut u_body)?;
                let u_res = u_live.get(&u.result.0).copied().unwrap_or(u.result);
                until_out = Some(Block {
                    body: u_body,
                    result: u_res,
                });
            }
            let mut body_out = Vec::new();
            let b_subst = ReplaySubst {
                values: live.clone(),
                carried: None,
                index: None,
            };
            let (b_live, _) = self.replay_instructions(&body.body, &b_subst, &mut body_out)?;
            let b_res = b_live.get(&body.result.0).copied().unwrap_or(body.result);
            return Ok(self.b.push(
                out,
                state_ty,
                Op::Loop {
                    count,
                    bound: bound_live,
                    init: init_live,
                    until: until_out,
                    body: Block {
                        body: body_out,
                        result: b_res,
                    },
                },
            ));
        }

        // Choose Tier 2 (direct fixed array tape) vs Tier 3 (two-level sqrt(N) checkpoints).
        let state_words = self.b.value_words(state_ty);
        let use_direct = count <= DIRECT_TAPE_MAX_COUNT
            && (count as usize).saturating_mul(state_words) <= DIRECT_TAPE_MAX_WORDS;

        let (slots, stride) = if use_direct {
            (count.max(1), 1u32)
        } else {
            let stride = ((count as f64).sqrt().ceil() as u32).max(2);
            let num_ckpts = count.div_ceil(stride).max(1);
            (num_ckpts, stride)
        };

        let arr_ty = self.b.intern_array(state_ty, slots);
        let carry_ty = self.b.intern_record(
            if use_direct {
                "__grad_tape_carry"
            } else {
                "__grad_ckpt_carry"
            },
            vec![
                Field {
                    name: "state".to_owned(),
                    ty: state_ty,
                },
                Field {
                    name: "tape".to_owned(),
                    ty: arr_ty,
                },
                Field {
                    name: "ran".to_owned(),
                    ty: Type::Int,
                },
            ],
        );

        let init_tape = self.b.zero(out, arr_ty);
        let init_ran = self.b.i32(out, 0);
        let init_carry = self.b.push(
            out,
            carry_ty,
            Op::Construct(vec![init_live, init_tape, init_ran]),
        );

        // Optional `until` block: unpack `state` from carried struct.
        let until_block = if let Some(u) = until {
            let mut u_body = Vec::new();
            let c_struct = self.b.push(&mut u_body, carry_ty, Op::Carried);
            let c_state = self.b.push(&mut u_body, state_ty, Op::Extract(c_struct, 0));
            let u_subst = ReplaySubst {
                values: live.clone(),
                carried: Some(c_state),
                index: None,
            };
            let (u_live, _) = self.replay_instructions(&u.body, &u_subst, &mut u_body)?;
            let u_res = u_live.get(&u.result.0).copied().unwrap_or(u.result);
            Some(Block {
                body: u_body,
                result: u_res,
            })
        } else {
            None
        };

        // Instrumented body: record pre-step `state` into tape/checkpoints, run
        // forward step, increment `ran`.
        let mut b_body = Vec::new();
        let c_struct = self.b.push(&mut b_body, carry_ty, Op::Carried);
        let cur_state = self.b.push(&mut b_body, state_ty, Op::Extract(c_struct, 0));
        let cur_tape = self.b.push(&mut b_body, arr_ty, Op::Extract(c_struct, 1));
        let cur_ran = self
            .b
            .push(&mut b_body, Type::Int, Op::Extract(c_struct, 2));
        let cur_idx = self.b.push(&mut b_body, Type::Int, Op::Index);

        let next_tape = if use_direct {
            self.write_array_slot(
                &mut b_body,
                arr_ty,
                state_ty,
                slots,
                cur_tape,
                cur_idx,
                cur_state,
            )
        } else {
            let stride_i = self.b.i32(&mut b_body, stride as i32);
            let rem = self.b.bin(&mut b_body, BinaryOp::Rem, cur_idx, stride_i);
            let zero_i = self.b.i32(&mut b_body, 0);
            let is_ckpt = self.b.bin(&mut b_body, BinaryOp::Equal, rem, zero_i);
            let mut then_b = Vec::new();
            let slot_idx = self.b.bin(&mut then_b, BinaryOp::Div, cur_idx, stride_i);
            let written = self.write_array_slot(
                &mut then_b,
                arr_ty,
                state_ty,
                slots,
                cur_tape,
                slot_idx,
                cur_state,
            );
            self.b.push(
                &mut b_body,
                arr_ty,
                Op::If {
                    condition: is_ckpt,
                    then: Block {
                        body: then_b,
                        result: written,
                    },
                    otherwise: Block {
                        body: Vec::new(),
                        result: cur_tape,
                    },
                },
            )
        };

        let body_subst = ReplaySubst {
            values: live.clone(),
            carried: Some(cur_state),
            index: Some(cur_idx),
        };
        let (b_live, _) = self.replay_instructions(&body.body, &body_subst, &mut b_body)?;
        let next_state = b_live.get(&body.result.0).copied().unwrap_or(body.result);
        let one_i = self.b.i32(&mut b_body, 1);
        let next_ran = self.b.bin(&mut b_body, BinaryOp::Add, cur_ran, one_i);
        let next_carry = self.b.push(
            &mut b_body,
            carry_ty,
            Op::Construct(vec![next_state, next_tape, next_ran]),
        );

        let loop_res = self.b.push(
            out,
            carry_ty,
            Op::Loop {
                count,
                bound: bound_live,
                init: init_carry,
                until: until_block,
                body: Block {
                    body: b_body,
                    result: next_carry,
                },
            },
        );
        let final_state = self.b.push(out, state_ty, Op::Extract(loop_res, 0));
        let final_tape = self.b.push(out, arr_ty, Op::Extract(loop_res, 1));
        let final_ran = self.b.push(out, Type::Int, Op::Extract(loop_res, 2));

        tapes.insert(
            fwd_id,
            if use_direct {
                LoopTape::Direct {
                    tape: final_tape,
                    ran: final_ran,
                    state_ty,
                }
            } else {
                LoopTape::Checkpointed {
                    ckpts: final_tape,
                    ran: final_ran,
                    stride,
                    num_ckpts: slots,
                    state_ty,
                }
            },
        );
        Ok(final_state)
    }

    /// Pure SSA array update `arr[slot] = val` via `Op::Each`.
    #[allow(clippy::too_many_arguments)]
    fn write_array_slot(
        &mut self,
        out: &mut Vec<Instruction>,
        arr_ty: Type,
        elem_ty: Type,
        count: u32,
        arr: ValueId,
        slot: ValueId,
        val: ValueId,
    ) -> ValueId {
        let mut each_body = Vec::new();
        let k = self.b.push(&mut each_body, Type::Int, Op::Index);
        let eq = self.b.bin(&mut each_body, BinaryOp::Equal, k, slot);
        let old = self.b.push(&mut each_body, elem_ty, Op::Subscript(arr, k));
        let pick = self.b.select(&mut each_body, eq, val, old);
        self.b.push(
            out,
            arr_ty,
            Op::Each {
                count,
                body: Block {
                    body: each_body,
                    result: pick,
                },
            },
        )
    }

    /// Differentiates `fwd_body` in reverse order, starting from `seed`
    /// cotangents, using primal `live` values, loop `tapes`, and the active
    /// `carried`/`index` substitutions from the enclosing loop (if any).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diff_instructions(
        &mut self,
        fwd_body: &[Instruction],
        mut adj: BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        tapes: &HashMap<u32, LoopTape>,
        enclosing_carried: Option<(ValueId, Type)>,
        enclosing_index: Option<ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<BlockAdjoints, AdjointError> {
        for inst in fwd_body.iter().rev() {
            let Some(dy) = adj.values.get(&inst.id.0).copied() else {
                continue;
            };
            if !is_diff(&self.b.structs, inst.ty) {
                continue;
            }
            self.diff_inst(
                inst,
                dy,
                &mut adj,
                live,
                tapes,
                enclosing_carried,
                enclosing_index,
                out,
            )?;
        }
        Ok(adj)
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_inst(
        &mut self,
        inst: &Instruction,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        tapes: &HashMap<u32, LoopTape>,
        enclosing_carried: Option<(ValueId, Type)>,
        enclosing_index: Option<ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<(), AdjointError> {
        let val = |id: ValueId| live[&id.0];
        let y_live = live[&inst.id.0];

        match &inst.op {
            Op::Const(_)
            | Op::Index
            | Op::Coord
            | Op::Domain
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Pointer
            | Op::PointerDown
            | Op::Button(_)
            | Op::Wheel
            | Op::Pads
            | Op::Stick(_)
            | Op::Window
            | Op::Scale
            | Op::Key(_)
            | Op::Typed(_)
            | Op::Element
            | Op::Lane
            | Op::Count(_)
            | Op::Size(_)
            | Op::Spend(_)
            | Op::Look => {}

            Op::Carried => {
                adj.accum_carried(self.b, out, dy);
            }

            Op::Param(p_idx) => {
                if self.target == AdjointTarget::Param(*p_idx) {
                    adj.accum_param(self.b, out, dy);
                }
            }

            Op::Arg(_) => {
                return Err(AdjointError::new(
                    "internal error: Op::Arg in entry during adjoint pass",
                ));
            }

            Op::Unary(UnaryOp::Neg, a) => {
                let da = self.b.neg(out, self.b.ty(dy), dy);
                adj.accum_value(self.b, out, a.0, da);
            }
            Op::Unary(UnaryOp::Not, _) => {}

            Op::Binary(op, a, b_id) => {
                self.diff_binary(*op, *a, *b_id, dy, adj, live, out);
            }

            Op::Construct(parts) => {
                self.diff_construct(inst.ty, parts, dy, adj, out);
            }

            Op::Extract(src, slot) => {
                let src_ty = self.fwd_types[&src.0];
                if is_diff(&self.b.structs, src_ty) {
                    let oh = self.b.one_hot_extract(out, src_ty, *slot, dy);
                    adj.accum_value(self.b, out, src.0, oh);
                }
            }

            Op::Subscript(arr, idx) => {
                let arr_ty = self.fwd_types[&arr.0];
                if is_diff(&self.b.structs, arr_ty) {
                    let oh = self.b.one_hot_subscript(out, arr_ty, val(*idx), dy);
                    adj.accum_value(self.b, out, arr.0, oh);
                }
            }

            Op::Intrinsic(intr, args) => {
                self.diff_intrinsic(*intr, args, y_live, dy, adj, live, out);
            }

            Op::If {
                condition,
                then,
                otherwise,
            } => {
                self.diff_if(
                    val(*condition),
                    then,
                    otherwise,
                    dy,
                    adj,
                    live,
                    enclosing_carried,
                    enclosing_index,
                    out,
                )?;
            }

            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.diff_match(
                    val(*scrutinee),
                    arms,
                    otherwise,
                    dy,
                    adj,
                    live,
                    enclosing_carried,
                    enclosing_index,
                    out,
                )?;
            }

            Op::Each { count, body } => {
                self.diff_each(*count, body, dy, adj, live, enclosing_carried, out)?;
            }

            Op::Loop {
                count, init, body, ..
            } => {
                let tape = tapes.get(&inst.id.0).cloned().ok_or_else(|| {
                    AdjointError::new("missing loop tape for differentiable loop")
                })?;
                self.diff_loop(*count, *init, body, tape, dy, adj, live, out)?;
            }

            Op::Sample(in_idx) => {
                if self.target == AdjointTarget::Input(*in_idx) {
                    if let Some(pair_ty) = self.scatter_pair_ty {
                        let elem = self.b.push(out, Type::Int, Op::Element);
                        let slot = self.elem_base_slot(out, elem);
                        self.b.emit_value_fixed_point(out, slot, dy, pair_ty);
                    } else {
                        adj.accum_sample(self.b, out, dy);
                    }
                }
            }

            Op::At(in_idx, addr) => {
                if self.target == AdjointTarget::Input(*in_idx)
                    && let Some(pair_ty) = self.scatter_pair_ty
                {
                    let shape = self.fwd_inputs[*in_idx as usize].shape();
                    let elem_idx = self.b.clamp_linear_address(
                        out,
                        *in_idx + self.input_shift,
                        shape,
                        val(*addr),
                    );
                    let slot = self.elem_base_slot(out, elem_idx);
                    self.b.emit_value_fixed_point(out, slot, dy, pair_ty);
                }
            }

            Op::AtLinear(in_idx, pos) => {
                self.diff_at_linear(*in_idx, *pos, dy, adj, live, out);
            }

            Op::Part { input, at, path } => {
                if self.target == AdjointTarget::Input(*input) {
                    let root_ty = self.fwd_inputs[*input as usize].element();
                    if let Some(pair_ty) = self.scatter_pair_ty {
                        let elem_idx = match at {
                            None => self.b.push(out, Type::Int, Op::Element),
                            Some(addr) => {
                                let shape = self.fwd_inputs[*input as usize].shape();
                                self.b.clamp_linear_address(
                                    out,
                                    *input + self.input_shift,
                                    shape,
                                    val(*addr),
                                )
                            }
                        };
                        let base = self.elem_base_slot(out, elem_idx);
                        let (sub_off, _) = self.b.part_float_offset(out, root_ty, path, &val);
                        let slot = self.b.bin(out, BinaryOp::Add, base, sub_off);
                        self.b.emit_value_fixed_point(out, slot, dy, pair_ty);
                    } else {
                        // PointwiseMap mode (`at` is None): lift `dy` through `path` into `root_ty`.
                        let lifted = self.lift_part_grad(out, root_ty, path, dy, &val);
                        adj.accum_sample(self.b, out, lifted);
                    }
                }
            }

            Op::AtFiltered { .. } => {
                return Err(AdjointError::new(
                    "adjoint does not yet support hardware-filtered texture sampling (`at_filtered`)",
                ));
            }

            Op::Call(..)
            | Op::Put(..)
            | Op::Emit(_)
            | Op::Exchange(..)
            | Op::Lanes { .. }
            | Op::Meet(_) => {
                return Err(AdjointError::new(format!(
                    "adjoint does not support op `{:?}`",
                    inst.op
                )));
            }
        }
        Ok(())
    }

    fn elem_base_slot(&mut self, out: &mut Vec<Instruction>, elem_idx: ValueId) -> ValueId {
        if self.target_float_words <= 1 {
            elem_idx
        } else {
            let stride = self.b.i32(out, self.target_float_words as i32);
            self.b.bin(out, BinaryOp::Mul, elem_idx, stride)
        }
    }

    /// Lifts a leaf gradient `dy` back up a `Part` path to a full `root_ty`
    /// one-hot tangent value.
    fn lift_part_grad(
        &mut self,
        out: &mut Vec<Instruction>,
        root_ty: Type,
        path: &[Step],
        dy: ValueId,
        val: &impl Fn(ValueId) -> ValueId,
    ) -> ValueId {
        // Compute container types at each step forward, then wrap backward.
        let mut containers = Vec::with_capacity(path.len());
        let mut cur_ty = root_ty;
        for step in path {
            containers.push(cur_ty);
            cur_ty = match step {
                Step::Field(k) => {
                    part_at(&self.b.structs, cur_ty, *k as usize)
                        .expect("valid field step")
                        .1
                }
                Step::Index(_) => {
                    elements_of(&self.b.structs, cur_ty)
                        .expect("valid index step")
                        .0
                }
            };
        }
        let mut cur_grad = dy;
        for (container_ty, step) in containers.into_iter().zip(path.iter()).rev() {
            cur_grad = match step {
                Step::Field(k) => self.b.one_hot_extract(out, container_ty, *k, cur_grad),
                Step::Index(idx) => {
                    self.b
                        .one_hot_subscript(out, container_ty, val(*idx), cur_grad)
                }
            };
        }
        cur_grad
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_binary(
        &mut self,
        op: BinaryOp,
        a: ValueId,
        b_id: ValueId,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) {
        let a_live = live[&a.0];
        let b_live = live[&b_id.0];
        let a_ty = self.b.ty(a_live);
        let b_ty = self.b.ty(b_live);
        match op {
            BinaryOp::Add => {
                let da = self.b.reduce_to_type(out, dy, a_ty);
                let db = self.b.reduce_to_type(out, dy, b_ty);
                adj.accum_value(self.b, out, a.0, da);
                adj.accum_value(self.b, out, b_id.0, db);
            }
            BinaryOp::Sub => {
                let da = self.b.reduce_to_type(out, dy, a_ty);
                let neg_dy = self.b.neg(out, self.b.ty(dy), dy);
                let db = self.b.reduce_to_type(out, neg_dy, b_ty);
                adj.accum_value(self.b, out, a.0, da);
                adj.accum_value(self.b, out, b_id.0, db);
            }
            BinaryOp::Mul => {
                // Handle Matrix * Scalar and Scalar * Matrix specially since
                // `Matrix * Matrix` is not a direct binary op in IR.
                if matches!(a_ty, Type::Matrix(_, _)) && matches!(b_ty, Type::Scalar(_)) {
                    let da = self.b.bin(out, BinaryOp::Mul, dy, b_live);
                    let db = self.b.matrix_inner_product(out, dy, a_live);
                    adj.accum_value(self.b, out, a.0, da);
                    adj.accum_value(self.b, out, b_id.0, db);
                } else if matches!(a_ty, Type::Scalar(_)) && matches!(b_ty, Type::Matrix(_, _)) {
                    let da = self.b.matrix_inner_product(out, dy, b_live);
                    let db = self.b.bin(out, BinaryOp::Mul, dy, a_live);
                    adj.accum_value(self.b, out, a.0, da);
                    adj.accum_value(self.b, out, b_id.0, db);
                } else {
                    let raw_a = self.b.bin(out, BinaryOp::Mul, dy, b_live);
                    let raw_b = self.b.bin(out, BinaryOp::Mul, dy, a_live);
                    let da = self.b.reduce_to_type(out, raw_a, a_ty);
                    let db = self.b.reduce_to_type(out, raw_b, b_ty);
                    adj.accum_value(self.b, out, a.0, da);
                    adj.accum_value(self.b, out, b_id.0, db);
                }
            }
            BinaryOp::Div => {
                let raw_a = self.b.bin(out, BinaryOp::Div, dy, b_live);
                let da = self.b.reduce_to_type(out, raw_a, a_ty);
                let num = self.b.bin(out, BinaryOp::Mul, dy, a_live);
                let neg_num = self.b.neg(out, self.b.ty(num), num);
                let b2 = self.b.bin(out, BinaryOp::Mul, b_live, b_live);
                let raw_b = self.b.bin(out, BinaryOp::Div, neg_num, b2);
                let db = self.b.reduce_to_type(out, raw_b, b_ty);
                adj.accum_value(self.b, out, a.0, da);
                adj.accum_value(self.b, out, b_id.0, db);
            }
            BinaryOp::Rem => {
                // a % b = a - trunc(a / b) * b
                let da = self.b.reduce_to_type(out, dy, a_ty);
                let q = self.b.bin(out, BinaryOp::Div, a_live, b_live);
                let q_tr = self.b.intr(out, Intrinsic::Trunc, vec![q]);
                let raw_b = self.b.bin(out, BinaryOp::Mul, dy, q_tr);
                let neg_b = self.b.neg(out, self.b.ty(raw_b), raw_b);
                let db = self.b.reduce_to_type(out, neg_b, b_ty);
                adj.accum_value(self.b, out, a.0, da);
                adj.accum_value(self.b, out, b_id.0, db);
            }
            _ => {}
        }
    }

    fn diff_construct(
        &mut self,
        res_ty: Type,
        parts: &[ValueId],
        dy: ValueId,
        adj: &mut BlockAdjoints,
        out: &mut Vec<Instruction>,
    ) {
        match res_ty {
            Type::Struct(_) => {
                for (k, &part) in parts.iter().enumerate() {
                    let p_ty = self.fwd_types[&part.0];
                    if is_diff(&self.b.structs, p_ty) {
                        let dp = self.b.push(out, p_ty, Op::Extract(dy, k as u32));
                        adj.accum_value(self.b, out, part.0, dp);
                    }
                }
            }
            Type::Vector(s, _) => {
                let scalar_ty = Type::Scalar(s);
                let mut lane_off = 0u32;
                for &part in parts {
                    let p_ty = self.fwd_types[&part.0];
                    match p_ty {
                        Type::Scalar(_) => {
                            let dp = self.b.push(out, scalar_ty, Op::Extract(dy, lane_off));
                            adj.accum_value(self.b, out, part.0, dp);
                            lane_off += 1;
                        }
                        Type::Vector(_, n) => {
                            let mut sub = Vec::with_capacity(usize::from(n));
                            for k in 0..u32::from(n) {
                                sub.push(self.b.push(
                                    out,
                                    scalar_ty,
                                    Op::Extract(dy, lane_off + k),
                                ));
                            }
                            let dp = self.b.push(out, p_ty, Op::Construct(sub));
                            adj.accum_value(self.b, out, part.0, dp);
                            lane_off += u32::from(n);
                        }
                        _ => {}
                    }
                }
            }
            Type::Matrix(s, n) => {
                let scalar_ty = Type::Scalar(s);
                let col_ty = Type::Vector(s, n);
                if parts.len() == usize::from(n) {
                    for (col, &part) in parts.iter().enumerate() {
                        let dp = self.b.push(out, col_ty, Op::Extract(dy, col as u32));
                        adj.accum_value(self.b, out, part.0, dp);
                    }
                } else {
                    // Column-major scalar construction of MatN.
                    for (idx, &part) in parts.iter().enumerate() {
                        let col = (idx / usize::from(n)) as u32;
                        let row = (idx % usize::from(n)) as u32;
                        let c = self.b.push(out, col_ty, Op::Extract(dy, col));
                        let dp = self.b.push(out, scalar_ty, Op::Extract(c, row));
                        adj.accum_value(self.b, out, part.0, dp);
                    }
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_intrinsic(
        &mut self,
        intr: Intrinsic,
        args: &[ValueId],
        y_live: ValueId,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) {
        let a = |i: usize| live[&args[i].0];
        let ty = self.b.ty(dy);
        let scalar_ty = ty.scalar().unwrap_or(ty);

        match intr {
            Intrinsic::Sin => {
                let c = self.b.intr(out, Intrinsic::Cos, vec![a(0)]);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, c);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Cos => {
                let s = self.b.intr(out, Intrinsic::Sin, vec![a(0)]);
                let ns = self.b.neg(out, ty, s);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, ns);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Tan => {
                let c = self.b.intr(out, Intrinsic::Cos, vec![a(0)]);
                let c2 = self.b.bin(out, BinaryOp::Mul, c, c);
                let dx = self.b.bin(out, BinaryOp::Div, dy, c2);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Asin => {
                let x = a(0);
                let dx = self.b.map_lanes(out, ty, &[x, dy], |b, out, st, xs| {
                    let one = b.float_like(out, st, 1.0);
                    let eps = b.float_like(out, st, 1e-12);
                    let x2 = b.bin(out, BinaryOp::Mul, xs[0], xs[0]);
                    let inner = b.bin(out, BinaryOp::Sub, one, x2);
                    let safe = b.intr(out, Intrinsic::Max, vec![inner, eps]);
                    let denom = b.intr(out, Intrinsic::Sqrt, vec![safe]);
                    b.bin(out, BinaryOp::Div, xs[1], denom)
                });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Acos => {
                let x = a(0);
                let dx = self.b.map_lanes(out, ty, &[x, dy], |b, out, st, xs| {
                    let one = b.float_like(out, st, 1.0);
                    let eps = b.float_like(out, st, 1e-12);
                    let x2 = b.bin(out, BinaryOp::Mul, xs[0], xs[0]);
                    let inner = b.bin(out, BinaryOp::Sub, one, x2);
                    let safe = b.intr(out, Intrinsic::Max, vec![inner, eps]);
                    let denom = b.intr(out, Intrinsic::Sqrt, vec![safe]);
                    let q = b.bin(out, BinaryOp::Div, xs[1], denom);
                    b.neg(out, st, q)
                });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Atan => {
                let x = a(0);
                let one = self.b.float_like(out, scalar_ty, 1.0);
                let x2 = self.b.bin(out, BinaryOp::Mul, x, x);
                let denom = self.b.bin(out, BinaryOp::Add, one, x2);
                let dx = self.b.bin(out, BinaryOp::Div, dy, denom);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Atan2 => {
                // atan2(y, x): d/dy = x / (x^2 + y^2), d/dx = -y / (x^2 + y^2)
                let yy = a(0);
                let xx = a(1);
                let d_y = self.b.map_lanes(out, ty, &[yy, xx, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let y2 = b.bin(out, BinaryOp::Mul, xs[0], xs[0]);
                    let x2 = b.bin(out, BinaryOp::Mul, xs[1], xs[1]);
                    let r2 = b.bin(out, BinaryOp::Add, x2, y2);
                    let ok = b.bin(out, BinaryOp::Greater, r2, zero);
                    let num = b.bin(out, BinaryOp::Mul, xs[2], xs[1]);
                    let one = b.float_like(out, st, 1.0);
                    let safe_r2 = b.select(out, ok, r2, one);
                    let q = b.bin(out, BinaryOp::Div, num, safe_r2);
                    b.select(out, ok, q, zero)
                });
                let d_x = self.b.map_lanes(out, ty, &[yy, xx, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let y2 = b.bin(out, BinaryOp::Mul, xs[0], xs[0]);
                    let x2 = b.bin(out, BinaryOp::Mul, xs[1], xs[1]);
                    let r2 = b.bin(out, BinaryOp::Add, x2, y2);
                    let ok = b.bin(out, BinaryOp::Greater, r2, zero);
                    let num = b.bin(out, BinaryOp::Mul, xs[2], xs[0]);
                    let neg_num = b.neg(out, st, num);
                    let one = b.float_like(out, st, 1.0);
                    let safe_r2 = b.select(out, ok, r2, one);
                    let q = b.bin(out, BinaryOp::Div, neg_num, safe_r2);
                    b.select(out, ok, q, zero)
                });
                adj.accum_value(self.b, out, args[0].0, d_y);
                adj.accum_value(self.b, out, args[1].0, d_x);
            }
            Intrinsic::Exp => {
                let dx = self.b.bin(out, BinaryOp::Mul, dy, y_live);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Exp2 => {
                let ln2 = self.b.float_like(out, scalar_ty, std::f64::consts::LN_2);
                let s = self.b.bin(out, BinaryOp::Mul, y_live, ln2);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, s);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Log => {
                let x = a(0);
                let dx = self.b.map_lanes(out, ty, &[x, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let one = b.float_like(out, st, 1.0);
                    let ok = b.bin(out, BinaryOp::Greater, xs[0], zero);
                    let safe = b.select(out, ok, xs[0], one);
                    let q = b.bin(out, BinaryOp::Div, xs[1], safe);
                    b.select(out, ok, q, zero)
                });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Log2 => {
                let x = a(0);
                let dx = self.b.map_lanes(out, ty, &[x, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let one = b.float_like(out, st, 1.0);
                    let ln2 = b.float_like(out, st, std::f64::consts::LN_2);
                    let ok = b.bin(out, BinaryOp::Greater, xs[0], zero);
                    let safe = b.select(out, ok, xs[0], one);
                    let denom = b.bin(out, BinaryOp::Mul, safe, ln2);
                    let q = b.bin(out, BinaryOp::Div, xs[1], denom);
                    b.select(out, ok, q, zero)
                });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Sqrt => {
                // Safe subgradient at x == 0 -> 0.0 (avoids NaN/Inf on length(0)).
                let x = a(0);
                let dx = self
                    .b
                    .map_lanes(out, ty, &[x, y_live, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let half = b.float_like(out, st, 0.5);
                        let one = b.float_like(out, st, 1.0);
                        let ok = b.bin(out, BinaryOp::Greater, xs[0], zero);
                        let safe_y = b.select(out, ok, xs[1], one);
                        let num = b.bin(out, BinaryOp::Mul, xs[2], half);
                        let q = b.bin(out, BinaryOp::Div, num, safe_y);
                        b.select(out, ok, q, zero)
                    });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Abs => {
                let x = a(0);
                let dx = self.b.map_lanes(out, ty, &[x, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let pos = b.bin(out, BinaryOp::Greater, xs[0], zero);
                    let neg = b.bin(out, BinaryOp::Less, xs[0], zero);
                    let neg_dy = b.neg(out, st, xs[1]);
                    let non_pos = b.select(out, neg, neg_dy, zero);
                    b.select(out, pos, xs[1], non_pos)
                });
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Sinh => {
                let c = self.b.intr(out, Intrinsic::Cosh, vec![a(0)]);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, c);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Cosh => {
                let s = self.b.intr(out, Intrinsic::Sinh, vec![a(0)]);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, s);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Tanh => {
                let one = self.b.float_like(out, scalar_ty, 1.0);
                let y2 = self.b.bin(out, BinaryOp::Mul, y_live, y_live);
                let deriv = self.b.bin(out, BinaryOp::Sub, one, y2);
                let dx = self.b.bin(out, BinaryOp::Mul, dy, deriv);
                adj.accum_value(self.b, out, args[0].0, dx);
            }
            Intrinsic::Pow => {
                let base = a(0);
                let exp = a(1);
                let base_ty = self.b.ty(base);
                let exp_ty = self.b.ty(exp);
                let raw_da =
                    self.b
                        .map_lanes(out, ty, &[base, exp, y_live, dy], |b, out, st, xs| {
                            let zero = b.float_like(out, st, 0.0);
                            let one = b.float_like(out, st, 1.0);
                            let nonzero = b.bin(out, BinaryOp::NotEqual, xs[0], zero);
                            let safe_base = b.select(out, nonzero, xs[0], one);
                            let bm1 = b.bin(out, BinaryOp::Sub, xs[1], one);
                            let p = b.intr(out, Intrinsic::Pow, vec![safe_base, bm1]);
                            let bp = b.bin(out, BinaryOp::Mul, xs[1], p);
                            let full = b.bin(out, BinaryOp::Mul, xs[3], bp);
                            let is_one = b.bin(out, BinaryOp::Equal, xs[1], one);
                            let at_zero = b.select(out, is_one, xs[3], zero);
                            b.select(out, nonzero, full, at_zero)
                        });
                let raw_db = self
                    .b
                    .map_lanes(out, ty, &[base, y_live, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let one = b.float_like(out, st, 1.0);
                        let pos = b.bin(out, BinaryOp::Greater, xs[0], zero);
                        let safe_base = b.select(out, pos, xs[0], one);
                        let lg = b.intr(out, Intrinsic::Log, vec![safe_base]);
                        let ylg = b.bin(out, BinaryOp::Mul, xs[1], lg);
                        let full = b.bin(out, BinaryOp::Mul, xs[2], ylg);
                        b.select(out, pos, full, zero)
                    });
                let da = self.b.reduce_to_type(out, raw_da, base_ty);
                let db = self.b.reduce_to_type(out, raw_db, exp_ty);
                adj.accum_value(self.b, out, args[0].0, da);
                adj.accum_value(self.b, out, args[1].0, db);
            }
            Intrinsic::Fma => {
                let da = self.b.bin(out, BinaryOp::Mul, dy, a(1));
                let db = self.b.bin(out, BinaryOp::Mul, dy, a(0));
                adj.accum_value(self.b, out, args[0].0, da);
                adj.accum_value(self.b, out, args[1].0, db);
                adj.accum_value(self.b, out, args[2].0, dy);
            }
            Intrinsic::Min | Intrinsic::Max => {
                let x0 = a(0);
                let x1 = a(1);
                let x1_ty = self.b.ty(x1);
                let cmp = if intr == Intrinsic::Min {
                    BinaryOp::LessEqual
                } else {
                    BinaryOp::GreaterEqual
                };
                let raw_d0 = self.b.map_lanes(out, ty, &[x0, x1, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let take = b.bin(out, cmp, xs[0], xs[1]);
                    b.select(out, take, xs[2], zero)
                });
                let raw_d1 = self.b.map_lanes(out, ty, &[x0, x1, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let take = b.bin(out, cmp, xs[0], xs[1]);
                    b.select(out, take, zero, xs[2])
                });
                let d1 = self.b.reduce_to_type(out, raw_d1, x1_ty);
                adj.accum_value(self.b, out, args[0].0, raw_d0);
                adj.accum_value(self.b, out, args[1].0, d1);
            }
            Intrinsic::Clamp => {
                let x = a(0);
                let lo = a(1);
                let hi = a(2);
                let lo_ty = self.b.ty(lo);
                let hi_ty = self.b.ty(hi);
                let dx = self
                    .b
                    .map_lanes(out, ty, &[x, lo, hi, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let below = b.bin(out, BinaryOp::Less, xs[0], xs[1]);
                        let above = b.bin(out, BinaryOp::Greater, xs[0], xs[2]);
                        let clamped = b.bin(out, BinaryOp::Or, below, above);
                        b.select(out, clamped, zero, xs[3])
                    });
                let raw_dlo = self.b.map_lanes(out, ty, &[x, lo, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let below = b.bin(out, BinaryOp::Less, xs[0], xs[1]);
                    b.select(out, below, xs[2], zero)
                });
                let raw_dhi = self.b.map_lanes(out, ty, &[x, hi, dy], |b, out, st, xs| {
                    let zero = b.float_like(out, st, 0.0);
                    let above = b.bin(out, BinaryOp::Greater, xs[0], xs[1]);
                    b.select(out, above, xs[2], zero)
                });
                let dlo = self.b.reduce_to_type(out, raw_dlo, lo_ty);
                let dhi = self.b.reduce_to_type(out, raw_dhi, hi_ty);
                adj.accum_value(self.b, out, args[0].0, dx);
                adj.accum_value(self.b, out, args[1].0, dlo);
                adj.accum_value(self.b, out, args[2].0, dhi);
            }
            Intrinsic::Mix => {
                let x0 = a(0);
                let x1 = a(1);
                let t = a(2);
                let t_ty = self.b.ty(t);
                let one = self.b.float_like(out, scalar_ty, 1.0);
                let one_minus_t = self.b.bin(out, BinaryOp::Sub, one, t);
                let d0 = self.b.bin(out, BinaryOp::Mul, dy, one_minus_t);
                let d1 = self.b.bin(out, BinaryOp::Mul, dy, t);
                let diff = self.b.bin(out, BinaryOp::Sub, x1, x0);
                let raw_dt = self.b.bin(out, BinaryOp::Mul, dy, diff);
                let dt = self.b.reduce_to_type(out, raw_dt, t_ty);
                adj.accum_value(self.b, out, args[0].0, d0);
                adj.accum_value(self.b, out, args[1].0, d1);
                adj.accum_value(self.b, out, args[2].0, dt);
            }
            Intrinsic::Smoothstep => {
                let lo = a(0);
                let hi = a(1);
                let x = a(2);
                let lo_ty = self.b.ty(lo);
                let hi_ty = self.b.ty(hi);
                let raw_dx = self
                    .b
                    .map_lanes(out, ty, &[lo, hi, x, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let one = b.float_like(out, st, 1.0);
                        let six = b.float_like(out, st, 6.0);
                        let span = b.bin(out, BinaryOp::Sub, xs[1], xs[0]);
                        let gt_lo = b.bin(out, BinaryOp::Greater, xs[2], xs[0]);
                        let lt_hi = b.bin(out, BinaryOp::Less, xs[2], xs[1]);
                        let span_ok = b.bin(out, BinaryOp::Greater, span, zero);
                        let active = b.bin(out, BinaryOp::And, gt_lo, lt_hi);
                        let active = b.bin(out, BinaryOp::And, active, span_ok);
                        let safe_span = b.select(out, active, span, one);
                        let num = b.bin(out, BinaryOp::Sub, xs[2], xs[0]);
                        let t_raw = b.bin(out, BinaryOp::Div, num, safe_span);
                        let t = b.intr(out, Intrinsic::Clamp, vec![t_raw, zero, one]);
                        let omt = b.bin(out, BinaryOp::Sub, one, t);
                        let ds = b.bin(out, BinaryOp::Mul, six, t);
                        let ds = b.bin(out, BinaryOp::Mul, ds, omt);
                        let d_over_span = b.bin(out, BinaryOp::Div, ds, safe_span);
                        let res = b.bin(out, BinaryOp::Mul, xs[3], d_over_span);
                        b.select(out, active, res, zero)
                    });
                let raw_dlo = self
                    .b
                    .map_lanes(out, ty, &[lo, hi, x, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let one = b.float_like(out, st, 1.0);
                        let six = b.float_like(out, st, 6.0);
                        let span = b.bin(out, BinaryOp::Sub, xs[1], xs[0]);
                        let gt_lo = b.bin(out, BinaryOp::Greater, xs[2], xs[0]);
                        let lt_hi = b.bin(out, BinaryOp::Less, xs[2], xs[1]);
                        let span_ok = b.bin(out, BinaryOp::Greater, span, zero);
                        let active = b.bin(out, BinaryOp::And, gt_lo, lt_hi);
                        let active = b.bin(out, BinaryOp::And, active, span_ok);
                        let safe_span = b.select(out, active, span, one);
                        let num = b.bin(out, BinaryOp::Sub, xs[2], xs[0]);
                        let t_raw = b.bin(out, BinaryOp::Div, num, safe_span);
                        let t = b.intr(out, Intrinsic::Clamp, vec![t_raw, zero, one]);
                        let omt = b.bin(out, BinaryOp::Sub, one, t);
                        let ds = b.bin(out, BinaryOp::Mul, six, t);
                        let ds = b.bin(out, BinaryOp::Mul, ds, omt);
                        let x_minus_hi = b.bin(out, BinaryOp::Sub, xs[2], xs[1]);
                        let span2 = b.bin(out, BinaryOp::Mul, safe_span, safe_span);
                        let factor = b.bin(out, BinaryOp::Div, x_minus_hi, span2);
                        let prod = b.bin(out, BinaryOp::Mul, ds, factor);
                        let res = b.bin(out, BinaryOp::Mul, xs[3], prod);
                        b.select(out, active, res, zero)
                    });
                let raw_dhi = self
                    .b
                    .map_lanes(out, ty, &[lo, hi, x, dy], |b, out, st, xs| {
                        let zero = b.float_like(out, st, 0.0);
                        let one = b.float_like(out, st, 1.0);
                        let six = b.float_like(out, st, 6.0);
                        let span = b.bin(out, BinaryOp::Sub, xs[1], xs[0]);
                        let gt_lo = b.bin(out, BinaryOp::Greater, xs[2], xs[0]);
                        let lt_hi = b.bin(out, BinaryOp::Less, xs[2], xs[1]);
                        let span_ok = b.bin(out, BinaryOp::Greater, span, zero);
                        let active = b.bin(out, BinaryOp::And, gt_lo, lt_hi);
                        let active = b.bin(out, BinaryOp::And, active, span_ok);
                        let safe_span = b.select(out, active, span, one);
                        let num = b.bin(out, BinaryOp::Sub, xs[2], xs[0]);
                        let t_raw = b.bin(out, BinaryOp::Div, num, safe_span);
                        let t = b.intr(out, Intrinsic::Clamp, vec![t_raw, zero, one]);
                        let omt = b.bin(out, BinaryOp::Sub, one, t);
                        let ds = b.bin(out, BinaryOp::Mul, six, t);
                        let ds = b.bin(out, BinaryOp::Mul, ds, omt);
                        let lo_minus_x = b.bin(out, BinaryOp::Sub, xs[0], xs[2]);
                        let span2 = b.bin(out, BinaryOp::Mul, safe_span, safe_span);
                        let factor = b.bin(out, BinaryOp::Div, lo_minus_x, span2);
                        let prod = b.bin(out, BinaryOp::Mul, ds, factor);
                        let res = b.bin(out, BinaryOp::Mul, xs[3], prod);
                        b.select(out, active, res, zero)
                    });
                let dlo = self.b.reduce_to_type(out, raw_dlo, lo_ty);
                let dhi = self.b.reduce_to_type(out, raw_dhi, hi_ty);
                adj.accum_value(self.b, out, args[0].0, dlo);
                adj.accum_value(self.b, out, args[1].0, dhi);
                adj.accum_value(self.b, out, args[2].0, raw_dx);
            }
            Intrinsic::Fract => {
                // fract(x) = x - floor(x), piecewise derivative = 1.
                adj.accum_value(self.b, out, args[0].0, dy);
            }
            Intrinsic::ToFloat => {
                let src_ty = self.b.ty(a(0));
                if is_diff(&self.b.structs, src_ty) {
                    let dx = self.b.intr(out, Intrinsic::ToDouble, vec![dy]);
                    adj.accum_value(self.b, out, args[0].0, dx);
                }
            }
            Intrinsic::ToDouble => {
                let src_ty = self.b.ty(a(0));
                if is_diff(&self.b.structs, src_ty) {
                    let dx = self.b.intr(out, Intrinsic::ToFloat, vec![dy]);
                    adj.accum_value(self.b, out, args[0].0, dx);
                }
            }
            // Piecewise-constant / discrete / integer intrinsics have zero derivative.
            Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Round
            | Intrinsic::Trunc
            | Intrinsic::Sign
            | Intrinsic::Step
            | Intrinsic::ToInt
            | Intrinsic::ToLong
            | Intrinsic::AddWrap
            | Intrinsic::SubWrap
            | Intrinsic::MulWrap
            | Intrinsic::Popcount
            | Intrinsic::Clz
            | Intrinsic::Ctz
            | Intrinsic::Rotl
            | Intrinsic::Rotr
            | Intrinsic::Ult
            | Intrinsic::Udiv
            | Intrinsic::Urem
            | Intrinsic::Mulhi
            | Intrinsic::Umulhi
            | Intrinsic::Bits
            | Intrinsic::FromBits
            | Intrinsic::StopGrad => {}
        }
    }

    /// Exact reverse-mode adjoint of `Op::AtLinear(in_idx, pos)` for both
    /// texel values (in `FixedPointScatter` mode) and continuous `pos`
    /// coordinates (1D `Rows`, 2D `Grid`, and 3D `Volume`).
    fn diff_at_linear(
        &mut self,
        in_idx: u32,
        pos_id: ValueId,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) {
        let shape = self.fwd_inputs[in_idx as usize].shape();
        let elem_ty = self.fwd_inputs[in_idx as usize].element();
        let port = in_idx + self.input_shift;
        let pos_live = live[&pos_id.0];
        let want_texels =
            self.target == AdjointTarget::Input(in_idx) && self.scatter_pair_ty.is_some();
        let want_pos = is_diff(&self.b.structs, self.b.ty(pos_live));
        if !want_texels && !want_pos {
            return;
        }

        // Helper matching `entelechy_rules::linear_axis(v, limit)`:
        // returns `(lower: Int, upper: Int, weight: Float, active_slope: Bool)`.
        let linear_axis_ir =
            |b: &mut IrBuilder, out: &mut Vec<Instruction>, v: ValueId, limit: ValueId| {
                let half = b.f32(out, 0.5);
                let zero_f = b.f32(out, 0.0);
                let one_f = b.f32(out, 1.0);
                let zero_i = b.i32(out, 0);
                let one_i = b.i32(out, 1);
                let t = b.bin(out, BinaryOp::Sub, v, half);
                let last_raw = b.bin(out, BinaryOp::Sub, limit, one_i);
                let last = b.intr(out, Intrinsic::Max, vec![last_raw, zero_i]);
                let fl = b.intr(out, Intrinsic::Floor, vec![t]);
                let fl_i = b.intr(out, Intrinsic::ToInt, vec![fl]);
                let lower = b.intr(out, Intrinsic::Clamp, vec![fl_i, zero_i, last]);
                let upper_raw = b.bin(out, BinaryOp::Add, lower, one_i);
                let upper = b.intr(out, Intrinsic::Min, vec![upper_raw, last]);
                let frac = b.bin(out, BinaryOp::Sub, t, fl);
                let frac_c = b.intr(out, Intrinsic::Clamp, vec![frac, zero_f, one_f]);
                let neg_t = b.bin(out, BinaryOp::Less, t, zero_f);
                let w = b.select(out, neg_t, zero_f, frac_c);
                let ge_zero = b.bin(out, BinaryOp::GreaterEqual, t, zero_f);
                let lt_last = b.bin(out, BinaryOp::Less, lower, last);
                let active = b.bin(out, BinaryOp::And, ge_zero, lt_last);
                (lower, upper, w, active)
            };

        let inner_prod =
            |b: &mut IrBuilder, out: &mut Vec<Instruction>, a: ValueId, c: ValueId| -> ValueId {
                match b.ty(a) {
                    Type::Float => b.bin(out, BinaryOp::Mul, a, c),
                    Type::Vector(Scalar::Float, _) => {
                        let p = b.bin(out, BinaryOp::Mul, a, c);
                        b.reduce_to_type(out, p, Type::Float)
                    }
                    _ => b.f32(out, 0.0),
                }
            };

        let one_f = self.b.f32(out, 1.0);
        let zero_f = self.b.f32(out, 0.0);

        match shape {
            Shape::Rows => {
                let len = self.b.push(out, Type::Int, Op::Count(port));
                let (lo, hi, w, active) = linear_axis_ir(self.b, out, pos_live, len);
                let omw = self.b.bin(out, BinaryOp::Sub, one_f, w);
                if want_texels {
                    let pair_ty = self.scatter_pair_ty.unwrap();
                    let g0 = self.b.bin(out, BinaryOp::Mul, dy, omw);
                    let g1 = self.b.bin(out, BinaryOp::Mul, dy, w);
                    let s0 = self.elem_base_slot(out, lo);
                    let s1 = self.elem_base_slot(out, hi);
                    self.b.emit_value_fixed_point(out, s0, g0, pair_ty);
                    self.b.emit_value_fixed_point(out, s1, g1, pair_ty);
                }
                if want_pos {
                    let v0 = self.b.push(out, elem_ty, Op::At(port, lo));
                    let v1 = self.b.push(out, elem_ty, Op::At(port, hi));
                    let diff = self.b.bin(out, BinaryOp::Sub, v1, v0);
                    let raw = inner_prod(self.b, out, dy, diff);
                    let dp = self.b.select(out, active, raw, zero_f);
                    adj.accum_value(self.b, out, pos_id.0, dp);
                }
            }
            Shape::Grid => {
                let sz = self.b.push(out, Type::Vec2, Op::Size(port));
                let wf = self.b.push(out, Type::Float, Op::Extract(sz, 0));
                let hf = self.b.push(out, Type::Float, Op::Extract(sz, 1));
                let w_dim = self.b.intr(out, Intrinsic::ToInt, vec![wf]);
                let h_dim = self.b.intr(out, Intrinsic::ToInt, vec![hf]);
                let px = self.b.push(out, Type::Float, Op::Extract(pos_live, 0));
                let py = self.b.push(out, Type::Float, Op::Extract(pos_live, 1));
                let (lx, ux, wx, act_x) = linear_axis_ir(self.b, out, px, w_dim);
                let (ly, uy, wy, act_y) = linear_axis_ir(self.b, out, py, h_dim);
                let omwx = self.b.bin(out, BinaryOp::Sub, one_f, wx);
                let omwy = self.b.bin(out, BinaryOp::Sub, one_f, wy);

                if want_texels {
                    let pair_ty = self.scatter_pair_ty.unwrap();
                    let corners = [
                        (lx, ly, self.b.bin(out, BinaryOp::Mul, omwx, omwy)),
                        (ux, ly, self.b.bin(out, BinaryOp::Mul, wx, omwy)),
                        (lx, uy, self.b.bin(out, BinaryOp::Mul, omwx, wy)),
                        (ux, uy, self.b.bin(out, BinaryOp::Mul, wx, wy)),
                    ];
                    for (cx, cy, cw) in corners {
                        let row = self.b.bin(out, BinaryOp::Mul, cy, w_dim);
                        let idx = self.b.bin(out, BinaryOp::Add, row, cx);
                        let slot = self.elem_base_slot(out, idx);
                        let g = self.b.bin(out, BinaryOp::Mul, dy, cw);
                        self.b.emit_value_fixed_point(out, slot, g, pair_ty);
                    }
                }
                if want_pos {
                    let mut load_c = |cx: ValueId, cy: ValueId| {
                        let fx = self.b.intr(out, Intrinsic::ToFloat, vec![cx]);
                        let fy = self.b.intr(out, Intrinsic::ToFloat, vec![cy]);
                        let c = self.b.push(out, Type::Vec2, Op::Construct(vec![fx, fy]));
                        self.b.push(out, elem_ty, Op::At(port, c))
                    };
                    let v00 = load_c(lx, ly);
                    let v10 = load_c(ux, ly);
                    let v01 = load_c(lx, uy);
                    let v11 = load_c(ux, uy);
                    let dx0 = self.b.bin(out, BinaryOp::Sub, v10, v00);
                    let dx1 = self.b.bin(out, BinaryOp::Sub, v11, v01);
                    let dv_dx = self.b.intr(out, Intrinsic::Mix, vec![dx0, dx1, wy]);
                    let raw_dx = inner_prod(self.b, out, dy, dv_dx);
                    let d_px = self.b.select(out, act_x, raw_dx, zero_f);

                    let dy0 = self.b.bin(out, BinaryOp::Sub, v01, v00);
                    let dy1 = self.b.bin(out, BinaryOp::Sub, v11, v10);
                    let dv_dy = self.b.intr(out, Intrinsic::Mix, vec![dy0, dy1, wx]);
                    let raw_dy = inner_prod(self.b, out, dy, dv_dy);
                    let d_py = self.b.select(out, act_y, raw_dy, zero_f);

                    let d_pos = self
                        .b
                        .push(out, Type::Vec2, Op::Construct(vec![d_px, d_py]));
                    adj.accum_value(self.b, out, pos_id.0, d_pos);
                }
            }
            Shape::Volume => {
                let sz = self.b.push(out, Type::Vec3, Op::Size(port));
                let wf = self.b.push(out, Type::Float, Op::Extract(sz, 0));
                let hf = self.b.push(out, Type::Float, Op::Extract(sz, 1));
                let df = self.b.push(out, Type::Float, Op::Extract(sz, 2));
                let w_dim = self.b.intr(out, Intrinsic::ToInt, vec![wf]);
                let h_dim = self.b.intr(out, Intrinsic::ToInt, vec![hf]);
                let d_dim = self.b.intr(out, Intrinsic::ToInt, vec![df]);
                let px = self.b.push(out, Type::Float, Op::Extract(pos_live, 0));
                let py = self.b.push(out, Type::Float, Op::Extract(pos_live, 1));
                let pz = self.b.push(out, Type::Float, Op::Extract(pos_live, 2));
                let (lx, ux, wx, act_x) = linear_axis_ir(self.b, out, px, w_dim);
                let (ly, uy, wy, act_y) = linear_axis_ir(self.b, out, py, h_dim);
                let (lz, uz, wz, act_z) = linear_axis_ir(self.b, out, pz, d_dim);
                let omwx = self.b.bin(out, BinaryOp::Sub, one_f, wx);
                let omwy = self.b.bin(out, BinaryOp::Sub, one_f, wy);
                let omwz = self.b.bin(out, BinaryOp::Sub, one_f, wz);

                if want_texels {
                    let pair_ty = self.scatter_pair_ty.unwrap();
                    let xs = [(lx, omwx), (ux, wx)];
                    let ys = [(ly, omwy), (uy, wy)];
                    let zs = [(lz, omwz), (uz, wz)];
                    for (cz, wzz) in zs {
                        for (cy, wyy) in ys {
                            let wyz = self.b.bin(out, BinaryOp::Mul, wyy, wzz);
                            let z_slice = self.b.bin(out, BinaryOp::Mul, cz, h_dim);
                            let yz = self.b.bin(out, BinaryOp::Add, z_slice, cy);
                            let row = self.b.bin(out, BinaryOp::Mul, yz, w_dim);
                            for (cx, wxx) in xs {
                                let cw = self.b.bin(out, BinaryOp::Mul, wxx, wyz);
                                let idx = self.b.bin(out, BinaryOp::Add, row, cx);
                                let slot = self.elem_base_slot(out, idx);
                                let g = self.b.bin(out, BinaryOp::Mul, dy, cw);
                                self.b.emit_value_fixed_point(out, slot, g, pair_ty);
                            }
                        }
                    }
                }
                if want_pos {
                    let mut load_c = |cx: ValueId, cy: ValueId, cz: ValueId| {
                        let fx = self.b.intr(out, Intrinsic::ToFloat, vec![cx]);
                        let fy = self.b.intr(out, Intrinsic::ToFloat, vec![cy]);
                        let fz = self.b.intr(out, Intrinsic::ToFloat, vec![cz]);
                        let c = self
                            .b
                            .push(out, Type::Vec3, Op::Construct(vec![fx, fy, fz]));
                        self.b.push(out, elem_ty, Op::At(port, c))
                    };
                    let v000 = load_c(lx, ly, lz);
                    let v100 = load_c(ux, ly, lz);
                    let v010 = load_c(lx, uy, lz);
                    let v110 = load_c(ux, uy, lz);
                    let v001 = load_c(lx, ly, uz);
                    let v101 = load_c(ux, ly, uz);
                    let v011 = load_c(lx, uy, uz);
                    let v111 = load_c(ux, uy, uz);

                    // dv/dx
                    let x00 = self.b.bin(out, BinaryOp::Sub, v100, v000);
                    let x10 = self.b.bin(out, BinaryOp::Sub, v110, v010);
                    let x01 = self.b.bin(out, BinaryOp::Sub, v101, v001);
                    let x11 = self.b.bin(out, BinaryOp::Sub, v111, v011);
                    let xy0 = self.b.intr(out, Intrinsic::Mix, vec![x00, x10, wy]);
                    let xy1 = self.b.intr(out, Intrinsic::Mix, vec![x01, x11, wy]);
                    let dv_dx = self.b.intr(out, Intrinsic::Mix, vec![xy0, xy1, wz]);
                    let raw_dx = inner_prod(self.b, out, dy, dv_dx);
                    let d_px = self.b.select(out, act_x, raw_dx, zero_f);

                    // dv/dy
                    let y00 = self.b.bin(out, BinaryOp::Sub, v010, v000);
                    let y10 = self.b.bin(out, BinaryOp::Sub, v110, v100);
                    let y01 = self.b.bin(out, BinaryOp::Sub, v011, v001);
                    let y11 = self.b.bin(out, BinaryOp::Sub, v111, v101);
                    let yx0 = self.b.intr(out, Intrinsic::Mix, vec![y00, y10, wx]);
                    let yx1 = self.b.intr(out, Intrinsic::Mix, vec![y01, y11, wx]);
                    let dv_dy = self.b.intr(out, Intrinsic::Mix, vec![yx0, yx1, wz]);
                    let raw_dy = inner_prod(self.b, out, dy, dv_dy);
                    let d_py = self.b.select(out, act_y, raw_dy, zero_f);

                    // dv/dz
                    let z00 = self.b.bin(out, BinaryOp::Sub, v001, v000);
                    let z10 = self.b.bin(out, BinaryOp::Sub, v101, v100);
                    let z01 = self.b.bin(out, BinaryOp::Sub, v011, v010);
                    let z11 = self.b.bin(out, BinaryOp::Sub, v111, v110);
                    let zx0 = self.b.intr(out, Intrinsic::Mix, vec![z00, z10, wx]);
                    let zx1 = self.b.intr(out, Intrinsic::Mix, vec![z01, z11, wx]);
                    let dv_dz = self.b.intr(out, Intrinsic::Mix, vec![zx0, zx1, wy]);
                    let raw_dz = inner_prod(self.b, out, dy, dv_dz);
                    let d_pz = self.b.select(out, act_z, raw_dz, zero_f);

                    let d_pos = self
                        .b
                        .push(out, Type::Vec3, Op::Construct(vec![d_px, d_py, d_pz]));
                    adj.accum_value(self.b, out, pos_id.0, d_pos);
                }
            }
        }
    }

    /// Collects the ordered list of outer-scope [`GradSlot`]s touched inside
    /// `blocks` (excluding any ids defined locally inside those blocks).
    fn collect_outer_slots(
        &self,
        blocks: &[&Block],
        live: &HashMap<u32, ValueId>,
        include_carried: bool,
    ) -> Vec<GradSlot> {
        let mut local = BTreeSet::new();
        for blk in blocks {
            collect_defined(&blk.body, &mut local);
        }
        let mut slots = BTreeSet::new();
        for blk in blocks {
            self.scan_block_slots(
                &blk.body,
                blk.result,
                &local,
                live,
                include_carried,
                &mut slots,
            );
        }
        slots.into_iter().collect()
    }

    fn note_val_slot(
        &self,
        id: ValueId,
        local: &BTreeSet<u32>,
        live: &HashMap<u32, ValueId>,
        slots: &mut BTreeSet<GradSlot>,
    ) {
        if !local.contains(&id.0)
            && live.contains_key(&id.0)
            && let Some(&ty) = self.fwd_types.get(&id.0)
            && is_diff(&self.b.structs, ty)
        {
            slots.insert(GradSlot::Value(id.0));
        }
    }

    fn scan_block_slots(
        &self,
        body: &[Instruction],
        result: ValueId,
        local: &BTreeSet<u32>,
        live: &HashMap<u32, ValueId>,
        include_carried: bool,
        slots: &mut BTreeSet<GradSlot>,
    ) {
        self.note_val_slot(result, local, live, slots);
        for inst in body {
            match &inst.op {
                Op::Carried if include_carried && is_diff(&self.b.structs, inst.ty) => {
                    slots.insert(GradSlot::Carried);
                }
                Op::Param(p) if self.target == AdjointTarget::Param(*p) => {
                    slots.insert(GradSlot::Param);
                }
                Op::Sample(i)
                    if self.target == AdjointTarget::Input(*i)
                        && self.scatter_pair_ty.is_none() =>
                {
                    slots.insert(GradSlot::Sample);
                }
                Op::Part {
                    input, at: None, ..
                } if self.target == AdjointTarget::Input(*input)
                    && self.scatter_pair_ty.is_none() =>
                {
                    slots.insert(GradSlot::Sample);
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    self.note_val_slot(*condition, local, live, slots);
                    self.scan_block_slots(
                        &then.body,
                        then.result,
                        local,
                        live,
                        include_carried,
                        slots,
                    );
                    self.scan_block_slots(
                        &otherwise.body,
                        otherwise.result,
                        local,
                        live,
                        include_carried,
                        slots,
                    );
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    self.note_val_slot(*scrutinee, local, live, slots);
                    for (_, blk) in arms {
                        self.scan_block_slots(
                            &blk.body,
                            blk.result,
                            local,
                            live,
                            include_carried,
                            slots,
                        );
                    }
                    self.scan_block_slots(
                        &otherwise.body,
                        otherwise.result,
                        local,
                        live,
                        include_carried,
                        slots,
                    );
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(b) = bound {
                        self.note_val_slot(*b, local, live, slots);
                    }
                    self.note_val_slot(*init, local, live, slots);
                    // Inner loops shadow `Op::Carried`.
                    if let Some(u) = until {
                        self.scan_block_slots(&u.body, u.result, local, live, false, slots);
                    }
                    self.scan_block_slots(&body.body, body.result, local, live, false, slots);
                }
                Op::Each { body, .. } => {
                    self.scan_block_slots(
                        &body.body,
                        body.result,
                        local,
                        live,
                        include_carried,
                        slots,
                    );
                }
                op => op.for_each_operand(|id| self.note_val_slot(id, local, live, slots)),
            }
        }
    }

    fn slot_type(&self, slot: &GradSlot, carried_ty: Option<Type>) -> Type {
        match slot {
            GradSlot::Value(id) => self.fwd_types[id],
            GradSlot::Param => match self.target {
                AdjointTarget::Param(p) => self.fwd_params[p as usize].ty,
                _ => Type::Float,
            },
            GradSlot::Sample => match self.target {
                AdjointTarget::Input(i) => self.fwd_inputs[i as usize].element(),
                _ => Type::Float,
            },
            GradSlot::Carried => carried_ty.unwrap_or(Type::Float),
        }
    }

    fn bundle_type(&mut self, name: &str, slots: &[GradSlot], carried_ty: Option<Type>) -> Type {
        match slots {
            [] => Type::Int,
            [single] => self.slot_type(single, carried_ty),
            many => {
                let fields = many
                    .iter()
                    .enumerate()
                    .map(|(k, slot)| Field {
                        name: format!("g{k}"),
                        ty: self.slot_type(slot, carried_ty),
                    })
                    .collect();
                self.b.intern_record(name, fields)
            }
        }
    }

    fn pack_slots(
        &mut self,
        out: &mut Vec<Instruction>,
        bundle_ty: Type,
        slots: &[GradSlot],
        carried_ty: Option<Type>,
        adj: &BlockAdjoints,
    ) -> ValueId {
        let mut get_slot = |slot: &GradSlot, out: &mut Vec<Instruction>| match slot {
            GradSlot::Value(id) => adj
                .values
                .get(id)
                .copied()
                .unwrap_or_else(|| self.b.zero(out, self.slot_type(slot, carried_ty))),
            GradSlot::Param => adj
                .param
                .unwrap_or_else(|| self.b.zero(out, self.slot_type(slot, carried_ty))),
            GradSlot::Sample => adj
                .sample
                .unwrap_or_else(|| self.b.zero(out, self.slot_type(slot, carried_ty))),
            GradSlot::Carried => adj
                .carried
                .unwrap_or_else(|| self.b.zero(out, self.slot_type(slot, carried_ty))),
        };
        match slots {
            [] => self.b.i32(out, 0),
            [single] => get_slot(single, out),
            many => {
                let parts = many.iter().map(|s| get_slot(s, out)).collect();
                self.b.push(out, bundle_ty, Op::Construct(parts))
            }
        }
    }

    fn accum_slot(
        &mut self,
        out: &mut Vec<Instruction>,
        slot: &GradSlot,
        val: ValueId,
        adj: &mut BlockAdjoints,
    ) {
        match slot {
            GradSlot::Value(id) => adj.accum_value(self.b, out, *id, val),
            GradSlot::Param => adj.accum_param(self.b, out, val),
            GradSlot::Sample => adj.accum_sample(self.b, out, val),
            GradSlot::Carried => adj.accum_carried(self.b, out, val),
        }
    }

    fn unpack_and_accum_slots(
        &mut self,
        out: &mut Vec<Instruction>,
        slots: &[GradSlot],
        carried_ty: Option<Type>,
        packed: ValueId,
        adj: &mut BlockAdjoints,
    ) {
        match slots {
            [] => {}
            [single] => self.accum_slot(out, single, packed, adj),
            many => {
                for (k, slot) in many.iter().enumerate() {
                    let ty = self.slot_type(slot, carried_ty);
                    let val = self.b.push(out, ty, Op::Extract(packed, k as u32));
                    self.accum_slot(out, slot, val, adj);
                }
            }
        }
    }

    /// Differentiates a single nested block (replaying its forward body first
    /// so inner locals are live, then running reverse differentiation seeded
    /// with `dy` on `blk.result`), packing outer `slots` into `bundle_ty`.
    #[allow(clippy::too_many_arguments)]
    fn diff_nested_branch(
        &mut self,
        blk: &Block,
        dy: ValueId,
        subst: &ReplaySubst,
        enclosing_carried: Option<(ValueId, Type)>,
        enclosing_index: Option<ValueId>,
        slots: &[GradSlot],
        bundle_ty: Type,
    ) -> Result<Block, AdjointError> {
        let mut body_out = Vec::new();
        let (branch_live, branch_tapes) =
            self.replay_instructions(&blk.body, subst, &mut body_out)?;
        let mut seed = BlockAdjoints::empty();
        seed.accum_value(self.b, &mut body_out, blk.result.0, dy);
        let branch_adj = self.diff_instructions(
            &blk.body,
            seed,
            &branch_live,
            &branch_tapes,
            enclosing_carried,
            enclosing_index,
            &mut body_out,
        )?;
        let carried_ty = enclosing_carried.map(|(_, t)| t);
        let res = self.pack_slots(&mut body_out, bundle_ty, slots, carried_ty, &branch_adj);
        Ok(Block {
            body: body_out,
            result: res,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_if(
        &mut self,
        cond_live: ValueId,
        then: &Block,
        otherwise: &Block,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        enclosing_carried: Option<(ValueId, Type)>,
        enclosing_index: Option<ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<(), AdjointError> {
        let carried_ty = enclosing_carried.map(|(_, t)| t);
        let slots = self.collect_outer_slots(&[then, otherwise], live, enclosing_carried.is_some());
        let bundle_ty = self.bundle_type("__grad_if", &slots, carried_ty);
        let subst = ReplaySubst {
            values: live.clone(),
            carried: enclosing_carried.map(|(v, _)| v),
            index: enclosing_index,
        };
        let rev_then = self.diff_nested_branch(
            then,
            dy,
            &subst,
            enclosing_carried,
            enclosing_index,
            &slots,
            bundle_ty,
        )?;
        let rev_else = self.diff_nested_branch(
            otherwise,
            dy,
            &subst,
            enclosing_carried,
            enclosing_index,
            &slots,
            bundle_ty,
        )?;
        let packed = self.b.push(
            out,
            bundle_ty,
            Op::If {
                condition: cond_live,
                then: rev_then,
                otherwise: rev_else,
            },
        );
        self.unpack_and_accum_slots(out, &slots, carried_ty, packed, adj);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_match(
        &mut self,
        scr_live: ValueId,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        enclosing_carried: Option<(ValueId, Type)>,
        enclosing_index: Option<ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<(), AdjointError> {
        let carried_ty = enclosing_carried.map(|(_, t)| t);
        let mut blocks: Vec<&Block> = arms.iter().map(|(_, b)| b).collect();
        blocks.push(otherwise);
        let slots = self.collect_outer_slots(&blocks, live, enclosing_carried.is_some());
        let bundle_ty = self.bundle_type("__grad_match", &slots, carried_ty);
        let subst = ReplaySubst {
            values: live.clone(),
            carried: enclosing_carried.map(|(v, _)| v),
            index: enclosing_index,
        };
        let mut rev_arms = Vec::with_capacity(arms.len());
        for (vals, blk) in arms {
            let rev_blk = self.diff_nested_branch(
                blk,
                dy,
                &subst,
                enclosing_carried,
                enclosing_index,
                &slots,
                bundle_ty,
            )?;
            rev_arms.push((vals.clone(), rev_blk));
        }
        let rev_else = self.diff_nested_branch(
            otherwise,
            dy,
            &subst,
            enclosing_carried,
            enclosing_index,
            &slots,
            bundle_ty,
        )?;
        let packed = self.b.push(
            out,
            bundle_ty,
            Op::Match {
                scrutinee: scr_live,
                arms: rev_arms,
                otherwise: rev_else,
            },
        );
        self.unpack_and_accum_slots(out, &slots, carried_ty, packed, adj);
        Ok(())
    }

    /// Reverse pass for `Op::Each { count, body }`: runs a loop over
    /// `0..count`, extracting `dy[index()]` and accumulating outer `slots`.
    #[allow(clippy::too_many_arguments)]
    fn diff_each(
        &mut self,
        count: u32,
        body: &Block,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        enclosing_carried: Option<(ValueId, Type)>,
        out: &mut Vec<Instruction>,
    ) -> Result<(), AdjointError> {
        let carried_ty = enclosing_carried.map(|(_, t)| t);
        let slots = self.collect_outer_slots(&[body], live, enclosing_carried.is_some());
        let bundle_ty = self.bundle_type("__grad_each", &slots, carried_ty);
        let init_bundle = self.b.zero(out, bundle_ty);

        let mut loop_body = Vec::new();
        let acc_in = self.b.push(&mut loop_body, bundle_ty, Op::Carried);
        let idx = self.b.push(&mut loop_body, Type::Int, Op::Index);
        let elem_ty = self.fwd_types[&body.result.0];
        let d_elem = self.b.push(&mut loop_body, elem_ty, Op::Subscript(dy, idx));

        let subst = ReplaySubst {
            values: live.clone(),
            carried: enclosing_carried.map(|(v, _)| v),
            index: Some(idx),
        };
        let (step_live, step_tapes) =
            self.replay_instructions(&body.body, &subst, &mut loop_body)?;
        let mut seed = BlockAdjoints::empty();
        seed.accum_value(self.b, &mut loop_body, body.result.0, d_elem);
        let step_adj = self.diff_instructions(
            &body.body,
            seed,
            &step_live,
            &step_tapes,
            enclosing_carried,
            Some(idx),
            &mut loop_body,
        )?;
        let step_bundle = self.pack_slots(&mut loop_body, bundle_ty, &slots, carried_ty, &step_adj);
        let next_acc = if slots.is_empty() {
            acc_in
        } else {
            self.b.add(&mut loop_body, bundle_ty, acc_in, step_bundle)
        };

        let total = self.b.push(
            out,
            bundle_ty,
            Op::Loop {
                count,
                bound: None,
                init: init_bundle,
                until: None,
                body: Block {
                    body: loop_body,
                    result: next_acc,
                },
            },
        );
        self.unpack_and_accum_slots(out, &slots, carried_ty, total, adj);
        Ok(())
    }

    /// Three-tier reverse pass for `Op::Loop`.
    #[allow(clippy::too_many_arguments)]
    fn diff_loop(
        &mut self,
        count: u32,
        init_fwd: ValueId,
        body: &Block,
        tape: LoopTape,
        dy: ValueId,
        adj: &mut BlockAdjoints,
        live: &HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<(), AdjointError> {
        let slots = self.collect_outer_slots(&[body], live, false);
        let outer_ty = self.bundle_type("__grad_loop_outer", &slots, None);

        match tape {
            LoopTape::Additive {
                ran,
                delta_id,
                subtract,
            } => {
                // Tier 1: `final = init +/- sum_i delta_i`, so `d_init += dy`,
                // and every step `i` gets constant cotangent `+/- dy`!
                adj.accum_value(self.b, out, init_fwd.0, dy);
                let step_dy = if subtract {
                    self.b.neg(out, self.b.ty(dy), dy)
                } else {
                    dy
                };
                let init_outer = self.b.zero(out, outer_ty);
                let mut loop_body = Vec::new();
                let acc_in = self.b.push(&mut loop_body, outer_ty, Op::Carried);
                let idx = self.b.push(&mut loop_body, Type::Int, Op::Index);
                // Dummy zero carried value (unused inside `delta`).
                let state_ty = self.fwd_types[&body.result.0];
                let dummy_carried = self.b.zero(&mut loop_body, state_ty);
                let subst = ReplaySubst {
                    values: live.clone(),
                    carried: Some(dummy_carried),
                    index: Some(idx),
                };
                let (step_live, step_tapes) =
                    self.replay_instructions(&body.body, &subst, &mut loop_body)?;
                let mut seed = BlockAdjoints::empty();
                seed.accum_value(self.b, &mut loop_body, delta_id.0, step_dy);
                let step_adj = self.diff_instructions(
                    &body.body,
                    seed,
                    &step_live,
                    &step_tapes,
                    Some((dummy_carried, state_ty)),
                    Some(idx),
                    &mut loop_body,
                )?;
                let step_outer = self.pack_slots(&mut loop_body, outer_ty, &slots, None, &step_adj);
                let next_outer = if slots.is_empty() {
                    acc_in
                } else {
                    self.b.add(&mut loop_body, outer_ty, acc_in, step_outer)
                };
                let total = self.b.push(
                    out,
                    outer_ty,
                    Op::Loop {
                        count,
                        bound: ran,
                        init: init_outer,
                        until: None,
                        body: Block {
                            body: loop_body,
                            result: next_outer,
                        },
                    },
                );
                self.unpack_and_accum_slots(out, &slots, None, total, adj);
            }

            LoopTape::Direct {
                tape: tape_val,
                ran,
                state_ty,
            } => {
                // Tier 2: sweep backwards `fwd_i = ran - 1 - rev_i`, reading
                // `s_i = tape[fwd_i]` and propagating `(d_state, d_outer)`.
                let carry_ty = self.b.intern_record(
                    "__grad_rev_carry",
                    vec![
                        Field {
                            name: "d_state".to_owned(),
                            ty: state_ty,
                        },
                        Field {
                            name: "d_outer".to_owned(),
                            ty: outer_ty,
                        },
                    ],
                );
                let init_outer = self.b.zero(out, outer_ty);
                let init_carry = self
                    .b
                    .push(out, carry_ty, Op::Construct(vec![dy, init_outer]));

                let mut rev_body = Vec::new();
                let c_in = self.b.push(&mut rev_body, carry_ty, Op::Carried);
                let d_state = self.b.push(&mut rev_body, state_ty, Op::Extract(c_in, 0));
                let d_outer = self.b.push(&mut rev_body, outer_ty, Op::Extract(c_in, 1));
                let rev_i = self.b.push(&mut rev_body, Type::Int, Op::Index);
                let one_i = self.b.i32(&mut rev_body, 1);
                let ran_m1 = self.b.bin(&mut rev_body, BinaryOp::Sub, ran, one_i);
                let fwd_i = self.b.bin(&mut rev_body, BinaryOp::Sub, ran_m1, rev_i);
                let s_i = self
                    .b
                    .push(&mut rev_body, state_ty, Op::Subscript(tape_val, fwd_i));

                let (next_d_state, next_d_outer) = self.diff_one_loop_step(
                    body,
                    state_ty,
                    outer_ty,
                    &slots,
                    s_i,
                    fwd_i,
                    d_state,
                    d_outer,
                    live,
                    &mut rev_body,
                )?;
                let next_c = self.b.push(
                    &mut rev_body,
                    carry_ty,
                    Op::Construct(vec![next_d_state, next_d_outer]),
                );

                let done = self.b.push(
                    out,
                    carry_ty,
                    Op::Loop {
                        count,
                        bound: Some(ran),
                        init: init_carry,
                        until: None,
                        body: Block {
                            body: rev_body,
                            result: next_c,
                        },
                    },
                );
                let d_init = self.b.push(out, state_ty, Op::Extract(done, 0));
                let total_outer = self.b.push(out, outer_ty, Op::Extract(done, 1));
                adj.accum_value(self.b, out, init_fwd.0, d_init);
                self.unpack_and_accum_slots(out, &slots, None, total_outer, adj);
            }

            LoopTape::Checkpointed {
                ckpts,
                ran,
                stride,
                num_ckpts,
                state_ty,
            } => {
                // Tier 3: two-level Griewank checkpointing — `O(N)` compute,
                // `O(sqrt(N))` registers (`ckpts` + local `chunk_tape`).
                let carry_ty = self.b.intern_record(
                    "__grad_rev_carry",
                    vec![
                        Field {
                            name: "d_state".to_owned(),
                            ty: state_ty,
                        },
                        Field {
                            name: "d_outer".to_owned(),
                            ty: outer_ty,
                        },
                    ],
                );
                let chunk_arr_ty = self.b.intern_array(state_ty, stride);
                let chunk_fill_ty = self.b.intern_record(
                    "__grad_chunk_fill",
                    vec![
                        Field {
                            name: "state".to_owned(),
                            ty: state_ty,
                        },
                        Field {
                            name: "tape".to_owned(),
                            ty: chunk_arr_ty,
                        },
                    ],
                );

                let init_outer = self.b.zero(out, outer_ty);
                let init_carry = self
                    .b
                    .push(out, carry_ty, Op::Construct(vec![dy, init_outer]));
                let stride_i = self.b.i32(out, stride as i32);
                let stride_m1 = self.b.i32(out, stride as i32 - 1);
                let ran_plus = self.b.bin(out, BinaryOp::Add, ran, stride_m1);
                let num_chunks = self.b.bin(out, BinaryOp::Div, ran_plus, stride_i);

                let mut outer_body = Vec::new();
                let c_in = self.b.push(&mut outer_body, carry_ty, Op::Carried);
                let rev_c = self.b.push(&mut outer_body, Type::Int, Op::Index);
                let one_i = self.b.i32(&mut outer_body, 1);
                let nc_m1 = self
                    .b
                    .bin(&mut outer_body, BinaryOp::Sub, num_chunks, one_i);
                let chunk = self.b.bin(&mut outer_body, BinaryOp::Sub, nc_m1, rev_c);
                let chunk_start = self.b.bin(&mut outer_body, BinaryOp::Mul, chunk, stride_i);
                let rem_iters = self.b.bin(&mut outer_body, BinaryOp::Sub, ran, chunk_start);
                let chunk_len =
                    self.b
                        .intr(&mut outer_body, Intrinsic::Min, vec![stride_i, rem_iters]);

                // Inner forward recomputation over `chunk_len` steps from `ckpts[chunk]`.
                let ckpt_state =
                    self.b
                        .push(&mut outer_body, state_ty, Op::Subscript(ckpts, chunk));
                let zero_chunk = self.b.zero(&mut outer_body, chunk_arr_ty);
                let fill_init = self.b.push(
                    &mut outer_body,
                    chunk_fill_ty,
                    Op::Construct(vec![ckpt_state, zero_chunk]),
                );
                let mut fill_body = Vec::new();
                let fc = self.b.push(&mut fill_body, chunk_fill_ty, Op::Carried);
                let f_state = self.b.push(&mut fill_body, state_ty, Op::Extract(fc, 0));
                let f_tape = self
                    .b
                    .push(&mut fill_body, chunk_arr_ty, Op::Extract(fc, 1));
                let local_k = self.b.push(&mut fill_body, Type::Int, Op::Index);
                let f_tape_next = self.write_array_slot(
                    &mut fill_body,
                    chunk_arr_ty,
                    state_ty,
                    stride,
                    f_tape,
                    local_k,
                    f_state,
                );
                let fwd_k = self
                    .b
                    .bin(&mut fill_body, BinaryOp::Add, chunk_start, local_k);
                let f_subst = ReplaySubst {
                    values: live.clone(),
                    carried: Some(f_state),
                    index: Some(fwd_k),
                };
                let (f_live, _) = self.replay_instructions(&body.body, &f_subst, &mut fill_body)?;
                let f_next = f_live.get(&body.result.0).copied().unwrap_or(body.result);
                let fill_next = self.b.push(
                    &mut fill_body,
                    chunk_fill_ty,
                    Op::Construct(vec![f_next, f_tape_next]),
                );
                let filled = self.b.push(
                    &mut outer_body,
                    chunk_fill_ty,
                    Op::Loop {
                        count: stride,
                        bound: Some(chunk_len),
                        init: fill_init,
                        until: None,
                        body: Block {
                            body: fill_body,
                            result: fill_next,
                        },
                    },
                );
                let chunk_tape = self
                    .b
                    .push(&mut outer_body, chunk_arr_ty, Op::Extract(filled, 1));

                // Inner reverse sweep over `chunk_len` steps.
                let mut inner_rev = Vec::new();
                let ic = self.b.push(&mut inner_rev, carry_ty, Op::Carried);
                let d_state = self.b.push(&mut inner_rev, state_ty, Op::Extract(ic, 0));
                let d_outer = self.b.push(&mut inner_rev, outer_ty, Op::Extract(ic, 1));
                let rev_k = self.b.push(&mut inner_rev, Type::Int, Op::Index);
                let one_in = self.b.i32(&mut inner_rev, 1);
                let cl_m1 = self.b.bin(&mut inner_rev, BinaryOp::Sub, chunk_len, one_in);
                let local_i = self.b.bin(&mut inner_rev, BinaryOp::Sub, cl_m1, rev_k);
                let fwd_i = self
                    .b
                    .bin(&mut inner_rev, BinaryOp::Add, chunk_start, local_i);
                let s_i = self
                    .b
                    .push(&mut inner_rev, state_ty, Op::Subscript(chunk_tape, local_i));

                let (next_d_state, next_d_outer) = self.diff_one_loop_step(
                    body,
                    state_ty,
                    outer_ty,
                    &slots,
                    s_i,
                    fwd_i,
                    d_state,
                    d_outer,
                    live,
                    &mut inner_rev,
                )?;
                let inner_next = self.b.push(
                    &mut inner_rev,
                    carry_ty,
                    Op::Construct(vec![next_d_state, next_d_outer]),
                );
                let chunk_done = self.b.push(
                    &mut outer_body,
                    carry_ty,
                    Op::Loop {
                        count: stride,
                        bound: Some(chunk_len),
                        init: c_in,
                        until: None,
                        body: Block {
                            body: inner_rev,
                            result: inner_next,
                        },
                    },
                );

                let done = self.b.push(
                    out,
                    carry_ty,
                    Op::Loop {
                        count: num_ckpts,
                        bound: Some(num_chunks),
                        init: init_carry,
                        until: None,
                        body: Block {
                            body: outer_body,
                            result: chunk_done,
                        },
                    },
                );
                let d_init = self.b.push(out, state_ty, Op::Extract(done, 0));
                let total_outer = self.b.push(out, outer_ty, Op::Extract(done, 1));
                adj.accum_value(self.b, out, init_fwd.0, d_init);
                self.unpack_and_accum_slots(out, &slots, None, total_outer, adj);
            }
        }
        Ok(())
    }

    /// Differentiates a single iteration of a general loop body at `(s_i, fwd_i)`.
    #[allow(clippy::too_many_arguments)]
    fn diff_one_loop_step(
        &mut self,
        body: &Block,
        state_ty: Type,
        outer_ty: Type,
        slots: &[GradSlot],
        s_i: ValueId,
        fwd_i: ValueId,
        d_state: ValueId,
        d_outer: ValueId,
        live: &HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) -> Result<(ValueId, ValueId), AdjointError> {
        let subst = ReplaySubst {
            values: live.clone(),
            carried: Some(s_i),
            index: Some(fwd_i),
        };
        let (step_live, step_tapes) = self.replay_instructions(&body.body, &subst, out)?;
        let mut seed = BlockAdjoints::empty();
        seed.accum_value(self.b, out, body.result.0, d_state);
        let step_adj = self.diff_instructions(
            &body.body,
            seed,
            &step_live,
            &step_tapes,
            Some((s_i, state_ty)),
            Some(fwd_i),
            out,
        )?;
        let next_d_state = step_adj
            .carried
            .unwrap_or_else(|| self.b.zero(out, state_ty));
        let step_outer = self.pack_slots(out, outer_ty, slots, None, &step_adj);
        let next_d_outer = if slots.is_empty() {
            d_outer
        } else {
            self.b.add(out, outer_ty, d_outer, step_outer)
        };
        Ok((next_d_state, next_d_outer))
    }
}

/// Detects whether a loop body is a pure additive accumulation
/// `Carried + delta` / `delta + Carried` / `Carried - delta` where `Carried`
/// appears nowhere else in `body`. Returns `(delta_id, is_subtract)`.
fn detect_additive_loop(body: &Block) -> Option<(ValueId, bool)> {
    // Find every `Op::Carried` directly at this loop depth (not inside inner loops).
    let mut carried_ids = Vec::new();
    collect_top_carried(&body.body, &mut carried_ids);
    if carried_ids.len() != 1 {
        return None;
    }
    let carried_id = carried_ids[0];
    let result_inst = body.body.iter().find(|i| i.id == body.result)?;
    let (delta_id, subtract) = match &result_inst.op {
        Op::Binary(BinaryOp::Add, a, b) if *a == carried_id && *b != carried_id => (*b, false),
        Op::Binary(BinaryOp::Add, a, b) if *b == carried_id && *a != carried_id => (*a, false),
        Op::Binary(BinaryOp::Sub, a, b) if *a == carried_id && *b != carried_id => (*b, true),
        _ => return None,
    };
    // Verify `carried_id` is NOT referenced by any instruction other than `result_inst`.
    if uses_id_outside(&body.body, carried_id, result_inst.id) {
        return None;
    }
    Some((delta_id, subtract))
}

fn collect_top_carried(body: &[Instruction], out: &mut Vec<ValueId>) {
    for inst in body {
        match &inst.op {
            Op::Carried => out.push(inst.id),
            // Inner loops define their own `Carried`; do not descend into them.
            Op::Loop { .. } => {}
            other => other.for_each_block(|blk| collect_top_carried(&blk.body, out)),
        }
    }
}

fn uses_id_outside(body: &[Instruction], needle: ValueId, skip: ValueId) -> bool {
    for inst in body {
        if inst.id == skip {
            continue;
        }
        if inst.op.any_operand(|v| v == needle) {
            return true;
        }
        if inst
            .op
            .any_block(|blk| blk.result == needle || uses_id_outside(&blk.body, needle, skip))
        {
            return true;
        }
    }
    false
}

fn collect_defined(body: &[Instruction], out: &mut BTreeSet<u32>) {
    for inst in body {
        out.insert(inst.id.0);
        inst.op
            .for_each_block(|blk| collect_defined(&blk.body, out));
    }
}

/// Remaps direct value operands on non-block, non-input-shifted ops.
fn remap_simple_op(op: &mut Op, map: &impl Fn(ValueId) -> ValueId) {
    match op {
        Op::Unary(_, a) => *a = map(*a),
        Op::Binary(_, a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        Op::Construct(parts) | Op::Intrinsic(_, parts) => {
            for p in parts {
                *p = map(*p);
            }
        }
        Op::Extract(a, _) => *a = map(*a),
        Op::Subscript(a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        Op::Key(a) | Op::Typed(a) | Op::Button(a) | Op::Stick(a) | Op::Spend(a) => *a = map(*a),
        _ => {}
    }
}
