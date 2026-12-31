//! Structured linear-scan register and stack-frame allocator for x86-64
//! (SysV AMD64 on macOS/Linux and Microsoft x64 ABI on Windows).
//!
//! Register partition:
//! - Pinned invariants (callee-saved on BOTH SysV & Win64, never allocated):
//!   `R12 = ctx`, `R13 = views`, `R14 = params`, `R15 = out_ptr`
//! - Dedicated scratch registers (never allocated):
//!   GPRs `RAX`, `RCX` (shift CL), `RDX` (mul/div), `R11` (addr/const scratch)
//!   XMMs `XMM0` (C-ABI ret / `BLENDVPS` mask), `XMM14`, `XMM15`
//! - Allocatable pools:
//!   - SysV AMD64: callee GPR `[RBX]`, caller GPR `[RSI, RDI, R8, R9, R10]`,
//!     caller XMM `[XMM1..XMM13]` (13 regs, zero prologue save cost)
//!   - Win64 ABI: callee GPR `[RBX, RSI, RDI]`, caller GPR `[R8, R9, R10]`,
//!     callee XMM `[XMM6..XMM13]`, caller XMM `[XMM1..XMM5]`
//! - Frame layout reserves `[RSP + 0..OUTGOING_ARG_BYTES]` (96 B on Win64, 0 on
//!   SysV) so C-ABI calls never adjust `RSP`.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{BinaryOp, Function, Instruction, Intrinsic, Mode, Module, Op};

use super::asm::{Asm, CpuFeatures, Reg, Xmm};
use crate::layout::{self, Lane, field_offset};
use crate::native::analysis::{
    RowInvariantPlan, collect_const_fn_words, collect_types, scalar_if_is_select_safe,
};

/// Reserved outgoing C-ABI shadow + stack-arg area at `[RSP + 0..OUTGOING_ARG_BYTES]`.
/// Windows x64 requires 32 B shadow space + up to 7 stack args (`entelechy_jit_filtered`).
pub(crate) const OUTGOING_ARG_BYTES: u32 = if cfg!(target_os = "windows") { 96 } else { 0 };

/// Where one SSA scalar lane lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loc {
    /// Physical general-purpose register (`r32` for `I32`, `r64` for `I64`).
    Gpr(Reg),
    /// Physical SSE register (`SS` for `F32`, `SD` for `F64`).
    Fpr(Xmm),
    /// Fixed byte offset relative to `RSP` (`[RSP + off]`).
    Stack(i32),
    /// Compile-time 32-bit scalar literal (`I32` or `F32` bit pattern).
    Const32(u32),
}

/// Complete allocation plan for one compiled x86-64 scalar function.
pub(crate) struct RegPlan {
    pub(crate) values: Vec<Vec<(Loc, Lane)>>,
    pub(crate) aliased: Vec<bool>,
    pub(crate) loop_idx: HashMap<u32, Loc>,
    pub(crate) loop_limit: HashMap<u32, Loc>,
    pub(crate) array_slots: HashMap<u32, i32>,
    pub(crate) used_callee_gprs: Vec<Reg>,
    pub(crate) used_callee_fprs: Vec<Xmm>,
    pub(crate) local_bytes: u32,
    pub(crate) has_calls: bool,
}

#[cfg(target_os = "windows")]
const CALLEE_GPRS: [Reg; 3] = [Reg::RBX, Reg::RSI, Reg::RDI];
#[cfg(not(target_os = "windows"))]
const CALLEE_GPRS: [Reg; 1] = [Reg::RBX];

#[cfg(target_os = "windows")]
const CALLER_GPRS: [Reg; 3] = [Reg::R8, Reg::R9, Reg::R10];
#[cfg(not(target_os = "windows"))]
const CALLER_GPRS: [Reg; 5] = [Reg::RSI, Reg::RDI, Reg::R8, Reg::R9, Reg::R10];

#[cfg(target_os = "windows")]
const CALLEE_FPRS: [Xmm; 8] = [
    Xmm::XMM6,
    Xmm::XMM7,
    Xmm::XMM8,
    Xmm::XMM9,
    Xmm::XMM10,
    Xmm::XMM11,
    Xmm::XMM12,
    Xmm::XMM13,
];
#[cfg(not(target_os = "windows"))]
const CALLEE_FPRS: [Xmm; 0] = [];

#[cfg(target_os = "windows")]
const CALLER_FPRS: [Xmm; 5] = [Xmm::XMM1, Xmm::XMM2, Xmm::XMM3, Xmm::XMM4, Xmm::XMM5];
#[cfg(not(target_os = "windows"))]
const CALLER_FPRS: [Xmm; 13] = [
    Xmm::XMM1,
    Xmm::XMM2,
    Xmm::XMM3,
    Xmm::XMM4,
    Xmm::XMM5,
    Xmm::XMM6,
    Xmm::XMM7,
    Xmm::XMM8,
    Xmm::XMM9,
    Xmm::XMM10,
    Xmm::XMM11,
    Xmm::XMM12,
    Xmm::XMM13,
];

impl Lane {
    #[inline]
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Lane::F32 | Lane::F64)
    }

    #[inline]
    pub(crate) fn is_wide(self) -> bool {
        matches!(self, Lane::I64 | Lane::F64)
    }
}

#[derive(Clone, Copy, Debug)]
enum VRegTarget {
    Value { id: u32, lane: usize },
    LoopIdx { id: u32 },
    LoopLimit { id: u32 },
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    target: VRegTarget,
    lane: Lane,
    start: u32,
    end: u32,
    crosses_call: bool,
    weight: u32,
}

/// Returns `true` if lowering `inst` may invoke an external C-ABI helper or
/// internal IR function (clobbering caller-saved registers).
pub(crate) fn op_may_call(module: &Module, inst: &Instruction, arg_types: &[Type]) -> bool {
    match &inst.op {
        Op::Call(..)
        | Op::AtLinear(..)
        | Op::AtFiltered { .. }
        | Op::Key(..)
        | Op::Typed(..)
        | Op::Button(..)
        | Op::PointerDown
        | Op::Emit(..) => true,
        Op::Put(input, address, _) => {
            let port = &module.manifest.inputs[*input as usize];
            let is_memory = module.manifest.memories.contains(&port.name);
            let enc = port.ty.schema.uniform_encoding().unwrap_or(Encoding::Word);
            let inline_wide = port.ty.schema.is_wide() && !layout::holds_wide(module, inst.ty);
            let inline_narrow = matches!(
                enc,
                Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
            ) && inst.ty.is_int_kind();
            let addr_is_int = arg_types
                .get(address.0 as usize)
                .is_some_and(|t| *t == Type::Int);
            !(is_memory && addr_is_int && (inline_wide || inline_narrow))
        }
        Op::Sample(input) | Op::At(input, _) | Op::Part { input, .. } => {
            module.manifest.inputs[*input as usize]
                .ty
                .schema
                .uniform_encoding()
                == Some(Encoding::F16)
        }
        Op::Binary(BinaryOp::Rem, a, _) => {
            let ta = arg_types.get(a.0 as usize).copied().unwrap_or(Type::Float);
            !ta.is_int_kind()
        }
        Op::Intrinsic(intrinsic, _) => {
            if matches!(intrinsic, Intrinsic::Fma) {
                !CpuFeatures::host().fma
            } else {
                matches!(
                    intrinsic,
                    Intrinsic::Sin
                        | Intrinsic::Cos
                        | Intrinsic::Tan
                        | Intrinsic::Asin
                        | Intrinsic::Acos
                        | Intrinsic::Atan
                        | Intrinsic::Exp
                        | Intrinsic::Log
                        | Intrinsic::Exp2
                        | Intrinsic::Log2
                        | Intrinsic::Sinh
                        | Intrinsic::Cosh
                        | Intrinsic::Tanh
                        | Intrinsic::Pow
                        | Intrinsic::Atan2
                )
            }
        }
        _ => false,
    }
}

/// Computes liveness and runs linear-scan allocation over `function`.
pub(crate) fn allocate(
    module: &Module,
    function: &Function,
    row_inv: Option<&RowInvariantPlan>,
) -> RegPlan {
    let slots = function.slot_count();
    let mut types = vec![Type::Float; slots];
    collect_types(&function.body, &mut types);
    let mut subscript_targets = HashSet::new();
    collect_subscript_targets(&function.body, &mut subscript_targets);
    let const_fn_words = collect_const_fn_words(module);

    let mut value_lanes: Vec<Vec<Lane>> = vec![Vec::new(); slots];
    let mut def_pos: Vec<u32> = vec![u32::MAX; slots];
    let mut last_use: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut lane_weight: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut alias_of: Vec<Option<Vec<(u32, usize)>>> = vec![None; slots];
    let mut call_positions: Vec<u32> = Vec::new();
    let mut loop_meta: Vec<(u32, u32, u32, bool, u32)> = Vec::new();
    let mut each_meta: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut stack_only: Vec<bool> = vec![false; slots];
    let mut const32_vals: Vec<Option<Vec<u32>>> = vec![None; slots];
    let mut array_slot_sizes: Vec<(u32, u32)> = Vec::new();

    struct Walk<'a> {
        module: &'a Module,
        types: &'a [Type],
        subscript_targets: &'a HashSet<u32>,
        const_fn_words: &'a [Option<Vec<u32>>],
        pos: u32,
        value_lanes: &'a mut [Vec<Lane>],
        def_pos: &'a mut [u32],
        last_use: &'a mut [Vec<u32>],
        lane_weight: &'a mut [Vec<u32>],
        alias_of: &'a mut [Option<Vec<(u32, usize)>>],
        call_positions: &'a mut Vec<u32>,
        loop_meta: &'a mut Vec<(u32, u32, u32, bool, u32)>,
        each_meta: &'a mut Vec<(u32, u32, u32, u32)>,
        stack_only: &'a mut [bool],
        const32_vals: &'a mut [Option<Vec<u32>>],
        array_slot_sizes: &'a mut Vec<(u32, u32)>,
        loop_stack: Vec<u32>,
    }

    impl Walk<'_> {
        #[inline]
        fn resolve_lane(&self, id: u32, lane: usize) -> (u32, usize) {
            if let Some(roots) = &self.alias_of[id as usize] {
                roots[lane]
            } else {
                (id, lane)
            }
        }

        #[inline]
        fn weight_for(depth: u32, cond_depth: u32) -> u32 {
            let base = 1u32.checked_shl(depth.min(6)).unwrap_or(64);
            if cond_depth > 0 {
                (base >> 1).max(1)
            } else {
                base
            }
        }

        fn use_val(&mut self, id: entelechy_ir::ValueId, depth: u32, cond_depth: u32) {
            let idx = id.0 as usize;
            if idx >= self.last_use.len() {
                return;
            }
            let boost = Self::weight_for(depth, cond_depth);
            if let Some(roots) = self.alias_of[idx].clone() {
                for (rid, rlane) in roots {
                    let r = rid as usize;
                    if let Some(lu) = self.last_use[r].get_mut(rlane) {
                        *lu = (*lu).max(self.pos);
                    }
                    if let Some(w) = self.lane_weight[r].get_mut(rlane) {
                        *w = w.saturating_add(boost);
                    }
                }
            } else {
                for lu in &mut self.last_use[idx] {
                    *lu = (*lu).max(self.pos);
                }
                for w in &mut self.lane_weight[idx] {
                    *w = w.saturating_add(boost);
                }
            }
        }

        fn def_val(&mut self, id: entelechy_ir::ValueId, lanes: Vec<Lane>, weight: u32) {
            let idx = id.0 as usize;
            let n = lanes.len();
            self.value_lanes[idx] = lanes;
            self.def_pos[idx] = self.pos;
            self.last_use[idx].resize(n, self.pos);
            for lu in &mut self.last_use[idx] {
                *lu = (*lu).max(self.pos);
            }
            self.lane_weight[idx].resize(n, weight);
            for w in &mut self.lane_weight[idx] {
                *w = (*w).max(weight);
            }
        }

        fn is_coalesceable_tail(&self, inst: &Instruction, is_loop_carried: bool) -> bool {
            if self.subscript_targets.contains(&inst.id.0) {
                return false;
            }
            match &inst.op {
                Op::If {
                    then, otherwise, ..
                } => {
                    if !is_loop_carried {
                        return true;
                    }
                    let nlanes = layout::lanes(self.module, inst.ty).len();
                    !(nlanes <= 4
                        && scalar_if_is_select_safe(
                            &then.body,
                            &otherwise.body,
                            self.types,
                            CpuFeatures::host().fma,
                        ))
                }
                Op::Match { .. } => true,
                _ => false,
            }
        }

        fn walk_block_into(
            &mut self,
            block: &entelechy_ir::Block,
            depth: u32,
            cond_depth: u32,
            target_root: Option<(u32, bool)>,
        ) {
            let tail_target = target_root.filter(|&(_, is_loop_carried)| {
                block.body.last().is_some_and(|last| {
                    last.id == block.result && self.is_coalesceable_tail(last, is_loop_carried)
                })
            });
            if let Some((root_id, is_loop_carried)) = tail_target {
                let split = block.body.len() - 1;
                self.walk_slice(&block.body[..split], depth, cond_depth, None, None);
                self.walk_slice(
                    &block.body[split..],
                    depth,
                    cond_depth,
                    None,
                    Some((root_id, is_loop_carried)),
                );
            } else {
                self.walk_slice(&block.body, depth, cond_depth, None, None);
            }
            self.use_val(block.result, depth, cond_depth);
        }

        fn walk_body(&mut self, body: &[Instruction], depth: u32, cond_depth: u32) {
            self.walk_slice(body, depth, cond_depth, None, None);
        }

        fn walk_slice(
            &mut self,
            body: &[Instruction],
            depth: u32,
            cond_depth: u32,
            coord_yz: Option<&HashMap<u32, (u32, bool)>>,
            coalesce_dst: Option<(u32, bool)>,
        ) {
            let base_w = Self::weight_for(depth, cond_depth);
            for inst in body {
                let id = inst.id;
                let lanes = layout::lanes(self.module, inst.ty);
                let nlanes = lanes.len();
                let idx = id.0 as usize;
                let sub_target = self.subscript_targets.contains(&id.0);

                if coord_yz.is_some_and(|m| m.contains_key(&id.0)) {
                    self.pos += 1;
                    self.def_val(id, lanes, base_w);
                    continue;
                }

                // Zero-copy SSA aliasing for `Carried`, `Extract`, and non-converting `Construct`.
                if !sub_target && !lanes.is_empty() {
                    match &inst.op {
                        Op::Carried => {
                            if let Some(&loop_id) = self.loop_stack.last() {
                                let roots: Vec<(u32, usize)> = (0..lanes.len())
                                    .map(|k| self.resolve_lane(loop_id, k))
                                    .collect();
                                self.value_lanes[idx] = lanes;
                                self.alias_of[idx] = Some(roots);
                                continue;
                            }
                        }
                        Op::Extract(source, component) => {
                            let (start, n) = match self.types[source.0 as usize] {
                                Type::Struct(si) => (
                                    field_offset(self.module, si, *component as usize),
                                    lanes.len(),
                                ),
                                other if other.order().is_some() => {
                                    let n = usize::from(other.order().unwrap_or(1));
                                    (*component as usize * n, n)
                                }
                                _ => (*component as usize, 1),
                            };
                            let roots: Vec<(u32, usize)> = (start..start + n)
                                .map(|k| self.resolve_lane(source.0, k))
                                .collect();
                            self.value_lanes[idx] = lanes;
                            self.alias_of[idx] = Some(roots);
                            continue;
                        }
                        Op::Construct(parts) => {
                            let needs_cvt = inst.ty.components().is_some()
                                && parts.iter().any(|p| {
                                    matches!(self.types[p.0 as usize], Type::Int | Type::Bool)
                                });
                            if !needs_cvt {
                                let mut roots = Vec::with_capacity(lanes.len());
                                for p in parts {
                                    let plen = self.value_lanes[p.0 as usize].len();
                                    for k in 0..plen {
                                        roots.push(self.resolve_lane(p.0, k));
                                    }
                                }
                                if roots.len() == lanes.len() {
                                    self.value_lanes[idx] = lanes;
                                    self.alias_of[idx] = Some(roots);
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                self.pos += 1;
                match &inst.op {
                    Op::Const(v)
                        if !sub_target
                            && !lanes.is_empty()
                            && lanes.iter().all(|l| !l.is_wide()) =>
                    {
                        self.const32_vals[idx] = Some(v.words());
                        self.def_val(id, lanes, base_w);
                        continue;
                    }
                    Op::Call(callee, args)
                        if args.is_empty()
                            && !sub_target
                            && !lanes.is_empty()
                            && lanes.iter().all(|l| !l.is_wide())
                            && self.const_fn_words[*callee as usize].is_some() =>
                    {
                        self.const32_vals[idx] = self.const_fn_words[*callee as usize].clone();
                        self.def_val(id, lanes, base_w);
                        continue;
                    }
                    Op::Unary(_, a)
                    | Op::Extract(a, _)
                    | Op::At(_, a)
                    | Op::AtLinear(_, a)
                    | Op::Stick(a)
                    | Op::Key(a)
                    | Op::Typed(a)
                    | Op::Button(a)
                    | Op::Emit(a) => {
                        self.use_val(*a, depth, cond_depth);
                    }
                    Op::Part { at, path, .. } => {
                        if let Some(a) = at {
                            self.use_val(*a, depth, cond_depth);
                        }
                        for step in path {
                            if let entelechy_ir::Step::Index(i) = step {
                                self.use_val(*i, depth, cond_depth);
                            }
                        }
                    }
                    Op::AtFiltered { at, lod, grad, .. } => {
                        self.use_val(*at, depth, cond_depth);
                        if let Some(l) = lod {
                            self.use_val(*l, depth, cond_depth);
                        }
                        if let Some((dx, dy)) = grad {
                            self.use_val(*dx, depth, cond_depth);
                            self.use_val(*dy, depth, cond_depth);
                        }
                    }
                    Op::Binary(_, a, b) | Op::Subscript(a, b) => {
                        self.use_val(*a, depth, cond_depth);
                        self.use_val(*b, depth, cond_depth);
                    }
                    Op::Put(_, a, b) => {
                        self.use_val(*a, depth, cond_depth);
                        self.use_val(*b, depth, cond_depth);
                    }
                    Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
                        for p in parts {
                            self.use_val(*p, depth, cond_depth);
                        }
                    }
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    } => {
                        self.use_val(*condition, depth, cond_depth);
                        let is_select = nlanes <= 4
                            && scalar_if_is_select_safe(
                                &then.body,
                                &otherwise.body,
                                self.types,
                                CpuFeatures::host().fma,
                            );
                        let (child_root, coalesced) = if let Some((root_id, is_lc)) = coalesce_dst
                            && nlanes > 0
                        {
                            let roots: Vec<(u32, usize)> =
                                (0..nlanes).map(|k| self.resolve_lane(root_id, k)).collect();
                            self.value_lanes[idx] = lanes;
                            self.alias_of[idx] = Some(roots);
                            (
                                if is_select {
                                    None
                                } else {
                                    Some((root_id, is_lc))
                                },
                                true,
                            )
                        } else {
                            self.pos += 1;
                            self.def_val(id, lanes, base_w);
                            (
                                if is_select || sub_target {
                                    None
                                } else {
                                    Some((id.0, false))
                                },
                                false,
                            )
                        };
                        self.pos += 1;
                        let branch_cd = cond_depth.saturating_add(1);
                        self.walk_block_into(then, depth, branch_cd, child_root);
                        self.pos += 1;
                        self.walk_block_into(otherwise, depth, branch_cd, child_root);
                        if is_select {
                            self.use_val(then.result, depth, branch_cd);
                            self.use_val(*condition, depth, cond_depth);
                        }
                        self.pos += 1;
                        if !coalesced {
                            for lu in &mut self.last_use[idx] {
                                *lu = (*lu).max(self.pos);
                            }
                        }
                        continue;
                    }
                    Op::Match {
                        scrutinee,
                        arms,
                        otherwise,
                    } => {
                        self.use_val(*scrutinee, depth, cond_depth);
                        let (child_root, coalesced) = if let Some((root_id, is_lc)) = coalesce_dst
                            && nlanes > 0
                        {
                            let roots: Vec<(u32, usize)> =
                                (0..nlanes).map(|k| self.resolve_lane(root_id, k)).collect();
                            self.value_lanes[idx] = lanes;
                            self.alias_of[idx] = Some(roots);
                            (Some((root_id, is_lc)), true)
                        } else {
                            self.pos += 1;
                            self.def_val(id, lanes, base_w);
                            ((!sub_target).then_some((id.0, false)), false)
                        };
                        self.pos += 1;
                        // Keep full loop weight inside `Match` arms (emulator opcode dispatch
                        // executes one arm on 100% of iterations).
                        for (_, arm) in arms {
                            self.walk_block_into(arm, depth, cond_depth, child_root);
                            self.pos += 1;
                        }
                        self.walk_block_into(otherwise, depth, cond_depth, child_root);
                        self.pos += 1;
                        if !coalesced {
                            for lu in &mut self.last_use[idx] {
                                *lu = (*lu).max(self.pos);
                            }
                        }
                        continue;
                    }
                    Op::Loop {
                        bound,
                        init,
                        until,
                        body,
                        ..
                    } => {
                        let loop_start = self.pos;
                        if let Some(b) = bound {
                            self.use_val(*b, depth, cond_depth);
                        }
                        self.use_val(*init, depth, cond_depth);
                        let carry_w = base_w.saturating_add(4u32 << depth.min(4));
                        self.def_val(id, lanes, carry_w);
                        self.loop_stack.push(id.0);
                        self.pos += 1;
                        if let Some(u) = until {
                            self.walk_body(&u.body, depth + 1, cond_depth);
                            self.use_val(u.result, depth + 1, cond_depth);
                            self.pos += 1;
                        }
                        let loop_target = (!sub_target).then_some((id.0, true));
                        self.walk_block_into(body, depth + 1, cond_depth, loop_target);
                        self.pos += 1;
                        let loop_end = self.pos;
                        self.loop_stack.pop();
                        self.loop_meta.push((
                            id.0,
                            loop_start,
                            loop_end,
                            bound.is_some(),
                            depth + 1,
                        ));
                        for slot in 0..self.def_pos.len() {
                            if self.def_pos[slot] < loop_start {
                                for lu in &mut self.last_use[slot] {
                                    if *lu >= loop_start {
                                        *lu = (*lu).max(loop_end);
                                    }
                                }
                            }
                        }
                        for lu in &mut self.last_use[idx] {
                            *lu = (*lu).max(loop_end);
                        }
                        continue;
                    }
                    Op::Each { body, .. } | Op::Lanes { body } => {
                        let loop_start = self.pos;
                        self.stack_only[idx] = true;
                        let total_bytes = layout::byte_size(&lanes);
                        self.array_slot_sizes.push((id.0, total_bytes));
                        self.def_val(id, lanes, base_w);
                        self.pos += 1;
                        self.walk_body(&body.body, depth + 1, cond_depth);
                        self.use_val(body.result, depth + 1, cond_depth);
                        self.pos += 1;
                        let loop_end = self.pos;
                        self.each_meta.push((id.0, loop_start, loop_end, depth + 1));
                        for slot in 0..self.def_pos.len() {
                            if self.def_pos[slot] < loop_start {
                                for lu in &mut self.last_use[slot] {
                                    if *lu >= loop_start {
                                        *lu = (*lu).max(loop_end);
                                    }
                                }
                            }
                        }
                        for lu in &mut self.last_use[idx] {
                            *lu = (*lu).max(loop_end);
                        }
                        continue;
                    }
                    Op::Spend(loop_val) => {
                        let p = self.pos;
                        for (lid, _, end, _, _) in self.loop_meta.iter_mut() {
                            if *lid == loop_val.0 {
                                *end = (*end).max(p);
                            }
                        }
                    }
                    _ => {}
                }

                if op_may_call(self.module, inst, self.types) {
                    self.pos += 1;
                    self.call_positions.push(self.pos);
                    self.pos += 1;
                    let is_fma_call = matches!(&inst.op, Op::Intrinsic(Intrinsic::Fma, _))
                        && !CpuFeatures::host().fma;
                    let multi_call = (is_fma_call
                        || matches!(
                            &inst.op,
                            Op::Intrinsic(
                                Intrinsic::Sin
                                    | Intrinsic::Cos
                                    | Intrinsic::Tan
                                    | Intrinsic::Asin
                                    | Intrinsic::Acos
                                    | Intrinsic::Atan
                                    | Intrinsic::Exp
                                    | Intrinsic::Log
                                    | Intrinsic::Exp2
                                    | Intrinsic::Log2
                                    | Intrinsic::Sinh
                                    | Intrinsic::Cosh
                                    | Intrinsic::Tanh
                                    | Intrinsic::Pow
                                    | Intrinsic::Atan2,
                                _
                            ) | Op::Binary(BinaryOp::Rem, ..)
                                | Op::Sample(_)
                                | Op::At(..)
                                | Op::Part { .. }
                        ))
                        && lanes.len() > 1;
                    if multi_call {
                        match &inst.op {
                            Op::Binary(_, a, b) => {
                                self.use_val(*a, depth, cond_depth);
                                self.use_val(*b, depth, cond_depth);
                            }
                            Op::Intrinsic(_, parts) => {
                                for p in parts {
                                    self.use_val(*p, depth, cond_depth);
                                }
                            }
                            _ => {}
                        }
                        self.def_val(id, lanes, base_w);
                        self.pos += 1;
                        self.call_positions.push(self.pos);
                        self.pos += 1;
                        for lu in &mut self.last_use[idx] {
                            *lu = (*lu).max(self.pos);
                        }
                        continue;
                    }
                }
                if sub_target {
                    self.stack_only[idx] = true;
                }
                self.def_val(id, lanes, base_w);
            }
        }
    }

    let mut walk = Walk {
        module,
        types: &types,
        subscript_targets: &subscript_targets,
        const_fn_words: &const_fn_words,
        pos: 0,
        value_lanes: &mut value_lanes,
        def_pos: &mut def_pos,
        last_use: &mut last_use,
        lane_weight: &mut lane_weight,
        alias_of: &mut alias_of,
        call_positions: &mut call_positions,
        loop_meta: &mut loop_meta,
        each_meta: &mut each_meta,
        stack_only: &mut stack_only,
        const32_vals: &mut const32_vals,
        array_slot_sizes: &mut array_slot_sizes,
        loop_stack: Vec::new(),
    };
    if let Some(ri) = row_inv
        && !ri.hoisted.is_empty()
    {
        for inst in &function.body {
            if ri.hoisted.contains(&inst.id.0) {
                walk.walk_slice(std::slice::from_ref(inst), 0, 0, Some(&ri.coord_yz), None);
            }
        }
        walk.pos += 1;
        let row_loop_start = walk.pos;
        for inst in &function.body {
            if !ri.hoisted.contains(&inst.id.0) {
                walk.walk_slice(std::slice::from_ref(inst), 1, 0, None, None);
            }
        }
        walk.pos += 1;
        for res in &function.results {
            walk.use_val(*res, 1, 0);
        }
        let row_loop_end = walk.pos;
        for slot in 0..walk.def_pos.len() {
            if walk.def_pos[slot] < row_loop_start {
                for lu in &mut walk.last_use[slot] {
                    if *lu >= row_loop_start {
                        *lu = (*lu).max(row_loop_end);
                    }
                }
            }
        }
    } else {
        walk.walk_body(&function.body, 0, 0);
        walk.pos += 1;
        for res in &function.results {
            walk.use_val(*res, 0, 0);
        }
    }

    let mut local_bytes = OUTGOING_ARG_BYTES;
    let mut alloc_stack = |bytes: u32, align: u32| -> i32 {
        let mask = align - 1;
        local_bytes = (local_bytes + mask) & !mask;
        let off = local_bytes as i32;
        local_bytes += bytes;
        off
    };

    let mut array_slots = HashMap::new();
    for (id, bytes) in &array_slot_sizes {
        let off = alloc_stack((*bytes).max(4), 8);
        array_slots.insert(*id, off);
    }

    let crosses_call = |start: u32, end: u32| -> bool {
        if start >= end || call_positions.is_empty() {
            return false;
        }
        let idx = call_positions.partition_point(|&c| c <= start);
        call_positions.get(idx).is_some_and(|&c| c < end)
    };

    let mut values: Vec<Vec<(Loc, Lane)>> = vec![Vec::new(); slots];
    let mut gpr_intervals: Vec<Interval> = Vec::new();
    let mut fpr_intervals: Vec<Interval> = Vec::new();

    for id in 0..slots {
        if alias_of[id].is_some() {
            continue;
        }
        let lanes = &value_lanes[id];
        if lanes.is_empty() {
            continue;
        }
        if let Some(words) = &const32_vals[id] {
            values[id] = lanes
                .iter()
                .zip(words)
                .map(|(&lane, &w)| (Loc::Const32(w), lane))
                .collect();
            continue;
        }
        if stack_only[id] {
            let base = if let Some(&off) = array_slots.get(&(id as u32)) {
                off
            } else {
                alloc_stack(layout::byte_size(lanes).max(4), 8)
            };
            let mut off = 0i32;
            let mut locs = Vec::with_capacity(lanes.len());
            for &lane in lanes {
                locs.push((Loc::Stack(base + off), lane));
                off += lane.bytes() as i32;
            }
            values[id] = locs;
            continue;
        }

        values[id] = lanes.iter().map(|&l| (Loc::Stack(0), l)).collect();
        let start = def_pos[id];
        for (lane_idx, &lane) in lanes.iter().enumerate() {
            let end = last_use[id]
                .get(lane_idx)
                .copied()
                .unwrap_or(start)
                .max(start);
            let weight = lane_weight[id].get(lane_idx).copied().unwrap_or(1);
            let iv = Interval {
                target: VRegTarget::Value {
                    id: id as u32,
                    lane: lane_idx,
                },
                lane,
                start,
                end,
                crosses_call: crosses_call(start, end),
                weight,
            };
            if lane.is_float() {
                fpr_intervals.push(iv);
            } else {
                gpr_intervals.push(iv);
            }
        }
    }

    for &(id, start, end, has_bound, depth) in &loop_meta {
        let w = 16u32.checked_shl(depth.min(4)).unwrap_or(256);
        gpr_intervals.push(Interval {
            target: VRegTarget::LoopIdx { id },
            lane: Lane::I32,
            start,
            end,
            crosses_call: crosses_call(start, end),
            weight: w,
        });
        if has_bound {
            gpr_intervals.push(Interval {
                target: VRegTarget::LoopLimit { id },
                lane: Lane::I32,
                start,
                end,
                crosses_call: crosses_call(start, end),
                weight: w / 2,
            });
        }
    }
    for &(id, start, end, depth) in &each_meta {
        let w = 16u32.checked_shl(depth.min(4)).unwrap_or(256);
        gpr_intervals.push(Interval {
            target: VRegTarget::LoopIdx { id },
            lane: Lane::I32,
            start,
            end,
            crosses_call: crosses_call(start, end),
            weight: w,
        });
    }

    let mut loop_idx = HashMap::new();
    let mut loop_limit = HashMap::new();
    let mut assign = |target: VRegTarget, loc: Loc| match target {
        VRegTarget::Value { id, lane } => values[id as usize][lane].0 = loc,
        VRegTarget::LoopIdx { id } => {
            loop_idx.insert(id, loc);
        }
        VRegTarget::LoopLimit { id } => {
            loop_limit.insert(id, loc);
        }
    };

    let used_callee_gprs = linear_scan(
        gpr_intervals,
        &CALLEE_GPRS,
        &CALLER_GPRS,
        Loc::Gpr,
        &mut alloc_stack,
        &mut assign,
    );
    let used_callee_fprs = linear_scan(
        fpr_intervals,
        &CALLEE_FPRS,
        &CALLER_FPRS,
        Loc::Fpr,
        &mut alloc_stack,
        &mut assign,
    );

    let mut aliased = vec![false; slots];
    for (id, roots_opt) in alias_of.iter().enumerate() {
        if let Some(roots) = roots_opt {
            aliased[id] = true;
            values[id] = roots
                .iter()
                .map(|&(rid, rlane)| values[rid as usize][rlane])
                .collect();
        }
    }

    let _ = Mode::Map;
    RegPlan {
        values,
        aliased,
        loop_idx,
        loop_limit,
        array_slots,
        used_callee_gprs,
        used_callee_fprs,
        local_bytes,
        has_calls: !call_positions.is_empty(),
    }
}

fn linear_scan<R: Copy + Eq>(
    mut intervals: Vec<Interval>,
    callee_pool: &[R],
    caller_pool: &[R],
    wrap: fn(R) -> Loc,
    alloc_stack: &mut impl FnMut(u32, u32) -> i32,
    assign: &mut impl FnMut(VRegTarget, Loc),
) -> Vec<R> {
    intervals.sort_by_key(|iv| (iv.start, std::cmp::Reverse(iv.weight)));
    let mut free_callee: Vec<R> = callee_pool.iter().rev().copied().collect();
    let mut free_caller: Vec<R> = caller_pool.iter().rev().copied().collect();
    let mut active: Vec<(Interval, R, bool)> = Vec::new();
    let mut used_callee: Vec<R> = Vec::new();

    for iv in intervals {
        let mut i = 0;
        while i < active.len() {
            if active[i].0.end < iv.start {
                let (_, reg, is_callee) = active.swap_remove(i);
                if is_callee {
                    free_callee.push(reg);
                } else {
                    free_caller.push(reg);
                }
            } else {
                i += 1;
            }
        }

        let picked = if iv.crosses_call {
            free_callee.pop().map(|r| (r, true))
        } else {
            free_caller
                .pop()
                .map(|r| (r, false))
                .or_else(|| free_callee.pop().map(|r| (r, true)))
        };

        if let Some((reg, is_callee)) = picked {
            if is_callee && !used_callee.contains(&reg) {
                used_callee.push(reg);
            }
            active.push((iv, reg, is_callee));
            assign(iv.target, wrap(reg));
        } else {
            let victim = active
                .iter()
                .enumerate()
                .filter(|(_, (act, _, is_callee))| {
                    (!iv.crosses_call || *is_callee) && act.weight < iv.weight
                })
                .min_by_key(|(_, (act, _, _))| (act.weight, std::cmp::Reverse(act.end)))
                .map(|(idx, _)| idx);

            if let Some(vidx) = victim {
                let (v_iv, reg, is_callee) = active.swap_remove(vidx);
                let sz = v_iv.lane.bytes();
                let off = alloc_stack(sz, sz);
                assign(v_iv.target, Loc::Stack(off));
                active.push((iv, reg, is_callee));
                assign(iv.target, wrap(reg));
            } else {
                let sz = iv.lane.bytes();
                let off = alloc_stack(sz, sz);
                assign(iv.target, Loc::Stack(off));
            }
        }
    }
    used_callee
}

fn collect_subscript_targets(body: &[Instruction], targets: &mut HashSet<u32>) {
    for inst in body {
        if let Op::Subscript(array, _) = &inst.op {
            targets.insert(array.0);
        }
        inst.op
            .for_each_block(|block| collect_subscript_targets(&block.body, targets));
    }
}

// -----------------------------------------------------------------------------
// Location Load / Store / Parallel-Move Helpers
// -----------------------------------------------------------------------------

#[inline]
pub(crate) fn load_gpr(asm: &mut Asm, dst: Reg, src: Loc, lane: Lane) {
    match src {
        Loc::Gpr(r) if r == dst => {}
        Loc::Gpr(r) => asm.mov_rr(lane.is_wide(), dst, r),
        Loc::Stack(off) => asm.mov_rm(lane.is_wide(), dst, Reg::RSP, off),
        Loc::Const32(bits) => asm.mov_imm32(dst, bits),
        Loc::Fpr(v) => {
            if lane.is_wide() {
                asm.movq_r_xmm(dst, v);
            } else {
                asm.movd_r_xmm(dst, v);
            }
        }
    }
}

#[inline]
pub(crate) fn read_gpr(asm: &mut Asm, src: Loc, lane: Lane, scratch: Reg) -> Reg {
    match src {
        Loc::Gpr(r) => r,
        other => {
            load_gpr(asm, scratch, other, lane);
            scratch
        }
    }
}

#[inline]
pub(crate) fn dst_gpr(dst: Loc, scratch: Reg) -> Reg {
    match dst {
        Loc::Gpr(r) => r,
        _ => scratch,
    }
}

#[inline]
pub(crate) fn commit_gpr(asm: &mut Asm, dst: Loc, reg: Reg, lane: Lane) {
    match dst {
        Loc::Gpr(r) if r == reg => {}
        _ => store_gpr(asm, dst, reg, lane),
    }
}

#[inline]
pub(crate) fn store_gpr(asm: &mut Asm, dst: Loc, src: Reg, lane: Lane) {
    match dst {
        Loc::Gpr(r) if r == src => {}
        Loc::Gpr(r) => asm.mov_rr(lane.is_wide(), r, src),
        Loc::Stack(off) => asm.mov_mr(lane.is_wide(), Reg::RSP, off, src),
        Loc::Fpr(v) => {
            if lane.is_wide() {
                asm.movq_xmm_r(v, src);
            } else {
                asm.movd_xmm_r(v, src);
            }
        }
        Loc::Const32(_) => unreachable!("cannot store into Const32"),
    }
}

#[inline]
pub(crate) fn load_fpr(asm: &mut Asm, dst: Xmm, src: Loc, lane: Lane) {
    match src {
        Loc::Fpr(v) if v == dst => {}
        Loc::Fpr(v) => asm.movaps_rr(dst, v),
        Loc::Stack(off) => {
            if lane.is_wide() {
                asm.movsd_rm(dst, Reg::RSP, off);
            } else {
                asm.movss_rm(dst, Reg::RSP, off);
            }
        }
        Loc::Const32(bits) => {
            if bits == 0 {
                asm.pxor(dst, dst);
            } else {
                asm.mov_imm32(Reg::R11, bits);
                asm.movd_xmm_r(dst, Reg::R11);
            }
        }
        Loc::Gpr(r) => {
            if lane.is_wide() {
                asm.movq_xmm_r(dst, r);
            } else {
                asm.movd_xmm_r(dst, r);
            }
        }
    }
}

#[inline]
pub(crate) fn read_fpr(asm: &mut Asm, src: Loc, lane: Lane, scratch: Xmm) -> Xmm {
    match src {
        Loc::Fpr(v) => v,
        other => {
            load_fpr(asm, scratch, other, lane);
            scratch
        }
    }
}

#[inline]
pub(crate) fn dst_fpr(dst: Loc, scratch: Xmm) -> Xmm {
    match dst {
        Loc::Fpr(v) => v,
        _ => scratch,
    }
}

#[inline]
pub(crate) fn commit_fpr(asm: &mut Asm, dst: Loc, reg: Xmm, lane: Lane) {
    match dst {
        Loc::Fpr(v) if v == reg => {}
        _ => store_fpr(asm, dst, reg, lane),
    }
}

#[inline]
pub(crate) fn store_fpr(asm: &mut Asm, dst: Loc, src: Xmm, lane: Lane) {
    match dst {
        Loc::Fpr(v) if v == src => {}
        Loc::Fpr(v) => asm.movaps_rr(v, src),
        Loc::Stack(off) => {
            if lane.is_wide() {
                asm.movsd_mr(Reg::RSP, off, src);
            } else {
                asm.movss_mr(Reg::RSP, off, src);
            }
        }
        Loc::Gpr(r) => {
            if lane.is_wide() {
                asm.movq_r_xmm(r, src);
            } else {
                asm.movd_r_xmm(r, src);
            }
        }
        Loc::Const32(_) => unreachable!("cannot store into Const32"),
    }
}

/// Emits cycle-safe parallel register/stack moves `(dst, src, lane)`.
/// Uses `RAX` and `XMM15` as cycle-breaking temporaries (never allocated,
/// never in `HELPER_ARG_GPRS`, and disjoint from `read_gpr`/`load_fpr`'s `R11`
/// and `read_fpr`'s `XMM14`).
pub(crate) fn emit_parallel_moves(asm: &mut Asm, moves: &[(Loc, Loc, Lane)]) {
    let mut pending: Vec<(Loc, Loc, Lane)> =
        moves.iter().copied().filter(|(d, s, _)| d != s).collect();

    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|(d, _, _)| pending.iter().all(|(_, s, _)| s != d))
        {
            let (d, s, lane) = pending.swap_remove(pos);
            if lane.is_float() {
                let vr = read_fpr(asm, s, lane, Xmm::XMM14);
                store_fpr(asm, d, vr, lane);
            } else {
                let gr = read_gpr(asm, s, lane, Reg::R11);
                store_gpr(asm, d, gr, lane);
            }
        } else {
            let (_, s0, lane0) = pending[0];
            if lane0.is_float() {
                load_fpr(asm, Xmm::XMM15, s0, lane0);
                for (_, s, _) in &mut pending {
                    if *s == s0 {
                        *s = Loc::Fpr(Xmm::XMM15);
                    }
                }
            } else {
                load_gpr(asm, Reg::RAX, s0, lane0);
                for (_, s, _) in &mut pending {
                    if *s == s0 {
                        *s = Loc::Gpr(Reg::RAX);
                    }
                }
            }
        }
    }
}
