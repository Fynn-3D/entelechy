//! Structured linear-scan register and stack-frame allocator for AArch64.
//!
//! Assigns every SSA scalar lane (`I32`, `I64`, `F32`, `F64`) of an Entelechy
//! [`Function`] either a physical ARM64 register or a fixed positive SP-offset
//! stack slot.
//!
//! Register partition:
//! - Pinned invariants (saved in prologue, never allocated unless reclaimed):
//!   `X19 = ctx`, `X20 = views`, `X21 = params` (reclaimed when no params),
//!   `X22 = out_ptr` (reclaimed in single-lane register-return helpers)
//! - Callee-saved allocatable pool (survive all calls and loops):
//!   GPR `X23..X28` (6, up to 8 with reclaimed `X21`/`X22`),
//!   FPR `V8..V15` (8, lower 64-bit `D8..D15`)
//! - Caller-saved allocatable pool (zero prologue save cost, IPRA-preserved across
//!   leaf internal calls that do not clobber them!):
//!   GPR `X6..X15` (10), FPR `V0..V7, V16..V27` (20 -> 28 total scalar FPRs!)
//! - Reserved scratch & ABI registers (never allocated):
//!   GPR `X0..X5, X16, X17`, FPR `V28..V31`, plus `X18` (Darwin reserved),
//!   `FP`, `LR`, `SP`.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{BinaryOp, Function, Instruction, Intrinsic, Mode, Module, Op};

use super::asm::{Asm, Reg, VReg};
use crate::layout::{self, Lane, field_offset};
use crate::native::analysis::{RowInvariantPlan, collect_const_fn_words, scalar_if_is_select_safe};

/// Where one SSA scalar lane lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Loc {
    /// Physical general-purpose register (`W` for `I32`, `X` for `I64`).
    Gpr(Reg),
    /// Physical floating-point register (`S` for `F32`, `D` for `F64`).
    Fpr(VReg),
    /// Fixed byte offset relative to `SP` (`[SP, #off]`).
    Stack(i32),
    /// Compile-time 32-bit scalar literal (`I32` or `F32` bit pattern),
    /// materialized on demand or folded directly into immediate operands with
    /// zero register or stack occupancy.
    Const32(u32),
}

/// Caller-saved register clobber bitmasks for interprocedural register allocation (IPRA).
/// Bits correspond to hardware register numbers (`0..31`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClobberMask {
    pub(crate) gprs: u32,
    pub(crate) fprs: u32,
}

impl ClobberMask {
    /// Conservative AAPCS64 C-ABI clobber mask (all caller-saved GPRs & FPRs).
    pub(crate) const ALL_CALLER: Self = Self {
        gprs: 0x0003_FFFF, // X0..X17
        fprs: 0xFFFF_00FF, // V0..V7, V16..V31
    };

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self {
            gprs: self.gprs | other.gprs,
            fprs: self.fprs | other.fprs,
        }
    }
}

/// Complete allocation plan for one compiled function.
pub(crate) struct RegPlan {
    /// Physical location of each lane of each IR `ValueId`.
    pub(crate) values: Vec<Vec<(Loc, Lane)>>,
    /// True when this `ValueId` is a zero-copy SSA alias (`Op::Carried`,
    /// `Op::Extract`, or non-converting `Op::Construct`) whose lanes directly
    /// reuse its source's physical locations and emit zero machine code.
    pub(crate) aliased: Vec<bool>,
    /// Extra single-lane integer locations for internal control state
    /// (`Op::Loop` index/limit, `Op::Each` index, etc.), keyed by `ValueId`.
    pub(crate) loop_idx: HashMap<u32, Loc>,
    pub(crate) loop_limit: HashMap<u32, Loc>,
    /// Stack base offsets (relative to `SP`) for arrays built by `Op::Each`
    /// or `Op::Lanes`, keyed by `ValueId`.
    pub(crate) array_slots: HashMap<u32, i32>,
    /// Callee-saved GPRs used beyond pinned registers (`X23..X28`, plus optional `X21`/`X22`).
    pub(crate) used_callee_gprs: Vec<Reg>,
    /// Callee-saved FPRs (`D8..D15`) used (subset of `V8..V15`).
    pub(crate) used_callee_fprs: Vec<VReg>,
    /// Exact caller-saved registers clobbered by executing this function (for IPRA).
    pub(crate) clobbered: ClobberMask,
    /// Next free byte offset in the local stack region `[SP, 0..local_bytes)`.
    pub(crate) local_bytes: u32,
    /// True when the function executes at least one call (`BL`/`BLR`).
    pub(crate) has_calls: bool,
}

pub(crate) const CALLEE_GPRS: [Reg; 6] =
    [Reg::X23, Reg::X24, Reg::X25, Reg::X26, Reg::X27, Reg::X28];
const CALLER_GPRS: [Reg; 10] = [
    Reg::X6,
    Reg::X7,
    Reg::X8,
    Reg::X9,
    Reg::X10,
    Reg::X11,
    Reg::X12,
    Reg::X13,
    Reg::X14,
    Reg::X15,
];
const CALLEE_FPRS: [VReg; 8] = [
    VReg::V8,
    VReg::V9,
    VReg::V10,
    VReg::V11,
    VReg::V12,
    VReg::V13,
    VReg::V14,
    VReg::V15,
];
const CALLER_FPRS: [VReg; 20] = [
    VReg::V0,
    VReg::V1,
    VReg::V2,
    VReg::V3,
    VReg::V4,
    VReg::V5,
    VReg::V6,
    VReg::V7,
    VReg::V16,
    VReg::V17,
    VReg::V18,
    VReg::V19,
    VReg::V20,
    VReg::V21,
    VReg::V22,
    VReg::V23,
    VReg::V24,
    VReg::V25,
    VReg::V26,
    VReg::V27,
];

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
    /// Bitmask of caller-saved registers clobbered by any call strictly inside `(start, end)`.
    clobbered: u32,
    /// Higher weight = hotter (inner loops / loop-carried values) -> preferred for registers.
    weight: u32,
}

/// Returns `true` if lowering `inst` may invoke an external C-ABI helper or
/// internal IR function (clobbering caller-saved registers `X0..X15`, `V0..V7`, `V16..V31`).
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
        Op::Intrinsic(intrinsic, _) => matches!(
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
        ),
        _ => false,
    }
}

/// Computes liveness and runs IPRA-aware linear-scan allocation over `function`.
///
/// - `callee_clobbers`: exact caller-saved clobber masks for previously compiled
///   internal IR functions `0..module.functions.len()`.
/// - `free_x21`: reclaim `X21` (`params` ptr) as a callee-saved GPR when module has no params.
/// - `free_x22`: reclaim `X22` (`out_ptr`) as a callee-saved GPR in single-lane reg-return helpers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn allocate(
    module: &Module,
    function: &Function,
    reserve_callee_gprs: usize,
    row_inv: Option<&RowInvariantPlan>,
    callee_clobbers: &[ClobberMask],
    free_x21: bool,
    free_x22: bool,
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
    let mut call_sites: Vec<(u32, ClobberMask)> = Vec::new();
    let mut loop_meta: Vec<(u32, u32, u32, bool, u32)> = Vec::new(); // (id, start, end, has_bound, depth)
    let mut each_meta: Vec<(u32, u32, u32, u32)> = Vec::new(); // (id, start, end, depth)
    let mut stack_only: Vec<bool> = vec![false; slots];
    let mut const32_vals: Vec<Option<Vec<u32>>> = vec![None; slots];
    let mut array_slot_sizes: Vec<(u32, u32)> = Vec::new();

    // First pass: walk structured IR to assign program points, calls, defs, and per-lane uses.
    struct Walk<'a> {
        module: &'a Module,
        types: &'a [Type],
        subscript_targets: &'a HashSet<u32>,
        const_fn_words: &'a [Option<Vec<u32>>],
        callee_clobbers: &'a [ClobberMask],
        pos: u32,
        value_lanes: &'a mut [Vec<Lane>],
        def_pos: &'a mut [u32],
        last_use: &'a mut [Vec<u32>],
        lane_weight: &'a mut [Vec<u32>],
        alias_of: &'a mut [Option<Vec<(u32, usize)>>],
        call_sites: &'a mut Vec<(u32, ClobberMask)>,
        loop_meta: &'a mut Vec<(u32, u32, u32, bool, u32)>,
        each_meta: &'a mut Vec<(u32, u32, u32, u32)>,
        stack_only: &'a mut [bool],
        const32_vals: &'a mut [Option<Vec<u32>>],
        array_slot_sizes: &'a mut Vec<(u32, u32)>,
        loop_stack: Vec<u32>, // enclosing Op::Loop ids (for Op::Carried / Op::Index)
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
            let base = 1u32.checked_shl(depth.min(4) * 3).unwrap_or(4096);
            (base >> cond_depth.min(3)).max(1)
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

        fn init_lanes(&mut self, id: usize, pos: u32, weight: u32) {
            let n = self.value_lanes[id].len();
            self.def_pos[id] = pos;
            self.last_use[id].resize(n, pos);
            for lu in &mut self.last_use[id] {
                *lu = (*lu).max(pos);
            }
            self.lane_weight[id].resize(n, weight);
            for w in &mut self.lane_weight[id] {
                *w = (*w).max(weight);
            }
        }

        fn extend_loop_outer(&mut self, loop_start: u32, loop_end: u32) {
            for slot in 0..self.def_pos.len() {
                if self.def_pos[slot] < loop_start {
                    for lu in &mut self.last_use[slot] {
                        if *lu >= loop_start {
                            *lu = (*lu).max(loop_end);
                        }
                    }
                }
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
                            self.module,
                            &then.body,
                            &otherwise.body,
                            self.types,
                            true,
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

        fn walk_block(&mut self, body: &[Instruction], depth: u32, cond_depth: u32) -> (u32, u32) {
            self.walk_slice(body, depth, cond_depth, None, None)
        }

        fn walk_slice(
            &mut self,
            body: &[Instruction],
            depth: u32,
            cond_depth: u32,
            coord_yz: Option<&HashMap<u32, (u32, bool)>>,
            coalesce_dst: Option<(u32, bool)>,
        ) -> (u32, u32) {
            let block_start = self.pos;
            for inst in body {
                let id = inst.id.0 as usize;
                let lanes = layout::lanes(self.module, inst.ty);
                let nlanes = lanes.len();
                self.value_lanes[id] = lanes;
                let must_be_contiguous = self.subscript_targets.contains(&inst.id.0);
                if must_be_contiguous {
                    self.stack_only[id] = true;
                }
                let weight = Self::weight_for(depth, cond_depth);

                if coord_yz.is_some_and(|m| m.contains_key(&inst.id.0)) {
                    self.pos += 1;
                    self.init_lanes(id, self.pos, weight);
                    continue;
                }

                // Zero-copy SSA aliases: `Op::Carried` (inside an `Op::Loop`),
                // `Op::Extract`, and non-converting `Op::Construct` reuse their
                // underlying root lanes directly with zero instructions.
                if !must_be_contiguous && nlanes > 0 {
                    match &inst.op {
                        Op::Carried => {
                            if let Some(&loop_id) = self.loop_stack.last() {
                                let roots: Vec<(u32, usize)> =
                                    (0..nlanes).map(|k| self.resolve_lane(loop_id, k)).collect();
                                self.alias_of[id] = Some(roots);
                                continue;
                            }
                        }
                        Op::Extract(source, component) => {
                            let (start, n) = match self.types[source.0 as usize] {
                                Type::Struct(index) => (
                                    field_offset(self.module, index, *component as usize),
                                    nlanes,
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
                            self.alias_of[id] = Some(roots);
                            continue;
                        }
                        Op::Construct(parts) => {
                            let needs_cvt = inst.ty.components().is_some()
                                && parts.iter().any(|p| {
                                    matches!(self.types[p.0 as usize], Type::Int | Type::Bool)
                                });
                            if !needs_cvt {
                                let mut roots = Vec::with_capacity(nlanes);
                                for p in parts {
                                    let pn = self.value_lanes[p.0 as usize].len();
                                    for k in 0..pn {
                                        roots.push(self.resolve_lane(p.0, k));
                                    }
                                }
                                if roots.len() == nlanes {
                                    self.alias_of[id] = Some(roots);
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Advance to a fresh program point strictly after the previous instruction's def.
                self.pos += 1;

                // Record operand uses at this instruction's program point.
                match &inst.op {
                    Op::Unary(_, a) | Op::Extract(a, _) | Op::Emit(a) | Op::Spend(a) => {
                        self.use_val(*a, depth, cond_depth);
                    }
                    Op::Binary(_, a, b) | Op::Subscript(a, b) | Op::Exchange(a, b) => {
                        self.use_val(*a, depth, cond_depth);
                        self.use_val(*b, depth, cond_depth);
                    }
                    Op::Call(callee, args)
                        if args.is_empty()
                            && !must_be_contiguous
                            && nlanes > 0
                            && self.value_lanes[id].iter().all(|l| !l.is_wide())
                            && self.const_fn_words[*callee as usize].is_some() =>
                    {
                        self.const32_vals[id] = self.const_fn_words[*callee as usize].clone();
                        self.init_lanes(id, self.pos, weight);
                        continue;
                    }
                    Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
                        for p in parts {
                            self.use_val(*p, depth, cond_depth);
                        }
                    }
                    Op::Button(a)
                    | Op::Key(a)
                    | Op::Typed(a)
                    | Op::Stick(a)
                    | Op::At(_, a)
                    | Op::AtLinear(_, a) => {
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
                        if let Some((gx, gy)) = grad {
                            self.use_val(*gx, depth, cond_depth);
                            self.use_val(*gy, depth, cond_depth);
                        }
                    }
                    Op::Put(_, a, v) => {
                        self.use_val(*a, depth, cond_depth);
                        self.use_val(*v, depth, cond_depth);
                    }
                    Op::Meet(Some(v)) => self.use_val(*v, depth, cond_depth),
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    } => {
                        self.use_val(*condition, depth, cond_depth);
                        let is_select = nlanes <= 4
                            && scalar_if_is_select_safe(
                                self.module,
                                &then.body,
                                &otherwise.body,
                                self.types,
                                true,
                            );
                        let (child_root, coalesced) = if let Some((root_id, is_lc)) = coalesce_dst
                            && nlanes > 0
                        {
                            let roots: Vec<(u32, usize)> =
                                (0..nlanes).map(|k| self.resolve_lane(root_id, k)).collect();
                            self.alias_of[id] = Some(roots);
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
                            self.init_lanes(id, self.pos, weight);
                            (
                                if is_select || must_be_contiguous {
                                    None
                                } else {
                                    Some((inst.id.0, false))
                                },
                                false,
                            )
                        };
                        self.pos += 1;
                        let branch_cd = cond_depth.saturating_add(1);
                        self.walk_block_into(then, depth, branch_cd, child_root);
                        self.pos += 1;
                        self.walk_block_into(otherwise, depth, branch_cd, child_root);
                        // Keep `condition` and `then.result` live across `otherwise` for tiny
                        // pure `if` chains lowered to branchless `CSEL`/`FCSEL`.
                        if is_select {
                            self.use_val(*condition, depth, cond_depth);
                            self.use_val(then.result, depth, branch_cd);
                        }
                        self.pos += 1;
                        if !coalesced {
                            for lu in &mut self.last_use[id] {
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
                            self.alias_of[id] = Some(roots);
                            (Some((root_id, is_lc)), true)
                        } else {
                            self.pos += 1;
                            self.init_lanes(id, self.pos, weight);
                            ((!must_be_contiguous).then_some((inst.id.0, false)), false)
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
                            for lu in &mut self.last_use[id] {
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
                        // Carried state IS the loop's own result locations; defined at `loop_start`
                        // so `bound`/`init` (`end >= loop_start`) never share a register with
                        // `carried`, `loop_idx`, or `loop_limit`.
                        let base_w = weight.saturating_add(4u32 << depth.min(4));
                        self.init_lanes(id, loop_start, base_w);
                        self.loop_stack.push(inst.id.0);
                        self.pos += 1;
                        if let Some(u) = until {
                            self.walk_block(&u.body, depth + 1, cond_depth);
                            self.use_val(u.result, depth + 1, cond_depth);
                            self.pos += 1;
                        }
                        let loop_target = (!must_be_contiguous).then_some((inst.id.0, true));
                        self.walk_block_into(body, depth + 1, cond_depth, loop_target);
                        self.pos += 1;
                        let loop_end = self.pos;
                        self.loop_stack.pop();
                        self.extend_loop_outer(loop_start, loop_end);
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(loop_end);
                        }
                        self.loop_meta.push((
                            inst.id.0,
                            loop_start,
                            loop_end,
                            bound.is_some(),
                            depth + 1,
                        ));
                        continue;
                    }
                    Op::Each { body, .. } => {
                        self.pos += 1;
                        let each_start = self.pos;
                        let array_bytes = layout::byte_size(&self.value_lanes[id]);
                        self.array_slot_sizes.push((inst.id.0, array_bytes));
                        self.stack_only[id] = true;
                        self.pos += 1;
                        self.walk_block(&body.body, depth + 1, cond_depth);
                        self.use_val(body.result, depth + 1, cond_depth);
                        self.pos += 1;
                        let each_end = self.pos;
                        self.extend_loop_outer(each_start, each_end);
                        self.init_lanes(id, each_end, weight);
                        self.each_meta
                            .push((inst.id.0, each_start, each_end, depth + 1));
                        continue;
                    }
                    Op::Lanes { body } => {
                        self.pos += 1;
                        let lanes_start = self.pos;
                        let array_bytes = layout::byte_size(&self.value_lanes[id]);
                        self.array_slot_sizes.push((inst.id.0, array_bytes));
                        self.stack_only[id] = true;
                        self.pos += 1;
                        self.walk_block(&body.body, depth + 1, cond_depth);
                        self.use_val(body.result, depth + 1, cond_depth);
                        self.pos += 1;
                        let lanes_end = self.pos;
                        self.extend_loop_outer(lanes_start, lanes_end);
                        self.init_lanes(id, lanes_end, weight);
                        self.each_meta
                            .push((inst.id.0, lanes_start, lanes_end, depth + 1));
                        continue;
                    }
                    Op::Const(value)
                        if !must_be_contiguous
                            && nlanes > 0
                            && self.value_lanes[id].iter().all(|l| !l.is_wide()) =>
                    {
                        self.const32_vals[id] = Some(value.words());
                        self.init_lanes(id, self.pos, weight);
                        continue;
                    }
                    Op::Carried => {
                        if let Some(&loop_id) = self.loop_stack.last() {
                            self.use_val(entelechy_ir::ValueId(loop_id), depth, cond_depth);
                        }
                    }
                    _ => {}
                }

                // If this op invokes a helper/callee, place the call site strictly
                // between operand uses (`pos`) and result definition (`pos + 2`).
                // Multi-lane calling ops (e.g. `sin(vec3)`, `pow(dvec3, dvec3)`,
                // `fmod(vec3)`, multi-lane `F16` loads) invoke the helper once per
                // lane, so both their operands and their result lanes cross calls!
                if op_may_call(self.module, inst, self.types) {
                    let call_mask = match &inst.op {
                        Op::Call(callee, _) => self
                            .callee_clobbers
                            .get(*callee as usize)
                            .copied()
                            .unwrap_or(ClobberMask::ALL_CALLER),
                        _ => ClobberMask::ALL_CALLER,
                    };
                    self.pos += 1;
                    self.call_sites.push((self.pos, call_mask));
                    self.pos += 1;
                    let multi_call = nlanes > 1
                        && matches!(
                            inst.op,
                            Op::Intrinsic(..)
                                | Op::Binary(BinaryOp::Rem, ..)
                                | Op::Sample(..)
                                | Op::At(..)
                                | Op::Part { .. }
                        );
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
                        self.init_lanes(id, self.pos, weight);
                        self.pos += 1;
                        self.call_sites.push((self.pos, call_mask));
                        self.pos += 1;
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(self.pos);
                        }
                        continue;
                    }
                }
                self.init_lanes(id, self.pos, weight);
            }
            (block_start, self.pos)
        }
    }

    let mut walker = Walk {
        module,
        types: &types,
        subscript_targets: &subscript_targets,
        const_fn_words: &const_fn_words,
        callee_clobbers,
        pos: 1,
        value_lanes: &mut value_lanes,
        def_pos: &mut def_pos,
        last_use: &mut last_use,
        lane_weight: &mut lane_weight,
        alias_of: &mut alias_of,
        call_sites: &mut call_sites,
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
                walker.walk_slice(std::slice::from_ref(inst), 0, 0, Some(&ri.coord_yz), None);
            }
        }
        walker.pos += 1;
        let row_loop_start = walker.pos;
        for inst in &function.body {
            if !ri.hoisted.contains(&inst.id.0) {
                walker.walk_slice(std::slice::from_ref(inst), 1, 0, None, None);
            }
        }
        walker.pos += 1;
        for res in &function.results {
            walker.use_val(*res, 1, 0);
        }
        let row_loop_end = walker.pos;
        walker.extend_loop_outer(row_loop_start, row_loop_end);
    } else {
        walker.walk_block(&function.body, 0, 0);
        walker.pos += 1;
        for res in &function.results {
            walker.use_val(*res, 0, 0);
        }
        // Leading `Op::Arg` instructions may be bound simultaneously in the
        // helper prologue (`direct_arg_id`). Pin their live intervals to start
        // at entry (`pos = 0`) and span the entire leading `Op::Arg` prefix so
        // unused or early-dying argument lanes never alias another argument's
        // prologue destination register.
        let mut prefix_end = 0u32;
        for inst in &function.body {
            if matches!(inst.op, Op::Arg(_)) {
                let d = def_pos[inst.id.0 as usize];
                if d != u32::MAX {
                    prefix_end = prefix_end.max(d);
                }
            } else {
                break;
            }
        }
        if prefix_end > 0 {
            for inst in &function.body {
                if matches!(inst.op, Op::Arg(_)) {
                    let id = inst.id.0 as usize;
                    if def_pos[id] != u32::MAX {
                        def_pos[id] = 0;
                        for lu in &mut last_use[id] {
                            *lu = (*lu).max(prefix_end);
                        }
                    }
                } else {
                    break;
                }
            }
        }
    }

    let clobbers_in = |start: u32, end: u32| -> ClobberMask {
        if start >= end || call_sites.is_empty() {
            return ClobberMask::default();
        }
        let mut idx = call_sites.partition_point(|&(c, _)| c <= start);
        let mut mask = ClobberMask::default();
        while let Some(&(c, cm)) = call_sites.get(idx) {
            if c >= end {
                break;
            }
            mask = mask.union(cm);
            if mask == ClobberMask::ALL_CALLER {
                break;
            }
            idx += 1;
        }
        mask
    };

    // Note: Op::Loop `Spend` may read loop_idx after loop_end! Find any Op::Spend use.
    let mut spend_end: HashMap<u32, u32> = HashMap::new();
    collect_spend_ends(&function.body, &def_pos, &mut spend_end);

    let mut local_bytes: u32 = 0;
    let mut alloc_stack = |bytes: u32, align: u32| -> i32 {
        let mask = align - 1;
        local_bytes = (local_bytes + mask) & !mask;
        let off = local_bytes as i32;
        local_bytes += bytes;
        off
    };

    // Allocate fixed stack slots for Op::Each / Op::Lanes arrays and stack-only aggregates.
    let mut array_slots: HashMap<u32, i32> = HashMap::new();
    for (id, bytes) in array_slot_sizes {
        let off = alloc_stack(bytes.max(8), 8);
        array_slots.insert(id, off);
    }

    let mut values: Vec<Vec<(Loc, Lane)>> = vec![Vec::new(); slots];
    let mut gpr_intervals: Vec<Interval> = Vec::new();
    let mut fpr_intervals: Vec<Interval> = Vec::new();

    for (id, lanes) in value_lanes.iter().enumerate() {
        if lanes.is_empty() || alias_of[id].is_some() {
            continue;
        }
        if let Some(words) = &const32_vals[id] {
            values[id] = words
                .iter()
                .zip(lanes)
                .map(|(&w, &lane)| (Loc::Const32(w), lane))
                .collect();
            continue;
        }
        if stack_only[id] || lanes.len() > 16 {
            // Contiguous stack layout (8-byte aligned base, packed by lane width matching layout::byte_offsets).
            let total = layout::byte_size(lanes);
            let base = if let Some(&existing) = array_slots.get(&(id as u32)) {
                existing
            } else {
                alloc_stack(total.max(4), 8)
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
        let mut locs = Vec::with_capacity(lanes.len());
        for &lane in lanes {
            locs.push((Loc::Stack(0), lane));
        }
        values[id] = locs;

        let start = def_pos[id];
        if start == u32::MAX {
            continue;
        }
        for (lane_idx, &lane) in lanes.iter().enumerate() {
            let end = last_use[id]
                .get(lane_idx)
                .copied()
                .unwrap_or(start)
                .max(start);
            let cm = clobbers_in(start, end);
            let weight = lane_weight[id].get(lane_idx).copied().unwrap_or(1);
            let iv = Interval {
                target: VRegTarget::Value {
                    id: id as u32,
                    lane: lane_idx,
                },
                lane,
                start,
                end,
                clobbered: if lane.is_float() { cm.fprs } else { cm.gprs },
                weight,
            };
            if lane.is_float() {
                fpr_intervals.push(iv);
            } else {
                gpr_intervals.push(iv);
            }
        }
    }

    // Add loop counter & bound intervals with high priority!
    let mut loop_idx: HashMap<u32, Loc> = HashMap::new();
    let mut loop_limit: HashMap<u32, Loc> = HashMap::new();
    for (id, start, end, has_bound, depth) in loop_meta {
        let idx_end = spend_end.get(&id).copied().unwrap_or(end).max(end);
        let idx_cm = clobbers_in(start, idx_end);
        gpr_intervals.push(Interval {
            target: VRegTarget::LoopIdx { id },
            lane: Lane::I32,
            start,
            end: idx_end,
            clobbered: idx_cm.gprs,
            weight: 32u32.saturating_mul(depth),
        });
        if has_bound {
            let lim_cm = clobbers_in(start, end);
            gpr_intervals.push(Interval {
                target: VRegTarget::LoopLimit { id },
                lane: Lane::I32,
                start,
                end,
                clobbered: lim_cm.gprs,
                weight: 24u32.saturating_mul(depth),
            });
        }
    }
    for (id, start, end, depth) in each_meta {
        let cm = clobbers_in(start, end);
        gpr_intervals.push(Interval {
            target: VRegTarget::LoopIdx { id },
            lane: Lane::I32,
            start,
            end,
            clobbered: cm.gprs,
            weight: 32u32.saturating_mul(depth),
        });
    }

    // Available physical pools.
    let mut usable_callee_gprs: Vec<Reg> =
        CALLEE_GPRS[..CALLEE_GPRS.len().saturating_sub(reserve_callee_gprs)].to_vec();
    if free_x21 {
        usable_callee_gprs.push(Reg::X21);
    }
    if free_x22 {
        usable_callee_gprs.push(Reg::X22);
    }
    let mut used_callee_gprs: Vec<Reg> = Vec::new();
    let mut used_callee_fprs: Vec<VReg> = Vec::new();
    let mut used_caller_gprs_mask: u32 = 0;
    let mut used_caller_fprs_mask: u32 = 0;

    // Disjoint caller-register partitioning for IPRA:
    // - Leaf functions (`call_sites.is_empty()`) allocate from the LOW end (`X6..X15`, `V0..V27`)
    // - Callers allocate from the HIGH end (`X15..X6`, `V27..V0`) so callers naturally
    //   survive calls to leaf helpers with zero spills and zero prologue save overhead!
    let has_calls = !call_sites.is_empty();

    // Linear-scan allocator helper.
    let assign_target = |target: VRegTarget,
                         loc: Loc,
                         values: &mut [Vec<(Loc, Lane)>],
                         loop_idx: &mut HashMap<u32, Loc>,
                         loop_limit: &mut HashMap<u32, Loc>| {
        match target {
            VRegTarget::Value { id, lane } => {
                values[id as usize][lane].0 = loc;
            }
            VRegTarget::LoopIdx { id } => {
                loop_idx.insert(id, loc);
            }
            VRegTarget::LoopLimit { id } => {
                loop_limit.insert(id, loc);
            }
        }
    };

    // --- Allocate GPR intervals (with sound dead spill-slot reuse: `last_end < iv.start`) ---
    gpr_intervals.sort_by_key(|iv| (iv.start, std::cmp::Reverse(iv.weight)));
    let mut active_gpr: Vec<(Interval, Reg, bool)> = Vec::new(); // (iv, reg, is_callee)
    let mut active_gpr_spills: Vec<(u32, i32, u32)> = Vec::new(); // (end, off, bytes)
    let mut free_gpr_4: Vec<(u32, i32)> = Vec::new(); // (last_end, off)
    let mut free_gpr_8: Vec<(u32, i32)> = Vec::new(); // (last_end, off)
    let mut free_caller_gpr: Vec<Reg> = if has_calls {
        CALLER_GPRS.to_vec() // .pop() gives X15, X14, ..., X6
    } else {
        CALLER_GPRS.iter().rev().copied().collect() // .pop() gives X6, X7, ..., X15
    };
    let mut free_callee_gpr: Vec<Reg> = usable_callee_gprs.iter().rev().copied().collect();

    for iv in gpr_intervals {
        // Expire strictly dead intervals (`end < iv.start`) so multi-lane ops
        // never overwrite one of their own live operand registers.
        let mut i = 0;
        while i < active_gpr.len() {
            if active_gpr[i].0.end < iv.start {
                let (_, reg, is_callee) = active_gpr.swap_remove(i);
                if is_callee {
                    free_callee_gpr.push(reg);
                } else {
                    free_caller_gpr.push(reg);
                }
            } else {
                i += 1;
            }
        }
        let mut si = 0;
        while si < active_gpr_spills.len() {
            if active_gpr_spills[si].0 < iv.start {
                let (end, off, sz) = active_gpr_spills.swap_remove(si);
                if sz == 8 {
                    free_gpr_8.push((end, off));
                } else {
                    free_gpr_4.push((end, off));
                }
            } else {
                si += 1;
            }
        }
        // Pick any free caller-saved GPR not clobbered during `iv` first (zero save cost),
        // then fall back to callee-saved GPRs!
        let caller_pos = if has_calls {
            free_caller_gpr
                .iter()
                .enumerate()
                .filter(|(_, r)| (iv.clobbered & (1u32 << r.0)) == 0)
                .max_by_key(|(_, r)| r.0)
                .map(|(idx, _)| idx)
        } else {
            free_caller_gpr
                .iter()
                .enumerate()
                .filter(|(_, r)| (iv.clobbered & (1u32 << r.0)) == 0)
                .min_by_key(|(_, r)| r.0)
                .map(|(idx, _)| idx)
        };
        let picked = if let Some(idx) = caller_pos {
            Some((free_caller_gpr.swap_remove(idx), false))
        } else {
            free_callee_gpr.pop().map(|r| (r, true))
        };
        if let Some((reg, is_callee)) = picked {
            if is_callee {
                if !used_callee_gprs.contains(&reg) {
                    used_callee_gprs.push(reg);
                }
            } else {
                used_caller_gprs_mask |= 1u32 << reg.0;
            }
            active_gpr.push((iv, reg, is_callee));
            assign_target(
                iv.target,
                Loc::Gpr(reg),
                &mut values,
                &mut loop_idx,
                &mut loop_limit,
            );
        } else {
            // Try spilling the lowest-weight active interval whose register survives `iv`'s calls.
            let spill_cand = active_gpr
                .iter()
                .enumerate()
                .filter(|(_, (act, reg, is_callee))| {
                    (*is_callee || (iv.clobbered & (1u32 << reg.0)) == 0) && act.weight < iv.weight
                })
                .min_by_key(|(_, (act, _, _))| (act.weight, std::cmp::Reverse(act.end)))
                .map(|(idx, _)| idx);

            if let Some(victim_idx) = spill_cand {
                let (victim_iv, reg, is_callee) = active_gpr.swap_remove(victim_idx);
                let align = victim_iv.lane.bytes();
                let pool = if align == 8 {
                    &mut free_gpr_8
                } else {
                    &mut free_gpr_4
                };
                let slot = pool
                    .iter()
                    .position(|&(last_end, _)| last_end < victim_iv.start)
                    .map(|idx| pool.swap_remove(idx).1)
                    .unwrap_or_else(|| alloc_stack(align, align));
                active_gpr_spills.push((victim_iv.end, slot, align));
                assign_target(
                    victim_iv.target,
                    Loc::Stack(slot),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
                active_gpr.push((iv, reg, is_callee));
                assign_target(
                    iv.target,
                    Loc::Gpr(reg),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
            } else {
                let align = iv.lane.bytes();
                let pool = if align == 8 {
                    &mut free_gpr_8
                } else {
                    &mut free_gpr_4
                };
                let slot = pool
                    .iter()
                    .position(|&(last_end, _)| last_end < iv.start)
                    .map(|idx| pool.swap_remove(idx).1)
                    .unwrap_or_else(|| alloc_stack(align, align));
                active_gpr_spills.push((iv.end, slot, align));
                assign_target(
                    iv.target,
                    Loc::Stack(slot),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
            }
        }
    }

    // --- Allocate FPR intervals (with sound dead spill-slot reuse: `last_end < iv.start`) ---
    fpr_intervals.sort_by_key(|iv| (iv.start, std::cmp::Reverse(iv.weight)));
    let mut active_fpr: Vec<(Interval, VReg, bool)> = Vec::new();
    let mut active_fpr_spills: Vec<(u32, i32, u32)> = Vec::new();
    let mut free_fpr_4: Vec<(u32, i32)> = Vec::new();
    let mut free_fpr_8: Vec<(u32, i32)> = Vec::new();
    let mut free_caller_fpr: Vec<VReg> = if has_calls {
        CALLER_FPRS.to_vec()
    } else {
        CALLER_FPRS.iter().rev().copied().collect()
    };
    let mut free_callee_fpr: Vec<VReg> = CALLEE_FPRS.iter().rev().copied().collect();

    for iv in fpr_intervals {
        let mut i = 0;
        while i < active_fpr.len() {
            if active_fpr[i].0.end < iv.start {
                let (_, reg, is_callee) = active_fpr.swap_remove(i);
                if is_callee {
                    free_callee_fpr.push(reg);
                } else {
                    free_caller_fpr.push(reg);
                }
            } else {
                i += 1;
            }
        }
        let mut si = 0;
        while si < active_fpr_spills.len() {
            if active_fpr_spills[si].0 < iv.start {
                let (end, off, sz) = active_fpr_spills.swap_remove(si);
                if sz == 8 {
                    free_fpr_8.push((end, off));
                } else {
                    free_fpr_4.push((end, off));
                }
            } else {
                si += 1;
            }
        }
        let caller_pos = if has_calls {
            free_caller_fpr
                .iter()
                .enumerate()
                .filter(|(_, r)| (iv.clobbered & (1u32 << r.0)) == 0)
                .max_by_key(|(_, r)| r.0)
                .map(|(idx, _)| idx)
        } else {
            free_caller_fpr
                .iter()
                .enumerate()
                .filter(|(_, r)| (iv.clobbered & (1u32 << r.0)) == 0)
                .min_by_key(|(_, r)| r.0)
                .map(|(idx, _)| idx)
        };
        let picked = if let Some(idx) = caller_pos {
            Some((free_caller_fpr.swap_remove(idx), false))
        } else {
            free_callee_fpr.pop().map(|r| (r, true))
        };
        if let Some((reg, is_callee)) = picked {
            if is_callee {
                if !used_callee_fprs.contains(&reg) {
                    used_callee_fprs.push(reg);
                }
            } else {
                used_caller_fprs_mask |= 1u32 << reg.0;
            }
            active_fpr.push((iv, reg, is_callee));
            assign_target(
                iv.target,
                Loc::Fpr(reg),
                &mut values,
                &mut loop_idx,
                &mut loop_limit,
            );
        } else {
            let spill_cand = active_fpr
                .iter()
                .enumerate()
                .filter(|(_, (act, reg, is_callee))| {
                    (*is_callee || (iv.clobbered & (1u32 << reg.0)) == 0) && act.weight < iv.weight
                })
                .min_by_key(|(_, (act, _, _))| (act.weight, std::cmp::Reverse(act.end)))
                .map(|(idx, _)| idx);

            if let Some(victim_idx) = spill_cand {
                let (victim_iv, reg, is_callee) = active_fpr.swap_remove(victim_idx);
                let align = victim_iv.lane.bytes();
                let pool = if align == 8 {
                    &mut free_fpr_8
                } else {
                    &mut free_fpr_4
                };
                let slot = pool
                    .iter()
                    .position(|&(last_end, _)| last_end < victim_iv.start)
                    .map(|idx| pool.swap_remove(idx).1)
                    .unwrap_or_else(|| alloc_stack(align, align));
                active_fpr_spills.push((victim_iv.end, slot, align));
                assign_target(
                    victim_iv.target,
                    Loc::Stack(slot),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
                active_fpr.push((iv, reg, is_callee));
                assign_target(
                    iv.target,
                    Loc::Fpr(reg),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
            } else {
                let align = iv.lane.bytes();
                let pool = if align == 8 {
                    &mut free_fpr_8
                } else {
                    &mut free_fpr_4
                };
                let slot = pool
                    .iter()
                    .position(|&(last_end, _)| last_end < iv.start)
                    .map(|idx| pool.swap_remove(idx).1)
                    .unwrap_or_else(|| alloc_stack(align, align));
                active_fpr_spills.push((iv.end, slot, align));
                assign_target(
                    iv.target,
                    Loc::Stack(slot),
                    &mut values,
                    &mut loop_idx,
                    &mut loop_limit,
                );
            }
        }
    }

    // Materialize zero-copy SSA alias lane tables directly from their root lanes.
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

    // Keep callee-saved vectors in deterministic register order.
    used_callee_gprs.sort_by_key(|r| r.0);
    used_callee_fprs.sort_by_key(|r| r.0);

    // Exact caller-saved clobber summary for IPRA:
    // scratch X0..X5, X16..X17, V28..V31 + any allocated caller regs + transitive callees.
    let mut clobbered = ClobberMask {
        gprs: 0x0003_003F | used_caller_gprs_mask,
        fprs: 0xF000_0000 | used_caller_fprs_mask,
    };
    for &(_, cm) in &call_sites {
        clobbered = clobbered.union(cm);
    }

    // Note: Mode::Group lanes run inside a synthetic loop; callers reserve extra
    // group stack space separately on top of `local_bytes`.
    let _ = Mode::Map;

    RegPlan {
        values,
        aliased,
        loop_idx,
        loop_limit,
        array_slots,
        used_callee_gprs,
        used_callee_fprs,
        clobbered,
        local_bytes,
        has_calls,
    }
}

fn collect_types(body: &[Instruction], types: &mut [Type]) {
    for inst in body {
        types[inst.id.0 as usize] = inst.ty;
        inst.op
            .for_each_block(|block| collect_types(&block.body, types));
    }
}

fn collect_subscript_targets(body: &[Instruction], out: &mut HashSet<u32>) {
    for inst in body {
        if let Op::Subscript(array, _) = &inst.op {
            out.insert(array.0);
        }
        inst.op
            .for_each_block(|block| collect_subscript_targets(&block.body, out));
    }
}

fn collect_spend_ends(body: &[Instruction], def_pos: &[u32], out: &mut HashMap<u32, u32>) {
    for inst in body {
        if let Op::Spend(loop_val) = inst.op {
            let at = def_pos[inst.id.0 as usize];
            let entry = out.entry(loop_val.0).or_insert(0);
            *entry = (*entry).max(at);
        }
        inst.op
            .for_each_block(|block| collect_spend_ends(&block.body, def_pos, out));
    }
}

/// Loads one lane from `loc` into a GPR (`dst`, `W` for `I32`, `X` for `I64`).
pub(crate) fn load_gpr(asm: &mut Asm, dst: Reg, loc: Loc, lane: Lane) {
    let wide = lane.is_wide();
    match loc {
        Loc::Gpr(src) => asm.mov(wide, dst, src),
        Loc::Stack(off) => asm.ldr(wide, dst, Reg::SP, off),
        Loc::Const32(bits) => asm.mov_imm32(dst, bits),
        Loc::Fpr(v) => {
            if wide {
                asm.fmov_d_to_x(dst, v);
            } else {
                asm.fmov_s_to_w(dst, v);
            }
        }
    }
}

/// Returns a GPR holding `loc` with zero `MOV`s when already in a GPR,
/// otherwise materializes into `tmp`.
#[inline]
pub(crate) fn read_gpr(asm: &mut Asm, loc: Loc, lane: Lane, tmp: Reg) -> Reg {
    match loc {
        Loc::Gpr(r) => r,
        _ => {
            load_gpr(asm, tmp, loc, lane);
            tmp
        }
    }
}

/// Returns the target GPR to compute directly into (`r` if `Loc::Gpr(r)`, else `tmp`).
#[inline]
pub(crate) fn dst_gpr(loc: Loc, tmp: Reg) -> Reg {
    match loc {
        Loc::Gpr(r) => r,
        _ => tmp,
    }
}

/// Commits computed GPR `reg` into `loc` (0 instructions when already in place).
#[inline]
pub(crate) fn commit_gpr(asm: &mut Asm, loc: Loc, reg: Reg, lane: Lane) {
    if loc != Loc::Gpr(reg) {
        store_gpr(asm, loc, reg, lane);
    }
}

/// Stores one GPR (`src`) into `loc`.
pub(crate) fn store_gpr(asm: &mut Asm, loc: Loc, src: Reg, lane: Lane) {
    let wide = lane.is_wide();
    match loc {
        Loc::Gpr(dst) => asm.mov(wide, dst, src),
        Loc::Stack(off) => asm.str(wide, src, Reg::SP, off),
        Loc::Const32(_) => unreachable!("cannot store into Const32"),
        Loc::Fpr(v) => {
            if wide {
                asm.fmov_x_to_d(v, src);
            } else {
                asm.fmov_w_to_s(v, src);
            }
        }
    }
}

/// Loads one lane from `loc` into an FPR (`dst`, `S` for `F32`, `D` for `F64`).
pub(crate) fn load_fpr(asm: &mut Asm, dst: VReg, loc: Loc, lane: Lane) {
    let wide = lane.is_wide();
    match loc {
        Loc::Fpr(src) => asm.fmov_reg(wide, dst, src),
        Loc::Stack(off) => asm.ldr_fp(wide, dst, Reg::SP, off),
        Loc::Const32(bits) => asm.fmov_imm32(dst, bits),
        Loc::Gpr(r) => {
            if wide {
                asm.fmov_x_to_d(dst, r);
            } else {
                asm.fmov_w_to_s(dst, r);
            }
        }
    }
}

/// Returns an FPR holding `loc` with zero `FMOV`s when already in an FPR,
/// otherwise materializes into `tmp`.
#[inline]
pub(crate) fn read_fpr(asm: &mut Asm, loc: Loc, lane: Lane, tmp: VReg) -> VReg {
    match loc {
        Loc::Fpr(v) => v,
        _ => {
            load_fpr(asm, tmp, loc, lane);
            tmp
        }
    }
}

/// Returns the target FPR to compute directly into (`v` if `Loc::Fpr(v)`, else `tmp`).
#[inline]
pub(crate) fn dst_fpr(loc: Loc, tmp: VReg) -> VReg {
    match loc {
        Loc::Fpr(v) => v,
        _ => tmp,
    }
}

/// Commits computed FPR `reg` into `loc` (0 instructions when already in place).
#[inline]
pub(crate) fn commit_fpr(asm: &mut Asm, loc: Loc, reg: VReg, lane: Lane) {
    if loc != Loc::Fpr(reg) {
        store_fpr(asm, loc, reg, lane);
    }
}

/// Stores one FPR (`src`) into `loc`.
pub(crate) fn store_fpr(asm: &mut Asm, loc: Loc, src: VReg, lane: Lane) {
    let wide = lane.is_wide();
    match loc {
        Loc::Fpr(dst) => asm.fmov_reg(wide, dst, src),
        Loc::Stack(off) => asm.str_fp(wide, src, Reg::SP, off),
        Loc::Const32(_) => unreachable!("cannot store into Const32"),
        Loc::Gpr(r) => {
            if wide {
                asm.fmov_d_to_x(r, src);
            } else {
                asm.fmov_s_to_w(r, src);
            }
        }
    }
}

/// Emits a set of parallel moves `(dst, src, lane)` safely, breaking cycles
/// with dedicated scratch registers `X0` / `V31` (never allocated, never in
/// `emit_call`'s `X2..X7` move list, and disjoint from `emit_one_move`'s
/// `X1`/`V30` and `asm`'s `X16`/`X17` addressing/immediate scratch).
pub(crate) fn emit_parallel_moves(asm: &mut Asm, moves: &[(Loc, Loc, Lane)]) {
    debug_assert!(moves.iter().all(|&(d, s, _)| {
        !matches!(
            d,
            Loc::Gpr(Reg::X0) | Loc::Gpr(Reg::X1) | Loc::Fpr(VReg::V30) | Loc::Fpr(VReg::V31)
        ) && !matches!(
            s,
            Loc::Gpr(Reg::X0) | Loc::Gpr(Reg::X1) | Loc::Fpr(VReg::V30) | Loc::Fpr(VReg::V31)
        )
    }));
    debug_assert!(
        {
            let mut seen = HashSet::with_capacity(moves.len());
            moves.iter().all(|(d, _, _)| seen.insert(*d))
        },
        "parallel move list contains duplicate destination: {moves:?}"
    );
    let mut pending: Vec<(Loc, Loc, Lane)> = moves
        .iter()
        .copied()
        .filter(|(dst, src, _)| dst != src)
        .collect();

    if pending.len() > 32 {
        let dsts: HashSet<Loc> = pending.iter().map(|(dst, _, _)| *dst).collect();
        if pending.iter().all(|(_, src, _)| !dsts.contains(src)) {
            for (dst, src, lane) in pending {
                emit_one_move(asm, dst, src, lane);
            }
            return;
        }
    }

    while !pending.is_empty() {
        // Find a move whose destination is not read by any other pending move.
        if let Some(pos) = pending
            .iter()
            .position(|(dst, _, _)| !pending.iter().any(|(_, src, _)| src == dst))
        {
            let (dst, src, lane) = pending.swap_remove(pos);
            emit_one_move(asm, dst, src, lane);
            continue;
        }
        // All remaining moves form one or more cycles: pick a move whose `src`
        // is itself written by a pending move so saving `src` into scratch
        // strictly frees that destination on the very next iteration.
        let cyc_idx = pending
            .iter()
            .position(|(_, src, _)| pending.iter().any(|(d, _, _)| d == src))
            .expect("cycle in parallel moves must contain a written source");
        let (dst, src, lane) = pending.swap_remove(cyc_idx);
        let scratch = if lane.is_float() {
            Loc::Fpr(VReg::V31)
        } else {
            Loc::Gpr(Reg::X0)
        };
        emit_one_move(asm, scratch, src, lane);
        // Redirect any pending reads of `src` to `scratch`.
        for (_, p_src, _) in &mut pending {
            if *p_src == src {
                *p_src = scratch;
            }
        }
        // Emit `dst <- scratch` after the cycle unwinds (put it back at the end).
        pending.push((dst, scratch, lane));
    }
}

fn emit_one_move(asm: &mut Asm, dst: Loc, src: Loc, lane: Lane) {
    if dst == src {
        return;
    }
    match (dst, src) {
        (Loc::Gpr(d), Loc::Gpr(s)) => asm.mov(lane.is_wide(), d, s),
        (Loc::Fpr(d), Loc::Fpr(s)) => asm.fmov_reg(lane.is_wide(), d, s),
        (Loc::Gpr(d), _) => load_gpr(asm, d, src, lane),
        (_, Loc::Gpr(s)) => store_gpr(asm, dst, s, lane),
        (Loc::Fpr(d), _) => load_fpr(asm, d, src, lane),
        (_, Loc::Fpr(s)) => store_fpr(asm, dst, s, lane),
        (Loc::Stack(d_off), Loc::Const32(bits)) => {
            if bits == 0 {
                asm.str(false, Reg::XZR, Reg::SP, d_off);
            } else {
                asm.mov_imm32(Reg::X1, bits);
                asm.str(false, Reg::X1, Reg::SP, d_off);
            }
        }
        (Loc::Stack(d_off), Loc::Stack(s_off)) => {
            if lane.is_float() {
                asm.ldr_fp(lane.is_wide(), VReg::V30, Reg::SP, s_off);
                asm.str_fp(lane.is_wide(), VReg::V30, Reg::SP, d_off);
            } else {
                // Use X1 (never X16/X17, which `asm.ldr`/`asm.str` use for large unaligned offsets).
                asm.ldr(lane.is_wide(), Reg::X1, Reg::SP, s_off);
                asm.str(lane.is_wide(), Reg::X1, Reg::SP, d_off);
            }
        }
        (Loc::Const32(_), _) => unreachable!("cannot move into Const32"),
    }
}
