//! Vector register allocation, SSA zero-copy aliasing, and SIMD loop/branch planning for x86-64.

use std::collections::{HashMap, HashSet};

use entelechy_abi::Type;
use entelechy_ir::{BinaryOp, Function, Instruction, Intrinsic, Module, Op, ValueId};

use super::VLoc;
use crate::layout::{self, ConstMatchTable, field_offset};
use crate::native::analysis::{RowInvariantPlan, can_inline_linear, port_encoding};
use crate::native::simd_common::{
    CoalesceKind, block_uses_own_index, is_branchless_safe, is_pure_branchless_safe,
    until_zero_lane,
};
use crate::native::x86_64::asm::{X64Target, Xmm};

pub(super) struct VRegPlan {
    pub(super) vlocs: Vec<Vec<VLoc>>,
    pub(super) aliased: Vec<bool>,
    pub(super) stack_bytes: u32,
    pub(super) used_callee_xmms: Vec<Xmm>,
    pub(super) has_ext_calls: bool,
    /// Live allocated `Xmm`s to save/restore around each `ext_call` instruction id.
    pub(super) ext_live_xmms: HashMap<u32, Vec<Xmm>>,
    /// Maximum number of live `Xmm`s saved at any single `ext_call` site.
    pub(super) max_ext_live: usize,
    pub(super) loop_active: HashMap<u32, VLoc>,
    pub(super) loop_idx_vec: HashMap<u32, VLoc>,
    pub(super) loop_limit: HashMap<u32, VLoc>,
    pub(super) loop_ran: HashMap<u32, VLoc>,
    pub(super) if_coalesce: HashMap<u32, CoalesceKind>,
}

const CALLER_XMMS_5: [Xmm; 5] = [Xmm::XMM1, Xmm::XMM2, Xmm::XMM3, Xmm::XMM4, Xmm::XMM5];
pub(super) const CALLEE_XMMS_8: [Xmm; 8] = [
    Xmm::XMM6,
    Xmm::XMM7,
    Xmm::XMM8,
    Xmm::XMM9,
    Xmm::XMM10,
    Xmm::XMM11,
    Xmm::XMM12,
    Xmm::XMM13,
];
pub(super) const TRAP_XMM: Xmm = Xmm::XMM13;

#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_vregs(
    target: X64Target,
    module: &Module,
    func: &Function,
    types: &[Type],
    uniform: &[bool],
    global_safe_arith: &HashSet<u32>,
    const_fn_words: &[Option<Vec<u32>>],
    const_tables: &HashMap<u32, ConstMatchTable>,
    row_inv: Option<&RowInvariantPlan>,
    reserve_trap_reg: bool,
    avx2: bool,
) -> VRegPlan {
    let vec_bytes: u32 = if avx2 { 32 } else { 16 };
    // Under AVX2, C-ABI calls clobber upper 128 bits of ALL YMM0..YMM15 even on Win64!
    let ext_call_clobbers_all = avx2 || !target.win64;
    let slots = func.slot_count();
    let mut nlanes_of = vec![0usize; slots];
    let mut def_pos = vec![u32::MAX; slots];
    let mut last_use: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut lane_weight: Vec<Vec<u32>> = vec![Vec::new(); slots];
    let mut alias_of: Vec<Option<Vec<(u32, usize)>>> = vec![None; slots];
    let mut zero_copy_alias = vec![false; slots];
    let mut const32_vals: Vec<Option<Vec<u32>>> = vec![None; slots];
    let mut ext_calls: Vec<u32> = Vec::new();
    let mut ext_call_sites: Vec<(u32, u32, u32)> = Vec::new();
    let mut vfn_calls: Vec<u32> = Vec::new();
    let mut vfn_call_sites: Vec<(u32, u32)> = Vec::new();
    let mut if_coalesce: HashMap<u32, CoalesceKind> = HashMap::new();
    let mut spend_end: HashMap<u32, u32> = HashMap::new();

    #[derive(Clone, Copy)]
    struct LoopAllocMeta {
        id: u32,
        start: u32,
        end: u32,
        weight: u32,
        need_active: bool,
        need_idx_vec: bool,
        need_limit: bool,
    }
    let mut loop_metas: Vec<LoopAllocMeta> = Vec::new();

    #[inline]
    fn weight_for(depth: u32, cond_depth: u32) -> u32 {
        let base = 1u32.checked_shl(depth.min(5) * 2).unwrap_or(1024);
        (base >> cond_depth.min(4)).max(1)
    }

    struct Walk<'a> {
        target: X64Target,
        module: &'a Module,
        types: &'a [Type],
        uniform: &'a [bool],
        global_safe_arith: &'a HashSet<u32>,
        const_fn_words: &'a [Option<Vec<u32>>],
        const_tables: &'a HashMap<u32, ConstMatchTable>,
        pos: u32,
        nlanes_of: &'a mut [usize],
        def_pos: &'a mut [u32],
        last_use: &'a mut [Vec<u32>],
        lane_weight: &'a mut [Vec<u32>],
        alias_of: &'a mut [Option<Vec<(u32, usize)>>],
        zero_copy_alias: &'a mut [bool],
        const32_vals: &'a mut [Option<Vec<u32>>],
        ext_calls: &'a mut Vec<u32>,
        ext_call_sites: &'a mut Vec<(u32, u32, u32)>,
        vfn_calls: &'a mut Vec<u32>,
        vfn_call_sites: &'a mut Vec<(u32, u32)>,
        if_coalesce: &'a mut HashMap<u32, CoalesceKind>,
        loop_metas: &'a mut Vec<LoopAllocMeta>,
        spend_end: &'a mut HashMap<u32, u32>,
        loop_stack: Vec<u32>,
    }

    impl Walk<'_> {
        #[inline]
        fn resolve(&self, id: u32, lane: usize) -> (u32, usize) {
            if let Some(roots) = &self.alias_of[id as usize] {
                roots[lane]
            } else {
                (id, lane)
            }
        }

        #[inline]
        fn const32_lane(&self, id: u32, lane: usize) -> Option<u32> {
            let (rid, rlane) = self.resolve(id, lane);
            self.const32_vals[rid as usize]
                .as_ref()
                .and_then(|w| w.get(rlane).copied())
        }

        #[inline]
        fn matches_target(
            &self,
            val: ValueId,
            target_root: u32,
            nlanes: usize,
            zero_lane: Option<usize>,
        ) -> bool {
            nlanes > 0
                && self.nlanes_of[val.0 as usize] == nlanes
                && (0..nlanes).all(|k| {
                    self.resolve(val.0, k) == self.resolve(target_root, k)
                        || (zero_lane == Some(k) && self.const32_lane(val.0, k) == Some(0))
                })
        }

        fn mark_use(&mut self, id: ValueId, p: u32, depth: u32, cond_depth: u32) {
            let idx = id.0 as usize;
            if idx >= self.last_use.len() {
                return;
            }
            let boost = weight_for(depth, cond_depth);
            if let Some(roots) = &self.alias_of[idx] {
                for &(rid, rlane) in roots {
                    let r = rid as usize;
                    if let Some(lu) = self.last_use[r].get_mut(rlane) {
                        *lu = (*lu).max(p);
                    }
                    if let Some(w) = self.lane_weight[r].get_mut(rlane) {
                        *w = w.saturating_add(boost);
                    }
                }
            } else {
                for lu in &mut self.last_use[idx] {
                    *lu = (*lu).max(p);
                }
                for w in &mut self.lane_weight[idx] {
                    *w = w.saturating_add(boost);
                }
            }
        }

        fn init_lanes(&mut self, id: usize, n: usize, p: u32, weight: u32) {
            self.def_pos[id] = p;
            self.last_use[id].resize(n, p);
            for lu in &mut self.last_use[id] {
                *lu = (*lu).max(p);
            }
            self.lane_weight[id].resize(n, weight);
            for w in &mut self.lane_weight[id] {
                *w = (*w).max(weight);
            }
        }

        fn walk_block_into(
            &mut self,
            block: &entelechy_ir::Block,
            depth: u32,
            cond_depth: u32,
            coalesce_dst: Option<(u32, bool, Option<usize>)>,
        ) {
            let last_idx = block.body.len().checked_sub(1);
            for (i, inst) in block.body.iter().enumerate() {
                let target = if last_idx == Some(i) && inst.id == block.result {
                    coalesce_dst
                } else {
                    None
                };
                self.walk_inst(inst, None, depth, cond_depth, target);
            }
        }

        fn walk_slice(&mut self, body: &[Instruction], depth: u32, cond_depth: u32) {
            for inst in body {
                self.walk_inst(inst, None, depth, cond_depth, None);
            }
        }

        fn walk_inst(
            &mut self,
            inst: &Instruction,
            coord_yz: Option<&HashMap<u32, (u32, bool)>>,
            depth: u32,
            cond_depth: u32,
            coalesce_dst: Option<(u32, bool, Option<usize>)>,
        ) {
            let base_w = weight_for(depth, cond_depth);
            let id = inst.id.0 as usize;
            let nlanes = layout::lanes(self.module, inst.ty).len();
            self.nlanes_of[id] = nlanes;

            if coord_yz.is_some_and(|m| m.contains_key(&inst.id.0)) {
                self.pos += 1;
                self.init_lanes(id, nlanes, self.pos, base_w);
                return;
            }

            if nlanes > 0 {
                match &inst.op {
                    Op::Carried => {
                        if let Some(&lid) = self.loop_stack.last() {
                            let roots: Vec<(u32, usize)> =
                                (0..nlanes).map(|k| self.resolve(lid, k)).collect();
                            self.alias_of[id] = Some(roots);
                            self.zero_copy_alias[id] = true;
                            return;
                        }
                    }
                    Op::Extract(source, component) => {
                        let (start, n) = match self.types[source.0 as usize] {
                            Type::Struct(si) => {
                                (field_offset(self.module, si, *component as usize), nlanes)
                            }
                            other if other.order().is_some() => {
                                let n = usize::from(other.order().unwrap_or(1));
                                (*component as usize * n, n)
                            }
                            _ => (*component as usize, 1),
                        };
                        let roots: Vec<(u32, usize)> = (start..start + n)
                            .map(|k| self.resolve(source.0, k))
                            .collect();
                        self.alias_of[id] = Some(roots);
                        self.zero_copy_alias[id] = true;
                        return;
                    }
                    Op::Construct(parts) => {
                        let needs_cvt = inst.ty.components().is_some()
                            && parts.iter().any(|p| {
                                matches!(self.types[p.0 as usize], Type::Int | Type::Bool)
                            });
                        if !needs_cvt {
                            let mut roots = Vec::with_capacity(nlanes);
                            for p in parts {
                                let pn = self.nlanes_of[p.0 as usize];
                                for k in 0..pn {
                                    roots.push(self.resolve(p.0, k));
                                }
                            }
                            if roots.len() == nlanes {
                                self.alias_of[id] = Some(roots);
                                self.zero_copy_alias[id] = true;
                                return;
                            }
                        }
                    }
                    _ => {}
                }
            }

            self.pos += 1;
            match &inst.op {
                Op::Const(v) if nlanes > 0 => {
                    self.const32_vals[id] = Some(v.words());
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    return;
                }
                Op::Call(callee, args)
                    if args.is_empty()
                        && nlanes > 0
                        && self.const_fn_words[*callee as usize].is_some() =>
                {
                    self.const32_vals[id] = self.const_fn_words[*callee as usize].clone();
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    return;
                }
                Op::Spend(lid) => {
                    self.spend_end
                        .entry(lid.0)
                        .and_modify(|e| *e = (*e).max(self.pos))
                        .or_insert(self.pos);
                }
                Op::Unary(_, a)
                | Op::Extract(a, _)
                | Op::At(_, a)
                | Op::AtLinear(_, a)
                | Op::Key(a)
                | Op::Button(a)
                | Op::Typed(a)
                | Op::Stick(a) => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                }
                Op::Part { at: Some(a), .. } => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                }
                Op::Binary(_, a, b) | Op::Subscript(a, b) => {
                    self.mark_use(*a, self.pos, depth, cond_depth);
                    self.mark_use(*b, self.pos, depth, cond_depth);
                }
                Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
                    for p in parts {
                        self.mark_use(*p, self.pos, depth, cond_depth);
                    }
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    self.mark_use(*condition, self.pos, depth, cond_depth);
                    let pure_branchless = is_pure_branchless_safe(
                        &then.body,
                        self.types,
                        self.global_safe_arith,
                        self.target.features.fma,
                    ) && is_pure_branchless_safe(
                        &otherwise.body,
                        self.types,
                        self.global_safe_arith,
                        self.target.features.fma,
                    );
                    let uniform_cond = self.uniform[condition.0 as usize];
                    let mut pure_then_heavy_else = false;
                    let (coalesced, child_then_target, child_else_target) =
                        if let Some((target_root, masked, zero_lane)) = coalesce_dst {
                            let keep_else = otherwise.body.is_empty()
                                && self.matches_target(
                                    otherwise.result,
                                    target_root,
                                    nlanes,
                                    zero_lane,
                                );
                            let keep_then = then.body.is_empty()
                                && self.matches_target(then.result, target_root, nlanes, zero_lane);
                            if keep_else || keep_then {
                                let roots: Vec<(u32, usize)> =
                                    (0..nlanes).map(|k| self.resolve(target_root, k)).collect();
                                self.alias_of[id] = Some(roots);
                                self.if_coalesce.insert(
                                    inst.id.0,
                                    if keep_else {
                                        CoalesceKind::KeepElse
                                    } else {
                                        CoalesceKind::KeepThen
                                    },
                                );
                                let next_target = (!pure_branchless).then_some((
                                    target_root,
                                    masked || !uniform_cond,
                                    zero_lane,
                                ));
                                (
                                    true,
                                    if keep_else { next_target } else { None },
                                    if keep_then { next_target } else { None },
                                )
                            } else if !pure_branchless
                                && !uniform_cond
                                && is_pure_branchless_safe(
                                    &then.body,
                                    self.types,
                                    self.global_safe_arith,
                                    self.target.features.fma,
                                )
                                && !otherwise.body.is_empty()
                                && !is_branchless_safe(&otherwise.body)
                            {
                                let roots: Vec<(u32, usize)> =
                                    (0..nlanes).map(|k| self.resolve(target_root, k)).collect();
                                self.alias_of[id] = Some(roots);
                                self.if_coalesce
                                    .insert(inst.id.0, CoalesceKind::PureThenHeavyElse);
                                pure_then_heavy_else = true;
                                (true, None, Some((target_root, true, zero_lane)))
                            } else {
                                (false, None, None)
                            }
                        } else {
                            (false, None, None)
                        };
                    if !coalesced {
                        self.pos += 1;
                        self.init_lanes(id, nlanes, self.pos, base_w);
                    }
                    self.pos += 1;
                    let branch_cd = cond_depth.saturating_add(1);
                    if pure_then_heavy_else {
                        self.walk_block_into(otherwise, depth, branch_cd, child_else_target);
                        self.mark_use(otherwise.result, self.pos, depth, branch_cd);
                        self.pos += 1;
                        self.walk_block_into(then, depth, branch_cd, None);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.mark_use(*condition, self.pos, depth, cond_depth);
                    } else {
                        self.walk_block_into(then, depth, branch_cd, child_then_target);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.pos += 1;
                        self.walk_block_into(otherwise, depth, branch_cd, child_else_target);
                        self.mark_use(otherwise.result, self.pos, depth, branch_cd);
                        self.mark_use(then.result, self.pos, depth, branch_cd);
                        self.mark_use(*condition, self.pos, depth, cond_depth);
                    }
                    self.pos += 1;
                    if !coalesced {
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(self.pos);
                        }
                    }
                    return;
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    self.mark_use(*scrutinee, self.pos, depth, cond_depth);
                    if !self.const_tables.contains_key(&inst.id.0) {
                        self.pos += 1;
                        self.init_lanes(id, nlanes, self.pos, base_w);
                        self.pos += 1;
                        let arm_cd = cond_depth.saturating_add(1);
                        for (_, arm) in arms {
                            self.mark_use(*scrutinee, self.pos, depth, cond_depth);
                            self.walk_slice(&arm.body, depth, arm_cd);
                            self.mark_use(arm.result, self.pos, depth, arm_cd);
                            self.pos += 1;
                        }
                        self.walk_slice(&otherwise.body, depth, arm_cd);
                        self.mark_use(otherwise.result, self.pos, depth, arm_cd);
                        self.pos += 1;
                        for lu in &mut self.last_use[id] {
                            *lu = (*lu).max(self.pos);
                        }
                        return;
                    }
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
                        self.mark_use(*b, loop_start, depth, cond_depth);
                    }
                    self.mark_use(*init, loop_start, depth, cond_depth);
                    let carry_w = base_w.saturating_add(16u32 << (depth.min(4) * 2));
                    self.init_lanes(id, nlanes, loop_start, carry_w);
                    self.loop_stack.push(inst.id.0);
                    self.pos += 1;
                    if let Some(u) = until {
                        self.walk_slice(&u.body, depth + 1, cond_depth);
                        self.mark_use(u.result, self.pos, depth + 1, cond_depth);
                        self.pos += 1;
                    }
                    let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
                    let loop_is_masked = until.is_some() || !uniform_bound;
                    let zero_lane = until
                        .as_ref()
                        .and_then(|u| until_zero_lane(u, self.module, self.types));
                    let loop_target =
                        (nlanes > 0).then_some((inst.id.0, loop_is_masked, zero_lane));
                    self.walk_block_into(body, depth + 1, cond_depth, loop_target);
                    self.mark_use(body.result, self.pos, depth + 1, cond_depth);
                    self.pos += 1;
                    let loop_end = self.pos;
                    self.loop_stack.pop();
                    for slot in 0..self.def_pos.len() {
                        if self.def_pos[slot] < loop_start {
                            for lu in &mut self.last_use[slot] {
                                if *lu >= loop_start {
                                    *lu = (*lu).max(loop_end);
                                }
                            }
                        }
                    }
                    for lu in &mut self.last_use[id] {
                        *lu = (*lu).max(loop_end);
                    }
                    let uses_index = block_uses_own_index(&body.body)
                        || until
                            .as_ref()
                            .is_some_and(|u| block_uses_own_index(&u.body));
                    self.loop_metas.push(LoopAllocMeta {
                        id: inst.id.0,
                        start: loop_start,
                        end: loop_end,
                        weight: carry_w,
                        need_active: loop_is_masked,
                        need_idx_vec: uses_index || (loop_is_masked && bound.is_some()),
                        need_limit: loop_is_masked && bound.is_some(),
                    });
                    return;
                }
                _ => {}
            }

            let is_fallback_linear = matches!(
                &inst.op,
                Op::AtLinear(input, pos_id)
                    if !can_inline_linear(
                        port_encoding(self.module, *input),
                        self.types[pos_id.0 as usize],
                        inst.ty,
                        self.module.manifest.inputs[*input as usize].ty.schema.value_words(),
                    )
            );
            let is_vfn_call = matches!(inst.op, Op::Call(..));
            let is_fma_call =
                matches!(&inst.op, Op::Intrinsic(Intrinsic::Fma, _)) && !self.target.features.fma;
            let is_ext_call = is_fallback_linear
                || is_fma_call
                || matches!(
                    &inst.op,
                    Op::PointerDown | Op::Key(..) | Op::Button(..) | Op::Typed(..)
                )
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
                    )
                )
                || matches!(
                    &inst.op,
                    Op::Binary(BinaryOp::Rem, a, _) if !self.types[a.0 as usize].is_int_kind()
                );

            if is_vfn_call {
                self.pos += 1;
                self.vfn_calls.push(self.pos);
                self.vfn_call_sites.push((inst.id.0, self.pos));
                self.pos += 1;
            } else if is_ext_call {
                self.pos += 1;
                let c_lo = self.pos;
                self.ext_calls.push(c_lo);
                self.pos += 1;
                let multi_call = is_fallback_linear
                    || is_fma_call
                    || matches!(inst.op, Op::Key(..) | Op::Button(..) | Op::Typed(..))
                    || nlanes > 1;
                if multi_call {
                    match &inst.op {
                        Op::AtLinear(_, a) | Op::Key(a) | Op::Button(a) | Op::Typed(a) => {
                            self.mark_use(*a, self.pos, depth, cond_depth)
                        }
                        Op::Binary(_, a, b) => {
                            self.mark_use(*a, self.pos, depth, cond_depth);
                            self.mark_use(*b, self.pos, depth, cond_depth);
                        }
                        Op::Intrinsic(_, parts) => {
                            for p in parts {
                                self.mark_use(*p, self.pos, depth, cond_depth);
                            }
                        }
                        _ => {}
                    }
                    self.init_lanes(id, nlanes, self.pos, base_w);
                    self.pos += 1;
                    let c_hi = self.pos;
                    self.ext_calls.push(c_hi);
                    self.pos += 1;
                    for lu in &mut self.last_use[id] {
                        *lu = (*lu).max(self.pos);
                    }
                    self.ext_call_sites.push((inst.id.0, c_lo, c_hi));
                    return;
                }
                self.ext_call_sites.push((inst.id.0, c_lo, c_lo));
            }
            self.init_lanes(id, nlanes, self.pos, base_w);
        }
    }

    let mut w = Walk {
        target,
        module,
        types,
        uniform,
        global_safe_arith,
        const_fn_words,
        const_tables,
        pos: 1,
        nlanes_of: &mut nlanes_of,
        def_pos: &mut def_pos,
        last_use: &mut last_use,
        lane_weight: &mut lane_weight,
        alias_of: &mut alias_of,
        zero_copy_alias: &mut zero_copy_alias,
        const32_vals: &mut const32_vals,
        ext_calls: &mut ext_calls,
        ext_call_sites: &mut ext_call_sites,
        vfn_calls: &mut vfn_calls,
        vfn_call_sites: &mut vfn_call_sites,
        if_coalesce: &mut if_coalesce,
        loop_metas: &mut loop_metas,
        spend_end: &mut spend_end,
        loop_stack: Vec::new(),
    };
    let row_loop_start = if let Some(ri) = row_inv
        && !ri.hoisted.is_empty()
    {
        for inst in &func.body {
            if ri.hoisted.contains(&inst.id.0) {
                w.walk_inst(inst, Some(&ri.coord_yz), 0, 0, None);
            }
        }
        w.pos += 1;
        let ls = w.pos;
        for inst in &func.body {
            if !ri.hoisted.contains(&inst.id.0) {
                w.walk_inst(inst, None, 1, 0, None);
            }
        }
        Some(ls)
    } else {
        w.walk_slice(&func.body, 0, 0);
        None
    };
    w.pos += 1;
    let final_pos = w.pos;
    for res in &func.results {
        w.mark_use(*res, final_pos, 1, 0);
    }
    if let Some(ls) = row_loop_start {
        for slot in 0..def_pos.len() {
            if def_pos[slot] < ls {
                for lu in &mut last_use[slot] {
                    if *lu >= ls {
                        *lu = (*lu).max(final_pos);
                    }
                }
            }
        }
    }

    let has_in = |list: &[u32], start: u32, end: u32| -> bool {
        if start >= end || list.is_empty() {
            return false;
        }
        let idx = list.partition_point(|&c| c <= start);
        list.get(idx).is_some_and(|&c| c < end)
    };

    #[derive(Clone, Copy)]
    enum VTarget {
        Value { id: u32, lane: usize },
        LoopActive(u32),
        LoopIdxVec(u32),
        LoopLimit(u32),
        LoopRan(u32),
    }

    #[derive(Clone, Copy)]
    struct VInterval {
        target: VTarget,
        start: u32,
        end: u32,
        crosses_ext: bool,
        crosses_vfn: bool,
        weight: u32,
    }

    let mut vlocs: Vec<Vec<VLoc>> = vec![Vec::new(); slots];
    let mut loop_active: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_idx_vec: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_limit: HashMap<u32, VLoc> = HashMap::new();
    let mut loop_ran: HashMap<u32, VLoc> = HashMap::new();
    let mut intervals: Vec<VInterval> = Vec::new();
    for id in 0..slots {
        if alias_of[id].is_some() {
            continue;
        }
        if let Some(words) = &const32_vals[id] {
            vlocs[id] = words.iter().map(|&w| VLoc::Const32(w)).collect();
            continue;
        }
        let n = if def_pos[id] == u32::MAX {
            0
        } else {
            nlanes_of[id]
        };
        vlocs[id] = vec![VLoc::Stack(0); n];
        if n > 0 {
            let start = def_pos[id];
            for lane in 0..n {
                let end = last_use[id].get(lane).copied().unwrap_or(start).max(start);
                let weight = lane_weight[id].get(lane).copied().unwrap_or(1);
                intervals.push(VInterval {
                    target: VTarget::Value {
                        id: id as u32,
                        lane,
                    },
                    start,
                    end,
                    crosses_ext: has_in(&ext_calls, start, end),
                    crosses_vfn: has_in(&vfn_calls, start, end),
                    weight,
                });
            }
        }
    }

    let counts_work = module.counts_work();
    for lm in &loop_metas {
        if lm.need_active {
            intervals.push(VInterval {
                target: VTarget::LoopActive(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(128),
            });
        }
        if lm.need_idx_vec {
            intervals.push(VInterval {
                target: VTarget::LoopIdxVec(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(96),
            });
        }
        if lm.need_limit {
            intervals.push(VInterval {
                target: VTarget::LoopLimit(lm.id),
                start: lm.start,
                end: lm.end,
                crosses_ext: has_in(&ext_calls, lm.start, lm.end),
                crosses_vfn: has_in(&vfn_calls, lm.start, lm.end),
                weight: lm.weight.saturating_add(64),
            });
        }
        if counts_work {
            let ran_end = spend_end.get(&lm.id).copied().unwrap_or(lm.end).max(lm.end);
            intervals.push(VInterval {
                target: VTarget::LoopRan(lm.id),
                start: lm.start,
                end: ran_end,
                crosses_ext: has_in(&ext_calls, lm.start, ran_end),
                crosses_vfn: has_in(&vfn_calls, lm.start, ran_end),
                weight: lm.weight.saturating_add(80),
            });
        }
    }

    let set_loc = |target: VTarget,
                   loc: VLoc,
                   vlocs: &mut [Vec<VLoc>],
                   loop_active: &mut HashMap<u32, VLoc>,
                   loop_idx_vec: &mut HashMap<u32, VLoc>,
                   loop_limit: &mut HashMap<u32, VLoc>,
                   loop_ran: &mut HashMap<u32, VLoc>| {
        match target {
            VTarget::Value { id, lane } => vlocs[id as usize][lane] = loc,
            VTarget::LoopActive(id) => {
                loop_active.insert(id, loc);
            }
            VTarget::LoopIdxVec(id) => {
                loop_idx_vec.insert(id, loc);
            }
            VTarget::LoopLimit(id) => {
                loop_limit.insert(id, loc);
            }
            VTarget::LoopRan(id) => {
                loop_ran.insert(id, loc);
            }
        }
    };

    intervals.sort_by_key(|iv| (iv.start, std::cmp::Reverse(iv.weight)));
    let callee_slice = if reserve_trap_reg {
        &CALLEE_XMMS_8[..7] // XMM13 pinned as `trap_vec`!
    } else {
        &CALLEE_XMMS_8[..]
    };
    let mut free_caller: Vec<Xmm> = CALLER_XMMS_5.iter().rev().copied().collect();
    let mut free_callee: Vec<Xmm> = callee_slice.iter().rev().copied().collect();
    let mut active: Vec<(VInterval, Xmm, bool)> = Vec::new();
    let mut active_spills: Vec<(u32, i32)> = Vec::new();
    let mut free_spills: Vec<(u32, i32)> = Vec::new();
    let mut stack_cursor = (target.outgoing_arg_bytes() + 15) & !15;
    let mut used_callee_xmms: Vec<Xmm> = Vec::new();

    for &iv in &intervals {
        let mut i = 0;
        while i < active.len() {
            if active[i].0.end < iv.start {
                let (_, r, is_callee) = active.swap_remove(i);
                if is_callee {
                    free_callee.push(r);
                } else {
                    free_caller.push(r);
                }
            } else {
                i += 1;
            }
        }
        let mut si = 0;
        while si < active_spills.len() {
            if active_spills[si].0 < iv.start {
                let (end, off) = active_spills.swap_remove(si);
                free_spills.push((end, off));
            } else {
                si += 1;
            }
        }

        // Values spanning internal `vfn` or external C-ABI calls stay in vector registers!
        // Prefer callee-saved `XMM6..XMM12` for `crosses_vfn` (and Win64 SSE `crosses_ext`),
        // falling back to `XMM1..XMM5` (saved only at the rare call site!) before spilling.
        let prefer_callee = iv.crosses_vfn || (iv.crosses_ext && !ext_call_clobbers_all);
        let picked = if prefer_callee {
            free_callee
                .pop()
                .map(|r| (r, true))
                .or_else(|| free_caller.pop().map(|r| (r, false)))
        } else {
            free_caller
                .pop()
                .map(|r| (r, false))
                .or_else(|| free_callee.pop().map(|r| (r, true)))
        };

        if let Some((reg, is_callee)) = picked {
            if is_callee && !used_callee_xmms.contains(&reg) {
                used_callee_xmms.push(reg);
            }
            active.push((iv, reg, is_callee));
            set_loc(
                iv.target,
                VLoc::Reg(reg),
                &mut vlocs,
                &mut loop_active,
                &mut loop_idx_vec,
                &mut loop_limit,
                &mut loop_ran,
            );
        } else {
            let victim = active
                .iter()
                .enumerate()
                .filter(|(_, (act, _, _))| act.weight < iv.weight)
                .min_by_key(|(_, (act, _, _))| (act.weight, std::cmp::Reverse(act.end)))
                .map(|(idx, _)| idx);

            if let Some(vidx) = victim {
                let (v_iv, reg, is_callee) = active.swap_remove(vidx);
                let off = free_spills
                    .iter()
                    .position(|&(last_end, _)| last_end < v_iv.start)
                    .map(|idx| free_spills.swap_remove(idx).1)
                    .unwrap_or_else(|| {
                        let o = stack_cursor as i32;
                        stack_cursor += vec_bytes;
                        o
                    });
                active_spills.push((v_iv.end, off));
                set_loc(
                    v_iv.target,
                    VLoc::Stack(off),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
                active.push((iv, reg, is_callee));
                set_loc(
                    iv.target,
                    VLoc::Reg(reg),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
            } else {
                let off = free_spills
                    .iter()
                    .position(|&(last_end, _)| last_end < iv.start)
                    .map(|idx| free_spills.swap_remove(idx).1)
                    .unwrap_or_else(|| {
                        let o = stack_cursor as i32;
                        stack_cursor += vec_bytes;
                        o
                    });
                active_spills.push((iv.end, off));
                set_loc(
                    iv.target,
                    VLoc::Stack(off),
                    &mut vlocs,
                    &mut loop_active,
                    &mut loop_idx_vec,
                    &mut loop_limit,
                    &mut loop_ran,
                );
            }
        }
    }

    // Compute exact live clobbered vector regs spanning each external C-ABI call site
    // (AVX2 or SysV: `1..13`; Win64 SSE: `1..5`) and each internal `vfn` call site (`1..5`).
    let mut ext_live_xmms: HashMap<u32, Vec<Xmm>> = HashMap::new();
    let mut max_ext_live: usize = 0;
    if !ext_call_sites.is_empty() || !vfn_call_sites.is_empty() {
        let mut reg_intervals: Vec<(u32, u32, Xmm)> = Vec::new();
        for iv in &intervals {
            let loc = match iv.target {
                VTarget::Value { id, lane } => vlocs[id as usize][lane],
                VTarget::LoopActive(id) => loop_active[&id],
                VTarget::LoopIdxVec(id) => loop_idx_vec[&id],
                VTarget::LoopLimit(id) => loop_limit[&id],
                VTarget::LoopRan(id) => loop_ran[&id],
            };
            if let VLoc::Reg(r) = loc {
                reg_intervals.push((iv.start, iv.end, r));
            }
        }
        for &(inst_id, c_lo, c_hi) in &ext_call_sites {
            let mut mask: u16 = 0;
            for &(s, e, r) in &reg_intervals {
                if (ext_call_clobbers_all || r.0 <= 5)
                    && ((s < c_lo && c_lo < e) || (s < c_hi && c_hi < e))
                {
                    mask |= 1u16 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 1..14u8 {
                    if (mask & (1u16 << bit)) != 0 {
                        regs.push(Xmm(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_xmms.insert(inst_id, regs);
            }
        }
        for &(inst_id, c_pos) in &vfn_call_sites {
            let mut mask: u16 = 0;
            for &(s, e, r) in &reg_intervals {
                if r.0 <= 5 && s < c_pos && c_pos < e {
                    mask |= 1u16 << r.0;
                }
            }
            if mask != 0 {
                let mut regs = Vec::with_capacity(mask.count_ones() as usize);
                for bit in 1..=5u8 {
                    if (mask & (1u16 << bit)) != 0 {
                        regs.push(Xmm(bit));
                    }
                }
                max_ext_live = max_ext_live.max(regs.len());
                ext_live_xmms.insert(inst_id, regs);
            }
        }
    }

    for (id, roots_opt) in alias_of.iter().enumerate() {
        if let Some(roots) = roots_opt {
            vlocs[id] = roots
                .iter()
                .map(|&(rid, rlane)| vlocs[rid as usize][rlane])
                .collect();
        }
    }
    let aliased = zero_copy_alias;

    used_callee_xmms.sort_by_key(|r| r.0);

    VRegPlan {
        vlocs,
        aliased,
        stack_bytes: stack_cursor,
        used_callee_xmms,
        has_ext_calls: !ext_calls.is_empty(),
        ext_live_xmms,
        max_ext_live,
        loop_active,
        loop_idx_vec,
        loop_limit,
        loop_ran,
        if_coalesce,
    }
}
