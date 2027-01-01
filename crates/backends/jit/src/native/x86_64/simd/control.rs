//! Control-flow (`If`, `Match`, `Loop`) and SIMD helper-call emission for x86-64.

use entelechy_ir::ValueId;

use super::regalloc::TRAP_XMM;
use super::{Sfx, VLoc};
use crate::native::simd_common::{
    CoalesceKind, block_uses_own_index, is_branchless_safe, is_pure_branchless_safe,
};
use crate::native::x86_64::asm::{Cc, Label, Reg, Xmm};

impl Sfx<'_> {
    pub(super) fn emit_call(
        &mut self,
        inst_id: u32,
        callee: usize,
        args: &[ValueId],
        dst: &[VLoc],
    ) {
        if !dst.is_empty() && dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
            return;
        }
        let vbytes = self.vbytes;
        let mut arg_off = self.call_arg_off;
        for a in args {
            for &loc in &self.vlocs[a.0 as usize].clone() {
                let vr = self.read_v(loc, Xmm::XMM14);
                self.v_store_m(Reg::RSP, arg_off, vr);
                arg_off += vbytes;
            }
        }
        let act_off = if self.predicated {
            match self.cur_active {
                VLoc::Stack(off) => off,
                VLoc::Reg(r) => {
                    self.v_store_m(Reg::RSP, self.call_active_off, r);
                    self.call_active_off
                }
                VLoc::Const32(bits) => {
                    self.splat_u32(Xmm::XMM14, bits);
                    self.v_store_m(Reg::RSP, self.call_active_off, Xmm::XMM14);
                    self.call_active_off
                }
            }
        } else {
            self.all_ones_off
        };
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_mr(Reg::RSP, off, r);
                } else {
                    self.asm.movdqu_mr(Reg::RSP, off, r);
                }
            }
        }
        if self.any_trap {
            self.v_store_m(Reg::RSP, self.trap_vec_off, TRAP_XMM);
        }
        self.asm.lea(Reg::RAX, Reg::RSP, self.call_arg_off);
        self.asm.lea(Reg::RCX, Reg::RSP, self.call_ret_off);
        self.asm.lea(Reg::RDX, Reg::RSP, act_off);
        self.asm.lea(Reg::R8, Reg::RSP, self.trap_vec_off);
        self.asm.lea(Reg::R9, Reg::RSP, self.work_vec_off);
        self.asm.call(self.vfn_labels[callee]);
        if self.any_trap {
            self.v_load_m(TRAP_XMM, Reg::RSP, self.trap_vec_off);
        }
        if let Some(regs) = self.ext_live_xmms.get(&inst_id) {
            for (i, &r) in regs.iter().enumerate() {
                let off = self.ext_save_off + (i as i32) * vbytes;
                if self.avx2 {
                    self.asm.vmovdqu_rm(r, Reg::RSP, off);
                } else {
                    self.asm.movdqu_rm(r, Reg::RSP, off);
                }
            }
        }

        for (k, &d) in dst.iter().enumerate() {
            let vd = Self::dst_v(d, Xmm::XMM14);
            self.v_load_m(vd, Reg::RSP, self.call_ret_off + (k as i32) * vbytes);
            self.commit_v(d, vd);
        }
    }

    /// Blends `dst[k] = blend(XMM0, true_locs[k], false_locs[k])` for every lane `k`,
    /// skipping no-op lanes (`true_locs[k] == dst[k] && false_locs[k] == dst[k]`)
    /// and staging through `loop_stage_off` if any cross-lane alias exists.
    pub(super) fn emit_blend_dst(&mut self, true_locs: &[VLoc], false_locs: &[VLoc], dst: &[VLoc]) {
        let vbytes = self.vbytes;
        let has_cross_alias = dst.len() > 1
            && (0..dst.len()).any(|k| {
                (0..dst.len())
                    .any(|j| j != k && (true_locs[j] == dst[k] || false_locs[j] == dst[k]))
            });
        if has_cross_alias {
            for k in 0..dst.len() {
                self.emit_blend_into_xmm14(true_locs[k], false_locs[k]);
                self.v_store_m(
                    Reg::RSP,
                    self.loop_stage_off + (k as i32) * vbytes,
                    Xmm::XMM14,
                );
            }
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::RSP, self.loop_stage_off + (k as i32) * vbytes);
                self.commit_v(d, vd);
            }
        } else {
            for k in 0..dst.len() {
                if true_locs[k] == dst[k] && false_locs[k] == dst[k] {
                    continue;
                }
                if self.avx2
                    && let VLoc::Reg(vd) = dst[k]
                {
                    let vf = self.read_v(false_locs[k], Xmm::XMM14);
                    let vt = self.read_v(true_locs[k], Xmm::XMM15);
                    self.asm.vblendvps(vd, vf, vt, Xmm::XMM0);
                } else {
                    self.emit_blend_into_xmm14(true_locs[k], false_locs[k]);
                    self.commit_v(dst[k], Xmm::XMM14);
                }
            }
        }
    }

    pub(super) fn emit_if(
        &mut self,
        id: u32,
        condition: ValueId,
        then: &entelechy_ir::Block,
        otherwise: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        let c_loc = self.vlocs[condition.0 as usize][0];
        let coalesce = self.if_coalesce.get(&id).copied();

        // Fast branchless select for empty or small pure fault-free `if/else`.
        if is_pure_branchless_safe(
            &then.body,
            self.types,
            self.global_safe_arith,
            self.target.features.fma,
        ) && is_pure_branchless_safe(
            &otherwise.body,
            self.types,
            self.global_safe_arith,
            self.target.features.fma,
        ) {
            self.emit_block(&then.body);
            self.emit_block(&otherwise.body);
            if self.mask_bools[condition.0 as usize] {
                self.load_v(Xmm::XMM0, c_loc);
            } else {
                let vc = self.read_v(c_loc, Xmm::XMM14);
                self.v_zero(Xmm::XMM0);
                self.v_sub_i(Xmm::XMM0, vc); // 0xFFFF_FFFF where true, 0 where false
            }
            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            match coalesce {
                Some(CoalesceKind::KeepElse) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(Xmm::XMM0, va);
                    }
                    self.emit_blend_dst(&tr, dst, dst);
                }
                Some(CoalesceKind::KeepThen) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_andn(Xmm::XMM0, va);
                    } else {
                        self.v_all_ones(Xmm::XMM15);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15);
                    }
                    self.emit_blend_dst(&er, dst, dst);
                }
                _ => {
                    self.emit_blend_dst(&tr, &er, dst);
                }
            }
            return;
        }

        // Uniform fast path: single scalar test+jump, unchanged `predicated`!
        if self.uniform[condition.0 as usize] {
            let vc = self.read_v(c_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vc);
            if coalesce == Some(CoalesceKind::KeepElse) {
                let done_lbl = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_lbl);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                if self.predicated {
                    if tr.iter().zip(dst).any(|(t, d)| t != d) {
                        self.load_v(Xmm::XMM0, self.cur_active);
                        self.emit_blend_dst(&tr, dst, dst);
                    }
                } else {
                    self.copy_vlocs_parallel(dst, &tr);
                }
                self.asm.bind(done_lbl);
                return;
            }
            if coalesce == Some(CoalesceKind::KeepThen) {
                let done_lbl = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::Ne, done_lbl);
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if self.predicated {
                    if er.iter().zip(dst).any(|(e, d)| e != d) {
                        self.load_v(Xmm::XMM0, self.cur_active);
                        self.emit_blend_dst(&er, dst, dst);
                    }
                } else {
                    self.copy_vlocs_parallel(dst, &er);
                }
                self.asm.bind(done_lbl);
                return;
            }
            let else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.jcc(Cc::E, else_lbl);

            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &tr);
            self.asm.jmp(done_lbl);

            self.asm.bind(else_lbl);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &er);
            self.asm.bind(done_lbl);
            return;
        }

        let depth = self.mask_depth;
        let then_mask_off = self.mask_slot(depth, 0);
        let else_mask_off = self.mask_slot(depth, 1);

        // Compute `then_mask = cur_active & cond_mask` and (when needed) `else_mask = cur_active & !cond_mask`.
        let fast_skip_to_else =
            !then.body.is_empty() && otherwise.body.is_empty() && !is_branchless_safe(&then.body);
        if self.mask_bools[condition.0 as usize] {
            self.load_v(Xmm::XMM14, c_loc);
        } else {
            let vc = self.read_v(c_loc, Xmm::XMM15);
            self.v_zero(Xmm::XMM14);
            self.v_sub_i(Xmm::XMM14, vc); // cond_mask
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM15);
            self.v_mov(Xmm::XMM0, Xmm::XMM14);
            self.v_and(Xmm::XMM0, va); // then_mask
            if !fast_skip_to_else {
                self.v_andn(Xmm::XMM14, va); // (~cond_mask) & cur_active = else_mask
            }
        } else {
            self.v_mov(Xmm::XMM0, Xmm::XMM14); // then_mask
            if !fast_skip_to_else {
                self.v_all_ones(Xmm::XMM15);
                self.v_xor(Xmm::XMM14, Xmm::XMM15); // else_mask
            }
        }

        if coalesce == Some(CoalesceKind::PureThenHeavyElse) {
            let flag_off = self.mask_slot(depth, 2);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;

            if self.predicated
                && let VLoc::Reg(r_act) = self.cur_active
            {
                let run_else_lbl = self.asm.label();
                let run_then_lbl = self.asm.label();
                let done_lbl = self.asm.label();

                self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
                self.asm.mov_mr(false, Reg::RSP, flag_off, Reg::RAX);
                self.v_ptest(Xmm::XMM0, Xmm::XMM0);
                self.asm.jcc(Cc::E, run_else_lbl);

                self.asm.mov_imm32(Reg::RAX, 1);
                self.asm.mov_mr(false, Reg::RSP, flag_off, Reg::RAX);
                self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
                self.v_store_m(Reg::RSP, else_mask_off, r_act);
                self.v_mov(r_act, Xmm::XMM14); // else_mask
                self.v_ptest(r_act, r_act);
                self.asm.jcc(Cc::E, run_then_lbl);

                self.asm.bind(run_else_lbl);
                self.mask_depth = depth + 1;
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.v_mov(Xmm::XMM0, r_act);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, flag_off);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_lbl);

                self.asm.bind(run_then_lbl);
                self.v_load_m(r_act, Reg::RSP, else_mask_off);
                self.cur_active = VLoc::Stack(then_mask_off);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                self.emit_blend_dst(&tr, dst, dst);

                self.asm.bind(done_lbl);
                self.predicated = saved_pred;
                self.cur_active = saved_active;
                self.mask_depth = depth;
                return;
            }

            self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
            self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);

            self.predicated = true;
            self.mask_depth = depth + 1;

            let skip_else_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, skip_else_lbl);
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if er.iter().zip(dst).any(|(e, d)| e != d) {
                self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                self.emit_blend_dst(&er, dst, dst);
            }
            self.asm.bind(skip_else_lbl);

            let done_lbl = self.asm.label();
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, done_lbl);
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
            self.asm.bind(done_lbl);

            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;
            return;
        }

        // Fast skip when `otherwise` is empty and no lane enters `then`.
        if fast_skip_to_else {
            let all_else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            if coalesce == Some(CoalesceKind::KeepElse) {
                self.asm.jcc(Cc::E, done_lbl);
            } else {
                self.asm.jcc(Cc::E, all_else_lbl);
            }

            self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;
            self.predicated = true;
            self.mask_depth = depth + 1;
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;

            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if coalesce == Some(CoalesceKind::KeepElse) {
                if tr.iter().zip(dst).any(|(t, d)| t != d) {
                    self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                    self.emit_blend_dst(&tr, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
                self.emit_blend_dst(&tr, &er, dst);
                self.asm.jmp(done_lbl);

                self.asm.bind(all_else_lbl);
                self.copy_vlocs_parallel(dst, &er);
                self.asm.bind(done_lbl);
            }
            return;
        }

        // Mirror fast skip when `then` is empty and no lane enters `otherwise`.
        let fast_skip_to_then = then.body.is_empty()
            && !otherwise.body.is_empty()
            && !is_branchless_safe(&otherwise.body);
        if fast_skip_to_then {
            let all_then_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            if coalesce == Some(CoalesceKind::KeepThen) {
                self.asm.jcc(Cc::E, done_lbl);
            } else {
                self.asm.jcc(Cc::E, all_then_lbl);
            }

            self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);
            let saved_pred = self.predicated;
            let saved_active = self.cur_active;
            self.predicated = true;
            self.mask_depth = depth + 1;
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;

            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if coalesce == Some(CoalesceKind::KeepThen) {
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
                self.emit_blend_dst(&er, &tr, dst);
                self.asm.jmp(done_lbl);

                self.asm.bind(all_then_lbl);
                self.copy_vlocs_parallel(dst, &tr);
                self.asm.bind(done_lbl);
            }
            return;
        }

        self.v_store_m(Reg::RSP, then_mask_off, Xmm::XMM0);
        self.v_store_m(Reg::RSP, else_mask_off, Xmm::XMM14);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let skip_then_check = !then.body.is_empty() && !is_branchless_safe(&then.body);
        let skip_then_lbl = self.asm.label();
        if skip_then_check {
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, skip_then_lbl);
        }
        self.cur_active = VLoc::Stack(then_mask_off);
        self.emit_block(&then.body);
        if skip_then_check {
            self.asm.bind(skip_then_lbl);
        }

        let skip_else_check = !otherwise.body.is_empty() && !is_branchless_safe(&otherwise.body);
        let skip_else_lbl = self.asm.label();
        if skip_else_check {
            self.v_load_m(Xmm::XMM14, Reg::RSP, else_mask_off);
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, skip_else_lbl);
        }
        self.cur_active = VLoc::Stack(else_mask_off);
        self.emit_block(&otherwise.body);
        if skip_else_check {
            self.asm.bind(skip_else_lbl);
        }

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;

        let tr = self.vlocs[then.result.0 as usize].clone();
        let er = self.vlocs[otherwise.result.0 as usize].clone();
        if coalesce == Some(CoalesceKind::KeepThen) {
            self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
            self.emit_blend_dst(&er, dst, dst);
        } else if coalesce == Some(CoalesceKind::KeepElse) {
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
        } else if then.body.is_empty() {
            self.v_load_m(Xmm::XMM0, Reg::RSP, else_mask_off);
            self.emit_blend_dst(&er, &tr, dst);
        } else {
            self.v_load_m(Xmm::XMM0, Reg::RSP, then_mask_off);
            self.emit_blend_dst(&tr, &er, dst);
        }
    }

    pub(super) fn emit_match(
        &mut self,
        id: u32,
        scrutinee: ValueId,
        arms: &[(Vec<i32>, entelechy_ir::Block)],
        otherwise: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        if self.const_table_labels.contains_key(&id) || self.const_tables.contains_key(&id) {
            let (lut_lbl, nwords, lo, span) =
                if let Some(&cached) = self.const_table_labels.get(&id) {
                    cached
                } else {
                    let tbl = self.const_tables.remove(&id).expect("const_match_table");
                    let lbl = self.asm.label();
                    let meta = (lbl, tbl.nwords, tbl.lo as u32, tbl.span as u32);
                    self.rodata_tables.push((lbl, tbl.words));
                    self.const_table_labels.insert(id, meta);
                    meta
                };

            self.load_v(Xmm::XMM14, self.vlocs[scrutinee.0 as usize][0]);
            if lo != 0 {
                self.splat_u32(Xmm::XMM15, lo);
                self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
            }
            self.splat_u32(Xmm::XMM15, span);
            self.v_min_ui(Xmm::XMM14, Xmm::XMM15);

            self.asm.lea_rip(Reg::RDX, lut_lbl);
            let stride = (nwords * 4) as u32;
            let shift = (stride.is_power_of_two() && stride <= 8).then(|| stride.trailing_zeros());
            if self.uniform[scrutinee.0 as usize] {
                self.v_extract_lane0(Reg::RAX, Xmm::XMM14);
                self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                if let Some(s) = shift {
                    self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                } else {
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                    self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                }
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                    let vd = Self::dst_v(d, Xmm::XMM15);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(d, vd);
                }
                return;
            }
            if self.avx2 {
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        if let Some(s) = shift {
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                        } else {
                            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                        }
                        self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_a_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(d, Xmm::XMM15);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            } else {
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        if let Some(s) = shift {
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, s as u8, 0);
                        } else {
                            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                            self.asm.lea_sib(Reg::RCX, Reg::RDX, Reg::RAX, 0, 0);
                        }
                        self.asm.mov_rm(false, Reg::RAX, Reg::RCX, (k * 4) as i32);
                        self.asm.pinsrd(Xmm::XMM15, Reg::RAX, lane_i);
                    }
                    self.commit_v(d, Xmm::XMM15);
                }
            }
            return;
        }

        // Uniform fast path: scalar compare-branch with ZERO mask/blend overhead!
        if self.uniform[scrutinee.0 as usize] {
            let scr_loc = self.vlocs[scrutinee.0 as usize][0];
            let vs = self.read_v(scr_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vs);
            let arm_lbls: Vec<Label> = (0..arms.len()).map(|_| self.asm.label()).collect();
            let done_lbl = self.asm.label();
            for (i, (vals, _)) in arms.iter().enumerate() {
                for &v in vals {
                    self.asm.cmp_ri(false, Reg::RAX, v);
                    self.asm.jcc(Cc::E, arm_lbls[i]);
                }
            }
            self.emit_block(&otherwise.body);
            let ores = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &ores);
            if !arms.is_empty() {
                self.asm.jmp(done_lbl);
            }
            for (i, (_, arm)) in arms.iter().enumerate() {
                self.asm.bind(arm_lbls[i]);
                self.emit_block(&arm.body);
                let ares = self.vlocs[arm.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &ares);
                if i + 1 < arms.len() {
                    self.asm.jmp(done_lbl);
                }
            }
            self.asm.bind(done_lbl);
            return;
        }

        // General predicated `Op::Match` with `PTEST`/`VPTEST` arm skipping.
        let depth = self.mask_depth;
        let rem_mask_off = self.mask_slot(depth, 0);
        let arm_mask_off = self.mask_slot(depth, 1);

        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM14);
            self.v_store_m(Reg::RSP, rem_mask_off, va);
        } else {
            self.v_load_m(Xmm::XMM14, Reg::RSP, self.all_ones_off);
            self.v_store_m(Reg::RSP, rem_mask_off, Xmm::XMM14);
        }

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let scr_loc = self.vlocs[scrutinee.0 as usize][0];
        for (vals, arm) in arms {
            let vs = self.read_v(scr_loc, Xmm::XMM15);
            for (vi, &v) in vals.iter().enumerate() {
                self.splat_u32(Xmm::XMM0, v as u32);
                self.v_cmpeq_i(Xmm::XMM0, vs);
                if vi == 0 {
                    self.v_mov(Xmm::XMM14, Xmm::XMM0);
                } else {
                    self.v_or(Xmm::XMM14, Xmm::XMM0);
                }
            }
            // XMM14 = hit_mask; rem = [rem_mask_off]
            self.v_load_m(Xmm::XMM15, Reg::RSP, rem_mask_off);
            self.v_mov(Xmm::XMM0, Xmm::XMM14);
            self.v_and(Xmm::XMM0, Xmm::XMM15); // arm_mask = hit & rem
            self.v_store_m(Reg::RSP, arm_mask_off, Xmm::XMM0);
            self.v_andn(Xmm::XMM14, Xmm::XMM15); // (~hit) & rem = new rem
            self.v_store_m(Reg::RSP, rem_mask_off, Xmm::XMM14);

            let skip_arm = self.asm.label();
            self.v_ptest(Xmm::XMM0, Xmm::XMM0);
            self.asm.jcc(Cc::E, skip_arm);

            self.cur_active = VLoc::Stack(arm_mask_off);
            self.emit_block(&arm.body);
            let res = self.vlocs[arm.result.0 as usize].clone();
            self.v_load_m(Xmm::XMM0, Reg::RSP, arm_mask_off);
            for k in 0..dst.len() {
                self.emit_blend_into_xmm14(res[k], dst[k]);
                self.commit_v(dst[k], Xmm::XMM14);
            }
            self.asm.bind(skip_arm);
        }

        let skip_other = self.asm.label();
        self.v_load_m(Xmm::XMM0, Reg::RSP, rem_mask_off);
        self.v_ptest(Xmm::XMM0, Xmm::XMM0);
        self.asm.jcc(Cc::E, skip_other);

        self.cur_active = VLoc::Stack(rem_mask_off);
        self.emit_block(&otherwise.body);
        let res = self.vlocs[otherwise.result.0 as usize].clone();
        self.v_load_m(Xmm::XMM0, Reg::RSP, rem_mask_off);
        for k in 0..dst.len() {
            self.emit_blend_into_xmm14(res[k], dst[k]);
            self.commit_v(dst[k], Xmm::XMM14);
        }
        self.asm.bind(skip_other);

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_loop(
        &mut self,
        id: u32,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        until: Option<&entelechy_ir::Block>,
        body: &entelechy_ir::Block,
        dst: &[VLoc],
    ) {
        let vbytes = self.vbytes;
        let ls = self.loop_slots[&id];
        let init_locs = self.vlocs[init.0 as usize].clone();
        self.copy_vlocs_parallel(dst, &init_locs);
        let uses_index = block_uses_own_index(&body.body)
            || until.is_some_and(|u| block_uses_own_index(&u.body));

        let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
        if until.is_none() && uniform_bound {
            let idx_vec_loc = self
                .loop_idx_vec
                .get(&id)
                .copied()
                .unwrap_or(VLoc::Const32(0));
            if let Some(b_id) = bound {
                let vb = self.read_v(self.vlocs[b_id.0 as usize][0], Xmm::XMM14);
                self.v_extract_lane0(Reg::RAX, vb);
                self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                self.asm.mov_imm32(Reg::RCX, count);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.limit_scalar_off, Reg::RAX);
                if self.counts_work {
                    let ran_loc = self.loop_ran[&id];
                    let vd = Self::dst_v(ran_loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(vd, va);
                    }
                    self.commit_v(ran_loc, vd);
                }
                let done_u = self.asm.label();
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.jcc(Cc::E, done_u);
                self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                    self.v_zero(vd);
                    self.commit_v(idx_vec_loc, vd);
                }

                let hdr = self.asm.label();
                self.asm.bind(hdr);
                self.loops.push((dst.to_vec(), idx_vec_loc));
                self.emit_block(&body.body);
                let next_locs = self.vlocs[body.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &next_locs);
                self.loops.pop();

                self.asm
                    .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
                self.asm.add_ri(false, Reg::RAX, 1);
                self.asm
                    .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(idx_vec_loc, vd);
                }
                self.asm
                    .mov_rm(false, Reg::RCX, Reg::RSP, ls.limit_scalar_off);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.jcc(Cc::B, hdr);
                self.asm.bind(done_u);
                return;
            }
            if self.counts_work {
                let ran_loc = self.loop_ran[&id];
                let vd = Self::dst_v(ran_loc, Xmm::XMM14);
                self.splat_u32(vd, count);
                if self.predicated {
                    let va = self.read_v(self.cur_active, Xmm::XMM15);
                    self.v_and(vd, va);
                }
                self.commit_v(ran_loc, vd);
            }
            if count == 0 {
                return;
            }
            self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            self.asm
                .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                self.v_zero(vd);
                self.commit_v(idx_vec_loc, vd);
            }

            let hdr = self.asm.label();
            self.asm.bind(hdr);
            self.loops.push((dst.to_vec(), idx_vec_loc));
            self.emit_block(&body.body);
            let next_locs = self.vlocs[body.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &next_locs);
            self.loops.pop();

            self.asm
                .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
            self.asm.add_ri(false, Reg::RAX, 1);
            self.asm
                .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(idx_vec_loc, vd);
            }
            self.asm.cmp_ri(false, Reg::RAX, count as i32);
            self.asm.jcc(Cc::B, hdr);
            return;
        }

        // General masked SIMD loop with register-promoted control vectors!
        let active_loc = self.loop_active[&id];
        let need_idx_vec = uses_index || bound.is_some();
        let idx_vec_loc = self
            .loop_idx_vec
            .get(&id)
            .copied()
            .unwrap_or(VLoc::Const32(0));
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        self.asm
            .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
        if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
            self.v_zero(vd);
            self.commit_v(idx_vec_loc, vd);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let vd = Self::dst_v(ran_loc, Xmm::XMM14);
            self.v_zero(vd);
            self.commit_v(ran_loc, vd);
        }

        let exit = self.asm.label();
        if count == 0 {
            self.asm.jmp(exit);
        }
        if let Some(b_id) = bound {
            let limit_loc = self.loop_limit[&id];
            self.load_v(Xmm::XMM14, self.vlocs[b_id.0 as usize][0]);
            self.v_zero(Xmm::XMM15);
            self.v_max_si(Xmm::XMM14, Xmm::XMM15);
            self.splat_u32(Xmm::XMM0, count);
            self.v_min_si(Xmm::XMM14, Xmm::XMM0);
            self.commit_v(limit_loc, Xmm::XMM14);
            self.v_cmpgt_i(Xmm::XMM14, Xmm::XMM15); // limit > 0
        } else {
            self.v_all_ones(Xmm::XMM14);
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM15);
            self.v_and(Xmm::XMM14, va);
        }
        self.commit_v(active_loc, Xmm::XMM14);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.cur_active = active_loc;

        let hdr = self.asm.label();
        if until.is_some() {
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, exit);
            self.asm.bind(hdr);
        } else {
            self.asm.bind(hdr);
            let va = self.read_v(active_loc, Xmm::XMM14);
            self.v_ptest(va, va);
            self.asm.jcc(Cc::E, exit);
        }

        self.loops.push((dst.to_vec(), idx_vec_loc));

        if let Some(u_block) = until {
            self.emit_block(&u_block.body);
            let u_res = u_block.result.0 as usize;
            if self.mask_bools[u_res] {
                self.load_v(Xmm::XMM14, self.vlocs[u_res][0]);
            } else {
                let vu = self.read_v(self.vlocs[u_res][0], Xmm::XMM0);
                self.v_zero(Xmm::XMM14);
                self.v_sub_i(Xmm::XMM14, vu); // stop_mask
            }
            let va = self.read_v(active_loc, Xmm::XMM15);
            self.v_andn(Xmm::XMM14, va); // (~stop_mask) & active
            self.commit_v(active_loc, Xmm::XMM14);
            self.v_ptest(Xmm::XMM14, Xmm::XMM14);
            self.asm.jcc(Cc::E, exit);
        }

        self.emit_block(&body.body);
        let next_locs = self.vlocs[body.result.0 as usize].clone();

        let any_diff = next_locs.iter().zip(dst).any(|(n, d)| n != d);
        if any_diff {
            let has_cross_alias = dst.len() > 1
                && (0..dst.len()).any(|k| (0..dst.len()).any(|j| j != k && next_locs[j] == dst[k]));
            self.load_v(Xmm::XMM0, active_loc);
            if has_cross_alias {
                for k in 0..dst.len() {
                    self.emit_blend_into_xmm14(next_locs[k], dst[k]);
                    self.v_store_m(
                        Reg::RSP,
                        self.loop_stage_off + (k as i32) * vbytes,
                        Xmm::XMM14,
                    );
                }
                for (k, &d) in dst.iter().enumerate() {
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.loop_stage_off + (k as i32) * vbytes);
                    self.commit_v(d, vd);
                }
            } else {
                for k in 0..dst.len() {
                    if next_locs[k] == dst[k] {
                        continue;
                    }
                    self.emit_blend_into_xmm14(next_locs[k], dst[k]);
                    self.commit_v(dst[k], Xmm::XMM14);
                }
            }
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let va = if any_diff {
                Xmm::XMM0
            } else {
                self.read_v(active_loc, Xmm::XMM0)
            };
            let vr = self.read_v(ran_loc, Xmm::XMM14);
            let vd = Self::dst_v(ran_loc, Xmm::XMM14);
            self.v_mov(vd, vr);
            self.v_sub_i(vd, va); // subtracting -1 adds +1 per active lane!
            self.commit_v(ran_loc, vd);
        }
        self.loops.pop();

        self.asm
            .mov_rm(false, Reg::RAX, Reg::RSP, ls.idx_scalar_off);
        self.asm.add_ri(false, Reg::RAX, 1);
        self.asm
            .mov_mr(false, Reg::RSP, ls.idx_scalar_off, Reg::RAX);
        let next_idx_v = if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, Xmm::XMM14);
            self.v_bcast_r32(vd, Reg::RAX);
            self.commit_v(idx_vec_loc, vd);
            vd
        } else {
            Xmm::XMM14
        };

        if bound.is_some() {
            let limit_loc = self.loop_limit[&id];
            self.load_v(Xmm::XMM15, limit_loc);
            self.v_cmpgt_i(Xmm::XMM15, next_idx_v); // limit > next_idx
            let va = self.read_v(active_loc, Xmm::XMM0);
            self.v_and(Xmm::XMM15, va);
            self.commit_v(active_loc, Xmm::XMM15);
            if until.is_some() {
                self.v_ptest(Xmm::XMM15, Xmm::XMM15);
                self.asm.jcc(Cc::E, exit);
            }
        }
        self.asm.cmp_ri(false, Reg::RAX, count as i32);
        self.asm.jcc(Cc::B, hdr);
        self.asm.bind(exit);

        self.predicated = saved_pred;
        self.cur_active = saved_active;
    }
}
