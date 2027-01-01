//! Control-flow (`If`, `Match`, `Loop`) and SIMD helper-call emission for AArch64 NEON.

use entelechy_ir::ValueId;

use super::{Sfx, VLoc};
use crate::native::aarch64::asm::{Cond, Label, Reg, VReg};
use crate::native::simd_common::{
    CoalesceKind, block_uses_own_index, is_branchless_safe, is_pure_branchless_safe,
};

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
        let mut arg_off = self.call_arg_off;
        for a in args {
            for &loc in &self.vlocs[a.0 as usize].clone() {
                let vr = self.read_v(loc, VReg::V28);
                self.asm.str_q(vr, Reg::SP, arg_off);
                arg_off += 16;
            }
        }
        self.save_ext_regs(inst_id);
        self.asm.add_signed_imm(
            true,
            Reg::X0,
            Reg::SP,
            i64::from(self.call_arg_off),
            Reg::X16,
        );
        self.asm.add_signed_imm(
            true,
            Reg::X1,
            Reg::SP,
            i64::from(self.call_ret_off),
            Reg::X16,
        );
        let act_off = if self.predicated {
            match self.cur_active {
                VLoc::Stack(off) => off,
                VLoc::Reg(r) => {
                    self.asm.str_q(r, Reg::SP, self.call_active_off);
                    self.call_active_off
                }
                VLoc::Const32(bits) => {
                    self.splat_u32(VReg::V28, bits);
                    self.asm.str_q(VReg::V28, Reg::SP, self.call_active_off);
                    self.call_active_off
                }
            }
        } else {
            self.all_ones_off
        };
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(act_off), Reg::X16);
        self.asm.add_signed_imm(
            true,
            Reg::X3,
            Reg::SP,
            i64::from(self.trap_vec_off),
            Reg::X16,
        );
        self.asm.add_signed_imm(
            true,
            Reg::X4,
            Reg::SP,
            i64::from(self.work_vec_off),
            Reg::X16,
        );
        self.asm.bl(self.vfn_labels[callee]);
        self.restore_ext_regs(inst_id);

        for (k, &d) in dst.iter().enumerate() {
            let vd = Self::dst_v(d, VReg::V28);
            self.asm
                .ldr_q(vd, Reg::SP, self.call_ret_off + (k as i32) * 16);
            self.commit_v(d, vd);
        }
    }

    /// Blends `dst[k] = BSL(V31, true_locs[k], false_locs[k])` for every lane `k`,
    /// skipping no-op lanes (`true_locs[k] == dst[k] && false_locs[k] == dst[k]`)
    /// and staging through `loop_stage_off` if any cross-lane alias exists.
    pub(super) fn emit_blend_dst(&mut self, true_locs: &[VLoc], false_locs: &[VLoc], dst: &[VLoc]) {
        let has_cross_alias = dst.len() > 1
            && (0..dst.len()).any(|k| {
                (0..dst.len())
                    .any(|j| j != k && (true_locs[j] == dst[k] || false_locs[j] == dst[k]))
            });
        if has_cross_alias {
            for k in 0..dst.len() {
                let vt = self.read_v(true_locs[k], VReg::V28);
                let vf = self.read_v(false_locs[k], VReg::V29);
                self.asm.vmov_16b(VReg::V30, VReg::V31);
                self.asm.vbsl_16b(VReg::V30, vt, vf);
                self.asm
                    .str_q(VReg::V30, Reg::SP, self.loop_stage_off + (k as i32) * 16);
            }
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V28);
                self.asm
                    .ldr_q(vd, Reg::SP, self.loop_stage_off + (k as i32) * 16);
                self.commit_v(d, vd);
            }
        } else {
            for k in 0..dst.len() {
                if true_locs[k] == dst[k] && false_locs[k] == dst[k] {
                    continue;
                }
                if false_locs[k] == dst[k]
                    && let VLoc::Reg(vd) = dst[k]
                {
                    // In-place 1-instruction `BIT Vd, Vt, V31`: Vd = (V31 & Vt) | (!V31 & Vd).
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    self.asm.vbit_16b(vd, vt, VReg::V31);
                } else if true_locs[k] == dst[k]
                    && let VLoc::Reg(vd) = dst[k]
                {
                    // In-place 1-instruction `BIF Vd, Vf, V31`: Vd = (!V31 & Vf) | (V31 & Vd).
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vbif_16b(vd, vf, VReg::V31);
                } else if let VLoc::Reg(vd) = dst[k]
                    && true_locs[k] != dst[k]
                    && false_locs[k] != dst[k]
                {
                    // Direct 2-instruction `VMOV + BSL` into `vd` (no final copy!).
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vmov_16b(vd, VReg::V31);
                    self.asm.vbsl_16b(vd, vt, vf);
                } else {
                    let vt = self.read_v(true_locs[k], VReg::V28);
                    let vf = self.read_v(false_locs[k], VReg::V29);
                    self.asm.vmov_16b(VReg::V30, VReg::V31);
                    self.asm.vbsl_16b(VReg::V30, vt, vf);
                    self.commit_v(dst[k], VReg::V30);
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

        // Fast branchless select for empty or small pure fault-free `if/else`
        // (zero branches, zero `UMAXV`, and ZERO stack mask spills — hits Perlin `slope3`!).
        // When coalesced (`KeepElse`/`KeepThen`) under predication, mask the blend by
        // `cur_active` so inactive lanes preserve `dst` untouched!
        if is_pure_branchless_safe(&then.body, self.types, self.global_safe_arith, true)
            && is_pure_branchless_safe(&otherwise.body, self.types, self.global_safe_arith, true)
        {
            self.emit_block(&then.body);
            self.emit_block(&otherwise.body);
            if self.mask_bools[condition.0 as usize] {
                self.load_v(VReg::V31, c_loc);
            } else {
                let vc = self.read_v(c_loc, VReg::V28);
                self.asm.vneg_4s(VReg::V31, vc);
            }
            let tr = self.vlocs[then.result.0 as usize].clone();
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            match coalesce {
                Some(CoalesceKind::KeepElse) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(VReg::V31, VReg::V31, va);
                    }
                    self.emit_blend_dst(&tr, dst, dst);
                }
                Some(CoalesceKind::KeepThen) => {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vbic_16b(VReg::V31, va, VReg::V31);
                    } else {
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                    }
                    self.emit_blend_dst(&er, dst, dst);
                }
                _ => {
                    self.emit_blend_dst(&tr, &er, dst);
                }
            }
            return;
        }

        // Uniform fast path: when `condition` is lane-invariant, all 4 lanes take
        // the exact same arm via a single scalar `CBZ`/`CBNZ` with ZERO `UMAXV`
        // and unchanged `predicated` state! When coalesced (`KeepElse`/`KeepThen`),
        // the keep arm emits ZERO instructions and blends active writes with `cur_active`.
        if self.uniform[condition.0 as usize] {
            let vc = self.read_v(c_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vc, 0);
            if coalesce == Some(CoalesceKind::KeepElse) {
                let done_lbl = self.asm.label();
                self.asm.cbz(false, Reg::X0, done_lbl);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                if self.predicated {
                    if tr.iter().zip(dst).any(|(t, d)| t != d) {
                        self.load_v(VReg::V31, self.cur_active);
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
                self.asm.cbnz(false, Reg::X0, done_lbl);
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if self.predicated {
                    if er.iter().zip(dst).any(|(e, d)| e != d) {
                        self.load_v(VReg::V31, self.cur_active);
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
            self.asm.cbz(false, Reg::X0, else_lbl);

            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &tr);
            self.asm.b(done_lbl);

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
        let cond_mask_reg = if self.mask_bools[condition.0 as usize] {
            self.read_v(c_loc, VReg::V28)
        } else {
            let vc = self.read_v(c_loc, VReg::V28);
            self.asm.vneg_4s(VReg::V28, vc); // `0xFFFF_FFFF` where true, `0` where false
            VReg::V28
        };
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(VReg::V30, va, cond_mask_reg); // then_mask
            if !fast_skip_to_else {
                self.asm.vbic_16b(VReg::V31, va, cond_mask_reg); // else_mask
            }
        } else {
            self.asm.vmov_16b(VReg::V30, cond_mask_reg);
            if !fast_skip_to_else {
                self.asm.vmvn_16b(VReg::V31, cond_mask_reg);
            }
        }

        // Early-break coalesced loop-head pattern (`if broken { pure_then } else { heavy }`):
        // fast-path check `then_mask == 0` skips ALL vector mask spills, keeps `cur_active`
        // directly in its physical register when `VLoc::Reg`, and skips `then` + all blends!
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

                self.asm.vumaxv_4s(VReg::V28, VReg::V30);
                self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
                self.asm.str(false, Reg::X0, Reg::SP, flag_off);
                self.asm.cbz(false, Reg::X0, run_else_lbl);

                // Divergent / broken path: preserve original `r_act` & `then_mask`,
                // narrow `r_act` in place to `else_mask = r_act & ~then_mask`.
                self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
                self.asm.str_q(r_act, Reg::SP, else_mask_off);
                self.asm.vbic_16b(r_act, r_act, VReg::V30);
                self.asm.vumaxv_4s(VReg::V28, r_act);
                self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
                self.asm.cbz(false, Reg::X0, run_then_lbl);

                self.asm.bind(run_else_lbl);
                self.mask_depth = depth + 1;
                self.emit_block(&otherwise.body);
                let er = self.vlocs[otherwise.result.0 as usize].clone();
                if er.iter().zip(dst).any(|(e, d)| e != d) {
                    self.asm.vmov_16b(VReg::V31, r_act);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.ldr(false, Reg::X0, Reg::SP, flag_off);
                self.asm.cbz(false, Reg::X0, done_lbl);

                self.asm.bind(run_then_lbl);
                self.asm.ldr_q(r_act, Reg::SP, else_mask_off);
                self.cur_active = VLoc::Stack(then_mask_off);
                self.emit_block(&then.body);
                let tr = self.vlocs[then.result.0 as usize].clone();
                self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                self.emit_blend_dst(&tr, dst, dst);

                self.asm.bind(done_lbl);
                self.predicated = saved_pred;
                self.cur_active = saved_active;
                self.mask_depth = depth;
                return;
            }

            self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
            self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);

            self.predicated = true;
            self.mask_depth = depth + 1;

            let skip_else_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_else_lbl);
            self.cur_active = VLoc::Stack(else_mask_off);
            self.emit_block(&otherwise.body);
            let er = self.vlocs[otherwise.result.0 as usize].clone();
            if er.iter().zip(dst).any(|(e, d)| e != d) {
                self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                self.emit_blend_dst(&er, dst, dst);
            }
            self.asm.bind(skip_else_lbl);

            let done_lbl = self.asm.label();
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, done_lbl);
            self.cur_active = VLoc::Stack(then_mask_off);
            self.emit_block(&then.body);
            let tr = self.vlocs[then.result.0 as usize].clone();
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
            self.asm.bind(done_lbl);

            self.predicated = saved_pred;
            self.cur_active = saved_active;
            self.mask_depth = depth;
            return;
        }

        // Fast skip when `otherwise` is empty and NO lane takes `then`!
        if fast_skip_to_else {
            let all_else_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V30);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            if coalesce == Some(CoalesceKind::KeepElse) {
                self.asm.cbz(false, Reg::X0, done_lbl);
            } else {
                self.asm.cbz(false, Reg::X0, all_else_lbl);
            }

            self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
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
                    self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                    self.emit_blend_dst(&tr, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
                self.emit_blend_dst(&tr, &er, dst);
                self.asm.b(done_lbl);

                self.asm.bind(all_else_lbl);
                self.copy_vlocs_parallel(dst, &er);
                self.asm.bind(done_lbl);
            }
            return;
        }

        // Mirror fast skip when `then` is empty and NO lane takes `otherwise`
        // (hits early-return culling in `eval_splat_alpha` and `neural_demo.render`!).
        let fast_skip_to_then = then.body.is_empty()
            && !otherwise.body.is_empty()
            && !is_branchless_safe(&otherwise.body);
        if fast_skip_to_then {
            let all_then_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            if coalesce == Some(CoalesceKind::KeepThen) {
                self.asm.cbz(false, Reg::X0, done_lbl);
            } else {
                self.asm.cbz(false, Reg::X0, all_then_lbl);
            }

            self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);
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
                    self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                    self.emit_blend_dst(&er, dst, dst);
                }
                self.asm.bind(done_lbl);
            } else {
                // Blend with `else_mask` so inactive lanes preserve `tr`.
                self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
                self.emit_blend_dst(&er, &tr, dst);
                self.asm.b(done_lbl);

                self.asm.bind(all_then_lbl);
                self.copy_vlocs_parallel(dst, &tr);
                self.asm.bind(done_lbl);
            }
            return;
        }

        self.asm.str_q(VReg::V30, Reg::SP, then_mask_off);
        self.asm.str_q(VReg::V31, Reg::SP, else_mask_off);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        // Emit `then` once, skipping via `UMAXV` when no lane is active (unless tiny & pure).
        let skip_then_check = !then.body.is_empty() && !is_branchless_safe(&then.body);
        let skip_then_lbl = self.asm.label();
        if skip_then_check {
            self.asm.vumaxv_4s(VReg::V28, VReg::V30);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_then_lbl);
        }
        self.cur_active = VLoc::Stack(then_mask_off);
        self.emit_block(&then.body);
        if skip_then_check {
            self.asm.bind(skip_then_lbl);
        }

        // Emit `otherwise` once, skipping via `UMAXV` when no lane is active (unless tiny & pure).
        let skip_else_check = !otherwise.body.is_empty() && !is_branchless_safe(&otherwise.body);
        let skip_else_lbl = self.asm.label();
        if skip_else_check {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_else_lbl);
        }
        self.cur_active = VLoc::Stack(else_mask_off);
        self.emit_block(&otherwise.body);
        if skip_else_check {
            self.asm.bind(skip_else_lbl);
        }

        self.predicated = saved_pred;
        self.cur_active = saved_active;
        self.mask_depth = depth;

        // Blend `dst`: preserve `dst` on keep-arm lanes when coalesced.
        let tr = self.vlocs[then.result.0 as usize].clone();
        let er = self.vlocs[otherwise.result.0 as usize].clone();
        if coalesce == Some(CoalesceKind::KeepThen) {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.emit_blend_dst(&er, dst, dst);
        } else if coalesce == Some(CoalesceKind::KeepElse) {
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
            self.emit_blend_dst(&tr, dst, dst);
        } else if then.body.is_empty() {
            self.asm.ldr_q(VReg::V31, Reg::SP, else_mask_off);
            self.emit_blend_dst(&er, &tr, dst);
        } else {
            self.asm.ldr_q(VReg::V31, Reg::SP, then_mask_off);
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
        // Fast path: pure-constant `Op::Match` -> branchless rodata LUT gather!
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

            let vs = self.read_v(self.vlocs[scrutinee.0 as usize][0], VReg::V28);
            self.splat_u32(VReg::V29, lo);
            self.asm.vsub_4s(VReg::V28, vs, VReg::V29);
            self.splat_u32(VReg::V29, span);
            self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);

            self.asm.adr(Reg::X3, lut_lbl);
            let stride = (nwords * 4) as u32;
            let shift = (stride.is_power_of_two() && stride <= 16).then(|| stride.trailing_zeros());
            if self.uniform[scrutinee.0 as usize] {
                self.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
                self.asm.uxtw(Reg::X0, Reg::X0);
                if let Some(s) = shift {
                    self.asm.add_lsl(true, Reg::X2, Reg::X3, Reg::X0, s);
                } else {
                    self.asm.mov_imm32(Reg::X1, stride);
                    self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
                    self.asm.add(true, Reg::X2, Reg::X3, Reg::X0);
                }
                for (k, &d) in dst.iter().enumerate().take(nwords) {
                    self.asm.ldr(false, Reg::X1, Reg::X2, (k * 4) as i32);
                    let vd = Self::dst_v(d, VReg::V29);
                    self.asm.vdup_4s_w(vd, Reg::X1);
                    self.commit_v(d, vd);
                }
                return;
            }
            for (k, &d) in dst.iter().enumerate().take(nwords) {
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    if let Some(s) = shift {
                        self.asm.add_lsl(true, Reg::X2, Reg::X3, Reg::X0, s);
                    } else {
                        self.asm.mov_imm32(Reg::X1, stride);
                        self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
                        self.asm.add(true, Reg::X2, Reg::X3, Reg::X0);
                    }
                    self.asm.ldr(false, Reg::X1, Reg::X2, (k * 4) as i32);
                    self.asm.vins_s_w(VReg::V29, lane_i, Reg::X1);
                }
                self.commit_v(d, VReg::V29);
            }
            return;
        }

        // Uniform fast path: when `scrutinee` is lane-invariant, all 4 lanes take
        // the exact same arm via scalar compare-branch with ZERO mask/BSL overhead!
        if self.uniform[scrutinee.0 as usize] {
            let scr_loc = self.vlocs[scrutinee.0 as usize][0];
            let vs = self.read_v(scr_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vs, 0);
            let arm_lbls: Vec<Label> = (0..arms.len()).map(|_| self.asm.label()).collect();
            let done_lbl = self.asm.label();
            for (i, (vals, _)) in arms.iter().enumerate() {
                for &v in vals {
                    if (0..4096).contains(&v) {
                        self.asm.cmp_imm(false, Reg::X0, v as u32);
                    } else {
                        self.asm.mov_imm32(Reg::X1, v as u32);
                        self.asm.cmp(false, Reg::X0, Reg::X1);
                    }
                    self.asm.b_cond(Cond::Eq, arm_lbls[i]);
                }
            }
            self.emit_block(&otherwise.body);
            let ores = self.vlocs[otherwise.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &ores);
            if !arms.is_empty() {
                self.asm.b(done_lbl);
            }
            for (i, (_, arm)) in arms.iter().enumerate() {
                self.asm.bind(arm_lbls[i]);
                self.emit_block(&arm.body);
                let ares = self.vlocs[arm.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &ares);
                if i + 1 < arms.len() {
                    self.asm.b(done_lbl);
                }
            }
            self.asm.bind(done_lbl);
            return;
        }

        // General predicated 4-wide NEON `Op::Match` with coherent `UMAXV` arm skipping!
        let depth = self.mask_depth;
        let rem_mask_off = self.mask_slot(depth, 0);
        let arm_mask_off = self.mask_slot(depth, 1);

        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V28);
            self.asm.str_q(va, Reg::SP, rem_mask_off);
        } else {
            self.asm.ldr_q(VReg::V28, Reg::SP, self.all_ones_off);
            self.asm.str_q(VReg::V28, Reg::SP, rem_mask_off);
        }

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.mask_depth = depth + 1;

        let scr_loc = self.vlocs[scrutinee.0 as usize][0];
        for (vals, arm) in arms {
            let vs = self.read_v(scr_loc, VReg::V28);
            for (vi, &v) in vals.iter().enumerate() {
                self.splat_u32(VReg::V29, v as u32);
                if vi == 0 {
                    self.asm.vcmeq_4s(VReg::V30, vs, VReg::V29);
                } else {
                    self.asm.vcmeq_4s(VReg::V31, vs, VReg::V29);
                    self.asm.vorr_16b(VReg::V30, VReg::V30, VReg::V31);
                }
            }
            self.asm.ldr_q(VReg::V29, Reg::SP, rem_mask_off);
            self.asm.vand_16b(VReg::V31, VReg::V29, VReg::V30); // arm_mask
            self.asm.vbic_16b(VReg::V29, VReg::V29, VReg::V31); // rem_mask &= !arm_mask
            self.asm.str_q(VReg::V29, Reg::SP, rem_mask_off);
            self.asm.str_q(VReg::V31, Reg::SP, arm_mask_off);

            let skip_arm = self.asm.label();
            self.asm.vumaxv_4s(VReg::V28, VReg::V31);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            self.asm.cbz(false, Reg::X0, skip_arm);

            self.cur_active = VLoc::Stack(arm_mask_off);
            self.emit_block(&arm.body);
            let res = self.vlocs[arm.result.0 as usize].clone();
            self.asm.ldr_q(VReg::V31, Reg::SP, arm_mask_off);
            for k in 0..dst.len() {
                let va = self.read_v(res[k], VReg::V28);
                let vo = self.read_v(dst[k], VReg::V29);
                self.asm.vmov_16b(VReg::V30, VReg::V31);
                self.asm.vbsl_16b(VReg::V30, va, vo);
                self.commit_v(dst[k], VReg::V30);
            }
            self.asm.bind(skip_arm);
        }

        // Default `otherwise` arm for remaining active lanes.
        let skip_other = self.asm.label();
        self.asm.ldr_q(VReg::V31, Reg::SP, rem_mask_off);
        self.asm.vumaxv_4s(VReg::V28, VReg::V31);
        self.asm.fmov_s_to_w(Reg::X0, VReg::V28);
        self.asm.cbz(false, Reg::X0, skip_other);

        self.cur_active = VLoc::Stack(rem_mask_off);
        self.emit_block(&otherwise.body);
        let res = self.vlocs[otherwise.result.0 as usize].clone();
        self.asm.ldr_q(VReg::V31, Reg::SP, rem_mask_off);
        for k in 0..dst.len() {
            let va = self.read_v(res[k], VReg::V28);
            let vo = self.read_v(dst[k], VReg::V29);
            self.asm.vmov_16b(VReg::V30, VReg::V31);
            self.asm.vbsl_16b(VReg::V30, va, vo);
            self.commit_v(dst[k], VReg::V30);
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
        let ls = self.loop_slots[&id];
        let depth = self.loops.len();
        let idx_gpr = self.loop_idx_gprs.get(depth).copied();
        let init_locs = self.vlocs[init.0 as usize].clone();
        self.copy_vlocs_parallel(dst, &init_locs);
        let uses_index = block_uses_own_index(&body.body)
            || until.is_some_and(|u| block_uses_own_index(&u.body));

        // Fast path: uniform fixed/bounded loop with no `until` — zero per-iteration mask overhead!
        let uniform_bound = bound.is_none_or(|b| self.uniform[b.0 as usize]);
        if until.is_none() && uniform_bound {
            let idx_vec_loc = self
                .loop_idx_vec
                .get(&id)
                .copied()
                .unwrap_or(VLoc::Const32(0));
            if let Some(b_id) = bound {
                let vb = self.read_v(self.vlocs[b_id.0 as usize][0], VReg::V28);
                self.asm.vumov_w_s(Reg::X0, vb, 0);
                self.asm.cmp_imm(false, Reg::X0, 0);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                self.asm.mov_imm32(Reg::X1, count);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
                self.asm.str(false, Reg::X0, Reg::SP, ls.limit_scalar_off);
                if self.counts_work {
                    let ran_loc = self.loop_ran[&id];
                    let vd = Self::dst_v(ran_loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(vd, vd, va);
                    }
                    self.commit_v(ran_loc, vd);
                }
                let done_u = self.asm.label();
                self.asm.cbz(false, Reg::X0, done_u);
                if let Some(r_idx) = idx_gpr {
                    self.asm.mov_imm32(r_idx, 0);
                } else {
                    self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
                }
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                    self.splat_u32(vd, 0);
                    self.commit_v(idx_vec_loc, vd);
                }

                let hdr = self.asm.label();
                self.asm.bind(hdr);
                self.loops.push((dst.to_vec(), idx_vec_loc));
                self.emit_block(&body.body);
                let next_locs = self.vlocs[body.result.0 as usize].clone();
                self.copy_vlocs_parallel(dst, &next_locs);
                self.loops.pop();

                let r_cnt = if let Some(r_idx) = idx_gpr {
                    self.asm.add_imm(false, r_idx, r_idx, 1);
                    r_idx
                } else {
                    self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                    self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                    self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                    Reg::X0
                };
                if uses_index {
                    let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, r_cnt);
                    self.commit_v(idx_vec_loc, vd);
                }
                self.asm.ldr(false, Reg::X1, Reg::SP, ls.limit_scalar_off);
                self.asm.cmp(false, r_cnt, Reg::X1);
                self.asm.b_cond(Cond::Lo, hdr);
                self.asm.bind(done_u);
                return;
            }
            if self.counts_work {
                let ran_loc = self.loop_ran[&id];
                let vd = Self::dst_v(ran_loc, VReg::V28);
                self.splat_u32(vd, count);
                if self.predicated {
                    let va = self.read_v(self.cur_active, VReg::V29);
                    self.asm.vand_16b(vd, vd, va);
                }
                self.commit_v(ran_loc, vd);
            }
            if count == 0 {
                return;
            }
            if let Some(r_idx) = idx_gpr {
                self.asm.mov_imm32(r_idx, 0);
            } else {
                self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
            }
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                self.splat_u32(vd, 0);
                self.commit_v(idx_vec_loc, vd);
            }

            let hdr = self.asm.label();
            self.asm.bind(hdr);
            self.loops.push((dst.to_vec(), idx_vec_loc));
            self.emit_block(&body.body);
            let next_locs = self.vlocs[body.result.0 as usize].clone();
            self.copy_vlocs_parallel(dst, &next_locs);
            self.loops.pop();

            let r_cnt = if let Some(r_idx) = idx_gpr {
                self.asm.add_imm(false, r_idx, r_idx, 1);
                r_idx
            } else {
                self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
                Reg::X0
            };
            if uses_index {
                let vd = Self::dst_v(idx_vec_loc, VReg::V28);
                self.asm.vdup_4s_w(vd, r_cnt);
                self.commit_v(idx_vec_loc, vd);
            }
            if count < 4096 {
                self.asm.cmp_imm(false, r_cnt, count);
            } else {
                self.asm.mov_imm32(Reg::X1, count);
                self.asm.cmp(false, r_cnt, Reg::X1);
            }
            self.asm.b_cond(Cond::Lo, hdr);
            return;
        }

        // General masked 4-wide NEON loop (`bound` and/or `until`) with register-promoted
        // `active`, `idx_vec`, `limit`, `ran`, and `idx_scalar`!
        let active_loc = self.loop_active[&id];
        let need_idx_vec = uses_index || bound.is_some();
        let idx_vec_loc = self
            .loop_idx_vec
            .get(&id)
            .copied()
            .unwrap_or(VLoc::Const32(0));
        if let Some(r_idx) = idx_gpr {
            self.asm.mov_imm32(r_idx, 0);
        } else {
            self.asm.str(false, Reg::XZR, Reg::SP, ls.idx_scalar_off);
        }
        if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, VReg::V28);
            self.splat_u32(vd, 0);
            self.commit_v(idx_vec_loc, vd);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let vd = Self::dst_v(ran_loc, VReg::V28);
            self.splat_u32(vd, 0);
            self.commit_v(ran_loc, vd);
        }

        let exit = self.asm.label();
        if count == 0 {
            self.asm.b(exit);
        }
        let init_act_reg = Self::dst_v(active_loc, VReg::V28);
        if let Some(b_id) = bound {
            let limit_loc = self.loop_limit[&id];
            let vb = self.read_v(self.vlocs[b_id.0 as usize][0], VReg::V28);
            self.splat_u32(VReg::V29, 0);
            let vlim = Self::dst_v(limit_loc, VReg::V30);
            self.asm.vsmax_4s(vlim, vb, VReg::V29);
            self.splat_u32(VReg::V28, count);
            self.asm.vsmin_4s(vlim, vlim, VReg::V28);
            self.commit_v(limit_loc, vlim);
            self.asm.vcmgt_4s(init_act_reg, vlim, VReg::V29);
        } else {
            self.splat_u32(init_act_reg, 0xFFFF_FFFF);
        }
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(init_act_reg, init_act_reg, va);
        }
        self.commit_v(active_loc, init_act_reg);

        let saved_pred = self.predicated;
        let saved_active = self.cur_active;
        self.predicated = true;
        self.cur_active = active_loc;

        let hdr = self.asm.label();
        if until.is_some() {
            // Check initial active mask once before entering loop (`bound == 0` / inactive outer mask).
            self.asm.vumaxv_4s(VReg::V29, init_act_reg);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, exit);
            self.asm.bind(hdr);
        } else {
            self.asm.bind(hdr);
            let va = self.read_v(active_loc, VReg::V28);
            self.asm.vumaxv_4s(VReg::V29, va);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, exit);
        }

        self.loops.push((dst.to_vec(), idx_vec_loc));

        if let Some(u_block) = until {
            self.emit_block(&u_block.body);
            let u_res = u_block.result.0 as usize;
            let stop_mask = if self.mask_bools[u_res] {
                self.read_v(self.vlocs[u_res][0], VReg::V28)
            } else {
                let vu = self.read_v(self.vlocs[u_res][0], VReg::V28);
                self.asm.vneg_4s(VReg::V28, vu);
                VReg::V28
            };
            let va = self.read_v(active_loc, VReg::V29);
            let vd_act = Self::dst_v(active_loc, VReg::V29);
            self.asm.vbic_16b(vd_act, va, stop_mask);
            self.commit_v(active_loc, vd_act);
            self.asm.vumaxv_4s(VReg::V30, vd_act);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V30);
            self.asm.cbz(false, Reg::X0, exit);
        }

        self.emit_block(&body.body);
        let next_locs = self.vlocs[body.result.0 as usize].clone();

        let any_diff = next_locs.iter().zip(dst).any(|(n, d)| n != d);
        if any_diff {
            self.load_v(VReg::V31, active_loc);
            self.emit_blend_dst(&next_locs, dst, dst);
        }
        if self.counts_work {
            let ran_loc = self.loop_ran[&id];
            let va = if any_diff {
                VReg::V31
            } else {
                self.read_v(active_loc, VReg::V31)
            };
            let vr = self.read_v(ran_loc, VReg::V28);
            let vd = Self::dst_v(ran_loc, VReg::V28);
            self.asm.vsub_4s(vd, vr, va);
            self.commit_v(ran_loc, vd);
        }
        self.loops.pop();

        let r_cnt = if let Some(r_idx) = idx_gpr {
            self.asm.add_imm(false, r_idx, r_idx, 1);
            r_idx
        } else {
            self.asm.ldr(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
            self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
            self.asm.str(false, Reg::X0, Reg::SP, ls.idx_scalar_off);
            Reg::X0
        };
        let next_idx_v = if need_idx_vec {
            let vd = Self::dst_v(idx_vec_loc, VReg::V28);
            self.asm.vdup_4s_w(vd, r_cnt);
            self.commit_v(idx_vec_loc, vd);
            vd
        } else {
            VReg::V28
        };

        if bound.is_some() {
            let limit_loc = self.loop_limit[&id];
            let vlim = self.read_v(limit_loc, VReg::V29);
            self.asm.vcmgt_4s(VReg::V29, vlim, next_idx_v);
            let va = self.read_v(active_loc, VReg::V30);
            let vd_act = Self::dst_v(active_loc, VReg::V30);
            self.asm.vand_16b(vd_act, va, VReg::V29);
            self.commit_v(active_loc, vd_act);
            if until.is_some() {
                self.asm.vumaxv_4s(VReg::V29, vd_act);
                self.asm.fmov_s_to_w(Reg::X1, VReg::V29);
                self.asm.cbz(false, Reg::X1, exit);
            }
        }
        if count < 4096 {
            self.asm.cmp_imm(false, r_cnt, count);
        } else {
            self.asm.mov_imm32(Reg::X1, count);
            self.asm.cmp(false, r_cnt, Reg::X1);
        }
        self.asm.b_cond(Cond::Lo, hdr);
        self.asm.bind(exit);

        self.predicated = saved_pred;
        self.cur_active = saved_active;
    }
}
