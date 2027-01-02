//! Binary, comparison, cast, bit-manipulation, and transcendental math emission for AArch64 NEON.

use entelechy_abi::Type;
use entelechy_ir::{BinaryOp, Intrinsic, ValueId};

use super::{Sfx, VLoc};
use crate::native::aarch64::asm::{Reg, VReg};
use crate::native::analysis::{SignedDivMagic, signed_div_magic};
use crate::native::simd_common::{scalar_unary_addr, unary4_addr};

impl Sfx<'_> {
    pub(super) fn emit_binary(
        &mut self,
        id: ValueId,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
        dst: &[VLoc],
    ) {
        let ta = self.types[a.0 as usize];
        let tb = self.types[b.0 as usize];
        let wa = self.vlocs[a.0 as usize].clone();
        let wb = self.vlocs[b.0 as usize].clone();
        let int_like = ta.is_int_kind() || tb.is_int_kind();

        match op {
            BinaryOp::Add if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vadd_4s(d, x, y));
                } else {
                    // Checked 4-wide signed add via ARM64 hardware `SQADD.4S` vs `ADD.4S`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vadd_4s(VReg::V30, va, vb);
                        self.asm.vsqadd_4s(VReg::V31, va, vb);
                        self.asm.vcmeq_4s(VReg::V31, VReg::V30, VReg::V31);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31);
                        self.commit_v(d, VReg::V30);
                    }
                }
            }
            BinaryOp::Sub if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vsub_4s(d, x, y));
                } else {
                    // Checked 4-wide signed sub via ARM64 hardware `SQSUB.4S` vs `SUB.4S`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vsub_4s(VReg::V30, va, vb);
                        self.asm.vsqsub_4s(VReg::V31, va, vb);
                        self.asm.vcmeq_4s(VReg::V31, VReg::V30, VReg::V31);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31);
                        self.commit_v(d, VReg::V30);
                    }
                }
            }
            BinaryOp::Mul if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let pow2 = match (sa, sb) {
                            (_, VLoc::Const32(c))
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sa, c.trailing_zeros()))
                            }
                            (VLoc::Const32(c), _)
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sb, c.trailing_zeros()))
                            }
                            _ => None,
                        };
                        if let Some((sv, sh)) = pow2 {
                            let vx = self.read_v(sv, VReg::V28);
                            if sh == 0 {
                                self.commit_v(d, vx);
                            } else {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.asm.vshl_imm_4s(vd, vx, sh);
                                self.commit_v(d, vd);
                            }
                        } else {
                            let va = self.read_v(sa, VReg::V28);
                            let vb = self.read_v(sb, VReg::V29);
                            let vd = Self::dst_v(d, VReg::V28);
                            self.asm.vmul_4s(vd, va, vb);
                            self.commit_v(d, vd);
                        }
                    }
                } else {
                    // Checked 4-wide signed mul via `SMULL`/`SMULL2` + `UZP1`/`UZP2` + `SSHR #31`!
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        let va = self.read_v(sa, VReg::V28);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.vsmull_2d(VReg::V30, va, vb);
                        self.asm.vsmull2_2d(VReg::V31, va, vb);
                        self.asm.vuzp1_4s(VReg::V28, VReg::V30, VReg::V31); // low 32
                        self.asm.vuzp2_4s(VReg::V29, VReg::V30, VReg::V31); // high 32
                        self.asm.vsshr_imm_4s(VReg::V30, VReg::V28, 31); // sign-ext of low 32
                        self.asm.vcmeq_4s(VReg::V31, VReg::V29, VReg::V30);
                        self.asm.vmvn_16b(VReg::V31, VReg::V31);
                        self.record_trap_mask(VReg::V31); // clobbers V29 & V31, preserves V28!
                        self.commit_v(d, VReg::V28);
                    }
                }
            }
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let divisor = bits as i32;
                        if divisor == 1 {
                            if op == BinaryOp::Div {
                                let va = self.read_v(sa, VReg::V28);
                                self.commit_v(d, va);
                            } else {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.splat_u32(vd, 0);
                                self.commit_v(d, vd);
                            }
                            continue;
                        }
                        if let Some(recipe) = signed_div_magic(divisor) {
                            let va = self.read_v(sa, VReg::V28);
                            match recipe {
                                SignedDivMagic::Pow2Pos { shift } => {
                                    self.asm.vsshr_imm_4s(VReg::V29, va, 31);
                                    self.asm.vushr_imm_4s(VReg::V29, VReg::V29, 32 - shift);
                                    self.asm.vadd_4s(VReg::V29, va, VReg::V29);
                                    self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    if op == BinaryOp::Rem {
                                        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, shift);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V29);
                                    }
                                }
                                SignedDivMagic::Pow2Neg { shift } => {
                                    self.asm.vsshr_imm_4s(VReg::V29, va, 31);
                                    self.asm.vushr_imm_4s(VReg::V29, VReg::V29, 32 - shift);
                                    self.asm.vadd_4s(VReg::V29, va, VReg::V29);
                                    self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    if op == BinaryOp::Div {
                                        self.asm.vneg_4s(VReg::V29, VReg::V29);
                                    } else {
                                        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, shift);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V29);
                                    }
                                }
                                SignedDivMagic::Magic {
                                    multiplier,
                                    shift,
                                    add_dividend,
                                    sub_dividend,
                                } => {
                                    self.splat_u32(VReg::V29, multiplier as u32);
                                    self.asm.vsmull_2d(VReg::V30, va, VReg::V29);
                                    self.asm.vsmull2_2d(VReg::V31, va, VReg::V29);
                                    self.asm.vuzp2_4s(VReg::V29, VReg::V30, VReg::V31);
                                    if add_dividend {
                                        self.asm.vadd_4s(VReg::V29, VReg::V29, va);
                                    }
                                    if sub_dividend {
                                        self.asm.vsub_4s(VReg::V29, VReg::V29, va);
                                    }
                                    if shift > 0 {
                                        self.asm.vsshr_imm_4s(VReg::V29, VReg::V29, shift);
                                    }
                                    self.asm.vushr_imm_4s(VReg::V30, VReg::V29, 31);
                                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
                                    if op == BinaryOp::Rem {
                                        self.splat_u32(VReg::V30, divisor as u32);
                                        self.asm.vmul_4s(VReg::V30, VReg::V29, VReg::V30);
                                        self.asm.vsub_4s(VReg::V29, va, VReg::V30);
                                    }
                                }
                            }
                            self.commit_v(d, VReg::V29);
                            continue;
                        }
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    if both_uniform {
                        self.asm.vumov_w_s(Reg::X0, va, 0);
                        self.asm.vumov_w_s(Reg::X1, vb, 0);
                        if op == BinaryOp::Div {
                            self.asm.sdiv(false, Reg::X0, Reg::X0, Reg::X1);
                        } else {
                            self.asm.sdiv(false, Reg::X2, Reg::X0, Reg::X1);
                            self.asm.msub(false, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
                        }
                        self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                    } else {
                        for lane_i in 0..4u32 {
                            self.asm.vumov_w_s(Reg::X0, va, lane_i);
                            self.asm.vumov_w_s(Reg::X1, vb, lane_i);
                            if op == BinaryOp::Div {
                                self.asm.sdiv(false, Reg::X0, Reg::X0, Reg::X1);
                            } else {
                                self.asm.sdiv(false, Reg::X2, Reg::X0, Reg::X1);
                                self.asm.msub(false, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
                            }
                            self.asm.vins_s_w(VReg::V30, lane_i, Reg::X0);
                        }
                    }
                    self.commit_v(d, VReg::V30);
                    if !safe {
                        // Record trap if `b == 0 || (a == i32::MIN && b == -1)`.
                        self.splat_u32(VReg::V30, 0x8000_0000);
                        self.asm.vcmeq_4s(VReg::V30, va, VReg::V30);
                        self.splat_u32(VReg::V31, 0xFFFF_FFFF);
                        self.asm.vcmeq_4s(VReg::V31, vb, VReg::V31);
                        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
                        self.splat_u32(VReg::V31, 0);
                        self.asm.vcmeq_4s(VReg::V31, vb, VReg::V31);
                        self.asm.vorr_16b(VReg::V31, VReg::V31, VReg::V30);
                        self.record_trap_mask(VReg::V31);
                    }
                }
            }
            BinaryOp::Add => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfadd_4s(d, x, y)),
            BinaryOp::Sub => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfsub_4s(d, x, y)),
            BinaryOp::Mul => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfmul_4s(d, x, y)),
            BinaryOp::Div => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vfdiv_4s(d, x, y)),
            BinaryOp::Rem => {
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if both_uniform {
                        self.save_ext_regs(id.0);
                        let va = self.read_v(sa, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V28, va);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.fmov_reg(false, VReg::V29, vb);
                        self.asm.fmov_reg(false, VReg::V0, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V1, VReg::V29);
                        self.asm
                            .call_abs(crate::entelechy_jit_fmodf as *const () as usize);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                        continue;
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    self.asm.str_q(va, Reg::SP, self.math_a_off);
                    self.asm.str_q(vb, Reg::SP, self.math_b_off);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X0,
                        Reg::SP,
                        i64::from(self.math_a_off),
                        Reg::X16,
                    );
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::SP,
                        i64::from(self.math_b_off),
                        Reg::X16,
                    );
                    self.call_ext(id.0, crate::entelechy_jit_fmod4f as *const () as usize);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let va = self.read_v(wa[0], VReg::V28);
                let vb = self.read_v(wb[0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                if ta.is_int_kind() {
                    match op {
                        BinaryOp::Less => self.asm.vcmgt_4s(vd, vb, va),
                        BinaryOp::LessEqual => self.asm.vcmge_4s(vd, vb, va),
                        BinaryOp::Greater => self.asm.vcmgt_4s(vd, va, vb),
                        _ => self.asm.vcmge_4s(vd, va, vb),
                    }
                } else {
                    match op {
                        BinaryOp::Less => self.asm.vfcmgt_4s(vd, vb, va),
                        BinaryOp::LessEqual => self.asm.vfcmge_4s(vd, vb, va),
                        BinaryOp::Greater => self.asm.vfcmgt_4s(vd, va, vb),
                        _ => self.asm.vfcmge_4s(vd, va, vb),
                    }
                }
                if !self.mask_bools[id.0 as usize] {
                    self.asm.vushr_imm_4s(vd, vd, 31);
                }
                self.commit_v(dst[0], vd);
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let float_cmp = ta.is_float_kind();
                if wa.len() == 1 {
                    let va = self.read_v(wa[0], VReg::V28);
                    let vb = self.read_v(wb[0], VReg::V29);
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    if float_cmp {
                        self.asm.vfcmeq_4s(vd, va, vb);
                    } else {
                        self.asm.vcmeq_4s(vd, va, vb);
                    }
                    if op == BinaryOp::NotEqual {
                        self.asm.vmvn_16b(vd, vd);
                    }
                    if !self.mask_bools[id.0 as usize] {
                        self.asm.vushr_imm_4s(vd, vd, 31);
                    }
                    self.commit_v(dst[0], vd);
                    return;
                }
                self.splat_u32(VReg::V30, 0xFFFF_FFFF);
                for (&sa, &sb) in wa.iter().zip(&wb) {
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    if float_cmp {
                        self.asm.vfcmeq_4s(VReg::V28, va, vb);
                    } else {
                        self.asm.vcmeq_4s(VReg::V28, va, vb);
                    }
                    self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V28);
                }
                if op == BinaryOp::NotEqual {
                    self.asm.vmvn_16b(VReg::V30, VReg::V30);
                }
                let vd = Self::dst_v(dst[0], VReg::V30);
                if self.mask_bools[id.0 as usize] {
                    self.commit_v(dst[0], VReg::V30);
                } else {
                    self.asm.vushr_imm_4s(vd, VReg::V30, 31);
                    self.commit_v(dst[0], vd);
                }
            }
            BinaryOp::And | BinaryOp::BitAnd => {
                self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vand_16b(d, x, y))
            }
            BinaryOp::Or | BinaryOp::BitOr => {
                self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.vorr_16b(d, x, y))
            }
            BinaryOp::BitXor => self.zip2(&wa, &wb, dst, |s, d, x, y| s.asm.veor_16b(d, x, y)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let sh = bits & 31;
                        let va = self.read_v(sa, VReg::V28);
                        if sh == 0 {
                            self.commit_v(d, va);
                        } else {
                            let vd = Self::dst_v(d, VReg::V28);
                            match op {
                                BinaryOp::Shl => self.asm.vshl_imm_4s(vd, va, sh),
                                BinaryOp::Shr => self.asm.vsshr_imm_4s(vd, va, sh),
                                _ => self.asm.vushr_imm_4s(vd, va, sh),
                            }
                            self.commit_v(d, vd);
                        }
                        continue;
                    }
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.splat_u32(VReg::V30, 31);
                    self.asm.vand_16b(VReg::V30, vb, VReg::V30);
                    match op {
                        BinaryOp::Shl => self.asm.vsshl_4s(vd, va, VReg::V30),
                        BinaryOp::Shr => {
                            self.asm.vneg_4s(VReg::V30, VReg::V30);
                            self.asm.vsshl_4s(vd, va, VReg::V30);
                        }
                        _ => {
                            self.asm.vneg_4s(VReg::V30, VReg::V30);
                            self.asm.vushl_4s(vd, va, VReg::V30);
                        }
                    }
                    self.commit_v(d, vd);
                }
            }
        }
    }

    pub(super) fn emit_intrinsic(
        &mut self,
        id: ValueId,
        intrinsic: Intrinsic,
        args: &[ValueId],
        dst: &[VLoc],
    ) {
        let w: Vec<Vec<VLoc>> = args
            .iter()
            .map(|a| self.vlocs[a.0 as usize].clone())
            .collect();
        let is_int0 = self.types[args[0].0 as usize].is_int_kind();

        match intrinsic {
            Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Round
            | Intrinsic::Trunc
            | Intrinsic::Sqrt => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    match intrinsic {
                        Intrinsic::Floor => self.asm.vfrintm_4s(vd, va),
                        Intrinsic::Ceil => self.asm.vfrintp_4s(vd, va),
                        Intrinsic::Round => self.asm.vfrintn_4s(vd, va),
                        Intrinsic::Trunc => self.asm.vfrintz_4s(vd, va),
                        _ => self.asm.vfsqrt_4s(vd, va),
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Fract => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.asm.vfrintm_4s(VReg::V29, va);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vfsub_4s(vd, va, VReg::V29);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vabs_4s(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vfabs_4s(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Sign if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vcmgt_4s(VReg::V30, va, VReg::V29);
                    self.asm.vcmgt_4s(VReg::V31, VReg::V29, va);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.vsub_4s(vd, VReg::V31, VReg::V30);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Sign => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vfcmgt_4s(VReg::V30, va, VReg::V29);
                    self.asm.vfcmgt_4s(VReg::V31, VReg::V29, va);
                    self.splat_u32(VReg::V28, (-1.0f32).to_bits());
                    self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V29);
                    self.splat_u32(VReg::V28, 1.0f32.to_bits());
                    self.asm.vbsl_16b(VReg::V30, VReg::V28, VReg::V31);
                    self.commit_v(d, VReg::V30);
                }
            }
            Intrinsic::Fma => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, a, b, c| {
                    s.asm.vmov_16b(VReg::V31, c);
                    s.asm.vfmla_4s(VReg::V31, a, b);
                    s.asm.vmov_16b(d, VReg::V31);
                });
            }
            Intrinsic::AddWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vadd_4s(d, x, y)),
            Intrinsic::SubWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsub_4s(d, x, y)),
            Intrinsic::MulWrap => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vmul_4s(d, x, y)),
            Intrinsic::Popcount => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vcnt_16b(VReg::V29, va);
                self.asm.vuaddlp_8h(VReg::V29, VReg::V29);
                self.asm.vuaddlp_4s(vd, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Clz => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vclz_4s(vd, va);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Ctz => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vrev32_16b(VReg::V29, va);
                self.asm.vrbit_16b(VReg::V29, VReg::V29);
                self.asm.vclz_4s(vd, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                self.splat_u32(VReg::V30, 31);
                self.asm.vand_16b(VReg::V30, vb, VReg::V30); // s = b & 31
                self.splat_u32(VReg::V31, 32);
                self.asm.vsub_4s(VReg::V31, VReg::V31, VReg::V30); // 32 - s
                self.splat_u32(VReg::V29, 31);
                self.asm.vand_16b(VReg::V31, VReg::V31, VReg::V29); // r = (32 - s) & 31
                if intrinsic == Intrinsic::Rotl {
                    self.asm.vushl_4s(VReg::V29, va, VReg::V30); // a << s
                    self.asm.vneg_4s(VReg::V31, VReg::V31);
                    self.asm.vushl_4s(VReg::V30, va, VReg::V31); // a >>> r
                } else {
                    self.asm.vneg_4s(VReg::V30, VReg::V30);
                    self.asm.vushl_4s(VReg::V29, va, VReg::V30); // a >>> s
                    self.asm.vushl_4s(VReg::V30, va, VReg::V31); // a << r
                }
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vorr_16b(vd, VReg::V29, VReg::V30);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Mulhi | Intrinsic::Umulhi => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                if intrinsic == Intrinsic::Mulhi {
                    self.asm.vsmull_2d(VReg::V30, va, vb);
                    self.asm.vsmull2_2d(VReg::V31, va, vb);
                } else {
                    self.asm.vumull_2d(VReg::V30, va, vb);
                    self.asm.vumull2_2d(VReg::V31, va, vb);
                }
                self.asm.vuzp2_4s(vd, VReg::V30, VReg::V31);
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                if !safe {
                    self.asm.vdup_4s_w(VReg::V30, Reg::XZR);
                    self.asm.vcmeq_4s(VReg::V31, vb, VReg::V30);
                    self.record_trap_mask(VReg::V31);
                }
                let vd = Self::dst_v(dst[0], VReg::V30);
                self.asm.vmov_16b(VReg::V28, va);
                self.asm.vmov_16b(VReg::V29, vb);
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.vumov_w_s(Reg::X1, VReg::V29, lane_i);
                    self.asm.udiv(false, Reg::X2, Reg::X0, Reg::X1);
                    if intrinsic == Intrinsic::Urem {
                        self.asm.msub(false, Reg::X2, Reg::X2, Reg::X1, Reg::X0);
                    }
                    self.asm.vins_s_w(vd, lane_i, Reg::X2);
                }
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Ult => {
                let va = self.read_v(w[0][0], VReg::V28);
                let vb = self.read_v(w[1][0], VReg::V29);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vcmhi_4s(vd, vb, va);
                if !self.mask_bools[id.0 as usize] {
                    self.asm.vushr_imm_4s(vd, vd, 31);
                }
                self.commit_v(dst[0], vd);
            }
            Intrinsic::Min if is_int0 => {
                self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsmin_4s(d, x, y))
            }
            Intrinsic::Max if is_int0 => {
                self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vsmax_4s(d, x, y))
            }
            Intrinsic::Min => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vfminnm_4s(d, x, y)),
            Intrinsic::Max => self.zip2(&w[0], &w[1], dst, |s, d, x, y| s.asm.vfmaxnm_4s(d, x, y)),
            Intrinsic::Clamp if is_int0 => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, v, lo, hi| {
                    s.asm.vsmax_4s(VReg::V31, v, lo);
                    s.asm.vsmin_4s(d, VReg::V31, hi);
                });
            }
            Intrinsic::Clamp => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, v, lo, hi| {
                    s.asm.vfmaxnm_4s(VReg::V31, v, lo);
                    s.asm.vfminnm_4s(d, VReg::V31, hi);
                });
            }
            Intrinsic::Mix => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, a, b, t| {
                    s.asm.vfsub_4s(VReg::V31, b, a);
                    s.asm.vfmul_4s(VReg::V31, VReg::V31, t);
                    s.asm.vfadd_4s(d, a, VReg::V31);
                });
            }
            Intrinsic::Step => {
                self.zip2(&w[0], &w[1], dst, |s, d, edge, x| {
                    s.asm.vfcmge_4s(VReg::V30, x, edge);
                    s.splat_u32(VReg::V31, 1.0f32.to_bits());
                    s.splat_u32(d, 0);
                    s.asm.vbsl_16b(VReg::V30, VReg::V31, d);
                    s.asm.vmov_16b(d, VReg::V30);
                });
            }
            Intrinsic::Smoothstep => {
                self.zip3(&w[0], &w[1], &w[2], dst, |s, d, lo, hi, x| {
                    s.asm.vfsub_4s(VReg::V31, x, lo);
                    s.asm.vfsub_4s(VReg::V29, hi, lo);
                    s.asm.vfdiv_4s(VReg::V28, VReg::V31, VReg::V29);
                    s.splat_u32(VReg::V29, 0);
                    s.splat_u32(VReg::V30, 1.0f32.to_bits());
                    s.asm.vfmaxnm_4s(VReg::V28, VReg::V28, VReg::V29);
                    s.asm.vfminnm_4s(VReg::V28, VReg::V28, VReg::V30);
                    s.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V28);
                    s.splat_u32(VReg::V30, 2.0f32.to_bits());
                    s.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V28);
                    s.splat_u32(VReg::V31, 3.0f32.to_bits());
                    s.asm.vfsub_4s(VReg::V30, VReg::V31, VReg::V30);
                    s.asm.vfmul_4s(d, VReg::V29, VReg::V30);
                });
            }
            Intrinsic::ToFloat => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    if matches!(
                        self.types[args[0].0 as usize].scalar(),
                        Some(Type::Int | Type::Bool)
                    ) {
                        self.asm.vscvtf_4s(vd, va);
                    } else {
                        self.asm.vmov_16b(vd, va);
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::ToInt => {
                let from_float = self.types[args[0].0 as usize].is_float_kind();
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, VReg::V28);
                    let vd = Self::dst_v(d, VReg::V28);
                    if from_float {
                        self.asm.vfcvtzs_4s(vd, va);
                    } else {
                        self.asm.vmov_16b(vd, va);
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Bits | Intrinsic::FromBits | Intrinsic::StopGrad => {
                self.copy_vlocs_parallel(dst, &w[0]);
            }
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
            | Intrinsic::Tanh => {
                if self.uniform[args[0].0 as usize] {
                    let s_addr = scalar_unary_addr(intrinsic);
                    for (&d, &s) in dst.iter().zip(&w[0]) {
                        self.save_ext_regs(id.0);
                        let va = self.read_v(s, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V0, va);
                        self.asm.call_abs(s_addr);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = unary4_addr(intrinsic);
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    match intrinsic {
                        Intrinsic::Exp => self.emit_inline_exp4(id.0, s, d, addr),
                        Intrinsic::Exp2 => self.emit_inline_exp2_4(id.0, s, d, addr),
                        Intrinsic::Log => self.emit_inline_log4(id.0, s, d, addr),
                        Intrinsic::Log2 => self.emit_inline_log2_4(id.0, s, d, addr),
                        Intrinsic::Sin => self.emit_inline_sincos4(id.0, s, d, addr, false),
                        Intrinsic::Cos => self.emit_inline_sincos4(id.0, s, d, addr, true),
                        _ => {
                            let va = self.read_v(s, VReg::V28);
                            self.asm.str_q(va, Reg::SP, self.math_a_off);
                            self.asm.add_signed_imm(
                                true,
                                Reg::X0,
                                Reg::SP,
                                i64::from(self.math_a_off),
                                Reg::X16,
                            );
                            self.call_ext(id.0, addr);
                            let vd = Self::dst_v(d, VReg::V28);
                            self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                            self.commit_v(d, vd);
                        }
                    }
                }
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let both_uniform =
                    self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                if both_uniform {
                    let s_addr = if intrinsic == Intrinsic::Pow {
                        crate::entelechy_jit_powf as *const () as usize
                    } else {
                        crate::entelechy_jit_atan2f as *const () as usize
                    };
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        self.save_ext_regs(id.0);
                        let va = self.read_v(sa, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V28, va);
                        let vb = self.read_v(sb, VReg::V29);
                        self.asm.fmov_reg(false, VReg::V29, vb);
                        self.asm.fmov_reg(false, VReg::V0, VReg::V28);
                        self.asm.fmov_reg(false, VReg::V1, VReg::V29);
                        self.asm.call_abs(s_addr);
                        self.asm.fmov_reg(false, VReg::V28, VReg::V0);
                        self.restore_ext_regs(id.0);
                        let vd = Self::dst_v(d, VReg::V28);
                        self.asm.vdup_4s_lane(vd, VReg::V28, 0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = if intrinsic == Intrinsic::Pow {
                    crate::entelechy_jit_pow4f as *const () as usize
                } else {
                    crate::entelechy_jit_atan2_4f as *const () as usize
                };
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let va = self.read_v(sa, VReg::V28);
                    let vb = self.read_v(sb, VReg::V29);
                    self.asm.str_q(va, Reg::SP, self.math_a_off);
                    self.asm.str_q(vb, Reg::SP, self.math_b_off);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X0,
                        Reg::SP,
                        i64::from(self.math_a_off),
                        Reg::X16,
                    );
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::SP,
                        i64::from(self.math_b_off),
                        Reg::X16,
                    );
                    self.call_ext(id.0, addr);
                    let vd = Self::dst_v(d, VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            _ => unreachable!("ineligible intrinsic"),
        }
    }

    fn emit_math_slow_fallback(&mut self, inst_id: u32, addr: usize) {
        self.asm.str_q(VReg::V28, Reg::SP, self.math_a_off);
        self.asm
            .add_signed_imm(true, Reg::X0, Reg::SP, i64::from(self.math_a_off), Reg::X16);
        self.call_ext(inst_id, addr);
        self.asm.ldr_q(VReg::V28, Reg::SP, self.math_a_off);
    }

    /// Zero-spill inline 4-wide NEON `exp(x)` (bit-exact with `entelechy_ir::math::exp_f32`).
    fn emit_inline_exp4(&mut self, inst_id: u32, src: VLoc, dst: VLoc, slow_addr: usize) {
        use entelechy_ir::math as m;
        self.load_v(VReg::V28, src);
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.splat_u32(VReg::V29, (-87.336_54_f32).to_bits());
        self.asm.vfcmge_4s(VReg::V30, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V29, 88.0_f32.to_bits());
        self.asm.vfcmge_4s(VReg::V31, VReg::V29, VReg::V28);
        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
        self.asm.vuminv_4s(VReg::V30, VReg::V30);
        self.asm.vumov_w_s(Reg::X0, VReg::V30, 0);
        self.asm.cbz(false, Reg::X0, slow_lbl);

        self.splat_u32(VReg::V29, m::INV_LN2_F32.to_bits());
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V30, 0.5_f32.to_bits());
        self.asm.vfadd_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vfrintm_4s(VReg::V29, VReg::V29);

        self.splat_u32(VReg::V30, m::LN2_HI_F32.to_bits());
        self.asm.vfmul_4s(VReg::V30, VReg::V29, VReg::V30);
        self.asm.vfsub_4s(VReg::V28, VReg::V28, VReg::V30);
        self.splat_u32(VReg::V30, m::LN2_LO_F32.to_bits());
        self.asm.vfmul_4s(VReg::V30, VReg::V29, VReg::V30);
        self.asm.vfsub_4s(VReg::V28, VReg::V28, VReg::V30);

        self.asm.vfcvtzs_4s(VReg::V29, VReg::V29);
        self.splat_u32(VReg::V30, 127);
        self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, 23);

        self.splat_u32(VReg::V30, m::EXP_C7.to_bits());
        for c in [
            m::EXP_C6,
            m::EXP_C5,
            m::EXP_C4,
            m::EXP_C3,
            m::EXP_C2,
            1.0_f32,
            1.0_f32,
        ] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V28);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        self.asm.vfmul_4s(VReg::V28, VReg::V30, VReg::V29);
        self.asm.b(done_lbl);

        self.asm.bind(slow_lbl);
        self.emit_math_slow_fallback(inst_id, slow_addr);
        self.asm.bind(done_lbl);
        self.commit_v(dst, VReg::V28);
    }

    /// Zero-spill inline 4-wide NEON `exp2(x)` (bit-exact with `entelechy_ir::math::exp2_f32`).
    fn emit_inline_exp2_4(&mut self, inst_id: u32, src: VLoc, dst: VLoc, slow_addr: usize) {
        use entelechy_ir::math as m;
        self.load_v(VReg::V28, src);
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.splat_u32(VReg::V29, (-126.0_f32).to_bits());
        self.asm.vfcmge_4s(VReg::V30, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V29, 127.0_f32.to_bits());
        self.asm.vfcmge_4s(VReg::V31, VReg::V29, VReg::V28);
        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
        self.asm.vuminv_4s(VReg::V30, VReg::V30);
        self.asm.vumov_w_s(Reg::X0, VReg::V30, 0);
        self.asm.cbz(false, Reg::X0, slow_lbl);

        self.splat_u32(VReg::V30, 0.5_f32.to_bits());
        self.asm.vfadd_4s(VReg::V29, VReg::V28, VReg::V30);
        self.asm.vfrintm_4s(VReg::V29, VReg::V29);
        self.asm.vfsub_4s(VReg::V28, VReg::V28, VReg::V29);

        self.asm.vfcvtzs_4s(VReg::V29, VReg::V29);
        self.splat_u32(VReg::V30, 127);
        self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vshl_imm_4s(VReg::V29, VReg::V29, 23);

        self.splat_u32(VReg::V30, m::EXP2_C6.to_bits());
        for c in [
            m::EXP2_C5,
            m::EXP2_C4,
            m::EXP2_C3,
            m::EXP2_C2,
            m::EXP2_C1,
            1.0_f32,
        ] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V28);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        self.asm.vfmul_4s(VReg::V28, VReg::V30, VReg::V29);
        self.asm.b(done_lbl);

        self.asm.bind(slow_lbl);
        self.emit_math_slow_fallback(inst_id, slow_addr);
        self.asm.bind(done_lbl);
        self.commit_v(dst, VReg::V28);
    }

    /// Zero-spill inline 4-wide NEON `log(x)` (bit-exact with `entelechy_ir::math::log_f32`).
    fn emit_inline_log4(&mut self, inst_id: u32, src: VLoc, dst: VLoc, slow_addr: usize) {
        use entelechy_ir::math as m;
        self.load_v(VReg::V28, src);
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.splat_u32(VReg::V29, 0x007f_ffff);
        self.asm.vcmhi_4s(VReg::V30, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V29, 0x7f80_0000);
        self.asm.vcmhi_4s(VReg::V31, VReg::V29, VReg::V28);
        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
        self.asm.vuminv_4s(VReg::V30, VReg::V30);
        self.asm.vumov_w_s(Reg::X0, VReg::V30, 0);
        self.asm.cbz(false, Reg::X0, slow_lbl);

        self.splat_u32(VReg::V29, 0x3f35_04f3);
        self.asm.vsub_4s(VReg::V28, VReg::V28, VReg::V29);
        self.asm.vsshr_imm_4s(VReg::V30, VReg::V28, 23);
        self.asm.vscvtf_4s(VReg::V30, VReg::V30);
        self.asm.str_q(VReg::V30, Reg::SP, self.math_a_off);

        self.splat_u32(VReg::V30, 0x007f_ffff);
        self.asm.vand_16b(VReg::V28, VReg::V28, VReg::V30);
        self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);

        self.splat_u32(VReg::V29, 1.0_f32.to_bits());
        self.asm.vfsub_4s(VReg::V30, VReg::V28, VReg::V29);
        self.asm.vfadd_4s(VReg::V31, VReg::V28, VReg::V29);
        self.asm.vfdiv_4s(VReg::V28, VReg::V30, VReg::V31);
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V28);

        self.splat_u32(VReg::V30, m::LOG_C9.to_bits());
        for c in [m::LOG_C7, m::LOG_C5, m::LOG_C3] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V29);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        self.asm.vfadd_4s(VReg::V28, VReg::V28, VReg::V28);
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V29);
        self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vfadd_4s(VReg::V28, VReg::V28, VReg::V29);

        self.asm.ldr_q(VReg::V29, Reg::SP, self.math_a_off);
        self.splat_u32(VReg::V30, m::LN2_LO_F32.to_bits());
        self.asm.vfmul_4s(VReg::V30, VReg::V29, VReg::V30);
        self.asm.vfadd_4s(VReg::V28, VReg::V28, VReg::V30);
        self.splat_u32(VReg::V30, m::LN2_HI_F32.to_bits());
        self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vfadd_4s(VReg::V28, VReg::V29, VReg::V28);
        self.asm.b(done_lbl);

        self.asm.bind(slow_lbl);
        self.emit_math_slow_fallback(inst_id, slow_addr);
        self.asm.bind(done_lbl);
        self.commit_v(dst, VReg::V28);
    }

    /// Zero-spill inline 4-wide NEON `log2(x)` (bit-exact with `entelechy_ir::math::log2_f32`).
    fn emit_inline_log2_4(&mut self, inst_id: u32, src: VLoc, dst: VLoc, slow_addr: usize) {
        use entelechy_ir::math as m;
        self.load_v(VReg::V28, src);
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.splat_u32(VReg::V29, 0x007f_ffff);
        self.asm.vcmhi_4s(VReg::V30, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V29, 0x7f80_0000);
        self.asm.vcmhi_4s(VReg::V31, VReg::V29, VReg::V28);
        self.asm.vand_16b(VReg::V30, VReg::V30, VReg::V31);
        self.asm.vuminv_4s(VReg::V30, VReg::V30);
        self.asm.vumov_w_s(Reg::X0, VReg::V30, 0);
        self.asm.cbz(false, Reg::X0, slow_lbl);

        self.splat_u32(VReg::V29, 0x3f35_04f3);
        self.asm.vsub_4s(VReg::V28, VReg::V28, VReg::V29);
        self.asm.vsshr_imm_4s(VReg::V30, VReg::V28, 23);
        self.asm.vscvtf_4s(VReg::V30, VReg::V30);
        self.asm.str_q(VReg::V30, Reg::SP, self.math_a_off);

        self.splat_u32(VReg::V30, 0x007f_ffff);
        self.asm.vand_16b(VReg::V28, VReg::V28, VReg::V30);
        self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);

        self.splat_u32(VReg::V29, 1.0_f32.to_bits());
        self.asm.vfsub_4s(VReg::V30, VReg::V28, VReg::V29);
        self.asm.vfadd_4s(VReg::V31, VReg::V28, VReg::V29);
        self.asm.vfdiv_4s(VReg::V28, VReg::V30, VReg::V31);
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V28);

        self.splat_u32(VReg::V30, m::LOG_C9.to_bits());
        for c in [m::LOG_C7, m::LOG_C5, m::LOG_C3] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V29);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        // `u2` in V28, `s` in V29, `poly` in V30.
        self.asm.vfadd_4s(VReg::V28, VReg::V28, VReg::V28);
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V29);
        self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
        self.splat_u32(VReg::V30, m::INV_LN2_F32.to_bits());
        self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30); // `((u2*s)*poly)*INV_LN2`
        self.asm.str_q(VReg::V29, Reg::SP, self.math_b_off);

        // Split `u2` into 12-bit hi (`V29`) + residual lo (`V30`).
        self.splat_u32(VReg::V31, 0xffff_f000);
        self.asm.vand_16b(VReg::V29, VReg::V28, VReg::V31);
        self.asm.vfsub_4s(VReg::V30, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V31, m::INV_LN2_HI_F32.to_bits());
        self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V31); // `hi_prod` in V29
        self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V31); // `u2_lo * inv_hi` in V30
        self.splat_u32(VReg::V31, m::INV_LN2_LO_F32.to_bits());
        self.asm.vfmul_4s(VReg::V28, VReg::V28, VReg::V31); // `u2 * inv_lo` in V28
        self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V28);
        self.asm.ldr_q(VReg::V28, Reg::SP, self.math_b_off);
        self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V28); // `lo_prod` in V30
        self.asm.vfadd_4s(VReg::V28, VReg::V29, VReg::V30);
        self.asm.ldr_q(VReg::V29, Reg::SP, self.math_a_off); // `e`
        self.asm.vfadd_4s(VReg::V28, VReg::V29, VReg::V28);
        self.asm.b(done_lbl);

        self.asm.bind(slow_lbl);
        self.emit_math_slow_fallback(inst_id, slow_addr);
        self.asm.bind(done_lbl);
        self.commit_v(dst, VReg::V28);
    }

    /// Zero-spill inline 4-wide NEON `sin(x)` / `cos(x)` (bit-exact with `entelechy_ir::math`).
    fn emit_inline_sincos4(
        &mut self,
        inst_id: u32,
        src: VLoc,
        dst: VLoc,
        slow_addr: usize,
        is_cos: bool,
    ) {
        use entelechy_ir::math as m;
        self.load_v(VReg::V28, src);
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.asm.vfabs_4s(VReg::V29, VReg::V28);
        self.splat_u32(VReg::V30, m::TRIG_FAST_LIMIT.to_bits());
        self.asm.vfcmgt_4s(VReg::V29, VReg::V30, VReg::V29);
        if !is_cos {
            self.splat_u32(VReg::V31, 0x8000_0000);
            self.asm.vcmeq_4s(VReg::V31, VReg::V28, VReg::V31);
            self.asm.vbic_16b(VReg::V29, VReg::V29, VReg::V31);
        }
        self.asm.vuminv_4s(VReg::V29, VReg::V29);
        self.asm.vumov_w_s(Reg::X0, VReg::V29, 0);
        self.asm.cbz(false, Reg::X0, slow_lbl);

        self.splat_u32(VReg::V29, m::INV_PIO2_F32.to_bits());
        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V29);
        self.splat_u32(VReg::V30, 0.5_f32.to_bits());
        self.asm.vfadd_4s(VReg::V29, VReg::V29, VReg::V30);
        self.asm.vfrintm_4s(VReg::V29, VReg::V29);

        for pio2 in [m::PIO2_1_F32, m::PIO2_2_F32, m::PIO2_3_F32, m::PIO2_4_F32] {
            self.splat_u32(VReg::V30, pio2.to_bits());
            self.asm.vfmul_4s(VReg::V30, VReg::V29, VReg::V30);
            self.asm.vfsub_4s(VReg::V28, VReg::V28, VReg::V30);
        }

        self.asm.vfcvtzs_4s(VReg::V29, VReg::V29);
        if is_cos {
            self.splat_u32(VReg::V30, 1);
            self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
        }
        self.asm.str_q(VReg::V29, Reg::SP, self.math_a_off); // `q`

        self.asm.vfmul_4s(VReg::V29, VReg::V28, VReg::V28); // `r2`
        self.splat_u32(VReg::V30, m::SIN_C9.to_bits());
        for c in [m::SIN_C7, m::SIN_C5, m::SIN_C3] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V29);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        self.asm.vfmul_4s(VReg::V31, VReg::V28, VReg::V29);
        self.asm.vfmul_4s(VReg::V30, VReg::V31, VReg::V30);
        self.asm.vfadd_4s(VReg::V30, VReg::V28, VReg::V30);
        self.asm.str_q(VReg::V30, Reg::SP, self.math_b_off); // `s`

        self.splat_u32(VReg::V30, m::COS_C8.to_bits());
        for c in [m::COS_C6, m::COS_C4, m::COS_C2] {
            self.asm.vfmul_4s(VReg::V30, VReg::V30, VReg::V29);
            self.splat_u32(VReg::V31, c.to_bits());
            self.asm.vfadd_4s(VReg::V30, VReg::V30, VReg::V31);
        }
        self.asm.vfmul_4s(VReg::V30, VReg::V29, VReg::V30);
        self.splat_u32(VReg::V31, 1.0_f32.to_bits());
        self.asm.vfadd_4s(VReg::V30, VReg::V31, VReg::V30); // `c` in V30

        self.asm.ldr_q(VReg::V28, Reg::SP, self.math_a_off); // `q`
        self.asm.ldr_q(VReg::V29, Reg::SP, self.math_b_off); // `s`
        // Odd quadrant mask: `(q << 31) >> 31` -> all-1s when odd (select `c`), 0 when even (`s`).
        self.asm.vshl_imm_4s(VReg::V31, VReg::V28, 31);
        self.asm.vsshr_imm_4s(VReg::V31, VReg::V31, 31);
        self.asm.vbsl_16b(VReg::V31, VReg::V30, VReg::V29);
        // Sign bit: `(q & 2) << 30`.
        self.splat_u32(VReg::V29, 2);
        self.asm.vand_16b(VReg::V28, VReg::V28, VReg::V29);
        self.asm.vshl_imm_4s(VReg::V28, VReg::V28, 30);
        self.asm.veor_16b(VReg::V28, VReg::V31, VReg::V28);
        self.asm.b(done_lbl);

        self.asm.bind(slow_lbl);
        self.emit_math_slow_fallback(inst_id, slow_addr);
        self.asm.bind(done_lbl);
        self.commit_v(dst, VReg::V28);
    }
}
