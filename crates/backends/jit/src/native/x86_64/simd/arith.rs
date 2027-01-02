//! Binary, comparison, cast, bit-manipulation, and transcendental math emission for x86-64.

use entelechy_abi::Type;
use entelechy_ir::{BinaryOp, Intrinsic, ValueId};

use super::{Sfx, VLoc};
use crate::native::analysis::{SignedDivMagic, signed_div_magic};
use crate::native::simd_common::{scalar_unary_addr, unary4_addr, unary8_addr};
use crate::native::x86_64::asm::{Cc, Reg, Xmm, cmp_ps, round_mode};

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
                    self.zip2(&wa, &wb, dst, |s, d, x| s.v_add_i(d, x));
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.load_v(Xmm::XMM14, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // a
                        self.v_add_i(Xmm::XMM14, Xmm::XMM15); // sum
                        // ovf = ((sum ^ a) & (sum ^ b)) >> 31
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15); // sum ^ b
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
                        self.v_xor(Xmm::XMM15, Xmm::XMM14); // sum ^ a
                        self.v_and(Xmm::XMM15, Xmm::XMM0);
                        self.v_shr_i(Xmm::XMM15, 31);
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
                    }
                }
            }
            BinaryOp::Sub if int_like => {
                if self.global_safe_arith.contains(&id.0)
                    || (!self.predicated && self.safety.no_overflow_int.contains(&id))
                {
                    self.zip2(&wa, &wb, dst, |s, d, x| s.v_sub_i(d, x));
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.load_v(Xmm::XMM14, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // a
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_xor(Xmm::XMM0, Xmm::XMM15); // a ^ b
                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15); // diff
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
                        self.v_xor(Xmm::XMM15, Xmm::XMM14); // a ^ diff
                        self.v_and(Xmm::XMM15, Xmm::XMM0);
                        self.v_shr_i(Xmm::XMM15, 31);
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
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
                                Some((sa, c.trailing_zeros() as u8))
                            }
                            (VLoc::Const32(c), _)
                                if c > 0 && c <= (1 << 30) && c.is_power_of_two() =>
                            {
                                Some((sb, c.trailing_zeros() as u8))
                            }
                            _ => None,
                        };
                        if let Some((sv, sh)) = pow2 {
                            self.load_v(Xmm::XMM14, sv);
                            if sh > 0 {
                                self.v_shl_i(Xmm::XMM14, sh);
                            }
                            self.commit_v(d, Xmm::XMM14);
                        } else {
                            self.load_v(Xmm::XMM14, sa);
                            let vb = self.read_v(sb, Xmm::XMM15);
                            self.v_mul_i(Xmm::XMM14, vb);
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                } else {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                        let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                        self.emit_smul_hi_lo_4s(sa, sb); // XMM14=lo, XMM15=hi
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.v_shr_i(Xmm::XMM0, 31); // sign-ext of lo
                        self.v_cmpeq_i(Xmm::XMM15, Xmm::XMM0); // hi == sign(lo)
                        self.v_all_ones(Xmm::XMM0);
                        self.v_xor(Xmm::XMM15, Xmm::XMM0); // ovf
                        self.record_trap_mask(Xmm::XMM15);
                        self.commit_v(d, Xmm::XMM14);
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
                                let va = self.read_v(sa, Xmm::XMM14);
                                self.commit_v(d, va);
                            } else {
                                let vd = Self::dst_v(d, Xmm::XMM14);
                                self.v_zero(vd);
                                self.commit_v(d, vd);
                            }
                            continue;
                        }
                        if let Some(recipe) = signed_div_magic(divisor) {
                            match recipe {
                                SignedDivMagic::Pow2Pos { shift } => {
                                    self.load_v(Xmm::XMM14, sa);
                                    self.v_mov(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, 31);
                                    self.v_ushr_i(Xmm::XMM15, (32 - shift) as u8);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, shift as u8);
                                    if op == BinaryOp::Rem {
                                        self.v_shl_i(Xmm::XMM15, shift as u8);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                        self.commit_v(d, Xmm::XMM14);
                                    } else {
                                        self.commit_v(d, Xmm::XMM15);
                                    }
                                }
                                SignedDivMagic::Pow2Neg { shift } => {
                                    self.load_v(Xmm::XMM14, sa);
                                    self.v_mov(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, 31);
                                    self.v_ushr_i(Xmm::XMM15, (32 - shift) as u8);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    self.v_shr_i(Xmm::XMM15, shift as u8);
                                    if op == BinaryOp::Div {
                                        self.v_zero(Xmm::XMM14);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                    } else {
                                        self.v_shl_i(Xmm::XMM15, shift as u8);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                    }
                                    self.commit_v(d, Xmm::XMM14);
                                }
                                SignedDivMagic::Magic {
                                    multiplier,
                                    shift,
                                    add_dividend,
                                    sub_dividend,
                                } => {
                                    self.emit_smul_hi_lo_4s(sa, VLoc::Const32(multiplier as u32));
                                    // `XMM15 = hi`, `scratch_vec_off = original n`!
                                    if add_dividend {
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                                    }
                                    if sub_dividend {
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_sub_i(Xmm::XMM15, Xmm::XMM14);
                                    }
                                    if shift > 0 {
                                        self.v_shr_i(Xmm::XMM15, shift as u8);
                                    }
                                    self.v_mov(Xmm::XMM0, Xmm::XMM15);
                                    self.v_ushr_i(Xmm::XMM0, 31);
                                    self.v_add_i(Xmm::XMM15, Xmm::XMM0); // q
                                    if op == BinaryOp::Rem {
                                        self.splat_u32(Xmm::XMM0, divisor as u32);
                                        self.v_mul_i(Xmm::XMM15, Xmm::XMM0);
                                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                                        self.v_sub_i(Xmm::XMM14, Xmm::XMM15);
                                        self.commit_v(d, Xmm::XMM14);
                                    } else {
                                        self.commit_v(d, Xmm::XMM15);
                                    }
                                }
                            }
                            continue;
                        }
                    }

                    // Dynamic 32-bit signed division/remainder (guarded against #DE!).
                    self.load_v(Xmm::XMM14, sa);
                    self.load_v(Xmm::XMM15, sb);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);

                    if !safe {
                        // Compute trap mask: `(b == 0) | ((a == MIN) & (b == -1))`.
                        self.splat_u32(Xmm::XMM0, 0x8000_0000);
                        self.v_cmpeq_i(Xmm::XMM0, Xmm::XMM14); // a == MIN
                        self.v_all_ones(Xmm::XMM14); // -1
                        self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15); // b == -1
                        self.v_and(Xmm::XMM0, Xmm::XMM14);
                        self.v_zero(Xmm::XMM14);
                        self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15); // b == 0
                        self.v_or(Xmm::XMM14, Xmm::XMM0); // bad_mask
                        // Replace unsafe divisors with 1 so x86 `IDIV` NEVER raises hardware SIGFPE!
                        self.v_mov(Xmm::XMM0, Xmm::XMM14);
                        self.splat_u32(Xmm::XMM15, 1);
                        self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.math_c_off);
                        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // safe_b
                        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM14);
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_b_off);
                        self.record_trap_mask(Xmm::XMM15);
                    }

                    if both_uniform {
                        self.asm
                            .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off);
                        self.asm.cdq();
                        self.asm.idiv(false, Reg::RCX);
                        let res = if op == BinaryOp::Div {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.v_bcast_r32(Xmm::XMM0, res);
                    } else if self.avx2 {
                        for lane_i in 0..self.lanes as i32 {
                            self.asm.mov_rm(
                                false,
                                Reg::RAX,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                            );
                            self.asm.mov_rm(
                                false,
                                Reg::RCX,
                                Reg::RSP,
                                self.math_c_off + lane_i * 4,
                            );
                            self.asm.cdq();
                            self.asm.idiv(false, Reg::RCX);
                            let res = if op == BinaryOp::Div {
                                Reg::RAX
                            } else {
                                Reg::RDX
                            };
                            self.asm
                                .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, res);
                        }
                        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_b_off);
                    } else {
                        self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                        for lane_i in 0..4u8 {
                            self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                            self.asm.pextrd(Reg::RCX, Xmm::XMM15, lane_i);
                            self.asm.cdq();
                            self.asm.idiv(false, Reg::RCX);
                            let res = if op == BinaryOp::Div {
                                Reg::RAX
                            } else {
                                Reg::RDX
                            };
                            self.asm.pinsrd(Xmm::XMM0, res, lane_i);
                        }
                    }
                    self.commit_v(d, Xmm::XMM0);
                }
            }
            BinaryOp::Add => self.zip2(&wa, &wb, dst, |s, d, x| s.v_add_f(d, x)),
            BinaryOp::Sub => self.zip2(&wa, &wb, dst, |s, d, x| s.v_sub_f(d, x)),
            BinaryOp::Mul => self.zip2(&wa, &wb, dst, |s, d, x| s.v_mul_f(d, x)),
            BinaryOp::Div => self.zip2(&wa, &wb, dst, |s, d, x| s.v_div_f(d, x)),
            BinaryOp::Rem => {
                let both_uniform = self.uniform[a.0 as usize] && self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if both_uniform {
                        self.load_v(Xmm::XMM0, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.save_ext_xmms(id.0);
                        self.asm.movaps_rr(Xmm::XMM1, Xmm::XMM15);
                        self.asm
                            .call_abs(crate::entelechy_jit_fmodf as *const () as usize, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                        continue;
                    }
                    let va = self.read_v(sa, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.math_b_off, vb);
                    let (a0, a1) = if self.target.win64 {
                        (Reg::RCX, Reg::RDX)
                    } else {
                        (Reg::RDI, Reg::RSI)
                    };
                    let addr = crate::entelechy_jit_fmod4f as *const () as usize;
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    self.asm.lea(a1, Reg::RSP, self.math_b_off);
                    self.asm.call_abs(addr, Reg::R11);
                    if self.avx2 {
                        self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                        self.asm.lea(a1, Reg::RSP, self.math_b_off + 16);
                        self.asm.call_abs(addr, Reg::R11);
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                if ta.is_int_kind() {
                    match op {
                        BinaryOp::Less => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, va); // b > a
                        }
                        BinaryOp::Greater => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, vb); // a > b
                        }
                        BinaryOp::LessEqual => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, vb); // !(a > b)
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                        _ => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmpgt_i(Xmm::XMM14, va); // !(b > a)
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                    }
                } else {
                    match op {
                        BinaryOp::Less => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::LT);
                        }
                        BinaryOp::LessEqual => {
                            self.load_v(Xmm::XMM14, wa[0]);
                            let vb = self.read_v(wb[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::LE);
                        }
                        BinaryOp::Greater => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, va, cmp_ps::LT);
                        }
                        _ => {
                            self.load_v(Xmm::XMM14, wb[0]);
                            let va = self.read_v(wa[0], Xmm::XMM15);
                            self.v_cmp_f(Xmm::XMM14, va, cmp_ps::LE);
                        }
                    }
                }
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM14, 31);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let float_cmp = ta.is_float_kind();
                if wa.len() == 1 {
                    self.load_v(Xmm::XMM14, wa[0]);
                    let vb = self.read_v(wb[0], Xmm::XMM15);
                    if float_cmp {
                        let pred = if op == BinaryOp::Equal {
                            cmp_ps::EQ
                        } else {
                            cmp_ps::NEQ
                        };
                        self.v_cmp_f(Xmm::XMM14, vb, pred);
                    } else {
                        self.v_cmpeq_i(Xmm::XMM14, vb);
                        if op == BinaryOp::NotEqual {
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        }
                    }
                    if !self.mask_bools[id.0 as usize] {
                        self.v_ushr_i(Xmm::XMM14, 31);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                    return;
                }
                self.v_all_ones(Xmm::XMM0);
                for (&sa, &sb) in wa.iter().zip(&wb) {
                    self.load_v(Xmm::XMM14, sa);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    if float_cmp {
                        self.v_cmp_f(Xmm::XMM14, vb, cmp_ps::EQ);
                    } else {
                        self.v_cmpeq_i(Xmm::XMM14, vb);
                    }
                    self.v_and(Xmm::XMM0, Xmm::XMM14);
                }
                if op == BinaryOp::NotEqual {
                    self.v_all_ones(Xmm::XMM15);
                    self.v_xor(Xmm::XMM0, Xmm::XMM15);
                }
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM0, 31);
                }
                self.commit_v(dst[0], Xmm::XMM0);
            }
            BinaryOp::And | BinaryOp::BitAnd => self.zip2(&wa, &wb, dst, |s, d, x| s.v_and(d, x)),
            BinaryOp::Or | BinaryOp::BitOr => self.zip2(&wa, &wb, dst, |s, d, x| s.v_or(d, x)),
            BinaryOp::BitXor => self.zip2(&wa, &wb, dst, |s, d, x| s.v_xor(d, x)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                let b_uniform = self.uniform[b.0 as usize];
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
                    let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
                    if let VLoc::Const32(bits) = sb {
                        let sh = (bits & 31) as u8;
                        self.load_v(Xmm::XMM14, sa);
                        if sh > 0 {
                            match op {
                                BinaryOp::Shl => self.v_shl_i(Xmm::XMM14, sh),
                                BinaryOp::Shr => self.v_shr_i(Xmm::XMM14, sh),
                                _ => self.v_ushr_i(Xmm::XMM14, sh),
                            }
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    if self.avx2 {
                        // AVX2 hardware 8-wide per-lane variable shifts (`VPSLLVD`/`VPSRAVD`/`VPSRLVD`).
                        // Must mask shift counts `& 31` because AVX2 saturates counts >= 32!
                        self.load_v(Xmm::XMM14, sa);
                        let vb = self.read_v(sb, Xmm::XMM15);
                        self.splat_u32(Xmm::XMM0, 31);
                        self.asm.vpand(Xmm::XMM15, vb, Xmm::XMM0);
                        match op {
                            BinaryOp::Shl => self.asm.vpsllvd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                            BinaryOp::Shr => self.asm.vpsravd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                            _ => self.asm.vpsrlvd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15),
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    if b_uniform {
                        self.load_v(Xmm::XMM14, sa);
                        let vb = self.read_v(sb, Xmm::XMM15);
                        self.asm.movd_r_xmm(Reg::RAX, vb);
                        self.asm.and_ri(false, Reg::RAX, 31);
                        self.asm.movd_xmm_r(Xmm::XMM0, Reg::RAX);
                        match op {
                            BinaryOp::Shl => self.asm.pslld_x(Xmm::XMM14, Xmm::XMM0),
                            BinaryOp::Shr => self.asm.psrad_x(Xmm::XMM14, Xmm::XMM0),
                            _ => self.asm.psrld_x(Xmm::XMM14, Xmm::XMM0),
                        }
                        self.commit_v(d, Xmm::XMM14);
                        continue;
                    }
                    // General divergent per-lane shift on baseline SSE4.1.
                    let va = self.read_v(sa, Xmm::XMM14);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, va, lane_i);
                        self.asm.pextrd(Reg::RCX, vb, lane_i);
                        match op {
                            BinaryOp::Shl => self.asm.shl_cl(false, Reg::RAX),
                            BinaryOp::Shr => self.asm.sar_cl(false, Reg::RAX),
                            _ => self.asm.shr_cl(false, Reg::RAX),
                        }
                        self.asm.pinsrd(Xmm::XMM0, Reg::RAX, lane_i);
                    }
                    self.commit_v(d, Xmm::XMM0);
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
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    match intrinsic {
                        Intrinsic::Floor => self.v_round_f(vd, va, round_mode::FLOOR),
                        Intrinsic::Ceil => self.v_round_f(vd, va, round_mode::CEIL),
                        Intrinsic::Round => self.v_round_f(vd, va, round_mode::NEAREST),
                        Intrinsic::Trunc => self.v_round_f(vd, va, round_mode::TRUNC),
                        _ => self.v_sqrt_f(vd, va),
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Fract => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.v_round_f(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
                    self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Abs if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_abs_i(vd, va);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Abs => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.splat_u32(Xmm::XMM15, 0x7FFF_FFFF);
                    self.v_and_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Sign if is_int0 => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM15);
                    self.v_zero(Xmm::XMM14);
                    self.v_cmpgt_i(Xmm::XMM14, va); // 0 > a (-1 if neg)
                    self.v_mov(Xmm::XMM0, va);
                    self.v_zero(Xmm::XMM15);
                    self.v_cmpgt_i(Xmm::XMM0, Xmm::XMM15); // a > 0 (-1 if pos)
                    self.v_sub_i(Xmm::XMM14, Xmm::XMM0); // (-1 if neg) - (-1 if pos)
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Sign => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    self.load_v(Xmm::XMM14, s);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.v_zero(Xmm::XMM15);
                    // XMM0 = (a < 0.0)
                    self.v_mov(Xmm::XMM0, Xmm::XMM14);
                    self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT);
                    self.splat_u32(Xmm::XMM14, (-1.0f32).to_bits());
                    self.v_blendv(Xmm::XMM15, Xmm::XMM14); // -1.0 if < 0 else 0.0
                    // XMM0 = (0.0 < a) = (a > 0.0)
                    self.v_zero(Xmm::XMM0);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                    self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LT);
                    self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                    self.v_blendv(Xmm::XMM15, Xmm::XMM14);
                    self.commit_v(d, Xmm::XMM15);
                }
            }
            Intrinsic::Fma => {
                if self.target.features.fma {
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        let sc = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                        let vb = self.read_v(sb, Xmm::XMM15);
                        let vc = self.read_v(sc, Xmm::XMM0);
                        let vd = match d {
                            VLoc::Reg(r) if r != vb && r != vc => r,
                            _ => Xmm::XMM14,
                        };
                        self.load_v(vd, sa);
                        self.v_fmadd213_f(vd, vb, vc);
                        self.commit_v(d, vd);
                    }
                } else {
                    let addr = crate::entelechy_jit_fmaf as *const () as usize;
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        let sc = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                        let va = self.read_v(sa, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_a_off, va);
                        let vb = self.read_v(sb, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_b_off, vb);
                        let vc = self.read_v(sc, Xmm::XMM14);
                        self.v_store_m(Reg::RSP, self.math_c_off, vc);
                        self.save_ext_xmms(id.0);
                        for lane_i in 0..self.lanes as i32 {
                            let off = lane_i * 4;
                            self.asm
                                .movss_rm(Xmm::XMM0, Reg::RSP, self.math_a_off + off);
                            self.asm
                                .movss_rm(Xmm::XMM1, Reg::RSP, self.math_b_off + off);
                            self.asm
                                .movss_rm(Xmm::XMM2, Reg::RSP, self.math_c_off + off);
                            self.asm.call_abs(addr, Reg::R11);
                            self.asm
                                .movss_mr(Reg::RSP, self.math_a_off + off, Xmm::XMM0);
                        }
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_load_m(vd, Reg::RSP, self.math_a_off);
                        self.commit_v(d, vd);
                    }
                }
            }
            Intrinsic::AddWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_add_i(d, x)),
            Intrinsic::SubWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_sub_i(d, x)),
            Intrinsic::MulWrap => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_mul_i(d, x)),
            Intrinsic::Popcount => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.popcnt(false, Reg::RAX, Reg::RAX);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.popcnt(false, Reg::RAX, Reg::RAX);
                        self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Clz => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_imm32(Reg::RDX, 32);
                        self.asm.bsr(false, Reg::RCX, Reg::RAX);
                        self.asm.xor_ri(false, Reg::RCX, 31);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RDX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.mov_imm32(Reg::RDX, 32);
                        self.asm.bsr(false, Reg::RCX, Reg::RAX);
                        self.asm.xor_ri(false, Reg::RCX, 31);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                        self.asm.pinsrd(Xmm::XMM14, Reg::RDX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Ctz => {
                let va = self.read_v(w[0][0], Xmm::XMM15);
                let has_bmi1 = self.target.features.bmi1;
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        if has_bmi1 {
                            self.asm.tzcnt(false, Reg::RAX, Reg::RAX);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.math_b_off + lane_i * 4,
                                Reg::RAX,
                            );
                        } else {
                            self.asm.mov_imm32(Reg::RDX, 32);
                            self.asm.bsf(false, Reg::RCX, Reg::RAX);
                            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                            self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.math_b_off + lane_i * 4,
                                Reg::RDX,
                            );
                        }
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_mov(Xmm::XMM15, va);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        if has_bmi1 {
                            self.asm.tzcnt(false, Reg::RAX, Reg::RAX);
                            self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                        } else {
                            self.asm.mov_imm32(Reg::RDX, 32);
                            self.asm.bsf(false, Reg::RCX, Reg::RAX);
                            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                            self.asm.cmov(false, Cc::Ne, Reg::RDX, Reg::RCX);
                            self.asm.pinsrd(Xmm::XMM14, Reg::RDX, lane_i);
                        }
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                if self.avx2 {
                    let va = self.read_v(w[0][0], Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, va);
                    let vb = self.read_v(w[1][0], Xmm::XMM0);
                    self.v_store_m(Reg::RSP, self.math_c_off, vb);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off + lane_i * 4);
                        if intrinsic == Intrinsic::Rotl {
                            self.asm.rol_cl(false, Reg::RAX);
                        } else {
                            self.asm.ror_cl(false, Reg::RAX);
                        }
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.load_v(Xmm::XMM15, w[0][0]);
                    self.load_v(Xmm::XMM0, w[1][0]);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM15, lane_i);
                        self.asm.pextrd(Reg::RCX, Xmm::XMM0, lane_i);
                        if intrinsic == Intrinsic::Rotl {
                            self.asm.rol_cl(false, Reg::RAX);
                        } else {
                            self.asm.ror_cl(false, Reg::RAX);
                        }
                        self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM14);
                }
            }
            Intrinsic::Mulhi => {
                self.emit_smul_hi_lo_4s(w[0][0], w[1][0]);
                self.commit_v(dst[0], Xmm::XMM15);
            }
            Intrinsic::Umulhi => {
                self.load_v(Xmm::XMM14, w[0][0]);
                self.load_v(Xmm::XMM15, w[1][0]);
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);
                self.v_muludq(Xmm::XMM14, Xmm::XMM15); // even lanes [lo, hi]
                self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
                self.v_pshufd_inlane(Xmm::XMM0, Xmm::XMM0, 0xF5);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xF5);
                self.v_muludq(Xmm::XMM0, Xmm::XMM15); // odd lanes [lo, hi]
                self.v_shufps_inlane(Xmm::XMM14, Xmm::XMM0, 0xDD);
                self.v_pshufd_inlane(Xmm::XMM14, Xmm::XMM14, 0xD8);
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                self.load_v(Xmm::XMM14, w[0][0]);
                self.load_v(Xmm::XMM15, w[1][0]);
                // Mask `b == 0` lanes to `1` so x86 `DIV` never raises hardware `#DE`!
                self.v_zero(Xmm::XMM0);
                self.v_cmpeq_i(Xmm::XMM0, Xmm::XMM15); // b == 0
                if !safe {
                    self.v_mov(Xmm::XMM14, Xmm::XMM0);
                    self.record_trap_mask(Xmm::XMM14);
                    self.load_v(Xmm::XMM14, w[0][0]);
                }
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.splat_u32(Xmm::XMM14, 1);
                self.v_blendv(Xmm::XMM15, Xmm::XMM14); // safe divisor in XMM15
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RSP, self.math_c_off + lane_i * 4);
                        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                        self.asm.div(false, Reg::RCX);
                        let res = if intrinsic == Intrinsic::Udiv {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, res);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM0);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                } else {
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.pextrd(Reg::RCX, Xmm::XMM15, lane_i);
                        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                        self.asm.div(false, Reg::RCX);
                        let res = if intrinsic == Intrinsic::Udiv {
                            Reg::RAX
                        } else {
                            Reg::RDX
                        };
                        self.asm.pinsrd(Xmm::XMM0, res, lane_i);
                    }
                    self.commit_v(dst[0], Xmm::XMM0);
                }
            }
            Intrinsic::Ult => {
                self.splat_u32(Xmm::XMM0, 0x8000_0000);
                self.load_v(Xmm::XMM14, w[1][0]); // b
                self.load_v(Xmm::XMM15, w[0][0]); // a
                self.v_xor(Xmm::XMM14, Xmm::XMM0);
                self.v_xor(Xmm::XMM15, Xmm::XMM0);
                self.v_cmpgt_i(Xmm::XMM14, Xmm::XMM15); // b >_u a
                if !self.mask_bools[id.0 as usize] {
                    self.v_ushr_i(Xmm::XMM14, 31);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Intrinsic::Min if is_int0 => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_min_si(d, x)),
            Intrinsic::Max if is_int0 => self.zip2(&w[0], &w[1], dst, |s, d, x| s.v_max_si(d, x)),
            Intrinsic::Min => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.emit_fminmax_4s(false, sa, sb);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Max => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.emit_fminmax_4s(true, sa, sb);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Clamp if is_int0 => {
                for (k, &d) in dst.iter().enumerate() {
                    let sv = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let slo = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let shi = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM14, sv);
                    let vlo = self.read_v(slo, Xmm::XMM15);
                    self.v_max_si(Xmm::XMM14, vlo);
                    let vhi = self.read_v(shi, Xmm::XMM15);
                    self.v_min_si(Xmm::XMM14, vhi);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Clamp => {
                for (k, &d) in dst.iter().enumerate() {
                    let sv = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let slo = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let shi = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.emit_fminmax_4s(true, sv, slo);
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(false, VLoc::Stack(self.math_b_off), shi);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Mix => {
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let st = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM14, sa);
                    self.load_v(Xmm::XMM15, sb);
                    let vt = self.read_v(st, Xmm::XMM0);
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM14);
                    self.v_mul_f(Xmm::XMM15, vt);
                    self.v_add_f(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Step => {
                for (k, &d) in dst.iter().enumerate() {
                    let sedge = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sx = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    self.load_v(Xmm::XMM0, sedge);
                    let vx = self.read_v(sx, Xmm::XMM15);
                    self.v_cmp_f(Xmm::XMM0, vx, cmp_ps::LE); // edge <= x (false for NaN)
                    self.v_zero(Xmm::XMM14);
                    self.splat_u32(Xmm::XMM15, 1.0f32.to_bits());
                    self.v_blendv(Xmm::XMM14, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM14);
                }
            }
            Intrinsic::Smoothstep => {
                for (k, &d) in dst.iter().enumerate() {
                    let slo = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let shi = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let sx = if w[2].len() == 1 { w[2][0] } else { w[2][k] };
                    self.load_v(Xmm::XMM0, slo);
                    self.load_v(Xmm::XMM15, shi);
                    self.load_v(Xmm::XMM14, sx);
                    self.v_sub_f(Xmm::XMM14, Xmm::XMM0);
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM0);
                    self.v_div_f(Xmm::XMM14, Xmm::XMM15); // t
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(true, VLoc::Stack(self.math_b_off), VLoc::Const32(0));
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    self.emit_fminmax_4s(
                        false,
                        VLoc::Stack(self.math_b_off),
                        VLoc::Const32(1.0f32.to_bits()),
                    );
                    // XMM14 = t clamped; compute t * t * (3.0 - 2.0 * t).
                    self.v_mov(Xmm::XMM0, Xmm::XMM14);
                    self.v_mul_f(Xmm::XMM0, Xmm::XMM14); // t*t
                    self.splat_u32(Xmm::XMM15, 2.0f32.to_bits());
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15); // 2*t
                    self.splat_u32(Xmm::XMM15, 3.0f32.to_bits());
                    self.v_sub_f(Xmm::XMM15, Xmm::XMM14); // 3 - 2*t
                    self.v_mul_f(Xmm::XMM0, Xmm::XMM15);
                    self.commit_v(d, Xmm::XMM0);
                }
            }
            Intrinsic::ToFloat => {
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    if matches!(
                        self.types[args[0].0 as usize].scalar(),
                        Some(Type::Int | Type::Bool)
                    ) {
                        self.v_cvtdq2ps(vd, va);
                    } else {
                        self.v_mov(vd, va);
                    }
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::ToInt => {
                let from_float = self.types[args[0].0 as usize].is_float_kind();
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    if from_float {
                        self.load_v(Xmm::XMM14, s);
                        self.emit_fcvtzs_4s();
                        self.commit_v(d, Xmm::XMM14);
                    } else {
                        let va = self.read_v(s, Xmm::XMM14);
                        self.commit_v(d, va);
                    }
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
                    let addr = scalar_unary_addr(intrinsic);
                    for (&d, &s) in dst.iter().zip(&w[0]) {
                        self.load_v(Xmm::XMM0, s);
                        self.save_ext_xmms(id.0);
                        self.asm.call_abs(addr, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr8 = self.avx2.then(|| unary8_addr(intrinsic)).flatten();
                let addr4 = unary4_addr(intrinsic);
                let a0 = if self.target.win64 {
                    Reg::RCX
                } else {
                    Reg::RDI
                };
                for (&d, &s) in dst.iter().zip(&w[0]) {
                    let va = self.read_v(s, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    if let Some(a8) = addr8 {
                        self.asm.call_abs(a8, Reg::R11);
                    } else {
                        self.asm.call_abs(addr4, Reg::R11);
                        if self.avx2 {
                            self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                            self.asm.call_abs(addr4, Reg::R11);
                        }
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let both_uniform =
                    self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                if both_uniform {
                    let addr = if intrinsic == Intrinsic::Pow {
                        crate::entelechy_jit_powf as *const () as usize
                    } else {
                        crate::entelechy_jit_atan2f as *const () as usize
                    };
                    for (k, &d) in dst.iter().enumerate() {
                        let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                        let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                        self.load_v(Xmm::XMM0, sa);
                        self.load_v(Xmm::XMM15, sb);
                        self.save_ext_xmms(id.0);
                        self.asm.movaps_rr(Xmm::XMM1, Xmm::XMM15);
                        self.asm.call_abs(addr, Reg::R11);
                        self.restore_ext_xmms(id.0);
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_bcast_lane0(vd, Xmm::XMM0);
                        self.commit_v(d, vd);
                    }
                    return;
                }
                let addr = if intrinsic == Intrinsic::Pow {
                    crate::entelechy_jit_pow4f as *const () as usize
                } else {
                    crate::entelechy_jit_atan2_4f as *const () as usize
                };
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                for (k, &d) in dst.iter().enumerate() {
                    let sa = if w[0].len() == 1 { w[0][0] } else { w[0][k] };
                    let sb = if w[1].len() == 1 { w[1][0] } else { w[1][k] };
                    let va = self.read_v(sa, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, va);
                    let vb = self.read_v(sb, Xmm::XMM15);
                    self.v_store_m(Reg::RSP, self.math_b_off, vb);
                    self.save_ext_xmms(id.0);
                    self.asm.lea(a0, Reg::RSP, self.math_a_off);
                    self.asm.lea(a1, Reg::RSP, self.math_b_off);
                    self.asm.call_abs(addr, Reg::R11);
                    if self.avx2 {
                        self.asm.lea(a0, Reg::RSP, self.math_a_off + 16);
                        self.asm.lea(a1, Reg::RSP, self.math_b_off + 16);
                        self.asm.call_abs(addr, Reg::R11);
                    }
                    self.restore_ext_xmms(id.0);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_a_off);
                    self.commit_v(d, vd);
                }
            }
            _ => unreachable!("ineligible intrinsic"),
        }
    }
}
