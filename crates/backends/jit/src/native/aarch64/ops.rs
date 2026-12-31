//! AArch64 scalar operation, intrinsic, and field I/O lowering for [`Fx`].

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{BinaryOp, Instruction, Intrinsic, Op, Step, UnaryOp, ValueId};

use super::asm::{Asm, Cond, Reg, VReg};
use super::compile::{Fx, port_encoding};
use super::regalloc::{
    Loc, commit_fpr, commit_gpr, dst_fpr, dst_gpr, emit_parallel_moves, load_fpr, load_gpr,
    read_fpr, read_gpr, store_fpr, store_gpr,
};
use crate::failure;
use crate::layout::{self, Lane, holds_wide};
use crate::native::analysis::{SignedDivMagic, signed_div_magic};
use crate::offsets;

/// Emits `Op::Unary` (`Neg`, `Not`).
pub(crate) fn emit_unary(
    fx: &mut Fx<'_>,
    id: ValueId,
    op: UnaryOp,
    a: ValueId,
    dst_locs: &[(Loc, Lane)],
) {
    let a_ty = fx.types[a.0 as usize];
    let a_locs = fx.plan.values[a.0 as usize].clone();
    match op {
        UnaryOp::Neg if a_ty.is_int_kind() => {
            let safe = fx.safety.no_overflow_int.contains(&id);
            if safe {
                fx.elided_checks += 1;
            }
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&a_locs) {
                let wide = lane.is_wide();
                let ra = read_gpr(fx.asm, s, lane, Reg::X0);
                let rd = dst_gpr(d, Reg::X0);
                if safe {
                    fx.asm.neg(wide, rd, ra);
                } else {
                    fx.asm.negs(wide, rd, ra);
                    fx.emit_fail_if_cond(Cond::Vs, failure::OVERFLOW);
                }
                commit_gpr(fx.asm, d, rd, lane);
            }
        }
        UnaryOp::Neg => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&a_locs) {
                let va = read_fpr(fx.asm, s, lane, VReg::V28);
                let vd = dst_fpr(d, VReg::V28);
                fx.asm.fneg(lane.is_wide(), vd, va);
                commit_fpr(fx.asm, d, vd, lane);
            }
        }
        UnaryOp::Not => {
            let (s, s_lane) = a_locs[0];
            let ra = read_gpr(fx.asm, s, s_lane, Reg::X0);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            fx.asm.cmp_imm(false, ra, 0);
            fx.asm.cset(false, rd, Cond::Eq);
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }
    }
}

/// Emits `Op::Binary` for scalars, vectors, matrices, and structs.
pub(crate) fn emit_binary(
    fx: &mut Fx<'_>,
    id: ValueId,
    op: BinaryOp,
    a: ValueId,
    b: ValueId,
    dst_locs: &[(Loc, Lane)],
) {
    let ta = fx.types[a.0 as usize];
    let tb = fx.types[b.0 as usize];
    let wa = fx.plan.values[a.0 as usize].clone();
    let wb = fx.plan.values[b.0 as usize].clone();
    let int_like = ta.is_int_kind() || tb.is_int_kind();

    match op {
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul if int_like => {
            let safe = fx.safety.no_overflow_int.contains(&id);
            if safe {
                fx.elided_checks += 1;
            }
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                if safe {
                    // Immediate fast-paths for 32-bit `a + imm12` / `a - imm12` and power-of-2 `Mul`!
                    if !wide && matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                        let imm_pair = match (sa, sb) {
                            (_, Loc::Const32(bits)) => Some((sa, bits as i32, op)),
                            (Loc::Const32(bits), _) if op == BinaryOp::Add => {
                                Some((sb, bits as i32, BinaryOp::Add))
                            }
                            _ => None,
                        };
                        if let Some((sv, imm, eff_op)) = imm_pair {
                            let ra = read_gpr(fx.asm, sv, la, Reg::X0);
                            let rd = dst_gpr(d, Reg::X0);
                            if (0..4096).contains(&imm) {
                                if eff_op == BinaryOp::Add {
                                    fx.asm.add_imm(false, rd, ra, imm as u32);
                                } else {
                                    fx.asm.sub_imm(false, rd, ra, imm as u32);
                                }
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            } else if (-4095..0).contains(&imm) {
                                let abs = (-imm) as u32;
                                if eff_op == BinaryOp::Add {
                                    fx.asm.sub_imm(false, rd, ra, abs);
                                } else {
                                    fx.asm.add_imm(false, rd, ra, abs);
                                }
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                        }
                    }
                    if !wide && op == BinaryOp::Mul {
                        let pow2 = match (sa, sb) {
                            (_, Loc::Const32(b))
                                if b > 0 && b <= (1 << 30) && b.is_power_of_two() =>
                            {
                                Some((sa, b.trailing_zeros()))
                            }
                            (Loc::Const32(a), _)
                                if a > 0 && a <= (1 << 30) && a.is_power_of_two() =>
                            {
                                Some((sb, a.trailing_zeros()))
                            }
                            _ => None,
                        };
                        if let Some((sv, sh)) = pow2 {
                            let ra = read_gpr(fx.asm, sv, la, Reg::X0);
                            let rd = dst_gpr(d, Reg::X0);
                            if sh == 0 {
                                if rd != ra {
                                    fx.asm.mov(false, rd, ra);
                                }
                            } else {
                                fx.asm.lsl_imm(false, rd, ra, sh);
                            }
                            commit_gpr(fx.asm, d, rd, la);
                            return;
                        }
                    }
                    let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                    let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                    let rd = dst_gpr(d, Reg::X0);
                    match op {
                        BinaryOp::Add => fx.asm.add(wide, rd, ra, rb),
                        BinaryOp::Sub => fx.asm.sub(wide, rd, ra, rb),
                        _ => fx.asm.mul(wide, rd, ra, rb),
                    }
                    commit_gpr(fx.asm, d, rd, la);
                } else {
                    if !wide && matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                        let imm_pair = match (sa, sb) {
                            (_, Loc::Const32(bits)) => Some((sa, bits as i32, op)),
                            (Loc::Const32(bits), _) if op == BinaryOp::Add => {
                                Some((sb, bits as i32, BinaryOp::Add))
                            }
                            _ => None,
                        };
                        if let Some((sv, imm, eff_op)) = imm_pair {
                            if (0..4096).contains(&imm) {
                                let ra = read_gpr(fx.asm, sv, la, Reg::X0);
                                let rd = dst_gpr(d, Reg::X0);
                                if eff_op == BinaryOp::Add {
                                    fx.asm.adds_imm(false, rd, ra, imm as u32);
                                } else {
                                    fx.asm.subs_imm(false, rd, ra, imm as u32);
                                }
                                fx.emit_fail_if_cond(Cond::Vs, failure::OVERFLOW);
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            } else if (-4095..0).contains(&imm) {
                                let ra = read_gpr(fx.asm, sv, la, Reg::X0);
                                let rd = dst_gpr(d, Reg::X0);
                                let abs = (-imm) as u32;
                                if eff_op == BinaryOp::Add {
                                    fx.asm.subs_imm(false, rd, ra, abs);
                                } else {
                                    fx.asm.adds_imm(false, rd, ra, abs);
                                }
                                fx.emit_fail_if_cond(Cond::Vs, failure::OVERFLOW);
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                        }
                    }
                    let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                    let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                    let rd = dst_gpr(d, Reg::X0);
                    match op {
                        BinaryOp::Add => {
                            fx.asm.adds(wide, rd, ra, rb);
                            fx.emit_fail_if_cond(Cond::Vs, failure::OVERFLOW);
                        }
                        BinaryOp::Sub => {
                            fx.asm.subs(wide, rd, ra, rb);
                            fx.emit_fail_if_cond(Cond::Vs, failure::OVERFLOW);
                        }
                        _ if !wide => {
                            fx.asm.smull(Reg::X2, ra, rb);
                            fx.asm.cmp_sxtw(Reg::X2, Reg::X2);
                            fx.emit_fail_if_cond(Cond::Ne, failure::OVERFLOW);
                            fx.asm.mov(false, rd, Reg::X2);
                        }
                        _ => {
                            fx.asm.mul(true, Reg::X2, ra, rb);
                            fx.asm.smulh(Reg::X3, ra, rb);
                            fx.asm.cmp_asr63(Reg::X3, Reg::X2);
                            fx.emit_fail_if_cond(Cond::Ne, failure::OVERFLOW);
                            fx.asm.mov(true, rd, Reg::X2);
                        }
                    }
                    commit_gpr(fx.asm, d, rd, la);
                }
            });
        }

        BinaryOp::Div | BinaryOp::Rem if int_like => {
            let safe = fx.safety.safe_div_rem.contains(&id);
            if safe {
                fx.elided_checks += 1;
            }
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                if !wide && let Loc::Const32(bits) = sb {
                    let divisor = bits as i32;
                    if divisor == 1 {
                        if op == BinaryOp::Div {
                            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                            commit_gpr(fx.asm, d, ra, la);
                        } else {
                            let rd = dst_gpr(d, Reg::X0);
                            fx.asm.mov_imm32(rd, 0);
                            commit_gpr(fx.asm, d, rd, la);
                        }
                        return;
                    }
                    if let Some(recipe) = signed_div_magic(divisor) {
                        load_gpr(fx.asm, Reg::X0, sa, la);
                        match recipe {
                            SignedDivMagic::Pow2Pos { shift } => {
                                fx.asm.asr_imm(false, Reg::X1, Reg::X0, 31);
                                fx.asm.lsr_imm(false, Reg::X1, Reg::X1, 32 - shift);
                                fx.asm.add(false, Reg::X1, Reg::X0, Reg::X1);
                                fx.asm.asr_imm(false, Reg::X1, Reg::X1, shift);
                                if op == BinaryOp::Rem {
                                    fx.asm.lsl_imm(false, Reg::X2, Reg::X1, shift);
                                    fx.asm.sub(false, Reg::X1, Reg::X0, Reg::X2);
                                }
                            }
                            SignedDivMagic::Pow2Neg { shift } => {
                                fx.asm.asr_imm(false, Reg::X1, Reg::X0, 31);
                                fx.asm.lsr_imm(false, Reg::X1, Reg::X1, 32 - shift);
                                fx.asm.add(false, Reg::X1, Reg::X0, Reg::X1);
                                fx.asm.asr_imm(false, Reg::X1, Reg::X1, shift);
                                if op == BinaryOp::Div {
                                    fx.asm.neg(false, Reg::X1, Reg::X1);
                                } else {
                                    fx.asm.lsl_imm(false, Reg::X2, Reg::X1, shift);
                                    fx.asm.sub(false, Reg::X1, Reg::X0, Reg::X2);
                                }
                            }
                            SignedDivMagic::Magic {
                                multiplier,
                                shift,
                                add_dividend,
                                sub_dividend,
                            } => {
                                fx.asm.mov_imm32(Reg::X1, multiplier as u32);
                                fx.asm.smull(Reg::X1, Reg::X0, Reg::X1);
                                fx.asm.lsr_imm(true, Reg::X1, Reg::X1, 32);
                                if add_dividend {
                                    fx.asm.add(false, Reg::X1, Reg::X1, Reg::X0);
                                }
                                if sub_dividend {
                                    fx.asm.sub(false, Reg::X1, Reg::X1, Reg::X0);
                                }
                                if shift > 0 {
                                    fx.asm.asr_imm(false, Reg::X1, Reg::X1, shift);
                                }
                                fx.asm.lsr_imm(false, Reg::X2, Reg::X1, 31);
                                fx.asm.add(false, Reg::X1, Reg::X1, Reg::X2);
                                if op == BinaryOp::Rem {
                                    fx.asm.mov_imm32(Reg::X2, divisor as u32);
                                    fx.asm.msub(false, Reg::X1, Reg::X1, Reg::X2, Reg::X0);
                                }
                            }
                        }
                        store_gpr(fx.asm, d, Reg::X1, la);
                        return;
                    }
                }
                load_gpr(fx.asm, Reg::X0, sa, la);
                load_gpr(fx.asm, Reg::X1, sb, la);
                if !safe {
                    // Check `b == 0`.
                    let nz = fx.asm.label();
                    fx.asm.cbnz(wide, Reg::X1, nz);
                    fx.emit_record_failure_inline(failure::DIVISION_BY_ZERO);
                    fx.asm.mov_imm32(Reg::X1, 1);
                    fx.asm.bind(nz);

                    // Check `a == MIN && b == -1`.
                    let not_ovf = fx.asm.label();
                    fx.asm.cmn_imm(wide, Reg::X1, 1);
                    fx.asm.b_cond(Cond::Ne, not_ovf);
                    if wide {
                        fx.asm.mov_imm64(Reg::X2, i64::MIN as u64);
                    } else {
                        fx.asm.mov_imm32(Reg::X2, i32::MIN as u32);
                    }
                    fx.asm.cmp(wide, Reg::X0, Reg::X2);
                    fx.asm.b_cond(Cond::Ne, not_ovf);
                    fx.emit_record_failure_inline(failure::OVERFLOW);
                    fx.asm.mov_imm32(Reg::X1, 1);
                    fx.asm.bind(not_ovf);
                }
                if op == BinaryOp::Div {
                    fx.asm.sdiv(wide, Reg::X0, Reg::X0, Reg::X1);
                } else {
                    fx.asm.sdiv(wide, Reg::X2, Reg::X0, Reg::X1);
                    fx.asm.msub(wide, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
                }
                store_gpr(fx.asm, d, Reg::X0, la);
            });
        }

        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                let va = read_fpr(fx.asm, sa, la, VReg::V28);
                let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                let vd = dst_fpr(d, VReg::V28);
                match op {
                    BinaryOp::Add => fx.asm.fadd(wide, vd, va, vb),
                    BinaryOp::Sub => fx.asm.fsub(wide, vd, va, vb),
                    BinaryOp::Mul => fx.asm.fmul(wide, vd, va, vb),
                    _ => fx.asm.fdiv(wide, vd, va, vb),
                }
                commit_fpr(fx.asm, d, vd, la);
            });
        }

        BinaryOp::Rem => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                emit_parallel_moves(
                    fx.asm,
                    &[(Loc::Fpr(VReg::V0), sa, la), (Loc::Fpr(VReg::V1), sb, la)],
                );
                let addr = if la.is_wide() {
                    crate::entelechy_jit_fmod as *const () as usize
                } else {
                    crate::entelechy_jit_fmodf as *const () as usize
                };
                fx.asm.call_abs(addr);
                store_fpr(fx.asm, d, VReg::V0, la);
            });
        }

        BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
            let (sa, la) = wa[0];
            let (sb, _) = wb[0];
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            if ta.is_int_kind() {
                let cond = emit_int_cmp(fx.asm, op, sa, sb, la);
                fx.asm.cset(false, rd, cond);
            } else {
                let va = read_fpr(fx.asm, sa, la, VReg::V28);
                if !la.is_wide() && sb == Loc::Const32(0) {
                    fx.asm.fcmp_zero(false, va);
                } else {
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    fx.asm.fcmp(la.is_wide(), va, vb);
                }
                // NaN-safe float condition codes (`Mi` for `<`, `Ls` for `<=`).
                let cond = match op {
                    BinaryOp::Less => Cond::Mi,
                    BinaryOp::LessEqual => Cond::Ls,
                    BinaryOp::Greater => Cond::Gt,
                    _ => Cond::Ge,
                };
                fx.asm.cset(false, rd, cond);
            }
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        BinaryOp::Equal | BinaryOp::NotEqual => {
            if wa.len() == 1 {
                let (sa, la) = wa[0];
                let (sb, _) = wb[0];
                let rd = dst_gpr(dst_locs[0].0, Reg::X0);
                let cond = if la.is_float() {
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    if !la.is_wide() && sb == Loc::Const32(0) {
                        fx.asm.fcmp_zero(false, va);
                    } else {
                        let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                        fx.asm.fcmp(la.is_wide(), va, vb);
                    }
                    if op == BinaryOp::Equal {
                        Cond::Eq
                    } else {
                        Cond::Ne
                    }
                } else {
                    emit_int_cmp(fx.asm, op, sa, sb, la)
                };
                fx.asm.cset(false, rd, cond);
                commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
                return;
            }
            fx.asm.mov_imm32(Reg::X2, 1);
            for (&(sa, la), &(sb, _)) in wa.iter().zip(&wb) {
                if la.is_float() {
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    fx.asm.fcmp(la.is_wide(), va, vb);
                } else {
                    let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                    let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                    fx.asm.cmp(la.is_wide(), ra, rb);
                }
                fx.asm.cset(false, Reg::X0, Cond::Eq);
                fx.asm.and(false, Reg::X2, Reg::X2, Reg::X0);
            }
            if op == BinaryOp::NotEqual {
                fx.asm.eor_one(false, Reg::X2, Reg::X2);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::X2, Lane::I32);
        }

        BinaryOp::And | BinaryOp::Or => {
            let (sa, la) = wa[0];
            let (sb, _) = wb[0];
            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
            let rb = read_gpr(fx.asm, sb, la, Reg::X1);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            if op == BinaryOp::And {
                fx.asm.and(false, rd, ra, rb);
            } else {
                fx.asm.orr(false, rd, ra, rb);
            }
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                if !wide {
                    let imm_pair = match (sa, sb) {
                        (_, Loc::Const32(mask)) => Some((sa, mask)),
                        (Loc::Const32(mask), _) => Some((sb, mask)),
                        _ => None,
                    };
                    if let Some((sv, mask)) = imm_pair
                        && let Some((immr, imms)) = Asm::encode_bitmask_imm32(mask)
                    {
                        let ra = read_gpr(fx.asm, sv, la, Reg::X0);
                        let rd = dst_gpr(d, Reg::X0);
                        match op {
                            BinaryOp::BitAnd => fx.asm.and_imm32(rd, ra, immr, imms),
                            BinaryOp::BitOr => fx.asm.orr_imm32(rd, ra, immr, imms),
                            _ => fx.asm.eor_imm32(rd, ra, immr, imms),
                        }
                        commit_gpr(fx.asm, d, rd, la);
                        return;
                    }
                }
                let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                let rd = dst_gpr(d, Reg::X0);
                match op {
                    BinaryOp::BitAnd => fx.asm.and(wide, rd, ra, rb),
                    BinaryOp::BitOr => fx.asm.orr(wide, rd, ra, rb),
                    _ => fx.asm.eor(wide, rd, ra, rb),
                }
                commit_gpr(fx.asm, d, rd, la);
            });
        }

        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, lb), (d, _)| {
                let wide = la.is_wide();
                let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                let rd = dst_gpr(d, Reg::X0);
                if !wide && let Loc::Const32(bits) = sb {
                    let sh = bits & 31;
                    match op {
                        BinaryOp::Shl => fx.asm.lsl_imm(false, rd, ra, sh),
                        BinaryOp::Shr => fx.asm.asr_imm(false, rd, ra, sh),
                        _ => fx.asm.lsr_imm(false, rd, ra, sh),
                    }
                    commit_gpr(fx.asm, d, rd, la);
                    return;
                }
                let rb = read_gpr(fx.asm, sb, lb, Reg::X1);
                // ARM64 LSLV/ASRV/LSRV mask shift count modulo 32 (W) / 64 (X) in hardware.
                match op {
                    BinaryOp::Shl => fx.asm.lslv(wide, rd, ra, rb),
                    BinaryOp::Shr => fx.asm.asrv(wide, rd, ra, rb),
                    _ => fx.asm.lsrv(wide, rd, ra, rb),
                }
                commit_gpr(fx.asm, d, rd, la);
            });
        }
    }
}

/// Emits an integer `CMP` / `CMN` (folding immediate operands in `-4095..4096`
/// on either side) and returns the [`Cond`] for `op`.
fn emit_int_cmp(asm: &mut Asm, op: BinaryOp, sa: Loc, sb: Loc, la: Lane) -> Cond {
    let mut eff_op = op;
    let mut lhs = sa;
    let mut rhs = sb;
    if !la.is_wide() && matches!(lhs, Loc::Const32(_)) && !matches!(rhs, Loc::Const32(_)) {
        std::mem::swap(&mut lhs, &mut rhs);
        eff_op = match op {
            BinaryOp::Less => BinaryOp::Greater,
            BinaryOp::LessEqual => BinaryOp::GreaterEqual,
            BinaryOp::Greater => BinaryOp::Less,
            BinaryOp::GreaterEqual => BinaryOp::LessEqual,
            other => other,
        };
    }
    let ra = read_gpr(asm, lhs, la, Reg::X0);
    if !la.is_wide()
        && let Loc::Const32(bits) = rhs
    {
        let imm = bits as i32;
        if (0..4096).contains(&imm) {
            asm.cmp_imm(false, ra, imm as u32);
        } else if (-4095..0).contains(&imm) {
            asm.cmn_imm(false, ra, (-imm) as u32);
        } else {
            let rb = read_gpr(asm, rhs, la, Reg::X1);
            asm.cmp(false, ra, rb);
        }
    } else {
        let rb = read_gpr(asm, rhs, la, Reg::X1);
        asm.cmp(la.is_wide(), ra, rb);
    }
    match eff_op {
        BinaryOp::Less => Cond::Lt,
        BinaryOp::LessEqual => Cond::Le,
        BinaryOp::Greater => Cond::Gt,
        BinaryOp::GreaterEqual => Cond::Ge,
        BinaryOp::Equal => Cond::Eq,
        _ => Cond::Ne,
    }
}

/// Returns `true` when `inst` is a single-lane comparison or logical `Not`
/// whose condition flags can be emitted directly into NZCV via [`emit_compare_flags`].
pub(crate) fn is_fusable_cond(fx: &Fx<'_>, inst: &Instruction) -> bool {
    match &inst.op {
        Op::Binary(
            BinaryOp::Less
            | BinaryOp::LessEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterEqual
            | BinaryOp::Equal
            | BinaryOp::NotEqual,
            a,
            _,
        ) => fx.plan.values[a.0 as usize].len() == 1,
        Op::Intrinsic(Intrinsic::Ult, _) | Op::Unary(UnaryOp::Not, _) => true,
        _ => false,
    }
}

/// Emits `CMP` / `FCMP` / `TST` setting ARM64 NZCV flags for `cond_inst` (which
/// must satisfy [`is_fusable_cond`]) and returns the [`Cond`] that holds when
/// `cond_inst` evaluates to `true`.
///
/// When `prev_bitand` is `Some((bitand_id, x, mask))` and `cond_inst` tests
/// `bitand_id == 0` / `bitand_id != 0`, emits a single `TST` directly on `(x, mask)`.
pub(crate) fn emit_compare_flags(
    fx: &mut Fx<'_>,
    cond_inst: &Instruction,
    prev_bitand: Option<(ValueId, ValueId, ValueId)>,
) -> Cond {
    match &cond_inst.op {
        Op::Unary(UnaryOp::Not, a) => {
            let (sa, la) = fx.plan.values[a.0 as usize][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
            fx.asm.cmp_imm(false, ra, 0);
            Cond::Eq
        }
        Op::Intrinsic(Intrinsic::Ult, args) => {
            let (sa, la) = fx.plan.values[args[0].0 as usize][0];
            let (sb, _) = fx.plan.values[args[1].0 as usize][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
            if !la.is_wide()
                && let Loc::Const32(bits) = sb
                && (0..4096).contains(&(bits as i32))
            {
                fx.asm.cmp_imm(false, ra, bits);
            } else {
                let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                fx.asm.cmp(la.is_wide(), ra, rb);
            }
            Cond::Lo
        }
        Op::Binary(op, a, b) => {
            let ta = fx.types[a.0 as usize];
            let (sa, la) = fx.plan.values[a.0 as usize][0];
            let (sb, _) = fx.plan.values[b.0 as usize][0];
            // Fold `(x & mask) == 0` / `(x & mask) != 0` into 1-instruction `TST`!
            if matches!(op, BinaryOp::Equal | BinaryOp::NotEqual)
                && let Some((ba_id, bx, bm)) = prev_bitand
            {
                let matched = (*a == ba_id && sb == Loc::Const32(0))
                    || (*b == ba_id && sa == Loc::Const32(0));
                if matched {
                    let (sx, lx) = fx.plan.values[bx.0 as usize][0];
                    let (sm, _) = fx.plan.values[bm.0 as usize][0];
                    let wide = lx.is_wide();
                    if !wide {
                        let imm_pair = match (sx, sm) {
                            (_, Loc::Const32(m)) => Some((sx, m)),
                            (Loc::Const32(m), _) => Some((sm, m)),
                            _ => None,
                        };
                        if let Some((sv, mask)) = imm_pair
                            && let Some((immr, imms)) = Asm::encode_bitmask_imm32(mask)
                        {
                            let rx = read_gpr(fx.asm, sv, lx, Reg::X0);
                            fx.asm.tst_imm32(rx, immr, imms);
                            return if *op == BinaryOp::Equal {
                                Cond::Eq
                            } else {
                                Cond::Ne
                            };
                        }
                    }
                    let rx = read_gpr(fx.asm, sx, lx, Reg::X0);
                    let rm = read_gpr(fx.asm, sm, lx, Reg::X1);
                    fx.asm.tst(wide, rx, rm);
                    return if *op == BinaryOp::Equal {
                        Cond::Eq
                    } else {
                        Cond::Ne
                    };
                }
            }
            if la.is_float() {
                let va = read_fpr(fx.asm, sa, la, VReg::V28);
                if !la.is_wide() && sb == Loc::Const32(0) {
                    fx.asm.fcmp_zero(false, va);
                } else {
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    fx.asm.fcmp(la.is_wide(), va, vb);
                }
                match op {
                    BinaryOp::Less => Cond::Mi,
                    BinaryOp::LessEqual => Cond::Ls,
                    BinaryOp::Greater => Cond::Gt,
                    BinaryOp::GreaterEqual => Cond::Ge,
                    BinaryOp::Equal => Cond::Eq,
                    _ => Cond::Ne,
                }
            } else {
                let _ = ta;
                emit_int_cmp(fx.asm, *op, sa, sb, la)
            }
        }
        _ => unreachable!("is_fusable_cond checked"),
    }
}

/// Emits `Op::Intrinsic`.
pub(crate) fn emit_intrinsic(
    fx: &mut Fx<'_>,
    intrinsic: Intrinsic,
    args: &[ValueId],
    dst_locs: &[(Loc, Lane)],
) {
    let w: Vec<Vec<(Loc, Lane)>> = args
        .iter()
        .map(|a| fx.plan.values[a.0 as usize].clone())
        .collect();
    let is_int0 = fx.types[args[0].0 as usize].is_int_kind();

    match intrinsic {
        Intrinsic::Floor
        | Intrinsic::Ceil
        | Intrinsic::Round
        | Intrinsic::Trunc
        | Intrinsic::Sqrt => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                let va = read_fpr(fx.asm, s, lane, VReg::V28);
                let vd = dst_fpr(d, VReg::V28);
                match intrinsic {
                    Intrinsic::Floor => fx.asm.frintm(wide, vd, va),
                    Intrinsic::Ceil => fx.asm.frintp(wide, vd, va),
                    Intrinsic::Round => fx.asm.frintn(wide, vd, va),
                    Intrinsic::Trunc => fx.asm.frintz(wide, vd, va),
                    _ => fx.asm.fsqrt(wide, vd, va),
                }
                commit_fpr(fx.asm, d, vd, lane);
            }
        }

        Intrinsic::Fract => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                let va = read_fpr(fx.asm, s, lane, VReg::V28);
                fx.asm.frintm(wide, VReg::V29, va);
                let vd = dst_fpr(d, VReg::V28);
                fx.asm.fsub(wide, vd, va, VReg::V29);
                commit_fpr(fx.asm, d, vd, lane);
            }
        }

        Intrinsic::Abs if is_int0 => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                let ra = read_gpr(fx.asm, s, lane, Reg::X0);
                let rd = dst_gpr(d, Reg::X0);
                fx.asm.cmp_imm(wide, ra, 0);
                // Wrapping abs (MIN stays MIN): `csneg d, x, x, ge`.
                fx.asm.csneg(wide, rd, ra, ra, Cond::Ge);
                commit_gpr(fx.asm, d, rd, lane);
            }
        }

        Intrinsic::Abs => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let va = read_fpr(fx.asm, s, lane, VReg::V28);
                let vd = dst_fpr(d, VReg::V28);
                fx.asm.fabs(lane.is_wide(), vd, va);
                commit_fpr(fx.asm, d, vd, lane);
            }
        }

        Intrinsic::Sign if is_int0 => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_gpr(fx.asm, Reg::X0, s, lane);
                fx.asm.mov_imm32(Reg::X1, 1);
                if wide {
                    fx.asm.mov_imm64(Reg::X2, (-1i64) as u64);
                } else {
                    fx.asm.mov_imm32(Reg::X2, (-1i32) as u32);
                }
                fx.asm.cmp_imm(wide, Reg::X0, 0);
                fx.asm.csel(wide, Reg::X3, Reg::X2, Reg::XZR, Cond::Lt);
                fx.asm.csel(wide, Reg::X0, Reg::X1, Reg::X3, Cond::Gt);
                store_gpr(fx.asm, d, Reg::X0, lane);
            }
        }

        Intrinsic::Sign => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_fpr(fx.asm, VReg::V28, s, lane);
                if wide {
                    fx.asm.fmov_imm64(VReg::V29, 0.0f64.to_bits());
                    fx.asm.fmov_imm64(VReg::V30, (-1.0f64).to_bits());
                    fx.asm.fmov_imm64(VReg::V31, 1.0f64.to_bits());
                } else {
                    fx.asm.fmov_imm32(VReg::V29, 0.0f32.to_bits());
                    fx.asm.fmov_imm32(VReg::V30, (-1.0f32).to_bits());
                    fx.asm.fmov_imm32(VReg::V31, 1.0f32.to_bits());
                }
                fx.asm.fcmp_zero(wide, VReg::V28);
                // `Mi` is `< 0.0` (false for NaN), `Gt` is `> 0.0` (false for NaN).
                fx.asm
                    .fcsel(wide, VReg::V29, VReg::V30, VReg::V29, Cond::Mi);
                fx.asm
                    .fcsel(wide, VReg::V28, VReg::V31, VReg::V29, Cond::Gt);
                store_fpr(fx.asm, d, VReg::V28, lane);
            }
        }

        Intrinsic::Fma => {
            zip3(
                fx,
                &w[0],
                &w[1],
                &w[2],
                dst_locs,
                |fx, (sa, la), (sb, _), (sc, _), (d, _)| {
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    let vc = read_fpr(fx.asm, sc, la, VReg::V30);
                    let vd = dst_fpr(d, VReg::V28);
                    fx.asm.fmadd(la.is_wide(), vd, va, vb, vc);
                    commit_fpr(fx.asm, d, vd, la);
                },
            );
        }

        Intrinsic::Popcount => {
            let (s, la) = w[0][0];
            load_gpr(fx.asm, Reg::X0, s, la);
            if !la.is_wide() {
                fx.asm.uxtw(Reg::X0, Reg::X0);
            }
            fx.asm.fmov_x_to_d(VReg::V28, Reg::X0);
            fx.asm.cnt_8b(VReg::V28, VReg::V28);
            fx.asm.addv_8b(VReg::V28, VReg::V28);
            fx.asm.fmov_s_to_w(Reg::X0, VReg::V28);
            if la.is_wide() {
                fx.asm.uxtw(Reg::X0, Reg::X0);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::X0, la);
        }

        Intrinsic::Clz => {
            let (s, la) = w[0][0];
            let ra = read_gpr(fx.asm, s, la, Reg::X0);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            fx.asm.clz(la.is_wide(), rd, ra);
            commit_gpr(fx.asm, dst_locs[0].0, rd, la);
        }

        Intrinsic::Ctz => {
            let (s, la) = w[0][0];
            let ra = read_gpr(fx.asm, s, la, Reg::X0);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            fx.asm.rbit(la.is_wide(), rd, ra);
            fx.asm.clz(la.is_wide(), rd, rd);
            commit_gpr(fx.asm, dst_locs[0].0, rd, la);
        }

        Intrinsic::Rotl | Intrinsic::Rotr => {
            let (sv, lv) = w[0][0];
            let (sc, lc) = w[1][0];
            load_gpr(fx.asm, Reg::X0, sv, lv);
            load_gpr(fx.asm, Reg::X1, sc, lc);
            fx.asm.and_low_bits(false, Reg::X1, Reg::X1, 5); // & 31
            if lv.is_wide() {
                fx.asm.uxtw(Reg::X1, Reg::X1);
            }
            if intrinsic == Intrinsic::Rotl {
                fx.asm.neg(lv.is_wide(), Reg::X1, Reg::X1);
            }
            fx.asm.rorv(lv.is_wide(), Reg::X0, Reg::X0, Reg::X1);
            store_gpr(fx.asm, dst_locs[0].0, Reg::X0, lv);
        }

        Intrinsic::Ult => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
            let rb = read_gpr(fx.asm, sb, la, Reg::X1);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            fx.asm.cmp(la.is_wide(), ra, rb);
            fx.asm.cset(false, rd, Cond::Lo);
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        Intrinsic::Udiv | Intrinsic::Urem => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            let wide = la.is_wide();
            load_gpr(fx.asm, Reg::X0, sa, la);
            load_gpr(fx.asm, Reg::X1, sb, la);
            let nz = fx.asm.label();
            fx.asm.cbnz(wide, Reg::X1, nz);
            fx.emit_record_failure_inline(failure::DIVISION_BY_ZERO);
            fx.asm.mov_imm32(Reg::X1, 1);
            fx.asm.bind(nz);
            if intrinsic == Intrinsic::Udiv {
                fx.asm.udiv(wide, Reg::X0, Reg::X0, Reg::X1);
            } else {
                fx.asm.udiv(wide, Reg::X2, Reg::X0, Reg::X1);
                fx.asm.msub(wide, Reg::X0, Reg::X2, Reg::X1, Reg::X0);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::X0, la);
        }

        Intrinsic::Mulhi | Intrinsic::Umulhi => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            load_gpr(fx.asm, Reg::X0, sa, la);
            load_gpr(fx.asm, Reg::X1, sb, la);
            if intrinsic == Intrinsic::Mulhi {
                fx.asm.smull(Reg::X0, Reg::X0, Reg::X1);
            } else {
                fx.asm.umull(Reg::X0, Reg::X0, Reg::X1);
            }
            fx.asm.lsr_imm(true, Reg::X0, Reg::X0, 32);
            store_gpr(fx.asm, dst_locs[0].0, Reg::X0, Lane::I32);
        }

        Intrinsic::Bits => {
            let (s, _) = w[0][0];
            let va = read_fpr(fx.asm, s, Lane::F32, VReg::V28);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            fx.asm.fmov_s_to_w(rd, va);
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        Intrinsic::FromBits => {
            let (s, _) = w[0][0];
            let ra = read_gpr(fx.asm, s, Lane::I32, Reg::X0);
            let vd = dst_fpr(dst_locs[0].0, VReg::V28);
            fx.asm.fmov_w_to_s(vd, ra);
            commit_fpr(fx.asm, dst_locs[0].0, vd, Lane::F32);
        }

        Intrinsic::StopGrad => {
            let moves: Vec<_> = dst_locs
                .iter()
                .zip(&w[0])
                .map(|(&(d, lane), &(s, _))| (d, s, lane))
                .collect();
            emit_parallel_moves(fx.asm, &moves);
        }

        Intrinsic::AddWrap | Intrinsic::SubWrap | Intrinsic::MulWrap => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            let wide = la.is_wide();
            let ra = read_gpr(fx.asm, sa, la, Reg::X0);
            let rb = read_gpr(fx.asm, sb, la, Reg::X1);
            let rd = dst_gpr(dst_locs[0].0, Reg::X0);
            match intrinsic {
                Intrinsic::AddWrap => fx.asm.add(wide, rd, ra, rb),
                Intrinsic::SubWrap => fx.asm.sub(wide, rd, ra, rb),
                _ => fx.asm.mul(wide, rd, ra, rb),
            }
            commit_gpr(fx.asm, dst_locs[0].0, rd, la);
        }

        Intrinsic::Min if is_int0 => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sa, la), (sb, _), (d, _)| {
                    let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                    let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                    let rd = dst_gpr(d, Reg::X0);
                    fx.asm.cmp(la.is_wide(), ra, rb);
                    fx.asm.csel(la.is_wide(), rd, ra, rb, Cond::Lt);
                    commit_gpr(fx.asm, d, rd, la);
                },
            );
        }

        Intrinsic::Max if is_int0 => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sa, la), (sb, _), (d, _)| {
                    let ra = read_gpr(fx.asm, sa, la, Reg::X0);
                    let rb = read_gpr(fx.asm, sb, la, Reg::X1);
                    let rd = dst_gpr(d, Reg::X0);
                    fx.asm.cmp(la.is_wide(), ra, rb);
                    fx.asm.csel(la.is_wide(), rd, ra, rb, Cond::Gt);
                    commit_gpr(fx.asm, d, rd, la);
                },
            );
        }

        Intrinsic::Min => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sa, la), (sb, _), (d, _)| {
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    let vd = dst_fpr(d, VReg::V28);
                    fx.asm.fminnm(la.is_wide(), vd, va, vb);
                    commit_fpr(fx.asm, d, vd, la);
                },
            );
        }

        Intrinsic::Max => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sa, la), (sb, _), (d, _)| {
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    let vd = dst_fpr(d, VReg::V28);
                    fx.asm.fmaxnm(la.is_wide(), vd, va, vb);
                    commit_fpr(fx.asm, d, vd, la);
                },
            );
        }

        Intrinsic::Clamp if is_int0 => {
            zip3(
                fx,
                &w[0],
                &w[1],
                &w[2],
                dst_locs,
                |fx, (sv, lv), (slo, _), (shi, _), (d, _)| {
                    let wide = lv.is_wide();
                    let rv = read_gpr(fx.asm, sv, lv, Reg::X0);
                    let rlo = read_gpr(fx.asm, slo, lv, Reg::X1);
                    let rhi = read_gpr(fx.asm, shi, lv, Reg::X2);
                    let rd = dst_gpr(d, Reg::X0);
                    fx.asm.cmp(wide, rv, rlo);
                    fx.asm.csel(wide, Reg::X3, rv, rlo, Cond::Gt);
                    fx.asm.cmp(wide, Reg::X3, rhi);
                    fx.asm.csel(wide, rd, Reg::X3, rhi, Cond::Lt);
                    commit_gpr(fx.asm, d, rd, lv);
                },
            );
        }

        Intrinsic::Clamp => {
            zip3(
                fx,
                &w[0],
                &w[1],
                &w[2],
                dst_locs,
                |fx, (sv, lv), (slo, _), (shi, _), (d, _)| {
                    let wide = lv.is_wide();
                    let vv = read_fpr(fx.asm, sv, lv, VReg::V28);
                    let vlo = read_fpr(fx.asm, slo, lv, VReg::V29);
                    let vhi = read_fpr(fx.asm, shi, lv, VReg::V30);
                    let vd = dst_fpr(d, VReg::V28);
                    fx.asm.fmaxnm(wide, VReg::V31, vv, vlo);
                    fx.asm.fminnm(wide, vd, VReg::V31, vhi);
                    commit_fpr(fx.asm, d, vd, lv);
                },
            );
        }

        Intrinsic::Mix => {
            zip3(
                fx,
                &w[0],
                &w[1],
                &w[2],
                dst_locs,
                |fx, (sa, la), (sb, _), (st, _), (d, _)| {
                    let wide = la.is_wide();
                    let va = read_fpr(fx.asm, sa, la, VReg::V28);
                    let vb = read_fpr(fx.asm, sb, la, VReg::V29);
                    let vt = read_fpr(fx.asm, st, la, VReg::V30);
                    let vd = dst_fpr(d, VReg::V28);
                    fx.asm.fsub(wide, VReg::V31, vb, va);
                    fx.asm.fmul(wide, VReg::V31, VReg::V31, vt);
                    fx.asm.fadd(wide, vd, va, VReg::V31);
                    commit_fpr(fx.asm, d, vd, la);
                },
            );
        }

        Intrinsic::Step => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sedge, la), (sx, _), (d, _)| {
                    let wide = la.is_wide();
                    load_fpr(fx.asm, VReg::V28, sedge, la);
                    load_fpr(fx.asm, VReg::V29, sx, la);
                    if wide {
                        fx.asm.fmov_imm64(VReg::V30, 1.0f64.to_bits());
                        fx.asm.fmov_imm64(VReg::V31, 0.0f64.to_bits());
                    } else {
                        fx.asm.fmov_imm32(VReg::V30, 1.0f32.to_bits());
                        fx.asm.fmov_imm32(VReg::V31, 0.0f32.to_bits());
                    }
                    fx.asm.fcmp(wide, VReg::V29, VReg::V28);
                    fx.asm
                        .fcsel(wide, VReg::V28, VReg::V30, VReg::V31, Cond::Ge);
                    store_fpr(fx.asm, d, VReg::V28, la);
                },
            );
        }

        Intrinsic::Smoothstep => {
            zip3(
                fx,
                &w[0],
                &w[1],
                &w[2],
                dst_locs,
                |fx, (slo, la), (shi, _), (sx, _), (d, _)| {
                    let wide = la.is_wide();
                    load_fpr(fx.asm, VReg::V28, slo, la);
                    load_fpr(fx.asm, VReg::V29, shi, la);
                    load_fpr(fx.asm, VReg::V30, sx, la);
                    fx.asm.fsub(wide, VReg::V30, VReg::V30, VReg::V28); // x - lo
                    fx.asm.fsub(wide, VReg::V29, VReg::V29, VReg::V28); // hi - lo
                    fx.asm.fdiv(wide, VReg::V28, VReg::V30, VReg::V29); // t
                    if wide {
                        fx.asm.fmov_imm64(VReg::V29, 0.0f64.to_bits());
                        fx.asm.fmov_imm64(VReg::V30, 1.0f64.to_bits());
                    } else {
                        fx.asm.fmov_imm32(VReg::V29, 0.0f32.to_bits());
                        fx.asm.fmov_imm32(VReg::V30, 1.0f32.to_bits());
                    }
                    fx.asm.fmaxnm(wide, VReg::V28, VReg::V28, VReg::V29);
                    fx.asm.fminnm(wide, VReg::V28, VReg::V28, VReg::V30); // t clamped
                    fx.asm.fmul(wide, VReg::V29, VReg::V28, VReg::V28); // t * t
                    if wide {
                        fx.asm.fmov_imm64(VReg::V30, 2.0f64.to_bits());
                        fx.asm.fmov_imm64(VReg::V31, 3.0f64.to_bits());
                    } else {
                        fx.asm.fmov_imm32(VReg::V30, 2.0f32.to_bits());
                        fx.asm.fmov_imm32(VReg::V31, 3.0f32.to_bits());
                    }
                    fx.asm.fmul(wide, VReg::V30, VReg::V30, VReg::V28); // 2 * t
                    fx.asm.fsub(wide, VReg::V31, VReg::V31, VReg::V30); // 3 - 2*t
                    fx.asm.fmul(wide, VReg::V28, VReg::V29, VReg::V31); // t*t*(3 - 2*t)
                    store_fpr(fx.asm, d, VReg::V28, la);
                },
            );
        }

        Intrinsic::ToFloat | Intrinsic::ToInt | Intrinsic::ToDouble | Intrinsic::ToLong => {
            let from_scalar = fx.types[args[0].0 as usize].scalar().unwrap_or(Type::Float);
            let to_lane = match intrinsic {
                Intrinsic::ToFloat => Lane::F32,
                Intrinsic::ToInt => Lane::I32,
                Intrinsic::ToDouble => Lane::F64,
                _ => Lane::I64,
            };
            for (&(d, _), &(s, s_lane)) in dst_locs.iter().zip(&w[0]) {
                emit_convert(fx, s, s_lane, from_scalar, d, to_lane);
            }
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
            let wide = fx.types[args[0].0 as usize].is_64bit();
            let addr = unary_math_addr(intrinsic, wide);
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                load_fpr(fx.asm, VReg::V0, s, lane);
                fx.asm.call_abs(addr);
                store_fpr(fx.asm, d, VReg::V0, lane);
            }
        }

        Intrinsic::Pow => {
            zip2(
                fx,
                &w[0],
                &w[1],
                dst_locs,
                |fx, (sa, la), (sb, _), (d, _)| {
                    emit_parallel_moves(
                        fx.asm,
                        &[(Loc::Fpr(VReg::V0), sa, la), (Loc::Fpr(VReg::V1), sb, la)],
                    );
                    let addr = if la.is_wide() {
                        crate::entelechy_jit_pow as *const () as usize
                    } else {
                        crate::entelechy_jit_powf as *const () as usize
                    };
                    fx.asm.call_abs(addr);
                    store_fpr(fx.asm, d, VReg::V0, la);
                },
            );
        }

        Intrinsic::Atan2 => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            emit_parallel_moves(
                fx.asm,
                &[(Loc::Fpr(VReg::V0), sa, la), (Loc::Fpr(VReg::V1), sb, la)],
            );
            let addr = if la.is_wide() {
                crate::entelechy_jit_atan2 as *const () as usize
            } else {
                crate::entelechy_jit_atan2f as *const () as usize
            };
            fx.asm.call_abs(addr);
            store_fpr(fx.asm, dst_locs[0].0, VReg::V0, la);
        }
    }
}

fn emit_convert(fx: &mut Fx<'_>, s: Loc, s_lane: Lane, from: Type, d: Loc, to: Lane) {
    if s_lane == to {
        emit_parallel_moves(fx.asm, &[(d, s, to)]);
        return;
    }
    let from_float = matches!(from, Type::Float | Type::Double);
    let to_float = to.is_float();
    match (from_float, to_float) {
        (true, true) => {
            let va = read_fpr(fx.asm, s, s_lane, VReg::V28);
            let vd = dst_fpr(d, VReg::V28);
            if to == Lane::F64 {
                fx.asm.fcvt_s_to_d(vd, va);
            } else {
                fx.asm.fcvt_d_to_s(vd, va);
            }
            commit_fpr(fx.asm, d, vd, to);
        }
        (true, false) => {
            let va = read_fpr(fx.asm, s, s_lane, VReg::V28);
            let rd = dst_gpr(d, Reg::X0);
            // ARM64 FCVTZS truncates toward zero, saturates, and maps NaN -> 0.
            fx.asm.fcvtzs(to.is_wide(), s_lane.is_wide(), rd, va);
            commit_gpr(fx.asm, d, rd, to);
        }
        (false, true) => {
            let ra = read_gpr(fx.asm, s, s_lane, Reg::X0);
            let vd = dst_fpr(d, VReg::V28);
            fx.asm.scvtf(s_lane.is_wide(), to.is_wide(), vd, ra);
            commit_fpr(fx.asm, d, vd, to);
        }
        (false, false) => {
            let ra = read_gpr(fx.asm, s, s_lane, Reg::X0);
            let rd = dst_gpr(d, Reg::X0);
            if to == Lane::I64 {
                fx.asm.sxtw(rd, ra);
            } else if rd != ra {
                fx.asm.mov(false, rd, ra);
            }
            commit_gpr(fx.asm, d, rd, to);
        }
    }
}

fn unary_math_addr(intrinsic: Intrinsic, wide: bool) -> usize {
    if wide {
        match intrinsic {
            Intrinsic::Sin => crate::entelechy_jit_sin as *const () as usize,
            Intrinsic::Cos => crate::entelechy_jit_cos as *const () as usize,
            Intrinsic::Tan => crate::entelechy_jit_tan as *const () as usize,
            Intrinsic::Asin => crate::entelechy_jit_asin as *const () as usize,
            Intrinsic::Acos => crate::entelechy_jit_acos as *const () as usize,
            Intrinsic::Atan => crate::entelechy_jit_atan as *const () as usize,
            Intrinsic::Exp => crate::entelechy_jit_exp as *const () as usize,
            Intrinsic::Log => crate::entelechy_jit_log as *const () as usize,
            Intrinsic::Exp2 => crate::entelechy_jit_exp2 as *const () as usize,
            Intrinsic::Log2 => crate::entelechy_jit_log2 as *const () as usize,
            Intrinsic::Sinh => crate::entelechy_jit_sinh as *const () as usize,
            Intrinsic::Cosh => crate::entelechy_jit_cosh as *const () as usize,
            _ => crate::entelechy_jit_tanh as *const () as usize,
        }
    } else {
        match intrinsic {
            Intrinsic::Sin => crate::entelechy_jit_sinf as *const () as usize,
            Intrinsic::Cos => crate::entelechy_jit_cosf as *const () as usize,
            Intrinsic::Tan => crate::entelechy_jit_tanf as *const () as usize,
            Intrinsic::Asin => crate::entelechy_jit_asinf as *const () as usize,
            Intrinsic::Acos => crate::entelechy_jit_acosf as *const () as usize,
            Intrinsic::Atan => crate::entelechy_jit_atanf as *const () as usize,
            Intrinsic::Exp => crate::entelechy_jit_expf as *const () as usize,
            Intrinsic::Log => crate::entelechy_jit_logf as *const () as usize,
            Intrinsic::Exp2 => crate::entelechy_jit_exp2f as *const () as usize,
            Intrinsic::Log2 => crate::entelechy_jit_log2f as *const () as usize,
            Intrinsic::Sinh => crate::entelechy_jit_sinhf as *const () as usize,
            Intrinsic::Cosh => crate::entelechy_jit_coshf as *const () as usize,
            _ => crate::entelechy_jit_tanhf as *const () as usize,
        }
    }
}

// -----------------------------------------------------------------------------
// Field Reads (`Sample`, `At`, `Part`, `AtLinear`, `AtFiltered`) & Writes (`Put`)
// -----------------------------------------------------------------------------

/// Loads an element's lanes from base pointer `ptr_reg` according to `input`'s encoding.
/// Clobbers `X0..X3` and `V28..V30` (and calls `entelechy_jit_half` if `F16` — so `ptr_reg`
/// is kept in `X9` or saved across `F16` calls!).
fn emit_field_loads(fx: &mut Fx<'_>, input: u32, ptr_reg: Reg, dst_locs: &[(Loc, Lane)]) {
    let enc = port_encoding(fx.module, input);
    if enc == Encoding::Word {
        let mut off = 0i32;
        for &(d, lane) in dst_locs {
            if lane.is_float() {
                let vd = dst_fpr(d, VReg::V28);
                fx.asm.ldr_fp(lane.is_wide(), vd, ptr_reg, off);
                commit_fpr(fx.asm, d, vd, lane);
            } else {
                let rd = dst_gpr(d, Reg::X0);
                fx.asm.ldr(lane.is_wide(), rd, ptr_reg, off);
                commit_gpr(fx.asm, d, rd, lane);
            }
            off += lane.bytes() as i32;
        }
        return;
    }

    let unit = enc.bytes() as i32;
    if enc == Encoding::F16 {
        // Save base pointer in scratch stack slot across `entelechy_jit_half` calls.
        let save_off = fx.scratch_off;
        fx.asm.str(true, ptr_reg, Reg::SP, save_off);
        for (k, &(d, lane)) in dst_locs.iter().enumerate() {
            fx.asm.ldr(true, Reg::X1, Reg::SP, save_off);
            fx.asm.ldrh(Reg::X0, Reg::X1, (k as i32) * unit);
            fx.asm
                .call_abs(crate::entelechy_jit_half as *const () as usize);
            fx.asm.fmov_w_to_s(VReg::V28, Reg::X0);
            store_fpr(fx.asm, d, VReg::V28, lane);
        }
        return;
    }

    for (k, &(d, lane)) in dst_locs.iter().enumerate() {
        let off = (k as i32) * unit;
        match enc {
            Encoding::U8 => {
                fx.asm.ldrb(Reg::X0, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::X0, lane);
            }
            Encoding::I8 => {
                fx.asm.ldrsb(Reg::X0, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::X0, lane);
            }
            Encoding::U16 => {
                fx.asm.ldrh(Reg::X0, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::X0, lane);
            }
            Encoding::I16 => {
                fx.asm.ldrsh(Reg::X0, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::X0, lane);
            }
            Encoding::Unorm8 => {
                fx.asm.ldrb(Reg::X0, ptr_reg, off);
                fx.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                fx.asm.fmov_imm32(VReg::V29, encoding::UNORM8.to_bits());
                fx.asm.fmul(false, VReg::V28, VReg::V28, VReg::V29);
                store_fpr(fx.asm, d, VReg::V28, lane);
            }
            Encoding::Unorm16 => {
                fx.asm.ldrh(Reg::X0, ptr_reg, off);
                fx.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                fx.asm.fmov_imm32(VReg::V29, encoding::UNORM16.to_bits());
                fx.asm.fmul(false, VReg::V28, VReg::V28, VReg::V29);
                store_fpr(fx.asm, d, VReg::V28, lane);
            }
            Encoding::Snorm8 => {
                fx.asm.ldrsb(Reg::X0, ptr_reg, off);
                fx.asm.scvtf(false, false, VReg::V28, Reg::X0);
                fx.asm.fmov_imm32(VReg::V29, encoding::SNORM8.to_bits());
                fx.asm.fmul(false, VReg::V28, VReg::V28, VReg::V29);
                fx.asm.fmov_imm32(VReg::V29, (-1.0f32).to_bits());
                fx.asm.fmaxnm(false, VReg::V28, VReg::V28, VReg::V29);
                store_fpr(fx.asm, d, VReg::V28, lane);
            }
            Encoding::F16 | Encoding::Word => unreachable!(),
        }
    }
}

/// Loads the `words` base pointer for `input` (0 instructions when pinned in
/// module-wide `X21` or a callee-saved GPR, otherwise 1 stack load or view load).
#[inline]
fn load_view_words(fx: &mut Fx<'_>, input: u32, tmp: Reg) -> Reg {
    if fx.pinned_hot_input == Some(input) {
        return Reg::X21;
    }
    if let Some(sv) = fx.settled_views[input as usize] {
        if let Some(r) = sv.words_reg {
            return r;
        }
        fx.asm.ldr(true, tmp, Reg::SP, sv.words_off);
        tmp
    } else if let Some(lv) = fx.light_views[input as usize] {
        if let Some(r) = lv.words_reg {
            return r;
        }
        if let Some(off) = lv.words_off {
            fx.asm.ldr(true, tmp, Reg::SP, off);
            return tmp;
        }
        fx.load_view_ptr(tmp, input);
        fx.asm.ldr(true, tmp, tmp, offsets::VIEW_WORDS);
        tmp
    } else {
        fx.load_view_ptr(tmp, input);
        fx.asm.ldr(true, tmp, tmp, offsets::VIEW_WORDS);
        tmp
    }
}

/// Loads `last_elem = count - 1` for `input` (0 instructions when pinned in a
/// callee-saved GPR, otherwise 1 stack load or view-struct load into `tmp`).
#[inline]
fn load_view_last_elem(fx: &mut Fx<'_>, input: u32, tmp: Reg) -> Reg {
    if let Some(sv) = fx.settled_views[input as usize] {
        if let Some(r) = sv.last_elem_reg {
            return r;
        }
        fx.asm.ldr(false, tmp, Reg::SP, sv.last_elem_off);
        tmp
    } else if let Some(lv) = fx.light_views[input as usize] {
        if let Some(r) = lv.last_elem_reg {
            return r;
        }
        if let Some(off) = lv.last_elem_off {
            fx.asm.ldr(false, tmp, Reg::SP, off);
            return tmp;
        }
        fx.load_view_ptr(tmp, input);
        fx.asm.ldr(false, tmp, tmp, offsets::VIEW_COUNT);
        fx.asm.sub_imm(false, tmp, tmp, 1);
        tmp
    } else {
        fx.load_view_ptr(tmp, input);
        fx.asm.ldr(false, tmp, tmp, offsets::VIEW_COUNT);
        fx.asm.sub_imm(false, tmp, tmp, 1);
        tmp
    }
}

/// Loads `changed_bits` pointer for `input` (0 instructions when pinned).
#[inline]
fn load_view_changed_bits(fx: &mut Fx<'_>, input: u32, tmp: Reg) -> Reg {
    if let Some(lv) = fx.light_views[input as usize] {
        if let Some(r) = lv.changed_bits_reg {
            return r;
        }
        if let Some(off) = lv.changed_bits_off {
            fx.asm.ldr(true, tmp, Reg::SP, off);
            return tmp;
        }
    }
    fx.load_view_ptr(tmp, input);
    fx.asm.ldr(true, tmp, tmp, offsets::VIEW_CHANGED_BITS);
    tmp
}

/// Computes `ptr_reg = words + u64(idx_reg) * element_bytes` into `dst_ptr`,
/// using shift-add when the port's compile-time byte stride is a power of two.
fn emit_element_ptr(fx: &mut Fx<'_>, input: u32, idx_reg: Reg, dst_ptr: Reg) {
    let port = &fx.module.manifest.inputs[input as usize];
    let static_bytes = port
        .ty
        .schema
        .uniform_encoding()
        .map(|enc| (port.ty.schema.value_words() * enc.bytes()) as u32)
        .filter(|&b| b.is_power_of_two() && b <= 16);

    let words = load_view_words(fx, input, Reg::X3);
    if let Some(bytes) = static_bytes {
        fx.asm.uxtw(Reg::X2, idx_reg);
        if bytes == 1 {
            fx.asm.add(true, dst_ptr, words, Reg::X2);
        } else {
            fx.asm
                .add_lsl(true, dst_ptr, words, Reg::X2, bytes.trailing_zeros());
        }
    } else if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.ldr(false, Reg::X2, Reg::SP, sv.element_off);
        fx.asm.umull(Reg::X2, idx_reg, Reg::X2);
        fx.asm.add(true, dst_ptr, words, Reg::X2);
    } else if let Some(off) = fx.light_views[input as usize].and_then(|lv| lv.element_off) {
        fx.asm.ldr(false, Reg::X2, Reg::SP, off);
        fx.asm.umull(Reg::X2, idx_reg, Reg::X2);
        fx.asm.add(true, dst_ptr, words, Reg::X2);
    } else {
        fx.load_view_ptr(Reg::X4, input);
        fx.asm.ldr(false, Reg::X2, Reg::X4, offsets::VIEW_BYTES);
        fx.asm.umull(Reg::X2, idx_reg, Reg::X2);
        fx.asm.add(true, dst_ptr, words, Reg::X2);
    }
}

/// Clamps integer `idx_reg` into `0..count-1` for `Rows` `At` / `Part`.
fn emit_clamp_rows_index(fx: &mut Fx<'_>, input: u32, idx_reg: Reg) {
    let last = load_view_last_elem(fx, input, Reg::X2);
    fx.asm.cmp_imm(false, idx_reg, 0);
    fx.asm.csel(false, idx_reg, idx_reg, Reg::XZR, Cond::Gt);
    fx.asm.cmp(false, idx_reg, last);
    fx.asm.csel(false, idx_reg, idx_reg, last, Cond::Lo);
}

/// Clamps float coordinates `(vx, vy, vz)` into linear element index `W0`.
/// Uses only non-allocatable scratch GPRs `X0..X5`.
fn emit_float_grid_index(fx: &mut Fx<'_>, input: u32, vx: VReg, vy: VReg, vz: Option<VReg>) {
    let is_3d = vz.is_some();
    if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.ldr(false, Reg::X4, Reg::SP, sv.width_off);
        fx.asm.ldr(false, Reg::X1, Reg::SP, sv.last_x_off);
        fx.asm.ldr(false, Reg::X2, Reg::SP, sv.last_y_off);
        if is_3d {
            fx.asm.ldr(false, Reg::X5, Reg::SP, sv.height_off);
            fx.asm.ldr(false, Reg::X3, Reg::SP, sv.last_z_off);
        }
    } else if let Some(g) = fx.light_views[input as usize].and_then(|lv| lv.grid) {
        fx.asm.ldr(false, Reg::X4, Reg::SP, g.width_off);
        fx.asm.ldr(false, Reg::X1, Reg::SP, g.last_x_off);
        fx.asm.ldr(false, Reg::X2, Reg::SP, g.last_y_off);
        if is_3d {
            fx.asm.ldr(false, Reg::X5, Reg::SP, g.height_off);
            fx.asm.ldr(false, Reg::X3, Reg::SP, g.last_z_off);
        }
    } else {
        fx.load_view_ptr(Reg::X5, input);
        fx.asm.ldr(false, Reg::X4, Reg::X5, offsets::VIEW_WIDTH);
        fx.asm.ldr(false, Reg::X2, Reg::X5, offsets::VIEW_HEIGHT);
        fx.asm.sub_imm(false, Reg::X1, Reg::X4, 1);
        if is_3d {
            fx.asm.ldr(false, Reg::X3, Reg::X5, offsets::VIEW_DEPTH);
            fx.asm.sub_imm(false, Reg::X3, Reg::X3, 1);
            fx.asm.mov(false, Reg::X5, Reg::X2); // height
        }
        fx.asm.sub_imm(false, Reg::X2, Reg::X2, 1); // last_y
    }
    // cx = umin(fcvtzu(floor(x)), last_x)
    fx.asm.frintm(false, VReg::V28, vx);
    fx.asm.fcvtzu(false, false, Reg::X0, VReg::V28);
    fx.asm.cmp(false, Reg::X0, Reg::X1);
    fx.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);

    // cy = umin(fcvtzu(floor(y)), last_y)
    fx.asm.frintm(false, VReg::V29, vy);
    fx.asm.fcvtzu(false, false, Reg::X1, VReg::V29);
    fx.asm.cmp(false, Reg::X1, Reg::X2);
    fx.asm.csel(false, Reg::X1, Reg::X1, Reg::X2, Cond::Lo);

    if let Some(vz) = vz {
        // cz = umin(fcvtzu(floor(z)), last_z)
        fx.asm.frintm(false, VReg::V30, vz);
        fx.asm.fcvtzu(false, false, Reg::X2, VReg::V30);
        fx.asm.cmp(false, Reg::X2, Reg::X3);
        fx.asm.csel(false, Reg::X2, Reg::X2, Reg::X3, Cond::Lo);
        // row = cz * height + cy
        fx.asm.madd(false, Reg::X1, Reg::X2, Reg::X5, Reg::X1);
    }
    // index = row * width + cx
    fx.asm.madd(false, Reg::X0, Reg::X1, Reg::X4, Reg::X0);
}

/// Computes linear clamped index for `sample(input)` into `W0` (fallback when not settled).
/// Uses only non-allocatable scratch GPRs `X0..X5`.
fn emit_sample_index(fx: &mut Fx<'_>, input: u32) {
    let c = fx.coords.expect("sample() in entry point");
    fx.load_view_ptr(Reg::X5, input);
    fx.asm.ldr(false, Reg::X4, Reg::X5, offsets::VIEW_WIDTH);
    fx.asm.ldr(false, Reg::X2, Reg::X5, offsets::VIEW_HEIGHT);
    fx.asm.ldr(false, Reg::X3, Reg::X5, offsets::VIEW_DEPTH);
    fx.asm.mov(false, Reg::X5, Reg::X2); // height
    fx.asm.sub_imm(false, Reg::X1, Reg::X4, 1); // last_x
    fx.asm.sub_imm(false, Reg::X2, Reg::X2, 1); // last_y
    fx.asm.sub_imm(false, Reg::X3, Reg::X3, 1); // last_z

    fx.asm.ldr(false, Reg::X0, Reg::SP, c.x_off);
    fx.asm.cmp(false, Reg::X0, Reg::X1);
    fx.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);

    fx.asm.ldr(false, Reg::X1, Reg::SP, c.y_off);
    fx.asm.cmp(false, Reg::X1, Reg::X2);
    fx.asm.csel(false, Reg::X1, Reg::X1, Reg::X2, Cond::Lo);

    fx.asm.ldr(false, Reg::X2, Reg::SP, c.z_off);
    fx.asm.cmp(false, Reg::X2, Reg::X3);
    fx.asm.csel(false, Reg::X2, Reg::X2, Reg::X3, Cond::Lo);

    fx.asm.madd(false, Reg::X1, Reg::X2, Reg::X5, Reg::X1);
    fx.asm.madd(false, Reg::X0, Reg::X1, Reg::X4, Reg::X0);
}

pub(crate) fn emit_sample(fx: &mut Fx<'_>, input: u32, dst_locs: &[(Loc, Lane)]) {
    if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.ldr(true, Reg::X5, Reg::SP, sv.at_off);
        emit_field_loads(fx, input, Reg::X5, dst_locs);
        return;
    }
    emit_sample_index(fx, input);
    emit_element_ptr(fx, input, Reg::X0, Reg::X5);
    emit_field_loads(fx, input, Reg::X5, dst_locs);
}

pub(crate) fn emit_at(
    fx: &mut Fx<'_>,
    id: ValueId,
    input: u32,
    address: ValueId,
    dst_locs: &[(Loc, Lane)],
) {
    let addr_ty = fx.types[address.0 as usize];
    let addr_locs = fx.plan.values[address.0 as usize].clone();
    let idx_reg = match addr_ty {
        Type::Int => {
            let addr_loc = addr_locs[0].0;
            if let Loc::Const32(bits) = addr_loc {
                let c = bits as i32;
                if c <= 0 {
                    // Every valid Entelechy Field has `count >= 1`, so `clamp(<= 0, 0, count - 1) == 0`.
                    let words = load_view_words(fx, input, Reg::X5);
                    emit_field_loads(fx, input, words, dst_locs);
                    return;
                }
                if fx.safety.in_bounds_rows_at.contains(&id) {
                    fx.elided_checks += 1;
                    fx.asm.mov_imm32(Reg::X0, bits);
                    Reg::X0
                } else {
                    // Non-negative constant: only clamp against `last_elem`.
                    let last = load_view_last_elem(fx, input, Reg::X2);
                    fx.asm.mov_imm32(Reg::X0, bits);
                    fx.asm.cmp(false, Reg::X0, last);
                    fx.asm.csel(false, Reg::X0, Reg::X0, last, Cond::Lo);
                    Reg::X0
                }
            } else if fx.safety.in_bounds_rows_at.contains(&id) {
                fx.elided_checks += 1;
                read_gpr(fx.asm, addr_loc, Lane::I32, Reg::X0)
            } else {
                let ri = read_gpr(fx.asm, addr_loc, Lane::I32, Reg::X0);
                fx.asm.cmp_imm(false, ri, 0);
                fx.asm.csel(false, Reg::X0, ri, Reg::XZR, Cond::Gt);
                let last = load_view_last_elem(fx, input, Reg::X2);
                fx.asm.cmp(false, Reg::X0, last);
                fx.asm.csel(false, Reg::X0, Reg::X0, last, Cond::Lo);
                Reg::X0
            }
        }
        Type::Vec2 => {
            let vx = read_fpr(fx.asm, addr_locs[0].0, Lane::F32, VReg::V28);
            let vy = read_fpr(fx.asm, addr_locs[1].0, Lane::F32, VReg::V29);
            emit_float_grid_index(fx, input, vx, vy, None);
            Reg::X0
        }
        _ => {
            let vx = read_fpr(fx.asm, addr_locs[0].0, Lane::F32, VReg::V28);
            let vy = read_fpr(fx.asm, addr_locs[1].0, Lane::F32, VReg::V29);
            let vz = read_fpr(fx.asm, addr_locs[2].0, Lane::F32, VReg::V30);
            emit_float_grid_index(fx, input, vx, vy, Some(vz));
            Reg::X0
        }
    };

    // Single-lane hardware scaled-register-offset load `[words, idx_reg, UXTW #shift]`!
    if dst_locs.len() == 1 {
        let port = &fx.module.manifest.inputs[input as usize];
        if port.ty.schema.value_words() == 1
            && let Some(enc) = port.ty.schema.uniform_encoding()
        {
            let (d, lane) = dst_locs[0];
            let fast = matches!(
                (enc, lane),
                (Encoding::Word, Lane::I32 | Lane::F32)
                    | (
                        Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16,
                        Lane::I32
                    )
            );
            if fast {
                let words = load_view_words(fx, input, Reg::X3);
                match (enc, lane) {
                    (Encoding::Word, Lane::I32) => {
                        let rd = dst_gpr(d, Reg::X0);
                        fx.asm.ldr_w_reg_uxtw2(rd, words, idx_reg);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::Word, Lane::F32) => {
                        let vd = dst_fpr(d, VReg::V28);
                        fx.asm.ldr_s_reg_uxtw2(vd, words, idx_reg);
                        commit_fpr(fx.asm, d, vd, lane);
                    }
                    (Encoding::U8, _) => {
                        let rd = dst_gpr(d, Reg::X0);
                        fx.asm.ldrb_reg_uxtw(rd, words, idx_reg);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::I8, _) => {
                        let rd = dst_gpr(d, Reg::X0);
                        fx.asm.ldrsb_reg_uxtw(rd, words, idx_reg);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::U16, _) => {
                        let rd = dst_gpr(d, Reg::X0);
                        fx.asm.ldrh_reg_uxtw1(rd, words, idx_reg);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::I16, _) => {
                        let rd = dst_gpr(d, Reg::X0);
                        fx.asm.ldrsh_reg_uxtw1(rd, words, idx_reg);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    _ => unreachable!(),
                }
                return;
            }
        }
    }

    emit_element_ptr(fx, input, idx_reg, Reg::X5);
    emit_field_loads(fx, input, Reg::X5, dst_locs);
}

pub(crate) fn emit_part(
    fx: &mut Fx<'_>,
    id: ValueId,
    input: u32,
    at: Option<ValueId>,
    path: &[Step],
    dst_locs: &[(Loc, Lane)],
) {
    // 1. Resolve element base pointer into `X5`.
    match at {
        None => {
            if let Some(sv) = fx.settled_views[input as usize] {
                fx.asm.ldr(true, Reg::X5, Reg::SP, sv.at_off);
            } else {
                emit_sample_index(fx, input);
                emit_element_ptr(fx, input, Reg::X0, Reg::X5);
            }
        }
        Some(address) => {
            let addr_ty = fx.types[address.0 as usize];
            let addr_locs = fx.plan.values[address.0 as usize].clone();
            let idx_reg = match addr_ty {
                Type::Int => {
                    if fx.safety.in_bounds_rows_at.contains(&id) {
                        fx.elided_checks += 1;
                        read_gpr(fx.asm, addr_locs[0].0, Lane::I32, Reg::X0)
                    } else {
                        load_gpr(fx.asm, Reg::X0, addr_locs[0].0, Lane::I32);
                        emit_clamp_rows_index(fx, input, Reg::X0);
                        Reg::X0
                    }
                }
                Type::Vec2 => {
                    let vx = read_fpr(fx.asm, addr_locs[0].0, Lane::F32, VReg::V28);
                    let vy = read_fpr(fx.asm, addr_locs[1].0, Lane::F32, VReg::V29);
                    emit_float_grid_index(fx, input, vx, vy, None);
                    Reg::X0
                }
                _ => {
                    let vx = read_fpr(fx.asm, addr_locs[0].0, Lane::F32, VReg::V28);
                    let vy = read_fpr(fx.asm, addr_locs[1].0, Lane::F32, VReg::V29);
                    let vz = read_fpr(fx.asm, addr_locs[2].0, Lane::F32, VReg::V30);
                    emit_float_grid_index(fx, input, vx, vy, Some(vz));
                    Reg::X0
                }
            };
            emit_element_ptr(fx, input, idx_reg, Reg::X5);
        }
    }

    // 2. Compute path word offset into `W0`, clamp to `0..=stride-result_words`, scale by unit bytes.
    let element_ty = fx.module.manifest.inputs[input as usize].element();
    let part = entelechy_ir::part_layout(&fx.module.structs, element_ty, path)
        .expect("validated part path");
    fx.asm.mov_imm32(Reg::X0, part.base as u32);
    for (idx_id, count, stride) in part.steps {
        let (loc, lane) = fx.plan.values[idx_id.0 as usize][0];
        load_gpr(fx.asm, Reg::X1, loc, lane);
        fx.asm.cmp_imm(false, Reg::X1, 0);
        fx.asm.csel(false, Reg::X1, Reg::X1, Reg::XZR, Cond::Gt);
        fx.asm.mov_imm32(Reg::X2, (count as u32).saturating_sub(1));
        fx.asm.cmp(false, Reg::X1, Reg::X2);
        fx.asm.csel(false, Reg::X1, Reg::X1, Reg::X2, Cond::Lt);
        fx.asm.mov_imm32(Reg::X2, stride as u32);
        fx.asm.madd(false, Reg::X0, Reg::X1, Reg::X2, Reg::X0);
    }
    let port_words = fx.module.manifest.inputs[input as usize]
        .ty
        .schema
        .value_words();
    let res_words =
        layout::byte_size(&dst_locs.iter().map(|&(_, l)| l).collect::<Vec<_>>()) as usize / 4;
    let max_word = port_words.saturating_sub(res_words) as u32;
    fx.asm.cmp_imm(false, Reg::X0, 0);
    fx.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
    fx.asm.mov_imm32(Reg::X2, max_word);
    fx.asm.cmp(false, Reg::X0, Reg::X2);
    fx.asm.csel(false, Reg::X0, Reg::X0, Reg::X2, Cond::Lt);

    let unit = port_encoding(fx.module, input).bytes() as u32;
    fx.asm.uxtw(Reg::X0, Reg::X0);
    if unit.is_power_of_two() && unit <= 8 {
        fx.asm
            .add_lsl(true, Reg::X5, Reg::X5, Reg::X0, unit.trailing_zeros());
    } else {
        fx.asm.mov_imm32(Reg::X1, unit);
        fx.asm.umull(Reg::X0, Reg::X0, Reg::X1);
        fx.asm.add(true, Reg::X5, Reg::X5, Reg::X0);
    }

    emit_field_loads(fx, input, Reg::X5, dst_locs);
}

pub(crate) fn emit_at_linear(
    fx: &mut Fx<'_>,
    input: u32,
    position: ValueId,
    dst_locs: &[(Loc, Lane)],
) {
    let pos_ty = fx.types[position.0 as usize];
    let pos_locs = fx.plan.values[position.0 as usize].clone();
    let mut fp_moves = vec![(Loc::Fpr(VReg::V0), pos_locs[0].0, Lane::F32)];
    match pos_ty {
        Type::Float => {
            fp_moves.push((Loc::Fpr(VReg::V1), Loc::Const32(0), Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), Loc::Const32(0), Lane::F32));
        }
        Type::Vec2 => {
            fp_moves.push((Loc::Fpr(VReg::V1), pos_locs[1].0, Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), Loc::Const32(0), Lane::F32));
        }
        _ => {
            fp_moves.push((Loc::Fpr(VReg::V1), pos_locs[1].0, Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), pos_locs[2].0, Lane::F32));
        }
    }
    emit_parallel_moves(fx.asm, &fp_moves);
    fx.asm.mov(true, Reg::X0, Reg::X19);
    fx.asm.mov_imm32(Reg::X1, input);
    fx.asm
        .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(fx.scratch_off), Reg::X16);
    fx.asm
        .call_abs(crate::entelechy_jit_linear as *const () as usize);

    let mut off = 0i32;
    for &(d, lane) in dst_locs {
        fx.asm
            .ldr_fp(lane.is_wide(), VReg::V28, Reg::SP, fx.scratch_off + off);
        store_fpr(fx.asm, d, VReg::V28, lane);
        off += lane.bytes() as i32;
    }
}

pub(crate) fn emit_at_filtered(
    fx: &mut Fx<'_>,
    input: u32,
    at: ValueId,
    repeat: bool,
    lod: Option<ValueId>,
    grad: Option<(ValueId, ValueId)>,
    dst_locs: &[(Loc, Lane)],
) {
    let pos_ty = fx.types[at.0 as usize];
    let pos_locs = fx.plan.values[at.0 as usize].clone();
    let mut fp_moves = Vec::with_capacity(7);
    fp_moves.push((Loc::Fpr(VReg::V0), pos_locs[0].0, Lane::F32));
    match pos_ty {
        Type::Float => {
            fp_moves.push((Loc::Fpr(VReg::V1), Loc::Const32(0), Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), Loc::Const32(0), Lane::F32));
        }
        Type::Vec2 => {
            fp_moves.push((Loc::Fpr(VReg::V1), pos_locs[1].0, Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), Loc::Const32(0), Lane::F32));
        }
        _ => {
            fp_moves.push((Loc::Fpr(VReg::V1), pos_locs[1].0, Lane::F32));
            fp_moves.push((Loc::Fpr(VReg::V2), pos_locs[2].0, Lane::F32));
        }
    }
    let flags = u32::from(repeat)
        | if lod.is_some() {
            1 << 1
        } else if grad.is_some() {
            2 << 1
        } else {
            0
        };
    if let Some(l) = lod {
        fp_moves.push((
            Loc::Fpr(VReg::V3),
            fx.plan.values[l.0 as usize][0].0,
            Lane::F32,
        ));
        fp_moves.push((Loc::Fpr(VReg::V4), Loc::Const32(0), Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V5), Loc::Const32(0), Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V6), Loc::Const32(0), Lane::F32));
    } else if let Some((ddx, ddy)) = grad {
        let dx = fx.plan.values[ddx.0 as usize].clone();
        let dy = fx.plan.values[ddy.0 as usize].clone();
        fp_moves.push((Loc::Fpr(VReg::V3), dx[0].0, Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V4), dx[1].0, Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V5), dy[0].0, Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V6), dy[1].0, Lane::F32));
    } else {
        fp_moves.push((Loc::Fpr(VReg::V3), Loc::Const32(0), Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V4), Loc::Const32(0), Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V5), Loc::Const32(0), Lane::F32));
        fp_moves.push((Loc::Fpr(VReg::V6), Loc::Const32(0), Lane::F32));
    }
    emit_parallel_moves(fx.asm, &fp_moves);
    // Signature: (ctx: X0, input: W1, x: S0, y: S1, z: S2, flags: W2, a0..a3: S3..S6, out: X3)
    fx.asm.mov(true, Reg::X0, Reg::X19);
    fx.asm.mov_imm32(Reg::X1, input);
    fx.asm.mov_imm32(Reg::X2, flags);
    fx.asm
        .add_signed_imm(true, Reg::X3, Reg::SP, i64::from(fx.scratch_off), Reg::X16);
    fx.asm
        .call_abs(crate::entelechy_jit_filtered as *const () as usize);

    let mut off = 0i32;
    for &(d, lane) in dst_locs {
        fx.asm
            .ldr_fp(lane.is_wide(), VReg::V28, Reg::SP, fx.scratch_off + off);
        store_fpr(fx.asm, d, VReg::V28, lane);
        off += lane.bytes() as i32;
    }
}

pub(crate) fn emit_put(
    fx: &mut Fx<'_>,
    input: u32,
    address: ValueId,
    value: ValueId,
    ty: Type,
    dst_locs: &[(Loc, Lane)],
) {
    let val_locs = fx.plan.values[value.0 as usize].clone();
    let port = &fx.module.manifest.inputs[input as usize];
    let is_memory = fx.module.manifest.memories.contains(&port.name);
    let enc = port_encoding(fx.module, input);
    let inline_wide = port.ty.schema.is_wide() && !holds_wide(fx.module, ty);
    let inline_narrow = matches!(
        enc,
        Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
    ) && ty.is_int_kind();

    if is_memory && fx.types[address.0 as usize] == Type::Int && (inline_wide || inline_narrow) {
        let (addr_loc, _) = fx.plan.values[address.0 as usize][0];
        let elem_bytes_const = (port.ty.schema.value_words() * enc.bytes()) as u32;
        let is_pow2_stride = elem_bytes_const.is_power_of_two() && elem_bytes_const <= 16;
        let page_shift = entelechy_abi::PAGE_WORDS.trailing_zeros();

        // Fast path for single-lane `U8`/`I8`/`U16`/`I16`/`Word` RAM writes
        // (eliminates address arithmetic, double shifts, and stack reloads).
        if val_locs.len() == 1 && matches!(elem_bytes_const, 1 | 2 | 4) {
            let (val_loc, val_lane) = val_locs[0];
            if let Loc::Const32(addr_bits) = addr_loc {
                let c = addr_bits as i32;
                if c < 0 {
                    // Negative index is always out of bounds.
                    let moves: Vec<_> = dst_locs
                        .iter()
                        .zip(&val_locs)
                        .map(|(&(d, lane), &(s, _))| (d, s, lane))
                        .collect();
                    emit_parallel_moves(fx.asm, &moves);
                    return;
                }
                let done_lbl = fx.asm.label();
                if addr_bits > 0 {
                    let last = load_view_last_elem(fx, input, Reg::X2);
                    if addr_bits < 4096 {
                        fx.asm.cmp_imm(false, last, addr_bits);
                    } else {
                        fx.asm.mov_imm32(Reg::X0, addr_bits);
                        fx.asm.cmp(false, last, Reg::X0);
                    }
                    fx.asm.b_cond(Cond::Lo, done_lbl);
                }
                let byte_off = u64::from(addr_bits) * u64::from(elem_bytes_const);
                let words = load_view_words(fx, input, Reg::X1);
                let (base, disp) = if byte_off < u64::from(4096 * elem_bytes_const) {
                    (words, byte_off as i32)
                } else if elem_bytes_const == 1 && byte_off < (4096 << 12) {
                    fx.asm
                        .add_imm_lsl12(true, Reg::X1, words, (byte_off >> 12) as u32);
                    (Reg::X1, (byte_off & 0xFFF) as i32)
                } else {
                    fx.asm
                        .add_signed_imm(true, Reg::X1, words, byte_off as i64, Reg::X16);
                    (Reg::X1, 0)
                };
                if inline_narrow {
                    let unit = enc.bytes();
                    let bits_w = if unit == 1 { 8u32 } else { 16u32 };
                    if unit == 1 {
                        fx.asm.ldrb(Reg::X2, base, disp);
                    } else {
                        fx.asm.ldrh(Reg::X2, base, disp);
                    }
                    if let Loc::Const32(raw) = val_loc {
                        let masked = raw & ((1u32 << bits_w) - 1);
                        if masked == 0 {
                            fx.asm.cbz(false, Reg::X2, done_lbl);
                            if unit == 1 {
                                fx.asm.strb(Reg::XZR, base, disp);
                            } else {
                                fx.asm.strh(Reg::XZR, base, disp);
                            }
                        } else {
                            if masked < 4096 {
                                fx.asm.cmp_imm(false, Reg::X2, masked);
                            } else {
                                fx.asm.mov_imm32(Reg::X3, masked);
                                fx.asm.cmp(false, Reg::X2, Reg::X3);
                            }
                            fx.asm.b_cond(Cond::Eq, done_lbl);
                            fx.asm.mov_imm32(Reg::X3, masked);
                            if unit == 1 {
                                fx.asm.strb(Reg::X3, base, disp);
                            } else {
                                fx.asm.strh(Reg::X3, base, disp);
                            }
                        }
                    } else {
                        load_gpr(fx.asm, Reg::X3, val_loc, val_lane);
                        fx.asm.and_low_bits(false, Reg::X3, Reg::X3, bits_w);
                        fx.asm.cmp(false, Reg::X2, Reg::X3);
                        fx.asm.b_cond(Cond::Eq, done_lbl);
                        if unit == 1 {
                            fx.asm.strb(Reg::X3, base, disp);
                        } else {
                            fx.asm.strh(Reg::X3, base, disp);
                        }
                    }
                } else {
                    fx.asm.ldr(false, Reg::X2, base, disp);
                    if val_loc == Loc::Const32(0) {
                        fx.asm.cbz(false, Reg::X2, done_lbl);
                        fx.asm.str(false, Reg::XZR, base, disp);
                    } else {
                        let rv = read_gpr(fx.asm, val_loc, val_lane, Reg::X3);
                        fx.asm.cmp(false, Reg::X2, rv);
                        fx.asm.b_cond(Cond::Eq, done_lbl);
                        fx.asm.str(false, rv, base, disp);
                    }
                }
                let cb = load_view_changed_bits(fx, input, Reg::X4);
                fx.asm.cbz(true, cb, done_lbl);
                let page = (byte_off >> 2) >> page_shift;
                let slot_off = ((page >> 6) * 8) as i32;
                let bit = 1u64 << (page & 63);
                fx.asm.ldr(true, Reg::X1, cb, slot_off);
                fx.asm.mov_imm64(Reg::X3, bit);
                fx.asm.orr(true, Reg::X1, Reg::X1, Reg::X3);
                fx.asm.str(true, Reg::X1, cb, slot_off);
                fx.asm.bind(done_lbl);
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&val_locs)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(fx.asm, &moves);
                return;
            }

            // Dynamic index single-lane fast path using hardware scaled `[words, ri, UXTW #shift]`.
            let done_lbl = fx.asm.label();
            let ri = read_gpr(fx.asm, addr_loc, Lane::I32, Reg::X0);
            let last = load_view_last_elem(fx, input, Reg::X2);
            fx.asm.cmp(false, ri, last);
            fx.asm.b_cond(Cond::Hi, done_lbl);

            let words = load_view_words(fx, input, Reg::X1);
            if inline_narrow {
                let unit = enc.bytes();
                let bits_w = if unit == 1 { 8u32 } else { 16u32 };
                if unit == 1 {
                    fx.asm.ldrb_reg_uxtw(Reg::X2, words, ri);
                } else {
                    fx.asm.ldrh_reg_uxtw1(Reg::X2, words, ri);
                }
                if let Loc::Const32(raw) = val_loc {
                    let masked = raw & ((1u32 << bits_w) - 1);
                    if masked == 0 {
                        fx.asm.cbz(false, Reg::X2, done_lbl);
                        if unit == 1 {
                            fx.asm.strb_reg_uxtw(Reg::XZR, words, ri);
                        } else {
                            fx.asm.strh_reg_uxtw1(Reg::XZR, words, ri);
                        }
                    } else {
                        if masked < 4096 {
                            fx.asm.cmp_imm(false, Reg::X2, masked);
                        } else {
                            fx.asm.mov_imm32(Reg::X3, masked);
                            fx.asm.cmp(false, Reg::X2, Reg::X3);
                        }
                        fx.asm.b_cond(Cond::Eq, done_lbl);
                        fx.asm.mov_imm32(Reg::X3, masked);
                        if unit == 1 {
                            fx.asm.strb_reg_uxtw(Reg::X3, words, ri);
                        } else {
                            fx.asm.strh_reg_uxtw1(Reg::X3, words, ri);
                        }
                    }
                } else {
                    load_gpr(fx.asm, Reg::X3, val_loc, val_lane);
                    fx.asm.and_low_bits(false, Reg::X3, Reg::X3, bits_w);
                    fx.asm.cmp(false, Reg::X2, Reg::X3);
                    fx.asm.b_cond(Cond::Eq, done_lbl);
                    if unit == 1 {
                        fx.asm.strb_reg_uxtw(Reg::X3, words, ri);
                    } else {
                        fx.asm.strh_reg_uxtw1(Reg::X3, words, ri);
                    }
                }
            } else {
                fx.asm.ldr_w_reg_uxtw2(Reg::X2, words, ri);
                if val_loc == Loc::Const32(0) {
                    fx.asm.cbz(false, Reg::X2, done_lbl);
                    fx.asm.str_w_reg_uxtw2(Reg::XZR, words, ri);
                } else {
                    let rv = read_gpr(fx.asm, val_loc, val_lane, Reg::X3);
                    fx.asm.cmp(false, Reg::X2, rv);
                    fx.asm.b_cond(Cond::Eq, done_lbl);
                    fx.asm.str_w_reg_uxtw2(rv, words, ri);
                }
            }
            let cb = load_view_changed_bits(fx, input, Reg::X4);
            fx.asm.cbz(true, cb, done_lbl);
            // Naturally aligned 1/2/4-byte elements never cross a 32-bit word boundary.
            let total_shift = page_shift + (2 - elem_bytes_const.trailing_zeros());
            fx.asm.lsr_imm(false, Reg::X1, ri, total_shift);
            fx.asm.lsr_imm(true, Reg::X2, Reg::X1, 6);
            fx.asm.mov_imm64(Reg::X3, 1);
            fx.asm.lslv(true, Reg::X3, Reg::X3, Reg::X1);
            fx.asm.ldr_x_reg_lsl3(Reg::X1, cb, Reg::X2);
            fx.asm.orr(true, Reg::X1, Reg::X1, Reg::X3);
            fx.asm.str_x_reg_lsl3(Reg::X1, cb, Reg::X2);
            fx.asm.bind(done_lbl);
            let moves: Vec<_> = dst_locs
                .iter()
                .zip(&val_locs)
                .map(|(&(d, lane), &(s, _))| (d, s, lane))
                .collect();
            emit_parallel_moves(fx.asm, &moves);
            return;
        }

        load_gpr(fx.asm, Reg::X0, addr_loc, Lane::I32); // idx
        let words = load_view_words(fx, input, Reg::X1);
        let last = load_view_last_elem(fx, input, Reg::X2);
        if !is_pow2_stride {
            if let Some(off) = fx.light_views[input as usize].and_then(|lv| lv.element_off) {
                fx.asm.ldr(false, Reg::X3, Reg::SP, off);
            } else {
                fx.load_view_ptr(Reg::X5, input);
                fx.asm.ldr(false, Reg::X3, Reg::X5, offsets::VIEW_BYTES);
            }
        }
        let cb = load_view_changed_bits(fx, input, Reg::X4);

        let done_lbl = fx.asm.label();
        // Unsigned `idx > last_elem` checks both `< 0` and `>= count`.
        fx.asm.cmp(false, Reg::X0, last);
        fx.asm.b_cond(Cond::Hi, done_lbl);

        // Compute `byte_off` in `X5` and `dst = words + byte_off` in `X1`.
        if is_pow2_stride {
            let shift = elem_bytes_const.trailing_zeros();
            fx.asm.uxtw(Reg::X5, Reg::X0);
            if shift > 0 {
                fx.asm.lsl_imm(true, Reg::X5, Reg::X5, shift);
            }
            fx.asm.add(true, Reg::X1, words, Reg::X5);
        } else {
            fx.asm.umull(Reg::X5, Reg::X0, Reg::X3);
            fx.asm.add(true, Reg::X1, words, Reg::X5);
        }

        // Marks the dirty page bit for `word_idx_reg` (`X0`). Uses only `X1..X3`,
        // keeping `cb` (`X4` or pinned) and `X5 = byte_off` untouched.
        let mark_page = |fx: &mut Fx<'_>, word_idx_reg: Reg| {
            // page = word_idx >> page_shift
            fx.asm.lsr_imm(true, Reg::X1, word_idx_reg, page_shift);
            // slot = page >> 6
            fx.asm.lsr_imm(true, Reg::X2, Reg::X1, 6);
            // bit = 1 << (page & 63)
            fx.asm.mov_imm64(Reg::X3, 1);
            fx.asm.lslv(true, Reg::X3, Reg::X3, Reg::X1);
            fx.asm.ldr_x_reg_lsl3(Reg::X1, cb, Reg::X2);
            fx.asm.orr(true, Reg::X1, Reg::X1, Reg::X3);
            fx.asm.str_x_reg_lsl3(Reg::X1, cb, Reg::X2);
        };

        if inline_narrow {
            let unit = enc.bytes() as i32;
            let bits = if unit == 1 { 8 } else { 16 };
            fx.asm.mov_imm32(Reg::X0, 0); // differs
            for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                let off = (k as i32) * unit;
                if unit == 1 {
                    fx.asm.ldrb(Reg::X2, Reg::X1, off);
                } else {
                    fx.asm.ldrh(Reg::X2, Reg::X1, off);
                }
                load_gpr(fx.asm, Reg::X3, loc, lane);
                fx.asm.and_low_bits(false, Reg::X3, Reg::X3, bits);
                fx.asm.cmp(false, Reg::X2, Reg::X3);
                fx.asm.cset(false, Reg::X2, Cond::Ne);
                fx.asm.orr(false, Reg::X0, Reg::X0, Reg::X2);
            }
            fx.asm.cbz(false, Reg::X0, done_lbl);
            for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                let off = (k as i32) * unit;
                load_gpr(fx.asm, Reg::X3, loc, lane);
                if unit == 1 {
                    fx.asm.strb(Reg::X3, Reg::X1, off);
                } else {
                    fx.asm.strh(Reg::X3, Reg::X1, off);
                }
            }
            fx.asm.cbz(true, cb, done_lbl);
            let elem_bytes = (val_locs.len() * enc.bytes()) as u32;
            fx.asm.lsr_imm(true, Reg::X0, Reg::X5, 2);
            mark_page(fx, Reg::X0);
            if elem_bytes > 1 {
                fx.asm
                    .add_signed_imm(true, Reg::X5, Reg::X5, i64::from(elem_bytes - 1), Reg::X16);
                fx.asm.lsr_imm(true, Reg::X0, Reg::X5, 2);
                mark_page(fx, Reg::X0);
            }
        } else {
            fx.asm.mov_imm32(Reg::X0, 0); // differs
            for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                let off = (k * 4) as i32;
                fx.asm.ldr(false, Reg::X2, Reg::X1, off);
                let rv = read_gpr(fx.asm, loc, lane, Reg::X3);
                fx.asm.cmp(false, Reg::X2, rv);
                fx.asm.cset(false, Reg::X2, Cond::Ne);
                fx.asm.orr(false, Reg::X0, Reg::X0, Reg::X2);
            }
            fx.asm.cbz(false, Reg::X0, done_lbl);
            for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                let off = (k * 4) as i32;
                let rv = read_gpr(fx.asm, loc, lane, Reg::X3);
                fx.asm.str(false, rv, Reg::X1, off);
            }
            fx.asm.cbz(true, cb, done_lbl);
            let stride = val_locs.len() as u32;
            fx.asm.lsr_imm(true, Reg::X0, Reg::X5, 2);
            mark_page(fx, Reg::X0);
            if stride > 1 {
                fx.asm
                    .add_signed_imm(true, Reg::X0, Reg::X0, i64::from(stride - 1), Reg::X16);
                mark_page(fx, Reg::X0);
            }
        }

        fx.asm.bind(done_lbl);
        let moves: Vec<_> = dst_locs
            .iter()
            .zip(&val_locs)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(fx.asm, &moves);
        return;
    }

    // Fallback: store value into scratch slot and invoke C-ABI helper.
    let mut off = 0i32;
    for &(loc, lane) in &val_locs {
        if lane.is_float() {
            load_fpr(fx.asm, VReg::V28, loc, lane);
            fx.asm
                .str_fp(lane.is_wide(), VReg::V28, Reg::SP, fx.scratch_off + off);
        } else {
            load_gpr(fx.asm, Reg::X0, loc, lane);
            fx.asm
                .str(lane.is_wide(), Reg::X0, Reg::SP, fx.scratch_off + off);
        }
        off += lane.bytes() as i32;
    }
    let addr_ty = fx.types[address.0 as usize];
    let addr_locs = fx.plan.values[address.0 as usize].clone();
    match addr_ty {
        Type::Int => {
            load_gpr(fx.asm, Reg::X2, addr_locs[0].0, Lane::I32);
            fx.asm.mov(true, Reg::X0, Reg::X19);
            fx.asm.mov_imm32(Reg::X1, input);
            fx.asm
                .add_signed_imm(true, Reg::X3, Reg::SP, i64::from(fx.scratch_off), Reg::X16);
            fx.asm
                .call_abs(crate::entelechy_jit_put_rows as *const () as usize);
        }
        _ => {
            let fp_moves = [
                (Loc::Fpr(VReg::V0), addr_locs[0].0, Lane::F32),
                (Loc::Fpr(VReg::V1), addr_locs[1].0, Lane::F32),
                (
                    Loc::Fpr(VReg::V2),
                    if addr_ty == Type::Vec3 {
                        addr_locs[2].0
                    } else {
                        Loc::Const32(0)
                    },
                    Lane::F32,
                ),
            ];
            emit_parallel_moves(fx.asm, &fp_moves);
            fx.asm.mov(true, Reg::X0, Reg::X19);
            fx.asm.mov_imm32(Reg::X1, input);
            fx.asm
                .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(fx.scratch_off), Reg::X16);
            fx.asm
                .call_abs(crate::entelechy_jit_put as *const () as usize);
        }
    }
    let moves: Vec<_> = dst_locs
        .iter()
        .zip(&val_locs)
        .map(|(&(d, lane), &(s, _))| (d, s, lane))
        .collect();
    emit_parallel_moves(fx.asm, &moves);
}

// -----------------------------------------------------------------------------
// Lane Broadcast Helpers
// -----------------------------------------------------------------------------

fn zip2(
    fx: &mut Fx<'_>,
    a: &[(Loc, Lane)],
    b: &[(Loc, Lane)],
    dst: &[(Loc, Lane)],
    mut f: impl FnMut(&mut Fx<'_>, (Loc, Lane), (Loc, Lane), (Loc, Lane)),
) {
    for (k, &d) in dst.iter().enumerate() {
        let xa = if a.len() == 1 { a[0] } else { a[k] };
        let xb = if b.len() == 1 { b[0] } else { b[k] };
        f(fx, xa, xb, d);
    }
}

fn zip3(
    fx: &mut Fx<'_>,
    a: &[(Loc, Lane)],
    b: &[(Loc, Lane)],
    c: &[(Loc, Lane)],
    dst: &[(Loc, Lane)],
    mut f: impl FnMut(&mut Fx<'_>, (Loc, Lane), (Loc, Lane), (Loc, Lane), (Loc, Lane)),
) {
    for (k, &d) in dst.iter().enumerate() {
        let xa = if a.len() == 1 { a[0] } else { a[k] };
        let xb = if b.len() == 1 { b[0] } else { b[k] };
        let xc = if c.len() == 1 { c[0] } else { c[k] };
        f(fx, xa, xb, xc, d);
    }
}
