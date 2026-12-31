//! x86-64 scalar operation, intrinsic, and field I/O lowering for [`Fx`].

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{BinaryOp, Instruction, Intrinsic, Op, Step, UnaryOp, ValueId};

use super::asm::{Cc, Reg, Xmm, round_mode};
use super::compile::{Fx, port_encoding};
use super::regalloc::{
    Loc, commit_fpr, commit_gpr, dst_fpr, dst_gpr, emit_parallel_moves, load_fpr, load_gpr,
    read_fpr, read_gpr, store_fpr, store_gpr,
};
use crate::failure;
use crate::layout::{self, Lane, holds_wide};
use crate::native::analysis::{SignedDivMagic, signed_div_magic};
use crate::offsets;

#[inline]
fn load_f32_imm(asm: &mut super::asm::Asm, dst: Xmm, bits: u32) {
    if bits == 0 {
        asm.pxor(dst, dst);
    } else {
        asm.mov_imm32(Reg::R11, bits);
        asm.movd_xmm_r(dst, Reg::R11);
    }
}

#[inline]
fn load_f64_imm(asm: &mut super::asm::Asm, dst: Xmm, bits: u64) {
    if bits == 0 {
        asm.pxor(dst, dst);
    } else {
        asm.mov_imm64(Reg::R11, bits);
        asm.movq_xmm_r(dst, Reg::R11);
    }
}

/// Emits exact Rust/IEEE-754 `minNum` / `maxNum` (`dst = op(dst, other)`),
/// preserving both NaN-giving-way AND signed-zero ordering (`min(-0.0, +0.0) = -0.0`,
/// `max(-0.0, +0.0) = +0.0`). `other` must not equal `dst`.
pub(crate) fn emit_float_minmax_num(
    asm: &mut super::asm::Asm,
    wide: bool,
    is_max: bool,
    dst: Xmm,
    other: Xmm,
) {
    let done = asm.label();
    let check_nan = asm.label();
    let equal = asm.label();

    if wide {
        asm.ucomisd(dst, other);
    } else {
        asm.ucomiss(dst, other);
    }
    asm.jcc(Cc::P, check_nan); // at least one operand is NaN
    asm.jcc(Cc::E, equal); // ordered equality (incl. -0.0 == +0.0)
    match (wide, is_max) {
        (false, false) => asm.minss(dst, other),
        (false, true) => asm.maxss(dst, other),
        (true, false) => asm.minsd(dst, other),
        (true, true) => asm.maxsd(dst, other),
    }
    asm.jmp(done);

    asm.bind(equal);
    if is_max {
        asm.andps(dst, other); // max(-0.0, +0.0) = +0.0; x & x = x
    } else {
        asm.orps(dst, other); // min(-0.0, +0.0) = -0.0; x | x = x
    }
    asm.jmp(done);

    asm.bind(check_nan);
    // If `other` is NaN -> keep `dst`; else `dst` was NaN -> take `other`.
    if wide {
        asm.ucomisd(other, other);
    } else {
        asm.ucomiss(other, other);
    }
    asm.jcc(Cc::P, done);
    asm.movaps_rr(dst, other);
    asm.bind(done);
}

/// Emits exact Rust/ARM64-identical saturating `f32`/`f64` -> `i32`/`i64` conversion into `RAX`.
/// `src` is preserved (must not be `XMM15`).
pub(crate) fn emit_float_to_sint_sat(
    asm: &mut super::asm::Asm,
    from_wide: bool,
    to_wide: bool,
    src: Xmm,
) {
    let done = asm.label();
    let is_nan = asm.label();
    let sat_max = asm.label();

    if from_wide {
        asm.ucomisd(src, src);
    } else {
        asm.ucomiss(src, src);
    }
    asm.jcc(Cc::P, is_nan);

    // Check `>= 2^31` (or `>= 2^63` for i64).
    if to_wide {
        if from_wide {
            load_f64_imm(asm, Xmm::XMM15, 0x43E0_0000_0000_0000); // 2^63
            asm.ucomisd(src, Xmm::XMM15);
        } else {
            load_f32_imm(asm, Xmm::XMM15, 0x5F00_0000); // 2^63 as f32
            asm.ucomiss(src, Xmm::XMM15);
        }
    } else if from_wide {
        load_f64_imm(asm, Xmm::XMM15, 0x41E0_0000_0000_0000); // 2^31 as f64
        asm.ucomisd(src, Xmm::XMM15);
    } else {
        load_f32_imm(asm, Xmm::XMM15, 0x4F00_0000); // 2^31 as f32
        asm.ucomiss(src, Xmm::XMM15);
    }
    asm.jcc(Cc::Ae, sat_max);

    // In `[-Inf, 2^31)` or `[-Inf, 2^63)`: `CVTT` returns exact value or `MIN` (saturating low!).
    if from_wide {
        asm.cvttsd2si(to_wide, Reg::RAX, src);
    } else {
        asm.cvttss2si(to_wide, Reg::RAX, src);
    }
    asm.jmp(done);

    asm.bind(is_nan);
    asm.xor_rr(false, Reg::RAX, Reg::RAX);
    asm.jmp(done);

    asm.bind(sat_max);
    if to_wide {
        asm.mov_imm64(Reg::RAX, i64::MAX as u64);
    } else {
        asm.mov_imm32(Reg::RAX, i32::MAX as u32);
    }

    asm.bind(done);
}

/// Emits exact clamped `floor(src)` -> `u32` in `0..=last_reg` into `dst_reg` (for `At` / `Part`).
/// Clobbers `XMM15` and `dst_reg`.
fn emit_clamp_float_axis(asm: &mut super::asm::Asm, src: Xmm, last_reg: Reg, dst_reg: Reg) {
    let done = asm.label();
    let zero_lbl = asm.label();
    let hi_lbl = asm.label();

    asm.roundss(Xmm::XMM15, src, round_mode::FLOOR);
    asm.ucomiss(Xmm::XMM15, Xmm::XMM15);
    asm.jcc(Cc::P, zero_lbl); // NaN -> 0
    asm.pxor(Xmm::XMM0, Xmm::XMM0);
    asm.ucomiss(Xmm::XMM15, Xmm::XMM0);
    asm.jcc(Cc::B, zero_lbl); // < 0 -> 0
    load_f32_imm(asm, Xmm::XMM0, 0x4F00_0000); // 2^31
    asm.ucomiss(Xmm::XMM15, Xmm::XMM0);
    asm.jcc(Cc::Ae, hi_lbl); // >= 2^31 -> last_reg
    asm.cvttss2si(false, dst_reg, Xmm::XMM15);
    asm.cmp_rr(false, dst_reg, last_reg);
    asm.cmov(false, Cc::A, dst_reg, last_reg);
    asm.jmp(done);

    asm.bind(zero_lbl);
    asm.xor_rr(false, dst_reg, dst_reg);
    asm.jmp(done);

    asm.bind(hi_lbl);
    asm.mov_rr(false, dst_reg, last_reg);

    asm.bind(done);
}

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
                load_gpr(fx.asm, Reg::RAX, s, lane);
                fx.asm.neg(wide, Reg::RAX);
                if !safe {
                    fx.emit_fail_if_cond(Cc::O, failure::OVERFLOW);
                }
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
        }
        UnaryOp::Neg => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&a_locs) {
                load_fpr(fx.asm, Xmm::XMM14, s, lane);
                if lane.is_wide() {
                    load_f64_imm(fx.asm, Xmm::XMM15, 0x8000_0000_0000_0000);
                } else {
                    load_f32_imm(fx.asm, Xmm::XMM15, 0x8000_0000);
                }
                fx.asm.xorps(Xmm::XMM14, Xmm::XMM15);
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
        }
        UnaryOp::Not => {
            let (s, s_lane) = a_locs[0];
            let ra = read_gpr(fx.asm, s, s_lane, Reg::RAX);
            let rd = dst_gpr(dst_locs[0].0, Reg::RAX);
            fx.asm.test_rr(false, ra, ra);
            fx.asm.setcc(Cc::E, rd);
            fx.asm.movzx_8(rd, rd);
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
                if safe && !wide {
                    // 3-address `LEA` fusion for `a + imm`, `a - imm`, `a + b`, and `a * {2,3,5,9}`!
                    if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                        let imm_pair = match (sa, sb) {
                            (_, Loc::Const32(bits)) => {
                                let imm = bits as i32;
                                if op == BinaryOp::Add {
                                    Some((sa, imm))
                                } else if imm != i32::MIN {
                                    Some((sa, -imm))
                                } else {
                                    None
                                }
                            }
                            (Loc::Const32(bits), _) if op == BinaryOp::Add => {
                                Some((sb, bits as i32))
                            }
                            _ => None,
                        };
                        if let Some((sv, delta)) = imm_pair {
                            let rd = dst_gpr(d, Reg::RAX);
                            if let Loc::Gpr(ra) = sv
                                && rd != ra
                                && delta != 0
                            {
                                fx.asm.lea32_disp(rd, ra, delta);
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                            load_gpr(fx.asm, rd, sv, la);
                            if delta != 0 {
                                fx.asm.add_ri(false, rd, delta);
                            }
                            commit_gpr(fx.asm, d, rd, la);
                            return;
                        }
                        if op == BinaryOp::Add
                            && let (Loc::Gpr(ra), Loc::Gpr(rb)) = (sa, sb)
                        {
                            let rd = dst_gpr(d, Reg::RAX);
                            if rd != ra && rd != rb {
                                fx.asm.lea32_sib(rd, ra, rb, 0, 0);
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                        }
                    }
                    if op == BinaryOp::Mul {
                        let const_mul = match (sa, sb) {
                            (_, Loc::Const32(c)) => Some((sa, c as i32)),
                            (Loc::Const32(c), _) => Some((sb, c as i32)),
                            _ => None,
                        };
                        if let Some((sv, c)) = const_mul {
                            if matches!(c, 2 | 3 | 5 | 9) {
                                let ra = read_gpr(fx.asm, sv, la, Reg::RAX);
                                let rd = dst_gpr(d, Reg::RAX);
                                let shift = match c {
                                    2 => 0,
                                    3 => 1,
                                    5 => 2,
                                    _ => 3,
                                };
                                fx.asm.lea32_sib(rd, ra, ra, shift, 0);
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                            let cu = c as u32;
                            if cu > 0 && cu <= (1 << 30) && cu.is_power_of_two() {
                                let sh = cu.trailing_zeros() as u8;
                                let rd = dst_gpr(d, Reg::RAX);
                                if let Loc::Gpr(ra) = sv
                                    && rd != ra
                                    && (1..=3).contains(&sh)
                                {
                                    fx.asm.lea32_scaled(rd, ra, sh, 0);
                                    commit_gpr(fx.asm, d, rd, la);
                                    return;
                                }
                                load_gpr(fx.asm, rd, sv, la);
                                if sh > 0 {
                                    fx.asm.shl_ri(false, rd, sh);
                                }
                                commit_gpr(fx.asm, d, rd, la);
                                return;
                            }
                        }
                    }
                }
                let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                let rd = match d {
                    Loc::Gpr(r) if r != rb && safe => r,
                    _ => Reg::RAX,
                };
                load_gpr(fx.asm, rd, sa, la);
                match op {
                    BinaryOp::Add => fx.asm.add_rr(wide, rd, rb),
                    BinaryOp::Sub => fx.asm.sub_rr(wide, rd, rb),
                    _ => fx.asm.imul_rr(wide, rd, rb),
                }
                if !safe {
                    fx.emit_fail_if_cond(Cc::O, failure::OVERFLOW);
                }
                commit_gpr(fx.asm, d, rd, la);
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
                            let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
                            commit_gpr(fx.asm, d, ra, la);
                        } else {
                            let rd = dst_gpr(d, Reg::RAX);
                            fx.asm.xor_rr(false, rd, rd);
                            commit_gpr(fx.asm, d, rd, la);
                        }
                        return;
                    }
                    if let Some(recipe) = signed_div_magic(divisor) {
                        load_gpr(fx.asm, Reg::RAX, sa, la);
                        match recipe {
                            SignedDivMagic::Pow2Pos { shift } => {
                                fx.asm.mov_rr(false, Reg::RCX, Reg::RAX);
                                fx.asm.sar_ri(false, Reg::RCX, 31);
                                fx.asm.shr_ri(false, Reg::RCX, (32 - shift) as u8);
                                fx.asm.add_rr(false, Reg::RCX, Reg::RAX);
                                fx.asm.sar_ri(false, Reg::RCX, shift as u8);
                                if op == BinaryOp::Rem {
                                    fx.asm.shl_ri(false, Reg::RCX, shift as u8);
                                    fx.asm.sub_rr(false, Reg::RAX, Reg::RCX);
                                } else {
                                    fx.asm.mov_rr(false, Reg::RAX, Reg::RCX);
                                }
                            }
                            SignedDivMagic::Pow2Neg { shift } => {
                                fx.asm.mov_rr(false, Reg::RCX, Reg::RAX);
                                fx.asm.sar_ri(false, Reg::RCX, 31);
                                fx.asm.shr_ri(false, Reg::RCX, (32 - shift) as u8);
                                fx.asm.add_rr(false, Reg::RCX, Reg::RAX);
                                fx.asm.sar_ri(false, Reg::RCX, shift as u8);
                                if op == BinaryOp::Div {
                                    fx.asm.neg(false, Reg::RCX);
                                    fx.asm.mov_rr(false, Reg::RAX, Reg::RCX);
                                } else {
                                    fx.asm.shl_ri(false, Reg::RCX, shift as u8);
                                    fx.asm.sub_rr(false, Reg::RAX, Reg::RCX);
                                }
                            }
                            SignedDivMagic::Magic {
                                multiplier,
                                shift,
                                add_dividend,
                                sub_dividend,
                            } => {
                                // RCX = n (keep original for add/sub/rem).
                                fx.asm.mov_rr(false, Reg::RCX, Reg::RAX);
                                fx.asm.movsx_32_64(Reg::RAX, Reg::RAX);
                                fx.asm.mov_imm64(Reg::RDX, i64::from(multiplier) as u64);
                                fx.asm.imul_rr(true, Reg::RAX, Reg::RDX);
                                fx.asm.shr_ri(true, Reg::RAX, 32); // EAX = high 32 bits
                                if add_dividend {
                                    fx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                                }
                                if sub_dividend {
                                    fx.asm.sub_rr(false, Reg::RAX, Reg::RCX);
                                }
                                if shift > 0 {
                                    fx.asm.sar_ri(false, Reg::RAX, shift as u8);
                                }
                                fx.asm.mov_rr(false, Reg::RDX, Reg::RAX);
                                fx.asm.shr_ri(false, Reg::RDX, 31);
                                fx.asm.add_rr(false, Reg::RAX, Reg::RDX);
                                if op == BinaryOp::Rem {
                                    fx.asm.imul_rri(false, Reg::RAX, Reg::RAX, divisor);
                                    fx.asm.sub_rr(false, Reg::RCX, Reg::RAX);
                                    fx.asm.mov_rr(false, Reg::RAX, Reg::RCX);
                                }
                            }
                        }
                        store_gpr(fx.asm, d, Reg::RAX, la);
                        return;
                    }
                }

                load_gpr(fx.asm, Reg::RAX, sa, la);
                load_gpr(fx.asm, Reg::RCX, sb, la);
                if !safe {
                    let nz = fx.asm.label();
                    fx.asm.test_rr(wide, Reg::RCX, Reg::RCX);
                    fx.asm.jcc(Cc::Ne, nz);
                    fx.emit_record_failure_inline(failure::DIVISION_BY_ZERO);
                    fx.asm.mov_imm32(Reg::RCX, 1);
                    fx.asm.bind(nz);

                    let not_ovf = fx.asm.label();
                    fx.asm.cmp_ri(wide, Reg::RCX, -1);
                    fx.asm.jcc(Cc::Ne, not_ovf);
                    if wide {
                        fx.asm.mov_imm64(Reg::RDX, i64::MIN as u64);
                    } else {
                        fx.asm.mov_imm32(Reg::RDX, i32::MIN as u32);
                    }
                    fx.asm.cmp_rr(wide, Reg::RAX, Reg::RDX);
                    fx.asm.jcc(Cc::Ne, not_ovf);
                    fx.emit_record_failure_inline(failure::OVERFLOW);
                    fx.asm.mov_imm32(Reg::RCX, 1);
                    fx.asm.bind(not_ovf);
                }
                if wide {
                    fx.asm.cqo();
                } else {
                    fx.asm.cdq();
                }
                fx.asm.idiv(wide, Reg::RCX);
                let res = if op == BinaryOp::Div {
                    Reg::RAX
                } else {
                    Reg::RDX
                };
                store_gpr(fx.asm, d, res, la);
            });
        }

        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                let vb = read_fpr(fx.asm, sb, la, Xmm::XMM15);
                let vd = match d {
                    Loc::Fpr(r) if r != vb => r,
                    _ => Xmm::XMM14,
                };
                load_fpr(fx.asm, vd, sa, la);
                match (wide, op) {
                    (false, BinaryOp::Add) => fx.asm.addss(vd, vb),
                    (false, BinaryOp::Sub) => fx.asm.subss(vd, vb),
                    (false, BinaryOp::Mul) => fx.asm.mulss(vd, vb),
                    (false, _) => fx.asm.divss(vd, vb),
                    (true, BinaryOp::Add) => fx.asm.addsd(vd, vb),
                    (true, BinaryOp::Sub) => fx.asm.subsd(vd, vb),
                    (true, BinaryOp::Mul) => fx.asm.mulsd(vd, vb),
                    (true, _) => fx.asm.divsd(vd, vb),
                }
                commit_fpr(fx.asm, d, vd, la);
            });
        }

        BinaryOp::Rem => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                emit_parallel_moves(
                    fx.asm,
                    &[(Loc::Fpr(Xmm::XMM0), sa, la), (Loc::Fpr(Xmm::XMM1), sb, la)],
                );
                let addr = if la.is_wide() {
                    crate::entelechy_jit_fmod as *const () as usize
                } else {
                    crate::entelechy_jit_fmodf as *const () as usize
                };
                fx.asm.call_abs(addr, Reg::R11);
                store_fpr(fx.asm, d, Xmm::XMM0, la);
            });
        }

        BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
            let (sa, la) = wa[0];
            let (sb, _) = wb[0];
            let rd = dst_gpr(dst_locs[0].0, Reg::RAX);
            if ta.is_int_kind() {
                let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
                if !la.is_wide()
                    && let Loc::Const32(bits) = sb
                {
                    fx.asm.cmp_ri(false, ra, bits as i32);
                } else {
                    let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                    fx.asm.cmp_rr(la.is_wide(), ra, rb);
                }
                let cc = match op {
                    BinaryOp::Less => Cc::L,
                    BinaryOp::LessEqual => Cc::Le,
                    BinaryOp::Greater => Cc::G,
                    _ => Cc::Ge,
                };
                fx.asm.setcc(cc, rd);
                fx.asm.movzx_8(rd, rd);
            } else {
                let va = read_fpr(fx.asm, sa, la, Xmm::XMM14);
                let vb = read_fpr(fx.asm, sb, la, Xmm::XMM15);
                // NaN-safe float compares: swap operands for `<` / `<=` and test `A` / `Ae`!
                let (lhs, rhs, cc) = match op {
                    BinaryOp::Less => (vb, va, Cc::A),
                    BinaryOp::LessEqual => (vb, va, Cc::Ae),
                    BinaryOp::Greater => (va, vb, Cc::A),
                    _ => (va, vb, Cc::Ae),
                };
                if la.is_wide() {
                    fx.asm.ucomisd(lhs, rhs);
                } else {
                    fx.asm.ucomiss(lhs, rhs);
                }
                fx.asm.setcc(cc, rd);
                fx.asm.movzx_8(rd, rd);
            }
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        BinaryOp::Equal | BinaryOp::NotEqual => {
            let emit_lane_eq = |fx: &mut Fx<'_>, sa: Loc, sb: Loc, la: Lane, out: Reg| {
                if la.is_float() {
                    let va = read_fpr(fx.asm, sa, la, Xmm::XMM14);
                    let vb = read_fpr(fx.asm, sb, la, Xmm::XMM15);
                    if la.is_wide() {
                        fx.asm.ucomisd(va, vb);
                    } else {
                        fx.asm.ucomiss(va, vb);
                    }
                    // Ordered equality: `ZF == 1 && PF == 0`.
                    fx.asm.setcc(Cc::E, out);
                    fx.asm.setcc(Cc::Np, Reg::RCX);
                    fx.asm.and_rr(false, out, Reg::RCX);
                    fx.asm.movzx_8(out, out);
                } else {
                    let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
                    if !la.is_wide()
                        && let Loc::Const32(bits) = sb
                    {
                        fx.asm.cmp_ri(false, ra, bits as i32);
                    } else {
                        let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                        fx.asm.cmp_rr(la.is_wide(), ra, rb);
                    }
                    fx.asm.setcc(Cc::E, out);
                    fx.asm.movzx_8(out, out);
                }
            };
            if wa.len() == 1 {
                let (sa, la) = wa[0];
                let (sb, _) = wb[0];
                emit_lane_eq(fx, sa, sb, la, Reg::RAX);
                if op == BinaryOp::NotEqual {
                    fx.asm.xor_ri(false, Reg::RAX, 1);
                }
                store_gpr(fx.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
                return;
            }
            fx.asm.mov_imm32(Reg::RDX, 1);
            for (&(sa, la), &(sb, _)) in wa.iter().zip(&wb) {
                emit_lane_eq(fx, sa, sb, la, Reg::RAX);
                fx.asm.and_rr(false, Reg::RDX, Reg::RAX);
            }
            if op == BinaryOp::NotEqual {
                fx.asm.xor_ri(false, Reg::RDX, 1);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::RDX, Lane::I32);
        }

        BinaryOp::And | BinaryOp::Or => {
            let (sa, la) = wa[0];
            let (sb, _) = wb[0];
            load_gpr(fx.asm, Reg::RAX, sa, la);
            let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
            if op == BinaryOp::And {
                fx.asm.and_rr(false, Reg::RAX, rb);
            } else {
                fx.asm.or_rr(false, Reg::RAX, rb);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
        }

        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, _), (d, _)| {
                let wide = la.is_wide();
                if !wide && let Loc::Const32(bits) = sb {
                    let rd = dst_gpr(d, Reg::RAX);
                    load_gpr(fx.asm, rd, sa, la);
                    match op {
                        BinaryOp::BitAnd => fx.asm.and_ri(false, rd, bits as i32),
                        BinaryOp::BitOr => fx.asm.or_ri(false, rd, bits as i32),
                        _ => fx.asm.xor_ri(false, rd, bits as i32),
                    }
                    commit_gpr(fx.asm, d, rd, la);
                } else {
                    let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                    let rd = match d {
                        Loc::Gpr(r) if r != rb => r,
                        _ => Reg::RAX,
                    };
                    load_gpr(fx.asm, rd, sa, la);
                    match op {
                        BinaryOp::BitAnd => fx.asm.and_rr(wide, rd, rb),
                        BinaryOp::BitOr => fx.asm.or_rr(wide, rd, rb),
                        _ => fx.asm.xor_rr(wide, rd, rb),
                    }
                    commit_gpr(fx.asm, d, rd, la);
                }
            });
        }

        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
            zip2(fx, &wa, &wb, dst_locs, |fx, (sa, la), (sb, lb), (d, _)| {
                let wide = la.is_wide();
                if !wide && let Loc::Const32(bits) = sb {
                    let sh = (bits & 31) as u8;
                    let rd = dst_gpr(d, Reg::RAX);
                    if op == BinaryOp::Shl
                        && let Loc::Gpr(ra) = sa
                        && rd != ra
                        && (1..=3).contains(&sh)
                    {
                        if sh == 1 {
                            fx.asm.lea32_sib(rd, ra, ra, 0, 0);
                        } else {
                            fx.asm.lea32_scaled(rd, ra, sh, 0);
                        }
                        commit_gpr(fx.asm, d, rd, la);
                        return;
                    }
                    load_gpr(fx.asm, rd, sa, la);
                    if sh > 0 {
                        match op {
                            BinaryOp::Shl => fx.asm.shl_ri(false, rd, sh),
                            BinaryOp::Shr => fx.asm.sar_ri(false, rd, sh),
                            _ => fx.asm.shr_ri(false, rd, sh),
                        }
                    }
                    commit_gpr(fx.asm, d, rd, la);
                } else {
                    load_gpr(fx.asm, Reg::RAX, sa, la);
                    load_gpr(fx.asm, Reg::RCX, sb, lb);
                    // x86-64 `SHL/SAR/SHR r, CL` masks CL modulo 32 (32-bit) / 64 (64-bit) in hardware.
                    match op {
                        BinaryOp::Shl => fx.asm.shl_cl(wide, Reg::RAX),
                        BinaryOp::Shr => fx.asm.sar_cl(wide, Reg::RAX),
                        _ => fx.asm.shr_cl(wide, Reg::RAX),
                    }
                    store_gpr(fx.asm, d, Reg::RAX, la);
                }
            });
        }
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
                let va = read_fpr(fx.asm, s, lane, Xmm::XMM14);
                let vd = dst_fpr(d, Xmm::XMM14);
                match (wide, intrinsic) {
                    (false, Intrinsic::Floor) => fx.asm.roundss(vd, va, round_mode::FLOOR),
                    (false, Intrinsic::Ceil) => fx.asm.roundss(vd, va, round_mode::CEIL),
                    (false, Intrinsic::Round) => fx.asm.roundss(vd, va, round_mode::NEAREST),
                    (false, Intrinsic::Trunc) => fx.asm.roundss(vd, va, round_mode::TRUNC),
                    (false, _) => fx.asm.sqrtss(vd, va),
                    (true, Intrinsic::Floor) => fx.asm.roundsd(vd, va, round_mode::FLOOR),
                    (true, Intrinsic::Ceil) => fx.asm.roundsd(vd, va, round_mode::CEIL),
                    (true, Intrinsic::Round) => fx.asm.roundsd(vd, va, round_mode::NEAREST),
                    (true, Intrinsic::Trunc) => fx.asm.roundsd(vd, va, round_mode::TRUNC),
                    (true, _) => fx.asm.sqrtsd(vd, va),
                }
                commit_fpr(fx.asm, d, vd, lane);
            }
        }

        Intrinsic::Fract => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_fpr(fx.asm, Xmm::XMM14, s, lane);
                if wide {
                    fx.asm.roundsd(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
                    fx.asm.subsd(Xmm::XMM14, Xmm::XMM15);
                } else {
                    fx.asm.roundss(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
                    fx.asm.subss(Xmm::XMM14, Xmm::XMM15);
                }
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
        }

        Intrinsic::Abs if is_int0 => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_gpr(fx.asm, Reg::RAX, s, lane);
                fx.asm.mov_rr(wide, Reg::RCX, Reg::RAX);
                fx.asm.neg(wide, Reg::RCX);
                fx.asm.test_rr(wide, Reg::RAX, Reg::RAX);
                fx.asm.cmov(wide, Cc::S, Reg::RAX, Reg::RCX);
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
        }

        Intrinsic::Abs => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                load_fpr(fx.asm, Xmm::XMM14, s, lane);
                if lane.is_wide() {
                    load_f64_imm(fx.asm, Xmm::XMM15, 0x7FFF_FFFF_FFFF_FFFF);
                } else {
                    load_f32_imm(fx.asm, Xmm::XMM15, 0x7FFF_FFFF);
                }
                fx.asm.andps(Xmm::XMM14, Xmm::XMM15);
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
        }

        Intrinsic::Sign if is_int0 => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_gpr(fx.asm, Reg::RAX, s, lane);
                fx.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                fx.asm.mov_imm32(Reg::RDX, 1);
                if wide {
                    fx.asm.mov_imm64(Reg::R11, (-1i64) as u64);
                } else {
                    fx.asm.mov_imm32(Reg::R11, (-1i32) as u32);
                }
                fx.asm.test_rr(wide, Reg::RAX, Reg::RAX);
                fx.asm.cmov(wide, Cc::G, Reg::RCX, Reg::RDX);
                fx.asm.cmov(wide, Cc::L, Reg::RCX, Reg::R11);
                store_gpr(fx.asm, d, Reg::RCX, lane);
            }
        }

        Intrinsic::Sign => {
            for (&(d, lane), &(s, _)) in dst_locs.iter().zip(&w[0]) {
                let wide = lane.is_wide();
                load_fpr(fx.asm, Xmm::XMM14, s, lane);
                fx.asm.pxor(Xmm::XMM15, Xmm::XMM15); // 0.0
                fx.asm.pxor(Xmm::XMM0, Xmm::XMM0); // result = 0.0 (for 0.0 and NaN)
                let check_neg = fx.asm.label();
                let done = fx.asm.label();
                if wide {
                    fx.asm.ucomisd(Xmm::XMM14, Xmm::XMM15);
                } else {
                    fx.asm.ucomiss(Xmm::XMM14, Xmm::XMM15);
                }
                fx.asm.jcc(Cc::Be, check_neg); // <= 0 or NaN
                if wide {
                    load_f64_imm(fx.asm, Xmm::XMM0, 1.0f64.to_bits());
                } else {
                    load_f32_imm(fx.asm, Xmm::XMM0, 1.0f32.to_bits());
                }
                fx.asm.jmp(done);

                fx.asm.bind(check_neg);
                if wide {
                    fx.asm.ucomisd(Xmm::XMM15, Xmm::XMM14); // 0.0 > x (ordered!)
                } else {
                    fx.asm.ucomiss(Xmm::XMM15, Xmm::XMM14);
                }
                fx.asm.jcc(Cc::Be, done); // 0.0 <= x or NaN
                if wide {
                    load_f64_imm(fx.asm, Xmm::XMM0, (-1.0f64).to_bits());
                } else {
                    load_f32_imm(fx.asm, Xmm::XMM0, (-1.0f32).to_bits());
                }
                fx.asm.bind(done);
                store_fpr(fx.asm, d, Xmm::XMM0, lane);
            }
        }

        Intrinsic::Fma => {
            if fx.target.features.fma {
                zip3(
                    fx,
                    &w[0],
                    &w[1],
                    &w[2],
                    dst_locs,
                    |fx, (sa, la), (sb, _), (sc, _), (d, _)| {
                        let wide = la.is_wide();
                        let vb = read_fpr(fx.asm, sb, la, Xmm::XMM15);
                        let vc = read_fpr(fx.asm, sc, la, Xmm::XMM0);
                        let vd = match d {
                            Loc::Fpr(r) if r != vb && r != vc => r,
                            _ => Xmm::XMM14,
                        };
                        load_fpr(fx.asm, vd, sa, la);
                        if wide {
                            fx.asm.vfmadd213sd(vd, vb, vc);
                        } else {
                            fx.asm.vfmadd213ss(vd, vb, vc);
                        }
                        commit_fpr(fx.asm, d, vd, la);
                    },
                );
            } else {
                zip3(
                    fx,
                    &w[0],
                    &w[1],
                    &w[2],
                    dst_locs,
                    |fx, (sa, la), (sb, _), (sc, _), (d, _)| {
                        emit_parallel_moves(
                            fx.asm,
                            &[
                                (Loc::Fpr(Xmm::XMM0), sa, la),
                                (Loc::Fpr(Xmm::XMM1), sb, la),
                                (Loc::Fpr(Xmm::XMM2), sc, la),
                            ],
                        );
                        let addr = if la.is_wide() {
                            crate::entelechy_jit_fma as *const () as usize
                        } else {
                            crate::entelechy_jit_fmaf as *const () as usize
                        };
                        fx.asm.call_abs(addr, Reg::R11);
                        store_fpr(fx.asm, d, Xmm::XMM0, la);
                    },
                );
            }
        }

        Intrinsic::Popcount => {
            let (s, la) = w[0][0];
            let ra = read_gpr(fx.asm, s, la, Reg::RAX);
            let rd = dst_gpr(dst_locs[0].0, Reg::RAX);
            fx.asm.popcnt(la.is_wide(), rd, ra);
            commit_gpr(fx.asm, dst_locs[0].0, rd, la);
        }

        Intrinsic::Clz => {
            let (s, la) = w[0][0];
            let wide = la.is_wide();
            let ra = read_gpr(fx.asm, s, la, Reg::RAX);
            let is_zero = fx.asm.label();
            let done = fx.asm.label();
            fx.asm.test_rr(wide, ra, ra);
            fx.asm.jcc(Cc::E, is_zero);
            fx.asm.bsr(wide, Reg::RCX, ra);
            fx.asm.xor_ri(wide, Reg::RCX, if wide { 63 } else { 31 });
            fx.asm.jmp(done);
            fx.asm.bind(is_zero);
            fx.asm.mov_imm32(Reg::RCX, if wide { 64 } else { 32 });
            fx.asm.bind(done);
            store_gpr(fx.asm, dst_locs[0].0, Reg::RCX, la);
        }

        Intrinsic::Ctz => {
            let (s, la) = w[0][0];
            let wide = la.is_wide();
            let ra = read_gpr(fx.asm, s, la, Reg::RAX);
            if fx.target.features.bmi1 {
                let rd = dst_gpr(dst_locs[0].0, Reg::RAX);
                fx.asm.tzcnt(wide, rd, ra);
                commit_gpr(fx.asm, dst_locs[0].0, rd, la);
            } else {
                let is_zero = fx.asm.label();
                let done = fx.asm.label();
                fx.asm.test_rr(wide, ra, ra);
                fx.asm.jcc(Cc::E, is_zero);
                fx.asm.bsf(wide, Reg::RCX, ra);
                fx.asm.jmp(done);
                fx.asm.bind(is_zero);
                fx.asm.mov_imm32(Reg::RCX, if wide { 64 } else { 32 });
                fx.asm.bind(done);
                store_gpr(fx.asm, dst_locs[0].0, Reg::RCX, la);
            }
        }

        Intrinsic::Rotl | Intrinsic::Rotr => {
            let (sv, lv) = w[0][0];
            let (sc, lc) = w[1][0];
            let wide = lv.is_wide();
            load_gpr(fx.asm, Reg::RAX, sv, lv);
            load_gpr(fx.asm, Reg::RCX, sc, lc);
            // Entelechy masks rotate count by `& 31` for 32-bit, `& 63` for 64-bit (`& 31` matches aarch64).
            fx.asm.and_ri(false, Reg::RCX, 31);
            if intrinsic == Intrinsic::Rotl {
                fx.asm.rol_cl(wide, Reg::RAX);
            } else {
                fx.asm.ror_cl(wide, Reg::RAX);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::RAX, lv);
        }

        Intrinsic::Ult => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
            let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
            let rd = dst_gpr(dst_locs[0].0, Reg::RAX);
            fx.asm.cmp_rr(la.is_wide(), ra, rb);
            fx.asm.setcc(Cc::B, rd);
            fx.asm.movzx_8(rd, rd);
            commit_gpr(fx.asm, dst_locs[0].0, rd, Lane::I32);
        }

        Intrinsic::Udiv | Intrinsic::Urem => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            let wide = la.is_wide();
            load_gpr(fx.asm, Reg::RAX, sa, la);
            load_gpr(fx.asm, Reg::RCX, sb, la);
            let nz = fx.asm.label();
            fx.asm.test_rr(wide, Reg::RCX, Reg::RCX);
            fx.asm.jcc(Cc::Ne, nz);
            fx.emit_record_failure_inline(failure::DIVISION_BY_ZERO);
            fx.asm.mov_imm32(Reg::RCX, 1);
            fx.asm.bind(nz);
            fx.asm.xor_rr(false, Reg::RDX, Reg::RDX);
            fx.asm.div(wide, Reg::RCX);
            let res = if intrinsic == Intrinsic::Udiv {
                Reg::RAX
            } else {
                Reg::RDX
            };
            store_gpr(fx.asm, dst_locs[0].0, res, la);
        }

        Intrinsic::Mulhi | Intrinsic::Umulhi => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            load_gpr(fx.asm, Reg::RAX, sa, la);
            load_gpr(fx.asm, Reg::RCX, sb, la);
            if intrinsic == Intrinsic::Mulhi {
                fx.asm.imul_1(false, Reg::RCX);
            } else {
                fx.asm.mul_1(false, Reg::RCX);
            }
            store_gpr(fx.asm, dst_locs[0].0, Reg::RDX, Lane::I32);
        }

        Intrinsic::Bits => {
            let (s, _) = w[0][0];
            load_fpr(fx.asm, Xmm::XMM14, s, Lane::F32);
            fx.asm.movd_r_xmm(Reg::RAX, Xmm::XMM14);
            store_gpr(fx.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
        }

        Intrinsic::FromBits => {
            let (s, _) = w[0][0];
            load_gpr(fx.asm, Reg::RAX, s, Lane::I32);
            fx.asm.movd_xmm_r(Xmm::XMM14, Reg::RAX);
            store_fpr(fx.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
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
            let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
            let rd = match dst_locs[0].0 {
                Loc::Gpr(r) if r != rb => r,
                _ => Reg::RAX,
            };
            load_gpr(fx.asm, rd, sa, la);
            match intrinsic {
                Intrinsic::AddWrap => fx.asm.add_rr(wide, rd, rb),
                Intrinsic::SubWrap => fx.asm.sub_rr(wide, rd, rb),
                _ => fx.asm.imul_rr(wide, rd, rb),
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
                    load_gpr(fx.asm, Reg::RAX, sa, la);
                    let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                    fx.asm.cmp_rr(la.is_wide(), Reg::RAX, rb);
                    fx.asm.cmov(la.is_wide(), Cc::G, Reg::RAX, rb);
                    store_gpr(fx.asm, d, Reg::RAX, la);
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
                    load_gpr(fx.asm, Reg::RAX, sa, la);
                    let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                    fx.asm.cmp_rr(la.is_wide(), Reg::RAX, rb);
                    fx.asm.cmov(la.is_wide(), Cc::L, Reg::RAX, rb);
                    store_gpr(fx.asm, d, Reg::RAX, la);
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
                    load_fpr(fx.asm, Xmm::XMM14, sa, la);
                    load_fpr(fx.asm, Xmm::XMM15, sb, la);
                    emit_float_minmax_num(fx.asm, la.is_wide(), false, Xmm::XMM14, Xmm::XMM15);
                    store_fpr(fx.asm, d, Xmm::XMM14, la);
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
                    load_fpr(fx.asm, Xmm::XMM14, sa, la);
                    load_fpr(fx.asm, Xmm::XMM15, sb, la);
                    emit_float_minmax_num(fx.asm, la.is_wide(), true, Xmm::XMM14, Xmm::XMM15);
                    store_fpr(fx.asm, d, Xmm::XMM14, la);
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
                    load_gpr(fx.asm, Reg::RAX, sv, lv);
                    let rlo = read_gpr(fx.asm, slo, lv, Reg::RCX);
                    let rhi = read_gpr(fx.asm, shi, lv, Reg::RDX);
                    fx.asm.cmp_rr(wide, Reg::RAX, rlo);
                    fx.asm.cmov(wide, Cc::L, Reg::RAX, rlo);
                    fx.asm.cmp_rr(wide, Reg::RAX, rhi);
                    fx.asm.cmov(wide, Cc::G, Reg::RAX, rhi);
                    store_gpr(fx.asm, d, Reg::RAX, lv);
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
                    load_fpr(fx.asm, Xmm::XMM14, sv, lv);
                    load_fpr(fx.asm, Xmm::XMM15, slo, lv);
                    emit_float_minmax_num(fx.asm, wide, true, Xmm::XMM14, Xmm::XMM15);
                    load_fpr(fx.asm, Xmm::XMM15, shi, lv);
                    emit_float_minmax_num(fx.asm, wide, false, Xmm::XMM14, Xmm::XMM15);
                    store_fpr(fx.asm, d, Xmm::XMM14, lv);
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
                    load_fpr(fx.asm, Xmm::XMM14, sa, la);
                    load_fpr(fx.asm, Xmm::XMM15, sb, la);
                    load_fpr(fx.asm, Xmm::XMM0, st, la);
                    if wide {
                        fx.asm.subsd(Xmm::XMM15, Xmm::XMM14);
                        fx.asm.mulsd(Xmm::XMM15, Xmm::XMM0);
                        fx.asm.addsd(Xmm::XMM14, Xmm::XMM15);
                    } else {
                        fx.asm.subss(Xmm::XMM15, Xmm::XMM14);
                        fx.asm.mulss(Xmm::XMM15, Xmm::XMM0);
                        fx.asm.addss(Xmm::XMM14, Xmm::XMM15);
                    }
                    store_fpr(fx.asm, d, Xmm::XMM14, la);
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
                    load_fpr(fx.asm, Xmm::XMM14, sedge, la);
                    load_fpr(fx.asm, Xmm::XMM15, sx, la);
                    fx.asm.pxor(Xmm::XMM0, Xmm::XMM0);
                    let done = fx.asm.label();
                    if wide {
                        fx.asm.ucomisd(Xmm::XMM15, Xmm::XMM14); // x >= edge (ordered)
                    } else {
                        fx.asm.ucomiss(Xmm::XMM15, Xmm::XMM14);
                    }
                    fx.asm.jcc(Cc::B, done); // x < edge or NaN -> 0.0
                    fx.asm.jcc(Cc::P, done); // NaN -> 0.0
                    if wide {
                        load_f64_imm(fx.asm, Xmm::XMM0, 1.0f64.to_bits());
                    } else {
                        load_f32_imm(fx.asm, Xmm::XMM0, 1.0f32.to_bits());
                    }
                    fx.asm.bind(done);
                    store_fpr(fx.asm, d, Xmm::XMM0, la);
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
                    load_fpr(fx.asm, Xmm::XMM0, slo, la);
                    load_fpr(fx.asm, Xmm::XMM15, shi, la);
                    load_fpr(fx.asm, Xmm::XMM14, sx, la);
                    if wide {
                        fx.asm.subsd(Xmm::XMM14, Xmm::XMM0); // x - lo
                        fx.asm.subsd(Xmm::XMM15, Xmm::XMM0); // hi - lo
                        fx.asm.divsd(Xmm::XMM14, Xmm::XMM15); // t
                        fx.asm.pxor(Xmm::XMM15, Xmm::XMM15);
                        emit_float_minmax_num(fx.asm, true, true, Xmm::XMM14, Xmm::XMM15);
                        load_f64_imm(fx.asm, Xmm::XMM15, 1.0f64.to_bits());
                        emit_float_minmax_num(fx.asm, true, false, Xmm::XMM14, Xmm::XMM15);
                        fx.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                        fx.asm.mulsd(Xmm::XMM0, Xmm::XMM14); // t*t
                        load_f64_imm(fx.asm, Xmm::XMM15, 2.0f64.to_bits());
                        fx.asm.mulsd(Xmm::XMM14, Xmm::XMM15); // 2*t
                        load_f64_imm(fx.asm, Xmm::XMM15, 3.0f64.to_bits());
                        fx.asm.subsd(Xmm::XMM15, Xmm::XMM14); // 3 - 2*t
                        fx.asm.mulsd(Xmm::XMM0, Xmm::XMM15);
                    } else {
                        fx.asm.subss(Xmm::XMM14, Xmm::XMM0);
                        fx.asm.subss(Xmm::XMM15, Xmm::XMM0);
                        fx.asm.divss(Xmm::XMM14, Xmm::XMM15);
                        fx.asm.pxor(Xmm::XMM15, Xmm::XMM15);
                        emit_float_minmax_num(fx.asm, false, true, Xmm::XMM14, Xmm::XMM15);
                        load_f32_imm(fx.asm, Xmm::XMM15, 1.0f32.to_bits());
                        emit_float_minmax_num(fx.asm, false, false, Xmm::XMM14, Xmm::XMM15);
                        fx.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                        fx.asm.mulss(Xmm::XMM0, Xmm::XMM14);
                        load_f32_imm(fx.asm, Xmm::XMM15, 2.0f32.to_bits());
                        fx.asm.mulss(Xmm::XMM14, Xmm::XMM15);
                        load_f32_imm(fx.asm, Xmm::XMM15, 3.0f32.to_bits());
                        fx.asm.subss(Xmm::XMM15, Xmm::XMM14);
                        fx.asm.mulss(Xmm::XMM0, Xmm::XMM15);
                    }
                    store_fpr(fx.asm, d, Xmm::XMM0, la);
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
                load_fpr(fx.asm, Xmm::XMM0, s, lane);
                fx.asm.call_abs(addr, Reg::R11);
                store_fpr(fx.asm, d, Xmm::XMM0, lane);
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
                        &[(Loc::Fpr(Xmm::XMM0), sa, la), (Loc::Fpr(Xmm::XMM1), sb, la)],
                    );
                    let addr = if la.is_wide() {
                        crate::entelechy_jit_pow as *const () as usize
                    } else {
                        crate::entelechy_jit_powf as *const () as usize
                    };
                    fx.asm.call_abs(addr, Reg::R11);
                    store_fpr(fx.asm, d, Xmm::XMM0, la);
                },
            );
        }

        Intrinsic::Atan2 => {
            let (sa, la) = w[0][0];
            let (sb, _) = w[1][0];
            emit_parallel_moves(
                fx.asm,
                &[(Loc::Fpr(Xmm::XMM0), sa, la), (Loc::Fpr(Xmm::XMM1), sb, la)],
            );
            let addr = if la.is_wide() {
                crate::entelechy_jit_atan2 as *const () as usize
            } else {
                crate::entelechy_jit_atan2f as *const () as usize
            };
            fx.asm.call_abs(addr, Reg::R11);
            store_fpr(fx.asm, dst_locs[0].0, Xmm::XMM0, la);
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
            load_fpr(fx.asm, Xmm::XMM14, s, s_lane);
            if to == Lane::F64 {
                fx.asm.cvtss2sd(Xmm::XMM14, Xmm::XMM14);
            } else {
                fx.asm.cvtsd2ss(Xmm::XMM14, Xmm::XMM14);
            }
            store_fpr(fx.asm, d, Xmm::XMM14, to);
        }
        (true, false) => {
            load_fpr(fx.asm, Xmm::XMM14, s, s_lane);
            emit_float_to_sint_sat(fx.asm, s_lane.is_wide(), to.is_wide(), Xmm::XMM14);
            store_gpr(fx.asm, d, Reg::RAX, to);
        }
        (false, true) => {
            load_gpr(fx.asm, Reg::RAX, s, s_lane);
            if to == Lane::F64 {
                fx.asm.cvtsi2sd(s_lane.is_wide(), Xmm::XMM14, Reg::RAX);
            } else {
                fx.asm.cvtsi2ss(s_lane.is_wide(), Xmm::XMM14, Reg::RAX);
            }
            store_fpr(fx.asm, d, Xmm::XMM14, to);
        }
        (false, false) => {
            load_gpr(fx.asm, Reg::RAX, s, s_lane);
            if to == Lane::I64 {
                fx.asm.movsx_32_64(Reg::RAX, Reg::RAX);
            }
            store_gpr(fx.asm, d, Reg::RAX, to);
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

/// Loads an element's lanes from base pointer `ptr_reg` (`RDX` or `R11`, never `RAX`).
fn emit_field_loads(fx: &mut Fx<'_>, input: u32, ptr_reg: Reg, dst_locs: &[(Loc, Lane)]) {
    let enc = port_encoding(fx.module, input);
    if enc == Encoding::Word {
        let mut off = 0i32;
        for &(d, lane) in dst_locs {
            if lane.is_float() {
                let vd = dst_fpr(d, Xmm::XMM14);
                if lane.is_wide() {
                    fx.asm.movsd_rm(vd, ptr_reg, off);
                } else {
                    fx.asm.movss_rm(vd, ptr_reg, off);
                }
                commit_fpr(fx.asm, d, vd, lane);
            } else {
                let rd = match d {
                    Loc::Gpr(r) if r != ptr_reg => r,
                    _ => Reg::RAX,
                };
                fx.asm.mov_rm(lane.is_wide(), rd, ptr_reg, off);
                commit_gpr(fx.asm, d, rd, lane);
            }
            off += lane.bytes() as i32;
        }
        return;
    }

    let unit = enc.bytes() as i32;
    if enc == Encoding::F16 {
        let save_off = fx.scratch_off;
        fx.asm.mov_mr(true, Reg::RSP, save_off, ptr_reg);
        let arg0 = if fx.target.win64 { Reg::RCX } else { Reg::RDI };
        for (k, &(d, lane)) in dst_locs.iter().enumerate() {
            fx.asm.mov_rm(true, Reg::RAX, Reg::RSP, save_off);
            fx.asm.movzx_rm16(arg0, Reg::RAX, (k as i32) * unit);
            fx.asm
                .call_abs(crate::entelechy_jit_half as *const () as usize, Reg::R11);
            fx.asm.movd_xmm_r(Xmm::XMM14, Reg::RAX);
            store_fpr(fx.asm, d, Xmm::XMM14, lane);
        }
        return;
    }

    for (k, &(d, lane)) in dst_locs.iter().enumerate() {
        let off = (k as i32) * unit;
        match enc {
            Encoding::U8 => {
                fx.asm.movzx_rm8(Reg::RAX, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
            Encoding::I8 => {
                fx.asm.movsx_rm8(Reg::RAX, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
            Encoding::U16 => {
                fx.asm.movzx_rm16(Reg::RAX, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
            Encoding::I16 => {
                fx.asm.movsx_rm16(Reg::RAX, ptr_reg, off);
                store_gpr(fx.asm, d, Reg::RAX, lane);
            }
            Encoding::Unorm8 => {
                fx.asm.movzx_rm8(Reg::RAX, ptr_reg, off);
                fx.asm.cvtsi2ss(false, Xmm::XMM14, Reg::RAX);
                load_f32_imm(fx.asm, Xmm::XMM15, encoding::UNORM8.to_bits());
                fx.asm.mulss(Xmm::XMM14, Xmm::XMM15);
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
            Encoding::Unorm16 => {
                fx.asm.movzx_rm16(Reg::RAX, ptr_reg, off);
                fx.asm.cvtsi2ss(false, Xmm::XMM14, Reg::RAX);
                load_f32_imm(fx.asm, Xmm::XMM15, encoding::UNORM16.to_bits());
                fx.asm.mulss(Xmm::XMM14, Xmm::XMM15);
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
            Encoding::Snorm8 => {
                fx.asm.movsx_rm8(Reg::RAX, ptr_reg, off);
                fx.asm.cvtsi2ss(false, Xmm::XMM14, Reg::RAX);
                load_f32_imm(fx.asm, Xmm::XMM15, encoding::SNORM8.to_bits());
                fx.asm.mulss(Xmm::XMM14, Xmm::XMM15);
                load_f32_imm(fx.asm, Xmm::XMM15, (-1.0f32).to_bits());
                emit_float_minmax_num(fx.asm, false, true, Xmm::XMM14, Xmm::XMM15);
                store_fpr(fx.asm, d, Xmm::XMM14, lane);
            }
            Encoding::F16 | Encoding::Word => unreachable!(),
        }
    }
}

/// Computes `dst_ptr = words + u64(idx_reg) * element_bytes` into `RDX` (`idx_reg` is `RAX`).
fn emit_element_ptr(fx: &mut Fx<'_>, input: u32, dst_ptr: Reg) {
    let port = &fx.module.manifest.inputs[input as usize];
    let static_bytes = port
        .ty
        .schema
        .uniform_encoding()
        .map(|enc| (port.ty.schema.value_words() * enc.bytes()) as u32)
        .filter(|&b| b.is_power_of_two() && b <= 8);

    // Zero-extend `EAX` -> `RAX`.
    fx.asm.mov_rr(false, Reg::RAX, Reg::RAX);
    if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.mov_rm(true, dst_ptr, Reg::RSP, sv.words_off);
        if let Some(bytes) = static_bytes {
            fx.asm
                .lea_sib(dst_ptr, dst_ptr, Reg::RAX, bytes.trailing_zeros() as u8, 0);
        } else {
            fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, sv.element_off);
            fx.asm.imul_rr(true, Reg::RAX, Reg::RCX);
            fx.asm.add_rr(true, dst_ptr, Reg::RAX);
        }
    } else if let Some(lv) = fx.light_views[input as usize] {
        fx.asm.mov_rm(true, dst_ptr, Reg::RSP, lv.words_off);
        if let Some(bytes) = static_bytes {
            fx.asm
                .lea_sib(dst_ptr, dst_ptr, Reg::RAX, bytes.trailing_zeros() as u8, 0);
        } else {
            fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, lv.element_off);
            fx.asm.imul_rr(true, Reg::RAX, Reg::RCX);
            fx.asm.add_rr(true, dst_ptr, Reg::RAX);
        }
    } else {
        fx.load_view_ptr(Reg::R11, input);
        fx.asm.mov_rm(true, dst_ptr, Reg::R11, offsets::VIEW_WORDS);
        if let Some(bytes) = static_bytes {
            fx.asm
                .lea_sib(dst_ptr, dst_ptr, Reg::RAX, bytes.trailing_zeros() as u8, 0);
        } else {
            fx.asm
                .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_BYTES);
            fx.asm.imul_rr(true, Reg::RAX, Reg::RCX);
            fx.asm.add_rr(true, dst_ptr, Reg::RAX);
        }
    }
}

/// Returns `true` when `inst` is a single-lane comparison or logical `Not`
/// whose result can be tested directly on `EFLAGS` via [`emit_compare_flags`].
///
/// Note: float `==` and `!=` require testing both `ZF` and `PF` (unordered NaN),
/// so they are excluded and continue using the NaN-exact `SETcc` sequence.
pub(crate) fn is_fusable_cond(fx: &Fx<'_>, inst: &Instruction) -> bool {
    match &inst.op {
        Op::Binary(
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual,
            a,
            _,
        ) => fx.plan.values[a.0 as usize].len() == 1,
        Op::Binary(BinaryOp::Equal | BinaryOp::NotEqual, a, _) => {
            let locs = &fx.plan.values[a.0 as usize];
            locs.len() == 1 && !locs[0].1.is_float()
        }
        Op::Intrinsic(Intrinsic::Ult, _) | Op::Unary(UnaryOp::Not, _) => true,
        _ => false,
    }
}

/// Emits `CMP` / `TEST` / `UCOMISS` / `UCOMISD` setting x86-64 `EFLAGS` for
/// `cond_inst` (which must satisfy [`is_fusable_cond`]) and returns the [`Cc`]
/// that holds when `cond_inst` evaluates to `true`.
///
/// When `prev_bitand` is `Some((bitand_id, x, mask))` and `cond_inst` tests
/// `bitand_id == 0` / `bitand_id != 0`, emits a single `TEST` directly on `(x, mask)`.
pub(crate) fn emit_compare_flags(
    fx: &mut Fx<'_>,
    cond_inst: &Instruction,
    prev_bitand: Option<(ValueId, ValueId, ValueId)>,
) -> Cc {
    match &cond_inst.op {
        Op::Unary(UnaryOp::Not, a) => {
            let (sa, la) = fx.plan.values[a.0 as usize][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
            fx.asm.test_rr(false, ra, ra);
            Cc::E
        }
        Op::Intrinsic(Intrinsic::Ult, args) => {
            let (sa, la) = fx.plan.values[args[0].0 as usize][0];
            let (sb, _) = fx.plan.values[args[1].0 as usize][0];
            let ra = read_gpr(fx.asm, sa, la, Reg::RAX);
            if !la.is_wide()
                && let Loc::Const32(bits) = sb
            {
                fx.asm.cmp_ri(false, ra, bits as i32);
            } else {
                let rb = read_gpr(fx.asm, sb, la, Reg::RCX);
                fx.asm.cmp_rr(la.is_wide(), ra, rb);
            }
            Cc::B
        }
        Op::Binary(op, a, b) => {
            let (sa, la) = fx.plan.values[a.0 as usize][0];
            let (sb, _) = fx.plan.values[b.0 as usize][0];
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
                            (_, Loc::Const32(m)) => Some((sx, m as i32)),
                            (Loc::Const32(m), _) => Some((sm, m as i32)),
                            _ => None,
                        };
                        if let Some((sv, mask)) = imm_pair {
                            let rx = read_gpr(fx.asm, sv, lx, Reg::RAX);
                            fx.asm.test_ri(false, rx, mask);
                            return if *op == BinaryOp::Equal {
                                Cc::E
                            } else {
                                Cc::Ne
                            };
                        }
                    }
                    let rx = read_gpr(fx.asm, sx, lx, Reg::RAX);
                    let rm = read_gpr(fx.asm, sm, lx, Reg::RCX);
                    fx.asm.test_rr(wide, rx, rm);
                    return if *op == BinaryOp::Equal {
                        Cc::E
                    } else {
                        Cc::Ne
                    };
                }
            }
            if la.is_float() {
                let va = read_fpr(fx.asm, sa, la, Xmm::XMM14);
                let vb = read_fpr(fx.asm, sb, la, Xmm::XMM15);
                // NaN-safe float compares: `A` (`CF=0 && ZF=0`) and `Ae` (`CF=0`) are
                // both FALSE on NaN (`CF=1, ZF=1, PF=1`), and their inversions `Be`/`B`
                // are TRUE on NaN so `Jcc(invert, else_lbl)` branches to `else` cleanly!
                let (lhs, rhs, cc) = match op {
                    BinaryOp::Less => (vb, va, Cc::A),
                    BinaryOp::LessEqual => (vb, va, Cc::Ae),
                    BinaryOp::Greater => (va, vb, Cc::A),
                    _ => (va, vb, Cc::Ae),
                };
                if la.is_wide() {
                    fx.asm.ucomisd(lhs, rhs);
                } else {
                    fx.asm.ucomiss(lhs, rhs);
                }
                cc
            } else {
                let mut eff_op = *op;
                let mut lhs = sa;
                let mut rhs = sb;
                if !la.is_wide()
                    && matches!(lhs, Loc::Const32(_))
                    && !matches!(rhs, Loc::Const32(_))
                {
                    std::mem::swap(&mut lhs, &mut rhs);
                    eff_op = match eff_op {
                        BinaryOp::Less => BinaryOp::Greater,
                        BinaryOp::LessEqual => BinaryOp::GreaterEqual,
                        BinaryOp::Greater => BinaryOp::Less,
                        BinaryOp::GreaterEqual => BinaryOp::LessEqual,
                        other => other,
                    };
                }
                let ra = read_gpr(fx.asm, lhs, la, Reg::RAX);
                if !la.is_wide()
                    && let Loc::Const32(bits) = rhs
                {
                    if bits == 0 && matches!(eff_op, BinaryOp::Equal | BinaryOp::NotEqual) {
                        fx.asm.test_rr(false, ra, ra);
                    } else {
                        fx.asm.cmp_ri(false, ra, bits as i32);
                    }
                } else {
                    let rb = read_gpr(fx.asm, rhs, la, Reg::RCX);
                    fx.asm.cmp_rr(la.is_wide(), ra, rb);
                }
                match eff_op {
                    BinaryOp::Less => Cc::L,
                    BinaryOp::LessEqual => Cc::Le,
                    BinaryOp::Greater => Cc::G,
                    BinaryOp::GreaterEqual => Cc::Ge,
                    BinaryOp::Equal => Cc::E,
                    _ => Cc::Ne,
                }
            }
        }
        _ => unreachable!("is_fusable_cond checked"),
    }
}

/// Clamps signed `RAX` into `0..count-1` for `Rows` `At` / `Part`.
fn emit_clamp_rows_index(fx: &mut Fx<'_>, input: u32) {
    if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, sv.last_elem_off);
    } else if let Some(lv) = fx.light_views[input as usize] {
        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, lv.last_elem_off);
    } else {
        fx.load_view_ptr(Reg::R11, input);
        fx.asm
            .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_COUNT);
        fx.asm.sub_ri(false, Reg::RCX, 1);
    }
    fx.asm.xor_rr(false, Reg::RDX, Reg::RDX);
    fx.asm.test_rr(false, Reg::RAX, Reg::RAX);
    fx.asm.cmov(false, Cc::S, Reg::RAX, Reg::RDX);
    fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
    fx.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
}

/// Clamps float coordinates `(XMM14=x, [scratch]=y, [scratch+4]=z)` into linear index `RAX`.
fn emit_float_grid_index(fx: &mut Fx<'_>, input: u32, is_3d: bool) {
    // Scratch slots at `fx.scratch_off`: +0 = y_f32, +4 = z_f32, +8 = cx.
    let grid_slots = if let Some(sv) = fx.settled_views[input as usize] {
        Some((
            sv.width_off,
            sv.height_off,
            sv.last_x_off,
            sv.last_y_off,
            sv.last_z_off,
        ))
    } else {
        fx.light_views[input as usize]
            .and_then(|lv| lv.grid)
            .map(|g| {
                (
                    g.width_off,
                    g.height_off,
                    g.last_x_off,
                    g.last_y_off,
                    g.last_z_off,
                )
            })
    };
    if let Some((width_off, height_off, last_x_off, last_y_off, last_z_off)) = grid_slots {
        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, last_x_off);
        emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RAX); // cx
        fx.asm.mov_mr(false, Reg::RSP, fx.scratch_off + 8, Reg::RAX);

        fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off);
        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, last_y_off);
        emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RDX); // cy

        if is_3d {
            fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + 4);
            fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, last_z_off);
            emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RAX); // cz
            fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, height_off);
            fx.asm.imul_rr(false, Reg::RAX, Reg::RCX);
            fx.asm.add_rr(false, Reg::RDX, Reg::RAX); // cz * h + cy
        }
        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, width_off);
        fx.asm.imul_rr(false, Reg::RDX, Reg::RCX);
        fx.asm.mov_rm(false, Reg::RAX, Reg::RSP, fx.scratch_off + 8);
        fx.asm.add_rr(false, Reg::RAX, Reg::RDX);
    } else {
        fx.load_view_ptr(Reg::R11, input);
        fx.asm
            .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_WIDTH);
        fx.asm.sub_ri(false, Reg::RCX, 1);
        emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RAX); // cx
        fx.asm.mov_mr(false, Reg::RSP, fx.scratch_off + 8, Reg::RAX);

        fx.load_view_ptr(Reg::R11, input);
        fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off);
        fx.asm
            .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_HEIGHT);
        fx.asm.sub_ri(false, Reg::RCX, 1);
        emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RDX); // cy

        if is_3d {
            fx.load_view_ptr(Reg::R11, input);
            fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + 4);
            fx.asm
                .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_DEPTH);
            fx.asm.sub_ri(false, Reg::RCX, 1);
            emit_clamp_float_axis(fx.asm, Xmm::XMM14, Reg::RCX, Reg::RAX); // cz
            fx.asm
                .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_HEIGHT);
            fx.asm.imul_rr(false, Reg::RAX, Reg::RCX);
            fx.asm.add_rr(false, Reg::RDX, Reg::RAX);
        }
        fx.load_view_ptr(Reg::R11, input);
        fx.asm
            .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_WIDTH);
        fx.asm.imul_rr(false, Reg::RDX, Reg::RCX);
        fx.asm.mov_rm(false, Reg::RAX, Reg::RSP, fx.scratch_off + 8);
        fx.asm.add_rr(false, Reg::RAX, Reg::RDX);
    }
}

/// Computes linear clamped index for `sample(input)` into `RAX` (fallback when not settled).
fn emit_sample_index(fx: &mut Fx<'_>, input: u32) {
    let c = fx.coords.expect("sample() in entry point");
    fx.load_view_ptr(Reg::R11, input);
    // cz = umin(z, depth - 1)
    fx.asm.mov_rm(false, Reg::RAX, Reg::RSP, c.z_off);
    fx.asm
        .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_DEPTH);
    fx.asm.sub_ri(false, Reg::RCX, 1);
    fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
    fx.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
    // row = cz * height + umin(y, height - 1)
    fx.asm
        .mov_rm(false, Reg::RDX, Reg::R11, offsets::VIEW_HEIGHT);
    fx.asm.imul_rr(false, Reg::RAX, Reg::RDX);
    fx.asm.sub_ri(false, Reg::RDX, 1);
    fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, c.y_off);
    fx.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
    fx.asm.cmov(false, Cc::A, Reg::RCX, Reg::RDX);
    fx.asm.add_rr(false, Reg::RAX, Reg::RCX);
    // idx = row * width + umin(x, width - 1)
    fx.asm
        .mov_rm(false, Reg::RDX, Reg::R11, offsets::VIEW_WIDTH);
    fx.asm.imul_rr(false, Reg::RAX, Reg::RDX);
    fx.asm.sub_ri(false, Reg::RDX, 1);
    fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, c.x_off);
    fx.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
    fx.asm.cmov(false, Cc::A, Reg::RCX, Reg::RDX);
    fx.asm.add_rr(false, Reg::RAX, Reg::RCX);
}

pub(crate) fn emit_sample(fx: &mut Fx<'_>, input: u32, dst_locs: &[(Loc, Lane)]) {
    if let Some(sv) = fx.settled_views[input as usize] {
        fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, sv.at_off);
        emit_field_loads(fx, input, Reg::RDX, dst_locs);
        return;
    }
    emit_sample_index(fx, input);
    emit_element_ptr(fx, input, Reg::RDX);
    emit_field_loads(fx, input, Reg::RDX, dst_locs);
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
    match addr_ty {
        Type::Int => {
            let addr_loc = addr_locs[0].0;
            if let Loc::Const32(bits) = addr_loc {
                let c = bits as i32;
                if c <= 0 {
                    if let Some(sv) = fx.settled_views[input as usize] {
                        fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, sv.words_off);
                    } else if let Some(lv) = fx.light_views[input as usize] {
                        fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, lv.words_off);
                    } else {
                        fx.load_view_ptr(Reg::R11, input);
                        fx.asm.mov_rm(true, Reg::RDX, Reg::R11, offsets::VIEW_WORDS);
                    }
                    emit_field_loads(fx, input, Reg::RDX, dst_locs);
                    return;
                }
                fx.asm.mov_imm32(Reg::RAX, bits);
                if fx.safety.in_bounds_rows_at.contains(&id) {
                    fx.elided_checks += 1;
                } else {
                    if let Some(sv) = fx.settled_views[input as usize] {
                        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, sv.last_elem_off);
                    } else if let Some(lv) = fx.light_views[input as usize] {
                        fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, lv.last_elem_off);
                    } else {
                        fx.load_view_ptr(Reg::R11, input);
                        fx.asm
                            .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_COUNT);
                        fx.asm.sub_ri(false, Reg::RCX, 1);
                    }
                    fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                    fx.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
                }
            } else {
                load_gpr(fx.asm, Reg::RAX, addr_loc, Lane::I32);
                if fx.safety.in_bounds_rows_at.contains(&id) {
                    fx.elided_checks += 1;
                } else {
                    emit_clamp_rows_index(fx, input);
                }
            }
        }
        Type::Vec2 => {
            load_fpr(fx.asm, Xmm::XMM15, addr_locs[1].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, fx.scratch_off, Xmm::XMM15);
            load_fpr(fx.asm, Xmm::XMM14, addr_locs[0].0, Lane::F32);
            emit_float_grid_index(fx, input, false);
        }
        _ => {
            load_fpr(fx.asm, Xmm::XMM15, addr_locs[1].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, fx.scratch_off, Xmm::XMM15);
            load_fpr(fx.asm, Xmm::XMM15, addr_locs[2].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, fx.scratch_off + 4, Xmm::XMM15);
            load_fpr(fx.asm, Xmm::XMM14, addr_locs[0].0, Lane::F32);
            emit_float_grid_index(fx, input, true);
        }
    }

    // Single-lane direct SIB-indexed load `[words + RAX * scale]`!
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
                fx.asm.mov_rr(false, Reg::RAX, Reg::RAX); // zero-extend EAX -> RAX
                if let Some(sv) = fx.settled_views[input as usize] {
                    fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, sv.words_off);
                } else if let Some(lv) = fx.light_views[input as usize] {
                    fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, lv.words_off);
                } else {
                    fx.load_view_ptr(Reg::R11, input);
                    fx.asm.mov_rm(true, Reg::RDX, Reg::R11, offsets::VIEW_WORDS);
                }
                match (enc, lane) {
                    (Encoding::Word, Lane::I32) => {
                        let rd = dst_gpr(d, Reg::RAX);
                        fx.asm.mov_rm_sib(false, rd, Reg::RDX, Reg::RAX, 2, 0);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::Word, Lane::F32) => {
                        let vd = dst_fpr(d, Xmm::XMM14);
                        fx.asm.movss_rm_sib(vd, Reg::RDX, Reg::RAX);
                        commit_fpr(fx.asm, d, vd, lane);
                    }
                    (Encoding::U8, _) => {
                        let rd = dst_gpr(d, Reg::RAX);
                        fx.asm.movzx_rm8_sib(rd, Reg::RDX, Reg::RAX);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::I8, _) => {
                        let rd = dst_gpr(d, Reg::RAX);
                        fx.asm.movsx_rm8_sib(rd, Reg::RDX, Reg::RAX);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::U16, _) => {
                        let rd = dst_gpr(d, Reg::RAX);
                        fx.asm.movzx_rm16_sib(rd, Reg::RDX, Reg::RAX);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    (Encoding::I16, _) => {
                        let rd = dst_gpr(d, Reg::RAX);
                        fx.asm.movsx_rm16_sib(rd, Reg::RDX, Reg::RAX);
                        commit_gpr(fx.asm, d, rd, lane);
                    }
                    _ => unreachable!(),
                }
                return;
            }
        }
    }

    emit_element_ptr(fx, input, Reg::RDX);
    emit_field_loads(fx, input, Reg::RDX, dst_locs);
}

pub(crate) fn emit_part(
    fx: &mut Fx<'_>,
    id: ValueId,
    input: u32,
    at: Option<ValueId>,
    path: &[Step],
    dst_locs: &[(Loc, Lane)],
) {
    match at {
        None => {
            if let Some(sv) = fx.settled_views[input as usize] {
                fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, sv.at_off);
            } else {
                emit_sample_index(fx, input);
                emit_element_ptr(fx, input, Reg::RDX);
            }
        }
        Some(address) => {
            let addr_ty = fx.types[address.0 as usize];
            let addr_locs = fx.plan.values[address.0 as usize].clone();
            match addr_ty {
                Type::Int => {
                    load_gpr(fx.asm, Reg::RAX, addr_locs[0].0, Lane::I32);
                    if fx.safety.in_bounds_rows_at.contains(&id) {
                        fx.elided_checks += 1;
                    } else {
                        emit_clamp_rows_index(fx, input);
                    }
                }
                Type::Vec2 => {
                    load_fpr(fx.asm, Xmm::XMM15, addr_locs[1].0, Lane::F32);
                    fx.asm.movss_mr(Reg::RSP, fx.scratch_off, Xmm::XMM15);
                    load_fpr(fx.asm, Xmm::XMM14, addr_locs[0].0, Lane::F32);
                    emit_float_grid_index(fx, input, false);
                }
                _ => {
                    load_fpr(fx.asm, Xmm::XMM15, addr_locs[1].0, Lane::F32);
                    fx.asm.movss_mr(Reg::RSP, fx.scratch_off, Xmm::XMM15);
                    load_fpr(fx.asm, Xmm::XMM15, addr_locs[2].0, Lane::F32);
                    fx.asm.movss_mr(Reg::RSP, fx.scratch_off + 4, Xmm::XMM15);
                    load_fpr(fx.asm, Xmm::XMM14, addr_locs[0].0, Lane::F32);
                    emit_float_grid_index(fx, input, true);
                }
            }
            emit_element_ptr(fx, input, Reg::RDX);
        }
    }

    // Save element base ptr in `scratch_off` while computing path word offset.
    fx.asm.mov_mr(true, Reg::RSP, fx.scratch_off, Reg::RDX);
    let element_ty = fx.module.manifest.inputs[input as usize].element();
    let part = entelechy_ir::part_layout(&fx.module.structs, element_ty, path)
        .expect("validated part path");
    fx.asm.mov_imm32(Reg::RAX, part.base as u32);
    for (idx_id, count, stride) in part.steps {
        let (loc, lane) = fx.plan.values[idx_id.0 as usize][0];
        load_gpr(fx.asm, Reg::RCX, loc, lane);
        fx.asm.xor_rr(false, Reg::RDX, Reg::RDX);
        fx.asm.test_rr(false, Reg::RCX, Reg::RCX);
        fx.asm.cmov(false, Cc::S, Reg::RCX, Reg::RDX);
        fx.asm.mov_imm32(Reg::RDX, (count as u32).saturating_sub(1));
        fx.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
        fx.asm.cmov(false, Cc::A, Reg::RCX, Reg::RDX);
        fx.asm.imul_rri(false, Reg::RCX, Reg::RCX, stride as i32);
        fx.asm.add_rr(false, Reg::RAX, Reg::RCX);
    }
    let port_words = fx.module.manifest.inputs[input as usize]
        .ty
        .schema
        .value_words();
    let res_words =
        layout::byte_size(&dst_locs.iter().map(|&(_, l)| l).collect::<Vec<_>>()) as usize / 4;
    let max_word = port_words.saturating_sub(res_words) as u32;
    fx.asm.xor_rr(false, Reg::RDX, Reg::RDX);
    fx.asm.test_rr(false, Reg::RAX, Reg::RAX);
    fx.asm.cmov(false, Cc::S, Reg::RAX, Reg::RDX);
    fx.asm.mov_imm32(Reg::RCX, max_word);
    fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
    fx.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);

    let unit = port_encoding(fx.module, input).bytes() as u32;
    fx.asm.mov_rm(true, Reg::RDX, Reg::RSP, fx.scratch_off);
    fx.asm.mov_rr(false, Reg::RAX, Reg::RAX);
    if unit.is_power_of_two() && unit <= 8 {
        fx.asm
            .lea_sib(Reg::RDX, Reg::RDX, Reg::RAX, unit.trailing_zeros() as u8, 0);
    } else {
        fx.asm.imul_rri(true, Reg::RAX, Reg::RAX, unit as i32);
        fx.asm.add_rr(true, Reg::RDX, Reg::RAX);
    }

    emit_field_loads(fx, input, Reg::RDX, dst_locs);
}

pub(crate) fn emit_at_linear(
    fx: &mut Fx<'_>,
    input: u32,
    position: ValueId,
    dst_locs: &[(Loc, Lane)],
) {
    let pos_ty = fx.types[position.0 as usize];
    let pos_locs = fx.plan.values[position.0 as usize].clone();
    // Signature: `(ctx, input, x: f32, y: f32, z: f32, out: *mut u32)`.
    if fx.target.win64 {
        let mut fmoves = vec![(Loc::Fpr(Xmm::XMM2), pos_locs[0].0, Lane::F32)];
        if pos_ty != Type::Float {
            fmoves.push((Loc::Fpr(Xmm::XMM3), pos_locs[1].0, Lane::F32));
        }
        if pos_ty == Type::Vec3 {
            load_fpr(fx.asm, Xmm::XMM14, pos_locs[2].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
        } else {
            fx.asm.pxor(Xmm::XMM14, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
        }
        emit_parallel_moves(fx.asm, &fmoves);
        if pos_ty == Type::Float {
            fx.asm.pxor(Xmm::XMM3, Xmm::XMM3);
        }
        fx.asm.lea(Reg::RAX, Reg::RSP, fx.scratch_off);
        fx.asm.mov_mr(true, Reg::RSP, 40, Reg::RAX);
        fx.asm.mov_rr(true, Reg::RCX, Reg::R12);
        fx.asm.mov_imm32(Reg::RDX, input);
    } else {
        let mut fmoves = vec![(Loc::Fpr(Xmm::XMM0), pos_locs[0].0, Lane::F32)];
        if pos_ty != Type::Float {
            fmoves.push((Loc::Fpr(Xmm::XMM1), pos_locs[1].0, Lane::F32));
        }
        if pos_ty == Type::Vec3 {
            fmoves.push((Loc::Fpr(Xmm::XMM2), pos_locs[2].0, Lane::F32));
        }
        emit_parallel_moves(fx.asm, &fmoves);
        if pos_ty == Type::Float {
            fx.asm.pxor(Xmm::XMM1, Xmm::XMM1);
            fx.asm.pxor(Xmm::XMM2, Xmm::XMM2);
        } else if pos_ty == Type::Vec2 {
            fx.asm.pxor(Xmm::XMM2, Xmm::XMM2);
        }
        fx.asm.mov_rr(true, Reg::RDI, Reg::R12);
        fx.asm.mov_imm32(Reg::RSI, input);
        fx.asm.lea(Reg::RDX, Reg::RSP, fx.scratch_off);
    }
    fx.asm
        .call_abs(crate::entelechy_jit_linear as *const () as usize, Reg::R11);

    let mut off = 0i32;
    for &(d, lane) in dst_locs {
        if lane.is_wide() {
            fx.asm.movsd_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + off);
        } else {
            fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + off);
        }
        store_fpr(fx.asm, d, Xmm::XMM14, lane);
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
    let flags = u32::from(repeat)
        | if lod.is_some() {
            1 << 1
        } else if grad.is_some() {
            2 << 1
        } else {
            0
        };
    // Signature: `(ctx, input, x, y, z, flags, a0, a1, a2, a3, out)`.
    if fx.target.win64 {
        // Store a0..a3 & z & flags & out into `[RSP+32..88]` before loading regs.
        if let Some(l) = lod {
            load_fpr(
                fx.asm,
                Xmm::XMM14,
                fx.plan.values[l.0 as usize][0].0,
                Lane::F32,
            );
            fx.asm.movss_mr(Reg::RSP, 48, Xmm::XMM14);
            fx.asm.pxor(Xmm::XMM14, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 56, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 64, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 72, Xmm::XMM14);
        } else if let Some((ddx, ddy)) = grad {
            let dx = fx.plan.values[ddx.0 as usize].clone();
            let dy = fx.plan.values[ddy.0 as usize].clone();
            load_fpr(fx.asm, Xmm::XMM14, dx[0].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 48, Xmm::XMM14);
            load_fpr(fx.asm, Xmm::XMM14, dx[1].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 56, Xmm::XMM14);
            load_fpr(fx.asm, Xmm::XMM14, dy[0].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 64, Xmm::XMM14);
            load_fpr(fx.asm, Xmm::XMM14, dy[1].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 72, Xmm::XMM14);
        } else {
            fx.asm.pxor(Xmm::XMM14, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 48, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 56, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 64, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 72, Xmm::XMM14);
        }
        fx.asm.mov_imm32(Reg::RAX, flags);
        fx.asm.mov_mr(false, Reg::RSP, 40, Reg::RAX);
        fx.asm.lea(Reg::RAX, Reg::RSP, fx.scratch_off);
        fx.asm.mov_mr(true, Reg::RSP, 80, Reg::RAX);

        if pos_ty == Type::Vec3 {
            load_fpr(fx.asm, Xmm::XMM14, pos_locs[2].0, Lane::F32);
            fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
        } else {
            fx.asm.pxor(Xmm::XMM14, Xmm::XMM14);
            fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
        }
        let mut fmoves = vec![(Loc::Fpr(Xmm::XMM2), pos_locs[0].0, Lane::F32)];
        if pos_ty != Type::Float {
            fmoves.push((Loc::Fpr(Xmm::XMM3), pos_locs[1].0, Lane::F32));
        }
        emit_parallel_moves(fx.asm, &fmoves);
        if pos_ty == Type::Float {
            fx.asm.pxor(Xmm::XMM3, Xmm::XMM3);
        }
        fx.asm.mov_rr(true, Reg::RCX, Reg::R12);
        fx.asm.mov_imm32(Reg::RDX, input);
    } else {
        // SysV: RDI=ctx, ESI=input, EDX=flags, RCX=out, XMM0..6=x,y,z,a0..a3.
        let mut fmoves = vec![(Loc::Fpr(Xmm::XMM0), pos_locs[0].0, Lane::F32)];
        if pos_ty != Type::Float {
            fmoves.push((Loc::Fpr(Xmm::XMM1), pos_locs[1].0, Lane::F32));
        }
        if pos_ty == Type::Vec3 {
            fmoves.push((Loc::Fpr(Xmm::XMM2), pos_locs[2].0, Lane::F32));
        }
        if let Some(l) = lod {
            fmoves.push((
                Loc::Fpr(Xmm::XMM3),
                fx.plan.values[l.0 as usize][0].0,
                Lane::F32,
            ));
        } else if let Some((ddx, ddy)) = grad {
            let dx = fx.plan.values[ddx.0 as usize].clone();
            let dy = fx.plan.values[ddy.0 as usize].clone();
            fmoves.push((Loc::Fpr(Xmm::XMM3), dx[0].0, Lane::F32));
            fmoves.push((Loc::Fpr(Xmm::XMM4), dx[1].0, Lane::F32));
            fmoves.push((Loc::Fpr(Xmm::XMM5), dy[0].0, Lane::F32));
            fmoves.push((Loc::Fpr(Xmm::XMM6), dy[1].0, Lane::F32));
        }
        emit_parallel_moves(fx.asm, &fmoves);
        if pos_ty == Type::Float {
            fx.asm.pxor(Xmm::XMM1, Xmm::XMM1);
            fx.asm.pxor(Xmm::XMM2, Xmm::XMM2);
        } else if pos_ty == Type::Vec2 {
            fx.asm.pxor(Xmm::XMM2, Xmm::XMM2);
        }
        if lod.is_some() {
            fx.asm.pxor(Xmm::XMM4, Xmm::XMM4);
            fx.asm.pxor(Xmm::XMM5, Xmm::XMM5);
            fx.asm.pxor(Xmm::XMM6, Xmm::XMM6);
        } else if grad.is_none() {
            fx.asm.pxor(Xmm::XMM3, Xmm::XMM3);
            fx.asm.pxor(Xmm::XMM4, Xmm::XMM4);
            fx.asm.pxor(Xmm::XMM5, Xmm::XMM5);
            fx.asm.pxor(Xmm::XMM6, Xmm::XMM6);
        }
        fx.asm.mov_rr(true, Reg::RDI, Reg::R12);
        fx.asm.mov_imm32(Reg::RSI, input);
        fx.asm.mov_imm32(Reg::RDX, flags);
        fx.asm.lea(Reg::RCX, Reg::RSP, fx.scratch_off);
    }
    fx.asm.call_abs(
        crate::entelechy_jit_filtered as *const () as usize,
        Reg::R11,
    );

    let mut off = 0i32;
    for &(d, lane) in dst_locs {
        if lane.is_wide() {
            fx.asm.movsd_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + off);
        } else {
            fx.asm.movss_rm(Xmm::XMM14, Reg::RSP, fx.scratch_off + off);
        }
        store_fpr(fx.asm, d, Xmm::XMM14, lane);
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
        load_gpr(fx.asm, Reg::RAX, addr_loc, Lane::I32); // idx
        if let Some(lv) = fx.light_views[input as usize] {
            fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, lv.count_off);
        } else {
            fx.load_view_ptr(Reg::R11, input);
            fx.asm
                .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_COUNT);
        }

        let done_lbl = fx.asm.label();
        fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
        fx.asm.jcc(Cc::Ae, done_lbl); // out-of-bounds (< 0 or >= count)

        // Zero-extend `idx` in `RAX`, save `idx` in `[scratch_off]` and compute `byte_off` in `RDX`.
        fx.asm.mov_rr(false, Reg::RAX, Reg::RAX);
        fx.asm.mov_mr(true, Reg::RSP, fx.scratch_off, Reg::RAX);
        let elem_bytes_const = (port.ty.schema.value_words() * enc.bytes()) as u32;
        if elem_bytes_const.is_power_of_two() && elem_bytes_const <= 16 {
            let sh = elem_bytes_const.trailing_zeros() as u8;
            fx.asm.mov_rr(true, Reg::RDX, Reg::RAX);
            if sh > 0 {
                fx.asm.shl_ri(true, Reg::RDX, sh);
            }
        } else {
            if let Some(lv) = fx.light_views[input as usize] {
                fx.asm.mov_rm(false, Reg::RCX, Reg::RSP, lv.element_off);
            } else {
                fx.load_view_ptr(Reg::R11, input);
                fx.asm
                    .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_BYTES);
            }
            fx.asm.mov_rr(true, Reg::RDX, Reg::RAX);
            fx.asm.imul_rr(true, Reg::RDX, Reg::RCX);
        }
        fx.asm.mov_mr(true, Reg::RSP, fx.scratch_off + 8, Reg::RDX); // byte_off

        // `R11 = words + byte_off`
        if let Some(lv) = fx.light_views[input as usize] {
            fx.asm.mov_rm(true, Reg::R11, Reg::RSP, lv.words_off);
        } else {
            fx.load_view_ptr(Reg::R11, input);
            fx.asm.mov_rm(true, Reg::R11, Reg::R11, offsets::VIEW_WORDS);
        }
        fx.asm.add_rr(true, Reg::R11, Reg::RDX);

        let page_shift = entelechy_abi::PAGE_WORDS.trailing_zeros() as u8;
        let mark_page = |fx: &mut Fx<'_>| {
            // Input: `RAX = word_idx`, `R11 = changed_bits` (non-null). Clobbers `RCX`, `RDX`.
            fx.asm.mov_rr(true, Reg::RCX, Reg::RAX);
            fx.asm.shr_ri(true, Reg::RCX, page_shift); // page
            fx.asm.mov_rr(true, Reg::RDX, Reg::RCX);
            fx.asm.shr_ri(true, Reg::RDX, 6); // slot = page >> 6
            fx.asm.mov_imm64(Reg::RAX, 1);
            fx.asm.shl_cl(true, Reg::RAX); // bit = 1 << (page & 63)
            fx.asm.lea_sib(Reg::RDX, Reg::R11, Reg::RDX, 3, 0);
            fx.asm.or_mr(true, Reg::RDX, 0, Reg::RAX);
        };

        if inline_narrow {
            let unit = enc.bytes() as i32;
            let mask = if unit == 1 { 0xFF } else { 0xFFFF };
            if val_locs.len() == 1 {
                let (loc, lane) = val_locs[0];
                if unit == 1 {
                    fx.asm.movzx_rm8(Reg::RAX, Reg::R11, 0);
                } else {
                    fx.asm.movzx_rm16(Reg::RAX, Reg::R11, 0);
                }
                load_gpr(fx.asm, Reg::RCX, loc, lane);
                fx.asm.and_ri(false, Reg::RCX, mask);
                fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                fx.asm.jcc(Cc::E, done_lbl);
                if unit == 1 {
                    fx.asm.mov_mr8(Reg::R11, 0, Reg::RCX);
                } else {
                    fx.asm.mov_mr16(Reg::R11, 0, Reg::RCX);
                }
            } else {
                fx.asm.xor_rr(false, Reg::RDX, Reg::RDX); // differs
                for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                    let off = (k as i32) * unit;
                    if unit == 1 {
                        fx.asm.movzx_rm8(Reg::RAX, Reg::R11, off);
                    } else {
                        fx.asm.movzx_rm16(Reg::RAX, Reg::R11, off);
                    }
                    load_gpr(fx.asm, Reg::RCX, loc, lane);
                    fx.asm.and_ri(false, Reg::RCX, mask);
                    fx.asm.xor_rr(false, Reg::RAX, Reg::RCX);
                    fx.asm.or_rr(false, Reg::RDX, Reg::RAX);
                }
                fx.asm.test_rr(false, Reg::RDX, Reg::RDX);
                fx.asm.jcc(Cc::E, done_lbl);
                for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                    let off = (k as i32) * unit;
                    load_gpr(fx.asm, Reg::RCX, loc, lane);
                    if unit == 1 {
                        fx.asm.mov_mr8(Reg::R11, off, Reg::RCX);
                    } else {
                        fx.asm.mov_mr16(Reg::R11, off, Reg::RCX);
                    }
                }
            }
            // Load `changed_bits` into `R11`.
            if let Some(lv) = fx.light_views[input as usize] {
                fx.asm.mov_rm(true, Reg::R11, Reg::RSP, lv.changed_bits_off);
            } else {
                fx.load_view_ptr(Reg::R11, input);
                fx.asm
                    .mov_rm(true, Reg::R11, Reg::R11, offsets::VIEW_CHANGED_BITS);
            }
            fx.asm.test_rr(true, Reg::R11, Reg::R11);
            fx.asm.jcc(Cc::E, done_lbl);
            let elem_bytes = (val_locs.len() * enc.bytes()) as i32;
            fx.asm.mov_rm(true, Reg::RAX, Reg::RSP, fx.scratch_off + 8);
            fx.asm.shr_ri(true, Reg::RAX, 2);
            mark_page(fx);
            if elem_bytes > 1 {
                fx.asm.mov_rm(true, Reg::RAX, Reg::RSP, fx.scratch_off + 8);
                fx.asm.add_ri(true, Reg::RAX, elem_bytes - 1);
                fx.asm.shr_ri(true, Reg::RAX, 2);
                mark_page(fx);
            }
        } else {
            if val_locs.len() == 1 {
                let (loc, lane) = val_locs[0];
                fx.asm.mov_rm(false, Reg::RAX, Reg::R11, 0);
                load_gpr(fx.asm, Reg::RCX, loc, lane);
                fx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                fx.asm.jcc(Cc::E, done_lbl);
                fx.asm.mov_mr(false, Reg::R11, 0, Reg::RCX);
            } else {
                fx.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                    let off = (k * 4) as i32;
                    fx.asm.mov_rm(false, Reg::RAX, Reg::R11, off);
                    load_gpr(fx.asm, Reg::RCX, loc, lane);
                    fx.asm.xor_rr(false, Reg::RAX, Reg::RCX);
                    fx.asm.or_rr(false, Reg::RDX, Reg::RAX);
                }
                fx.asm.test_rr(false, Reg::RDX, Reg::RDX);
                fx.asm.jcc(Cc::E, done_lbl);
                for (k, &(loc, lane)) in val_locs.iter().enumerate() {
                    let off = (k * 4) as i32;
                    load_gpr(fx.asm, Reg::RCX, loc, lane);
                    fx.asm.mov_mr(false, Reg::R11, off, Reg::RCX);
                }
            }
            if let Some(lv) = fx.light_views[input as usize] {
                fx.asm.mov_rm(true, Reg::R11, Reg::RSP, lv.changed_bits_off);
            } else {
                fx.load_view_ptr(Reg::R11, input);
                fx.asm
                    .mov_rm(true, Reg::R11, Reg::R11, offsets::VIEW_CHANGED_BITS);
            }
            fx.asm.test_rr(true, Reg::R11, Reg::R11);
            fx.asm.jcc(Cc::E, done_lbl);
            let stride = val_locs.len() as i32;
            fx.asm.mov_rm(true, Reg::RAX, Reg::RSP, fx.scratch_off); // idx
            if stride > 1 {
                fx.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride);
            }
            fx.asm.mov_mr(true, Reg::RSP, fx.scratch_off, Reg::RAX);
            mark_page(fx);
            if stride > 1 {
                fx.asm.mov_rm(true, Reg::RAX, Reg::RSP, fx.scratch_off);
                fx.asm.add_ri(true, Reg::RAX, stride - 1);
                mark_page(fx);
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
            load_fpr(fx.asm, Xmm::XMM14, loc, lane);
            if lane.is_wide() {
                fx.asm.movsd_mr(Reg::RSP, fx.scratch_off + off, Xmm::XMM14);
            } else {
                fx.asm.movss_mr(Reg::RSP, fx.scratch_off + off, Xmm::XMM14);
            }
        } else {
            load_gpr(fx.asm, Reg::RAX, loc, lane);
            fx.asm
                .mov_mr(lane.is_wide(), Reg::RSP, fx.scratch_off + off, Reg::RAX);
        }
        off += lane.bytes() as i32;
    }
    let addr_ty = fx.types[address.0 as usize];
    let addr_locs = fx.plan.values[address.0 as usize].clone();
    match addr_ty {
        Type::Int => {
            if fx.target.win64 {
                load_gpr(fx.asm, Reg::R8, addr_locs[0].0, Lane::I32);
                fx.asm.mov_rr(true, Reg::RCX, Reg::R12);
                fx.asm.mov_imm32(Reg::RDX, input);
                fx.asm.lea(Reg::R9, Reg::RSP, fx.scratch_off);
            } else {
                load_gpr(fx.asm, Reg::RDX, addr_locs[0].0, Lane::I32);
                fx.asm.mov_rr(true, Reg::RDI, Reg::R12);
                fx.asm.mov_imm32(Reg::RSI, input);
                fx.asm.lea(Reg::RCX, Reg::RSP, fx.scratch_off);
            }
            fx.asm.call_abs(
                crate::entelechy_jit_put_rows as *const () as usize,
                Reg::R11,
            );
        }
        _ => {
            if fx.target.win64 {
                if addr_ty == Type::Vec3 {
                    load_fpr(fx.asm, Xmm::XMM14, addr_locs[2].0, Lane::F32);
                    fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
                } else {
                    fx.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                    fx.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
                }
                emit_parallel_moves(
                    fx.asm,
                    &[
                        (Loc::Fpr(Xmm::XMM2), addr_locs[0].0, Lane::F32),
                        (Loc::Fpr(Xmm::XMM3), addr_locs[1].0, Lane::F32),
                    ],
                );
                fx.asm.lea(Reg::RAX, Reg::RSP, fx.scratch_off);
                fx.asm.mov_mr(true, Reg::RSP, 40, Reg::RAX);
                fx.asm.mov_rr(true, Reg::RCX, Reg::R12);
                fx.asm.mov_imm32(Reg::RDX, input);
            } else {
                let mut fmoves = vec![
                    (Loc::Fpr(Xmm::XMM0), addr_locs[0].0, Lane::F32),
                    (Loc::Fpr(Xmm::XMM1), addr_locs[1].0, Lane::F32),
                ];
                if addr_ty == Type::Vec3 {
                    fmoves.push((Loc::Fpr(Xmm::XMM2), addr_locs[2].0, Lane::F32));
                }
                emit_parallel_moves(fx.asm, &fmoves);
                if addr_ty != Type::Vec3 {
                    fx.asm.pxor(Xmm::XMM2, Xmm::XMM2);
                }
                fx.asm.mov_rr(true, Reg::RDI, Reg::R12);
                fx.asm.mov_imm32(Reg::RSI, input);
                fx.asm.lea(Reg::RDX, Reg::RSP, fx.scratch_off);
            }
            fx.asm
                .call_abs(crate::entelechy_jit_put as *const () as usize, Reg::R11);
        }
    }
    let moves: Vec<_> = dst_locs
        .iter()
        .zip(&val_locs)
        .map(|(&(d, lane), &(s, _))| (d, s, lane))
        .collect();
    emit_parallel_moves(fx.asm, &moves);
}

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
