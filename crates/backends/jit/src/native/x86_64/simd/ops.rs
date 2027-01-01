//! Width-polymorphic AVX2 (256-bit YMM) and SSE4.1 (128-bit XMM) vector primitives for x86-64.

use super::regalloc::TRAP_XMM;
use super::{Sfx, VLoc};
use crate::native::x86_64::asm::{Reg, Xmm, cmp_ps, round_mode};

impl Sfx<'_> {
    #[inline]
    pub(super) fn mask_slot(&self, depth: usize, which: usize) -> i32 {
        self.mask_stack_base + (depth as i32) * (3 * self.vbytes) + (which as i32) * self.vbytes
    }

    // -------------------------------------------------------------------------
    // Width-Polymorphic Vector Primitives (256-bit AVX2 YMM vs 128-bit SSE4.1 XMM)
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn v_load_m(&mut self, dst: Xmm, base: Reg, disp: i32) {
        if self.avx2 {
            self.asm.vmovdqu_rm(dst, base, disp);
        } else {
            self.asm.movdqu_rm(dst, base, disp);
        }
    }

    #[inline]
    pub(super) fn v_store_m(&mut self, base: Reg, disp: i32, src: Xmm) {
        if self.avx2 {
            self.asm.vmovdqu_mr(base, disp, src);
        } else {
            self.asm.movdqu_mr(base, disp, src);
        }
    }

    #[inline]
    pub(super) fn v_mov(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        if self.avx2 {
            self.asm.vmovaps_rr(dst, src);
        } else {
            self.asm.movaps_rr(dst, src);
        }
    }

    #[inline]
    pub(super) fn v_zero(&mut self, dst: Xmm) {
        if self.avx2 {
            self.asm.vpxor(dst, dst, dst);
        } else {
            self.asm.pxor(dst, dst);
        }
    }

    #[inline]
    pub(super) fn v_all_ones(&mut self, dst: Xmm) {
        if self.avx2 {
            self.asm.vpcmpeqd(dst, dst, dst);
        } else {
            self.asm.pcmpeqd(dst, dst);
        }
    }

    #[inline]
    pub(super) fn v_bcast_r32(&mut self, dst: Xmm, src: Reg) {
        if self.avx2 {
            self.asm.vmovd_xmm_r(dst, src);
            self.asm.vpbroadcastd_xmm(dst, dst);
        } else {
            self.asm.movd_xmm_r(dst, src);
            self.asm.pshufd(dst, dst, 0x00);
        }
    }

    #[inline]
    pub(super) fn v_bcast_lane0(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpbroadcastd_xmm(dst, src);
        } else {
            self.asm.pshufd(dst, src, 0x00);
        }
    }

    #[inline]
    pub(super) fn v_extract_lane0(&mut self, dst: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vmovd_r_xmm(dst, src);
        } else {
            self.asm.movd_r_xmm(dst, src);
        }
    }

    #[inline]
    pub(super) fn v_ptest(&mut self, a: Xmm, b: Xmm) {
        if self.avx2 {
            self.asm.vptest(a, b);
        } else {
            self.asm.ptest(a, b);
        }
    }

    #[inline]
    pub(super) fn v_movmskps(&mut self, dst: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vmovmskps(dst, src);
        } else {
            self.asm.movmskps(dst, src);
        }
    }

    /// `dst[i] = (XMM0[i] < 0) ? true_src[i] : dst[i]`.
    #[inline]
    pub(super) fn v_blendv(&mut self, dst: Xmm, true_src: Xmm) {
        if self.avx2 {
            self.asm.vblendvps(dst, dst, true_src, Xmm::XMM0);
        } else {
            self.asm.blendvps(dst, true_src);
        }
    }

    #[inline]
    pub(super) fn v_add_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vaddps(dst, dst, src);
        } else {
            self.asm.addps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_sub_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vsubps(dst, dst, src);
        } else {
            self.asm.subps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_mul_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vmulps(dst, dst, src);
        } else {
            self.asm.mulps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_div_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vdivps(dst, dst, src);
        } else {
            self.asm.divps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_min_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vminps(dst, dst, src);
        } else {
            self.asm.minps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_max_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vmaxps(dst, dst, src);
        } else {
            self.asm.maxps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_sqrt_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vsqrtps(dst, src);
        } else {
            self.asm.sqrtps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_round_f(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        if self.avx2 {
            self.asm.vroundps(dst, src, mode);
        } else {
            self.asm.roundps(dst, src, mode);
        }
    }
    #[inline]
    pub(super) fn v_cmp_f(&mut self, dst: Xmm, src: Xmm, pred: u8) {
        if self.avx2 {
            self.asm.vcmpps(dst, dst, src, pred);
        } else {
            self.asm.cmpps(dst, src, pred);
        }
    }
    #[inline]
    pub(super) fn v_and_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vandps(dst, dst, src);
        } else {
            self.asm.andps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_or_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vorps(dst, dst, src);
        } else {
            self.asm.orps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_xor_f(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vxorps(dst, dst, src);
        } else {
            self.asm.xorps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_fmadd213_f(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        if self.avx2 {
            self.asm.vfmadd213ps_256(dst, s1, s2);
        } else {
            self.asm.vfmadd213ps(dst, s1, s2);
        }
    }
    #[inline]
    pub(super) fn v_cvtdq2ps(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vcvtdq2ps(dst, src);
        } else {
            self.asm.cvtdq2ps(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_cvttps2dq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vcvttps2dq(dst, src);
        } else {
            self.asm.cvttps2dq(dst, src);
        }
    }

    #[inline]
    pub(super) fn v_add_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpaddd(dst, dst, src);
        } else {
            self.asm.paddd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_sub_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpsubd(dst, dst, src);
        } else {
            self.asm.psubd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_mul_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmulld(dst, dst, src);
        } else {
            self.asm.pmulld(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_muldq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmuldq(dst, dst, src);
        } else {
            self.asm.pmuldq(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_muludq(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmuludq(dst, dst, src);
        } else {
            self.asm.pmuludq(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_min_si(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpminsd(dst, dst, src);
        } else {
            self.asm.pminsd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_max_si(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpmaxsd(dst, dst, src);
        } else {
            self.asm.pmaxsd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_min_ui(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpminud(dst, dst, src);
        } else {
            self.asm.pminud(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_abs_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpabsd(dst, src);
        } else {
            self.asm.pabsd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_and(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpand(dst, dst, src);
        } else {
            self.asm.pand(dst, src);
        }
    }
    /// `dst = (~dst) & src`.
    #[inline]
    pub(super) fn v_andn(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpandn(dst, dst, src);
        } else {
            self.asm.pandn(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_or(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpor(dst, dst, src);
        } else {
            self.asm.por(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_xor(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpxor(dst, dst, src);
        } else {
            self.asm.pxor(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_cmpeq_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpcmpeqd(dst, dst, src);
        } else {
            self.asm.pcmpeqd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_cmpgt_i(&mut self, dst: Xmm, src: Xmm) {
        if self.avx2 {
            self.asm.vpcmpgtd(dst, dst, src);
        } else {
            self.asm.pcmpgtd(dst, src);
        }
    }
    #[inline]
    pub(super) fn v_shl_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpslld_i(dst, dst, imm);
        } else {
            self.asm.pslld_i(dst, imm);
        }
    }
    #[inline]
    pub(super) fn v_shr_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpsrad_i(dst, dst, imm);
        } else {
            self.asm.psrad_i(dst, imm);
        }
    }
    #[inline]
    pub(super) fn v_ushr_i(&mut self, dst: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpsrld_i(dst, dst, imm);
        } else {
            self.asm.psrld_i(dst, imm);
        }
    }
    #[inline]
    pub(super) fn v_pshufd_inlane(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vpshufd(dst, src, imm);
        } else {
            self.asm.pshufd(dst, src, imm);
        }
    }
    #[inline]
    pub(super) fn v_shufps_inlane(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        if self.avx2 {
            self.asm.vshufps(dst, dst, src, imm);
        } else {
            self.asm.shufps(dst, src, imm);
        }
    }

    /// Unsigned horizontal max across all `lanes` (`4` or `8`) of `src` into `dst_gpr`.
    /// Clobbers `XMM15` and `XMM0`.
    pub(super) fn v_hmax_u32(&mut self, dst_gpr: Reg, src: Xmm) {
        if self.avx2 {
            self.asm.vextracti128_rr(Xmm::XMM15, src, 1);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, src);
            self.asm.vpshufd_128(Xmm::XMM0, Xmm::XMM15, 0x4E);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, Xmm::XMM0);
            self.asm.vpshufd_128(Xmm::XMM0, Xmm::XMM15, 0xB1);
            self.asm.vpmaxud_128(Xmm::XMM15, Xmm::XMM15, Xmm::XMM0);
            self.asm.vmovd_r_xmm(dst_gpr, Xmm::XMM15);
        } else {
            self.asm.pshufd(Xmm::XMM15, src, 0x4E);
            self.asm.pmaxud(Xmm::XMM15, src);
            self.asm.pshufd(Xmm::XMM0, Xmm::XMM15, 0xB1);
            self.asm.pmaxud(Xmm::XMM15, Xmm::XMM0);
            self.asm.movd_r_xmm(dst_gpr, Xmm::XMM15);
        }
    }

    /// Inserts `src_gpr` into lane `lane_i` of `dst` when writing lanes sequentially
    /// `0, 1, ..., lanes-1`. Clobbers `XMM14` (or `XMM0` if `dst == XMM14`) in AVX2.
    pub(super) fn v_insert_lane_in_order(&mut self, dst: Xmm, src_gpr: Reg, lane_i: u8) {
        if !self.avx2 {
            self.asm.pinsrd(dst, src_gpr, lane_i);
        } else if lane_i < 4 {
            self.asm.vpinsrd(dst, dst, src_gpr, lane_i);
        } else {
            let tmp = if dst == Xmm::XMM14 {
                Xmm::XMM0
            } else {
                Xmm::XMM14
            };
            if lane_i == 4 {
                self.asm.vmovd_xmm_r(tmp, src_gpr);
            } else {
                self.asm.vextracti128_rr(tmp, dst, 1);
                self.asm.vpinsrd(tmp, tmp, src_gpr, lane_i - 4);
            }
            self.asm.vinserti128_rr(dst, dst, tmp, 1);
        }
    }

    #[inline]
    pub(super) fn read_v(&mut self, loc: VLoc, tmp: Xmm) -> Xmm {
        match loc {
            VLoc::Reg(r) => r,
            VLoc::Stack(off) => {
                self.v_load_m(tmp, Reg::RSP, off);
                tmp
            }
            VLoc::Const32(bits) => {
                self.splat_u32(tmp, bits);
                tmp
            }
        }
    }

    #[inline]
    pub(super) fn dst_v(loc: VLoc, tmp: Xmm) -> Xmm {
        match loc {
            VLoc::Reg(r) => r,
            _ => tmp,
        }
    }

    #[inline]
    pub(super) fn commit_v(&mut self, loc: VLoc, reg: Xmm) {
        match loc {
            VLoc::Reg(r) if r == reg => {}
            VLoc::Reg(r) => self.v_mov(r, reg),
            VLoc::Stack(off) => self.v_store_m(Reg::RSP, off, reg),
            VLoc::Const32(_) => unreachable!("cannot commit to Const32"),
        }
    }

    #[inline]
    pub(super) fn load_v(&mut self, dst: Xmm, loc: VLoc) {
        match loc {
            VLoc::Reg(r) => self.v_mov(dst, r),
            VLoc::Stack(off) => self.v_load_m(dst, Reg::RSP, off),
            VLoc::Const32(bits) => self.splat_u32(dst, bits),
        }
    }

    /// Materializes a uniform 32-bit constant across all lanes with ZERO
    /// GP->XMM cross-domain stalls:
    /// 1. 1-cycle `VPXOR`/`PXOR` for `0` and `VPCMPEQD`/`PCMPEQD` for `0xFFFF_FFFF`;
    /// 2. 1-instruction RIP-relative `VBROADCASTSS` (4B literal in AVX2) or `MOVUPS` (16B in SSE4.1).
    #[inline]
    pub(super) fn splat_u32(&mut self, dst: Xmm, bits: u32) {
        if bits == 0 {
            self.v_zero(dst);
        } else if bits == 0xFFFF_FFFF {
            self.v_all_ones(dst);
        } else {
            let lbl = *self.xmm_lit_map.entry(bits).or_insert_with(|| {
                let l = self.asm.label();
                self.xmm_lits.push((l, bits));
                l
            });
            if self.avx2 {
                self.asm.vbroadcastss_rip(dst, lbl);
            } else {
                self.asm.movups_rip(dst, lbl);
            }
        }
    }

    /// Computes `XMM14 = blend(mask_in_xmm0, true_v, false_v)`.
    /// `mask` MUST ALREADY be in `XMM0`. `true_v` and `false_v` must not be `XMM0`.
    pub(super) fn emit_blend_into_xmm14(&mut self, true_v: VLoc, false_v: VLoc) {
        let vt = self.read_v(true_v, Xmm::XMM15);
        self.load_v(Xmm::XMM14, false_v);
        self.v_blendv(Xmm::XMM14, vt);
    }

    /// ORs active fault bits from `ovf_reg` into pinned `TRAP_XMM`. Clobbers `XMM0` & `ovf_reg`.
    pub(super) fn record_trap_mask(&mut self, ovf_reg: Xmm) {
        debug_assert!(self.any_trap);
        if self.predicated {
            let va = self.read_v(self.cur_active, Xmm::XMM0);
            self.v_and(ovf_reg, va);
        }
        self.v_or(TRAP_XMM, ovf_reg);
    }

    /// Saves all live clobbered vector regs for `inst_id` (plus pinned `TRAP_XMM`),
    /// and executes `VZEROUPPER` under AVX2 before entering C-ABI code.
    pub(super) fn save_ext_xmms(&mut self, inst_id: u32) {
        let vbytes = self.vbytes;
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
        if self.any_trap && (self.avx2 || !self.target.win64) {
            self.v_store_m(Reg::RSP, self.trap_vec_off, TRAP_XMM);
        }
        if self.avx2 {
            self.asm.vzeroupper();
        }
    }

    /// Restores all live clobbered vector regs for `inst_id` (plus pinned `TRAP_XMM`).
    pub(super) fn restore_ext_xmms(&mut self, inst_id: u32) {
        let vbytes = self.vbytes;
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
        if self.any_trap && (self.avx2 || !self.target.win64) {
            self.v_load_m(TRAP_XMM, Reg::RSP, self.trap_vec_off);
        }
    }

    /// Invokes a C-ABI helper (using only GPR args) while preserving live vector
    /// registers at `inst_id` and pinned `TRAP_XMM`.
    pub(super) fn call_ext(&mut self, inst_id: u32, addr: usize) {
        self.save_ext_xmms(inst_id);
        self.asm.call_abs(addr, Reg::R11);
        self.restore_ext_xmms(inst_id);
    }

    /// Cycle-safe parallel copy of vector locations (`dst[k] <- src[k]`).
    pub(super) fn copy_vlocs_parallel(&mut self, dst: &[VLoc], src: &[VLoc]) {
        let mut pending: Vec<(VLoc, VLoc)> = dst
            .iter()
            .zip(src)
            .filter_map(|(&d, &s)| (d != s).then_some((d, s)))
            .collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.swap_remove(pos);
                let vr = self.read_v(s, Xmm::XMM14);
                self.commit_v(d, vr);
            } else {
                let (_, s0) = pending[0];
                let vr = self.read_v(s0, Xmm::XMM14);
                self.v_store_m(Reg::RSP, self.scratch_vec_off, vr);
                let temp = VLoc::Stack(self.scratch_vec_off);
                for pair in &mut pending {
                    if pair.1 == s0 {
                        pair.1 = temp;
                    }
                }
            }
        }
    }

    /// Emits exact IEEE-754 `minNum` / `maxNum` (NaN-giving-way + signed-zero exact)
    /// into `XMM14`. Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`, and `math_c_off`.
    pub(super) fn emit_fminmax_4s(&mut self, is_max: bool, sa: VLoc, sb: VLoc) {
        self.load_v(Xmm::XMM14, sa);
        self.load_v(Xmm::XMM15, sb);
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save `a`
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save `b`

        // 1. Hardware `minps`/`maxps`: returns `b` when `a == b` (including `±0.0`) or either is NaN.
        if is_max {
            self.v_max_f(Xmm::XMM14, Xmm::XMM15);
        } else {
            self.v_min_f(Xmm::XMM14, Xmm::XMM15);
        }

        // 2. Signed-zero exact tie-break when `a == b`: `XMM14` holds `b`, `XMM15` gets `a`.
        //    For `min`: `a | b` chooses `-0.0` over `+0.0`. For `max`: `a & b` chooses `+0.0`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off); // a
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::EQ); // XMM0 = (a == b)
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // a
        if is_max {
            self.v_and_f(Xmm::XMM15, Xmm::XMM14);
        } else {
            self.v_or_f(Xmm::XMM15, Xmm::XMM14);
        }
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);

        // 3. NaN-giving-way: if `b` is NaN, take `a`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_c_off); // b
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM0, cmp_ps::UNORD); // XMM0 = is_nan(b)
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // a
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
    }

    /// Computes exact signed 32×32->64 multiply across all lanes: `XMM14 = low 32`, `XMM15 = high 32`.
    /// Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`, `math_c_off`.
    pub(super) fn emit_smul_hi_lo_4s(&mut self, sa: VLoc, sb: VLoc) {
        self.load_v(Xmm::XMM14, sa);
        self.load_v(Xmm::XMM15, sb);
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save a
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save b

        // Even lanes (0,2[,4,6]): `XMM14 = [lo0, hi0, lo2, hi2 | lo4, hi4, lo6, hi6]`.
        self.v_muldq(Xmm::XMM14, Xmm::XMM15);
        // Odd lanes (1,3[,5,7]): `XMM0 = [lo1, hi1, lo3, hi3 | lo5, hi5, lo7, hi7]`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
        self.v_pshufd_inlane(Xmm::XMM0, Xmm::XMM0, 0xF5);
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
        self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xF5);
        self.v_muldq(Xmm::XMM0, Xmm::XMM15);

        // Extract `XMM15 = hi = [hi0..hi(lanes-1)]` and `XMM14 = lo = [lo0..lo(lanes-1)]`
        // (in-lane 128-bit shuffles produce exact contiguous lanes for both 4-wide and 8-wide!).
        self.v_mov(Xmm::XMM15, Xmm::XMM14);
        self.v_shufps_inlane(Xmm::XMM15, Xmm::XMM0, 0xDD);
        self.v_pshufd_inlane(Xmm::XMM15, Xmm::XMM15, 0xD8);

        self.v_shufps_inlane(Xmm::XMM14, Xmm::XMM0, 0x88);
        self.v_pshufd_inlane(Xmm::XMM14, Xmm::XMM14, 0xD8);
    }

    /// Exact saturating `f32 -> i32` (`src` in `XMM14` -> result in `XMM14`).
    /// Clobbers `XMM0`, `XMM14`, `XMM15`, `scratch_vec_off`.
    pub(super) fn emit_fcvtzs_4s(&mut self) {
        self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save src
        self.v_cvttps2dq(Xmm::XMM14, Xmm::XMM14);
        // Clamp `>= 2^31` (`0x4F00_0000`) -> `i32::MAX` (`0x7FFF_FFFF`).
        self.splat_u32(Xmm::XMM0, 0x4F00_0000);
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.scratch_vec_off);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LE); // 2^31 <= src (false for NaN)
        self.splat_u32(Xmm::XMM15, i32::MAX as u32);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
        // Map `NaN` -> `0`.
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.scratch_vec_off);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM0, cmp_ps::ORD);
        self.v_and(Xmm::XMM14, Xmm::XMM0);
    }

    /// Exact `umin(fcvtzu(floor(XMM14)), last_off)` -> result in `XMM14`.
    pub(super) fn emit_clamp_floor_u32_4s(&mut self, last_off: i32) {
        self.v_round_f(Xmm::XMM14, Xmm::XMM14, round_mode::FLOOR);
        self.v_zero(Xmm::XMM15);
        self.v_max_f(Xmm::XMM14, Xmm::XMM15); // NaN & negatives -> 0.0
        self.splat_u32(Xmm::XMM0, 0x4F00_0000); // 2^31
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LE); // >= 2^31
        self.v_cvttps2dq(Xmm::XMM14, Xmm::XMM14);
        self.splat_u32(Xmm::XMM15, i32::MAX as u32);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, last_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
    }

    pub(super) fn zip2(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, Xmm, Xmm),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            self.load_v(Xmm::XMM14, sa);
            let vb = self.read_v(sb, Xmm::XMM15);
            f(self, Xmm::XMM14, vb);
            self.commit_v(d, Xmm::XMM14);
        }
    }
}
