//! Field sampling, contiguous AoS<->SoA transposes, subscripting, and inline 2D bilinear filtering for x86-64.

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{Step, ValueId};

use super::{Sfx, VLoc};
use crate::native::analysis::{can_inline_linear, port_encoding};
use crate::native::simd_common::SimdView;
use crate::native::x86_64::asm::{Cc, Reg, Xmm, cmp_ps, round_mode};

impl Sfx<'_> {
    pub(super) fn emit_sample(&mut self, input: u32, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let elem_bytes = (port_words * enc.bytes()) as u32;

        let fast_word =
            enc == Encoding::Word && dst.len() == port_words && matches!(dst.len(), 1 | 2 | 4);
        let fast_narrow = self.avx2 && enc != Encoding::Word && port_words == 1 && dst.len() == 1;
        if fast_word || fast_narrow {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.lea(Reg::RAX, Reg::RBX, (self.lanes - 1) as i32);
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.last_x_off);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.jcc(Cc::A, slow_lbl);

            self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.row_off);
            self.asm.add_rr(false, Reg::RAX, Reg::RBX);
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            if fast_word {
                self.emit_ld_n(Reg::RDX, dst);
            } else {
                self.emit_ld_narrow_8(Reg::RDX, enc, dst[0]);
            }
            self.asm.jmp(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_sample_indices(v);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }

        self.compute_sample_indices(v);
        self.gather_4_elements(input, v, enc, 0, false, dst);
    }

    /// AVX2 8-wide hardware widening load for contiguous narrow 1-word ports.
    pub(super) fn emit_ld_narrow_8(&mut self, ptr_reg: Reg, enc: Encoding, dst0: VLoc) {
        debug_assert!(self.avx2);
        match enc {
            Encoding::U8 | Encoding::Unorm8 => {
                self.asm.vpmovzxbd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::I8 | Encoding::Snorm8 => {
                self.asm.vpmovsxbd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::U16 | Encoding::Unorm16 => {
                self.asm.vpmovzxwd_256(Xmm::XMM14, ptr_reg, 0);
            }
            Encoding::I16 => {
                self.asm.vpmovsxwd_256(Xmm::XMM14, ptr_reg, 0);
            }
            _ => unreachable!("narrow load only"),
        }
        self.decode_narrow_4s(enc);
        self.commit_v(dst0, Xmm::XMM14);
    }

    /// `base_reg += u64(idx_reg) * elem_bytes`. Clobbers `idx_reg` and `RCX`.
    pub(super) fn emit_index_ptr(
        &mut self,
        base_reg: Reg,
        idx_reg: Reg,
        v: SimdView,
        elem_bytes: u32,
    ) {
        self.asm.mov_rr(false, idx_reg, idx_reg);
        if elem_bytes.is_power_of_two() && elem_bytes <= 8 {
            self.asm.lea_sib(
                base_reg,
                base_reg,
                idx_reg,
                elem_bytes.trailing_zeros() as u8,
                0,
            );
        } else if elem_bytes == 16 {
            self.asm.shl_ri(true, idx_reg, 4);
            self.asm.add_rr(true, base_reg, idx_reg);
        } else {
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.element_off);
            self.asm.imul_rr(true, idx_reg, Reg::RCX);
            self.asm.add_rr(true, base_reg, idx_reg);
        }
    }

    /// De-interleaving SIMD loads for contiguous 1-, 2-, or 4-word elements (`8-wide AVX2` or `4-wide SSE4.1`).
    pub(super) fn emit_ld_n(&mut self, ptr_reg: Reg, dst: &[VLoc]) {
        if self.avx2 {
            match dst.len() {
                1 => {
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.asm.vmovdqu_rm(d0, ptr_reg, 0);
                    self.commit_v(dst[0], d0);
                }
                2 => {
                    // Load 8 Vec2s = 64B -> X=[x0..x7], Y=[y0..y7] with ZERO stack spills!
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 0); // [x0,y0,x1,y1 | x2,y2,x3,y3]
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 32); // [x4,y4,x5,y5 | x6,y6,x7,y7]
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15, 0x88);
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15, 0xDD);
                    self.commit_v(dst[0], Xmm::XMM14);
                    self.commit_v(dst[1], Xmm::XMM0);
                }
                4 => {
                    // 8-wide Vec4 (128B) AoS -> SoA transpose using 3 YMMs + 2 temp slots.
                    // Pair (p0, p2) -> A=[px0|px4], B=[px1|px5] -> t0, t2
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 0);
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 64);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vunpcklps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15); // t0
                    self.asm.vunpckhps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15); // t2
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    self.asm.vmovdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                    // Pair (p1, p3) -> C=[px2|px6], D=[px3|px7] -> t1, t3
                    self.asm.vmovdqu_rm(Xmm::XMM14, ptr_reg, 32);
                    self.asm.vmovdqu_rm(Xmm::XMM15, ptr_reg, 96);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15, 0x20);
                    self.asm
                        .vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM15, 0x31);
                    self.asm.vunpcklps(Xmm::XMM14, Xmm::XMM0, Xmm::XMM15); // t1
                    self.asm.vunpckhps(Xmm::XMM0, Xmm::XMM0, Xmm::XMM15); // t3

                    self.asm
                        .vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM14, 0x44); // X
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM14, 0xEE); // Y
                    self.commit_v(dst[0], Xmm::XMM0);
                    self.commit_v(dst[1], Xmm::XMM14);

                    self.asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                    self.asm
                        .vmovdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM14, 0x44); // Z
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM14, 0xEE); // W
                    self.commit_v(dst[2], Xmm::XMM0);
                    self.commit_v(dst[3], Xmm::XMM14);
                }
                _ => unreachable!(),
            }
            return;
        }
        match dst.len() {
            1 => {
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.asm.movups_rm(d0, ptr_reg, 0);
                self.commit_v(dst[0], d0);
            }
            2 => {
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 0); // [x0, y0, x1, y1]
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 16); // [x2, y2, x3, y3]
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.shufps(Xmm::XMM14, Xmm::XMM15, 0x88); // [x0, x1, x2, x3]
                self.asm.shufps(Xmm::XMM0, Xmm::XMM15, 0xDD); // [y0, y1, y2, y3]
                self.commit_v(dst[0], Xmm::XMM14);
                self.commit_v(dst[1], Xmm::XMM0);
            }
            4 => {
                // 4×4 SSE matrix transpose using 3 scratch XMMs + 2 temp stack slots.
                // Load r0, r1 -> t0 = unpcklps(r0, r1), t2 = unpckhps(r0, r1)
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 0);
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 16);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t0
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t2
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.asm.movdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                // Load r2, r3 -> t1 = unpcklps(r2, r3), t3 = unpckhps(r2, r3)
                self.asm.movups_rm(Xmm::XMM14, ptr_reg, 32);
                self.asm.movups_rm(Xmm::XMM15, ptr_reg, 48);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t1
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t3

                // out0 = movlhps(t0, t1), out1 = movhlps(t1, t0)
                self.asm
                    .movdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // out0
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // out1
                self.commit_v(dst[0], Xmm::XMM0);
                self.commit_v(dst[1], Xmm::XMM14);

                // out2 = movlhps(t2, t3), out3 = movhlps(t3, t2)
                self.asm.movdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                self.asm
                    .movdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // out2
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // out3
                self.commit_v(dst[2], Xmm::XMM0);
                self.commit_v(dst[3], Xmm::XMM14);
            }
            _ => unreachable!(),
        }
    }

    /// Interleaving SIMD stores (`ST1`, `ST2`, `ST4`, or general scalar scatter).
    pub(super) fn emit_st_n(&mut self, ptr_reg: Reg, out_locs: &[VLoc]) {
        if self.avx2 {
            match out_locs.len() {
                0 => {}
                1 => {
                    let v0 = self.read_v(out_locs[0], Xmm::XMM14);
                    self.asm.vmovdqu_mr(ptr_reg, 0, v0);
                }
                2 => {
                    self.load_v(Xmm::XMM14, out_locs[0]);
                    self.load_v(Xmm::XMM15, out_locs[1]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15);
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM0, Xmm::XMM14, 0x20);
                    self.asm.vperm2f128(Xmm::XMM0, Xmm::XMM0, Xmm::XMM14, 0x31);
                    self.asm.vmovdqu_mr(ptr_reg, 0, Xmm::XMM15);
                    self.asm.vmovdqu_mr(ptr_reg, 32, Xmm::XMM0);
                }
                4 => {
                    // 8-wide SoA -> 8 contiguous RGBA pixels (128B)!
                    self.load_v(Xmm::XMM14, out_locs[0]);
                    self.load_v(Xmm::XMM15, out_locs[1]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15); // t0
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15); // t2
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0);
                    self.asm.vmovdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM14);

                    self.load_v(Xmm::XMM14, out_locs[2]);
                    self.load_v(Xmm::XMM15, out_locs[3]);
                    self.asm.vunpcklps(Xmm::XMM0, Xmm::XMM14, Xmm::XMM15); // t1
                    self.asm.vunpckhps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15); // t3

                    self.asm
                        .vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                    self.asm
                        .vmovdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14); // save t3
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM0, 0x44); // r0=[px0|px4]
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM0, 0xEE); // r1=[px1|px5]
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x20); // [px0|px1]
                    self.asm.vmovdqu_mr(ptr_reg, 0, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x31); // [px4|px5]
                    self.asm.vmovdqu_mr(ptr_reg, 64, Xmm::XMM15);

                    self.asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                    self.asm
                        .vmovdqu_rm(Xmm::XMM0, Reg::RSP, self.scratch_vec_off); // t3
                    self.asm.vshufps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM0, 0x44); // r2=[px2|px6]
                    self.asm.vshufps(Xmm::XMM0, Xmm::XMM15, Xmm::XMM0, 0xEE); // r3=[px3|px7]
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x20); // [px2|px3]
                    self.asm.vmovdqu_mr(ptr_reg, 32, Xmm::XMM15);
                    self.asm.vperm2f128(Xmm::XMM15, Xmm::XMM14, Xmm::XMM0, 0x31); // [px6|px7]
                    self.asm.vmovdqu_mr(ptr_reg, 96, Xmm::XMM15);
                }
                out_words => {
                    let elem_stride = (out_words * 4) as i32;
                    for (k, &loc) in out_locs.iter().enumerate() {
                        let vk = self.read_v(loc, Xmm::XMM14);
                        self.asm.vmovdqu_mr(Reg::RSP, self.scratch_vec_off, vk);
                        for lane_i in 0..8i32 {
                            self.asm.mov_rm(
                                false,
                                Reg::RAX,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                            );
                            self.asm.mov_mr(
                                false,
                                ptr_reg,
                                lane_i * elem_stride + (k * 4) as i32,
                                Reg::RAX,
                            );
                        }
                    }
                }
            }
            return;
        }
        match out_locs.len() {
            0 => {}
            1 => {
                let v0 = self.read_v(out_locs[0], Xmm::XMM14);
                self.asm.movups_mr(ptr_reg, 0, v0);
            }
            2 => {
                self.load_v(Xmm::XMM14, out_locs[0]);
                self.load_v(Xmm::XMM15, out_locs[1]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // [x0, y0, x1, y1]
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // [x2, y2, x3, y3]
                self.asm.movups_mr(ptr_reg, 0, Xmm::XMM14);
                self.asm.movups_mr(ptr_reg, 16, Xmm::XMM0);
            }
            4 => {
                // 4×4 transpose `[xs, ys, zs, ws]` -> 4 contiguous RGBA pixels!
                self.load_v(Xmm::XMM14, out_locs[0]);
                self.load_v(Xmm::XMM15, out_locs[1]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t0
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t2
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                self.asm.movdqu_mr(Reg::RSP, self.math_c_off, Xmm::XMM0);

                self.load_v(Xmm::XMM14, out_locs[2]);
                self.load_v(Xmm::XMM15, out_locs[3]);
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM14);
                self.asm.unpcklps(Xmm::XMM14, Xmm::XMM15); // t1
                self.asm.unpckhps(Xmm::XMM0, Xmm::XMM15); // t3

                self.asm
                    .movdqu_rm(Xmm::XMM15, Reg::RSP, self.scratch_vec_off); // t0
                self.asm
                    .movdqu_mr(Reg::RSP, self.scratch_vec_off, Xmm::XMM0); // save t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // px0
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // px1
                self.asm.movups_mr(ptr_reg, 0, Xmm::XMM0);
                self.asm.movups_mr(ptr_reg, 16, Xmm::XMM14);

                self.asm.movdqu_rm(Xmm::XMM15, Reg::RSP, self.math_c_off); // t2
                self.asm
                    .movdqu_rm(Xmm::XMM14, Reg::RSP, self.scratch_vec_off); // t3
                self.asm.movaps_rr(Xmm::XMM0, Xmm::XMM15);
                self.asm.movlhps(Xmm::XMM0, Xmm::XMM14); // px2
                self.asm.movhlps(Xmm::XMM14, Xmm::XMM15); // px3
                self.asm.movups_mr(ptr_reg, 32, Xmm::XMM0);
                self.asm.movups_mr(ptr_reg, 48, Xmm::XMM14);
            }
            out_words => {
                let elem_stride = (out_words * 4) as i32;
                for (k, &loc) in out_locs.iter().enumerate() {
                    let vk = self.read_v(loc, Xmm::XMM14);
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, vk, lane_i);
                        self.asm.mov_mr(
                            false,
                            ptr_reg,
                            (lane_i as i32) * elem_stride + (k * 4) as i32,
                            Reg::RAX,
                        );
                    }
                }
            }
        }
    }

    pub(super) fn compute_sample_indices(&mut self, v: SimdView) {
        self.v_load_m(Xmm::XMM14, Reg::RSP, self.x_vec_off);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.last_x_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.row_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_add_i(Xmm::XMM14, Xmm::XMM15);
    }

    pub(super) fn compute_at_indices(&mut self, id: ValueId, v: SimdView, address: ValueId) {
        let addr_ty = self.types[address.0 as usize];
        let addr = self.vlocs[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                self.load_v(Xmm::XMM14, addr[0]);
                if self.predicated || !self.safety.in_bounds_rows_at.contains(&id) {
                    self.v_zero(Xmm::XMM15);
                    self.v_max_si(Xmm::XMM14, Xmm::XMM15);
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.count_off);
                    self.asm.sub_ri(false, Reg::RAX, 1);
                    self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                    self.v_min_ui(Xmm::XMM14, Xmm::XMM15);
                }
            }
            Type::Vec2 | Type::Vec3 => {
                self.load_v(Xmm::XMM14, addr[0]);
                self.emit_clamp_floor_u32_4s(v.last_x_off);
                self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14); // cx

                self.load_v(Xmm::XMM14, addr[1]);
                self.emit_clamp_floor_u32_4s(v.last_y_off); // cy
                if addr_ty == Type::Vec3 {
                    self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM14); // save cy
                    self.load_v(Xmm::XMM14, addr[2]);
                    self.emit_clamp_floor_u32_4s(v.last_z_off); // cz
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.height_off);
                    self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                    self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                    self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_b_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn emit_subscript(&mut self, array: ValueId, index: ValueId, dst: &[VLoc]) {
        let count = match self.types[array.0 as usize] {
            Type::Struct(si) => self.module.structs[si as usize].fields.len(),
            other => other
                .order()
                .or(other.lanes().map(|(n, _)| n))
                .map_or(1, usize::from),
        };
        let elem_lanes = dst.len();
        if count == 0 || elem_lanes == 0 {
            return;
        }
        let vbytes = self.vbytes;
        let arr_locs = self.vlocs[array.0 as usize].clone();
        let idx_loc = self.vlocs[index.0 as usize][0];

        // 1. Compile-time constant index: zero memory traffic!
        if let VLoc::Const32(bits) = idx_loc {
            let clamped = (bits as i32).clamp(0, (count - 1) as i32) as usize;
            let start = clamped * elem_lanes;
            self.copy_vlocs_parallel(dst, &arr_locs[start..start + elem_lanes]);
            return;
        }

        // 2. Compile-time constant array: RIP-relative rodata table (0 stack bytes)!
        if let Some(&lbl) = self.const_array_labels.get(&array.0) {
            let elem_bytes = (elem_lanes * 4) as i32;
            self.asm.lea_rip(Reg::R8, lbl);
            if self.uniform[index.0 as usize] {
                let vi = self.read_v(idx_loc, Xmm::XMM14);
                self.v_extract_lane0(Reg::RAX, vi);
                self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                self.asm.mov_imm32(Reg::RCX, (count - 1) as u32);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
                self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                self.asm.add_rr(true, Reg::R8, Reg::RAX);
                for (k, &d) in dst.iter().enumerate() {
                    self.asm.mov_rm(false, Reg::RAX, Reg::R8, (k * 4) as i32);
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(d, vd);
                }
            } else {
                self.load_v(Xmm::XMM14, idx_loc);
                self.v_zero(Xmm::XMM15);
                self.v_max_si(Xmm::XMM14, Xmm::XMM15);
                self.splat_u32(Xmm::XMM15, (count - 1) as u32);
                self.v_min_si(Xmm::XMM14, Xmm::XMM15);
                if self.avx2 {
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                        self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                        self.asm.mov_mr(
                            true,
                            Reg::RSP,
                            self.gather_ptrs_off + lane_i * 8,
                            Reg::RDX,
                        );
                    }
                    for (k, &d) in dst.iter().enumerate() {
                        for lane_i in 0..self.lanes as i32 {
                            self.asm.mov_rm(
                                true,
                                Reg::RDX,
                                Reg::RSP,
                                self.gather_ptrs_off + lane_i * 8,
                            );
                            self.asm.mov_rm(false, Reg::RCX, Reg::RDX, (k * 4) as i32);
                            self.asm.mov_mr(
                                false,
                                Reg::RSP,
                                self.scratch_vec_off + lane_i * 4,
                                Reg::RCX,
                            );
                        }
                        let vd = Self::dst_v(d, Xmm::XMM14);
                        self.v_load_m(vd, Reg::RSP, self.scratch_vec_off);
                        self.commit_v(d, vd);
                    }
                } else {
                    for lane_i in 0..4u8 {
                        self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes);
                        self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                        for (k, &d) in dst.iter().enumerate() {
                            self.asm.mov_rm(false, Reg::RCX, Reg::RDX, (k * 4) as i32);
                            match d {
                                VLoc::Reg(r) => self.asm.pinsrd(r, Reg::RCX, lane_i),
                                VLoc::Stack(off) => {
                                    self.asm.mov_mr(
                                        false,
                                        Reg::RSP,
                                        off + (lane_i as i32) * 4,
                                        Reg::RCX,
                                    );
                                }
                                VLoc::Const32(_) => unreachable!(),
                            }
                        }
                    }
                }
            }
            return;
        }

        // 3. Dynamic array: materialize contiguously into `subscript_slot_off`, then index.
        let base = self.subscript_slot_off;
        for (j, &loc) in arr_locs.iter().enumerate() {
            let vr = self.read_v(loc, Xmm::XMM14);
            self.v_store_m(Reg::RSP, base + (j as i32) * vbytes, vr);
        }
        let elem_stride = (elem_lanes as i32) * vbytes;
        self.asm.lea(Reg::R8, Reg::RSP, base);
        if self.uniform[index.0 as usize] {
            let vi = self.read_v(idx_loc, Xmm::XMM14);
            self.v_extract_lane0(Reg::RAX, vi);
            self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
            self.asm.mov_imm32(Reg::RCX, (count - 1) as u32);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
            self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
            self.asm.add_rr(true, Reg::R8, Reg::RAX);
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::R8, (k as i32) * vbytes);
                self.commit_v(d, vd);
            }
        } else {
            self.load_v(Xmm::XMM14, idx_loc);
            self.v_zero(Xmm::XMM15);
            self.v_max_si(Xmm::XMM14, Xmm::XMM15);
            self.splat_u32(Xmm::XMM15, (count - 1) as u32);
            self.v_min_si(Xmm::XMM14, Xmm::XMM15);
            if self.avx2 {
                self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
                for lane_i in 0..self.lanes as i32 {
                    self.asm
                        .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off + lane_i * 4);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
                    self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                    self.asm
                        .mov_mr(true, Reg::RSP, self.gather_ptrs_off + lane_i * 8, Reg::RDX);
                }
                for (k, &d) in dst.iter().enumerate() {
                    for lane_i in 0..self.lanes as i32 {
                        let lane_byte = lane_i * 4;
                        self.asm.mov_rm(
                            true,
                            Reg::RDX,
                            Reg::RSP,
                            self.gather_ptrs_off + lane_i * 8,
                        );
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RDX, (k as i32) * vbytes + lane_byte);
                        self.asm.mov_mr(
                            false,
                            Reg::RSP,
                            self.scratch_vec_off + lane_byte,
                            Reg::RCX,
                        );
                    }
                    let vd = Self::dst_v(d, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.scratch_vec_off);
                    self.commit_v(d, vd);
                }
            } else {
                for lane_i in 0..4u8 {
                    self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm.imul_rri(true, Reg::RAX, Reg::RAX, elem_stride);
                    self.asm.lea_sib(Reg::RDX, Reg::R8, Reg::RAX, 0, 0);
                    let lane_byte = (lane_i as i32) * 4;
                    for (k, &d) in dst.iter().enumerate() {
                        self.asm
                            .mov_rm(false, Reg::RCX, Reg::RDX, (k as i32) * 16 + lane_byte);
                        match d {
                            VLoc::Reg(r) => self.asm.pinsrd(r, Reg::RCX, lane_i),
                            VLoc::Stack(off) => {
                                self.asm.mov_mr(false, Reg::RSP, off + lane_byte, Reg::RCX);
                            }
                            VLoc::Const32(_) => unreachable!(),
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit_at(&mut self, id: ValueId, input: u32, address: ValueId, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        // Zero-gather 2D affine stencil fast path (`at(src, coord() + vec2(dx, dy))`):
        // single unsigned bounds check + direct SIMD transpose `LD1/LD2/LD4`!
        if self.is_entry
            && enc == Encoding::Word
            && self.types[address.0 as usize] == Type::Vec2
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4)
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
        {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.mov_rr(false, Reg::RAX, Reg::RBX);
            if dx != 0 {
                self.asm.add_ri(false, Reg::RAX, dx);
            }
            self.asm
                .mov_rm(false, Reg::RCX, Reg::RSP, v.stencil_excl_off);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.jcc(Cc::Ae, slow_lbl);

            if dy == 0 {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.row_off);
            } else {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, self.y_vec_off);
                self.asm.add_ri(false, Reg::RCX, dy);
                self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
                self.asm.test_rr(false, Reg::RCX, Reg::RCX);
                self.asm.cmov(false, Cc::S, Reg::RCX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, v.last_y_off);
                self.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
                self.asm.cmov(false, Cc::A, Reg::RCX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, v.width_off);
                self.asm.imul_rr(false, Reg::RCX, Reg::RDX);
            }
            self.asm.add_rr(false, Reg::RAX, Reg::RCX);
            let elem_bytes = (port_words * 4) as u32;
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            self.emit_ld_n(Reg::RDX, dst);
            self.asm.jmp(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_at_indices(id, v, address);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }
        if self.uniform[address.0 as usize] && self.types[address.0 as usize] == Type::Int {
            let in_bounds = !self.predicated && self.safety.in_bounds_rows_at.contains(&id);
            let addr_loc = self.vlocs[address.0 as usize][0];
            match addr_loc {
                VLoc::Const32(bits) => {
                    self.asm.mov_imm32(Reg::RAX, (bits as i32).max(0) as u32);
                }
                _ => {
                    let va = self.read_v(addr_loc, Xmm::XMM14);
                    self.v_extract_lane0(Reg::RAX, va);
                    if !in_bounds {
                        self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                        self.asm.test_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
                    }
                }
            }
            if !in_bounds {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.count_off);
                self.asm.sub_ri(false, Reg::RCX, 1);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
            }

            let port_words = self.module.manifest.inputs[input as usize]
                .ty
                .schema
                .value_words();
            let elem_bytes = (port_words * enc.bytes()) as u32;
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = (k as i32) * unit;
                match enc {
                    Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => {
                        self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::I8 | Encoding::Snorm8 => {
                        self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::U16 | Encoding::Unorm16 => {
                        self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                    }
                    Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                self.v_bcast_r32(Xmm::XMM14, Reg::RAX);
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
            return;
        }
        self.compute_at_indices(id, v, address);
        self.gather_4_elements(input, v, enc, 0, true, dst);
    }

    pub(super) fn emit_part(
        &mut self,
        id: ValueId,
        input: u32,
        at: Option<ValueId>,
        path: &[Step],
        dst: &[VLoc],
    ) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let elem_ty = self.module.manifest.inputs[input as usize].element();
        let part = entelechy_ir::part_layout(&self.module.structs, elem_ty, path)
            .expect("validated part path");
        debug_assert!(part.steps.is_empty());
        match at {
            None => self.compute_sample_indices(v),
            Some(addr) => self.compute_at_indices(id, v, addr),
        }
        let base_bytes = (part.base * enc.bytes()) as i32;
        self.gather_4_elements(input, v, enc, base_bytes, false, dst);
    }

    /// Converts narrow-encoded `XMM14` (`Unorm8`/`Unorm16`/`Snorm8`) to normalized `f32xN`.
    pub(super) fn decode_narrow_4s(&mut self, enc: Encoding) {
        match enc {
            Encoding::Unorm8 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::UNORM8.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
            }
            Encoding::Unorm16 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::UNORM16.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
            }
            Encoding::Snorm8 => {
                self.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
                self.splat_u32(Xmm::XMM15, encoding::SNORM8.to_bits());
                self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                self.splat_u32(Xmm::XMM15, (-1.0f32).to_bits());
                self.v_max_f(Xmm::XMM14, Xmm::XMM15); // non-NaN finite, maxps is exact!
            }
            _ => {}
        }
    }

    pub(super) fn emit_linear_axis(&mut self, val_loc: VLoc, last_off: i32, out_off: i32) {
        let vb = self.vbytes;
        self.load_v(Xmm::XMM15, val_loc);
        // `ord = (v == v)`, `t = ord ? (v - 0.5) : 0.0`
        self.v_mov(Xmm::XMM0, Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::ORD);
        self.splat_u32(Xmm::XMM14, 0.5f32.to_bits());
        self.v_sub_f(Xmm::XMM15, Xmm::XMM14); // v - 0.5
        self.v_zero(Xmm::XMM14);
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // XMM14 = t
        self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14); // save t

        // `fl = floor(t)` -> `lower = umin(fcvtzu(fl), last)`
        self.v_round_f(Xmm::XMM15, Xmm::XMM14, round_mode::FLOOR);
        self.v_store_m(Reg::RSP, self.math_c_off, Xmm::XMM15); // save fl
        self.emit_clamp_floor_u32_4s(last_off); // XMM14 = lower
        self.v_store_m(Reg::RSP, out_off, Xmm::XMM14);

        // `upper = lower + ((last > lower) >> 31)` (both <= i32::MAX -> signed `pcmpgtd` exact!)
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, last_off);
        self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
        self.v_cmpgt_i(Xmm::XMM15, Xmm::XMM14);
        self.v_ushr_i(Xmm::XMM15, 31);
        self.v_add_i(Xmm::XMM14, Xmm::XMM15);
        self.v_store_m(Reg::RSP, out_off + vb, Xmm::XMM14);

        // `diff = t - fl`, clamp to `[0, 1]`, zero if `t < 0`.
        self.v_load_m(Xmm::XMM14, Reg::RSP, self.math_b_off); // t
        self.v_load_m(Xmm::XMM15, Reg::RSP, self.math_c_off); // fl
        self.v_sub_f(Xmm::XMM14, Xmm::XMM15); // diff
        self.v_zero(Xmm::XMM15);
        self.v_mov(Xmm::XMM0, Xmm::XMM14);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT); // diff < 0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // c0
        self.splat_u32(Xmm::XMM15, 1.0f32.to_bits());
        self.v_mov(Xmm::XMM0, Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM14, cmp_ps::LT); // 1.0 < c0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // c1
        self.v_load_m(Xmm::XMM0, Reg::RSP, self.math_b_off); // t
        self.v_zero(Xmm::XMM15);
        self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::LT); // t < 0
        self.v_blendv(Xmm::XMM14, Xmm::XMM15); // weight
        // Zero weight (and any NaN from `+inf - +inf`) when `lower == last` (`upper == lower`).
        self.v_load_m(Xmm::XMM15, Reg::RSP, out_off + vb); // upper
        self.v_load_m(Xmm::XMM0, Reg::RSP, out_off); // lower
        self.v_cmpgt_i(Xmm::XMM15, Xmm::XMM0); // upper > lower
        self.v_and(Xmm::XMM14, Xmm::XMM15);
        self.v_store_m(Reg::RSP, out_off + 2 * vb, Xmm::XMM14);
    }

    pub(super) fn emit_at_linear(
        &mut self,
        inst_id: u32,
        input: u32,
        position: ValueId,
        ty: Type,
        dst: &[VLoc],
    ) {
        let vb = self.vbytes;
        let enc = port_encoding(self.module, input);
        let pos_ty = self.types[position.0 as usize];
        let words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();

        if can_inline_linear(enc, pos_ty, ty, words) {
            let v = self.views[input as usize].expect("settled view");
            let pos = self.vlocs[position.0 as usize].clone();
            let base = self.linear_2d_off;
            // Layout at `base` (17 * vb):
            //   +0*vb: x0, +1*vb: x1, +2*vb: fx
            //   +3*vb: y0/r0, +4*vb: y1/r1, +5*vb: fy
            //   +6*vb: corner_w, +7*vb: xw0
            //   +8*vb..+11*vb: sum[0..4]
            //   +12*vb: z0/l0, +13*vb: z1/l1, +14*vb: fz
            //   +15*vb: yw0, +16*vb: zw0
            self.emit_linear_axis(pos[0], v.last_x_off, base);
            self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
            self.v_load_m(Xmm::XMM15, Reg::RSP, base + 2 * vb);
            self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
            self.v_store_m(Reg::RSP, base + 7 * vb, Xmm::XMM14); // xw0

            if pos_ty != Type::Float {
                self.emit_linear_axis(pos[1], v.last_y_off, base + 3 * vb);
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 3 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 3 * vb, Xmm::XMM14); // r0
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 4 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 4 * vb, Xmm::XMM14); // r1
                self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                self.v_load_m(Xmm::XMM15, Reg::RSP, base + 5 * vb);
                self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 15 * vb, Xmm::XMM14); // yw0
            }
            if pos_ty == Type::Vec3 {
                self.emit_linear_axis(pos[2], v.last_z_off, base + 12 * vb);
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.height_off);
                self.asm.imul_rr(false, Reg::RAX, Reg::RCX); // width * height
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 12 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 12 * vb, Xmm::XMM14); // l0
                self.v_load_m(Xmm::XMM14, Reg::RSP, base + 13 * vb);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 13 * vb, Xmm::XMM14); // l1
                self.splat_u32(Xmm::XMM14, 1.0f32.to_bits());
                self.v_load_m(Xmm::XMM15, Reg::RSP, base + 14 * vb);
                self.v_sub_f(Xmm::XMM14, Xmm::XMM15);
                self.v_store_m(Reg::RSP, base + 16 * vb, Xmm::XMM14); // zw0
            }

            self.v_zero(Xmm::XMM14);
            let ncomp = dst.len();
            for k in 0..ncomp {
                self.v_store_m(Reg::RSP, base + (8 + k as i32) * vb, Xmm::XMM14);
            }

            type LinearCorner = (i32, Option<i32>, Option<i32>, i32, Option<i32>, Option<i32>);
            let corners: Vec<LinearCorner> = match pos_ty {
                Type::Float => vec![
                    (base, None, None, base + 7 * vb, None, None),
                    (base + vb, None, None, base + 2 * vb, None, None),
                ],
                Type::Vec2 => vec![
                    (
                        base,
                        Some(base + 3 * vb),
                        None,
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        None,
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        None,
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        None,
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        None,
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        None,
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        None,
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        None,
                    ),
                ],
                _ => vec![
                    (
                        base,
                        Some(base + 3 * vb),
                        Some(base + 12 * vb),
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        Some(base + 12 * vb),
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        Some(base + 12 * vb),
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        Some(base + 12 * vb),
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        Some(base + 16 * vb),
                    ),
                    (
                        base,
                        Some(base + 3 * vb),
                        Some(base + 13 * vb),
                        base + 7 * vb,
                        Some(base + 15 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 3 * vb),
                        Some(base + 13 * vb),
                        base + 2 * vb,
                        Some(base + 15 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base,
                        Some(base + 4 * vb),
                        Some(base + 13 * vb),
                        base + 7 * vb,
                        Some(base + 5 * vb),
                        Some(base + 14 * vb),
                    ),
                    (
                        base + vb,
                        Some(base + 4 * vb),
                        Some(base + 13 * vb),
                        base + 2 * vb,
                        Some(base + 5 * vb),
                        Some(base + 14 * vb),
                    ),
                ],
            };
            let tmp_locs: [VLoc; 4] = [
                VLoc::Stack(self.math_a_off),
                VLoc::Stack(self.math_b_off),
                VLoc::Stack(self.linear_save_x_off),
                VLoc::Stack(self.linear_save_y_off),
            ];
            let check_skip_and_contig = pos_ty != Type::Vec3;
            for (x_off, r_off, l_off, wx_off, wy_off, wz_off) in corners {
                self.v_load_m(Xmm::XMM14, Reg::RSP, wx_off);
                if let Some(wy) = wy_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, wy);
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                }
                if let Some(wz) = wz_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, wz);
                    self.v_mul_f(Xmm::XMM14, Xmm::XMM15);
                }
                self.v_store_m(Reg::RSP, base + 6 * vb, Xmm::XMM14);

                let skip_corner = self.asm.label();
                if check_skip_and_contig {
                    self.v_zero(Xmm::XMM15);
                    self.v_cmp_f(Xmm::XMM14, Xmm::XMM15, cmp_ps::NEQ); // w != 0.0
                    self.v_ptest(Xmm::XMM14, Xmm::XMM14);
                    self.asm.jcc(Cc::E, skip_corner);
                }

                self.v_load_m(Xmm::XMM14, Reg::RSP, x_off);
                if let Some(r) = r_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, r);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                if let Some(l) = l_off {
                    self.v_load_m(Xmm::XMM15, Reg::RSP, l);
                    self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                }
                self.gather_4_elements(input, v, enc, 0, check_skip_and_contig, &tmp_locs[..ncomp]);

                // active = (w != 0.0) in XMM0
                self.v_load_m(Xmm::XMM0, Reg::RSP, base + 6 * vb);
                self.v_zero(Xmm::XMM15);
                self.v_cmp_f(Xmm::XMM0, Xmm::XMM15, cmp_ps::NEQ);
                for (k, &tmp_loc) in tmp_locs.iter().enumerate().take(ncomp) {
                    let sum_off = base + (8 + k as i32) * vb;
                    self.load_v(Xmm::XMM15, tmp_loc);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, base + 6 * vb); // w
                    self.v_mul_f(Xmm::XMM15, Xmm::XMM14);
                    self.v_load_m(Xmm::XMM14, Reg::RSP, sum_off); // old sum
                    self.v_add_f(Xmm::XMM15, Xmm::XMM14); // new sum
                    self.v_blendv(Xmm::XMM14, Xmm::XMM15); // blend(w != 0, new, old)
                    self.v_store_m(Reg::RSP, sum_off, Xmm::XMM14);
                }
                if check_skip_and_contig {
                    self.asm.bind(skip_corner);
                }
            }

            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, Xmm::XMM14);
                self.v_load_m(vd, Reg::RSP, base + (8 + k as i32) * vb);
                self.commit_v(d, vd);
            }
            return;
        }

        // Fallback: non-inline `AtLinear` via `lanes` calls to `entelechy_jit_linear`.
        let pos = self.vlocs[position.0 as usize].clone();
        let vx = self.read_v(pos[0], Xmm::XMM14);
        self.v_store_m(Reg::RSP, self.linear_save_x_off, vx);
        if pos_ty != Type::Float {
            let vy = self.read_v(pos[1], Xmm::XMM14);
            self.v_store_m(Reg::RSP, self.linear_save_y_off, vy);
        }
        if pos_ty == Type::Vec3 {
            let vz = self.read_v(pos[2], Xmm::XMM14);
            self.v_store_m(Reg::RSP, self.linear_save_z_off, vz);
        }

        let ncomp = dst.len();
        for lane_i in 0..self.lanes as u8 {
            let lane_off = (lane_i as i32) * 4;
            self.save_ext_xmms(inst_id);
            if self.target.win64 {
                self.asm
                    .movss_rm(Xmm::XMM2, Reg::RSP, self.linear_save_x_off + lane_off);
                if pos_ty != Type::Float {
                    self.asm
                        .movss_rm(Xmm::XMM3, Reg::RSP, self.linear_save_y_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM3, Xmm::XMM3);
                }
                if pos_ty == Type::Vec3 {
                    self.asm
                        .movss_rm(Xmm::XMM14, Reg::RSP, self.linear_save_z_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                }
                self.asm.movss_mr(Reg::RSP, 32, Xmm::XMM14);
                self.asm.lea(Reg::RAX, Reg::RSP, self.linear_tmp_off);
                self.asm.mov_mr(true, Reg::RSP, 40, Reg::RAX);
                self.asm.mov_rr(true, Reg::RCX, Reg::R12);
                self.asm.mov_imm32(Reg::RDX, input);
            } else {
                self.asm
                    .movss_rm(Xmm::XMM0, Reg::RSP, self.linear_save_x_off + lane_off);
                if pos_ty != Type::Float {
                    self.asm
                        .movss_rm(Xmm::XMM1, Reg::RSP, self.linear_save_y_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM1, Xmm::XMM1);
                }
                if pos_ty == Type::Vec3 {
                    self.asm
                        .movss_rm(Xmm::XMM2, Reg::RSP, self.linear_save_z_off + lane_off);
                } else {
                    self.asm.pxor(Xmm::XMM2, Xmm::XMM2);
                }
                self.asm.mov_rr(true, Reg::RDI, Reg::R12);
                self.asm.mov_imm32(Reg::RSI, input);
                self.asm.lea(Reg::RDX, Reg::RSP, self.linear_tmp_off);
            }
            self.asm
                .call_abs(crate::entelechy_jit_linear as *const () as usize, Reg::R11);
            self.restore_ext_xmms(inst_id);

            for (k, &d) in dst.iter().enumerate().take(ncomp) {
                self.asm.mov_rm(
                    false,
                    Reg::RAX,
                    Reg::RSP,
                    self.linear_tmp_off + (k as i32) * 4,
                );
                match d {
                    VLoc::Stack(off) => {
                        self.asm.mov_mr(false, Reg::RSP, off + lane_off, Reg::RAX);
                    }
                    VLoc::Reg(r) => {
                        self.v_insert_lane_in_order(r, Reg::RAX, lane_i);
                    }
                    VLoc::Const32(_) => unreachable!(),
                }
            }
        }
    }

    /// Gathers `lanes` (`8` in AVX2 or `4` in SSE4.1) elements whose clamped linear indices are in `XMM14`.
    pub(super) fn gather_4_elements(
        &mut self,
        input: u32,
        v: SimdView,
        enc: Encoding,
        extra_byte_off: i32,
        check_contig: bool,
        dst: &[VLoc],
    ) {
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let elem_bytes = (port_words * enc.bytes()) as u32;

        let can_contig_word = check_contig
            && enc == Encoding::Word
            && extra_byte_off == 0
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4);
        let can_contig_narrow = check_contig
            && self.avx2
            && enc != Encoding::Word
            && extra_byte_off == 0
            && port_words == 1
            && dst.len() == 1;
        let can_contig = can_contig_word || can_contig_narrow;
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();
        if can_contig {
            let full_mask: i32 = if self.avx2 { 0xFF } else { 0x0F };
            self.v_bcast_lane0(Xmm::XMM15, Xmm::XMM14);
            self.v_load_m(Xmm::XMM0, Reg::RSP, self.ramp_vec_off);
            self.v_add_i(Xmm::XMM15, Xmm::XMM0);
            self.v_cmpeq_i(Xmm::XMM15, Xmm::XMM14);
            self.v_movmskps(Reg::RAX, Xmm::XMM15);
            self.asm.cmp_ri(false, Reg::RAX, full_mask);
            self.asm.jcc(Cc::Ne, slow_lbl);

            self.v_extract_lane0(Reg::RAX, Xmm::XMM14);
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
            self.emit_index_ptr(Reg::RDX, Reg::RAX, v, elem_bytes);
            if can_contig_word {
                self.emit_ld_n(Reg::RDX, dst);
            } else {
                self.emit_ld_narrow_8(Reg::RDX, enc, dst[0]);
            }
            self.asm.jmp(done_lbl);
            self.asm.bind(slow_lbl);
        }

        // Precompute the `lanes` element base pointers into `[RSP + gather_ptrs_off]`.
        self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.words_off);
        if self.avx2 {
            self.v_store_m(Reg::RSP, self.scratch_vec_off, Xmm::XMM14);
            for lane_i in 0..self.lanes as i32 {
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::RSP, self.scratch_vec_off + lane_i * 4);
                self.asm.mov_rr(true, Reg::R11, Reg::RDX);
                self.emit_index_ptr(Reg::R11, Reg::RAX, v, elem_bytes);
                self.asm
                    .mov_mr(true, Reg::RSP, self.gather_ptrs_off + lane_i * 8, Reg::R11);
            }

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = extra_byte_off + (k as i32) * unit;
                for lane_i in 0..self.lanes as i32 {
                    self.asm
                        .mov_rm(true, Reg::RDX, Reg::RSP, self.gather_ptrs_off + lane_i * 8);
                    match enc {
                        Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                        Encoding::U8 | Encoding::Unorm8 => {
                            self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I8 | Encoding::Snorm8 => {
                            self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::U16 | Encoding::Unorm16 => {
                            self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                        Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                    }
                    self.asm
                        .mov_mr(false, Reg::RSP, self.scratch_vec_off + lane_i * 4, Reg::RAX);
                }
                self.v_load_m(Xmm::XMM14, Reg::RSP, self.scratch_vec_off);
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
        } else {
            for lane_i in 0..4u8 {
                self.asm.pextrd(Reg::RAX, Xmm::XMM14, lane_i);
                self.asm.mov_rr(true, Reg::R11, Reg::RDX);
                self.emit_index_ptr(Reg::R11, Reg::RAX, v, elem_bytes);
                self.asm.mov_mr(
                    true,
                    Reg::RSP,
                    self.gather_ptrs_off + (lane_i as i32) * 8,
                    Reg::R11,
                );
            }

            let unit = enc.bytes() as i32;
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = extra_byte_off + (k as i32) * unit;
                for lane_i in 0..4u8 {
                    self.asm.mov_rm(
                        true,
                        Reg::RDX,
                        Reg::RSP,
                        self.gather_ptrs_off + (lane_i as i32) * 8,
                    );
                    match enc {
                        Encoding::Word => self.asm.mov_rm(false, Reg::RAX, Reg::RDX, comp_off),
                        Encoding::U8 | Encoding::Unorm8 => {
                            self.asm.movzx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I8 | Encoding::Snorm8 => {
                            self.asm.movsx_rm8(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::U16 | Encoding::Unorm16 => {
                            self.asm.movzx_rm16(Reg::RAX, Reg::RDX, comp_off)
                        }
                        Encoding::I16 => self.asm.movsx_rm16(Reg::RAX, Reg::RDX, comp_off),
                        Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                    }
                    self.asm.pinsrd(Xmm::XMM14, Reg::RAX, lane_i);
                }
                self.decode_narrow_4s(enc);
                self.commit_v(d, Xmm::XMM14);
            }
        }

        if can_contig {
            self.asm.bind(done_lbl);
        }
    }
}
