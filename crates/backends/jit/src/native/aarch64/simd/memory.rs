//! Field sampling, contiguous de-interleaved loads, subscripting, and inline 2D bilinear filtering for AArch64 NEON.

use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{Step, ValueId};

use super::{Sfx, VLoc};
use crate::native::aarch64::asm::{Cond, Reg, VReg};
use crate::native::analysis::{can_inline_linear, port_encoding};
use crate::native::simd_common::SimdView;

impl Sfx<'_> {
    pub(super) fn emit_sample(&mut self, input: u32, dst: &[VLoc]) {
        let v = self.views[input as usize].expect("settled view");
        let enc = port_encoding(self.module, input);
        let elem_bytes = (self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words()
            * enc.bytes()) as u32;

        if enc == Encoding::Word && (1..=4).contains(&dst.len()) {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            self.asm.add_imm(false, Reg::X0, Reg::X23, 3);
            self.asm.ldr(false, Reg::X1, Reg::SP, v.last_x_off);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.b_cond(Cond::Hi, slow_lbl);

            self.asm.ldr(false, Reg::X2, Reg::SP, v.row_off);
            self.asm.add(false, Reg::X2, Reg::X2, Reg::X23);
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X2, v, elem_bytes);
            self.emit_ld_n(Reg::X4, dst);
            self.asm.b(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_sample_indices(v);
            self.gather_4_elements(input, v, enc, 0, true, dst);
            self.asm.bind(done_lbl);
            return;
        }

        self.compute_sample_indices(v);
        self.gather_4_elements(input, v, enc, 0, true, dst);
    }

    /// Computes `base_reg += u64(idx_reg) * elem_bytes` using compile-time shift when power of 2.
    pub(super) fn emit_index_ptr(
        &mut self,
        base_reg: Reg,
        idx_reg: Reg,
        v: SimdView,
        elem_bytes: u32,
    ) {
        self.asm.uxtw(idx_reg, idx_reg);
        if elem_bytes.is_power_of_two() && elem_bytes <= 16 {
            self.asm.add_lsl(
                true,
                base_reg,
                base_reg,
                idx_reg,
                elem_bytes.trailing_zeros(),
            );
        } else {
            self.asm.ldr(false, Reg::X3, Reg::SP, v.element_off);
            self.asm.umull(idx_reg, idx_reg, Reg::X3);
            self.asm.add(true, base_reg, base_reg, idx_reg);
        }
    }

    pub(super) fn emit_ld_n(&mut self, ptr_reg: Reg, dst: &[VLoc]) {
        match dst.len() {
            1 => {
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.ld1_4s(d0, ptr_reg);
                self.commit_v(dst[0], d0);
            }
            2 => {
                self.asm.ld2_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
            }
            3 => {
                self.asm.ld3_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
                self.commit_v(dst[2], VReg::V30);
            }
            4 => {
                self.asm.ld4_4s(VReg::V28, ptr_reg);
                self.commit_v(dst[0], VReg::V28);
                self.commit_v(dst[1], VReg::V29);
                self.commit_v(dst[2], VReg::V30);
                self.commit_v(dst[3], VReg::V31);
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn compute_sample_indices(&mut self, v: SimdView) {
        self.asm.ldr_q(VReg::V28, Reg::SP, self.x_vec_off);
        self.asm.ldr(false, Reg::X0, Reg::SP, v.last_x_off);
        self.asm.vdup_4s_w(VReg::V29, Reg::X0);
        self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);
        self.asm.ldr(false, Reg::X0, Reg::SP, v.row_off);
        self.asm.vdup_4s_w(VReg::V29, Reg::X0);
        self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
    }

    pub(super) fn compute_at_indices(&mut self, id: ValueId, v: SimdView, address: ValueId) {
        let addr_ty = self.types[address.0 as usize];
        let addr = self.vlocs[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                if !self.predicated && self.safety.in_bounds_rows_at.contains(&id) {
                    self.load_v(VReg::V28, addr[0]);
                } else {
                    let va = self.read_v(addr[0], VReg::V28);
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vsmax_4s(VReg::V28, va, VReg::V29);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.count_off);
                    self.asm.sub_imm(false, Reg::X0, Reg::X0, 1);
                    self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                    self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);
                }
            }
            Type::Vec2 | Type::Vec3 => {
                let vx = self.read_v(addr[0], VReg::V28);
                self.asm.vfrintm_4s(VReg::V28, vx);
                self.asm.vfcvtzu_4s(VReg::V28, VReg::V28);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.last_x_off);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vumin_4s(VReg::V28, VReg::V28, VReg::V29);

                let vy = self.read_v(addr[1], VReg::V29);
                self.asm.vfrintm_4s(VReg::V29, vy);
                self.asm.vfcvtzu_4s(VReg::V29, VReg::V29);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.last_y_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.vumin_4s(VReg::V29, VReg::V29, VReg::V30);

                if addr_ty == Type::Vec3 {
                    let vz = self.read_v(addr[2], VReg::V30);
                    self.asm.vfrintm_4s(VReg::V30, vz);
                    self.asm.vfcvtzu_4s(VReg::V30, VReg::V30);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.last_z_off);
                    self.asm.vdup_4s_w(VReg::V31, Reg::X0);
                    self.asm.vumin_4s(VReg::V30, VReg::V30, VReg::V31);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.height_off);
                    self.asm.vdup_4s_w(VReg::V31, Reg::X0);
                    self.asm.vmul_4s(VReg::V30, VReg::V30, VReg::V31);
                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.vmul_4s(VReg::V29, VReg::V29, VReg::V30);
                self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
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
        let arr_locs = self.vlocs[array.0 as usize].clone();
        let idx_loc = self.vlocs[index.0 as usize][0];

        // 1. Compile-time constant index: zero memory traffic, direct register copy!
        if let VLoc::Const32(bits) = idx_loc {
            let clamped = (bits as i32).clamp(0, (count - 1) as i32) as usize;
            let start = clamped * elem_lanes;
            self.copy_vlocs_parallel(dst, &arr_locs[start..start + elem_lanes]);
            return;
        }

        // 2. Compile-time constant array: PC-relative rodata table (0 stack bytes)!
        if let Some(&lbl) = self.const_array_labels.get(&array.0) {
            let elem_bytes = (elem_lanes * 4) as u32;
            self.asm.adr(Reg::X4, lbl);
            if self.uniform[index.0 as usize] {
                let vi = self.read_v(idx_loc, VReg::V28);
                self.asm.vumov_w_s(Reg::X0, vi, 0);
                self.asm.cmp_imm(false, Reg::X0, 0);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                self.asm.mov_imm32(Reg::X1, (count - 1) as u32);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
                self.asm.uxtw(Reg::X0, Reg::X0);
                self.asm.mov_imm32(Reg::X1, elem_bytes);
                self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                self.asm.add(true, Reg::X4, Reg::X4, Reg::X0);
                for (k, &d) in dst.iter().enumerate() {
                    self.asm.ldr(false, Reg::X2, Reg::X4, (k * 4) as i32);
                    let vd = Self::dst_v(d, VReg::V29);
                    self.asm.vdup_4s_w(vd, Reg::X2);
                    self.commit_v(d, vd);
                }
            } else {
                let vi = self.read_v(idx_loc, VReg::V28);
                self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
                self.asm.vsmax_4s(VReg::V28, vi, VReg::V29);
                self.splat_u32(VReg::V29, (count - 1) as u32);
                self.asm.vsmin_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.mov_imm32(Reg::X1, elem_bytes);
                for lane_i in 0..4u32 {
                    self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                    self.asm.add(true, Reg::X5, Reg::X4, Reg::X0);
                    for (k, &d) in dst.iter().enumerate() {
                        self.asm.ldr(false, Reg::X2, Reg::X5, (k * 4) as i32);
                        match d {
                            VLoc::Reg(r) => self.asm.vins_s_w(r, lane_i, Reg::X2),
                            VLoc::Stack(off) => {
                                self.asm
                                    .str(false, Reg::X2, Reg::SP, off + (lane_i as i32) * 4);
                            }
                            VLoc::Const32(_) => unreachable!(),
                        }
                    }
                }
            }
            return;
        }

        // 3. Dynamic array: materialize contiguously into `subscript_slot_off`, then index.
        let base = self.subscript_slot_off;
        for (j, &loc) in arr_locs.iter().enumerate() {
            let vr = self.read_v(loc, VReg::V28);
            self.asm.str_q(vr, Reg::SP, base + (j as i32) * 16);
        }
        let elem_stride = (elem_lanes * 16) as u32;
        self.asm
            .add_signed_imm(true, Reg::X4, Reg::SP, i64::from(base), Reg::X16);
        if self.uniform[index.0 as usize] {
            let vi = self.read_v(idx_loc, VReg::V28);
            self.asm.vumov_w_s(Reg::X0, vi, 0);
            self.asm.cmp_imm(false, Reg::X0, 0);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
            self.asm.mov_imm32(Reg::X1, (count - 1) as u32);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.mov_imm32(Reg::X1, elem_stride);
            self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
            self.asm.add(true, Reg::X4, Reg::X4, Reg::X0);
            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V29);
                self.asm.ldr_q(vd, Reg::X4, (k * 16) as i32);
                self.commit_v(d, vd);
            }
        } else {
            let vi = self.read_v(idx_loc, VReg::V28);
            self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
            self.asm.vsmax_4s(VReg::V28, vi, VReg::V29);
            self.splat_u32(VReg::V29, (count - 1) as u32);
            self.asm.vsmin_4s(VReg::V28, VReg::V28, VReg::V29);
            self.asm.mov_imm32(Reg::X1, elem_stride);
            for lane_i in 0..4u32 {
                self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i);
                self.asm.uxtw(Reg::X0, Reg::X0);
                self.asm.mul(true, Reg::X0, Reg::X0, Reg::X1);
                self.asm.add(true, Reg::X5, Reg::X4, Reg::X0);
                let lane_byte = (lane_i as i32) * 4;
                for (k, &d) in dst.iter().enumerate() {
                    self.asm
                        .ldr(false, Reg::X2, Reg::X5, (k as i32) * 16 + lane_byte);
                    match d {
                        VLoc::Reg(r) => self.asm.vins_s_w(r, lane_i, Reg::X2),
                        VLoc::Stack(off) => {
                            self.asm.str(false, Reg::X2, Reg::SP, off + lane_byte);
                        }
                        VLoc::Const32(_) => unreachable!(),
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
        // single unsigned bounds check + direct hardware `LD1/LD2/LD4`!
        if self.is_entry
            && enc == Encoding::Word
            && self.types[address.0 as usize] == Type::Vec2
            && dst.len() == port_words
            && matches!(dst.len(), 1 | 2 | 4)
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
        {
            let slow_lbl = self.asm.label();
            let done_lbl = self.asm.label();
            if dx == 0 {
                self.asm.mov(false, Reg::X0, Reg::X23);
            } else {
                self.asm
                    .add_signed_imm(false, Reg::X0, Reg::X23, i64::from(dx), Reg::X16);
            }
            self.asm.ldr(false, Reg::X1, Reg::SP, v.stencil_excl_off);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.b_cond(Cond::Hs, slow_lbl);

            if dy == 0 {
                self.asm.ldr(false, Reg::X1, Reg::SP, v.row_off);
            } else {
                self.asm.ldr(false, Reg::X1, Reg::SP, self.y_vec_off);
                self.asm
                    .add_signed_imm(false, Reg::X1, Reg::X1, i64::from(dy), Reg::X16);
                self.asm.cmp_imm(false, Reg::X1, 0);
                self.asm.csel(false, Reg::X1, Reg::X1, Reg::XZR, Cond::Gt);
                self.asm.ldr(false, Reg::X2, Reg::SP, v.last_y_off);
                self.asm.cmp(false, Reg::X1, Reg::X2);
                self.asm.csel(false, Reg::X1, Reg::X1, Reg::X2, Cond::Lo);
                self.asm.ldr(false, Reg::X2, Reg::SP, v.width_off);
                self.asm.mul(false, Reg::X1, Reg::X1, Reg::X2);
            }
            self.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            let elem_bytes = (port_words * 4) as u32;
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X0, v, elem_bytes);
            self.emit_ld_n(Reg::X4, dst);
            self.asm.b(done_lbl);

            self.asm.bind(slow_lbl);
            self.compute_at_indices(id, v, address);
            self.gather_4_elements(input, v, enc, 0, false, dst);
            self.asm.bind(done_lbl);
            return;
        }
        // Ultra-fast uniform scalar load + `LD1R.4S` for 1D uniform addresses
        // (hits every scanline register, `ProjectedSplat`, and OAM read!).
        if self.uniform[address.0 as usize] && self.types[address.0 as usize] == Type::Int {
            let addr_loc = self.vlocs[address.0 as usize][0];
            let in_bounds = !self.predicated && self.safety.in_bounds_rows_at.contains(&id);
            match addr_loc {
                VLoc::Const32(bits) => {
                    let idx = (bits as i32).max(0) as u32;
                    self.asm.mov_imm32(Reg::X0, idx);
                }
                _ => {
                    let va = self.read_v(addr_loc, VReg::V28);
                    self.asm.vumov_w_s(Reg::X0, va, 0);
                    if !in_bounds {
                        self.asm.cmp_imm(false, Reg::X0, 0);
                        self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
                    }
                }
            }
            if !in_bounds {
                self.asm.ldr(false, Reg::X1, Reg::SP, v.count_off);
                self.asm.sub_imm(false, Reg::X1, Reg::X1, 1);
                self.asm.cmp(false, Reg::X0, Reg::X1);
                self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lo);
            }

            let port_words = self.module.manifest.inputs[input as usize]
                .ty
                .schema
                .value_words();
            let elem_bytes = (port_words * enc.bytes()) as u32;
            self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);
            self.emit_index_ptr(Reg::X4, Reg::X0, v, elem_bytes);

            let unit = enc.bytes() as i32;
            if enc == Encoding::Word {
                // Single-instruction NEON load-and-replicate (`LD1R {Vd.4S}, [X4], #4`):
                // zero GP->NEON cross-domain penalty (2x faster for 12-float `ProjectedSplat`!).
                for (k, &d) in dst.iter().enumerate() {
                    let vd = Self::dst_v(d, VReg::V29);
                    if k + 1 < dst.len() {
                        self.asm.ld1r_4s_post4(vd, Reg::X4);
                    } else {
                        self.asm.ld1r_4s(vd, Reg::X4);
                    }
                    self.commit_v(d, vd);
                }
                return;
            }
            for (k, &d) in dst.iter().enumerate() {
                let comp_off = (k as i32) * unit;
                match enc {
                    Encoding::Word => self.asm.ldr(false, Reg::X2, Reg::X4, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => self.asm.ldrb(Reg::X2, Reg::X4, comp_off),
                    Encoding::I8 | Encoding::Snorm8 => self.asm.ldrsb(Reg::X2, Reg::X4, comp_off),
                    Encoding::U16 | Encoding::Unorm16 => self.asm.ldrh(Reg::X2, Reg::X4, comp_off),
                    Encoding::I16 => self.asm.ldrsh(Reg::X2, Reg::X4, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                let vd = Self::dst_v(d, VReg::V29);
                self.asm.vdup_4s_w(vd, Reg::X2);
                match enc {
                    Encoding::Unorm8 => {
                        self.asm.vucvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::UNORM8.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                    }
                    Encoding::Unorm16 => {
                        self.asm.vucvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::UNORM16.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                    }
                    Encoding::Snorm8 => {
                        self.asm.vscvtf_4s(vd, vd);
                        self.splat_u32(VReg::V30, encoding::SNORM8.to_bits());
                        self.asm.vfmul_4s(vd, vd, VReg::V30);
                        self.splat_u32(VReg::V30, (-1.0f32).to_bits());
                        self.asm.vfmaxnm_4s(vd, vd, VReg::V30);
                    }
                    _ => {}
                }
                self.commit_v(d, vd);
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

    /// Computes exact Entelechy `linear_axis` on `val_loc` with `last_off` and stores
    /// `(lower_i32x4, upper_i32x4, weight_f32x4)` into the 3 consecutive 16B slots at `out_off`.
    pub(super) fn emit_linear_axis(&mut self, val_loc: VLoc, last_off: i32, out_off: i32) {
        let v = self.read_v(val_loc, VReg::V28);
        // `ord = (v == v)`, `sub = v - 0.5`, `t = bsl(ord, sub, 0.0)`
        self.asm.vfcmeq_4s(VReg::V30, v, v);
        self.splat_u32(VReg::V29, 0.5f32.to_bits());
        self.asm.vfsub_4s(VReg::V29, v, VReg::V29);
        self.splat_u32(VReg::V31, 0);
        self.asm.vbsl_16b(VReg::V30, VReg::V29, VReg::V31); // V30 = t

        self.asm.vfrintm_4s(VReg::V28, VReg::V30); // V28 = fl = floor(t)
        self.asm.vfcvtzu_4s(VReg::V29, VReg::V28); // V29 = fcvtzu(fl)
        self.asm.ldr(false, Reg::X0, Reg::SP, last_off);
        self.asm.vdup_4s_w(VReg::V31, Reg::X0); // V31 = last_v4
        self.asm.vumin_4s(VReg::V29, VReg::V29, VReg::V31); // V29 = lower
        self.asm.str_q(VReg::V29, Reg::SP, out_off);

        // `below = (last > lower) >> 31`; `upper = lower + below`
        self.asm.vcmhi_4s(VReg::V31, VReg::V31, VReg::V29);
        self.asm.vushr_imm_4s(VReg::V31, VReg::V31, 31);
        self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V31);
        self.asm.str_q(VReg::V29, Reg::SP, out_off + 16);

        // `diff = t - fl`; clamp to `[0.0, 1.0]`, then zero when `t < 0` or `lower == last`
        // (`upper > lower` holds iff `lower < last`, also clearing NaN from `+inf - +inf`).
        self.asm.vfsub_4s(VReg::V28, VReg::V30, VReg::V28); // diff
        self.splat_u32(VReg::V31, 0); // 0.0
        self.asm.vfcmgt_4s(VReg::V29, VReg::V31, VReg::V28); // lt0 = (0 > diff)
        self.asm.vbsl_16b(VReg::V29, VReg::V31, VReg::V28); // c0
        self.splat_u32(VReg::V28, 1.0f32.to_bits()); // 1.0
        self.asm.vfcmgt_4s(VReg::V31, VReg::V29, VReg::V28); // gt1 = (c0 > 1.0)
        self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V29); // c1
        self.splat_u32(VReg::V28, 0); // 0.0
        self.asm.vfcmgt_4s(VReg::V29, VReg::V28, VReg::V30); // neg = (0 > t)
        self.asm.vbsl_16b(VReg::V29, VReg::V28, VReg::V31); // weight
        self.asm.ldr_q(VReg::V28, Reg::SP, out_off); // lower
        self.asm.ldr_q(VReg::V30, Reg::SP, out_off + 16); // upper
        self.asm.vcmhi_4s(VReg::V30, VReg::V30, VReg::V28); // upper > lower
        self.asm.vand_16b(VReg::V29, VReg::V29, VReg::V30);
        self.asm.str_q(VReg::V29, Reg::SP, out_off + 32);
    }

    pub(super) fn emit_at_linear(
        &mut self,
        inst_id: u32,
        input: u32,
        position: ValueId,
        ty: Type,
        dst: &[VLoc],
    ) {
        let enc = port_encoding(self.module, input);
        let pos_ty = self.types[position.0 as usize];
        let words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();

        // Fast inline 4-wide NEON 1D/2D/3D linear/bilinear/trilinear sampling with
        // zero-weight corner skipping + contiguous `LD1..4`!
        if can_inline_linear(enc, pos_ty, ty, words) {
            let v = self.views[input as usize].expect("settled view");
            let pos = self.vlocs[position.0 as usize].clone();
            let base = self.linear_2d_off;
            // Layout at `base` (17 * 16 = 272 B):
            //   +0: x0, +16: x1, +32: fx
            //   +48: y0/r0, +64: y1/r1, +80: fy
            //   +96: corner_w, +112: xw0
            //   +128..+176: sum[0..4] (up to 4 components)
            //   +192: z0/l0, +208: z1/l1, +224: fz
            //   +240: yw0, +256: zw0
            self.emit_linear_axis(pos[0], v.last_x_off, base);
            self.splat_u32(VReg::V29, 1.0f32.to_bits());
            self.asm.ldr_q(VReg::V28, Reg::SP, base + 32); // fx
            self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
            self.asm.str_q(VReg::V28, Reg::SP, base + 112); // xw0

            if pos_ty != Type::Float {
                self.emit_linear_axis(pos[1], v.last_y_off, base + 48);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 48);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 48); // r0 = y0 * width
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 64);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 64); // r1 = y1 * width
                self.splat_u32(VReg::V29, 1.0f32.to_bits());
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 80); // fy
                self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
                self.asm.str_q(VReg::V28, Reg::SP, base + 240); // yw0 = 1.0 - fy
            }
            if pos_ty == Type::Vec3 {
                self.emit_linear_axis(pos[2], v.last_z_off, base + 192);
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                self.asm.ldr(false, Reg::X1, Reg::SP, v.height_off);
                self.asm.mul(false, Reg::X0, Reg::X0, Reg::X1); // width * height
                self.asm.vdup_4s_w(VReg::V30, Reg::X0);
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 192);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 192); // l0 = z0 * w * h
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 208);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V30);
                self.asm.str_q(VReg::V28, Reg::SP, base + 208); // l1 = z1 * w * h
                self.splat_u32(VReg::V29, 1.0f32.to_bits());
                self.asm.ldr_q(VReg::V28, Reg::SP, base + 224); // fz
                self.asm.vfsub_4s(VReg::V28, VReg::V29, VReg::V28);
                self.asm.str_q(VReg::V28, Reg::SP, base + 256); // zw0 = 1.0 - fz
            }

            // Initialize `sum[0..words]` = 0.0.
            self.splat_u32(VReg::V28, 0);
            let ncomp = dst.len();
            for k in 0..ncomp {
                self.asm
                    .str_q(VReg::V28, Reg::SP, base + 128 + (k as i32) * 16);
            }

            // `(x_off, opt_r_off, opt_l_off, wx_off, opt_wy_off, opt_wz_off)` in exact
            // `entelechy_jit_linear` summation & FP multiplication order.
            type LinearCorner = (i32, Option<i32>, Option<i32>, i32, Option<i32>, Option<i32>);
            let corners: Vec<LinearCorner> = match pos_ty {
                Type::Float => vec![
                    (base, None, None, base + 112, None, None),
                    (base + 16, None, None, base + 32, None, None),
                ],
                Type::Vec2 => vec![
                    (
                        base,
                        Some(base + 48),
                        None,
                        base + 112,
                        Some(base + 240),
                        None,
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        None,
                        base + 32,
                        Some(base + 240),
                        None,
                    ),
                    (
                        base,
                        Some(base + 64),
                        None,
                        base + 112,
                        Some(base + 80),
                        None,
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        None,
                        base + 32,
                        Some(base + 80),
                        None,
                    ),
                ],
                _ => vec![
                    (
                        base,
                        Some(base + 48),
                        Some(base + 192),
                        base + 112,
                        Some(base + 240),
                        Some(base + 256),
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        Some(base + 192),
                        base + 32,
                        Some(base + 240),
                        Some(base + 256),
                    ),
                    (
                        base,
                        Some(base + 64),
                        Some(base + 192),
                        base + 112,
                        Some(base + 80),
                        Some(base + 256),
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        Some(base + 192),
                        base + 32,
                        Some(base + 80),
                        Some(base + 256),
                    ),
                    (
                        base,
                        Some(base + 48),
                        Some(base + 208),
                        base + 112,
                        Some(base + 240),
                        Some(base + 224),
                    ),
                    (
                        base + 16,
                        Some(base + 48),
                        Some(base + 208),
                        base + 32,
                        Some(base + 240),
                        Some(base + 224),
                    ),
                    (
                        base,
                        Some(base + 64),
                        Some(base + 208),
                        base + 112,
                        Some(base + 80),
                        Some(base + 224),
                    ),
                    (
                        base + 16,
                        Some(base + 64),
                        Some(base + 208),
                        base + 32,
                        Some(base + 80),
                        Some(base + 224),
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
                self.asm.ldr_q(VReg::V28, Reg::SP, wx_off);
                if let Some(wy) = wy_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, wy);
                    self.asm.vfmul_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                if let Some(wz) = wz_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, wz);
                    self.asm.vfmul_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                self.asm.str_q(VReg::V28, Reg::SP, base + 96);

                // For 1D/2D sampling skip zero-weight corners completely; for 3D
                // warped volumes run straight branchless gathers to avoid 16
                // mispredicted branches per trilinear read (preserving NaN-safe BSL).
                let skip_corner = self.asm.label();
                if check_skip_and_contig {
                    self.splat_u32(VReg::V29, 0);
                    self.asm.vfcmeq_4s(VReg::V29, VReg::V28, VReg::V29);
                    self.asm.vmvn_16b(VReg::V29, VReg::V29); // active = (w != 0.0)
                    self.asm.vumaxv_4s(VReg::V30, VReg::V29);
                    self.asm.fmov_s_to_w(Reg::X0, VReg::V30);
                    self.asm.cbz(false, Reg::X0, skip_corner);
                }

                // Compute `idx = l + r + x` into `V28` and fetch via `gather_4_elements`.
                self.asm.ldr_q(VReg::V28, Reg::SP, x_off);
                if let Some(r) = r_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, r);
                    self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                if let Some(l) = l_off {
                    self.asm.ldr_q(VReg::V29, Reg::SP, l);
                    self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                }
                self.gather_4_elements(input, v, enc, 0, check_skip_and_contig, &tmp_locs[..ncomp]);

                // Accumulate `sum[k] = bsl(w != 0.0, sum[k] + val[k] * w, sum[k])`.
                self.asm.ldr_q(VReg::V31, Reg::SP, base + 96); // w
                self.splat_u32(VReg::V29, 0);
                self.asm.vfcmeq_4s(VReg::V29, VReg::V31, VReg::V29);
                self.asm.vmvn_16b(VReg::V29, VReg::V29); // active
                for (k, &tmp_loc) in tmp_locs.iter().enumerate().take(ncomp) {
                    let sum_off = base + 128 + (k as i32) * 16;
                    let val_v = self.read_v(tmp_loc, VReg::V28);
                    self.asm.vfmul_4s(VReg::V28, val_v, VReg::V31);
                    self.asm.ldr_q(VReg::V30, Reg::SP, sum_off);
                    self.asm.vfadd_4s(VReg::V28, VReg::V30, VReg::V28);
                    self.asm.vmov_16b(VReg::V31, VReg::V29);
                    self.asm.vbsl_16b(VReg::V31, VReg::V28, VReg::V30);
                    self.asm.str_q(VReg::V31, Reg::SP, sum_off);
                    if k + 1 < ncomp {
                        self.asm.ldr_q(VReg::V31, Reg::SP, base + 96);
                    }
                }
                if check_skip_and_contig {
                    self.asm.bind(skip_corner);
                }
            }

            for (k, &d) in dst.iter().enumerate() {
                let vd = Self::dst_v(d, VReg::V28);
                self.asm.ldr_q(vd, Reg::SP, base + 128 + (k as i32) * 16);
                self.commit_v(d, vd);
            }
            return;
        }

        // Fallback: 1D/3D/F16 `AtLinear` via 4 calls to `entelechy_jit_linear`.
        let pos = self.vlocs[position.0 as usize].clone();
        let vx = self.read_v(pos[0], VReg::V28);
        self.asm.str_q(vx, Reg::SP, self.linear_save_x_off);
        if pos_ty != Type::Float {
            let vy = self.read_v(pos[1], VReg::V28);
            self.asm.str_q(vy, Reg::SP, self.linear_save_y_off);
        }
        if pos_ty == Type::Vec3 {
            let vz = self.read_v(pos[2], VReg::V28);
            self.asm.str_q(vz, Reg::SP, self.linear_save_z_off);
        }

        let ncomp = dst.len();
        for lane_i in 0..4u32 {
            let lane_off = (lane_i as i32) * 4;
            self.save_ext_regs(inst_id);
            self.asm
                .ldr_fp(false, VReg::V0, Reg::SP, self.linear_save_x_off + lane_off);
            if pos_ty != Type::Float {
                self.asm
                    .ldr_fp(false, VReg::V1, Reg::SP, self.linear_save_y_off + lane_off);
            } else {
                self.asm.fmov_imm32(VReg::V1, 0);
            }
            if pos_ty == Type::Vec3 {
                self.asm
                    .ldr_fp(false, VReg::V2, Reg::SP, self.linear_save_z_off + lane_off);
            } else {
                self.asm.fmov_imm32(VReg::V2, 0);
            }
            self.asm.mov(true, Reg::X0, Reg::X19);
            self.asm.mov_imm32(Reg::X1, input);
            self.asm.add_signed_imm(
                true,
                Reg::X2,
                Reg::SP,
                i64::from(self.linear_tmp_off),
                Reg::X16,
            );
            self.asm
                .call_abs(crate::entelechy_jit_linear as *const () as usize);
            self.restore_ext_regs(inst_id);

            for (k, &d) in dst.iter().enumerate().take(ncomp) {
                self.asm.ldr(
                    false,
                    Reg::X0,
                    Reg::SP,
                    self.linear_tmp_off + (k as i32) * 4,
                );
                match d {
                    VLoc::Stack(off) => {
                        self.asm.str(false, Reg::X0, Reg::SP, off + lane_off);
                    }
                    VLoc::Reg(r) => {
                        self.asm.vins_s_w(r, lane_i, Reg::X0);
                    }
                    VLoc::Const32(_) => unreachable!(),
                }
            }
        }
    }

    /// Gathers 4 elements whose clamped linear indices are in `V28`.
    ///
    /// When `check_contig` is true for `Encoding::Word` with `extra_byte_off == 0`
    /// and `1..=4` components, tests `[i0, i0+1, i0+2, i0+3]` at runtime and uses
    /// a single hardware `LD1..LD4` de-interleaving load whenever contiguous!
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
        self.asm.ldr(true, Reg::X4, Reg::SP, v.words_off);

        let can_contig = check_contig
            && enc == Encoding::Word
            && extra_byte_off == 0
            && dst.len() == port_words
            && (1..=4).contains(&dst.len());
        let slow_lbl = self.asm.label();
        let done_lbl = self.asm.label();
        if can_contig {
            self.asm.vdup_4s_lane(VReg::V29, VReg::V28, 0);
            self.asm.ldr_q(VReg::V30, Reg::SP, self.ramp_vec_off);
            self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V30);
            self.asm.vcmeq_4s(VReg::V29, VReg::V28, VReg::V29);
            self.asm.vuminv_4s(VReg::V29, VReg::V29);
            self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            self.asm.cbz(false, Reg::X0, slow_lbl);

            // Fast path: 1 base pointer + 1 hardware `LD1..LD4`!
            self.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
            self.asm.mov(true, Reg::X1, Reg::X4);
            self.emit_index_ptr(Reg::X1, Reg::X0, v, elem_bytes);
            self.emit_ld_n(Reg::X1, dst);
            self.asm.b(done_lbl);
            self.asm.bind(slow_lbl);
        }

        // Slow path: precompute the 4 element base pointers once into `X6..X9`!
        let ptr_regs = [Reg::X6, Reg::X7, Reg::X8, Reg::X9];
        let pow2_shift =
            (elem_bytes.is_power_of_two() && elem_bytes <= 16).then(|| elem_bytes.trailing_zeros());
        if pow2_shift.is_none() {
            self.asm.ldr(false, Reg::X5, Reg::SP, v.element_off);
        }
        for (lane_i, &pr) in ptr_regs.iter().enumerate() {
            self.asm.vumov_w_s(Reg::X0, VReg::V28, lane_i as u32);
            self.asm.uxtw(Reg::X0, Reg::X0);
            if let Some(s) = pow2_shift {
                self.asm.add_lsl(true, pr, Reg::X4, Reg::X0, s);
            } else {
                self.asm.umull(Reg::X0, Reg::X0, Reg::X5);
                self.asm.add(true, pr, Reg::X4, Reg::X0);
            }
        }

        let unit = enc.bytes() as i32;
        for (k, &d) in dst.iter().enumerate() {
            let comp_off = extra_byte_off + (k as i32) * unit;
            for (lane_i, &pr) in ptr_regs.iter().enumerate() {
                match enc {
                    Encoding::Word => self.asm.ldr(false, Reg::X2, pr, comp_off),
                    Encoding::U8 | Encoding::Unorm8 => self.asm.ldrb(Reg::X2, pr, comp_off),
                    Encoding::I8 | Encoding::Snorm8 => self.asm.ldrsb(Reg::X2, pr, comp_off),
                    Encoding::U16 | Encoding::Unorm16 => self.asm.ldrh(Reg::X2, pr, comp_off),
                    Encoding::I16 => self.asm.ldrsh(Reg::X2, pr, comp_off),
                    Encoding::F16 => unreachable!("F16 excluded from SIMD"),
                }
                self.asm.vins_s_w(VReg::V29, lane_i as u32, Reg::X2);
            }
            match enc {
                Encoding::Unorm8 => {
                    self.asm.vucvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::UNORM8.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                Encoding::Unorm16 => {
                    self.asm.vucvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::UNORM16.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                Encoding::Snorm8 => {
                    self.asm.vscvtf_4s(VReg::V29, VReg::V29);
                    self.splat_u32(VReg::V30, encoding::SNORM8.to_bits());
                    self.asm.vfmul_4s(VReg::V29, VReg::V29, VReg::V30);
                    self.splat_u32(VReg::V30, (-1.0f32).to_bits());
                    self.asm.vfmaxnm_4s(VReg::V29, VReg::V29, VReg::V30);
                }
                _ => {}
            }
            self.commit_v(d, VReg::V29);
        }

        if can_contig {
            self.asm.bind(done_lbl);
        }
    }
}
