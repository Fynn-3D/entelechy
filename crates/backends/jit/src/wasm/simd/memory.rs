//! Field sampling, contiguous quad loads, gathering, subscripting, and inline 2D bilinear filtering for WebAssembly `v128` SIMD.

use super::*;

impl Sfx<'_> {
    pub(super) fn emit_sample(&mut self, id: ValueId, ty: Type, input: u32) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        // Fast contiguous path when `x_cur + 3 <= last_x` (i.e. all 4 lanes in-bounds on row).
        let can_fast = self.is_entry
            && ((enc == Encoding::Word && matches!(n, 1 | 2 | 4))
                || (n == 1
                    && matches!(
                        enc,
                        Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
                    )));

        if can_fast {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            self.local_get(self.x_cur);
            self.i32_const(3);
            self.byte(I32_ADD);
            self.local_get(v.last_x);
            self.byte(I32_LE_U);
            self.byte(IF);
            self.byte(0x40);
            {
                let base = self.local(Val::I32);
                self.local_get(v.words);
                self.local_get(v.row);
                self.local_get(self.x_cur);
                self.byte(I32_ADD);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(base);

                let loaded = self.emit_load_contiguous_quad(base, enc, n, &kinds);
                for (&dst, src) in out.iter().zip(loaded) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(ELSE);
            {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
                let row_v = self.local(Val::V128);
                self.local_get(v.row);
                self.simd_op(I32X4_SPLAT);
                self.local_set(row_v);
                let idx_v = self.v_bin(row_v, cx, I32X4_ADD);
                let gathered = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
                for (&dst, src) in out.iter().zip(gathered) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(END);
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        let last_x_v = self.local(Val::V128);
        self.local_get(v.last_x);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_x_v);
        let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
        let row_v = self.local(Val::V128);
        self.local_get(v.row);
        self.simd_op(I32X4_SPLAT);
        self.local_set(row_v);
        let idx_v = self.v_bin(row_v, cx, I32X4_ADD);
        let out = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    pub(super) fn emit_load_contiguous_quad(
        &mut self,
        base: u32,
        enc: Encoding,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        if enc != Encoding::Word {
            let raw = self.local(Val::V128);
            self.local_get(base);
            match enc {
                Encoding::U8 => {
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                    self.simd_op(I16X8_EXTEND_LOW_I8X16_U);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_U);
                }
                Encoding::I8 => {
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                    self.simd_op(I16X8_EXTEND_LOW_I8X16_S);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_S);
                }
                Encoding::U16 => {
                    self.v128_load_align0(V128_LOAD64_ZERO, 0);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_U);
                }
                Encoding::I16 => {
                    self.v128_load_align0(V128_LOAD64_ZERO, 0);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_S);
                }
                _ => unreachable!(),
            }
            self.local_set(raw);
            if kinds.first() == Some(&Scalar::Bool) {
                let nz = self.v_bin(raw, self.zero_v, I32X4_NE);
                return vec![self.v_bin(nz, self.ones_v, V128_AND)];
            }
            return vec![raw];
        }
        match n {
            1 => {
                let v = self.local(Val::V128);
                self.local_get(base);
                self.v128_load(0);
                self.local_set(v);
                vec![v]
            }
            2 => {
                let q0 = self.local(Val::V128);
                let q1 = self.local(Val::V128);
                self.local_get(base);
                self.v128_load(0);
                self.local_set(q0);
                self.local_get(base);
                self.v128_load(16);
                self.local_set(q1);
                let x = self.shuffle(
                    q0,
                    q1,
                    [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                );
                let y = self.shuffle(
                    q0,
                    q1,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                );
                vec![x, y]
            }
            4 => {
                let mut qs = [0u32; 4];
                for (i, q) in qs.iter_mut().enumerate() {
                    *q = self.local(Val::V128);
                    self.local_get(base);
                    self.v128_load((i * 16) as u32);
                    self.local_set(*q);
                }
                // 4x4 transpose AoS -> SoA!
                let t0 = self.shuffle(
                    qs[0],
                    qs[1],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t1 = self.shuffle(
                    qs[0],
                    qs[1],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let t2 = self.shuffle(
                    qs[2],
                    qs[3],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t3 = self.shuffle(
                    qs[2],
                    qs[3],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let r = self.shuffle(
                    t0,
                    t2,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let g = self.shuffle(
                    t0,
                    t2,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                let b = self.shuffle(
                    t1,
                    t3,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let a = self.shuffle(
                    t1,
                    t3,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                vec![r, g, b, a]
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn emit_at(
        &mut self,
        id: ValueId,
        ty: Type,
        input: u32,
        address: ValueId,
    ) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        // Fast 2D stencil path: `at(grid, coord() + vec2(dx, dy))` -> contiguous `v128.load`!
        if self.is_entry
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
            && enc == Encoding::Word
            && matches!(n, 1 | 2 | 4)
        {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            let xs = self.local(Val::I32);
            self.local_get(self.x_cur);
            if dx != 0 {
                self.i32_const(dx);
                self.byte(I32_ADD);
            }
            self.local_set(xs);
            // Contiguous iff `xs >= 0` AND `xs + 3 <= last_x` (signed check handles negative xs).
            self.local_get(xs);
            self.i32_const(0);
            self.byte(I32_GE_S);
            self.local_get(xs);
            self.i32_const(3);
            self.byte(I32_ADD);
            self.local_get(v.last_x);
            self.byte(I32_LE_U);
            self.byte(I32_AND);
            self.byte(IF);
            self.byte(0x40);
            {
                // Clamp y + dy into [0, last_y].
                let y_s = self.local(Val::I32);
                self.local_get(self.y_vec);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                if dy != 0 {
                    self.i32_const(dy);
                    self.byte(I32_ADD);
                }
                self.local_set(y_s);
                let cy = self.local(Val::I32);
                self.local_get(y_s);
                self.i32_const(0);
                self.local_get(y_s);
                self.i32_const(0);
                self.byte(I32_GT_S);
                self.byte(SELECT);
                self.local_set(cy);
                let cy = self.emit_umin_i32(cy, v.last_y);

                let base = self.local(Val::I32);
                self.local_get(v.words);
                self.local_get(cy);
                self.local_get(v.width);
                self.byte(I32_MUL);
                self.local_get(xs);
                self.byte(I32_ADD);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(base);

                let loaded = self.emit_load_contiguous_quad(base, enc, n, &kinds);
                for (&dst, src) in out.iter().zip(loaded) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(ELSE);
            {
                let idx_v = self.compute_address_indices(id, v, address);
                let gathered = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
                for (&dst, src) in out.iter().zip(gathered) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(END);
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        let idx_v = self.compute_address_indices(id, v, address);
        let out = if self.uniform[address.0 as usize] {
            self.emit_load_uniform_element(v, enc, idx_v, 0, n, &kinds)
        } else {
            self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds)
        };
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    pub(super) fn emit_part(
        &mut self,
        id: ValueId,
        ty: Type,
        input: u32,
        at: Option<ValueId>,
        path: &[Step],
    ) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let port_ty = self.module.manifest.inputs[input as usize].element();
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let unit = enc.bytes() as u32;
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        let pl = entelechy_ir::part_layout(&self.module.structs, port_ty, path)
            .expect("validated part path");

        let idx_v = match at {
            Some(addr) => self.compute_address_indices(id, v, addr),
            None => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
                let row_v = self.local(Val::V128);
                self.local_get(v.row);
                self.simd_op(I32X4_SPLAT);
                self.local_set(row_v);
                self.v_bin(row_v, cx, I32X4_ADD)
            }
        };

        let out = if pl.steps.is_empty() {
            let static_words = pl.base.min(port_words.saturating_sub(n));
            let byte_off = (static_words as u32) * unit;
            if at.is_some_and(|a| self.uniform[a.0 as usize]) {
                self.emit_load_uniform_element(v, enc, idx_v, byte_off, n, &kinds)
            } else {
                self.emit_gather_elements(v, enc, idx_v, byte_off, n, &kinds)
            }
        } else {
            let mut off_v = self.v128_splat_const(pl.base as u32);
            for (step_idx, count, stride) in pl.steps {
                let iv = self.values[step_idx.0 as usize][0];
                let last_v = self.v128_splat_const((count as u32).saturating_sub(1));
                let lo = self.v_bin(iv, self.zero_v, I32X4_MAX_S);
                let cl = self.v_bin(lo, last_v, I32X4_MIN_S);
                let sv = self.v128_splat_const(stride as u32);
                let scaled = self.v_bin(cl, sv, I32X4_MUL);
                off_v = self.v_bin(off_v, scaled, I32X4_ADD);
            }
            let max_w = self.v128_splat_const(port_words.saturating_sub(n) as u32);
            let held = self.v_bin(off_v, max_w, I32X4_MIN_S);
            let inside = self.v_bin(held, self.zero_v, I32X4_MAX_S);
            let unit_v = self.v128_splat_const(unit);
            let byte_off_v = self.v_bin(inside, unit_v, I32X4_MUL);
            self.emit_gather_elements_dyn_off(v, enc, idx_v, byte_off_v, n, &kinds)
        };

        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    pub(super) fn emit_gather_elements_dyn_off(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off_v: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let unit = enc.bytes() as u32;
        let ptr = self.local(Val::I32);
        for lane in 0..4u8 {
            self.local_get(v.words);
            self.local_get(idx_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.local_get(v.element);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            self.local_get(byte_off_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.byte(I32_ADD);
            self.local_set(ptr);
            for (k, &d) in out.iter().enumerate() {
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                self.local_get(d);
                self.emit_load_scalar_word(ptr, enc, (k as u32) * unit, is_bool);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        out
    }

    pub(super) fn compute_address_indices(
        &mut self,
        id: ValueId,
        v: SettledView,
        address: ValueId,
    ) -> u32 {
        let addr_ty = self.types[address.0 as usize];
        let av = self.values[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                if !self.predicated && self.safety.in_bounds_rows_at.contains(&id) {
                    av[0]
                } else {
                    let last_v = self.local(Val::V128);
                    self.local_get(v.last_elem);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(last_v);
                    let lo = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                    self.v_bin(lo, last_v, I32X4_MIN_S)
                }
            }
            Type::Float => self.clamp_floor_u32(av[0], v.last_elem),
            Type::IVec2 => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let last_y_v = self.local(Val::V128);
                self.local_get(v.last_y);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_y_v);
                let lo_x = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                let cx = self.v_bin(lo_x, last_x_v, I32X4_MIN_S);
                let lo_y = self.v_bin(av[1], self.zero_v, I32X4_MAX_S);
                let cy = self.v_bin(lo_y, last_y_v, I32X4_MIN_S);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let row = self.v_bin(cy, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::IVec3 => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let last_y_v = self.local(Val::V128);
                self.local_get(v.last_y);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_y_v);
                let last_z_v = self.local(Val::V128);
                self.local_get(v.last_z);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_z_v);
                let lo_x = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                let cx = self.v_bin(lo_x, last_x_v, I32X4_MIN_S);
                let lo_y = self.v_bin(av[1], self.zero_v, I32X4_MAX_S);
                let cy = self.v_bin(lo_y, last_y_v, I32X4_MIN_S);
                let lo_z = self.v_bin(av[2], self.zero_v, I32X4_MAX_S);
                let cz = self.v_bin(lo_z, last_z_v, I32X4_MIN_S);
                let h_v = self.local(Val::V128);
                self.local_get(v.height);
                self.simd_op(I32X4_SPLAT);
                self.local_set(h_v);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let layer = self.v_bin(cz, h_v, I32X4_MUL);
                let yz = self.v_bin(layer, cy, I32X4_ADD);
                let row = self.v_bin(yz, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::Vec2 => {
                let cx = self.clamp_floor_u32(av[0], v.last_x);
                let cy = self.clamp_floor_u32(av[1], v.last_y);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let row = self.v_bin(cy, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::Vec3 => {
                let cx = self.clamp_floor_u32(av[0], v.last_x);
                let cy = self.clamp_floor_u32(av[1], v.last_y);
                let cz = self.clamp_floor_u32(av[2], v.last_z);
                let h_v = self.local(Val::V128);
                self.local_get(v.height);
                self.simd_op(I32X4_SPLAT);
                self.local_set(h_v);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let layer = self.v_bin(cz, h_v, I32X4_MUL);
                let yz = self.v_bin(layer, cy, I32X4_ADD);
                let row = self.v_bin(yz, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            _ => unreachable!("invalid address type"),
        }
    }

    pub(super) fn clamp_floor_u32(&mut self, coord_f: u32, last_scalar: u32) -> u32 {
        let fl = self.v_un(coord_f, F32X4_FLOOR);
        let i = self.v_un(fl, I32X4_TRUNC_SAT_F32X4_S);
        let lo = self.v_bin(i, self.zero_v, I32X4_MAX_S);
        let last_v = self.local(Val::V128);
        self.local_get(last_scalar);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_v);
        self.v_bin(lo, last_v, I32X4_MIN_S)
    }

    pub(super) fn emit_load_scalar_word(
        &mut self,
        addr: u32,
        enc: Encoding,
        off: u32,
        is_bool: bool,
    ) {
        self.local_get(addr);
        match enc {
            Encoding::Word => self.i32_load(off),
            Encoding::U8 => {
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(off);
            }
            Encoding::I8 => {
                self.byte(I32_LOAD8_S);
                self.uleb(0);
                self.uleb(off);
            }
            Encoding::U16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
            }
            Encoding::I16 => {
                self.byte(I32_LOAD16_S);
                self.uleb(1);
                self.uleb(off);
            }
            Encoding::F16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
                self.helper_call("entelechy_jit_half", &[Val::I32], Some(Val::I32));
            }
            Encoding::Unorm8 => {
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_U);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::UNORM8.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(I32_REINTERPRET_F32);
            }
            Encoding::Unorm16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_U);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::UNORM16.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(I32_REINTERPRET_F32);
            }
            Encoding::Snorm8 => {
                self.byte(I32_LOAD8_S);
                self.uleb(0);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_S);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::SNORM8.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&(-1.0f32).to_bits().to_le_bytes());
                self.byte(F32_MAX);
                self.byte(I32_REINTERPRET_F32);
            }
        }
        if is_bool && enc != Encoding::Word {
            self.i32_const(0);
            self.byte(I32_NE);
        }
    }

    pub(super) fn emit_load_uniform_element(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let base = self.local(Val::I32);
        self.local_get(v.words);
        self.local_get(idx_v);
        self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
        self.local_get(v.element);
        self.byte(I32_MUL);
        self.byte(I32_ADD);
        if byte_off != 0 {
            self.i32_const(byte_off as i32);
            self.byte(I32_ADD);
        }
        self.local_set(base);

        let unit = enc.bytes() as u32;
        (0..n)
            .map(|k| {
                let dst = self.local(Val::V128);
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                if enc == Encoding::Word {
                    self.local_get(base);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k as u32) * 4);
                } else {
                    self.emit_load_scalar_word(base, enc, (k as u32) * unit, is_bool);
                    self.simd_op(I32X4_SPLAT);
                }
                self.local_set(dst);
                dst
            })
            .collect()
    }

    pub(super) fn emit_gather_elements(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let has_bool = kinds.contains(&Scalar::Bool);

        // Fast path: 4-word wide elements (Vec4 / IVec4 / RGBA32F) via 4x `v128.load` + 4x4 transpose.
        if enc == Encoding::Word && n == 4 {
            let mut pix = [0u32; 4];
            let ptr = self.local(Val::I32);
            for (lane, slot) in pix.iter_mut().enumerate() {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane as u8);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                let p = self.local(Val::V128);
                self.local_get(ptr);
                self.v128_load(0);
                self.local_set(p);
                *slot = p;
            }
            let t0 = self.shuffle(
                pix[0],
                pix[1],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let t1 = self.shuffle(
                pix[0],
                pix[1],
                [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
            );
            let t2 = self.shuffle(
                pix[2],
                pix[3],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let t3 = self.shuffle(
                pix[2],
                pix[3],
                [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
            );
            let c0 = self.shuffle(
                t0,
                t2,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c1 = self.shuffle(
                t0,
                t2,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            let c2 = self.shuffle(
                t1,
                t3,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c3 = self.shuffle(
                t1,
                t3,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            return vec![c0, c1, c2, c3];
        }

        // Fast path: 2-word wide elements (Vec2 / IVec2) via 4x `v128.load64_zero` + 2x2 transpose.
        if enc == Encoding::Word && n == 2 {
            let mut pix = [0u32; 4];
            let ptr = self.local(Val::I32);
            for (lane, slot) in pix.iter_mut().enumerate() {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane as u8);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                let p = self.local(Val::V128);
                self.local_get(ptr);
                self.v128_load_align0(V128_LOAD64_ZERO, 0);
                self.local_set(p);
                *slot = p;
            }
            let q0 = self.shuffle(
                pix[0],
                pix[1],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let q1 = self.shuffle(
                pix[2],
                pix[3],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let c0 = self.shuffle(
                q0,
                q1,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c1 = self.shuffle(
                q0,
                q1,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            return vec![c0, c1];
        }

        // Fast path: RGBA8 (`Unorm8`, 4 channels) via 4x packed `i32.load` + SIMD byte deinterleave.
        if enc == Encoding::Unorm8 && n == 4 && !has_bool {
            let packed = self.local(Val::V128);
            let ptr = self.local(Val::I32);
            for lane in 0..4u8 {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                if lane == 0 {
                    self.local_get(ptr);
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                } else {
                    self.local_get(packed);
                    self.local_get(ptr);
                    self.byte(I32_LOAD);
                    self.uleb(0);
                    self.uleb(0);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                }
                self.local_set(packed);
            }
            let scale = self.v128_splat_const(encoding::UNORM8.to_bits());
            let mut out = Vec::with_capacity(4);
            for k in 0..4u8 {
                let bytes = self.shuffle(
                    packed,
                    self.zero_v,
                    [
                        k,
                        16,
                        16,
                        16,
                        4 + k,
                        16,
                        16,
                        16,
                        8 + k,
                        16,
                        16,
                        16,
                        12 + k,
                        16,
                        16,
                        16,
                    ],
                );
                let flt = self.v_un(bytes, F32X4_CONVERT_I32X4_U);
                out.push(self.v_bin(flt, scale, F32X4_MUL));
            }
            return out;
        }

        // Fast path: single-channel R8 (`Unorm8`, 1 channel) via 4x `i32.load8_u` + 1 SIMD convert/mul.
        if enc == Encoding::Unorm8 && n == 1 && !has_bool {
            let acc = self.local(Val::V128);
            self.local_get(self.zero_v);
            self.local_set(acc);
            for lane in 0..4u8 {
                self.local_get(acc);
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(0);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(acc);
            }
            let scale = self.v128_splat_const(encoding::UNORM8.to_bits());
            let flt = self.v_un(acc, F32X4_CONVERT_I32X4_U);
            return vec![self.v_bin(flt, scale, F32X4_MUL)];
        }

        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let unit = enc.bytes() as u32;
        let ptr = self.local(Val::I32);
        for lane in 0..4u8 {
            self.local_get(v.words);
            self.local_get(idx_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.local_get(v.element);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            if byte_off != 0 {
                self.i32_const(byte_off as i32);
                self.byte(I32_ADD);
            }
            self.local_set(ptr);
            for (k, &d) in out.iter().enumerate() {
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                self.local_get(d);
                self.emit_load_scalar_word(ptr, enc, (k as u32) * unit, is_bool);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        out
    }

    /// Computes `(lower_u32x4, upper_u32x4, weight_f32x4)` matching
    /// [`entelechy_rules::linear_axis`] bit-for-bit across all 4 SIMD lanes.
    pub(super) fn emit_linear_axis(&mut self, val: u32, last_scalar: u32) -> (u32, u32, u32) {
        let half = self.v128_splat_const(0.5f32.to_bits());
        let one_f = self.v128_splat_const(1.0f32.to_bits());
        let last_v = self.local(Val::V128);
        self.local_get(last_scalar);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_v);

        let is_ord = self.v_bin(val, val, F32X4_EQ);
        let shifted = self.v_bin(val, half, F32X4_SUB);
        let t = self.v_bitselect(shifted, self.zero_v, is_ord);
        let fl = self.v_un(t, F32X4_FLOOR);
        let trunc_u = self.v_un(fl, I32X4_TRUNC_SAT_F32X4_U);
        let lower = self.v_bin(trunc_u, last_v, I32X4_MIN_U);
        let plus1 = self.v_bin(lower, self.ones_v, I32X4_ADD);
        let upper = self.v_bin(plus1, last_v, I32X4_MIN_U);
        let diff = self.v_bin(t, fl, F32X4_SUB);
        let ge_zero = self.v_bin(diff, self.zero_v, F32X4_MAX);
        let clamped = self.v_bin(ge_zero, one_f, F32X4_MIN);
        let lt_zero = self.v_bin(t, self.zero_v, F32X4_LT);
        let weight = self.v_bitselect(self.zero_v, clamped, lt_zero);
        let lt_last = self.v_bin(lower, last_v, I32X4_LT_U);
        let weight = self.v_bin(weight, lt_last, V128_AND);
        (lower, upper, weight)
    }

    pub(super) fn emit_linear_corner(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        weight_v: u32,
        sums: &[u32],
        is_uniform: bool,
    ) {
        let nz = self.v_bin(weight_v, self.zero_v, F32X4_NE);
        self.local_get(nz);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        let tex = if is_uniform {
            self.emit_load_uniform_element(v, enc, idx_v, 0, sums.len(), &[])
        } else {
            self.emit_gather_elements(v, enc, idx_v, 0, sums.len(), &[])
        };
        for (&sum, t) in sums.iter().zip(tex) {
            let prod = self.v_bin(t, weight_v, F32X4_MUL);
            let added = self.v_bin(sum, prod, F32X4_ADD);
            let next = self.v_bitselect(added, sum, nz);
            self.local_get(next);
            self.local_set(sum);
        }
        self.byte(END);
    }

    pub(super) fn emit_at_linear(&mut self, ty: Type, input: u32, position: ValueId) -> Vec<u32> {
        let pos_ty = self.types[position.0 as usize];
        let pv = self.values[position.0 as usize].clone();
        let n = layout::lanes(self.module, ty).len();
        let enc = port_encoding(self.module, input);
        let is_uniform = self.uniform[position.0 as usize];

        if can_inline_linear(enc, pos_ty, ty, n)
            && let Some(v) = self.views[input as usize]
        {
            let one_f = self.v128_splat_const(1.0f32.to_bits());
            let (x0, x1, fx) = self.emit_linear_axis(pv[0], v.last_x);
            let omx = self.v_bin(one_f, fx, F32X4_SUB);
            let sums: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            for &s in &sums {
                self.local_get(self.zero_v);
                self.local_set(s);
            }
            match pos_ty {
                Type::Float => {
                    self.emit_linear_corner(v, enc, x0, omx, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, x1, fx, &sums, is_uniform);
                }
                Type::Vec2 => {
                    let (y0, y1, fy) = self.emit_linear_axis(pv[1], v.last_y);
                    let omy = self.v_bin(one_f, fy, F32X4_SUB);
                    let w_v = self.local(Val::V128);
                    self.local_get(v.width);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(w_v);
                    let row0 = self.v_bin(y0, w_v, I32X4_MUL);
                    let row1 = self.v_bin(y1, w_v, I32X4_MUL);
                    let idx00 = self.v_bin(row0, x0, I32X4_ADD);
                    let idx10 = self.v_bin(row0, x1, I32X4_ADD);
                    let idx01 = self.v_bin(row1, x0, I32X4_ADD);
                    let idx11 = self.v_bin(row1, x1, I32X4_ADD);
                    let w00 = self.v_bin(omx, omy, F32X4_MUL);
                    let w10 = self.v_bin(fx, omy, F32X4_MUL);
                    let w01 = self.v_bin(omx, fy, F32X4_MUL);
                    let w11 = self.v_bin(fx, fy, F32X4_MUL);
                    self.emit_linear_corner(v, enc, idx00, w00, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx10, w10, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx01, w01, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx11, w11, &sums, is_uniform);
                }
                Type::Vec3 => {
                    let (y0, y1, fy) = self.emit_linear_axis(pv[1], v.last_y);
                    let omy = self.v_bin(one_f, fy, F32X4_SUB);
                    let (z0, z1, fz) = self.emit_linear_axis(pv[2], v.last_z);
                    let omz = self.v_bin(one_f, fz, F32X4_SUB);
                    let w_v = self.local(Val::V128);
                    self.local_get(v.width);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(w_v);
                    let h_v = self.local(Val::V128);
                    self.local_get(v.height);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(h_v);
                    let z0h = self.v_bin(z0, h_v, I32X4_MUL);
                    let z1h = self.v_bin(z1, h_v, I32X4_MUL);
                    let z0y0 = self.v_bin(z0h, y0, I32X4_ADD);
                    let z0y1 = self.v_bin(z0h, y1, I32X4_ADD);
                    let z1y0 = self.v_bin(z1h, y0, I32X4_ADD);
                    let z1y1 = self.v_bin(z1h, y1, I32X4_ADD);
                    let r00 = self.v_bin(z0y0, w_v, I32X4_MUL);
                    let r10 = self.v_bin(z0y1, w_v, I32X4_MUL);
                    let r01 = self.v_bin(z1y0, w_v, I32X4_MUL);
                    let r11 = self.v_bin(z1y1, w_v, I32X4_MUL);
                    let w00 = self.v_bin(omx, omy, F32X4_MUL);
                    let w10 = self.v_bin(fx, omy, F32X4_MUL);
                    let w01 = self.v_bin(omx, fy, F32X4_MUL);
                    let w11 = self.v_bin(fx, fy, F32X4_MUL);
                    let i000 = self.v_bin(r00, x0, I32X4_ADD);
                    let i100 = self.v_bin(r00, x1, I32X4_ADD);
                    let i010 = self.v_bin(r10, x0, I32X4_ADD);
                    let i110 = self.v_bin(r10, x1, I32X4_ADD);
                    let i001 = self.v_bin(r01, x0, I32X4_ADD);
                    let i101 = self.v_bin(r01, x1, I32X4_ADD);
                    let i011 = self.v_bin(r11, x0, I32X4_ADD);
                    let i111 = self.v_bin(r11, x1, I32X4_ADD);
                    let w000 = self.v_bin(w00, omz, F32X4_MUL);
                    let w100 = self.v_bin(w10, omz, F32X4_MUL);
                    let w010 = self.v_bin(w01, omz, F32X4_MUL);
                    let w110 = self.v_bin(w11, omz, F32X4_MUL);
                    let w001 = self.v_bin(w00, fz, F32X4_MUL);
                    let w101 = self.v_bin(w10, fz, F32X4_MUL);
                    let w011 = self.v_bin(w01, fz, F32X4_MUL);
                    let w111 = self.v_bin(w11, fz, F32X4_MUL);
                    self.emit_linear_corner(v, enc, i000, w000, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i100, w100, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i010, w010, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i110, w110, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i001, w001, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i101, w101, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i011, w011, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i111, w111, &sums, is_uniform);
                }
                _ => unreachable!("guarded by can_inline_linear"),
            }
            return sums;
        }

        let half = self.v128_splat_const(0.5f32.to_bits());
        let px = pv[0];
        let py = if pos_ty == Type::Float { half } else { pv[1] };
        let pz = if pos_ty == Type::Vec3 { pv[2] } else { half };

        let call_one = |s: &mut Self, lane: u8| {
            s.local_get(s.ctx);
            s.i32_const(input as i32);
            s.local_get(px);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.local_get(py);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.local_get(pz);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.push_scratch_addr(s.linear_tmp_off);
            s.helper_call(
                "entelechy_jit_linear",
                &[Val::I32, Val::I32, Val::F32, Val::F32, Val::F32, Val::I32],
                None,
            );
        };

        if is_uniform {
            call_one(self, 0);
            (0..n)
                .map(|k| {
                    let dst = self.local(Val::V128);
                    self.push_scratch_addr(self.linear_tmp_off);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k * 4) as u32);
                    self.local_set(dst);
                    dst
                })
                .collect()
        } else {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            for &d in &out {
                self.local_get(self.zero_v);
                self.local_set(d);
            }
            for lane in 0..4u8 {
                call_one(self, lane);
                for (k, &d) in out.iter().enumerate() {
                    self.local_get(d);
                    self.push_scratch_addr(self.linear_tmp_off);
                    self.i32_load((k * 4) as u32);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(d);
                }
            }
            out
        }
    }

    pub(super) fn emit_subscript(
        &mut self,
        ty: Type,
        array: ValueId,
        index: ValueId,
        id: ValueId,
    ) -> Vec<u32> {
        let elem_lanes = layout::lanes(self.module, ty).len();
        let total_lanes = layout::lanes(self.module, self.types[array.0 as usize]).len();
        let count = (total_lanes / elem_lanes.max(1)).max(1);
        let idx_v = self.values[index.0 as usize][0];
        let last_v = self.v128_splat_const((count - 1) as u32);
        let lo = self.v_bin(idx_v, self.zero_v, I32X4_MAX_S);
        let clamped = self.v_bin(lo, last_v, I32X4_MIN_S);

        // Constant array in `frame` rodata!
        if let Some(&tbl_off) = self.const_array_offsets.get(&array.0) {
            let out: Vec<u32> = (0..elem_lanes).map(|_| self.local(Val::V128)).collect();
            if self.uniform[index.0 as usize] {
                let addr = self.local(Val::I32);
                self.push_frame_addr(tbl_off);
                self.local_get(clamped);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                self.i32_const((elem_lanes * 4) as i32);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(addr);
                for (k, &d) in out.iter().enumerate() {
                    self.local_get(addr);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k * 4) as u32);
                    self.local_set(d);
                }
            } else {
                for &d in &out {
                    self.local_get(self.zero_v);
                    self.local_set(d);
                }
                let addr = self.local(Val::I32);
                for lane in 0..4u8 {
                    self.push_frame_addr(tbl_off);
                    self.local_get(clamped);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.i32_const((elem_lanes * 4) as i32);
                    self.byte(I32_MUL);
                    self.byte(I32_ADD);
                    self.local_set(addr);
                    for (k, &d) in out.iter().enumerate() {
                        self.local_get(d);
                        self.local_get(addr);
                        self.i32_load((k * 4) as u32);
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(d);
                    }
                }
            }
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        // Dynamic array: store all v128 lanes to `subscript_off` (SoA layout: `lane_k` at `k*16 + lane*4`).
        let arr_vecs = self.values[array.0 as usize].clone();
        for (k, &v) in arr_vecs.iter().enumerate() {
            self.push_scratch_addr(self.subscript_off);
            self.local_get(v);
            self.v128_store((k * 16) as u32);
        }
        let out: Vec<u32> = (0..elem_lanes).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let base_slot = self.local(Val::I32);
        for lane in 0..4u8 {
            // Element `e`, field `k`, SIMD lane `lane` lives at `subscript_off + (e * elem_lanes + k) * 16 + lane * 4`.
            self.push_scratch_addr(self.subscript_off);
            self.local_get(clamped);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.i32_const((elem_lanes * 16) as i32);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            self.local_set(base_slot);
            for (k, &d) in out.iter().enumerate() {
                self.local_get(d);
                self.local_get(base_slot);
                self.i32_load((k * 16 + usize::from(lane) * 4) as u32);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }
}
