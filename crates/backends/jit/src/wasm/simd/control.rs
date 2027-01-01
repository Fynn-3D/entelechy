//! Helper-call, `If`, `Match`, `Each`, and `Loop` control-flow emission for WebAssembly `v128` SIMD.

use super::*;

impl Sfx<'_> {
    pub(super) fn emit_call(
        &mut self,
        id: ValueId,
        ty: Type,
        callee: usize,
        args: &[ValueId],
    ) -> Vec<u32> {
        let fn_idx = self.vfn_indices[callee].expect("SIMD helper compiled");
        if self.any_trap {
            self.push_scratch_addr(self.call_trap_off);
            self.local_get(self.trap);
            self.v128_store(0);
        }
        if self.counts_work {
            self.push_scratch_addr(self.call_work_off);
            self.local_get(self.work);
            self.v128_store(0);
        }

        // Push args: (ctx, active, trap_ptr, work_ptr, ret_ptr, arg_lanes...)
        self.local_get(self.ctx);
        self.local_get(self.active);
        self.push_scratch_addr(self.call_trap_off);
        self.push_scratch_addr(self.call_work_off);
        self.push_scratch_addr(self.call_ret_off);
        for &a in args {
            let aty = self.types[a.0 as usize];
            let av = self.values[a.0 as usize].clone();
            if aty == Type::Bool {
                let b01 = self.as_bool01(a, av[0]);
                self.local_get(b01);
            } else {
                for v in av {
                    self.local_get(v);
                }
            }
        }
        self.byte(CALL);
        self.uleb(fn_idx);

        if self.any_trap {
            self.push_scratch_addr(self.call_trap_off);
            self.v128_load(0);
            self.local_set(self.trap);
        }
        if self.counts_work {
            self.push_scratch_addr(self.call_work_off);
            self.v128_load(0);
            self.local_set(self.work);
        }

        let n = layout::lanes(self.module, ty).len();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let dst = self.local(Val::V128);
            self.push_scratch_addr(self.call_ret_off);
            self.v128_load((k * 16) as u32);
            self.local_set(dst);
            if ty == Type::Bool && k == 0 && self.mask_bools[id.0 as usize] {
                out.push(self.v_bin(dst, self.zero_v, I32X4_NE));
            } else {
                out.push(dst);
            }
        }
        out
    }

    pub(super) fn emit_if(
        &mut self,
        id: ValueId,
        ty: Type,
        condition: ValueId,
        then: &Block,
        otherwise: &Block,
    ) -> Vec<u32> {
        let n = layout::lanes(self.module, ty).len();
        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        let cond_v = self.values[condition.0 as usize][0];
        let want_mask = ty == Type::Bool && self.mask_bools[id.0 as usize];

        let normalize_res = |s: &mut Self, val_id: ValueId, v: u32, k: usize| -> u32 {
            if ty == Type::Bool && k == 0 {
                if want_mask {
                    s.as_mask(val_id, v)
                } else {
                    s.as_bool01(val_id, v)
                }
            } else {
                v
            }
        };

        // Uniform condition: single scalar branch, zero wasted work!
        if self.uniform[condition.0 as usize] {
            self.local_get(cond_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
            self.byte(IF);
            self.byte(0x40);
            self.emit_block(&then.body);
            let tr = self.values[then.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&tr).enumerate() {
                let norm = normalize_res(self, then.result, sv, k);
                self.local_get(norm);
                self.local_set(d);
            }
            self.byte(ELSE);
            self.emit_block(&otherwise.body);
            let er = self.values[otherwise.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&er).enumerate() {
                let norm = normalize_res(self, otherwise.result, sv, k);
                self.local_get(norm);
                self.local_set(d);
            }
            self.byte(END);
            return out;
        }

        // Small pure divergent `If`: evaluate both sides branchlessly and blend
        // via `v128.bitselect`, skipping `v128.any_true` guards and active-mask saves.
        if scalar_if_is_select_safe(self.module, &then.body, &otherwise.body, self.types, false) {
            let cond_m = self.as_mask(condition, cond_v);
            self.emit_block(&then.body);
            let tr = self.values[then.result.0 as usize].clone();
            self.emit_block(&otherwise.body);
            let er = self.values[otherwise.result.0 as usize].clone();
            for k in 0..n {
                let tv = normalize_res(self, then.result, tr[k], k);
                let ev = normalize_res(self, otherwise.result, er[k], k);
                let blended = self.v_bitselect(tv, ev, cond_m);
                self.local_get(blended);
                self.local_set(out[k]);
            }
            return out;
        }

        // Divergent condition: guarded predicated execution + `v128.bitselect`!
        let cond_m = self.as_mask(condition, cond_v);
        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;
        self.predicated = true;

        let then_m = self.v_bin(saved_active, cond_m, V128_AND);
        let else_m = self.v_bin(saved_active, cond_m, V128_ANDNOT);

        let then_vals: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &tv in &then_vals {
            self.local_get(self.zero_v);
            self.local_set(tv);
        }
        let else_vals: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &ev in &else_vals {
            self.local_get(self.zero_v);
            self.local_set(ev);
        }

        self.local_get(then_m);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(then_m);
        self.local_set(self.active);
        self.emit_block(&then.body);
        let tr = self.values[then.result.0 as usize].clone();
        for (k, (&d, &sv)) in then_vals.iter().zip(&tr).enumerate() {
            let norm = normalize_res(self, then.result, sv, k);
            self.local_get(norm);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(else_m);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(else_m);
        self.local_set(self.active);
        self.emit_block(&otherwise.body);
        let er = self.values[otherwise.result.0 as usize].clone();
        for (k, (&d, &sv)) in else_vals.iter().zip(&er).enumerate() {
            let norm = normalize_res(self, otherwise.result, sv, k);
            self.local_get(norm);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;

        for k in 0..n {
            let blended = self.v_bitselect(then_vals[k], else_vals[k], cond_m);
            self.local_get(blended);
            self.local_set(out[k]);
        }
        out
    }

    pub(super) fn emit_match(
        &mut self,
        id: ValueId,
        ty: Type,
        scrutinee: ValueId,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
    ) -> Vec<u32> {
        let n = layout::lanes(self.module, ty).len();
        let scr_v = self.values[scrutinee.0 as usize][0];
        let want_mask = ty == Type::Bool && self.mask_bools[id.0 as usize];

        // Fast path: pure-constant dense `ConstMatchTable` rodata LUT!
        if let Some(tbl) = self.const_tables.get(&id.0) {
            let tbl_off = self.const_table_offsets[&id.0];
            let lo_v = self.v128_splat_const(tbl.lo as u32);
            let span_v = self.v128_splat_const(tbl.span as u32);
            let rel = self.v_bin(scr_v, lo_v, I32X4_SUB);
            let slot = self.v_bin(rel, span_v, I32X4_MIN_U);
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            let stride = (tbl.nwords * 4) as i32;
            if self.uniform[scrutinee.0 as usize] {
                let addr = self.local(Val::I32);
                self.push_frame_addr(tbl_off);
                self.local_get(slot);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                self.i32_const(stride);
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
                    self.local_get(slot);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.i32_const(stride);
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
            if want_mask {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        // General match: predicated arm masks with `v128.any_true` skip guards!
        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;
        self.predicated = true;

        let rem = self.local(Val::V128);
        self.local_get(saved_active);
        self.local_set(rem);

        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }

        for (patterns, arm) in arms {
            let mut pat_m: Option<u32> = None;
            for &p in patterns {
                let pv = self.v128_splat_const(p as u32);
                let eq = self.v_bin(scr_v, pv, I32X4_EQ);
                pat_m = Some(match pat_m {
                    None => eq,
                    Some(prev) => self.v_bin(prev, eq, V128_OR),
                });
            }
            let Some(pm) = pat_m else { continue };
            let arm_m = self.v_bin(rem, pm, V128_AND);
            let next_rem = self.v_bin(rem, arm_m, V128_ANDNOT);
            self.local_get(next_rem);
            self.local_set(rem);

            self.local_get(arm_m);
            self.simd_op(V128_ANY_TRUE);
            self.byte(IF);
            self.byte(0x40);
            self.local_get(arm_m);
            self.local_set(self.active);
            self.emit_block(&arm.body);
            let res = self.values[arm.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&res).enumerate() {
                let norm = if ty == Type::Bool && k == 0 {
                    if want_mask {
                        self.as_mask(arm.result, sv)
                    } else {
                        self.as_bool01(arm.result, sv)
                    }
                } else {
                    sv
                };
                let merged = self.v_bitselect(norm, d, arm_m);
                self.local_get(merged);
                self.local_set(d);
            }
            self.byte(END);
        }

        self.local_get(rem);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(rem);
        self.local_set(self.active);
        self.emit_block(&otherwise.body);
        let res = self.values[otherwise.result.0 as usize].clone();
        for (k, (&d, &sv)) in out.iter().zip(&res).enumerate() {
            let norm = if ty == Type::Bool && k == 0 {
                if want_mask {
                    self.as_mask(otherwise.result, sv)
                } else {
                    self.as_bool01(otherwise.result, sv)
                }
            } else {
                sv
            };
            let merged = self.v_bitselect(norm, d, rem);
            self.local_get(merged);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;
        out
    }

    pub(super) fn emit_each(&mut self, ty: Type, count: u32, body: &Block) -> Vec<u32> {
        let total_lanes = layout::lanes(self.module, ty).len();
        let elem_lanes = total_lanes / (count as usize).max(1);
        let slot_off = self.shared.reserve_scratch((total_lanes as u32) * 16);

        let idx_s = self.local(Val::I32);
        let idx_v = self.local(Val::V128);
        self.i32_const(0);
        self.local_set(idx_s);

        let outer_carried = self
            .loops
            .last()
            .map(|(c, _)| c.clone())
            .unwrap_or_default();
        self.loops.push((outer_carried, idx_v));

        let dst_ptr = self.local(Val::I32);
        self.push_scratch_addr(slot_off);
        self.local_set(dst_ptr);

        self.byte(LOOP);
        self.byte(0x40);
        {
            self.local_get(idx_s);
            self.simd_op(I32X4_SPLAT);
            self.local_set(idx_v);

            self.emit_block(&body.body);
            let elem_ty = self.types[body.result.0 as usize];
            let elem_vals = self.values[body.result.0 as usize].clone();
            for (k, &ev) in elem_vals.iter().enumerate() {
                let stored = if elem_ty == Type::Bool && k == 0 {
                    self.as_bool01(body.result, ev)
                } else {
                    ev
                };
                self.local_get(dst_ptr);
                self.local_get(stored);
                self.v128_store((k * 16) as u32);
            }

            self.local_get(dst_ptr);
            self.i32_const((elem_lanes * 16) as i32);
            self.byte(I32_ADD);
            self.local_set(dst_ptr);

            self.local_get(idx_s);
            self.i32_const(1);
            self.byte(I32_ADD);
            self.local_set(idx_s);

            self.local_get(idx_s);
            self.i32_const(count as i32);
            self.byte(I32_LT_U);
            self.byte(BR_IF);
            self.uleb(0);
        }
        self.byte(END);
        self.loops.pop();

        (0..total_lanes)
            .map(|k| {
                let v = self.local(Val::V128);
                self.push_scratch_addr(slot_off);
                self.v128_load((k * 16) as u32);
                self.local_set(v);
                v
            })
            .collect()
    }

    pub(super) fn emit_loop(
        &mut self,
        id: ValueId,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        body: &Block,
        until: Option<&Block>,
    ) -> Vec<u32> {
        let carried_ty = self.types[init.0 as usize];
        let init_vals = self.values[init.0 as usize].clone();
        let n = init_vals.len();
        let cur: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for (k, (&c, &iv)) in cur.iter().zip(&init_vals).enumerate() {
            let v = if carried_ty == Type::Bool && k == 0 {
                self.as_bool01(init, iv)
            } else {
                iv
            };
            self.local_get(v);
            self.local_set(c);
        }

        let idx_v = self.local(Val::V128);
        self.local_get(self.zero_v);
        self.local_set(idx_v);

        let ran_v = self.local(Val::V128);
        self.local_get(self.zero_v);
        self.local_set(ran_v);

        let count_v = self.v128_splat_const(count);
        let limit_v = match bound {
            Some(b) => {
                let bv = self.values[b.0 as usize][0];
                let lo = self.v_bin(bv, self.zero_v, I32X4_MAX_S);
                self.v_bin(lo, count_v, I32X4_MIN_S)
            }
            None => count_v,
        };

        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;

        let loop_active = self.local(Val::V128);
        self.local_get(saved_active);
        self.local_set(loop_active);

        let uniform_loop =
            until.is_none() && bound.is_none_or(|b| self.uniform[b.0 as usize]) && !saved_pred;
        if !uniform_loop {
            self.predicated = true;
        }

        self.loops.push((cur.clone(), idx_v));

        self.byte(BLOCK);
        self.byte(0x40);
        self.byte(LOOP);
        self.byte(0x40);
        {
            let within = self.v_bin(idx_v, limit_v, I32X4_LT_S);
            let m = self.v_bin(loop_active, within, V128_AND);
            self.local_get(m);
            self.local_set(loop_active);

            // Exit when no lanes remain active!
            self.local_get(loop_active);
            self.simd_op(V128_ANY_TRUE);
            self.byte(I32_EQZ);
            self.byte(BR_IF);
            self.uleb(1);

            self.local_get(loop_active);
            self.local_set(self.active);

            // Evaluate `until` before body; lanes where `until` is true exit the loop.
            if let Some(u_block) = until {
                self.emit_block(&u_block.body);
                let uv = self.values[u_block.result.0 as usize][0];
                let stop_m = self.as_mask(u_block.result, uv);
                let keep = self.v_bin(loop_active, stop_m, V128_ANDNOT);
                self.local_get(keep);
                self.local_set(loop_active);
                self.local_get(loop_active);
                self.simd_op(V128_ANY_TRUE);
                self.byte(I32_EQZ);
                self.byte(BR_IF);
                self.uleb(1);
                self.local_get(loop_active);
                self.local_set(self.active);
            }

            self.emit_block(&body.body);
            let next_vals = self.values[body.result.0 as usize].clone();
            for (k, (&c, &nv)) in cur.iter().zip(&next_vals).enumerate() {
                let norm = if carried_ty == Type::Bool && k == 0 {
                    self.as_bool01(body.result, nv)
                } else {
                    nv
                };
                if uniform_loop {
                    self.local_get(norm);
                    self.local_set(c);
                } else {
                    let blended = self.v_bitselect(norm, c, loop_active);
                    self.local_get(blended);
                    self.local_set(c);
                }
            }

            // Advance `ran` and `idx`: subtracting `loop_active` (-1) adds +1 per active lane!
            let next_ran = self.v_bin(ran_v, loop_active, I32X4_SUB);
            self.local_get(next_ran);
            self.local_set(ran_v);
            let next_idx = self.v_bin(idx_v, self.ones_v, I32X4_ADD);
            self.local_get(next_idx);
            self.local_set(idx_v);

            // Exit loop early if a speculative trap (overflow/div0/work Look) already triggered.
            if self.any_trap {
                self.local_get(self.trap);
                self.simd_op(V128_ANY_TRUE);
                self.byte(BR_IF);
                self.uleb(1);
            }

            self.byte(BR);
            self.uleb(0);
        }
        self.byte(END);
        self.byte(END);

        self.loops.pop();
        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;
        self.loop_ran.insert(id.0, ran_v);

        if carried_ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(cur[0], self.zero_v, I32X4_NE)]
        } else {
            cur
        }
    }
}
