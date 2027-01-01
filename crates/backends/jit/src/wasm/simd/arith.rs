//! Unary, binary, integer overflow/division, and transcendental `v128` SIMD emission for WebAssembly.

use super::*;

impl Sfx<'_> {
    pub(super) fn emit_unary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: UnaryOp,
        a: ValueId,
    ) -> Vec<u32> {
        let av = self.values[a.0 as usize].clone();
        match op {
            UnaryOp::Neg => {
                if ty.is_int_kind() {
                    let safe = self.safety.no_overflow_int.contains(&id)
                        || self.global_safe_arith.contains(&id.0);
                    let min_v = (!safe).then(|| self.v128_splat_const(i32::MIN as u32));
                    av.into_iter()
                        .map(|v| {
                            if let Some(mv) = min_v {
                                let ovf = self.v_bin(v, mv, I32X4_EQ);
                                self.record_trap(ovf);
                            }
                            self.v_un(v, I32X4_NEG)
                        })
                        .collect()
                } else {
                    av.into_iter().map(|v| self.v_un(v, F32X4_NEG)).collect()
                }
            }
            UnaryOp::Not => {
                if ty == Type::Bool {
                    let m = self.as_mask(a, av[0]);
                    let inv = self.v_un(m, V128_NOT);
                    if self.mask_bools[id.0 as usize] {
                        vec![inv]
                    } else {
                        vec![self.v_bin(inv, self.ones_v, V128_AND)]
                    }
                } else {
                    av.into_iter().map(|v| self.v_un(v, V128_NOT)).collect()
                }
            }
        }
    }

    pub(super) fn emit_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
    ) -> Vec<u32> {
        let ta = self.types[a.0 as usize];
        let wa = self.values[a.0 as usize].clone();
        let wb = self.values[b.0 as usize].clone();
        let n = wa.len().max(wb.len());
        let get_a = |k: usize| if wa.len() == 1 { wa[0] } else { wa[k] };
        let get_b = |k: usize| if wb.len() == 1 { wb[0] } else { wb[k] };

        let int_like = ta.is_int_kind();

        match op {
            BinaryOp::Add if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let r = self.v_bin(x, y, I32X4_ADD);
                        if !safe {
                            let xr = self.v_bin(x, r, V128_XOR);
                            let yr = self.v_bin(y, r, V128_XOR);
                            let both = self.v_bin(xr, yr, V128_AND);
                            let ovf = self.v_bin(both, self.zero_v, I32X4_LT_S);
                            self.record_trap(ovf);
                        }
                        r
                    })
                    .collect()
            }
            BinaryOp::Sub if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let r = self.v_bin(x, y, I32X4_SUB);
                        if !safe {
                            let xy = self.v_bin(x, y, V128_XOR);
                            let xr = self.v_bin(x, r, V128_XOR);
                            let both = self.v_bin(xy, xr, V128_AND);
                            let ovf = self.v_bin(both, self.zero_v, I32X4_LT_S);
                            self.record_trap(ovf);
                        }
                        r
                    })
                    .collect()
            }
            BinaryOp::Mul if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        if safe {
                            self.v_bin(x, y, I32X4_MUL)
                        } else {
                            let lo64 = self.v_bin(x, y, I64X2_EXTMUL_LOW_I32X4_S);
                            let hi64 = self.v_bin(x, y, I64X2_EXTMUL_HIGH_I32X4_S);
                            let prod32 = self.shuffle(
                                lo64,
                                hi64,
                                [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                            );
                            let hi32 = self.shuffle(
                                lo64,
                                hi64,
                                [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                            );
                            let sign32 = self.v_shift_imm(prod32, 31, I32X4_SHR_S);
                            let ovf = self.v_bin(hi32, sign32, I32X4_NE);
                            self.record_trap(ovf);
                            prod32
                        }
                    })
                    .collect()
            }
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                let is_rem = op == BinaryOp::Rem;
                let const_d = self
                    .const_scalars
                    .get(&b.0)
                    .and_then(|w| (w.len() == 1).then_some(w[0] as i32));
                if let Some(d) = const_d
                    && let Some(magic) = signed_div_magic(d)
                {
                    return (0..n)
                        .map(|k| self.emit_const_sdiv(get_a(k), d, magic, is_rem))
                        .collect();
                }
                let trap_elided =
                    self.safety.safe_div_rem.contains(&id) || self.global_safe_div.contains(&id.0);
                let hw_safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let min_v = (!hw_safe).then(|| self.v128_splat_const(i32::MIN as u32));
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let safe_y = if hw_safe {
                            y
                        } else {
                            let is_zero = self.v_bin(y, self.zero_v, I32X4_EQ);
                            let is_min = self.v_bin(x, min_v.unwrap(), I32X4_EQ);
                            let is_m1 = self.v_bin(y, self.all_ones, I32X4_EQ);
                            let is_ovf = self.v_bin(is_min, is_m1, V128_AND);
                            let bad = self.v_bin(is_zero, is_ovf, V128_OR);
                            if !trap_elided {
                                self.record_trap(bad);
                            }
                            self.v_bitselect(self.ones_v, y, bad)
                        };
                        let res = self.local(Val::V128);
                        self.local_get(self.zero_v);
                        self.local_set(res);
                        let scalar_op = if is_rem { I32_REM_S } else { I32_DIV_S };
                        for lane in 0..4u8 {
                            self.local_get(res);
                            self.local_get(x);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                            self.local_get(safe_y);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                            self.byte(scalar_op);
                            self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                            self.local_set(res);
                        }
                        res
                    })
                    .collect()
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                let sop = match op {
                    BinaryOp::Add => F32X4_ADD,
                    BinaryOp::Sub => F32X4_SUB,
                    BinaryOp::Mul => F32X4_MUL,
                    _ => F32X4_DIV,
                };
                (0..n)
                    .map(|k| self.v_bin(get_a(k), get_b(k), sop))
                    .collect()
            }
            BinaryOp::Rem => (0..n)
                .map(|k| {
                    self.emit_math2_f32(
                        get_a(k),
                        get_b(k),
                        self.uniform[a.0 as usize] && self.uniform[b.0 as usize],
                        "entelechy_jit_fmodf",
                        "entelechy_jit_fmod4f",
                    )
                })
                .collect(),
            BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor => {
                let sop = match op {
                    BinaryOp::And | BinaryOp::BitAnd => V128_AND,
                    BinaryOp::Or | BinaryOp::BitOr => V128_OR,
                    _ => V128_XOR,
                };
                if ty == Type::Bool {
                    if self.mask_bools[id.0 as usize] {
                        let ma = self.as_mask(a, wa[0]);
                        let mb = self.as_mask(b, wb[0]);
                        vec![self.v_bin(ma, mb, sop)]
                    } else {
                        let ba = self.as_bool01(a, wa[0]);
                        let bb = self.as_bool01(b, wb[0]);
                        vec![self.v_bin(ba, bb, sop)]
                    }
                } else {
                    (0..n)
                        .map(|k| self.v_bin(get_a(k), get_b(k), sop))
                        .collect()
                }
            }
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                let (vop, sop) = match op {
                    BinaryOp::Shl => (I32X4_SHL, I32_SHL),
                    BinaryOp::Shr => (I32X4_SHR_S, I32_SHR_S),
                    _ => (I32X4_SHR_U, I32_SHR_U),
                };
                let unif_b = self.uniform[b.0 as usize];
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        if unif_b {
                            let dst = self.local(Val::V128);
                            self.local_get(x);
                            self.local_get(y);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                            self.simd_op(vop);
                            self.local_set(dst);
                            dst
                        } else {
                            let dst = self.local(Val::V128);
                            self.local_get(self.zero_v);
                            self.local_set(dst);
                            for lane in 0..4u8 {
                                self.local_get(dst);
                                self.local_get(x);
                                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                                self.local_get(y);
                                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                                self.byte(sop);
                                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                                self.local_set(dst);
                            }
                            dst
                        }
                    })
                    .collect()
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let sop = if int_like {
                    match op {
                        BinaryOp::Less => I32X4_LT_S,
                        BinaryOp::LessEqual => I32X4_LE_S,
                        BinaryOp::Greater => I32X4_GT_S,
                        _ => I32X4_GE_S,
                    }
                } else {
                    match op {
                        BinaryOp::Less => F32X4_LT,
                        BinaryOp::LessEqual => F32X4_LE,
                        BinaryOp::Greater => F32X4_GT,
                        _ => F32X4_GE,
                    }
                };
                let m = self.v_bin(wa[0], wb[0], sop);
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let is_eq = op == BinaryOp::Equal;
                let lanes = layout::lanes(self.module, ta);
                let mut acc: Option<u32> = None;
                for (k, lane_ty) in lanes.iter().enumerate() {
                    let (va, vb) = if ta == Type::Bool && k == 0 {
                        (self.as_bool01(a, wa[0]), self.as_bool01(b, wb[0]))
                    } else {
                        (wa[k], wb[k])
                    };
                    let cmp = match (lane_ty.is_float(), is_eq) {
                        (true, true) => self.v_bin(va, vb, F32X4_EQ),
                        (true, false) => self.v_bin(va, vb, F32X4_NE),
                        (false, true) => self.v_bin(va, vb, I32X4_EQ),
                        (false, false) => self.v_bin(va, vb, I32X4_NE),
                    };
                    acc = Some(match acc {
                        None => cmp,
                        Some(prev) => self.v_bin(prev, cmp, if is_eq { V128_AND } else { V128_OR }),
                    });
                }
                let m = acc.unwrap_or(if is_eq { self.all_ones } else { self.zero_v });
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
        }
    }

    pub(super) fn v_shift_imm(&mut self, v: u32, count: i32, op: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(v);
        self.i32_const(count);
        self.simd_op(op);
        self.local_set(dst);
        dst
    }

    pub(super) fn emit_const_sdiv(
        &mut self,
        n: u32,
        d: i32,
        magic: SignedDivMagic,
        is_rem: bool,
    ) -> u32 {
        let q = match magic {
            SignedDivMagic::Pow2Pos { shift } => {
                let sign = self.v_shift_imm(n, 31, I32X4_SHR_S);
                let bias = self.v_shift_imm(sign, (32 - shift) as i32, I32X4_SHR_U);
                let adj = self.v_bin(n, bias, I32X4_ADD);
                self.v_shift_imm(adj, shift as i32, I32X4_SHR_S)
            }
            SignedDivMagic::Pow2Neg { shift } => {
                let sign = self.v_shift_imm(n, 31, I32X4_SHR_S);
                let bias = self.v_shift_imm(sign, (32 - shift) as i32, I32X4_SHR_U);
                let adj = self.v_bin(n, bias, I32X4_ADD);
                let qp = self.v_shift_imm(adj, shift as i32, I32X4_SHR_S);
                self.v_un(qp, I32X4_NEG)
            }
            SignedDivMagic::Magic {
                multiplier,
                shift,
                add_dividend,
                sub_dividend,
            } => {
                let mv = self.v128_splat_const(multiplier as u32);
                let lo64 = self.v_bin(n, mv, I64X2_EXTMUL_LOW_I32X4_S);
                let hi64 = self.v_bin(n, mv, I64X2_EXTMUL_HIGH_I32X4_S);
                let mut q = self.shuffle(
                    lo64,
                    hi64,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                );
                if add_dividend {
                    q = self.v_bin(q, n, I32X4_ADD);
                } else if sub_dividend {
                    q = self.v_bin(q, n, I32X4_SUB);
                }
                if shift > 0 {
                    q = self.v_shift_imm(q, shift as i32, I32X4_SHR_S);
                }
                let qsign = self.v_shift_imm(q, 31, I32X4_SHR_U);
                self.v_bin(q, qsign, I32X4_ADD)
            }
        };
        if is_rem {
            let dv = self.v128_splat_const(d as u32);
            let qd = self.v_bin(q, dv, I32X4_MUL);
            self.v_bin(n, qd, I32X4_SUB)
        } else {
            q
        }
    }

    pub(super) fn emit_fminmax(&mut self, a: u32, b: u32, is_max: bool) -> u32 {
        // Exact Rust `f32::min` / `f32::max` (NaN gives way to non-NaN, -0.0 < +0.0).
        let m = self.v_bin(a, b, if is_max { F32X4_MAX } else { F32X4_MIN });
        let a_ok = self.v_bin(a, a, F32X4_EQ);
        let b_ok = self.v_bin(b, b, F32X4_EQ);
        let r1 = self.v_bitselect(m, b, a_ok);
        self.v_bitselect(r1, a, b_ok)
    }

    pub(super) fn emit_math1_f32(
        &mut self,
        v: u32,
        is_uniform: bool,
        scalar_name: &'static str,
        batch_name: &'static str,
    ) -> u32 {
        let dst = self.local(Val::V128);
        if is_uniform {
            self.local_get(v);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.helper_call(scalar_name, &[Val::F32], Some(Val::F32));
            self.simd_op(F32X4_SPLAT);
            self.local_set(dst);
        } else {
            self.push_scratch_addr(self.math_a_off);
            self.local_get(v);
            self.v128_store(0);
            self.push_scratch_addr(self.math_a_off);
            self.helper_call(batch_name, &[Val::I32], None);
            self.push_scratch_addr(self.math_a_off);
            self.v128_load(0);
            self.local_set(dst);
        }
        dst
    }

    pub(super) fn emit_math2_f32(
        &mut self,
        a: u32,
        b: u32,
        both_uniform: bool,
        scalar_name: &'static str,
        batch_name: &'static str,
    ) -> u32 {
        let dst = self.local(Val::V128);
        if both_uniform {
            self.local_get(a);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.local_get(b);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.helper_call(scalar_name, &[Val::F32, Val::F32], Some(Val::F32));
            self.simd_op(F32X4_SPLAT);
            self.local_set(dst);
        } else {
            self.push_scratch_addr(self.math_a_off);
            self.local_get(a);
            self.v128_store(0);
            self.push_scratch_addr(self.math_b_off);
            self.local_get(b);
            self.v128_store(0);
            self.push_scratch_addr(self.math_a_off);
            self.push_scratch_addr(self.math_b_off);
            self.helper_call(batch_name, &[Val::I32, Val::I32], None);
            self.push_scratch_addr(self.math_a_off);
            self.v128_load(0);
            self.local_set(dst);
        }
        dst
    }

    pub(super) fn emit_intrinsic(
        &mut self,
        id: ValueId,
        ty: Type,
        intrinsic: Intrinsic,
        args: &[ValueId],
    ) -> Vec<u32> {
        let w: Vec<Vec<u32>> = args
            .iter()
            .map(|a| self.values[a.0 as usize].clone())
            .collect();
        let is_int0 = self.types[args[0].0 as usize].is_int_kind();

        let n_zip2 = || w[0].len().max(w[1].len());
        let get = |arg: usize, k: usize| {
            if w[arg].len() == 1 {
                w[arg][0]
            } else {
                w[arg][k]
            }
        };

        match intrinsic {
            Intrinsic::Floor => w[0].iter().map(|&v| self.v_un(v, F32X4_FLOOR)).collect(),
            Intrinsic::Ceil => w[0].iter().map(|&v| self.v_un(v, F32X4_CEIL)).collect(),
            Intrinsic::Trunc => w[0].iter().map(|&v| self.v_un(v, F32X4_TRUNC)).collect(),
            Intrinsic::Round => w[0].iter().map(|&v| self.v_un(v, F32X4_NEAREST)).collect(),
            Intrinsic::Sqrt => w[0].iter().map(|&v| self.v_un(v, F32X4_SQRT)).collect(),
            Intrinsic::Fract => w[0]
                .iter()
                .map(|&v| {
                    let fl = self.v_un(v, F32X4_FLOOR);
                    self.v_bin(v, fl, F32X4_SUB)
                })
                .collect(),
            Intrinsic::Abs => {
                let op = if is_int0 { I32X4_ABS } else { F32X4_ABS };
                w[0].iter().map(|&v| self.v_un(v, op)).collect()
            }
            Intrinsic::Sign if is_int0 => w[0]
                .iter()
                .map(|&v| {
                    let pos = self.v_bin(v, self.zero_v, I32X4_GT_S);
                    let neg = self.v_bin(v, self.zero_v, I32X4_LT_S);
                    let low = self.v_bitselect(self.all_ones, self.zero_v, neg);
                    self.v_bitselect(self.ones_v, low, pos)
                })
                .collect(),
            Intrinsic::Sign => {
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                let neg_f = self.v128_splat_const((-1.0f32).to_bits());
                w[0].iter()
                    .map(|&v| {
                        let pos = self.v_bin(v, self.zero_v, F32X4_GT);
                        let neg = self.v_bin(v, self.zero_v, F32X4_LT);
                        let low = self.v_bitselect(neg_f, self.zero_v, neg);
                        self.v_bitselect(one_f, low, pos)
                    })
                    .collect()
            }
            Intrinsic::Min if is_int0 => (0..n_zip2())
                .map(|k| self.v_bin(get(0, k), get(1, k), I32X4_MIN_S))
                .collect(),
            Intrinsic::Max if is_int0 => (0..n_zip2())
                .map(|k| self.v_bin(get(0, k), get(1, k), I32X4_MAX_S))
                .collect(),
            Intrinsic::Min => (0..n_zip2())
                .map(|k| self.emit_fminmax(get(0, k), get(1, k), false))
                .collect(),
            Intrinsic::Max => (0..n_zip2())
                .map(|k| self.emit_fminmax(get(0, k), get(1, k), true))
                .collect(),
            Intrinsic::Clamp if is_int0 => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let lo = self.v_bin(get(0, k), get(1, k), I32X4_MAX_S);
                        self.v_bin(lo, get(2, k), I32X4_MIN_S)
                    })
                    .collect()
            }
            Intrinsic::Clamp => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let lo = self.emit_fminmax(get(0, k), get(1, k), true);
                        self.emit_fminmax(lo, get(2, k), false)
                    })
                    .collect()
            }
            Intrinsic::Mix => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let a = get(0, k);
                        let span = self.v_bin(get(1, k), a, F32X4_SUB);
                        let scaled = self.v_bin(span, get(2, k), F32X4_MUL);
                        self.v_bin(a, scaled, F32X4_ADD)
                    })
                    .collect()
            }
            Intrinsic::Step => {
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                (0..n_zip2())
                    .map(|k| {
                        let ge = self.v_bin(get(1, k), get(0, k), F32X4_GE);
                        self.v_bitselect(one_f, self.zero_v, ge)
                    })
                    .collect()
            }
            Intrinsic::Smoothstep => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                let two_f = self.v128_splat_const(2.0f32.to_bits());
                let three_f = self.v128_splat_const(3.0f32.to_bits());
                (0..n)
                    .map(|k| {
                        let e0 = get(0, k);
                        let e1 = get(1, k);
                        let x = get(2, k);
                        let num = self.v_bin(x, e0, F32X4_SUB);
                        let den = self.v_bin(e1, e0, F32X4_SUB);
                        let t = self.v_bin(num, den, F32X4_DIV);
                        let t = self.emit_fminmax(t, self.zero_v, true);
                        let t = self.emit_fminmax(t, one_f, false);
                        let t2 = self.v_bin(t, t, F32X4_MUL);
                        let two_t = self.v_bin(two_f, t, F32X4_MUL);
                        let three_m = self.v_bin(three_f, two_t, F32X4_SUB);
                        self.v_bin(t2, three_m, F32X4_MUL)
                    })
                    .collect()
            }
            Intrinsic::ToFloat => {
                let a0 = args[0];
                if self.types[a0.0 as usize] == Type::Bool {
                    let b01 = self.as_bool01(a0, w[0][0]);
                    vec![self.v_un(b01, F32X4_CONVERT_I32X4_S)]
                } else {
                    w[0].iter()
                        .map(|&v| self.v_un(v, F32X4_CONVERT_I32X4_S))
                        .collect()
                }
            }
            Intrinsic::ToInt => {
                let a0 = args[0];
                let a_ty = self.types[a0.0 as usize];
                if a_ty == Type::Bool {
                    vec![self.as_bool01(a0, w[0][0])]
                } else if a_ty.is_int_kind() {
                    w[0].clone()
                } else {
                    w[0].iter()
                        .map(|&v| self.v_un(v, I32X4_TRUNC_SAT_F32X4_S))
                        .collect()
                }
            }
            Intrinsic::AddWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_ADD)],
            Intrinsic::SubWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_SUB)],
            Intrinsic::MulWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_MUL)],
            Intrinsic::Popcount | Intrinsic::Clz | Intrinsic::Ctz => {
                let sop = match intrinsic {
                    Intrinsic::Popcount => I32_POPCNT,
                    Intrinsic::Clz => I32_CLZ,
                    _ => I32_CTZ,
                };
                let v = w[0][0];
                let dst = self.local(Val::V128);
                if self.uniform[args[0].0 as usize] {
                    self.local_get(v);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                    self.byte(sop);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(dst);
                } else {
                    self.local_get(self.zero_v);
                    self.local_set(dst);
                    for lane in 0..4u8 {
                        self.local_get(dst);
                        self.local_get(v);
                        self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                        self.byte(sop);
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(dst);
                    }
                }
                vec![dst]
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                let sop = if intrinsic == Intrinsic::Rotl {
                    I32_ROTL
                } else {
                    I32_ROTR
                };
                let (v, c) = (w[0][0], w[1][0]);
                let dst = self.local(Val::V128);
                self.local_get(self.zero_v);
                self.local_set(dst);
                for lane in 0..4u8 {
                    self.local_get(dst);
                    self.local_get(v);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.local_get(c);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.byte(sop);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(dst);
                }
                vec![dst]
            }
            Intrinsic::Fma => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                let all_unif = self.uniform[args[0].0 as usize]
                    && self.uniform[args[1].0 as usize]
                    && self.uniform[args[2].0 as usize];
                (0..n)
                    .map(|k| {
                        let (a, b, c) = (get(0, k), get(1, k), get(2, k));
                        let dst = self.local(Val::V128);
                        if all_unif {
                            self.local_get(a);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.local_get(b);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.local_get(c);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.helper_call(
                                "entelechy_jit_fmaf",
                                &[Val::F32, Val::F32, Val::F32],
                                Some(Val::F32),
                            );
                            self.simd_op(F32X4_SPLAT);
                            self.local_set(dst);
                        } else {
                            self.local_get(self.zero_v);
                            self.local_set(dst);
                            for lane in 0..4u8 {
                                self.local_get(dst);
                                self.local_get(a);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.local_get(b);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.local_get(c);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.helper_call(
                                    "entelechy_jit_fmaf",
                                    &[Val::F32, Val::F32, Val::F32],
                                    Some(Val::F32),
                                );
                                self.simd_op_lane(F32X4_REPLACE_LANE, lane);
                                self.local_set(dst);
                            }
                        }
                        dst
                    })
                    .collect()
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
                let (s_name, b_name) = unary_math_names(intrinsic);
                let unif = self.uniform[args[0].0 as usize];
                w[0].iter()
                    .map(|&v| self.emit_math1_f32(v, unif, s_name, b_name))
                    .collect()
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let (s_name, b_name) = if intrinsic == Intrinsic::Pow {
                    ("entelechy_jit_powf", "entelechy_jit_pow4f")
                } else {
                    ("entelechy_jit_atan2f", "entelechy_jit_atan2_4f")
                };
                let unif = self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                (0..n_zip2())
                    .map(|k| self.emit_math2_f32(get(0, k), get(1, k), unif, s_name, b_name))
                    .collect()
            }
            Intrinsic::Ult => {
                let m = self.v_bin(w[0][0], w[1][0], I32X4_LT_U);
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let (x, y) = (w[0][0], w[1][0]);
                let trap_elided =
                    self.safety.safe_div_rem.contains(&id) || self.global_safe_div.contains(&id.0);
                let hw_safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let safe_y = if hw_safe {
                    y
                } else {
                    let is_zero = self.v_bin(y, self.zero_v, I32X4_EQ);
                    if !trap_elided {
                        self.record_trap(is_zero);
                    }
                    self.v_bitselect(self.ones_v, y, is_zero)
                };
                let sop = if intrinsic == Intrinsic::Udiv {
                    I32_DIV_U
                } else {
                    I32_REM_U
                };
                let dst = self.local(Val::V128);
                self.local_get(self.zero_v);
                self.local_set(dst);
                for lane in 0..4u8 {
                    self.local_get(dst);
                    self.local_get(x);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.local_get(safe_y);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.byte(sop);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(dst);
                }
                vec![dst]
            }
            Intrinsic::Mulhi | Intrinsic::Umulhi => {
                let (lo_op, hi_op) = if intrinsic == Intrinsic::Mulhi {
                    (I64X2_EXTMUL_LOW_I32X4_S, I64X2_EXTMUL_HIGH_I32X4_S)
                } else {
                    (I64X2_EXTMUL_LOW_I32X4_U, I64X2_EXTMUL_HIGH_I32X4_U)
                };
                let lo64 = self.v_bin(w[0][0], w[1][0], lo_op);
                let hi64 = self.v_bin(w[0][0], w[1][0], hi_op);
                vec![self.shuffle(
                    lo64,
                    hi64,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                )]
            }
            Intrinsic::Bits | Intrinsic::FromBits => w[0].clone(),
            Intrinsic::StopGrad => {
                if ty == Type::Bool {
                    if self.mask_bools[id.0 as usize] {
                        vec![self.as_mask(args[0], w[0][0])]
                    } else {
                        vec![self.as_bool01(args[0], w[0][0])]
                    }
                } else {
                    w[0].clone()
                }
            }
            Intrinsic::ToDouble | Intrinsic::ToLong => {
                unreachable!("64-bit intrinsic filtered out")
            }
        }
    }
}

fn unary_math_names(intrinsic: Intrinsic) -> (&'static str, &'static str) {
    match intrinsic {
        Intrinsic::Sin => ("entelechy_jit_sinf", "entelechy_jit_sin4f"),
        Intrinsic::Cos => ("entelechy_jit_cosf", "entelechy_jit_cos4f"),
        Intrinsic::Tan => ("entelechy_jit_tanf", "entelechy_jit_tan4f"),
        Intrinsic::Asin => ("entelechy_jit_asinf", "entelechy_jit_asin4f"),
        Intrinsic::Acos => ("entelechy_jit_acosf", "entelechy_jit_acos4f"),
        Intrinsic::Atan => ("entelechy_jit_atanf", "entelechy_jit_atan4f"),
        Intrinsic::Exp => ("entelechy_jit_expf", "entelechy_jit_exp4f"),
        Intrinsic::Log => ("entelechy_jit_logf", "entelechy_jit_log4f"),
        Intrinsic::Exp2 => ("entelechy_jit_exp2f", "entelechy_jit_exp2_4f"),
        Intrinsic::Log2 => ("entelechy_jit_log2f", "entelechy_jit_log2_4f"),
        Intrinsic::Sinh => ("entelechy_jit_sinhf", "entelechy_jit_sinh4f"),
        Intrinsic::Cosh => ("entelechy_jit_coshf", "entelechy_jit_cosh4f"),
        _ => ("entelechy_jit_tanhf", "entelechy_jit_tanh4f"),
    }
}
