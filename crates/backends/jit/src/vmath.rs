//! Hardware-vectorized deterministic IEEE-754 `f32` transcendentals for
//! `entelechy-jit` (4-wide AArch64 NEON, 4-wide x86-64 SSE4.1, and 8-wide
//! x86-64 AVX2), guaranteed **bit-for-bit identical (`u32 == u32`)** to
//! [`entelechy_ir::math`] across every input on macOS, Linux, Windows, and
//! WebAssembly.
//!
//! Every fast-path polynomial uses non-contracted IEEE-754 vector `mul` + `add`
//! in the exact operation order of [`entelechy_ir::math`]; any lane hitting an
//! out-of-range or non-finite edge case falls back cleanly to the canonical
//! scalar routine.

use entelechy_ir::math as m;

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use entelechy_ir::math as m;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn all_true(mask: uint32x4_t) -> bool {
        vminvq_u32(mask) != 0
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn exp2_poly(r: float32x4_t) -> float32x4_t {
        let p = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::EXP2_C6), r),
            vdupq_n_f32(m::EXP2_C5),
        );
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP2_C4));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP2_C3));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP2_C2));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP2_C1));
        vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.0))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn exp_poly(r: float32x4_t) -> float32x4_t {
        let p = vaddq_f32(vmulq_f32(vdupq_n_f32(m::EXP_C7), r), vdupq_n_f32(m::EXP_C6));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP_C5));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP_C4));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP_C3));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(m::EXP_C2));
        let p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.0));
        vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.0))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn exp_fast(x: float32x4_t) -> float32x4_t {
        let k = vrndmq_f32(vaddq_f32(
            vmulq_f32(x, vdupq_n_f32(m::INV_LN2_F32)),
            vdupq_n_f32(0.5),
        ));
        let ki = vcvtq_s32_f32(k);
        let r = vsubq_f32(
            vsubq_f32(x, vmulq_f32(k, vdupq_n_f32(m::LN2_HI_F32))),
            vmulq_f32(k, vdupq_n_f32(m::LN2_LO_F32)),
        );
        let p = unsafe { exp_poly(r) };
        let scale = vreinterpretq_f32_u32(vshlq_n_u32::<23>(vreinterpretq_u32_s32(vaddq_s32(
            ki,
            vdupq_n_s32(127),
        ))));
        vmulq_f32(p, scale)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn exp2_4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let ok = vandq_u32(
            vcgeq_f32(x, vdupq_n_f32(-126.0)),
            vcleq_f32(x, vdupq_n_f32(127.0)),
        );
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::exp2_f32(*v);
            }
            return;
        }
        let k = vrndmq_f32(vaddq_f32(x, vdupq_n_f32(0.5)));
        let ki = vcvtq_s32_f32(k);
        let r = vsubq_f32(x, k);
        let p = unsafe { exp2_poly(r) };
        let scale = vreinterpretq_f32_u32(vshlq_n_u32::<23>(vreinterpretq_u32_s32(vaddq_s32(
            ki,
            vdupq_n_s32(127),
        ))));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), vmulq_f32(p, scale)) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn exp4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let ok = vandq_u32(
            vcgeq_f32(x, vdupq_n_f32(-87.336_54)),
            vcleq_f32(x, vdupq_n_f32(88.0)),
        );
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::exp_f32(*v);
            }
            return;
        }
        unsafe { vst1q_f32(lanes.as_mut_ptr(), exp_fast(x)) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn log_core(mv: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let f = vsubq_f32(mv, one);
        let u = vdivq_f32(f, vaddq_f32(mv, one));
        let s = vmulq_f32(u, u);
        let poly = vaddq_f32(vmulq_f32(vdupq_n_f32(m::LOG_C9), s), vdupq_n_f32(m::LOG_C7));
        let poly = vaddq_f32(vmulq_f32(poly, s), vdupq_n_f32(m::LOG_C5));
        let poly = vaddq_f32(vmulq_f32(poly, s), vdupq_n_f32(m::LOG_C3));
        let u2 = vaddq_f32(u, u);
        vaddq_f32(u2, vmulq_f32(vmulq_f32(u2, s), poly))
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn log4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let bits = vreinterpretq_u32_f32(x);
        let ok = vandq_u32(
            vcgeq_u32(bits, vdupq_n_u32(0x0080_0000)),
            vcltq_u32(bits, vdupq_n_u32(0x7f80_0000)),
        );
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::log_f32(*v);
            }
            return;
        }
        let bias = vdupq_n_u32(0x3f35_04f3);
        let e_bits = vsubq_u32(bits, bias);
        let e = vcvtq_f32_s32(vshrq_n_s32::<23>(vreinterpretq_s32_u32(e_bits)));
        let mv =
            vreinterpretq_f32_u32(vaddq_u32(vandq_u32(e_bits, vdupq_n_u32(0x007f_ffff)), bias));
        let ln_m = unsafe { log_core(mv) };
        let res = vaddq_f32(
            vmulq_f32(e, vdupq_n_f32(m::LN2_HI_F32)),
            vaddq_f32(ln_m, vmulq_f32(e, vdupq_n_f32(m::LN2_LO_F32))),
        );
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn log2_4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let bits = vreinterpretq_u32_f32(x);
        let ok = vandq_u32(
            vcgeq_u32(bits, vdupq_n_u32(0x0080_0000)),
            vcltq_u32(bits, vdupq_n_u32(0x7f80_0000)),
        );
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::log2_f32(*v);
            }
            return;
        }
        let bias = vdupq_n_u32(0x3f35_04f3);
        let e_bits = vsubq_u32(bits, bias);
        let e = vcvtq_f32_s32(vshrq_n_s32::<23>(vreinterpretq_s32_u32(e_bits)));
        let mv =
            vreinterpretq_f32_u32(vaddq_u32(vandq_u32(e_bits, vdupq_n_u32(0x007f_ffff)), bias));
        let one = vdupq_n_f32(1.0);
        let f = vsubq_f32(mv, one);
        let u = vdivq_f32(f, vaddq_f32(mv, one));
        let s = vmulq_f32(u, u);
        let poly = vaddq_f32(vmulq_f32(vdupq_n_f32(m::LOG_C9), s), vdupq_n_f32(m::LOG_C7));
        let poly = vaddq_f32(vmulq_f32(poly, s), vdupq_n_f32(m::LOG_C5));
        let poly = vaddq_f32(vmulq_f32(poly, s), vdupq_n_f32(m::LOG_C3));
        let u2 = vaddq_f32(u, u);
        let u2_hi = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(u2),
            vdupq_n_u32(0xffff_f000),
        ));
        let u2_lo = vsubq_f32(u2, u2_hi);
        let inv_hi = vdupq_n_f32(m::INV_LN2_HI_F32);
        let inv_lo = vdupq_n_f32(m::INV_LN2_LO_F32);
        let hi_prod = vmulq_f32(u2_hi, inv_hi);
        let lo_prod = vaddq_f32(
            vaddq_f32(vmulq_f32(u2_lo, inv_hi), vmulq_f32(u2, inv_lo)),
            vmulq_f32(
                vmulq_f32(vmulq_f32(u2, s), poly),
                vdupq_n_f32(m::INV_LN2_F32),
            ),
        );
        let res = vaddq_f32(e, vaddq_f32(hi_prod, lo_prod));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sincos_fast(x: float32x4_t) -> (int32x4_t, float32x4_t, float32x4_t) {
        let k = vrndmq_f32(vaddq_f32(
            vmulq_f32(x, vdupq_n_f32(m::INV_PIO2_F32)),
            vdupq_n_f32(0.5),
        ));
        let ki = vcvtq_s32_f32(k);
        let r = vsubq_f32(x, vmulq_f32(k, vdupq_n_f32(m::PIO2_1_F32)));
        let r = vsubq_f32(r, vmulq_f32(k, vdupq_n_f32(m::PIO2_2_F32)));
        let r = vsubq_f32(r, vmulq_f32(k, vdupq_n_f32(m::PIO2_3_F32)));
        let r = vsubq_f32(r, vmulq_f32(k, vdupq_n_f32(m::PIO2_4_F32)));
        let r2 = vmulq_f32(r, r);
        let sp = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::SIN_C9), r2),
            vdupq_n_f32(m::SIN_C7),
        );
        let sp = vaddq_f32(vmulq_f32(sp, r2), vdupq_n_f32(m::SIN_C5));
        let sp = vaddq_f32(vmulq_f32(sp, r2), vdupq_n_f32(m::SIN_C3));
        let s = vaddq_f32(r, vmulq_f32(vmulq_f32(r, r2), sp));
        let cp = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::COS_C8), r2),
            vdupq_n_f32(m::COS_C6),
        );
        let cp = vaddq_f32(vmulq_f32(cp, r2), vdupq_n_f32(m::COS_C4));
        let cp = vaddq_f32(vmulq_f32(cp, r2), vdupq_n_f32(m::COS_C2));
        let c = vaddq_f32(vdupq_n_f32(1.0), vmulq_f32(r2, cp));
        (ki, s, c)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sin4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let in_range = vcltq_f32(vabsq_f32(x), vdupq_n_f32(m::TRIG_FAST_LIMIT));
        let neg_zero = vceqq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let ok = vbicq_u32(in_range, neg_zero);
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::sin_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast(x) };
        let pick_s = vceqq_s32(vandq_s32(ki, vdupq_n_s32(1)), vdupq_n_s32(0));
        let val = vbslq_f32(pick_s, s, c);
        let sign = vshlq_n_u32::<30>(vreinterpretq_u32_s32(vandq_s32(ki, vdupq_n_s32(2))));
        let res = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cos4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let ok = vcltq_f32(vabsq_f32(x), vdupq_n_f32(m::TRIG_FAST_LIMIT));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::cos_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast(x) };
        let q = vaddq_s32(ki, vdupq_n_s32(1));
        let pick_s = vceqq_s32(vandq_s32(q, vdupq_n_s32(1)), vdupq_n_s32(0));
        let val = vbslq_f32(pick_s, s, c);
        let sign = vshlq_n_u32::<30>(vreinterpretq_u32_s32(vandq_s32(q, vdupq_n_s32(2))));
        let res = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn tan4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let in_range = vcltq_f32(vabsq_f32(x), vdupq_n_f32(m::TRIG_FAST_LIMIT));
        let neg_zero = vceqq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let ok = vbicq_u32(in_range, neg_zero);
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::tan_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast(x) };
        let pick_even = vceqq_s32(vandq_s32(ki, vdupq_n_s32(1)), vdupq_n_s32(0));
        let num = vbslq_f32(pick_even, s, vnegq_f32(c));
        let den = vbslq_f32(pick_even, c, s);
        unsafe { vst1q_f32(lanes.as_mut_ptr(), vdivq_f32(num, den)) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn atan_pos(a: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let hi_mask = vcgtq_f32(a, vdupq_n_f32(2.414_213_7));
        let mid_mask = vcgtq_f32(a, vdupq_n_f32(0.414_213_57));
        let t_mid = vdivq_f32(vsubq_f32(a, one), vaddq_f32(a, one));
        let t_hi = vdivq_f32(vdupq_n_f32(-1.0), a);
        let t = vbslq_f32(hi_mask, t_hi, vbslq_f32(mid_mask, t_mid, a));
        let base = vbslq_f32(
            hi_mask,
            vdupq_n_f32(FRAC_PI_2),
            vbslq_f32(mid_mask, vdupq_n_f32(FRAC_PI_4), vdupq_n_f32(0.0)),
        );
        let t2 = vmulq_f32(t, t);
        let p = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::ATAN_C9), t2),
            vdupq_n_f32(m::ATAN_C7),
        );
        let p = vaddq_f32(vmulq_f32(p, t2), vdupq_n_f32(m::ATAN_C5));
        let p = vaddq_f32(vmulq_f32(p, t2), vdupq_n_f32(m::ATAN_C3));
        vaddq_f32(base, vaddq_f32(t, vmulq_f32(vmulq_f32(t, t2), p)))
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn atan4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let abs_bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fff_ffff));
        let ok = vcltq_u32(abs_bits, vdupq_n_u32(0x7f80_0000));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::atan_f32(*v);
            }
            return;
        }
        let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let r = unsafe { atan_pos(vreinterpretq_f32_u32(abs_bits)) };
        let res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(r), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn atan2_4(y_lanes: &mut [f32; 4], x_lanes: &[f32; 4]) {
        let y = unsafe { vld1q_f32(y_lanes.as_ptr()) };
        let x = unsafe { vld1q_f32(x_lanes.as_ptr()) };
        let ay_bits = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x7fff_ffff));
        let ax_bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fff_ffff));
        let inf = vdupq_n_u32(0x7f80_0000);
        let zero = vdupq_n_u32(0);
        let ok = vandq_u32(
            vandq_u32(vcgtq_u32(ay_bits, zero), vcltq_u32(ay_bits, inf)),
            vandq_u32(vcgtq_u32(ax_bits, zero), vcltq_u32(ax_bits, inf)),
        );
        if unsafe { !all_true(ok) } {
            for k in 0..4 {
                y_lanes[k] = m::atan2_f32(y_lanes[k], x_lanes[k]);
            }
            return;
        }
        let ay = vreinterpretq_f32_u32(ay_bits);
        let ax = vreinterpretq_f32_u32(ax_bits);
        let le_mask = vcleq_f32(ay, ax);
        let num = vbslq_f32(le_mask, ay, ax);
        let den = vbslq_f32(le_mask, ax, ay);
        let at = unsafe { atan_pos(vdivq_f32(num, den)) };
        let mut a = vbslq_f32(le_mask, at, vsubq_f32(vdupq_n_f32(FRAC_PI_2), at));
        let x_neg = vcltq_f32(x, vdupq_n_f32(0.0));
        a = vbslq_f32(x_neg, vsubq_f32(vdupq_n_f32(PI), a), a);
        let y_sign = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x8000_0000));
        let res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a), y_sign));
        unsafe { vst1q_f32(y_lanes.as_mut_ptr(), res) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn asin_poly(z: float32x4_t) -> float32x4_t {
        let z2 = vmulq_f32(z, z);
        let p = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::ASIN_C13), z2),
            vdupq_n_f32(m::ASIN_C11),
        );
        let p = vaddq_f32(vmulq_f32(p, z2), vdupq_n_f32(m::ASIN_C9));
        let p = vaddq_f32(vmulq_f32(p, z2), vdupq_n_f32(m::ASIN_C7));
        let p = vaddq_f32(vmulq_f32(p, z2), vdupq_n_f32(m::ASIN_C5));
        let p = vaddq_f32(vmulq_f32(p, z2), vdupq_n_f32(m::ASIN_C3));
        vaddq_f32(z, vmulq_f32(vmulq_f32(z, z2), p))
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn asin4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let abs_bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fff_ffff));
        let a = vreinterpretq_f32_u32(abs_bits);
        let ok = vcleq_f32(a, vdupq_n_f32(1.0));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::asin_f32(*v);
            }
            return;
        }
        let lo_mask = vcleq_f32(a, vdupq_n_f32(0.5));
        let z_hi = vsqrtq_f32(vmulq_f32(vsubq_f32(vdupq_n_f32(1.0), a), vdupq_n_f32(0.5)));
        let z = vbslq_f32(lo_mask, a, z_hi);
        let p = unsafe { asin_poly(z) };
        let r = vbslq_f32(
            lo_mask,
            p,
            vsubq_f32(vdupq_n_f32(FRAC_PI_2), vmulq_f32(vdupq_n_f32(2.0), p)),
        );
        let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(r), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acos4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let a = vabsq_f32(x);
        let ok = vcleq_f32(a, vdupq_n_f32(1.0));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::acos_f32(*v);
            }
            return;
        }
        let neg_hi = vcltq_f32(x, vdupq_n_f32(-0.5));
        let pos_hi = vcgtq_f32(x, vdupq_n_f32(0.5));
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let z_neg = vsqrtq_f32(vmulq_f32(vaddq_f32(one, x), half));
        let z_pos = vsqrtq_f32(vmulq_f32(vsubq_f32(one, x), half));
        let z = vbslq_f32(neg_hi, z_neg, vbslq_f32(pos_hi, z_pos, x));
        let p = unsafe { asin_poly(z) };
        let two_p = vmulq_f32(vdupq_n_f32(2.0), p);
        let r = vbslq_f32(
            neg_hi,
            vsubq_f32(vdupq_n_f32(PI), two_p),
            vbslq_f32(pos_hi, two_p, vsubq_f32(vdupq_n_f32(FRAC_PI_2), p)),
        );
        unsafe { vst1q_f32(lanes.as_mut_ptr(), r) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sinh4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let abs_bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fff_ffff));
        let a = vreinterpretq_f32_u32(abs_bits);
        let ok = vcleq_f32(a, vdupq_n_f32(88.0));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::sinh_f32(*v);
            }
            return;
        }
        let small = vcltq_f32(a, vdupq_n_f32(0.5));
        let a2 = vmulq_f32(a, a);
        let sp = vaddq_f32(
            vmulq_f32(
                vaddq_f32(
                    vmulq_f32(vdupq_n_f32(1.984_127e-4), a2),
                    vdupq_n_f32(8.333_334e-3),
                ),
                a2,
            ),
            vdupq_n_f32(1.666_666_7e-1),
        );
        let r_small = vaddq_f32(a, vmulq_f32(vmulq_f32(a, a2), sp));
        let e = unsafe { exp_fast(a) };
        let r_mid = vmulq_f32(
            vdupq_n_f32(0.5),
            vsubq_f32(e, vdivq_f32(vdupq_n_f32(1.0), e)),
        );
        let r = vbslq_f32(small, r_small, r_mid);
        let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(r), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cosh4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let a = vabsq_f32(x);
        let ok = vcleq_f32(a, vdupq_n_f32(88.0));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::cosh_f32(*v);
            }
            return;
        }
        let e = unsafe { exp_fast(a) };
        let r = vmulq_f32(
            vdupq_n_f32(0.5),
            vaddq_f32(e, vdivq_f32(vdupq_n_f32(1.0), e)),
        );
        unsafe { vst1q_f32(lanes.as_mut_ptr(), r) };
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn tanh4(lanes: &mut [f32; 4]) {
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let abs_bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fff_ffff));
        let ok = vcltq_u32(abs_bits, vdupq_n_u32(0x7f80_0000));
        if unsafe { !all_true(ok) } {
            for v in lanes.iter_mut() {
                *v = m::tanh_f32(*v);
            }
            return;
        }
        let a = vreinterpretq_f32_u32(abs_bits);
        let small = vcltq_f32(a, vdupq_n_f32(0.5));
        let mid = vcltq_f32(a, vdupq_n_f32(9.011));
        let a2 = vmulq_f32(a, a);
        let tp = vaddq_f32(
            vmulq_f32(vdupq_n_f32(m::TANH_C11), a2),
            vdupq_n_f32(m::TANH_C9),
        );
        let tp = vaddq_f32(vmulq_f32(tp, a2), vdupq_n_f32(m::TANH_C7));
        let tp = vaddq_f32(vmulq_f32(tp, a2), vdupq_n_f32(m::TANH_C5));
        let tp = vaddq_f32(vmulq_f32(tp, a2), vdupq_n_f32(m::TANH_C3));
        let r_small = vaddq_f32(a, vmulq_f32(vmulq_f32(a, a2), tp));
        // Clamp exponent input to `<= 18.022` so `exp_fast` never sees out-of-range lanes!
        let a_clamped = vminq_f32(a, vdupq_n_f32(9.011));
        let e = unsafe { exp_fast(vaddq_f32(a_clamped, a_clamped)) };
        let one = vdupq_n_f32(1.0);
        let r_mid = vdivq_f32(vsubq_f32(e, one), vaddq_f32(e, one));
        let r = vbslq_f32(small, r_small, vbslq_f32(mid, r_mid, one));
        let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(r), sign));
        unsafe { vst1q_f32(lanes.as_mut_ptr(), res) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn pow2_pair_f64(x_bits: uint32x2_t, y_f32: float32x2_t) -> float32x2_t {
        let bias = vdup_n_u32(0x3f35_04f3);
        let e_bits = vsub_u32(x_bits, bias);
        let e = vcvtq_f64_s64(vmovl_s32(vshr_n_s32::<23>(vreinterpret_s32_u32(e_bits))));
        let m_f32 = vreinterpret_f32_u32(vadd_u32(vand_u32(e_bits, vdup_n_u32(0x007f_ffff)), bias));
        let mv = vcvt_f64_f32(m_f32);
        let one = vdupq_n_f64(1.0);
        let u = vdivq_f64(vsubq_f64(mv, one), vaddq_f64(mv, one));
        let s = vmulq_f64(u, u);
        let p = vaddq_f64(
            vmulq_f64(vdupq_n_f64(1.0 / 15.0), s),
            vdupq_n_f64(1.0 / 13.0),
        );
        let p = vaddq_f64(vmulq_f64(p, s), vdupq_n_f64(1.0 / 11.0));
        let p = vaddq_f64(vmulq_f64(p, s), vdupq_n_f64(1.0 / 9.0));
        let p = vaddq_f64(vmulq_f64(p, s), vdupq_n_f64(1.0 / 7.0));
        let p = vaddq_f64(vmulq_f64(p, s), vdupq_n_f64(1.0 / 5.0));
        let p = vaddq_f64(vmulq_f64(p, s), vdupq_n_f64(1.0 / 3.0));
        let p = vaddq_f64(vmulq_f64(p, s), one);
        let ln_m = vmulq_f64(vmulq_f64(vdupq_n_f64(2.0), u), p);
        let l2 = vaddq_f64(e, vmulq_f64(ln_m, vdupq_n_f64(core::f64::consts::LOG2_E)));
        let prod = vmulq_f64(vcvt_f64_f32(y_f32), l2);

        // Clamp `prod` for safe exponent shift; out-of-range lanes are masked below.
        let overflow = vcgeq_f64(prod, vdupq_n_f64(128.0));
        let underflow = vcleq_f64(prod, vdupq_n_f64(-150.0));
        let pc = vminq_f64(vmaxq_f64(prod, vdupq_n_f64(-150.0)), vdupq_n_f64(128.0));
        let k = vrndmq_f64(vaddq_f64(pc, vdupq_n_f64(0.5)));
        let ki = vcvtq_s64_f64(k);
        let r = vmulq_f64(vsubq_f64(pc, k), vdupq_n_f64(core::f64::consts::LN_2));
        let poly = vaddq_f64(
            vmulq_f64(vdupq_n_f64(1.0 / 362_880.0), r),
            vdupq_n_f64(1.0 / 40_320.0),
        );
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(1.0 / 5_040.0));
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(1.0 / 720.0));
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(1.0 / 120.0));
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(1.0 / 24.0));
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(1.0 / 6.0));
        let poly = vaddq_f64(vmulq_f64(poly, r), vdupq_n_f64(0.5));
        let poly = vaddq_f64(vmulq_f64(poly, r), one);
        let poly = vaddq_f64(vmulq_f64(poly, r), one);
        let scale = vreinterpretq_f64_u64(vshlq_n_u64::<52>(vreinterpretq_u64_s64(vaddq_s64(
            ki,
            vdupq_n_s64(1023),
        ))));
        let val = vmulq_f64(poly, scale);
        let val = vbslq_f64(overflow, vdupq_n_f64(f64::INFINITY), val);
        let val = vbslq_f64(underflow, vdupq_n_f64(0.0), val);
        vcvt_f32_f64(val)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn pow4(a_lanes: &mut [f32; 4], b_lanes: &[f32; 4]) {
        let x = unsafe { vld1q_f32(a_lanes.as_ptr()) };
        let y = unsafe { vld1q_f32(b_lanes.as_ptr()) };
        let x_bits = vreinterpretq_u32_f32(x);
        let y_abs_bits = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x7fff_ffff));
        let inf = vdupq_n_u32(0x7f80_0000);
        // Fast path: all 4 bases positive normal finite, all 4 exponents finite.
        let ok = vandq_u32(
            vandq_u32(
                vcgeq_u32(x_bits, vdupq_n_u32(0x0080_0000)),
                vcltq_u32(x_bits, inf),
            ),
            vcltq_u32(y_abs_bits, inf),
        );
        if unsafe { !all_true(ok) } {
            for k in 0..4 {
                a_lanes[k] = m::pow_f32(a_lanes[k], b_lanes[k]);
            }
            return;
        }
        let lo = unsafe { pow2_pair_f64(vget_low_u32(x_bits), vget_low_f32(y)) };
        let hi = unsafe { pow2_pair_f64(vget_high_u32(x_bits), vget_high_f32(y)) };
        unsafe { vst1q_f32(a_lanes.as_mut_ptr(), vcombine_f32(lo, hi)) };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use entelechy_ir::math as m;

    // ---- 4-wide SSE4.1 ----

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn exp2_poly_128(r: __m128) -> __m128 {
        let p = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::EXP2_C6), r),
            _mm_set1_ps(m::EXP2_C5),
        );
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP2_C4));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP2_C3));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP2_C2));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP2_C1));
        _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn exp_poly_128(r: __m128) -> __m128 {
        let p = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::EXP_C7), r),
            _mm_set1_ps(m::EXP_C6),
        );
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP_C5));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP_C4));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP_C3));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(m::EXP_C2));
        let p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0));
        _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn exp_fast_128(x: __m128) -> __m128 {
        let k = _mm_floor_ps(_mm_add_ps(
            _mm_mul_ps(x, _mm_set1_ps(m::INV_LN2_F32)),
            _mm_set1_ps(0.5),
        ));
        let ki = _mm_cvttps_epi32(k);
        let r = _mm_sub_ps(
            _mm_sub_ps(x, _mm_mul_ps(k, _mm_set1_ps(m::LN2_HI_F32))),
            _mm_mul_ps(k, _mm_set1_ps(m::LN2_LO_F32)),
        );
        let p = unsafe { exp_poly_128(r) };
        let scale = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ki, _mm_set1_epi32(127))));
        _mm_mul_ps(p, scale)
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn exp2_4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let ok = _mm_and_ps(
            _mm_cmpge_ps(x, _mm_set1_ps(-126.0)),
            _mm_cmple_ps(x, _mm_set1_ps(127.0)),
        );
        if _mm_movemask_ps(ok) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::exp2_f32(*v);
            }
            return;
        }
        let k = _mm_floor_ps(_mm_add_ps(x, _mm_set1_ps(0.5)));
        let ki = _mm_cvttps_epi32(k);
        let r = _mm_sub_ps(x, k);
        let p = unsafe { exp2_poly_128(r) };
        let scale = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ki, _mm_set1_epi32(127))));
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_mul_ps(p, scale)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn exp4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let ok = _mm_and_ps(
            _mm_cmpge_ps(x, _mm_set1_ps(-87.336_54)),
            _mm_cmple_ps(x, _mm_set1_ps(88.0)),
        );
        if _mm_movemask_ps(ok) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::exp_f32(*v);
            }
            return;
        }
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), exp_fast_128(x)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn log4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let bits = _mm_castps_si128(x);
        let ok = _mm_and_si128(
            _mm_cmpgt_epi32(bits, _mm_set1_epi32(0x007f_ffff)),
            _mm_cmplt_epi32(bits, _mm_set1_epi32(0x7f80_0000)),
        );
        if _mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::log_f32(*v);
            }
            return;
        }
        let bias = _mm_set1_epi32(0x3f35_04f3);
        let e_bits = _mm_sub_epi32(bits, bias);
        let e = _mm_cvtepi32_ps(_mm_srai_epi32::<23>(e_bits));
        let mv = _mm_castsi128_ps(_mm_add_epi32(
            _mm_and_si128(e_bits, _mm_set1_epi32(0x007f_ffff)),
            bias,
        ));
        let one = _mm_set1_ps(1.0);
        let u = _mm_div_ps(_mm_sub_ps(mv, one), _mm_add_ps(mv, one));
        let s = _mm_mul_ps(u, u);
        let poly = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::LOG_C9), s),
            _mm_set1_ps(m::LOG_C7),
        );
        let poly = _mm_add_ps(_mm_mul_ps(poly, s), _mm_set1_ps(m::LOG_C5));
        let poly = _mm_add_ps(_mm_mul_ps(poly, s), _mm_set1_ps(m::LOG_C3));
        let u2 = _mm_add_ps(u, u);
        let ln_m = _mm_add_ps(u2, _mm_mul_ps(_mm_mul_ps(u2, s), poly));
        let res = _mm_add_ps(
            _mm_mul_ps(e, _mm_set1_ps(m::LN2_HI_F32)),
            _mm_add_ps(ln_m, _mm_mul_ps(e, _mm_set1_ps(m::LN2_LO_F32))),
        );
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn log2_4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let bits = _mm_castps_si128(x);
        let ok = _mm_and_si128(
            _mm_cmpgt_epi32(bits, _mm_set1_epi32(0x007f_ffff)),
            _mm_cmplt_epi32(bits, _mm_set1_epi32(0x7f80_0000)),
        );
        if _mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::log2_f32(*v);
            }
            return;
        }
        let bias = _mm_set1_epi32(0x3f35_04f3);
        let e_bits = _mm_sub_epi32(bits, bias);
        let e = _mm_cvtepi32_ps(_mm_srai_epi32::<23>(e_bits));
        let mv = _mm_castsi128_ps(_mm_add_epi32(
            _mm_and_si128(e_bits, _mm_set1_epi32(0x007f_ffff)),
            bias,
        ));
        let one = _mm_set1_ps(1.0);
        let u = _mm_div_ps(_mm_sub_ps(mv, one), _mm_add_ps(mv, one));
        let s = _mm_mul_ps(u, u);
        let poly = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::LOG_C9), s),
            _mm_set1_ps(m::LOG_C7),
        );
        let poly = _mm_add_ps(_mm_mul_ps(poly, s), _mm_set1_ps(m::LOG_C5));
        let poly = _mm_add_ps(_mm_mul_ps(poly, s), _mm_set1_ps(m::LOG_C3));
        let u2 = _mm_add_ps(u, u);
        let u2_hi = _mm_and_ps(u2, _mm_castsi128_ps(_mm_set1_epi32(0xffff_f000u32 as i32)));
        let u2_lo = _mm_sub_ps(u2, u2_hi);
        let inv_hi = _mm_set1_ps(m::INV_LN2_HI_F32);
        let inv_lo = _mm_set1_ps(m::INV_LN2_LO_F32);
        let hi_prod = _mm_mul_ps(u2_hi, inv_hi);
        let lo_prod = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(u2_lo, inv_hi), _mm_mul_ps(u2, inv_lo)),
            _mm_mul_ps(
                _mm_mul_ps(_mm_mul_ps(u2, s), poly),
                _mm_set1_ps(m::INV_LN2_F32),
            ),
        );
        unsafe {
            _mm_storeu_ps(
                lanes.as_mut_ptr(),
                _mm_add_ps(e, _mm_add_ps(hi_prod, lo_prod)),
            )
        };
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn sincos_fast_128(x: __m128) -> (__m128i, __m128, __m128) {
        let k = _mm_floor_ps(_mm_add_ps(
            _mm_mul_ps(x, _mm_set1_ps(m::INV_PIO2_F32)),
            _mm_set1_ps(0.5),
        ));
        let ki = _mm_cvttps_epi32(k);
        let r = _mm_sub_ps(x, _mm_mul_ps(k, _mm_set1_ps(m::PIO2_1_F32)));
        let r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(m::PIO2_2_F32)));
        let r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(m::PIO2_3_F32)));
        let r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(m::PIO2_4_F32)));
        let r2 = _mm_mul_ps(r, r);
        let sp = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::SIN_C9), r2),
            _mm_set1_ps(m::SIN_C7),
        );
        let sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(m::SIN_C5));
        let sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(m::SIN_C3));
        let s = _mm_add_ps(r, _mm_mul_ps(_mm_mul_ps(r, r2), sp));
        let cp = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::COS_C8), r2),
            _mm_set1_ps(m::COS_C6),
        );
        let cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(m::COS_C4));
        let cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(m::COS_C2));
        let c = _mm_add_ps(_mm_set1_ps(1.0), _mm_mul_ps(r2, cp));
        (ki, s, c)
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sin4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let ax = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)));
        let neg_zero = _mm_castsi128_ps(_mm_cmpeq_epi32(
            _mm_castps_si128(x),
            _mm_set1_epi32(0x8000_0000u32 as i32),
        ));
        let ok = _mm_andnot_ps(neg_zero, _mm_cmplt_ps(ax, _mm_set1_ps(m::TRIG_FAST_LIMIT)));
        if _mm_movemask_ps(ok) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::sin_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast_128(x) };
        let pick_c = _mm_castsi128_ps(_mm_slli_epi32::<31>(ki));
        let val = _mm_blendv_ps(s, c, pick_c);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<30>(_mm_and_si128(ki, _mm_set1_epi32(2))));
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_xor_ps(val, sign)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn cos4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let ax = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)));
        if _mm_movemask_ps(_mm_cmplt_ps(ax, _mm_set1_ps(m::TRIG_FAST_LIMIT))) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::cos_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast_128(x) };
        let q = _mm_add_epi32(ki, _mm_set1_epi32(1));
        let pick_c = _mm_castsi128_ps(_mm_slli_epi32::<31>(q));
        let val = _mm_blendv_ps(s, c, pick_c);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<30>(_mm_and_si128(q, _mm_set1_epi32(2))));
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_xor_ps(val, sign)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn tan4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let ax = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)));
        let neg_zero = _mm_castsi128_ps(_mm_cmpeq_epi32(
            _mm_castps_si128(x),
            _mm_set1_epi32(0x8000_0000u32 as i32),
        ));
        let ok = _mm_andnot_ps(neg_zero, _mm_cmplt_ps(ax, _mm_set1_ps(m::TRIG_FAST_LIMIT)));
        if _mm_movemask_ps(ok) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::tan_f32(*v);
            }
            return;
        }
        let (ki, s, c) = unsafe { sincos_fast_128(x) };
        let pick_odd = _mm_castsi128_ps(_mm_slli_epi32::<31>(ki));
        let neg_c = _mm_xor_ps(c, _mm_castsi128_ps(_mm_set1_epi32(0x8000_0000u32 as i32)));
        let num = _mm_blendv_ps(s, neg_c, pick_odd);
        let den = _mm_blendv_ps(c, s, pick_odd);
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_div_ps(num, den)) };
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn atan_pos_128(a: __m128) -> __m128 {
        let one = _mm_set1_ps(1.0);
        let hi_mask = _mm_cmpgt_ps(a, _mm_set1_ps(2.414_213_7));
        let mid_mask = _mm_cmpgt_ps(a, _mm_set1_ps(0.414_213_57));
        let t_mid = _mm_div_ps(_mm_sub_ps(a, one), _mm_add_ps(a, one));
        let t_hi = _mm_div_ps(_mm_set1_ps(-1.0), a);
        let t = _mm_blendv_ps(_mm_blendv_ps(a, t_mid, mid_mask), t_hi, hi_mask);
        let base = _mm_blendv_ps(
            _mm_blendv_ps(_mm_setzero_ps(), _mm_set1_ps(FRAC_PI_4), mid_mask),
            _mm_set1_ps(FRAC_PI_2),
            hi_mask,
        );
        let t2 = _mm_mul_ps(t, t);
        let p = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::ATAN_C9), t2),
            _mm_set1_ps(m::ATAN_C7),
        );
        let p = _mm_add_ps(_mm_mul_ps(p, t2), _mm_set1_ps(m::ATAN_C5));
        let p = _mm_add_ps(_mm_mul_ps(p, t2), _mm_set1_ps(m::ATAN_C3));
        _mm_add_ps(base, _mm_add_ps(t, _mm_mul_ps(_mm_mul_ps(t, t2), p)))
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn atan4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let abs_bits = _mm_and_si128(_mm_castps_si128(x), _mm_set1_epi32(0x7fff_ffff));
        let ok = _mm_cmplt_epi32(abs_bits, _mm_set1_epi32(0x7f80_0000));
        if _mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::atan_f32(*v);
            }
            return;
        }
        let sign = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x8000_0000u32 as i32)));
        let r = unsafe { atan_pos_128(_mm_castsi128_ps(abs_bits)) };
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_or_ps(r, sign)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn atan2_4(y_lanes: &mut [f32; 4], x_lanes: &[f32; 4]) {
        let y = unsafe { _mm_loadu_ps(y_lanes.as_ptr()) };
        let x = unsafe { _mm_loadu_ps(x_lanes.as_ptr()) };
        let ay_bits = _mm_and_si128(_mm_castps_si128(y), _mm_set1_epi32(0x7fff_ffff));
        let ax_bits = _mm_and_si128(_mm_castps_si128(x), _mm_set1_epi32(0x7fff_ffff));
        let inf = _mm_set1_epi32(0x7f80_0000);
        let zero = _mm_setzero_si128();
        let ok = _mm_and_si128(
            _mm_and_si128(
                _mm_cmpgt_epi32(ay_bits, zero),
                _mm_cmplt_epi32(ay_bits, inf),
            ),
            _mm_and_si128(
                _mm_cmpgt_epi32(ax_bits, zero),
                _mm_cmplt_epi32(ax_bits, inf),
            ),
        );
        if _mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF {
            for k in 0..4 {
                y_lanes[k] = m::atan2_f32(y_lanes[k], x_lanes[k]);
            }
            return;
        }
        let ay = _mm_castsi128_ps(ay_bits);
        let ax = _mm_castsi128_ps(ax_bits);
        let gt_mask = _mm_cmpgt_ps(ay, ax);
        let num = _mm_blendv_ps(ay, ax, gt_mask);
        let den = _mm_blendv_ps(ax, ay, gt_mask);
        let at = unsafe { atan_pos_128(_mm_div_ps(num, den)) };
        let mut a = _mm_blendv_ps(at, _mm_sub_ps(_mm_set1_ps(FRAC_PI_2), at), gt_mask);
        let x_neg = _mm_cmplt_ps(x, _mm_setzero_ps());
        a = _mm_blendv_ps(a, _mm_sub_ps(_mm_set1_ps(PI), a), x_neg);
        let y_sign = _mm_and_ps(y, _mm_castsi128_ps(_mm_set1_epi32(0x8000_0000u32 as i32)));
        unsafe { _mm_storeu_ps(y_lanes.as_mut_ptr(), _mm_or_ps(a, y_sign)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn tanh4(lanes: &mut [f32; 4]) {
        let x = unsafe { _mm_loadu_ps(lanes.as_ptr()) };
        let abs_bits = _mm_and_si128(_mm_castps_si128(x), _mm_set1_epi32(0x7fff_ffff));
        let ok = _mm_cmplt_epi32(abs_bits, _mm_set1_epi32(0x7f80_0000));
        if _mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF {
            for v in lanes.iter_mut() {
                *v = m::tanh_f32(*v);
            }
            return;
        }
        let a = _mm_castsi128_ps(abs_bits);
        let small = _mm_cmplt_ps(a, _mm_set1_ps(0.5));
        let mid = _mm_cmplt_ps(a, _mm_set1_ps(9.011));
        let a2 = _mm_mul_ps(a, a);
        let tp = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(m::TANH_C11), a2),
            _mm_set1_ps(m::TANH_C9),
        );
        let tp = _mm_add_ps(_mm_mul_ps(tp, a2), _mm_set1_ps(m::TANH_C7));
        let tp = _mm_add_ps(_mm_mul_ps(tp, a2), _mm_set1_ps(m::TANH_C5));
        let tp = _mm_add_ps(_mm_mul_ps(tp, a2), _mm_set1_ps(m::TANH_C3));
        let r_small = _mm_add_ps(a, _mm_mul_ps(_mm_mul_ps(a, a2), tp));
        let a_clamped = _mm_min_ps(a, _mm_set1_ps(9.011));
        let e = unsafe { exp_fast_128(_mm_add_ps(a_clamped, a_clamped)) };
        let one = _mm_set1_ps(1.0);
        let r_mid = _mm_div_ps(_mm_sub_ps(e, one), _mm_add_ps(e, one));
        let r = _mm_blendv_ps(_mm_blendv_ps(one, r_mid, mid), r_small, small);
        let sign = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x8000_0000u32 as i32)));
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), _mm_or_ps(r, sign)) };
    }

    // ---- 8-wide AVX2 ----

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn exp_fast_256(x: __m256) -> __m256 {
        let k = _mm256_floor_ps(_mm256_add_ps(
            _mm256_mul_ps(x, _mm256_set1_ps(m::INV_LN2_F32)),
            _mm256_set1_ps(0.5),
        ));
        let ki = _mm256_cvttps_epi32(k);
        let r = _mm256_sub_ps(
            _mm256_sub_ps(x, _mm256_mul_ps(k, _mm256_set1_ps(m::LN2_HI_F32))),
            _mm256_mul_ps(k, _mm256_set1_ps(m::LN2_LO_F32)),
        );
        let p = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(m::EXP_C7), r),
            _mm256_set1_ps(m::EXP_C6),
        );
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP_C5));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP_C4));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP_C3));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP_C2));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            ki,
            _mm256_set1_epi32(127),
        )));
        _mm256_mul_ps(p, scale)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn exp2_8(lanes: &mut [f32; 8]) {
        let x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        let ok = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_set1_ps(-126.0)),
            _mm256_cmp_ps::<_CMP_LE_OQ>(x, _mm256_set1_ps(127.0)),
        );
        if _mm256_movemask_ps(ok) != 0xFF {
            for v in lanes.iter_mut() {
                *v = m::exp2_f32(*v);
            }
            return;
        }
        let k = _mm256_floor_ps(_mm256_add_ps(x, _mm256_set1_ps(0.5)));
        let ki = _mm256_cvttps_epi32(k);
        let r = _mm256_sub_ps(x, k);
        let p = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(m::EXP2_C6), r),
            _mm256_set1_ps(m::EXP2_C5),
        );
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP2_C4));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP2_C3));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP2_C2));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(m::EXP2_C1));
        let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            ki,
            _mm256_set1_epi32(127),
        )));
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_mul_ps(p, scale)) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn exp8(lanes: &mut [f32; 8]) {
        let x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        let ok = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_set1_ps(-87.336_54)),
            _mm256_cmp_ps::<_CMP_LE_OQ>(x, _mm256_set1_ps(88.0)),
        );
        if _mm256_movemask_ps(ok) != 0xFF {
            for v in lanes.iter_mut() {
                *v = m::exp_f32(*v);
            }
            return;
        }
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), exp_fast_256(x)) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn log8(lanes: &mut [f32; 8]) {
        let x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        let bits = _mm256_castps_si256(x);
        let ok = _mm256_and_si256(
            _mm256_cmpgt_epi32(bits, _mm256_set1_epi32(0x007f_ffff)),
            _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7f80_0000), bits),
        );
        if _mm256_movemask_ps(_mm256_castsi256_ps(ok)) != 0xFF {
            for v in lanes.iter_mut() {
                *v = m::log_f32(*v);
            }
            return;
        }
        let bias = _mm256_set1_epi32(0x3f35_04f3);
        let e_bits = _mm256_sub_epi32(bits, bias);
        let e = _mm256_cvtepi32_ps(_mm256_srai_epi32::<23>(e_bits));
        let mv = _mm256_castsi256_ps(_mm256_add_epi32(
            _mm256_and_si256(e_bits, _mm256_set1_epi32(0x007f_ffff)),
            bias,
        ));
        let one = _mm256_set1_ps(1.0);
        let u = _mm256_div_ps(_mm256_sub_ps(mv, one), _mm256_add_ps(mv, one));
        let s = _mm256_mul_ps(u, u);
        let poly = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(m::LOG_C9), s),
            _mm256_set1_ps(m::LOG_C7),
        );
        let poly = _mm256_add_ps(_mm256_mul_ps(poly, s), _mm256_set1_ps(m::LOG_C5));
        let poly = _mm256_add_ps(_mm256_mul_ps(poly, s), _mm256_set1_ps(m::LOG_C3));
        let u2 = _mm256_add_ps(u, u);
        let ln_m = _mm256_add_ps(u2, _mm256_mul_ps(_mm256_mul_ps(u2, s), poly));
        let res = _mm256_add_ps(
            _mm256_mul_ps(e, _mm256_set1_ps(m::LN2_HI_F32)),
            _mm256_add_ps(ln_m, _mm256_mul_ps(e, _mm256_set1_ps(m::LN2_LO_F32))),
        );
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), res) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sin_or_cos_8(lanes: &mut [f32; 8], is_cos: bool) {
        let x = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        let ax = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)));
        let mut ok = _mm256_cmp_ps::<_CMP_LT_OQ>(ax, _mm256_set1_ps(m::TRIG_FAST_LIMIT));
        if !is_cos {
            let neg_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_castps_si256(x),
                _mm256_set1_epi32(0x8000_0000u32 as i32),
            ));
            ok = _mm256_andnot_ps(neg_zero, ok);
        }
        if _mm256_movemask_ps(ok) != 0xFF {
            for v in lanes.iter_mut() {
                *v = if is_cos {
                    m::cos_f32(*v)
                } else {
                    m::sin_f32(*v)
                };
            }
            return;
        }
        let k = _mm256_floor_ps(_mm256_add_ps(
            _mm256_mul_ps(x, _mm256_set1_ps(m::INV_PIO2_F32)),
            _mm256_set1_ps(0.5),
        ));
        let ki = _mm256_cvttps_epi32(k);
        let r = _mm256_sub_ps(x, _mm256_mul_ps(k, _mm256_set1_ps(m::PIO2_1_F32)));
        let r = _mm256_sub_ps(r, _mm256_mul_ps(k, _mm256_set1_ps(m::PIO2_2_F32)));
        let r = _mm256_sub_ps(r, _mm256_mul_ps(k, _mm256_set1_ps(m::PIO2_3_F32)));
        let r = _mm256_sub_ps(r, _mm256_mul_ps(k, _mm256_set1_ps(m::PIO2_4_F32)));
        let r2 = _mm256_mul_ps(r, r);
        let sp = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(m::SIN_C9), r2),
            _mm256_set1_ps(m::SIN_C7),
        );
        let sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(m::SIN_C5));
        let sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(m::SIN_C3));
        let s = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(r, r2), sp));
        let cp = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(m::COS_C8), r2),
            _mm256_set1_ps(m::COS_C6),
        );
        let cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(m::COS_C4));
        let cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(m::COS_C2));
        let c = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(r2, cp));
        let q = if is_cos {
            _mm256_add_epi32(ki, _mm256_set1_epi32(1))
        } else {
            ki
        };
        let pick_c = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(q));
        let val = _mm256_blendv_ps(s, c, pick_c);
        let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(
            q,
            _mm256_set1_epi32(2),
        )));
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_xor_ps(val, sign)) };
    }
}

// -----------------------------------------------------------------------------
// Public Architecture-Dispatched 4-Wide (and 8-Wide AVX2) Entry Points
// -----------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn sin4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::sin4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::sin4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::sin_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn cos4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::cos4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::cos4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::cos_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn tan4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::tan4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::tan4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::tan_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn asin4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::asin4(lanes) };
        return;
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::asin_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn acos4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::acos4(lanes) };
        return;
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::acos_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn atan4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::atan4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::atan4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::atan_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn exp4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::exp4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::exp4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::exp_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn log4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::log4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::log4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::log_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn exp2_4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::exp2_4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::exp2_4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::exp2_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn log2_4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::log2_4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::log2_4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::log2_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn sinh4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::sinh4(lanes) };
        return;
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::sinh_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn cosh4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::cosh4(lanes) };
        return;
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::cosh_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn tanh4(lanes: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::tanh4(lanes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::tanh4(lanes) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for v in lanes.iter_mut() {
        *v = m::tanh_f32(*v);
    }
}

#[inline(always)]
pub(crate) fn pow4(a: &mut [f32; 4], b: &[f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::pow4(a, b) };
        return;
    }
    #[allow(unreachable_code)]
    for k in 0..4 {
        a[k] = m::pow_f32(a[k], b[k]);
    }
}

#[inline(always)]
pub(crate) fn atan2_4(y: &mut [f32; 4], x: &[f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::atan2_4(y, x) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { x86::atan2_4(y, x) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for k in 0..4 {
        y[k] = m::atan2_f32(y[k], x[k]);
    }
}

// 8-wide AVX2 batch helpers (used directly by x86-64 AVX2 8-wide SPMD backend).
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn sin8(lanes: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::sin_or_cos_8(lanes, false) };
        return;
    }
    let (lo, hi) = lanes.split_at_mut(4);
    sin4(lo.try_into().unwrap());
    sin4(hi.try_into().unwrap());
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn cos8(lanes: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::sin_or_cos_8(lanes, true) };
        return;
    }
    let (lo, hi) = lanes.split_at_mut(4);
    cos4(lo.try_into().unwrap());
    cos4(hi.try_into().unwrap());
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn exp8(lanes: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::exp8(lanes) };
        return;
    }
    let (lo, hi) = lanes.split_at_mut(4);
    exp4(lo.try_into().unwrap());
    exp4(hi.try_into().unwrap());
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn exp2_8(lanes: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::exp2_8(lanes) };
        return;
    }
    let (lo, hi) = lanes.split_at_mut(4);
    exp2_4(lo.try_into().unwrap());
    exp2_4(hi.try_into().unwrap());
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn log8(lanes: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::log8(lanes) };
        return;
    }
    let (lo, hi) = lanes.split_at_mut(4);
    log4(lo.try_into().unwrap());
    log4(hi.try_into().unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_eq_bits(name: &str, input: f32, got: f32, want: f32) {
        if want.is_nan() {
            assert!(got.is_nan(), "{name}({input}): got={got} want=NaN");
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{name}({input:e}): got={got:e} ({:#010x}) want={want:e} ({:#010x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn simd_vector_math_matches_scalar_ir_math_bit_for_bit() {
        let mut xs: Vec<f32> = Vec::new();
        for i in -400..=400 {
            xs.push(i as f32 * 0.0371);
        }
        for exp in [-130, -126, -20, -2, -1, 0, 1, 2, 10, 13, 14, 20, 60] {
            let b = 2.0_f32.powi(exp);
            xs.extend_from_slice(&[b, -b, b * 1.37, -b * 1.73]);
        }
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.4142,
            2.4143,
            9.01,
            9.02,
            88.0,
            89.0,
            -87.4,
            16_383.9,
            16_384.1,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(1),
        ]);
        while !xs.len().is_multiple_of(4) {
            xs.push(0.25);
        }

        type UnaryCase = (&'static str, fn(&mut [f32; 4]), fn(f32) -> f32);
        let unary_cases: &[UnaryCase] = &[
            ("sin", sin4, m::sin_f32),
            ("cos", cos4, m::cos_f32),
            ("tan", tan4, m::tan_f32),
            ("asin", asin4, m::asin_f32),
            ("acos", acos4, m::acos_f32),
            ("atan", atan4, m::atan_f32),
            ("exp", exp4, m::exp_f32),
            ("log", log4, m::log_f32),
            ("exp2", exp2_4, m::exp2_f32),
            ("log2", log2_4, m::log2_f32),
            ("sinh", sinh4, m::sinh_f32),
            ("cosh", cosh4, m::cosh_f32),
            ("tanh", tanh4, m::tanh_f32),
        ];

        for &(name, vfn, sfn) in unary_cases {
            for chunk in xs.chunks_exact(4) {
                let mut lanes = [chunk[0], chunk[1], chunk[2], chunk[3]];
                vfn(&mut lanes);
                for k in 0..4 {
                    assert_eq_bits(name, chunk[k], lanes[k], sfn(chunk[k]));
                }
            }
        }

        // Binary cases (`pow`, `atan2`).
        for (idx, chunk) in xs.chunks_exact(4).enumerate() {
            let ys = [
                xs[(idx * 7) % xs.len()],
                xs[(idx * 7 + 1) % xs.len()],
                xs[(idx * 7 + 2) % xs.len()],
                xs[(idx * 7 + 3) % xs.len()],
            ];
            let mut pa = [chunk[0], chunk[1], chunk[2], chunk[3]];
            pow4(&mut pa, &ys);
            for k in 0..4 {
                assert_eq_bits("pow", chunk[k], pa[k], m::pow_f32(chunk[k], ys[k]));
            }
            let mut aa = [chunk[0], chunk[1], chunk[2], chunk[3]];
            atan2_4(&mut aa, &ys);
            for k in 0..4 {
                assert_eq_bits("atan2", chunk[k], aa[k], m::atan2_f32(chunk[k], ys[k]));
            }
        }
    }
}
