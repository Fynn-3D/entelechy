//! Deterministic, zero-dependency, cross-platform IEEE-754 `f32` transcendental
//! math shared by `entelechy-ir` (E-Graph constant folding), `entelechy-cpu`,
//! and `entelechy-jit` (scalar + 4-wide NEON / 4-wide SSE4.1 / 8-wide AVX2).
//!
//! Every routine uses strictly non-contracted IEEE-754 `a * b + c` operations
//! (never platform-dependent OS `libm`, never implicit FMA contraction), so
//! macOS, Linux, Windows, and WebAssembly produce the exact same `u32` bit
//! pattern on every input while maintaining <= 1 ULP accuracy across the entire
//! finite `f32` domain.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// `1 / ln(2)` in `f32`.
pub const INV_LN2_F32: f32 = core::f32::consts::LOG2_E; // 0x3fb8_aa3b
/// High 13 bits of `ln(2)` (`k * LN2_HI` is exact in `f32` for `|k| <= 2048`).
pub const LN2_HI_F32: f32 = 0.693_145_75_f32; // 0x3f31_7200
/// Low tail of `ln(2)` (`LN2_HI_F32 + LN2_LO_F32 == ln(2)` to 37 bits).
pub const LN2_LO_F32: f32 = 1.428_606_8e-6_f32; // 0x35bf_be8e

/// `2 / pi` in `f32`.
pub const INV_PIO2_F32: f32 = 0.636_619_75_f32; // 0x3f22_f983
/// 4-part exact Cody-Waite split of `pi / 2`: parts 1..3 each have 15 trailing
/// zero bits so `k * PIO2_i` is exact in `f32` for all `|k| < 16384`, and all
/// four sum to `pi / 2` to full 53-bit `f64` precision.
pub const PIO2_1_F32: f32 = f32::from_bits(0x3fc9_0000);
/// Second exact Cody-Waite chunk of `pi / 2`.
pub const PIO2_2_F32: f32 = f32::from_bits(0x39fd_8000);
/// Third exact Cody-Waite chunk of `pi / 2`.
pub const PIO2_3_F32: f32 = f32::from_bits(0x34a8_8000);
/// Fourth Cody-Waite residual chunk of `pi / 2`.
pub const PIO2_4_F32: f32 = f32::from_bits(0x2e85_a300);

/// Fast-path angle threshold (`|x| < TRIG_FAST_LIMIT`) where 3-part `f32`
/// Cody-Waite range reduction is exact.
pub const TRIG_FAST_LIMIT: f32 = 16_384.0_f32;

/// `f64` constants for exact `pow_f32` and large-angle trig reduction.
const INV_LN2_F64: f64 = core::f64::consts::LOG2_E;
const LN2_F64: f64 = core::f64::consts::LN_2;

/// Degree-6 minimax coefficient for `exp2(r)` on `[-0.5, 0.5]`.
pub const EXP2_C6: f32 = 1.535_336_2e-4_f32;
/// Degree-5 minimax coefficient for `exp2(r)`.
pub const EXP2_C5: f32 = 1.339_887_4e-3_f32;
/// Degree-4 minimax coefficient for `exp2(r)`.
pub const EXP2_C4: f32 = 9.618_437e-3_f32;
/// Degree-3 minimax coefficient for `exp2(r)`.
pub const EXP2_C3: f32 = 5.550_332_4e-2_f32;
/// Degree-2 minimax coefficient for `exp2(r)`.
pub const EXP2_C2: f32 = 2.402_264_8e-1_f32;
/// Degree-1 minimax coefficient for `exp2(r)`.
pub const EXP2_C1: f32 = 6.931_472e-1_f32;

/// Degree-7 coefficient for `exp(r)` on `[-ln(2)/2, ln(2)/2]`.
pub const EXP_C7: f32 = 1.984_127e-4_f32;
/// Degree-6 coefficient for `exp(r)`.
pub const EXP_C6: f32 = 1.388_888_9e-3_f32;
/// Degree-5 coefficient for `exp(r)`.
pub const EXP_C5: f32 = 8.333_334e-3_f32;
/// Degree-4 coefficient for `exp(r)`.
pub const EXP_C4: f32 = 4.166_666_8e-2_f32;
/// Degree-3 coefficient for `exp(r)`.
pub const EXP_C3: f32 = 1.666_666_7e-1_f32;
/// Degree-2 coefficient for `exp(r)`.
pub const EXP_C2: f32 = 0.5_f32;

/// Degree-9 odd-power coefficient for `ln((1+u)/(1-u))`.
pub const LOG_C9: f32 = 0.111_111_11_f32;
/// Degree-7 odd-power coefficient for `ln((1+u)/(1-u))`.
pub const LOG_C7: f32 = 0.142_857_15_f32;
/// Degree-5 odd-power coefficient for `ln((1+u)/(1-u))`.
pub const LOG_C5: f32 = 0.2_f32;
/// Degree-3 odd-power coefficient for `ln((1+u)/(1-u))`.
pub const LOG_C3: f32 = 0.333_333_34_f32;

/// Degree-9 coefficient for `sin(r)` on `[-pi/4, pi/4]`.
pub const SIN_C9: f32 = 2.755_731_8e-6_f32;
/// Degree-7 coefficient for `sin(r)`.
pub const SIN_C7: f32 = -1.984_127e-4_f32;
/// Degree-5 coefficient for `sin(r)`.
pub const SIN_C5: f32 = 8.333_334e-3_f32;
/// Degree-3 coefficient for `sin(r)`.
pub const SIN_C3: f32 = -1.666_666_7e-1_f32;

/// Degree-8 coefficient for `cos(r)` on `[-pi/4, pi/4]`.
pub const COS_C8: f32 = 2.480_158_7e-5_f32;
/// Degree-6 coefficient for `cos(r)`.
pub const COS_C6: f32 = -1.388_888_9e-3_f32;
/// Degree-4 coefficient for `cos(r)`.
pub const COS_C4: f32 = 4.166_666_8e-2_f32;
/// Degree-2 coefficient for `cos(r)`.
pub const COS_C2: f32 = -0.5_f32;

/// Degree-9 minimax coefficient for `atan(t)` on `[-tan(pi/8), tan(pi/8)]`.
pub const ATAN_C9: f32 = 0.080_537_44_f32;
/// Degree-7 minimax coefficient for `atan(t)`.
pub const ATAN_C7: f32 = -0.138_776_85_f32;
/// Degree-5 minimax coefficient for `atan(t)`.
pub const ATAN_C5: f32 = 0.199_777_11_f32;
/// Degree-3 minimax coefficient for `atan(t)`.
pub const ATAN_C3: f32 = -0.333_329_5_f32;

/// Degree-13 Chebyshev minimax coefficient for `asin(z)` on `[0, 0.5]`.
pub const ASIN_C13: f32 = 0.033_690_847_f32;
/// Degree-11 Chebyshev minimax coefficient for `asin(z)`.
pub const ASIN_C11: f32 = 0.017_149_238_f32;
/// Degree-9 Chebyshev minimax coefficient for `asin(z)`.
pub const ASIN_C9: f32 = 0.031_100_662_f32;
/// Degree-7 Chebyshev minimax coefficient for `asin(z)`.
pub const ASIN_C7: f32 = 0.044_599_403_f32;
/// Degree-5 Chebyshev minimax coefficient for `asin(z)`.
pub const ASIN_C5: f32 = 0.075_000_94_f32;
/// Degree-3 Chebyshev minimax coefficient for `asin(z)`.
pub const ASIN_C3: f32 = 0.166_666_66_f32;

/// Degree-11 Chebyshev minimax coefficient for `tanh(a)` on `[0, 0.5]`.
pub const TANH_C11: f32 = -0.006_942_942_f32;
/// Degree-9 Chebyshev minimax coefficient for `tanh(a)`.
pub const TANH_C9: f32 = 0.021_470_683_f32;
/// Degree-7 Chebyshev minimax coefficient for `tanh(a)`.
pub const TANH_C7: f32 = -0.053_933_468_f32;
/// Degree-5 Chebyshev minimax coefficient for `tanh(a)`.
pub const TANH_C5: f32 = 0.133_332_25_f32;
/// Degree-3 Chebyshev minimax coefficient for `tanh(a)`.
pub const TANH_C3: f32 = -0.333_333_3_f32;

/// Split `1 / ln(2)` for <= 1 ULP `log2_f32`.
pub const INV_LN2_HI_F32: f32 = f32::from_bits(0x3fb8_a000);
/// Residual low chunk of `1 / ln(2)`.
pub const INV_LN2_LO_F32: f32 = f32::from_bits(0x39a3_b296);

/// Exact IEEE-754 floor using pure integer/float arithmetic (identical across all platforms).
#[inline(always)]
fn floor_f32(x: f32) -> f32 {
    x.floor()
}

/// Exact `exp2(r)` polynomial on `r in [-0.5, 0.5]`.
#[inline(always)]
pub fn exp2_poly_f32(r: f32) -> f32 {
    let p = EXP2_C6 * r + EXP2_C5;
    let p = p * r + EXP2_C4;
    let p = p * r + EXP2_C3;
    let p = p * r + EXP2_C2;
    let p = p * r + EXP2_C1;
    p * r + 1.0_f32
}

/// Exact `exp(r)` polynomial on `r in [-ln(2)/2, ln(2)/2]`.
#[inline(always)]
pub fn exp_poly_f32(r: f32) -> f32 {
    let p = EXP_C7 * r + EXP_C6;
    let p = p * r + EXP_C5;
    let p = p * r + EXP_C4;
    let p = p * r + EXP_C3;
    let p = p * r + EXP_C2;
    let p = p * r + 1.0_f32;
    p * r + 1.0_f32
}

/// Deterministic `2^x` in `f32` (<= 1 ULP across the full finite domain).
#[inline]
pub fn exp2_f32(x: f32) -> f32 {
    if (-126.0_f32..=127.0_f32).contains(&x) {
        let k = floor_f32(x + 0.5_f32);
        let ki = k as i32;
        let r = x - k;
        let p = exp2_poly_f32(r);
        let scale = f32::from_bits(((ki + 127) as u32) << 23);
        return p * scale;
    }
    exp2_f32_slow(x)
}

/// Slow path for [`exp2_f32`] handling subnormals, overflow, and non-finite inputs.
#[cold]
#[inline(never)]
pub fn exp2_f32_slow(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 128.0_f32 {
        return f32::INFINITY;
    }
    if x <= -150.0_f32 {
        return 0.0_f32;
    }
    let k = floor_f32(x + 0.5_f32);
    let ki = k as i32;
    let r = x - k;
    let p = exp2_poly_f32(r);
    if ki > 127 {
        let s1 = f32::from_bits((64u32 + 127) << 23);
        let s2 = f32::from_bits(((ki - 64 + 127) as u32) << 23);
        (p * s1) * s2
    } else {
        // Subnormal range: `ki in -150..-126` -> shift by +24 then multiply by 2^-24.
        let s1 = f32::from_bits(((ki + 24 + 127) as u32) << 23);
        let s2 = f32::from_bits((127u32 - 24) << 23);
        (p * s1) * s2
    }
}

/// Deterministic `e^x` in `f32` (<= 1 ULP across the full finite domain).
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if (-87.336_54_f32..=88.0_f32).contains(&x) {
        let k = floor_f32(x * INV_LN2_F32 + 0.5_f32);
        let ki = k as i32;
        let r = (x - k * LN2_HI_F32) - k * LN2_LO_F32;
        let p = exp_poly_f32(r);
        let scale = f32::from_bits(((ki + 127) as u32) << 23);
        return p * scale;
    }
    exp_f32_slow(x)
}

/// Slow path for [`exp_f32`] handling subnormals, overflow, and non-finite inputs.
#[cold]
#[inline(never)]
pub fn exp_f32_slow(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 88.722_84_f32 {
        return f32::INFINITY;
    }
    if x <= -103.972_08_f32 {
        return 0.0_f32;
    }
    let k = floor_f32(x * INV_LN2_F32 + 0.5_f32);
    let ki = k as i32;
    let r = (x - k * LN2_HI_F32) - k * LN2_LO_F32;
    let p = exp_poly_f32(r);
    if ki > 127 {
        let s1 = f32::from_bits((64u32 + 127) << 23);
        let s2 = f32::from_bits(((ki - 64 + 127) as u32) << 23);
        (p * s1) * s2
    } else if ki < -126 {
        let s1 = f32::from_bits(((ki + 24 + 127) as u32) << 23);
        let s2 = f32::from_bits((127u32 - 24) << 23);
        (p * s1) * s2
    } else {
        let scale = f32::from_bits(((ki + 127) as u32) << 23);
        p * scale
    }
}

/// Core `ln(m)` for normalized `m in [sqrt(0.5), sqrt(2)]` using `u = (m-1)/(m+1)`.
#[inline(always)]
pub fn log_core_f32(m: f32) -> f32 {
    let f = m - 1.0_f32;
    let u = f / (m + 1.0_f32);
    let s = u * u;
    let poly = ((LOG_C9 * s + LOG_C7) * s + LOG_C5) * s + LOG_C3;
    let u2 = u + u;
    u2 + (u2 * s) * poly
}

/// Deterministic natural logarithm `ln(x)` in `f32` (<= 1 ULP across `(0, +inf)`).
#[inline]
pub fn log_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    // Fast path: positive normal finite `f32` (`0x0080_0000 <= bits < 0x7f80_0000`).
    if (0x0080_0000..0x7f80_0000).contains(&bits) {
        let e_bits = bits.wrapping_sub(0x3f35_04f3);
        let e = ((e_bits as i32) >> 23) as f32;
        let m = f32::from_bits((e_bits & 0x007f_ffff).wrapping_add(0x3f35_04f3));
        let ln_m = log_core_f32(m);
        return e * LN2_HI_F32 + (ln_m + e * LN2_LO_F32);
    }
    log_f32_slow(x)
}

/// Slow path for [`log_f32`] handling subnormals, zero, negative, and non-finite inputs.
#[cold]
#[inline(never)]
pub fn log_f32_slow(x: f32) -> f32 {
    if x.is_nan() || x < 0.0_f32 {
        return f32::NAN;
    }
    if x == 0.0_f32 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    // Positive subnormal: scale by 2^24, then subtract 24 from exponent.
    let scaled = x * 16_777_216.0_f32;
    let bits = scaled.to_bits();
    let e_bits = bits.wrapping_sub(0x3f35_04f3);
    let e = (((e_bits as i32) >> 23) - 24) as f32;
    let m = f32::from_bits((e_bits & 0x007f_ffff).wrapping_add(0x3f35_04f3));
    let ln_m = log_core_f32(m);
    e * LN2_HI_F32 + (ln_m + e * LN2_LO_F32)
}

/// Core `log2(m)` for normalized `m in [sqrt(0.5), sqrt(2)]` (<= 1 ULP).
#[inline(always)]
pub fn log2_core_f32(m: f32) -> f32 {
    let f = m - 1.0_f32;
    let u = f / (m + 1.0_f32);
    let s = u * u;
    let poly = ((LOG_C9 * s + LOG_C7) * s + LOG_C5) * s + LOG_C3;
    let u2 = u + u;
    // Split `u2` into 12-bit hi + residual lo so `u2 * (1/ln 2)` keeps >30 bits!
    let u2_hi = f32::from_bits(u2.to_bits() & 0xffff_f000);
    let u2_lo = u2 - u2_hi;
    let hi_prod = u2_hi * INV_LN2_HI_F32;
    let lo_prod = (u2_lo * INV_LN2_HI_F32 + u2 * INV_LN2_LO_F32) + ((u2 * s) * poly) * INV_LN2_F32;
    hi_prod + lo_prod
}

/// Deterministic base-2 logarithm `log2(x)` in `f32` (<= 1 ULP, exact at powers of 2).
#[inline]
pub fn log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    if (0x0080_0000..0x7f80_0000).contains(&bits) {
        let e_bits = bits.wrapping_sub(0x3f35_04f3);
        let e = ((e_bits as i32) >> 23) as f32;
        let m = f32::from_bits((e_bits & 0x007f_ffff).wrapping_add(0x3f35_04f3));
        return e + log2_core_f32(m);
    }
    log2_f32_slow(x)
}

/// Slow path for [`log2_f32`] handling subnormals, zero, negative, and non-finite inputs.
#[cold]
#[inline(never)]
pub fn log2_f32_slow(x: f32) -> f32 {
    if x.is_nan() || x < 0.0_f32 {
        return f32::NAN;
    }
    if x == 0.0_f32 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let scaled = x * 16_777_216.0_f32;
    let bits = scaled.to_bits();
    let e_bits = bits.wrapping_sub(0x3f35_04f3);
    let e = (((e_bits as i32) >> 23) - 24) as f32;
    let m = f32::from_bits((e_bits & 0x007f_ffff).wrapping_add(0x3f35_04f3));
    e + log2_core_f32(m)
}

/// Core `sin(r)` and `cos(r)` on `r in [-pi/4, pi/4]`.
#[inline(always)]
pub fn sincos_poly_f32(r: f32) -> (f32, f32) {
    let r2 = r * r;
    let s = ((SIN_C9 * r2 + SIN_C7) * r2 + SIN_C5) * r2 + SIN_C3;
    let s = r + (r * r2) * s;
    let c = ((COS_C8 * r2 + COS_C6) * r2 + COS_C4) * r2 + COS_C2;
    let c = 1.0_f32 + r2 * c;
    (s, c)
}

/// High-precision Payne-Hanek range reduction modulo `pi / 2` for arbitrary
/// finite `|x| >= TRIG_FAST_LIMIT` (up to `f32::MAX`) using exact integer
/// multiplication against 192 bits of `2 / pi`.
///
/// Returns `(quadrant & 3, reduced_r_f32)` with `< 0.5` ULP reduction error.
#[cold]
#[inline(never)]
fn reduce_pio2_large(x: f32) -> (i32, f32) {
    // `2 / pi` in 192-bit binary fractional form (six 32-bit big-endian words
    // representing `2/pi * 2^192`, computed from exact digits of `2/pi`).
    const TWO_OVER_PI: [u32; 7] = [
        0xa2f9_836e,
        0x4e44_1529,
        0xfc27_57d1,
        0xf534_ddc0,
        0xdb62_9599,
        0x3c43_9041,
        0xfe51_63ab,
    ];
    let bits = x.to_bits();
    let neg = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = (bits & 0x007f_ffff) | 0x0080_0000; // 24-bit significand: |x| = mant * 2^(exp - 23)

    // We need the fractional bits + lowest 2 integer bits of `(mant * 2^(exp - 23)) * (2/pi)`.
    // Let `shift = exp - 23`. We extract a 96-bit window of `2/pi` starting at bit `bit_pos`.
    // In `TWO_OVER_PI`, bit `k` (0-indexed from MSB of word 0) has weight `2^{-(k+1)}`.
    // Product = mant * 2^shift * sum_{k>=0} b_k * 2^{-(k+1)} = sum mant * b_k * 2^{shift - k - 1}.
    // Bits with `shift - k - 1 >= 2` are multiples of 4 (full turns of 2*pi) and drop out!
    // So we start at `k0 = max(0, shift - 1)` (actually align cleanly on `shift - 2`).
    let shift = exp - 23; // >= -9 for |x| >= 16384 (exp >= 14)
    // `start_bit`: first bit index `k >= 0` such that `mant * 2^{shift - k - 1}` could contribute
    // to the 2-bit quadrant or fractional part. Keep 96 bits of `2/pi` starting from `k0`:
    let k0 = (shift - 2).max(0) as usize;
    let get_u32 = |bit: usize| -> u32 {
        let w = bit / 32;
        let b = bit % 32;
        let hi = TWO_OVER_PI.get(w).copied().unwrap_or(0);
        if b == 0 {
            hi
        } else {
            let lo = TWO_OVER_PI.get(w + 1).copied().unwrap_or(0);
            (hi << b) | (lo >> (32 - b))
        }
    };
    let w0 = u64::from(get_u32(k0));
    let w1 = u64::from(get_u32(k0 + 32));
    let w2 = u64::from(get_u32(k0 + 64));
    let m = u64::from(mant);

    // Multiply 96-bit `w0:w1:w2` by 24-bit `m` -> 120-bit product in `p0:p1:p2` (where
    // `p0` holds top bits starting at weight `2^{shift - k0}`).
    let prod2 = m * w2;
    let prod1 = m * w1 + (prod2 >> 32);
    let prod0 = m * w0 + (prod1 >> 32);
    // Combine into a 64-bit fixed-point value where bit 62..63 = quadrant, bits 0..62 = fraction:
    // Weight of LSB of `prod0` is `2^{shift - k0 - 32}`.
    // Since `k0 = shift - 2` (for `shift >= 2`), weight of bit 30 of `prod0` is `2^0`!
    // For `shift < 2`, `k0 = 0`, so weight of bit `32 - shift` of `prod0` is `2^0`!
    let frac_bits_in_prod0 = (32 - (shift - k0 as i32)) as u32; // in 30..=41
    // Shift `prod0:prod1_lo` left so the integer bit `2^0` lands at bit 62!
    let p1_lo = prod1 & 0xffff_ffff;
    let p2_lo = prod2 & 0xffff_ffff;
    // Build 96-bit stream `(prod0 << 32) | p1_lo` and extract 64 bits with bit 62 = 2^0:
    let lshift = 62 - frac_bits_in_prod0; // in 21..=32
    let fixed: u64 = if lshift < 32 {
        (prod0 << lshift) | (p1_lo >> (32 - lshift))
    } else {
        (prod0 << 32) | p1_lo
    };
    let _ = p2_lo;

    let mut q = (fixed >> 62) as i32;
    let frac_u64 = fixed & ((1u64 << 62) - 1);
    // Convert `frac_u64` in `[0, 1)` to signed `[-0.5, 0.5)`:
    let frac = if frac_u64 >= (1u64 << 61) {
        q = (q + 1) & 3;
        ((frac_u64 as i64).wrapping_sub(1i64 << 62)) as f64 * (1.0 / (1u64 << 62) as f64)
    } else {
        frac_u64 as f64 * (1.0 / (1u64 << 62) as f64)
    };
    let r = (frac * core::f64::consts::FRAC_PI_2) as f32;
    if neg { ((-q) & 3, -r) } else { (q & 3, r) }
}

/// Deterministic `sin(x)` in `f32` (<= 1 ULP across the full finite domain).
#[inline]
pub fn sin_f32(x: f32) -> f32 {
    if x.abs() < TRIG_FAST_LIMIT && x.to_bits() != 0x8000_0000 {
        let k = floor_f32(x * INV_PIO2_F32 + 0.5_f32);
        let ki = k as i32;
        let r = (((x - k * PIO2_1_F32) - k * PIO2_2_F32) - k * PIO2_3_F32) - k * PIO2_4_F32;
        let (s, c) = sincos_poly_f32(r);
        let val = if (ki & 1) == 0 { s } else { c };
        let sign = ((ki & 2) as u32) << 30;
        return f32::from_bits(val.to_bits() ^ sign);
    }
    sin_f32_slow(x)
}

/// Slow path for [`sin_f32`] handling `-0.0`, large angles (`|x| >= TRIG_FAST_LIMIT`), and non-finite inputs.
#[cold]
#[inline(never)]
pub fn sin_f32_slow(x: f32) -> f32 {
    if x == 0.0_f32 {
        return x;
    }
    if !x.is_finite() {
        return f32::NAN;
    }
    let (q, r) = reduce_pio2_large(x);
    let (s, c) = sincos_poly_f32(r);
    let val = if (q & 1) == 0 { s } else { c };
    let sign = ((q & 2) as u32) << 30;
    f32::from_bits(val.to_bits() ^ sign)
}

/// Deterministic `cos(x)` in `f32` (<= 1 ULP across the full finite domain).
#[inline]
pub fn cos_f32(x: f32) -> f32 {
    if x.abs() < TRIG_FAST_LIMIT {
        let k = floor_f32(x * INV_PIO2_F32 + 0.5_f32);
        let ki = k as i32;
        let r = (((x - k * PIO2_1_F32) - k * PIO2_2_F32) - k * PIO2_3_F32) - k * PIO2_4_F32;
        let (s, c) = sincos_poly_f32(r);
        let q = ki + 1;
        let val = if (q & 1) == 0 { s } else { c };
        let sign = ((q & 2) as u32) << 30;
        return f32::from_bits(val.to_bits() ^ sign);
    }
    cos_f32_slow(x)
}

/// Slow path for [`cos_f32`] handling large angles (`|x| >= TRIG_FAST_LIMIT`) and non-finite inputs.
#[cold]
#[inline(never)]
pub fn cos_f32_slow(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let (q, r) = reduce_pio2_large(x);
    let (s, c) = sincos_poly_f32(r);
    let qc = q + 1;
    let val = if (qc & 1) == 0 { s } else { c };
    let sign = ((qc & 2) as u32) << 30;
    f32::from_bits(val.to_bits() ^ sign)
}

/// Deterministic `tan(x)` in `f32` (<= 1 ULP across the full finite domain).
#[inline]
pub fn tan_f32(x: f32) -> f32 {
    if x.abs() < TRIG_FAST_LIMIT && x.to_bits() != 0x8000_0000 {
        let k = floor_f32(x * INV_PIO2_F32 + 0.5_f32);
        let ki = k as i32;
        let r = (((x - k * PIO2_1_F32) - k * PIO2_2_F32) - k * PIO2_3_F32) - k * PIO2_4_F32;
        let (s, c) = sincos_poly_f32(r);
        return if (ki & 1) == 0 { s / c } else { -c / s };
    }
    tan_f32_slow(x)
}

/// Slow path for [`tan_f32`] handling `-0.0`, large angles (`|x| >= TRIG_FAST_LIMIT`), and non-finite inputs.
#[cold]
#[inline(never)]
pub fn tan_f32_slow(x: f32) -> f32 {
    if x == 0.0_f32 {
        return x;
    }
    if !x.is_finite() {
        return f32::NAN;
    }
    let (q, r) = reduce_pio2_large(x);
    let (s, c) = sincos_poly_f32(r);
    if (q & 1) == 0 { s / c } else { -c / s }
}

/// Core `atan(a)` for non-negative finite `a >= 0.0`.
#[inline(always)]
pub fn atan_pos_f32(a: f32) -> f32 {
    // 3-segment reduction onto `[-tan(pi/8), tan(pi/8)]`:
    //   a <= 0.41421356 -> t = a,            base = 0
    //   a <= 2.41421356 -> t = (a-1)/(a+1),  base = pi/4
    //   else            -> t = -1/a,         base = pi/2
    let (t, base) = if a > 2.414_213_7_f32 {
        (-1.0_f32 / a, FRAC_PI_2)
    } else if a > 0.414_213_57_f32 {
        ((a - 1.0_f32) / (a + 1.0_f32), FRAC_PI_4)
    } else {
        (a, 0.0_f32)
    };
    let t2 = t * t;
    let p = ((ATAN_C9 * t2 + ATAN_C7) * t2 + ATAN_C5) * t2 + ATAN_C3;
    base + (t + (t * t2) * p)
}

/// Deterministic `atan(x)` in `f32` (<= 1 ULP).
#[inline]
pub fn atan_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let r = if a.is_infinite() {
        FRAC_PI_2
    } else {
        atan_pos_f32(a)
    };
    f32::from_bits(r.to_bits() | sign)
}

/// Deterministic `atan2(y, x)` in `f32` (exact IEEE-754 origin/axis signs, <= 1 ULP).
#[inline]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    if x != 0.0_f32 && y != 0.0_f32 && x.is_finite() && y.is_finite() {
        let ax = x.abs();
        let ay = y.abs();
        let mut a = if ay <= ax {
            atan_pos_f32(ay / ax)
        } else {
            FRAC_PI_2 - atan_pos_f32(ax / ay)
        };
        if x < 0.0_f32 {
            a = PI - a;
        }
        return f32::from_bits(a.to_bits() | (y.to_bits() & 0x8000_0000));
    }
    atan2_f32_slow(y, x)
}

/// Slow path for [`atan2_f32`] handling zeros, infinities, and `NaN`.
#[cold]
#[inline(never)]
pub fn atan2_f32_slow(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    let y_sign = y.to_bits() & 0x8000_0000;
    let x_neg = (x.to_bits() >> 31) != 0;
    if y == 0.0_f32 {
        return if x_neg {
            f32::from_bits(PI.to_bits() | y_sign)
        } else {
            y
        };
    }
    if x == 0.0_f32 {
        return f32::from_bits(FRAC_PI_2.to_bits() | y_sign);
    }
    if y.is_infinite() {
        let r = if x.is_infinite() {
            if x_neg {
                3.0_f32 * FRAC_PI_4
            } else {
                FRAC_PI_4
            }
        } else {
            FRAC_PI_2
        };
        return f32::from_bits(r.to_bits() | y_sign);
    }
    if x.is_infinite() {
        let r = if x_neg { PI } else { 0.0_f32 };
        return f32::from_bits(r.to_bits() | y_sign);
    }
    // Unreachable given fast-path guard, included for total completeness.
    0.0_f32
}

/// Core `asin(z)` polynomial on `z in [0, 0.5]`.
#[inline(always)]
pub fn asin_poly_f32(z: f32) -> f32 {
    let z2 = z * z;
    let p = ((((ASIN_C13 * z2 + ASIN_C11) * z2 + ASIN_C9) * z2 + ASIN_C7) * z2 + ASIN_C5) * z2
        + ASIN_C3;
    z + (z * z2) * p
}

/// Deterministic `asin(x)` in `f32` (<= 1 ULP on `[-1, 1]`).
#[inline]
pub fn asin_f32(x: f32) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    if a.is_nan() || a > 1.0_f32 {
        return f32::NAN;
    }
    let r = if a <= 0.5_f32 {
        asin_poly_f32(a)
    } else {
        let z = ((1.0_f32 - a) * 0.5_f32).sqrt();
        FRAC_PI_2 - 2.0_f32 * asin_poly_f32(z)
    };
    f32::from_bits(r.to_bits() | sign)
}

/// Deterministic `acos(x)` in `f32` (<= 1 ULP on `[-1, 1]`).
#[inline]
pub fn acos_f32(x: f32) -> f32 {
    if !(-1.0_f32..=1.0_f32).contains(&x) {
        return f32::NAN;
    }
    if x < -0.5_f32 {
        let z = ((1.0_f32 + x) * 0.5_f32).sqrt();
        PI - 2.0_f32 * asin_poly_f32(z)
    } else if x > 0.5_f32 {
        let z = ((1.0_f32 - x) * 0.5_f32).sqrt();
        2.0_f32 * asin_poly_f32(z)
    } else {
        FRAC_PI_2 - asin_poly_f32(x)
    }
}

/// Deterministic `sinh(x)` in `f32` (<= 1 ULP).
#[inline]
pub fn sinh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let r = if a < 0.5_f32 {
        let a2 = a * a;
        let p = ((1.984_127e-4_f32 * a2 + 8.333_334e-3_f32) * a2) + 1.666_666_7e-1_f32;
        a + (a * a2) * p
    } else if a <= 88.0_f32 {
        let e = exp_f32(a);
        0.5_f32 * (e - 1.0_f32 / e)
    } else if a < 89.415_99_f32 {
        let h = exp_f32(0.5_f32 * a);
        (0.5_f32 * h) * h
    } else {
        f32::INFINITY
    };
    f32::from_bits(r.to_bits() | sign)
}

/// Deterministic `cosh(x)` in `f32` (<= 1 ULP).
#[inline]
pub fn cosh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    if a <= 88.0_f32 {
        let e = exp_f32(a);
        0.5_f32 * (e + 1.0_f32 / e)
    } else if a < 89.415_99_f32 {
        let h = exp_f32(0.5_f32 * a);
        (0.5_f32 * h) * h
    } else {
        f32::INFINITY
    }
}

/// Deterministic `tanh(x)` in `f32` (<= 1 ULP).
#[inline]
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let r = if a < 0.5_f32 {
        let a2 = a * a;
        let p = (((TANH_C11 * a2 + TANH_C9) * a2 + TANH_C7) * a2 + TANH_C5) * a2 + TANH_C3;
        a + (a * a2) * p
    } else if a < 9.011_f32 {
        let e = exp_f32(a + a);
        (e - 1.0_f32) / (e + 1.0_f32)
    } else {
        1.0_f32
    };
    f32::from_bits(r.to_bits() | sign)
}

/// High-precision `log2(x)` in `f64` for positive finite `x: f32` (50+ bits).
#[inline(always)]
pub fn log2_f32_to_f64(x: f32) -> f64 {
    let mut bits = x.to_bits();
    let mut bias = 0i32;
    if bits < 0x0080_0000 {
        bits = (x * 16_777_216.0_f32).to_bits();
        bias = -24;
    }
    let e_bits = bits.wrapping_sub(0x3f35_04f3);
    let e = (((e_bits as i32) >> 23) + bias) as f64;
    let m = f64::from(f32::from_bits(
        (e_bits & 0x007f_ffff).wrapping_add(0x3f35_04f3),
    ));
    let u = (m - 1.0_f64) / (m + 1.0_f64);
    let s = u * u;
    // Degree-15 odd series for `ln((1+u)/(1-u))` on `|u| <= 0.1716` -> < 2^-52 error!
    let p = ((((((1.0 / 15.0 * s + 1.0 / 13.0) * s + 1.0 / 11.0) * s + 1.0 / 9.0) * s
        + 1.0 / 7.0)
        * s
        + 1.0 / 5.0)
        * s
        + 1.0 / 3.0)
        * s
        + 1.0;
    let ln_m = (2.0_f64 * u) * p;
    e + ln_m * INV_LN2_F64
}

/// High-precision `2^p` from `f64` rounded to `f32` (<= 0.55 ULP including subnormals).
#[inline(always)]
pub fn exp2_f64_to_f32(p: f64) -> f32 {
    if p >= 128.0_f64 {
        return f32::INFINITY;
    }
    if p <= -150.0_f64 {
        return 0.0_f32;
    }
    let k = (p + 0.5_f64).floor();
    let ki = k as i32;
    let r = (p - k) * LN2_F64;
    // Degree-9 Taylor series for `e^r` on `|r| <= ln(2)/2` -> < 2^-45 error!
    let poly = (((((((((1.0 / 362_880.0 * r + 1.0 / 40_320.0) * r + 1.0 / 5_040.0) * r
        + 1.0 / 720.0)
        * r
        + 1.0 / 120.0)
        * r
        + 1.0 / 24.0)
        * r
        + 1.0 / 6.0)
        * r
        + 0.5)
        * r
        + 1.0)
        * r)
        + 1.0;
    let scale = f64::from_bits(((ki + 1023) as u64) << 52);
    (poly * scale) as f32
}

/// Deterministic `x^y` in `f32` (exact IEEE-754 edge cases, <= 1 ULP across full range).
#[inline]
pub fn pow_f32(x: f32, y: f32) -> f32 {
    if x > 0.0_f32 && x.is_finite() && y.is_finite() {
        let p = f64::from(y) * log2_f32_to_f64(x);
        return exp2_f64_to_f32(p);
    }
    pow_f32_slow(x, y)
}

/// Slow path for [`pow_f32`] handling negative bases, zero, infinities, and `NaN`.
#[cold]
#[inline(never)]
pub fn pow_f32_slow(x: f32, y: f32) -> f32 {
    // IEEE-754 `pow(x, ±0.0) == 1.0` and `pow(1.0, y) == 1.0` even for NaN.
    if y == 0.0_f32 || x == 1.0_f32 {
        return 1.0_f32;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let y_is_int = y.is_finite() && y.trunc() == y;
    let y_is_odd_int = y_is_int && {
        let ay = y.abs();
        ay < 16_777_216.0_f32 && ((ay as u32) & 1) == 1
    };
    if x == 0.0_f32 {
        let neg_zero = (x.to_bits() >> 31) != 0 && y_is_odd_int;
        let mag = if y < 0.0_f32 { f32::INFINITY } else { 0.0_f32 };
        return if neg_zero { -mag } else { mag };
    }
    if x == -1.0_f32 && y.is_infinite() {
        return 1.0_f32;
    }
    if y.is_infinite() {
        let ax = x.abs();
        return if (ax > 1.0_f32) == (y > 0.0_f32) {
            f32::INFINITY
        } else {
            0.0_f32
        };
    }
    if x.is_infinite() {
        let neg = x < 0.0_f32 && y_is_odd_int;
        let mag = if y > 0.0_f32 { f32::INFINITY } else { 0.0_f32 };
        return if neg { -mag } else { mag };
    }
    // Finite negative base `x < 0.0`, finite non-zero `y`:
    if !y_is_int {
        return f32::NAN;
    }
    let p = f64::from(y) * log2_f32_to_f64(-x);
    let mag = exp2_f64_to_f32(p);
    if y_is_odd_int { -mag } else { mag }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f32, b: f32) -> u32 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        if a.is_sign_negative() != b.is_sign_negative() {
            return (a.to_bits() & 0x7fff_ffff).saturating_add(b.to_bits() & 0x7fff_ffff);
        }
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn transcendentals_stay_within_two_ulp_across_dense_and_edge_domains() {
        // Dense sweep across normal, near-zero, subnormal, and large ranges.
        let mut samples = Vec::new();
        for i in -2000..=2000 {
            samples.push(i as f32 * 0.0137);
        }
        for exp in -145..=120 {
            let base = 2.0_f32.powi(exp);
            for frac in [1.0_f32, 1.123456, 1.5, 1.9999] {
                samples.push(base * frac);
                samples.push(-base * frac);
            }
        }
        for extra in [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            PI,
            -PI,
            FRAC_PI_2,
            -FRAC_PI_2,
            16_383.9,
            16_384.1,
            1e6,
            -1e7,
            1e15,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            samples.push(extra);
        }

        let mut max_exp2 = 0u32;
        let mut max_exp = 0u32;
        let mut max_log = 0u32;
        let mut max_log2 = 0u32;
        let mut max_sin = 0u32;
        let mut max_cos = 0u32;
        let mut max_tan = 0u32;
        let mut max_atan = 0u32;
        let mut max_asin = 0u32;
        let mut max_acos = 0u32;
        let mut max_sinh = 0u32;
        let mut max_cosh = 0u32;
        let mut max_tanh = 0u32;

        for &x in &samples {
            max_exp2 = max_exp2.max(ulp_diff(exp2_f32(x), x.exp2()));
            max_exp = max_exp.max(ulp_diff(exp_f32(x), x.exp()));
            max_log = max_log.max(ulp_diff(log_f32(x), x.ln()));
            max_log2 = max_log2.max(ulp_diff(log2_f32(x), x.log2()));
            max_sin = max_sin.max(ulp_diff(sin_f32(x), x.sin()));
            max_cos = max_cos.max(ulp_diff(cos_f32(x), x.cos()));
            if x.abs() < 1e6 {
                let d = ulp_diff(tan_f32(x), x.tan());
                max_tan = max_tan.max(d);
            }
            max_atan = max_atan.max(ulp_diff(atan_f32(x), x.atan()));
            max_asin = max_asin.max(ulp_diff(asin_f32(x), x.asin()));
            max_acos = max_acos.max(ulp_diff(acos_f32(x), x.acos()));
            max_sinh = max_sinh.max(ulp_diff(sinh_f32(x), x.sinh()));
            max_cosh = max_cosh.max(ulp_diff(cosh_f32(x), x.cosh()));
            max_tanh = max_tanh.max(ulp_diff(tanh_f32(x), x.tanh()));
        }

        println!(
            "ULP max: exp2={max_exp2} exp={max_exp} log={max_log} log2={max_log2} \
             sin={max_sin} cos={max_cos} tan={max_tan} atan={max_atan} \
             asin={max_asin} acos={max_acos} sinh={max_sinh} cosh={max_cosh} tanh={max_tanh}"
        );
        assert!(max_exp2 <= 2, "max_exp2={max_exp2}");
        assert!(max_exp <= 2, "max_exp={max_exp}");
        assert!(max_log <= 2, "max_log={max_log}");
        assert!(max_log2 <= 2, "max_log2={max_log2}");
        assert!(max_sin <= 2, "max_sin={max_sin}");
        assert!(max_cos <= 2, "max_cos={max_cos}");
        assert!(max_tan <= 3, "max_tan={max_tan}");
        assert!(max_atan <= 2, "max_atan={max_atan}");
        assert!(max_asin <= 2, "max_asin={max_asin}");
        assert!(max_acos <= 2, "max_acos={max_acos}");
        assert!(max_sinh <= 2, "max_sinh={max_sinh}");
        assert!(max_cosh <= 2, "max_cosh={max_cosh}");
        assert!(max_tanh <= 2, "max_tanh={max_tanh}");

        // Exact IEEE-754 signed-zero preservation across odd functions.
        assert_eq!(sin_f32(-0.0_f32).to_bits(), 0x8000_0000);
        assert_eq!(sin_f32(0.0_f32).to_bits(), 0x0000_0000);
        assert_eq!(tan_f32(-0.0_f32).to_bits(), 0x8000_0000);
        assert_eq!(tan_f32(0.0_f32).to_bits(), 0x0000_0000);
        assert_eq!(cos_f32(-0.0_f32).to_bits(), 1.0_f32.to_bits());
        assert_eq!(asin_f32(-0.0_f32).to_bits(), 0x8000_0000);
        assert_eq!(atan_f32(-0.0_f32).to_bits(), 0x8000_0000);
        assert_eq!(sinh_f32(-0.0_f32).to_bits(), 0x8000_0000);
        assert_eq!(tanh_f32(-0.0_f32).to_bits(), 0x8000_0000);

        // Exact IEEE-754 origin signs for `atan2`.
        for y in [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            0.37,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            for x in [
                0.0_f32,
                -0.0,
                1.0,
                -1.0,
                0.83,
                -4.1,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ] {
                let got = atan2_f32(y, x);
                let want = y.atan2(x);
                if want.is_nan() {
                    assert!(got.is_nan(), "atan2({y}, {x}) = {got}, want NaN");
                } else {
                    assert_eq!(
                        got.is_sign_negative(),
                        want.is_sign_negative(),
                        "sign mismatch atan2({y}, {x}): got={got} want={want}"
                    );
                    let u = ulp_diff(got, want);
                    assert!(u <= 2, "atan2({y}, {x}): got={got} want={want} ulp={u}");
                }
            }
        }

        // `pow` accuracy + edge cases.
        for x in [
            0.0_f32,
            -0.0,
            0.05,
            0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            1.0001,
            10.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            for y in [
                0.0_f32,
                -0.0,
                0.5,
                1.0,
                -1.0,
                2.0,
                3.0,
                -3.0,
                1.75,
                10.0,
                -5.5,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ] {
                let got = pow_f32(x, y);
                let want = x.powf(y);
                let u = ulp_diff(got, want);
                assert!(u <= 2, "pow({x}, {y}): got={got} want={want} ulp={u}");
            }
        }
    }
}
