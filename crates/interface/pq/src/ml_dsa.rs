//! Zero-dependency pure-Rust NIST FIPS 204 (`ML-DSA-65`, Module-Lattice
//! Digital Signature Algorithm, Category 3) implementation.
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`), deterministic pure-external
//! interface with domain context, validated bit-for-bit against official NIST
//! FIPS 204 ACVP Known-Answer Test vectors.

use super::keccak::{Shake, shake256_into};

const Q: i32 = 8_380_417;
const Q64: i64 = 8_380_417;
/// `Q^(-1) mod 2^32 = 58_728_449` for signed Montgomery reduction (`R = 2^32`).
const QINV: i32 = 58_728_449;
const _: () = assert!((Q as u32).wrapping_mul(QINV as u32) == 1);
const N: usize = 256;
const D: usize = 13;
const K: usize = 6;
const L: usize = 5;
const ETA: i32 = 4;
const TAU: usize = 49;
const BETA: i32 = (TAU as i32) * ETA; // 196
const GAMMA1: i32 = 1 << 19; // 524_288
const GAMMA2: i32 = (Q - 1) / 32; // 261_888
const OMEGA: usize = 55;
const C_TILDE_BYTES: usize = 48; // 2 * lambda / 8 = 192 / 4

/// `ML-DSA-65` deterministic key-generation seed length in bytes (FIPS 204 Table 2).
pub const SEED_BYTES: usize = 32;
/// `ML-DSA-65` public key length in bytes (FIPS 204 Table 2).
pub const PK_BYTES: usize = 1952;
/// `ML-DSA-65` expanded secret key length in bytes (FIPS 204 Table 2).
pub const SK_BYTES: usize = 4032;
/// `ML-DSA-65` signature length in bytes (FIPS 204 Table 2).
pub const SIG_BYTES: usize = 3309;

type Poly = [i32; N];

const fn bitrev8(mut x: u32) -> u32 {
    let mut r = 0u32;
    let mut i = 0;
    while i < 8 {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

const fn pow_mod(mut base: i64, mut exp: u32) -> i32 {
    let mut acc = 1i64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base) % Q64;
        }
        base = (base * base) % Q64;
        exp >>= 1;
    }
    acc as i32
}

const fn center_q_const(x: i64) -> i32 {
    let mut r = x % Q64;
    if r < 0 {
        r += Q64;
    }
    if r > (Q64 - 1) / 2 {
        (r - Q64) as i32
    } else {
        r as i32
    }
}

/// `2^32 mod Q` for Montgomery table conversion.
const R_MOD_Q: i64 = (1i64 << 32) % Q64;
/// `2^64 mod Q` for final `inv_ntt_from_mont` scaling.
const R2_MOD_Q: i64 = (R_MOD_Q * R_MOD_Q) % Q64;

/// Exact FIPS 204 Appendix B `zetas[k] = 1753^(BitRev8(k)) mod q`, scaled by
/// Montgomery radix `R = 2^32` and centered in `[-(Q-1)/2, (Q-1)/2]`.
const ZETAS_MONT: [i32; 256] = {
    let mut t = [0i32; 256];
    let mut k = 1usize;
    while k < 256 {
        let z = pow_mod(1753, bitrev8(k as u32)) as i64;
        t[k] = center_q_const((z * R_MOD_Q) % Q64);
        k += 1;
    }
    t
};

/// `256^(-1) mod Q = 8347681` (FIPS 204 Algorithm 42).
const INV_N: i64 = 8_347_681;
/// `256^(-1) * R^2 mod± Q`, canceling the `R^(-1)` factor from Montgomery pointwise multiply.
const F_MONT: i32 = center_q_const((INV_N * R2_MOD_Q) % Q64);

/// Branchless signed Montgomery reduction: for `|a| < 2^31 * Q`, returns
/// `r in (-Q, Q)` with `r == a * 2^(-32) (mod Q)`.
#[inline(always)]
fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - i64::from(t) * Q64) >> 32) as i32
}

/// Branchless signed Barrett-style reduction for `a in [-2^31, 2^31 - 2^22 - 1]`,
/// returning `r in [-6_291_200, 6_291_200] ⊂ (-Q, Q)` with `r == a (mod Q)`.
#[inline(always)]
fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t * Q
}

/// Branchless conditional add of `Q` for `a in (-Q, Q)`, returning `[0, Q)`.
#[inline(always)]
fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}

/// Branchless canonical reduction into `[0, Q)` for `a in [-2^31, 2^31 - 2^22 - 1]`.
#[inline(always)]
fn freeze(a: i32) -> i32 {
    caddq(reduce32(a))
}

/// Branchless centered representative in `[-(Q-1)/2, (Q-1)/2]`.
#[inline(always)]
fn center_q(x: i32) -> i32 {
    let r = freeze(x);
    r - ((((Q - 1) / 2 - r) >> 31) & Q)
}

/// Branchless absolute value for non-`i32::MIN` integers.
#[inline(always)]
fn ct_abs_i32(x: i32) -> i32 {
    let mask = x >> 31;
    (x ^ mask).wrapping_sub(mask)
}

/// FIPS 204 Algorithm 41: constant-time forward NTT in `Z_q[X]/(X^256 + 1)`.
///
/// For inputs with `|a[j]| < Q`, outputs satisfy `|w[j]| < 9 * Q`.
fn ntt(a: &Poly) -> Poly {
    let mut w = *a;
    let mut k = 0usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < N {
            k += 1;
            let zeta = i64::from(ZETAS_MONT[k]);
            for j in start..(start + len) {
                let t = montgomery_reduce(zeta * i64::from(w[j + len]));
                let u = w[j];
                w[j + len] = u - t;
                w[j] = u + t;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
    w
}

/// FIPS 204 Algorithm 42: constant-time inverse NTT canceling one Montgomery
/// factor `R^(-1)` (from `poly_mul_ntt_mont`), returning residues in `(-Q, Q)`.
fn inv_ntt_from_mont(a: &Poly) -> Poly {
    let mut w = [0i32; N];
    for i in 0..N {
        w[i] = reduce32(a[i]);
    }
    let mut k = 256usize;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            k -= 1;
            let neg_zeta = i64::from(-ZETAS_MONT[k]);
            for j in start..(start + len) {
                let t = w[j];
                let u = w[j + len];
                w[j] = t + u;
                w[j + len] = montgomery_reduce(neg_zeta * i64::from(t - u));
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    let f = i64::from(F_MONT);
    for c in &mut w {
        *c = montgomery_reduce(f * i64::from(*c));
    }
    w
}

#[inline]
fn poly_add(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0i32; N];
    for i in 0..N {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline]
fn poly_sub(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0i32; N];
    for i in 0..N {
        out[i] = a[i] - b[i];
    }
    out
}

/// Pointwise NTT multiplication returning `a[i] * b[i] * R^(-1) mod Q` in `(-Q, Q)`.
#[inline]
fn poly_mul_ntt_mont(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0i32; N];
    for i in 0..N {
        out[i] = montgomery_reduce(i64::from(a[i]) * i64::from(b[i]));
    }
    out
}

/// Constant-time norm check: returns non-zero iff any coefficient satisfies
/// `|center_q(c)| >= bound` (with `0 < bound < Q/2`). Scans all coefficients.
fn poly_check_norm_ct(a: &Poly, bound: i32) -> u32 {
    let mut bad = 0u32;
    for &c in a {
        let v = ct_abs_i32(center_q(c));
        bad |= ((bound - 1 - v) >> 31) as u32;
    }
    bad
}

/// FIPS 204 Algorithm 35: branchless constant-time `Power2Round` (`D = 13`).
#[inline(always)]
fn power2round(r: i32) -> (i32, i32) {
    let rp = freeze(r);
    let r1 = (rp + (1 << (D - 1)) - 1) >> D;
    let r0 = rp - (r1 << D);
    (r1, r0)
}

/// FIPS 204 Algorithm 36: branchless constant-time `Decompose` for `GAMMA2 = (Q - 1) / 32`.
#[inline(always)]
fn decompose(r: i32) -> (i32, i32) {
    let a = freeze(r);
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 1025 + (1 << 21)) >> 22;
    a1 &= 15;
    let mut a0 = a - a1 * 2 * GAMMA2;
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a1, a0)
}

/// FIPS 204 Algorithm 37: `HighBits`.
#[inline(always)]
fn high_bits(r: i32) -> i32 {
    decompose(r).0
}

/// FIPS 204 Algorithm 38: `LowBits`.
#[inline(always)]
fn low_bits(r: i32) -> i32 {
    decompose(r).1
}

/// FIPS 204 Algorithm 39: `MakeHint` (branchless).
#[inline(always)]
fn make_hint(z: i32, r: i32) -> bool {
    let r1 = high_bits(r);
    let v1 = high_bits(r + z);
    r1 != v1
}

/// FIPS 204 Algorithm 40: `UseHint` (public verification path).
#[inline(always)]
fn use_hint(h: bool, r: i32) -> i32 {
    let (r1, r0) = decompose(r);
    if !h {
        return r1;
    }
    if r0 > 0 { (r1 + 1) & 15 } else { (r1 - 1) & 15 }
}

/// FIPS 204 Algorithm 30: `RejNTTPoly`.
fn rej_ntt_poly(rho: &[u8; 32], s: u8, r: u8) -> Poly {
    let mut xof = Shake::shake128();
    xof.update(rho);
    xof.update(&[s, r]);
    let mut a = [0i32; N];
    let mut j = 0usize;
    let mut buf = [0u8; 3];
    while j < N {
        xof.squeeze(&mut buf);
        let b2 = buf[2] & 0x7F;
        let val = i32::from(buf[0]) | (i32::from(buf[1]) << 8) | (i32::from(b2) << 16);
        if val < Q {
            a[j] = val;
            j += 1;
        }
    }
    a
}

/// FIPS 204 Algorithm 32: `ExpandA`.
fn expand_a(rho: &[u8; 32]) -> [[Poly; L]; K] {
    let mut mat = [[[0i32; N]; L]; K];
    for (r, row) in mat.iter_mut().enumerate() {
        for (s, entry) in row.iter_mut().enumerate() {
            *entry = rej_ntt_poly(rho, s as u8, r as u8);
        }
    }
    mat
}

/// FIPS 204 Algorithm 31: `RejBoundedPoly` for `eta = 4`.
fn rej_bounded_poly(rho_prime: &[u8; 64], nonce: u16) -> Poly {
    let mut xof = Shake::shake256();
    xof.update(rho_prime);
    xof.update(&nonce.to_le_bytes());
    let mut a = [0i32; N];
    let mut j = 0usize;
    while j < N {
        let z = xof.squeeze_byte();
        let z0 = i32::from(z & 0x0F);
        let z1 = i32::from(z >> 4);
        if z0 < 9 {
            a[j] = ETA - z0;
            j += 1;
        }
        if z1 < 9 && j < N {
            a[j] = ETA - z1;
            j += 1;
        }
    }
    a
}

/// FIPS 204 Algorithm 33: `ExpandS`.
fn expand_s(rho_prime: &[u8; 64]) -> ([Poly; L], [Poly; K]) {
    let mut s1 = [[0i32; N]; L];
    let mut s2 = [[0i32; N]; K];
    for (r, p) in s1.iter_mut().enumerate() {
        *p = rej_bounded_poly(rho_prime, r as u16);
    }
    for (r, p) in s2.iter_mut().enumerate() {
        *p = rej_bounded_poly(rho_prime, (r + L) as u16);
    }
    (s1, s2)
}

/// FIPS 204 Algorithm 34: `ExpandMask` (`GAMMA1 = 2^19`, 20-bit coefficients).
fn expand_mask(rho_pp: &[u8; 64], kappa: u16) -> [Poly; L] {
    let mut y = [[0i32; N]; L];
    let mut bytes = [0u8; 640];
    for (r, poly) in y.iter_mut().enumerate() {
        let nonce = kappa.wrapping_add(r as u16);
        shake256_into(&[rho_pp, &nonce.to_le_bytes()], &mut bytes);
        *poly = bit_unpack_gamma1(&bytes);
    }
    super::zeroize_bytes(&mut bytes);
    y
}

/// FIPS 204 Algorithm 29: `SampleInBall`.
fn sample_in_ball(c_tilde: &[u8; C_TILDE_BYTES]) -> Poly {
    let mut xof = Shake::shake256();
    xof.update(c_tilde);
    let mut sign_bytes = [0u8; 8];
    xof.squeeze(&mut sign_bytes);
    let mut signs = u64::from_le_bytes(sign_bytes);
    let mut c = [0i32; N];
    for i in (N - TAU)..N {
        let j = loop {
            let b = usize::from(xof.squeeze_byte());
            if b <= i {
                break b;
            }
        };
        c[i] = c[j];
        c[j] = if (signs & 1) == 1 { -1 } else { 1 };
        signs >>= 1;
    }
    c
}

// --- Bit-packing primitives (FIPS 204 Algorithms 16–27) ---

/// Packs `t1` (10 bits per coeff -> 320 bytes).
fn pack_t1(p: &Poly, out: &mut [u8]) {
    for i in 0..(N / 4) {
        let a = p[4 * i] as u32;
        let b = p[4 * i + 1] as u32;
        let c = p[4 * i + 2] as u32;
        let d = p[4 * i + 3] as u32;
        out[5 * i] = (a & 0xFF) as u8;
        out[5 * i + 1] = (((a >> 8) & 0x03) | ((b & 0x3F) << 2)) as u8;
        out[5 * i + 2] = (((b >> 6) & 0x0F) | ((c & 0x0F) << 4)) as u8;
        out[5 * i + 3] = (((c >> 4) & 0x3F) | ((d & 0x03) << 6)) as u8;
        out[5 * i + 4] = ((d >> 2) & 0xFF) as u8;
    }
}

fn unpack_t1(bytes: &[u8]) -> Poly {
    let mut p = [0i32; N];
    for i in 0..(N / 4) {
        let b0 = u32::from(bytes[5 * i]);
        let b1 = u32::from(bytes[5 * i + 1]);
        let b2 = u32::from(bytes[5 * i + 2]);
        let b3 = u32::from(bytes[5 * i + 3]);
        let b4 = u32::from(bytes[5 * i + 4]);
        p[4 * i] = (b0 | ((b1 & 0x03) << 8)) as i32;
        p[4 * i + 1] = ((b1 >> 2) | ((b2 & 0x0F) << 6)) as i32;
        p[4 * i + 2] = ((b2 >> 4) | ((b3 & 0x3F) << 4)) as i32;
        p[4 * i + 3] = ((b3 >> 6) | (b4 << 2)) as i32;
    }
    p
}

/// Packs `t0` (`2^(D-1) - w`, 13 bits per coeff -> 416 bytes).
fn pack_t0(p: &Poly, out: &mut [u8]) {
    const BASE: i32 = 1 << (D - 1); // 4096
    for i in 0..(N / 8) {
        let mut t = [0u32; 8];
        for j in 0..8 {
            t[j] = (BASE - p[8 * i + j]) as u32;
        }
        let o = &mut out[13 * i..13 * i + 13];
        o[0] = (t[0] & 0xFF) as u8;
        o[1] = ((t[0] >> 8) | (t[1] << 5)) as u8;
        o[2] = ((t[1] >> 3) & 0xFF) as u8;
        o[3] = ((t[1] >> 11) | (t[2] << 2)) as u8;
        o[4] = ((t[2] >> 6) | (t[3] << 7)) as u8;
        o[5] = ((t[3] >> 1) & 0xFF) as u8;
        o[6] = ((t[3] >> 9) | (t[4] << 4)) as u8;
        o[7] = ((t[4] >> 4) & 0xFF) as u8;
        o[8] = ((t[4] >> 12) | (t[5] << 1)) as u8;
        o[9] = ((t[5] >> 7) | (t[6] << 6)) as u8;
        o[10] = ((t[6] >> 2) & 0xFF) as u8;
        o[11] = ((t[6] >> 10) | (t[7] << 3)) as u8;
        o[12] = ((t[7] >> 5) & 0xFF) as u8;
    }
}

fn unpack_t0(bytes: &[u8]) -> Poly {
    const BASE: i32 = 1 << (D - 1);
    let mut p = [0i32; N];
    for i in 0..(N / 8) {
        let b = &bytes[13 * i..13 * i + 13];
        let u = |idx: usize| u32::from(b[idx]);
        let vals = [
            u(0) | ((u(1) & 0x1F) << 8),
            (u(1) >> 5) | (u(2) << 3) | ((u(3) & 0x03) << 11),
            (u(3) >> 2) | ((u(4) & 0x7F) << 6),
            (u(4) >> 7) | (u(5) << 1) | ((u(6) & 0x0F) << 9),
            (u(6) >> 4) | (u(7) << 4) | ((u(8) & 0x01) << 12),
            (u(8) >> 1) | ((u(9) & 0x3F) << 7),
            (u(9) >> 6) | (u(10) << 2) | ((u(11) & 0x07) << 10),
            (u(11) >> 3) | (u(12) << 5),
        ];
        for j in 0..8 {
            p[8 * i + j] = BASE - (vals[j] as i32);
        }
    }
    p
}

/// Packs `s1`/`s2` (`ETA - w`, 4 bits per coeff -> 128 bytes).
fn pack_eta(p: &Poly, out: &mut [u8]) {
    for i in 0..(N / 2) {
        let a = (ETA - p[2 * i]) as u8;
        let b = (ETA - p[2 * i + 1]) as u8;
        out[i] = (a & 0x0F) | ((b & 0x0F) << 4);
    }
}

fn unpack_eta_checked(bytes: &[u8]) -> Result<Poly, String> {
    let max_nibble = (2 * ETA) as u8;
    let mut p = [0i32; N];
    for i in 0..(N / 2) {
        let lo = bytes[i] & 0x0F;
        let hi = bytes[i] >> 4;
        if lo > max_nibble || hi > max_nibble {
            super::wipe_i32(&mut p);
            return Err("ML-DSA-65 secret key contains out-of-range s1/s2 coefficient".into());
        }
        p[2 * i] = ETA - i32::from(lo);
        p[2 * i + 1] = ETA - i32::from(hi);
    }
    Ok(p)
}

/// Packs `w1` (4 bits per coeff -> 128 bytes).
fn pack_w1(w1: &[Poly; K]) -> [u8; K * 128] {
    let mut out = [0u8; K * 128];
    for (idx, p) in w1.iter().enumerate() {
        let slice = &mut out[idx * 128..(idx + 1) * 128];
        for i in 0..(N / 2) {
            slice[i] = ((p[2 * i] as u8) & 0x0F) | (((p[2 * i + 1] as u8) & 0x0F) << 4);
        }
    }
    out
}

/// Packs `z` (`GAMMA1 - w`, 20 bits per coeff -> 640 bytes).
fn bit_pack_gamma1(p: &Poly, out: &mut [u8]) {
    for i in 0..(N / 2) {
        let a = (GAMMA1 - center_q(p[2 * i])) as u32;
        let b = (GAMMA1 - center_q(p[2 * i + 1])) as u32;
        out[5 * i] = (a & 0xFF) as u8;
        out[5 * i + 1] = ((a >> 8) & 0xFF) as u8;
        out[5 * i + 2] = (((a >> 16) & 0x0F) | ((b & 0x0F) << 4)) as u8;
        out[5 * i + 3] = ((b >> 4) & 0xFF) as u8;
        out[5 * i + 4] = ((b >> 12) & 0xFF) as u8;
    }
}

fn bit_unpack_gamma1(bytes: &[u8]) -> Poly {
    let mut p = [0i32; N];
    for i in 0..(N / 2) {
        let b0 = u32::from(bytes[5 * i]);
        let b1 = u32::from(bytes[5 * i + 1]);
        let b2 = u32::from(bytes[5 * i + 2]);
        let b3 = u32::from(bytes[5 * i + 3]);
        let b4 = u32::from(bytes[5 * i + 4]);
        let a = b0 | (b1 << 8) | ((b2 & 0x0F) << 16);
        let b = (b2 >> 4) | (b3 << 4) | (b4 << 12);
        p[2 * i] = GAMMA1 - (a as i32);
        p[2 * i + 1] = GAMMA1 - (b as i32);
    }
    p
}

/// FIPS 204 Algorithm 20: `HintBitPack`.
fn pack_hint(h: &[[bool; N]; K], out: &mut [u8]) {
    out.fill(0);
    let mut index = 0usize;
    for (i, poly) in h.iter().enumerate() {
        for (j, &bit) in poly.iter().enumerate() {
            if bit {
                out[index] = j as u8;
                index += 1;
            }
        }
        out[OMEGA + i] = index as u8;
    }
}

/// FIPS 204 Algorithm 21: `HintBitUnpack` (strictly enforces canonical encoding).
fn unpack_hint(bytes: &[u8]) -> Option<[[bool; N]; K]> {
    if bytes.len() != OMEGA + K {
        return None;
    }
    let mut h = [[false; N]; K];
    let mut index = 0usize;
    for (i, poly) in h.iter_mut().enumerate() {
        let limit = usize::from(bytes[OMEGA + i]);
        if limit < index || limit > OMEGA {
            return None;
        }
        let first = index;
        while index < limit {
            let pos = usize::from(bytes[index]);
            if index > first && pos <= usize::from(bytes[index - 1]) {
                return None;
            }
            poly[pos] = true;
            index += 1;
        }
    }
    for &b in &bytes[index..OMEGA] {
        if b != 0 {
            return None;
        }
    }
    Some(h)
}

fn encode_pk(rho: &[u8; 32], t1: &[Poly; K]) -> [u8; PK_BYTES] {
    let mut pk = [0u8; PK_BYTES];
    pk[..32].copy_from_slice(rho);
    for (i, poly) in t1.iter().enumerate() {
        pack_t1(poly, &mut pk[32 + i * 320..32 + (i + 1) * 320]);
    }
    pk
}

fn decode_pk(pk: &[u8; PK_BYTES]) -> ([u8; 32], [Poly; K]) {
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk[..32]);
    let mut t1 = [[0i32; N]; K];
    for (i, poly) in t1.iter_mut().enumerate() {
        *poly = unpack_t1(&pk[32 + i * 320..32 + (i + 1) * 320]);
    }
    (rho, t1)
}

fn encode_sk(
    rho: &[u8; 32],
    k_key: &[u8; 32],
    tr: &[u8; 64],
    s1: &[Poly; L],
    s2: &[Poly; K],
    t0: &[Poly; K],
) -> [u8; SK_BYTES] {
    let mut sk = [0u8; SK_BYTES];
    sk[0..32].copy_from_slice(rho);
    sk[32..64].copy_from_slice(k_key);
    sk[64..128].copy_from_slice(tr);
    let mut off = 128;
    for p in s1 {
        pack_eta(p, &mut sk[off..off + 128]);
        off += 128;
    }
    for p in s2 {
        pack_eta(p, &mut sk[off..off + 128]);
        off += 128;
    }
    for p in t0 {
        pack_t0(p, &mut sk[off..off + 416]);
        off += 416;
    }
    debug_assert_eq!(off, SK_BYTES);
    sk
}

struct DecodedSk {
    rho: [u8; 32],
    k_key: [u8; 32],
    tr: [u8; 64],
    s1: [Poly; L],
    s2: [Poly; K],
    t0: [Poly; K],
}

impl Drop for DecodedSk {
    fn drop(&mut self) {
        super::zeroize_bytes(&mut self.rho);
        super::zeroize_bytes(&mut self.k_key);
        super::zeroize_bytes(&mut self.tr);
        for p in &mut self.s1 {
            super::wipe_i32(p);
        }
        for p in &mut self.s2 {
            super::wipe_i32(p);
        }
        for p in &mut self.t0 {
            super::wipe_i32(p);
        }
    }
}

fn try_decode_sk(sk: &[u8; SK_BYTES]) -> Result<DecodedSk, String> {
    let mut rho = [0u8; 32];
    let mut k_key = [0u8; 32];
    let mut tr = [0u8; 64];
    rho.copy_from_slice(&sk[0..32]);
    k_key.copy_from_slice(&sk[32..64]);
    tr.copy_from_slice(&sk[64..128]);
    let mut off = 128;
    let mut s1 = [[0i32; N]; L];
    for p in &mut s1 {
        *p = match unpack_eta_checked(&sk[off..off + 128]) {
            Ok(poly) => poly,
            Err(e) => {
                super::zeroize_bytes(&mut k_key);
                for q in &mut s1 {
                    super::wipe_i32(q);
                }
                return Err(e);
            }
        };
        off += 128;
    }
    let mut s2 = [[0i32; N]; K];
    for p in &mut s2 {
        *p = match unpack_eta_checked(&sk[off..off + 128]) {
            Ok(poly) => poly,
            Err(e) => {
                super::zeroize_bytes(&mut k_key);
                for q in &mut s1 {
                    super::wipe_i32(q);
                }
                for q in &mut s2 {
                    super::wipe_i32(q);
                }
                return Err(e);
            }
        };
        off += 128;
    }
    let mut t0 = [[0i32; N]; K];
    for p in &mut t0 {
        *p = unpack_t0(&sk[off..off + 416]);
        off += 416;
    }
    Ok(DecodedSk {
        rho,
        k_key,
        tr,
        s1,
        s2,
        t0,
    })
}

/// Validates that an `ML-DSA-65` secret key and public key are algebraically
/// consistent (`s1`/`s2` within `[-ETA, ETA]`, matching `rho` and `tr`, and
/// `Power2Round(A * s1 + s2) == (t1, t0)`).
pub fn validate_keypair(sk: &[u8; SK_BYTES], pk: &[u8; PK_BYTES]) -> Result<(), String> {
    let dsk = try_decode_sk(sk)?;
    if !super::ct_eq_bytes(&dsk.rho, &pk[..32]) {
        return Err("ML-DSA-65 secret key rho does not match public key".into());
    }
    let mut expected_tr = [0u8; 64];
    shake256_into(&[pk], &mut expected_tr);
    if !super::ct_eq_bytes(&dsk.tr, &expected_tr) {
        return Err("ML-DSA-65 secret key tr hash does not match public key".into());
    }
    let a_hat = expand_a(&dsk.rho);
    let mut s1_hat: [Poly; L] = std::array::from_fn(|i| ntt(&dsk.s1[i]));
    let mut t1_exp = [[0i32; N]; K];
    let mut t0_diff = 0u32;
    for i in 0..K {
        let mut acc = [0i32; N];
        for j in 0..L {
            let prod = poly_mul_ntt_mont(&a_hat[i][j], &s1_hat[j]);
            acc = poly_add(&acc, &prod);
        }
        let mut ti = poly_add(&inv_ntt_from_mont(&acc), &dsk.s2[i]);
        super::wipe_i32(&mut acc);
        for coeff in 0..N {
            let (hi, lo) = power2round(ti[coeff]);
            t1_exp[i][coeff] = hi;
            t0_diff |= (lo ^ dsk.t0[i][coeff]) as u32;
        }
        super::wipe_i32(&mut ti);
    }
    for p in &mut s1_hat {
        super::wipe_i32(p);
    }
    let expected_pk = encode_pk(&dsk.rho, &t1_exp);
    if !super::ct_eq_bytes(&expected_pk, pk) || t0_diff != 0 {
        return Err("ML-DSA-65 secret key does not match public key (A*s1 + s2 != t)".into());
    }
    Ok(())
}

/// FIPS 204 Algorithm 6: `ML-DSA.KeyGen_internal(xi)`.
pub fn keygen_internal(xi: &[u8; 32]) -> ([u8; SK_BYTES], [u8; PK_BYTES]) {
    let mut expanded = [0u8; 128];
    shake256_into(&[xi, &[K as u8, L as u8]], &mut expanded);
    let mut rho = [0u8; 32];
    let mut rho_prime = [0u8; 64];
    let mut k_key = [0u8; 32];
    rho.copy_from_slice(&expanded[0..32]);
    rho_prime.copy_from_slice(&expanded[32..96]);
    k_key.copy_from_slice(&expanded[96..128]);
    super::zeroize_bytes(&mut expanded);

    let a_hat = expand_a(&rho);
    let (mut s1, mut s2) = expand_s(&rho_prime);
    super::zeroize_bytes(&mut rho_prime);
    let mut s1_hat: [Poly; L] = std::array::from_fn(|i| ntt(&s1[i]));

    let mut t1 = [[0i32; N]; K];
    let mut t0 = [[0i32; N]; K];
    for i in 0..K {
        let mut acc = [0i32; N];
        for j in 0..L {
            let prod = poly_mul_ntt_mont(&a_hat[i][j], &s1_hat[j]);
            acc = poly_add(&acc, &prod);
        }
        let mut ti = poly_add(&inv_ntt_from_mont(&acc), &s2[i]);
        super::wipe_i32(&mut acc);
        for coeff in 0..N {
            let (hi, lo) = power2round(ti[coeff]);
            t1[i][coeff] = hi;
            t0[i][coeff] = lo;
        }
        super::wipe_i32(&mut ti);
    }

    let pk = encode_pk(&rho, &t1);
    let mut tr = [0u8; 64];
    shake256_into(&[&pk], &mut tr);
    let sk = encode_sk(&rho, &k_key, &tr, &s1, &s2, &t0);

    super::zeroize_bytes(&mut k_key);
    for p in &mut s1 {
        super::wipe_i32(p);
    }
    for p in &mut s2 {
        super::wipe_i32(p);
    }
    for p in &mut s1_hat {
        super::wipe_i32(p);
    }
    for p in &mut t0 {
        super::wipe_i32(p);
    }
    (sk, pk)
}

/// FIPS 204 Algorithm 7: `ML-DSA.Sign_internal(sk, M', rnd)`.
///
/// # Panics
/// Panics if `sk` contains out-of-range `s1`/`s2` coefficients or exhausts the
/// 16-bit FIPS 204 nonce counter `kappa` without producing a valid signature.
/// Prefer [`sign`] for fallible signing with domain separation.
pub fn sign_internal(sk: &[u8; SK_BYTES], m_prime: &[u8], rnd: &[u8; 32]) -> [u8; SIG_BYTES] {
    try_sign_parts(sk, &[m_prime], rnd).expect("invalid ML-DSA-65 secret key")
}

fn try_sign_parts(
    sk: &[u8; SK_BYTES],
    m_parts: &[&[u8]],
    rnd: &[u8; 32],
) -> Result<[u8; SIG_BYTES], String> {
    let dsk = try_decode_sk(sk)?;
    let mut s1_hat: [Poly; L] = std::array::from_fn(|i| ntt(&dsk.s1[i]));
    let mut s2_hat: [Poly; K] = std::array::from_fn(|i| ntt(&dsk.s2[i]));
    let mut t0_hat: [Poly; K] = std::array::from_fn(|i| ntt(&dsk.t0[i]));
    let a_hat = expand_a(&dsk.rho);

    let mut mu = [0u8; 64];
    {
        let mut xof = Shake::shake256();
        xof.update(&dsk.tr);
        for part in m_parts {
            xof.update(part);
        }
        xof.squeeze(&mut mu);
    }
    let mut rho_pp = [0u8; 64];
    shake256_into(&[&dsk.k_key, rnd, &mu], &mut rho_pp);

    let mut kappa = 0u16;
    let mut result =
        Err("ML-DSA-65 signing exhausted all 16-bit nonces (corrupt secret key)".into());
    loop {
        if u32::from(kappa) + (L as u32) > u32::from(u16::MAX) {
            break;
        }
        let mut y = expand_mask(&rho_pp, kappa);
        kappa += L as u16;

        let mut y_hat: [Poly; L] = std::array::from_fn(|i| ntt(&y[i]));
        let mut w = [[0i32; N]; K];
        let mut w1 = [[0i32; N]; K];
        for i in 0..K {
            let mut acc = [0i32; N];
            for j in 0..L {
                let prod = poly_mul_ntt_mont(&a_hat[i][j], &y_hat[j]);
                acc = poly_add(&acc, &prod);
            }
            w[i] = inv_ntt_from_mont(&acc);
            super::wipe_i32(&mut acc);
            for coeff in 0..N {
                w1[i][coeff] = high_bits(w[i][coeff]);
            }
        }
        for p in &mut y_hat {
            super::wipe_i32(p);
        }

        let w1_packed = pack_w1(&w1);
        let mut c_tilde = [0u8; C_TILDE_BYTES];
        shake256_into(&[&mu, &w1_packed], &mut c_tilde);
        let c = sample_in_ball(&c_tilde);
        let c_hat = ntt(&c);

        // Compute `z = y + c * s1` and check `||z||_inf < GAMMA1 - BETA` across all `L` polynomials.
        let mut z = [[0i32; N]; L];
        let mut z_bad = 0u32;
        for i in 0..L {
            let mut cs1 = inv_ntt_from_mont(&poly_mul_ntt_mont(&c_hat, &s1_hat[i]));
            z[i] = poly_add(&y[i], &cs1);
            super::wipe_i32(&mut cs1);
            z_bad |= poly_check_norm_ct(&z[i], GAMMA1 - BETA);
        }
        for p in &mut y {
            super::wipe_i32(p);
        }
        if z_bad != 0 {
            for p in &mut w {
                super::wipe_i32(p);
            }
            for p in &mut z {
                super::wipe_i32(p);
            }
            continue;
        }

        // Compute `r0 = LowBits(w - c * s2)` and check `||r0||_inf < GAMMA2 - BETA` across all `K` polynomials.
        let mut w_minus_cs2 = [[0i32; N]; K];
        let mut r0_bad = 0u32;
        for i in 0..K {
            let mut cs2 = inv_ntt_from_mont(&poly_mul_ntt_mont(&c_hat, &s2_hat[i]));
            w_minus_cs2[i] = poly_sub(&w[i], &cs2);
            super::wipe_i32(&mut cs2);
            for &coeff in &w_minus_cs2[i] {
                let v = ct_abs_i32(low_bits(coeff));
                r0_bad |= ((GAMMA2 - BETA - 1 - v) >> 31) as u32;
            }
        }
        for p in &mut w {
            super::wipe_i32(p);
        }
        if r0_bad != 0 {
            for p in &mut z {
                super::wipe_i32(p);
            }
            for p in &mut w_minus_cs2 {
                super::wipe_i32(p);
            }
            continue;
        }

        // Compute `ct0 = c * t0` and hints `h = MakeHint(-ct0, w - cs2 + ct0)` across all `K` polynomials.
        let mut h = [[false; N]; K];
        let mut hint_ones = 0usize;
        let mut ct0_bad = 0u32;
        for i in 0..K {
            let mut ct0 = inv_ntt_from_mont(&poly_mul_ntt_mont(&c_hat, &t0_hat[i]));
            ct0_bad |= poly_check_norm_ct(&ct0, GAMMA2);
            let mut r_plus_ct0 = poly_add(&w_minus_cs2[i], &ct0);
            for coeff in 0..N {
                let is_hint = make_hint(-ct0[coeff], r_plus_ct0[coeff]);
                h[i][coeff] = is_hint;
                hint_ones += usize::from(is_hint);
            }
            super::wipe_i32(&mut r_plus_ct0);
            super::wipe_i32(&mut ct0);
        }
        for p in &mut w_minus_cs2 {
            super::wipe_i32(p);
        }
        if ct0_bad != 0 || hint_ones > OMEGA {
            for p in &mut z {
                super::wipe_i32(p);
            }
            continue;
        }

        let mut sig = [0u8; SIG_BYTES];
        sig[..C_TILDE_BYTES].copy_from_slice(&c_tilde);
        let mut off = C_TILDE_BYTES;
        for poly in &z {
            bit_pack_gamma1(poly, &mut sig[off..off + 640]);
            off += 640;
        }
        pack_hint(&h, &mut sig[off..off + OMEGA + K]);
        debug_assert_eq!(off + OMEGA + K, SIG_BYTES);
        for p in &mut z {
            super::wipe_i32(p);
        }
        result = Ok(sig);
        break;
    }

    super::zeroize_bytes(&mut rho_pp);
    super::zeroize_bytes(&mut mu);
    for p in &mut s1_hat {
        super::wipe_i32(p);
    }
    for p in &mut s2_hat {
        super::wipe_i32(p);
    }
    for p in &mut t0_hat {
        super::wipe_i32(p);
    }
    result
}

/// FIPS 204 Algorithm 8: `ML-DSA.Verify_internal(pk, M', sig)`.
pub fn verify_internal(pk: &[u8; PK_BYTES], m_prime: &[u8], sig: &[u8]) -> bool {
    verify_parts(pk, &[m_prime], sig)
}

fn verify_parts(pk: &[u8; PK_BYTES], m_parts: &[&[u8]], sig: &[u8]) -> bool {
    if sig.len() != SIG_BYTES {
        return false;
    }
    let (rho, t1) = decode_pk(pk);
    let mut c_tilde = [0u8; C_TILDE_BYTES];
    c_tilde.copy_from_slice(&sig[..C_TILDE_BYTES]);

    let mut z = [[0i32; N]; L];
    let mut off = C_TILDE_BYTES;
    for poly in &mut z {
        *poly = bit_unpack_gamma1(&sig[off..off + 640]);
        if poly_check_norm_ct(poly, GAMMA1 - BETA) != 0 {
            return false;
        }
        off += 640;
    }
    let Some(h) = unpack_hint(&sig[off..off + OMEGA + K]) else {
        return false;
    };

    let mut tr = [0u8; 64];
    shake256_into(&[pk], &mut tr);
    let mut mu = [0u8; 64];
    {
        let mut xof = Shake::shake256();
        xof.update(&tr);
        for part in m_parts {
            xof.update(part);
        }
        xof.squeeze(&mut mu);
    }

    let c = sample_in_ball(&c_tilde);
    let c_hat = ntt(&c);
    let a_hat = expand_a(&rho);
    let z_hat: [Poly; L] = std::array::from_fn(|i| ntt(&z[i]));

    let mut w1_prime = [[0i32; N]; K];
    for i in 0..K {
        let mut acc = [0i32; N];
        for j in 0..L {
            let prod = poly_mul_ntt_mont(&a_hat[i][j], &z_hat[j]);
            acc = poly_add(&acc, &prod);
        }
        let mut t1_scaled = [0i32; N];
        for coeff in 0..N {
            t1_scaled[coeff] = t1[i][coeff] << D;
        }
        let ct1 = poly_mul_ntt_mont(&c_hat, &ntt(&t1_scaled));
        let w_approx = inv_ntt_from_mont(&poly_sub(&acc, &ct1));
        for coeff in 0..N {
            w1_prime[i][coeff] = use_hint(h[i][coeff], w_approx[coeff]);
        }
    }

    let w1_packed = pack_w1(&w1_prime);
    let mut c_tilde_prime = [0u8; C_TILDE_BYTES];
    shake256_into(&[&mu, &w1_packed], &mut c_tilde_prime);
    super::ct_eq_bytes(&c_tilde_prime, &c_tilde)
}

/// FIPS 204 Algorithm 2 (`ML-DSA.Sign`, pure external interface with domain context `ctx`).
pub fn sign(
    sk: &[u8; SK_BYTES],
    msg: &[u8],
    ctx: &[u8],
    rnd: Option<[u8; 32]>,
) -> Result<[u8; SIG_BYTES], String> {
    if ctx.len() > 255 {
        return Err("ML-DSA context length exceeds 255 bytes".into());
    }
    let header = [0u8, ctx.len() as u8];
    let mut rnd_buf = rnd.unwrap_or([0u8; 32]);
    let res = try_sign_parts(sk, &[&header, ctx, msg], &rnd_buf);
    super::zeroize_bytes(&mut rnd_buf);
    res
}

/// FIPS 204 Algorithm 3 (`ML-DSA.Verify`, pure external interface with domain context `ctx`).
pub fn verify(pk: &[u8; PK_BYTES], msg: &[u8], sig: &[u8], ctx: &[u8]) -> bool {
    if ctx.len() > 255 {
        return false;
    }
    let header = [0u8, ctx.len() as u8];
    verify_parts(pk, &[&header, ctx, msg], sig)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        let bytes = s.as_bytes();
        assert_eq!(bytes.len() % 2, 0);
        (0..bytes.len())
            .step_by(2)
            .map(|i| {
                u8::from_str_radix(std::str::from_utf8(&bytes[i..i + 2]).unwrap(), 16).unwrap()
            })
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    #[test]
    fn ml_dsa_65_matches_official_nist_fips_204_acvp_keygen_and_roundtrips() {
        // Official NIST ACVP `ML-DSA-keyGen-FIPS204` (`ML-DSA-65`) vector:
        let seed: [u8; 32] =
            unhex("89FA68C4FB91EF4B99881FEEC9C101B9B58387D20AC49067FCD0948EE63ABDF7")
                .try_into()
                .unwrap();
        let (sk, pk) = keygen_internal(&seed);
        assert_eq!(
            hex(&super::super::sha256(&pk)),
            "2e1ce7bf4fa9e8fe95222ee73e72656b3fda0c15b5f0fc0f5906f4a20254c9e7"
        );
        assert_eq!(
            hex(&super::super::sha256(&sk)),
            "62d32c82bfb6a82dd8f657c3436b52cdc3101fc93df813d15c3ae6fd35508ad8"
        );

        let ctx = b"entelechy.pq-ewp.v1";
        let msg = b"Host is the world. Kernel is the law.";
        let sig = sign(&sk, msg, ctx, None).unwrap();
        assert!(verify(&pk, msg, &sig, ctx));
        assert!(!verify(&pk, b"tampered", &sig, ctx));
        assert!(!verify(&pk, msg, &sig, b"wrong-ctx"));

        let mut bad_sig = sig;
        bad_sig[100] ^= 0x80;
        assert!(!verify(&pk, msg, &bad_sig, ctx));

        // Official NIST ACVP `ML-DSA-sigGen-FIPS204-tr1` deterministic external vector (`ML-DSA-65`):
        let kat_seed: [u8; 32] =
            unhex("B23A127DEA1D0CDCE93C7F997F31F8C85B5E33BB34C20F9CF1460296B5D1CC14")
                .try_into()
                .unwrap();
        let (kat_sk, kat_pk) = keygen_internal(&kat_seed);
        let kat_msg = unhex(concat!(
            "B57209C93825AD31C9B07B188C8E1BBD47CDF726FAB37B7ABDC3B1DA0FE41A8D",
            "5F0B9C97B5BA29C43DF0AD106E0E0568FC403F1F3663695109BF8461EAEA2177",
            "C0EA2791F718FE87EC2E896405853A41259BC5315BDB77869D93AFB34116F3C6",
            "55B295A9502B04C2719BFAADE906E5B973C577DEB17629569378BCFBDB7022E7",
            "DC736BEA3EAE079D7977A885310AFE598E8B2463FDCF39C09DD45757C87E391A",
            "202CB8E8607444972975ADEA37C72BEACF8579158A4213945BCC5E8345301227",
            "61DF4D5DF4CEDF08A0AEA61164958CFC589C88DBA69BF96E89ADB7407CE545D0",
            "861280C4C4838758601FB183B19D42120CDB698B01993AE2A311E07B273F2852",
            "3157AFA7A899D8C1288A74E07E9D7F6A29DE7FA437772835B9285D9C45AFE2D4",
            "002F2130086BF18C80A10329CEF40A01AD262B0A1428815388B712992558632B",
            "B342D5889F2D9054E894CDB9CBB0ECCCC283F4A8DB9617D5B8C05E99C0DA204D",
            "5ACEDABBC0CD84A2CE06A02BFE3914E750D27445A6BDFA8DFE965523CF5F5B89",
            "BFCCF2DF983D9E36C89B66D523156C0EE42EF91B63DF194DAE72F95F034D3D35",
            "DCC3416A47F81549EDD725C00BA8FFF7F559710D95384C00363AD8AD878C0EEE",
            "5B717E230D6167553C8E53B0E05087861F81EB123B99A65BE64ECBAF4E51D841",
            "880610922E1F78E16BACA73B93334F02E926FF5FCE96F46C04AD428642D302E3",
            "C9E7E42F5371AC1FE1B9A82F05AA0829D40E825034A2286C356303DB3E599A14",
            "DCACE69B5D23106B773402F70329D0078981DFDDE7DE90B082425363DD2453E3",
            "B1AB59D6B291ABB4EB692FC452ABAE89C7E000923C4CC03683982D09D8FCD5A6",
            "F954A3B1B398E889141C29A7141348AF4B2B60B2CA4C37545D0D6E9B1ABFD115",
            "1144D89B5BF9B52793CBDF74A01D43F13348C9A911E6EAD1EFFEAB68C07C54F3",
            "91C9C557057CF814D57199B51E275309752E176FB362DFD69BDD17530E8A992C",
            "80FD9BF326B8204BB77C0CF0BC86AE0752B9F359A9D5F12DBDEB1025C7AF90E1",
            "62563CCC2EA5C26888C044A48F9CC2AC02DF039E6CFB82BCCACA99E921A80BFC",
            "219C8D7E32B1E7565860552B92BBF756D532CED3ABB27EEFD56E7E16FB1BC8DD",
            "ECD65F87F397DED1B3AF51EAEA572B48E09404EA86F7D28123801611839A05A9",
            "4A3F83BD03D8EBDA1C54CB7E33A16FEB7F01B001C5131D7094635FDE72FA267E",
            "2E848C5A43AB499196CAFEA36867E4835E880BA919332ED69AC7694C6982A41A",
            "F833E51824CE748BAACA35F3EAB737FDAFC96016151FB2149DB028B737F45BCB",
            "BEE85B9F64944CBF9F21C8CB47CC87C27FA040C54D620353D34AAC718D14AD73",
            "957DBF7279B69DF08EAE791973855E4A21B5CCE467F1497D5BD4560285DB6E19",
            "3A3B50A616A9784B84A8B697E05E28294C314CFB2DE7AFE624D61BF202229945",
            "455A779BAFAB7C6EB1F9CC17D76D5476C759251E21B473B2D7FF529217294450",
            "C08E0434D5EF8272506DAFA19A87E67668331B477359D44A8F4D8B311DCCDC61",
            "9A669FBDE3BCA9E2A09877F5FE02FF63316F5EF38BDFB75F4CE8F17FD2230AC7",
            "63AEA49AEA17E6C627A6272AB8203280CC5E5528933F0F3E0089D5C983D189C7",
            "C330153183CCC18798F1339A1EB7E922B175505CEACEF779DF2766AC9F7EB85A",
            "4145E2A242E4F51CBA40F68BB8EE66663674483C2BCB0DA6D2581579E97BC78E",
            "7DEC89851E1F97F9B17C27F874C9D1F5A14F28660D3647CBCB01C1D9DEA799E2",
            "386A558AE408B65EDB55727396D8A79332F420825E00F9D2776D8ED57D724F23",
            "EFBED11B5D04E9C2D286660708BE3859D63E4C2DCB88A00A86B28ECDCA89E442",
            "5C7B31CF327DD27E21EB0BFF0A8085053A595E62B4AC9E208D039930820AAEDD",
            "8570878EC473B235A101D969A92E0D1FE311D879676AB2E309F542E5B3737FFB",
            "55B42D189F681712D2C6CC678FA715D0E84CA402060492B28926F6DB8684FB6E",
            "686911BFFEF66C8714DE7DF91D3B0AFFD1C869AFE1E86567732B0F0CEF2CF14F",
            "BFEAA39AA7E79852FB85EB6C6B05DE9833E50877D4BB580C04B9A69649680DFF",
            "4AE9FFFBD43DE5D9403E6A3AF56A201AC25974FC2B3C38BEE677D88DC0D89166",
            "C0E0D68C1FA1F1A7E233B30D793E84DC46676FDBCECDDF21761F9DC5E5C80DF3",
            "4BE37879476781323443C90B5DAEDD833DBE55CECCDD4938591DF4A1D325EBAC",
            "3F11BC57C1C19B9B353CB81806393E6AC070EAD1744D05083B3A3AE202B76FED",
            "5BD0459C199EF4288FC91BD2E5847394FFF6584212467C84AED5F5B5E92A6551",
            "0F9E9D79CD3E6118B3FD17F1D1B3DD30F0240D68087E8BF84912DB7AB7A725A7",
            "BAED86C3B563B80D5E60C19D3FC697894FAC5D0FD21F3E956152DD864CBF7974",
            "9B57B7693D2DDD4D33DF884613EC4B2698273A301BC1FF7157C4F092B1EBECE6",
            "A7D48A8AEC30B189DD79D0D191955951E58E7238A6214925E2A49AEFB6BAC603",
            "B019DC6D3E30B50B60E15265E7E115F1B3A74D78EF9D008442C9BBA23B116A30",
            "DEB7B2A7870DF9320662D6A7A58CEE9E46D60121EAA5BB63C1637B3763BB6D36",
            "88F8F1D57F5CC7B4C9381DAB01C2E8BD001E5EA848F328D08D32034EC2C26B23",
            "0DD76A8D49EFBCA47F491513754896C5B23DFACEDF7A0DF2863BC53C0046FEDE",
            "4B93F397879AFBFBED3E2356E6AE0B536E0495C1A0B6B7016EF12844EAAAE2A2",
            "A0FBC1819B05CA47FE9A85977B7CE4AE80B0E6E3E89FD90D148F9C52E2F99572",
            "D59ED2CA5D8C0455E87E607AC4CB900B440A3E801CB84073C61F0D9F5AB2C65F",
            "1549630C8728B9BE31039B2912A02C222FF705A858ABBC38AA5AF3174B355984",
            "A7721AF1EEC00249B3972CD9F0EBCDBA3658D5B4376ED12F3A51CC89716D565D",
            "DC8C15DF5A637B05AB3C162ADBF78977E46584A1933610BD52745469C5AD85CA",
            "C107D07A63B11FBAF969EA482B24A48FBB9237F7371765AD0778917A1E756E95",
            "84424F7F86450A1B5DBBB9F8E31736E4EF73DE3443090C118657BF6DCD7D76B2",
            "62CD606109930399C77A014329EB04C6E65EF79527D063E4A3581389DED1965E",
            "FFE2E4E7DE1C43E6080605A6EEAF699AE19E3F63DB769446B53E7D4C7A0BA0CD",
            "21EFF39286E56525C2D30BBC17182321A48E957E9FB74DF2746BCD444105BA13",
            "C31DBF11D10E28761DDE1A296809B18382BF51341F63"
        ));
        let kat_sig = sign(&kat_sk, &kat_msg, b"", None).unwrap();
        assert_eq!(
            hex(&super::super::sha256(&kat_sig)),
            "4056c69bbd1b6b44047d6a13c2c594765f161178194c5d0fe49da33c752990ad"
        );
        assert!(verify(&kat_pk, &kat_msg, &kat_sig, b""));
    }

    #[test]
    fn constant_time_field_ops_match_fips_204_spec_exhaustively() {
        fn mod_pm_ref(a: i32, m: i32) -> i32 {
            let r = a.rem_euclid(m);
            if r > m / 2 { r - m } else { r }
        }
        fn power2round_ref(rp: i32) -> (i32, i32) {
            let r0 = mod_pm_ref(rp, 1 << D);
            ((rp - r0) >> D, r0)
        }
        fn decompose_ref(rp: i32) -> (i32, i32) {
            let r0 = mod_pm_ref(rp, 2 * GAMMA2);
            if rp - r0 == Q - 1 {
                (0, r0 - 1)
            } else {
                ((rp - r0) / (2 * GAMMA2), r0)
            }
        }
        for r in 0..Q {
            assert_eq!(freeze(r), r);
            assert_eq!(freeze(-r), if r == 0 { 0 } else { Q - r });
            let expected_center = if r > (Q - 1) / 2 { r - Q } else { r };
            assert_eq!(center_q(r), expected_center);
            assert_eq!(power2round(r), power2round_ref(r));
            assert_eq!(decompose(r), decompose_ref(r));
        }
    }

    #[test]
    fn ml_dsa_65_negative_and_boundary_sigver_and_sk_validation() {
        let seed = [0x42u8; 32];
        let (sk, pk) = keygen_internal(&seed);
        assert!(validate_keypair(&sk, &pk).is_ok());

        // Context length boundary: 255 allowed, 256 rejected.
        let ctx255 = [0xABu8; 255];
        let ctx256 = [0xABu8; 256];
        let msg = b"boundary-check";
        let sig255 = sign(&sk, msg, &ctx255, None).expect("ctx len 255 succeeds");
        assert!(verify(&pk, msg, &sig255, &ctx255));
        assert!(sign(&sk, msg, &ctx256, None).is_err());
        assert!(!verify(&pk, msg, &sig255, &ctx256));

        // Wrong signature length rejected.
        assert!(!verify(&pk, msg, &sig255[..SIG_BYTES - 1], &ctx255));
        let mut long_sig = sig255.to_vec();
        long_sig.push(0);
        assert!(!verify(&pk, msg, &long_sig, &ctx255));

        // Hedged signing produces a different valid signature.
        let sig_det = sign(&sk, msg, b"ctx", None).unwrap();
        let sig_hedged = sign(&sk, msg, b"ctx", Some([0x5Au8; 32])).unwrap();
        assert_ne!(sig_det, sig_hedged);
        assert!(verify(&pk, msg, &sig_hedged, b"ctx"));

        // Exact ||z||_inf == GAMMA1 - BETA norm boundary.
        let mut z_ok = [0i32; N];
        z_ok[0] = GAMMA1 - BETA - 1;
        z_ok[1] = -(GAMMA1 - BETA - 1);
        assert_eq!(poly_check_norm_ct(&z_ok, GAMMA1 - BETA), 0);
        let mut z_pos_bad = z_ok;
        z_pos_bad[17] = GAMMA1 - BETA;
        assert_ne!(poly_check_norm_ct(&z_pos_bad, GAMMA1 - BETA), 0);
        let mut z_neg_bad = z_ok;
        z_neg_bad[255] = -(GAMMA1 - BETA);
        assert_ne!(poly_check_norm_ct(&z_neg_bad, GAMMA1 - BETA), 0);

        // Inject exact boundary value into a signature's z[0] and confirm rejection.
        let mut bad_z_sig = sig_det;
        bit_pack_gamma1(
            &z_pos_bad,
            &mut bad_z_sig[C_TILDE_BYTES..C_TILDE_BYTES + 640],
        );
        assert!(!verify(&pk, msg, &bad_z_sig, b"ctx"));

        // Non-canonical hint encodings rejected by unpack_hint and verify.
        let mut h_non_mono = [0u8; OMEGA + K];
        h_non_mono[0] = 10;
        h_non_mono[1] = 10; // duplicate index
        h_non_mono[OMEGA..].fill(2);
        assert!(unpack_hint(&h_non_mono).is_none());

        let mut h_decreasing = [0u8; OMEGA + K];
        h_decreasing[0] = 10;
        h_decreasing[1] = 9; // non-increasing
        h_decreasing[OMEGA..].fill(2);
        assert!(unpack_hint(&h_decreasing).is_none());

        let mut h_nonzero_pad = [0u8; OMEGA + K];
        h_nonzero_pad[0] = 7;
        h_nonzero_pad[OMEGA..].fill(1);
        h_nonzero_pad[OMEGA - 1] = 1; // non-zero trailing padding
        assert!(unpack_hint(&h_nonzero_pad).is_none());

        let mut h_limit_overflow = [0u8; OMEGA + K];
        h_limit_overflow[OMEGA + K - 1] = (OMEGA + 1) as u8;
        assert!(unpack_hint(&h_limit_overflow).is_none());

        let mut h_limit_drop = [0u8; OMEGA + K];
        h_limit_drop[0] = 3;
        h_limit_drop[OMEGA] = 1;
        h_limit_drop[OMEGA + 1] = 0; // limit < previous index
        assert!(unpack_hint(&h_limit_drop).is_none());

        // Corrupted secret key with out-of-range s1/s2 nibble fails cleanly (no hang).
        let mut bad_sk_s1 = sk;
        bad_sk_s1[128] = 0x99;
        assert!(sign(&bad_sk_s1, msg, b"ctx", None).is_err());
        assert!(validate_keypair(&bad_sk_s1, &pk).is_err());

        let mut bad_sk_s2 = sk;
        bad_sk_s2[128 + L * 128] = 0xF0;
        assert!(sign(&bad_sk_s2, msg, b"ctx", None).is_err());
        assert!(validate_keypair(&bad_sk_s2, &pk).is_err());

        // Algebraic consistency checks in validate_keypair.
        let mut bad_rho = sk;
        bad_rho[0] ^= 1;
        assert!(validate_keypair(&bad_rho, &pk).is_err());

        let mut bad_tr = sk;
        bad_tr[64] ^= 1;
        assert!(validate_keypair(&bad_tr, &pk).is_err());

        let mut bad_t0 = sk;
        bad_t0[SK_BYTES - 1] ^= 1;
        assert!(validate_keypair(&bad_t0, &pk).is_err());

        let mut bad_pk = pk;
        bad_pk[PK_BYTES - 1] ^= 1;
        assert!(validate_keypair(&sk, &bad_pk).is_err());

        // Valid-range nibble tweak in s1 still violates A*s1 + s2 == t.
        let mut tweaked_s1 = sk;
        let orig_lo = tweaked_s1[128] & 0x0F;
        let alt_lo = if orig_lo == 0 { 1 } else { 0 };
        tweaked_s1[128] = (tweaked_s1[128] & 0xF0) | alt_lo;
        assert!(validate_keypair(&tweaked_s1, &pk).is_err());
    }
}
