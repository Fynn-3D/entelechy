//! The WGSL preamble of every shader: context, structs, checked integer
//! and 64-bit helpers, input loaders, and memory writers.

use super::*;

/// Checked integer arithmetic (excluding `mul_i32`, which is emitted by
/// [`CHECKED_MUL_I64`] or [`CHECKED_MUL_I32`] depending on `SHADER_INT64`):
/// WGSL's results (wrapping, `x / 0` is `x`, `x % 0` is zero), recording the
/// first failure into private `fail_code` without branches or mid-kernel
/// atomics; `flush_fail()` publishes it once at the element's epilogue.
pub(crate) const CHECKED_HELPERS: &str = "
fn add_i32(a: i32, b: i32) -> i32 {
    let r = a + b;
    fail_if(((a ^ r) & (b ^ r)) < 0, 1u);
    return r;
}
fn sub_i32(a: i32, b: i32) -> i32 {
    let r = a - b;
    fail_if(((a ^ b) & (a ^ r)) < 0, 1u);
    return r;
}
fn div_i32(a: i32, b: i32) -> i32 {
    let zero = b == 0;
    let over = a == i32(-2147483647 - 1) && b == -1;
    let bad = zero || over;
    fail_if(bad, select(1u, 2u, zero));
    return select(whole_i32(a) / select(b, 1, bad), a, bad);
}
fn rem_i32(a: i32, b: i32) -> i32 {
    let zero = b == 0;
    let over = a == i32(-2147483647 - 1) && b == -1;
    let bad = zero || over;
    fail_if(bad, select(1u, 2u, zero));
    return select(whole_i32(a) % select(b, 1, bad), 0, bad);
}
fn neg_i32(a: i32) -> i32 {
    fail_if(a == i32(-2147483647 - 1), 1u);
    return 0 - a;
}
fn udiv_checked(a: u32, b: u32) -> u32 {
    let zero = b == 0u;
    fail_if(zero, 2u);
    return select(udiv_u32(a, select(b, 1u, zero)), a, zero);
}
fn urem_checked(a: u32, b: u32) -> u32 {
    let zero = b == 0u;
    fail_if(zero, 2u);
    return select(urem_u32(a, select(b, 1u, zero)), 0u, zero);
}
";

/// Checked 32-bit multiply using native 64-bit integer arithmetic when the
/// device supports `SHADER_INT64`: three instructions instead of 16-bit split
/// `umulhi_u32` + `mulhi_i32`.
pub(crate) const CHECKED_MUL_I64: &str = "
fn mul_i32(a: i32, b: i32) -> i32 {
    let p = i64(a) * i64(b);
    let r = i32(p);
    fail_if(p != i64(r), 1u);
    return r;
}
";

/// Checked 32-bit multiply on devices without `SHADER_INT64`.
pub(crate) const CHECKED_MUL_I32: &str = "
fn mul_i32(a: i32, b: i32) -> i32 {
    let r = a * b;
    fail_if(mulhi_i32(a, b) != (r >> 31u), 1u);
    return r;
}
";

const LANES: [&str; 4] = ["x", "y", "z", "w"];

fn lane_list(func: &str, n: usize, params: &[&str]) -> String {
    LANES[..n]
        .iter()
        .map(|l| {
            let call_args = params
                .iter()
                .map(|p| format!("{p}.{l}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{func}({call_args})")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Checked arithmetic componentwise over 2-, 3-, and 4-lane integer vectors.
fn emit_checked_vector_helpers(out: &mut String) {
    for n in 2..=4 {
        let vec_ty = format!("vec{n}<i32>");
        for op in ["add", "sub", "mul", "div", "rem"] {
            let args = lane_list(&format!("{op}_i32"), n, &["a", "b"]);
            let _ = writeln!(
                out,
                "fn {op}_i32x{n}(a: {vec_ty}, b: {vec_ty}) -> {vec_ty} {{ return {vec_ty}({args}); }}"
            );
        }
        let args = lane_list("neg_i32", n, &["a"]);
        let _ = writeln!(
            out,
            "fn neg_i32x{n}(a: {vec_ty}) -> {vec_ty} {{ return {vec_ty}({args}); }}"
        );
    }
}

/// Scalar reference float helpers whose branch/bit logic has no direct
/// componentwise form (`pow_ref`, `pow_pos_const`, `atan2_ref`).
const FLOAT_SCALAR_HELPERS: &str = "
// IEEE 754 `pow`, where WGSL's own `pow` is `exp2(y * log2(x))` and leaves
// zero or negative bases undefined (a page's WebGPU answers NaN for any
// negative base, integer exponents included).
fn pow_ref(x: f32, y: f32) -> f32 {
    let xb = bitcast<u32>(x);
    let yb = bitcast<u32>(y);
    let xa = xb & 0x7FFFFFFFu;
    let ya = yb & 0x7FFFFFFFu;
    if (xb >= 0x00800000u && xb < 0x7F800000u && ya >= 0x00800000u && ya < 0x7F800000u) {
        return pow(x, y);
    }
    if (ya == 0u || xb == 0x3F800000u) { return 1.0; }
    if (xa > 0x7F800000u || ya > 0x7F800000u) { return bitcast<f32>(whole_u32(0x7FC00000u)); }
    let ay = bitcast<f32>(ya);
    let y_int = ya < 0x7F800000u && trunc(y) == y;
    let y_odd = y_int && ay < 16777216.0 && (u32(ay) & 1u) == 1u;
    let odd_sign = select(0u, xb & 0x80000000u, y_odd);
    if (xa == 0u) {
        return bitcast<f32>(odd_sign | select(0u, 0x7F800000u, (yb >> 31u) == 1u));
    }
    if (ya == 0x7F800000u && xa == 0x3F800000u) { return 1.0; }
    if (ya == 0x7F800000u) {
        return select(0.0, bitcast<f32>(whole_u32(0x7F800000u)), (xa > 0x3F800000u) == ((yb >> 31u) == 0u));
    }
    if (xa == 0x7F800000u) {
        return bitcast<f32>(odd_sign | select(0x7F800000u, 0u, (yb >> 31u) == 1u));
    }
    if ((xb >> 31u) == 1u && !y_int) { return bitcast<f32>(whole_u32(0x7FC00000u)); }
    if ((xb >> 31u) == 1u) {
        let p = pow(bitcast<f32>(xa), y);
        return select(p, -p, y_odd);
    }
    return pow(x, y);
}
// Branchless IEEE 754 `pow(x, y)` for a finite positive non-integer constant `y > 0`.
fn pow_pos_const(x: f32, y: f32) -> f32 {
    let xb = bitcast<u32>(x);
    let xa = xb & 0x7FFFFFFFu;
    let safe = select(1.0, x, xb > 0u && xb < 0x7F800000u);
    let r = pow(safe, y);
    let zero = xa == 0u;
    let inf = xa == 0x7F800000u;
    let bad = (xb >> 31u) == 1u || xa > 0x7F800000u;
    return select(select(select(r, bitcast<f32>(whole_u32(0x7FC00000u)), bad), bitcast<f32>(whole_u32(0x7F800000u)), inf), 0.0, zero);
}
// The angle of (x, y) from the x axis, as the reference gives it where
// y is a zero: a device's own answers not-a-number when both are zero —
// which is the middle pixel of anything drawn in polar coordinates —
// and loses the sign of a zero y beside a negative x. Everything else
// is the device's.
fn atan2_ref(y: f32, x: f32) -> f32 {
    let yb = bitcast<u32>(y);
    let xb = bitcast<u32>(x);
    // Exact axis angles for y == ±0 (±0 or ±pi) and x == ±0 (±pi/2, avoiding
    // Metal's sign flip on atan2(y, -0.0)) — branchless so hot loops stay flat.
    let zy = (yb & 0x7FFFFFFFu) == 0u && !is_nan(x);
    let zx = (xb & 0x7FFFFFFFu) == 0u && !is_nan(y);
    let turn = select(0u, 0x40490FDBu, (xb >> 31u) == 1u);
    let on_y = bitcast<f32>((yb & 0x80000000u) | 0x3FC90FDBu);
    let on_x = bitcast<f32>((yb & 0x80000000u) | turn);
    return select(select(atan2(y, x), on_y, zx), on_x, zy);
}
";

/// Emits reference float/vector helpers for widths 1..=4 (`is_nan`, `saturate_ref`,
/// `max_zero`, `min_zero`, `max_const`, `min_const`, `clamp_const`, `step_const`,
/// `max_ref`, `min_ref`, `step_ref`, `smoothstep_ref`, and lane wrappers for
/// `pow_ref`, `pow_pos_const`, and `to_int`).
fn emit_float_helpers(out: &mut String) {
    out.push_str(FLOAT_SCALAR_HELPERS.trim_start());
    for n in 1..=4 {
        let sfx = if n == 1 { String::new() } else { n.to_string() };
        let (ft, ut, bt, and_op, or_op) = if n == 1 {
            ("f32".into(), "u32".into(), "bool".into(), "&&", "||")
        } else {
            (
                format!("vec{n}<f32>"),
                format!("vec{n}<u32>"),
                format!("vec{n}<bool>"),
                "&",
                "|",
            )
        };
        let flit = |v: &str| {
            if n == 1 {
                v.into()
            } else {
                format!("{ft}({v})")
            }
        };
        let ulit = |v: &str| {
            if n == 1 {
                v.into()
            } else {
                format!("{ut}({v})")
            }
        };
        let (f0, f1) = (flit("0.0"), flit("1.0"));
        let (u1, umask, uinf, usign) = (
            ulit("1u"),
            ulit("0x7FFFFFFFu"),
            ulit("0x7F800000u"),
            ulit("0x80000000u"),
        );
        let _ = writeln!(
            out,
            "fn is_nan{sfx}(x: {ft}) -> {bt} {{
    return (bitcast<{ut}>(x) & {umask}) > {uinf};
}}
fn saturate_ref{sfx}(u: {ft}) -> {ft} {{
    return select(min(u, {f1}), {f0}, (bitcast<{ut}>(u) - {u1}) >= {uinf});
}}
fn max_zero{sfx}(u: {ft}) -> {ft} {{
    return select(u, {f0}, (bitcast<{ut}>(u) - {u1}) >= {uinf});
}}
fn min_zero{sfx}(u: {ft}) -> {ft} {{
    return select({f0}, u, (bitcast<{ut}>(u) - {usign}) <= {uinf});
}}
fn max_const{sfx}(x: {ft}, c: {ft}) -> {ft} {{
    return select(max(x, c), c, is_nan{sfx}(x));
}}
fn min_const{sfx}(x: {ft}, c: {ft}) -> {ft} {{
    return select(min(x, c), c, is_nan{sfx}(x));
}}
fn clamp_const{sfx}(x: {ft}, lo: {ft}, hi: {ft}) -> {ft} {{
    return select(min(x, hi), lo, is_nan{sfx}(x) {or_op} (x <= lo));
}}
fn step_const{sfx}(e: {ft}, x: {ft}) -> {ft} {{
    return select({f0}, {f1}, (x >= e) {and_op} !is_nan{sfx}(x));
}}
fn max_ref{sfx}(a: {ft}, b: {ft}) -> {ft} {{
    let ua = bitcast<{ut}>(a);
    let ub = bitcast<{ut}>(b);
    let m = select(max(a, b), bitcast<{ft}>(ua & ub), a == b);
    return select(select(m, a, (ub & {umask}) > {uinf}), b, (ua & {umask}) > {uinf});
}}
fn min_ref{sfx}(a: {ft}, b: {ft}) -> {ft} {{
    let ua = bitcast<{ut}>(a);
    let ub = bitcast<{ut}>(b);
    let m = select(min(a, b), bitcast<{ft}>(ua | ub), a == b);
    return select(select(m, a, (ub & {umask}) > {uinf}), b, (ua & {umask}) > {uinf});
}}
fn step_ref{sfx}(e: {ft}, x: {ft}) -> {ft} {{
    return select({f0}, {f1}, (x >= e) {and_op} (max(bitcast<{ut}>(e) & {umask}, bitcast<{ut}>(x) & {umask}) <= {uinf}));
}}
fn smoothstep_ref{sfx}(l: {ft}, h: {ft}, x: {ft}) -> {ft} {{
    let d = h - l;
    let zero = d == {f0};
    let t = saturate_ref{sfx}((x - l) / select(d, {f1}, zero));
    let s = t * t * (3.0 - 2.0 * t);
    return select(s, select({f0}, {f1}, x > l), zero);
}}
fn smoothstep_const{sfx}(l: {ft}, d: {ft}, x: {ft}) -> {ft} {{
    let t = saturate_ref{sfx}((x - l) / d);
    return t * t * (3.0 - 2.0 * t);
}}
fn smoothstep_fast{sfx}(l: {ft}, d: {ft}, x: {ft}) -> {ft} {{
    let t = saturate((x - l) / d);
    return t * t * (3.0 - 2.0 * t);
}}
fn smoothstep_const_mul{sfx}(l: {ft}, inv_d: {ft}, x: {ft}) -> {ft} {{
    let t = saturate_ref{sfx}((x - l) * inv_d);
    return t * t * (3.0 - 2.0 * t);
}}
fn smoothstep_fast_mul{sfx}(l: {ft}, inv_d: {ft}, x: {ft}) -> {ft} {{
    let t = saturate((x - l) * inv_d);
    return t * t * (3.0 - 2.0 * t);
}}"
        );
        if n >= 2 {
            let pow_args = lane_list("pow_ref", n, &["x", "y"]);
            let pow_pos_args = lane_list("pow_pos_const", n, &["x", "y"]);
            let to_int_args = lane_list("to_int", n, &["v"]);
            let _ = writeln!(
                out,
                "fn pow_ref{n}(x: {ft}, y: {ft}) -> {ft} {{ return {ft}({pow_args}); }}
fn pow_pos_const{n}(x: {ft}, y: {ft}) -> {ft} {{ return {ft}({pow_pos_args}); }}
fn to_int{n}(v: {ft}) -> vec{n}<i32> {{ return vec{n}<i32>({to_int_args}); }}"
            );
        }
    }
}

/// `Long` helpers by the reference's rules: checked arithmetic, division
/// and remainder (naga's 64-bit ones fail to compile on the device),
/// sign, and float conversion, all free of `select` on 64-bit values.
pub(crate) const LONG_HELPERS: &str = "
// The quotient and remainder of magnitudes, a bit at a time.
fn udivmod_u64(n: u64, d: u64) -> vec2<u64> {
    var q: u64 = 0lu;
    var r: u64 = 0lu;
    for (var i: i32 = 63 * i32(ctx[5].z); i >= 0; i = i - 1) {
        r = (r << 1u) | ((n >> u32(i)) & 1lu);
        if (r >= d) {
            r = r - d;
            q = q | (1lu << u32(i));
        }
    }
    return vec2<u64>(q, r);
}
// Truncated toward zero, the remainder taking the dividend's sign; a
// zero divisor gives the dividend and a zero remainder, and the most
// negative over minus one gives itself, as WGSL does for an Int.
fn div_i64(a: i64, b: i64) -> i64 {
    if (b == 0li) { fail(2u); return a; }
    if (b == -1li) {
        if (a == -9223372036854775807li - 1li) { fail(1u); }
        return -a;
    }
    var ua = bitcast<u64>(a);
    if (a < 0li) { ua = bitcast<u64>(-a); }
    var ub = bitcast<u64>(b);
    if (b < 0li) { ub = bitcast<u64>(-b); }
    let q = bitcast<i64>(udivmod_u64(ua, ub).x);
    if ((a < 0li) != (b < 0li)) { return -q; }
    return q;
}
fn rem_i64(a: i64, b: i64) -> i64 {
    if (b == 0li) { fail(2u); return 0li; }
    if (b == -1li) {
        if (a == -9223372036854775807li - 1li) { fail(1u); }
        return 0li;
    }
    var ua = bitcast<u64>(a);
    if (a < 0li) { ua = bitcast<u64>(-a); }
    var ub = bitcast<u64>(b);
    if (b < 0li) { ub = bitcast<u64>(-b); }
    let r = bitcast<i64>(udivmod_u64(ua, ub).y);
    if (a < 0li) { return -r; }
    return r;
}
fn div_i64x2(a: vec2<i64>, b: vec2<i64>) -> vec2<i64> {
    return vec2<i64>(div_i64(a.x, b.x), div_i64(a.y, b.y));
}
fn div_i64x3(a: vec3<i64>, b: vec3<i64>) -> vec3<i64> {
    return vec3<i64>(div_i64(a.x, b.x), div_i64(a.y, b.y), div_i64(a.z, b.z));
}
fn rem_i64x2(a: vec2<i64>, b: vec2<i64>) -> vec2<i64> {
    return vec2<i64>(rem_i64(a.x, b.x), rem_i64(a.y, b.y));
}
fn rem_i64x3(a: vec3<i64>, b: vec3<i64>) -> vec3<i64> {
    return vec3<i64>(rem_i64(a.x, b.x), rem_i64(a.y, b.y), rem_i64(a.z, b.z));
}
// The high 64 bits of a 128-bit product, from 32-bit halves.
fn umulhi_u64(a: u64, b: u64) -> u64 {
    let a0 = a & 0xFFFFFFFFlu;
    let a1 = a >> 32u;
    let b0 = b & 0xFFFFFFFFlu;
    let b1 = b >> 32u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let middle = (p00 >> 32u) + (p01 & 0xFFFFFFFFlu) + (p10 & 0xFFFFFFFFlu);
    return a1 * b1 + (p01 >> 32u) + (p10 >> 32u) + (middle >> 32u);
}
fn mulhi_i64(a: i64, b: i64) -> i64 {
    var hi = bitcast<i64>(umulhi_u64(bitcast<u64>(a), bitcast<u64>(b)));
    if (a < 0li) { hi = hi - b; }
    if (b < 0li) { hi = hi - a; }
    return hi;
}
fn add_i64(a: i64, b: i64) -> i64 {
    let r = a + b;
    fail_if(((a ^ r) & (b ^ r)) < 0li, 1u);
    return r;
}
fn sub_i64(a: i64, b: i64) -> i64 {
    let r = a - b;
    fail_if(((a ^ b) & (a ^ r)) < 0li, 1u);
    return r;
}
fn mul_i64(a: i64, b: i64) -> i64 {
    let r = a * b;
    fail_if(mulhi_i64(a, b) != (r >> 63u), 1u);
    return r;
}
fn neg_i64(a: i64) -> i64 {
    fail_if(a == -9223372036854775807li - 1li, 1u);
    return 0li - a;
}
fn add_i64x2(a: vec2<i64>, b: vec2<i64>) -> vec2<i64> { return vec2<i64>(add_i64(a.x, b.x), add_i64(a.y, b.y)); }
fn add_i64x3(a: vec3<i64>, b: vec3<i64>) -> vec3<i64> { return vec3<i64>(add_i64(a.x, b.x), add_i64(a.y, b.y), add_i64(a.z, b.z)); }
fn sub_i64x2(a: vec2<i64>, b: vec2<i64>) -> vec2<i64> { return vec2<i64>(sub_i64(a.x, b.x), sub_i64(a.y, b.y)); }
fn sub_i64x3(a: vec3<i64>, b: vec3<i64>) -> vec3<i64> { return vec3<i64>(sub_i64(a.x, b.x), sub_i64(a.y, b.y), sub_i64(a.z, b.z)); }
fn mul_i64x2(a: vec2<i64>, b: vec2<i64>) -> vec2<i64> { return vec2<i64>(mul_i64(a.x, b.x), mul_i64(a.y, b.y)); }
fn mul_i64x3(a: vec3<i64>, b: vec3<i64>) -> vec3<i64> { return vec3<i64>(mul_i64(a.x, b.x), mul_i64(a.y, b.y), mul_i64(a.z, b.z)); }
fn neg_i64x2(a: vec2<i64>) -> vec2<i64> { return vec2<i64>(neg_i64(a.x), neg_i64(a.y)); }
fn neg_i64x3(a: vec3<i64>) -> vec3<i64> { return vec3<i64>(neg_i64(a.x), neg_i64(a.y), neg_i64(a.z)); }
fn sign_i64(x: i64) -> i64 {
    if (x > 0li) { return 1li; }
    if (x < 0li) { return -1li; }
    return 0li;
}
fn sign_i64x2(v: vec2<i64>) -> vec2<i64> {
    return vec2<i64>(sign_i64(v.x), sign_i64(v.y));
}
fn sign_i64x3(v: vec3<i64>) -> vec3<i64> {
    return vec3<i64>(sign_i64(v.x), sign_i64(v.y), sign_i64(v.z));
}
// A Float to a Long as the reference converts it: truncated, saturating
// at the ends, and zero for what is not a number.
fn to_long(x: f32) -> i64 {
    if (is_nan(x)) { return 0li; }
    if (x >= 9223372036854775808.0) { return 9223372036854775807li; }
    if (x <= -9223372036854775808.0) { return -9223372036854775807li - 1li; }
    return i64(x);
}
fn to_long2(v: vec2<f32>) -> vec2<i64> {
    return vec2<i64>(to_long(v.x), to_long(v.y));
}
fn to_long3(v: vec3<f32>) -> vec3<i64> {
    return vec3<i64>(to_long(v.x), to_long(v.y), to_long(v.z));
}
";

/// A Long's words where it is a pair of them, `i64` the pair: as
/// [`LONG_WORDS`], also used by the scatter passes.
pub(crate) const LONG_PAIR_WORDS: &str = "
alias i64 = vec2<u32>;
fn long_of(low: u32, high: u32) -> i64 { return vec2<u32>(low, high); }
fn long_low(x: i64) -> u32 { return x.x; }
fn long_high(x: i64) -> u32 { return x.y; }
";

/// `Long` on a device without 64-bit integers: `i64` is a pair of words,
/// `vec2<u32>(low, high)`, two's complement ([`LONG_PAIR_WORDS`]), and
/// every operation the emitter writes on a scalar Long is a helper here,
/// by the same rules as [`LONG_HELPERS`]. The words in memory are the
/// same as the device's own.
pub(crate) const LONG_PAIR_HELPERS: &str = "
fn long_negative(a: i64) -> bool { return (a.y >> 31u) != 0u; }
fn long_is_min(a: i64) -> bool { return a.x == 0u && a.y == 0x80000000u; }
fn long_from_int(i: i32) -> i64 { return vec2<u32>(bitcast<u32>(i), select(0u, 0xFFFFFFFFu, i < 0)); }
fn long_from_bool(b: bool) -> i64 { return vec2<u32>(select(0u, 1u, b), 0u); }
fn long_eq(a: i64, b: i64) -> bool { return a.x == b.x && a.y == b.y; }
fn long_lt(a: i64, b: i64) -> bool {
    if (a.y != b.y) { return bitcast<i32>(a.y) < bitcast<i32>(b.y); }
    return a.x < b.x;
}
fn long_le(a: i64, b: i64) -> bool { return !long_lt(b, a); }
fn long_gt(a: i64, b: i64) -> bool { return long_lt(b, a); }
fn long_ge(a: i64, b: i64) -> bool { return !long_lt(a, b); }
// Unsigned order, for magnitudes.
fn ulong_lt(a: i64, b: i64) -> bool {
    if (a.y != b.y) { return a.y < b.y; }
    return a.x < b.x;
}
fn add_wrap_i64(a: i64, b: i64) -> i64 {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + select(0u, 1u, low < a.x));
}
fn sub_wrap_i64(a: i64, b: i64) -> i64 {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn neg_wrap_i64(a: i64) -> i64 { return sub_wrap_i64(vec2<u32>(0u, 0u), a); }
// The full product of two words.
fn wide_mul_u32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let middle = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let low = (p00 & 0xFFFFu) | (middle << 16u);
    return vec2<u32>(low, a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (middle >> 16u));
}
fn mul_wrap_i64(a: i64, b: i64) -> i64 {
    let p = wide_mul_u32(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}
fn add_i64(a: i64, b: i64) -> i64 {
    let r = add_wrap_i64(a, b);
    fail_if((((a.y ^ r.y) & (b.y ^ r.y)) >> 31u) != 0u, 1u);
    return r;
}
fn sub_i64(a: i64, b: i64) -> i64 {
    let r = sub_wrap_i64(a, b);
    fail_if((((a.y ^ b.y) & (a.y ^ r.y)) >> 31u) != 0u, 1u);
    return r;
}
fn neg_i64(a: i64) -> i64 {
    fail_if(long_is_min(a), 1u);
    return neg_wrap_i64(a);
}
// The magnitude as an unsigned pair (the most negative's is 2^63).
fn ulong_abs(a: i64) -> i64 {
    if (long_negative(a)) { return neg_wrap_i64(a); }
    return a;
}
// Whether the product of magnitudes fits under 2^64, and fits the sign.
fn mul_i64(a: i64, b: i64) -> i64 {
    let r = mul_wrap_i64(a, b);
    let x = ulong_abs(a);
    let y = ulong_abs(b);
    // The high 64 bits of the 128-bit product of magnitudes, by words.
    let p00 = wide_mul_u32(x.x, y.x);
    let p01 = wide_mul_u32(x.x, y.y);
    let p10 = wide_mul_u32(x.y, y.x);
    let p11 = wide_mul_u32(x.y, y.y);
    let w1 = add_wrap_i64(vec2<u32>(p00.y, 0u), vec2<u32>(p01.x, 0u));
    let w1b = add_wrap_i64(w1, vec2<u32>(p10.x, 0u));
    let high = add_wrap_i64(add_wrap_i64(add_wrap_i64(p11, vec2<u32>(p01.y, 0u)), vec2<u32>(p10.y, 0u)), vec2<u32>(w1b.y, 0u));
    let magnitude = vec2<u32>(p00.x, w1b.x);
    let negative = long_negative(a) != long_negative(b) && !(magnitude.x == 0u && magnitude.y == 0u);
    var over = high.x != 0u || high.y != 0u;
    if (negative) {
        over = over || ulong_lt(vec2<u32>(0u, 0x80000000u), magnitude);
    } else {
        over = over || (magnitude.y >> 31u) != 0u;
    }
    if (over) { fail(1u); }
    return r;
}
fn shl_i64(a: i64, count: u32) -> i64 {
    let n = count & 63u;
    if (n == 0u) { return a; }
    if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
fn shr_ulong(a: i64, count: u32) -> i64 {
    let n = count & 63u;
    if (n == 0u) { return a; }
    if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
fn sar_i64(a: i64, count: u32) -> i64 {
    let n = count & 63u;
    if (n == 0u) { return a; }
    let fill = bitcast<u32>(bitcast<i32>(a.y) >> 31u);
    if (n >= 32u) { return vec2<u32>(bitcast<u32>(bitcast<i32>(a.y) >> (n - 32u)), fill); }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), bitcast<u32>(bitcast<i32>(a.y) >> n));
}
// The quotient and remainder of magnitudes, a bit at a time.
fn udivmod_pair(n: i64, d: i64) -> vec4<u32> {
    var q = vec2<u32>(0u, 0u);
    var r = vec2<u32>(0u, 0u);
    for (var i: i32 = 63 * i32(ctx[5].z); i >= 0; i = i - 1) {
        r = shl_i64(r, 1u) | (shr_ulong(n, u32(i)) & vec2<u32>(1u, 0u));
        if (!ulong_lt(r, d)) {
            r = sub_wrap_i64(r, d);
            q = q | shl_i64(vec2<u32>(1u, 0u), u32(i));
        }
    }
    return vec4<u32>(q, r);
}
fn div_i64(a: i64, b: i64) -> i64 {
    if (long_eq(b, vec2<u32>(0u, 0u))) { fail(2u); return a; }
    if (long_eq(b, vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu))) {
        if (long_is_min(a)) { fail(1u); }
        return neg_wrap_i64(a);
    }
    let q = udivmod_pair(ulong_abs(a), ulong_abs(b)).xy;
    if (long_negative(a) != long_negative(b)) { return neg_wrap_i64(q); }
    return q;
}
fn rem_i64(a: i64, b: i64) -> i64 {
    if (long_eq(b, vec2<u32>(0u, 0u))) { fail(2u); return vec2<u32>(0u, 0u); }
    if (long_eq(b, vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu))) {
        if (long_is_min(a)) { fail(1u); }
        return vec2<u32>(0u, 0u);
    }
    let r = udivmod_pair(ulong_abs(a), ulong_abs(b)).zw;
    if (long_negative(a)) { return neg_wrap_i64(r); }
    return r;
}
fn sign_i64(x: i64) -> i64 {
    if (long_negative(x)) { return vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu); }
    if (x.x == 0u && x.y == 0u) { return vec2<u32>(0u, 0u); }
    return vec2<u32>(1u, 0u);
}
fn abs_i64(x: i64) -> i64 { return ulong_abs(x); }
fn min_i64(a: i64, b: i64) -> i64 { if (long_lt(b, a)) { return b; } return a; }
fn max_i64(a: i64, b: i64) -> i64 { if (long_lt(a, b)) { return b; } return a; }
fn clamp_i64(x: i64, low: i64, high: i64) -> i64 { return min_i64(max_i64(x, low), high); }
// An unsigned pair to the nearest Float, ties to even.
fn ulong_to_f32(m: i64) -> f32 {
    if (m.y == 0u && m.x < 0x1000000u) { return f32(m.x); }
    var top: u32;
    if (m.y != 0u) { top = 63u - countLeadingZeros(m.y); } else { top = 31u - countLeadingZeros(m.x); }
    let shift = top - 23u;
    var mantissa = shr_ulong(m, shift).x;
    let rest = m & sub_wrap_i64(shl_i64(vec2<u32>(1u, 0u), shift), vec2<u32>(1u, 0u));
    let half = shl_i64(vec2<u32>(1u, 0u), shift - 1u);
    var exponent = top;
    if (ulong_lt(half, rest) || (long_eq(rest, half) && (mantissa & 1u) == 1u)) {
        mantissa = mantissa + 1u;
        if (mantissa == 0x1000000u) { mantissa = 0x800000u; exponent = exponent + 1u; }
    }
    return bitcast<f32>(((exponent + 127u) << 23u) | (mantissa & 0x7FFFFFu));
}
fn long_to_f32(x: i64) -> f32 {
    let f = ulong_to_f32(ulong_abs(x));
    if (long_negative(x)) { return -f; }
    return f;
}
// A Float to a Long as the reference converts it: truncated, saturating
// at the ends, and zero for what is not a number.
fn to_long(x: f32) -> i64 {
    if (is_nan(x)) { return vec2<u32>(0u, 0u); }
    if (x >= 9223372036854775808.0) { return vec2<u32>(0xFFFFFFFFu, 0x7FFFFFFFu); }
    if (x <= -9223372036854775808.0) { return vec2<u32>(0u, 0x80000000u); }
    let a = abs(x);
    var m: i64;
    if (a < 4294967296.0) {
        m = vec2<u32>(u32(a), 0u);
    } else {
        let bits = bitcast<u32>(a);
        let exponent = (bits >> 23u) - 127u;
        m = shl_i64(vec2<u32>((bits & 0x7FFFFFu) | 0x800000u, 0u), exponent - 23u);
    }
    if (x < 0.0) { return neg_wrap_i64(m); }
    return m;
}
";

/// A Long's words, also used by the scatter passes.
pub(crate) const LONG_WORDS: &str = "
// The words of a Long, the low one first.
fn long_low(x: i64) -> u32 {
    return u32(bitcast<u64>(x) & 0xFFFFFFFFlu);
}
fn long_high(x: i64) -> u32 {
    return u32(bitcast<u64>(x) >> 32u);
}
fn long_of(low: u32, high: u32) -> i64 {
    return bitcast<i64>((u64(high) << 32u) | u64(low));
}
";

/// The preamble of the map and fold shaders: uniforms, outputs when
/// `with_output`, inputs, structs, input readers and addresses, helpers,
/// mixers, linear/filtered readers and memory writers. With `longs` in pairs, a
/// Long is a pair of words (`i64` an alias of `vec2<u32>`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_preamble(
    out: &mut String,
    module: &Module,
    with_output: bool,
    packs: &[Vec<usize>],
    textured: &[usize],
    longs: Longs,
    float32_filterable: bool,
    shader_f16: bool,
) {
    let manifest = &module.manifest;
    let uses = filtered_uses(module);
    let parts = part_inputs(module);
    let samplers = samplers_for(module, textured, float32_filterable);
    if longs == Longs::Pairs && module.holds(Type::Long) {
        out.push_str(LONG_PAIR_WORDS.trim_start());
    }
    let context_len = CONTEXT_HEAD + manifest.inputs.len();
    let packed_total: usize = packs.iter().map(Vec::len).sum();
    // Packed input offsets follow the parameters, four per slot.
    let params_len = (param_slots(module).1 + packed_total.div_ceil(4)).max(1);
    let _ = writeln!(
        out,
        "@group(0) @binding({CONTEXT_BINDING}) var<uniform> ctx: array<vec4<f32>, {context_len}>;"
    );
    let _ = writeln!(
        out,
        "@group(0) @binding({PARAMS_BINDING}) var<uniform> params: array<vec4<u32>, {params_len}>;"
    );
    if with_output {
        for k in 0..written_outputs(module) {
            let element = if let Some(native) = native_f16_output(module, k, shader_f16) {
                native.wgsl_elem()
            } else if let Some(native) = native_word_output(module, k) {
                native.wgsl_elem()
            } else if output_shares_words_for(module, k, shader_f16) {
                // Elements that share words are stored by atomic or.
                "atomic<u32>"
            } else {
                "u32"
            };
            let _ = writeln!(
                out,
                "@group(0) @binding({}) var<storage, read_write> out{k}: array<{element}>;",
                output_binding(module, k)
            );
        }
    }
    for pack_idx in 0..packs.len() {
        let _ = writeln!(
            out,
            "@group(0) @binding({}) var<storage, read> {}: array<u32>;",
            packed_binding(pack_idx),
            packed_buffer_name(pack_idx),
        );
    }
    for (index, port) in manifest.inputs.iter().enumerate() {
        if packs.iter().any(|group| group.contains(&index)) {
            continue;
        }
        if textured.contains(&index) {
            let tex_ty = match port.shape() {
                Shape::Grid => "texture_2d<f32>",
                Shape::Volume if input_is_2d_array(module, index, &uses) => "texture_2d_array<f32>",
                Shape::Volume => "texture_3d<f32>",
                Shape::Rows => unreachable!("rows inputs are never textured"),
            };
            let _ = writeln!(
                out,
                "@group(0) @binding({}) var in{index}: {tex_ty};",
                INPUT_BINDING + index as u32,
            );
            continue;
        }
        // A memory's binding is read-write.
        let access = if manifest.memories.contains(&port.name) {
            "read_write"
        } else {
            "read"
        };
        let elem = native_f16_input(module, index, packs, textured, shader_f16, &parts)
            .map(NativeF16Binding::wgsl_elem)
            .or_else(|| {
                native_word_input(module, index, packs, textured, &parts)
                    .map(NativeWordBinding::wgsl_elem)
            })
            .unwrap_or("u32");
        let _ = writeln!(
            out,
            "@group(0) @binding({}) var<storage, {access}> in{index}: array<{elem}>;",
            INPUT_BINDING + index as u32,
        );
    }
    if samplers.clamp {
        let _ = writeln!(
            out,
            "@group(0) @binding({SAMPLER_CLAMP_BINDING}) var samp_clamp: sampler;"
        );
    }
    if samplers.repeat {
        let _ = writeln!(
            out,
            "@group(0) @binding({SAMPLER_REPEAT_BINDING}) var samp_repeat: sampler;"
        );
    }
    if samplers.aniso_clamp {
        let _ = writeln!(
            out,
            "@group(0) @binding({SAMPLER_ANISO_CLAMP_BINDING}) var samp_aniso_clamp: sampler;"
        );
    }
    if samplers.aniso_repeat {
        let _ = writeln!(
            out,
            "@group(0) @binding({SAMPLER_ANISO_REPEAT_BINDING}) var samp_aniso_repeat: sampler;"
        );
    }
    out.push('\n');
    let structs_used = used_structs(module);
    for (index, &used) in structs_used.iter().enumerate() {
        if used {
            let _ = writeln!(out, "{}", struct_decl(module, index));
        }
    }
    let _ = writeln!(
        out,
        "fn key_down(code: i32) -> bool {{
    let ok = code >= 0 && code <= 255;
    let c = u32(clamp(code, 0, 255));
    let word = bitcast<u32>(ctx[2u + (c >> 7u)][(c >> 5u) & 3u]);
    return ok && (((word >> (c & 31u)) & 1u) == 1u);
}}
fn typed_at(k: i32) -> i32 {{
    let ok = k >= 0 && k <= 31;
    let c = u32(clamp(k, 0, 31));
    return select(0, bitcast<i32>(ctx[8u + (c >> 2u)][c & 3u]), ok);
}}
fn stick_at(which: i32) -> vec2<f32> {{
    if (which == 0) {{ return ctx[6].xy; }}
    if (which == 1) {{ return ctx[6].zw; }}
    if (which == 2) {{ return ctx[7].xy; }}
    return vec2<f32>(0.0, 0.0);
}}
fn button_down(code: i32) -> bool {{
    let ok = code >= 0 && code <= 23;
    let c = u32(clamp(code, 0, 23));
    return ok && (((u32(ctx[0].w) >> c) & 1u) == 1u);
}}
// A Float to an Int the way the reference converts it: truncated
// toward zero, saturating at the ends of the range, and zero for what
// is not a number. WGSL's own `i32(x)` clamps the float and not the
// integer, so two to the thirty-first comes out as 2147483520, and it
// leaves not-a-number to the driver — which answered the other end of
// the range.
fn to_int(x: f32) -> i32 {{
    // Not a number is the ones exponent with something in the
    // mantissa, tested on the word: `x != x` is what a compiler told
    // there are no NaNs folds to false, and this one is told that.
    let nan = is_nan(x);
    let hi = x >= 2147483648.0;
    let lo = x <= -2147483648.0;
    let safe = select(x, 0.0, nan || hi || lo);
    return select(select(select(i32(safe), -2147483648, lo), 2147483647, hi), 0, nan);
}}"
    );
    emit_float_helpers(out);
    // This invocation's element (set by `main`), its failure code (`0u` = ok,
    // `1u..=3u` = pending element failure, `4u` = already published / suppressed
    // by run work limit or group taint), and its work count.
    out.push_str(
        "var<private> current: u32;\nvar<private> fail_code: u32;\nvar<private> work: u32;\n",
    );
    // The next work count that needs a look: the end of the block or one
    // past the budget, so an iteration costs one add and one compare.
    let budget = manifest.budget;
    let _ = writeln!(
        out,
        "var<private> next_look: u32;
var<private> looked: u32;
fn begin_work() {{
    work = 0u;
    looked = 0u;
    next_look = {}u;
}}",
        entelechy_ir::WORK_BLOCK.min(budget + 1)
    );
    if can_fail(module) {
        // An invocation records only its first failure, where the
        // reference stops, into a single private `fail_code` so checked
        // arithmetic stays branchless and atomic-free; `flush_fail` publishes
        // `1u..=3u` once per element at the entry epilogue and sets `4u` so
        // later elements in a scan or tile loop cannot overwrite it.
        let _ = writeln!(
            out,
            "struct Failure {{ word: atomic<u32>, blocks: atomic<u32>, limit: u32, left: atomic<u32>, total: atomic<u32> }}
@group(0) @binding({FAILURE_BINDING}) var<storage, read_write> failure: Failure;
fn fail(code: u32) {{
    fail_code = select(fail_code, code, fail_code == 0u);
}}
fn fail_if(cond: bool, code: u32) {{
    fail_code = select(fail_code, code, cond && (fail_code == 0u));
}}
fn flush_fail() {{
    if (fail_code != 0u && fail_code <= 3u) {{
        atomicMax(&failure.word, 0xFFFFFFFFu - (current * 4u + fail_code));
        fail_code = 4u;
    }}
}}
// Hands the run the blocks this element filled; true once the run has
// passed its total, which the record's count says, not the element.
fn spend(blocks: u32) -> bool {{
    if (atomicAdd(&failure.blocks, blocks) + blocks <= failure.limit) {{
        return false;
    }}
    fail_code = select(fail_code, 4u, fail_code == 0u);
    return true;
}}"
        );
        if module.accounted() {
            // `Op::Look`: past the budget the element fails; otherwise the
            // blocks since the last look go to the run's total, and past
            // the run's limit the count is pinned past the budget.
            let _ = writeln!(
                out,
                "fn look() -> bool {{
    if (work < next_look) {{
        return false;
    }}
    if (work > {budget}u) {{
        fail({FAILED_BUDGET}u);
        return true;
    }}
    if (spend((work >> {shift}u) - (looked >> {shift}u))) {{
        work = {past}u;
        return true;
    }}
    looked = work;
    next_look = min((work | {mask}u) + 1u, {past}u);
    return false;
}}
// What this invocation's finished elements ran short of their blocks,
// kept, and handed to the run's record in blocks and as it is.
var<private> owed: u32;
var<workgroup> leftover: atomic<u32>;
fn keep_left() {{
    owed = owed + (work & {mask}u);
    if (owed >= {handed}u) {{
        settle_left();
    }}
}}
fn settle_left() {{
    if (owed > 0u) {{
        spend(owed >> {shift}u);
        atomicAdd(&failure.left, owed & {mask}u);
        owed = 0u;
    }}
}}",
                shift = entelechy_ir::WORK_BLOCK.trailing_zeros(),
                mask = entelechy_ir::WORK_BLOCK - 1,
                past = budget + 1,
                handed = 64 * entelechy_ir::WORK_BLOCK,
            );
        }
        out.push_str(CHECKED_HELPERS);
        if longs == Longs::Native {
            out.push_str(CHECKED_MUL_I64);
        } else {
            out.push_str(CHECKED_MUL_I32);
        }
        emit_checked_vector_helpers(out);
    } else {
        out.push_str("fn fail(code: u32) {}\nfn fail_if(cond: bool, code: u32) {}\n");
    }
    if module.holds(Type::Long) {
        if longs == Longs::Pairs {
            out.push_str(LONG_PAIR_HELPERS);
        } else {
            out.push_str(LONG_HELPERS);
            out.push_str(LONG_WORDS);
        }
    }
    for (index, port) in manifest.inputs.iter().enumerate() {
        let element = port.element();
        let slot = CONTEXT_HEAD + index;
        if textured.contains(&index) {
            let swizzle = match element {
                Type::Float => ".x",
                Type::Vec2 => ".xy",
                Type::Vec4 => "",
                other => unreachable!("unexpected textured element {other:?}"),
            };
            let ty = wgsl_type(element);
            match port.shape() {
                Shape::Grid => {
                    let _ = writeln!(
                        out,
                        "fn texel_in{index}(x: u32, y: u32) -> {ty} {{
    return textureLoad(in{index}, vec2<i32>(i32(x), i32(y)), 0){swizzle};
}}
fn at_in{index}(c: vec2<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let x = min(u32(select(floor(c.x), 0.0, is_nan(c.x))), w - 1u);
    let y = min(u32(select(floor(c.y), 0.0, is_nan(c.y))), h - 1u);
    return texel_in{index}(x, y);
}}
fn load_in{index}(index: u32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    return texel_in{index}(index % w, index / w);
}}"
                    );
                }
                Shape::Volume => {
                    let load_expr = if input_is_2d_array(module, index, &uses) {
                        format!(
                            "textureLoad(in{index}, vec2<i32>(i32(x), i32(y)), i32(z), 0){swizzle}"
                        )
                    } else {
                        format!(
                            "textureLoad(in{index}, vec3<i32>(i32(x), i32(y), i32(z)), 0){swizzle}"
                        )
                    };
                    let _ = writeln!(
                        out,
                        "fn texel_in{index}(x: u32, y: u32, z: u32) -> {ty} {{
    return {load_expr};
}}
fn at_in{index}(c: vec3<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let x = min(u32(select(floor(c.x), 0.0, is_nan(c.x))), w - 1u);
    let y = min(u32(select(floor(c.y), 0.0, is_nan(c.y))), h - 1u);
    let z = min(u32(select(floor(c.z), 0.0, is_nan(c.z))), d - 1u);
    return texel_in{index}(x, y, z);
}}
fn load_in{index}(index: u32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let row = index / w;
    return texel_in{index}(index % w, row % h, row / h);
}}"
                    );
                }
                Shape::Rows => unreachable!("rows inputs are never textured"),
            }
        } else if let Some(native) =
            native_f16_input(module, index, packs, textured, shader_f16, &parts)
        {
            // Native hardware `f16` storage array load (`array<f16>` / `array<vec2<f16>>` / `array<vec4<f16>>`).
            let body = native_f16_load_body(module, &format!("in{index}"), element, native);
            let _ = writeln!(
                out,
                "fn load_in{index}(index: u32) -> {} {{\n{body}\n}}",
                wgsl_type(element)
            );
        } else if let Some(native) = native_word_input(module, index, packs, textured, &parts) {
            let body = native_word_load_body(module, &format!("in{index}"), element, native);
            let _ = writeln!(
                out,
                "fn load_in{index}(index: u32) -> {} {{\n{body}\n}}",
                wgsl_type(element)
            );
        } else {
            // Words per element, or bytes for a narrow input.
            let encoding = input_encoding(module, index);
            let (buffer, offset) = input_source(module, packs, index, encoding);
            let body = if encoding == Encoding::F16
                && matches!(element, Type::Vec2 | Type::Vec4)
                && offset.is_empty()
            {
                // Word-aligned `Vec2 as f16` / `Vec4 as f16` fallback via single-instruction
                // core WGSL `unpack2x16float` on adapters without `SHADER_F16`.
                if element == Type::Vec2 {
                    format!("    return unpack2x16float({buffer}[index]);")
                } else {
                    format!(
                        "    let w = index * 2u;\n    return vec4<f32>(unpack2x16float({buffer}[w]), unpack2x16float({buffer}[w + 1u]));"
                    )
                }
            } else {
                let stride = if encoding == Encoding::Word {
                    port.ty.schema.value_words()
                } else {
                    port.ty.schema.element_bytes()
                };
                let (expr, _) = load_expr(
                    module,
                    element,
                    &buffer,
                    &format!("({offset}b)"),
                    0,
                    encoding,
                );
                format!("    let b = index * {stride}u;\n    return {expr};")
            };
            let _ = writeln!(
                out,
                "fn load_in{index}(index: u32) -> {} {{\n{body}\n}}",
                wgsl_type(element)
            );
        }
        // The linear index of an address, each axis floored (NaN counts as
        // zero) and clamped into the input's extent as an integer: `u32()`
        // saturates, and `min` keeps the last element.
        let _ = match port.shape() {
            Shape::Rows => writeln!(
                out,
                "fn index_in{index}(i: i32) -> u32 {{
    return u32(clamp(i, 0i, i32(bitcast<u32>(ctx[{slot}].x)) - 1i));
}}"
            ),
            Shape::Grid => writeln!(
                out,
                "fn index_in{index}(c: vec2<f32>) -> u32 {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let x = min(u32(select(floor(c.x), 0.0, is_nan(c.x))), w - 1u);
    let y = min(u32(select(floor(c.y), 0.0, is_nan(c.y))), h - 1u);
    return y * w + x;
}}"
            ),
            Shape::Volume => writeln!(
                out,
                "fn index_in{index}(c: vec3<f32>) -> u32 {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let x = min(u32(select(floor(c.x), 0.0, is_nan(c.x))), w - 1u);
    let y = min(u32(select(floor(c.y), 0.0, is_nan(c.y))), h - 1u);
    let z = min(u32(select(floor(c.z), 0.0, is_nan(c.z))), d - 1u);
    return (z * h + y) * w + x;
}}"
            ),
        };
    }
    // The exact truncated float remainder (WGSL's `%` rounds the
    // quotient first): `fma` keeps it exact, and a wrong-signed result
    // is corrected by one divisor.
    for ty in [Type::Float, Type::Vec2, Type::Vec3, Type::Vec4] {
        let name = wgsl_type(ty);
        let _ = writeln!(
            out,
            "fn fmod_{}(x: {name}, y: {name}) -> {name} {{
    let q = trunc(x / y);
    let r = fma(-q, y, x);
    let wrong = (r != {name}(0.0)) & ((r < {name}(0.0)) != (x < {name}(0.0)));
    return select(r, r + sign(x) * abs(y), wrong);
}}",
            ty.components().unwrap_or(1)
        );
    }
    // Dividends the compiler cannot narrow (see `OPAQUE_ONE`).
    let _ = writeln!(
        out,
        "fn whole_i32(x: i32) -> i32 {{ return x * i32({OPAQUE_ONE}); }}
fn whole_u32(x: u32) -> u32 {{ return x * u32({OPAQUE_ONE}); }}
fn whole_v2(x: vec2<i32>) -> vec2<i32> {{ return x * i32({OPAQUE_ONE}); }}
fn whole_v3(x: vec3<i32>) -> vec3<i32> {{ return x * i32({OPAQUE_ONE}); }}
fn whole_v4(x: vec4<i32>) -> vec4<i32> {{ return x * i32({OPAQUE_ONE}); }}"
    );
    // Rotations by a runtime count (a shift by the width is invalid),
    // the high half of a 64-bit product from 16-bit halves, and unsigned
    // division through the signed one: native `u32 / u32` is wrong on
    // Metal for dividends with the top bit set.
    let _ = writeln!(
        out,
        "fn rotl_i32(x: i32, n: i32) -> i32 {{
    let k = u32(n) & 31u;
    return select(x, i32((u32(x) << k) | (u32(x) >> (32u - k))), k != 0u);
}}
fn rotr_i32(x: i32, n: i32) -> i32 {{
    let k = u32(n) & 31u;
    return select(x, i32((u32(x) >> k) | (u32(x) << (32u - k))), k != 0u);
}}
fn umulhi_u32(a: u32, b: u32) -> u32 {{
    let al = a & 0xFFFFu;
    let ah = a >> 16u;
    let bl = b & 0xFFFFu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
}}
fn mulhi_i32(a: i32, b: i32) -> i32 {{
    let u = umulhi_u32(u32(a), u32(b));
    return i32(u - select(0u, u32(b), a < 0i) - select(0u, u32(a), b < 0i));
}}
fn udiv_u32(narrow: u32, b: u32) -> u32 {{
    let a = whole_u32(narrow);
    if (b >= 0x80000000u) {{ return select(0u, 1u, a >= b); }}
    if (a < 0x80000000u) {{ return u32(i32(a) / i32(b)); }}
    var q = u32(i32(a >> 1u) / i32(b)) << 1u;
    if (a - q * b >= b) {{ q = q + 1u; }}
    return q;
}}
fn urem_u32(a: u32, b: u32) -> u32 {{
    return a - udiv_u32(a, b) * b;
}}"
    );
    if any_narrow(module) {
        emit_encodings(out);
    }
    emit_mixers(out, module, &structs_used);
    if uses.any {
        emit_filter_axis_helpers(out);
    }
    for (index, port) in manifest.inputs.iter().enumerate() {
        let is_textured = textured.contains(&index);
        emit_linear(out, module, index, port, is_textured);
        if uses.any {
            emit_filtered(
                out,
                module,
                index,
                port,
                is_textured,
                &uses,
                float32_filterable,
            );
        }
        if manifest.memories.contains(&port.name) {
            let native_mem = native_f16_input(module, index, packs, textured, shader_f16, &parts);
            let native_word = native_word_input(module, index, packs, textured, &parts);
            emit_memory_writer(out, module, index, port, native_mem, native_word);
        }
    }
    out.push('\n');
}

/// Whether a type is all floats, so it can be interpolated.
pub(crate) fn all_floats(module: &Module, ty: Type) -> bool {
    match ty {
        Type::Float
        | Type::Vec2
        | Type::Vec3
        | Type::Vec4
        | Type::Mat2
        | Type::Mat3
        | Type::Mat4 => true,
        Type::Struct(index) => module.structs[index as usize]
            .fields
            .iter()
            .all(|field| all_floats(module, field.ty)),
        _ => false,
    }
}

/// `mix` over a type: WGSL's for scalars and vectors, per column for
/// matrices, generated `mix_S{k}` for float structs.
pub(crate) fn mix_call(module: &Module, ty: Type, a: &str, b: &str, t: &str) -> String {
    match ty {
        Type::Struct(index) => format!("mix_S{index}({a}, {b}, {t})"),
        _ if ty.order().is_some() => per_column(ty, |c| format!("mix({a}[{c}], {b}[{c}], {t})")),
        _ => {
            let _ = module;
            format!("mix({a}, {b}, {t})")
        }
    }
}

/// Marks every struct index in `module.structs` transitively referenced by
/// the manifest ports, parameters, or any function body, so dead structs
/// imported from shared modules are omitted from the WGSL preamble.
fn used_structs(module: &Module) -> Vec<bool> {
    let mut used = vec![false; module.structs.len()];
    let mut stack = Vec::new();
    let mark = |ty: Type, used: &mut [bool], stack: &mut Vec<usize>| {
        if let Type::Struct(index) = ty {
            let idx = index as usize;
            if idx < used.len() && !used[idx] {
                used[idx] = true;
                stack.push(idx);
            }
        }
    };
    fn walk_body(body: &[Instruction], used: &mut [bool], stack: &mut Vec<usize>) {
        for instruction in body {
            if let Type::Struct(index) = instruction.ty {
                let idx = index as usize;
                if idx < used.len() && !used[idx] {
                    used[idx] = true;
                    stack.push(idx);
                }
            }
            for block in instruction.op.blocks() {
                walk_body(&block.body, used, stack);
            }
        }
    }
    for port in &module.manifest.inputs {
        mark(port.element(), &mut used, &mut stack);
    }
    for port in &module.manifest.outputs {
        mark(port.element(), &mut used, &mut stack);
    }
    for param in &module.manifest.params {
        mark(param.ty, &mut used, &mut stack);
    }
    for function in module
        .functions
        .iter()
        .chain([&module.entry])
        .chain(module.merge.iter())
        .chain(module.init.iter())
    {
        for &arg in &function.args {
            mark(arg, &mut used, &mut stack);
        }
        walk_body(&function.body, &mut used, &mut stack);
    }
    while let Some(idx) = stack.pop() {
        for field in &module.structs[idx].fields {
            mark(field.ty, &mut used, &mut stack);
        }
    }
    used
}

/// Emits `mix_S{k}` for every used float struct, in table order (nested
/// first).
pub(crate) fn emit_mixers(out: &mut String, module: &Module, structs_used: &[bool]) {
    for (index, def) in module.structs.iter().enumerate() {
        if !structs_used[index] || !all_floats(module, Type::Struct(index as u32)) {
            continue;
        }
        let fields = def
            .fields
            .iter()
            .enumerate()
            .map(|(k, field)| {
                mix_call(
                    module,
                    field.ty,
                    &format!("a{}", field_path(module, index as u32, k)),
                    &format!("b{}", field_path(module, index as u32, k)),
                    "t",
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "fn mix_S{index}(a: S{index}, b: S{index}, t: f32) -> S{index} {{ return S{index}({fields}); }}"
        );
    }
}

/// Emits a memory's `store_in{i}(index, v)` and `inside_in{i}(c)`, the
/// latter true for a floored address inside it (never NaN); a `put`
/// outside is dropped.
pub(crate) fn emit_memory_writer(
    out: &mut String,
    module: &Module,
    index: usize,
    port: &entelechy_ir::Port,
    native_f16: Option<NativeF16Binding>,
    native_word: Option<NativeWordBinding>,
) {
    let element = port.element();
    let slot = CONTEXT_HEAD + index;
    let encoding = input_encoding(module, index);
    let body = if let Some(binding) = native_f16 {
        native_f16_store_body(module, &format!("in{index}"), element, binding)
    } else if let Some(binding) = native_word {
        native_word_store_body(module, &format!("in{index}"), element, binding)
    } else if encoding == Encoding::Word {
        let stride = port.ty.schema.value_words();
        let mut stores = Vec::new();
        store_lines(module, element, "v", 0, &mut stores);
        format!(
            "    let b = index * {stride}u;\n{}",
            stores.join("\n").replace("out0[", &format!("in{index}["))
        )
    } else {
        // A scan runs in one invocation, so a narrow scalar is written by
        // read-modify-write of its word.
        let schema = &port.ty.schema;
        let mask = if encoding.bytes() == 1 {
            "0xFFu"
        } else {
            "0xFFFFu"
        };
        let mut scalars = Vec::new();
        scalar_paths(module, element, "v", &mut scalars);
        let mut lines = vec![format!("    let b = index * {}u;", schema.element_bytes())];
        for (s, (path, kind)) in scalars.iter().enumerate() {
            let offset = schema.offsets()[s];
            let raw = scalar_encode(encoding, *kind, path);
            lines.push(format!(
                "    {{ let at = b + {offset}u; let shift = (at & 3u) * 8u; in{index}[at >> 2u] = (in{index}[at >> 2u] & ~({mask} << shift)) | ({raw} << shift); }}"
            ));
        }
        lines.join("\n")
    };
    let _ = writeln!(
        out,
        "fn store_in{index}(index: u32, v: {}) {{\n{body}\n}}",
        wgsl_type(element)
    );
    let _ = match port.shape() {
        Shape::Rows => writeln!(
            out,
            "fn inside_in{index}(i: i32) -> bool {{ return i >= 0i && i < i32(bitcast<u32>(ctx[{slot}].x)); }}"
        ),
        Shape::Grid => writeln!(
            out,
            "fn inside_in{index}(c: vec2<f32>) -> bool {{
    let x = floor(c.x);
    let y = floor(c.y);
    return x >= 0.0 && x < f32(bitcast<u32>(ctx[{slot}].x)) && y >= 0.0 && y < f32(bitcast<u32>(ctx[{slot}].y));
}}"
        ),
        Shape::Volume => writeln!(
            out,
            "fn inside_in{index}(c: vec3<f32>) -> bool {{
    let x = floor(c.x);
    let y = floor(c.y);
    let z = floor(c.z);
    return x >= 0.0 && x < f32(bitcast<u32>(ctx[{slot}].x)) && y >= 0.0 && y < f32(bitcast<u32>(ctx[{slot}].y)) && z >= 0.0 && z < f32(bitcast<u32>(ctx[{slot}].z));
}}"
        ),
    };
}

/// Emits `linear_in{i}(c)`: the input interpolated at a fractional
/// position, element centers at half-integers, clamped at the edges.
pub(crate) fn emit_linear(
    out: &mut String,
    module: &Module,
    index: usize,
    port: &entelechy_ir::Port,
    is_textured: bool,
) {
    let element = port.element();
    if !all_floats(module, element) {
        return;
    }
    let slot = CONTEXT_HEAD + index;
    let ty = wgsl_type(element);
    let load = |x: &str, y: &str, z: &str| {
        if is_textured {
            match port.shape() {
                Shape::Grid => format!("texel_in{index}({x}, {y})"),
                Shape::Volume => format!("texel_in{index}({x}, {y}, {z})"),
                Shape::Rows => unreachable!("rows inputs are never textured"),
            }
        } else {
            format!("load_in{index}((({z}) * u32(h) + ({y})) * u32(w) + ({x}))")
        }
    };
    let mix = |a: String, b: String, t: &str| mix_call(module, element, &a, &b, t);
    match port.shape() {
        Shape::Rows => {
            let _ = writeln!(
                out,
                "fn linear_in{index}(c: f32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = 1u;
    let t = select(c - 0.5, -1.0, is_nan(c));
    let lower = min(u32(max(floor(t), 0.0)), w - 1u);
    let upper = min(lower + 1u, w - 1u);
    let f = select(clamp(t - floor(t), 0.0, 1.0), 0.0, (t < 0.0) || (lower == (w - 1u)));
    return {};
}}",
                mix(load("lower", "0u", "0u"), load("upper", "0u", "0u"), "f")
            );
        }
        Shape::Grid => {
            let _ = writeln!(
                out,
                "fn linear_in{index}(c: vec2<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let t = select(c - vec2<f32>(0.5, 0.5), vec2<f32>(-1.0, -1.0), is_nan2(c));
    let last = vec2<u32>(w - 1u, h - 1u);
    let lower = min(vec2<u32>(max(floor(t), vec2<f32>(0.0, 0.0))), last);
    let upper = min(lower + vec2<u32>(1u, 1u), last);
    let f = select(clamp(t - floor(t), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), vec2<f32>(0.0, 0.0), (t < vec2<f32>(0.0, 0.0)) | (lower == last));
    let x0 = lower.x; let x1 = upper.x; let y0 = lower.y; let y1 = upper.y;
    let top = {};
    let bottom = {};
    return {};
}}",
                mix(load("x0", "y0", "0u"), load("x1", "y0", "0u"), "f.x"),
                mix(load("x0", "y1", "0u"), load("x1", "y1", "0u"), "f.x"),
                mix("top".into(), "bottom".into(), "f.y")
            );
        }
        Shape::Volume => {
            let _ = writeln!(
                out,
                "fn linear_in{index}(c: vec3<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let t = select(c - vec3<f32>(0.5, 0.5, 0.5), vec3<f32>(-1.0, -1.0, -1.0), is_nan3(c));
    let last = vec3<u32>(w - 1u, h - 1u, d - 1u);
    let lower = min(vec3<u32>(max(floor(t), vec3<f32>(0.0, 0.0, 0.0))), last);
    let upper = min(lower + vec3<u32>(1u, 1u, 1u), last);
    let f = select(clamp(t - floor(t), vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0)), vec3<f32>(0.0, 0.0, 0.0), (t < vec3<f32>(0.0, 0.0, 0.0)) | (lower == last));
    let x0 = lower.x; let x1 = upper.x; let y0 = lower.y; let y1 = upper.y; let z0 = lower.z; let z1 = upper.z;
    let near_top = {};
    let near_bottom = {};
    let far_top = {};
    let far_bottom = {};
    let near = {};
    let far = {};
    return {};
}}",
                mix(load("x0", "y0", "z0"), load("x1", "y0", "z0"), "f.x"),
                mix(load("x0", "y1", "z0"), load("x1", "y1", "z0"), "f.x"),
                mix(load("x0", "y0", "z1"), load("x1", "y0", "z1"), "f.x"),
                mix(load("x0", "y1", "z1"), load("x1", "y1", "z1"), "f.x"),
                mix("near_top".into(), "near_bottom".into(), "f.y"),
                mix("far_top".into(), "far_bottom".into(), "f.y"),
                mix("near".into(), "far".into(), "f.z")
            );
        }
    }
}

/// Shared WGSL helpers for filtered sampling (`at_repeat`, `lod`, and `ddx/ddy`).
fn emit_filter_axis_helpers(out: &mut String) {
    let _ = writeln!(
        out,
        "struct AxisTap {{ lo: u32, hi: u32, f: f32 }}
fn filter_axis(c: f32, n: u32, repeat: bool) -> AxisTap {{
    if (n <= 1u || is_nan(c)) {{
        return AxisTap(0u, 0u, 0.0);
    }}
    let t = c - 0.5;
    if (repeat) {{
        if ((bitcast<u32>(c) & 0x7FFFFFFFu) >= 0x7F800000u) {{
            return AxisTap(0u, 0u, 0.0);
        }}
        let nf = f32(n);
        let raw = t - floor(t / nf) * nf;
        let w = select(0.0, raw, raw >= 0.0 && raw < nf);
        let lo = min(u32(floor(w)), n - 1u);
        let hi = select(lo + 1u, 0u, lo + 1u >= n);
        let f = clamp(w - floor(w), 0.0, 1.0);
        return AxisTap(lo, hi, f);
    }}
    let max_i = f32(n - 1u);
    if (t <= 0.0) {{ return AxisTap(0u, 0u, 0.0); }}
    if (t >= max_i) {{ return AxisTap(n - 1u, n - 1u, 0.0); }}
    let lo = u32(floor(t));
    let hi = min(lo + 1u, n - 1u);
    let f = clamp(t - floor(t), 0.0, 1.0);
    return AxisTap(lo, hi, f);
}}
fn clean_grad(g: vec2<f32>) -> vec2<f32> {{
    let bad = (bitcast<vec2<u32>>(g) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);
    return select(g, vec2<f32>(0.0, 0.0), bad);
}}
fn clean_repeat2(c: vec2<f32>) -> vec2<f32> {{
    let bad = (bitcast<vec2<u32>>(c) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);
    return select(c, vec2<f32>(0.5, 0.5), bad);
}}
fn clean_repeat3(c: vec3<f32>) -> vec3<f32> {{
    let bad = (bitcast<vec2<u32>>(c.xy) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);
    return vec3<f32>(select(c.xy, vec2<f32>(0.5, 0.5), bad), select(c.z, 0.0, is_nan(c.z)));
}}"
    );
}

/// Software anisotropic multi-tap fallback shared by 2D and 2D-array inputs.
fn emit_soft_aniso(out: &mut String, index: usize, ty: &str, is_array: bool) {
    let coord_ty = if is_array { "vec3<f32>" } else { "vec2<f32>" };
    let tap_expr = if is_array {
        "vec3<f32>(c.xy + major * t, c.z)"
    } else {
        "c + major * t"
    };
    let _ = writeln!(
        out,
        "fn soft_aniso_in{index}(c: {coord_ty}, ddx: vec2<f32>, ddy: vec2<f32>, repeat_xy: bool) -> {ty} {{
    let gx = clean_grad(ddx);
    let gy = clean_grad(ddy);
    let lx = length(gx);
    let ly = length(gy);
    var major = gy;
    var p_max = ly;
    var p_min = lx;
    if (lx >= ly) {{
        major = gx;
        p_max = lx;
        p_min = ly;
    }}
    var ratio = 1.0;
    if (p_min > 1e-6) {{
        ratio = min(p_max / p_min, 16.0);
    }} else if (p_max > 1.0) {{
        ratio = min(p_max, 16.0);
    }}
    let n_taps = clamp(u32(ceil(ratio)), 1u, 16u);
    var lod = 0.0;
    if (p_max > 1e-6) {{
        lod = max(log2(max(p_max / f32(n_taps), 1e-6)), 0.0);
    }}
    if (n_taps == 1u) {{
        return soft_lod_in{index}(c, lod, repeat_xy);
    }}
    var acc = {ty}(0.0);
    let inv_n = 1.0 / f32(n_taps);
    for (var k: u32 = 0u; k < n_taps; k = k + 1u) {{
        let t = (f32(k) + 0.5) * inv_n - 0.5;
        acc = acc + soft_lod_in{index}({tap_expr}, lod, repeat_xy);
    }}
    return acc * inv_n;
}}"
    );
}

/// Emits filtered sampling helpers (`repeat_in{i}`, `lod_*_in{i}`, `grad_*_in{i}`)
/// actually referenced by `Op::AtFiltered` on input `index`.
#[allow(clippy::too_many_arguments)]
fn emit_filtered(
    out: &mut String,
    module: &Module,
    index: usize,
    port: &entelechy_ir::Port,
    is_textured: bool,
    uses: &FilteredUses,
    float32_filterable: bool,
) {
    let need_repeat_2 = uses.repeat_2arg.contains(&index);
    let need_clamp_lod = uses.clamp_lod.contains(&index);
    let need_repeat_lod = uses.repeat_lod.contains(&index);
    let need_clamp_grad = uses.clamp_grad.contains(&index);
    let need_repeat_grad = uses.repeat_grad.contains(&index);
    if !(need_repeat_2 || need_clamp_lod || need_repeat_lod || need_clamp_grad || need_repeat_grad)
    {
        return;
    }
    let element = port.element();
    if !all_floats(module, element) {
        return;
    }
    let slot = CONTEXT_HEAD + index;
    let ty = wgsl_type(element);
    let filterable = is_textured && input_is_filterable(module, index, float32_filterable);
    let is_array = input_is_2d_array(module, index, uses);
    let swizzle = match element {
        Type::Float => ".x",
        Type::Vec2 => ".xy",
        Type::Vec4 => "",
        _ => "",
    };

    if need_repeat_2 {
        let load = |x: &str, y: &str, z: &str| {
            if is_textured {
                match port.shape() {
                    Shape::Grid => format!("texel_in{index}({x}, {y})"),
                    Shape::Volume => format!("texel_in{index}({x}, {y}, {z})"),
                    Shape::Rows => unreachable!("rows inputs are never textured"),
                }
            } else {
                format!("load_in{index}((({z}) * u32(h) + ({y})) * u32(w) + ({x}))")
            }
        };
        let mix = |a: String, b: String, t: &str| mix_call(module, element, &a, &b, t);
        match port.shape() {
            Shape::Rows => {
                let _ = writeln!(
                    out,
                    "fn repeat_in{index}(c: f32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = 1u;
    let ax = filter_axis(c, w, true);
    return {};
}}",
                    mix(load("ax.lo", "0u", "0u"), load("ax.hi", "0u", "0u"), "ax.f")
                );
            }
            Shape::Grid => {
                let hw_fast = if filterable {
                    format!(
                        "    let dims = textureDimensions(in{index});
    if (dims.x == w && dims.y == h) {{
        let cc = clean_repeat2(c);
        let uv = cc / vec2<f32>(f32(w), f32(h));
        return textureSampleLevel(in{index}, samp_repeat, uv, 0.0){swizzle};
    }}\n"
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "fn repeat_in{index}(c: vec2<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
{hw_fast}    let ax = filter_axis(c.x, w, true);
    let ay = filter_axis(c.y, h, true);
    let top = {};
    let bot = {};
    return {};
}}",
                    mix(
                        load("ax.lo", "ay.lo", "0u"),
                        load("ax.hi", "ay.lo", "0u"),
                        "ax.f"
                    ),
                    mix(
                        load("ax.lo", "ay.hi", "0u"),
                        load("ax.hi", "ay.hi", "0u"),
                        "ax.f"
                    ),
                    mix("top".into(), "bot".into(), "ay.f")
                );
            }
            Shape::Volume => {
                let hw_fast = if filterable && is_array {
                    format!(
                        "    let dims = textureDimensions(in{index});
    if (dims.x == w && dims.y == h) {{
        let cc = clean_repeat2(c.xy);
        let uv = cc / vec2<f32>(f32(w), f32(h));
        let az = filter_axis(c.z, d, false);
        let a = textureSampleLevel(in{index}, samp_repeat, uv, i32(az.lo), 0.0){swizzle};
        if (az.lo == az.hi || az.f <= 0.0) {{ return a; }}
        let b = textureSampleLevel(in{index}, samp_repeat, uv, i32(az.hi), 0.0){swizzle};
        return mix(a, b, az.f);
    }}\n"
                    )
                } else if filterable {
                    format!(
                        "    let cc = clean_repeat3(c);
    let uv = cc / vec3<f32>(f32(w), f32(h), f32(d));
    return textureSampleLevel(in{index}, samp_repeat, uv, 0.0){swizzle};\n"
                    )
                } else {
                    String::new()
                };
                if filterable && !is_array {
                    let _ = writeln!(
                        out,
                        "fn repeat_in{index}(c: vec3<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
{hw_fast}}}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "fn repeat_in{index}(c: vec3<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
{hw_fast}    let ax = filter_axis(c.x, w, true);
    let ay = filter_axis(c.y, h, true);
    let az = filter_axis(c.z, d, false);
    let near_top = {};
    let near_bot = {};
    let near = {};
    if (az.lo == az.hi || az.f <= 0.0) {{ return near; }}
    let far_top = {};
    let far_bot = {};
    let far = {};
    return {};
}}",
                        mix(
                            load("ax.lo", "ay.lo", "az.lo"),
                            load("ax.hi", "ay.lo", "az.lo"),
                            "ax.f"
                        ),
                        mix(
                            load("ax.lo", "ay.hi", "az.lo"),
                            load("ax.hi", "ay.hi", "az.lo"),
                            "ax.f"
                        ),
                        mix("near_top".into(), "near_bot".into(), "ay.f"),
                        mix(
                            load("ax.lo", "ay.lo", "az.hi"),
                            load("ax.hi", "ay.lo", "az.hi"),
                            "ax.f"
                        ),
                        mix(
                            load("ax.lo", "ay.hi", "az.hi"),
                            load("ax.hi", "ay.hi", "az.hi"),
                            "ax.f"
                        ),
                        mix("far_top".into(), "far_bot".into(), "ay.f"),
                        mix("near".into(), "far".into(), "az.f")
                    );
                }
            }
        }
    }

    let need_any_mip = need_clamp_lod || need_repeat_lod || need_clamp_grad || need_repeat_grad;
    if !need_any_mip || !is_textured {
        return;
    }

    // Emit software per-mip `textureLoad` helpers for non-filterable `Word`
    // textures (when `!float32_filterable`) and odd-sized padded BCn fallbacks.
    match port.shape() {
        Shape::Grid => {
            let _ = writeln!(
                out,
                "fn soft_level_in{index}(uv: vec2<f32>, level: u32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let mw = max(w0 >> level, 1u);
    let mh = max(h0 >> level, 1u);
    let ax = filter_axis(uv.x * f32(mw), mw, repeat_xy);
    let ay = filter_axis(uv.y * f32(mh), mh, repeat_xy);
    let lv = i32(level);
    let v00 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.lo)), lv){swizzle};
    let v10 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.lo)), lv){swizzle};
    let v01 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.hi)), lv){swizzle};
    let v11 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.hi)), lv){swizzle};
    return mix(mix(v00, v10, ax.f), mix(v01, v11, ax.f), ay.f);
}}
fn soft_lod_in{index}(c: vec2<f32>, lod: f32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let max_l = textureNumLevels(in{index}) - 1u;
    let clod = clamp(select(lod, 0.0, is_nan(lod)), 0.0, f32(max_l));
    let l0 = min(u32(floor(clod)), max_l);
    let l1 = min(l0 + 1u, max_l);
    let frac = clod - f32(l0);
    let uv = c / vec2<f32>(f32(w0), f32(h0));
    let a = soft_level_in{index}(uv, l0, repeat_xy);
    if (l0 == l1 || frac <= 0.0) {{ return a; }}
    return mix(a, soft_level_in{index}(uv, l1, repeat_xy), frac);
}}"
            );
            if need_clamp_grad || need_repeat_grad {
                emit_soft_aniso(out, index, &ty, false);
            }
            for (needed, name, samp, repeat_lit, is_rep) in [
                (need_clamp_lod, "lod_clamp", "samp_clamp", "false", false),
                (need_repeat_lod, "lod_repeat", "samp_repeat", "true", true),
            ] {
                if !needed {
                    continue;
                }
                if filterable {
                    let guard_cond = if is_rep {
                        "let bad = (bitcast<vec2<u32>>(c) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);\n    if (dims.x == w && dims.y == h && !any(bad)) {"
                    } else {
                        "if (dims.x == w && dims.y == h) {"
                    };
                    let cc_expr = if is_rep {
                        "c"
                    } else {
                        "select(c, vec2<f32>(0.0, 0.0), is_nan2(c))"
                    };
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec2<f32>, lod: f32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let dims = textureDimensions(in{index});
    {guard_cond}
        let cc = {cc_expr};
        let uv = cc / vec2<f32>(f32(w), f32(h));
        let clod = select(max(lod, 0.0), 0.0, is_nan(lod));
        return textureSampleLevel(in{index}, {samp}, uv, clod){swizzle};
    }}
    return soft_lod_in{index}(c, lod, {repeat_lit});
}}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec2<f32>, lod: f32) -> {ty} {{
    return soft_lod_in{index}(c, lod, {repeat_lit});
}}"
                    );
                }
            }
            for (needed, name, samp, repeat_lit, is_rep) in [
                (
                    need_clamp_grad,
                    "grad_clamp",
                    "samp_aniso_clamp",
                    "false",
                    false,
                ),
                (
                    need_repeat_grad,
                    "grad_repeat",
                    "samp_aniso_repeat",
                    "true",
                    true,
                ),
            ] {
                if !needed {
                    continue;
                }
                if filterable {
                    let guard_cond = if is_rep {
                        "let bad = (bitcast<vec2<u32>>(c) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);\n    if (dims.x == w && dims.y == h && !any(bad)) {"
                    } else {
                        "if (dims.x == w && dims.y == h) {"
                    };
                    let cc_expr = if is_rep {
                        "c"
                    } else {
                        "select(c, vec2<f32>(0.0, 0.0), is_nan2(c))"
                    };
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let dims = textureDimensions(in{index});
    {guard_cond}
        let inv = vec2<f32>(1.0 / f32(w), 1.0 / f32(h));
        let cc = {cc_expr};
        return textureSampleGrad(in{index}, {samp}, cc * inv, clean_grad(ddx) * inv, clean_grad(ddy) * inv){swizzle};
    }}
    return soft_aniso_in{index}(c, ddx, ddy, {repeat_lit});
}}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> {ty} {{
    return soft_aniso_in{index}(c, ddx, ddy, {repeat_lit});
}}"
                    );
                }
            }
        }
        Shape::Volume if is_array => {
            let _ = writeln!(
                out,
                "fn soft_level_in{index}(uv: vec2<f32>, z0: u32, z1: u32, fz: f32, level: u32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let mw = max(w0 >> level, 1u);
    let mh = max(h0 >> level, 1u);
    let ax = filter_axis(uv.x * f32(mw), mw, repeat_xy);
    let ay = filter_axis(uv.y * f32(mh), mh, repeat_xy);
    let lv = i32(level);
    let lz0 = i32(z0);
    let n00 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.lo)), lz0, lv){swizzle};
    let n10 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.lo)), lz0, lv){swizzle};
    let n01 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.hi)), lz0, lv){swizzle};
    let n11 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.hi)), lz0, lv){swizzle};
    let a = mix(mix(n00, n10, ax.f), mix(n01, n11, ax.f), ay.f);
    if (z0 == z1 || fz <= 0.0) {{ return a; }}
    let lz1 = i32(z1);
    let f00 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.lo)), lz1, lv){swizzle};
    let f10 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.lo)), lz1, lv){swizzle};
    let f01 = textureLoad(in{index}, vec2<i32>(i32(ax.lo), i32(ay.hi)), lz1, lv){swizzle};
    let f11 = textureLoad(in{index}, vec2<i32>(i32(ax.hi), i32(ay.hi)), lz1, lv){swizzle};
    let b = mix(mix(f00, f10, ax.f), mix(f01, f11, ax.f), ay.f);
    return mix(a, b, fz);
}}
fn soft_lod_in{index}(c: vec3<f32>, lod: f32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let d0 = bitcast<u32>(ctx[{slot}].z);
    let max_l = textureNumLevels(in{index}) - 1u;
    let clod = clamp(select(lod, 0.0, is_nan(lod)), 0.0, f32(max_l));
    let l0 = min(u32(floor(clod)), max_l);
    let l1 = min(l0 + 1u, max_l);
    let frac = clod - f32(l0);
    let uv = c.xy / vec2<f32>(f32(w0), f32(h0));
    let az = filter_axis(c.z, d0, false);
    let a = soft_level_in{index}(uv, az.lo, az.hi, az.f, l0, repeat_xy);
    if (l0 == l1 || frac <= 0.0) {{ return a; }}
    return mix(a, soft_level_in{index}(uv, az.lo, az.hi, az.f, l1, repeat_xy), frac);
}}"
            );
            if need_clamp_grad || need_repeat_grad {
                emit_soft_aniso(out, index, &ty, true);
            }
            for (needed, name, samp, repeat_lit, is_rep) in [
                (need_clamp_lod, "lod_clamp", "samp_clamp", "false", false),
                (need_repeat_lod, "lod_repeat", "samp_repeat", "true", true),
            ] {
                if !needed {
                    continue;
                }
                if filterable {
                    let guard_cond = if is_rep {
                        "let bad = (bitcast<vec2<u32>>(c.xy) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);\n    if (dims.x == w && dims.y == h && !any(bad)) {"
                    } else {
                        "if (dims.x == w && dims.y == h) {"
                    };
                    let cc_expr = if is_rep {
                        "c.xy"
                    } else {
                        "select(c.xy, vec2<f32>(0.0, 0.0), is_nan2(c.xy))"
                    };
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec3<f32>, lod: f32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let dims = textureDimensions(in{index});
    {guard_cond}
        let cc = {cc_expr};
        let uv = cc / vec2<f32>(f32(w), f32(h));
        let clod = select(max(lod, 0.0), 0.0, is_nan(lod));
        let az = filter_axis(c.z, d, false);
        let a = textureSampleLevel(in{index}, {samp}, uv, i32(az.lo), clod){swizzle};
        if (az.lo == az.hi || az.f <= 0.0) {{ return a; }}
        let b = textureSampleLevel(in{index}, {samp}, uv, i32(az.hi), clod){swizzle};
        return mix(a, b, az.f);
    }}
    return soft_lod_in{index}(c, lod, {repeat_lit});
}}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec3<f32>, lod: f32) -> {ty} {{
    return soft_lod_in{index}(c, lod, {repeat_lit});
}}"
                    );
                }
            }
            for (needed, name, samp, repeat_lit, is_rep) in [
                (
                    need_clamp_grad,
                    "grad_clamp",
                    "samp_aniso_clamp",
                    "false",
                    false,
                ),
                (
                    need_repeat_grad,
                    "grad_repeat",
                    "samp_aniso_repeat",
                    "true",
                    true,
                ),
            ] {
                if !needed {
                    continue;
                }
                if filterable {
                    let guard_cond = if is_rep {
                        "let bad = (bitcast<vec2<u32>>(c.xy) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);\n    if (dims.x == w && dims.y == h && !any(bad)) {"
                    } else {
                        "if (dims.x == w && dims.y == h) {"
                    };
                    let cc_expr = if is_rep {
                        "c.xy"
                    } else {
                        "select(c.xy, vec2<f32>(0.0, 0.0), is_nan2(c.xy))"
                    };
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec3<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let dims = textureDimensions(in{index});
    {guard_cond}
        let inv = vec2<f32>(1.0 / f32(w), 1.0 / f32(h));
        let cc = {cc_expr};
        let gdx = clean_grad(ddx) * inv;
        let gdy = clean_grad(ddy) * inv;
        let az = filter_axis(c.z, d, false);
        let a = textureSampleGrad(in{index}, {samp}, cc * inv, i32(az.lo), gdx, gdy){swizzle};
        if (az.lo == az.hi || az.f <= 0.0) {{ return a; }}
        let b = textureSampleGrad(in{index}, {samp}, cc * inv, i32(az.hi), gdx, gdy){swizzle};
        return mix(a, b, az.f);
    }}
    return soft_aniso_in{index}(c, ddx, ddy, {repeat_lit});
}}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec3<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> {ty} {{
    return soft_aniso_in{index}(c, ddx, ddy, {repeat_lit});
}}"
                    );
                }
            }
        }
        Shape::Volume => {
            // True 3D `texture_3d<f32>` mipmap chain (`lod` only; `grad` volumes are always `D2Array`).
            if !filterable || need_repeat_lod {
                let _ = writeln!(
                    out,
                    "fn soft_level_in{index}(uv: vec3<f32>, level: u32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let d0 = bitcast<u32>(ctx[{slot}].z);
    let mw = max(w0 >> level, 1u);
    let mh = max(h0 >> level, 1u);
    let md = max(d0 >> level, 1u);
    let ax = filter_axis(uv.x * f32(mw), mw, repeat_xy);
    let ay = filter_axis(uv.y * f32(mh), mh, repeat_xy);
    let az = filter_axis(uv.z * f32(md), md, false);
    let lv = i32(level);
    let n00 = textureLoad(in{index}, vec3<i32>(i32(ax.lo), i32(ay.lo), i32(az.lo)), lv){swizzle};
    let n10 = textureLoad(in{index}, vec3<i32>(i32(ax.hi), i32(ay.lo), i32(az.lo)), lv){swizzle};
    let n01 = textureLoad(in{index}, vec3<i32>(i32(ax.lo), i32(ay.hi), i32(az.lo)), lv){swizzle};
    let n11 = textureLoad(in{index}, vec3<i32>(i32(ax.hi), i32(ay.hi), i32(az.lo)), lv){swizzle};
    let near = mix(mix(n00, n10, ax.f), mix(n01, n11, ax.f), ay.f);
    if (az.lo == az.hi || az.f <= 0.0) {{ return near; }}
    let f00 = textureLoad(in{index}, vec3<i32>(i32(ax.lo), i32(ay.lo), i32(az.hi)), lv){swizzle};
    let f10 = textureLoad(in{index}, vec3<i32>(i32(ax.hi), i32(ay.lo), i32(az.hi)), lv){swizzle};
    let f01 = textureLoad(in{index}, vec3<i32>(i32(ax.lo), i32(ay.hi), i32(az.hi)), lv){swizzle};
    let f11 = textureLoad(in{index}, vec3<i32>(i32(ax.hi), i32(ay.hi), i32(az.hi)), lv){swizzle};
    let far = mix(mix(f00, f10, ax.f), mix(f01, f11, ax.f), ay.f);
    return mix(near, far, az.f);
}}
fn soft_lod_in{index}(c: vec3<f32>, lod: f32, repeat_xy: bool) -> {ty} {{
    let w0 = bitcast<u32>(ctx[{slot}].x);
    let h0 = bitcast<u32>(ctx[{slot}].y);
    let d0 = bitcast<u32>(ctx[{slot}].z);
    let max_l = textureNumLevels(in{index}) - 1u;
    let clod = clamp(select(lod, 0.0, is_nan(lod)), 0.0, f32(max_l));
    let l0 = min(u32(floor(clod)), max_l);
    let l1 = min(l0 + 1u, max_l);
    let frac = clod - f32(l0);
    let uv = c / vec3<f32>(f32(w0), f32(h0), f32(d0));
    let a = soft_level_in{index}(uv, l0, repeat_xy);
    if (l0 == l1 || frac <= 0.0) {{ return a; }}
    return mix(a, soft_level_in{index}(uv, l1, repeat_xy), frac);
}}"
                );
            }
            for (needed, name, samp, repeat_lit, is_rep) in [
                (need_clamp_lod, "lod_clamp", "samp_clamp", "false", false),
                (need_repeat_lod, "lod_repeat", "samp_repeat", "true", true),
            ] {
                if !needed {
                    continue;
                }
                if filterable {
                    if is_rep {
                        let _ = writeln!(
                            out,
                            "fn {name}_in{index}(c: vec3<f32>, lod: f32) -> {ty} {{
    let bad = (bitcast<vec2<u32>>(c.xy) & vec2<u32>(0x7FFFFFFFu)) >= vec2<u32>(0x7F800000u);
    if (any(bad)) {{
        return soft_lod_in{index}(c, lod, true);
    }}
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let cc = vec3<f32>(c.xy, select(c.z, 0.0, is_nan(c.z)));
    let uv = cc / vec3<f32>(f32(w), f32(h), f32(d));
    let clod = select(max(lod, 0.0), 0.0, is_nan(lod));
    return textureSampleLevel(in{index}, {samp}, uv, clod){swizzle};
}}"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "fn {name}_in{index}(c: vec3<f32>, lod: f32) -> {ty} {{
    let w = bitcast<u32>(ctx[{slot}].x);
    let h = bitcast<u32>(ctx[{slot}].y);
    let d = bitcast<u32>(ctx[{slot}].z);
    let cc = select(c, vec3<f32>(0.0, 0.0, 0.0), is_nan3(c));
    let uv = cc / vec3<f32>(f32(w), f32(h), f32(d));
    let clod = select(max(lod, 0.0), 0.0, is_nan(lod));
    return textureSampleLevel(in{index}, {samp}, uv, clod){swizzle};
}}"
                        );
                    }
                } else {
                    let _ = writeln!(
                        out,
                        "fn {name}_in{index}(c: vec3<f32>, lod: f32) -> {ty} {{
    return soft_lod_in{index}(c, lod, {repeat_lit});
}}"
                    );
                }
            }
        }
        Shape::Rows => unreachable!("rows inputs never use mipmaps"),
    }
}
