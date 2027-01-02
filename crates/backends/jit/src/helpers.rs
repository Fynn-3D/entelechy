//! C-ABI runtime helpers imported by JIT- and AOT-compiled Kernels.
//!
//! Provides Field sampling, bilinear/mipmap filtering, scan memory writes,
//! scatter emissions, input queries, bit-exact libm wrappers matching
//! `entelechy-cpu`, symbol tables, and [`Ctx`]/[`View`] byte offsets.

#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
use std::collections::HashMap;

use entelechy_abi::Domain;

use crate::{Ctx, View, failure};

// ---- Helpers the compiled code calls by symbol. Each resolves an
// input's address as the CPU interpreter does. ----

unsafe fn view<'a>(ctx: *const Ctx, input: u32) -> &'a View {
    unsafe { &*(*ctx).views.add(input as usize) }
}

/// Element `index` of a view as the Kernel's words, widened when it is
/// kept narrow.
unsafe fn copy_out(view: &View, index: usize, out: *mut u32) {
    let stride = view.stride as usize;
    if view.schema.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(view.words.add(index * stride), out, stride) };
        return;
    }
    let schema = unsafe { &*view.schema };
    let storage = unsafe { std::slice::from_raw_parts(view.words, view.len) };
    for k in 0..stride {
        unsafe { *out.add(k) = schema.load(storage, index, k) };
    }
}

/// The Kernel's words written as element `index` of a view's memory,
/// narrowed when it is kept narrow.
unsafe fn copy_in(view: &View, index: usize, value: *const u32) {
    let stride = view.stride as usize;
    let words = view.words.cast_mut();
    if view.schema.is_null() {
        // The pages the element spans marked where a word of it changes.
        let at = index * stride;
        let differs = (0..stride).any(|k| unsafe { *words.add(at + k) != *value.add(k) });
        if differs && !view.changed.is_null() {
            unsafe { &mut *view.changed }.pages.mark_words(at, stride);
        }
        unsafe { std::ptr::copy_nonoverlapping(value, words.add(at), stride) };
        return;
    }
    let schema = unsafe { &*view.schema };
    let storage = unsafe { std::slice::from_raw_parts_mut(words, view.len) };
    let elem_bytes = schema.element_bytes();
    let first_word = (index * elem_bytes) / 4;
    let last_word = (index * elem_bytes + elem_bytes.saturating_sub(1)) / 4;
    let span_words = last_word.saturating_sub(first_word) + 1;
    if !view.changed.is_null() && span_words <= 64 && last_word < view.len {
        let mut before = [0u32; 64];
        before[..span_words].copy_from_slice(&storage[first_word..=last_word]);
        for k in 0..stride {
            schema.store(storage, index, k, unsafe { *value.add(k) });
        }
        if storage[first_word..=last_word] != before[..span_words] {
            unsafe { &mut *view.changed }
                .pages
                .mark_words(first_word, span_words);
        }
    } else {
        for k in 0..stride {
            schema.store(storage, index, k, unsafe { *value.add(k) });
        }
        if !view.changed.is_null() && elem_bytes > 0 {
            unsafe { &mut *view.changed }
                .pages
                .mark_words(first_word, span_words);
        }
    }
}

/// `at` on rows: the index clamped into range.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_read_rows(
    ctx: *const Ctx,
    input: u32,
    i: i32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let count = (view.width as usize)
        .saturating_mul(view.height as usize)
        .saturating_mul(view.depth as usize);
    if count == 0 {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, view.stride as usize) };
        out_slice.fill(0);
        return;
    }
    let index = (i.max(0) as usize).min(count - 1);
    unsafe { copy_out(view, index, out) };
}

/// `sample`: this element's coordinates, clamped into the input.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_sample(
    ctx: *const Ctx,
    input: u32,
    x: u32,
    y: u32,
    z: u32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    if view.width == 0 || view.height == 0 || view.depth == 0 {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, view.stride as usize) };
        out_slice.fill(0);
        return;
    }
    let (cx, cy, cz) = (
        x.min(view.width - 1),
        y.min(view.height - 1),
        z.min(view.depth - 1),
    );
    let index = ((cz * view.height + cy) * view.width + cx) as usize;
    unsafe { copy_out(view, index, out) };
}

/// `at_linear`: the CPU interpreter's blend of the neighboring elements.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_linear(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let stride = view.stride as usize;
    if view.width == 0 || view.height == 0 || view.depth == 0 || stride == 0 {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, stride) };
        out_slice.fill(0);
        return;
    }
    let axis = |v: f32, limit: u32| -> (usize, usize, f32) {
        let (lower, upper, weight) = entelechy_rules::linear_axis(v, limit);
        (lower as usize, upper as usize, weight)
    };
    let (x0, x1, fx) = axis(x, view.width);
    let (y0, y1, fy) = axis(y, view.height);
    let (z0, z1, fz) = axis(z, view.depth);
    let (width, height) = (view.width as usize, view.height as usize);
    // An element of up to 64 words blends on the stack, a wider one on
    // the heap.
    let (mut sums_here, mut sums_heap, mut element_here, mut element_heap);
    let (sums, element): (&mut [f32], &mut [u32]) = if stride <= 64 {
        sums_here = [0.0f32; 64];
        element_here = [0u32; 64];
        (&mut sums_here[..stride], &mut element_here[..stride])
    } else {
        sums_heap = vec![0.0f32; stride];
        element_heap = vec![0u32; stride];
        (&mut sums_heap, &mut element_heap)
    };
    for (corner, weight) in [
        ((x0, y0, z0), (1.0 - fx) * (1.0 - fy) * (1.0 - fz)),
        ((x1, y0, z0), fx * (1.0 - fy) * (1.0 - fz)),
        ((x0, y1, z0), (1.0 - fx) * fy * (1.0 - fz)),
        ((x1, y1, z0), fx * fy * (1.0 - fz)),
        ((x0, y0, z1), (1.0 - fx) * (1.0 - fy) * fz),
        ((x1, y0, z1), fx * (1.0 - fy) * fz),
        ((x0, y1, z1), (1.0 - fx) * fy * fz),
        ((x1, y1, z1), fx * fy * fz),
    ] {
        if weight == 0.0 {
            continue;
        }
        let (cx, cy, cz) = corner;
        let index = (cz * height + cy) * width + cx;
        // Words kept whole are read in place; narrow ones are widened first.
        let words: &[u32] = if view.schema.is_null() {
            unsafe { std::slice::from_raw_parts(view.words.add(index * stride), stride) }
        } else {
            unsafe { copy_out(view, index, element.as_mut_ptr()) };
            element
        };
        for (slot, word) in sums.iter_mut().zip(words) {
            *slot += f32::from_bits(*word) * weight;
        }
    }
    for (k, v) in sums.iter().enumerate() {
        unsafe { *out.add(k) = v.to_bits() };
    }
}

/// `at_linear` (with lod or gradients) and `at_repeat`: shares the Host's exact
/// [`entelechy_abi::mip::sample_filtered`] implementation with the CPU backend.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_filtered(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    flags: u32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    out: *mut u32,
) {
    let view = unsafe { view(ctx, input) };
    let stride = view.stride as usize;
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, stride) };
    let repeat = (flags & 1) != 0;
    let mode = (flags >> 1) & 3;
    let lod = (mode == 1).then_some(a0);
    let grad = (mode == 2).then_some(([a0, a1], [a2, a3]));
    let domain = match view.shape {
        0 => Domain::Rows(view.width),
        1 => Domain::Grid(view.width, view.height),
        _ => Domain::Volume(view.width, view.height, view.depth),
    };
    if mode == 0 {
        let storage = unsafe { std::slice::from_raw_parts(view.words, view.len) };
        if view.schema.is_null() {
            entelechy_abi::mip::sample_mip0_wide(
                storage,
                stride,
                domain,
                [x, y, z],
                repeat,
                out_slice,
            );
        } else {
            let schema = unsafe { &*view.schema };
            entelechy_abi::mip::sample_mip0_raw(
                schema,
                storage,
                domain,
                [x, y, z],
                repeat,
                out_slice,
            );
        }
        return;
    }
    if !view.pyramid.is_null() {
        let pyramid = unsafe { &*view.pyramid };
        entelechy_abi::mip::sample_pyramid_words(
            pyramid,
            domain.shape(),
            [x, y, z],
            repeat,
            lod,
            grad,
            out_slice,
        );
        return;
    }
    let schema = if view.schema.is_null() {
        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; stride])
    } else {
        unsafe { (*view.schema).clone() }
    };
    let words = unsafe { std::slice::from_raw_parts(view.words, view.len) };
    let Ok(tmp) = entelechy_abi::FieldData::from_storage(schema, domain, words.to_vec()) else {
        out_slice.fill(0);
        return;
    };
    entelechy_abi::mip::sample_filtered(&tmp, [x, y, z], repeat, lod, grad, out_slice);
}

/// Whether a key is held, by code.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_key(ctx: *const Ctx, code: i32) -> i32 {
    if !(0..256).contains(&code) {
        return 0;
    }
    let keys = unsafe { &(*ctx).keys };
    ((keys[(code >> 5) as usize] >> (code & 31)) & 1) as i32
}

/// The character typed at place `k` since the last evaluation, 0 after
/// the last.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_typed(ctx: *const Ctx, k: i32) -> i32 {
    if !(0..entelechy_abi::TYPED as i32).contains(&k) {
        return 0;
    }
    (unsafe { &(*ctx).typed })[k as usize] as i32
}

/// Whether a button is held: 0 left, 1 right, 2 middle of a pointer,
/// then a pad's from 8.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_button(ctx: *const Ctx, code: i32) -> i32 {
    if !(0..entelechy_abi::BUTTONS).contains(&code) {
        return 0;
    }
    let bits = unsafe { (*ctx).buttons };
    ((bits >> code) & 1) as i32
}

/// `emit`: the element's index and the pair's `n` words, kept in the
/// order they come.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_emit(ctx: *mut Ctx, element: u32, pair: *const u32, n: u32) {
    let ctx = unsafe { &mut *ctx };
    if ctx.emitted.is_null() || ctx.error != 0 {
        return;
    }
    // Held with the word naming its element; past the room, the element
    // stops as a failure does.
    if !ctx.held.is_null() && !unsafe { &*ctx.held }.take(n as usize + 1) {
        ctx.error = failure::HELD_OVER;
        return;
    }
    let emitted = unsafe { &mut *ctx.emitted };
    emitted.push(element, unsafe {
        std::slice::from_raw_parts(pair, n as usize)
    });
}

/// `put` into a rows memory: the element's words replaced; an index
/// outside the memory is dropped.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_put_rows(
    ctx: *const Ctx,
    input: u32,
    i: i32,
    value: *const u32,
) {
    let view = unsafe { view(ctx, input) };
    let count = view
        .width
        .saturating_mul(view.height)
        .saturating_mul(view.depth);
    if i < 0 || i as u32 >= count {
        return;
    }
    unsafe { copy_in(view, i as usize, value) };
}

/// `put` into a grid or volume memory: an address outside it (NaN
/// included) is dropped unclamped, as in the interpreter.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_put(
    ctx: *const Ctx,
    input: u32,
    x: f32,
    y: f32,
    z: f32,
    value: *const u32,
) {
    let view = unsafe { view(ctx, input) };
    let axis =
        |v: f32, limit: u32| -> Option<u32> { (v >= 0.0 && v < limit as f32).then_some(v as u32) };
    let (Some(cx), Some(cy), Some(cz)) = (
        axis(x, view.width),
        axis(y, view.height),
        axis(z, view.depth),
    ) else {
        return;
    };
    let index = ((cz * view.height + cy) * view.width + cx) as usize;
    unsafe { copy_in(view, index, value) };
}

/// The float error flag: the first failure wins.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_fail(ctx: *mut Ctx, code: u32) {
    unsafe {
        if (*ctx).error == 0 {
            (*ctx).error = code;
        }
    }
}

macro_rules! unary_math {
    ($($name:ident => $func:ident),* $(,)?) => {
        $(
            /// Deterministic cross-platform `f32` math matching `entelechy-cpu`
            /// bit-for-bit without OS `libm` divergence.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub extern "C" fn $name(x: f32) -> f32 {
                entelechy_ir::math::$func(x)
            }
        )*
    };
}

unary_math! {
    entelechy_jit_sinf => sin_f32,
    entelechy_jit_cosf => cos_f32,
    entelechy_jit_tanf => tan_f32,
    entelechy_jit_asinf => asin_f32,
    entelechy_jit_acosf => acos_f32,
    entelechy_jit_atanf => atan_f32,
    entelechy_jit_expf => exp_f32,
    entelechy_jit_logf => log_f32,
    entelechy_jit_exp2f => exp2_f32,
    entelechy_jit_log2f => log2_f32,
    entelechy_jit_sinhf => sinh_f32,
    entelechy_jit_coshf => cosh_f32,
    entelechy_jit_tanhf => tanh_f32,
}

macro_rules! unary_math64 {
    ($($name:ident => $method:ident),* $(,)?) => {
        $(
            /// Rust's `f64` math, so the JIT rounds as the interpreter does.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub extern "C" fn $name(x: f64) -> f64 {
                x.$method()
            }
        )*
    };
}

unary_math64! {
    entelechy_jit_sin => sin,
    entelechy_jit_cos => cos,
    entelechy_jit_tan => tan,
    entelechy_jit_asin => asin,
    entelechy_jit_acos => acos,
    entelechy_jit_atan => atan,
    entelechy_jit_exp => exp,
    entelechy_jit_log => ln,
    entelechy_jit_exp2 => exp2,
    entelechy_jit_log2 => log2,
    entelechy_jit_sinh => sinh,
    entelechy_jit_cosh => cosh,
    entelechy_jit_tanh => tanh,
}

/// `pow` on doubles.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

/// `atan2` on doubles.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `%` on doubles: the remainder, truncated.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmod(a: f64, b: f64) -> f64 {
    a % b
}

/// `pow` on floats.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_powf(x: f32, y: f32) -> f32 {
    entelechy_ir::math::pow_f32(x, y)
}

/// `atan2` on floats.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_atan2f(y: f32, x: f32) -> f32 {
    entelechy_ir::math::atan2_f32(y, x)
}

/// `%` on floats: the remainder, truncated.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmodf(a: f32, b: f32) -> f32 {
    a % b
}

/// `fma` on floats and doubles: one rounding, as the interpreter's
/// `mul_add`. WebAssembly code calls this.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fmaf(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// A half float's bits widened to a float's by the Host's rule.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub extern "C" fn entelechy_jit_half(h: u32) -> u32 {
    entelechy_abi::encoding::f16_to_f32(h)
}

macro_rules! unary_math4 {
    ($($name:ident => $vfunc:ident),* $(,)?) => {
        $(
            /// Hardware-vectorized 4-lane `f32` math (NEON / SSE4.1) matching
            /// `entelechy-cpu` bit-for-bit across all platforms.
            #[doc(hidden)]
            #[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
            pub unsafe extern "C" fn $name(lanes: *mut f32) {
                let v = unsafe { &mut *(lanes as *mut [f32; 4]) };
                crate::vmath::$vfunc(v);
            }
        )*
    };
}

unary_math4! {
    entelechy_jit_sin4f => sin4,
    entelechy_jit_cos4f => cos4,
    entelechy_jit_tan4f => tan4,
    entelechy_jit_asin4f => asin4,
    entelechy_jit_acos4f => acos4,
    entelechy_jit_atan4f => atan4,
    entelechy_jit_exp4f => exp4,
    entelechy_jit_log4f => log4,
    entelechy_jit_exp2_4f => exp2_4,
    entelechy_jit_log2_4f => log2_4,
    entelechy_jit_sinh4f => sinh4,
    entelechy_jit_cosh4f => cosh4,
    entelechy_jit_tanh4f => tanh4,
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! unary_math8 {
    ($($name:ident => $vfunc:ident),* $(,)?) => {
        $(
            /// Hardware-vectorized 8-lane `f32` math (AVX2 256-bit YMM)
            /// matching `entelechy-cpu` bit-for-bit across all platforms.
            #[doc(hidden)]
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $name(lanes: *mut f32) {
                let v = unsafe { &mut *(lanes as *mut [f32; 8]) };
                crate::vmath::$vfunc(v);
            }
        )*
    };
}

#[cfg(not(target_arch = "wasm32"))]
unary_math8! {
    entelechy_jit_sin8f => sin8,
    entelechy_jit_cos8f => cos8,
    entelechy_jit_exp8f => exp8,
    entelechy_jit_exp2_8f => exp2_8,
    entelechy_jit_log8f => log8,
}

/// Hardware-vectorized 4-lane `powf` matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_pow4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    crate::vmath::pow4(va, vb);
}

/// Hardware-vectorized 4-lane `atan2f` matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_atan2_4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    crate::vmath::atan2_4(va, vb);
}

/// Direct in-place 4-lane float remainder matching `entelechy-cpu` bit-for-bit.
#[doc(hidden)]
#[cfg_attr(not(target_arch = "wasm32"), unsafe(no_mangle))]
pub unsafe extern "C" fn entelechy_jit_fmod4f(a: *mut f32, b: *const f32) {
    let va = unsafe { &mut *(a as *mut [f32; 4]) };
    let vb = unsafe { &*(b as *const [f32; 4]) };
    va[0] %= vb[0];
    va[1] %= vb[1];
    va[2] %= vb[2];
    va[3] %= vb[3];
}

/// Keeps every `#[unsafe(no_mangle)]` C-ABI helper symbol reachable so linkers
/// (including iOS `-dead_strip` and host binaries loading AOT shared objects)
/// always retain the symbols imported by AOT `.o` files.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn anchor_runtime_helpers() {
    let fns: [*const u8; 53] = [
        entelechy_jit_read_rows as *const u8,
        entelechy_jit_sample as *const u8,
        entelechy_jit_linear as *const u8,
        entelechy_jit_filtered as *const u8,
        entelechy_jit_key as *const u8,
        entelechy_jit_typed as *const u8,
        entelechy_jit_button as *const u8,
        entelechy_jit_put as *const u8,
        entelechy_jit_put_rows as *const u8,
        entelechy_jit_emit as *const u8,
        entelechy_jit_fail as *const u8,
        entelechy_jit_sinf as *const u8,
        entelechy_jit_cosf as *const u8,
        entelechy_jit_tanf as *const u8,
        entelechy_jit_asinf as *const u8,
        entelechy_jit_acosf as *const u8,
        entelechy_jit_atanf as *const u8,
        entelechy_jit_expf as *const u8,
        entelechy_jit_logf as *const u8,
        entelechy_jit_exp2f as *const u8,
        entelechy_jit_log2f as *const u8,
        entelechy_jit_sinhf as *const u8,
        entelechy_jit_coshf as *const u8,
        entelechy_jit_tanhf as *const u8,
        entelechy_jit_powf as *const u8,
        entelechy_jit_atan2f as *const u8,
        entelechy_jit_fmodf as *const u8,
        entelechy_jit_half as *const u8,
        entelechy_jit_sin4f as *const u8,
        entelechy_jit_cos4f as *const u8,
        entelechy_jit_tan4f as *const u8,
        entelechy_jit_asin4f as *const u8,
        entelechy_jit_acos4f as *const u8,
        entelechy_jit_atan4f as *const u8,
        entelechy_jit_exp4f as *const u8,
        entelechy_jit_log4f as *const u8,
        entelechy_jit_exp2_4f as *const u8,
        entelechy_jit_log2_4f as *const u8,
        entelechy_jit_sinh4f as *const u8,
        entelechy_jit_cosh4f as *const u8,
        entelechy_jit_tanh4f as *const u8,
        entelechy_jit_pow4f as *const u8,
        entelechy_jit_atan2_4f as *const u8,
        entelechy_jit_fmod4f as *const u8,
        entelechy_jit_sin as *const u8,
        entelechy_jit_cos as *const u8,
        entelechy_jit_tan as *const u8,
        entelechy_jit_asin as *const u8,
        entelechy_jit_acos as *const u8,
        entelechy_jit_atan as *const u8,
        entelechy_jit_exp as *const u8,
        entelechy_jit_log as *const u8,
        entelechy_jit_pow as *const u8,
    ];
    let fns2: [*const u8; 14] = [
        entelechy_jit_exp2 as *const u8,
        entelechy_jit_log2 as *const u8,
        entelechy_jit_sinh as *const u8,
        entelechy_jit_cosh as *const u8,
        entelechy_jit_tanh as *const u8,
        entelechy_jit_atan2 as *const u8,
        entelechy_jit_fmod as *const u8,
        entelechy_jit_fmaf as *const u8,
        entelechy_jit_fma as *const u8,
        entelechy_jit_sin8f as *const u8,
        entelechy_jit_cos8f as *const u8,
        entelechy_jit_exp8f as *const u8,
        entelechy_jit_exp2_8f as *const u8,
        entelechy_jit_log8f as *const u8,
    ];
    std::hint::black_box((fns, fns2));
}

/// Resolves a runtime helper function address back to its exported C symbol name
/// for native AOT relocations.
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub(crate) fn helper_symbol_name(addr: usize) -> Option<&'static str> {
    static BY_ADDR: std::sync::OnceLock<HashMap<usize, &'static str>> = std::sync::OnceLock::new();
    let map = BY_ADDR.get_or_init(|| {
        symbols()
            .into_iter()
            .map(|(name, ptr)| (ptr as usize, name))
            .collect()
    });
    map.get(&addr).copied()
}

/// The helpers by symbol name, for the JIT and native AOT emitter to import.
#[cfg(any(target_arch = "wasm32", feature = "native"))]
pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (
            "entelechy_jit_read_rows",
            entelechy_jit_read_rows as *const u8,
        ),
        ("entelechy_jit_sample", entelechy_jit_sample as *const u8),
        ("entelechy_jit_linear", entelechy_jit_linear as *const u8),
        (
            "entelechy_jit_filtered",
            entelechy_jit_filtered as *const u8,
        ),
        ("entelechy_jit_key", entelechy_jit_key as *const u8),
        ("entelechy_jit_typed", entelechy_jit_typed as *const u8),
        ("entelechy_jit_button", entelechy_jit_button as *const u8),
        ("entelechy_jit_put", entelechy_jit_put as *const u8),
        (
            "entelechy_jit_put_rows",
            entelechy_jit_put_rows as *const u8,
        ),
        ("entelechy_jit_emit", entelechy_jit_emit as *const u8),
        ("entelechy_jit_fail", entelechy_jit_fail as *const u8),
        ("entelechy_jit_sinf", entelechy_jit_sinf as *const u8),
        ("entelechy_jit_cosf", entelechy_jit_cosf as *const u8),
        ("entelechy_jit_tanf", entelechy_jit_tanf as *const u8),
        ("entelechy_jit_asinf", entelechy_jit_asinf as *const u8),
        ("entelechy_jit_acosf", entelechy_jit_acosf as *const u8),
        ("entelechy_jit_atanf", entelechy_jit_atanf as *const u8),
        ("entelechy_jit_expf", entelechy_jit_expf as *const u8),
        ("entelechy_jit_logf", entelechy_jit_logf as *const u8),
        ("entelechy_jit_exp2f", entelechy_jit_exp2f as *const u8),
        ("entelechy_jit_log2f", entelechy_jit_log2f as *const u8),
        ("entelechy_jit_sinhf", entelechy_jit_sinhf as *const u8),
        ("entelechy_jit_coshf", entelechy_jit_coshf as *const u8),
        ("entelechy_jit_tanhf", entelechy_jit_tanhf as *const u8),
        ("entelechy_jit_powf", entelechy_jit_powf as *const u8),
        ("entelechy_jit_atan2f", entelechy_jit_atan2f as *const u8),
        ("entelechy_jit_fmodf", entelechy_jit_fmodf as *const u8),
        ("entelechy_jit_half", entelechy_jit_half as *const u8),
        ("entelechy_jit_sin4f", entelechy_jit_sin4f as *const u8),
        ("entelechy_jit_cos4f", entelechy_jit_cos4f as *const u8),
        ("entelechy_jit_tan4f", entelechy_jit_tan4f as *const u8),
        ("entelechy_jit_asin4f", entelechy_jit_asin4f as *const u8),
        ("entelechy_jit_acos4f", entelechy_jit_acos4f as *const u8),
        ("entelechy_jit_atan4f", entelechy_jit_atan4f as *const u8),
        ("entelechy_jit_exp4f", entelechy_jit_exp4f as *const u8),
        ("entelechy_jit_log4f", entelechy_jit_log4f as *const u8),
        ("entelechy_jit_exp2_4f", entelechy_jit_exp2_4f as *const u8),
        ("entelechy_jit_log2_4f", entelechy_jit_log2_4f as *const u8),
        ("entelechy_jit_sinh4f", entelechy_jit_sinh4f as *const u8),
        ("entelechy_jit_cosh4f", entelechy_jit_cosh4f as *const u8),
        ("entelechy_jit_tanh4f", entelechy_jit_tanh4f as *const u8),
        ("entelechy_jit_pow4f", entelechy_jit_pow4f as *const u8),
        (
            "entelechy_jit_atan2_4f",
            entelechy_jit_atan2_4f as *const u8,
        ),
        ("entelechy_jit_fmod4f", entelechy_jit_fmod4f as *const u8),
        #[cfg(not(target_arch = "wasm32"))]
        ("entelechy_jit_sin8f", entelechy_jit_sin8f as *const u8),
        #[cfg(not(target_arch = "wasm32"))]
        ("entelechy_jit_cos8f", entelechy_jit_cos8f as *const u8),
        #[cfg(not(target_arch = "wasm32"))]
        ("entelechy_jit_exp8f", entelechy_jit_exp8f as *const u8),
        #[cfg(not(target_arch = "wasm32"))]
        ("entelechy_jit_exp2_8f", entelechy_jit_exp2_8f as *const u8),
        #[cfg(not(target_arch = "wasm32"))]
        ("entelechy_jit_log8f", entelechy_jit_log8f as *const u8),
        ("entelechy_jit_sin", entelechy_jit_sin as *const u8),
        ("entelechy_jit_cos", entelechy_jit_cos as *const u8),
        ("entelechy_jit_tan", entelechy_jit_tan as *const u8),
        ("entelechy_jit_asin", entelechy_jit_asin as *const u8),
        ("entelechy_jit_acos", entelechy_jit_acos as *const u8),
        ("entelechy_jit_atan", entelechy_jit_atan as *const u8),
        ("entelechy_jit_exp", entelechy_jit_exp as *const u8),
        ("entelechy_jit_log", entelechy_jit_log as *const u8),
        ("entelechy_jit_exp2", entelechy_jit_exp2 as *const u8),
        ("entelechy_jit_log2", entelechy_jit_log2 as *const u8),
        ("entelechy_jit_sinh", entelechy_jit_sinh as *const u8),
        ("entelechy_jit_cosh", entelechy_jit_cosh as *const u8),
        ("entelechy_jit_tanh", entelechy_jit_tanh as *const u8),
        ("entelechy_jit_pow", entelechy_jit_pow as *const u8),
        ("entelechy_jit_atan2", entelechy_jit_atan2 as *const u8),
        ("entelechy_jit_fmod", entelechy_jit_fmod as *const u8),
        ("entelechy_jit_fmaf", entelechy_jit_fmaf as *const u8),
        ("entelechy_jit_fma", entelechy_jit_fma as *const u8),
    ]
}

/// Byte offsets of the context's fields, for the compiled code's loads.
#[cfg(any(target_arch = "wasm32", feature = "native"))]
pub(crate) mod offsets {
    use super::{Ctx, View};
    pub const VIEWS: i32 = std::mem::offset_of!(Ctx, views) as i32;
    pub const PARAMS: i32 = std::mem::offset_of!(Ctx, params) as i32;
    pub const CLOCK: i32 = std::mem::offset_of!(Ctx, clock) as i32;
    pub const TIME: i32 = std::mem::offset_of!(Ctx, time) as i32;
    pub const RATE: i32 = std::mem::offset_of!(Ctx, rate) as i32;
    pub const QUEUED: i32 = std::mem::offset_of!(Ctx, queued) as i32;
    pub const POINTER: i32 = std::mem::offset_of!(Ctx, pointer) as i32;
    pub const WHEEL: i32 = std::mem::offset_of!(Ctx, wheel) as i32;
    pub const STICKS: i32 = std::mem::offset_of!(Ctx, sticks) as i32;
    pub const PADS: i32 = std::mem::offset_of!(Ctx, pads) as i32;
    pub const WINDOW: i32 = std::mem::offset_of!(Ctx, window) as i32;
    pub const SCALE: i32 = std::mem::offset_of!(Ctx, scale) as i32;
    pub const WIDTH: i32 = std::mem::offset_of!(Ctx, width) as i32;
    pub const HEIGHT: i32 = std::mem::offset_of!(Ctx, height) as i32;
    pub const DEPTH: i32 = std::mem::offset_of!(Ctx, depth) as i32;
    pub const ERROR: i32 = std::mem::offset_of!(Ctx, error) as i32;
    pub const ERROR_AT: i32 = std::mem::offset_of!(Ctx, error_at) as i32;
    pub const WORK: i32 = std::mem::offset_of!(Ctx, work) as i32;
    pub const LOOKED: i32 = std::mem::offset_of!(Ctx, looked) as i32;
    pub const RUN_BLOCKS: i32 = std::mem::offset_of!(Ctx, run_blocks) as i32;
    pub const RUN_LIMIT: i32 = std::mem::offset_of!(Ctx, run_limit) as i32;
    pub const LEFT: i32 = std::mem::offset_of!(Ctx, left) as i32;
    #[cfg(target_arch = "wasm32")]
    pub const SCRATCH: i32 = std::mem::offset_of!(Ctx, scratch) as i32;
    pub const VIEW_SIZE: i64 = std::mem::size_of::<View>() as i64;
    pub const VIEW_WORDS: i32 = std::mem::offset_of!(View, words) as i32;
    pub const VIEW_BYTES: i32 = std::mem::offset_of!(View, bytes) as i32;
    pub const VIEW_WIDTH: i32 = std::mem::offset_of!(View, width) as i32;
    pub const VIEW_HEIGHT: i32 = std::mem::offset_of!(View, height) as i32;
    pub const VIEW_DEPTH: i32 = std::mem::offset_of!(View, depth) as i32;
    pub const VIEW_COUNT: i32 = std::mem::offset_of!(View, count) as i32;
    #[cfg(not(target_arch = "wasm32"))]
    pub const VIEW_CHANGED_BITS: i32 = std::mem::offset_of!(View, changed_bits) as i32;
}
