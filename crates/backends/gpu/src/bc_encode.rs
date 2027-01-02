//! On-device GPU compute mipmap generation and hardware block-compression
//! (`BC4`, `BC5`, `BC7`) for uncompressed `unorm8` `Grid` and `Volume` Fields
//! carrying a [`BlockHint`].
//!
//! Eliminates CPU block-encoding stalls on startup (especially on
//! single-threaded WebAssembly/WebGPU) by encoding every mip level's 4x4 blocks
//! in parallel on the GPU in a single command submission, copying straight into
//! a native hardware `wgpu::Texture`, and letting the Host release its copy.

use entelechy_abi::{BlockFormat, BlockHint, Domain, Shape};
use entelechy_rules::ExecutionError;

use crate::WgpuBackend;
use crate::failure::Scopes;
use crate::prepare::{storage_entry, uniform_entry};
use crate::texture::{CompressedTexture, wgpu_block_format};
use crate::wgsl;

const WORKGROUP_ENCODE: u32 = 64;
const WORKGROUP_DOWN: u32 = 256;
const ROW_ALIGN: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

pub(crate) struct BcEncodePipelines {
    layout: wgpu::BindGroupLayout,
    downsample: wgpu::ComputePipeline,
    bc4: wgpu::ComputePipeline,
    bc5: wgpu::ComputePipeline,
    bc7: wgpu::ComputePipeline,
}

const DOWNSAMPLE_WGSL: &str = r#"
struct Params {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    depth: u32,
    ch: u32,
    renorm: u32,
    total_words: u32,
    gx: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn read_px(x: u32, y: u32, z: u32) -> vec4<u32> {
    let cx = min(x, p.sw - 1u);
    let cy = min(y, p.sh - 1u);
    let idx = (z * p.sh + cy) * p.sw + cx;
    if p.ch == 4u {
        let w = src[idx];
        return vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
    } else if p.ch == 2u {
        let b = idx * 2u;
        let w = src[b >> 2u];
        let s = (b & 3u) * 8u;
        return vec4<u32>((w >> s) & 255u, (w >> (s + 8u)) & 255u, 0u, 255u);
    } else {
        let w = src[idx >> 2u];
        let s = (idx & 3u) * 8u;
        return vec4<u32>((w >> s) & 255u, 0u, 0u, 255u);
    }
}

fn box_px(px_idx: u32) -> vec4<u32> {
    let layer_px = p.dw * p.dh;
    let z = px_idx / layer_px;
    let rem = px_idx - z * layer_px;
    let y = rem / p.dw;
    let x = rem - y * p.dw;
    let sx0 = x * 2u;
    let sx1 = sx0 + 1u;
    let sy0 = y * 2u;
    let sy1 = sy0 + 1u;
    let p00 = read_px(sx0, sy0, z);
    let p10 = read_px(sx1, sy0, z);
    let p01 = read_px(sx0, sy1, z);
    let p11 = read_px(sx1, sy1, z);
    if p.renorm != 0u && p.ch == 2u {
        var acc = vec3<f32>(0.0, 0.0, 0.0);
        let taps = array<vec4<u32>, 4>(p00, p10, p01, p11);
        for (var i = 0u; i < 4u; i = i + 1u) {
            let nx = (f32(taps[i].x) / 255.0) * 2.0 - 1.0;
            let ny = (f32(taps[i].y) / 255.0) * 2.0 - 1.0;
            let nz = sqrt(max(0.0, 1.0 - nx * nx - ny * ny));
            acc = acc + vec3<f32>(nx, ny, nz);
        }
        let len = length(acc);
        var nx = 0.0;
        var ny = 0.0;
        if len > 1e-6 {
            nx = acc.x / len;
            ny = acc.y / len;
        }
        let ox = u32(round(clamp(nx * 0.5 + 0.5, 0.0, 1.0) * 255.0));
        let oy = u32(round(clamp(ny * 0.5 + 0.5, 0.0, 1.0) * 255.0));
        return vec4<u32>(ox, oy, 0u, 255u);
    }
    return (p00 + p10 + p01 + p11 + vec4<u32>(2u)) >> vec4<u32>(2u);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let word_idx = id.y * (p.gx * 256u) + id.x;
    if word_idx >= p.total_words {
        return;
    }
    let total_px = p.dw * p.dh * p.depth;
    var word = 0u;
    if p.ch == 4u {
        let v = box_px(word_idx);
        word = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
    } else if p.ch == 2u {
        let b0 = word_idx * 2u;
        if b0 < total_px {
            let v0 = box_px(b0);
            word = word | v0.x | (v0.y << 8u);
        }
        if b0 + 1u < total_px {
            let v1 = box_px(b0 + 1u);
            word = word | (v1.x << 16u) | (v1.y << 24u);
        }
    } else {
        let b0 = word_idx * 4u;
        for (var s = 0u; s < 4u; s = s + 1u) {
            if b0 + s < total_px {
                let v = box_px(b0 + s);
                word = word | (v.x << (s * 8u));
            }
        }
    }
    dst[word_idx] = word;
}
"#;

const BC4_BC5_COMMON_WGSL: &str = r#"
struct Params {
    w: u32,
    h: u32,
    depth: u32,
    bx_count: u32,
    by_count: u32,
    row_stride_u32: u32,
    gx: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn encode_bc4_channel(vals: array<u32, 16>) -> vec2<u32> {
    var lo = 255u;
    var hi = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        lo = min(lo, vals[i]);
        hi = max(hi, vals[i]);
    }
    let e0 = hi;
    let e1 = lo;
    var pal: array<u32, 8>;
    pal[0] = e0;
    pal[1] = e1;
    if e0 > e1 {
        for (var k = 1u; k <= 6u; k = k + 1u) {
            pal[k + 1u] = ((7u - k) * e0 + k * e1 + 3u) / 7u;
        }
    } else {
        for (var k = 1u; k <= 4u; k = k + 1u) {
            pal[k + 1u] = ((5u - k) * e0 + k * e1 + 2u) / 5u;
        }
        pal[6] = 0u;
        pal[7] = 255u;
    }
    var w0 = (e0 & 255u) | ((e1 & 255u) << 8u);
    var w1 = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let v = i32(vals[i]);
        var best_k = 0u;
        var best_err = 1000000;
        for (var k = 0u; k < 8u; k = k + 1u) {
            let err = abs(v - i32(pal[k]));
            if err < best_err {
                best_err = err;
                best_k = k;
            }
        }
        let pos = 16u + i * 3u;
        if pos < 32u {
            w0 = w0 | (best_k << pos);
            if pos + 3u > 32u {
                w1 = w1 | (best_k >> (32u - pos));
            }
        } else {
            w1 = w1 | (best_k << (pos - 32u));
        }
    }
    return vec2<u32>(w0, w1);
}
"#;

const BC4_MAIN_WGSL: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.y * (p.gx * 64u) + id.x;
    let layer_blocks = p.bx_count * p.by_count;
    if gid >= layer_blocks * p.depth {
        return;
    }
    let z = gid / layer_blocks;
    let rem = gid - z * layer_blocks;
    let by = rem / p.bx_count;
    let bx = rem - by * p.bx_count;
    var r_vals: array<u32, 16>;
    for (var py = 0u; py < 4u; py = py + 1u) {
        let y = min(by * 4u + py, p.h - 1u);
        for (var px = 0u; px < 4u; px = px + 1u) {
            let x = min(bx * 4u + px, p.w - 1u);
            let idx = (z * p.h + y) * p.w + x;
            let w = src[idx >> 2u];
            r_vals[py * 4u + px] = (w >> ((idx & 3u) * 8u)) & 255u;
        }
    }
    let enc = encode_bc4_channel(r_vals);
    let out_off = (z * p.by_count + by) * p.row_stride_u32 + bx * 2u;
    dst[out_off] = enc.x;
    dst[out_off + 1u] = enc.y;
}
"#;

const BC5_MAIN_WGSL: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.y * (p.gx * 64u) + id.x;
    let layer_blocks = p.bx_count * p.by_count;
    if gid >= layer_blocks * p.depth {
        return;
    }
    let z = gid / layer_blocks;
    let rem = gid - z * layer_blocks;
    let by = rem / p.bx_count;
    let bx = rem - by * p.bx_count;
    var r_vals: array<u32, 16>;
    var g_vals: array<u32, 16>;
    for (var py = 0u; py < 4u; py = py + 1u) {
        let y = min(by * 4u + py, p.h - 1u);
        for (var px = 0u; px < 4u; px = px + 1u) {
            let x = min(bx * 4u + px, p.w - 1u);
            let b = ((z * p.h + y) * p.w + x) * 2u;
            let w = src[b >> 2u];
            let s = (b & 3u) * 8u;
            let i = py * 4u + px;
            r_vals[i] = (w >> s) & 255u;
            g_vals[i] = (w >> (s + 8u)) & 255u;
        }
    }
    let enc_r = encode_bc4_channel(r_vals);
    let enc_g = encode_bc4_channel(g_vals);
    let out_off = (z * p.by_count + by) * p.row_stride_u32 + bx * 4u;
    dst[out_off] = enc_r.x;
    dst[out_off + 1u] = enc_r.y;
    dst[out_off + 2u] = enc_g.x;
    dst[out_off + 3u] = enc_g.y;
}
"#;

const BC7_WGSL: &str = r#"
struct Params {
    w: u32,
    h: u32,
    depth: u32,
    bx_count: u32,
    by_count: u32,
    row_stride_u32: u32,
    gx: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

const BC7_W2 = array<u32, 4>(0u, 21u, 43u, 64u);
const BC7_W4 = array<u32, 16>(
    0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u, 34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u
);
// Key horizontal, vertical, diagonal, and corner 2-subset partitions matching host `block.rs`.
const PART_IDS = array<u32, 8>(0u, 13u, 2u, 14u, 27u, 28u, 3u, 7u);
const PART_MASKS = array<u32, 8>(
    0xCCCCu, 0xFF00u, 0xEEEEu, 0xFFF0u, 0x366Cu, 0x17E8u, 0xECC8u, 0xEC80u
);
const PART_ANCHORS = array<u32, 8>(15u, 15u, 15u, 15u, 2u, 8u, 15u, 15u);

struct BitWriter {
    w: array<u32, 4>,
    pos: u32,
}

fn bw_write(bw: ptr<function, BitWriter>, val: u32, bits: u32) {
    let wi = (*bw).pos >> 5u;
    let bi = (*bw).pos & 31u;
    let v = val & ((1u << bits) - 1u);
    (*bw).w[wi] = (*bw).w[wi] | (v << bi);
    if bi + bits > 32u {
        (*bw).w[wi + 1u] = (*bw).w[wi + 1u] | (v >> (32u - bi));
    }
    (*bw).pos = (*bw).pos + bits;
}

fn unquantize(val: u32, bits: u32) -> u32 {
    let shift = 8u - bits;
    let hi = val << shift;
    return (hi | (hi >> bits)) & 255u;
}

fn interp_w(e0: u32, e1: u32, w: u32) -> i32 {
    return i32(((64u - w) * e0 + w * e1 + 32u) >> 6u);
}

struct Bc7Candidate {
    words: vec4<u32>,
    sse: u32,
}

fn encode_mode6(tile: array<vec4<u32>, 16>) -> Bc7Candidate {
    var mean = vec4<f32>(0.0);
    for (var i = 0u; i < 16u; i = i + 1u) {
        mean = mean + vec4<f32>(tile[i]);
    }
    mean = mean * (1.0 / 16.0);

    var axis = vec4<f32>(1.0, 1.0, 1.0, 0.25);
    var best_d2 = -1.0;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let d = vec4<f32>(tile[i]) - mean;
        let d2 = dot(d, d);
        if d2 > best_d2 {
            best_d2 = d2;
            axis = d;
        }
    }
    if best_d2 > 1e-4 {
        for (var it = 0u; it < 3u; it = it + 1u) {
            var next = vec4<f32>(0.0);
            for (var i = 0u; i < 16u; i = i + 1u) {
                let d = vec4<f32>(tile[i]) - mean;
                next = next + d * dot(d, axis);
            }
            let len = length(next);
            if len > 1e-4 {
                axis = next / len;
            }
        }
    }

    var t_min = 1e30;
    var t_max = -1e30;
    var e0_f = vec4<f32>(tile[0]);
    var e1_f = e0_f;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let pf = vec4<f32>(tile[i]);
        let proj = dot(pf - mean, axis);
        if proj < t_min {
            t_min = proj;
            e0_f = pf;
        }
        if proj > t_max {
            t_max = proj;
            e1_f = pf;
        }
    }

    var indices: array<u32, 16>;
    for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        let dir = e1_f - e0_f;
        let len2 = dot(dir, dir);
        if len2 < 1e-4 {
            for (var i = 0u; i < 16u; i = i + 1u) {
                indices[i] = 0u;
            }
            break;
        }
        var a00 = 0.0;
        var a01 = 0.0;
        var a11 = 0.0;
        var b0 = vec4<f32>(0.0);
        var b1 = vec4<f32>(0.0);
        for (var i = 0u; i < 16u; i = i + 1u) {
            let pf = vec4<f32>(tile[i]);
            let t = clamp(dot(pf - e0_f, dir) / len2, 0.0, 1.0);
            let idx = u32(round(t * 15.0));
            indices[i] = idx;
            let w1 = f32(BC7_W4[idx]) / 64.0;
            let w0 = 1.0 - w1;
            a00 = a00 + w0 * w0;
            a01 = a01 + w0 * w1;
            a11 = a11 + w1 * w1;
            b0 = b0 + pf * w0;
            b1 = b1 + pf * w1;
        }
        let det = a00 * a11 - a01 * a01;
        if det > 1e-4 {
            e0_f = clamp((b0 * a11 - b1 * a01) / det, vec4<f32>(0.0), vec4<f32>(255.0));
            e1_f = clamp((b1 * a00 - b0 * a01) / det, vec4<f32>(0.0), vec4<f32>(255.0));
        }
    }

    let v0 = vec4<u32>(round(e0_f));
    let v1 = vec4<u32>(round(e1_f));
    var q0 = v0 >> vec4<u32>(1u);
    var q1 = v1 >> vec4<u32>(1u);
    let v0_ones = i32((v0.x & 1u) + (v0.y & 1u) + (v0.z & 1u) + (v0.w & 1u));
    let v1_ones = i32((v1.x & 1u) + (v1.y & 1u) + (v1.z & 1u) + (v1.w & 1u));
    var p0 = select(0u, 1u, v0_ones >= 2);
    var p1 = select(0u, 1u, v1_ones >= 2);

    let u0 = vec4<u32>(
        unquantize((q0.x << 1u) | p0, 8u),
        unquantize((q0.y << 1u) | p0, 8u),
        unquantize((q0.z << 1u) | p0, 8u),
        unquantize((q0.w << 1u) | p0, 8u),
    );
    let u1 = vec4<u32>(
        unquantize((q1.x << 1u) | p1, 8u),
        unquantize((q1.y << 1u) | p1, 8u),
        unquantize((q1.z << 1u) | p1, 8u),
        unquantize((q1.w << 1u) | p1, 8u),
    );
    var pal: array<vec4<i32>, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let w = BC7_W4[k];
        pal[k] = vec4<i32>(
            interp_w(u0.x, u1.x, w),
            interp_w(u0.y, u1.y, w),
            interp_w(u0.z, u1.z, w),
            interp_w(u0.w, u1.w, w),
        );
    }
    var total_sse = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let pi = vec4<i32>(tile[i]);
        var best_k = 0u;
        var best_err = 0x7FFFFFFF;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let d = pi - pal[k];
            let err = d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
            if err < best_err {
                best_err = err;
                best_k = k;
            }
        }
        indices[i] = best_k;
        total_sse = total_sse + u32(best_err);
    }

    if indices[0] >= 8u {
        let tq = q0; q0 = q1; q1 = tq;
        let tp = p0; p0 = p1; p1 = tp;
        for (var i = 0u; i < 16u; i = i + 1u) {
            indices[i] = 15u - indices[i];
        }
    }

    var bw = BitWriter(array<u32, 4>(0u, 0u, 0u, 0u), 0u);
    bw_write(&bw, 1u << 6u, 7u);
    bw_write(&bw, q0.x, 7u); bw_write(&bw, q1.x, 7u);
    bw_write(&bw, q0.y, 7u); bw_write(&bw, q1.y, 7u);
    bw_write(&bw, q0.z, 7u); bw_write(&bw, q1.z, 7u);
    bw_write(&bw, q0.w, 7u); bw_write(&bw, q1.w, 7u);
    bw_write(&bw, p0, 1u);
    bw_write(&bw, p1, 1u);
    bw_write(&bw, indices[0], 3u);
    for (var i = 1u; i < 16u; i = i + 1u) {
        bw_write(&bw, indices[i], 4u);
    }
    return Bc7Candidate(vec4<u32>(bw.w[0], bw.w[1], bw.w[2], bw.w[3]), total_sse);
}

fn encode_mode7(tile: array<vec4<u32>, 16>, slot: u32) -> Bc7Candidate {
    let part = PART_IDS[slot];
    let mask = PART_MASKS[slot];
    let anchor1 = PART_ANCHORS[slot];
    var q: array<vec4<u32>, 4>;
    var pb: array<u32, 4>;
    var indices: array<u32, 16>;
    var total_sse = 0u;

    for (var s = 0u; s < 2u; s = s + 1u) {
        var lo = vec4<u32>(255u);
        var hi = vec4<u32>(0u);
        for (var i = 0u; i < 16u; i = i + 1u) {
            if ((mask >> i) & 1u) != s {
                continue;
            }
            lo = min(lo, tile[i]);
            hi = max(hi, tile[i]);
        }
        var e0_f = vec4<f32>(lo);
        var e1_f = vec4<f32>(hi);
        let dir = e1_f - e0_f;
        let len2 = dot(dir, dir);
        if len2 > 1e-4 {
            var a00 = 0.0;
            var a01 = 0.0;
            var a11 = 0.0;
            var b0 = vec4<f32>(0.0);
            var b1 = vec4<f32>(0.0);
            for (var i = 0u; i < 16u; i = i + 1u) {
                if ((mask >> i) & 1u) != s {
                    continue;
                }
                let pf = vec4<f32>(tile[i]);
                let k = u32(round(clamp(dot(pf - e0_f, dir) / len2, 0.0, 1.0) * 3.0));
                let w1 = f32(BC7_W2[k]) / 64.0;
                let w0 = 1.0 - w1;
                a00 = a00 + w0 * w0;
                a01 = a01 + w0 * w1;
                a11 = a11 + w1 * w1;
                b0 = b0 + pf * w0;
                b1 = b1 + pf * w1;
            }
            let det = a00 * a11 - a01 * a01;
            if det > 1e-4 {
                e0_f = clamp((b0 * a11 - b1 * a01) / det, vec4<f32>(0.0), vec4<f32>(255.0));
                e1_f = clamp((b1 * a00 - b0 * a01) / det, vec4<f32>(0.0), vec4<f32>(255.0));
            }
        }

        let v0 = min(vec4<u32>(round(e0_f * (63.0 / 255.0))), vec4<u32>(63u));
        let v1 = min(vec4<u32>(round(e1_f * (63.0 / 255.0))), vec4<u32>(63u));
        var q0 = v0 >> vec4<u32>(1u);
        var q1 = v1 >> vec4<u32>(1u);
        let v0_ones = i32((v0.x & 1u) + (v0.y & 1u) + (v0.z & 1u) + (v0.w & 1u));
        let v1_ones = i32((v1.x & 1u) + (v1.y & 1u) + (v1.z & 1u) + (v1.w & 1u));
        var p0 = select(0u, 1u, v0_ones >= 2);
        var p1 = select(0u, 1u, v1_ones >= 2);

        let u0 = vec4<u32>(
            unquantize((q0.x << 1u) | p0, 6u),
            unquantize((q0.y << 1u) | p0, 6u),
            unquantize((q0.z << 1u) | p0, 6u),
            unquantize((q0.w << 1u) | p0, 6u),
        );
        let u1 = vec4<u32>(
            unquantize((q1.x << 1u) | p1, 6u),
            unquantize((q1.y << 1u) | p1, 6u),
            unquantize((q1.z << 1u) | p1, 6u),
            unquantize((q1.w << 1u) | p1, 6u),
        );
        var pal: array<vec4<i32>, 4>;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let w = BC7_W2[k];
            pal[k] = vec4<i32>(
                interp_w(u0.x, u1.x, w),
                interp_w(u0.y, u1.y, w),
                interp_w(u0.z, u1.z, w),
                interp_w(u0.w, u1.w, w),
            );
        }
        for (var i = 0u; i < 16u; i = i + 1u) {
            if ((mask >> i) & 1u) != s {
                continue;
            }
            let pi = vec4<i32>(tile[i]);
            var best_k = 0u;
            var best_err = 0x7FFFFFFF;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let d = pi - pal[k];
                let err = d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
                if err < best_err {
                    best_err = err;
                    best_k = k;
                }
            }
            indices[i] = best_k;
            total_sse = total_sse + u32(best_err);
        }
        let anchor = select(anchor1, 0u, s == 0u);
        if indices[anchor] >= 2u {
            let tq = q0; q0 = q1; q1 = tq;
            let tp = p0; p0 = p1; p1 = tp;
            for (var i = 0u; i < 16u; i = i + 1u) {
                if ((mask >> i) & 1u) == s {
                    indices[i] = 3u - indices[i];
                }
            }
        }
        q[s * 2u] = q0;
        q[s * 2u + 1u] = q1;
        pb[s * 2u] = p0;
        pb[s * 2u + 1u] = p1;
    }

    var bw = BitWriter(array<u32, 4>(0u, 0u, 0u, 0u), 0u);
    bw_write(&bw, 1u << 7u, 8u);
    bw_write(&bw, part, 6u);
    for (var i = 0u; i < 4u; i = i + 1u) { bw_write(&bw, q[i].x, 5u); }
    for (var i = 0u; i < 4u; i = i + 1u) { bw_write(&bw, q[i].y, 5u); }
    for (var i = 0u; i < 4u; i = i + 1u) { bw_write(&bw, q[i].z, 5u); }
    for (var i = 0u; i < 4u; i = i + 1u) { bw_write(&bw, q[i].w, 5u); }
    for (var i = 0u; i < 4u; i = i + 1u) { bw_write(&bw, pb[i], 1u); }
    for (var i = 0u; i < 16u; i = i + 1u) {
        let bits = select(2u, 1u, i == 0u || i == anchor1);
        bw_write(&bw, indices[i], bits);
    }
    return Bc7Candidate(vec4<u32>(bw.w[0], bw.w[1], bw.w[2], bw.w[3]), total_sse);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.y * (p.gx * 64u) + id.x;
    let layer_blocks = p.bx_count * p.by_count;
    if gid >= layer_blocks * p.depth {
        return;
    }
    let z = gid / layer_blocks;
    let rem = gid - z * layer_blocks;
    let by = rem / p.bx_count;
    let bx = rem - by * p.bx_count;
    var tile: array<vec4<u32>, 16>;
    for (var py = 0u; py < 4u; py = py + 1u) {
        let y = min(by * 4u + py, p.h - 1u);
        for (var px = 0u; px < 4u; px = px + 1u) {
            let x = min(bx * 4u + px, p.w - 1u);
            let w = src[(z * p.h + y) * p.w + x];
            tile[py * 4u + px] = vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
        }
    }
    var best = encode_mode6(tile);
    if best.sse > 256u {
        for (var slot = 0u; slot < 8u; slot = slot + 1u) {
            let cand = encode_mode7(tile, slot);
            if cand.sse < best.sse {
                best = cand;
            }
        }
    }
    let out_off = (z * p.by_count + by) * p.row_stride_u32 + bx * 4u;
    dst[out_off] = best.words.x;
    dst[out_off + 1u] = best.words.y;
    dst[out_off + 2u] = best.words.z;
    dst[out_off + 3u] = best.words.w;
}
"#;

impl WgpuBackend {
    pub(crate) fn encode_bc_pipelines(&self) -> Result<&BcEncodePipelines, ExecutionError> {
        let built = self.encode_bc.get_or_init(|| {
            let entries = [
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ];
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("entelechy bc encode"),
                    entries: &entries,
                });
            let pipe_layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("entelechy bc encode"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
            let build = |label: &str, source: &str| -> Result<wgpu::ComputePipeline, String> {
                let scopes = Scopes::push(&self.device);
                let shader = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    });
                let pipeline =
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(label),
                            layout: Some(&pipe_layout),
                            module: &shader,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: self.pipeline_cache(),
                        });
                scopes.pop(self.wait, source).map_err(|e| e.said())?;
                self.note_pipeline_compiled();
                Ok(pipeline)
            };
            let bc4_src = format!("{BC4_BC5_COMMON_WGSL}{BC4_MAIN_WGSL}");
            let bc5_src = format!("{BC4_BC5_COMMON_WGSL}{BC5_MAIN_WGSL}");
            Ok(BcEncodePipelines {
                downsample: build("entelechy bc downsample", DOWNSAMPLE_WGSL)?,
                bc4: build("entelechy bc4 encode", &bc4_src)?,
                bc5: build("entelechy bc5 encode", &bc5_src)?,
                bc7: build("entelechy bc7 encode", BC7_WGSL)?,
                layout,
            })
        });
        built
            .as_ref()
            .map_err(|e| ExecutionError::Device(e.clone()))
    }

    /// Generates a full mipmap chain and encodes an uncompressed packed `unorm8`
    /// `Grid`/`Volume` directly into a native hardware `BC4`/`BC5`/`BC7`
    /// [`CompressedTexture`] on the GPU in a single command submission.
    pub(crate) fn create_compressed_texture_from_unorm8(
        &self,
        domain: Domain,
        storage_words: &[u32],
        hint: BlockHint,
    ) -> Result<CompressedTexture, ExecutionError> {
        let format = hint.format;
        if matches!(format, BlockFormat::Bc1RgbaUnorm) {
            return Err(ExecutionError::Device(
                "on-device BC transcoding supports BC4, BC5, and BC7".to_owned(),
            ));
        }
        let w0 = domain.width();
        let h0 = domain.height();
        let d = domain.depth();
        let tex_w = w0.div_ceil(4) * 4;
        let tex_h = h0.div_ceil(4) * 4;
        let limits = self.device.limits();
        if tex_w > limits.max_texture_dimension_2d || tex_h > limits.max_texture_dimension_2d {
            return Err(ExecutionError::Device(format!(
                "compressed texture extent {w0}x{h0} exceeds max 2D texture dimension {}",
                limits.max_texture_dimension_2d
            )));
        }
        if d > limits.max_texture_array_layers {
            return Err(ExecutionError::Device(format!(
                "compressed texture layer count {d} exceeds max array layers {}",
                limits.max_texture_array_layers
            )));
        }
        let view_dim = match domain.shape() {
            Shape::Grid => wgpu::TextureViewDimension::D2,
            Shape::Volume => wgpu::TextureViewDimension::D2Array,
            Shape::Rows => {
                return Err(ExecutionError::Device(
                    "compressed textures require a Grid or Volume".to_owned(),
                ));
            }
        };

        let pipes = self.encode_bc_pipelines()?;
        let encode_pipe = match format {
            BlockFormat::Bc4RUnorm => &pipes.bc4,
            BlockFormat::Bc5RgUnorm => &pipes.bc5,
            BlockFormat::Bc7RgbaUnorm => &pipes.bc7,
            BlockFormat::Bc1RgbaUnorm => unreachable!(),
        };
        let mip_count = entelechy_abi::block::max_mip_count(domain);
        let ch = format.channels() as u32;
        let block_bytes = format.block_bytes() as u32;

        // Upload packed unorm8 mip 0 once into a recycled GPU storage buffer.
        let src_byte_len = ((storage_words.len().max(4) as u64) * 4).div_ceil(16) * 16;
        let buf_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let src_buf = self.spare.take(&self.device, src_byte_len, buf_usage);
        self.write_words(&src_buf, 0, storage_words);

        let mip0_bx = w0.div_ceil(4);
        let mip0_by = h0.div_ceil(4);
        let mip0_row_bytes = (mip0_bx * block_bytes).div_ceil(ROW_ALIGN) * ROW_ALIGN;
        let bc_buf_size = (u64::from(mip0_row_bytes) * u64::from(mip0_by) * u64::from(d))
            .max(256)
            .div_ceil(16)
            * 16;
        let bc_buf = self.spare.take(&self.device, bc_buf_size, buf_usage);

        // Ping-pong storage buffers for downsampled mip levels 1..mip_count.
        let mut mip_a: Option<wgpu::Buffer> = None;
        let mut mip_b: Option<wgpu::Buffer> = None;
        if mip_count > 1 {
            let w1 = (w0 >> 1).max(1);
            let h1 = (h0 >> 1).max(1);
            let mip1_bytes =
                ((u64::from(w1) * u64::from(h1) * u64::from(d) * u64::from(ch)).div_ceil(4) * 4)
                    .max(16)
                    .div_ceil(16)
                    * 16;
            mip_a = Some(self.spare.take(&self.device, mip1_bytes, buf_usage));
            if mip_count > 2 {
                let w2 = (w1 >> 1).max(1);
                let h2 = (h1 >> 1).max(1);
                let mip2_bytes = ((u64::from(w2) * u64::from(h2) * u64::from(d) * u64::from(ch))
                    .div_ceil(4)
                    * 4)
                .max(16)
                .div_ceil(16)
                    * 16;
                mip_b = Some(self.spare.take(&self.device, mip2_bytes, buf_usage));
            }
        }

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("entelechy gpu-encoded compressed texture"),
            size: wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: d,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_block_format(format),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let batched = self.batch.can_batch(self.measured(), &self.frames);
        if !batched {
            self.batch.flush()?;
        }
        let mut encoder = if batched {
            self.batch.take_or_open()
        } else {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("entelechy bc transcode"),
                })
        };

        let mut uniforms: Vec<wgpu::Buffer> = Vec::with_capacity((mip_count as usize) * 2);
        let renorm_flag = u32::from(hint.normal_map && format == BlockFormat::Bc5RgUnorm);
        let mut cur_w = w0;
        let mut cur_h = h0;

        for mip in 0..mip_count {
            let cur_buf: &wgpu::Buffer = if mip == 0 {
                &src_buf
            } else if mip % 2 == 1 {
                mip_a.as_ref().expect("mip_a allocated")
            } else {
                mip_b.as_ref().expect("mip_b allocated")
            };

            let bx = cur_w.div_ceil(4);
            let by = cur_h.div_ceil(4);
            let aligned_row_bytes = (bx * block_bytes).div_ceil(ROW_ALIGN) * ROW_ALIGN;
            let row_stride_u32 = aligned_row_bytes / 4;
            let total_blocks = bx * by * d;
            let groups = total_blocks.div_ceil(WORKGROUP_ENCODE).max(1);
            let (gx, gy) = wgsl::folded(groups);

            let mut enc_params = [0u8; 32];
            enc_params[0..4].copy_from_slice(&cur_w.to_le_bytes());
            enc_params[4..8].copy_from_slice(&cur_h.to_le_bytes());
            enc_params[8..12].copy_from_slice(&d.to_le_bytes());
            enc_params[12..16].copy_from_slice(&bx.to_le_bytes());
            enc_params[16..20].copy_from_slice(&by.to_le_bytes());
            enc_params[20..24].copy_from_slice(&row_stride_u32.to_le_bytes());
            enc_params[24..28].copy_from_slice(&gx.to_le_bytes());
            let enc_uniform = self.take_uniform(&enc_params);
            let enc_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("entelechy bc encode"),
                layout: &pipes.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: enc_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bc_buf.as_entire_binding(),
                    },
                ],
            });
            uniforms.push(enc_uniform);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("entelechy bc encode"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(encode_pipe);
                pass.set_bind_group(0, &enc_bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }

            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &bc_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(aligned_row_bytes),
                        rows_per_image: (d > 1).then_some(by),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: bx * 4,
                    height: by * 4,
                    depth_or_array_layers: d,
                },
            );

            if mip + 1 < mip_count {
                let next_w = (cur_w >> 1).max(1);
                let next_h = (cur_h >> 1).max(1);
                let next_buf: &wgpu::Buffer = if (mip + 1) % 2 == 1 {
                    mip_a.as_ref().expect("mip_a allocated")
                } else {
                    mip_b.as_ref().expect("mip_b allocated")
                };
                let next_words = ((next_w as u64 * next_h as u64 * d as u64 * ch as u64)
                    .div_ceil(4))
                .max(1) as u32;
                let down_groups = next_words.div_ceil(WORKGROUP_DOWN).max(1);
                let (dgx, dgy) = wgsl::folded(down_groups);
                let mut down_params = [0u8; 48];
                down_params[0..4].copy_from_slice(&cur_w.to_le_bytes());
                down_params[4..8].copy_from_slice(&cur_h.to_le_bytes());
                down_params[8..12].copy_from_slice(&next_w.to_le_bytes());
                down_params[12..16].copy_from_slice(&next_h.to_le_bytes());
                down_params[16..20].copy_from_slice(&d.to_le_bytes());
                down_params[20..24].copy_from_slice(&ch.to_le_bytes());
                down_params[24..28].copy_from_slice(&renorm_flag.to_le_bytes());
                down_params[28..32].copy_from_slice(&next_words.to_le_bytes());
                down_params[32..36].copy_from_slice(&dgx.to_le_bytes());
                let down_uniform = self.take_uniform(&down_params);
                let down_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("entelechy bc downsample"),
                    layout: &pipes.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: down_uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: cur_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: next_buf.as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(down_uniform);
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("entelechy bc downsample"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.downsample);
                    pass.set_bind_group(0, &down_bg, &[]);
                    pass.dispatch_workgroups(dgx, dgy, 1);
                }
                cur_w = next_w;
                cur_h = next_h;
            }
        }

        let mut temps = uniforms;
        temps.push(src_buf);
        temps.push(bc_buf);
        if let Some(buf) = mip_a {
            temps.push(buf);
        }
        if let Some(buf) = mip_b {
            temps.push(buf);
        }

        if batched {
            self.frames.note_batched_run();
            self.batch
                .finish_node(encoder, 0, temps, Vec::new(), None)?;
        } else {
            self.submit(encoder.finish());
            for buf in temps {
                self.spare.keep(buf, None);
            }
        }

        let total_bc_bytes = format.mip_chain_byte_len(domain, mip_count).unwrap_or(0) as u64;
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(view_dim),
            ..Default::default()
        });
        Ok(CompressedTexture {
            texture,
            view,
            view_dim,
            format,
            domain,
            mip_count,
            bytes: total_bc_bytes,
            pool: self.mirrors.clone(),
            moved: std::sync::atomic::AtomicBool::new(false),
        })
    }
}
