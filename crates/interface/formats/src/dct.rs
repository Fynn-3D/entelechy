//! Zero-dependency frequency-domain image codec (`dct+zlib`) for `Grid` and
//! `Volume` `unorm8` Fields (1-, 2-, and 4-channel textures).
//!
//! Stores 8x8 2D DCT quantized coefficients in spectral-planar (band-planar)
//! order compressed with the workspace's [`crate::deflate::zlib`]:
//! - 1-channel (`Float as unorm8`): single-plane luminance-grade DCT (AO, rough, height, masks)
//! - 2-channel (`Vec2 as unorm8`): full-resolution 4:4:4 independent XY DCT (normal maps)
//! - 4-channel (`Vec4 as unorm8`): 4:4:4 YCbCr for RGB plus an independent high-precision
//!   alpha plane (omitted automatically when alpha is uniformly 255)
//!
//! On scene load, `dct+zlib` textures marked with [`FLAG_GPU_BC`] decode straight
//! into mipmapped hardware block-compressed textures (`BC4`/`BC5`/`BC7`), giving
//! JPEG/WebP-class disk & bundle sizes alongside 4x-8x compressed GPU VRAM residency.

use entelechy_host::{BlockFormat, BlockHint, Domain, Encoding, FieldData, Schema, Shape};

/// Payload version written in byte 0 of the 8-byte DCT payload header.
const DCT_VERSION: u8 = 1;

/// RGB channels are stored in BT.601 full-range YCbCr space (`ch == 4`).
pub const FLAG_YCBCR: u8 = 1 << 0;
/// Alpha channel is uniformly 255 and omitted from the compressed stream (`ch == 4`).
pub const FLAG_OPAQUE_ALPHA: u8 = 1 << 1;
/// Two-channel tangent-space normal map (renormalize mipmaps when building BC5).
pub const FLAG_NORMAL: u8 = 1 << 2;
/// Promote directly to hardware BC4/BC5/BC7 with full mipmaps on runtime load.
pub const FLAG_GPU_BC: u8 = 1 << 3;

/// Fixed byte length of the uncompressed DCT payload header preceding the zlib stream.
const HEADER_LEN: usize = 8;

/// Standard zigzag scan order mapping spectral band `k` (`0..64`) to `(v * 8 + u)`.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Standard Annex-K luminance quantization table (used for Y, single-channel, and alpha).
const LUMA_Q: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Standard Annex-K chrominance quantization table (used for Cb and Cr).
const CHROMA_Q: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Smooth gentle-slope quantization table for tangent-space normal XY planes:
/// preserves low/mid-frequency curvature without 8x8 block facets while trimming
/// sub-texel high-frequency noise.
const NORMAL_Q: [u16; 64] = [
    8, 10, 12, 16, 22, 28, 36, 44, 10, 11, 14, 18, 24, 32, 40, 48, 12, 14, 18, 22, 28, 36, 44, 52,
    16, 18, 22, 28, 34, 42, 50, 58, 22, 24, 28, 34, 42, 50, 58, 66, 28, 32, 36, 42, 50, 58, 66, 74,
    36, 40, 44, 50, 58, 66, 74, 82, 44, 48, 52, 58, 66, 74, 82, 90,
];

/// Precomputed orthonormal 1D DCT-II basis `C[u][x] = 0.5 * alpha(u) * cos((2x+1)*u*pi/16)`.
fn dct_basis() -> [[f32; 8]; 8] {
    let mut c = [[0.0f32; 8]; 8];
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let pi_16 = std::f32::consts::PI / 16.0;
    for (u, row) in c.iter_mut().enumerate() {
        let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
        for (x, slot) in row.iter_mut().enumerate() {
            *slot = 0.5 * alpha * (((2 * x + 1) * u) as f32 * pi_16).cos();
        }
    }
    c
}

/// Scales a base 8x8 quantization matrix by JPEG-style quality `1..=100`.
fn scaled_qtable(base: &[u16; 64], quality: u8) -> [u8; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [1u8; 64];
    for i in 0..64 {
        let v = ((u32::from(base[i]) * scale + 50) / 100).clamp(1, 255);
        out[i] = v as u8;
    }
    out
}

/// Orthonormal 2D forward DCT (`F = C * block * C^T`).
#[inline]
fn fdct_8x8(basis: &[[f32; 8]; 8], block: &[f32; 64], out: &mut [f32; 64]) {
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        let row = &block[y * 8..y * 8 + 8];
        for u in 0..8 {
            let b = &basis[u];
            tmp[y * 8 + u] = row[0] * b[0]
                + row[1] * b[1]
                + row[2] * b[2]
                + row[3] * b[3]
                + row[4] * b[4]
                + row[5] * b[5]
                + row[6] * b[6]
                + row[7] * b[7];
        }
    }
    for v in 0..8 {
        let bv = &basis[v];
        for u in 0..8 {
            out[v * 8 + u] = bv[0] * tmp[u]
                + bv[1] * tmp[8 + u]
                + bv[2] * tmp[16 + u]
                + bv[3] * tmp[24 + u]
                + bv[4] * tmp[32 + u]
                + bv[5] * tmp[40 + u]
                + bv[6] * tmp[48 + u]
                + bv[7] * tmp[56 + u];
        }
    }
}

/// Orthonormal 2D inverse DCT (`block = C^T * F * C`).
#[inline]
fn idct_8x8(basis: &[[f32; 8]; 8], coeff: &[f32; 64], out: &mut [f32; 64]) {
    let mut tmp = [0.0f32; 64];
    for v in 0..8 {
        let row = &coeff[v * 8..v * 8 + 8];
        for x in 0..8 {
            tmp[v * 8 + x] = row[0] * basis[0][x]
                + row[1] * basis[1][x]
                + row[2] * basis[2][x]
                + row[3] * basis[3][x]
                + row[4] * basis[4][x]
                + row[5] * basis[5][x]
                + row[6] * basis[6][x]
                + row[7] * basis[7][x];
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            out[y * 8 + x] = basis[0][y] * tmp[x]
                + basis[1][y] * tmp[8 + x]
                + basis[2][y] * tmp[16 + x]
                + basis[3][y] * tmp[24 + x]
                + basis[4][y] * tmp[32 + x]
                + basis[5][y] * tmp[40 + x]
                + basis[6][y] * tmp[48 + x]
                + basis[7][y] * tmp[56 + x];
        }
    }
}

/// Appends one signed quantized coefficient using compact 1-byte (`-127..=127`)
/// or 3-byte (`0x80` escape + `i16` LE) encoding.
#[inline]
fn push_coeff(out: &mut Vec<u8>, v: i16) {
    if (-127..=127).contains(&v) {
        out.push(v as i8 as u8);
    } else {
        out.push(0x80);
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Reads one signed quantized coefficient written by [`push_coeff`].
#[inline]
fn read_coeff(stream: &[u8], pos: &mut usize) -> Result<i16, String> {
    let b = *stream
        .get(*pos)
        .ok_or_else(|| "DCT coefficient stream ended early".to_owned())?;
    *pos += 1;
    if b != 0x80 {
        Ok(i16::from(b as i8))
    } else {
        let lo = *stream
            .get(*pos)
            .ok_or_else(|| "DCT escaped coefficient truncated".to_owned())?;
        let hi = *stream
            .get(*pos + 1)
            .ok_or_else(|| "DCT escaped coefficient truncated".to_owned())?;
        *pos += 2;
        Ok(i16::from_le_bytes([lo, hi]))
    }
}

/// Verifies `domain` and `schema` are a 1-, 2-, or 4-channel `Grid`/`Volume`
/// of `Float as unorm8`, returning the channel count.
pub fn validate_target(domain: Domain, schema: &Schema) -> Result<usize, String> {
    if domain.shape() == Shape::Rows
        || domain.width() == 0
        || domain.height() == 0
        || domain.depth() == 0
    {
        return Err("DCT encoding requires a non-empty Grid or Volume".to_owned());
    }
    let ch = schema.scalars().len();
    if !matches!(ch, 1 | 2 | 4) {
        return Err(format!(
            "DCT encoding supports 1-, 2-, or 4-channel textures, found {ch} channel(s)"
        ));
    }
    if schema.uniform_encoding() != Some(Encoding::Unorm8) {
        return Err(format!(
            "DCT encoding requires `unorm8` float channels, found {schema}"
        ));
    }
    Ok(ch)
}

/// Encodes interleaved `unorm8` pixels (`width * height * depth * ch` bytes)
/// into the `dct+zlib` binary payload (8-byte header + zlib stream).
pub fn encode_unorm8(
    domain: Domain,
    ch: usize,
    pixels: &[u8],
    quality: u8,
    normal_map: bool,
    gpu_bc: bool,
) -> Result<Vec<u8>, String> {
    if domain.shape() == Shape::Rows || !matches!(ch, 1 | 2 | 4) {
        return Err("DCT encoding requires a 1-, 2-, or 4-channel Grid or Volume".to_owned());
    }
    let w = domain.width() as usize;
    let h = domain.height() as usize;
    let layers = domain.depth() as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(layers))
        .and_then(|v| v.checked_mul(ch))
        .ok_or_else(|| "DCT texture dimensions overflow".to_owned())?;
    if pixels.len() != expected {
        return Err(format!(
            "DCT encoder expected {expected} pixel bytes, got {}",
            pixels.len()
        ));
    }

    let quality = quality.clamp(1, 100);
    let mut flags = 0u8;
    if gpu_bc {
        flags |= FLAG_GPU_BC;
    }
    if normal_map && ch == 2 {
        flags |= FLAG_NORMAL;
    }
    let opaque_alpha = if ch == 4 {
        let opaque = pixels.chunks_exact(4).all(|px| px[3] == 255);
        flags |= FLAG_YCBCR;
        if opaque {
            flags |= FLAG_OPAQUE_ALPHA;
        }
        opaque
    } else {
        false
    };

    let coded_planes: usize = match ch {
        1 => 1,
        2 => 2,
        4 => {
            if opaque_alpha {
                3
            } else {
                4
            }
        }
        _ => unreachable!(),
    };

    let qtables: Vec<[u8; 64]> = match ch {
        1 => vec![scaled_qtable(&LUMA_Q, quality)],
        2 => {
            let base = if normal_map { &NORMAL_Q } else { &LUMA_Q };
            let q = scaled_qtable(base, quality);
            vec![q, q]
        }
        4 => {
            let ql = scaled_qtable(&LUMA_Q, quality);
            let qc = scaled_qtable(&CHROMA_Q, quality);
            if opaque_alpha {
                vec![ql, qc, qc]
            } else {
                // Keep alpha slightly sharper than luma so cutouts/emissive masks stay crisp.
                let qa = scaled_qtable(&LUMA_Q, quality.saturating_add(6).min(100));
                vec![ql, qc, qc, qa]
            }
        }
        _ => unreachable!(),
    };

    let bx = w.div_ceil(8);
    let by = h.div_ceil(8);
    let blocks_per_layer = bx * by;
    let total_blocks = blocks_per_layer * layers;
    let basis = dct_basis();

    // Per-block quantized zigzag coefficients: `[block_idx * coded_planes + plane][band]`.
    let mut block_coeffs = vec![[0i16; 64]; total_blocks * coded_planes];

    let encode_block_slice = |start_block: usize, dst_chunks: &mut [[i16; 64]]| {
        let mut block_in = [[0.0f32; 64]; 4];
        let mut block_dct = [0.0f32; 64];
        for (local_b, dst_planes) in dst_chunks.chunks_exact_mut(coded_planes).enumerate() {
            let block_idx = start_block + local_b;
            let layer = block_idx / blocks_per_layer;
            let rem = block_idx % blocks_per_layer;
            let ty = rem / bx;
            let tx = rem % bx;
            let layer_off = layer * w * h * ch;
            for dy in 0..8 {
                let sy = (ty * 8 + dy).min(h - 1);
                for dx in 0..8 {
                    let sx = (tx * 8 + dx).min(w - 1);
                    let p = layer_off + (sy * w + sx) * ch;
                    let cell = dy * 8 + dx;
                    match ch {
                        1 => {
                            block_in[0][cell] = f32::from(pixels[p]) - 128.0;
                        }
                        2 => {
                            block_in[0][cell] = f32::from(pixels[p]) - 128.0;
                            block_in[1][cell] = f32::from(pixels[p + 1]) - 128.0;
                        }
                        4 => {
                            let r = f32::from(pixels[p]);
                            let g = f32::from(pixels[p + 1]);
                            let b = f32::from(pixels[p + 2]);
                            block_in[0][cell] = (0.299 * r + 0.587 * g + 0.114 * b) - 128.0;
                            block_in[1][cell] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                            block_in[2][cell] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                            if !opaque_alpha {
                                block_in[3][cell] = f32::from(pixels[p + 3]) - 128.0;
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
            for plane in 0..coded_planes {
                fdct_8x8(&basis, &block_in[plane], &mut block_dct);
                let qt = &qtables[plane];
                let dst = &mut dst_planes[plane];
                for (band, &zz) in ZIGZAG.iter().enumerate() {
                    let q = f32::from(qt[zz]);
                    dst[band] = (block_dct[zz] / q).round().clamp(-2048.0, 2047.0) as i16;
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = if total_blocks >= 256 {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .min(total_blocks)
        } else {
            1
        };
        if workers >= 2 {
            let blocks_per_chunk = total_blocks.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, chunk) in block_coeffs
                    .chunks_mut(blocks_per_chunk * coded_planes)
                    .enumerate()
                {
                    let start_block = chunk_idx * blocks_per_chunk;
                    scope.spawn(move || encode_block_slice(start_block, chunk));
                }
            });
        } else {
            encode_block_slice(0, &mut block_coeffs);
        }
    }
    #[cfg(target_arch = "wasm32")]
    encode_block_slice(0, &mut block_coeffs);

    // Serialize band-planar stream: [plane: 64B qtable, band 0 DPCM, bands 1..64 raw]
    let mut stream = Vec::with_capacity(coded_planes * (64 + total_blocks * 16));
    for plane in 0..coded_planes {
        stream.extend_from_slice(&qtables[plane]);
        // Band 0 (DC): DPCM per layer for strong spatial coherence.
        for layer in 0..layers {
            let mut prev = 0i16;
            let base = layer * blocks_per_layer;
            for i in 0..blocks_per_layer {
                let dc = block_coeffs[(base + i) * coded_planes + plane][0];
                let diff = dc.wrapping_sub(prev);
                push_coeff(&mut stream, diff);
                prev = dc;
            }
        }
        // Bands 1..64 (AC): contiguous spectral planes cluster zeros across the whole image.
        for band in 1..64 {
            for block in block_coeffs.iter().skip(plane).step_by(coded_planes) {
                push_coeff(&mut stream, block[band]);
            }
        }
    }

    let uncomp_len = u32::try_from(stream.len())
        .map_err(|_| "DCT coefficient stream exceeds 4 GiB".to_owned())?;
    let compressed = crate::deflate::zlib(&stream);
    let mut out = Vec::with_capacity(HEADER_LEN + compressed.len());
    out.push(DCT_VERSION);
    out.push(flags);
    out.push(quality);
    out.push(0);
    out.extend_from_slice(&uncomp_len.to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Decodes a `dct+zlib` payload back into interleaved `unorm8` pixels and its header flags.
pub fn decode_unorm8(domain: Domain, ch: usize, payload: &[u8]) -> Result<(Vec<u8>, u8), String> {
    if domain.shape() == Shape::Rows || !matches!(ch, 1 | 2 | 4) {
        return Err("DCT decoding requires a 1-, 2-, or 4-channel Grid or Volume".to_owned());
    }
    if payload.len() < HEADER_LEN {
        return Err("DCT payload is truncated".to_owned());
    }
    let version = payload[0];
    if version != DCT_VERSION {
        return Err(format!("unsupported DCT payload version {version}"));
    }
    let flags = payload[1];
    let uncomp_len = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let opaque_alpha = ch == 4 && (flags & FLAG_OPAQUE_ALPHA) != 0;
    let use_ycbcr = ch == 4 && (flags & FLAG_YCBCR) != 0;
    let coded_planes: usize = match ch {
        1 => 1,
        2 => 2,
        4 => {
            if opaque_alpha {
                3
            } else {
                4
            }
        }
        _ => unreachable!(),
    };

    let w = domain.width() as usize;
    let h = domain.height() as usize;
    let layers = domain.depth() as usize;
    let bx = w.div_ceil(8);
    let by = h.div_ceil(8);
    let blocks_per_layer = bx
        .checked_mul(by)
        .ok_or_else(|| "DCT block grid overflow".to_owned())?;
    let total_blocks = blocks_per_layer
        .checked_mul(layers)
        .ok_or_else(|| "DCT block count overflow".to_owned())?;
    // Each coefficient takes at most 3 bytes (`0x80` + i16), plus 64 bytes qtable per plane.
    let max_stream = coded_planes
        .checked_mul(
            total_blocks
                .checked_mul(64 * 3)
                .and_then(|v| v.checked_add(64))
                .ok_or_else(|| "DCT stream bound overflow".to_owned())?,
        )
        .ok_or_else(|| "DCT stream bound overflow".to_owned())?;
    if uncomp_len > max_stream {
        return Err(format!(
            "DCT payload declares {uncomp_len} bytes, exceeding maximum {max_stream}"
        ));
    }

    let stream = crate::inflate::unzlib(&payload[HEADER_LEN..], uncomp_len)
        .map_err(|e| format!("DCT zlib stream: {e}"))?;
    if stream.len() != uncomp_len {
        return Err(format!(
            "DCT stream inflated to {} bytes, expected {uncomp_len}",
            stream.len()
        ));
    }

    let mut pos = 0usize;
    let mut qtables = Vec::with_capacity(coded_planes);
    let mut coeffs: Vec<Vec<i16>> = Vec::with_capacity(coded_planes);
    for _ in 0..coded_planes {
        let qt_slice = stream
            .get(pos..pos + 64)
            .ok_or_else(|| "DCT quantization table is truncated".to_owned())?;
        let mut qt = [1u8; 64];
        qt.copy_from_slice(qt_slice);
        pos += 64;
        qtables.push(qt);

        let mut plane = vec![0i16; 64 * total_blocks];
        for layer in 0..layers {
            let mut prev = 0i16;
            let base = layer * blocks_per_layer;
            for i in 0..blocks_per_layer {
                let diff = read_coeff(&stream, &mut pos)?;
                prev = prev.wrapping_add(diff);
                plane[base + i] = prev;
            }
        }
        for band in 1..64 {
            let band_base = band * total_blocks;
            for i in 0..total_blocks {
                plane[band_base + i] = read_coeff(&stream, &mut pos)?;
            }
        }
        coeffs.push(plane);
    }
    if pos != stream.len() {
        return Err(format!(
            "DCT stream has {} trailing byte(s)",
            stream.len() - pos
        ));
    }

    let basis = dct_basis();
    let layer_bytes = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(ch))
        .ok_or_else(|| "DCT output pixel count overflow".to_owned())?;
    let total_bytes = layer_bytes
        .checked_mul(layers)
        .ok_or_else(|| "DCT output pixel count overflow".to_owned())?;
    let mut pixels = vec![0u8; total_bytes];
    let row_bytes = w * ch;
    let strip_bytes = 8 * row_bytes;

    let decode_strip_slice = |layer: usize, start_ty: usize, dst: &mut [u8]| {
        let mut block_q = [0.0f32; 64];
        let mut block_out = [[0.0f32; 64]; 4];
        let strip_count = dst.len().div_ceil(strip_bytes);
        for local_ty in 0..strip_count {
            let ty = start_ty + local_ty;
            let y_base = ty * 8;
            let y_end = (y_base + 8).min(h) - y_base;
            let strip_off = local_ty * strip_bytes;
            for tx in 0..bx {
                let block_idx = layer * blocks_per_layer + ty * bx + tx;
                for plane in 0..coded_planes {
                    let qt = &qtables[plane];
                    let src = &coeffs[plane];
                    for (band, &zz) in ZIGZAG.iter().enumerate() {
                        block_q[zz] =
                            f32::from(src[band * total_blocks + block_idx]) * f32::from(qt[zz]);
                    }
                    idct_8x8(&basis, &block_q, &mut block_out[plane]);
                }
                let x_end = (tx * 8 + 8).min(w) - tx * 8;
                for dy in 0..y_end {
                    let row_off = strip_off + dy * row_bytes;
                    for dx in 0..x_end {
                        let sx = tx * 8 + dx;
                        let cell = dy * 8 + dx;
                        let p = row_off + sx * ch;
                        match ch {
                            1 => {
                                dst[p] =
                                    (block_out[0][cell] + 128.0).round().clamp(0.0, 255.0) as u8;
                            }
                            2 => {
                                dst[p] =
                                    (block_out[0][cell] + 128.0).round().clamp(0.0, 255.0) as u8;
                                dst[p + 1] =
                                    (block_out[1][cell] + 128.0).round().clamp(0.0, 255.0) as u8;
                            }
                            4 => {
                                if use_ycbcr {
                                    let y0 = block_out[0][cell] + 128.0;
                                    let cb = block_out[1][cell];
                                    let cr = block_out[2][cell];
                                    dst[p] = (y0 + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                                    dst[p + 1] = (y0 - 0.344_136 * cb - 0.714_136 * cr)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8;
                                    dst[p + 2] = (y0 + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                                } else {
                                    dst[p] = (block_out[0][cell] + 128.0).round().clamp(0.0, 255.0)
                                        as u8;
                                    dst[p + 1] =
                                        (block_out[1][cell] + 128.0).round().clamp(0.0, 255.0)
                                            as u8;
                                    dst[p + 2] =
                                        (block_out[2][cell] + 128.0).round().clamp(0.0, 255.0)
                                            as u8;
                                }
                                dst[p + 3] = if opaque_alpha {
                                    255
                                } else {
                                    (block_out[3][cell] + 128.0).round().clamp(0.0, 255.0) as u8
                                };
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
    };

    for (layer, layer_pixels) in pixels.chunks_exact_mut(layer_bytes).enumerate() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = if blocks_per_layer >= 256 && by >= 2 {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
                    .min(by)
            } else {
                1
            };
            if workers >= 2 {
                let strips_per_chunk = by.div_ceil(workers);
                let chunk_bytes = strips_per_chunk * strip_bytes;
                std::thread::scope(|scope| {
                    for (chunk_idx, chunk) in layer_pixels.chunks_mut(chunk_bytes).enumerate() {
                        let start_ty = chunk_idx * strips_per_chunk;
                        scope.spawn(move || decode_strip_slice(layer, start_ty, chunk));
                    }
                });
                continue;
            }
        }
        decode_strip_slice(layer, 0, layer_pixels);
    }

    Ok((pixels, flags))
}

/// Decodes a `dct+zlib` payload into a [`FieldData`]. When `promote_bc` is true
/// and [`FLAG_GPU_BC`] is set, attaches a [`BlockHint`] so BC-capable GPU
/// backends transcode the decoded `unorm8` texels directly into mipmapped
/// hardware `BC4`/`BC5`/`BC7` on-device without burning CPU cycles on load,
/// while CPU/JIT and non-BC devices read the exact `unorm8` pixels directly.
pub fn decode_field(
    schema: Schema,
    domain: Domain,
    payload: &[u8],
    promote_bc: bool,
) -> Result<FieldData, String> {
    let ch = validate_target(domain, &schema)?;
    let (pixels, flags) = decode_unorm8(domain, ch, payload)?;
    let mut words = Vec::with_capacity(pixels.len().div_ceil(4));
    let mut chunks = pixels.chunks_exact(4);
    words.extend(
        chunks
            .by_ref()
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])),
    );
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        words.push(u32::from_le_bytes(tail));
    }
    let mut data = FieldData::from_storage(schema, domain, words).map_err(|e| e.to_string())?;
    if promote_bc
        && (flags & FLAG_GPU_BC) != 0
        && let Some(format) = BlockFormat::for_channels(ch)
    {
        let normal_map = (flags & FLAG_NORMAL) != 0 && format == BlockFormat::Bc5RgUnorm;
        data = data.with_block_hint(BlockHint { format, normal_map });
    }
    Ok(data)
}

/// Extracts `unorm8` pixels of `target_ch` channels from an arbitrary `FieldData`
/// (`Grid`/`Volume`), optionally extracting one channel (`channel_pick`), and
/// optionally downscaling so `max(width, height) <= max_size` with box filtering
/// (and unit-normal renormalization when `normal_map` is true).
pub fn prepare_unorm8(
    data: &FieldData,
    target_ch: usize,
    channel_pick: Option<usize>,
    max_size: Option<u32>,
    normal_map: bool,
) -> Result<(Domain, Vec<u8>), String> {
    let domain = data.domain();
    if domain.shape() == Shape::Rows || !matches!(target_ch, 1 | 2 | 4) {
        return Err(
            "DCT texture preparation requires a 1-, 2-, or 4-channel Grid or Volume".into(),
        );
    }
    let src_ch = data.schema().value_words();
    if let Some(pick) = channel_pick {
        if target_ch != 1 {
            return Err("--channel extraction produces a 1-channel texture".into());
        }
        if pick >= src_ch {
            return Err(format!(
                "channel index {pick} out of range for {src_ch}-channel input"
            ));
        }
    }
    let count = domain.count();
    let values = data.values();
    let mut pixels = vec![0u8; count * target_ch];
    for i in 0..count {
        let base = i * src_ch;
        if let Some(pick) = channel_pick {
            pixels[i] = crate::byte(f32::from_bits(values[base + pick]));
        } else {
            for c in 0..target_ch {
                let v = if c < src_ch {
                    f32::from_bits(values[base + c])
                } else if c == 3 {
                    1.0
                } else {
                    0.0
                };
                pixels[i * target_ch + c] = crate::byte(v);
            }
        }
    }
    let mut cur_dom = domain;
    if let Some(limit) = max_size
        && limit > 0
        && (cur_dom.width() > limit || cur_dom.height() > limit)
    {
        let scale = (cur_dom.width().max(cur_dom.height()) as f64) / f64::from(limit);
        let nw = ((cur_dom.width() as f64 / scale).round() as u32).max(1);
        let nh = ((cur_dom.height() as f64 / scale).round() as u32).max(1);
        pixels = resample_box(cur_dom, target_ch, &pixels, nw, nh, normal_map);
        cur_dom = if cur_dom.depth() > 1 {
            Domain::Volume(nw, nh, cur_dom.depth())
        } else {
            Domain::Grid(nw, nh)
        };
    }
    Ok((cur_dom, pixels))
}

/// Area-averaging box downsampler over each 2D layer, renormalizing tangent-space
/// normal XY pairs when `normal_map` is true.
fn resample_box(
    src_dom: Domain,
    ch: usize,
    src: &[u8],
    dst_w: u32,
    dst_h: u32,
    normal_map: bool,
) -> Vec<u8> {
    let sw = src_dom.width() as usize;
    let sh = src_dom.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let layers = src_dom.depth() as usize;
    let mut out = vec![0u8; dw * dh * layers * ch];
    for layer in 0..layers {
        let s_off = layer * sw * sh * ch;
        let d_off = layer * dw * dh * ch;
        for dy in 0..dh {
            let y0 = dy * sh / dh;
            let y1 = ((dy + 1) * sh / dh).max(y0 + 1).min(sh);
            for dx in 0..dw {
                let x0 = dx * sw / dw;
                let x1 = ((dx + 1) * sw / dw).max(x0 + 1).min(sw);
                let dst_p = d_off + (dy * dw + dx) * ch;
                if normal_map && ch == 2 {
                    let mut nx = 0.0f32;
                    let mut ny = 0.0f32;
                    let mut nz = 0.0f32;
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            let sp = s_off + (sy * sw + sx) * 2;
                            let x = f32::from(src[sp]) * (2.0 / 255.0) - 1.0;
                            let y = f32::from(src[sp + 1]) * (2.0 / 255.0) - 1.0;
                            let z = (1.0 - x * x - y * y).max(0.0).sqrt();
                            nx += x;
                            ny += y;
                            nz += z;
                        }
                    }
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let (ux, uy) = if len > 1e-6 {
                        (nx / len, ny / len)
                    } else {
                        (0.0, 0.0)
                    };
                    out[dst_p] = ((ux * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[dst_p + 1] = ((uy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                } else {
                    let mut acc = [0u32; 4];
                    let mut n = 0u32;
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            let sp = s_off + (sy * sw + sx) * ch;
                            for c in 0..ch {
                                acc[c] += u32::from(src[sp + c]);
                            }
                            n += 1;
                        }
                    }
                    let half = n / 2;
                    for c in 0..ch {
                        out[dst_p + c] = ((acc[c] + half) / n) as u8;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct_round_trips_smooth_1_2_and_4_channel_textures_with_high_psnr_and_compression() {
        let domain = Domain::Grid(64, 64);
        for (ch, normal) in [(1, false), (2, true), (4, false)] {
            let mut pixels = vec![0u8; 64 * 64 * ch];
            for y in 0..64usize {
                for x in 0..64usize {
                    let p = (y * 64 + x) * ch;
                    let fx = x as f32 / 63.0;
                    let fy = y as f32 / 63.0;
                    pixels[p] = ((0.5 + 0.4 * (fx * 6.0).sin() * (fy * 5.0).cos()) * 255.0) as u8;
                    if ch >= 2 {
                        pixels[p + 1] = ((0.5 + 0.35 * (fx * 4.0 + fy * 3.0).cos()) * 255.0) as u8;
                    }
                    if ch == 4 {
                        pixels[p + 2] = ((0.2 + 0.6 * fx) * 255.0) as u8;
                        // Non-opaque emissive island in center
                        pixels[p + 3] = if (20..44).contains(&x) && (20..44).contains(&y) {
                            120
                        } else {
                            255
                        };
                    }
                }
            }
            let payload = encode_unorm8(domain, ch, &pixels, 88, normal, true).unwrap();
            assert!(
                payload.len() * 3 < pixels.len(),
                "ch={ch}: payload {} vs raw {}",
                payload.len(),
                pixels.len()
            );
            let (decoded, flags) = decode_unorm8(domain, ch, &payload).unwrap();
            assert_eq!(flags & FLAG_GPU_BC, FLAG_GPU_BC);
            assert_eq!((flags & FLAG_NORMAL) != 0, normal);
            let mse: f64 = pixels
                .iter()
                .zip(&decoded)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / pixels.len() as f64;
            let psnr = if mse < 1e-9 {
                99.0
            } else {
                10.0 * (255.0f64 * 255.0 / mse).log10()
            };
            assert!(psnr > 36.0, "ch={ch}: PSNR {psnr:.2} dB too low");

            // Runtime decode keeps exact unorm8 texels with a GPU BlockHint so
            // BC-capable GPUs transcode on-device with zero CPU BC encode cost.
            let schema = BlockFormat::for_channels(ch).unwrap().schema();
            let bc_field = decode_field(schema, domain, &payload, true).unwrap();
            let hint = bc_field
                .block_hint()
                .expect("dct+zlib texture carries GPU BC promotion hint");
            assert_eq!(hint.format, BlockFormat::for_channels(ch).unwrap());
            assert_eq!(hint.normal_map, normal && ch == 2);
        }
    }

    #[test]
    fn opaque_rgba_omits_alpha_plane_and_restores_255() {
        let domain = Domain::Grid(32, 32);
        let mut pixels = vec![255u8; 32 * 32 * 4];
        for i in 0..32 * 32 {
            pixels[i * 4] = ((i * 7) & 255) as u8;
            pixels[i * 4 + 1] = ((i * 13) & 255) as u8;
            pixels[i * 4 + 2] = 180;
        }
        let payload = encode_unorm8(domain, 4, &pixels, 85, false, true).unwrap();
        let (decoded, flags) = decode_unorm8(domain, 4, &payload).unwrap();
        assert_ne!(flags & FLAG_OPAQUE_ALPHA, 0);
        assert!(decoded.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn non_multiple_of_eight_dimensions_and_corrupt_streams_are_handled() {
        let domain = Domain::Grid(19, 13);
        let pixels: Vec<u8> = (0..19 * 13).map(|i| (i % 251) as u8).collect();
        let payload = encode_unorm8(domain, 1, &pixels, 90, false, false).unwrap();
        let (decoded, _) = decode_unorm8(domain, 1, &payload).unwrap();
        assert_eq!(decoded.len(), 19 * 13);

        // Inflated size bomb check.
        let mut bad = payload.clone();
        bad[4..8].copy_from_slice(&999_999_999u32.to_le_bytes());
        assert!(decode_unorm8(domain, 1, &bad).is_err());
    }
}
