//! The native `veil` operation's contract, and the CPU reference the
//! interpreter and the JIT each run. It is the fast path of the `raster`
//! package's `veil.esn` and `veil_textured.esn` presets, summing order-
//! independent translucent triangles over an opaque surface.
//!
//! Contract (`native.veil@1`):
//! - input 0, `vertices`: rows of `clip: Vec4, normal: Vec3, uv: Vec2`.
//! - input 1, `triangles`: rows of three `Int` vertex indices, clamped into
//!   range.
//! - input 2, `tints`: rows of `Vec4` (`rgb` premultiplied added HDR light,
//!   `a` absorption in `[0, 0.999]`), one row per vertex, interpolated
//!   perspective-correct by `1 / w`.
//! - input 3, `surface`: a grid of `Surface` (`depth: Float, normal: Vec3,
//!   uv: Vec2, id: Int`), whose nearest opaque depth each fragment tests
//!   against (`1.0` where `id < 0`). The output domain may match `surface`
//!   or differ (for example half-resolution glow); each output pixel tests
//!   `surface` at `floor((pixel + 0.5) * size(surface) / size(light))`.
//! - param 0, `soft`: depth window over which a fragment fades to zero as it
//!   approaches the opaque surface behind it (`0.0` disables soft fade).
//! - output, `light`: a grid of `Vec4`, holding summed premultiplied light in
//!   `rgb` and remaining surface transmittance `exp(-sum(-ln(1 - a * fade)))`
//!   in `a`.
//!
//! Textured form (`native.veil@2`):
//! - input 4, `sprite`: a 4-float `Grid` (`Image`, any float storage
//!   encoding), sampled bilinearly at fragment `uv` as
//!   `at_linear(sprite, uv * size(sprite))`. Each fragment's tint becomes
//!   `vec4(max(tint.rgb, 0) * max(tex.rgb, 0) * a, clamp(tint.a, 0, 0.999) * a)`
//!   where `a = clamp(tex.a, 0, 1)`.

use entelechy_abi::{Handle, Invocation, Scalar, Schema, Scope, Shape};

use crate::ExecutionError;
use crate::raster::{
    SURFACE_WORDS, TRIANGLE_WORDS, VERTEX_WORDS, mask_schema, surface_schema, triangle_schema,
    vertex_schema,
};

/// Fixed-point scale matching `raster.entpkg/kernels/veil.ent` (`veil_scale()`).
pub const VEIL_SCALE: f32 = 1024.0;

/// Words per `Vec4` tint or output light element.
pub const VEIL_WORDS: usize = 4;

/// Maximum absorption per fragment before clamping, matching `veil.ent`.
pub const MAX_ABSORB: f32 = 0.999;

/// The layout of `tints` and the `light` output: four floats (`Vec4`).
pub fn light_schema() -> Schema {
    Schema::new(vec![Scalar::Float; VEIL_WORDS])
}

/// Validated handles and parameters for `native.veil@1` or `native.veil@2`.
#[derive(Clone, Copy, Debug)]
pub struct VeilInputs {
    /// Vertex rows (`clip: Vec4, normal: Vec3, uv: Vec2`).
    pub vertices: Handle,
    /// Triangle index rows (`a: Int, b: Int, c: Int`).
    pub triangles: Handle,
    /// Per-vertex tint rows (`Vec4`).
    pub tints: Handle,
    /// Opaque depth surface grid (`Grid<Surface>`).
    pub surface: Handle,
    /// Optional bilinear sprite texture (`Grid<Vec4>` / `Image`) for `@2`.
    pub sprite: Option<Handle>,
    /// Soft-depth fade window in clip-space depth units (`0.0` disables fade).
    pub soft: f32,
}

/// Optional sprite texture sampled per fragment in [`veil_words`].
pub struct Sprite<'s> {
    /// Decoded `f32` RGBA words, four per texel.
    pub words: &'s [u32],
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
}

/// Validates a `native.veil@1` invocation against the contract.
pub fn check_veil(
    invocation: &Invocation,
    scope: &Scope<'_>,
) -> Result<VeilInputs, ExecutionError> {
    check_veil_with(invocation, scope, false)
}

/// Validates a `native.veil@2` (textured) invocation against the contract.
pub fn check_veil_textured(
    invocation: &Invocation,
    scope: &Scope<'_>,
) -> Result<VeilInputs, ExecutionError> {
    check_veil_with(invocation, scope, true)
}

fn check_veil_with(
    invocation: &Invocation,
    scope: &Scope<'_>,
    textured: bool,
) -> Result<VeilInputs, ExecutionError> {
    let wanted = if textured { 5 } else { 4 };
    if invocation.inputs.len() != wanted {
        return Err(ExecutionError::InputCount {
            expected: wanted,
            actual: invocation.inputs.len(),
        });
    }
    let vertices = invocation.inputs[0];
    let triangles = invocation.inputs[1];
    let tints = invocation.inputs[2];
    let surface = invocation.inputs[3];
    let sprite = textured.then(|| invocation.inputs[4]);
    let contract = |message: String| ExecutionError::Device(format!("veil: {message}"));

    if scope.schema(vertices)? != vertex_schema() {
        return Err(contract(
            "`vertices` must be rows of `clip: Vec4, normal: Vec3, uv: Vec2`".into(),
        ));
    }
    if scope.size(vertices)?.shape() != Shape::Rows {
        return Err(contract("`vertices` must be rows".into()));
    }
    if scope.schema(triangles)? != triangle_schema() {
        return Err(contract(
            "`triangles` must be rows of three `Int` indices".into(),
        ));
    }
    if scope.size(triangles)?.shape() != Shape::Rows {
        return Err(contract("`triangles` must be rows".into()));
    }
    if scope.schema(tints)? != light_schema() {
        return Err(contract("`tints` must be rows of `Vec4`".into()));
    }
    if scope.size(tints)?.shape() != Shape::Rows {
        return Err(contract("`tints` must be rows".into()));
    }
    if scope.schema(surface)? != surface_schema() {
        return Err(contract(
            "`surface` must be a grid of `depth: Float, normal: Vec3, uv: Vec2, id: Int`".into(),
        ));
    }
    if scope.size(surface)?.shape() != Shape::Grid {
        return Err(contract("`surface` must be a grid".into()));
    }
    if let Some(sprite_h) = sprite {
        if scope.schema(sprite_h)?.scalars() != mask_schema().scalars() {
            return Err(contract("`sprite` must be a 4-float Image".into()));
        }
        if scope.size(sprite_h)?.shape() != Shape::Grid {
            return Err(contract("`sprite` must be a grid".into()));
        }
    }
    if invocation.domain.shape() != Shape::Grid {
        return Err(ExecutionError::DomainShape {
            expected: Shape::Grid,
            actual: invocation.domain.shape(),
        });
    }
    if invocation.domain.is_empty() {
        return Err(ExecutionError::EmptyDomain);
    }
    let soft = match invocation.params.first() {
        Some(entelechy_abi::Value::Float(value)) => *value,
        _ => 0.0,
    };
    let out_schema = light_schema();
    scope.can_hold(&[(&out_schema, invocation.domain)])?;
    Ok(VeilInputs {
        vertices,
        triangles,
        tints,
        surface,
        sprite,
        soft,
    })
}

/// Bilinear RGBA sample matching `at_linear(sprite, uv * size(sprite))`.
pub fn sample_sprite_rgba(words: &[u32], width: u32, height: u32, uv: [f32; 2]) -> [f32; 4] {
    if width == 0 || height == 0 || words.is_empty() {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let at = |x: i64, y: i64| -> [f32; 4] {
        let x = x.clamp(0, width as i64 - 1) as usize;
        let y = y.clamp(0, height as i64 - 1) as usize;
        let base = (y * width as usize + x) * 4;
        [
            f32::from_bits(words[base]),
            f32::from_bits(words[base + 1]),
            f32::from_bits(words[base + 2]),
            f32::from_bits(words[base + 3]),
        ]
    };
    let place = |v: f32, size: u32| -> (i64, f32) {
        let scaled = v * size as f32 - 0.5;
        let floor = scaled.floor();
        let frac = if scaled.is_finite() {
            scaled - floor
        } else {
            0.0
        };
        (if floor.is_finite() { floor as i64 } else { 0 }, frac)
    };
    let (x0, fx) = place(uv[0], width);
    let (y0, fy) = place(uv[1], height);
    let c00 = at(x0, y0);
    let c10 = at(x0 + 1, y0);
    let c01 = at(x0, y0 + 1);
    let c11 = at(x0 + 1, y0 + 1);
    std::array::from_fn(|k| {
        let top = c00[k] + (c10[k] - c00[k]) * fx;
        let bot = c01[k] + (c11[k] - c01[k]) * fx;
        top + (bot - top) * fy
    })
}

/// Executes `native.veil@1` on the CPU into a new `Grid<Vec4>`.
pub fn veil(invocation: &Invocation, scope: &mut Scope<'_>) -> Result<Vec<Handle>, ExecutionError> {
    let inp = check_veil(invocation, scope)?;
    execute_cpu(inp, invocation.domain, scope)
}

/// Executes `native.veil@2` (textured) on the CPU into a new `Grid<Vec4>`.
pub fn veil_textured(
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let inp = check_veil_textured(invocation, scope)?;
    execute_cpu(inp, invocation.domain, scope)
}

fn execute_cpu(
    inp: VeilInputs,
    domain: entelechy_abi::Domain,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let surf_size = scope.size(inp.surface)?;
    let vertices = scope.values(inp.vertices)?;
    let triangles = scope.values(inp.triangles)?;
    let tints = scope.values(inp.tints)?;
    let surface = scope.values(inp.surface)?;
    let sprite_data = match inp.sprite {
        Some(h) => {
            let sz = scope.size(h)?;
            Some((scope.values(h)?, sz.width(), sz.height()))
        }
        None => None,
    };
    let sprite = sprite_data.as_ref().map(|(words, w, h)| Sprite {
        words,
        width: *w,
        height: *h,
    });
    let words = veil_words(
        &vertices,
        &triangles,
        &tints,
        &surface,
        surf_size.width(),
        surf_size.height(),
        domain.width(),
        domain.height(),
        inp.soft,
        sprite,
    );
    let output = scope.create(light_schema(), domain)?;
    if let Err(error) = scope.write_values(output, &words) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
    z: f32,
    inv_w: f32,
}

fn edge(a: &Point, b: &Point, px: f32, py: f32) -> f32 {
    (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
}

/// Rasterizes translucent triangles into `Grid<Vec4>` words using the exact
/// order-independent fixed-point rule of `packages/raster.entpkg/kernels/veil.ent`.
#[allow(clippy::too_many_arguments)]
pub fn veil_words(
    vertices: &[u32],
    triangles: &[u32],
    tints: &[u32],
    surface: &[u32],
    surf_w: u32,
    surf_h: u32,
    width: u32,
    height: u32,
    soft: f32,
    sprite: Option<Sprite<'_>>,
) -> Vec<u32> {
    let pixels = (width as usize).saturating_mul(height as usize);
    let mut sums = vec![[0i64; 4]; pixels];

    let vertex_count = vertices.len() / VERTEX_WORDS;
    let tint_count = tints.len() / VEIL_WORDS;
    let tri_count = triangles.len() / TRIANGLE_WORDS;

    if vertex_count > 0 && tint_count > 0 && tri_count > 0 && surf_w > 0 && surf_h > 0 {
        let float = f32::from_bits;
        let point = |index: u32| -> Option<Point> {
            let base = index as usize * VERTEX_WORDS;
            let clip: [f32; 4] = std::array::from_fn(|k| float(vertices[base + k]));
            if clip.iter().any(|v| !v.is_finite()) || clip[3] <= 0.0 {
                return None;
            }
            let inv_w = 1.0 / clip[3];
            Some(Point {
                x: (clip[0] * inv_w * 0.5 + 0.5) * width as f32,
                y: (0.5 - clip[1] * inv_w * 0.5) * height as f32,
                z: clip[2] * inv_w,
                inv_w,
            })
        };
        let tint_of = |index: u32| -> [f32; 4] {
            let clamped = (index as usize).min(tint_count - 1);
            let base = clamped * VEIL_WORDS;
            std::array::from_fn(|k| float(tints[base + k]))
        };
        let uv_of = |index: u32| -> [f32; 2] {
            let base = index as usize * VERTEX_WORDS + 7;
            [float(vertices[base]), float(vertices[base + 1])]
        };

        let sx_scale = surf_w as f32 / width as f32;
        let sy_scale = surf_h as f32 / height as f32;
        let surf_max_x = (surf_w - 1) as usize;
        let surf_max_y = (surf_h - 1) as usize;

        for tri in triangles[..tri_count * TRIANGLE_WORDS]
            .as_chunks::<TRIANGLE_WORDS>()
            .0
        {
            let clamp_v = |w: u32| (w as i32).clamp(0, vertex_count as i32 - 1) as u32;
            let (ia, ib, ic) = (clamp_v(tri[0]), clamp_v(tri[1]), clamp_v(tri[2]));
            let (Some(a), Some(b), Some(c)) = (point(ia), point(ib), point(ic)) else {
                continue;
            };
            if (a.x == b.x && a.y == b.y)
                || (b.x == c.x && b.y == c.y)
                || (a.x == c.x && a.y == c.y)
            {
                continue;
            }
            let (b, c, ib, ic) = if edge(&a, &b, c.x, c.y) < 0.0 {
                (c, b, ic, ib)
            } else {
                (b, c, ib, ic)
            };
            let area = edge(&a, &b, c.x, c.y);
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            let x0 = (a.x.min(b.x).min(c.x) - 0.5).ceil().max(0.0);
            let y0 = (a.y.min(b.y).min(c.y) - 0.5).ceil().max(0.0);
            let x1 = (a.x.max(b.x).max(c.x) - 0.5)
                .floor()
                .min(width as f32 - 1.0);
            let y1 = (a.y.max(b.y).max(c.y) - 0.5)
                .floor()
                .min(height as f32 - 1.0);
            if x1 < x0 || y1 < y0 {
                continue;
            }

            let ta = tint_of(ia);
            let tb = tint_of(ib);
            let tc = tint_of(ic);
            let (uva, uvb, uvc) = if sprite.is_some() {
                (uv_of(ia), uv_of(ib), uv_of(ic))
            } else {
                ([0.0; 2], [0.0; 2], [0.0; 2])
            };

            let inv_area = 1.0 / area;
            for py in (y0 as u32)..=(y1 as u32) {
                let p_y = py as f32 + 0.5;
                let sy = ((p_y * sy_scale).floor().max(0.0) as usize).min(surf_max_y);
                let row_dst = py as usize * width as usize;
                let surf_row = sy * surf_w as usize;
                for px in (x0 as u32)..=(x1 as u32) {
                    let p_x = px as f32 + 0.5;
                    let w0 = edge(&b, &c, p_x, p_y);
                    let w1 = edge(&c, &a, p_x, p_y);
                    let w2 = edge(&a, &b, p_x, p_y);
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let l0 = w0 * inv_area;
                    let l1 = w1 * inv_area;
                    let l2 = w2 * inv_area;
                    let z = l0 * a.z + l1 * b.z + l2 * c.z;
                    let sx = ((p_x * sx_scale).floor().max(0.0) as usize).min(surf_max_x);
                    let s_base = (surf_row + sx) * SURFACE_WORDS;
                    let s_id = surface[s_base + 6] as i32;
                    let behind = if s_id >= 0 {
                        float(surface[s_base])
                    } else {
                        1.0
                    };
                    if !(z >= 0.0 && z < behind) {
                        continue;
                    }
                    let fade = if soft > 0.0 {
                        ((behind - z) / soft).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    if fade <= 0.0 {
                        continue;
                    }
                    let l0w = l0 * a.inv_w;
                    let l1w = l1 * b.inv_w;
                    let l2w = l2 * c.inv_w;
                    let inv_w = l0w + l1w + l2w;
                    if !inv_w.is_finite() || inv_w == 0.0 {
                        continue;
                    }
                    let rcp_w = 1.0 / inv_w;
                    let mut tint: [f32; 4] =
                        std::array::from_fn(|k| (l0w * ta[k] + l1w * tb[k] + l2w * tc[k]) * rcp_w);
                    if let Some(spr) = &sprite {
                        let u = (l0w * uva[0] + l1w * uvb[0] + l2w * uvc[0]) * rcp_w;
                        let v = (l0w * uva[1] + l1w * uvb[1] + l2w * uvc[1]) * rcp_w;
                        let tx = sample_sprite_rgba(spr.words, spr.width, spr.height, [u, v]);
                        let a_tex = tx[3].clamp(0.0, 1.0);
                        tint[0] = tint[0].max(0.0) * tx[0].max(0.0) * a_tex;
                        tint[1] = tint[1].max(0.0) * tx[1].max(0.0) * a_tex;
                        tint[2] = tint[2].max(0.0) * tx[2].max(0.0) * a_tex;
                        tint[3] = tint[3].clamp(0.0, MAX_ABSORB) * a_tex;
                    }
                    let acc = &mut sums[row_dst + px as usize];
                    for k in 0..3 {
                        let light = (tint[k].max(0.0) * fade * VEIL_SCALE).round_ties_even();
                        if light.is_finite() {
                            acc[k] += light as i64;
                        }
                    }
                    let alpha = (tint[3] * fade).clamp(0.0, MAX_ABSORB);
                    let absorb = (-(1.0 - alpha).ln() * VEIL_SCALE).round_ties_even();
                    if absorb.is_finite() {
                        acc[3] += absorb as i64;
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(pixels * VEIL_WORDS);
    for acc in &sums {
        out.push((acc[0] as f32 / VEIL_SCALE).to_bits());
        out.push((acc[1] as f32 / VEIL_SCALE).to_bits());
        out.push((acc[2] as f32 / VEIL_SCALE).to_bits());
        out.push((-(acc[3] as f32 / VEIL_SCALE)).exp().to_bits());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::rasterize_words;

    fn vertex(clip: [f32; 4], uv: [f32; 2]) -> [u32; VERTEX_WORDS] {
        [
            clip[0].to_bits(),
            clip[1].to_bits(),
            clip[2].to_bits(),
            clip[3].to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            uv[0].to_bits(),
            uv[1].to_bits(),
        ]
    }

    fn quad_verts(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> Vec<u32> {
        let mut out = Vec::new();
        out.extend(vertex([x0, y0, z, 1.0], [0.0, 1.0]));
        out.extend(vertex([x1, y0, z, 1.0], [1.0, 1.0]));
        out.extend(vertex([x1, y1, z, 1.0], [1.0, 0.0]));
        out.extend(vertex([x0, y1, z, 1.0], [0.0, 0.0]));
        out
    }

    fn tint_quad(t: [f32; 4]) -> Vec<u32> {
        let one: Vec<u32> = t.into_iter().map(f32::to_bits).collect();
        [one.clone(), one.clone(), one.clone(), one].concat()
    }

    fn pixel(words: &[u32], x: u32, y: u32, width: u32) -> [f32; 4] {
        let base = (y * width + x) as usize * 4;
        std::array::from_fn(|k| f32::from_bits(words[base + k]))
    }

    #[test]
    fn veil_is_order_independent_depth_tested_and_soft_faded() {
        let mut verts = Vec::new();
        verts.extend(quad_verts(-1.0, 0.0, -1.0, 1.0, 0.5)); // opaque left half
        verts.extend(quad_verts(-1.0, 1.0, -1.0, 1.0, 0.3)); // front sheet
        verts.extend(quad_verts(-1.0, 1.0, -1.0, 1.0, 0.7)); // back sheet
        verts.extend(quad_verts(-1.0, 1.0, -1.0, 1.0, 0.45)); // soft sheet

        let mut tints = Vec::new();
        tints.extend(tint_quad([0.0, 0.0, 0.0, 0.0]));
        tints.extend(tint_quad([0.5, 0.25, 0.0, 0.5]));
        tints.extend(tint_quad([0.0, 0.0, 1.0, 0.5]));
        tints.extend(tint_quad([1.0, 0.0, 0.0, 0.0]));

        let opaque = [0u32, 1, 2, 0, 2, 3];
        let surface = rasterize_words(&verts, &opaque, 64, 32);

        let sheets_fwd = [4u32, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11];
        let sheets_rev = [8u32, 10, 11, 8, 9, 10, 4, 6, 7, 4, 5, 6];

        let fwd = veil_words(
            &verts,
            &sheets_fwd,
            &tints,
            &surface,
            64,
            32,
            64,
            32,
            0.0,
            None,
        );
        let rev = veil_words(
            &verts,
            &sheets_rev,
            &tints,
            &surface,
            64,
            32,
            64,
            32,
            0.0,
            None,
        );
        assert_eq!(fwd, rev, "veil must be bit-identical in any triangle order");

        // Left pixel (16, 16) is occluded behind z = 0.5: only front sheet shows.
        let left = pixel(&fwd, 16, 16, 64);
        assert!((left[0] - 0.5).abs() < 1e-3);
        assert!((left[1] - 0.25).abs() < 1e-3);
        assert!(left[2].abs() < 1e-3);
        assert!((left[3] - 0.5).abs() < 2e-3);

        // Right pixel (48, 16) has no opaque surface: both sheets sum and absorb.
        let right = pixel(&fwd, 48, 16, 64);
        assert!((right[0] - 0.5).abs() < 1e-3);
        assert!((right[1] - 0.25).abs() < 1e-3);
        assert!((right[2] - 1.0).abs() < 1e-3);
        assert!((right[3] - 0.25).abs() < 2e-3);

        // Soft fade over 0.1 depth: at z = 0.45 against surface z = 0.5 -> 0.5 fade.
        let soft_tris = [12u32, 13, 14, 12, 14, 15];
        let faded = veil_words(
            &verts, &soft_tris, &tints, &surface, 64, 32, 64, 32, 0.1, None,
        );
        assert!((pixel(&faded, 16, 16, 64)[0] - 0.5).abs() < 1e-3);
        assert!((pixel(&faded, 48, 16, 64)[0] - 1.0).abs() < 1e-3);

        // Half-resolution light grid tests depth against the full-resolution surface.
        let half = veil_words(
            &verts,
            &sheets_fwd,
            &tints,
            &surface,
            64,
            32,
            32,
            16,
            0.0,
            None,
        );
        assert!(pixel(&half, 8, 8, 32)[2].abs() < 1e-3);
        assert!((pixel(&half, 24, 8, 32)[2] - 1.0).abs() < 1e-3);
        assert!((pixel(&half, 24, 8, 32)[3] - 0.25).abs() < 2e-3);
    }

    #[test]
    fn textured_veil_modulates_light_and_absorption_by_sprite() {
        let verts = quad_verts(-1.0, 1.0, -1.0, 1.0, 0.2);
        let tints = tint_quad([2.0, 1.0, 0.5, 0.5]);
        let tris = [0u32, 1, 2, 0, 2, 3];
        let surface = rasterize_words(&[], &[], 8, 8);
        // 2x1 sprite: left texel opaque cyan-tinted (0.5, 1.0, 1.0, 1.0), right transparent (1, 1, 1, 0).
        let sprite_words: Vec<u32> = [0.5f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let spr = Sprite {
            words: &sprite_words,
            width: 2,
            height: 1,
        };
        let out = veil_words(&verts, &tris, &tints, &surface, 8, 8, 8, 8, 0.0, Some(spr));
        let left = pixel(&out, 0, 4, 8);
        let right = pixel(&out, 7, 4, 8);
        assert!((left[0] - 1.0).abs() < 1e-2 && (left[1] - 1.0).abs() < 1e-2);
        assert!((left[3] - 0.5).abs() < 1e-2);
        assert!(right[0].abs() < 1e-3 && (right[3] - 1.0).abs() < 1e-3);
    }
}
