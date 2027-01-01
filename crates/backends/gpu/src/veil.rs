//! The GPU side of native `veil` (`native.veil@1` and `native.veil@2`), with
//! the contract of [`entelechy_rules::veil`]:
//!
//! 1. A hardware render pass pulls triangle corners directly from GPU-resident
//!    `vertices`, `triangles`, and `tints` storage buffers, skips unusable or
//!    zero-area triangles, tests each covered fragment against the opaque
//!    `surface` depth grid (with optional `soft` depth fade and bilinear
//!    `sprite` sampling for `@2`), and accumulates
//!    `(premultiplied_light.rgb, -ln(1 - a * fade))` via fixed-function
//!    hardware `BlendOperation::Add` into a pooled `Rgba16Float` render target.
//! 2. A lightweight 8x8 compute resolve pass converts the accumulated optical
//!    depth into transmittance `exp(-absorb)` and writes `Grid<Vec4>` straight
//!    into a GPU-resident storage buffer (coalesced onto the active compute
//!    batch with zero CPU readback).

use std::sync::OnceLock;

use entelechy_abi::{Domain, Handle, Invocation, Scope, Shape};
use entelechy_ir::{Port, PortType, Type};
use entelechy_rules::veil::{VEIL_WORDS, check_veil, check_veil_textured, light_schema};
use entelechy_rules::{ExecutionError, NativeOp};

use crate::failure::Scopes;
use crate::{DeviceImage, WgpuBackend, texture};

/// Blendable HDR accumulation target format guaranteed across Metal, Vulkan,
/// DX12, and core WebGPU without optional float32-blendable features.
const ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const DRAW_COMMON_WGSL: &str = "
struct Setup {
    width: u32,
    height: u32,
    surf_w: u32,
    surf_h: u32,
    vertex_count: u32,
    tint_count: u32,
    sprite_w: u32,
    sprite_h: u32,
    soft: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> setup: Setup;
@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> tints: array<u32>;
@group(0) @binding(4) var<storage, read> surface: array<u32>;

struct Varyings {
    @builtin(position) clip: vec4<f32>,
    @location(0) tint: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

fn clip_words_of(v: u32) -> vec4<u32> {
    let base = v * 9u;
    return vec4<u32>(
        vertices[base],
        vertices[base + 1u],
        vertices[base + 2u],
        vertices[base + 3u]);
}

fn clip_words_usable(w: vec4<u32>) -> bool {
    let open = 0x7F800000u;
    return (w.x & open) != open && (w.y & open) != open
        && (w.z & open) != open && (w.w & open) != open
        && bitcast<f32>(w.w) > 0.0;
}

fn uv_of(v: u32) -> vec2<f32> {
    let base = v * 9u + 7u;
    return vec2<f32>(bitcast<f32>(vertices[base]), bitcast<f32>(vertices[base + 1u]));
}

fn tint_of(v: u32) -> vec4<f32> {
    let idx = min(v, setup.tint_count - 1u);
    let base = idx * 4u;
    return vec4<f32>(
        bitcast<f32>(tints[base]),
        bitcast<f32>(tints[base + 1u]),
        bitcast<f32>(tints[base + 2u]),
        bitcast<f32>(tints[base + 3u]));
}

fn corner_of(t: u32, k: u32) -> u32 {
    let raw = bitcast<i32>(triangles[t * 3u + k]);
    return u32(clamp(raw, 0i, i32(setup.vertex_count) - 1i));
}

fn screen_xy(c: vec4<f32>) -> vec2<f32> {
    let inv_w = 1.0 / c.w;
    return vec2<f32>(
        (c.x * inv_w * 0.5 + 0.5) * f32(setup.width),
        (0.5 - c.y * inv_w * 0.5) * f32(setup.height));
}

@vertex
fn vs(@builtin(vertex_index) at: u32) -> Varyings {
    var out: Varyings;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.tint = vec4<f32>(0.0);
    out.uv = vec2<f32>(0.0);

    let t = at / 3u;
    let k = at % 3u;
    let ia = corner_of(t, 0u);
    let ib = corner_of(t, 1u);
    let ic = corner_of(t, 2u);
    let wa = clip_words_of(ia);
    let wb = clip_words_of(ib);
    let wc = clip_words_of(ic);
    if !(clip_words_usable(wa) && clip_words_usable(wb) && clip_words_usable(wc)) {
        return out;
    }
    let ca = bitcast<vec4<f32>>(wa);
    let cb = bitcast<vec4<f32>>(wb);
    let cc = bitcast<vec4<f32>>(wc);
    let pa = screen_xy(ca);
    let pb = screen_xy(cb);
    let pc = screen_xy(cc);
    let area = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x);
    if !(abs(area) > 0.0) {
        return out;
    }
    let v = select(select(ia, ib, k == 1u), ic, k == 2u);
    out.clip = select(select(ca, cb, k == 1u), cc, k == 2u);
    out.tint = tint_of(v);
    out.uv = uv_of(v);
    return out;
}

fn surface_behind(frag_xy: vec2<f32>) -> f32 {
    let sx = min(u32(max(floor(frag_xy.x * f32(setup.surf_w) / f32(setup.width)), 0.0)), setup.surf_w - 1u);
    let sy = min(u32(max(floor(frag_xy.y * f32(setup.surf_h) / f32(setup.height)), 0.0)), setup.surf_h - 1u);
    let base = (sy * setup.surf_w + sx) * 7u;
    let sid = bitcast<i32>(surface[base + 6u]);
    return select(1.0, bitcast<f32>(surface[base]), sid >= 0i);
}

fn veil_emit(frag_pos: vec4<f32>, tint: vec4<f32>) -> vec4<f32> {
    let behind = surface_behind(frag_pos.xy);
    let z = frag_pos.z;
    if !(z >= 0.0 && z < behind) {
        discard;
    }
    let fade = select(1.0, clamp((behind - z) / setup.soft, 0.0, 1.0), setup.soft > 0.0);
    if fade <= 0.0 {
        discard;
    }
    let light = max(tint.xyz, vec3<f32>(0.0)) * fade;
    let alpha = clamp(tint.w * fade, 0.0, 0.999);
    let absorb = -log(1.0 - alpha);
    return vec4<f32>(light, absorb);
}

@fragment
fn fs_plain(in: Varyings) -> @location(0) vec4<f32> {
    return veil_emit(in.clip, in.tint);
}
";

const SPRITE_FILTERED_WGSL: &str = "
@group(0) @binding(5) var sprite_tex: texture_2d<f32>;
@group(0) @binding(6) var sprite_sampler: sampler;

@fragment
fn fs_tex(in: Varyings) -> @location(0) vec4<f32> {
    let tx = textureSampleLevel(sprite_tex, sprite_sampler, in.uv, 0.0);
    let a = clamp(tx.w, 0.0, 1.0);
    let modulated = vec4<f32>(
        max(in.tint.xyz, vec3<f32>(0.0)) * max(tx.xyz, vec3<f32>(0.0)) * a,
        clamp(in.tint.w, 0.0, 0.999) * a);
    return veil_emit(in.clip, modulated);
}
";

const SPRITE_LOAD_WGSL: &str = "
@group(0) @binding(5) var sprite_tex: texture_2d<f32>;

fn sprite_texel(x: i32, y: i32, w: i32, h: i32) -> vec4<f32> {
    let cx = clamp(x, 0, max(w - 1, 0));
    let cy = clamp(y, 0, max(h - 1, 0));
    return textureLoad(sprite_tex, vec2<i32>(cx, cy), 0);
}

fn sprite_bilinear(uv: vec2<f32>) -> vec4<f32> {
    let w = i32(setup.sprite_w);
    let h = i32(setup.sprite_h);
    let sx = uv.x * f32(w) - 0.5;
    let sy = uv.y * f32(h) - 0.5;
    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));
    let fx = sx - floor(sx);
    let fy = sy - floor(sy);
    let top = mix(sprite_texel(x0, y0, w, h), sprite_texel(x0 + 1, y0, w, h), fx);
    let bot = mix(sprite_texel(x0, y0 + 1, w, h), sprite_texel(x0 + 1, y0 + 1, w, h), fx);
    return mix(top, bot, fy);
}

@fragment
fn fs_tex(in: Varyings) -> @location(0) vec4<f32> {
    let tx = sprite_bilinear(in.uv);
    let a = clamp(tx.w, 0.0, 1.0);
    let modulated = vec4<f32>(
        max(in.tint.xyz, vec3<f32>(0.0)) * max(tx.xyz, vec3<f32>(0.0)) * a,
        clamp(in.tint.w, 0.0, 0.999) * a);
    return veil_emit(in.clip, modulated);
}
";

const RESOLVE_WGSL: &str = "
struct ResolveSetup {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> setup: ResolveSetup;
@group(0) @binding(1) var accum: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= setup.width || id.y >= setup.height {
        return;
    }
    let sum = textureLoad(accum, vec2<i32>(i32(id.x), i32(id.y)), 0);
    let dst = (id.y * setup.width + id.x) * 4u;
    out[dst] = bitcast<u32>(sum.x);
    out[dst + 1u] = bitcast<u32>(sum.y);
    out[dst + 2u] = bitcast<u32>(sum.z);
    out[dst + 3u] = bitcast<u32>(exp(-sum.w));
}
";

/// Cached GPU pipelines for `native.veil@1` and `native.veil@2`.
pub(crate) struct VeilPipelines {
    draw_plain_layout: wgpu::BindGroupLayout,
    draw_plain: wgpu::RenderPipeline,
    draw_tex_layout: wgpu::BindGroupLayout,
    draw_tex: wgpu::RenderPipeline,
    resolve_layout: wgpu::BindGroupLayout,
    resolve: wgpu::ComputePipeline,
    sprite_filtered: bool,
}

fn build(
    device: &wgpu::Device,
    wait: crate::Wait,
    float32_filterable: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> Result<VeilPipelines, String> {
    let scopes = Scopes::push(device);
    let draw_src = format!(
        "{DRAW_COMMON_WGSL}\n{}",
        if float32_filterable {
            SPRITE_FILTERED_WGSL
        } else {
            SPRITE_LOAD_WGSL
        }
    );
    let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("entelechy veil draw"),
        source: wgpu::ShaderSource::Wgsl(draw_src.into()),
    });
    let resolve_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("entelechy veil resolve"),
        source: wgpu::ShaderSource::Wgsl(RESOLVE_WGSL.into()),
    });

    let uniform_ro = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let storage_ro = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let common_entries = [
        uniform_ro(0, vf),
        storage_ro(1, wgpu::ShaderStages::VERTEX),
        storage_ro(2, wgpu::ShaderStages::VERTEX),
        storage_ro(3, wgpu::ShaderStages::VERTEX),
        storage_ro(4, wgpu::ShaderStages::FRAGMENT),
    ];
    let draw_plain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("entelechy veil draw plain layout"),
        entries: &common_entries,
    });
    let mut tex_entries = common_entries.to_vec();
    tex_entries.push(wgpu::BindGroupLayoutEntry {
        binding: 5,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float {
                filterable: float32_filterable,
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    });
    if float32_filterable {
        tex_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
    }
    let draw_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("entelechy veil draw tex layout"),
        entries: &tex_entries,
    });

    let add_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    let make_render = |label: &str, layout: &wgpu::BindGroupLayout, frag_entry: &str| {
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &draw_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &draw_module,
                entry_point: Some(frag_entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ACCUM_FORMAT,
                    blend: Some(add_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache,
        })
    };
    let draw_plain = make_render("entelechy veil plain", &draw_plain_layout, "fs_plain");
    let draw_tex = make_render("entelechy veil tex", &draw_tex_layout, "fs_tex");

    let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("entelechy veil resolve layout"),
        entries: &[
            uniform_ro(0, wgpu::ShaderStages::COMPUTE),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let resolve_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("entelechy veil resolve"),
        bind_group_layouts: &[Some(&resolve_layout)],
        immediate_size: 0,
    });
    let resolve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("entelechy veil resolve"),
        layout: Some(&resolve_pipe_layout),
        module: &resolve_module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache,
    });

    if let Err(error) = scopes.pop(wait, "") {
        return Err(format!("veil pipelines: {}", error.said()));
    }
    Ok(VeilPipelines {
        draw_plain_layout,
        draw_plain,
        draw_tex_layout,
        draw_tex,
        resolve_layout,
        resolve,
        sprite_filtered: float32_filterable,
    })
}

/// Hardware-accelerated order-independent translucent rasterization (`native.veil@1` & `@2`).
pub(crate) fn veil(
    gpu: &WgpuBackend,
    pipelines: &OnceLock<Result<VeilPipelines, String>>,
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    op: NativeOp,
) -> Result<Vec<Handle>, ExecutionError> {
    let inp = match op {
        NativeOp::Veil => check_veil(invocation, scope)?,
        NativeOp::VeilTextured => check_veil_textured(invocation, scope)?,
        _ => return Err(ExecutionError::Device("veil called for non-veil op".into())),
    };
    let pipelines = match pipelines.get_or_init(|| {
        let res = build(
            &gpu.device,
            gpu.wait,
            gpu.float32_filterable,
            gpu.pipeline_cache(),
        );
        if res.is_ok() {
            gpu.note_pipeline_compiled();
        }
        res
    }) {
        Ok(p) => p,
        Err(error) => return Err(ExecutionError::Device(error.clone())),
    };
    let _guard = gpu
        .lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let domain = invocation.domain;
    let (width, height) = (domain.width(), domain.height());
    let surf_size = scope.size(inp.surface)?;
    let (surf_w, surf_h) = (surf_size.width(), surf_size.height());
    let vertex_count = scope.size(inp.vertices)?.count() as u32;
    let tint_count = scope.size(inp.tints)?.count() as u32;
    let triangle_count = if vertex_count == 0 || tint_count == 0 || surf_w == 0 || surf_h == 0 {
        0
    } else {
        scope.size(inp.triangles)?.count() as u32
    };
    let drawing = triangle_count > 0;

    let vertex_buffer = gpu.bind_input(scope, inp.vertices)?;
    let triangle_buffer = gpu.bind_input(scope, inp.triangles)?;
    let tint_buffer = gpu.bind_input(scope, inp.tints)?;
    let surface_buffer = gpu.bind_input(scope, inp.surface)?;

    // Resolve optional `sprite` texture through the cached 2D hardware texture mirror
    // (zero-copy for compressed BC textures and cached across frames for Word/F16/Unorm8).
    let (sprite_view, sprite_extent, mut mirror_plan, sprite_src_buf) =
        if let Some(sprite_h) = inp.sprite {
            let spr_size = scope.size(sprite_h)?;
            if drawing && spr_size.width() > 0 && spr_size.height() > 0 {
                if let Some(ct_view) = gpu.upload_compressed(scope, sprite_h)? {
                    (Some(ct_view), spr_size, None, None)
                } else {
                    let src_buf = gpu.bind_input(scope, sprite_h)?;
                    let spr_schema = scope.schema(sprite_h)?;
                    let spr_port = Port {
                        name: "sprite".into(),
                        ty: PortType {
                            element: Type::Vec4,
                            shape: Shape::Grid,
                            schema: spr_schema,
                        },
                    };
                    let image = scope
                        .resident(sprite_h)?
                        .and_then(|dev| gpu.resident_image(dev))
                        .ok_or_else(|| {
                            ExecutionError::Device(
                                "veil sprite not resident on this GPU device".into(),
                            )
                        })?;
                    let (view, plan) = gpu.plan_texture_mirror(
                        image, sprite_h, &spr_port, spr_size, 0, false, false, None,
                    )?;
                    (Some(view), spr_size, plan, Some(src_buf))
                }
            } else {
                (None, spr_size, None, None)
            }
        } else {
            (None, Domain::Grid(1, 1), None, None)
        };

    let pixels = u64::from(width) * u64::from(height);
    let est_ops = u64::from(triangle_count)
        .saturating_mul(48)
        .saturating_add(pixels.saturating_mul(8));
    if gpu.wait.parks_with_host()
        && !gpu.measured()
        && gpu.page_queue.full(est_ops, gpu.page_pace_ops_budget())
    {
        gpu.batch.flush()?;
        gpu.drain_page()?;
    }
    let batched = gpu.batch.can_batch(gpu.measured(), &gpu.frames);
    if !batched {
        gpu.batch.flush()?;
    }

    let draw_words: [u32; 12] = [
        width,
        height,
        surf_w,
        surf_h,
        vertex_count,
        tint_count,
        sprite_extent.width(),
        sprite_extent.height(),
        inp.soft.to_bits(),
        0,
        0,
        0,
    ];
    let mut draw_bytes = [0u8; 48];
    for (slot, word) in draw_bytes.as_chunks_mut::<4>().0.iter_mut().zip(draw_words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    let resolve_words: [u32; 4] = [width, height, 0, 0];
    let mut resolve_bytes = [0u8; 16];
    for (slot, word) in resolve_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(resolve_words)
    {
        slot.copy_from_slice(&word.to_le_bytes());
    }

    let mut payloads: Vec<&[u8]> = Vec::with_capacity(3);
    payloads.push(&draw_bytes);
    payloads.push(&resolve_bytes);
    if let Some(plan) = &mirror_plan
        && let Some(pad) = &plan.pad_params
    {
        payloads.push(pad.as_slice());
    }
    let mut unbatched_uniforms = Vec::new();
    let slices = if batched {
        gpu.batch.alloc_uniforms(&payloads)?
    } else {
        let mut out = Vec::with_capacity(payloads.len());
        for p in &payloads {
            let buf = gpu.take_uniform(p);
            unbatched_uniforms.push(buf.clone());
            out.push(crate::batch::UniformSlice::entire(buf));
        }
        out
    };
    let draw_slice = &slices[0];
    let resolve_slice = &slices[1];
    let spare = gpu.spare();
    let mut temp_buffers = Vec::new();

    let mut commit_mirror = None;
    let pending_mirror = if let Some(plan) = mirror_plan.take() {
        let padded = if plan.pad_params.is_some() {
            let pad_slice = slices[2].clone();
            let byte_size =
                (u64::from(plan.padded_row_bytes) * u64::from(plan.height) * u64::from(plan.depth))
                    .max(16)
                    .div_ceil(16)
                    * 16;
            let scratch_buf = spare.take(
                &gpu.device,
                byte_size,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            temp_buffers.push(scratch_buf.clone());
            Some((scratch_buf, pad_slice, plan.padded_row_bytes, plan.fold_x))
        } else {
            None
        };
        let dst = plan.mirror.texture.clone();
        let view_dim = plan.mirror.view_dim;
        commit_mirror = Some((plan.handle, plan.mirror));
        Some(texture::PendingMirrorCopy {
            src: sprite_src_buf.expect("mirrored sprite holds a storage buffer"),
            dst,
            view_dim,
            width: plan.width,
            height: plan.height,
            depth: plan.depth,
            row_bytes: plan.row_bytes,
            padded,
            mip_scratch: None,
            mip_levels: Vec::new(),
        })
    } else {
        None
    };

    let accum_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let accum = if batched {
        gpu.batch
            .take_target("veil accum", width, height, 1, ACCUM_FORMAT, accum_usage)
    } else {
        gpu.targets().take(
            &gpu.device,
            "veil accum",
            width,
            height,
            ACCUM_FORMAT,
            accum_usage,
        )
    };
    let accum_view = accum.create_view(&Default::default());

    let output_bytes = (pixels * VEIL_WORDS as u64 * 4).max(16).div_ceil(16) * 16;
    let output_buffer = spare.take(
        &gpu.device,
        output_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );

    let draw_group = if drawing {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: draw_slice.binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: vertex_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: triangle_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tint_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: surface_buffer.as_entire_binding(),
            },
        ];
        if let Some(sv) = &sprite_view {
            entries.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(sv),
            });
            if pipelines.sprite_filtered {
                entries.push(wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&gpu.sampler_clamp),
                });
            }
            Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("entelechy veil draw tex"),
                layout: &pipelines.draw_tex_layout,
                entries: &entries,
            }))
        } else {
            Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("entelechy veil draw plain"),
                layout: &pipelines.draw_plain_layout,
                entries: &entries,
            }))
        }
    } else {
        None
    };

    let resolve_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("entelechy veil resolve"),
        layout: &pipelines.resolve_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: resolve_slice.binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });

    let timing_set = gpu.timing_set(2);
    let mut encoder = if batched {
        gpu.batch.take_or_open()
    } else {
        gpu.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("entelechy veil"),
            })
    };

    if let Some(copy) = &pending_mirror {
        gpu.encode_mirror_copy(&mut encoder, copy)?;
    }

    // Pass 1: Hardware translucent triangle rasterization + fixed-function ADD blend.
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("entelechy veil draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &accum_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timing_set
                .as_ref()
                .map(|timing| timing.render(Some(0), None)),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(group) = &draw_group {
            pass.set_pipeline(if sprite_view.is_some() {
                &pipelines.draw_tex
            } else {
                &pipelines.draw_plain
            });
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..triangle_count * 3, 0..1);
        }
    }

    // Pass 2: Resolve optical absorption to transmittance `exp(-absorb)` into Grid<Vec4>.
    let keep_textures = vec![accum];
    if batched && timing_set.is_none() {
        gpu.batch.record_compute(
            Some(encoder),
            &pipelines.resolve,
            &resolve_group,
            &[],
            (width.div_ceil(8), height.div_ceil(8), 1),
        );
        gpu.frames.note_batched_run();
        let page_budget = gpu
            .wait
            .parks_with_host()
            .then(|| gpu.page_pace_ops_budget());
        gpu.batch
            .finish_coalesced_node(est_ops, temp_buffers, keep_textures, page_budget)?;
        if gpu.wait.parks_with_host() && gpu.page_queue.full(0, gpu.page_pace_ops_budget()) {
            gpu.batch.flush()?;
            gpu.drain_page()?;
        }
    } else {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("entelechy veil resolve"),
                timestamp_writes: timing_set
                    .as_ref()
                    .map(|timing| timing.compute(None, Some(1))),
            });
            pass.set_pipeline(&pipelines.resolve);
            pass.set_bind_group(0, &resolve_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        let timing = gpu.resolve_timing(&mut encoder, timing_set.as_ref(), 2);
        if batched {
            gpu.frames.note_batched_run();
            let page_budget = gpu
                .wait
                .parks_with_host()
                .then(|| gpu.page_pace_ops_budget());
            gpu.batch
                .finish_node(encoder, est_ops, temp_buffers, keep_textures, page_budget)?;
            if gpu.wait.parks_with_host() && gpu.page_queue.full(0, gpu.page_pace_ops_budget()) {
                gpu.batch.flush()?;
                gpu.drain_page()?;
            }
        } else {
            let scopes = Scopes::push(&gpu.device);
            let submission = gpu.submit(encoder.finish());
            if gpu.wait.parks_with_host() && !gpu.measured() {
                gpu.page_queue.note(est_ops);
                if gpu.page_queue.full(0, gpu.page_pace_ops_budget()) {
                    gpu.drain_page()?;
                }
            }
            gpu.settle_measured(submission, timing);
            if gpu.wait.parks_with_host() && !gpu.measured() {
                gpu.defer_check(Box::new(scopes.pop_later(gpu.wait, gpu.spent.clone())));
            } else if let Err(error) = scopes.pop(gpu.wait, "") {
                return Err(ExecutionError::Device(format!("veil: {}", error.said())));
            }
            for tex in keep_textures {
                gpu.targets().keep(tex);
            }
            for buf in unbatched_uniforms.into_iter().chain(temp_buffers) {
                spare.keep(buf, None);
            }
        }
    }

    if let Some((handle, mirror)) = commit_mirror
        && let Ok(Some(dev)) = scope.resident(handle)
        && let Some(image) = gpu.resident_image(dev)
    {
        *image.mirror.lock().unwrap_or_else(|p| p.into_inner()) = Some(mirror);
    }

    let output = scope.adopt_resident(
        light_schema(),
        domain,
        Box::new(DeviceImage::new(
            gpu.device_id,
            output_buffer,
            Some(gpu.spare()),
            None,
        )),
    )?;
    Ok(vec![output])
}
