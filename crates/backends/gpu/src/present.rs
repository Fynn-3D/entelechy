//! Presenting a resident image to a window without reading it back.
//!
//! The Player takes a [`Display`] from the backend before the backend goes
//! to a runtime, and hands it a window. The display draws the output image
//! with one fullscreen triangle sampling its storage buffer, letterboxed
//! and nearest-neighbor scaled, with an optional `0x00RRGGBB` overlay in
//! the window's top-left corner.

use std::any::Any;

use entelechy_abi::Encoding;

use crate::{DeviceImage, Driver, GpuBackend, WgpuBackend};

#[derive(Clone)]
pub(crate) struct WgpuDisplay {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    wait: crate::wait::Wait,
    device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    heard: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    batch: std::sync::Arc<crate::batch::BatchHub>,
    waiter_control: crate::wait::WaiterControl,
    passes: std::sync::Arc<crate::prepare::PassCache>,
}

#[derive(Clone)]
enum DisplayDriver {
    Wgpu(WgpuDisplay),
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    WebGl(crate::webgl::WebGlDisplay),
}

/// The GPU device as a window reaches it: taken from a backend before the
/// backend goes to a runtime, sharing its device, so an interface draws
/// what the backend left resident; the runtime knows only a `Backend`.
#[derive(Clone)]
pub struct Display(DisplayDriver);

impl WgpuBackend {
    pub(crate) fn wgpu_display(&self) -> WgpuDisplay {
        let (instance, adapter, device, queue) = self.parts();
        WgpuDisplay {
            instance: instance.clone(),
            adapter: adapter.clone(),
            device: device.clone(),
            queue: queue.clone(),
            wait: self.wait,
            device_lost: std::sync::Arc::clone(&self.device_lost),
            heard: std::sync::Arc::clone(&self.heard),
            batch: std::sync::Arc::clone(&self.batch),
            waiter_control: self.waiter_control.clone(),
            passes: std::sync::Arc::clone(&self.passes),
        }
    }
}

impl GpuBackend {
    /// A display on this backend's device, for presenting what it leaves
    /// resident.
    pub fn display(&self) -> Display {
        match &self.0 {
            Driver::Wgpu(b) => Display(DisplayDriver::Wgpu(b.wgpu_display())),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            Driver::WebGl(b) => Display(DisplayDriver::WebGl(b.display())),
        }
    }
}

/// Where a picture lands in a window: one rule for the device's presenter
/// and a CPU blit alike.
pub use entelechy_rules::placement::{
    BackdropTransform, PlacedRect, Placement, place_in_viewport, placement,
};

/// The WGSL that blits a resident pixel storage buffer (`Vec4`, `Vec4 as f16`,
/// or `Vec4 as unorm8`) onto the surface.
pub const BLIT: &str = "
struct Frame {
    // window width, window height, image width, image height
    sizes: vec4<f32>,
    // placement x, y, width, height (signed floating-point for Backdrop pan/zoom)
    place: vec4<f32>,
    // x: bit 0 = surface encodes sRGB itself; bit 1 = draw subtle 1px backdrop canvas hairline;
    // y, z: the overlay's width and height, zero for none;
    // w: 1 when the overlay is centered in the window, 0 for anchored
    flags: vec4<f32>,
    // x: pixel encoding (0 = wide vec4<f32>, 1 = f16, 2 = unorm8);
    // y, z: explicit overlay top-left origin in window pixels when flags.w < 0.5;
    // w: 1 when overlay is alpha-keyed (`(word >> 24)` is 8-bit straight alpha:
    //    `0` transparent, `255` opaque, `1..254` smoothly alpha-blended;
    //    transparent pixels discard when `sizes.z < 0.5` for multi-tile HUD compositing)
    extra: vec4<f32>,
    // x, y: AI co-creation attention reticle center in physical window pixels;
    // z: outer ring radius in physical window pixels;
    // w: opacity in [0, 1] (0 = off)
    mark: vec4<f32>,
    // x0, y0, x1, y1: physical viewport clip rectangle for the scene image
    clip: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> image: array<u32>;
@group(0) @binding(2) var<storage, read> overlay: array<u32>;

struct Vertex { @builtin(position) position: vec4<f32> };

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Vertex {
    // One triangle covering the clip space.
    var corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return Vertex(vec4<f32>(corners[index], 0.0, 1.0));
}

fn encode(c: vec3<f32>) -> vec4<f32> {
    let fbits = u32(frame.flags.x + 0.5);
    if ((fbits & 1u) != 0u) {
        return vec4<f32>(select(pow(max(c, vec3<f32>(1e-12)), vec3<f32>(2.2)), vec3<f32>(0.0), c <= vec3<f32>(0.0)), 1.0);
    }
    return vec4<f32>(c, 1.0);
}

fn sample_pixel(ix: u32, iy: u32, w: u32, enc: u32) -> vec3<f32> {
    let idx = iy * w + ix;
    var raw: vec3<f32>;
    if (enc == 2u) {
        raw = unpack4x8unorm(image[idx]).rgb;
    } else if (enc == 1u) {
        let base_i = idx * 2u;
        let rg = unpack2x16float(image[base_i]);
        let ba = unpack2x16float(image[base_i + 1u]);
        raw = vec3<f32>(rg.x, rg.y, ba.x);
    } else {
        let base_i = idx * 4u;
        raw = vec3<f32>(
            bitcast<f32>(image[base_i]),
            bitcast<f32>(image[base_i + 1u]),
            bitcast<f32>(image[base_i + 2u]),
        );
    }
    let nan = (bitcast<vec3<u32>>(raw) & vec3<u32>(0x7FFFFFFFu)) > vec3<u32>(0x7F800000u);
    return clamp(select(raw, vec3<f32>(0.0), nan), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn blend_reticle(base: vec3<f32>, pos: vec2<f32>) -> vec3<f32> {
    if (frame.mark.w <= 0.001 || frame.mark.z <= 1.0) {
        return base;
    }
    let dvec = pos - frame.mark.xy;
    let d = length(dvec);
    let r = frame.mark.z;
    let px = max(r / 18.0, 1.0);
    if (d > r * 1.55) {
        return base;
    }
    let outer = 1.0 - smoothstep(0.95 * px, 2.05 * px, abs(d - r));
    let inner = (1.0 - smoothstep(0.65 * px, 1.65 * px, abs(d - r * 0.50))) * 0.65;
    let dot_c = 1.0 - smoothstep(1.35 * px, 2.35 * px, d);
    let ax = abs(dvec.x);
    let ay = abs(dvec.y);
    let on_axis = max(
        1.0 - smoothstep(0.70 * px, 1.60 * px, ax),
        1.0 - smoothstep(0.70 * px, 1.60 * px, ay)
    );
    let tick_band = step(r * 0.72, d) * (1.0 - step(r * 1.32, d));
    let ticks = on_axis * tick_band * 0.90;
    let ink = clamp(max(max(outer, inner), max(dot_c, ticks)), 0.0, 1.0) * frame.mark.w;
    let halo = exp(-pow((d - r) / (3.4 * px), 2.0)) * 0.36 * frame.mark.w;
    let shadowed = base * (1.0 - halo);
    let gold = vec3<f32>(1.0, 0.70, 0.06);
    return mix(shadowed, gold, ink);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let ox = select(frame.extra.y, floor((frame.sizes.x - frame.flags.y) * 0.5), frame.flags.w > 0.5);
    let oy = select(frame.extra.z, floor((frame.sizes.y - frame.flags.z) * 0.5), frame.flags.w > 0.5);
    let op = position.xy - vec2<f32>(ox, oy);
    let keyed = frame.extra.w > 0.5;
    var ov_alpha = 0.0;
    var ov_rgb = vec3<f32>(0.0, 0.0, 0.0);
    if (op.x >= 0.0 && op.y >= 0.0 && op.x < frame.flags.y && op.y < frame.flags.z) {
        let o = overlay[u32(op.y) * u32(frame.flags.y) + u32(op.x)];
        if (!keyed) {
            let c = vec3<f32>(f32((o >> 16u) & 255u), f32((o >> 8u) & 255u), f32(o & 255u)) / 255.0;
            return encode(c);
        }
        let a = (o >> 24u) & 255u;
        if (a == 255u) {
            let c = vec3<f32>(f32((o >> 16u) & 255u), f32((o >> 8u) & 255u), f32(o & 255u)) / 255.0;
            return encode(c);
        }
        if (a > 0u) {
            ov_alpha = f32(a) / 255.0;
            ov_rgb = vec3<f32>(f32((o >> 16u) & 255u), f32((o >> 8u) & 255u), f32(o & 255u)) / 255.0;
        }
    }
    if (keyed && frame.sizes.z < 0.5) {
        if (ov_alpha <= 0.0) {
            discard;
        }
        let enc_ov = encode(ov_rgb);
        return vec4<f32>(enc_ov.rgb, ov_alpha);
    }
    let p = position.xy - frame.place.xy;
    let in_clip = position.x >= frame.clip.x
        && position.y >= frame.clip.y
        && position.x < frame.clip.z
        && position.y < frame.clip.w;
    var base = vec3<f32>(0.0, 0.0, 0.0);
    if (in_clip && p.x >= 0.0 && p.y >= 0.0 && p.x < frame.place.z && p.y < frame.place.w) {
        let w = u32(frame.sizes.z);
        let h = u32(frame.sizes.w);
        let enc = u32(frame.extra.x + 0.5);
        if (frame.place.z < frame.sizes.z * 0.999 && w > 1u && h > 1u) {
            let fx = clamp((p.x + 0.5) * frame.sizes.z / frame.place.z - 0.5, 0.0, frame.sizes.z - 1.0);
            let fy = clamp((p.y + 0.5) * frame.sizes.w / frame.place.w - 0.5, 0.0, frame.sizes.w - 1.0);
            let x0 = u32(floor(fx));
            let y0 = u32(floor(fy));
            let x1 = min(x0 + 1u, w - 1u);
            let y1 = min(y0 + 1u, h - 1u);
            let tx = fx - f32(x0);
            let ty = fy - f32(y0);
            let c00 = sample_pixel(x0, y0, w, enc);
            let c10 = sample_pixel(x1, y0, w, enc);
            let c01 = sample_pixel(x0, y1, w, enc);
            let c11 = sample_pixel(x1, y1, w, enc);
            base = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
        } else {
            let x = min(u32(p.x * frame.sizes.z / frame.place.z), w - 1u);
            let y = min(u32(p.y * frame.sizes.w / frame.place.w), h - 1u);
            base = sample_pixel(x, y, w, enc);
        }
    } else if (in_clip && (u32(frame.flags.x + 0.5) & 2u) != 0u && frame.place.z > 0.5 && frame.place.w > 0.5) {
        if (p.x >= -1.0 && p.y >= -1.0 && p.x <= frame.place.z && p.y <= frame.place.w) {
            base = vec3<f32>(0.16, 0.16, 0.20);
        }
    }
    var out_c = blend_reticle(base, position.xy);
    if (ov_alpha > 0.0) {
        out_c = mix(out_c, ov_rgb, ov_alpha);
    }
    return encode(out_c);
}
";

/// Anti-aliased Solar-Gold co-creation targeting reticle drawn directly by
/// the presenter over the window without modifying the scene's rendered Field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reticle {
    /// Center X in physical window pixels.
    pub x: f32,
    /// Center Y in physical window pixels.
    pub y: f32,
    /// Outer ring radius in physical window pixels.
    pub radius: f32,
    /// Opacity in `0.0..=1.0`.
    pub alpha: f32,
}

/// Pixels drawn over the window's top-left corner (or centered when
/// `centered` is true, or anchored at `origin` when provided): `0x00RRGGBB`,
/// `width` per row, plus an optional presenter-level [`Reticle`].
#[derive(Clone, Copy, Debug)]
pub struct Overlay<'a> {
    /// The pixels, row by row.
    pub pixels: &'a [u32],
    /// Width in window pixels.
    pub width: u32,
    /// Height in window pixels.
    pub height: u32,
    /// Whether the overlay is centered in the window instead of anchored at `(0, 0)` / `origin`.
    pub centered: bool,
    /// Explicit top-left anchor in physical window pixels when `centered` is false.
    pub origin: Option<(u32, u32)>,
    /// Whether `pixels` carry 8-bit straight alpha in the top byte (`0xAARRGGBB`:
    /// `0` transparent, `255` opaque, `1..=254` smoothly alpha-blended).
    pub keyed: bool,
    /// Optional anti-aliased co-creation attention reticle.
    pub reticle: Option<Reticle>,
    /// Optional monotonic content revision. When `Some`, [`Display`] skips
    /// per-frame full-pixel hashing and only uploads when `(width, height, rev)` changes.
    pub revision: Option<u64>,
    /// Optional dirty row range `(y0, y1)` within `0..height` for incremental GPU
    /// uploads. Honored only when the previous upload had identical `(width, height)`
    /// and the immediately preceding monotonic `revision`; otherwise falls back to
    /// a full buffer upload automatically.
    pub dirty_rows: Option<(u32, u32)>,
}

/// One resident GPU image drawn into a sub-rectangle of the window by
/// [`Display::present_tiles`] with zero GPU-to-CPU readbacks.
pub struct Tile<'a> {
    /// Resident device image (`Session::on_device`), or `None` for a blank cell.
    pub device: Option<&'a (dyn Any + Send + Sync)>,
    /// Source image width in pixels.
    pub width: u32,
    /// Source image height in pixels.
    pub height: u32,
    /// Source buffer pixel encoding.
    pub encoding: Encoding,
    /// Target sub-rectangle `(x, y, width, height)` in physical window pixels (clipping region).
    pub cell: Placement,
    /// Optional explicit signed placement rect (e.g., shared Backdrop pan/zoom across clipped
    /// A/B compare halves). When `None`, fits the image cleanly inside [`Self::cell`].
    pub placed: Option<PlacedRect>,
    /// Optional reticle rendered inside this tile (for the focused universe).
    pub reticle: Option<Reticle>,
}

/// Fits an image of `(width, height)` inside `cell`, preserving aspect ratio
/// and centering it within `cell`.
pub fn placement_in(width: u32, height: u32, cell: Placement) -> Placement {
    if width == 0 || height == 0 || cell.width == 0 || cell.height == 0 {
        return Placement::default();
    }
    let inner = placement(width, height, cell.width, cell.height);
    Placement {
        x: cell.x.saturating_add(inner.x),
        y: cell.y.saturating_add(inner.y),
        width: inner.width,
        height: inner.height,
    }
}

struct WgpuPresenter {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    srgb: bool,
    /// Persistent 96-byte uniform buffer for frame placement, overlay, reticle, and clip.
    uniform: wgpu::Buffer,
    /// Persistent 16-byte dummy image buffer for blank presentations.
    blank: wgpu::Buffer,
    /// Grow-only persistent storage buffer for presenting host-resident images
    /// (constant-folded scenes, JIT-routed nodes, or F6 scalar previews) on the
    /// GPU swapchain when no device-resident image buffer exists.
    host_image: Option<wgpu::Buffer>,
    /// Bumped whenever `host_image` is reallocated so cached bind groups invalidate.
    host_image_gen: u64,
    /// Reusable CPU byte scratch for converting `&[[f32; 4]]` pixels to bytes.
    host_image_scratch: Vec<u8>,
    /// Grow-only persistent storage buffer holding the latest HUD/card overlay.
    overlay: wgpu::Buffer,
    /// Bumped whenever `overlay` is reallocated so cached bind groups invalidate.
    overlay_gen: u64,
    /// `(width, height, is_revision, key)` currently resident in `overlay`.
    overlay_key: Option<(u32, u32, bool, u64)>,
    /// Reusable CPU byte scratch for converting `u32` overlay words to bytes.
    overlay_scratch: Vec<u8>,
    /// Cached bind group for `(image_id, overlay_gen)` (`image_id == 0` is `blank`).
    bind_group: Option<(u64, u64, wgpu::BindGroup)>,
    /// Per-tile uniform buffers for multi-universe [`Display::present_tiles`].
    tile_uniforms: Vec<wgpu::Buffer>,
    /// Cached per-slot bind groups `(image_id, overlay_gen, bind_group)` for
    /// multi-tile presentation (last slot holds the alpha-keyed HUD overlay pass).
    tile_bind_groups: Vec<Option<(u64, u64, wgpu::BindGroup)>>,
}

impl Drop for WgpuPresenter {
    fn drop(&mut self) {
        if crate::PAGE {
            self.uniform.destroy();
            self.blank.destroy();
            if let Some(buf) = &self.host_image {
                buf.destroy();
            }
            self.overlay.destroy();
            for buf in &self.tile_uniforms {
                buf.destroy();
            }
        }
    }
}

enum PresenterDriver {
    Wgpu(Box<WgpuPresenter>),
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    WebGl(crate::webgl::WebGlPresenter),
}

/// A window surface a [`Display`] draws resident images into.
pub struct Presenter(PresenterDriver);

impl Display {
    /// Configures a surface on `target` (a window handle the backend may
    /// keep) of the given size.
    pub fn presenter(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Presenter, String> {
        match &self.0 {
            DisplayDriver::Wgpu(d) => d
                .presenter(target, width, height)
                .map(Box::new)
                .map(PresenterDriver::Wgpu)
                .map(Presenter),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            DisplayDriver::WebGl(_) => {
                let _ = (target, width, height);
                Err("WebGL2 presents by canvas name through `webgl_presenter`".to_string())
            }
        }
    }

    /// Queries the pixel extent of a named canvas when this display drives
    /// WebGL2 (`None` when driving `wgpu`).
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    pub fn webgl_canvas_size(&self, canvas: &str) -> Result<Option<(u32, u32)>, String> {
        match &self.0 {
            DisplayDriver::Wgpu(_) => Ok(None),
            DisplayDriver::WebGl(d) => d.canvas_size(canvas).map(Some),
        }
    }

    /// Binds a named canvas for zero-copy WebGL2 presentation (`None` when
    /// driving `wgpu`).
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    pub fn webgl_presenter(&self, canvas: &str) -> Option<Presenter> {
        match &self.0 {
            DisplayDriver::Wgpu(_) => None,
            DisplayDriver::WebGl(d) => Some(Presenter(PresenterDriver::WebGl(d.presenter(canvas)))),
        }
    }

    /// Draws a resident image (`device`, the Host's resident object) into the
    /// surface, with `overlay` over its top-left corner. Returns where the
    /// image was placed, or `None` when the window takes no frame now
    /// (occluded, or the surface timed out). Nothing is read back.
    #[allow(clippy::too_many_arguments)]
    pub fn present(
        &self,
        presenter: &mut Presenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => d.present(
                p,
                device,
                width,
                height,
                encoding,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(d), PresenterDriver::WebGl(p)) => d.present(
                p,
                device,
                width,
                height,
                encoding,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }

    /// Presents an image resident on the device into an explicit sub-rectangle
    /// `viewport` of the window (for docked split-screen workbenches), keeping
    /// the image's aspect ratio inside `viewport` while still compositing
    /// `overlay` over the full window surface.
    #[allow(clippy::too_many_arguments)]
    pub fn present_in(
        &self,
        presenter: &mut Presenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        viewport: Placement,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => d.present_in(
                p,
                device,
                width,
                height,
                encoding,
                viewport,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(d), PresenterDriver::WebGl(p)) => {
                let _ = viewport;
                d.present(
                    p,
                    device,
                    width,
                    height,
                    encoding,
                    window_width,
                    window_height,
                    overlay,
                )
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }

    /// Presents a host-resident RGBA `f32` pixel image into an explicit
    /// sub-rectangle `viewport` of the window (used when a scene's output or
    /// `F6` preview lives on the host rather than on the GPU device), while
    /// still compositing `overlay` over the full window surface.
    #[allow(clippy::too_many_arguments)]
    pub fn present_pixels_in(
        &self,
        presenter: &mut Presenter,
        pixels: &[[f32; 4]],
        width: u32,
        height: u32,
        viewport: Placement,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => d.present_pixels_in(
                p,
                pixels,
                width,
                height,
                viewport,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(_), PresenterDriver::WebGl(_)) => {
                let _ = (
                    pixels,
                    width,
                    height,
                    viewport,
                    window_width,
                    window_height,
                    overlay,
                );
                Ok(None)
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }

    /// Presents an image resident on the device into `viewport` with a 2D
    /// [`BackdropTransform`] (pan/zoom), cleanly clipping the scene to `viewport`
    /// while compositing `overlay` over the full window surface.
    #[allow(clippy::too_many_arguments)]
    pub fn present_in_view(
        &self,
        presenter: &mut Presenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        viewport: Placement,
        transform: BackdropTransform,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<PlacedRect>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => d.present_in_view(
                p,
                device,
                width,
                height,
                encoding,
                viewport,
                transform,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(d), PresenterDriver::WebGl(p)) => {
                let _ = (viewport, transform);
                d.present(
                    p,
                    device,
                    width,
                    height,
                    encoding,
                    window_width,
                    window_height,
                    overlay,
                )
                .map(|opt| opt.map(PlacedRect::from))
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }

    /// Presents a host-resident RGBA `f32` pixel image into `viewport` with a
    /// 2D [`BackdropTransform`] (pan/zoom), cleanly clipping to `viewport`
    /// while compositing `overlay` over the full window surface.
    #[allow(clippy::too_many_arguments)]
    pub fn present_pixels_in_view(
        &self,
        presenter: &mut Presenter,
        pixels: &[[f32; 4]],
        width: u32,
        height: u32,
        viewport: Placement,
        transform: BackdropTransform,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<PlacedRect>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => d.present_pixels_in_view(
                p,
                pixels,
                width,
                height,
                viewport,
                transform,
                window_width,
                window_height,
                overlay,
            ),
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(_), PresenterDriver::WebGl(_)) => {
                let _ = (
                    pixels,
                    width,
                    height,
                    viewport,
                    transform,
                    window_width,
                    window_height,
                    overlay,
                );
                Ok(None)
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }

    /// Draws a pure black frame with `overlay` over its top-left corner (or
    /// centered when `overlay.centered` is true) when no output image is
    /// resident yet. Returns `Ok(true)` when a surface frame was presented.
    pub fn present_blank(
        &self,
        presenter: &mut Presenter,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<bool, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => {
                d.present_blank(p, window_width, window_height, overlay)
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(_), PresenterDriver::WebGl(_)) => {
                let _ = (window_width, window_height);
                // WebGL2 does not composite blank-stage HUD overlays on GPU;
                // returning Ok(false) lets the host fall back to CPU pixel
                // presentation so the empty-stage card & Studio still render.
                Ok(overlay.is_none())
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }
    /// Draws multiple resident GPU images into sub-rectangles of the window in
    /// one render pass without reading any tile back to the CPU.
    ///
    /// When `overlay` is provided, its pixels are alpha-keyed (`(word >> 24) != 0`
    /// draws `0x00RRGGBB`, `0` stays transparent) and composited over every tile
    /// in the same pass so grid hairlines, active-universe borders, and labels
    /// render at 60 FPS with zero readbacks. Returns the letterboxed placement
    /// of each tile (or `None` if the swapchain skipped this frame).
    pub fn present_tiles(
        &self,
        presenter: &mut Presenter,
        tiles: &[Tile<'_>],
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Vec<Placement>>, String> {
        match (&self.0, &mut presenter.0) {
            (DisplayDriver::Wgpu(d), PresenterDriver::Wgpu(p)) => {
                d.present_tiles(p, tiles, window_width, window_height, overlay)
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            (DisplayDriver::WebGl(_), PresenterDriver::WebGl(_)) => {
                let _ = (tiles, window_width, window_height, overlay);
                Err("multi-tile presentation is not supported on WebGL2".to_string())
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            _ => Err("presenter belongs to a different GPU driver".to_string()),
        }
    }
}

enum ImageSource<'a> {
    Blank,
    Device(u64, &'a wgpu::Buffer),
    HostUploaded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceTextureAction {
    Present,
    Skip,
    ReconfigureAndSkip,
}

fn classify_surface_texture(outcome: &wgpu::CurrentSurfaceTexture) -> SurfaceTextureAction {
    match outcome {
        wgpu::CurrentSurfaceTexture::Success(_) | wgpu::CurrentSurfaceTexture::Suboptimal(_) => {
            SurfaceTextureAction::Present
        }
        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
            SurfaceTextureAction::Skip
        }
        wgpu::CurrentSurfaceTexture::Outdated
        | wgpu::CurrentSurfaceTexture::Lost
        | wgpu::CurrentSurfaceTexture::Validation => SurfaceTextureAction::ReconfigureAndSkip,
    }
}

impl WgpuDisplay {
    fn is_device_lost(&self) -> bool {
        self.device_lost.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn device_lost_error(&self) -> String {
        crate::told(&self.heard, "the GPU device was lost".to_owned())
    }

    fn run_guarded<R>(&self, f: impl FnOnce() -> R) -> Result<R, String> {
        if self.is_device_lost() {
            return Err(self.device_lost_error());
        }
        let scopes =
            (!self.wait.parks_with_host()).then(|| crate::failure::Scopes::push(&self.device));
        let out = f();
        if let Some(scopes) = scopes
            && let Err(error) = scopes.pop(self.wait, "")
        {
            return Err(crate::told(&self.heard, error.said()));
        }
        Ok(out)
    }

    fn configure_surface_guarded(&self, presenter: &mut WgpuPresenter) -> Result<(), String> {
        self.run_guarded(|| {
            presenter.surface.configure(&self.device, &presenter.config);
        })
    }

    /// Acquires the next swapchain frame, skipping minimized (`0x0`) windows
    /// and reconfiguring cleanly on `Outdated`, `Lost`, or `Validation`
    /// (which DX12 reports after Windows lock-screen, UAC, or display sleep).
    fn acquire_surface_texture(
        &self,
        presenter: &mut WgpuPresenter,
        window_width: u32,
        window_height: u32,
    ) -> Result<Option<wgpu::SurfaceTexture>, String> {
        if self.is_device_lost() {
            return Err(self.device_lost_error());
        }
        if window_width == 0 || window_height == 0 {
            return Ok(None);
        }
        if (presenter.config.width, presenter.config.height) != (window_width, window_height) {
            presenter.config.width = window_width;
            presenter.config.height = window_height;
            if let Err(error) = self.configure_surface_guarded(presenter) {
                if self.is_device_lost() {
                    return Err(error);
                }
                return Ok(None);
            }
        }
        let acquired = self.run_guarded(|| presenter.surface.get_current_texture());
        match acquired {
            Ok(outcome) => match classify_surface_texture(&outcome) {
                SurfaceTextureAction::Present => match outcome {
                    wgpu::CurrentSurfaceTexture::Success(texture)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok(Some(texture)),
                    _ => unreachable!(),
                },
                SurfaceTextureAction::Skip => Ok(None),
                SurfaceTextureAction::ReconfigureAndSkip => {
                    if let Err(error) = self.configure_surface_guarded(presenter)
                        && self.is_device_lost()
                    {
                        return Err(error);
                    }
                    Ok(None)
                }
            },
            Err(error) => {
                if self.is_device_lost() {
                    return Err(error);
                }
                let _ = self.configure_surface_guarded(presenter);
                Ok(None)
            }
        }
    }

    fn presenter(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<WgpuPresenter, String> {
        let (instance, adapter, device) = (&self.instance, &self.adapter, &self.device);
        let surface = instance
            .create_surface(target)
            .map_err(|error| error.to_string())?;
        let capabilities = surface.get_capabilities(adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| !format.is_srgb())
            .or_else(|| capabilities.formats.first().copied())
            .ok_or_else(|| "the surface offers no formats".to_string())?;
        let mut config = surface
            .get_default_config(adapter, width.max(1), height.max(1))
            .ok_or_else(|| "the adapter cannot present to this surface".to_string())?;
        config.format = format;
        self.run_guarded(|| {
            surface.configure(device, &config);
        })?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("entelechy blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("entelechy blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("entelechy blit"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("entelechy blit"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: self.passes.pipeline_cache(),
        });
        let overlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("entelechy blit overlay"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: self.passes.pipeline_cache(),
        });
        self.passes.note_pipeline_compiled();
        let uniform = self.buffer("blit frame", &[0; 96], wgpu::BufferUsages::UNIFORM);
        let blank = self.buffer("blit blank", &[0; 16], wgpu::BufferUsages::STORAGE);
        let overlay = self.buffer("blit overlay", &[0; 16], wgpu::BufferUsages::STORAGE);
        Ok(WgpuPresenter {
            surface,
            config,
            pipeline,
            overlay_pipeline,
            layout,
            srgb: format.is_srgb(),
            uniform,
            blank,
            host_image: None,
            host_image_gen: 0,
            host_image_scratch: Vec::new(),
            overlay,
            overlay_gen: 1,
            overlay_key: None,
            overlay_scratch: Vec::new(),
            bind_group: None,
            tile_uniforms: Vec::new(),
            tile_bind_groups: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn present(
        &self,
        presenter: &mut WgpuPresenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        let enc = encoding_code(encoding)?;
        let image = device
            .downcast_ref::<DeviceImage>()
            .ok_or_else(|| "image is resident on a different backend".to_string())?;
        let buffer = image.buffer.as_ref().ok_or_else(|| {
            "resident compressed texture cannot be presented directly without unpacking".to_string()
        })?;
        let placed = placement(width, height, window_width, window_height);
        let full_clip = Placement {
            x: 0,
            y: 0,
            width: window_width,
            height: window_height,
        };
        self.present_buffer(
            presenter,
            ImageSource::Device(image.id, buffer),
            enc,
            width,
            height,
            PlacedRect::from(placed),
            full_clip,
            false,
            window_width,
            window_height,
            overlay,
        )
        .map(|opt| opt.map(PlacedRect::to_placement))
    }

    #[allow(clippy::too_many_arguments)]
    fn present_in(
        &self,
        presenter: &mut WgpuPresenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        viewport: Placement,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        self.present_in_view(
            presenter,
            device,
            width,
            height,
            encoding,
            viewport,
            BackdropTransform::IDENTITY,
            window_width,
            window_height,
            overlay,
        )
        .map(|opt| opt.map(PlacedRect::to_placement))
    }

    #[allow(clippy::too_many_arguments)]
    fn present_in_view(
        &self,
        presenter: &mut WgpuPresenter,
        device: &(dyn Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: Encoding,
        viewport: Placement,
        transform: BackdropTransform,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<PlacedRect>, String> {
        let enc = encoding_code(encoding)?;
        let image = device
            .downcast_ref::<DeviceImage>()
            .ok_or_else(|| "image is resident on a different backend".to_string())?;
        let buffer = image.buffer.as_ref().ok_or_else(|| {
            "resident compressed texture cannot be presented directly without unpacking".to_string()
        })?;
        let placed = place_in_viewport(width, height, viewport, transform);
        self.present_buffer(
            presenter,
            ImageSource::Device(image.id, buffer),
            enc,
            width,
            height,
            placed,
            viewport,
            !transform.is_identity(),
            window_width,
            window_height,
            overlay,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn present_pixels_in(
        &self,
        presenter: &mut WgpuPresenter,
        pixels: &[[f32; 4]],
        width: u32,
        height: u32,
        viewport: Placement,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Placement>, String> {
        self.present_pixels_in_view(
            presenter,
            pixels,
            width,
            height,
            viewport,
            BackdropTransform::IDENTITY,
            window_width,
            window_height,
            overlay,
        )
        .map(|opt| opt.map(PlacedRect::to_placement))
    }

    #[allow(clippy::too_many_arguments)]
    fn present_pixels_in_view(
        &self,
        presenter: &mut WgpuPresenter,
        pixels: &[[f32; 4]],
        width: u32,
        height: u32,
        viewport: Placement,
        transform: BackdropTransform,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<PlacedRect>, String> {
        if self.is_device_lost() {
            return Err(self.device_lost_error());
        }
        if window_width == 0 || window_height == 0 {
            return Ok(None);
        }
        if width == 0 || height == 0 || pixels.is_empty() {
            return self
                .present_blank(presenter, window_width, window_height, overlay)
                .map(|shown| shown.then(PlacedRect::default));
        }
        let pixel_count = (width as usize)
            .saturating_mul(height as usize)
            .min(pixels.len());
        let byte_len = pixel_count * 16;
        let needed = (byte_len.max(16) as u64).div_ceil(16) * 16;
        presenter.host_image_scratch.clear();
        presenter.host_image_scratch.reserve(byte_len);
        for &[r, g, b, a] in &pixels[..pixel_count] {
            presenter
                .host_image_scratch
                .extend_from_slice(&r.to_le_bytes());
            presenter
                .host_image_scratch
                .extend_from_slice(&g.to_le_bytes());
            presenter
                .host_image_scratch
                .extend_from_slice(&b.to_le_bytes());
            presenter
                .host_image_scratch
                .extend_from_slice(&a.to_le_bytes());
        }
        self.run_guarded(|| {
            if presenter
                .host_image
                .as_ref()
                .is_none_or(|buf| needed > buf.size())
            {
                let grown = needed.next_power_of_two().max(4096);
                let next = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("blit host image"),
                    size: grown,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                presenter.bind_group = None;
                if let Some(old) = presenter.host_image.replace(next) {
                    crate::wait::discard(old);
                }
                presenter.host_image_gen = presenter.host_image_gen.wrapping_add(1).max(1);
            }
            if let Some(buf) = &presenter.host_image {
                self.queue
                    .write_buffer(buf, 0, &presenter.host_image_scratch);
            }
        })?;
        let placed = place_in_viewport(width, height, viewport, transform);
        self.present_buffer(
            presenter,
            ImageSource::HostUploaded,
            0.0,
            width,
            height,
            placed,
            viewport,
            !transform.is_identity(),
            window_width,
            window_height,
            overlay,
        )
    }

    fn present_blank(
        &self,
        presenter: &mut WgpuPresenter,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<bool, String> {
        self.present_buffer(
            presenter,
            ImageSource::Blank,
            0.0,
            0,
            0,
            PlacedRect::default(),
            Placement::default(),
            false,
            window_width,
            window_height,
            overlay,
        )
        .map(|placed| placed.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn present_buffer(
        &self,
        presenter: &mut WgpuPresenter,
        image_source: ImageSource<'_>,
        encoding: f32,
        width: u32,
        height: u32,
        placement: PlacedRect,
        clip: Placement,
        backdrop_framed: bool,
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<PlacedRect>, String> {
        if self.is_device_lost() {
            return Err(self.device_lost_error());
        }
        if window_width == 0 || window_height == 0 {
            return Ok(None);
        }
        let _ = self.batch.flush();
        let (gpu_device, queue) = (&self.device, &self.queue);
        let (ox, oy) = overlay
            .and_then(|o| o.origin)
            .map_or((0.0, 0.0), |(x, y)| (x as f32, y as f32));
        let mark = overlay
            .and_then(|o| o.reticle)
            .map_or([0.0; 4], |r| [r.x, r.y, r.radius, r.alpha]);
        let flag_bits = u32::from(presenter.srgb) | (u32::from(backdrop_framed) << 1);
        let frame: [f32; 24] = [
            window_width as f32,
            window_height as f32,
            width as f32,
            height as f32,
            placement.x,
            placement.y,
            placement.width,
            placement.height,
            flag_bits as f32,
            overlay.map_or(0.0, |o| o.width as f32),
            overlay.map_or(0.0, |o| o.height as f32),
            overlay.map_or(0.0, |o| f32::from(u8::from(o.centered))),
            encoding,
            ox,
            oy,
            overlay.map_or(0.0, |o| f32::from(u8::from(o.keyed))),
            mark[0],
            mark[1],
            mark[2],
            mark[3],
            clip.x as f32,
            clip.y as f32,
            clip.x.saturating_add(clip.width) as f32,
            clip.y.saturating_add(clip.height) as f32,
        ];
        let Some(texture) = self.acquire_surface_texture(presenter, window_width, window_height)?
        else {
            return Ok(None);
        };
        let submitted = self.run_guarded(|| {
            let mut frame_bytes = [0u8; 96];
            for (chunk, &v) in frame_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&frame) {
                *chunk = v.to_le_bytes();
            }
            queue.write_buffer(&presenter.uniform, 0, &frame_bytes);
            self.upload_overlay(presenter, overlay);
            let (image_id, image_buf) = match image_source {
                ImageSource::Device(id, buf) => (id, buf),
                ImageSource::HostUploaded => (
                    u64::MAX - presenter.host_image_gen,
                    presenter.host_image.as_ref().unwrap_or(&presenter.blank),
                ),
                ImageSource::Blank => (0, &presenter.blank),
            };
            let cache_hit = presenter
                .bind_group
                .as_ref()
                .is_some_and(|(id, ov_gen, _)| *id == image_id && *ov_gen == presenter.overlay_gen);
            if !cache_hit {
                let bg = gpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("entelechy blit"),
                    layout: &presenter.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: presenter.uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: image_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: presenter.overlay.as_entire_binding(),
                        },
                    ],
                });
                presenter.bind_group = Some((image_id, presenter.overlay_gen, bg));
            }
            let bind_group = &presenter
                .bind_group
                .as_ref()
                .expect("blit bind group cached")
                .2;
            let view = texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = gpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("entelechy present"),
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("entelechy blit"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&presenter.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            queue.submit(Some(encoder.finish()));
            self.waiter_control.note_activity();
        });
        if let Err(error) = submitted {
            drop(texture);
            return Err(error);
        }
        queue.present(texture);
        Ok(Some(placement))
    }

    fn upload_overlay(&self, presenter: &mut WgpuPresenter, overlay: Option<Overlay<'_>>) {
        let Some(o) = overlay else {
            return;
        };
        if o.pixels.is_empty() {
            return;
        }
        let byte_len = o.pixels.len() * 4;
        let needed = (byte_len.max(16) as u64).div_ceil(16) * 16;
        if needed > presenter.overlay.size() {
            let grown = needed.next_power_of_two().max(4096);
            let next = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("blit overlay"),
                size: grown,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            presenter.bind_group = None;
            for slot in &mut presenter.tile_bind_groups {
                *slot = None;
            }
            let old = std::mem::replace(&mut presenter.overlay, next);
            crate::wait::discard(old);
            presenter.overlay_gen = presenter.overlay_gen.wrapping_add(1);
            presenter.overlay_key = None;
        }
        let key = match o.revision {
            Some(rev) => (o.width, o.height, true, rev),
            None => (o.width, o.height, false, hash_overlay_pixels(o.pixels)),
        };
        if presenter.overlay_key != Some(key) {
            let (src_words, dst_offset_bytes) = if let Some((start_px, end_px)) =
                partial_upload_word_range(
                    presenter.overlay_key,
                    o.width,
                    o.height,
                    o.revision,
                    o.dirty_rows,
                    o.pixels.len(),
                ) {
                (&o.pixels[start_px..end_px], (start_px * 4) as u64)
            } else {
                (o.pixels, 0u64)
            };

            let upload_bytes = src_words.len() * 4;
            if presenter.overlay_scratch.capacity() > byte_len.saturating_mul(4)
                && byte_len < 65_536
            {
                presenter.overlay_scratch.clear();
                presenter.overlay_scratch.shrink_to(byte_len);
            }
            presenter.overlay_scratch.resize(upload_bytes, 0);
            for (dst, &p) in presenter.overlay_scratch[..upload_bytes]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src_words)
            {
                *dst = p.to_le_bytes();
            }
            self.queue.write_buffer(
                &presenter.overlay,
                dst_offset_bytes,
                &presenter.overlay_scratch[..upload_bytes],
            );
            presenter.overlay_key = Some(key);
        }
    }

    fn present_tiles(
        &self,
        presenter: &mut WgpuPresenter,
        tiles: &[Tile<'_>],
        window_width: u32,
        window_height: u32,
        overlay: Option<Overlay<'_>>,
    ) -> Result<Option<Vec<Placement>>, String> {
        if self.is_device_lost() {
            return Err(self.device_lost_error());
        }
        if window_width == 0 || window_height == 0 {
            return Ok(None);
        }
        let _ = self.batch.flush();
        let (gpu_device, queue) = (&self.device, &self.queue);

        // Resolve every tile buffer up front before acquiring the swapchain texture.
        struct ResolvedTile<'a> {
            image: Option<(u64, &'a wgpu::Buffer)>,
            enc: f32,
            width: u32,
            height: u32,
            cell: Placement,
            placed: PlacedRect,
            reticle: Option<Reticle>,
        }
        let mut resolved = Vec::with_capacity(tiles.len());
        let mut placements = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let (image, enc, out_place, placed_rect) = match tile.device {
                Some(dev) => {
                    let enc = encoding_code(tile.encoding)?;
                    let img = dev
                        .downcast_ref::<DeviceImage>()
                        .ok_or_else(|| "image is resident on a different backend".to_string())?;
                    let buf = img.buffer.as_ref().ok_or_else(|| {
                        "resident compressed texture cannot be presented directly without unpacking"
                            .to_string()
                    })?;
                    let fit = placement_in(tile.width, tile.height, tile.cell);
                    let placed_rect = tile.placed.unwrap_or_else(|| PlacedRect::from(fit));
                    (Some((img.id, buf)), enc, fit, placed_rect)
                }
                None => (None, 0.0, Placement::default(), PlacedRect::default()),
            };
            placements.push(out_place);
            resolved.push(ResolvedTile {
                image,
                enc,
                width: tile.width,
                height: tile.height,
                cell: tile.cell,
                placed: placed_rect,
                reticle: tile.reticle,
            });
        }

        let Some(texture) = self.acquire_surface_texture(presenter, window_width, window_height)?
        else {
            return Ok(None);
        };

        let submitted = self.run_guarded(|| {
            let has_overlay = overlay.is_some_and(|o| !o.pixels.is_empty());
            if has_overlay {
                self.upload_overlay(presenter, overlay);
            }

            let total_slots = resolved.len() + usize::from(has_overlay);
            while presenter.tile_uniforms.len() < total_slots {
                presenter.tile_uniforms.push(self.buffer(
                    "blit tile frame",
                    &[0; 96],
                    wgpu::BufferUsages::UNIFORM,
                ));
                presenter.tile_bind_groups.push(None);
            }

            // Upload per-tile uniforms and ensure cached bind groups.
            let srgb = presenter.srgb as u8 as f32;
            for (idx, rt) in resolved.iter().enumerate() {
                let mark = rt
                    .reticle
                    .map_or([0.0; 4], |r| [r.x, r.y, r.radius, r.alpha]);
                let frame: [f32; 24] = [
                    window_width as f32,
                    window_height as f32,
                    rt.width as f32,
                    rt.height as f32,
                    rt.placed.x,
                    rt.placed.y,
                    rt.placed.width,
                    rt.placed.height,
                    srgb,
                    0.0,
                    0.0,
                    0.0,
                    rt.enc,
                    0.0,
                    0.0,
                    0.0,
                    mark[0],
                    mark[1],
                    mark[2],
                    mark[3],
                    rt.cell.x as f32,
                    rt.cell.y as f32,
                    rt.cell.x.saturating_add(rt.cell.width) as f32,
                    rt.cell.y.saturating_add(rt.cell.height) as f32,
                ];
                let mut frame_bytes = [0u8; 96];
                for (chunk, &v) in frame_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&frame) {
                    *chunk = v.to_le_bytes();
                }
                queue.write_buffer(&presenter.tile_uniforms[idx], 0, &frame_bytes);

                let (image_id, image_buf) = match rt.image {
                    Some((id, buf)) => (id, buf),
                    None => (0, &presenter.blank),
                };
                let hit =
                    presenter.tile_bind_groups[idx]
                        .as_ref()
                        .is_some_and(|(id, ov_gen, _)| {
                            *id == image_id && *ov_gen == presenter.overlay_gen
                        });
                if !hit {
                    let bg = gpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("entelechy tile blit"),
                        layout: &presenter.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: presenter.tile_uniforms[idx].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: image_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: presenter.overlay.as_entire_binding(),
                            },
                        ],
                    });
                    presenter.tile_bind_groups[idx] = Some((image_id, presenter.overlay_gen, bg));
                }
            }

            // Upload alpha-keyed overlay pass uniform (last slot).
            if let Some(o) = overlay
                && has_overlay
            {
                let ov_idx = resolved.len();
                let (ox, oy) = o.origin.map_or((0.0, 0.0), |(x, y)| (x as f32, y as f32));
                let frame: [f32; 24] = [
                    window_width as f32,
                    window_height as f32,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    srgb,
                    o.width as f32,
                    o.height as f32,
                    f32::from(u8::from(o.centered)),
                    0.0,
                    ox,
                    oy,
                    1.0, // alpha-keyed overlay; transparent pixels discard
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    window_width as f32,
                    window_height as f32,
                ];
                let mut frame_bytes = [0u8; 96];
                for (chunk, &v) in frame_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&frame) {
                    *chunk = v.to_le_bytes();
                }
                queue.write_buffer(&presenter.tile_uniforms[ov_idx], 0, &frame_bytes);
                let hit = presenter.tile_bind_groups[ov_idx]
                    .as_ref()
                    .is_some_and(|(id, ov_gen, _)| *id == 0 && *ov_gen == presenter.overlay_gen);
                if !hit {
                    let bg = gpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("entelechy tile overlay"),
                        layout: &presenter.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: presenter.tile_uniforms[ov_idx].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: presenter.blank.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: presenter.overlay.as_entire_binding(),
                            },
                        ],
                    });
                    presenter.tile_bind_groups[ov_idx] = Some((0, presenter.overlay_gen, bg));
                }
            }

            let view = texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = gpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("entelechy present tiles"),
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("entelechy tile blit"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&presenter.pipeline);
                for (idx, rt) in resolved.iter().enumerate() {
                    let cx = rt.cell.x.min(window_width);
                    let cy = rt.cell.y.min(window_height);
                    let cw = rt.cell.width.min(window_width.saturating_sub(cx));
                    let ch = rt.cell.height.min(window_height.saturating_sub(cy));
                    if cw == 0 || ch == 0 {
                        continue;
                    }
                    let bg = &presenter.tile_bind_groups[idx]
                        .as_ref()
                        .expect("tile bind group cached")
                        .2;
                    pass.set_scissor_rect(cx, cy, cw, ch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..3, 0..1);
                }
                if has_overlay && window_width > 0 && window_height > 0 {
                    let bg = &presenter.tile_bind_groups[resolved.len()]
                        .as_ref()
                        .expect("overlay bind group cached")
                        .2;
                    pass.set_pipeline(&presenter.overlay_pipeline);
                    pass.set_scissor_rect(0, 0, window_width, window_height);
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            queue.submit(Some(encoder.finish()));
            self.waiter_control.note_activity();
        });
        if let Err(error) = submitted {
            drop(texture);
            return Err(error);
        }
        queue.present(texture);
        Ok(Some(placements))
    }

    /// A buffer of `contents`, as the backend makes one.
    fn buffer(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (contents.len().max(16) as u64).div_ceil(16) * 16;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !contents.is_empty() {
            self.queue.write_buffer(&buffer, 0, contents);
        }
        buffer
    }
}

pub(crate) fn encoding_code(encoding: Encoding) -> Result<f32, String> {
    match encoding {
        Encoding::Word => Ok(0.0),
        Encoding::F16 => Ok(1.0),
        Encoding::Unorm8 => Ok(2.0),
        other => Err(format!(
            "pixel encoding `{other}` cannot be presented directly on the GPU"
        )),
    }
}

/// Computes a sound partial `(start_word, end_word)` upload window when
/// `dirty_rows` applies to an already-resident overlay of identical dimensions
/// and the immediately preceding monotonic `revision`.
fn partial_upload_word_range(
    prev_key: Option<(u32, u32, bool, u64)>,
    width: u32,
    height: u32,
    revision: Option<u64>,
    dirty_rows: Option<(u32, u32)>,
    total_words: usize,
) -> Option<(usize, usize)> {
    let (y0, y1) = dirty_rows?;
    let (pw, ph, prev_is_rev, prev_rev) = prev_key?;
    let rev = revision?;
    if !prev_is_rev
        || pw != width
        || ph != height
        || prev_rev.wrapping_add(1).max(1) != rev
        || width == 0
        || height == 0
    {
        return None;
    }
    let cy0 = y0.min(height);
    let cy1 = y1.min(height);
    if cy0 >= cy1 {
        return None;
    }
    let start_px = (cy0 as usize).saturating_mul(width as usize);
    let end_px = ((cy1 as usize).saturating_mul(width as usize)).min(total_words);
    (start_px < end_px).then_some((start_px, end_px))
}

/// Fast 64-bit content digest over `0x00RRGGBB` overlay words so steady-state
/// frames with an unchanged F10 HUD skip re-uploading hundreds of kilobytes.
fn hash_overlay_pixels(pixels: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (pixels.len() as u64);
    let (chunks, rem) = pixels.as_chunks::<2>();
    for pair in chunks {
        let word = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        h = (h ^ word).wrapping_mul(0x0000_0100_0000_01b3);
    }
    if let Some(&tail) = rem.first() {
        h = (h ^ u64::from(tail)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_fits_and_centers() {
        assert_eq!(
            placement(2, 1, 8, 2),
            Placement {
                x: 2,
                y: 0,
                width: 4,
                height: 2
            }
        );
        assert_eq!(
            placement(2, 1, 4, 4),
            Placement {
                x: 0,
                y: 1,
                width: 4,
                height: 2
            }
        );
        assert_eq!(placement(0, 1, 4, 4), Placement::default());
    }

    #[test]
    fn placement_in_fits_inside_cell() {
        let cell = Placement {
            x: 100,
            y: 50,
            width: 200,
            height: 100,
        };
        assert_eq!(
            placement_in(1, 1, cell),
            Placement {
                x: 150,
                y: 50,
                width: 100,
                height: 100,
            }
        );
        assert_eq!(placement_in(0, 10, cell), Placement::default());
    }

    #[test]
    fn the_blit_shader_compiles() {
        let Ok(gpu) = GpuBackend::new() else {
            eprintln!("skipping: no gpu");
            return;
        };
        let device = gpu.device();
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("entelechy blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        assert!(pollster::block_on(guard.pop()).is_none());
    }

    #[test]
    fn blit_renders_wide_f16_and_unorm8_identically() {
        let Ok(gpu) = GpuBackend::new() else {
            eprintln!("skipping: no gpu");
            return;
        };
        let display = gpu.display();
        #[allow(irrefutable_let_patterns)]
        let DisplayDriver::Wgpu(wgpu) = &display.0 else {
            return;
        };
        let device = &wgpu.device;
        let queue = &wgpu.queue;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("entelechy blit test"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("entelechy blit test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("entelechy blit test"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("entelechy blit test"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // 2x1 test image: pixel 0 = (1.0, 0.5, 0.25, 1.0), pixel 1 = (0.0, 1.0, 0.5, 1.0).
        let wide_words: Vec<u32> = [1.0f32, 0.5, 0.25, 1.0, 0.0, 1.0, 0.5, 1.0]
            .into_iter()
            .map(f32::to_bits)
            .collect();
        // IEEE-754 f16 bits: 1.0 = 0x3C00, 0.5 = 0x3800, 0.25 = 0x3400, 0.0 = 0x0000.
        let f16_words: Vec<u32> = vec![
            0x3C00u32 | (0x3800u32 << 16),
            0x3400u32 | (0x3C00u32 << 16),
            0x3C00u32 << 16,
            0x3800u32 | (0x3C00u32 << 16),
        ];
        // unorm8: 1.0 = 255, 0.5 = 128, 0.25 = 64, 0.0 = 0.
        let unorm8_words: Vec<u32> = vec![
            255u32 | (128u32 << 8) | (64u32 << 16) | (255u32 << 24),
            (255u32 << 8) | (128u32 << 16) | (255u32 << 24),
        ];

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blit target"),
            size: wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blit readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let overlay = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let expected: [u8; 8] = [255, 128, 64, 255, 0, 255, 128, 255];
        for (enc, words) in [
            (Encoding::Word, &wide_words),
            (Encoding::F16, &f16_words),
            (Encoding::Unorm8, &unorm8_words),
        ] {
            let code = encoding_code(enc).unwrap();
            let frame: [f32; 24] = [
                2.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, code, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0,
            ];
            let frame_bytes: Vec<u8> = frame.iter().flat_map(|v| v.to_le_bytes()).collect();
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame"),
                size: frame_bytes.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&uniform, 0, &frame_bytes);
            let img_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let img_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("img"),
                size: (img_bytes.len() as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&img_buf, 0, &img_bytes);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: img_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: overlay.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("blit"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            }
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d {
                    width: 2,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(encoder.finish()));
            let slice = readback.slice(0..8);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let got: Vec<u8> = slice.get_mapped_range().unwrap().to_vec();
            readback.unmap();
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    g.abs_diff(e) <= 1,
                    "{enc} byte {i}: got {g}, expected {e} (all={got:?})"
                );
            }
        }
    }

    #[test]
    fn blit_blends_alpha_keyed_overlay_pixels() {
        let Ok(gpu) = GpuBackend::new() else {
            eprintln!("skipping: no gpu");
            return;
        };
        let display = gpu.display();
        #[allow(irrefutable_let_patterns)]
        let DisplayDriver::Wgpu(wgpu) = &display.0 else {
            return;
        };
        let device = &wgpu.device;
        let queue = &wgpu.queue;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("entelechy blit keyed test"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("entelechy blit keyed test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("entelechy blit keyed test"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("entelechy blit keyed test"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // 3x1 black-blue scene: all pixels = (0, 0, 1.0, 1.0) in unorm8.
        let scene_word = (255u32 << 16) | (255u32 << 24);
        let img_bytes: Vec<u8> = [scene_word, scene_word, scene_word]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        // 3x1 keyed overlay:
        //   px 0: alpha 0 -> transparent (scene blue stays)
        //   px 1: alpha 128 crimson-red (0x80FF0000) -> ~50% blend (128, 0, 127)
        //   px 2: alpha 255 gold (0xFFFFB000) -> opaque gold (255, 176, 0)
        let ov_bytes: Vec<u8> = [0x0000_0000u32, 0x80FF_0000u32, 0xFFFF_B000u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let frame: [f32; 24] = [
            3.0, 1.0, 3.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 3.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.0,
        ];
        let frame_bytes: Vec<u8> = frame.iter().flat_map(|v| v.to_le_bytes()).collect();

        let make_buf = |label, bytes: &[u8], usage| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (bytes.len() as u64).max(16),
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytes);
            buf
        };
        let uniform = make_buf("frame", &frame_bytes, wgpu::BufferUsages::UNIFORM);
        let img_buf = make_buf("img", &img_bytes, wgpu::BufferUsages::STORAGE);
        let ov_buf = make_buf("ov", &ov_bytes, wgpu::BufferUsages::STORAGE);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: img_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ov_buf.as_entire_binding(),
                },
            ],
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("keyed target"),
            size: wgpu::Extent3d {
                width: 3,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("keyed readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("keyed blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 3,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(0..12);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let got: Vec<u8> = slice.get_mapped_range().unwrap().to_vec();
        readback.unmap();
        let expected: [u8; 12] = [0, 0, 255, 255, 128, 0, 127, 255, 255, 176, 0, 255];
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                g.abs_diff(e) <= 2,
                "byte {i}: got {g}, expected {e} (all={got:?})"
            );
        }
    }

    #[test]
    fn partial_overlay_upload_requires_matching_geometry_and_consecutive_revision() {
        let prev = Some((100, 80, true, 10));
        assert_eq!(
            partial_upload_word_range(prev, 100, 80, Some(11), Some((10, 50)), 8000),
            Some((1000, 5000)),
            "consecutive revision on same size uploads only the dirty row band"
        );
        assert_eq!(
            partial_upload_word_range(prev, 100, 80, Some(12), Some((10, 50)), 8000),
            None,
            "skipped revision must fall back to full upload so intermediate chrome edits are never dropped"
        );
        assert_eq!(
            partial_upload_word_range(prev, 120, 80, Some(11), Some((10, 50)), 9600),
            None,
            "resized overlay must fall back to full upload"
        );
        assert_eq!(
            partial_upload_word_range(
                Some((100, 80, true, u64::MAX)),
                100,
                80,
                Some(1),
                Some((0, 10)),
                8000
            ),
            Some((0, 1000)),
            "wrapping revision 0->1 stays consecutive"
        );
        assert_eq!(
            partial_upload_word_range(None, 100, 80, Some(1), Some((10, 50)), 8000),
            None,
            "initial or post-grow upload must always be full"
        );
    }

    #[test]
    fn surface_validation_outcome_reconfigures_instead_of_erroring() {
        assert_eq!(
            classify_surface_texture(&wgpu::CurrentSurfaceTexture::Timeout),
            SurfaceTextureAction::Skip
        );
        assert_eq!(
            classify_surface_texture(&wgpu::CurrentSurfaceTexture::Occluded),
            SurfaceTextureAction::Skip
        );
        assert_eq!(
            classify_surface_texture(&wgpu::CurrentSurfaceTexture::Outdated),
            SurfaceTextureAction::ReconfigureAndSkip
        );
        assert_eq!(
            classify_surface_texture(&wgpu::CurrentSurfaceTexture::Lost),
            SurfaceTextureAction::ReconfigureAndSkip
        );
        assert_eq!(
            classify_surface_texture(&wgpu::CurrentSurfaceTexture::Validation),
            SurfaceTextureAction::ReconfigureAndSkip
        );
    }
}
