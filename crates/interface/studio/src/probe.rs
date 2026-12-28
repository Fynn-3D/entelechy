//! Live Player canvas Pixel / Field Probe (paired with Backdrop 10%–1600%
//! pixel zoom) and zero-allocation 96-frame oscilloscope ring buffer for `DEBUG`.
//!
//! Strictly zero GPU readback (`dl: 0`) when the probe is inactive. While
//! active, samples the active output or preview node via
//! [`entelechy_session::Session::read_pixel`], deduplicating unchanged
//! `(handle, x, y)` queries so inspecting a paused or zoomed frame costs zero
//! repeat GPU downloads.

use entelechy_kernel::Handle;
use entelechy_session::Session;
use entelechy_stage::{PlacedRect, hud};

use crate::theme::{InspectorTheme, scale_alpha};

/// Number of recent frame timings retained for the `DEBUG` oscilloscope waveform.
pub const FRAME_WAVE_CAP: usize = 96;

/// Minimum interval (seconds) between live GPU pixel readbacks while animating.
const LIVE_SAMPLE_INTERVAL_S: f64 = 0.08;

/// Zero-allocation ring buffer of recent evaluated frame durations (in ms).
#[derive(Clone, Debug)]
pub struct FrameWave {
    samples: [f32; FRAME_WAVE_CAP],
    head: usize,
    len: usize,
    rev: u64,
}

impl Default for FrameWave {
    fn default() -> Self {
        Self {
            samples: [0.0; FRAME_WAVE_CAP],
            head: 0,
            len: 0,
            rev: 0,
        }
    }
}

/// Summary statistics over a [`FrameWave`] window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameWaveStats {
    /// Most recent frame time in milliseconds.
    pub latest: f32,
    /// Arithmetic mean across recorded samples.
    pub avg: f32,
    /// 95th-percentile frame time across recorded samples.
    pub p95: f32,
    /// Maximum frame time across recorded samples.
    pub max: f32,
}

impl FrameWave {
    /// Pushes one finite non-negative frame time (`ms`).
    pub fn push(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let clamped = ms.min(999.9);
        self.samples[self.head] = clamped;
        self.head = (self.head + 1) % FRAME_WAVE_CAP;
        if self.len < FRAME_WAVE_CAP {
            self.len += 1;
        }
        self.rev = self.rev.wrapping_add(1);
    }

    /// Clears recorded frame history (e.g. on scene switch).
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.rev = self.rev.wrapping_add(1);
    }

    /// Number of recorded samples (`0..=FRAME_WAVE_CAP`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no samples have been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Monotonic revision bumped on every push or clear.
    #[inline]
    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Returns sample `i` in chronological order (`0` = oldest, `len - 1` = newest).
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        if i >= self.len {
            return 0.0;
        }
        let start = if self.len == FRAME_WAVE_CAP {
            self.head
        } else {
            0
        };
        self.samples[(start + i) % FRAME_WAVE_CAP]
    }

    /// Computes `(latest, avg, p95, max)` without heap allocation.
    pub fn stats(&self) -> Option<FrameWaveStats> {
        if self.len == 0 {
            return None;
        }
        let mut sorted = [0.0f32; FRAME_WAVE_CAP];
        let mut sum = 0.0f32;
        let mut max = 0.0f32;
        for (i, slot) in sorted.iter_mut().enumerate().take(self.len) {
            let v = self.get(i);
            *slot = v;
            sum += v;
            if v > max {
                max = v;
            }
        }
        let slice = &mut sorted[..self.len];
        slice.sort_by(|a, b| a.total_cmp(b));
        let latest = self.get(self.len - 1);
        let p95_idx = ((self.len - 1) * 95) / 100;
        Some(FrameWaveStats {
            latest,
            avg: sum / self.len as f32,
            p95: slice[p95_idx],
            max,
        })
    }
}

/// One sampled linear pixel from the live scene output or preview node.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeSample {
    /// Integer pixel column (`0..width`).
    pub px: u32,
    /// Integer pixel row (`0..height`).
    pub py: u32,
    /// Sampled output image width in pixels.
    pub width: u32,
    /// Sampled output image height in pixels.
    pub height: u32,
    /// Raw linear RGBA components read directly from the Typed Field.
    pub rgba: [f32; 4],
    /// Label of the sampled source (`"output"` or `"preview:<node>"`).
    pub source: String,
}

impl ProbeSample {
    /// Normalized pixel-center UV coordinates in `[0, 1]`.
    #[inline]
    pub fn uv(&self) -> (f32, f32) {
        let u = if self.width > 0 {
            (self.px as f32 + 0.5) / self.width as f32
        } else {
            0.0
        };
        let v = if self.height > 0 {
            (self.py as f32 + 0.5) / self.height as f32
        } else {
            0.0
        };
        (u, v)
    }

    /// Converts linear RGBA to display-referred 8-bit sRGB `[r, g, b, a]`.
    pub fn srgb8(&self) -> [u8; 4] {
        [
            linear_to_srgb_u8(self.rgba[0]),
            linear_to_srgb_u8(self.rgba[1]),
            linear_to_srgb_u8(self.rgba[2]),
            linear_alpha_u8(self.rgba[3]),
        ]
    }

    /// Packed opaque `0xFFRRGGBB` swatch preview color.
    #[inline]
    pub fn swatch_argb(&self) -> u32 {
        let [r, g, b, _] = self.srgb8();
        0xFF00_0000 | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
    }

    /// Uppercase `#RRGGBB` sRGB hex string.
    pub fn hex_rgb(&self) -> String {
        let [r, g, b, _] = self.srgb8();
        format!("#{r:02X}{g:02X}{b:02X}")
    }

    /// Rec.709 linear relative luminance `Y`.
    #[inline]
    pub fn luminance(&self) -> f32 {
        0.2126 * self.rgba[0] + 0.7152 * self.rgba[1] + 0.0722 * self.rgba[2]
    }

    /// Returns `true` when any RGB channel exceeds SDR white (`> 1.0005`).
    #[inline]
    pub fn is_hdr(&self) -> bool {
        self.rgba[0..3].iter().any(|&c| c.is_finite() && c > 1.0005)
    }

    /// Returns `true` when any channel is `NaN` or infinite.
    #[inline]
    pub fn has_non_finite(&self) -> bool {
        self.rgba.iter().any(|c| !c.is_finite())
    }

    /// Formats the sampled linear pixel as an `.ent` `vec4(...)` literal.
    pub fn format_vec4(&self) -> String {
        format!(
            "vec4({:.4}, {:.4}, {:.4}, {:.4})",
            self.rgba[0], self.rgba[1], self.rgba[2], self.rgba[3]
        )
    }
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    if !c.is_finite() || c <= 0.0 {
        return 0;
    }
    let clamped = c.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn linear_alpha_u8(a: f32) -> u8 {
    if !a.is_finite() {
        return 0;
    }
    (a.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Interactive Pixel / Field Probe state owned by [`crate::host::StudioHost`].
#[derive(Clone, Debug, Default)]
pub struct PixelProbe {
    /// Whether live pixel probing is armed (`Alt+I` or `DEBUG` `[probe]` toggle).
    pub active: bool,
    /// Optional locked/pinned scene pixel `(px, py)` set by clicking on the canvas.
    pub locked: Option<(u32, u32)>,
    /// Most recent sampled pixel value and metadata.
    pub sample: Option<ProbeSample>,
    last_handle: Option<Handle>,
    last_sample_s: Option<f64>,
    rev: u64,
}

impl PixelProbe {
    /// Monotonic revision bumped whenever probe visibility, lock, or sampled value changes.
    #[inline]
    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Toggles probe mode on/off (clears lock and cached sample when turned off).
    pub fn toggle(&mut self) -> bool {
        self.set_active(!self.active);
        self.active
    }

    /// Explicitly activates or deactivates probe mode.
    pub fn set_active(&mut self, active: bool) {
        if self.active == active {
            return;
        }
        self.active = active;
        if !active {
            self.locked = None;
            self.sample = None;
            self.last_handle = None;
            self.last_sample_s = None;
        }
        self.rev = self.rev.wrapping_add(1);
    }

    /// Pins the probe at integer pixel `(px, py)` (arms probe if needed).
    pub fn lock_at(&mut self, px: u32, py: u32) {
        self.active = true;
        self.locked = Some((px, py));
        self.last_handle = None;
        self.rev = self.rev.wrapping_add(1);
    }

    /// Releases any locked pixel while keeping live hover probing active.
    pub fn unlock(&mut self) -> bool {
        if self.locked.take().is_some() {
            self.last_handle = None;
            self.rev = self.rev.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Resets probe state on scene switch or Studio unmount.
    pub fn reset(&mut self) {
        let changed = self.active || self.locked.is_some() || self.sample.is_some();
        self.active = false;
        self.locked = None;
        self.sample = None;
        self.last_handle = None;
        self.last_sample_s = None;
        if changed {
            self.rev = self.rev.wrapping_add(1);
        }
    }

    /// Maps window coordinates `(wx, wy)` inside `place` to integer scene pixel `(px, py)`.
    pub fn window_to_pixel(
        wx: f64,
        wy: f64,
        place: PlacedRect,
        out_sz: (u32, u32),
    ) -> Option<(u32, u32)> {
        if place.width <= 0.0 || place.height <= 0.0 || out_sz.0 == 0 || out_sz.1 == 0 {
            return None;
        }
        let u = (wx as f32 - place.x) / place.width;
        let v = (wy as f32 - place.y) / place.height;
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        let px = ((u * out_sz.0 as f32).floor() as i64).clamp(0, out_sz.0 as i64 - 1) as u32;
        let py = ((v * out_sz.1 as f32).floor() as i64).clamp(0, out_sz.1 as i64 - 1) as u32;
        Some((px, py))
    }

    /// Samples the active output handle when probe is armed and a refresh is due.
    /// Returns `true` when the displayed probe sample changed.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_if_due(
        &mut self,
        session: &mut Session,
        handle: Handle,
        out_sz: (u32, u32),
        place: PlacedRect,
        cursor_pos: (f64, f64),
        over_inspector: bool,
        source_label: &str,
        now_s: f64,
    ) -> bool {
        if !self.active || out_sz.0 == 0 || out_sz.1 == 0 {
            return false;
        }
        let target_xy = if let Some((lx, ly)) = self.locked {
            Some((lx.min(out_sz.0 - 1), ly.min(out_sz.1 - 1)))
        } else if !over_inspector {
            Self::window_to_pixel(cursor_pos.0, cursor_pos.1, place, out_sz)
        } else {
            return false;
        };
        let Some((px, py)) = target_xy else {
            return false;
        };

        let same_handle = self.last_handle == Some(handle);
        let same_xy = self
            .sample
            .as_ref()
            .is_some_and(|s| s.px == px && s.py == py && s.source == source_label);
        if same_handle && same_xy {
            return false;
        }
        if !same_handle
            && self
                .last_sample_s
                .is_some_and(|prev| (now_s - prev).abs() < LIVE_SAMPLE_INTERVAL_S)
        {
            return false;
        }

        #[cfg(feature = "documents")]
        let pixel_res = session.read_pixel(handle, px, py).ok();
        #[cfg(not(feature = "documents"))]
        let pixel_res = if session.field(handle).is_ok() {
            let host = session.runtime().host();
            host.domain(handle)
                .ok()
                .zip(host.schema(handle).ok())
                .and_then(|(dom, schema)| {
                    if !schema.is_pixel() {
                        return None;
                    }
                    let w = dom.width();
                    let h = dom.height().saturating_mul(dom.depth());
                    if px >= w || py >= h {
                        return None;
                    }
                    let words = host
                        .element(handle, py.saturating_mul(w).saturating_add(px))
                        .ok()?;
                    Some([
                        f32::from_bits(words[0]),
                        f32::from_bits(words[1]),
                        f32::from_bits(words[2]),
                        f32::from_bits(words[3]),
                    ])
                })
        } else {
            None
        };
        match pixel_res {
            Some(rgba) => {
                self.last_handle = Some(handle);
                self.last_sample_s = Some(now_s);
                let next = ProbeSample {
                    px,
                    py,
                    width: out_sz.0,
                    height: out_sz.1,
                    rgba,
                    source: source_label.to_owned(),
                };
                if self.sample.as_ref() != Some(&next) {
                    self.sample = Some(next);
                    self.rev = self.rev.wrapping_add(1);
                    return true;
                }
                false
            }
            None => {
                self.last_handle = Some(handle);
                self.last_sample_s = Some(now_s);
                if self.sample.take().is_some() {
                    self.rev = self.rev.wrapping_add(1);
                    return true;
                }
                false
            }
        }
    }

    /// Renders the translucent floating pixel reticle and micro-loupe badge onto
    /// the fullscreen composited canvas overlay (`pen_overlay`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_canvas_overlay(
        &self,
        panel: &mut hud::Panel,
        place: PlacedRect,
        out_sz: (u32, u32),
        win_w: u32,
        win_h: u32,
        scale: u32,
        theme: InspectorTheme,
    ) {
        if !self.active
            || out_sz.0 == 0
            || out_sz.1 == 0
            || place.width <= 0.0
            || place.height <= 0.0
        {
            return;
        }
        let Some(sample) = &self.sample else {
            return;
        };
        let s = scale.max(1);
        let pal = theme.palette();
        let px_w = place.width / out_sz.0 as f32;
        let px_h = place.height / out_sz.1 as f32;
        let cell_x0 = (place.x + sample.px as f32 * px_w).round() as i32;
        let cell_y0 = (place.y + sample.py as f32 * px_h).round() as i32;
        let cx = (place.x + (sample.px as f32 + 0.5) * px_w).round() as i32;
        let cy = (place.y + (sample.py as f32 + 0.5) * px_h).round() as i32;

        // Draw exact pixel cell outline when zoomed >= 3.5x so 1600% Backdrop inspection
        // highlights the exact texel under the probe.
        let reticle_col = if self.locked.is_some() {
            pal.accent
        } else {
            pal.ivory
        };
        let dark_halo = 0xB809_070F;
        if px_w >= 3.5 && px_h >= 3.5 {
            let rx = cell_x0.max(0) as u32;
            let ry = cell_y0.max(0) as u32;
            let rw = (px_w.round().max(2.0) as u32).min(win_w.saturating_sub(rx));
            let rh = (px_h.round().max(2.0) as u32).min(win_h.saturating_sub(ry));
            if rw >= 2 && rh >= 2 {
                hud::stroke_rect_argb(panel, rx, ry, rw, rh, 1, scale_alpha(reticle_col, 4, 5));
            }
        }
        // Subtle 4-arm crosshair with 3px center opening so the probed pixel stays unobstructed.
        let gap = (3 * s) as i32;
        let arm = (7 * s) as i32;
        for d in gap..=(gap + arm) {
            for &(dx, dy) in &[(d, 0), (-d, 0), (0, d), (0, -d)] {
                let x = cx + dx;
                let y = cy + dy;
                if x >= 1 && y >= 1 && (x as u32) + 1 < win_w && (y as u32) + 1 < win_h {
                    blend_px(panel, x as u32, y as u32, reticle_col);
                    if dy == 0 {
                        blend_px(panel, x as u32, (y + 1) as u32, dark_halo);
                    } else {
                        blend_px(panel, (x + 1) as u32, y as u32, dark_halo);
                    }
                }
            }
        }

        // Frosted floating micro-loupe pill offset cleanly away from the reticle.
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pin_tag = if self.locked.is_some() { " PIN" } else { "" };
        let hdr_tag = if sample.has_non_finite() {
            " NaN"
        } else if sample.is_hdr() {
            " HDR"
        } else {
            ""
        };
        let line1 = format!(
            "({},{}) {} Y{:.2}{pin_tag}{hdr_tag}",
            sample.px,
            sample.py,
            sample.hex_rgb(),
            sample.luminance()
        );
        let line2 = format!(
            "{:.3} {:.3} {:.3} {:.2}",
            sample.rgba[0], sample.rgba[1], sample.rgba[2], sample.rgba[3]
        );
        let text_cols = line1.len().max(line2.len()) as u32;
        let sw = 16 * s;
        let pad = 5 * s;
        let box_w = (pad * 3 + sw + text_cols * char_w).min(win_w.saturating_sub(8 * s));
        let box_h = 26 * s;
        let offset = (14 * s) as i32;
        let bx = if cx + offset + box_w as i32 + (4 * s) as i32 <= win_w as i32 {
            (cx + offset).max(4 * s as i32) as u32
        } else {
            (cx - offset - box_w as i32).max(4 * s as i32) as u32
        };
        let by = if cy + offset + box_h as i32 + (4 * s) as i32 <= win_h as i32 {
            (cy + offset).max(4 * s as i32) as u32
        } else {
            (cy - offset - box_h as i32).max(4 * s as i32) as u32
        };

        let bg = scale_alpha(pal.glass_bg | 0xFF00_0000, 11, 16);
        blend_box(panel, bx, by, box_w, box_h, bg);
        // Top accent hairline.
        let top_accent = if sample.has_non_finite() {
            pal.err
        } else if self.locked.is_some() {
            pal.accent
        } else {
            scale_alpha(pal.accent, 3, 5)
        };
        blend_box(panel, bx, by, box_w, s.max(1), top_accent);

        // Color swatch chip with crisp inner border.
        let sx = bx + pad;
        let sy = by + (box_h.saturating_sub(sw)) / 2;
        hud::fill_rect_argb(panel, sx, sy, sw, sw, sample.swatch_argb());
        hud::stroke_rect_argb(panel, sx, sy, sw, sw, 1, scale_alpha(pal.ivory, 2, 5));

        let tx = sx + sw + pad;
        let avail_cols = (bx + box_w)
            .saturating_sub(tx + pad)
            .checked_div(char_w)
            .unwrap_or(4)
            .max(4) as usize;
        hud::draw_text_argb(panel, &line1, tx, by + 4 * s, s, avail_cols, pal.ivory);
        let line2_col = if sample.has_non_finite() {
            pal.err
        } else if sample.is_hdr() {
            pal.node_output
        } else {
            pal.secondary
        };
        hud::draw_text_argb(panel, &line2, tx, by + 14 * s, s, avail_cols, line2_col);
    }
}

#[inline]
fn blend_over(dst: u32, src: u32) -> u32 {
    let sa = (src >> 24) & 0xFF;
    if sa == 0 {
        return dst;
    }
    if sa == 255 {
        return src;
    }
    let da = (dst >> 24) & 0xFF;
    let inv = 255 - sa;
    let out_a = sa + (da * inv + 127) / 255;
    if out_a == 0 {
        return 0;
    }
    let blend_ch = |shift: u32| -> u32 {
        let sc = (src >> shift) & 0xFF;
        let dc = (dst >> shift) & 0xFF;
        let num = sc * sa * 255 + dc * da * inv;
        let den = out_a * 255;
        ((num + den / 2) / den).min(255)
    };
    (out_a << 24) | (blend_ch(16) << 16) | (blend_ch(8) << 8) | blend_ch(0)
}

#[inline]
fn blend_px(panel: &mut hud::Panel, x: u32, y: u32, src: u32) {
    if x >= panel.width || y >= panel.height {
        return;
    }
    let idx = (y * panel.width + x) as usize;
    panel.pixels[idx] = blend_over(panel.pixels[idx], src);
}

fn blend_box(panel: &mut hud::Panel, x: u32, y: u32, w: u32, h: u32, src: u32) {
    let x1 = x.saturating_add(w).min(panel.width);
    let y1 = y.saturating_add(h).min(panel.height);
    if x >= x1 || y >= y1 || (src >> 24) == 0 {
        return;
    }
    for row in y..y1 {
        let base = (row * panel.width) as usize;
        for col in x..x1 {
            let idx = base + col as usize;
            panel.pixels[idx] = blend_over(panel.pixels[idx], src);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_wave_ring_computes_stats_without_overflow() {
        let mut wave = FrameWave::default();
        assert!(wave.stats().is_none());
        for i in 1..=120 {
            wave.push(i as f32 * 0.25);
        }
        assert_eq!(wave.len(), FRAME_WAVE_CAP);
        assert!((wave.get(0) - 6.25).abs() < 1e-4);
        assert!((wave.get(FRAME_WAVE_CAP - 1) - 30.0).abs() < 1e-4);
        let st = wave.stats().expect("stats");
        assert!((st.latest - 30.0).abs() < 1e-4);
        assert!((st.max - 30.0).abs() < 1e-4);
        assert!(st.p95 >= st.avg && st.p95 <= st.max);
        wave.clear();
        assert!(wave.is_empty());
    }

    #[test]
    fn probe_sample_formats_srgb_hdr_and_nan() {
        let sdr = ProbeSample {
            px: 10,
            py: 20,
            width: 100,
            height: 200,
            rgba: [1.0, 0.214_041_14, 0.0, 1.0],
            source: "output".to_owned(),
        };
        assert!(!sdr.is_hdr());
        assert!(!sdr.has_non_finite());
        assert_eq!(sdr.hex_rgb(), "#FF8000");
        assert!((sdr.uv().0 - 0.105).abs() < 1e-4);

        let hdr = ProbeSample {
            rgba: [2.5, 0.5, 0.1, 1.0],
            ..sdr.clone()
        };
        assert!(hdr.is_hdr());
        assert!(!hdr.has_non_finite());

        let nan = ProbeSample {
            rgba: [f32::NAN, 0.0, 0.0, 1.0],
            ..sdr
        };
        assert!(nan.has_non_finite());
    }

    #[test]
    fn window_to_pixel_maps_zoomed_backdrop_accurately() {
        let place = PlacedRect {
            x: -100.0,
            y: 50.0,
            width: 400.0,
            height: 200.0,
        };
        // Center of placed rect -> (50, 25) for a 100x50 image.
        assert_eq!(
            PixelProbe::window_to_pixel(100.0, 150.0, place, (100, 50)),
            Some((50, 25))
        );
        // Outside placed rect -> None.
        assert_eq!(
            PixelProbe::window_to_pixel(-101.0, 150.0, place, (100, 50)),
            None
        );
    }
}
