//! Where a picture lands in a window: fitted whole, aspect kept,
//! centered — plus optional 2D Backdrop pan/zoom presentation transforms.
//! Presenters, CPU blits and pointer mapping share this rule.

/// Minimum allowed Backdrop zoom multiplier (`10%` of fitted view).
pub const MIN_BACKDROP_ZOOM: f32 = 0.10;
/// Maximum allowed Backdrop zoom multiplier (`1600%` of fitted view).
pub const MAX_BACKDROP_ZOOM: f32 = 16.0;

/// The image's rectangle inside the window, in window pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Shown width.
    pub width: u32,
    /// Shown height.
    pub height: u32,
}

/// Signed floating-point rectangle of a presented picture in physical window
/// pixels (allows negative origins and oversized dimensions when zoomed in).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlacedRect {
    /// Left edge in physical window pixels (may be negative when panned/zoomed).
    pub x: f32,
    /// Top edge in physical window pixels (may be negative when panned/zoomed).
    pub y: f32,
    /// Shown width in physical window pixels.
    pub width: f32,
    /// Shown height in physical window pixels.
    pub height: f32,
}

impl From<Placement> for PlacedRect {
    #[inline]
    fn from(p: Placement) -> Self {
        Self {
            x: p.x as f32,
            y: p.y as f32,
            width: p.width as f32,
            height: p.height as f32,
        }
    }
}

impl PlacedRect {
    /// Lossy integer approximation clamped to non-negative coordinates for
    /// legacy `u32` `Placement` callers.
    #[inline]
    pub fn to_placement(self) -> Placement {
        if self.width <= 0.0 || self.height <= 0.0 {
            return Placement::default();
        }
        Placement {
            x: self.x.max(0.0).round() as u32,
            y: self.y.max(0.0).round() as u32,
            width: self.width.max(1.0).round() as u32,
            height: self.height.max(1.0).round() as u32,
        }
    }
}

/// Pure presentation-layer 2D pan/zoom transform (Blender Compositor Backdrop
/// style). Never alters scene `window()` dimensions, Kernel execution, or
/// committed `<~` state buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackdropTransform {
    /// Horizontal pan offset from fitted viewport center in physical window pixels.
    pub pan_x: f32,
    /// Vertical pan offset from fitted viewport center in physical window pixels.
    pub pan_y: f32,
    /// Multiplicative zoom factor over the fitted view (`1.0` = 100% Fit).
    pub zoom: f32,
}

impl Default for BackdropTransform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl BackdropTransform {
    /// Default centered 100% Fit presentation transform.
    pub const IDENTITY: Self = Self {
        pan_x: 0.0,
        pan_y: 0.0,
        zoom: 1.0,
    };

    /// Returns `true` when this transform is effectively at default 100% Fit.
    #[inline]
    pub fn is_identity(self) -> bool {
        self.pan_x.abs() < 0.35 && self.pan_y.abs() < 0.35 && (self.zoom - 1.0).abs() < 1e-3
    }

    /// Clamps zoom and sanitizes any non-finite coordinates.
    #[inline]
    pub fn sanitized(self) -> Self {
        let pan_x = if self.pan_x.is_finite() {
            self.pan_x
        } else {
            0.0
        };
        let pan_y = if self.pan_y.is_finite() {
            self.pan_y
        } else {
            0.0
        };
        let zoom = if self.zoom.is_finite() {
            self.zoom.clamp(MIN_BACKDROP_ZOOM, MAX_BACKDROP_ZOOM)
        } else {
            1.0
        };
        Self { pan_x, pan_y, zoom }
    }

    /// Zooms by multiplicative `factor` while keeping the scene pixel under
    /// physical window cursor `(cursor_x, cursor_y)` pinned relative to the
    /// fitted viewport center `(base_cx, base_cy)`.
    #[inline]
    pub fn zoom_at(
        self,
        cursor_x: f32,
        cursor_y: f32,
        factor: f32,
        base_cx: f32,
        base_cy: f32,
    ) -> Self {
        let cur = self.sanitized();
        if !factor.is_finite() || factor <= 0.0 {
            return cur;
        }
        let next_zoom = (cur.zoom * factor).clamp(MIN_BACKDROP_ZOOM, MAX_BACKDROP_ZOOM);
        // Subtle 100% magnetic detent so wheeling back to Fit settles cleanly without drift.
        let next_zoom = if (next_zoom - 1.0).abs() < 0.035 {
            1.0
        } else {
            next_zoom
        };
        let ratio = next_zoom / cur.zoom;
        let dx = cursor_x - base_cx;
        let dy = cursor_y - base_cy;
        let pan_x = dx - (dx - cur.pan_x) * ratio;
        let pan_y = dy - (dy - cur.pan_y) * ratio;
        if (next_zoom - 1.0).abs() < 1e-3 && pan_x.abs() < 8.0 && pan_y.abs() < 8.0 {
            return Self::IDENTITY;
        }
        Self {
            pan_x,
            pan_y,
            zoom: next_zoom,
        }
    }

    /// Softly clamps `pan_x`/`pan_y` so at least `min(48px, half image)` always
    /// stays visible inside `viewport` (prevents accidentally flinging the
    /// Backdrop completely off-screen into black void).
    #[inline]
    pub fn clamped_in(self, img_w: u32, img_h: u32, viewport: Placement) -> Self {
        let cur = self.sanitized();
        if viewport.width == 0 || viewport.height == 0 {
            return cur;
        }
        let base = if img_w > 0 && img_h > 0 {
            placement(img_w, img_h, viewport.width, viewport.height)
        } else {
            Placement {
                x: 0,
                y: 0,
                width: viewport.width,
                height: viewport.height,
            }
        };
        let pw = (base.width as f32 * cur.zoom).max(1.0);
        let ph = (base.height as f32 * cur.zoom).max(1.0);
        let margin_x = 48.0_f32.min(pw * 0.5).min(viewport.width as f32 * 0.45);
        let margin_y = 48.0_f32.min(ph * 0.5).min(viewport.height as f32 * 0.45);
        let limit_x = (viewport.width as f32 * 0.5 + pw * 0.5 - margin_x).max(0.0);
        let limit_y = (viewport.height as f32 * 0.5 + ph * 0.5 - margin_y).max(0.0);
        Self {
            pan_x: cur.pan_x.clamp(-limit_x, limit_x),
            pan_y: cur.pan_y.clamp(-limit_y, limit_y),
            zoom: cur.zoom,
        }
    }
}

/// Fits `width x height` into `target_width x target_height`, centered.
pub fn placement(width: u32, height: u32, target_width: u32, target_height: u32) -> Placement {
    if width == 0 || height == 0 || target_width == 0 || target_height == 0 {
        return Placement::default();
    }
    let scale = (target_width as f32 / width as f32).min(target_height as f32 / height as f32);
    let shown_width = ((width as f32 * scale) as u32).max(1);
    let shown_height = ((height as f32 * scale) as u32).max(1);
    Placement {
        x: (target_width - shown_width) / 2,
        y: (target_height - shown_height) / 2,
        width: shown_width,
        height: shown_height,
    }
}

/// Fits `width x height` inside `viewport` and applies `transform` around the
/// fitted center, returning signed floating-point window coordinates.
pub fn place_in_viewport(
    width: u32,
    height: u32,
    viewport: Placement,
    transform: BackdropTransform,
) -> PlacedRect {
    if width == 0 || height == 0 || viewport.width == 0 || viewport.height == 0 {
        return PlacedRect::default();
    }
    let inner = placement(width, height, viewport.width, viewport.height);
    let base_x = viewport.x as f32 + inner.x as f32;
    let base_y = viewport.y as f32 + inner.y as f32;
    let base_w = inner.width as f32;
    let base_h = inner.height as f32;
    let t = transform.sanitized();
    if t.is_identity() {
        return PlacedRect {
            x: base_x,
            y: base_y,
            width: base_w,
            height: base_h,
        };
    }
    let cx = base_x + base_w * 0.5;
    let cy = base_y + base_h * 0.5;
    let pw = (base_w * t.zoom).max(1.0);
    let ph = (base_h * t.zoom).max(1.0);
    PlacedRect {
        x: cx + t.pan_x - pw * 0.5,
        y: cy + t.pan_y - ph * 0.5,
        width: pw,
        height: ph,
    }
}

/// Computes the exact Backdrop `zoom` factor that presents `width x height`
/// at crisp `1:1` native device pixels inside `viewport`.
pub fn zoom_for_native_1_to_1(width: u32, height: u32, viewport: Placement) -> f32 {
    if width == 0 || height == 0 || viewport.width == 0 || viewport.height == 0 {
        return 1.0;
    }
    let inner = placement(width, height, viewport.width, viewport.height);
    if inner.width == 0 {
        return 1.0;
    }
    (width as f32 / inner.width as f32).clamp(MIN_BACKDROP_ZOOM, MAX_BACKDROP_ZOOM)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backdrop_zoom_at_pins_pixel_under_cursor() {
        let vp = Placement {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
        };
        let t0 = BackdropTransform::IDENTITY;
        let r0 = place_in_viewport(640, 360, vp, t0);
        let cursor = (900.0f32, 200.0f32);
        let u0 = (cursor.0 - r0.x) / r0.width;
        let v0 = (cursor.1 - r0.y) / r0.height;

        let t1 = t0.zoom_at(cursor.0, cursor.1, 2.5, 640.0, 360.0);
        let r1 = place_in_viewport(640, 360, vp, t1);
        let u1 = (cursor.0 - r1.x) / r1.width;
        let v1 = (cursor.1 - r1.y) / r1.height;
        assert!((u1 - u0).abs() < 1e-4, "cursor U drifted: {u0} -> {u1}");
        assert!((v1 - v0).abs() < 1e-4, "cursor V drifted: {v0} -> {v1}");
        assert!((zoom_for_native_1_to_1(640, 360, vp) - 0.5).abs() < 1e-3);

        // Extreme pan always keeps >= 48px inside viewport.
        let extreme = BackdropTransform {
            pan_x: 9999.0,
            pan_y: -9999.0,
            zoom: 1.0,
        }
        .clamped_in(640, 360, vp);
        let rc = place_in_viewport(640, 360, vp, extreme);
        assert!(
            rc.x <= vp.width as f32 - 47.5,
            "right pan leaked offscreen: {rc:?}"
        );
        assert!(rc.y + rc.height >= 47.5, "top pan leaked offscreen: {rc:?}");

        // Zooming back within 3.5% of 100% snaps cleanly to IDENTITY.
        let back = t1.zoom_at(cursor.0, cursor.1, 1.0 / 2.5, 640.0, 360.0);
        assert!(
            back.is_identity(),
            "100% zoom detent must snap cleanly: {back:?}"
        );
    }
}
