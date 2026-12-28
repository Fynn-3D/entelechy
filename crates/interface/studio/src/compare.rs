//! Live Multiverse A/B Wipe Curtain comparison over the Player canvas.
//!
//! Renders two live parallel universes (`A` on the left, `B` on the right)
//! sharing the exact same Backdrop `PlacedRect` (including 10%–1600% zoom and
//! pan!) via a single zero-readback GPU pass (`present_tiles` with clipped
//! halves) or CPU software-blit fallback, with an optical-glass vertical
//! divider, draggable center pill handle, double-click 50% reset, and subtle
//! frosted corner A/B badges.

use entelechy_stage::{Placement, hud};

use crate::theme::{InspectorTheme, scale_alpha};

/// Minimum & maximum normalized horizontal wipe ratio (`[2%, 98%]`).
const MIN_SPLIT: f32 = 0.02;
const MAX_SPLIT: f32 = 0.98;
const DOUBLE_CLICK_S: f64 = 0.35;

/// Click hit regions inside the floating A/B compare HUD overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareHit {
    /// Draggable vertical divider seam / center handle.
    Divider,
    /// `[⇄]` swap A ↔ B button.
    Swap,
    /// `[×]` close A/B comparison curtain button.
    Close,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HitBox {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl HitBox {
    fn contains(self, px: f64, py: f64) -> bool {
        if self.w == 0 || self.h == 0 {
            return false;
        }
        px >= self.x as f64
            && py >= self.y as f64
            && px < (self.x.saturating_add(self.w)) as f64
            && py < (self.y.saturating_add(self.h)) as f64
    }
}

/// Interactive Multiverse A/B Wipe Curtain state owned by [`crate::host::StudioHost`].
#[derive(Clone, Debug)]
pub struct CompareCurtain {
    /// Active compared universe branches `(left_a, right_b)`, or `None` when inactive.
    pub active: Option<(String, String)>,
    /// Horizontal curtain split fraction in `[0.02, 0.98]` (default `0.50`).
    pub split: f32,
    /// Whether the user is actively dragging the vertical wipe curtain.
    pub dragging: bool,
    /// Whether the pointer is hovering the vertical divider handle.
    pub hover_divider: bool,
    /// Short telemetry `(world_hash_short, frame_ms)` cached for left & right pills.
    pub left_meta: (String, f64),
    /// Short telemetry `(world_hash_short, frame_ms)` cached for right pill.
    pub right_meta: (String, f64),
    last_vp: Placement,
    last_scale: u32,
    swap_box: HitBox,
    close_box: HitBox,
    last_divider_click_s: Option<f64>,
    rev: u64,
}

impl Default for CompareCurtain {
    fn default() -> Self {
        Self {
            active: None,
            split: 0.50,
            dragging: false,
            hover_divider: false,
            left_meta: (String::new(), 0.0),
            right_meta: (String::new(), 0.0),
            last_vp: Placement::default(),
            last_scale: 1,
            swap_box: HitBox::default(),
            close_box: HitBox::default(),
            last_divider_click_s: None,
            rev: 0,
        }
    }
}

impl CompareCurtain {
    /// Monotonic revision bumped on every state or layout change.
    #[inline]
    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Returns `true` when an A/B wipe comparison is currently active.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Returns active compared branch names `(left_a, right_b)`.
    #[inline]
    pub fn branches(&self) -> Option<(&str, &str)> {
        self.active.as_ref().map(|(a, b)| (a.as_str(), b.as_str()))
    }

    /// Activates A/B wipe comparison between `left_a` and `right_b`.
    pub fn open(&mut self, left_a: impl Into<String>, right_b: impl Into<String>) {
        let a = left_a.into();
        let b = right_b.into();
        self.active = Some((a, b));
        self.split = self.split.clamp(MIN_SPLIT, MAX_SPLIT);
        self.dragging = false;
        self.rev = self.rev.wrapping_add(1);
    }

    /// Closes the A/B wipe comparison cleanly.
    pub fn close(&mut self) -> bool {
        if self.active.take().is_some() {
            self.dragging = false;
            self.hover_divider = false;
            self.swap_box = HitBox::default();
            self.close_box = HitBox::default();
            self.rev = self.rev.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Swaps the left (`A`) and right (`B`) branches cleanly.
    pub fn swap(&mut self) -> bool {
        if let Some((a, b)) = &mut self.active {
            std::mem::swap(a, b);
            std::mem::swap(&mut self.left_meta, &mut self.right_meta);
            self.rev = self.rev.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Sets the normalized split ratio clamped into `[0.02, 0.98]`.
    pub fn set_split(&mut self, ratio: f32) {
        let clamped = if ratio.is_finite() {
            ratio.clamp(MIN_SPLIT, MAX_SPLIT)
        } else {
            0.50
        };
        if (self.split - clamped).abs() > 1e-4 {
            self.split = clamped;
            self.rev = self.rev.wrapping_add(1);
        }
    }

    /// Updates cached badge metadata `(hash_short, frame_ms)` from the latest compare evaluation.
    pub fn update_meta(&mut self, left: (String, f64), right: (String, f64)) {
        if self.left_meta.0 != left.0 || self.right_meta.0 != right.0 {
            self.rev = self.rev.wrapping_add(1);
        }
        self.left_meta = left;
        self.right_meta = right;
    }

    /// Resets compare state cleanly on scene switch or Studio unmount.
    pub fn reset(&mut self) {
        self.close();
        self.split = 0.50;
        self.left_meta = (String::new(), 0.0);
        self.right_meta = (String::new(), 0.0);
        self.last_divider_click_s = None;
    }

    /// Returns the most recent physical UI scale factor rendered on this curtain.
    #[inline]
    pub fn last_scale(&self) -> u32 {
        self.last_scale.max(1)
    }

    /// Returns `true` when window X `wx` falls on the right (`B`) half of `vp`.
    #[inline]
    pub fn is_right_side(&self, wx: f64, vp: Placement) -> bool {
        wx >= f64::from(self.split_x(vp))
    }

    /// Computes the exact pixel X column of the wipe divider inside `vp`.
    #[inline]
    pub fn split_x(&self, vp: Placement) -> u32 {
        if vp.width <= 2 {
            return vp.x;
        }
        let dx = ((vp.width as f32) * self.split.clamp(MIN_SPLIT, MAX_SPLIT))
            .round()
            .clamp(1.0, (vp.width - 1) as f32) as u32;
        vp.x.saturating_add(dx)
    }

    /// Partitions `vp` into two strictly non-overlapping clip rectangles `(left_a, right_b)`.
    #[inline]
    pub fn split_clips(&self, vp: Placement) -> (Placement, Placement) {
        if vp.width == 0 || vp.height == 0 {
            return (Placement::default(), Placement::default());
        }
        let sx = self.split_x(vp);
        let lw = sx.saturating_sub(vp.x);
        let rw = vp.x.saturating_add(vp.width).saturating_sub(sx);
        (
            Placement {
                x: vp.x,
                y: vp.y,
                width: lw,
                height: vp.height,
            },
            Placement {
                x: sx,
                y: vp.y,
                width: rw,
                height: vp.height,
            },
        )
    }

    /// Hit-tests `(wx, wy)` against the floating `[⇄]` swap button, `[×]` close
    /// button, and vertical wipe divider seam inside `vp`.
    pub fn hit_test(&self, wx: f64, wy: f64, vp: Placement, scale: u32) -> Option<CompareHit> {
        if !self.is_active() || vp.width == 0 || vp.height == 0 {
            return None;
        }
        if self.close_box.contains(wx, wy) {
            return Some(CompareHit::Close);
        }
        if self.swap_box.contains(wx, wy) {
            return Some(CompareHit::Swap);
        }
        if wy < vp.y as f64 || wy >= vp.y.saturating_add(vp.height) as f64 {
            return None;
        }
        let sx = self.split_x(vp) as f64;
        let grab_half = (10 * scale.max(1)) as f64;
        if (wx - sx).abs() <= grab_half {
            return Some(CompareHit::Divider);
        }
        None
    }

    /// Handles pointer motion while active; returns `true` if curtain visual state changed.
    pub fn on_pointer_move(&mut self, wx: f64, wy: f64, vp: Placement, scale: u32) -> bool {
        if !self.is_active() {
            return false;
        }
        self.last_vp = vp;
        self.last_scale = scale.max(1);
        if self.dragging && vp.width > 2 {
            let ratio = ((wx as f32 - vp.x as f32) / vp.width as f32).clamp(MIN_SPLIT, MAX_SPLIT);
            let prev = self.split;
            self.set_split(ratio);
            return (self.split - prev).abs() > 1e-4;
        }
        let hover = self.hit_test(wx, wy, vp, scale) == Some(CompareHit::Divider);
        if hover != self.hover_divider {
            self.hover_divider = hover;
            self.rev = self.rev.wrapping_add(1);
            return true;
        }
        false
    }

    /// Handles primary mouse press on the compare overlay; returns the hit action if consumed.
    pub fn on_press(
        &mut self,
        wx: f64,
        wy: f64,
        vp: Placement,
        scale: u32,
        now_s: f64,
    ) -> Option<CompareHit> {
        let hit = self.hit_test(wx, wy, vp, scale)?;
        self.last_vp = vp;
        self.last_scale = scale.max(1);
        match hit {
            CompareHit::Divider => {
                if self
                    .last_divider_click_s
                    .is_some_and(|prev| (now_s - prev).abs() <= DOUBLE_CLICK_S)
                {
                    self.last_divider_click_s = None;
                    self.set_split(0.50);
                    self.dragging = false;
                } else {
                    self.last_divider_click_s = Some(now_s);
                    self.dragging = true;
                    if vp.width > 2 {
                        let ratio = ((wx as f32 - vp.x as f32) / vp.width as f32)
                            .clamp(MIN_SPLIT, MAX_SPLIT);
                        self.set_split(ratio);
                    }
                }
                self.rev = self.rev.wrapping_add(1);
                Some(CompareHit::Divider)
            }
            CompareHit::Swap => {
                self.swap();
                Some(CompareHit::Swap)
            }
            CompareHit::Close => {
                self.close();
                Some(CompareHit::Close)
            }
        }
    }

    /// Ends an active curtain drag cleanly.
    pub fn on_release(&mut self) -> bool {
        if self.dragging {
            self.dragging = false;
            self.rev = self.rev.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Renders the optical-glass vertical wipe divider, draggable center pill
    /// handle, and subtle frosted `A` / `B` branch badges into the fullscreen
    /// composited overlay (`pen_overlay`) beneath the Studio Inspector.
    pub fn draw_overlay(
        &mut self,
        panel: &mut hud::Panel,
        vp: Placement,
        scale: u32,
        theme: InspectorTheme,
    ) {
        let Some((branch_a, branch_b)) = self.active.clone() else {
            return;
        };
        if vp.width < 24 || vp.height < 24 {
            return;
        }
        self.last_vp = vp;
        let s = scale.max(1);
        self.last_scale = s;
        let pal = theme.palette();
        let sx = self.split_x(vp).clamp(vp.x + 1, vp.x + vp.width - 2);
        let y0 = vp.y;
        let y1 = vp.y.saturating_add(vp.height).min(panel.height);
        let hot = self.dragging || self.hover_divider;

        // 1. Feathered optical-glass vertical wipe hairline with dark contrast halo.
        let core_col = if self.dragging {
            pal.accent
        } else if self.hover_divider {
            pal.ivory
        } else {
            scale_alpha(pal.ivory, 7, 10)
        };
        let glow_col = if hot {
            scale_alpha(pal.accent, 5, 16)
        } else {
            scale_alpha(pal.accent, 2, 16)
        };
        let halo_col = 0x7208_0610;
        let h_total = y1.saturating_sub(y0).max(1) as f32;
        let fade = (24 * s) as f32;
        for row in y0..y1 {
            let d_top = (row - y0) as f32;
            let d_bot = (y1 - 1 - row) as f32;
            let edge_w = (d_top.min(d_bot) / fade).clamp(0.18, 1.0);
            let scale_a = |c: u32| -> u32 {
                let a = (((c >> 24) as f32) * edge_w).round().clamp(0.0, 255.0) as u32;
                (a << 24) | (c & 0x00FF_FFFF)
            };
            let _ = h_total;
            if sx >= 2 {
                blend_px(panel, sx - 2, row, scale_a(glow_col));
            }
            if sx >= 1 {
                blend_px(panel, sx - 1, row, scale_a(halo_col));
            }
            blend_px(panel, sx, row, scale_a(core_col));
            if sx + 1 < panel.width {
                blend_px(panel, sx + 1, row, scale_a(halo_col));
            }
            if sx + 2 < panel.width {
                blend_px(panel, sx + 2, row, scale_a(glow_col));
            }
        }

        // 2. Frosted center drag pill handle (`< | >`).
        let handle_w = 18 * s;
        let handle_h = 26 * s;
        let hx = sx
            .saturating_sub(handle_w / 2)
            .min(panel.width.saturating_sub(handle_w));
        let hy = y0 + vp.height / 2 - handle_h / 2;
        let pill_bg = scale_alpha(pal.glass_bg | 0xFF00_0000, if hot { 13 } else { 10 }, 16);
        blend_box(panel, hx, hy, handle_w, handle_h, pill_bg);
        let rim = if hot {
            scale_alpha(pal.accent, 4, 5)
        } else {
            scale_alpha(pal.ivory, 2, 7)
        };
        hud::stroke_rect_argb(panel, hx, hy, handle_w, handle_h, 1, rim);
        // Subtle vertical grip bars + tiny left/right chevrons.
        let mid_y = hy + handle_h / 2;
        let grip_col = if hot { pal.accent } else { pal.ivory };
        hud::fill_rect_argb(
            panel,
            hx + handle_w / 2,
            hy + 6 * s,
            s,
            handle_h.saturating_sub(12 * s),
            grip_col,
        );
        // Tiny `<` and `>` dots flanking the grip bar.
        for d in 0..(3 * s) {
            let off = d as i32;
            let lx = (hx + 4 * s) as i32 + off;
            let rx = (hx + handle_w - 5 * s) as i32 - off;
            let uy = mid_y as i32 - off;
            let dy = mid_y as i32 + off;
            if lx >= 0 && uy >= 0 {
                blend_px(panel, lx as u32, uy as u32, grip_col);
                blend_px(panel, lx as u32, dy as u32, grip_col);
            }
            if rx >= 0 && uy >= 0 {
                blend_px(panel, rx as u32, uy as u32, grip_col);
                blend_px(panel, rx as u32, dy as u32, grip_col);
            }
        }

        // 3. Minimal translucent `A` (top-left) and `B` + `[swap]` + `[x]` (top-right) badges.
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 6 * s;
        let badge_y = vp.y + 8 * s;
        let badge_h = 14 * s;
        let badge_bg = scale_alpha(pal.glass_bg | 0xFF00_0000, 10, 16);

        let left_pct = (self.split * 100.0).round() as u32;
        let label_a = if self.left_meta.0.is_empty() {
            format!("A · {branch_a} {left_pct}%")
        } else {
            format!("A · {branch_a} ({}) {left_pct}%", self.left_meta.0)
        };
        let aw = ((label_a.chars().count() as u32) * char_w + pad_x * 2)
            .min(vp.width / 2)
            .max(24 * s);
        let ax = vp.x + 10 * s;
        blend_box(panel, ax, badge_y, aw, badge_h, badge_bg);
        blend_box(panel, ax, badge_y, 2 * s, badge_h, pal.accent);
        let a_cols = (aw.saturating_sub(pad_x * 2) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &label_a,
            ax + pad_x,
            badge_y + 3 * s,
            s,
            a_cols,
            pal.ivory,
        );

        let right_pct = 100u32.saturating_sub(left_pct);
        let label_b = if self.right_meta.0.is_empty() {
            format!("B · {branch_b} {right_pct}%")
        } else {
            format!("B · {branch_b} ({}) {right_pct}%", self.right_meta.0)
        };
        let btn_w = 14 * s;
        let gap = 3 * s;
        let right_edge = vp.x.saturating_add(vp.width).saturating_sub(10 * s);
        let close_x = right_edge.saturating_sub(btn_w);
        let swap_x = close_x.saturating_sub(btn_w + gap);
        let bw = ((label_b.chars().count() as u32) * char_w + pad_x * 2)
            .min(swap_x.saturating_sub(ax + aw + 8 * s))
            .max(24 * s);
        let bx = swap_x.saturating_sub(bw + gap);

        if bx > ax + aw + 4 * s {
            blend_box(panel, bx, badge_y, bw, badge_h, badge_bg);
            blend_box(
                panel,
                bx + bw.saturating_sub(2 * s),
                badge_y,
                2 * s,
                badge_h,
                pal.secondary,
            );
            let b_cols = (bw.saturating_sub(pad_x * 2) / char_w).max(4) as usize;
            hud::draw_text_argb(
                panel,
                &label_b,
                bx + pad_x,
                badge_y + 3 * s,
                s,
                b_cols,
                pal.ivory,
            );
        }

        // `[<>]` swap button
        blend_box(panel, swap_x, badge_y, btn_w, badge_h, badge_bg);
        hud::draw_text_argb(
            panel,
            "<>",
            swap_x + 2 * s,
            badge_y + 3 * s,
            s,
            2,
            pal.accent,
        );
        self.swap_box = HitBox {
            x: swap_x,
            y: badge_y,
            w: btn_w,
            h: badge_h,
        };

        // `[x]` close button
        blend_box(panel, close_x, badge_y, btn_w, badge_h, badge_bg);
        hud::draw_text_argb(
            panel,
            "x",
            close_x + 4 * s,
            badge_y + 3 * s,
            s,
            1,
            pal.ivory,
        );
        self.close_box = HitBox {
            x: close_x,
            y: badge_y,
            w: btn_w,
            h: badge_h,
        };
    }
}

#[inline]
fn blend_px(panel: &mut hud::Panel, x: u32, y: u32, src: u32) {
    if x >= panel.width || y >= panel.height {
        return;
    }
    let sa = (src >> 24) & 0xFF;
    if sa == 0 {
        return;
    }
    let idx = (y * panel.width + x) as usize;
    if sa == 255 {
        panel.pixels[idx] = src;
        return;
    }
    let dst = panel.pixels[idx];
    let da = (dst >> 24) & 0xFF;
    let inv = 255 - sa;
    let out_a = sa + (da * inv + 127) / 255;
    if out_a == 0 {
        return;
    }
    let ch = |shift: u32| -> u32 {
        let sc = (src >> shift) & 0xFF;
        let dc = (dst >> shift) & 0xFF;
        ((sc * sa * 255 + dc * da * inv + out_a * 127) / (out_a * 255)).min(255)
    };
    panel.pixels[idx] = (out_a << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0);
}

fn blend_box(panel: &mut hud::Panel, x: u32, y: u32, w: u32, h: u32, src: u32) {
    let x1 = x.saturating_add(w).min(panel.width);
    let y1 = y.saturating_add(h).min(panel.height);
    if x >= x1 || y >= y1 || (src >> 24) == 0 {
        return;
    }
    for row in y..y1 {
        for col in x..x1 {
            blend_px(panel, col, row, src);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_clips_partition_viewport_without_overlap_or_gap() {
        let mut c = CompareCurtain::default();
        c.open("main", "warm");
        c.set_split(0.35);
        let vp = Placement {
            x: 100,
            y: 20,
            width: 1000,
            height: 600,
        };
        let (a, b) = c.split_clips(vp);
        assert_eq!(a.x, 100);
        assert_eq!(a.x + a.width, b.x);
        assert_eq!(a.width + b.width, vp.width);
        assert_eq!(a.height, vp.height);
        assert_eq!(b.height, vp.height);
    }

    #[test]
    fn divider_drag_double_click_reset_swap_and_close_work() {
        let mut c = CompareCurtain::default();
        let vp = Placement {
            x: 0,
            y: 0,
            width: 1000,
            height: 500,
        };
        c.open("main", "alt");
        assert_eq!(
            c.on_press(500.0, 250.0, vp, 1, 1.0),
            Some(CompareHit::Divider)
        );
        assert!(c.dragging);
        assert!(c.on_pointer_move(750.0, 250.0, vp, 1));
        assert!((c.split - 0.75).abs() < 1e-3);
        assert!(c.on_release());
        // Double-click snaps back to 50%.
        assert_eq!(
            c.on_press(750.0, 250.0, vp, 1, 1.2),
            Some(CompareHit::Divider)
        );
        assert!((c.split - 0.50).abs() < 1e-4);
        assert!(!c.dragging);

        assert!(c.swap());
        assert_eq!(c.branches(), Some(("alt", "main")));
        assert!(c.close());
        assert!(!c.is_active());
    }
}
