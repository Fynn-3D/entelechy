//! Crisp integer-scaled 7x7 geometric pixel icons for the Studio Inspector.
//!
//! Every icon renders strictly with `hud::fill_rect_argb` / `hud::stroke_rect_argb`
//! on a 7x7 logical grid multiplied by HiDPI `scale`, keeping zero external font
//! or SVG dependencies and staying razor-sharp at both 1x and 2x Retina.

use entelechy_session::play::hud;

use crate::graph_canvas::GraphLayoutMode;

use super::{HitTarget, Inspector, Rect};

/// Geometric pixel icon rendered inside compact Studio toolbar & action buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StudioIcon {
    Search,
    Close,
    Minus,
    ChevronLeft,
    ChevronRight,
    ChevronDown,
    ChevronUp,
    LayoutNebula,
    LayoutRing,
    LayoutFlow,
    LayoutSeed,
    Labels,
    Groups,
    Fit,
    Copy,
    FoldAll,
    UnfoldAll,
    OpenCapsule,
    Reset,
    Preview,
    Help,
    Clear,
}

impl StudioIcon {
    /// Returns the dedicated geometric icon for a Node Graph layout mode.
    pub(super) const fn for_layout(mode: GraphLayoutMode) -> Self {
        match mode {
            GraphLayoutMode::Nebula => Self::LayoutNebula,
            GraphLayoutMode::Ring => Self::LayoutRing,
            GraphLayoutMode::Flow => Self::LayoutFlow,
            GraphLayoutMode::Seed => Self::LayoutSeed,
        }
    }
}

/// Draws a 7x7 logical pixel icon with top-left `(ix, iy)` scaled by `s`.
pub(super) fn draw_icon(
    panel: &mut hud::Panel,
    ix: u32,
    iy: u32,
    s: u32,
    ink: u32,
    icon: StudioIcon,
) {
    let px = |panel: &mut hud::Panel, gx: u32, gy: u32, gw: u32, gh: u32| {
        hud::fill_rect_argb(panel, ix + gx * s, iy + gy * s, gw * s, gh * s, ink);
    };
    match icon {
        StudioIcon::Search => {
            px(panel, 1, 0, 3, 1);
            px(panel, 0, 1, 1, 3);
            px(panel, 4, 1, 1, 3);
            px(panel, 1, 4, 3, 1);
            px(panel, 4, 4, 1, 1);
            px(panel, 5, 5, 1, 1);
            px(panel, 6, 6, 1, 1);
        }
        StudioIcon::Close => {
            for i in 0..5u32 {
                px(panel, 1 + i, 1 + i, 1, 1);
                px(panel, 5 - i, 1 + i, 1, 1);
            }
        }
        StudioIcon::Minus => {
            px(panel, 1, 3, 5, 1);
        }
        StudioIcon::ChevronLeft => {
            px(panel, 4, 1, 1, 1);
            px(panel, 3, 2, 1, 1);
            px(panel, 2, 3, 1, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 4, 5, 1, 1);
        }
        StudioIcon::ChevronRight => {
            px(panel, 2, 1, 1, 1);
            px(panel, 3, 2, 1, 1);
            px(panel, 4, 3, 1, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 2, 5, 1, 1);
        }
        StudioIcon::ChevronDown => {
            px(panel, 1, 2, 1, 1);
            px(panel, 2, 3, 1, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 4, 3, 1, 1);
            px(panel, 5, 2, 1, 1);
        }
        StudioIcon::ChevronUp => {
            px(panel, 1, 4, 1, 1);
            px(panel, 2, 3, 1, 1);
            px(panel, 3, 2, 1, 1);
            px(panel, 4, 3, 1, 1);
            px(panel, 5, 4, 1, 1);
        }
        StudioIcon::LayoutNebula => {
            // Central diamond star + four spiral-arm constellation stars.
            px(panel, 3, 2, 1, 3);
            px(panel, 2, 3, 3, 1);
            px(panel, 1, 1, 1, 1);
            px(panel, 5, 0, 1, 1);
            px(panel, 6, 4, 1, 1);
            px(panel, 1, 6, 1, 1);
            px(panel, 5, 6, 1, 1);
        }
        StudioIcon::LayoutRing => {
            // Concentric orbital ring + central star core.
            px(panel, 2, 0, 3, 1);
            px(panel, 2, 6, 3, 1);
            px(panel, 0, 2, 1, 3);
            px(panel, 6, 2, 1, 3);
            px(panel, 1, 1, 1, 1);
            px(panel, 5, 1, 1, 1);
            px(panel, 1, 5, 1, 1);
            px(panel, 5, 5, 1, 1);
            px(panel, 3, 3, 1, 1);
        }
        StudioIcon::LayoutFlow => {
            // Left source node splitting into two right-hand DAG nodes.
            px(panel, 0, 2, 2, 3);
            px(panel, 2, 3, 2, 1);
            px(panel, 3, 1, 1, 5);
            px(panel, 4, 1, 1, 1);
            px(panel, 4, 5, 1, 1);
            px(panel, 5, 0, 2, 2);
            px(panel, 5, 4, 2, 2);
        }
        StudioIcon::LayoutSeed => {
            // Bottom root node blooming upward into two canopy nodes.
            px(panel, 2, 5, 3, 2);
            px(panel, 3, 3, 1, 2);
            px(panel, 1, 3, 5, 1);
            px(panel, 1, 2, 1, 1);
            px(panel, 5, 2, 1, 1);
            px(panel, 0, 0, 2, 2);
            px(panel, 5, 0, 2, 2);
        }
        StudioIcon::Labels => {
            // Left-pointing name tag with eyelet dot and miniature label bar.
            px(panel, 2, 1, 5, 1);
            px(panel, 2, 5, 5, 1);
            px(panel, 6, 2, 1, 3);
            px(panel, 1, 2, 1, 1);
            px(panel, 0, 3, 1, 1);
            px(panel, 1, 4, 1, 1);
            px(panel, 2, 3, 1, 1);
            px(panel, 4, 3, 2, 1);
        }
        StudioIcon::Groups => {
            // Stacked nested subgraph layers.
            hud::stroke_rect_argb(panel, ix, iy, 5 * s, 5 * s, s, ink);
            px(panel, 2, 2, 1, 1);
            px(panel, 6, 2, 1, 5);
            px(panel, 2, 6, 5, 1);
        }
        StudioIcon::Fit => {
            // Four-corner optical viewfinder brackets + center mark.
            px(panel, 0, 0, 2, 1);
            px(panel, 0, 1, 1, 1);
            px(panel, 5, 0, 2, 1);
            px(panel, 6, 1, 1, 1);
            px(panel, 0, 5, 1, 2);
            px(panel, 1, 6, 1, 1);
            px(panel, 6, 5, 1, 2);
            px(panel, 5, 6, 1, 1);
            px(panel, 3, 3, 1, 1);
        }
        StudioIcon::Copy => {
            // Overlapping back & front document sheets.
            px(panel, 0, 0, 5, 1);
            px(panel, 0, 1, 1, 4);
            hud::stroke_rect_argb(panel, ix + 2 * s, iy + 2 * s, 5 * s, 5 * s, s, ink);
        }
        StudioIcon::FoldAll => {
            // Converging top/bottom chevrons around a center fold seam.
            px(panel, 2, 0, 1, 1);
            px(panel, 4, 0, 1, 1);
            px(panel, 3, 1, 1, 1);
            px(panel, 1, 3, 5, 1);
            px(panel, 3, 5, 1, 1);
            px(panel, 2, 6, 1, 1);
            px(panel, 4, 6, 1, 1);
        }
        StudioIcon::UnfoldAll => {
            // Diverging top/bottom chevrons around a center seam.
            px(panel, 3, 0, 1, 1);
            px(panel, 2, 1, 1, 1);
            px(panel, 4, 1, 1, 1);
            px(panel, 1, 3, 5, 1);
            px(panel, 2, 5, 1, 1);
            px(panel, 4, 5, 1, 1);
            px(panel, 3, 6, 1, 1);
        }
        StudioIcon::OpenCapsule => {
            // Open frame with top-right jump arrow.
            px(panel, 0, 2, 3, 1);
            px(panel, 0, 2, 1, 5);
            px(panel, 0, 6, 5, 1);
            px(panel, 4, 4, 1, 3);
            px(panel, 4, 0, 3, 1);
            px(panel, 6, 0, 1, 3);
            px(panel, 5, 1, 1, 1);
            px(panel, 4, 2, 1, 1);
            px(panel, 3, 3, 1, 1);
        }
        StudioIcon::Reset => {
            // Counterclockwise circular reset arrow.
            px(panel, 2, 0, 1, 1);
            px(panel, 1, 1, 1, 1);
            px(panel, 2, 2, 1, 1);
            px(panel, 2, 1, 4, 1);
            px(panel, 5, 2, 1, 3);
            px(panel, 2, 5, 3, 1);
            px(panel, 1, 4, 1, 1);
        }
        StudioIcon::Preview => {
            // Viewport eye beacon.
            px(panel, 2, 1, 3, 1);
            px(panel, 1, 2, 1, 1);
            px(panel, 5, 2, 1, 1);
            px(panel, 0, 3, 1, 1);
            px(panel, 6, 3, 1, 1);
            px(panel, 1, 4, 1, 1);
            px(panel, 5, 4, 1, 1);
            px(panel, 2, 5, 3, 1);
            px(panel, 3, 3, 1, 1);
        }
        StudioIcon::Help => {
            // Clean geometric question mark.
            px(panel, 2, 0, 3, 1);
            px(panel, 1, 1, 1, 1);
            px(panel, 5, 1, 1, 2);
            px(panel, 4, 3, 1, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 3, 6, 1, 1);
        }
        StudioIcon::Clear => {
            // Minimalist clear/trash bin.
            px(panel, 3, 0, 1, 1);
            px(panel, 1, 1, 5, 1);
            hud::stroke_rect_argb(panel, ix + s, iy + 2 * s, 5 * s, 5 * s, s, ink);
            px(panel, 3, 3, 1, 3);
        }
    }
}

impl Inspector {
    /// Draws a compact square/rectangular icon-only toolbar button.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_icon_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        icon: StudioIcon,
        s: u32,
        accent: bool,
        target: HitTarget,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if accent {
            if hovered {
                pal.row_sel_bg
            } else {
                pal.btn_accent_bg
            }
        } else if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if accent || hovered {
            pal.border_accent
        } else {
            pal.border_subtle
        };
        let ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);
        let ix = x + w.saturating_sub(7 * s) / 2;
        let iy = y + h.saturating_sub(7 * s) / 2;
        draw_icon(panel, ix, iy, s, ink, icon);
        self.layout.hits.push((rect, target));
    }

    /// Draws an adaptive icon+label button (shows crisp 7x7 icon on the left
    /// paired with a short label when `label` is `Some`, or degrades cleanly to
    /// an icon-only button when `None`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_icon_label_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        icon: StudioIcon,
        label: Option<&str>,
        s: u32,
        accent: bool,
        target: HitTarget,
    ) {
        let Some(lbl) = label else {
            self.draw_icon_button(panel, ox, oy, x, y, w, h, icon, s, accent, target);
            return;
        };
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if accent {
            if hovered {
                pal.row_sel_bg
            } else {
                pal.btn_accent_bg
            }
        } else if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if accent || hovered {
            pal.border_accent
        } else {
            pal.border_subtle
        };
        let ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.text
        };
        let icon_ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);
        let text_w = lbl.len() as u32 * cell_w * s;
        let gap = 3 * s;
        let content_w = 7 * s + gap + text_w;
        let start_x = x + w.saturating_sub(content_w) / 2;
        let iy = y + h.saturating_sub(7 * s) / 2;
        draw_icon(panel, start_x, iy, s, icon_ink, icon);
        hud::draw_text_argb(panel, lbl, start_x + 7 * s + gap, iy, s, lbl.len(), ink);
        self.layout.hits.push((rect, target));
    }
}
