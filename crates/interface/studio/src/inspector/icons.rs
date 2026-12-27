//! Crisp integer-scaled 7x7 geometric pixel icons for the Studio Inspector.
//!
//! Every icon renders strictly with `hud::fill_rect_argb` / `hud::stroke_rect_argb`
//! on a 7x7 logical grid multiplied by HiDPI `scale`, keeping zero external font
//! or SVG dependencies and staying razor-sharp at both 1x and 2x Retina.

use entelechy_stage::hud;

use crate::graph_canvas::GraphLayoutMode;

use super::render::{blend_rect_argb, draw_tapered_h};
use super::{HitTarget, Inspector, InspectorTab, Rect};

/// Geometric pixel icon rendered across Studio tabs, toolbars, file trees, and status badges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StudioIcon {
    // Primary Studio tabs
    TabCapsule,
    TabGraph,
    TabDebug,
    TabSession,
    // Search & navigation
    Search,
    Close,
    Minus,
    ChevronLeft,
    ChevronRight,
    ChevronDown,
    ChevronUp,
    // Graph layout modes (4 icons)
    LayoutNebula,
    LayoutRing,
    LayoutFlow,
    LayoutSeed,
    // Graph & viewport tools
    Plus,
    Undo,
    Redo,
    Labels,
    Groups,
    Fit,
    Preview,
    Sliders,
    // Capsule document & data-type identities
    Shield,
    DocScene,
    DocKernel,
    DocField,
    DocTable,
    DocReplay,
    DocAsset,
    // Document, telemetry & session actions
    Copy,
    FoldAll,
    UnfoldAll,
    OpenCapsule,
    Reset,
    Promote,
    Bolt,
    Signal,
    Universe,
    Stop,
    Help,
    Clear,
    // Generic creative tool icons (matched semantically from enum / @param annotations)
    ToolBrush,
    ToolEraser,
    ToolLine,
    ToolRect,
    ToolCircle,
    ToolDither,
    ToolShade,
    ToolFill,
    ToolEyedrop,
    ToolMirrorOff,
    ToolMirrorX,
    ToolMirrorY,
    ToolMirrorQuad,
}

impl StudioIcon {
    /// Resolves a semantic tool or mode variant name (e.g. from an `enum` variant
    /// or `@param(icon = "...")`) to a crisp 7x7 geometric pixel icon.
    pub(super) fn for_tool_variant(name: &str) -> Option<Self> {
        let k = name.trim().to_ascii_lowercase();
        match k.as_str() {
            "brush" | "pen" | "paint" | "draw" | "pencil" => Some(Self::ToolBrush),
            "eraser" | "erase" | "rubber" => Some(Self::ToolEraser),
            "line" | "segment" | "stroke" => Some(Self::ToolLine),
            "rect" | "rectangle" | "box" | "square" => Some(Self::ToolRect),
            "circle" | "ellipse" | "oval" | "disc" | "ring" => Some(Self::ToolCircle),
            "dither" | "spray" | "stipple" | "bayer" | "noise" => Some(Self::ToolDither),
            "shade" | "shading" | "tone" | "light" | "dodge" => Some(Self::ToolShade),
            "fill" | "bucket" | "flood" | "pour" => Some(Self::ToolFill),
            "eyedrop" | "eyedropper" | "pick" | "picker" | "sample" => Some(Self::ToolEyedrop),
            "off" | "none" | "single" => Some(Self::ToolMirrorOff),
            "mirrorx" | "mirror_x" | "flipx" | "flip_x" | "horiz" | "horizontal" => {
                Some(Self::ToolMirrorX)
            }
            "mirrory" | "mirror_y" | "flipy" | "flip_y" | "vert" | "vertical" => {
                Some(Self::ToolMirrorY)
            }
            "quad" | "mirrorquad" | "mirror_quad" | "kaleido" | "both" | "4way" => {
                Some(Self::ToolMirrorQuad)
            }
            _ => None,
        }
    }

    /// Maps an `@param(icon = "...")` or action parameter name onto a crisp
    /// 7x7 action/tool icon.
    pub(super) fn for_action_icon(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        match key.as_str() {
            "undo" | "back" | "revert" => Some(Self::Undo),
            "redo" | "forward" => Some(Self::Redo),
            "fit" | "fit_view" | "home" | "center" | "frame" => Some(Self::Fit),
            "reset" | "restart" => Some(Self::Reset),
            "clear" | "trash" | "delete" => Some(Self::Clear),
            "plus" | "add" | "new" => Some(Self::Plus),
            "play" | "step" | "run" => Some(Self::DocReplay),
            "bolt" | "action" | "trigger" | "apply" => Some(Self::Bolt),
            _ => Self::for_tool_variant(&key),
        }
    }

    /// Maps a numeric `@toolbox` tool icon ID (`0..=8`) to `(icon, label)`.
    pub(super) const fn for_tool_kind(kind: i32) -> (Self, &'static str) {
        match kind {
            0 => (Self::ToolBrush, "Brush"),
            1 => (Self::ToolEraser, "Eraser"),
            2 => (Self::ToolLine, "Line"),
            3 => (Self::ToolRect, "Rect"),
            4 => (Self::ToolCircle, "Circle"),
            5 => (Self::ToolDither, "Dither"),
            6 => (Self::ToolShade, "Shade"),
            7 => (Self::ToolFill, "Fill"),
            8 => (Self::ToolEyedrop, "Eyedrop"),
            _ => (Self::Bolt, "Tool"),
        }
    }
}

impl StudioIcon {
    /// Returns the dedicated geometric icon for each top-level Studio tab.
    pub(super) const fn for_tab(tab: InspectorTab) -> Self {
        match tab {
            InspectorTab::Capsule => Self::TabCapsule,
            InspectorTab::Graph => Self::TabGraph,
            InspectorTab::Debug => Self::TabDebug,
            InspectorTab::Session => Self::TabSession,
        }
    }

    /// Returns the dedicated geometric icon for a Node Graph layout mode.
    pub(super) const fn for_layout(mode: GraphLayoutMode) -> Self {
        match mode {
            GraphLayoutMode::Nebula => Self::LayoutNebula,
            GraphLayoutMode::Ring => Self::LayoutRing,
            GraphLayoutMode::Flow => Self::LayoutFlow,
            GraphLayoutMode::Seed => Self::LayoutSeed,
        }
    }

    /// Returns the semantic data-type icon for a Capsule file path.
    pub(super) fn for_capsule_path(rel: &str) -> Self {
        let lower = rel.to_ascii_lowercase();
        if lower == "capsule.manifest" || lower.ends_with(".entc") {
            Self::Shield
        } else if lower.ends_with(".esn") {
            Self::DocScene
        } else if lower.ends_with(".ent") {
            Self::DocKernel
        } else if lower.ends_with(".field") {
            Self::DocField
        } else if lower.ends_with(".csv") || lower.ends_with(".json") || lower.ends_with(".txt") {
            Self::DocTable
        } else if lower.ends_with(".replay") {
            Self::DocReplay
        } else {
            Self::DocAsset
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
        StudioIcon::TabCapsule => {
            // Iconic sealed pill: hollow top half + filled lower half.
            px(panel, 2, 0, 3, 1);
            px(panel, 1, 1, 1, 2);
            px(panel, 5, 1, 1, 2);
            px(panel, 1, 3, 5, 3);
            px(panel, 2, 6, 3, 1);
        }
        StudioIcon::TabGraph => {
            // Three-node connected constellation graph.
            px(panel, 0, 0, 2, 2);
            px(panel, 5, 1, 2, 2);
            px(panel, 1, 5, 2, 2);
            px(panel, 2, 1, 3, 1);
            px(panel, 4, 3, 1, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 2, 5, 1, 1);
            px(panel, 1, 2, 1, 3);
        }
        StudioIcon::TabDebug => {
            // Oscilloscope / profiler pulse waveform.
            px(panel, 0, 4, 2, 1);
            px(panel, 2, 2, 1, 2);
            px(panel, 3, 1, 1, 1);
            px(panel, 4, 2, 1, 4);
            px(panel, 5, 4, 2, 1);
        }
        StudioIcon::TabSession => {
            // Co-creation speech/terminal bubble with two dialogue pips.
            px(panel, 1, 0, 5, 1);
            px(panel, 0, 1, 1, 3);
            px(panel, 6, 1, 1, 3);
            px(panel, 2, 2, 1, 1);
            px(panel, 4, 2, 1, 1);
            px(panel, 1, 4, 2, 1);
            px(panel, 4, 4, 2, 1);
            px(panel, 2, 5, 1, 1);
            px(panel, 1, 6, 1, 1);
        }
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
            // Central diamond star + spiral-arm constellation stars.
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
        StudioIcon::Sliders => {
            // Three horizontal parameter tracks with staggered knobs.
            px(panel, 0, 1, 7, 1);
            px(panel, 2, 0, 1, 3);
            px(panel, 0, 3, 7, 1);
            px(panel, 5, 2, 1, 3);
            px(panel, 0, 5, 7, 1);
            px(panel, 1, 4, 1, 3);
        }
        StudioIcon::Shield => {
            // Post-quantum cryptographic seal shield.
            px(panel, 1, 0, 5, 1);
            px(panel, 0, 1, 1, 3);
            px(panel, 6, 1, 1, 3);
            px(panel, 3, 1, 1, 4);
            px(panel, 2, 2, 3, 1);
            px(panel, 1, 4, 1, 1);
            px(panel, 5, 4, 1, 1);
            px(panel, 2, 5, 1, 1);
            px(panel, 4, 5, 1, 1);
            px(panel, 3, 6, 1, 1);
        }
        StudioIcon::DocScene => {
            // Scene hierarchy graph (.esn).
            px(panel, 2, 0, 3, 2);
            px(panel, 3, 2, 1, 2);
            px(panel, 1, 3, 5, 1);
            px(panel, 1, 4, 1, 1);
            px(panel, 5, 4, 1, 1);
            px(panel, 0, 5, 2, 2);
            px(panel, 5, 5, 2, 2);
        }
        StudioIcon::DocKernel => {
            // Kernel law braces `{·}` (.ent).
            px(panel, 2, 0, 1, 1);
            px(panel, 1, 1, 1, 2);
            px(panel, 0, 3, 1, 1);
            px(panel, 1, 4, 1, 2);
            px(panel, 2, 6, 1, 1);
            px(panel, 4, 0, 1, 1);
            px(panel, 5, 1, 1, 2);
            px(panel, 6, 3, 1, 1);
            px(panel, 5, 4, 1, 2);
            px(panel, 4, 6, 1, 1);
            px(panel, 3, 3, 1, 1);
        }
        StudioIcon::DocField => {
            // Typed Field / Grid 2x2 tensor lattice (.field).
            px(panel, 1, 1, 2, 2);
            px(panel, 4, 1, 2, 2);
            px(panel, 1, 4, 2, 2);
            px(panel, 4, 4, 2, 2);
        }
        StudioIcon::DocTable => {
            // Structured table / rows (.csv, .json, .txt).
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            px(panel, 1, 2, 5, 1);
            px(panel, 1, 4, 5, 1);
            px(panel, 3, 2, 1, 4);
        }
        StudioIcon::DocReplay => {
            // Play triangle (.replay).
            px(panel, 1, 0, 1, 7);
            px(panel, 2, 1, 2, 5);
            px(panel, 4, 2, 2, 3);
            px(panel, 6, 3, 1, 1);
        }
        StudioIcon::DocAsset => {
            // Image / media frame (.png, .wav, Image preview).
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            px(panel, 2, 2, 1, 1);
            px(panel, 3, 3, 1, 2);
            px(panel, 2, 4, 1, 1);
            px(panel, 4, 4, 1, 1);
            px(panel, 1, 5, 5, 1);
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
        StudioIcon::Promote => {
            // Upward promotion arrow onto a scene-level bar.
            px(panel, 3, 0, 1, 5);
            px(panel, 2, 1, 1, 1);
            px(panel, 4, 1, 1, 1);
            px(panel, 1, 2, 1, 1);
            px(panel, 5, 2, 1, 1);
            px(panel, 1, 6, 5, 1);
        }
        StudioIcon::Bolt => {
            // GPU performance hotspot lightning bolt.
            px(panel, 4, 0, 1, 1);
            px(panel, 3, 1, 1, 1);
            px(panel, 2, 2, 1, 1);
            px(panel, 1, 3, 5, 1);
            px(panel, 4, 4, 1, 1);
            px(panel, 3, 5, 1, 1);
            px(panel, 2, 6, 1, 1);
        }
        StudioIcon::Signal => {
            // Live protocol broadcast waves `((·))`.
            px(panel, 3, 3, 1, 1);
            px(panel, 2, 2, 1, 1);
            px(panel, 2, 4, 1, 1);
            px(panel, 4, 2, 1, 1);
            px(panel, 4, 4, 1, 1);
            px(panel, 1, 1, 1, 1);
            px(panel, 0, 2, 1, 3);
            px(panel, 1, 5, 1, 1);
            px(panel, 5, 1, 1, 1);
            px(panel, 6, 2, 1, 3);
            px(panel, 5, 5, 1, 1);
        }
        StudioIcon::Universe => {
            // Multiverse branch fork.
            px(panel, 0, 0, 2, 2);
            px(panel, 5, 0, 2, 2);
            px(panel, 1, 2, 1, 2);
            px(panel, 5, 2, 1, 2);
            px(panel, 2, 3, 3, 1);
            px(panel, 3, 4, 1, 1);
            px(panel, 2, 5, 3, 2);
        }
        StudioIcon::Stop => {
            // Solid interrupt stop square.
            px(panel, 1, 1, 5, 5);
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
        StudioIcon::Plus => {
            // Crisp add-node `+` cross.
            px(panel, 3, 1, 1, 5);
            px(panel, 1, 3, 5, 1);
        }
        StudioIcon::Undo => {
            // Curved left-arrow undo glyph.
            px(panel, 2, 1, 1, 1);
            px(panel, 1, 2, 5, 1);
            px(panel, 2, 3, 1, 1);
            px(panel, 5, 3, 1, 2);
            px(panel, 2, 5, 4, 1);
        }
        StudioIcon::Redo => {
            // Curved right-arrow redo glyph.
            px(panel, 4, 1, 1, 1);
            px(panel, 1, 2, 5, 1);
            px(panel, 4, 3, 1, 1);
            px(panel, 1, 3, 1, 2);
            px(panel, 1, 5, 4, 1);
        }
        StudioIcon::ToolBrush => {
            // Diagonal pixel artist brush (handle top-right, bristles bottom-left).
            px(panel, 5, 0, 2, 2);
            px(panel, 4, 1, 1, 2);
            px(panel, 3, 2, 1, 2);
            px(panel, 1, 4, 2, 2);
            px(panel, 0, 5, 1, 2);
            px(panel, 1, 6, 1, 1);
        }
        StudioIcon::ToolEraser => {
            // Angled block eraser with crisp base line.
            px(panel, 3, 1, 3, 1);
            px(panel, 2, 2, 4, 1);
            px(panel, 1, 3, 4, 1);
            px(panel, 1, 4, 3, 1);
            px(panel, 0, 5, 7, 1);
        }
        StudioIcon::ToolLine => {
            // Crisp diagonal pixel line with endpoint anchors.
            px(panel, 0, 5, 2, 2);
            px(panel, 2, 4, 1, 1);
            px(panel, 3, 3, 1, 1);
            px(panel, 4, 2, 1, 1);
            px(panel, 5, 0, 2, 2);
        }
        StudioIcon::ToolRect => {
            // Crisp hollow 5x5 rectangle frame.
            hud::stroke_rect_argb(panel, ix + s, iy + s, 5 * s, 5 * s, s, ink);
        }
        StudioIcon::ToolCircle => {
            // Crisp 7x7 pixel circle outline.
            px(panel, 2, 0, 3, 1);
            px(panel, 2, 6, 3, 1);
            px(panel, 0, 2, 1, 3);
            px(panel, 6, 2, 1, 3);
            px(panel, 1, 1, 1, 1);
            px(panel, 5, 1, 1, 1);
            px(panel, 1, 5, 1, 1);
            px(panel, 5, 5, 1, 1);
        }
        StudioIcon::ToolDither => {
            // Ordered Bayer checkerboard spray stipple.
            px(panel, 0, 0, 1, 1);
            px(panel, 2, 0, 1, 1);
            px(panel, 4, 0, 1, 1);
            px(panel, 6, 0, 1, 1);
            px(panel, 1, 2, 1, 1);
            px(panel, 3, 2, 1, 1);
            px(panel, 5, 2, 1, 1);
            px(panel, 0, 4, 1, 1);
            px(panel, 2, 4, 1, 1);
            px(panel, 4, 4, 1, 1);
            px(panel, 6, 4, 1, 1);
            px(panel, 1, 6, 1, 1);
            px(panel, 3, 6, 1, 1);
            px(panel, 5, 6, 1, 1);
        }
        StudioIcon::ToolShade => {
            // Half-lit contrast sphere (shading / hue-shift ink).
            px(panel, 2, 0, 3, 1);
            px(panel, 1, 1, 1, 1);
            px(panel, 0, 2, 1, 3);
            px(panel, 1, 5, 1, 1);
            px(panel, 2, 6, 3, 1);
            px(panel, 4, 1, 2, 5);
            px(panel, 6, 2, 1, 3);
        }
        StudioIcon::ToolFill => {
            // Tilted paint bucket pouring a droplet on the right.
            px(panel, 2, 0, 2, 1);
            px(panel, 1, 1, 1, 2);
            px(panel, 0, 3, 5, 1);
            px(panel, 1, 4, 4, 2);
            px(panel, 2, 6, 2, 1);
            px(panel, 6, 4, 1, 2);
        }
        StudioIcon::ToolEyedrop => {
            // Diagonal color pipette dropper.
            px(panel, 5, 0, 2, 2);
            px(panel, 4, 1, 1, 1);
            px(panel, 3, 2, 2, 1);
            px(panel, 2, 3, 2, 1);
            px(panel, 1, 4, 2, 1);
            px(panel, 0, 5, 2, 2);
        }
        StudioIcon::ToolMirrorOff => {
            // Single centered pixel block (no symmetry).
            px(panel, 2, 2, 3, 3);
        }
        StudioIcon::ToolMirrorX => {
            // Vertical symmetry axis with left/right mirrored blocks.
            px(panel, 3, 0, 1, 2);
            px(panel, 3, 3, 1, 1);
            px(panel, 3, 5, 1, 2);
            px(panel, 0, 2, 2, 3);
            px(panel, 5, 2, 2, 3);
        }
        StudioIcon::ToolMirrorY => {
            // Horizontal symmetry axis with top/bottom mirrored blocks.
            px(panel, 0, 3, 2, 1);
            px(panel, 3, 3, 1, 1);
            px(panel, 5, 3, 2, 1);
            px(panel, 2, 0, 3, 2);
            px(panel, 2, 5, 3, 2);
        }
        StudioIcon::ToolMirrorQuad => {
            // Four-way kaleidoscope mirror blocks across center cross.
            px(panel, 0, 0, 2, 2);
            px(panel, 5, 0, 2, 2);
            px(panel, 0, 5, 2, 2);
            px(panel, 5, 5, 2, 2);
            px(panel, 3, 1, 1, 5);
            px(panel, 1, 3, 5, 1);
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
                Some(crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(0.40, 0.82),
                ))
            } else {
                Some(crate::theme::scale_alpha_f32(
                    pal.btn_accent_bg,
                    self.mist_alpha(0.24, 0.56),
                ))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha_f32(
                pal.btn_hover_bg,
                self.mist_alpha(0.32, 0.68),
            ))
        } else {
            None
        };
        let ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if accent {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        }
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
                Some(crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(0.42, 0.82),
                ))
            } else {
                Some(crate::theme::scale_alpha_f32(
                    pal.btn_accent_bg,
                    self.mist_alpha(0.24, 0.58),
                ))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha_f32(
                pal.btn_hover_bg,
                self.mist_alpha(0.34, 0.72),
            ))
        } else {
            let rest_a = self.mist_alpha(0.0, 0.28);
            (rest_a > 0.02).then(|| crate::theme::scale_alpha_f32(pal.btn_bg, rest_a))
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
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if accent {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        } else if hovered {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.border_accent, 1, 2),
            );
        }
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
