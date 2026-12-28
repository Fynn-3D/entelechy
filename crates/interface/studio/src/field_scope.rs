//! Live non-image Typed Field visualizer ("Field Scope") for Entelechy Studio.
//!
//! Gives visual eyes to every non-pixel Typed Field in a live graph
//! (`Rows<Float>`, `Rows<Int>`, `Rows<Vec*>`, `Audio`, `Rows<Struct>`,
//! `Grid<Float>`, `Volume<T>`, and reverse-mode `grad` outputs):
//! - **Scalar history sparkline** for 1-element evolving fields (e.g. `loss`),
//! - **Bipolar / multi-lane 1D waveform & bar scope** (`grads`, `params`, `Audio`),
//! - **False-color 2D heatmap & Volume Z-slice MRI** (`Grid<Float>`, `Volume<T>`),
//! - **Live structured table** for `Rows<Struct>` (`adam`, particle buffers).
//!
//! Strictly **zero GPU readbacks (`dl: 0`)** when no non-image node is being
//! previewed, and deduplicated by `Handle` so paused/static scenes never
//! repeat GPU downloads.

use std::sync::Arc;

use entelechy_kernel::{Domain, FieldData, Handle, Scalar, Shape};
use entelechy_session::Session;
use entelechy_stage::{Placement, Play, hud, preview_port_and_kind};

use crate::inspector::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v};
use crate::theme::{InspectorTheme, scale_alpha};

/// Minimum interval (seconds) between live GPU field readbacks while animating.
const LIVE_SCOPE_INTERVAL_S: f64 = 0.10;

/// Safety cap (bytes) so previewing an ultra-large 3D volume cannot stall the bus.
const MAX_SCOPE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum 1D samples retained in a scalar temporal history ring.
const SCALAR_HISTORY_CAP: usize = 96;

/// Maximum horizontal bins rendered for a 1D curve / waveform scope.
const MAX_CURVE_BINS: usize = 160;

/// Maximum 2D heatmap sample resolution `(cols, rows)`.
const MAX_HEATMAP_COLS: usize = 64;
const MAX_HEATMAP_ROWS: usize = 40;

/// Maximum visible rows / columns captured for `Rows<Struct>` tables.
const MAX_TABLE_ROWS: usize = 8;
const MAX_TABLE_COLS: usize = 5;

/// Clickable button hit target inside the floating canvas Field Scope card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldScopeHit {
    /// Close non-image preview and return to final scene output (`dl: 0`).
    Close,
    /// Step `Volume<T>` Z-slice backward (`z - 1`).
    SlicePrev,
    /// Step `Volume<T>` Z-slice forward (`z + 1`).
    SliceNext,
    /// Click inside the floating Field Scope glass card (consumed without leaking to scene).
    Body,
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
        self.w > 0
            && self.h > 0
            && px >= self.x as f64
            && py >= self.y as f64
            && px < (self.x.saturating_add(self.w)) as f64
            && py < (self.y.saturating_add(self.h)) as f64
    }
}

/// Visual payload decoded from one non-image Typed Field sample.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldScopeKind {
    /// Single-element evolving numeric field (e.g. `loss`) with temporal history.
    ScalarHistory {
        /// Latest scalar value.
        latest: f64,
        /// Chronological ring of up to 96 recent values.
        history: Vec<f32>,
        /// Minimum finite value across the history ring.
        min: f64,
        /// Maximum finite value across the history ring.
        max: f64,
        /// Count of non-finite values observed in this sample.
        non_finite: usize,
    },
    /// 1D numeric / vector / audio array (`Rows<Float|Int|Vec*>`).
    Curve1D {
        /// Lane labels (`["v"]`, `["x", "y"]`, etc.).
        lanes: Vec<String>,
        /// Downsampled per-lane series (each length `<= MAX_CURVE_BINS`).
        series: Vec<Vec<f32>>,
        /// Total element count in the underlying Typed Field.
        total_count: usize,
        /// Global finite minimum across sampled lanes.
        min: f64,
        /// Global finite maximum across sampled lanes.
        max: f64,
        /// Arithmetic mean across lane 0.
        mean: f64,
        /// Root-mean-square magnitude across lane 0.
        rms: f64,
        /// Count of non-finite scalars detected.
        non_finite: usize,
        /// Whether values span both negative and positive sides of zero.
        bipolar: bool,
    },
    /// 2D non-pixel `Grid<T>` or 2D Z-slice of a 3D `Volume<T>`.
    Heatmap2D {
        /// Full field width.
        width: u32,
        /// Full field height.
        height: u32,
        /// Active Z slice index (`0` for 2D grids).
        slice_z: u32,
        /// Full field depth (`1` for 2D grids).
        depth: u32,
        /// Sampled heatmap columns (`<= MAX_HEATMAP_COLS`).
        cols: usize,
        /// Sampled heatmap rows (`<= MAX_HEATMAP_ROWS`).
        rows: usize,
        /// Row-major sampled scalar / magnitude values (`NaN` preserved).
        cells: Vec<f32>,
        /// Minimum finite sampled value.
        min: f64,
        /// Maximum finite sampled value.
        max: f64,
        /// Arithmetic mean of finite sampled values.
        mean: f64,
        /// Count of non-finite sampled cells.
        non_finite: usize,
        /// Channel label (`"f"`, `"|v|"`, or struct field name).
        lane_label: String,
    },
    /// Structured row table (`Rows<Struct>` or mixed-type records).
    TableRows {
        /// Column headers (struct field names when available, else `f0..fN`).
        headers: Vec<String>,
        /// Formatted row strings (`rows.len() <= MAX_TABLE_ROWS`).
        rows: Vec<Vec<String>>,
        /// Total rows in the underlying Field.
        total_rows: usize,
        /// Total logical fields per element.
        total_cols: usize,
        /// Count of non-finite values detected in previewed rows.
        non_finite: usize,
    },
    /// Field exceeded [`MAX_SCOPE_BYTES`] so only metadata is displayed.
    TooLarge {
        /// Estimated storage footprint in bytes.
        bytes: usize,
    },
}

/// Complete immutable snapshot of one sampled non-image Typed Field.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldScopeSnapshot {
    /// Previewed graph node id.
    pub node: String,
    /// Previewed output port name.
    pub port: String,
    /// Compact domain summary (`"18"`, `"64x64"`, `"32x32x32"`).
    pub domain_label: String,
    /// Compact schema summary (`"Float"`, `"Vec3"`, `"4f"`, ...).
    pub schema_label: String,
    /// Decoded visual payload.
    pub kind: FieldScopeKind,
}

impl FieldScopeSnapshot {
    /// Short badge classifying the active scope visualization mode.
    pub fn kind_tag(&self) -> &'static str {
        match &self.kind {
            FieldScopeKind::ScalarHistory { .. } => "curve",
            FieldScopeKind::Curve1D { .. } => "wave",
            FieldScopeKind::Heatmap2D { depth, .. } if *depth > 1 => "3d slice",
            FieldScopeKind::Heatmap2D { .. } => "heatmap",
            FieldScopeKind::TableRows { .. } => "table",
            FieldScopeKind::TooLarge { .. } => "large",
        }
    }

    /// Returns `(slice_z, depth)` when inspecting a 3D `Volume<T>`.
    pub fn volume_slice(&self) -> Option<(u32, u32)> {
        match &self.kind {
            FieldScopeKind::Heatmap2D { slice_z, depth, .. } if *depth > 1 => {
                Some((*slice_z, *depth))
            }
            _ => None,
        }
    }
}

/// Live non-image Typed Field Scope state owned by [`crate::host::StudioHost`].
#[derive(Clone, Debug, Default)]
pub struct FieldScope {
    /// Latest decoded snapshot for the active non-image preview node, if any.
    pub snapshot: Option<Arc<FieldScopeSnapshot>>,
    /// Explicit Z slice index when inspecting a 3D `Volume<T>` (`None` = middle).
    volume_z: Option<u32>,
    last_node: Option<String>,
    last_handle: Option<Handle>,
    last_slice_z: Option<u32>,
    last_sample_s: Option<f64>,
    scalar_ring: Vec<f32>,
    card_box: HitBox,
    close_box: HitBox,
    z_prev_box: HitBox,
    z_next_box: HitBox,
    rev: u64,
}

impl FieldScope {
    /// Monotonic revision bumped whenever sampled data or visibility changes.
    #[inline]
    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Returns `true` when a non-image Typed Field snapshot is currently active.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.snapshot.is_some()
    }

    /// Clears cached scope state (on scene switch, Studio unmount, or preview clear).
    pub fn reset(&mut self) {
        let had = self.snapshot.is_some() || self.last_node.is_some();
        self.snapshot = None;
        self.volume_z = None;
        self.last_node = None;
        self.last_handle = None;
        self.last_slice_z = None;
        self.last_sample_s = None;
        self.scalar_ring.clear();
        self.card_box = HitBox::default();
        self.close_box = HitBox::default();
        self.z_prev_box = HitBox::default();
        self.z_next_box = HitBox::default();
        if had {
            self.rev = self.rev.wrapping_add(1);
        }
    }

    /// Steps the active `Volume<T>` Z-slice by `delta` (`-1` or `+1`), forcing an
    /// immediate resample on the next tick.
    pub fn step_volume_slice(&mut self, delta: i32) -> bool {
        let Some((cur_z, depth)) = self.snapshot.as_ref().and_then(|s| s.volume_slice()) else {
            return false;
        };
        if depth <= 1 {
            return false;
        }
        let next = (cur_z as i64 + i64::from(delta)).clamp(0, (depth - 1) as i64) as u32;
        if next == cur_z {
            return false;
        }
        self.volume_z = Some(next);
        self.last_handle = None;
        self.rev = self.rev.wrapping_add(1);
        true
    }

    /// Clears floating canvas hitboxes whenever the canvas card is hidden
    /// (e.g. while `DEBUG` shows the inline card or Studio is maximized).
    pub fn clear_canvas_hits(&mut self) {
        self.card_box = HitBox::default();
        self.close_box = HitBox::default();
        self.z_prev_box = HitBox::default();
        self.z_next_box = HitBox::default();
    }

    /// Hit-tests `(wx, wy)` against the floating canvas Field Scope controls.
    pub fn hit_test(&self, wx: f64, wy: f64) -> Option<FieldScopeHit> {
        self.snapshot.as_ref()?;
        if self.close_box.contains(wx, wy) {
            return Some(FieldScopeHit::Close);
        }
        if self.z_prev_box.contains(wx, wy) {
            return Some(FieldScopeHit::SlicePrev);
        }
        if self.z_next_box.contains(wx, wy) {
            return Some(FieldScopeHit::SliceNext);
        }
        if self.card_box.contains(wx, wy) {
            return Some(FieldScopeHit::Body);
        }
        None
    }

    /// Samples the currently previewed non-image Typed Field when active and due.
    ///
    /// Strictly **zero GPU readbacks (`dl: 0`)** when `play.preview_node()` is
    /// `None` or points to a standard 2D `Image` output.
    pub fn sample_if_due(&mut self, session: &mut Session, play: &Play, now_s: f64) -> bool {
        let Some(node_id) = play.preview_node().cloned() else {
            if self.snapshot.is_some() || self.last_node.is_some() {
                self.reset();
                return true;
            }
            return false;
        };
        let (port, _) = preview_port_and_kind(session, &node_id);
        let Some(handle) = session.cached(&node_id, &port) else {
            if self.snapshot.is_some() || self.last_node.is_some() {
                self.reset();
                return true;
            }
            return false;
        };
        // Normal 2D RGBA `Image` outputs are already presented on the viewport;
        // never materialize or download them here.
        if session.is_picture(handle) {
            if self.snapshot.is_some() {
                self.reset();
                return true;
            }
            return false;
        }

        let node_str = node_id.to_string();
        let node_changed = self.last_node.as_deref() != Some(node_str.as_str());
        if node_changed {
            self.scalar_ring.clear();
            self.volume_z = None;
            self.last_handle = None;
            self.last_slice_z = None;
            self.last_sample_s = None;
        }

        // Query metadata without GPU materialization first.
        let (domain, schema) = {
            let host = session.runtime().host();
            let (Ok(domain), Ok(schema)) = (host.domain(handle), host.schema(handle)) else {
                return false;
            };
            (domain, schema.clone())
        };
        let depth = domain.depth().max(1);
        let target_z = if depth > 1 {
            self.volume_z.unwrap_or(depth / 2).min(depth - 1)
        } else {
            0
        };

        if !node_changed && self.last_handle == Some(handle) && self.last_slice_z == Some(target_z)
        {
            return false;
        }
        if !node_changed
            && self.last_handle.is_some()
            && self
                .last_sample_s
                .is_some_and(|prev| (now_s - prev).abs() < LIVE_SCOPE_INTERVAL_S)
        {
            return false;
        }

        let domain_label = format_domain(domain);
        let schema_label = format_schema(&schema);
        let est_bytes = domain.count().saturating_mul(schema.element_bytes());
        if est_bytes > MAX_SCOPE_BYTES {
            self.last_node = Some(node_str.clone());
            self.last_handle = Some(handle);
            self.last_slice_z = Some(target_z);
            self.last_sample_s = Some(now_s);
            let next = FieldScopeSnapshot {
                node: node_str,
                port,
                domain_label,
                schema_label,
                kind: FieldScopeKind::TooLarge { bytes: est_bytes },
            };
            if self.snapshot.as_deref() != Some(&next) {
                self.snapshot = Some(Arc::new(next));
                self.rev = self.rev.wrapping_add(1);
                return true;
            }
            return false;
        }

        #[cfg(feature = "documents")]
        let field_names = session.element_names(&node_id, &port).ok();
        #[cfg(not(feature = "documents"))]
        let field_names: Option<Vec<String>> = None;

        let Ok(data) = session.field(handle) else {
            return false;
        };
        let kind = decode_field_scope(
            data,
            field_names.as_deref(),
            target_z,
            &mut self.scalar_ring,
        );
        let schema_label = match &kind {
            FieldScopeKind::TableRows { total_cols, .. } => format!("struct({total_cols})"),
            _ => schema_label,
        };
        self.last_node = Some(node_str.clone());
        self.last_handle = Some(handle);
        self.last_slice_z = Some(target_z);
        self.last_sample_s = Some(now_s);
        let next = FieldScopeSnapshot {
            node: node_str,
            port,
            domain_label,
            schema_label,
            kind,
        };
        if self.snapshot.as_deref() != Some(&next) {
            self.snapshot = Some(Arc::new(next));
            self.rev = self.rev.wrapping_add(1);
            return true;
        }
        false
    }

    /// Renders a frosted floating Field Scope card in the top-right corner of
    /// `vp` whenever a non-image Typed Field node is actively previewed.
    pub fn draw_canvas_overlay(
        &mut self,
        panel: &mut hud::Panel,
        vp: Placement,
        scale: u32,
        theme: InspectorTheme,
    ) {
        let Some(snap) = self.snapshot.as_ref().map(Arc::clone) else {
            self.clear_canvas_hits();
            return;
        };
        if vp.width < 120 || vp.height < 80 {
            self.clear_canvas_hits();
            return;
        }
        let s = scale.max(1);
        let pal = theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let margin = 10 * s;
        let card_w = (264 * s).min(vp.width.saturating_sub(margin * 2));
        let card_h = match &snap.kind {
            FieldScopeKind::Heatmap2D { .. } => 148 * s,
            FieldScopeKind::TableRows { rows, .. } => (44 + rows.len().clamp(2, 6) as u32 * 10) * s,
            FieldScopeKind::TooLarge { .. } => 42 * s,
            _ => 98 * s,
        }
        .min(vp.height.saturating_sub(margin * 2));
        if card_w < 100 * s || card_h < 36 * s {
            self.clear_canvas_hits();
            return;
        }

        let x = vp.x + vp.width.saturating_sub(card_w + margin);
        let y = vp.y + margin;
        self.card_box = HitBox {
            x,
            y,
            w: card_w,
            h: card_h,
        };

        // Frosted dark glass card with top accent whisper.
        blend_rect_argb(
            panel,
            x,
            y,
            card_w,
            card_h,
            scale_alpha(pal.glass_bg, 18, 20),
        );
        hud::stroke_rect_argb(
            panel,
            x,
            y,
            card_w,
            card_h,
            1,
            scale_alpha(pal.border_subtle, 3, 5),
        );
        draw_tapered_h(
            panel,
            x + 2 * s,
            y,
            card_w.saturating_sub(4 * s),
            s,
            pal.accent,
        );

        // Header bar: `node.port · domain · schema` + optional `[<] z [>]` + `[x]`
        let hdr_y = y + 4 * s;
        let btn_h = 10 * s;
        let close_w = 11 * s;
        let close_x = x + card_w.saturating_sub(close_w + 4 * s);
        blend_rect_argb(
            panel,
            close_x,
            hdr_y,
            close_w,
            btn_h,
            scale_alpha(pal.btn_bg, 3, 5),
        );
        hud::draw_text_argb(
            panel,
            "x",
            close_x + (close_w.saturating_sub(char_w)) / 2,
            hdr_y + s,
            s,
            1,
            pal.ivory,
        );
        self.close_box = HitBox {
            x: close_x,
            y: hdr_y,
            w: close_w,
            h: btn_h,
        };

        let mut right_edge = close_x.saturating_sub(3 * s);
        if let Some((z, depth)) = snap.volume_slice() {
            let step_w = 11 * s;
            let next_x = right_edge.saturating_sub(step_w);
            blend_rect_argb(
                panel,
                next_x,
                hdr_y,
                step_w,
                btn_h,
                scale_alpha(pal.btn_bg, 3, 5),
            );
            hud::draw_text_argb(
                panel,
                ">",
                next_x + (step_w.saturating_sub(char_w)) / 2,
                hdr_y + s,
                s,
                1,
                pal.ivory,
            );
            self.z_next_box = HitBox {
                x: next_x,
                y: hdr_y,
                w: step_w,
                h: btn_h,
            };

            let z_lbl = format!("z{z}/{depth}");
            let z_w = z_lbl.len() as u32 * char_w + 4 * s;
            let z_x = next_x.saturating_sub(z_w);
            hud::draw_text_argb(
                panel,
                &z_lbl,
                z_x + 2 * s,
                hdr_y + s,
                s,
                z_lbl.len(),
                pal.accent,
            );

            let prev_x = z_x.saturating_sub(step_w);
            blend_rect_argb(
                panel,
                prev_x,
                hdr_y,
                step_w,
                btn_h,
                scale_alpha(pal.btn_bg, 3, 5),
            );
            hud::draw_text_argb(
                panel,
                "<",
                prev_x + (step_w.saturating_sub(char_w)) / 2,
                hdr_y + s,
                s,
                1,
                pal.ivory,
            );
            self.z_prev_box = HitBox {
                x: prev_x,
                y: hdr_y,
                w: step_w,
                h: btn_h,
            };
            right_edge = prev_x.saturating_sub(4 * s);
        } else {
            self.z_prev_box = HitBox::default();
            self.z_next_box = HitBox::default();
        }

        let title = format!(
            "{} · {} {}",
            snap.node, snap.domain_label, snap.schema_label
        );
        let title_x = x + 6 * s;
        let title_cols = (right_edge.saturating_sub(title_x) / char_w).max(4) as usize;
        hud::draw_text_argb(panel, &title, title_x, hdr_y + s, s, title_cols, pal.accent);

        let body_y = hdr_y + btn_h + 3 * s;
        let body_h = card_h.saturating_sub(body_y.saturating_sub(y) + 4 * s);
        draw_scope_body(
            panel,
            &snap,
            x + 6 * s,
            body_y,
            card_w.saturating_sub(12 * s),
            body_h,
            s,
            theme,
        );
    }
}

/// Renders the visualization body of `snap` into `[x, y, w, h]` on `panel`.
/// Shared verbatim between the floating canvas card and the Inspector `DEBUG` tab.
#[allow(clippy::too_many_arguments)]
pub fn draw_scope_body(
    panel: &mut hud::Panel,
    snap: &FieldScopeSnapshot,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    scale: u32,
    theme: InspectorTheme,
) {
    if w < 24 || h < 14 {
        return;
    }
    let s = scale.max(1);
    let pal = theme.palette();
    let (cell_w, _) = hud::glyph_cell();
    let char_w = cell_w * s;
    let cols = (w / char_w).max(6) as usize;

    match &snap.kind {
        FieldScopeKind::ScalarHistory {
            latest,
            history,
            min,
            max,
            non_finite,
        } => {
            let warn = if *non_finite > 0 { " NaN!" } else { "" };
            let hdr = format!(
                "val {} · min {} · max {}{warn}",
                fmt_num(*latest),
                fmt_num(*min),
                fmt_num(*max)
            );
            hud::draw_text_argb(
                panel,
                &hdr,
                x,
                y,
                s,
                cols,
                if *non_finite > 0 { pal.err } else { pal.ivory },
            );
            let plot_y = y + 10 * s;
            let plot_h = h.saturating_sub(11 * s);
            if plot_h < 6 * s {
                return;
            }
            blend_rect_argb(panel, x, plot_y, w, plot_h, scale_alpha(pal.card_bg, 2, 5));
            draw_1d_series(
                panel,
                x + 2 * s,
                plot_y + 2 * s,
                w.saturating_sub(4 * s),
                plot_h.saturating_sub(4 * s),
                &[history.as_slice()],
                *min,
                *max,
                *min < 0.0 && *max > 0.0,
                true,
                s,
                &[pal.accent],
                pal.muted,
            );
        }
        FieldScopeKind::Curve1D {
            lanes,
            series,
            total_count,
            min,
            max,
            mean,
            rms,
            non_finite,
            bipolar,
        } => {
            let warn = if *non_finite > 0 {
                format!(" NaN:{non_finite}")
            } else {
                String::new()
            };
            let hdr = format!(
                "[{total_count}] {}..{} · avg {} · rms {}{warn}",
                fmt_num(*min),
                fmt_num(*max),
                fmt_num(*mean),
                fmt_num(*rms)
            );
            hud::draw_text_argb(
                panel,
                &hdr,
                x,
                y,
                s,
                cols,
                if *non_finite > 0 { pal.err } else { pal.ivory },
            );
            let lane_bar_h = if lanes.len() > 1 && h >= 42 * s {
                9 * s
            } else {
                0
            };
            let lane_cols = [pal.accent, pal.secondary, pal.ok, pal.node_output];
            if lane_bar_h > 0 {
                let mut lx = x;
                for (idx, lname) in lanes.iter().enumerate() {
                    let c = lane_cols[idx % lane_cols.len()];
                    hud::fill_rect_argb(panel, lx, y + 11 * s, 4 * s, 4 * s, c);
                    hud::draw_text_argb(panel, lname, lx + 6 * s, y + 9 * s, s, lname.len(), c);
                    lx += (lname.len() as u32 * char_w) + 12 * s;
                    if lx >= x + w {
                        break;
                    }
                }
            }
            let plot_y = y + 10 * s + lane_bar_h;
            let plot_h = h.saturating_sub(11 * s + lane_bar_h);
            if plot_h < 6 * s {
                return;
            }
            blend_rect_argb(panel, x, plot_y, w, plot_h, scale_alpha(pal.card_bg, 2, 5));
            let mut slices: [&[f32]; 4] = [&[]; 4];
            let slice_n = series.len().min(4);
            for (dst, src) in slices.iter_mut().zip(series.iter()).take(slice_n) {
                *dst = src.as_slice();
            }
            draw_1d_series(
                panel,
                x + 2 * s,
                plot_y + 2 * s,
                w.saturating_sub(4 * s),
                plot_h.saturating_sub(4 * s),
                &slices[..slice_n],
                *min,
                *max,
                *bipolar,
                slice_n == 1 && *total_count > 32,
                s,
                &lane_cols,
                pal.muted,
            );
        }
        FieldScopeKind::Heatmap2D {
            cols: hcols,
            rows: hrows,
            cells,
            min,
            max,
            mean,
            non_finite,
            lane_label,
            ..
        } => {
            let warn = if *non_finite > 0 {
                format!(" NaN:{non_finite}")
            } else {
                String::new()
            };
            let hdr = format!(
                "{lane_label} {}..{} · avg {}{warn}",
                fmt_num(*min),
                fmt_num(*max),
                fmt_num(*mean)
            );
            hud::draw_text_argb(
                panel,
                &hdr,
                x,
                y,
                s,
                cols,
                if *non_finite > 0 { pal.err } else { pal.ivory },
            );
            let legend_h = 8 * s;
            let map_y = y + 10 * s;
            let map_h = h.saturating_sub(12 * s + legend_h);
            if map_h < 8 * s || *hcols == 0 || *hrows == 0 || cells.is_empty() {
                return;
            }
            // Fit heatmap aspect ratio cleanly inside [w, map_h].
            let src_ar = *hcols as f32 / *hrows as f32;
            let dst_ar = w as f32 / map_h as f32;
            let (draw_w, draw_h) = if src_ar >= dst_ar {
                (w, ((w as f32 / src_ar).round() as u32).clamp(4, map_h))
            } else {
                (((map_h as f32 * src_ar).round() as u32).clamp(4, w), map_h)
            };
            let draw_x = x + (w.saturating_sub(draw_w)) / 2;
            let draw_y = map_y + (map_h.saturating_sub(draw_h)) / 2;
            let span = (*max - *min).abs();
            let inv_span = if span > 1e-12 { 1.0 / span } else { 0.0 };
            for py in 0..draw_h {
                let sy = ((py as usize * *hrows) / draw_h as usize).min(*hrows - 1);
                let py_abs = draw_y + py;
                if py_abs >= panel.height {
                    break;
                }
                let dst_row = py_abs as usize * panel.width as usize;
                let src_row = sy * *hcols;
                for px in 0..draw_w {
                    let px_abs = draw_x + px;
                    if px_abs >= panel.width {
                        break;
                    }
                    let sx = ((px as usize * *hcols) / draw_w as usize).min(*hcols - 1);
                    let v = cells.get(src_row + sx).copied().unwrap_or(0.0);
                    let argb = if !v.is_finite() {
                        0xF0FF_2A85 // Hot magenta for NaN/Inf
                    } else {
                        let t = if inv_span > 0.0 {
                            ((f64::from(v) - *min) * inv_span).clamp(0.0, 1.0) as f32
                        } else {
                            0.5
                        };
                        viridis_argb(t, 0xEC)
                    };
                    panel.pixels[dst_row + px_abs as usize] = argb;
                }
            }
            hud::stroke_rect_argb(
                panel,
                draw_x,
                draw_y,
                draw_w,
                draw_h,
                1,
                scale_alpha(pal.ivory, 1, 4),
            );

            // Mini Viridis gradient scale bar beneath the heatmap.
            let leg_y = map_y + map_h + 2 * s;
            let min_s = fmt_num(*min);
            let max_s = fmt_num(*max);
            hud::draw_text_argb(panel, &min_s, x, leg_y, s, min_s.len(), pal.muted);
            let max_w = max_s.len() as u32 * char_w;
            let max_x = x + w.saturating_sub(max_w);
            hud::draw_text_argb(panel, &max_s, max_x, leg_y, s, max_s.len(), pal.muted);
            let bar_x = x + min_s.len() as u32 * char_w + 4 * s;
            let bar_w = max_x.saturating_sub(bar_x + 4 * s);
            if bar_w >= 12 * s {
                let bar_h = (4 * s).max(2);
                let bar_y = leg_y + 2 * s;
                for bx in 0..bar_w {
                    let t = bx as f32 / (bar_w.saturating_sub(1).max(1) as f32);
                    let col = viridis_argb(t, 0xE8);
                    hud::fill_rect_argb(panel, bar_x + bx, bar_y, 1, bar_h, col);
                }
            }
        }
        FieldScopeKind::TableRows {
            headers,
            rows,
            total_rows,
            total_cols,
            non_finite,
        } => {
            let col_count = headers.len().max(1);
            let idx_w = 18 * s;
            let cell_area = w.saturating_sub(idx_w);
            let col_w = (cell_area / col_count as u32).max(24 * s);
            let col_chars = (col_w.saturating_sub(3 * s) / char_w).max(3) as usize;

            // Header row
            blend_rect_argb(panel, x, y, w, 10 * s, scale_alpha(pal.header_bg, 3, 5));
            hud::draw_text_argb(panel, "#", x + 2 * s, y + s, s, 2, pal.muted);
            for (ci, hname) in headers.iter().enumerate() {
                let cx = x + idx_w + ci as u32 * col_w;
                if cx >= x + w {
                    break;
                }
                hud::draw_text_argb(panel, hname, cx, y + s, s, col_chars, pal.accent);
            }
            let row_h = 10 * s;
            let mut ry = y + 11 * s;
            let foot_reserve = if h >= 32 * s { 10 * s } else { 0 };
            let bottom = y + h.saturating_sub(foot_reserve);
            let mut shown_rows = 0usize;
            for (ri, row) in rows.iter().enumerate() {
                if ry + row_h > bottom {
                    break;
                }
                shown_rows += 1;
                if ri % 2 == 1 {
                    blend_rect_argb(panel, x, ry, w, row_h, scale_alpha(pal.card_bg, 1, 4));
                }
                let r_idx = format!("{ri}");
                hud::draw_text_argb(panel, &r_idx, x + 2 * s, ry + s, s, 3, pal.muted);
                for (ci, cell) in row.iter().enumerate() {
                    let cx = x + idx_w + ci as u32 * col_w;
                    if cx >= x + w {
                        break;
                    }
                    let bad = cell.contains("NaN") || cell.contains("inf");
                    hud::draw_text_argb(
                        panel,
                        cell,
                        cx,
                        ry + s,
                        s,
                        col_chars,
                        if bad { pal.err } else { pal.ivory },
                    );
                }
                ry += row_h;
            }
            if foot_reserve > 0 {
                let extra_cols = if *total_cols > headers.len() {
                    format!(" · +{}f", total_cols - headers.len())
                } else {
                    String::new()
                };
                let warn = if *non_finite > 0 {
                    format!(" · NaN:{non_finite}")
                } else {
                    String::new()
                };
                let foot = format!("showing {shown_rows}/{total_rows} rows{extra_cols}{warn}");
                hud::draw_text_argb(
                    panel,
                    &foot,
                    x + 2 * s,
                    y + h.saturating_sub(9 * s),
                    s,
                    cols,
                    if *non_finite > 0 { pal.err } else { pal.muted },
                );
            }
        }
        FieldScopeKind::TooLarge { bytes } => {
            let mb = *bytes as f64 / (1024.0 * 1024.0);
            let msg = format!("{mb:.1} MiB — exceeds live scope budget (16 MiB)");
            hud::draw_text_argb(panel, &msg, x, y + 4 * s, s, cols, pal.muted);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_1d_series(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    series: &[&[f32]],
    min: f64,
    max: f64,
    bipolar: bool,
    filled_area: bool,
    s: u32,
    colors: &[u32],
    grid_col: u32,
) {
    if w < 4 || h < 4 || series.is_empty() {
        return;
    }
    let (lo, hi) = if (max - min).abs() < 1e-12 {
        (min - 1.0, max + 1.0)
    } else if bipolar {
        let m = min.abs().max(max.abs());
        (-m, m)
    } else {
        (min, max)
    };
    let span = hi - lo;
    let inv = if span.is_finite() && span.abs() > 1e-18 {
        1.0 / span
    } else {
        0.0
    };
    let val_to_y = |v: f64| -> u32 {
        let t = if inv > 0.0 {
            ((v - lo) * inv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        y + h.saturating_sub(1) - ((t * (h.saturating_sub(1)) as f64).round() as u32)
    };

    // Zero baseline hairline when bipolar (signed gradients / audio waveforms).
    let zero_y = if lo < 0.0 && hi > 0.0 {
        let zy = val_to_y(0.0);
        draw_tapered_h(panel, x, zy, w, 1, scale_alpha(grid_col, 2, 5));
        Some(zy)
    } else {
        None
    };

    for (lane_idx, samples) in series.iter().enumerate() {
        let n = samples.len();
        if n == 0 {
            continue;
        }
        let col = colors[lane_idx % colors.len()];
        let fill_col = scale_alpha(col, 4, 11);
        let crest_col = scale_alpha(col, 9, 10);

        if series.len() == 1 && n <= 32 {
            // Discrete stems/bars for small parameter/gradient vectors (`params[18]`, `grads[18]`).
            let step = w as f32 / n as f32;
            let bar_w = (step * 0.72).floor().max(1.0) as u32;
            let base_y = zero_y.unwrap_or(y + h.saturating_sub(1));
            for (i, &v) in samples.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let bx = x + ((i as f32 + 0.14) * step).floor() as u32;
                if bx >= x + w {
                    break;
                }
                let bw = bar_w.min(x + w - bx);
                let py = val_to_y(f64::from(v));
                let top = py.min(base_y);
                let bot = py.max(base_y);
                let bh = bot.saturating_sub(top).max(1);
                blend_rect_argb(panel, bx, top, bw, bh, fill_col);
                blend_rect_argb(panel, bx, py, bw, s.min(bh).max(1), crest_col);
            }
        } else {
            // Continuous oscilloscope trace / filled waveform.
            let base_y = zero_y.unwrap_or(y + h.saturating_sub(1));
            let mut prev_pt: Option<(u32, u32)> = None;
            for (i, &v) in samples.iter().enumerate() {
                if !v.is_finite() {
                    prev_pt = None;
                    continue;
                }
                let px = if n == 1 {
                    x + w / 2
                } else {
                    x + ((i as u64 * (w.saturating_sub(1)) as u64) / (n - 1) as u64) as u32
                };
                let py = val_to_y(f64::from(v));
                if filled_area {
                    let top = py.min(base_y);
                    let bot = py.max(base_y);
                    let col_w = ((w as f32 / n as f32).ceil() as u32).max(1).min(x + w - px);
                    blend_rect_argb(
                        panel,
                        px,
                        top,
                        col_w,
                        bot.saturating_sub(top).max(1),
                        fill_col,
                    );
                }
                if let Some((x0, y0)) = prev_pt {
                    draw_segment(panel, x0, y0, px, py, crest_col);
                } else {
                    blend_rect_argb(panel, px, py, s.max(1), s.max(1), crest_col);
                }
                prev_pt = Some((px, py));
            }
        }
    }
}

fn draw_segment(panel: &mut hud::Panel, x0: u32, y0: u32, x1: u32, y1: u32, argb: u32) {
    let dx = (x1 as i32 - x0 as i32).abs();
    let dy = (y1 as i32 - y0 as i32).abs();
    let steps = dx.max(dy).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let px = (x0 as f32 + (x1 as f32 - x0 as f32) * t).round() as u32;
        let py = (y0 as f32 + (y1 as f32 - y0 as f32) * t).round() as u32;
        if px < panel.width && py < panel.height {
            blend_rect_argb(panel, px, py, 1, 1, argb);
        }
    }
}

/// Decodes one logical scalar component `logical_idx` from element `elem`.
#[derive(Clone, Copy)]
struct LogicalScalar {
    word_offset: usize,
    kind: Scalar,
}

fn logical_scalars(data: &FieldData) -> Vec<LogicalScalar> {
    let scalars = data.schema().scalars();
    let mut out = Vec::new();
    let mut k = 0;
    while k < scalars.len() {
        let kind = scalars[k];
        out.push(LogicalScalar {
            word_offset: k,
            kind,
        });
        k += kind.words();
    }
    out
}

#[inline]
fn read_logical_f64(data: &FieldData, elem: usize, ls: LogicalScalar) -> f64 {
    let schema = data.schema();
    let storage = data.storage();
    match ls.kind {
        Scalar::Float => f64::from(f32::from_bits(schema.load(storage, elem, ls.word_offset))),
        Scalar::Int => f64::from(schema.load(storage, elem, ls.word_offset) as i32),
        Scalar::Bool => {
            if schema.load(storage, elem, ls.word_offset) != 0 {
                1.0
            } else {
                0.0
            }
        }
        Scalar::Double => {
            let lo = u64::from(schema.load(storage, elem, ls.word_offset));
            let hi = u64::from(schema.load(storage, elem, ls.word_offset + 1));
            f64::from_bits(lo | (hi << 32))
        }
        Scalar::Long => {
            let lo = u64::from(schema.load(storage, elem, ls.word_offset));
            let hi = u64::from(schema.load(storage, elem, ls.word_offset + 1));
            ((lo | (hi << 32)) as i64) as f64
        }
    }
}

fn format_logical_cell(data: &FieldData, elem: usize, ls: LogicalScalar) -> (String, bool) {
    let schema = data.schema();
    let storage = data.storage();
    match ls.kind {
        Scalar::Bool => {
            let b = schema.load(storage, elem, ls.word_offset) != 0;
            (if b { "true" } else { "false" }.to_owned(), true)
        }
        Scalar::Int => (
            format!("{}", schema.load(storage, elem, ls.word_offset) as i32),
            true,
        ),
        Scalar::Long => {
            let lo = u64::from(schema.load(storage, elem, ls.word_offset));
            let hi = u64::from(schema.load(storage, elem, ls.word_offset + 1));
            (format!("{}", (lo | (hi << 32)) as i64), true)
        }
        Scalar::Float | Scalar::Double => {
            let v = read_logical_f64(data, elem, ls);
            (fmt_num(v), v.is_finite())
        }
    }
}

fn decode_field_scope(
    data: &FieldData,
    field_names: Option<&[String]>,
    slice_z: u32,
    scalar_ring: &mut Vec<f32>,
) -> FieldScopeKind {
    let domain = data.domain();
    let logical = logical_scalars(data);
    if logical.is_empty() || domain.is_empty() {
        return FieldScopeKind::TableRows {
            headers: Vec::new(),
            rows: Vec::new(),
            total_rows: 0,
            total_cols: 0,
            non_finite: 0,
        };
    }

    // 1. 2D Grid (non-pixel) or 3D Volume -> false-color 2D heatmap slice.
    if matches!(domain.shape(), Shape::Grid | Shape::Volume) {
        let w = domain.width().max(1);
        let h = domain.height().max(1);
        let d = domain.depth().max(1);
        let z = slice_z.min(d - 1);
        let cols = (w as usize).min(MAX_HEATMAP_COLS);
        let rows = (h as usize).min(MAX_HEATMAP_ROWS);
        let use_mag = logical.len() >= 2
            && logical.len() <= 4
            && logical
                .iter()
                .all(|l| matches!(l.kind, Scalar::Float | Scalar::Double));
        let lane_label = if use_mag {
            "|v|".to_owned()
        } else if let Some(first) = field_names
            .and_then(|n| n.first())
            .filter(|s| !s.is_empty())
        {
            first.clone()
        } else {
            "v".to_owned()
        };
        let z_base = z as usize * (w as usize) * (h as usize);
        let mut cells = Vec::with_capacity(cols * rows);
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut finite_n = 0usize;
        let mut non_finite = 0usize;

        for ry in 0..rows {
            let sy = ((ry * h as usize) / rows).min(h as usize - 1);
            let row_base = z_base + sy * w as usize;
            for rx in 0..cols {
                let sx = ((rx * w as usize) / cols).min(w as usize - 1);
                let elem = row_base + sx;
                let v = if use_mag {
                    let mut sq = 0.0f64;
                    let mut ok = true;
                    for &ls in &logical {
                        let c = read_logical_f64(data, elem, ls);
                        if !c.is_finite() {
                            ok = false;
                            break;
                        }
                        sq += c * c;
                    }
                    if ok { sq.sqrt() } else { f64::NAN }
                } else {
                    read_logical_f64(data, elem, logical[0])
                };
                if v.is_finite() {
                    min = min.min(v);
                    max = max.max(v);
                    sum += v;
                    finite_n += 1;
                    cells.push(v as f32);
                } else {
                    non_finite += 1;
                    cells.push(f32::NAN);
                }
            }
        }
        if finite_n == 0 {
            min = 0.0;
            max = 0.0;
        }
        let mean = if finite_n > 0 {
            sum / finite_n as f64
        } else {
            0.0
        };
        return FieldScopeKind::Heatmap2D {
            width: w,
            height: h,
            slice_z: z,
            depth: d,
            cols,
            rows,
            cells,
            min,
            max,
            mean,
            non_finite,
            lane_label,
        };
    }

    // 2. 1D `Rows<T>`
    let count = domain.count();
    let has_struct_names = field_names.is_some_and(|n| {
        n.len() == logical.len()
            && n.iter().any(|s| !s.is_empty())
            && !(logical.len() <= 4
                && n.iter().all(|s| {
                    s.is_empty()
                        || matches!(s.as_str(), "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a")
                }))
    });
    let homogeneous_num = logical.len() <= 4
        && logical
            .iter()
            .all(|l| l.kind == logical[0].kind && l.kind != Scalar::Bool);

    // 2a. Single-element evolving scalar -> temporal convergence sparkline (e.g. `loss`).
    if count == 1 && logical.len() == 1 && logical[0].kind != Scalar::Bool && !has_struct_names {
        let v = read_logical_f64(data, 0, logical[0]);
        let non_finite = usize::from(!v.is_finite());
        if v.is_finite() {
            if scalar_ring.len() >= SCALAR_HISTORY_CAP {
                scalar_ring.remove(0);
            }
            scalar_ring.push(v as f32);
        }
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &s in scalar_ring.iter() {
            if s.is_finite() {
                min = min.min(f64::from(s));
                max = max.max(f64::from(s));
            }
        }
        if !min.is_finite() {
            min = 0.0;
            max = 0.0;
        }
        return FieldScopeKind::ScalarHistory {
            latest: v,
            history: scalar_ring.clone(),
            min,
            max,
            non_finite,
        };
    }

    // 2b. Structured rows (`Rows<Struct>`, >4 lanes, or mixed scalar types) -> live table.
    if has_struct_names || !homogeneous_num {
        let vis_cols = logical.len().min(MAX_TABLE_COLS);
        let vis_rows = count.min(MAX_TABLE_ROWS);
        let headers: Vec<String> = (0..vis_cols)
            .map(|ci| {
                field_names
                    .and_then(|n| n.get(ci))
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("f{ci}"))
            })
            .collect();
        let mut rows = Vec::with_capacity(vis_rows);
        let mut non_finite = 0usize;
        for ri in 0..vis_rows {
            let mut row = Vec::with_capacity(vis_cols);
            for &ls in logical.iter().take(vis_cols) {
                let (cell, ok) = format_logical_cell(data, ri, ls);
                if !ok {
                    non_finite += 1;
                }
                row.push(cell);
            }
            rows.push(row);
        }
        return FieldScopeKind::TableRows {
            headers,
            rows,
            total_rows: count,
            total_cols: logical.len(),
            non_finite,
        };
    }

    // 2c. Homogeneous 1D numeric / vector / audio array -> multi-lane waveform / bar scope.
    let lane_count = logical.len();
    let bins = count.min(MAX_CURVE_BINS);
    let default_names = ["x", "y", "z", "w"];
    let lanes: Vec<String> = (0..lane_count)
        .map(|i| {
            field_names
                .and_then(|n| n.get(i))
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| {
                    if lane_count == 1 {
                        "v".to_owned()
                    } else {
                        default_names[i].to_owned()
                    }
                })
        })
        .collect();
    let mut series: Vec<Vec<f32>> = (0..lane_count).map(|_| Vec::with_capacity(bins)).collect();
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum0 = 0.0f64;
    let mut sq0 = 0.0f64;
    let mut finite0 = 0usize;
    let mut non_finite = 0usize;

    for b in 0..bins {
        let elem = if bins == count {
            b
        } else {
            ((b as u64 * count as u64) / bins as u64).min(count as u64 - 1) as usize
        };
        for (li, &ls) in logical.iter().enumerate() {
            let v = read_logical_f64(data, elem, ls);
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
                if li == 0 {
                    sum0 += v;
                    sq0 += v * v;
                    finite0 += 1;
                }
                series[li].push(v as f32);
            } else {
                non_finite += 1;
                series[li].push(f32::NAN);
            }
        }
    }
    if !min.is_finite() {
        min = 0.0;
        max = 0.0;
    }
    let mean = if finite0 > 0 {
        sum0 / finite0 as f64
    } else {
        0.0
    };
    let rms = if finite0 > 0 {
        (sq0 / finite0 as f64).sqrt()
    } else {
        0.0
    };
    let bipolar = min < -1e-9 && max > 1e-9;

    FieldScopeKind::Curve1D {
        lanes,
        series,
        total_count: count,
        min,
        max,
        mean,
        rms,
        non_finite,
        bipolar,
    }
}

fn format_domain(domain: Domain) -> String {
    match domain {
        Domain::Rows(n) => format!("{n}"),
        Domain::Grid(w, h) => format!("{w}x{h}"),
        Domain::Volume(w, h, d) => format!("{w}x{h}x{d}"),
    }
}

fn format_schema(schema: &entelechy_kernel::Schema) -> String {
    let scalars = schema.scalars();
    if scalars.is_empty() {
        return "empty".to_owned();
    }
    let first = scalars[0];
    if scalars.iter().all(|&s| s == first) {
        let count = scalars.len() / first.words();
        return match (first, count) {
            (Scalar::Float, 1) => "Float".to_owned(),
            (Scalar::Float, 2) => "Vec2".to_owned(),
            (Scalar::Float, 3) => "Vec3".to_owned(),
            (Scalar::Float, 4) => "Vec4".to_owned(),
            (Scalar::Int, 1) => "Int".to_owned(),
            (Scalar::Int, 2) => "IVec2".to_owned(),
            (Scalar::Int, 3) => "IVec3".to_owned(),
            (Scalar::Int, 4) => "IVec4".to_owned(),
            (Scalar::Bool, 1) => "Bool".to_owned(),
            (Scalar::Double, 1) => "Double".to_owned(),
            (Scalar::Long, 1) => "Long".to_owned(),
            _ => format!("{count}{first:?}"),
        };
    }
    format!("struct({})", schema)
}

fn fmt_num(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_owned();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() { "+inf" } else { "-inf" }.to_owned();
    }
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if !(1e-3..1e4).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

/// Perceptually smooth 5-stop Viridis/Solar ramp (`0.0` deep indigo -> `1.0` warm ivory).
fn viridis_argb(t: f32, alpha: u8) -> u32 {
    const STOPS: [[f32; 3]; 5] = [
        [20.0, 14.0, 48.0],    // 0.00 deep void indigo
        [48.0, 82.0, 142.0],   // 0.25 royal slate blue
        [34.0, 162.0, 148.0],  // 0.50 bright viridis teal
        [182.0, 212.0, 62.0],  // 0.75 luminous chartreuse
        [254.0, 232.0, 128.0], // 1.00 solar gold ivory
    ];
    let clamped = t.clamp(0.0, 1.0);
    let scaled = clamped * (STOPS.len() - 1) as f32;
    let idx = (scaled.floor() as usize).min(STOPS.len() - 2);
    let frac = scaled - idx as f32;
    let a = STOPS[idx];
    let b = STOPS[idx + 1];
    let r = (a[0] + (b[0] - a[0]) * frac).round().clamp(0.0, 255.0) as u32;
    let g = (a[1] + (b[1] - a[1]) * frac).round().clamp(0.0, 255.0) as u32;
    let bl = (a[2] + (b[2] - a[2]) * frac).round().clamp(0.0, 255.0) as u32;
    (u32::from(alpha) << 24) | (r << 16) | (g << 8) | bl
}

/// Renders a compact inline `DEBUG` card for `snap` with optional Volume slice
/// buttons and a `[close]` button to return to final scene output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_debug_scope_card(
    panel: &mut hud::Panel,
    snap: &FieldScopeSnapshot,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    s: u32,
    theme: InspectorTheme,
) {
    let pal = theme.palette();
    blend_rect_argb(panel, x, y, w, h, scale_alpha(pal.row_sel_bg, 2, 5));
    draw_tapered_v(panel, x, y, 2 * s, h, pal.secondary);
    let body_y = y + 14 * s;
    let body_h = h.saturating_sub(17 * s);
    draw_scope_body(
        panel,
        snap,
        x + 6 * s,
        body_y,
        w.saturating_sub(12 * s),
        body_h,
        s,
        theme,
    );
}
