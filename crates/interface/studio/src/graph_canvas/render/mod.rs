//! 3-tier pixel-cached rendering pipeline for the 4-mode Node Graph canvas:
//!
//! - **L0 Backdrop Cache**: bilinear quarter-res nebula glow + parallax
//!   starfield (or Flow/Seed dot grid), invariant to hover, selection, preview
//!   flag, AI flash, and GPU timing refreshes.
//! - **L1 Static Graph Cache**: edges (analytical Bezier for hero wires,
//!   zero-`sqrt` Xiaolin-Wu fast lines for dense mega-graphs) + cards/stars,
//!   rebuilt cleanly over L0 via `copy_from_slice`.
//! - **L2 Dynamic Layer (24 Hz)**: living directional dataflow comets, galaxy
//!   core & star breathing twinkles, and topmost Star-LOD tooltip pills.

use entelechy_kernel::clock::{Moment, now as clock_now};
use std::collections::{HashMap, HashSet};

use entelechy_session::Session;
use entelechy_stage::hud;

use crate::theme::InspectorTheme;

use super::edit::{field_types_compatible, port_type_color};
use super::layout::fnv1a_step;
use super::raster::{
    ClipRect, accum_nebula_glow, blend_clipped_rect, blend_pixel, blend_word,
    composite_nebula_backdrop, cubic_intersects_clip, draw_aa_segment, draw_celestial_star,
    draw_cubic_bezier, draw_cubic_pulse, draw_glow_dot, draw_orbital_ring, draw_quad_bezier,
    draw_quad_pulse, draw_radial_glow_step, draw_tapered_h_clipped, draw_tapered_v_clipped,
    fill_clipped_rect, quad_intersects_clip, stroke_clipped_rect,
};
use super::{
    AI_NODE_FLASH, BackdropKey, CachedEdgePulse, CachedStarOrbiter, CachedStarTooltip,
    CachedTwinkle, GraphCanvas, GraphEdgeHit, GraphHit, GraphItem, GraphLayoutMode, GraphNodeKind,
    GraphPortHit, MAX_AMBIENT_PULSES, MAX_AMBIENT_TWINKLES, MIN_EFF_SCALE, MIN_GRAPH_ZOOM,
    PortDirection, PulseCurve, StaticLayerKey,
};

mod static_layer;

impl GraphCanvas {
    /// Renders the interactive 4-mode Node Graph into panel-local viewport `(vx, vy, vw, vh)`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_into(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        preview_node: Option<&str>,
        gpu_timings: &[(String, f64)],
        time_s: f32,
        theme: InspectorTheme,
    ) {
        self.viewport = (vx, vy, vw, vh);
        if vw < 24 * s || vh < 24 * s {
            self.static_cache.local_hits.clear();
            self.invalidate_caches();
            return;
        }
        self.warm_catalog(session);
        self.sync_layout(session);
        self.reconcile_proof_generations(session);

        if self.needs_fit {
            self.fit_to_viewport(vw, vh, s);
            self.cam_glide = None;
            self.needs_fit = false;
        }

        let now = clock_now();
        let mut ai_active_count = 0u64;
        let mut ai_active_sig = 0xcbf2_9ce4_8422_2325u64;
        if let Some(now) = now {
            for (k, at) in &self.ai_kernel_flash {
                if now.since(*at) < AI_NODE_FLASH {
                    ai_active_count += 1;
                    for b in k.bytes() {
                        ai_active_sig = fnv1a_step(ai_active_sig, b);
                    }
                    ai_active_sig = fnv1a_step(ai_active_sig, 0xFF);
                }
            }
        }
        ai_active_sig ^= ai_active_count;

        let show_timings = self.show_labels || self.hovered.is_some();
        let timings_sig = if !show_timings || gpu_timings.is_empty() {
            0
        } else {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (gpu_timings.len() as u64);
            for (n, ms) in gpu_timings {
                for b in n.bytes() {
                    h = fnv1a_step(h, b);
                }
                let q = (*ms * 100.0).round() as u32;
                for b in q.to_le_bytes() {
                    h = fnv1a_step(h, b);
                }
            }
            h
        };

        // Flow/Seed dot-grid is completely invariant to node dragging (0 L0 rebuilds!);
        // Nebula/Ring keeps L0 nebula clouds stable while actively dragging and settles on release.
        let backdrop_drag_rev = match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => 0,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
                if self.node_dragging {
                    self.static_cache
                        .backdrop_key
                        .as_ref()
                        .map_or(self.drag_rev, |k| k.drag_rev)
                } else {
                    self.drag_rev
                }
            }
        };
        let backdrop = BackdropKey {
            vw,
            vh,
            scale: s,
            mode: self.mode,
            theme,
            glass_alpha_scale: self.glass_alpha_scale,
            layout_sig: self.layout_sig,
            drag_rev: backdrop_drag_rev,
            cam_x_bits: self.cam_x.to_bits(),
            cam_y_bits: self.cam_y.to_bits(),
            zoom_bits: self.zoom.to_bits(),
        };
        let search_sig = if self.search_query.is_empty() {
            0
        } else {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (self.search_query.len() as u64);
            for b in self.search_query.bytes() {
                h = fnv1a_step(h, b);
            }
            h
        };
        let mut selected_sig = 0xcbf2_9ce4_8422_2325u64 ^ (self.selected_set.len() as u64);
        for id in &self.selected_set {
            for b in id.bytes() {
                selected_sig = fnv1a_step(selected_sig, b);
            }
            selected_sig = fnv1a_step(selected_sig, 0xFE);
        }
        let key = StaticLayerKey {
            backdrop,
            drag_rev: self.drag_rev,
            selected: self.selected.clone(),
            selected_sig,
            hovered: self.hovered.clone(),
            hovered_port: self
                .hovered_port
                .as_ref()
                .map(|p| (p.node_id.clone(), p.port.clone(), p.direction)),
            hovered_edge: self.hovered_edge.as_ref().map(|e| {
                (
                    e.from_node.clone(),
                    e.from_port.clone(),
                    e.to_node.clone(),
                    e.to_port.clone(),
                )
            }),
            wire_anchor: self
                .wire_drag
                .as_ref()
                .map(|w| (w.anchor_node.clone(), w.anchor_port.clone(), w.anchor_dir)),
            preview_node: preview_node.map(str::to_owned),
            draft_rev: self.draft_rev,
            ai_active_sig,
            timings_sig,
            proof_rev: self.proof_rev,
            search_sig,
            show_labels: self.show_labels,
        };

        if self.static_cache.key.as_ref() != Some(&key) {
            self.rebuild_static_layer(vw, vh, s, preview_node, gpu_timings, now, theme, key);
        }

        self.blit_static_layer(panel, vx, vy);
        self.render_dynamic_layer(panel, vx, vy, vw, vh, s, time_s);
    }

    /// Zero-rebuild fast blit while the user is actively dragging the internal
    /// pane splitter or dock resize edge: center-clips the already-cached L1
    /// static graph buffer into `(vx, vy, vw, vh)` without rebuilding the L0
    /// nebula glow or L1 edges on every pixel of drag. Returns `false` if no
    /// compatible static cache is resident yet.
    #[allow(clippy::too_many_arguments)]
    pub fn render_live_resize(
        &mut self,
        panel: &mut hud::Panel,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        theme: InspectorTheme,
    ) -> bool {
        let Some(ref cached_key) = self.static_cache.key else {
            return false;
        };
        if cached_key.backdrop.mode != self.mode
            || cached_key.backdrop.theme != theme
            || cached_key.backdrop.scale != s
        {
            return false;
        }
        let src = &self.static_cache.panel;
        if src.width == 0 || src.height == 0 || vw == 0 || vh == 0 {
            return false;
        }
        self.viewport = (vx, vy, vw, vh);
        let pal = theme.palette();
        let raw_bg = match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => pal.flow_bg,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => pal.cosmos_bg,
        };
        let bg = if self.glass_alpha_scale < 255 {
            crate::theme::scale_alpha(raw_bg, u32::from(self.glass_alpha_scale), 255)
        } else {
            raw_bg
        };
        hud::fill_rect_argb(panel, vx, vy, vw, vh, bg);
        let (src_x0, dst_x0, copy_w) = if src.width >= vw {
            ((src.width - vw) / 2, vx, vw)
        } else {
            (0, vx + (vw - src.width) / 2, src.width)
        };
        let (src_y0, dst_y0, copy_h) = if src.height >= vh {
            ((src.height - vh) / 2, vy, vh)
        } else {
            (0, vy + (vh - src.height) / 2, src.height)
        };
        let copy_w = copy_w.min(panel.width.saturating_sub(dst_x0)) as usize;
        let copy_h = copy_h.min(panel.height.saturating_sub(dst_y0)) as usize;
        let src_stride = src.width as usize;
        let dst_stride = panel.width as usize;
        for row in 0..copy_h {
            let s0 = (src_y0 as usize + row) * src_stride + src_x0 as usize;
            let d0 = (dst_y0 as usize + row) * dst_stride + dst_x0 as usize;
            panel.pixels[d0..d0 + copy_w].copy_from_slice(&src.pixels[s0..s0 + copy_w]);
        }
        true
    }

    /// Fast-path canvas-only repaint into the last rendered viewport `(vx, vy, vw, vh)`:
    /// updates L0/L1/L2 in place without re-rendering outer Inspector chrome or
    /// parameters, returning the dirty panel row band `(y0, y1)` for partial GPU upload.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cached_viewport(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        preview_node: Option<&str>,
        gpu_timings: &[(String, f64)],
        time_s: f32,
        theme: InspectorTheme,
    ) -> Option<(u32, u32)> {
        let (vx, vy, vw, vh) = self.viewport;
        let s = self.static_cache.scale.max(1);
        if vw < 24 * s
            || vh < 24 * s
            || vx.saturating_add(vw) > panel.width
            || vy.saturating_add(vh) > panel.height
        {
            return None;
        }
        self.render_into(
            panel,
            session,
            vx,
            vy,
            vw,
            vh,
            s,
            preview_node,
            gpu_timings,
            time_s,
            theme,
        );
        let pal = theme.palette();
        let outer = if self.glass_alpha_scale < 255 {
            crate::theme::scale_alpha(pal.glass_bg, u32::from(self.glass_alpha_scale), 255)
        } else {
            pal.glass_bg
        };
        crate::inspector::render::feather_rect_edges(panel, vx, vy, vw, vh, 5 * s, outer);
        Some((vy, vy.saturating_add(vh).min(panel.height)))
    }

    /// Fast-path 24 Hz living dataflow update: blits the cached static graph
    /// backdrop/wires/cards and paints only live comets, star twinkles, and
    /// topmost tooltips directly into `panel` at the last rendered viewport.
    /// Returns the dirty panel row band `(y0, y1)` when updated, or `None` if
    /// no matching static layer cache is resident.
    pub fn render_animation_only(
        &mut self,
        panel: &mut hud::Panel,
        time_s: f32,
    ) -> Option<(u32, u32)> {
        self.static_cache.key.as_ref()?;
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0
            || vh == 0
            || self.static_cache.panel.width != vw
            || self.static_cache.panel.height != vh
            || vx.saturating_add(vw) > panel.width
            || vy.saturating_add(vh) > panel.height
        {
            return None;
        }
        let s = self.static_cache.scale.max(1);
        let pal = self.static_cache.theme.palette();
        self.blit_static_layer(panel, vx, vy);
        self.render_dynamic_layer(panel, vx, vy, vw, vh, s, time_s);
        let outer = if self.glass_alpha_scale < 255 {
            crate::theme::scale_alpha(pal.glass_bg, u32::from(self.glass_alpha_scale), 255)
        } else {
            pal.glass_bg
        };
        crate::inspector::render::feather_rect_edges(panel, vx, vy, vw, vh, 5 * s, outer);
        Some((vy, vy.saturating_add(vh).min(panel.height)))
    }

    fn blit_static_layer(&self, dst: &mut hud::Panel, vx: u32, vy: u32) {
        let src = &self.static_cache.panel;
        if src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0 {
            return;
        }
        let w = src.width.min(dst.width.saturating_sub(vx)) as usize;
        let h = src.height.min(dst.height.saturating_sub(vy)) as usize;
        if w == 0 || h == 0 {
            return;
        }
        let src_stride = src.width as usize;
        let dst_stride = dst.width as usize;
        let vx_us = vx as usize;
        let vy_us = vy as usize;
        for row in 0..h {
            let s0 = row * src_stride;
            let d0 = (vy_us + row) * dst_stride + vx_us;
            dst.pixels[d0..d0 + w].copy_from_slice(&src.pixels[s0..s0 + w]);
        }
    }

    /// Rebuilds the L0 backdrop cache (dot-grid or quarter-res bilinear nebula
    /// glow + parallax starfield) only when camera, viewport, layout, or theme changes.
    fn rebuild_backdrop_layer(
        &mut self,
        vw: u32,
        vh: u32,
        s: u32,
        theme: InspectorTheme,
        bkey: BackdropKey,
    ) {
        let pal = theme.palette();
        let raw_bg = match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => pal.flow_bg,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => pal.cosmos_bg,
        };
        let bg = if self.glass_alpha_scale < 255 {
            crate::theme::scale_alpha(raw_bg, u32::from(self.glass_alpha_scale), 255)
        } else {
            raw_bg
        };
        let clip = ClipRect {
            x0: 0,
            y0: 0,
            x1: vw as i32,
            y1: vh as i32,
        };
        let sf = s as f32;
        let cx = vw as f32 * 0.5;
        let cy = vh as f32 * 0.5;
        let eff_scale = (self.zoom * sf).max(MIN_EFF_SCALE);
        let to_screen = |wx: f32, wy: f32| -> (f32, f32) {
            (
                cx + (wx - self.cam_x) * eff_scale,
                cy + (wy - self.cam_y) * eff_scale,
            )
        };
        self.static_cache.core_glow = None;

        match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => {
                hud::reset_panel(
                    &mut self.static_cache.backdrop_panel,
                    vw,
                    vh,
                    bg,
                    false,
                    None,
                );
                let panel = &mut self.static_cache.backdrop_panel;
                let step = (24.0 * eff_scale).max(10.0 * sf);
                if step >= 8.0 {
                    let ox = (cx - self.cam_x * eff_scale).rem_euclid(step);
                    let oy = (cy - self.cam_y * eff_scale).rem_euclid(step);
                    let mut gx = ox;
                    while gx < vw as f32 {
                        let ix = gx as i32;
                        let mut gy = oy;
                        while gy < vh as f32 {
                            blend_pixel(panel, ix, gy as i32, clip, pal.grid_dot);
                            gy += step;
                        }
                        gx += step;
                    }
                }
            }
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
                let div: u32 = if s >= 2 { 4 } else { 2 };
                let nw = vw.div_ceil(div) as usize + 1;
                let nh = vh.div_ceil(div) as usize + 1;
                self.static_cache.nebula_acc.resize(nw * nh, [0, 0, 0]);
                self.static_cache.nebula_acc.fill([0, 0, 0]);

                let (core_x, core_y) = to_screen(0.0, 0.0);
                let core_r = (260.0 * eff_scale).clamp(88.0 * sf, 340.0 * sf);
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x,
                    core_y,
                    core_r,
                    pal.core_rgb1,
                    0.165,
                );
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x + core_r * 0.20,
                    core_y - core_r * 0.14,
                    core_r * 0.82,
                    pal.core_rgb2,
                    0.13,
                );
                // Warm antique-gold dust veil counter-balancing the cool indigo nebula arm.
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x - core_r * 0.22,
                    core_y + core_r * 0.16,
                    core_r * 0.68,
                    pal.wisp_accent,
                    0.075,
                );
                // Soft deep-space galactic heart glow (silky mist, never blown out).
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x,
                    core_y,
                    (core_r * 0.36).max(24.0 * sf),
                    (
                        pal.core_rgb1.0.saturating_add(32),
                        pal.core_rgb1.1.saturating_add(32),
                        pal.core_rgb1.2.saturating_add(32),
                    ),
                    0.095,
                );
                let pulse_core_r = (core_r * 0.48).min(140.0 * sf);
                if core_x + pulse_core_r > 0.0
                    && core_x - pulse_core_r < vw as f32
                    && core_y + pulse_core_r > 0.0
                    && core_y - pulse_core_r < vh as f32
                {
                    self.static_cache.core_glow = Some((core_x, core_y, pulse_core_r));
                }

                let stride = (self.items.len() / 24).max(1);
                for it in self.items.iter().step_by(stride) {
                    let (sx, sy) = to_screen(it.x + it.w * 0.5, it.y + it.h * 0.5);
                    let r = (110.0 * eff_scale).clamp(44.0 * sf, 168.0 * sf);
                    if sx + r < 0.0 || sx - r > vw as f32 || sy + r < 0.0 || sy - r > vh as f32 {
                        continue;
                    }
                    let rgb = match it.kind {
                        GraphNodeKind::Input => pal.wisp_input,
                        GraphNodeKind::Output => pal.wisp_output,
                        GraphNodeKind::Subgraph | GraphNodeKind::Draft => pal.wisp_accent,
                        GraphNodeKind::Node if it.is_image => pal.wisp_image,
                        GraphNodeKind::Node => pal.wisp_normal,
                    };
                    accum_nebula_glow(
                        &mut self.static_cache.nebula_acc,
                        nw,
                        nh,
                        div,
                        sx,
                        sy,
                        r,
                        rgb,
                        0.11,
                    );
                }

                composite_nebula_backdrop(
                    &mut self.static_cache.backdrop_panel,
                    vw,
                    vh,
                    bg,
                    &self.static_cache.nebula_acc,
                    nw,
                    div,
                );

                // Ring mode: delicate concentric celestial orbital guide rings around origin.
                let panel = &mut self.static_cache.backdrop_panel;
                if self.mode == GraphLayoutMode::Ring {
                    let mut ring_radii: Vec<i32> = Vec::new();
                    for it in &self.items {
                        let wx = it.x + it.w * 0.5;
                        let wy = it.y + it.h * 0.5;
                        let dist_q = ((wx.hypot(wy) / 14.0).round() as i32) * 14;
                        if dist_q >= 24 && !ring_radii.contains(&dist_q) {
                            ring_radii.push(dist_q);
                        }
                    }
                    ring_radii.sort_unstable();
                    for (ri, &world_r) in ring_radii.iter().take(10).enumerate() {
                        let screen_r = world_r as f32 * eff_scale;
                        if screen_r < 14.0 * sf || screen_r > (vw.max(vh) as f32) * 1.45 {
                            continue;
                        }
                        let ring_rgb = if ri % 2 == 0 {
                            pal.node_normal & 0x00FF_FFFF
                        } else {
                            pal.accent & 0x00FF_FFFF
                        };
                        draw_orbital_ring(
                            panel,
                            clip,
                            core_x,
                            core_y,
                            screen_r,
                            ring_rgb,
                            0.14,
                            ri % 2 == 1,
                            false,
                            sf,
                        );
                    }
                }

                // Dual-layer deterministic parallax deep-space starfield (distant dust + crisp glints).
                for (layer_idx, (parallax, cell_mul, thresh, seed_off)) in [
                    (0.07f32, 46.0f32, 0.42f32, 0i32),
                    (0.16f32, 74.0f32, 0.52f32, 9173i32),
                ]
                .into_iter()
                .enumerate()
                {
                    let px_off = -self.cam_x * eff_scale * parallax;
                    let py_off = -self.cam_y * eff_scale * parallax;
                    let cell = cell_mul * sf;
                    let c0x = (-px_off / cell).floor() as i32 - 1;
                    let c1x = ((vw as f32 - px_off) / cell).ceil() as i32 + 1;
                    let c0y = (-py_off / cell).floor() as i32 - 1;
                    let c1y = ((vh as f32 - py_off) / cell).ceil() as i32 + 1;
                    for gx in c0x..=c1x {
                        for gy in c0y..=c1y {
                            let h0 = gx
                                .wrapping_add(seed_off)
                                .wrapping_mul(374_761_393)
                                .wrapping_add(gy.wrapping_mul(668_265_263));
                            let h1 = (h0 ^ (h0 >> 13)).wrapping_mul(1_274_126_177);
                            let u = ((h1 ^ (h1 >> 16)) as u32) as f32 / 4_294_967_296.0;
                            if u > thresh {
                                continue;
                            }
                            let hx = ((h1.wrapping_mul(2_246_822_519_u32 as i32) as u32) % 1000)
                                as f32
                                / 1000.0;
                            let hy = ((h1.wrapping_mul(3_266_489_917_u32 as i32) as u32) % 1000)
                                as f32
                                / 1000.0;
                            let sx = (px_off + (gx as f32 + hx) * cell) as i32;
                            let sy = (py_off + (gy as f32 + hy) * cell) as i32;
                            if layer_idx == 1 && u < 0.13 {
                                let halo = pal.star_halo_col;
                                blend_pixel(panel, sx - 1, sy, clip, halo);
                                blend_pixel(panel, sx + 1, sy, clip, halo);
                                blend_pixel(panel, sx, sy - 1, clip, halo);
                                blend_pixel(panel, sx, sy + 1, clip, halo);
                                blend_pixel(panel, sx, sy, clip, 0xEC00_0000 | pal.star_bg_rgb);
                            } else {
                                let max_a = if layer_idx == 0 { 0.34 } else { 0.58 };
                                let alpha = ((0.14 + (u / thresh) * max_a) * 255.0) as u32;
                                blend_pixel(panel, sx, sy, clip, (alpha << 24) | pal.star_bg_rgb);
                            }
                        }
                    }
                }
            }
        }
        self.static_cache.backdrop_rebuilds = self.static_cache.backdrop_rebuilds.wrapping_add(1);
        self.static_cache.backdrop_key = Some(bkey);
    }

    #[allow(clippy::too_many_arguments)]
    fn render_dynamic_layer(
        &mut self,
        panel: &mut hud::Panel,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        time_s: f32,
    ) {
        let pal = self.static_cache.theme.palette();
        let clip = ClipRect {
            x0: vx as i32,
            y0: vy as i32,
            x1: (vx + vw) as i32,
            y1: (vy + vh) as i32,
        };
        let ox = vx as f32;
        let oy = vy as f32;
        let sf = s as f32;

        // 1. Gentle cosmic galaxy core breathing shimmer (coarse block step, <0.03ms).
        if let Some((cx, cy, core_r)) = self.static_cache.core_glow {
            let breath = 0.5 + 0.5 * (time_s * 1.35).sin();
            if breath > 0.05 {
                draw_radial_glow_step(
                    panel,
                    clip,
                    ox + cx,
                    oy + cy,
                    core_r,
                    pal.core_pulse_rgb,
                    0.05 * breath,
                    4,
                );
            }
        }

        // 2. Living directional dataflow pulse comets gliding along visible wires.
        for p in &self.static_cache.pulses {
            let pulse_t = (time_s * p.speed + p.phase).rem_euclid(1.0);
            match p.curve {
                PulseCurve::Quad(p0, p1, p2) => {
                    let q0 = (p0.0 + ox, p0.1 + oy);
                    let q1 = (p1.0 + ox, p1.1 + oy);
                    let q2 = (p2.0 + ox, p2.1 + oy);
                    draw_quad_pulse(panel, clip, q0, q1, q2, pulse_t, p.rgb, p.bright, sf);
                    if p.dual {
                        draw_quad_pulse(
                            panel,
                            clip,
                            q0,
                            q1,
                            q2,
                            (pulse_t + 0.5).fract(),
                            p.rgb,
                            p.bright * 0.82,
                            sf,
                        );
                    }
                }
                PulseCurve::Cubic(p0, p1, p2, p3) => {
                    let c0 = (p0.0 + ox, p0.1 + oy);
                    let c1 = (p1.0 + ox, p1.1 + oy);
                    let c2 = (p2.0 + ox, p2.1 + oy);
                    let c3 = (p3.0 + ox, p3.1 + oy);
                    draw_cubic_pulse(panel, clip, c0, c1, c2, c3, pulse_t, p.rgb, p.bright, sf);
                    if p.dual {
                        draw_cubic_pulse(
                            panel,
                            clip,
                            c0,
                            c1,
                            c2,
                            c3,
                            (pulse_t + 0.5).fract(),
                            p.rgb,
                            p.bright * 0.82,
                            sf,
                        );
                    }
                }
            }
        }

        // 3. Subtle star twinkling & focused-node breathing halo accents.
        for tw in &self.static_cache.twinkles {
            let wave = 0.5 + 0.5 * (time_s * tw.speed + tw.phase * std::f32::consts::TAU).sin();
            let intensity = tw.intensity * wave;
            if intensity > 0.015 {
                let step = if tw.radius > 28.0 { 2 } else { 1 };
                draw_radial_glow_step(
                    panel,
                    clip,
                    ox + tw.x,
                    oy + tw.y,
                    tw.radius,
                    tw.rgb,
                    intensity,
                    step,
                );
            }
        }

        // 3b. Living orbital beacon sparks gliding smoothly around focused/selected/AI stars.
        for orb in &self.static_cache.orbiters {
            let ang = time_s * orb.speed + orb.phase * std::f32::consts::TAU;
            let sx = ox + orb.cx + orb.ring_r * ang.cos();
            let sy = oy + orb.cy + orb.ring_r * ang.sin();
            draw_radial_glow_step(panel, clip, sx, sy, 4.0 * sf, orb.rgb, 0.56, 1);
            let ix = sx.round() as i32;
            let iy = sy.round() as i32;
            blend_pixel(panel, ix, iy, clip, 0xF0F6_F1E6);
            if sf >= 1.5 {
                blend_pixel(panel, ix + 1, iy, clip, 0xA8F6_F1E6);
                blend_pixel(panel, ix, iy + 1, clip, 0xA8F6_F1E6);
            }
        }

        // 4. Sleek box-free floating cosmic labels for hovered/selected/AI/search stars
        //    (soft cosmic veil + thin spectral underline, zero harsh rectangular boxes).
        if !self.static_cache.tooltips.is_empty() {
            let (cell_w, _) = hud::glyph_cell();
            let text_scale = self.static_cache.text_scale.max(1);
            let t_char_w = cell_w * text_scale;
            for tip in &self.static_cache.tooltips {
                let star_cx = ox + tip.cx;
                let star_cy = oy + tip.cy;
                let lbl_cols = tip.label.chars().count().min(22);
                let sub_cols = tip.sub.chars().count().min(24);
                let has_sub = sub_cols > 0;
                let pad_h = 5 * text_scale;
                let pad_v = 2 * text_scale;
                let lw = lbl_cols.max(sub_cols) as u32 * t_char_w;
                let pill_w = lw + pad_h * 2;
                let pill_h = if has_sub {
                    17 * text_scale + pad_v * 2
                } else {
                    8 * text_scale + pad_v * 2
                };
                let px = (star_cx.round() as i32 - (pill_w / 2) as i32).clamp(
                    clip.x0 + 2 * s as i32,
                    (clip.x1 - pill_w as i32 - 2 * s as i32).max(clip.x0),
                );
                let mut py = (star_cy + tip.base_r * 1.75 + 4.0 * sf).round() as i32;
                if py + pill_h as i32 + 2 * s as i32 > clip.y1 {
                    py = (star_cy - tip.base_r * 1.75 - pill_h as f32 - 4.0 * sf).round() as i32;
                }
                if py >= clip.y0 && py + pill_h as i32 <= clip.y1 && px + pill_w as i32 <= clip.x1 {
                    // True alpha-blended translucent cosmic veil + tapered accent filament.
                    let veil = (pal.tooltip_bg & 0x00FF_FFFF) | 0xBE00_0000;
                    blend_clipped_rect(
                        panel,
                        clip,
                        px,
                        py,
                        px + pill_w as i32,
                        py + pill_h as i32,
                        veil,
                    );
                    draw_tapered_h_clipped(
                        panel,
                        clip,
                        px + 2 * text_scale as i32,
                        py,
                        px + pill_w as i32 - 2 * text_scale as i32,
                        text_scale as i32,
                        (tip.border_col & 0x00FF_FFFF) | 0xDD00_0000,
                    );
                    let lbl_x = px as u32 + (pill_w.saturating_sub(lbl_cols as u32 * t_char_w)) / 2;
                    hud::draw_text_argb(
                        panel,
                        &tip.label,
                        lbl_x,
                        (py as u32) + pad_v + text_scale,
                        text_scale,
                        lbl_cols,
                        tip.lbl_col,
                    );
                    if has_sub {
                        let sub_x =
                            px as u32 + (pill_w.saturating_sub(sub_cols as u32 * t_char_w)) / 2;
                        hud::draw_text_argb(
                            panel,
                            &tip.sub,
                            sub_x,
                            (py as u32) + pad_v + 9 * text_scale,
                            text_scale,
                            sub_cols,
                            pal.muted,
                        );
                    }
                }
            }
        }

        // 5. Active interactive wire drag preview curve + magnetic socket snap halo.
        if let Some(drag) = &mut self.wire_drag {
            if let Some(live_anchor) = self.static_cache.local_port_hits.iter().find(|p| {
                p.node_id == drag.anchor_node
                    && p.port == drag.anchor_port
                    && p.direction == drag.anchor_dir
            }) {
                drag.start_cx = live_anchor.cx;
                drag.start_cy = live_anchor.cy;
            }
            let (end_cx, end_cy, snapped, is_self_loop) = match &drag.snap_target {
                Some(t) => (t.cx, t.cy, true, t.node_id == drag.anchor_node),
                None => (drag.cursor_cx, drag.cursor_cy, false, false),
            };
            let p0 = (ox + drag.start_cx, oy + drag.start_cy);
            let p3 = (ox + end_cx, oy + end_cy);
            let (out_pt, in_pt) = match drag.anchor_dir {
                PortDirection::Output => (p0, p3),
                PortDirection::Input => (p3, p0),
            };
            let wire_col = if is_self_loop {
                pal.accent
            } else if snapped {
                pal.ok
            } else {
                port_type_color(&drag.anchor_norm_ty, pal)
            };
            let pulse_rgb = (
                ((wire_col >> 16) & 0xFF) as u8,
                ((wire_col >> 8) & 0xFF) as u8,
                (wire_col & 0xFF) as u8,
            );
            let t = (time_s * 1.15).fract();
            if is_self_loop {
                // Overhead temporal feedback arc when snapping a node's output back onto its own input!
                let arch = 56.0 * sf;
                let span = 32.0 * sf;
                let c1 = (out_pt.0 + span, out_pt.1 - arch);
                let c2 = (in_pt.0 - span, in_pt.1 - arch);
                draw_cubic_bezier(
                    panel,
                    clip,
                    out_pt,
                    c1,
                    c2,
                    in_pt,
                    wire_col,
                    (2.2 * sf).max(2.0),
                    true,
                    false,
                );
                draw_cubic_pulse(panel, clip, out_pt, c1, c2, in_pt, t, pulse_rgb, 0.98, sf);
            } else if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
                let qx = (out_pt.0 + in_pt.0) * 0.5 + (out_pt.1 - in_pt.1) * 0.18;
                let qy = (out_pt.1 + in_pt.1) * 0.5 + (in_pt.0 - out_pt.0) * 0.18;
                draw_quad_bezier(
                    panel,
                    clip,
                    out_pt,
                    (qx, qy),
                    in_pt,
                    wire_col,
                    (2.0 * sf).max(2.0),
                    !snapped,
                    false,
                );
                draw_quad_pulse(panel, clip, out_pt, (qx, qy), in_pt, t, pulse_rgb, 0.95, sf);
            } else {
                let (c1, c2) = match self.mode {
                    GraphLayoutMode::Seed => {
                        let rise = (out_pt.1 - in_pt.1).abs();
                        let reach = (28.0 * sf).max(rise * 0.45);
                        ((out_pt.0, out_pt.1 - reach), (in_pt.0, in_pt.1 + reach))
                    }
                    _ => {
                        let span = (in_pt.0 - out_pt.0).abs();
                        let reach = (32.0 * sf).max(span * 0.45);
                        ((out_pt.0 + reach, out_pt.1), (in_pt.0 - reach, in_pt.1))
                    }
                };
                draw_cubic_bezier(
                    panel,
                    clip,
                    out_pt,
                    c1,
                    c2,
                    in_pt,
                    wire_col,
                    (2.0 * sf).max(2.0),
                    !snapped,
                    false,
                );
                draw_cubic_pulse(panel, clip, out_pt, c1, c2, in_pt, t, pulse_rgb, 0.95, sf);
            }
            if snapped {
                draw_radial_glow_step(panel, clip, p3.0, p3.1, 10.0 * sf, pulse_rgb, 0.55, 1);
                draw_port_socket(
                    panel,
                    clip,
                    p3.0,
                    p3.1,
                    4.4 * sf,
                    pal.ok,
                    if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
                        pal.cosmos_bg
                    } else {
                        pal.flow_bg
                    },
                    false,
                    sf,
                );
            }
        }

        // 5b. Drop-on-wire auto-splice highlight (bright emerald wire under dragged node).
        if let Some(edge) = &self.splice_target {
            draw_polyline_highlight(
                panel,
                clip,
                ox,
                oy,
                &edge.pts,
                pal.ok,
                (2.6 * sf).max(2.0),
                sf,
            );
        }

        // 5c. Active marquee box-selection rectangle + live intersecting-node preview outline.
        if let Some(bs) = self.box_select {
            let bx0 = (ox + bs.start_cx.min(bs.cur_cx)).round() as i32;
            let by0 = (oy + bs.start_cy.min(bs.cur_cy)).round() as i32;
            let bx1 = (ox + bs.start_cx.max(bs.cur_cx)).round() as i32;
            let by1 = (oy + bs.start_cy.max(bs.cur_cy)).round() as i32;
            if bx1 > bx0 + 2 && by1 > by0 + 2 {
                let fill = (pal.accent & 0x00FF_FFFF) | 0x2600_0000;
                let border = (pal.accent & 0x00FF_FFFF) | 0xC800_0000;
                blend_clipped_rect(panel, clip, bx0, by0, bx1, by1, fill);
                stroke_clipped_rect(panel, clip, bx0, by0, bx1, by1, s as i32, border);

                let lx0 = bs.start_cx.min(bs.cur_cx);
                let ly0 = bs.start_cy.min(bs.cur_cy);
                let lx1 = bs.start_cx.max(bs.cur_cx);
                let ly1 = bs.start_cy.max(bs.cur_cy);
                for hit in &self.static_cache.local_hits {
                    let (rx, ry, rw, rh) = hit.rect;
                    if (rx as f32) <= lx1
                        && ((rx + rw) as f32) >= lx0
                        && (ry as f32) <= ly1
                        && ((ry + rh) as f32) >= ly0
                    {
                        draw_tapered_h_clipped(
                            panel,
                            clip,
                            vx as i32 + rx as i32,
                            vy as i32 + ry as i32,
                            vx as i32 + (rx + rw) as i32,
                            s as i32,
                            pal.accent,
                        );
                        draw_tapered_h_clipped(
                            panel,
                            clip,
                            vx as i32 + rx as i32,
                            vy as i32 + (ry + rh) as i32 - s as i32,
                            vx as i32 + (rx + rw) as i32,
                            s as i32,
                            pal.accent,
                        );
                    }
                }
            }
        }

        // 5c2. Subtle smart alignment guide filaments while dragging a card in Flow / Seed.
        if self.node_dragging && (self.align_guide_x.is_some() || self.align_guide_y.is_some()) {
            let eff_scale = (self.zoom * sf).max(MIN_EFF_SCALE);
            let guide_col = (pal.accent & 0x00FF_FFFF) | 0x7A00_0000;
            if let Some(gx_w) = self.align_guide_x {
                let sx = (ox + vw as f32 * 0.5 + (gx_w - self.cam_x) * eff_scale).round() as i32;
                draw_tapered_v_clipped(
                    panel,
                    clip,
                    sx,
                    clip.y0 + 8 * s as i32,
                    s as i32,
                    clip.y1 - 8 * s as i32,
                    guide_col,
                );
            }
            if let Some(gy_w) = self.align_guide_y {
                let sy = (oy + vh as f32 * 0.5 + (gy_w - self.cam_y) * eff_scale).round() as i32;
                draw_tapered_h_clipped(
                    panel,
                    clip,
                    clip.x0 + 8 * s as i32,
                    sy,
                    clip.x1 - 8 * s as i32,
                    s as i32,
                    guide_col,
                );
            }
        }

        // 5d. Active `Ctrl+Right-Drag` knife wire-cut stroke + crimson crossed-wire preview.
        if let Some(wc) = &self.wire_cut {
            let crossed = self.wire_cut_intersections();
            for edge in &crossed {
                draw_polyline_highlight(
                    panel,
                    clip,
                    ox,
                    oy,
                    &edge.pts,
                    pal.err,
                    (2.4 * sf).max(2.0),
                    sf,
                );
            }
            if wc.points.len() >= 2 {
                draw_polyline_highlight(
                    panel,
                    clip,
                    ox,
                    oy,
                    &wc.points,
                    pal.err,
                    (1.8 * sf).max(1.5),
                    sf,
                );
            }
        }

        // 5e. Whisper-subtle bottom-right zoom & graph stats micro-HUD badge (click to Fit).
        self.hud_fit_rect = (0, 0, 0, 0);
        if !self.items.is_empty() && vw >= 120 * s && vh >= 48 * s {
            let zoom_pct = (self.zoom * 100.0).round() as u32;
            let sel_n = self.selected_set.len();
            let hud_txt = if sel_n > 1 {
                format!("{sel_n} sel · {zoom_pct}%")
            } else {
                format!("{zoom_pct}% · {}n", self.items.len())
            };
            let (cell_w, _) = hud::glyph_cell();
            let cw = cell_w * s;
            let pad_h = 5 * s;
            let pill_w = (hud_txt.chars().count() as u32) * cw + pad_h * 2;
            let pill_h = 11 * s;
            if pill_w + 12 * s < vw {
                let lx = vw.saturating_sub(pill_w + 6 * s);
                let ly = vh.saturating_sub(pill_h + 5 * s);
                self.hud_fit_rect = (lx, ly, pill_w, pill_h);
                let px0 = (vx + lx) as i32;
                let py0 = (vy + ly) as i32;
                blend_clipped_rect(
                    panel,
                    clip,
                    px0,
                    py0,
                    px0 + pill_w as i32,
                    py0 + pill_h as i32,
                    (pal.glass_bg & 0x00FF_FFFF) | 0x6E00_0000,
                );
                draw_tapered_h_clipped(
                    panel,
                    clip,
                    px0 + 2 * s as i32,
                    py0 + pill_h as i32 - s as i32,
                    px0 + pill_w as i32 - 2 * s as i32,
                    s as i32,
                    if sel_n > 1 {
                        (pal.accent & 0x00FF_FFFF) | 0x8800_0000
                    } else {
                        0x30FF_FFFF
                    },
                );
                hud::draw_text_argb(
                    panel,
                    &hud_txt,
                    vx + lx + pad_h,
                    vy + ly + 2 * s,
                    s,
                    hud_txt.chars().count(),
                    if sel_n > 1 { pal.accent } else { pal.muted },
                );
            }
        }

        // 6. Topmost floating Node Picker or right-click Context Menu.
        let theme = self.static_cache.theme;
        if let Some(picker) = &mut self.picker {
            picker.render(panel, vx, vy, vw, vh, s, theme);
        }
        if let Some(menu) = &mut self.context_menu {
            menu.render(panel, vx, vy, vw, vh, s, theme);
        }
    }

    fn fit_to_viewport(&mut self, vw: u32, vh: u32, s: u32) {
        if self.items.is_empty() || vw == 0 || vh == 0 {
            self.cam_x = 0.0;
            self.cam_y = 0.0;
            self.zoom = 1.0;
            return;
        }
        let cosmic_stars = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for it in &self.items {
            if cosmic_stars {
                let cx = it.x + it.w * 0.5;
                let cy = it.y + it.h * 0.5;
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);
            } else {
                min_x = min_x.min(it.x);
                min_y = min_y.min(it.y);
                max_x = max_x.max(it.x + it.w);
                max_y = max_y.max(it.y + it.h);
            }
        }
        let sf = s.max(1) as f32;
        let (bw, bh, pad_x, pad_y) = if cosmic_stars {
            (
                (max_x - min_x).max(80.0),
                (max_y - min_y).max(60.0),
                (36.0 * sf).min(vw as f32 * 0.18),
                (28.0 * sf).min(vh as f32 * 0.18),
            )
        } else {
            (
                (max_x - min_x).max(120.0),
                (max_y - min_y).max(80.0),
                (24.0 * sf).min(vw as f32 * 0.16) + 5.0 * sf,
                (20.0 * sf).min(vh as f32 * 0.16) + 5.0 * sf,
            )
        };
        let avail_w = (vw as f32 - pad_x * 2.0).max(24.0 * sf) / sf;
        let avail_h = (vh as f32 - pad_y * 2.0).max(24.0 * sf) / sf;
        self.cam_x = (min_x + max_x) * 0.5;
        self.cam_y = (min_y + max_y) * 0.5;
        self.zoom = (avail_w / bw).min(avail_h / bh).clamp(MIN_GRAPH_ZOOM, 1.35);
    }
}

pub(super) fn port_world_pos(
    it: &GraphItem,
    idx: usize,
    count: usize,
    dir: PortDirection,
    mode: GraphLayoutMode,
) -> (f32, f32) {
    let n = count.max(1) as f32;
    match mode {
        GraphLayoutMode::Seed => {
            let x = it.x + it.w * ((idx as f32 + 1.0) / (n + 1.0));
            let y = match dir {
                PortDirection::Input => it.y + it.h,
                PortDirection::Output => it.y,
            };
            (x, y)
        }
        _ => {
            let x = match dir {
                PortDirection::Input => it.x,
                PortDirection::Output => it.x + it.w,
            };
            let y = if count <= 1 {
                if it.h >= 39.0 {
                    it.y + 31.0
                } else {
                    it.y + it.h * 0.5
                }
            } else {
                it.y + 26.0 + (idx as f32 + 0.5) * 13.0
            };
            (x, y)
        }
    }
}

pub(super) fn find_port_world_pos(
    it: &GraphItem,
    port_name: &str,
    dir: PortDirection,
    mode: GraphLayoutMode,
) -> (f32, f32) {
    let ports = match dir {
        PortDirection::Input => &it.in_ports,
        PortDirection::Output => &it.out_ports,
    };
    if let Some(idx) = ports.iter().position(|p| p.name == port_name) {
        return port_world_pos(it, idx, ports.len(), dir, mode);
    }
    match mode {
        GraphLayoutMode::Seed => (
            it.x + it.w * 0.5,
            match dir {
                PortDirection::Input => it.y + it.h,
                PortDirection::Output => it.y,
            },
        ),
        _ => (
            match dir {
                PortDirection::Input => it.x,
                PortDirection::Output => it.x + it.w,
            },
            it.y + it.h * 0.5,
        ),
    }
}

pub(super) fn sample_quad_polyline(
    p0: (f32, f32),
    q: (f32, f32),
    p2: (f32, f32),
) -> ([(f32, f32); 10], [f32; 4]) {
    let mut pts = [(0.0f32, 0.0f32); 10];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (i, slot) in pts.iter_mut().enumerate() {
        let t = i as f32 / 9.0;
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * q.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * q.1 + t * t * p2.1;
        *slot = (x, y);
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    (pts, [min_x, min_y, max_x, max_y])
}

pub(super) fn star_satellite_pos(
    cx: f32,
    cy: f32,
    orbit_r: f32,
    idx: usize,
    count: usize,
    dir: PortDirection,
) -> (f32, f32) {
    let base_angle = match dir {
        PortDirection::Input => std::f32::consts::PI,
        PortDirection::Output => 0.0,
    };
    let offset = if count <= 1 {
        0.0
    } else {
        let spread = (0.42 * (count.saturating_sub(1) as f32)).min(1.15);
        let frac = idx as f32 / (count - 1) as f32 - 0.5;
        match dir {
            PortDirection::Input => -frac * spread,
            PortDirection::Output => frac * spread,
        }
    };
    let ang = base_angle + offset;
    (cx + orbit_r * ang.cos(), cy + orbit_r * ang.sin())
}

pub(super) fn sample_cubic_polyline(
    p0: (f32, f32),
    c1: (f32, f32),
    c2: (f32, f32),
    p3: (f32, f32),
) -> ([(f32, f32); 10], [f32; 4]) {
    let mut pts = [(0.0f32, 0.0f32); 10];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (i, slot) in pts.iter_mut().enumerate() {
        let t = i as f32 / 9.0;
        let u = 1.0 - t;
        let x =
            u * u * u * p0.0 + 3.0 * u * u * t * c1.0 + 3.0 * u * t * t * c2.0 + t * t * t * p3.0;
        let y =
            u * u * u * p0.1 + 3.0 * u * u * t * c1.1 + 3.0 * u * t * t * c2.1 + t * t * t * p3.1;
        *slot = (x, y);
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    (pts, [min_x, min_y, max_x, max_y])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_port_socket(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    col: u32,
    bg_col: u32,
    hollow: bool,
    sf: f32,
) {
    let outer_r = radius + 0.8 * sf;
    let inner_r = (radius - 1.35 * sf).max(0.8 * sf);
    let x0 = (cx - outer_r - 1.0).floor() as i32;
    let x1 = (cx + outer_r + 1.0).ceil() as i32;
    let y0 = (cy - outer_r - 1.0).floor() as i32;
    let y1 = (cy + outer_r + 1.0).ceil() as i32;
    let base_a = ((col >> 24) & 0xFF) as f32 / 255.0;
    let rgb = col & 0x00FF_FFFF;
    let ring_dark = (bg_col & 0x00FF_FFFF) | 0xE600_0000;

    for y in y0..=y1 {
        if y < clip.y0 || y >= clip.y1 {
            continue;
        }
        let dy = y as f32 + 0.5 - cy;
        for x in x0..=x1 {
            if x < clip.x0 || x >= clip.x1 {
                continue;
            }
            let dx = x as f32 + 0.5 - cx;
            let d = dx.hypot(dy);
            if d > outer_r + 0.6 {
                continue;
            }
            if d > radius {
                let aa = (outer_r + 0.5 - d).clamp(0.0, 1.0);
                let a = (aa * 230.0) as u32;
                blend_pixel(panel, x, y, clip, (a << 24) | (ring_dark & 0x00FF_FFFF));
            } else if hollow && d < inner_r {
                blend_pixel(panel, x, y, clip, ring_dark);
            } else {
                let edge_aa = (radius + 0.5 - d).clamp(0.0, 1.0);
                let a = (edge_aa * base_a * 255.0) as u32;
                blend_pixel(panel, x, y, clip, (a << 24) | rgb);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_dashed_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    t: i32,
    col: u32,
) {
    let dash = (5 * t).max(4);
    let gap = (3 * t).max(3);
    let step = dash + gap;
    let mut x = x0;
    while x < x1 {
        let seg = (x + dash).min(x1);
        fill_clipped_rect(panel, clip, x, y0, seg, y0 + t, col);
        fill_clipped_rect(panel, clip, x, y1 - t, seg, y1, col);
        x += step;
    }
    let mut y = y0;
    while y < y1 {
        let seg = (y + dash).min(y1);
        fill_clipped_rect(panel, clip, x0, y, x0 + t, seg, col);
        fill_clipped_rect(panel, clip, x1 - t, y, x1, seg, col);
        y += step;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_polyline_highlight(
    panel: &mut hud::Panel,
    clip: ClipRect,
    ox: f32,
    oy: f32,
    pts: &[(f32, f32)],
    col: u32,
    thickness: f32,
    sf: f32,
) {
    let rgb = (
        ((col >> 16) & 0xFF) as u8,
        ((col >> 8) & 0xFF) as u8,
        (col & 0xFF) as u8,
    );
    let halo_col = (col & 0x00FF_FFFF) | 0x4800_0000;
    for win in pts.windows(2) {
        let a = (ox + win[0].0, oy + win[0].1);
        let b = (ox + win[1].0, oy + win[1].1);
        // Smooth analytical anti-aliased wire glow + core stroke (zero beaded artifacts).
        draw_aa_segment(panel, clip, a, b, halo_col, thickness * 2.2);
        draw_aa_segment(panel, clip, a, b, col, thickness);
    }
    if let Some(&(mx, my)) = pts.get(pts.len() / 2) {
        draw_radial_glow_step(panel, clip, ox + mx, oy + my, 7.0 * sf, rgb, 0.28, 2);
    }
}

/// Blends the RGB channels of `tint` into `base` by `tint_pct` (`0..=100`),
/// preserving `base`'s alpha channel so theme contrast stays balanced.
#[inline]
const fn mix_argb_rgb(base: u32, tint: u32, tint_pct: u32) -> u32 {
    let inv = 100 - tint_pct;
    let a = base & 0xFF00_0000;
    let r = (((base >> 16) & 0xFF) * inv + ((tint >> 16) & 0xFF) * tint_pct) / 100;
    let g = (((base >> 8) & 0xFF) * inv + ((tint >> 8) & 0xFF) * tint_pct) / 100;
    let b = ((base & 0xFF) * inv + (tint & 0xFF) * tint_pct) / 100;
    a | (r << 16) | (g << 8) | b
}
