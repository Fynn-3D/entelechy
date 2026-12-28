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
    fn rebuild_static_layer(
        &mut self,
        vw: u32,
        vh: u32,
        s: u32,
        preview_node: Option<&str>,
        gpu_timings: &[(String, f64)],
        now: Option<Moment>,
        theme: InspectorTheme,
        key: StaticLayerKey,
    ) {
        // 1. Reuse or rebuild L0 backdrop (zero recompute on hover/select/preview/timings).
        if self.static_cache.backdrop_key.as_ref() != Some(&key.backdrop) {
            self.rebuild_backdrop_layer(vw, vh, s, theme, key.backdrop.clone());
        }
        let dst = &mut self.static_cache.panel;
        let src = &self.static_cache.backdrop_panel;
        dst.width = vw;
        dst.height = vh;
        dst.centered = false;
        dst.origin = None;
        dst.pixels.resize(src.pixels.len(), 0);
        dst.pixels.copy_from_slice(&src.pixels);

        let pal = theme.palette();
        let active_ai_kernels: HashSet<&str> = match now {
            Some(now) => self
                .ai_kernel_flash
                .iter()
                .filter(|(_, at)| now.since(**at) < AI_NODE_FLASH)
                .map(|(k, _)| k.as_str())
                .collect(),
            None => HashSet::new(),
        };
        self.static_cache.local_hits.clear();
        self.static_cache.local_port_hits.clear();
        self.static_cache.local_edge_hits.clear();
        self.static_cache.pulses.clear();
        self.static_cache.twinkles.clear();
        self.static_cache.orbiters.clear();
        self.static_cache.tooltips.clear();
        self.static_cache.scale = s;
        self.static_cache.theme = theme;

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
        let panel = &mut self.static_cache.panel;

        if self.items.is_empty() {
            let msg = "no graph loaded";
            let (cell_w, _) = hud::glyph_cell();
            let mw = msg.len() as u32 * cell_w * s;
            hud::draw_text_argb(
                panel,
                msg,
                vw.saturating_sub(mw) / 2,
                vh / 2,
                s,
                msg.len(),
                pal.muted,
            );
            self.static_cache.text_scale = s;
            self.static_cache.key = Some(key);
            return;
        }

        let focus_id = self.selected.as_deref().or(self.hovered.as_deref());
        // Precompute focused node + direct upstream/downstream lineage for subtle
        // Houdini-style focus dimming on unrelated nodes in dense graphs.
        let mut lineage_ids: HashSet<&str> = HashSet::new();
        if let Some(fid) = focus_id {
            lineage_ids.insert(fid);
            for sid in &self.selected_set {
                lineage_ids.insert(sid.as_str());
            }
            for e in &self.edges {
                if e.to == fid || self.selected_set.contains(&e.to) {
                    lineage_ids.insert(e.from.as_str());
                }
                if e.from == fid || self.selected_set.contains(&e.from) {
                    lineage_ids.insert(e.to.as_str());
                }
            }
        }
        // Nebula & Ring ALWAYS stay celestial stars across every zoom distance (never boxes);
        // Flow & Seed render crisp frosted-glass DAG cards with port connectors.
        let cosmic_stars = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring);
        let star_near_t = ((self.zoom - 0.48) / 1.05).clamp(0.0, 1.0);
        let ambient_pulse_stride = (self.edges.len() / MAX_AMBIENT_PULSES).max(1);

        // 2. Anti-aliased Bezier edges (tinted by source Field port type) + 24 Hz living pulses.
        for (edge_idx, e) in self.edges.iter().enumerate() {
            let (Some(a), Some(b)) = (self.items.get(e.from_idx), self.items.get(e.to_idx)) else {
                continue;
            };
            let is_in = focus_id == Some(e.to.as_str()) || self.selected_set.contains(&e.to);
            let is_out = focus_id == Some(e.from.as_str()) || self.selected_set.contains(&e.from);
            let is_connected = is_in || is_out;
            let is_hov_edge = self.hovered_edge.as_ref().is_some_and(|he| {
                he.from_node == e.from
                    && he.from_port == e.from_port
                    && he.to_node == e.to
                    && he.to_port == e.to_port
            });
            let ai_edge = (!a.kernel.is_empty() && active_ai_kernels.contains(a.kernel.as_str()))
                || (!b.kernel.is_empty() && active_ai_kernels.contains(b.kernel.as_str()));
            let hero_edge = is_connected || is_hov_edge || e.state || e.is_draft || ai_edge;

            // Semantic Field type tint from the producing output port (`Image` green,
            // `Grid` cyan, `Rows` amber, `Volume` violet) blended harmoniously with theme.
            let port_tint = a
                .out_ports
                .iter()
                .find(|p| p.name == e.from_port)
                .or_else(|| a.out_ports.first())
                .map(|p| port_type_color(&p.norm_ty, pal));

            let col = if is_hov_edge {
                crate::theme::scale_alpha_f32(pal.accent, 0.86)
            } else if e.is_draft {
                crate::theme::scale_alpha_f32(pal.wire_state, 0.64)
            } else if e.state {
                if is_connected {
                    crate::theme::scale_alpha_f32(pal.wire_state, 0.70)
                } else if focus_id.is_none() {
                    crate::theme::scale_alpha_f32(pal.wire_state, 0.48)
                } else {
                    crate::theme::scale_alpha_f32(pal.wire_state_dim, 0.64)
                }
            } else if ai_edge {
                crate::theme::scale_alpha_f32(pal.wire_ai, 0.74)
            } else if is_in {
                let c = port_tint
                    .map(|pt| mix_argb_rgb(pal.wire_in, pt, 55))
                    .unwrap_or(pal.wire_in);
                crate::theme::scale_alpha_f32(c, 0.66)
            } else if is_out {
                let c = port_tint
                    .map(|pt| mix_argb_rgb(pal.wire_out, pt, 55))
                    .unwrap_or(pal.wire_out);
                crate::theme::scale_alpha_f32(c, 0.66)
            } else if focus_id.is_some() {
                crate::theme::scale_alpha_f32(pal.wire_dim, 0.60)
            } else {
                let c = port_tint
                    .map(|pt| mix_argb_rgb(pal.wire_normal, pt, 38))
                    .unwrap_or(pal.wire_normal);
                crate::theme::scale_alpha_f32(c, 0.52)
            };

            let thickness = if is_hov_edge {
                (2.2 * sf).max(2.0)
            } else if hero_edge || e.count > 1 {
                (1.5 * sf).max(1.2)
            } else {
                (1.0 * sf).max(1.0)
            };
            // Fast zero-sqrt Xiaolin-Wu path for non-hero ambient wires keeps 2x Retina pan
            // silky-smooth while hero/focused/state/hovered wires get full analytical capsules.
            let fast_wire = !hero_edge;
            let dashed = e.state || e.is_draft;

            let pulse_rgb = if e.state {
                pal.pulse_state
            } else if ai_edge {
                pal.pulse_ai
            } else if let Some(pt) = port_tint
                && (is_connected || focus_id.is_none())
            {
                (
                    ((pt >> 16) & 0xFF) as u8,
                    ((pt >> 8) & 0xFF) as u8,
                    (pt & 0xFF) as u8,
                )
            } else if is_in {
                pal.pulse_in
            } else if is_out {
                pal.pulse_out
            } else {
                pal.pulse_normal
            };
            let show_pulse =
                hero_edge || (focus_id.is_none() && edge_idx % ambient_pulse_stride == 0);
            let pulse_speed = if ai_edge {
                0.92
            } else if is_connected {
                0.62
            } else if e.state {
                0.44
            } else {
                0.30
            };
            let dual_pulse = is_connected || ai_edge;
            let far_pulse = if cosmic_stars && !is_connected && !ai_edge {
                0.48 + 0.52 * star_near_t
            } else {
                1.0
            };
            let pulse_bright = (if is_connected || ai_edge {
                0.72
            } else if e.state {
                0.50
            } else {
                0.34
            }) * far_pulse;

            if e.from_idx == e.to_idx {
                let (p0, c1, c2, p3) = if self.mode == GraphLayoutMode::Seed {
                    let (wx1, wy1) =
                        find_port_world_pos(a, &e.from_port, PortDirection::Output, self.mode);
                    let (wx2, wy2) =
                        find_port_world_pos(a, &e.to_port, PortDirection::Input, self.mode);
                    let (x1, y1) = to_screen(wx1, wy1);
                    let (x2, y2) = to_screen(wx2, wy2);
                    let bow = (36.0 * eff_scale).clamp(16.0 * sf, 52.0 * sf);
                    let (_, right_x) = (0.0f32, to_screen(a.x + a.w, a.y).0);
                    let side_x = right_x + bow;
                    (
                        (x1, y1),
                        (side_x, y1 - bow * 0.45),
                        (side_x, y2 + bow * 0.45),
                        (x2, y2),
                    )
                } else if self.mode == GraphLayoutMode::Flow {
                    // Route Flow self-loop directly from the producing output socket
                    // (e.g. `strokes`) cleanly over the card top into the input socket (`prev`).
                    let (wx1, wy1) =
                        find_port_world_pos(a, &e.from_port, PortDirection::Output, self.mode);
                    let (wx2, wy2) =
                        find_port_world_pos(a, &e.to_port, PortDirection::Input, self.mode);
                    let (x1, y1) = to_screen(wx1, wy1);
                    let (x2, y2) = to_screen(wx2, wy2);
                    let (_, top_y) = to_screen(a.x, a.y);
                    let lift = (28.0 * eff_scale).clamp(14.0 * sf, 42.0 * sf);
                    let swing = (26.0 * eff_scale).clamp(12.0 * sf, 40.0 * sf);
                    let apex_y = top_y - lift;
                    (
                        (x1, y1),
                        (x1 + swing, apex_y),
                        (x2 - swing, apex_y),
                        (x2, y2),
                    )
                } else {
                    let (x1, y1) = to_screen(a.x + a.w * 0.72, a.y);
                    let (x2, y2) = to_screen(a.x + a.w * 0.28, a.y);
                    let arch = (24.0 * eff_scale).clamp(10.0 * sf, 38.0 * sf);
                    (
                        (x1, y1),
                        (x1 + arch * 0.6, y1 - arch),
                        (x2 - arch * 0.6, y2 - arch),
                        (x2, y2),
                    )
                };
                if cubic_intersects_clip(p0, c1, c2, p3, clip, thickness + 6.0 * sf) {
                    draw_cubic_bezier(panel, clip, p0, c1, c2, p3, col, thickness, true, false);
                    if !e.to_port.is_empty() {
                        let (pts, aabb) = sample_cubic_polyline(p0, c1, c2, p3);
                        self.static_cache.local_edge_hits.push(GraphEdgeHit {
                            from_node: e.from.clone(),
                            from_port: e.from_port.clone(),
                            to_node: e.to.clone(),
                            to_port: e.to_port.clone(),
                            is_state: e.state,
                            is_draft: e.is_draft,
                            aabb,
                            pts,
                        });
                    }
                    if show_pulse {
                        self.static_cache.pulses.push(CachedEdgePulse {
                            curve: PulseCurve::Cubic(p0, c1, c2, p3),
                            rgb: pulse_rgb,
                            bright: pulse_bright,
                            speed: pulse_speed,
                            phase: e.phase,
                            dual: false,
                        });
                    }
                }
                continue;
            }

            match self.mode {
                GraphLayoutMode::Nebula => {
                    let (ax, ay) = to_screen(a.x + a.w * 0.5, a.y + a.h * 0.5);
                    let (bx, by) = to_screen(b.x + b.w * 0.5, b.y + b.h * 0.5);
                    let qx = (ax + bx) * 0.5 + (ay - by) * 0.18;
                    let qy = (ay + by) * 0.5 + (bx - ax) * 0.18;
                    if quad_intersects_clip(
                        (ax, ay),
                        (qx, qy),
                        (bx, by),
                        clip,
                        thickness + 6.0 * sf,
                    ) {
                        draw_quad_bezier(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            col,
                            thickness,
                            dashed,
                            fast_wire,
                        );
                        if !e.to_port.is_empty() {
                            let (pts, aabb) = sample_quad_polyline((ax, ay), (qx, qy), (bx, by));
                            self.static_cache.local_edge_hits.push(GraphEdgeHit {
                                from_node: e.from.clone(),
                                from_port: e.from_port.clone(),
                                to_node: e.to.clone(),
                                to_port: e.to_port.clone(),
                                is_state: e.state,
                                is_draft: e.is_draft,
                                aabb,
                                pts,
                            });
                        }
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Quad((ax, ay), (qx, qy), (bx, by)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Ring => {
                    let (ax, ay) = to_screen(a.x + a.w * 0.5, a.y + a.h * 0.5);
                    let (bx, by) = to_screen(b.x + b.w * 0.5, b.y + b.h * 0.5);
                    let (ox, oy) = to_screen(0.0, 0.0);
                    let mx = (ax + bx) * 0.5;
                    let my = (ay + by) * 0.5;
                    let qx = ox + (mx - ox) * 0.82;
                    let qy = oy + (my - oy) * 0.82;
                    if quad_intersects_clip(
                        (ax, ay),
                        (qx, qy),
                        (bx, by),
                        clip,
                        thickness + 6.0 * sf,
                    ) {
                        draw_quad_bezier(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            col,
                            thickness,
                            dashed,
                            fast_wire,
                        );
                        if !e.to_port.is_empty() {
                            let (pts, aabb) = sample_quad_polyline((ax, ay), (qx, qy), (bx, by));
                            self.static_cache.local_edge_hits.push(GraphEdgeHit {
                                from_node: e.from.clone(),
                                from_port: e.from_port.clone(),
                                to_node: e.to.clone(),
                                to_port: e.to_port.clone(),
                                is_state: e.state,
                                is_draft: e.is_draft,
                                aabb,
                                pts,
                            });
                        }
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Quad((ax, ay), (qx, qy), (bx, by)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Flow => {
                    let (wx1, wy1) =
                        find_port_world_pos(a, &e.from_port, PortDirection::Output, self.mode);
                    let (wx2, wy2) =
                        find_port_world_pos(b, &e.to_port, PortDirection::Input, self.mode);
                    let (x1, y1) = to_screen(wx1, wy1);
                    let (x2, y2) = to_screen(wx2, wy2);
                    let ahead = x2 - x1;
                    let back = ahead <= 6.0 * eff_scale;
                    let reach = if back {
                        (56.0 * eff_scale) + ahead.abs() * 0.24
                    } else {
                        (28.0 * eff_scale).max(ahead * 0.48)
                    };
                    let dip = if back {
                        (48.0 * eff_scale) + (y2 - y1).abs() * 0.2
                    } else {
                        0.0
                    };
                    let c1 = (x1 + reach, y1 + dip);
                    let c2 = (x2 - reach, y2 + dip);
                    if cubic_intersects_clip((x1, y1), c1, c2, (x2, y2), clip, thickness + 6.0 * sf)
                    {
                        draw_cubic_bezier(
                            panel,
                            clip,
                            (x1, y1),
                            c1,
                            c2,
                            (x2, y2),
                            col,
                            thickness,
                            dashed,
                            fast_wire,
                        );
                        if !e.to_port.is_empty() {
                            let (pts, aabb) = sample_cubic_polyline((x1, y1), c1, c2, (x2, y2));
                            self.static_cache.local_edge_hits.push(GraphEdgeHit {
                                from_node: e.from.clone(),
                                from_port: e.from_port.clone(),
                                to_node: e.to.clone(),
                                to_port: e.to_port.clone(),
                                is_state: e.state,
                                is_draft: e.is_draft,
                                aabb,
                                pts,
                            });
                        }
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Cubic((x1, y1), c1, c2, (x2, y2)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Seed => {
                    let (wx1, wy1) =
                        find_port_world_pos(a, &e.from_port, PortDirection::Output, self.mode);
                    let (wx2, wy2) =
                        find_port_world_pos(b, &e.to_port, PortDirection::Input, self.mode);
                    let (x1, y1) = to_screen(wx1, wy1);
                    let (x2, y2) = to_screen(wx2, wy2);
                    let rise = y1 - y2;
                    let back = rise <= 6.0 * eff_scale;
                    let (c1, c2) = if back {
                        let swing = (52.0 * eff_scale) + (x2 - x1).abs() * 0.22 + rise.abs() * 0.16;
                        let reach = (28.0 * eff_scale).max(rise.abs() * 0.35);
                        ((x1 + swing, y1 - reach), (x2 + swing, y2 + reach))
                    } else {
                        let reach = (22.0 * eff_scale).max(rise * 0.48);
                        ((x1, y1 - reach), (x2, y2 + reach))
                    };
                    if cubic_intersects_clip((x1, y1), c1, c2, (x2, y2), clip, thickness + 6.0 * sf)
                    {
                        draw_cubic_bezier(
                            panel,
                            clip,
                            (x1, y1),
                            c1,
                            c2,
                            (x2, y2),
                            col,
                            thickness,
                            dashed,
                            fast_wire,
                        );
                        if !e.to_port.is_empty() {
                            let (pts, aabb) = sample_cubic_polyline((x1, y1), c1, c2, (x2, y2));
                            self.static_cache.local_edge_hits.push(GraphEdgeHit {
                                from_node: e.from.clone(),
                                from_port: e.from_port.clone(),
                                to_node: e.to.clone(),
                                to_port: e.to_port.clone(),
                                is_state: e.state,
                                is_draft: e.is_draft,
                                aabb,
                                pts,
                            });
                        }
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Cubic((x1, y1), c1, c2, (x2, y2)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
            }
        }

        // 3. Node rendering:
        //    - Nebula & Ring: ALWAYS luminous celestial stars (far galaxy vista ->
        //      close-up blazing stellar core + orbital halos + box-free floating labels).
        //    - Flow & Seed: crisp engineering DAG cards with ports and status pips.
        let timings_map: HashMap<&str, f64> =
            if (self.show_labels || self.hovered.is_some()) && !gpu_timings.is_empty() {
                gpu_timings
                    .iter()
                    .map(|(name, ms)| (name.as_str(), *ms))
                    .collect()
            } else {
                HashMap::new()
            };
        let (cell_w, _) = hud::glyph_cell();
        // Match Studio's native `s` text clarity at normal zoom (`>= 0.72`) on Retina
        // displays instead of shrinking to 1x ants; degrade gracefully to half-scale LOD
        // only when genuinely zoomed out.
        let text_scale = if self.zoom >= 0.72 { s } else { (s / 2).max(1) };
        self.static_cache.text_scale = text_scale;
        let t_char_w = cell_w * text_scale;
        let twinkle_stride = (self.items.len() / MAX_AMBIENT_TWINKLES).max(1);
        let mut placed_star_labels: Vec<(i32, i32, i32, i32)> = Vec::new();
        let pv_rgb_u = pal.ok & 0x00FF_FFFF;
        let state_rgb_u = pal.wire_state & 0x00FF_FFFF;

        for (item_idx, it) in self.items.iter().enumerate() {
            let (star_cx, star_cy) = to_screen(it.x + it.w * 0.5, it.y + it.h * 0.5);
            let sw = (it.w * eff_scale).max(10.0 * sf);
            let sh = (it.h * eff_scale).max(10.0 * sf);
            let sx0 = star_cx - sw * 0.5;
            let sy0 = star_cy - sh * 0.5;

            let is_sel = self.selected.as_deref() == Some(it.id.as_str())
                || self.selected_set.contains(&it.id);
            let is_hov = self.hovered.as_deref() == Some(it.id.as_str());
            let is_pv = preview_node == Some(it.id.as_str());
            let is_ai = !it.kernel.is_empty() && active_ai_kernels.contains(it.kernel.as_str());
            let search_active = !self.search_query.is_empty();
            let is_search_hit = search_active && Self::item_matches_query(it, &self.search_query);
            let search_dimmed = search_active && !is_search_hit && !is_sel && !is_hov;
            let lineage_dimmed = !search_active
                && focus_id.is_some()
                && !lineage_ids.contains(it.id.as_str())
                && !is_pv
                && !is_ai
                && it.kind != GraphNodeKind::Draft;
            let dimmed = search_dimmed || lineage_dimmed;

            let proof_badge = self
                .proof_badges
                .get(&it.id)
                .map(|(_, b)| *b)
                .unwrap_or(super::ProofBadge::Unchecked);
            let accent = if is_sel || is_ai || is_search_hit {
                pal.accent
            } else if is_pv {
                pal.ok
            } else if search_dimmed {
                pal.muted
            } else {
                match it.kind {
                    GraphNodeKind::Input => pal.node_input,
                    GraphNodeKind::Output => pal.node_output,
                    GraphNodeKind::Subgraph | GraphNodeKind::Draft => pal.accent,
                    GraphNodeKind::Node if it.is_grad => 0xFFFF_5C9E,
                    GraphNodeKind::Node if it.is_image => pal.ok,
                    GraphNodeKind::Node => pal.node_normal,
                }
            };

            if cosmic_stars {
                let focused = is_sel || is_hov || is_pv || is_ai || is_search_hit;
                let is_sub = it.kind == GraphNodeKind::Subgraph;
                let major = focused
                    || (!search_dimmed
                        && (it.has_memory
                            || matches!(it.kind, GraphNodeKind::Output | GraphNodeKind::Subgraph)));
                // Jewel-like night-sky stars when zoomed out -> radiant close-up stars when zoomed in.
                let zoom_r = (0.72 + self.zoom * 3.15).clamp(1.05, 6.4) * sf;
                let mag_mul = if focused {
                    1.44
                } else if major {
                    1.18
                } else if search_dimmed {
                    0.68
                } else {
                    0.88
                };
                let base_r = zoom_r * mag_mul;
                let hit_half = (base_r * 2.8).max(9.0 * sf).round() as i32;
                let hx0 = (star_cx.round() as i32 - hit_half).max(clip.x0);
                let hy0 = (star_cy.round() as i32 - hit_half).max(clip.y0);
                let hx1 = (star_cx.round() as i32 + hit_half).min(clip.x1);
                let hy1 = (star_cy.round() as i32 + hit_half).min(clip.y1);
                if hx1 <= hx0 || hy1 <= hy0 {
                    continue;
                }
                self.static_cache.local_hits.push(GraphHit {
                    id: it.id.clone(),
                    kind: it.kind,
                    rect: (
                        hx0 as u32,
                        hy0 as u32,
                        (hx1 - hx0) as u32,
                        (hy1 - hy0) as u32,
                    ),
                });

                let rgb = (
                    ((accent >> 16) & 0xFF) as u8,
                    ((accent >> 8) & 0xFF) as u8,
                    (accent & 0xFF) as u8,
                );
                let alpha = if search_dimmed {
                    0.34
                } else if lineage_dimmed {
                    0.52
                } else {
                    0.96
                };
                draw_celestial_star(
                    panel,
                    clip,
                    star_cx,
                    star_cy,
                    base_r,
                    rgb,
                    focused,
                    major,
                    star_near_t,
                    it.has_memory && !search_dimmed,
                    is_sub,
                    is_pv,
                    pv_rgb_u,
                    state_rgb_u,
                    alpha,
                    sf,
                );
                if focused
                    || (major && item_idx % 2 == 0)
                    || (!search_dimmed && item_idx % twinkle_stride == 0)
                {
                    let far_tw = 0.38 + 0.62 * star_near_t;
                    self.static_cache.twinkles.push(CachedTwinkle {
                        x: star_cx,
                        y: star_cy,
                        radius: (base_r * if focused { 2.8 } else { 2.0 })
                            .clamp(2.6 * sf, 32.0 * sf),
                        rgb,
                        intensity: if focused {
                            0.18 * (0.72 + 0.28 * star_near_t)
                        } else if major {
                            0.10 * far_tw
                        } else {
                            0.06 * far_tw
                        },
                        phase: it.phase,
                        speed: if focused { 2.2 } else { 1.7 },
                    });
                }
                if is_sel || is_ai || is_pv || is_search_hit {
                    let ring_r = (base_r * (2.35 + 0.20 * star_near_t) + 2.6 * sf).max(6.0 * sf);
                    self.static_cache.orbiters.push(CachedStarOrbiter {
                        cx: star_cx,
                        cy: star_cy,
                        ring_r,
                        rgb,
                        phase: it.phase,
                        speed: if is_ai { 2.2 } else { 1.15 },
                    });
                }

                // Celestial orbital satellite sockets for native Nebula/Ring editing:
                // Idle stars stay pure deep-space constellations; hovered, selected,
                // draft, or wire-compatible stars reveal glowing orbital port satellites
                // (inputs on left arc, outputs on right arc) for direct drag-to-wire.
                let is_draft = it.kind == GraphNodeKind::Draft;
                let orbit_r = (base_r * 1.55 + 6.5 * sf).clamp(10.0 * sf, 22.0 * sf);
                if is_draft {
                    draw_orbital_ring(
                        panel,
                        clip,
                        star_cx,
                        star_cy,
                        orbit_r,
                        pal.accent & 0x00FF_FFFF,
                        0.76,
                        true,
                        false,
                        sf,
                    );
                }
                let is_hov_port_owner = self
                    .hovered_port
                    .as_ref()
                    .is_some_and(|hp| hp.node_id == it.id);
                let is_drag_anchor_star = self
                    .wire_drag
                    .as_ref()
                    .is_some_and(|d| d.anchor_node == it.id);
                let has_compat_drag_port =
                    self.wire_drag.as_ref().is_some_and(|drag| {
                        drag.anchor_node != it.id
                            && match drag.anchor_dir {
                                PortDirection::Output => it.in_ports.iter().any(|p| {
                                    field_types_compatible(&drag.anchor_norm_ty, &p.norm_ty)
                                }),
                                PortDirection::Input => it.out_ports.iter().any(|p| {
                                    field_types_compatible(&p.norm_ty, &drag.anchor_norm_ty)
                                }),
                            }
                    });
                let show_satellites = (!it.in_ports.is_empty() || !it.out_ports.is_empty())
                    && (is_hov
                        || is_sel
                        || is_draft
                        || is_hov_port_owner
                        || is_drag_anchor_star
                        || has_compat_drag_port);
                if show_satellites {
                    if !is_draft {
                        draw_orbital_ring(
                            panel,
                            clip,
                            star_cx,
                            star_cy,
                            orbit_r,
                            accent & 0x00FF_FFFF,
                            if has_compat_drag_port { 0.42 } else { 0.22 },
                            false,
                            false,
                            sf,
                        );
                    }
                    let sat_r = (2.6 * sf).clamp(2.2 * sf, 4.2 * sf);
                    for (ports, dir) in [
                        (&it.in_ports, PortDirection::Input),
                        (&it.out_ports, PortDirection::Output),
                    ] {
                        let count = ports.len();
                        for (p_idx, p) in ports.iter().enumerate() {
                            let (psx, psy) =
                                star_satellite_pos(star_cx, star_cy, orbit_r, p_idx, count, dir);
                            if psx < clip.x0 as f32 - 12.0 * sf
                                || psx > clip.x1 as f32 + 12.0 * sf
                                || psy < clip.y0 as f32 - 12.0 * sf
                                || psy > clip.y1 as f32 + 12.0 * sf
                            {
                                continue;
                            }
                            self.static_cache.local_port_hits.push(GraphPortHit {
                                node_id: it.id.clone(),
                                port: p.name.clone(),
                                ty: p.ty.clone(),
                                norm_ty: p.norm_ty.clone(),
                                direction: dir,
                                is_draft,
                                bound: p.bound,
                                is_state: p.is_state,
                                cx: psx,
                                cy: psy,
                            });

                            let is_hov_port = self.hovered_port.as_ref().is_some_and(|hp| {
                                hp.node_id == it.id && hp.port == p.name && hp.direction == dir
                            });
                            let (is_compat_target, is_dim_target, is_drag_anchor) =
                                if let Some(drag) = &self.wire_drag {
                                    let same_anchor = drag.anchor_node == it.id
                                        && drag.anchor_port == p.name
                                        && drag.anchor_dir == dir;
                                    if same_anchor {
                                        (false, false, true)
                                    } else if drag.anchor_dir != dir
                                        && field_types_compatible(&drag.anchor_norm_ty, &p.norm_ty)
                                        && (drag.anchor_node != it.id
                                            || (drag.anchor_is_draft && is_draft)
                                            || (!drag.anchor_is_draft
                                                && !is_draft
                                                && (dir != PortDirection::Input || p.bound)))
                                    {
                                        (true, false, false)
                                    } else {
                                        (false, true, false)
                                    }
                                } else {
                                    (false, false, false)
                                };

                            let mut sock_col = port_type_color(&p.norm_ty, pal);
                            if p.is_state {
                                sock_col = pal.accent;
                            }
                            if is_dim_target {
                                sock_col = (sock_col & 0x00FF_FFFF) | 0x3600_0000;
                            }
                            let hollow = dir == PortDirection::Input && !p.bound;
                            let r = if is_hov_port || is_drag_anchor {
                                sat_r * 1.48
                            } else if is_compat_target {
                                sat_r * 1.35
                            } else {
                                sat_r
                            };
                            if is_hov_port || is_compat_target || is_drag_anchor {
                                let srgb = (
                                    ((sock_col >> 16) & 0xFF) as u8,
                                    ((sock_col >> 8) & 0xFF) as u8,
                                    (sock_col & 0xFF) as u8,
                                );
                                draw_radial_glow_step(
                                    panel,
                                    clip,
                                    psx,
                                    psy,
                                    r * 2.6,
                                    srgb,
                                    if is_compat_target { 0.48 } else { 0.36 },
                                    1,
                                );
                            }
                            draw_port_socket(
                                panel,
                                clip,
                                psx,
                                psy,
                                r,
                                sock_col,
                                pal.cosmos_bg,
                                hollow,
                                sf,
                            );
                            if is_hov_port {
                                let dir_tag = match dir {
                                    PortDirection::Input => "in",
                                    PortDirection::Output => "out",
                                };
                                self.static_cache.tooltips.push(CachedStarTooltip {
                                    cx: psx,
                                    cy: psy,
                                    base_r: r + 2.0 * sf,
                                    label: format!("{} ({dir_tag}: {})", p.name, p.ty),
                                    sub: p
                                        .source_label
                                        .as_deref()
                                        .map(|src| format!("<- {src}"))
                                        .unwrap_or_default(),
                                    lbl_col: pal.ivory,
                                    border_col: sock_col,
                                });
                            }
                        }
                    }
                }

                // Toggleable node names (`self.show_labels`), with HOVER ALWAYS visible:
                // - ON: focused stars show floating cosmic labels in L2, and non-focused
                //   stars show box-free star-chart names with collision avoidance.
                // - OFF: pure uninterrupted celestial sky & nebula; hovering any star
                //   still immediately reveals its name.
                let show_focus_tip = is_hov || (self.show_labels && focused);
                if show_focus_tip || (self.show_labels && self.zoom >= 0.25 && !search_dimmed) {
                    let sub_line = if let Some(&ms) = timings_map.get(it.id.as_str()) {
                        format!("{ms:.2}ms · {}", it.sub)
                    } else {
                        it.sub.clone()
                    };
                    if show_focus_tip {
                        let lbl_col = if is_sel || is_ai || is_search_hit {
                            pal.accent
                        } else if is_pv {
                            pal.ok
                        } else {
                            pal.ivory
                        };
                        let border_col = if is_sel || is_ai || is_search_hit {
                            pal.accent
                        } else if is_pv {
                            pal.ok
                        } else {
                            accent
                        };
                        self.static_cache.tooltips.push(CachedStarTooltip {
                            cx: star_cx,
                            cy: star_cy,
                            base_r: base_r * (1.25 + 0.25 * star_near_t),
                            label: it.label.clone(),
                            sub: if self.zoom >= 0.60 || is_hov {
                                sub_line
                            } else {
                                String::new()
                            },
                            lbl_col,
                            border_col,
                        });
                    } else {
                        let max_chars = if self.zoom >= 0.90 {
                            22
                        } else if self.zoom >= 0.50 {
                            16
                        } else {
                            13
                        };
                        let lbl_cols = it.label.chars().count().min(max_chars);
                        let lw = lbl_cols as u32 * t_char_w;
                        let lx = (star_cx.round() as i32 - (lw / 2) as i32).clamp(
                            clip.x0 + 2 * s as i32,
                            (clip.x1 - lw as i32 - 2 * s as i32).max(clip.x0),
                        );
                        let ly = (star_cy + base_r * (1.65 + 0.35 * star_near_t) + 4.0 * sf).round()
                            as i32;
                        let show_sub = self.zoom >= 0.86 && !sub_line.is_empty();
                        let lh = if show_sub {
                            17 * text_scale
                        } else {
                            8 * text_scale
                        } as i32;
                        let pad_x = if self.zoom < 0.50 { 5 } else { 3 } * s as i32;
                        let pad_y = if self.zoom < 0.50 { 3 } else { 1 } * s as i32;
                        let lrect = (
                            lx - pad_x,
                            ly - pad_y,
                            lx + lw as i32 + pad_x,
                            ly + lh + pad_y,
                        );
                        let overlaps = placed_star_labels.iter().any(|&(ax0, ay0, ax1, ay1)| {
                            lrect.0 < ax1 && lrect.2 > ax0 && lrect.1 < ay1 && lrect.3 > ay0
                        });
                        if !overlaps
                            && ly >= clip.y0
                            && ly + lh <= clip.y1
                            && lx + lw as i32 <= clip.x1
                        {
                            placed_star_labels.push(lrect);
                            let shadow = 0xCC05_070C;
                            let title_col = if major {
                                pal.ivory
                            } else if self.zoom < 0.50 {
                                pal.muted
                            } else {
                                pal.text
                            };
                            hud::draw_text_argb(
                                panel,
                                &it.label,
                                (lx + text_scale as i32) as u32,
                                (ly + text_scale as i32) as u32,
                                text_scale,
                                lbl_cols,
                                shadow,
                            );
                            hud::draw_text_argb(
                                panel, &it.label, lx as u32, ly as u32, text_scale, lbl_cols,
                                title_col,
                            );
                            if show_sub {
                                let sub_cols = sub_line.chars().count().min(max_chars);
                                let sw_u = sub_cols as u32 * t_char_w;
                                let sub_x = (star_cx.round() as i32 - (sw_u / 2) as i32).clamp(
                                    clip.x0 + 2 * s as i32,
                                    (clip.x1 - sw_u as i32 - 2 * s as i32).max(clip.x0),
                                );
                                let sub_y = ly + (9 * text_scale) as i32;
                                hud::draw_text_argb(
                                    panel,
                                    &sub_line,
                                    (sub_x + text_scale as i32) as u32,
                                    (sub_y + text_scale as i32) as u32,
                                    text_scale,
                                    sub_cols,
                                    shadow,
                                );
                                hud::draw_text_argb(
                                    panel,
                                    &sub_line,
                                    sub_x as u32,
                                    sub_y as u32,
                                    text_scale,
                                    sub_cols,
                                    pal.muted,
                                );
                            }
                        }
                    }
                }
                continue;
            }

            let rx0 = sx0.round() as i32;
            let ry0 = sy0.round() as i32;
            let rx1 = (sx0 + sw).round() as i32;
            let ry1 = (sy0 + sh).round() as i32;
            if rx1 <= clip.x0 || rx0 >= clip.x1 || ry1 <= clip.y0 || ry0 >= clip.y1 {
                continue;
            }

            let base_fill = if is_sel || is_search_hit {
                pal.graph_card_sel
            } else if is_hov {
                pal.graph_card_hover
            } else {
                pal.graph_card_fill
            };
            // Seamless frosted-glass breathing opacity: stays legible at 0% sheer Studio
            // while letting the 3D viewport and underlying wires gently breathe through.
            let glass_t = f32::from(self.glass_alpha_scale) / 255.0;
            let card_alpha = if is_sel || is_hov || is_search_hit {
                0.70 + 0.24 * glass_t
            } else if dimmed {
                0.34 + 0.26 * glass_t
            } else {
                0.54 + 0.34 * glass_t
            };
            let fill = crate::theme::scale_alpha_f32(base_fill, card_alpha);

            let hx0 = rx0.max(clip.x0) as u32;
            let hy0 = ry0.max(clip.y0) as u32;
            let hx1 = rx1.min(clip.x1) as u32;
            let hy1 = ry1.min(clip.y1) as u32;
            if hx1 > hx0 && hy1 > hy0 {
                self.static_cache.local_hits.push(GraphHit {
                    id: it.id.clone(),
                    kind: it.kind,
                    rect: (hx0, hy0, hx1 - hx0, hy1 - hy0),
                });
            }

            if is_sel || is_pv || is_ai || is_search_hit || (!dimmed && it.has_memory) {
                let glow_rgb = if is_pv && !is_sel && !is_search_hit {
                    pal.wisp_image
                } else {
                    pal.wisp_accent
                };
                let glow_r = (sw.max(sh) * 0.68).max(18.0 * sf);
                let base_int = if is_sel || is_ai || is_search_hit {
                    0.20
                } else if is_pv {
                    0.15
                } else {
                    0.08
                };
                draw_radial_glow_step(panel, clip, star_cx, star_cy, glow_r, glow_rgb, base_int, 2);
                if is_sel || is_pv || is_ai || item_idx % twinkle_stride == 0 {
                    self.static_cache.twinkles.push(CachedTwinkle {
                        x: star_cx,
                        y: star_cy,
                        radius: glow_r * 0.58,
                        rgb: glow_rgb,
                        intensity: base_int * 0.45,
                        phase: it.phase,
                        speed: 2.2,
                    });
                }
            }

            // Soft exterior L-shaped glass drop shadow (avoids double-blending
            // behind the translucent card interior and saves ~95% shadow fills).
            let sh_off = (2 * s) as i32;
            let sh_col = if dimmed { 0x1600_0000 } else { 0x2E00_0000 };
            blend_clipped_rect(panel, clip, rx1, ry0 + sh_off, rx1 + sh_off, ry1, sh_col);
            blend_clipped_rect(
                panel,
                clip,
                rx0 + sh_off,
                ry1,
                rx1 + sh_off,
                ry1 + sh_off,
                sh_col,
            );

            // Single-pass disjoint frosted-glass header mist + card body so every
            // pixel inside a card is alpha-blended at most once.
            let card_h_px = (ry1 - ry0).max(0);
            let hdr_band_h = ((22.0 * eff_scale).round() as i32).min(card_h_px / 2);
            if hdr_band_h >= (12 * s) as i32
                && (!it.in_ports.is_empty() || !it.out_ports.is_empty())
            {
                let hdr_tint = if is_sel || is_search_hit {
                    (accent & 0x00FF_FFFF) | 0x2200_0000
                } else {
                    0x1E00_0000
                };
                let hdr_fill = blend_word(fill, hdr_tint);
                blend_clipped_rect(panel, clip, rx0, ry0, rx1, ry0 + hdr_band_h, hdr_fill);
                blend_clipped_rect(panel, clip, rx0, ry0 + hdr_band_h, rx1, ry1, fill);
            } else {
                blend_clipped_rect(panel, clip, rx0, ry0, rx1, ry1, fill);
            }

            // Left tapered semantic energy bar + tapered glass top/bottom filaments
            // (zero harsh 4-sided box frames at rest; drafts keep unmistakable dashed outline).
            let stripe_w = (2 * s).max(1) as i32;
            let stripe_col = if dimmed {
                crate::theme::scale_alpha(accent, 1, 2)
            } else {
                accent
            };
            draw_tapered_v_clipped(panel, clip, rx0, ry0, stripe_w, ry1, stripe_col);

            if it.kind == GraphNodeKind::Draft {
                draw_dashed_rect(panel, clip, rx0, ry0, rx1, ry1, s as i32, accent);
            } else {
                let top_fil = if is_sel || is_ai || is_search_hit {
                    accent
                } else if is_pv {
                    pal.ok
                } else if is_hov {
                    (accent & 0x00FF_FFFF) | 0xB800_0000
                } else if dimmed {
                    (accent & 0x00FF_FFFF) | 0x1C00_0000
                } else {
                    (accent & 0x00FF_FFFF) | 0x3800_0000
                };
                let bot_fil = if is_sel || is_pv || is_ai || is_hov {
                    (top_fil & 0x00FF_FFFF) | 0x7000_0000
                } else {
                    0x18FF_FFFF
                };
                draw_tapered_h_clipped(panel, clip, rx0 + stripe_w, ry0, rx1, s as i32, top_fil);
                draw_tapered_h_clipped(
                    panel,
                    clip,
                    rx0 + stripe_w,
                    ry1 - s as i32,
                    rx1,
                    s as i32,
                    bot_fil,
                );
            }

            // Render interactive typed port sockets (`Flow`: left/right rows, `Seed`: bottom/top)
            // and register zero-alloc canvas-local socket hit anchors.
            let is_draft = it.kind == GraphNodeKind::Draft;
            let show_port_names = self.mode == GraphLayoutMode::Flow
                && eff_scale >= 0.45 * sf
                && (self.show_labels || is_hov || is_sel || is_draft);
            let show_seed_port_names = self.mode == GraphLayoutMode::Seed
                && self.zoom >= 0.58
                && (is_hov || is_sel || is_draft);
            let sock_r = (3.1 * eff_scale.clamp(0.65 * sf, 1.45 * sf)).clamp(2.2 * sf, 5.2 * sf);
            let card_mid_x = (rx0 + rx1) / 2;

            for (ports, dir) in [
                (&it.in_ports, PortDirection::Input),
                (&it.out_ports, PortDirection::Output),
            ] {
                let count = ports.len();
                for (p_idx, p) in ports.iter().enumerate() {
                    let (pwx, pwy) = port_world_pos(it, p_idx, count, dir, self.mode);
                    let (psx, psy) = to_screen(pwx, pwy);
                    if psx < clip.x0 as f32 - 12.0 * sf
                        || psx > clip.x1 as f32 + 12.0 * sf
                        || psy < clip.y0 as f32 - 12.0 * sf
                        || psy > clip.y1 as f32 + 12.0 * sf
                    {
                        continue;
                    }

                    self.static_cache.local_port_hits.push(GraphPortHit {
                        node_id: it.id.clone(),
                        port: p.name.clone(),
                        ty: p.ty.clone(),
                        norm_ty: p.norm_ty.clone(),
                        direction: dir,
                        is_draft,
                        bound: p.bound,
                        is_state: p.is_state,
                        cx: psx,
                        cy: psy,
                    });

                    let is_hov_port = self.hovered_port.as_ref().is_some_and(|hp| {
                        hp.node_id == it.id && hp.port == p.name && hp.direction == dir
                    });
                    let (is_compat_target, is_dim_target, is_drag_anchor) =
                        if let Some(drag) = &self.wire_drag {
                            let same_anchor = drag.anchor_node == it.id
                                && drag.anchor_port == p.name
                                && drag.anchor_dir == dir;
                            if same_anchor {
                                (false, false, true)
                            } else if drag.anchor_dir != dir
                                && field_types_compatible(&drag.anchor_norm_ty, &p.norm_ty)
                                && (drag.anchor_node != it.id
                                    || (drag.anchor_is_draft && is_draft)
                                    || (!drag.anchor_is_draft
                                        && !is_draft
                                        && (dir != PortDirection::Input || p.bound)))
                            {
                                (true, false, false)
                            } else {
                                (false, true, false)
                            }
                        } else {
                            (false, false, false)
                        };

                    let mut sock_col = port_type_color(&p.norm_ty, pal);
                    if p.is_state {
                        sock_col = pal.accent;
                    }
                    if is_dim_target {
                        sock_col = (sock_col & 0x00FF_FFFF) | 0x3A00_0000;
                    }
                    let hollow = dir == PortDirection::Input && !p.bound;
                    let r = if is_hov_port || is_drag_anchor {
                        sock_r * 1.45
                    } else if is_compat_target {
                        sock_r * 1.32
                    } else {
                        sock_r
                    };

                    if is_hov_port || is_compat_target || is_drag_anchor {
                        let rgb = (
                            ((sock_col >> 16) & 0xFF) as u8,
                            ((sock_col >> 8) & 0xFF) as u8,
                            (sock_col & 0xFF) as u8,
                        );
                        draw_radial_glow_step(
                            panel,
                            clip,
                            psx,
                            psy,
                            r * 2.4,
                            rgb,
                            if is_compat_target { 0.42 } else { 0.34 },
                            1,
                        );
                    }
                    draw_port_socket(panel, clip, psx, psy, r, sock_col, pal.flow_bg, hollow, sf);

                    if show_port_names {
                        let lbl_y = (psy.round() as i32) - (4 * text_scale) as i32;
                        if lbl_y >= clip.y0 && lbl_y + (8 * text_scale) as i32 <= clip.y1 {
                            let p_col = if is_hov_port || is_compat_target {
                                pal.ivory
                            } else if hollow {
                                pal.accent
                            } else {
                                pal.muted
                            };
                            match dir {
                                PortDirection::Input => {
                                    let lx = rx0 + stripe_w + (4 * s) as i32;
                                    let max_x = if it.out_ports.is_empty() {
                                        rx1 - (4 * s) as i32
                                    } else {
                                        card_mid_x - (2 * s) as i32
                                    };
                                    if lx >= clip.x0 && max_x > lx + t_char_w as i32 {
                                        let cols =
                                            ((max_x - lx) as u32 / t_char_w).min(10) as usize;
                                        if cols >= 2 {
                                            hud::draw_text_argb(
                                                panel,
                                                &p.name,
                                                lx as u32,
                                                lbl_y as u32,
                                                text_scale,
                                                cols,
                                                p_col,
                                            );
                                        }
                                    }
                                }
                                PortDirection::Output => {
                                    let min_x = if it.in_ports.is_empty() {
                                        rx0 + stripe_w + (4 * s) as i32
                                    } else {
                                        card_mid_x + (2 * s) as i32
                                    };
                                    let right_x = rx1 - (5 * s) as i32;
                                    if right_x > min_x + t_char_w as i32 && right_x <= clip.x1 {
                                        let max_cols =
                                            ((right_x - min_x) as u32 / t_char_w).min(10) as usize;
                                        let draw_cols = p.name.chars().count().min(max_cols);
                                        if draw_cols >= 2 {
                                            let lx = right_x - (draw_cols as u32 * t_char_w) as i32;
                                            if lx >= clip.x0 {
                                                hud::draw_text_argb(
                                                    panel,
                                                    &p.name,
                                                    lx as u32,
                                                    lbl_y as u32,
                                                    text_scale,
                                                    draw_cols,
                                                    p_col,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if show_seed_port_names {
                        // Compact Seed-mode port tags tucked just outside top/bottom sockets
                        // when hovering, selecting, or wiring a draft node.
                        let slot_w = (sw / count.max(1) as f32) as u32;
                        let max_cols =
                            (slot_w.saturating_sub(2 * s) / t_char_w).clamp(2, 7) as usize;
                        let draw_cols = p.name.chars().count().min(max_cols);
                        let lw = (draw_cols as u32) * t_char_w;
                        let lx = (psx.round() as i32 - (lw / 2) as i32).clamp(
                            clip.x0 + s as i32,
                            (clip.x1 - lw as i32 - s as i32).max(clip.x0),
                        );
                        let ly = match dir {
                            PortDirection::Input => (psy + r + 2.0 * sf).round() as i32,
                            PortDirection::Output => {
                                (psy - r - (8 * text_scale) as f32 - 2.0 * sf).round() as i32
                            }
                        };
                        if draw_cols >= 2
                            && ly >= clip.y0
                            && ly + (8 * text_scale) as i32 <= clip.y1
                            && lx + lw as i32 <= clip.x1
                        {
                            let p_col = if is_hov_port || is_compat_target {
                                pal.ivory
                            } else if hollow {
                                pal.accent
                            } else {
                                pal.muted
                            };
                            hud::draw_text_argb(
                                panel, &p.name, lx as u32, ly as u32, text_scale, draw_cols, p_col,
                            );
                        }
                    }

                    if is_hov_port {
                        let dir_tag = match dir {
                            PortDirection::Input => "in",
                            PortDirection::Output => "out",
                        };
                        let tag = format!("{} ({dir_tag}: {})", p.name, p.ty);
                        self.static_cache.tooltips.push(CachedStarTooltip {
                            cx: psx,
                            cy: psy,
                            base_r: r + 2.0 * sf,
                            label: tag,
                            sub: p
                                .source_label
                                .as_deref()
                                .map(|src| format!("<- {src}"))
                                .unwrap_or_default(),
                            lbl_col: pal.ivory,
                            border_col: sock_col,
                        });
                    }
                }
            }

            // Luminous anti-aliased jewel status indicator dots on top-right corner:
            // (`pv` emerald, `proof` emerald/amber, `grad` rose-magenta, `stop_grad` gold,
            // `<~` state accent, `img` soft green).
            let dot_r = (2.1 * sf).clamp(1.6, 4.2);
            let mut dot_x = rx1 as f32 - 5.5 * sf;
            let dot_y = ry0 as f32 + 5.5 * sf;
            if is_pv && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf {
                draw_glow_dot(panel, clip, dot_x, dot_y, dot_r, pal.ok);
                dot_x -= 6.5 * sf;
            }
            if proof_badge != super::ProofBadge::Unchecked
                && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf
            {
                let pcol = match proof_badge {
                    super::ProofBadge::Proved => pal.ok,
                    super::ProofBadge::Caution => pal.node_output,
                    super::ProofBadge::Unchecked => pal.muted,
                };
                draw_glow_dot(panel, clip, dot_x, dot_y, dot_r * 1.05, pcol);
                dot_x -= 6.5 * sf;
            }
            if it.is_grad && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf {
                draw_glow_dot(panel, clip, dot_x, dot_y, dot_r * 1.05, 0xFFFF_5C9E);
                dot_x -= 6.5 * sf;
            }
            if it.has_stop_grad && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf {
                draw_glow_dot(panel, clip, dot_x, dot_y, dot_r * 0.9, pal.node_output);
                dot_x -= 6.5 * sf;
            }
            if it.has_memory && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf {
                draw_glow_dot(panel, clip, dot_x, dot_y, dot_r, pal.accent);
                dot_x -= 6.5 * sf;
            }
            if it.is_image
                && it.kind == GraphNodeKind::Node
                && !is_pv
                && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf
            {
                draw_glow_dot(
                    panel,
                    clip,
                    dot_x,
                    dot_y,
                    dot_r * 0.85,
                    (pal.ok & 0x00FF_FFFF) | 0xA600_0000,
                );
            }

            // Text rendering respects `self.show_labels` across all 4 modes; hovered
            // cards ALWAYS show their node name (inline when card fits, or as a
            // topmost floating tooltip when zoomed out / labels hidden).
            let card_w_u = (rx1 - rx0).max(0) as u32;
            let card_h_u = (ry1 - ry0).max(0) as u32;
            let tx_i = rx0 + stripe_w + (3 * s) as i32;
            let ty1_i = ry0 + (4 * s) as i32;
            let right_limit = rx1.min(clip.x1) - (3 * s) as i32;
            let card_text_fits = card_w_u >= t_char_w * 3
                && card_h_u >= 11 * text_scale
                && tx_i >= clip.x0
                && right_limit > tx_i + t_char_w as i32
                && ty1_i >= clip.y0
                && ty1_i + (8 * text_scale) as i32 <= clip.y1;
            let mut drew_inline_label = false;
            if (self.show_labels || is_hov) && card_text_fits {
                drew_inline_label = true;
                let tx = tx_i as u32;
                let avail_cols = ((right_limit - tx_i) as u32 / t_char_w).max(2) as usize;
                let title_col = if is_sel || is_ai {
                    pal.accent
                } else if is_pv || is_hov {
                    pal.ivory
                } else if dimmed {
                    pal.muted
                } else {
                    pal.text
                };
                hud::draw_text_argb(
                    panel,
                    &it.label,
                    tx,
                    ty1_i as u32,
                    text_scale,
                    avail_cols,
                    title_col,
                );
                let ty2_i = ry0 + (14 * text_scale) as i32;
                if card_h_u >= 21 * text_scale
                    && ty2_i >= clip.y0
                    && ty2_i + (8 * text_scale) as i32 <= clip.y1
                {
                    let sub_col = if is_pv { pal.ok } else { pal.muted };
                    if let Some(&ms) = timings_map.get(it.id.as_str()) {
                        let sub_txt = format!("{:.2}ms · {}", ms, it.sub);
                        hud::draw_text_argb(
                            panel,
                            &sub_txt,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            sub_col,
                        );
                    } else {
                        hud::draw_text_argb(
                            panel,
                            &it.sub,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            sub_col,
                        );
                    }
                }
            }
            if is_hov && !drew_inline_label {
                let sub_line = if let Some(&ms) = timings_map.get(it.id.as_str()) {
                    format!("{ms:.2}ms · {}", it.sub)
                } else {
                    it.sub.clone()
                };
                self.static_cache.tooltips.push(CachedStarTooltip {
                    cx: star_cx,
                    cy: star_cy,
                    base_r: (sh * 0.32).max(4.0 * sf),
                    label: it.label.clone(),
                    sub: sub_line,
                    lbl_col: if is_sel || is_ai {
                        pal.accent
                    } else if is_pv {
                        pal.ok
                    } else {
                        pal.ivory
                    },
                    border_col: accent,
                });
            }
        }

        self.static_cache.key = Some(key);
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

fn port_world_pos(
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

fn find_port_world_pos(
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

fn sample_quad_polyline(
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

fn star_satellite_pos(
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

fn sample_cubic_polyline(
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
fn draw_port_socket(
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
fn draw_dashed_rect(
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
fn draw_polyline_highlight(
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
