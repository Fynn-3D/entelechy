//! Static L1 layer rasterization for [GraphCanvas] (world grid, constellation
//! edges, node cards, port sockets, badges, and subgraph frames).

use super::super::ProofBadge;
use super::*;

impl GraphCanvas {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebuild_static_layer(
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
                .unwrap_or(ProofBadge::Unchecked);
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
            if proof_badge != ProofBadge::Unchecked && dot_x > (rx0 + stripe_w) as f32 + 4.0 * sf {
                let pcol = match proof_badge {
                    ProofBadge::Proved => pal.ok,
                    ProofBadge::Caution => pal.node_output,
                    ProofBadge::Unchecked => pal.muted,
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
}
