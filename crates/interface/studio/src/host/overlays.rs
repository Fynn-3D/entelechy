//! Studio overlay cache key computation, rasterization, partial dirty-row
//! tracking, and pixel buffer composition shared by Native Player and WebAssembly.

use super::*;

impl StudioHost {
    /// Refreshes the command palette / toast overlay panel. Returns `true` if
    /// the cached panel changed.
    pub fn refresh_cmd_overlay(
        &mut self,
        session: &Session,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> bool {
        if !self.is_active(suppressed) {
            return self.cmd_overlay.take().is_some();
        }
        self.cmd.tick_toast();
        if !self.cmd.is_open() && self.cmd.active_toast().is_none() {
            return self.cmd_overlay.take().is_some();
        }
        let st = session.stage_status();
        let key = CmdOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            cmd_rev: self.cmd.revision(),
            focused_branch: st.focused_branch,
            stage_page: st.page,
            total_branches: st.total_branches,
        };
        if self.cmd_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return false;
        }
        self.cmd_overlay = self
            .cmd
            .render_panel(session, win_w, win_h, scale_px)
            .map(|p| (key, p));
        true
    }

    /// Refreshes the Studio Inspector overlay panel using:
    /// - Fast-Path 1: living graph animation tick (24 Hz docked; 12 Hz maximized on WASM)
    /// - Fast-Path 2: pure graph canvas interaction (pan / zoom / node drag / hover)
    /// - Full render + exact same-size row-diffing partial dirty-row detector
    ///   (cuts GPU upload bandwidth 10×–70× on hovers, slider scrubs, and drags!)
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_inspector_overlay(
        &mut self,
        session: &mut Session,
        play: &mut Play,
        mut proto: ProtocolStatus,
        backend_label: &str,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        now_s: f64,
    ) {
        if !self.is_active(suppressed) {
            self.inspector_overlay = None;
            self.inspector_prev_pixels.clear();
            self.inspector_prev_dims = (0, 0);
            self.inspector_dirty_rows = None;
            play.set_selected_node(None);
            play.set_telemetry_active(session, false);
            return;
        }
        self.inspector.tick();
        {
            let selected_node_str = self.inspector.selected_graph_node();
            if play.attention().selected_node() != selected_node_str {
                play.set_selected_node(selected_node_str.map(str::to_owned));
            }
        }
        let mentions_rev = play.mentions_revision();
        if mentions_rev != self.last_mentions_rev {
            self.last_mentions_rev = mentions_rev;
            self.inspector.sync_mentions(play.attention().mentions());
        }
        play.set_telemetry_active(session, self.inspector.wants_debug_telemetry());

        let host_now = play.now();
        let st = session.stage_status();
        let active_u = active_universe_cow(session, &st.focused_branch);
        if self.inspector.session_universe() != Some(active_u) {
            self.inspector
                .set_session_universe(Some(active_u.to_owned()));
        }
        let selected_node_sig = fnv_opt_str(self.inspector.selected_graph_node());

        let online_now = play.online_agents();
        let busy_rec = play
            .attention()
            .mentions()
            .iter()
            .rev()
            .find(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
                    && m.universe
                        .as_deref()
                        .unwrap_or("main")
                        .eq_ignore_ascii_case(active_u)
            })
            .or_else(|| {
                play.attention().mentions().iter().rev().find(|m| {
                    m.role == play::attention::MentionRole::Human
                        && m.status == play::attention::MentionStatus::Working
                })
            });
        let busy_agent_ref: Option<&str> = if let Some(rec) = busy_rec {
            Some(rec.claimed_by.as_deref().unwrap_or(rec.target.as_str()))
        } else {
            online_now
                .iter()
                .find(|a| a.active_intent.is_some())
                .map(|a| a.name.as_str())
        };
        let working_tick = if busy_agent_ref.is_some() || play.attention().has_active_mentions() {
            (host_now * 4.0) as u64
        } else {
            0
        };
        let mut stroke_count = 0u64;
        let mut active_strokes_sig = 0xcbf2_9ce4_8422_2325u64;
        for s in play.attention().strokes() {
            if s.matches_universe(Some(active_u)) {
                stroke_count += 1;
                active_strokes_sig = fnv_bytes(active_strokes_sig, &s.id.to_le_bytes());
            }
        }
        active_strokes_sig ^= stroke_count;

        let mut agents_sig = 0xcbf2_9ce4_8422_2325u64
            ^ (online_now.len() as u64)
            ^ (u64::from(proto.agent_running) << 32);
        for agent in &online_now {
            agents_sig = fnv_bytes(agents_sig, agent.name.as_bytes());
        }
        if let Some(busy) = busy_agent_ref {
            agents_sig = fnv_bytes(agents_sig ^ 0x55AA, busy.as_bytes());
        }
        let scene_sig = session
            .capsule_trust()
            .map(|t| fnv_opt_str(Some(t.title.as_str())))
            .or_else(|| session.graph().map(|g| fnv_opt_str(Some(g.name.as_str()))))
            .unwrap_or(0)
            ^ session.graph().map_or(0, |g| std::ptr::from_ref(g) as u64)
            ^ u64::from(session.last_report().is_some());
        let param_count = session.graph().map_or(0, |g| g.params.len());
        let mut overrides_sig = 0xcbf2_9ce4_8422_2325u64 ^ (session.params().len() as u64);
        for (k, v) in session.params() {
            overrides_sig = fnv_bytes(overrides_sig, k.as_bytes());
            overrides_sig = fnv_value(overrides_sig, v);
        }
        let capsule_sig = session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .or_else(|| {
                session
                    .forked_from()
                    .map(|h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])) ^ 1)
            })
            .unwrap_or(0);
        let ms_tenths = self.frame_ms.map(|m| (m * 10.0).round() as u32);
        let debug_tick = if self.inspector.wants_debug_telemetry() {
            (now_s * 4.0) as u64
        } else {
            0
        };
        let graph_anim_hz = if cfg!(target_arch = "wasm32") && self.inspector.is_maximized() {
            12.0
        } else {
            24.0
        };
        let graph_tick = if self.inspector.wants_graph_animation() && !play.paused() {
            (now_s * graph_anim_hz) as u64
        } else if self.inspector.wants_seam_breathing() && !play.paused() {
            (now_s * 15.0) as u64
        } else {
            0
        };
        let preview_sig = fnv_opt_str(play.preview_node().map(|n| n.0.as_ref()));
        let pen_active = play.pen_active();
        let pen_color_idx = match play.pen_color() {
            PenColor::Crimson => 0,
            PenColor::Gold => 1,
            PenColor::Cyan => 2,
            PenColor::Emerald => 3,
        };
        let stage_branch_sig = fnv_opt_str(st.focused_branch.as_deref());
        let stage_worlds = st.total_branches.max(1);
        let next_vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
        let vp_changed = next_vp != self.last_backdrop_vp;
        self.last_backdrop_vp = next_vp;
        let out_sz = play.output_size();
        if out_sz != (0, 0) {
            self.last_output_size = out_sz;
        }
        // Keep panned Backdrop gently inside bounds after OS window resize or Overlay<->Split switch.
        if vp_changed
            && !self.backdrop.is_identity()
            && next_vp.width > 0
            && next_vp.height > 0
            && self.backdrop_glide.is_none()
        {
            let clamped =
                self.backdrop
                    .clamped_in(self.last_output_size.0, self.last_output_size.1, next_vp);
            if clamped != self.backdrop {
                self.backdrop = clamped;
                self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
            }
        }
        let backdrop_zoom_pct = self.backdrop_zoom_pct(suppressed);
        let key = InspectorOverlayKey {
            base: InspectorStaticKey {
                width: win_w,
                height: win_h,
                scale: scale_px,
                chrome_rev: self.inspector.chrome_revision(),
                theme: self.inspector.theme(),
                open: self.inspector.is_open(),
                paused: play.paused(),
                resting: play.resting(),
                fullscreen: self.fullscreen,
                serving: proto.serving,
                listen_sig: fnv_opt_str(proto.listen_addr.as_deref()),
                ms_tenths,
                debug_tick,
                working_tick,
                preview_sig,
                pen_active,
                pen_color_idx,
                mentions_rev,
                active_strokes_sig,
                selected_node_sig,
                agents_sig,
                stage_branch_sig,
                stage_worlds,
                scene_sig,
                param_count,
                overrides_sig,
                capsule_sig,
                backdrop_zoom_pct,
                probe_rev: self.probe.rev(),
                compare_rev: self.compare.rev(),
                field_scope_rev: self.field_scope.rev(),
                wave_rev: if self.inspector.is_open()
                    && self.inspector.active_tab() == InspectorTab::Debug
                {
                    self.inspector.frame_wave_rev()
                } else {
                    0
                },
            },
            canvas_rev: self.inspector.canvas_revision(),
            graph_tick,
        };
        if self
            .inspector_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let anim_time = if play.paused() {
            play.time() as f32
        } else {
            now_s as f32
        };

        // Fast-Path 1 & 2: living dataflow tick or pure graph canvas interaction.
        if let Some((prev_key, mut panel)) = self.inspector_overlay.take() {
            if prev_key.base == key.base
                && prev_key.canvas_rev == key.canvas_rev
                && prev_key.graph_tick != key.graph_tick
                && let Some(dirty) = self
                    .inspector
                    .render_graph_animation_only(&mut panel, anim_time)
                    .or_else(|| {
                        self.inspector
                            .render_seam_breathing_only(&mut panel, anim_time)
                    })
            {
                self.sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                self.record_inspector_partial_dirty(dirty);
                self.inspector_overlay = Some((key, panel));
                return;
            }
            if prev_key.base == key.base && prev_key.canvas_rev != key.canvas_rev {
                let info = InspectorFrameInfo {
                    preview_node: play.preview_node().map(ToString::to_string),
                    stats: play.stats_snapshot(),
                    anim_time,
                    backdrop_zoom_pct,
                    ..Default::default()
                };
                if let Some(dirty) = self
                    .inspector
                    .render_graph_canvas_only(&mut panel, session, &info)
                {
                    self.sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                    self.record_inspector_partial_dirty(dirty);
                    self.inspector_overlay = Some((key, panel));
                    return;
                }
            }
            self.inspector_overlay = Some((prev_key, panel));
        }

        // Only allocate owned strings/vectors when a full panel repaint is needed.
        proto.online_agents = online_now.iter().map(|a| a.name.clone()).collect();
        if let Some(busy_rec) = busy_rec {
            proto.busy_agent = busy_rec
                .claimed_by
                .clone()
                .or_else(|| Some(busy_rec.target.clone()));
            proto.busy_progress = busy_rec.progress.clone();
            proto.busy_elapsed_s = Some((host_now - busy_rec.at).max(0.0).floor() as u32);
        } else if let Some(busy_a) = online_now.iter().find(|a| a.active_intent.is_some()) {
            proto.busy_agent = Some(busy_a.name.clone());
            proto.busy_progress = busy_a.progress.clone();
            proto.busy_elapsed_s = None;
        }
        let active_strokes: Vec<u64> = play
            .attention()
            .strokes()
            .iter()
            .filter(|s| s.matches_universe(Some(active_u)))
            .map(|s| s.id)
            .collect();
        let selected_node = self.inspector.selected_graph_node().map(str::to_owned);
        let scene_name = session
            .capsule_trust()
            .map(|t| t.title.clone())
            .or_else(|| session.graph().map(|g| g.name.clone()))
            .unwrap_or_else(|| "entelechy".to_owned());
        let info = InspectorFrameInfo {
            title: scene_name,
            backend: backend_label.to_owned(),
            frame_ms: self.frame_ms,
            paused: play.paused(),
            resting: play.resting(),
            fullscreen: self.fullscreen,
            protocol: proto,
            stats: play.stats_snapshot(),
            preview_node: play.preview_node().map(ToString::to_string),
            pen_active,
            pen_color_idx,
            active_strokes,
            selected_node,
            mentions: play.attention().mentions().iter().cloned().collect(),
            stage_branch: st.focused_branch.unwrap_or_else(|| "main".to_owned()),
            stage_worlds,
            anim_time,
            host_now,
            backdrop_zoom_pct,
            probe_active: self.probe.active,
            probe_locked: self.probe.locked.is_some(),
            probe_sample: self.probe.sample.clone(),
            compare_branches: self
                .compare
                .branches()
                .map(|(a, b)| (a.to_owned(), b.to_owned())),
            field_scope: self.field_scope.snapshot.clone(),
        };
        let mut panel = self
            .inspector_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        self.inspector
            .render_into_panel(&mut panel, session, &info, win_w, win_h, scale_px);
        if panel.width == 0 || panel.height == 0 {
            self.inspector_overlay = None;
            self.inspector_prev_pixels.clear();
            self.inspector_prev_dims = (0, 0);
            self.inspector_dirty_rows = None;
            return;
        }
        // Compute tight changed row band when panel dimensions stayed identical
        // (hovers, slider scrubs, scrollbar/splitter drags), slashing GPU upload
        // bandwidth 10x–70x across BOTH Native Player and Web Player.
        let same_dims = self.inspector_prev_dims == (panel.width, panel.height)
            && self.inspector_prev_pixels.len() == panel.pixels.len()
            && self.inspector_uploaded_rev == self.inspector_overlay_rev;
        if same_dims {
            let stride = panel.width as usize;
            let h = panel.height as usize;
            let mut y0 = 0usize;
            while y0 < h {
                let off = y0 * stride;
                if panel.pixels[off..off + stride] != self.inspector_prev_pixels[off..off + stride]
                {
                    break;
                }
                y0 += 1;
            }
            if y0 == h {
                self.inspector_overlay = Some((key, panel));
                return;
            }
            let mut y1 = h;
            while y1 > y0 {
                let off = (y1 - 1) * stride;
                if panel.pixels[off..off + stride] != self.inspector_prev_pixels[off..off + stride]
                {
                    break;
                }
                y1 -= 1;
            }
            let start = y0 * stride;
            let end = y1 * stride;
            self.inspector_prev_pixels[start..end].copy_from_slice(&panel.pixels[start..end]);
            self.record_inspector_partial_dirty((y0 as u32, y1 as u32));
            self.inspector_overlay = Some((key, panel));
        } else {
            self.inspector_prev_pixels.clear();
            self.inspector_prev_pixels.extend_from_slice(&panel.pixels);
            self.inspector_prev_dims = (panel.width, panel.height);
            self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
            self.inspector_dirty_rows = None;
            self.inspector_overlay = Some((key, panel));
        }
    }

    /// Refreshes the full-window composited Atom Pen + HUD + Inspector + Command
    /// Palette overlay only when multiple layers overlap or Atom Pen strokes/marks
    /// are visible.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_pen_overlay(
        &mut self,
        session: &Session,
        play: &Play,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        place: impl Into<PlacedRect>,
        out_sz: (u32, u32),
    ) {
        if suppressed || win_w == 0 || win_h == 0 {
            self.pen_overlay = None;
            return;
        }
        let place = place.into();
        let active_u = active_universe_name(session);
        let now_s = play.now();
        let mark_label_info = play
            .attention()
            .active_mark_rect(&place, out_sz, now_s)
            .and_then(|active| {
                let label = play.attention().mark(now_s)?.label.as_ref()?.clone();
                Some((active, label))
            });
        let mark_label_sig = mark_label_info.as_ref().map(|(m, label)| {
            (
                m.x.round() as i32,
                m.y.round() as i32,
                (m.alpha * 32.0).round() as u8,
                label.clone(),
            )
        });
        let need_probe = self.is_active(suppressed)
            && self.probe.active
            && self.probe.sample.is_some()
            && !self.inspector.is_maximized()
            && !session.stage_is_active();
        let need_compare = self.is_active(suppressed)
            && self.compare.is_active()
            && !session.stage_is_active()
            && !self.inspector.is_maximized();
        let need_field_scope = self.is_active(suppressed)
            && self.field_scope.is_active()
            && !session.stage_is_active()
            && !self.inspector.is_maximized()
            && !(self.inspector.is_open() && self.inspector.active_tab() == InspectorTab::Debug);
        let need_pen = play.pen_active()
            || play.attention().has_strokes_for(active_u.as_deref())
            || mark_label_sig.is_some();
        let has_insp = self.inspector_ref(suppressed).is_some();
        let has_hud = play.panel().is_some();
        let has_cmd = self.cmd_panel(suppressed).is_some();
        let need_composite = need_pen
            || need_probe
            || need_compare
            || need_field_scope
            || (has_insp && (has_hud || has_cmd));
        if !need_field_scope {
            self.field_scope.clear_canvas_hits();
        }
        if !need_composite {
            self.pen_overlay = None;
            return;
        }
        let hud_sig = play
            .panel()
            .map(|p| (p.width, p.height, panel_sig(&p.pixels)));
        let cmd_rev = if self.is_active(suppressed) {
            self.cmd.revision()
        } else {
            0
        };
        let insp_rev = if self.is_active(suppressed) {
            self.inspector_overlay_rev
        } else {
            0
        };
        let key = PenOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            place: [
                place.x.round() as i32,
                place.y.round() as i32,
                place.width.round() as i32,
                place.height.round() as i32,
            ],
            pen_rev: play.pen_revision(),
            universe: active_u.clone(),
            cmd_rev,
            has_cmd,
            insp_rev,
            has_insp,
            hud_sig,
            mark_label: mark_label_sig,
            probe_rev: if need_probe { self.probe.rev() } else { 0 },
            compare_rev: if need_compare { self.compare.rev() } else { 0 },
            field_scope_rev: if need_field_scope {
                self.field_scope.rev()
            } else {
                0
            },
        };
        if self.pen_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let mut panel = self.pen_overlay.take().map(|(_, p)| p).unwrap_or_default();
        hud::reset_panel(&mut panel, win_w, win_h, 0, false, Some((0, 0)));
        let att = play.attention();
        let mut count = 0usize;
        for stroke in att.strokes() {
            if !stroke.matches_universe(active_u.as_deref()) {
                continue;
            }
            count += 1;
            let pts: Vec<(f32, f32)> = stroke
                .points
                .iter()
                .map(|pt| pt.to_window_rect(place))
                .collect();
            hud::draw_stroke_keyed(
                &mut panel,
                &pts,
                stroke.closed,
                stroke.color.rgb24(),
                scale_px,
                Some(stroke.id),
                None,
            );
        }
        if let Some(active) = att.active_stroke() {
            let matches = match (active.universe.as_deref(), active_u.as_deref()) {
                (Some(mine), Some(u)) => mine == u,
                (None, Some("main")) | (None, None) | (Some(_), None) => true,
                (None, Some(_)) => false,
            };
            if matches {
                let pts: Vec<(f32, f32)> = active
                    .points
                    .iter()
                    .map(|pt| pt.to_window_rect(place))
                    .collect();
                hud::draw_stroke_keyed(
                    &mut panel,
                    &pts,
                    false,
                    active.color.rgb24(),
                    scale_px,
                    None,
                    None,
                );
            }
        }
        if let Some((active, label)) = &mark_label_info {
            hud::draw_mark_label_keyed(
                &mut panel,
                active.x,
                active.y,
                active.radius,
                active.alpha,
                label,
                scale_px,
                None,
            );
        }
        if play.pen_active() {
            let pill = hud::pen_status_pill(
                play.pen_color().as_str(),
                play.pen_color().rgb24(),
                count,
                win_w,
                win_h,
                scale_px,
            );
            hud::stamp_panel_keyed(&mut panel, &pill);
        }
        if need_compare {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.compare
                .draw_overlay(&mut panel, vp, scale_px, self.inspector.theme());
        }
        if need_field_scope {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.field_scope
                .draw_canvas_overlay(&mut panel, vp, scale_px, self.inspector.theme());
        }
        if need_probe {
            self.probe.draw_canvas_overlay(
                &mut panel,
                place,
                out_sz,
                win_w,
                win_h,
                scale_px,
                self.inspector.theme(),
            );
        }
        if let Some(hud_panel) = play.panel() {
            hud::stamp_panel_keyed(&mut panel, hud_panel);
        }
        if let Some((_, insp_panel)) = &self.inspector_overlay
            && self.is_active(suppressed)
        {
            hud::stamp_panel_alpha(&mut panel, insp_panel);
        }
        if let Some((_, cmd_panel)) = &self.cmd_overlay
            && self.is_active(suppressed)
        {
            hud::stamp_panel_keyed(&mut panel, cmd_panel);
        }
        self.pen_overlay_rev = self.pen_overlay_rev.wrapping_add(1).max(1);
        self.pen_overlay = Some((key, panel));
    }

    /// Resolves the single topmost overlay to hand to a GPU presenter.
    pub fn resolve_overlay<'a>(
        &'a self,
        play: &'a Play,
        suppressed: bool,
    ) -> Option<ResolvedOverlay<'a>> {
        if let Some((panel, rev)) = self.pen_panel() {
            return Some(ResolvedOverlay {
                pixels: &panel.pixels,
                width: panel.width,
                height: panel.height,
                centered: false,
                origin: Some((0, 0)),
                keyed: true,
                revision: Some(rev),
                dirty_rows: None,
            });
        }
        if let Some(insp) = self.inspector_ref(suppressed)
            && self.cmd_panel(suppressed).is_none()
            && play.panel().is_none()
        {
            return Some(ResolvedOverlay {
                pixels: &insp.panel.pixels,
                width: insp.panel.width,
                height: insp.panel.height,
                centered: false,
                origin: insp.panel.origin,
                keyed: true,
                revision: Some(insp.rev),
                dirty_rows: insp.dirty_rows,
            });
        }
        let panel = self.cmd_panel(suppressed).or_else(|| play.panel())?;
        Some(ResolvedOverlay {
            pixels: &panel.pixels,
            width: panel.width,
            height: panel.height,
            centered: panel.centered,
            origin: panel.origin,
            keyed: false,
            revision: None,
            dirty_rows: None,
        })
    }

    /// Stamps active Studio / Atom Pen / HUD overlays into a CPU framebuffer.
    pub fn stamp_cpu_pixels(
        &self,
        play: &Play,
        suppressed: bool,
        pixels: &mut [u32],
        width: u32,
        height: u32,
    ) {
        if let Some(mark) = play.active_reticle() {
            hud::stamp_reticle(mark, pixels, width, height);
        }
        if let Some((panel, _)) = self.pen_panel() {
            hud::stamp_keyed(panel, pixels, width, height);
            return;
        }
        if let Some(panel) = play.panel() {
            hud::stamp(panel, pixels, width, height);
        }
        if let Some(insp) = self.inspector_ref(suppressed) {
            hud::stamp_keyed(insp.panel, pixels, width, height);
        }
        if let Some(panel) = self.cmd_panel(suppressed) {
            hud::stamp(panel, pixels, width, height);
        }
    }
}

/// Fast 64-bit sample digest of a HUD pixel buffer for overlay cache keys.
pub fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv_opt_str(s: Option<&str>) -> u64 {
    match s {
        Some(text) => fnv_bytes(0xcbf2_9ce4_8422_2325u64 ^ 1, text.as_bytes()),
        None => 0,
    }
}

fn fnv_value(mut h: u64, v: &entelechy_kernel::Value) -> u64 {
    use entelechy_kernel::Value;
    match v {
        Value::Bool(b) => fnv_bytes(h, &[1, u8::from(*b)]),
        Value::Int(i) => fnv_bytes(fnv_bytes(h, &[2]), &i.to_le_bytes()),
        Value::Float(f) => fnv_bytes(fnv_bytes(h, &[3]), &f.to_bits().to_le_bytes()),
        Value::Double(d) => fnv_bytes(fnv_bytes(h, &[4]), &d.to_bits().to_le_bytes()),
        Value::Vec2(arr) => {
            h = fnv_bytes(h, &[5]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::Vec3(arr) => {
            h = fnv_bytes(h, &[6]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::Vec4(arr) => {
            h = fnv_bytes(h, &[7]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::IVec2(arr) => {
            h = fnv_bytes(h, &[8]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        Value::IVec3(arr) => {
            h = fnv_bytes(h, &[9]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        Value::IVec4(arr) => {
            h = fnv_bytes(h, &[10]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        other => fnv_bytes(fnv_bytes(h, &[255]), format!("{other}").as_bytes()),
    }
}
