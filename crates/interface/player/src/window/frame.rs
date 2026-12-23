//! Per-frame evaluation, multi-universe live stage compositing, and presentation.

#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use entelechy_gpu::present::{Overlay, Reticle, Tile};
use entelechy_session::play::hud;
use entelechy_session::play::{self, Frame, Placement, View};

use super::overlays::{InspectorOverlayRef, StageOverlayKey};
use super::{WindowHooks, WindowRunner, clock, should_download_after_present_error};

impl<H: WindowHooks> WindowRunner<H> {
    /// Evaluates one frame and presents it to the window (and audio stream).
    pub fn frame(&mut self) -> Option<entelechy_graph::Report> {
        if let Some(gamepad) = &mut self.gamepad {
            gamepad.poll(&mut self.play);
        }
        if self.session.stage_is_active() {
            let view = self.view();
            return self.frame_stage(view);
        }
        self.reconcile_audio_before_frame();
        let view = self.view();
        let cmd_changed = self.refresh_cmd_overlay(view);
        let insp_rev_before = self.inspector_overlay_rev;
        let insp_user_changed = self.inspector.revision() != self.last_insp_user_rev;
        self.last_insp_user_rev = self.inspector.revision();
        self.refresh_inspector_overlay(view);
        let insp_changed = self.inspector_overlay_rev != insp_rev_before;

        // Decoupled UI-priority presentation for heavy live games:
        // 1. When maximized on GRAPH and the 3D viewport is 100% occluded (not
        //    replaying, not serving, no active audio), pace invisible scene
        //    ticks to ~4 Hz so mega-graphs pan/zoom at locked display Hz.
        // 2. For heavy scenes (large node graphs >=24 nodes, or >4 ms CPU/GPU
        //    or >8 ms full present frame time including Metal swapchain wait),
        //    prioritize pure UI geometry gestures (pan/zoom/drag/resize) and
        //    user UI clicks/hovers immediately on the cached GPU picture
        //    instead of blocking behind a heavy 3D GPU frame — while keeping
        //    live parameter scrubbing and idle playback 100% unthrottled.
        if let Some(output) = self.last_output {
            let max_graph_occluded = self.inspector.is_maximized()
                && self.inspector.active_tab() == crate::inspector::InspectorTab::Graph
                && !self.play.replaying()
                && !self.hooks.is_serving()
                && self.audio.is_none()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(250));
            let node_count = self.session.graph().map_or(0, |g| g.nodes.len());
            let gpu_ms = self.play.stats_snapshot().gpu_ms.unwrap_or(0.0) as f32;
            let heavy_scene = node_count >= 24
                || self.inspector_frame_ms.is_some_and(|ms| ms > 4.0)
                || self.last_full_frame_ms.is_some_and(|ms| ms > 8.0)
                || gpu_ms > 4.0;
            let gesture_ui_priority = heavy_scene
                && (insp_changed || cmd_changed)
                && self.inspector.is_ui_gesture_active()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(75));
            let interact_ui_priority = heavy_scene
                && insp_user_changed
                && self.inspector.is_open()
                && !self.inspector.is_param_scrubbing()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(50));
            if max_graph_occluded || gesture_ui_priority || interact_ui_priority {
                let (placement, _, _) = self.show(output);
                if placement.is_some() {
                    self.play.landed(placement, self.last_size);
                }
                return None;
            }
        }

        let eval_start = Instant::now();
        let frame = self.play.frame(&mut self.session, view);
        self.say();
        match frame {
            Frame::Wait => {
                if self.last_output.is_some() && (insp_changed || cmd_changed || self.cmd.is_open())
                {
                    if let Some(output) = self.last_output {
                        let (placement, _, _) = self.show(output);
                        if placement.is_some() {
                            self.play.landed(placement, self.last_size);
                        }
                    }
                } else if self.play.panel().is_some() && self.show_blank_overlay() {
                    self.loading_presented = true;
                }
                None
            }
            Frame::Failed => {
                let placement = self.show_failed();
                self.play.landed(placement, self.last_size);
                None
            }
            Frame::Shown(shown) => {
                let elapsed_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                let now = Instant::now();
                self.last_game_eval = Some(now);
                // Pace header ms badge updates to 1 Hz and freeze during active
                // UI gestures so minor decimal jitter never busts the 24 Hz
                // partial-row overlay upload cache.
                if !self.inspector.is_ui_gesture_active()
                    && self
                        .inspector_ms_tick
                        .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1))
                {
                    self.inspector_ms_tick = Some(now);
                    self.inspector_frame_ms = Some(match self.inspector_frame_ms {
                        Some(prev) => prev * 0.65 + elapsed_ms * 0.35,
                        None => elapsed_ms,
                    });
                }
                self.last_output = Some(shown.picture);
                // Feed or synchronize audio before swapchain presentation so
                // VSync or display waits never delay the sound ring.
                self.sync_audio_after_frame(view, shown.sound);
                let presenting = clock();
                let (placement, path, downloaded) = self.show(shown.picture);
                let full_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                self.last_full_frame_ms = Some(match self.last_full_frame_ms {
                    Some(prev) => prev * 0.70 + full_ms * 0.30,
                    None => full_ms,
                });
                self.play.placed(
                    placement,
                    self.last_size,
                    path,
                    downloaded,
                    clock() - presenting,
                );
                if let Some(look) = self.play.pointer_look(&mut self.session, &shown.report) {
                    self.pointer_look = Some(look);
                }
                Some(shown.report)
            }
        }
    }

    /// Evaluates every staged parallel universe and presents all tiles in a
    /// single zero-readback GPU pass (or software blit fallback), routing
    /// keyboard, pointer, gamepad, and audio exclusively to the focused tile.
    fn frame_stage(&mut self, view: View) -> Option<entelechy_graph::Report> {
        if self.sound_worker.is_some() || self.pending_audio_slice.is_some() {
            self.stop_sound_worker();
        }
        let window_minimized = self.window.as_ref().is_some_and(|window| {
            let s = window.inner_size();
            s.width == 0 || s.height == 0
        });
        let (win_w, win_h) = match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        };
        let scale_px_stage = view.scale.round().max(1.0) as u32;
        let stage_vp = self.stage_viewport(win_w, win_h, scale_px_stage);
        let (focused_ctx, base_ctx, sync_due) = self.play.take_stage_contexts(view);
        let mut stage_frame = self.session.evaluate_stage_frame_with_sync(
            &focused_ctx,
            &base_ctx,
            stage_vp.width.max(1),
            stage_vp.height.max(1),
            view.scale,
            sync_due,
        );
        for t in &mut stage_frame.tiles {
            t.cell.x = t.cell.x.saturating_add(stage_vp.x);
            t.cell.y = t.cell.y.saturating_add(stage_vp.y);
        }

        // Route audio exclusively from the focused universe.
        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(stage_frame.focused_sound);

        // Refresh per-tile badge labels immediately on structural/focus/error
        // changes, and otherwise at 4 Hz so GPU overlay uploads stay at 0 B/frame.
        let now = Instant::now();
        let bg_tag =
            if self.session.stage_background() == entelechy_session::StageBackground::Frozen {
                " · hold"
            } else {
                ""
            };
        let active_agents_by_branch: std::collections::BTreeMap<String, String> = self
            .play
            .attention()
            .mentions()
            .iter()
            .filter(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
            })
            .map(|m| {
                let branch = m.universe.as_deref().unwrap_or("main").to_owned();
                let who = m
                    .claimed_by
                    .as_deref()
                    .unwrap_or(m.target.as_str())
                    .to_owned();
                (branch, who)
            })
            .collect();
        let tick_due = self
            .stage_badge_tick
            .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250))
            || self.stage_badge_labels.len() != stage_frame.tiles.len();
        if tick_due {
            self.stage_badge_tick = Some(now);
            self.stage_badge_labels = stage_frame
                .tiles
                .iter()
                .map(|t| {
                    let ai_tag = active_agents_by_branch
                        .get(&t.branch)
                        .map(|who| format!(" · @{who}..."))
                        .unwrap_or_default();
                    if t.error.is_some() {
                        format!("[{}] {} · fault{ai_tag}", t.index + 1, t.branch)
                    } else if t.focused {
                        format!(
                            "[{}] {} · {:.1}ms{ai_tag}",
                            t.index + 1,
                            t.branch,
                            t.frame_ms
                        )
                    } else {
                        format!(
                            "[{}] {} · {:.1}ms{bg_tag}{ai_tag}",
                            t.index + 1,
                            t.branch,
                            t.frame_ms
                        )
                    }
                })
                .collect();
        } else {
            // Keep focus/error/AI-working state exact even between 4 Hz millisecond ticks.
            for (idx, t) in stage_frame.tiles.iter().enumerate() {
                if let Some(label) = self.stage_badge_labels.get_mut(idx) {
                    let ai_tag = active_agents_by_branch
                        .get(&t.branch)
                        .map(|who| format!(" · @{who}..."))
                        .unwrap_or_default();
                    let wants_fault = t.error.is_some();
                    let has_ai = label.contains(" · @");
                    if wants_fault != label.contains(" · fault")
                        || has_ai != !ai_tag.is_empty()
                        || !label.starts_with(&format!("[{}] {}", t.index + 1, t.branch))
                    {
                        *label = if wants_fault {
                            format!("[{}] {} · fault{ai_tag}", t.index + 1, t.branch)
                        } else if t.focused {
                            format!(
                                "[{}] {} · {:.1}ms{ai_tag}",
                                t.index + 1,
                                t.branch,
                                t.frame_ms
                            )
                        } else {
                            format!(
                                "[{}] {} · {:.1}ms{bg_tag}{ai_tag}",
                                t.index + 1,
                                t.branch,
                                t.frame_ms
                            )
                        };
                    }
                }
            }
        }

        self.cmd.tick_toast();
        self.refresh_inspector_overlay(view);
        let stage_st = self.session.stage_status();
        let dormant_tag = if stage_st.dormant_count > 0 {
            format!(" · {}z", stage_st.dormant_count)
        } else {
            String::new()
        };
        let footer = if stage_st.total_pages > 1 {
            format!(
                "p{}/{} · {}w{dormant_tag} · {} · cmd+k",
                stage_st.page + 1,
                stage_st.total_pages,
                stage_st.total_branches,
                stage_st.background.as_str()
            )
        } else {
            format!(
                "{}x{}{dormant_tag} · {} · cmd+k",
                stage_st.cols,
                stage_st.rows,
                stage_st.background.as_str()
            )
        };
        let scale_px = view.scale.round().max(1.0) as u32;
        let cmd_rev = self.cmd.revision();
        let pen_rev = self.play.pen_revision();
        let tile_img_info: Vec<(Placement, (u32, u32))> = stage_frame
            .tiles
            .iter()
            .map(|t| {
                let sz = t
                    .picture
                    .and_then(|h| self.session.runtime().host().image_size(h).ok())
                    .unwrap_or((0, 0));
                let img_place = if sz.0 > 0 && sz.1 > 0 {
                    entelechy_gpu::present::placement_in(sz.0, sz.1, t.cell)
                } else {
                    t.cell
                };
                (img_place, sz)
            })
            .collect();
        let focused_mark_info = {
            let now_s = self.play.now();
            let focused_place = tile_img_info
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((Placement::default(), (0, 0)));
            let focused_cell = stage_frame
                .tiles
                .get(stage_frame.focused_index)
                .map(|t| t.cell);
            self.play
                .attention()
                .active_mark(&focused_place.0, focused_place.1, now_s)
                .and_then(|active| {
                    let label = self.play.attention().mark(now_s)?.label.as_ref()?.clone();
                    Some((active, label, focused_cell))
                })
        };
        let stage_mark_sig = focused_mark_info.as_ref().map(|(m, label, _)| {
            (
                m.x.round() as i32,
                m.y.round() as i32,
                (m.alpha * 32.0).round() as u8,
                label.clone(),
            )
        });
        let overlay_key = StageOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            tiles: stage_frame
                .tiles
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    (
                        t.cell,
                        tile_img_info[i].0,
                        self.stage_badge_labels.get(i).cloned().unwrap_or_default(),
                        t.focused,
                        t.error.is_some(),
                    )
                })
                .collect(),
            footer: Some(footer.clone()),
            cmd_rev,
            pen_rev,
            insp_rev: self.inspector_overlay_rev,
            insp_open: self.inspector.is_open(),
            mark_label: stage_mark_sig,
        };
        let needs_rebuild = self
            .stage_overlay
            .as_ref()
            .is_none_or(|(k, _)| *k != overlay_key);
        if needs_rebuild {
            let badges: Vec<hud::MultiverseTileBadge<'_>> = stage_frame
                .tiles
                .iter()
                .enumerate()
                .map(|(i, t)| hud::MultiverseTileBadge {
                    cell: t.cell,
                    label: self
                        .stage_badge_labels
                        .get(i)
                        .map(String::as_str)
                        .unwrap_or(""),
                    focused: t.focused,
                    failed: t.error.is_some(),
                })
                .collect();
            let mut panel =
                hud::multiverse_overlay_with_footer(&badges, Some(&footer), win_w, win_h, scale_px);
            if !self.play.is_standalone() {
                let att = self.play.attention();
                for (i, t) in stage_frame.tiles.iter().enumerate() {
                    let img_place = tile_img_info[i].0;
                    for stroke in att.strokes() {
                        let on_tile = stroke.universe.as_deref() == Some(t.branch.as_str())
                            || (stroke.universe.is_none() && t.branch == "main");
                        if !on_tile {
                            continue;
                        }
                        let pts: Vec<(f32, f32)> = stroke
                            .points
                            .iter()
                            .map(|pt| pt.to_window(&img_place))
                            .collect();
                        hud::draw_stroke_keyed(
                            &mut panel,
                            &pts,
                            stroke.closed,
                            stroke.color.rgb24(),
                            scale_px,
                            Some(stroke.id),
                            Some(t.cell),
                        );
                    }
                    if let Some(active) = att.active_stroke() {
                        let on_tile = active.universe.as_deref() == Some(t.branch.as_str())
                            || (active.universe.is_none() && t.branch == "main");
                        if on_tile {
                            let pts: Vec<(f32, f32)> = active
                                .points
                                .iter()
                                .map(|pt| pt.to_window(&img_place))
                                .collect();
                            hud::draw_stroke_keyed(
                                &mut panel,
                                &pts,
                                false,
                                active.color.rgb24(),
                                scale_px,
                                None,
                                Some(t.cell),
                            );
                        }
                    }
                }
                if let Some((active, label, clip_cell)) = &focused_mark_info {
                    hud::draw_mark_label_keyed(
                        &mut panel,
                        active.x,
                        active.y,
                        active.radius,
                        active.alpha,
                        label,
                        scale_px,
                        *clip_cell,
                    );
                }
                if self.play.pen_active() {
                    let focused_u = stage_st.focused_branch.as_deref();
                    let count = att
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(focused_u))
                        .count();
                    let pill = hud::pen_status_pill(
                        self.play.pen_color().as_str(),
                        self.play.pen_color().rgb24(),
                        count,
                        win_w,
                        win_h,
                        scale_px,
                    );
                    hud::stamp_panel_keyed(&mut panel, &pill);
                }
            }
            if let Some((_, insp_panel)) = &self.inspector_overlay {
                hud::stamp_panel_alpha(&mut panel, insp_panel);
            }
            if let Some(cmd_panel) = self.cmd.render_panel(&self.session, win_w, win_h, scale_px) {
                hud::stamp_panel_keyed(&mut panel, &cmd_panel);
            }
            self.stage_overlay = Some((overlay_key, panel));
            self.stage_overlay_rev = self.stage_overlay_rev.wrapping_add(1).max(1);
        }

        let focused_reticle = self.play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });

        let mut presented_placements: Option<Vec<Placement>> = None;
        let mut presented_sizes: Vec<(u32, u32)> = vec![(0, 0); stage_frame.tiles.len()];

        // Zero-readback GPU multi-tile presentation path.
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            if window_minimized {
                presented_placements = Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
            } else {
                let mut gpu_tiles = Vec::with_capacity(stage_frame.tiles.len());
                for (idx, tile) in stage_frame.tiles.iter().enumerate() {
                    if let Some(handle) = tile.picture
                        && let Some((device, w, h, encoding)) = self.session.on_device(handle)
                    {
                        presented_sizes[idx] = (w, h);
                        gpu_tiles.push(Tile {
                            device: Some(device),
                            width: w,
                            height: h,
                            encoding,
                            cell: tile.cell,
                            reticle: if tile.focused { focused_reticle } else { None },
                        });
                    } else {
                        gpu_tiles.push(Tile {
                            device: None,
                            width: 0,
                            height: 0,
                            encoding: entelechy_kernel::Encoding::Word,
                            cell: tile.cell,
                            reticle: None,
                        });
                    }
                }
                let overlay = self.stage_overlay.as_ref().map(|(_, p)| Overlay {
                    pixels: &p.pixels,
                    width: p.width,
                    height: p.height,
                    centered: false,
                    origin: Some((0, 0)),
                    keyed: true,
                    reticle: None,
                    revision: Some(self.stage_overlay_rev),
                    dirty_rows: None,
                });
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present_tiles(presenter, &gpu_tiles, win_w, win_h, overlay)
                };
                match result {
                    Ok(Some(placements)) => {
                        self.last_present_error = None;
                        presented_placements = Some(placements);
                    }
                    Ok(None) => {
                        presented_placements =
                            Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
                    }
                    Err(err) => {
                        self.note_present_error("present_tiles", &err);
                        presented_placements =
                            Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
                    }
                }
            }
        }

        // Software blit fallback (CPU / JIT backends or non-resident tiles).
        #[cfg(feature = "software-blit")]
        if presented_placements.is_none()
            && let (Some(window), Some(surface)) = (&self.window, &mut self.surface)
        {
            let size = window.inner_size();
            if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
                && surface.resize(w, h).is_ok()
                && let Ok(mut buffer) = surface.buffer_mut()
            {
                buffer.fill(0x000A_0B0E);
                let mut placements = Vec::with_capacity(stage_frame.tiles.len());
                for (idx, tile) in stage_frame.tiles.iter().enumerate() {
                    if let Some(handle) = tile.picture
                        && let Ok(img) = self.session.picture(handle)
                    {
                        let (iw, ih) = (img.width(), img.height());
                        presented_sizes[idx] = (iw, ih);
                        let placed = play::present_into(
                            img.pixels(),
                            iw,
                            ih,
                            tile.cell,
                            size.width,
                            size.height,
                            &mut buffer,
                        );
                        placements.push(placed);
                    } else {
                        placements.push(tile.cell);
                    }
                }
                if let Some(mark) = self.play.active_reticle() {
                    hud::stamp_reticle(mark, &mut buffer, size.width, size.height);
                }
                if let Some((_, panel)) = &self.stage_overlay {
                    hud::stamp_keyed(panel, &mut buffer, size.width, size.height);
                }
                let _ = buffer.present();
                presented_placements = Some(placements);
            }
        }

        let placements = presented_placements
            .unwrap_or_else(|| stage_frame.tiles.iter().map(|t| t.cell).collect());
        self.stage_cells = stage_frame
            .tiles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let img_place = placements.get(i).copied().unwrap_or(t.cell);
                let sz = if presented_sizes[i] != (0, 0) {
                    presented_sizes[i]
                } else {
                    tile_img_info[i].1
                };
                (t.cell, img_place, t.branch.clone(), sz)
            })
            .collect();

        // Update Play's landed placement & size to the focused tile so pointer
        // coordinates and shared attention map directly into the focused game.
        if let Some(focused_tile) = stage_frame.tiles.get(stage_frame.focused_index) {
            self.last_output = focused_tile.picture;
            let focused_size = presented_sizes
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((0, 0));
            if focused_size != (0, 0) {
                self.last_size = focused_size;
            }
            let focused_place = placements
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or(focused_tile.cell);
            self.play.landed(Some(focused_place), self.last_size);
        }

        stage_frame.focused_report
    }

    fn show_blank_overlay(&mut self) -> bool {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placement();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            window.pre_present_notify();
            return display
                .present_blank(presenter, size.width, size.height, overlay)
                .unwrap_or(false);
        }
        self.blit().is_some()
    }

    fn show_failed(&mut self) -> Option<Placement> {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placement();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        let vp_opt = self.window.as_ref().map(|w| {
            let size = w.inner_size();
            let scale_px = w.scale_factor().round().max(1.0) as u32;
            self.scene_viewport(size.width, size.height, scale_px)
        });
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return None;
            }
            let vp = vp_opt.unwrap_or_default();
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            if vp.width > 0
                && vp.height > 0
                && let Some(output) = self.last_output
                && let Some((device, width, height, encoding)) = self.session.on_device(output)
            {
                window.pre_present_notify();
                if let Ok(placement) = display.present_in(
                    presenter,
                    device,
                    width,
                    height,
                    encoding,
                    vp,
                    size.width,
                    size.height,
                    overlay,
                ) {
                    return placement;
                }
            }
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
            return None;
        }
        self.blit()
    }

    fn show(
        &mut self,
        output: entelechy_kernel::Handle,
    ) -> (Option<Placement>, &'static str, bool) {
        let dev_dims = self
            .window
            .as_ref()
            .zip(self.session.on_device(output))
            .map(|(w, (_, width, height, _))| {
                let size = w.inner_size();
                let scale_px = w.scale_factor().round().max(1.0) as u32;
                let vp = self.scene_viewport(size.width, size.height, scale_px);
                let place = if vp.width > 0 && vp.height > 0 {
                    entelechy_gpu::present::placement_in(width, height, vp)
                } else {
                    Placement::default()
                };
                (size, scale_px, vp, place)
            });
        if let Some((size, scale_px, _, place)) = dev_dims {
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        let show_vp = dev_dims.map(|(_, _, vp, _)| vp);
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            let (size, scale_px) = {
                let window = self.window.as_ref().expect("checked");
                (
                    window.inner_size(),
                    window.scale_factor().round().max(1.0) as u32,
                )
            };
            if size.width == 0 || size.height == 0 {
                return (None, "window minimized", false);
            }
            let vp =
                show_vp.unwrap_or_else(|| self.scene_viewport(size.width, size.height, scale_px));
            if let Some((device, width, height, encoding)) = self.session.on_device(output) {
                let overlay = Self::overlay(
                    &self.play,
                    self.cmd_overlay.as_ref().map(|(_, p)| p),
                    self.inspector_overlay
                        .as_ref()
                        .map(|(_, panel)| InspectorOverlayRef {
                            panel,
                            rev: self.inspector_overlay_rev,
                            dirty_rows: self.inspector_dirty_rows,
                        }),
                    self.pen_overlay
                        .as_ref()
                        .map(|(_, p)| (p, self.pen_overlay_rev)),
                );
                if vp.width == 0 || vp.height == 0 {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    let _ = display.present_blank(presenter, size.width, size.height, overlay);
                    self.last_size = (width, height);
                    return (Some(Placement::default()), "inspector maximized", false);
                }
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present_in(
                        presenter,
                        device,
                        width,
                        height,
                        encoding,
                        vp,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        self.last_size = (width, height);
                        return (Some(placement), "presented on the device", false);
                    }
                    Ok(None) => {
                        self.last_size = (width, height);
                        return (None, "window not ready", false);
                    }
                    Err(error) => {
                        if should_download_after_present_error(&error) {
                            eprintln!("present failed: {error}; downloading instead");
                        } else {
                            self.note_present_error("present", &error);
                            return (None, "window not ready", false);
                        }
                    }
                }
            }
            // Output is host-resident (e.g. constant-folded blank canvas, JIT-routed
            // node, `native.load_image`, or F6 scalar preview): present directly through
            // the active GPU swapchain instead of falling into `self.blit()` where
            // `self.surface` is `None` (which would freeze the window!).
            if vp.width == 0 || vp.height == 0 {
                self.refresh_pen_overlay(size.width, size.height, scale_px, Placement::default());
                let window = self.window.as_ref().expect("checked");
                let presenter = self.presenter.as_mut().expect("checked");
                let display = self.display.as_ref().expect("checked");
                let overlay = Self::overlay(
                    &self.play,
                    self.cmd_overlay.as_ref().map(|(_, p)| p),
                    self.inspector_overlay
                        .as_ref()
                        .map(|(_, panel)| InspectorOverlayRef {
                            panel,
                            rev: self.inspector_overlay_rev,
                            dirty_rows: self.inspector_dirty_rows,
                        }),
                    self.pen_overlay
                        .as_ref()
                        .map(|(_, p)| (p, self.pen_overlay_rev)),
                );
                window.pre_present_notify();
                let _ = display.present_blank(presenter, size.width, size.height, overlay);
                return (Some(Placement::default()), "inspector maximized", false);
            }
            if let Ok(image) = self.session.picture(output) {
                let (w, h) = (image.width(), image.height());
                let place = entelechy_gpu::present::placement_in(w, h, vp);
                self.refresh_pen_overlay(size.width, size.height, scale_px, place);
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    let overlay = Self::overlay(
                        &self.play,
                        self.cmd_overlay.as_ref().map(|(_, p)| p),
                        self.inspector_overlay
                            .as_ref()
                            .map(|(_, panel)| InspectorOverlayRef {
                                panel,
                                rev: self.inspector_overlay_rev,
                                dirty_rows: self.inspector_dirty_rows,
                            }),
                        self.pen_overlay
                            .as_ref()
                            .map(|(_, p)| (p, self.pen_overlay_rev)),
                    );
                    window.pre_present_notify();
                    display.present_pixels_in(
                        presenter,
                        image.pixels(),
                        w,
                        h,
                        vp,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        self.last_size = (w, h);
                        return (Some(placement), "uploaded to device presenter", false);
                    }
                    Ok(None) => {
                        self.last_size = (w, h);
                        return (None, "window not ready", false);
                    }
                    Err(error) => {
                        self.note_present_error("host present", &error);
                        return (None, "window not ready", false);
                    }
                }
            }
            self.refresh_pen_overlay(size.width, size.height, scale_px, Placement::default());
            let window = self.window.as_ref().expect("checked");
            let presenter = self.presenter.as_mut().expect("checked");
            let display = self.display.as_ref().expect("checked");
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
            return (Some(Placement::default()), "blank with overlay", false);
        }
        let downloaded = match self.session.picture(output) {
            Ok(image) => {
                self.last_size = (image.width(), image.height());
                self.last_frame = Some(image);
                true
            }
            Err(_) => false,
        };
        (self.blit(), "downloaded and blitted", downloaded)
    }
    #[cfg(feature = "software-blit")]
    fn blit(&mut self) -> Option<Placement> {
        if self.presenter.is_some() && self.last_frame.is_none() {
            return None;
        }
        let (win_size, scale_px) = {
            let Some(window) = &self.window else {
                return None;
            };
            (
                window.inner_size(),
                window.scale_factor().round().max(1.0) as u32,
            )
        };
        let vp = self.scene_viewport(win_size.width, win_size.height, scale_px);
        let planned_place = if vp.width > 0 && vp.height > 0 {
            let inner = play::placement(self.last_size.0, self.last_size.1, vp.width, vp.height);
            Placement {
                x: vp.x.saturating_add(inner.x),
                y: vp.y.saturating_add(inner.y),
                width: inner.width,
                height: inner.height,
            }
        } else {
            Placement::default()
        };
        self.refresh_pen_overlay(win_size.width, win_size.height, scale_px, planned_place);
        let (Some(window), Some(surface)) = (&self.window, &mut self.surface) else {
            return None;
        };
        let size = window.inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return None;
        };
        if surface.resize(width, height).is_err() {
            return None;
        }
        let Ok(mut buffer) = surface.buffer_mut() else {
            return None;
        };
        buffer.fill(0);
        let pixels = self
            .last_frame
            .as_ref()
            .map_or(&[][..], entelechy_kernel::Image::pixels);
        let placement = if vp.width > 0 && vp.height > 0 {
            play::present_into(
                pixels,
                self.last_size.0,
                self.last_size.1,
                vp,
                size.width,
                size.height,
                &mut buffer,
            )
        } else {
            Placement::default()
        };
        if let Some(mark) = self.play.active_reticle() {
            hud::stamp_reticle(mark, &mut buffer, size.width, size.height);
        }
        if let Some((_, pen_panel)) = &self.pen_overlay {
            hud::stamp_keyed(pen_panel, &mut buffer, size.width, size.height);
        } else if let Some(panel) = self
            .cmd_overlay
            .as_ref()
            .map(|(_, p)| p)
            .or_else(|| self.play.panel())
        {
            hud::stamp(panel, &mut buffer, size.width, size.height);
        } else if let Some((_, insp_panel)) = &self.inspector_overlay {
            hud::stamp_keyed(insp_panel, &mut buffer, size.width, size.height);
        }
        let _ = buffer.present();
        Some(placement)
    }

    #[cfg(not(feature = "software-blit"))]
    fn blit(&mut self) -> Option<Placement> {
        None
    }
}
