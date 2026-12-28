//! Per-frame evaluation, thin GPU/software presentation, and delegation to the
//! unified [`entelechy_studio::host::StudioHost`] and [`entelechy_studio::stage::StageComposer`].

#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;
use std::time::Instant;

#[cfg(feature = "studio")]
use entelechy_gpu::present::{Overlay, Reticle, Tile};
#[cfg(feature = "software-blit")]
use entelechy_stage as play;
#[cfg(feature = "studio")]
use entelechy_stage::Placement;
#[cfg(all(feature = "software-blit", feature = "studio"))]
use entelechy_stage::hud;
use entelechy_stage::{Frame, PlacedRect, View, place_in_viewport};

use super::{WindowHooks, WindowRunner, clock, should_download_after_present_error};

impl<H: WindowHooks> WindowRunner<H> {
    /// Evaluates one frame and presents it to the window (and audio stream).
    pub fn frame(&mut self) -> Option<entelechy_graph::Report> {
        self.frame_inner(false)
    }

    /// Evaluates one frame unconditionally (bypassing Studio UI occlusion/gesture
    /// frame-skipping) for explicit Creation Protocol `evaluate` requests.
    pub fn frame_forced(&mut self) -> Option<entelechy_graph::Report> {
        self.frame_inner(true)
    }

    fn frame_inner(&mut self, force_eval: bool) -> Option<entelechy_graph::Report> {
        #[cfg(not(feature = "studio"))]
        let _ = force_eval;
        if let Some(gamepad) = &mut self.gamepad {
            gamepad.poll(&mut self.play);
        }
        if self.session.stage_is_active() {
            let view = self.view();
            return self.frame_stage(view);
        }
        if let Some((branch_a, branch_b)) = self.studio.compare_branches(self.play.is_standalone())
        {
            let view = self.view();
            return self.frame_compare(view, &branch_a, &branch_b);
        }
        // When minimized on Windows (`0x0`), avoid burning GPU work or touching
        // swapchain unless background protocol serving, replay, or audio needs ticks.
        let window_minimized = self.window.as_ref().is_some_and(|w| {
            let s = w.inner_size();
            s.width == 0 || s.height == 0
        });
        if window_minimized
            && !self.hooks.is_serving()
            && !self.play.replaying()
            && self.audio.is_none()
            && self.starting_audio.is_none()
        {
            return None;
        }
        self.reconcile_audio_before_frame();
        let view = self.view();
        let standalone = self.play.is_standalone();
        let backdrop_glided = self.studio.tick_backdrop(standalone);
        let backdrop_changed = backdrop_glided | self.studio.take_backdrop_changed(standalone);
        let probe_changed = if let Some(output) = self.last_output {
            self.studio
                .sample_probe_if_due(standalone, &mut self.session, &self.play, output)
        } else {
            false
        };
        let scope_changed =
            self.studio
                .sample_field_scope_if_due(standalone, &mut self.session, &self.play);
        let cmd_changed = self.refresh_cmd_overlay(view);
        let insp_rev_before = self.studio.insp_rev(standalone);
        #[cfg(feature = "studio")]
        let insp_user_changed = if self.studio_active() {
            self.studio.take_inspector_user_changed()
                || backdrop_changed
                || probe_changed
                || scope_changed
        } else {
            false
        };
        self.refresh_inspector_overlay(view);
        let insp_changed = self.studio.insp_rev(standalone) != insp_rev_before;

        #[cfg(feature = "studio")]
        if !force_eval && let Some(output) = self.last_output {
            let audio_active = self.audio.is_some();
            let audio_cushioned = !audio_active
                || self
                    .audio
                    .as_ref()
                    .is_none_or(|a| a.queued() >= (a.rate() as f32 * 0.055) as u32);
            if self.studio.host.should_skip_3d_eval(
                clock(),
                standalone,
                &self.session,
                &self.play,
                insp_changed || cmd_changed || backdrop_changed || probe_changed || scope_changed,
                insp_user_changed,
                self.hooks.is_serving(),
                audio_active,
                audio_cushioned,
                self.last_full_frame_ms,
            ) {
                let (placement, _, _) = self.show(output);
                if placement.is_some() {
                    self.play.landed_rect(placement, self.last_size);
                }
                return None;
            }
        }

        let eval_start = Instant::now();
        let frame = self.play.frame(&mut self.session, view);
        self.say();
        match frame {
            Frame::Wait => {
                if self.last_output.is_some()
                    && (insp_changed
                        || cmd_changed
                        || backdrop_changed
                        || probe_changed
                        || scope_changed
                        || self.studio.cmd_open(standalone))
                {
                    if let Some(output) = self.last_output {
                        let (placement, _, _) = self.show(output);
                        if placement.is_some() {
                            self.play.landed_rect(placement, self.last_size);
                        }
                    }
                } else if self.play.panel().is_some() {
                    let _ = self.show_blank_overlay();
                }
                None
            }
            Frame::Failed => {
                let placement = self.show_failed();
                self.play.landed_rect(placement, self.last_size);
                None
            }
            Frame::Shown(shown) => {
                let elapsed_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                self.studio.record_frame_ms(standalone, elapsed_ms);
                let display_handle = if self.session.is_picture(shown.picture) {
                    shown.picture
                } else {
                    self.session
                        .picture_of(&shown.report)
                        .unwrap_or(shown.picture)
                };
                self.last_output = Some(display_handle);
                let _ = self.studio.sample_probe_if_due(
                    standalone,
                    &mut self.session,
                    &self.play,
                    display_handle,
                );
                let _ = self.studio.sample_field_scope_if_due(
                    standalone,
                    &mut self.session,
                    &self.play,
                );
                // Feed or synchronize audio before swapchain presentation so
                // VSync or display waits never delay the sound ring.
                self.sync_audio_after_frame(view, shown.sound);
                let presenting = clock();
                let (placement, path, downloaded) = self.show(display_handle);
                let full_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                self.last_full_frame_ms = Some(match self.last_full_frame_ms {
                    Some(prev) => prev * 0.70 + full_ms * 0.30,
                    None => full_ms,
                });
                self.play.placed_in(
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

    /// Evaluates every staged parallel universe through the unified
    /// [`entelechy_studio::stage::StageComposer`] and presents all tiles in a
    /// single zero-readback GPU pass (or software blit fallback).
    #[cfg(feature = "studio")]
    fn frame_stage(&mut self, view: View) -> Option<entelechy_graph::Report> {
        if self.sound_worker.is_some()
            || self.starting_audio.is_some()
            || self.pending_audio_slice.is_some()
        {
            self.stop_sound_worker();
        }
        let window_minimized = self.window.as_ref().is_some_and(|window| {
            let s = window.inner_size();
            s.width == 0 || s.height == 0
        });
        let (win_w, win_h) = self.window_pixel_size(view);
        let scale_px = view.scale.round().max(1.0) as u32;
        let proto = self.hooks.protocol_status();
        let backend_label = self.hooks.backend_name().to_owned();
        let standalone = self.play.is_standalone();
        let stage_frame = self.studio.host.evaluate_stage_frame(
            &mut self.session,
            &mut self.play,
            view,
            win_w,
            win_h,
            scale_px,
            clock(),
            standalone,
            proto,
            &backend_label,
        );
        self.say();

        // Route audio exclusively from the focused universe.
        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(stage_frame.focused_sound);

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
                            placed: None,
                            reticle: if tile.focused { focused_reticle } else { None },
                        });
                    } else {
                        gpu_tiles.push(Tile {
                            device: None,
                            width: 0,
                            height: 0,
                            encoding: entelechy_kernel::Encoding::Word,
                            cell: tile.cell,
                            placed: None,
                            reticle: None,
                        });
                    }
                }
                let overlay = self
                    .studio
                    .host
                    .stage
                    .overlay_panel()
                    .map(|(p, rev)| Overlay {
                        pixels: &p.pixels,
                        width: p.width,
                        height: p.height,
                        centered: false,
                        origin: Some((0, 0)),
                        keyed: true,
                        reticle: None,
                        revision: Some(rev),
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
                        self.studio.mark_inspector_uploaded();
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
                if let Some((panel, _)) = self.studio.host.stage.overlay_panel() {
                    hud::stamp_keyed(panel, &mut buffer, size.width, size.height);
                }
                let _ = buffer.present();
                self.studio.mark_inspector_uploaded();
                presented_placements = Some(placements);
            }
        }

        let placements = presented_placements
            .unwrap_or_else(|| stage_frame.tiles.iter().map(|t| t.cell).collect());
        let (_, focused_size) = self.studio.host.stage.update_presented_placements(
            &stage_frame,
            &placements,
            &presented_sizes,
            &mut self.play,
        );
        if let Some(focused_tile) = stage_frame.tiles.get(stage_frame.focused_index) {
            self.last_output = focused_tile.picture;
            if focused_size != (0, 0) {
                self.last_size = focused_size;
            }
        }
        stage_frame.focused_report
    }

    /// Evaluates two parallel Multiverse branches side-by-side and presents
    /// them through the live optical-glass A/B Wipe Curtain in a single
    /// zero-readback GPU pass (sharing Backdrop pan/zoom synchronously on both
    /// universes), with full software-blit fallback for CPU/JIT backends.
    #[cfg(feature = "studio")]
    fn frame_compare(
        &mut self,
        view: View,
        branch_a: &str,
        branch_b: &str,
    ) -> Option<entelechy_graph::Report> {
        let window_minimized = self.window.as_ref().is_some_and(|w| {
            let s = w.inner_size();
            s.width == 0 || s.height == 0
        });
        if window_minimized {
            return None;
        }
        let standalone = self.play.is_standalone();
        let (win_w, win_h) = self.window_pixel_size(view);
        let scale_px = view.scale.round().max(1.0) as u32;
        let _ = self.studio.tick_backdrop(standalone);
        let _ = self.studio.take_backdrop_changed(standalone);
        let vp = self.scene_viewport(win_w, win_h, scale_px);
        let (focused_ctx, base_ctx, sync_due) = self.play.take_stage_contexts(view);
        let pair = match self.session.evaluate_compare_pair(
            branch_a,
            branch_b,
            &focused_ctx,
            &base_ctx,
            vp.width.max(1),
            vp.height.max(1),
            view.scale,
            sync_due,
        ) {
            Ok(pair) => pair,
            Err(why) => {
                self.studio.close_compare();
                self.studio.show_toast(standalone, &why, true);
                return None;
            }
        };
        self.say();
        self.studio
            .record_frame_ms(standalone, pair.left.frame_ms as f32);
        self.studio.update_compare_meta(
            standalone,
            (pair.left.world_hash_short.clone(), pair.left.frame_ms),
            (pair.right.world_hash_short.clone(), pair.right.frame_ms),
        );
        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(pair.focused_sound);

        let backdrop = self.studio.backdrop_transform(standalone);
        let (clip_a, clip_b) = self.studio.compare_split_clips(standalone, vp);

        let mut presented_place: Option<PlacedRect> = None;
        let mut presented_size = self.last_size;

        // Zero-readback GPU A/B wipe curtain presentation (2 clipped tiles sharing Backdrop rect).
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            if vp.width == 0 || vp.height == 0 {
                let _ = self.refresh_cmd_overlay(view);
                self.refresh_inspector_overlay(view);
                self.refresh_pen_overlay(win_w, win_h, scale_px, PlacedRect::default());
                let overlay = Self::build_overlay(&self.studio, &self.play);
                let window = self.window.as_ref().expect("checked");
                let presenter = self.presenter.as_mut().expect("checked");
                let display = self.display.as_ref().expect("checked");
                window.pre_present_notify();
                if display
                    .present_blank(presenter, win_w, win_h, overlay)
                    .is_ok()
                {
                    self.studio.mark_inspector_uploaded();
                }
                presented_place = Some(PlacedRect::default());
            } else {
                let dev_a = pair.left.picture.and_then(|h| self.session.on_device(h));
                let dev_b = pair.right.picture.and_then(|h| self.session.on_device(h));
                if let (Some((_, wa, ha, _)), Some((_, wb, hb, _))) = (dev_a, dev_b) {
                    let place_a = place_in_viewport(wa, ha, vp, backdrop);
                    let place_b = place_in_viewport(wb, hb, vp, backdrop);
                    presented_size = (wa, ha);
                    let _ = self.studio.sample_probe_compare_if_due(
                        standalone,
                        &mut self.session,
                        &self.play,
                        vp,
                        (pair.left.picture, &pair.left.branch),
                        (pair.right.picture, &pair.right.branch),
                    );
                    let _ = self.studio.sample_field_scope_if_due(
                        standalone,
                        &mut self.session,
                        &self.play,
                    );
                    let _ = self.refresh_cmd_overlay(view);
                    self.refresh_inspector_overlay(view);
                    self.refresh_pen_overlay(win_w, win_h, scale_px, place_a);

                    let dev_a = pair.left.picture.and_then(|h| self.session.on_device(h));
                    let dev_b = pair.right.picture.and_then(|h| self.session.on_device(h));
                    if let (Some((da, wa, ha, ea)), Some((db, wb, hb, eb))) = (dev_a, dev_b) {
                        let gpu_tiles = [
                            Tile {
                                device: Some(da),
                                width: wa,
                                height: ha,
                                encoding: ea,
                                cell: clip_a,
                                placed: Some(place_a),
                                reticle: None,
                            },
                            Tile {
                                device: Some(db),
                                width: wb,
                                height: hb,
                                encoding: eb,
                                cell: clip_b,
                                placed: Some(place_b),
                                reticle: None,
                            },
                        ];
                        let overlay = Self::build_overlay(&self.studio, &self.play);
                        let result = {
                            let window = self.window.as_ref().expect("checked");
                            let presenter = self.presenter.as_mut().expect("checked");
                            let display = self.display.as_ref().expect("checked");
                            window.pre_present_notify();
                            display.present_tiles(presenter, &gpu_tiles, win_w, win_h, overlay)
                        };
                        if let Ok(Some(_)) = result {
                            self.studio.mark_inspector_uploaded();
                            self.last_present_error = None;
                            presented_place = Some(place_a);
                        }
                    }
                } else {
                    // Fallback when either branch output is host-resident (e.g. CPU/JIT routed
                    // node on a GPU presenter): compose left/right host pixels cleanly into one
                    // upload buffer or keep Studio overlays alive over blank stage.
                    let _ = self.refresh_cmd_overlay(view);
                    self.refresh_inspector_overlay(view);
                    self.refresh_pen_overlay(win_w, win_h, scale_px, PlacedRect::default());
                    let overlay = Self::build_overlay(&self.studio, &self.play);
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    if display
                        .present_blank(presenter, win_w, win_h, overlay)
                        .is_ok()
                    {
                        self.studio.mark_inspector_uploaded();
                    }
                    presented_place = Some(PlacedRect::default());
                }
            }
        }

        // Software blit fallback (CPU / JIT backends or non-resident outputs).
        #[cfg(feature = "software-blit")]
        if presented_place.is_none() && self.window.is_some() && self.surface.is_some() {
            let size = self.window.as_ref().expect("checked").inner_size();
            let img_a = pair.left.picture.and_then(|h| self.session.picture(h).ok());
            let img_b = pair
                .right
                .picture
                .and_then(|h| self.session.picture(h).ok());
            let (wa, ha) = img_a
                .as_ref()
                .map(|i| (i.width(), i.height()))
                .unwrap_or(self.last_size);
            let place_a = if vp.width > 0 && vp.height > 0 {
                place_in_viewport(wa, ha, vp, backdrop)
            } else {
                PlacedRect::default()
            };
            presented_size = (wa, ha);
            let _ = self.studio.sample_probe_compare_if_due(
                standalone,
                &mut self.session,
                &self.play,
                vp,
                (pair.left.picture, &pair.left.branch),
                (pair.right.picture, &pair.right.branch),
            );
            let _ =
                self.studio
                    .sample_field_scope_if_due(standalone, &mut self.session, &self.play);
            let _ = self.refresh_cmd_overlay(view);
            self.refresh_inspector_overlay(view);
            self.refresh_pen_overlay(size.width, size.height, scale_px, place_a);
            if let Some(surface) = &mut self.surface
                && let (Some(w), Some(h)) =
                    (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
                && surface.resize(w, h).is_ok()
                && let Ok(mut buffer) = surface.buffer_mut()
            {
                buffer.fill(0x000A_0B0E);
                if let Some(img) = &img_a {
                    let _ = play::present_into_transformed(
                        img.pixels(),
                        img.width(),
                        img.height(),
                        clip_a,
                        place_a,
                        size.width,
                        size.height,
                        &mut buffer,
                    );
                }
                if let Some(img) = &img_b {
                    let place_b = place_in_viewport(img.width(), img.height(), vp, backdrop);
                    let _ = play::present_into_transformed(
                        img.pixels(),
                        img.width(),
                        img.height(),
                        clip_b,
                        place_b,
                        size.width,
                        size.height,
                        &mut buffer,
                    );
                }
                self.studio.stamp_cpu_pixels(
                    &self.play,
                    standalone,
                    &mut buffer,
                    size.width,
                    size.height,
                );
                let _ = buffer.present();
                self.studio.mark_inspector_uploaded();
                presented_place = Some(place_a);
            }
        }

        if let Some(h) = pair.left.picture {
            self.last_output = Some(h);
        }
        if presented_size != (0, 0) {
            self.last_size = presented_size;
        }
        self.play.landed_rect(presented_place, presented_size);
        pair.focused_report
    }

    #[cfg(not(feature = "studio"))]
    fn frame_compare(
        &mut self,
        _view: View,
        _branch_a: &str,
        _branch_b: &str,
    ) -> Option<entelechy_graph::Report> {
        None
    }

    #[cfg(not(feature = "studio"))]
    fn frame_stage(&mut self, _view: View) -> Option<entelechy_graph::Report> {
        None
    }

    fn show_blank_overlay(&mut self) -> bool {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placed_rect();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            let overlay = Self::build_overlay(&self.studio, &self.play);
            window.pre_present_notify();
            let presented = display
                .present_blank(presenter, size.width, size.height, overlay)
                .unwrap_or(false);
            if presented {
                self.studio.mark_inspector_uploaded();
            }
            return presented;
        }
        self.blit().is_some()
    }

    fn show_failed(&mut self) -> Option<PlacedRect> {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placed_rect();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        let vp_opt = self.window.as_ref().map(|w| {
            let size = w.inner_size();
            let scale_px = w.scale_factor().round().max(1.0) as u32;
            self.scene_viewport(size.width, size.height, scale_px)
        });
        let backdrop = self.studio.backdrop_transform(self.play.is_standalone());
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return None;
            }
            let vp = vp_opt.unwrap_or_default();
            let overlay = Self::build_overlay(&self.studio, &self.play);
            if vp.width > 0
                && vp.height > 0
                && let Some(output) = self.last_output
                && let Some((device, width, height, encoding)) = self.session.on_device(output)
            {
                window.pre_present_notify();
                if let Ok(placement) = display.present_in_view(
                    presenter,
                    device,
                    width,
                    height,
                    encoding,
                    vp,
                    backdrop,
                    size.width,
                    size.height,
                    overlay,
                ) {
                    if placement.is_some() {
                        self.studio.mark_inspector_uploaded();
                    }
                    return placement;
                }
            }
            window.pre_present_notify();
            if display
                .present_blank(presenter, size.width, size.height, overlay)
                .is_ok()
            {
                self.studio.mark_inspector_uploaded();
            }
            return None;
        }
        self.blit()
    }

    fn show(
        &mut self,
        output: entelechy_kernel::Handle,
    ) -> (Option<PlacedRect>, &'static str, bool) {
        let backdrop = self.studio.backdrop_transform(self.play.is_standalone());
        let dev_dims = self
            .window
            .as_ref()
            .zip(self.session.on_device(output))
            .map(|(w, (_, width, height, _))| {
                let size = w.inner_size();
                let scale_px = w.scale_factor().round().max(1.0) as u32;
                let vp = self.scene_viewport(size.width, size.height, scale_px);
                let place = if vp.width > 0 && vp.height > 0 {
                    place_in_viewport(width, height, vp, backdrop)
                } else {
                    PlacedRect::default()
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
                let overlay = Self::build_overlay(&self.studio, &self.play);
                if vp.width == 0 || vp.height == 0 {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    if display
                        .present_blank(presenter, size.width, size.height, overlay)
                        .is_ok()
                    {
                        self.studio.mark_inspector_uploaded();
                    }
                    self.last_size = (width, height);
                    return (Some(PlacedRect::default()), "inspector maximized", false);
                }
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present_in_view(
                        presenter,
                        device,
                        width,
                        height,
                        encoding,
                        vp,
                        backdrop,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.studio.mark_inspector_uploaded();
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
            if vp.width == 0 || vp.height == 0 {
                self.refresh_pen_overlay(size.width, size.height, scale_px, PlacedRect::default());
                let window = self.window.as_ref().expect("checked");
                let presenter = self.presenter.as_mut().expect("checked");
                let display = self.display.as_ref().expect("checked");
                let overlay = Self::build_overlay(&self.studio, &self.play);
                window.pre_present_notify();
                let _ = display.present_blank(presenter, size.width, size.height, overlay);
                return (Some(PlacedRect::default()), "inspector maximized", false);
            }
            if let Ok(image) = self.session.picture(output) {
                let (w, h) = (image.width(), image.height());
                let place = place_in_viewport(w, h, vp, backdrop);
                self.refresh_pen_overlay(size.width, size.height, scale_px, place);
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    let overlay = Self::build_overlay(&self.studio, &self.play);
                    window.pre_present_notify();
                    display.present_pixels_in_view(
                        presenter,
                        image.pixels(),
                        w,
                        h,
                        vp,
                        backdrop,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.studio.mark_inspector_uploaded();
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
            self.refresh_pen_overlay(size.width, size.height, scale_px, PlacedRect::default());
            let window = self.window.as_ref().expect("checked");
            let presenter = self.presenter.as_mut().expect("checked");
            let display = self.display.as_ref().expect("checked");
            let overlay = Self::build_overlay(&self.studio, &self.play);
            window.pre_present_notify();
            if display
                .present_blank(presenter, size.width, size.height, overlay)
                .is_ok()
            {
                self.studio.mark_inspector_uploaded();
            }
            return (Some(PlacedRect::default()), "blank with overlay", false);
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
    fn blit(&mut self) -> Option<PlacedRect> {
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
        let backdrop = self.studio.backdrop_transform(self.play.is_standalone());
        let planned_place = if vp.width > 0 && vp.height > 0 {
            place_in_viewport(self.last_size.0, self.last_size.1, vp, backdrop)
        } else {
            PlacedRect::default()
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
            play::present_into_transformed(
                pixels,
                self.last_size.0,
                self.last_size.1,
                vp,
                planned_place,
                size.width,
                size.height,
                &mut buffer,
            )
        } else {
            PlacedRect::default()
        };
        self.studio.stamp_cpu_pixels(
            &self.play,
            self.play.is_standalone(),
            &mut buffer,
            size.width,
            size.height,
        );
        let _ = buffer.present();
        Some(placement)
    }

    #[cfg(not(feature = "software-blit"))]
    fn blit(&mut self) -> Option<PlacedRect> {
        None
    }
}
