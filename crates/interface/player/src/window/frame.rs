//! Per-frame evaluation and thin GPU/software presentation for single-world
//! and Multiverse Stage viewports.

#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;

use entelechy_gpu::present::{Overlay, Reticle, Tile};
#[cfg(feature = "software-blit")]
use entelechy_stage as play;
use entelechy_stage::hud::{self, MultiverseTileBadge};
use entelechy_stage::{Frame, Placement, View};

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
        // When minimized on Windows (`0x0`), avoid burning GPU work or touching
        // swapchain unless background protocol serving, replay, or audio needs ticks.
        if self.is_minimized()
            && !self.hooks.is_serving()
            && !self.play.replaying()
            && self.audio.is_none()
            && self.starting_audio.is_none()
        {
            return None;
        }
        self.reconcile_audio_before_frame();
        let full_view = self.view();
        let target_view = if self.hooks.shell_active()
            && let Some([_, _, vw, vh]) = self.hooks.shell_route().viewport
        {
            View {
                window: [vw.floor().max(1.0), vh.floor().max(1.0)],
                ..full_view
            }
        } else {
            full_view
        };
        let frame = self.play.frame(&mut self.session, target_view);
        self.say();
        match frame {
            Frame::Wait => {
                if self.play.panel().is_some() {
                    let _ = self.show_blank_overlay();
                }
                None
            }
            Frame::Failed => {
                let placement = if self.hooks.shell_active()
                    && let Some(shell_pic) = self.hooks.shell_step(
                        &mut self.session,
                        &mut self.play,
                        full_view,
                        target_view,
                        self.last_output,
                        self.last_size,
                    ) {
                    self.sync_audio_pause();
                    self.sync_shell_cursor();
                    self.present_handle(true, shell_pic).0
                } else {
                    self.sync_shell_cursor();
                    self.show_failed()
                };
                self.play.landed(placement, self.last_size);
                None
            }
            Frame::Shown(shown) => {
                let display_handle = if self.session.is_picture(shown.picture) {
                    shown.picture
                } else {
                    self.session
                        .picture_of(&shown.report)
                        .unwrap_or(shown.picture)
                };
                self.last_output = Some(display_handle);
                // Feed or synchronize audio before swapchain presentation so
                // VSync or display waits never delay the sound ring.
                self.sync_audio_after_frame(target_view, shown.sound);
                let world_size = self
                    .session
                    .runtime()
                    .host()
                    .image_size(display_handle)
                    .unwrap_or(self.last_size);
                let (placement, path, downloaded, present_elapsed) = if self.hooks.shell_active()
                    && let Some(shell_pic) = self.hooks.shell_step(
                        &mut self.session,
                        &mut self.play,
                        full_view,
                        target_view,
                        Some(display_handle),
                        world_size,
                    ) {
                    let presenting = clock();
                    let (shell_placement, path, downloaded) = self.present_handle(true, shell_pic);
                    let present_elapsed = clock() - presenting;
                    self.sync_audio_pause();
                    self.sync_shell_cursor();
                    let target_placement = self
                        .hooks
                        .shell_route()
                        .viewport
                        .map(|[vx, vy, vw, vh]| {
                            let vp_w = vw.max(1.0).round() as u32;
                            let vp_h = vh.max(1.0).round() as u32;
                            let inner =
                                entelechy_stage::placement(world_size.0, world_size.1, vp_w, vp_h);
                            Placement {
                                x: (vx.max(0.0).round() as u32).saturating_add(inner.x),
                                y: (vy.max(0.0).round() as u32).saturating_add(inner.y),
                                width: inner.width,
                                height: inner.height,
                            }
                        })
                        .or(shell_placement);
                    (target_placement, path, downloaded, present_elapsed)
                } else {
                    self.sync_shell_cursor();
                    let presenting = clock();
                    let (placement, path, downloaded) = self.present_handle(false, display_handle);
                    (placement, path, downloaded, clock() - presenting)
                };
                self.play
                    .placed(placement, world_size, path, downloaded, present_elapsed);
                if self.shell_cursor == 0
                    && let Some(look) = self.play.pointer_look(&mut self.session, &shown.report)
                {
                    self.pointer_look = Some(look);
                }
                Some(shown.report)
            }
        }
    }

    /// Evaluates every staged parallel universe and presents all tiles in a
    /// single zero-readback GPU pass (or software blit fallback).
    fn frame_stage(&mut self, view: View) -> Option<entelechy_graph::Report> {
        if self.sound_worker.is_some()
            || self.starting_audio.is_some()
            || self.pending_audio_slice.is_some()
        {
            self.stop_sound_worker();
        }
        let window_minimized = self.is_minimized();
        let (win_w, win_h) = self.window_pixel_size(view);
        let scale_px = view.scale.round().max(1.0) as u32;
        let (focused_ctx, base_ctx, sync_due) = self.play.take_stage_contexts(view);
        if sync_due {
            for line in self.session.sync_lines() {
                self.play.say(line);
            }
        }
        let stage_frame =
            self.session
                .evaluate_stage_frame(&focused_ctx, &base_ctx, win_w, win_h, view.scale);
        self.say();

        let paused = self.play.paused();
        if let Some(audio) = &mut self.audio {
            audio.set_paused(paused);
        }
        if !paused {
            self.sound(stage_frame.focused_sound);
        }

        let labels: Vec<String> = stage_frame
            .tiles
            .iter()
            .map(|tile| {
                let n = tile.index + 1;
                if tile.error.is_some() {
                    format!("[{n}] {} · err", tile.branch)
                } else {
                    format!("[{n}] {} · {:.1}ms", tile.branch, tile.frame_ms)
                }
            })
            .collect();
        let badges: Vec<MultiverseTileBadge<'_>> = stage_frame
            .tiles
            .iter()
            .zip(labels.iter())
            .map(|(tile, label)| MultiverseTileBadge {
                cell: tile.cell,
                label,
                focused: tile.focused,
                failed: tile.error.is_some(),
            })
            .collect();
        let overlay_panel = hud::multiverse_overlay(&badges, win_w, win_h, scale_px);
        let focused_reticle = self.play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });

        let mut presented_placements: Option<Vec<Placement>> = None;
        let mut presented_sizes: Vec<(u32, u32)> = vec![(0, 0); stage_frame.tiles.len()];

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
                let overlay = (!overlay_panel.pixels.is_empty()).then_some(Overlay {
                    pixels: &overlay_panel.pixels,
                    width: overlay_panel.width,
                    height: overlay_panel.height,
                    centered: false,
                    origin: Some((0, 0)),
                    keyed: true,
                    reticle: None,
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
                if !overlay_panel.pixels.is_empty() {
                    hud::stamp_keyed(&overlay_panel, &mut buffer, size.width, size.height);
                }
                let _ = buffer.present();
                presented_placements = Some(placements);
            }
        }

        let placements = presented_placements
            .unwrap_or_else(|| stage_frame.tiles.iter().map(|t| t.cell).collect());
        self.stage_cells = stage_frame.tiles.iter().map(|t| t.cell).collect();
        if let Some(focused_tile) = stage_frame.tiles.get(stage_frame.focused_index) {
            self.last_output = focused_tile.picture;
            let focused_size = presented_sizes
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((0, 0));
            if focused_size != (0, 0) {
                self.last_size = focused_size;
            }
            let placed = placements.get(stage_frame.focused_index).copied();
            self.play.landed(placed, self.last_size);
        }
        stage_frame.focused_report
    }

    fn show_blank_overlay(&mut self) -> bool {
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            let overlay = Self::build_overlay(&self.play);
            window.pre_present_notify();
            return display
                .present_blank(presenter, size.width, size.height, overlay)
                .unwrap_or(false);
        }
        self.blit().is_some()
    }

    fn show_failed(&mut self) -> Option<Placement> {
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return None;
            }
            let overlay = Self::build_overlay(&self.play);
            if let Some(output) = self.last_output
                && let Some((device, width, height, encoding)) = self.session.on_device(output)
            {
                window.pre_present_notify();
                if let Ok(placement) = display.present(
                    presenter,
                    device,
                    width,
                    height,
                    encoding,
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

    fn present_handle(
        &mut self,
        use_shell: bool,
        output: entelechy_kernel::Handle,
    ) -> (Option<Placement>, &'static str, bool) {
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            let size = self.window.as_ref().expect("checked").inner_size();
            if size.width == 0 || size.height == 0 {
                return (None, "window minimized", false);
            }
            let resident = if use_shell {
                self.hooks.shell_session().and_then(|s| s.on_device(output))
            } else {
                self.session.on_device(output)
            };
            if let Some((device, width, height, encoding)) = resident {
                let overlay = if use_shell {
                    None
                } else {
                    Self::build_overlay(&self.play)
                };
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present(
                        presenter,
                        device,
                        width,
                        height,
                        encoding,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        if !use_shell {
                            self.last_size = (width, height);
                        }
                        return (Some(placement), "presented on the device", false);
                    }
                    Ok(None) => {
                        if !use_shell {
                            self.last_size = (width, height);
                        }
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
            let host_image = if use_shell {
                self.hooks
                    .shell_session_mut()
                    .and_then(|s| s.picture(output).ok())
            } else {
                self.session.picture(output).ok()
            };
            if let Some(image) = host_image {
                let (w, h) = (image.width(), image.height());
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    let overlay = if use_shell {
                        None
                    } else {
                        Self::build_overlay(&self.play)
                    };
                    window.pre_present_notify();
                    display.present_pixels(
                        presenter,
                        image.pixels(),
                        w,
                        h,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        if !use_shell {
                            self.last_size = (w, h);
                        }
                        return (Some(placement), "uploaded to device presenter", false);
                    }
                    Ok(None) => {
                        if !use_shell {
                            self.last_size = (w, h);
                        }
                        return (None, "window not ready", false);
                    }
                    Err(error) => {
                        self.note_present_error("host present", &error);
                        return (None, "window not ready", false);
                    }
                }
            }
            let window = self.window.as_ref().expect("checked");
            let presenter = self.presenter.as_mut().expect("checked");
            let display = self.display.as_ref().expect("checked");
            let overlay = Self::build_overlay(&self.play);
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
            return (Some(Placement::default()), "blank with overlay", false);
        }
        let downloaded_image = if use_shell {
            self.hooks
                .shell_session_mut()
                .and_then(|s| s.picture(output).ok())
        } else {
            self.session.picture(output).ok()
        };
        let downloaded = match downloaded_image {
            Some(image) => {
                if !use_shell {
                    self.last_size = (image.width(), image.height());
                }
                self.last_frame = Some(image);
                true
            }
            None => false,
        };
        (self.blit(), "downloaded and blitted", downloaded)
    }

    #[cfg(feature = "software-blit")]
    fn blit(&mut self) -> Option<Placement> {
        if self.presenter.is_some() && self.last_frame.is_none() {
            return None;
        }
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
        let placement = play::present(
            pixels,
            self.last_size.0,
            self.last_size.1,
            size.width,
            size.height,
            &mut buffer,
        );
        if let Some(mark) = self.play.active_reticle() {
            hud::stamp_reticle(mark, &mut buffer, size.width, size.height);
        }
        if let Some(panel) = self.play.panel() {
            hud::stamp(panel, &mut buffer, size.width, size.height);
        }
        let _ = buffer.present();
        Some(placement)
    }

    #[cfg(not(feature = "software-blit"))]
    fn blit(&mut self) -> Option<Placement> {
        None
    }
}
