//! Per-frame evaluation and thin GPU/software presentation for single-world
//! and Multiverse Stage viewports.

#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;

use entelechy_gpu::present::{Overlay, Reticle, Tile};
#[cfg(feature = "software-blit")]
use entelechy_stage as play;
use entelechy_stage::hud::{self, MultiverseTileBadge};
use entelechy_stage::{BackdropTransform, Frame, PlacedRect, Placement, View};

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
        let frame = self.play.frame(&mut self.session, view);
        self.say();
        match frame {
            Frame::Wait => {
                if self.play.panel().is_some() {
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
                self.sync_audio_after_frame(view, shown.sound);
                let presenting = clock();
                let (placement, path, downloaded) = self.show(display_handle);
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

    /// Evaluates every staged parallel universe and presents all tiles in a
    /// single zero-readback GPU pass (or software blit fallback).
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

        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(stage_frame.focused_sound);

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
                let overlay = (!overlay_panel.pixels.is_empty()).then_some(Overlay {
                    pixels: &overlay_panel.pixels,
                    width: overlay_panel.width,
                    height: overlay_panel.height,
                    centered: false,
                    origin: Some((0, 0)),
                    keyed: true,
                    reticle: None,
                    revision: None,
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
            let placed = placements
                .get(stage_frame.focused_index)
                .copied()
                .map(PlacedRect::from);
            self.play.landed_rect(placed, self.last_size);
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

    fn show_failed(&mut self) -> Option<PlacedRect> {
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return None;
            }
            let vp = Placement {
                x: 0,
                y: 0,
                width: size.width,
                height: size.height,
            };
            let overlay = Self::build_overlay(&self.play);
            if let Some(output) = self.last_output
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
                    BackdropTransform::IDENTITY,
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
    ) -> (Option<PlacedRect>, &'static str, bool) {
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            let size = self.window.as_ref().expect("checked").inner_size();
            if size.width == 0 || size.height == 0 {
                return (None, "window minimized", false);
            }
            let vp = Placement {
                x: 0,
                y: 0,
                width: size.width,
                height: size.height,
            };
            if let Some((device, width, height, encoding)) = self.session.on_device(output) {
                let overlay = Self::build_overlay(&self.play);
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
                        BackdropTransform::IDENTITY,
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
            if let Ok(image) = self.session.picture(output) {
                let (w, h) = (image.width(), image.height());
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    let overlay = Self::build_overlay(&self.play);
                    window.pre_present_notify();
                    display.present_pixels_in_view(
                        presenter,
                        image.pixels(),
                        w,
                        h,
                        vp,
                        BackdropTransform::IDENTITY,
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
            let window = self.window.as_ref().expect("checked");
            let presenter = self.presenter.as_mut().expect("checked");
            let display = self.display.as_ref().expect("checked");
            let overlay = Self::build_overlay(&self.play);
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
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
        Some(PlacedRect::from(placement))
    }

    #[cfg(not(feature = "software-blit"))]
    fn blit(&mut self) -> Option<PlacedRect> {
        None
    }
}
