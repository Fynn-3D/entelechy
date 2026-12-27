//! Thin native GPU/software overlay bridge delegating 100% of overlay
//! composition, dirty-row diffing, and Atom Pen layer caching to the unified
//! [`entelechy_studio::host::StudioHost`].

use entelechy_gpu::present::{Overlay, Reticle};
use entelechy_stage::{PlacedRect, Play, View};

#[cfg(feature = "studio")]
use super::clock;
use super::{WindowHooks, WindowRunner};

impl<H: WindowHooks> WindowRunner<H> {
    #[cfg(feature = "studio")]
    pub(super) fn refresh_cmd_overlay(&mut self, view: View) -> bool {
        let (win_w, win_h) = self.window_pixel_size(view);
        let scale_px = view.scale.round().max(1.0) as u32;
        self.studio.host.refresh_cmd_overlay(
            &self.session,
            self.play.is_standalone(),
            win_w,
            win_h,
            scale_px,
        )
    }

    #[cfg(not(feature = "studio"))]
    pub(super) fn refresh_cmd_overlay(&mut self, _view: View) -> bool {
        false
    }

    #[cfg(feature = "studio")]
    pub(super) fn refresh_inspector_overlay(&mut self, view: View) {
        let (win_w, win_h) = self.window_pixel_size(view);
        let scale_px = view.scale.round().max(1.0) as u32;
        let proto = self.hooks.protocol_status();
        let backend_label = self.hooks.backend_name().to_owned();
        let suppressed = self.play.is_standalone();
        self.studio.host.refresh_inspector_overlay(
            &mut self.session,
            &mut self.play,
            proto,
            &backend_label,
            suppressed,
            win_w,
            win_h,
            scale_px,
            clock(),
        );
    }

    #[cfg(not(feature = "studio"))]
    pub(super) fn refresh_inspector_overlay(&mut self, _view: View) {}

    #[cfg(feature = "studio")]
    pub(super) fn refresh_pen_overlay(
        &mut self,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        place: impl Into<PlacedRect>,
    ) {
        let out_sz = if self.last_size != (0, 0) {
            self.last_size
        } else {
            self.play.output_size()
        };
        self.studio.host.refresh_pen_overlay(
            &self.session,
            &self.play,
            self.play.is_standalone(),
            win_w,
            win_h,
            scale_px,
            place,
            out_sz,
        );
    }

    #[cfg(not(feature = "studio"))]
    pub(super) fn refresh_pen_overlay(
        &mut self,
        _win_w: u32,
        _win_h: u32,
        _scale_px: u32,
        _place: impl Into<PlacedRect>,
    ) {
    }

    pub(super) fn build_overlay<'a>(
        studio: &'a super::studio::StudioSlot,
        play: &'a Play,
    ) -> Option<Overlay<'a>> {
        let reticle = play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });
        #[cfg(feature = "studio")]
        {
            match (
                studio.host.resolve_overlay(play, play.is_standalone()),
                reticle,
            ) {
                (Some(ov), reticle) => Some(Overlay {
                    pixels: ov.pixels,
                    width: ov.width,
                    height: ov.height,
                    centered: ov.centered,
                    origin: ov.origin,
                    keyed: ov.keyed,
                    reticle,
                    revision: ov.revision,
                    dirty_rows: ov.dirty_rows,
                }),
                (None, Some(reticle)) => Some(Overlay {
                    pixels: &[],
                    width: 0,
                    height: 0,
                    centered: false,
                    origin: None,
                    keyed: false,
                    reticle: Some(reticle),
                    revision: None,
                    dirty_rows: None,
                }),
                (None, None) => None,
            }
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = studio;
            match (play.panel(), reticle) {
                (Some(panel), reticle) => Some(Overlay {
                    pixels: &panel.pixels,
                    width: panel.width,
                    height: panel.height,
                    centered: panel.centered,
                    origin: panel.origin,
                    keyed: false,
                    reticle,
                    revision: None,
                    dirty_rows: None,
                }),
                (None, Some(reticle)) => Some(Overlay {
                    pixels: &[],
                    width: 0,
                    height: 0,
                    centered: false,
                    origin: None,
                    keyed: false,
                    reticle: Some(reticle),
                    revision: None,
                    dirty_rows: None,
                }),
                (None, None) => None,
            }
        }
    }

    #[cfg(feature = "studio")]
    pub(super) fn window_pixel_size(&self, view: View) -> (u32, u32) {
        match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        }
    }
}
