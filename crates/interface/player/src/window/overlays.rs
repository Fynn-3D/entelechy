//! Minimal GPU overlay adapter wrapping `Play`'s stage/HUD panel and optional
//! attention reticle.

use entelechy_gpu::present::{Overlay, Reticle};
use entelechy_stage::Play;

use super::{WindowHooks, WindowRunner};

impl<H: WindowHooks> WindowRunner<H> {
    pub(super) fn build_overlay(play: &Play) -> Option<Overlay<'_>> {
        let reticle = play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });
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
