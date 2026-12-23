//! Overlay dirty-key hashing and HUD / palette / inspector / pen panel builders.

use entelechy_gpu::present::{Overlay, Reticle};
use entelechy_session::play::hud;
use entelechy_session::play::{Placement, Play, View};

#[cfg(feature = "studio")]
use super::clock;
use super::{WindowHooks, WindowRunner};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StageOverlayKey {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale: u32,
    pub(super) tiles: Vec<(Placement, Placement, String, bool, bool)>,
    pub(super) footer: Option<String>,
    pub(super) cmd_rev: u64,
    pub(super) pen_rev: u64,
    pub(super) insp_rev: u64,
    pub(super) insp_open: bool,
    pub(super) mark_label: Option<(i32, i32, u8, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PenOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    place: Placement,
    pen_rev: u64,
    universe: Option<String>,
    cmd_rev: u64,
    has_cmd: bool,
    insp_rev: u64,
    has_insp: bool,
    hud_sig: Option<(u32, u32, u64)>,
    pub(super) mark_label: Option<(i32, i32, u8, String)>,
}

pub(super) fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(super) struct InspectorOverlayRef<'a> {
    pub(super) panel: &'a hud::Panel,
    pub(super) rev: u64,
    pub(super) dirty_rows: Option<(u32, u32)>,
}

impl<H: WindowHooks> WindowRunner<H> {
    #[cfg(feature = "studio")]
    pub(super) fn refresh_cmd_overlay(&mut self, view: View) -> bool {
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

    pub(super) fn active_universe_name(&self) -> Option<String> {
        self.session
            .multiverse_head()
            .and_then(|(b, ..)| b.map(str::to_owned))
            .or_else(|| self.session.stage_status().focused_branch)
            .or_else(|| Some("main".to_owned()))
    }

    pub(super) fn refresh_pen_overlay(
        &mut self,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        place: Placement,
    ) {
        if self.play.is_standalone() || win_w == 0 || win_h == 0 {
            self.pen_overlay = None;
            return;
        }
        let active_u = self.active_universe_name();
        let now_s = self.play.now();
        let out_sz = if self.last_size != (0, 0) {
            self.last_size
        } else {
            self.play.output_size()
        };
        let mark_label_info = self
            .play
            .attention()
            .active_mark(&place, out_sz, now_s)
            .and_then(|active| {
                let label = self.play.attention().mark(now_s)?.label.as_ref()?.clone();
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
        let need_pen = self.play.pen_active()
            || self.play.attention().has_strokes_for(active_u.as_deref())
            || mark_label_sig.is_some();
        let standalone = self.play.is_standalone();
        let has_insp = self.studio.inspector_panel(standalone).is_some();
        let has_hud = self.play.panel().is_some();
        let has_cmd = self.studio.cmd_panel(standalone).is_some();
        // When only a single layer (e.g. Inspector pill/drawer alone) is visible,
        // skip the fullscreen composite buffer and upload only that compact panel!
        let need_composite = need_pen || (has_insp && (has_hud || has_cmd));
        if !need_composite {
            self.pen_overlay = None;
            return;
        }
        let hud_sig = self
            .play
            .panel()
            .map(|p| (p.width, p.height, panel_sig(&p.pixels)));
        let key = PenOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            place,
            pen_rev: self.play.pen_revision(),
            universe: active_u.clone(),
            cmd_rev: self.studio.cmd_rev(standalone),
            has_cmd,
            insp_rev: self.studio.insp_rev(standalone),
            has_insp,
            hud_sig,
            mark_label: mark_label_sig,
        };
        if self.pen_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let mut panel = self.pen_overlay.take().map(|(_, p)| p).unwrap_or_default();
        hud::reset_panel(&mut panel, win_w, win_h, 0, false, Some((0, 0)));
        let att = self.play.attention();
        let mut count = 0usize;
        for stroke in att.strokes() {
            if !stroke.matches_universe(active_u.as_deref()) {
                continue;
            }
            count += 1;
            let pts: Vec<(f32, f32)> = stroke
                .points
                .iter()
                .map(|pt| pt.to_window(&place))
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
                    .map(|pt| pt.to_window(&place))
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
        if self.play.pen_active() {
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
        if let Some(hud_panel) = self.play.panel() {
            hud::stamp_panel_keyed(&mut panel, hud_panel);
        }
        if let Some(insp_panel) = self.studio.inspector_panel(standalone) {
            hud::stamp_panel_alpha(&mut panel, insp_panel);
        }
        if let Some(cmd_panel) = self.studio.cmd_panel(standalone) {
            hud::stamp_panel_keyed(&mut panel, cmd_panel);
        }
        self.pen_overlay_rev = self.pen_overlay_rev.wrapping_add(1).max(1);
        self.pen_overlay = Some((key, panel));
    }

    pub(super) fn overlay<'a>(
        play: &'a Play,
        cmd_panel: Option<&'a hud::Panel>,
        insp_panel: Option<InspectorOverlayRef<'a>>,
        pen_panel: Option<(&'a hud::Panel, u64)>,
    ) -> Option<Overlay<'a>> {
        let reticle = play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });
        if let Some((panel, rev)) = pen_panel {
            return Some(Overlay {
                pixels: &panel.pixels,
                width: panel.width,
                height: panel.height,
                centered: false,
                origin: Some((0, 0)),
                keyed: true,
                reticle,
                revision: Some(rev),
                dirty_rows: None,
            });
        }
        if let Some(insp) = insp_panel
            && cmd_panel.is_none()
            && play.panel().is_none()
        {
            return Some(Overlay {
                pixels: &insp.panel.pixels,
                width: insp.panel.width,
                height: insp.panel.height,
                centered: false,
                origin: insp.panel.origin,
                keyed: true,
                reticle,
                revision: Some(insp.rev),
                dirty_rows: insp.dirty_rows,
            });
        }
        let panel = cmd_panel.or_else(|| play.panel());
        match (panel, reticle) {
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
