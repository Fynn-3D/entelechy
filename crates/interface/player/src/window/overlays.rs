//! Overlay dirty-key hashing and HUD / palette / inspector / pen panel builders.

use entelechy_gpu::present::{Overlay, Reticle};
#[cfg(feature = "studio")]
use entelechy_session::play;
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

#[cfg(feature = "studio")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CmdOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    cmd_rev: u64,
    focused_branch: Option<String>,
    stage_page: usize,
    total_branches: usize,
}

#[cfg(feature = "studio")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InspectorStaticKey {
    width: u32,
    height: u32,
    scale: u32,
    chrome_rev: u64,
    theme: crate::theme::InspectorTheme,
    open: bool,
    paused: bool,
    serving: bool,
    listen_sig: u64,
    ms_tenths: Option<u32>,
    debug_tick: u64,
    working_tick: u64,
    preview_sig: u64,
    pen_active: bool,
    pen_color_idx: u8,
    mentions_rev: u64,
    active_strokes_sig: u64,
    selected_node_sig: u64,
    agents_sig: u64,
    stage_branch_sig: u64,
    stage_worlds: usize,
    scene_sig: u64,
    param_count: usize,
    overrides_sig: u64,
    capsule_sig: u64,
}

#[cfg(feature = "studio")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InspectorOverlayKey {
    base: InspectorStaticKey,
    canvas_rev: u64,
    graph_tick: u64,
}

#[cfg(feature = "studio")]
#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(feature = "studio")]
#[inline]
fn fnv_opt_str(s: Option<&str>) -> u64 {
    match s {
        Some(text) => fnv_bytes(0xcbf2_9ce4_8422_2325u64 ^ 1, text.as_bytes()),
        None => 0,
    }
}

#[cfg(feature = "studio")]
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
        if !self.studio_active() {
            return self.studio.cmd_overlay.take().is_some();
        }
        self.studio.cmd.tick_toast();
        if !self.studio.cmd.is_open() && self.studio.cmd.active_toast().is_none() {
            return self.studio.cmd_overlay.take().is_some();
        }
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
        let st = self.session.stage_status();
        let key = CmdOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            cmd_rev: self.studio.cmd.revision(),
            focused_branch: st.focused_branch,
            stage_page: st.page,
            total_branches: st.total_branches,
        };
        let needs_rebuild = self
            .studio
            .cmd_overlay
            .as_ref()
            .is_none_or(|(k, _)| *k != key);
        if needs_rebuild {
            self.studio.cmd_overlay = self
                .studio
                .cmd
                .render_panel(&self.session, win_w, win_h, scale_px)
                .map(|panel| (key, panel));
            return true;
        }
        false
    }

    #[cfg(not(feature = "studio"))]
    pub(super) fn refresh_cmd_overlay(&mut self, _view: View) -> bool {
        false
    }

    #[cfg(feature = "studio")]
    pub(super) fn refresh_inspector_overlay(&mut self, view: View) {
        if !self.studio_active() {
            self.studio.inspector_overlay = None;
            self.studio.inspector_dirty_rows = None;
            self.play.set_selected_node(None);
            self.play.set_telemetry_active(&mut self.session, false);
            return;
        }
        self.studio.inspector.tick();
        let selected_node = self
            .studio
            .inspector
            .selected_graph_node()
            .map(str::to_owned);
        self.play.set_selected_node(selected_node.clone());
        self.studio
            .inspector
            .sync_mentions(self.play.attention().mentions());
        self.play.set_telemetry_active(
            &mut self.session,
            self.studio.inspector.wants_debug_telemetry(),
        );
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
        let mut proto = self.hooks.protocol_status();
        let host_now = self.play.now();
        let online_now = self.play.online_agents();
        proto.online_agents = online_now.iter().map(|a| a.name.clone()).collect();
        let active_u_now = self.active_universe_name();
        self.studio
            .inspector
            .set_session_universe(active_u_now.clone());
        let busy_rec = self
            .play
            .attention()
            .mentions()
            .iter()
            .rev()
            .find(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
                    && active_u_now.as_deref().is_some_and(|u| {
                        m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(u)
                    })
            })
            .or_else(|| {
                self.play.attention().mentions().iter().rev().find(|m| {
                    m.role == play::attention::MentionRole::Human
                        && m.status == play::attention::MentionStatus::Working
                })
            });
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
        let working_tick =
            if proto.busy_agent.is_some() || self.play.attention().has_active_mentions() {
                (host_now * 4.0) as u64
            } else {
                0
            };
        let active_u = self.active_universe_name();
        let active_strokes: Vec<u64> = self
            .play
            .attention()
            .strokes()
            .iter()
            .filter(|s| s.matches_universe(active_u.as_deref()))
            .map(|s| s.id)
            .collect();
        let mut active_strokes_sig = 0xcbf2_9ce4_8422_2325u64 ^ (active_strokes.len() as u64);
        for &sid in &active_strokes {
            active_strokes_sig = fnv_bytes(active_strokes_sig, &sid.to_le_bytes());
        }
        let mut agents_sig = 0xcbf2_9ce4_8422_2325u64
            ^ (proto.online_agents.len() as u64)
            ^ (u64::from(proto.agent_running) << 32);
        for name in &proto.online_agents {
            agents_sig = fnv_bytes(agents_sig, name.as_bytes());
        }
        if let Some(busy) = &proto.busy_agent {
            agents_sig = fnv_bytes(agents_sig ^ 0x55AA, busy.as_bytes());
        }
        let selected_node_sig = fnv_opt_str(selected_node.as_deref());
        let mentions_rev = self.play.mentions_revision();
        let scene_sig = self
            .session
            .capsule_trust()
            .map(|t| fnv_opt_str(Some(t.title.as_str())))
            .or_else(|| {
                self.session
                    .graph()
                    .map(|g| fnv_opt_str(Some(g.name.as_str())))
            })
            .unwrap_or(0);
        let param_count = self.session.graph().map(|g| g.params.len()).unwrap_or(0);
        let mut overrides_sig = 0xcbf2_9ce4_8422_2325u64 ^ (self.session.params().len() as u64);
        for (k, v) in self.session.params() {
            overrides_sig = fnv_bytes(overrides_sig, k.as_bytes());
            overrides_sig = fnv_value(overrides_sig, v);
        }
        let capsule_sig = self
            .session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .or_else(|| {
                self.session
                    .forked_from()
                    .map(|h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])) ^ 1)
            })
            .unwrap_or(0);
        let ms_tenths = self.studio.frame_ms.map(|m| (m * 10.0).round() as u32);
        let debug_tick = if self.studio.inspector.wants_debug_telemetry() {
            (clock() * 4.0) as u64
        } else {
            0
        };
        let graph_tick = if self.studio.inspector.wants_graph_animation() && !self.play.paused() {
            (clock() * 24.0) as u64
        } else {
            0
        };
        let preview_sig = fnv_opt_str(self.play.preview_node().map(|n| n.0.as_ref()));
        let pen_active = self.play.pen_active();
        let pen_color_idx = match self.play.pen_color() {
            play::attention::PenColor::Crimson => 0,
            play::attention::PenColor::Gold => 1,
            play::attention::PenColor::Cyan => 2,
            play::attention::PenColor::Emerald => 3,
        };
        let st = self.session.stage_status();
        let stage_branch_sig = fnv_opt_str(st.focused_branch.as_deref());
        let stage_worlds = st.total_branches.max(1);
        let key = InspectorOverlayKey {
            base: InspectorStaticKey {
                width: win_w,
                height: win_h,
                scale: scale_px,
                chrome_rev: self.studio.inspector.chrome_revision(),
                theme: self.studio.inspector.theme(),
                open: self.studio.inspector.is_open(),
                paused: self.play.paused(),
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
            },
            canvas_rev: self.studio.inspector.canvas_revision(),
            graph_tick,
        };
        if self
            .studio
            .inspector_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let anim_time = if self.play.paused() {
            self.play.time() as f32
        } else {
            clock() as f32
        };

        // Fast-path 1 (24 Hz living dataflow tick): only `graph_tick` advanced;
        // update only the cached graph canvas animation layer in place with a
        // tight partial GPU row band.
        if let Some((prev_key, panel)) = &mut self.studio.inspector_overlay
            && prev_key.base == key.base
            && prev_key.canvas_rev == key.canvas_rev
            && prev_key.graph_tick != key.graph_tick
            && let Some(dirty) = self
                .studio
                .inspector
                .render_graph_animation_only(panel, anim_time)
        {
            *prev_key = key;
            self.studio.inspector_overlay_rev =
                self.studio.inspector_overlay_rev.wrapping_add(1).max(1);
            self.studio.inspector_dirty_rows = Some(dirty);
            return;
        }

        // Fast-path 2 (pure graph canvas interaction: pan, zoom, node drag, star hover):
        // outer chrome, tabs, splitter, and parameter pane are untouched; repaint
        // solely the graph canvas viewport in place and upload only its dirty rows.
        if let Some((prev_key, panel)) = &mut self.studio.inspector_overlay
            && prev_key.base == key.base
            && prev_key.canvas_rev != key.canvas_rev
        {
            let info = crate::inspector::InspectorFrameInfo {
                preview_node: self.play.preview_node().map(ToString::to_string),
                stats: self.play.stats_snapshot(),
                anim_time,
                ..Default::default()
            };
            if let Some(dirty) =
                self.studio
                    .inspector
                    .render_graph_canvas_only(panel, &self.session, &info)
            {
                *prev_key = key;
                self.studio.inspector_overlay_rev =
                    self.studio.inspector_overlay_rev.wrapping_add(1).max(1);
                self.studio.inspector_dirty_rows = Some(dirty);
                return;
            }
        }

        let scene_name = self
            .session
            .capsule_trust()
            .map(|t| t.title.clone())
            .or_else(|| self.session.graph().map(|g| g.name.clone()))
            .unwrap_or_else(|| "entelechy".to_owned());
        let preview_node = self.play.preview_node().map(ToString::to_string);
        let stage_branch = st.focused_branch.unwrap_or_else(|| "main".to_owned());
        let info = crate::inspector::InspectorFrameInfo {
            title: scene_name,
            backend: self.hooks.backend_name().to_owned(),
            frame_ms: self.studio.frame_ms,
            paused: self.play.paused(),
            protocol: proto,
            stats: self.play.stats_snapshot(),
            preview_node,
            pen_active,
            pen_color_idx,
            active_strokes,
            selected_node,
            mentions: self.play.attention().mentions().iter().cloned().collect(),
            stage_branch,
            stage_worlds,
            anim_time,
            host_now,
        };
        let mut panel = self
            .studio
            .inspector_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        self.studio.inspector.render_into_panel(
            &mut panel,
            &self.session,
            &info,
            win_w,
            win_h,
            scale_px,
        );
        if panel.width == 0 || panel.height == 0 {
            self.studio.inspector_overlay = None;
            self.studio.inspector_dirty_rows = None;
        } else {
            self.studio.inspector_overlay_rev =
                self.studio.inspector_overlay_rev.wrapping_add(1).max(1);
            self.studio.inspector_dirty_rows = None;
            self.studio.inspector_overlay = Some((key, panel));
        }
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
