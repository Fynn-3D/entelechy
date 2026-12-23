//! Unified Multiverse Stage compositor shared verbatim by Native Rust Player
//! (`entelechy-player`) and WebAssembly / C ABI hosts (`entelechy-ffi`).
//!
//! Owns stage viewport insetting under docked Studio panels, 4 Hz tile badges
//! with live `@agent...` indicators, per-tile clipped Atom Pen annotations,
//! Studio Inspector / Command Palette alpha compositing, single-click focus &
//! double-click fullscreen zoom routing, and Atom Pen tile targeting.

use std::collections::BTreeMap;

use entelechy_session::play::hud;
use entelechy_session::play::{Placement, Play, View, placement};
use entelechy_session::{Session, StageBackground, StageFrame};

use crate::host::StudioHost;
use crate::inspector::ProtocolStatus;

/// Active Multiverse Stage tile geometry and universe identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageTileCell {
    /// Tile bounding cell in physical window pixels.
    pub cell: Placement,
    /// Letterboxed picture rectangle inside [`Self::cell`].
    pub image: Placement,
    /// Universe branch name displayed in this tile.
    pub branch: String,
    /// Native output image dimensions `(width, height)` in pixels.
    pub size: (u32, u32),
}

/// Outcome of a primary pointer press on a Multiverse Stage tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageClickOutcome {
    /// Click did not land inside any visible stage tile.
    NotHit,
    /// Click landed on the already-focused tile (pass through to the game).
    FocusedAlready(usize),
    /// Click switched stage focus to tile `index`.
    Focused(usize),
    /// Double-click toggled fullscreen zoom on tile `index`.
    ToggledZoom(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StageOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    tiles: Vec<(Placement, Placement, String, bool, bool)>,
    footer: Option<String>,
    cmd_rev: u64,
    pen_rev: u64,
    insp_rev: u64,
    insp_open: bool,
    mark_label: Option<(i32, i32, u8, String)>,
}

/// Hardware-independent Multiverse Stage compositor embedded inside
/// [`StudioHost`].
#[derive(Default)]
pub struct StageComposer {
    cells: Vec<StageTileCell>,
    last_click: Option<(usize, f64)>,
    overlay: Option<(StageOverlayKey, hud::Panel)>,
    overlay_rev: u64,
    badge_tick_s: Option<f64>,
    badge_labels: Vec<String>,
}

/// Fits an image of `(width, height)` inside `cell`, preserving aspect ratio
/// and centering it within `cell` (identical to `entelechy_gpu::present::placement_in`).
pub fn placement_in(width: u32, height: u32, cell: Placement) -> Placement {
    if width == 0 || height == 0 || cell.width == 0 || cell.height == 0 {
        return Placement::default();
    }
    let inner = placement(width, height, cell.width, cell.height);
    Placement {
        x: cell.x.saturating_add(inner.x),
        y: cell.y.saturating_add(inner.y),
        width: inner.width,
        height: inner.height,
    }
}

/// Resolved Atom Pen drawing target on a Multiverse Stage tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PenStageTarget {
    /// Letterboxed image rectangle inside the hit tile.
    pub image: Placement,
    /// Native image output dimensions `(width, height)`.
    pub size: (u32, u32),
    /// Universe branch name of the hit tile.
    pub universe: Option<String>,
    /// Whether clicking this tile switched the stage's focused universe.
    pub focus_changed: bool,
}

impl StageComposer {
    /// Creates an empty [`StageComposer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all cached stage tiles, badges, click timers, and overlay buffers.
    pub fn clear(&mut self) {
        self.cells.clear();
        self.last_click = None;
        self.overlay = None;
        self.badge_tick_s = None;
        self.badge_labels.clear();
    }

    /// Drops only the cached stage overlay panel (e.g., when Studio mounts or unmounts).
    #[inline]
    pub fn clear_overlay(&mut self) {
        self.overlay = None;
    }

    /// Forces per-tile badge labels to refresh on the next stage frame.
    #[inline]
    pub fn invalidate_badges(&mut self) {
        self.badge_tick_s = None;
    }

    /// Currently laid-out stage tile cells.
    #[inline]
    pub fn cells(&self) -> &[StageTileCell] {
        &self.cells
    }

    /// Cached composited Multiverse Stage overlay panel and monotonic revision.
    #[inline]
    pub fn overlay_panel(&self) -> Option<(&hud::Panel, u64)> {
        self.overlay.as_ref().map(|(_, p)| (p, self.overlay_rev))
    }

    /// Evaluates every staged universe into the Studio-aware stage viewport,
    /// refreshes 4 Hz tile badges (including live `@agent...` tags), refreshes
    /// Studio Inspector / Command overlays, and builds the cached stage HUD
    /// panel with clipped per-tile Atom Pen strokes and Studio alpha compositing.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_compose(
        &mut self,
        session: &mut Session,
        play: &mut Play,
        studio: &mut StudioHost,
        view: View,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        now_s: f64,
        suppressed: bool,
        proto: ProtocolStatus,
        backend_label: &str,
    ) -> StageFrame {
        let stage_vp = studio.stage_viewport(suppressed, win_w, win_h, scale_px);
        let (focused_ctx, base_ctx, sync_due) = play.take_stage_contexts(view);
        let mut stage_frame = session.evaluate_stage_frame_with_sync(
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

        // Refresh per-tile badge labels immediately on structural/focus/error/AI
        // changes, and otherwise at 4 Hz so GPU overlay uploads stay at 0 B/frame.
        let bg_tag = if session.stage_background() == StageBackground::Frozen {
            " · hold"
        } else {
            ""
        };
        let active_agents_by_branch: BTreeMap<String, String> = play
            .attention()
            .mentions()
            .iter()
            .filter(|m| {
                m.role == entelechy_session::play::attention::MentionRole::Human
                    && m.status == entelechy_session::play::attention::MentionStatus::Working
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
        let tick_due = self.badge_tick_s.is_none_or(|t| now_s - t >= 0.25)
            || self.badge_labels.len() != stage_frame.tiles.len();
        if tick_due {
            self.badge_tick_s = Some(now_s);
            self.badge_labels = stage_frame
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
            for (idx, t) in stage_frame.tiles.iter().enumerate() {
                if let Some(label) = self.badge_labels.get_mut(idx) {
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

        if studio.is_active(suppressed) {
            let _ = studio.cmd.tick_toast();
            let _ = studio.refresh_cmd_overlay(session, suppressed, win_w, win_h, scale_px);
            studio.refresh_inspector_overlay(
                session,
                play,
                proto,
                backend_label,
                suppressed,
                win_w,
                win_h,
                scale_px,
                now_s,
            );
        }

        let stage_st = session.stage_status();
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

        let tile_img_info: Vec<(Placement, (u32, u32))> = stage_frame
            .tiles
            .iter()
            .map(|t| {
                let sz = t
                    .picture
                    .and_then(|h| session.runtime().host().image_size(h).ok())
                    .unwrap_or((0, 0));
                let img_place = if sz.0 > 0 && sz.1 > 0 {
                    placement_in(sz.0, sz.1, t.cell)
                } else {
                    t.cell
                };
                (img_place, sz)
            })
            .collect();

        let focused_mark_info = {
            let now_play = play.now();
            let focused_place = tile_img_info
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((Placement::default(), (0, 0)));
            let focused_cell = stage_frame
                .tiles
                .get(stage_frame.focused_index)
                .map(|t| t.cell);
            play.attention()
                .active_mark(&focused_place.0, focused_place.1, now_play)
                .and_then(|active| {
                    let label = play.attention().mark(now_play)?.label.as_ref()?.clone();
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

        let cmd_rev = if studio.is_active(suppressed) {
            studio.cmd.revision()
        } else {
            0
        };
        let insp_rev = if studio.is_active(suppressed) {
            studio.inspector_overlay_rev()
        } else {
            0
        };
        let insp_open = studio.is_active(suppressed) && studio.inspector.is_open();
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
                        tile_img_info.get(i).map_or(t.cell, |(p, _)| *p),
                        self.badge_labels.get(i).cloned().unwrap_or_default(),
                        t.focused,
                        t.error.is_some(),
                    )
                })
                .collect(),
            footer: Some(footer.clone()),
            cmd_rev,
            pen_rev: play.pen_revision(),
            insp_rev,
            insp_open,
            mark_label: stage_mark_sig,
        };

        if self.overlay.as_ref().is_none_or(|(k, _)| *k != overlay_key) {
            let badges: Vec<hud::MultiverseTileBadge<'_>> = stage_frame
                .tiles
                .iter()
                .enumerate()
                .map(|(i, t)| hud::MultiverseTileBadge {
                    cell: t.cell,
                    label: self.badge_labels.get(i).map(String::as_str).unwrap_or(""),
                    focused: t.focused,
                    failed: t.error.is_some(),
                })
                .collect();
            let mut panel =
                hud::multiverse_overlay_with_footer(&badges, Some(&footer), win_w, win_h, scale_px);
            if !suppressed {
                let att = play.attention();
                for (i, t) in stage_frame.tiles.iter().enumerate() {
                    let img_place = tile_img_info.get(i).map_or(t.cell, |(p, _)| *p);
                    if img_place.width == 0 || img_place.height == 0 {
                        continue;
                    }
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
                if play.pen_active() {
                    let focused_u = stage_st.focused_branch.as_deref();
                    let count = att
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(focused_u))
                        .count();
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
            }
            if let Some(insp) = studio.inspector_ref(suppressed) {
                hud::stamp_panel_alpha(&mut panel, insp.panel);
            }
            if let Some(cmd_panel) = studio.cmd_panel(suppressed) {
                hud::stamp_panel_keyed(&mut panel, cmd_panel);
            }
            self.overlay = Some((overlay_key, panel));
            self.overlay_rev = self.overlay_rev.wrapping_add(1).max(1);
        }

        self.cells = stage_frame
            .tiles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (img_place, sz) = tile_img_info.get(i).copied().unwrap_or((t.cell, (0, 0)));
                StageTileCell {
                    cell: t.cell,
                    image: img_place,
                    branch: t.branch.clone(),
                    size: sz,
                }
            })
            .collect();
        if let Some(cell) = self.cells.get(stage_frame.focused_index) {
            play.landed(Some(cell.image), cell.size);
        }
        stage_frame
    }

    /// Updates cached tile placements and sizes after GPU or software presentation
    /// completes, keeping `play.landed(...)` synced to the focused tile.
    pub fn update_presented_placements(
        &mut self,
        stage_frame: &StageFrame,
        placements: &[Placement],
        sizes: &[(u32, u32)],
        play: &mut Play,
    ) -> (Option<Placement>, (u32, u32)) {
        let prev_sizes: Vec<(u32, u32)> = self.cells.iter().map(|c| c.size).collect();
        self.cells = stage_frame
            .tiles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let img_place = placements.get(i).copied().unwrap_or(t.cell);
                let presented_sz = sizes.get(i).copied().unwrap_or((0, 0));
                let sz = if presented_sz != (0, 0) {
                    presented_sz
                } else {
                    prev_sizes.get(i).copied().unwrap_or((0, 0))
                };
                StageTileCell {
                    cell: t.cell,
                    image: img_place,
                    branch: t.branch.clone(),
                    size: sz,
                }
            })
            .collect();
        if let Some(cell) = self.cells.get(stage_frame.focused_index) {
            play.landed(Some(cell.image), cell.size);
            (Some(cell.image), cell.size)
        } else {
            (None, (0, 0))
        }
    }

    /// Handles a left-button press on the Multiverse Stage: single-click focuses
    /// an unfocused universe tile, double-click (within 320 ms) toggles fullscreen
    /// zoom on that tile.
    pub fn handle_tile_click(
        &mut self,
        x: f64,
        y: f64,
        now_s: f64,
        session: &mut Session,
        play: &mut Play,
    ) -> StageClickOutcome {
        if !session.stage_is_active() || self.cells.is_empty() {
            return StageClickOutcome::NotHit;
        }
        let cx = x.max(0.0) as u32;
        let cy = y.max(0.0) as u32;
        let Some(hit_idx) = self.cells.iter().position(|tile| {
            cx >= tile.cell.x
                && cy >= tile.cell.y
                && cx < tile.cell.x.saturating_add(tile.cell.width)
                && cy < tile.cell.y.saturating_add(tile.cell.height)
        }) else {
            return StageClickOutcome::NotHit;
        };
        if let Some((prev_idx, prev_at)) = self.last_click
            && prev_idx == hit_idx
            && (now_s - prev_at) <= 0.32
        {
            self.last_click = None;
            let _ = session.stage_focus_index(hit_idx);
            session.stage_toggle_enabled();
            play.wake();
            return StageClickOutcome::ToggledZoom(hit_idx);
        }
        self.last_click = Some((hit_idx, now_s));
        if hit_idx != session.stage_focused_index() {
            let _ = session.stage_focus_index(hit_idx);
            let tile = &self.cells[hit_idx];
            play.landed(Some(tile.image), tile.size);
            play.wake();
            return StageClickOutcome::Focused(hit_idx);
        }
        StageClickOutcome::FocusedAlready(hit_idx)
    }

    /// Resolves the Atom Pen drawing target under `(x, y)` when Multiverse Stage
    /// is active, focusing the hit tile when needed.
    pub fn pen_target_at(
        &self,
        x: f64,
        y: f64,
        session: &mut Session,
        fallback_size: (u32, u32),
    ) -> Option<PenStageTarget> {
        if !session.stage_is_active() || self.cells.is_empty() {
            return None;
        }
        let ux = x.max(0.0) as u32;
        let uy = y.max(0.0) as u32;
        let hit_idx = self.cells.iter().position(|tile| {
            ux >= tile.cell.x
                && uy >= tile.cell.y
                && ux < tile.cell.x.saturating_add(tile.cell.width)
                && uy < tile.cell.y.saturating_add(tile.cell.height)
        })?;
        let focus_changed = hit_idx != session.stage_focused_index();
        if focus_changed {
            let _ = session.stage_focus_index(hit_idx);
        }
        let tile = &self.cells[hit_idx];
        let sz = if tile.size != (0, 0) {
            tile.size
        } else {
            fallback_size
        };
        Some(PenStageTarget {
            image: tile.image,
            size: sz,
            universe: Some(tile.branch.clone()),
            focus_changed,
        })
    }
}
