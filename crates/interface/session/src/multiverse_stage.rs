//! Live Multiverse Stage: multi-universe split-screen layout, per-tile frame
//! evaluation, and focus routing inside one shared [`Session`] and GPU device.

use std::time::Instant;

use entelechy_kernel::{Context, Handle};
use entelechy_rules::placement::Placement;

use crate::Session;
use crate::multiverse::DEFAULT_BRANCH;

/// Maximum number of universes rendered simultaneously on the split-screen stage
/// (3×3 grid).
pub const MAX_STAGE_TILES: usize = 9;

/// How unfocused universe tiles behave while the Multiverse Stage is visible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageBackground {
    /// Every staged universe evaluates every frame at live frame rate.
    #[default]
    Live,
    /// Only the focused universe steps continuously; unfocused tiles display
    /// their last GPU-resident output Handle and refresh whenever mutated.
    Frozen,
}

impl StageBackground {
    /// Wire spelling for protocol and HUD status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Frozen => "frozen",
        }
    }
}

/// Live split-screen stage state stored inside [`crate::multiverse::Multiverse`].
#[derive(Clone, Debug, Default)]
pub(crate) struct MultiverseStage {
    pub(crate) enabled: bool,
    pub(crate) branches: Vec<String>,
    pub(crate) focused: usize,
    pub(crate) background: StageBackground,
}

impl MultiverseStage {
    /// Ensures `focused` stays in bounds after adding/removing branches.
    pub(crate) fn clamp_focus(&mut self) {
        if self.branches.is_empty() {
            self.focused = 0;
        } else if self.focused >= self.branches.len() {
            self.focused = self.branches.len() - 1;
        }
    }

    /// Removes `branch` from the stage list if present and clamps focus.
    pub(crate) fn remove_branch(&mut self, branch: &str) {
        if let Some(pos) = self.branches.iter().position(|b| b == branch) {
            self.branches.remove(pos);
            if self.focused > pos {
                self.focused -= 1;
            }
            self.clamp_focus();
            if self.branches.len() <= 1 {
                self.enabled = false;
            }
        }
    }

    /// Currently focused branch name on the stage, if any.
    pub(crate) fn focused_branch(&self) -> Option<&str> {
        self.branches.get(self.focused).map(String::as_str)
    }

    /// Whether multi-tile split-screen rendering should be active right now.
    pub(crate) fn is_grid_active(&self) -> bool {
        self.enabled && self.branches.len() >= 2
    }
}

/// Mutation request for `op: "universe", action: "stage"`.
#[derive(Clone, Debug, Default)]
pub struct StageConfig {
    /// Replace the staged branch list cleanly (1..=9 branches).
    pub branches: Option<Vec<String>>,
    /// Append one branch to the stage (if not already present).
    pub add: Option<String>,
    /// Remove one branch from the stage.
    pub remove: Option<String>,
    /// Focus a branch by name (adds it to the stage if not already staged).
    pub focus: Option<String>,
    /// Explicitly enable or disable split-screen grid presentation.
    pub enabled: Option<bool>,
    /// Set unfocused tile stepping policy (`Live` or `Frozen`).
    pub background: Option<StageBackground>,
    /// Clear the stage back to single-universe fullscreen mode.
    pub clear: bool,
}

/// Read-only status of one tile on the Multiverse Stage.
#[derive(Clone, Debug, PartialEq)]
pub struct StageTileSummary {
    /// 0-based grid slot index.
    pub index: usize,
    /// Branch name displayed in this tile.
    pub branch: String,
    /// Short content-addressed `world_hash` prefix.
    pub world_hash_short: String,
    /// Scene root display name, if document-backed.
    pub scene_root: Option<String>,
    /// Whether this tile currently owns keyboard, pointer, gamepad, and audio focus.
    pub focused: bool,
    /// Last evaluated frame time in milliseconds.
    pub frame_ms: f64,
    /// Last compile or evaluation error on this tile, if any.
    pub error: Option<String>,
}

/// Snapshot of the live Multiverse Stage configuration and telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct StageStatus {
    /// Whether split-screen grid mode is enabled.
    pub enabled: bool,
    /// Whether >= 2 tiles are actively displayed in a grid.
    pub active: bool,
    /// Grid columns for the current tile count.
    pub cols: u32,
    /// Grid rows for the current tile count.
    pub rows: u32,
    /// Index of the focused tile.
    pub focused_index: usize,
    /// Name of the focused branch, if any.
    pub focused_branch: Option<String>,
    /// Background stepping policy (`live` or `frozen`).
    pub background: StageBackground,
    /// Ordered tiles currently mounted on the stage.
    pub tiles: Vec<StageTileSummary>,
}

/// One evaluated universe tile produced by [`Session::evaluate_stage_frame`].
#[derive(Clone, Debug)]
pub struct StageTileFrame {
    /// 0-based tile index.
    pub index: usize,
    /// Branch name.
    pub branch: String,
    /// Cell rectangle in physical window pixels.
    pub cell: Placement,
    /// GPU/Host resident primary output `Image` Handle, if available.
    pub picture: Option<Handle>,
    /// Whether this tile owns focus.
    pub focused: bool,
    /// Last frame time in milliseconds.
    pub frame_ms: f64,
    /// Last compile/runtime error message, if any.
    pub error: Option<String>,
}

/// Complete multi-universe stage frame returned to the Player presenter.
#[derive(Clone, Debug)]
pub struct StageFrame {
    /// Evaluated tiles in grid order.
    pub tiles: Vec<StageTileFrame>,
    /// Index of the focused tile.
    pub focused_index: usize,
    /// Audio output Handle from the focused tile alone (prevents multi-game audio overlap).
    pub focused_sound: Option<Handle>,
    /// Full evaluation report from the focused universe, when it succeeded.
    pub focused_report: Option<entelechy_graph::Report>,
}

/// Computes `(cols, rows, cells)` for `count` tiles inside `(win_w, win_h)`
/// physical pixels with a crisp 2-pixel gutter between cells.
pub fn stage_grid(count: usize, win_w: u32, win_h: u32) -> (u32, u32, Vec<Placement>) {
    let n = count.clamp(1, MAX_STAGE_TILES);
    let (cols, rows): (u32, u32) = match n {
        1 => (1, 1),
        2 => (2, 1),
        3..=4 => (2, 2),
        5..=6 => (3, 2),
        _ => (3, 3),
    };
    if win_w == 0 || win_h == 0 {
        return (cols, rows, vec![Placement::default(); n]);
    }
    let gap = if n > 1 { 2u32 } else { 0u32 };
    let total_gap_x = gap.saturating_mul(cols.saturating_sub(1));
    let total_gap_y = gap.saturating_mul(rows.saturating_sub(1));
    let avail_w = win_w.saturating_sub(total_gap_x);
    let avail_h = win_h.saturating_sub(total_gap_y);
    let base_w = avail_w / cols;
    let base_h = avail_h / rows;
    let rem_w = avail_w % cols;
    let rem_h = avail_h % rows;

    let mut cells = Vec::with_capacity(n);
    for idx in 0..n {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let x = col * base_w + col.min(rem_w) + col * gap;
        let y = row * base_h + row.min(rem_h) + row * gap;
        let w = base_w + u32::from(col < rem_w);
        let h = base_h + u32::from(row < rem_h);
        cells.push(Placement {
            x,
            y,
            width: w,
            height: h,
        });
    }
    (cols, rows, cells)
}

impl Session {
    /// Whether the Multiverse Stage currently displays >= 2 parallel universes
    /// side by side.
    pub fn stage_is_active(&self) -> bool {
        self.multiverse.stage.is_grid_active()
    }

    /// Number of branches currently staged on the Multiverse Stage.
    pub fn stage_tile_count(&self) -> usize {
        self.multiverse.stage.branches.len()
    }

    /// Focused tile index on the Multiverse Stage.
    pub fn stage_focused_index(&self) -> usize {
        self.multiverse.stage.focused
    }

    /// Background stepping mode (`Live` or `Frozen`) for unfocused tiles.
    pub fn stage_background(&self) -> StageBackground {
        self.multiverse.stage.background
    }

    /// Read-only status of the Multiverse Stage.
    pub fn stage_status(&self) -> StageStatus {
        let st = &self.multiverse.stage;
        let (cols, rows, _) = stage_grid(st.branches.len().max(1), 1280, 720);
        let tiles = st
            .branches
            .iter()
            .enumerate()
            .map(|(index, branch)| {
                let (world_hash_short, scene_root) = self
                    .multiverse
                    .branch_tip_summary(branch)
                    .unwrap_or_else(|| ("00000000".to_owned(), None));
                let (frame_ms, error) = self.multiverse.workspace_telemetry(branch);
                StageTileSummary {
                    index,
                    branch: branch.clone(),
                    world_hash_short,
                    scene_root,
                    focused: index == st.focused,
                    frame_ms,
                    error,
                }
            })
            .collect();
        StageStatus {
            enabled: st.enabled,
            active: st.is_grid_active(),
            cols,
            rows,
            focused_index: st.focused,
            focused_branch: st.focused_branch().map(str::to_owned),
            background: st.background,
            tiles,
        }
    }

    /// Updates the live Multiverse Stage configuration (`op: "universe", action: "stage"`).
    pub fn universe_stage(&mut self, cfg: StageConfig) -> Result<StageStatus, String> {
        self.ensure_multiverse()?;

        if cfg.clear {
            self.multiverse.stage.branches.clear();
            self.multiverse.stage.enabled = false;
            self.multiverse.stage.focused = 0;
            return Ok(self.stage_status());
        }

        if let Some(bg) = cfg.background {
            self.multiverse.stage.background = bg;
        }

        if let Some(list) = cfg.branches {
            if list.len() > MAX_STAGE_TILES {
                return Err(format!(
                    "stage supports at most {MAX_STAGE_TILES} universes simultaneously, got {}",
                    list.len()
                ));
            }
            let mut deduped = Vec::with_capacity(list.len());
            for name in list {
                if !self.multiverse.has_branch(&name) {
                    return Err(format!("unknown branch `{name}` for stage"));
                }
                if !deduped.contains(&name) {
                    deduped.push(name);
                }
            }
            self.multiverse.stage.branches = deduped;
            self.multiverse.stage.clamp_focus();
            if cfg.enabled.is_none() {
                self.multiverse.stage.enabled = self.multiverse.stage.branches.len() >= 2;
            }
        }

        if let Some(name) = cfg.add {
            if !self.multiverse.has_branch(&name) {
                return Err(format!("unknown branch `{name}` to add to stage"));
            }
            if !self.multiverse.stage.branches.contains(&name) {
                // Seed the current HEAD branch as tile 0 when first building a stage.
                if self.multiverse.stage.branches.is_empty()
                    && let Some(head) = self.multiverse.current_head_branch()
                    && head != name
                {
                    self.multiverse.stage.branches.push(head.to_owned());
                }
                if self.multiverse.stage.branches.len() >= MAX_STAGE_TILES {
                    return Err(format!(
                        "stage already holds the maximum {MAX_STAGE_TILES} universes"
                    ));
                }
                self.multiverse.stage.branches.push(name);
            }
            if cfg.enabled.is_none() && self.multiverse.stage.branches.len() >= 2 {
                self.multiverse.stage.enabled = true;
            }
        }

        if let Some(name) = cfg.remove {
            self.multiverse.stage.remove_branch(&name);
        }

        if let Some(name) = cfg.focus {
            if !self.multiverse.has_branch(&name) {
                return Err(format!("unknown branch `{name}` to focus on stage"));
            }
            if let Some(pos) = self
                .multiverse
                .stage
                .branches
                .iter()
                .position(|b| b == &name)
            {
                self.multiverse.stage.focused = pos;
            } else {
                if self.multiverse.stage.branches.len() >= MAX_STAGE_TILES {
                    return Err(format!(
                        "stage already holds the maximum {MAX_STAGE_TILES} universes"
                    ));
                }
                self.multiverse.stage.branches.push(name.clone());
                self.multiverse.stage.focused = self.multiverse.stage.branches.len() - 1;
            }
            self.universe_checkout(&name, false)?;
        }

        if let Some(en) = cfg.enabled {
            if en && self.multiverse.stage.branches.len() < 2 {
                // Auto-populate up to MAX_STAGE_TILES live branches when enabling
                // the grid with fewer than 2 explicitly staged branches.
                let mut auto = Vec::new();
                if let Some(head) = self.multiverse.current_head_branch() {
                    auto.push(head.to_owned());
                } else if self.multiverse.has_branch(DEFAULT_BRANCH) {
                    auto.push(DEFAULT_BRANCH.to_owned());
                }
                for branch in self.multiverse.branch_names() {
                    if !auto.contains(&branch) && auto.len() < MAX_STAGE_TILES {
                        auto.push(branch);
                    }
                }
                self.multiverse.stage.branches = auto;
                self.multiverse.stage.clamp_focus();
            }
            self.multiverse.stage.enabled = en && self.multiverse.stage.branches.len() >= 2;
        }

        // Keep HEAD aligned with the focused tile whenever the stage is active.
        if self.multiverse.stage.is_grid_active()
            && let Some(focused) = self.multiverse.stage.focused_branch().map(str::to_owned)
            && self.multiverse.current_head_branch() != Some(focused.as_str())
        {
            self.universe_checkout(&focused, false)?;
        }

        Ok(self.stage_status())
    }

    /// Focuses tile `index` on the Multiverse Stage and switches `HEAD` to its
    /// branch cleanly so keyboard, mouse, gamepad, and audio follow immediately.
    pub fn stage_focus_index(&mut self, index: usize) -> Result<StageStatus, String> {
        let Some(branch) = self.multiverse.stage.branches.get(index).cloned() else {
            return Err(format!("stage tile index {index} out of range"));
        };
        self.multiverse.stage.focused = index;
        if self.multiverse.current_head_branch() != Some(branch.as_str()) {
            self.universe_checkout(&branch, false)?;
        }
        Ok(self.stage_status())
    }

    /// Toggles between Multiverse Grid mode and fullscreen focused mode (`F2` / double-click).
    pub fn stage_toggle_enabled(&mut self) -> StageStatus {
        let next = !self.multiverse.stage.is_grid_active();
        let _ = self.universe_stage(StageConfig {
            enabled: Some(next),
            ..StageConfig::default()
        });
        self.stage_status()
    }

    /// Toggles unfocused tiles between `Live` (60 FPS) and `Frozen` (cached GPU output).
    pub fn stage_toggle_background(&mut self) -> StageStatus {
        self.multiverse.stage.background = match self.multiverse.stage.background {
            StageBackground::Live => StageBackground::Frozen,
            StageBackground::Frozen => StageBackground::Live,
        };
        self.stage_status()
    }

    /// Evaluates one frame across every universe mounted on the Multiverse Stage
    /// inside this single [`Session`] (sharing one GPU device & Host memory).
    ///
    /// - `focused_ctx` carries full live keyboard, pointer (already mapped to the
    ///   focused tile's output space), gamepad, and audio queue state.
    /// - `base_ctx` carries only clock/window metadata with neutral input so
    ///   unfocused tiles advance autonomously without hijacking player controls.
    /// - Leaves the focused branch installed as `HEAD` on return.
    pub fn evaluate_stage_frame(
        &mut self,
        focused_ctx: &Context,
        base_ctx: &Context,
        win_w: u32,
        win_h: u32,
        scale: f32,
    ) -> StageFrame {
        self.evaluate_stage_frame_with_sync(focused_ctx, base_ctx, win_w, win_h, scale, false)
    }

    /// Evaluates every staged universe for the current frame, optionally
    /// polling on-disk hot-reload (`sync_due: true`, typically at 4 Hz) across
    /// every staged branch so external edits land live on any tile.
    pub fn evaluate_stage_frame_with_sync(
        &mut self,
        focused_ctx: &Context,
        base_ctx: &Context,
        win_w: u32,
        win_h: u32,
        scale: f32,
        sync_due: bool,
    ) -> StageFrame {
        // Confirm any overlapping single-scene frame before swapping workspaces
        // across parallel universes in the same tick.
        if self.overlaps() {
            let _ = self.confirm();
            let _ = self.set_overlap(false);
        }

        let branches = self.multiverse.stage.branches.clone();
        let focused_index = self
            .multiverse
            .stage
            .focused
            .min(branches.len().saturating_sub(1));
        let background = self.multiverse.stage.background;
        let (_, _, cells) = stage_grid(branches.len().max(1), win_w, win_h);

        let mut tiles = Vec::with_capacity(branches.len());
        let mut focused_sound = None;
        let mut focused_report = None;

        // Evaluate unfocused tiles first, then the focused tile last so the
        // focused branch stays installed as HEAD with warm audio & attention state.
        let mut order: Vec<usize> = (0..branches.len())
            .filter(|&i| i != focused_index)
            .collect();
        if focused_index < branches.len() {
            order.push(focused_index);
        }

        let mut results: Vec<Option<StageTileFrame>> = vec![None; branches.len()];
        for idx in order {
            let branch = &branches[idx];
            let cell = cells[idx];
            let is_focused = idx == focused_index;

            // Fast path for frozen unfocused tiles that already have a fresh
            // GPU-resident output Handle.
            if !is_focused
                && background == StageBackground::Frozen
                && !sync_due
                && let Some((cached, frame_ms, err)) = self.multiverse.cached_tile_output(branch)
            {
                results[idx] = Some(StageTileFrame {
                    index: idx,
                    branch: branch.clone(),
                    cell,
                    picture: Some(cached),
                    focused: false,
                    frame_ms,
                    error: err,
                });
                continue;
            }

            // Switch to this branch cleanly (O(1) workspace + CoW handle swap).
            if self.multiverse.current_head_branch() != Some(branch.as_str())
                && let Err(err) = self.universe_checkout(branch, false)
            {
                self.multiverse
                    .record_workspace_telemetry(branch, 0.0, Some(err.clone()));
                results[idx] = Some(StageTileFrame {
                    index: idx,
                    branch: branch.clone(),
                    cell,
                    picture: None,
                    focused: is_focused,
                    frame_ms: 0.0,
                    error: Some(err),
                });
                continue;
            }

            #[cfg(feature = "documents")]
            if sync_due {
                let events = self.sync();
                if !events.is_empty() && !is_focused && background == StageBackground::Frozen {
                    self.multiverse_invalidate_tile_output(branch);
                }
                if !is_focused
                    && background == StageBackground::Frozen
                    && events.is_empty()
                    && let Some((cached, frame_ms, err)) =
                        self.multiverse.cached_tile_output(branch)
                {
                    results[idx] = Some(StageTileFrame {
                        index: idx,
                        branch: branch.clone(),
                        cell,
                        picture: Some(cached),
                        focused: false,
                        frame_ms,
                        error: err,
                    });
                    continue;
                }
            }
            #[cfg(not(feature = "documents"))]
            let _ = sync_due;

            let mut ctx = if is_focused { *focused_ctx } else { *base_ctx };
            ctx.window = [cell.width.max(1) as f32, cell.height.max(1) as f32];
            ctx.scale = scale.max(1.0);
            self.set_window(Some((ctx.window, ctx.scale)));

            let started = Instant::now();
            match self.evaluate(&ctx) {
                Ok(report) => {
                    let frame_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let picture = primary_image_output(self, &report);
                    if let Some(h) = picture {
                        self.multiverse_cache_tile_output(branch, h);
                    }
                    self.multiverse
                        .record_workspace_telemetry(branch, frame_ms, None);
                    if is_focused {
                        focused_sound = primary_sound_output(self, &report);
                        focused_report = Some(report);
                    }
                    results[idx] = Some(StageTileFrame {
                        index: idx,
                        branch: branch.clone(),
                        cell,
                        picture,
                        focused: is_focused,
                        frame_ms,
                        error: None,
                    });
                }
                Err(err) => {
                    let frame_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let msg = err.to_string();
                    self.multiverse
                        .record_workspace_telemetry(branch, frame_ms, Some(msg.clone()));
                    let cached = self
                        .multiverse
                        .cached_tile_output(branch)
                        .map(|(h, _, _)| h);
                    results[idx] = Some(StageTileFrame {
                        index: idx,
                        branch: branch.clone(),
                        cell,
                        picture: cached,
                        focused: is_focused,
                        frame_ms,
                        error: Some(msg),
                    });
                }
            }
        }

        for slot in results.into_iter().flatten() {
            tiles.push(slot);
        }

        StageFrame {
            tiles,
            focused_index,
            focused_sound,
            focused_report,
        }
    }
}

fn primary_image_output(session: &Session, report: &entelechy_graph::Report) -> Option<Handle> {
    let host = session.runtime().host();
    for (_, handle) in &report.outputs {
        if host.image_size(*handle).is_ok() {
            return Some(*handle);
        }
    }
    None
}

fn primary_sound_output(session: &Session, report: &entelechy_graph::Report) -> Option<Handle> {
    session.sound_of(report).map(|(handle, _)| handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_grid_partitions_window_cleanly() {
        let (c2, r2, cells2) = stage_grid(2, 1280, 720);
        assert_eq!((c2, r2), (2, 1));
        assert_eq!(cells2.len(), 2);
        assert_eq!(cells2[0].x, 0);
        assert_eq!(cells2[0].width + 2 + cells2[1].width, 1280);

        let (c4, r4, cells4) = stage_grid(4, 1280, 720);
        assert_eq!((c4, r4), (2, 2));
        assert_eq!(cells4.len(), 4);
        assert_eq!(cells4[0].width + 2 + cells4[1].width, 1280);
        assert_eq!(cells4[0].height + 2 + cells4[2].height, 720);

        let (c9, r9, cells9) = stage_grid(9, 900, 600);
        assert_eq!((c9, r9), (3, 3));
        assert_eq!(cells9.len(), 9);
    }
}
