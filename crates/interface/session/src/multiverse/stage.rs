//! Live Multiverse Stage: multi-universe split-screen layout, ephemeral 60 FPS
//! per-tile frame evaluation (zero DAG growth, zero GPU handle leaks), and
//! focus routing inside one shared [`Session`] and GPU device.

use entelechy_kernel::{Context, Handle};
use entelechy_rules::clock;
use entelechy_rules::placement::Placement;

use crate::Session;

use super::DEFAULT_BRANCH;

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

/// Live split-screen stage state stored inside [`super::Multiverse`].
///
/// The ordered `branches` playlist may hold arbitrarily many universes (e.g., 32+
/// parallel explorations); the viewport paginates it into slices of at most
/// [`MAX_STAGE_TILES`] (9) visible tiles at a time so GPU frame time stays
/// bounded while off-page worlds sleep with zero intermediate VRAM.
#[derive(Clone, Debug, Default)]
pub(crate) struct MultiverseStage {
    pub(crate) enabled: bool,
    pub(crate) branches: Vec<String>,
    /// Global 0-based index of the focused branch inside `branches`.
    pub(crate) focused: usize,
    /// Optional explicit tiles-per-page cap (`1..=MAX_STAGE_TILES`); `None`
    /// auto-fits up to [`MAX_STAGE_TILES`] per page.
    pub(crate) page_size: Option<usize>,
    /// Current 0-based page index (`0..total_pages()`).
    pub(crate) page: usize,
    pub(crate) background: StageBackground,
}

impl MultiverseStage {
    /// Effective tiles per page (`1..=MAX_STAGE_TILES`).
    pub(crate) fn effective_page_size(&self) -> usize {
        self.page_size
            .map(|n| n.clamp(1, MAX_STAGE_TILES))
            .unwrap_or(MAX_STAGE_TILES)
    }

    /// Number of pages across `branches` (`>= 1`).
    pub(crate) fn total_pages(&self) -> usize {
        let ps = self.effective_page_size();
        self.branches.len().div_ceil(ps).max(1)
    }

    /// Range of indices in `branches` currently displayed on `self.page`.
    pub(crate) fn visible_range(&self) -> std::ops::Range<usize> {
        let ps = self.effective_page_size();
        let page = self.page.min(self.total_pages().saturating_sub(1));
        let start = (page * ps).min(self.branches.len());
        let end = (start + ps).min(self.branches.len());
        start..end
    }

    /// Slice of branches currently displayed on the active page.
    pub(crate) fn visible_branches(&self) -> &[String] {
        &self.branches[self.visible_range()]
    }

    /// 0-based index of the focused tile within the current visible page.
    pub(crate) fn focused_local_index(&self) -> usize {
        let range = self.visible_range();
        if range.is_empty() {
            return 0;
        }
        self.focused
            .saturating_sub(range.start)
            .min(range.len() - 1)
    }

    /// Ensures `focused` and `page` stay in bounds and aligned after playlist
    /// mutations.
    pub(crate) fn clamp_focus(&mut self) {
        if self.branches.is_empty() {
            self.focused = 0;
            self.page = 0;
            return;
        }
        if self.focused >= self.branches.len() {
            self.focused = self.branches.len() - 1;
        }
        self.page = self.focused / self.effective_page_size();
    }

    /// Moves the viewport to `page` (clamped) and ensures `focused` lands on
    /// that page.
    pub(crate) fn set_page(&mut self, page: usize) {
        let total = self.total_pages();
        self.page = page.min(total.saturating_sub(1));
        let range = self.visible_range();
        if !range.is_empty() && !range.contains(&self.focused) {
            self.focused = range.start;
        }
    }

    /// Removes `branch` from the stage list if present and clamps focus/page.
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
    /// Replace the staged branch playlist cleanly (paginated automatically beyond 9).
    pub branches: Option<Vec<String>>,
    /// Append one branch to the stage playlist (if not already present).
    pub add: Option<String>,
    /// Remove one branch from the stage playlist.
    pub remove: Option<String>,
    /// Focus a branch by name (adds it if not staged and jumps to its page).
    pub focus: Option<String>,
    /// Explicitly enable or disable split-screen grid presentation.
    pub enabled: Option<bool>,
    /// Set unfocused tile stepping policy (`Live` or `Frozen`).
    pub background: Option<StageBackground>,
    /// Jump to a 0-based stage page (`0..total_pages`).
    pub page: Option<usize>,
    /// Set tiles per page (`1..=MAX_STAGE_TILES`, or `0` to reset to auto).
    pub page_size: Option<usize>,
    /// Mount every live branch in the multiverse onto the paginated stage.
    pub all: bool,
    /// Mount every branch whose name starts with this prefix (e.g. `"dig/"`).
    pub prefix: Option<String>,
    /// Clear the stage back to single-universe fullscreen mode.
    pub clear: bool,
}

/// Read-only status of one tile on the Multiverse Stage.
#[derive(Clone, Debug, PartialEq)]
pub struct StageTileSummary {
    /// 0-based grid slot index on the current visible page.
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
    /// Whether the paginated split-screen stage is actively displayed.
    pub active: bool,
    /// Grid columns for the current visible page.
    pub cols: u32,
    /// Grid rows for the current visible page.
    pub rows: u32,
    /// 0-based index of the focused tile on the current visible page.
    pub focused_index: usize,
    /// Name of the focused branch, if any.
    pub focused_branch: Option<String>,
    /// Background stepping policy (`live` or `frozen`).
    pub background: StageBackground,
    /// 0-based current page index.
    pub page: usize,
    /// Total pages across `total_branches` (`>= 1`).
    pub total_pages: usize,
    /// Effective tiles per page (`1..=MAX_STAGE_TILES`).
    pub page_size: usize,
    /// Total branches mounted in the stage playlist.
    pub total_branches: usize,
    /// Number of parked multiverse branches currently dormant (evicted caches).
    pub dormant_count: usize,
    /// Ordered tiles currently visible on `page`.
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

    /// Total number of branches mounted in the Multiverse Stage playlist.
    pub fn stage_tile_count(&self) -> usize {
        self.multiverse.stage.branches.len()
    }

    /// Number of tiles currently displayed on the active stage page (`<= MAX_STAGE_TILES`).
    pub fn stage_visible_count(&self) -> usize {
        self.multiverse.stage.visible_branches().len()
    }

    /// 0-based index of the focused tile on the current visible stage page.
    pub fn stage_focused_index(&self) -> usize {
        self.multiverse.stage.focused_local_index()
    }

    /// 0-based active stage page index.
    pub fn stage_page(&self) -> usize {
        self.multiverse.stage.page
    }

    /// Total pages across the staged playlist (`>= 1`).
    pub fn stage_total_pages(&self) -> usize {
        self.multiverse.stage.total_pages()
    }

    /// Background stepping mode (`Live` or `Frozen`) for unfocused tiles.
    pub fn stage_background(&self) -> StageBackground {
        self.multiverse.stage.background
    }

    /// Read-only status of the Multiverse Stage.
    pub fn stage_status(&self) -> StageStatus {
        let st = &self.multiverse.stage;
        let range = st.visible_range();
        let visible = &st.branches[range.clone()];
        let (cols, rows, _) = stage_grid(visible.len().max(1), 1280, 720);
        let local_focused = st.focused_local_index();
        let tiles = visible
            .iter()
            .enumerate()
            .map(|(index, branch)| {
                let (world_hash_short, scene_root) = self
                    .multiverse
                    .branch_tip_summary(branch)
                    .unwrap_or_else(|| ("00000000".to_owned(), None));
                let (frame_ms, error) = self.multiverse.tile_telemetry(branch);
                StageTileSummary {
                    index,
                    branch: branch.clone(),
                    world_hash_short,
                    scene_root,
                    focused: range.start + index == st.focused,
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
            focused_index: local_focused,
            focused_branch: st.focused_branch().map(str::to_owned),
            background: st.background,
            page: st.page.min(st.total_pages().saturating_sub(1)),
            total_pages: st.total_pages(),
            page_size: st.effective_page_size(),
            total_branches: st.branches.len(),
            dormant_count: self.multiverse.dormant_branch_count(),
            tiles,
        }
    }

    /// Updates the live Multiverse Stage configuration (`op: "universe", action: "stage"`).
    pub fn universe_stage(&mut self, cfg: StageConfig) -> Result<StageStatus, String> {
        self.ensure_multiverse()?;
        let prev_visible: Vec<String> = self.multiverse.stage.visible_branches().to_vec();
        let navigated = cfg.page.is_some()
            || cfg.focus.is_some()
            || cfg.all
            || cfg.prefix.is_some()
            || cfg.branches.is_some();

        if cfg.clear {
            self.multiverse.stage.branches.clear();
            self.multiverse.stage.enabled = false;
            self.multiverse.stage.focused = 0;
            self.multiverse.stage.page = 0;
            let _ = self.sleep_offstage_workspaces();
            return Ok(self.stage_status());
        }

        if let Some(bg) = cfg.background {
            self.multiverse.stage.background = bg;
        }

        if let Some(ps) = cfg.page_size {
            if ps == 0 {
                self.multiverse.stage.page_size = None;
            } else if ps <= MAX_STAGE_TILES {
                self.multiverse.stage.page_size = Some(ps);
            } else {
                return Err(format!(
                    "`page_size` must be between 1 and {MAX_STAGE_TILES} (or 0 for auto), got {ps}"
                ));
            }
            self.multiverse.stage.clamp_focus();
        }

        if cfg.all {
            let mut all = Vec::new();
            if self.multiverse.has_branch(DEFAULT_BRANCH) {
                all.push(DEFAULT_BRANCH.to_owned());
            }
            for branch in self.multiverse.branch_names() {
                if !all.contains(&branch) {
                    all.push(branch);
                }
            }
            let prev_focused = self.multiverse.stage.focused_branch().map(str::to_owned);
            self.multiverse.stage.branches = all;
            if let Some(prev) = prev_focused
                && let Some(pos) = self
                    .multiverse
                    .stage
                    .branches
                    .iter()
                    .position(|b| b == &prev)
            {
                self.multiverse.stage.focused = pos;
            }
            self.multiverse.stage.clamp_focus();
            if cfg.enabled.is_none() {
                self.multiverse.stage.enabled = self.multiverse.stage.branches.len() >= 2;
            }
        }

        if let Some(prefix) = cfg.prefix {
            let matched: Vec<String> = self
                .multiverse
                .branch_names()
                .into_iter()
                .filter(|b| b.starts_with(&prefix))
                .collect();
            if matched.is_empty() {
                return Err(format!("no universe branches match prefix `{prefix}`"));
            }
            self.multiverse.stage.branches = matched;
            self.multiverse.stage.focused = 0;
            self.multiverse.stage.page = 0;
            if cfg.enabled.is_none() {
                self.multiverse.stage.enabled = self.multiverse.stage.branches.len() >= 2;
            }
        }

        if let Some(list) = cfg.branches {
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
                if self.multiverse.stage.branches.is_empty()
                    && let Some(head) = self.multiverse.current_head_branch()
                    && head != name
                {
                    self.multiverse.stage.branches.push(head.to_owned());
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
                self.multiverse.stage.branches.push(name.clone());
                self.multiverse.stage.focused = self.multiverse.stage.branches.len() - 1;
            }
            self.multiverse.stage.clamp_focus();
            self.switch_branch_live(&name)?;
        }

        if let Some(page) = cfg.page {
            self.multiverse.stage.set_page(page);
        }

        if let Some(en) = cfg.enabled {
            if en && self.multiverse.stage.branches.len() < 2 {
                let mut auto = Vec::new();
                if let Some(head) = self.multiverse.current_head_branch() {
                    auto.push(head.to_owned());
                } else if self.multiverse.has_branch(DEFAULT_BRANCH) {
                    auto.push(DEFAULT_BRANCH.to_owned());
                }
                for branch in self.multiverse.branch_names() {
                    if !auto.contains(&branch) {
                        auto.push(branch);
                    }
                }
                self.multiverse.stage.branches = auto;
                self.multiverse.stage.clamp_focus();
            }
            self.multiverse.stage.enabled = en && self.multiverse.stage.branches.len() >= 2;
        }

        // Keep active HEAD aligned with the focused tile whenever the stage
        // grid is active or the caller explicitly navigated pages/playlist,
        // including while zoomed into a single universe fullscreen (F2).
        if (self.multiverse.stage.is_grid_active() || navigated)
            && let Some(focused) = self.multiverse.stage.focused_branch().map(str::to_owned)
            && self.multiverse.current_head_branch() != Some(focused.as_str())
        {
            self.switch_branch_live(&focused)?;
        }

        // Automatically evict intermediate GPU caches for universes that just
        // paged or moved off-stage so 32+ worlds stay bounded in VRAM.
        if self.multiverse.stage.visible_branches() != prev_visible.as_slice() {
            let _ = self.sleep_offstage_workspaces();
        }

        Ok(self.stage_status())
    }

    /// Focuses tile `visible_index` on the current stage page and switches live
    /// `HEAD` to its branch ephemerally (zero DAG growth).
    pub fn stage_focus_index(&mut self, visible_index: usize) -> Result<StageStatus, String> {
        let range = self.multiverse.stage.visible_range();
        let global = range.start + visible_index;
        let Some(branch) = (global < range.end)
            .then(|| self.multiverse.stage.branches.get(global).cloned())
            .flatten()
        else {
            return Err(format!("stage tile index {visible_index} out of range"));
        };
        self.multiverse.stage.focused = global;
        if self.multiverse.current_head_branch() != Some(branch.as_str()) {
            self.switch_branch_live(&branch)?;
        }
        Ok(self.stage_status())
    }

    /// Advances the Multiverse Stage to the next page (wrapping around) and
    /// puts the previous page's off-stage workspaces to sleep.
    pub fn stage_page_next(&mut self) -> Result<StageStatus, String> {
        let total = self.multiverse.stage.total_pages();
        if total <= 1 {
            return Ok(self.stage_status());
        }
        let next = (self.multiverse.stage.page + 1) % total;
        self.universe_stage(StageConfig {
            page: Some(next),
            ..StageConfig::default()
        })
    }

    /// Moves the Multiverse Stage to the previous page (wrapping around) and
    /// puts the previous page's off-stage workspaces to sleep.
    pub fn stage_page_prev(&mut self) -> Result<StageStatus, String> {
        let total = self.multiverse.stage.total_pages();
        if total <= 1 {
            return Ok(self.stage_status());
        }
        let prev = (self.multiverse.stage.page + total - 1) % total;
        self.universe_stage(StageConfig {
            page: Some(prev),
            ..StageConfig::default()
        })
    }

    /// Jumps to 0-based `page` on the Multiverse Stage.
    pub fn stage_set_page(&mut self, page: usize) -> Result<StageStatus, String> {
        self.universe_stage(StageConfig {
            page: Some(page),
            ..StageConfig::default()
        })
    }

    /// Updates tiles per page (`Some(1..=9)` or `None` for auto up to 9).
    pub fn stage_set_page_size(&mut self, page_size: Option<usize>) -> Result<StageStatus, String> {
        self.universe_stage(StageConfig {
            page_size: Some(page_size.unwrap_or(0)),
            ..StageConfig::default()
        })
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
    /// Switches between tiles purely via ephemeral `live_states` so 60 FPS
    /// multi-universe playback appends **zero** nodes to the persistent DAG and
    /// releases superseded frame Handles immediately.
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
        if self.overlaps() {
            let _ = self.confirm();
            let _ = self.set_overlap(false);
        }

        let branches = self.multiverse.stage.visible_branches().to_vec();
        let focused_index = self.multiverse.stage.focused_local_index();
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

            // Ephemeral live switch: zero DAG history nodes, immediate release
            // of the previous tick's superseded `<~` Handles.
            if self.multiverse.current_head_branch() != Some(branch.as_str())
                && let Err(err) = self.switch_branch_live(branch)
            {
                self.multiverse
                    .record_tile_telemetry(branch, 0.0, Some(err.clone()));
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
                let events = if self.world.backing.try_docs().is_some() {
                    self.sync()
                } else {
                    let _ = self.sync_lines();
                    Vec::new()
                };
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

            let started = clock::now();
            match self.evaluate(&ctx) {
                Ok(report) => {
                    let frame_ms = clock::since(started).as_secs_f64() * 1000.0;
                    let picture = primary_image_output(self, &report);
                    if let Some(h) = picture {
                        self.multiverse_cache_tile_output(branch, h);
                    }
                    self.multiverse
                        .record_tile_telemetry(branch, frame_ms, None);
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
                    let frame_ms = clock::since(started).as_secs_f64() * 1000.0;
                    let msg = err.to_string();
                    self.multiverse
                        .record_tile_telemetry(branch, frame_ms, Some(msg.clone()));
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

    /// Evaluates two parallel Multiverse branches (`branch_a` on the left,
    /// `branch_b` on the right) at identical viewport resolution for live A/B
    /// wipe curtain comparison without appending persistent DAG nodes.
    ///
    /// Evaluates `branch_b` first and `branch_a` last so `branch_a` stays
    /// installed as live `HEAD` with warm audio and attention state.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_compare_pair(
        &mut self,
        branch_a: &str,
        branch_b: &str,
        focused_ctx: &Context,
        base_ctx: &Context,
        vp_w: u32,
        vp_h: u32,
        scale: f32,
        sync_due: bool,
    ) -> Result<ComparePairFrame, String> {
        if self.overlaps() {
            let _ = self.confirm();
            let _ = self.set_overlap(false);
        }
        let live = self.multiverse_branches();
        if !live.iter().any(|b| b == branch_a) {
            return Err(format!("compare branch `{branch_a}` does not exist"));
        }
        if !live.iter().any(|b| b == branch_b) {
            return Err(format!("compare branch `{branch_b}` does not exist"));
        }

        let eval_one = |session: &mut Self,
                        branch: &str,
                        is_left: bool|
         -> (CompareSide, Option<Handle>, Option<entelechy_graph::Report>) {
            if session.multiverse.current_head_branch() != Some(branch)
                && let Err(err) = session.switch_branch_live(branch)
            {
                return (
                    CompareSide {
                        branch: branch.to_owned(),
                        world_hash_short: String::new(),
                        picture: None,
                        frame_ms: 0.0,
                        error: Some(err),
                    },
                    None,
                    None,
                );
            }
            #[cfg(feature = "documents")]
            if sync_due {
                if session.world.backing.try_docs().is_some() {
                    let _ = session.sync();
                } else {
                    let _ = session.sync_lines();
                }
            }
            #[cfg(not(feature = "documents"))]
            let _ = sync_due;

            let mut ctx = if is_left { *focused_ctx } else { *base_ctx };
            ctx.window = [vp_w.max(1) as f32, vp_h.max(1) as f32];
            ctx.scale = scale.max(1.0);
            session.set_window(Some((ctx.window, ctx.scale)));

            let hash_short = session
                .multiverse_head()
                .map(|(_, _, h, ..)| h.short())
                .unwrap_or_default();
            let started = clock::now();
            match session.evaluate(&ctx) {
                Ok(report) => {
                    let frame_ms = clock::since(started).as_secs_f64() * 1000.0;
                    let picture = primary_image_output(session, &report);
                    if let Some(h) = picture {
                        session.multiverse_cache_tile_output(branch, h);
                    }
                    session
                        .multiverse
                        .record_tile_telemetry(branch, frame_ms, None);
                    let sound = if is_left {
                        primary_sound_output(session, &report)
                    } else {
                        None
                    };
                    let rep = if is_left { Some(report) } else { None };
                    (
                        CompareSide {
                            branch: branch.to_owned(),
                            world_hash_short: hash_short,
                            picture,
                            frame_ms,
                            error: None,
                        },
                        sound,
                        rep,
                    )
                }
                Err(err) => {
                    let frame_ms = clock::since(started).as_secs_f64() * 1000.0;
                    let msg = err.to_string();
                    let cached = session
                        .multiverse
                        .cached_tile_output(branch)
                        .map(|(h, _, _)| h);
                    (
                        CompareSide {
                            branch: branch.to_owned(),
                            world_hash_short: hash_short,
                            picture: cached,
                            frame_ms,
                            error: Some(msg),
                        },
                        None,
                        None,
                    )
                }
            }
        };

        let (right, _, _) = eval_one(self, branch_b, false);
        let (left, focused_sound, focused_report) = eval_one(self, branch_a, true);
        Ok(ComparePairFrame {
            left,
            right,
            focused_sound,
            focused_report,
        })
    }
}

/// One rendered half (`A` or `B`) of a live Multiverse A/B Wipe Curtain frame.
#[derive(Clone, Debug)]
pub struct CompareSide {
    /// Universe branch name.
    pub branch: String,
    /// Short content-addressed `world_hash` prefix.
    pub world_hash_short: String,
    /// Primary GPU/Host resident image handle for this universe.
    pub picture: Option<Handle>,
    /// Evaluation duration in milliseconds.
    pub frame_ms: f64,
    /// Evaluation error message, if any.
    pub error: Option<String>,
}

/// Result of [`Session::evaluate_compare_pair`]: two parallel universes
/// evaluated into the same viewport for live A/B wipe curtain comparison.
#[derive(Clone, Debug)]
pub struct ComparePairFrame {
    /// Left (`A`) side universe output (stays installed as live `HEAD`).
    pub left: CompareSide,
    /// Right (`B`) side universe output.
    pub right: CompareSide,
    /// Sound output handle from the focused (`A`) universe, if any.
    pub focused_sound: Option<Handle>,
    /// Evaluation report from the focused (`A`) universe, if any.
    pub focused_report: Option<entelechy_graph::Report>,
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
