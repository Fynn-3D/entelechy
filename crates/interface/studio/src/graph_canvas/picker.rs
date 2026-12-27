//! Canvas-hosted Node Picker (`Tab` / `Shift+A` / drag-to-void / `[+]`),
//! cached + off-thread Catalog prewarmer (zero UI stutter when opening), and
//! lightweight right-click Context Menu for interactive node graph authoring.

#[cfg(feature = "documents")]
use std::collections::BTreeSet;
#[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
use std::sync::{Arc, Mutex};

use entelechy_session::Session;
use entelechy_stage::hud;

use crate::inspector::render::{
    blend_rect_argb, draw_tapered_h, draw_tapered_v, feather_rect_edges,
};
use crate::theme::InspectorTheme;

use super::PortDirection;
#[cfg(feature = "documents")]
use super::edit::normalize_field_type;
use super::edit::{
    NodeSpawnSpec, WireSpawnContext, field_types_compatible, format_manifest_port_type,
    port_type_color, spawn_subtitle,
};

const MAX_PICKER_ROWS: usize = 8;

#[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
type PendingCatalogSlot = Arc<Mutex<Option<Vec<NodeSpawnSpec>>>>;

/// Cached + asynchronously prewarmed Catalog index owned by [`super::GraphCanvas`].
///
/// Scanning 30+ `.entpkg` package directories parses hundreds of `.ent`/`.esn`
/// files; doing that once on a background thread (and caching the result) makes
/// `Tab` / right-click Node Picker open instantaneously (<0.1ms) with zero UI hitch.
#[derive(Debug, Default)]
pub(super) struct CatalogIndex {
    cache_key: Option<String>,
    cached: Vec<NodeSpawnSpec>,
    #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
    pending: Option<(String, PendingCatalogSlot)>,
}

impl CatalogIndex {
    /// Clears cached local entries after a scene switch while keeping the next
    /// `warm` call non-blocking.
    pub(super) fn invalidate(&mut self) {
        self.cache_key = None;
        self.cached.clear();
        #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
        {
            self.pending = None;
        }
    }

    /// True while a background Catalog indexing job is currently running.
    pub(super) fn is_loading(&self) -> bool {
        #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
        {
            self.pending.is_some()
        }
        #[cfg(not(all(feature = "documents", not(target_arch = "wasm32"))))]
        {
            false
        }
    }

    /// Polls any completed background Catalog scan without blocking.
    /// Returns `true` when fresh entries landed in the cache.
    pub(super) fn poll(&mut self) -> bool {
        #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
        {
            let mut finished: Option<(String, Vec<NodeSpawnSpec>)> = None;
            if let Some((key, slot)) = &self.pending
                && let Ok(mut guard) = slot.try_lock()
                && let Some(entries) = guard.take()
            {
                finished = Some((key.clone(), entries));
            }
            if let Some((key, entries)) = finished {
                self.cache_key = Some(key);
                self.cached = entries;
                self.pending = None;
                return true;
            }
        }
        false
    }

    /// Ensures Catalog entries for `session` are cached or warming asynchronously.
    ///
    /// - Disk-backed native sessions warm off-thread so the UI thread never stalls.
    /// - Tiny pure-memory sessions (e.g. unit tests) index synchronously once in <1ms.
    /// - WebAssembly builds index once on demand and reuse the cache thereafter.
    pub(super) fn warm(&mut self, session: &Session, force_sync: bool) {
        self.poll();
        #[cfg(feature = "documents")]
        {
            let key = session.scene_display_uri();
            if self.cache_key.as_deref() == Some(key.as_str()) {
                return;
            }
            let Some((store, scene_dir)) = session.catalog_source() else {
                self.cached.clear();
                self.cache_key = Some(key);
                return;
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                if self
                    .pending
                    .as_ref()
                    .is_some_and(|(pending_key, _)| pending_key == &key)
                {
                    return;
                }
                // Only pure virtual stores with zero external package roots (e.g. unit tests)
                // index synchronously; disk projects, EMPTY_STAGE, and forked capsules all
                // mount `.entpkg` directories and must warm off-thread so UI never hitches.
                let use_sync = force_sync || store.packages().is_empty();
                if !use_sync {
                    let slot = Arc::new(Mutex::new(None));
                    let slot_bg = Arc::clone(&slot);
                    self.pending = Some((key, slot));
                    let _ = std::thread::Builder::new()
                        .name("studio-catalog".to_owned())
                        .spawn(move || {
                            let res = entelechy_session::catalog::query(
                                store.as_ref(),
                                scene_dir.as_deref(),
                                &entelechy_session::catalog::CatalogQuery::default(),
                            );
                            let specs = convert_catalog_entries(res.entries);
                            if let Ok(mut guard) = slot_bg.lock() {
                                *guard = Some(specs);
                            }
                        });
                    return;
                }
            }
            #[cfg(target_arch = "wasm32")]
            let _ = force_sync;

            let res = entelechy_session::catalog::query(
                store.as_ref(),
                scene_dir.as_deref(),
                &entelechy_session::catalog::CatalogQuery::default(),
            );
            self.cached = convert_catalog_entries(res.entries);
            self.cache_key = Some(key);
        }
        #[cfg(not(feature = "documents"))]
        {
            let _ = (session, force_sync);
        }
    }

    /// Returns merged spawn entries (cached Catalog + live runtime Kernels)
    /// without ever performing synchronous disk I/O on the hot open path.
    pub(super) fn snapshot_entries(&mut self, session: &Session) -> (Vec<NodeSpawnSpec>, bool) {
        self.warm(session, false);
        let mut out = self.cached.clone();
        // Enrich cached catalog specs from any compiled live runtime Kernels so
        // their structural `norm_ty` keys match live IR `Schema` bit-for-bit.
        for spec in &mut out {
            if spec.is_graph {
                continue;
            }
            if let Ok(kid) = spec.id.parse::<entelechy_kernel::KernelId>()
                && let Some(kv) = session.runtime().kernel(&kid)
            {
                let m = kv.manifest();
                if m.inputs.len() == spec.inputs.len() {
                    spec.in_norm_tys = (0..m.inputs.len())
                        .map(|i| format_manifest_port_type(&kv, true, i).1)
                        .collect();
                }
                if m.outputs.len() == spec.outputs.len() {
                    spec.out_norm_tys = (0..m.outputs.len())
                        .map(|i| format_manifest_port_type(&kv, false, i).1)
                        .collect();
                }
            }
        }
        append_runtime_kernels(session, &mut out);
        (out, self.is_loading())
    }
}

/// One ranked match entry inside [`NodePicker`].
#[derive(Clone, Debug)]
pub(super) struct PickerMatch {
    pub(super) idx: usize,
    pub(super) compatible: bool,
    pub(super) score: u32,
}

/// Interactive searchable Catalog popup floating over the Node Graph canvas.
#[derive(Clone, Debug)]
pub struct NodePicker {
    /// Canvas-local anchor point `(cx, cy)` where the popup was summoned.
    pub(super) anchor_cx: u32,
    pub(super) anchor_cy: u32,
    /// Target world-space `(wx, wy)` where the chosen node will land.
    pub(super) world_pos: (f32, f32),
    /// Optional wire-drag context when opened by dropping a wire onto empty canvas.
    pub(super) wire_ctx: Option<WireSpawnContext>,
    /// Live filter text.
    pub(super) query: String,
    /// Caret index in Unicode scalar values.
    pub(super) cursor: usize,
    /// Cached catalog + loaded runtime entries captured when the picker opened.
    pub(super) entries: Vec<NodeSpawnSpec>,
    /// True while background package scanning is still appending entries.
    pub(super) loading: bool,
    /// When true and local project Kernels exist, list only local Kernels by default
    /// (falling back to all packages when a typed query has zero local hits).
    pub(super) local_only: bool,
    /// True once the user explicitly clicked the `[local | all]` scope toggle pill.
    pub(super) scope_user_set: bool,
    /// Ranked indices into `entries`.
    pub(super) matches: Vec<PickerMatch>,
    /// Selected row index inside `matches`.
    pub(super) selected: usize,
    /// Vertical row scroll offset.
    pub(super) scroll: usize,
    /// Cached canvas-local popup bounds `(x, y, w, h)` from last render.
    pub(super) box_rect: (u32, u32, u32, u32),
    /// Cached canvas-local clickable scope pill bounds `(x, y, w, h)`.
    pub(super) scope_rect: (u32, u32, u32, u32),
    /// Cached canvas-local row rects `(rect, match_idx)` from last render.
    pub(super) row_rects: Vec<((u32, u32, u32, u32), usize)>,
}

/// Action triggered by clicking an item in [`GraphContextMenu`].
#[derive(Clone, Debug, PartialEq)]
pub enum ContextMenuAction {
    /// Open the searchable Node Picker at `world_pos`.
    OpenPicker {
        /// Canvas-local anchor X.
        cx: u32,
        /// Canvas-local anchor Y.
        cy: u32,
        /// World-space placement point.
        world_pos: (f32, f32),
    },
    /// Toggle/select live viewport preview for a node (or `None` for final output).
    PreviewNode(Option<String>),
    /// Route `(node, port)` directly into the scene's primary `output`.
    SetAsOutput {
        /// Source node visible id.
        node: String,
        /// Source output port name.
        port: String,
    },
    /// Open the selected node's Kernel source tab in the contextual inspector.
    InspectKernel(String),
    /// Duplicate the currently selected node(s) (`Ctrl+D`).
    DuplicateSelected,
    /// Disconnect a bound input port (or clear a queued draft wire).
    DisconnectInput {
        /// Target node visible id.
        node: String,
        /// Target input port name.
        port: String,
    },
    /// Enable `<~` temporal self-feedback on a node (`to_port <~ node.from_port`).
    LoopBack {
        /// Target node visible id.
        node: String,
        /// Producing output port name on `node`.
        from_port: String,
        /// Consuming input port name on `node`.
        to_port: String,
    },
    /// Delete a draft node or committed node (with automatic bypass when possible).
    DeleteNode(String),
    /// Delete all currently selected nodes.
    DeleteSelected,
    /// Expand a folded subgraph prefix.
    ExpandGroup(String),
    /// Align 2+ selected nodes along their shared horizontal (`true`) or vertical (`false`) center.
    AlignSelected {
        /// `true` aligns centers horizontally (same Y row); `false` vertically (same X column).
        horizontal: bool,
    },
    /// Smoothly center and frame the currently selected node(s) (`F`).
    FocusSelection,
    /// Reset manual node offsets and re-fit the active graph layout cleanly.
    ResetLayout,
}

/// One clickable row in [`GraphContextMenu`].
#[derive(Clone, Debug)]
pub struct ContextMenuItem {
    /// Concise display label.
    pub label: String,
    /// Accent tone (`true` for destructive or highlighted actions).
    pub accent: bool,
    /// Action dispatched on click.
    pub action: ContextMenuAction,
}

/// Compact floating right-click menu rendered inside the Node Graph canvas.
#[derive(Clone, Debug)]
pub struct GraphContextMenu {
    /// Canvas-local origin `(cx, cy)`.
    pub(super) anchor_cx: u32,
    pub(super) anchor_cy: u32,
    /// Optional header title naming the clicked node/port/wire.
    pub(super) title: String,
    /// Action entries.
    pub(super) items: Vec<ContextMenuItem>,
    /// Currently hovered item index.
    pub(super) hovered: Option<usize>,
    /// Cached canvas-local bounds `(x, y, w, h)` from last render.
    pub(super) box_rect: (u32, u32, u32, u32),
    /// Cached canvas-local item rects `(rect, item_idx)` from last render.
    pub(super) row_rects: Vec<((u32, u32, u32, u32), usize)>,
}

/// Result of a pointer click inside [`NodePicker`].
pub enum PickerClick {
    /// Click landed outside the picker bounds (caller should close it).
    Outside,
    /// Click landed inside the picker chrome (keep open).
    Inside,
    /// User chose one concrete node specification to place.
    Pick {
        /// Chosen node specification.
        spec: Box<NodeSpawnSpec>,
        /// Target world placement position.
        world_pos: (f32, f32),
        /// Optional auto-wire context.
        wire_ctx: Option<Box<WireSpawnContext>>,
    },
}

impl NodePicker {
    /// Opens a fresh Node Picker from pre-cached entries without blocking the UI thread.
    pub(super) fn from_entries(
        entries: Vec<NodeSpawnSpec>,
        loading: bool,
        anchor_cx: u32,
        anchor_cy: u32,
        world_pos: (f32, f32),
        wire_ctx: Option<WireSpawnContext>,
    ) -> Self {
        let local_only = entries.iter().any(|e| e.package.is_none());
        let mut picker = Self {
            anchor_cx,
            anchor_cy,
            world_pos,
            wire_ctx,
            query: String::new(),
            cursor: 0,
            entries,
            loading,
            local_only,
            scope_user_set: false,
            matches: Vec::new(),
            selected: 0,
            scroll: 0,
            box_rect: (0, 0, 0, 0),
            scope_rect: (0, 0, 0, 0),
            row_rects: Vec::new(),
        };
        picker.refilter();
        picker
    }

    /// Replaces the entry pool once a background Catalog scan finishes, keeping
    /// the user's typed filter intact.
    pub(super) fn update_entries(&mut self, entries: Vec<NodeSpawnSpec>, loading: bool) {
        if !self.scope_user_set {
            self.local_only = entries.iter().any(|e| e.package.is_none());
        }
        self.entries = entries;
        self.loading = loading;
        self.refilter();
    }

    /// Active search text.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Optional wire-drag context attached to this picker.
    pub fn wire_ctx(&self) -> Option<&WireSpawnContext> {
        self.wire_ctx.as_ref()
    }

    /// Total matching entries currently listed.
    pub fn match_count(&self) -> usize {
        self.matches.len()
    }

    /// Inserts typed text at the caret and re-ranks matches.
    pub fn insert_text(&mut self, text: &str) {
        let clean: String = text.chars().filter(|c| !c.is_control()).collect();
        if clean.is_empty() {
            return;
        }
        let byte_idx = char_to_byte(&self.query, self.cursor);
        self.query.insert_str(byte_idx, &clean);
        self.cursor += clean.chars().count();
        self.refilter();
    }

    /// Deletes one character before the caret.
    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let end = char_to_byte(&self.query, self.cursor);
        let start = char_to_byte(&self.query, self.cursor - 1);
        self.query.drain(start..end);
        self.cursor -= 1;
        self.refilter();
    }

    /// Deletes one character after the caret.
    pub fn delete(&mut self) {
        let len = self.query.chars().count();
        if self.cursor >= len {
            return;
        }
        let start = char_to_byte(&self.query, self.cursor);
        let end = char_to_byte(&self.query, self.cursor + 1);
        self.query.drain(start..end);
        self.refilter();
    }

    /// Moves caret left by one scalar value.
    pub fn move_left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    /// Moves caret right by one scalar value.
    pub fn move_right(&mut self) {
        let len = self.query.chars().count();
        if self.cursor < len {
            self.cursor += 1;
        }
    }

    /// Moves caret to start of search query (`Home`).
    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    /// Moves caret to end of search query (`End`).
    pub fn move_end(&mut self) {
        self.cursor = self.query.chars().count();
    }

    /// Moves selection up by one row.
    pub fn move_up(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        if self.selected > 0 {
            self.selected -= 1;
        } else {
            self.selected = self.matches.len() - 1;
        }
        self.ensure_selected_visible();
    }

    /// Moves selection down by one row.
    pub fn move_down(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        self.selected = (self.selected + 1) % self.matches.len();
        self.ensure_selected_visible();
    }

    /// Scrolls the visible match list by `delta_rows` (`> 0` scrolls up).
    pub fn scroll_by(&mut self, delta_rows: i32) {
        let max_scroll = self.matches.len().saturating_sub(MAX_PICKER_ROWS);
        if delta_rows > 0 {
            self.scroll = self.scroll.saturating_sub(delta_rows as usize);
        } else {
            self.scroll = (self.scroll + (-delta_rows) as usize).min(max_scroll);
        }
    }

    /// Updates hovered selection when the pointer moves over the popup.
    pub fn on_hover(&mut self, cx: u32, cy: u32) -> bool {
        for &((rx, ry, rw, rh), m_idx) in &self.row_rects {
            if cx >= rx && cy >= ry && cx < rx + rw && cy < ry + rh {
                if self.selected != m_idx {
                    self.selected = m_idx;
                    return true;
                }
                return false;
            }
        }
        false
    }

    /// Resolves a canvas-local click inside or outside the picker.
    pub fn on_click(&mut self, cx: u32, cy: u32) -> PickerClick {
        let (sx, sy, sw, sh) = self.scope_rect;
        if sw > 0 && sh > 0 && cx >= sx && cy >= sy && cx < sx + sw && cy < sy + sh {
            self.local_only = !self.local_only;
            self.scope_user_set = true;
            self.refilter();
            return PickerClick::Inside;
        }
        for &((rx, ry, rw, rh), m_idx) in &self.row_rects {
            if cx >= rx
                && cy >= ry
                && cx < rx + rw
                && cy < ry + rh
                && let Some(m) = self.matches.get(m_idx)
                && let Some(spec) = self.entries.get(m.idx)
            {
                return PickerClick::Pick {
                    spec: Box::new(spec.clone()),
                    world_pos: self.world_pos,
                    wire_ctx: self.wire_ctx.clone().map(Box::new),
                };
            }
        }
        let (bx, by, bw, bh) = self.box_rect;
        if cx >= bx && cy >= by && cx < bx + bw && cy < by + bh {
            PickerClick::Inside
        } else {
            PickerClick::Outside
        }
    }

    /// Returns the currently highlighted node specification for `Enter`.
    pub fn take_selected(&self) -> Option<(NodeSpawnSpec, (f32, f32), Option<WireSpawnContext>)> {
        let m = self.matches.get(self.selected)?;
        let spec = self.entries.get(m.idx)?.clone();
        Some((spec, self.world_pos, self.wire_ctx.clone()))
    }

    /// Returns `true` when canvas-local `(cx, cy)` lies inside the popup rectangle.
    pub fn contains(&self, cx: u32, cy: u32) -> bool {
        let (bx, by, bw, bh) = self.box_rect;
        bw > 0 && bh > 0 && cx >= bx && cy >= by && cx < bx + bw && cy < by + bh
    }

    fn ensure_selected_visible(&mut self) {
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + MAX_PICKER_ROWS {
            self.scroll = self.selected + 1 - MAX_PICKER_ROWS;
        }
    }

    fn refilter(&mut self) {
        let tokens: Vec<String> = self
            .query
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut scored: Vec<PickerMatch> = Vec::new();
        for (idx, entry) in self.entries.iter().enumerate() {
            let compatible = match &self.wire_ctx {
                None => true,
                Some(ctx) => match ctx.anchor_dir {
                    PortDirection::Output => (0..entry.inputs.len())
                        .any(|i| field_types_compatible(&ctx.anchor_norm_ty, &entry.in_norm_ty(i))),
                    PortDirection::Input => (0..entry.outputs.len()).any(|i| {
                        field_types_compatible(&entry.out_norm_ty(i), &ctx.anchor_norm_ty)
                    }),
                },
            };

            let mut score = if compatible { 100 } else { 0 };
            if entry.package.is_none() {
                score += 18;
            }
            if !entry.is_graph {
                score += 4;
            }

            if !tokens.is_empty() {
                let id_l = entry.id.to_ascii_lowercase();
                let sub_l = spawn_subtitle(entry).to_ascii_lowercase();
                let pkg_l = entry
                    .package
                    .as_deref()
                    .unwrap_or("local")
                    .to_ascii_lowercase();
                let doc_l = entry.doc.as_deref().unwrap_or("").to_ascii_lowercase();
                let ports_l: String = entry
                    .inputs
                    .iter()
                    .chain(&entry.outputs)
                    .map(|(n, t)| format!("{n} {t} "))
                    .collect::<String>()
                    .to_ascii_lowercase();

                let mut all_hit = true;
                for tok in &tokens {
                    if sub_l == *tok {
                        score += 80;
                    } else if sub_l.starts_with(tok) {
                        score += 55;
                    } else if id_l.contains(tok) {
                        score += 36;
                    } else if pkg_l.starts_with(tok) {
                        score += 28;
                    } else if ports_l.contains(tok) {
                        score += 18;
                    } else if doc_l.contains(tok) {
                        score += 12;
                    } else {
                        all_hit = false;
                        break;
                    }
                }
                if !all_hit {
                    continue;
                }
            }

            scored.push(PickerMatch {
                idx,
                compatible,
                score,
            });
        }

        if self.wire_ctx.is_some() && tokens.is_empty() && scored.iter().any(|m| m.compatible) {
            scored.retain(|m| m.compatible);
        }

        if self.local_only {
            let has_local = scored.iter().any(|m| self.entries[m.idx].package.is_none());
            if has_local {
                scored.retain(|m| self.entries[m.idx].package.is_none());
            }
        }

        scored.sort_by(|a, b| {
            b.compatible
                .cmp(&a.compatible)
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| self.entries[a.idx].id.cmp(&self.entries[b.idx].id))
        });

        self.matches = scored;
        self.selected = 0;
        self.scroll = 0;
    }

    /// Renders the Node Picker directly over the Node Graph canvas viewport.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        &mut self,
        panel: &mut hud::Panel,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        theme: InspectorTheme,
    ) {
        self.row_rects.clear();
        self.scope_rect = (0, 0, 0, 0);
        if vw < 96 * s || vh < 72 * s {
            self.box_rect = (0, 0, 0, 0);
            return;
        }
        let pal = theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad = 6 * s;
        let local_count = self.entries.iter().filter(|e| e.package.is_none()).count();
        let has_pkg = self.entries.iter().any(|e| e.package.is_some());
        let show_scope = local_count > 0 && has_pkg;
        let hdr_h = if self.wire_ctx.is_some() || self.loading || show_scope {
            12 * s
        } else {
            0
        };
        let input_h = 14 * s;
        let row_h = 13 * s;
        let vis_rows = self.matches.len().clamp(1, MAX_PICKER_ROWS) as u32;
        let doc_h = 11 * s;
        let box_w = (232 * s).min(vw.saturating_sub(8 * s));
        let box_h = (pad * 2 + hdr_h + input_h + 4 * s + vis_rows * row_h + doc_h + 4 * s)
            .min(vh.saturating_sub(6 * s));

        let bx = self
            .anchor_cx
            .min(vw.saturating_sub(box_w + 3 * s))
            .max(3 * s);
        let by = self
            .anchor_cy
            .min(vh.saturating_sub(box_h + 3 * s))
            .max(3 * s);
        self.box_rect = (bx, by, box_w, box_h);

        // Unified floating frosted-glass shell (soft halo + feather + top/bottom tapered filaments).
        let halo = 2 * s;
        blend_rect_argb(
            panel,
            (vx + bx).saturating_sub(halo),
            (vy + by).saturating_sub(halo),
            box_w + halo * 2,
            box_h + halo * 2,
            0x3600_0000,
        );
        blend_rect_argb(
            panel,
            vx + bx,
            vy + by,
            box_w,
            box_h,
            crate::theme::scale_alpha(pal.glass_bg, 7, 8),
        );
        feather_rect_edges(panel, vx + bx, vy + by, box_w, box_h, 2 * s, 0x0000_0000);
        draw_tapered_h(
            panel,
            vx + bx + 3 * s,
            vy + by,
            box_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 3, 5),
        );
        draw_tapered_h(
            panel,
            vx + bx + 3 * s,
            vy + by + box_h.saturating_sub(s),
            box_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 2, 5),
        );

        let inner_x = vx + bx + pad;
        let inner_w = box_w.saturating_sub(pad * 2);
        let mut cy = vy + by + pad;

        if hdr_h > 0 {
            let mut hdr_avail_w = inner_w;
            if show_scope {
                let lbl = if self.local_only {
                    format!("local({local_count}) · +all")
                } else {
                    format!("all({}) · local", self.entries.len())
                };
                let pill_w = ((lbl.chars().count() as u32) * char_w + 8 * s).min(inner_w / 2);
                let pill_h = 10 * s;
                let pill_x = inner_x + inner_w.saturating_sub(pill_w);
                blend_rect_argb(
                    panel,
                    pill_x,
                    cy,
                    pill_w,
                    pill_h,
                    if self.local_only {
                        crate::theme::scale_alpha(pal.pill_bg, 5, 6)
                    } else {
                        crate::theme::scale_alpha(pal.card_bg, 1, 2)
                    },
                );
                if self.local_only {
                    draw_tapered_h(
                        panel,
                        pill_x + s,
                        cy + pill_h.saturating_sub(s),
                        pill_w.saturating_sub(2 * s),
                        s,
                        pal.accent,
                    );
                }
                let pcols = (pill_w.saturating_sub(6 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    &lbl,
                    pill_x + 4 * s,
                    cy + s,
                    s,
                    pcols,
                    if self.local_only {
                        pal.accent
                    } else {
                        pal.text
                    },
                );
                self.scope_rect = (pill_x - vx, cy - vy, pill_w, pill_h);
                hdr_avail_w = inner_w.saturating_sub(pill_w + 4 * s);
            }
            let cols = (hdr_avail_w / char_w).max(6) as usize;
            if let Some(ctx) = &self.wire_ctx {
                let dir = match ctx.anchor_dir {
                    PortDirection::Output => "from",
                    PortDirection::Input => "into",
                };
                let suffix = if self.loading { " · ..." } else { "" };
                let hdr = format!(
                    "wire {dir} {}.{} ({}){suffix}",
                    ctx.anchor_node, ctx.anchor_port, ctx.anchor_ty
                );
                hud::draw_text_argb(panel, &hdr, inner_x, cy + s, s, cols, pal.accent);
            } else if self.loading {
                hud::draw_text_argb(
                    panel,
                    "indexing packages...",
                    inner_x,
                    cy + s,
                    s,
                    cols,
                    pal.muted,
                );
            } else {
                let hdr = if self.local_only {
                    "capsule nodes"
                } else {
                    "all catalog nodes"
                };
                hud::draw_text_argb(panel, hdr, inner_x, cy + s, s, cols, pal.muted);
            }
            cy += hdr_h;
        }

        // Search input box.
        blend_rect_argb(
            panel,
            inner_x,
            cy,
            inner_w,
            input_h,
            crate::theme::scale_alpha(pal.input_bg, 3, 4),
        );
        draw_tapered_h(
            panel,
            inner_x,
            cy + input_h.saturating_sub(s),
            inner_w,
            s,
            pal.accent,
        );
        let max_q_cols = (inner_w.saturating_sub(8 * s) / char_w).max(6) as usize;
        if self.query.is_empty() {
            hud::draw_text_argb(
                panel,
                "add node · type kernel, pkg, or port...",
                inner_x + 4 * s,
                cy + 3 * s,
                s,
                max_q_cols,
                pal.muted,
            );
        } else {
            hud::draw_text_argb(
                panel,
                &self.query,
                inner_x + 4 * s,
                cy + 3 * s,
                s,
                max_q_cols,
                pal.ivory,
            );
        }
        let caret_col = self.cursor.min(max_q_cols);
        let caret_x = inner_x + 4 * s + caret_col as u32 * char_w;
        if caret_x + 2 * s < inner_x + inner_w {
            hud::fill_rect_argb(
                panel,
                caret_x,
                cy + 2 * s,
                2 * s,
                input_h.saturating_sub(4 * s),
                pal.accent,
            );
        }
        cy += input_h + 4 * s;

        let list_bottom = (vy + by + box_h).saturating_sub(doc_h + pad);
        if self.matches.is_empty() {
            let cols = (inner_w / char_w).max(8) as usize;
            let msg = if self.loading {
                "loading packages..."
            } else {
                "no matching kernels or preset graphs"
            };
            hud::draw_text_argb(panel, msg, inner_x + 2 * s, cy + 2 * s, s, cols, pal.muted);
        } else {
            let end = (self.scroll + MAX_PICKER_ROWS).min(self.matches.len());
            for (rel_idx, m_idx) in (self.scroll..end).enumerate() {
                let ry = cy + rel_idx as u32 * row_h;
                if ry + row_h > list_bottom {
                    break;
                }
                let m = &self.matches[m_idx];
                let entry = &self.entries[m.idx];
                let is_sel = m_idx == self.selected;
                if is_sel {
                    blend_rect_argb(
                        panel,
                        inner_x,
                        ry,
                        inner_w,
                        row_h,
                        crate::theme::scale_alpha(pal.row_sel_bg, 5, 6),
                    );
                    draw_tapered_v(panel, inner_x, ry, 2 * s, row_h, pal.accent);
                }

                let pkg_tag = entry.package.as_deref().unwrap_or("local");
                let sub = spawn_subtitle(entry);
                let left_txt = if entry.is_graph {
                    format!("[{pkg_tag}] {sub}")
                } else {
                    format!("{pkg_tag} · {sub}")
                };
                let sig = format_compact_signature(entry);
                let sig_cols = sig.chars().count().min(18);
                let sig_w = sig_cols as u32 * char_w;
                let right_x = inner_x + inner_w.saturating_sub(sig_w + 3 * s);

                // Compact Field-type color jewel pip indicating primary output domain.
                let pip_col = if !entry.outputs.is_empty() {
                    port_type_color(&entry.out_norm_ty(0), pal)
                } else {
                    pal.muted
                };
                let pip_sz = 3 * s;
                blend_rect_argb(
                    panel,
                    inner_x + 4 * s,
                    ry + row_h.saturating_sub(pip_sz) / 2,
                    pip_sz,
                    pip_sz,
                    if m.compatible {
                        pip_col
                    } else {
                        crate::theme::scale_alpha(pip_col, 1, 3)
                    },
                );

                let text_x = inner_x + 10 * s;
                let left_cols = (right_x.saturating_sub(text_x + 3 * s) / char_w).max(6) as usize;
                let title_col = if is_sel {
                    pal.accent
                } else if !m.compatible {
                    pal.muted
                } else {
                    pal.ivory
                };
                hud::draw_text_argb(
                    panel,
                    &left_txt,
                    text_x,
                    ry + 3 * s,
                    s,
                    left_cols,
                    title_col,
                );
                if right_x > inner_x + 40 * s && sig_cols > 0 {
                    let sig_col = if m.compatible { pal.ok } else { pal.muted };
                    hud::draw_text_argb(panel, &sig, right_x, ry + 3 * s, s, sig_cols, sig_col);
                }

                self.row_rects
                    .push(((bx + pad, ry - vy, inner_w, row_h), m_idx));
            }
        }

        let doc_y = (vy + by + box_h).saturating_sub(doc_h + 2 * s);
        let doc_cols = (inner_w / char_w).max(8) as usize;
        draw_tapered_h(
            panel,
            inner_x,
            doc_y.saturating_sub(2 * s),
            inner_w,
            s,
            crate::theme::scale_alpha(pal.muted, 1, 4),
        );
        let (footer, footer_col) = self
            .matches
            .get(self.selected)
            .and_then(|m| self.entries.get(m.idx))
            .map(|e| {
                if let Some(doc) = e
                    .doc
                    .as_deref()
                    .and_then(|d| d.lines().next())
                    .map(str::trim)
                    .filter(|d| !d.is_empty())
                {
                    (doc.to_owned(), pal.text)
                } else {
                    (e.id.clone(), pal.muted)
                }
            })
            .unwrap_or_else(|| ("enter place · esc cancel".to_owned(), pal.muted));
        hud::draw_text_argb(
            panel,
            &footer,
            inner_x + 2 * s,
            doc_y + s,
            s,
            doc_cols,
            footer_col,
        );
    }
}

impl GraphContextMenu {
    /// Creates a new floating context menu anchored at canvas-local `(cx, cy)`.
    pub fn new(cx: u32, cy: u32, title: impl Into<String>, items: Vec<ContextMenuItem>) -> Self {
        Self {
            anchor_cx: cx,
            anchor_cy: cy,
            title: title.into(),
            items,
            hovered: None,
            box_rect: (0, 0, 0, 0),
            row_rects: Vec::new(),
        }
    }

    /// Updates hovered row index; returns `true` when hover changed.
    pub fn on_hover(&mut self, cx: u32, cy: u32) -> bool {
        let next = self
            .row_rects
            .iter()
            .find(|((rx, ry, rw, rh), _)| {
                cx >= *rx && cy >= *ry && cx < *rx + *rw && cy < *ry + *rh
            })
            .map(|(_, idx)| *idx);
        if self.hovered != next {
            self.hovered = next;
            true
        } else {
            false
        }
    }

    /// Resolves a canvas-local click into `Some(action)` or `None` when outside.
    pub fn on_click(&self, cx: u32, cy: u32) -> Option<ContextMenuAction> {
        for &((rx, ry, rw, rh), idx) in &self.row_rects {
            if cx >= rx && cy >= ry && cx < rx + rw && cy < ry + rh {
                return self.items.get(idx).map(|i| i.action.clone());
            }
        }
        None
    }

    /// Returns `true` when `(cx, cy)` lies inside the menu bounds.
    pub fn contains(&self, cx: u32, cy: u32) -> bool {
        let (bx, by, bw, bh) = self.box_rect;
        bw > 0 && bh > 0 && cx >= bx && cy >= by && cx < bx + bw && cy < by + bh
    }

    /// Renders the compact context menu over the canvas viewport.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        &mut self,
        panel: &mut hud::Panel,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        theme: InspectorTheme,
    ) {
        self.row_rects.clear();
        if self.items.is_empty() || vw < 64 * s || vh < 48 * s {
            self.box_rect = (0, 0, 0, 0);
            return;
        }
        let pal = theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad = 4 * s;
        let hdr_h = if self.title.is_empty() { 0 } else { 11 * s };
        let row_h = 13 * s;
        let max_chars = self
            .items
            .iter()
            .map(|i| i.label.chars().count())
            .chain(std::iter::once(self.title.chars().count()))
            .max()
            .unwrap_or(12)
            .clamp(14, 28);
        let box_w = ((max_chars as u32 * char_w) + pad * 2 + 8 * s).min(vw.saturating_sub(6 * s));
        let box_h =
            (pad * 2 + hdr_h + self.items.len() as u32 * row_h).min(vh.saturating_sub(6 * s));
        let bx = self
            .anchor_cx
            .min(vw.saturating_sub(box_w + 3 * s))
            .max(2 * s);
        let by = self
            .anchor_cy
            .min(vh.saturating_sub(box_h + 3 * s))
            .max(2 * s);
        self.box_rect = (bx, by, box_w, box_h);

        // Unified floating frosted-glass shell (soft halo + feather + top/bottom tapered filaments).
        let halo = 2 * s;
        blend_rect_argb(
            panel,
            (vx + bx).saturating_sub(halo),
            (vy + by).saturating_sub(halo),
            box_w + halo * 2,
            box_h + halo * 2,
            0x3600_0000,
        );
        blend_rect_argb(
            panel,
            vx + bx,
            vy + by,
            box_w,
            box_h,
            crate::theme::scale_alpha(pal.glass_bg, 7, 8),
        );
        feather_rect_edges(panel, vx + bx, vy + by, box_w, box_h, 2 * s, 0x0000_0000);
        draw_tapered_h(
            panel,
            vx + bx + 3 * s,
            vy + by,
            box_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 3, 5),
        );
        draw_tapered_h(
            panel,
            vx + bx + 3 * s,
            vy + by + box_h.saturating_sub(s),
            box_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 2, 5),
        );

        let inner_x = vx + bx + pad;
        let inner_w = box_w.saturating_sub(pad * 2);
        let cols = (inner_w.saturating_sub(4 * s) / char_w).max(6) as usize;
        let mut cy = vy + by + pad;

        if !self.title.is_empty() {
            hud::draw_text_argb(
                panel,
                &self.title,
                inner_x + 2 * s,
                cy + s,
                s,
                cols,
                pal.muted,
            );
            cy += hdr_h;
            draw_tapered_h(
                panel,
                inner_x,
                cy.saturating_sub(2 * s),
                inner_w,
                s,
                crate::theme::scale_alpha(pal.muted, 1, 4),
            );
        }

        for (idx, item) in self.items.iter().enumerate() {
            let ry = cy + idx as u32 * row_h;
            if ry + row_h > vy + by + box_h {
                break;
            }
            let hov = self.hovered == Some(idx);
            if hov {
                blend_rect_argb(
                    panel,
                    inner_x,
                    ry,
                    inner_w,
                    row_h,
                    crate::theme::scale_alpha(pal.row_sel_bg, 5, 6),
                );
                draw_tapered_v(
                    panel,
                    inner_x,
                    ry,
                    2 * s,
                    row_h,
                    if item.accent { pal.err } else { pal.accent },
                );
            }
            let ink = if item.accent {
                if hov { pal.err } else { pal.accent }
            } else if hov {
                pal.ivory
            } else {
                pal.text
            };
            hud::draw_text_argb(
                panel,
                &item.label,
                inner_x + 4 * s,
                ry + 3 * s,
                s,
                cols,
                ink,
            );
            self.row_rects
                .push(((bx + pad, ry - vy, inner_w, row_h), idx));
        }
    }
}

fn format_compact_signature(entry: &NodeSpawnSpec) -> String {
    let ins = if entry.inputs.is_empty() {
        "()".to_owned()
    } else if entry.inputs.len() == 1 {
        short_type(&entry.inputs[0].1)
    } else {
        format!("{}x{}", entry.inputs.len(), short_type(&entry.inputs[0].1))
    };
    let outs = if entry.outputs.is_empty() {
        "()".to_owned()
    } else if entry.outputs.len() == 1 {
        short_type(&entry.outputs[0].1)
    } else {
        format!(
            "{}x{}",
            entry.outputs.len(),
            short_type(&entry.outputs[0].1)
        )
    };
    format!("{ins}->{outs}")
}

fn short_type(ty: &str) -> String {
    let t = ty.trim();
    if t.eq_ignore_ascii_case("Image") || t.eq_ignore_ascii_case("Grid<Vec4>") {
        "Img".to_owned()
    } else if t.starts_with("Grid<") {
        "Grid".to_owned()
    } else if t.starts_with("Rows<") {
        "Rows".to_owned()
    } else if t.starts_with("Volume<") {
        "Vol".to_owned()
    } else if t.chars().count() > 6 {
        t.chars().take(6).collect()
    } else {
        t.to_owned()
    }
}

fn char_to_byte(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

#[cfg(feature = "documents")]
fn convert_catalog_entries(
    entries: Vec<entelechy_session::catalog::CatalogEntry>,
) -> Vec<NodeSpawnSpec> {
    let mut out = Vec::with_capacity(entries.len());
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for entry in entries {
        if entry.internal {
            continue;
        }
        if !seen.insert(entry.id.clone()) {
            continue;
        }
        let is_graph = entry.kind == entelechy_session::catalog::CatalogKind::Graph;
        let use_stmt = if is_graph || entry.use_stmt.trim().is_empty() {
            None
        } else {
            Some(entry.use_stmt)
        };
        let mut inputs = Vec::with_capacity(entry.inputs.len());
        let mut in_norm_tys = Vec::with_capacity(entry.inputs.len());
        for p in entry.inputs {
            let norm = p.structural.unwrap_or_else(|| normalize_field_type(&p.ty));
            inputs.push((p.name, p.ty));
            in_norm_tys.push(norm);
        }
        let mut outputs = Vec::with_capacity(entry.outputs.len());
        let mut out_norm_tys = Vec::with_capacity(entry.outputs.len());
        for p in entry.outputs {
            let norm = p.structural.unwrap_or_else(|| normalize_field_type(&p.ty));
            outputs.push((p.name, p.ty));
            out_norm_tys.push(norm);
        }
        out.push(NodeSpawnSpec {
            is_graph,
            id: entry.id,
            package: entry.package,
            use_stmt,
            doc: entry.doc,
            inputs,
            in_norm_tys,
            outputs,
            out_norm_tys,
            params: entry
                .params
                .into_iter()
                .map(|p| (p.name, p.ty, p.default))
                .collect(),
            default_domain: entry.default_domain,
        });
    }
    out
}

#[cfg(feature = "documents")]
fn append_runtime_kernels(session: &Session, out: &mut Vec<NodeSpawnSpec>) {
    let mut seen: BTreeSet<String> = out.iter().map(|e| e.id.clone()).collect();
    for kv in session.runtime().kernels() {
        if kv.native().is_some() {
            continue;
        }
        let ui_meta = session.kernel_ui_meta(kv.id());
        if ui_meta.is_internal {
            continue;
        }
        let id = kv.id().to_string();
        if !seen.insert(id.clone()) {
            continue;
        }
        let m = kv.manifest();
        let doc = super::sync::extract_kernel_doc_summary(kv.source());
        let mut inputs = Vec::with_capacity(m.inputs.len());
        let mut in_norm_tys = Vec::with_capacity(m.inputs.len());
        for (idx, p) in m.inputs.iter().enumerate() {
            let (disp, norm) = format_manifest_port_type(kv, true, idx);
            inputs.push((p.name.clone(), disp));
            in_norm_tys.push(norm);
        }
        let mut outputs = Vec::with_capacity(m.outputs.len());
        let mut out_norm_tys = Vec::with_capacity(m.outputs.len());
        for (idx, p) in m.outputs.iter().enumerate() {
            let (disp, norm) = format_manifest_port_type(kv, false, idx);
            outputs.push((p.name.clone(), disp));
            out_norm_tys.push(norm);
        }
        out.push(NodeSpawnSpec {
            is_graph: false,
            id,
            package: None,
            use_stmt: None,
            doc,
            inputs,
            in_norm_tys,
            outputs,
            out_norm_tys,
            params: m
                .params
                .iter()
                .map(|p| (p.name.clone(), p.ty.to_string(), format!("{}", p.default)))
                .collect(),
            default_domain: ui_meta.default_domain,
        });
    }
}

#[cfg(not(feature = "documents"))]
fn append_runtime_kernels(_session: &Session, _out: &mut Vec<NodeSpawnSpec>) {}
