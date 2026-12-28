//! High-level [Inspector] live actions: capsule editor sync & atomic apply,
//! Kernel proof & E-Graph optimization, Solve Basin snapshots, scene switching,
//! and Session protocol / mention / console stream ingestion.

use std::collections::VecDeque;

use super::*;

impl Inspector {
    /// Opens the live in-place `.ent` / `.esn` code editor on the active
    /// `CAPSULE` document when writable.
    pub fn open_capsule_editor(&mut self, session: &entelechy_session::Session) -> bool {
        self.start_capsule_edit(session)
    }

    /// Opens the shared live code editor inline inside `GRAPH -> [kernel]` for
    /// the currently selected node's writable owning document (or root scene).
    pub fn open_graph_kernel_editor(&mut self, session: &entelechy_session::Session) -> bool {
        self.start_graph_kernel_edit(session, None)
    }

    /// Whether `GRAPH -> [kernel]` is currently in live inline edit mode.
    pub fn is_graph_kernel_editing(&self) -> bool {
        self.graph_ui.kernel_editing && self.capsule_ui.editor.is_some()
    }

    /// Replaces the open `CAPSULE` live editor buffer text (used by tests & tools).
    pub fn replace_capsule_editor_text(&mut self, text: &str) {
        if let Some(ed) = &mut self.capsule_ui.editor {
            ed.lines = text
                .split('\n')
                .map(|l| l.trim_end_matches('\r').to_owned())
                .collect();
            if ed.lines.is_empty() {
                ed.lines.push(String::new());
            }
            ed.cursor_line = 0;
            ed.cursor_col = 0;
            ed.anchor = None;
            ed.follow_cursor = true;
            ed.break_undo_group();
            ed.mark_diff_stale();
            self.bump();
        }
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_text(&self) -> Option<String> {
        self.capsule_ui.editor.as_ref().map(|ed| ed.text())
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_relative(&self) -> Option<&str> {
        self.capsule_ui
            .editor
            .as_ref()
            .map(|ed| ed.relative.as_str())
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_scroll_y(&self) -> Option<usize> {
        self.capsule_ui.editor.as_ref().map(|ed| ed.scroll_y)
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_cursor_line(&self) -> Option<usize> {
        self.capsule_ui.editor.as_ref().map(|ed| ed.cursor_line)
    }

    #[cfg(test)]
    pub(crate) fn test_kernel_focus_range(&self) -> Option<(usize, usize)> {
        self.graph_ui.kernel_focus_cache.and_then(|(_, _, r)| r)
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_scene_capsule(&self, rel: &str) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| match t {
            HitTarget::SelectCapsuleItem(path) if path == rel => {
                Some((r.x + r.w / 2, r.y + r.h / 2))
            }
            _ => None,
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_capsule_editor(&self) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            matches!(t, HitTarget::CapsuleEditorArea).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_graph_start_kernel_edit(&self) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            matches!(t, HitTarget::GraphStartKernelEdit).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_graph_kernel_area(&self) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            matches!(t, HitTarget::GraphKernelArea).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_graph_canvas(&self) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            matches!(t, HitTarget::GraphCanvas).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_tab(&self, tab: InspectorTab) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            (*t == HitTarget::Tab(tab)).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_has_dirty_draft(&self, rel: &str) -> bool {
        self.has_dirty_draft_for(rel)
    }

    #[cfg(test)]
    pub(crate) fn test_has_editor_diagnostic_hit(&self) -> bool {
        self.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::CapsuleEditorDiagnostic))
    }

    /// Commits the open `CAPSULE` editor together with any other dirty stashed
    /// file drafts in one atomic all-or-nothing Session transaction (`Ctrl+S` / `[apply]`).
    pub(super) fn apply_capsule_edits(
        &mut self,
        session: &mut entelechy_session::Session,
    ) -> InspectorAction {
        let Some(mut active) = self.capsule_ui.editor.take() else {
            return InspectorAction::Consumed;
        };
        let extra_dirty: Vec<String> = self
            .capsule_ui
            .drafts
            .iter()
            .filter(|(k, ed)| *k != &active.relative && ed.is_dirty())
            .map(|(k, _)| k.clone())
            .collect();

        if extra_dirty.is_empty() {
            let res = active.apply_to_session(session);
            let rel = active.relative.clone();
            if res.is_ok() {
                self.capsule_ui.drafts.remove(&rel);
            }
            self.capsule_ui.editor = Some(active);
            self.capsule_ui.cache = None;
            self.graph_ui.kernel_view_cache = None;
            self.graph_ui.kernel_focus_cache = None;
            self.graph_ui.scene_param_ui_cache = None;
            self.bump();
            return match res {
                Ok(summary) => InspectorAction::GraphEdited {
                    summary,
                    committed: true,
                },
                Err(err) => InspectorAction::GraphEditRejected(err),
            };
        }

        // Atomic multi-file batch commit across all dirty drafts + active buffer.
        #[cfg(feature = "documents")]
        {
            let started = clock_now();
            let mut batch: Vec<(std::path::PathBuf, String)> = Vec::new();
            let mut batch_rels: Vec<(std::path::PathBuf, String)> = Vec::new();
            if active.is_dirty() {
                let p = active.target_path(session);
                batch.push((p.clone(), active.text()));
                batch_rels.push((p, active.relative.clone()));
            }
            for key in &extra_dirty {
                if let Some(draft) = self.capsule_ui.drafts.get(key) {
                    let p = draft.target_path(session);
                    batch.push((p.clone(), draft.text()));
                    batch_rels.push((p, draft.relative.clone()));
                }
            }
            let count = batch.len();
            if count == 0 {
                let msg = format!("{} already up to date", active.relative);
                active.status_ok = Some(msg.clone());
                active.status_warn = false;
                self.capsule_ui.editor = Some(active);
                self.bump();
                return InspectorAction::GraphEdited {
                    summary: msg,
                    committed: false,
                };
            }
            match session.apply_documents_batch(&batch) {
                Ok(()) => {
                    let ms_tag = started
                        .map(|t| format!(" · {:.1} ms", t.elapsed().as_secs_f32() * 1000.0))
                        .unwrap_or_default();
                    let noun = if count == 1 { "file" } else { "files" };
                    let summary = format!("hot-swapped {count} {noun}{ms_tag}");
                    active.mark_committed(summary.clone());
                    self.capsule_ui.drafts.clear();
                    self.capsule_ui.editor = Some(active);
                    self.capsule_ui.cache = None;
                    self.graph_ui.kernel_view_cache = None;
                    self.graph_ui.kernel_focus_cache = None;
                    self.graph_ui.scene_param_ui_cache = None;
                    self.bump();
                    InspectorAction::GraphEdited {
                        summary,
                        committed: true,
                    }
                }
                Err((offending_path, diag)) => {
                    // If a stashed draft caused the compiler refusal, switch straight to it.
                    let offending_rel = offending_path.as_deref().and_then(|op| {
                        let op_norm = op.to_string_lossy().replace('\\', "/");
                        batch_rels.iter().find_map(|(bp, rel)| {
                            let bp_norm = bp.to_string_lossy().replace('\\', "/");
                            (bp == op || op_norm.ends_with(rel) || bp_norm == op_norm)
                                .then(|| rel.clone())
                        })
                    });
                    if let Some(bad_rel) = offending_rel
                        && bad_rel != active.relative
                        && let Some(mut bad_ed) = self.capsule_ui.drafts.remove(&bad_rel)
                    {
                        if active.is_dirty() {
                            self.capsule_ui
                                .drafts
                                .insert(active.relative.clone(), active);
                        }
                        bad_ed.set_error(diag.clone());
                        self.capsule_ui.selected_item = Some(bad_rel);
                        self.capsule_ui.editor = Some(bad_ed);
                        if self.tab == InspectorTab::Graph {
                            self.tab = InspectorTab::Capsule;
                            self.graph_ui.kernel_editing = false;
                            self.graph_ui.kernel_edit_target = None;
                            self.graph_ui.kernel_focus_cache = None;
                        }
                    } else {
                        active.set_error(diag.clone());
                        self.capsule_ui.editor = Some(active);
                    }
                    self.bump();
                    InspectorAction::GraphEditRejected(diag)
                }
            }
        }
        #[cfg(not(feature = "documents"))]
        {
            let msg = "live document editing is unavailable in bundle-only builds".to_owned();
            active.set_error(msg.clone());
            self.capsule_ui.editor = Some(active);
            self.bump();
            InspectorAction::GraphEditRejected(msg)
        }
    }

    /// Returns the cached [`crate::graph_canvas::ProofBadge`] for `node_id`.
    #[inline]
    pub fn proof_badge(&self, node_id: &str) -> crate::graph_canvas::ProofBadge {
        self.graph.proof_badge(node_id)
    }

    /// Selects or clears the active node in the Node Graph canvas.
    pub fn select_graph_node(&mut self, node_id: Option<&str>) {
        self.graph.select(node_id.map(str::to_owned));
        self.bump();
    }

    /// Runs static proof-carrying interval analysis on one named node (or every
    /// compute node in the active graph when `target` is `None`), caching
    /// [`ProofCertificate`] summaries and lighting up Node Graph proof jewels.
    pub fn prove_nodes(
        &mut self,
        session: &entelechy_session::Session,
        target: Option<&str>,
    ) -> Result<String, String> {
        let graph = session
            .graph()
            .ok_or_else(|| "no active graph loaded".to_owned())?;
        if let Some(name) = target {
            let node = graph
                .nodes
                .iter()
                .find(|n| n.id.0.as_str() == name)
                .ok_or_else(|| format!("node `{name}` not found in graph"))?;
            let cert = self
                .graph_ui
                .proof_cache
                .prove(session, &node.kernel)?
                .clone();
            for other in &graph.nodes {
                if other.kernel == node.kernel {
                    self.graph
                        .set_proof_badge(&other.id.0, cert.generation, cert.badge);
                }
            }
            self.bump();
            return Ok(format!(
                "{}: {} · {}",
                node.id, cert.detail_line, cert.bounds_line
            ));
        }

        let mut proved_ok = 0usize;
        let mut caution = 0usize;
        let mut total = 0usize;
        for node in &graph.nodes {
            if session.runtime().kernel(&node.kernel).is_none() {
                continue;
            }
            if let Ok(cert) = self.graph_ui.proof_cache.prove(session, &node.kernel) {
                let badge = cert.badge;
                let generation = cert.generation;
                self.graph.set_proof_badge(&node.id.0, generation, badge);
                total += 1;
                match badge {
                    crate::graph_canvas::ProofBadge::Proved => proved_ok += 1,
                    crate::graph_canvas::ProofBadge::Caution => caution += 1,
                    crate::graph_canvas::ProofBadge::Unchecked => {}
                }
            }
        }
        self.bump();
        if total == 0 {
            Err("no provable IR kernels in active graph".to_owned())
        } else {
            Ok(format!(
                "proved {total} node(s): {proved_ok} safe · {caution} caution"
            ))
        }
    }

    /// Runs E-Graph equality-saturation optimization with formal equivalence
    /// proof and atomic hot-swap on `target` (or the currently selected node).
    pub fn optimize_node_egraph(
        &mut self,
        session: &mut entelechy_session::Session,
        target: Option<&str>,
    ) -> Result<String, String> {
        let node_name = target
            .map(str::to_owned)
            .or_else(|| self.graph.selected().map(str::to_owned))
            .ok_or_else(|| "select a compute node or pass `:opt <node>`".to_owned())?;
        let (kernel_id, siblings): (entelechy_kernel::KernelId, Vec<String>) = {
            let graph = session
                .graph()
                .ok_or_else(|| "no active graph loaded".to_owned())?;
            let node = graph
                .nodes
                .iter()
                .find(|n| n.id.0 == node_name)
                .ok_or_else(|| format!("node `{node_name}` not found in graph"))?;
            let k = node.kernel.clone();
            let sibs = graph
                .nodes
                .iter()
                .filter(|n| n.kernel == k)
                .map(|n| n.id.to_string())
                .collect();
            (k, sibs)
        };
        let (summary, badge) = self.graph_ui.proof_cache.optimize(session, &kernel_id)?;
        let new_gen = session
            .runtime()
            .kernel(&kernel_id)
            .map(|kv| kv.generation().0)
            .unwrap_or(0);
        for id in &siblings {
            self.graph.set_proof_badge(id, new_gen, badge);
        }
        self.graph_ui.kernel_view_cache = None;
        self.graph_ui.kernel_focus_cache = None;
        self.bump();
        Ok(format!("{node_name}: {summary}"))
    }

    /// Stores the latest `:solve` or MCP `op: "solve"` telemetry snapshot and
    /// expands the frosted Solve Basin Card in `SESSION`.
    pub fn set_solve_snapshot(&mut self, snap: crate::solve_ui::SolveSnapshot) {
        self.solve_ui.snapshot = Some(Arc::new(snap));
        self.solve_ui.collapsed = false;
        self.bump();
    }

    /// Dismisses the active Solve Basin Card. Returns `true` if one was visible.
    pub fn clear_solve_snapshot(&mut self) -> bool {
        if self.solve_ui.snapshot.take().is_some() {
            self.solve_ui.collapsed = false;
            self.bump();
            true
        } else {
            false
        }
    }

    /// Latest live `:solve` or MCP `op: "solve"` snapshot, if any.
    pub fn solve_snapshot(&self) -> Option<&crate::solve_ui::SolveSnapshot> {
        self.solve_ui.snapshot.as_deref()
    }

    /// Clears transient drag/edit/scene-cache state after a scene or capsule switch
    /// while preserving the human's workspace layout (dock, splits, and collapsed panes).
    pub fn on_scene_switch(&mut self) {
        self.graph_ui.param_scroll = 0;
        self.graph_ui.kernel_scroll = 0;
        self.graph_ui.kernel_view_cache = None;
        self.graph_ui.kernel_editing = false;
        self.graph_ui.kernel_edit_target = None;
        self.graph_ui.kernel_focus_cache = None;
        self.graph_ui.last_kernel_view_click = None;
        self.graph_ui.proof_cache.clear();
        self.graph_ui.scene_param_ui_cache = None;
        self.graph_ui.last_preview_node = None;
        self.capsule_ui.selected_item = None;
        self.capsule_ui.universe = None;
        self.capsule_ui.tree_scroll = 0;
        self.capsule_ui.view_scroll = 0;
        self.capsule_ui.folded_groups.clear();
        self.capsule_ui.cache = None;
        self.capsule_ui.editor = None;
        self.capsule_ui.drafts.clear();
        self.capsule_ui.editor_selecting = false;
        self.capsule_ui.last_editor_click = None;
        self.capsule_ui.last_code_view_click = None;
        self.capsule_ui.last_tree_click = None;
        self.capsule_ui.tree_search_cache = None;
        self.capsule_ui.code_layout_cache = None;
        self.capsule_ui.code_search_cache = None;
        self.capsule_ui.folded_blocks.clear();
        self.capsule_ui.count_cache = 0;
        self.search.open = false;
        self.search.focused = false;
        self.search.query.clear();
        self.search.cursor = 0;
        self.search.match_idx = 0;
        self.debug_ui.preview_scroll = 0;
        self.debug_ui.frame_wave.clear();
        self.solve_ui.snapshot = None;
        self.solve_ui.collapsed = false;
        self.graph_ui.scrub = None;
        self.scroll_drag = None;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.opacity_drag = None;
        self.last_splitter_click = None;
        self.last_header_click = None;
        self.motion.scroll_active_at = None;
        self.graph_ui.drag = None;
        self.graph_ui.last_wheel = None;
        self.graph.on_scene_switch();
        self.graph_ui.param_edit = None;
        self.graph_ui.param_popover = None;
        self.graph_ui.folded_param_groups.clear();
        self.graph_ui.expanded_records.clear();
        self.graph_ui.param_ai_touch.clear();
        self.session_ui.selected_event = None;
        self.session_ui.selected_mention = None;
        self.session_ui.detail_scroll = 0;
        self.session_ui.universe = None;
        self.session_ui.cmd_selected = 0;
        self.session_ui.cmd_suggest_scroll = 0;
        self.session_ui.cmd_navigated = false;
        self.session_ui.cmd_catalog_forced = false;
        self.session_ui.cmd_popup_dismissed = false;
        self.session_ui.cmd_suggestions.clear();
        self.session_ui.seen_mention_ids.clear();
        self.bump();
    }

    /// Opens `SESSION` with keyboard focus and prefills `prefix` (such as `"@agent "`)
    /// when the input box is currently empty.
    pub fn focus_session_mention(&mut self, prefix: &str) {
        self.open = true;
        self.tab = InspectorTab::Session;
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = true;
        if self.session_ui.cmd_input.trim().is_empty() {
            self.session_ui.cmd_input = prefix.to_owned();
            self.session_ui.cmd_cursor = self.session_ui.cmd_input.chars().count();
        }
        self.session_ui.cmd_catalog_forced = false;
        self.session_ui.cmd_popup_dismissed = false;
        self.bump();
    }

    /// Appends any newly arrived shared-memory `@agent` mentions or AI replies
    /// into the unified `SESSION` stream in chronological order.
    pub fn sync_mentions(
        &mut self,
        mentions: &VecDeque<entelechy_stage::attention::MentionRecord>,
    ) {
        use entelechy_stage::attention::{MentionRole, MentionStatus};
        self.session_ui.has_working_agent = mentions.iter().any(|m| {
            m.role == MentionRole::Human
                && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
        });
        self.session_ui.mention_cache = mentions.iter().cloned().collect();
        let mut added = false;
        let mut newest_human_active = None;
        let mut newest_agent_reply: Option<(u64, Option<u64>)> = None;
        for m in mentions {
            if !self.session_ui.seen_mention_ids.contains(&m.id) {
                self.session_ui.seen_mention_ids.push(m.id);
                if self.session_ui.seen_mention_ids.len() > 64 {
                    self.session_ui.seen_mention_ids.remove(0);
                }
                self.session_ui.stream.push_back(StreamEntry::Mention(m.id));
                while self.session_ui.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                    self.session_ui.stream.pop_front();
                }
                if m.role == MentionRole::Human
                    && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
                {
                    newest_human_active = Some(m.id);
                } else if m.role == MentionRole::Agent {
                    newest_agent_reply = Some((m.id, m.reply_to));
                }
                added = true;
            }
        }
        if self.session_ui.cmd_input.is_empty() && !self.cmd_popup_visible() {
            let matches_scope = |u: Option<&str>| -> bool {
                if self.session_ui.scope_all {
                    return true;
                }
                let Some(active) = self.session_ui.universe.as_deref() else {
                    return true;
                };
                u.unwrap_or("main").eq_ignore_ascii_case(active)
            };
            if let Some(hid) = newest_human_active {
                let u = mentions
                    .iter()
                    .find(|m| m.id == hid)
                    .and_then(|m| m.universe.as_deref());
                if matches_scope(u) {
                    // Immediately open the live streaming workbench for the prompt just sent.
                    self.session_ui.selected_event = None;
                    self.session_ui.selected_mention = Some(hid);
                    self.session_ui.detail_scroll = 0;
                }
            } else if let Some((reply_id, reply_to)) = newest_agent_reply {
                let u = mentions
                    .iter()
                    .find(|m| m.id == reply_id)
                    .and_then(|m| m.universe.as_deref());
                // Seamlessly hand off from the live stream (or an idle detail pane)
                // to the finished reply without hijacking a manual older selection
                // or stealing focus from another universe.
                let follow_reply = matches_scope(u)
                    && self.session_ui.selected_event.is_none()
                    && (self.session_ui.selected_mention.is_none()
                        || self.session_ui.selected_mention == reply_to);
                if follow_reply {
                    self.session_ui.selected_event = None;
                    self.session_ui.selected_mention = Some(reply_id);
                    self.session_ui.detail_scroll = 0;
                }
            }
        }
        if added {
            self.session_ui.cmd_scroll_from_bottom = 0;
            self.bump();
        }
    }

    /// Active universe mirrored by `SESSION`, if set.
    pub fn session_universe(&self) -> Option<&str> {
        self.session_ui.universe.as_deref()
    }

    /// Updates the focused universe mirrored by `SESSION`. When switching
    /// universes in scoped mode (default), smoothly switches scroll and detail
    /// selection to match the newly focused universe (auto-showing any live
    /// streaming workbench active on that universe).
    pub fn set_session_universe(&mut self, universe: Option<String>) {
        let next = universe
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if self.session_ui.universe == next {
            return;
        }
        self.session_ui.universe = next;
        if !self.session_ui.scope_all {
            let active = self.session_ui.universe.as_deref().unwrap_or("main");
            self.session_ui.cmd_scroll_from_bottom = 0;
            if let Some(ev_seq) = self.session_ui.selected_event {
                let keep = self
                    .session_ui
                    .protocol_events
                    .iter()
                    .find(|e| e.seq == ev_seq)
                    .is_some_and(|e| {
                        e.universe
                            .as_deref()
                            .is_none_or(|u| u.eq_ignore_ascii_case(active))
                    });
                if !keep {
                    self.session_ui.selected_event = None;
                }
            }
            if let Some(mid) = self.session_ui.selected_mention {
                let keep = self
                    .session_ui
                    .mention_cache
                    .iter()
                    .find(|m| m.id == mid)
                    .is_some_and(|m| {
                        m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(active)
                    });
                if !keep {
                    self.session_ui.selected_mention = None;
                }
            }
            if self.session_ui.selected_event.is_none()
                && self.session_ui.selected_mention.is_none()
                && let Some(live) = self.session_ui.mention_cache.iter().rev().find(|m| {
                    m.role == entelechy_stage::attention::MentionRole::Human
                        && matches!(
                            m.status,
                            entelechy_stage::attention::MentionStatus::Working
                                | entelechy_stage::attention::MentionStatus::Pending
                        )
                        && m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(active)
                })
            {
                self.session_ui.selected_mention = Some(live.id);
                self.session_ui.detail_scroll = 0;
            }
            self.bump();
        }
    }

    /// Highlights a parameter row briefly when changed over the Creation Protocol.
    pub fn mark_param_touched(&mut self, name: impl Into<String>) {
        if let Some(now) = clock_now() {
            self.graph_ui.param_ai_touch.insert(name.into(), now);
        }
        self.motion.pulse_ai(true);
        self.bump();
    }

    /// Records a completed Creation Protocol operation into the unified `SESSION` stream.
    pub fn push_protocol_event(
        &mut self,
        op: impl Into<String>,
        from: impl Into<String>,
        detail: impl Into<String>,
        ok: bool,
        summary: impl Into<String>,
        elapsed_ms: f32,
    ) {
        let u = self.session_ui.universe.clone();
        self.push_protocol_event_in(op, from, detail, ok, summary, elapsed_ms, u);
    }

    /// Records a completed Creation Protocol operation tagged with an explicit
    /// Multiverse branch (`None` for global cross-universe operations).
    #[allow(clippy::too_many_arguments)]
    pub fn push_protocol_event_in(
        &mut self,
        op: impl Into<String>,
        from: impl Into<String>,
        detail: impl Into<String>,
        ok: bool,
        summary: impl Into<String>,
        elapsed_ms: f32,
        universe: Option<String>,
    ) {
        self.session_ui.protocol_seq = self.session_ui.protocol_seq.wrapping_add(1);
        if ok {
            self.session_ui.protocol_ok_count += 1;
        } else {
            self.session_ui.protocol_err_count += 1;
        }
        let from = from.into();
        let ev = ProtocolEvent {
            seq: self.session_ui.protocol_seq,
            op: op.into(),
            from: from.clone(),
            detail: detail.into(),
            ok,
            summary: summary.into(),
            elapsed_ms,
            universe: universe.filter(|u| !u.trim().is_empty()),
        };
        if from != "cmd" {
            self.session_ui
                .stream
                .push_back(StreamEntry::Protocol(ev.clone()));
            while self.session_ui.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                self.session_ui.stream.pop_front();
            }
            self.session_ui.cmd_scroll_from_bottom = 0;
            self.motion.pulse_ai(ok);
        }
        self.session_ui.protocol_events.push_front(ev);
        while self.session_ui.protocol_events.len() > MAX_PROTOCOL_EVENTS {
            self.session_ui.protocol_events.pop_back();
        }
        self.bump();
    }

    /// Returns captured protocol events (newest first).
    pub fn protocol_events(&self) -> &VecDeque<ProtocolEvent> {
        &self.session_ui.protocol_events
    }

    /// Appends a line to the unified `SESSION` stream scoped to the active universe.
    pub fn push_console_line(&mut self, kind: ConsoleLineKind, text: impl Into<String>) {
        let u = self.session_ui.universe.clone();
        self.push_console_line_in(kind, text, u);
    }

    /// Appends a line to the unified `SESSION` stream with an explicit universe
    /// tag (`None` for global cross-universe commands).
    pub fn push_console_line_in(
        &mut self,
        kind: ConsoleLineKind,
        text: impl Into<String>,
        universe: Option<String>,
    ) {
        let raw = text.into();
        let tag = universe.filter(|u| !u.trim().is_empty());
        for piece in raw.lines() {
            let line = ConsoleLine {
                kind,
                text: piece.to_owned(),
                universe: tag.clone(),
            };
            self.session_ui.cmd_lines.push_back(line.clone());
            while self.session_ui.cmd_lines.len() > MAX_CONSOLE_LINES {
                self.session_ui.cmd_lines.pop_front();
            }
            self.session_ui.stream.push_back(StreamEntry::Console(line));
            while self.session_ui.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                self.session_ui.stream.pop_front();
            }
        }
        self.session_ui.cmd_scroll_from_bottom = 0;
        self.bump();
    }

    /// Returns the `SESSION` console output lines (oldest first).
    pub fn console_lines(&self) -> impl Iterator<Item = (&str, ConsoleLineKind)> {
        self.session_ui
            .cmd_lines
            .iter()
            .map(|l| (l.text.as_str(), l.kind))
    }

    /// Whether physical pixel `(px, py)` falls inside the visible Inspector UI.
    pub fn contains_point(&self, px: f64, py: f64) -> bool {
        let Some(bounds) = self.layout.bounds else {
            return false;
        };
        if px < 0.0 || py < 0.0 {
            return false;
        }
        bounds.contains(px as u32, py as u32)
    }

    pub(super) fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.chrome_revision = self.chrome_revision.wrapping_add(1).max(1);
        self.canvas_revision = self.canvas_revision.wrapping_add(1).max(1);
    }

    pub(super) fn bump_canvas(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.canvas_revision = self.canvas_revision.wrapping_add(1).max(1);
    }
}
