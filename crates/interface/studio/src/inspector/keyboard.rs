//! Keyboard navigation, `SESSION` command/JSON autocomplete, history recall,
//! inline numeric parameter editing, and IME text commit handling.

use entelechy_session::Session;

use super::helpers::{
    backspace_at, current_node_param_value, current_param_value, delete_at, ghost_suffix,
    insert_at, parse_value_like, parse_value_like_with_meta, replace_component,
};
use super::{ConsoleLineKind, Inspector, InspectorAction, MAX_CMD_HISTORY};

/// Whether a `SESSION` console command operates across universes/globally so
/// its echo and output stay visible regardless of which universe is focused.
pub fn is_global_console_command(raw: &str) -> bool {
    let trimmed = raw.trim().trim_start_matches(':').trim();
    if trimmed.starts_with('{') {
        return false;
    }
    let head = trimmed
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        head.as_str(),
        "spawn"
            | "fork"
            | "drop"
            | "rm"
            | "focus"
            | "checkout"
            | "co"
            | "stage"
            | "page"
            | "layout"
            | "pagesize"
            | "grid"
            | "zoom"
            | "f2"
            | "live"
            | "frozen"
            | "hold"
            | "ls"
            | "tree"
            | "diff"
            | "merge"
            | "agent"
            | "serve"
            | "open"
            | "theme"
            | "skin"
            | "dock"
            | "backdrop"
            | "bg"
            | "inspector"
            | "studio"
            | "help"
            | "stop"
            | "cancel"
            | "quit"
    )
}

impl Inspector {
    pub(super) fn reset_cmd_selection(&mut self) {
        self.session_ui.cmd_selected = 0;
        self.session_ui.cmd_suggest_scroll = 0;
        self.session_ui.cmd_navigated = false;
        self.session_ui.cmd_popup_dismissed = false;
    }

    pub(super) fn submit_cmd_line(&mut self, raw: String) -> InspectorAction {
        let line = raw.trim().to_owned();
        self.session_ui.cmd_input.clear();
        self.session_ui.cmd_cursor = 0;
        self.session_ui.cmd_history_pos = None;
        self.session_ui.cmd_catalog_forced = false;
        self.reset_cmd_selection();
        self.bump();
        if line.is_empty() {
            return InspectorAction::Consumed;
        }
        if self.session_ui.cmd_history.last().map(String::as_str) != Some(line.as_str()) {
            self.session_ui.cmd_history.push(line.clone());
            if self.session_ui.cmd_history.len() > MAX_CMD_HISTORY {
                self.session_ui.cmd_history.remove(0);
            }
        }
        if !line.starts_with('@') {
            let echo = if line.starts_with('{') || line.starts_with(':') {
                line.clone()
            } else {
                format!(": {line}")
            };
            let scope = if is_global_console_command(&line) {
                None
            } else {
                self.session_ui.universe.clone()
            };
            self.push_console_line_in(ConsoleLineKind::Prompt, echo, scope);
        }
        InspectorAction::SubmitCommand(line)
    }

    pub(super) fn apply_cmd_suggestion(
        &mut self,
        sug: &crate::cmd::CommandSuggestion,
        execute_quick: bool,
    ) -> InspectorAction {
        if execute_quick && let Some(exec) = &sug.quick_exec {
            return self.submit_cmd_line(exec.clone());
        }
        if let Some(comp) = &sug.completion {
            self.session_ui.cmd_input = comp.clone();
            self.session_ui.cmd_cursor = self.session_ui.cmd_input.chars().count();
            self.session_ui.cmd_history_pos = None;
            self.session_ui.cmd_catalog_forced = false;
            self.reset_cmd_selection();
            self.session_ui.cmd_focused = true;
            self.bump();
        }
        InspectorAction::Consumed
    }

    /// Handles keyboard input while [`Self::wants_keyboard`] is true.
    pub fn on_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        cmd_palette: &crate::cmd::CommandPalette,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        self.on_key_ext(
            key_name,
            text,
            shortcut,
            false,
            session,
            cmd_palette,
            clipboard_text,
        )
    }

    /// Handles keyboard input while [`Self::wants_keyboard`] is true, carrying
    /// the `Shift` modifier (e.g. `Shift+Enter` for previous search match).
    #[allow(clippy::too_many_arguments)]
    pub fn on_key_ext(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        shift: bool,
        session: &mut Session,
        cmd_palette: &crate::cmd::CommandPalette,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        if !self.wants_keyboard() {
            return InspectorAction::PassThrough;
        }

        if let Some(act) =
            self.popover_on_key(key_name, text, shortcut, session, clipboard_text.clone())
        {
            return act;
        }

        if self.open
            && self.tab == super::InspectorTab::Graph
            && !self.graph_ui.canvas_collapsed
            && self.graph.picker().is_some()
        {
            return self.handle_picker_key(key_name, text, shortcut, session, clipboard_text);
        }

        if shortcut && key_name.eq_ignore_ascii_case("f") {
            self.open_search();
            return InspectorAction::Consumed;
        }

        if shortcut && key_name.eq_ignore_ascii_case("s") && self.is_code_editor_active() {
            return self.apply_capsule_edits(session);
        }

        if self.search.focused {
            return self.handle_search_key(
                key_name,
                text,
                shortcut,
                shift,
                session,
                clipboard_text,
            );
        }

        if self.graph_ui.param_edit.is_some() {
            return self.handle_param_edit_key(key_name, text, shortcut, session, clipboard_text);
        }

        if self.is_code_editor_active() {
            return self.handle_capsule_editor_key(
                key_name,
                text,
                shortcut,
                shift,
                session,
                clipboard_text,
            );
        }

        match key_name {
            "Escape" => {
                let viewing_live_agent = self.session_ui.selected_event.is_none()
                    && self.session_ui.selected_mention.is_some_and(|id| {
                        self.session_ui.mention_cache.iter().any(|m| {
                            m.id == id
                                && m.role == entelechy_stage::attention::MentionRole::Human
                                && matches!(
                                    m.status,
                                    entelechy_stage::attention::MentionStatus::Pending
                                        | entelechy_stage::attention::MentionStatus::Working
                                )
                        })
                    });
                if self.cmd_popup_visible() {
                    self.session_ui.cmd_catalog_forced = false;
                    self.session_ui.cmd_popup_dismissed = true;
                    self.session_ui.cmd_navigated = false;
                } else if self.session_ui.cmd_input.is_empty()
                    && self.session_ui.has_working_agent
                    && (viewing_live_agent
                        || (self.session_ui.selected_event.is_none()
                            && self.session_ui.selected_mention.is_none()))
                {
                    self.bump();
                    return InspectorAction::CancelAgent;
                } else if self.session_ui.selected_event.is_some()
                    || self.session_ui.selected_mention.is_some()
                {
                    self.session_ui.selected_event = None;
                    self.session_ui.selected_mention = None;
                    self.session_ui.detail_scroll = 0;
                } else {
                    self.session_ui.cmd_focused = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                if self.session_ui.cmd_input.trim().is_empty() {
                    if self.session_ui.cmd_catalog_forced {
                        let suggestions = cmd_palette.suggest_with_agents(
                            &self.session_ui.cmd_input,
                            session,
                            &self.session_ui.cached_online_agents,
                        );
                        let sel = self
                            .session_ui
                            .cmd_selected
                            .min(suggestions.len().saturating_sub(1));
                        if let Some(sug) = suggestions.get(sel) {
                            return self.apply_cmd_suggestion(sug, true);
                        }
                    }
                    return InspectorAction::Consumed;
                }
                if self.session_ui.cmd_navigated && self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.session_ui.cmd_input,
                        session,
                        &self.session_ui.cached_online_agents,
                    );
                    let sel = self
                        .session_ui
                        .cmd_selected
                        .min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel) {
                        return self.apply_cmd_suggestion(sug, true);
                    }
                }
                let line = self.session_ui.cmd_input.clone();
                self.submit_cmd_line(line)
            }
            "Tab" => {
                if self.session_ui.cmd_input.is_empty() && !self.session_ui.cmd_catalog_forced {
                    self.session_ui.cmd_catalog_forced = true;
                    self.session_ui.cmd_popup_dismissed = false;
                    self.session_ui.cmd_selected = 0;
                    self.session_ui.cmd_suggest_scroll = 0;
                    self.session_ui.cmd_navigated = true;
                    self.session_ui.cmd_suggestions = cmd_palette.suggest_with_agents(
                        &self.session_ui.cmd_input,
                        session,
                        &self.session_ui.cached_online_agents,
                    );
                    self.bump();
                    return InspectorAction::Consumed;
                }
                let suggestions = cmd_palette.suggest_with_agents(
                    &self.session_ui.cmd_input,
                    session,
                    &self.session_ui.cached_online_agents,
                );
                let sel = self
                    .session_ui
                    .cmd_selected
                    .min(suggestions.len().saturating_sub(1));
                if let Some(sug) = suggestions.get(sel).or_else(|| suggestions.first()) {
                    return self.apply_cmd_suggestion(sug, false);
                }
                InspectorAction::Consumed
            }
            "Backspace" => {
                backspace_at(
                    &mut self.session_ui.cmd_input,
                    &mut self.session_ui.cmd_cursor,
                );
                self.session_ui.cmd_history_pos = None;
                if self.session_ui.cmd_input.is_empty() {
                    self.session_ui.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut self.session_ui.cmd_input, self.session_ui.cmd_cursor);
                self.session_ui.cmd_history_pos = None;
                if self.session_ui.cmd_input.is_empty() {
                    self.session_ui.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                self.session_ui.cmd_cursor = self.session_ui.cmd_cursor.saturating_sub(1);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                let len = self.session_ui.cmd_input.chars().count();
                if self.session_ui.cmd_cursor == len
                    && self.cmd_popup_visible()
                    && !self.session_ui.cmd_input.is_empty()
                {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.session_ui.cmd_input,
                        session,
                        &self.session_ui.cached_online_agents,
                    );
                    let sel = self
                        .session_ui
                        .cmd_selected
                        .min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel)
                        && let Some(comp) = &sug.completion
                        && ghost_suffix(&self.session_ui.cmd_input, comp).is_some()
                    {
                        return self.apply_cmd_suggestion(sug, false);
                    }
                }
                self.session_ui.cmd_cursor = (self.session_ui.cmd_cursor + 1).min(len);
                self.bump();
                InspectorAction::Consumed
            }
            "Home" => {
                self.session_ui.cmd_cursor = 0;
                self.bump();
                InspectorAction::Consumed
            }
            "End" => {
                self.session_ui.cmd_cursor = self.session_ui.cmd_input.chars().count();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowUp" => {
                if self.cmd_popup_visible() && self.session_ui.cmd_history_pos.is_none() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.session_ui.cmd_input,
                        session,
                        &self.session_ui.cached_online_agents,
                    );
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.session_ui.cmd_selected > 0 {
                            self.session_ui.cmd_selected -= 1;
                            if self.session_ui.cmd_selected < self.session_ui.cmd_suggest_scroll {
                                self.session_ui.cmd_suggest_scroll = self.session_ui.cmd_selected;
                            }
                        } else {
                            self.session_ui.cmd_selected = suggestions.len() - 1;
                            self.session_ui.cmd_suggest_scroll =
                                self.session_ui.cmd_selected.saturating_sub(vis - 1);
                        }
                        self.session_ui.cmd_navigated = true;
                        self.session_ui.cmd_suggestions = suggestions;
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                }
                if !self.session_ui.cmd_history.is_empty() {
                    let next = match self.session_ui.cmd_history_pos {
                        None => self.session_ui.cmd_history.len() - 1,
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.session_ui.cmd_history_pos = Some(next);
                    self.session_ui.cmd_input = self.session_ui.cmd_history[next].clone();
                    self.session_ui.cmd_cursor = self.session_ui.cmd_input.chars().count();
                    self.session_ui.cmd_catalog_forced = false;
                    self.session_ui.cmd_selected = 0;
                    self.session_ui.cmd_suggest_scroll = 0;
                    self.session_ui.cmd_navigated = false;
                    self.session_ui.cmd_popup_dismissed = true;
                    self.bump();
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(pos) = self.session_ui.cmd_history_pos {
                    if pos + 1 < self.session_ui.cmd_history.len() {
                        let next = pos + 1;
                        self.session_ui.cmd_history_pos = Some(next);
                        self.session_ui.cmd_input = self.session_ui.cmd_history[next].clone();
                        self.session_ui.cmd_popup_dismissed = true;
                    } else {
                        self.session_ui.cmd_history_pos = None;
                        self.session_ui.cmd_input.clear();
                        self.session_ui.cmd_popup_dismissed = false;
                    }
                    self.session_ui.cmd_cursor = self.session_ui.cmd_input.chars().count();
                    self.session_ui.cmd_selected = 0;
                    self.session_ui.cmd_suggest_scroll = 0;
                    self.session_ui.cmd_navigated = false;
                    self.bump();
                    return InspectorAction::Consumed;
                }
                if self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.session_ui.cmd_input,
                        session,
                        &self.session_ui.cached_online_agents,
                    );
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.session_ui.cmd_selected + 1 < suggestions.len() {
                            self.session_ui.cmd_selected += 1;
                            if self.session_ui.cmd_selected
                                >= self.session_ui.cmd_suggest_scroll + vis
                            {
                                self.session_ui.cmd_suggest_scroll =
                                    self.session_ui.cmd_selected + 1 - vis;
                            }
                        } else {
                            self.session_ui.cmd_selected = 0;
                            self.session_ui.cmd_suggest_scroll = 0;
                        }
                        self.session_ui.cmd_navigated = true;
                        self.session_ui.cmd_suggestions = suggestions;
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                if self.session_ui.has_working_agent {
                    self.bump();
                    return InspectorAction::CancelAgent;
                }
                if !self.session_ui.cmd_input.is_empty() {
                    self.session_ui.cmd_input.clear();
                    self.session_ui.cmd_cursor = 0;
                    self.session_ui.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.session_ui.cmd_input.clear();
                self.session_ui.cmd_cursor = 0;
                self.session_ui.cmd_history_pos = None;
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(
                        &mut self.session_ui.cmd_input,
                        &mut self.session_ui.cmd_cursor,
                        &single_line,
                    );
                    self.session_ui.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(
                        &mut self.session_ui.cmd_input,
                        &mut self.session_ui.cmd_cursor,
                        typed,
                    );
                    self.session_ui.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ => InspectorAction::Consumed,
        }
    }

    /// Inserts committed IME text into whichever Inspector input box is focused.
    pub fn insert_ime_text(&mut self, text: &str) -> bool {
        if self.popover_insert_ime(text) {
            return true;
        }
        if self.open
            && self.tab == super::InspectorTab::Graph
            && !self.graph_ui.canvas_collapsed
            && let Some(picker) = self.graph.picker_mut()
        {
            picker.insert_text(text);
            self.bump_canvas();
            return true;
        }
        if self.open && self.search.focused {
            insert_at(&mut self.search.query, &mut self.search.cursor, text);
            self.search.match_idx = 0;
            self.debug_ui.preview_scroll = 0;
            self.session_ui.cmd_scroll_from_bottom = 0;
            self.bump();
            return true;
        }
        if let Some(edit) = &mut self.graph_ui.param_edit {
            insert_at(&mut edit.input, &mut edit.cursor, text);
            self.bump();
            return true;
        }
        if self.is_code_editor_active()
            && let Some(ed) = &mut self.capsule_ui.editor
        {
            ed.insert_text(text);
            self.bump();
            return true;
        }
        if self.open && self.session_ui.cmd_focused {
            insert_at(
                &mut self.session_ui.cmd_input,
                &mut self.session_ui.cmd_cursor,
                text,
            );
            self.session_ui.cmd_history_pos = None;
            self.reset_cmd_selection();
            self.bump();
            return true;
        }
        false
    }

    fn handle_picker_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        match key_name {
            "Escape" => {
                self.graph.close_picker();
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let picked = self.graph.picker().and_then(|p| p.take_selected());
                self.graph.close_picker();
                if let Some((spec, world_pos, wire_ctx)) = picked {
                    let out = self
                        .graph
                        .add_catalog_node(session, spec, world_pos, wire_ctx);
                    self.finish_graph_edit(out)
                } else {
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            "ArrowUp" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_up();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_down();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_left();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_right();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "Home" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_home();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "End" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.move_end();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "Backspace" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.backspace();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            "Delete" => {
                if let Some(p) = self.graph.picker_mut() {
                    p.delete();
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(clip) = clipboard_text
                    && let Some(p) = self.graph.picker_mut()
                {
                    p.insert_text(&clip);
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(t) = text
                    && !t.is_empty()
                    && let Some(p) = self.graph.picker_mut()
                {
                    p.insert_text(t);
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            _ => InspectorAction::Consumed,
        }
    }

    /// Handles direct `GRAPH` tab editing shortcuts while no text box is focused
    /// (`Tab` / `Shift+A` add node, `Ctrl+A` select all, `Ctrl+D` duplicate,
    /// `Ctrl+C`/`Ctrl+V` copy/paste, `Delete`/`Backspace` delete selected,
    /// `F` focus selection, `Shift+R` reset layout, `Ctrl+Z`/`Ctrl+Shift+Z`/`Ctrl+Y`
    /// undo/redo, `Esc` cancel active drag/menu/selection).
    pub fn on_graph_shortcut(
        &mut self,
        key_name: &str,
        shift: bool,
        shortcut: bool,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        if !self.open || self.tab != super::InspectorTab::Graph || self.graph_ui.canvas_collapsed {
            return None;
        }
        match key_name {
            "Escape" => {
                let cancelled = self.graph.cancel_wire_drag()
                    | self.graph.cancel_box_select()
                    | self.graph.cancel_wire_cut()
                    | self.graph.close_context_menu();
                if cancelled {
                    let _ = self.graph.take_splice_target();
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                if !self.graph.selected_set().is_empty() || self.graph.selected().is_some() {
                    self.graph.select(None);
                    self.graph_ui.param_scroll = 0;
                    self.graph_ui.kernel_scroll = 0;
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                None
            }
            "Tab" if !shortcut => {
                self.open_graph_picker_at_hover(session);
                Some(InspectorAction::Consumed)
            }
            _ if shift && !shortcut && key_name.eq_ignore_ascii_case("a") => {
                self.open_graph_picker_at_hover(session);
                Some(InspectorAction::Consumed)
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("a") => {
                self.graph.select_all();
                self.bump();
                Some(InspectorAction::Consumed)
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                let out = self.graph.copy_selected(session);
                Some(self.finish_graph_edit(out))
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                let anchor = self.hover_graph_world_pos();
                let out = self.graph.paste_clipboard(session, anchor);
                Some(self.finish_graph_edit(out))
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("d") => {
                let out = self.graph.duplicate_selected(session);
                Some(self.finish_graph_edit(out))
            }
            "Delete" | "Backspace" if !shortcut => {
                if let Some(edge) = self.graph.hovered_edge().cloned() {
                    let out = self
                        .graph
                        .disconnect_input(session, &edge.to_node, &edge.to_port);
                    return Some(self.finish_graph_edit(out));
                }
                if self.graph.selected().is_none() && self.graph.selected_set().is_empty() {
                    return None;
                }
                let out = self.graph.delete_selected(session);
                Some(self.finish_graph_edit(out))
            }
            _ if !shortcut && !shift && key_name.eq_ignore_ascii_case("f") => {
                if self.motion.ticked_by_host {
                    self.graph.glide_focus_selection();
                } else {
                    self.graph.focus_selection();
                }
                self.bump_canvas();
                Some(InspectorAction::Consumed)
            }
            _ if shift && !shortcut && key_name.eq_ignore_ascii_case("r") => {
                self.graph.reset_layout();
                self.bump();
                Some(InspectorAction::Consumed)
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("z") => {
                let out = if shift {
                    self.graph.redo(session)
                } else {
                    self.graph.undo(session)
                };
                Some(self.finish_graph_edit(out))
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("y") => {
                let out = self.graph.redo(session);
                Some(self.finish_graph_edit(out))
            }
            _ => None,
        }
    }

    fn hover_graph_world_pos(&self) -> Option<(f32, f32)> {
        let (bounds, (hx, hy)) = (self.layout.bounds?, self.hover_pos?);
        if !matches!(
            self.layout.hit_test(hx, hy),
            Some(super::HitTarget::GraphCanvas)
        ) {
            return None;
        }
        let lx = hx.saturating_sub(bounds.x);
        let ly = hy.saturating_sub(bounds.y);
        let s = self.layout.scale.max(1);
        Some(self.graph.screen_to_world(lx as f64, ly as f64, s))
    }

    fn open_graph_picker_at_hover(&mut self, session: &Session) {
        if let (Some(bounds), Some((hx, hy))) = (self.layout.bounds, self.hover_pos)
            && matches!(
                self.layout.hit_test(hx, hy),
                Some(super::HitTarget::GraphCanvas)
            )
        {
            let lx = hx.saturating_sub(bounds.x);
            let ly = hy.saturating_sub(bounds.y);
            let s = self.layout.scale.max(1);
            if let Some((cx, cy)) = self.graph.panel_to_canvas(lx, ly) {
                let world_pos = self.graph.screen_to_world(lx as f64, ly as f64, s);
                self.graph.open_picker(session, cx, cy, world_pos, None);
                self.bump();
                return;
            }
        }
        self.graph.open_picker_centered(session);
        self.bump();
    }

    fn handle_search_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        shift: bool,
        session: &Session,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        let mut query_changed = false;
        match key_name {
            "Escape" => {
                self.close_search();
                return InspectorAction::Consumed;
            }
            "Enter" => {
                self.step_search(session, !shift, true);
                return InspectorAction::Consumed;
            }
            "ArrowDown" => {
                self.step_search(session, true, true);
                return InspectorAction::Consumed;
            }
            "ArrowUp" => {
                self.step_search(session, false, true);
                return InspectorAction::Consumed;
            }
            "Backspace" => {
                let before = self.search.query.len();
                backspace_at(&mut self.search.query, &mut self.search.cursor);
                query_changed = self.search.query.len() != before;
            }
            "Delete" => {
                let before = self.search.query.len();
                delete_at(&mut self.search.query, self.search.cursor);
                query_changed = self.search.query.len() != before;
            }
            "ArrowLeft" => {
                self.search.cursor = self.search.cursor.saturating_sub(1);
                self.bump();
            }
            "ArrowRight" => {
                let max = self.search.query.chars().count();
                self.search.cursor = (self.search.cursor + 1).min(max);
                self.bump();
            }
            "Home" => {
                self.search.cursor = 0;
                self.bump();
            }
            "End" => {
                self.search.cursor = self.search.query.chars().count();
                self.bump();
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.search.query.clear();
                self.search.cursor = 0;
                query_changed = true;
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(
                        &mut self.search.query,
                        &mut self.search.cursor,
                        &single_line,
                    );
                    query_changed = true;
                }
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    let before = self.search.query.len();
                    insert_at(&mut self.search.query, &mut self.search.cursor, typed);
                    query_changed = self.search.query.len() != before;
                }
            }
            _ => {}
        }
        if query_changed {
            self.graph_ui.param_popover = None;
            self.search.match_idx = 0;
            self.capsule_ui.tree_scroll = 0;
            self.debug_ui.preview_scroll = 0;
            self.session_ui.cmd_scroll_from_bottom = 0;
            if self.search.query.trim().is_empty() {
                self.graph.set_search_query("");
                self.bump();
            } else {
                self.step_search(session, true, false);
            }
        }
        InspectorAction::Consumed
    }

    fn handle_param_edit_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        let Some(mut edit) = self.graph_ui.param_edit.take() else {
            return InspectorAction::Consumed;
        };
        match key_name {
            "Escape" => {
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let raw = edit.input.trim();
                let cur_parent = match edit.node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &edit.name),
                    None => current_param_value(session, &edit.name),
                };
                let ui_meta = self.lookup_param_ui_meta(session, edit.node.as_deref(), &edit.name);
                let next_val = if let Some(fidx) = edit.record_field {
                    cur_parent.and_then(|parent| {
                        let cur_child = super::helpers::resolve_field_value(&parent, Some(fidx))?;
                        let next_child = match edit.component {
                            Some(comp) => replace_component(&cur_child, comp, raw)?,
                            None => parse_value_like(raw, &cur_child, &edit.name).ok()?,
                        };
                        super::helpers::replace_record_field(&parent, fidx, next_child)
                    })
                } else if edit.node.is_some() {
                    cur_parent.and_then(|cur| match edit.component {
                        Some(comp) => replace_component(&cur, comp, raw),
                        None => {
                            parse_value_like_with_meta(raw, &cur, &edit.name, ui_meta.as_ref()).ok()
                        }
                    })
                } else if let Some(comp) = edit.component {
                    cur_parent.and_then(|cur| replace_component(&cur, comp, raw))
                } else if let Some(cur) = cur_parent.as_ref() {
                    parse_value_like_with_meta(raw, cur, &edit.name, ui_meta.as_ref())
                        .ok()
                        .or_else(|| crate::cmd::parse_param_value(session, &edit.name, raw).ok())
                } else {
                    crate::cmd::parse_param_value(session, &edit.name, raw).ok()
                };
                if let Some(node_id) = edit.node {
                    if let Some(val) = next_val {
                        let out = self
                            .graph
                            .set_node_literal_param(session, &node_id, &edit.name, val);
                        self.finish_graph_edit(out)
                    } else {
                        self.push_console_line(
                            ConsoleLineKind::Err,
                            format!("invalid value `{raw}` for `{node_id}.{}`", edit.name),
                        );
                        self.bump();
                        InspectorAction::Consumed
                    }
                } else if let Some(val) = next_val
                    && session.set_param(&edit.name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged {
                        name: edit.name,
                        value: val,
                    }
                } else {
                    self.push_console_line(
                        ConsoleLineKind::Err,
                        format!("invalid value `{raw}` for param `{}`", edit.name),
                    );
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            "Backspace" => {
                backspace_at(&mut edit.input, &mut edit.cursor);
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut edit.input, edit.cursor);
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                edit.cursor = edit.cursor.saturating_sub(1);
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                edit.cursor = (edit.cursor + 1).min(edit.input.chars().count());
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "Home" => {
                edit.cursor = 0;
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "End" => {
                edit.cursor = edit.input.chars().count();
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                let copied = edit.input.clone();
                self.graph_ui.param_edit = Some(edit);
                InspectorAction::CopyText(copied)
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], "");
                    insert_at(&mut edit.input, &mut edit.cursor, &single_line);
                }
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                edit.input.clear();
                edit.cursor = 0;
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut edit.input, &mut edit.cursor, typed);
                }
                self.graph_ui.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ => {
                self.graph_ui.param_edit = Some(edit);
                InspectorAction::Consumed
            }
        }
    }

    fn handle_capsule_editor_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        shift: bool,
        session: &mut Session,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        if shortcut && key_name.eq_ignore_ascii_case("s") {
            return self.apply_capsule_edits(session);
        }
        let Some(mut ed) = self.capsule_ui.editor.take() else {
            return InspectorAction::Consumed;
        };
        let alt = self.alt_held;
        let action = match key_name {
            "Escape" => {
                if ed.error_msg.is_some() {
                    ed.error_msg = None;
                    ed.error_line = None;
                    ed.error_col = None;
                    ed.warn_discard = false;
                    self.capsule_ui.editor = Some(ed);
                } else if self.search.open {
                    self.capsule_ui.editor = Some(ed);
                    self.close_search();
                    return InspectorAction::Consumed;
                } else if ed.selection_range().is_some() {
                    ed.anchor = None;
                    ed.warn_discard = false;
                    self.capsule_ui.editor = Some(ed);
                } else if ed.is_dirty() && !ed.warn_discard {
                    ed.warn_discard = true;
                    ed.status_warn = true;
                    ed.status_ok =
                        Some("unsaved changes · Ctrl+S apply · Esc again to discard".to_owned());
                    self.capsule_ui.editor = Some(ed);
                } else {
                    self.capsule_ui.drafts.remove(&ed.relative);
                    self.capsule_ui.editor_selecting = false;
                    self.graph_ui.kernel_editing = false;
                    self.graph_ui.kernel_edit_target = None;
                    self.graph_ui.kernel_focus_cache = None;
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            _ if shortcut && shift && key_name.eq_ignore_ascii_case("z") => {
                let _ = ed.redo();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("z") => {
                let _ = ed.undo();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("y") => {
                let _ = ed.redo();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("a") => {
                ed.select_all();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                let txt = ed.copy_selection_or_line();
                self.capsule_ui.editor = Some(ed);
                return InspectorAction::CopyText(txt);
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("x") => {
                let txt = ed.cut_selection_or_line();
                self.capsule_ui.editor = Some(ed);
                self.bump();
                return InspectorAction::CopyText(txt);
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    ed.insert_text(&pasted);
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("d") => {
                ed.duplicate_selection_or_line();
                InspectorAction::Consumed
            }
            _ if shortcut && (key_name == "/" || key_name == "Slash") => {
                ed.toggle_comment();
                InspectorAction::Consumed
            }
            "Enter" => {
                ed.newline();
                InspectorAction::Consumed
            }
            "Tab" => {
                ed.indent_tab(shift);
                InspectorAction::Consumed
            }
            "Space" if !shortcut && !alt => {
                ed.type_text(text.unwrap_or(" "));
                InspectorAction::Consumed
            }
            "Backspace" => {
                ed.backspace(shortcut);
                InspectorAction::Consumed
            }
            "Delete" => {
                ed.delete(shortcut);
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                if shortcut {
                    ed.move_word_left(shift);
                } else {
                    ed.move_left(shift);
                }
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                if shortcut {
                    ed.move_word_right(shift);
                } else {
                    ed.move_right(shift);
                }
                InspectorAction::Consumed
            }
            "ArrowUp" => {
                if alt && !shortcut {
                    ed.move_lines(true);
                } else {
                    ed.move_up(1, shift);
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if alt && !shortcut {
                    ed.move_lines(false);
                } else {
                    ed.move_down(1, shift);
                }
                InspectorAction::Consumed
            }
            "PageUp" => {
                let step = if self.tab == super::InspectorTab::Graph {
                    self.layout.graph_kernel_visible.max(4)
                } else {
                    self.layout.capsule_content_visible.max(4)
                };
                ed.move_up(step, shift);
                InspectorAction::Consumed
            }
            "PageDown" => {
                let step = if self.tab == super::InspectorTab::Graph {
                    self.layout.graph_kernel_visible.max(4)
                } else {
                    self.layout.capsule_content_visible.max(4)
                };
                ed.move_down(step, shift);
                InspectorAction::Consumed
            }
            "Home" => {
                if shortcut {
                    ed.move_doc_start(shift);
                } else {
                    ed.move_home(shift);
                }
                InspectorAction::Consumed
            }
            "End" => {
                if shortcut {
                    ed.move_doc_end(shift);
                } else {
                    ed.move_end(shift);
                }
                InspectorAction::Consumed
            }
            _ if !shortcut && !alt => {
                if let Some(typed) = text {
                    ed.type_text(typed);
                }
                InspectorAction::Consumed
            }
            _ => InspectorAction::Consumed,
        };
        self.capsule_ui.editor = Some(ed);
        self.bump();
        action
    }
}
