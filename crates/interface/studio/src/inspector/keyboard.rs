//! Keyboard navigation, `SESSION` command/JSON autocomplete, history recall,
//! inline numeric parameter editing, and IME text commit handling.

use entelechy_session::Session;

use super::helpers::{
    backspace_at, current_param_value, delete_at, ghost_suffix, insert_at, replace_component,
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
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_popup_dismissed = false;
    }

    pub(super) fn submit_cmd_line(&mut self, raw: String) -> InspectorAction {
        let line = raw.trim().to_owned();
        self.cmd_input.clear();
        self.cmd_cursor = 0;
        self.cmd_history_pos = None;
        self.cmd_catalog_forced = false;
        self.reset_cmd_selection();
        self.bump();
        if line.is_empty() {
            return InspectorAction::Consumed;
        }
        if self.cmd_history.last().map(String::as_str) != Some(line.as_str()) {
            self.cmd_history.push(line.clone());
            if self.cmd_history.len() > MAX_CMD_HISTORY {
                self.cmd_history.remove(0);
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
                self.session_universe.clone()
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
            self.cmd_input = comp.clone();
            self.cmd_cursor = self.cmd_input.chars().count();
            self.cmd_history_pos = None;
            self.cmd_catalog_forced = false;
            self.reset_cmd_selection();
            self.cmd_focused = true;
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

        if shortcut && key_name.eq_ignore_ascii_case("f") {
            self.open_search();
            return InspectorAction::Consumed;
        }

        if self.search_focused {
            return self.handle_search_key(
                key_name,
                text,
                shortcut,
                shift,
                session,
                clipboard_text,
            );
        }

        if self.param_edit.is_some() {
            return self.handle_param_edit_key(key_name, text, shortcut, session);
        }

        match key_name {
            "Escape" => {
                let viewing_live_agent = self.selected_event.is_none()
                    && self.selected_mention.is_some_and(|id| {
                        self.mention_cache.iter().any(|m| {
                            m.id == id
                                && m.role == entelechy_session::play::attention::MentionRole::Human
                                && matches!(
                                    m.status,
                                    entelechy_session::play::attention::MentionStatus::Pending
                                        | entelechy_session::play::attention::MentionStatus::Working
                                )
                        })
                    });
                if self.cmd_popup_visible() {
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                } else if self.cmd_input.is_empty()
                    && self.has_working_agent
                    && (viewing_live_agent
                        || (self.selected_event.is_none() && self.selected_mention.is_none()))
                {
                    self.bump();
                    return InspectorAction::CancelAgent;
                } else if self.selected_event.is_some() || self.selected_mention.is_some() {
                    self.selected_event = None;
                    self.selected_mention = None;
                    self.detail_scroll = 0;
                } else {
                    self.cmd_focused = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                if self.cmd_input.trim().is_empty() {
                    if self.cmd_catalog_forced {
                        let suggestions = cmd_palette.suggest_with_agents(
                            &self.cmd_input,
                            session,
                            &self.cached_online_agents,
                        );
                        let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                        if let Some(sug) = suggestions.get(sel) {
                            return self.apply_cmd_suggestion(sug, true);
                        }
                    }
                    return InspectorAction::Consumed;
                }
                if self.cmd_navigated && self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.cmd_input,
                        session,
                        &self.cached_online_agents,
                    );
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel) {
                        return self.apply_cmd_suggestion(sug, true);
                    }
                }
                let line = self.cmd_input.clone();
                self.submit_cmd_line(line)
            }
            "Tab" => {
                if self.cmd_input.is_empty() && !self.cmd_catalog_forced {
                    self.cmd_catalog_forced = true;
                    self.cmd_popup_dismissed = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = true;
                    self.cmd_suggestions = cmd_palette.suggest_with_agents(
                        &self.cmd_input,
                        session,
                        &self.cached_online_agents,
                    );
                    self.bump();
                    return InspectorAction::Consumed;
                }
                let suggestions = cmd_palette.suggest_with_agents(
                    &self.cmd_input,
                    session,
                    &self.cached_online_agents,
                );
                let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                if let Some(sug) = suggestions.get(sel).or_else(|| suggestions.first()) {
                    return self.apply_cmd_suggestion(sug, false);
                }
                InspectorAction::Consumed
            }
            "Backspace" => {
                backspace_at(&mut self.cmd_input, &mut self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut self.cmd_input, self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                self.cmd_cursor = self.cmd_cursor.saturating_sub(1);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                let len = self.cmd_input.chars().count();
                if self.cmd_cursor == len && self.cmd_popup_visible() && !self.cmd_input.is_empty()
                {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.cmd_input,
                        session,
                        &self.cached_online_agents,
                    );
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel)
                        && let Some(comp) = &sug.completion
                        && ghost_suffix(&self.cmd_input, comp).is_some()
                    {
                        return self.apply_cmd_suggestion(sug, false);
                    }
                }
                self.cmd_cursor = (self.cmd_cursor + 1).min(len);
                self.bump();
                InspectorAction::Consumed
            }
            "Home" => {
                self.cmd_cursor = 0;
                self.bump();
                InspectorAction::Consumed
            }
            "End" => {
                self.cmd_cursor = self.cmd_input.chars().count();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowUp" => {
                if self.cmd_popup_visible() && self.cmd_history_pos.is_none() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.cmd_input,
                        session,
                        &self.cached_online_agents,
                    );
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected > 0 {
                            self.cmd_selected -= 1;
                            if self.cmd_selected < self.cmd_suggest_scroll {
                                self.cmd_suggest_scroll = self.cmd_selected;
                            }
                        } else {
                            self.cmd_selected = suggestions.len() - 1;
                            self.cmd_suggest_scroll = self.cmd_selected.saturating_sub(vis - 1);
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                }
                if !self.cmd_history.is_empty() {
                    let next = match self.cmd_history_pos {
                        None => self.cmd_history.len() - 1,
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.cmd_history_pos = Some(next);
                    self.cmd_input = self.cmd_history[next].clone();
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_catalog_forced = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.cmd_popup_dismissed = true;
                    self.bump();
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(pos) = self.cmd_history_pos {
                    if pos + 1 < self.cmd_history.len() {
                        let next = pos + 1;
                        self.cmd_history_pos = Some(next);
                        self.cmd_input = self.cmd_history[next].clone();
                        self.cmd_popup_dismissed = true;
                    } else {
                        self.cmd_history_pos = None;
                        self.cmd_input.clear();
                        self.cmd_popup_dismissed = false;
                    }
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.bump();
                    return InspectorAction::Consumed;
                }
                if self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest_with_agents(
                        &self.cmd_input,
                        session,
                        &self.cached_online_agents,
                    );
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected + 1 < suggestions.len() {
                            self.cmd_selected += 1;
                            if self.cmd_selected >= self.cmd_suggest_scroll + vis {
                                self.cmd_suggest_scroll = self.cmd_selected + 1 - vis;
                            }
                        } else {
                            self.cmd_selected = 0;
                            self.cmd_suggest_scroll = 0;
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                if self.has_working_agent {
                    self.bump();
                    return InspectorAction::CancelAgent;
                }
                if !self.cmd_input.is_empty() {
                    self.cmd_input.clear();
                    self.cmd_cursor = 0;
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.cmd_input.clear();
                self.cmd_cursor = 0;
                self.cmd_history_pos = None;
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, &single_line);
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, typed);
                    self.cmd_history_pos = None;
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
        if self.open && self.search_focused {
            insert_at(&mut self.search_query, &mut self.search_cursor, text);
            self.search_match_idx = 0;
            self.debug_preview_scroll = 0;
            self.cmd_scroll_from_bottom = 0;
            self.bump();
            return true;
        }
        if let Some(edit) = &mut self.param_edit {
            insert_at(&mut edit.input, &mut edit.cursor, text);
            self.bump();
            return true;
        }
        if self.open && self.cmd_focused {
            insert_at(&mut self.cmd_input, &mut self.cmd_cursor, text);
            self.cmd_history_pos = None;
            self.reset_cmd_selection();
            self.bump();
            return true;
        }
        false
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
                let before = self.search_query.len();
                backspace_at(&mut self.search_query, &mut self.search_cursor);
                query_changed = self.search_query.len() != before;
            }
            "Delete" => {
                let before = self.search_query.len();
                delete_at(&mut self.search_query, self.search_cursor);
                query_changed = self.search_query.len() != before;
            }
            "ArrowLeft" => {
                self.search_cursor = self.search_cursor.saturating_sub(1);
                self.bump();
            }
            "ArrowRight" => {
                let max = self.search_query.chars().count();
                self.search_cursor = (self.search_cursor + 1).min(max);
                self.bump();
            }
            "Home" => {
                self.search_cursor = 0;
                self.bump();
            }
            "End" => {
                self.search_cursor = self.search_query.chars().count();
                self.bump();
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.search_query.clear();
                self.search_cursor = 0;
                query_changed = true;
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(
                        &mut self.search_query,
                        &mut self.search_cursor,
                        &single_line,
                    );
                    query_changed = true;
                }
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    let before = self.search_query.len();
                    insert_at(&mut self.search_query, &mut self.search_cursor, typed);
                    query_changed = self.search_query.len() != before;
                }
            }
            _ => {}
        }
        if query_changed {
            self.search_match_idx = 0;
            self.capsule_tree_scroll = 0;
            self.debug_preview_scroll = 0;
            self.cmd_scroll_from_bottom = 0;
            if self.search_query.trim().is_empty() {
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
    ) -> InspectorAction {
        let Some(mut edit) = self.param_edit.take() else {
            return InspectorAction::Consumed;
        };
        match key_name {
            "Escape" => {
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let raw = edit.input.trim();
                let next_val = if let Some(comp) = edit.component {
                    current_param_value(session, &edit.name)
                        .and_then(|cur| replace_component(&cur, comp, raw))
                } else {
                    crate::cmd::parse_param_value(session, &edit.name, raw).ok()
                };
                if let Some(val) = next_val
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
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut edit.input, edit.cursor);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                edit.cursor = edit.cursor.saturating_sub(1);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                edit.cursor = (edit.cursor + 1).min(edit.input.chars().count());
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("c") => {
                if self.has_working_agent {
                    self.bump();
                    return InspectorAction::CancelAgent;
                }
                if !self.cmd_input.is_empty() {
                    self.cmd_input.clear();
                    self.cmd_cursor = 0;
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                edit.input.clear();
                edit.cursor = 0;
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut edit.input, &mut edit.cursor, typed);
                }
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ => {
                self.param_edit = Some(edit);
                InspectorAction::Consumed
            }
        }
    }
}
