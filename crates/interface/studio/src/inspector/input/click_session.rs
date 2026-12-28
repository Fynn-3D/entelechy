//! `DEBUG` and `SESSION` click handlers (preview filter, HDR probe, FieldScope
//! slice stepping, protocol/mention feeds, Multiverse ribbon, Solve Basin Card,
//! and console suggestions).

use std::sync::Arc;

use entelechy_session::Session;

use super::super::{ConsoleLineKind, HitTarget, Inspector, InspectorAction, ProtocolStatus};

impl Inspector {
    pub(super) fn handle_debug_or_session_hit(
        &mut self,
        target: HitTarget,
        session: &mut Session,
        protocol: &ProtocolStatus,
    ) -> InspectorAction {
        match target {
            HitTarget::TogglePreviewFilter => {
                self.debug_ui.preview_images_only = !self.debug_ui.preview_images_only;
                self.debug_ui.preview_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleProbe => InspectorAction::ToggleProbe,
            HitTarget::UnlockProbe => InspectorAction::UnlockProbe,
            HitTarget::CopyProbeHex(hex) => InspectorAction::CopyText(hex),
            HitTarget::CopyProbeVec4(v4) => InspectorAction::CopyText(v4),
            HitTarget::FieldScopeSlice(delta) => InspectorAction::StepFieldScopeSlice(delta),
            HitTarget::SelectPreviewNode(node) => InspectorAction::SelectPreviewNode(node),
            HitTarget::StartServe => InspectorAction::StartServe(None),
            HitTarget::CopyMcp => match protocol.attach_command() {
                Some(cmd) => InspectorAction::CopyAttachCommand(cmd),
                None => InspectorAction::Consumed,
            },
            HitTarget::SelectProtocolEvent(seq) => {
                if self.session_ui.selected_event == Some(seq) {
                    self.session_ui.selected_event = None;
                } else {
                    self.session_ui.selected_event = Some(seq);
                    self.session_ui.selected_mention = None;
                    self.session_ui.detail_scroll = 0;
                    self.session_ui.cmd_catalog_forced = false;
                    self.session_ui.cmd_popup_dismissed = true;
                    self.session_ui.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SelectMention(id) => {
                if self.session_ui.selected_mention == Some(id) {
                    self.session_ui.selected_mention = None;
                } else {
                    self.session_ui.selected_mention = Some(id);
                    self.session_ui.selected_event = None;
                    self.session_ui.detail_scroll = 0;
                    self.session_ui.cmd_catalog_forced = false;
                    self.session_ui.cmd_popup_dismissed = true;
                    self.session_ui.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CopyMention(id) => {
                use entelechy_stage::attention::{MentionRole, MentionStatus};
                if let Some(m) = self
                    .session_ui
                    .mention_cache
                    .iter()
                    .find(|rec| rec.id == id)
                {
                    let text = if m.role == MentionRole::Human
                        && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
                        && let Some(prog) = &m.progress
                    {
                        prog.strip_prefix("working: replying\n")
                            .unwrap_or(prog.as_str())
                            .to_owned()
                    } else {
                        m.text.clone()
                    };
                    InspectorAction::CopyText(text)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::DetailCardArea => InspectorAction::Consumed,
            HitTarget::CopyProtocolEvent(seq) => {
                if let Some(ev) = self
                    .session_ui
                    .protocol_events
                    .iter()
                    .find(|e| e.seq == seq)
                {
                    let msg = if ev.summary.is_empty() {
                        if ev.ok { "ok" } else { "error" }
                    } else {
                        ev.summary.as_str()
                    };
                    let detail = if ev.detail.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", ev.detail)
                    };
                    let sep = if msg.contains('\n') { "\n" } else { ": " };
                    let text = format!(
                        "#{} {}{} ({}, {:.1}ms){sep}{}",
                        ev.seq, ev.op, detail, ev.from, ev.elapsed_ms, msg
                    );
                    InspectorAction::CopyText(text)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::CmdInputBox => {
                self.session_ui.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdHelp => {
                self.session_ui.cmd_focused = true;
                self.submit_cmd_line("help".to_owned())
            }
            HitTarget::CmdClear => {
                self.session_ui.cmd_lines.clear();
                self.session_ui.protocol_events.clear();
                self.session_ui.stream.clear();
                self.session_ui.selected_event = None;
                self.session_ui.selected_mention = None;
                self.session_ui.detail_scroll = 0;
                self.session_ui.cmd_scroll_from_bottom = 0;
                self.session_ui.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleSessionScope => {
                self.session_ui.scope_all = !self.session_ui.scope_all;
                self.session_ui.cmd_scroll_from_bottom = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SessionFocusBranch(branch) => {
                InspectorAction::SubmitCommand(format!("focus {branch}"))
            }
            HitTarget::SessionToggleCompare(pair) => match pair {
                Some((a, b)) => InspectorAction::SubmitCommand(format!("compare {a} {b}")),
                None => InspectorAction::SubmitCommand("compare off".to_owned()),
            },
            HitTarget::SessionSwapCompare => {
                InspectorAction::SubmitCommand("compare swap".to_owned())
            }
            HitTarget::SolveToggleCollapse => {
                self.solve_ui.collapsed = !self.solve_ui.collapsed;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SolveDismiss => {
                self.solve_ui.snapshot = None;
                self.solve_ui.collapsed = false;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SolveApplyCandidate(rank) => {
                if let Some(snap) = self.solve_ui.snapshot.clone() {
                    let cand_vals = snap
                        .candidates
                        .iter()
                        .find(|c| c.rank == rank)
                        .map(|c| c.values.as_slice())
                        .unwrap_or(snap.values.as_slice());
                    match crate::solve_ui::apply_solved_values_to_session(session, cand_vals) {
                        Ok(applied) => {
                            let label = applied.join(", ");
                            if let Some(live) = self.solve_ui.snapshot.as_mut() {
                                Arc::make_mut(live).applied_params = applied;
                            }
                            self.push_console_line(
                                ConsoleLineKind::Ok,
                                format!("solve #{}: applied {label}", rank + 1),
                            );
                            self.bump();
                            InspectorAction::GraphEdited {
                                summary: format!("solve #{}: applied {label}", rank + 1),
                                committed: false,
                            }
                        }
                        Err(_) => {
                            let text = cand_vals
                                .iter()
                                .map(|(k, v)| format!("{k}={}", crate::solve_ui::fmt_scalar(*v)))
                                .collect::<Vec<_>>()
                                .join("  ");
                            if text.is_empty() {
                                InspectorAction::Consumed
                            } else {
                                InspectorAction::CopyText(text)
                            }
                        }
                    }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::SolveCompareBranch(branch) => {
                InspectorAction::SubmitCommand(format!("compare {branch}"))
            }
            HitTarget::StopAgent => {
                self.session_ui.cmd_focused = true;
                self.bump();
                InspectorAction::CancelAgent
            }
            HitTarget::SelectLiveAgent(id) => {
                self.session_ui.selected_mention = Some(id);
                self.session_ui.selected_event = None;
                self.session_ui.detail_scroll = 0;
                self.session_ui.cmd_catalog_forced = false;
                self.session_ui.cmd_popup_dismissed = true;
                self.session_ui.cmd_navigated = false;
                self.session_ui.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdLogArea => {
                self.session_ui.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdSuggestionRow(idx) => {
                self.session_ui.cmd_focused = true;
                if let Some(sug) = self.session_ui.cmd_suggestions.get(idx).cloned() {
                    self.apply_cmd_suggestion(&sug, true)
                } else {
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            other => {
                debug_assert!(false, "unhandled HitTarget in input router: {other:?}");
                InspectorAction::Consumed
            }
        }
    }
}
