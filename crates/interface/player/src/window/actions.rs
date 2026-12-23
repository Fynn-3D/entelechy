//! Command palette outcome execution and Inspector action routing.

use std::time::Instant;

use winit::event_loop::ActiveEventLoop;

use super::{SystemClipboard, WindowHooks, WindowRunner};

impl<H: WindowHooks> WindowRunner<H> {
    fn cancel_active_agent_work(&mut self, scope: Option<&str>, from_console: bool) {
        use crate::inspector::ConsoleLineKind;
        let active_u = self.active_universe_name();
        let cancelled = match scope {
            Some(s) if s.eq_ignore_ascii_case("all") => self.play.cancel_active_mentions(None),
            Some(u) => self.play.cancel_active_mentions_in_universe(None, Some(u)),
            None => {
                let local = self
                    .play
                    .cancel_active_mentions_in_universe(None, active_u.as_deref());
                if local.is_empty() {
                    self.play.cancel_active_mentions(None)
                } else {
                    local
                }
            }
        };
        self.studio
            .inspector
            .sync_mentions(self.play.attention().mentions());
        let msg = if cancelled.is_empty() {
            "no active @agent task to stop".to_owned()
        } else {
            let list = cancelled
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("stopped {list}")
        };
        if from_console {
            self.studio
                .inspector
                .push_console_line(ConsoleLineKind::Info, &msg);
        }
        self.studio.cmd.show_toast(msg, false);
        self.request_ui_redraw();
    }

    pub(super) fn execute_command_outcome(
        &mut self,
        outcome: crate::cmd::CommandOutcome,
        from_console: bool,
        event_loop: &ActiveEventLoop,
    ) {
        use crate::inspector::ConsoleLineKind;
        match outcome {
            crate::cmd::CommandOutcome::Handled => {
                self.stop_sound_worker();
                self.stage_badge_tick = None;
                self.update_title();
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::OpenPath(path) => {
                let view = self.view();
                if self
                    .hooks
                    .open_path(path, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            crate::cmd::CommandOutcome::ForkCapsule(name) => {
                let view = self.view();
                if self
                    .hooks
                    .fork_capsule(name, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            crate::cmd::CommandOutcome::PackCapsule { out, key, title } => {
                match self
                    .hooks
                    .pack_capsule(out, key, title, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.studio.cmd.show_toast(msg, false);
                        self.say();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.studio.cmd.show_toast(err, true);
                        self.say();
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::StartServe(addr) => {
                match self
                    .hooks
                    .start_serve(addr, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.studio.cmd.show_toast(msg, false);
                        self.update_title();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.studio.cmd.show_toast(err, true);
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::AgentMention(mention) => {
                let active_u = self.active_universe_name();
                let stroke_ids = if !mention.explicit_strokes.is_empty() {
                    mention.explicit_strokes
                } else {
                    self.play
                        .attention()
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(active_u.as_deref()))
                        .map(|s| s.id)
                        .collect()
                };
                self.play.set_selected_node(
                    self.studio
                        .inspector
                        .selected_graph_node()
                        .map(str::to_owned),
                );
                let superseded = self
                    .play
                    .cancel_active_mentions_in_universe(Some(&mention.target), active_u.as_deref());
                let rec = self.play.push_human_mention(
                    &mention.target,
                    &mention.text,
                    stroke_ids,
                    active_u,
                );
                self.studio
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                if let Some(&prev_id) = superseded.last() {
                    self.studio.cmd.show_toast(
                        format!("interrupted #{prev_id} -> @{} #{}", mention.target, rec.id),
                        false,
                    );
                }
                if !from_console {
                    self.studio
                        .inspector
                        .open_tab(crate::inspector::InspectorTab::Session);
                }
                let proto = self.hooks.protocol_status();
                let online = self.play.online_agents();
                if online.is_empty() && !proto.agent_running {
                    let hint = if proto.serving {
                        format!(
                            "queued #{} · click [copy mcp] or attach any AI partner to reply",
                            rec.id
                        )
                    } else {
                        format!(
                            "queued #{} · click [serve :7788] or start with --agent <cmd>",
                            rec.id
                        )
                    };
                    self.studio
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, hint);
                }
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::AgentControl(action) => {
                match self
                    .hooks
                    .agent_control(&action, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.studio.cmd.show_toast(msg, false);
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.studio.cmd.show_toast(err, true);
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::CancelAgent(scope) => {
                self.cancel_active_agent_work(scope.as_deref(), from_console);
            }
            crate::cmd::CommandOutcome::Inspector(arg) => {
                if let Some(raw) = arg {
                    if let Some(rel) = raw.strip_prefix("cap:") {
                        self.studio.inspector.open_capsule_item(rel);
                    } else if raw.eq_ignore_ascii_case("fit") {
                        self.studio
                            .inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.studio.inspector.fit_graph();
                    } else if raw.eq_ignore_ascii_case("labels")
                        || raw.eq_ignore_ascii_case("label")
                        || raw.eq_ignore_ascii_case("lbl")
                    {
                        self.studio
                            .inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        let on = self.studio.inspector.toggle_graph_labels();
                        self.studio.cmd.show_toast(
                            if on {
                                "node labels: shown"
                            } else {
                                "node labels: hidden (hover still shows)"
                            },
                            false,
                        );
                    } else if raw.eq_ignore_ascii_case("kernel") || raw.eq_ignore_ascii_case("law")
                    {
                        self.studio
                            .inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.studio
                            .inspector
                            .set_graph_pane_mode(crate::inspector::GraphPaneMode::Kernel);
                    } else if raw.eq_ignore_ascii_case("toggle-params") {
                        self.studio
                            .inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.studio.inspector.toggle_graph_params();
                    } else if raw.eq_ignore_ascii_case("max")
                        || raw.eq_ignore_ascii_case("maximize")
                        || raw.eq_ignore_ascii_case("full")
                    {
                        self.studio.inspector.toggle_maximize();
                    } else if raw.eq_ignore_ascii_case("theme") || raw.eq_ignore_ascii_case("skin")
                    {
                        let next = self.studio.inspector.cycle_theme();
                        self.studio
                            .cmd
                            .show_toast(format!("theme: {}", next.label()), false);
                    } else if let Some(theme) = crate::theme::InspectorTheme::parse(&raw) {
                        self.studio.inspector.set_theme(theme);
                        self.studio
                            .cmd
                            .show_toast(format!("theme: {}", theme.label()), false);
                    } else if let Some(mode) = crate::graph_canvas::GraphLayoutMode::parse(&raw) {
                        self.studio.inspector.set_graph_mode(mode);
                    } else if let Some(dock) = crate::inspector::InspectorDock::parse(&raw) {
                        self.studio.inspector.set_dock(dock);
                    } else if let Some(parsed) = crate::inspector::InspectorTab::parse(&raw) {
                        self.studio.inspector.open_tab(parsed);
                    } else {
                        self.studio.inspector.toggle();
                    }
                } else {
                    self.studio.inspector.toggle();
                }
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::ProtocolJson(line) => {
                let view = self.view();
                let displayed = self.last_output;
                let started = Instant::now();
                match self.hooks.run_protocol_json(
                    &line,
                    &mut self.session,
                    &mut self.play,
                    view,
                    displayed,
                ) {
                    Ok((op, ok, summary)) => {
                        let ms = started.elapsed().as_secs_f32() * 1000.0;
                        self.studio
                            .inspector
                            .push_protocol_event(&op, "cmd", "", ok, &summary, ms);
                        if from_console {
                            self.studio.inspector.push_console_line(
                                if ok {
                                    ConsoleLineKind::Ok
                                } else {
                                    ConsoleLineKind::Err
                                },
                                &summary,
                            );
                        } else {
                            self.studio.cmd.show_toast(summary, !ok);
                        }
                        self.stop_sound_worker();
                        self.update_title();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.studio
                                .inspector
                                .push_console_line(ConsoleLineKind::Err, &err);
                        } else {
                            self.studio.cmd.show_toast(err, true);
                        }
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::Quit => {
                let _ = self.confirm();
                event_loop.exit();
            }
        }
    }

    pub(super) fn handle_inspector_action(
        &mut self,
        action: crate::inspector::InspectorAction,
        event_loop: &ActiveEventLoop,
    ) -> bool {
        use crate::inspector::{ConsoleLineKind, InspectorAction};
        use entelechy_session::Clipboard;
        match action {
            InspectorAction::PassThrough => false,
            InspectorAction::Consumed => {
                self.request_ui_redraw();
                true
            }
            InspectorAction::SelectPreviewNode(node_opt) => {
                let target = node_opt.and_then(|id| {
                    self.session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| n.id.to_string() == id))
                        .map(|n| n.id.clone())
                });
                self.play.set_preview_node(&mut self.session, target);
                self.say();
                self.request_ui_redraw();
                true
            }
            InspectorAction::ForkCapsule => {
                self.execute_command_outcome(
                    crate::cmd::CommandOutcome::ForkCapsule(None),
                    false,
                    event_loop,
                );
                true
            }
            InspectorAction::StartServe(addr) => {
                self.execute_command_outcome(
                    crate::cmd::CommandOutcome::StartServe(addr),
                    false,
                    event_loop,
                );
                true
            }
            InspectorAction::CopyAttachCommand(cmd) => {
                let mut clip = SystemClipboard;
                match clip.put(&cmd) {
                    Ok(()) => {
                        self.studio.cmd.show_toast(format!("copied: {cmd}"), false);
                    }
                    Err(err) => {
                        self.studio.cmd.show_toast(err, true);
                    }
                }
                self.request_ui_redraw();
                true
            }
            InspectorAction::CopyText(text) => {
                let mut clip = SystemClipboard;
                match clip.put(&text) {
                    Ok(()) => {
                        self.studio.cmd.show_toast("copied to clipboard", false);
                    }
                    Err(err) => {
                        self.studio.cmd.show_toast(err, true);
                    }
                }
                self.request_ui_redraw();
                true
            }
            InspectorAction::ParamChanged { .. } => {
                self.request_ui_redraw();
                true
            }
            InspectorAction::ParamsReset(count) => {
                self.studio
                    .cmd
                    .show_toast(format!("reset {count} param(s)"), false);
                self.request_ui_redraw();
                true
            }
            InspectorAction::CancelAgent => {
                self.cancel_active_agent_work(None, false);
                true
            }
            InspectorAction::SubmitCommand(line) => {
                let global_cmd = crate::inspector::is_global_console_command(&line);
                let cmd_universe = if global_cmd {
                    None
                } else {
                    self.active_universe_name()
                };
                let exec =
                    self.studio
                        .cmd
                        .execute_for_console(&line, &mut self.session, &mut self.play);
                for (text, is_err) in exec.lines {
                    self.studio.inspector.push_console_line_in(
                        if is_err {
                            ConsoleLineKind::Err
                        } else {
                            ConsoleLineKind::Info
                        },
                        text,
                        cmd_universe.clone(),
                    );
                }
                self.execute_command_outcome(exec.outcome, true, event_loop);
                true
            }
        }
    }
}
