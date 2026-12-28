//! Unified Studio action dispatcher, command outcome router, protocol exchange
//! mirror, and decoupled UI-priority frame throttle shared verbatim by Native
//! Rust Player (`entelechy-player`) and WebAssembly / C ABI hosts
//! (`entelechy-ffi`).
//!
//! Every platform-independent behavior (preview selection, `@agent` mention
//! queueing/cancellation, parameter reset toasts, `:inspector` routing,
//! `SESSION` timeline mirroring, gold-flash highlights, and empty-stage card
//! clearing) runs once here. Only true OS/browser boundary operations are
//! returned as [`StudioEffect`].

use std::path::PathBuf;

use entelechy_session::Session;
use entelechy_stage::Play;

use crate::cmd::CommandOutcome;
use crate::host::{StudioHost, active_universe_name};
use crate::inspector::{ConsoleLineKind, InspectorAction, InspectorTab, ProtocolStatus};

/// True platform-boundary side effect emitted by [`StudioHost`] after
/// executing all shared Studio, Session, and Multiverse state transitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StudioEffect {
    /// No platform-side action required beyond normal wake/redraw.
    None,
    /// Studio updated session/UI state; platform should redraw and optionally
    /// flush background audio workers or refresh title/stage badges.
    Redraw {
        /// Stop/flush background audio worker (e.g., universe or graph switch).
        stop_audio: bool,
        /// Refresh window title and Multiverse Stage badge labels.
        refresh_stage: bool,
    },
    /// Write `text` to OS or browser clipboard and surface `toast` on success.
    CopyText {
        /// Plain text to place on the host clipboard.
        text: String,
        /// Confirmation toast shown once copied.
        toast: String,
    },
    /// Open a `.esn`, `.entc`, `.replay`, URL, or folder via OS disk or browser picker.
    OpenPath {
        /// Target path or empty path to trigger the host file picker.
        path: PathBuf,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Fork the active signed PQ capsule into an editable workspace/overlay.
    ForkCapsule {
        /// Optional branch/project name.
        name: Option<String>,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Pack and ML-DSA-65 sign the live world into a `.entc` capsule.
    PackCapsule {
        /// Destination filename/path.
        out: PathBuf,
        /// Author `.pqkey` path or `"auto"` for ephemeral session key.
        key: PathBuf,
        /// Optional human-readable capsule title.
        title: Option<String>,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Start or report the local Creation Protocol / MCP listener or bridge.
    StartServe {
        /// Optional listen address (defaults to `127.0.0.1:7788`).
        addr: Option<String>,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Control an optional resident `--agent` worker process (`status`/`restart`/`stop`).
    AgentControl {
        /// Subcommand string.
        action: String,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Execute a raw single-line JSON Creation Protocol request against the live session.
    RunProtocolJson {
        /// Raw JSON protocol request line.
        line: String,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Toggle (`None`) or explicitly set (`Some(bool)`) OS/browser fullscreen on the Player window.
    SetFullscreen {
        /// Desired fullscreen state (`None` toggles).
        fullscreen: Option<bool>,
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
    /// Close the host application window (or report browser tab boundary).
    Quit {
        /// Whether invoked from the `SESSION` console.
        from_console: bool,
    },
}

/// Extracts a top-level JSON string field (`"key": "value"`) without external crates.
pub fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = line.find(&needle)?;
    let rest = line[idx + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut escaped = false;
    for (i, ch) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            return Some(&rest[..i]);
        }
    }
    None
}

/// Truncates a protocol response summary cleanly to 140 Unicode scalar values.
pub fn summarize_protocol_line(response: &str) -> String {
    if response.chars().count() > 140 {
        let prefix: String = response.chars().take(137).collect();
        format!("{prefix}...")
    } else {
        response.to_owned()
    }
}

impl StudioHost {
    /// Reports a platform effect outcome (`Ok(msg)` / `Err(msg)`) uniformly to
    /// the `SESSION` console (when `from_console`) and command toast bar.
    pub fn report_effect_result(
        &mut self,
        result: Result<String, String>,
        from_console: bool,
        play: &mut Play,
    ) {
        match result {
            Ok(msg) => {
                if from_console {
                    self.inspector.push_console_line(ConsoleLineKind::Ok, &msg);
                }
                self.cmd.show_toast(msg, false);
            }
            Err(err) => {
                if from_console {
                    self.inspector.push_console_line(ConsoleLineKind::Err, &err);
                }
                self.cmd.show_toast(err, true);
            }
        }
        play.wake();
    }

    /// Reports an informational platform message uniformly to the `SESSION`
    /// console (when `from_console`) and command toast bar.
    pub fn report_effect_info(
        &mut self,
        msg: impl Into<String>,
        from_console: bool,
        play: &mut Play,
    ) {
        let msg = msg.into();
        if from_console {
            self.inspector
                .push_console_line(ConsoleLineKind::Info, &msg);
        }
        self.cmd.show_toast(msg, false);
        play.wake();
    }

    /// Cancels active `@agent` mentions in `scope` (`"all"`, named universe, or
    /// the focused universe with global fallback) and refreshes the `SESSION`
    /// timeline and toast uniformly across Native Player and Web Player.
    pub fn cancel_active_agent_work(
        &mut self,
        scope: Option<&str>,
        from_console: bool,
        session: &Session,
        play: &mut Play,
    ) -> StudioEffect {
        let active_u = active_universe_name(session);
        let cancelled = match scope {
            Some(s) if s.eq_ignore_ascii_case("all") => play.cancel_active_mentions(None),
            Some(u) => play.cancel_active_mentions_in_universe(None, Some(u)),
            None => {
                let local = play.cancel_active_mentions_in_universe(None, active_u.as_deref());
                if local.is_empty() {
                    play.cancel_active_mentions(None)
                } else {
                    local
                }
            }
        };
        self.inspector.sync_mentions(play.attention().mentions());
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
        self.report_effect_info(msg, from_console, play);
        StudioEffect::Redraw {
            stop_audio: false,
            refresh_stage: false,
        }
    }

    /// Executes all platform-independent logic for an [`InspectorAction`].
    /// Returns `None` for [`InspectorAction::PassThrough`], or `Some(effect)`
    /// when Studio consumed the event.
    pub fn dispatch_inspector_action(
        &mut self,
        action: InspectorAction,
        session: &mut Session,
        play: &mut Play,
        proto: &ProtocolStatus,
    ) -> Option<StudioEffect> {
        match action {
            InspectorAction::PassThrough => None,
            InspectorAction::Consumed => {
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::SelectPreviewNode(node_opt) => {
                let target = node_opt.and_then(|id| {
                    session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| n.id.to_string() == id))
                        .map(|n| n.id.clone())
                });
                play.set_preview_node(session, target);
                let _ = self.field_scope.sample_if_due(session, play, play.now());
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::ForkCapsule => Some(self.dispatch_command_outcome(
                CommandOutcome::ForkCapsule(None),
                false,
                session,
                play,
                proto,
            )),
            InspectorAction::StartServe(addr) => Some(self.dispatch_command_outcome(
                CommandOutcome::StartServe(addr),
                false,
                session,
                play,
                proto,
            )),
            InspectorAction::CopyAttachCommand(cmd) => Some(StudioEffect::CopyText {
                toast: format!("copied: {cmd}"),
                text: cmd,
            }),
            InspectorAction::CopyText(text) => Some(StudioEffect::CopyText {
                text,
                toast: "copied to clipboard".to_owned(),
            }),
            InspectorAction::ParamChanged { .. } => {
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::ParamsReset(count) => {
                self.cmd
                    .show_toast(format!("reset {count} param(s)"), false);
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::GraphEdited { summary, committed } => {
                self.cmd.show_toast(summary.clone(), false);
                if committed {
                    let active_u = active_universe_name(session);
                    self.inspector.push_protocol_event_in(
                        "compose", "studio", "", true, summary, 0.0, active_u,
                    );
                    self.stage.invalidate_badges();
                    if session.stage_is_active()
                        || session.graph().is_some_and(|g| {
                            g.nodes.len() > 1
                                || g.nodes.first().is_some_and(|n| n.id.0.as_str() != "void")
                        })
                    {
                        play.set_stage_card(None);
                    }
                }
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: committed,
                    refresh_stage: committed,
                })
            }
            InspectorAction::GraphEditRejected(err) => {
                self.cmd.show_toast(err, true);
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::BackdropChanged => {
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::BackdropReset => {
                self.glide_backdrop_reset();
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::ToggleProbe => {
                let on = self.probe.toggle();
                if on && play.pen_active() {
                    play.set_pen_active(false);
                }
                self.cmd.show_toast(
                    if on {
                        "pixel probe: on (hover canvas · click to pin)"
                    } else {
                        "pixel probe: off"
                    },
                    false,
                );
                self.sync_cursor_hint();
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::UnlockProbe => {
                if self.probe.unlock() {
                    self.cmd.show_toast("probe unpinned (live hover)", false);
                }
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::StepFieldScopeSlice(delta) => {
                if self.field_scope.step_volume_slice(delta) {
                    let _ = self.field_scope.sample_if_due(session, play, play.now());
                }
                play.wake();
                Some(StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                })
            }
            InspectorAction::CancelAgent => {
                Some(self.cancel_active_agent_work(None, false, session, play))
            }
            InspectorAction::SubmitCommand(line) => {
                let outcome = self.submit_console_command(&line, session, play);
                Some(self.dispatch_command_outcome(outcome, true, session, play, proto))
            }
        }
    }

    /// Executes all platform-independent logic for a [`CommandOutcome`],
    /// returning only true OS/browser boundary side effects in [`StudioEffect`].
    pub fn dispatch_command_outcome(
        &mut self,
        outcome: CommandOutcome,
        from_console: bool,
        session: &mut Session,
        play: &mut Play,
        proto: &ProtocolStatus,
    ) -> StudioEffect {
        match outcome {
            CommandOutcome::Handled => {
                self.stage.invalidate_badges();
                // Clear resting empty-stage overlay card when a command populates
                // or switches into a real scene or Multiverse stage.
                if session.stage_is_active()
                    || session.graph().is_some_and(|g| {
                        g.nodes.len() > 1
                            || g.nodes.first().is_some_and(|n| n.id.0.as_str() != "void")
                    })
                {
                    play.set_stage_card(None);
                }
                play.wake();
                StudioEffect::Redraw {
                    stop_audio: true,
                    refresh_stage: true,
                }
            }
            CommandOutcome::Inspector(arg) => {
                if let Some(rest) = arg.as_deref().and_then(|s| s.strip_prefix("prove:")) {
                    let target = (rest != "*").then_some(rest);
                    let res = self.inspector.prove_nodes(session, target);
                    self.inspector.open_tab(InspectorTab::Graph);
                    self.report_effect_result(res, from_console, play);
                    return StudioEffect::Redraw {
                        stop_audio: false,
                        refresh_stage: false,
                    };
                }
                if let Some(rest) = arg.as_deref().and_then(|s| s.strip_prefix("opt:")) {
                    let target = (rest != "*").then_some(rest);
                    let res = self.inspector.optimize_node_egraph(session, target);
                    let ok = res.is_ok();
                    if let Ok(ref msg) = res {
                        let active_u = active_universe_name(session);
                        self.inspector.push_protocol_event_in(
                            "egraph",
                            "studio",
                            target.unwrap_or(""),
                            true,
                            msg.clone(),
                            0.0,
                            active_u,
                        );
                    }
                    self.inspector.open_tab(InspectorTab::Graph);
                    self.report_effect_result(res, from_console, play);
                    return StudioEffect::Redraw {
                        stop_audio: ok,
                        refresh_stage: ok,
                    };
                }
                if let Some(rest) = arg.as_deref().and_then(|s| s.strip_prefix("solve:")) {
                    match crate::solve_ui::parse_solve_command(rest) {
                        Ok(crate::solve_ui::SolveCommand::Clear) => {
                            let cleared = self.inspector.clear_solve_snapshot();
                            let msg = if cleared {
                                "solve card cleared"
                            } else {
                                "no active solve card"
                            };
                            self.report_effect_info(msg, from_console, play);
                            return StudioEffect::Redraw {
                                stop_audio: false,
                                refresh_stage: false,
                            };
                        }
                        Ok(crate::solve_ui::SolveCommand::Run(req)) => {
                            let started = entelechy_kernel::clock::now();
                            let ctx = session.last_context();
                            match session.solve_constraints(&ctx, &req) {
                                Ok(out) => {
                                    let elapsed_ms = started
                                        .and_then(|s0| {
                                            entelechy_kernel::clock::now()
                                                .map(|s1| s1.since(s0).as_secs_f32() * 1000.0)
                                        })
                                        .unwrap_or(0.0);
                                    let snap = crate::solve_ui::SolveSnapshot::from_session_result(
                                        &req, &out, elapsed_ms, "studio",
                                    );
                                    let summary = snap.summary_line();
                                    let mutated = req.keep_branches
                                        || !snap.applied_params.is_empty()
                                        || snap.merged_into.is_some();
                                    self.inspector.set_solve_snapshot(snap);
                                    let active_u = active_universe_name(session);
                                    self.inspector.push_protocol_event_in(
                                        "solve",
                                        "studio",
                                        rest,
                                        true,
                                        summary.clone(),
                                        elapsed_ms,
                                        active_u,
                                    );
                                    if mutated {
                                        self.stage.invalidate_badges();
                                    }
                                    self.inspector.open_tab(InspectorTab::Session);
                                    self.report_effect_result(Ok(summary), from_console, play);
                                    return StudioEffect::Redraw {
                                        stop_audio: mutated,
                                        refresh_stage: mutated,
                                    };
                                }
                                Err(err) => {
                                    self.report_effect_result(Err(err), from_console, play);
                                    return StudioEffect::Redraw {
                                        stop_audio: false,
                                        refresh_stage: false,
                                    };
                                }
                            }
                        }
                        Err(err) => {
                            self.report_effect_result(Err(err), from_console, play);
                            return StudioEffect::Redraw {
                                stop_audio: false,
                                refresh_stage: false,
                            };
                        }
                    }
                }
                if arg
                    .as_deref()
                    .is_some_and(|s| s.starts_with("compare:open:"))
                    && session.stage_is_active()
                {
                    let _ = session.universe_stage(entelechy_session::StageConfig {
                        enabled: Some(false),
                        ..Default::default()
                    });
                }
                if arg
                    .as_deref()
                    .is_some_and(|s| s == "probe:on" || s == "probe:toggle")
                    && !self.probe.active
                    && play.pen_active()
                {
                    play.set_pen_active(false);
                }
                self.apply_inspector_command(arg);
                play.wake();
                StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                }
            }
            CommandOutcome::ToggleFullscreen(fullscreen) => StudioEffect::SetFullscreen {
                fullscreen,
                from_console,
            },
            CommandOutcome::AgentMention(mention) => {
                let active_u = active_universe_name(session);
                let stroke_ids = if !mention.explicit_strokes.is_empty() {
                    mention.explicit_strokes
                } else {
                    play.attention()
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(active_u.as_deref()))
                        .map(|s| s.id)
                        .collect()
                };
                play.set_selected_node(self.inspector.selected_graph_node().map(str::to_owned));
                let superseded = play
                    .cancel_active_mentions_in_universe(Some(&mention.target), active_u.as_deref());
                let rec =
                    play.push_human_mention(&mention.target, &mention.text, stroke_ids, active_u);
                self.inspector.sync_mentions(play.attention().mentions());
                if let Some(&prev_id) = superseded.last() {
                    self.cmd.show_toast(
                        format!("interrupted #{prev_id} -> @{} #{}", mention.target, rec.id),
                        false,
                    );
                } else {
                    self.cmd
                        .show_toast(format!("queued @{} #{}", mention.target, rec.id), false);
                }
                if !from_console {
                    self.inspector.open_tab(InspectorTab::Session);
                }
                let online = play.online_agents();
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
                    self.inspector
                        .push_console_line(ConsoleLineKind::Info, hint);
                }
                play.wake();
                StudioEffect::Redraw {
                    stop_audio: false,
                    refresh_stage: false,
                }
            }
            CommandOutcome::CancelAgent(scope) => {
                self.cancel_active_agent_work(scope.as_deref(), from_console, session, play)
            }
            CommandOutcome::OpenPath(path) => StudioEffect::OpenPath { path, from_console },
            CommandOutcome::ForkCapsule(name) => StudioEffect::ForkCapsule { name, from_console },
            CommandOutcome::PackCapsule { out, key, title } => StudioEffect::PackCapsule {
                out,
                key,
                title,
                from_console,
            },
            CommandOutcome::StartServe(addr) => StudioEffect::StartServe { addr, from_console },
            CommandOutcome::AgentControl(action) => StudioEffect::AgentControl {
                action,
                from_console,
            },
            CommandOutcome::ProtocolJson(line) => {
                StudioEffect::RunProtocolJson { line, from_console }
            }
            CommandOutcome::Quit => StudioEffect::Quit { from_console },
        }
    }

    /// Mirrors an incoming or console-issued Creation Protocol / MCP exchange
    /// into Studio's live `SESSION` timeline, `@agent` mention stream, gold
    /// touch highlights, stage badges, and empty-stage card clearing.
    #[allow(clippy::too_many_arguments)]
    pub fn record_protocol_exchange(
        &mut self,
        request_line: &str,
        response_line: &str,
        default_from: &str,
        elapsed_ms: f32,
        from_console: bool,
        session: &Session,
        play: &mut Play,
    ) {
        let op = json_str_field(request_line, "op").unwrap_or("request");
        let ok = !response_line.contains("\"error\"");
        let from = json_str_field(request_line, "agent").unwrap_or(default_from);
        let silent_poll = !from_console
            && op == "attention"
            && ok
            && !request_line.contains("\"reply\"")
            && !request_line.contains("\"progress\"")
            && !request_line.contains("\"mark\"")
            && !request_line.contains("\"intent_status\"");
        let summary = summarize_protocol_line(response_line);
        if !silent_poll {
            let detail = json_str_field(request_line, "name")
                .or_else(|| json_str_field(request_line, "node"))
                .or_else(|| json_str_field(request_line, "kernel"))
                .or_else(|| json_str_field(request_line, "action"))
                .or_else(|| json_str_field(request_line, "output"))
                .unwrap_or("");
            let active_u = active_universe_name(session);
            self.inspector.push_protocol_event_in(
                op,
                from,
                detail,
                ok,
                summary.clone(),
                elapsed_ms,
                active_u,
            );
        }
        if from_console {
            self.inspector.push_console_line(
                if ok {
                    ConsoleLineKind::Ok
                } else {
                    ConsoleLineKind::Err
                },
                &summary,
            );
        } else if default_from == "cmd" {
            self.cmd.show_toast(summary, !ok);
        }
        if ok {
            if matches!(op, "compose" | "publish" | "universe") {
                play.set_stage_card(None);
            }
            if op == "param"
                && let Some(name) = json_str_field(request_line, "name")
            {
                self.inspector.mark_param_touched(name);
            }
            if op == "publish"
                && let Some(kid) = json_str_field(request_line, "kernel")
                    .or_else(|| json_str_field(request_line, "id"))
            {
                self.inspector.mark_kernel_touched(kid);
            }
            if op == "universe" {
                self.stage.invalidate_badges();
            }
            if op == "solve"
                && let Some(snap) = crate::solve_ui::SolveSnapshot::from_protocol_json(
                    request_line,
                    response_line,
                    elapsed_ms,
                    from,
                )
            {
                self.inspector.set_solve_snapshot(snap);
                self.stage.invalidate_badges();
            }
        }
        self.inspector.sync_mentions(play.attention().mentions());
        play.wake();
    }

    /// Unified decoupled UI-priority frame throttle shared by Native Player
    /// and Web Player: skips redundant heavy 3D scene evaluation on UI-only
    /// gesture/occlusion frames while keeping audio and fast 60 FPS scenes
    /// unthrottled.
    #[allow(clippy::too_many_arguments)]
    pub fn should_skip_3d_eval(
        &self,
        now_s: f64,
        suppressed: bool,
        session: &Session,
        play: &Play,
        ui_changed: bool,
        user_changed: bool,
        serving: bool,
        audio_active: bool,
        audio_cushioned: bool,
        full_frame_ms: Option<f32>,
    ) -> bool {
        if !self.is_active(suppressed) {
            return false;
        }
        let since_eval = self
            .last_eval_s()
            .map_or(f64::INFINITY, |t| (now_s - t).max(0.0));
        let max_occluded = !audio_active
            && !play.replaying()
            && !serving
            && self.inspector.is_maximized()
            && matches!(
                self.inspector.active_tab(),
                InspectorTab::Graph | InspectorTab::Capsule
            )
            && since_eval < 0.25;
        let node_count = session.graph().map_or(0, |g| g.nodes.len());
        let gpu_ms = play.stats_snapshot().gpu_ms.unwrap_or(0.0) as f32;
        let heavy_scene = node_count >= 24
            || self.frame_ms().is_some_and(|ms| ms > 16.5)
            || full_frame_ms.is_some_and(|ms| ms > 16.5)
            || gpu_ms > 12.0;
        let gesture_window = if audio_active { 0.032 } else { 0.075 };
        let gesture_ui_priority = heavy_scene
            && audio_cushioned
            && ui_changed
            && self.inspector.is_ui_gesture_active()
            && since_eval < gesture_window;
        let interact_ui_priority = heavy_scene
            && audio_cushioned
            && !audio_active
            && user_changed
            && self.inspector.is_open()
            && !self.inspector.is_param_scrubbing()
            && since_eval < 0.050;
        max_occluded || gesture_ui_priority || interact_ui_priority
    }
}
