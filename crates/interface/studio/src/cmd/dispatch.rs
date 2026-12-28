//! Command line parsing, console execution, and top-level verb dispatch.

use std::path::PathBuf;

use entelechy_session::{Session, StageBackground, StageConfig};
use entelechy_stage::Play;

use super::tools::tokenize;
use super::{
    COMMANDS, CommandOutcome, CommandPalette, ConsoleExecution, MAX_HISTORY, PaletteRow,
    parse_agent_mention,
};

impl CommandPalette {
    /// Executes the current input (or selected quick-action when input is empty).
    pub fn submit(&mut self, session: &mut Session, play: &mut Play) -> CommandOutcome {
        let trimmed = self.input.trim().to_owned();
        if trimmed.is_empty() {
            if self.output_rows.is_some() {
                self.close();
                return CommandOutcome::Handled;
            }
            let rows = self.suggestions(session);
            if let Some(row) = rows.get(self.selected) {
                if let Some(exec) = &row.quick_exec {
                    return self.execute_line(exec.clone(), session, play);
                }
                if let Some(comp) = &row.completion {
                    self.input = comp.clone();
                    self.cursor = self.input.chars().count();
                    self.selected = 0;
                    self.scroll = 0;
                    self.bump();
                    return CommandOutcome::Handled;
                }
            }
            self.close();
            return CommandOutcome::Handled;
        }
        self.execute_line(trimmed, session, play)
    }

    /// Parses and executes a single command string against `session` and `play`.
    pub fn execute_line(
        &mut self,
        raw: String,
        session: &mut Session,
        play: &mut Play,
    ) -> CommandOutcome {
        let trimmed = raw.trim();
        if let Some(mention) = parse_agent_mention(trimmed) {
            if mention.text.is_empty() {
                self.feedback = Some((
                    "usage: @agent <message> (or @<name> <message>)".to_owned(),
                    false,
                ));
                self.bump();
                return CommandOutcome::Handled;
            }
            self.open = false;
            self.input.clear();
            self.cursor = 0;
            self.output_rows = None;
            self.feedback = None;
            self.bump();
            return CommandOutcome::AgentMention(mention);
        }
        if trimmed.starts_with('{') {
            self.open = false;
            self.input.clear();
            self.cursor = 0;
            self.output_rows = None;
            self.feedback = None;
            self.bump();
            return CommandOutcome::ProtocolJson(trimmed.to_owned());
        }
        let trimmed = trimmed.trim_start_matches(':').trim();
        if trimmed.is_empty() {
            self.close();
            return CommandOutcome::Handled;
        }
        if self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_owned());
            if self.history.len() > MAX_HISTORY {
                self.history.remove(0);
            }
        }
        self.history_pos = None;

        let tokens = tokenize(trimmed);
        let Some(cmd_raw) = tokens.first() else {
            self.close();
            return CommandOutcome::Handled;
        };
        let cmd = cmd_raw.to_ascii_lowercase();
        let args = &tokens[1..];
        let raw_args = trimmed[cmd_raw.len()..].trim();

        match self.dispatch(&cmd, args, raw_args, session, play) {
            Ok(DispatchResult::Done(msg)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.show_toast(msg, false);
                CommandOutcome::Handled
            }
            Ok(DispatchResult::Inspect { banner, rows }) => {
                self.input.clear();
                self.cursor = 0;
                self.selected = 0;
                self.scroll = 0;
                self.feedback = Some((banner, false));
                self.output_rows = Some(rows);
                self.bump();
                CommandOutcome::Handled
            }
            Ok(DispatchResult::OpenPath(path)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::OpenPath(path)
            }
            Ok(DispatchResult::ForkCapsule(name)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::ForkCapsule(name)
            }
            Ok(DispatchResult::PackCapsule { out, key, title }) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::PackCapsule { out, key, title }
            }
            Ok(DispatchResult::StartServe(addr)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::StartServe(addr)
            }
            Ok(DispatchResult::AgentControl(action)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::AgentControl(action)
            }
            Ok(DispatchResult::CancelAgent(scope)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::CancelAgent(scope)
            }
            Ok(DispatchResult::Inspector(tab)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::Inspector(tab)
            }
            Ok(DispatchResult::ToggleFullscreen(state)) => {
                self.open = false;
                self.input.clear();
                self.cursor = 0;
                self.output_rows = None;
                self.feedback = None;
                self.bump();
                CommandOutcome::ToggleFullscreen(state)
            }
            Ok(DispatchResult::Quit) => {
                self.open = false;
                self.bump();
                CommandOutcome::Quit
            }
            Err(err) => {
                self.feedback = Some((err, true));
                self.output_rows = None;
                self.bump();
                CommandOutcome::Handled
            }
        }
    }

    /// Executes a command line for the persistent Inspector `CMD` console without
    /// opening or closing the `F1` floating command palette.
    pub fn execute_for_console(
        &mut self,
        raw: &str,
        session: &mut Session,
        play: &mut Play,
    ) -> ConsoleExecution {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::Handled,
            };
        }
        if let Some(mention) = parse_agent_mention(trimmed) {
            if mention.text.is_empty() {
                return ConsoleExecution {
                    lines: vec![(
                        "usage: @agent <message> (or @<online_agent> <message>; draw F4 pen strokes to attach context)".to_owned(),
                        false,
                    )],
                    outcome: CommandOutcome::Handled,
                };
            }
            return ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::AgentMention(mention),
            };
        }
        if trimmed.starts_with('{') {
            return ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::ProtocolJson(trimmed.to_owned()),
            };
        }
        let clean = trimmed.trim_start_matches(':').trim();
        if clean.is_empty() {
            return ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::Handled,
            };
        }
        let tokens = tokenize(clean);
        let Some(cmd_raw) = tokens.first() else {
            return ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::Handled,
            };
        };
        let cmd = cmd_raw.to_ascii_lowercase();
        let args = &tokens[1..];
        let raw_args = clean[cmd_raw.len()..].trim();
        match self.dispatch(&cmd, args, raw_args, session, play) {
            Ok(DispatchResult::Done(msg)) => ConsoleExecution {
                lines: vec![(msg, false)],
                outcome: CommandOutcome::Handled,
            },
            Ok(DispatchResult::Inspect { banner, rows }) => {
                let mut lines = Vec::with_capacity(rows.len() + 1);
                lines.push((banner, false));
                for row in rows {
                    let line = if row.detail.is_empty() {
                        format!("  {}", row.primary)
                    } else {
                        format!("  {} · {}", row.primary, row.detail)
                    };
                    lines.push((line, false));
                }
                ConsoleExecution {
                    lines,
                    outcome: CommandOutcome::Handled,
                }
            }
            Ok(DispatchResult::OpenPath(path)) => ConsoleExecution {
                lines: vec![(format!("opening {}...", path.display()), false)],
                outcome: CommandOutcome::OpenPath(path),
            },
            Ok(DispatchResult::ForkCapsule(name)) => ConsoleExecution {
                lines: vec![("forking capsule into live overlay...".into(), false)],
                outcome: CommandOutcome::ForkCapsule(name),
            },
            Ok(DispatchResult::PackCapsule { out, key, title }) => ConsoleExecution {
                lines: vec![(format!("signing capsule -> {}...", out.display()), false)],
                outcome: CommandOutcome::PackCapsule { out, key, title },
            },
            Ok(DispatchResult::StartServe(addr)) => ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::StartServe(addr),
            },
            Ok(DispatchResult::AgentControl(action)) => ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::AgentControl(action),
            },
            Ok(DispatchResult::CancelAgent(scope)) => ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::CancelAgent(scope),
            },
            Ok(DispatchResult::Inspector(tab)) => ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::Inspector(tab),
            },
            Ok(DispatchResult::ToggleFullscreen(state)) => ConsoleExecution {
                lines: Vec::new(),
                outcome: CommandOutcome::ToggleFullscreen(state),
            },
            Ok(DispatchResult::Quit) => ConsoleExecution {
                lines: vec![("closing player...".into(), false)],
                outcome: CommandOutcome::Quit,
            },
            Err(err) => ConsoleExecution {
                lines: vec![(err, true)],
                outcome: CommandOutcome::Handled,
            },
        }
    }

    fn dispatch(
        &mut self,
        cmd: &str,
        args: &[String],
        raw_args: &str,
        session: &mut Session,
        play: &mut Play,
    ) -> Result<DispatchResult, String> {
        // Direct branch jump: typing an existing branch name alone focuses it.
        if args.is_empty()
            && !COMMANDS.iter().any(|s| s.name == cmd)
            && !matches!(
                cmd,
                "q" | "co"
                    | "rm"
                    | "zoom"
                    | "f2"
                    | "hold"
                    | "f3"
                    | "f4"
                    | "status"
                    | "memory"
                    | "pagesize"
                    | "play"
                    | "cancel"
                    | "fs"
                    | "?"
            )
            && let Ok(st) = session.universe_status()
            && st.branches.contains_key(cmd)
        {
            return self.cmd_focus(&[cmd.to_owned()], session);
        }

        match cmd {
            "ls" | "status" => self.cmd_ls(args, session),
            "tree" => self.cmd_tree(session),
            "focus" => self.cmd_focus(args, session),
            "fork" => self.cmd_fork(args, session),
            "spawn" => self.cmd_spawn(args, session),
            "stage" => self.cmd_stage(args, session),
            "page" => self.cmd_page(args, session),
            "layout" | "pagesize" => self.cmd_layout(args, session),
            "grid" | "zoom" | "f2" => {
                let st = session.stage_toggle_enabled();
                let mode = if st.active {
                    format!(
                        "grid {}x{} · p{}/{}",
                        st.cols,
                        st.rows,
                        st.page + 1,
                        st.total_pages
                    )
                } else {
                    format!(
                        "fullscreen · {}",
                        st.focused_branch.as_deref().unwrap_or("main")
                    )
                };
                Ok(DispatchResult::Done(mode))
            }
            "live" => {
                let _ = session.universe_stage(StageConfig {
                    background: Some(StageBackground::Live),
                    ..StageConfig::default()
                })?;
                Ok(DispatchResult::Done("background tiles: live".into()))
            }
            "frozen" | "hold" => {
                let _ = session.universe_stage(StageConfig {
                    background: Some(StageBackground::Frozen),
                    ..StageConfig::default()
                })?;
                Ok(DispatchResult::Done(
                    "background tiles: frozen (hold)".into(),
                ))
            }
            "f3" => {
                let st = session.stage_toggle_background();
                Ok(DispatchResult::Done(format!(
                    "background tiles: {}",
                    st.background.as_str()
                )))
            }
            "sleep" => self.cmd_sleep(args, session),
            "step" => self.cmd_step(args, session),
            "diff" => self.cmd_diff(args, session),
            "merge" => self.cmd_merge(args, session),
            "adopt" => self.cmd_adopt(args, session),
            "checkout" | "co" => self.cmd_checkout(args, session),
            "commit" => {
                let label = (!args.is_empty()).then(|| args.join(" "));
                let sum = session.universe_commit(label)?;
                Ok(DispatchResult::Done(format!(
                    "committed {} ({}) · f{}",
                    sum.id,
                    sum.world_hash.short(),
                    sum.frame
                )))
            }
            "drop" | "rm" => self.cmd_drop(args, session, play),
            "save" => self.cmd_save(args, session),
            "param" => self.cmd_param(args, session),
            "data" => self.cmd_data(args, session),
            "bake" => self.cmd_bake(args, session),
            "lock" => self.cmd_lock(args, session),
            "mem" | "memory" => self.cmd_mem(session),
            "open" => {
                let path = args.join(" ");
                let trimmed = path.trim();
                Ok(DispatchResult::OpenPath(if trimmed.is_empty() {
                    PathBuf::new()
                } else {
                    PathBuf::from(trimmed)
                }))
            }
            "trust" | "pq" => self.cmd_trust(session),
            "capsule" => self.cmd_capsule(args, session),
            "pause" => {
                let next = !play.paused();
                play.pause(next);
                Ok(DispatchResult::Done(if next {
                    "clock paused".into()
                } else {
                    "clock running".into()
                }))
            }
            "play" => {
                play.pause(false);
                Ok(DispatchResult::Done("clock running".into()))
            }
            "reset" => {
                session.reset_state();
                Ok(DispatchResult::Done("state reset".into()))
            }
            "hud" | "debug" | "f10" => Ok(DispatchResult::Inspector(Some("debug".into()))),
            "pen" | "f4" => self.cmd_pen(args, session, play),
            "serve" | "listen" | "mcp" => {
                let addr = args.first().map(|raw| {
                    let s = raw.trim();
                    if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
                        format!("127.0.0.1:{s}")
                    } else {
                        s.to_owned()
                    }
                });
                Ok(DispatchResult::StartServe(addr))
            }
            "agent" => {
                let sub = args
                    .first()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "status".to_owned());
                if !matches!(sub.as_str(), "status" | "restart" | "stop") {
                    return Err(format!(
                        "`agent` takes `status`, `restart`, or `stop`, not `{sub}`"
                    ));
                }
                Ok(DispatchResult::AgentControl(sub))
            }
            "stop" | "cancel" => {
                let scope = args
                    .first()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty());
                Ok(DispatchResult::CancelAgent(scope))
            }
            "inspector" | "studio" | "dock" | "f12" => {
                let target = args.first().map(|s| s.to_ascii_lowercase());
                Ok(DispatchResult::Inspector(target))
            }
            "fullscreen" | "fs" => {
                let state = match args.first().map(|s| s.trim().to_ascii_lowercase()) {
                    None => None,
                    Some(ref s) if matches!(s.as_str(), "toggle") => None,
                    Some(ref s) if matches!(s.as_str(), "on" | "1" | "true" | "enter") => {
                        Some(true)
                    }
                    Some(ref s)
                        if matches!(
                            s.as_str(),
                            "off" | "0" | "false" | "exit" | "window" | "windowed"
                        ) =>
                    {
                        Some(false)
                    }
                    Some(other) => {
                        return Err(format!(
                            "`fullscreen` takes `on`, `off`, or no argument, not `{other}`"
                        ));
                    }
                };
                Ok(DispatchResult::ToggleFullscreen(state))
            }
            "docs" | "files" | "space" => {
                let target = args
                    .first()
                    .map(|p| format!("cap:{p}"))
                    .or_else(|| Some("capsule".to_owned()));
                Ok(DispatchResult::Inspector(target))
            }
            "theme" | "skin" => {
                let target = args
                    .first()
                    .map(|s| s.to_ascii_lowercase())
                    .or_else(|| Some("theme".to_owned()));
                Ok(DispatchResult::Inspector(target))
            }
            "opacity" | "alpha" => {
                let target = match args.first() {
                    None => Some("opacity:reset".to_owned()),
                    Some(raw) => {
                        let clean = raw.trim().trim_end_matches('%');
                        let parsed: f32 = clean.parse().map_err(|_| {
                            format!(
                                "`opacity` takes a number in 0..=100 (or 0.0..=1.0), not `{raw}`"
                            )
                        })?;
                        let frac = if parsed > 1.0 { parsed / 100.0 } else { parsed };
                        if !(0.0..=1.0).contains(&frac) {
                            return Err(format!(
                                "`opacity` must be in 0..=100 (or 0.0..=1.0), got `{raw}`"
                            ));
                        }
                        Some(format!("opacity:{:.3}", frac.clamp(0.0, 1.0)))
                    }
                };
                Ok(DispatchResult::Inspector(target))
            }
            "backdrop" | "bg" => {
                let target = match args.first() {
                    None => Some("backdrop:fit".to_owned()),
                    Some(raw) => {
                        let lower = raw.trim().to_ascii_lowercase();
                        if matches!(lower.as_str(), "fit" | "reset" | "home") {
                            Some("backdrop:fit".to_owned())
                        } else if matches!(lower.as_str(), "1:1" | "native" | "pixel") {
                            Some("backdrop:1:1".to_owned())
                        } else {
                            let is_pct = lower.ends_with('%');
                            let clean = lower.trim_end_matches('%');
                            let parsed: f32 = clean.parse().map_err(|_| {
                                format!(
                                    "`backdrop` takes `fit`, `1:1`, or a zoom percentage like `200%`, not `{raw}`"
                                )
                            })?;
                            let zoom = if is_pct || parsed > 16.0 {
                                parsed / 100.0
                            } else {
                                parsed
                            };
                            if !(0.10..=16.0).contains(&zoom) {
                                return Err(format!(
                                    "`backdrop` zoom must be between 10% and 1600%, got `{raw}`"
                                ));
                            }
                            Some(format!("backdrop:{zoom:.4}"))
                        }
                    }
                };
                Ok(DispatchResult::Inspector(target))
            }
            "prove" | "proof" => {
                let target = match args.first() {
                    None => Some("prove:*".to_owned()),
                    Some(node) => Some(format!("prove:{node}")),
                };
                Ok(DispatchResult::Inspector(target))
            }
            "opt" | "egraph" => {
                let target = match args.first() {
                    None => Some("opt:*".to_owned()),
                    Some(node) => Some(format!("opt:{node}")),
                };
                Ok(DispatchResult::Inspector(target))
            }
            "solve" => Ok(DispatchResult::Inspector(Some(format!("solve:{raw_args}")))),
            "compare" | "wipe" | "ab" => {
                let target = match args {
                    [] => {
                        let branches = session.multiverse_branches();
                        let head = session
                            .multiverse_head()
                            .and_then(|(b, ..)| b.map(str::to_owned))
                            .unwrap_or_else(|| "main".to_owned());
                        let other = branches.iter().find(|b| b.as_str() != head.as_str());
                        match other {
                            Some(b) => Some(format!("compare:open:{head}|{b}")),
                            None => Some("compare:off".to_owned()),
                        }
                    }
                    [first] => {
                        let lower = first.trim().to_ascii_lowercase();
                        if matches!(lower.as_str(), "off" | "close" | "stop" | "clear" | "none") {
                            Some("compare:off".to_owned())
                        } else if matches!(lower.as_str(), "swap" | "flip") {
                            Some("compare:swap".to_owned())
                        } else if let Ok(pct) = lower.trim_end_matches('%').parse::<f32>()
                            && (2.0..=98.0).contains(&pct)
                        {
                            Some(format!("compare:split:{:.4}", pct / 100.0))
                        } else {
                            let branches = session.multiverse_branches();
                            if !branches.iter().any(|b| b == first) {
                                return Err(format!(
                                    "unknown Multiverse branch `{first}` (try `:ls` or `:fork {first}`)"
                                ));
                            }
                            let head = session
                                .multiverse_head()
                                .and_then(|(b, ..)| b.map(str::to_owned))
                                .unwrap_or_else(|| "main".to_owned());
                            if head == *first {
                                return Err(format!(
                                    "cannot compare branch `{first}` with itself; name a second branch"
                                ));
                            }
                            Some(format!("compare:open:{head}|{first}"))
                        }
                    }
                    [a, b, ..] => {
                        let branches = session.multiverse_branches();
                        if !branches.iter().any(|br| br == a) {
                            return Err(format!("unknown Multiverse branch `{a}`"));
                        }
                        if !branches.iter().any(|br| br == b) {
                            return Err(format!("unknown Multiverse branch `{b}`"));
                        }
                        if a == b {
                            return Err(format!("cannot compare `{a}` with itself"));
                        }
                        Some(format!("compare:open:{a}|{b}"))
                    }
                };
                Ok(DispatchResult::Inspector(target))
            }
            "probe" | "eyedrop" | "pixel" => {
                let target = match args.first().map(|s| s.trim().to_ascii_lowercase()) {
                    None => Some("probe:toggle".to_owned()),
                    Some(ref s) if matches!(s.as_str(), "on" | "1" | "true") => {
                        Some("probe:on".to_owned())
                    }
                    Some(ref s) if matches!(s.as_str(), "off" | "0" | "false" | "clear") => {
                        Some("probe:off".to_owned())
                    }
                    Some(ref s) if matches!(s.as_str(), "unlock" | "unpin") => {
                        Some("probe:unlock".to_owned())
                    }
                    Some(other) => {
                        return Err(format!(
                            "`probe` takes `on`, `off`, or `unlock`, not `{other}`"
                        ));
                    }
                };
                Ok(DispatchResult::Inspector(target))
            }
            "graph" | "nebula" => {
                let target = match args.first().map(|s| s.to_ascii_lowercase()) {
                    Some(ref s) if s == "params" || s == "param" => {
                        Some("toggle-params".to_owned())
                    }
                    Some(other) => Some(other),
                    None => Some("graph".to_owned()),
                };
                Ok(DispatchResult::Inspector(target))
            }
            "help" | "?" => self.cmd_help(args),
            "quit" | "q" => Ok(DispatchResult::Quit),
            other => Err(format!("unknown command `{other}` (try `help`)")),
        }
    }
}

pub(super) enum DispatchResult {
    Done(String),
    Inspect {
        banner: String,
        rows: Vec<PaletteRow>,
    },
    OpenPath(PathBuf),
    ForkCapsule(Option<String>),
    PackCapsule {
        out: PathBuf,
        key: PathBuf,
        title: Option<String>,
    },
    StartServe(Option<String>),
    AgentControl(String),
    CancelAgent(Option<String>),
    Inspector(Option<String>),
    ToggleFullscreen(Option<bool>),
    Quit,
}
