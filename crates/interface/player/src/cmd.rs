//! Interactive tmux/Vim-style Command Palette (`cmd`) for `entelechy-player`.
//!
//! Summoned via `F1`, `Cmd/Ctrl+K`, or `Cmd/Ctrl+P`, this palette provides
//! single-keystroke control over 32+ parallel universes (fuzzy jump, paginated
//! stage layouts, namespace staging, low-VRAM dormancy, semantic diffs, fork,
//! spawn, batch step, atomic merge, disk save) as well as live scene controls
//! (`param`, `mem`, `open`, `pause`, `reset`, `hud`, `quit`), rendered into the
//! existing Obsidian + Solar-Gold HUD overlay with zero extra render passes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use entelechy_kernel::Value;
#[cfg(feature = "documents")]
use entelechy_session::UniverseSpawnRequest;
use entelechy_session::play::{Play, hud};
use entelechy_session::{Session, StageBackground, StageConfig};

const TOAST_TTL: Duration = Duration::from_secs(3);
const MAX_HISTORY: usize = 64;
const MAX_VISIBLE_ROWS: usize = 10;

/// Static catalog entry for command-bar autocomplete and `:help`.
struct CommandSpec {
    name: &'static str,
    usage: &'static str,
    summary: &'static str,
}

const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "param",
        usage: "param [name [value]]",
        summary: "list or live-set declared scene parameters",
    },
    CommandSpec {
        name: "open",
        usage: "open <path|world.entc|ent://hash|url>",
        summary: "open a .esn scene, .entc PQ capsule, ent:// hash, URL, or replay",
    },
    CommandSpec {
        name: "debug",
        usage: "debug",
        summary: "open unified Inspector DEBUG tab (telemetry, preview, pen, stage)",
    },
    CommandSpec {
        name: "serve",
        usage: "serve [host:port|port]",
        summary: "start local Creation Protocol / MCP listener (default 127.0.0.1:7788)",
    },
    CommandSpec {
        name: "trust",
        usage: "trust",
        summary: "inspect Post-Quantum capsule signature, WorldHash, capabilities, and sandbox",
    },
    CommandSpec {
        name: "mem",
        usage: "mem",
        summary: "show Host, GPU, and Multiverse CoW memory map",
    },
    CommandSpec {
        name: "data",
        usage: "data [path|node]",
        summary: "list or preview scene CSV/JSON/TXT and Typed Field (.field) data",
    },
    CommandSpec {
        name: "bake",
        usage: "bake <node[.port]> [data/name.field]",
        summary: "freeze a live node's Typed Field output into a scene-local .field asset",
    },
    CommandSpec {
        name: "lock",
        usage: "lock [name]",
        summary: "snapshot active scene, params, and live checks into tests/<name>.replay",
    },
    CommandSpec {
        name: "pause",
        usage: "pause",
        summary: "toggle scene clock pause (f8)",
    },
    CommandSpec {
        name: "reset",
        usage: "reset",
        summary: "reset committed <~ state on active universe (f5)",
    },
    CommandSpec {
        name: "pen",
        usage: "pen [on|off|undo|clear|all|color]",
        summary: "toggle native Atom Pen viewport annotations (f4)",
    },
    CommandSpec {
        name: "agent",
        usage: "agent [status|restart|stop]",
        summary: "inspect, restart, or stop the resident --agent worker",
    },
    CommandSpec {
        name: "stop",
        usage: "stop [all|<universe>]",
        summary: "interrupt active @agent work on current, named, or all universes",
    },
    CommandSpec {
        name: "inspector",
        usage: "inspector [capsule|graph|debug|session|nebula|ring|flow|seed|bottom|right|left|float]",
        summary: "toggle, switch tab/graph layout, or dock/float Studio Inspector (f12)",
    },
    CommandSpec {
        name: "graph",
        usage: "graph [nebula|ring|flow|seed|fit|params|kernel]",
        summary: "open Houdini Graph tab, switch layout, fold params, or inspect Kernel code",
    },
    CommandSpec {
        name: "dock",
        usage: "dock [bottom|right|left|float|max]",
        summary: "dock the Studio Inspector to bottom/right/left, float, or maximize",
    },
    CommandSpec {
        name: "theme",
        usage: "theme [soul|void|anime|blender]",
        summary: "switch Studio Inspector & Node Graph skin (soul, void, anime, blender)",
    },
    CommandSpec {
        name: "fork",
        usage: "fork [name] [from] [k=v...]",
        summary: "CoW-fork a universe, or fork a PQ capsule into a live editable world",
    },
    CommandSpec {
        name: "capsule",
        usage: "capsule [out.entc key.pqkey [title]]",
        summary: "inspect active capsule contents, or sign active world into a PQ .entc capsule",
    },
    CommandSpec {
        name: "ls",
        usage: "ls [prefix]",
        summary: "list all universes with page, frame, hash, and sleep state",
    },
    CommandSpec {
        name: "focus",
        usage: "focus <branch|slot>",
        summary: "jump to a universe (auto-flips stage page if off-screen)",
    },
    CommandSpec {
        name: "spawn",
        usage: "spawn <name> [scene]",
        summary: "spawn an independent scene or blank RAM universe",
    },
    CommandSpec {
        name: "stage",
        usage: "stage all|<prefix/>|add|rm|clear|<b1 b2...>",
        summary: "mount universes onto the paginated split-screen stage",
    },
    CommandSpec {
        name: "page",
        usage: "page <n|next|prev>",
        summary: "switch stage page (auto-sleeps off-page caches)",
    },
    CommandSpec {
        name: "layout",
        usage: "layout <1|2|4|6|9|auto>",
        summary: "set visible tiles per page (1x1 tabs, 2x1, 2x2, 3x2, 3x3)",
    },
    CommandSpec {
        name: "grid",
        usage: "grid",
        summary: "toggle split-screen grid vs fullscreen (f2)",
    },
    CommandSpec {
        name: "live",
        usage: "live",
        summary: "run all tiles on current page live (f3)",
    },
    CommandSpec {
        name: "frozen",
        usage: "frozen",
        summary: "hold unfocused tiles at cached frame (f3)",
    },
    CommandSpec {
        name: "sleep",
        usage: "sleep [branch]",
        summary: "evict intermediate VRAM caches of off-stage (or named) worlds",
    },
    CommandSpec {
        name: "step",
        usage: "step [branch|all] <n>",
        summary: "batch-advance one or all universes headlessly by n frames",
    },
    CommandSpec {
        name: "diff",
        usage: "diff [from] [to]",
        summary: "semantic IrHash law, param, and CoW state diff",
    },
    CommandSpec {
        name: "merge",
        usage: "merge <from> [into]",
        summary: "atomically merge a winning universe into target branch",
    },
    CommandSpec {
        name: "adopt",
        usage: "adopt <from> [path|dir]",
        summary: "copy .ent kernels or data assets from another universe into HEAD",
    },
    CommandSpec {
        name: "checkout",
        usage: "checkout <branch|uN>",
        summary: "switch active HEAD to branch or node id",
    },
    CommandSpec {
        name: "commit",
        usage: "commit [label]",
        summary: "record an immutable DAG checkpoint on active branch",
    },
    CommandSpec {
        name: "drop",
        usage: "drop <branch>",
        summary: "delete branch and GC unreachable DAG nodes & VRAM",
    },
    CommandSpec {
        name: "save",
        usage: "save [branch] [dir]",
        summary: "materialize a universe's documents onto disk",
    },
    CommandSpec {
        name: "tree",
        usage: "tree",
        summary: "inspect multiverse DAG nodes and CoW sharing ratio",
    },
    CommandSpec {
        name: "help",
        usage: "help [command]",
        summary: "show command palette reference",
    },
    CommandSpec {
        name: "quit",
        usage: "quit",
        summary: "exit Entelechy Player",
    },
];

/// Parsed human `@agent` / `@<name>` mention submitted from `SESSION` or `F1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMention {
    /// Normalized agent target (`"agent"`, `"gemini"`, `"claude"`, ...).
    pub target: String,
    /// Natural-language message body.
    pub text: String,
    /// Explicit Atom Pen stroke ids (`#1`, `#2`, ...) referenced in `text`.
    pub explicit_strokes: Vec<u64>,
}

/// Parses `@agent <msg>`, `@<name> <msg>`, `@ <msg>`, or `@<non-ascii-msg>`.
/// Returns `None` when `raw` does not start with `@`.
pub fn parse_agent_mention(raw: &str) -> Option<ParsedMention> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix('@')?;
    if rest.is_empty() {
        return Some(ParsedMention {
            target: "agent".to_owned(),
            text: String::new(),
            explicit_strokes: Vec::new(),
        });
    }
    if rest.chars().next().is_some_and(char::is_whitespace) {
        let text = rest.trim().to_owned();
        let explicit_strokes = entelechy_session::play::attention::extract_stroke_refs(&text);
        return Some(ParsedMention {
            target: "agent".to_owned(),
            text,
            explicit_strokes,
        });
    }
    let ident_end = rest
        .char_indices()
        .find(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .map(|(i, _)| i)
        .unwrap_or(rest.len());
    if ident_end == 0 {
        let text = rest.trim().to_owned();
        let explicit_strokes = entelechy_session::play::attention::extract_stroke_refs(&text);
        return Some(ParsedMention {
            target: "agent".to_owned(),
            text,
            explicit_strokes,
        });
    }
    let ident = &rest[..ident_end];
    let after = &rest[ident_end..];
    if !after.is_empty() && !after.chars().next().is_some_and(char::is_whitespace) {
        // E.g. `@火焰` is already handled above; `@100%提亮` is direct prose to `@agent`.
        let text = rest.trim().to_owned();
        let explicit_strokes = entelechy_session::play::attention::extract_stroke_refs(&text);
        return Some(ParsedMention {
            target: "agent".to_owned(),
            text,
            explicit_strokes,
        });
    }
    let target = entelechy_session::play::attention::normalize_agent_name(ident);
    let text = after.trim().to_owned();
    let explicit_strokes = entelechy_session::play::attention::extract_stroke_refs(&text);
    Some(ParsedMention {
        target,
        text,
        explicit_strokes,
    })
}

/// Side effect requested by an executed command that `WindowRunner` handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandOutcome {
    /// Command completed inside `Session` / `Play` / `CommandPalette`.
    Handled,
    /// Open another scene, replay, capsule, URI, or folder via `WindowHooks::open_path`.
    OpenPath(PathBuf),
    /// Fork the currently loaded PQ capsule's signed sources into a live editable session.
    ForkCapsule(Option<String>),
    /// Sign the active live editable world into a Post-Quantum `.entc` capsule.
    PackCapsule {
        /// Destination `.entc` capsule file path.
        out: PathBuf,
        /// Creator `.pqkey` signing key file path.
        key: PathBuf,
        /// Optional human-readable world title override.
        title: Option<String>,
    },
    /// Start the live Creation Protocol / MCP TCP+WebSocket server on `addr`
    /// (defaulting to `127.0.0.1:7788` when `None`).
    StartServe(Option<String>),
    /// Post a human `@agent` mention into shared session attention memory.
    AgentMention(ParsedMention),
    /// Inspect, restart, or stop the resident `--agent` worker process.
    AgentControl(String),
    /// Interrupt active (`Pending` or `Working`) `@agent` work on the focused
    /// universe (`None`), `"all"`, or a named universe branch.
    CancelAgent(Option<String>),
    /// Toggle or switch tab on the collapsible side Inspector Drawer.
    Inspector(Option<String>),
    /// Execute a raw JSON Creation Protocol line (`{"op": ...}`).
    ProtocolJson(String),
    /// Close the Player window cleanly.
    Quit,
}

/// Structured output returned when executing a command inside the persistent
/// Inspector `CMD` console rather than the ephemeral `F1` popup.
#[derive(Clone, Debug)]
pub struct ConsoleExecution {
    /// Formatted console lines `(text, is_error)` produced by the command.
    pub lines: Vec<(String, bool)>,
    /// Any host-level side effect that `WindowRunner` should execute next.
    pub outcome: CommandOutcome,
}

/// One live command or argument completion suggestion shared with the Inspector
/// `CMD` console.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandSuggestion {
    /// Left-aligned command usage, argument name, or JSON template.
    pub primary: String,
    /// Right-aligned concise summary or live value hint.
    pub detail: String,
    /// Text inserted into the input box on `Tab` / click.
    pub completion: Option<String>,
    /// Command executed immediately when clicked or submitted with empty input.
    pub quick_exec: Option<String>,
    /// Whether this item represents an active branch or overridden parameter.
    pub active: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PaletteRow {
    primary: String,
    detail: String,
    /// Text inserted when `Tab` completes this row (or command executed on `Enter`).
    completion: Option<String>,
    /// Direct command executed when `Enter` is pressed with empty input on this row.
    quick_exec: Option<String>,
    active: bool,
}

/// Interactive command-palette state owned by [`crate::window::WindowRunner`].
#[derive(Debug, Default)]
pub struct CommandPalette {
    open: bool,
    input: String,
    cursor: usize,
    selected: usize,
    scroll: usize,
    history: Vec<String>,
    history_pos: Option<usize>,
    feedback: Option<(String, bool)>,
    output_rows: Option<Vec<PaletteRow>>,
    toast: Option<(String, bool, Instant)>,
    revision: u64,
}

impl CommandPalette {
    /// Whether the interactive command bar is currently capturing keyboard input.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Monotonic revision bumped on every visual state change of the palette or
    /// toast so the renderer only rebuilds pixels when needed.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Opens the command bar with an empty input line and fresh live suggestions.
    pub fn open(&mut self) {
        self.open = true;
        self.input.clear();
        self.cursor = 0;
        self.selected = 0;
        self.scroll = 0;
        self.history_pos = None;
        self.feedback = None;
        self.output_rows = None;
        self.bump();
    }

    /// Closes the command bar without executing pending text.
    pub fn close(&mut self) {
        if self.open {
            self.open = false;
            self.output_rows = None;
            self.feedback = None;
            self.bump();
        }
    }

    /// Toggles the command bar open or closed.
    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open();
        }
    }

    /// Shows a brief bottom-center toast pill for 3 seconds (e.g., after a
    /// hotkey page flip or command execution).
    pub fn show_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some((message.into(), is_error, Instant::now()));
        self.bump();
    }

    /// Expires stale toast notifications; returns whether an active toast remains.
    pub fn tick_toast(&mut self) -> bool {
        if let Some((_, _, at)) = &self.toast
            && at.elapsed() >= TOAST_TTL
        {
            self.toast = None;
            self.bump();
            return false;
        }
        self.toast.is_some()
    }

    /// Active toast message `(text, is_error)`, if still within its TTL.
    pub fn active_toast(&self) -> Option<(&str, bool)> {
        let (msg, is_err, at) = self.toast.as_ref()?;
        if at.elapsed() < TOAST_TTL {
            Some((msg.as_str(), *is_err))
        } else {
            None
        }
    }

    /// Inserts typed printable ASCII characters at the caret.
    pub fn insert_text(&mut self, text: &str) {
        let clean: String = text
            .chars()
            .filter(|c| !c.is_control() && !('\u{F700}'..='\u{F8FF}').contains(c))
            .collect();
        if clean.is_empty() {
            return;
        }
        let byte_at = char_to_byte(&self.input, self.cursor);
        self.input.insert_str(byte_at, &clean);
        self.cursor += clean.chars().count();
        self.selected = 0;
        self.scroll = 0;
        self.history_pos = None;
        self.output_rows = None;
        self.feedback = None;
        self.bump();
    }

    /// Deletes the character immediately before the caret.
    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let start = char_to_byte(&self.input, self.cursor - 1);
        let end = char_to_byte(&self.input, self.cursor);
        self.input.replace_range(start..end, "");
        self.cursor -= 1;
        self.selected = 0;
        self.scroll = 0;
        self.history_pos = None;
        self.output_rows = None;
        self.feedback = None;
        self.bump();
    }

    /// Deletes the character at the caret.
    pub fn delete(&mut self) {
        let len = self.input.chars().count();
        if self.cursor >= len {
            return;
        }
        let start = char_to_byte(&self.input, self.cursor);
        let end = char_to_byte(&self.input, self.cursor + 1);
        self.input.replace_range(start..end, "");
        self.selected = 0;
        self.scroll = 0;
        self.output_rows = None;
        self.bump();
    }

    /// Moves the caret one character left.
    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.bump();
        }
    }

    /// Moves the caret one character right.
    pub fn move_right(&mut self) {
        let len = self.input.chars().count();
        if self.cursor < len {
            self.cursor += 1;
            self.bump();
        }
    }

    /// Moves the caret to the start of the input line.
    pub fn move_home(&mut self) {
        if self.cursor != 0 {
            self.cursor = 0;
            self.bump();
        }
    }

    /// Moves the caret to the end of the input line.
    pub fn move_end(&mut self) {
        let len = self.input.chars().count();
        if self.cursor != len {
            self.cursor = len;
            self.bump();
        }
    }

    /// Clears the input line (`Ctrl+U`).
    pub fn clear_input(&mut self) {
        if !self.input.is_empty() {
            self.input.clear();
            self.cursor = 0;
            self.selected = 0;
            self.scroll = 0;
            self.output_rows = None;
            self.bump();
        }
    }

    /// Moves selection up (or scrolls output rows / recalls previous command).
    pub fn move_up(&mut self, session: &Session) {
        if let Some(rows) = &self.output_rows {
            if self.scroll > 0 {
                self.scroll -= 1;
                self.bump();
            } else if !rows.is_empty() && self.selected > 0 {
                self.selected -= 1;
                self.bump();
            }
            return;
        }
        let rows = self.suggestions(session);
        if rows.is_empty() {
            self.history_prev();
            return;
        }
        if self.selected > 0 {
            self.selected -= 1;
            if self.selected < self.scroll {
                self.scroll = self.selected;
            }
        } else if !self.history.is_empty() && self.input.is_empty() {
            self.history_prev();
            return;
        } else {
            self.selected = rows.len() - 1;
            self.scroll = self.selected.saturating_sub(MAX_VISIBLE_ROWS - 1);
        }
        self.bump();
    }

    /// Moves selection down (or scrolls output rows).
    pub fn move_down(&mut self, session: &Session) {
        if let Some(rows) = &self.output_rows {
            let max_scroll = rows.len().saturating_sub(MAX_VISIBLE_ROWS);
            if self.scroll < max_scroll {
                self.scroll += 1;
                self.bump();
            }
            return;
        }
        let rows = self.suggestions(session);
        if rows.is_empty() {
            self.history_next();
            return;
        }
        if self.selected + 1 < rows.len() {
            self.selected += 1;
            if self.selected >= self.scroll + MAX_VISIBLE_ROWS {
                self.scroll = self.selected + 1 - MAX_VISIBLE_ROWS;
            }
        } else {
            self.selected = 0;
            self.scroll = 0;
        }
        self.bump();
    }

    /// Recalls an older command from history.
    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next = match self.history_pos {
            None => self.history.len() - 1,
            Some(pos) => pos.saturating_sub(1),
        };
        self.history_pos = Some(next);
        self.input = self.history[next].clone();
        self.cursor = self.input.chars().count();
        self.selected = 0;
        self.scroll = 0;
        self.output_rows = None;
        self.bump();
    }

    /// Moves forward toward newer history entries.
    pub fn history_next(&mut self) {
        let Some(pos) = self.history_pos else {
            return;
        };
        if pos + 1 < self.history.len() {
            let next = pos + 1;
            self.history_pos = Some(next);
            self.input = self.history[next].clone();
        } else {
            self.history_pos = None;
            self.input.clear();
        }
        self.cursor = self.input.chars().count();
        self.selected = 0;
        self.scroll = 0;
        self.output_rows = None;
        self.bump();
    }

    /// Autocompletes the highlighted suggestion into the input line (`Tab`).
    pub fn complete(&mut self, session: &Session) {
        let rows = self.suggestions(session);
        let Some(row) = rows.get(self.selected).or_else(|| rows.first()) else {
            return;
        };
        if let Some(comp) = &row.completion {
            self.input = comp.clone();
            self.cursor = self.input.chars().count();
            self.selected = 0;
            self.scroll = 0;
            self.output_rows = None;
            self.feedback = None;
            self.bump();
        }
    }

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

        match self.dispatch(&cmd, args, session, play) {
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
        match self.dispatch(&cmd, args, session, play) {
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

    /// Returns live command, argument, branch, parameter, or JSON protocol
    /// suggestions matching `input` against `session`.
    pub fn suggest(&self, input: &str, session: &Session) -> Vec<CommandSuggestion> {
        self.suggest_with_agents(input, session, &[])
    }

    /// Returns live suggestions matching `input` against `session` and
    /// currently online resident agents (for `@agent` / `@<name>` completion).
    pub fn suggest_with_agents(
        &self,
        input: &str,
        session: &Session,
        online_agents: &[String],
    ) -> Vec<CommandSuggestion> {
        let trimmed_start = input.trim_start();
        if let Some(rest) = trimmed_start.strip_prefix('@') {
            if rest.contains(char::is_whitespace) || !rest.is_ascii() {
                return Vec::new();
            }
            let needle = rest.to_ascii_lowercase();
            let mut out = Vec::new();
            let mut seen = BTreeSet::new();
            for agent in online_agents {
                let norm = entelechy_session::play::attention::normalize_agent_name(agent);
                if norm == "agent" || !seen.insert(norm.clone()) {
                    continue;
                }
                if needle.is_empty() || norm.starts_with(&needle) {
                    out.push(CommandSuggestion {
                        primary: format!("@{norm} <message>"),
                        detail: "online AI partner".to_owned(),
                        completion: Some(format!("@{norm} ")),
                        quick_exec: None,
                        active: true,
                    });
                }
            }
            if needle.is_empty() || "agent".starts_with(&needle) {
                let detail = if online_agents.is_empty() {
                    "queue prompt for any connected AI partner".to_owned()
                } else {
                    format!("route to active AI ({})", online_agents.join(", "))
                };
                out.push(CommandSuggestion {
                    primary: "@agent <message>".to_owned(),
                    detail,
                    completion: Some("@agent ".to_owned()),
                    quick_exec: None,
                    active: !online_agents.is_empty(),
                });
            }
            return out;
        }
        let probe = Self {
            input: input.to_owned(),
            ..Self::default()
        };
        probe
            .suggestions(session)
            .into_iter()
            .map(|r| CommandSuggestion {
                primary: r.primary,
                detail: r.detail,
                completion: r.completion,
                quick_exec: r.quick_exec,
                active: r.active,
            })
            .collect()
    }

    /// Computes a tab completion for `input` using the live command and scene
    /// suggestion table (shared with the Inspector `CMD` console).
    pub fn complete_input(&self, input: &str, session: &Session) -> Option<String> {
        self.suggest(input, session)
            .into_iter()
            .find_map(|row| row.completion)
    }

    /// Renders the active command bar panel, or active toast pill if closed.
    pub fn render_panel(
        &self,
        session: &Session,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> Option<hud::Panel> {
        if self.open {
            let header = self.header_text(session);
            let owned_rows = match &self.output_rows {
                Some(rows) => rows.clone(),
                None => self.suggestions(session),
            };
            let start = self.scroll.min(owned_rows.len());
            let end = (start + MAX_VISIBLE_ROWS).min(owned_rows.len());
            let lines: Vec<hud::CommandBarLine<'_>> = owned_rows[start..end]
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let global_i = start + i;
                    hud::CommandBarLine {
                        primary: row.primary.as_str(),
                        detail: row.detail.as_str(),
                        selected: self.output_rows.is_none() && global_i == self.selected,
                        active: row.active,
                    }
                })
                .collect();
            let footer = if self.output_rows.is_some() {
                if owned_rows.len() > MAX_VISIBLE_ROWS {
                    format!(
                        "rows {}-{} of {} · up/down scroll · type new cmd · esc close",
                        start + 1,
                        end,
                        owned_rows.len()
                    )
                } else {
                    "type new command · enter or esc close".to_owned()
                }
            } else {
                "tab complete · enter run · up/down select · cmd+[/] page · esc close".to_owned()
            };
            let feedback = self
                .feedback
                .as_ref()
                .map(|(msg, is_err)| (msg.as_str(), *is_err));
            let view = hud::CommandBarView {
                header: &header,
                input: &self.input,
                cursor: self.cursor,
                feedback,
                rows: &lines,
                footer: &footer,
            };
            return Some(hud::command_bar(&view, win_w, win_h, scale));
        }

        if let Some((msg, is_err)) = self.active_toast() {
            return Some(hud::toast_pill(msg, is_err, win_w, win_h, scale));
        }
        None
    }

    fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn header_text(&self, session: &Session) -> String {
        let stage = session.stage_status();
        let total_worlds = session
            .multiverse_head()
            .map(|(_, _, _, branches, _)| branches)
            .unwrap_or(1);
        let focus = stage
            .focused_branch
            .as_deref()
            .or_else(|| session.multiverse_head().and_then(|(b, ..)| b))
            .unwrap_or("main");
        if total_worlds >= 2 {
            let dormant = if stage.dormant_count > 0 {
                format!(" · {}z", stage.dormant_count)
            } else {
                String::new()
            };
            format!(
                "cmd · {focus} · p{}/{} · {total_worlds}w{dormant} · {}",
                stage.page + 1,
                stage.total_pages,
                stage.background.as_str()
            )
        } else if let Some(trust) = session.capsule_trust() {
            format!("cmd · {} · {}", trust.title, trust.badge_label())
        } else {
            let name = session.graph().map(|g| g.name.as_str()).unwrap_or("scene");
            format!("cmd · {name} · f1/cmd+k")
        }
    }

    fn suggestions(&self, session: &Session) -> Vec<PaletteRow> {
        let raw_trimmed = self.input.trim_start();
        // Raw JSON Creation Protocol templates when typing `{...}`.
        if raw_trimmed.starts_with('{') {
            const JSON_TEMPLATES: &[(&str, &str)] = &[
                (r#"{"op":"status"}"#, "session, gpu timings & memory"),
                (r#"{"op":"graph"}"#, "nodes, ports & declared params"),
                (r#"{"op":"kernels"}"#, "published kernel generations"),
                (
                    r#"{"op":"evaluate","measure":true}"#,
                    "measure per-node gpu ms",
                ),
                (
                    r#"{"op":"attention","probe":true}"#,
                    "probe viewport focus & pixel",
                ),
                (r#"{"op":"document","list":true}"#, "list scene documents"),
                (
                    r#"{"op":"param","name":"","value":0}"#,
                    "set a declared param",
                ),
            ];
            let needle = raw_trimmed.to_ascii_lowercase();
            let mut out = Vec::new();
            for (tpl, summary) in JSON_TEMPLATES {
                if needle == "{"
                    || tpl.to_ascii_lowercase().contains(&needle)
                    || summary.to_ascii_lowercase().contains(&needle)
                {
                    out.push(PaletteRow {
                        primary: (*tpl).to_owned(),
                        detail: (*summary).to_owned(),
                        completion: Some((*tpl).to_owned()),
                        quick_exec: (!tpl.contains(r#""name":"""#)).then(|| (*tpl).to_owned()),
                        active: false,
                    });
                }
            }
            return out;
        }

        let raw = self.input.trim_start_matches(':');
        let trimmed_start = raw.trim_start();
        let has_space = trimmed_start.contains(char::is_whitespace);
        let stage = session.stage_status();
        let focused = stage
            .focused_branch
            .clone()
            .or_else(|| {
                session
                    .multiverse_head()
                    .and_then(|(b, ..)| b.map(str::to_owned))
            })
            .unwrap_or_else(|| "main".to_owned());

        let branches: Vec<(String, String, bool)> = collect_branch_rows(session, &focused);

        // Empty input: quick-jump universes first, then core commands.
        if trimmed_start.is_empty() {
            let mut out = Vec::new();
            if branches.len() >= 2 {
                for (name, detail, is_focused) in &branches {
                    out.push(PaletteRow {
                        primary: name.clone(),
                        detail: detail.clone(),
                        completion: Some(format!("focus {name}")),
                        quick_exec: Some(format!("focus {name}")),
                        active: *is_focused,
                    });
                }
            }
            for spec in COMMANDS {
                out.push(PaletteRow {
                    primary: spec.usage.to_owned(),
                    detail: spec.summary.to_owned(),
                    completion: Some(command_completion(spec.name)),
                    quick_exec: is_zero_arg_command(spec.name).then(|| spec.name.to_owned()),
                    active: false,
                });
            }
            return out;
        }

        // Single token (no space yet): prefix matches first, then substring matches.
        if !has_space {
            let needle = trimmed_start.to_ascii_lowercase();
            let mut prefix_out = Vec::new();
            let mut fuzzy_out = Vec::new();
            for (name, detail, is_focused) in &branches {
                let low = name.to_ascii_lowercase();
                if low.starts_with(&needle) {
                    prefix_out.push(PaletteRow {
                        primary: format!("focus {name}"),
                        detail: detail.clone(),
                        completion: Some(format!("focus {name}")),
                        quick_exec: Some(format!("focus {name}")),
                        active: *is_focused,
                    });
                } else if low.contains(&needle) {
                    fuzzy_out.push(PaletteRow {
                        primary: format!("focus {name}"),
                        detail: detail.clone(),
                        completion: Some(format!("focus {name}")),
                        quick_exec: Some(format!("focus {name}")),
                        active: *is_focused,
                    });
                }
            }
            for spec in COMMANDS {
                let row = PaletteRow {
                    primary: spec.usage.to_owned(),
                    detail: spec.summary.to_owned(),
                    completion: Some(command_completion(spec.name)),
                    quick_exec: is_zero_arg_command(spec.name).then(|| spec.name.to_owned()),
                    active: false,
                };
                if spec.name.starts_with(&needle) {
                    prefix_out.push(row);
                } else if spec.usage.to_ascii_lowercase().contains(&needle)
                    || spec.summary.to_ascii_lowercase().contains(&needle)
                {
                    fuzzy_out.push(row);
                }
            }
            prefix_out.extend(fuzzy_out);
            return prefix_out;
        }

        // Argument-aware completion after command name.
        let trailing_space = raw.ends_with(char::is_whitespace);
        let tokens = tokenize(trimmed_start);
        let cmd = tokens[0].to_ascii_lowercase();
        let current_arg = if trailing_space {
            ""
        } else {
            tokens.last().map(String::as_str).unwrap_or("")
        };
        let prefix_tokens = if trailing_space {
            tokens.as_slice()
        } else {
            &tokens[..tokens.len().saturating_sub(1)]
        };
        let base = prefix_tokens.join(" ");
        let needle = current_arg.to_ascii_lowercase();

        match cmd.as_str() {
            "focus" | "checkout" | "co" | "drop" | "rm" | "merge" | "adopt" | "diff" | "sleep"
            | "save" | "step" => {
                let safe_quick =
                    matches!(cmd.as_str(), "focus" | "checkout" | "co" | "sleep" | "diff");
                let mut out = Vec::new();
                if cmd == "step" && "all".starts_with(&needle) && prefix_tokens.len() == 1 {
                    out.push(PaletteRow {
                        primary: "all".to_owned(),
                        detail: "step every live universe in batch".to_owned(),
                        completion: Some("step all 60".to_owned()),
                        quick_exec: None,
                        active: false,
                    });
                }
                for (name, detail, is_focused) in &branches {
                    if name.to_ascii_lowercase().contains(&needle) {
                        let comp = if cmd == "step" && prefix_tokens.len() == 1 {
                            format!("{base} {name} 60")
                        } else {
                            format!("{base} {name}")
                        };
                        let quick_exec = safe_quick.then(|| comp.clone());
                        out.push(PaletteRow {
                            primary: name.clone(),
                            detail: detail.clone(),
                            completion: Some(comp),
                            quick_exec,
                            active: *is_focused,
                        });
                    }
                }
                out
            }
            "pen" if prefix_tokens.len() == 1 => [
                ("on", "arm Atom Pen mode (f4)"),
                ("off", "disarm Atom Pen, keep strokes"),
                ("undo", "remove latest stroke on active universe"),
                ("clear", "clear strokes on active universe (shift+f4)"),
                ("all", "clear strokes across all universes"),
                ("crimson", "crimson ink (#ff3b30) and arm pen"),
                ("gold", "solar-gold ink (#ffb000) and arm pen"),
                ("cyan", "cyan ink (#38bdf8) and arm pen"),
                ("emerald", "emerald ink (#34d399) and arm pen"),
            ]
            .into_iter()
            .filter(|(opt, _)| opt.starts_with(&needle))
            .map(|(opt, detail)| PaletteRow {
                primary: format!("pen {opt}"),
                detail: detail.to_owned(),
                completion: Some(format!("pen {opt}")),
                quick_exec: Some(format!("pen {opt}")),
                active: false,
            })
            .collect(),
            "layout" | "pagesize" => ["1", "2", "4", "6", "9", "auto"]
                .into_iter()
                .filter(|opt| opt.starts_with(&needle))
                .map(|opt| {
                    let detail = match opt {
                        "1" => "1x1 single-world tabs",
                        "2" => "2x1 side-by-side",
                        "4" => "2x2 quad grid",
                        "6" => "3x2 six-up grid",
                        "9" => "3x3 nine-up grid",
                        _ => "auto up to 9 per page",
                    };
                    PaletteRow {
                        primary: format!("layout {opt}"),
                        detail: detail.to_owned(),
                        completion: Some(format!("layout {opt}")),
                        quick_exec: Some(format!("layout {opt}")),
                        active: false,
                    }
                })
                .collect(),
            "page" => {
                let mut out = Vec::new();
                for (opt, detail) in [("next", "next stage page"), ("prev", "previous stage page")]
                {
                    if opt.starts_with(&needle) {
                        out.push(PaletteRow {
                            primary: format!("page {opt}"),
                            detail: detail.to_owned(),
                            completion: Some(format!("page {opt}")),
                            quick_exec: Some(format!("page {opt}")),
                            active: false,
                        });
                    }
                }
                for p in 1..=stage.total_pages {
                    let ps = p.to_string();
                    if ps.starts_with(&needle) {
                        out.push(PaletteRow {
                            primary: format!("page {p}"),
                            detail: format!("jump to page {p}/{}", stage.total_pages),
                            completion: Some(format!("page {p}")),
                            quick_exec: Some(format!("page {p}")),
                            active: p == stage.page + 1,
                        });
                    }
                }
                out
            }
            "stage" => {
                let mut out = Vec::new();
                if prefix_tokens.len() == 1 {
                    for (sub, detail, comp, quick) in [
                        ("all", "mount all universes across pages", "stage all", true),
                        ("add", "append a branch to stage", "stage add ", false),
                        ("rm", "remove a branch from stage", "stage rm ", false),
                        ("focus", "focus a branch on stage", "stage focus ", false),
                        ("live", "run unfocused tiles live", "stage live", true),
                        (
                            "frozen",
                            "hold unfocused tiles frozen",
                            "stage frozen",
                            true,
                        ),
                        ("clear", "return to single universe", "stage clear", true),
                    ] {
                        if sub.starts_with(&needle) {
                            out.push(PaletteRow {
                                primary: format!("stage {sub}"),
                                detail: detail.to_owned(),
                                completion: Some(comp.to_owned()),
                                quick_exec: quick.then(|| comp.to_owned()),
                                active: false,
                            });
                        }
                    }
                    // Namespace prefixes (e.g. `dig/`).
                    let mut namespaces = BTreeSet::new();
                    for (name, _, _) in &branches {
                        if let Some((ns, _)) = name.split_once('/') {
                            namespaces.insert(format!("{ns}/"));
                        }
                    }
                    for ns in namespaces {
                        if ns.to_ascii_lowercase().starts_with(&needle) {
                            out.push(PaletteRow {
                                primary: format!("stage {ns}"),
                                detail: "mount every branch in namespace".to_owned(),
                                completion: Some(format!("stage {ns}")),
                                quick_exec: Some(format!("stage {ns}")),
                                active: false,
                            });
                        }
                    }
                }
                for (name, detail, is_focused) in &branches {
                    if name.to_ascii_lowercase().contains(&needle) {
                        out.push(PaletteRow {
                            primary: name.clone(),
                            detail: detail.clone(),
                            completion: Some(format!("{base} {name}")),
                            quick_exec: None,
                            active: *is_focused,
                        });
                    }
                }
                out
            }
            "inspector" | "studio" => {
                const ITEMS: &[(&str, &str)] = &[
                    (
                        "capsule",
                        "living capsule X-Ray (RAM/fork/sealed/disk scene, kernels, data, replays)",
                    ),
                    (
                        "graph",
                        "Houdini 4-mode Node Graph + contextual live params & Kernel code",
                    ),
                    ("nebula", "spiral constellation graph layout"),
                    ("ring", "concentric topological ring graph layout"),
                    ("flow", "left-to-right DAG flow graph layout"),
                    ("seed", "bottom-to-top Living Seed vertical DAG layout"),
                    ("debug", "upgraded F10 telemetry, hotspots & node preview"),
                    ("session", "human × AI co-creation stream, MCP door & cmd"),
                    ("bottom", "dock Inspector to bottom edge (default)"),
                    ("right", "dock Inspector to right edge"),
                    ("left", "dock Inspector to left edge"),
                    ("float", "detach Inspector as a movable floating panel"),
                    ("max", "toggle full-window maximized Studio Inspector"),
                    ("soul", "Obsidian Glass + Solar-Gold theme skin"),
                    ("void", "Abyssal Black + Royal Ultraviolet Amethyst skin"),
                    (
                        "anime",
                        "Jet-Black Ink + Neon Sakura-Crimson & Cyber-Cyan skin",
                    ),
                    (
                        "blender",
                        "Blender 4.x Studio Slate + Selection Orange skin",
                    ),
                ];
                ITEMS
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("inspector {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("inspector {t}")),
                        quick_exec: Some(format!("inspector {t}")),
                        active: false,
                    })
                    .collect()
            }
            "graph" | "nebula" => {
                const MODES: &[(&str, &str)] = &[
                    ("nebula", "spiral constellation graph layout"),
                    ("ring", "concentric topological ring graph layout"),
                    ("flow", "left-to-right DAG flow graph layout"),
                    ("seed", "bottom-to-top Living Seed vertical DAG layout"),
                    ("fit", "frame whole graph in viewport"),
                    (
                        "kernel",
                        "inspect selected node's read-only `.ent` Kernel source",
                    ),
                    (
                        "params",
                        "fold or unfold the contextual Parameter Pane to the edge",
                    ),
                ];
                MODES
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("graph {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("graph {t}")),
                        quick_exec: Some(format!("graph {t}")),
                        active: false,
                    })
                    .collect()
            }
            "dock" => {
                const DOCKS: &[(&str, &str)] = &[
                    ("bottom", "dock Inspector to bottom edge (default)"),
                    ("right", "dock Inspector to right edge"),
                    ("left", "dock Inspector to left edge"),
                    ("float", "detach Inspector as a movable floating panel"),
                    ("max", "toggle full-window maximized Studio Inspector"),
                ];
                DOCKS
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("dock {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("dock {t}")),
                        quick_exec: Some(format!("dock {t}")),
                        active: false,
                    })
                    .collect()
            }
            "theme" | "skin" => {
                const THEMES: &[(&str, &str)] = &[
                    ("soul", "Obsidian Glass + Solar-Gold (default)"),
                    ("void", "Abyssal Void-Black + Royal Ultraviolet Amethyst"),
                    ("anime", "Jet-Black Ink + Neon Sakura-Crimson & Cyber-Cyan"),
                    ("blender", "Blender 4.x Studio Slate + Selection Orange"),
                ];
                THEMES
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("theme {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("theme {t}")),
                        quick_exec: Some(format!("theme {t}")),
                        active: false,
                    })
                    .collect()
            }
            "serve" | "listen" | "mcp" => {
                const PORTS: &[(&str, &str)] = &[
                    ("7788", "default local TCP/WS Creation Protocol port"),
                    ("127.0.0.1:7788", "explicit loopback bind"),
                    ("127.0.0.1:0", "auto-pick free ephemeral port"),
                ];
                PORTS
                    .iter()
                    .filter(|(p, _)| p.contains(&needle))
                    .map(|(p, d)| PaletteRow {
                        primary: format!("serve {p}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("serve {p}")),
                        quick_exec: Some(format!("serve {p}")),
                        active: false,
                    })
                    .collect()
            }
            "data" if prefix_tokens.len() == 1 => {
                #[cfg(feature = "documents")]
                {
                    let mut out = Vec::new();
                    if let Ok(snap) = session.project_documents(false) {
                        for doc in &snap.editable_inputs {
                            if doc.relative.to_ascii_lowercase().contains(&needle) {
                                let lines = doc.text.lines().count();
                                out.push(PaletteRow {
                                    primary: format!("data {}", doc.relative),
                                    detail: format!(
                                        "{lines} lines · {}",
                                        format_bytes(doc.text.len() as u64)
                                    ),
                                    completion: Some(format!("data {}", doc.relative)),
                                    quick_exec: Some(format!("data {}", doc.relative)),
                                    active: false,
                                });
                            }
                        }
                        for f in &snap.field_inputs {
                            if f.relative.to_ascii_lowercase().contains(&needle)
                                || f.name.to_ascii_lowercase().contains(&needle)
                            {
                                let detail = describe_external_field(session, &f.name)
                                    .unwrap_or_else(|| format!("input {} · .field", f.name));
                                out.push(PaletteRow {
                                    primary: format!("data {}", f.relative),
                                    detail,
                                    completion: Some(format!("data {}", f.relative)),
                                    quick_exec: Some(format!("data {}", f.relative)),
                                    active: false,
                                });
                            }
                        }
                    }
                    out
                }
                #[cfg(not(feature = "documents"))]
                {
                    Vec::new()
                }
            }
            "bake" if prefix_tokens.len() == 1 => {
                let mut out = Vec::new();
                if let Some(graph) = session.graph() {
                    for node in &graph.nodes {
                        let id = node.id.to_string();
                        if id.to_ascii_lowercase().contains(&needle) {
                            let target = format!("data/{}.field", id.replace('/', "_"));
                            out.push(PaletteRow {
                                primary: format!("bake {id} {target}"),
                                detail: format!("{} · freeze Typed Field", node.kernel),
                                completion: Some(format!("bake {id} {target}")),
                                quick_exec: Some(format!("bake {id} {target}")),
                                active: false,
                            });
                        }
                    }
                }
                out
            }
            "help" if prefix_tokens.len() == 1 => COMMANDS
                .iter()
                .filter(|s| s.name.starts_with(&needle) || s.summary.contains(&needle))
                .map(|s| PaletteRow {
                    primary: format!("help {}", s.name),
                    detail: s.summary.to_owned(),
                    completion: Some(format!("help {}", s.name)),
                    quick_exec: Some(format!("help {}", s.name)),
                    active: false,
                })
                .collect(),
            "param" => {
                let mut out = Vec::new();
                if let Some(graph) = session.graph() {
                    let overrides = session.params();
                    if prefix_tokens.len() >= 2 {
                        let target = prefix_tokens[1].as_str();
                        if let Some(p) = graph.params.iter().find(|p| p.name == target) {
                            let cur = overrides.get(&p.name).unwrap_or(&p.default);
                            if matches!(p.default, Value::Bool(_)) {
                                for opt in ["true", "false"] {
                                    if opt.starts_with(&needle) {
                                        let is_cur = format!("{cur}") == opt;
                                        out.push(PaletteRow {
                                            primary: format!("param {} {opt}", p.name),
                                            detail: if is_cur {
                                                "Bool · current".to_owned()
                                            } else {
                                                "Bool".to_owned()
                                            },
                                            completion: Some(format!("param {} {opt}", p.name)),
                                            quick_exec: Some(format!("param {} {opt}", p.name)),
                                            active: is_cur,
                                        });
                                    }
                                }
                            } else {
                                let def_str = format!("{}", p.default);
                                let cur_str = format!("{cur}");
                                out.push(PaletteRow {
                                    primary: format!("param {} {def_str}", p.name),
                                    detail: format!("{} · default (cur {cur_str})", p.ty),
                                    completion: Some(format!("param {} {def_str}", p.name)),
                                    quick_exec: Some(format!("param {} {def_str}", p.name)),
                                    active: overrides.contains_key(&p.name),
                                });
                            }
                        }
                    } else {
                        let mut prefix_rows = Vec::new();
                        let mut fuzzy_rows = Vec::new();
                        for p in &graph.params {
                            let low = p.name.to_ascii_lowercase();
                            let val = overrides.get(&p.name).unwrap_or(&p.default);
                            let row = PaletteRow {
                                primary: p.name.clone(),
                                detail: format!("{} = {val}", p.ty),
                                completion: Some(format!("param {} ", p.name)),
                                quick_exec: None,
                                active: overrides.contains_key(&p.name),
                            };
                            if low.starts_with(&needle) {
                                prefix_rows.push(row);
                            } else if low.contains(&needle) {
                                fuzzy_rows.push(row);
                            }
                        }
                        prefix_rows.extend(fuzzy_rows);
                        out = prefix_rows;
                    }
                }
                out
            }
            _ => COMMANDS
                .iter()
                .filter(|s| s.name == cmd)
                .map(|s| PaletteRow {
                    primary: s.usage.to_owned(),
                    detail: s.summary.to_owned(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                })
                .collect(),
        }
    }

    fn dispatch(
        &mut self,
        cmd: &str,
        args: &[String],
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
                if path.trim().is_empty() {
                    return Err(
                        "usage: open <scene.esn | world.entc | ent://hash | url | replay>".into(),
                    );
                }
                Ok(DispatchResult::OpenPath(PathBuf::from(path.trim())))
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

    fn cmd_ls(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let status = session.universe_status()?;
        let stage = session.stage_status();
        let filter = args.first().map(|s| s.to_ascii_lowercase());
        let visible_set: BTreeSet<&str> = stage.tiles.iter().map(|t| t.branch.as_str()).collect();
        let mut rows = Vec::new();
        for (name, sum) in &status.branches {
            if let Some(ref f) = filter
                && !name.to_ascii_lowercase().contains(f)
            {
                continue;
            }
            let is_head = status.head_branch.as_deref() == Some(name.as_str());
            let tag = if visible_set.contains(name.as_str()) {
                "vis"
            } else if sum.dormant {
                "sleep"
            } else {
                "bg"
            };
            let iso = if sum.isolated { "iso" } else { "cow" };
            rows.push(PaletteRow {
                primary: name.clone(),
                detail: format!(
                    "{} · f{} · {} · {iso} · {tag}",
                    sum.id,
                    sum.frame,
                    sum.world_hash.short()
                ),
                completion: Some(format!("focus {name}")),
                quick_exec: Some(format!("focus {name}")),
                active: is_head,
            });
        }
        let banner = format!(
            "{} universes · {} nodes · p{}/{} · {} dormant · cow {:.2}x",
            status.branches.len(),
            status.node_count,
            stage.page + 1,
            stage.total_pages,
            stage.dormant_count,
            status.sharing.sharing_ratio
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    fn cmd_tree(&self, session: &mut Session) -> Result<DispatchResult, String> {
        let tree = session.universe_tree()?;
        let mut rows = Vec::with_capacity(tree.nodes.len());
        for node in tree.nodes.iter().rev() {
            let parent = node
                .parent
                .map(|p| format!("<- {p}"))
                .unwrap_or_else(|| "root".to_owned());
            let merged = node
                .merged_from
                .map(|m| format!(" + {m}"))
                .unwrap_or_default();
            let branches = if node.branches.is_empty() {
                String::new()
            } else {
                format!(" [{}]", node.branches.join(", "))
            };
            let label = node
                .label
                .as_deref()
                .map(|l| format!(" \"{l}\""))
                .unwrap_or_default();
            rows.push(PaletteRow {
                primary: format!("{} {parent}{merged}{branches}{label}", node.id),
                detail: format!("f{} · {}", node.frame, node.world_hash.short()),
                completion: None,
                quick_exec: None,
                active: node.id == tree.head_node,
            });
        }
        let banner = format!(
            "dag: {} nodes · {} branches · saved {}",
            tree.nodes.len(),
            tree.branches.len(),
            format_bytes(tree.sharing.saved_bytes)
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    fn cmd_focus(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: focus <branch | slot 1..9>".into());
        };
        if let Ok(slot) = target.parse::<usize>()
            && (1..=9).contains(&slot)
            && slot <= session.stage_visible_count()
        {
            let st = session.stage_focus_index(slot - 1)?;
            let name = st.focused_branch.as_deref().unwrap_or("main");
            return Ok(DispatchResult::Done(format!(
                "focused [{slot}] {name} (p{}/{})",
                st.page + 1,
                st.total_pages
            )));
        }
        let st = session.universe_stage(StageConfig {
            focus: Some(target.clone()),
            ..StageConfig::default()
        })?;
        Ok(DispatchResult::Done(format!(
            "focused {target} · p{}/{}",
            st.page + 1,
            st.total_pages
        )))
    }

    fn cmd_fork(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        if let Some(trust) = session.capsule_trust() {
            if !trust.forkable {
                return Err(
                    "this PQ capsule carries no signed source documents and cannot be forked"
                        .into(),
                );
            }
            let name = args.first().cloned();
            return Ok(DispatchResult::ForkCapsule(name));
        }
        let Some(name) = args.first() else {
            return Err("usage: fork <name> [from] [param=value...]".into());
        };
        let mut from: Option<&str> = None;
        let mut overrides = BTreeMap::new();
        for arg in &args[1..] {
            if let Some((k, v)) = arg.split_once('=') {
                let val = parse_param_value(session, k, v)?;
                overrides.insert(k.to_owned(), val);
            } else if from.is_none() {
                from = Some(arg.as_str());
            } else {
                return Err(format!(
                    "unexpected argument `{arg}`; expected `param=value`"
                ));
            }
        }
        let params_opt = (!overrides.is_empty()).then_some(overrides);
        let sum =
            session.universe_fork_ext(name, from, None, params_opt.as_ref(), false, false, true)?;
        let st = session.stage_status();
        Ok(DispatchResult::Done(format!(
            "forked {name} ({}) · staged p{}/{}",
            sum.world_hash.short(),
            st.page + 1,
            st.total_pages
        )))
    }

    fn cmd_trust(&self, session: &Session) -> Result<DispatchResult, String> {
        if let Some(trust) = session.capsule_trust() {
            let mut rows = vec![
                PaletteRow {
                    primary: "signature".to_owned(),
                    detail: format!(
                        "{} ({}) · verified",
                        trust.suite.name(),
                        trust.suite.standard()
                    ),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "author".to_owned(),
                    detail: trust.author_fingerprint.clone(),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "world-uri".to_owned(),
                    detail: format!("ent://{}", trust.world_hash_hex()),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "sandbox".to_owned(),
                    detail: if trust.sandboxed {
                        "zero-trust (512 MiB · 1B work · no fs · no clipboard)".to_owned()
                    } else {
                        "verified (custom policy)".to_owned()
                    },
                    completion: None,
                    quick_exec: None,
                    active: trust.sandboxed,
                },
                PaletteRow {
                    primary: "capabilities".to_owned(),
                    detail: if trust.capabilities.is_empty() {
                        "(none)".to_owned()
                    } else {
                        trust.capabilities.join(", ")
                    },
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "max-budget".to_owned(),
                    detail: format!("{} iterations/element", trust.max_budget),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "forkable".to_owned(),
                    detail: if trust.forkable {
                        format!(
                            "yes ({} signed sources · run `:fork [name]` to remix)",
                            trust.source_count
                        )
                    } else {
                        "no (compiled IR capsule only)".to_owned()
                    },
                    completion: trust.forkable.then(|| "fork ".to_owned()),
                    quick_exec: trust.forkable.then(|| "fork".to_owned()),
                    active: trust.forkable,
                },
            ];
            if let Some(parent) = trust.parent_world_hash_hex() {
                rows.insert(
                    3,
                    PaletteRow {
                        primary: "parent".to_owned(),
                        detail: format!("ent://{parent}"),
                        completion: None,
                        quick_exec: None,
                        active: false,
                    },
                );
            }
            for (id, ir) in &trust.ir_hashes {
                rows.push(PaletteRow {
                    primary: format!("ir {id}"),
                    detail: ir.short(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            for proof in &trust.proofs {
                rows.push(PaletteRow {
                    primary: format!("proof {}", proof.kernel_id),
                    detail: format!("[{}] {}", proof.kind, proof.summary),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            let banner = format!("pq capsule: {} {}", trust.title, trust.badge_label());
            return Ok(DispatchResult::Inspect { banner, rows });
        }

        if let Some(parent) = session.forked_from() {
            let hex = entelechy_session::pq::encode_hex(&parent);
            let rows = vec![
                PaletteRow {
                    primary: "mode".to_owned(),
                    detail: "live editable remix (in-memory overlay)".to_owned(),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "forked-from".to_owned(),
                    detail: format!("ent://{hex}"),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "re-sign".to_owned(),
                    detail: "run `:capsule <out.entc> <key.pqkey> [title]` to sign child world"
                        .to_owned(),
                    completion: Some("capsule ".to_owned()),
                    quick_exec: None,
                    active: false,
                },
            ];
            return Ok(DispatchResult::Inspect {
                banner: format!("forked remix ← ent://{}", &hex[..12]),
                rows,
            });
        }

        Ok(DispatchResult::Done(
            "local editable scene (not a signed PQ capsule)".into(),
        ))
    }

    fn cmd_capsule(&self, args: &[String], session: &Session) -> Result<DispatchResult, String> {
        if args.is_empty() {
            return Ok(DispatchResult::Inspector(Some("capsule".into())));
        }
        if session.capsule_trust().is_some() {
            return Err(
                "viewing a read-only signed capsule; run `:fork [name]` first to remix and re-sign"
                    .into(),
            );
        }
        if args.len() < 2 {
            return Err("usage: capsule <out.entc> <key.pqkey> [title]".into());
        }
        let out = PathBuf::from(&args[0]);
        let key = PathBuf::from(&args[1]);
        if out
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("entc"))
        {
            return Err(format!(
                "capsule output path must end with `.entc`, got `{}`",
                args[0]
            ));
        }
        if key
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("pqkey"))
        {
            return Err(format!(
                "capsule signing key must end with `.pqkey`, got `{}`",
                args[1]
            ));
        }
        let title = (args.len() > 2).then(|| args[2..].join(" "));
        Ok(DispatchResult::PackCapsule { out, key, title })
    }

    #[cfg(feature = "documents")]
    fn cmd_spawn(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(name) = args.first() else {
            return Err("usage: spawn <name> [scene_path]".into());
        };
        let scene = (args.len() >= 2).then(|| PathBuf::from(args[1..].join(" ")));
        let sum = session.universe_spawn(UniverseSpawnRequest {
            name: name.clone(),
            scene,
            stage: true,
            ..UniverseSpawnRequest::default()
        })?;
        let st = session.stage_status();
        Ok(DispatchResult::Done(format!(
            "spawned {name} ({}) · {} worlds · p{}/{}",
            sum.world_hash.short(),
            st.total_branches,
            st.page + 1,
            st.total_pages
        )))
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_spawn(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`spawn` requires a live document-backed player build".into())
    }

    fn cmd_stage(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(first) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "stage {}x{} · p{}/{} · {} branches · {}",
                st.cols,
                st.rows,
                st.page + 1,
                st.total_pages,
                st.total_branches,
                st.background.as_str()
            )));
        };
        let cfg = match first {
            "all" => StageConfig {
                all: true,
                enabled: Some(true),
                ..StageConfig::default()
            },
            "clear" => StageConfig {
                clear: true,
                ..StageConfig::default()
            },
            "live" => StageConfig {
                background: Some(StageBackground::Live),
                ..StageConfig::default()
            },
            "frozen" | "hold" => StageConfig {
                background: Some(StageBackground::Frozen),
                ..StageConfig::default()
            },
            "add" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage add <branch>".to_owned())?;
                StageConfig {
                    add: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            "rm" | "remove" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage rm <branch>".to_owned())?;
                StageConfig {
                    remove: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            "focus" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage focus <branch>".to_owned())?;
                StageConfig {
                    focus: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            other if other.ends_with('/') || other.ends_with('*') => {
                let prefix = other.trim_end_matches('*').to_owned();
                StageConfig {
                    prefix: Some(prefix),
                    ..StageConfig::default()
                }
            }
            _ => StageConfig {
                branches: Some(args.to_vec()),
                ..StageConfig::default()
            },
        };
        let st = session.universe_stage(cfg)?;
        Ok(DispatchResult::Done(format!(
            "stage: {} branches · {}x{} · p{}/{}",
            st.total_branches,
            st.cols,
            st.rows,
            st.page + 1,
            st.total_pages
        )))
    }

    fn cmd_page(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(arg) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "page {}/{} ({} per page · {} staged)",
                st.page + 1,
                st.total_pages,
                st.page_size,
                st.total_branches
            )));
        };
        let st = match arg {
            "next" | "n" => session.stage_page_next()?,
            "prev" | "p" => session.stage_page_prev()?,
            num => {
                let one_based = num.parse::<usize>().map_err(|_| {
                    format!("`page` expects a page number, `next`, or `prev`; got `{num}`")
                })?;
                if one_based == 0 {
                    return Err("page numbers start at 1".into());
                }
                session.stage_set_page(one_based - 1)?
            }
        };
        Ok(DispatchResult::Done(format!(
            "page {}/{} · focus: {} · {} dormant",
            st.page + 1,
            st.total_pages,
            st.focused_branch.as_deref().unwrap_or("main"),
            st.dormant_count
        )))
    }

    fn cmd_layout(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(arg) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "layout: {} per page ({}x{})",
                st.page_size, st.cols, st.rows
            )));
        };
        let size = if arg == "auto" || arg == "0" {
            None
        } else {
            let n = arg
                .parse::<usize>()
                .map_err(|_| format!("usage: layout <1..=9 | auto>, got `{arg}`"))?;
            Some(n)
        };
        let st = session.stage_set_page_size(size)?;
        Ok(DispatchResult::Done(format!(
            "layout: {}x{} ({}/page · p{}/{})",
            st.cols,
            st.rows,
            st.page_size,
            st.page + 1,
            st.total_pages
        )))
    }

    fn cmd_sleep(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let target = args
            .first()
            .map(String::as_str)
            .filter(|s| *s != "offstage");
        let res = session.universe_sleep(target)?;
        Ok(DispatchResult::Done(format!(
            "slept {} worlds · released {} handles · freed {}",
            res.slept_branches.len(),
            res.released_handles,
            format_bytes(res.freed_bytes)
        )))
    }

    fn cmd_step(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        match args {
            [] => {
                let res = session.universe_step(None, 1, None, None, None, None, false)?;
                Ok(DispatchResult::Done(format!(
                    "stepped {} -> f{}",
                    res.branch, res.node.frame
                )))
            }
            [only] => {
                let n = only
                    .parse::<u64>()
                    .map_err(|_| "usage: step [branch|all] <steps>".to_owned())?;
                if !(1..=1000).contains(&n) {
                    return Err(format!("`steps` must be 1..=1000, got {n}"));
                }
                let res = session.universe_step(None, n, None, None, None, None, false)?;
                Ok(DispatchResult::Done(format!(
                    "stepped {} +{n} -> f{}",
                    res.branch, res.node.frame
                )))
            }
            [target, count, ..] => {
                let n = count
                    .parse::<u64>()
                    .map_err(|_| format!("expected integer step count, got `{count}`"))?;
                if !(1..=1000).contains(&n) {
                    return Err(format!("`steps` must be 1..=1000, got {n}"));
                }
                if target == "all" {
                    let status = session.universe_status()?;
                    let branches: Vec<String> = status.branches.keys().cloned().collect();
                    for b in &branches {
                        session.universe_step(Some(b), n, None, None, None, None, false)?;
                    }
                    Ok(DispatchResult::Done(format!(
                        "stepped {} universes +{n} frames",
                        branches.len()
                    )))
                } else {
                    let res =
                        session.universe_step(Some(target), n, None, None, None, None, false)?;
                    Ok(DispatchResult::Done(format!(
                        "stepped {} +{n} -> f{}",
                        res.branch, res.node.frame
                    )))
                }
            }
        }
    }

    fn cmd_diff(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let from = args.first().map(String::as_str);
        let to = args.get(1).map(String::as_str);
        let diff = session.universe_diff(from, to)?;
        let mut rows = Vec::new();
        for (id, _) in &diff.kernels_added {
            rows.push(PaletteRow {
                primary: format!("+ kernel {id}"),
                detail: "added".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for (id, _) in &diff.kernels_removed {
            rows.push(PaletteRow {
                primary: format!("- kernel {id}"),
                detail: "removed".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for k in &diff.kernels_changed {
            rows.push(PaletteRow {
                primary: format!("~ kernel {}", k.id),
                detail: format!("g{} -> g{}", k.from_generation.0, k.to_generation.0),
                completion: None,
                quick_exec: None,
                active: true,
            });
        }
        for (name, v) in &diff.params_added {
            rows.push(PaletteRow {
                primary: format!("+ param {name} = {v}"),
                detail: "added".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for (name, from_v, to_v) in &diff.params_changed {
            rows.push(PaletteRow {
                primary: format!("~ param {name}: {from_v} -> {to_v}"),
                detail: "changed".into(),
                completion: None,
                quick_exec: None,
                active: true,
            });
        }
        for s in &diff.states_diverged {
            rows.push(PaletteRow {
                primary: format!("~ state {}", s.port),
                detail: format_bytes(s.to_bytes),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        if rows.is_empty() {
            rows.push(PaletteRow {
                primary: if diff.same_world {
                    "identical worlds (same world_hash)".into()
                } else {
                    "no law, param, or state divergence".into()
                },
                detail: format!("{} shared states", diff.states_shared.len()),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        let banner = format!(
            "diff {} -> {} · {} shared states ({} cow)",
            diff.from.id,
            diff.to.id,
            diff.states_shared.len(),
            format_bytes(diff.cow_shared_bytes)
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    fn cmd_merge(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(from) = args.first() else {
            return Err("usage: merge <from> [into]".into());
        };
        let into = args.get(1).map(String::as_str);
        let sum = session.universe_merge(from, into, None, true)?;
        Ok(DispatchResult::Done(format!(
            "merged {from} -> {} ({})",
            sum.id,
            sum.world_hash.short()
        )))
    }

    #[cfg(feature = "documents")]
    fn cmd_adopt(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(from) = args.first() else {
            return Err("usage: adopt <from_branch> [path|dir]".into());
        };
        let filter = args.get(1).map(String::as_str);
        let res = session.universe_adopt(from, filter)?;
        let preview = if res.copied.len() <= 3 {
            res.copied.join(", ")
        } else {
            format!(
                "{}, +{} more",
                res.copied[..3].join(", "),
                res.copied.len() - 3
            )
        };
        Ok(DispatchResult::Done(format!(
            "adopted {} file(s) from {} -> {}: {preview}",
            res.copied.len(),
            res.from_branch,
            res.into_branch
        )))
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_adopt(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`adopt` requires a live document-backed player build".into())
    }

    fn cmd_checkout(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: checkout <branch | uN>".into());
        };
        let sum = session.universe_checkout(target, false)?;
        Ok(DispatchResult::Done(format!(
            "checked out {target} ({} · {})",
            sum.id,
            sum.world_hash.short()
        )))
    }

    fn cmd_drop(
        &self,
        args: &[String],
        session: &mut Session,
        play: &mut Play,
    ) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: drop <branch>".into());
        };
        let res = session.universe_drop(target)?;
        let _ = play.note_universe_dropped(&res.dropped_branch);
        Ok(DispatchResult::Done(format!(
            "dropped {} · freed {} nodes, {} handles",
            res.dropped_branch, res.freed_nodes, res.released_handles
        )))
    }

    #[cfg(feature = "documents")]
    fn cmd_save(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let target = args.first().map(String::as_str);
        let dir = args.get(1).map(PathBuf::from);
        let res = session.universe_save(target, dir.as_deref())?;
        Ok(DispatchResult::Done(format!(
            "saved {} ({} files) -> {}",
            res.branch,
            res.written.len(),
            res.directory.display()
        )))
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_save(&self, _args: &[String], _session: &mut Session) -> Result<DispatchResult, String> {
        Err("`save` requires a live document-backed player build".into())
    }

    fn cmd_param(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        if args.is_empty() {
            let Some(graph) = session.graph() else {
                return Err("no scene is loaded".into());
            };
            let overrides = session.params();
            let rows: Vec<PaletteRow> = graph
                .params
                .iter()
                .map(|p| {
                    let val = overrides.get(&p.name).unwrap_or(&p.default);
                    PaletteRow {
                        primary: format!("{} = {val}", p.name),
                        detail: format!("{} (default {})", p.ty, p.default),
                        completion: Some(format!("param {} ", p.name)),
                        quick_exec: None,
                        active: overrides.contains_key(&p.name),
                    }
                })
                .collect();
            let banner = if rows.is_empty() {
                "scene declares no graph params".to_owned()
            } else {
                format!("{} declared params", rows.len())
            };
            return Ok(DispatchResult::Inspect { banner, rows });
        }
        let name = &args[0];
        if args.len() == 1 {
            let Some(graph) = session.graph() else {
                return Err("no scene is loaded".into());
            };
            let p = graph
                .params
                .iter()
                .find(|p| &p.name == name)
                .ok_or_else(|| format!("unknown param `{name}`"))?;
            let val = session.params().get(name).unwrap_or(&p.default);
            return Ok(DispatchResult::Done(format!("{name} = {val} ({})", p.ty)));
        }
        let raw_val = args[1..].join(" ");
        let val = parse_param_value(session, name, &raw_val)?;
        session
            .set_param(name, val.clone())
            .map_err(|e| e.to_string())?;
        Ok(DispatchResult::Done(format!("param {name} = {val}")))
    }

    #[cfg(feature = "documents")]
    fn cmd_data(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let snap = session.project_documents(false)?;
        if args.is_empty() {
            let mut rows = Vec::new();
            for doc in &snap.editable_inputs {
                let line_count = doc.text.lines().count();
                rows.push(PaletteRow {
                    primary: doc.relative.clone(),
                    detail: format!(
                        "{line_count} lines · {}",
                        format_bytes(doc.text.len() as u64)
                    ),
                    completion: Some(format!("data {}", doc.relative)),
                    quick_exec: Some(format!("data {}", doc.relative)),
                    active: true,
                });
            }
            for f in &snap.field_inputs {
                let detail = describe_external_field(session, &f.name)
                    .unwrap_or_else(|| format!("input {} · .field (not loaded)", f.name));
                rows.push(PaletteRow {
                    primary: f.relative.clone(),
                    detail,
                    completion: Some(format!("data {}", f.relative)),
                    quick_exec: Some(format!("data {}", f.relative)),
                    active: true,
                });
            }
            for asset in &snap.assets {
                if snap.editable_inputs.iter().any(|d| d.relative == *asset)
                    || snap.field_inputs.iter().any(|f| f.relative == *asset)
                {
                    continue;
                }
                rows.push(PaletteRow {
                    primary: asset.clone(),
                    detail: "asset (read-only)".to_owned(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            let banner = if rows.is_empty() {
                "no declared data inputs (use input tbl: Rows<T> = \"data/tbl.csv\"; or \".field\"; or `data <node>`)"
                    .to_owned()
            } else {
                format!(
                    "{} text · {} .field · {} total asset(s)",
                    snap.editable_inputs.len(),
                    snap.field_inputs.len(),
                    rows.len()
                )
            };
            return Ok(DispatchResult::Inspect { banner, rows });
        }
        let query = args.join(" ").replace('\\', "/");
        let query_low = query.trim().to_ascii_lowercase();

        // 1. Match editable text data inputs (`.csv` / `.json` / `.txt`).
        let found_text = snap
            .editable_inputs
            .iter()
            .find(|d| d.relative.eq_ignore_ascii_case(&query_low))
            .or_else(|| {
                snap.editable_inputs
                    .iter()
                    .find(|d| d.relative.to_ascii_lowercase().ends_with(&query_low))
            })
            .or_else(|| {
                snap.editable_inputs
                    .iter()
                    .find(|d| d.relative.to_ascii_lowercase().contains(&query_low))
            });
        if let Some(doc) = found_text {
            const MAX_PREVIEW_LINES: usize = 32;
            let all_lines: Vec<&str> = doc.text.lines().collect();
            let mut rows: Vec<PaletteRow> = all_lines
                .iter()
                .take(MAX_PREVIEW_LINES)
                .enumerate()
                .map(|(idx, line)| PaletteRow {
                    primary: format!("L{}: {line}", idx + 1),
                    detail: String::new(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                })
                .collect();
            if all_lines.len() > MAX_PREVIEW_LINES {
                rows.push(PaletteRow {
                    primary: format!("... +{} more line(s)", all_lines.len() - MAX_PREVIEW_LINES),
                    detail: String::new(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            if rows.is_empty() {
                rows.push(PaletteRow {
                    primary: "(empty file)".to_owned(),
                    detail: String::new(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            return Ok(DispatchResult::Inspect {
                banner: format!(
                    "{} · {} lines · {}",
                    doc.relative,
                    all_lines.len(),
                    format_bytes(doc.text.len() as u64)
                ),
                rows,
            });
        }

        // 2. Match declared Typed Field (`.field`) inputs by path or input name.
        let found_field = snap
            .field_inputs
            .iter()
            .find(|f| {
                f.relative.eq_ignore_ascii_case(&query_low)
                    || f.name.eq_ignore_ascii_case(&query_low)
            })
            .or_else(|| {
                snap.field_inputs
                    .iter()
                    .find(|f| f.relative.to_ascii_lowercase().ends_with(&query_low))
            })
            .or_else(|| {
                snap.field_inputs.iter().find(|f| {
                    f.relative.to_ascii_lowercase().contains(&query_low)
                        || f.name.to_ascii_lowercase().contains(&query_low)
                })
            });
        if let Some(f) = found_field {
            let handle = session.external(&f.name).ok_or_else(|| {
                format!("Typed Field `{}` ({}) is not loaded", f.name, f.relative)
            })?;
            return inspect_typed_field(
                session,
                handle,
                &format!("{} · input {}", f.relative, f.name),
            );
        }

        // 3. Fallback: inspect a live graph node (`node` or `node.port`) as a Typed Field!
        let trimmed = query.trim();
        let exact_id = entelechy_graph::NodeId(trimmed.to_owned().into());
        let (node_id, explicit_port) =
            if session.graph().is_some_and(|g| g.node(&exact_id).is_some()) {
                (exact_id, None)
            } else if let Some((id, port)) = entelechy_graph::split_port(trimmed) {
                (id, Some(port))
            } else {
                (exact_id, None)
            };
        if session.graph().is_some_and(|g| g.node(&node_id).is_some()) {
            let resolved_port =
                explicit_port.unwrap_or_else(|| session.primary_output_port(&node_id));
            let port_name = resolved_port.as_str();
            let temp_pinned = session
                .materialize_node_for_read(&node_id, port_name)
                .unwrap_or(false);
            let res = if let Some(handle) = session.cached(&node_id, port_name) {
                inspect_typed_field(session, handle, &format!("node {node_id}.{port_name}"))
            } else {
                Err(session.why_no_value(&node_id, port_name))
            };
            if temp_pinned {
                session.unpin(&node_id);
            }
            return res;
        }

        Err(format!(
            "no declared data input or live node matching `{query}` (run `data` to list)"
        ))
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_data(&self, _args: &[String], _session: &mut Session) -> Result<DispatchResult, String> {
        Err("`data` requires a document-backed player build".into())
    }

    #[cfg(feature = "documents")]
    fn cmd_bake(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let Some(spec) = args.first().map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            return Err("usage: bake <node[.port]> [data/name.field]".into());
        };
        let exact_id = entelechy_graph::NodeId(spec.to_owned().into());
        let (node_id, port) = if session.graph().is_some_and(|g| g.node(&exact_id).is_some()) {
            (exact_id, None)
        } else if let Some((id, p)) = entelechy_graph::split_port(spec) {
            (id, Some(p))
        } else {
            (exact_id, None)
        };
        let node: &str = &node_id.0;
        let target_arg = args
            .get(1)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("data/{}.field", node.replace('/', "_")));
        let (landed, desc, declared) =
            session.bake_field_to_path(node, port.as_deref(), std::path::Path::new(&target_arg))?;
        let rel = session.relative_document_path(&landed);
        let src = match port.as_deref() {
            Some(p) => format!("{node}.{p}"),
            None => node.to_owned(),
        };
        if declared {
            Ok(DispatchResult::Done(format!(
                "baked {src} -> {rel} ({desc}) · hot-reloaded"
            )))
        } else {
            Ok(DispatchResult::Done(format!(
                "baked {src} -> {rel} ({desc}) · bind with input x = \"{rel}\";"
            )))
        }
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_bake(&self, _args: &[String], _session: &mut Session) -> Result<DispatchResult, String> {
        Err("`bake` requires a document-backed player build".into())
    }

    #[cfg(feature = "documents")]
    fn cmd_lock(&self, args: &[String], session: &mut Session) -> Result<DispatchResult, String> {
        let name = args.first().map(String::as_str);
        let res = session.lock_replay(name)?;
        Ok(DispatchResult::Done(format!(
            "locked {} ({} checks · {} frames · verified)",
            res.relative, res.checks, res.frames
        )))
    }

    #[cfg(not(feature = "documents"))]
    fn cmd_lock(&self, _args: &[String], _session: &mut Session) -> Result<DispatchResult, String> {
        Err("`lock` requires a document-backed player build".into())
    }

    fn cmd_mem(&self, session: &mut Session) -> Result<DispatchResult, String> {
        let map = session.memory_map();
        let mut rows = vec![
            PaletteRow {
                primary: format!(
                    "host {} (kept {})",
                    format_bytes(map.census.host),
                    format_bytes(map.census.kept)
                ),
                detail: format!("{} live fields", map.census.fields),
                completion: None,
                quick_exec: None,
                active: false,
            },
            PaletteRow {
                primary: format!("gpu device {}", format_bytes(map.census.device)),
                detail: format!("loose {}", format_bytes(map.loose.host + map.loose.device)),
                completion: None,
                quick_exec: None,
                active: false,
            },
        ];
        if let Ok(st) = session.universe_status() {
            let stage = session.stage_status();
            rows.push(PaletteRow {
                primary: format!(
                    "multiverse: {} worlds · {} nodes · {} dormant",
                    st.branches.len(),
                    st.node_count,
                    stage.dormant_count
                ),
                detail: format!(
                    "cow {:.2}x (saved {})",
                    st.sharing.sharing_ratio,
                    format_bytes(st.sharing.saved_bytes)
                ),
                completion: None,
                quick_exec: None,
                active: true,
            });
        }
        for (name, bytes) in &map.backends {
            rows.push(PaletteRow {
                primary: format!("backend {name}"),
                detail: format_bytes(*bytes),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for entry in map.held.iter().take(4) {
            rows.push(PaletteRow {
                primary: format!("{} [{}]", entry.owner, entry.kind),
                detail: format_bytes(entry.total()),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        let total = map.census.host + map.census.kept + map.census.device;
        Ok(DispatchResult::Inspect {
            banner: format!(
                "memory: total {} across {} fields",
                format_bytes(total),
                map.census.fields
            ),
            rows,
        })
    }

    fn cmd_pen(
        &self,
        args: &[String],
        session: &Session,
        play: &mut Play,
    ) -> Result<DispatchResult, String> {
        let active_u = session
            .stage_status()
            .focused_branch
            .or_else(|| {
                session
                    .multiverse_head()
                    .and_then(|(b, ..)| b.map(str::to_owned))
            })
            .or_else(|| Some("main".to_owned()));
        let Some(sub) = args.first().map(|s| s.to_ascii_lowercase()) else {
            let on = play.toggle_pen();
            return Ok(DispatchResult::Done(if on {
                format!("pen on · {} · drag to circle", play.pen_color().as_str())
            } else {
                format!(
                    "pen off · {} stroke(s) kept",
                    play.attention().strokes().len()
                )
            }));
        };
        match sub.as_str() {
            "on" => {
                play.set_pen_active(true);
                Ok(DispatchResult::Done(format!(
                    "pen on · {}",
                    play.pen_color().as_str()
                )))
            }
            "off" => {
                play.set_pen_active(false);
                Ok(DispatchResult::Done(format!(
                    "pen off · {} stroke(s) kept",
                    play.attention().strokes().len()
                )))
            }
            "undo" => {
                if play.pen_undo(active_u.as_deref()) {
                    Ok(DispatchResult::Done("pen: undone latest stroke".into()))
                } else {
                    Ok(DispatchResult::Done("pen: no strokes to undo".into()))
                }
            }
            "clear" => {
                let all = args.get(1).is_some_and(|a| a.eq_ignore_ascii_case("all"));
                let target = if all { None } else { active_u.as_deref() };
                let n = play.pen_clear(target);
                Ok(DispatchResult::Done(format!("pen: cleared {n} stroke(s)")))
            }
            "all" => {
                let n = play.pen_clear(None);
                Ok(DispatchResult::Done(format!(
                    "pen: cleared {n} stroke(s) across all universes"
                )))
            }
            other => {
                if let Some(color) = entelechy_session::play::attention::PenColor::parse(other) {
                    play.set_pen_color(color);
                    play.set_pen_active(true);
                    Ok(DispatchResult::Done(format!(
                        "pen on · {} ink",
                        color.as_str()
                    )))
                } else {
                    Err(format!(
                        "unknown pen action `{other}` (use on, off, undo, clear, all, crimson, gold, cyan, emerald)"
                    ))
                }
            }
        }
    }

    fn cmd_help(&self, args: &[String]) -> Result<DispatchResult, String> {
        let filter = args.first().map(|s| s.to_ascii_lowercase());
        let rows: Vec<PaletteRow> = COMMANDS
            .iter()
            .filter(|s| {
                filter
                    .as_ref()
                    .is_none_or(|f| s.name.contains(f) || s.summary.contains(f))
            })
            .map(|s| PaletteRow {
                primary: s.usage.to_owned(),
                detail: s.summary.to_owned(),
                completion: Some(command_completion(s.name)),
                quick_exec: None,
                active: false,
            })
            .collect();
        Ok(DispatchResult::Inspect {
            banner: "commands · f1/cmd+k palette · f4 pen · cmd+[/] page · f2 grid · f3 live/hold"
                .into(),
            rows,
        })
    }
}

enum DispatchResult {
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
    Quit,
}

fn is_zero_arg_command(name: &str) -> bool {
    matches!(
        name,
        "ls" | "tree"
            | "grid"
            | "live"
            | "frozen"
            | "data"
            | "mem"
            | "pause"
            | "reset"
            | "debug"
            | "trust"
            | "serve"
            | "stop"
            | "help"
            | "quit"
    )
}

fn command_completion(name: &str) -> String {
    match name {
        "ls" | "tree" | "grid" | "live" | "frozen" | "mem" | "pause" | "reset" | "debug"
        | "hud" | "trust" | "serve" | "stop" | "inspector" | "graph" | "dock" | "help" | "quit" => {
            name.to_owned()
        }
        _ => format!("{name} "),
    }
}

fn collect_branch_rows(session: &Session, focused: &str) -> Vec<(String, String, bool)> {
    let stage = session.stage_status();
    let visible: BTreeSet<&str> = stage.tiles.iter().map(|t| t.branch.as_str()).collect();
    let Some((_, _, _, count, _)) = session.multiverse_head() else {
        return Vec::new();
    };
    if count == 0 {
        return Vec::new();
    }
    let mut rows = Vec::new();
    for tile in &stage.tiles {
        let root = tile.scene_root.as_deref().unwrap_or("");
        let detail = if root.is_empty() {
            format!(
                "[{}] p{} · {}",
                tile.index + 1,
                stage.page + 1,
                tile.world_hash_short
            )
        } else {
            format!(
                "[{}] p{} · {root} · {}",
                tile.index + 1,
                stage.page + 1,
                tile.world_hash_short
            )
        };
        rows.push((tile.branch.clone(), detail, tile.branch == focused));
    }
    for branch in session.multiverse_branches() {
        if visible.contains(branch.as_str()) {
            continue;
        }
        let detail = if session.multiverse_branch_is_dormant(&branch) {
            "off-stage · sleep".to_owned()
        } else {
            "off-stage".to_owned()
        };
        rows.push((branch.clone(), detail, branch == focused));
    }
    rows
}

fn char_to_byte(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

/// Splits a command line into whitespace-separated tokens, supporting quoted
/// strings for paths or labels with spaces.
pub fn tokenize(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => {
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
            }
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Parses a user-supplied literal for declared parameter `name` against `session`.
pub fn parse_param_value(session: &Session, name: &str, raw: &str) -> Result<Value, String> {
    let s = raw.trim();
    let parsed = if s.eq_ignore_ascii_case("true") {
        Value::Bool(true)
    } else if s.eq_ignore_ascii_case("false") {
        Value::Bool(false)
    } else if s.contains(',') {
        let parts: Result<Vec<f32>, _> = s
            .trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']')
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect();
        let nums = parts.map_err(|_| format!("invalid vector value `{raw}` for `{name}`"))?;
        match nums.as_slice() {
            [x, y] => Value::Vec2([*x, *y]),
            [x, y, z] => Value::Vec3([*x, *y, *z]),
            [x, y, z, w] => Value::Vec4([*x, *y, *z, *w]),
            _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 floats")),
        }
    } else if let Ok(i) = s.parse::<i32>()
        && !s.contains('.')
    {
        Value::Int(i)
    } else if let Ok(f) = s.parse::<f32>() {
        Value::Float(f)
    } else {
        return Err(format!(
            "cannot parse `{raw}` as a value for param `{name}`"
        ));
    };

    if let Some(decl) = session
        .graph()
        .and_then(|g| g.params.iter().find(|p| p.name == name))
    {
        parsed.shaped_like(&decl.default).ok_or_else(|| {
            format!(
                "param `{name}` is of type {}; `{raw}` does not match",
                decl.ty
            )
        })
    } else {
        Ok(parsed)
    }
}

fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * 1024 * 1024;
    if bytes >= GB {
        format!("{:.2} gb", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} mb", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} kb", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} b")
    }
}

#[cfg(feature = "documents")]
fn format_domain_compact(domain: entelechy_kernel::Domain) -> String {
    match domain {
        entelechy_kernel::Domain::Rows(n) => format!("Rows({n})"),
        entelechy_kernel::Domain::Grid(w, h) => format!("Grid({w}x{h})"),
        entelechy_kernel::Domain::Volume(w, h, d) => format!("Volume({w}x{h}x{d})"),
    }
}

#[cfg(feature = "documents")]
fn describe_external_field(session: &Session, name: &str) -> Option<String> {
    let handle = session.external(name)?;
    let host = session.runtime().host();
    let schema = host.schema(handle).ok()?;
    let domain = host.domain(handle).ok()?;
    let bytes = host
        .field_bytes(handle)
        .map(|b| b.host.max(b.device))
        .unwrap_or(0);
    Some(format!(
        "input {name} · {} {} · {}",
        format_domain_compact(domain),
        schema.describe(),
        format_bytes(bytes)
    ))
}

#[cfg(feature = "documents")]
fn format_element_words(schema: &entelechy_kernel::Schema, words: &[u32]) -> String {
    let mut parts = Vec::new();
    let mut idx = 0usize;
    for scalar in schema.scalars() {
        let w_len = scalar.words();
        if idx + w_len > words.len() {
            break;
        }
        let formatted = match scalar {
            entelechy_kernel::Scalar::Float => {
                format!("{:.4}", f32::from_bits(words[idx]))
            }
            entelechy_kernel::Scalar::Int => format!("{}", words[idx] as i32),
            entelechy_kernel::Scalar::Bool => {
                if words[idx] != 0 {
                    "true".to_owned()
                } else {
                    "false".to_owned()
                }
            }
            entelechy_kernel::Scalar::Double => {
                let bits = u64::from(words[idx]) | (u64::from(words[idx + 1]) << 32);
                format!("{:.4}", f64::from_bits(bits))
            }
            entelechy_kernel::Scalar::Long => {
                let bits = u64::from(words[idx]) | (u64::from(words[idx + 1]) << 32);
                format!("{}", bits as i64)
            }
        };
        parts.push(formatted);
        idx += w_len;
        if parts.len() >= 8 {
            if idx < words.len() {
                parts.push("...".to_owned());
            }
            break;
        }
    }
    if parts.len() == 1 {
        parts.remove(0)
    } else {
        format!("({})", parts.join(", "))
    }
}

#[cfg(feature = "documents")]
fn inspect_typed_field(
    session: &mut Session,
    handle: entelechy_kernel::Handle,
    label: &str,
) -> Result<DispatchResult, String> {
    let bytes = session
        .runtime()
        .host()
        .field_bytes(handle)
        .map(|b| b.host.max(b.device))
        .unwrap_or(0);
    let data = session.field(handle).map_err(|e| e.to_string())?;
    let domain = data.domain();
    let schema = data.schema();
    let summary = entelechy_session::summary::summarize(data);
    let mut rows = Vec::new();
    for (idx, col) in summary.scalars.iter().take(16).enumerate() {
        let min_s = col
            .min
            .map(|(v, _)| format!("{v:.4}"))
            .unwrap_or_else(|| "-".to_owned());
        let max_s = col
            .max
            .map(|(v, _)| format!("{v:.4}"))
            .unwrap_or_else(|| "-".to_owned());
        let mean_s = col
            .mean
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "-".to_owned());
        let mut detail = format!("min {min_s} · max {max_s} · mean {mean_s}");
        if col.nan > 0 || col.inf > 0 {
            detail.push_str(&format!(" · nan {} inf {}", col.nan, col.inf));
        }
        rows.push(PaletteRow {
            primary: format!("ch{idx} [{:?}]", col.scalar),
            detail,
            completion: None,
            quick_exec: None,
            active: false,
        });
    }
    let words = data.values();
    let stride = schema.value_words().max(1);
    let sample_count = domain.count().min(8);
    for i in 0..sample_count {
        let start = i * stride;
        let end = (start + stride).min(words.len());
        if start >= end {
            break;
        }
        rows.push(PaletteRow {
            primary: format!(
                "[{i}]: {}",
                format_element_words(schema, &words[start..end])
            ),
            detail: String::new(),
            completion: None,
            quick_exec: None,
            active: false,
        });
    }
    if domain.count() > sample_count {
        rows.push(PaletteRow {
            primary: format!("... +{} more element(s)", domain.count() - sample_count),
            detail: String::new(),
            completion: None,
            quick_exec: None,
            active: false,
        });
    }
    Ok(DispatchResult::Inspect {
        banner: format!(
            "{label} · {} {} ({} elems · {})",
            format_domain_compact(domain),
            schema.describe(),
            domain.count(),
            format_bytes(bytes)
        ),
        rows,
    })
}

#[cfg(all(test, feature = "documents"))]
mod tests {
    use super::*;
    use entelechy_session::Session;

    fn test_session() -> Session {
        let simple = "\
param gain: Float = 1.0;
node zero: Grid<Float> { domain = vec2(8, 8); }
node acc: kernel {
    requires { field.read; field.write; }
    input prev: Grid<Float> <~ acc.result from zero.result;
    param gain: Float = gain;
    output result: Grid<Float>;
    compute { return sample(prev) + gain; }
}
node pic: kernel {
    requires { field.read; field.write; }
    input a: Grid<Float> <- acc.result;
    output result: Image;
    compute {
        let v = clamp(sample(a) * 0.05, 0.0, 1.0);
        return vec4(v, 0.3, 0.6, 1.0);
    }
}
output result <- pic.result;
";
        let store = std::sync::Arc::new(entelechy_session::Memory::default());
        entelechy_session::Store::write(
            store.as_ref(),
            std::path::Path::new("scene.esn"),
            simple.as_bytes(),
        )
        .unwrap();
        let runtime = Session::runtime_for("jit", Default::default()).expect("jit runtime");
        let mut session = Session::open_in(store, std::path::Path::new("scene.esn"), None, runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "test scene failed: {events:?}");
        session
    }

    #[test]
    fn tokenize_preserves_quoted_paths_and_labels() {
        assert_eq!(
            tokenize("fork dig/v2 main gain=2.5"),
            vec!["fork", "dig/v2", "main", "gain=2.5"]
        );
        assert_eq!(
            tokenize("commit \"first milestone\" "),
            vec!["commit", "first milestone"]
        );
    }

    #[test]
    fn command_palette_drives_fork_pagination_sleep_diff_and_param() {
        let mut session = test_session();
        let mut play = Play::new(|| 0.0);
        let mut pal = CommandPalette::default();

        // Spawn 6 branches via `:fork` and verify layout + pagination + sleep + param.
        pal.open();
        assert!(pal.is_open());
        assert_eq!(
            pal.execute_line("fork dig/a main gain=2.0".into(), &mut session, &mut play),
            CommandOutcome::Handled
        );
        assert!(!pal.is_open(), "action commands close palette with toast");
        assert!(pal.active_toast().is_some());

        for name in ["dig/b", "dig/c", "dig/d", "dig/e"] {
            pal.execute_line(format!("fork {name} main"), &mut session, &mut play);
        }
        pal.execute_line("stage all".into(), &mut session, &mut play);
        pal.execute_line("layout 1".into(), &mut session, &mut play);
        assert_eq!(session.stage_status().page_size, 1);
        assert_eq!(session.stage_status().total_pages, 6);
        pal.execute_line("layout 2".into(), &mut session, &mut play);
        let st = session.stage_status();
        assert_eq!(st.total_branches, 6);
        assert_eq!(st.page_size, 2);
        assert_eq!(st.total_pages, 3);
        assert_eq!(st.page, 0);

        pal.execute_line("page next".into(), &mut session, &mut play);
        assert_eq!(session.stage_status().page, 1);

        // Fuzzy direct branch jump across pages.
        pal.execute_line("dig/e".into(), &mut session, &mut play);
        let st2 = session.stage_status();
        assert_eq!(st2.focused_branch.as_deref(), Some("dig/e"));
        assert_eq!(st2.page, 2);

        // Inspect commands stay open with rows.
        pal.open();
        pal.execute_line("ls".into(), &mut session, &mut play);
        assert!(pal.is_open());
        assert!(pal.render_panel(&session, 1280, 720, 2).is_some());

        // Param mutation and sleep work cleanly.
        pal.execute_line("param gain 4.5".into(), &mut session, &mut play);
        assert_eq!(session.params().get("gain"), Some(&Value::Float(4.5)));
        pal.execute_line("sleep".into(), &mut session, &mut play);

        // Tab autocomplete on commands and branch names.
        pal.open();
        pal.insert_text("fo");
        pal.complete(&session);
        assert!(
            pal.input.starts_with("focus ") || pal.input.starts_with("fork "),
            "expected Tab completion, got `{}`",
            pal.input
        );

        // Inspection commands: diff, tree, mem, help, and open path routing.
        pal.execute_line("diff main dig/a".into(), &mut session, &mut play);
        assert!(pal.is_open());
        pal.execute_line("tree".into(), &mut session, &mut play);
        assert!(pal.is_open());
        pal.execute_line("mem".into(), &mut session, &mut play);
        assert!(pal.is_open());
        pal.execute_line("help".into(), &mut session, &mut play);
        assert!(pal.is_open());
        assert_eq!(
            pal.execute_line("open examples/voxel".into(), &mut session, &mut play),
            CommandOutcome::OpenPath(PathBuf::from("examples/voxel"))
        );

        // Atom Pen command palette controls (`:pen`).
        pal.execute_line("pen gold".into(), &mut session, &mut play);
        assert!(play.pen_active());
        assert_eq!(
            play.pen_color(),
            entelechy_session::play::attention::PenColor::Gold
        );
        let pt =
            entelechy_session::play::attention::AttentionPoint::from_output(4.0, 4.0, (8, 8), true);
        play.pen_begin_at(pt, Some("dig/e".into()));
        let _ = play.pen_end();
        assert_eq!(play.attention().strokes().len(), 1);
        pal.execute_line("pen undo".into(), &mut session, &mut play);
        assert!(play.attention().strokes().is_empty());
        pal.execute_line("pen off".into(), &mut session, &mut play);
        assert!(!play.pen_active());

        // Merge + drop + quit.
        pal.execute_line("merge dig/a main".into(), &mut session, &mut play);
        pal.execute_line("drop dig/b".into(), &mut session, &mut play);
        assert_eq!(
            pal.execute_line("quit".into(), &mut session, &mut play),
            CommandOutcome::Quit
        );
    }

    #[cfg(feature = "documents")]
    #[test]
    fn command_palette_trust_and_fork_on_verified_pq_capsule() {
        use entelechy_session::Store;
        use entelechy_session::capsule::SandboxPolicy;
        use entelechy_session::pq::{PqKeyPair, SuiteId};
        use std::sync::Arc;

        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/cmd_pq/scene.esn");
        let kern = PathBuf::from("/virtual/cmd_pq/kernels/k.ent");
        mem.write(
            &kern,
            b"kernel cmdpq.k@1 {\n  requires { field.write; }\n  output out: Image;\n  compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n}\n",
        )
        .unwrap();
        mem.write(
            &root,
            b"use \"kernels/k.ent\";\nnode n: cmdpq.k@1 { domain = vec2(4, 4); }\noutput main <- n.out;\n",
        )
        .unwrap();
        let built = Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut src_session = Session::open_in(mem, &root, None, built.runtime);
        let _ = src_session.sync();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x99; 48]);
        let capsule = src_session
            .pack_capsule(Some("PQ Cmd Test"), None, true, true, Vec::new(), &kp)
            .unwrap();
        let wire = capsule.encode();

        let mut loaded = Session::open_capsule(
            &wire,
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
            false,
            &SandboxPolicy::zero_trust(),
        )
        .unwrap();
        let mut play = Play::new(|| 0.0);
        let mut pal = CommandPalette::default();

        // `:trust` opens inspect rows showing verified NIST FIPS 204 provenance.
        pal.open();
        assert_eq!(
            pal.execute_line("trust".into(), &mut loaded.session, &mut play),
            CommandOutcome::Handled
        );
        assert!(pal.is_open());
        let rows = pal.output_rows.as_ref().expect("trust rows");
        assert!(
            rows.iter()
                .any(|r| r.primary == "signature" && r.detail.contains("NIST FIPS 204"))
        );
        assert!(
            rows.iter()
                .any(|r| r.primary == "sandbox" && r.detail.contains("zero-trust"))
        );
        assert!(pal.render_panel(&loaded.session, 1280, 720, 2).is_some());

        // `:capsule` is refused while viewing a read-only capsule until forked.
        pal.open();
        assert_eq!(
            pal.execute_line(
                "capsule child.entc key.pqkey".into(),
                &mut loaded.session,
                &mut play
            ),
            CommandOutcome::Handled
        );
        assert!(
            pal.feedback
                .as_ref()
                .is_some_and(|(msg, is_err)| *is_err && msg.contains(":fork")),
            "expected :fork hint, got {:?}",
            pal.feedback
        );

        // `:fork my-remix` emits ForkCapsule so WindowRunner switches into live overlay.
        assert_eq!(
            pal.execute_line("fork my-remix".into(), &mut loaded.session, &mut play),
            CommandOutcome::ForkCapsule(Some("my-remix".into()))
        );

        // Once forked into a live editable session, `:capsule` emits PackCapsule
        // and `:trust` surfaces the parent lineage and re-sign action.
        let parent_hash = loaded.session.capsule_trust().unwrap().world_hash;
        src_session.set_forked_from(Some(parent_hash));
        pal.open();
        assert_eq!(
            pal.execute_line("trust".into(), &mut src_session, &mut play),
            CommandOutcome::Handled
        );
        let fork_rows = pal.output_rows.as_ref().expect("fork trust rows");
        assert!(fork_rows.iter().any(|r| r.primary == "forked-from"));
        assert!(fork_rows.iter().any(|r| r.primary == "re-sign"));

        assert_eq!(
            pal.execute_line(
                "capsule remix.entc creator.pqkey My Remix".into(),
                &mut src_session,
                &mut play
            ),
            CommandOutcome::PackCapsule {
                out: PathBuf::from("remix.entc"),
                key: PathBuf::from("creator.pqkey"),
                title: Some("My Remix".into()),
            }
        );

        // Swapped extensions produce a crisp error rather than failing later.
        pal.open();
        assert_eq!(
            pal.execute_line(
                "capsule creator.pqkey remix.entc".into(),
                &mut src_session,
                &mut play
            ),
            CommandOutcome::Handled
        );
        assert!(
            pal.feedback
                .as_ref()
                .is_some_and(|(msg, is_err)| *is_err && msg.contains(".entc"))
        );
    }

    #[cfg(feature = "documents")]
    #[test]
    fn command_palette_data_lists_previews_and_completes_csv_inputs() {
        use entelechy_session::Store;
        use std::sync::Arc;

        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/data_cmd/scene.esn");
        let csv = PathBuf::from("/virtual/data_cmd/data/stats.csv");
        mem.write(&csv, b"hp,atk\n100,12\n250,35\n").unwrap();
        mem.write(
            &root,
            b"struct Stat { hp: Int; atk: Int; }\n\
              input stats: Rows<Stat> = \"data/stats.csv\";\n\
              node n: kernel {\n\
                requires { field.read; field.write; }\n\
                input s: Rows<Stat> <- stats;\n\
                output out: Image;\n\
                domain = vec2(2, 2);\n\
                compute { let v = clamp(float(at(s, 0).hp) / 255.0, 0.0, 1.0); return vec4(v, 0.2, 0.3, 1.0); }\n\
              }\n\
              output result <- n.out;\n",
        )
        .unwrap();
        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_in(mem, &root, None, runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "data scene failed: {events:?}");

        let mut play = Play::new(|| 0.0);
        let mut pal = CommandPalette::default();

        // `:data` lists declared editable data inputs in SESSION console and F1 palette.
        let listed = pal.execute_for_console(":data", &mut session, &mut play);
        assert!(
            listed
                .lines
                .iter()
                .any(|(l, err)| !*err && l.contains("data/stats.csv")),
            "expected data/stats.csv in `:data` output: {:?}",
            listed.lines
        );

        // `:data stats.csv` previews numbered rows (`L1:`, `L2:`, `L3:`).
        let preview = pal.execute_for_console(":data stats.csv", &mut session, &mut play);
        assert!(
            preview
                .lines
                .iter()
                .any(|(l, err)| !*err && l.contains("L1: hp,atk")),
            "expected L1 header preview: {:?}",
            preview.lines
        );
        assert!(
            preview
                .lines
                .iter()
                .any(|(l, err)| !*err && l.contains("L3: 250,35")),
            "expected L3 row preview: {:?}",
            preview.lines
        );

        // Autocomplete after `data ` suggests `data data/stats.csv`.
        let sug = pal.suggest_with_agents("data ", &session, &[]);
        assert!(
            sug.iter().any(|r| r.primary == "data data/stats.csv"),
            "expected autocomplete for data/stats.csv: {sug:?}"
        );

        // Live node Typed Field inspection (`:data n`) and baking (`:bake n data/baked.field`).
        let ctx = entelechy_kernel::Context::default();
        session.evaluate(&ctx).unwrap();
        let node_view = pal.execute_for_console(":data n", &mut session, &mut play);
        assert!(
            node_view
                .lines
                .iter()
                .any(|(l, err)| !*err && l.contains("Grid(2x2)") && l.contains("node n.out")),
            "expected Typed Field node summary: {:?}",
            node_view.lines
        );
        let baked = pal.execute_for_console(":bake n data/baked.field", &mut session, &mut play);
        assert!(
            baked
                .lines
                .iter()
                .any(|(l, err)| !*err && l.contains("baked n -> data/baked.field")),
            "expected bake confirmation: {:?}",
            baked.lines
        );
        let bake_sug = pal.suggest_with_agents("bake ", &session, &[]);
        assert!(
            bake_sug.iter().any(|r| r.primary == "bake n data/n.field"),
            "expected bake autocomplete: {bake_sug:?}"
        );
    }

    #[cfg(feature = "documents")]
    #[test]
    fn command_palette_lock_and_adopt_roundtrip() {
        use entelechy_session::Store;
        use std::path::Path;
        use std::sync::Arc;

        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/lock_cmd/scene.esn");
        mem.write(
            &root,
            b"param gain: Float = 0.25;\n\
              node paint: kernel {\n\
                requires { field.write; time.read; }\n\
                param g: Float = gain;\n\
                output result: Image;\n\
                domain = vec2(16, 16);\n\
                compute { return vec4(clamp(g + 0.1 * time(), 0.0, 1.0), 0.3, 0.5, 1.0); }\n\
              }\n\
              output result <- paint.result;\n",
        )
        .unwrap();
        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session =
            Session::open_in(Arc::clone(&mem) as Arc<dyn Store>, &root, None, runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "lock scene failed: {events:?}");

        let mut play = Play::new(|| 0.0);
        let mut pal = CommandPalette::default();

        // Override live param, then one-click `:lock smoke`.
        let tuned = pal.execute_for_console(":param gain 0.6", &mut session, &mut play);
        assert!(tuned.lines.iter().all(|(_, err)| !*err));

        let locked = pal.execute_for_console(":lock smoke", &mut session, &mut play);
        assert!(
            locked.lines.iter().any(|(l, err)| !*err
                && l.contains("locked tests/smoke.replay")
                && l.contains("verified")),
            "expected verified lock confirmation: {:?}",
            locked.lines
        );

        // The locked replay lives in the active store, parses, includes the live param,
        // and is discovered by `project_documents` (so `:save` & `:capsule` carry it).
        let replay_path = PathBuf::from("/virtual/lock_cmd/tests/smoke.replay");
        let text =
            String::from_utf8(mem.read(&replay_path).expect("tests/smoke.replay written")).unwrap();
        assert!(
            text.contains("scene ../scene.esn"),
            "missing scene directive:\n{text}"
        );
        assert!(
            text.contains("param gain 0.6"),
            "missing overridden param:\n{text}"
        );
        assert!(
            text.contains("expect "),
            "missing pixel/count checks:\n{text}"
        );
        let snap = session.project_documents(false).unwrap();
        assert!(
            snap.documents
                .iter()
                .any(|d| d.relative == "tests/smoke.replay"),
            "project_documents must include locked replay"
        );

        // Verify replay runs cleanly from scratch via `replay::run_in`.
        let parsed =
            entelechy_session::replay::parse(&text, Path::new("/virtual/lock_cmd/tests")).unwrap();
        let verify_rt = Session::runtime_for("cpu", Default::default()).unwrap();
        let outcome = entelechy_session::replay::run_in(
            &parsed,
            Arc::clone(&mem) as Arc<dyn Store>,
            verify_rt,
        )
        .unwrap();
        assert!(
            outcome.failures.is_empty(),
            "replay failures: {:?}",
            outcome.failures
        );
        assert!(
            outcome.checks >= 2,
            "expected multiple checks, got {}",
            outcome.checks
        );

        // Also test `:adopt` via CommandPalette from a spawned universe with a `.ent` kernel.
        let sum = session
            .universe_spawn(UniverseSpawnRequest {
                name: "lab".into(),
                text: Some(
                    "use \"kernels/accent.ent\";\nnode a: lab.accent@1 { domain = vec2(8, 8); }\noutput result <- a.result;\n"
                        .into(),
                ),
                documents: vec![(
                    PathBuf::from("kernels/accent.ent"),
                    "kernel lab.accent@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.8, 0.2, 0.4, 1.0); }\n}\n"
                        .into(),
                )],
                ..UniverseSpawnRequest::default()
            })
            .unwrap();
        assert_eq!(sum.branches, vec!["lab"]);

        let adopted =
            pal.execute_for_console(":adopt lab kernels/accent.ent", &mut session, &mut play);
        assert!(
            adopted.lines.iter().any(|(l, err)| !*err
                && l.contains("adopted 1 file(s) from lab -> main")
                && l.contains("kernels/accent.ent")),
            "expected adopt confirmation: {:?}",
            adopted.lines
        );
        assert!(
            mem.kind(Path::new("/virtual/lock_cmd/kernels/accent.ent"))
                .is_some()
        );
    }
}
