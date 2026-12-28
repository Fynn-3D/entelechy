//! Interactive tmux/Vim-style Command Palette (`cmd`) for `entelechy-player`.
//!
//! Summoned via `F1`, `Cmd/Ctrl+K`, or `Cmd/Ctrl+P`, this palette provides
//! single-keystroke control over 32+ parallel universes (fuzzy jump, paginated
//! stage layouts, namespace staging, low-VRAM dormancy, semantic diffs, fork,
//! spawn, batch step, atomic merge, disk save) as well as live scene controls
//! (`param`, `mem`, `open`, `pause`, `reset`, `hud`, `quit`), rendered into the
//! existing Obsidian + Solar-Gold HUD overlay with zero extra render passes.

mod dispatch;
mod multiverse;
mod suggest;
#[cfg(all(test, feature = "documents"))]
mod tests;
mod tools;

use std::path::PathBuf;
use std::time::Duration;

use entelechy_kernel::clock::{Moment, now as clock_now};

use entelechy_session::Session;
use entelechy_stage::hud;

use tools::char_to_byte;
pub use tools::{parse_param_value, tokenize};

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
        usage: "open [path|world.entc|ent://hash|url]",
        summary: "open a .esn scene, .entc PQ capsule, ent:// hash, URL, replay, or file picker",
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
        usage: "inspector [capsule|graph|debug|session|bottom|right|left|float|overlay|split|max]",
        summary: "toggle, switch tab/graph layout, or dock/blend Studio Inspector (f12)",
    },
    CommandSpec {
        name: "graph",
        usage: "graph [nebula|ring|flow|seed|fit|labels|params|kernel]",
        summary: "open Houdini Graph tab, switch layout, toggle node labels, or inspect Kernel code",
    },
    CommandSpec {
        name: "dock",
        usage: "dock [bottom|right|left|float|overlay|split|max]",
        summary: "dock Studio Inspector (overlay full-viewport or 2-pane split), float, or maximize",
    },
    CommandSpec {
        name: "fullscreen",
        usage: "fullscreen [on|off]",
        summary: "toggle borderless fullscreen Player with integrated Studio (f11)",
    },
    CommandSpec {
        name: "theme",
        usage: "theme [soul|dark|anime|blender]",
        summary: "switch Studio Inspector & Node Graph skin (soul, dark, anime, blender 2.7x)",
    },
    CommandSpec {
        name: "opacity",
        usage: "opacity [0..100]",
        summary: "adjust Studio glass translucency percentage (or omit to reset to 20% default)",
    },
    CommandSpec {
        name: "backdrop",
        usage: "backdrop [fit|1:1|reset|<pct>]",
        summary: "pan/zoom Player backdrop view (Alt+Mid-Drag pan, Alt+Wheel zoom, Alt+Home reset)",
    },
    CommandSpec {
        name: "probe",
        usage: "probe [on|off|unlock]",
        summary: "toggle live HDR Pixel / Field Probe over Player canvas (Alt+I)",
    },
    CommandSpec {
        name: "compare",
        usage: "compare [branch_b | branch_a branch_b | swap | off | <pct>]",
        summary: "live Multiverse A/B wipe curtain comparison over Player viewport",
    },
    CommandSpec {
        name: "prove",
        usage: "prove [node]",
        summary: "prove static finiteness, div0-safety & output bounds on a node or whole graph",
    },
    CommandSpec {
        name: "opt",
        usage: "opt [node]",
        summary: "E-Graph optimize a node's Kernel with formal equivalence proof & atomic hot-swap",
    },
    CommandSpec {
        name: "solve",
        usage: "solve <c1>[; <c2>] [min=<expr>] [u=<1..64>] [steps=<T>] [keep] [apply]",
        summary: "bidirectional constraint & Multiverse x Adjoint global-local solver",
    },
    CommandSpec {
        name: "fork",
        usage: "fork [name] [from] [k=v...]",
        summary: "CoW-fork a universe, or fork a PQ capsule into a live editable world",
    },
    CommandSpec {
        name: "capsule",
        usage: "capsule [out.entc [key.pqkey|auto] [title]]",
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
        let explicit_strokes = entelechy_stage::attention::extract_stroke_refs(&text);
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
        let explicit_strokes = entelechy_stage::attention::extract_stroke_refs(&text);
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
        let explicit_strokes = entelechy_stage::attention::extract_stroke_refs(&text);
        return Some(ParsedMention {
            target: "agent".to_owned(),
            text,
            explicit_strokes,
        });
    }
    let target = entelechy_stage::attention::normalize_agent_name(ident);
    let text = after.trim().to_owned();
    let explicit_strokes = entelechy_stage::attention::extract_stroke_refs(&text);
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
    /// Toggle or explicitly set OS/browser fullscreen on the host Player window.
    ToggleFullscreen(Option<bool>),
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

/// Interactive command-palette state owned by `WindowRunner`.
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
    toast: Option<(String, bool, Option<Moment>)>,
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
        self.toast = Some((message.into(), is_error, clock_now()));
        self.bump();
    }

    /// Expires stale toast notifications; returns whether an active toast remains.
    pub fn tick_toast(&mut self) -> bool {
        if let Some((_, _, at)) = &self.toast
            && at.is_some_and(|t| t.elapsed() >= TOAST_TTL)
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
        if at.is_none_or(|t| t.elapsed() < TOAST_TTL) {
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
}
