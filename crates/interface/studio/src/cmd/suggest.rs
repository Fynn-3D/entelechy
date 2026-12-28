//! Autocomplete and live suggestion generation for the command palette.

use std::collections::BTreeSet;

use entelechy_kernel::Value;
use entelechy_session::Session;

use super::tools::{collect_branch_rows, command_completion, is_zero_arg_command, tokenize};
#[cfg(feature = "documents")]
use super::tools::{describe_external_field, format_bytes};
use super::{COMMANDS, CommandPalette, CommandSuggestion, PaletteRow};

impl CommandPalette {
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
                let norm = entelechy_stage::attention::normalize_agent_name(agent);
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

    pub(super) fn suggestions(&self, session: &Session) -> Vec<PaletteRow> {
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
                (
                    r#"{"op":"solve","constraints":[""],"universes":8,"keep_branches":true}"#,
                    "Multiverse x Adjoint constraint solve",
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
            | "save" | "step" | "compare" | "wipe" | "ab" => {
                let safe_quick = matches!(
                    cmd.as_str(),
                    "focus" | "checkout" | "co" | "sleep" | "diff" | "compare" | "wipe" | "ab"
                );
                let mut out = Vec::new();
                if matches!(cmd.as_str(), "compare" | "wipe" | "ab") && prefix_tokens.len() == 1 {
                    for &(sub, desc) in &[
                        ("swap", "swap left (A) and right (B) comparison universes"),
                        ("off", "close live A/B wipe curtain"),
                    ] {
                        if sub.starts_with(&needle) {
                            out.push(PaletteRow {
                                primary: format!("{base} {sub}"),
                                detail: desc.to_owned(),
                                completion: Some(format!("{base} {sub}")),
                                quick_exec: Some(format!("{base} {sub}")),
                                active: false,
                            });
                        }
                    }
                }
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
                    (
                        "overlay",
                        "integrated overlay docking: Player stays 100% full-viewport (default)",
                    ),
                    (
                        "split",
                        "2-pane split docking: inset Player cleanly beside docked Studio",
                    ),
                    ("max", "toggle full-window maximized Studio Inspector"),
                    (
                        "soul",
                        "Abyssal Soul-Black + Royal Ultraviolet Amethyst skin",
                    ),
                    ("dark", "Obsidian Dark Glass + Solar-Gold theme skin"),
                    (
                        "anime",
                        "Jet-Black Ink + Neon Sakura-Crimson & Cyber-Cyan skin",
                    ),
                    (
                        "blender",
                        "Classic Blender 2.7x Neutral Gray + Selection Orange skin",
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
                        "labels",
                        "show or hide node names across all 4 graph modes (hover always shows)",
                    ),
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
            "solve" => {
                let mut out = Vec::new();
                const OPTS: &[(&str, &str, bool)] = &[
                    ("u=8", "explore 8 Halton parallel universes", false),
                    ("min=", "minimize scalar objective expression", false),
                    ("steps=8", "checkpointed multi-frame BPTT horizon", false),
                    (
                        "keep",
                        "save distinct solution basins as Multiverse branches",
                        false,
                    ),
                    (
                        "apply",
                        "atomically apply winning params / CoW-merge winner",
                        false,
                    ),
                    ("clear", "dismiss active Solve Basin Card in SESSION", true),
                ];
                for &(opt, desc, quick) in OPTS {
                    if needle.is_empty() || opt.starts_with(&needle) {
                        let comp = format!("{base} {opt}");
                        out.push(PaletteRow {
                            primary: opt.to_owned(),
                            detail: desc.to_owned(),
                            completion: Some(comp.clone()),
                            quick_exec: (quick && prefix_tokens.len() == 1).then_some(comp),
                            active: false,
                        });
                    }
                }
                if let Some(graph) = session.graph() {
                    for p in &graph.params {
                        if p.name.to_ascii_lowercase().contains(&needle) {
                            let comp = format!("{base} {}", p.name);
                            out.push(PaletteRow {
                                primary: p.name.clone(),
                                detail: format!("scene param ({})", p.ty),
                                completion: Some(comp),
                                quick_exec: None,
                                active: session.params().contains_key(&p.name),
                            });
                        }
                    }
                }
                out
            }
            "dock" => {
                const DOCKS: &[(&str, &str)] = &[
                    ("bottom", "dock Inspector to bottom edge (default)"),
                    ("right", "dock Inspector to right edge"),
                    ("left", "dock Inspector to left edge"),
                    ("float", "detach Inspector as a movable floating panel"),
                    (
                        "overlay",
                        "integrated overlay docking: Player stays 100% full-viewport (default)",
                    ),
                    (
                        "split",
                        "2-pane split docking: inset Player cleanly beside docked Studio",
                    ),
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
            "fullscreen" | "fs" => {
                const MODES: &[(&str, &str)] = &[
                    ("on", "enter borderless fullscreen Player (f11)"),
                    ("off", "restore windowed Player (f11)"),
                ];
                MODES
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("fullscreen {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("fullscreen {t}")),
                        quick_exec: Some(format!("fullscreen {t}")),
                        active: false,
                    })
                    .collect()
            }
            "theme" | "skin" => {
                const THEMES: &[(&str, &str)] = &[
                    (
                        "soul",
                        "Abyssal Soul-Black + Royal Ultraviolet Amethyst (default)",
                    ),
                    ("dark", "Obsidian Dark Glass + Solar-Gold"),
                    ("anime", "Jet-Black Ink + Neon Sakura-Crimson & Cyber-Cyan"),
                    (
                        "blender",
                        "Classic Blender 2.7x Neutral Gray + Selection Orange & Steel Blue",
                    ),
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
            "opacity" | "alpha" => {
                const LEVELS: &[(&str, &str)] = &[
                    ("0", "full transparent backdrop over live Player"),
                    ("20", "sheer seamless ghost veil (default)"),
                    ("50", "balanced translucent overlay"),
                    ("80", "deep seamless dark glass"),
                    ("100", "solid studio backdrop"),
                ];
                LEVELS
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("opacity {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("opacity {t}")),
                        quick_exec: Some(format!("opacity {t}")),
                        active: false,
                    })
                    .collect()
            }
            "backdrop" | "bg" => {
                const MODES: &[(&str, &str)] = &[
                    (
                        "fit",
                        "smoothly reset Player backdrop to 100% Fit (Alt+Home)",
                    ),
                    ("1:1", "view crisp 1:1 native scene pixels (Alt+1)"),
                    ("50%", "zoom Player backdrop out to 50%"),
                    ("200%", "inspect Player backdrop at 200%"),
                    ("400%", "pixel-inspect Player backdrop at 400%"),
                ];
                MODES
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("backdrop {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("backdrop {t}")),
                        quick_exec: Some(format!("backdrop {t}")),
                        active: false,
                    })
                    .collect()
            }
            "prove" | "proof" | "opt" | "egraph" => {
                let mut rows = Vec::new();
                if let Some(graph) = session.graph() {
                    for node in &graph.nodes {
                        let id = node.id.to_string();
                        if id.to_ascii_lowercase().contains(&needle) {
                            rows.push(PaletteRow {
                                primary: format!("{base} {id}"),
                                detail: format!("kernel {}", node.kernel),
                                completion: Some(format!("{base} {id}")),
                                quick_exec: Some(format!("{base} {id}")),
                                active: false,
                            });
                        }
                    }
                }
                rows
            }
            "probe" | "eyedrop" | "pixel" => {
                const MODES: &[(&str, &str)] = &[
                    ("on", "arm live HDR pixel probe over Player canvas (Alt+I)"),
                    ("off", "disable pixel probe (zero GPU readbacks)"),
                    ("unlock", "release pinned pixel back to live cursor hover"),
                ];
                MODES
                    .iter()
                    .filter(|(t, _)| t.starts_with(&needle))
                    .map(|(t, d)| PaletteRow {
                        primary: format!("probe {t}"),
                        detail: (*d).to_owned(),
                        completion: Some(format!("probe {t}")),
                        quick_exec: Some(format!("probe {t}")),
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
}
