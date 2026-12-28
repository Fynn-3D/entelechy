//! Parameter, data/field inspection, bake, lock, memory, pen, and help commands.

use std::collections::BTreeSet;

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::Play;

use super::dispatch::DispatchResult;
use super::{COMMANDS, CommandPalette, PaletteRow};

impl CommandPalette {
    pub(super) fn cmd_param(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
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
    pub(super) fn cmd_data(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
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
    pub(super) fn cmd_data(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`data` requires a document-backed player build".into())
    }

    #[cfg(feature = "documents")]
    pub(super) fn cmd_bake(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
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
    pub(super) fn cmd_bake(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`bake` requires a document-backed player build".into())
    }

    #[cfg(feature = "documents")]
    pub(super) fn cmd_lock(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let name = args.first().map(String::as_str);
        let res = session.lock_replay(name)?;
        Ok(DispatchResult::Done(format!(
            "locked {} ({} checks · {} frames · verified)",
            res.relative, res.checks, res.frames
        )))
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn cmd_lock(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`lock` requires a document-backed player build".into())
    }

    pub(super) fn cmd_mem(&self, session: &mut Session) -> Result<DispatchResult, String> {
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

    pub(super) fn cmd_pen(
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
                if let Some(color) = entelechy_stage::attention::PenColor::parse(other) {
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

    pub(super) fn cmd_help(&self, args: &[String]) -> Result<DispatchResult, String> {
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

pub(super) fn is_zero_arg_command(name: &str) -> bool {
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
            | "fullscreen"
            | "help"
            | "quit"
    )
}

pub(super) fn command_completion(name: &str) -> String {
    match name {
        "ls" | "tree" | "grid" | "live" | "frozen" | "mem" | "pause" | "reset" | "debug"
        | "hud" | "trust" | "serve" | "stop" | "inspector" | "graph" | "dock" | "fullscreen"
        | "backdrop" | "probe" | "compare" | "prove" | "opt" | "help" | "quit" => name.to_owned(),
        _ => format!("{name} "),
    }
}

pub(super) fn collect_branch_rows(session: &Session, focused: &str) -> Vec<(String, String, bool)> {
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

pub(super) fn char_to_byte(s: &str, char_idx: usize) -> usize {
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
    let decl = session
        .graph()
        .and_then(|g| g.params.iter().find(|p| p.name == name));
    if let Some(pct_str) = s.strip_suffix('%')
        && let Ok(pct) = pct_str.trim().parse::<f64>()
        && pct.is_finite()
    {
        return match decl.map(|d| &d.default) {
            Some(Value::Float(_)) | None => Ok(Value::Float((pct / 100.0) as f32)),
            Some(Value::Double(_)) => Ok(Value::Double(pct / 100.0)),
            Some(_) => Err(format!("percent `{raw}` does not match `{name}` type")),
        };
    }
    if let Some(deg_str) = s.strip_suffix('°').or_else(|| s.strip_suffix("deg"))
        && let Ok(deg) = deg_str.trim().parse::<f64>()
        && deg.is_finite()
    {
        return match decl.map(|d| &d.default) {
            Some(Value::Float(_)) | None => Ok(Value::Float(deg as f32)),
            Some(Value::Double(_)) => Ok(Value::Double(deg)),
            Some(_) => Err(format!("angle `{raw}` does not match `{name}` type")),
        };
    }
    if let Some(hex) = s.strip_prefix('#') {
        let bytes = hex.as_bytes();
        let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
            let h = (hi as char).to_digit(16)? as u8;
            let l = (lo as char).to_digit(16)? as u8;
            Some((h << 4) | l)
        };
        let round3 = |u: u8| (f32::from(u) / 255.0 * 1000.0).round() / 1000.0;
        let rgba = match bytes.len() {
            3 => hex_byte(bytes[0], bytes[0])
                .zip(hex_byte(bytes[1], bytes[1]))
                .zip(hex_byte(bytes[2], bytes[2]))
                .map(|((r, g), b)| [round3(r), round3(g), round3(b), 1.0]),
            6 => hex_byte(bytes[0], bytes[1])
                .zip(hex_byte(bytes[2], bytes[3]))
                .zip(hex_byte(bytes[4], bytes[5]))
                .map(|((r, g), b)| [round3(r), round3(g), round3(b), 1.0]),
            8 => hex_byte(bytes[0], bytes[1])
                .zip(hex_byte(bytes[2], bytes[3]))
                .zip(hex_byte(bytes[4], bytes[5]))
                .zip(hex_byte(bytes[6], bytes[7]))
                .map(|(((r, g), b), a)| [round3(r), round3(g), round3(b), round3(a)]),
            _ => None,
        };
        if let Some([r, g, b, a]) = rgba {
            return match decl.map(|d| &d.default) {
                Some(Value::Vec3(_)) | None => Ok(Value::Vec3([r, g, b])),
                Some(Value::Vec4(cur)) => Ok(Value::Vec4([
                    r,
                    g,
                    b,
                    if bytes.len() == 8 { a } else { cur[3] },
                ])),
                Some(Value::DVec3(_)) => Ok(Value::DVec3(Box::new([
                    f64::from(r),
                    f64::from(g),
                    f64::from(b),
                ]))),
                Some(Value::DVec4(cur)) => Ok(Value::DVec4(Box::new([
                    f64::from(r),
                    f64::from(g),
                    f64::from(b),
                    if bytes.len() == 8 {
                        f64::from(a)
                    } else {
                        cur[3]
                    },
                ]))),
                Some(_) => Err(format!("hex color `{raw}` does not match `{name}` type")),
            };
        }
    }
    let parsed = if s.eq_ignore_ascii_case("true") {
        Value::Bool(true)
    } else if s.eq_ignore_ascii_case("false") {
        Value::Bool(false)
    } else if s.contains(',') {
        let inner = s.trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']');
        if matches!(
            decl.map(|d| &d.default),
            Some(Value::LVec2(_) | Value::LVec3(_))
        ) {
            let nums: Vec<i64> = inner
                .split(',')
                .map(|p| p.trim().parse::<i64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid integer vector `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::LVec2([*x, *y]),
                [x, y, z] => Value::LVec3(Box::new([*x, *y, *z])),
                _ => {
                    return Err(format!(
                        "vector value `{raw}` does not match `{name}` length"
                    ));
                }
            }
        } else if matches!(
            decl.map(|d| &d.default),
            Some(Value::DVec2(_) | Value::DVec3(_) | Value::DVec4(_))
        ) {
            let nums: Vec<f64> = inner
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or(())
                })
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid finite vector value `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::DVec2([*x, *y]),
                [x, y, z] => Value::DVec3(Box::new([*x, *y, *z])),
                [x, y, z, w] => Value::DVec4(Box::new([*x, *y, *z, *w])),
                _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 values")),
            }
        } else {
            let nums: Vec<f32> = inner
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or(())
                })
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid finite vector value `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::Vec2([*x, *y]),
                [x, y, z] => Value::Vec3([*x, *y, *z]),
                [x, y, z, w] => Value::Vec4([*x, *y, *z, *w]),
                _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 floats")),
            }
        }
    } else if matches!(decl.map(|d| &d.default), Some(Value::Long(_)))
        && !s.contains('.')
        && let Ok(l) = s.parse::<i64>()
    {
        Value::Long(l)
    } else if let Ok(i) = s.parse::<i32>()
        && !s.contains('.')
    {
        Value::Int(i)
    } else if matches!(decl.map(|d| &d.default), Some(Value::Double(_)))
        && let Ok(d) = s.parse::<f64>()
        && d.is_finite()
    {
        Value::Double(d)
    } else if let Ok(f) = s.parse::<f32>()
        && f.is_finite()
    {
        Value::Float(f)
    } else {
        return Err(format!(
            "cannot parse `{raw}` as a value for param `{name}`"
        ));
    };

    if let Some(decl) = decl {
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

pub(super) fn format_bytes(bytes: u64) -> String {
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
pub(super) fn describe_external_field(session: &Session, name: &str) -> Option<String> {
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
