//! Minimalist 18-tool converged MCP surface for [`LocalMcpHost`].
//!
//! Collapses overlapping Creation Protocol primitives and host lifecycle verbs
//! into 18 orthogonal first-class tools so AI agents get higher tool-selection
//! hit-rate and ~4× lower `tools/list` token overhead, while preserving 100%
//! backward-compatible `tools/call` routing for every raw protocol/extra tool.

use serde_json::{Value as Json, json};

use entelechy_protocol::mcp::{ToolSpec, protocol_tools};

use crate::mcp::LocalMcpHost;

/// Strips keys listed in `drop` from a JSON object clone before forwarding to a
/// strict underlying protocol operation.
fn without_keys(args: &Json, drop: &[&str]) -> Json {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let mut out = serde_json::Map::with_capacity(obj.len());
    for (k, v) in obj {
        if !drop.contains(&k.as_str()) {
            out.insert(k.clone(), v.clone());
        }
    }
    Json::Object(out)
}

/// Returns the 18 orthogonal MCP tools advertised by default on `entelechy mcp`.
pub(crate) fn converged_tools() -> Vec<ToolSpec> {
    let mut proto: std::collections::BTreeMap<&'static str, ToolSpec> =
        protocol_tools().into_iter().map(|t| (t.name, t)).collect();
    let mut delivery: std::collections::BTreeMap<&'static str, ToolSpec> =
        crate::mcp_tools::delivery_tools()
            .into_iter()
            .map(|t| (t.name, t))
            .collect();

    let take_proto = |map: &mut std::collections::BTreeMap<&'static str, ToolSpec>,
                      name: &'static str| {
        map.remove(name)
            .unwrap_or_else(|| panic!("missing protocol tool `{name}`"))
    };
    let take_delivery = |map: &mut std::collections::BTreeMap<&'static str, ToolSpec>,
                         name: &'static str| {
        map.remove(name)
            .unwrap_or_else(|| panic!("missing delivery tool `{name}`"))
    };

    vec![
        stage_tool(),
        compose_tool(),
        frame_tool(),
        take_proto(&mut proto, "param"),
        inspect_tool(),
        take_proto(&mut proto, "status"),
        take_proto(&mut proto, "document"),
        take_proto(&mut proto, "catalog"),
        take_proto(&mut proto, "help"),
        take_proto(&mut proto, "attention"),
        take_proto(&mut proto, "trial"),
        take_proto(&mut proto, "universe"),
        solve_tool(),
        take_proto(&mut proto, "prove"),
        take_delivery(&mut delivery, "replay"),
        crate::mcp_capsule::capsule_tool(),
        take_delivery(&mut delivery, "import"),
        take_delivery(&mut delivery, "export"),
    ]
}

/// Renders the converged default MCP tool table as Markdown for `docs/USAGE.md`.
pub(crate) fn markdown_table() -> String {
    let mut out = String::from("| tool | summary |\n| --- | --- |\n");
    for tool in converged_tools() {
        let summary = tool.description.replace('\n', " ").replace('|', "\\|");
        out.push_str(&format!("| `{}` | {summary} |\n", tool.name));
    }
    out
}

fn stage_tool() -> ToolSpec {
    ToolSpec {
        name: "stage",
        title: "Session & Player Lifecycle",
        description: "Manage live sessions and desktop Player windows: `player` (60 FPS window), `new` (scaffold/RAM project), `open` (`.esn`/`.entc`), `save`, `attach`, `detach`, `sync`, `snapshot`, or `restore`.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["player", "new", "open", "save", "attach", "detach", "sync", "snapshot", "restore"],
                    "description": "Lifecycle action (auto-inferred from args when omitted; `{}` launches `player`)"
                },
                "scene": { "type": "string", "description": "Scene, `.entc`, `ent://`, or project folder" },
                "scenes": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 9, "description": "Up to 9 scenes for split-screen Player stage" },
                "dir": { "type": "string", "description": "Target directory for `new` or `save`" },
                "kind": { "type": "string", "enum": ["picture", "sound", "game"], "description": "Starter template for `new`" },
                "name": { "type": "string", "description": "Project/namespace stem for `new`" },
                "address": { "type": "string", "description": "TCP host:port for `attach`" },
                "backend": { "type": "string", "enum": ["best", "gpu", "jit", "native", "cpu"] },
                "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                "scale": { "type": "number" },
                "fork": { "type": "boolean" },
                "local": { "type": "boolean" },
                "overwrite": { "type": "boolean" },
                "open": { "type": "boolean" },
                "include_published": { "type": "boolean" },
                "close_player": { "type": "boolean" },
                "new_window": { "type": "boolean" },
                "to": { "type": "string" },
                "from": { "type": "string" },
                "snapshot": { "type": "object" },
                "laws": { "type": "string", "enum": ["current", "snapshot"] },
                "structure": { "type": "string", "enum": ["current", "snapshot"] },
                "universe": { "type": "string" }
            },
            "additionalProperties": true
        }),
    }
}

fn compose_tool() -> ToolSpec {
    ToolSpec {
        name: "compose",
        title: "Author, Hot-Swap & Check",
        description: "Atomically edit/write `.ent`/`.esn` documents (with staged `draft` retry), hot-swap live in-memory Kernels (`source`/`sources`), check files (`check`), prepare, or retire a Kernel.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "documents": {
                    "type": "array",
                    "description": "Multi-document atomic batch (`path?`, `text` or `edits`, `expect?`, `from_node?`)",
                    "items": { "type": "object" }
                },
                "path": { "type": "string", "description": "Document path relative to scene (defaults to scene)" },
                "text": { "type": "string", "description": "Whole document text" },
                "edits": {
                    "type": "array",
                    "description": "Targeted edits (`node`|`output`|`param`|`input`|`kernel`|`struct`|`type`|`fn`|`use`, `member?`, `text`|null); omit target key to upsert declarations",
                    "items": { "type": "object" }
                },
                "draft": { "anyOf": [{ "type": "string" }, { "type": "null" }], "description": "Staged draft id from refused compose (null clears)" },
                "expect": { "anyOf": [{ "type": "string" }, { "type": "integer" }], "description": "Expected document version or kernel generation" },
                "reset": { "anyOf": [{ "type": "boolean" }, { "type": "string" }, { "type": "array", "items": { "type": "string" } }], "description": "Reset `<~` state after syncing" },
                "source": { "type": "string", "description": "Live in-memory `.ent` Kernel source (`publish`)" },
                "sources": { "type": "array", "items": { "type": "string" }, "description": "Atomic multi-Kernel in-memory `publish` batch" },
                "persist": { "type": "boolean" },
                "prepare": { "type": "string", "description": "Dry-run compile `.ent` source" },
                "check": { "type": "array", "items": { "type": "string" }, "description": "Statically check `.ent`/`.esn` paths" },
                "ir": { "type": "boolean" },
                "retire": { "type": "string", "description": "Kernel id to retire" },
                "from_node": { "type": "string", "description": "Freeze live node output to `.field`" },
                "port": { "type": "string" },
                "from_output": { "type": "string" },
                "from_input": { "type": "string" },
                "universe": { "type": "string" }
            },
            "additionalProperties": true
        }),
    }
}

fn frame_tool() -> ToolSpec {
    ToolSpec {
        name: "frame",
        title: "Evaluate & Render Frame",
        description: "Apply optional `params`, advance frames, and return native PNG + `visual_diff`; pass `headless: true` to evaluate without PNG, `paused` to pause/seek, or `reset: true` to reset `<~` state.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "params": { "type": "object", "additionalProperties": {}, "description": "Atomic `{param: value}` overrides before rendering" },
                "output": { "type": "string", "description": "Scene picture output name (auto-detected when omitted)" },
                "node": { "type": "string", "description": "Capture or reset a specific node" },
                "port": { "type": "string", "description": "Port of `node` (default `result`)" },
                "headless": { "type": "boolean", "description": "Run `evaluate` without PNG capture" },
                "skip_evaluate": { "type": "boolean", "description": "Peek last rendered frame without stepping" },
                "if_changed": { "type": "boolean", "description": "Skip PNG when identical to prior frame" },
                "paused": { "type": "boolean", "description": "Hold (true) or resume (false) Player clock" },
                "reset": { "type": "boolean", "description": "Reset committed `<~` state" },
                "time": { "type": "number" },
                "steps": { "type": "integer" },
                "dt": { "type": "number" },
                "until": { "type": "string" },
                "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                "scale": { "type": "number" },
                "pointer": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                "down": { "type": "boolean" },
                "buttons": { "type": "array", "items": { "type": "integer" } },
                "keys": { "type": "array", "items": { "type": "integer" } },
                "text": { "type": "string", "description": "Characters typed this frame" },
                "wheel": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                "measure": { "type": "boolean" },
                "settle": { "type": "boolean" },
                "nodes": { "type": "array", "items": { "type": "string" } },
                "universe": { "type": "string" }
            },
            "additionalProperties": true
        }),
    }
}

fn inspect_tool() -> ToolSpec {
    ToolSpec {
        name: "inspect",
        title: "Read, Trace, Graph & Assets",
        description: "Inspect live outputs (`read`: summary/WAV/JSON), trace one element (`trace` / `at`), view scene topology (`graph`), inspect asset files (`file` / `paths`), or list `kernels`/`kernel`/`history`.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["read", "trace", "graph", "file", "kernels", "kernel", "history"],
                    "description": "Inspection mode (auto-inferred: `paths`->file, `at`->trace, `kernel`->kernel, `since`->history, `output`/`node`/`input`->read, `{}`->graph)"
                },
                "output": { "type": "string", "description": "Scene output name" },
                "node": { "type": "string", "description": "Node id to read or trace" },
                "port": { "type": "string", "description": "Node port (default `result`)" },
                "input": { "type": "string", "description": "Scene input name to read" },
                "format": { "type": "string", "enum": ["summary", "png", "wav", "json"], "description": "Read format (`summary` default)" },
                "at": { "anyOf": [{ "type": "integer" }, { "type": "array", "items": { "type": "integer" } }, { "type": "array", "items": { "type": "string" } }], "description": "Element index/coords for `trace` or `file`" },
                "paths": { "type": "array", "items": { "type": "string" }, "description": "Asset file paths to inspect on disk" },
                "head": { "type": "integer", "description": "Leading rows to show for `file`" },
                "histogram": { "type": "boolean", "description": "Discrete value histogram for `file`" },
                "kernel": { "type": "string", "description": "Kernel id for `mode: \"kernel\"`" },
                "generation": { "type": "integer", "description": "Kernel generation number" },
                "since": { "type": "integer", "description": "Revision cursor for `mode: \"history\"`" },
                "alpha": { "type": "boolean", "description": "Keep alpha channel in PNG reads" },
                "universe": { "type": "string" }
            },
            "additionalProperties": true
        }),
    }
}

fn solve_tool() -> ToolSpec {
    ToolSpec {
        name: "solve",
        title: "Gradients & Inverse Solver",
        description: "Compute exact reverse-mode AD / BPTT gradients (`action: \"grad\"` or `wrt`) or solve bidirectional constraints & inverse objectives across Multiverse × Adjoint (`constraints` / `minimize`).".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["solve", "grad"],
                    "description": "Operation (auto-inferred: `grad` when `wrt` is given without `constraints`, else `solve`)"
                },
                "constraints": { "type": "array", "items": { "type": "string" }, "description": "Bidirectional equations/inequalities for `solve`" },
                "pins": { "type": "object", "additionalProperties": { "type": "number" }, "description": "Fixed variable values" },
                "free": { "type": "array", "items": { "type": "string" }, "description": "Free variables to solve" },
                "minimize": { "type": "string", "description": "Objective expression to minimize" },
                "bounds": { "type": "object", "additionalProperties": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 }, "description": "Per-variable `[min, max]` bounds" },
                "output": { "type": "string", "description": "Target output for `grad`" },
                "node": { "type": "string", "description": "Target node for `grad`" },
                "port": { "type": "string", "description": "Target port for `grad`" },
                "field": { "type": "string", "description": "Scalar channel/field to differentiate" },
                "at": { "anyOf": [{ "type": "integer" }, { "type": "array", "items": { "type": "integer" } }], "description": "Element index/coords for `grad`" },
                "wrt": { "type": "array", "items": { "type": "string" }, "description": "Params or node inputs to differentiate with respect to" },
                "steps": { "type": "integer" },
                "dt": { "type": "number" },
                "universes": { "type": "integer", "description": "Parallel exploration universes for `solve`" },
                "refine": { "type": "boolean", "description": "Run local gradient refinement in `solve`" },
                "apply": { "type": "boolean", "description": "Apply solved values to live scene" },
                "universe": { "type": "string" }
            },
            "additionalProperties": true
        }),
    }
}

impl LocalMcpHost {
    /// Unified session/Player lifecycle router for the converged `stage` tool.
    pub(crate) fn call_stage(&mut self, args: &Json) -> Result<Json, Json> {
        let action = match args.get("action").and_then(Json::as_str) {
            Some(a) => a,
            None => {
                if args.get("address").is_some() {
                    "attach"
                } else if args.get("close_player").is_some() {
                    "detach"
                } else if args.get("snapshot").is_some()
                    || args.get("from").is_some()
                    || args.get("laws").is_some()
                {
                    "restore"
                } else if args.get("to").is_some() {
                    "snapshot"
                } else if args.get("overwrite").is_some() || args.get("include_published").is_some()
                {
                    "save"
                } else if args.get("kind").is_some() || args.get("dir").is_some() {
                    "new"
                } else if args.get("scene").is_some()
                    || args.get("fork").is_some()
                    || args.get("local").is_some()
                {
                    "open"
                } else {
                    "player"
                }
            }
        };
        let forwarded = without_keys(args, &["action"]);
        match action {
            "player" => self.call_player(&forwarded),
            "new" => self.call_new(&forwarded),
            "open" => self.call_open(&forwarded),
            "save" => self.call_save(&forwarded),
            "attach" => self.call_attach(&forwarded),
            "detach" => self.call_detach(&forwarded),
            "sync" => self.dispatch_protocol("sync", &forwarded),
            "snapshot" => self.dispatch_protocol("snapshot", &forwarded),
            "restore" => self.dispatch_protocol("restore", &forwarded),
            other => Err(json!({
                "message": format!(
                    "unknown `stage` action `{other}` (expected player, new, open, save, attach, detach, sync, snapshot, or restore)"
                ),
            })),
        }
    }

    /// Unified authoring router for the converged `compose` tool.
    pub(crate) fn call_compose_unified(&mut self, args: &Json) -> Result<Json, Json> {
        if let Some(paths) = args.get("check") {
            let normalized = if paths.is_string() {
                json!([paths])
            } else {
                paths.clone()
            };
            let mut req = json!({ "paths": normalized });
            if let Some(ir) = args.get("ir") {
                req["ir"] = ir.clone();
            }
            return self.call_check(&req);
        }
        if let Some(kernel) = args.get("retire") {
            return self.dispatch_protocol("retire", &json!({ "kernel": kernel }));
        }
        if let Some(source) = args.get("prepare") {
            return self.dispatch_protocol("prepare", &json!({ "source": source }));
        }
        if args.get("source").is_some() || args.get("sources").is_some() {
            return self.dispatch_protocol("publish", args);
        }
        self.dispatch_protocol("compose", args)
    }

    /// Unified evaluation/render router for the converged `frame` tool.
    pub(crate) fn call_frame_unified(&mut self, args: &Json) -> Result<Json, Json> {
        if args.get("paused").is_some() {
            let mut req = serde_json::Map::new();
            for key in ["paused", "time", "step", "universe"] {
                if let Some(v) = args.get(key) {
                    req.insert(key.to_owned(), v.clone());
                }
            }
            return self.dispatch_protocol("pause", &Json::Object(req));
        }
        let reset_requested = args.get("reset").and_then(Json::as_bool) == Some(true);
        if reset_requested {
            let mut req = serde_json::Map::new();
            for key in ["node", "port", "universe"] {
                if let Some(v) = args.get(key) {
                    req.insert(key.to_owned(), v.clone());
                }
            }
            let reset_res = self.dispatch_protocol("reset", &Json::Object(req))?;
            let has_follow_up = args.as_object().is_some_and(|m| {
                m.keys()
                    .any(|k| !matches!(k.as_str(), "reset" | "node" | "port" | "universe"))
            });
            if !has_follow_up {
                return Ok(reset_res);
            }
        }
        if args.get("headless").and_then(Json::as_bool) == Some(true) {
            let universe = args.get("universe").and_then(Json::as_str);
            let measure = args.get("measure").and_then(Json::as_bool).unwrap_or(false);
            let mut applied_params = None;
            if let Some(params_val) = args.get("params") {
                let Some(map) = params_val.as_object() else {
                    return Err(json!({
                        "message": "`params` must be an object mapping param names to values",
                    }));
                };
                if !map.is_empty() {
                    let mut param_req = json!({ "values": params_val });
                    if let Some(u) = universe {
                        param_req["universe"] = json!(u);
                    }
                    let res = self.dispatch_protocol("param", &param_req)?;
                    applied_params = res.get("values").cloned();
                }
            }
            let forwarded = without_keys(args, &["headless", "params", "reset"]);
            let raw = self.dispatch_protocol("evaluate", &forwarded)?;
            let mut out = if measure {
                raw
            } else {
                crate::mcp::compact_evaluation(&raw)
            };
            if let Some(params) = applied_params
                && let Some(obj) = out.as_object_mut()
            {
                obj.insert("params".to_owned(), params);
            }
            if reset_requested && let Some(obj) = out.as_object_mut() {
                obj.insert("reset".to_owned(), json!(true));
            }
            return Ok(out);
        }
        let forwarded = without_keys(args, &["headless", "reset"]);
        self.call_frame(&forwarded)
    }

    /// Unified read/trace/graph/file/kernels/history router for the converged `inspect` tool.
    pub(crate) fn call_inspect_unified(&mut self, args: &Json) -> Result<Json, Json> {
        let mode = match args.get("mode").and_then(Json::as_str) {
            Some(m) => m,
            None => {
                if args.get("paths").is_some() {
                    "file"
                } else if args.get("at").is_some() {
                    "trace"
                } else if args.get("kernel").is_some() || args.get("generation").is_some() {
                    "kernel"
                } else if args.get("since").is_some() {
                    "history"
                } else if args.get("output").is_some()
                    || args.get("node").is_some()
                    || args.get("input").is_some()
                    || args.get("format").is_some()
                {
                    "read"
                } else {
                    "graph"
                }
            }
        };
        let mut forwarded = without_keys(args, &["mode"]);
        if mode == "file"
            && let Some(obj) = forwarded.as_object_mut()
            && let Some(paths) = obj.get("paths")
            && paths.is_string()
        {
            obj.insert("paths".to_owned(), json!([paths]));
        }
        match mode {
            "file" => self.call_inspect(&forwarded),
            "read" => self.dispatch_protocol("read", &forwarded),
            "trace" => self.dispatch_protocol("trace", &forwarded),
            "graph" => self.dispatch_protocol("graph", &forwarded),
            "kernels" => self.dispatch_protocol("kernels", &forwarded),
            "kernel" => self.dispatch_protocol("kernel", &forwarded),
            "history" => self.dispatch_protocol("history", &forwarded),
            other => Err(json!({
                "message": format!(
                    "unknown `inspect` mode `{other}` (expected read, trace, graph, file, kernels, kernel, or history)"
                ),
            })),
        }
    }

    /// Unified gradient/constraint solver router for the converged `solve` tool.
    pub(crate) fn call_solve_unified(&mut self, args: &Json) -> Result<Json, Json> {
        let action = match args.get("action").and_then(Json::as_str) {
            Some(a) => a,
            None => {
                if args.get("constraints").is_none()
                    && (args.get("wrt").is_some()
                        || args.get("output").is_some()
                        || args.get("node").is_some())
                {
                    "grad"
                } else {
                    "solve"
                }
            }
        };
        let forwarded = without_keys(args, &["action"]);
        match action {
            "grad" => self.dispatch_protocol("grad", &forwarded),
            "solve" => self.dispatch_protocol("solve", &forwarded),
            other => Err(json!({
                "message": format!("unknown `solve` action `{other}` (expected solve or grad)"),
            })),
        }
    }
}
