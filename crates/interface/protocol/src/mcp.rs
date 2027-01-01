//! Model Context Protocol (MCP) JSON-RPC 2.0 transport over Entelechy's
//! Creation Protocol.
//!
//! This module is a pure interface adapter in the `AI / Interface` layer:
//! every Creation Protocol operation's tool schema is derived directly from
//! [`crate::ops::operations`] so MCP clients see the exact contract enforced
//! by [`crate::handle`], with native multimodal `image/png` results whenever
//! `read` or `frame` returns a picture.
//!
//! Stdio framing accepts both standard MCP newline-delimited JSON messages
//! and `Content-Length`-framed JSON-RPC messages, replying in the framing the
//! client spoke.

use std::io::{BufRead, Write};

use serde_json::{Value as Json, json};

use crate::ops;

/// MCP protocol versions supported by this server, newest preferred first.
pub const SUPPORTED_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

/// MCP server identifier.
pub const SERVER_NAME: &str = "entelechy";

/// Human-readable MCP server title.
pub const SERVER_TITLE: &str = "Entelechy Creation Engine";

/// Concise system instructions delivered to MCP clients on `initialize`.
pub const INSTRUCTIONS: &str = "\
Entelechy native MCP server (Host is the world; Kernel is the law; Graph is the structure; AI is the creator).\n\
First-Time Quickstart (3 steps): (1) Call `stage({ action: \"player\" })` for an instant 60 FPS desktop window, `stage({ action: \"new\", dir?, kind: \"picture\"|\"game\"|\"sound\" })` for a project, or `stage({ action: \"open\", scene })` for an existing `.esn`/`.entc`. (2) Read `entelechy://quickstart` (or `help({ name: \"quickstart\" })`) and call `catalog({})` to discover built-in `.entpkg` packages (`random`, `ui`, `controls`, `physics`, `neural`, etc.) before writing primitives from scratch. (3) Iterate with atomic `compose` (multi-file `documents`/`edits` or in-memory `source`/`sources` publish) + `frame` (native PNG + `visual_diff`) + `param`, inspect via `inspect`/`status`, then `stage({ action: \"save\" })` or `export`.\n\
Core `.ent`/`.esn` Contracts: (1) `let` is immutable; local mutable SSA uses `var x = ...;` (`=`, `+=`, `-=`, `*=`, `/=`; no `let mut`, no global `const`). (2) Bounded loops only (no `for`/`while`): functional `loop n with acc = init [until cond] { next }` or statement `loop n [until cond] { var_updates; }` with `index()` and `break`. (3) Strict `Int`/`Float` (`float(i)`/`int(x)`); vector constructors take all components (`vec3(0.0, 0.0, 0.0)`), scalars broadcast; integer `+`/`-`/`*` trap on overflow—use `add_wrap`/`sub_wrap`/`mul_wrap` for hashes/PRNGs. (4) Declare capabilities in `requires { field.write; ... }`; state feedback uses `<~` (keep `@1` unchanged on live `compose({ source })` publish to preserve state); `Image` outputs are sRGB in [0..1]—apply `pow(max(col, 0.0), 1.0 / 2.2)` when lighting linearly; audio outputs `Rows<Float>` routed `to sound`. (5) Failed `compose` writes nothing and returns a staged `draft` id for single-file retry. (6) Never guess syntax or tool fields—call `help({ name })` or `catalog`.";

/// One MCP tool descriptor exposed by `tools/list`.
#[derive(Clone, Debug)]
pub struct ToolSpec {
    /// Unique tool name invoked by `tools/call`.
    pub name: &'static str,
    /// Human-friendly display title.
    pub title: &'static str,
    /// Clear description of what the tool does and returns.
    pub description: String,
    /// JSON Schema for tool arguments (`type: "object"`).
    pub input_schema: Json,
}

/// One MCP read-only resource exposed by `resources/list` and `resources/read`.
#[derive(Clone, Debug)]
pub struct ResourceSpec {
    /// Resource URI (e.g. `entelechy://status`).
    pub uri: String,
    /// Short resource name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// MIME type (`application/json`, `text/markdown`, `text/plain`).
    pub mime_type: &'static str,
}

/// One argument of an MCP prompt template.
#[derive(Clone, Debug)]
pub struct PromptArg {
    /// Argument name.
    pub name: &'static str,
    /// Argument meaning.
    pub description: &'static str,
    /// Whether the caller must supply it.
    pub required: bool,
}

/// One MCP prompt template exposed by `prompts/list` and `prompts/get`.
#[derive(Clone, Debug)]
pub struct PromptSpec {
    /// Prompt identifier.
    pub name: &'static str,
    /// What workflow this prompt guides.
    pub description: &'static str,
    /// Prompt template arguments.
    pub arguments: Vec<PromptArg>,
}

/// Host bridge backing an MCP server: dispatches tool calls, exposes live
/// resources, and supplies workflow prompts.
pub trait McpHost {
    /// Optional explicit tool list overriding the default `extra_tools() + protocol_tools()`
    /// projection in `tools/list`. When `Some`, `tools/list` advertises only these
    /// tools while `tools/call` still routes both advertised tools and every legacy
    /// `extra_tools()` / `protocol_tools()` name.
    fn advertised_tools(&self) -> Option<Vec<ToolSpec>> {
        None
    }

    /// Extra tools registered alongside the Creation Protocol operations
    /// (for example `open`, `attach`, `detach`, `frame`, `check`, `inspect`).
    fn extra_tools(&self) -> Vec<ToolSpec> {
        Vec::new()
    }

    /// Executes one tool call by `name` with JSON object `arguments`.
    /// Returns `Ok(payload)` on success or `Err(error_payload)` on refusal.
    fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json>;

    /// Lists currently available read-only MCP resources.
    fn resources(&self) -> Vec<ResourceSpec>;

    /// Reads one resource by `uri`, returning `(text, mime_type)`.
    fn read_resource(&mut self, uri: &str) -> Result<(String, &'static str), Json>;

    /// Lists workflow prompt templates.
    fn prompts(&self) -> Vec<PromptSpec> {
        default_prompts()
    }

    /// Renders one prompt template by `name` and `arguments`.
    fn get_prompt(&self, name: &str, arguments: &Json) -> Result<Json, Json> {
        render_prompt(name, arguments)
    }
}

/// Derives MCP [`ToolSpec`] definitions directly from
/// [`crate::ops::operations`], omitting only `quit` (a line-transport op).
pub fn protocol_tools() -> Vec<ToolSpec> {
    ops::operations()
        .into_iter()
        .filter(|op| op.name != "quit")
        .map(|op| ToolSpec {
            name: op.name,
            title: op.name,
            description: compact_tool_description(op.summary),
            input_schema: op.input_schema(),
        })
        .collect()
}

fn compact_tool_description(text: &str) -> String {
    const MAX_DESC_BYTES: usize = 180;
    let first = text
        .split_once(". ")
        .map_or(text, |(sentence, _)| sentence)
        .trim_end_matches('.');
    if first.len() <= MAX_DESC_BYTES {
        return format!("{first}.");
    }
    let mut cut = MAX_DESC_BYTES;
    while cut > 0 && !first.is_char_boundary(cut) {
        cut -= 1;
    }
    let prefix = &first[..cut];
    let trimmed = prefix
        .rfind(", ")
        .or_else(|| prefix.rfind(' '))
        .map_or(prefix, |i| &prefix[..i])
        .trim_end_matches([',', ';', '(', ' ', '—', '-']);
    format!("{trimmed}…")
}

/// Compacts a tool's JSON Schema for MCP `tools/list` wire efficiency while
/// keeping every top-level property name, type, enum, and required list intact.
/// Server-side `ops::check` still enforces every nested constraint strictly.
fn compact_mcp_schema(schema: &mut Json, depth: usize) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    if depth >= 2 {
        obj.remove("description");
        obj.remove("additionalProperties");
    } else if depth == 1
        && let Some(desc) = obj
            .get("description")
            .and_then(Json::as_str)
            .map(str::to_owned)
    {
        let compact = compact_prop_description(&desc);
        obj.insert("description".to_owned(), Json::String(compact));
    }
    if let Some(props) = obj.get_mut("properties").and_then(Json::as_object_mut) {
        for (key, value) in props.iter_mut() {
            // Avoid repeating the 12-field `edit` / `document_change` object schema
            // 2-4 times inside `documents[]` and `branches[]` when the tool already
            // declares `edits` / `documents` at top level.
            if depth >= 2 && matches!(key.as_str(), "edits" | "documents") {
                *value = json!({ "type": "array", "items": { "type": "object" } });
                continue;
            }
            if depth == 0 && is_self_explanatory_context_key(key) {
                if let Some(prop_obj) = value.as_object_mut() {
                    prop_obj.remove("description");
                }
                compact_mcp_schema(value, depth + 2);
                continue;
            }
            compact_mcp_schema(value, depth + 1);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        compact_mcp_schema(items, depth + 1);
    }
    if let Some(addl) = obj.get_mut("additionalProperties")
        && addl.is_object()
    {
        compact_mcp_schema(addl, depth + 1);
    }
    if let Some(any_of) = obj.get_mut("anyOf").and_then(Json::as_array_mut) {
        for item in any_of {
            compact_mcp_schema(item, depth + 1);
        }
    }
}

fn is_self_explanatory_context_key(key: &str) -> bool {
    matches!(
        key,
        "time"
            | "rate"
            | "queued"
            | "pointer"
            | "down"
            | "buttons"
            | "keys"
            | "typed"
            | "wheel"
            | "window"
            | "scale"
            | "pads"
            | "dt"
            | "steps"
            | "settle"
            | "clock"
            | "measure"
            | "until"
            | "nodes"
            | "universe"
    )
}

fn compact_prop_description(desc: &str) -> String {
    const MAX_PROP_BYTES: usize = 48;
    let trimmed = desc.trim();
    if trimmed.len() <= MAX_PROP_BYTES {
        return trimmed.to_owned();
    }
    let first = trimmed
        .split_once(". ")
        .or_else(|| trimmed.split_once("; "))
        .or_else(|| trimmed.split_once(" ("))
        .map_or(trimmed, |(head, _)| head);
    if first.len() <= MAX_PROP_BYTES {
        return first.to_owned();
    }
    let mut cut = MAX_PROP_BYTES;
    while cut > 0 && !first.is_char_boundary(cut) {
        cut -= 1;
    }
    let prefix = &first[..cut];
    let head = prefix
        .rfind(", ")
        .or_else(|| prefix.rfind(' '))
        .map_or(prefix, |i| &prefix[..i])
        .trim_end_matches([',', ';', '(', ' ']);
    format!("{head}…")
}

/// Default built-in workflow prompts for Entelechy creation, debugging, and
/// performance analysis.
pub fn default_prompts() -> Vec<PromptSpec> {
    vec![
        PromptSpec {
            name: "quickstart",
            description: "First-time Entelechy MCP onboarding guide: 3-step live creation loop, core `.ent`/`.esn` laws, and runnable picture/game/audio templates.",
            arguments: vec![PromptArg {
                name: "goal",
                description: "Optional first creation goal (picture, interactive game, shader effect, or audio synth).",
                required: false,
            }],
        },
        PromptSpec {
            name: "create_scene",
            description: "Design and live-iterate an Entelechy .ent/.esn scene with visual verification.",
            arguments: vec![
                PromptArg {
                    name: "goal",
                    description: "What visual, simulation, audio, or interactive scene to build.",
                    required: true,
                },
                PromptArg {
                    name: "scene",
                    description: "Optional path to an existing .esn scene to open first.",
                    required: false,
                },
            ],
        },
        PromptSpec {
            name: "debug_kernel",
            description: "Diagnose a faulty or misbehaving Kernel using summary statistics and per-element trace.",
            arguments: vec![
                PromptArg {
                    name: "node",
                    description: "Node id in the running graph to inspect.",
                    required: true,
                },
                PromptArg {
                    name: "symptom",
                    description: "Observed bug (NaN, black screen, wrong shape, fault, etc.).",
                    required: false,
                },
            ],
        },
        PromptSpec {
            name: "optimize_scene",
            description: "Inspect zero-stall hardware GPU timestamps, bottlenecks, fusion refusals, and VRAM footprint.",
            arguments: vec![PromptArg {
                name: "target_ms",
                description: "Target frame budget in milliseconds (e.g. 16.6 for 60 FPS).",
                required: false,
            }],
        },
        PromptSpec {
            name: "inverse_optimize",
            description: "Optimize lighting, material, geometry, or physics parameters from target error via reverse-mode AD (`grad`), `solve`, and `neural.entpkg`.",
            arguments: vec![
                PromptArg {
                    name: "objective",
                    description: "Target visual, physical, or scalar error metric to minimize.",
                    required: true,
                },
                PromptArg {
                    name: "params",
                    description: "Optional comma-separated scene params or Fields to optimize.",
                    required: false,
                },
            ],
        },
    ]
}

/// Renders one of [`default_prompts`].
pub fn render_prompt(name: &str, arguments: &Json) -> Result<Json, Json> {
    let arg = |key: &str| {
        arguments
            .get(key)
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    match name {
        "quickstart" => {
            let mut text = crate::help::quickstart();
            if let Some(goal) = arg("goal") {
                text.push_str(&format!(
                    "\n## First Task\nApply the 3-step loop above right now to build: {goal}\n"
                ));
            }
            Ok(json!({
                "description": "Entelechy MCP quickstart onboarding guide",
                "messages": [{ "role": "user", "content": { "type": "text", "text": text } }],
            }))
        }
        "create_scene" => {
            let goal = arg("goal").ok_or_else(|| json!({ "message": "`goal` is required" }))?;
            let open_step = match arg("scene") {
                Some(path) => format!(
                    "1. Call `stage({{ \"action\": \"open\", \"scene\": \"{path}\" }})` to load the live session.\n"
                ),
                None => "1. Call `status` to check if a session is open; if idle, call `stage({ \"action\": \"player\" })` for an instant 60 FPS live desktop window or `stage({ \"action\": \"new\", \"dir\": \"...\", \"kind\": \"picture\"|\"game\"|\"sound\" })` for a disk project.\n".to_owned(),
            };
            let text = format!(
                "Build this Entelechy creation: {goal}\n\n\
                 Follow the live creation loop:\n\
                 {open_step}\
                 2. Call `catalog` to discover reusable Kernels, exported `.ent` functions, and preset graphs before writing primitives from scratch.\n\
                 3. Author or hot-swap `.ent`/`.esn` atomically via `compose` (`documents`/`edits` for multi-file writes, or `source`/`sources` for live in-memory hot-swap keeping `@1` unchanged so `<~` state persists).\n\
                 4. Call `frame` (native PNG + `visual_diff`) or `attention({{ \"since\": seq, \"since_visual\": vseq, \"watch_ms\": 2500, \"include_frame\": \"if_changed\", \"probe\": true }})` during live co-creation.\n\
                 5. Check `status` (`last_frame.bottleneck`, `memory.top`) and `inspect` until visuals, motion, and GPU timings are clean."
            );
            Ok(json!({
                "description": "Live Entelechy creation workflow",
                "messages": [{ "role": "user", "content": { "type": "text", "text": text } }],
            }))
        }
        "debug_kernel" => {
            let node = arg("node").ok_or_else(|| json!({ "message": "`node` is required" }))?;
            let symptom = arg("symptom").unwrap_or("unexpected output or fault");
            let text = format!(
                "Debug node `{node}` (symptom: {symptom}) using Entelechy's proprioception tools:\n\
                 1. Call `status` and `inspect({{ \"mode\": \"graph\" }})` to check for compiler/runtime faults, bindings, and extents.\n\
                 2. Call `inspect({{ \"node\": \"{node}\", \"format\": \"summary\" }})` to inspect min/max/mean/rms and any `first_nonfinite` coordinate.\n\
                 3. Call `inspect({{ \"node\": \"{node}\", \"at\": <coord> }})` on the suspicious coordinate (or `[0, 0]`) to see every binding and exact fault line (if `integer overflow` occurs in a hash/PRNG, replace `*`/`+`/`-` with `mul_wrap`/`add_wrap`/`sub_wrap`).\n\
                 4. Hot-fix the Kernel with `compose` and confirm with `inspect` + `frame`."
            );
            Ok(json!({
                "description": "Entelechy Kernel debugging workflow",
                "messages": [{ "role": "user", "content": { "type": "text", "text": text } }],
            }))
        }
        "optimize_scene" => {
            let target = arg("target_ms").unwrap_or("16.6");
            let text = format!(
                "Profile and optimize the active Entelechy scene toward a {target} ms frame budget:\n\
                 1. Call `status` first to read zero-stall hardware GPU timings directly (`last_frame.device.source`, `last_frame.bottleneck`, per-node `last_frame.nodes[].gpu_millis` & `share_pct`, fusion `refused` reasons, `uploaded_bytes`/`downloaded_bytes`, and `memory.top`).\n\
                 2. If you need isolated synchronous per-pass measurements on a single frame, call `frame({{ \"measure\": true }})`.\n\
                 3. Eliminate unnecessary host-device roundtrips, split/gate idle passes, fuse compatible pointwise stages, and verify gains via `status` + `frame`."
            );
            Ok(json!({
                "description": "Entelechy GPU & fusion profiling workflow",
                "messages": [{ "role": "user", "content": { "type": "text", "text": text } }],
            }))
        }
        "inverse_optimize" => {
            let objective =
                arg("objective").ok_or_else(|| json!({ "message": "`objective` is required" }))?;
            let params = arg("params").unwrap_or("relevant scene params or trainable Fields");
            let text = format!(
                "Use Entelechy's native differentiable IR & neural primitives to optimize: {objective}\n\
                 Target variables: {params}\n\n\
                 1. Inspect `inspect({{ \"mode\": \"graph\" }})` and `catalog({{ \"package\": \"neural\" }})` to see existing differentiable nodes and `neural.entpkg` primitives (`HashGrid`, `NeuralAdam`, `SIREN`, tiled `3DGS`, `stop_grad`).\n\
                 2. Express the target error as a scalar node/output in the Graph (using `stop_grad` where non-differentiable branches should detach).\n\
                 3. Call `solve({{ \"action\": \"grad\", \"output\": \"<loss>\", \"wrt\": [...] }})` (with optional `steps`/`dt` for checkpointed multi-frame BPTT) to verify exact non-zero gradients.\n\
                 4. Run `solve({{ \"minimize\": \"<loss>\", \"free\": [...], \"bounds\": {{ ... }}, \"universes\": 4, \"refine\": true, \"apply\": true }})` or wire `neural.adam_step@1` inside `<~` for live GPU-resident optimization, then inspect with `frame`."
            );
            Ok(json!({
                "description": "Entelechy differentiable inverse optimization workflow",
                "messages": [{ "role": "user", "content": { "type": "text", "text": text } }],
            }))
        }
        other => Err(json!({ "message": format!("unknown prompt `{other}`") })),
    }
}

/// Converts a protocol/tool `Result<Json, Json>` into an MCP `tools/call`
/// result object, promoting `format == "png"` and `format == "wav"` base64
/// payloads into native MCP `image/png` and `audio/wav` content blocks so
/// clients inspect them natively without flooding text context with raw base64.
pub fn tool_result(answer: Result<Json, Json>) -> Json {
    match answer {
        Err(error) => {
            let text = serde_json::to_string_pretty(&error).unwrap_or_else(|_| error.to_string());
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": true,
            })
        }
        Ok(ok) => {
            let mut content = Vec::new();
            let mut shown = ok;
            if let Some(obj) = shown.as_object_mut() {
                let format = obj.get("format").and_then(Json::as_str).map(str::to_owned);
                if format.as_deref() == Some("png")
                    && let Some(data) = obj.get("data").and_then(Json::as_str).map(str::to_owned)
                {
                    let placeholder =
                        format!("<{} base64 chars, returned as image block>", data.len());
                    obj.insert("data".to_owned(), Json::String(placeholder));
                    content.push(json!({
                        "type": "image",
                        "data": data,
                        "mimeType": "image/png",
                    }));
                } else if format.as_deref() == Some("wav")
                    && let Some(data) = obj.get("data").and_then(Json::as_str).map(str::to_owned)
                {
                    let placeholder =
                        format!("<{} base64 chars, returned as audio block>", data.len());
                    obj.insert("data".to_owned(), Json::String(placeholder));
                    content.push(json!({
                        "type": "audio",
                        "data": data,
                        "mimeType": "audio/wav",
                    }));
                }
                if let Some(crop) = obj.get_mut("crop").and_then(Json::as_object_mut)
                    && crop.get("format").and_then(Json::as_str) == Some("png")
                    && let Some(data) = crop.get("data").and_then(Json::as_str).map(str::to_owned)
                {
                    let placeholder =
                        format!("<{} base64 chars, returned as image block>", data.len());
                    crop.insert("data".to_owned(), Json::String(placeholder));
                    content.push(json!({
                        "type": "image",
                        "data": data,
                        "mimeType": "image/png",
                    }));
                }
                if let Some(frame) = obj.get_mut("frame").and_then(Json::as_object_mut)
                    && frame.get("format").and_then(Json::as_str) == Some("png")
                    && let Some(data) = frame.get("data").and_then(Json::as_str).map(str::to_owned)
                {
                    let placeholder =
                        format!("<{} base64 chars, returned as image block>", data.len());
                    frame.insert("data".to_owned(), Json::String(placeholder));
                    content.push(json!({
                        "type": "image",
                        "data": data,
                        "mimeType": "image/png",
                    }));
                }
            }
            let text = serde_json::to_string(&shown).unwrap_or_else(|_| shown.to_string());
            content.insert(0, json!({ "type": "text", "text": text }));
            let structured = if shown.is_object() {
                shown
            } else {
                json!({ "value": shown })
            };
            json!({
                "content": content,
                "structuredContent": structured,
            })
        }
    }
}

/// Handles one decoded JSON-RPC 2.0 message or batch array.
/// Returns `None` when the input contained only notifications.
pub fn handle_message(host: &mut dyn McpHost, message: &Json) -> Option<Json> {
    if let Some(batch) = message.as_array() {
        if batch.is_empty() {
            return Some(jsonrpc_error(&Json::Null, -32600, "Invalid Request"));
        }
        let replies: Vec<Json> = batch
            .iter()
            .filter_map(|item| handle_single(host, item))
            .collect();
        return (!replies.is_empty()).then_some(Json::Array(replies));
    }
    handle_single(host, message)
}

fn handle_single(host: &mut dyn McpHost, message: &Json) -> Option<Json> {
    let Some(obj) = message.as_object() else {
        return Some(jsonrpc_error(&Json::Null, -32600, "Invalid Request"));
    };
    let id = obj.get("id");
    let is_notification = id.is_none();
    let reply_id = id.unwrap_or(&Json::Null);
    if obj.get("jsonrpc").and_then(Json::as_str) != Some("2.0") {
        return (!is_notification)
            .then(|| jsonrpc_error(reply_id, -32600, "Invalid Request: jsonrpc must be \"2.0\""));
    }
    let Some(method) = obj.get("method").and_then(Json::as_str) else {
        return (!is_notification)
            .then(|| jsonrpc_error(reply_id, -32600, "Invalid Request: missing method"));
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    let result = match method {
        "initialize" => {
            let asked = params
                .get("protocolVersion")
                .and_then(Json::as_str)
                .unwrap_or(SUPPORTED_VERSIONS[0]);
            let negotiated = if SUPPORTED_VERSIONS.contains(&asked) {
                asked
            } else {
                SUPPORTED_VERSIONS[0]
            };
            Ok(json!({
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false },
                    "prompts": { "listChanged": false },
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "title": SERVER_TITLE,
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "instructions": INSTRUCTIONS,
            }))
        }
        "notifications/initialized"
        | "notifications/cancelled"
        | "notifications/roots/list_changed" => return None,
        "ping" => Ok(json!({})),
        "tools/list" => {
            let all = if let Some(advertised) = host.advertised_tools() {
                advertised
            } else {
                let mut merged = host.extra_tools();
                let extra_names: Vec<&'static str> = merged.iter().map(|t| t.name).collect();
                merged.extend(
                    protocol_tools()
                        .into_iter()
                        .filter(|t| !extra_names.contains(&t.name)),
                );
                merged
            };
            let tools: Vec<Json> = all
                .into_iter()
                .map(|mut t| {
                    compact_mcp_schema(&mut t.input_schema, 0);
                    let mut entry = serde_json::Map::new();
                    entry.insert("name".into(), Json::String(t.name.to_owned()));
                    if t.title != t.name {
                        entry.insert("title".into(), Json::String(t.title.to_owned()));
                    }
                    entry.insert(
                        "description".into(),
                        Json::String(compact_tool_description(&t.description)),
                    );
                    entry.insert("inputSchema".into(), t.input_schema);
                    Json::Object(entry)
                })
                .collect();
            Ok(json!({ "tools": tools }))
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Json::as_str) else {
                return (!is_notification)
                    .then(|| jsonrpc_error(reply_id, -32602, "tools/call requires string `name`"));
            };
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return (!is_notification).then(|| {
                    jsonrpc_error(reply_id, -32602, "tools/call `arguments` must be an object")
                });
            }
            let known = host
                .advertised_tools()
                .is_some_and(|list| list.iter().any(|t| t.name == name))
                || host.extra_tools().iter().any(|t| t.name == name)
                || protocol_tools().iter().any(|t| t.name == name);
            if !known {
                return (!is_notification)
                    .then(|| jsonrpc_error(reply_id, -32602, &format!("Unknown tool: {name}")));
            }
            Ok(tool_result(host.call_tool(name, &arguments)))
        }
        "resources/list" => {
            let resources: Vec<Json> = host
                .resources()
                .into_iter()
                .map(|r| {
                    json!({
                        "uri": r.uri,
                        "name": r.name,
                        "description": r.description,
                        "mimeType": r.mime_type,
                    })
                })
                .collect();
            Ok(json!({ "resources": resources }))
        }
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Json::as_str) else {
                return (!is_notification).then(|| {
                    jsonrpc_error(reply_id, -32602, "resources/read requires string `uri`")
                });
            };
            match host.read_resource(uri) {
                Ok((text, mime)) => Ok(json!({
                    "contents": [{ "uri": uri, "mimeType": mime, "text": text }],
                })),
                Err(err) => {
                    let msg = err
                        .get("message")
                        .and_then(Json::as_str)
                        .unwrap_or("failed to read resource");
                    Err((-32602, msg.to_owned()))
                }
            }
        }
        "prompts/list" => {
            let prompts: Vec<Json> = host
                .prompts()
                .into_iter()
                .map(|p| {
                    json!({
                        "name": p.name,
                        "description": p.description,
                        "arguments": p.arguments.into_iter().map(|a| json!({
                            "name": a.name,
                            "description": a.description,
                            "required": a.required,
                        })).collect::<Vec<_>>(),
                    })
                })
                .collect();
            Ok(json!({ "prompts": prompts }))
        }
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Json::as_str) else {
                return (!is_notification).then(|| {
                    jsonrpc_error(reply_id, -32602, "prompts/get requires string `name`")
                });
            };
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match host.get_prompt(name, &arguments) {
                Ok(rendered) => Ok(rendered),
                Err(err) => {
                    let msg = err
                        .get("message")
                        .and_then(Json::as_str)
                        .unwrap_or("unknown prompt");
                    Err((-32602, msg.to_owned()))
                }
            }
        }
        other => Err((-32601, format!("Method not found: {other}"))),
    };

    if is_notification {
        return None;
    }
    Some(match result {
        Ok(value) => json!({ "jsonrpc": "2.0", "id": reply_id, "result": value }),
        Err((code, msg)) => jsonrpc_error(reply_id, code, &msg),
    })
}

fn jsonrpc_error(id: &Json, code: i64, message: &str) -> Json {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    })
}

/// Wire framing detected from the incoming stdio stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Framing {
    /// Standard MCP stdio: one JSON-RPC message per newline-terminated line.
    Line,
    /// LSP-style `Content-Length: N\r\n\r\n<payload>` framing.
    ContentLength,
}

/// Serves MCP JSON-RPC 2.0 requests from `input` until EOF, writing responses
/// to `output`. Accepts both newline-delimited JSON and `Content-Length`
/// headers, replying in the same framing.
pub fn serve_stdio(
    host: &mut dyn McpHost,
    mut input: impl BufRead,
    mut output: impl Write,
) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = input.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (framing, payload) = if let Some(len) = parse_content_length(trimmed) {
            // Drain remaining headers until the blank separator line.
            loop {
                line.clear();
                let hn = input.read_line(&mut line)?;
                if hn == 0 || line.trim().is_empty() {
                    break;
                }
            }
            if len > crate::websocket::MAX_MESSAGE {
                let err = jsonrpc_error(&Json::Null, -32600, "Message exceeds size limit");
                write_framed(&mut output, Framing::ContentLength, &err)?;
                break;
            }
            let mut buf = vec![0u8; len];
            input.read_exact(&mut buf)?;
            let text = String::from_utf8(buf).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "non-UTF-8 MCP message")
            })?;
            (Framing::ContentLength, text)
        } else {
            (Framing::Line, trimmed.to_owned())
        };

        let reply = match serde_json::from_str::<Json>(&payload) {
            Ok(msg) => handle_message(host, &msg),
            Err(err) => Some(jsonrpc_error(
                &Json::Null,
                -32700,
                &format!("Parse error: {err}"),
            )),
        };
        if let Some(response) = reply {
            write_framed(&mut output, framing, &response)?;
        }
    }
    Ok(())
}

fn parse_content_length(header_line: &str) -> Option<usize> {
    let (name, value) = header_line.split_once(':')?;
    if !name.eq_ignore_ascii_case("content-length") {
        return None;
    }
    value.trim().parse::<usize>().ok()
}

fn write_framed(output: &mut impl Write, framing: Framing, message: &Json) -> std::io::Result<()> {
    let encoded = serde_json::to_string(message).map_err(std::io::Error::other)?;
    match framing {
        Framing::Line => {
            output.write_all(encoded.as_bytes())?;
            output.write_all(b"\n")?;
        }
        Framing::ContentLength => {
            write!(output, "Content-Length: {}\r\n\r\n", encoded.len())?;
            output.write_all(encoded.as_bytes())?;
        }
    }
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyHost;

    impl McpHost for DummyHost {
        fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json> {
            match name {
                "read" => Ok(json!({
                    "width": 2,
                    "height": 2,
                    "format": "png",
                    "data": "iVBORw0KGgo=",
                })),
                "status" => Ok(json!({ "ok_echo": arguments })),
                _ => Err(json!({ "message": format!("unhandled {name}") })),
            }
        }

        fn resources(&self) -> Vec<ResourceSpec> {
            vec![ResourceSpec {
                uri: "entelechy://status".into(),
                name: "status".into(),
                description: "Current session status".into(),
                mime_type: "application/json",
            }]
        }

        fn read_resource(&mut self, uri: &str) -> Result<(String, &'static str), Json> {
            if uri == "entelechy://status" {
                Ok(("{\"loaded\":false}".into(), "application/json"))
            } else {
                Err(json!({ "message": format!("unknown resource `{uri}`") }))
            }
        }
    }

    #[test]
    fn protocol_tools_derive_valid_object_schemas_for_every_op() {
        let tools = protocol_tools();
        assert!(!tools.is_empty());
        assert!(!tools.iter().any(|t| t.name == "quit"));
        for tool in &tools {
            assert_eq!(tool.input_schema["type"], "object", "tool {}", tool.name);
            assert!(
                tool.input_schema["properties"].is_object(),
                "tool {} properties",
                tool.name
            );
        }
        let publish = tools.iter().find(|t| t.name == "publish").expect("publish");
        assert!(publish.input_schema["properties"]["source"].is_object());
        assert!(publish.input_schema["properties"]["sources"].is_object());
        let prepare = tools.iter().find(|t| t.name == "prepare").expect("prepare");
        assert!(
            prepare.input_schema["required"]
                .as_array()
                .expect("required")
                .iter()
                .any(|v| v == "source")
        );
    }

    #[test]
    fn png_results_become_native_mcp_image_blocks_without_raw_base64_in_text() {
        let mut host = DummyHost;
        let reply = handle_message(
            &mut host,
            &json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": { "name": "read", "arguments": { "output": "result", "format": "png" } }
            }),
        )
        .expect("reply");
        let content = reply["result"]["content"].as_array().expect("content");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert!(
            content[0]["text"]
                .as_str()
                .expect("text")
                .contains("returned as image block")
        );
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/png");
        assert_eq!(content[1]["data"], "iVBORw0KGgo=");
        assert_eq!(reply["result"]["structuredContent"]["width"], 2);
    }

    #[test]
    fn stdio_supports_both_newline_and_content_length_framing() {
        let mut host = DummyHost;
        let line_in = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n"
        );
        let mut line_out = Vec::new();
        serve_stdio(&mut host, line_in.as_bytes(), &mut line_out).expect("line serve");
        let lines: Vec<&str> = std::str::from_utf8(&line_out).unwrap().lines().collect();
        assert_eq!(lines.len(), 2);
        let init: Json = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init["result"]["serverInfo"]["name"], SERVER_NAME);

        let body = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"resources/read\",\"params\":{\"uri\":\"entelechy://status\"}}";
        let cl_in = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        let mut cl_out = Vec::new();
        serve_stdio(&mut host, cl_in.as_bytes(), &mut cl_out).expect("cl serve");
        let cl_text = std::str::from_utf8(&cl_out).unwrap();
        assert!(cl_text.starts_with("Content-Length: "));
        let (_, json_part) = cl_text.split_once("\r\n\r\n").expect("header sep");
        let parsed: Json = serde_json::from_str(json_part).unwrap();
        assert_eq!(parsed["id"], 3);
        assert_eq!(
            parsed["result"]["contents"][0]["mimeType"],
            "application/json"
        );
    }

    #[test]
    fn tools_list_deduplicates_extra_tools_against_protocol_ops() {
        struct OverrideOpenHost;

        impl McpHost for OverrideOpenHost {
            fn extra_tools(&self) -> Vec<ToolSpec> {
                vec![ToolSpec {
                    name: "open",
                    title: "Custom Open",
                    description: "Host override for open.".into(),
                    input_schema: json!({
                        "type": "object",
                        "properties": { "scene": { "type": "string" }, "local": { "type": "boolean" } },
                        "required": ["scene"],
                        "additionalProperties": false
                    }),
                }]
            }

            fn call_tool(&mut self, _name: &str, _arguments: &Json) -> Result<Json, Json> {
                Ok(json!({}))
            }

            fn resources(&self) -> Vec<ResourceSpec> {
                Vec::new()
            }

            fn read_resource(&mut self, _uri: &str) -> Result<(String, &'static str), Json> {
                Err(json!({ "message": "none" }))
            }
        }

        let mut host = OverrideOpenHost;
        let reply = handle_message(
            &mut host,
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }),
        )
        .expect("reply");
        let tools = reply["result"]["tools"].as_array().expect("tools");
        let opens: Vec<&Json> = tools.iter().filter(|t| t["name"] == "open").collect();
        assert_eq!(opens.len(), 1, "open must not be duplicated in tools/list");
        assert_eq!(opens[0]["title"], "Custom Open");
        assert!(opens[0]["inputSchema"]["properties"].get("local").is_some());
    }

    #[test]
    fn wav_results_become_native_mcp_audio_blocks_without_raw_base64_in_text() {
        struct AudioHost;

        impl McpHost for AudioHost {
            fn call_tool(&mut self, _name: &str, _arguments: &Json) -> Result<Json, Json> {
                Ok(json!({
                    "frames": 128,
                    "channels": 2,
                    "rate": 48000,
                    "peak": 0.5,
                    "rms": 0.35,
                    "clipped": 0,
                    "format": "wav",
                    "data": "UklGRg==",
                }))
            }

            fn resources(&self) -> Vec<ResourceSpec> {
                Vec::new()
            }

            fn read_resource(&mut self, _uri: &str) -> Result<(String, &'static str), Json> {
                Err(json!({ "message": "none" }))
            }
        }

        let mut host = AudioHost;
        let reply = handle_message(
            &mut host,
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": { "name": "read", "arguments": { "output": "sound", "format": "wav" } }
            }),
        )
        .expect("reply");
        let content = reply["result"]["content"].as_array().expect("content");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert!(
            content[0]["text"]
                .as_str()
                .expect("text")
                .contains("returned as audio block")
        );
        assert_eq!(content[1]["type"], "audio");
        assert_eq!(content[1]["mimeType"], "audio/wav");
        assert_eq!(content[1]["data"], "UklGRg==");
        assert_eq!(reply["result"]["structuredContent"]["frames"], 128);
    }
}
