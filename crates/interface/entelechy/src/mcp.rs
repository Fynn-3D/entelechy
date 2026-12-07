//! Native Model Context Protocol (`entelechy mcp`) server over stdio.
//!
//! Supports three live operating modes over one persistent MCP connection:
//! - **Idle** (`entelechy mcp`): starts immediately with `help`, `catalog`,
//!   `check`, `inspect`, `open`, and `attach` ready, serving any project on
//!   the machine from a single global MCP entry.
//! - **Local warm session** (`entelechy mcp <scene.esn>` or `open`): keeps the
//!   compiled scene and GPU/JIT runtime warm across calls so `publish` hot-swaps
//!   in milliseconds while preserving `<~` state.
//! - **Attached live Player** (`entelechy mcp --attach <host:port>` or `attach`):
//!   bridges directly to a running `entelechy-player --serve --listen` window so
//!   an AI and a human co-create in the same 60 FPS viewport.

use std::io::{BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};

use entelechy_protocol::mcp::{McpHost, ResourceSpec, ToolSpec, serve_stdio};
use entelechy_session::{Origin, Session, SessionOptions};

/// CLI configuration for `entelechy mcp`.
#[derive(Clone, Debug)]
pub struct Config {
    /// Base session options inherited from CLI flags and `ENTELECHY_PACKAGES`.
    pub options: SessionOptions,
    /// Optional default window `(size, scale)` passed via `--window`.
    pub window: Option<([f32; 2], f32)>,
    /// Optional remote Creation Protocol TCP address passed via `--attach`.
    pub attach: Option<String>,
}

/// Runs the native `entelechy mcp` stdio server until stdin reaches EOF.
pub fn run(config: Config) -> Result<(), String> {
    if config.options.scene.is_some() && config.attach.is_some() {
        return Err("pass either a scene file or `--attach <host:port>`, not both".to_owned());
    }
    if let Some(backend) = &config.options.backend {
        validate_backend(backend)?;
    }

    let mut host = LocalMcpHost {
        base_options: config.options.clone(),
        default_window: config.window,
        target: Target::Idle,
    };

    if let Some(address) = config.attach {
        let client = RemoteClient::connect(&address)?;
        host.target = Target::Attached(client);
    } else if config.options.scene.is_some() {
        let session = open_local_session(&config.options, config.window)?;
        host.target = Target::Local(Box::new(session));
    }

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    serve_stdio(&mut host, stdin.lock(), stdout.lock()).map_err(|e| e.to_string())
}

fn validate_backend(backend: &str) -> Result<(), String> {
    match backend {
        "cpu" | "jit" | "gpu" => Ok(()),
        other => Err(format!(
            "--backend takes `cpu`, `jit`, or `gpu`, not `{other}`"
        )),
    }
}

fn open_local_session(
    options: &SessionOptions,
    window: Option<([f32; 2], f32)>,
) -> Result<Session, String> {
    let mut session = options.open("jit")?;
    session.set_window(window);
    session.restrict_reads()?;
    let _ = session.sync();
    Ok(session)
}

/// Active backend target driven by [`LocalMcpHost`].
enum Target {
    /// No scene open and no remote session attached.
    Idle,
    /// Warm in-process Entelechy session.
    Local(Box<Session>),
    /// Live TCP JSON-lines bridge to `entelechy-player --serve` or `entelechy serve`.
    Attached(RemoteClient),
}

/// Persistent TCP JSON-lines client connected to a served Creation Protocol door.
struct RemoteClient {
    address: String,
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    next_id: u64,
}

impl RemoteClient {
    fn connect(address: &str) -> Result<Self, String> {
        let stream = TcpStream::connect(address)
            .map_err(|e| format!("could not attach to `{address}`: {e}"))?;
        let _ = stream.set_nodelay(true);
        let writer = stream
            .try_clone()
            .map_err(|e| format!("could not clone socket to `{address}`: {e}"))?;
        let mut client = Self {
            address: address.to_owned(),
            reader: BufReader::new(stream),
            writer,
            next_id: 1,
        };
        // Verify the remote endpoint speaks the Creation Protocol.
        client.send("status", &json!({})).map_err(|err| {
            let msg = err
                .get("message")
                .and_then(Json::as_str)
                .unwrap_or("unexpected protocol reply");
            format!("attached to `{address}`, but handshake failed: {msg}")
        })?;
        Ok(client)
    }

    fn send(&mut self, op: &str, args: &Json) -> Result<Json, Json> {
        let id = self.next_id;
        self.next_id += 1;
        let mut req = serde_json::Map::new();
        req.insert("id".to_owned(), json!(id));
        req.insert("op".to_owned(), json!(op));
        if let Some(obj) = args.as_object() {
            for (k, v) in obj {
                if k != "id" && k != "op" {
                    req.insert(k.clone(), v.clone());
                }
            }
        }
        let encoded = serde_json::to_string(&Json::Object(req))
            .map_err(|e| json!({ "message": format!("failed to encode request: {e}") }))?;
        if let Err(e) = writeln!(self.writer, "{encoded}").and_then(|()| self.writer.flush()) {
            return Err(json!({
                "message": format!(
                    "attached session at `{}` disconnected while sending `{op}`: {e}; call `attach` or `open`",
                    self.address
                ),
            }));
        }
        let mut bytes = Vec::new();
        let n = entelechy_protocol::websocket::read_line_within(
            &mut self.reader,
            entelechy_protocol::websocket::MAX_MESSAGE,
            &mut bytes,
        )
        .map_err(|e| {
            json!({
                "message": format!(
                    "attached session at `{}` failed while answering `{op}`: {e}; call `attach` or `open`",
                    self.address
                ),
            })
        })?;
        if n == 0 {
            return Err(json!({
                "message": format!(
                    "attached session at `{}` closed the connection; call `attach` or `open`",
                    self.address
                ),
            }));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| json!({ "message": "attached session sent non-UTF-8 response" }))?
            .trim();
        let envelope: Json = serde_json::from_str(text).map_err(|e| {
            json!({
                "message": format!("attached session returned invalid JSON: {e}"),
            })
        })?;
        if let Some(ok) = envelope.get("ok") {
            Ok(ok.clone())
        } else if let Some(err) = envelope.get("error") {
            Err(err.clone())
        } else {
            Err(json!({ "message": "attached session returned malformed envelope" }))
        }
    }
}

/// Stateful MCP host implementing [`McpHost`] for the `entelechy mcp` CLI.
pub struct LocalMcpHost {
    base_options: SessionOptions,
    default_window: Option<([f32; 2], f32)>,
    target: Target,
}

impl LocalMcpHost {
    /// Creates an idle [`LocalMcpHost`] with the given base options (useful for tests).
    pub fn idle(options: SessionOptions, window: Option<([f32; 2], f32)>) -> Self {
        Self {
            base_options: options,
            default_window: window,
            target: Target::Idle,
        }
    }

    fn dispatch_protocol(&mut self, op: &str, args: &Json) -> Result<Json, Json> {
        match &mut self.target {
            Target::Idle => Err(json!({
                "message": format!(
                    "`{op}` needs an active session; call `open` with a `.esn` scene path or `attach` to a running `entelechy-player --serve --listen` address"
                ),
            })),
            Target::Local(session) => {
                let mut req = serde_json::Map::new();
                req.insert("op".to_owned(), json!(op));
                if let Some(obj) = args.as_object() {
                    for (k, v) in obj {
                        if k != "op" && k != "id" {
                            req.insert(k.clone(), v.clone());
                        }
                    }
                }
                let before = session.act_for(Origin::Protocol("mcp".into()));
                let answer = entelechy_protocol::handle(session, &Json::Object(req));
                session.act_for(before);
                answer
            }
            Target::Attached(remote) => remote.send(op, args),
        }
    }

    fn call_status(&mut self) -> Result<Json, Json> {
        match &mut self.target {
            Target::Idle => Ok(json!({
                "mode": "idle",
                "loaded": false,
                "versions": entelechy_protocol::versions(),
                "packages": self
                    .base_options
                    .packages
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>(),
                "hint": "Call `open` with a `.esn` scene path or `attach` to a running `entelechy-player --serve --listen` address.",
            })),
            Target::Local(_) => {
                let mut ans = self.dispatch_protocol("status", &json!({}))?;
                if let Some(obj) = ans.as_object_mut() {
                    obj.insert("mode".to_owned(), json!("local"));
                }
                Ok(ans)
            }
            Target::Attached(remote) => {
                let addr = remote.address.clone();
                let mut ans = remote.send("status", &json!({}))?;
                if let Some(obj) = ans.as_object_mut() {
                    obj.insert("mode".to_owned(), json!("attached"));
                    obj.insert("address".to_owned(), json!(addr));
                }
                Ok(ans)
            }
        }
    }

    fn call_help(&self, args: &Json) -> Result<Json, Json> {
        match args.get("name").and_then(Json::as_str) {
            Some(name) => entelechy_protocol::help::named(name),
            None => Ok(json!({
                "reference": entelechy_protocol::help::reference(),
                "versions": entelechy_protocol::versions(),
            })),
        }
    }

    fn call_catalog(&mut self, args: &Json) -> Result<Json, Json> {
        match &mut self.target {
            Target::Idle => {
                let filter = entelechy_protocol::parse_catalog_query(args)?;
                let store = self.base_options.store();
                let res = entelechy_session::catalog::query(store.as_ref(), None, &filter);
                Ok(entelechy_protocol::catalog_result_json(&res))
            }
            Target::Local(_) | Target::Attached(_) => self.dispatch_protocol("catalog", args),
        }
    }

    fn call_open(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(scene) = args
            .get("scene")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(json!({ "message": "`open` requires string `scene` path" }));
        };
        let mut opts = self.base_options.clone();
        opts.scene = Some(PathBuf::from(scene));
        if let Some(backend) = args.get("backend").and_then(Json::as_str) {
            validate_backend(backend).map_err(|m| json!({ "message": m }))?;
            opts.backend = Some(backend.to_owned());
        }
        if let Some(lib) = args.get("library").and_then(Json::as_str) {
            opts.library = Some(PathBuf::from(lib));
        }
        if let Some(fusion) = args.get("fusion").and_then(Json::as_bool) {
            opts.fusion = fusion;
        }
        let window = match args.get("window").and_then(Json::as_array) {
            Some(arr) if arr.len() == 2 => {
                let w = arr[0]
                    .as_f64()
                    .ok_or_else(|| json!({ "message": "`window` must be [width, height]" }))?
                    as f32;
                let h = arr[1]
                    .as_f64()
                    .ok_or_else(|| json!({ "message": "`window` must be [width, height]" }))?
                    as f32;
                let scale = args
                    .get("scale")
                    .and_then(Json::as_f64)
                    .map_or(1.0f32, |s| s as f32);
                if w <= 0.0 || h <= 0.0 || scale <= 0.0 {
                    return Err(
                        json!({ "message": "`window` dimensions and `scale` must be positive" }),
                    );
                }
                Some(([w, h], scale))
            }
            Some(_) => return Err(json!({ "message": "`window` must be [width, height]" })),
            None => self.default_window,
        };

        let mut session = opts.open("jit").map_err(|m| json!({ "message": m }))?;
        session.set_window(window);
        session
            .restrict_reads()
            .map_err(|m| json!({ "message": m }))?;
        let sync_events = session.sync();
        let event_lines: Vec<String> = sync_events.iter().map(ToString::to_string).collect();
        self.target = Target::Local(Box::new(session));
        let status = self.call_status()?;
        Ok(json!({
            "mode": "local",
            "opened": scene,
            "events": event_lines,
            "status": status,
        }))
    }

    fn call_attach(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(address) = args
            .get("address")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(
                json!({ "message": "`attach` requires string `address` (e.g. \"127.0.0.1:7788\")" }),
            );
        };
        let client = RemoteClient::connect(address).map_err(|m| json!({ "message": m }))?;
        self.target = Target::Attached(client);
        let status = self.call_status()?;
        Ok(json!({
            "mode": "attached",
            "address": address,
            "status": status,
        }))
    }

    fn call_detach(&mut self) -> Result<Json, Json> {
        let was = match &self.target {
            Target::Idle => "idle",
            Target::Local(_) => "local",
            Target::Attached(_) => "attached",
        };
        self.target = Target::Idle;
        Ok(json!({
            "mode": "idle",
            "previous": was,
            "detached": true,
        }))
    }

    fn call_frame(&mut self, args: &Json) -> Result<Json, Json> {
        if matches!(self.target, Target::Idle) {
            return Err(json!({
                "message": "`frame` needs an active session; call `open` or `attach` first",
            }));
        }
        let skip_eval = args
            .get("skip_evaluate")
            .and_then(Json::as_bool)
            .unwrap_or(false);

        let evaluation = if skip_eval {
            None
        } else {
            let mut eval_args = serde_json::Map::new();
            for key in [
                "time", "rate", "queued", "window", "scale", "pointer", "down", "buttons", "keys",
                "typed", "scroll", "steps", "dt", "until", "settle", "measure", "nodes",
            ] {
                if let Some(v) = args.get(key) {
                    eval_args.insert(key.to_owned(), v.clone());
                }
            }
            Some(self.dispatch_protocol("evaluate", &Json::Object(eval_args))?)
        };

        let mut read_args = serde_json::Map::new();
        read_args.insert("format".to_owned(), json!("png"));
        let target_label = if let Some(node) = args.get("node").and_then(Json::as_str) {
            read_args.insert("node".to_owned(), json!(node));
            if let Some(port) = args.get("port").and_then(Json::as_str) {
                read_args.insert("port".to_owned(), json!(port));
                format!("{node}.{port}")
            } else {
                format!("{node}.result")
            }
        } else {
            let output = match args.get("output").and_then(Json::as_str) {
                Some(name) => name.to_owned(),
                None => self.resolve_picture_output()?,
            };
            read_args.insert("output".to_owned(), json!(output));
            output
        };

        let mut pic = self.dispatch_protocol("read", &Json::Object(read_args))?;
        if let Some(obj) = pic.as_object_mut() {
            obj.insert("target".to_owned(), json!(target_label));
            if let Some(eval) = evaluation {
                obj.insert("evaluation".to_owned(), eval);
            }
        }
        Ok(pic)
    }

    fn resolve_picture_output(&mut self) -> Result<String, Json> {
        let graph = self.dispatch_protocol("graph", &json!({}))?;
        let Some(outputs) = graph.get("outputs").and_then(Json::as_array) else {
            return Ok("result".to_owned());
        };
        if let Some(pic) = outputs.iter().find(|o| {
            let ty = o.get("type").and_then(Json::as_str).unwrap_or("");
            ty == "Image" || ty.starts_with("Grid<Vec4")
        }) && let Some(name) = pic.get("name").and_then(Json::as_str)
        {
            return Ok(name.to_owned());
        }
        if let Some(first) = outputs
            .first()
            .and_then(|o| o.get("name"))
            .and_then(Json::as_str)
        {
            return Ok(first.to_owned());
        }
        Ok("result".to_owned())
    }

    fn call_check(&self, args: &Json) -> Result<Json, Json> {
        let Some(paths) = args.get("paths").and_then(Json::as_array) else {
            return Err(json!({ "message": "`check` requires array of file `paths`" }));
        };
        if paths.is_empty() {
            return Err(json!({ "message": "`check` needs at least one file path" }));
        }
        let show_ir = args.get("ir").and_then(Json::as_bool).unwrap_or(false);
        let store = entelechy_session::Disk::with_packages(self.base_options.packages.clone());
        let overrides = entelechy_session::overrides::Overrides::default();
        let mut total_problems = 0usize;
        let mut results = Vec::with_capacity(paths.len());
        for item in paths {
            let Some(path_str) = item.as_str() else {
                return Err(json!({ "message": "`paths` entries must be strings" }));
            };
            let checked = entelechy_session::check_document_with(
                &store,
                Path::new(path_str),
                show_ir,
                &overrides,
            );
            let problems = checked.problems();
            total_problems += problems;
            let lines: Vec<String> = checked.lines.into_iter().map(|(_, line)| line).collect();
            results.push(json!({
                "path": path_str,
                "problems": problems,
                "lines": lines,
            }));
        }
        Ok(json!({
            "ok": total_problems == 0,
            "problems": total_problems,
            "results": results,
        }))
    }

    fn call_inspect(&self, args: &Json) -> Result<Json, Json> {
        let Some(paths) = args.get("paths").and_then(Json::as_array) else {
            return Err(json!({ "message": "`inspect` requires array of file `paths`" }));
        };
        if paths.is_empty() {
            return Err(json!({ "message": "`inspect` needs at least one file path" }));
        }
        let mut opts = crate::inspect::Options::default();
        if let Some(head) = args.get("head").and_then(Json::as_u64) {
            opts.head = head as usize;
        }
        if let Some(hist) = args.get("histogram").and_then(Json::as_bool) {
            opts.histogram = hist;
        }
        if let Some(at_list) = args.get("at").and_then(Json::as_array) {
            for item in at_list {
                let Some(coord) = item.as_str() else {
                    return Err(
                        json!({ "message": "`at` entries must be coordinate strings like \"0\" or \"16,32\"" }),
                    );
                };
                opts.at
                    .push(crate::inspect::parse_index(coord).map_err(|m| json!({ "message": m }))?);
            }
        }
        let mut reports = Vec::with_capacity(paths.len());
        for item in paths {
            let Some(path_str) = item.as_str() else {
                return Err(json!({ "message": "`paths` entries must be strings" }));
            };
            let report = crate::inspect::inspect_file(Path::new(path_str), &opts)
                .map_err(|m| json!({ "message": m }))?;
            reports.push(report);
        }
        let formatted = crate::inspect::format_json(&reports);
        if formatted.is_object() {
            Ok(formatted)
        } else {
            Ok(json!({ "reports": formatted }))
        }
    }
}

impl McpHost for LocalMcpHost {
    fn extra_tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "open",
                title: "Open Scene",
                description: "Open or hot-switch a local `.esn` scene in a persistent warm session (GPU, JIT, or CPU) so `publish`, `compose`, `frame`, and `trace` run live without cold-start overhead.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "scene": { "type": "string", "description": "Path to the `.esn` scene file." },
                        "backend": { "type": "string", "enum": ["jit", "gpu", "cpu"], "description": "Execution backend (defaults to CLI `--backend` or `jit`)." },
                        "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Default logical window size [width, height]." },
                        "scale": { "type": "number", "description": "Display scale factor (default 1.0)." },
                        "library": { "type": "string", "description": "Optional extra Kernel directory or `.ent` file." },
                        "fusion": { "type": "boolean", "description": "Whether pointwise kernel fusion is enabled." }
                    },
                    "required": ["scene"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "attach",
                title: "Attach Live Player",
                description: "Attach to a running `entelechy-player --serve --listen <host:port>` or `entelechy serve --listen <host:port>` door so all tools live-edit and inspect the desktop viewport.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "address": { "type": "string", "description": "TCP address, e.g. \"127.0.0.1:7788\"." }
                    },
                    "required": ["address"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "detach",
                title: "Detach / Close Session",
                description: "Detach from an attached Player or close the current local scene, releasing GPU/Host memory and returning to idle mode.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "frame",
                title: "Evaluate & Render Frame",
                description: "Evaluate one frame (or advance `steps` ticks) and return the rendered picture directly as a native MCP `image/png` block alongside frame timings. Pass `skip_evaluate: true` when attached to a live Player window to grab the current frame without stepping.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "output": { "type": "string", "description": "Scene picture output name (auto-detects the first Image output when omitted)." },
                        "node": { "type": "string", "description": "Optional node id to capture instead of a scene output." },
                        "port": { "type": "string", "description": "Port of `node` (default `result`)." },
                        "skip_evaluate": { "type": "boolean", "description": "Read the current picture without calling `evaluate` first." },
                        "time": { "type": "number", "description": "Session time in seconds." },
                        "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Window size [width, height] in logical pixels." },
                        "scale": { "type": "number", "description": "Display scale factor." },
                        "pointer": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Pointer position [x, y]." },
                        "down": { "type": "boolean", "description": "Whether the primary pointer button is down." },
                        "buttons": { "type": "array", "items": { "type": "integer" }, "description": "Mouse buttons held (0 left, 1 right, 2 middle)." },
                        "keys": { "type": "array", "items": { "type": "integer" }, "description": "Key codes held." },
                        "typed": { "type": "string", "description": "Characters typed this frame." },
                        "scroll": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Scroll wheel delta [dx, dy]." },
                        "steps": { "type": "integer", "description": "Causal frames to advance before capturing the final picture." },
                        "dt": { "type": "number", "description": "Seconds per tick when `steps` is given (default 1/60)." },
                        "until": { "type": "string", "description": "Stop stepping early once `node` or `node.port` element 0 becomes non-zero or non-finite." },
                        "settle": { "type": "boolean", "description": "Wait for async/background nodes to settle." },
                        "measure": { "type": "boolean", "description": "Measure true per-node GPU execution milliseconds." },
                        "nodes": { "type": "array", "items": { "type": "string" }, "description": "Subset of nodes to evaluate or keep materialized." }
                    },
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "check",
                title: "Check Documents",
                description: "Statically parse and compile one or more `.ent` or `.esn` documents without opening a backend or disturbing the active session. Returns manifests, diagnostics, and optional lowered IR.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "paths": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Paths to `.ent` or `.esn` files to check." },
                        "ir": { "type": "boolean", "description": "Include lowered IR listings." }
                    },
                    "required": ["paths"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "inspect",
                title: "Inspect Asset Files",
                description: "Decode `.field`, `.png`, `.ktx2`, `.dds`, `.ppm`, `.pgm`, `.wav`, `.mid`, `.ies`, `.csv`, or `.json` files without running a scene, returning domain, schema, per-column statistics, histograms, and sampled elements.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "paths": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Asset file paths to inspect." },
                        "head": { "type": "integer", "description": "Number of leading elements or rows to include (default 4)." },
                        "at": { "type": "array", "items": { "type": "string" }, "description": "Specific flat indices or coordinates (`\"0\"`, `\"16,32\"`, `\"4,8,2\"`)." },
                        "histogram": { "type": "boolean", "description": "Include discrete value histograms for integer/bool columns." }
                    },
                    "required": ["paths"],
                    "additionalProperties": false
                }),
            },
        ]
    }

    fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json> {
        match name {
            "open" => self.call_open(arguments),
            "attach" => self.call_attach(arguments),
            "detach" => self.call_detach(),
            "frame" => self.call_frame(arguments),
            "check" => self.call_check(arguments),
            "inspect" => self.call_inspect(arguments),
            "status" => self.call_status(),
            "help" => self.call_help(arguments),
            "catalog" => self.call_catalog(arguments),
            other => self.dispatch_protocol(other, arguments),
        }
    }

    fn resources(&self) -> Vec<ResourceSpec> {
        let mut list = vec![
            ResourceSpec {
                uri: "entelechy://status".into(),
                name: "Session Status".into(),
                description: "Current Entelechy MCP session mode, backend, memory, and last frame timings.".into(),
                mime_type: "application/json",
            },
            ResourceSpec {
                uri: "entelechy://reference".into(),
                name: "Entelechy Language & API Reference".into(),
                description: "Complete authoritative Entelechy Kernel, Graph, Authority, and Creation Protocol reference.".into(),
                mime_type: "text/markdown",
            },
        ];
        if !matches!(self.target, Target::Idle) {
            list.push(ResourceSpec {
                uri: "entelechy://graph".into(),
                name: "Active Graph".into(),
                description:
                    "Inputs, params, nodes, bindings, placements, and outputs of the active scene."
                        .into(),
                mime_type: "application/json",
            });
            list.push(ResourceSpec {
                uri: "entelechy://kernels".into(),
                name: "Published Kernels".into(),
                description: "Manifests, generations, and docs of every published Kernel in the active session.".into(),
                mime_type: "application/json",
            });
            list.push(ResourceSpec {
                uri: "entelechy://scene".into(),
                name: "Scene Document".into(),
                description: "Source text of the currently loaded `.esn` scene document.".into(),
                mime_type: "text/plain",
            });
        }
        list
    }

    fn read_resource(&mut self, uri: &str) -> Result<(String, &'static str), Json> {
        match uri {
            "entelechy://status" => {
                let data = self.call_status()?;
                let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string());
                Ok((text, "application/json"))
            }
            "entelechy://reference" => Ok((entelechy_protocol::help::reference(), "text/markdown")),
            "entelechy://graph" => {
                let data = self.dispatch_protocol("graph", &json!({}))?;
                let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string());
                Ok((text, "application/json"))
            }
            "entelechy://kernels" => {
                let data = self.dispatch_protocol("kernels", &json!({}))?;
                let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string());
                Ok((text, "application/json"))
            }
            "entelechy://scene" => {
                let data = self.dispatch_protocol("document", &json!({}))?;
                let text = data
                    .get("text")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned();
                Ok((text, "text/plain"))
            }
            other => Err(json!({ "message": format!("unknown resource `{other}`") })),
        }
    }
}
