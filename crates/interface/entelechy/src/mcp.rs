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
    /// Directories searched for Creation Organs (from `ENTELECHY_ORGANS` and `--organs`).
    pub organ_dirs: Vec<PathBuf>,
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
        organ_dirs: config.organ_dirs.clone(),
        default_window: config.window,
        target: Target::Idle,
        last_frame: None,
        active_capsule: None,
        #[cfg(not(target_arch = "wasm32"))]
        launched_player: None,
    };

    if let Some(address) = config.attach {
        let (client, _) = RemoteClient::connect(&address)?;
        host.target = Target::Attached(client);
    } else if let Some(scene) = &config.options.scene {
        let (session, origin) =
            open_local_session(&config.options, &config.organ_dirs, scene, config.window)?;
        host.target = Target::Local(Box::new(session));
        host.active_capsule = origin;
    }

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    serve_stdio(&mut host, stdin.lock(), stdout.lock()).map_err(|e| e.to_string())
}

pub(crate) fn validate_backend(backend: &str) -> Result<(), String> {
    match backend {
        "cpu" | "jit" | "native" | "gpu" => Ok(()),
        other => Err(format!(
            "--backend takes `cpu`, `jit`, `native`, or `gpu`, not `{other}`"
        )),
    }
}

fn open_local_session(
    options: &SessionOptions,
    organ_dirs: &[PathBuf],
    scene: &Path,
    window: Option<([f32; 2], f32)>,
) -> Result<(Session, Option<ActiveCapsuleOrigin>), String> {
    let scene_str = scene.to_string_lossy();
    if entelechy_session::capsule::transport::WorldUri::is_capsule_target(&scene_str) {
        let opened = entelechy_session::capsule::open_capsule_target(
            &scene_str,
            options,
            "jit",
            entelechy_session::capsule::CapsuleForkMode::Auto,
        )?;
        let mut session = opened.session;
        session.set_window(window);
        if session.runtime().has_device() {
            session.set_clocked(true);
        }
        let origin = ActiveCapsuleOrigin {
            local_path: crate::mcp_capsule::local_capsule_path(&scene_str),
            title: opened.trust.title.clone(),
            world_hash: Some(opened.trust.world_hash),
            attached_root: None,
        };
        return Ok((session, Some(origin)));
    }
    let is_json_organ = scene
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let (mut session, resolved_window) = if is_json_organ {
        let prepared = entelechy_protocol::organ::prepare_organ(
            &scene.display().to_string(),
            organ_dirs,
            options.store(),
        )?;
        let mut opts = options.clone();
        opts.scene = Some(prepared.scene);
        let backend_name = opts.backend.as_deref().unwrap_or("jit");
        let runtime = Session::runtime_for(backend_name, opts.limits)?;
        let mut s = opts.open_over_in(runtime, prepared.store)?;
        s.set_organ_info(Some(prepared.info));
        let win = window.or_else(|| prepared.window.map(|(w, h)| ([w as f32, h as f32], 1.0)));
        (s, win)
    } else {
        (options.open("jit")?, window)
    };
    session.set_window(resolved_window);
    session.restrict_reads()?;
    let _ = session.sync();
    if session.runtime().has_device() {
        session.set_clocked(true);
    }
    Ok((session, None))
}

/// Active backend target driven by [`LocalMcpHost`].
pub(crate) enum Target {
    /// No scene open and no remote session attached.
    Idle,
    /// Warm in-process Entelechy session.
    Local(Box<Session>),
    /// Live TCP JSON-lines bridge to `entelechy-player --serve` or `entelechy serve`.
    Attached(RemoteClient),
}

/// Persistent TCP JSON-lines client connected to a served Creation Protocol door.
pub(crate) struct RemoteClient {
    pub(crate) address: String,
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    next_id: u64,
}

impl RemoteClient {
    fn connect(address: &str) -> Result<(Self, Json), String> {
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
        // Verify the remote endpoint speaks the Creation Protocol and reuse
        // the handshake status for the compact attach summary.
        let status = client.send("status", &json!({})).map_err(|err| {
            let msg = err
                .get("message")
                .and_then(Json::as_str)
                .unwrap_or("unexpected protocol reply");
            format!("attached to `{address}`, but handshake failed: {msg}")
        })?;
        Ok((client, status))
    }

    pub(crate) fn send(&mut self, op: &str, args: &Json) -> Result<Json, Json> {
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

/// Compact 32x18 perceptual sRGB fingerprint of the last captured `frame`
/// for zero-roundtrip quantitative `visual_diff` and `if_changed: true` gating.
pub(crate) struct PerceptualFrame {
    target: String,
    width: u32,
    height: u32,
    thumb: Vec<[f32; 3]>,
    luma_mean: f64,
}

/// Provenance hint remembered when a local or attached MCP session was opened
/// from (or packed into) a `.entc` capsule, enabling atomic in-place re-fold
/// defaults and continuous parent lineage chaining across consecutive packs.
#[derive(Clone, Debug)]
pub(crate) struct ActiveCapsuleOrigin {
    pub(crate) local_path: Option<PathBuf>,
    pub(crate) title: String,
    pub(crate) world_hash: Option<[u8; 32]>,
    pub(crate) attached_root: Option<String>,
}

/// Stateful MCP host implementing [`McpHost`] for the `entelechy mcp` CLI.
pub struct LocalMcpHost {
    pub(crate) base_options: SessionOptions,
    pub(crate) organ_dirs: Vec<PathBuf>,
    pub(crate) default_window: Option<([f32; 2], f32)>,
    pub(crate) target: Target,
    pub(crate) last_frame: Option<PerceptualFrame>,
    pub(crate) active_capsule: Option<ActiveCapsuleOrigin>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) launched_player: Option<std::process::Child>,
}

impl LocalMcpHost {
    /// Creates an idle [`LocalMcpHost`] with the given base options (useful for tests).
    pub fn idle(options: SessionOptions, window: Option<([f32; 2], f32)>) -> Self {
        Self {
            base_options: options,
            organ_dirs: entelechy_protocol::organ::environment_organs(),
            default_window: window,
            target: Target::Idle,
            last_frame: None,
            active_capsule: None,
            #[cfg(not(target_arch = "wasm32"))]
            launched_player: None,
        }
    }

    pub(crate) fn dispatch_protocol(&mut self, op: &str, args: &Json) -> Result<Json, Json> {
        match &mut self.target {
            Target::Idle => Err(json!({
                "message": format!(
                    "`{op}` needs an active session; call `player({{}})` for an instant live 60 FPS stage, `new({{ dir, kind }})` to scaffold a project, `open({{ scene }})` for an existing `.esn`, or `attach` for a running Player"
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

    fn call_status(&mut self, args: &Json) -> Result<Json, Json> {
        let mut status_args = serde_json::Map::new();
        if let Some(u) = args.get("universe").and_then(Json::as_str) {
            status_args.insert("universe".to_owned(), json!(u));
        }
        let status_payload = Json::Object(status_args);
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
                "organ_dirs": self
                    .organ_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>(),
                "hint": "Call `player({})` for an instant live 60 FPS stage, `new({ dir, kind })` to scaffold a project, `open({ scene })` for an existing `.esn`, `organ({ list: true })` to mount a Creation Organ, or `attach` for a running Player. First time? Call `help({ name: \"quickstart\" })` or read `entelechy://quickstart`.",
            })),
            Target::Local(_) => {
                let mut ans = self.dispatch_protocol("status", &status_payload)?;
                if let Some(obj) = ans.as_object_mut() {
                    obj.insert("mode".to_owned(), json!("local"));
                }
                Ok(ans)
            }
            Target::Attached(remote) => {
                let addr = remote.address.clone();
                let mut ans = remote.send("status", &status_payload)?;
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

    fn call_verify(&mut self, args: &Json) -> Result<Json, Json> {
        match &mut self.target {
            Target::Idle => entelechy_protocol::verify_target(args),
            Target::Local(_) | Target::Attached(_) => self.dispatch_protocol("verify", args),
        }
    }

    /// Builds a concise session summary for `open` and `attach` so clients get
    /// immediate orientation (scene, backend, counts, outputs, live params, and
    /// any refusal/fault) without dumping full memory maps or per-node timings.
    /// Call the explicit `status` tool whenever the full census is needed.
    pub(crate) fn compact_session_summary(
        &mut self,
        initial_status: Option<Json>,
    ) -> Result<Json, Json> {
        let status = match initial_status {
            Some(s) => s,
            None => self.dispatch_protocol("status", &json!({}))?,
        };
        let loaded = status
            .get("loaded")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let mut summary = serde_json::Map::new();
        summary.insert("loaded".to_owned(), json!(loaded));
        if let Some(scene) = status.get("scene").and_then(Json::as_str) {
            summary.insert("scene".to_owned(), json!(scene));
        }
        if let Some(storage) = status.get("storage").and_then(Json::as_str) {
            summary.insert("storage".to_owned(), json!(storage));
        }
        if let Some(backend) = status.get("backend").and_then(Json::as_str) {
            summary.insert("backend".to_owned(), json!(backend));
        }
        if let Some(nodes) = status.get("nodes").and_then(Json::as_u64) {
            summary.insert("nodes".to_owned(), json!(nodes));
        }
        if let Some(kernels) = status.get("kernels").and_then(Json::as_u64) {
            summary.insert("kernels".to_owned(), json!(kernels));
        }
        if let Some(frame) = status.get("frame").and_then(Json::as_u64) {
            summary.insert("frame".to_owned(), json!(frame));
        }
        if let Some(frame_ms) = status
            .get("last_frame")
            .and_then(|lf| lf.get("frame_ms"))
            .and_then(Json::as_f64)
        {
            summary.insert("frame_ms".to_owned(), json!(round_ms(frame_ms)));
        }
        if let Some(refused) = status.get("refused").filter(|v| !v.is_null()) {
            summary.insert("refused".to_owned(), refused.clone());
        }
        if let Some(organ) = status.get("organ").filter(|v| !v.is_null()) {
            summary.insert("organ".to_owned(), organ.clone());
        }
        if let Some(capsule) = status.get("capsule").filter(|v| !v.is_null()) {
            summary.insert("capsule".to_owned(), capsule.clone());
        }
        if let Some(forked_from) = status.get("forked_from").filter(|v| !v.is_null()) {
            summary.insert("forked_from".to_owned(), forked_from.clone());
        }
        if status.get("failing").and_then(Json::as_bool) == Some(true) {
            summary.insert("failing".to_owned(), json!(true));
        }
        if loaded && let Ok(graph) = self.dispatch_protocol("graph", &json!({})) {
            if let Some(name) = graph.get("name").and_then(Json::as_str) {
                summary.insert("graph".to_owned(), json!(name));
            }
            if let Some(outputs) = graph.get("outputs").and_then(Json::as_array) {
                let list: Vec<Json> = outputs
                    .iter()
                    .filter_map(|o| {
                        let name = o.get("name").and_then(Json::as_str)?;
                        match o.get("to").and_then(Json::as_str) {
                            Some(device) => Some(json!(format!("{name} -> {device}"))),
                            None => Some(json!(name)),
                        }
                    })
                    .collect();
                summary.insert("outputs".to_owned(), Json::Array(list));
            }
            if let Some(params) = graph.get("params").and_then(Json::as_array) {
                let mut map = serde_json::Map::new();
                for p in params {
                    if let Some(name) = p.get("name").and_then(Json::as_str) {
                        let val = p
                            .get("value")
                            .or_else(|| p.get("default"))
                            .cloned()
                            .unwrap_or(Json::Null);
                        map.insert(name.to_owned(), val);
                    }
                }
                summary.insert("params".to_owned(), Json::Object(map));
            }
        }
        Ok(Json::Object(summary))
    }

    pub(crate) fn call_open(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(scene) = args
            .get("scene")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(json!({ "message": "`open` requires string `scene` path" }));
        };
        let force_local = args.get("local").and_then(Json::as_bool).unwrap_or(false);
        let overlay = args.get("overlay").and_then(Json::as_bool).unwrap_or(false);

        if !force_local && let Target::Attached(remote) = &mut self.target {
            let local_only: Vec<&str> = ["backend", "window", "scale", "library", "fusion"]
                .into_iter()
                .filter(|k| args.get(*k).is_some())
                .collect();
            if !local_only.is_empty() {
                return Err(json!({
                    "message": format!(
                        "while attached to a live Player, `open` switches that window in place and does not take {}; pass `local: true` to open a separate local headless session instead",
                        local_only.join(", ")
                    ),
                }));
            }
            let addr = remote.address.clone();
            let mut open_payload = json!({ "scene": scene });
            if overlay {
                open_payload["overlay"] = json!(true);
            }
            if let Some(fork) = args.get("fork").and_then(Json::as_bool) {
                open_payload["fork"] = json!(fork);
            }
            let remote_ans = remote.send("open", &open_payload)?;
            self.last_frame = None;
            if entelechy_session::capsule::transport::WorldUri::is_capsule_target(scene) {
                let title = remote_ans
                    .get("title")
                    .and_then(Json::as_str)
                    .unwrap_or("untitled-world")
                    .to_owned();
                let world_hash = remote_ans
                    .get("capsule")
                    .and_then(|c| c.get("world_hash"))
                    .and_then(Json::as_str)
                    .and_then(|h| crate::pq_cmd::parse_parent_world_hash(h).ok());
                let attached_root = remote_ans
                    .get("scene")
                    .and_then(Json::as_str)
                    .map(str::to_owned);
                self.active_capsule = Some(ActiveCapsuleOrigin {
                    local_path: crate::mcp_capsule::local_capsule_path(scene),
                    title,
                    world_hash,
                    attached_root,
                });
            } else {
                self.active_capsule = None;
            }
            let summary = self.compact_session_summary(None)?;
            let mut out = serde_json::Map::new();
            out.insert("mode".to_owned(), json!("attached"));
            out.insert("address".to_owned(), json!(addr));
            out.insert(
                "opened".to_owned(),
                remote_ans
                    .get("opened")
                    .cloned()
                    .unwrap_or_else(|| json!(scene)),
            );
            if let Some(title) = remote_ans.get("title") {
                out.insert("title".to_owned(), title.clone());
            }
            if let Some(kind) = remote_ans.get("kind") {
                out.insert("kind".to_owned(), kind.clone());
            }
            if let Some(capsule) = remote_ans.get("capsule") {
                out.insert("capsule".to_owned(), capsule.clone());
            }
            if let Some(warnings) = remote_ans.get("warnings") {
                out.insert("warnings".to_owned(), warnings.clone());
            }
            if let Some(organ) = remote_ans.get("organ") {
                out.insert("organ".to_owned(), organ.clone());
            }
            out.insert("summary".to_owned(), summary);
            return Ok(Json::Object(out));
        }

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

        let is_capsule = entelechy_session::capsule::transport::WorldUri::is_capsule_target(scene);
        if is_capsule {
            let fork_mode = match args.get("fork").and_then(Json::as_bool) {
                Some(true) => entelechy_session::capsule::CapsuleForkMode::RequireFork,
                Some(false) => entelechy_session::capsule::CapsuleForkMode::BundleOnly,
                None => entelechy_session::capsule::CapsuleForkMode::Auto,
            };
            let opened =
                entelechy_session::capsule::open_capsule_target(scene, &opts, "jit", fork_mode)
                    .map_err(|m| json!({ "message": m }))?;
            let mut session = opened.session;
            session.set_window(window);
            if session.runtime().has_device() {
                session.set_clocked(true);
            }
            let cap_json =
                crate::mcp_capsule::capsule_trust_json(&opened.trust, Some(opened.forked_overlay));
            self.target = Target::Local(Box::new(session));
            self.last_frame = None;
            self.active_capsule = Some(ActiveCapsuleOrigin {
                local_path: crate::mcp_capsule::local_capsule_path(scene),
                title: opened.trust.title.clone(),
                world_hash: Some(opened.trust.world_hash),
                attached_root: None,
            });
            let summary = self.compact_session_summary(None)?;
            let mut out = serde_json::Map::new();
            out.insert("mode".to_owned(), json!("local"));
            out.insert("opened".to_owned(), json!(scene));
            out.insert("capsule".to_owned(), cap_json);
            if !opened.warnings.is_empty() {
                out.insert("warnings".to_owned(), json!(opened.warnings));
            }
            out.insert("summary".to_owned(), summary);
            return Ok(Json::Object(out));
        }

        let is_json_organ = Path::new(scene)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let (mut session, resolved_window) = if overlay || is_json_organ {
            let prepared =
                entelechy_protocol::organ::prepare_organ(scene, &self.organ_dirs, opts.store())
                    .map_err(|m| json!({ "message": m }))?;
            opts.scene = Some(prepared.scene);
            let backend_name = opts.backend.as_deref().unwrap_or("jit");
            let runtime = Session::runtime_for(backend_name, opts.limits)
                .map_err(|m| json!({ "message": m }))?;
            let mut s = opts
                .open_over_in(runtime, prepared.store)
                .map_err(|m| json!({ "message": m }))?;
            s.set_organ_info(Some(prepared.info));
            let win = window.or_else(|| prepared.window.map(|(w, h)| ([w as f32, h as f32], 1.0)));
            (s, win)
        } else {
            (
                opts.open("jit").map_err(|m| json!({ "message": m }))?,
                window,
            )
        };
        session.set_window(resolved_window);
        session
            .restrict_reads()
            .map_err(|m| json!({ "message": m }))?;
        let sync_events = session.sync();
        if session.runtime().has_device() {
            session.set_clocked(true);
        }
        let errors: Vec<String> = sync_events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    entelechy_session::Event::Rejected { .. }
                        | entelechy_session::Event::SceneRejected(_)
                )
            })
            .map(ToString::to_string)
            .collect();
        self.target = Target::Local(Box::new(session));
        self.last_frame = None;
        self.active_capsule = None;
        let summary = self.compact_session_summary(None)?;
        let mut out = serde_json::Map::new();
        out.insert("mode".to_owned(), json!("local"));
        out.insert("opened".to_owned(), json!(scene));
        if !errors.is_empty() {
            out.insert("errors".to_owned(), json!(errors));
        }
        out.insert("summary".to_owned(), summary);
        Ok(Json::Object(out))
    }

    pub(crate) fn call_attach(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(address) = args
            .get("address")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(
                json!({ "message": "`attach` requires string `address` (e.g. \"127.0.0.1:7788\")" }),
            );
        };
        let (client, initial_status) =
            RemoteClient::connect(address).map_err(|m| json!({ "message": m }))?;
        self.target = Target::Attached(client);
        self.last_frame = None;
        self.active_capsule = None;
        let summary = self.compact_session_summary(Some(initial_status))?;
        Ok(json!({
            "mode": "attached",
            "address": address,
            "summary": summary,
        }))
    }

    pub(crate) fn call_detach(&mut self, args: &Json) -> Result<Json, Json> {
        let was = match &self.target {
            Target::Idle => "idle",
            Target::Local(_) => "local",
            Target::Attached(_) => "attached",
        };
        let close_player = args
            .get("close_player")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        self.target = Target::Idle;
        self.last_frame = None;
        self.active_capsule = None;
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut closed_player = false;
        #[cfg(not(target_arch = "wasm32"))]
        if close_player && let Some(mut child) = self.launched_player.take() {
            let _ = child.kill();
            let _ = child.wait();
            closed_player = true;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = close_player;
        let mut out = json!({
            "mode": "idle",
            "previous": was,
            "detached": true,
        });
        if closed_player {
            out["closed_player"] = json!(true);
        }
        Ok(out)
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
        let if_changed = args
            .get("if_changed")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let measure = args.get("measure").and_then(Json::as_bool).unwrap_or(false);
        let universe = args
            .get("universe")
            .and_then(Json::as_str)
            .map(str::to_owned);

        let mut applied_params = None;
        if let Some(params_val) = args.get("params") {
            let Some(map) = params_val.as_object() else {
                return Err(json!({
                    "message": "`params` must be an object mapping param names to values",
                }));
            };
            if !map.is_empty() {
                if skip_eval {
                    return Err(json!({
                        "message": "`frame` cannot combine non-empty `params` with `skip_evaluate: true`",
                    }));
                }
                let mut param_req = json!({ "values": params_val });
                if let Some(u) = &universe {
                    param_req["universe"] = json!(u);
                }
                let res = self.dispatch_protocol("param", &param_req)?;
                applied_params = res.get("values").cloned();
            }
        }

        let evaluation = if skip_eval {
            None
        } else {
            let mut eval_args = serde_json::Map::new();
            for key in [
                "time", "rate", "queued", "window", "scale", "pointer", "down", "buttons", "keys",
                "text", "wheel", "steps", "dt", "until", "settle", "measure", "nodes", "universe",
            ] {
                if let Some(v) = args.get(key) {
                    eval_args.insert(key.to_owned(), v.clone());
                }
            }
            let has_until = eval_args.contains_key("until");
            let requested_steps = eval_args.get("steps").and_then(Json::as_u64);
            let dt = eval_args
                .get("dt")
                .and_then(Json::as_f64)
                .unwrap_or(1.0 / 60.0);

            if !has_until && let Some(steps) = requested_steps {
                if steps > 1 {
                    // Advance the first `steps - 1` frames in fast warp mode
                    // (skipping unasked visual outputs), then run one full
                    // `evaluate` for frame `steps` so the rendered picture is
                    // always materialized for `read` at the exact Nth step.
                    let mut warp_args = eval_args.clone();
                    warp_args.insert("steps".to_owned(), json!(steps - 1));
                    warp_args.remove("measure");
                    let warp = self.dispatch_protocol("evaluate", &Json::Object(warp_args))?;

                    let mut final_args = eval_args;
                    final_args.remove("steps");
                    final_args.remove("dt");
                    final_args.remove("until");
                    final_args.remove("text");
                    final_args.remove("wheel");
                    if let Some(t) = warp.get("time").and_then(Json::as_f64) {
                        final_args.insert("time".to_owned(), json!(t + dt));
                    }
                    let final_raw =
                        self.dispatch_protocol("evaluate", &Json::Object(final_args))?;
                    let mut combined = if measure {
                        final_raw
                    } else {
                        compact_evaluation(&final_raw)
                    };
                    if let Some(obj) = combined.as_object_mut() {
                        obj.insert("steps".to_owned(), json!(steps));
                        if let Some(t) = warp.get("time").and_then(Json::as_f64) {
                            obj.insert("time".to_owned(), json!(t + dt));
                        }
                    }
                    Some(combined)
                } else {
                    // `steps == 1`: one regular `evaluate` advances one frame
                    // and materializes the picture output directly.
                    eval_args.remove("steps");
                    eval_args.remove("dt");
                    let raw = self.dispatch_protocol("evaluate", &Json::Object(eval_args))?;
                    Some(if measure {
                        raw
                    } else {
                        compact_evaluation(&raw)
                    })
                }
            } else {
                let raw = self.dispatch_protocol("evaluate", &Json::Object(eval_args.clone()))?;
                if has_until {
                    // Ensure visual outputs exist after a conditional warp.
                    let mut render_args = eval_args;
                    render_args.remove("steps");
                    render_args.remove("dt");
                    render_args.remove("until");
                    render_args.remove("text");
                    render_args.remove("wheel");
                    if let Some(t) = raw.get("time").and_then(Json::as_f64) {
                        render_args.insert("time".to_owned(), json!(t));
                    }
                    let _ = self.dispatch_protocol("evaluate", &Json::Object(render_args));
                }
                Some(if measure {
                    raw
                } else {
                    compact_evaluation(&raw)
                })
            }
        };

        let mut read_args = serde_json::Map::new();
        read_args.insert("format".to_owned(), json!("png"));
        if let Some(u) = &universe {
            read_args.insert("universe".to_owned(), json!(u));
        }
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
                None => self.resolve_picture_output(universe.as_deref())?,
            };
            read_args.insert("output".to_owned(), json!(output));
            output
        };

        let mut pic = self.dispatch_protocol("read", &Json::Object(read_args))?;
        let cache_key = match &universe {
            Some(u) => format!("{u}:{target_label}"),
            None => target_label.clone(),
        };
        let mut visual_diff = None;
        let mut unchanged = false;
        if let Some(b64) = pic.get("data").and_then(Json::as_str)
            && let Some(fp) = perceptual_from_png_b64(&cache_key, b64)
        {
            let (diff_json, is_changed) = diff_perceptual(self.last_frame.as_ref(), &fp);
            visual_diff = Some(diff_json);
            unchanged = !is_changed;
            self.last_frame = Some(fp);
        }
        if let Some(obj) = pic.as_object_mut() {
            obj.insert("target".to_owned(), json!(target_label));
            if let Some(u) = &universe {
                obj.insert("universe".to_owned(), json!(u));
            }
            if let Some(params) = applied_params {
                obj.insert("params".to_owned(), params);
            }
            if let Some(eval) = evaluation {
                obj.insert("evaluation".to_owned(), eval);
            }
            if let Some(diff) = visual_diff {
                obj.insert("visual_diff".to_owned(), diff);
            }
            if if_changed && unchanged {
                obj.remove("data");
                obj.remove("format");
                obj.insert("unchanged".to_owned(), json!(true));
            }
        }
        Ok(pic)
    }

    fn call_attention(&mut self, args: &Json) -> Result<Json, Json> {
        let watch_ms = args
            .get("watch_ms")
            .and_then(Json::as_u64)
            .unwrap_or(0)
            .min(30_000);
        if watch_ms == 0 || !matches!(self.target, Target::Attached(_)) {
            return self.dispatch_protocol("attention", args);
        }
        let since_ev = args.get("since").and_then(Json::as_u64);
        let since_vis = args.get("since_visual").and_then(Json::as_u64);
        let mut poll_args = args.as_object().cloned().unwrap_or_default();
        poll_args.remove("include_frame");
        poll_args.remove("crop");
        poll_args.remove("probe");
        poll_args.remove("nodes");
        poll_args.remove("clear_strokes");
        poll_args.remove("mark");
        poll_args.remove("intent_id");
        poll_args.remove("intent_status");
        poll_args.remove("progress");
        poll_args.remove("reply");
        poll_args.remove("watch_ms");
        let poll_payload = Json::Object(poll_args);

        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(watch_ms);
        let mut baseline_ev = since_ev;
        let mut baseline_vis = since_vis;
        loop {
            let peek = self.dispatch_protocol("attention", &poll_payload)?;
            let cur_ev = peek.get("seq").and_then(Json::as_u64).unwrap_or(0);
            let cur_vis = peek.get("visual_seq").and_then(Json::as_u64).unwrap_or(0);
            let has_pending = peek
                .get("pending_mentions")
                .and_then(Json::as_array)
                .is_some_and(|arr| !arr.is_empty());
            let ev_moved = match baseline_ev {
                Some(prev) => cur_ev > prev,
                None => {
                    baseline_ev = Some(cur_ev);
                    false
                }
            };
            let vis_moved = match baseline_vis {
                Some(prev) => cur_vis > prev,
                None => {
                    baseline_vis = Some(cur_vis);
                    false
                }
            };
            if ev_moved || vis_moved || has_pending || std::time::Instant::now() >= deadline {
                let mut final_args = args.as_object().cloned().unwrap_or_default();
                final_args.remove("watch_ms");
                if since_ev.is_none()
                    && let Some(b) = baseline_ev
                {
                    final_args.insert("since".to_owned(), json!(b));
                }
                if since_vis.is_none()
                    && let Some(b) = baseline_vis
                {
                    final_args.insert("since_visual".to_owned(), json!(b));
                }
                let mut ans = self.dispatch_protocol("attention", &Json::Object(final_args))?;
                if let Some(obj) = ans.as_object_mut() {
                    obj.insert("watched".to_owned(), json!(true));
                    obj.insert(
                        "woke_on_change".to_owned(),
                        json!(ev_moved || vis_moved || has_pending),
                    );
                }
                return Ok(ans);
            }
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
    }

    fn resolve_picture_output(&mut self, universe: Option<&str>) -> Result<String, Json> {
        let graph_args = match universe {
            Some(u) => json!({ "universe": u }),
            None => json!({}),
        };
        let graph = self.dispatch_protocol("graph", &graph_args)?;
        let Some(outputs) = graph.get("outputs").and_then(Json::as_array) else {
            return Ok("result".to_owned());
        };
        if let Some(pic) = outputs.iter().find(|o| {
            let unrouted = o.get("to").is_none_or(Json::is_null);
            let ty = o.get("type").and_then(Json::as_str).unwrap_or("");
            unrouted || ty == "Image" || ty.starts_with("Grid<Vec4")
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
        let mut tools = vec![
            ToolSpec {
                name: "open",
                title: "Open Scene or Capsule",
                description: "Open or switch to a scene or Post-Quantum `.entc` World Capsule. When attached to a live `entelechy-player --serve` window, switches that desktop window in place over its warm GPU backend (accepting `.esn`, `.entc`, `ent://<hash>`, `.replay`, `.ent`, or a project folder). When idle/local (or with `local: true`), opens a persistent warm local session; for a forkable `.entc` (or `ent://` / `http(s)://` capsule), verifies it under zero-trust bounds and mounts its signed sources into a zero-disk-touch writable CoW overlay ready for live editing and re-folding (`capsule`). Returns a compact `summary` (scene, outputs, declared `params`, and capsule provenance).".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "scene": { "type": "string", "description": "Path to a `.esn` scene, `.entc` capsule, `ent://<world_hash>`, `http(s)://...` capsule URL, `.replay`, `.ent`, `.json` organ, or project folder." },
                        "fork": { "type": "boolean", "description": "For `.entc` / `ent://` capsules: omit for automatic mode (forks signed sources into a live writable overlay, falling back to read-only bundle for `--no-source` capsules); pass `true` to require a live fork or `false` to run the compiled bundle read-only." },
                        "overlay": { "type": "boolean", "description": "Mount a `.esn` scene read-only under a writable in-memory overlay so disk files stay untouched." },
                        "local": { "type": "boolean", "description": "When attached to a live Player, pass `true` to open a separate local headless session instead of switching the Player window." },
                        "backend": { "type": "string", "enum": ["jit", "native", "gpu", "cpu"], "description": "Execution backend for a local session (defaults to CLI `--backend` or `jit`)." },
                        "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Default logical window size [width, height] for a local session." },
                        "scale": { "type": "number", "description": "Display scale factor for a local session (default 1.0)." },
                        "library": { "type": "string", "description": "Optional extra Kernel directory or `.ent` file for a local session." },
                        "fusion": { "type": "boolean", "description": "Whether pointwise kernel fusion is enabled for a local session." }
                    },
                    "required": ["scene"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "attach",
                title: "Attach Live Player",
                description: "Attach to a running `entelechy-player --serve --listen <host:port>` or `entelechy serve --listen <host:port>` door so all tools live-edit and inspect the desktop viewport. Returns a compact `summary` (scene, outputs, declared `params`); call `status` for full memory and per-node timings.".into(),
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
                description: "Detach from an attached Player or close the current local scene, releasing GPU/Host memory and returning to idle mode. Pass `close_player: true` to also close a desktop Player window launched by `player`.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "close_player": { "type": "boolean", "description": "When true, terminate a desktop Player window launched by `player` (default false so the user can keep using it)." }
                    },
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "frame",
                title: "Evaluate & Render Frame",
                description: "Atomically apply optional `params`, evaluate one fresh frame (or advance `steps` ticks), and return the rendered picture directly as a native MCP `image/png` block alongside concise timings. Default (`skip_evaluate: false`) evaluates synchronously on both local sessions and attached live Players so prior `param`/`compose`/`publish` edits are guaranteed visible in the returned PNG. Pass `skip_evaluate: true` only to peek at the last rendered frame without stepping, or `measure: true` for full per-node GPU timings and placements.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "params": { "type": "object", "additionalProperties": {}, "description": "Optional `{param: value}` overrides applied atomically right before evaluating and capturing this frame." },
                        "output": { "type": "string", "description": "Scene picture output name (auto-detects the first screen picture output when omitted)." },
                        "node": { "type": "string", "description": "Optional node id to capture instead of a scene output." },
                        "port": { "type": "string", "description": "Port of `node` (default `result`)." },
                        "skip_evaluate": { "type": "boolean", "description": "Peek at the last rendered picture without calling `evaluate` first (cannot be combined with non-empty `params`)." },
                        "if_changed": { "type": "boolean", "description": "Omit the PNG payload and return `unchanged: true` alongside `visual_diff` when the rendered picture is perceptually identical to the last captured frame." },
                        "time": { "type": "number", "description": "Session time in seconds." },
                        "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Window size [width, height] in logical pixels." },
                        "scale": { "type": "number", "description": "Display scale factor." },
                        "pointer": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Pointer position [x, y]." },
                        "down": { "type": "boolean", "description": "Whether the primary pointer button is down." },
                        "buttons": { "type": "array", "items": { "type": "integer" }, "description": "Mouse buttons held (0 left, 1 right, 2 middle)." },
                        "keys": { "type": "array", "items": { "type": "integer" }, "description": "Key codes held." },
                        "text": { "type": "string", "description": "Characters typed this frame." },
                        "wheel": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Scroll wheel delta [dx, dy]." },
                        "steps": { "type": "integer", "description": "Causal frames to advance before capturing the final picture." },
                        "dt": { "type": "number", "description": "Seconds per tick when `steps` is given (default 1/60)." },
                        "until": { "type": "string", "description": "Stop stepping early once `node` or `node.port` element 0 becomes non-zero or non-finite." },
                        "settle": { "type": "boolean", "description": "Wait for async/background nodes to settle." },
                        "measure": { "type": "boolean", "description": "Measure true per-node GPU execution milliseconds and include the full evaluation report." },
                        "nodes": { "type": "array", "items": { "type": "string" }, "description": "Subset of nodes to evaluate or keep materialized." },
                        "universe": { "type": "string", "description": "Optional Multiverse branch name to evaluate and capture without disturbing HEAD or sibling branches." }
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
        ];
        tools.extend(crate::mcp_tools::delivery_tools());
        tools.push(crate::mcp_capsule::capsule_tool());
        tools
    }

    fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json> {
        match name {
            "open" => self.call_open(arguments),
            "attach" => self.call_attach(arguments),
            "detach" => self.call_detach(arguments),
            "frame" => self.call_frame(arguments),
            "check" => self.call_check(arguments),
            "inspect" => self.call_inspect(arguments),
            "new" => self.call_new(arguments),
            "save" => self.call_save(arguments),
            "organ" => self.call_organ(arguments),
            "player" => self.call_player(arguments),
            "replay" => self.call_replay(arguments),
            "import" => self.call_import(arguments),
            "export" => self.call_export(arguments),
            "capsule" => self.call_capsule(arguments),
            "status" => self.call_status(arguments),
            "help" => self.call_help(arguments),
            "catalog" => self.call_catalog(arguments),
            "verify" => self.call_verify(arguments),
            "attention" => self.call_attention(arguments),
            other => self.dispatch_protocol(other, arguments),
        }
    }

    fn resources(&self) -> Vec<ResourceSpec> {
        let mut list = vec![
            ResourceSpec {
                uri: "entelechy://quickstart".into(),
                name: "Entelechy MCP Quickstart".into(),
                description: "Compact first-time onboarding guide: 3-step live creation loop, 6 core `.ent` laws, and runnable picture/game/audio skeletons.".into(),
                mime_type: "text/markdown",
            },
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
            list.push(ResourceSpec {
                uri: "entelechy://attention".into(),
                name: "Shared Viewport Attention".into(),
                description: "Live human viewport focus (pointer, clicks, drags, scroll, keys, preview, pause, visual_seq, recent gestures, and active AI reticle).".into(),
                mime_type: "application/json",
            });
            list.push(ResourceSpec {
                uri: "entelechy://viewport".into(),
                name: "Live Viewport Telemetry".into(),
                description: "Combined live snapshot of shared attention (`visual_seq`, strokes), zero-stall GPU hardware timestamps (`last_frame.bottleneck`, per-node `gpu_millis`), and VRAM totals.".into(),
                mime_type: "application/json",
            });
        }
        list
    }

    fn read_resource(&mut self, uri: &str) -> Result<(String, &'static str), Json> {
        match uri {
            "entelechy://quickstart" => {
                Ok((entelechy_protocol::help::quickstart(), "text/markdown"))
            }
            "entelechy://status" => {
                let data = self.call_status(&json!({}))?;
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
            "entelechy://attention" => {
                let data = self.dispatch_protocol("attention", &json!({}))?;
                let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string());
                Ok((text, "application/json"))
            }
            "entelechy://viewport" => {
                let status = self.call_status(&json!({}))?;
                let data = json!({
                    "scene": status.get("scene").cloned().unwrap_or(Json::Null),
                    "backend": status.get("backend").cloned().unwrap_or(Json::Null),
                    "frame": status.get("frame").cloned().unwrap_or(Json::Null),
                    "failing": status.get("failing").cloned().unwrap_or(Json::Null),
                    "attention": status.get("attention").cloned().unwrap_or(Json::Null),
                    "last_frame": status.get("last_frame").cloned().unwrap_or(Json::Null),
                    "memory": status.get("memory").cloned().unwrap_or(Json::Null),
                });
                let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string());
                Ok((text, "application/json"))
            }
            other => Err(json!({ "message": format!("unknown resource `{other}`") })),
        }
    }
}

fn round_ms(ms: f64) -> f64 {
    let r = (ms * 1000.0).round() / 1000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn compact_evaluation(eval: &Json) -> Json {
    if eval.get("steps").is_some() {
        return eval.clone();
    }
    let mut out = serde_json::Map::new();
    let executed = eval
        .get("executed")
        .and_then(Json::as_array)
        .map_or(0, Vec::len);
    let reused = eval
        .get("reused")
        .and_then(Json::as_array)
        .map_or(0, Vec::len);
    out.insert("executed".to_owned(), json!(executed));
    out.insert("reused".to_owned(), json!(reused));
    if let Some(timings) = eval.get("timings").and_then(Json::as_array) {
        let total: f64 = timings
            .iter()
            .filter_map(|row| row.get("millis").and_then(Json::as_f64))
            .sum();
        out.insert("total_ms".to_owned(), json!(round_ms(total)));
    }
    if let Some(dev) = eval.get("device").and_then(Json::as_object) {
        if let Some(busy) = dev.get("busy").and_then(Json::as_f64) {
            out.insert("device_ms".to_owned(), json!(round_ms(busy)));
        }
        if let Some(src) = dev.get("source").and_then(Json::as_str) {
            out.insert("device_source".to_owned(), json!(src));
        }
        if let Some(nodes) = dev.get("nodes").and_then(Json::as_array)
            && !nodes.is_empty()
        {
            let mut sorted: Vec<(&str, f64)> = nodes
                .iter()
                .filter_map(|row| Some((row.get("node")?.as_str()?, row.get("millis")?.as_f64()?)))
                .collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<Json> = sorted
                .into_iter()
                .take(3)
                .map(|(n, ms)| json!({ "node": n, "gpu_millis": round_ms(ms) }))
                .collect();
            out.insert("device_top".to_owned(), Json::Array(top));
        }
    }
    if let Some(measured) = eval.get("measured").and_then(Json::as_bool) {
        out.insert("measured".to_owned(), json!(measured));
    }
    for key in ["pending", "reset", "migrated"] {
        if let Some(arr) = eval.get(key).and_then(Json::as_array)
            && !arr.is_empty()
        {
            out.insert(key.to_owned(), Json::Array(arr.clone()));
        }
    }
    if let Some(ignored) = eval.get("ignored") {
        out.insert("ignored".to_owned(), ignored.clone());
    }
    if let Some(note) = eval.get("note") {
        out.insert("note".to_owned(), note.clone());
    }
    Json::Object(out)
}

const PERCEPTUAL_W: usize = 32;
const PERCEPTUAL_H: usize = 18;

fn round4(v: f64) -> f64 {
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn perceptual_from_png_b64(target: &str, b64: &str) -> Option<PerceptualFrame> {
    let bytes = entelechy_formats::base64::unbase64(b64).ok()?;
    let decoded = entelechy_formats::png::decode(&bytes).ok()?;
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let ch = decoded.channels;
    if w == 0 || h == 0 || ch == 0 {
        return None;
    }
    let mut thumb = Vec::with_capacity(PERCEPTUAL_W * PERCEPTUAL_H);
    let mut luma_sum = 0.0f64;
    for ty in 0..PERCEPTUAL_H {
        let sy = ((ty * h) / PERCEPTUAL_H).min(h - 1);
        for tx in 0..PERCEPTUAL_W {
            let sx = ((tx * w) / PERCEPTUAL_W).min(w - 1);
            let idx = (sy * w + sx) * ch;
            let r = decoded.samples.get(idx).copied().unwrap_or(0.0);
            let g = if ch >= 2 {
                decoded.samples.get(idx + 1).copied().unwrap_or(r)
            } else {
                r
            };
            let b = if ch >= 3 {
                decoded.samples.get(idx + 2).copied().unwrap_or(r)
            } else {
                r
            };
            thumb.push([r, g, b]);
            luma_sum += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
        }
    }
    let count = (PERCEPTUAL_W * PERCEPTUAL_H) as f64;
    Some(PerceptualFrame {
        target: target.to_owned(),
        width: decoded.width,
        height: decoded.height,
        thumb,
        luma_mean: luma_sum / count,
    })
}

fn diff_perceptual(prev: Option<&PerceptualFrame>, cur: &PerceptualFrame) -> (Json, bool) {
    let Some(prev) = prev.filter(|p| p.target == cur.target && p.thumb.len() == cur.thumb.len())
    else {
        return (
            json!({
                "changed": true,
                "first": true,
                "luma_mean": round4(cur.luma_mean),
            }),
            true,
        );
    };
    let size_changed = prev.width != cur.width || prev.height != cur.height;
    let mut abs_sum = 0.0f64;
    let mut max_diff = 0.0f64;
    let mut changed_cells = 0usize;
    for (a, b) in prev.thumb.iter().zip(&cur.thumb) {
        let dr = f64::from((a[0] - b[0]).abs());
        let dg = f64::from((a[1] - b[1]).abs());
        let db = f64::from((a[2] - b[2]).abs());
        let cell_mean = (dr + dg + db) / 3.0;
        let cell_max = dr.max(dg).max(db);
        abs_sum += cell_mean;
        if cell_max > max_diff {
            max_diff = cell_max;
        }
        if cell_max >= 0.015 {
            changed_cells += 1;
        }
    }
    let n = cur.thumb.len().max(1) as f64;
    let mean_abs_diff = abs_sum / n;
    let changed_ratio = changed_cells as f64 / n;
    let changed = size_changed || mean_abs_diff >= 0.001 || max_diff >= 0.015;
    (
        json!({
            "changed": changed,
            "size_changed": size_changed,
            "mean_abs_diff": round4(mean_abs_diff),
            "max_diff": round4(max_diff),
            "changed_ratio": round4(changed_ratio),
            "luma_mean": round4(cur.luma_mean),
            "prev_luma_mean": round4(prev.luma_mean),
        }),
        changed,
    )
}
