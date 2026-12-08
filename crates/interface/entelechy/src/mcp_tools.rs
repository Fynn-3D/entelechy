//! Self-contained project lifecycle, verification, and asset/deliverable
//! pipeline tools for `entelechy mcp`: `new`, `player`, `replay`, `import`,
//! and `export`.

use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};

use entelechy_protocol::mcp::ToolSpec;

use crate::mcp::{LocalMcpHost, Target, validate_backend};

/// Tool schemas for the end-to-end pure-MCP creation and delivery pipeline.
pub(crate) fn delivery_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "new",
            title: "Create New Project",
            description: "Scaffold a runnable Entelechy project (`scene.esn`, `kernels/<name>.ent`, `tests/<name>.replay`, `README.md`) in a new directory and optionally open it immediately (switching an attached live Player in place, or opening a warm local session).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "dir": { "type": "string", "description": "Target directory to create (must not already contain `scene.esn`)." },
                    "kind": { "type": "string", "enum": ["picture", "sound", "game"], "description": "Starter template kind (default `picture`)." },
                    "name": { "type": "string", "description": "Kernel namespace and file stem (defaults to directory name)." },
                    "open": { "type": "boolean", "description": "Open the newly created scene right away (default true)." },
                    "backend": { "type": "string", "enum": ["jit", "gpu", "cpu"], "description": "Backend when opening locally (ignored when attached to a live Player)." }
                },
                "required": ["dir"],
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "player",
            title: "Launch Live Desktop Player",
            description: "Launch a live 60 FPS `entelechy-player --serve` desktop window and automatically attach this MCP session to it for human-AI co-creation. If already attached to a live Player, reuses it (switching its scene in place when `scene` is passed) unless `new_window: true` is set.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string", "description": "Optional `.esn`, `.replay`, `.ent`, or project folder to load (opens an empty resting stage when omitted)." },
                    "window": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2, "description": "Initial logical window size [width, height], e.g. [1152, 648]." },
                    "backend": { "type": "string", "enum": ["gpu", "jit", "cpu", "best"], "description": "Execution backend (default `best`)." },
                    "no_audio": { "type": "boolean", "description": "Leave the audio device closed." },
                    "hold_pointer": { "type": "boolean", "description": "Hold and hide the cursor inside the window once clicked." },
                    "lock_pointer": { "type": "boolean", "description": "Lock and hide the cursor with unbounded relative motion (360-degree camera aim)." },
                    "show_while_building": { "type": "boolean", "description": "Show the scene on CPU while GPU pipelines finish compiling." },
                    "new_window": { "type": "boolean", "description": "Force spawning a new Player window even if already attached to one." }
                },
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "replay",
            title: "Run Replay Tests",
            description: "Execute one or more declarative `.replay` verification tests in-process over a shared warm backend without disturbing the active live session. Returns structured pass/fail counts, frame/check totals, `show` values, saved outputs, and failure diagnostics.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Paths to `.replay` files to run together." },
                    "backend": { "type": "string", "enum": ["jit", "gpu", "cpu"], "description": "Execution backend (defaults to CLI `--backend` or `jit`)." },
                    "fusion": { "type": "boolean", "description": "Whether pointwise kernel fusion is enabled (default true)." },
                    "save_dir": { "type": "string", "description": "Optional output directory for `save` steps inside the replays." }
                },
                "required": ["paths"],
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "import",
            title: "Import External Asset",
            description: "Convert external assets into Host files via `entelechy-import`: glTF/GLB meshes & rigged animations, PNG/PPM/PGM/KTX2/DDS textures (into hardware BC7/BC5/BC4/BC1 `.ktx2`/`.dds` or compact `dct+zlib` `.field`), MP3/OGG/FLAC/AAC/M4A/WAV audio, MIDI scores, SVG vectors, and TTF/OTF fonts.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "source": { "type": "string", "description": "Path to the external asset file to import." },
                    "out": { "type": "string", "description": "Destination directory (defaults to the source file's directory)." },
                    "rate": { "type": "number", "description": "Animation clip sampling rate in FPS for skinned glTF/GLB (default 30)." },
                    "chars": { "type": "string", "description": "Character subset to bake for TTF/OTF fonts." },
                    "format": { "type": "string", "enum": ["bc7", "bc5", "bc4", "bc1"], "description": "Block-compression format for image/texture imports." },
                    "container": { "type": "string", "enum": ["ktx2", "dds", "field"], "description": "Output texture container (`ktx2`, `dds`, or compact `dct+zlib` `field`)." },
                    "quality": { "type": "integer", "description": "Compression quality 1..100 for `container: \"field\"`." },
                    "max_size": { "type": "integer", "description": "Maximum edge length in pixels when downscaling imported textures." },
                    "channel": { "type": "string", "enum": ["r", "g", "b", "a"], "description": "Single channel to extract when importing grayscale masks." },
                    "no_mips": { "type": "boolean", "description": "Write mip level 0 only (skip mipmap chain generation)." },
                    "normal": { "type": "boolean", "description": "Renormalize tangent-space normals at each mip level." }
                },
                "required": ["source"],
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "export",
            title: "Export Standalone Deliverable",
            description: "Export the active scene (or explicit Host `.field`/`.png` inputs) via `entelechy-export` to a standalone web page (`.html`), binary bundle (`.bundle`), desktop app (`.app`, `.exe`, `.bin`, `.entapp`), mobile project (`.ios`, `.android`), or external asset (`.glb`, `.wav`, `.png`, `.mid`, `.ttf`, `.otf`, `.woff`).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "out": { "type": "string", "description": "Target output path; its extension selects the export format (e.g. `game.html`, `game.bundle`, `game.app`, `model.glb`, `song.wav`, `frame.png`)." },
                    "inputs": { "type": "array", "items": { "type": "string" }, "description": "Input `.esn`, `.bundle`, `.field`, or `.png` paths. When omitted, defaults to the currently active scene." },
                    "name": { "type": "string", "description": "Page title, application display name, or font family name." },
                    "backend": { "type": "string", "enum": ["gpu", "jit", "cpu", "best"], "description": "Playback backend for `.html` or native app exports." },
                    "window": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2, "description": "Initial logical window size [width, height] for native desktop exports." },
                    "hold_pointer": { "type": "boolean", "description": "Hold and hide the pointer inside the viewport once clicked." },
                    "lock_pointer": { "type": "boolean", "description": "Lock and hide the pointer for unbounded 360-degree camera aim." },
                    "chars": { "type": "string", "description": "Characters to keep in exported font subsets." },
                    "chars_file": { "type": "string", "description": "UTF-8 file listing characters to keep in exported font subsets." },
                    "rate": { "type": "number", "description": "Sample rate in Hz for `.wav` (default 48000) or clip FPS for `.glb` (default 30)." },
                    "beats": { "type": "number", "description": "Tempo in BPM for `.mid` exports (default 120)." },
                    "filter": { "type": "string", "enum": ["linear", "nearest"], "description": "Texture sampling filter for `.glb` exports." },
                    "joints": { "type": "array", "items": { "type": "string" }, "description": "Skeleton joint names in row order for rigged `.glb` exports." },
                    "double_sided": { "type": "boolean", "description": "Mark `.glb` materials double-sided." },
                    "web": { "type": "string", "description": "Directory holding `bridges/web` and `target/page` (auto-discovered when omitted)." },
                    "runner": { "type": "string", "description": "Path to prebuilt `entelechy-runner` binary for `.app`/`.exe`/`.bin` exports." },
                    "lib": { "type": "string", "description": "Path to prebuilt `libentelechy_ffi` for `.ios`/`.android` exports." },
                    "app_id": { "type": "string", "description": "Bundle identifier for `.app` exports (e.g. `run.entelechy.mygame`)." }
                },
                "required": ["out"],
                "additionalProperties": false
            }),
        },
    ]
}

impl LocalMcpHost {
    pub(crate) fn call_new(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(dir_str) = args
            .get("dir")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({ "message": "`new` requires string `dir` path" }));
        };
        let kind_str = args.get("kind").and_then(Json::as_str).unwrap_or("picture");
        let Some(kind) = crate::scaffold::Kind::from_name(kind_str) else {
            return Err(json!({
                "message": format!("`kind` must be `picture`, `sound`, or `game`, not `{kind_str}`"),
            }));
        };
        let dir = PathBuf::from(dir_str);
        let default_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "scene".to_owned());
        let name = args
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&default_name);

        let files =
            crate::scaffold::new_scene(&dir, kind, name).map_err(|m| json!({ "message": m }))?;
        let scene_path = dir.join("scene.esn");
        let scene_str = scene_path.display().to_string();
        let should_open = args.get("open").and_then(Json::as_bool).unwrap_or(true);

        let mut out = serde_json::Map::new();
        out.insert("created".to_owned(), json!(dir.display().to_string()));
        out.insert("kind".to_owned(), json!(kind_str));
        out.insert("scene".to_owned(), json!(scene_str));
        out.insert("files".to_owned(), json!(files));

        if should_open {
            let mut open_args = serde_json::Map::new();
            open_args.insert("scene".to_owned(), json!(scene_str));
            if !matches!(self.target, Target::Attached(_))
                && let Some(backend) = args.get("backend").and_then(Json::as_str)
            {
                open_args.insert("backend".to_owned(), json!(backend));
            }
            let opened = self.call_open(&Json::Object(open_args))?;
            out.insert("opened".to_owned(), opened);
        }
        Ok(Json::Object(out))
    }

    pub(crate) fn call_replay(&self, args: &Json) -> Result<Json, Json> {
        let Some(paths) = args.get("paths").and_then(Json::as_array) else {
            return Err(json!({ "message": "`replay` requires array of `.replay` file `paths`" }));
        };
        if paths.is_empty() {
            return Err(json!({ "message": "`replay` needs at least one `.replay` file path" }));
        }
        let backend = match args.get("backend").and_then(Json::as_str) {
            Some(b) => {
                validate_backend(b).map_err(|m| json!({ "message": m }))?;
                b.to_owned()
            }
            None => self
                .base_options
                .backend
                .clone()
                .unwrap_or_else(|| "jit".to_owned()),
        };
        let fusion = args.get("fusion").and_then(Json::as_bool).unwrap_or(true);
        let save_dir = args
            .get("save_dir")
            .and_then(Json::as_str)
            .map(PathBuf::from);
        if let Some(dir) = &save_dir {
            std::fs::create_dir_all(dir)
                .map_err(|e| json!({ "message": format!("{}: {e}", dir.display()) }))?;
        }

        let mut parsed = Vec::with_capacity(paths.len());
        for item in paths {
            let Some(path_str) = item.as_str() else {
                return Err(json!({ "message": "`paths` entries must be strings" }));
            };
            let path = PathBuf::from(path_str);
            let text = std::fs::read_to_string(&path)
                .map_err(|e| json!({ "message": format!("{}: {e}", path.display()) }))?;
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            let rep = crate::replay::parse(&text, base)
                .map_err(|e| json!({ "message": format!("{}: {e}", path.display()) }))?;
            parsed.push((path_str.to_owned(), rep));
        }

        let store = std::sync::Arc::new(entelechy_session::Disk::with_packages(
            self.base_options.packages.clone(),
        ));
        let warm = entelechy_session::Warm::open(&backend, self.base_options.limits)
            .map_err(|m| json!({ "message": m }))?;
        let mut resident = crate::replay::Resident::new(
            warm,
            std::sync::Arc::clone(&store) as std::sync::Arc<dyn entelechy_session::Store>,
            fusion,
        );

        let mut passed = 0usize;
        let mut failed = 0usize;
        let mut total_frames = 0usize;
        let mut total_checks = 0usize;
        let mut results = Vec::with_capacity(parsed.len());

        for (path_str, rep) in &parsed {
            match resident.play_saving(None, rep, None, save_dir.as_deref()) {
                Ok(outcome) => {
                    let ok = outcome.failures.is_empty();
                    if ok {
                        passed += 1;
                    } else {
                        failed += 1;
                    }
                    total_frames += outcome.frames;
                    total_checks += outcome.checks;
                    let mut row = serde_json::Map::new();
                    row.insert("path".to_owned(), json!(path_str));
                    row.insert("ok".to_owned(), json!(ok));
                    row.insert("frames".to_owned(), json!(outcome.frames));
                    row.insert("checks".to_owned(), json!(outcome.checks));
                    if !outcome.shown.is_empty() {
                        row.insert("shown".to_owned(), json!(outcome.shown));
                    }
                    if !outcome.saved.is_empty() {
                        row.insert("saved".to_owned(), json!(outcome.saved));
                    }
                    if !outcome.refused.is_empty() {
                        row.insert("refused".to_owned(), json!(outcome.refused));
                    }
                    if !outcome.failures.is_empty() {
                        row.insert("failures".to_owned(), json!(outcome.failures));
                    }
                    results.push(Json::Object(row));
                }
                Err(why) => {
                    failed += 1;
                    results.push(json!({
                        "path": path_str,
                        "ok": false,
                        "error": why,
                    }));
                }
            }
        }

        Ok(json!({
            "ok": failed == 0,
            "backend": backend,
            "passed": passed,
            "failed": failed,
            "total_frames": total_frames,
            "total_checks": total_checks,
            "results": results,
        }))
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn call_player(&mut self, _args: &Json) -> Result<Json, Json> {
        Err(
            json!({ "message": "`player` is not available on wasm32; run `entelechy mcp` natively to launch a desktop Player window" }),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn call_player(&mut self, args: &Json) -> Result<Json, Json> {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};

        // Reap any previously launched player that the user already closed.
        if let Some(child) = &mut self.launched_player
            && child.try_wait().ok().flatten().is_some()
        {
            self.launched_player = None;
        }

        let new_window = args
            .get("new_window")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let scene = args
            .get("scene")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        // Reuse an already-attached live Player unless `new_window: true`.
        if !new_window && matches!(self.target, Target::Attached(_)) {
            if let Ok(live_status) = self.dispatch_protocol("status", &json!({})) {
                if let Some(scene_path) = scene {
                    let mut switched = self.call_open(&json!({ "scene": scene_path }))?;
                    if let Some(obj) = switched.as_object_mut() {
                        obj.insert("reused".to_owned(), json!(true));
                    }
                    return Ok(switched);
                }
                let addr = match &self.target {
                    Target::Attached(remote) => remote.address.clone(),
                    _ => String::new(),
                };
                let summary = self.compact_session_summary(Some(live_status))?;
                return Ok(json!({
                    "mode": "attached",
                    "address": addr,
                    "reused": true,
                    "summary": summary,
                }));
            }
            // Existing attachment is dead; fall through and launch a fresh Player.
            self.target = Target::Idle;
        }

        let exe = find_beside("player");
        let mut cmd = Command::new(&exe);
        if let Some(scene_path) = scene {
            cmd.arg(scene_path);
        }
        cmd.args(["--serve", "--listen", "127.0.0.1:0"]);
        if let Some(backend) = args.get("backend").and_then(Json::as_str) {
            if !matches!(backend, "gpu" | "jit" | "cpu" | "best") {
                return Err(json!({
                    "message": format!("`backend` takes `gpu`, `jit`, `cpu`, or `best`, not `{backend}`"),
                }));
            }
            cmd.args(["--backend", backend]);
        }
        if let Some(win) = args.get("window").and_then(Json::as_array) {
            if win.len() != 2 {
                return Err(json!({ "message": "`window` must be [width, height]" }));
            }
            let w = win[0].as_u64().filter(|&n| n > 0).ok_or_else(
                || json!({ "message": "`window` dimensions must be positive integers" }),
            )?;
            let h = win[1].as_u64().filter(|&n| n > 0).ok_or_else(
                || json!({ "message": "`window` dimensions must be positive integers" }),
            )?;
            cmd.args(["--window", &format!("{w}x{h}")]);
        }
        if args
            .get("no_audio")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cmd.arg("--no-audio");
        }
        if args
            .get("hold_pointer")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cmd.arg("--hold-pointer");
        }
        if args
            .get("lock_pointer")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cmd.arg("--lock-pointer");
        }
        if args
            .get("show_while_building")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cmd.arg("--show-while-building");
        }
        apply_packages_env(&mut cmd, &self.base_options.packages);
        // Never inherit MCP stdio pipes into the child Player process.
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            json!({
                "message": format!(
                    "could not launch `{}`: {e} (build or install `entelechy-player` beside `entelechy` or on PATH)",
                    exe.display()
                ),
            })
        })?;
        let pid = child.id();
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| json!({ "message": "launched Player has no stderr pipe" }))?;

        // Read stderr until `listening on <host:port>` is emitted (or EOF on failure).
        let mut reader = BufReader::new(stderr);
        let mut address = None;
        let mut log_lines = Vec::new();
        for _ in 0..64 {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if let Some(rest) = trimmed.strip_prefix("listening on ") {
                        address = Some(rest.trim().to_owned());
                        break;
                    }
                    if !trimmed.is_empty() {
                        log_lines.push(trimmed.to_owned());
                    }
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(json!({
                        "message": format!("failed reading Player startup output: {e}"),
                    }));
                }
            }
        }

        let Some(addr) = address else {
            let status = child.try_wait().ok().flatten();
            let _ = child.kill();
            let _ = child.wait();
            let detail = if log_lines.is_empty() {
                format!("exited with {status:?}")
            } else {
                log_lines.join(" | ")
            };
            return Err(json!({
                "message": format!("`entelechy-player` did not report a listening address: {detail}"),
            }));
        };

        // Drain the rest of the Player's stderr in a background thread so its
        // pipe buffer can never fill up and stall the live desktop window.
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut reader, &mut std::io::sink());
        });

        let attach_res = self.call_attach(&json!({ "address": addr }));
        match attach_res {
            Ok(mut attached) => {
                self.launched_player = Some(child);
                if let Some(obj) = attached.as_object_mut() {
                    obj.insert("launched".to_owned(), json!(true));
                    obj.insert("pid".to_owned(), json!(pid));
                }
                Ok(attached)
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(err)
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn call_import(&self, _args: &Json) -> Result<Json, Json> {
        Err(
            json!({ "message": "`import` is not available on wasm32; run `entelechy mcp` natively" }),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn call_import(&self, args: &Json) -> Result<Json, Json> {
        let Some(source) = args
            .get("source")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({ "message": "`import` requires string `source` path" }));
        };
        let mut cli: Vec<String> = vec![source.to_owned()];
        if let Some(out) = args.get("out").and_then(Json::as_str) {
            cli.push("--out".to_owned());
            cli.push(out.to_owned());
        }
        if let Some(rate) = args.get("rate").and_then(Json::as_f64) {
            cli.push("--rate".to_owned());
            cli.push(rate.to_string());
        }
        if let Some(chars) = args.get("chars").and_then(Json::as_str) {
            cli.push("--chars".to_owned());
            cli.push(chars.to_owned());
        }
        if let Some(format) = args.get("format").and_then(Json::as_str) {
            cli.push("--format".to_owned());
            cli.push(format.to_owned());
        }
        if let Some(container) = args.get("container").and_then(Json::as_str) {
            cli.push("--container".to_owned());
            cli.push(container.to_owned());
        }
        if let Some(quality) = args.get("quality").and_then(Json::as_u64) {
            cli.push("--quality".to_owned());
            cli.push(quality.to_string());
        }
        if let Some(max_size) = args.get("max_size").and_then(Json::as_u64) {
            cli.push("--max-size".to_owned());
            cli.push(max_size.to_string());
        }
        if let Some(channel) = args.get("channel").and_then(Json::as_str) {
            cli.push("--channel".to_owned());
            cli.push(channel.to_owned());
        }
        if args.get("no_mips").and_then(Json::as_bool).unwrap_or(false) {
            cli.push("--no-mips".to_owned());
        }
        if args.get("normal").and_then(Json::as_bool).unwrap_or(false) {
            cli.push("--normal".to_owned());
        }

        let output = run_beside("import", &cli, &self.base_options.packages)?;
        let out_dir = args
            .get("out")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .or_else(|| Path::new(source).parent().map(|p| p.display().to_string()))
            .unwrap_or_default();
        Ok(json!({
            "ok": true,
            "source": source,
            "out": out_dir,
            "output": output,
        }))
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn call_export(&mut self, _args: &Json) -> Result<Json, Json> {
        Err(
            json!({ "message": "`export` is not available on wasm32; run `entelechy mcp` natively" }),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn call_export(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(out_str) = args
            .get("out")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({ "message": "`export` requires string `out` path" }));
        };

        let inputs: Vec<String> = match args.get("inputs").and_then(Json::as_array) {
            Some(arr) if !arr.is_empty() => {
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(s) = item.as_str().filter(|s| !s.trim().is_empty()) else {
                        return Err(
                            json!({ "message": "`inputs` entries must be non-empty strings" }),
                        );
                    };
                    list.push(s.to_owned());
                }
                list
            }
            _ => match self.active_scene_path()? {
                Some(scene) => vec![scene],
                None => {
                    return Err(json!({
                        "message": "`export` needs `inputs` (or an open/attached scene to default from)",
                    }));
                }
            },
        };

        let mut cli: Vec<String> = inputs.clone();
        cli.push("--out".to_owned());
        cli.push(out_str.to_owned());

        for (arg_key, flag) in [
            ("name", "--name"),
            ("backend", "--backend"),
            ("chars", "--chars"),
            ("chars_file", "--chars-file"),
            ("filter", "--filter"),
            ("runner", "--runner"),
            ("lib", "--lib"),
            ("app_id", "--app-id"),
        ] {
            if let Some(val) = args.get(arg_key).and_then(Json::as_str) {
                cli.push(flag.to_owned());
                cli.push(val.to_owned());
            }
        }
        if let Some(web) = args.get("web").and_then(Json::as_str) {
            cli.push("--web".to_owned());
            cli.push(web.to_owned());
        } else if let Some(auto_web) = auto_discover_web_root(Path::new(out_str)) {
            cli.push("--web".to_owned());
            cli.push(auto_web.display().to_string());
        }
        if let Some(rate) = args.get("rate").and_then(Json::as_f64) {
            cli.push("--rate".to_owned());
            cli.push(rate.to_string());
        }
        if let Some(beats) = args.get("beats").and_then(Json::as_f64) {
            cli.push("--beats".to_owned());
            cli.push(beats.to_string());
        }
        if let Some(win) = args.get("window").and_then(Json::as_array) {
            if win.len() != 2 {
                return Err(json!({ "message": "`window` must be [width, height]" }));
            }
            let w = win[0].as_u64().filter(|&n| n > 0).ok_or_else(
                || json!({ "message": "`window` dimensions must be positive integers" }),
            )?;
            let h = win[1].as_u64().filter(|&n| n > 0).ok_or_else(
                || json!({ "message": "`window` dimensions must be positive integers" }),
            )?;
            cli.push("--window".to_owned());
            cli.push(format!("{w}x{h}"));
        }
        if let Some(joints) = args.get("joints").and_then(Json::as_array) {
            let names: Result<Vec<&str>, Json> = joints
                .iter()
                .map(|j| {
                    j.as_str()
                        .ok_or_else(|| json!({ "message": "`joints` entries must be strings" }))
                })
                .collect();
            cli.push("--joints".to_owned());
            cli.push(names?.join(","));
        }
        if args
            .get("hold_pointer")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cli.push("--hold-pointer".to_owned());
        }
        if args
            .get("lock_pointer")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cli.push("--lock-pointer".to_owned());
        }
        if args
            .get("double_sided")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cli.push("--double-sided".to_owned());
        }

        let lines = run_beside("export", &cli, &self.base_options.packages)?;
        let out_path = Path::new(out_str);
        let bytes = std::fs::metadata(out_path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        let mut resp = json!({
            "ok": true,
            "inputs": inputs,
            "out": out_str,
            "message": lines.join("\n"),
        });
        if let Some(b) = bytes {
            resp["bytes"] = json!(b);
        }
        Ok(resp)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn active_scene_path(&mut self) -> Result<Option<String>, Json> {
        match &mut self.target {
            Target::Idle => Ok(None),
            Target::Local(session) => Ok(Some(session.root().display().to_string())),
            Target::Attached(remote) => {
                let status = remote.send("status", &json!({}))?;
                Ok(status
                    .get("scene")
                    .and_then(Json::as_str)
                    .filter(|s| !s.starts_with("__stage__/"))
                    .map(str::to_owned))
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn find_beside(tool: &str) -> PathBuf {
    let name = format!("entelechy-{tool}{}", std::env::consts::EXE_SUFFIX);
    std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(&name)))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(name))
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_packages_env(cmd: &mut std::process::Command, packages: &[PathBuf]) {
    if !packages.is_empty()
        && let Ok(joined) = std::env::join_paths(packages)
    {
        cmd.env("ENTELECHY_PACKAGES", joined);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_beside(tool: &str, args: &[String], packages: &[PathBuf]) -> Result<Vec<String>, Json> {
    use std::process::{Command, Stdio};

    let exe = find_beside(tool);
    let mut cmd = Command::new(&exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_packages_env(&mut cmd, packages);

    let output = cmd.output().map_err(|e| {
        json!({
            "message": format!(
                "could not run `{}`: {e} (build or install `entelechy-{tool}` beside `entelechy` or on PATH)",
                exe.display()
            ),
        })
    })?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let detail = stderr.trim();
        let fallback = stdout.trim();
        let message = if !detail.is_empty() {
            detail.to_owned()
        } else if !fallback.is_empty() {
            fallback.to_owned()
        } else {
            format!("`entelechy-{tool}` failed with {}", output.status)
        };
        return Err(json!({ "message": message }));
    }
    let lines: Vec<String> = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    Ok(lines)
}

#[cfg(not(target_arch = "wasm32"))]
fn auto_discover_web_root(out: &Path) -> Option<PathBuf> {
    let ext = out.extension()?.to_str()?.to_ascii_lowercase();
    let bridge = match ext.as_str() {
        "html" => "web",
        "ios" => "ios",
        "android" => "android",
        _ => return None,
    };
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            candidates.push(anc.to_path_buf());
        }
    }
    if bridge == "web"
        && let Some(found) = candidates
            .iter()
            .find(|dir| dir.join("bridges/web").is_dir() && dir.join("target/page").is_dir())
    {
        return Some(found.clone());
    }
    candidates
        .into_iter()
        .find(|dir| dir.join("bridges").join(bridge).is_dir())
}
