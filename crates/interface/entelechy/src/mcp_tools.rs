//! Self-contained project lifecycle, organ mounting, verification, and
//! asset/deliverable pipeline tools for `entelechy mcp`: `new`, `save`,
//! `organ`, `player`, `replay`, `import`, and `export`.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value as Json, json};

use entelechy_protocol::mcp::ToolSpec;
use entelechy_session::Store;

use crate::mcp::{LocalMcpHost, Target, validate_backend};

/// Tool schemas for the end-to-end pure-MCP creation and delivery pipeline.
pub(crate) fn delivery_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "new",
            title: "Create New Project",
            description: "Scaffold a runnable Entelechy project (`scene.esn`, `kernels/<name>.ent`, `tests/<name>.replay`, `README.md`) in a new directory — or omit `dir` to open a pure in-memory session with zero disk files (ideal for headless multiverse creation and direct `.entc` capsule packing).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "dir": { "type": "string", "description": "Optional target directory to create on disk (must not already contain `scene.esn`). Omit to start a zero-disk pure-memory local session." },
                    "kind": { "type": "string", "enum": ["picture", "sound", "game"], "description": "Starter template kind (default `picture`)." },
                    "name": { "type": "string", "description": "Kernel namespace and file stem (defaults to directory name or `world`)." },
                    "open": { "type": "boolean", "description": "Open the newly created scene right away (default true; always true when `dir` is omitted)." },
                    "backend": { "type": "string", "enum": ["jit", "native", "gpu", "cpu"], "description": "Backend when opening locally (ignored when attached to a live Player)." },
                    "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Optional logical window size [width, height] for a pure-memory local session." }
                },
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "save",
            title: "Save Project / Persist Hot-Swaps",
            description: "Save the active session's project documents (`.esn`, `.ent`, `.replay`) and live in-memory `publish`ed Kernels to disk. Pass `dir` to materialize a pure-memory empty-stage creation (or fork a disk project + local assets) into a folder on disk and optionally switch the live Player onto it (`open: true`, default). Omit `dir` on a disk-backed scene to flush live in-memory `publish`ed Kernels atomically back into their owning `.ent`/`.esn` files while preserving `<~` state.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "dir": { "type": "string", "description": "Destination project directory. Required for pure-memory empty-stage sessions; omit on a disk-backed scene to flush live `publish`ed Kernels in place." },
                    "overwrite": { "type": "boolean", "description": "Allow overwriting an existing scene in `dir` (default false)." },
                    "open": { "type": "boolean", "description": "After writing to a new `dir`, switch the active session / attached live Player onto the saved scene (default true)." },
                    "include_published": { "type": "boolean", "description": "Fold live in-memory `publish`ed Kernels cleanly back into their owning `.ent`/`.esn` documents (default true)." },
                    "universe": { "type": "string", "description": "Optional Multiverse branch name to materialize to `dir` (or its own directory) without disturbing HEAD." }
                },
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "organ",
            title: "Discover & Mount Creation Organ",
            description: "Discover, mount, or unmount Creation Organs — runnable Entelechy workbenches (portable `.json` organ archives or local organ directories) mounted read-only under a writable in-memory overlay so edits never mutate the organ base on disk. Call `organ({ list: true })` to discover organs from `ENTELECHY_ORGANS`, `--organs`, or `dirs`; call `organ({ mount: \"<id-or-path>\" })` to open an organ (switching an attached live Player in place, or opening a warm local session); call `organ({ unmount: true })` to detach and clear the overlay.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "list": { "type": "boolean", "description": "List available Creation Organs discovered in `ENTELECHY_ORGANS`, `--organs`, and `dirs`." },
                    "mount": { "type": "string", "description": "Organ id from `ENTELECHY_ORGANS`, path to a `.json` organ archive, or path to a local organ directory." },
                    "unmount": { "type": "boolean", "description": "Unmount the active organ and return to idle mode." },
                    "pack_ir": { "type": "string", "description": "Write a pre-linked binary IR pack (`organ.ir`) for the active local session's compiled Kernels to this path so future mounts skip IR compilation." },
                    "dirs": { "type": "array", "items": { "type": "string" }, "description": "Optional extra directories (or `.json` archive files) to search for this call." },
                    "local": { "type": "boolean", "description": "When attached to a live Player, pass `true` to mount into a local headless session instead of switching the Player window." },
                    "backend": { "type": "string", "enum": ["jit", "native", "gpu", "cpu"], "description": "Execution backend for a local session (defaults to CLI `--backend` or `jit`)." },
                    "window": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Optional logical window size [width, height] for a local session (defaults to the organ's declared `window` or CLI `--window`)." },
                    "scale": { "type": "number", "description": "Display scale factor for a local session (default 1.0)." }
                },
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "player",
            title: "Launch Live Desktop Player",
            description: "Launch a live 60 FPS `entelechy-player --serve` desktop window and automatically attach this MCP session to it for human-AI co-creation. If already attached to a live Player, reuses it (switching its scene or mounted organ in place when `scene` or `organ` is passed) unless `new_window: true` is set.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string", "description": "Optional `.esn`, `.replay`, `.ent`, `.json` organ, or project folder to load (opens an empty resting stage when omitted)." },
                    "scenes": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 9, "description": "Optional list of `.esn` scenes or project folders (up to 9) to launch side-by-side on the live split-screen Multiverse Stage sharing one GPU device." },
                    "organ": { "type": "string", "description": "Optional Creation Organ id (from `ENTELECHY_ORGANS`) or `.json`/directory path to mount read-only under a writable overlay." },
                    "window": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2, "description": "Initial logical window size [width, height], e.g. [1152, 648]." },
                    "backend": { "type": "string", "enum": ["gpu", "jit", "native", "cpu", "best"], "description": "Execution backend (default `best`)." },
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
                    "backend": { "type": "string", "enum": ["jit", "native", "gpu", "cpu"], "description": "Execution backend (defaults to CLI `--backend` or `jit`)." },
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
            description: "Convert external assets into Host files via `entelechy-import`: glTF/GLB meshes & rigged animations, `.safetensors` neural weights (`Rows<Float>` or compact `f16` + tensor manifest), `.ply` 3D Gaussian Splats (`Rows<Gaussian3D>`), PNG/PPM/PGM/KTX2/DDS textures (into hardware BC7/BC5/BC4/BC1 `.ktx2`/`.dds` or compact `dct+zlib` `.field`), MP3/OGG/FLAC/AAC/M4A/WAV audio, MIDI scores, SVG vectors, and TTF/OTF fonts.".into(),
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
                    "normal": { "type": "boolean", "description": "Renormalize tangent-space normals at each mip level." },
                    "f16": { "type": "boolean", "description": "Pack `.safetensors` weights into narrow `Float as f16` GPU storage." },
                    "split": { "type": "boolean", "description": "Also emit one individual `.field` per tensor when importing `.safetensors`." },
                    "raw_scale": { "type": "boolean", "description": "Treat `.ply` `scale_0..2` as linear scales instead of 3DGS log-scales." },
                    "raw_opacity": { "type": "boolean", "description": "Treat `.ply` `opacity` as linear `[0,1]` instead of 3DGS logit-opacity." }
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
                    "backend": { "type": "string", "enum": ["gpu", "jit", "native", "cpu", "best"], "description": "Playback backend for `.html` or native app exports." },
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
        let kind_str = args.get("kind").and_then(Json::as_str).unwrap_or("picture");
        let Some(kind) = crate::scaffold::Kind::from_name(kind_str) else {
            return Err(json!({
                "message": format!("`kind` must be `picture`, `sound`, or `game`, not `{kind_str}`"),
            }));
        };
        let explicit_dir = args
            .get("dir")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let Some(dir_str) = explicit_dir else {
            if matches!(self.target, Target::Attached(_)) {
                return Err(json!({
                    "message": "omitting `dir` for a pure-memory session requires local headless mode (pass `dir` when attached to a live Player, or call `universe` with `action: \"spawn\"`)",
                }));
            }
            let requested_name = args
                .get("name")
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("world");
            let (clean_name, files) = crate::scaffold::scene_files(kind, requested_name);

            let mut opts = self.base_options.clone();
            if let Some(backend) = args.get("backend").and_then(Json::as_str) {
                validate_backend(backend).map_err(|m| json!({ "message": m }))?;
                opts.backend = Some(backend.to_owned());
            }
            let window =
                match args.get("window").and_then(Json::as_array) {
                    Some(arr) if arr.len() == 2 => {
                        let w = arr[0].as_f64().ok_or_else(
                            || json!({ "message": "`window` must be [width, height]" }),
                        )? as f32;
                        let h = arr[1].as_f64().ok_or_else(
                            || json!({ "message": "`window` must be [width, height]" }),
                        )? as f32;
                        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
                            return Err(json!({
                                "message": "`window` dimensions must be finite positive numbers",
                            }));
                        }
                        Some(([w, h], 1.0))
                    }
                    Some(_) => {
                        return Err(json!({ "message": "`window` must be [width, height]" }));
                    }
                    None => self.default_window,
                };

            let virtual_dir = std::env::temp_dir()
                .join("entelechy-memory")
                .join(std::process::id().to_string())
                .join(&clean_name);
            let scene_path = virtual_dir.join("scene.esn");
            let kept = Arc::new(entelechy_session::Kept::new(opts.store()));
            let mut file_names = Vec::with_capacity(files.len());
            for (rel, text) in files {
                let dest = virtual_dir.join(&rel);
                Store::write(kept.as_ref(), &dest, text.as_bytes())
                    .map_err(|e| json!({ "message": format!("{rel}: {e}") }))?;
                file_names.push(rel);
            }
            opts.scene = Some(scene_path);
            let backend_name = opts.backend.as_deref().unwrap_or("jit");
            let runtime = entelechy_session::Session::runtime_for(backend_name, opts.limits)
                .map_err(|m| json!({ "message": m }))?;
            let mut session = opts
                .open_over_in(runtime, kept)
                .map_err(|m| json!({ "message": m }))?;
            session.start_from_nothing_saved();
            session.set_window(window);
            session
                .restrict_reads()
                .map_err(|m| json!({ "message": m }))?;
            let events = session.sync();
            for event in &events {
                match event {
                    entelechy_session::Event::SceneRejected(err) => {
                        return Err(json!({ "message": err.to_string() }));
                    }
                    entelechy_session::Event::Rejected { path, error } => {
                        return Err(
                            json!({ "message": format!("{}: {error}", session.display_path(path)) }),
                        );
                    }
                    _ => {}
                }
            }
            if session.graph().is_none() {
                return Err(json!({ "message": "pure-memory starter scene did not load" }));
            }
            if session.runtime().has_device() {
                session.set_clocked(true);
            }
            let scene_uri = session.scene_display_uri();
            self.target = Target::Local(Box::new(session));
            self.active_capsule = None;
            self.last_frame = None;

            let summary = self.compact_session_summary(None)?;
            return Ok(json!({
                "mode": "memory",
                "kind": kind_str,
                "name": clean_name,
                "scene": scene_uri,
                "files": file_names,
                "summary": summary,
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

    pub(crate) fn call_save(&mut self, args: &Json) -> Result<Json, Json> {
        if matches!(self.target, Target::Idle) {
            return Err(json!({
                "message": "`save` needs an active session; call `open`, `new`, or `player` first",
            }));
        }
        let include_published = args
            .get("include_published")
            .and_then(Json::as_bool)
            .unwrap_or(true);
        let overwrite = args
            .get("overwrite")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let should_open = args.get("open").and_then(Json::as_bool).unwrap_or(true);
        let dir_arg = args
            .get("dir")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        if let Some(branch) = args
            .get("universe")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mut req = json!({ "action": "save", "target": branch });
            if let Some(dir) = &dir_arg {
                req["dir"] = json!(dir.display().to_string());
            }
            return self.dispatch_protocol("universe", &req);
        }

        let snap = self.dispatch_protocol(
            "document",
            &json!({ "all": true, "include_published": include_published }),
        )?;
        let root_str = snap
            .get("root")
            .and_then(Json::as_str)
            .unwrap_or("scene.esn")
            .to_owned();
        let root_relative = snap
            .get("root_relative")
            .and_then(Json::as_str)
            .unwrap_or("scene.esn")
            .to_owned();
        let memory_backed = snap
            .get("memory_backed")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let organ_meta = snap.get("organ").filter(|v| v.is_object());
        let is_organ = organ_meta.is_some();
        let organ_archive_source = organ_meta
            .and_then(|o| o.get("source"))
            .and_then(Json::as_str)
            .map(PathBuf::from)
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            });
        let docs = extract_snapshot_documents(&snap)?;
        let editable_inputs = extract_snapshot_inputs(&snap);
        let assets = extract_string_array(&snap, "assets");
        let folded_kernels = extract_string_array(&snap, "folded_kernels");
        let unpublished_kernels = snap
            .get("in_memory_kernels")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();

        let source_home = Path::new(&root_str)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let same_disk_dir = !memory_backed
            && !is_organ
            && match &dir_arg {
                None => true,
                Some(target) => paths_same_dir(&source_home, target),
            };

        if same_disk_dir {
            if folded_kernels.is_empty() {
                return Ok(json!({
                    "ok": true,
                    "mode": "in_place",
                    "up_to_date": true,
                    "scene": root_str,
                    "folded_kernels": folded_kernels,
                    "unpublished_kernels": unpublished_kernels,
                }));
            }
            let raw_snap = self.dispatch_protocol(
                "document",
                &json!({ "all": true, "include_published": false }),
            )?;
            let raw_docs = extract_snapshot_documents(&raw_snap)?;
            let mut changes = Vec::new();
            let mut updated_paths = Vec::new();
            for (rel, text) in &docs {
                let raw = raw_docs
                    .iter()
                    .find(|(r, _)| r == rel)
                    .map(|(_, t)| t.as_str());
                if raw != Some(text.as_str()) {
                    if *rel == root_relative {
                        changes.push(json!({ "text": text }));
                    } else {
                        changes.push(json!({ "path": rel, "text": text }));
                    }
                    updated_paths.push(rel.clone());
                }
            }
            let composed = self.dispatch_protocol("compose", &json!({ "documents": changes }))?;
            return Ok(json!({
                "ok": true,
                "mode": "in_place",
                "scene": root_str,
                "updated": updated_paths,
                "folded_kernels": folded_kernels,
                "unpublished_kernels": unpublished_kernels,
                "compose": composed,
            }));
        }

        let Some(target_dir) = dir_arg else {
            return Err(json!({
                "message": if is_organ {
                    "this session runs on a read-only organ overlay; pass `dir` to save your work into a new project directory"
                } else {
                    "this scene lives only in memory (empty stage); pass `dir` to save it as a project on disk"
                },
            }));
        };
        if !safe_relative(&root_relative) {
            return Err(json!({
                "message": format!("unsafe root document path `{root_relative}`"),
            }));
        }
        for (rel, _) in docs.iter().chain(editable_inputs.iter()) {
            if !safe_relative(rel) {
                return Err(json!({
                    "message": format!("unsafe project document path `{rel}`"),
                }));
            }
        }
        let scene_probe = target_dir.join(&root_relative);
        if !overwrite && scene_probe.exists() {
            return Err(json!({
                "message": format!(
                    "{} already exists; pass `overwrite: true` to replace it",
                    scene_probe.display()
                ),
            }));
        }
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| json!({ "message": format!("{}: {e}", target_dir.display()) }))?;

        let mut unpacked_base = 0usize;
        let scene_subdir = if let Some(archive) = &organ_archive_source {
            let (subdir, count) = unpack_organ_archive(archive, &target_dir)?;
            unpacked_base = count;
            subdir
        } else {
            PathBuf::new()
        };
        let scene_base = if scene_subdir.as_os_str().is_empty() {
            target_dir.clone()
        } else {
            target_dir.join(&scene_subdir)
        };
        let scene_out = scene_base.join(&root_relative);

        let mut copied_assets = Vec::new();
        if !memory_backed && organ_archive_source.is_none() {
            for rel in &assets {
                if !safe_relative(rel) {
                    continue;
                }
                let src = source_home.join(rel);
                let dst = scene_base.join(rel);
                if src.exists() {
                    copy_path_recursive(&src, &dst)
                        .map_err(|e| json!({ "message": format!("{}: {e}", src.display()) }))?;
                    copied_assets.push(rel.clone());
                }
            }
        }

        let mut written_files = Vec::with_capacity(docs.len() + editable_inputs.len());
        for (rel, text) in docs.iter().chain(editable_inputs.iter()) {
            let dest = scene_base.join(rel);
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| json!({ "message": format!("{}: {e}", parent.display()) }))?;
            }
            std::fs::write(&dest, text.as_bytes())
                .map_err(|e| json!({ "message": format!("{}: {e}", dest.display()) }))?;
            written_files.push(rel.clone());
        }

        let scene_str = scene_out.display().to_string();
        let mut out = serde_json::Map::new();
        out.insert("ok".to_owned(), json!(true));
        out.insert(
            "mode".to_owned(),
            json!(if is_organ {
                "materialized_from_organ"
            } else if memory_backed {
                "materialized_from_memory"
            } else {
                "saved_copy"
            }),
        );
        out.insert("saved".to_owned(), json!(target_dir.display().to_string()));
        out.insert("scene".to_owned(), json!(scene_str));
        out.insert("files".to_owned(), json!(written_files));
        if unpacked_base > 0 {
            out.insert("unpacked_base_files".to_owned(), json!(unpacked_base));
        }
        if !copied_assets.is_empty() {
            out.insert("copied_assets".to_owned(), json!(copied_assets));
        }
        if !folded_kernels.is_empty() {
            out.insert("folded_kernels".to_owned(), json!(folded_kernels));
        }
        if !unpublished_kernels.is_empty() {
            out.insert("unpublished_kernels".to_owned(), json!(unpublished_kernels));
        }
        if should_open {
            let opened = self.call_open(&json!({ "scene": scene_str }))?;
            out.insert("opened".to_owned(), opened);
        }
        Ok(Json::Object(out))
    }

    pub(crate) fn call_organ(&mut self, args: &Json) -> Result<Json, Json> {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(extra) = args.get("dirs").and_then(Json::as_array) {
            for item in extra {
                let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err(json!({ "message": "`dirs` entries must be non-empty strings" }));
                };
                search_dirs.push(PathBuf::from(s));
            }
        }
        search_dirs.extend(self.organ_dirs.iter().cloned());

        let unmount = args.get("unmount").and_then(Json::as_bool).unwrap_or(false);
        let list = args.get("list").and_then(Json::as_bool).unwrap_or(false);
        let pack_ir = args
            .get("pack_ir")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mount = args
            .get("mount")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if let Some(pack_path) = pack_ir {
            if mount.is_some() || unmount {
                return Err(
                    json!({ "message": "`pack_ir` cannot be combined with `mount` or `unmount`" }),
                );
            }
            let Target::Local(session) = &self.target else {
                return Err(json!({
                    "message": "`pack_ir` requires an active local session; mount the organ with `local: true` first",
                }));
            };
            let (bytes, modules) = session.export_ir_pack();
            let out_path = PathBuf::from(pack_path);
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| json!({ "message": format!("{}: {e}", parent.display()) }))?;
            }
            std::fs::write(&out_path, &bytes)
                .map_err(|e| json!({ "message": format!("{}: {e}", out_path.display()) }))?;
            return Ok(json!({
                "ok": true,
                "path": out_path.display().to_string(),
                "modules": modules,
                "bytes": bytes.len(),
            }));
        }

        if unmount {
            if mount.is_some() {
                return Err(json!({ "message": "`organ` takes `mount` or `unmount`, not both" }));
            }
            let mut detached = self.call_detach(&json!({}))?;
            if let Some(obj) = detached.as_object_mut() {
                obj.insert("unmounted".to_owned(), json!(true));
            }
            return Ok(detached);
        }

        if list || mount.is_none() {
            let organs = entelechy_protocol::organ::discover_organs(&search_dirs);
            return Ok(json!({
                "ok": true,
                "dirs": search_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>(),
                "count": organs.len(),
                "organs": organs.iter().map(|o| o.to_json()).collect::<Vec<_>>(),
            }));
        }

        let spec = mount.expect("checked above");
        let force_local = args.get("local").and_then(Json::as_bool).unwrap_or(false);

        if !force_local && let Target::Attached(remote) = &mut self.target {
            let local_only: Vec<&str> = ["backend", "window", "scale"]
                .into_iter()
                .filter(|k| args.get(*k).is_some())
                .collect();
            if !local_only.is_empty() {
                return Err(json!({
                    "message": format!(
                        "while attached to a live Player, `organ` switches that window in place and does not take {}; pass `local: true` to mount into a local headless session instead",
                        local_only.join(", ")
                    ),
                }));
            }
            // Resolve ids against `search_dirs` (including per-call `dirs`) so
            // the attached Player receives an unambiguous path even if it was
            // launched without those extra `dirs`.
            let resolved_target = if Path::new(spec).exists() {
                spec.to_owned()
            } else {
                let wanted = spec.to_ascii_lowercase();
                entelechy_protocol::organ::discover_organs(&search_dirs)
                    .into_iter()
                    .find(|d| d.id.to_ascii_lowercase() == wanted)
                    .map(|d| d.source.display().to_string())
                    .unwrap_or_else(|| spec.to_owned())
            };
            let addr = remote.address.clone();
            let remote_ans = remote.send("open", &json!({ "organ": resolved_target }))?;
            let summary = self.compact_session_summary(None)?;
            let mut out = serde_json::Map::new();
            out.insert("mode".to_owned(), json!("attached"));
            out.insert("address".to_owned(), json!(addr));
            out.insert(
                "opened".to_owned(),
                remote_ans
                    .get("opened")
                    .cloned()
                    .unwrap_or_else(|| json!(resolved_target)),
            );
            if let Some(title) = remote_ans.get("title") {
                out.insert("title".to_owned(), title.clone());
            }
            if let Some(kind) = remote_ans.get("kind") {
                out.insert("kind".to_owned(), kind.clone());
            }
            if let Some(organ) = remote_ans.get("organ") {
                out.insert("organ".to_owned(), organ.clone());
            }
            out.insert("summary".to_owned(), summary);
            return Ok(Json::Object(out));
        }

        let mut opts = self.base_options.clone();
        if let Some(backend) = args.get("backend").and_then(Json::as_str) {
            validate_backend(backend).map_err(|m| json!({ "message": m }))?;
            opts.backend = Some(backend.to_owned());
        }
        let scale = args
            .get("scale")
            .and_then(Json::as_f64)
            .map_or(1.0f32, |s| s as f32);
        if scale <= 0.0 {
            return Err(json!({ "message": "`scale` must be positive" }));
        }
        let explicit_window = match args.get("window").and_then(Json::as_array) {
            Some(arr) if arr.len() == 2 => {
                let w = arr[0]
                    .as_f64()
                    .ok_or_else(|| json!({ "message": "`window` must be [width, height]" }))?
                    as f32;
                let h = arr[1]
                    .as_f64()
                    .ok_or_else(|| json!({ "message": "`window` must be [width, height]" }))?
                    as f32;
                if w <= 0.0 || h <= 0.0 {
                    return Err(json!({ "message": "`window` dimensions must be positive" }));
                }
                Some(([w, h], scale))
            }
            Some(_) => return Err(json!({ "message": "`window` must be [width, height]" })),
            None => None,
        };

        let cache_before = entelechy_session::ir_cache::stats();
        let prepared = entelechy_protocol::organ::prepare_organ(spec, &search_dirs, opts.store())
            .map_err(|m| json!({ "message": m }))?;
        let organ_info = prepared.info.clone();
        let organ_window = prepared.window.map(|(w, h)| ([w as f32, h as f32], scale));
        let window = explicit_window.or(organ_window).or(self.default_window);

        opts.scene = Some(prepared.scene);
        let backend_name = opts.backend.as_deref().unwrap_or("jit");
        let runtime = entelechy_session::Session::runtime_for(backend_name, opts.limits)
            .map_err(|m| json!({ "message": m }))?;
        let mut session = opts
            .open_over_in(runtime, prepared.store)
            .map_err(|m| json!({ "message": m }))?;
        session.set_organ_info(Some(prepared.info));
        session.set_window(window);
        session
            .restrict_reads()
            .map_err(|m| json!({ "message": m }))?;
        let sync_events = session.sync();
        if session.runtime().has_device() {
            session.set_clocked(true);
        }
        let cache_after = entelechy_session::ir_cache::stats();
        let overlay_files = session.overlay_relative_paths();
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
        out.insert(
            "opened".to_owned(),
            json!(organ_info.source.display().to_string()),
        );
        out.insert(
            "organ".to_owned(),
            entelechy_protocol::organ::organ_info_json(&organ_info, &overlay_files),
        );
        out.insert(
            "ir_cache".to_owned(),
            json!({
                "memory_hits": cache_after.memory_hits.saturating_sub(cache_before.memory_hits),
                "disk_hits": cache_after.disk_hits.saturating_sub(cache_before.disk_hits),
                "misses": cache_after.misses.saturating_sub(cache_before.misses),
                "pack_seeded": cache_after.pack_seeded.saturating_sub(cache_before.pack_seeded),
            }),
        );
        if !errors.is_empty() {
            out.insert("errors".to_owned(), json!(errors));
        }
        out.insert("summary".to_owned(), summary);
        Ok(Json::Object(out))
    }

    pub(crate) fn call_replay(&mut self, args: &Json) -> Result<Json, Json> {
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

        let mut path_strings = Vec::with_capacity(paths.len());
        for item in paths {
            let Some(path_str) = item.as_str() else {
                return Err(json!({ "message": "`paths` entries must be strings" }));
            };
            path_strings.push(path_str.to_owned());
        }

        let any_missing_on_disk = path_strings.iter().any(|p| !Path::new(p).is_file());
        let base_disk: Arc<dyn Store> = Arc::new(entelechy_session::Disk::with_packages(
            self.base_options.packages.clone(),
        ));
        let (store, virtual_root): (Arc<dyn Store>, Option<PathBuf>) =
            if any_missing_on_disk && !matches!(self.target, Target::Idle) {
                let snap = self.dispatch_protocol(
                    "document",
                    &json!({ "all": true, "include_published": true }),
                )?;
                let docs = extract_snapshot_documents(&snap)?;
                let editable_inputs = extract_snapshot_inputs(&snap);
                let kept = Arc::new(entelechy_session::Kept::new(base_disk));
                let vroot = PathBuf::from("__mcp_replay__");
                for (rel, text) in docs.iter().chain(editable_inputs.iter()) {
                    if safe_relative(rel) {
                        kept.write(&vroot.join(rel), text.as_bytes())
                            .map_err(|e| json!({ "message": format!("{rel}: {e}") }))?;
                    }
                }
                (kept as Arc<dyn Store>, Some(vroot))
            } else {
                (base_disk, None)
            };

        let mut parsed = Vec::with_capacity(path_strings.len());
        for path_str in &path_strings {
            let disk_path = PathBuf::from(path_str);
            let (read_path, text) = if disk_path.is_file() {
                let text = std::fs::read_to_string(&disk_path)
                    .map_err(|e| json!({ "message": format!("{}: {e}", disk_path.display()) }))?;
                (disk_path, text)
            } else if let Some(vroot) = &virtual_root {
                let cleaned = path_str.trim_start_matches("./");
                if !safe_relative(cleaned) {
                    return Err(json!({ "message": format!("{path_str}: not found on disk") }));
                }
                let candidate = vroot.join(cleaned);
                let text = store
                    .read_text(&candidate)
                    .map_err(|e| json!({ "message": format!("{path_str}: {e}") }))?;
                (candidate, text)
            } else {
                let text = std::fs::read_to_string(&disk_path)
                    .map_err(|e| json!({ "message": format!("{}: {e}", disk_path.display()) }))?;
                (disk_path, text)
            };
            let base = read_path.parent().unwrap_or_else(|| Path::new("."));
            let rep = crate::replay::parse(&text, base)
                .map_err(|e| json!({ "message": format!("{path_str}: {e}") }))?;
            parsed.push((path_str.clone(), rep));
        }

        let warm = entelechy_session::Warm::open(&backend, self.base_options.limits)
            .map_err(|m| json!({ "message": m }))?;
        let mut resident = crate::replay::Resident::new(warm, store, fusion);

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
        let scenes: Option<Vec<String>> = match args.get("scenes").and_then(Json::as_array) {
            Some(list) => {
                let mut out = Vec::with_capacity(list.len());
                for item in list {
                    let s = item
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(
                            || json!({ "message": "`scenes` entries must be non-empty strings" }),
                        )?;
                    out.push(s.to_owned());
                }
                if out.is_empty() || out.len() > 9 {
                    return Err(json!({ "message": "`scenes` takes 1 to 9 scene paths" }));
                }
                Some(out)
            }
            None => None,
        };
        let organ = args
            .get("organ")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mode_count = usize::from(scene.is_some())
            + usize::from(scenes.is_some())
            + usize::from(organ.is_some());
        if mode_count > 1 {
            return Err(
                json!({ "message": "`player` takes at most one of `scene`, `scenes`, or `organ`" }),
            );
        }

        // Reuse an already-attached live Player unless `new_window: true`.
        if !new_window && matches!(self.target, Target::Attached(_)) {
            if let Ok(live_status) = self.dispatch_protocol("status", &json!({})) {
                if let Some(organ_spec) = organ {
                    let mut switched = self.call_organ(&json!({ "mount": organ_spec }))?;
                    if let Some(obj) = switched.as_object_mut() {
                        obj.insert("reused".to_owned(), json!(true));
                    }
                    return Ok(switched);
                }
                if let Some(scene_list) = &scenes {
                    let mut switched = self.call_open(&json!({ "scene": scene_list[0] }))?;
                    let mut spawned = Vec::new();
                    for (idx, extra) in scene_list.iter().enumerate().skip(1) {
                        let stem = Path::new(extra)
                            .parent()
                            .filter(|_| {
                                Path::new(extra)
                                    .file_name()
                                    .is_some_and(|f| f == "scene.esn")
                            })
                            .and_then(|p| p.file_name())
                            .or_else(|| Path::new(extra).file_stem())
                            .map(|s| s.to_string_lossy().into_owned())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| format!("u{}", idx + 1));
                        let name = format!("{stem}_{idx}");
                        let res = self.dispatch_protocol(
                            "universe",
                            &json!({
                                "action": "spawn",
                                "name": name,
                                "scene": extra,
                                "stage": true,
                            }),
                        )?;
                        spawned.push(res);
                    }
                    if let Some(obj) = switched.as_object_mut() {
                        obj.insert("reused".to_owned(), json!(true));
                        if !spawned.is_empty() {
                            obj.insert("spawned".to_owned(), Json::Array(spawned));
                        }
                    }
                    return Ok(switched);
                }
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
            self.active_capsule = None;
        }

        let exe = find_beside("player");
        let mut cmd = Command::new(&exe);
        if let Some(organ_spec) = organ {
            cmd.args(["--organ", organ_spec]);
        } else if let Some(scene_list) = &scenes {
            for s in scene_list {
                cmd.arg(s);
            }
        } else if let Some(scene_path) = scene {
            cmd.arg(scene_path);
        }
        cmd.args(["--serve", "--listen", "127.0.0.1:0"]);
        if let Some(backend) = args.get("backend").and_then(Json::as_str) {
            if !matches!(backend, "gpu" | "jit" | "native" | "cpu" | "best") {
                return Err(json!({
                    "message": format!("`backend` takes `gpu`, `jit`, `native`, `cpu`, or `best`, not `{backend}`"),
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
        apply_organs_env(&mut cmd, &self.organ_dirs);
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
        if args.get("f16").and_then(Json::as_bool).unwrap_or(false) {
            cli.push("--f16".to_owned());
        }
        if args.get("split").and_then(Json::as_bool).unwrap_or(false) {
            cli.push("--split".to_owned());
        }
        if args
            .get("raw_scale")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cli.push("--raw-scale".to_owned());
        }
        if args
            .get("raw_opacity")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            cli.push("--raw-opacity".to_owned());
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

        let mut _staging: Option<TempStagingDir> = None;
        let mut staged_from_memory = false;
        let mut folded_kernels = Vec::new();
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
            _ => {
                if matches!(self.target, Target::Idle) {
                    return Err(json!({
                        "message": "`export` needs `inputs` (or an open/attached scene to default from)",
                    }));
                }
                let snap = self.dispatch_protocol(
                    "document",
                    &json!({ "all": true, "include_published": true }),
                )?;
                let memory_backed = snap
                    .get("memory_backed")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let organ_meta = snap.get("organ").filter(|v| v.is_object());
                let is_organ = organ_meta.is_some();
                let organ_archive_source = organ_meta
                    .and_then(|o| o.get("source"))
                    .and_then(Json::as_str)
                    .map(PathBuf::from)
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                    });
                folded_kernels = extract_string_array(&snap, "folded_kernels");
                let root_str = snap
                    .get("root")
                    .and_then(Json::as_str)
                    .unwrap_or("scene.esn")
                    .to_owned();
                if memory_backed || is_organ || !folded_kernels.is_empty() {
                    let root_relative = snap
                        .get("root_relative")
                        .and_then(Json::as_str)
                        .unwrap_or("scene.esn")
                        .to_owned();
                    let docs = extract_snapshot_documents(&snap)?;
                    let editable_inputs = extract_snapshot_inputs(&snap);
                    let assets = extract_string_array(&snap, "assets");
                    let staging = TempStagingDir::new("export")
                        .map_err(|e| json!({ "message": format!("temp staging failed: {e}") }))?;
                    let scene_subdir = if let Some(archive) = &organ_archive_source {
                        let (subdir, _) = unpack_organ_archive(archive, staging.path())?;
                        subdir
                    } else {
                        PathBuf::new()
                    };
                    let scene_base = if scene_subdir.as_os_str().is_empty() {
                        staging.path().to_path_buf()
                    } else {
                        staging.path().join(&scene_subdir)
                    };
                    if !memory_backed && organ_archive_source.is_none() {
                        let source_home = Path::new(&root_str)
                            .parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .unwrap_or_else(|| Path::new("."));
                        for rel in &assets {
                            if safe_relative(rel) {
                                let src = source_home.join(rel);
                                let dst = scene_base.join(rel);
                                if src.exists() {
                                    copy_path_recursive(&src, &dst).map_err(
                                        |e| json!({ "message": format!("{}: {e}", src.display()) }),
                                    )?;
                                }
                            }
                        }
                    }
                    for (rel, text) in docs.iter().chain(editable_inputs.iter()) {
                        if safe_relative(rel) {
                            let dest = scene_base.join(rel);
                            if let Some(parent) = dest.parent() {
                                std::fs::create_dir_all(parent).map_err(
                                    |e| json!({ "message": format!("{}: {e}", parent.display()) }),
                                )?;
                            }
                            std::fs::write(&dest, text.as_bytes()).map_err(
                                |e| json!({ "message": format!("{}: {e}", dest.display()) }),
                            )?;
                        }
                    }
                    let scene_staged = scene_base.join(&root_relative).display().to_string();
                    staged_from_memory = memory_backed || is_organ;
                    _staging = Some(staging);
                    vec![scene_staged]
                } else {
                    vec![root_str]
                }
            }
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
        if staged_from_memory {
            resp["staged_from_memory"] = json!(true);
        }
        if !folded_kernels.is_empty() {
            resp["folded_kernels"] = json!(folded_kernels);
        }
        if let Some(b) = bytes {
            resp["bytes"] = json!(b);
        }
        Ok(resp)
    }
}

fn extract_snapshot_documents(snap: &Json) -> Result<Vec<(String, String)>, Json> {
    let Some(arr) = snap.get("documents").and_then(Json::as_array) else {
        return Err(json!({ "message": "project snapshot missing `documents`" }));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(path) = item.get("path").and_then(Json::as_str) else {
            continue;
        };
        let Some(text) = item.get("text").and_then(Json::as_str) else {
            continue;
        };
        out.push((path.to_owned(), text.to_owned()));
    }
    Ok(out)
}

fn extract_snapshot_inputs(snap: &Json) -> Vec<(String, String)> {
    let Some(arr) = snap.get("editable_inputs").and_then(Json::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(path) = item.get("path").and_then(Json::as_str) else {
            continue;
        };
        let Some(text) = item.get("text").and_then(Json::as_str) else {
            continue;
        };
        out.push((path.to_owned(), text.to_owned()));
    }
    out
}

fn extract_string_array(obj: &Json, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Json::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn safe_relative(path: &str) -> bool {
    let p = Path::new(path);
    let mut has_normal = false;
    for component in p.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            _ => return false,
        }
    }
    has_normal
}

fn paths_same_dir(a: &Path, b: &Path) -> bool {
    let ca = std::fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = std::fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    ca == cb
}

fn unpack_organ_archive(archive: &Path, dest_dir: &Path) -> Result<(PathBuf, usize), Json> {
    let decoded = entelechy_protocol::organ::decode_archive_files(archive)
        .map_err(|m| json!({ "message": m }))?;
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| json!({ "message": format!("{}: {e}", dest_dir.display()) }))?;
    let count = decoded.files.len();
    for (rel, bytes) in decoded.files {
        let dest = dest_dir.join(&rel);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| json!({ "message": format!("{}: {e}", parent.display()) }))?;
        }
        std::fs::write(&dest, &bytes)
            .map_err(|e| json!({ "message": format!("{}: {e}", dest.display()) }))?;
    }
    Ok((decoded.scene_subdir, count))
}

fn copy_path_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    if src.is_dir() {
        std::fs::create_dir_all(dst)?;
        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            copy_path_recursive(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else {
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
struct TempStagingDir(PathBuf);

#[cfg(not(target_arch = "wasm32"))]
impl TempStagingDir {
    fn new(tag: &str) -> std::io::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("entelechy-mcp-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempStagingDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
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
fn apply_organs_env(cmd: &mut std::process::Command, organ_dirs: &[PathBuf]) {
    if !organ_dirs.is_empty()
        && let Ok(joined) = std::env::join_paths(organ_dirs)
    {
        cmd.env(entelechy_protocol::organ::ORGANS_ENV, joined);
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
