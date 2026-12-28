//! CLI argument parsing, scene/capsule target resolution, and package discovery.

use std::path::{Path, PathBuf};

use entelechy_player::window::PointerMode;

#[cfg(feature = "studio")]
pub(crate) const EMPTY_STAGE: &str = entelechy_studio::host::EMPTY_STAGE;

#[cfg(not(feature = "studio"))]
pub(crate) const EMPTY_STAGE: &str = "\
node void: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(1, 1);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
output result <- void.result;
";

pub(crate) const USAGE: &str = "\
usage:
  entelechy-player [<scene.esn|world.entc>]... [--library <dir|file>] [--input <name>=<path>]...
              [--output <name>=<path>]... [--param <name>=<literal>]... [--scale <n>]
              [--folder <name,...> [--folder-allow <file.write,file.delete>]]
              [--replay <file.replay>] [--show-while-building]
              [--window <w>x<h>] [--fullscreen] [--backend gpu|cpu|jit|best] [--memory <MB>] [--work <M>]
              [--allow file.read|file.write|file.delete=<dir>]...
              [--allow clipboard.read|clipboard.write]... [--grant <capability,...>]
      Open a window showing the scene output once its Kernels have first
      prepared, showing Entelechy's Living Seed emblem and live build progress
      on the canvas while Kernels compile and build. Pass 2 or more scene paths,
      .entc capsules, or project folders to launch them on the live paginated
      Multiverse Stage sharing one GPU device and pipeline cache (click a tile
      or press Cmd/Ctrl+1..9 to route keyboard/pointer/gamepad/audio focus,
      Cmd/Ctrl+[/] or PageUp/PageDown to flip stage pages across 32+ worlds,
      double-click or press F2 to toggle grid vs fullscreen, F3 to toggle live
      vs frozen background tiles, F11 or Alt+Enter to toggle native borderless
      fullscreen Player, F12 or Cmd/Ctrl+\\ (or the edge pill) to toggle the
      draggable/dockable 4-tab Studio Inspector (default bottom-docked in
      integrated overlay mode so Player stays 100% full-viewport underneath,
      toggleable to 2-pane split via Ctrl/Cmd+Shift+\\, header icon, or
      `:dock split`; 4 skins soul/void/anime/blender via header swatch or
      `:theme`; CAPSULE with live/signed file tree, PQ provenance, & code
      viewer; GRAPH with nebula/ring/flow/seed layouts, middle-mouse pan &
      Houdini contextual node & scene params; DEBUG with FPS, clickable GPU
      hotspots, VRAM & Preview picker; and SESSION with Human x AI live stream,
      MCP door & command/JSON console), F10 to jump to DEBUG,
      and F1 or Cmd/Ctrl+K/P to jump to SESSION). Without a target or
      --replay, open an empty resting stage; Cmd+O (Ctrl+O elsewhere, when
      --folder is not set) chooses a .esn scene, .entc capsule, .replay, or
      .ent file, and dropping a .esn, .entc, .replay, .ent or project folder
      onto the window switches to it in place over the same warm backend.
      Kernel files are republished as they change, the disk looked at four
      times a second; a rejected change keeps the running version. The pointer
      and keys reach Kernels that declare `input.read`, and so do the
      window's size in pixels and its scale factor, which a node's `domain`
      may take as `window()`; --window opens the window at that logical size
      instead of the output's size times --scale. F5 resets state;
      F6 cycles the preview through the graph's nodes and back to the output;
      F10 shows a line of frame data over the picture, naming the port shown.
      F8 holds the scene's time still or lets it run on; F9 steps it a
      frame (1/60 s) on, F7 a frame back. Frames go on while it is held,
      so the scene still takes the keys and pointer: what it draws from
      its time stands still.
      Tab, Escape and every other key are the scene's.
      --param <name>=<literal> sets a parameter the scene declares, before
      its first frame.
      --show-while-building opens the window once what state and kept
      outputs read is built, what only shows drawn by the processor until
      the device has built it: a sooner window, slower frames meanwhile.
      --folder <name,...> lets Cmd+O (Ctrl+O elsewhere) choose a folder in the
      system's dialog for those inputs and outputs, each one that reads or
      writes a directory (files, checks, outline, to files): placed there at
      once, the folder allowed reads and what --folder-allow
      <file.write,file.delete> says, a folder chosen before given back.
      --input and --output read and write the scene's input or output at the
      path given in place of the one it names.
      --hold-pointer holds the pointer in the window once it is clicked:
      the system's cursor is locked and hidden, the scene's pointer moves
      with the mouse and stays inside the window (the scene draws it);
      the window losing the focus (Cmd+Tab) lets it go.
      --lock-pointer locks and hides the system's cursor once clicked and
      moves the scene's pointer by the mouse's motion without clamping to
      the window's edges, for a first-person view; Escape or losing focus
      lets it go.
      --memory says how many mebibytes of Fields the Host may hold at once,
      2048 by default; a scene of millions of triangles wants more.
      --work says how many million loop iterations one run of a Kernel may
      take, all its elements together, 4000 by default.
      --allow file.write=<dir> lets the scene's outputs written `to` a file
      land in that directory; nothing is written without it.
      --allow file.delete=<dir> lets an output `to files` remove and
      rename files there.
      --allow file.read=<dir> lets a served scene's inputs read files
      there; with --serve a scene reads only beside its documents without
      it.
      --allow clipboard.read lets an input `= clipboard` read the system's
      clipboard, --allow clipboard.write an output `to clipboard` put text
      there; without them the clipboard reads empty and nothing is put.
      --replay <file.replay> plays a replay in the window: its pointer,
      keys and window drive the scene at the replay's own times, its
      checks run as they come, and when it ends what it observed is
      printed and the window is yours. The replay names its scene, so
      `entelechy-player --replay <file.replay>` is enough.
      Close the window, or press Cmd+Q, to quit.
      With --serve, the creation protocol runs on stdin and stdout inside the
      window, and on every connection to --listen <host:port>: an agent's
      publish, compose, and param land in the frame a person watches, and
      its evaluate observes that person's input. A browser's page connects
      from this machine; a page elsewhere only from an origin
      --allow-origin <origin> names (`null` for a page opened from a file).
      --minimal starts as a pure minimal Player with the built-in Studio UI
      unmounted (zero pill, zero drawer chrome, zero Studio key capture; press
      Shift+F12 to mount or unmount Studio at any time, and --serve still
      accepts external Studio / AI protocol clients). --studio explicitly mounts
      Studio on startup (default). --fullscreen launches the window directly in
      borderless fullscreen (toggle anytime with F11, Alt+Enter, or `:fullscreen`).
      --agent <cmd> (or ENTELECHY_AGENT_CMD) starts a local resident AI worker
      connected to this Player's Creation Protocol listener (`ENTELECHY_LISTEN`)
      so `@agent <message>` prompts in `SESSION` receive live replies while
      sharing Atom Pen strokes and Graph selection. Terminated cleanly on exit.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExtraWorld {
    Scene(PathBuf),
    Capsule(String),
}

pub(crate) struct Options {
    pub(crate) session: entelechy_session::SessionOptions,
    pub(crate) extra_worlds: Vec<ExtraWorld>,
    pub(crate) scale: u32,
    pub(crate) window: Option<(u32, u32)>,
    pub(crate) fullscreen: bool,
    pub(crate) serve: bool,
    pub(crate) listen: Option<String>,
    pub(crate) agent: Option<String>,
    pub(crate) origins: Vec<String>,
    pub(crate) no_audio: bool,
    pub(crate) minimal: bool,
    pub(crate) show_while_building: bool,
    pub(crate) replay: Option<entelechy_session::replay::Replay>,
    pub(crate) organ: Option<String>,
    pub(crate) capsule: Option<String>,
    pub(crate) organs: Vec<PathBuf>,
    pub(crate) pointer_mode: PointerMode,
    pub(crate) folder: Vec<String>,
    pub(crate) folder_allow: Vec<String>,
}

pub(crate) enum Target {
    EmptyStage,
    Scene(PathBuf),
    OverlayScene(PathBuf),
    Organ(String),
    Capsule {
        spec: String,
        fork_mode: Option<entelechy_session::capsule::CapsuleForkMode>,
    },
    ForkedCapsule {
        sources: Vec<(String, String)>,
        parent_world_hash: [u8; 32],
        title: String,
        fork_name: Option<String>,
    },
    Replay(entelechy_session::replay::Replay),
}

impl Target {
    pub(crate) fn display_title(&self) -> Option<String> {
        match self {
            Self::EmptyStage => None,
            Self::Scene(path) | Self::OverlayScene(path) => {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
                if matches!(stem, "scene" | "main")
                    && let Some(dir) = path.parent().and_then(|p| p.file_name())
                {
                    return Some(dir.to_string_lossy().into_owned());
                }
                Some(stem.to_owned())
            }
            Self::Organ(spec) => {
                let p = Path::new(spec);
                let label = p
                    .file_stem()
                    .or_else(|| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or(spec);
                Some(label.to_owned())
            }
            Self::Capsule { spec, .. } => {
                if let Some(rest) = spec.strip_prefix("ent://") {
                    let short = &rest[..rest.len().min(12)];
                    return Some(format!("ent://{short}"));
                }
                let p = Path::new(spec);
                let label = p
                    .file_stem()
                    .or_else(|| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or(spec);
                Some(label.to_owned())
            }
            Self::ForkedCapsule {
                title, fork_name, ..
            } => Some(
                fork_name
                    .as_deref()
                    .map(|n| format!("fork:{n}"))
                    .unwrap_or_else(|| format!("fork:{title}")),
            ),
            Self::Replay(replay) => replay
                .scene
                .parent()
                .and_then(|p| p.file_name())
                .or_else(|| replay.scene.file_stem())
                .map(|s| s.to_string_lossy().into_owned()),
        }
    }
}

pub(crate) fn load_replay_file(path: &Path) -> Result<entelechy_session::replay::Replay, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    entelechy_session::replay::parse(&text, base).map_err(|e| format!("{}: {e}", path.display()))
}

fn resolve_scene_in_dir(dir: &Path) -> Result<PathBuf, String> {
    for candidate in ["scene.esn", "main.esn"] {
        let path = dir.join(candidate);
        if path.is_file() {
            return Ok(path);
        }
    }
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut scenes: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("esn"))
        })
        .collect();
    scenes.sort();
    match scenes.len() {
        1 => Ok(scenes.remove(0)),
        0 => Err(format!("{}: no .esn scene found in folder", dir.display())),
        _ => Err(format!(
            "{}: multiple .esn files in folder; choose one directly",
            dir.display()
        )),
    }
}

pub(crate) fn resolve_spec_target(raw: &str) -> Result<Target, String> {
    let trimmed = raw.trim();
    if entelechy_session::capsule::transport::WorldUri::is_capsule_target(trimmed) {
        if !entelechy_session::capsule::transport::WorldUri::is_remote_or_ent(trimmed)
            && !Path::new(trimmed).exists()
        {
            return Err(format!("{trimmed}: capsule file does not exist"));
        }
        return Ok(Target::Capsule {
            spec: trimmed.to_owned(),
            fork_mode: None,
        });
    }
    resolve_path_target(Path::new(trimmed))
}

pub(crate) fn resolve_path_target(path: &Path) -> Result<Target, String> {
    if let Some(raw) = path.to_str()
        && entelechy_session::capsule::transport::WorldUri::is_remote_or_ent(raw)
    {
        return Ok(Target::Capsule {
            spec: raw.trim().to_owned(),
            fork_mode: None,
        });
    }
    if !path.exists() {
        return Err(format!("{}: path does not exist", path.display()));
    }
    if path.is_dir() {
        return resolve_scene_in_dir(path).map(Target::Scene);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if ext.eq_ignore_ascii_case("entc") {
        return Ok(Target::Capsule {
            spec: path.display().to_string(),
            fork_mode: None,
        });
    }
    if ext.eq_ignore_ascii_case("replay") {
        return load_replay_file(path).map(Target::Replay);
    }
    if ext.eq_ignore_ascii_case("esn") {
        return Ok(Target::Scene(path.to_path_buf()));
    }
    if ext.eq_ignore_ascii_case("json") {
        return Ok(Target::Organ(path.display().to_string()));
    }
    if ext.eq_ignore_ascii_case("ent") {
        let mut dir = path.parent();
        for _ in 0..3 {
            let Some(anc) = dir else { break };
            if anc
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".entpkg"))
            {
                break;
            }
            if let Ok(scene) = resolve_scene_in_dir(anc) {
                return Ok(Target::Scene(scene));
            }
            dir = anc.parent();
        }
    }
    Err(format!(
        "{}: expected a .esn scene, .entc PQ capsule, .replay file, or project folder",
        path.display()
    ))
}

fn has_entpkg(dir: &Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.filter_map(Result::ok).any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(".entpkg"))
        })
    })
}

pub(crate) fn discover_packages(base: &[PathBuf], scene: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = Vec::new();
    let mut push = |candidate: PathBuf| {
        let Ok(canon) = candidate.canonicalize() else {
            return;
        };
        if !seen.contains(&canon) {
            seen.push(canon);
            dirs.push(candidate);
        }
    };
    let builtin_canon =
        entelechy_session::builtin_std_packages_dir().and_then(|dir| dir.canonicalize().ok());
    let mut deferred_builtin = Vec::new();
    for dir in base {
        let is_builtin = builtin_canon
            .as_ref()
            .is_some_and(|b| dir.canonicalize().ok().as_ref() == Some(b));
        if is_builtin {
            deferred_builtin.push(dir.clone());
        } else {
            push(dir.clone());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let candidate = anc.join("packages");
            if has_entpkg(&candidate) {
                push(candidate);
            }
        }
    }
    if let Some(scene) = scene {
        let anchored = scene.canonicalize().unwrap_or_else(|_| scene.to_path_buf());
        for anc in anchored.ancestors().skip(1).take(6) {
            for rel in ["packages", "entelechy/packages"] {
                let candidate = anc.join(rel);
                if has_entpkg(&candidate) {
                    push(candidate);
                }
            }
        }
    }
    for dir in deferred_builtin {
        push(dir);
    }
    dirs
}

fn dedup_branch_name(raw: &str, existing: &[String]) -> String {
    let mut base: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(56)
        .collect();
    if base.is_empty()
        || base == "main"
        || (base.starts_with('u')
            && base.len() > 1
            && base[1..].bytes().all(|b| b.is_ascii_digit()))
    {
        base = format!("world_{base}");
    }
    if !existing.contains(&base) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}_{n}");
        if !existing.contains(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

pub(crate) fn branch_name_for_scene(path: &Path, existing: &[String]) -> String {
    let raw = if path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| matches!(n, "scene.esn" | "main.esn"))
    {
        path.parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("world")
    } else {
        path.file_stem().and_then(|s| s.to_str()).unwrap_or("world")
    };
    dedup_branch_name(raw, existing)
}

pub(crate) fn branch_name_for_extra(extra: &ExtraWorld, existing: &[String]) -> String {
    match extra {
        ExtraWorld::Scene(path) => branch_name_for_scene(path, existing),
        ExtraWorld::Capsule(spec) => {
            if let Some(rest) = spec.strip_prefix("ent://") {
                let short = &rest[..rest.len().min(12)];
                return dedup_branch_name(&format!("ent_{short}"), existing);
            }
            if spec.starts_with("http://") || spec.starts_with("https://") {
                let without_query = spec.split(['?', '#']).next().unwrap_or(spec);
                let leaf = without_query
                    .rsplit('/')
                    .find(|seg| !seg.is_empty())
                    .unwrap_or("capsule");
                let stem = Path::new(leaf)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(leaf);
                return dedup_branch_name(stem, existing);
            }
            branch_name_for_scene(Path::new(spec), existing)
        }
    }
}

pub(crate) fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        session: entelechy_session::SessionOptions::from_environment(),
        extra_worlds: Vec::new(),
        scale: 2,
        window: None,
        fullscreen: false,
        serve: false,
        listen: None,
        agent: None,
        origins: Vec::new(),
        no_audio: false,
        minimal: false,
        show_while_building: false,
        replay: None,
        organ: None,
        capsule: None,
        organs: entelechy_protocol::organ::environment_organs(),
        pointer_mode: PointerMode::Free,
        folder: Vec::new(),
        folder_allow: Vec::new(),
    };
    let mut raw_extras: Vec<String> = Vec::new();
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if !arg.starts_with('-') && options.session.scene.is_some() {
            raw_extras.push(arg);
            continue;
        }
        if options.session.read(&arg, &mut || iter.next())? {
            continue;
        }
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--serve" => options.serve = true,
            "--listen" => {
                options.serve = true;
                options.listen = Some(value("--listen")?);
            }
            "--agent" => {
                options.serve = true;
                options.agent = Some(value("--agent")?);
            }
            "--allow-origin" => options.origins.push(value("--allow-origin")?),
            "--no-audio" => options.no_audio = true,
            "--fullscreen" => options.fullscreen = true,
            "--minimal" => options.minimal = true,
            "--studio" => options.minimal = false,
            "--show-while-building" => options.show_while_building = true,
            "--hold-pointer" => options.pointer_mode = PointerMode::Hold,
            "--lock-pointer" => options.pointer_mode = PointerMode::Lock,
            "--folder" => options.folder.extend(listed(&value("--folder")?)),
            "--folder-allow" => {
                for grant in listed(&value("--folder-allow")?) {
                    if !["file.read", "file.write", "file.delete"].contains(&grant.as_str()) {
                        return Err(format!(
                            "--folder-allow takes file.read, file.write and file.delete, not `{grant}`"
                        ));
                    }
                    options.folder_allow.push(grant);
                }
            }
            "--replay" => {
                let path = PathBuf::from(value("--replay")?);
                options.replay = Some(load_replay_file(&path)?);
            }
            "--organ" => {
                options.organ = Some(value("--organ")?);
            }
            "--organs" => {
                options.organs.push(PathBuf::from(value("--organs")?));
            }
            "--scale" => {
                options.scale = value("--scale")?
                    .parse::<u32>()
                    .ok()
                    .filter(|scale| *scale > 0)
                    .ok_or_else(|| "--scale needs a positive integer".to_string())?;
            }
            "--window" => {
                let ([w, h], _) = entelechy_session::parse_window(&value("--window")?)?;
                options.window = Some((w as u32, h as u32));
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if options.replay.is_none()
        && options.organ.is_none()
        && options.capsule.is_none()
        && let Some(given) = options.session.scene.clone()
        && (given
            .to_str()
            .is_some_and(entelechy_session::capsule::transport::WorldUri::is_capsule_target)
            || given.is_dir()
            || given.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("replay")
                    || e.eq_ignore_ascii_case("ent")
                    || e.eq_ignore_ascii_case("json")
            }))
    {
        let resolved = given
            .to_str()
            .map(resolve_spec_target)
            .unwrap_or_else(|| resolve_path_target(&given))?;
        match resolved {
            Target::Scene(scene) | Target::OverlayScene(scene) => {
                options.session.scene = Some(scene)
            }
            Target::Organ(spec) => {
                options.session.scene = None;
                options.organ = Some(spec);
            }
            Target::Capsule { spec, .. } => {
                options.session.scene = None;
                options.capsule = Some(spec);
            }
            Target::Replay(replay) => {
                options.session.scene = None;
                options.replay = Some(replay);
            }
            Target::EmptyStage | Target::ForkedCapsule { .. } => {}
        }
    }
    if !raw_extras.is_empty() {
        if options.replay.is_some() || options.organ.is_some() {
            return Err("multiple worlds cannot be combined with --replay or --organ".into());
        }
        let mut resolved_extras = Vec::with_capacity(raw_extras.len());
        for extra in &raw_extras {
            match resolve_spec_target(extra)? {
                Target::Scene(scene) | Target::OverlayScene(scene) => {
                    resolved_extras.push(ExtraWorld::Scene(scene));
                }
                Target::Capsule { spec, .. } => {
                    resolved_extras.push(ExtraWorld::Capsule(spec));
                }
                _ => {
                    return Err(format!(
                        "{extra}: additional Multiverse Stage arguments must be .esn scenes, .entc capsules, or project folders"
                    ));
                }
            }
        }
        options.extra_worlds = resolved_extras;
    }
    if let Some(replay) = &options.replay {
        options
            .session
            .scene
            .get_or_insert_with(|| replay.scene.clone());
        if options.session.library.is_none() {
            options.session.library = replay.kernels.clone();
        }
        if options.window.is_none() {
            options.window = replay.steps.iter().find_map(|step| match step {
                entelechy_session::replay::Step::Window { size, scale } => {
                    Some(((size[0] / scale) as u32, (size[1] / scale) as u32))
                }
                _ => None,
            });
        }
    }
    Ok(options)
}

fn listed(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) fn empty_stage_prompt() -> &'static str {
    #[cfg(feature = "studio")]
    {
        entelechy_studio::host::empty_stage_prompt(cfg!(target_os = "macos"))
    }
    #[cfg(not(feature = "studio"))]
    {
        if cfg!(target_os = "macos") {
            "cmd+o or drop a .esn / .entc / .replay"
        } else {
            "ctrl+o or drop a .esn / .entc / .replay"
        }
    }
}
