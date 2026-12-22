//! The `entelechy-player` command: a window, sound card and pads over a live
//! session. Frames, key meanings and the frame line are
//! `entelechy_session::play`'s; the window loop is `entelechy_player::window`.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use entelechy_kernel::Progress;
use entelechy_player::gamepad::Gamepad;
use entelechy_player::window::{
    PointerMode, SystemClipboard, WindowConfig, WindowHooks, WindowRunner, clock,
};
use entelechy_session::play::hud::{StageCard, loading_card};
use entelechy_session::play::{Play, View};
use entelechy_session::{Kept, Session, Store, Warm};
use serde_json::{Value as Json, json};
use winit::event_loop::ActiveEventLoop;

const EMPTY_STAGE: &str = "\
node void: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(1, 1);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
output result <- void.result;
";

const USAGE: &str = "\
usage:
  entelechy-player [<scene.esn>]... [--library <dir|file>] [--input <name>=<path>]...
              [--output <name>=<path>]... [--param <name>=<literal>]... [--scale <n>]
              [--folder <name,...> [--folder-allow <file.write,file.delete>]]
              [--replay <file.replay>] [--show-while-building]
              [--window <w>x<h>] [--backend gpu|cpu|jit|best] [--memory <MB>] [--work <M>]
              [--allow file.read|file.write|file.delete=<dir>]...
              [--allow clipboard.read|clipboard.write]... [--grant <capability,...>]
      Open a window showing the scene output once its Kernels have first
      prepared, showing Entelechy's Living Seed emblem and live build progress
      on the canvas while Kernels compile and build. Pass 2 or more scene paths
      or project folders to launch them on the live paginated Multiverse Stage
      sharing one GPU device and pipeline cache (click a tile or press
      Cmd/Ctrl+1..9 to route keyboard/pointer/gamepad/audio focus, Cmd/Ctrl+[/]
      or PageUp/PageDown to flip stage pages across 32+ worlds, double-click or
      press F2 to toggle grid vs fullscreen, F3 to toggle live vs frozen
      background tiles, F12 or Cmd/Ctrl+\\ (or the edge pill) to toggle the
      draggable/dockable 3-tab Studio Inspector (default bottom-docked; 4 skins
      soul/void/anime/blender via header swatch or `:theme`; GRAPH with
      nebula/ring/flow/seed layouts, middle-mouse pan & Houdini contextual node
      & scene params; DEBUG with FPS, clickable GPU hotspots, VRAM & Preview
      picker; and SESSION with Human x AI live stream, MCP door & command/JSON
      console), F10 to jump to DEBUG,
      and F1 or Cmd/Ctrl+K/P to jump to SESSION). Without <scene.esn> or
      --replay, open an empty resting stage; Cmd+O (Ctrl+O elsewhere, when
      --folder is not set) chooses a .esn scene or .replay file, and dropping
      a .esn, .replay, .ent or project folder onto the window switches to it
      in place over the same warm backend. Kernel files are republished as
      they change, the disk looked at four times a second; a rejected change
      keeps the running version. The pointer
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
      --agent <cmd> (or ENTELECHY_AGENT_CMD) starts a local resident AI worker
      connected to this Player's Creation Protocol listener (`ENTELECHY_LISTEN`)
      so `@agent <message>` prompts in `SESSION` receive live replies while
      sharing Atom Pen strokes and Graph selection. Terminated cleanly on exit.";

struct Options {
    session: entelechy_session::SessionOptions,
    extra_scenes: Vec<PathBuf>,
    scale: u32,
    window: Option<(u32, u32)>,
    serve: bool,
    listen: Option<String>,
    agent: Option<String>,
    origins: Vec<String>,
    no_audio: bool,
    show_while_building: bool,
    replay: Option<entelechy_session::replay::Replay>,
    organ: Option<String>,
    capsule: Option<String>,
    organs: Vec<PathBuf>,
    pointer_mode: PointerMode,
    folder: Vec<String>,
    folder_allow: Vec<String>,
}

enum Target {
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
    fn display_title(&self) -> Option<String> {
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

fn load_replay_file(path: &Path) -> Result<entelechy_session::replay::Replay, String> {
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

fn resolve_spec_target(raw: &str) -> Result<Target, String> {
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

fn resolve_path_target(path: &Path) -> Result<Target, String> {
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

fn discover_packages(base: &[PathBuf], scene: Option<&Path>) -> Vec<PathBuf> {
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

fn branch_name_for_scene(path: &Path, existing: &[String]) -> String {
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
    let mut base: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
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

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        session: entelechy_session::SessionOptions::from_environment(),
        extra_scenes: Vec::new(),
        scale: 2,
        window: None,
        serve: false,
        listen: None,
        agent: None,
        origins: Vec::new(),
        no_audio: false,
        show_while_building: false,
        replay: None,
        organ: None,
        capsule: None,
        organs: entelechy_protocol::organ::environment_organs(),
        pointer_mode: PointerMode::Free,
        folder: Vec::new(),
        folder_allow: Vec::new(),
    };
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if !arg.starts_with('-') && options.session.scene.is_some() {
            options.extra_scenes.push(PathBuf::from(arg));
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
    if !options.extra_scenes.is_empty() {
        if options.replay.is_some() || options.organ.is_some() || options.capsule.is_some() {
            return Err(
                "multiple scenes cannot be combined with --replay, --organ, or a PQ capsule".into(),
            );
        }
        let mut resolved_extras = Vec::with_capacity(options.extra_scenes.len());
        for extra in &options.extra_scenes {
            match resolve_path_target(extra)? {
                Target::Scene(scene) | Target::OverlayScene(scene) => resolved_extras.push(scene),
                _ => {
                    return Err(format!(
                        "{}: additional Multiverse Stage arguments must be .esn scenes or project folders",
                        extra.display()
                    ));
                }
            }
        }
        options.extra_scenes = resolved_extras;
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

fn empty_stage_prompt() -> &'static str {
    if cfg!(target_os = "macos") {
        "cmd+o or drop a .esn / .entc / .replay"
    } else {
        "ctrl+o or drop a .esn / .entc / .replay"
    }
}

struct OpenedCapsuleInfo {
    trust: entelechy_session::capsule::CapsuleTrust,
    forked_overlay: bool,
    warnings: Vec<String>,
}

struct LoadedScene {
    session: Session,
    play: Play,
    from_cli: bool,
    initial_size: Option<(u32, u32)>,
    label: Option<PathBuf>,
    capsule_opened: Option<OpenedCapsuleInfo>,
}

struct CapsuleLoadTarget {
    spec: String,
    fork_mode: Option<entelechy_session::capsule::CapsuleForkMode>,
}

struct PendingLoad {
    title: String,
    progress: Progress,
    fusing: Arc<AtomicBool>,
    go: Arc<AtomicBool>,
    aborted: Arc<AtomicBool>,
    receiver: Receiver<Result<LoadedScene, String>>,
}

impl Drop for PendingLoad {
    fn drop(&mut self) {
        self.aborted.store(true, Ordering::Release);
        self.go.store(true, Ordering::Release);
    }
}

struct StageEnv {
    warm: Arc<Warm>,
    backend_name: &'static str,
    base_options: entelechy_session::SessionOptions,
    organ_dirs: Vec<PathBuf>,
    serve: bool,
    listen_bound: Option<String>,
    show_while_building: bool,
}

impl StageEnv {
    fn badge(&self) -> String {
        match &self.listen_bound {
            Some(bound) => format!("live · {bound}"),
            None => format!("native · {}", self.backend_name),
        }
    }

    fn empty_card(&self, error: Option<&str>) -> StageCard {
        StageCard {
            badge: self.badge(),
            title: None,
            progress: None,
            failed: error.is_some(),
            detail: error
                .map(str::to_owned)
                .unwrap_or_else(|| empty_stage_prompt().to_owned()),
        }
    }

    fn open_empty(&self, keep_hud: bool) -> Result<(Session, Play), String> {
        let mut session_options = self.base_options.clone();
        session_options.library = None;
        session_options.overrides = Default::default();
        session_options.params.clear();
        session_options.packages = discover_packages(&session_options.packages, None);
        let stage_path = PathBuf::from("__stage__/scene.esn");
        let kept = Arc::new(Kept::new(session_options.store()));
        kept.write(&stage_path, EMPTY_STAGE.as_bytes())
            .map_err(|e| e.to_string())?;
        session_options.scene = Some(stage_path);

        let mut session = session_options.open_over_in(self.warm.runtime(), kept)?;
        session.give_clipboard(Box::new(SystemClipboard));
        if self.serve {
            session.restrict_reads()?;
        }
        let _ = session.sync();
        session.set_background(true);

        let mut play = Play::new(clock);
        play.set_stage_card(Some(self.empty_card(None)));
        if self.serve {
            play.set_always_clocked(&mut session, true);
        }
        if keep_hud {
            play.set_hud(&mut session, true);
        }
        Ok((session, play))
    }

    /// Prepares a target scene or replay before syncing its Kernels, returning
    /// the unsynced `Session` (whose `progress()` tracks compilation) and any
    /// replay to start once synced.
    fn prepare_session(
        &self,
        target: Target,
        from_cli: bool,
    ) -> Result<(Session, Option<entelechy_session::replay::Replay>), String> {
        let mut session_options = self.base_options.clone();
        if !from_cli {
            session_options.library = None;
            session_options.overrides = Default::default();
            session_options.params.clear();
        }
        let mut replay_to_run = None;
        let mut organ_info = None;
        let mut forked_from = None;
        let store: Arc<dyn Store> = match target {
            Target::EmptyStage => unreachable!("empty stage uses open_empty"),
            Target::Capsule { .. } => unreachable!("capsule uses spawn_capsule_load"),
            Target::Scene(path) => {
                session_options.packages =
                    discover_packages(&session_options.packages, Some(&path));
                session_options.scene = Some(path);
                session_options.store()
            }
            Target::OverlayScene(path) => {
                session_options.packages =
                    discover_packages(&session_options.packages, Some(&path));
                let prepared =
                    entelechy_protocol::organ::mount_scene_overlay(&path, session_options.store())?;
                session_options.scene = Some(prepared.scene);
                organ_info = Some(prepared.info);
                prepared.store
            }
            Target::Organ(spec) => {
                let hint = Path::new(&spec);
                let hint_path = hint.exists().then_some(hint);
                session_options.packages = discover_packages(&session_options.packages, hint_path);
                let prepared = entelechy_protocol::organ::prepare_organ(
                    &spec,
                    &self.organ_dirs,
                    session_options.store(),
                )?;
                session_options.scene = Some(prepared.scene);
                organ_info = Some(prepared.info);
                prepared.store
            }
            Target::ForkedCapsule {
                sources,
                parent_world_hash,
                fork_name,
                ..
            } => {
                session_options.packages = discover_packages(&session_options.packages, None);
                let (kept, root_scene) = entelechy_session::capsule::materialize_fork_overlay(
                    &sources,
                    parent_world_hash,
                    fork_name.as_deref(),
                    session_options.store(),
                )?;
                session_options.scene = Some(root_scene);
                forked_from = Some(parent_world_hash);
                kept
            }
            Target::Replay(replay) => {
                if !from_cli || session_options.scene.is_none() {
                    session_options.scene = Some(replay.scene.clone());
                }
                if session_options.library.is_none() {
                    session_options.library = replay.kernels.clone();
                }
                session_options.packages =
                    discover_packages(&session_options.packages, session_options.scene.as_deref());
                let store = entelechy_session::replay::store_for(&replay, session_options.store());
                replay_to_run = Some(replay);
                store
            }
        };
        let mut session = session_options.open_over_in(self.warm.runtime(), store)?;
        if let Some(info) = organ_info {
            session.set_organ_info(Some(info));
        }
        if let Some(parent) = forked_from {
            session.set_forked_from(Some(parent));
        }
        if let Some(replay) = &replay_to_run {
            entelechy_session::replay::allow_on(replay, &mut session)?;
        }
        if self.serve {
            session.restrict_reads()?;
        }
        session.show_while_building(self.show_while_building && replay_to_run.is_none());
        Ok((session, replay_to_run))
    }

    fn spawn_capsule_load(
        &self,
        capsule: CapsuleLoadTarget,
        title: String,
        from_cli: bool,
        keep_hud: bool,
        warm_view: View,
        label: Option<PathBuf>,
    ) -> Result<PendingLoad, String> {
        let CapsuleLoadTarget { spec, fork_mode } = capsule;
        let warm = Arc::clone(&self.warm);
        let serve = self.serve;
        let base_options = self.base_options.clone();
        let requested_limits = self.base_options.limits;
        let effective_fork_mode = fork_mode.unwrap_or(if serve {
            entelechy_session::capsule::CapsuleForkMode::Auto
        } else {
            entelechy_session::capsule::CapsuleForkMode::BundleOnly
        });
        let progress = Progress::default();
        let fusing = Arc::new(AtomicBool::new(false));
        let fusing_worker = Arc::clone(&fusing);
        let go = Arc::new(AtomicBool::new(false));
        let go_worker = Arc::clone(&go);
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_worker = Arc::clone(&aborted);
        let (sender, receiver) = channel();
        std::thread::Builder::new()
            .name("entelechy-capsule-load".into())
            .spawn(move || {
                let waited = Instant::now();
                while !go_worker.load(Ordering::Acquire)
                    && waited.elapsed() < Duration::from_millis(500)
                {
                    std::thread::sleep(Duration::from_millis(4));
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                let result = (|| -> Result<LoadedScene, String> {
                    let uri = entelechy_session::capsule::transport::WorldUri::parse(&spec)?;
                    let bytes = match entelechy_session::capsule::transport::fetch_capsule(&uri)? {
                        entelechy_session::capsule::transport::FetchOutcome::Ready(bytes) => bytes,
                        entelechy_session::capsule::transport::FetchOutcome::PaymentRequired(
                            ch,
                        ) => {
                            return Err(ch.summary());
                        }
                    };
                    let mut verified = entelechy_session::capsule::Capsule::verify(&bytes)?;
                    let _ = entelechy_session::capsule::transport::cache_put(&verified, &bytes);
                    let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
                    let clamped = entelechy_session::capsule::enforce_limits(
                        &policy,
                        &mut verified,
                        requested_limits,
                    )?;
                    let trust = verified.trust.clone();
                    let wants_fork = match effective_fork_mode {
                        entelechy_session::capsule::CapsuleForkMode::BundleOnly => false,
                        entelechy_session::capsule::CapsuleForkMode::Auto => {
                            !verified.sources.is_empty()
                        }
                        entelechy_session::capsule::CapsuleForkMode::RequireFork => {
                            if verified.sources.is_empty() {
                                return Err(format!(
                                    "capsule `{}` (ent://{}) was packed with `--no-source` and carries no signed source documents to fork",
                                    trust.title,
                                    trust.world_hash_short()
                                ));
                            }
                            true
                        }
                    };

                    let mut warnings = Vec::new();
                    let mut forked_overlay = false;
                    let mut forked_session: Option<Session> = None;

                    if wants_fork {
                        let fork_attempt = (|| -> Result<Session, String> {
                            let mut fork_opts = base_options.clone();
                            fork_opts.limits = clamped;
                            fork_opts.allow.clear();
                            fork_opts.packages = discover_packages(&fork_opts.packages, None);
                            let (kept, root_scene) =
                                entelechy_session::capsule::materialize_fork_overlay(
                                    &verified.sources,
                                    trust.world_hash,
                                    Some(&trust.title),
                                    fork_opts.store(),
                                )?;
                            fork_opts.scene = Some(root_scene);
                            let runtime = warm.runtime_with_limits(clamped);
                            let mut session = fork_opts.open_over_in(runtime, kept)?;
                            session.start_from_nothing_saved();
                            session.set_forked_from(Some(trust.world_hash));
                            session.restrict_reads()?;
                            let events = session.sync();
                            let mut rejections = Vec::new();
                            for event in &events {
                                match event {
                                    entelechy_session::Event::SceneRejected(err) => {
                                        rejections.push(err.to_string());
                                    }
                                    entelechy_session::Event::Rejected { path, error } => {
                                        rejections.push(format!("{}: {error}", path.display()));
                                    }
                                    _ => {}
                                }
                            }
                            if !rejections.is_empty() {
                                return Err(rejections.join("; "));
                            }
                            if session.graph().is_none() {
                                return Err("forked capsule scene did not load".to_owned());
                            }
                            Ok(session)
                        })();
                        match fork_attempt {
                            Ok(s) => {
                                forked_overlay = true;
                                forked_session = Some(s);
                            }
                            Err(why)
                                if effective_fork_mode
                                    == entelechy_session::capsule::CapsuleForkMode::RequireFork =>
                            {
                                return Err(why);
                            }
                            Err(why) => {
                                warnings.push(format!(
                                    "opened compiled zero-trust bundle (read-only) because live source fork failed: {why}"
                                ));
                            }
                        }
                    }

                    let mut session = if let Some(s) = forked_session {
                        s
                    } else {
                        let runtime = warm.runtime_with_limits(clamped);
                        let (session, said) = Session::open_capsule_on(runtime, verified, false)?;
                        for line in said {
                            eprintln!("{line}");
                        }
                        session
                    };

                    let mode_tag = if forked_overlay {
                        "live CoW fork"
                    } else {
                        "read-only bundle"
                    };
                    let trust_summary = format!(
                        "verified PQ capsule `{}` {} ({mode_tag}) · ent://{}",
                        trust.title,
                        trust.badge_label(),
                        trust.world_hash_short()
                    );
                    eprintln!("{trust_summary}");
                    for warning in &warnings {
                        eprintln!("warning: {warning}");
                    }
                    if aborted_worker.load(Ordering::Acquire) {
                        return Err("aborted".into());
                    }
                    let mut initial_size = None;
                    let mut play = Play::new(clock);
                    fusing_worker.store(true, Ordering::Release);
                    let warm_ctx = play.context(warm_view);
                    let _ = session.set_overlap(true);
                    if let Ok(report) = session.evaluate(&warm_ctx)
                        && let Ok(size) = session.runtime().host().image_size(report.output)
                    {
                        initial_size = Some(size);
                    }
                    let _ = session.set_overlap(false);
                    session.reset_state();
                    session.set_background(true);
                    if serve {
                        play.set_always_clocked(&mut session, true);
                    }
                    if keep_hud {
                        play.set_hud(&mut session, true);
                    }
                    play.say(trust_summary);
                    Ok(LoadedScene {
                        session,
                        play,
                        from_cli,
                        initial_size,
                        label,
                        capsule_opened: Some(OpenedCapsuleInfo {
                            trust,
                            forked_overlay,
                            warnings,
                        }),
                    })
                })();
                if !aborted_worker.load(Ordering::Acquire) {
                    let _ = sender.send(result);
                }
            })
            .map_err(|e| format!("cannot start capsule loader thread: {e}"))?;
        Ok(PendingLoad {
            title,
            progress,
            fusing,
            go,
            aborted,
            receiver,
        })
    }

    fn spawn_load(
        &self,
        target: Target,
        extra_scenes: Vec<PathBuf>,
        from_cli: bool,
        keep_hud: bool,
        warm_view: View,
        label: Option<PathBuf>,
    ) -> Result<PendingLoad, String> {
        let title = if extra_scenes.is_empty() {
            target.display_title().unwrap_or_else(|| "scene".to_owned())
        } else {
            format!("Multiverse ({} worlds)", extra_scenes.len() + 1)
        };
        if let Target::Capsule { spec, fork_mode } = target {
            return self.spawn_capsule_load(
                CapsuleLoadTarget { spec, fork_mode },
                title,
                from_cli,
                keep_hud,
                warm_view,
                label,
            );
        }
        let (mut session, replay_to_run) = self.prepare_session(target, from_cli)?;
        let serve = self.serve;
        let progress = session.progress();
        let fusing = Arc::new(AtomicBool::new(false));
        let fusing_worker = Arc::clone(&fusing);
        let go = Arc::new(AtomicBool::new(false));
        let go_worker = Arc::clone(&go);
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_worker = Arc::clone(&aborted);
        let (sender, receiver) = channel();
        std::thread::Builder::new()
            .name("entelechy-load".into())
            .spawn(move || {
                let waited = Instant::now();
                while !go_worker.load(Ordering::Acquire)
                    && waited.elapsed() < Duration::from_millis(500)
                {
                    std::thread::sleep(Duration::from_millis(4));
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                let events = {
                    let _watch = entelechy_session::watch::watch(session.progress());
                    session.sync()
                };
                for event in events {
                    eprintln!("{event}");
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }

                // Spawn any additional CLI scenes into parallel universe branches
                // sharing this warm Host/GPU backend and stage them together.
                if !extra_scenes.is_empty() && session.why_no_scene().is_none() {
                    let mut used_names = vec!["main".to_owned()];
                    for extra in &extra_scenes {
                        if aborted_worker.load(Ordering::Acquire) {
                            return;
                        }
                        let name = branch_name_for_scene(extra, &used_names);
                        used_names.push(name.clone());
                        if let Err(err) =
                            session.universe_spawn(entelechy_session::UniverseSpawnRequest {
                                name: name.clone(),
                                scene: Some(extra.clone()),
                                dir: None,
                                text: None,
                                documents: Vec::new(),
                                overlay: false,
                                checkout: false,
                                stage: true,
                                label: Some(format!("cli {}", extra.display())),
                            })
                        {
                            eprintln!(
                                "multiverse spawn `{name}` ({}) failed: {err}",
                                extra.display()
                            );
                        }
                    }
                }

                // Pre-warm fused pointwise GPU pipelines and device input uploads
                // while the loading card is still shown, so swapping to the scene
                // never stalls on a blank screen when individual Kernels were
                // already cached in `Warm`.
                let mut initial_size = None;
                let mut play = Play::new(clock);
                if replay_to_run.is_none() && session.why_no_scene().is_none() {
                    fusing_worker.store(true, Ordering::Release);
                    let warm_ctx = play.context(warm_view);
                    let _ = session.set_overlap(true);
                    if let Ok(report) = session.evaluate(&warm_ctx)
                        && let Ok(size) = session.runtime().host().image_size(report.output)
                    {
                        initial_size = Some(size);
                    }
                    let _ = session.set_overlap(false);
                    session.reset_state();
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                session.set_background(true);
                if serve {
                    play.set_always_clocked(&mut session, true);
                }
                if keep_hud {
                    play.set_hud(&mut session, true);
                }
                if let Some(replay) = &replay_to_run {
                    play.replay(replay, &mut session);
                }
                let _ = sender.send(Ok(LoadedScene {
                    session,
                    play,
                    from_cli,
                    initial_size,
                    label,
                    capsule_opened: None,
                }));
            })
            .map_err(|e| format!("cannot start loader thread: {e}"))?;
        Ok(PendingLoad {
            title,
            progress,
            fusing,
            go,
            aborted,
            receiver,
        })
    }
}

struct PendingOpen {
    id: Json,
    requested: String,
    from: String,
    started_at: Instant,
    title: String,
    kind: &'static str,
    reply: entelechy_protocol::Reply,
}

struct ProtocolTap {
    op: String,
    from: String,
    detail: String,
    req_preview: String,
    touched_params: Vec<String>,
    universe: Option<String>,
    silent_if_ok: bool,
    started_at: Instant,
    original_reply: entelechy_protocol::Reply,
    rx: Receiver<String>,
}

struct ProtocolRequestSummary {
    op: String,
    detail: String,
    req_preview: String,
    touched_params: Vec<String>,
    universe: Option<String>,
}

struct PendingAttentionWatch {
    incoming: entelechy_protocol::Incoming,
    since: u64,
    since_visual: Option<u64>,
    agent: Option<String>,
    deadline: Instant,
}

/// Optional local resident AI worker hosted by `entelechy-player --agent <cmd>`.
/// Strictly opt-in via explicit CLI flag or `ENTELECHY_AGENT_CMD` — never
/// triggered by `.esn` scenes or `.entc` capsules.
struct AgentSupervisor {
    cmd: String,
    listen_addr: String,
    session_id: String,
    child: Option<std::process::Child>,
    last_exit: Option<String>,
}

impl AgentSupervisor {
    fn start(cmd: String, listen_addr: String) -> Result<Self, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let session_id = format!("player-{}-{now_ms}", std::process::id());
        let mut sup = Self {
            cmd,
            listen_addr,
            session_id,
            child: None,
            last_exit: None,
        };
        sup.spawn()?;
        Ok(sup)
    }

    fn spawn(&mut self) -> Result<u32, String> {
        self.stop();
        #[cfg(target_os = "windows")]
        let mut command = {
            let mut c = std::process::Command::new("cmd");
            c.arg("/C").arg(&self.cmd);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut command = {
            let mut c = std::process::Command::new("sh");
            c.arg("-c").arg(&self.cmd);
            c
        };
        command
            .env("ENTELECHY_LISTEN", &self.listen_addr)
            .env("ENTELECHY_AGENT_SESSION", &self.session_id)
            .stdin(std::process::Stdio::null());
        let child = command
            .spawn()
            .map_err(|e| format!("failed to launch resident --agent `{}`: {e}", self.cmd))?;
        let pid = child.id();
        self.child = Some(child);
        self.last_exit = None;
        Ok(pid)
    }

    fn poll(&mut self) -> bool {
        if let Some(child) = &mut self.child {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.last_exit = Some(format!("exited ({status})"));
                    self.child = None;
                    return false;
                }
                Ok(None) => return true,
                Err(err) => {
                    self.last_exit = Some(format!("wait error: {err}"));
                    self.child = None;
                    return false;
                }
            }
        }
        false
    }

    fn status_line(&mut self) -> String {
        if self.poll()
            && let Some(child) = &self.child
        {
            return format!(
                "agent running (pid {}) · {} · {}",
                child.id(),
                self.listen_addr,
                truncate_chars(&self.cmd, 48)
            );
        }
        let why = self.last_exit.as_deref().unwrap_or("stopped");
        format!(
            "agent {why} · {} · run `:agent restart`",
            truncate_chars(&self.cmd, 48)
        )
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(target_os = "windows")]
            {
                // Terminate the entire `cmd -> node -> cli` process tree so
                // `:agent restart` / `:agent stop` / window close never leave
                // orphan resident workers attached to the same port.
                let pid = child.id().to_string();
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &pid, "/T", "/F"])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            self.last_exit = Some("stopped".to_owned());
        }
    }
}

impl Drop for AgentSupervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

struct DevHooks {
    stage: StageEnv,
    empty_stage: bool,
    loading: Option<PendingLoad>,
    pending_open: Option<PendingOpen>,
    requests: Option<Receiver<entelechy_protocol::Incoming>>,
    requests_tx: Option<std::sync::mpsc::Sender<entelechy_protocol::Incoming>>,
    stdio_serving: bool,
    origins: Vec<String>,
    protocol_taps: Vec<ProtocolTap>,
    pending_watches: Vec<PendingAttentionWatch>,
    client_agents: std::collections::HashMap<String, String>,
    agent_supervisor: Option<AgentSupervisor>,
    deferred: VecDeque<entelechy_protocol::Incoming>,
    answers: entelechy_protocol::Answers,
    folder: Vec<String>,
    folder_allow: Vec<String>,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push_str("...");
    out
}

fn short_doc_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(rest) = trimmed.strip_prefix("ent://") {
        let short: String = rest.chars().take(10).collect();
        return if rest.chars().count() > 10 {
            format!("ent://{short}..")
        } else {
            format!("ent://{short}")
        };
    }
    let normalized = trimmed.replace('\\', "/");
    let parts: Vec<&str> = normalized.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() >= 2 {
        let parent = parts[parts.len() - 2];
        let leaf = parts[parts.len() - 1];
        if matches!(
            parent,
            "kernels" | "graphs" | "shaders" | "assets" | "tests" | "packages"
        ) {
            return format!("{parent}/{leaf}");
        }
        if leaf == "scene.esn" {
            let clean_parent = parent
                .split_once('-')
                .filter(|(pid, rest)| {
                    !pid.is_empty() && pid.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty()
                })
                .map(|(_, rest)| rest)
                .unwrap_or(parent);
            return format!("{clean_parent}/{leaf}");
        }
    }
    parts.last().copied().unwrap_or(trimmed).to_owned()
}

fn compact_json_val(v: &Json) -> String {
    match v {
        Json::Null => "null".to_owned(),
        Json::Bool(b) => b.to_string(),
        Json::Number(n) => {
            if let Some(f) = n.as_f64() {
                if n.is_i64() || n.is_u64() {
                    n.to_string()
                } else {
                    let s = format!("{f:.3}");
                    s.trim_end_matches('0').trim_end_matches('.').to_owned()
                }
            } else {
                n.to_string()
            }
        }
        Json::String(s) => {
            if s.len() > 96 {
                let lines = s.lines().count();
                if lines > 1 {
                    format!("<{lines}L>")
                } else {
                    format!("<{}B>", s.len())
                }
            } else if s.contains('\n') {
                format!("\"{}\"", truncate_chars(s.lines().next().unwrap_or(""), 28))
            } else {
                format!("\"{}\"", truncate_chars(s, 28))
            }
        }
        Json::Array(arr) => {
            if arr.len() <= 4
                && arr
                    .iter()
                    .all(|x| matches!(x, Json::Number(_) | Json::Bool(_) | Json::Null))
            {
                let items: Vec<String> = arr.iter().map(compact_json_val).collect();
                format!("[{}]", items.join(","))
            } else {
                format!("[{}]", arr.len())
            }
        }
        Json::Object(obj) => format!("{{{} keys}}", obj.len()),
    }
}

fn extract_kernel_ids(src: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let rest = trimmed
            .strip_prefix("kernel ")
            .or_else(|| trimmed.strip_prefix("pub kernel "));
        if let Some(rest) = rest {
            let id: String = rest
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && *c != '(' && *c != '{' && *c != ':')
                .collect();
            if !id.is_empty() && !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn extract_code_preview(src: &str, max_lines: usize) -> Vec<String> {
    if max_lines == 0 {
        return Vec::new();
    }
    let mut structural = Vec::new();
    let mut fallback = Vec::new();
    for raw in src.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if fallback.len() < max_lines {
            fallback.push(format!("> {}", truncate_chars(trimmed, 72)));
        }
        if structural.len() < max_lines
            && [
                "kernel ", "fn ", "param ", "node ", "output ", "to ", "struct ", "use ",
            ]
            .iter()
            .any(|prefix| trimmed.starts_with(prefix))
        {
            structural.push(format!("> {}", truncate_chars(trimmed, 72)));
        }
    }
    if !structural.is_empty() {
        structural
    } else {
        fallback
    }
}

fn summarize_edits(edits: &[Json]) -> (String, Vec<String>) {
    let mut labels = Vec::new();
    let mut preview = Vec::new();
    for edit in edits {
        let Some(obj) = edit.as_object() else {
            continue;
        };
        let label = if let Some(t) = obj.get("target").and_then(Json::as_str) {
            t.to_owned()
        } else if let Some(name) = obj.get("kernel").and_then(Json::as_str) {
            format!("kernel {name}")
        } else if let Some(name) = obj.get("fn").and_then(Json::as_str) {
            format!("fn {name}")
        } else if let Some(name) = obj.get("node").and_then(Json::as_str) {
            format!("node {name}")
        } else if let Some(name) = obj.get("param").and_then(Json::as_str) {
            format!("param {name}")
        } else if let Some(name) = obj.get("name").and_then(Json::as_str) {
            let kind = obj.get("kind").and_then(Json::as_str).unwrap_or("edit");
            format!("{kind} {name}")
        } else if let Some(op) = obj
            .get("op")
            .or_else(|| obj.get("action"))
            .and_then(Json::as_str)
        {
            op.to_owned()
        } else {
            "patch".to_owned()
        };
        let body = obj
            .get("text")
            .or_else(|| obj.get("replace"))
            .or_else(|| obj.get("with"))
            .or_else(|| obj.get("source"))
            .and_then(Json::as_str);
        if preview.len() < 4 {
            match body {
                Some(src) => {
                    let lines = src.lines().count();
                    let first = src
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty() && !l.starts_with("//"))
                        .unwrap_or("");
                    if first.is_empty() {
                        preview.push(format!("edit {label} ({lines}L)"));
                    } else {
                        preview.push(format!(
                            "edit {label} ({lines}L): {}",
                            truncate_chars(first, 56)
                        ));
                    }
                }
                None => preview.push(format!("edit {label}")),
            }
        }
        labels.push(label);
    }
    let compact = if labels.len() > 2 {
        format!("{}, {} +{}", labels[0], labels[1], labels.len() - 2)
    } else {
        labels.join(", ")
    };
    (compact, preview)
}

fn summarize_protocol_request_json(req: &Json) -> ProtocolRequestSummary {
    let op = req
        .get("op")
        .and_then(Json::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let mut touched = Vec::new();
    let mut preview_lines: Vec<String> = Vec::new();

    let detail = match op.as_str() {
        "param" => {
            if let Some(name) = req.get("name").and_then(Json::as_str) {
                touched.push(name.to_owned());
                match req.get("value") {
                    Some(v) => format!("{name}={}", compact_json_val(v)),
                    None => name.to_owned(),
                }
            } else if let Some(obj) = req
                .get("values")
                .or_else(|| req.get("params"))
                .and_then(Json::as_object)
            {
                let mut pairs = Vec::new();
                for (k, v) in obj {
                    touched.push(k.clone());
                    pairs.push(format!("{k}={}", compact_json_val(v)));
                }
                if pairs.len() > 2 {
                    preview_lines.push(format!("params: {}", pairs.join(", ")));
                    format!("{}, {} +{}", pairs[0], pairs[1], pairs.len() - 2)
                } else {
                    pairs.join(", ")
                }
            } else {
                String::new()
            }
        }
        "publish" => {
            if let Some(src) = req.get("source").and_then(Json::as_str) {
                let ids = extract_kernel_ids(src);
                let lines = src.lines().count();
                preview_lines.extend(extract_code_preview(src, 4));
                if ids.is_empty() {
                    format!("({lines}L)")
                } else if ids.len() <= 2 {
                    format!("{} ({lines}L)", ids.join(", "))
                } else {
                    format!("{} +{} ({lines}L)", ids[0], ids.len() - 1)
                }
            } else if let Some(sources) = req.get("sources").and_then(Json::as_array) {
                let mut all_ids = Vec::new();
                let mut total_lines = 0usize;
                for item in sources {
                    if let Some(src) = item
                        .as_str()
                        .or_else(|| item.get("source").and_then(Json::as_str))
                    {
                        total_lines += src.lines().count();
                        all_ids.extend(extract_kernel_ids(src));
                        if preview_lines.len() < 4 {
                            let rem = 4 - preview_lines.len();
                            preview_lines.extend(extract_code_preview(src, rem.min(2)));
                        }
                    }
                }
                if all_ids.is_empty() {
                    format!("{} sources ({total_lines}L)", sources.len())
                } else if all_ids.len() <= 2 {
                    format!("{} ({total_lines}L)", all_ids.join(", "))
                } else {
                    format!(
                        "{}, {} +{} ({total_lines}L)",
                        all_ids[0],
                        all_ids[1],
                        all_ids.len() - 2
                    )
                }
            } else {
                req.get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_default()
            }
        }
        "compose" => {
            let is_draft = matches!(req.get("draft"), Some(Json::Bool(true) | Json::String(_)));
            let draft_prefix = if is_draft { "draft " } else { "" };
            if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut names = Vec::new();
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                for doc in docs {
                    let path = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "doc".to_owned());
                    names.push(path.clone());
                    if let Some(text) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{path} ({}L)", text.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(text, rem.min(2)));
                        }
                    } else if let Some(edits) = doc.get("edits").and_then(Json::as_array) {
                        let (lbl, ep) = summarize_edits(edits);
                        doc_sizes.push(format!("{path} [{lbl}]"));
                        for line in ep {
                            if snippets.len() < 4 {
                                snippets.push(line);
                            }
                        }
                    } else {
                        doc_sizes.push(path);
                    }
                }
                if !doc_sizes.is_empty() {
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
                let short_list = if names.len() > 2 {
                    format!("{}, {} +{}", names[0], names[1], names.len() - 2)
                } else {
                    names.join(", ")
                };
                format!("{draft_prefix}{short_list}")
            } else {
                let target = req
                    .get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned());
                if let Some(edits) = req.get("edits").and_then(Json::as_array) {
                    let (lbl, ep) = summarize_edits(edits);
                    preview_lines.extend(ep);
                    if lbl.is_empty() {
                        format!("{draft_prefix}{target}")
                    } else {
                        format!("{draft_prefix}{target} [{lbl}]")
                    }
                } else if let Some(text) = req.get("text").and_then(Json::as_str) {
                    let lines = text.lines().count();
                    preview_lines.extend(extract_code_preview(text, 4));
                    format!("{draft_prefix}{target} ({lines}L)")
                } else if matches!(req.get("draft"), Some(Json::Null | Json::Bool(false))) {
                    "clear draft".to_owned()
                } else {
                    format!("{draft_prefix}{target}")
                }
            }
        }
        "trial" => {
            let is_commit = req.get("commit").and_then(Json::as_bool) == Some(true);
            let mode_prefix = if is_commit { "commit " } else { "shadow " };
            if let Some(params) = req.get("params").and_then(Json::as_object)
                && !params.is_empty()
            {
                let mut pairs = Vec::new();
                for (k, v) in params {
                    touched.push(k.clone());
                    pairs.push(format!("{k}={}", compact_json_val(v)));
                }
                preview_lines.push(format!("params: {}", pairs.join(", ")));
            }
            if let Some(branches) = req.get("branches").and_then(Json::as_array) {
                let names: Vec<&str> = branches
                    .iter()
                    .filter_map(|b| b.get("name").and_then(Json::as_str))
                    .take(3)
                    .collect();
                if names.is_empty() {
                    format!("{mode_prefix}{} branches", branches.len())
                } else {
                    format!("{mode_prefix}{} ({})", branches.len(), names.join(", "))
                }
            } else if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut names = Vec::new();
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                for doc in docs {
                    let path = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "scene.esn".to_owned());
                    names.push(path.clone());
                    if let Some(text) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{path} ({}L)", text.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(text, rem.min(2)));
                        }
                    } else if let Some(edits) = doc.get("edits").and_then(Json::as_array) {
                        let (lbl, ep) = summarize_edits(edits);
                        doc_sizes.push(format!("{path} [{lbl}]"));
                        for line in ep {
                            if snippets.len() < 4 {
                                snippets.push(line);
                            }
                        }
                    } else {
                        doc_sizes.push(path);
                    }
                }
                if !doc_sizes.is_empty() {
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
                let short_list = if names.len() > 2 {
                    format!("{}, {} +{}", names[0], names[1], names.len() - 2)
                } else {
                    names.join(", ")
                };
                format!("{mode_prefix}{short_list}")
            } else {
                let target = req
                    .get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned());
                if let Some(edits) = req.get("edits").and_then(Json::as_array) {
                    let (lbl, ep) = summarize_edits(edits);
                    preview_lines.extend(ep);
                    if lbl.is_empty() {
                        format!("{mode_prefix}{target}")
                    } else {
                        format!("{mode_prefix}{target} [{lbl}]")
                    }
                } else if let Some(text) = req.get("text").and_then(Json::as_str) {
                    let lines = text.lines().count();
                    preview_lines.extend(extract_code_preview(text, 4));
                    format!("{mode_prefix}{target} ({lines}L)")
                } else {
                    format!("{mode_prefix}{target}")
                }
            }
        }
        "universe" => {
            let action = req.get("action").and_then(Json::as_str).unwrap_or("");
            let name = req
                .get("name")
                .or_else(|| req.get("target"))
                .or_else(|| req.get("branch"))
                .and_then(Json::as_str);
            let mut parts = Vec::new();
            if !action.is_empty() {
                parts.push(action.to_owned());
            }
            if let Some(n) = name {
                parts.push(n.to_owned());
            } else if action == "diff"
                && let (Some(a), Some(b)) = (
                    req.get("a").and_then(Json::as_str),
                    req.get("b").and_then(Json::as_str),
                )
            {
                parts.push(format!("{a}..{b}"));
            } else if action == "step"
                && let Some(steps) = req.get("steps").and_then(Json::as_u64)
            {
                parts.push(format!("{steps}"));
            } else if action == "stage"
                && let Some(mode) = req
                    .get("mode")
                    .or_else(|| req.get("layout"))
                    .and_then(Json::as_str)
            {
                parts.push(mode.to_owned());
            }

            if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                if let Some(scene_txt) = req.get("text").and_then(Json::as_str) {
                    doc_sizes.push(format!("scene.esn ({}L)", scene_txt.lines().count()));
                    snippets.extend(extract_code_preview(scene_txt, 2));
                }
                for doc in docs {
                    let p = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "doc".to_owned());
                    if let Some(t) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{p} ({}L)", t.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(t, rem.min(2)));
                        }
                    }
                }
                if !doc_sizes.is_empty() {
                    parts.push(format!("({} docs)", doc_sizes.len()));
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
            } else if let Some(scene_txt) = req.get("text").and_then(Json::as_str) {
                parts.push(format!("({}L)", scene_txt.lines().count()));
                preview_lines.extend(extract_code_preview(scene_txt, 4));
            } else if let Some(scene_path) = req.get("scene").and_then(Json::as_str) {
                parts.push(short_doc_path(scene_path));
            }
            if let Some(params) = req.get("params").and_then(Json::as_object)
                && !params.is_empty()
            {
                let pairs: Vec<String> = params
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}={}", compact_json_val(v)))
                    .collect();
                preview_lines.push(format!("params: {}", pairs.join(", ")));
            }
            parts.join(" ")
        }
        "attention" => {
            let mut parts = Vec::new();
            let who = req
                .get("agent")
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(reply) = req
                .get("reply")
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let target = req
                    .get("intent_id")
                    .and_then(Json::as_u64)
                    .map(|id| format!(" #{id}"))
                    .unwrap_or_default();
                let by = who.map(|w| format!(" (@{w})")).unwrap_or_default();
                parts.push(format!("reply{target}{by}"));
                preview_lines.push(format!("reply: {}", truncate_chars(reply, 96)));
            } else if let Some(status) = req.get("intent_status").and_then(Json::as_str) {
                let target = req
                    .get("intent_id")
                    .and_then(Json::as_u64)
                    .map(|id| format!(" #{id}"))
                    .unwrap_or_default();
                let by = who.map(|w| format!(" (@{w})")).unwrap_or_default();
                parts.push(format!("{status}{target}{by}"));
            }
            if let Some(mark) = req.get("mark") {
                if mark.is_null() || mark.as_bool() == Some(false) {
                    parts.push("clear mark".to_owned());
                } else if let Some(label) = mark.get("label").and_then(Json::as_str) {
                    parts.push(format!("mark \"{}\"", truncate_chars(label, 20)));
                    if let Some(uv) = mark.get("uv").and_then(Json::as_array)
                        && uv.len() == 2
                    {
                        preview_lines.push(format!(
                            "mark: \"{label}\" @ uv({},{})",
                            compact_json_val(&uv[0]),
                            compact_json_val(&uv[1])
                        ));
                    }
                } else {
                    parts.push("mark".to_owned());
                }
            }
            if req.get("probe").is_some_and(|p| p != &Json::Bool(false)) {
                if let Some(uv) = req.get("uv").and_then(Json::as_array)
                    && uv.len() == 2
                {
                    parts.push(format!(
                        "probe {},{}",
                        compact_json_val(&uv[0]),
                        compact_json_val(&uv[1])
                    ));
                } else {
                    parts.push("probe".to_owned());
                }
            }
            if req.get("crop").is_some_and(|c| c != &Json::Bool(false)) {
                parts.push("crop".to_owned());
            }
            if req.get("clear_strokes").and_then(Json::as_bool) == Some(true) {
                parts.push("clear strokes".to_owned());
            }
            if let Some(inc) = req.get("include_frame")
                && (inc.as_bool() == Some(true) || inc.as_str().is_some())
            {
                parts.push("frame".to_owned());
            }
            if parts.is_empty() {
                if let Some(w) = req.get("watch_ms").and_then(Json::as_u64)
                    && w > 0
                {
                    format!("watch {w}ms")
                } else {
                    "peek".to_owned()
                }
            } else {
                parts.join(" · ")
            }
        }
        "open" => req
            .get("scene")
            .or_else(|| req.get("organ"))
            .and_then(Json::as_str)
            .map(short_doc_path)
            .unwrap_or_default(),
        "evaluate" => {
            let mut parts = Vec::new();
            if let Some(steps) = req.get("steps").and_then(Json::as_u64) {
                parts.push(format!("steps={steps}"));
            }
            if let Some(t) = req.get("t").and_then(Json::as_f64) {
                parts.push(format!("t={t:.2}s"));
            }
            if req.get("measure").and_then(Json::as_bool) == Some(true) {
                parts.push("measure".to_owned());
            }
            if let Some(u) = req.get("universe").and_then(Json::as_str) {
                parts.push(format!("@{u}"));
            }
            parts.join(" ")
        }
        "capsule" => {
            let action = req.get("action").and_then(Json::as_str).unwrap_or("");
            let target = req
                .get("out")
                .or_else(|| req.get("path"))
                .or_else(|| req.get("target"))
                .and_then(Json::as_str)
                .map(short_doc_path)
                .unwrap_or_default();
            if target.is_empty() {
                action.to_owned()
            } else {
                format!("{action} {target}")
            }
        }
        "document" => {
            if req.get("all").and_then(Json::as_bool) == Some(true) {
                "all".to_owned()
            } else if req.get("list").and_then(Json::as_bool) == Some(true) {
                "list".to_owned()
            } else {
                req.get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned())
            }
        }
        "help" => req
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("reference")
            .to_owned(),
        "kernel" | "retire" | "prepare" | "prove" => req
            .get("id")
            .or_else(|| req.get("kernel"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "read" | "write" | "trace" | "pin" | "unpin" | "reset" => {
            let node = req.get("node").and_then(Json::as_str).unwrap_or("");
            let port = req.get("port").and_then(Json::as_str);
            match (node, port) {
                ("", _) => String::new(),
                (n, Some(p)) if !p.is_empty() && p != "result" => format!("{n}.{p}"),
                (n, _) => n.to_owned(),
            }
        }
        "pause" => {
            if let Some(p) = req.get("paused").and_then(Json::as_bool) {
                if p { "pause" } else { "resume" }.to_owned()
            } else if let Some(s) = req.get("step").and_then(Json::as_i64) {
                format!("step {s:+}")
            } else {
                String::new()
            }
        }
        "catalog" => req
            .get("query")
            .or_else(|| req.get("package"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "save" | "export" | "import" | "replay" | "verify" => req
            .get("out")
            .or_else(|| req.get("dir"))
            .or_else(|| req.get("path"))
            .or_else(|| req.get("target"))
            .and_then(Json::as_str)
            .map(short_doc_path)
            .unwrap_or_default(),
        _ => String::new(),
    };

    let universe = req
        .get("universe")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .map(str::to_owned);

    ProtocolRequestSummary {
        op,
        detail,
        req_preview: preview_lines.join("\n"),
        touched_params: touched,
        universe,
    }
}

fn summarize_protocol_request(incoming: &entelechy_protocol::Incoming) -> ProtocolRequestSummary {
    let Ok((_, req)) = incoming.parsed.as_ref() else {
        return ProtocolRequestSummary {
            op: "invalid".to_owned(),
            detail: "malformed json".to_owned(),
            req_preview: String::new(),
            touched_params: Vec::new(),
            universe: None,
        };
    };
    summarize_protocol_request_json(req)
}

fn extract_published_from_events(obj: &serde_json::Map<String, Json>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(events) = obj.get("events").and_then(Json::as_array) else {
        return out;
    };
    for ev in events {
        let Some(kind) = ev.get("kind").and_then(Json::as_str) else {
            continue;
        };
        if kind == "published"
            && let Some(id) = ev
                .get("id")
                .or_else(|| ev.get("kernel"))
                .and_then(Json::as_str)
        {
            if let Some(generation) = ev.get("generation").and_then(Json::as_u64) {
                out.push(format!("{id} g{generation}"));
            } else {
                out.push(id.to_owned());
            }
        }
    }
    out
}

fn extract_loaded_from_events(obj: &serde_json::Map<String, Json>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(events) = obj.get("events").and_then(Json::as_array) else {
        return out;
    };
    for ev in events {
        let Some(kind) = ev.get("kind").and_then(Json::as_str) else {
            continue;
        };
        if kind == "loaded" {
            let name = ev.get("name").and_then(Json::as_str).unwrap_or("input");
            let path = ev
                .get("path")
                .and_then(Json::as_str)
                .map(short_doc_path)
                .unwrap_or_default();
            let detail = ev.get("detail").and_then(Json::as_str).unwrap_or("");
            let entry = match (path.is_empty(), detail.is_empty()) {
                (false, false) => format!("{name} <- {path} ({detail})"),
                (false, true) => format!("{name} <- {path}"),
                (true, false) => format!("{name} ({detail})"),
                (true, true) => name.to_owned(),
            };
            out.push(entry);
        }
    }
    out
}

fn format_generic_object(obj: &serde_json::Map<String, Json>) -> String {
    let mut parts = Vec::new();
    for (k, v) in obj {
        if matches!(
            k.as_str(),
            "png_base64" | "image_base64" | "bytes_base64" | "data_base64"
        ) {
            if let Some(s) = v.as_str() {
                let kb = (s.len() * 3 / 4) / 1024;
                parts.push(format!("{k}=<{kb}KB>"));
            }
            continue;
        }
        if k == "events"
            && let Some(arr) = v.as_array()
            && arr.is_empty()
        {
            continue;
        }
        parts.push(format!("{k}={}", compact_json_val(v)));
        if parts.len() >= 5 {
            break;
        }
    }
    if parts.is_empty() {
        "ok".to_owned()
    } else {
        parts.join(" · ")
    }
}

fn summarize_protocol_envelope(op: &str, line: &str, req_preview: &str) -> (bool, String) {
    let Ok(val) = serde_json::from_str::<Json>(line) else {
        return (false, line.trim().to_owned());
    };
    if let Some(err) = val.get("error") {
        let mut lines = Vec::new();
        let msg = err
            .get("message")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string());
        if let Some(path) = err.get("path").and_then(Json::as_str) {
            let loc = match (
                err.get("line").and_then(Json::as_u64),
                err.get("column").and_then(Json::as_u64),
            ) {
                (Some(l), Some(c)) => format!("{}:{l}:{c}", short_doc_path(path)),
                (Some(l), None) => format!("{}:{l}", short_doc_path(path)),
                _ => short_doc_path(path),
            };
            lines.push(format!("{loc}: {msg}"));
        } else {
            lines.push(msg);
        }
        if let Some(hint) = err.get("hint").and_then(Json::as_str)
            && !hint.is_empty()
        {
            lines.push(format!("hint: {hint}"));
        }
        if !req_preview.is_empty() {
            lines.push(req_preview.to_owned());
        }
        return (false, lines.join("\n"));
    }
    let Some(ok) = val.get("ok") else {
        return (true, "ok".to_owned());
    };
    let mut lines: Vec<String> = Vec::new();
    if let Some(s) = ok.as_str() {
        lines.push(s.to_owned());
    } else if let Some(obj) = ok.as_object() {
        match op {
            "compose" => {
                if obj.get("draft_cleared").and_then(Json::as_bool) == Some(true) {
                    lines.push("draft cleared".to_owned());
                } else {
                    let written_docs: Vec<String> = obj
                        .get("documents")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|d| d.get("path").and_then(Json::as_str))
                                .map(short_doc_path)
                                .collect()
                        })
                        .unwrap_or_default();
                    let prefix = if obj.get("written").and_then(Json::as_bool) == Some(true) {
                        "written"
                    } else if obj.get("draft").is_some() {
                        "draft"
                    } else {
                        "composed"
                    };
                    if !written_docs.is_empty() {
                        lines.push(format!("{prefix}: {}", written_docs.join(", ")));
                    } else if let Some(path) = obj.get("path").and_then(Json::as_str) {
                        lines.push(format!("{prefix}: {}", short_doc_path(path)));
                    }
                    let published = extract_published_from_events(obj);
                    if !published.is_empty() {
                        lines.push(format!("published: {}", published.join(", ")));
                    }
                    let loaded = extract_loaded_from_events(obj);
                    if !loaded.is_empty() {
                        lines.push(format!("loaded: {}", loaded.join(", ")));
                    }
                    if obj.get("reset").and_then(Json::as_bool) == Some(true) {
                        lines.push("state reset".to_owned());
                    }
                }
            }
            "trial" => {
                let passed = obj.get("passed").and_then(Json::as_bool).unwrap_or(false);
                let committed = obj
                    .get("committed")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let frame_ms = obj.get("frame_ms").and_then(Json::as_f64);
                let written_docs: Vec<String> = obj
                    .get("documents")
                    .and_then(Json::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|d| d.get("path").and_then(Json::as_str))
                            .map(short_doc_path)
                            .collect()
                    })
                    .unwrap_or_default();
                let published = extract_published_from_events(obj);
                let loaded = extract_loaded_from_events(obj);
                if passed {
                    let mut parts = vec![if committed {
                        "written: promoted".to_owned()
                    } else {
                        "verified (shadow)".to_owned()
                    }];
                    if let Some(ms) = frame_ms {
                        parts.push(format!("{ms:.2}ms"));
                    }
                    if !written_docs.is_empty() {
                        parts.push(written_docs.join(", "));
                    }
                    lines.push(parts.join(" · "));
                    if !published.is_empty() {
                        lines.push(format!("published: {}", published.join(", ")));
                    }
                    if !loaded.is_empty() {
                        lines.push(format!("loaded: {}", loaded.join(", ")));
                    }
                } else {
                    let failed_gates: Vec<&str> = obj
                        .get("gates")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter(|g| g.get("passed").and_then(Json::as_bool) == Some(false))
                                .filter_map(|g| g.get("name").and_then(Json::as_str))
                                .collect()
                        })
                        .unwrap_or_default();
                    let gate_tag = if failed_gates.is_empty() {
                        "gate failed".to_owned()
                    } else {
                        format!("gate failed [{}]", failed_gates.join(", "))
                    };
                    if let Some(fault) = obj.get("fault").and_then(Json::as_object) {
                        let msg = fault
                            .get("message")
                            .and_then(Json::as_str)
                            .unwrap_or("fault");
                        let loc = fault.get("path").and_then(Json::as_str).map(|p| {
                            match fault.get("line").and_then(Json::as_u64) {
                                Some(l) => format!("{}:{l}", short_doc_path(p)),
                                None => short_doc_path(p),
                            }
                        });
                        if let Some(loc) = loc {
                            lines.push(format!("{gate_tag}: {loc}: {msg}"));
                        } else {
                            lines.push(format!("{gate_tag}: {msg}"));
                        }
                    } else {
                        lines.push(gate_tag);
                    }
                }
            }
            "help" => {
                if let Some(items) = obj.get("items").and_then(Json::as_array) {
                    let names: Vec<&str> = items
                        .iter()
                        .filter_map(|it| it.get("name").and_then(Json::as_str))
                        .take(4)
                        .collect();
                    if names.is_empty() {
                        lines.push(format!("{} help item(s)", items.len()));
                    } else {
                        lines.push(format!("help: {}", names.join(", ")));
                    }
                } else if obj.get("guide").is_some() {
                    lines.push("help: quickstart".to_owned());
                } else {
                    lines.push("help reference".to_owned());
                }
            }
            "publish" => {
                if let Some(list) = obj.get("published").and_then(Json::as_array) {
                    let entries: Vec<String> = list
                        .iter()
                        .filter_map(|item| {
                            let id = item.get("id").and_then(Json::as_str)?;
                            let generation = item.get("generation").and_then(Json::as_u64);
                            Some(match generation {
                                Some(g) => format!("{id} g{g}"),
                                None => id.to_owned(),
                            })
                        })
                        .collect();
                    lines.push(format!(
                        "published ({}): {}",
                        entries.len(),
                        entries.join(", ")
                    ));
                } else if let Some(id) = obj.get("id").and_then(Json::as_str) {
                    let generation = obj.get("generation").and_then(Json::as_u64);
                    let lbl = match generation {
                        Some(g) => format!("{id} g{g}"),
                        None => id.to_owned(),
                    };
                    lines.push(format!("published: {lbl}"));
                }
                if let Some(kept) = obj.get("keeps").and_then(Json::as_array)
                    && !kept.is_empty()
                {
                    let names: Vec<&str> = kept.iter().filter_map(Json::as_str).collect();
                    if !names.is_empty() {
                        lines.push(format!("keeps state: {}", names.join(", ")));
                    }
                }
            }
            "param" => {
                if let Some(name) = obj.get("name").and_then(Json::as_str) {
                    let v = obj
                        .get("value")
                        .map(compact_json_val)
                        .unwrap_or_else(|| "?".to_owned());
                    lines.push(format!("set {name} = {v}"));
                } else if let Some(values) = obj.get("values").and_then(Json::as_object) {
                    let pairs: Vec<String> = values
                        .iter()
                        .map(|(k, v)| format!("{k}={}", compact_json_val(v)))
                        .collect();
                    lines.push(format!("set {}", pairs.join(", ")));
                }
                let published = extract_published_from_events(obj);
                if !published.is_empty() {
                    lines.push(format!("published: {}", published.join(", ")));
                }
            }
            "universe" => {
                let action = obj
                    .get("action")
                    .and_then(Json::as_str)
                    .unwrap_or("universe");
                let mut head_parts = vec![action.to_owned()];
                if let Some(branch) = obj
                    .get("branch")
                    .or_else(|| obj.get("target"))
                    .and_then(Json::as_str)
                {
                    head_parts.push(branch.to_owned());
                }
                if let Some(u) = obj.get("universe").and_then(Json::as_object) {
                    if let Some(id) = u.get("id").and_then(Json::as_str) {
                        head_parts.push(id.to_owned());
                    }
                    if let Some(h) = u.get("world_hash").and_then(Json::as_str) {
                        let short: String = h.chars().take(8).collect();
                        if !short.is_empty() {
                            head_parts.push(format!("#{short}"));
                        }
                    }
                }
                if obj.get("checked_out").and_then(Json::as_bool) == Some(true) {
                    head_parts.push("active".to_owned());
                }
                if obj.get("staged").and_then(Json::as_bool) == Some(true) {
                    head_parts.push("staged".to_owned());
                }
                if let Some(head) = obj.get("head").and_then(Json::as_object)
                    && let Some(b) = head.get("branch").and_then(Json::as_str)
                {
                    head_parts.push(format!("head={b}"));
                }
                if let Some(list) = obj.get("universes").and_then(Json::as_array) {
                    let branches: Vec<&str> = list
                        .iter()
                        .filter_map(|u| u.get("branch").and_then(Json::as_str))
                        .take(5)
                        .collect();
                    if !branches.is_empty() {
                        head_parts.push(format!("{} worlds ({})", list.len(), branches.join(", ")));
                    }
                }
                lines.push(head_parts.join(" · "));
            }
            "attention" => {
                let mut parts = Vec::new();
                if let Some(mark) = obj.get("mark").and_then(Json::as_object) {
                    let lbl = mark.get("label").and_then(Json::as_str).unwrap_or("");
                    if let Some(uv) = mark.get("uv").and_then(Json::as_array)
                        && uv.len() == 2
                    {
                        parts.push(format!(
                            "mark \"{}\" @ ({},{})",
                            truncate_chars(lbl, 24),
                            compact_json_val(&uv[0]),
                            compact_json_val(&uv[1])
                        ));
                    } else if !lbl.is_empty() {
                        parts.push(format!("mark \"{}\"", truncate_chars(lbl, 24)));
                    }
                }
                if let Some(probe) = obj.get("probe").and_then(Json::as_object) {
                    let hex = probe.get("hex").and_then(Json::as_str).unwrap_or("");
                    if let Some(px) = probe.get("pixel").and_then(Json::as_array)
                        && px.len() == 2
                    {
                        parts.push(format!(
                            "probe ({},{}) {hex}",
                            compact_json_val(&px[0]),
                            compact_json_val(&px[1])
                        ));
                    } else if !hex.is_empty() {
                        parts.push(format!("probe {hex}"));
                    }
                }
                if let Some(frame) = obj.get("frame").and_then(Json::as_object)
                    && let (Some(w), Some(h)) = (
                        frame.get("width").and_then(Json::as_u64),
                        frame.get("height").and_then(Json::as_u64),
                    )
                {
                    parts.push(format!("frame {w}x{h}"));
                }
                if let Some(cleared) = obj.get("strokes_cleared").and_then(Json::as_u64) {
                    parts.push(format!("cleared {cleared} strokes"));
                } else if let Some(strokes) = obj.get("strokes").and_then(Json::as_array)
                    && !strokes.is_empty()
                {
                    parts.push(format!("{} strokes", strokes.len()));
                }
                if let Some(u) = obj.get("universe").and_then(Json::as_str) {
                    parts.push(format!("@{u}"));
                }
                if parts.is_empty() {
                    let focused = obj.get("focused").and_then(Json::as_bool).unwrap_or(false);
                    parts.push(if focused {
                        "focused · no changes".to_owned()
                    } else {
                        "idle".to_owned()
                    });
                }
                lines.push(parts.join(" · "));
            }
            "status" => {
                let mut parts = Vec::new();
                if let Some(scene) = obj.get("scene").and_then(Json::as_str) {
                    parts.push(short_doc_path(scene));
                }
                if let Some(backend) = obj.get("backend").and_then(Json::as_str) {
                    parts.push(backend.to_owned());
                }
                if let Some(frame) = obj.get("frame").and_then(Json::as_u64) {
                    parts.push(format!("f{frame}"));
                }
                if let Some(nodes) = obj.get("nodes").and_then(Json::as_u64) {
                    parts.push(format!("{nodes}n"));
                }
                if let Some(kernels) = obj.get("kernels").and_then(Json::as_u64) {
                    parts.push(format!("{kernels}k"));
                }
                if let Some(h) = obj.get("world_hash").and_then(Json::as_str) {
                    let short: String = h.chars().take(8).collect();
                    if !short.is_empty() {
                        parts.push(format!("#{short}"));
                    }
                }
                if !parts.is_empty() {
                    lines.push(parts.join(" · "));
                }
            }
            "graph" => {
                let mut parts = Vec::new();
                if let Some(name) = obj.get("name").and_then(Json::as_str) {
                    parts.push(name.to_owned());
                }
                if let Some(nodes) = obj.get("nodes").and_then(Json::as_array) {
                    let ids: Vec<&str> = nodes
                        .iter()
                        .filter_map(|n| n.get("id").and_then(Json::as_str))
                        .take(5)
                        .collect();
                    parts.push(format!("{} nodes ({})", nodes.len(), ids.join(", ")));
                }
                if let Some(params) = obj.get("params").and_then(Json::as_array) {
                    parts.push(format!("{} params", params.len()));
                }
                if !parts.is_empty() {
                    lines.push(parts.join(" · "));
                }
            }
            "kernels" => {
                if let Some(list) = obj.get("kernels").and_then(Json::as_array) {
                    let ids: Vec<String> = list
                        .iter()
                        .filter_map(|k| {
                            let id = k.get("id").and_then(Json::as_str)?;
                            let generation = k.get("generation").and_then(Json::as_u64);
                            Some(match generation {
                                Some(g) => format!("{id} g{g}"),
                                None => id.to_owned(),
                            })
                        })
                        .take(5)
                        .collect();
                    lines.push(format!("{} kernels: {}", list.len(), ids.join(", ")));
                }
            }
            "pause" => {
                let paused = obj.get("paused").and_then(Json::as_bool).unwrap_or(false);
                if let Some(t) = obj.get("time").and_then(Json::as_f64) {
                    lines.push(format!("paused={paused} · t={t:.2}s"));
                } else {
                    lines.push(format!("paused={paused}"));
                }
            }
            "document" => {
                if let Some(docs) = obj.get("documents").and_then(Json::as_array) {
                    let names: Vec<String> = docs
                        .iter()
                        .filter_map(|d| d.get("path").and_then(Json::as_str))
                        .map(short_doc_path)
                        .take(5)
                        .collect();
                    if names.is_empty() {
                        lines.push(format!("{} docs", docs.len()));
                    } else {
                        lines.push(format!("{} docs: {}", docs.len(), names.join(", ")));
                    }
                } else {
                    let path = obj
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "scene.esn".to_owned());
                    if let Some(text) = obj.get("text").and_then(Json::as_str) {
                        lines.push(format!("{path} ({}L)", text.lines().count()));
                        lines.extend(extract_code_preview(text, 3));
                    } else {
                        lines.push(path);
                    }
                }
            }
            _ => {
                if let Some(msg) = obj.get("message").and_then(Json::as_str) {
                    lines.push(msg.to_owned());
                } else if let Some(scene) = obj.get("scene").and_then(Json::as_str) {
                    let loaded = obj.get("loaded").and_then(Json::as_bool).unwrap_or(true);
                    lines.push(format!("scene={} loaded={loaded}", short_doc_path(scene)));
                } else {
                    lines.push(format_generic_object(obj));
                }
            }
        }
        if lines.is_empty() {
            lines.push(format_generic_object(obj));
        }
    } else {
        lines.push(compact_json_val(ok));
    }

    if !req_preview.is_empty() {
        for piece in req_preview.lines() {
            if !lines.iter().any(|existing| existing == piece) {
                lines.push(piece.to_owned());
            }
        }
    }

    (true, lines.join("\n"))
}

fn extract_touched_kernels_from_envelope(line: &str) -> Vec<String> {
    let Ok(val) = serde_json::from_str::<Json>(line) else {
        return Vec::new();
    };
    let Some(obj) = val.get("ok").and_then(Json::as_object) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    if let Some(id) = obj.get("id").and_then(Json::as_str) {
        ids.push(id.to_owned());
    }
    if let Some(list) = obj.get("published").and_then(Json::as_array) {
        for item in list {
            if let Some(id) = item.get("id").and_then(Json::as_str) {
                ids.push(id.to_owned());
            }
        }
    }
    if let Some(events) = obj.get("events").and_then(Json::as_array) {
        for ev in events {
            if ev.get("kind").and_then(Json::as_str) == Some("published")
                && let Some(id) = ev
                    .get("id")
                    .or_else(|| ev.get("kernel"))
                    .and_then(Json::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}

fn attention_is_mutating(req: &Json) -> bool {
    req.get("mark").is_some()
        || req.get("reply").is_some()
        || req.get("progress").is_some()
        || req.get("intent_status").is_some()
        || req.get("clear_strokes").and_then(Json::as_bool) == Some(true)
}

fn attention_is_silent_poll(req: &Json) -> bool {
    if req.get("op").and_then(Json::as_str) != Some("attention") {
        return false;
    }
    let has_visible_write = req.get("mark").is_some()
        || (req.get("clear_strokes").and_then(Json::as_bool) == Some(true)
            && req.get("reply").is_none());
    if has_visible_write {
        return false;
    }
    let has_active_read = req.get("probe").and_then(Json::as_bool) == Some(true)
        || req.get("crop").is_some()
        || req
            .get("nodes")
            .and_then(Json::as_array)
            .is_some_and(|a| !a.is_empty());
    !has_active_read
        && (req.get("agent").is_some()
            || req.get("progress").is_some()
            || req.get("intent_status").is_some()
            || req.get("reply").is_some()
            || req
                .get("watch_ms")
                .and_then(Json::as_u64)
                .is_some_and(|w| w > 0))
}

fn drain_pending_watches(runner: &mut WindowRunner<DevHooks>) {
    if runner.hooks.pending_watches.is_empty() {
        return;
    }
    let now_inst = Instant::now();
    let cur_seq = runner.play.attention().seq();
    let cur_vis = runner.play.visual_seq();
    let mut ready = Vec::new();
    let mut i = 0;
    while i < runner.hooks.pending_watches.len() {
        let w = &runner.hooks.pending_watches[i];
        let woke = cur_seq > w.since
            || w.since_visual.is_some_and(|v| cur_vis > v)
            || runner
                .play
                .attention()
                .has_pending_mention_for(w.agent.as_deref(), w.since);
        if woke || now_inst >= w.deadline {
            ready.push((runner.hooks.pending_watches.remove(i), woke));
        } else {
            i += 1;
        }
    }
    if ready.is_empty() {
        return;
    }
    let view = runner.view();
    runner.session.set_window(Some((view.window, view.scale)));
    let displayed = runner.last_output();
    for (watch, woke) in ready {
        let Ok((id, req)) = watch.incoming.parsed.as_ref() else {
            continue;
        };
        let result = entelechy_protocol::attention::handle_window(
            &mut runner.session,
            &mut runner.play,
            view,
            displayed,
            req,
        )
        .map(|mut ans| {
            if let Some(obj) = ans.as_object_mut() {
                obj.insert("watched".to_owned(), json!(true));
                obj.insert("woke_on_change".to_owned(), json!(woke));
            }
            ans
        });
        watch
            .incoming
            .reply
            .send(entelechy_protocol::envelope(id, result));
    }
}

fn drain_protocol_taps(runner: &mut WindowRunner<DevHooks>) {
    let mut i = 0;
    let mut woke = false;
    while i < runner.hooks.protocol_taps.len() {
        let mut done = false;
        loop {
            match runner.hooks.protocol_taps[i].rx.try_recv() {
                Ok(line) if line.is_empty() => {
                    runner.hooks.protocol_taps[i].original_reply.send(line);
                    done = true;
                }
                Ok(line) => {
                    let elapsed_ms = runner.hooks.protocol_taps[i]
                        .started_at
                        .elapsed()
                        .as_secs_f32()
                        * 1000.0;
                    let op = runner.hooks.protocol_taps[i].op.clone();
                    let from = runner.hooks.protocol_taps[i].from.clone();
                    let detail = runner.hooks.protocol_taps[i].detail.clone();
                    let req_preview = runner.hooks.protocol_taps[i].req_preview.clone();
                    let touched = runner.hooks.protocol_taps[i].touched_params.clone();
                    let tap_universe = runner.hooks.protocol_taps[i].universe.clone();
                    let silent_if_ok = runner.hooks.protocol_taps[i].silent_if_ok;
                    let (ok, summary) = summarize_protocol_envelope(&op, &line, &req_preview);
                    let touched_kernels =
                        if ok && matches!(op.as_str(), "publish" | "compose" | "trial") {
                            extract_touched_kernels_from_envelope(&line)
                        } else {
                            Vec::new()
                        };
                    runner.hooks.protocol_taps[i].original_reply.send(line);
                    if !(silent_if_ok && ok) {
                        runner.inspector.push_protocol_event_in(
                            op,
                            from,
                            detail,
                            ok,
                            summary,
                            elapsed_ms,
                            tap_universe,
                        );
                    }
                    if ok {
                        for name in touched {
                            runner.inspector.mark_param_touched(name);
                        }
                        for kid in touched_kernels {
                            runner.inspector.mark_kernel_touched(kid);
                        }
                    }
                    if !(silent_if_ok && ok) {
                        woke = true;
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
            }
        }
        if done {
            runner.hooks.protocol_taps.remove(i);
        } else {
            i += 1;
        }
    }
    if woke {
        runner.play.wake();
    }
}

impl DevHooks {
    fn apply_loaded(
        runner: &mut WindowRunner<Self>,
        mut loaded: LoadedScene,
    ) -> Option<OpenedCapsuleInfo> {
        let capsule_opened = loaded.capsule_opened.take();
        let sandboxed = loaded.session.capsule_trust().is_some_and(|t| t.sandboxed)
            || capsule_opened.as_ref().is_some_and(|c| c.trust.sandboxed);
        if !sandboxed {
            loaded.session.give_clipboard(Box::new(SystemClipboard));
        }
        if let Some(path) = &loaded.label {
            loaded.play.say(format!("opened {}", path.display()));
        }
        let now_s = loaded.play.now();
        loaded
            .play
            .attention_mut()
            .carry_agents_from(runner.play.attention(), now_s);
        for w in &mut runner.hooks.pending_watches {
            w.since = 0;
        }
        runner.session = loaded.session;
        runner.play = loaded.play;
        runner.hooks.empty_stage = false;
        runner.hooks.loading = None;
        runner.hooks.answers = entelechy_protocol::Answers::new();

        runner.after_scene_switch();
        if let Some((width, height)) = loaded.initial_size {
            runner.last_size = (width, height);
            if loaded.from_cli {
                runner.fit_initial_output(width, height);
            }
        }
        capsule_opened
    }

    fn switch_target_checked(
        &mut self,
        target: Target,
        label: Option<PathBuf>,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> Result<(String, &'static str), String> {
        let kind = match &target {
            Target::Replay(_) => "replay",
            Target::Organ(_) | Target::OverlayScene(_) => "organ",
            Target::Capsule { .. } => "capsule",
            Target::ForkedCapsule { .. } => "fork",
            Target::Scene(_) | Target::EmptyStage => "scene",
        };
        let keep_hud = play.hud();
        let _ = play.confirm(session);
        let pending = self
            .stage
            .spawn_load(target, Vec::new(), false, keep_hud, view, label)?;
        let title = pending.title.clone();

        if let Some(superseded) = self.pending_open.take() {
            superseded.reply.send(entelechy_protocol::envelope(
                &superseded.id,
                Err(json!({ "message": "superseded by another `open`" })),
            ));
        }
        if let Ok((stage_session, mut stage_play)) = self.stage.open_empty(keep_hud) {
            let badge = self.stage.badge();
            let card = loading_card(&badge, &pending.title, &pending.progress);
            stage_play.set_stage_card(Some(card));
            *session = stage_session;
            *play = stage_play;
        }
        self.empty_stage = false;
        self.loading = Some(pending);
        Ok((title, kind))
    }

    fn switch_to_checked(
        &mut self,
        path: &Path,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> Result<(String, &'static str), String> {
        let target = path
            .to_str()
            .map(resolve_spec_target)
            .unwrap_or_else(|| resolve_path_target(path))?;
        self.switch_target_checked(target, Some(path.to_path_buf()), session, play, view)
    }

    fn switch_to(
        &mut self,
        path: &Path,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        match self.switch_to_checked(path, session, play, view) {
            Ok(_) => true,
            Err(why) => {
                let message = format!("open failed: {why}");
                if self.empty_stage {
                    play.set_stage_card(Some(self.stage.empty_card(Some(&message))));
                }
                play.say(message);
                false
            }
        }
    }
}

impl WindowHooks for DevHooks {
    fn initial_title(&self) -> &str {
        "Entelechy Player"
    }

    fn title(&self, session: &Session) -> String {
        let listen = self
            .stage
            .listen_bound
            .as_deref()
            .map(|bound| format!(" — {bound}"))
            .unwrap_or_default();
        if let Some(loading) = &self.loading {
            return format!("Entelechy Player: {}{listen}", loading.title);
        }
        if self.empty_stage {
            return format!("Entelechy Player{listen}");
        }
        if session.stage_tile_count() >= 2 {
            let st = session.stage_status();
            let focused = st.focused_branch.as_deref().unwrap_or("main");
            let page_tag = if st.total_pages > 1 {
                format!(" · p{}/{}", st.page + 1, st.total_pages)
            } else {
                String::new()
            };
            let mode = if st.active {
                format!(
                    "Multiverse [{}x{}{page_tag} · focus: {focused} · {}]",
                    st.cols,
                    st.rows,
                    st.background.as_str().to_uppercase()
                )
            } else {
                format!(
                    "{focused} [{}/{}{page_tag} · F2 grid]",
                    st.focused_index + 1,
                    st.total_branches
                )
            };
            return format!("Entelechy Player — {mode}{listen}");
        }
        if let Some(trust) = session.capsule_trust() {
            return format!(
                "Entelechy Player: {} {}{listen}",
                trust.title,
                trust.badge_label()
            );
        }
        let name = session
            .organ_info()
            .map(|organ| organ.title.clone())
            .or_else(|| session.graph().map(|graph| graph.name.clone()))
            .unwrap_or_else(|| "no scene".into());
        let fork_tag = session
            .forked_from()
            .map(|parent| {
                format!(
                    " [fork ← ent:{}]",
                    entelechy_session::pq::encode_hex(&parent[..6])
                )
            })
            .unwrap_or_default();
        let folder = session
            .chosen_folder()
            .and_then(|dir| dir.file_name())
            .map(|name| format!(" — {}", name.to_string_lossy()))
            .unwrap_or_default();
        format!("Entelechy Player: {name}{fork_tag}{folder}{listen}")
    }

    fn poll_pending(runner: &mut WindowRunner<Self>, event_loop: &ActiveEventLoop) {
        if let Some(loading) = &runner.hooks.loading {
            if runner.loading_presented {
                loading.go.store(true, Ordering::Release);
            }
            match loading.receiver.try_recv() {
                Ok(Ok(loaded)) => {
                    let capsule_opened = Self::apply_loaded(runner, loaded);
                    if let Some(opened) = runner.hooks.pending_open.take() {
                        let mut answer = json!({
                            "opened": opened.requested,
                            "scene": runner.session.root().display().to_string(),
                            "title": opened.title,
                            "kind": opened.kind,
                            "loaded": runner.session.graph().is_some(),
                            "refused": runner.session.why_no_scene(),
                        });
                        if let Some(info) = capsule_opened {
                            let trust = &info.trust;
                            if !info.forked_overlay {
                                answer["scene"] =
                                    json!(format!("ent://{}", trust.world_hash_hex()));
                            } else {
                                answer["kind"] = json!("fork");
                                answer["forked_from"] =
                                    json!(format!("ent://{}", trust.world_hash_hex()));
                            }
                            answer["title"] = json!(trust.title);
                            answer["capsule"] = json!({
                                "title": trust.title,
                                "suite": trust.suite.name(),
                                "standard": trust.suite.standard(),
                                "author_fingerprint": trust.author_fingerprint,
                                "world_hash": trust.world_hash_hex(),
                                "uri": format!("ent://{}", trust.world_hash_hex()),
                                "parent_world_hash": trust.parent_world_hash_hex(),
                                "capabilities": trust.capabilities,
                                "max_budget": trust.max_budget,
                                "ir_modules": trust.ir_hashes.len(),
                                "proof_count": trust.proofs.len(),
                                "forkable": trust.forkable,
                                "source_count": trust.source_count,
                                "sandboxed": trust.sandboxed,
                                "forked_overlay": info.forked_overlay,
                            });
                            if !info.warnings.is_empty() {
                                answer["warnings"] = json!(info.warnings);
                            }
                        } else if let Some(trust) = runner.session.capsule_trust() {
                            answer["scene"] = json!(format!("ent://{}", trust.world_hash_hex()));
                            answer["title"] = json!(trust.title);
                            answer["capsule"] = json!({
                                "suite": trust.suite.name(),
                                "standard": trust.suite.standard(),
                                "author_fingerprint": trust.author_fingerprint,
                                "world_hash": trust.world_hash_hex(),
                                "parent_world_hash": trust.parent_world_hash_hex(),
                                "capabilities": trust.capabilities,
                                "max_budget": trust.max_budget,
                                "forkable": trust.forkable,
                                "sandboxed": trust.sandboxed,
                            });
                        }
                        if let Some(organ) = runner.session.organ_info() {
                            answer["title"] = json!(organ.title);
                            answer["organ"] = entelechy_protocol::organ::organ_info_json(
                                organ,
                                &runner.session.overlay_relative_paths(),
                            );
                        }
                        let elapsed_ms = opened.started_at.elapsed().as_secs_f32() * 1000.0;
                        let summary = format!("opened {} ({})", opened.title, opened.kind);
                        opened
                            .reply
                            .send(entelechy_protocol::envelope(&opened.id, Ok(answer)));
                        runner.inspector.push_protocol_event(
                            "open",
                            opened.from,
                            opened.requested,
                            true,
                            summary,
                            elapsed_ms,
                        );
                    }
                }
                Ok(Err(why)) => {
                    if let Some(opened) = runner.hooks.pending_open.take() {
                        let elapsed_ms = opened.started_at.elapsed().as_secs_f32() * 1000.0;
                        opened.reply.send(entelechy_protocol::envelope(
                            &opened.id,
                            Err(json!({ "message": &why })),
                        ));
                        runner.inspector.push_protocol_event(
                            "open",
                            opened.from,
                            opened.requested,
                            false,
                            why.clone(),
                            elapsed_ms,
                        );
                    }
                    runner.hooks.empty_stage = true;
                    runner.hooks.loading = None;
                    let card = runner.hooks.stage.empty_card(Some(&why));
                    runner.play.set_stage_card(Some(card));
                    runner.play.say(why);
                    runner.after_scene_switch();
                    return;
                }
                Err(_) => {
                    let badge = runner.hooks.stage.badge();
                    let card = if loading.fusing.load(Ordering::Acquire) {
                        StageCard {
                            badge,
                            title: Some(loading.title.clone()),
                            progress: Some(0.95),
                            failed: false,
                            detail: "building fused pipelines...".to_owned(),
                        }
                    } else {
                        loading_card(&badge, &loading.title, &loading.progress)
                    };
                    runner.play.set_stage_card(Some(card));
                    return;
                }
            }
        }

        if let Some(sup) = &mut runner.hooks.agent_supervisor {
            sup.poll();
        }
        drain_pending_watches(runner);

        let mut pending = std::mem::take(&mut runner.hooks.deferred);
        if let Some(requests) = &runner.hooks.requests {
            while let Ok(incoming) = requests.try_recv() {
                pending.push_back(incoming);
            }
        } else if pending.is_empty() {
            return;
        }
        if !pending.is_empty() || runner.hooks.answers.is_waiting() {
            runner.confirm();
        }
        let had_pending = !pending.is_empty();
        let mut composed = false;
        let mut universe_changed = false;
        let mut opened_new = false;
        let mut answers = std::mem::take(&mut runner.hooks.answers);
        let mut quit = {
            let mut served = ServedRunner(runner);
            answers.poll(&mut served)
        };
        drain_protocol_taps(runner);
        while let Some(mut incoming) = pending.pop_front() {
            if incoming.op() == Some("attention")
                && let Ok((id, req)) = incoming.parsed.as_ref()
                && let Some(watch_ms) = req.get("watch_ms").and_then(Json::as_u64)
                && watch_ms > 0
                && !attention_is_mutating(req)
            {
                if let Err(error) = entelechy_protocol::ops::check(req) {
                    incoming
                        .reply
                        .send(entelechy_protocol::envelope(id, Err(error)));
                    continue;
                }
                let now_s = runner.play.now();
                let agent = req
                    .get("agent")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                if let Some(ref name) = agent {
                    let norm = entelechy_session::play::attention::normalize_agent_name(name);
                    runner
                        .hooks
                        .client_agents
                        .insert(incoming.from.clone(), norm);
                    runner.play.attention_mut().heartbeat_agent(name, now_s);
                }
                let cur_seq = runner.play.attention().seq();
                let since = req.get("since").and_then(Json::as_u64).unwrap_or(cur_seq);
                let since_visual = req.get("since_visual").and_then(Json::as_u64);
                let already_ready = cur_seq > since
                    || since_visual.is_some_and(|v| runner.play.visual_seq() > v)
                    || runner
                        .play
                        .attention()
                        .has_pending_mention_for(agent.as_deref(), since);
                if !already_ready {
                    let cap_ms = watch_ms.min(30_000);
                    runner.hooks.pending_watches.push(PendingAttentionWatch {
                        incoming,
                        since,
                        since_visual,
                        agent,
                        deadline: Instant::now() + Duration::from_millis(cap_ms),
                    });
                    continue;
                }
            }
            if incoming.op() == Some("open") {
                if answers.is_waiting() {
                    pending.push_front(incoming);
                    runner.hooks.deferred = pending;
                    break;
                }
                let open_from = incoming.from.clone();
                let open_started = Instant::now();
                let Ok((id, request)) = incoming.parsed.as_ref() else {
                    continue;
                };
                if let Err(error) = entelechy_protocol::ops::check(request) {
                    let msg = error
                        .get("message")
                        .and_then(Json::as_str)
                        .unwrap_or("invalid open request")
                        .to_owned();
                    incoming
                        .reply
                        .send(entelechy_protocol::envelope(id, Err(error)));
                    runner.inspector.push_protocol_event(
                        "open",
                        open_from,
                        "",
                        false,
                        msg,
                        open_started.elapsed().as_secs_f32() * 1000.0,
                    );
                    continue;
                }
                let organ_req = request
                    .get("organ")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let scene_req = request
                    .get("scene")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let overlay_req = request
                    .get("overlay")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let fork_req = request.get("fork").and_then(Json::as_bool).map(|want| {
                    if want {
                        entelechy_session::capsule::CapsuleForkMode::RequireFork
                    } else {
                        entelechy_session::capsule::CapsuleForkMode::BundleOnly
                    }
                });
                let (requested, target_res) = if let Some(organ) = organ_req {
                    (organ.to_owned(), Ok(Target::Organ(organ.to_owned())))
                } else if let Some(scene) = scene_req {
                    let target =
                        if entelechy_session::capsule::transport::WorldUri::is_capsule_target(scene)
                        {
                            resolve_spec_target(scene).map(|t| match t {
                                Target::Capsule { spec, .. } => Target::Capsule {
                                    spec,
                                    fork_mode: fork_req,
                                },
                                other => other,
                            })
                        } else if overlay_req {
                            let p = Path::new(scene);
                            if p.is_dir()
                                || p.extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                            {
                                Ok(Target::Organ(scene.to_owned()))
                            } else {
                                Ok(Target::OverlayScene(p.to_path_buf()))
                            }
                        } else {
                            resolve_spec_target(scene)
                        };
                    (scene.to_owned(), target)
                } else {
                    incoming.reply.send(entelechy_protocol::envelope(
                        id,
                        Err(json!({ "message": "`open` needs `scene` or `organ`" })),
                    ));
                    continue;
                };
                let view = runner.view();
                let switched = target_res.and_then(|target| {
                    let label = Some(PathBuf::from(&requested));
                    runner.hooks.switch_target_checked(
                        target,
                        label,
                        &mut runner.session,
                        &mut runner.play,
                        view,
                    )
                });
                match switched {
                    Ok((title, kind)) => {
                        runner.hooks.pending_open = Some(PendingOpen {
                            id: id.clone(),
                            requested,
                            from: open_from,
                            started_at: open_started,
                            title,
                            kind,
                            reply: incoming.reply,
                        });
                        runner.hooks.deferred = pending;
                        runner.after_scene_switch();
                        opened_new = true;
                        break;
                    }
                    Err(why) => {
                        incoming.reply.send(entelechy_protocol::envelope(
                            id,
                            Err(json!({ "message": &why })),
                        ));
                        runner.inspector.push_protocol_event(
                            "open",
                            open_from,
                            requested,
                            false,
                            why,
                            open_started.elapsed().as_secs_f32() * 1000.0,
                        );
                        continue;
                    }
                }
            }
            if matches!(incoming.op(), Some("compose" | "trial")) {
                composed = true;
            }
            if incoming.op() == Some("universe") {
                universe_changed = true;
            }
            if incoming.op() == Some("attention")
                && let Ok((_, req)) = incoming.parsed.as_ref()
                && let Some(name) = req
                    .get("agent")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                let norm = entelechy_session::play::attention::normalize_agent_name(name);
                runner
                    .hooks
                    .client_agents
                    .insert(incoming.from.clone(), norm);
            }
            let req_sum = summarize_protocol_request(&incoming);
            let silent_if_ok = incoming
                .parsed
                .as_ref()
                .ok()
                .is_some_and(|(_, req)| attention_is_silent_poll(req));
            let tap_from = runner
                .hooks
                .client_agents
                .get(&incoming.from)
                .map(|name| format!("@{name}"))
                .unwrap_or_else(|| incoming.from.clone());
            let (tap_tx, tap_rx) = channel();
            let original_reply = std::mem::replace(
                &mut incoming.reply,
                entelechy_protocol::Reply::Connection(tap_tx),
            );
            let tap_universe = req_sum.universe.or_else(|| {
                if matches!(
                    req_sum.op.as_str(),
                    "universe" | "open" | "catalog" | "help"
                ) {
                    return None;
                }
                if req_sum.op == "attention"
                    && let Ok((_, req)) = incoming.parsed.as_ref()
                    && let Some(iid) = req.get("intent_id").and_then(Json::as_u64)
                    && let Some(u) = runner
                        .play
                        .attention()
                        .mention_by_id(iid)
                        .and_then(|m| m.universe.clone())
                {
                    return Some(u);
                }
                runner
                    .session
                    .stage_status()
                    .focused_branch
                    .or_else(|| {
                        runner
                            .session
                            .multiverse_head()
                            .and_then(|(b, ..)| b.map(str::to_owned))
                    })
                    .or_else(|| Some("main".to_owned()))
            });
            runner.hooks.protocol_taps.push(ProtocolTap {
                op: req_sum.op,
                from: tap_from,
                detail: req_sum.detail,
                req_preview: req_sum.req_preview,
                touched_params: req_sum.touched_params,
                universe: tap_universe,
                silent_if_ok,
                started_at: Instant::now(),
                original_reply,
                rx: tap_rx,
            });
            let mut served = ServedRunner(runner);
            quit |= answers.answer(&mut served, incoming);
        }
        runner.hooks.answers = answers;
        drain_protocol_taps(runner);
        drain_pending_watches(runner);
        if composed && runner.hooks.empty_stage && runner.session.graph().is_some() {
            runner.hooks.empty_stage = false;
            runner.play.set_stage_card(None);
            runner.update_title();
        }
        if universe_changed {
            if runner.hooks.empty_stage && runner.session.stage_is_active() {
                runner.hooks.empty_stage = false;
                runner.play.set_stage_card(None);
            }
            runner.stop_sound_worker();
            runner.update_title();
        }
        if had_pending && !opened_new {
            runner.play.wake();
        }
        if quit {
            event_loop.exit();
        }
    }

    fn wants_folder(&self) -> bool {
        !self.folder.is_empty()
    }

    fn wants_open_shortcut(&self) -> bool {
        self.folder.is_empty()
    }

    fn is_serving(&self) -> bool {
        self.requests.is_some()
    }

    fn is_loading(&self) -> bool {
        self.loading.is_some()
    }

    fn choose_folder(&mut self, session: &mut Session) -> bool {
        let Some(dir) = rfd::FileDialog::new()
            .set_title("Choose a folder for the scene")
            .pick_folder()
        else {
            return false;
        };
        match session.choose_folder(&self.folder, &dir, &self.folder_allow) {
            Ok(()) => {
                eprintln!("folder: {}", dir.display());
                true
            }
            Err(why) => {
                eprintln!("folder {}: {why}", dir.display());
                false
            }
        }
    }

    fn open_shortcut(&mut self, session: &mut Session, play: &mut Play, view: View) -> bool {
        let Some(file) = rfd::FileDialog::new()
            .set_title("Open an Entelechy scene, PQ capsule, or replay")
            .add_filter(
                "Entelechy (.esn, .entc, .replay, .ent)",
                &["esn", "entc", "replay", "ent"],
            )
            .pick_file()
        else {
            return false;
        };
        self.switch_to(&file, session, play, view)
    }

    fn drop_path(
        &mut self,
        path: PathBuf,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        self.switch_to(&path, session, play, view)
    }

    fn fork_capsule(
        &mut self,
        name: Option<String>,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        let Some(trust) = session.capsule_trust().cloned() else {
            play.say("fork failed: active session is not a PQ capsule".into());
            return false;
        };
        let sources = session.capsule_sources().to_vec();
        if sources.is_empty() {
            play.say("fork failed: capsule carries no signed source documents".into());
            return false;
        }
        let target = Target::ForkedCapsule {
            sources,
            parent_world_hash: trust.world_hash,
            title: trust.title,
            fork_name: name,
        };
        match self.switch_target_checked(target, None, session, play, view) {
            Ok(_) => true,
            Err(why) => {
                play.say(format!("fork failed: {why}"));
                false
            }
        }
    }

    fn pack_capsule(
        &mut self,
        out: PathBuf,
        key: PathBuf,
        title: Option<String>,
        session: &mut Session,
        play: &mut Play,
    ) -> Result<String, String> {
        let disk = entelechy_session::Disk::default();
        let key_text = <dyn entelechy_session::Store>::read_text(&disk, &key)
            .map_err(|e| format!("{}: {e}", key.display()))?;
        let kp = entelechy_session::pq::PqKeyPair::decode_keyfile(&key_text)
            .map_err(|e| format!("{}: {e}", key.display()))?;
        let cap = session.pack_capsule(title.as_deref(), None, true, true, Vec::new(), &kp)?;
        let wire = cap.encode();
        let verified = entelechy_session::capsule::Capsule::verify(&wire)?;
        entelechy_session::Store::write(&disk, &out, &wire)
            .map_err(|e| format!("{}: {e}", out.display()))?;
        session.set_forked_from(Some(verified.trust.world_hash));
        let _ = entelechy_session::capsule::transport::cache_put(&verified, &wire);
        let parent_note = verified
            .trust
            .parent_world_hash
            .map(|p| format!(" <- ent://{}", entelechy_session::pq::encode_hex(&p[..6])))
            .unwrap_or_default();
        let msg = format!(
            "signed ent://{}{parent_note} · {} proofs · {} B -> {}",
            verified.trust.world_hash_short(),
            verified.trust.proofs.len(),
            wire.len(),
            out.display()
        );
        play.say(msg.clone());
        Ok(msg)
    }

    fn protocol_status(&self) -> entelechy_player::inspector::ProtocolStatus {
        let agent_cmd = self
            .agent_supervisor
            .as_ref()
            .map(|s| truncate_chars(&s.cmd, 40));
        let agent_running = self
            .agent_supervisor
            .as_ref()
            .is_some_and(|s| s.child.is_some());
        entelechy_player::inspector::ProtocolStatus {
            serving: self.stage.serve || self.requests.is_some(),
            listen_addr: self.stage.listen_bound.clone(),
            stdio: self.stdio_serving,
            online_agents: Vec::new(),
            busy_agent: None,
            busy_progress: None,
            busy_elapsed_s: None,
            agent_cmd,
            agent_running,
        }
    }

    fn agent_control(
        &mut self,
        action: &str,
        _session: &mut Session,
        _play: &mut Play,
    ) -> Result<String, String> {
        let Some(sup) = &mut self.agent_supervisor else {
            return Err(
                "no resident --agent configured (launch Player with `--agent <cmd>` or set `ENTELECHY_AGENT_CMD`)"
                    .into(),
            );
        };
        match action {
            "status" => Ok(sup.status_line()),
            "restart" => {
                let pid = sup.spawn()?;
                Ok(format!(
                    "restarted resident agent (pid {pid}) -> {}",
                    sup.listen_addr
                ))
            }
            "stop" => {
                sup.stop();
                Ok("stopped resident agent".into())
            }
            other => Err(format!("unknown agent action `{other}`")),
        }
    }

    fn start_serve(
        &mut self,
        addr: Option<String>,
        session: &mut Session,
        play: &mut Play,
    ) -> Result<String, String> {
        if let Some(existing) = &self.stage.listen_bound {
            return Ok(format!(
                "already listening on {existing} · entelechy mcp --attach {existing}"
            ));
        }
        let sender = if let Some(tx) = &self.requests_tx {
            tx.clone()
        } else {
            let (tx, rx) = channel();
            self.requests = Some(rx);
            self.requests_tx = Some(tx.clone());
            tx
        };
        let origins = entelechy_protocol::websocket::Origins::with(self.origins.clone());
        let bound = match addr {
            Some(explicit) => entelechy_protocol::listen(&explicit, sender, origins)
                .map_err(|e| format!("cannot listen on {explicit}: {e}"))?,
            None => entelechy_protocol::listen("127.0.0.1:7788", sender.clone(), origins.clone())
                .or_else(|_| entelechy_protocol::listen("127.0.0.1:0", sender, origins))
                .map_err(|e| format!("cannot start protocol listener: {e}"))?,
        };
        let bound_str = bound.to_string();
        self.stage.serve = true;
        self.stage.listen_bound = Some(bound_str.clone());
        play.set_always_clocked(session, true);
        if self.empty_stage {
            play.set_stage_card(Some(self.stage.empty_card(None)));
        }
        let msg = format!("listening on {bound_str} · entelechy mcp --attach {bound_str}");
        eprintln!("{msg}");
        Ok(msg)
    }

    fn run_protocol_json(
        &mut self,
        line: &str,
        session: &mut Session,
        play: &mut Play,
        view: View,
        displayed: Option<entelechy_kernel::Handle>,
    ) -> Result<(String, bool, String), String> {
        let req_sum = serde_json::from_str::<Json>(line)
            .ok()
            .map(|v| summarize_protocol_request_json(&v))
            .unwrap_or(ProtocolRequestSummary {
                op: "json".to_owned(),
                detail: String::new(),
                req_preview: String::new(),
                touched_params: Vec::new(),
                universe: None,
            });
        session.set_window(Some((view.window, view.scale)));
        let (response, _) =
            entelechy_protocol::respond_line_with_play(session, play, view, displayed, line);
        let (ok, summary) =
            summarize_protocol_envelope(&req_sum.op, &response, &req_sum.req_preview);
        Ok((req_sum.op, ok, summary))
    }

    fn backend_name(&self) -> &str {
        self.stage.backend_name
    }
}

struct ServedRunner<'a>(&'a mut WindowRunner<DevHooks>);

impl entelechy_protocol::Served for ServedRunner<'_> {
    fn session(&mut self) -> &mut Session {
        let view = self.0.view();
        self.0.session.set_window(Some((view.window, view.scale)));
        &mut self.0.session
    }

    fn own(&mut self, incoming: &entelechy_protocol::Incoming) -> Option<(String, bool)> {
        let (id, request) = incoming.parsed.as_ref().ok()?;
        let op = request.get("op").and_then(Json::as_str)?;
        if op == "status" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            let view = self.0.view();
            self.0.session.set_window(Some((view.window, view.scale)));
            let result = entelechy_protocol::handle(&mut self.0.session, request).map(|mut ans| {
                ans["attention"] = entelechy_protocol::attention::summary_json(&self.0.play);
                ans
            });
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        if op == "attention" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            let view = self.0.view();
            self.0.session.set_window(Some((view.window, view.scale)));
            let displayed = self.0.last_output();
            let result = entelechy_protocol::attention::handle_window(
                &mut self.0.session,
                &mut self.0.play,
                view,
                displayed,
                request,
            );
            if (request.get("mark").is_some()
                || request.get("reply").is_some()
                || request.get("progress").is_some()
                || request.get("intent_status").is_some()
                || request.get("clear_strokes").and_then(Json::as_bool) == Some(true))
                && result.is_ok()
            {
                self.0.play.wake();
            }
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        if op == "pause" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            if let Some(paused) = request.get("paused").and_then(Json::as_bool) {
                self.0.play.pause(paused);
                self.0.sync_audio_pause();
            }
            if let Some(step) = request.get("step").and_then(Json::as_i64) {
                self.0.play.step(step.clamp(-100_000, 100_000) as i32);
            }
            self.0.say();
            let answer =
                serde_json::json!({ "paused": self.0.play.paused(), "time": self.0.play.time() });
            return Some((entelechy_protocol::envelope(id, Ok(answer)), false));
        }
        if request.get("op").and_then(Json::as_str) != Some("evaluate") {
            return None;
        }
        // An evaluate explicitly targeting a specific universe branch executes
        // via the protocol's scoped `with_universe` path without disturbing
        // the human's focused tile or window clock.
        if request.get("universe").and_then(Json::as_str).is_some() {
            return None;
        }
        if entelechy_protocol::steps_asked(request) {
            let view = self.0.view();
            let window_ctx = self.0.play.context(view);
            let result =
                entelechy_protocol::step_for_window(&mut self.0.session, request, &window_ctx).map(
                    |(answer, advanced)| {
                        self.0.play.advance_clock(advanced);
                        let _ = self.0.frame();
                        answer
                    },
                );
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        let measured = entelechy_protocol::measure_asked(request);
        self.0.session.set_measured(measured);
        let frame = self.0.frame();
        if measured {
            self.0.session.set_measured(false);
        }
        let ignored = entelechy_protocol::context_given(request);
        let result = match frame {
            Some(report) if self.0.confirm() => {
                let mut warmed = Ok(());
                if let Some(nodes) = request.get("nodes").and_then(Json::as_array) {
                    for name in nodes.iter().filter_map(Json::as_str) {
                        let node_id = entelechy_graph::NodeId(name.to_owned().into());
                        if self.0.session.is_offloaded_node(&node_id)
                            && let Err(error) = self.0.session.warm(&node_id, "result")
                        {
                            warmed = Err(serde_json::json!({ "message": error.to_string() }));
                            break;
                        }
                    }
                }
                warmed.map(|()| {
                    let mut answer =
                        entelechy_protocol::evaluation_json(&self.0.session, &report, measured);
                    if !ignored.is_empty() {
                        answer["ignored"] = serde_json::json!(ignored);
                        answer["note"] = serde_json::json!(
                            "the window's input and clock are the person's: the Player runs each evaluate under them and reads none of the fields named in `ignored`; `entelechy serve` takes them"
                        );
                    }
                    answer
                })
            }
            _ => Err(serde_json::json!({ "message": self.0.play.status() })),
        };
        Some((entelechy_protocol::envelope(id, result), false))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut options = match parse(&args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if options.agent.is_none()
        && let Ok(env_cmd) = std::env::var("ENTELECHY_AGENT_CMD")
    {
        let trimmed = env_cmd.trim().to_owned();
        if !trimmed.is_empty() {
            options.agent = Some(trimmed);
            options.serve = true;
        }
    }

    let mut requests = None;
    let mut requests_tx = None;
    let mut stdio_serving = false;
    let mut listen_bound = None;
    let interactive_banner = entelechy_session::banner::should_print();
    if options.serve {
        let (sender, receiver) = channel();
        let origins = entelechy_protocol::websocket::Origins::with(options.origins.clone());
        if let Some(address) = &options.listen {
            match entelechy_protocol::listen(address, sender.clone(), origins) {
                Ok(bound) => {
                    if !interactive_banner {
                        eprintln!("listening on {bound}");
                    }
                    listen_bound = Some(bound.to_string());
                }
                Err(error) => {
                    eprintln!("error: cannot listen on {address}: {error}");
                    return ExitCode::FAILURE;
                }
            }
        } else if options.agent.is_some() {
            match entelechy_protocol::listen("127.0.0.1:7788", sender.clone(), origins.clone())
                .or_else(|_| entelechy_protocol::listen("127.0.0.1:0", sender.clone(), origins))
            {
                Ok(bound) => {
                    if !interactive_banner {
                        eprintln!("listening on {bound}");
                    }
                    listen_bound = Some(bound.to_string());
                }
                Err(error) => {
                    eprintln!("error: cannot start listener for --agent: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        requests_tx = Some(sender.clone());
        if let Err(error) = entelechy_protocol::stdin_into(sender) {
            eprintln!("error: cannot read standard input: {error}");
            return ExitCode::FAILURE;
        }
        stdio_serving = true;
        requests = Some(receiver);
        if !interactive_banner {
            eprintln!("serving the creation protocol on stdin/stdout");
        }
    }
    let agent_supervisor = if let Some(cmd) = options.agent.clone() {
        let addr = listen_bound
            .clone()
            .unwrap_or_else(|| "127.0.0.1:7788".to_owned());
        match AgentSupervisor::start(cmd.clone(), addr.clone()) {
            Ok(sup) => {
                let pid = sup.child.as_ref().map(std::process::Child::id).unwrap_or(0);
                eprintln!("resident agent started (pid {pid} -> {addr}): {cmd}");
                Some(sup)
            }
            Err(err) => {
                eprintln!("warning: {err}");
                None
            }
        }
    } else {
        None
    };

    let backend = options.session.backend.as_deref().unwrap_or("best");
    let (warm, display, passed_over) = match Warm::open_for_window(
        backend,
        options.session.limits,
        entelechy_gpu::Wait::blocking(),
    ) {
        Ok(opened) => opened,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let backend_name = warm.runtime().backend_name();
    let initial_target = match (
        &options.organ,
        &options.capsule,
        &options.replay,
        &options.session.scene,
    ) {
        (Some(organ), _, _, _) => Target::Organ(organ.clone()),
        (None, Some(capsule), _, _) => Target::Capsule {
            spec: capsule.clone(),
            fork_mode: None,
        },
        (None, None, Some(replay), _) => Target::Replay(replay.clone()),
        (None, None, None, Some(scene)) => Target::Scene(scene.clone()),
        (None, None, None, None) => Target::EmptyStage,
    };
    let stage_name = if !options.extra_scenes.is_empty() {
        format!("multiverse · {} worlds", options.extra_scenes.len() + 1)
    } else {
        match &initial_target {
            Target::EmptyStage => "empty stage".to_owned(),
            Target::Scene(path) | Target::OverlayScene(path) => {
                entelechy_session::banner::stage_label(path)
            }
            Target::Organ(spec) => format!("organ · {spec}"),
            Target::Capsule { spec, .. } => format!("pq capsule · {spec}"),
            Target::ForkedCapsule { title, .. } => format!("fork · {title}"),
            Target::Replay(replay) => entelechy_session::banner::stage_label(&replay.scene),
        }
    };
    let listen_label = if options.serve {
        Some(listen_bound.as_deref().unwrap_or("stdin/stdout"))
    } else {
        None
    };
    let banner_shown =
        entelechy_session::banner::print_stderr(&entelechy_session::banner::BannerInfo {
            mode: if options.serve {
                "player · serve"
            } else {
                "player"
            },
            version: env!("CARGO_PKG_VERSION"),
            backend: Some(backend_name),
            listen: listen_label,
            stage: Some(&stage_name),
        });
    for passed in &passed_over {
        eprintln!("backend passed over: {passed}");
    }
    if !banner_shown {
        eprintln!("backend: {backend_name}");
    }
    let gamepad = Gamepad::open();
    if !banner_shown || gamepad.as_ref().is_some_and(|p| p.connected() > 0) {
        eprintln!(
            "gamepad: {}",
            match &gamepad {
                Some(pad) if pad.connected() > 0 => "connected, mapped to arrows, Z, X, Enter",
                Some(_) => "none connected; a pad plugged in later maps to arrows, Z, X, Enter",
                None => "unavailable",
            }
        );
    }
    let stage = StageEnv {
        warm: Arc::new(warm),
        backend_name,
        base_options: options.session,
        organ_dirs: options.organs,
        serve: options.serve,
        listen_bound,
        show_while_building: options.show_while_building,
    };

    let (session, mut play) = match stage.open_empty(false) {
        Ok(opened) => opened,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut empty_stage = true;
    let mut loading = None;

    if !matches!(initial_target, Target::EmptyStage) {
        let (w, h) = options
            .window
            .unwrap_or(entelechy_player::window::DEFAULT_WINDOW);
        let initial_view = View {
            window: [w as f32, h as f32],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let pending = match stage.spawn_load(
            initial_target,
            options.extra_scenes.clone(),
            true,
            false,
            initial_view,
            None,
        ) {
            Ok(pending) => pending,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::FAILURE;
            }
        };
        let card = loading_card(&stage.badge(), &pending.title, &pending.progress);
        play.set_stage_card(Some(card));
        empty_stage = false;
        loading = Some(pending);
    }

    let hooks = DevHooks {
        stage,
        empty_stage,
        loading,
        pending_open: None,
        requests,
        requests_tx,
        stdio_serving,
        origins: options.origins,
        protocol_taps: Vec::new(),
        pending_watches: Vec::new(),
        client_agents: std::collections::HashMap::new(),
        agent_supervisor,
        deferred: VecDeque::new(),
        answers: entelechy_protocol::Answers::new(),
        folder: options.folder,
        folder_allow: options.folder_allow,
    };
    let config = WindowConfig {
        scale: options.scale,
        requested: options.window,
        pointer_mode: options.pointer_mode,
        audio_allowed: !options.no_audio,
    };
    let mut runner = WindowRunner::new(session, play, display, gamepad, config, hooks);
    if options.serve {
        runner
            .inspector
            .open_tab(entelechy_player::inspector::InspectorTab::Session);
    }
    runner.say();
    runner.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_zero_argument_empty_stage() {
        let options = parse(&[]).expect("zero args parse cleanly");
        assert!(options.session.scene.is_none());
        assert!(options.replay.is_none());
    }

    #[test]
    fn empty_stage_renders_centered_logo_card_and_rests() {
        let (warm, _, _) = Warm::open_for_window(
            "jit",
            entelechy_session::Limits::default(),
            entelechy_gpu::Wait::blocking(),
        )
        .unwrap();
        let stage = StageEnv {
            warm: Arc::new(warm),
            backend_name: "jit",
            base_options: entelechy_session::SessionOptions::default(),
            organ_dirs: Vec::new(),
            serve: true,
            listen_bound: Some("127.0.0.1:7788".into()),
            show_while_building: false,
        };
        let (mut session, mut play) = stage.open_empty(false).unwrap();
        let view = entelechy_session::play::View {
            window: [960.0, 540.0],
            scale: 2.0,
            rate: 0.0,
            queued: 0,
        };
        assert!(matches!(
            play.frame(&mut session, view),
            entelechy_session::play::Frame::Wait
        ));
        let panel = play.panel().expect("centered Entelechy card is rendered");
        assert!(panel.centered);
        assert!(
            play.resting(),
            "empty stage settles to 0 Hz resting quiescence immediately"
        );
        assert!(
            session.why_no_scene().is_none() && session.sync_lines().is_empty(),
            "restricted reads keep the virtual stage directory readable across syncs"
        );
    }

    #[test]
    fn loading_card_lights_tiers_as_progress_advances() {
        let progress = Progress::default();
        let card0 = loading_card("native · gpu", "jukebox", &progress);
        assert_eq!(card0.progress, Some(0.08));
        let rendered = entelechy_session::play::hud::stage_card(&card0, 2);
        assert!(rendered.centered);
        assert_eq!(rendered.width, 348 * 2);
        assert!(
            rendered.pixels.contains(&0x00FF_B000),
            "Solar Seed rendered"
        );
    }

    #[test]
    fn discovers_packages_without_environment_variable() {
        let example = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/text/scene.esn")
            .canonicalize()
            .unwrap();
        let found = discover_packages(&[], Some(&example));
        assert!(
            found.iter().any(|dir| dir.join("text.entpkg").is_dir()),
            "auto-discovers repo packages without ENTELECHY_PACKAGES: {found:?}"
        );

        let kernel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/text/kernels")
            .read_dir()
            .ok()
            .and_then(|mut d| d.find_map(Result::ok))
            .map(|e| e.path());
        if let Some(ent) = kernel {
            assert!(matches!(resolve_path_target(&ent), Ok(Target::Scene(_))));
        }
    }

    #[test]
    fn resolve_path_target_refuses_missing_scene_without_side_effects() {
        let missing = std::env::temp_dir().join("entelechy-player-definitely-missing-scene.esn");
        let _ = std::fs::remove_file(&missing);
        let err = resolve_path_target(&missing)
            .err()
            .expect("missing path refused");
        assert!(err.contains("does not exist"), "unexpected error: {err}");
    }

    #[test]
    fn parses_multiple_scenes_for_multiverse_stage_and_deduplicates_branch_names() {
        let logo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/logo/scene.esn")
            .display()
            .to_string();
        let text = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/text/scene.esn")
            .display()
            .to_string();
        let opts = parse(&[logo.clone(), text.clone()]).expect("multi-scene CLI parses cleanly");
        assert!(opts.session.scene.is_some());
        assert_eq!(opts.extra_scenes.len(), 1);
        assert!(opts.extra_scenes[0].ends_with("text/scene.esn"));

        let mut used = vec!["main".to_owned()];
        let first = branch_name_for_scene(Path::new("/tmp/dig/scene.esn"), &used);
        assert_eq!(first, "dig");
        used.push(first);
        let second = branch_name_for_scene(Path::new("/tmp/dig/scene.esn"), &used);
        assert_eq!(second, "dig_2");
        let main_collision = branch_name_for_scene(Path::new("/tmp/main/scene.esn"), &used);
        assert_eq!(main_collision, "world_main");
    }

    #[test]
    fn parses_pq_capsule_uri_and_url_targets() {
        let ent = format!("ent://{}", "ab".repeat(32));
        let opts = parse(std::slice::from_ref(&ent)).expect("ent:// URI parses cleanly");
        assert!(opts.session.scene.is_none());
        assert_eq!(opts.capsule.as_deref(), Some(ent.as_str()));

        let url = "https://worlds.example.org/demo.entc".to_owned();
        let opts_url =
            parse(std::slice::from_ref(&url)).expect("https:// capsule URL parses cleanly");
        assert_eq!(opts_url.capsule.as_deref(), Some(url.as_str()));

        assert!(matches!(
            resolve_spec_target(&ent),
            Ok(Target::Capsule { ref spec, .. }) if spec == &ent
        ));
    }

    #[test]
    fn summarizes_protocol_requests_and_hot_starts_serve() {
        let (tx, _rx) = channel();
        let incoming = entelechy_protocol::Incoming::new(
            r#"{"id":1,"op":"param","name":"gain","value":2.5}"#,
            entelechy_protocol::Reply::Connection(tx),
            false,
            "socket 1".into(),
        );
        let single = summarize_protocol_request(&incoming);
        assert_eq!(single.op, "param");
        assert_eq!(single.detail, "gain=2.5");
        assert_eq!(single.touched_params, vec!["gain".to_owned()]);

        let (tx_b, _rx_b) = channel();
        let batch_in = entelechy_protocol::Incoming::new(
            r#"{"id":2,"op":"param","values":{"iso":38,"radius":24}}"#,
            entelechy_protocol::Reply::Connection(tx_b),
            false,
            "socket 1".into(),
        );
        let batch = summarize_protocol_request(&batch_in);
        assert_eq!(batch.op, "param");
        assert!(batch.detail.contains("iso=38") && batch.detail.contains("radius=24"));
        assert_eq!(batch.touched_params.len(), 2);

        // Publish extracts concrete kernel ID, line count, and code excerpt.
        let (tx_p, _rx_p) = channel();
        let pub_in = entelechy_protocol::Incoming::new(
            r#"{"id":3,"op":"publish","source":"kernel surface.shade@1(uv: vec2) -> vec4 {\n  return vec4(1.0, 0.8, 0.2, 1.0);\n}"}"#,
            entelechy_protocol::Reply::Connection(tx_p),
            false,
            "socket 1".into(),
        );
        let pub_req = summarize_protocol_request(&pub_in);
        assert_eq!(pub_req.op, "publish");
        assert_eq!(pub_req.detail, "surface.shade@1 (3L)");
        assert!(pub_req.req_preview.contains("> kernel surface.shade@1"));
        let (pub_ok, pub_sum) = summarize_protocol_envelope(
            &pub_req.op,
            r#"{"id":3,"ok":{"id":"surface.shade@1","generation":4}}"#,
            &pub_req.req_preview,
        );
        assert!(pub_ok);
        assert!(pub_sum.contains("published: surface.shade@1 g4"));
        assert!(pub_sum.contains("> kernel surface.shade@1"));

        // Compose extracts written files, published kernels/generations, and code preview.
        let (tx_c, _rx_c) = channel();
        let comp_in = entelechy_protocol::Incoming::new(
            r#"{"id":4,"op":"compose","documents":[{"path":"kernels/game.ent","text":"kernel dodge.step@1() -> vec4 {\n  return vec4(0.0);\n}"},{"path":"scene.esn","text":"param speed: f32 = 1.5;\nnode sim = dodge.step@1();"}]}"#,
            entelechy_protocol::Reply::Connection(tx_c),
            false,
            "socket 1".into(),
        );
        let comp_req = summarize_protocol_request(&comp_in);
        assert_eq!(comp_req.detail, "kernels/game.ent, scene.esn");
        assert!(comp_req.req_preview.contains("kernels/game.ent (3L)"));
        let (comp_ok, comp_sum) = summarize_protocol_envelope(
            &comp_req.op,
            r#"{"id":4,"ok":{"written":true,"documents":[{"path":"/tmp/38452-ram_cosmos/kernels/game.ent"},{"path":"/tmp/38452-ram_cosmos/scene.esn"}],"events":[{"kind":"published","id":"dodge.step@1","generation":7}]}}"#,
            &comp_req.req_preview,
        );
        assert!(comp_ok);
        assert!(comp_sum.contains("written: kernels/game.ent, ram_cosmos/scene.esn"));
        assert!(comp_sum.contains("published: dodge.step@1 g7"));
        assert!(comp_sum.contains("> kernel dodge.step@1"));

        // Universe spawn + attention produce concrete semantic summaries (no bare JSON keys).
        let (tx_u, _rx_u) = channel();
        let uni_in = entelechy_protocol::Incoming::new(
            r#"{"id":5,"op":"universe","action":"spawn","name":"ram_cosmos","checkout":true,"text":"param glow: f32 = 1.0;"}"#,
            entelechy_protocol::Reply::Connection(tx_u),
            false,
            "socket 1".into(),
        );
        let uni_req = summarize_protocol_request(&uni_in);
        assert!(uni_req.detail.starts_with("spawn ram_cosmos"));
        let (uni_ok, uni_sum) = summarize_protocol_envelope(
            &uni_req.op,
            r#"{"id":5,"ok":{"action":"spawn","branch":"ram_cosmos","checked_out":true,"universe":{"id":"u2","world_hash":"deadbeefcafebabe"}}}"#,
            &uni_req.req_preview,
        );
        assert!(uni_ok);
        assert!(uni_sum.contains("spawn · ram_cosmos · u2 · #deadbeef · active"));
        assert!(uni_sum.contains("> param glow: f32 = 1.0;"));

        let (att_ok, att_sum) = summarize_protocol_envelope(
            "attention",
            r##"{"id":6,"ok":{"mark":{"label":"core","uv":[0.5,0.5]},"probe":{"pixel":[640,360],"hex":"#E8B84B"},"frame":{"width":1280,"height":720,"png_base64":"AAAA"}}}"##,
            "",
        );
        assert!(att_ok);
        assert!(att_sum.contains("mark \"core\""));
        assert!(att_sum.contains("probe (640,360) #E8B84B"));
        assert!(att_sum.contains("frame 1280x720"));
        assert!(!att_sum.contains("png_base64"));

        let (ok_err, sum_err) = summarize_protocol_envelope(
            "publish",
            r#"{"id":7,"error":{"message":"bad param","path":"kernels/game.ent","line":14}}"#,
            "",
        );
        assert!(!ok_err);
        assert_eq!(sum_err, "kernels/game.ent:14: bad param");

        // Trial commit + help produce rich details and touched-kernel extraction.
        let (tx_t, _rx_t) = channel();
        let trial_in = entelechy_protocol::Incoming::new(
            r#"{"id":8,"op":"trial","commit":true,"documents":[{"path":"kernels/fire8.ent","text":"kernel fire.magic@1 {\n  requires { field.write; }\n}"}]}"#,
            entelechy_protocol::Reply::Connection(tx_t),
            false,
            "socket 1".into(),
        );
        let trial_req = summarize_protocol_request(&trial_in);
        assert_eq!(trial_req.detail, "commit kernels/fire8.ent");
        let trial_env = r#"{"id":8,"ok":{"passed":true,"committed":true,"frame_ms":0.04,"documents":[{"path":"/tmp/fire/kernels/fire8.ent"}],"events":[{"kind":"published","id":"fire.magic@1","generation":3}]}}"#;
        let (trial_ok, trial_sum) =
            summarize_protocol_envelope(&trial_req.op, trial_env, &trial_req.req_preview);
        assert!(trial_ok);
        assert!(trial_sum.contains("promoted · 0.04ms · kernels/fire8.ent"));
        assert!(trial_sum.contains("published: fire.magic@1 g3"));
        assert_eq!(
            extract_touched_kernels_from_envelope(trial_env),
            vec!["fire.magic@1".to_owned()]
        );

        let (tx_h, _rx_h) = channel();
        let help_in = entelechy_protocol::Incoming::new(
            r#"{"id":9,"op":"help","name":"bit_and"}"#,
            entelechy_protocol::Reply::Connection(tx_h),
            false,
            "socket 1".into(),
        );
        assert_eq!(summarize_protocol_request(&help_in).detail, "bit_and");

        // Hot-starting `:serve 127.0.0.1:0` binds a live TCP/WS listener on the fly.
        let (warm, _, _) = Warm::open_for_window(
            "jit",
            entelechy_session::Limits::default(),
            entelechy_gpu::Wait::blocking(),
        )
        .unwrap();
        let stage = StageEnv {
            warm: Arc::new(warm),
            backend_name: "jit",
            base_options: entelechy_session::SessionOptions::default(),
            organ_dirs: Vec::new(),
            serve: false,
            listen_bound: None,
            show_while_building: false,
        };
        let (mut session, mut play) = stage.open_empty(false).unwrap();
        let mut hooks = DevHooks {
            stage,
            empty_stage: true,
            loading: None,
            pending_open: None,
            requests: None,
            requests_tx: None,
            stdio_serving: false,
            origins: Vec::new(),
            protocol_taps: Vec::new(),
            pending_watches: Vec::new(),
            client_agents: std::collections::HashMap::new(),
            agent_supervisor: None,
            deferred: VecDeque::new(),
            answers: entelechy_protocol::Answers::new(),
            folder: Vec::new(),
            folder_allow: Vec::new(),
        };
        assert!(!hooks.protocol_status().serving);
        let started = hooks
            .start_serve(Some("127.0.0.1:0".into()), &mut session, &mut play)
            .expect("hot-start protocol listener");
        assert!(started.contains("entelechy mcp --attach 127.0.0.1:"));
        let st = hooks.protocol_status();
        assert!(st.serving);
        assert!(st.attach_command().is_some());
    }

    #[test]
    fn parses_agent_flag_and_enables_serve() {
        let options = parse(&[
            "--agent".to_owned(),
            "node bridges/ai/cli.mjs --watch --provider gemini".to_owned(),
        ])
        .expect("--agent parses cleanly");
        assert!(options.serve);
        assert_eq!(
            options.agent.as_deref(),
            Some("node bridges/ai/cli.mjs --watch --provider gemini")
        );
    }
}
