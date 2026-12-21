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
      background tiles, F12 or Cmd/Ctrl+\\ (or the top-right pill) to toggle the
      unified Studio Inspector drawer, F10 to jump to its upgraded DEBUG tab
      (FPS, GPU node hotspots, VRAM, Preview picker, Atom Pen & Stage controls),
      and F1 or Cmd/Ctrl+K/P to jump to its persistent CMD console). Without <scene.esn> or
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
      --allow-origin <origin> names (`null` for a page opened from a file).";

struct Options {
    session: entelechy_session::SessionOptions,
    extra_scenes: Vec<PathBuf>,
    scale: u32,
    window: Option<(u32, u32)>,
    serve: bool,
    listen: Option<String>,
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
    touched_params: Vec<String>,
    started_at: Instant,
    original_reply: entelechy_protocol::Reply,
    rx: Receiver<String>,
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
    deferred: VecDeque<entelechy_protocol::Incoming>,
    answers: entelechy_protocol::Answers,
    folder: Vec<String>,
    folder_allow: Vec<String>,
}

fn summarize_protocol_request(
    incoming: &entelechy_protocol::Incoming,
) -> (String, String, Vec<String>) {
    let Ok((_, req)) = incoming.parsed.as_ref() else {
        return (
            "invalid".to_owned(),
            "malformed json".to_owned(),
            Vec::new(),
        );
    };
    let op = req
        .get("op")
        .and_then(Json::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let mut touched = Vec::new();
    let detail = match op.as_str() {
        "param" => {
            if let Some(name) = req.get("name").and_then(Json::as_str) {
                touched.push(name.to_owned());
                match req.get("value") {
                    Some(v) => format!("{name}={v}"),
                    None => name.to_owned(),
                }
            } else if let Some(obj) = req
                .get("values")
                .or_else(|| req.get("params"))
                .and_then(Json::as_object)
            {
                let mut names = Vec::new();
                for k in obj.keys() {
                    touched.push(k.clone());
                    if names.len() < 3 {
                        names.push(k.as_str());
                    }
                }
                if obj.len() > 3 {
                    format!("{} params ({}, ...)", obj.len(), names.join(", "))
                } else {
                    format!("{} params ({})", obj.len(), names.join(", "))
                }
            } else {
                String::new()
            }
        }
        "publish" => req
            .get("path")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .or_else(|| {
                req.get("sources")
                    .and_then(Json::as_array)
                    .map(|a| format!("{} sources", a.len()))
            })
            .unwrap_or_default(),
        "compose" => req
            .get("documents")
            .and_then(Json::as_array)
            .map(|a| format!("{} docs", a.len()))
            .unwrap_or_else(|| "scene".to_owned()),
        "open" => req
            .get("scene")
            .or_else(|| req.get("organ"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "read" | "write" | "trace" | "pin" | "unpin" => req
            .get("node")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "universe" => req
            .get("action")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    };
    (op, detail, touched)
}

fn summarize_protocol_envelope(line: &str) -> (bool, String) {
    let Ok(val) = serde_json::from_str::<Json>(line) else {
        return (false, line.trim().to_owned());
    };
    if let Some(err) = val.get("error") {
        let msg = err
            .get("message")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string());
        return (false, msg);
    }
    let Some(ok) = val.get("ok") else {
        return (true, "ok".to_owned());
    };
    if let Some(s) = ok.as_str() {
        return (true, s.to_owned());
    }
    if let Some(obj) = ok.as_object() {
        if let Some(msg) = obj.get("message").and_then(Json::as_str) {
            return (true, msg.to_owned());
        }
        if let Some(scene) = obj.get("scene").and_then(Json::as_str) {
            let loaded = obj.get("loaded").and_then(Json::as_bool).unwrap_or(true);
            return (true, format!("scene={scene} loaded={loaded}"));
        }
        let keys: Vec<&str> = obj.keys().take(5).map(String::as_str).collect();
        if keys.is_empty() {
            return (true, "ok".to_owned());
        }
        return (true, format!("ok ({})", keys.join(", ")));
    }
    (true, ok.to_string())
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
                    let (ok, summary) = summarize_protocol_envelope(&line);
                    let elapsed_ms = runner.hooks.protocol_taps[i]
                        .started_at
                        .elapsed()
                        .as_secs_f32()
                        * 1000.0;
                    let op = runner.hooks.protocol_taps[i].op.clone();
                    let from = runner.hooks.protocol_taps[i].from.clone();
                    let detail = runner.hooks.protocol_taps[i].detail.clone();
                    let touched = runner.hooks.protocol_taps[i].touched_params.clone();
                    runner.hooks.protocol_taps[i].original_reply.send(line);
                    runner
                        .inspector
                        .push_protocol_event(op, from, detail, ok, summary, elapsed_ms);
                    if ok {
                        for name in touched {
                            runner.inspector.mark_param_touched(name);
                        }
                    }
                    woke = true;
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
            if incoming.op() == Some("compose") {
                composed = true;
            }
            if incoming.op() == Some("universe") {
                universe_changed = true;
            }
            let (tap_op, tap_detail, tap_params) = summarize_protocol_request(&incoming);
            let tap_from = incoming.from.clone();
            let (tap_tx, tap_rx) = channel();
            let original_reply = std::mem::replace(
                &mut incoming.reply,
                entelechy_protocol::Reply::Connection(tap_tx),
            );
            runner.hooks.protocol_taps.push(ProtocolTap {
                op: tap_op,
                from: tap_from,
                detail: tap_detail,
                touched_params: tap_params,
                started_at: Instant::now(),
                original_reply,
                rx: tap_rx,
            });
            let mut served = ServedRunner(runner);
            quit |= answers.answer(&mut served, incoming);
        }
        runner.hooks.answers = answers;
        drain_protocol_taps(runner);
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
        entelechy_player::inspector::ProtocolStatus {
            serving: self.stage.serve || self.requests.is_some(),
            listen_addr: self.stage.listen_bound.clone(),
            stdio: self.stdio_serving,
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
        let op = serde_json::from_str::<Json>(line)
            .ok()
            .and_then(|v| v.get("op").and_then(Json::as_str).map(str::to_owned))
            .unwrap_or_else(|| "json".to_owned());
        session.set_window(Some((view.window, view.scale)));
        let (response, _) =
            entelechy_protocol::respond_line_with_play(session, play, view, displayed, line);
        let (ok, summary) = summarize_protocol_envelope(&response);
        Ok((op, ok, summary))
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
    let options = match parse(&args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            return ExitCode::from(2);
        }
    };

    let mut requests = None;
    let mut requests_tx = None;
    let mut stdio_serving = false;
    let mut listen_bound = None;
    let interactive_banner = entelechy_session::banner::should_print();
    if options.serve {
        let (sender, receiver) = channel();
        if let Some(address) = &options.listen {
            let origins = entelechy_protocol::websocket::Origins::with(options.origins.clone());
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
            .open_tab(entelechy_player::inspector::InspectorTab::Protocol);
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
        let (op, detail, touched) = summarize_protocol_request(&incoming);
        assert_eq!(op, "param");
        assert_eq!(detail, "gain=2.5");
        assert_eq!(touched, vec!["gain".to_owned()]);

        let (tx_b, _rx_b) = channel();
        let batch_in = entelechy_protocol::Incoming::new(
            r#"{"id":2,"op":"param","values":{"iso":38,"radius":24}}"#,
            entelechy_protocol::Reply::Connection(tx_b),
            false,
            "socket 1".into(),
        );
        let (b_op, b_detail, b_touched) = summarize_protocol_request(&batch_in);
        assert_eq!(b_op, "param");
        assert!(b_detail.starts_with("2 params ("));
        assert_eq!(b_touched.len(), 2);

        let (ok, sum) =
            summarize_protocol_envelope(r#"{"id":1,"ok":{"scene":"demo","loaded":true}}"#);
        assert!(ok);
        assert!(sum.contains("demo"));
        let (ok_err, sum_err) =
            summarize_protocol_envelope(r#"{"id":1,"error":{"message":"bad param"}}"#);
        assert!(!ok_err);
        assert_eq!(sum_err, "bad param");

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
}
