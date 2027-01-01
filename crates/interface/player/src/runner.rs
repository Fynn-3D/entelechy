//! `entelechy-runner`: standalone native runner for compiled Entelechy
//! applications (`Bundle` or `Standalone` envelope).
//!
//! An exported Windows `.exe` or Linux binary carries its [`Standalone`]
//! envelope in a 24-byte trailer at the end of the executable; an exported
//! macOS `.app` keeps the Mach-O runner untouched in `Contents/MacOS/` so its
//! linker signature holds, and places `app.entapp` in `Contents/Resources/`.
//! Passing a `.bundle` or `.entapp` path on the command line runs it directly.

#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use entelechy_gpu::present::Display;
use entelechy_player::fatal;
use entelechy_player::gamepad::Gamepad;
use entelechy_player::window::{
    BootHooks, PointerMode, ReadyWindow, SystemClipboard, WindowConfig, WindowHooks, WindowRunner,
    clock,
};
use entelechy_session::bundle::{Bundle, Standalone, read_trailer};
use entelechy_session::capsule::{Capsule, SandboxPolicy, is_capsule_bytes};
use entelechy_session::{Limits, Session, Wait};
use entelechy_stage::hud::{StageCard, loading_card};
use entelechy_stage::{Frame, Play, View};
use winit::event_loop::ActiveEventLoop;

const USAGE: &str = "\
usage:
  entelechy-runner [<file.bundle|file.entc|file.entapp>] [--backend gpu|jit|native|aot|cpu|best]
                   [--aot-lib <file>] [--window <w>x<h>] [--fullscreen] [--scale <n>] [--no-audio]
                   [--hold-pointer | --lock-pointer] [--save-dir <dir>]
                   [--frames <n>]
      Run a compiled Entelechy scene bundle or signed PQ World Capsule (.entc)
      as a standalone native application. With no file argument, reads the
      application appended to this executable or bundled in ../Resources/app.entapp
      (macOS .app). When an ahead-of-time native sidecar library is present
      (../Frameworks/libentelechy_aot.dylib, <stem>.aot.{dylib,so,dll}, or
      --aot-lib <file>), its precompiled Kernels are registered automatically.
      Persistent scene saves are stored in the user's application support folder
      (or --save-dir <dir>). --frames <n> steps n frames headlessly and exits.";

struct RunnerArgs {
    file: Option<PathBuf>,
    backend: Option<String>,
    aot_lib: Option<PathBuf>,
    window: Option<(u32, u32)>,
    fullscreen: bool,
    scale: u32,
    no_audio: bool,
    pointer: Option<PointerMode>,
    save_dir: Option<PathBuf>,
    frames: Option<u32>,
}

fn parse_args(args: &[String]) -> Result<RunnerArgs, String> {
    let mut parsed = RunnerArgs {
        file: None,
        backend: None,
        aot_lib: None,
        window: None,
        fullscreen: false,
        scale: 2,
        no_audio: false,
        pointer: None,
        save_dir: None,
        frames: None,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--backend" => {
                let name = iter.next().ok_or("--backend needs a value")?;
                if !matches!(
                    name.as_str(),
                    "gpu" | "jit" | "native" | "aot" | "cpu" | "best"
                ) {
                    return Err(format!(
                        "--backend is gpu, jit, native, aot, cpu or best, not `{name}`"
                    ));
                }
                parsed.backend = Some(name.clone());
            }
            "--aot-lib" => {
                parsed.aot_lib = Some(PathBuf::from(
                    iter.next().ok_or("--aot-lib needs a library path")?,
                ));
            }
            "--window" => {
                let text = iter.next().ok_or("--window needs <w>x<h>")?;
                parsed.window = Some(parse_wh(text)?);
            }
            "--fullscreen" => parsed.fullscreen = true,
            "--scale" => {
                parsed.scale = iter
                    .next()
                    .ok_or("--scale needs a positive integer")?
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| "--scale needs a positive integer".to_owned())?;
            }
            "--no-audio" => parsed.no_audio = true,
            "--hold-pointer" => parsed.pointer = Some(PointerMode::Hold),
            "--lock-pointer" => parsed.pointer = Some(PointerMode::Lock),
            "--save-dir" => {
                parsed.save_dir = Some(PathBuf::from(
                    iter.next().ok_or("--save-dir needs a directory")?,
                ));
            }
            "--frames" => {
                parsed.frames = Some(
                    iter.next()
                        .ok_or("--frames needs a count")?
                        .parse::<u32>()
                        .map_err(|_| "--frames needs a non-negative integer".to_owned())?,
                );
            }
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => {
                if parsed.file.is_some() {
                    return Err("name at most one .bundle, .entc or .entapp file".into());
                }
                parsed.file = Some(PathBuf::from(other));
            }
        }
    }
    Ok(parsed)
}

fn parse_wh(text: &str) -> Result<(u32, u32), String> {
    let parts: Vec<&str> = text.split('x').collect();
    let [w, h] = parts.as_slice() else {
        return Err(format!("window size `{text}` is not <w>x<h>"));
    };
    let w = w
        .parse::<u32>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("window width `{w}` must be positive"))?;
    let h = h
        .parse::<u32>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("window height `{h}` must be positive"))?;
    Ok((w, h))
}

fn load_file(path: &Path) -> Result<Standalone, String> {
    if let Some(app) = read_trailer(path)? {
        return Ok(app);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if Standalone::has_magic(&bytes) {
        return Standalone::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()));
    }
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Entelechy")
        .to_owned();
    Ok(Standalone {
        title,
        backend: "best".into(),
        pointer: PointerMode::Free,
        window: None,
        bundle: bytes,
    })
}

fn locate_embedded() -> Result<Standalone, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    if let Some(app) = read_trailer(&exe)? {
        return Ok(app);
    }
    if let Some(dir) = exe.parent() {
        let resources = dir.join("../Resources");
        for candidate in [
            resources.join("app.entapp"),
            resources.join("scene.bundle"),
            dir.join("app.entapp"),
            dir.join("scene.bundle"),
        ] {
            if candidate.is_file() {
                return load_file(&candidate);
            }
        }
    }
    Err(format!(
        "no embedded application found in {}; pass a .bundle file or export an app with `entelechy export`",
        exe.display()
    ))
}

fn load_sidecar_aot(
    explicit: Option<&Path>,
    file: Option<&Path>,
    require_aot: bool,
) -> Result<usize, String> {
    if let Some(path) = explicit {
        return entelechy_session::register_aot_library(path);
    }
    let (default_lib, ext) = if cfg!(target_os = "macos") {
        ("libentelechy_aot.dylib", "dylib")
    } else if cfg!(target_os = "windows") {
        ("entelechy_aot.dll", "dll")
    } else {
        ("libentelechy_aot.so", "so")
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if cfg!(target_os = "macos") {
            candidates.push(dir.join("../Frameworks").join(default_lib));
        }
        if let Some(stem) = exe.file_stem().and_then(|s| s.to_str()) {
            candidates.push(dir.join(format!("{stem}.aot.{ext}")));
        }
        candidates.push(dir.join(default_lib));
    }
    let is_capsule_file = file
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("entc"));
    if !is_capsule_file
        && let Some(path) = file
        && let Some(dir) = path.parent()
    {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            candidates.push(dir.join(format!("{stem}.aot.{ext}")));
        }
        candidates.push(dir.join(default_lib));
    }
    for candidate in candidates {
        if !candidate.is_file() {
            continue;
        }
        match entelechy_session::register_aot_library(&candidate) {
            Ok(count) => return Ok(count),
            Err(why) => {
                if require_aot {
                    return Err(why);
                }
                eprintln!("warning: {why}");
                return Ok(0);
            }
        }
    }
    Ok(0)
}

fn save_slug(title: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "app".into() } else { out }
}

fn default_save_dir(title: &str) -> Option<PathBuf> {
    let slug = save_slug(title);
    if cfg!(target_os = "macos") {
        let home = std::env::var_os("HOME")?;
        return Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Entelechy")
                .join(slug)
                .join("saves"),
        );
    }
    if cfg!(target_os = "windows") {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return Some(
                PathBuf::from(appdata)
                    .join("Entelechy")
                    .join(slug)
                    .join("saves"),
            );
        }
        let profile = std::env::var_os("USERPROFILE")?;
        return Some(
            PathBuf::from(profile)
                .join("AppData")
                .join("Roaming")
                .join("Entelechy")
                .join(slug)
                .join("saves"),
        );
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        return Some(
            PathBuf::from(xdg)
                .join("entelechy")
                .join(slug)
                .join("saves"),
        );
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("entelechy")
            .join(slug)
            .join("saves"),
    )
}

struct AppHooks {
    title: String,
    badge: String,
    save_dir: Option<PathBuf>,
    warming: bool,
}

impl AppHooks {
    fn finish_warming(runner: &mut WindowRunner<Self>) {
        runner.hooks.warming = false;
        runner.play.set_stage_card(None);
        if !runner.session.save_slots().is_empty()
            && let Some(dir) = &runner.hooks.save_dir
            && let Err(why) = runner.session.allow_bundle_saves(dir)
        {
            eprintln!(
                "warning: cannot configure saves in {}: {why}",
                dir.display()
            );
        }
        runner.after_scene_switch();
        let context = runner.play.context(runner.view());
        if let Ok(report) = runner.session.evaluate(&context)
            && let Ok((width, height)) = runner.session.runtime().host().image_size(report.output)
        {
            runner.last_size = (width, height);
            runner.fit_initial_output(width, height);
        }
    }
}

impl WindowHooks for AppHooks {
    fn initial_title(&self) -> &str {
        &self.title
    }

    fn title(&self, _session: &Session) -> String {
        self.title.clone()
    }

    fn is_loading(&self) -> bool {
        self.warming
    }

    fn poll_pending(runner: &mut WindowRunner<Self>, _event_loop: &ActiveEventLoop) {
        if !runner.hooks.warming {
            return;
        }
        if !runner.session.scene_waiting() && runner.session.preparing_left() == 0 {
            Self::finish_warming(runner);
            return;
        }
        let card = loading_card(
            &runner.hooks.badge,
            &runner.hooks.title,
            &runner.session.progress(),
        );
        runner.play.set_stage_card(Some(card));
    }
}

struct BootedRunner {
    session: Session,
    play: Play,
    display: Option<Display>,
    hooks: AppHooks,
    initial_size: Option<(u32, u32)>,
}

struct RunnerBootInput {
    decoded: DecodedApp,
    backend: String,
    title: String,
    save_dir: Option<PathBuf>,
}

struct RunnerBoot {
    title: String,
    card: StageCard,
    input: Option<RunnerBootInput>,
    receiver: Option<Receiver<Result<BootedRunner, String>>>,
}

impl BootHooks<AppHooks> for RunnerBoot {
    fn initial_title(&self) -> &str {
        &self.title
    }

    fn boot_card(&self) -> StageCard {
        self.card.clone()
    }

    fn start_boot(&mut self, size: (u32, u32), scale: f32) -> Result<(), String> {
        let Some(input) = self.input.take() else {
            return Ok(());
        };
        let (boot_tx, boot_rx) = channel();
        std::thread::Builder::new()
            .name("entelechy-runner-boot".into())
            .spawn(move || {
                let outcome = (|| -> Result<BootedRunner, String> {
                    let RunnerBootInput {
                        decoded,
                        backend,
                        title,
                        save_dir,
                    } = input;
                    let loaded = open_decoded(decoded, &backend, true)?;
                    let mut session = loaded.session;
                    let warming = session.scene_waiting() || session.preparing_left() > 0;
                    if !warming
                        && !session.save_slots().is_empty()
                        && let Some(dir) = &save_dir
                        && let Err(why) = session.allow_bundle_saves(dir)
                    {
                        eprintln!(
                            "warning: cannot configure saves in {}: {why}",
                            dir.display()
                        );
                    }
                    session.give_clipboard(Box::new(SystemClipboard));
                    session.set_background(true);

                    let mut play = Play::new(clock);
                    play.set_standalone(true);
                    let badge = format!("native · {}", session.runtime().backend_name());
                    if warming {
                        play.set_stage_card(Some(loading_card(
                            &badge,
                            &title,
                            &session.progress(),
                        )));
                    }
                    let mut initial_size = None;
                    if !warming {
                        let warm_view = View {
                            window: [size.0.max(1) as f32, size.1.max(1) as f32],
                            scale: scale.max(1.0),
                            rate: 0.0,
                            queued: 0,
                        };
                        let context = play.context(warm_view);
                        if let Ok(report) = session.evaluate(&context)
                            && let Ok(size) = session.runtime().host().image_size(report.output)
                        {
                            initial_size = Some(size);
                        }
                        session.reset_state();
                    }
                    Ok(BootedRunner {
                        session,
                        play,
                        display: loaded.display,
                        hooks: AppHooks {
                            title,
                            badge,
                            save_dir,
                            warming,
                        },
                        initial_size,
                    })
                })();
                let _ = boot_tx.send(outcome);
            })
            .map_err(|error| format!("cannot start boot thread: {error}"))?;
        self.receiver = Some(boot_rx);
        Ok(())
    }

    fn poll_ready(&mut self) -> Result<Option<ReadyWindow<AppHooks>>, String> {
        let Some(receiver) = &self.receiver else {
            return Ok(None);
        };
        match receiver.try_recv() {
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err("application boot worker exited unexpectedly".to_owned())
            }
            Ok(Err(err)) => Err(err),
            Ok(Ok(booted)) => Ok(Some(ReadyWindow {
                session: booted.session,
                play: booted.play,
                display: booted.display,
                gamepad: Gamepad::open(),
                hooks: booted.hooks,
                initial_size: booted.initial_size,
            })),
        }
    }
}

enum DecodedApp {
    Capsule(Box<entelechy_session::capsule::VerifiedCapsule>),
    Bundle(Box<Bundle>),
}

fn open_decoded(
    decoded: DecodedApp,
    backend: &str,
    want_display: bool,
) -> Result<entelechy_session::LoadedBundle, String> {
    match decoded {
        DecodedApp::Capsule(verified) => {
            let policy = SandboxPolicy::zero_trust().with_saves(true);
            Session::open_verified_capsule(
                *verified,
                backend,
                Limits::default(),
                Wait::blocking(),
                want_display,
                &policy,
            )
        }
        DecodedApp::Bundle(bundle) => Session::open_bundle(
            *bundle,
            backend,
            Limits::default(),
            Wait::blocking(),
            want_display,
        ),
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match parse_args(&raw_args) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let headless = args.frames.is_some();
    let default_title = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Entelechy".to_owned());
    fatal::install_panic_hook(default_title.clone(), headless);

    let app = match &args.file {
        Some(path) => load_file(path),
        None => locate_embedded(),
    };
    let app = match app {
        Ok(app) => app,
        Err(message) => {
            let _ = fatal::report_fatal(&default_title, &message, headless);
            return ExitCode::FAILURE;
        }
    };
    let chosen_backend = args
        .backend
        .as_deref()
        .or_else(|| (!app.backend.is_empty()).then_some(app.backend.as_str()))
        .unwrap_or("best");
    if let Err(message) = load_sidecar_aot(
        args.aot_lib.as_deref(),
        args.file.as_deref(),
        chosen_backend == "aot",
    ) {
        let _ = fatal::report_fatal(&default_title, &message, headless);
        return ExitCode::FAILURE;
    }
    let app_title_hint = if app.title.is_empty() {
        default_title.as_str()
    } else {
        app.title.as_str()
    };
    let (decoded, fallback_title) = if is_capsule_bytes(&app.bundle) {
        let verified = match Capsule::verify(&app.bundle) {
            Ok(verified) => verified,
            Err(error) => {
                let _ = fatal::report_fatal(
                    app_title_hint,
                    &format!("invalid capsule: {error}"),
                    headless,
                );
                return ExitCode::FAILURE;
            }
        };
        let fallback_title = if verified.trust.title.is_empty() {
            verified.bundle.graph.name.clone()
        } else {
            verified.trust.title.clone()
        };
        (DecodedApp::Capsule(Box::new(verified)), fallback_title)
    } else {
        let bundle = match Bundle::decode(&app.bundle) {
            Ok(bundle) => bundle,
            Err(error) => {
                let _ = fatal::report_fatal(
                    app_title_hint,
                    &format!("invalid bundle: {error}"),
                    headless,
                );
                return ExitCode::FAILURE;
            }
        };
        let fallback_title = bundle.graph.name.clone();
        (DecodedApp::Bundle(Box::new(bundle)), fallback_title)
    };
    let title = if app.title.is_empty() {
        fallback_title
    } else {
        app.title.clone()
    };
    let save_dir = args.save_dir.clone().or_else(|| default_save_dir(&title));
    let window = args.window.or(app.window);

    if let Some(count) = args.frames {
        let loaded = match open_decoded(decoded, chosen_backend, false) {
            Ok(loaded) => loaded,
            Err(error) => {
                let _ = fatal::report_fatal(&title, &error, true);
                return ExitCode::FAILURE;
            }
        };
        let mut session = loaded.session;
        if !session.save_slots().is_empty()
            && let Some(dir) = &save_dir
            && let Err(why) = session.allow_bundle_saves(dir)
        {
            eprintln!(
                "warning: cannot configure saves in {}: {why}",
                dir.display()
            );
        }
        session.give_clipboard(Box::new(SystemClipboard));
        session.set_background(true);
        let mut play = Play::new(clock);
        play.set_standalone(true);

        let (w, h) = window.unwrap_or((320, 180));
        let view = View {
            window: [w as f32, h as f32],
            scale: 1.0,
            rate: 48_000.0,
            queued: 0,
        };
        let mut size = (0u32, 0u32);
        for step in 0..count.max(1) {
            match play.frame(&mut session, view) {
                Frame::Shown(shown) => {
                    if let Ok((pw, ph)) = session.runtime().host().image_size(shown.picture) {
                        size = (pw, ph);
                    }
                    if !play.confirm(&mut session) {
                        eprintln!("error: frame {step} failed: {}", play.status());
                        return ExitCode::FAILURE;
                    }
                }
                Frame::Failed => {
                    eprintln!("error: frame {step} failed: {}", play.status());
                    return ExitCode::FAILURE;
                }
                Frame::Wait => {}
            }
        }
        println!(
            "{}: ran {} frame(s) on {} ({}x{})",
            title,
            count.max(1),
            session.runtime().backend_name(),
            size.0,
            size.1
        );
        return ExitCode::SUCCESS;
    }

    let config = WindowConfig {
        scale: args.scale,
        requested: window,
        pointer_mode: args.pointer.unwrap_or(app.pointer),
        audio_allowed: !args.no_audio,
        fullscreen: args.fullscreen,
    };
    let boot = RunnerBoot {
        title: title.clone(),
        card: StageCard {
            badge: "native · starting".to_owned(),
            title: Some(title.clone()),
            progress: Some(0.06),
            failed: false,
            detail: "waking graphics device...".to_owned(),
        },
        input: Some(RunnerBootInput {
            decoded,
            backend: chosen_backend.to_owned(),
            title: title.clone(),
            save_dir,
        }),
        receiver: None,
    };
    match WindowRunner::run_booting(config, boot) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = fatal::report_fatal(&title, &error, false);
            ExitCode::FAILURE
        }
    }
}
