//! The `entelechy-player` command: a window, sound card and pads over a live
//! session. Frames, key meanings and the frame line are
//! `entelechy_stage`'s; the window loop is `entelechy_player::window`.

mod app;

use std::collections::VecDeque;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::channel;

use entelechy_player::gamepad::Gamepad;
use entelechy_player::window::{WindowConfig, WindowRunner};
use entelechy_session::Warm;
use entelechy_stage::View;
use entelechy_stage::hud::loading_card;

use app::agent::AgentSupervisor;
use app::cli::{Target, USAGE, parse};
use app::dev_hooks::DevHooks;
use app::stage::StageEnv;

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
    #[cfg(feature = "studio")]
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
        #[cfg(feature = "studio")]
        {
            stdio_serving = true;
        }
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
    let stage_name = if !options.extra_worlds.is_empty() {
        format!("multiverse · {} worlds", options.extra_worlds.len() + 1)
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
    let stage = StageEnv {
        warm: Arc::new(warm),
        backend_name,
        base_options: options.session,
        organ_dirs: options.organs,
        serve: options.serve,
        listen_bound,
        show_while_building: options.show_while_building,
    };

    // Start background scene/capsule compilation BEFORE opening gamepads,
    // event loop, native window, and GPU swapchain presenter so Kernel sync
    // overlaps window bring-up instead of sitting idle behind it.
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
            options.extra_worlds.clone(),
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
        empty_stage = false;
        loading = Some(pending);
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

    let (session, play) = if let Some(pending) = &loading {
        let (session, mut play) = match stage.open_placeholder(false) {
            Ok(opened) => opened,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::FAILURE;
            }
        };
        let card = loading_card(&stage.badge(), &pending.title, &pending.progress);
        play.set_stage_card(Some(card));
        (session, play)
    } else {
        match stage.open_empty(false) {
            Ok(opened) => opened,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::FAILURE;
            }
        }
    };

    let hooks = DevHooks {
        stage,
        empty_stage,
        loading,
        pending_open: None,
        requests,
        requests_tx,
        #[cfg(feature = "studio")]
        stdio_serving,
        origins: options.origins,
        #[cfg(feature = "studio")]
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
        studio_mounted: !options.minimal,
        fullscreen: options.fullscreen,
    };
    let mut runner = WindowRunner::new(session, play, display, gamepad, config, hooks);
    #[cfg(feature = "studio")]
    if options.serve && !options.minimal {
        runner
            .inspector_mut()
            .open_tab(entelechy_player::inspector::InspectorTab::Session);
    }
    runner.say();
    runner.run()
}
