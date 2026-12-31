//! The `entelechy-player` command: a window, sound card and pads over a live
//! session. Frames, key meanings and the frame line are
//! `entelechy_stage`'s; the window loop is `entelechy_player::window`.

mod app;

use std::collections::VecDeque;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use entelechy_gpu::present::Display;
use entelechy_player::gamepad::Gamepad;
use entelechy_player::window::{BootHooks, ReadyWindow, WindowConfig, WindowRunner, clock};
use entelechy_protocol::shell::ShellBridge;
use entelechy_session::{Disk, Session, Warm};
use entelechy_stage::hud::{StageCard, loading_card};
use entelechy_stage::{Placement, Play, View};

use app::agent::AgentSupervisor;
use app::cli::{Options, Target, USAGE, discover_packages, parse};
use app::dev_hooks::{DevHooks, ShellHost};
use app::stage::StageEnv;

struct BootedPlayer {
    session: Session,
    play: Play,
    display: Option<Display>,
    stage: StageEnv,
    empty_stage: bool,
    loading: Option<app::stage::PendingLoad>,
    folder: Vec<String>,
    folder_allow: Vec<String>,
    shell: Option<ShellHost>,
    banner_shown: bool,
}

struct PlayerBootInput {
    options: Options,
    initial_target: Target,
    stage_name: String,
    listen_bound: Option<String>,
}

struct PlayerBoot {
    initial_title: String,
    card: StageCard,
    input: Option<PlayerBootInput>,
    requests: Option<Receiver<entelechy_protocol::Incoming>>,
    agent_supervisor: Option<AgentSupervisor>,
    receiver: Option<Receiver<Result<BootedPlayer, String>>>,
}

impl BootHooks<DevHooks> for PlayerBoot {
    fn initial_title(&self) -> &str {
        &self.initial_title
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
            .name("entelechy-boot".into())
            .spawn(move || {
                let outcome = (|| -> Result<BootedPlayer, String> {
                    let PlayerBootInput {
                        options,
                        initial_target,
                        stage_name,
                        listen_bound,
                    } = input;
                    let backend = options.session.backend.as_deref().unwrap_or("best");
                    let (warm, display, passed_over) = Warm::open_for_window(
                        backend,
                        options.session.limits,
                        entelechy_gpu::Wait::blocking(),
                    )?;
                    let backend_name = warm.runtime().backend_name();
                    let listen_label = if options.serve {
                        Some(listen_bound.as_deref().unwrap_or("stdin/stdout"))
                    } else {
                        None
                    };
                    let banner_shown = entelechy_session::banner::print_stderr(
                        &entelechy_session::banner::BannerInfo {
                            mode: if options.serve {
                                "player · serve"
                            } else {
                                "player"
                            },
                            version: env!("CARGO_PKG_VERSION"),
                            backend: Some(backend_name),
                            listen: listen_label,
                            stage: Some(&stage_name),
                        },
                    );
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

                    let mut empty_stage = true;
                    let mut loading = None;
                    if !matches!(initial_target, Target::EmptyStage) {
                        let initial_view = View {
                            window: [size.0.max(1) as f32, size.1.max(1) as f32],
                            scale: scale.max(1.0),
                            rate: 0.0,
                            queued: 0,
                        };
                        let pending = stage.spawn_load(
                            initial_target,
                            options.extra_worlds,
                            true,
                            false,
                            initial_view,
                            None,
                        )?;
                        empty_stage = false;
                        loading = Some(pending);
                    }

                    let (session, play) = if let Some(pending) = &loading {
                        let (session, mut play) = stage.open_placeholder(false)?;
                        let card = loading_card(&stage.badge(), &pending.title, &pending.progress);
                        play.set_stage_card(Some(card));
                        (session, play)
                    } else {
                        stage.open_empty(false)?
                    };

                    let shell = if let Some(shell_path) = options.shell {
                        let opened = match std::fs::read(&shell_path) {
                            Ok(bytes) if entelechy_session::capsule::is_capsule_bytes(&bytes) => {
                                ShellBridge::open_capsule_on_warm(
                                    &stage.warm,
                                    &bytes,
                                    &entelechy_session::capsule::SandboxPolicy::default(),
                                )
                                .map(|bridge| {
                                    let badge = bridge
                                        .session()
                                        .capsule_trust()
                                        .map(|t| {
                                            format!(
                                                "{} · ent://{}",
                                                t.badge_label(),
                                                t.world_hash_short()
                                            )
                                        })
                                        .unwrap_or_else(|| "capsule".to_owned());
                                    (
                                        bridge,
                                        format!(
                                            "shell capsule mounted: {} ({badge}, F12 to toggle)",
                                            shell_path.display()
                                        ),
                                    )
                                })
                            }
                            _ => {
                                let shell_packages = discover_packages(
                                    &stage.base_options.packages,
                                    Some(&shell_path),
                                );
                                let shell_store = Arc::new(Disk::with_packages(shell_packages));
                                ShellBridge::open_on_warm(
                                    &stage.warm,
                                    shell_store,
                                    &shell_path,
                                    None,
                                )
                                .map(|bridge| {
                                    (
                                        bridge,
                                        format!(
                                            "shell mounted: {} (F12 to toggle)",
                                            shell_path.display()
                                        ),
                                    )
                                })
                            }
                        };
                        match opened {
                            Ok((bridge, banner)) => {
                                let mut shell_play = Play::new(clock);
                                shell_play.set_standalone(true);
                                shell_play.landed(
                                    Some(Placement {
                                        x: 0,
                                        y: 0,
                                        width: size.0.max(1),
                                        height: size.1.max(1),
                                    }),
                                    (size.0.max(1), size.1.max(1)),
                                );
                                eprintln!("{banner}");
                                Some(ShellHost {
                                    bridge,
                                    play: shell_play,
                                })
                            }
                            Err(err) => {
                                eprintln!("shell load failed ({}): {err}", shell_path.display());
                                None
                            }
                        }
                    } else {
                        None
                    };

                    Ok(BootedPlayer {
                        session,
                        play,
                        display,
                        stage,
                        empty_stage,
                        loading,
                        folder: options.folder,
                        folder_allow: options.folder_allow,
                        shell,
                        banner_shown,
                    })
                })();
                let _ = boot_tx.send(outcome);
            })
            .map_err(|error| format!("cannot start boot thread: {error}"))?;
        self.receiver = Some(boot_rx);
        Ok(())
    }

    fn poll_ready(&mut self) -> Result<Option<ReadyWindow<DevHooks>>, String> {
        let Some(receiver) = &self.receiver else {
            return Ok(None);
        };
        match receiver.try_recv() {
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err("runtime boot worker exited unexpectedly".to_owned())
            }
            Ok(Err(err)) => Err(err),
            Ok(Ok(booted)) => {
                let gamepad = Gamepad::open();
                if !booted.banner_shown || gamepad.as_ref().is_some_and(|p| p.connected() > 0) {
                    eprintln!(
                        "gamepad: {}",
                        match &gamepad {
                            Some(pad) if pad.connected() > 0 =>
                                "connected, mapped to arrows, Z, X, Enter",
                            Some(_) =>
                                "none connected; a pad plugged in later maps to arrows, Z, X, Enter",
                            None => "unavailable",
                        }
                    );
                }
                let hooks = DevHooks {
                    stage: booted.stage,
                    empty_stage: booted.empty_stage,
                    loading: booted.loading,
                    pending_open: None,
                    requests: self.requests.take(),
                    pending_watches: Vec::new(),
                    agent_supervisor: self.agent_supervisor.take(),
                    deferred: VecDeque::new(),
                    answers: entelechy_protocol::Answers::new(),
                    folder: booted.folder,
                    folder_allow: booted.folder_allow,
                    shell: booted.shell,
                    shell_swapped: false,
                };
                Ok(Some(ReadyWindow {
                    session: booted.session,
                    play: booted.play,
                    display: booted.display,
                    gamepad,
                    hooks,
                    initial_size: None,
                }))
            }
        }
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
        if let Err(error) = entelechy_protocol::stdin_into(sender) {
            eprintln!("error: cannot read standard input: {error}");
            return ExitCode::FAILURE;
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
            Target::Replay(replay) => entelechy_session::banner::stage_label(&replay.scene),
        }
    };
    let boot_title = if !options.extra_worlds.is_empty() {
        Some(format!(
            "Multiverse ({} worlds)",
            options.extra_worlds.len() + 1
        ))
    } else {
        initial_target.display_title()
    };
    let initial_window_title = match (&boot_title, &listen_bound) {
        (Some(title), Some(bound)) => format!("Entelechy Player: {title} — {bound}"),
        (Some(title), None) => format!("Entelechy Player: {title}"),
        (None, Some(bound)) => format!("Entelechy Player — {bound}"),
        (None, None) => "Entelechy Player".to_owned(),
    };
    let boot_badge = match &listen_bound {
        Some(bound) => format!("live · {bound}"),
        None => "native · starting".to_owned(),
    };
    let boot_card = StageCard {
        badge: boot_badge,
        title: boot_title,
        progress: Some(0.06),
        failed: false,
        detail: "waking graphics device...".to_owned(),
    };

    let config = WindowConfig {
        scale: options.scale,
        requested: options.window,
        pointer_mode: options.pointer_mode,
        audio_allowed: !options.no_audio,
        fullscreen: options.fullscreen,
    };
    let boot = PlayerBoot {
        initial_title: initial_window_title,
        card: boot_card,
        input: Some(PlayerBootInput {
            options,
            initial_target,
            stage_name,
            listen_bound,
        }),
        requests,
        agent_supervisor,
        receiver: None,
    };
    match WindowRunner::run_booting(config, boot) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}
