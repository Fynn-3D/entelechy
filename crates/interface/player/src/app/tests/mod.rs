use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_kernel::Progress;
use entelechy_session::Warm;
use entelechy_stage::hud::loading_card;

use super::cli::{
    ExtraWorld, Target, branch_name_for_extra, branch_name_for_scene, discover_packages, parse,
    resolve_path_target, resolve_spec_target,
};
use super::stage::StageEnv;

#[test]
fn parses_zero_argument_empty_stage() {
    let options = parse(&[]).expect("zero args parse cleanly");
    assert!(options.session.scene.is_none());
    assert!(options.replay.is_none());
    assert!(!options.fullscreen);

    let fs_options = parse(&["--fullscreen".to_owned()]).expect("--fullscreen parses cleanly");
    assert!(fs_options.fullscreen);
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
    let view = entelechy_stage::View {
        window: [960.0, 540.0],
        scale: 2.0,
        rate: 0.0,
        queued: 0,
    };
    assert!(matches!(
        play.frame(&mut session, view),
        entelechy_stage::Frame::Wait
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
    let rendered = entelechy_stage::hud::stage_card(&card0, 2);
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
    assert_eq!(opts.extra_worlds.len(), 1);
    assert!(matches!(
        &opts.extra_worlds[0],
        ExtraWorld::Scene(p) if p.ends_with("text/scene.esn")
    ));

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
    let opts_url = parse(std::slice::from_ref(&url)).expect("https:// capsule URL parses cleanly");
    assert_eq!(opts_url.capsule.as_deref(), Some(url.as_str()));

    assert!(matches!(
        resolve_spec_target(&ent),
        Ok(Target::Capsule { ref spec, .. }) if spec == &ent
    ));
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

#[test]
fn player_usage_documents_multiverse_stage_and_entc_capsules() {
    let usage = crate::USAGE;
    assert!(usage.contains("Multiverse Stage"));
    assert!(usage.contains("<scene.esn|world.entc>"));
    assert!(usage.contains("chooses a .esn scene, .entc capsule"));
    assert!(usage.contains("dropping a .esn, .entc, .replay"));
}

#[test]
fn parses_multiple_entc_capsules_and_mixed_worlds_for_multiverse_stage() {
    let dir = std::env::temp_dir().join(format!("entelechy-player-mv-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cap_a = dir.join("01_snake.entc");
    let cap_b = dir.join("02_breakout.entc");
    let cap_c = dir.join("03_pong.entc");
    std::fs::write(&cap_a, b"stub").unwrap();
    std::fs::write(&cap_b, b"stub").unwrap();
    std::fs::write(&cap_c, b"stub").unwrap();

    let logo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/logo/scene.esn")
        .display()
        .to_string();

    let opts = parse(&[
        cap_a.display().to_string(),
        cap_b.display().to_string(),
        cap_c.display().to_string(),
    ])
    .expect("multi-.entc CLI parses cleanly");
    assert!(opts.session.scene.is_none());
    assert_eq!(opts.capsule.as_deref(), Some(cap_a.to_str().unwrap()));
    assert_eq!(
        opts.extra_worlds,
        vec![
            ExtraWorld::Capsule(cap_b.display().to_string()),
            ExtraWorld::Capsule(cap_c.display().to_string()),
        ]
    );

    let mixed_a = parse(&[logo.clone(), cap_b.display().to_string()]).expect("esn + entc parses");
    assert!(mixed_a.session.scene.is_some());
    assert!(mixed_a.capsule.is_none());
    assert_eq!(
        mixed_a.extra_worlds,
        vec![ExtraWorld::Capsule(cap_b.display().to_string())]
    );

    let mixed_b = parse(&[cap_a.display().to_string(), logo.clone()]).expect("entc + esn parses");
    assert!(mixed_b.session.scene.is_none());
    assert_eq!(mixed_b.capsule.as_deref(), Some(cap_a.to_str().unwrap()));
    assert!(matches!(
        mixed_b.extra_worlds.as_slice(),
        [ExtraWorld::Scene(p)] if p.ends_with("logo/scene.esn")
    ));

    let ent = format!("ent://{}", "ab".repeat(32));
    let url = "https://worlds.example.org/arcade/demo.entc?v=1".to_owned();
    let remote = parse(&[ent.clone(), url.clone()]).expect("remote multi-capsule parses");
    assert_eq!(remote.capsule.as_deref(), Some(ent.as_str()));
    assert_eq!(remote.extra_worlds, vec![ExtraWorld::Capsule(url.clone())]);

    let used = vec!["main".to_owned()];
    assert_eq!(
        branch_name_for_extra(&ExtraWorld::Capsule(cap_b.display().to_string()), &used),
        "02_breakout"
    );
    assert_eq!(
        branch_name_for_extra(&ExtraWorld::Capsule(ent), &used),
        "ent_abababababab"
    );
    assert_eq!(
        branch_name_for_extra(&ExtraWorld::Capsule(url), &used),
        "demo"
    );

    let err = parse(&[
        "--organ".to_owned(),
        "dummy".to_owned(),
        logo,
        cap_a.display().to_string(),
    ])
    .err()
    .expect("multiple worlds + --organ must fail");
    assert!(err.contains("--organ"), "unexpected error: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stage_loads_multiple_signed_entc_capsules_onto_multiverse_stage() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-player-mv-stage-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let write_signed_capsule = |stem: &str, title: &str, rgb: &str, seed: u8| -> PathBuf {
        let proj = dir.join(stem);
        std::fs::create_dir_all(&proj).unwrap();
        let esn = proj.join("scene.esn");
        std::fs::write(
            &esn,
            format!(
                "node p: kernel {{\n\
                    requires {{ field.write; }}\n\
                    output picture: Image;\n\
                    domain = vec2(16, 16);\n\
                    compute {{ return vec4({rgb}, 1.0); }}\n\
                }}\n\
                output picture <- p.picture;\n"
            ),
        )
        .unwrap();
        let opts = entelechy_session::SessionOptions {
            scene: Some(esn),
            backend: Some("cpu".to_owned()),
            ..Default::default()
        };
        let mut s = opts.open("cpu").expect("open temp scene");
        let _ = s.sync();
        let kp = entelechy_session::pq::PqKeyPair::from_seed(
            entelechy_session::pq::SuiteId::MlDsa65,
            &[seed; 48],
        );
        let cap = s
            .pack_capsule(Some(title), None, true, true, Vec::new(), &kp)
            .expect("pack capsule");
        let out = dir.join(format!("{stem}.entc"));
        std::fs::write(&out, cap.encode()).unwrap();
        out
    };

    let cap1 = write_signed_capsule("01_alpha", "Alpha World", "0.9, 0.2, 0.1", 0x51);
    let cap2 = write_signed_capsule("02_beta", "Beta World", "0.1, 0.3, 0.9", 0x52);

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
    let view = entelechy_stage::View {
        window: [256.0, 256.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let pending = stage
        .spawn_load(
            Target::Capsule {
                spec: cap1.display().to_string(),
                fork_mode: None,
            },
            vec![ExtraWorld::Capsule(cap2.display().to_string())],
            true,
            false,
            view,
            None,
        )
        .expect("spawn_load multi-capsule");
    let mut loaded = pending
        .receiver
        .recv()
        .expect("loader thread replied")
        .expect("multi-capsule load succeeded");

    assert!(loaded.session.stage_is_active());
    assert_eq!(loaded.session.stage_tile_count(), 2);
    assert_eq!(
        loaded.session.capsule_trust().map(|t| t.title.as_str()),
        Some("Alpha World")
    );
    loaded.session.stage_focus_index(1).expect("focus tile 1");
    assert_eq!(
        loaded.session.capsule_trust().map(|t| t.title.as_str()),
        Some("Beta World")
    );

    let ctx = entelechy_kernel::Context::default();
    let frame = loaded
        .session
        .evaluate_stage_frame(&ctx, &ctx, 256, 256, 1.0);
    assert_eq!(frame.tiles.len(), 2);
    assert!(
        frame
            .tiles
            .iter()
            .all(|t| t.error.is_none() && t.picture.is_some())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn placeholder_stage_renders_loading_card_without_compiling_empty_stage() {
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
    let (mut session, mut play) = stage.open_placeholder(false).unwrap();
    assert!(
        session.graph().is_none(),
        "placeholder skips compiling EMPTY_STAGE void Kernel"
    );
    let progress = Progress::default();
    play.set_stage_card(Some(loading_card(&stage.badge(), "megacity", &progress)));
    let view = entelechy_stage::View {
        window: [960.0, 540.0],
        scale: 2.0,
        rate: 0.0,
        queued: 0,
    };
    assert!(matches!(
        play.frame(&mut session, view),
        entelechy_stage::Frame::Wait
    ));
    let panel = play.panel().expect("loading card rendered on placeholder");
    assert!(panel.centered);
    assert!(
        !play.resting(),
        "active loading card keeps redrawing while progress advances"
    );
}

#[test]
fn standalone_empty_stage_skips_compiling_void_kernel_and_rests() {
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
    assert!(
        session.graph().is_none(),
        "standalone zero-arg empty stage skips compiling EMPTY_STAGE"
    );
    let view = entelechy_stage::View {
        window: [960.0, 540.0],
        scale: 2.0,
        rate: 0.0,
        queued: 0,
    };
    assert!(matches!(
        play.frame(&mut session, view),
        entelechy_stage::Frame::Wait
    ));
    let panel = play.panel().expect("centered Entelechy card is rendered");
    assert!(panel.centered);
    assert!(
        play.resting(),
        "standalone empty stage settles to 0 Hz resting quiescence immediately"
    );
}

#[test]
fn parses_shell_flag_for_file_and_directory_and_refuses_missing() {
    let logo_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../examples/logo");
    let logo_file = logo_dir.join("scene.esn");

    let by_file = parse(&[
        logo_file.display().to_string(),
        "--shell".to_owned(),
        logo_file.display().to_string(),
    ])
    .expect("--shell with .esn file parses");
    assert_eq!(by_file.shell.as_deref(), Some(logo_file.as_path()));

    let by_dir = parse(&["--shell".to_owned(), logo_dir.display().to_string()])
        .expect("--shell with project directory resolves scene.esn");
    assert_eq!(by_dir.shell.as_deref(), Some(logo_file.as_path()));

    let missing = parse(&[
        "--shell".to_owned(),
        "no_such_shell_dir_12345.esn".to_owned(),
    ])
    .err()
    .expect("missing --shell path must fail");
    assert!(missing.contains("--shell"), "unexpected error: {missing}");
}
