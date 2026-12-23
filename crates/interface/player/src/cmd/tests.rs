use super::*;
use entelechy_kernel::Value;
use entelechy_session::play::Play;
use entelechy_session::{Session, UniverseSpawnRequest};

fn test_session() -> Session {
    let simple = "\
param gain: Float = 1.0;
node zero: Grid<Float> { domain = vec2(8, 8); }
node acc: kernel {
    requires { field.read; field.write; }
    input prev: Grid<Float> <~ acc.result from zero.result;
    param gain: Float = gain;
    output result: Grid<Float>;
    compute { return sample(prev) + gain; }
}
node pic: kernel {
    requires { field.read; field.write; }
    input a: Grid<Float> <- acc.result;
    output result: Image;
    compute {
        let v = clamp(sample(a) * 0.05, 0.0, 1.0);
        return vec4(v, 0.3, 0.6, 1.0);
    }
}
output result <- pic.result;
";
    let store = std::sync::Arc::new(entelechy_session::Memory::default());
    entelechy_session::Store::write(
        store.as_ref(),
        std::path::Path::new("scene.esn"),
        simple.as_bytes(),
    )
    .unwrap();
    let runtime = Session::runtime_for("jit", Default::default()).expect("jit runtime");
    let mut session = Session::open_in(store, std::path::Path::new("scene.esn"), None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "test scene failed: {events:?}");
    session
}

#[test]
fn tokenize_preserves_quoted_paths_and_labels() {
    assert_eq!(
        tokenize("fork dig/v2 main gain=2.5"),
        vec!["fork", "dig/v2", "main", "gain=2.5"]
    );
    assert_eq!(
        tokenize("commit \"first milestone\" "),
        vec!["commit", "first milestone"]
    );
}

#[test]
fn command_palette_drives_fork_pagination_sleep_diff_and_param() {
    let mut session = test_session();
    let mut play = Play::new(|| 0.0);
    let mut pal = CommandPalette::default();

    // Spawn 6 branches via `:fork` and verify layout + pagination + sleep + param.
    pal.open();
    assert!(pal.is_open());
    assert_eq!(
        pal.execute_line("fork dig/a main gain=2.0".into(), &mut session, &mut play),
        CommandOutcome::Handled
    );
    assert!(!pal.is_open(), "action commands close palette with toast");
    assert!(pal.active_toast().is_some());

    for name in ["dig/b", "dig/c", "dig/d", "dig/e"] {
        pal.execute_line(format!("fork {name} main"), &mut session, &mut play);
    }
    pal.execute_line("stage all".into(), &mut session, &mut play);
    pal.execute_line("layout 1".into(), &mut session, &mut play);
    assert_eq!(session.stage_status().page_size, 1);
    assert_eq!(session.stage_status().total_pages, 6);
    pal.execute_line("layout 2".into(), &mut session, &mut play);
    let st = session.stage_status();
    assert_eq!(st.total_branches, 6);
    assert_eq!(st.page_size, 2);
    assert_eq!(st.total_pages, 3);
    assert_eq!(st.page, 0);

    pal.execute_line("page next".into(), &mut session, &mut play);
    assert_eq!(session.stage_status().page, 1);

    // Fuzzy direct branch jump across pages.
    pal.execute_line("dig/e".into(), &mut session, &mut play);
    let st2 = session.stage_status();
    assert_eq!(st2.focused_branch.as_deref(), Some("dig/e"));
    assert_eq!(st2.page, 2);

    // Inspect commands stay open with rows.
    pal.open();
    pal.execute_line("ls".into(), &mut session, &mut play);
    assert!(pal.is_open());
    assert!(pal.render_panel(&session, 1280, 720, 2).is_some());

    // Param mutation and sleep work cleanly.
    pal.execute_line("param gain 4.5".into(), &mut session, &mut play);
    assert_eq!(session.params().get("gain"), Some(&Value::Float(4.5)));
    pal.execute_line("sleep".into(), &mut session, &mut play);

    // Tab autocomplete on commands and branch names.
    pal.open();
    pal.insert_text("fo");
    pal.complete(&session);
    assert!(
        pal.input.starts_with("focus ") || pal.input.starts_with("fork "),
        "expected Tab completion, got `{}`",
        pal.input
    );

    // Inspection commands: diff, tree, mem, help, and open path routing.
    pal.execute_line("diff main dig/a".into(), &mut session, &mut play);
    assert!(pal.is_open());
    pal.execute_line("tree".into(), &mut session, &mut play);
    assert!(pal.is_open());
    pal.execute_line("mem".into(), &mut session, &mut play);
    assert!(pal.is_open());
    pal.execute_line("help".into(), &mut session, &mut play);
    assert!(pal.is_open());
    assert_eq!(
        pal.execute_line("open examples/voxel".into(), &mut session, &mut play),
        CommandOutcome::OpenPath(PathBuf::from("examples/voxel"))
    );

    // Atom Pen command palette controls (`:pen`).
    pal.execute_line("pen gold".into(), &mut session, &mut play);
    assert!(play.pen_active());
    assert_eq!(
        play.pen_color(),
        entelechy_session::play::attention::PenColor::Gold
    );
    let pt =
        entelechy_session::play::attention::AttentionPoint::from_output(4.0, 4.0, (8, 8), true);
    play.pen_begin_at(pt, Some("dig/e".into()));
    let _ = play.pen_end();
    assert_eq!(play.attention().strokes().len(), 1);
    pal.execute_line("pen undo".into(), &mut session, &mut play);
    assert!(play.attention().strokes().is_empty());
    pal.execute_line("pen off".into(), &mut session, &mut play);
    assert!(!play.pen_active());

    // Merge + drop + quit.
    pal.execute_line("merge dig/a main".into(), &mut session, &mut play);
    pal.execute_line("drop dig/b".into(), &mut session, &mut play);
    assert_eq!(
        pal.execute_line("quit".into(), &mut session, &mut play),
        CommandOutcome::Quit
    );
}

#[cfg(feature = "documents")]
#[test]
fn command_palette_trust_and_fork_on_verified_pq_capsule() {
    use entelechy_session::Store;
    use entelechy_session::capsule::SandboxPolicy;
    use entelechy_session::pq::{PqKeyPair, SuiteId};
    use std::sync::Arc;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/cmd_pq/scene.esn");
    let kern = PathBuf::from("/virtual/cmd_pq/kernels/k.ent");
    mem.write(
            &kern,
            b"kernel cmdpq.k@1 {\n  requires { field.write; }\n  output out: Image;\n  compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n}\n",
        )
        .unwrap();
    mem.write(
            &root,
            b"use \"kernels/k.ent\";\nnode n: cmdpq.k@1 { domain = vec2(4, 4); }\noutput main <- n.out;\n",
        )
        .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut src_session = Session::open_in(mem, &root, None, built.runtime);
    let _ = src_session.sync();
    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x99; 48]);
    let capsule = src_session
        .pack_capsule(Some("PQ Cmd Test"), None, true, true, Vec::new(), &kp)
        .unwrap();
    let wire = capsule.encode();

    let mut loaded = Session::open_capsule(
        &wire,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .unwrap();
    let mut play = Play::new(|| 0.0);
    let mut pal = CommandPalette::default();

    // `:trust` opens inspect rows showing verified NIST FIPS 204 provenance.
    pal.open();
    assert_eq!(
        pal.execute_line("trust".into(), &mut loaded.session, &mut play),
        CommandOutcome::Handled
    );
    assert!(pal.is_open());
    let rows = pal.output_rows.as_ref().expect("trust rows");
    assert!(
        rows.iter()
            .any(|r| r.primary == "signature" && r.detail.contains("NIST FIPS 204"))
    );
    assert!(
        rows.iter()
            .any(|r| r.primary == "sandbox" && r.detail.contains("zero-trust"))
    );
    assert!(pal.render_panel(&loaded.session, 1280, 720, 2).is_some());

    // `:capsule` is refused while viewing a read-only capsule until forked.
    pal.open();
    assert_eq!(
        pal.execute_line(
            "capsule child.entc key.pqkey".into(),
            &mut loaded.session,
            &mut play
        ),
        CommandOutcome::Handled
    );
    assert!(
        pal.feedback
            .as_ref()
            .is_some_and(|(msg, is_err)| *is_err && msg.contains(":fork")),
        "expected :fork hint, got {:?}",
        pal.feedback
    );

    // `:fork my-remix` emits ForkCapsule so WindowRunner switches into live overlay.
    assert_eq!(
        pal.execute_line("fork my-remix".into(), &mut loaded.session, &mut play),
        CommandOutcome::ForkCapsule(Some("my-remix".into()))
    );

    // Once forked into a live editable session, `:capsule` emits PackCapsule
    // and `:trust` surfaces the parent lineage and re-sign action.
    let parent_hash = loaded.session.capsule_trust().unwrap().world_hash;
    src_session.set_forked_from(Some(parent_hash));
    pal.open();
    assert_eq!(
        pal.execute_line("trust".into(), &mut src_session, &mut play),
        CommandOutcome::Handled
    );
    let fork_rows = pal.output_rows.as_ref().expect("fork trust rows");
    assert!(fork_rows.iter().any(|r| r.primary == "forked-from"));
    assert!(fork_rows.iter().any(|r| r.primary == "re-sign"));

    assert_eq!(
        pal.execute_line(
            "capsule remix.entc creator.pqkey My Remix".into(),
            &mut src_session,
            &mut play
        ),
        CommandOutcome::PackCapsule {
            out: PathBuf::from("remix.entc"),
            key: PathBuf::from("creator.pqkey"),
            title: Some("My Remix".into()),
        }
    );

    // Swapped extensions produce a crisp error rather than failing later.
    pal.open();
    assert_eq!(
        pal.execute_line(
            "capsule creator.pqkey remix.entc".into(),
            &mut src_session,
            &mut play
        ),
        CommandOutcome::Handled
    );
    assert!(
        pal.feedback
            .as_ref()
            .is_some_and(|(msg, is_err)| *is_err && msg.contains(".entc"))
    );
}

#[cfg(feature = "documents")]
#[test]
fn command_palette_data_lists_previews_and_completes_csv_inputs() {
    use entelechy_session::Store;
    use std::sync::Arc;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/data_cmd/scene.esn");
    let csv = PathBuf::from("/virtual/data_cmd/data/stats.csv");
    mem.write(&csv, b"hp,atk\n100,12\n250,35\n").unwrap();
    mem.write(
            &root,
            b"struct Stat { hp: Int; atk: Int; }\n\
              input stats: Rows<Stat> = \"data/stats.csv\";\n\
              node n: kernel {\n\
                requires { field.read; field.write; }\n\
                input s: Rows<Stat> <- stats;\n\
                output out: Image;\n\
                domain = vec2(2, 2);\n\
                compute { let v = clamp(float(at(s, 0).hp) / 255.0, 0.0, 1.0); return vec4(v, 0.2, 0.3, 1.0); }\n\
              }\n\
              output result <- n.out;\n",
        )
        .unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "data scene failed: {events:?}");

    let mut play = Play::new(|| 0.0);
    let mut pal = CommandPalette::default();

    // `:data` lists declared editable data inputs in SESSION console and F1 palette.
    let listed = pal.execute_for_console(":data", &mut session, &mut play);
    assert!(
        listed
            .lines
            .iter()
            .any(|(l, err)| !*err && l.contains("data/stats.csv")),
        "expected data/stats.csv in `:data` output: {:?}",
        listed.lines
    );

    // `:data stats.csv` previews numbered rows (`L1:`, `L2:`, `L3:`).
    let preview = pal.execute_for_console(":data stats.csv", &mut session, &mut play);
    assert!(
        preview
            .lines
            .iter()
            .any(|(l, err)| !*err && l.contains("L1: hp,atk")),
        "expected L1 header preview: {:?}",
        preview.lines
    );
    assert!(
        preview
            .lines
            .iter()
            .any(|(l, err)| !*err && l.contains("L3: 250,35")),
        "expected L3 row preview: {:?}",
        preview.lines
    );

    // Autocomplete after `data ` suggests `data data/stats.csv`.
    let sug = pal.suggest_with_agents("data ", &session, &[]);
    assert!(
        sug.iter().any(|r| r.primary == "data data/stats.csv"),
        "expected autocomplete for data/stats.csv: {sug:?}"
    );

    // Live node Typed Field inspection (`:data n`) and baking (`:bake n data/baked.field`).
    let ctx = entelechy_kernel::Context::default();
    session.evaluate(&ctx).unwrap();
    let node_view = pal.execute_for_console(":data n", &mut session, &mut play);
    assert!(
        node_view
            .lines
            .iter()
            .any(|(l, err)| !*err && l.contains("Grid(2x2)") && l.contains("node n.out")),
        "expected Typed Field node summary: {:?}",
        node_view.lines
    );
    let baked = pal.execute_for_console(":bake n data/baked.field", &mut session, &mut play);
    assert!(
        baked
            .lines
            .iter()
            .any(|(l, err)| !*err && l.contains("baked n -> data/baked.field")),
        "expected bake confirmation: {:?}",
        baked.lines
    );
    let bake_sug = pal.suggest_with_agents("bake ", &session, &[]);
    assert!(
        bake_sug.iter().any(|r| r.primary == "bake n data/n.field"),
        "expected bake autocomplete: {bake_sug:?}"
    );
}

#[cfg(feature = "documents")]
#[test]
fn command_palette_lock_and_adopt_roundtrip() {
    use entelechy_session::Store;
    use std::path::Path;
    use std::sync::Arc;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/lock_cmd/scene.esn");
    mem.write(
        &root,
        b"param gain: Float = 0.25;\n\
              node paint: kernel {\n\
                requires { field.write; time.read; }\n\
                param g: Float = gain;\n\
                output result: Image;\n\
                domain = vec2(16, 16);\n\
                compute { return vec4(clamp(g + 0.1 * time(), 0.0, 1.0), 0.3, 0.5, 1.0); }\n\
              }\n\
              output result <- paint.result;\n",
    )
    .unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(Arc::clone(&mem) as Arc<dyn Store>, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "lock scene failed: {events:?}");

    let mut play = Play::new(|| 0.0);
    let mut pal = CommandPalette::default();

    // Override live param, then one-click `:lock smoke`.
    let tuned = pal.execute_for_console(":param gain 0.6", &mut session, &mut play);
    assert!(tuned.lines.iter().all(|(_, err)| !*err));

    let locked = pal.execute_for_console(":lock smoke", &mut session, &mut play);
    assert!(
        locked.lines.iter().any(|(l, err)| !*err
            && l.contains("locked tests/smoke.replay")
            && l.contains("verified")),
        "expected verified lock confirmation: {:?}",
        locked.lines
    );

    // The locked replay lives in the active store, parses, includes the live param,
    // and is discovered by `project_documents` (so `:save` & `:capsule` carry it).
    let replay_path = PathBuf::from("/virtual/lock_cmd/tests/smoke.replay");
    let text =
        String::from_utf8(mem.read(&replay_path).expect("tests/smoke.replay written")).unwrap();
    assert!(
        text.contains("scene ../scene.esn"),
        "missing scene directive:\n{text}"
    );
    assert!(
        text.contains("param gain 0.6"),
        "missing overridden param:\n{text}"
    );
    assert!(
        text.contains("expect "),
        "missing pixel/count checks:\n{text}"
    );
    let snap = session.project_documents(false).unwrap();
    assert!(
        snap.documents
            .iter()
            .any(|d| d.relative == "tests/smoke.replay"),
        "project_documents must include locked replay"
    );

    // Verify replay runs cleanly from scratch via `replay::run_in`.
    let parsed =
        entelechy_session::replay::parse(&text, Path::new("/virtual/lock_cmd/tests")).unwrap();
    let verify_rt = Session::runtime_for("cpu", Default::default()).unwrap();
    let outcome =
        entelechy_session::replay::run_in(&parsed, Arc::clone(&mem) as Arc<dyn Store>, verify_rt)
            .unwrap();
    assert!(
        outcome.failures.is_empty(),
        "replay failures: {:?}",
        outcome.failures
    );
    assert!(
        outcome.checks >= 2,
        "expected multiple checks, got {}",
        outcome.checks
    );

    // Also test `:adopt` via CommandPalette from a spawned universe with a `.ent` kernel.
    let sum = session
            .universe_spawn(UniverseSpawnRequest {
                name: "lab".into(),
                text: Some(
                    "use \"kernels/accent.ent\";\nnode a: lab.accent@1 { domain = vec2(8, 8); }\noutput result <- a.result;\n"
                        .into(),
                ),
                documents: vec![(
                    PathBuf::from("kernels/accent.ent"),
                    "kernel lab.accent@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.8, 0.2, 0.4, 1.0); }\n}\n"
                        .into(),
                )],
                ..UniverseSpawnRequest::default()
            })
            .unwrap();
    assert_eq!(sum.branches, vec!["lab"]);

    let adopted = pal.execute_for_console(":adopt lab kernels/accent.ent", &mut session, &mut play);
    assert!(
        adopted.lines.iter().any(|(l, err)| !*err
            && l.contains("adopted 1 file(s) from lab -> main")
            && l.contains("kernels/accent.ent")),
        "expected adopt confirmation: {:?}",
        adopted.lines
    );
    assert!(
        mem.kind(Path::new("/virtual/lock_cmd/kernels/accent.ent"))
            .is_some()
    );
}
