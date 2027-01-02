//! The command table is what `entelechy` reads: every flag it gives a command
//! is one the command takes, a flag it does not give is refused with the
//! command's flags named, and the usage lists every command.

use std::process::{Command, Output, Stdio};

use entelechy::commands::{commands, usage};

fn entelechy(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("entelechy runs")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Each flag the table gives a command passes the check; it may fail
/// after, since no scene or document is named.
#[test]
fn every_flag_in_the_table_is_one_the_command_takes() {
    for command in commands().iter().filter(|command| !command.passes) {
        for flag in &command.flags {
            let mut args = vec![command.name, flag.name];
            if flag.value.is_some() {
                args.push("0");
            }
            let output = entelechy(&args);
            let text = stderr(&output);
            assert!(
                !text.contains("is not one of them") && !text.contains("unknown flag"),
                "entelechy {}: {text}",
                args.join(" ")
            );
        }
    }
}

/// A flag the table does not give is refused, the command's flags named.
#[test]
fn a_flag_outside_the_table_is_refused() {
    let output = entelechy(&["run", "--nonsense"]);
    assert!(!output.status.success());
    let text = stderr(&output);
    assert!(text.contains("`--nonsense` is not one of them"), "{text}");
    let run = entelechy::commands::command("run").expect("run");
    for flag in &run.flags {
        assert!(text.contains(flag.name), "{} unnamed: {text}", flag.name);
    }
    let output = entelechy(&["version", "--nonsense"]);
    assert!(stderr(&output).contains("`entelechy version` takes no flags"));
}

/// A near miss names the flag it was likely meant to be.
#[test]
fn a_near_miss_names_the_flag() {
    let output = entelechy(&["run", "x.esn", "--outt", "y"]);
    assert!(!output.status.success());
    let text = stderr(&output);
    assert!(text.contains("did you mean `--out`?"), "{text}");
}

/// A flag's value is not checked as a flag.
#[test]
fn a_value_is_not_a_flag() {
    let output = entelechy(&["new", "--kind", "--picture"]);
    let text = stderr(&output);
    assert!(!text.contains("is not one of them"), "{text}");
}

/// `entelechy` alone prints the usage, which names every command.
#[test]
fn entelechy_alone_prints_every_command() {
    let output = entelechy(&[]);
    let text = stderr(&output);
    assert_eq!(text.trim_end(), usage());
    for command in commands() {
        assert!(
            text.contains(&format!("entelechy {}", command.name)),
            "{} missing",
            command.name
        );
    }
}

/// A file `--out` or `--save` names in no format Entelechy writes is refused
/// as the command is read, before any scene runs, naming the formats.
#[test]
fn an_output_in_no_written_format_is_refused_before_the_scene_runs() {
    for args in [
        ["run", "no-such-scene.esn", "--out", "/dev/null"],
        ["run", "no-such-scene.esn", "--save", "x.result=notes.txt"],
    ] {
        let output = entelechy(&args);
        assert!(!output.status.success());
        let text = stderr(&output);
        assert!(
            text.contains("names no format Entelechy writes") && text.contains(".png"),
            "{text}"
        );
        assert!(
            !text.contains("no-such-scene"),
            "the scene was read: {text}"
        );
    }
}

/// `--save-dir` writes only `save` steps (across multiple replays with warm
/// sessions, without per-frame `0000.png` or `sound.wav`), refuses conflicting
/// flags, and `--out` writes every frame via the parallel PNG encoder pool.
#[test]
fn replay_save_dir_and_parallel_out_recorder() {
    let dir = std::env::temp_dir().join(format!("entelechy-cli-save-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "kernel t.frame@1 {
    requires { field.write; time.read; }
    output result: Image;
    compute {
        let t = float(time());
        return vec4(clamp(t, 0.0, 1.0), 0.25, 0.5, 1.0);
    }
}
node pic: t.frame@1 { domain = vec2(8, 6); }
output result <- pic.result;
",
    )
    .unwrap();
    let r1 = dir.join("one.replay");
    let r2 = dir.join("two.replay");
    std::fs::write(
        &r1,
        "scene scene.esn
frame 0.0 to 1.0 every 0.25
save pic.result shot_one.png
",
    )
    .unwrap();
    std::fs::write(
        &r2,
        "scene scene.esn
frame 0.5
save pic.result sub/shot_two.png
",
    )
    .unwrap();

    // 1. `--save-dir` across TWO replays writes ONLY the saved files, zero 0000.png.
    let save_dir = dir.join("saves");
    let out = entelechy(&[
        "replay",
        "--backend",
        "cpu",
        "--save-dir",
        save_dir.to_str().unwrap(),
        r1.to_str().unwrap(),
        r2.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        stderr(&out)
    );
    assert!(save_dir.join("shot_one.png").is_file());
    assert!(save_dir.join("sub/shot_two.png").is_file());
    assert!(!save_dir.join("0000.png").exists());
    assert!(!save_dir.join("sound.wav").exists());
    let p1 = entelechy_formats::png::decode(&std::fs::read(save_dir.join("shot_one.png")).unwrap())
        .unwrap();
    assert_eq!((p1.width, p1.height), (8, 6));
    assert!((p1.samples[0] - 1.0).abs() < 0.02);
    let p2 =
        entelechy_formats::png::decode(&std::fs::read(save_dir.join("sub/shot_two.png")).unwrap())
            .unwrap();
    assert!((p2.samples[0] - 0.5).abs() < 0.02);

    // 2. Conflicting `--save-dir` + `--out` is refused clearly.
    let conflict = entelechy(&[
        "replay",
        "--save-dir",
        save_dir.to_str().unwrap(),
        "--out",
        dir.join("both").to_str().unwrap(),
        r1.to_str().unwrap(),
    ]);
    assert!(!conflict.status.success());
    assert!(
        stderr(&conflict).contains("--save-dir"),
        "{}",
        stderr(&conflict)
    );

    // 3. `--out` with parallel PNG Recorder writes all 5 frames + `shot_one.png`.
    let out_dir = dir.join("recorded");
    let rec = entelechy(&[
        "replay",
        "--backend",
        "cpu",
        "--out",
        out_dir.to_str().unwrap(),
        r1.to_str().unwrap(),
    ]);
    assert!(
        rec.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rec.stdout),
        stderr(&rec)
    );
    for i in 0..5u32 {
        let f = out_dir.join(format!("{i:04}.png"));
        assert!(f.is_file(), "missing {}", f.display());
        let img = entelechy_formats::png::decode(&std::fs::read(&f).unwrap()).unwrap();
        let expected_r = (i as f32) * 0.25;
        assert!(
            (img.samples[0] - expected_r).abs() < 0.02,
            "frame {i}: got {}, expected {expected_r}",
            img.samples[0]
        );
    }
    assert!(out_dir.join("shot_one.png").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

/// `entelechy inspect` decodes `.field`, `.png`, `.csv`, and `.json` files
/// without opening a backend, printing metadata, stats, histograms, `--at`
/// queries, and `--json` output.
#[test]
fn inspect_reports_field_image_and_table_metadata_stats_and_samples() {
    let dir = std::env::temp_dir().join(format!("entelechy-cli-inspect-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Low-cardinality Int `.field` (v2 compressed): auto-prints histogram + `--at`.
    let parts_path = dir.join("parts.field");
    let part_words: Vec<u32> = (0..100).map(|i| i % 4).collect();
    let parts_data = entelechy_kernel::FieldData::from_storage(
        entelechy_kernel::Schema::new(vec![entelechy_kernel::Scalar::Int]),
        entelechy_kernel::Domain::Rows(100),
        part_words,
    )
    .unwrap();
    std::fs::write(
        &parts_path,
        entelechy_formats::file::encode_data(&parts_data),
    )
    .unwrap();

    let out = entelechy(&[
        "inspect",
        parts_path.to_str().unwrap(),
        "--at",
        "7",
        "--head",
        "2",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Rows 100 (100 elements)"), "{text}");
    assert!(text.contains("histogram ([0], 4 distinct):"), "{text}");
    assert!(text.contains("3: 25 (25.0%)"), "{text}");
    assert!(text.contains("[7] = 3"), "{text}");

    // 2. Float `.field` with NaN flags NONFINITE + `--json` emits clean JSON.
    let verts_path = dir.join("verts.field");
    let verts_words = vec![
        1.0f32.to_bits(),
        (-2.5f32).to_bits(),
        3.0f32.to_bits(),
        f32::NAN.to_bits(),
    ];
    std::fs::write(
        &verts_path,
        entelechy_formats::file::encode(
            &entelechy_kernel::Schema::new(vec![
                entelechy_kernel::Scalar::Float,
                entelechy_kernel::Scalar::Float,
            ]),
            entelechy_kernel::Domain::Rows(2),
            &verts_words,
        ),
    )
    .unwrap();

    let json_out = entelechy(&[
        "inspect",
        verts_path.to_str().unwrap(),
        "--at",
        "0",
        "--json",
    ]);
    assert!(json_out.status.success(), "stderr: {}", stderr(&json_out));
    let v: serde_json::Value =
        serde_json::from_slice(&json_out.stdout).expect("valid inspect json");
    assert_eq!(v["kind"], "field");
    assert_eq!(v["count"], 2);
    assert_eq!(v["columns"][1]["nan"], 1);
    assert_eq!(v["columns"][1]["first_nonfinite"], 1);
    assert_eq!(v["samples"][0]["values"], serde_json::json!([1.0, -2.5]));

    // 3. PNG Grid with 2D `--at x,y` and RGBA channel labels.
    let png_path = dir.join("tex.png");
    let png = entelechy_formats::png::encode(
        2,
        2,
        &[
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
    );
    std::fs::write(&png_path, png).unwrap();
    let img_out = entelechy(&[
        "inspect",
        png_path.to_str().unwrap(),
        "--at",
        "1,0",
        "--head",
        "0",
    ]);
    assert!(img_out.status.success(), "stderr: {}", stderr(&img_out));
    let img_text = String::from_utf8_lossy(&img_out.stdout);
    assert!(img_text.contains("Grid 2x2 (4 elements)"), "{img_text}");
    assert!(img_text.contains("r (f):"), "{img_text}");
    assert!(img_text.contains("[1, 0] = 0 1 0 1"), "{img_text}");
    assert!(!img_text.contains("head ("), "{img_text}");

    // 4. CSV table lightweight preview with `--at`.
    let csv_path = dir.join("actions.csv");
    std::fs::write(
        &csv_path,
        "#name,speed,tag\nidle,0,calm\ndash,12.5,fast\nwalk,3.5,calm\n",
    )
    .unwrap();
    let csv_out = entelechy(&["inspect", csv_path.to_str().unwrap(), "--at", "1"]);
    assert!(csv_out.status.success(), "stderr: {}", stderr(&csv_out));
    let csv_text = String::from_utf8_lossy(&csv_out.stdout);
    assert!(
        csv_text.contains("rows: 3  columns (3): #name, speed, tag"),
        "{csv_text}"
    );
    assert!(
        csv_text.contains("[1] = #name=dash, speed=12.5, tag=fast"),
        "{csv_text}"
    );

    // 5. Multiple files with `--json` emit a JSON array.
    let multi = entelechy(&[
        "inspect",
        parts_path.to_str().unwrap(),
        csv_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(multi.status.success(), "stderr: {}", stderr(&multi));
    let arr: serde_json::Value = serde_json::from_slice(&multi.stdout).expect("valid array");
    assert_eq!(arr.as_array().map(Vec::len), Some(2));

    let _ = std::fs::remove_dir_all(&dir);
}

/// `entelechy replay --watch --save-dir <dir>` keeps the session warm across
/// edits and automatically re-writes affected `save` outputs into `<dir>`.
#[test]
fn replay_watch_with_save_dir_rewrites_saved_outputs_on_edit() {
    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let dir = std::env::temp_dir().join(format!("entelechy-cli-watch-save-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("scene.esn");
    let make_scene = |red: f32| {
        format!(
            "kernel t.fill@1 {{
    requires {{ field.write; }}
    output result: Image;
    compute {{ return vec4({red:.2}, 0.25, 0.5, 1.0); }}
}}
node pic: t.fill@1 {{ domain = vec2(4, 4); }}
output result <- pic.result;
"
        )
    };
    std::fs::write(&scene, make_scene(0.25)).unwrap();
    let replay = dir.join("shot.replay");
    std::fs::write(
        &replay,
        "scene scene.esn\nframe 0.0\nsave pic.result shot.png\n",
    )
    .unwrap();
    let save_dir = dir.join("saves");
    let shot = save_dir.join("shot.png");

    let child = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args([
            "replay",
            "--backend",
            "cpu",
            "--watch",
            "--save-dir",
            save_dir.to_str().unwrap(),
            replay.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn watch replay");
    let _guard = KillOnDrop(child);

    let read_red = |path: &std::path::Path| -> Option<f32> {
        let bytes = std::fs::read(path).ok()?;
        let img = entelechy_formats::png::decode(&bytes).ok()?;
        img.samples.first().copied()
    };

    // Wait for initial save (red ~ 0.25).
    let start = std::time::Instant::now();
    loop {
        if let Some(r) = read_red(&shot)
            && (r - 0.25).abs() < 0.02
        {
            break;
        }
        assert!(
            start.elapsed() < std::time::Duration::from_secs(10),
            "initial save never appeared at {}",
            shot.display()
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    // Ensure mtime advances even on coarse filesystems, then edit the scene.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    std::fs::write(&scene, make_scene(0.75)).unwrap();

    // Wait for warm watch session to re-save shot.png with red ~ 0.75.
    let edited = std::time::Instant::now();
    loop {
        if let Some(r) = read_red(&shot)
            && (r - 0.75).abs() < 0.02
        {
            break;
        }
        assert!(
            edited.elapsed() < std::time::Duration::from_secs(10),
            "updated save never reflected edit (last red={:?})",
            read_red(&shot)
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    drop(_guard);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `entelechy install` and `entelechy verify --cache` verify a PQ-signed
/// `.entpkg`, install it into the local `ENTELECHY_PKG_CACHE` CAS + shelf,
/// and make it immediately importable via `use "<name>.entpkg";` with zero
/// unpacking or extra `ENTELECHY_PACKAGES` flags.
#[test]
fn install_and_verify_cache_mount_signed_entpkg_on_shelf() {
    let dir = std::env::temp_dir().join(format!("entelechy-cli-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let pkg_dir = dir.join("spark.entpkg");
    let cache_dir = dir.join("pkg-cache");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    std::fs::write(
        pkg_dir.join("package.esn"),
        "package spark@1 { language = 1; ir = 1; }\nuse \"k.ent\";\n",
    )
    .unwrap();
    std::fs::write(
        pkg_dir.join("k.ent"),
        "kernel spark.dot@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.9, 0.6, 0.2, 1.0); }\n}\n",
    )
    .unwrap();
    let key_path = dir.join("creator.pqkey");
    let kp = entelechy_session::pq::PqKeyPair::from_seed(
        entelechy_session::pq::SuiteId::MlDsa65,
        &[0x61; 48],
    );
    std::fs::write(&key_path, kp.encode_keyfile()).unwrap();

    let packed_path = dir.join("spark-release.entpkg");
    let pack_out = entelechy(&[
        "pack",
        pkg_dir.to_str().unwrap(),
        "--key",
        key_path.to_str().unwrap(),
        "--out",
        packed_path.to_str().unwrap(),
    ]);
    assert!(pack_out.status.success(), "stderr: {}", stderr(&pack_out));

    // 1. `entelechy install --json` verifies and installs into isolated ENTELECHY_PKG_CACHE.
    let install_out = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["install", packed_path.to_str().unwrap(), "--json"])
        .env("ENTELECHY_PKG_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("install runs");
    assert!(
        install_out.status.success(),
        "stderr: {}",
        stderr(&install_out)
    );
    let installed: serde_json::Value =
        serde_json::from_slice(&install_out.stdout).expect("valid install json");
    assert_eq!(installed["installed"], true);
    assert_eq!(installed["name"], "spark");
    assert_eq!(installed["signed"], true);
    assert_eq!(installed["use"], "use \"spark.entpkg\";");
    let pkg_hash = installed["pkg_hash"].as_str().unwrap().to_owned();
    assert!(cache_dir.join("shelf/spark.entpkg").is_file());
    assert!(
        cache_dir
            .join(format!("by-hash/{pkg_hash}.entpkg"))
            .is_file()
    );

    // 2. A scene in a fresh folder can `use "spark.entpkg";` via the installed shelf alone.
    let app_dir = dir.join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    let scene_path = app_dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "use \"spark.entpkg\";\nnode n: spark.dot@1 { domain = vec2(4, 4); }\noutput main <- n.result;\n",
    )
    .unwrap();
    let check_out = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["check", scene_path.to_str().unwrap()])
        .env("ENTELECHY_PKG_CACHE", &cache_dir)
        .env("ENTELECHY_PACKAGES", "")
        .stdin(Stdio::null())
        .output()
        .expect("check runs");
    assert!(
        check_out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&check_out.stdout),
        stderr(&check_out)
    );

    // 3. `entelechy verify entpkg://<hash> --cache --json` resolves from CAS and succeeds.
    let uri = format!("entpkg://{pkg_hash}");
    let verify_out = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["verify", &uri, "--cache", "--json"])
        .env("ENTELECHY_PKG_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("verify runs");
    assert!(
        verify_out.status.success(),
        "stderr: {}",
        stderr(&verify_out)
    );
    let verified: serde_json::Value =
        serde_json::from_slice(&verify_out.stdout).expect("valid verify json");
    assert_eq!(verified["verified"], true);
    assert_eq!(verified["pkg_hash"], pkg_hash);
    assert!(verified["cached_path"].as_str().is_some());
    assert!(verified["cached_shelf"].as_str().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

/// Persistent content-addressed function-check and replay verdicts populate
/// `ENTELECHY_IR_CACHE`, hit across processes on unchanged scenes, fail closed
/// immediately when any transitive `.ent` source changes, and respect `=0`.
#[test]
fn replay_verdict_and_fn_check_persistent_cache() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-cli-verdict-cache-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_dir = dir.join("ir-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let helper_path = dir.join("helper.ent");
    std::fs::write(&helper_path, "fn bias() -> Int { return 7; }\n").unwrap();
    let kernel_path = dir.join("calc.ent");
    std::fs::write(
        &kernel_path,
        "use \"helper.ent\";
kernel cache_test.add@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return element() + bias(); }
}
",
    )
    .unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "use \"calc.ent\";
node n: cache_test.add@1 { domain = 4; }
output result <- n.result;
",
    )
    .unwrap();
    let replay_path = dir.join("test.replay");
    std::fs::write(
        &replay_path,
        "scene scene.esn
frame 0.0
expect n.result[0] = 7
expect n.result[3] = 10
",
    )
    .unwrap();

    fn count_ext(root: &std::path::Path, ext: &str) -> usize {
        let mut n = 0usize;
        if let Ok(entries) = std::fs::read_dir(root) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    n += count_ext(&p, ext);
                } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                    n += 1;
                }
            }
        }
        n
    }

    // 1. `check` writes both compiled `.entir` and clean `fn/<shard>/*.ok` verdicts.
    let check_out = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["check", scene_path.to_str().unwrap()])
        .env("ENTELECHY_IR_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("check runs");
    assert!(check_out.status.success(), "stderr: {}", stderr(&check_out));
    assert!(
        count_ext(&cache_dir.join("fn"), "ok") >= 1,
        "expected persisted fn/*.ok function-check verdict in {}",
        cache_dir.display()
    );
    assert!(
        count_ext(&cache_dir, "entir") >= 1,
        "expected persisted .entir IR module in {}",
        cache_dir.display()
    );

    // 2. Cold `replay` passes and writes a `replay/<shard>/*.ok` replay verdict.
    let replay1 = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["replay", "--backend", "jit", replay_path.to_str().unwrap()])
        .env("ENTELECHY_IR_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("replay 1 runs");
    assert!(replay1.status.success(), "stderr: {}", stderr(&replay1));
    let out1 = String::from_utf8_lossy(&replay1.stdout);
    assert!(out1.contains("ok (1 frames, 2 checks)"), "stdout: {out1}");
    assert_eq!(
        count_ext(&cache_dir.join("replay"), "ok"),
        1,
        "expected 1 persisted replay/*.ok verdict"
    );

    // 3. Warm `replay` hits the persisted verdict and prints identical output.
    let replay2 = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["replay", "--backend", "jit", replay_path.to_str().unwrap()])
        .env("ENTELECHY_IR_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("replay 2 runs");
    assert!(replay2.status.success(), "stderr: {}", stderr(&replay2));
    assert_eq!(
        String::from_utf8_lossy(&replay2.stdout),
        out1,
        "cached replay output must match fresh run"
    );
    assert_eq!(count_ext(&cache_dir.join("replay"), "ok"), 1);

    // 4. Editing transitive `helper.ent` immediately invalidates the verdict and fails.
    std::fs::write(&helper_path, "fn bias() -> Int { return 99; }\n").unwrap();
    let replay3 = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["replay", "--backend", "jit", replay_path.to_str().unwrap()])
        .env("ENTELECHY_IR_CACHE", &cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("replay 3 runs");
    assert!(
        !replay3.status.success(),
        "editing transitive helper.ent must invalidate cached replay verdict"
    );
    // Failing replays must never be cached.
    assert_eq!(count_ext(&cache_dir.join("replay"), "ok"), 1);

    // 5. Restoring `helper.ent` and disabling cache with `=0` succeeds cleanly.
    std::fs::write(&helper_path, "fn bias() -> Int { return 7; }\n").unwrap();
    let replay4 = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["replay", "--backend", "jit", replay_path.to_str().unwrap()])
        .env("ENTELECHY_IR_CACHE", "0")
        .stdin(Stdio::null())
        .output()
        .expect("replay 4 runs");
    assert!(replay4.status.success(), "stderr: {}", stderr(&replay4));

    let _ = std::fs::remove_dir_all(&dir);
}
