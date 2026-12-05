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
