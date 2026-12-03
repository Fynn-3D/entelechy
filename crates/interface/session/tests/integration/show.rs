//! A replay's `show` prints what a node's output holds, a struct field by
//! field, and checks nothing.

use std::path::{Path, PathBuf};

use entelechy_session::{Session, replay};

const SCENE: &str = "struct Spot { at: Vec2; hits: Int; }
kernel t.spots@1 {
    requires { field.write; }
    output result: Rows<Spot>;
    compute { let i = element(); return Spot { at: vec2(float(i), 0.5), hits: i * 2 }; }
}
node spots: t.spots@1 { domain = 3; }
output result <- spots.result;
";

fn scene(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-show-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    dir
}

fn ran(dir: &Path, text: &str) -> Result<replay::Outcome, String> {
    let replay = replay::parse(text, dir).map_err(|e| e.to_string())?;
    let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
    replay::run(&replay, runtime)
}

#[test]
fn show_prints_an_element_and_a_field_and_checks_nothing() {
    let dir = scene("prints");
    let outcome = ran(
        &dir,
        "scene scene.esn\nframe 0\nshow spots.result[2]\nshow spots.result[2].hits\nexpect spots.result[2].hits = 4\n",
    )
    .unwrap();
    assert_eq!(
        outcome.shown,
        [
            "line 3: spots.result[2] is { at: 2 0.5, hits: 4 }",
            "line 4: spots.result[2].hits is 4",
        ]
    );
    assert_eq!(outcome.checks, 1);
    assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn show_before_a_frame_is_refused() {
    let dir = scene("early");
    let error = ran(&dir, "scene scene.esn\nshow spots.result[0]\n").unwrap_err();
    assert!(error.contains("line 2: show before any frame"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARRAYS: &str = "struct Tally { counts: [Int; 3]; }
kernel t.tally@1 {
    requires { field.write; }
    output result: Rows<Tally>;
    compute { let i = element(); return Tally { counts: [each 3 { i * 10 + index() }] }; }
}
node tally: t.tally@1 { domain = 2; }
output result <- tally.result;
";

#[test]
fn an_array_element_is_a_field_named_by_its_index() {
    let dir = scene("arrays");
    std::fs::write(dir.join("scene.esn"), ARRAYS).unwrap();
    let outcome = ran(
        &dir,
        "scene scene.esn\nframe 0\nshow tally.result[1].counts\nexpect tally.result[1].counts.2 = 12\nexpect tally.result[1].counts.0 < 11\n",
    )
    .unwrap();
    assert_eq!(
        outcome.shown,
        ["line 3: tally.result[1].counts is { 0: 10, 1: 11, 2: 12 }"]
    );
    assert_eq!(outcome.checks, 2);
    assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
    // Written as an index in brackets, the refusal says how it is named.
    let error = ran(
        &dir,
        "scene scene.esn\nframe 0\nexpect tally.result[1].counts[2] = 12\n",
    )
    .unwrap_err();
    assert!(
        error.contains("an array's element is named by its index: `counts.2`"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn grid_and_volume_coordinate_indexing_works_in_show_and_expect() {
    let dir = scene("coords");
    std::fs::write(
        dir.join("scene.esn"),
        "struct Surf { uv: Vec2; id: Int; }
kernel t.grid@1 {
    requires { field.write; }
    output result: Grid<Surf>;
    compute {
        let p = coord();
        return Surf { uv: vec2(p.x * 0.1, p.y * 0.25), id: int(p.y) * 10 + int(p.x) };
    }
}
kernel t.vol@1 {
    requires { field.write; }
    output result: Volume<Int>;
    compute {
        let p = coord();
        return int(p.z) * 100 + int(p.y) * 10 + int(p.x);
    }
}
kernel t.row@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return element(); }
}
node surf: t.grid@1 { domain = vec2(4, 3); }
node vol: t.vol@1 { domain = vec3(3, 2, 2); }
node row: t.row@1 { domain = 4; }
output a <- surf.result;
output b <- vol.result;
output c <- row.result;
",
    )
    .unwrap();
    let outcome = ran(
        &dir,
        "scene scene.esn
frame 0
show surf.result[3, 2]
expect surf.result[3, 2].id = 23
expect surf.result[3,2].uv = 0.3 0.5
show vol.result[2, 1, 1]
expect vol.result[2, 1, 1] = 112
",
    )
    .unwrap();
    assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
    assert_eq!(outcome.checks, 3);
    assert_eq!(
        outcome.shown,
        [
            "line 3: surf.result[3, 2] is { uv: 0.3 0.5, id: 23 }",
            "line 6: vol.result[2, 1, 1] is 112",
        ]
    );

    let oob = ran(
        &dir,
        "scene scene.esn\nframe 0\nexpect surf.result[4, 2].id = 0\n",
    )
    .unwrap_err();
    assert!(oob.contains("outside 4x3 grid"), "{oob}");

    let wrong = ran(
        &dir,
        "scene scene.esn\nframe 0\nexpect row.result[1, 0] = 1\n",
    )
    .unwrap_err();
    assert!(wrong.contains("requires a Grid output"), "{wrong}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_save_validates_without_out_and_writes_pngs_with_out_or_extra_saves() {
    let dir = scene("saves");
    std::fs::write(
        dir.join("scene.esn"),
        "kernel t.uv@1 {
    requires { field.write; }
    output result: Grid<Vec2>;
    compute { return vec2(1.0, 0.0); }
}
kernel t.rgb@1 {
    requires { field.read; field.write; }
    input uv: Grid<Vec2>;
    output result: Grid<Vec3>;
    compute { let u = sample(uv); return vec3(u.x, u.y, 1.0); }
}
kernel t.out@1 {
    requires { field.read; field.write; }
    input rgb: Grid<Vec3>;
    output result: Image;
    compute { return vec4(sample(rgb), 1.0); }
}
kernel t.row@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return element(); }
}
node uv: t.uv@1 { domain = vec2(2, 2); }
node rgb: t.rgb@1 { uv <- uv.result; }
node img: t.out@1 { rgb <- rgb.result; }
node row: t.row@1 { domain = 4; }
output result <- img.result;
",
    )
    .unwrap();
    let script = "scene scene.esn
frame 0
save uv.result mid/uv.png
save rgb.result rgb.png
";
    // Without --out: validates format & pins fused intermediates, writes no files.
    let outcome = ran(&dir, script).unwrap();
    assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
    assert!(outcome.saved.is_empty(), "{:?}", outcome.saved);
    assert!(!dir.join("mid/uv.png").exists());

    // Incompatible format fails even without --out.
    let bad = ran(&dir, "scene scene.esn\nframe 0\nsave row.result bad.png\n").unwrap_err();
    assert!(bad.contains("save it as .field"), "{bad}");

    // With --out <dir> and CLI --save: writes valid PNGs for intermediates.
    let out_dir = dir.join("out");
    let extra_png = dir.join("extra_img.png");
    let parsed = replay::parse(script, &dir).unwrap();
    let store = std::sync::Arc::new(entelechy_session::Disk::default());
    let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
    let outcome = replay::run_with(
        &parsed,
        store,
        runtime,
        true,
        Some(&out_dir),
        &[("img".into(), "result".into(), extra_png.clone())],
        None,
    )
    .unwrap();
    assert_eq!(outcome.saved.len(), 3, "{:?}", outcome.saved);

    let uv_png =
        entelechy_formats::png::decode(&std::fs::read(out_dir.join("mid/uv.png")).unwrap())
            .unwrap();
    assert_eq!((uv_png.width, uv_png.height), (2, 2));
    assert_eq!(&uv_png.samples[0..4], &[1.0, 0.0, 0.0, 1.0]);

    let rgb_png =
        entelechy_formats::png::decode(&std::fs::read(out_dir.join("rgb.png")).unwrap()).unwrap();
    assert_eq!(&rgb_png.samples[0..4], &[1.0, 0.0, 1.0, 1.0]);

    let img_png = entelechy_formats::png::decode(&std::fs::read(&extra_png).unwrap()).unwrap();
    assert_eq!(&img_png.samples[0..4], &[1.0, 0.0, 1.0, 1.0]);

    let _ = std::fs::remove_dir_all(&dir);
}
