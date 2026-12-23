use super::*;

#[test]
fn status_reports_pq_capsule_provenance_without_panicking_on_bundled_session() {
    use entelechy_session::Store;
    use entelechy_session::capsule::SandboxPolicy;
    use entelechy_session::pq::{PqKeyPair, SuiteId};
    use std::sync::Arc;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = std::path::PathBuf::from("/virtual/proto_pq/scene.esn");
    let kern = std::path::PathBuf::from("/virtual/proto_pq/kernels/k.ent");
    mem.write(
            &kern,
            b"kernel protopq.k@1 {\n  requires { field.write; }\n  output out: Image;\n  compute { return vec4(0.2, 0.4, 0.6, 1.0); }\n}\n",
        )
        .unwrap();
    mem.write(
            &root,
            b"use \"kernels/k.ent\";\nnode n: protopq.k@1 { domain = vec2(4, 4); }\noutput main <- n.out;\n",
        )
        .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut src = Session::open_in(mem, &root, None, built.runtime);
    let _ = src.sync();
    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x33; 48]);
    let wire = src
        .pack_capsule(Some("Protocol PQ World"), None, true, true, Vec::new(), &kp)
        .unwrap()
        .encode();

    let mut loaded = Session::open_capsule(
        &wire,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .unwrap();
    let st = handle(&mut loaded.session, &json!({ "op": "status" })).unwrap();
    assert_eq!(st["loaded"], true);
    assert!(st["scene"].as_str().unwrap().starts_with("ent://"));
    assert_eq!(st["capsule"]["suite"], "ml-dsa-65");
    assert_eq!(st["capsule"]["standard"], "NIST FIPS 204");
    assert_eq!(st["capsule"]["title"], "Protocol PQ World");
    assert_eq!(st["capsule"]["sandboxed"], true);
    assert_eq!(st["capsule"]["forkable"], true);
    assert_eq!(st["capsule"]["packages"], json!([]));
}

#[test]
fn verify_op_and_status_packages_lineage_round_trip() {
    use entelechy_session::capsule::{PackageArchive, PackageMeta, SandboxPolicy};
    use entelechy_session::pq::{PqKeyPair, SuiteId};
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-pkg-lineage-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);
    let pkg = PackageArchive::pack(
            PackageMeta {
                name: "proto_organ".to_owned(),
                edition: 1,
                language: 1,
                ir: 1,
                capabilities: vec!["field.write".to_owned()],
            },
            vec![
                (
                    "package.esn".to_owned(),
                    b"package proto_organ@1 { language = 1; ir = 1; }\nuse \"k.ent\";\n".to_vec(),
                ),
                (
                    "k.ent".to_owned(),
                    b"kernel proto_organ.fill@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.1, 0.7, 0.3, 1.0); }\n}\n".to_vec(),
                ),
            ],
            Some(&kp),
        )
        .unwrap();
    let pkg_bytes = pkg.encode();
    let pkg_path = dir.join("proto_organ.entpkg");
    std::fs::write(&pkg_path, &pkg_bytes).unwrap();

    let scene_path = dir.join("scene.esn");
    std::fs::write(
            &scene_path,
            "use \"proto_organ.entpkg\";\nnode n: proto_organ.fill@1 { domain = vec2(4, 4); }\noutput main <- n.result;\n",
        )
        .unwrap();

    let store = Arc::new(entelechy_session::Disk::with_packages(vec![dir.clone()]));
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut s = Session::open_in(store, &scene_path, None, built.runtime);
    let _ = s.sync();

    // 1. Document-backed session surfaces mounted `.entpkg` lineage in `status`.
    let st = handle(&mut s, &json!({ "op": "status" })).unwrap();
    assert_eq!(st["packages"][0]["name"], "proto_organ");
    assert_eq!(
        st["packages"][0]["author_fingerprint"],
        kp.public.fingerprint()
    );

    // 2. Protocol `verify` op verifies `.entpkg` and rejects tampered bytes.
    let v_pkg = handle(
        &mut s,
        &json!({ "op": "verify", "target": pkg_path.to_str().unwrap() }),
    )
    .unwrap();
    assert_eq!(v_pkg["kind"], "package");
    assert_eq!(v_pkg["verified"], true);
    assert_eq!(v_pkg["name"], "proto_organ");
    assert_eq!(v_pkg["signed"], true);
    assert_eq!(v_pkg["author_fingerprint"], kp.public.fingerprint());

    // 3. Packed `.entc` inherits lineage and exposes it in both `verify` and `status`.
    let cap_bytes = s
        .pack_capsule(Some("Lineage Scene"), None, true, true, Vec::new(), &kp)
        .unwrap()
        .encode();
    let cap_path = dir.join("lineage.entc");
    std::fs::write(&cap_path, &cap_bytes).unwrap();
    let v_cap = handle(
        &mut s,
        &json!({ "op": "verify", "target": cap_path.to_str().unwrap() }),
    )
    .unwrap();
    assert_eq!(v_cap["kind"], "capsule");
    assert_eq!(v_cap["packages"][0]["name"], "proto_organ");
    assert_eq!(v_cap["packages"][0]["pkg_hash"], v_pkg["pkg_hash"]);

    let mut loaded = Session::open_capsule(
        &cap_bytes,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .unwrap();
    let cap_st = handle(&mut loaded.session, &json!({ "op": "status" })).unwrap();
    assert_eq!(cap_st["capsule"]["packages"][0]["name"], "proto_organ");
    assert_eq!(cap_st["packages"][0]["pkg_hash"], v_pkg["pkg_hash"]);

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn virtual_stage_and_capsule_fork_emit_honest_uris_and_verify_ir_modules() {
    use std::path::PathBuf;
    use std::sync::Arc;

    use entelechy_session::capsule::{Capsule, CapsuleForkMode, open_verified_capsule_session};
    use entelechy_session::pq::{PqKeyPair, SuiteId};
    use entelechy_session::{Kept, SessionOptions, Store};

    // 1. Pure-memory empty stage reports `storage: "memory"` and `mem://stage/...` URIs.
    let kept = Arc::new(Kept::new(Arc::new(entelechy_session::Disk::default())));
    let stage_root = PathBuf::from("__stage__/scene.esn");
    kept.write(
        &stage_root,
        b"node n: kernel {\n\
                requires { field.write; }\n\
                output result: Image;\n\
                domain = vec2(2, 2);\n\
                compute { return vec4(0.2, 0.4, 0.8, 1.0); }\n\
            }\n\
            output result <- n.result;\n",
    )
    .unwrap();
    let opts = SessionOptions {
        scene: Some(stage_root),
        ..SessionOptions::default()
    };
    let runtime = Session::runtime_for("cpu", opts.limits).unwrap();
    let mut mem_session = opts.open_over_in(runtime, kept).unwrap();
    let _ = mem_session.sync();

    let st = handle(&mut mem_session, &json!({ "op": "status" })).unwrap();
    assert_eq!(st["storage"], "memory");
    assert_eq!(st["scene"], "mem://stage/scene.esn");
    assert!(
        st["watched"]
            .as_array()
            .unwrap()
            .iter()
            .all(|w| w.as_str().unwrap().starts_with("mem://stage/")),
        "watched paths must use mem://stage/ URI: {}",
        st["watched"]
    );

    let composed = handle(
            &mut mem_session,
            &json!({
                "op": "compose",
                "documents": [
                    {
                        "path": "kernels/k.ent",
                        "text": "kernel stage.k@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.1, 0.8, 0.3, 1.0); }\n}\n"
                    },
                    {
                        "path": "scene.esn",
                        "text": "use \"kernels/k.ent\";\nnode n: stage.k@1 { domain = vec2(2, 2); }\noutput result <- n.result;\n"
                    }
                ]
            }),
        )
        .unwrap();
    assert_eq!(composed["path"], "mem://stage/scene.esn");
    assert!(
        composed["documents"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d["path"].as_str().unwrap().starts_with("mem://stage/")),
        "compose documents must use mem://stage/ URI: {}",
        composed["documents"]
    );

    // 2. Pack to .entc, verify reports `ir_modules`, and live-fork reports `fork://ent/...`.
    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);
    let capsule = mem_session
        .pack_capsule(Some("URI Test"), None, true, true, Vec::new(), &kp)
        .unwrap();
    let wire = capsule.encode();
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-verify-ir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let entc_path = dir.join("world.entc");
    std::fs::write(&entc_path, &wire).unwrap();

    let ver = handle(
        &mut mem_session,
        &json!({ "op": "verify", "target": entc_path.to_str().unwrap() }),
    )
    .unwrap();
    assert_eq!(ver["verified"], true);
    assert_eq!(ver["ir_modules"], 1);

    let verified = Capsule::verify(&wire).unwrap();
    let hash_hex = verified.trust.world_hash_hex();
    let mut opened = open_verified_capsule_session(
        verified,
        &SessionOptions::default(),
        "cpu",
        CapsuleForkMode::RequireFork,
    )
    .unwrap();
    let fork_st = handle(&mut opened.session, &json!({ "op": "status" })).unwrap();
    assert_eq!(fork_st["storage"], "fork");
    assert_eq!(fork_st["scene"], format!("fork://ent/{hash_hex}/scene.esn"));
    assert!(
        fork_st["watched"].as_array().unwrap().iter().all(|w| w
            .as_str()
            .unwrap()
            .starts_with(&format!("fork://ent/{hash_hex}/"))),
        "forked watched paths must use fork://ent/ URI: {}",
        fork_st["watched"]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn atomic_data_inputs_shadow_validation_and_zero_recompile_hot_reload() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-data-layer-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "node base: kernel {\n\
                requires { field.write; }\n\
                output result: Image;\n\
                domain = vec2(2, 2);\n\
                compute { return vec4(0.1, 0.1, 0.1, 1.0); }\n\
            }\n\
            output result <- base.result;\n",
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_with(&scene_path, None, runtime);
    session.restrict_reads().unwrap();
    let _ = session.sync();

    let scene_with_csv = "\
struct Swatch { r: Float; g: Float; b: Float; }
input palette: Rows<Swatch> = \"data/palette.csv\";
node draw: kernel {
    requires { field.read; field.write; }
    input pal: Rows<Swatch> <- palette;
    output result: Image;
    domain = vec2(2, 2);
    compute {
        let s = at(pal, 0);
        return vec4(s.r, s.g, s.b, 1.0);
    }
}
output result <- draw.result;
";

    // 1. Zero-trust: undeclared orphan CSV, binary file, and path escape are refused.
    let orphan_err = handle(
            &mut session,
            &json!({
                "op": "trial",
                "commit": true,
                "documents": [
                    { "path": "data/orphan.csv", "text": "x\n1\n" },
                    { "path": "scene.esn", "text": "node b: kernel {\n requires { field.write; }\n output result: Image;\n domain = vec2(2, 2);\n compute { return vec4(0.2, 0.2, 0.2, 1.0); }\n}\noutput result <- b.result;\n" }
                ]
            }),
        )
        .unwrap();
    assert_eq!(
        orphan_err["passed"], false,
        "undeclared orphan CSV must be refused"
    );

    let bin_err = handle(
        &mut session,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "data/pic.png", "text": "not-binary" },
                { "path": "scene.esn", "text": scene_with_csv }
            ]
        }),
    );
    assert!(bin_err.is_err(), "binary asset extension must be refused");

    let escape_err = handle(
        &mut session,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "../escape.csv", "text": "r,g,b\n1,0,0\n" },
                { "path": "scene.esn", "text": scene_with_csv }
            ]
        }),
    );
    assert!(
        escape_err.is_err(),
        "path outside scene directory must be refused"
    );

    // 2. Atomic creation of `data/palette.csv` + wiring in `scene.esn` in ONE `trial`.
    let initial_csv = "r,g,b\n0.25,0.75,0.5\n";
    let atomic = handle(
        &mut session,
        &json!({
            "op": "trial",
            "steps": 1,
            "commit": true,
            "documents": [
                { "path": "data/palette.csv", "text": initial_csv },
                { "path": "scene.esn", "text": scene_with_csv }
            ]
        }),
    )
    .unwrap();
    assert_eq!(
        atomic["passed"], true,
        "atomic CSV+scene trial failed: {atomic}"
    );
    assert_eq!(atomic["committed"], true);
    assert!(
        atomic["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "loaded" && e["name"] == "palette"),
        "expected loaded event for palette: {}",
        atomic["events"]
    );

    let all_docs = handle(&mut session, &json!({ "op": "document", "all": true })).unwrap();
    let editable = all_docs["editable_inputs"].as_array().unwrap();
    assert!(
        editable
            .iter()
            .any(|d| d["path"] == "data/palette.csv" && d["text"] == initial_csv),
        "editable_inputs must expose newly declared data/palette.csv: {all_docs}"
    );

    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let px0 = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
    let ch0 = px0["summary"].as_array().unwrap();
    assert!((ch0[0]["mean"].as_f64().unwrap() - 0.25).abs() < 1e-3);
    assert!((ch0[1]["mean"].as_f64().unwrap() - 0.75).abs() < 1e-3);

    // 3. Malformed CSV edit is rejected inside Shadow Trial Gate 1 with exact line number;
    // disk and live output remain untouched.
    let bad_csv = "r,g,b\nnot_a_float,0.1,0.2\n";
    let bad_trial = handle(
        &mut session,
        &json!({
            "op": "trial",
            "steps": 1,
            "commit": true,
            "path": "data/palette.csv",
            "text": bad_csv
        }),
    )
    .unwrap();
    assert_eq!(
        bad_trial["passed"], false,
        "malformed CSV must fail shadow trial"
    );
    assert_eq!(bad_trial["committed"], false);
    assert_eq!(
        bad_trial["fault"]["line"], 2,
        "CSV fault should carry line 2: {bad_trial}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("data/palette.csv")).unwrap(),
        initial_csv,
        "disk CSV must remain untouched after rejected shadow trial"
    );

    // 4. Valid CSV hot-reload alone commits with zero Kernel recompile (`loaded`, no `published`)
    // and updates live rendered output immediately.
    let hot_csv = "r,g,b\n0.9,0.1,0.2\n";
    let hot_trial = handle(
        &mut session,
        &json!({
            "op": "trial",
            "steps": 1,
            "commit": true,
            "path": "data/palette.csv",
            "text": hot_csv
        }),
    )
    .unwrap();
    assert_eq!(
        hot_trial["passed"], true,
        "valid CSV hot-reload failed: {hot_trial}"
    );
    assert_eq!(hot_trial["committed"], true);
    let hot_events = hot_trial["events"].as_array().unwrap();
    assert!(
        hot_events
            .iter()
            .any(|e| e["kind"] == "loaded" && e["name"] == "palette"),
        "hot-reload must emit loaded event: {hot_events:?}"
    );
    assert!(
        !hot_events.iter().any(|e| e["kind"] == "published"),
        "pure CSV hot-reload must not recompile Kernels: {hot_events:?}"
    );

    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let px1 = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
    let ch1 = px1["summary"].as_array().unwrap();
    assert!((ch1[0]["mean"].as_f64().unwrap() - 0.9).abs() < 1e-3);
    assert!((ch1[1]["mean"].as_f64().unwrap() - 0.1).abs() < 1e-3);

    // 5. Packing into a PQ capsule preserves the declared CSV input in forkable sources.
    let kp = entelechy_session::pq::PqKeyPair::from_seed(
        entelechy_session::pq::SuiteId::MlDsa65,
        &[0x55; 48],
    );
    let capsule = session
        .pack_capsule(Some("Data Layer Test"), None, true, true, Vec::new(), &kp)
        .unwrap();
    assert!(
        capsule
            .sources
            .iter()
            .any(|(p, text)| p == "data/palette.csv" && text == hot_csv),
        "capsule must bundle live CSV data input"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn typed_field_freeze_shadow_verify_zero_trust_and_capsule_fork_round_trip() {
    use entelechy_session::SessionOptions;
    use entelechy_session::capsule::{Capsule, CapsuleForkMode, open_verified_capsule_session};
    use entelechy_session::pq::{PqKeyPair, SuiteId};

    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-typed-field-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    let gen_scene = "\
node gen: kernel {
    requires { field.write; }
    output result: Grid<Float>;
    domain = vec2(4, 4);
    compute {
        let p = coord();
        return clamp((p.x + p.y) * 0.5, 0.0, 1.0);
    }
}
node view: kernel {
    requires { field.read; field.write; }
    input h: Grid<Float> <- gen.result;
    output result: Image;
    compute {
        let v = sample(h);
        return vec4(v, v * 0.5, 0.25, 1.0);
    }
}
output result <- view.result;
";
    std::fs::write(&scene_path, gen_scene).unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_with(&scene_path, None, runtime);
    session.restrict_reads().unwrap();
    let init_events = session.sync();
    assert!(
        session.graph().is_some(),
        "gen_scene failed: {init_events:?}"
    );
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let baseline = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
    let base_r = baseline["summary"][0]["mean"].as_f64().unwrap();

    // 1. Zero-trust: undeclared orphan .field, wrong extension, and escape path are refused.
    let orphan = handle(
        &mut session,
        &json!({
            "op": "trial",
            "commit": true,
            "path": "data/orphan.field",
            "from_node": "gen"
        }),
    )
    .unwrap();
    assert_eq!(
        orphan["passed"], false,
        "undeclared orphan .field must fail"
    );

    let bad_ext = handle(
        &mut session,
        &json!({
            "op": "compose",
            "path": "data/not_field.png",
            "from_node": "gen"
        }),
    );
    assert!(
        bad_ext.is_err(),
        "non-.field target extension must be refused"
    );

    let escape = handle(
        &mut session,
        &json!({
            "op": "compose",
            "path": "../escape.field",
            "from_node": "gen"
        }),
    );
    assert!(escape.is_err(), "path outside scene dir must be refused");

    // 2. Atomic freeze of live `gen.result` into `data/height.field` + replacing the
    // generator node with `input height: Grid<Float> = "data/height.field";` in ONE trial!
    let frozen_scene = "\
input height: Grid<Float> = \"data/height.field\";
node view: kernel {
    requires { field.read; field.write; }
    input h: Grid<Float> <- height;
    output result: Image;
    compute {
        let v = sample(h);
        return vec4(v, v * 0.5, 0.25, 1.0);
    }
}
output result <- view.result;
";
    let frozen = handle(
        &mut session,
        &json!({
            "op": "trial",
            "steps": 1,
            "commit": true,
            "documents": [
                { "path": "data/height.field", "from_node": "gen", "port": "result" },
                { "path": "scene.esn", "text": frozen_scene }
            ]
        }),
    )
    .unwrap();
    assert_eq!(
        frozen["passed"], true,
        "atomic .field freeze failed: {frozen}"
    );
    assert_eq!(frozen["committed"], true);
    assert!(
        frozen["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "loaded" && e["name"] == "height"),
        "expected loaded event for frozen .field: {}",
        frozen["events"]
    );
    assert!(dir.join("data/height.field").exists());

    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let after = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
    let after_r = after["summary"][0]["mean"].as_f64().unwrap();
    assert!(
        (after_r - base_r).abs() < 1e-5,
        "frozen .field render must match live generator bit-for-bit ({after_r} vs {base_r})"
    );

    // 3. `document({ all: true })` exposes `field_inputs` with schema, domain, and channel stats.
    let docs = handle(&mut session, &json!({ "op": "document", "all": true })).unwrap();
    let field_inputs = docs["field_inputs"].as_array().unwrap();
    let entry = field_inputs
        .iter()
        .find(|f| f["path"] == "data/height.field")
        .expect("field_inputs must expose data/height.field");
    assert_eq!(entry["name"], "height");
    assert_eq!(entry["loaded"], true);
    assert_eq!(entry["shape"], "Grid");
    assert_eq!(entry["extent"], json!([4, 4, 1]));
    assert_eq!(entry["count"], 16);
    assert_eq!(entry["schema"], "f");
    assert_eq!(entry["layout"], "one float");
    assert!(entry["summary"].is_array());

    // 4. Pack into PQ `.entc` capsule and live-fork (`RequireFork`): bundled `.field`
    // input automatically materializes into the fork overlay and renders identically!
    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x66; 48]);
    let capsule = session
        .pack_capsule(
            Some("Frozen Field World"),
            None,
            true,
            true,
            Vec::new(),
            &kp,
        )
        .unwrap();
    let wire = capsule.encode();
    let verified = Capsule::verify(&wire).unwrap();
    let mut opened = open_verified_capsule_session(
        verified,
        &SessionOptions::default(),
        "cpu",
        CapsuleForkMode::RequireFork,
    )
    .expect("capsule carrying .field input must live-fork losslessly");
    assert!(opened.forked_overlay);
    handle(&mut opened.session, &json!({ "op": "evaluate" })).unwrap();
    let forked_px = handle(
        &mut opened.session,
        &json!({ "op": "read", "format": "summary" }),
    )
    .unwrap();
    let forked_r = forked_px["summary"][0]["mean"].as_f64().unwrap();
    assert!(
        (forked_r - base_r).abs() < 1e-5,
        "forked capsule .field render mismatch ({forked_r} vs {base_r})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
