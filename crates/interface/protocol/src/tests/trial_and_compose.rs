use super::*;

#[test]
fn trial_rejects_bad_edits_without_touching_disk_and_commits_clean_ones() {
    let (dir, mut session) = session("trial_gates");
    session.sync();
    // Establish baseline live evaluation.
    handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();
    let disk_before = std::fs::read_to_string(dir.join("scene.esn")).unwrap();

    // 1) Compile error is caught cleanly with zero disk changes.
    let bad_syntax = handle(
            &mut session,
            &json!({
                "op": "trial",
                "text": "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return nope; } }\noutput result <- gradient.result;\n",
                "commit": true
            }),
        )
        .unwrap();
    assert_eq!(bad_syntax["passed"], false);
    assert_eq!(bad_syntax["committed"], false);
    assert_eq!(bad_syntax["written"], false);
    assert_eq!(bad_syntax["gates"][0]["name"], "compile");
    assert_eq!(bad_syntax["gates"][0]["passed"], false);
    assert!(
        bad_syntax["fault"]["message"]
            .as_str()
            .unwrap()
            .contains("nope")
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        disk_before
    );

    // 2) NaN output is rejected by the `finite` gate with automatic element `trace`
    //    even when `commit: true`, leaving disk and live session untouched!
    let nan_scene = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { let bad = if icoord().x == 3 && icoord().y == 2 { 0.0 / 0.0 } else { 0.5 }; return vec4(bad, 0.2, 0.4, 1.0); } }\noutput result <- gradient.result;\n";
    let nan_trial = handle(
        &mut session,
        &json!({
            "op": "trial",
            "text": nan_scene,
            "forbid_nonfinite": true,
            "commit": true
        }),
    )
    .unwrap();
    assert_eq!(nan_trial["passed"], false);
    assert_eq!(nan_trial["committed"], false);
    assert_eq!(nan_trial["written"], false);
    let finite_gate = nan_trial["gates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["name"] == "finite")
        .unwrap();
    assert_eq!(finite_gate["passed"], false);
    assert_eq!(finite_gate["nonfinite"], 1);
    assert_eq!(nan_trial["trace"]["at"], json!([3, 2, 0]));
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        disk_before
    );

    // 3) Valid edit passes dry-run trial (`commit: false`), computes diff vs baseline,
    //    and leaves disk untouched.
    let bright_scene = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return vec4(1.0, coord().y / 8.0, 0.5, 1.0); } }\noutput result <- gradient.result;\n";
    let dry = handle(
        &mut session,
        &json!({
            "op": "trial",
            "text": bright_scene,
            "steps": 2,
            "include_png": true,
            "commit": false
        }),
    )
    .unwrap();
    assert_eq!(dry["passed"], true);
    assert_eq!(dry["committed"], false);
    assert_eq!(dry["written"], false);
    assert_eq!(dry["steps"], 2);
    assert!(dry["outputs"][0]["diff"]["changed"].as_u64().unwrap() > 0);
    assert!(dry["outputs"][0]["png"].as_str().is_some());
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        disk_before
    );

    // 4) Valid edit with `commit: true` atomically writes and syncs into live session.
    let promoted = handle(
        &mut session,
        &json!({
            "op": "trial",
            "text": bright_scene,
            "commit": true
        }),
    )
    .unwrap();
    assert_eq!(promoted["passed"], true);
    assert_eq!(promoted["committed"], true);
    assert_eq!(promoted["written"], true);
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        bright_scene
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trial_branches_competes_parallel_worlds_and_promotes_winner_atomically() {
    let (dir, mut session) = session("trial_branches");
    let base_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.2 * gain, coord().y / 8.0, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
    std::fs::write(dir.join("scene.esn"), base_scene).unwrap();
    session.sync();
    handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();

    let broken_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return missing_var; } }\noutput result <- gradient.result;\n";
    let nan_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { let v = if icoord().x == 2 && icoord().y == 1 { 0.0 / 0.0 } else { 0.2 }; return vec4(v, 0.2, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
    let subtle_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.25 * gain, coord().y / 8.0, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
    let bold_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.45 * gain, coord().y / 8.0, 0.8, 1.0); } }\noutput result <- gradient.result;\n";

    // 1) Four competing branches: compile fail + NaN fail + subtle + bold.
    //    Under `select: "max_diff"` with `commit: true`, `bold` wins and
    //    promotes both its scene document and its parameter override.
    let res = handle(
        &mut session,
        &json!({
            "op": "trial",
            "select": "max_diff",
            "commit": true,
            "branches": [
                { "name": "broken", "text": broken_scene },
                { "name": "nan_boom", "text": nan_scene },
                { "name": "subtle", "text": subtle_scene },
                { "name": "bold", "text": bold_scene, "params": { "gain": 2.0 } }
            ]
        }),
    )
    .unwrap();
    assert_eq!(res["passed"], true);
    assert_eq!(res["select"], "max_diff");
    assert_eq!(res["winner"], "bold");
    assert_eq!(res["passed_count"], 2);
    assert_eq!(res["failed_count"], 2);
    assert_eq!(res["committed"], true);
    assert_eq!(res["written"], true);
    assert_eq!(res["params"]["gain"], json!(2.0));
    assert!(res["ir_cache"]["memory_hits"].as_u64().is_some());

    let reports = res["branches"].as_array().unwrap();
    assert_eq!(reports.len(), 4);
    assert_eq!(reports[0]["name"], "broken");
    assert_eq!(reports[0]["passed"], false);
    assert_eq!(reports[0]["selected"], false);
    assert_eq!(reports[1]["name"], "nan_boom");
    assert_eq!(reports[1]["passed"], false);
    assert_eq!(reports[1]["trace"]["at"], json!([2, 1, 0]));
    assert_eq!(reports[2]["name"], "subtle");
    assert_eq!(reports[2]["passed"], true);
    assert_eq!(reports[2]["selected"], false);
    assert_eq!(reports[3]["name"], "bold");
    assert_eq!(reports[3]["passed"], true);
    assert_eq!(reports[3]["selected"], true);

    // Live disk + param both reflect the winning branch.
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        bold_scene
    );
    let graph = handle(&mut session, &json!({ "op": "graph" })).unwrap();
    assert_eq!(graph["params"][0]["name"], "gain");
    assert_eq!(graph["params"][0]["value"], json!(2.0));

    // 2) Param-only parallel sweep (no document edits) commits winner param
    //    without writing disk.
    let sweep = handle(
        &mut session,
        &json!({
            "op": "trial",
            "select": "warm",
            "commit": true,
            "branches": [
                { "name": "cool", "params": { "gain": 0.5 } },
                { "name": "warm", "params": { "gain": 1.75 } }
            ]
        }),
    )
    .unwrap();
    assert_eq!(sweep["passed"], true);
    assert_eq!(sweep["winner"], "warm");
    assert_eq!(sweep["committed"], true);
    assert_eq!(sweep["written"], false);
    assert_eq!(sweep["params"]["gain"], json!(1.75));
    let graph = handle(&mut session, &json!({ "op": "graph" })).unwrap();
    assert_eq!(graph["params"][0]["value"], json!(1.75));

    // 3) When all branches fail, nothing is committed and live state is untouched.
    let all_bad = handle(
        &mut session,
        &json!({
            "op": "trial",
            "commit": true,
            "branches": [
                { "name": "a", "text": broken_scene },
                { "name": "b", "text": nan_scene }
            ]
        }),
    )
    .unwrap();
    assert_eq!(all_bad["passed"], false);
    assert!(all_bad["winner"].is_null());
    assert_eq!(all_bad["committed"], false);
    assert_eq!(all_bad["written"], false);
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        bold_scene
    );

    // 4) Validation errors: duplicate names and unknown `select`.
    let dup = handle(
        &mut session,
        &json!({
            "op": "trial",
            "branches": [
                { "name": "same", "params": { "gain": 1.0 } },
                { "name": "same", "params": { "gain": 2.0 } }
            ]
        }),
    );
    assert!(dup.is_err());
    let bad_sel = handle(
        &mut session,
        &json!({
            "op": "trial",
            "select": "nonexistent",
            "branches": [{ "name": "only", "params": { "gain": 1.0 } }]
        }),
    );
    assert!(bad_sel.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn multi_file_compose_reports_used_ent_path_on_parse_and_compile_errors() {
    let (dir, mut s) = session("compose-error-path");
    s.sync();

    // Parse error inside a newly composed `use`d `.ent` file must report `broken.ent`, not `scene.esn`.
    let bad_parse = "kernel demo.bad@1 {\n    requires { field.write; }\n    output result: Rows<Int>;\n    compute {\n        let i = element();\n        if i > 1 {\n            if i == 2 { 1 }\n        }\n        return 0;\n    }\n}\n";
    let scene_using =
        "use \"broken.ent\";\nnode n: demo.bad@1 { domain = 4; }\noutput result <- n.result;\n";
    let err = handle(
        &mut s,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "broken.ent", "text": bad_parse },
                { "text": scene_using }
            ]
        }),
    )
    .unwrap_err();
    assert_eq!(err["written"], false);
    assert_eq!(err["line"], 7, "expected line 7 in broken.ent: {err}");
    assert!(
        err["path"].as_str().unwrap().ends_with("broken.ent"),
        "expected error path to name broken.ent, not scene.esn: {err}"
    );

    // Compile error inside a used `.ent` file must also report `broken.ent`.
    let bad_compile = "kernel demo.bad@1 {\n    requires { field.write; }\n    output result: Rows<Int>;\n    compute {\n        return vec2(1.0, 2.0);\n    }\n}\n";
    let err2 = handle(
        &mut s,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "broken.ent", "text": bad_compile },
                { "text": scene_using }
            ]
        }),
    )
    .unwrap_err();
    assert_eq!(err2["written"], false);
    assert!(
        err2["path"].as_str().unwrap().ends_with("broken.ent"),
        "expected compile error path to name broken.ent: {err2}"
    );

    // Nested `use` chain (`scene.esn` -> `sub/leaf.ent`) must also resolve `sub/leaf.ent`.
    let scene_nested =
        "use \"sub/leaf.ent\";\nnode n: demo.bad@1 { domain = 4; }\noutput result <- n.result;\n";
    let err3 = handle(
        &mut s,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "sub/leaf.ent", "text": bad_parse },
                { "text": scene_nested }
            ]
        }),
    )
    .unwrap_err();
    assert_eq!(err3["written"], false);
    assert_eq!(err3["line"], 7, "expected line 7 in sub/leaf.ent: {err3}");
    assert!(
        err3["path"].as_str().unwrap().ends_with("leaf.ent"),
        "expected nested use error path to name leaf.ent: {err3}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn document_list_and_all_snapshot_detects_and_folds_in_memory_published_kernels() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-doc-snapshot-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(
            dir.join("kernels/paint.ent"),
            "kernel demo.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.2, 0.3, 0.4, 1.0); }\n}\n",
        )
        .unwrap();
    std::fs::write(
            dir.join("scene.esn"),
            "use \"kernels/paint.ent\";\nnode pic: demo.paint@1 { domain = vec2(4, 4); }\noutput result <- pic.result;\n",
        )
        .unwrap();
    std::fs::write(
        dir.join("tests/smoke.replay"),
        "scene ../scene.esn\nframe 0.0\nexpect 0 0 = 0.2 0.3 0.4 0.02\n",
    )
    .unwrap();

    let mut s = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    s.sync();

    let listed = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
    assert_eq!(listed["memory_backed"], false);
    assert_eq!(listed["root_relative"], "scene.esn");
    let paths: Vec<&str> = listed["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["path"].as_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        vec!["scene.esn", "kernels/paint.ent", "tests/smoke.replay"]
    );
    assert!(listed["in_memory_kernels"].as_array().unwrap().is_empty());

    // Hot-swap `demo.paint@1` purely in memory via `publish`.
    let patched = "kernel demo.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.9, 0.1, 0.1, 1.0); }\n}";
    let _ = handle(&mut s, &json!({ "op": "publish", "source": patched })).unwrap();

    let listed2 = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
    let mem = listed2["in_memory_kernels"].as_array().unwrap();
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0]["id"], "demo.paint@1");
    assert_eq!(mem[0]["owner"], "kernels/paint.ent");

    // `all: true` + `include_published: true` folds the live kernel into `kernels/paint.ent`.
    let snap = handle(
        &mut s,
        &json!({ "op": "document", "all": true, "include_published": true }),
    )
    .unwrap();
    assert_eq!(snap["folded_kernels"], json!(["demo.paint@1"]));
    assert!(snap["in_memory_kernels"].as_array().unwrap().is_empty());
    let paint_doc = snap["documents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["path"] == "kernels/paint.ent")
        .unwrap();
    assert!(
        paint_doc["text"]
            .as_str()
            .unwrap()
            .contains("vec4(0.9, 0.1, 0.1, 1.0)"),
        "expected folded publish body: {paint_doc}"
    );

    // Verify a `Kept` in-memory session reports `memory_backed: true`.
    let base = std::sync::Arc::new(entelechy_session::Disk::default());
    let kept = std::sync::Arc::new(entelechy_session::Kept::new(base));
    let stage_scene = std::path::PathBuf::from("__stage_test__/scene.esn");
    use entelechy_session::Store;
    kept.write(
            &stage_scene,
            b"kernel m.k@1 {\n requires { field.write; }\n output result: Rows<Int>;\n compute { return 7; }\n}\nnode n: m.k@1 { domain = 1; }\noutput result <- n.result;\n",
        )
        .unwrap();
    let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let mut mem_session = Session::open_in(kept, &stage_scene, None, runtime);
    mem_session.sync();
    let mem_list = handle(&mut mem_session, &json!({ "op": "document", "list": true })).unwrap();
    assert_eq!(mem_list["memory_backed"], true);
    assert_eq!(mem_list["root_relative"], "scene.esn");

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn atomic_multi_kernel_publish_swaps_all_or_none_and_status_reports_bottleneck() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-atomic-batch-publish-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Float>;
    compute { return 0.25; }
}
kernel pair.cons@1 {
    requires { field.read; field.write; }
    input src: Grid<Float>;
    output picture: Image;
    compute {
        let v = sample(src);
        return vec4(v, 0.0, 0.0, 1.0);
    }
}
node p: pair.prod@1 { domain = vec2(4, 4); }
node c: pair.cons@1 { src <- p.val; domain = vec2(4, 4); }
output result <- c.picture;
";
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, scene).unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(
        std::sync::Arc::new(entelechy_session::Disk::default()),
        &scene_path,
        None,
        built.runtime,
    );
    let _ = session.sync();

    let before_ks = handle(&mut session, &json!({ "op": "kernels" })).unwrap();
    let gen_of = |id: &str| {
        before_ks["kernels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["id"] == id)
            .unwrap()["generation"]
            .as_u64()
            .unwrap()
    };
    let prod_g = gen_of("pair.prod@1");
    let cons_g = gen_of("pair.cons@1");

    // 1. Atomic multi-kernel interface change (Float -> Vec4 across producer & consumer) succeeds in one revision!
    let prod_v2 = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Vec4>;
    compute { return vec4(0.8, 0.4, 0.2, 1.0); }
}";
    let cons_v2 = "\
kernel pair.cons@1 {
    requires { field.read; field.write; }
    input src: Grid<Vec4>;
    output picture: Image;
    compute { return sample(src); }
}";
    let batch_ok = handle(
        &mut session,
        &json!({
            "op": "publish",
            "sources": [
                { "source": prod_v2, "expect": prod_g },
                { "source": cons_v2, "expect": cons_g }
            ]
        }),
    )
    .expect("atomic batch publish");
    assert_eq!(batch_ok["atomic"], true);
    assert_eq!(batch_ok["count"], 2);
    let prod_g2 = batch_ok["published"][0]["generation"].as_u64().unwrap();
    let cons_g2 = batch_ok["published"][1]["generation"].as_u64().unwrap();
    assert!(prod_g2 > prod_g);
    assert!(cons_g2 > cons_g);

    let _ = handle(&mut session, &json!({ "op": "evaluate" })).expect("evaluate after swap");
    // `status.last_frame` exposes structured `device`, `bottleneck`, and `nodes[].share_pct`.
    let st = handle(&mut session, &json!({ "op": "status" })).unwrap();
    assert!(st["last_frame"]["device"].is_object());
    assert!(st["last_frame"]["bottleneck"]["node"].is_string());
    assert!(st["last_frame"]["nodes"][0]["share_pct"].is_number());
    let px = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((px["values"][0][0].as_f64().unwrap() - 0.8).abs() < 1e-4);

    // 2. Failing second kernel (stale expect) refuses the ENTIRE batch — first kernel stays untouched!
    let prod_v3 = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Vec4>;
    compute { return vec4(0.1, 0.9, 0.1, 1.0); }
}";
    let stale_err = handle(
        &mut session,
        &json!({
            "op": "publish",
            "sources": [
                { "source": prod_v3, "expect": prod_g2 },
                { "source": cons_v2, "expect": 99 }
            ]
        }),
    )
    .unwrap_err();
    assert!(stale_err["message"].as_str().unwrap().contains("99"));

    // Confirm `pair.prod@1` stayed untouched at generation 2 (0.8 red, not 0.1)!
    let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let px2 = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((px2["values"][0][0].as_f64().unwrap() - 0.8).abs() < 1e-4);

    // 3. `attention` change-aware `include_frame: "if_changed"` skips unchanged and attaches PNG on change!
    let att_png = handle(
        &mut session,
        &json!({ "op": "attention", "include_frame": true }),
    )
    .unwrap();
    let vseq = att_png["visual_seq"].as_u64().unwrap();
    assert_eq!(att_png["frame"]["format"], "png");
    assert!(att_png["frame"]["luma_mean"].as_f64().unwrap() > 0.3);
    let promoted = crate::mcp::tool_result(Ok(att_png.clone()));
    assert_eq!(promoted["content"][1]["type"], "image");
    assert_eq!(promoted["content"][1]["mimeType"], "image/png");

    let att_same = handle(
        &mut session,
        &json!({ "op": "attention", "since_visual": vseq, "include_frame": "if_changed" }),
    )
    .unwrap();
    assert_eq!(att_same["frame"]["unchanged"], true);
    assert!(att_same["frame"].get("data").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refused_multi_document_compose_retains_draft_and_retries_with_single_file_edit() {
    let (dir, mut session) = session("compose_draft_retry");
    session.sync();

    let doc_a = "fn base_val() -> Int { return 3; }\n";
    let doc_b_broken = "\
use \"a.ent\";
fn helper() -> Int { return undefined_sym; }
kernel draft.run@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return base_val() + helper(); }
}
";
    let scene_new = "\
use \"kernels/b.ent\";
node run: draft.run@1 { domain = 1; }
output result <- run.result;
";

    // 1. Atomic multi-file compose fails in `kernels/b.ent`: nothing reaches disk,
    //    but all three candidate documents stay staged in memory under `draft`.
    let err = handle(
        &mut session,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "kernels/a.ent", "text": doc_a },
                { "path": "kernels/b.ent", "text": doc_b_broken },
                { "text": scene_new }
            ]
        }),
    )
    .unwrap_err();
    assert_eq!(err["written"], false, "{err}");
    assert!(!dir.join("kernels/a.ent").exists());
    assert!(!dir.join("kernels/b.ent").exists());
    let draft_id = err["draft"].as_str().expect("refusal carries draft id");
    assert!(!draft_id.is_empty());
    assert_eq!(
        err["draft_documents"],
        json!(["kernels/a.ent", "kernels/b.ent", "scene.esn"])
    );

    // 2. Patch ONLY `kernels/b.ent` using a declarative target-less upsert edit
    //    directly on the staged draft text — no need to resend `a.ent` or `scene.esn`!
    let ok = handle(
        &mut session,
        &json!({
            "op": "compose",
            "draft": draft_id,
            "path": "kernels/b.ent",
            "edits": [{
                "text": "fn extra() -> Int { return 4; }\nfn helper() -> Int { return extra(); }"
            }]
        }),
    )
    .unwrap();
    assert_eq!(ok["written"], true, "{ok}");
    assert!(dir.join("kernels/a.ent").exists());
    assert!(dir.join("kernels/b.ent").exists());

    let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let read = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(read["values"], json!([7]), "{read}");

    // 3. Draft is automatically cleared once committed.
    let gone = handle(&mut session, &json!({ "op": "compose", "draft": draft_id })).unwrap_err();
    assert!(
        gone["message"]
            .as_str()
            .unwrap()
            .contains("no compose draft is staged"),
        "{gone}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refused_multi_document_compose_retains_valid_siblings_when_one_edit_fails() {
    let (dir, mut session) = session("compose_draft_partial");
    session.sync();

    let good_kernel = "\
kernel sibling.one@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 42; }
}
";
    // `kernels/good.ent` resolves cleanly while `scene.esn` has a bad removal edit.
    let err = handle(
        &mut session,
        &json!({
            "op": "compose",
            "documents": [
                { "path": "kernels/good.ent", "text": good_kernel },
                { "edits": [{ "node": "does_not_exist", "text": null }] }
            ]
        }),
    )
    .unwrap_err();
    assert_eq!(err["written"], false, "{err}");
    assert!(!dir.join("kernels/good.ent").exists());
    assert_eq!(err["draft_documents"], json!(["kernels/good.ent"]));

    // Resume active draft via `draft: true` and send only the fixed scene edits.
    let ok = handle(
            &mut session,
            &json!({
                "op": "compose",
                "draft": true,
                "edits": [{
                    "text": "use \"kernels/good.ent\";\nnode answer: sibling.one@1 { domain = 1; }\noutput result <- answer.result;"
                }]
            }),
        )
        .unwrap();
    assert_eq!(ok["written"], true, "{ok}");
    let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let read = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(read["values"], json!([42]), "{read}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compose_draft_guards_external_edits_isolates_plain_compose_and_clears() {
    let (dir, mut session) = session("compose_draft_guards");
    session.sync();

    let err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "kernels/ok.ent", "text": "fn k() -> Int { return 1; }\n" },
                    { "text": "use \"kernels/ok.ent\";\nnode broken: missing.k@1 {}\noutput result <- broken.result;\n" }
                ]
            }),
        )
        .unwrap_err();
    let draft_id = err["draft"].as_str().unwrap().to_owned();

    // Wrong draft id is refused and echoes the active draft id.
    let wrong = handle(
        &mut session,
        &json!({ "op": "compose", "draft": "deadbeef" }),
    )
    .unwrap_err();
    assert_eq!(wrong["draft"], draft_id, "{wrong}");

    // External disk edit to a staged untouched file blocks stale draft resume.
    let scene_path = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene_path).unwrap();
    std::fs::write(&scene_path, format!("// external edit\n{original}")).unwrap();
    let stale = handle(
        &mut session,
        &json!({
            "op": "compose",
            "draft": draft_id,
            "path": "kernels/ok.ent",
            "text": "fn k() -> Int { return 2; }\n"
        }),
    )
    .unwrap_err();
    assert!(
        stale["message"]
            .as_str()
            .unwrap()
            .contains("changed in the store"),
        "{stale}"
    );

    // Explicit discard with `draft: null` clears it cleanly.
    let cleared = handle(&mut session, &json!({ "op": "compose", "draft": null })).unwrap();
    assert_eq!(cleared["draft_cleared"], true);
    assert_eq!(cleared["written"], false);
    let cleared_again = handle(&mut session, &json!({ "op": "compose", "draft": null })).unwrap();
    assert_eq!(cleared_again["draft_cleared"], false);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quickstart_guide_templates_compile_and_run_cleanly_and_overflow_carries_wrap_hint() {
    let (dir, mut session) = session("quickstart-verify");
    session.sync();

    let ans = handle(&mut session, &json!({ "op": "help", "name": "quickstart" })).unwrap();
    let guide = ans["guide"].as_str().expect("quickstart guide text");
    assert!(guide.contains("mul_wrap") && guide.contains("loop count with acc = init"));

    // Extract every ```ent ... ``` / ```esn ... ``` pair from the guide and
    // verify each compiles and evaluates cleanly in a real session.
    let mut blocks: Vec<(&str, String)> = Vec::new();
    let mut rest = guide;
    while let Some(open) = rest.find("```") {
        let after_open = &rest[open + 3..];
        let Some(nl) = after_open.find('\n') else {
            break;
        };
        let lang = after_open[..nl].trim();
        let body_start = &after_open[nl + 1..];
        let Some(close) = body_start.find("\n```") else {
            break;
        };
        if lang == "ent" || lang == "esn" {
            blocks.push((lang, body_start[..close].to_owned()));
        }
        rest = &body_start[close + 4..];
    }
    assert_eq!(
        blocks.len(),
        6,
        "expected 3 paired (ent, esn) starter templates in quickstart"
    );

    let ent_paths = ["kernels/pic.ent", "kernels/game.ent", "kernels/audio.ent"];
    for (pair_idx, pair) in blocks.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(pair[0].0, "ent");
        assert_eq!(pair[1].0, "esn");
        let composed = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": ent_paths[pair_idx], "text": pair[0].1 },
                    { "text": pair[1].1 }
                ]
            }),
        )
        .unwrap_or_else(|e| panic!("quickstart template {pair_idx} failed to compose: {e}"));
        assert_eq!(composed["written"], true);
        handle(
            &mut session,
            &json!({ "op": "evaluate", "window": [32, 18], "time": 0.25 }),
        )
        .unwrap_or_else(|e| panic!("quickstart template {pair_idx} failed to evaluate: {e}"));
    }

    // Runtime integer overflow keeps its exact message and attaches a wrapping hint.
    let overflow_scene = "node boom: kernel {\n\
            requires { field.write; }\n\
            output result: Rows<Int>;\n\
            domain = 4;\n\
            compute { return (element() + 1) * 2000000000; }\n\
        }\n\
        output result <- boom.result;\n";
    handle(
        &mut session,
        &json!({ "op": "compose", "text": overflow_scene }),
    )
    .unwrap();
    let err = handle(&mut session, &json!({ "op": "evaluate" })).unwrap_err();
    assert!(
        err["message"]
            .as_str()
            .unwrap()
            .contains("integer overflow"),
        "{err}"
    );
    assert!(
        err["hint"].as_str().unwrap().contains("mul_wrap"),
        "expected wrapping builtin hint on integer overflow: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oversized_type_error_preview_stays_concise() {
    let (dir, mut session) = session("oversized_preview");
    let _ = session.sync();
    let huge = "a".repeat(5000);
    let err = handle(
        &mut session,
        &json!({
            "op": "compose",
            "documents": { "kernels/big.ent": huge }
        }),
    )
    .unwrap_err();
    let msg = err["message"].as_str().unwrap();
    assert!(
        msg.len() < 512,
        "error message should summarize oversized object, got {} bytes",
        msg.len()
    );
    assert!(
        msg.contains("object with 1 key: \"kernels/big.ent\""),
        "expected concise key summary, got: {msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_png_alpha_false_produces_opaque_rgb() {
    let (dir, mut session) = session("read_png_alpha_false");
    let _ = session.sync();
    handle(
        &mut session,
        &json!({
            "op": "compose",
            "text": "node hdr: kernel {\n\
                requires { field.write; }\n\
                output result: Image;\n\
                domain = vec2(2, 2);\n\
                compute { return vec4(1.0, 0.5, 0.0, 0.0); }\n\
            }\n\
            output result <- hdr.result;\n"
        }),
    )
    .unwrap();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

    let transparent = handle(&mut session, &json!({ "op": "read", "format": "png" })).unwrap();
    let raw_t = crate::organ::decode_base64(transparent["data"].as_str().unwrap()).unwrap();
    let dec_t = entelechy_formats::png::decode(&raw_t).unwrap();
    assert_eq!(dec_t.channels, 4);
    assert_eq!(dec_t.samples[3], 0.0);

    let opaque = handle(
        &mut session,
        &json!({ "op": "read", "format": "png", "alpha": false }),
    )
    .unwrap();
    let raw_o = crate::organ::decode_base64(opaque["data"].as_str().unwrap()).unwrap();
    let dec_o = entelechy_formats::png::decode(&raw_o).unwrap();
    assert_eq!(dec_o.channels, 4);
    assert!((dec_o.samples[0] - 1.0).abs() < 0.02);
    assert!((dec_o.samples[1] - 0.5).abs() < 0.02);
    assert_eq!(dec_o.samples[3], 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}
