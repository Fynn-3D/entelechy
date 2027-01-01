use super::*;

/// Peak 1 (`op: "grad"`) + Peak 2 (`op: "universe"`): parallel Darwinian
/// evolution over a non-convex double-well landscape where a single
/// gradient-descent trajectory gets trapped in a false local minimum,
/// while 4 CoW-forked parallel universes explore both basins via `grad`
/// and atomically merge the global optimum back into `main`.
#[test]
fn multiverse_darwinian_evolution_combines_grad_and_universe_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-multiverse-darwin-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Double-well objective:
    //   L(x, y) = 0.05 * (x^2 - 4)^2 + 0.5 * x + (y - 1)^2
    // False local minimum near x ~ +1.87 (L ~ +0.94);
    // True global minimum near x ~ -2.12 (L ~ -1.03, y = 1.0).
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
kernel well.init@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.0; }
}

kernel well.counter@1 {
    requires { field.read; field.write; }
    input prev: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(prev) + 1.0; }
}

kernel well.loss@1 {
    requires { field.write; }
    param x: Float = 0.5;
    param y: Float = 0.0;
    output result: Rows<Float>;
    compute {
        let q = x * x - 4.0;
        let dy = y - 1.0;
        return 0.05 * q * q + 0.5 * x + dy * dy;
    }
}

param x: Float = 0.5;
param y: Float = 0.0;

node c0: well.init@1 { domain = 4; }
node counter: well.counter@1 {
    prev <~ counter.result from c0.result;
    domain = 4;
}
node loss: well.loss@1 {
    x = x;
    y = y;
    domain = 1;
}

output loss <- loss.result;
output ticks <- counter.result;
"#,
    )
    .unwrap();

    let mut session = entelechy_session::Session::open(&scene_path, None, 1 << 20);
    session.sync();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

    // Verify `kernels` exposes semantic `IrHash` and `status` exposes `prepared_cache`.
    let kernels_reply = handle(&mut session, &json!({ "op": "kernels" })).unwrap();
    let kernel_list = kernels_reply["kernels"].as_array().unwrap();
    let user_kernels: Vec<&Json> = kernel_list
        .iter()
        .filter(|k| k["generation"].as_u64() != Some(0))
        .collect();
    assert_eq!(user_kernels.len(), 3);
    assert!(
        user_kernels
            .iter()
            .all(|k| { k["semantic_hash"].as_str().is_some_and(|h| h.len() == 64) }),
        "every published non-native kernel must expose a 64-char semantic_hash: {kernels_reply}"
    );

    // Fork 4 parallel universes exploring distinct basins in zero-copy CoW.
    let seeds: [(&str, f64, f64); 4] = [
        ("basin_neg", -3.0, -1.5),
        ("basin_mid_neg", -0.5, 2.5),
        ("basin_mid_pos", 0.5, -0.5),
        ("basin_pos", 3.0, 2.0),
    ];
    for (name, sx, sy) in seeds {
        let forked = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "fork",
                "name": name,
                "from": "main",
                "params": { "x": sx, "y": sy }
            }),
        )
        .unwrap();
        assert_eq!(forked["branch"], name);
    }

    // Run reverse-mode `grad` descent inside each parallel universe!
    let mut results: Vec<(&str, f64, f64, f64)> = Vec::new();
    for (name, mut px, mut py) in seeds {
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "checkout", "target": name }),
        )
        .unwrap();
        let mut last_val = f64::INFINITY;
        for _ in 0..25 {
            let g = handle(
                &mut session,
                &json!({ "op": "grad", "output": "loss", "wrt": ["x", "y"] }),
            )
            .unwrap();
            last_val = g["value"].as_f64().unwrap();
            let gx = g["params"]["x"].as_f64().unwrap();
            let gy = g["params"]["y"].as_f64().unwrap();
            px -= 0.15 * gx;
            py -= 0.25 * gy;
            handle(
                &mut session,
                &json!({ "op": "param", "values": { "x": px, "y": py } }),
            )
            .unwrap();
        }
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": format!("converged_{name}") }),
        )
        .unwrap();
        results.push((name, last_val, px, py));
    }

    // Verify `basin_pos` got trapped in the false local minimum (loss > +0.8),
    // while `basin_neg` discovered the true global minimum (loss < -0.95)!
    let pos = results.iter().find(|r| r.0 == "basin_pos").unwrap();
    assert!(
        pos.1 > 0.8 && pos.2 > 1.5,
        "basin_pos should be trapped in false local min: {pos:?}"
    );
    let winner = results.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    assert!(
        winner.1 < -0.95 && winner.2 < -1.8 && (winner.3 - 1.0).abs() < 0.05,
        "winning universe must reach global minimum near (-2.1, 1.0): {results:?}"
    );

    // Atomically merge the winning reality back into `main` and check it out.
    let merged = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "merge",
            "from": winner.0,
            "into": "main",
            "checkout": true
        }),
    )
    .unwrap();
    assert!(merged["universe"]["merged_from"].is_string());

    // Evaluate `main` and confirm live reality now holds the global minimum!
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let main_loss = handle(
        &mut session,
        &json!({ "op": "read", "output": "loss", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!(
        main_loss < -0.95,
        "merged main must produce global minimum loss < -0.95, got {main_loss}"
    );

    // Drop all 4 experimental branches and verify `status` & `tree` stay clean.
    for (name, _, _) in seeds {
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "drop", "target": name }),
        )
        .unwrap();
    }
    let status = handle(&mut session, &json!({ "op": "status" })).unwrap();
    assert_eq!(status["universe"]["head_branch"], "main");
    assert_eq!(status["universe"]["branches"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies semantic `IrHash` alpha-equivalence detection in `universe diff`,
/// O(1) compiled pipeline reuse across law branches, and MCP tool schema/call.
#[test]
fn multiverse_semantic_ir_hash_diff_law_branching_and_mcp_tool() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-multiverse-laws-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let x = float(element());
        return x * 2.0 + 1.0;
    }
}
node f: law.f@1 { domain = 8; }
output result <- f.result;
"#,
    )
    .unwrap();

    let mut session = entelechy_session::Session::open(&scene_path, None, 1 << 20);
    session.sync();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

    // Fork `law_alpha` and hot-swap an alpha-equivalent Kernel (renamed local + comment).
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "fork", "name": "law_alpha", "checkout": true }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({
            "op": "publish",
            "source": r#"
// Alpha-equivalent rewrite: different comment & local variable name, exact same math.
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let idx_f = float(element());
        return idx_f * 2.0 + 1.0;
    }
}
"#
        }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit" }),
    )
    .unwrap();

    // Diff `main` -> `law_alpha`: must classify `law.f@1` under `alpha_equivalent`,
    // with ZERO semantic `changed` kernels and `prepared_cache.hits >= 1`!
    let diff_alpha = handle(
        &mut session,
        &json!({ "op": "universe", "action": "diff", "from": "main", "to": "law_alpha" }),
    )
    .unwrap();
    assert_eq!(
        diff_alpha["kernels"]["changed"].as_array().unwrap().len(),
        0
    );
    let alpha_list = diff_alpha["kernels"]["alpha_equivalent"]
        .as_array()
        .unwrap();
    assert_eq!(alpha_list.len(), 1);
    assert_eq!(alpha_list[0]["id"], "law.f@1");

    let status = handle(
        &mut session,
        &json!({ "op": "universe", "action": "status" }),
    )
    .unwrap();
    assert!(
        status["prepared_cache"]["hits"].as_u64().unwrap() >= 1,
        "alpha-equivalent law publish must hit semantic IrHash prepared_cache: {status}"
    );

    // Fork `law_beta` from `main` with a genuinely different mathematical law (`* 5.0`).
    handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "law_beta", "from": "main", "checkout": true }),
        )
        .unwrap();
    handle(
        &mut session,
        &json!({
            "op": "publish",
            "source": r#"
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let x = float(element());
        return x * 5.0 + 1.0;
    }
}
"#
        }),
    )
    .unwrap();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let beta_val = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 2, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!((beta_val - 11.0).abs() < 1e-5, "beta at index 2 == 11.0");

    let diff_beta = handle(
        &mut session,
        &json!({ "op": "universe", "action": "diff", "from": "main", "to": "law_beta" }),
    )
    .unwrap();
    let changed = diff_beta["kernels"]["changed"].as_array().unwrap();
    assert_eq!(changed.len(), 1);
    assert_ne!(changed[0]["from_hash"], changed[0]["to_hash"]);

    // Switching back to `main` reinstates the original `law.f@1` (* 2.0) in O(1)!
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "checkout", "target": "main" }),
    )
    .unwrap();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let main_val = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 2, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!(
        (main_val - 5.0).abs() < 1e-5,
        "main reinstated at index 2 == 5.0"
    );

    // Verify MCP tool auto-derivation includes `universe`.
    let mcp_tools = crate::mcp::protocol_tools();
    let uni_tool = mcp_tools
        .iter()
        .find(|t| t.name == "universe")
        .expect("MCP protocol_tools must expose `universe`");
    assert!(uni_tool.input_schema["properties"]["action"].is_object());
    assert!(uni_tool.input_schema["properties"]["params"].is_object());

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn shared_attention_tracks_human_focus_probes_fields_crops_png_and_marks_reticle() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-attention-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"
node cam: kernel {
    requires { field.write; }
    output result: Rows<Vec3>;
    domain = 1;
    compute { return vec3(1.5, 2.25, -6.75); }
}
node view: kernel {
    requires { field.write; }
    output color: Image;
    output depth: Grid<Float>;
    domain = vec2(64, 64);
    compute {
        let u = coord().x / 64.0;
        let v = coord().y / 64.0;
        return { color: vec4(u, v, 0.25, 1.0), depth: 1.0 + u * 10.0 + v * 20.0 };
    }
}
output result <- view.color;
output depth <- view.depth;
output cam <- cam.result;
"#,
    )
    .unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    let mut play = entelechy_stage::Play::new(|| 10.0);
    let view = entelechy_stage::View {
        window: [640.0, 640.0],
        scale: 2.0,
        rate: 0.0,
        queued: 0,
    };
    let shown = match play.frame(&mut session, view) {
        entelechy_stage::Frame::Shown(shown) => shown,
        _ => panic!("expected shown frame"),
    };
    assert!(play.confirm(&mut session));
    play.landed(
        Some(entelechy_stage::Placement {
            x: 0,
            y: 0,
            width: 640,
            height: 640,
        }),
        (64, 64),
    );

    // Simulate human hover, clean click at (320, 160) -> output (32, 16), then focus loss.
    play.pointer(320.0, 160.0);
    play.button(0, true);
    play.button(0, false);
    play.wheel(0.0, 1.5);
    play.focused(false);

    let summary = crate::attention::summary_json(&play);
    assert_eq!(summary["focused"], false);
    assert_eq!(summary["last_click"]["at"], json!([32.0, 16.0]));
    assert!(summary["seq"].as_u64().unwrap() >= 3);

    // Full two-way attention op: probe click + extra nodes + 32x32 PNG crop + live reticle mark.
    let req = json!({
        "op": "attention",
        "probe": true,
        "crop": 32,
        "nodes": ["view.depth", "cam"],
        "mark": { "target": "click", "label": "Gem Highlight", "ttl_s": 5.0 },
    });
    assert!(ops::check(&req).is_ok());
    let ans =
        crate::attention::handle_window(&mut session, &mut play, view, Some(shown.picture), &req)
            .expect("window attention op succeeds");
    assert_eq!(ans["window"], true);
    assert_eq!(ans["probe"]["source"], "click");
    assert_eq!(ans["probe"]["pixel"], json!([32, 16]));
    assert_eq!(ans["probe"]["rgba"][0], json!(0.5));
    assert_eq!(ans["probe"]["rgba"][1], json!(0.25));
    assert_eq!(ans["probe"]["nodes"]["view.depth"]["at"], json!([32, 16]));
    assert_eq!(ans["probe"]["nodes"]["view.depth"]["value"], json!(11.0));
    assert_eq!(
        ans["probe"]["nodes"]["cam"]["value"],
        json!({ "x": 1.5, "y": 2.25, "z": -6.75 })
    );
    assert_eq!(ans["crop"]["width"], 32);
    assert_eq!(ans["crop"]["height"], 32);
    assert_eq!(ans["crop"]["format"], "png");
    let crop_b64 = ans["crop"]["data"].as_str().unwrap();
    let crop_bytes = entelechy_formats::base64::unbase64(crop_b64).unwrap();
    assert_eq!(&crop_bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(ans["mark"]["label"], "Gem Highlight");
    assert!(play.active_reticle().is_some());

    // Clear the AI reticle cleanly.
    let cleared = crate::attention::handle_window(
        &mut session,
        &mut play,
        view,
        Some(shown.picture),
        &json!({ "op": "attention", "mark": null }),
    )
    .unwrap();
    assert!(cleared.get("mark").is_none());
    assert!(play.active_reticle().is_none());

    // Self-hosted Pixel Atom Pen (`pin: true`): clicking a pixel via `attention`
    // advances `seq` / `visual_seq`, records `last_click`, probes exact pixel
    // RGBA/hex, and places a persistent labeled Solar-Gold reticle mark.
    let seq_before = play.attention().seq();
    let vis_before = play.visual_seq();
    let pin_req = json!({
        "op": "attention",
        "at": [32, 16],
        "probe": true,
        "pin": true,
    });
    assert!(ops::check(&pin_req).is_ok());
    let pin_ans = crate::attention::handle_window(
        &mut session,
        &mut play,
        view,
        Some(shown.picture),
        &pin_req,
    )
    .expect("pixel pin attention op succeeds");
    assert_eq!(pin_ans["probe"]["source"], "at");
    assert_eq!(pin_ans["probe"]["pixel"], json!([32, 16]));
    assert!(play.attention().seq() > seq_before);
    assert!(play.visual_seq() > vis_before);
    assert_eq!(play.visual_reason(), "pin");
    assert_eq!(pin_ans["last_click"]["at"], json!([32.0, 16.0]));
    assert!(
        pin_ans["mark"]["label"]
            .as_str()
            .is_some_and(|s| s.starts_with("(32,16) #")),
        "auto-labeled pin mark: {}",
        pin_ans["mark"]
    );
    assert!(play.active_reticle().is_some());
    play.clear_attention_mark();

    // Verify MCP tool schema exposes `attention` AND promotes `crop.data` to native `image/png`.
    struct LocalAttentionHost(Session);
    impl crate::mcp::McpHost for LocalAttentionHost {
        fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json> {
            let mut req = serde_json::Map::new();
            req.insert("op".to_owned(), json!(name));
            if let Some(obj) = arguments.as_object() {
                for (k, v) in obj {
                    req.insert(k.clone(), v.clone());
                }
            }
            handle(&mut self.0, &Json::Object(req))
        }

        fn resources(&self) -> Vec<crate::mcp::ResourceSpec> {
            Vec::new()
        }

        fn read_resource(&mut self, _uri: &str) -> Result<(String, &'static str), Json> {
            Err(json!({ "message": "unused" }))
        }
    }
    let mut host = LocalAttentionHost(session);
    let reply = crate::mcp::handle_message(
        &mut host,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "attention",
                "arguments": { "at": [32, 16], "probe": true, "crop": 32 }
            }
        }),
    )
    .expect("mcp reply");
    let content = reply["result"]["content"].as_array().unwrap();
    assert!(
        content
            .iter()
            .any(|c| c["type"] == "image" && c["mimeType"] == "image/png"),
        "attention crop must be promoted to native MCP image/png block: {reply}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
/// Four completely different architectural variants of one game ("Dig")
/// coexist inside ONE Session: isolated CoW `fork`, auto-isolated plain
/// `fork` on `compose`, envelope `"universe"` routing leaving `HEAD` and
/// disk untouched, 2x2 live `stage`, batch `step`, cross-workspace atomic
/// `merge` of the winner into `main`, disk `save`, and clean `drop` GC.
#[test]
fn parallel_multiverse_four_dig_variants_compose_stage_merge_and_save_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-dig-multiverse-{}",
        std::process::id()
    ));
    let save_dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-dig-saved-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&save_dir);
    std::fs::create_dir_all(&dir).unwrap();

    let base_scene = "\
node dig_voxel: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.90, 0.55, 0.15, 1.0); }\n\
}\n\
output result <- dig_voxel.result;\n";
    std::fs::write(dir.join("scene.esn"), base_scene).unwrap();

    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Fork 3 sibling architectures of "Dig":
    // - `dig_sand` & `dig_sdf` explicitly isolated + mounted on the stage
    // - `dig_mech` plain fork (NOT isolated up front) to prove auto-isolation on `compose`!
    let f_sand = handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "dig_sand", "isolate": true, "stage": true }),
        )
        .expect("fork dig_sand");
    assert_eq!(f_sand["isolated"], true);
    assert_eq!(f_sand["staged"], true);

    handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "dig_sdf", "isolate": true, "stage": true }),
        )
        .expect("fork dig_sdf");
    let f_mech = handle(
        &mut session,
        &json!({ "op": "universe", "action": "fork", "name": "dig_mech" }),
    )
    .expect("fork dig_mech");
    assert_eq!(f_mech["isolated"], false);

    // Concurrently rewrite EACH branch's full topology via envelope `"universe"` routing!
    let sand_scene = "\
node sand_grid: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.10, 0.80, 0.90, 1.0); }\n\
}\n\
output result <- sand_grid.result;\n";
    let sdf_scene = "\
node clay_sdf: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.20, 0.90, 0.35, 1.0); }\n\
}\n\
output result <- clay_sdf.result;\n";
    let mech_scene = "\
node mech_drill: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.70, 0.25, 0.95, 1.0); }\n\
}\n\
output result <- mech_drill.result;\n";

    handle(
        &mut session,
        &json!({ "op": "compose", "universe": "dig_sand", "text": sand_scene }),
    )
    .expect("compose dig_sand");
    handle(
        &mut session,
        &json!({ "op": "compose", "universe": "dig_sdf", "text": sdf_scene }),
    )
    .expect("compose dig_sdf");
    handle(
        &mut session,
        &json!({ "op": "compose", "universe": "dig_mech", "text": mech_scene }),
    )
    .expect("compose dig_mech auto-isolates");

    // Verify disk on `main` is completely untouched and HEAD stayed on `main`.
    assert_eq!(
        std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
        base_scene,
        "isolated parallel edits must never mutate main on disk"
    );
    let status = handle(
        &mut session,
        &json!({ "op": "universe", "action": "status" }),
    )
    .expect("universe status");
    assert_eq!(status["head"]["branch"], "main");
    assert_eq!(
        status["branches"]["dig_mech"]["isolated"], true,
        "plain fork must auto-isolate on compose"
    );

    // Stage all 4 worlds into a 2x2 live split-screen grid.
    let stage = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "stage",
            "branches": ["main", "dig_sand", "dig_sdf", "dig_mech"],
            "focus": "dig_sdf"
        }),
    )
    .expect("stage 4 dig variants");
    assert_eq!(stage["active"], true);
    assert_eq!(stage["cols"], 2);
    assert_eq!(stage["rows"], 2);
    assert_eq!(stage["focused_branch"], "dig_sdf");

    // Batch-step two variants in one call.
    let stepped = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "step",
            "branches": ["dig_sand", "dig_sdf"],
            "steps": 3
        }),
    )
    .expect("batch step");
    assert_eq!(stepped["batch"], true);
    assert_eq!(stepped["results"].as_array().unwrap().len(), 2);

    // Read each variant's output via `"universe"` routing and confirm distinct colors!
    for (branch, want_r, want_g) in [
        ("main", 0.90f64, 0.55f64),
        ("dig_sand", 0.10, 0.80),
        ("dig_sdf", 0.20, 0.90),
        ("dig_mech", 0.70, 0.25),
    ] {
        handle(
            &mut session,
            &json!({ "op": "evaluate", "universe": branch }),
        )
        .expect("eval variant");
        let read = handle(
            &mut session,
            &json!({ "op": "read", "universe": branch, "output": "result", "from": 0, "count": 1 }),
        )
        .expect("read variant");
        let r = read["values"][0][0].as_f64().unwrap();
        let g = read["values"][0][1].as_f64().unwrap();
        assert!(
            (r - want_r).abs() < 1e-3 && (g - want_g).abs() < 1e-3,
            "variant `{branch}` expected ({want_r}, {want_g}), got ({r}, {g})"
        );
    }

    // Save `dig_sand` must be refused until `save_dir` is explicitly granted via `--allow file.write`.
    std::fs::create_dir_all(&save_dir).unwrap();
    let refused_save = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "save",
            "target": "dig_sand",
            "dir": save_dir.display().to_string()
        }),
    );
    assert!(
        refused_save.is_err(),
        "universe save without allow_writes must be refused"
    );
    session.allow_writes(&save_dir).unwrap();

    // Save `dig_sand` cleanly to the allowed project directory on disk.
    let saved = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "save",
            "target": "dig_sand",
            "dir": save_dir.display().to_string()
        }),
    )
    .expect("save dig_sand");
    assert_eq!(saved["branch"], "dig_sand");
    let saved_text = std::fs::read_to_string(save_dir.join("scene.esn")).unwrap();
    assert!(saved_text.contains("sand_grid"), "saved file: {saved_text}");

    // Atomically merge winning topology (`dig_sdf`) into `main`.
    handle(
            &mut session,
            &json!({ "op": "universe", "action": "merge", "from": "dig_sdf", "into": "main", "checkout": true }),
        )
        .expect("merge dig_sdf into main");
    handle(&mut session, &json!({ "op": "evaluate" })).expect("eval merged main");
    let merged_read = handle(
        &mut session,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .expect("read merged main");
    assert!(
        (merged_read["values"][0][1].as_f64().unwrap() - 0.90).abs() < 1e-3,
        "merged main should now render dig_sdf green channel 0.90: {merged_read}"
    );

    // Verify MCP tool schemas expose envelope `"universe"` on scene ops
    // and all new actions on `universe`.
    let tools = crate::mcp::protocol_tools();
    for op_name in ["compose", "publish", "evaluate", "read", "status", "graph"] {
        let tool = tools.iter().find(|t| t.name == op_name).unwrap();
        assert!(
            tool.input_schema["properties"].get("universe").is_some(),
            "MCP tool `{op_name}` must expose `universe` routing field"
        );
    }

    // Drop all experimental branches cleanly.
    for b in ["dig_sand", "dig_sdf", "dig_mech"] {
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "drop", "target": b }),
        )
        .expect("drop branch");
    }
    let final_stage = handle(
        &mut session,
        &json!({ "op": "universe", "action": "stage" }),
    )
    .expect("stage status");
    assert_eq!(final_stage["active"], false);

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&save_dir);
}

/// Two completely independent mini-games in separate disk directories that
/// BOTH define `game.step@1` with conflicting laws run and edit concurrently
/// inside one `Session` with zero `KernelId` collision and zero cross-folder
/// disk interference.
#[test]
fn parallel_independent_minigames_with_conflicting_kernel_ids_and_isolated_dirs() {
    let root_tmp = std::env::temp_dir().join(format!(
        "entelechy-protocol-minigames-{}",
        std::process::id()
    ));
    let dig_dir = root_tmp.join("game_dig");
    let rhythm_dir = root_tmp.join("game_rhythm");
    let _ = std::fs::remove_dir_all(&root_tmp);
    std::fs::create_dir_all(&dig_dir).unwrap();
    std::fs::create_dir_all(&rhythm_dir).unwrap();

    let dig_v1 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.80, 0.40, 0.10, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
    let rhythm_v1 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.15, 0.25, 0.95, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
    std::fs::write(dig_dir.join("scene.esn"), dig_v1).unwrap();
    std::fs::write(rhythm_dir.join("scene.esn"), rhythm_v1).unwrap();

    let mut session = Session::open(
        &dig_dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Spawn the second independent project from its own directory into the same Session.
    let spawned = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "spawn",
            "name": "rhythm",
            "scene": rhythm_dir.join("scene.esn").display().to_string(),
            "stage": true
        }),
    )
    .expect("spawn rhythm game");
    assert_eq!(spawned["branch"], "rhythm");
    assert_eq!(spawned["stage"]["active"], true);
    assert_eq!(spawned["stage"]["cols"], 2);
    assert_eq!(spawned["stage"]["rows"], 1);

    // Edit `rhythm` directly on disk via `"universe": "rhythm"` without touching `game_dig`!
    let rhythm_v2 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.95, 0.10, 0.85, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
    handle(
        &mut session,
        &json!({ "op": "compose", "universe": "rhythm", "text": rhythm_v2 }),
    )
    .expect("compose rhythm");

    assert_eq!(
        std::fs::read_to_string(dig_dir.join("scene.esn")).unwrap(),
        dig_v1,
        "game_dig on disk must remain untouched"
    );
    assert_eq!(
        std::fs::read_to_string(rhythm_dir.join("scene.esn")).unwrap(),
        rhythm_v2,
        "game_rhythm on disk must persist its own edit"
    );

    // Verify both independent games render their own conflicting `game.step@1` cleanly!
    handle(
        &mut session,
        &json!({ "op": "evaluate", "universe": "main" }),
    )
    .unwrap();
    let dig_px = handle(
        &mut session,
        &json!({ "op": "read", "universe": "main", "from": 0, "count": 1 }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({ "op": "evaluate", "universe": "rhythm" }),
    )
    .unwrap();
    let rhythm_px = handle(
        &mut session,
        &json!({ "op": "read", "universe": "rhythm", "from": 0, "count": 1 }),
    )
    .unwrap();

    assert!(
        (dig_px["values"][0][0].as_f64().unwrap() - 0.80).abs() < 1e-3,
        "dig must keep r=0.80, got {dig_px}"
    );
    assert!(
        (rhythm_px["values"][0][2].as_f64().unwrap() - 0.85).abs() < 1e-3,
        "rhythm must render updated b=0.85, got {rhythm_px}"
    );

    let _ = std::fs::remove_dir_all(&root_tmp);
}

#[test]
fn multiverse_pagination_prefix_staging_and_sleep_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-stage-pages-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = "\
param gain: Float = 1.0;
node zero: Grid<Float> { domain = vec2(4, 4); }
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
        let v = clamp(sample(a) * 0.1, 0.0, 1.0);
        return vec4(v, 0.2, 0.5, 1.0);
    }
}
output result <- pic.result;
";
    let root = dir.join("scene.esn");
    std::fs::write(&root, scene).unwrap();
    let mut session = Session::open(&root, None, 4 << 20);
    session.sync();

    for i in 0..10u32 {
        let ns = if i < 6 { "dig" } else { "art" };
        handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "fork",
                "name": format!("{ns}/v{i}"),
                "from": "main",
                "isolate": true,
                "params": { "gain": (i + 1) as f64 }
            }),
        )
        .unwrap();
    }

    // Mount all 11 universes with page_size = 4 (3 pages).
    let st = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "stage",
            "all": true,
            "page_size": 4
        }),
    )
    .unwrap();
    assert_eq!(st["total_branches"], 11);
    assert_eq!(st["page_size"], 4);
    assert_eq!(st["total_pages"], 3);
    assert_eq!(st["page"], 0);
    assert_eq!(st["tiles"].as_array().unwrap().len(), 4);

    // Jump to page 2 (0-based, final 3 worlds).
    let p2 = handle(
        &mut session,
        &json!({ "op": "universe", "action": "stage", "page": 2 }),
    )
    .unwrap();
    assert_eq!(p2["page"], 2);
    assert_eq!(p2["tiles"].as_array().unwrap().len(), 3);

    // Fullscreen mode (`enabled: false`) + page flip must STILL switch active HEAD!
    let fs_p0 = handle(
        &mut session,
        &json!({ "op": "universe", "action": "stage", "enabled": false, "page": 0 }),
    )
    .unwrap();
    assert_eq!(fs_p0["active"], false);
    let head_p0 = fs_p0["focused_branch"].as_str().unwrap().to_owned();
    let fs_p1 = handle(
        &mut session,
        &json!({ "op": "universe", "action": "stage", "page": 1 }),
    )
    .unwrap();
    let head_p1 = fs_p1["focused_branch"].as_str().unwrap().to_owned();
    assert_ne!(head_p0, head_p1, "fullscreen page flip must advance focus");
    let st_after = handle(
        &mut session,
        &json!({ "op": "universe", "action": "status" }),
    )
    .unwrap();
    assert_eq!(
        st_after["head"]["branch"].as_str(),
        Some(head_p1.as_str()),
        "fullscreen page flip must switch active HEAD branch"
    );

    // `attention` reports the active focused universe and stage page directly!
    let att = handle(&mut session, &json!({ "op": "attention" })).unwrap();
    assert_eq!(att["universe"].as_str(), Some(head_p1.as_str()));
    assert_eq!(att["stage"]["page"], 1);
    assert_eq!(att["stage"]["total_pages"], 3);
    assert_eq!(att["stage"]["total_branches"], 11);

    // Filter stage to `dig/` namespace only (6 worlds -> 2 pages at page_size 4).
    let dig = handle(
        &mut session,
        &json!({ "op": "universe", "action": "stage", "prefix": "dig/" }),
    )
    .unwrap();
    assert_eq!(dig["total_branches"], 6);
    assert_eq!(dig["total_pages"], 2);

    // Sleep off-stage branches over protocol.
    let slept = handle(
        &mut session,
        &json!({ "op": "universe", "action": "sleep" }),
    )
    .unwrap();
    assert_eq!(slept["action"], "sleep");
    assert!(slept["slept_branches"].is_array());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scoped_trial_commit_auto_isolates_forked_universe_without_moving_head() {
    let dir =
        std::env::temp_dir().join(format!("entelechy_scoped_trial_iso_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
            &scene_path,
            "node draw: kernel {\n  requires { field.write; }\n  output result: Image;\n  domain = vec2(2, 2);\n  compute { return vec4(1.0, 0.0, 0.0, 1.0); }\n}\noutput result <- draw.result;\n",
        )
        .unwrap();

    let mut session = Session::open(&scene_path, None, 1_048_576);
    let _ = session.sync();

    let forked = handle(
        &mut session,
        &json!({ "op": "universe", "action": "fork", "name": "exp" }),
    )
    .unwrap();
    assert_eq!(forked["branch"], "exp");

    // Commit a `trial` targeted exclusively at `"exp"` while HEAD stays on `"main"`.
    let committed = handle(
            &mut session,
            &json!({
                "op": "trial",
                "universe": "exp",
                "commit": true,
                "steps": 1,
                "text": "node draw: kernel {\n  requires { field.write; }\n  output result: Image;\n  domain = vec2(2, 2);\n  compute { return vec4(0.0, 1.0, 0.0, 1.0); }\n}\noutput result <- draw.result;\n"
            }),
        )
        .unwrap();
    assert_eq!(committed["passed"], true);
    assert_eq!(committed["committed"], true);

    // HEAD must remain on `main` with its original red law completely intact.
    let st = handle(
        &mut session,
        &json!({ "op": "universe", "action": "status" }),
    )
    .unwrap();
    assert_eq!(st["head"]["branch"], "main");
    let main_doc = handle(
        &mut session,
        &json!({ "op": "document", "universe": "main" }),
    )
    .unwrap();
    let exp_doc = handle(
        &mut session,
        &json!({ "op": "document", "universe": "exp" }),
    )
    .unwrap();
    assert!(
        main_doc["text"]
            .as_str()
            .unwrap()
            .contains("vec4(1.0, 0.0, 0.0, 1.0)"),
        "main document must remain isolated from forked trial commit"
    );
    assert!(
        exp_doc["text"]
            .as_str()
            .unwrap()
            .contains("vec4(0.0, 1.0, 0.0, 1.0)"),
        "exp document must reflect committed scoped trial"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn universe_adopt_copies_sibling_kernels_and_data_without_touching_head_scene() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-adopt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let main_scene = "\
node base: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
output result <- base.result;
";
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, main_scene).unwrap();

    let mut session = Session::open(&scene_path, None, 1_048_576);
    let _ = session.sync_settled();

    // Spawn a sibling RAM universe `fx` owning a reusable `.ent` Kernel and data file.
    let glow_ent = "\
kernel fx.glow@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.9, 0.4, 0.1, 1.0); }
}
";
    let fx_scene = "\
use \"kernels/glow.ent\";
node g: fx.glow@1 { domain = vec2(8, 8); }
output result <- g.result;
";
    let spawned = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "spawn",
            "name": "fx",
            "text": fx_scene,
            "documents": [
                { "path": "kernels/glow.ent", "text": glow_ent },
                { "path": "data/palette.csv", "text": "r,g,b\n0.9,0.4,0.1\n" }
            ]
        }),
    )
    .unwrap();
    assert_eq!(spawned["action"], "spawn");

    // Adopt only `kernels/` from `fx` into `main` (skipping `fx`'s `scene.esn`).
    let adopted = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "adopt",
            "from": "fx",
            "path": "kernels/"
        }),
    )
    .unwrap();
    assert_eq!(adopted["action"], "adopt");
    assert_eq!(adopted["from"], "fx");
    assert_eq!(adopted["into"], "main");
    assert_eq!(adopted["copied"], json!(["kernels/glow.ent"]));

    // `main`'s original `scene.esn` is intact, and `kernels/glow.ent` is now live in `main`.
    assert_eq!(
        std::fs::read_to_string(&scene_path).unwrap(),
        main_scene,
        "adopt must not overwrite main's scene.esn"
    );
    assert!(dir.join("kernels/glow.ent").exists());

    // Wire the adopted Kernel in `main` and prove it compiles and evaluates cleanly.
    let wired_main = "\
use \"kernels/glow.ent\";
node g: fx.glow@1 { domain = vec2(8, 8); }
output result <- g.result;
";
    let composed = handle(
        &mut session,
        &json!({ "op": "compose", "path": "scene.esn", "text": wired_main }),
    )
    .unwrap();
    assert!(composed["error"].is_null());
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let px = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
    let r = px["summary"][0]["mean"].as_f64().unwrap();
    assert!(
        (r - 0.9).abs() < 1e-4,
        "expected adopted glow red 0.9, got {r}"
    );

    // Adopting with no path filter copies all non-root files (both kernels/ and data/).
    let all_adopted = handle(
        &mut session,
        &json!({ "op": "universe", "action": "adopt", "from": "fx" }),
    )
    .unwrap();
    assert_eq!(
        all_adopted["copied"],
        json!(["data/palette.csv", "kernels/glow.ent"])
    );
    assert!(dir.join("data/palette.csv").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn restricted_session_blocks_universe_spawn_traversal_and_verify_bypass() {
    let root = std::env::temp_dir().join(format!(
        "entelechy-protocol-sec-{}",
        std::process::id()
    ));
    let scene_dir = root.join("scene");
    let secret_dir = root.join("secret");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&scene_dir).unwrap();
    std::fs::create_dir_all(&secret_dir).unwrap();

    let base_scene = "\
node paint: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(4, 4);\n\
    compute { return vec4(0.2, 0.3, 0.4, 1.0); }\n\
}\n\
output result <- paint.result;\n";
    let scene_path = scene_dir.join("scene.esn");
    let secret_path = secret_dir.join("secret.entc");
    std::fs::write(&scene_path, base_scene).unwrap();
    std::fs::write(&secret_path, b"not-a-capsule").unwrap();

    let mut session = Session::open(&scene_path, None, entelechy_session::DEFAULT_BUDGET_WORDS);
    session.restrict_reads().unwrap();
    session.sync();

    // 1. `universe spawn` must refuse absolute or `..` document paths.
    let abs_err = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "spawn",
            "name": "evil_abs",
            "documents": [{ "path": secret_dir.join("pwn.ent").display().to_string(), "text": "//" }],
        }),
    );
    assert!(abs_err.is_err(), "absolute doc path in spawn must be refused");

    let dotdot_err = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "spawn",
            "name": "evil_dotdot",
            "documents": [{ "path": "../secret/pwn.ent", "text": "//" }],
        }),
    );
    assert!(dotdot_err.is_err(), "`..` doc path in spawn must be refused");

    // 2. `universe spawn` with an ungranted external `dir` must be refused.
    let dir_err = handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "spawn",
            "name": "evil_dir",
            "dir": secret_dir.display().to_string(),
        }),
    );
    assert!(dir_err.is_err(), "ungranted dir in spawn must be refused");

    // 3. `verify` on a restricted session must refuse ungranted local paths and remote HTTP(S) URLs.
    let local_verify = handle(
        &mut session,
        &json!({ "op": "verify", "target": secret_path.display().to_string() }),
    );
    assert!(local_verify.is_err(), "ungranted local path in verify must be refused");

    let ssrf_verify = handle(
        &mut session,
        &json!({ "op": "verify", "target": "http://127.0.0.1:1/secret.entc" }),
    );
    assert!(ssrf_verify.is_err(), "remote HTTP URL in restricted verify must be refused");

    let _ = std::fs::remove_dir_all(&root);
}

