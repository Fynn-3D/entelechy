use super::*;

#[test]
fn organ_archive_overlay_composes_declared_text_inputs_and_resets_state() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-organ-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let archive_path = dir.join("sculpt_lab.json");
    let archive = json!({
        "id": "sculpt_lab",
        "title": "Sculpt Lab",
        "scene": "work/scene.esn",
        "window": [64, 48],
        "editable_defaults": {
            "work/recipe.cad": "A"
        },
        "files": {
            "work/scene.esn": concat!(
                "use \"kernels/draw.ent\";\n",
                "input recipe: Rows<Int> = bytes \"recipe.cad\";\n",
                "input tag: Rows<Int> = bytes \"assets/tag.bin\";\n",
                "kernel lab.tick0@1 {\n",
                "    requires { field.write; }\n",
                "    output result: Rows<Int>;\n",
                "    compute { return 0; }\n",
                "}\n",
                "kernel lab.tick@1 {\n",
                "    requires { field.read; field.write; }\n",
                "    input prev: Rows<Int>;\n",
                "    output result: Rows<Int>;\n",
                "    compute { return at(prev, 0) + 1; }\n",
                "}\n",
                "node t0: lab.tick0@1 { domain = 1; }\n",
                "node tick: lab.tick@1 { prev <~ tick.result from t0.result; domain = 1; }\n",
                "node out: lab.draw@1 { recipe <- recipe; tag <- tag; tick <- tick.result; domain = 1; }\n",
                "output result <- out.result;\n",
            ),
            "work/kernels/draw.ent": concat!(
                "kernel lab.draw@1 {\n",
                "    requires { field.read; field.write; }\n",
                "    input recipe: Rows<Int>;\n",
                "    input tag: Rows<Int>;\n",
                "    input tick: Rows<Int>;\n",
                "    output result: Rows<Int>;\n",
                "    compute { return at(recipe, 0) + at(tag, 0) + at(tick, 0); }\n",
                "}\n",
            ),
            "work/recipe.cad": "A",
            "work/assets/tag.bin": { "base64": "AQID" }
        }
    });
    std::fs::write(
        &archive_path,
        serde_json::to_string_pretty(&archive).unwrap(),
    )
    .unwrap();

    let discovered = crate::organ::discover_organs(std::slice::from_ref(&dir));
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].id, "sculpt_lab");
    assert_eq!(discovered[0].title, "Sculpt Lab");
    assert_eq!(discovered[0].base_files_count, 4);
    assert_eq!(discovered[0].window, Some((64, 48)));
    assert_eq!(discovered[0].editable_defaults, vec!["recipe.cad"]);

    let base_store: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let prepared =
        crate::organ::prepare_organ("sculpt_lab", std::slice::from_ref(&dir), base_store).unwrap();
    let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let mut s = Session::open_in(prepared.store, &prepared.scene, None, runtime);
    s.set_organ_info(Some(prepared.info));
    s.restrict_reads().unwrap();
    s.sync();

    let st = handle(&mut s, &json!({ "op": "status" })).unwrap();
    assert_eq!(st["loaded"], true);
    assert_eq!(st["organ"]["id"], "sculpt_lab");
    assert_eq!(st["organ"]["base_files_count"], 4);
    assert_eq!(st["organ"]["editable_defaults"], json!(["recipe.cad"]));
    assert_eq!(st["organ"]["overlay_files"], json!(["recipe.cad"]));

    // `document({ list: true })` hides read-only base code docs while surfacing editable inputs.
    let listed = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
    assert!(
        listed["documents"].as_array().unwrap().is_empty(),
        "base code docs should stay out of overlay list: {listed}"
    );
    let editable = listed["editable_inputs"].as_array().unwrap();
    assert_eq!(editable.len(), 1);
    assert_eq!(editable[0]["path"], "recipe.cad");

    // Read declared data input directly via `document({ path })`.
    let doc = handle(&mut s, &json!({ "op": "document", "path": "recipe.cad" })).unwrap();
    assert_eq!(doc["text"], "A");

    // Advance 2 warp steps + 1 full evaluate: 'A' (65) + tag[0] (1) + tick (3) = 69.
    let _ = handle(
        &mut s,
        &json!({ "op": "evaluate", "steps": 2, "dt": 0.016 }),
    )
    .unwrap();
    let _ = handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let before = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(before["values"][0], 69);

    // Compose the declared `.cad` text input in the overlay and atomically reset `<~` state!
    let composed = handle(
        &mut s,
        &json!({ "op": "compose", "path": "recipe.cad", "text": "Z", "reset": true }),
    )
    .unwrap();
    assert_eq!(composed["reset"], true);
    let _ = handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let after = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // 'Z' (90) + tag[0] (1) + tick (1, reset!) = 92.
    assert_eq!(after["values"][0], 92);

    // Undeclared text files and binary asset extensions remain refused.
    assert!(
        handle(
            &mut s,
            &json!({ "op": "compose", "path": "undeclared.txt", "text": "no" })
        )
        .is_err()
    );
    assert!(
        handle(
            &mut s,
            &json!({ "op": "compose", "path": "assets/tag.bin", "text": "no" })
        )
        .is_err()
    );

    // Verify `decode_archive_files` strips `work/` and decodes binary base64 cleanly.
    let decoded = crate::organ::decode_archive_files(&archive_path).unwrap();
    assert!(decoded.scene_subdir.as_os_str().is_empty());
    assert_eq!(decoded.files.len(), 4);
    assert!(
        decoded
            .files
            .iter()
            .any(|(p, _)| p == std::path::Path::new("scene.esn"))
    );
    assert_eq!(
        decoded
            .files
            .iter()
            .find(|(p, _)| p == std::path::Path::new("assets/tag.bin"))
            .unwrap()
            .1,
        vec![1, 2, 3]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn self_describing_organs_expose_guide_and_seed_prelinked_ir_packs() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-organ-self-describing-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let dir_organ = dir.join("forge_lab");
    std::fs::create_dir_all(&dir_organ).unwrap();
    let scene_text = concat!(
        "kernel forge.pulse@1 {\n",
        "    requires { field.write; }\n",
        "    output result: Rows<Float>;\n",
        "    compute { return 42.0; }\n",
        "}\n",
        "node p: forge.pulse@1 { domain = 4; }\n",
        "output result <- p.result;\n",
    );
    std::fs::write(dir_organ.join("scene.esn"), scene_text).unwrap();
    std::fs::write(
        dir_organ.join("ORGAN.md"),
        "# Forge Lab\n\nEdit `recipe.txt` or tweak params to sculpt live.\n",
    )
    .unwrap();

    // 1) Open once to compile and export a deterministic pre-linked `organ.ir` pack.
    let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let disk: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let mut seed_session = Session::open_in(disk, &dir_organ.join("scene.esn"), None, runtime);
    seed_session.sync();
    let (pack_bytes, pack_count) = seed_session.export_ir_pack();
    assert_eq!(pack_count, 1);
    assert!(!pack_bytes.is_empty());
    std::fs::write(dir_organ.join("organ.ir"), &pack_bytes).unwrap();

    // 2) Also write a portable `.json` organ archive carrying both `guide` and `ir_cache`.
    let archive_path = dir.join("packed_forge.json");
    let archive = json!({
        "id": "packed_forge",
        "title": "Packed Forge",
        "scene": "scene.esn",
        "guide": "Use `compose` on `scene.esn` to sculpt meshes in 60 FPS.",
        "ir_cache": entelechy_formats::base64::base64(&pack_bytes),
        "files": {
            "scene.esn": scene_text
        }
    });
    std::fs::write(
        &archive_path,
        serde_json::to_string_pretty(&archive).unwrap(),
    )
    .unwrap();

    // 3) Discovery reports `has_guide`, `guide_summary`, and `has_ir_cache` for both.
    let discovered = crate::organ::discover_organs(std::slice::from_ref(&dir));
    assert_eq!(discovered.len(), 2);
    let dir_item = discovered.iter().find(|o| o.id == "forge_lab").unwrap();
    assert!(dir_item.guide.as_deref().unwrap().contains("Forge Lab"));
    assert!(dir_item.has_ir_cache);
    let dir_json = dir_item.to_json();
    assert_eq!(dir_json["has_guide"], true);
    assert_eq!(dir_json["has_ir_cache"], true);
    assert!(
        dir_json["guide_summary"]
            .as_str()
            .unwrap()
            .contains("Edit `recipe.txt`")
    );

    let arc_item = discovered.iter().find(|o| o.id == "packed_forge").unwrap();
    assert!(arc_item.has_ir_cache);
    assert_eq!(arc_item.to_json()["has_guide"], true);

    // 4) Mounting the packed archive seeds the IR cache and surfaces `guide` + `seeded_ir_modules` in `status`.
    let base_store: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let prepared =
        crate::organ::prepare_organ("packed_forge", std::slice::from_ref(&dir), base_store)
            .unwrap();
    assert_eq!(prepared.info.seeded_ir_modules, 1);
    assert!(prepared.info.guide.as_deref().unwrap().contains("60 FPS"));
    let rt2 = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let mut mounted = Session::open_in(prepared.store, &prepared.scene, None, rt2);
    mounted.set_organ_info(Some(prepared.info));
    mounted.sync();
    let st = handle(&mut mounted, &json!({ "op": "status" })).unwrap();
    assert_eq!(st["organ"]["seeded_ir_modules"], 1);
    assert!(
        st["organ"]["guide"]
            .as_str()
            .unwrap()
            .contains("sculpt meshes")
    );
    assert!(st["ir_cache"]["entries"].as_u64().unwrap() >= 1);
    assert!(st["ir_cache"]["pack_seeded"].as_u64().unwrap() >= 1);

    // 5) Corrupt `organ.ir` bytes degrade gracefully (zero seeded modules, scene still mounts).
    std::fs::write(dir_organ.join("organ.ir"), b"corrupt-ir-bytes").unwrap();
    let base_store2: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let prep_dir =
        crate::organ::prepare_organ("forge_lab", std::slice::from_ref(&dir), base_store2).unwrap();
    assert_eq!(prep_dir.info.seeded_ir_modules, 0);
    assert!(prep_dir.info.guide.is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn portable_ir_cache_hits_across_different_directories_with_imported_helpers() {
    let root = std::env::temp_dir().join(format!(
        "entelechy-protocol-portable-ir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let dir_a = root.join("place_alpha");
    let dir_b = root.join("place_beta");
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();

    let helper = "struct Gain { k: Float; }\nfn boost(x: Float, g: Gain) -> Float { return x * g.k + 1.0; }\n";
    let scene = "use \"helpers.ent\";\nkernel portable.test@1 {\n    requires { field.write; }\n    output result: Rows<Float>;\n    compute { return boost(float(element()), Gain { k: 3.0 }); }\n}\nnode p: portable.test@1 { domain = 4; }\noutput result <- p.result;\n";
    for d in [&dir_a, &dir_b] {
        std::fs::write(d.join("helpers.ent"), helper).unwrap();
        std::fs::write(d.join("scene.esn"), scene).unwrap();
    }

    let disk_a: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let rt_a = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let mut sess_a = Session::open_in(disk_a, &dir_a.join("scene.esn"), None, rt_a);
    sess_a.sync();
    let (pack_a, count_a) = sess_a.export_ir_pack();
    assert_eq!(count_a, 1);

    let disk_b: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let rt_b = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
        .unwrap()
        .runtime();
    let mut sess_b = Session::open_in(disk_b, &dir_b.join("scene.esn"), None, rt_b);
    sess_b.sync();
    let (pack_b, count_b) = sess_b.export_ir_pack();
    assert_eq!(count_b, 1);
    assert_eq!(
        pack_a, pack_b,
        "identical kernels with imported helpers in different directories must produce the exact same content-addressed IR cache digest and pack bytes"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn organ_rejects_unsafe_id_and_scene_paths() {
    let root = std::env::temp_dir().join(format!(
        "entelechy-protocol-organ-safety-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    // Archive with path-traversal `id` must be refused before mounting.
    let bad_archive = root.join("bad.json");
    std::fs::write(
        &bad_archive,
        r#"{"id":"../../escape","scene":"scene.esn","files":{"scene.esn":"output r <- a.r;"}}"#,
    )
    .unwrap();
    let base: std::sync::Arc<dyn entelechy_session::Store> =
        std::sync::Arc::new(entelechy_session::Disk::default());
    let err = crate::organ::prepare_organ(
        bad_archive.to_str().unwrap(),
        &[],
        std::sync::Arc::clone(&base),
    )
    .err()
    .expect("traversal id must fail");
    assert!(err.contains("unsafe organ id"), "unexpected error: {err}");

    // Directory manifest with path-traversal `scene` must also be refused.
    let bad_dir = root.join("bad_dir");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(
        bad_dir.join("organ.json"),
        r#"{"id":"ok_id","scene":"../../outside.esn"}"#,
    )
    .unwrap();
    let err = crate::organ::prepare_organ(bad_dir.to_str().unwrap(), &[], base)
        .err()
        .expect("traversal scene must fail");
    assert!(
        err.contains("unsafe organ scene path"),
        "unexpected error: {err}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
