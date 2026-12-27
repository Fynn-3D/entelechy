use std::path::PathBuf;
use std::sync::Arc;

use entelechy_session::Session;
use entelechy_stage::hud;

use super::*;

fn make_graph_session() -> Session {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/graph_canvas_test/scene.esn");
    let kern = PathBuf::from("/virtual/graph_canvas_test/kernels/sim.ent");
    mem.write(
        &kern,
        b"kernel gc.init@1 {\n\
          requires { field.write; }\n\
          output result: Image;\n\
          compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n\
        }\n\
        kernel gc.sim@1 {\n\
          requires { field.read; field.write; }\n\
          input prev: Image;\n\
          param gain: Float = 1.0;\n\
          param damp: Float = 0.95;\n\
          output result: Image;\n\
          compute { return sample(prev) * gain * damp; }\n\
        }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/sim.ent\";\n\
          param gain: Float = 1.5;\n\
          param side: Int = 8;\n\
          node init: gc.init@1 { domain = vec2(side, side); }\n\
          node sim: gc.sim@1 { prev <~ sim.result from init.result; gain = gain; domain = vec2(side, side); }\n\
          output result <- sim.result;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(mem, &root, None, built.runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "graph test scene failed: {:?} ({events:?})",
        session.why_no_scene()
    );
    session
}

#[test]
fn lays_out_all_four_visual_modes_all_themes_and_extracts_houdini_node_params() {
    let session = make_graph_session();
    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel {
        width: 360,
        height: 240,
        pixels: vec![0xFF00_0000; 360 * 240],
        centered: false,
        origin: Some((0, 0)),
    };

    for mode in GraphLayoutMode::ALL {
        canvas.set_mode(mode);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            1.25,
            InspectorTheme::Soul,
        );
        assert!(
            canvas.items().len() >= 3,
            "mode {mode:?} should render init, sim, and out:result"
        );
        assert!(
            canvas.edges().iter().any(|e| e.state),
            "mode {mode:?} should carry `<~` state edge"
        );
    }

    // All 4 theme skins render distinctly and invalidate static cache cleanly.
    let mut first_pixels = Vec::new();
    for theme in InspectorTheme::ALL {
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            1.25,
            theme,
        );
        first_pixels.push((theme, panel.pixels[0]));
    }
    assert_ne!(
        first_pixels[0].1, first_pixels[3].1,
        "Soul and Blender themes should paint distinct graph backdrops"
    );

    // L0 Backdrop Cache must NOT rebuild when only hovered/selected/preview/timings change.
    canvas.set_mode(GraphLayoutMode::Nebula);
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        360,
        240,
        1,
        None,
        &[],
        1.25,
        InspectorTheme::Dark,
    );
    let rebuilds_after_initial = canvas.backdrop_rebuilds();
    canvas.set_hovered(Some("sim".into()));
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        360,
        240,
        1,
        Some("sim"),
        &[("sim".into(), 0.55)],
        1.30,
        InspectorTheme::Dark,
    );
    canvas.select(Some("init".into()));
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        360,
        240,
        1,
        Some("init"),
        &[("init".into(), 0.21)],
        1.35,
        InspectorTheme::Dark,
    );
    assert_eq!(
        canvas.backdrop_rebuilds(),
        rebuilds_after_initial,
        "hovering, selecting, previewing, and timing refreshes must reuse L0 Backdrop Cache"
    );

    // Houdini node inspection extracts both `node.params` (`gain`) AND `node.domain` (`side`)
    // plus the unbound kernel manifest default (`damp`).
    let detail = canvas
        .inspect_node(&session, "sim", &[("sim".into(), 0.42)])
        .expect("sim node detail");
    assert!(detail.graph_params.contains(&"gain".to_owned()));
    assert!(detail.graph_params.contains(&"side".to_owned()));
    assert!(detail.literal_params.iter().any(|(k, _)| k == "damp"));
    assert_eq!(detail.gpu_ms, Some(0.42));
    assert!(detail.is_state_holder);

    // Zero-alloc hit-testing maps panel coords through viewport origin into canvas-local hits.
    let hit = canvas
        .local_hits()
        .first()
        .cloned()
        .expect("rendered node hit");
    let (vx, vy, _, _) = canvas.viewport();
    let found = canvas.hit_test_node(vx + hit.rect.0 + 2, vy + hit.rect.1 + 2);
    assert_eq!(found.map(|h| h.id.as_str()), Some(hit.id.as_str()));
    canvas.pan_by(24.0, -16.0, 1);
    canvas.zoom_at(180.0, 120.0, 1.0, 1);

    // Verify bottom-to-top Seed ordering: input/init sits lower (larger Y) than out:result.
    canvas.set_mode(GraphLayoutMode::Seed);
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        360,
        240,
        1,
        Some("sim"),
        &[],
        1.5,
        InspectorTheme::Dark,
    );
    let init_y = canvas
        .items()
        .iter()
        .find(|i| i.id == "init")
        .expect("init node")
        .y;
    let out_y = canvas
        .items()
        .iter()
        .find(|i| i.id == "out:result")
        .expect("out:result node")
        .y;
    assert!(
        init_y > out_y,
        "Seed mode should rise bottom-to-top (init.y={init_y} > out.y={out_y})"
    );
    assert_eq!(GraphLayoutMode::parse("seed"), Some(GraphLayoutMode::Seed));
    assert_eq!(GraphLayoutMode::parse("up"), Some(GraphLayoutMode::Seed));
    assert_eq!(GraphLayoutMode::parse("rise"), Some(GraphLayoutMode::Seed));
    assert_eq!(
        GraphLayoutMode::parse("houdini"),
        Some(GraphLayoutMode::Seed)
    );

    // Both Nebula and Ring modes stay pure celestial stars from far galaxy vista to close-up zoom
    // (never morphing into rectangular cards) while keeping hits clickable and orbiters alive.
    for mode in [GraphLayoutMode::Nebula, GraphLayoutMode::Ring] {
        canvas.set_mode(mode);
        canvas.select(Some("sim".into()));
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            2.0,
            InspectorTheme::Soul,
        );
        for _ in 0..10 {
            canvas.zoom_at(180.0, 120.0, -1.0, 1);
        }
        assert!(canvas.zoom < 0.56);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            2.5,
            InspectorTheme::Anime,
        );
        assert!(
            canvas.local_hits().len() >= 3,
            "far-view celestial stars in {mode:?} should keep generous clickable hit rects"
        );
        assert!(
            !canvas.static_cache.orbiters.is_empty(),
            "focused star in {mode:?} should carry a live orbital spark"
        );

        // Zoom deep in (> 1.4x) centered on `sim`: stars must remain celestial stars
        // (square star hit box, NOT wide rectangular card hit boxes) with floating labels.
        assert!(canvas.focus_node(&session, "sim"));
        for _ in 0..8 {
            canvas.zoom_at(180.0, 120.0, 1.0, 1);
        }
        assert!(canvas.zoom > 1.2);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            2.8,
            InspectorTheme::Soul,
        );
        let sim_hit = canvas
            .local_hits()
            .iter()
            .find(|h| h.id == "sim")
            .expect("close-up star hit");
        assert!(
            (sim_hit.rect.2 as i32 - sim_hit.rect.3 as i32).abs() <= 4,
            "close-up {mode:?} star hit must stay roughly square (star, not wide card): {:?}",
            sim_hit.rect
        );
        assert!(
            !canvas.static_cache.tooltips.is_empty(),
            "close-up focused star in {mode:?} must keep floating cosmic label when show_labels=true"
        );

        // Toggle labels OFF: hides persistent labels without rebuilding L0 nebula backdrop,
        // while hovering any node ALWAYS reveals its name.
        let bd_before = canvas.static_cache.backdrop_rebuilds;
        assert!(canvas.show_labels());
        assert!(!canvas.toggle_labels());
        canvas.set_hovered(None);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            3.0,
            InspectorTheme::Soul,
        );
        assert!(
            canvas.static_cache.tooltips.is_empty(),
            "hiding node labels in {mode:?} must suppress non-hovered tooltips"
        );
        assert_eq!(
            canvas.static_cache.backdrop_rebuilds, bd_before,
            "toggling node labels must reuse cached L0 backdrop"
        );
        canvas.set_hovered(Some("sim".into()));
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[("sim".into(), 0.42)],
            3.1,
            InspectorTheme::Soul,
        );
        assert!(
            canvas
                .static_cache
                .tooltips
                .iter()
                .any(|t| t.label == "sim"),
            "hovering a node in {mode:?} must ALWAYS show its name even when labels are hidden"
        );
        canvas.set_hovered(None);
        assert!(canvas.toggle_labels());
    }

    // Flow & Seed also obey `show_labels`: hiding labels suppresses card text while
    // hovering a zoomed-out card ALWAYS reveals its node name.
    for mode in [GraphLayoutMode::Flow, GraphLayoutMode::Seed] {
        canvas.set_mode(mode);
        canvas.set_show_labels(false);
        canvas.set_hovered(None);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            3.2,
            InspectorTheme::Soul,
        );
        let hidden_pixels = panel.pixels.clone();
        canvas.set_hovered(Some("sim".into()));
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            3.3,
            InspectorTheme::Soul,
        );
        assert_ne!(
            panel.pixels, hidden_pixels,
            "hovering a card in {mode:?} must reveal its node name even when labels are hidden"
        );
        // Zoomed-out tiny card hover still falls back to a crisp floating tooltip.
        for _ in 0..10 {
            canvas.zoom_at(180.0, 120.0, -1.0, 1);
        }
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            3.4,
            InspectorTheme::Soul,
        );
        assert!(
            canvas
                .static_cache
                .tooltips
                .iter()
                .any(|t| t.label == "sim"),
            "hovering a zoomed-out card in {mode:?} must always show a floating name tooltip"
        );
        canvas.set_hovered(None);
        canvas.set_show_labels(true);
    }
}

#[cfg(feature = "documents")]
fn make_editable_fx_session() -> Session {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/graph_wiring_test/scene.esn");
    let kern = PathBuf::from("/virtual/graph_wiring_test/kernels/fx.ent");
    mem.write(
        &kern,
        b"/// Generates a flat RGB test image.\n\
          kernel fx.solid@1 {\n\
            requires { field.write; }\n\
            param color: Vec4 = vec4(0.2, 0.4, 0.6, 1.0);\n\
            output result: Image;\n\
            compute { return color; }\n\
          }\n\
          /// Multiplies an image by a tint factor.\n\
          kernel fx.tint@1 {\n\
            requires { field.read; field.write; }\n\
            input src: Image;\n\
            param scale: Float = 1.5;\n\
            output result: Image;\n\
            compute { return sample(src) * scale; }\n\
          }\n\
          /// Blends two images evenly.\n\
          kernel fx.mix@1 {\n\
            requires { field.read; field.write; }\n\
            input a: Image;\n\
            input b: Image;\n\
            output result: Image;\n\
            compute { return (sample(a) + sample(b)) * 0.5; }\n\
          }\n\
          /// Emits a 1D rows buffer (incompatible with Image).\n\
          kernel fx.rows@1 {\n\
            requires { field.write; }\n\
            output data: Rows<Float>;\n\
            compute { return 1.0; }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/fx.ent\";\n\
          node solid: fx.solid@1 { domain = vec2(8, 8); }\n\
          node tint: fx.tint@1 { src <- solid.result; }\n\
          node rows_src: fx.rows@1 { domain = 4; }\n\
          output result <- tint.result;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(mem, &root, None, built.runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "editable fx scene failed: {:?} ({events:?})",
        session.why_no_scene()
    );
    session
}

#[cfg(feature = "documents")]
#[test]
fn interactive_wiring_draft_promotion_bypass_delete_and_undo_redo_close_m1_loop() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel {
        width: 560,
        height: 320,
        pixels: vec![0xFF00_0000; 560 * 320],
        centered: false,
        origin: Some((0, 0)),
    };

    // 1. Flow & Seed modes render typed port sockets and register zero-alloc socket hits.
    for mode in [GraphLayoutMode::Flow, GraphLayoutMode::Seed] {
        canvas.set_mode(mode);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            560,
            320,
            1,
            None,
            &[],
            0.5,
            InspectorTheme::Soul,
        );
        assert!(
            canvas.local_port_hits().iter().any(|p| p.node_id == "solid"
                && p.port == "result"
                && p.direction == PortDirection::Output
                && p.norm_ty == "grid<vec4>"),
            "mode {mode:?} must expose solid.result output socket"
        );
        assert!(
            canvas.local_port_hits().iter().any(|p| p.node_id == "tint"
                && p.port == "src"
                && p.direction == PortDirection::Input
                && p.bound),
            "mode {mode:?} must expose tint.src bound input socket"
        );
        assert!(
            !canvas.local_edge_hits().is_empty(),
            "mode {mode:?} must cache interactive edge hit polylines"
        );
    }

    // 2. Type compatibility check & magnetic snap during live wire drag.
    canvas.set_mode(GraphLayoutMode::Flow);
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        560,
        320,
        1,
        None,
        &[],
        0.6,
        InspectorTheme::Soul,
    );
    assert!(field_types_compatible("Image", "Grid<Vec4>"));
    assert!(!field_types_compatible("Image", "Rows<Float>"));

    // Reject incompatible type wiring cleanly without mutating `.esn`.
    let bad = canvas.connect_ports(&mut session, "rows_src", "data", "tint", "src");
    assert!(
        matches!(bad, GraphEditOutcome::Rejected(ref m) if m.contains("type mismatch")),
        "expected type mismatch rejection, got {bad:?}"
    );

    // Self-loop on an initialized input upgrades cleanly to `<~` temporal state feedback
    // and undoes back to its original `<-` binding.
    let cyc = canvas.connect_ports(&mut session, "tint", "result", "tint", "src");
    assert!(
        matches!(cyc, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("<~"))
    );
    assert!(matches!(
        canvas.undo(&mut session),
        GraphEditOutcome::Committed { .. }
    ));
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        560,
        320,
        1,
        None,
        &[],
        0.5,
        InspectorTheme::Soul,
    );

    // Magnetic snap from `solid.result` onto `out:result` and commit output rewire.
    let solid_out = canvas
        .local_port_hits()
        .iter()
        .find(|p| {
            p.node_id == "solid" && p.port == "result" && p.direction == PortDirection::Output
        })
        .cloned()
        .expect("solid.result socket");
    let out_in = canvas
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "out:result" && p.direction == PortDirection::Input)
        .cloned()
        .expect("out:result socket");
    canvas.begin_wire_drag(solid_out);
    canvas.update_wire_drag(f64::from(out_in.cx), f64::from(out_in.cy), 1);
    assert_eq!(
        canvas
            .wire_drag()
            .and_then(|d| d.snap_target.as_ref())
            .map(|t| t.node_id.as_str()),
        Some("out:result"),
        "wire drag must magnetically snap to compatible output socket"
    );
    let drag = canvas.take_wire_drag().expect("active drag");
    let snap = drag.snap_target.expect("snapped target");
    let rewired = canvas.connect_ports(
        &mut session,
        &drag.anchor_node,
        &drag.anchor_port,
        &snap.node_id,
        &snap.port,
    );
    assert!(matches!(rewired, GraphEditOutcome::Committed { .. }));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output result <- solid.result;"),
        "scene.esn must reflect rewired output"
    );

    // 3. Undo restores `output result <- tint.result;` and Redo reapplies it.
    assert!(canvas.can_undo());
    let undone = canvas.undo(&mut session);
    assert!(matches!(undone, GraphEditOutcome::Committed { .. }));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output result <- tint.result;")
    );
    assert!(canvas.can_redo());
    let redone = canvas.redo(&mut session);
    assert!(matches!(redone, GraphEditOutcome::Committed { .. }));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output result <- solid.result;")
    );
    // Restore tint as output before testing bypass delete.
    assert!(matches!(
        canvas.set_as_primary_output(&mut session, "tint", "result"),
        GraphEditOutcome::Committed { .. }
    ));

    // 4. Multi-input node from Node Picker starts as a live canvas DraftNode and
    //    auto-promotes atomically into `.esn` the moment its second input is wired!
    canvas.open_picker(&session, 120, 80, (40.0, 20.0), None);
    {
        let picker = canvas.picker_mut().expect("picker open");
        picker.insert_text("mix");
        assert!(picker.match_count() >= 1);
    }
    let (mix_spec, world_pos, wire_ctx) = canvas
        .picker()
        .and_then(|p| p.take_selected())
        .expect("fx.mix@1 in picker");
    canvas.close_picker();
    assert_eq!(mix_spec.id, "fx.mix@1");

    let placed = canvas.add_catalog_node(&mut session, mix_spec, world_pos, wire_ctx);
    assert!(
        matches!(placed, GraphEditOutcome::DraftUpdated { .. }),
        "2-input node without wires must stage cleanly as a canvas draft: {placed:?}"
    );
    assert_eq!(canvas.draft_nodes().len(), 1);
    let draft_id = canvas.draft_nodes()[0].id.clone();

    // Render draft card + wire first input (`a <- solid.result`): stays draft.
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        560,
        320,
        1,
        None,
        &[],
        0.9,
        InspectorTheme::Soul,
    );
    assert!(
        canvas
            .items()
            .iter()
            .any(|it| it.id == draft_id && it.kind == GraphNodeKind::Draft)
    );
    let wire_a = canvas.connect_ports(&mut session, "solid", "result", &draft_id, "a");
    assert!(matches!(wire_a, GraphEditOutcome::DraftUpdated { .. }));
    assert_eq!(canvas.draft_nodes().len(), 1);

    // Wire second input (`b <- tint.result`): auto-promotes atomically into `.esn`!
    let wire_b = canvas.connect_ports(&mut session, "tint", "result", &draft_id, "b");
    assert!(
        matches!(wire_b, GraphEditOutcome::Committed { .. }),
        "connecting final required input must promote draft atomically: {wire_b:?}"
    );
    assert!(canvas.draft_nodes().is_empty());
    assert!(
        session
            .graph()
            .expect("live graph")
            .nodes
            .iter()
            .any(|n| &*n.id.0 == draft_id.as_str()),
        "promoted node must exist in live compiled graph"
    );

    // Route the promoted `mix` node to output and evaluate a real frame!
    assert!(matches!(
        canvas.set_as_primary_output(&mut session, &draft_id, "result"),
        GraphEditOutcome::Committed { .. }
    ));
    let report = session
        .evaluate(&entelechy_graph::Context::default())
        .expect("evaluated edited graph");
    assert!(session.picture_of(&report).is_some());

    // 5. Auto-bypass delete on `mix` splices `solid.result` directly back to `output result`.
    let del_mix = canvas.delete_node(&mut session, &draft_id);
    assert!(
        matches!(del_mix, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("bypassed")),
        "deleting a mid-chain node must auto-bypass matching upstream input: {del_mix:?}"
    );
    assert!(
        !session
            .graph()
            .expect("live graph")
            .nodes
            .iter()
            .any(|n| &*n.id.0 == draft_id.as_str())
    );
    let report_after = session
        .evaluate(&entelechy_graph::Context::default())
        .expect("evaluated bypassed graph");
    assert!(session.picture_of(&report_after).is_some());

    // 6. Wire-to-void Node Picker auto-wires a 1-input node (`fx.tint@1`) in a single atomic commit.
    let ctx = WireSpawnContext {
        anchor_node: "solid".to_owned(),
        anchor_port: "result".to_owned(),
        anchor_ty: "Image".to_owned(),
        anchor_norm_ty: "grid<vec4>".to_owned(),
        anchor_dir: PortDirection::Output,
        anchor_is_draft: false,
    };
    canvas.open_picker(&session, 200, 120, (80.0, 40.0), Some(ctx));
    {
        let p = canvas.picker_mut().expect("wire picker");
        p.insert_text("tint");
    }
    let (tint_spec, pos, wire_ctx) = canvas.picker().and_then(|p| p.take_selected()).unwrap();
    canvas.close_picker();
    let spawned = canvas.add_catalog_node(&mut session, tint_spec, pos, wire_ctx);
    assert!(
        matches!(spawned, GraphEditOutcome::Committed { .. }),
        "1-input node dropped from a compatible wire must commit immediately: {spawned:?}"
    );
    assert!(
        session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "tint_2"),
        "unique node id `tint_2` should be allocated and compiled"
    );
}

#[cfg(feature = "documents")]
#[test]
fn box_select_multi_drag_duplicate_splice_knife_cut_and_cached_picker() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel {
        width: 640,
        height: 360,
        pixels: vec![0xFF00_0000; 640 * 360],
        centered: false,
        origin: Some((0, 0)),
    };
    canvas.set_mode(GraphLayoutMode::Flow);
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        0.5,
        InspectorTheme::Soul,
    );

    // 1. Marquee box-select across entire canvas selects multiple nodes; multi-drag moves all.
    canvas.begin_box_select(0.0, 0.0, false);
    canvas.update_box_select(640.0, 360.0);
    let selected_n = canvas.finish_box_select();
    assert!(
        selected_n >= 3,
        "full-canvas marquee must select at least 3 nodes, got {selected_n}"
    );
    let before_solid = canvas
        .items()
        .iter()
        .find(|i| i.id == "solid")
        .map(|i| (i.x, i.y))
        .unwrap();
    let before_tint = canvas
        .items()
        .iter()
        .find(|i| i.id == "tint")
        .map(|i| (i.x, i.y))
        .unwrap();
    canvas.drag_nodes_by("solid", 20.0, -10.0, 1);
    let after_solid = canvas
        .items()
        .iter()
        .find(|i| i.id == "solid")
        .map(|i| (i.x, i.y))
        .unwrap();
    let after_tint = canvas
        .items()
        .iter()
        .find(|i| i.id == "tint")
        .map(|i| (i.x, i.y))
        .unwrap();
    assert!(
        (after_solid.0 - before_solid.0).abs() > 1.0 && (after_tint.0 - before_tint.0).abs() > 1.0,
        "dragging one node in a multi-selection must move every selected node together"
    );

    // Reset layout restores base positions cleanly.
    canvas.reset_layout();
    let reset_solid = canvas
        .items()
        .iter()
        .find(|i| i.id == "solid")
        .map(|i| (i.x, i.y))
        .unwrap();
    assert!((reset_solid.0 - before_solid.0).abs() < 0.01);

    // 2. Duplicate multi-selected pair (`solid` + `tint`) clones both and remaps internal wire!
    canvas.select(Some("solid".to_owned()));
    canvas.toggle_select("tint".to_owned());
    assert_eq!(canvas.selected_set().len(), 2);
    let dup = canvas.duplicate_selected(&mut session);
    assert!(
        matches!(dup, GraphEditOutcome::Committed { .. }),
        "duplicating selected subgraph must commit atomically: {dup:?}"
    );
    let text = session.scene_text().unwrap();
    assert!(
        text.contains("node solid_2:") && text.contains("node tint_2:"),
        "expected cloned nodes `solid_2` and `tint_2` in:\n{text}"
    );
    assert!(
        text.contains("src <- solid_2.result;"),
        "internal wire between duplicated nodes must remap to cloned source:\n{text}"
    );

    // Batch delete removes both newly selected clones in one atomic transaction!
    let batch_del = canvas.delete_selected(&mut session);
    assert!(
        matches!(batch_del, GraphEditOutcome::Committed { .. }),
        "batch delete of isolated cloned subgraph must commit cleanly: {batch_del:?}"
    );
    assert!(
        !session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "solid_2" || &*n.id.0 == "tint_2")
    );

    // 3. Drop-on-wire auto-splice: route `solid -> out:result`, place a draft `fx.tint@1`,
    //    and splice it directly onto the `solid -> out:result` wire!
    assert!(matches!(
        canvas.set_as_primary_output(&mut session, "solid", "result"),
        GraphEditOutcome::Committed { .. }
    ));
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        0.7,
        InspectorTheme::Soul,
    );
    let wire_to_out = canvas
        .local_edge_hits()
        .iter()
        .find(|e| e.from_node == "solid" && e.to_node == "out:result")
        .cloned()
        .expect("solid -> out:result wire");

    // Open cached Node Picker, select `fx.tint@1` (1-input -> stages as draft).
    canvas.open_picker(&session, 180, 120, (0.0, 0.0), None);
    canvas.picker_mut().unwrap().insert_text("tint");
    let (tint_spec, pos, _) = canvas.picker().unwrap().take_selected().unwrap();
    canvas.close_picker();
    let staged = canvas.add_catalog_node(&mut session, tint_spec, pos, None);
    assert!(matches!(staged, GraphEditOutcome::DraftUpdated { .. }));
    let draft_id = canvas.draft_nodes()[0].id.clone();

    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        0.8,
        InspectorTheme::Soul,
    );
    let spliced = canvas.splice_node_onto_edge(&mut session, &draft_id, &wire_to_out);
    assert!(
        matches!(spliced, GraphEditOutcome::Committed { .. }),
        "splicing a 1-input draft onto a compatible wire must promote & rewire atomically: {spliced:?}"
    );
    let after_splice = session.scene_text().unwrap();
    assert!(
        after_splice.contains(&format!("output result <- {draft_id}.result;")),
        "output must now flow through spliced node:\n{after_splice}"
    );

    // 4. Knife wire-cut (`Ctrl+Right-Drag`) crosses a draft input wire and disconnects it cleanly.
    canvas.open_picker(&session, 200, 120, (90.0, 40.0), None);
    canvas.picker_mut().unwrap().insert_text("mix");
    let (mix_spec, mpos, _) = canvas.picker().unwrap().take_selected().unwrap();
    canvas.close_picker();
    let _ = canvas.add_catalog_node(&mut session, mix_spec, mpos, None);
    let mix_id = canvas.draft_nodes()[0].id.clone();
    let _ = canvas.connect_ports(&mut session, "solid", "result", &mix_id, "a");
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        1.0,
        InspectorTheme::Soul,
    );
    let draft_edge = canvas
        .local_edge_hits()
        .iter()
        .find(|e| e.to_node == mix_id && e.to_port == "a")
        .cloned()
        .expect("rendered draft input wire");
    let mid = draft_edge.pts[draft_edge.pts.len() / 2];
    canvas.begin_wire_cut(f64::from(mid.0) - 20.0, f64::from(mid.1) - 20.0);
    canvas.update_wire_cut(f64::from(mid.0) + 20.0, f64::from(mid.1) + 20.0);
    assert!(
        !canvas.wire_cut_intersections().is_empty(),
        "knife stroke crossing wire midpoint must detect intersection"
    );
    let cut_res = canvas
        .finish_wire_cut(&mut session)
        .expect("knife cut produced edit");
    assert!(
        matches!(cut_res, GraphEditOutcome::DraftUpdated { .. }),
        "knife cut must detach crossed draft wire: {cut_res:?}"
    );
    assert!(
        canvas.draft_node(&mix_id).unwrap().bound_inputs.is_empty(),
        "draft input `a` must be disconnected after knife cut"
    );
}

#[cfg(feature = "documents")]
#[test]
fn nebula_and_ring_stars_support_orbital_satellite_wiring_and_in_place_editing() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel {
        width: 560,
        height: 320,
        pixels: vec![0xFF00_0000; 560 * 320],
        centered: false,
        origin: Some((0, 0)),
    };

    for mode in [GraphLayoutMode::Nebula, GraphLayoutMode::Ring] {
        canvas.set_mode(mode);
        canvas.select(None);
        canvas.set_hovered(None);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            560,
            320,
            1,
            None,
            &[],
            0.5,
            InspectorTheme::Soul,
        );
        // Idle deep-space stars stay pure with zero visual socket clutter, while wires stay interactive.
        assert!(
            canvas.local_port_hits().is_empty(),
            "idle {mode:?} stars must keep zero orbital socket clutter"
        );
        assert!(
            !canvas.local_edge_hits().is_empty(),
            "{mode:?} star wires must be sampled for hover, splice, and knife cut"
        );
        let backdrop_before = canvas.backdrop_rebuilds();

        // Hovering `solid` star reveals its orbital output satellite without rebuilding L0 backdrop.
        canvas.set_hovered(Some("solid".to_owned()));
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            560,
            320,
            1,
            None,
            &[],
            0.6,
            InspectorTheme::Soul,
        );
        assert_eq!(
            canvas.backdrop_rebuilds(),
            backdrop_before,
            "revealing orbital satellites in {mode:?} must not rebuild L0 backdrop"
        );
        let solid_out = canvas
            .local_port_hits()
            .iter()
            .find(|p| {
                p.node_id == "solid" && p.port == "result" && p.direction == PortDirection::Output
            })
            .cloned()
            .expect("solid orbital output satellite");

        // Starting a star-wire drag automatically lights up compatible target star satellites!
        canvas.begin_wire_drag(solid_out);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            560,
            320,
            1,
            None,
            &[],
            0.7,
            InspectorTheme::Soul,
        );
        let out_in = canvas
            .local_port_hits()
            .iter()
            .find(|p| p.node_id == "out:result" && p.direction == PortDirection::Input)
            .cloned()
            .expect("compatible out:result star satellite during wire drag");
        canvas.update_wire_drag(f64::from(out_in.cx), f64::from(out_in.cy), 1);
        assert_eq!(
            canvas
                .wire_drag()
                .and_then(|d| d.snap_target.as_ref())
                .map(|t| t.node_id.as_str()),
            Some("out:result"),
            "star-wire drag in {mode:?} must magnetically snap to compatible star satellite"
        );
        canvas.cancel_wire_drag();

        // Opening Node Picker & placing a draft star keeps the user in Nebula/Ring (never jumps to Flow).
        canvas.open_picker(&session, 160, 120, (40.0, 20.0), None);
        assert_eq!(canvas.mode(), mode);
        canvas.picker_mut().unwrap().insert_text("mix");
        let (mix_spec, pos, _) = canvas.picker().unwrap().take_selected().unwrap();
        canvas.close_picker();
        let res = canvas.add_catalog_node(&mut session, mix_spec, pos, None);
        assert!(matches!(res, GraphEditOutcome::DraftUpdated { .. }));
        assert_eq!(
            canvas.mode(),
            mode,
            "placing a node in {mode:?} must remain in {mode:?}"
        );
        let draft_id = canvas.draft_nodes()[0].id.clone();
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            560,
            320,
            1,
            None,
            &[],
            0.8,
            InspectorTheme::Soul,
        );
        assert!(
            canvas
                .local_port_hits()
                .iter()
                .any(|p| p.node_id == draft_id && p.direction == PortDirection::Input),
            "draft star in {mode:?} must display orbital input satellites"
        );
        let _ = canvas.delete_node(&mut session, &draft_id);
    }
}

#[cfg(feature = "documents")]
#[test]
fn output_rewire_and_bypass_preserve_to_device_clause() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/audio_dev_test/scene.esn");
    let kern = PathBuf::from("/virtual/audio_dev_test/kernels/audio.ent");
    mem.write(
        &kern,
        b"kernel dev.osc@1 {\n\
          requires { field.write; }\n\
          output result: Rows<Vec2>;\n\
          compute { return vec2(0.1, 0.1); }\n\
        }\n\
        kernel dev.gain@1 {\n\
          requires { field.read; field.write; }\n\
          input src: Rows<Vec2>;\n\
          param amt: Float = 0.5;\n\
          output result: Rows<Vec2>;\n\
          compute { return sample(src) * amt; }\n\
        }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/audio.ent\";\n\
          node osc: dev.osc@1 { domain = 64; }\n\
          node amp: dev.gain@1 { src <- osc.result; }\n\
          output mix <- amp.result to sound;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(mem, &root, None, built.runtime);
    let _ = session.sync();
    assert!(session.graph().is_some(), "{:?}", session.why_no_scene());

    // Direct rewire of `out:mix` preserves `to sound;`.
    let mut canvas = GraphCanvas::default();
    canvas.sync_layout(&session);
    let rewire = canvas.connect_ports(&mut session, "osc", "result", "out:mix", "mix");
    assert!(
        matches!(rewire, GraphEditOutcome::Committed { .. }),
        "rewire failed: {rewire:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("output mix <- osc.result to sound;"),
        "expected `to sound;` preserved after rewire, got:\n{txt}"
    );

    // Undo back to `amp.result`, then bypass-delete `amp` -> `to sound;` still preserved!
    let _ = canvas.undo(&mut session);
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output mix <- amp.result to sound;")
    );
    let del = canvas.delete_node(&mut session, "amp");
    assert!(
        matches!(del, GraphEditOutcome::Committed { .. }),
        "bypass delete failed: {del:?}"
    );
    let txt2 = session.scene_text().unwrap();
    assert!(
        txt2.contains("output mix <- osc.result to sound;"),
        "expected `to sound;` preserved after bypass-delete, got:\n{txt2}"
    );

    // Lex-safe formatter ignores `// to fake` comments and preserves file targets.
    let sample = "// output kept <- fake to bogus;\n\
                  output kept <- a.out to \"saves/state.field\";\n\
                  output plain <- tone.out;\n";
    assert_eq!(
        edit::format_output_stmt(sample, "kept", "b.out"),
        "output kept <- b.out to \"saves/state.field\";"
    );
    assert_eq!(
        edit::format_output_stmt(sample, "plain", "other.out"),
        "output plain <- other.out;"
    );
}

#[cfg(feature = "documents")]
#[test]
fn duplicate_preserves_state_feedback_inline_kernel_and_undo_prunes_stale_drafts() {
    // 1. State feedback `<~` duplication (single node self-remaps, multi-node remaps both).
    let mut session = make_graph_session();
    let mut canvas = GraphCanvas::default();
    canvas.sync_layout(&session);
    canvas.select(Some("sim".to_owned()));
    let dup1 = canvas.duplicate_selected(&mut session);
    assert!(
        matches!(dup1, GraphEditOutcome::Committed { .. }),
        "duplicating `<~` state node must succeed: {dup1:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("prev <~ sim_2.result from init.result;"),
        "duplicated state node must remap self-feedback to `sim_2.result`, got:\n{txt}"
    );

    // Multi-select `init` + `sim` and duplicate together -> remaps BOTH `source` and `initial`.
    canvas.select(Some("init".to_owned()));
    canvas.toggle_select("sim".to_owned());
    let dup2 = canvas.duplicate_selected(&mut session);
    assert!(
        matches!(dup2, GraphEditOutcome::Committed { .. }),
        "duplicating init+sim pair must succeed: {dup2:?}"
    );
    let txt2 = session.scene_text().unwrap();
    assert!(
        txt2.contains("prev <~ sim_3.result from init_2.result;"),
        "paired state duplication must remap both source & initial, got:\n{txt2}"
    );

    // 2. Inline `node void: kernel { ... }` duplication works cleanly.
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/inline_clone/scene.esn");
    mem.write(
        &root,
        b"node void: kernel {\n\
            requires { field.write; }\n\
            output result: Image;\n\
            compute { return vec4(0.05, 0.06, 0.08, 1.0); }\n\
          }\n\
          output result <- void.result;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut inline_sess = Session::open_in(mem, &root, None, built.runtime);
    let _ = inline_sess.sync();
    assert!(inline_sess.graph().is_some());
    let mut inline_cv = GraphCanvas::default();
    inline_cv.sync_layout(&inline_sess);
    inline_cv.select(Some("void".to_owned()));
    let dup_inline = inline_cv.duplicate_selected(&mut inline_sess);
    assert!(
        matches!(dup_inline, GraphEditOutcome::Committed { .. }),
        "duplicating inline kernel node must succeed: {dup_inline:?}"
    );
    assert!(
        inline_sess
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "void_2"),
        "expected cloned inline kernel node `void_2`"
    );

    // 3. Undo prunes stale draft references cleanly when an upstream live node disappears.
    let mut fx_sess = make_editable_fx_session();
    let mut fx_cv = GraphCanvas::default();
    fx_cv.set_mode(GraphLayoutMode::Flow);
    fx_cv.sync_layout(&fx_sess);
    fx_cv.select(Some("solid".to_owned()));
    let d_solid = fx_cv.duplicate_selected(&mut fx_sess);
    assert!(matches!(d_solid, GraphEditOutcome::Committed { .. }));
    fx_cv.sync_layout(&fx_sess);

    fx_cv.open_picker(&fx_sess, 100, 100, (120.0, 80.0), None);
    fx_cv.picker_mut().unwrap().insert_text("mix");
    let (mix_spec, pos, _) = fx_cv.picker().unwrap().take_selected().unwrap();
    fx_cv.close_picker();
    let added = fx_cv.add_catalog_node(&mut fx_sess, mix_spec, pos, None);
    assert!(matches!(added, GraphEditOutcome::DraftUpdated { .. }));
    let draft_id = fx_cv.draft_nodes()[0].id.clone();
    fx_cv.sync_layout(&fx_sess);

    let wired = fx_cv.connect_ports(&mut fx_sess, "solid_2", "result", &draft_id, "a");
    assert!(matches!(wired, GraphEditOutcome::DraftUpdated { .. }));
    assert!(
        fx_cv
            .draft_node(&draft_id)
            .unwrap()
            .bound_inputs
            .contains_key("a")
    );

    // Undo removing `solid_2` must automatically prune the dangling binding from `draft_id`.
    let undone = fx_cv.undo(&mut fx_sess);
    assert!(matches!(undone, GraphEditOutcome::Committed { .. }));
    assert!(
        fx_cv.draft_node(&draft_id).unwrap().bound_inputs.is_empty(),
        "undo removing `solid_2` must prune stale draft input binding"
    );
}

#[cfg(feature = "documents")]
#[test]
fn node_literal_params_edit_reset_and_promote_with_undo() {
    let mut session = make_graph_session();
    let mut canvas = GraphCanvas::default();
    canvas.sync_layout(&session);

    // `sim` binds `gain = gain` (GraphParam) and leaves `damp` at Kernel default (0.95).
    let d0 = canvas.inspect_node(&session, "sim", &[]).unwrap();
    let damp0 = d0
        .node_params
        .iter()
        .find(|p| p.name == "damp")
        .expect("unbound kernel param `damp` in node_params");
    assert!(!damp0.is_overridden);
    assert_eq!(damp0.value, entelechy_kernel::Value::Float(0.95));

    // Edit `sim.damp` directly in `.esn`.
    let set_out = canvas.set_node_literal_param(
        &mut session,
        "sim",
        "damp",
        entelechy_kernel::Value::Float(0.75),
    );
    assert!(matches!(set_out, GraphEditOutcome::Committed { .. }));
    assert!(session.scene_text().unwrap().contains("damp = 0.75;"));
    canvas.sync_layout(&session);
    let d1 = canvas.inspect_node(&session, "sim", &[]).unwrap();
    let damp1 = d1.node_params.iter().find(|p| p.name == "damp").unwrap();
    assert!(damp1.is_overridden);
    assert_eq!(damp1.value, entelechy_kernel::Value::Float(0.75));

    // Reset `sim.damp` back to Kernel default.
    let rst_out = canvas.reset_node_literal_param(&mut session, "sim", "damp");
    assert!(matches!(rst_out, GraphEditOutcome::Committed { .. }));
    assert!(!session.scene_text().unwrap().contains("damp = 0.75;"));
    canvas.sync_layout(&session);
    let d2 = canvas.inspect_node(&session, "sim", &[]).unwrap();
    assert!(
        !d2.node_params
            .iter()
            .find(|p| p.name == "damp")
            .unwrap()
            .is_overridden
    );

    // Promote `sim.damp` to a top-level live scene `GraphParam` in one atomic transaction.
    let prom_out = canvas.promote_node_param(
        &mut session,
        "sim",
        "damp",
        "Float",
        entelechy_kernel::Value::Float(0.8),
    );
    assert!(
        matches!(prom_out, GraphEditOutcome::Committed { .. }),
        "promote failed: {prom_out:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("param damp: Float = 0.8;"),
        "missing scene param:\n{txt}"
    );
    assert!(
        txt.contains("damp = damp;"),
        "missing member binding:\n{txt}"
    );
    canvas.sync_layout(&session);
    let d3 = canvas.inspect_node(&session, "sim", &[]).unwrap();
    assert!(d3.graph_params.contains(&"damp".to_owned()));
    assert!(!d3.node_params.iter().any(|p| p.name == "damp"));

    // Undo reverts both the scene `param` declaration and node binding atomically.
    let undo_out = canvas.undo(&mut session);
    assert!(matches!(undo_out, GraphEditOutcome::Committed { .. }));
    let txt_after = session.scene_text().unwrap();
    assert!(!txt_after.contains("param damp: Float"));
}

#[test]
fn edge_hit_aabb_bounds_polyline_and_accelerates_hit_test() {
    let session = make_graph_session();
    let mut canvas = GraphCanvas::default();
    canvas.set_mode(GraphLayoutMode::Flow);
    let mut panel = hud::Panel {
        width: 480,
        height: 260,
        pixels: vec![0xFF00_0000; 480 * 260],
        centered: false,
        origin: Some((0, 0)),
    };
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        480,
        260,
        1,
        None,
        &[],
        0.0,
        InspectorTheme::Soul,
    );
    let edge = canvas
        .local_edge_hits()
        .first()
        .cloned()
        .expect("rendered flow edge hit");
    for &(x, y) in &edge.pts {
        assert!(x >= edge.aabb[0] - 0.01 && x <= edge.aabb[2] + 0.01);
        assert!(y >= edge.aabb[1] - 0.01 && y <= edge.aabb[3] + 0.01);
    }
    let mid = edge.pts[5];
    assert!(
        canvas
            .hit_test_edge(mid.0 as u32, mid.1 as u32, 1)
            .is_some(),
        "midpoint on sampled edge must hit"
    );
    assert!(
        canvas.hit_test_edge(2, 2, 1).is_none(),
        "distant corner must fast-reject via AABB"
    );
}

#[cfg(feature = "documents")]
#[test]
fn kernel_docs_surface_in_inspector_picker_and_drafts() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/doc_surface_test/scene.esn");
    let kern = PathBuf::from("/virtual/doc_surface_test/kernels/glow.ent");
    mem.write(
        &kern,
        b"// Non-doc header comment should be ignored.\n\
          /// Soft neon glow pass\n\
          /// with warm edge lift.\n\
          ///\n\
          /// Second paragraph stays out of 1-line summary.\n\
          kernel fx.glow@1 {\n\
              requires { field.read; field.write; }\n\
              input src: Image;\n\
              output result: Image;\n\
              compute { return sample(src); }\n\
          }\n\
          /// Solid backdrop generator.\n\
          kernel fx.bg@1 {\n\
              requires { field.write; }\n\
              output result: Image;\n\
              compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/glow.ent\";\n\
          node bg: fx.bg@1 { domain = vec2(8, 8); }\n\
          node glow: fx.glow@1 { src <- bg.result; }\n\
          output result <- glow.result;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(mem, &root, None, built.runtime);
    let _ = session.sync();
    assert!(session.graph().is_some(), "{:?}", session.why_no_scene());

    let mut canvas = GraphCanvas::default();
    canvas.sync_layout(&session);

    // 1. Live node detail extracts first paragraph of leading `///` doc comments.
    let d_glow = canvas.inspect_node(&session, "glow", &[]).unwrap();
    assert_eq!(
        d_glow.doc.as_deref(),
        Some("Soft neon glow pass with warm edge lift.")
    );
    let d_bg = canvas.inspect_node(&session, "bg", &[]).unwrap();
    assert_eq!(d_bg.doc.as_deref(), Some("Solid backdrop generator."));

    // 2. NodePicker surfaces runtime kernel `///` docs and carries them onto staged drafts.
    canvas.open_picker(&session, 160, 100, (80.0, 40.0), None);
    canvas.picker_mut().unwrap().insert_text("glow");
    let (spec, pos, _) = canvas.picker().unwrap().take_selected().unwrap();
    canvas.close_picker();
    assert_eq!(
        spec.doc.as_deref(),
        Some("Soft neon glow pass with warm edge lift.")
    );
    let staged = canvas.add_catalog_node(&mut session, spec, pos, None);
    assert!(matches!(staged, GraphEditOutcome::DraftUpdated { .. }));
    let draft_id = canvas.draft_nodes()[0].id.clone();
    canvas.sync_layout(&session);
    let d_draft = canvas.inspect_node(&session, &draft_id, &[]).unwrap();
    assert_eq!(
        d_draft.doc.as_deref(),
        Some("Soft neon glow pass with warm edge lift.")
    );
}

#[cfg(feature = "documents")]
#[test]
fn shared_human_and_ai_undo_captures_protocol_compose_and_reverts_cleanly() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    canvas.sync_layout(&session);
    assert!(!canvas.can_undo(), "initial baseline must not push undo");
    assert!(
        !canvas.observe_scene_changes(&session),
        "steady-frame observation with no revision change is O(1) false"
    );

    // 1. AI Creation Protocol composes a new `glow` node via `Origin::Protocol`.
    let prev_origin = session.act_for(entelechy_session::Origin::Protocol("mcp".into()));
    use entelechy_session::scene_edit::{Edit, StatementKind, Target};
    let ai_edits = vec![
        Edit {
            target: Target::Statement {
                kind: StatementKind::Node,
                name: "glow".to_owned(),
            },
            text: Some("node glow: fx.tint@1 { src <- tint.result; }".to_owned()),
        },
        Edit {
            target: Target::Statement {
                kind: StatementKind::Output,
                name: "result".to_owned(),
            },
            text: Some("output result <- glow.result;".to_owned()),
        },
    ];
    let _ = session.apply_scene_edits(&ai_edits).expect("ai compose");
    let _ = session.act_for(prev_origin);
    assert!(
        session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "glow")
    );

    // 2. Observing the session captures the AI compose into the shared Undo stack.
    assert!(
        canvas.observe_scene_changes(&session),
        "external protocol compose must be recorded into shared Undo stack"
    );
    assert!(canvas.can_undo());
    let summary = canvas.undo_summary().expect("undo summary").to_owned();
    assert!(
        summary.contains("ai compose") && summary.contains("+glow"),
        "expected human-readable AI compose summary, got `{summary}`"
    );
    assert!(
        !canvas.observe_scene_changes(&session),
        "re-observing the same revision must not duplicate Undo entries"
    );

    // 3. Human presses Ctrl+Z -> reverts AI compose atomically, Ctrl+Y -> restores it!
    let undone = canvas.undo(&mut session);
    assert!(
        matches!(undone, GraphEditOutcome::Committed { .. }),
        "undoing AI compose must commit cleanly: {undone:?}"
    );
    assert!(
        !session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "glow"),
        "undo must remove AI-composed `glow` node"
    );
    assert!(
        !canvas.observe_scene_changes(&session),
        "human undo must sync baseline so it is never re-recorded as external edit"
    );

    let redone = canvas.redo(&mut session);
    assert!(matches!(redone, GraphEditOutcome::Committed { .. }));
    assert!(
        session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "glow"),
        "redo must restore AI-composed `glow` node"
    );

    // 4. Even if human presses Ctrl+Z immediately after a second AI compose BEFORE
    //    the next render tick calls `observe_scene_changes`, `undo()` catches and reverts it!
    let prev_origin2 = session.act_for(entelechy_session::Origin::Protocol("socket 2".into()));
    let _ = session
        .apply_scene_edits(&[Edit {
            target: Target::Statement {
                kind: StatementKind::Node,
                name: "extra".to_owned(),
            },
            text: Some("node extra: fx.tint@1 { src <- glow.result; }".to_owned()),
        }])
        .expect("second ai compose");
    let _ = session.act_for(prev_origin2);
    assert!(
        session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "extra")
    );
    let immediate_undo = canvas.undo(&mut session);
    assert!(
        matches!(immediate_undo, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("ai compose") && summary.contains("+extra")),
        "same-tick undo must catch and revert latest AI compose: {immediate_undo:?}"
    );
    assert!(
        !session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "extra")
    );
}

#[cfg(feature = "documents")]
#[test]
fn disconnecting_required_input_demotes_leaf_to_draft_and_blocks_in_use_node() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    canvas.set_mode(GraphLayoutMode::Flow);
    canvas.sync_layout(&session);

    // 1. Disconnecting a required input on an in-use node (`tint` feeds `output result`)
    //    must be cleanly refused BEFORE writing a broken `.esn` that halts `evaluate()`.
    let blocked = canvas.disconnect_input(&mut session, "tint", "src");
    assert!(
        matches!(blocked, GraphEditOutcome::Rejected(ref m) if m.contains("required")),
        "disconnecting required input on in-use node must refuse cleanly: {blocked:?}"
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok(),
        "session evaluation must remain healthy after refused disconnect"
    );

    // 2. Add a leaf node `extra` with tuned literal param `strength = 0.75;`, then
    //    disconnect `extra.src`: must demote `extra` to a DraftNode preserving `strength = 0.75;`
    //    so evaluation NEVER freezes with `MissingInput`, and re-wiring promotes it back intact!
    use entelechy_session::scene_edit::{Edit, StatementKind, Target};
    let _ = session
        .apply_scene_edits(&[Edit {
            target: Target::Statement {
                kind: StatementKind::Node,
                name: "extra".to_owned(),
            },
            text: Some(
                "node extra: fx.tint@1 {\n    src <- solid.result;\n    scale = 0.75;\n}"
                    .to_owned(),
            ),
        }])
        .expect("add leaf node extra");
    canvas.sync_layout(&session);

    let demoted = canvas.disconnect_input(&mut session, "extra", "src");
    assert!(
        matches!(demoted, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("draft")),
        "disconnecting required input on unused leaf node must demote cleanly to draft: {demoted:?}"
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok(),
        "viewport evaluation must keep running cleanly after leaf disconnect"
    );
    let draft = canvas
        .draft_node("extra")
        .expect("leaf node `extra` staged as DraftNode");
    assert!(
        draft
            .extra_members
            .iter()
            .any(|m| m.contains("scale = 0.75")),
        "demoted draft must preserve tuned literal params: {:?}",
        draft.extra_members
    );

    // Re-wiring `extra.src` auto-promotes `extra` back into `.esn` with `scale = 0.75;` intact!
    canvas.sync_layout(&session);
    let promoted = canvas.connect_ports(&mut session, "tint", "result", "extra", "src");
    assert!(
        matches!(promoted, GraphEditOutcome::Committed { .. }),
        "re-wiring demoted draft must auto-promote back into .esn: {promoted:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("src <- tint.result;") && txt.contains("scale = 0.75;"),
        "re-promoted node must keep both new wire and preserved literal param:\n{txt}"
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok(),
        "re-promoted scene must evaluate cleanly"
    );
}

#[cfg(feature = "documents")]
#[test]
fn loop_wire_drag_upgrades_initialized_input_to_temporal_state_feedback() {
    let mut session = make_editable_fx_session();
    let mut canvas = GraphCanvas::default();
    canvas.set_mode(GraphLayoutMode::Flow);
    let mut panel = hud::Panel {
        width: 640,
        height: 360,
        pixels: vec![0xFF00_0000; 640 * 360],
        centered: false,
        origin: Some((0, 0)),
    };
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        0.5,
        InspectorTheme::Soul,
    );

    // 1. Magnetic self-loop snap: dragging `tint.result` toward `tint.src` (already bound to `solid.result`)
    //    must magnetically snap onto `tint.src`!
    let tint_out = canvas
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "tint" && p.port == "result" && p.direction == PortDirection::Output)
        .cloned()
        .expect("tint.result output socket");
    let tint_in = canvas
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "tint" && p.port == "src" && p.direction == PortDirection::Input)
        .cloned()
        .expect("tint.src bound input socket");
    canvas.begin_wire_drag(tint_out);
    canvas.update_wire_drag(f64::from(tint_in.cx), f64::from(tint_in.cy), 1);
    let snap = canvas
        .wire_drag()
        .and_then(|d| d.snap_target.as_ref())
        .cloned()
        .expect("self-loop magnetic snap onto bound input");
    assert_eq!(snap.node_id, "tint");
    assert_eq!(snap.port, "src");
    canvas.cancel_wire_drag();

    // 2. Committing the self-loop upgrades `src <- solid.result;` into `src <~ tint.result from solid.result;`!
    let looped = canvas.connect_ports(&mut session, "tint", "result", "tint", "src");
    assert!(
        matches!(looped, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("<~")),
        "self-loop on initialized input must upgrade to `<~` state feedback: {looped:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("src <~ tint.result from solid.result;"),
        "expected `<~` feedback wire in .esn, got:\n{txt}"
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok(),
        "temporal feedback scene must evaluate cleanly"
    );

    // 3. Multi-node backward cycle (`tint_2.result -> tint.src`) also upgrades cleanly to `<~`!
    canvas.sync_layout(&session);
    canvas.select(Some("tint".to_owned()));
    let _ = canvas.duplicate_selected(&mut session);
    let _ = canvas.connect_ports(&mut session, "tint", "result", "tint_2", "src");
    let multi_loop = canvas.connect_ports(&mut session, "tint_2", "result", "tint", "src");
    assert!(
        matches!(multi_loop, GraphEditOutcome::Committed { ref summary, .. } if summary.contains("<~")),
        "multi-node backward wire must upgrade to `<~` feedback: {multi_loop:?}"
    );
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("src <~ tint_2.result from solid.result;")
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok()
    );

    // 4. Undo reverts feedback cleanly.
    assert!(matches!(
        canvas.undo(&mut session),
        GraphEditOutcome::Committed { .. }
    ));
}

#[cfg(feature = "documents")]
#[test]
fn structural_struct_ports_snap_across_live_and_draft_and_draft_self_loop_promotes() {
    use std::path::Path;
    use std::sync::Arc;

    use entelechy_session::Store;
    let store = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/struct_wiring_test/scene.esn");
    store
        .write(
            Path::new("/virtual/struct_wiring_test/tools.ent"),
            b"struct ToolSlot { kind: Int; icon: Int; size: Int; flags: Int; }
@domain(1)
kernel tool.brush@1 {
    requires { field.write; }
    output result: Rows<ToolSlot>;
    compute { return ToolSlot { kind: 0, icon: 0, size: 0, flags: 0 }; }
}
@domain(\"count(a) + count(b)\")
kernel tool.merge@1 {
    requires { field.read; field.write; }
    input a: Rows<ToolSlot>;
    input b: Rows<ToolSlot>;
    output result: Rows<ToolSlot>;
    compute { return if element() < count(a) { at(a, element()) } else { at(b, element() - count(a)) }; }
}
",
        )
        .unwrap();
    store
        .write(
            Path::new("/virtual/struct_wiring_test/paint.ent"),
            b"struct PaintToolSlot { kind: Int; icon: Int; size: Int; flags: Int; }
kernel solid.bg@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
kernel pixel.paint@1 {
    requires { field.read; field.write; }
    input bg: Image;
    input prev: Image;
    input tools: Rows<PaintToolSlot>;
    output result: Image;
    output strokes: Image;
    compute {
        let s = sample(prev);
        let b = sample(bg);
        let k = float(at(tools, 0).kind) * 0.01;
        return { result: vec4(b.rgb + vec3(k, k, k), 1.0), strokes: s };
    }
}
",
        )
        .unwrap();
    store
        .write(
            &root,
            b"use \"tools.ent\";
use \"paint.ent\";

node bg: solid.bg@1 {
    domain = vec2(8, 8);
}

node brush: tool.brush@1 {
    domain = 1;
}

output picture <- bg.result;
",
        )
        .unwrap();

    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut session = Session::open_in(store, &root, None, built.runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "struct wiring scene failed: {:?} ({events:?})",
        session.why_no_scene()
    );
    let mut canvas = GraphCanvas::default();
    canvas.set_mode(GraphLayoutMode::Flow);
    let mut panel = hud::Panel {
        width: 640,
        height: 360,
        pixels: vec![0xFF00_0000; 640 * 360],
        centered: false,
        origin: Some((0, 0)),
    };
    canvas.sync_layout(&session);

    // 1. Live `brush.result` must display real struct name `Rows<ToolSlot>` (not `Rows<S0>`)
    //    and carry canonical structural key `rows<int,int,int,int>`.
    let brush_item = canvas
        .items()
        .iter()
        .find(|i| i.id == "brush")
        .expect("brush item");
    assert_eq!(brush_item.out_ports[0].ty, "Rows<ToolSlot>");
    assert_eq!(brush_item.out_ports[0].norm_ty, "rows<int,int,int,int>");

    // 2. Spawn `pixel.paint@1` (which uses a DIFFERENT struct name `PaintToolSlot`!) via picker
    //    and wire: `bg.result -> paint.bg`, `brush.result -> paint.tools`, AND self-loop
    //    `paint.strokes -> paint.prev` directly on the DraftNode!
    canvas.open_picker(&session, 120, 80, (120.0, 40.0), None);
    canvas.picker_mut().unwrap().insert_text("paint");
    let (spec, pos, ctx) = canvas
        .picker()
        .unwrap()
        .take_selected()
        .expect("paint spec in picker");
    assert_eq!(spec.id, "pixel.paint@1");
    canvas.close_picker();
    let placed = canvas.add_catalog_node(&mut session, spec, pos, ctx);
    assert!(matches!(placed, GraphEditOutcome::DraftUpdated { .. }));

    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        640,
        360,
        1,
        None,
        &[],
        0.5,
        InspectorTheme::Soul,
    );

    // Magnetic snap from live `brush.result` (`Rows<ToolSlot>`) to draft `paint.tools` (`Rows<PaintToolSlot>`).
    let brush_out = canvas
        .local_port_hits()
        .iter()
        .find(|p| {
            p.node_id == "brush" && p.port == "result" && p.direction == PortDirection::Output
        })
        .cloned()
        .expect("brush.result socket");
    let paint_tools_in = canvas
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "paint" && p.port == "tools" && p.direction == PortDirection::Input)
        .cloned()
        .expect("paint.tools draft socket");
    canvas.begin_wire_drag(brush_out);
    canvas.update_wire_drag(
        f64::from(paint_tools_in.cx),
        f64::from(paint_tools_in.cy),
        1,
    );
    assert_eq!(
        canvas
            .wire_drag()
            .and_then(|d| d.snap_target.as_ref())
            .map(|t| (t.node_id.as_str(), t.port.as_str())),
        Some(("paint", "tools")),
        "structurally identical Rows<ToolSlot> must snap onto draft Rows<PaintToolSlot>"
    );
    canvas.cancel_wire_drag();

    // `pixel.paint@1` auto-pre-loops its `prev` feedback port to `paint.strokes` on spawn!
    // Wiring ONLY `brush.result -> paint.tools` and `bg.result -> paint.bg` immediately promotes
    // it with `prev <~ paint.strokes from bg.result;` — zero extra manual loop step required!
    let draft_paint = canvas.draft_node("paint").expect("draft paint");
    let prev_bind = draft_paint
        .bound_inputs
        .get("prev")
        .expect("prev auto-pre-looped on spawn");
    assert!(prev_bind.is_state);
    assert_eq!(prev_bind.src_expr, "paint.strokes");

    let w1 = canvas.connect_ports(&mut session, "brush", "result", "paint", "tools");
    assert!(
        matches!(w1, GraphEditOutcome::DraftUpdated { .. }),
        "wiring cross-name struct port must succeed: {w1:?}"
    );
    let w2 = canvas.connect_ports(&mut session, "bg", "result", "paint", "bg");
    assert!(
        matches!(w2, GraphEditOutcome::Committed { .. }),
        "binding final bg input must promote draft with auto `<~` self-loop: {w2:?}"
    );
    let txt = session.scene_text().unwrap();
    assert!(
        txt.contains("prev <~ paint.strokes from bg.result;"),
        "expected promoted `<~` self-loop with `from bg.result`, got:\n{txt}"
    );
    assert!(
        session
            .evaluate(&entelechy_kernel::Context::default())
            .is_ok(),
        "promoted structurally-wired paint scene must evaluate cleanly"
    );

    // Also verify 1-click self-loop suggestion when a live node has stateless `prev <- bg.result;`.
    let _ = canvas.connect_ports(&mut session, "bg", "result", "paint", "prev");
    canvas.sync_layout(&session);
    assert_eq!(
        canvas.suggest_self_loop_ports("paint", None),
        Some(("strokes".to_owned(), "prev".to_owned()))
    );
    let detail = canvas
        .inspect_node(&session, "paint", &[])
        .expect("paint detail");
    assert_eq!(
        detail.suggested_state_loop,
        Some(("strokes".to_owned(), "prev".to_owned()))
    );
    let upgraded = canvas.connect_ports(&mut session, "paint", "strokes", "paint", "prev");
    assert!(matches!(upgraded, GraphEditOutcome::Committed { .. }));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("prev <~ paint.strokes from bg.result;")
    );
}

#[test]
fn fit_frames_every_node_of_dense_graph_across_all_four_modes_in_short_drawer() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/dense_fit/scene.esn");
    let mut src = String::from(
        "kernel fit.seed@1 {\n\
           requires { field.write; }\n\
           output out: Image;\n\
           compute { return vec4(0.2, 0.3, 0.4, 1.0); }\n\
         }\n\
         kernel fit.step@1 {\n\
           requires { field.read; field.write; }\n\
           input src: Image;\n\
           output out: Image;\n\
           compute { return sample(src); }\n\
         }\n\
         node n0: fit.seed@1 { domain = vec2(4, 4); }\n",
    );
    // 64 chained nodes spanning a huge world bounding box across 64 topological ranks.
    for i in 1..64 {
        let prev = i - 1;
        src.push_str(&format!(
            "node n{i}: fit.step@1 {{ domain = vec2(4, 4); src <- n{prev}.out; }}\n"
        ));
    }
    src.push_str("output main <- n63.out;\n");
    mem.write(&root, src.as_bytes()).unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "dense scene failed: {events:?}");

    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel::default();
    for s in [1u32, 2u32] {
        let (vw, vh) = (560u32 * s, 170u32 * s);
        hud::reset_panel(&mut panel, vw, vh, 0xFF00_0000, false, None);

        for mode in [
            GraphLayoutMode::Nebula,
            GraphLayoutMode::Ring,
            GraphLayoutMode::Flow,
            GraphLayoutMode::Seed,
        ] {
            canvas.set_mode(mode);
            canvas.request_fit();
            canvas.render_into(
                &mut panel,
                &session,
                0,
                0,
                vw,
                vh,
                s,
                None,
                &[],
                0.0,
                InspectorTheme::Soul,
            );
            let total = canvas.items().len();
            assert!(
                total >= 65,
                "{mode:?} s={s} expected >= 65 items, got {total}"
            );
            let hits = canvas.local_hits();
            assert_eq!(
                hits.len(),
                total,
                "{mode:?} s={s} FIT must keep all {total} nodes inside a short {vw}x{vh} drawer (zoom={}, visible={})",
                canvas.zoom(),
                hits.len()
            );
            let min_margin = 4 * s;
            for hit in hits {
                let (x, y, w, h) = hit.rect;
                let cx = x + w / 2;
                let cy = y + h / 2;
                assert!(
                    cx >= min_margin
                        && cx + min_margin <= vw
                        && cy >= min_margin
                        && cy + min_margin <= vh,
                    "{mode:?} s={s} node {} center ({cx},{cy}) clipped near edge of {vw}x{vh} (rect={:?}, zoom={})",
                    hit.id,
                    hit.rect,
                    canvas.zoom()
                );
                if matches!(mode, GraphLayoutMode::Flow | GraphLayoutMode::Seed) {
                    assert!(
                        x > 0 && y > 0 && x + w < vw && y + h < vh,
                        "{mode:?} s={s} card {} rect {:?} clipped against {vw}x{vh} (zoom={})",
                        hit.id,
                        hit.rect,
                        canvas.zoom()
                    );
                }
            }
        }
    }
}

#[test]
fn graph_soul_polish_glass_cards_retina_font_zero_drag_l0_align_guides_and_edge_del() {
    let session = make_graph_session();
    let mut canvas = GraphCanvas::default();
    let mut panel = hud::Panel::default();

    // 1. Retina 2x font crispness: at `scale = 2` and `zoom = 1.0`, `text_scale` MUST be 2 (not 1).
    canvas.set_mode(GraphLayoutMode::Flow);
    canvas.set_glass_opacity(0.0);
    canvas.zoom = 1.0;
    canvas.needs_fit = false;
    hud::reset_panel(&mut panel, 1280, 720, 0x0000_0000, false, None);
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        1280,
        720,
        2,
        None,
        &[],
        0.0,
        InspectorTheme::Soul,
    );
    assert_eq!(
        canvas.static_cache.text_scale, 2,
        "2x Retina at zoom=1.0 must render native 2x typography"
    );
    // Zooming out below 0.72 gracefully steps down to half-scale LOD.
    canvas.zoom = 0.5;
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        1280,
        720,
        2,
        None,
        &[],
        0.0,
        InspectorTheme::Soul,
    );
    assert_eq!(canvas.static_cache.text_scale, 1);

    // 2. Frosted-glass Flow cards stay genuinely translucent (alpha < 220) at 0% Studio glass.
    canvas.zoom = 1.0;
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        1280,
        720,
        1,
        None,
        &[],
        0.0,
        InspectorTheme::Soul,
    );
    let init_hit = canvas
        .local_hits()
        .iter()
        .find(|h| h.id == "init")
        .expect("init card")
        .rect;
    let mid_x = (init_hit.0 + init_hit.2 / 2) as usize;
    let mid_y = (init_hit.1 + init_hit.3 - 3) as usize;
    let card_px = panel.pixels[mid_y * 1280 + mid_x];
    let card_a = card_px >> 24;
    assert!(
        (80..220).contains(&card_a),
        "0% glass Flow card must render true frosted glass (not opaque 0xF0), got alpha={card_a}"
    );

    // 3. Dragging a node in Flow causes ZERO L0 backdrop rebuilds AND live-repaints L1!
    let bd_before_flow = canvas.backdrop_rebuilds();
    let rect_before_drag = canvas
        .local_hits()
        .iter()
        .find(|h| h.id == "init")
        .expect("init hit before drag")
        .rect;
    for _ in 0..5 {
        canvas.drag_nodes_by_snapped("init", 12.0, 6.0, 1, false);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            1280,
            720,
            1,
            None,
            &[],
            0.0,
            InspectorTheme::Soul,
        );
    }
    let rect_during_drag = canvas
        .local_hits()
        .iter()
        .find(|h| h.id == "init")
        .expect("init hit during drag")
        .rect;
    assert_ne!(
        rect_during_drag.0, rect_before_drag.0,
        "L1 graph layer MUST live-repaint moved card on every drag frame"
    );
    assert_ne!(
        rect_during_drag.1, rect_before_drag.1,
        "L1 graph layer MUST live-repaint moved card Y on every drag frame"
    );
    canvas.set_node_dragging(false);
    assert_eq!(
        canvas.backdrop_rebuilds(),
        bd_before_flow,
        "dragging nodes in Flow must never rebuild L0 dot-grid backdrop"
    );

    // 3b. `Alt`-drag 16-unit grid snap accumulates small deltas instead of sticking at 0.
    let x_before_snap = canvas.items.iter().find(|i| i.id == "init").unwrap().x;
    for _ in 0..12 {
        canvas.drag_nodes_by_snapped("init", 2.0, 0.0, 1, true);
    }
    let x_after_snap = canvas.items.iter().find(|i| i.id == "init").unwrap().x;
    canvas.set_node_dragging(false);
    assert!(
        (x_after_snap - x_before_snap).abs() >= 15.5,
        "small incremental Alt-drags must accumulate across 16-unit grid steps ({x_before_snap} -> {x_after_snap})"
    );
    assert!(
        (x_after_snap / 16.0 - (x_after_snap / 16.0).round()).abs() < 1e-3,
        "Alt-snapped X must land cleanly on a 16-unit grid line, got {x_after_snap}"
    );

    // 4. Multi-node alignment (horizontal & vertical) aligns selected node centers cleanly.
    canvas.select_all();
    assert!(canvas.align_selected(true));
    let ys: Vec<f32> = canvas.items.iter().map(|it| it.y + it.h * 0.5).collect();
    assert!(
        ys.windows(2).all(|w| (w[0] - w[1]).abs() < 0.5),
        "horizontal alignment must equalize node centers Y: {ys:?}"
    );
    assert!(canvas.align_selected(false));
    let xs: Vec<f32> = canvas.items.iter().map(|it| it.x + it.w * 0.5).collect();
    assert!(
        xs.windows(2).all(|w| (w[0] - w[1]).abs() < 0.5),
        "vertical alignment must equalize node centers X: {xs:?}"
    );

    // 5. Smart alignment guides activate within 5 units and clear on drag release.
    canvas.select(Some("init".to_owned()));
    canvas.drag_nodes_by_snapped("init", 0.5, 0.0, 1, false);
    assert!(
        canvas.align_guide_x.is_some(),
        "dragging aligned node must illuminate vertical alignment guide"
    );
    canvas.set_node_dragging(false);
    assert!(canvas.align_guide_x.is_none() && canvas.align_guide_y.is_none());

    // 6. Micro-HUD Fit badge renders in bottom-right corner and responds to hit test.
    canvas.render_into(
        &mut panel,
        &session,
        0,
        0,
        1280,
        720,
        1,
        None,
        &[],
        0.0,
        InspectorTheme::Soul,
    );
    let (hx, hy, hw, hh) = canvas.hud_fit_rect;
    assert!(hw > 20 && hh > 6, "bottom-right micro-HUD pill must render");
    assert!(canvas.hit_test_hud_fit(hx + hw / 2, hy + hh / 2));

    // 7. Wire drag near canvas edge triggers edge auto-pan.
    let cam_before = canvas.camera_center();
    if let Some(port) = canvas.local_port_hits().first().cloned() {
        canvas.begin_wire_drag(port);
        assert!(
            canvas.nudge_edge_auto_pan(4.0, 360.0, 1),
            "dragging wire near left edge must auto-pan camera"
        );
        assert!(canvas.camera_center().0 < cam_before.0);
        let _ = canvas.cancel_wire_drag();
    }

    // 8. Damped camera glide (`glide_fit`) computes target & settles cleanly via `step_camera_glide`.
    canvas.pan_by(120.0, 80.0, 1);
    canvas.glide_fit();
    assert!(canvas.is_camera_gliding());
    for _ in 0..160 {
        if !canvas.step_camera_glide() {
            break;
        }
    }
    assert!(
        !canvas.is_camera_gliding(),
        "camera glide must settle cleanly to 0% CPU resting state"
    );
}
