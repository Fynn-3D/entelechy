use std::path::PathBuf;
use std::sync::Arc;

use entelechy_session::Session;
use entelechy_session::play::hud;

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
        InspectorTheme::Void,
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
        InspectorTheme::Void,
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
        InspectorTheme::Void,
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
        InspectorTheme::Void,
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
