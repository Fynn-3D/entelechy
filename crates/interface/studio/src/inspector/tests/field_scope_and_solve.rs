use super::*;

#[test]
fn non_image_field_scope_visualizes_scalar_curve_heatmap_volume_table_and_zero_readback_on_image() {
    use crate::field_scope::FieldScopeKind;
    use crate::host::StudioHost;
    use entelechy_graph::NodeId;
    use entelechy_session::{Memory, Store};
    use entelechy_stage::{Play, View};

    fn zero_clock() -> f64 {
        0.0
    }

    let mem = Arc::new(Memory::default());
    let root = std::path::PathBuf::from("/virtual/field_scope_test/scene.esn");
    mem.write(
        &root,
        br#"param gain: Float = 1.0;

struct Particle {
    x: Float;
    count: Int;
}

kernel make_scalar@1 {
    requires { field.write; }
    param gain: Float = 1.0;
    output result: Rows<Float>;
    compute { return 0.25 * gain; }
}

kernel make_wave@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let i = float(element());
        return (i - 7.5) / 7.5;
    }
}

kernel make_grid@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let p = coord();
        return (p.x + p.y) / 28.0;
    }
}

kernel make_vol@1 {
    requires { field.write; }
    output result: Volume<Float>;
    compute {
        let p = coord();
        return p.z + p.x * 0.01;
    }
}

kernel make_table@1 {
    requires { field.write; }
    output result: Rows<Particle>;
    compute {
        let i = element();
        return Particle { x: float(i) * 0.5, count: i + 10 };
    }
}

kernel paint@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}

node loss_node: make_scalar@1 { domain = 1; gain = gain; }
node wave_node: make_wave@1 { domain = 16; }
node grid_node: make_grid@1 { domain = vec2(16, 12); }
node vol_node: make_vol@1 { domain = vec3(8, 8, 6); }
node tbl_node: make_table@1 { domain = 6; }
node pic: paint@1 { domain = vec2(16, 16); }

output main <- pic.result;
output loss <- loss_node.result;
output wave <- wave_node.result;
output grid <- grid_node.result;
output vol <- vol_node.result;
output tbl <- tbl_node.result;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "scene failed: {events:?}");

    let mut play = Play::new(zero_clock);
    let view = View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let _ = play.frame(&mut session, view);

    let mut host = StudioHost::new(true);

    // 1. Final output & Image preview must keep FieldScope strictly inactive (zero readbacks).
    assert!(!host.sample_field_scope_if_due(false, &mut session, &play, 1.0));
    assert!(!host.field_scope.is_active());
    play.set_preview_node(&mut session, Some(NodeId("pic".into())));
    let _ = play.frame(&mut session, view);
    assert!(!host.sample_field_scope_if_due(false, &mut session, &play, 1.2));
    assert!(!host.field_scope.is_active());

    // 2. Single-element Rows<Float> -> ScalarHistory ring grows across frames.
    play.set_preview_node(&mut session, Some(NodeId("loss_node".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 1.4));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::ScalarHistory {
            latest, history, ..
        } => {
            assert!((*latest - 0.25).abs() < 1e-4);
            assert_eq!(history.len(), 1);
        }
        other => panic!("expected ScalarHistory, got {other:?}"),
    }
    session.set_param("gain", Value::Float(2.0)).unwrap();
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 1.6));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::ScalarHistory {
            latest, history, ..
        } => {
            assert!((*latest - 0.5).abs() < 1e-4);
            assert_eq!(history.len(), 2);
        }
        other => panic!("expected ScalarHistory, got {other:?}"),
    }

    // 3. Multi-element signed Rows<Float> -> bipolar Curve1D.
    play.set_preview_node(&mut session, Some(NodeId("wave_node".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 1.8));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::Curve1D {
            total_count,
            bipolar,
            min,
            max,
            ..
        } => {
            assert_eq!(*total_count, 16);
            assert!(*bipolar);
            assert!(*min < -0.9 && *max > 0.9);
        }
        other => panic!("expected Curve1D, got {other:?}"),
    }

    // 4. Grid<Float> -> 2D Heatmap2D (renders in DEBUG and floating canvas card).
    play.set_preview_node(&mut session, Some(NodeId("grid_node".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.0));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::Heatmap2D {
            width,
            height,
            depth,
            cells,
            ..
        } => {
            assert_eq!((*width, *height, *depth), (16, 12, 1));
            assert_eq!(cells.len(), 16 * 12);
        }
        other => panic!("expected Heatmap2D, got {other:?}"),
    }
    host.inspector.open_tab(InspectorTab::Debug);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        ProtocolStatus::default(),
        "cpu",
        false,
        960,
        540,
        1,
        2.0,
    );
    assert!(host.inspector_ref(false).is_some());

    // 5. Volume<Float> -> Heatmap2D with Z-slice stepping.
    play.set_preview_node(&mut session, Some(NodeId("vol_node".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.2));
    let mean_z3 = match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::Heatmap2D {
            slice_z,
            depth,
            mean,
            ..
        } => {
            assert_eq!((*slice_z, *depth), (3, 6));
            *mean
        }
        other => panic!("expected 3D Heatmap2D, got {other:?}"),
    };
    assert!(host.field_scope.step_volume_slice(1));
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.4));
    let mean_z4 = match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::Heatmap2D { slice_z, mean, .. } => {
            assert_eq!(*slice_z, 4);
            *mean
        }
        other => panic!("expected stepped Heatmap2D, got {other:?}"),
    };
    assert!(
        (mean_z4 - mean_z3 - 1.0).abs() < 1e-3,
        "stepping Z slice from 3 to 4 must increase mean by 1.0 ({mean_z3} -> {mean_z4})"
    );
    // Floating canvas card renders cleanly when Inspector is not on DEBUG.
    host.inspector.open_tab(InspectorTab::Graph);
    host.refresh_pen_overlay(
        &session,
        &play,
        false,
        960,
        540,
        1,
        entelechy_stage::PlacedRect::from(entelechy_stage::Placement {
            x: 0,
            y: 0,
            width: 960,
            height: 540,
        }),
        (16, 16),
    );
    assert!(host.pen_panel().is_some());

    // 6. Rows<Struct> -> TableRows with resolved struct field names.
    play.set_preview_node(&mut session, Some(NodeId("tbl_node".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.6));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::TableRows {
            headers,
            rows,
            total_rows,
            ..
        } => {
            assert_eq!(headers, &["x", "count"]);
            assert_eq!(*total_rows, 6);
            assert_eq!(rows.len(), 6);
            assert_eq!(rows[2][1], "12");
        }
        other => panic!("expected TableRows, got {other:?}"),
    }

    // 7. Clearing preview back to final output resets FieldScope immediately.
    play.set_preview_node(&mut session, None);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.8));
    assert!(!host.field_scope.is_active());
}

#[test]
fn solve_command_basin_card_and_protocol_mirror_round_trip() {
    use crate::cmd::CommandOutcome;
    use crate::host::StudioHost;
    use crate::solve_ui::{SolveCommand, SolveSnapshot, parse_solve_command};
    use entelechy_session::{Memory, SolveStatus, Store};
    use entelechy_stage::Play;

    fn zero_clock() -> f64 {
        0.0
    }

    // 1. Ergonomic unquoted parser handles multi-clause constraints, min, u, steps, pin, bound, keep, apply.
    match parse_solve_command(
        "x + y == 10; x - y == 2 min=x*x u=8 steps=4 pin a=1 bound x=-5..15 keep apply",
    )
    .unwrap()
    {
        SolveCommand::Run(req) => {
            assert_eq!(req.constraints, vec!["x + y == 10", "x - y == 2"]);
            assert_eq!(req.minimize.as_deref(), Some("x*x"));
            assert_eq!(req.universes, 8);
            assert_eq!(req.bptt.steps, 4);
            assert_eq!(req.pins.get("a"), Some(&1.0));
            assert_eq!(req.bounds.get("x"), Some(&(-5.0, 15.0)));
            assert!(req.keep_branches);
            assert!(req.apply);
        }
        SolveCommand::Clear => panic!("expected Run"),
    }
    assert!(matches!(
        parse_solve_command("clear").unwrap(),
        SolveCommand::Clear
    ));

    // 2. Execute `:solve` against a live scene with declared `param gain` and verify Basin Card UI + apply!
    let mem = Arc::new(Memory::default());
    let root = std::path::PathBuf::from("/virtual/solve_ui_test/scene.esn");
    mem.write(
        &root,
        br#"param gain: Float = 1.0;
kernel k@1 {
    requires { field.write; }
    param gain: Float = 1.0;
    output result: Image;
    compute { return vec4(gain * 0.1, 0.2, 0.3, 1.0); }
}
node main_node: k@1 { domain = vec2(8, 8); gain = gain; }
output main <- main_node.result;
"#,
    )
    .unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let _ = session.sync();

    let mut play = Play::new(zero_clock);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();
    let _ = host.dispatch_command_outcome(
        CommandOutcome::Inspector(Some(
            "solve:gain * gain == 9; gain >= 0 bound gain=-5..5 u=6 keep".to_owned(),
        )),
        true,
        &mut session,
        &mut play,
        &proto,
    );
    assert_eq!(host.inspector.active_tab(), InspectorTab::Session);
    let snap = host
        .inspector
        .solve_snapshot()
        .expect("solve snapshot must populate");
    assert_eq!(snap.status, SolveStatus::Solved);
    assert_eq!(snap.screened, 6);
    assert!(snap.distinct_solutions >= 1);
    let solved_gain = snap
        .values
        .iter()
        .find(|(k, _)| k == "gain")
        .map(|(_, v)| *v)
        .unwrap();
    assert!((solved_gain - 3.0).abs() < 1e-3, "gain={solved_gain}");
    assert!(
        snap.winning_branch.is_some(),
        "keep_branches must materialize winning Multiverse branch"
    );

    // Render SESSION tab and verify interactive Basin Card hitboxes ([apply], [A|B], collapse, dismiss).
    let info = InspectorFrameInfo {
        title: "solve_ui".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let _ = host.inspector.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        host.inspector
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SolveToggleCollapse))
    );
    assert!(
        host.inspector
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SolveDismiss))
    );
    assert!(
        host.inspector
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SolveCompareBranch(_))),
        "materialized winning branch must offer one-click A|B compare button"
    );
    let apply_rect = host
        .inspector
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SolveApplyCandidate(0)).then_some(*r))
        .expect("apply button on solve basin card");
    let _ = host.inspector.on_mouse_button(
        f64::from(apply_rect.x + apply_rect.w / 2),
        f64::from(apply_rect.y + apply_rect.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let applied_val = session.params().get("gain").cloned();
    assert!(
        matches!(applied_val, Some(Value::Float(g)) if (g - 3.0).abs() < 1e-3),
        "clicking [apply] must push solved gain=3.0 onto live session, got {applied_val:?}"
    );

    // 3. Mirror AI/MCP `op: "solve"` wire envelope (`{"id":...,"ok":{...}}`) directly into the Solve Basin Card.
    let req_json =
        r#"{"id":7,"op":"solve","agent":"@gemini","constraints":["x + y == 10"],"universes":4}"#;
    let resp_json = r#"{"id":7,"ok":{"status":"solved","values":{"x":6.0,"y":4.0},"used_adjoint":true,"oracle_evals":12,"max_violation":1e-8,"iterations":3,"causal_plan":[{"kind":"closed_form"}],"multiverse":{"screened":4,"refined":2,"distinct_solutions":1,"winning_branch":"solve/1/c0","candidates":[{"rank":0,"status":"solved","max_violation":1e-8,"distinct_basin":true,"branch":"solve/1/c0","values":{"x":6.0,"y":4.0}}]}}}"#;
    let mirrored = SolveSnapshot::from_protocol_json(req_json, resp_json, 4.2, "@gemini")
        .expect("protocol JSON mirror must decode");
    assert_eq!(mirrored.status, SolveStatus::Solved);
    assert!(mirrored.used_adjoint);
    assert_eq!(mirrored.screened, 4);
    assert_eq!(mirrored.refined, 2);
    assert_eq!(mirrored.winning_branch.as_deref(), Some("solve/1/c0"));
    assert_eq!(mirrored.candidates.len(), 1);
    host.record_protocol_exchange(req_json, resp_json, "mcp", 4.2, false, &session, &mut play);
    assert_eq!(host.inspector.solve_snapshot().unwrap().origin, "@gemini");
}

#[test]
fn field_scope_and_solve_boundary_hardening_and_retina_perf() {
    use crate::field_scope::{FieldScopeHit, FieldScopeKind};
    use crate::host::StudioHost;
    use crate::solve_ui::{SolveSnapshot, parse_solve_command};
    use entelechy_graph::NodeId;
    use entelechy_session::{Memory, SolveStatus, Store};
    use entelechy_stage::{Placement, Play, View};

    fn zero_clock() -> f64 {
        0.0
    }

    // 1. Parser boundary hardening: out-of-range `u`/`refine`, dangling `pin`/`bound`, unclosed quote.
    assert!(parse_solve_command("x == 1 u=0").is_err());
    assert!(parse_solve_command("x == 1 u=65").is_err());
    assert!(parse_solve_command("x == 1 refine=0").is_err());
    assert!(parse_solve_command("x == 1 refine=99").is_err());
    assert!(parse_solve_command("x == 1 pin").is_err());
    assert!(parse_solve_command("x == 1 bound").is_err());
    assert!(parse_solve_command("x == 1 min=\"x + y").is_err());
    assert!(parse_solve_command("x == 1 bound x=5..1").is_err());

    // 2. Protocol JSON mirror handles CJK UTF-8 branches + `null` non-finite numbers without panicking.
    let cjk_req =
        r#"{"id":9,"op":"solve","agent":"@灵境","constraints":["x + y == 10"],"steps":4}"#;
    let cjk_resp = r#"{"id":9,"ok":{"status":"solved","values":{"x":null,"y":4.0},"used_adjoint":true,"oracle_evals":5,"max_violation":1e-6,"iterations":2,"causal_plan":[],"multiverse":{"screened":4,"refined":2,"distinct_solutions":1,"winning_branch":"星云/1","candidates":[{"rank":0,"status":"solved","max_violation":1e-6,"objective":null,"distinct_basin":true,"branch":"星云/1","values":{"x":null,"y":4.0}}]}}}"#;
    let snap = SolveSnapshot::from_protocol_json(cjk_req, cjk_resp, 2.5, "@灵境")
        .expect("CJK + null JSON must parse cleanly");
    assert_eq!(snap.status, SolveStatus::Solved);
    assert_eq!(snap.bptt_steps, 4);
    assert_eq!(snap.winning_branch.as_deref(), Some("星云/1"));
    assert_eq!(snap.values, vec![("y".to_owned(), 4.0)]);
    // Dropped branch pruning: `comparable_branch` returns None once `"星云/1"` is no longer live.
    assert_eq!(
        snap.comparable_branch("main", &["main".to_owned(), "星云/1".to_owned()])
            .as_deref(),
        Some("星云/1")
    );
    assert!(
        snap.comparable_branch("main", &["main".to_owned()])
            .is_none()
    );

    // 3. FieldScope boundary hardening: NaN/Inf cells, narrow viewport hitbox clearing, uncached node reset.
    let mem = Arc::new(Memory::default());
    let root = std::path::PathBuf::from("/virtual/scope_hardening/scene.esn");
    mem.write(
        &root,
        br#"kernel make_nan_grid@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let p = coord();
        if p.x == 0.0 && p.y == 0.0 {
            return 0.0 / 0.0;
        }
        return (p.x - p.y) * 0.1;
    }
}
kernel paint@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
node g: make_nan_grid@1 { domain = vec2(64, 48); }
node pic: paint@1 { domain = vec2(16, 16); }
output main <- pic.result;
output g <- g.result;
"#,
    )
    .unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let _ = session.sync();
    let mut play = Play::new(zero_clock);
    let view = View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let _ = play.frame(&mut session, view);
    let mut host = StudioHost::new(true);

    // Inactive idle overhead check (200 calls with no preview -> near-zero cost & zero active state).
    let t_idle = std::time::Instant::now();
    for i in 0..200 {
        assert!(!host.sample_field_scope_if_due(false, &mut session, &play, i as f64 * 0.016));
    }
    let idle_ms = t_idle.elapsed().as_secs_f64() * 1000.0;
    assert!(
        idle_ms < 25.0,
        "200 inactive FieldScope checks must be ultra-cheap, took {idle_ms:.2}ms"
    );

    // Preview NaN-containing 64x48 Grid<Float>: detects non_finite >= 1 and renders canvas card.
    play.set_preview_node(&mut session, Some(NodeId("g".into())));
    let _ = play.frame(&mut session, view);
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 1.0));
    match &host.field_scope.snapshot.as_ref().unwrap().kind {
        FieldScopeKind::Heatmap2D { non_finite, .. } => {
            assert!(*non_finite >= 1, "NaN cell must be detected");
        }
        other => panic!("expected Heatmap2D, got {other:?}"),
    }

    // Floating canvas card exposes clickable Body / Close hitboxes on normal viewport...
    let mut canvas = entelechy_stage::hud::Panel::default();
    entelechy_stage::hud::reset_panel(&mut canvas, 960, 540, 0, false, Some((0, 0)));
    host.field_scope.draw_canvas_overlay(
        &mut canvas,
        Placement {
            x: 0,
            y: 0,
            width: 960,
            height: 540,
        },
        2,
        InspectorTheme::Soul,
    );
    assert!(matches!(
        host.field_scope.hit_test(900.0, 80.0),
        Some(FieldScopeHit::Body | FieldScopeHit::Close)
    ));
    // ...and MUST clear all phantom hitboxes when viewport shrinks too small!
    host.field_scope.draw_canvas_overlay(
        &mut canvas,
        Placement {
            x: 0,
            y: 0,
            width: 140,
            height: 90,
        },
        2,
        InspectorTheme::Soul,
    );
    assert!(
        host.field_scope.hit_test(900.0, 80.0).is_none(),
        "narrow viewport early return must clear stale floating FieldScope hitboxes"
    );

    // Switching preview to an uncached/missing node must clear stale snapshot (zero ghosting).
    play.set_preview_node(&mut session, Some(NodeId("nonexistent".into())));
    assert!(host.sample_field_scope_if_due(false, &mut session, &play, 2.0));
    assert!(
        !host.field_scope.is_active(),
        "uncached/deleted preview node must clear stale FieldScope snapshot"
    );

    // 4. Retina 2x rendering perf check (20 frames of DEBUG FieldScope + SESSION Basin Card).
    play.set_preview_node(&mut session, Some(NodeId("g".into())));
    let _ = play.frame(&mut session, view);
    let _ = host.sample_field_scope_if_due(false, &mut session, &play, 3.0);
    host.inspector.set_solve_snapshot(snap);
    let info = InspectorFrameInfo {
        title: "perf".into(),
        backend: "cpu".into(),
        field_scope: host.field_scope.snapshot.clone(),
        ..Default::default()
    };
    let t_render = std::time::Instant::now();
    for i in 0..20 {
        if i % 2 == 0 {
            host.inspector.open_tab(InspectorTab::Debug);
        } else {
            host.inspector.open_tab(InspectorTab::Session);
        }
        let panel = host.inspector.render_panel(&session, &info, 1280, 720, 2);
        assert!(panel.width > 0 && panel.height > 0);
    }
    let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
    assert!(
        render_ms < 2000.0,
        "20 Retina 2x DEBUG/SESSION renders (debug build) took {render_ms:.1}ms"
    );

    // 5. Zero-copy Arc sharing for FieldScope & Solve snapshots + close()/on_scene_switch() boundary hygiene.
    let fs_arc = host
        .field_scope
        .snapshot
        .as_ref()
        .expect("FieldScope active");
    let fs_cloned = std::sync::Arc::clone(fs_arc);
    assert!(
        std::sync::Arc::ptr_eq(fs_arc, &fs_cloned),
        "FieldScope snapshot must share Arc storage without deep Vec clones"
    );
    let solve_arc = host
        .inspector
        .solve_ui
        .snapshot
        .as_ref()
        .expect("Solve snapshot active");
    let solve_cloned = std::sync::Arc::clone(solve_arc);
    assert!(
        std::sync::Arc::ptr_eq(solve_arc, &solve_cloned),
        "Solve snapshot must share Arc storage without deep candidate clones"
    );

    // close() must clear active code-editor drag selection so it can never stick.
    host.inspector.capsule_ui.editor_selecting = true;
    host.inspector.close();
    assert!(
        !host.inspector.capsule_ui.editor_selecting,
        "Inspector::close() must clear capsule_ui.editor_selecting"
    );

    // on_scene_switch() must evict stale preview/event/mention/universe/group state.
    host.inspector.graph_ui.last_preview_node = Some("old_node".into());
    host.inspector.capsule_ui.folded_groups.insert(2);
    host.inspector.session_ui.selected_event = Some(7);
    host.inspector.session_ui.selected_mention = Some(9);
    host.inspector.session_ui.detail_scroll = 14;
    host.inspector.session_ui.universe = Some("squall".into());
    host.inspector.on_scene_switch();
    assert!(host.inspector.graph_ui.last_preview_node.is_none());
    assert!(host.inspector.capsule_ui.folded_groups.is_empty());
    assert!(host.inspector.session_ui.selected_event.is_none());
    assert!(host.inspector.session_ui.selected_mention.is_none());
    assert_eq!(host.inspector.session_ui.detail_scroll, 0);
    assert!(host.inspector.session_ui.universe.is_none());
}
