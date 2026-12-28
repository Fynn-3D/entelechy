//! Unit and integration tests for [StudioHost].

use super::*;

#[test]
fn pending_inspector_dirty_rows_merge_instead_of_clobbering_un_uploaded_updates() {
    let mut host = StudioHost::new(true);
    // 1. Pending full repaint (`dirty_rows = None`, `overlay_rev != uploaded_rev`)
    //    must stay `None` even if a partial animation tick arrives before upload.
    host.inspector_overlay_rev = 1;
    host.inspector_dirty_rows = None;
    host.record_inspector_partial_dirty((40, 200));
    assert_eq!(host.inspector_dirty_rows, None);

    // 2. Once uploaded, a canvas+footer hover band sets `Some((40, 540))`.
    host.mark_inspector_uploaded();
    host.record_inspector_partial_dirty((40, 540));
    assert_eq!(host.inspector_dirty_rows, Some((40, 540)));

    // 3. If a narrower animation tick arrives before upload, the union keeps
    //    the footer rows `(40, 540)` intact instead of clobbering to `(40, 200)`.
    host.record_inspector_partial_dirty((40, 200));
    assert_eq!(host.inspector_dirty_rows, Some((40, 540)));

    // 4. After upload completes, the next pure animation tick resets tightly to `(40, 200)`.
    host.mark_inspector_uploaded();
    host.record_inspector_partial_dirty((40, 200));
    assert_eq!(host.inspector_dirty_rows, Some((40, 200)));
}

#[test]
fn maximized_studio_throttles_occluded_3d_view_except_on_debug_and_replays() {
    let mut host = StudioHost::new(true);
    let raw = View {
        window: [1920.0, 1080.0],
        scale: 1.0,
        rate: 48_000.0,
        queued: 4000,
    };
    host.inspector.open_tab(InspectorTab::Graph);
    host.inspector.set_maximized(true);

    // Maximized GRAPH: 100% occluded -> compact 160x90 keeps audio alive with minimal GPU work.
    let v_graph = host.effective_scene_view(raw, false, false);
    assert_eq!(v_graph.window, [160.0, 90.0]);

    // Maximized CAPSULE: also 100% occluded -> compact 160x90.
    host.inspector.open_tab(InspectorTab::Capsule);
    let v_cap = host.effective_scene_view(raw, false, false);
    assert_eq!(v_cap.window, [160.0, 90.0]);

    // Maximized DEBUG: keeps full resolution so GPU timings remain truthful.
    host.inspector.open_tab(InspectorTab::Debug);
    let v_dbg = host.effective_scene_view(raw, false, false);
    assert_eq!(v_dbg.window, [1920.0, 1080.0]);

    // Replays always keep full requested resolution.
    host.inspector.open_tab(InspectorTab::Graph);
    let v_rep = host.effective_scene_view(raw, false, true);
    assert_eq!(v_rep.window, [1920.0, 1080.0]);
}

#[test]
fn studio_host_layout_round_trips_across_session_recreation() {
    let mut src = StudioHost::new(true);
    src.inspector.set_graph_mode(GraphLayoutMode::Ring);
    src.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    src.inspector.open_tab(InspectorTab::Capsule);
    src.inspector.set_dock(InspectorDock::Right);
    src.inspector.set_dock_blend(DockBlend::Split);
    src.inspector.set_theme(InspectorTheme::Blender);
    src.inspector.set_maximized(true);
    src.inspector.toggle_capsule_tree();
    let state = src.export_layout_state();

    let mut dst = StudioHost::new(false);
    dst.inspector.import_layout_state(&state);
    assert!(dst.inspector.is_open());
    assert!(dst.inspector.is_maximized());
    assert_eq!(dst.inspector.dock(), InspectorDock::Right);
    assert_eq!(dst.inspector.dock_blend(), DockBlend::Split);
    assert_eq!(dst.inspector.theme(), InspectorTheme::Blender);
    assert_eq!(dst.inspector.active_tab(), InspectorTab::Capsule);
    assert_eq!(dst.inspector.graph_mode(), GraphLayoutMode::Ring);
    assert_eq!(dst.inspector.graph_pane_mode(), GraphPaneMode::Kernel);
    assert!(state.contains("mounted=1"));
    assert!(state.contains("dock_blend=split"));
    assert!(state.contains("capsule_tree_collapsed=1"));
    assert!(state.contains("graph_mode=ring"));
}

#[test]
fn overlay_dock_blend_hotkey_and_fullscreen_commands_route_uniformly() {
    use crate::dispatch::StudioEffect;
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
        .expect("write root scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();

    // Default docked Studio uses Overlay blend so Player stays 100% full-viewport.
    host.inspector.open_tab(InspectorTab::Graph);
    assert_eq!(host.inspector.dock_blend(), DockBlend::Overlay);
    assert_eq!(
        host.scene_viewport(false, 1920, 1080, 1),
        Placement {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }
    );

    // Ctrl+Shift+\ toggles Overlay -> Split -> Overlay.
    let res_split = host.handle_key_ext(
        "\\",
        None,
        true,
        false,
        true,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        res_split,
        StudioKeyResult::Consumed {
            release_pointer: true
        }
    ));
    assert_eq!(host.inspector.dock_blend(), DockBlend::Split);
    assert!(host.scene_viewport(false, 1920, 1080, 1).height < 1080);

    // `:dock overlay` switches cleanly back to integrated full-viewport overlay.
    let outcome = host.submit_console_command(":dock overlay", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(outcome, true, &mut session, &mut play, &proto);
    assert_eq!(host.inspector.dock_blend(), DockBlend::Overlay);
    assert_eq!(
        host.scene_viewport(false, 1920, 1080, 1),
        Placement {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }
    );

    // `:fullscreen`, `:fullscreen on`, `:fullscreen off` emit SetFullscreen effects.
    let out_toggle = host.submit_console_command(":fullscreen", &mut session, &mut play);
    assert_eq!(
        host.dispatch_command_outcome(out_toggle, true, &mut session, &mut play, &proto),
        StudioEffect::SetFullscreen {
            fullscreen: None,
            from_console: true,
        }
    );
    let out_on = host.submit_console_command(":fullscreen on", &mut session, &mut play);
    assert_eq!(
        host.dispatch_command_outcome(out_on, true, &mut session, &mut play, &proto),
        StudioEffect::SetFullscreen {
            fullscreen: Some(true),
            from_console: true,
        }
    );
    let out_off = host.submit_console_command(":fs off", &mut session, &mut play);
    assert_eq!(
        host.dispatch_command_outcome(out_off, true, &mut session, &mut play, &proto),
        StudioEffect::SetFullscreen {
            fullscreen: Some(false),
            from_console: true,
        }
    );

    // `:opacity 55` and `:opacity` (reset to 20% default) adjust Studio translucency live.
    let out_op = host.submit_console_command(":opacity 55", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(out_op, true, &mut session, &mut play, &proto);
    assert!((host.inspector.glass_opacity() - 0.55).abs() < 0.01);
    let out_reset = host.submit_console_command(":opacity", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(out_reset, true, &mut session, &mut play, &proto);
    assert!((host.inspector.glass_opacity() - 0.20).abs() < 0.005);
}

#[test]
fn pointer_capture_isolates_studio_drags_and_never_swallows_scene_releases() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
        .expect("write root scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();
    host.inspector.open_tab(InspectorTab::Graph);
    host.inspector.set_dock(InspectorDock::Bottom);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );

    // 1. Drag started on Studio bottom dock (y = 600 inside drawer) moved far
    //    outside into the live scene (y = 40) must NEVER leak pointer/wheel/button
    //    or orphan mouse-up into the scene.
    let _ = host.handle_pointer(400.0, 600.0, false, &mut session, &mut play);
    let down_studio = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.1,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(matches!(down_studio, StudioButtonResult::Inspector(_)));
    assert!(host.has_studio_pointer_capture());
    assert!(!host.has_scene_pointer_capture());

    let move_outside = host.handle_pointer(400.0, 40.0, false, &mut session, &mut play);
    assert_ne!(
        move_outside,
        Some(InspectorAction::PassThrough),
        "dragging a Studio control outside bounds must never leak pointer moves into scene"
    );
    let wheel_outside = host.handle_wheel(1.0, false, &mut session, &play);
    assert_eq!(wheel_outside, Some(InspectorAction::Consumed));
    let secondary_outside = host.handle_button(
        1,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.15,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        secondary_outside,
        StudioButtonResult::Inspector(_)
    ));
    let _ = host.handle_button(
        1,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.16,
        &proto,
        &mut session,
        &mut play,
    );
    let up_outside = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.2,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(
        matches!(up_outside, StudioButtonResult::Inspector(_)),
        "releasing a Studio drag outside bounds must never leak an orphan release to scene"
    );
    assert!(!host.has_any_pointer_capture());

    // 2. Drag started in the live scene (y = 80 outside drawer) crossed into
    //    Studio (y = 600) and released inside Studio must keep pointer motion
    //    and deliver the matching release cleanly to the scene (zero stuck drags).
    let _ = host.handle_pointer(400.0, 80.0, false, &mut session, &mut play);
    let down_scene = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.3,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(down_scene, StudioButtonResult::PassThrough);
    assert!(host.has_scene_pointer_capture());

    let move_into_studio = host.handle_pointer(400.0, 600.0, false, &mut session, &mut play);
    assert_eq!(
        move_into_studio,
        Some(InspectorAction::PassThrough),
        "scene drag crossing over Studio must stay smooth with the scene"
    );
    let up_in_studio = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.4,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(
        up_in_studio,
        StudioButtonResult::PassThrough,
        "scene button released inside Studio must pass through so scene button never sticks"
    );
    assert!(!host.has_any_pointer_capture());
}

#[test]
fn unified_host_routes_multiverse_hotkeys_stage_compose_and_protocol_effects() {
    use crate::dispatch::StudioEffect;
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
        .expect("write root scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let _ = session
        .universe_fork("alt", None, None, None, false)
        .expect("fork universe");
    let _ = session
        .universe_stage(entelechy_session::StageConfig {
            enabled: Some(true),
            branches: Some(vec!["main".into(), "alt".into()]),
            ..Default::default()
        })
        .expect("enable stage");

    let mut play = Play::new(|| 0.0);
    play.set_stage_card(Some(empty_stage_card("studio", None, false)));
    let mut host = StudioHost::new(true);
    host.inspector.open_tab(InspectorTab::Graph);

    let view = View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let stage_frame = host.evaluate_stage_frame(
        &mut session,
        &mut play,
        view,
        640,
        360,
        1,
        1.0,
        false,
        ProtocolStatus::default(),
        "cpu",
    );
    assert_eq!(stage_frame.tiles.len(), 2);
    assert!(host.stage.overlay_panel().is_some());
    assert_eq!(host.stage.cells().len(), 2);

    // Ctrl+2 switches stage focus through unified handle_key_ext.
    let key_res = host.handle_key_ext(
        "2",
        Some("2"),
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        key_res,
        StudioKeyResult::StageChanged { stop_audio: true }
    ));
    assert_eq!(session.stage_focused_index(), 1);

    // F3 toggles background live/frozen mode uniformly.
    let bg_before = session.stage_background();
    let f3_res = host.handle_key_ext(
        "F3",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        f3_res,
        StudioKeyResult::StageChanged { stop_audio: false }
    ));
    assert_ne!(session.stage_background(), bg_before);

    // Protocol mirror clears empty-stage card and records timeline event.
    host.record_protocol_exchange(
        r#"{"id":1,"op":"compose","text":"..."}"#,
        r#"{"id":1,"ok":{"written":true}}"#,
        "mcp",
        1.2,
        false,
        &session,
        &mut play,
    );
    assert!(play.panel().is_none());

    // CopyText effect returns clean platform boundary instead of OS call.
    let proto = ProtocolStatus::default();
    let eff = host.dispatch_inspector_action(
        InspectorAction::CopyText("hello".into()),
        &mut session,
        &mut play,
        &proto,
    );
    assert_eq!(
        eff,
        Some(StudioEffect::CopyText {
            text: "hello".into(),
            toast: "copied to clipboard".into(),
        })
    );
}

#[test]
fn studio_host_overlay_stays_stable_when_graph_canvas_folded_and_across_scene_switch() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);
    host.inspector.open_tab(InspectorTab::Graph);

    // 1. Render expanded GRAPH tab so the L1 graph cache is populated.
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        1.0,
    );
    host.mark_inspector_uploaded();
    assert!(host.inspector.wants_graph_animation());
    assert!(host.wants_graph_keys(false));

    // 2. Collapse Graph Canvas and render the soloed Params pane.
    host.inspector.toggle_graph_canvas_solo();
    assert!(!host.inspector.wants_graph_animation());
    assert!(!host.wants_graph_keys(false));
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        1.1,
    );
    host.mark_inspector_uploaded();
    let clean_panel = host
        .inspector_ref(false)
        .expect("folded inspector panel")
        .panel
        .clone();

    // 3. Advancing host timestamps across many ticks must NEVER overwrite the
    //    Params pane interior (only the thin docked/collapsed seams breathe softly).
    let stride = clean_panel.width as usize;
    for step in 1..=12 {
        let t = 1.1 + f64::from(step) * 0.05;
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            t,
        );
        let cur = &host.inspector_ref(false).unwrap().panel;
        for y in 24..(clean_panel.height as usize).saturating_sub(24) {
            let row = y * stride;
            assert_eq!(
                cur.pixels[row + 24..row + stride - 24],
                clean_panel.pixels[row + 24..row + stride - 24],
                "collapsed graph canvas must never bleed into Params interior at row {y}"
            );
        }
    }

    // 4. Switching scenes/capsules preserves folded state and never re-enables ghost animation.
    host.on_scene_switch();
    assert!(host.inspector.is_graph_canvas_solo());
    assert!(!host.inspector.wants_graph_animation());
}

#[test]
fn blender_style_backdrop_pan_zoom_commands_reset_glide_and_standalone_guard() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);
    host.inspector.open_tab(InspectorTab::Graph);
    play.landed_rect(
        Some(PlacedRect {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        }),
        (640, 360),
    );
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );
    assert!(host.backdrop_transform(false).is_identity());
    assert_eq!(host.backdrop_zoom_pct(false), None);

    // 1. `Alt+Middle-Drag` works straight through the open Studio panel without leaking.
    host.set_modifiers(false, false, true, false);
    let _ = host.handle_pointer(400.0, 520.0, false, &mut session, &mut play);
    let down = host.handle_button(
        2,
        true,
        false,
        1280,
        720,
        1,
        (640, 360),
        0.1,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(
        down,
        StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
    );
    assert_eq!(host.cursor(), InspectorCursor::Grabbing);
    let mv = host.handle_pointer(520.0, 460.0, false, &mut session, &mut play);
    assert_eq!(mv, Some(InspectorAction::BackdropChanged));
    let up = host.handle_button(
        2,
        false,
        false,
        1280,
        720,
        1,
        (640, 360),
        0.2,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(
        up,
        StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
    );
    let panned = host.backdrop_transform(false);
    assert!((panned.pan_x - 120.0).abs() < 0.5 && (panned.pan_y + 60.0).abs() < 0.5);
    assert_eq!(host.backdrop_zoom_pct(false), Some(100));

    // 2. `Alt+Wheel` performs cursor-anchored zoom even while hovering Graph canvas.
    let wh = host.handle_wheel(1.0, false, &mut session, &play);
    assert_eq!(wh, Some(InspectorAction::BackdropChanged));
    assert!(host.backdrop_transform(false).zoom > 1.10);

    // 3. Standalone (`suppressed = true`) always returns IDENTITY & hides badge.
    assert!(host.backdrop_transform(true).is_identity());
    assert_eq!(host.backdrop_zoom_pct(true), None);

    // 4. `Alt+Home` glides smoothly back to 100% Fit and settles to 0% idle CPU.
    let reset_key = host.handle_key_ext(
        "Home",
        None,
        true,
        false,
        false,
        false,
        true,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(reset_key, StudioKeyResult::Consumed { .. }));
    for _ in 0..160 {
        if !host.tick_backdrop(false) {
            break;
        }
    }
    assert!(!host.is_backdrop_gliding());
    assert!(host.backdrop_transform(false).is_identity());

    // 5. `:backdrop 250%` command glides cleanly to 2.5x zoom; scene switch resets cleanly.
    let out = host.submit_console_command("backdrop 250%", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(out, true, &mut session, &mut play, &proto);
    for _ in 0..160 {
        if !host.tick_backdrop(false) {
            break;
        }
    }
    assert!((host.backdrop_transform(false).zoom - 2.5).abs() < 0.01);

    // 6. Maximized Studio blocks hidden Backdrop mutation; extreme pan stays softly clamped.
    host.inspector.toggle_maximize();
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.3,
    );
    let z_before_max = host.backdrop_transform(false).zoom;
    let _ = host.handle_wheel(1.0, false, &mut session, &play);
    assert!(
        (host.backdrop_transform(false).zoom - z_before_max).abs() < 1e-4,
        "maximized Studio must not secretly zoom occluded Backdrop"
    );
    host.inspector.toggle_maximize();
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.4,
    );
    host.set_backdrop_transform(BackdropTransform {
        pan_x: 9999.0,
        pan_y: -9999.0,
        zoom: 1.0,
    });
    assert!(
        host.backdrop_transform(false).pan_x < 1280.0,
        "extreme Backdrop pan must clamp softly inside viewport"
    );

    host.on_scene_switch();
    assert!(host.backdrop_transform(false).is_identity());
}

#[test]
fn pixel_probe_and_debug_frame_wave_end_to_end() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let src = "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(64, 64);
    compute { return vec4(0.25, 0.5, 0.75, 1.0); }
}
output result <- paint.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 1.0);
    let report = session
        .evaluate(&play.context(View {
            window: [320.0, 180.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        }))
        .expect("evaluate demo");
    play.landed_rect(
        Some(PlacedRect {
            x: 0.0,
            y: 0.0,
            width: 320.0,
            height: 180.0,
        }),
        (64, 64),
    );
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    // 1. Probe off => strictly zero sampling work.
    assert!(!host.sample_probe_if_due(false, &mut session, &play, report.output, 1.0));
    assert!(host.probe.sample.is_none());

    // 2. `Alt+I` arms Probe, samples live pixel, and renders canvas micro-loupe overlay.
    let key = host.handle_key_ext(
        "i",
        None,
        true,
        false,
        false,
        false,
        true,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(key, StudioKeyResult::Consumed { .. }));
    assert!(host.probe.active);
    host.cursor_pos = (160.0, 90.0);
    assert!(host.sample_probe_if_due(false, &mut session, &play, report.output, 1.1));
    let s1 = host.probe.sample.as_ref().expect("sampled pixel");
    assert_eq!((s1.px, s1.py), (32, 32));
    assert!((s1.rgba[0] - 0.25).abs() < 1e-4);
    assert!((s1.rgba[1] - 0.50).abs() < 1e-4);
    assert!((s1.rgba[2] - 0.75).abs() < 1e-4);
    // Repeated call on identical handle + pixel is deduplicated cleanly.
    assert!(!host.sample_probe_if_due(false, &mut session, &play, report.output, 1.2));

    // 3. Plain Left-click on bare canvas pins pixel; Escape unpins first, then disarms.
    host.set_modifiers(false, false, false, false);
    let pin = host.handle_button(
        0,
        true,
        false,
        320,
        180,
        1,
        (64, 64),
        1.2,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(
        pin,
        StudioButtonResult::Inspector(InspectorAction::Consumed)
    );
    assert_eq!(host.probe.locked, Some((32, 32)));
    let _ = host.handle_button(
        0,
        false,
        false,
        320,
        180,
        1,
        (64, 64),
        1.2,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.probe.active && host.probe.locked.is_none());

    // 4. DEBUG tab renders FrameWave oscilloscope + Pixel Probe card cleanly.
    for i in 1..=20 {
        host.record_frame_ms(4.0 + i as f32 * 0.5, 1.0 + i as f64 * 0.016);
    }
    host.inspector.open_tab(InspectorTab::Debug);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto,
        "cpu",
        false,
        1280,
        720,
        1,
        1.5,
    );
    assert!(host.inspector_ref(false).is_some());
    host.refresh_pen_overlay(
        &session,
        &play,
        false,
        1280,
        720,
        1,
        play.placed_rect(),
        (64, 64),
    );
    assert!(host.pen_panel().is_some());

    host.on_scene_switch();
    assert!(!host.probe.active && host.probe.sample.is_none());
}

#[test]
fn multiverse_ab_compare_curtain_commands_drag_swap_and_eval() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let src = "\
param tint: Float = 0.2;
node paint: kernel {
    requires { field.write; }
    param tint: Float = tint;
    output result: Image;
    domain = vec2(32, 32);
    compute { return vec4(tint, 0.3, 0.8, 1.0); }
}
output result <- paint.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.5);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    // Fork a second universe with different param override.
    let fork_out = host.submit_console_command("fork warm tint=0.9", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
    // Disable grid stage so A/B wipe runs on single viewport.
    let _ = session.universe_stage(entelechy_session::StageConfig {
        enabled: Some(false),
        ..Default::default()
    });

    let cmp_out = host.submit_console_command("compare warm", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(cmp_out, true, &mut session, &mut play, &proto);
    assert_eq!(host.compare.branches(), Some(("main", "warm")));

    // Evaluate both branches synchronously via `evaluate_compare_pair`.
    let ctx = play.context(View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    });
    let pair = session
        .evaluate_compare_pair("main", "warm", &ctx, &ctx, 640, 360, 1.0, false)
        .expect("compare pair eval");
    let px_a = session
        .read_pixel(pair.left.picture.expect("left pic"), 16, 16)
        .expect("read left");
    let px_b = session
        .read_pixel(pair.right.picture.expect("right pic"), 16, 16)
        .expect("read right");
    assert!((px_a[0] - 0.2).abs() < 1e-3);
    assert!((px_b[0] - 0.9).abs() < 1e-3);

    // Render curtain overlay and drag divider from 50% to 70%.
    host.refresh_pen_overlay(
        &session,
        &play,
        false,
        1000,
        500,
        1,
        PlacedRect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 500.0,
        },
        (32, 32),
    );
    assert!(host.pen_panel().is_some());
    host.cursor_pos = (500.0, 250.0);
    let _ = host.handle_button(
        0,
        true,
        false,
        1000,
        500,
        1,
        (32, 32),
        1.0,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(host.compare.dragging);
    let _ = host.handle_pointer(700.0, 250.0, false, &mut session, &mut play);
    assert!((host.compare.split - 0.70).abs() < 0.02);
    let _ = host.handle_button(
        0,
        false,
        false,
        1000,
        500,
        1,
        (32, 32),
        1.1,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(!host.compare.dragging);

    // `:compare swap` swaps branches; Escape closes curtain cleanly.
    let swap_out = host.submit_console_command("compare swap", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(swap_out, true, &mut session, &mut play, &proto);
    assert_eq!(host.compare.branches(), Some(("warm", "main")));

    let esc = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(esc, StudioKeyResult::Consumed { .. }));
    assert!(!host.compare.is_active());
}

#[test]
fn graph_prove_egraph_opt_and_grad_badges_end_to_end() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let src = "\
node safe_k: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let x = 0.25 + 0.0;
        let y = x * 1.0 + 0.5;
        return vec4(clamp(y, 0.0, 1.0), 0.2, 0.4, 1.0);
    }
}
output result <- safe_k.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    // `:prove` proves all compute nodes in the graph and lights up emerald proof badges.
    let out = host.submit_console_command("prove", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(out, true, &mut session, &mut play, &proto);
    assert_eq!(
        host.inspector.proof_badge("safe_k"),
        crate::graph_canvas::ProofBadge::Proved
    );

    // Render Flow mode + Kernel pane with Proof-Carrying Certificate card.
    host.inspector.set_graph_mode(GraphLayoutMode::Flow);
    host.inspector.select_graph_node(Some("safe_k"));
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.2,
    );
    assert!(host.inspector_ref(false).is_some());

    // `:opt safe_k` runs E-Graph equivalence optimization and preserves proof status.
    let opt_out = host.submit_console_command("opt safe_k", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(opt_out, true, &mut session, &mut play, &proto);
    assert_eq!(
        host.inspector.proof_badge("safe_k"),
        crate::graph_canvas::ProofBadge::Proved
    );

    // Scene switch clears proof cache and badges cleanly.
    host.on_scene_switch();
    assert_eq!(
        host.inspector.proof_badge("safe_k"),
        crate::graph_canvas::ProofBadge::Unchecked
    );
}

#[test]
fn capsule_live_code_editor_diff_diagnostic_and_atomic_hotswap() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let initial_src = "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.2, 0.4, 0.6, 1.0); }
}
output result <- paint.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), initial_src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    host.inspector.open_tab(InspectorTab::Capsule);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    assert!(host.inspector.wants_keyboard());

    // 1. Insert broken syntax -> `Ctrl+S` refuses safely while keeping live world intact.
    let _ = host.handle_key_ext(
        "a",
        Some("BROKEN_SYNTAX "),
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let bad_save = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        bad_save,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
    ));
    // Live world must still evaluate cleanly!
    let rep1 = session
        .evaluate(&play.context(View {
            window: [64.0, 64.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        }))
        .expect("live world stays alive after refused edit");
    let px1 = session.read_pixel(rep1.output, 2, 2).expect("px1");
    assert!((px1[0] - 0.2).abs() < 1e-3);

    // 2. Undo broken edit, replace scene text cleanly with 0.85 red, and `Ctrl+S` hot-swaps!
    let _ = host.handle_key_ext(
        "z",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    host.inspector.replace_capsule_editor_text(
        "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.85, 0.4, 0.6, 1.0); }
}
output result <- paint.result;
",
    );
    let ok_save = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        ok_save,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    let rep2 = session
        .evaluate(&play.context(View {
            window: [64.0, 64.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        }))
        .expect("evaluate hot-swapped scene");
    let px2 = session.read_pixel(rep2.output, 2, 2).expect("px2");
    assert!((px2[0] - 0.85).abs() < 1e-3);

    // Render editor panel cleanly and exit via Escape.
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto,
        "cpu",
        false,
        1280,
        720,
        1,
        0.2,
    );
    assert!(host.inspector_ref(false).is_some());
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.wants_keyboard());
}

#[test]
fn session_multiverse_director_ribbon_renders_and_toggles_ab_compare() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let src = "\
param gain: Float = 0.25;
node paint: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(gain, 0.3, 0.7, 1.0); }
}
output result <- paint.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    let fork_out = host.submit_console_command("fork cool gain=0.8", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
    let _ = session.universe_stage(entelechy_session::StageConfig {
        enabled: Some(false),
        ..Default::default()
    });

    host.inspector.open_tab(InspectorTab::Session);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.1,
    );
    assert!(host.inspector_ref(false).is_some());

    // Trigger A/B compare and re-render SESSION ribbon with `[A|B on]` + `[swap]`.
    let cmp = host.submit_console_command("compare cool", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(cmp, true, &mut session, &mut play, &proto);
    assert_eq!(host.compare.branches(), Some(("main", "cool")));
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto,
        "cpu",
        false,
        1280,
        720,
        1,
        0.2,
    );
    assert!(host.inspector_ref(false).is_some());
}

#[test]
fn boundary_audit_proof_stale_eviction_double_esc_grid_compare_and_probe_pen_mutex() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::sync::Arc;

    let src = "\
param gain: Float = 0.25;
node paint: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(clamp(gain, 0.0, 1.0), 0.3, 0.7, 1.0); }
}
output result <- paint.result;
";
    let store = Arc::new(Memory::default());
    store
        .write(Path::new("scene.esn"), src.as_bytes())
        .expect("write scene");
    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
    let _ = session.sync_settled();
    let mut play = Play::new(|| 0.0);
    let proto = ProtocolStatus::default();
    let mut host = StudioHost::new(true);

    // 1. Mutual exclusion between Pixel Probe (`Alt+I`) and Atom Pen (`F4`).
    let _ = host.handle_key_ext(
        "i",
        None,
        true,
        false,
        false,
        false,
        true,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.probe.active && !play.pen_active());
    let _ = host.handle_key_ext(
        "F4",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(play.pen_active() && !host.probe.active);
    let _ = host.handle_key_ext(
        "i",
        None,
        true,
        false,
        false,
        false,
        true,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.probe.active && !play.pen_active());
    host.probe.set_active(false);

    // 2. `:compare` auto-exits active Multiverse Grid (`stage_is_active()`).
    let fork_out = host.submit_console_command("fork b gain=0.8", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
    assert!(session.stage_is_active());
    let cmp_out = host.submit_console_command("compare b", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(cmp_out, true, &mut session, &mut play, &proto);
    assert!(!session.stage_is_active());
    assert_eq!(host.compare.branches(), Some(("main", "b")));

    // Pressing `F2` back to Multiverse Grid closes compare cleanly.
    let _ = host.handle_key_ext(
        "F2",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(session.stage_is_active());
    assert!(!host.compare.is_active());
    let _ = session.universe_stage(entelechy_session::StageConfig {
        enabled: Some(false),
        ..Default::default()
    });

    // 3. Stale `ProofBadge` auto-evicts when a Kernel hot-swaps to a new generation.
    let prove_out = host.submit_console_command("prove", &mut session, &mut play);
    let _ = host.dispatch_command_outcome(prove_out, true, &mut session, &mut play, &proto);
    assert_eq!(
        host.inspector.proof_badge("paint"),
        crate::graph_canvas::ProofBadge::Proved
    );
    let updated = src.replace("0.7", "0.9");
    session
        .apply_scene_text(&updated)
        .expect("hot-swap scene with modified kernel");
    host.inspector.open_tab(InspectorTab::Graph);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.3,
    );
    assert_eq!(
        host.inspector.proof_badge("paint"),
        crate::graph_canvas::ProofBadge::Unchecked
    );

    // 4. Dirty CAPSULE live editor requires double-Escape before discarding unsaved edits.
    host.inspector.open_tab(InspectorTab::Capsule);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto,
        "cpu",
        false,
        1280,
        720,
        1,
        0.4,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    let _ = host.handle_key_ext(
        "a",
        Some("// draft\n"),
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    // First Escape warns and preserves draft.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.wants_keyboard());
    // Second Escape discards cleanly.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.wants_keyboard());
}

#[cfg(feature = "documents")]
#[test]
fn code_editor_soul_loop_ime_search_scroll_multi_file_batch_and_external_sync() {
    use entelechy_session::{Memory, Store};
    let root = std::path::PathBuf::from("/virtual/code_editor_test/scene.esn");
    let shade_path = std::path::PathBuf::from("/virtual/code_editor_test/kernels/shade.ent");
    let shade_src = "\
kernel shade.paint@1 {
    requires { field.write; }
    param gain: Float = 0.5;
    output out: Image;
    compute {
        return vec4(gain, 0.25, 0.5, 1.0);
    }
}
";
    let scene_src = "\
use \"kernels/shade.ent\";
node paint: shade.paint@1 {
    domain = vec2(8, 8);
    gain = 0.5;
}
output result <- paint.out;
";
    let store = std::sync::Arc::new(Memory::default());
    store.write(&shade_path, shade_src.as_bytes()).unwrap();
    store.write(&root, scene_src.as_bytes()).unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(store, &root, None, runtime);
    let _ = session.sync_settled();

    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();

    // 1. Open `GRAPH [kernel]` on node `paint`, and jump directly into `CAPSULE` Live Edit via `edit_capsule_item`.
    host.inspector.open_tab(InspectorTab::Graph);
    host.inspector.select_graph_node(Some("paint"));
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );
    host.inspector.open_capsule_item("kernels/shade.ent");
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.1,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    assert_eq!(
        host.inspector.capsule_editor_relative(),
        Some("kernels/shade.ent")
    );

    // 2. IME commit inserts CJK comment cleanly into the live editor buffer.
    assert!(host.handle_typed_ime("// 灵魂之光\n", false, &mut play));
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .starts_with("// 灵魂之光\n")
    );

    // 3. Ctrl+/ toggles comment, Ctrl+F searches inside live buffer, wheel scroll stays put.
    let _ = host.handle_key_ext(
        "/",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .contains("// kernel shade")
    );
    // Undo comment toggle + IME back to clean baseline before multi-file batch edit.
    let _ = host.handle_key_ext(
        "z",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "z",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );

    // 4. Multi-file atomic batch hot-swap: rename param `gain` -> `glow` across BOTH
    //    `kernels/shade.ent` and `scene.esn` (saving either alone would fail validation!).
    let updated_shade = shade_src.replace("gain", "glow");
    host.inspector.replace_capsule_editor_text(&updated_shade);

    // Switch to `scene.esn` via CAPSULE file tree click (stashes dirty `kernels/shade.ent`!).
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.2,
    );
    host.inspector.open_capsule_item("scene.esn");
    // Manually simulate clicking `scene.esn`? Re-stash via edit_capsule_item path:
    // Verify stash + batch commit directly by restoring `shade.ent`, then using `SelectCapsuleItem` hit.
    host.inspector.open_capsule_item("kernels/shade.ent");
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.3,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    host.inspector.replace_capsule_editor_text(&updated_shade);

    // First trigger a Ctrl+F search inside the edited buffer and verify it finds `glow`.
    let _ = host.handle_key_ext(
        "f",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    for ch in ["g", "l", "o", "w"] {
        let _ = host.handle_key_ext(
            ch,
            Some(ch),
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
    }
    let _ = host.handle_key_ext(
        "Enter",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    // Escape closes search and returns focus straight to editor with match selected.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.wants_keyboard());

    // Now render so tree hitboxes exist, then click `scene.esn` in the tree to stash `shade.ent`!
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.4,
    );
    // Click `scene.esn` via `SelectCapsuleItem` -> opens `scene.esn`, stashes dirty `kernels/shade.ent`.
    let scene_tree_pos = host.inspector.test_hit_center_scene_capsule("scene.esn");
    assert!(scene_tree_pos.is_some());
    let (sx, sy) = scene_tree_pos.unwrap();
    let _ = host.inspector.on_mouse_button(
        sx as f64,
        sy as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = host.inspector.on_mouse_button(
        sx as f64,
        sy as f64,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    assert_eq!(host.inspector.capsule_editor_relative(), Some("scene.esn"));
    host.inspector
        .replace_capsule_editor_text(&scene_src.replace("gain", "glow"));

    // Press `Ctrl+S` -> atomically validates & commits BOTH `scene.esn` and `kernels/shade.ent`!
    let res = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    match res {
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            summary,
            committed: true,
        }) => {
            assert!(
                summary.contains("2 files"),
                "expected atomic 2-file batch summary, got `{summary}`"
            );
        }
        other => panic!("expected atomic 2-file GraphEdited, got {other:?}"),
    }

    // 5. External AI edit while editor is clean syncs smoothly into open editor buffer.
    let ai_scene = format!("{}\n// ai update\n", scene_src.replace("gain", "glow"));
    session.apply_scene_text(&ai_scene).unwrap();
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto,
        "cpu",
        false,
        1280,
        720,
        1,
        0.5,
    );
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .contains("// ai update")
    );
    assert_eq!(host.inspector.capsule_editor_scroll_y(), Some(0));

    // 6. `Ctrl+S` commits immediately even while `Ctrl+F` search input has focus,
    //    and `Escape` cascades cleanly: search -> selection -> dirty warn -> discard.
    assert!(host.handle_typed_ime("// save while searching\n", false, &mut play));
    let _ = host.handle_key_ext(
        "f",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.is_search_open());
    let save_from_search = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        save_from_search,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    // Close search via Escape, select all, then verify Escape clears selection before closing editor.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.is_search_open());
    assert!(host.inspector.wants_keyboard());
    let _ = host.handle_key_ext(
        "a",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    // Escape #1 clears selection while keeping clean editor open.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.wants_keyboard());
    // Escape #2 exits clean editor.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.wants_keyboard());
}

#[cfg(feature = "documents")]
#[test]
fn capsule_edits_csv_json_and_txt_data_inputs_with_live_hotreload_and_atomic_rollback() {
    use entelechy_session::{Memory, Store};
    let root = std::path::PathBuf::from("/virtual/data_edit_test/scene.esn");
    let csv_path = std::path::PathBuf::from("/virtual/data_edit_test/data/palette.csv");
    let json_path = std::path::PathBuf::from("/virtual/data_edit_test/data/config.json");
    let txt_path = std::path::PathBuf::from("/virtual/data_edit_test/data/notes.txt");
    let scene_src = "\
struct Swatch { r: Float; g: Float; b: Float; }
input palette: Rows<Swatch> = \"data/palette.csv\";
input cfg: Rows<Swatch> = \"data/config.json\";
input notes: Rows<Int> = bytes \"data/notes.txt\";
node paint: kernel {
    requires { field.read; field.write; }
    input p: Rows<Swatch> <- palette;
    input c: Rows<Swatch> <- cfg;
    input n: Rows<Int> <- notes;
    output out: Image;
    domain = vec2(4, 4);
    compute {
        let pr = at(p, 0).r;
        let cg = at(c, 0).g;
        let nb = clamp(float(at(n, 0)) / 255.0, 0.0, 1.0);
        return vec4(pr, cg, nb, 1.0);
    }
}
output result <- paint.out;
";
    let store = std::sync::Arc::new(Memory::default());
    store
        .write(&csv_path, b"r,g,b\n0.2,0.4,0.8\n")
        .expect("write csv");
    store
        .write(&json_path, b"[{\"r\": 0.1, \"g\": 0.3, \"b\": 0.5}]\n")
        .expect("write json");
    store.write(&txt_path, b"hello\n").expect("write txt");
    store
        .write(&root, scene_src.as_bytes())
        .expect("write scene");

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(store.clone(), &root, None, runtime);
    let _ = session.sync_settled();
    let first = session.evaluate(&Default::default()).expect("initial eval");
    let px0 = session.read_pixel(first.output, 1, 1).expect("read pixel");
    assert!((px0[0] - 0.2).abs() < 0.01 && (px0[1] - 0.3).abs() < 0.01);

    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();

    // 1. Live-edit `data/palette.csv`: valid edit hot-reloads pixel R channel immediately.
    host.inspector.open_capsule_item("data/palette.csv");
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    host.inspector
        .replace_capsule_editor_text("r,g,b\n0.85,0.4,0.8\n");
    let csv_ok = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        csv_ok,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    let after_csv = session.evaluate(&Default::default()).expect("eval csv");
    let px1 = session
        .read_pixel(after_csv.output, 1, 1)
        .expect("read pixel after csv");
    assert!((px1[0] - 0.85).abs() < 0.01);

    // 2. Malformed CSV is refused and rolled back atomically so workspace & live scene stay intact.
    host.inspector
        .replace_capsule_editor_text("r,g,b\nnot_a_float,0.4,0.8\n");
    let csv_bad = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        csv_bad,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
    ));
    let disk_csv = String::from_utf8(store.read(&csv_path).expect("rolled back csv")).unwrap();
    assert!(disk_csv.contains("0.85"));

    // 3. Live-edit `data/config.json`: valid JSON hot-reloads G channel, invalid JSON rolls back.
    host.inspector.open_capsule_item("data/config.json");
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.1,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    // Discard stashed dirty csv draft before testing json cleanly.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    host.inspector.open_capsule_item("data/palette.csv");
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    host.inspector.open_capsule_item("data/config.json");
    assert!(host.inspector.open_capsule_editor(&session));
    host.inspector
        .replace_capsule_editor_text("[{\"r\": 0.1, \"g\": 0.75, \"b\": 0.5}]\n");
    let json_ok = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        json_ok,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    let after_json = session.evaluate(&Default::default()).expect("eval json");
    let px2 = session
        .read_pixel(after_json.output, 1, 1)
        .expect("read pixel after json");
    assert!((px2[1] - 0.75).abs() < 0.01);

    host.inspector
        .replace_capsule_editor_text("[{\"r\": 0.1, BROKEN\n");
    let json_bad = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        json_bad,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
    ));
    let disk_json = String::from_utf8(store.read(&json_path).unwrap()).unwrap();
    assert!(disk_json.contains("0.75"));

    // 4. Live-edit `data/notes.txt` with UTF-8/IME text and hot-reload cleanly.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    host.inspector.open_capsule_item("data/notes.txt");
    assert!(host.inspector.open_capsule_editor(&session));
    assert!(host.handle_typed_ime("灵魂数据\n", false, &mut play));
    let txt_ok = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        txt_ok,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    let disk_txt = String::from_utf8(store.read(&txt_path).unwrap()).unwrap();
    assert!(disk_txt.contains("灵魂数据"));
}

#[cfg(feature = "documents")]
#[test]
fn cursor_transitions_never_stick_across_editor_exit_leave_window_palette_fold_and_drag() {
    use entelechy_session::{Memory, Store};
    let root = std::path::PathBuf::from("/virtual/cursor_test/scene.esn");
    let scene_src = "\
node paint: kernel {
    requires { field.write; }
    output out: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.3, 0.5, 0.7, 1.0); }
}
output result <- paint.out;
";
    let store = std::sync::Arc::new(Memory::default());
    store.write(&root, scene_src.as_bytes()).unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(store, &root, None, runtime);
    let _ = session.sync_settled();

    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();

    host.inspector.open_tab(InspectorTab::Capsule);
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.0,
    );
    assert!(host.inspector.open_capsule_editor(&session));
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.1,
    );

    let (ex, ey) = host
        .inspector
        .test_hit_center_capsule_editor()
        .expect("editor area hitbox");

    // 1. Moving into `CapsuleEditorArea` sets `Text` (I-beam) cursor.
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);

    // 2. Moving out of Studio drawer onto bare Player canvas resets to `Default` immediately.
    let _ = host.handle_pointer(10.0, 10.0, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // 3. Hovering editor (`Text`), then pressing `Esc` to exit editor WITHOUT moving mouse
    //    must immediately yield `Default` even before the next panel render.
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.sync_cursor_hint();
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // 4. Re-open editor, hover (`Text`), then simulate `CursorLeft` (pointer leaving OS window).
    assert!(host.inspector.open_capsule_editor(&session));
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        1,
        0.2,
    );
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    host.on_cursor_left(&mut play);
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // 5. Drag-selecting from inside editor to outside Studio keeps `Text` while held,
    //    then immediately restores `Default` on mouse release outside Studio.
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    let _ = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.25,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_pointer(10.0, 10.0, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    let _ = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.30,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // 6. Opening `:` Command Palette over editor clears `Text` cursor cleanly.
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    host.cmd.open();
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Default);
    host.cmd.close();
    let _ = host.sync_cursor_hint();
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // 7. Closing Studio (`F12`) or unmounting Studio (`Shift+F12`) while hovering editor
    //    restores `Default` immediately.
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    let _ = host.handle_key_ext(
        "F12",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.sync_cursor_hint();
    assert_eq!(host.cursor(), InspectorCursor::Default);

    // Re-open, hover (`Text`), unmount via `set_mounted(false)` -> `Default`.
    let _ = host.handle_key_ext(
        "F12",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    let _ = host.set_mounted(false, &mut session, &mut play);
    let _ = host.sync_cursor_hint();
    assert_eq!(host.cursor(), InspectorCursor::Default);
}

#[cfg(feature = "documents")]
#[test]
fn graph_kernel_inline_edit_soul_loop_focus_drafts_shortcuts_cursor_and_readonly() {
    use entelechy_session::{Memory, Store};
    use std::path::PathBuf;

    let root = PathBuf::from("/virtual/graph_inline_edit/scene.esn");
    let fx_path = PathBuf::from("/virtual/graph_inline_edit/kernels/fx.ent");
    let fx_src = "\
struct Vertex {
    clip: Vec4;
    normal: Vec3;
    uv: Vec2;
}

struct Triangle {
    a: Int;
    b: Int;
    c: Int;
}

fn scale_rgb(v: Float) -> Float {
    return clamp(v, 0.0, 1.0);
}

kernel fx.verts@1 {
    requires { field.write; }
    output out: Rows<Vertex>;
    compute {
        return Vertex {
            clip: vec4(0.0, 0.0, 0.5, 1.0),
            normal: vec3(0.0, 0.0, 1.0),
            uv: vec2(0.0, 0.0),
        };
    }
}

kernel fx.tris@1 {
    requires { field.write; }
    output out: Rows<Triangle>;
    compute {
        return Triangle { a: 0, b: 1, c: 2 };
    }
}

kernel fx.alpha@1 {
    requires { field.write; }
    output out: Image;
    compute {
        return vec4(scale_rgb(0.15), 0.25, 0.35, 1.0);
    }
}

kernel fx.beta@1 {
    requires { field.read; field.write; }
    input src: Image;
    output out: Image;
    compute {
        let base = sample(src);
        return vec4(scale_rgb(0.20), base.y, base.z, 1.0);
    }
}
";
    let scene_src = "\
use \"kernels/fx.ent\";
node verts: fx.verts@1 {
    domain = 3;
}
node tris: fx.tris@1 {
    domain = 1;
}
node rast: native.rasterize@1 {
    vertices <- verts.out;
    triangles <- tris.out;
    domain = vec2(8, 8);
}
node alpha: fx.alpha@1 {
    domain = vec2(8, 8);
}
node beta: fx.beta@1 {
    domain = vec2(8, 8);
    src <- alpha.out;
}
output result <- beta.out;
";
    let store = std::sync::Arc::new(Memory::default());
    store.write(&fx_path, fx_src.as_bytes()).unwrap();
    store.write(&root, scene_src.as_bytes()).unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(store, &root, None, runtime);
    let events = session.sync_settled();
    assert!(session.graph().is_some(), "scene failed: {events:?}");

    let expected_alpha_line = fx_src
        .lines()
        .position(|l| l.starts_with("kernel fx.alpha@1"))
        .expect("alpha line");
    let expected_beta_start = fx_src
        .lines()
        .position(|l| l.starts_with("kernel fx.beta@1"))
        .expect("beta line");
    let expected_beta_end = fx_src.lines().count() - 1;

    let mut play = Play::new(|| 0.0);
    let mut host = StudioHost::new(true);
    let proto = ProtocolStatus::default();
    let refresh = |host: &mut StudioHost, session: &mut Session, play: &mut Play, t: f64| {
        host.refresh_inspector_overlay(session, play, proto.clone(), "cpu", false, 1280, 720, 1, t);
    };

    // 1. Open `GRAPH -> [kernel]` on `beta` (second kernel in multi-kernel `fx.ent`),
    //    click inline edit button -> stays on `GRAPH` tab, mounts shared `CodeEditor`,
    //    auto-focuses `fx.beta@1` line range and positions caret on `kernel fx.beta@1`.
    host.inspector.open_tab(InspectorTab::Graph);
    host.inspector.select_graph_node(Some("beta"));
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    refresh(&mut host, &mut session, &mut play, 0.0);
    assert_eq!(host.inspector.selected_graph_node(), Some("beta"));
    assert_eq!(
        session
            .kernel_owner_relative(&entelechy_kernel::KernelId::new("fx.beta", 1).unwrap())
            .as_deref(),
        Some("kernels/fx.ent"),
        "events={events:?}",
    );
    assert!(!host.inspector.is_graph_kernel_editing());
    assert!(!host.inspector.wants_keyboard());

    let (edit_x, edit_y) = host
        .inspector
        .test_hit_center_graph_start_kernel_edit()
        .expect("GRAPH [kernel] must render inline edit button for writable local kernel");
    let _ = host.handle_pointer(edit_x as f32, edit_y as f32, false, &mut session, &mut play);
    let _ = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.05,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.06,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(host.inspector.active_tab(), InspectorTab::Graph);
    assert!(host.inspector.is_graph_kernel_editing());
    assert!(host.inspector.wants_keyboard());
    assert_eq!(
        host.inspector.capsule_editor_relative(),
        Some("kernels/fx.ent")
    );
    assert_eq!(
        host.inspector.capsule_editor_cursor_line(),
        Some(expected_beta_start),
        "caret must jump straight to `kernel fx.beta@1`"
    );
    refresh(&mut host, &mut session, &mut play, 0.1);
    assert_eq!(
        host.inspector.test_kernel_focus_range(),
        Some((expected_beta_start, expected_beta_end)),
        "Option C gutter focus range must cover `kernel fx.beta@1`"
    );

    // 2. Cursor is `Text` over editor area and resets immediately when hovering GraphCanvas.
    let (ex, ey) = host
        .inspector
        .test_hit_center_capsule_editor()
        .expect("inline editor renders CapsuleEditorArea hit rect");
    let (gx, gy) = host
        .inspector
        .test_hit_center_graph_canvas()
        .expect("graph canvas hit rect");
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);
    let _ = host.handle_pointer(gx as f32, gy as f32, false, &mut session, &mut play);
    assert_ne!(host.cursor(), InspectorCursor::Text);
    let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
    assert_eq!(host.cursor(), InspectorCursor::Text);

    // 3. Keyboard mutex: `Space`, `Tab`, and IME type into code buffer without opening
    //    Graph node picker or starting hand-pan.
    let _ = host.handle_key_ext(
        "Space",
        Some(" "),
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.handle_typed_ime("// 灵魂内核\n", false, &mut play));
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .contains("// 灵魂内核")
    );

    // 4. Atomic hot-swap & refusal right inside `GRAPH -> [kernel]`:
    //    broken code refuses safely with inline diagnostic ribbon; valid fix hot-swaps live.
    let broken = fx_src.replace("scale_rgb(0.20)", "broken_ident(");
    host.inspector.replace_capsule_editor_text(&broken);
    let bad_res = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        bad_res,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
    ));
    refresh(&mut host, &mut session, &mut play, 0.2);
    assert!(
        host.inspector.test_has_editor_diagnostic_hit(),
        "refused inline edit must render clickable diagnostic ribbon in GRAPH [kernel]"
    );
    // First `Esc` clears diagnostic ribbon while keeping inline editor open.
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.is_graph_kernel_editing());

    // Valid fix -> `Ctrl+S` atomically hot-swaps and updates live runtime output!
    let fixed = fx_src.replace("scale_rgb(0.20)", "scale_rgb(0.75)");
    host.inspector.replace_capsule_editor_text(&fixed);
    let ok_res = host.handle_key_ext(
        "s",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(matches!(
        ok_res,
        StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
            committed: true,
            ..
        })
    ));
    assert_eq!(host.inspector.active_tab(), InspectorTab::Graph);
    assert!(host.inspector.is_graph_kernel_editing());
    let live_src = session
        .runtime()
        .kernel(&entelechy_kernel::KernelId::new("fx.beta", 1).unwrap())
        .expect("fx.beta kernel present")
        .source()
        .to_owned();
    assert!(
        live_src.contains("0.75"),
        "hot-swap from GRAPH [kernel] must update live runtime kernel: {live_src}"
    );

    // 5. `Ctrl+F` searches inside the live inline editor, and `Esc` exits edit mode
    //    while immediately resetting the OS I-beam cursor back to `Default`.
    let _ = host.handle_key_ext(
        "f",
        None,
        true,
        false,
        false,
        true,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(host.inspector.is_search_open());
    for ch in "alpha".chars() {
        let s = ch.to_string();
        let _ = host.handle_key_ext(
            &s,
            Some(&s),
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
    }
    refresh(&mut host, &mut session, &mut play, 0.25);
    assert_eq!(
        host.inspector.capsule_editor_cursor_line(),
        Some(expected_alpha_line),
        "Ctrl+F inside inline editor must jump to `kernel fx.alpha@1` line"
    );
    // Esc 1 closes search bar; Esc 2 clears match selection; Esc 3 exits clean editor.
    for _ in 0..3 {
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
    }
    assert!(!host.inspector.is_graph_kernel_editing());
    assert!(!host.inspector.wants_keyboard());
    assert_eq!(
        host.cursor(),
        InspectorCursor::Default,
        "Esc exiting inline editor must drop Text cursor immediately without mouse move"
    );

    // 6. Double-clicking read-only `GraphKernelArea` re-enters inline edit mode cleanly.
    refresh(&mut host, &mut session, &mut play, 0.3);
    let (kx, ky) = host
        .inspector
        .test_hit_center_graph_kernel_area()
        .expect("read-only GraphKernelArea hit rect");
    let _ = host.handle_pointer(kx as f32, ky as f32, false, &mut session, &mut play);
    for t in [0.31_f64, 0.35_f64] {
        let _ = host.handle_button(
            0,
            true,
            false,
            1280,
            720,
            1,
            (1280, 720),
            t,
            &proto,
            &mut session,
            &mut play,
        );
        let _ = host.handle_button(
            0,
            false,
            false,
            1280,
            720,
            1,
            (1280, 720),
            t + 0.01,
            &proto,
            &mut session,
            &mut play,
        );
    }
    assert!(
        host.inspector.is_graph_kernel_editing(),
        "double-clicking read-only GRAPH [kernel] code must enter live inline edit"
    );

    // 7. Dirty draft auto-stash on 3D Player click (`blur_keyboard`) + seamless handoff to `CAPSULE`
    //    + zero keyboard hijack when returning to `GRAPH`.
    let unsaved = fixed.replace("0.75", "0.88");
    host.inspector.replace_capsule_editor_text(&unsaved);
    // Click outside Studio onto the 3D Player viewport (top-left bare area when bottom-docked).
    let _ = host.handle_pointer(24.0, 24.0, false, &mut session, &mut play);
    let _ = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.5,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.51,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(
        !host.inspector.is_graph_kernel_editing() && !host.inspector.wants_keyboard(),
        "clicking 3D viewport must release keyboard to live world"
    );
    assert!(
        host.inspector.test_has_dirty_draft("kernels/fx.ent"),
        "dirty edits must be safely stashed in shared drafts, never lost"
    );

    // Re-open inline edit -> exact dirty draft (`0.88`) restored!
    assert!(host.inspector.open_graph_kernel_editor(&session));
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .contains("0.88")
    );
    refresh(&mut host, &mut session, &mut play, 0.6);

    // Click `CAPSULE` tab -> seamless handoff keeps the exact live editor open in `CAPSULE`!
    let (cap_x, cap_y) = host
        .inspector
        .test_hit_center_tab(InspectorTab::Capsule)
        .expect("CAPSULE tab hit rect");
    let _ = host.handle_pointer(cap_x as f32, cap_y as f32, false, &mut session, &mut play);
    let _ = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.65,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.66,
        &proto,
        &mut session,
        &mut play,
    );
    assert_eq!(host.inspector.active_tab(), InspectorTab::Capsule);
    assert!(!host.inspector.is_graph_kernel_editing());
    assert!(host.inspector.wants_keyboard());
    assert_eq!(
        host.inspector.capsule_editor_relative(),
        Some("kernels/fx.ent")
    );
    assert!(
        host.inspector
            .capsule_editor_text()
            .unwrap()
            .contains("0.88")
    );

    // Switching back to `GRAPH` must NOT let `CAPSULE`'s open editor hijack `GRAPH` shortcuts!
    host.inspector.open_tab(InspectorTab::Graph);
    assert!(!host.inspector.is_graph_kernel_editing());
    assert!(!host.inspector.wants_keyboard());

    // 8. Clicking `GraphCanvas` while inline-editing stashes any dirty draft and
    //    immediately returns keyboard focus to `GraphCanvas` (`Tab` opens picker),
    //    and narrow / Retina 2x layouts render cleanly without overlap or panic.
    host.inspector.select_graph_node(Some("beta"));
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    assert!(host.inspector.open_graph_kernel_editor(&session));
    refresh(&mut host, &mut session, &mut play, 0.68);
    // Narrow panel & Retina 2x layout smoke checks while inline-editing.
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        240,
        540,
        1,
        0.69,
    );
    host.refresh_inspector_overlay(
        &mut session,
        &mut play,
        proto.clone(),
        "cpu",
        false,
        1280,
        720,
        2,
        0.695,
    );
    refresh(&mut host, &mut session, &mut play, 0.70);
    // Mouse wheel over inline editor scrolls `CodeEditor::scroll_y` cleanly.
    let (ex2, ey2) = host
        .inspector
        .test_hit_center_capsule_editor()
        .expect("inline editor hit rect");
    let _ = host.handle_pointer(ex2 as f32, ey2 as f32, false, &mut session, &mut play);
    let _ = host.handle_wheel(-1.0, false, &mut session, &play);
    let _ = host.handle_wheel(1.0, false, &mut session, &play);
    assert!(host.inspector.capsule_editor_scroll_y().is_some());

    // Clicking GraphCanvas stashes dirty edits and hands keyboard back to GraphCanvas.
    let (gx2, gy2) = host
        .inspector
        .test_hit_center_graph_canvas()
        .expect("graph canvas hit rect");
    let _ = host.handle_pointer(gx2 as f32, gy2 as f32, false, &mut session, &mut play);
    let _ = host.handle_button(
        0,
        true,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.72,
        &proto,
        &mut session,
        &mut play,
    );
    let _ = host.handle_button(
        0,
        false,
        false,
        1280,
        720,
        1,
        (1280, 720),
        0.73,
        &proto,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.is_graph_kernel_editing());
    assert!(!host.inspector.wants_keyboard());
    assert!(host.inspector.test_has_dirty_draft("kernels/fx.ent"));
    // `Tab` now opens the Node Graph picker instead of inserting spaces into code.
    let _ = host.handle_key_ext(
        "Tab",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(
        host.inspector.wants_keyboard(),
        "Tab on GraphCanvas after stashing inline edit must open node picker"
    );
    let _ = host.handle_key_ext(
        "Escape",
        None,
        true,
        false,
        false,
        false,
        false,
        false,
        None,
        false,
        &mut session,
        &mut play,
    );
    assert!(!host.inspector.wants_keyboard());

    // 9. Strict read-only guard on `native.*` host op node (`rast`).
    host.inspector.select_graph_node(Some("rast"));
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    refresh(&mut host, &mut session, &mut play, 0.75);
    assert!(
        host.inspector
            .test_hit_center_graph_start_kernel_edit()
            .is_none(),
        "native.* node must never show inline edit button"
    );
    assert!(
        !host.inspector.open_graph_kernel_editor(&session),
        "native.* node must stay strictly read-only"
    );

    // 10. Boundary regressions:
    //  a) Opening inline kernel editor right after `on_scene_switch()` (when `universe`
    //     is `None`, before first render) must survive the first render frame.
    host.on_scene_switch();
    host.inspector.open_tab(InspectorTab::Graph);
    host.inspector.select_graph_node(Some("beta"));
    assert!(host.inspector.open_graph_kernel_editor(&session));
    refresh(&mut host, &mut session, &mut play, 0.80);
    assert!(
        host.inspector.is_graph_kernel_editing(),
        "inline editor opened before first render must not be cleared by universe init"
    );

    //  b) Real Multiverse branch switch cleanly clears previous branch's inline edit & drafts.
    host.inspector
        .replace_capsule_editor_text(&fixed.replace("0.75", "0.91"));
    session
        .universe_fork_ext("alt", None, None, None, false, false, true)
        .expect("fork alt branch");
    session
        .universe_checkout("alt", false)
        .expect("checkout alt branch");
    refresh(&mut host, &mut session, &mut play, 0.85);
    assert!(
        !host.inspector.is_graph_kernel_editing(),
        "switching Multiverse branch must exit previous branch's inline editor"
    );
    assert!(
        !host.inspector.test_has_dirty_draft("kernels/fx.ent"),
        "switching Multiverse branch must clear previous branch's unsaved drafts"
    );

    //  c) Folding right pane while in `Kernel` mode routes `Ctrl+F` to `GraphCanvas` nodes.
    host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
    host.inspector.set_graph_params_collapsed(true);
    host.inspector.select_graph_node(None);
    refresh(&mut host, &mut session, &mut play, 0.90);
    host.inspector.open_search();
    for ch in "alpha".chars() {
        let s = ch.to_string();
        let _ = host.handle_key_ext(
            &s,
            Some(&s),
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
    }
    assert_eq!(
        host.inspector.selected_graph_node(),
        Some("alpha"),
        "Ctrl+F with collapsed Kernel pane must search visible GraphCanvas nodes"
    );
    host.inspector.close_search();
    host.inspector.set_graph_params_collapsed(false);
}

#[cfg(feature = "documents")]
#[test]
fn graph_kernel_inline_edit_2000_line_retina_perf() {
    use entelechy_session::{Memory, Store};
    use std::path::PathBuf;

    let root = PathBuf::from("/virtual/graph_inline_perf/scene.esn");
    let big_path = PathBuf::from("/virtual/graph_inline_perf/kernels/big.ent");
    let mut big_src = String::with_capacity(96_000);
    big_src.push_str("fn helper(x: Float) -> Float { return x * 0.5; }\n\nkernel perf.k@1 {\n    requires { field.write; }\n    output out: Image;\n    compute {\n");
    for i in 0..1992 {
        big_src.push_str(&format!(
            "        // line {i:04}: steady-state Retina inline kernel edit benchmark\n"
        ));
    }
    big_src.push_str("        return vec4(helper(0.8), 0.2, 0.4, 1.0);\n    }\n}\n");
    let scene_src = "use \"kernels/big.ent\";\nnode hero: perf.k@1 { domain = vec2(4, 4); }\noutput result <- hero.out;\n";

    let store = std::sync::Arc::new(Memory::default());
    store.write(&big_path, big_src.as_bytes()).unwrap();
    store.write(&root, scene_src.as_bytes()).unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(store, &root, None, runtime);
    let _ = session.sync_settled();
    assert!(session.graph().is_some());

    let info = InspectorFrameInfo {
        title: "perf".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.select_graph_node(Some("hero"));
    insp.set_graph_pane_mode(GraphPaneMode::Kernel);
    assert!(insp.open_graph_kernel_editor(&session));

    let mut panel = entelechy_stage::hud::Panel::default();
    // Warm caches (capsule snapshot, focus range, diff, glyph atlas).
    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);

    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    eprintln!("[perf] graph_kernel_inline_edit 2000-line Retina 2x avg={avg_ms:.2} ms/frame");
    assert!(
        avg_ms < 45.0,
        "2000-line Retina GRAPH [kernel] inline edit frame too slow: {avg_ms:.2} ms"
    );
}
