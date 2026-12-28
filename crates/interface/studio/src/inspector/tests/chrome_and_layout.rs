use super::*;
use crate::inspector::PaneCollapse;

#[test]
fn seamless_flat_chrome_feathers_pill_float_and_keeps_idle_scrollbars_trackless() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/seamless/scene.esn");
    let mut src = String::from("param p0: Float = 0.5;\n");
    for i in 1..28 {
        src.push_str(&format!("param p{i}: Float = 0.25;\n"));
    }
    src.push_str(
        "node paint: kernel {\n\
           requires { field.write; }\n\
           output result: Image;\n\
           domain = vec2(4, 4);\n\
           compute { return vec4(0.5, 0.2, 0.3, 1.0); }\n\
         }\n\
         output main <- paint.result;\n",
    );
    mem.write(&root, src.as_bytes()).unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "scene failed: {events:?}");
    let info = InspectorFrameInfo {
        title: "seamless".into(),
        backend: "cpu".into(),
        ..Default::default()
    };

    // 1. Collapsed corner mini pill defaults to 20% sheer veil, supports 0% clear,
    //    and dissolves smoothly at its perimeter when tinted.
    let mut insp = Inspector {
        open: false,
        ..Default::default()
    };
    insp.set_glass_opacity(0.0);
    let pill_clear = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!((pill_clear.pixels[0] >> 24) & 0xFF, 0);
    insp.set_glass_opacity(0.875);
    let pill = insp.render_panel(&session, &info, 1280, 720, 1);
    let corner_alpha = (pill.pixels[0] >> 24) & 0xFF;
    let center_alpha = (pill.pixels
        [(pill.height as usize / 2) * pill.width as usize + (pill.width as usize / 2)]
        >> 24)
        & 0xFF;
    assert!(
        corner_alpha < center_alpha / 2,
        "collapsed pill perimeter must feather smoothly (corner={corner_alpha}, center={center_alpha})"
    );

    // 2. Floating Studio drawer dissolves smoothly along its 4-sided perimeter.
    insp.open = true;
    insp.set_dock(InspectorDock::Float);
    let float_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let fl_corner_a = (float_panel.pixels[0] >> 24) & 0xFF;
    let fl_inner_a = (float_panel.pixels[20 * float_panel.width as usize + 20] >> 24) & 0xFF;
    assert!(
        fl_corner_a < fl_inner_a / 2,
        "float drawer must feather at perimeter instead of drawing a hard border (corner={fl_corner_a}, inner={fl_inner_a})"
    );

    // 3. Idle scrollbar draws no solid track rectangle (hovering reveals the track).
    insp.set_dock(InspectorDock::Bottom);
    insp.open_tab(InspectorTab::Graph);
    let idle_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let pal = insp.theme.palette();
    let sb_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::Scrollbar(ScrollKind::Params)).then_some(*r))
        .expect("28 params must create a Params scrollbar");
    let (ox, oy) = idle_panel.origin.expect("drawer origin");
    // Inspect bottom pixel of the scrollbar lane (below the top thumb): when idle
    // there must be zero opaque `track_bg` rectangle.
    let lx = (sb_rect.x + sb_rect.w / 2).saturating_sub(ox);
    let ly = (sb_rect.y + sb_rect.h.saturating_sub(2)).saturating_sub(oy);
    let idle_px = idle_panel.pixels[ly as usize * idle_panel.width as usize + lx as usize];
    assert_ne!(
        idle_px, pal.track_bg,
        "idle scrollbar must not paint an opaque track box"
    );

    // 4. Unified seamless edge across Overlay and Split, zero short idle grip bar,
    //    subtle ambient accent aurora even at rest, and smooth bloom on hover.
    let top_row_mid = idle_panel.pixels[10 * idle_panel.width as usize + 640];
    let top_row_quarter = idle_panel.pixels[10 * idle_panel.width as usize + 320];
    let top_row_corner = idle_panel.pixels[10 * idle_panel.width as usize + 2];
    assert_eq!(
        top_row_mid, top_row_quarter,
        "idle docked feather band must be uniform with no centered short grip bar"
    );
    assert_ne!(
        top_row_mid, top_row_corner,
        "idle drag edge must carry a subtle tapered accent highlight tapering toward corners"
    );
    insp.set_dock_blend(DockBlend::Split);
    let split_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(
        split_panel.pixels[10 * split_panel.width as usize + 640],
        top_row_mid,
        "Split and Overlay modes must share the exact same seamless edge visual"
    );

    // Hovering the top drag edge illuminates the full gradient edge (brightest
    // along the center span, smoothly tapering toward the far corners).
    let edge_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Top)).then_some(*r))
        .expect("bottom dock top resize edge");
    let _ = insp.on_cursor_moved(
        f64::from(edge_rect.x + edge_rect.w / 2),
        f64::from(edge_rect.y + 4),
        false,
        &mut session,
    );
    let hover_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let crest_y = 11 * hover_panel.width as usize;
    let hover_mid = hover_panel.pixels[crest_y + 640];
    let hover_quarter = hover_panel.pixels[crest_y + 320];
    let hover_corner = hover_panel.pixels[crest_y + 2];
    assert_ne!(
        hover_mid, top_row_mid,
        "hovering drag edge must illuminate the seam"
    );
    assert_eq!(
        hover_mid, hover_quarter,
        "gradient highlight must span the full drag edge rather than a short centered pill"
    );
    assert_ne!(
        hover_mid, hover_corner,
        "gradient highlight must taper smoothly toward the far ends"
    );
}

#[test]
fn damped_micro_motion_glides_on_hover_wheel_ai_pulse_and_settles_to_zero_cpu() {
    let mut session = make_param_session();
    let info = InspectorFrameInfo {
        title: "motion".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);

    // At rest, micro-motion consumes zero redraw wakeups.
    assert!(
        !insp.has_active_flash(),
        "idle inspector must not keep requesting redraws"
    );

    // Hovering the top resize edge wakes the damped envelope and glides smoothly to 1.0.
    let edge_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Top)).then_some(*r))
        .expect("bottom dock top resize edge");
    let _ = insp.on_cursor_moved(
        f64::from(edge_rect.x + edge_rect.w / 2),
        f64::from(edge_rect.y + 4),
        false,
        &mut session,
    );
    assert!(insp.has_active_flash());
    let targets = insp.motion_targets();
    assert!(insp.motion.advance(targets, 0.016));
    assert!(
        insp.motion.edge_hover > 0.2 && insp.motion.edge_hover < 0.9,
        "single 16ms frame must smoothly glide instead of snapping ({})",
        insp.motion.edge_hover
    );
    for _ in 0..30 {
        insp.motion.advance(targets, 0.016);
    }
    assert_eq!(insp.motion.edge_hover, 1.0);
    assert!(
        !insp.has_active_flash(),
        "settled hover envelope must return to zero idle CPU wakeups"
    );

    // AI protocol edit triggers the co-creation resonance pulse, which decays back to 0.
    insp.push_protocol_event("compose", "@claude", "sky.ent", true, "reloaded", 1.1);
    assert_eq!(insp.motion.ai_pulse, 1.0);
    assert!(insp.has_active_flash());
    insp.open = false;
    let pill = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(pill.width > 0 && pill.height > 0);
    let rest_targets = insp.motion_targets();
    for _ in 0..160 {
        insp.motion.advance(rest_targets, 0.020);
    }
    assert_eq!(insp.motion.ai_pulse, 0.0);
    assert!(
        !insp.has_active_flash(),
        "settled AI resonance pulse must return cleanly to 0% idle CPU"
    );
}

#[test]
fn adjustable_glass_opacity_scrubs_wheels_resets_and_persists_in_layout() {
    let mut session = make_param_session();
    let info = InspectorFrameInfo {
        title: "opacity".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    assert!((insp.glass_opacity() - 0.20).abs() < 0.005);
    let p_default = insp.render_panel(&session, &info, 1280, 720, 1);
    let default_body_a = (p_default.pixels[40 * p_default.width as usize + 40] >> 24) & 0xFF;
    assert!(
        (30..=75).contains(&default_body_a),
        "default 20% opacity must render sheer glass backdrop (got {default_body_a})"
    );

    let slider = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GlassOpacity).then_some(*r))
        .expect("header glass opacity slider");

    // Drag to left edge -> 0% full transparent backdrop.
    let _ = insp.on_mouse_button(
        f64::from(slider.x + 2),
        f64::from(slider.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_mouse_button(
        f64::from(slider.x + 2),
        f64::from(slider.y + 4),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.glass_opacity(), 0.0);
    let p_zero = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(
        (p_zero.pixels[40 * p_zero.width as usize + 40] >> 24) & 0xFF,
        0
    );

    // Drag to right edge -> 100% opaque studio glass.
    let _ = insp.on_mouse_button(
        f64::from(slider.x + slider.w - 2),
        f64::from(slider.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.is_ui_gesture_active());
    let _ = insp.on_mouse_button(
        f64::from(slider.x + slider.w - 2),
        f64::from(slider.y + 4),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!((insp.glass_opacity() - 1.0).abs() < 0.02);
    let p_solid = insp.render_panel(&session, &info, 1280, 720, 1);
    let solid_body_a = (p_solid.pixels[40 * p_solid.width as usize + 40] >> 24) & 0xFF;
    assert!(
        solid_body_a > 200,
        "100% opacity must render full glass alpha (got {solid_body_a})"
    );

    // Wheel down steps opacity by -5%.
    let _ = insp.on_wheel(
        f64::from(slider.x + 6),
        f64::from(slider.y + 4),
        -1.0,
        false,
        &mut session,
    );
    assert!((insp.glass_opacity() - 0.95).abs() < 0.02);

    // Layout export/import preserves exact custom glass_opacity.
    let saved = insp.export_layout_state();
    let mut restored = Inspector::default();
    restored.import_layout_state(&saved);
    assert!((restored.glass_opacity() - insp.glass_opacity()).abs() < 0.01);

    // Right-click resets straight back to default 20%.
    let _ = insp.on_mouse_button(
        f64::from(slider.x + 6),
        f64::from(slider.y + 4),
        true,
        InspectorMouseButton::Right,
        &mut session,
        &info.protocol,
    );
    assert!((insp.glass_opacity() - 0.20).abs() < 0.005);

    // Edge case: ultra-narrow drawer renders cleanly without header overlap or panic.
    let narrow = insp.render_panel(&session, &info, 160, 220, 1);
    assert!(narrow.width > 0 && narrow.height > 0);
}

#[test]
fn drag_release_and_cancel_never_leave_cursor_or_opacity_drag_stuck() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);

    // 1. Start dragging the top opacity slider -> cursor becomes ResizeEW.
    let slider = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GlassOpacity).then_some(*r))
        .expect("opacity slider");
    let sx = f64::from(slider.x + slider.w / 2);
    let sy = f64::from(slider.y + slider.h / 2);
    let _ = insp.on_cursor_moved(sx, sy, false, &mut session);
    assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
    let _ = insp.on_mouse_button(
        sx,
        sy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.is_ui_gesture_active());

    // `cancel_drags()` (e.g. window focus loss or Esc) clears `opacity_drag` too.
    insp.cancel_drags();
    assert!(!insp.is_ui_gesture_active());

    // 2. Dragging a scalar parameter out into the 3D scene and releasing outside
    //    immediately restores cursor_hint() to Default without stale hover_pos.
    let track = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub {
                name,
                component: None,
            } if name == "gain" => Some(*r),
            _ => None,
        })
        .expect("gain scrub track");
    let gx = f64::from(track.x + 12);
    let gy = f64::from(track.y + track.h / 2);
    let _ = insp.on_cursor_moved(gx, gy, false, &mut session);
    assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
    let _ = insp.on_mouse_button(
        gx,
        gy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_cursor_moved(gx + 60.0, 20.0, false, &mut session);
    assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
    let _ = insp.on_mouse_button(
        gx + 60.0,
        20.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_param_scrubbing());
    assert_eq!(
        insp.cursor_hint(),
        InspectorCursor::Default,
        "releasing a scrub outside Studio must immediately reset cursor_hint to Default"
    );
}

#[test]
fn reset_hides_icon_and_splitters_fold_bidirectionally_with_seamless_edges() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_glass_opacity(0.0);
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "cpu".into(),
        ..Default::default()
    };

    // 1. Modify a param -> Reset icon + Reset All appear; click Reset -> BOTH disappear immediately.
    session.set_param("gain", Value::Float(2.75)).unwrap();
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let rst_gain = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamReset(n) if n == "gain" => Some(*r),
            _ => None,
        })
        .expect("reset icon visible while gain != default");
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ParamResetAll))
    );
    let _ = insp.on_mouse_button(
        f64::from(rst_gain.x + rst_gain.w / 2),
        f64::from(rst_gain.y + rst_gain.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ParamReset(n) if n == "gain")),
        "single-param reset icon must vanish once value matches default"
    );
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ParamResetAll)),
        "reset-all button must vanish once no params differ from default"
    );

    // 2. Hovering the GRAPH splitter reveals bidirectional fold micro-chevrons;
    //    clicking First folds the Graph Canvas -> full-width Params solo with a
    //    seamless 8px left micro-triangle edge, and clicking it restores both panes.
    let saved_ratio = insp.dock_geom.graph_split_ratio;
    let sp = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Graph,
                    wide: true
                }
            )
            .then_some(*r)
        })
        .expect("graph splitter");
    let _ = insp.on_cursor_moved(
        f64::from(sp.x + sp.w / 2),
        f64::from(sp.y + sp.h / 2),
        false,
        &mut session,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let fold_first = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::SplitterFold {
                    kind: SplitterKind::Graph,
                    side: PaneCollapse::First
                }
            )
            .then_some(*r)
        })
        .expect("hovering splitter must reveal First fold chevron");
    let _ = insp.on_mouse_button(
        f64::from(fold_first.x + fold_first.w / 2),
        f64::from(fold_first.y + fold_first.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.is_graph_canvas_solo());
    let solo_params_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let solo_bounds = insp.layout.bounds.expect("bounds");
    // Unfold handle sits on the far-left edge and stays razor-slim (8px) & box-free at rest.
    let unfold_graph = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::SplitterFold {
                    kind: SplitterKind::Graph,
                    side: PaneCollapse::None
                }
            )
            .then_some(*r)
        })
        .expect("seamless left unfold edge when graph canvas is folded");
    assert_eq!(unfold_graph.w, 8);
    // Clear hover off the edge and verify the collapsed edge has zero opaque rectangle fill.
    let _ = insp.on_cursor_moved(
        f64::from(unfold_graph.x + 120),
        f64::from(unfold_graph.y + 40),
        false,
        &mut session,
    );
    let _ = solo_params_panel;
    let resting_solo = insp.render_panel(&session, &info, 1280, 720, 1);
    let rx = (unfold_graph.x + 6).saturating_sub(solo_bounds.x);
    let ry = (unfold_graph.y + 4).saturating_sub(solo_bounds.y);
    assert_eq!(
        (resting_solo.pixels[(ry * resting_solo.width + rx) as usize] >> 24) & 0xFF,
        0,
        "collapsed edge background must stay 0% box-free at rest on sheer glass"
    );
    // Click left edge -> restores both panes at the exact saved split ratio.
    let _ = insp.on_mouse_button(
        f64::from(unfold_graph.x + 4),
        f64::from(unfold_graph.y + unfold_graph.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_graph_canvas_solo());
    assert!((insp.dock_geom.graph_split_ratio - saved_ratio).abs() < 1e-4);

    // 3. Magnetic drag-to-fold past right extreme (> 89%) collapses Params cleanly too.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let sp2 = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Graph,
                    wide: true
                }
            )
            .then_some(*r)
        })
        .expect("restored graph splitter");
    let sx = f64::from(sp2.x + sp2.w / 2);
    let sy = f64::from(sp2.y + sp2.h / 2);
    let _ = insp.on_mouse_button(
        sx,
        sy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_cursor_moved(1260.0, sy, false, &mut session);
    let _ = insp.on_mouse_button(
        1260.0,
        sy,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(
        insp.is_graph_params_collapsed(),
        "dragging splitter past right edge must magnetically collapse Params pane"
    );

    // 4. DEBUG tab also folds bidirectionally (First -> Preview solo, Second -> Telemetry solo).
    insp.open_tab(InspectorTab::Debug);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let dbg_sp = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Debug,
                    wide: true
                }
            )
            .then_some(*r)
        })
        .expect("debug wide splitter");
    let _ = insp.on_mouse_button(
        f64::from(dbg_sp.x + dbg_sp.w / 2),
        f64::from(dbg_sp.y + dbg_sp.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_cursor_moved(
        20.0,
        f64::from(dbg_sp.y + dbg_sp.h / 2),
        false,
        &mut session,
    );
    let _ = insp.on_mouse_button(
        20.0,
        f64::from(dbg_sp.y + dbg_sp.h / 2),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Debug),
        PaneCollapse::First
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(insp.layout.hits.iter().any(|(_, t)| matches!(
        t,
        HitTarget::SplitterFold {
            kind: SplitterKind::Debug,
            side: PaneCollapse::None
        }
    )));
}

#[test]
fn collapsed_graph_canvas_never_flickers_and_pane_folds_persist_across_scene_switches() {
    let mut session = make_param_session();
    let info = InspectorFrameInfo {
        title: "demo".to_owned(),
        backend: "cpu".to_owned(),
        anim_time: 0.5,
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Bottom);

    // 1. Render expanded GRAPH tab first so the graph viewport and L1 static cache are hot.
    let mut panel = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(insp.wants_graph_animation());
    assert!(insp.graph.viewport().2 > 0 && insp.graph.viewport().3 > 0);
    assert!(
        insp.render_graph_animation_only(&mut panel, 0.75).is_some(),
        "expanded graph canvas must support 24 Hz animation fast-path"
    );

    // 2. Collapse Graph Canvas (`PaneCollapse::First`) -> full-width Params pane.
    insp.set_splitter_collapse(SplitterKind::Graph, PaneCollapse::First);
    assert!(insp.is_graph_canvas_solo());
    assert!(!insp.wants_graph_animation());
    assert_eq!(insp.graph.viewport(), (0, 0, 0, 0));

    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 1);
    let clean_pixels = panel.pixels.clone();

    // Neither 24 Hz animation nor canvas fast-path may ever blit stale graph over Params.
    assert!(
        insp.render_graph_animation_only(&mut panel, 1.25).is_none(),
        "collapsed graph canvas must never blit cached animation frames over Params"
    );
    assert!(
        insp.render_graph_canvas_only(&mut panel, &session, &info)
            .is_none(),
        "collapsed graph canvas must never blit canvas-only repaints over Params"
    );
    assert_eq!(panel.pixels, clean_pixels);

    // Graph gestures and shortcuts must ignore the hidden canvas without spawning popups.
    assert!(!insp.pan_graph_by(24.0, 12.0));
    assert!(!insp.zoom_graph_by(640.0, 600.0, 1.2));
    assert!(
        insp.on_graph_shortcut("Tab", false, false, &mut session)
            .is_none(),
        "Tab shortcut must not open an invisible node picker while Graph canvas is folded"
    );
    assert!(insp.graph.picker().is_none());
    assert!(!insp.wants_keyboard());

    // 3. Fold panes across all 4 tabs and verify `on_scene_switch()` preserves every fold.
    insp.set_splitter_collapse(SplitterKind::Capsule, PaneCollapse::Second);
    insp.set_splitter_collapse(SplitterKind::Debug, PaneCollapse::First);
    insp.set_splitter_collapse(SplitterKind::Session, PaneCollapse::Second);

    insp.on_scene_switch();
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Graph),
        PaneCollapse::First,
        "folded Graph canvas must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Capsule),
        PaneCollapse::Second,
        "folded Capsule viewer must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Debug),
        PaneCollapse::First,
        "folded Debug pane must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Session),
        PaneCollapse::Second,
        "folded Session pane must survive loading a new scene or capsule"
    );
    assert!(!insp.wants_graph_animation());

    // 4. Layout export/import round-trips all 4 bidirectional collapse states verbatim.
    let saved = insp.export_layout_state();
    let mut restored = Inspector::default();
    restored.import_layout_state(&saved);
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Graph),
        PaneCollapse::First
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Capsule),
        PaneCollapse::Second
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Debug),
        PaneCollapse::First
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Session),
        PaneCollapse::Second
    );
    assert!(!restored.wants_graph_animation());

    // Also confirm opposite fold sides survive `on_scene_switch` + layout round-trip.
    insp.set_splitter_collapse(SplitterKind::Graph, PaneCollapse::Second);
    insp.set_splitter_collapse(SplitterKind::Capsule, PaneCollapse::First);
    insp.on_scene_switch();
    assert!(insp.is_graph_params_collapsed());
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Capsule),
        PaneCollapse::First
    );
    let saved_alt = insp.export_layout_state();
    let mut restored_alt = Inspector::default();
    restored_alt.import_layout_state(&saved_alt);
    assert_eq!(
        restored_alt.splitter_collapse(SplitterKind::Graph),
        PaneCollapse::Second
    );
    assert_eq!(
        restored_alt.splitter_collapse(SplitterKind::Capsule),
        PaneCollapse::First
    );
}

#[test]
fn graph_canvas_hover_edge_delete_and_hud_fit_click() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;

    let store = Arc::new(Memory::default());
    let root = Path::new("/virtual/graph_edge_del/scene.esn");
    let kern = Path::new("/virtual/graph_edge_del/kernels/chain.ent");
    store
        .write(
            kern,
            b"kernel ch.src@1 {\n\
              requires { field.write; }\n\
              output result: Image;\n\
              compute { return vec4(0.2, 0.4, 0.8, 1.0); }\n\
            }\n\
            kernel ch.pass@1 {\n\
              requires { field.read; field.write; }\n\
              input img: Image;\n\
              output result: Image;\n\
              compute { return sample(img); }\n\
            }\n",
        )
        .expect("write kernel");
    store
        .write(
            root,
            b"use \"kernels/chain.ent\";\n\
              node a: ch.src@1 { domain = vec2(8, 8); }\n\
              node b: ch.pass@1 { img <- a.result; domain = vec2(8, 8); }\n\
              node leaf: ch.pass@1 { img <- a.result; domain = vec2(8, 8); }\n\
              output result <- b.result;\n",
        )
        .expect("write scene");

    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, root, None, runtime);
    let _ = session.sync_settled();

    let info = InspectorFrameInfo {
        title: "edge_del".to_owned(),
        backend: "cpu".to_owned(),
        ..Default::default()
    };
    let proto = info.protocol.clone();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_graph_mode(crate::graph_canvas::GraphLayoutMode::Flow);
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);

    // 1. Clicking the bottom-right micro-HUD Fit badge re-frames the graph cleanly.
    let bounds = insp.layout.bounds.expect("drawer bounds");
    let (vx, vy, _, _) = insp.graph.viewport();
    insp.graph.pan_by(180.0, 90.0, 1);
    let cam_panned = insp.graph.camera_center();
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let (hx, hy, hw, hh) = insp.graph.hud_fit_rect;
    assert!(hw > 16 && hh > 6, "micro-HUD Fit badge must render");
    let _ = insp.on_mouse_button(
        f64::from(bounds.x + vx + hx + hw / 2),
        f64::from(bounds.y + vy + hy + hh / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let cam_fit = insp.graph.camera_center();
    assert!(
        (cam_fit.0 - cam_panned.0).abs() > 20.0,
        "clicking micro-HUD Fit badge must recenter camera"
    );

    // 2. Pressing `Delete` while hovering a leaf wire disconnects it cleanly!
    let edge = insp
        .graph
        .local_edge_hits()
        .iter()
        .find(|e| e.to_node == "leaf" && e.to_port == "img")
        .cloned()
        .expect("wire into leaf.img");
    insp.graph.select(None);
    insp.graph.set_hovered_edge(Some(edge));
    let del = insp.on_graph_shortcut("Delete", false, false, &mut session);
    assert!(
        matches!(del, Some(InspectorAction::GraphEdited { .. })),
        "Delete over hovered wire must disconnect it cleanly, got {del:?}"
    );
}

#[test]
fn idle_drag_seams_breathe_softly_with_primary_secondary_hierarchy_and_zero_drift() {
    let session = make_param_session();
    let mut info = InspectorFrameInfo {
        title: "breath".to_owned(),
        backend: "cpu".to_owned(),
        anim_time: 0.0,
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Bottom);
    insp.set_glass_opacity(0.0);

    // 1. Expanded split Graph/Params has both Primary dock edge + Secondary internal splitter breathing.
    let mut panel = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        insp.wants_seam_breathing(),
        "docked Studio with idle seams must enable lightweight seam breathing"
    );
    let baseline = panel.pixels.clone();
    let dock_crest_y = 11 * panel.width as usize;
    let dock_a_t0 = (panel.pixels[dock_crest_y + 640] >> 24) & 0xFF;

    let sp_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Graph,
                    ..
                }
            )
            .then_some(*r)
        })
        .expect("graph splitter");
    let (ox, oy) = panel.origin.expect("drawer origin");
    let sp_x = (sp_rect.x + sp_rect.w / 2).saturating_sub(ox) as usize;
    let sp_y = (sp_rect.y + sp_rect.h / 2).saturating_sub(oy) as usize;
    let sp_a_t0 = (panel.pixels[sp_y * panel.width as usize + sp_x] >> 24) & 0xFF;

    // 2. Peak inhale (t = 2.0s) softly lifts both Primary dock edge & Secondary splitter
    //    while preserving Primary > Secondary luminance hierarchy.
    let dirty = insp.render_seam_breathing_only(&mut panel, 2.0);
    assert!(
        dirty.is_some(),
        "seam breathing pass must return dirty row band"
    );
    let dock_a_peak = (panel.pixels[dock_crest_y + 640] >> 24) & 0xFF;
    let sp_a_peak = (panel.pixels[sp_y * panel.width as usize + sp_x] >> 24) & 0xFF;
    assert!(
        dock_a_peak > dock_a_t0 + 10,
        "outer dock edge must gently inhale ({dock_a_t0} -> {dock_a_peak})"
    );
    assert!(
        sp_a_peak > sp_a_t0 + 8,
        "internal splitter must gently inhale ({sp_a_t0} -> {sp_a_peak})"
    );
    assert!(
        dock_a_peak > sp_a_peak,
        "primary outer dock edge ({dock_a_peak}) must stay richer than secondary internal splitter ({sp_a_peak})"
    );

    // 3. Full 4.0s exhale returns bit-identically to baseline (zero cumulative blend drift!).
    let _ = insp.render_seam_breathing_only(&mut panel, 4.0);
    assert_eq!(
        panel.pixels, baseline,
        "restoring cached seam patches must eliminate cumulative alpha drift"
    );

    // 4. Collapsed inner pane edge & soft chevron also breathe smoothly with zero drift.
    insp.set_splitter_collapse(SplitterKind::Graph, crate::inspector::PaneCollapse::Second);
    info.anim_time = 0.0;
    let mut folded = insp.render_panel(&session, &info, 1280, 720, 1);
    let folded_base = folded.pixels.clone();
    let _ = insp.render_seam_breathing_only(&mut folded, 2.0);
    assert_ne!(
        folded.pixels, folded_base,
        "collapsed edge + fold chevron must visibly breathe at peak inhale"
    );
    let _ = insp.render_seam_breathing_only(&mut folded, 4.0);
    assert_eq!(
        folded.pixels, folded_base,
        "collapsed edge + fold chevron must exhale cleanly back to baseline"
    );
}

#[test]
fn docked_outer_resize_edge_magnetically_collapses_and_restores_prior_size() {
    let mut session = make_param_session();
    let info = InspectorFrameInfo {
        title: "mag_collapse".to_owned(),
        backend: "cpu".to_owned(),
        ..Default::default()
    };
    let proto = info.protocol.clone();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Bottom);

    // 1. Bottom dock opens at ~288px on 720p; pulling top edge downward into the
    //    rubber-band zone (< 120px) stays open, then crossing < 72px magnetically
    //    collapses Studio while remembering the comfortable pre-drag height.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let (_, _, _, start_h) = insp.drawer_rect(1280, 720, 1);
    assert!(
        start_h >= 240,
        "expected standard bottom height, got {start_h}"
    );
    let edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Top)).then_some(*r))
        .expect("bottom dock top resize edge");
    let _ = insp.on_mouse_button(
        f64::from(edge.x + edge.w / 2),
        f64::from(edge.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    // Pull into rubber-band zone (~100px raw height): compresses gently, stays open.
    let pull_rubber_y = f64::from(edge.y + 4) + f64::from(start_h.saturating_sub(100));
    let _ = insp.on_cursor_moved(
        f64::from(edge.x + edge.w / 2),
        pull_rubber_y,
        false,
        &mut session,
    );
    assert!(
        insp.is_open(),
        "rubber-band zone must not collapse prematurely"
    );
    let (_, _, _, rubber_h) = insp.drawer_rect(1280, 720, 1);
    assert!(
        (92..120).contains(&rubber_h),
        "rubber-band resistance should smoothly compress below 120px, got {rubber_h}"
    );

    // Continue pulling past 72px threshold -> magnetically collapses Studio!
    let pull_collapse_y = f64::from(edge.y + 4) + f64::from(start_h.saturating_sub(50));
    let _ = insp.on_cursor_moved(
        f64::from(edge.x + edge.w / 2),
        pull_collapse_y,
        false,
        &mut session,
    );
    assert!(
        !insp.is_open(),
        "pulling bottom dock past 72px threshold must magnetically collapse Studio"
    );
    assert!(
        !insp.is_ui_gesture_active(),
        "magnetic collapse must cleanly clear active resize drag"
    );

    // Reopening Studio restores the exact pre-drag comfortable height!
    insp.toggle();
    assert!(insp.is_open());
    let (_, _, _, restored_h) = insp.drawer_rect(1280, 720, 1);
    assert_eq!(
        restored_h, start_h,
        "reopening after magnetic collapse must restore pre-drag height"
    );

    // 2. Right dock pulling past outer edge (< 110px) also magnetically collapses and restores width.
    insp.set_dock(InspectorDock::Right);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let (_, _, start_w, _) = insp.drawer_rect(1280, 720, 1);
    let r_edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Left)).then_some(*r))
        .expect("right dock left resize edge");
    let _ = insp.on_mouse_button(
        f64::from(r_edge.x + 2),
        f64::from(r_edge.y + 120),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_cursor_moved(
        f64::from(r_edge.x + 2) + f64::from(start_w.saturating_sub(80)),
        f64::from(r_edge.y + 120),
        false,
        &mut session,
    );
    assert!(
        !insp.is_open(),
        "pulling right dock past outer edge must magnetically collapse Studio"
    );
    insp.toggle();
    let (_, _, restored_w, _) = insp.drawer_rect(1280, 720, 1);
    assert_eq!(
        restored_w, start_w,
        "reopening right dock must restore comfortable pre-drag width"
    );

    // 3. Dragging inward all the way to the opposite edge stretches smoothly to 100%
    //    full screen (Bottom -> full height, Right -> full width) and can still be dragged back!
    insp.set_dock(InspectorDock::Bottom);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let b_edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Top)).then_some(*r))
        .expect("bottom top resize edge");
    let _ = insp.on_mouse_button(
        f64::from(b_edge.x + b_edge.w / 2),
        f64::from(b_edge.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_cursor_moved(f64::from(b_edge.x + b_edge.w / 2), 4.0, false, &mut session);
    let _ = insp.on_mouse_button(
        f64::from(b_edge.x + b_edge.w / 2),
        4.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let (bx, by, bw, bh) = insp.drawer_rect(1280, 720, 1);
    assert_eq!(
        (bx, by, bw, bh),
        (0, 0, 1280, 720),
        "dragging bottom dock to top of window must reach full 100% screen"
    );
    // Flush full-screen bottom dock still exposes slim top resize handle without covering header buttons.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let flush_top = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Top)).then_some(*r))
        .expect("full-screen bottom dock must retain slim top resize handle");
    assert!(
        flush_top.h <= 4,
        "flush top resize handle must stay slim above header buttons, got h={}",
        flush_top.h
    );

    // Same for Right dock dragged all the way to x = 0 -> exact 100% full width.
    insp.set_dock(InspectorDock::Right);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let rr_edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Left)).then_some(*r))
        .expect("right left resize edge");
    let _ = insp.on_mouse_button(
        f64::from(rr_edge.x + 2),
        f64::from(rr_edge.y + 120),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_cursor_moved(2.0, f64::from(rr_edge.y + 120), false, &mut session);
    let _ = insp.on_mouse_button(
        2.0,
        f64::from(rr_edge.y + 120),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let (_, _, full_rw, full_rh) = insp.drawer_rect(1280, 720, 1);
    assert_eq!(
        (full_rw, full_rh),
        (1280, 720),
        "dragging right dock to left edge must reach full 100% screen"
    );
}
