use super::*;

#[cfg(feature = "documents")]
#[test]
fn inspector_mouse_socket_wire_drag_tab_picker_and_undo_shortcuts() {
    use entelechy_session::Store;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/insp_wire_test/scene.esn");
    let kern = PathBuf::from("/virtual/insp_wire_test/kernels/ops.ent");
    mem.write(
        &kern,
        b"kernel op.gen@1 {\n\
            requires { field.write; }\n\
            output out: Image;\n\
            compute { return vec4(0.3, 0.5, 0.7, 1.0); }\n\
          }\n\
          kernel op.inv@1 {\n\
            requires { field.read; field.write; }\n\
            input src: Image;\n\
            output out: Image;\n\
            compute { let c = sample(src); return vec4(1.0 - c.x, 1.0 - c.y, 1.0 - c.z, 1.0); }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/ops.ent\";\n\
          node gen: op.gen@1 { domain = vec2(8, 8); }\n\
          node inv: op.inv@1 { src <- gen.out; }\n\
          output result <- inv.out;\n",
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
    assert!(session.graph().is_some());

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_graph_mode(GraphLayoutMode::Flow);
    let info = InspectorFrameInfo {
        title: "ops".to_owned(),
        backend: "cpu".to_owned(),
        anim_time: 1.0,
        ..InspectorFrameInfo::default()
    };
    let proto = ProtocolStatus::default();
    let cmd = crate::cmd::CommandPalette::default();

    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let bounds = insp.layout.bounds.expect("panel bounds");
    let (vx, vy, _, _) = insp.graph.viewport();

    // 1. Hovering a port socket yields `InspectorCursor::Crosshair`.
    let gen_out = insp
        .graph
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "gen" && p.port == "out")
        .cloned()
        .expect("gen.out socket");
    let out_in = insp
        .graph
        .local_port_hits()
        .iter()
        .find(|p| p.node_id == "out:result")
        .cloned()
        .expect("out:result socket");

    let gx = f64::from(bounds.x + vx) + f64::from(gen_out.cx);
    let gy = f64::from(bounds.y + vy) + f64::from(gen_out.cy);
    let ox = f64::from(bounds.x + vx) + f64::from(out_in.cx);
    let oy = f64::from(bounds.y + vy) + f64::from(out_in.cy);

    let _ = insp.on_cursor_moved(gx, gy, false, &mut session);
    assert_eq!(insp.cursor_hint(), InspectorCursor::Crosshair);

    // 2. Press left button on `gen.out`, drag onto `out:result`, and release -> commits `.esn`.
    let press = insp.on_mouse_button(
        gx,
        gy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(press, InspectorAction::Consumed);
    assert!(insp.graph.wire_drag().is_some());
    let _ = insp.on_cursor_moved(ox, oy, false, &mut session);
    let rel = insp.on_mouse_button(
        ox,
        oy,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(
        matches!(
            rel,
            InspectorAction::GraphEdited {
                committed: true,
                ..
            }
        ),
        "releasing snapped wire must emit committed GraphEdited action: {rel:?}"
    );
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output result <- gen.out;")
    );

    // 3. `Ctrl+Z` via `on_graph_shortcut` undoes the rewire cleanly.
    let undo_act = insp
        .on_graph_shortcut("z", false, true, &mut session)
        .expect("ctrl+z handled");
    assert!(matches!(
        undo_act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("output result <- inv.out;")
    );

    // 4. `Tab` opens the Node Picker, typing filters it, and `Enter` places a node!
    let tab_act = insp
        .on_graph_shortcut("Tab", false, false, &mut session)
        .expect("tab handled");
    assert_eq!(tab_act, InspectorAction::Consumed);
    assert!(insp.wants_keyboard());
    let _ = insp.on_key_ext("g", Some("g"), false, false, &mut session, &cmd, None);
    let _ = insp.on_key_ext("e", Some("e"), false, false, &mut session, &cmd, None);
    let _ = insp.on_key_ext("n", Some("n"), false, false, &mut session, &cmd, None);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let enter_act = insp.on_key_ext("Enter", None, false, false, &mut session, &cmd, None);
    assert!(
        matches!(
            enter_act,
            InspectorAction::GraphEdited {
                committed: true,
                ..
            }
        ),
        "picking a zero-input source kernel from Tab picker must commit immediately: {enter_act:?}"
    );
    assert!(
        session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "gen_2"),
        "expected newly spawned `gen_2` node"
    );

    // 5. `Delete` shortcut removes the newly selected `gen_2` node cleanly.
    let del_act = insp
        .on_graph_shortcut("Delete", false, false, &mut session)
        .expect("delete handled");
    assert!(matches!(
        del_act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(
        !session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "gen_2")
    );

    // 6. `Space` + left-drag pans canvas cleanly; `Ctrl+A` selects all; `F` focuses selection.
    let cam_before = insp.graph.camera_center();
    insp.set_space_held(true);
    let cx = f64::from(bounds.x + vx + 10);
    let cy = f64::from(bounds.y + vy + 10);
    let _ = insp.on_mouse_button(
        cx,
        cy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_cursor_moved(cx + 32.0, cy + 18.0, false, &mut session);
    let _ = insp.on_mouse_button(
        cx + 32.0,
        cy + 18.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    insp.set_space_held(false);
    let cam_after = insp.graph.camera_center();
    assert!(
        (cam_after.0 - cam_before.0).abs() > 1.0,
        "Space+Left-drag must pan graph camera"
    );

    let sel_all = insp
        .on_graph_shortcut("a", false, true, &mut session)
        .expect("ctrl+a handled");
    assert_eq!(sel_all, InspectorAction::Consumed);
    assert!(insp.graph.selected_set().len() >= 3);
    let focus = insp
        .on_graph_shortcut("f", false, false, &mut session)
        .expect("f focus handled");
    assert_eq!(focus, InspectorAction::Consumed);
}

#[cfg(feature = "documents")]
#[test]
fn inspector_edits_and_promotes_node_literal_params_end_to_end() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/node_lit_param_ui/scene.esn");
    let kern = PathBuf::from("/virtual/node_lit_param_ui/kernels/k.ent");
    mem.write(
        &kern,
        b"kernel lit.k@1 {\n\
          requires { field.write; }\n\
          param gain: Float = 1.0;\n\
          param enabled: Bool = true;\n\
          param tint: Vec3 = vec3(0.2, 0.6, 0.9);\n\
          output out: Image;\n\
          compute {\n\
              if !enabled { return vec4(0.0, 0.0, 0.0, 1.0); }\n\
              return vec4(tint * gain, 1.0);\n\
          }\n\
        }\n",
    )
    .unwrap();
    // Only `gain` is bound to a scene param; `enabled` and `tint` stay node-local defaults.
    mem.write(
        &root,
        b"use \"kernels/k.ent\";\n\
          param gain: Float = 1.0;\n\
          node n: lit.k@1 { domain = vec2(4, 4); gain = gain; }\n\
          output main <- n.out;\n",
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
    assert!(session.graph().is_some());

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.graph.select(Some("n".to_owned()));
    let info = InspectorFrameInfo {
        title: "lit".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let proto = ProtocolStatus::default();
    let cmd = crate::cmd::CommandPalette::default();
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);

    // 1. Click node-local bool toggle for `enabled` -> commits `enabled = false;` into `.esn`.
    let bool_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamToggleBool { node, name } if node == "n" && name == "enabled" => {
                Some(*r)
            }
            _ => None,
        })
        .expect("NodeParamToggleBool hit rect for n.enabled");
    let act = insp.on_mouse_button(
        f64::from(bool_rect.x + 6),
        f64::from(bool_rect.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(
        act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(session.scene_text().unwrap().contains("enabled = false;"));

    // 2. Click node-local vector chip `tint.x` (no drag) -> opens inline edit box, type `0.85` + Enter.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let tint_x_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamScrub {
                node,
                name,
                component: Some(0),
            } if node == "n" && name == "tint" => Some(*r),
            _ => None,
        })
        .expect("NodeParamScrub hit rect for n.tint.x");
    let tx = f64::from(tint_x_rect.x + 6);
    let ty = f64::from(tint_x_rect.y + 4);
    let _ = insp.on_mouse_button(
        tx,
        ty,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        tx,
        ty,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(insp.wants_keyboard());
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &cmd, None);
    for ch in ["0", ".", "8", "5"] {
        let _ = insp.on_key_ext(ch, Some(ch), false, false, &mut session, &cmd, None);
    }
    let enter = insp.on_key_ext("Enter", None, false, false, &mut session, &cmd, None);
    assert!(matches!(
        enter,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("tint = vec3(0.85, 0.6, 0.9);"),
        "expected inline node param edit in .esn, got:\n{}",
        session.scene_text().unwrap()
    );

    // 3. Click `[↑]` Promote button on `n.enabled` -> moves `enabled` to live scene `GraphParam`!
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let prom_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamPromote { node, name, .. } if node == "n" && name == "enabled" => {
                Some(*r)
            }
            _ => None,
        })
        .expect("NodeParamPromote hit rect for n.enabled");
    let prom_act = insp.on_mouse_button(
        f64::from(prom_rect.x + 4),
        f64::from(prom_rect.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(
        prom_act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    let txt = session.scene_text().unwrap();
    assert!(txt.contains("param enabled: Bool = false;"));
    assert!(txt.contains("enabled = enabled;"));

    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ParamToggleBool(n) if n == "enabled")),
        "promoted param must immediately appear as a live 60 FPS scene ParamToggleBool"
    );
}

#[test]
fn touch_mode_expands_hit_targets_pans_on_empty_drag_pinches_and_adapts_portrait() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.graph.set_mode(GraphLayoutMode::Flow);
    insp.set_touch_mode(true);
    let info = InspectorFrameInfo {
        title: "touch".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let proto = ProtocolStatus::default();

    // 1. Portrait mobile viewport (390x844 @ 2x) auto-folds params pane so full width goes to graph.
    let _ = insp.render_panel(&session, &info, 780, 1688, 2);
    assert!(
        insp.is_graph_params_collapsed(),
        "narrow portrait touch viewport should auto-fold params rail for breathing room"
    );
    let bounds = insp.layout.bounds.expect("drawer bounds");
    assert!(
        bounds.h >= 860,
        "portrait bottom drawer should open taller (~54% of height), got {}",
        bounds.h
    );

    // 2. Expanded touch port radius hits at 14 logical px (outside desktop 8.5px radius).
    let (vx, vy, _, _) = insp.graph.viewport();
    let port = insp
        .graph
        .local_port_hits()
        .first()
        .cloned()
        .expect("rendered flow port");
    let offset_lx = vx + (port.cx as u32) + 28; // 14 logical px at 2x scale
    let offset_ly = vy + (port.cy as u32);
    assert!(
        insp.graph.hit_test_port(offset_lx, offset_ly, 2).is_some(),
        "touch mode must hit port socket at 14 logical px offset"
    );
    insp.set_touch_mode(false);
    assert!(
        insp.graph.hit_test_port(offset_lx, offset_ly, 2).is_none(),
        "desktop mouse mode must keep crisp 8.5 logical px port radius"
    );
    insp.set_touch_mode(true);

    // 3. Single-finger drag on empty canvas pans cleanly in touch mode (no marquee box select).
    let cam0 = insp.graph.camera_center();
    let ex = f64::from(bounds.x + vx + 8);
    let ey = f64::from(bounds.y + vy + 8);
    let _ = insp.on_mouse_button(
        ex,
        ey,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(insp.graph.box_select().is_none());
    let _ = insp.on_cursor_moved(ex + 40.0, ey + 24.0, false, &mut session);
    let _ = insp.on_mouse_button(
        ex + 40.0,
        ey + 24.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let cam1 = insp.graph.camera_center();
    assert!(
        (cam1.0 - cam0.0).abs() > 1.0,
        "single-finger empty drag in touch mode must pan graph camera"
    );

    // 4. Two-finger continuous pan & pinch-zoom APIs move camera & zoom smoothly.
    let zoom0 = insp.graph.zoom();
    assert!(insp.pan_graph_by(24.0, -18.0));
    assert!(insp.zoom_graph_by(ex + 120.0, ey + 120.0, 1.35));
    assert!(
        insp.graph.zoom() > zoom0 * 1.25,
        "pinch-zoom factor 1.35 must scale graph zoom continuously"
    );
}

#[cfg(feature = "documents")]
#[test]
fn collapsed_studio_captures_ai_compose_for_ctrl_z_and_surfaces_kernel_docs() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/ai_co_create_ui/scene.esn");
    let kern = PathBuf::from("/virtual/ai_co_create_ui/kernels/fx.ent");
    mem.write(
        &kern,
        b"/// Generates a crisp studio test plate.\n\
          kernel co.plate@1 {\n\
              requires { field.write; }\n\
              output out: Image;\n\
              compute { return vec4(0.2, 0.4, 0.8, 1.0); }\n\
          }\n\
          /// Applies a subtle warm boost.\n\
          kernel co.warm@1 {\n\
              requires { field.read; field.write; }\n\
              input src: Image;\n\
              output out: Image;\n\
              compute { return sample(src) * vec4(1.1, 1.0, 0.9, 1.0); }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/fx.ent\";\n\
          node plate: co.plate@1 { domain = vec2(8, 8); }\n\
          output main <- plate.out;\n",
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
    assert!(session.graph().is_some());

    // Start with Studio COLLAPSED into the corner pill (typical user flow while talking to AI).
    let mut insp = Inspector::default();
    assert!(!insp.is_open());
    let info = InspectorFrameInfo {
        title: "co".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(!insp.graph.can_undo());

    // AI composes a new `warm` node over Creation Protocol while Studio stays collapsed!
    let prev = session.act_for(entelechy_session::Origin::Protocol("mcp".into()));
    use entelechy_session::scene_edit::{Edit, StatementKind, Target};
    let _ = session
        .apply_scene_edits(&[
            Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: "warm".to_owned(),
                },
                text: Some("node warm: co.warm@1 { src <- plate.out; }".to_owned()),
            },
            Edit {
                target: Target::Statement {
                    kind: StatementKind::Output,
                    name: "main".to_owned(),
                },
                text: Some("output main <- warm.out;".to_owned()),
            },
        ])
        .expect("ai protocol compose");
    let _ = session.act_for(prev);

    // Next collapsed pill render automatically records the AI compose into shared Undo.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        insp.graph.can_undo(),
        "collapsed Studio must observe AI compose into shared Undo stack"
    );
    assert!(
        insp.graph
            .undo_summary()
            .is_some_and(|s| s.contains("ai compose") && s.contains("+warm"))
    );

    // Open GRAPH tab, inspect & hover `warm`: doc surfaces in both Inspector detail & bottom Hint bar!
    insp.open_tab(InspectorTab::Graph);
    insp.graph.select(Some("warm".to_owned()));
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let cv_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas rect");
    insp.hover_pos = Some((cv_rect.x + 12, cv_rect.y + 12));
    insp.graph.set_hovered(Some("warm".to_owned()));
    let detail = insp.graph.inspect_node(&session, "warm", &[]).unwrap();
    assert_eq!(detail.doc.as_deref(), Some("Applies a subtle warm boost."));
    let hint = insp.resolve_footer_hint(&session, &info);
    assert!(
        hint.detail.contains("Applies a subtle warm boost."),
        "hovering a documented node must surface its `///` doc in bottom Hint bar, got `{}`",
        hint.detail
    );

    // Press Ctrl+Z in GRAPH tab -> reverts the AI compose cleanly!
    let undo_act = insp
        .on_graph_shortcut("z", false, true, &mut session)
        .expect("ctrl+z handled");
    assert!(matches!(
        undo_act,
        InspectorAction::GraphEdited {
            committed: true,
            ref summary
        } if summary.contains("ai compose") && summary.contains("+warm")
    ));
    assert!(
        !session
            .graph()
            .unwrap()
            .nodes
            .iter()
            .any(|n| &*n.id.0 == "warm"),
        "Ctrl+Z must revert AI-composed `warm` node"
    );
}

#[cfg(feature = "documents")]
#[test]
fn abi_driven_tool_pane_unlocks_for_interactive_nodes_with_swatches_steppers_and_state_reset() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/tool_pane_ui/scene.esn");
    let kern = PathBuf::from("/virtual/tool_pane_ui/kernels/tool.ent");
    mem.write(
        &kern,
        b"type BrushTool = enum { Brush, Eraser, Line, Fill };\n\
          /// Pure non-interactive blank canvas generator.\n\
          kernel tl.blank@1 {\n\
              requires { field.write; }\n\
              output out: Image;\n\
              compute { return vec4(0.0, 0.0, 0.0, 0.0); }\n\
          }\n\
          /// Interactive pixel brush reading pointer + state.\n\
          @tool(category = \"pixel\")\n\
          kernel tl.brush@1 {\n\
              requires { field.read; field.write; input.read; }\n\
              input prev: Image;\n\
              @param(widget = \"icons\")\n\
              param tool: BrushTool = BrushTool.Brush;\n\
              @param(min = 1, max = 3, step = 1)\n\
              param brush_px: Int = 2;\n\
              @color\n\
              param hue_rgb: Vec3 = vec3(1.0, 0.9, 0.38);\n\
              param mirror_x: Bool = true;\n\
              output out: Image;\n\
              compute {\n\
                  let c = sample(prev);\n\
                  if !pointer_down() { return c; }\n\
                  return if tool == BrushTool.Eraser { vec4(0.0, 0.0, 0.0, 0.0) } else { vec4(hue_rgb, 1.0) };\n\
              }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/tool.ent\";\n\
          node blank: tl.blank@1 { domain = vec2(8, 8); }\n\
          node brush: tl.brush@1 { prev <~ brush.out from blank.out; }\n\
          output main <- brush.out;\n",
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
    assert!(session.graph().is_some());

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo {
        title: "tool".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let proto = ProtocolStatus::default();

    // 1. Selecting pure non-interactive node `blank` keeps `[params | kernel]` (no `[tool]`).
    insp.graph.select(Some("blank".to_owned()));
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SetGraphPane(GraphPaneMode::Tool))),
        "non-tool node must not expose the optional TOOL tab"
    );

    // 2. Selecting `@tool` node `brush` unlocks `[params | tool | kernel]`!
    insp.graph.select(Some("brush".to_owned()));
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let detail = insp.graph.inspect_node(&session, "brush", &[]).unwrap();
    assert!(detail.tool_annotated);
    assert_eq!(detail.tool_category.as_deref(), Some("pixel"));

    let tool_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SetGraphPane(GraphPaneMode::Tool)).then_some(*r))
        .expect("interactive tool node must expose [tool] tab");
    let _ = insp.on_mouse_button(
        f64::from(tool_btn.x + 6),
        f64::from(tool_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(insp.graph_pane_mode(), GraphPaneMode::Tool);

    // 3. TOOL pane renders icon buttons from `enum BrushTool` + `@param(widget = "icons")`!
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let fill_icon = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamSetInt {
                node,
                name,
                value: 3,
                label,
            } if node == "brush" && name == "tool" && label == "Fill" => Some(*r),
            _ => None,
        })
        .expect("enum `Fill` icon button for brush.tool");
    let fill_act = insp.on_mouse_button(
        f64::from(fill_icon.x + 4),
        f64::from(fill_icon.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(
        fill_act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(session.scene_text().unwrap().contains("tool = 3;"));

    // 4. Bounded Int [+] stepper respects `@param(min = 1, max = 3, step = 1)` clamping!
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let step_inc = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamStepInt {
                node,
                name,
                delta: 1,
                min: Some(1),
                max: Some(3),
            } if node == "brush" && name == "brush_px" => Some(*r),
            _ => None,
        })
        .expect("bounded Int [+] stepper for brush.brush_px");
    let _ = insp.on_mouse_button(
        f64::from(step_inc.x + 4),
        f64::from(step_inc.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(session.scene_text().unwrap().contains("brush_px = 3;"));
    // Clicking + again clamps cleanly at max = 3!
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let _ = insp.on_mouse_button(
        f64::from(step_inc.x + 4),
        f64::from(step_inc.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(session.scene_text().unwrap().contains("brush_px = 3;"));

    // 5. `@color` unlocks the 12-color swatch deck even on a param named `hue_rgb`!
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let swatch = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeParamSetColor { node, name, rgb }
                if node == "brush" && name == "hue_rgb" && *rgb == [64, 224, 248] =>
            {
                Some(*r)
            }
            _ => None,
        })
        .expect("Electric Cyan swatch for `@color` param brush.hue_rgb");
    let col_act = insp.on_mouse_button(
        f64::from(swatch.x + 4),
        f64::from(swatch.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(
        col_act,
        InspectorAction::GraphEdited {
            committed: true,
            ..
        }
    ));
    assert!(session.scene_text().unwrap().contains("hue_rgb = vec3("));

    // 6. One-click [reset] clears committed `<~` state of `brush`.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let reset_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::NodeResetState { node, .. } if node == "brush" => Some(*r),
            _ => None,
        })
        .expect("one-click [reset] state button for stateful brush node");
    let rst_act = insp.on_mouse_button(
        f64::from(reset_btn.x + 4),
        f64::from(reset_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(
        rst_act,
        InspectorAction::GraphEdited {
            committed: false,
            ref summary
        } if summary.contains("reset state of `brush`")
    ));
}

#[test]
fn internal_kernels_hidden_and_tool_solo_button_actions_work() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/solo_test/scene.esn");
    mem.write(
        &PathBuf::from("/virtual/solo_test/kernels/tools.ent"),
        br#"
@internal
kernel demo.helper_zeros@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
}

@tool(category = "pixel")
kernel demo.pro_brush@1 {
    requires { field.read; field.write; input.read; }
    input prev: Image;
    @param(widget = "button", icon = "undo")
    param undo: Int = 0;
    @param(widget = "button", icon = "fit")
    param fit_view: Int = 0;
    output result: Image;
    compute { return sample(prev); }
}
"#,
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/solo_test/sub.esn"),
        br#"
use "kernels/tools.ent";
node a: demo.helper_zeros@1 { domain = 1; }
node b: demo.helper_zeros@1 { domain = 1; }
node c: demo.helper_zeros@1 { domain = 1; }
output out <- c.result;
"#,
    )
    .unwrap();
    mem.write(
        &root,
        br#"
use "kernels/tools.ent";
param undo: Int = 0;
param fit_view: Int = 0;
node bg: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(4, 4);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
node sys: graph "sub.esn" {}
node paint: demo.pro_brush@1 {
    prev <~ paint.result from bg.result;
    undo = undo;
    fit_view = fit_view;
}
output picture <- paint.result;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "solo test scene failed: {events:?}"
    );

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo::default();
    let proto = ProtocolStatus::default();
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);

    // 1. Explicit dotted subgraph `sys.*` (>=3 nodes) auto-folds into one card even on a small scene.
    assert!(
        insp.graph.has_collapsed_groups(),
        "dotted subgraph sys.* must auto-fold cleanly on initial scene load"
    );

    // 2. `@internal` kernels must never appear inside the Node Picker.
    insp.graph.open_picker_centered(&session);
    {
        let picker = insp.graph.picker_mut().expect("picker open");
        picker.insert_text("helper_zeros");
        assert_eq!(
            picker.match_count(),
            0,
            "@internal demo.helper_zeros@1 must be hidden from Node Picker"
        );
    }
    insp.graph.close_picker();
    insp.graph.open_picker_centered(&session);
    {
        let picker = insp.graph.picker_mut().expect("picker open");
        picker.insert_text("pro_brush");
        assert_eq!(
            picker.match_count(),
            1,
            "non-@internal demo.pro_brush@1 must appear in Node Picker"
        );
    }
    insp.graph.close_picker();

    // 3. Selecting `@tool` node auto-focuses `GraphPaneMode::Tool`!
    let sel_act = insp.handle_hit_for_test_select(&mut session, "paint", &proto);
    assert_eq!(sel_act, InspectorAction::Consumed);
    assert_eq!(insp.graph_pane_mode(), GraphPaneMode::Tool);

    // 4. `@param(widget = "button")` renders clickable action trigger incrementing `undo` by +1!
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);
    let undo_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamStepInt {
                name,
                delta: 1,
                min: None,
                max: None,
            } if name == "undo" => Some(*r),
            _ => None,
        })
        .expect("declarative @param(widget = \"button\") trigger for undo");
    let act = insp.on_mouse_button(
        f64::from(undo_btn.x + 6),
        f64::from(undo_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        act,
        InspectorAction::ParamChanged {
            name: "undo".to_owned(),
            value: Value::Int(1)
        }
    );

    // 5. Clicking `[solo]` collapses Graph Canvas into a sleek 246px Right-docked Tool Palette!
    let solo_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleGraphCanvasSolo).then_some(*r))
        .expect("[solo] button in TOOL mode strip");
    let _ = insp.on_mouse_button(
        f64::from(solo_btn.x + 6),
        f64::from(solo_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(insp.is_graph_canvas_solo());
    assert_eq!(insp.dock(), InspectorDock::Right);
    let (_, _, solo_w, _) = insp.drawer_rect(1280, 760, 1);
    assert_eq!(solo_w, 246);
    // Toggling off restores Bottom dock cleanly!
    insp.toggle_graph_canvas_solo();
    assert!(!insp.is_graph_canvas_solo());
    assert_eq!(insp.dock(), InspectorDock::Bottom);
}

#[test]
fn folded_tool_subgraph_exposes_tool_pane_clean_sockets_and_wire_splicing() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/grp_tool/scene.esn");
    mem.write(
        &PathBuf::from("/virtual/grp_tool/kernels/lib.ent"),
        br#"
@internal
kernel g.helper@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
}

@internal
@tool(category = "pixel")
kernel g.paint_core@1 {
    requires { field.read; field.write; input.read; }
    input prev: Image;
    input helper_a: Rows<Int>;
    input helper_b: Rows<Int>;
    @param(widget = "button", icon = "undo")
    param undo: Int = 0;
    output preview: Image;
    output canvas: Image;
    compute {
        let _ = at(helper_a, 0) + at(helper_b, 0) + undo;
        let c = sample(prev);
        return { preview: c, canvas: c };
    }
}

kernel g.fx@1 {
    requires { field.read; field.write; }
    input src: Image;
    output result: Image;
    compute { return sample(src); }
}
"#,
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/grp_tool/kernels/paint_sub.esn"),
        br#"
use "lib.ent";
input canvas: Image;
param undo: Int = 0;
node h1: g.helper@1 { domain = 1; }
node h2: g.helper@1 { domain = 1; }
node core: g.paint_core@1 {
    prev <~ core.canvas from canvas;
    helper_a <- h1.result;
    helper_b <- h2.result;
    undo = undo;
}
output preview <- core.preview;
output canvas <- core.canvas;
"#,
    )
    .unwrap();
    mem.write(
        &root,
        br#"
use "kernels/lib.ent";
param undo: Int = 0;
node bg: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
node paint: graph "kernels/paint_sub.esn" {
    canvas <- bg.result;
    undo = undo;
}
node fx: g.fx@1 {
    src <- paint.preview;
}
node extra: g.fx@1 {
    src <- bg.result;
}
output picture <- fx.result;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "grp_tool scene failed: {events:?}"
    );

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo::default();
    let proto = ProtocolStatus::default();
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);

    // 1. Folded subgraph `grp:paint` surfaces `@tool`, button metadata, and clean boundary ports!
    let detail = insp
        .graph
        .inspect_node(&session, "grp:paint", &[])
        .expect("grp:paint folded card");
    assert!(
        detail.tool_annotated,
        "folded subgraph must surface child @tool"
    );
    assert_eq!(detail.tool_category.as_deref(), Some("pixel"));
    assert!(detail.param_ui_meta.contains_key("undo"));
    assert_eq!(detail.inputs.len(), 1);
    assert_eq!(detail.inputs[0].0, "canvas");
    assert!(detail.outputs.iter().any(|o| o.starts_with("preview:")));
    assert!(detail.outputs.iter().any(|o| o.starts_with("canvas:")));

    // 2. Selecting `grp:paint` auto-focuses `GraphPaneMode::Tool`!
    let _ = insp.handle_hit_for_test_select(&mut session, "grp:paint", &proto);
    assert_eq!(insp.graph_pane_mode(), GraphPaneMode::Tool);

    // 3. Wiring directly from `grp:paint.canvas` into `extra.src` writes `src <- paint.canvas;`!
    let wire_out = insp
        .graph
        .connect_ports(&mut session, "grp:paint", "canvas", "extra", "src");
    assert!(matches!(
        wire_out,
        crate::graph_canvas::GraphEditOutcome::Committed { .. }
    ));
    assert!(
        session
            .scene_text()
            .unwrap()
            .contains("src <- paint.canvas;")
    );
}

#[test]
fn live_palette_and_toolbox_fields_drive_dynamic_tool_panel_and_hot_swap() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/lego_paint/scene.esn");
    mem.write(
        &PathBuf::from("/virtual/lego_paint/kernels/lego.ent"),
        br#"
struct Slot { kind: Int; icon: Int; size: Int; flags: Int; }

kernel pal.three@1 {
    requires { field.write; }
    output result: Rows<Vec4>;
    compute {
        let i = element();
        return match i {
            0 => vec4(1.0, 0.0, 0.0, 1.0),
            1 => vec4(0.0, 1.0, 0.0, 1.0),
            _ => vec4(0.0, 0.0, 1.0, 1.0),
        };
    }
}

kernel pal.four@1 {
    requires { field.write; }
    output result: Rows<Vec4>;
    compute {
        let i = element();
        let v = float(i + 1) / 4.0;
        return vec4(v * 0.5, v, v * 0.2, 1.0);
    }
}

kernel kit.two@1 {
    requires { field.write; }
    output result: Rows<Slot>;
    compute {
        let i = element();
        return if i == 0 {
            Slot { kind: 0, icon: 0, size: 2, flags: 0 }
        } else {
            Slot { kind: 7, icon: 7, size: 0, flags: 0 }
        };
    }
}

kernel kit.three@1 {
    requires { field.write; }
    output result: Rows<Slot>;
    compute {
        let i = element();
        return match i {
            0 => Slot { kind: 0, icon: 0, size: 0, flags: 0 },
            1 => Slot { kind: 1, icon: 1, size: 0, flags: 0 },
            _ => Slot { kind: 3, icon: 3, size: 0, flags: 1 },
        };
    }
}

@tool(category = "pixel")
kernel lego.paint@1 {
    requires { field.read; field.write; }
    input canvas: Image;
    @palette(param = "color_idx")
    input palette: Rows<Vec4>;
    @toolbox(param = "tool_slot")
    input tools: Rows<Slot>;
    param tool_slot: Int = 0;
    param color_idx: Int = 0;
    output result: Image;
    compute {
        let _ = at(tools, clamp(tool_slot, 0, max(count(tools) - 1, 0)));
        let c = at(palette, clamp(color_idx, 0, max(count(palette) - 1, 0)));
        return mix(sample(canvas), c, 0.5);
    }
}
"#,
    )
    .unwrap();
    mem.write(
        &root,
        br#"
use "kernels/lego.ent";
param tool_slot: Int = 0;
param color_idx: Int = 0;
node bg: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(4, 4);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
node pal: pal.three@1 { domain = 3; }
node tools: kit.two@1 { domain = 2; }
node paint: lego.paint@1 {
    canvas <- bg.result;
    palette <- pal.result;
    tools <- tools.result;
    tool_slot = tool_slot;
    color_idx = color_idx;
}
output picture <- paint.result;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem.clone(), &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "lego scene failed: {events:?}");
    session.evaluate(&Default::default()).unwrap();

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo::default();
    let proto = ProtocolStatus::default();
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);
    let _ = insp.handle_hit_for_test_select(&mut session, "paint", &proto);
    assert_eq!(insp.graph_pane_mode(), GraphPaneMode::Tool);
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);

    // 1. Dynamically renders EXACTLY 2 tool icons (`Brush 2px`, `Fill`) and 3 palette swatches!
    let tool_hits: Vec<(i32, String)> = insp
        .layout
        .hits
        .iter()
        .filter_map(|(_, t)| match t {
            HitTarget::ParamSetInt { name, value, label } if name == "tool_slot" => {
                Some((*value, label.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(tool_hits.len(), 2);
    assert_eq!(tool_hits[0], (0, "Brush 2px".to_owned()));
    assert_eq!(tool_hits[1], (1, "Fill".to_owned()));

    let pal_hits: Vec<i32> = insp
        .layout
        .hits
        .iter()
        .filter_map(|(_, t)| match t {
            HitTarget::ParamSetInt { name, value, .. } if name == "color_idx" => Some(*value),
            _ => None,
        })
        .collect();
    assert_eq!(pal_hits, vec![0, 1, 2]);

    // Clicking tool #1 (`Fill`) sets `tool_slot = 1`!
    let fill_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamSetInt { name, value: 1, .. } if name == "tool_slot" => Some(*r),
            _ => None,
        })
        .expect("dynamic Fill icon");
    let act = insp.on_mouse_button(
        f64::from(fill_rect.x + 4),
        f64::from(fill_rect.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        act,
        InspectorAction::ParamChanged {
            name: "tool_slot".to_owned(),
            value: Value::Int(1)
        }
    );

    // 2. Hot-swap upstream palette (3 -> 4 colors) and tools (2 -> 3 tools)!
    mem.write(
        &root,
        br#"
use "kernels/lego.ent";
param tool_slot: Int = 0;
param color_idx: Int = 0;
node bg: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(4, 4);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
node pal: pal.four@1 { domain = 4; }
node tools: kit.three@1 { domain = 3; }
node paint: lego.paint@1 {
    canvas <- bg.result;
    palette <- pal.result;
    tools <- tools.result;
    tool_slot = tool_slot;
    color_idx = color_idx;
}
output picture <- paint.result;
"#,
    )
    .unwrap();
    let _ = session.sync();
    session.evaluate(&Default::default()).unwrap();
    let _ = insp.render_panel(&session, &info, 1280, 760, 1);

    let tool_hits2: Vec<(i32, String)> = insp
        .layout
        .hits
        .iter()
        .filter_map(|(_, t)| match t {
            HitTarget::ParamSetInt { name, value, label } if name == "tool_slot" => {
                Some((*value, label.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(tool_hits2.len(), 3);
    assert_eq!(tool_hits2[0].1, "Brush");
    assert_eq!(tool_hits2[1].1, "Eraser");
    assert_eq!(tool_hits2[2].1, "Rect");

    let pal_hits2: Vec<i32> = insp
        .layout
        .hits
        .iter()
        .filter_map(|(_, t)| match t {
            HitTarget::ParamSetInt { name, value, .. } if name == "color_idx" => Some(*value),
            _ => None,
        })
        .collect();
    assert_eq!(pal_hits2, vec![0, 1, 2, 3]);
}

impl Inspector {
    #[cfg(test)]
    fn handle_hit_for_test_select(
        &mut self,
        session: &mut Session,
        node_id: &str,
        _proto: &ProtocolStatus,
    ) -> InspectorAction {
        self.auto_focus_tool_for_node(session, node_id);
        self.graph.select(Some(node_id.to_owned()));
        self.bump();
        InspectorAction::Consumed
    }
}
