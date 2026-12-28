use super::*;

#[test]
fn session_agent_mentions_autocomplete_and_cjk_bubbles_render_cleanly() {
    use crate::cmd::{CommandPalette, parse_agent_mention};
    use entelechy_stage::Play;

    // 1. Parsing `@agent`, `@<name>`, direct CJK `@...`, and `#N` vs `#RRGGBB`.
    let m1 = parse_agent_mention("@gemini 把 #1 区域改成 #FF8800 暖色").expect("parsed");
    assert_eq!(m1.target, "gemini");
    assert_eq!(m1.explicit_strokes, vec![1]);
    let m2 = parse_agent_mention("@把火焰边缘调柔和").expect("direct cjk mention");
    assert_eq!(m2.target, "agent");
    assert_eq!(m2.text, "把火焰边缘调柔和");
    let m3 = parse_agent_mention("@agent").expect("bare @agent");
    assert_eq!(m3.target, "agent");
    assert!(m3.text.is_empty());
    assert!(parse_agent_mention("param gain 2.0").is_none());

    // 2. Autocomplete lists online resident agents and hides once prose begins.
    let session = make_param_session();
    let palette = CommandPalette::default();
    let online = vec!["gemini".to_owned(), "claude".to_owned()];
    let sugs = palette.suggest_with_agents("@", &session, &online);
    assert!(
        sugs.iter()
            .any(|s| s.completion.as_deref() == Some("@gemini "))
    );
    assert!(
        sugs.iter()
            .any(|s| s.completion.as_deref() == Some("@claude "))
    );
    assert!(
        sugs.iter()
            .any(|s| s.completion.as_deref() == Some("@agent "))
    );
    assert!(
        palette
            .suggest_with_agents("@gemini 把火调大", &session, &online)
            .is_empty(),
        "popup must disappear once sentence begins"
    );

    // 3. CJK wide-column wrapping respects 2-column width per ideograph.
    let wrapped = wrap_text_cols("让这个8bit火焰粒子更有层次感", 12, "");
    assert!(wrapped.len() >= 2);
    for line in &wrapped {
        assert!(
            hud::str_display_cols(line) <= 12,
            "wrapped line `{line}` exceeded 12 display cols"
        );
    }

    // 4. Full SESSION render with online agent presence, Atom Pen chip, and CJK bubbles.
    let mut play = Play::new(|| 10.0);
    play.set_selected_node(Some("n".into()));
    let h = play.push_human_mention(
        "gemini",
        "把圈出的区域 #1 调暖一点",
        vec![1],
        Some("main".into()),
    );
    play.attention_mut()
        .update_mention(
            Some(h.id),
            Some(entelechy_stage::attention::MentionStatus::Working),
            Some("gemini"),
            Some("ok: observed 2 doc(s) · 0.90ms\nworking: writing kernels/fire.ent (420c)\n> let glow = vec3(1.0, 0.55, 0.12);"),
            None,
            10.5,
        )
        .unwrap();

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Session);
    insp.push_protocol_event("status", "@gemini", "", true, "loaded ok", 0.3);
    insp.sync_mentions(play.attention().mentions());
    // Newly arrived active mention auto-opens the live streaming workbench in the right pane.
    assert_eq!(insp.session_ui.selected_mention, Some(h.id));
    let working_info = InspectorFrameInfo {
        title: "fire_8bit".into(),
        backend: "gpu".into(),
        protocol: ProtocolStatus {
            serving: true,
            listen_addr: Some("127.0.0.1:7788".into()),
            stdio: true,
            online_agents: vec!["gemini".into()],
            busy_agent: Some("gemini".into()),
            busy_progress: Some("working: writing kernels/fire.ent (420c)".into()),
            busy_elapsed_s: Some(4),
            ..Default::default()
        },
        active_strokes: vec![1],
        selected_node: Some("n".into()),
        mentions: play.attention().mentions().iter().cloned().collect(),
        host_now: 14.2,
        ..Default::default()
    };
    let working_panel = insp.render_panel(&session, &working_info, 960, 540, 2);
    assert!(working_panel.width > 0 && working_panel.height > 0);
    // Live working banner exposes `[stop]` AND clicking the strip jumps back to live stream.
    let stop_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::StopAgent).then_some(*r))
        .expect("working banner exposes clickable [stop] button");
    let live_strip_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SelectLiveAgent(id) if *id == h.id).then_some(*r))
        .expect("working banner exposes clickable SelectLiveAgent target");
    let mut mut_session = make_param_session();
    // Selecting an older protocol row is respected (not hijacked); clicking the strip jumps back.
    let ev_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SelectProtocolEvent(1)).then_some(*r))
        .expect("older protocol event row clickable");
    assert_eq!(
        insp.on_mouse_button(
            (ev_rect.x + 4) as f64,
            (ev_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut mut_session,
            &working_info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.session_ui.selected_event, Some(1));
    assert_eq!(insp.session_ui.selected_mention, None);
    insp.sync_mentions(play.attention().mentions());
    assert_eq!(
        insp.session_ui.selected_event,
        Some(1),
        "live progress updates must never hijack a manual older selection"
    );
    let _ = insp.render_panel(&session, &working_info, 960, 540, 2);
    assert_eq!(
        insp.on_mouse_button(
            (live_strip_rect.x + 8) as f64,
            (live_strip_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut mut_session,
            &working_info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.session_ui.selected_mention, Some(h.id));
    assert_eq!(insp.session_ui.selected_event, None);
    assert_eq!(
        insp.on_mouse_button(
            (stop_rect.x + 4) as f64,
            (stop_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut mut_session,
            &working_info.protocol,
        ),
        InspectorAction::CancelAgent
    );
    assert_eq!(
        insp.on_key("c", None, true, &mut mut_session, &palette, None),
        InspectorAction::CancelAgent
    );
    assert_eq!(
        insp.on_key("Escape", None, false, &mut mut_session, &palette, None),
        InspectorAction::CancelAgent
    );

    play.attention_mut()
        .update_mention(
            Some(h.id),
            None,
            Some("gemini"),
            None,
            Some("已将火焰外缘色温提高并保持 60 FPS。"),
            15.0,
        )
        .unwrap();
    let h2 = play.push_human_mention("gemini", "误发指令", vec![], Some("main".into()));
    assert_eq!(play.cancel_active_mentions(None), vec![h2.id]);
    insp.sync_mentions(play.attention().mentions());
    let done_info = InspectorFrameInfo {
        title: "fire_8bit".into(),
        backend: "gpu".into(),
        protocol: ProtocolStatus {
            serving: true,
            listen_addr: Some("127.0.0.1:7788".into()),
            stdio: true,
            online_agents: vec!["gemini".into()],
            ..Default::default()
        },
        active_strokes: vec![1],
        selected_node: Some("n".into()),
        mentions: play.attention().mentions().iter().cloned().collect(),
        host_now: 15.0,
        ..Default::default()
    };
    let panel = insp.render_panel(&session, &done_info, 960, 540, 2);
    assert!(panel.width > 0 && panel.height > 0);
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::StopAgent)),
        "[stop] button hides once no mention is active"
    );
    // Agent reply renders as a compact clickable row and opens its full text in the right detail card.
    let reply_id = play
        .attention()
        .mentions()
        .iter()
        .find(|m| m.role == entelechy_stage::attention::MentionRole::Agent)
        .expect("agent reply present")
        .id;
    assert_eq!(insp.session_ui.selected_mention, Some(reply_id));
    let copy_reply = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CopyMention(id) if *id == reply_id).then_some(*r))
        .expect("detail card exposes [copy] button for selected agent reply");
    assert!(matches!(
        insp.on_mouse_button(
            (copy_reply.x + 4) as f64,
            (copy_reply.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut mut_session,
            &done_info.protocol,
        ),
        InspectorAction::CopyText(ref s) if s.contains("已将火焰外缘色温提高并保持 60 FPS。")
    ));
}

#[test]
fn session_tab_scopes_stream_by_focused_universe_and_toggles_all_view() {
    use entelechy_stage::Play;
    use entelechy_stage::attention::MentionStatus;

    let mut session = make_param_session();
    session
        .universe_fork_ext("vfx-ice", None, None, None, false, false, true)
        .expect("fork vfx-ice");
    let mut play = Play::new(|| 20.0);

    let m_main = play.push_human_mention("agy", "fireball on main", vec![], Some("main".into()));
    let m_ice = play.push_human_mention(
        "agy",
        "ice spell on vfx-ice",
        vec![],
        Some("vfx-ice".into()),
    );
    play.attention_mut()
        .update_mention(
            Some(m_ice.id),
            Some(MentionStatus::Working),
            Some("agy"),
            Some("working: writing kernels/ice_magic.ent"),
            None,
            20.1,
        )
        .unwrap();

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Session);
    insp.set_session_universe(Some("main".into()));
    insp.push_protocol_event_in(
        "trial",
        "@agy",
        "commit kernels/fireball.ent",
        true,
        "promoted fireball",
        0.5,
        Some("main".into()),
    );
    insp.push_protocol_event_in(
        "trial",
        "@agy",
        "commit kernels/ice.ent",
        true,
        "promoted ice",
        0.5,
        Some("vfx-ice".into()),
    );
    insp.sync_mentions(play.attention().mentions());

    let make_info = |mentions: Vec<_>| InspectorFrameInfo {
        title: "stage".into(),
        backend: "gpu".into(),
        protocol: ProtocolStatus {
            serving: true,
            listen_addr: Some("127.0.0.1:7788".into()),
            online_agents: vec!["agy".into()],
            ..ProtocolStatus::default()
        },
        mentions,
        host_now: 21.0,
        ..InspectorFrameInfo::default()
    };

    // Focused on `main`: only `main`'s mention & protocol event are shown in the stream.
    let info = make_info(play.attention().mentions().iter().cloned().collect());
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_main.id)),
        "focused `main` must display main's mention"
    );
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_ice.id)),
        "scoped `main` view must hide `vfx-ice`'s mention"
    );

    // Switching focus to `vfx-ice` flips SESSION to `vfx-ice` and auto-opens its live workbench.
    session
        .universe_checkout("vfx-ice", false)
        .expect("focus vfx-ice");
    insp.set_session_universe(Some("vfx-ice".into()));
    assert_eq!(insp.session_ui.selected_mention, Some(m_ice.id));
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_ice.id)),
        "focused `vfx-ice` must display vfx-ice's mention"
    );
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_main.id)),
        "scoped `vfx-ice` view must hide `main`'s mention"
    );

    // Clicking the toolbar scope pill toggles to `[all]` and reveals both universes together.
    let scope_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleSessionScope).then_some(*r))
        .expect("multi-universe SESSION toolbar must render scope toggle pill");
    assert_eq!(
        insp.on_mouse_button(
            (scope_rect.x + 4) as f64,
            (scope_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_main.id))
            && insp
                .layout
                .hits
                .iter()
                .any(|(_, t)| matches!(t, HitTarget::SelectMention(id) if *id == m_ice.id)),
        "`[all]` scope must show both `main` and `vfx-ice` mentions"
    );
}

#[cfg(feature = "documents")]
#[test]
fn capsule_tab_and_graph_kernel_viewer_round_trip() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;
    use std::path::PathBuf;
    use std::sync::Arc;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/capsule_xray/scene.esn");
    let kernel_src = "\
kernel xray.glow@1 {
    requires { field.read; field.write; }
    input lut: Rows<Vec3>;
    param boost: Float = 1.2;
    output result: Image;
    compute {
        let c = at(lut, 0) * boost;
        return vec4(clamp(c, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)), 1.0);
    }
}
";
    let scene_src = "\
use \"kernels/glow.ent\";
param boost: Float = 1.2;
input lut: Rows<Vec3> = \"data/lut.csv\";
node glow: xray.glow@1 {
    domain = vec2(8, 8);
    lut <- lut;
    boost = boost;
}
output result <- glow.result;
";
    mem.write(
        &PathBuf::from("/virtual/capsule_xray/kernels/glow.ent"),
        kernel_src.as_bytes(),
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/capsule_xray/data/lut.csv"),
        b"x,y,z\n0.9,0.5,0.2\n",
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/capsule_xray/tests/smoke.replay"),
        b"scene ../scene.esn\nframe 0.0\n",
    )
    .unwrap();
    mem.write(&root, scene_src.as_bytes()).unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "scene failed: {events:?}");

    let info = InspectorFrameInfo {
        title: "capsule_xray".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Capsule);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);

    // 1. Verify exact 4-tab order: CAPSULE | GRAPH | DEBUG | SESSION.
    let tab_x = |target: InspectorTab| {
        insp.layout
            .hits
            .iter()
            .find_map(|(r, t)| (*t == HitTarget::Tab(target)).then_some(r.x))
            .expect("tab must be rendered")
    };
    assert!(tab_x(InspectorTab::Capsule) < tab_x(InspectorTab::Graph));
    assert!(tab_x(InspectorTab::Graph) < tab_x(InspectorTab::Debug));
    assert!(tab_x(InspectorTab::Debug) < tab_x(InspectorTab::Session));

    // 2. CAPSULE tree lists scene, kernel, data, and replay; clicking `kernels/glow.ent` selects & copies it.
    for expected in [
        "scene.esn",
        "kernels/glow.ent",
        "data/lut.csv",
        "tests/smoke.replay",
    ] {
        assert!(
            insp.layout
                .hits
                .iter()
                .any(|(_, t)| matches!(t, HitTarget::SelectCapsuleItem(p) if p == expected)),
            "CAPSULE tree must list {expected}"
        );
    }
    let glow_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(t, HitTarget::SelectCapsuleItem(p) if p == "kernels/glow.ent").then_some(*r)
        })
        .unwrap();
    assert_eq!(
        insp.on_mouse_button(
            (glow_rect.x + 4) as f64,
            (glow_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let copy_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CopyCapsuleItem).then_some(*r))
        .expect("CAPSULE header must render copy button");
    match insp.on_mouse_button(
        (copy_rect.x + 4) as f64,
        (copy_rect.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    ) {
        InspectorAction::CopyText(copied) => {
            assert!(
                copied.contains("kernel xray.glow@1"),
                "copied capsule item must hold kernel source: {copied}"
            );
        }
        other => panic!("expected CopyText, got {other:?}"),
    }

    // 3. Switch to GRAPH, select `glow`, toggle to `[kernel]`, copy source, and click `[open]` to jump to CAPSULE.
    insp.open_tab(InspectorTab::Graph);
    insp.graph.select(Some("glow".into()));
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let kernel_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(t, HitTarget::SetGraphPane(GraphPaneMode::Kernel)).then_some(*r)
        })
        .expect("GRAPH pane must render [kernel] toggle");
    assert_eq!(
        insp.on_mouse_button(
            (kernel_btn.x + 4) as f64,
            (kernel_btn.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.graph_pane_mode(), GraphPaneMode::Kernel);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);

    let copy_kernel = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CopySelectedKernel).then_some(*r))
        .expect("GRAPH kernel view must render copy button");
    match insp.on_mouse_button(
        (copy_kernel.x + 4) as f64,
        (copy_kernel.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    ) {
        InspectorAction::CopyText(copied) => {
            assert!(
                copied.contains("kernel xray.glow@1"),
                "copied kernel must contain selected node's kernel source: {copied}"
            );
        }
        other => panic!("expected CopyText for kernel, got {other:?}"),
    }

    let open_item = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(t, HitTarget::OpenCapsuleItem(p) if p == "kernels/glow.ent").then_some(*r)
        })
        .expect("GRAPH kernel view must render [open] jump to kernels/glow.ent");
    assert_eq!(
        insp.on_mouse_button(
            (open_item.x + 4) as f64,
            (open_item.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.active_tab(), InspectorTab::Capsule);
    assert_eq!(
        insp.capsule_ui.selected_item.as_deref(),
        Some("kernels/glow.ent")
    );

    // 4. Dragging the CAPSULE pane splitter resizes the left/right ratio smoothly and double-click resets it.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let cap_sp_before = insp.dock_geom.capsule_split_ratio;
    let cap_sp_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Capsule,
                    wide: true
                }
            )
            .then_some(*r)
        })
        .expect("CAPSULE tab must expose draggable wide splitter");
    let sx = (cap_sp_rect.x + cap_sp_rect.w / 2) as f64;
    let sy = (cap_sp_rect.y + cap_sp_rect.h / 2) as f64;
    let _ = insp.on_mouse_button(
        sx,
        sy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_cursor_moved(sx + 160.0, sy, false, &mut session);
    let _ = insp.on_mouse_button(
        sx + 160.0,
        sy,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(
        insp.dock_geom.capsule_split_ratio > cap_sp_before + 0.08,
        "dragging CAPSULE splitter right must widen left tree ({} -> {})",
        cap_sp_before,
        insp.dock_geom.capsule_split_ratio
    );
    // Double-click resets CAPSULE split ratio back to default (0.31).
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let reset_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Capsule,
                    wide: true
                }
            )
            .then_some(*r)
        })
        .unwrap();
    let rx = (reset_rect.x + reset_rect.w / 2) as f64;
    let ry = (reset_rect.y + reset_rect.h / 2) as f64;
    for _ in 0..2 {
        let _ = insp.on_mouse_button(
            rx,
            ry,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        );
        let _ = insp.on_mouse_button(
            rx,
            ry,
            false,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        );
    }
    assert!((insp.dock_geom.capsule_split_ratio - 0.31).abs() < 1e-4);
}

#[test]
fn capsule_caches_snapshot_and_code_layout_across_scrolls_and_invalidates_on_edit() {
    use entelechy_session::Store;

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/capsule_perf/scene.esn");
    let mut big_kernel = String::from(
        "kernel perf.big@1 {\n\
         requires { field.write; }\n\
         param gain: Float = 1.0;\n\
         output out: Image;\n\
         compute {\n\
             let acc = gain;\n",
    );
    for i in 0..1100 {
        big_kernel.push_str(&format!(
            "        // comment line {i:04}: steady-state layout test\n"
        ));
    }
    big_kernel.push_str("        return vec4(acc, acc, acc, 1.0);\n    }\n}\n");

    let big_path = PathBuf::from("/virtual/capsule_perf/kernels/big.ent");
    mem.write(&big_path, big_kernel.as_bytes()).unwrap();
    for i in 0..8 {
        let p = PathBuf::from(format!("/virtual/capsule_perf/kernels/extra_{i}.ent"));
        let src = format!(
            "kernel perf.extra_{i}@1 {{\n\
             requires {{ field.write; }}\n\
             output out: Image;\n\
             compute {{ return vec4(0.1, 0.2, 0.3, 1.0); }}\n\
             }}\n"
        );
        mem.write(&p, src.as_bytes()).unwrap();
    }
    mem.write(
        &root,
        b"use \"kernels/\";\n\
          param gain: Float = 1.0;\n\
          node n: perf.big@1 { domain = vec2(4, 4); gain = gain; }\n\
          output main <- n.out;\n",
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem.clone(), &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "perf scene failed: {events:?}");

    let info = InspectorFrameInfo {
        title: "capsule_perf".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let mut insp = Inspector::default();
    insp.open_capsule_item("kernels/big.ent");

    let mut panel = hud::Panel::default();
    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);

    let snap_arc = Arc::clone(
        insp.capsule_ui
            .cache
            .as_ref()
            .expect("capsule cache populated"),
    );
    let layout_arc = Arc::clone(
        insp.capsule_ui
            .code_layout_cache
            .as_ref()
            .expect("code layout cache populated"),
    );

    let code_area = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CapsuleContentArea).then_some(*r))
        .expect("capsule code area hit rect");
    let cx = (code_area.x + 20) as f64;
    let cy = (code_area.y + 20) as f64;

    // Scrolling up at top (scroll == 0) is a no-op and must not bump revision.
    let rev_at_top = insp.revision();
    let _ = insp.on_wheel(cx, cy, 1.0, false, &mut session);
    assert_eq!(insp.revision(), rev_at_top);

    // 40 scroll ticks must reuse both Arc caches without re-reading or re-wrapping.
    let start = Instant::now();
    for _ in 0..40 {
        let _ = insp.on_wheel(cx, cy, -1.0, false, &mut session);
        insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(insp.capsule_ui.view_scroll > 0, "wheel must advance scroll");
    assert!(
        Arc::ptr_eq(&snap_arc, insp.capsule_ui.cache.as_ref().unwrap()),
        "capsule snapshot cache must stay warm across scrolls (40 scrolls took {elapsed_ms:.2}ms)"
    );
    assert!(
        Arc::ptr_eq(
            &layout_arc,
            insp.capsule_ui.code_layout_cache.as_ref().unwrap()
        ),
        "code layout cache must stay warm across scrolls"
    );

    // Live edit + sync must invalidate both caches immediately so updated source shows.
    let updated = big_kernel.replace("steady-state layout test", "live hot-reloaded text");
    mem.write(&big_path, updated.as_bytes()).unwrap();
    let _ = session.sync();
    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);

    let new_snap = insp.capsule_ui.cache.as_ref().unwrap();
    let new_layout = insp.capsule_ui.code_layout_cache.as_ref().unwrap();
    assert!(
        !Arc::ptr_eq(&snap_arc, new_snap),
        "capsule cache must invalidate after live edit + sync"
    );
    assert!(
        !Arc::ptr_eq(&layout_arc, new_layout),
        "code layout cache must invalidate after live edit + sync"
    );
    let copied = insp.selected_capsule_text().expect("selected capsule text");
    assert!(
        copied.contains("live hot-reloaded text"),
        "capsule viewer must reflect live edited source immediately"
    );
}

#[test]
fn sealed_entc_capsule_and_ram_overlay_overwrite_close_the_capsule_loop() {
    use crate::inspector::GraphPaneMode;
    use entelechy_session::Store;
    use entelechy_session::capsule::SandboxPolicy;

    // 1. Build a source session, pack both a forkable `.entc` and a `--no-source` `.entc`.
    let mut src_session = make_param_session();
    let kp = entelechy_session::pq::PqKeyPair::generate(entelechy_session::pq::SuiteId::MlDsa65)
        .expect("generate PQ keypair");
    let forkable_bytes = src_session
        .pack_capsule(Some("sealed_demo"), None, true, true, Vec::new(), &kp)
        .expect("pack forkable capsule")
        .encode();
    let no_src_bytes = src_session
        .pack_capsule(Some("nosrc_demo"), None, false, true, Vec::new(), &kp)
        .expect("pack no-source capsule")
        .encode();

    let info = InspectorFrameInfo {
        title: "sealed_demo".into(),
        backend: "cpu".into(),
        ..Default::default()
    };

    // 2. Opening a forkable `.entc` in BundleOnly mode (Backing::Bundled) must NOT panic in
    //    `CAPSULE` or `GRAPH [kernel]` and must expose both `capsule.manifest` and signed sources.
    let loaded = Session::open_capsule(
        &forkable_bytes,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .expect("open forkable capsule as bundle");
    let sealed_session = loaded.session;
    assert_eq!(sealed_session.storage_mode(), "capsule");

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Capsule);
    let _ = insp.render_panel(&sealed_session, &info, 1280, 720, 2);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectCapsuleItem(p) if p == "capsule.manifest")),
        "sealed .entc must display capsule.manifest"
    );
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectCapsuleItem(p) if p == "scene.esn")),
        "forkable sealed .entc must display signed scene.esn"
    );
    let manifest_txt = insp
        .selected_capsule_text()
        .expect("manifest selected by default");
    assert!(manifest_txt.contains("Sealed World Capsule · sealed_demo"));
    assert!(manifest_txt.contains("Verified IR Modules"));

    // Switching to GRAPH [kernel] with no node selected on a bundled `.entc` must also not panic.
    insp.open_tab(InspectorTab::Graph);
    insp.set_graph_pane_mode(GraphPaneMode::Kernel);
    let _ = insp.render_panel(&sealed_session, &info, 1280, 720, 2);

    // 3. Opening a `--no-source` `.entc` must still show `capsule.manifest` (never empty/panic).
    let loaded_nosrc = Session::open_capsule(
        &no_src_bytes,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .expect("open no-source capsule as bundle");
    let mut insp_nosrc = Inspector::default();
    insp_nosrc.open_tab(InspectorTab::Capsule);
    let _ = insp_nosrc.render_panel(&loaded_nosrc.session, &info, 1280, 720, 2);
    assert!(
        insp_nosrc
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SelectCapsuleItem(p) if p == "capsule.manifest")),
        "no-source sealed .entc must display capsule.manifest"
    );

    // 4. In-place RAM overlay overwrite (same filename, no `sync()`) must invalidate CAPSULE cache
    //    immediately via `overlay_stamp_signature()`.
    let base = Arc::new(entelechy_session::Memory::default());
    let kept = Arc::new(entelechy_session::Kept::new(base));
    let root = PathBuf::from("/virtual/overlay_in_place/scene.esn");
    let note = PathBuf::from("/virtual/overlay_in_place/notes.txt");
    kept.write(
        &PathBuf::from("/virtual/overlay_in_place/kernels/k.ent"),
        b"kernel ov.k@1 {\nrequires { field.write; }\noutput out: Image;\ncompute { return vec4(1.0, 0.0, 0.0, 1.0); }\n}\n",
    )
    .unwrap();
    kept.write(
        &root,
        b"use \"kernels/k.ent\";\nnode n: ov.k@1 { domain = vec2(2, 2); }\noutput main <- n.out;\n",
    )
    .unwrap();
    kept.write(&note, b"version-one").unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut ov_session = Session::open_in(kept.clone(), &root, None, runtime);
    let _ = ov_session.sync();

    let mut insp_ov = Inspector::default();
    insp_ov.open_capsule_item("notes.txt");
    let _ = insp_ov.render_panel(&ov_session, &info, 1280, 720, 2);
    assert_eq!(
        insp_ov.selected_capsule_text().as_deref(),
        Some("version-one")
    );

    // Overwrite `notes.txt` in place in the RAM overlay without touching scene/runtime/sync.
    kept.write(&note, b"version-two-live").unwrap();
    let _ = insp_ov.render_panel(&ov_session, &info, 1280, 720, 2);
    assert_eq!(
        insp_ov.selected_capsule_text().as_deref(),
        Some("version-two-live"),
        "in-place RAM overlay overwrite must invalidate CAPSULE cache immediately"
    );
}

#[test]
fn studio_search_and_folding_work_end_to_end_across_all_four_tabs() {
    use crate::inspector::GraphPaneMode;
    use crate::inspector::code_view::detect_code_blocks;
    use entelechy_session::Store;

    // 1. Brace detector skips strings and comments while finding top-level struct/fn/kernel blocks.
    let string_comment_probe =
        "fn a() {\n    let s = \"ignored { }\";\n    /* { */\n    return 1;\n}\n";
    assert_eq!(detect_code_blocks(string_comment_probe, true).len(), 1);

    let multi_block_src = "\
struct Params {
    // comment with fake { brace
    gain: Float;
    bias: Float;
}

fn helper_tone(v: Float) -> Float {
    // helper comment {
    let mid = v * 0.5;
    return mid + 0.1;
}

kernel sf.bloom@1 {
    requires { field.write; }
    param bloom_gain: Float = 1.0;
    param exposure: Float = 1.2;
    output out: Image;
    compute {
        let secret_needle_alpha = helper_tone(bloom_gain);
        let secret_needle_beta = secret_needle_alpha * exposure;
        return vec4(secret_needle_beta, 0.2, 0.4, 1.0);
    }
}
";
    let blocks = detect_code_blocks(multi_block_src, true);
    assert_eq!(
        blocks.len(),
        3,
        "expected struct + fn + kernel blocks, got {blocks:?}"
    );
    assert_eq!(blocks[0].start_line, 1);
    assert_eq!(blocks[1].start_line, 7);
    assert_eq!(blocks[2].start_line, 13);

    // 2. Build a multi-file, multi-node scene to exercise all 4 tabs.
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/search_fold/scene.esn");
    mem.write(
        &PathBuf::from("/virtual/search_fold/kernels/bloom.ent"),
        multi_block_src.as_bytes(),
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/search_fold/kernels/sky.ent"),
        b"kernel sf.sky@1 {\n\
          requires { field.write; }\n\
          output out: Image;\n\
          compute { return vec4(0.1, 0.3, 0.8, 1.0); }\n\
        }\n",
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/search_fold/tests/smoke.replay"),
        b"scene ../scene.esn\nframe 0.0\n",
    )
    .unwrap();
    mem.write(
        &PathBuf::from("/virtual/search_fold/graphs/post.esn"),
        b"use \"../kernels/\";\n\
          param bloom_gain: Float = 1.0;\n\
          param exposure: Float = 1.2;\n\
          node bloom: sf.bloom@1 { domain = vec2(8, 8); bloom_gain = bloom_gain; exposure = exposure; }\n\
          node sky: sf.sky@1 { domain = vec2(8, 8); }\n\
          output out <- bloom.out;\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"param bloom_gain: Float = 1.0;\n\
          param exposure: Float = 1.2;\n\
          node post: graph \"graphs/post.esn\" { bloom_gain = bloom_gain; exposure = exposure; }\n\
          output main <- post.out;\n",
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "scene failed: {events:?}");

    let info = InspectorFrameInfo {
        title: "search_fold".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let cmd_palette = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();

    // ---- A. CAPSULE: tree group folding + rail collapse + code block folding + search auto-unfold ----
    insp.open_capsule_item("kernels/bloom.ent");
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let full_code_lines = insp.layout.capsule_content_total;
    let full_tree_rows = insp.layout.capsule_tree_total;
    assert!(full_code_lines >= 20);
    assert!(full_tree_rows >= 4);

    // Fold the `kernels` group header and confirm kernel items hide cleanly.
    let kern_hdr = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleCapsuleGroup(1)).then_some(*r))
        .expect("kernels group header must be clickable");
    let _ = insp.on_mouse_button(
        (kern_hdr.x + 6) as f64,
        (kern_hdr.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.layout.capsule_tree_total < full_tree_rows,
        "folding kernels group must reduce visible tree rows"
    );

    // Collapse the entire left file tree to the slim edge rail and expand it back.
    let tree_fold_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleCapsuleTree).then_some(*r))
        .expect("CAPSULE tree fold button");
    let _ = insp.on_mouse_button(
        (tree_fold_btn.x + 4) as f64,
        (tree_fold_btn.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(insp.layout.capsule_tree_total, 0);
    let rail_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleCapsuleTree).then_some(*r))
        .expect("collapsed file rail must be clickable");
    let _ = insp.on_mouse_button(
        (rail_rect.x + 4) as f64,
        (rail_rect.y + 8) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.layout.capsule_tree_total > 0);

    // Click `[fold]` to collapse all 3 top-level blocks into a concise outline.
    let fold_all_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleCodeFoldAll(_)).then_some(*r))
        .expect("CAPSULE code header must render [fold] button");
    let _ = insp.on_mouse_button(
        (fold_all_rect.x + 4) as f64,
        (fold_all_rect.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let folded_code_lines = insp.layout.capsule_content_total;
    assert!(
        folded_code_lines < full_code_lines / 2,
        "fold-all outline must shrink visible code lines ({full_code_lines} -> {folded_code_lines})"
    );

    // Open Search (`Ctrl+F`) and type `secret_needle` — located inside the folded `kernel` block!
    // Must auto-unfold the kernel block and report 2/2 matches with Enter/Shift+Enter navigation.
    insp.open_search();
    assert!(insp.is_search_open());
    assert!(insp.wants_keyboard());
    for ch in "secret_needle".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &cmd_palette, None);
    }
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(
        insp.layout.search_total, 3,
        "must find 3 secret_needle lines"
    );
    assert_eq!(insp.layout.search_current, 1);
    assert!(
        insp.layout.capsule_content_total > folded_code_lines,
        "searching inside a folded block must auto-unfold that enclosing block"
    );
    // Enter advances to match 2/2; Shift+Enter steps back to match 1/2.
    let _ = insp.on_key_ext(
        "Enter",
        None,
        false,
        false,
        &mut session,
        &cmd_palette,
        None,
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(insp.layout.search_current, 2);
    let _ = insp.on_key_ext("Enter", None, false, true, &mut session, &cmd_palette, None);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(insp.layout.search_current, 1);

    // Escape closes and clears Search cleanly.
    let _ = insp.on_key_ext(
        "Escape",
        None,
        false,
        false,
        &mut session,
        &cmd_palette,
        None,
    );
    assert!(!insp.is_search_open());
    assert!(insp.search_query().is_empty());

    // ---- B. GRAPH: search auto-expands collapsed subgraph, focuses node, filters params & kernel ----
    insp.open_tab(InspectorTab::Graph);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    insp.graph.collapse_group("post");
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.graph.has_collapsed_groups());

    insp.open_search();
    for ch in "bloom".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &cmd_palette, None);
    }
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        !insp.graph.has_collapsed_groups(),
        "searching a node inside a collapsed subgraph must auto-expand that subgraph"
    );
    assert_eq!(insp.selected_graph_node(), Some("post.bloom"));
    assert_eq!(
        insp.layout.param_total_count, 1,
        "params filtered to bloom_gain"
    );

    // In GRAPH [kernel] mode, `[fold]` must also be available.
    insp.set_graph_pane_mode(GraphPaneMode::Kernel);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ToggleCodeFoldAll(_))),
        "GRAPH [kernel] must expose [fold] button"
    );

    // ---- C. DEBUG: search filters F6 Preview Node Picker ----
    insp.open_tab(InspectorTab::Debug);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(
        insp.layout.debug_preview_count, 1,
        "DEBUG preview picker filtered to `post.bloom`"
    );

    // ---- D. SESSION: search filters co-creation timeline ----
    insp.push_protocol_event("compose", "ws1", "bloom.ent", true, "hot-reloaded", 1.2);
    insp.push_protocol_event("param", "ws1", "exposure=1.5", false, "refused", 0.4);
    insp.open_tab(InspectorTab::Session);
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(
        insp.layout.search_total, 1,
        "SESSION search for `bloom` must match only the bloom event"
    );
    insp.close_search();
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.layout.total_cmd_visual_lines >= 3);
}

#[test]
fn icon_toolbar_and_dynamic_bottom_hint_bar_respond_to_hover() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Bottom);
    let info = InspectorFrameInfo::default();

    // 1. Wide layout renders icon+label mode buttons plus crisp right-hand icon buttons.
    let mut panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let find_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleSearch).then_some(*r))
        .expect("search icon hit");
    let theme_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CycleTheme).then_some(*r))
        .expect("theme swatch hit");
    let lbl_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphToggleLabels).then_some(*r))
        .expect("labels icon hit");
    let fit_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphFit).then_some(*r))
        .expect("fit icon hit");
    let nebula_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(t, HitTarget::GraphLayout(GraphLayoutMode::Nebula)).then_some(*r)
        })
        .expect("nebula layout hit");
    let canvas_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas hit");

    // Idle footer shows non-active GRAPH shortcut bar.
    let idle = insp.resolve_footer_hint(&session, &info);
    assert!(!idle.active);
    assert_eq!(idle.badge, "GRAPH");

    // Hovering Search, Theme, Labels, Fit, and Nebula each produce distinct active hints.
    insp.on_cursor_moved(
        f64::from(find_rect.x + find_rect.w / 2),
        f64::from(find_rect.y + find_rect.h / 2),
        false,
        &mut session,
    );
    let h_find = insp.resolve_footer_hint(&session, &info);
    assert!(h_find.active && h_find.badge == "FIND");
    assert!(h_find.detail.contains("Ctrl+F"));

    insp.on_cursor_moved(
        f64::from(theme_rect.x + theme_rect.w / 2),
        f64::from(theme_rect.y + theme_rect.h / 2),
        false,
        &mut session,
    );
    let h_theme = insp.resolve_footer_hint(&session, &info);
    assert!(h_theme.active && h_theme.badge.contains("THEME"));

    insp.on_cursor_moved(
        f64::from(lbl_rect.x + lbl_rect.w / 2),
        f64::from(lbl_rect.y + lbl_rect.h / 2),
        false,
        &mut session,
    );
    let h_lbl_on = insp.resolve_footer_hint(&session, &info);
    assert!(h_lbl_on.active && h_lbl_on.badge == "LABELS ON");

    // Clicking the Labels icon flips the live hint to `LABELS OFF`.
    let _ = insp.on_mouse_button(
        f64::from(lbl_rect.x + lbl_rect.w / 2),
        f64::from(lbl_rect.y + lbl_rect.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let h_lbl_off = insp.resolve_footer_hint(&session, &info);
    assert!(h_lbl_off.active && h_lbl_off.badge == "LABELS OFF");

    insp.on_cursor_moved(
        f64::from(fit_rect.x + fit_rect.w / 2),
        f64::from(fit_rect.y + fit_rect.h / 2),
        false,
        &mut session,
    );
    assert_eq!(insp.resolve_footer_hint(&session, &info).badge, "FIT VIEW");

    insp.on_cursor_moved(
        f64::from(nebula_rect.x + nebula_rect.w / 2),
        f64::from(nebula_rect.y + nebula_rect.h / 2),
        false,
        &mut session,
    );
    assert_eq!(insp.resolve_footer_hint(&session, &info).badge, "NEBULA");

    // 2. Render after toolbar interaction (mirrors `bump()`), then hover a star inside
    //    GraphCanvas: the fast canvas-only path updates both the star AND the bottom hint
    //    bar bit-for-bit identically to a full panel render.
    let node_hit = insp
        .graph
        .local_hits()
        .iter()
        .find(|h| h.id == "n")
        .cloned()
        .expect("demo node `n` hit");
    let bounds = insp.layout.bounds.expect("drawer bounds");
    let vp = insp.graph.viewport();
    let nx = bounds.x + vp.0 + node_hit.rect.0 + node_hit.rect.2 / 2;
    let ny = bounds.y + vp.1 + node_hit.rect.1 + node_hit.rect.3 / 2;
    assert!(canvas_rect.contains(nx, ny));
    // Move into empty canvas first and do a full render (toolbar hover clears via `bump()`).
    insp.on_cursor_moved(
        f64::from(canvas_rect.x + 2),
        f64::from(canvas_rect.y + 2),
        false,
        &mut session,
    );
    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 1);
    // Now move onto node `n`: only `bump_canvas()` fires, and fast path repaints canvas + footer.
    insp.on_cursor_moved(f64::from(nx), f64::from(ny), false, &mut session);
    let h_node = insp.resolve_footer_hint(&session, &info);
    assert!(h_node.active && h_node.badge == "N");
    assert!(
        h_node.detail.contains("dbl-click"),
        "hovered graph node hint should teach inspect/preview actions: {}",
        h_node.detail
    );

    let fast_band = insp
        .render_graph_canvas_only(&mut panel, &session, &info)
        .expect("canvas+footer fast path");
    assert!(fast_band.1 >= insp.layout.footer.expect("footer metrics").y);
    let full_after_hover = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(
        panel.pixels, full_after_hover.pixels,
        "hovering a star must keep render_graph_canvas_only bit-identical to full render"
    );

    // 3. Pure pan on stacked Right dock keeps GPU dirty upload band strictly tight to
    //    the graph canvas (footer unchanged -> skipped), while narrow width degrades
    //    layout buttons to compact 14px icons cleanly.
    insp.set_dock(InspectorDock::Right);
    let mut right_panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let right_footer_y = insp.layout.footer.expect("right dock footer").y;
    insp.graph.pan_by(5.0, -3.0, 1);
    let pan_band = insp
        .render_graph_canvas_only(&mut right_panel, &session, &info)
        .expect("stacked right dock pan fast path");
    assert!(
        pan_band.1 < right_footer_y,
        "pure pan with unchanged footer hint must not expand dirty GPU rows to footer ({pan_band:?} vs footer_y={right_footer_y})"
    );

    let _ = insp.render_panel(&session, &info, 220, 720, 1);
    let narrow_nebula = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(t, HitTarget::GraphLayout(GraphLayoutMode::Nebula)).then_some(*r)
        })
        .expect("narrow nebula icon");
    let narrow_lbl = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphToggleLabels).then_some(*r))
        .expect("narrow labels icon");
    assert_eq!(
        narrow_nebula.w, 14,
        "narrow toolbar should degrade layout modes to crisp 14px icon-only buttons"
    );
    assert!(
        narrow_nebula.x + narrow_nebula.w < narrow_lbl.x,
        "narrow icon-only modes must leave clean space before right-side tool icons"
    );

    // 4. All 4 top tabs, CAPSULE data-type icons/hints, DEBUG preview icons, and SESSION
    //    controls resolve distinct semantic hints without overlapping.
    insp.set_dock(InspectorDock::Bottom);
    insp.open_tab(InspectorTab::Capsule);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    for (tab, expected_badge) in [
        (InspectorTab::Capsule, "CAPSULE"),
        (InspectorTab::Graph, "GRAPH"),
        (InspectorTab::Debug, "DEBUG"),
        (InspectorTab::Session, "SESSION"),
    ] {
        let tab_r = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| (*t == HitTarget::Tab(tab)).then_some(*r))
            .expect("main tab rect");
        insp.on_cursor_moved(
            f64::from(tab_r.x + tab_r.w / 2),
            f64::from(tab_r.y + tab_r.h / 2),
            false,
            &mut session,
        );
        let h = insp.resolve_footer_hint(&session, &info);
        assert!(h.active && h.badge == expected_badge);
    }

    // Hovering a `.ent` kernel inside CAPSULE shows semantic `KERNEL` badge; `.esn` shows `SCENE`.
    let ent_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::SelectCapsuleItem(p) if p.ends_with(".ent") => Some(*r),
            _ => None,
        })
        .expect("kernel file hit in capsule");
    insp.on_cursor_moved(
        f64::from(ent_rect.x + ent_rect.w / 2),
        f64::from(ent_rect.y + ent_rect.h / 2),
        false,
        &mut session,
    );
    assert_eq!(insp.resolve_footer_hint(&session, &info).badge, "KERNEL");

    let esn_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::SelectCapsuleItem(p) if p.ends_with(".esn") => Some(*r),
            _ => None,
        })
        .expect("scene file hit in capsule");
    insp.on_cursor_moved(
        f64::from(esn_rect.x + esn_rect.w / 2),
        f64::from(esn_rect.y + esn_rect.h / 2),
        false,
        &mut session,
    );
    assert_eq!(insp.resolve_footer_hint(&session, &info).badge, "SCENE");

    // DEBUG and SESSION tabs render cleanly with icons + active hover hints.
    insp.open_tab(InspectorTab::Debug);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let pv_filter = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::TogglePreviewFilter).then_some(*r))
        .expect("debug preview filter hit");
    insp.on_cursor_moved(
        f64::from(pv_filter.x + pv_filter.w / 2),
        f64::from(pv_filter.y + pv_filter.h / 2),
        false,
        &mut session,
    );
    assert!(insp.resolve_footer_hint(&session, &info).active);

    insp.open_tab(InspectorTab::Session);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let help_r = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CmdHelp).then_some(*r))
        .expect("session help icon hit");
    insp.on_cursor_moved(
        f64::from(help_r.x + help_r.w / 2),
        f64::from(help_r.y + help_r.h / 2),
        false,
        &mut session,
    );
    assert_eq!(insp.resolve_footer_hint(&session, &info).badge, "HELP");
}

#[test]
fn graph_resolves_kernel_source_and_ir_law_for_sealed_entc_capsules() {
    use entelechy_session::Store;
    use entelechy_session::capsule::SandboxPolicy;
    use entelechy_session::pq::{PqKeyPair, SuiteId};

    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/cap_graph_test/scene.esn");
    let kern = PathBuf::from("/virtual/cap_graph_test/kernels/law.ent");
    mem.write(
        &kern,
        b"// Helper doc\n\
          fn double_it(x: Float) -> Float { return x * 2.0; }\n\
          \n\
          /// Hero shader law doc comment\n\
          kernel cap.hero@1 {\n\
              requires { field.write; }\n\
              output out: Image;\n\
              compute {\n\
                  let v = double_it(0.25);\n\
                  return vec4(v, 0.2, 0.8, 1.0);\n\
              }\n\
          }\n",
    )
    .unwrap();
    mem.write(
        &root,
        b"use \"kernels/law.ent\";\n\
          node hero: cap.hero@1 { domain = vec2(4, 4); }\n\
          output main <- hero.out;\n",
    )
    .unwrap();
    let built = Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut src_session = Session::open_in(mem, &root, None, built.runtime);
    let _ = src_session.sync();
    assert!(src_session.graph().is_some());

    let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x42u8; 48]);
    let info = InspectorFrameInfo {
        title: "cap".into(),
        backend: "cpu".into(),
        ..Default::default()
    };

    // 1. Forkable `.entc` capsule (sources bundled, `version.source()` empty).
    let forkable_wire = src_session
        .pack_capsule(Some("Forkable World"), None, true, true, Vec::new(), &kp)
        .expect("pack forkable capsule")
        .encode();
    let forkable = Session::open_capsule(
        &forkable_wire,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .expect("open forkable capsule");

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    // Select `hero` (a 0-param compute node) in default `Params` mode: keeps `[params]` pure.
    insp.graph.select(Some("hero".to_owned()));
    let _ = insp.render_panel(&forkable.session, &info, 1280, 720, 1);
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::SetGraphPane(crate::inspector::GraphPaneMode::Kernel)
        )),
        "expected header [kernel] tab on GRAPH right pane"
    );

    // Switching to `[kernel]` mode resolves the exact `.ent` source + doc comments from
    // `capsule_sources()` and wires `[open in CAPSULE]` to `kernels/law.ent`.
    insp.set_graph_pane_mode(crate::inspector::GraphPaneMode::Kernel);
    let _ = insp.render_panel(&forkable.session, &info, 1280, 720, 1);
    let text = insp
        .selected_kernel_text()
        .expect("kernel source resolved from sealed capsule");
    assert!(
        text.contains("/// Hero shader law doc comment")
            && text.contains("kernel cap.hero@1")
            && text.contains("double_it(0.25)"),
        "expected extracted kernel source from capsule_sources, got:\n{text}"
    );
    assert!(
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::OpenCapsuleItem(rel) if rel == "kernels/law.ent")),
        "expected OpenCapsuleItem link to kernels/law.ent on sealed forkable capsule"
    );
    insp.graph.select(None);
    let _ = insp.render_panel(&forkable.session, &info, 1280, 720, 1);
    assert!(
        insp.selected_kernel_text()
            .unwrap_or_default()
            .contains("node hero: cap.hero@1")
    );

    // 2. Sealed `--no-source` `.entc` capsule: synthesizes structured Compiled IR Kernel Law.
    let nosrc_wire = src_session
        .pack_capsule(Some("Closed World"), None, false, true, Vec::new(), &kp)
        .expect("pack no-source capsule")
        .encode();
    let mut nosrc = Session::open_capsule(
        &nosrc_wire,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        false,
        &SandboxPolicy::zero_trust(),
    )
    .expect("open no-source capsule");

    let mut insp2 = Inspector::default();
    insp2.open_tab(InspectorTab::Graph);
    insp2.set_graph_pane_mode(crate::inspector::GraphPaneMode::Kernel);
    insp2.graph.select(Some("hero".to_owned()));
    let _ = insp2.render_panel(&nosrc.session, &info, 1280, 720, 1);
    let ir_law = insp2
        .selected_kernel_text()
        .expect("synthesized IR law text");
    assert!(
        ir_law.contains("Compiled IR Kernel Law")
            && ir_law.contains("kernel cap.hero@1")
            && ir_law.contains("output out: Image;")
            && ir_law.contains("proof ["),
        "expected structured IR Kernel Law + proof for --no-source capsule, got:\n{ir_law}"
    );

    // 3. Read-only verified `.entc` capsule must refuse interactive graph edits cleanly
    //    and guide the user to `[fork]` without mutating the running world.
    let refused = insp2.graph.delete_node(&mut nosrc.session, "hero");
    assert!(
        matches!(refused, crate::graph_canvas::GraphEditOutcome::Rejected(ref m) if m.contains("fork")),
        "expected fork guidance on read-only capsule, got {refused:?}"
    );

    // 4. Sealed `.entc` capsules must keep `GRAPH -> [kernel]` strictly read-only
    //    (no inline edit button, `open_graph_kernel_editor` returns false).
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::GraphStartKernelEdit)),
        "sealed forkable capsule must not expose inline kernel edit button"
    );
    assert!(!insp.open_graph_kernel_editor(&forkable.session));
    assert!(!insp2.open_graph_kernel_editor(&nosrc.session));
}

#[test]
fn kernel_focus_range_scanner_handles_multi_kernel_comments_strings_and_unclosed_blocks() {
    use crate::graph_canvas::GraphNodeKind;
    use crate::inspector::graph_tab::{find_kernel_line_range, find_scene_decl_line_range};

    let src = "\
// kernel fx.beta@1 { fake in line comment }
/* kernel fx.beta@1 {
   fake in block comment
} */
fn helper(x: Float) -> Float {
    let s = \"kernel fx.beta@1 { fake in string }\";
    return x * 2.0;
}

kernel fx.alpha@1 {
    requires { field.write; }
    output out: Image;
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}

kernel fx.beta {
    requires { field.write; }
    output out: Image;
    compute {
        let v = helper(0.4);
        return vec4(v, 0.5, 0.6, 1.0);
    }
}
";
    let lines: Vec<String> = src.lines().map(str::to_owned).collect();
    // Exact versioned match for alpha.
    assert_eq!(find_kernel_line_range(&lines, "fx.alpha@1"), Some((9, 13)));
    // Unversioned `@1` match skips comments and string literals and lands on real `fx.beta`.
    assert_eq!(find_kernel_line_range(&lines, "fx.beta@1"), Some((15, 22)));
    assert_eq!(find_kernel_line_range(&lines, "fx.missing@1"), None);

    // Temporarily unclosed brace mid-edit still holds focus to EOF without flickering.
    let unclosed: Vec<String> = "kernel live.k@1 {\n    compute {\n        return vec4(1.0);"
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(find_kernel_line_range(&unclosed, "live.k@1"), Some((0, 2)));

    // Scene declaration scanner locates `input`, multi-line `node` (ignoring comments/strings), and `output`.
    let esn: Vec<String> = "\
input lut: Rows<Vec3> = \"data/lut.csv\";
node beta: fx.beta@1 {
    // fake } in line comment
    /* fake } in block */
    note = \"fake }; in string\";
    domain = vec2(8, 8);
}
output result <- beta.out;
"
    .lines()
    .map(str::to_owned)
    .collect();
    assert_eq!(
        find_scene_decl_line_range(&esn, GraphNodeKind::Input, "in:lut"),
        Some((0, 0))
    );
    assert_eq!(
        find_scene_decl_line_range(&esn, GraphNodeKind::Node, "beta"),
        Some((1, 6))
    );
    assert_eq!(
        find_scene_decl_line_range(&esn, GraphNodeKind::Output, "out:result"),
        Some((7, 7))
    );
}
