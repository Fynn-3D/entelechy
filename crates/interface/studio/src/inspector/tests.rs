//! Unit tests and Retina performance benchmarks for the Studio Inspector.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::GraphLayoutMode;

use super::helpers::wrap_text_cols;
use super::{
    ConsoleLineKind, DockBlend, HitTarget, Inspector, InspectorAction, InspectorCursor,
    InspectorDock, InspectorFrameInfo, InspectorMouseButton, InspectorTab, InspectorTheme,
    ProtocolStatus, Rect, ResizeEdge, ScrollKind, SplitterKind,
};

fn make_param_session() -> Session {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/inspector_test/scene.esn");
    let kern = PathBuf::from("/virtual/inspector_test/kernels/k.ent");
    mem.write(
        &kern,
        b"kernel insp.k@1 {\n\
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
    mem.write(
        &root,
        b"use \"kernels/k.ent\";\n\
          param gain: Float = 1.0;\n\
          param enabled: Bool = true;\n\
          param tint: Vec3 = vec3(0.2, 0.6, 0.9);\n\
          node n: insp.k@1 { domain = vec2(4, 4); gain = gain; enabled = enabled; tint = tint; }\n\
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
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "test scene failed to load: {:?} (events: {events:?})",
        session.why_no_scene()
    );
    assert!(
        session
            .runtime()
            .kernel(&session.graph().unwrap().nodes[0].kernel)
            .is_some(),
        "test kernel failed to publish: {events:?}"
    );
    session
}

#[test]
fn collapsed_pill_toggles_drawer_and_isolates_clicks() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        frame_ms: Some(1.4),
        ..Default::default()
    };
    assert!(!insp.is_open());
    let pill = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(pill.width > 0 && pill.height > 0);
    let (ox, oy) = pill.origin.expect("pill origin");
    assert_eq!(
        insp.on_mouse_button(
            10.0,
            10.0,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::PassThrough
    );
    assert_eq!(
        insp.on_mouse_button(
            (ox + 8) as f64,
            (oy + 8) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(insp.is_open());
    let drawer = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(drawer.width, 1280);
    assert!(drawer.origin.unwrap().1 > 0);
    assert_eq!(
        insp.on_mouse_button(
            40.0,
            200.0,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::PassThrough
    );
}

#[test]
fn debug_tab_renders_gpu_hotspots_and_preview_picker() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Debug);
    assert!(insp.wants_debug_telemetry());
    let info = InspectorFrameInfo {
        title: "surface".into(),
        backend: "gpu".into(),
        frame_ms: Some(2.4),
        stats: hud::StatsSnapshot {
            interval_ms: 16.6,
            fps: 60.2,
            cpu_ms: 0.35,
            wait_ms: 0.08,
            gpu_ms: Some(2.1),
            present_ms: 14.0,
            between_ms: 0.04,
            busiest_nodes: vec![("n".into(), 1.85)],
            wait_nodes: vec![("n".into(), 0.12)],
            wait_after_ms: 0.08,
            frame: hud::FrameTelemetry {
                scene_time_s: 12.4,
                frame_count: 742,
                window_size: (1536, 864),
                window_scale: 2,
                output_size: (1280, 720),
                ran_nodes: 14,
                reused_nodes: 38,
                fused_nodes: 6,
                async_pending: 0,
                let_go: 0,
                routed_count: 0,
                routed_backend: String::new(),
                routed_bytes: 0,
                mem_used_bytes: 96 * 1024 * 1024,
                mem_budget_bytes: 2048 * 1024 * 1024,
                downloads: 0,
                present_path: "presented on the device".into(),
                sound_desc: Some("48000 Hz stereo".into()),
            },
        },
        stage_branch: "main".into(),
        stage_worlds: 1,
        ..Default::default()
    };
    let panel = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(panel.width, 1280);

    // Clicking node `n` in Preview Picker emits SelectPreviewNode(Some("n")).
    let node_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::SelectPreviewNode(Some(id)) if id == "n" => Some(*r),
            _ => None,
        })
        .expect("node n preview hit rect");
    assert_eq!(
        insp.on_mouse_button(
            (node_rect.x + 8) as f64,
            (node_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::SelectPreviewNode(Some("n".into()))
    );

    // Clicking the `all/img` filter button toggles image-only filtering.
    let filter_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::TogglePreviewFilter).then_some(*r))
        .expect("preview filter button rect");
    assert_eq!(
        insp.on_mouse_button(
            (filter_rect.x + 4) as f64,
            (filter_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(insp.debug_preview_images_only);

    // End-to-end check: Play with telemetry active populates clock `t`, tick, win/out, and scheduler stats.
    let mut play = entelechy_stage::Play::new(|| 4.5);
    play.set_telemetry_active(&mut session, true);
    let view = entelechy_stage::View {
        window: [1280.0, 720.0],
        scale: 2.0,
        rate: 0.0,
        queued: 0,
    };
    let _ = play.frame(&mut session, view);
    let snap = play.stats_snapshot();
    assert!(
        snap.frame.frame_count >= 1,
        "expected frame tick count >= 1"
    );
    assert_eq!(snap.frame.window_size, (1280, 720));
    assert_eq!(snap.frame.window_scale, 2);
    assert_eq!(snap.frame.output_size, (4, 4));
    assert!(snap.frame.ran_nodes >= 1);
    assert!(snap.frame.mem_budget_bytes > 0);
}

#[test]
fn params_tab_scrubs_toggles_and_resets_live_params() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);

    let gain_rect = insp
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
        .expect("gain scrub hit rect");
    let start_x = (gain_rect.x + 12) as f64;
    let cy = (gain_rect.y + 4) as f64;
    assert_eq!(
        insp.on_mouse_button(
            start_x,
            cy,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    let moved = insp.on_cursor_moved(start_x + 200.0, cy, false, &mut session);
    assert!(matches!(moved, InspectorAction::ParamChanged { ref name, .. } if name == "gain"));
    let updated = match session.params().get("gain") {
        Some(Value::Float(f)) => *f,
        other => panic!("expected Float gain, got {other:?}"),
    };
    assert!(updated > 1.0);
    assert_eq!(
        insp.on_mouse_button(
            start_x + 200.0,
            cy,
            false,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );

    let bool_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamToggleBool(name) if name == "enabled" => Some(*r),
            _ => None,
        })
        .expect("enabled bool hit rect");
    let toggled = insp.on_mouse_button(
        (bool_rect.x + 6) as f64,
        (bool_rect.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(
        toggled,
        InspectorAction::ParamChanged {
            name: "enabled".into(),
            value: Value::Bool(false),
        }
    );
}

#[test]
fn protocol_cmd_inline_edit_and_debug_tab_routing() {
    let mut session = make_param_session();
    let mut play = entelechy_stage::Play::new(|| 0.0);
    let mut pal = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();

    insp.open_tab(InspectorTab::Session);
    let online = InspectorFrameInfo {
        protocol: ProtocolStatus {
            serving: true,
            listen_addr: Some("127.0.0.1:7788".into()),
            stdio: false,
            ..Default::default()
        },
        ..Default::default()
    };
    insp.push_protocol_event("publish", "socket 1", "k.ent", true, "ok", 1.2);
    let _ = insp.render_panel(&session, &online, 1280, 720, 2);
    let copy_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CopyMcp).then_some(*r))
        .expect("copy mcp button");
    assert_eq!(
        insp.on_mouse_button(
            (copy_rect.x + 8) as f64,
            (copy_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &online.protocol,
        ),
        InspectorAction::CopyAttachCommand("entelechy mcp --attach 127.0.0.1:7788".into())
    );

    let dbg_exec = pal.execute_for_console("hud", &mut session, &mut play);
    assert_eq!(
        dbg_exec.outcome,
        crate::cmd::CommandOutcome::Inspector(Some("debug".into()))
    );
    assert_eq!(InspectorTab::parse("debug"), Some(InspectorTab::Debug));
    assert_eq!(InspectorTab::parse("f10"), Some(InspectorTab::Debug));
    assert_eq!(InspectorTab::parse("session"), Some(InspectorTab::Session));
    assert_eq!(InspectorTab::parse("proto"), Some(InspectorTab::Session));
    assert_eq!(InspectorTab::parse("cmd"), Some(InspectorTab::Session));
}

#[test]
fn cmd_tab_lists_commands_autocompletes_params_ghosts_and_json_templates() {
    let mut session = make_param_session();
    let pal = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };

    // Opening SESSION keeps the stream clean when input is empty (popup hidden).
    insp.open_tab(InspectorTab::Session);
    assert!(insp.wants_keyboard());
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(!insp.cmd_popup_visible());
    assert!(insp.cmd_suggestions.is_empty());

    // Pressing Tab on empty input opens the catalog popup; clicking `mem` executes it.
    assert_eq!(
        insp.on_key("Tab", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.cmd_popup_visible());
    assert!(
        insp.cmd_suggestions.len() >= 20,
        "expected full command catalog on Tab, got {}",
        insp.cmd_suggestions.len()
    );
    let mem_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::CmdSuggestionRow(i)
                if insp
                    .cmd_suggestions
                    .get(*i)
                    .and_then(|s| s.quick_exec.as_deref())
                    == Some("mem") =>
            {
                Some(*r)
            }
            _ => None,
        })
        .expect("mem command row hit rect");
    assert_eq!(
        insp.on_mouse_button(
            (mem_rect.x + 8) as f64,
            (mem_rect.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::SubmitCommand("mem".into())
    );
    assert!(
        insp.wants_keyboard(),
        "clicking suggestion keeps CMD focused"
    );
    assert!(
        !insp.cmd_popup_visible(),
        "running command auto-closes popup"
    );

    // Typing `pa` immediately pops open matching commands and ArrowRight accepts ghost `param `.
    assert_eq!(
        insp.on_key("p", Some("p"), false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(
        insp.on_key("a", Some("a"), false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.cmd_popup_visible());
    assert_eq!(
        insp.cmd_suggestions
            .first()
            .and_then(|s| s.completion.as_deref()),
        Some("param ")
    );
    assert_eq!(
        insp.on_key("ArrowRight", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(insp.cmd_input, "param ");

    // Now live scene params (`gain`, `enabled`, `tint`) are listed; ArrowDown + Tab picks `enabled `.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.cmd_suggestions.iter().any(|s| s.primary == "gain"));
    assert!(insp.cmd_suggestions.iter().any(|s| s.primary == "enabled"));
    assert_eq!(
        insp.on_key("ArrowDown", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(
        insp.on_key("Tab", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(insp.cmd_input, "param enabled ");

    // Bool param value suggestions (`true` / `false`) execute on Enter after ArrowDown.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(insp.cmd_suggestions.len(), 2);
    assert_eq!(
        insp.on_key("ArrowDown", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(
        insp.on_key("Enter", None, false, &mut session, &pal, None),
        InspectorAction::SubmitCommand("param enabled false".into())
    );

    // Typing `{` opens JSON Creation Protocol templates; Esc dismisses popup while keeping focus.
    assert_eq!(
        insp.on_key("{", Some("{"), false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.cmd_popup_visible());
    assert!(
        insp.cmd_suggestions
            .iter()
            .any(|s| s.primary == r#"{"op":"status"}"#)
    );
    assert_eq!(
        insp.on_key("Escape", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert!(!insp.cmd_popup_visible());
    assert!(insp.wants_keyboard(), "first Escape dismisses popup only");
    assert_eq!(
        insp.on_key("Escape", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert!(!insp.wants_keyboard(), "second Escape blurs CMD focus");
}

#[test]
fn draggable_scrollbar_and_preview_image_port_classification() {
    let mut session = make_param_session();
    let node_id = entelechy_graph::NodeId::from("n");
    let (port, kind) = entelechy_stage::preview_port_and_kind(&session, &node_id);
    assert_eq!(port, "out");
    assert_eq!(kind, entelechy_stage::PreviewKind::Image);

    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    insp.open_tab(InspectorTab::Session);
    for i in 0..40 {
        insp.push_console_line(ConsoleLineKind::Info, format!("line {i}"));
    }
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let sb = insp
        .layout
        .scrollbars
        .iter()
        .copied()
        .find(|m| m.kind == ScrollKind::SessionStream)
        .expect("SESSION stream scrollbar");
    assert_eq!(insp.cmd_scroll_from_bottom, 0);
    // Click near top of scrollbar track -> jumps scroll toward top of log.
    let click_x = (sb.track.x + sb.track.w / 2) as f64;
    let top_y = (sb.track.y + 4) as f64;
    assert_eq!(
        insp.on_mouse_button(
            click_x,
            top_y,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(insp.is_scrubbing());
    assert!(insp.cmd_scroll_from_bottom > 0);
    // Drag down to bottom -> returns scroll back toward 0.
    let bot_y = (sb.track.y + sb.track.h) as f64;
    assert_eq!(
        insp.on_cursor_moved(click_x, bot_y, false, &mut session),
        InspectorAction::Consumed
    );
    assert_eq!(insp.cmd_scroll_from_bottom, 0);
    assert_eq!(
        insp.on_mouse_button(
            click_x,
            bot_y,
            false,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(!insp.is_scrubbing());
}

#[test]
fn soul_loop_hotspot_click_reset_all_proto_copy_and_wrap() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();

    // 1. PARAMS `reset all` appears when modified and resets every overridden param.
    session.set_param("gain", Value::Float(3.5)).unwrap();
    session.set_param("enabled", Value::Bool(false)).unwrap();
    insp.open_tab(InspectorTab::Graph);
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let rst_all = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ParamResetAll).then_some(*r))
        .expect("reset all button");
    assert_eq!(
        insp.on_mouse_button(
            (rst_all.x + 6) as f64,
            (rst_all.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::ParamsReset(2)
    );
    assert_eq!(session.params().get("gain"), Some(&Value::Float(1.0)));
    assert_eq!(session.params().get("enabled"), Some(&Value::Bool(true)));

    // 2. DEBUG clickable GPU hotspot toggles preview.
    insp.open_tab(InspectorTab::Debug);
    let dbg_info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        stats: hud::StatsSnapshot {
            busiest_nodes: vec![("n".into(), 2.2)],
            ..Default::default()
        },
        stage_worlds: 6,
        ..Default::default()
    };
    let _ = insp.render_panel(&session, &dbg_info, 1280, 720, 2);
    let hot_hits: Vec<Rect> = insp
        .layout
        .hits
        .iter()
        .filter_map(|(r, t)| match t {
            HitTarget::SelectPreviewNode(Some(id)) if id == "n" => Some(*r),
            _ => None,
        })
        .collect();
    assert!(
        hot_hits.len() >= 2,
        "expected both hotspot row and preview picker row for node `n`"
    );
    assert_eq!(
        insp.on_mouse_button(
            (hot_hits[0].x + 6) as f64,
            (hot_hits[0].y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &dbg_info.protocol,
        ),
        InspectorAction::SelectPreviewNode(Some("n".into()))
    );

    // 3. Unified SESSION stream interleaves AI protocol rows + multi-line detail + `[copy]`.
    insp.open_tab(InspectorTab::Session);
    insp.push_protocol_event(
        "compose",
        "socket 1",
        "kernels/game.ent, scene.esn",
        true,
        "written: kernels/game.ent, scene.esn\npublished: dodge.step@1 g7\n> kernel dodge.step@1() -> vec4\n> node sim = dodge.step@1();",
        12.4,
    );
    // Simulate Tab catalog being open before clicking the AI row; clicking must dismiss popup and reveal detail.
    insp.cmd_catalog_forced = true;
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let ev_row = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SelectProtocolEvent(1)).then_some(*r))
        .expect("ai protocol row in session stream");
    assert_eq!(
        insp.on_mouse_button(
            (ev_row.x + 8) as f64,
            (ev_row.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.selected_event, Some(1));
    assert!(
        !insp.cmd_catalog_forced,
        "clicking AI row dismisses autocomplete popup to reveal detail card"
    );
    assert!(
        insp.wants_keyboard(),
        "clicking AI row keeps session focused"
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let copy_ev = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::CopyProtocolEvent(1)).then_some(*r))
        .expect("session detail copy button");
    assert!(matches!(
        insp.on_mouse_button(
            (copy_ev.x + 4) as f64,
            (copy_ev.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::CopyText(ref s)
            if s.contains("#1 compose kernels/game.ent, scene.esn")
                && s.contains("published: dodge.step@1 g7")
                && s.contains("> kernel dodge.step@1")
    ));

    // 4. Long CMD output wraps cleanly into multiple visual lines.
    let wrapped = wrap_text_cols(
        "ent://0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        30,
        "  ",
    );
    assert!(wrapped.len() >= 3);
    assert!(wrapped[1].starts_with("  "));
}

#[test]
fn inspector_supports_dock_buttons_magnetic_header_drag_and_edge_resize() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    insp.open_tab(InspectorTab::Debug);
    assert_eq!(insp.dock(), InspectorDock::Bottom);

    // 1. Default Bottom dock splits DEBUG into 2 columns; click Left -> Bottom -> Float -> Right.
    let p_bot_init = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(p_bot_init.width, 1280);
    assert_eq!(
        p_bot_init.origin.map(|(_, y)| y + p_bot_init.height),
        Some(720)
    );
    let left_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SetDock(InspectorDock::Left)).then_some(*r))
        .expect("dock left button");
    assert_eq!(
        insp.on_mouse_button(
            (left_btn.x + 4) as f64,
            (left_btn.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert_eq!(insp.dock(), InspectorDock::Left);
    let p_left = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(p_left.origin, Some((0, 0)));

    let bot_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::SetDock(InspectorDock::Bottom)).then_some(*r))
        .expect("dock bottom button");
    let _ = insp.on_mouse_button(
        (bot_btn.x + 4) as f64,
        (bot_btn.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.dock(), InspectorDock::Bottom);
    let p_bot = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(p_bot.width, 1280);
    assert_eq!(p_bot.origin.map(|(_, y)| y + p_bot.height), Some(720));

    // Wide Bottom dock splits DEBUG into 2 columns so preview nodes stay clickable.
    let pv_hit = insp
        .layout
        .hits
        .iter()
        .find(|(_, t)| matches!(t, HitTarget::SelectPreviewNode(Some(_))));
    assert!(
        pv_hit.is_some(),
        "bottom dock DEBUG keeps preview picker visible"
    );

    // 2. Dragging header into the middle transitions smoothly to Float.
    let hdr = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::HeaderDrag).then_some(*r))
        .expect("header drag zone");
    let _ = insp.on_mouse_button(
        (hdr.x + 40) as f64,
        (hdr.y + 8) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.cursor_hint(), InspectorCursor::Grabbing);
    let _ = insp.on_cursor_moved(520.0, 220.0, false, &mut session);
    let _ = insp.on_mouse_button(
        520.0,
        220.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.dock(), InspectorDock::Float);
    let p_float = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(p_float.width < 1280 && p_float.height < 720);

    // 3. Dragging header near the right edge magnetically snaps back to Right.
    let hdr_f = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::HeaderDrag).then_some(*r))
        .expect("float header drag zone");
    let _ = insp.on_mouse_button(
        (hdr_f.x + 30) as f64,
        (hdr_f.y + 8) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_cursor_moved(1265.0, 180.0, false, &mut session);
    let _ = insp.on_mouse_button(
        1265.0,
        180.0,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.dock(), InspectorDock::Right);

    // 4. Dragging the left resize edge of Right dock widens the drawer cleanly
    //    without freezing full-viewport scene dimensions in default Overlay mode.
    let p_before = insp.render_panel(&session, &info, 1280, 720, 1);
    let edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Left)).then_some(*r))
        .expect("right dock left resize edge");
    let _ = insp.on_mouse_button(
        (edge.x + 2) as f64,
        (edge.y + 100) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_resizing_dock());
    assert!(insp.is_ui_gesture_active());
    assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
    let _ = insp.on_cursor_moved(
        (edge.x - 80) as f64,
        (edge.y + 100) as f64,
        false,
        &mut session,
    );
    let _ = insp.on_mouse_button(
        (edge.x - 80) as f64,
        (edge.y + 100) as f64,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let p_after = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(p_after.width > p_before.width + 60);

    // In 2-pane Split mode, resizing a docked edge engages `is_resizing_dock()`
    // so heavy 3D scene dimensions stay frozen until drag release.
    insp.set_dock_blend(DockBlend::Split);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let split_edge = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Left)).then_some(*r))
        .expect("split right dock left resize edge");
    let _ = insp.on_mouse_button(
        (split_edge.x + 2) as f64,
        (split_edge.y + 100) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.is_resizing_dock());
    let _ = insp.on_mouse_button(
        (split_edge.x + 2) as f64,
        (split_edge.y + 100) as f64,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_resizing_dock());
}

#[test]
fn houdini_graph_tab_selects_node_scopes_params_switches_layouts_and_double_click_previews() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    insp.open_tab(InspectorTab::Graph);
    assert_eq!(InspectorTab::parse("params"), Some(InspectorTab::Graph));
    assert_eq!(InspectorTab::parse("nebula"), Some(InspectorTab::Graph));
    assert_eq!(insp.graph_mode(), GraphLayoutMode::Nebula);

    // 1. Switch visual layouts via toolbar buttons: nebula -> ring -> flow -> seed -> nebula.
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    for mode in [
        GraphLayoutMode::Ring,
        GraphLayoutMode::Flow,
        GraphLayoutMode::Seed,
        GraphLayoutMode::Nebula,
    ] {
        let btn = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::GraphLayout(m) if *m == mode).then_some(*r))
            .expect("layout mode button");
        assert_eq!(
            insp.on_mouse_button(
                (btn.x + 4) as f64,
                (btn.y + 4) as f64,
                true,
                InspectorMouseButton::Left,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::Consumed
        );
        assert_eq!(insp.graph_mode(), mode);
        let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    }

    // 2. Click node `n` on the graph canvas -> selects `n` and surfaces its bound params + `[pv]`.
    let bounds = insp.layout.bounds.expect("drawer bounds");
    let _node_hit = insp
        .graph
        .items()
        .iter()
        .find(|i| i.id == "n")
        .expect("node `n` laid out");
    let cv_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas hit rect");
    let mut found_pt = None;
    'scan: for ly in (cv_rect.y - bounds.y)..(cv_rect.y - bounds.y + cv_rect.h) {
        for lx in (cv_rect.x - bounds.x)..(cv_rect.x - bounds.x + cv_rect.w) {
            if let Some(h) = insp.graph.hit_test_node(lx, ly)
                && h.id == "n"
            {
                found_pt = Some(((bounds.x + lx) as f64, (bounds.y + ly) as f64));
                break 'scan;
            }
        }
    }
    let (nx, ny) = found_pt.expect("rendered hit box for node `n`");
    let _ = insp.on_mouse_button(
        nx,
        ny,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_mouse_button(
        nx,
        ny,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.selected_graph_node(), Some("n"));

    // Re-render in Bottom dock (wide 2-column Graph + Houdini Params split).
    insp.set_dock(InspectorDock::Bottom);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamScrub { name, component: None } if name == "gain"
        )),
        "selected node `n` exposes its live `gain` param"
    );
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::SelectPreviewNode(Some(id)) if id == "n"
        )),
        "selected node `n` exposes its `[pv]` preview button"
    );

    // 3. Clicking empty canvas returns to Scene Global Params; then double-clicking `n`
    // emits the Houdini Display Flag preview action.
    let bounds2 = insp.layout.bounds.expect("bottom bounds");
    let cv2 = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("bottom graph canvas");
    let empty_x = (cv2.x + 3) as f64;
    let empty_y = (cv2.y + 3) as f64;
    let _ = insp.on_mouse_button(
        empty_x,
        empty_y,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let _ = insp.on_mouse_button(
        empty_x,
        empty_y,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(
        insp.selected_graph_node(),
        None,
        "clicking empty graph background returns to scene-level params"
    );
    let mut found2 = None;
    'scan2: for ly in (cv2.y - bounds2.y)..(cv2.y - bounds2.y + cv2.h) {
        for lx in (cv2.x - bounds2.x)..(cv2.x - bounds2.x + cv2.w) {
            if let Some(h) = insp.graph.hit_test_node(lx, ly)
                && h.id == "n"
            {
                found2 = Some(((bounds2.x + lx) as f64, (bounds2.y + ly) as f64));
                break 'scan2;
            }
        }
    }
    let (nx2, ny2) = found2.expect("rendered hit box for node `n` in bottom dock");
    let _ = insp.on_mouse_button(
        nx2,
        ny2,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let first_click = insp.on_mouse_button(
        nx2,
        ny2,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(first_click, InspectorAction::Consumed);
    let _ = insp.on_mouse_button(
        nx2,
        ny2,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    let dbl = insp.on_mouse_button(
        nx2,
        ny2,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(dbl, InspectorAction::SelectPreviewNode(Some("n".into())));

    // 4. Default integrated Overlay docking (Player stays 100% full-viewport),
    //    20% sheer default glass backdrop, seamless borderless alpha
    //    feathering, optional 2-pane Split toggle, and Maximize toggle.
    assert_eq!(insp.dock_blend(), DockBlend::Overlay);
    assert!((insp.glass_opacity() - 0.20).abs() < 0.005);
    insp.set_dock(InspectorDock::Bottom);
    let p_default_20 = insp.render_panel(&session, &info, 1280, 720, 1);
    let default_20_a = (p_default_20.pixels[(16 * p_default_20.width + 640) as usize] >> 24) & 0xFF;
    assert!(
        (35..=80).contains(&default_20_a),
        "default 20% opacity must produce sheer translucent header alpha (got {default_20_a})"
    );
    insp.set_glass_opacity(0.0);
    let p_clear = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!(
        (p_clear.pixels[(16 * p_clear.width + 640) as usize] >> 24) & 0xFF,
        0,
        "0% glass opacity must keep header/backdrop completely transparent"
    );
    insp.set_glass_opacity(0.875);
    let p_ov_bot = insp.render_panel(&session, &info, 1280, 720, 1);
    let top_row_a = (p_ov_bot.pixels[640] >> 24) & 0xFF;
    let body_row_a = (p_ov_bot.pixels[(16 * p_ov_bot.width + 640) as usize] >> 24) & 0xFF;
    assert!(
        top_row_a < 64 && body_row_a > top_row_a + 120,
        "Bottom Overlay dock must dissolve smoothly from transparent edge (top alpha={top_row_a}, header alpha={body_row_a})"
    );
    insp.set_dock(InspectorDock::Right);
    let p_ov_right = insp.render_panel(&session, &info, 1280, 720, 1);
    let left_edge_a =
        (p_ov_right.pixels[(p_ov_right.height / 2 * p_ov_right.width) as usize] >> 24) & 0xFF;
    let inner_a =
        (p_ov_right.pixels[(p_ov_right.height / 2 * p_ov_right.width + 12) as usize] >> 24) & 0xFF;
    assert!(
        left_edge_a < 64 && inner_a > left_edge_a + 120,
        "Right Overlay dock must dissolve smoothly without a hard vertical border (edge alpha={left_edge_a}, inner alpha={inner_a})"
    );
    for dock in [
        InspectorDock::Right,
        InspectorDock::Left,
        InspectorDock::Bottom,
        InspectorDock::Float,
    ] {
        insp.set_dock(dock);
        let vp = insp.scene_viewport(1280, 720, 1);
        assert_eq!(
            (vp.x, vp.y, vp.width, vp.height),
            (0, 0, 1280, 720),
            "Overlay dock ({dock:?}) must keep Player 100% full-viewport"
        );
        let svp = insp.stage_viewport(1280, 720, 1);
        assert_eq!(
            (svp.x, svp.y, svp.width, svp.height),
            (0, 0, 1280, 720),
            "Overlay dock ({dock:?}) must keep Multiverse Stage full-viewport"
        );
    }

    // Clicking the header Overlay/Split blend button switches into 2-pane Split mode.
    insp.set_dock(InspectorDock::Right);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let blend_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleDockBlend).then_some(*r))
        .expect("overlay/split dock blend button");
    let blend_act = insp.on_mouse_button(
        (blend_btn.x + 4) as f64,
        (blend_btn.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(blend_act, InspectorAction::Consumed);
    assert_eq!(insp.dock_blend(), DockBlend::Split);

    insp.set_dock(InspectorDock::Right);
    let vp_right = insp.scene_viewport(1280, 720, 1);
    assert_eq!(vp_right.x, 0);
    assert!(vp_right.width > 0 && vp_right.width < 1280);
    assert_eq!(vp_right.height, 720);

    insp.set_dock(InspectorDock::Left);
    let vp_left = insp.scene_viewport(1280, 720, 1);
    assert!(vp_left.x > 0 && vp_left.x + vp_left.width == 1280);

    insp.set_dock(InspectorDock::Bottom);
    let vp_bot = insp.scene_viewport(1280, 720, 1);
    assert_eq!(vp_bot.y, 0);
    assert!(vp_bot.height > 0 && vp_bot.height < 720);
    assert!(vp_bot.x > 0 && vp_bot.width < 1280);
    let native_aspect = 1280.0_f32 / 720.0;
    let bot_aspect = vp_bot.width as f32 / vp_bot.height as f32;
    assert!(
        (bot_aspect - native_aspect).abs() < 0.02,
        "Bottom split dock scene_viewport must preserve native window aspect ratio ({bot_aspect} vs {native_aspect})"
    );
    let stage_bot = insp.stage_viewport(1280, 720, 1);
    assert_eq!((stage_bot.x, stage_bot.width), (0, 1280));

    insp.set_dock(InspectorDock::Float);
    let vp_float = insp.scene_viewport(1280, 720, 1);
    assert_eq!(
        (vp_float.x, vp_float.y, vp_float.width, vp_float.height),
        (0, 0, 1280, 720)
    );
    insp.set_dock_blend(DockBlend::Overlay);
    assert_eq!(insp.dock_blend(), DockBlend::Overlay);

    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let max_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleMaximize).then_some(*r))
        .expect("maximize button");
    let _ = insp.on_mouse_button(
        (max_btn.x + 4) as f64,
        (max_btn.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.is_maximized());
    assert_eq!(insp.scene_viewport(1280, 720, 1).width, 0);
    let p_max = insp.render_panel(&session, &info, 1280, 720, 1);
    assert_eq!((p_max.width, p_max.height), (1280, 720));

    let sp_before = insp.graph_split_ratio;
    let sp_rect = insp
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
        .expect("wide graph/params splitter");
    let _ = insp.on_mouse_button(
        (sp_rect.x + 3) as f64,
        (sp_rect.y + 40) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
    let _ = insp.on_cursor_moved(
        (sp_rect.x + 140) as f64,
        (sp_rect.y + 40) as f64,
        false,
        &mut session,
    );
    let _ = insp.on_mouse_button(
        (sp_rect.x + 140) as f64,
        (sp_rect.y + 40) as f64,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(insp.graph_split_ratio > sp_before + 0.05);

    // 5. Folding the Parameter Pane to the edge expands the Node Graph canvas in both
    // wide (right edge rail) and narrow (bottom edge bar) layouts, and clicking the edge
    // rail restores the full Parameter Pane.
    assert!(!insp.is_graph_params_collapsed());
    let cv_before_fold = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas before fold");
    let fold_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleGraphParams).then_some(*r))
        .expect("wide param fold button");
    assert_eq!(
        insp.on_mouse_button(
            (fold_btn.x + 4) as f64,
            (fold_btn.y + 4) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(insp.is_graph_params_collapsed());
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let cv_folded_wide = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas folded wide");
    assert!(
        cv_folded_wide.w > cv_before_fold.w + 250,
        "folding param pane to right edge must expand graph canvas width ({} vs {})",
        cv_folded_wide.w,
        cv_before_fold.w
    );
    let edge_rail = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleGraphParams).then_some(*r))
        .expect("collapsed right edge rail");
    assert!(edge_rail.x > cv_folded_wide.x + cv_folded_wide.w);
    let _ = insp.on_mouse_button(
        (edge_rail.x + 4) as f64,
        (edge_rail.y + 40) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_graph_params_collapsed());

    // Narrow side dock folds to a horizontal bottom edge bar expanding graph height.
    insp.set_dock(InspectorDock::Right);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let cv_narrow_open = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("narrow graph canvas open");
    // Double-clicking the splitter toggles fold too.
    let sp_narrow = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| {
            matches!(
                t,
                HitTarget::PaneSplitter {
                    kind: SplitterKind::Graph,
                    wide: false
                }
            )
            .then_some(*r)
        })
        .expect("narrow graph/params splitter");
    for _ in 0..2 {
        let _ = insp.on_mouse_button(
            (sp_narrow.x + 20) as f64,
            (sp_narrow.y + 2) as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        );
        let _ = insp.on_mouse_button(
            (sp_narrow.x + 20) as f64,
            (sp_narrow.y + 2) as f64,
            false,
            InspectorMouseButton::Left,
            &mut session,
            &info.protocol,
        );
    }
    assert!(insp.is_graph_params_collapsed());
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let cv_narrow_folded = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("narrow graph canvas folded");
    assert!(
        cv_narrow_folded.h > cv_narrow_open.h + 150,
        "folding param pane to bottom edge must expand graph canvas height ({} vs {})",
        cv_narrow_folded.h,
        cv_narrow_open.h
    );
    let bot_bar = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleGraphParams).then_some(*r))
        .expect("collapsed bottom edge bar");
    assert!(bot_bar.y > cv_narrow_folded.y + cv_narrow_folded.h);
    let _ = insp.on_mouse_button(
        (bot_bar.x + 20) as f64,
        (bot_bar.y + 4) as f64,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(!insp.is_graph_params_collapsed());
}

#[test]
fn themes_cycle_via_header_button_and_render_distinct_palettes() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    insp.open_tab(InspectorTab::Graph);
    assert_eq!(insp.theme(), InspectorTheme::Soul);
    assert_eq!(InspectorTheme::parse("void"), Some(InspectorTheme::Soul));
    assert_eq!(InspectorTheme::parse("purple"), Some(InspectorTheme::Soul));
    assert_eq!(InspectorTheme::parse("dark"), Some(InspectorTheme::Dark));
    assert_eq!(InspectorTheme::parse("gold"), Some(InspectorTheme::Dark));
    assert_eq!(InspectorTheme::parse("anime"), Some(InspectorTheme::Anime));
    assert_eq!(
        InspectorTheme::parse("blender"),
        Some(InspectorTheme::Blender)
    );
    assert_eq!(InspectorTheme::parse("2.7x"), Some(InspectorTheme::Blender));

    let mut rendered_skins = Vec::new();
    for expected in InspectorTheme::ALL {
        assert_eq!(insp.theme(), expected);
        let panel = insp.render_panel(&session, &info, 1280, 720, 1);
        rendered_skins.push(panel.pixels);
        let theme_btn = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::CycleTheme).then_some(*r))
            .expect("header theme swatch button");
        assert_eq!(
            insp.on_mouse_button(
                (theme_btn.x + 4) as f64,
                (theme_btn.y + 4) as f64,
                true,
                InspectorMouseButton::Left,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::Consumed
        );
    }
    assert_eq!(
        insp.theme(),
        InspectorTheme::Soul,
        "4 clicks wrap cleanly back to Soul"
    );
    for i in 0..rendered_skins.len() {
        for j in (i + 1)..rendered_skins.len() {
            assert_ne!(
                rendered_skins[i], rendered_skins[j],
                "skin {i} and skin {j} must produce visibly distinct pixels"
            );
        }
    }
}

#[test]
fn middle_mouse_pans_graph_even_over_node_without_selecting_or_moving_it() {
    let mut session = make_param_session();
    let mut insp = Inspector::default();
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "gpu".into(),
        ..Default::default()
    };
    insp.open_tab(InspectorTab::Graph);
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    let bounds = insp.layout.bounds.expect("drawer bounds");
    let cv_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
        .expect("graph canvas rect");

    let mut found_pt = None;
    'scan: for ly in (cv_rect.y - bounds.y)..(cv_rect.y - bounds.y + cv_rect.h) {
        for lx in (cv_rect.x - bounds.x)..(cv_rect.x - bounds.x + cv_rect.w) {
            if let Some(h) = insp.graph.hit_test_node(lx, ly)
                && h.id == "n"
            {
                found_pt = Some(((bounds.x + lx) as f64, (bounds.y + ly) as f64));
                break 'scan;
            }
        }
    }
    let (nx, ny) = found_pt.expect("rendered hit box for node `n`");
    let node_pos_before = insp
        .graph
        .items()
        .iter()
        .find(|i| i.id == "n")
        .map(|i| (i.x, i.y))
        .expect("node `n` coords");
    let cam_before = insp.graph.camera_center();

    // Press MMB directly on top of node `n`, drag, and release.
    assert_eq!(
        insp.on_mouse_button(
            nx,
            ny,
            true,
            InspectorMouseButton::Middle,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );
    assert!(insp.is_ui_gesture_active());
    assert_eq!(insp.cursor_hint(), InspectorCursor::Grabbing);
    assert_eq!(
        insp.on_cursor_moved(nx + 90.0, ny - 45.0, false, &mut session),
        InspectorAction::Consumed
    );
    assert_eq!(
        insp.on_mouse_button(
            nx + 90.0,
            ny - 45.0,
            false,
            InspectorMouseButton::Middle,
            &mut session,
            &info.protocol,
        ),
        InspectorAction::Consumed
    );

    let node_pos_after = insp
        .graph
        .items()
        .iter()
        .find(|i| i.id == "n")
        .map(|i| (i.x, i.y))
        .expect("node `n` coords after MMB");
    let cam_after = insp.graph.camera_center();
    assert_eq!(
        node_pos_after, node_pos_before,
        "MMB pan must never drag or displace nodes underneath the cursor"
    );
    assert_eq!(
        insp.selected_graph_node(),
        None,
        "MMB pan must never alter node selection"
    );
    assert!(
        (cam_after.0 - cam_before.0).abs() > 10.0 || (cam_after.1 - cam_before.1).abs() > 10.0,
        "MMB drag must pan the graph camera: before={cam_before:?} after={cam_after:?}"
    );
}

fn make_dense_graph_session(node_count: usize) -> Session {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/dense_perf_test/scene.esn");
    let kern = PathBuf::from("/virtual/dense_perf_test/kernels/stage.ent");
    mem.write(
        &kern,
        b"kernel perf.src@1 {\n\
          requires { field.write; }\n\
          param gain: Float = 1.0;\n\
          output out: Image;\n\
          compute { return vec4(gain, 0.4, 0.8, 1.0); }\n\
        }\n\
        kernel perf.mix@1 {\n\
          requires { field.read; field.write; }\n\
          input a: Image;\n\
          input b: Image;\n\
          param mix_f: Float = 0.5;\n\
          output out: Image;\n\
          compute { return sample(a) * mix_f + sample(b) * (1.0 - mix_f); }\n\
        }\n",
    )
    .unwrap();
    let mut esn = String::from(
        "use \"kernels/stage.ent\";\n\
         param gain: Float = 1.2;\n\
         param mix_f: Float = 0.5;\n\
         param exposure: Float = 1.0;\n\
         param tint: Vec3 = vec3(0.8, 0.6, 0.3);\n\
         param active: Bool = true;\n\
         node n0: perf.src@1 { domain = vec2(4, 4); gain = gain; }\n\
         node n1: perf.src@1 { domain = vec2(4, 4); gain = exposure; }\n",
    );
    for i in 2..node_count {
        let a = i - 1;
        let b = i.saturating_sub(3);
        esn.push_str(&format!(
            "node n{i}: perf.mix@1 {{ domain = vec2(4, 4); a <- n{a}.out; b <- n{b}.out; mix_f = mix_f; }}\n"
        ));
    }
    esn.push_str(&format!("output result <- n{}.out;\n", node_count - 1));
    mem.write(&root, esn.as_bytes()).unwrap();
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
        "dense perf scene failed: {:?} ({events:?})",
        session.why_no_scene()
    );
    session
}

#[test]
fn benchmark_retina_ui_paths() {
    let session = make_dense_graph_session(24);
    let mut insp = Inspector::default();
    let mut info = InspectorFrameInfo {
        title: "dense_cosmos".into(),
        backend: "gpu".into(),
        frame_ms: Some(1.6),
        stats: hud::StatsSnapshot {
            interval_ms: 16.6,
            fps: 60.0,
            cpu_ms: 0.4,
            wait_ms: 0.1,
            gpu_ms: Some(1.4),
            present_ms: 14.2,
            between_ms: 0.05,
            busiest_nodes: (0..12)
                .map(|i| (format!("n{i}"), 0.08 + i as f64 * 0.02))
                .collect(),
            wait_nodes: Vec::new(),
            wait_after_ms: 0.0,
            frame: hud::FrameTelemetry::default(),
        },
        stage_branch: "main".into(),
        stage_worlds: 1,
        anim_time: 1.0,
        ..Default::default()
    };
    for i in 0..40 {
        insp.push_protocol_event(
            "publish",
            "websocket 1",
            format!("kernels/stage_{i}.ent"),
            true,
            format!("published perf.stage_{i}@1 (gen {i})\n> return vec4(0.8, 0.6, 0.3, 1.0);"),
            1.2,
        );
    }

    // 1. Maximized Retina 2560x1440 (scale=2) Card-LOD pan/rebuild vs anim tick.
    insp.open_tab(InspectorTab::Graph);
    insp.set_maximized(true);
    let mut reused = hud::Panel::default();
    insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);

    let iters = 10u32;
    let t0 = Instant::now();
    for i in 0..iters {
        insp.graph.pan_by(4.0, -2.0, 2);
        info.anim_time = 1.0 + i as f32 * 0.04;
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        assert_eq!((reused.width, reused.height), (2560, 1440));
    }
    let max_pan_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // Verify bit-for-bit parity between `render_graph_canvas_only` (pan/hover fast path)
    // and full `render_into_panel`, as well as `render_graph_animation_only`.
    insp.graph.pan_by(7.0, -5.0, 2);
    info.anim_time = 2.08;
    let canvas_dirty = insp
        .render_graph_canvas_only(&mut reused, &session, &info)
        .expect("cached graph canvas-only fast path");
    assert!(canvas_dirty.0 < canvas_dirty.1 && canvas_dirty.1 <= reused.height);
    let full_after_pan = insp.render_panel(&session, &info, 2560, 1440, 2);
    assert_eq!(
        reused.pixels, full_after_pan.pixels,
        "canvas-only pan fast path must be bit-identical to full render"
    );

    info.anim_time = 2.16;
    let dirty = insp
        .render_graph_animation_only(&mut reused, info.anim_time)
        .expect("cached graph anim fast path");
    assert!(dirty.0 < dirty.1 && dirty.1 <= reused.height);
    let full_check = insp.render_panel(&session, &info, 2560, 1440, 2);
    assert_eq!(
        reused.pixels, full_check.pixels,
        "24 Hz animation fast path must be bit-identical to full render"
    );

    let t1 = Instant::now();
    for i in 0..iters {
        info.anim_time = 2.0 + i as f32 * 0.04;
        let band = insp.render_graph_animation_only(&mut reused, info.anim_time);
        assert!(band.is_some());
    }
    let max_anim_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // 2. Maximized Retina Star-LOD (zoomed far out).
    for _ in 0..8 {
        insp.graph.zoom_at(600.0, 600.0, -1.0, 2);
    }
    let t2 = Instant::now();
    for i in 0..iters {
        insp.graph.pan_by(2.0, 1.0, 2);
        info.anim_time = 3.0 + i as f32 * 0.04;
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    }
    let star_pan_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // 3. Docked Right 2560x1440 (728x1440) Graph anim tick.
    insp.set_dock(InspectorDock::Right);
    insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    let dock_dirty = insp
        .render_graph_animation_only(&mut reused, 4.0)
        .expect("docked graph anim fast path");
    assert!(
        dock_dirty.1 - dock_dirty.0 < reused.height,
        "docked graph dirty band should be strictly smaller than full panel height"
    );
    let t3 = Instant::now();
    for i in 0..iters {
        info.anim_time = 4.0 + i as f32 * 0.04;
        let band = insp.render_graph_animation_only(&mut reused, info.anim_time);
        assert!(band.is_some());
    }
    let dock_anim_ms = t3.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // 4. Debug & Session tabs on Right Dock (728x1440).
    insp.open_tab(InspectorTab::Debug);
    insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    let t4 = Instant::now();
    for _ in 0..iters {
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    }
    let debug_ms = t4.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    insp.open_tab(InspectorTab::Session);
    insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    let t5 = Instant::now();
    for _ in 0..iters {
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
    }
    let session_ms = t5.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // 5. Large-game 150-node (~300 edges) Retina 2560x1440 canvas-only pan, L0-cached hover, & 24 Hz anim.
    let mega_session = make_dense_graph_session(150);
    let mut mega_insp = Inspector::default();
    mega_insp.open_tab(InspectorTab::Graph);
    mega_insp.set_maximized(true);
    mega_insp.set_theme(InspectorTheme::Dark);
    mega_insp.render_into_panel(&mut reused, &mega_session, &info, 2560, 1440, 2);
    let t6 = Instant::now();
    for i in 0..iters {
        mega_insp.graph.pan_by(5.0, -3.0, 2);
        info.anim_time = 5.0 + i as f32 * 0.04;
        let band = mega_insp.render_graph_canvas_only(&mut reused, &mega_session, &info);
        assert!(band.is_some());
    }
    let mega150_pan_ms = t6.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let rebuilds_before_hover = mega_insp.graph.backdrop_rebuilds();
    let t_hov = Instant::now();
    for i in 0..iters {
        let target = format!("n{}", (i as usize * 7) % 148);
        mega_insp.graph.set_hovered(Some(target));
        info.anim_time = 5.5 + i as f32 * 0.04;
        let band = mega_insp.render_graph_canvas_only(&mut reused, &mega_session, &info);
        assert!(band.is_some());
    }
    let mega150_hover_ms = t_hov.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    assert_eq!(
        mega_insp.graph.backdrop_rebuilds(),
        rebuilds_before_hover,
        "hovering across 150-node stars must achieve 100% L0 Backdrop Cache hit rate"
    );

    let t7 = Instant::now();
    for i in 0..iters {
        info.anim_time = 6.0 + i as f32 * 0.04;
        let band = mega_insp.render_graph_animation_only(&mut reused, info.anim_time);
        assert!(band.is_some());
    }
    let mega150_anim_ms = t7.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    eprintln!(
        "[UI PERF] max_card_pan={max_pan_ms:.2}ms | max_card_anim={max_anim_ms:.2}ms | \
         max_star_pan={star_pan_ms:.2}ms | dock_anim={dock_anim_ms:.2}ms | \
         debug={debug_ms:.2}ms | session={session_ms:.2}ms | \
         mega150_pan={mega150_pan_ms:.2}ms | mega150_hover={mega150_hover_ms:.2}ms | \
         mega150_anim={mega150_anim_ms:.2}ms"
    );
}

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
    assert_eq!(insp.selected_mention, Some(h.id));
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
    assert_eq!(insp.selected_event, Some(1));
    assert_eq!(insp.selected_mention, None);
    insp.sync_mentions(play.attention().mentions());
    assert_eq!(
        insp.selected_event,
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
    assert_eq!(insp.selected_mention, Some(h.id));
    assert_eq!(insp.selected_event, None);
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
    assert_eq!(insp.selected_mention, Some(reply_id));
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
    assert_eq!(insp.selected_mention, Some(m_ice.id));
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
    use super::GraphPaneMode;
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
        insp.selected_capsule_item.as_deref(),
        Some("kernels/glow.ent")
    );

    // 4. Dragging the CAPSULE pane splitter resizes the left/right ratio smoothly and double-click resets it.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    let cap_sp_before = insp.capsule_split_ratio;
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
        insp.capsule_split_ratio > cap_sp_before + 0.08,
        "dragging CAPSULE splitter right must widen left tree ({} -> {})",
        cap_sp_before,
        insp.capsule_split_ratio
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
    assert!((insp.capsule_split_ratio - 0.31).abs() < 1e-4);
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
        insp.capsule_cache
            .as_ref()
            .expect("capsule cache populated"),
    );
    let layout_arc = Arc::clone(
        insp.code_layout_cache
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
    assert!(insp.capsule_view_scroll > 0, "wheel must advance scroll");
    assert!(
        Arc::ptr_eq(&snap_arc, insp.capsule_cache.as_ref().unwrap()),
        "capsule snapshot cache must stay warm across scrolls (40 scrolls took {elapsed_ms:.2}ms)"
    );
    assert!(
        Arc::ptr_eq(&layout_arc, insp.code_layout_cache.as_ref().unwrap()),
        "code layout cache must stay warm across scrolls"
    );

    // Live edit + sync must invalidate both caches immediately so updated source shows.
    let updated = big_kernel.replace("steady-state layout test", "live hot-reloaded text");
    mem.write(&big_path, updated.as_bytes()).unwrap();
    let _ = session.sync();
    insp.render_into_panel(&mut panel, &session, &info, 1280, 720, 2);

    let new_snap = insp.capsule_cache.as_ref().unwrap();
    let new_layout = insp.code_layout_cache.as_ref().unwrap();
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
    use super::GraphPaneMode;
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
    use super::GraphPaneMode;
    use super::code_view::detect_code_blocks;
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
        insp.layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::SetGraphPane(super::GraphPaneMode::Kernel))),
        "expected header [kernel] tab on GRAPH right pane"
    );

    // Switching to `[kernel]` mode resolves the exact `.ent` source + doc comments from
    // `capsule_sources()` and wires `[open in CAPSULE]` to `kernels/law.ent`.
    insp.set_graph_pane_mode(super::GraphPaneMode::Kernel);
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
    insp2.set_graph_pane_mode(super::GraphPaneMode::Kernel);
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
}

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
    use super::GraphPaneMode;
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
    use super::GraphPaneMode;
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
    use super::GraphPaneMode;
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
    use super::GraphPaneMode;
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
fn param_pane_swiss_grid_capsules_int_steppers_grouping_and_true_color_swatches() {
    use entelechy_session::Store;
    let mem = Arc::new(entelechy_session::Memory::default());
    let root = PathBuf::from("/virtual/swiss_params/scene.esn");
    let src = r#"
param target: Vec3 = vec3(0.0, 0.88, 0.0);
param exposure: Float = 0.25;
param start_pose: Int = 0;
param start_mood: Int = 1;
param tint_col: Vec3 = vec3(0.2, 0.8, 0.4);
kernel k.p@1 {
  requires { field.write; }
  param target: Vec3 = vec3(0.0, 0.88, 0.0);
  param exposure: Float = 0.25;
  param start_pose: Int = 0;
  param start_mood: Int = 1;
  param tint_col: Vec3 = vec3(0.2, 0.8, 0.4);
  output out: Image;
  compute { return vec4(exposure, target.y, float(start_pose + start_mood) * 0.1 + tint_col.r, 1.0); }
}
node n: k.p@1 {
  domain = vec2(4, 4);
  target = target;
  exposure = exposure;
  start_pose = start_pose;
  start_mood = start_mood;
  tint_col = tint_col;
}
output main <- n.out;
"#;
    mem.write(&root, src.as_bytes()).unwrap();
    let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = Session::open_in(mem, &root, None, runtime);
    let events = session.sync();
    assert!(session.graph().is_some(), "scene failed: {events:?}");

    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_glass_opacity(0.0);
    let info = InspectorFrameInfo {
        title: "demo".into(),
        backend: "cpu".into(),
        ..Default::default()
    };
    let panel = insp.render_panel(&session, &info, 1280, 720, 1);
    let bounds = insp.layout.bounds.expect("drawer bounds");

    // 1. Contiguous `start_*` params automatically insert 1 group header:
    //    5 params + 1 `START` section header = 6 display items.
    assert_eq!(insp.layout.param_total_count, 6);

    // 2. Float capsule on 0% glass stays translucent (never an opaque 0xFF brick)
    //    while its bottom progress filament glows cleanly on the filled side.
    let exp_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub {
                name,
                component: None,
            } if name == "exposure" => Some(*r),
            _ => None,
        })
        .expect("exposure float capsule hit rect");
    let lx_right = (exp_rect.x + exp_rect.w - 36).saturating_sub(bounds.x);
    let lx_left = (exp_rect.x + 8).saturating_sub(bounds.x);
    let ly_top = (exp_rect.y + 2).saturating_sub(bounds.y);
    let trough_a = (panel.pixels[(ly_top * panel.width + lx_right) as usize] >> 24) & 0xFF;
    assert!(
        trough_a < 96,
        "0% glass float trough must stay sheer, not an opaque brick (got alpha={trough_a})"
    );
    let ly_bot = (exp_rect.y + exp_rect.h - 1).saturating_sub(bounds.y);
    let filled_fil_a = (panel.pixels[(ly_bot * panel.width + lx_left) as usize] >> 24) & 0xFF;
    assert!(
        filled_fil_a > 160,
        "bottom progress filament must glow crisply (got alpha={filled_fil_a})"
    );

    // 3. Int params render crisp `[ - | value | + ]` steppers whose `+` button
    //    increments `start_pose` directly from 0 -> 1.
    let inc_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamStepInt { name, delta, .. } if name == "start_pose" && *delta > 0 => {
                Some(*r)
            }
            _ => None,
        })
        .expect("int stepper `+` button for start_pose");
    let res = insp.on_mouse_button(
        f64::from(inc_rect.x + inc_rect.w / 2),
        f64::from(inc_rect.y + inc_rect.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &info.protocol,
    );
    assert!(matches!(
        res,
        InspectorAction::ParamChanged {
            ref name,
            value: Value::Int(1)
        } if name == "start_pose"
    ));

    // 4. Non-color Vec3 (`target = (0, 0.88, 0)`) must NOT paint a neon green swatch
    //    on its left label slot, while genuine color `tint_col` DOES paint its swatch.
    let target_x0 = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub {
                name,
                component: Some(0),
            } if name == "target" => Some(*r),
            _ => None,
        })
        .expect("target vec3 chip");
    let tint_x0 = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub {
                name,
                component: Some(0),
            } if name == "tint_col" => Some(*r),
            _ => None,
        })
        .expect("tint_col vec3 chip");
    let count_green_pixels = |row_y: u32, x_end: u32| -> usize {
        let mut count = 0usize;
        let ly0 = row_y.saturating_sub(bounds.y);
        let lx1 = x_end.saturating_sub(bounds.x);
        for dy in 0..14 {
            let py = ly0 + dy;
            if py >= panel.height {
                continue;
            }
            for px in 0..lx1.min(panel.width) {
                let w = panel.pixels[(py * panel.width + px) as usize];
                let a = (w >> 24) & 0xFF;
                let r = (w >> 16) & 0xFF;
                let g = (w >> 8) & 0xFF;
                let b = w & 0xFF;
                if a == 255 && g > 180 && r < 90 && b < 140 {
                    count += 1;
                }
            }
        }
        count
    };
    assert_eq!(
        count_green_pixels(target_x0.y, target_x0.x),
        0,
        "non-color position Vec3 `target` must not display a fake green swatch"
    );
    assert!(
        count_green_pixels(tint_x0.y, tint_x0.x) >= 24,
        "color Vec3 `tint_col` should render its color swatch gem"
    );

    // 5. Collapsed params rail melts cleanly into 0% sheer glass at rest.
    insp.set_graph_params_collapsed(true);
    let folded = insp.render_panel(&session, &info, 1280, 720, 1);
    let folded_bounds = insp.layout.bounds.expect("folded drawer bounds");
    let rail = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| matches!(t, HitTarget::ToggleGraphParams).then_some(*r))
        .expect("collapsed params rail hit target");
    let rx_in = (rail.x + rail.w - 2).saturating_sub(folded_bounds.x);
    let ry_in = (rail.y + 3).saturating_sub(folded_bounds.y);
    let rail_bg_a = (folded.pixels[(ry_in * folded.width + rx_in) as usize] >> 24) & 0xFF;
    assert_eq!(
        rail_bg_a, 0,
        "collapsed params rail must stay sheer at rest on 0% glass (got alpha={rail_bg_a})"
    );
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
    let saved_ratio = insp.graph_split_ratio;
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
                    side: super::PaneCollapse::First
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
                    side: super::PaneCollapse::None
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
    assert!((insp.graph_split_ratio - saved_ratio).abs() < 1e-4);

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
        super::PaneCollapse::First
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 1);
    assert!(insp.layout.hits.iter().any(|(_, t)| matches!(
        t,
        HitTarget::SplitterFold {
            kind: SplitterKind::Debug,
            side: super::PaneCollapse::None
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
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::First);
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
    insp.set_splitter_collapse(SplitterKind::Capsule, super::PaneCollapse::Second);
    insp.set_splitter_collapse(SplitterKind::Debug, super::PaneCollapse::First);
    insp.set_splitter_collapse(SplitterKind::Session, super::PaneCollapse::Second);

    insp.on_scene_switch();
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Graph),
        super::PaneCollapse::First,
        "folded Graph canvas must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Capsule),
        super::PaneCollapse::Second,
        "folded Capsule viewer must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Debug),
        super::PaneCollapse::First,
        "folded Debug pane must survive loading a new scene or capsule"
    );
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Session),
        super::PaneCollapse::Second,
        "folded Session pane must survive loading a new scene or capsule"
    );
    assert!(!insp.wants_graph_animation());

    // 4. Layout export/import round-trips all 4 bidirectional collapse states verbatim.
    let saved = insp.export_layout_state();
    let mut restored = Inspector::default();
    restored.import_layout_state(&saved);
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Graph),
        super::PaneCollapse::First
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Capsule),
        super::PaneCollapse::Second
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Debug),
        super::PaneCollapse::First
    );
    assert_eq!(
        restored.splitter_collapse(SplitterKind::Session),
        super::PaneCollapse::Second
    );
    assert!(!restored.wants_graph_animation());

    // Also confirm opposite fold sides survive `on_scene_switch` + layout round-trip.
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::Second);
    insp.set_splitter_collapse(SplitterKind::Capsule, super::PaneCollapse::First);
    insp.on_scene_switch();
    assert!(insp.is_graph_params_collapsed());
    assert_eq!(
        insp.splitter_collapse(SplitterKind::Capsule),
        super::PaneCollapse::First
    );
    let saved_alt = insp.export_layout_state();
    let mut restored_alt = Inspector::default();
    restored_alt.import_layout_state(&saved_alt);
    assert_eq!(
        restored_alt.splitter_collapse(SplitterKind::Graph),
        super::PaneCollapse::Second
    );
    assert_eq!(
        restored_alt.splitter_collapse(SplitterKind::Capsule),
        super::PaneCollapse::First
    );
}

#[test]
fn param_pane_dropdown_segmented_pills_color_popover_folding_groups_range_and_wide_types() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;

    let store = Arc::new(Memory::default());
    let root = Path::new("/virtual/studio_widgets/scene.esn");
    let kern = Path::new("/virtual/studio_widgets/kernels/studio_widgets.ent");
    store
        .write(
            kern,
            br#"
type Quality = enum { Low, Med, High };

kernel sw.demo@1 {
    requires { field.write; }
    output result: Image;

    @group("Pose")
    @param(options = "auto=-1,idle=0,smile=1,wink=2,surprised=3,angry=4")
    param pose: Int = 0;

    @group("Pose")
    param quality: Quality = Quality.Med;

    @param(widget = "dropdown", options = "day=0,dusk=1,night=2")
    param lighting_preset: Int = 0;

    @color
    @group("Look")
    param tint: Vec4 = vec4(0.2, 0.4, 0.8, 0.9);

    @range(0.0, 2.0, 0.25)
    @group("Look")
    param exposure: Float = 1.0;

    @param(widget = "button", icon = "reset")
    param reseed: Int = 0;

    param seed_long: Long = 100;
    param world_pos: DVec3 = dvec3(1.0, 2.0, 3.0);
    param grid_dim: LVec2 = lvec2(16, 32);

    compute {
        let q = float(quality) * 0.1 + float(pose) * 0.01 + float(lighting_preset) * 0.05;
        let s = float(reseed) * 0.001 + float(seed_long) * 0.0001 + float(world_pos.x) * 0.01 + float(grid_dim.x) * 0.001;
        return vec4(tint.x * exposure + q + s, tint.y, tint.z, tint.w);
    }
}
"#,
        )
        .expect("write kernel");
    store
        .write(
            root,
            br#"
use "kernels/studio_widgets.ent";

param pose: Int = 0;
param quality: Int = 1;
param lighting_preset: Int = 0;
param tint: Vec4 = vec4(0.2, 0.4, 0.8, 0.9);
param exposure: Float = 1.0;
param reseed: Int = 0;
param seed_long: Long = 100;
param world_pos: DVec3 = dvec3(1.0, 2.0, 3.0);
param grid_dim: LVec2 = lvec2(16, 32);

node main: sw.demo@1 {
    domain = vec2(8, 8);
    pose = pose;
    quality = quality;
    lighting_preset = lighting_preset;
    tint = tint;
    exposure = exposure;
    reseed = reseed;
    seed_long = seed_long;
    world_pos = world_pos;
    grid_dim = grid_dim;
}
output result <- main.result;
"#,
        )
        .expect("write scene");

    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, root, None, runtime);
    let _ = session.sync_settled();
    assert!(
        session.graph().is_some(),
        "scene must compile cleanly: {:?}",
        session.why_no_scene()
    );

    let info = InspectorFrameInfo {
        title: "widget_demo".to_owned(),
        backend: "cpu".to_owned(),
        ..Default::default()
    };
    let proto = info.protocol.clone();
    let palette = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Right);
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::First);

    // Render full-height right-docked Params pane so all groups & widgets are visible.
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);

    // 1. Short 3-option `enum Quality` auto-renders inline Segmented Pills (`ParamSetInt`).
    let high_pill = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamSetInt {
                name,
                value: 2,
                label,
            } if name == "quality" && label.eq_ignore_ascii_case("High") => Some(*r),
            _ => None,
        })
        .expect("3-option enum must auto-render inline segmented pills");
    let act = insp.on_mouse_button(
        f64::from(high_pill.x + high_pill.w / 2),
        f64::from(high_pill.y + high_pill.h / 2),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        act,
        InspectorAction::ParamChanged {
            name: "quality".to_owned(),
            value: Value::Int(2)
        }
    );

    // 2. Explicit `widget = "dropdown"` forces Dropdown even on 3 options, and 6-option
    //    `@param(options = ...)` auto-renders as Dropdown!
    let pose_dd = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenDropdown { name, options, .. }
                if name == "pose" && options.len() == 6 =>
            {
                Some(*r)
            }
            _ => None,
        })
        .expect("6-option @param(options = ...) must render as Dropdown capsule");
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamOpenDropdown { name, options, .. }
                if name == "lighting_preset" && options.len() == 3
        )),
        "explicit widget=\"dropdown\" must force Dropdown even for 3 options"
    );

    // Scroll-first ergonomics: plain wheel over closed dropdown must NOT hijack & mutate it;
    // holding Alt (`Alt+wheel`) explicitly cycles to the next option (`idle=0` -> `smile=1`).
    let plain_wheel = insp.on_wheel(
        f64::from(pose_dd.x + 12),
        f64::from(pose_dd.y + 6),
        1.0,
        false,
        &mut session,
    );
    assert_eq!(plain_wheel, InspectorAction::Consumed);
    assert_eq!(
        session.params().get("pose"),
        None,
        "plain wheel must stay scroll-first and never silently mutate closed dropdowns"
    );
    insp.set_alt_held(true);
    let wheel_act = insp.on_wheel(
        f64::from(pose_dd.x + 12),
        f64::from(pose_dd.y + 6),
        1.0,
        false,
        &mut session,
    );
    insp.set_alt_held(false);
    assert_eq!(
        wheel_act,
        InspectorAction::ParamChanged {
            name: "pose".to_owned(),
            value: Value::Int(1)
        }
    );

    // Click dropdown -> opens floating glass Popover, live-filters with typing, Enter picks!
    let _ = insp.on_mouse_button(
        f64::from(pose_dd.x + 12),
        f64::from(pose_dd.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(insp.wants_keyboard());
    assert!(!insp.wants_graph_animation());
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let _ = insp.on_key_ext("s", Some("s"), false, false, &mut session, &palette, None);
    let _ = insp.on_key_ext("u", Some("u"), false, false, &mut session, &palette, None);
    let _ = insp.on_key_ext("r", Some("r"), false, false, &mut session, &palette, None);
    let pick_act = insp.on_key_ext("Enter", None, false, false, &mut session, &palette, None);
    assert_eq!(
        pick_act,
        InspectorAction::ParamChanged {
            name: "pose".to_owned(),
            value: Value::Int(3)
        },
        "typing 'sur' + Enter in Dropdown popover must select `surprised=3`"
    );
    assert!(!insp.wants_keyboard(), "popover closes cleanly after pick");

    // 3. Clickable Color Swatch opens Floating Glass HSV + Alpha + #HEX Color Picker!
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let swatch_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenColor { name, .. } if name == "tint" => Some(*r),
            _ => None,
        })
        .expect("@color param must expose clickable swatch trigger");
    let _ = insp.on_mouse_button(
        f64::from(swatch_rect.x + 4),
        f64::from(swatch_rect.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let (sv_cx, sv_cy, orig_cx, orig_cy, hex_cx, hex_cy) = match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::Color(cp)) => (
            f64::from(cp.sv_rect.x + cp.sv_rect.w - 2),
            f64::from(cp.sv_rect.y + 2),
            f64::from(cp.orig_rect.x + 4),
            f64::from(cp.orig_rect.y + 4),
            f64::from(cp.hex_rect.x + 6),
            f64::from(cp.hex_rect.y + 6),
        ),
        other => panic!("expected Color popover, got {other:?}"),
    };
    // Click top-right of SV square -> vivid full-sat full-value color live!
    let sv_act = insp.on_mouse_button(
        sv_cx,
        sv_cy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert!(matches!(sv_act, InspectorAction::ParamChanged { ref name, .. } if name == "tint"));
    let _ = insp.on_mouse_button(
        sv_cx,
        sv_cy,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    // Click `orig` swatch half -> reverts cleanly to original RGBA!
    let _ = insp.on_mouse_button(
        orig_cx,
        orig_cy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        session.params().get("tint"),
        Some(&Value::Vec4([0.2, 0.4, 0.8, 0.9]))
    );
    // Click `#HEX` field, clear, type `#FF0080CC`, press Enter -> updates RGBA!
    let _ = insp.on_mouse_button(
        hex_cx,
        hex_cy,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &palette, None);
    for ch in "#FF0080CC".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &palette, None);
    }
    let hex_act = insp.on_key_ext("Enter", None, false, false, &mut session, &palette, None);
    match hex_act {
        InspectorAction::ParamChanged {
            name,
            value: Value::Vec4(v),
        } => {
            assert_eq!(name, "tint");
            assert!((v[0] - 1.0).abs() < 0.01);
            assert!(v[1].abs() < 0.01);
            assert!((v[2] - 0.502).abs() < 0.01);
            assert!((v[3] - 0.8).abs() < 0.01);
        }
        other => panic!("expected Vec4 hex update, got {other:?}"),
    }
    // Escape closes color popover cleanly.
    let _ = insp.on_key_ext("Escape", None, false, false, &mut session, &palette, None);
    assert!(insp.param_popover.is_none());

    // 4. `@range(0.0, 2.0, 0.25)` clamps and steps continuous scrub cleanly!
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let exp_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub {
                name,
                component: None,
            } if name == "exposure" => Some(*r),
            _ => None,
        })
        .expect("exposure float capsule");
    let ex = f64::from(exp_rect.x + 20);
    let ey = f64::from(exp_rect.y + 6);
    let _ = insp.on_mouse_button(
        ex,
        ey,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_cursor_moved(ex + 500.0, ey, false, &mut session);
    assert_eq!(
        session.params().get("exposure"),
        Some(&Value::Float(2.0)),
        "dragging far right must clamp cleanly to @range max = 2.0"
    );
    let _ = insp.on_cursor_moved(ex - 500.0, ey, false, &mut session);
    assert_eq!(
        session.params().get("exposure"),
        Some(&Value::Float(0.0)),
        "dragging far left must clamp cleanly to @range min = 0.0"
    );
    let _ = insp.on_mouse_button(
        ex,
        ey,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );

    // 5. `@param(widget = "button")` renders clickable trigger incrementing `reseed` by +1!
    let btn_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamStepInt { name, delta: 1, .. } if name == "reseed" => Some(*r),
            _ => None,
        })
        .expect("button widget in Params pane");
    let btn_act = insp.on_mouse_button(
        f64::from(btn_rect.x + 8),
        f64::from(btn_rect.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        btn_act,
        InspectorAction::ParamChanged {
            name: "reseed".to_owned(),
            value: Value::Int(1)
        }
    );

    // 6. Wide ABI types (`Long`, `DVec3`, `LVec2`) all expose interactive widgets (not read-only text)!
    let long_inc = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamStepInt { name, delta: 1, .. } if name == "seed_long" => Some(*r),
            _ => None,
        })
        .expect("Long param must render interactive stepper");
    let long_act = insp.on_mouse_button(
        f64::from(long_inc.x + 4),
        f64::from(long_inc.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        long_act,
        InspectorAction::ParamChanged {
            name: "seed_long".to_owned(),
            value: Value::Long(101)
        }
    );
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamScrub {
                name,
                component: Some(2)
            } if name == "world_pos"
        )),
        "DVec3 must render interactive per-axis chips"
    );
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamScrub {
                name,
                component: Some(1)
            } if name == "grid_dim"
        )),
        "LVec2 must render interactive per-axis chips"
    );

    // 7. Collapsible `@group("Pose")` header folds child rows and search reveals them again!
    let pose_group = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ToggleParamGroup(k) if k == "g:pose" => Some(*r),
            _ => None,
        })
        .expect("explicit @group(\"Pose\") header");
    let _ = insp.on_mouse_button(
        f64::from(pose_group.x + 8),
        f64::from(pose_group.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    assert!(
        !insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamOpenDropdown { name, .. } if name == "pose"
        )),
        "folding @group(\"Pose\") must hide child controls cleanly"
    );
    // Opening search temporarily surfaces matches inside folded groups.
    insp.open_search();
    let _ = insp.on_key_ext("p", Some("p"), false, false, &mut session, &palette, None);
    let _ = insp.on_key_ext("o", Some("o"), false, false, &mut session, &palette, None);
    let _ = insp.on_key_ext("s", Some("s"), false, false, &mut session, &palette, None);
    let _ = insp.on_key_ext("e", Some("e"), false, false, &mut session, &palette, None);
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    assert!(
        insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamOpenDropdown { name, .. } if name == "pose"
        )),
        "active Studio search must surface matching params inside folded groups"
    );
}

#[test]
fn param_pane_phase2_semantic_formats_flags_xy_pad_dir_sphere_matrix_and_record_expansion() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;

    let store = Arc::new(Memory::default());
    let root = Path::new("/virtual/studio_phase2/scene.esn");
    let kern = Path::new("/virtual/studio_phase2/kernels/math_widgets.ent");
    store
        .write(
            kern,
            br#"
struct Spec { enabled: Bool; count: Int; gain: Float; }

kernel mw.demo@1 {
    requires { field.write; }
    output result: Image;

    @param(widget = "angle", min = 0.0, max = 360.0)
    param spin: Float = 45.0;

    @param(widget = "percent")
    param sheen: Float = 0.65;

    @param(widget = "readonly")
    param telemetry_load: Float = 0.42;

    @param(widget = "flags", options = "Grid=1,Rings=2,Halo=4")
    param layers: Int = 5;

    @param(widget = "xy", min = -2.0, max = 2.0)
    param offset_xy: Vec2 = vec2(0.25, -0.5);

    @param(widget = "dir")
    param sun_dir: Vec3 = vec3(0.0, 0.6, 0.8);

    param xform: Mat3 = mat3(1.0);

    param spec: Spec = Spec { enabled: true, count: 3, gain: 0.5 };

    compute {
        let m = xform * sun_dir;
        let on = if spec.enabled { spec.gain } else { 0.0 };
        return vec4(
            clamp(spin * 0.001 + sheen + telemetry_load + float(layers) * 0.01 + offset_xy.x + m.x + on + float(spec.count) * 0.01, 0.0, 1.0),
            0.2,
            0.4,
            1.0
        );
    }
}
"#,
        )
        .expect("write kernel");
    store
        .write(
            root,
            br#"
use "kernels/math_widgets.ent";

param spin: Float = 45.0;
param sheen: Float = 0.65;
param telemetry_load: Float = 0.42;
param layers: Int = 5;
param offset_xy: Vec2 = vec2(0.25, -0.5);
param sun_dir: Vec3 = vec3(0.0, 0.6, 0.8);
param xform: Mat3 = mat3(1.0);
param spec: Spec = Spec { enabled: true, count: 3, gain: 0.5 };

node main: mw.demo@1 {
    domain = vec2(4, 4);
    spin = spin;
    sheen = sheen;
    telemetry_load = telemetry_load;
    layers = layers;
    offset_xy = offset_xy;
    sun_dir = sun_dir;
    xform = xform;
    spec = spec;
}
output result <- main.result;
"#,
        )
        .expect("write scene");

    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, root, None, runtime);
    let _ = session.sync_settled();
    assert!(
        session.graph().is_some(),
        "phase2 scene must compile cleanly: {:?}",
        session.why_no_scene()
    );

    let info = InspectorFrameInfo {
        title: "phase2".to_owned(),
        backend: "cpu".to_owned(),
        ..Default::default()
    };
    let proto = info.protocol.clone();
    let palette = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Right);
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::First);
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);

    // 1. `readonly` param must never expose an editable scrub hit target.
    assert!(
        !insp.layout.hits.iter().any(|(_, t)| matches!(
            t,
            HitTarget::ParamScrub { name, .. } if name == "telemetry_load"
        )),
        "readonly param must stay strictly non-editable"
    );

    // 2. `percent` accepts inline `%` input (`40%` -> `0.4`) and `angle` accepts `90°` -> `90.0`.
    let sheen_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub { name, .. } if name == "sheen" => Some(*r),
            _ => None,
        })
        .expect("sheen percent capsule");
    let _ = insp.on_mouse_button(
        f64::from(sheen_rect.x + 12),
        f64::from(sheen_rect.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        f64::from(sheen_rect.x + 12),
        f64::from(sheen_rect.y + 6),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &palette, None);
    for ch in "40%".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &palette, None);
    }
    let pct_act = insp.on_key_ext("Enter", None, false, false, &mut session, &palette, None);
    assert_eq!(
        pct_act,
        InspectorAction::ParamChanged {
            name: "sheen".to_owned(),
            value: Value::Float(0.4)
        }
    );

    // 3. Bitmask `flags` toggles individual bit (`5 ^ 2 = 7`, then `7 ^ 1 = 6`).
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let rings_flag = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamToggleFlag { name, mask: 2, .. } if name == "layers" => Some(*r),
            _ => None,
        })
        .expect("Rings=2 flag toggle chip");
    let flag_act = insp.on_mouse_button(
        f64::from(rings_flag.x + 6),
        f64::from(rings_flag.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        flag_act,
        InspectorAction::ParamChanged {
            name: "layers".to_owned(),
            value: Value::Int(7)
        }
    );

    // 4. 2D XY Touchpad Popover opens, drags live, snaps to [0], and reverts to [orig].
    let xy_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenXyPad { name, .. } if name == "offset_xy" => Some(*r),
            _ => None,
        })
        .expect("XY mini badge trigger");
    let _ = insp.on_mouse_button(
        f64::from(xy_btn.x + 4),
        f64::from(xy_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let (pad_rx, pad_ry, zero_rx, zero_ry, orig_rx, orig_ry) = match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::XyPad(xy)) => (
            f64::from(xy.pad_rect.x + xy.pad_rect.w - 2),
            f64::from(xy.pad_rect.y + 2),
            f64::from(xy.zero_rect.x + 4),
            f64::from(xy.zero_rect.y + 4),
            f64::from(xy.orig_rect.x + 4),
            f64::from(xy.orig_rect.y + 4),
        ),
        other => panic!("expected XyPad popover, got {other:?}"),
    };
    let _ = insp.on_mouse_button(
        pad_rx,
        pad_ry,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        pad_rx,
        pad_ry,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    match session.params().get("offset_xy") {
        Some(Value::Vec2([x, y])) => {
            assert!(
                *x > 1.5 && *y > 1.5,
                "top-right of XY pad must map near (+2,+2), got ({x},{y})"
            );
        }
        other => panic!("expected Vec2 update, got {other:?}"),
    }
    let _ = insp.on_mouse_button(
        zero_rx,
        zero_ry,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        session.params().get("offset_xy"),
        Some(&Value::Vec2([0.0, 0.0]))
    );
    let _ = insp.on_mouse_button(
        orig_rx,
        orig_ry,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        session.params().get("offset_xy"),
        Some(&Value::Vec2([0.25, -0.5]))
    );
    // Wheel inside XY pad zooms range (`[-2, 2]` -> `[-1, 1]`), and wheel outside dismisses it.
    let _ = insp.on_wheel(pad_rx - 10.0, pad_ry + 10.0, 1.0, false, &mut session);
    match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::XyPad(xy)) => {
            assert!(
                (xy.max_v - 1.0).abs() < 0.01 && (xy.min_v + 1.0).abs() < 0.01,
                "wheel up inside XY pad must halve range to [-1, 1], got [{}, {}]",
                xy.min_v,
                xy.max_v
            );
        }
        other => panic!("expected XyPad popover after zoom, got {other:?}"),
    }
    let _ = insp.on_wheel(
        f64::from(insp.layout.bounds.expect("bounds").x + 10),
        f64::from(insp.layout.bounds.expect("bounds").y + 10),
        -1.0,
        false,
        &mut session,
    );
    assert!(
        insp.param_popover.is_none(),
        "wheel outside open popover must dismiss it so it never detaches on scroll"
    );

    // 5. 3D Direction Sphere Popover drags unit vector, flips hemisphere [+Z/-Z], and reverts.
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let dir_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenDirSphere { name, .. } if name == "sun_dir" => Some(*r),
            _ => None,
        })
        .expect("3D dir sphere mini badge trigger");
    let _ = insp.on_mouse_button(
        f64::from(dir_btn.x + 4),
        f64::from(dir_btn.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let (sp_x, sp_y, hemi_x, hemi_y) = match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::DirSphere(ds)) => (
            f64::from(ds.sphere_rect.x + ds.sphere_rect.w * 3 / 4),
            f64::from(ds.sphere_rect.y + ds.sphere_rect.h / 4),
            f64::from(ds.hemi_rect.x + 6),
            f64::from(ds.hemi_rect.y + 6),
        ),
        other => panic!("expected DirSphere popover, got {other:?}"),
    };
    let _ = insp.on_mouse_button(
        sp_x,
        sp_y,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        sp_x,
        sp_y,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    match session.params().get("sun_dir") {
        Some(Value::Vec3([x, y, z])) => {
            let len = (x * x + y * y + z * z).sqrt();
            assert!(
                (len - 1.0).abs() < 0.02,
                "direction sphere must stay unit normalized, len={len}"
            );
            assert!(*x > 0.2 && *y > 0.2 && *z > 0.0);
        }
        other => panic!("expected normalized Vec3, got {other:?}"),
    }
    let _ = insp.on_mouse_button(
        hemi_x,
        hemi_y,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    match session.params().get("sun_dir") {
        Some(Value::Vec3([x, y, z])) => {
            let len = (x * x + y * y + z * z).sqrt();
            assert!(*z < 0.0, "hemisphere flip must negate Z");
            assert!(
                (len - 1.0).abs() < 0.02,
                "hemisphere flip must preserve unit norm, len={len}"
            );
        }
        other => panic!("expected Vec3 after hemisphere flip, got {other:?}"),
    }
    let _ = insp.on_key_ext("Escape", None, false, false, &mut session, &palette, None);

    // 6. Mat3 opens Matrix Popover, wheels cell, types + Tab advances, and [id] resets identity.
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let mat_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenMatrix { name, .. } if name == "xform" => Some(*r),
            _ => None,
        })
        .expect("Mat3 summary capsule trigger");
    let _ = insp.on_mouse_button(
        f64::from(mat_btn.x + 12),
        f64::from(mat_btn.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let (c0_x, c0_y, id_x, id_y) = match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::Matrix(mp)) => {
            assert_eq!(mp.dim, 3);
            assert_eq!(mp.cell_rects.len(), 9);
            (
                f64::from(mp.cell_rects[0].0.x + 8),
                f64::from(mp.cell_rects[0].0.y + 6),
                f64::from(mp.id_rect.x + 6),
                f64::from(mp.id_rect.y + 6),
            )
        }
        other => panic!("expected Matrix popover, got {other:?}"),
    };
    let _ = insp.on_wheel(c0_x, c0_y, 1.0, false, &mut session);
    match session.params().get("xform") {
        Some(Value::Mat3(m)) => assert!(
            (m[0] - 1.1).abs() < 0.01,
            "wheel must nudge cell 0 -> 1.1, got {}",
            m[0]
        ),
        other => panic!("expected Mat3, got {other:?}"),
    }
    // Click cell 0 without dragging to open inline edit, type 2.5, press Tab to advance & commit.
    let _ = insp.on_mouse_button(
        c0_x,
        c0_y,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        c0_x,
        c0_y,
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &palette, None);
    for ch in "2.5".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &palette, None);
    }
    let _ = insp.on_key_ext("Tab", None, false, false, &mut session, &palette, None);
    match session.params().get("xform") {
        Some(Value::Mat3(m)) => assert!(
            (m[0] - 2.5).abs() < 0.01,
            "Tab commit must set cell 0 -> 2.5, got {}",
            m[0]
        ),
        other => panic!("expected Mat3 after Tab commit, got {other:?}"),
    }
    assert!(
        matches!(
            insp.param_popover.as_ref(),
            Some(super::param_popovers::ParamPopover::Matrix(mp))
                if mp.editing.as_ref().is_some_and(|e| e.cell_idx == 3)
        ),
        "Tab from (row 0, col 0) must advance to (row 0, col 1) = col-major idx 3"
    );
    let _ = insp.on_mouse_button(
        id_x,
        id_y,
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    match session.params().get("xform") {
        Some(Value::Mat3(m)) => assert!((m[0] - 1.0).abs() < 1e-4 && m[1].abs() < 1e-4),
        other => panic!("expected identity Mat3, got {other:?}"),
    }
    let _ = insp.on_key_ext("Escape", None, false, false, &mut session, &palette, None);

    // 7. Record (`struct Spec`) resolves real IR struct & field names and expands inline child fields!
    let spec_meta = insp
        .lookup_param_ui_meta(&session, None, "spec")
        .expect("IR struct metadata for `spec`");
    assert_eq!(spec_meta.struct_name.as_deref(), Some("Spec"));
    assert_eq!(
        spec_meta.struct_fields,
        vec!["enabled".to_owned(), "count".to_owned(), "gain".to_owned()]
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let rec_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ToggleRecordParam(k) if k == "rec:scene:spec" => Some(*r),
            _ => None,
        })
        .expect("Record disclosure capsule");
    let _ = insp.on_mouse_button(
        f64::from(rec_btn.x + 12),
        f64::from(rec_btn.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let f0_bool = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::RecordFieldToggleBool { name, field: 0, .. } if name == "spec" => Some(*r),
            _ => None,
        })
        .expect("expanded Record field [0] bool toggle");
    let _ = insp.on_mouse_button(
        f64::from(f0_bool.x + 8),
        f64::from(f0_bool.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let f1_inc = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::RecordFieldStepInt {
                name,
                field: 1,
                delta: 1,
                ..
            } if name == "spec" => Some(*r),
            _ => None,
        })
        .expect("expanded Record field [1] int stepper +");
    let _ = insp.on_mouse_button(
        f64::from(f1_inc.x + 4),
        f64::from(f1_inc.y + 4),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    assert_eq!(
        session.params().get("spec"),
        Some(&Value::Record(vec![
            Value::Bool(false),
            Value::Int(4),
            Value::Float(0.5),
        ]))
    );
}

#[test]
fn param_pane_hardening_edge_cases_and_retina_perf() {
    use entelechy_session::{Memory, Store};
    use std::path::Path;
    use std::time::Instant;

    let store = Arc::new(Memory::default());
    let root = Path::new("/virtual/studio_harden/scene.esn");
    let kern = Path::new("/virtual/studio_harden/kernels/harden.ent");
    store
        .write(
            kern,
            br#"
struct GeoRec { pos: DVec2; grid: IVec2; gain: Float; }

kernel hd.demo@1 {
    requires { field.write; }
    output result: Image;

    param origin_x: Double = 500000.123456789;

    @param(widget = "rad")
    param yaw_rad: Float = 0.0;

    @param(widget = "readonly")
    param tel_load: Float = 0.25;

    @color
    param tint: Vec4 = vec4(0.5, 0.25, 0.75, 0.5);

    @param(widget = "dir")
    param sun: Vec3 = vec3(0.0, 0.6, 0.8);

    param geo: GeoRec = GeoRec { pos: dvec2(100000.25, -200000.5), grid: ivec2(4, 8), gain: 1.0 };

    compute {
        return vec4(
            clamp(float(origin_x) * 1e-7 + yaw_rad + tel_load + tint.r + sun.x + geo.gain * 0.1 + float(geo.grid.x) * 0.01 + float(geo.pos.x) * 1e-7, 0.0, 1.0),
            tint.g,
            tint.b,
            tint.a
        );
    }
}
"#,
        )
        .expect("write kernel");
    store
        .write(
            root,
            br#"
use "kernels/harden.ent";

param origin_x: Double = 500000.123456789;
param yaw_rad: Float = 0.0;
param tel_load: Float = 0.25;
param tint: Vec4 = vec4(0.5, 0.25, 0.75, 0.5);
param sun: Vec3 = vec3(0.0, 0.6, 0.8);
param geo: GeoRec = GeoRec { pos: dvec2(100000.25, -200000.5), grid: ivec2(4, 8), gain: 1.0 };

node main: hd.demo@1 {
    domain = vec2(4, 4);
    origin_x = origin_x;
    yaw_rad = yaw_rad;
    tel_load = tel_load;
    tint = tint;
    sun = sun;
    geo = geo;
}
output result <- main.result;
"#,
        )
        .expect("write scene");

    let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
    let mut session = Session::open_in(store, root, None, runtime);
    let _ = session.sync_settled();
    assert!(
        session.graph().is_some(),
        "hardening scene must compile cleanly: {:?}",
        session.why_no_scene()
    );

    // 1. NaN / Inf rejection across parse_value_like, replace_component, parse_param_value,
    //    and NaN detection in value_differs_from_default.
    assert!(
        super::helpers::parse_value_like("NaN", &Value::Float(0.0), "x").is_err(),
        "NaN must be rejected"
    );
    assert!(
        super::helpers::parse_value_like("inf", &Value::Double(0.0), "x").is_err(),
        "Inf must be rejected"
    );
    assert!(
        super::helpers::replace_component(&Value::Vec2([1.0, 2.0]), 0, "-inf").is_none(),
        "non-finite vec component must be rejected"
    );
    assert!(
        crate::cmd::parse_param_value(&session, "origin_x", "NaN").is_err(),
        "CLI param parser must reject NaN"
    );
    assert!(super::helpers::value_differs_from_default(
        &Value::Float(f32::NAN),
        &Value::Float(0.0)
    ));

    let info = InspectorFrameInfo {
        title: "harden".to_owned(),
        backend: "cpu".to_owned(),
        ..Default::default()
    };
    let proto = info.protocol.clone();
    let palette = crate::cmd::CommandPalette::default();
    let mut insp = Inspector::default();
    insp.open_tab(InspectorTab::Graph);
    insp.set_dock(InspectorDock::Right);
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::First);

    // 2. Readonly param mutated externally must NEVER expose ParamReset.
    session
        .set_param("tel_load", Value::Float(0.9))
        .expect("external telemetry update");
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    assert!(
        !insp
            .layout
            .hits
            .iter()
            .any(|(_, t)| matches!(t, HitTarget::ParamReset(n) if n == "tel_load")),
        "readonly telemetry param must never show a Reset button"
    );

    // 3. Full 64-bit Double precision survives click-to-edit + Ctrl+C (without clearing cmd_input) + Enter!
    insp.cmd_input = "keep_me".to_owned();
    let origin_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub { name, .. } if name == "origin_x" => Some(*r),
            _ => None,
        })
        .expect("origin_x capsule");
    let _ = insp.on_mouse_button(
        f64::from(origin_rect.x + 12),
        f64::from(origin_rect.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        f64::from(origin_rect.x + 12),
        f64::from(origin_rect.y + 6),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let copy_act = insp.on_key_ext("c", None, true, false, &mut session, &palette, None);
    assert_eq!(
        insp.cmd_input, "keep_me",
        "Ctrl+C in param edit must never wipe Session cmd_input"
    );
    assert!(
        matches!(copy_act, InspectorAction::CopyText(ref s) if s == "500000.123456789"),
        "Double click-to-edit must keep all 64-bit digits, got {copy_act:?}"
    );
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &palette, None);
    let _ = insp.on_key_ext(
        "v",
        None,
        true,
        false,
        &mut session,
        &palette,
        Some("500000.987654321".to_owned()),
    );
    let commit_d = insp.on_key_ext("Enter", None, false, false, &mut session, &palette, None);
    match commit_d {
        InspectorAction::ParamChanged {
            name,
            value: Value::Double(d),
        } => {
            assert_eq!(name, "origin_x");
            assert!(
                (d - 500_000.987_654_321).abs() < 1e-9,
                "pasted Double precision must be preserved verbatim, got {d}"
            );
        }
        other => panic!("expected Double commit, got {other:?}"),
    }

    // 4. Right-clicking a modified scene param resets it cleanly to default.
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let reset_act = insp.on_mouse_button(
        f64::from(origin_rect.x + 12),
        f64::from(origin_rect.y + 6),
        true,
        InspectorMouseButton::Right,
        &mut session,
        &proto,
    );
    match reset_act {
        InspectorAction::ParamChanged {
            name,
            value: Value::Double(d),
        } => {
            assert_eq!(name, "origin_x");
            assert!((d - 500_000.123_456_789).abs() < 1e-9);
        }
        other => panic!("right-click must reset modified param, got {other:?}"),
    }

    // 5. `widget = "rad"` converts `90°` -> PI/2 radians!
    let yaw_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamScrub { name, .. } if name == "yaw_rad" => Some(*r),
            _ => None,
        })
        .expect("yaw_rad capsule");
    let _ = insp.on_mouse_button(
        f64::from(yaw_rect.x + 12),
        f64::from(yaw_rect.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_mouse_button(
        f64::from(yaw_rect.x + 12),
        f64::from(yaw_rect.y + 6),
        false,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.on_key_ext("u", None, true, false, &mut session, &palette, None);
    for ch in "90°".chars() {
        let s = ch.to_string();
        let _ = insp.on_key_ext(&s, Some(&s), false, false, &mut session, &palette, None);
    }
    match insp.on_key_ext("Enter", None, false, false, &mut session, &palette, None) {
        InspectorAction::ParamChanged {
            name,
            value: Value::Float(v),
        } => {
            assert_eq!(name, "yaw_rad");
            assert!(
                (v - std::f32::consts::FRAC_PI_2).abs() < 1e-4,
                "90° on rad widget must convert to PI/2, got {v}"
            );
        }
        other => panic!("expected rad conversion, got {other:?}"),
    }

    // 6. Expanded Record with DVec2 + IVec2 exposes interactive child scrub chips AND
    //    right-clicking one child field resets ONLY that child field!
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let rec_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ToggleRecordParam(k) if k == "rec:scene:geo" => Some(*r),
            _ => None,
        })
        .expect("GeoRec disclosure");
    let _ = insp.on_mouse_button(
        f64::from(rec_btn.x + 8),
        f64::from(rec_btn.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let dvec_x = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::RecordFieldScrub {
                name,
                field: 0,
                component: Some(0),
                ..
            } if name == "geo" => Some(*r),
            _ => None,
        })
        .expect("DVec2 child chip inside Record");
    let ivec_y = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::RecordFieldScrub {
                name,
                field: 1,
                component: Some(1),
                ..
            } if name == "geo" => Some(*r),
            _ => None,
        })
        .expect("IVec2 child chip inside Record");
    insp.set_alt_held(true);
    let _ = insp.on_wheel(
        f64::from(dvec_x.x + 6),
        f64::from(dvec_x.y + 6),
        1.0,
        false,
        &mut session,
    );
    let _ = insp.on_wheel(
        f64::from(ivec_y.x + 6),
        f64::from(ivec_y.y + 6),
        1.0,
        false,
        &mut session,
    );
    insp.set_alt_held(false);
    // Right-click field 1 (`grid`) -> resets `grid` to (4, 8) while keeping field 0 (`pos`) modified!
    let _ = insp.on_mouse_button(
        f64::from(ivec_y.x + 6),
        f64::from(ivec_y.y + 6),
        true,
        InspectorMouseButton::Right,
        &mut session,
        &proto,
    );
    match session.params().get("geo") {
        Some(Value::Record(fields)) => {
            assert_eq!(fields[1], Value::IVec2([4, 8]), "field 1 must reset");
            assert_ne!(
                fields[0],
                Value::DVec2([100_000.25, -200_000.5]),
                "field 0 must stay modified"
            );
        }
        other => panic!("expected Record, got {other:?}"),
    }

    // 7. Color Picker wheel over Alpha strip adjusts alpha live!
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let tint_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenColor { name, .. } if name == "tint" => Some(*r),
            _ => None,
        })
        .expect("tint color trigger");
    let _ = insp.on_mouse_button(
        f64::from(tint_btn.x + 6),
        f64::from(tint_btn.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let _ = insp.render_panel(&session, &info, 1280, 900, 1);
    let alpha_r = match insp.param_popover.as_ref() {
        Some(super::param_popovers::ParamPopover::Color(cp)) => cp.alpha_rect.expect("alpha strip"),
        other => panic!("expected Color popover, got {other:?}"),
    };
    let _ = insp.on_wheel(
        f64::from(alpha_r.x + 20),
        f64::from(alpha_r.y + 4),
        1.0,
        false,
        &mut session,
    );
    match session.params().get("tint") {
        Some(Value::Vec4(v)) => assert!(
            (v[3] - 0.55).abs() < 0.02,
            "alpha wheel +1 must nudge 0.5 -> 0.55, got {}",
            v[3]
        ),
        other => panic!("expected Vec4 alpha update, got {other:?}"),
    }

    // 8. Retina (scale = 2) rendering latency check for Color Picker & 3D Dir Sphere popovers.
    let t_color = Instant::now();
    for _ in 0..10 {
        let _ = insp.render_panel(&session, &info, 1440, 900, 2);
    }
    let color_ms = t_color.elapsed().as_secs_f64() * 1000.0 / 10.0;

    let _ = insp.on_key_ext("Escape", None, false, false, &mut session, &palette, None);
    let _ = insp.render_panel(&session, &info, 1440, 900, 2);
    let sun_btn = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::ParamOpenDirSphere { name, .. } if name == "sun" => Some(*r),
            _ => None,
        })
        .expect("sun dir trigger");
    let _ = insp.on_mouse_button(
        f64::from(sun_btn.x + 6),
        f64::from(sun_btn.y + 6),
        true,
        InspectorMouseButton::Left,
        &mut session,
        &proto,
    );
    let t_dir = Instant::now();
    for _ in 0..10 {
        let _ = insp.render_panel(&session, &info, 1440, 900, 2);
    }
    let dir_ms = t_dir.elapsed().as_secs_f64() * 1000.0 / 10.0;
    eprintln!(
        "[PARAM RETINA PERF (debug, 2x)] color_popover={color_ms:.2}ms | dir_sphere_popover={dir_ms:.2}ms"
    );
    assert!(
        color_ms < 80.0 && dir_ms < 80.0,
        "Retina popover rendering regressed: color={color_ms:.2}ms dir={dir_ms:.2}ms"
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
    insp.set_splitter_collapse(SplitterKind::Graph, super::PaneCollapse::Second);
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
}
