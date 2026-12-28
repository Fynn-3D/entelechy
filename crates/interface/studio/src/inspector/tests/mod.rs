//! Studio Inspector test suite, organized by subsystem.

mod chrome_and_layout;
mod field_scope_and_solve;
mod graph_and_tools;
mod params_and_widgets;
mod session_and_capsule;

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

pub(super) fn make_param_session() -> Session {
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
    assert!(insp.debug_ui.preview_images_only);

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
    assert!(insp.session_ui.cmd_suggestions.is_empty());

    // Pressing Tab on empty input opens the catalog popup; clicking `mem` executes it.
    assert_eq!(
        insp.on_key("Tab", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(insp.cmd_popup_visible());
    assert!(
        insp.session_ui.cmd_suggestions.len() >= 20,
        "expected full command catalog on Tab, got {}",
        insp.session_ui.cmd_suggestions.len()
    );
    let mem_rect = insp
        .layout
        .hits
        .iter()
        .find_map(|(r, t)| match t {
            HitTarget::CmdSuggestionRow(i)
                if insp
                    .session_ui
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
        insp.session_ui
            .cmd_suggestions
            .first()
            .and_then(|s| s.completion.as_deref()),
        Some("param ")
    );
    assert_eq!(
        insp.on_key("ArrowRight", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(insp.session_ui.cmd_input, "param ");

    // Now live scene params (`gain`, `enabled`, `tint`) are listed; ArrowDown + Tab picks `enabled `.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert!(
        insp.session_ui
            .cmd_suggestions
            .iter()
            .any(|s| s.primary == "gain")
    );
    assert!(
        insp.session_ui
            .cmd_suggestions
            .iter()
            .any(|s| s.primary == "enabled")
    );
    assert_eq!(
        insp.on_key("ArrowDown", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(
        insp.on_key("Tab", None, false, &mut session, &pal, None),
        InspectorAction::Consumed
    );
    assert_eq!(insp.session_ui.cmd_input, "param enabled ");

    // Bool param value suggestions (`true` / `false`) execute on Enter after ArrowDown.
    let _ = insp.render_panel(&session, &info, 1280, 720, 2);
    assert_eq!(insp.session_ui.cmd_suggestions.len(), 2);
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
        insp.session_ui
            .cmd_suggestions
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
    assert_eq!(insp.session_ui.cmd_scroll_from_bottom, 0);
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
    assert!(insp.session_ui.cmd_scroll_from_bottom > 0);
    // Drag down to bottom -> returns scroll back toward 0.
    let bot_y = (sb.track.y + sb.track.h) as f64;
    assert_eq!(
        insp.on_cursor_moved(click_x, bot_y, false, &mut session),
        InspectorAction::Consumed
    );
    assert_eq!(insp.session_ui.cmd_scroll_from_bottom, 0);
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
    insp.session_ui.cmd_catalog_forced = true;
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
    assert_eq!(insp.session_ui.selected_event, Some(1));
    assert!(
        !insp.session_ui.cmd_catalog_forced,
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

    let sp_before = insp.dock_geom.graph_split_ratio;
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
    assert!(insp.dock_geom.graph_split_ratio > sp_before + 0.05);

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

pub(super) fn make_dense_graph_session(node_count: usize) -> Session {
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
