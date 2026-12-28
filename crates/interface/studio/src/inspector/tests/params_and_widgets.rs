use super::*;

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
    insp.set_splitter_collapse(SplitterKind::Graph, crate::inspector::PaneCollapse::First);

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
    let (sv_cx, sv_cy, orig_cx, orig_cy, hex_cx, hex_cy) =
        match insp.graph_ui.param_popover.as_ref() {
            Some(crate::inspector::param_popovers::ParamPopover::Color(cp)) => (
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
    assert!(insp.graph_ui.param_popover.is_none());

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
    insp.set_splitter_collapse(SplitterKind::Graph, crate::inspector::PaneCollapse::First);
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
    let (pad_rx, pad_ry, zero_rx, zero_ry, orig_rx, orig_ry) =
        match insp.graph_ui.param_popover.as_ref() {
            Some(crate::inspector::param_popovers::ParamPopover::XyPad(xy)) => (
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
    match insp.graph_ui.param_popover.as_ref() {
        Some(crate::inspector::param_popovers::ParamPopover::XyPad(xy)) => {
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
        insp.graph_ui.param_popover.is_none(),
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
    let (sp_x, sp_y, hemi_x, hemi_y) = match insp.graph_ui.param_popover.as_ref() {
        Some(crate::inspector::param_popovers::ParamPopover::DirSphere(ds)) => (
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
    let (c0_x, c0_y, id_x, id_y) = match insp.graph_ui.param_popover.as_ref() {
        Some(crate::inspector::param_popovers::ParamPopover::Matrix(mp)) => {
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
            insp.graph_ui.param_popover.as_ref(),
            Some(crate::inspector::param_popovers::ParamPopover::Matrix(mp))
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
        crate::inspector::helpers::parse_value_like("NaN", &Value::Float(0.0), "x").is_err(),
        "NaN must be rejected"
    );
    assert!(
        crate::inspector::helpers::parse_value_like("inf", &Value::Double(0.0), "x").is_err(),
        "Inf must be rejected"
    );
    assert!(
        crate::inspector::helpers::replace_component(&Value::Vec2([1.0, 2.0]), 0, "-inf").is_none(),
        "non-finite vec component must be rejected"
    );
    assert!(
        crate::cmd::parse_param_value(&session, "origin_x", "NaN").is_err(),
        "CLI param parser must reject NaN"
    );
    assert!(crate::inspector::helpers::value_differs_from_default(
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
    insp.set_splitter_collapse(SplitterKind::Graph, crate::inspector::PaneCollapse::First);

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
    insp.session_ui.cmd_input = "keep_me".to_owned();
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
        insp.session_ui.cmd_input, "keep_me",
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
    let alpha_r = match insp.graph_ui.param_popover.as_ref() {
        Some(crate::inspector::param_popovers::ParamPopover::Color(cp)) => {
            cp.alpha_rect.expect("alpha strip")
        }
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
