use std::collections::HashMap;

use super::dispatch::{execute_protocol_line, execute_protocol_line_with_history};
use super::fields::FieldVal;
use super::meta::node_port_counts;
use super::*;
use entelechy_session::{Limits, Memory};

const TARGET_SCENE: &str = r#"
param gain: Float = 0.25;

node main: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        return vec4(gain, 0.5, 0.75, 1.0);
    }
}
output result <- main.result;
"#;

const SHELL_SCENE: &str = r#"
struct ParamRow {
    index: Int;
    valid: Bool;
    value: Float;
}

struct StatusRow {
    loaded: Bool;
    param_count: Int;
    node_count: Int;
}

input world: Image = stage;
input params: Rows<ParamRow> = "__world__/params.json";
input status: Rows<StatusRow> = "__world__/status.json";
input reply: Rows<Int> = protocol;
input cmd_text: Rows<Int> = text "{\"id\":1,\"op\":\"param\",\"name\":\"gain\",\"value\":0.75}";

node c: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    input params: Rows<ParamRow> <- params;
    input status: Rows<StatusRow> <- status;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let p = sample(world);
        let first_val = at(params, 0).value;
        let pcount = float(at(status, 0).param_count);
        let xy = coord();
        if xy.x < 0.5 && xy.y < 0.5 {
            return vec4(p.x, first_val, pcount, 1.0);
        }
        return p;
    }
}

node r: kernel {
    requires { field.write; }
    output result: Rows<Float>;
    domain = 6;
    compute {
        let i = element();
        if i == 0 { return 1.0; }
        if i == 1 { return 0.0; }
        if i == 2 { return 10.0; }
        if i == 3 { return 20.0; }
        if i == 4 { return 640.0; }
        return 480.0;
    }
}

node cmd: kernel {
    requires { field.read; field.write; }
    input reply: Rows<Int> <- reply;
    input payload: Rows<Int> <- cmd_text;
    output result: Rows<Int>;
    domain = count(payload) + 1;
    compute {
        let i = element();
        if at(reply, 0) != 0 || i >= size(payload) {
            return 0;
        }
        return at(payload, i);
    }
}

output result <- c.result;
output route <- r.result to stage;
output protocol_cmd <- cmd.result to protocol;
"#;

fn make_memory_scene(path: &str, text: &str) -> Arc<Memory> {
    let mem = Arc::new(Memory::default());
    mem.put(Path::new(path), text.as_bytes().to_vec());
    mem
}

#[test]
fn shell_bridges_picture_virtual_tables_routing_and_protocol_mutation() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();
    assert!(target.graph().is_some(), "target scene must load");

    let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open shell");
    assert!(
        bridge.session().graph().is_some(),
        "shell scene must load: {:?} / {:?}",
        bridge.session().why_no_scene(),
        bridge.last_error
    );

    let ctx = Context::default();
    let view = View {
        window: [800.0, 600.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    // Frame 1: target renders gain=0.25 -> Shell sees 0.25 + params.json + status.json,
    // emits route, and emits `param` mutation setting gain=0.75.
    let r1 = target.evaluate(&ctx).expect("target frame 1");
    let p1 = target.picture_of(&r1).expect("target picture 1");
    let step1 = bridge.step(
        &mut target,
        None,
        view,
        Some(p1),
        &ctx,
        TargetMeta {
            world_size: (8, 8),
            ..Default::default()
        },
    );
    match step1 {
        ShellStepOutcome::Rendered {
            picture, mutated, ..
        } => {
            assert!(mutated, "shell must have mutated target param");
            let img = bridge.session_mut().picture(picture).expect("shell img 1");
            let px = img.pixels()[0];
            assert!((px[0] - 0.25).abs() < 1e-4, "stage image red = {}", px[0]);
            assert!((px[1] - 0.25).abs() < 1e-4, "params.json value = {}", px[1]);
            assert!(
                (px[2] - 1.0).abs() < 1e-4,
                "status.json param_count = {}",
                px[2]
            );
        }
        ShellStepOutcome::Fallback { new_error } => {
            panic!("unexpected fallback on frame 1: {new_error:?}")
        }
        ShellStepOutcome::Inactive => panic!("unexpected inactive"),
    }

    // Verify `to stage` routing and coordinate remapping.
    let route = bridge.route();
    assert!(route.capture_pointer);
    assert!(!route.capture_keyboard);
    assert_eq!(route.viewport, Some([10.0, 20.0, 640.0, 480.0]));
    assert_eq!(bridge.map_target_pointer(110.0, 120.0), (100.0, 100.0));
    assert_eq!(bridge.target_view(view).window, [640.0, 480.0]);

    // Frame 2: target now evaluates with gain=0.75! Shell receives updated stage image
    // AND updated `__world__/params.json`, and stops emitting command since reply arrived.
    let r2 = target.evaluate(&ctx).expect("target frame 2");
    let p2 = target.picture_of(&r2).expect("target picture 2");
    let step2 = bridge.step(
        &mut target,
        None,
        view,
        Some(p2),
        &ctx,
        TargetMeta {
            world_size: (8, 8),
            ..Default::default()
        },
    );
    match step2 {
        ShellStepOutcome::Rendered {
            picture, mutated, ..
        } => {
            assert!(!mutated, "reply arrived so commander must stop emitting");
            let img = bridge.session_mut().picture(picture).expect("shell img 2");
            let px = img.pixels()[0];
            assert!((px[0] - 0.75).abs() < 1e-4, "updated stage red = {}", px[0]);
            assert!(
                (px[1] - 0.75).abs() < 1e-4,
                "updated params.json = {}",
                px[1]
            );
        }
        other => panic!(
            "expected rendered frame 2, got {}",
            matches!(other, ShellStepOutcome::Inactive)
        ),
    }
}

#[test]
fn shell_fault_falls_back_atomically_and_releases_routing() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let broken_store = make_memory_scene("/broken/scene.esn", "this is not valid esn {{{");
    let mut bridge =
        ShellBridge::open_on_warm(&warm, broken_store, Path::new("/broken/scene.esn"), None)
            .expect("open broken shell");
    // Seed a non-default route to ensure fallback resets it cleanly.
    bridge.route = ShellRoute {
        capture_pointer: true,
        capture_keyboard: true,
        viewport: Some([0.0, 0.0, 320.0, 240.0]),
        cursor: 4,
    };

    let ctx = Context::default();
    let view = View {
        window: [800.0, 600.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let r = target.evaluate(&ctx).expect("target frame");
    let p = target.picture_of(&r).expect("target picture");
    let outcome = bridge.step(
        &mut target,
        None,
        view,
        Some(p),
        &ctx,
        TargetMeta::default(),
    );
    assert!(matches!(
        outcome,
        ShellStepOutcome::Fallback { new_error: Some(_) }
    ));
    assert_eq!(bridge.route(), ShellRoute::default());
}

#[test]
fn shell_gpu_stage_image_transfers_zero_copy_without_host_readback() {
    let limits = Limits {
        small: 0,
        ..Limits::default()
    };
    let Ok(warm) = Warm::open("gpu", limits) else {
        return;
    };
    const GPU_TARGET: &str = r#"
param gain: Float = 0.25;

node main: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(256, 256);
    compute {
        return vec4(gain, 0.5, 0.75, 1.0);
    }
}
output result <- main.result;
"#;
    let target_store = make_memory_scene("/target/scene.esn", GPU_TARGET);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    const GPU_SHELL: &str = r#"
input world: Image = stage;
node inv: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    output result: Image;
    domain = vec2(256, 256);
    compute {
        let p = sample(world);
        return vec4(1.0 - p.x, p.y, p.z, 1.0);
    }
}
output result <- inv.result;
"#;
    let shell_store = make_memory_scene("/gpu_shell/scene.esn", GPU_SHELL);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/gpu_shell/scene.esn"), None)
            .expect("open gpu shell");

    let ctx = Context::default();
    let view = View {
        window: [64.0, 64.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let r = target.evaluate(&ctx).expect("gpu target frame");
    let p = target.picture_of(&r).expect("gpu target picture");

    // Confirm target picture is resident on GPU (not in Host RAM).
    assert!(
        target.on_device(p).is_some(),
        "target output must live on GPU"
    );
    assert!(
        target.runtime().host().data(p).is_err(),
        "target output must not be downloaded to Host RAM before shell step"
    );

    let step = bridge.step(
        &mut target,
        None,
        view,
        Some(p),
        &ctx,
        TargetMeta::default(),
    );
    let shell_pic = match step {
        ShellStepOutcome::Rendered { picture, .. } => picture,
        ShellStepOutcome::Fallback { new_error } => {
            panic!("unexpected gpu shell fallback: {new_error:?}")
        }
        ShellStepOutcome::Inactive => panic!("unexpected inactive"),
    };

    // Target output STILL must NOT have been downloaded to Host RAM!
    assert!(
        target.runtime().host().data(p).is_err(),
        "zero-copy GPU stage handoff must NOT trigger Host readback on target"
    );
    // Shell output should also be GPU-resident and contain inverted target pixel!
    assert!(
        bridge.session().on_device(shell_pic).is_some(),
        "shell output must stay GPU-resident"
    );
    let img = bridge
        .session_mut()
        .picture(shell_pic)
        .expect("read shell output for assertion");
    let px = img.pixels()[0];
    assert!(
        (px[0] - 0.75).abs() < 1e-4,
        "expected 1.0 - 0.25, got {}",
        px[0]
    );
    assert!((px[1] - 0.5).abs() < 1e-4, "expected 0.5, got {}", px[1]);
}

#[test]
fn shell_pause_protocol_command_controls_live_play_clock() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let mut play = Play::new(|| 1.0);
    assert!(!play.paused());
    let view = View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    let reply1 = execute_protocol_line(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":1,"op":"pause"}"#,
    );
    assert!(reply1.contains(r#""paused":true"#), "reply1 = {reply1}");
    assert!(play.paused());

    let t0 = play.time();
    let reply2 = execute_protocol_line(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":2,"op":"pause","step":2}"#,
    );
    assert!(reply2.contains(r#""paused":true"#), "reply2 = {reply2}");
    assert!(
        (play.time() - (t0 + 2.0 * entelechy_stage::STEP)).abs() < 1e-6,
        "expected +2 steps, got {} vs {}",
        play.time(),
        t0
    );
}

#[test]
fn shell_mutates_bundled_capsule_params_without_panicking() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let source_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut source = Session::open_in(
        source_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = source.sync();
    let bundle = source.bundle_default_fonts().expect("compile bundle");
    let (mut bundled, _) =
        Session::open_bundle_on(warm.runtime(), bundle, false).expect("open bundle");

    let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open shell");

    let ctx = Context::default();
    let view = View {
        window: [640.0, 360.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    // Frame 1: Shell reads bundled world's picture + params.json and sends `param` op.
    let r1 = bundled.evaluate(&ctx).expect("bundled frame 1");
    let p1 = bundled.picture_of(&r1).expect("bundled pic 1");
    let step1 = bridge.step(
        &mut bundled,
        None,
        view,
        Some(p1),
        &ctx,
        TargetMeta::default(),
    );
    assert!(matches!(
        step1,
        ShellStepOutcome::Rendered { mutated: true, .. }
    ));

    // Frame 2: Bundled world must now reflect updated gain=0.75!
    let r2 = bundled.evaluate(&ctx).expect("bundled frame 2");
    let p2 = bundled.picture_of(&r2).expect("bundled pic 2");
    let img = bundled.picture(p2).expect("bundled img 2");
    assert!(
        (img.pixels()[0][0] - 0.75).abs() < 1e-4,
        "expected bundled gain=0.75, got {}",
        img.pixels()[0][0]
    );
}

#[test]
fn target_view_floors_fractional_shell_viewport_for_window_domain() {
    const FRACTIONAL_SHELL: &str = r#"
input world: Image = stage;
node route: test.frac_route@1 { domain = 6; }
output result <- world;
output stage_route <- route.result to stage;

kernel test.frac_route@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let i = element();
        return match i {
            0 => 0.0,
            1 => 0.0,
            2 => 10.7,
            3 => 0.0,
            4 => 793.6,
            _ => 388.8
        };
    }
}
"#;
    const WINDOW_TARGET: &str = r#"
node view: test.win_view@1 { domain = window(); }
output result <- view.result;

kernel test.win_view@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.2, 0.4, 0.6, 1.0); }
}
"#;
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", WINDOW_TARGET);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let shell_store = make_memory_scene("/shell/scene.esn", FRACTIONAL_SHELL);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open shell");

    let full_view = View {
        window: [1280.0, 720.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let mut ctx = Context {
        window: full_view.window,
        ..Context::default()
    };
    let r0 = target.evaluate(&ctx).expect("target initial frame");
    let p0 = target.picture_of(&r0).expect("target initial pic");
    let _ = bridge.step(
        &mut target,
        None,
        full_view,
        Some(p0),
        &ctx,
        TargetMeta::default(),
    );

    let docked = bridge.target_view(full_view);
    assert_eq!(docked.window, [793.0, 388.0]);
    assert_eq!(bridge.map_target_pointer(20.0, 15.0), (10.0, 15.0));

    // Target world with `domain = window()` must evaluate cleanly at the floored size.
    ctx.window = docked.window;
    let r1 = target
        .evaluate(&ctx)
        .expect("target evaluates with floored integer window");
    assert!(target.picture_of(&r1).is_some());
}

#[test]
fn shell_projects_ports_and_kernels_and_composes_graph_live() {
    const TWO_NODE_TARGET: &str = r#"
kernel demo.gen@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.2, 0.3, 0.4, 1.0); }
}

kernel demo.tint@1 {
    requires { field.read; field.write; }
    input src: Image;
    output result: Image;
    compute {
        let c = at(src, icoord());
        return vec4(c.rgb * 2.0, 1.0);
    }
}

node a: demo.gen@1 { domain = vec2(8, 8); }
node b: demo.tint@1 { src <- a.result; domain = vec2(8, 8); }
output result <- b.result;
"#;

    const COMPOSE_SHELL: &str = r#"
struct PortRow {
    index: Int;
    valid: Bool;
    node: Int;
    slot: Int;
    is_output: Bool;
    previous: Bool;
    wired_from: Int;
    name: [Int; 16];
    type_name: [Int; 24];
}

struct KernelRow {
    index: Int;
    valid: Bool;
    id: [Int; 24];
    inputs: Int;
    outputs: Int;
    out_type: [Int; 24];
}

input world: Image = stage;
input ports: Rows<PortRow> = "__world__/ports.json";
input kernels: Rows<KernelRow> = "__world__/kernels.json";
input add_cmd: Rows<Int> = text "{\"id\":7,\"op\":\"compose\",\"edits\":[{\"text\":\"node c: demo.tint@1 { src <- b.result; domain = vec2(8, 8); }\"},{\"output\":\"result\",\"text\":\"output result <- c.result;\"}]}";

node probe: test.port_probe@1 {
    ports <- ports;
    kernels <- kernels;
    domain = 2;
}
node emit: test.emit_add@1 {
    ports <- ports;
    add_cmd <- add_cmd;
    domain = 256;
}
output result <- world;
output probe_out <- probe.result;
output proto_cmd <- emit.result to protocol;

kernel test.port_probe@1 {
    requires { field.read; field.write; }
    input ports: Rows<PortRow>;
    input kernels: Rows<KernelRow>;
    output result: Rows<Int>;
    compute {
        return if element() == 0 { size(ports) } else { size(kernels) };
    }
}

kernel test.emit_add@1 {
    requires { field.read; field.write; }
    input ports: Rows<PortRow>;
    input add_cmd: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let i = element();
        if size(ports) == 3 && i < size(add_cmd) {
            return at(add_cmd, i);
        }
        return 0;
    }
}
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TWO_NODE_TARGET);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let shell_store = make_memory_scene("/shell/scene.esn", COMPOSE_SHELL);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open compose shell");

    let ctx = Context::default();
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    // Frame 1: Shell sees 3 ports (`a.result`, `b.src`, `b.result`) & 2 kernels (`demo.gen@1`, `demo.tint@1`)
    // and emits a `compose` edit adding node `c` + rewiring `output result <- c.result`.
    let r0 = target.evaluate(&ctx).expect("target frame 1");
    let p0 = target.picture_of(&r0).expect("target pic 1");
    let step1 = bridge.step(
        &mut target,
        None,
        view,
        Some(p0),
        &ctx,
        TargetMeta::default(),
    );
    assert!(matches!(
        step1,
        ShellStepOutcome::Rendered { mutated: true, .. }
    ));
    assert_eq!(target.graph().expect("graph").nodes.len(), 3);

    // Frame 2: Target evaluates with node `c` (double tint: 0.2 * 2 * 2 = 0.8) and ports.json updates to 5 ports!
    let r1 = target.evaluate(&ctx).expect("target frame 2");
    let p1 = target.picture_of(&r1).expect("target pic 2");
    let img = target.picture(p1).expect("target img 2");
    assert!((img.pixels()[0][0] - 0.8).abs() < 1e-4);

    let step2 = bridge.step(
        &mut target,
        None,
        view,
        Some(p1),
        &ctx,
        TargetMeta::default(),
    );
    let ShellStepOutcome::Rendered { report, .. } = step2 else {
        panic!("expected Rendered on frame 2");
    };
    let probe_h = report
        .outputs
        .iter()
        .find(|(name, _)| name == "probe_out")
        .map(|(_, h)| *h)
        .expect("probe handle");
    let probe_f = bridge.session_mut().field(probe_h).expect("probe field");
    assert_eq!(probe_f.storage()[0] as i32, 5); // a.result + b.(src,result) + c.(src,result)
    assert_eq!(probe_f.storage()[1] as i32, 2); // demo.gen@1, demo.tint@1
}

#[test]
fn shell_projects_annotations_node_params_swatches_preview_and_undo() {
    const RICH_WORLD: &str = r#"
param size_px: Int = 64;
param color_idx: Int = 0;
param brush_px: Int = 2;

require min_sz: size_px >= 8;
require max_sz: size_px <= 256;

@domain(2)
kernel rich.pal@1 {
    requires { field.write; }
    @color
    param tint: Vec3 = vec3(0.25, 0.50, 0.75);
    output result: Rows<Vec4>;
    compute {
        if element() == 0 { return vec4(tint, 1.0); }
        return vec4(1.0, 0.8, 0.2, 1.0);
    }
}

@tool(category = "paint")
kernel rich.draw@1 {
    requires { field.read; field.write; }
    @palette(param = "color_idx")
    input pal: Rows<Vec4>;
    param color_idx: Int = 0;
    @param(min = 1, max = 8, step = 1)
    param brush_px: Int = 2;
    output result: Image;
    compute {
        let c = at(pal, clamp(color_idx, 0, count(pal) - 1));
        return c;
    }
}

node pal: rich.pal@1 { domain = 2; tint = vec3(0.25, 0.50, 0.75); }
node draw: rich.draw@1 {
    domain = vec2(8, 8);
    pal <- pal.result;
    color_idx = color_idx;
    brush_px = brush_px;
}
output picture <- draw.result;
"#;

    const WORKBENCH_SHELL: &str = r#"
struct StatusRow {
    loaded: Bool;
    editable: Bool;
    can_undo: Bool;
    can_redo: Bool;
    preview_node: Int;
    node_count: Int;
    param_count: Int;
    node_param_count: Int;
    swatch_count: Int;
}
struct ParamRow {
    index: Int;
    valid: Bool;
    node: Int;
    scene_param: Int;
    name: [Int; 16];
    kind: Int;
    widget: Int;
    x: Float;
    y: Float;
    z: Float;
    min: Float;
    max: Float;
}
struct SwatchRow {
    index: Int;
    valid: Bool;
    kind: Int;
    param_index: Int;
    slot: Int;
    r: Float;
    g: Float;
    b: Float;
}
struct KernelRow {
    index: Int;
    valid: Bool;
    category: [Int; 12];
    domain_expr: [Int; 32];
}
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
input params: Rows<ParamRow> = "__world__/params.json";
input swatches: Rows<SwatchRow> = "__world__/swatches.json";
input kernels: Rows<KernelRow> = "__world__/kernels.json";
input cmd_preview: Rows<Int> = text "{\"id\":1,\"op\":\"preview\",\"node\":\"pal\"}";
input cmd_add: Rows<Int> = text "{\"id\":2,\"op\":\"compose\",\"edits\":[{\"text\":\"node extra: rich.pal@1 { domain = 2; }\"}]}";
input cmd_undo: Rows<Int> = text "{\"id\":3,\"op\":\"undo\"}";
input cmd_redo: Rows<Int> = text "{\"id\":4,\"op\":\"redo\"}";

kernel wb.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return sample(prev) + 1; }
}
kernel wb.cmd@1 {
    requires { field.read; field.write; }
    input step: Rows<Int>;
    input c1: Rows<Int>;
    input c2: Rows<Int>;
    input c3: Rows<Int>;
    input c4: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let s = at(step, 0);
        let i = element();
        if s == 1 { return if i < size(c1) { at(c1, i) } else { 0 }; }
        if s == 2 { return if i < size(c2) { at(c2, i) } else { 0 }; }
        if s == 3 { return if i < size(c3) { at(c3, i) } else { 0 }; }
        if s == 4 { return if i < size(c4) { at(c4, i) } else { 0 }; }
        return 0;
    }
}
kernel wb.probe@1 {
    requires { field.read; field.write; }
    input st: Rows<StatusRow>;
    input ps: Rows<ParamRow>;
    input sw: Rows<SwatchRow>;
    output result: Rows<Float>;
    compute {
        let i = element();
        let s = at(st, 0);
        if i == 0 { return at(ps, 0).min; }                  // size_px min = 8
        if i == 1 { return at(ps, 0).max; }                  // size_px max = 256
        if i == 2 { return float(at(ps, 1).widget); }        // color_idx widget = 1 (palette)
        if i == 3 { return at(ps, 2).max; }                  // brush_px max = 8
        if i == 4 { return float(at(ps, s.param_count).widget); } // pal.tint widget = 3 (color)
        if i == 5 { return at(sw, 0).r; }                    // live swatch[0].r = 0.25
        if i == 6 { return float(s.preview_node); }          // preview_node idx
        if i == 7 { return float(s.node_count); }            // node_count
        if i == 8 { return if s.can_undo { 1.0 } else { 0.0 }; }
        return if s.can_redo { 1.0 } else { 0.0 };
    }
}
kernel wb.view@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

node z: Rows<Int> { domain = 1; value = 0; }
node step: wb.step@1 { prev <~ step.result from z.result; domain = 1; }
node cmd: wb.cmd@1 {
    step <- step.result;
    c1 <- cmd_preview;
    c2 <- cmd_add;
    c3 <- cmd_undo;
    c4 <- cmd_redo;
    domain = 128;
}
node probe: wb.probe@1 {
    st <- status;
    ps <- params;
    sw <- swatches;
    domain = 10;
}
node view: wb.view@1 { world <- world; domain = vec2(8, 8); }
output result <- view.result;
output proto <- cmd.result to protocol;
output probe_out <- probe.result;
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let target_store = make_memory_scene("/world/scene.esn", RICH_WORLD);
    let mut target = Session::open_in(
        target_store,
        Path::new("/world/scene.esn"),
        None,
        warm.runtime(),
    );
    target.sync();
    assert!(target.graph().is_some(), "rich world loaded");
    let mut play = Play::new(|| 0.0);

    let shell_store = make_memory_scene("/shell/scene.esn", WORKBENCH_SHELL);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open workbench shell");

    let ctx = Context::default();
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    let run_step = |bridge: &mut ShellBridge, target: &mut Session, play: &mut Play| -> Vec<f32> {
        let r = target.evaluate(&ctx).expect("target eval");
        let p = target.picture_of(&r).expect("target pic");
        let ShellStepOutcome::Rendered { report, .. } = bridge.step(
            target,
            Some(play),
            view,
            Some(p),
            &ctx,
            TargetMeta::default(),
        ) else {
            panic!("expected Rendered");
        };
        let h = report
            .outputs
            .iter()
            .find(|(n, _)| n == "probe_out")
            .map(|(_, h)| *h)
            .expect("probe_out");
        let f = bridge.session_mut().field(h).expect("probe field");
        f.storage()
            .iter()
            .take(10)
            .copied()
            .map(f32::from_bits)
            .collect()
    };

    // Step 1: verifies annotations/bounds/node_params/swatches AND triggers non-destructive `preview`!
    let p1 = run_step(&mut bridge, &mut target, &mut play);
    assert_eq!(p1[0], 8.0); // require min_sz
    assert_eq!(p1[1], 256.0); // require max_sz
    assert_eq!(p1[2], 1.0); // @palette widget
    assert_eq!(p1[3], 8.0); // @param(max = 8)
    assert_eq!(p1[4], 3.0); // @color widget on pal.tint
    assert!((p1[5] - 0.25).abs() < 1e-4); // live evaluated swatch[0].r
    assert_eq!(play.preview_node().map(|n| n.0.as_str()), Some("pal"));

    // Step 2: observes `preview_node == 0` AND emits `compose` adding node `extra` (3 nodes)!
    let p2 = run_step(&mut bridge, &mut target, &mut play);
    assert_eq!(p2[6], 0.0); // preview_node projected as index 0
    assert_eq!(target.graph().expect("g").nodes.len(), 3);

    // Step 3: observes `can_undo == 1` & `node_count == 3`, AND triggers `undo` -> back to 2 nodes!
    let p3 = run_step(&mut bridge, &mut target, &mut play);
    assert_eq!(p3[7], 3.0);
    assert_eq!(p3[8], 1.0);
    assert_eq!(target.graph().expect("g").nodes.len(), 2);

    // Step 4: observes `can_redo == 1` & `node_count == 2`, AND triggers `redo` -> back to 3 nodes!
    let p4 = run_step(&mut bridge, &mut target, &mut play);
    assert_eq!(p4[7], 2.0);
    assert_eq!(p4[9], 1.0);
    assert_eq!(target.graph().expect("g").nodes.len(), 3);
}

#[test]
fn shell_projects_zero_json_typed_fields_and_toggleable_thumbs() {
    const IMG_WORLD: &str = r#"
kernel img.gold@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.95, 0.72, 0.20, 1.0); }
}
node gold: img.gold@1 { domain = vec2(16, 16); }
output picture <- gold.result;
"#;

    const THUMB_SHELL: &str = r#"
struct StatusRow {
    loaded: Bool;
    thumbs_enabled: Bool;
    node_count: Int;
}
struct NodeRow {
    index: Int;
    valid: Bool;
    thumb_slot: Int;
}
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
input nodes: Rows<NodeRow> = "__world__/nodes.json";
input thumbs: Image = "__world__/thumbs.png";
input cmd_on: Rows<Int> = text "{\"id\":1,\"op\":\"thumbs\",\"enabled\":true}";
input cmd_off: Rows<Int> = text "{\"id\":2,\"op\":\"thumbs\",\"enabled\":false}";

kernel th.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return sample(prev) + 1; }
}
kernel th.cmd@1 {
    requires { field.read; field.write; }
    input step: Rows<Int>;
    input c_on: Rows<Int>;
    input c_off: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let s = at(step, 0);
        let i = element();
        if s == 1 { return if i < size(c_on) { at(c_on, i) } else { 0 }; }
        if s == 2 { return if i < size(c_off) { at(c_off, i) } else { 0 }; }
        return 0;
    }
}
kernel th.probe@1 {
    requires { field.read; field.write; }
    input st: Rows<StatusRow>;
    input nd: Rows<NodeRow>;
    input th: Image;
    output result: Rows<Float>;
    compute {
        let i = element();
        let s = at(st, 0);
        let n = at(nd, 0);
        let px = at(th, ivec2(32, 24));
        if i == 0 { return if s.thumbs_enabled { 1.0 } else { 0.0 }; }
        if i == 1 { return float(n.thumb_slot); }
        if i == 2 { return px.x; }
        return px.y;
    }
}
kernel th.view@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

node z: Rows<Int> { domain = 1; value = 0; }
node step: th.step@1 { prev <~ step.result from z.result; domain = 1; }
node cmd: th.cmd@1 { step <- step.result; c_on <- cmd_on; c_off <- cmd_off; domain = 64; }
node probe: th.probe@1 { st <- status; nd <- nodes; th <- thumbs; domain = 4; }
node view: th.view@1 { world <- world; domain = vec2(8, 8); }
output result <- view.result;
output proto <- cmd.result to protocol;
output probe_out <- probe.result;
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let target_store = make_memory_scene("/world/scene.esn", IMG_WORLD);
    let mut target = Session::open_in(
        target_store,
        Path::new("/world/scene.esn"),
        None,
        warm.runtime(),
    );
    target.sync();

    let shell_store = make_memory_scene("/shell/scene.esn", THUMB_SHELL);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open thumb shell");
    // Snapshot the startup overlay store — live steps must NEVER rewrite `Kept` JSON/PNG files!
    let snapshot_overlay = |bridge: &ShellBridge| -> Vec<(&'static str, Vec<u8>)> {
        let overlay = bridge.overlay.as_ref().expect("source-backed overlay");
        let virtual_dir = bridge.virtual_dir.as_ref().expect("virtual_dir");
        ["status.json", "nodes.json", "params.json", "thumbs.png"]
            .into_iter()
            .map(|name| {
                let bytes = overlay.read(&virtual_dir.join(name)).unwrap_or_default();
                (name, bytes)
            })
            .collect()
    };
    let seed_snapshot = snapshot_overlay(&bridge);

    let ctx = Context::default();
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    let run_step = |bridge: &mut ShellBridge, target: &mut Session| -> Vec<f32> {
        let r = target.evaluate(&ctx).expect("target eval");
        let p = target.picture_of(&r).expect("target pic");
        let ShellStepOutcome::Rendered { report, .. } =
            bridge.step(target, None, view, Some(p), &ctx, TargetMeta::default())
        else {
            panic!("expected Rendered");
        };
        let h = report
            .outputs
            .iter()
            .find(|(n, _)| n == "probe_out")
            .map(|(_, h)| *h)
            .expect("probe_out");
        let f = bridge.session_mut().field(h).expect("probe field");
        f.storage()
            .iter()
            .take(4)
            .copied()
            .map(f32::from_bits)
            .collect()
    };

    // Frame 1: thumbs start OFF (`thumb_slot == -1`), command turns them ON!
    let f1 = run_step(&mut bridge, &mut target);
    assert_eq!(f1[0], 0.0);
    assert_eq!(f1[1], -1.0);
    assert_eq!(
        snapshot_overlay(&bridge),
        seed_snapshot,
        "zero Kept JSON/PNG writes on live frames"
    );

    // Frame 2: thumbs are ON (`thumb_slot == 0`), slot 0 holds live golden pixels `(0.95, 0.72)`!
    let f2 = run_step(&mut bridge, &mut target);
    assert_eq!(f2[0], 1.0);
    assert_eq!(f2[1], 0.0);
    assert!(
        (f2[2] - 0.95).abs() < 0.03,
        "expected golden thumb R ~0.95, got {}",
        f2[2]
    );
    assert!(
        (f2[3] - 0.72).abs() < 0.03,
        "expected golden thumb G ~0.72, got {}",
        f2[3]
    );
    assert_eq!(
        snapshot_overlay(&bridge),
        seed_snapshot,
        "zero Kept JSON/PNG writes on live frames"
    );

    // Frame 3: thumbs toggled back OFF -> `thumb_slot == -1` and atlas cleared!
    let f3 = run_step(&mut bridge, &mut target);
    assert_eq!(f3[0], 0.0);
    assert_eq!(f3[1], -1.0);
}

#[test]
fn shell_route_reads_optional_seventh_cursor_hint_slot() {
    let warm = Warm::open("cpu", Limits::default()).expect("cpu warm");
    let target_store = Arc::new(Memory::default());
    target_store.put(
        Path::new("/w/scene.esn"),
        br#"
                kernel w.pic@1 {
                    requires { field.write; }
                    output result: Image;
                    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
                }
                node p: w.pic@1 { domain = vec2(4, 4); }
                output result <- p.result;
            "#
        .to_vec(),
    );
    let mut target = Session::open_in(
        Arc::clone(&target_store) as Arc<dyn Store>,
        Path::new("/w/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let shell_store = Arc::new(Memory::default());
    shell_store.put(
        Path::new("/s/scene.esn"),
        br#"
                input world: Image = stage;
                kernel s.view@1 {
                    requires { field.read; field.write; }
                    input world: Image;
                    output result: Image;
                    compute { return at(world, ivec2(0, 0)); }
                }
                kernel s.route@1 {
                    requires { field.write; }
                    output result: Rows<Float>;
                    compute {
                        return match element() {
                            0 => 1.0,
                            1 => 1.0,
                            2 => 0.0,
                            3 => 0.0,
                            4 => 4.0,
                            5 => 4.0,
                            _ => 4.0
                        };
                    }
                }
                node v: s.view@1 { world <- world; domain = vec2(4, 4); }
                node r: s.route@1 { domain = 7; }
                output result <- v.result;
                output stage_route <- r.result to stage;
            "#
        .to_vec(),
    );
    let mut bridge = ShellBridge::open_on_warm(
        &warm,
        Arc::clone(&shell_store) as Arc<dyn Store>,
        Path::new("/s/scene.esn"),
        None,
    )
    .expect("shell");
    let ctx = Context::default();
    let view = View {
        window: [4.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let tr = target.evaluate(&ctx).expect("target");
    let tp = target.picture_of(&tr).expect("pic");
    let _ = bridge.step(
        &mut target,
        None,
        view,
        Some(tp),
        &ctx,
        TargetMeta::default(),
    );
    let route = bridge.route();
    assert!(route.capture_pointer);
    assert!(route.capture_keyboard);
    assert_eq!(route.viewport, Some([0.0, 0.0, 4.0, 4.0]));
    assert_eq!(route.cursor, 4);
}

#[test]
fn shell_working_buffer_isolates_edits_until_save_and_supports_undo_revert() {
    let warm = Warm::open("cpu", Limits::default()).expect("cpu warm");
    let base_store = Arc::new(Memory::default());
    let orig_scene = r#"
            kernel demo.gen@1 {
                requires { field.write; }
                param v: Float = 0.25;
                output result: Image;
                compute { return vec4(v, 0.2, 0.3, 1.0); }
            }
            node a: demo.gen@1 { domain = vec2(4, 4); }
            output result <- a.result;
        "#;
    let scene_path = PathBuf::from("/wb/scene.esn");
    base_store
        .write(&scene_path, orig_scene.as_bytes())
        .expect("seed base scene");

    let mut target = Session::open_in(
        Arc::clone(&base_store) as Arc<dyn Store>,
        &scene_path,
        None,
        warm.runtime(),
    );
    let _ = target.sync_settled();
    let mut play = Play::new(|| 0.0);
    let ctx = Context::default();
    let view = View {
        window: [4.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    assert!(target.enable_working_buffer());
    assert!(!target.is_dirty());

    let mut undo_stack = Vec::new();
    let mut redo_stack = Vec::new();
    let mut thumbs = false;

    // 1. Compose adds a node in memory ONLY: base_store stays completely untouched!
    let add_req = r#"{"id":1,"op":"compose","edits":[{"text":"node b: demo.gen@1 { domain = vec2(4, 4); }"}]}"#;
    let r1 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        add_req,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r1).is_none(), "add reply: {r1}");
    assert_eq!(target.graph().expect("g").nodes.len(), 2);
    assert!(target.is_dirty(), "working buffer must be marked dirty");
    assert_eq!(
        String::from_utf8(base_store.read(&scene_path).expect("base unchanged")).unwrap(),
        orig_scene,
        "base store must NEVER be mutated before explicit save"
    );

    // 2. Undo restores 1 node AND clears dirty because working text matches base again!
    let r2 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":2,"op":"undo"}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r2).is_none(), "undo reply: {r2}");
    assert_eq!(target.graph().expect("g").nodes.len(), 1);
    assert!(
        !target.is_dirty(),
        "undoing back to disk bytes must clear dirty flag"
    );

    // 3. Redo restores 2 nodes + dirty; explicit Save flushes to base_store and clears dirty!
    let r3 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":3,"op":"redo"}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r3).is_none(), "redo reply: {r3}");
    assert_eq!(target.graph().expect("g").nodes.len(), 2);
    assert!(target.is_dirty());

    let r4 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":4,"op":"save"}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r4).is_none(), "save reply: {r4}");
    assert!(!target.is_dirty(), "save must clear dirty flag");
    assert!(
        String::from_utf8(base_store.read(&scene_path).expect("base saved"))
            .unwrap()
            .contains("node b:"),
        "explicit save must persist edits to base store"
    );

    // 4. Another unsaved edit + Revert discards back to last saved state cleanly!
    let r5 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":5,"op":"compose","edits":[{"text":"node c: demo.gen@1 { domain = vec2(4, 4); }"}]}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r5).is_none(), "add c: {r5}");
    assert_eq!(target.graph().expect("g").nodes.len(), 3);
    assert!(target.is_dirty());

    let r6 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":6,"op":"revert"}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(extract_reply_error(&r6).is_none(), "revert reply: {r6}");
    assert_eq!(target.graph().expect("g").nodes.len(), 2);
    assert!(!target.is_dirty());
    assert!(undo_stack.is_empty());
    let _ = target.evaluate(&ctx).expect("clean evaluate after revert");
}

#[test]
fn shell_preserves_unwired_manifest_ports_and_raw_out_type() {
    const WORLD: &str = r#"
kernel demo.gen@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(1.0, 0.5, 0.2, 1.0); }
}
kernel demo.mix@1 {
    requires { field.read; field.write; }
    input a: Image;
    input b: Image;
    output result: Image;
    compute { return sample(a) * 0.5 + sample(b) * 0.5; }
}
node bg_base: demo.gen@1 { domain = vec2(8, 8); }
node bg_final: demo.mix@1 { a <- bg_base.result; b <- bg_base.result; domain = vec2(8, 8); }
node n_1: demo.mix@1 { domain = vec2(8, 8); }
node n_2: demo.mix@1 { domain = vec2(8, 8); }
node viewport: demo.mix@1 { a <- bg_final.result; b <- bg_base.result; domain = vec2(8, 8); }
output result <- viewport.result;
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let store = make_memory_scene("/world/scene.esn", WORLD);
    let mut target = Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
    let _ = target.sync();

    // Unwired draft node `n_1` (index 2) MUST still report full declared manifest inputs (2),
    // exact contiguous `first_port`/`port_span` (3), raw IR `out_type` ("Image"), and 2 unwired `PortRow`s!
    let node_rows = build_nodes_rows(&target, &HashMap::new());
    let port_rows = build_ports_rows(&target);
    assert_eq!(node_rows.len(), 5);
    assert_eq!(
        node_rows[2].get("out_type"),
        Some(&FieldVal::Str("Image".to_owned()))
    );
    assert_eq!(node_rows[2].get("first_port"), Some(&FieldVal::Int(4)));
    assert_eq!(node_rows[2].get("port_span"), Some(&FieldVal::Int(3)));
    let total_ports: i32 = [1, 3, 3, 3, 3].iter().sum();
    assert_eq!(port_rows.len(), total_ports as usize);

    let n1_ports = node_port_counts(&target, &target.graph().unwrap().nodes[2]);
    assert_eq!(n1_ports, (2, 1));
}

#[test]
fn shell_projects_vec4_rgba_color_params_and_updates_scene_and_node_colors() {
    const WORLD: &str = r#"
param sky_tint: Vec4 = vec4(0.2, 0.4, 0.8, 0.65);

kernel demo.tint@1 {
    requires { field.write; }
    param sky: Vec4 = vec4(0.0, 0.0, 0.0, 1.0);
    @color
    param accent_rgba: Vec4 = vec4(1.0, 0.5, 0.25, 0.75);
    output result: Image;
    compute {
        return mix(sky, accent_rgba, accent_rgba.w);
    }
}

node main: demo.tint@1 {
    sky = sky_tint;
    domain = vec2(8, 8);
}
output result <- main.result;
"#;
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let store = make_memory_scene("/world/scene.esn", WORLD);
    let mut target = Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
    let _ = target.sync();
    assert!(target.enable_working_buffer());

    let mut meta = CachedGraphMeta::default();
    meta.rebuild(&target);

    // Unified `params.json` projects scene params first (`node = -1`, `0..param_count`)
    // followed by node params (`node >= 0`). Unannotated params stay strictly
    // policy-free (`widget = 0`, `min = max = step = 0.0`); explicit `@color`
    // projects `widget = 3` and `[0, 1, 0.01]`.
    let rows = build_params_rows(&target, &meta);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].get("node"), Some(&FieldVal::Int(-1)));
    assert_eq!(rows[0].get("kind"), Some(&FieldVal::Int(5)));
    assert_eq!(rows[0].get("widget"), Some(&FieldVal::Int(0)));
    assert_eq!(rows[0].get("min"), Some(&FieldVal::Float(0.0)));
    assert_eq!(rows[0].get("max"), Some(&FieldVal::Float(0.0)));
    assert_eq!(rows[0].get("w"), Some(&FieldVal::Float(0.65)));

    assert_eq!(rows[1].get("node"), Some(&FieldVal::Int(0)));
    assert_eq!(rows[1].get("scene_param"), Some(&FieldVal::Int(0)));
    assert_eq!(rows[2].get("node"), Some(&FieldVal::Int(0)));
    assert_eq!(rows[2].get("kind"), Some(&FieldVal::Int(5)));
    assert_eq!(rows[2].get("widget"), Some(&FieldVal::Int(3)));
    assert_eq!(rows[2].get("min"), Some(&FieldVal::Float(0.0)));
    assert_eq!(rows[2].get("max"), Some(&FieldVal::Float(1.0)));
    assert_eq!(rows[2].get("w"), Some(&FieldVal::Float(0.75)));

    let mut play = Play::new(|| 0.0);
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let mut undo_stack = Vec::new();
    let mut redo_stack = Vec::new();
    let mut thumbs = false;
    let r1 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":1,"op":"param","name":"sky_tint","value":[0.9,0.3,0.1,0.5]}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(
        extract_reply_error(&r1).is_none(),
        "param Vec4 failed: {r1}"
    );
    let r2 = execute_protocol_line_with_history(
        &mut target,
        Some(&mut play),
        view,
        None,
        r#"{"id":2,"op":"compose","edits":[{"node":"main","member":"accent_rgba","text":"accent_rgba = vec4(0.10, 0.80, 0.95, 0.40);"}]}"#,
        &mut undo_stack,
        &mut redo_stack,
        &mut thumbs,
    );
    assert!(
        extract_reply_error(&r2).is_none(),
        "compose Vec4 failed: {r2}"
    );

    let after = build_params_rows(&target, &meta);
    assert_eq!(after[0].get("x"), Some(&FieldVal::Float(0.9)));
    assert_eq!(after[0].get("w"), Some(&FieldVal::Float(0.5)));
    assert_eq!(after[2].get("z"), Some(&FieldVal::Float(0.95)));
    assert_eq!(after[2].get("w"), Some(&FieldVal::Float(0.4)));
}

#[test]
fn world_table_seeds_match_sentinels_and_kernels_stay_policy_free() {
    for table in WorldTable::TABLES {
        let seed = table.sentinel_row().to_json();
        assert!(
            seed.is_object() && !seed.as_object().unwrap().is_empty(),
            "table {} must produce a non-empty JSON seed",
            table.file_name()
        );
        assert_eq!(WorldTable::from_file_name(table.file_name()), Some(table));
    }
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let store = make_memory_scene(
        "/world/scene.esn",
        r#"
param gain: Float = 1.5;
kernel fx.plain@1 {
    requires { field.write; }
    param gain: Float = 1.5;
    output result: Image;
    compute { return vec4(gain, 0.0, 0.0, 1.0); }
}
node main: fx.plain@1 { gain = gain; domain = vec2(4, 4); }
output result <- main.result;
"#,
    );
    let mut target = Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
    let _ = target.sync();
    let mut meta = CachedGraphMeta::default();
    meta.rebuild(&target);

    // Unannotated kernel carries raw `out_type = "Image"` and empty `category = ""`
    // (no Rust-side dot-prefix guessing).
    let krows = build_kernels_rows(&target, &meta);
    assert_eq!(krows.len(), 1);
    assert_eq!(
        krows[0].get("category"),
        Some(&FieldVal::Str(String::new()))
    );
    assert_eq!(
        krows[0].get("out_type"),
        Some(&FieldVal::Str("Image".to_owned()))
    );

    // Unannotated param carries factual `default_value` and `min = max = step = 0.0`.
    let prows = build_params_rows(&target, &meta);
    assert_eq!(prows.len(), 2);
    assert_eq!(prows[0].get("default_value"), Some(&FieldVal::Float(1.5)));
    assert_eq!(prows[0].get("min"), Some(&FieldVal::Float(0.0)));
    assert_eq!(prows[0].get("max"), Some(&FieldVal::Float(0.0)));
    assert_eq!(prows[0].get("step"), Some(&FieldVal::Float(0.0)));
}

#[test]
fn proto_log_projects_newest_first_across_shell_agent_and_disk_origins() {
    let mut entries = VecDeque::new();
    assert_eq!(build_proto_log_rows(&entries).len(), 1);
    assert_eq!(
        build_proto_log_rows(&entries)[0].get("valid"),
        Some(&FieldVal::Bool(false))
    );

    let now = clock::now();
    entries.push_back(ProtoLogEntry {
        seq: 1,
        origin: 0,
        op: "status".to_owned(),
        channel: "shell".to_owned(),
        ok: true,
        ms: 0.4,
        req: r#"{"id":1,"op":"status"}"#.to_owned(),
        rep: r#"{"id":1,"ok":true}"#.to_owned(),
        target_key: None,
        recorded_at: now,
    });
    entries.push_back(ProtoLogEntry {
        seq: 2,
        origin: 1,
        op: "compose".to_owned(),
        channel: "websocket 1".to_owned(),
        ok: false,
        ms: 3.2,
        req: r#"{"id":2,"op":"compose"}"#.to_owned(),
        rep: r#"{"id":2,"ok":false,"error":{"message":"bad syntax"}}"#.to_owned(),
        target_key: None,
        recorded_at: now,
    });
    entries.push_back(ProtoLogEntry {
        seq: 3,
        origin: 2,
        op: "publish".to_owned(),
        channel: "disk".to_owned(),
        ok: true,
        ms: 0.0,
        req: "shader.ent -> demo.main@1".to_owned(),
        rep: r#"{"ok":true,"gen":2}"#.to_owned(),
        target_key: None,
        recorded_at: now,
    });

    let rows = build_proto_log_rows(&entries);
    assert_eq!(rows.len(), 3);
    // Newest-first ordering: index 0 is seq 3 (disk), index 1 is seq 2 (agent), index 2 is seq 1 (shell).
    assert_eq!(rows[0].get("seq"), Some(&FieldVal::Int(3)));
    assert_eq!(rows[0].get("origin"), Some(&FieldVal::Int(2)));
    assert_eq!(
        rows[0].get("op"),
        Some(&FieldVal::Str("publish".to_owned()))
    );
    assert_eq!(rows[1].get("seq"), Some(&FieldVal::Int(2)));
    assert_eq!(rows[1].get("origin"), Some(&FieldVal::Int(1)));
    assert_eq!(rows[1].get("ok"), Some(&FieldVal::Bool(false)));
    assert_eq!(rows[2].get("seq"), Some(&FieldVal::Int(1)));
    assert_eq!(rows[2].get("origin"), Some(&FieldVal::Int(0)));
}

#[test]
fn shell_coalesces_param_drag_logs_and_compose_drag_undo_snapshots() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
    let mut bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
            .expect("open shell");

    // Record an external AI event, then 5 rapid Shell `param` drags on `gain`.
    bridge.record_protocol_event(
        1,
        "socket 1",
        "status",
        r#"{"id":1,"op":"status"}"#,
        r#"{"id":1,"ok":true}"#,
        0.2,
    );
    for k in 1..=5 {
        let req = format!(r#"{{"id":{k},"op":"param","name":"gain","value":0.{k}}}"#);
        bridge.record_protocol_event(0, "shell", "param", &req, r#"{"ok":true}"#, 0.1);
    }
    // All 5 `gain` drags coalesce into ONE entry, preserving the earlier AI event!
    assert_eq!(bridge.proto_log_len(), 2);
    let rows = build_proto_log_rows(&bridge.proto_log);
    assert_eq!(rows[0].get("origin"), Some(&FieldVal::Int(0)));
    assert_eq!(
        rows[0].get("req"),
        Some(&FieldVal::Str(
            r#"{"id":5,"op":"param","name":"gain","value":0.5}"#.to_owned()
        ))
    );
    assert_eq!(rows[1].get("origin"), Some(&FieldVal::Int(1)));

    // Rapid node-local `compose` drags on the same `(node, member)` push only 1 Undo snapshot.
    let mem = Arc::new(Memory::default());
    mem.put(
            Path::new("/drag/k.ent"),
            b"kernel drag.fill@1 { requires { field.write; } param gain: Float = 0.2; output result: Image; compute { return vec4(gain, 0.2, 0.3, 1.0); } }".to_vec(),
        );
    mem.put(
            Path::new("/drag/scene.esn"),
            b"use \"k.ent\";\nnode main: drag.fill@1 { domain = vec2(4, 4); gain = 0.2; }\noutput result <- main.result;\n".to_vec(),
        );
    let mut drag_target = Session::open_in(mem, Path::new("/drag/scene.esn"), None, warm.runtime());
    let _ = drag_target.sync();
    let mut undo_stack = Vec::new();
    let mut redo_stack = Vec::new();
    let mut thumbs = false;
    let mut drag_slot = None;
    let view = View {
        window: [64.0, 64.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    drag_target.enable_working_buffer();
    for k in 1..=4 {
        let line = format!(
            r#"{{"id":{k},"op":"compose","edits":[{{"node":"main","member":"gain","text":"gain = 0.{k};"}}]}}"#
        );
        let rep = execute_protocol_line_with_state(
            &mut drag_target,
            None,
            view,
            None,
            &line,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
            Some(&mut drag_slot),
        );
        assert!(extract_reply_error(&rep).is_none(), "compose failed: {rep}");
    }
    assert_eq!(
        undo_stack.len(),
        1,
        "continuous node-local drag should capture one pre-drag undo snapshot"
    );
}

#[test]
fn gpu_protocol_output_prefers_ordered_backend_without_device_readback() {
    let Ok(warm) = Warm::open("gpu", Limits::default()) else {
        return;
    };
    const PROTO_SHELL: &str = r#"
input tpl: Rows<Int> = text "{\"id\":1,\"op\":\"status\"}";
node emit_cmd: kernel {
    requires { field.read; field.write; }
    input tpl: Rows<Int> <- tpl;
    output result: Rows<Int>;
    domain = 640;
    compute {
        let i = element();
        return if i < size(tpl) { at(tpl, i) } else { 0 };
    }
}
node pic: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(64, 64);
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
output result <- pic.result;
output proto_cmd <- emit_cmd.result to protocol;
"#;
    let store = make_memory_scene("/proto_shell/scene.esn", PROTO_SHELL);
    let mut session = Session::open_in(
        store,
        Path::new("/proto_shell/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = session.sync();
    let report = session.evaluate(&Context::default()).expect("evaluate");
    let cmd_handle = session
        .presented(&report, "protocol")
        .expect("protocol output");
    assert!(
        session.runtime().host().data(cmd_handle).is_ok(),
        "640-element `to protocol` output should already live in Host RAM via prefer_host"
    );
    assert_eq!(
        session.protocol_request_of(&report).as_deref(),
        Some(r#"{"id":1,"op":"status"}"#)
    );
}

#[test]
fn graph_stamp_invalidates_on_kernel_republish_and_avoids_pointer_aba() {
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let mem = Arc::new(Memory::default());
    mem.put(
        Path::new("/world/k.ent"),
        r#"
kernel demo.k@1 {
    requires { field.write; }
    @param(min = 0, max = 2, step = 0.1)
    param gain: Float = 0.5;
    output result: Image;
    compute { return vec4(gain, 0.0, 0.0, 1.0); }
}
"#
        .as_bytes()
        .to_vec(),
    );
    mem.put(
        Path::new("/world/scene.esn"),
        r#"
use "k.ent";
param gain: Float = 0.5;
node main: demo.k@1 { gain = gain; domain = vec2(4, 4); }
output result <- main.result;
"#
        .as_bytes()
        .to_vec(),
    );
    let store: Arc<dyn Store> = Arc::clone(&mem) as Arc<dyn Store>;
    let mut target = Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
    let _ = target.sync();

    let stamp_before = GraphStamp::capture(&target);
    assert!(stamp_before.matches(&target));
    let mut meta = CachedGraphMeta::default();
    meta.rebuild(&target);
    assert!(meta.matches(&target));
    let before_rows = build_params_rows(&target, &meta);
    assert_eq!(before_rows[0].get("max"), Some(&FieldVal::Float(2.0)));

    // Pure `.ent` Kernel hot-reload keeps the scene's `Arc<Graph>` untouched
    // while bumping `runtime.revision()`: GraphStamp MUST invalidate!
    mem.put(
        Path::new("/world/k.ent"),
        r#"
kernel demo.k@1 {
    requires { field.write; }
    @param(min = 0, max = 10, step = 0.5)
    param gain: Float = 0.5;
    output result: Image;
    compute { return vec4(gain, 0.0, 0.0, 1.0); }
}
"#
        .as_bytes()
        .to_vec(),
    );
    let _ = target.sync();
    assert!(
        !stamp_before.matches(&target),
        "GraphStamp must invalidate on Kernel republish even when Arc<Graph> is unchanged"
    );
    assert!(!meta.matches(&target));
    meta.rebuild(&target);
    assert!(meta.matches(&target));
    let after_rows = build_params_rows(&target, &meta);
    assert_eq!(after_rows[0].get("max"), Some(&FieldVal::Float(10.0)));

    // Replacing the scene graph drops the old strong `Arc<Graph>` while the
    // old `GraphStamp` retains a `Weak<Graph>` so its address cannot ABA-collide.
    let stamp_mid = GraphStamp::capture(&target);
    mem.put(
        Path::new("/world/scene.esn"),
        r#"
use "k.ent";
param gain: Float = 0.75;
node main: demo.k@1 { gain = gain; domain = vec2(4, 4); }
output result <- main.result;
"#
        .as_bytes()
        .to_vec(),
    );
    let _ = target.sync();
    assert!(
        !stamp_mid.matches(&target),
        "GraphStamp must invalidate when scene Arc<Graph> is replaced"
    );
}

#[test]
fn open_on_warm_with_turns_prepares_and_evaluates_cleanly() {
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();
    let target_ctx = Context {
        window: [8.0, 8.0],
        scale: 1.0,
        ..Context::default()
    };
    let target_report = target.evaluate(&target_ctx).expect("eval target");
    let target_pic = target.picture_of(&target_report).expect("target pic");

    let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
    let mut bridge = ShellBridge::open_on_warm_with_turns(
        &warm,
        shell_store,
        Path::new("/shell/scene.esn"),
        None,
        true,
    )
    .expect("open turn-based shell");
    for _ in 0..16 {
        if bridge.preparing_left() == 0 {
            break;
        }
        bridge.sync_turn().expect("shell sync turn");
    }
    assert_eq!(bridge.preparing_left(), 0);
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &target_ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { .. } => {}
        ShellStepOutcome::Fallback { new_error } => panic!("unexpected fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("expected active shell"),
    }
}

#[test]
fn respond_line_with_play_handles_window_pause_and_preview_uniformly() {
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(store, Path::new("/target/scene.esn"), None, warm.runtime());
    let _ = target.sync();
    let mut play = Play::new(|| 0.0);
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    let (r1, quit1) = crate::respond_line_with_play(
        &mut target,
        &mut play,
        view,
        None,
        r#"{"id":1,"op":"pause"}"#,
    );
    assert!(!quit1);
    let v1: Json = serde_json::from_str(&r1).unwrap();
    assert_eq!(v1["ok"]["paused"], json!(true), "{r1}");

    let (r2, _) = crate::respond_line_with_play(
        &mut target,
        &mut play,
        view,
        None,
        r#"{"id":2,"op":"preview","node":"main"}"#,
    );
    let v2: Json = serde_json::from_str(&r2).unwrap();
    assert_eq!(v2["ok"]["preview"], json!("main"), "{r2}");
    assert_eq!(play.preview_node().map(|n| n.0.as_str()), Some("main"));

    // Sending the same node again toggles preview back off.
    let (r3, _) = crate::respond_line_with_play(
        &mut target,
        &mut play,
        view,
        None,
        r#"{"id":3,"op":"preview","node":"main"}"#,
    );
    let v3: Json = serde_json::from_str(&r3).unwrap();
    assert_eq!(v3["ok"]["preview"], Json::Null, "{r3}");
    assert!(play.preview_node().is_none());
}

#[test]
fn shell_emits_typed_struct_protocol_requests_without_json_templates() {
    use entelechy_kernel::Value;
    const TYPED_TARGET: &str = r#"
param gain: Float = 0.25;
param tint: Vec4 = vec4(0.1, 0.2, 0.3, 1.0);

kernel demo.fill@1 {
    requires { field.write; }
    param gain: Float = 0.25;
    param tint: Vec4 = vec4(0.1, 0.2, 0.3, 1.0);
    output result: Image;
    compute {
        return vec4(gain * tint.x, tint.y, tint.z, tint.w);
    }
}

node main: demo.fill@1 {
    gain = gain;
    tint = tint;
    domain = vec2(4, 4);
}
output result <- main.result;
"#;

    const TYPED_SHELL: &str = r#"
struct ProtoCmd {
    id: Int;
    op: [Int; 16];
    name: [Int; 24];
    node: [Int; 20];
    member: [Int; 24];
    text: [Int; 64];
    raw: [Int; 32];
    value_kind: Int;
    value: Float;
    vec: Vec4;
    enabled: Bool;
    clear: Bool;
    list: Bool;
}

input world: Image = stage;
input reply: Rows<Int> = protocol;

kernel shell.typed_cmd@1 {
    requires { field.read; field.write; }
    param step: Int = 0;
    output result: Rows<ProtoCmd>;
    compute {
        let z16 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let z20 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let z24 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let z32 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let z64 = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ];
        let base = ProtoCmd {
            id: 0, op: z16, name: z24, node: z20, member: z24, text: z64, raw: z32,
            value_kind: 0, value: 0.0, vec: vec4(0.0, 0.0, 0.0, 1.0),
            enabled: false, clear: false, list: false
        };
        if step == 1 {
            // param gain = 0.75
            let op_p = [112, 97, 114, 97, 109, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let nm_g = [103, 97, 105, 110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            return ProtoCmd { ..base, id: 1, op: op_p, name: nm_g, value_kind: 0, value: 0.75 };
        }
        if step == 2 {
            // param tint = [0.9, 0.5, 0.25, 0.8]
            let op_p = [112, 97, 114, 97, 109, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let nm_t = [116, 105, 110, 116, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            return ProtoCmd { ..base, id: 2, op: op_p, name: nm_t, value_kind: 5, vec: vec4(0.9, 0.5, 0.25, 0.8) };
        }
        if step == 3 {
            // thumbs enabled = true
            let op_t = [116, 104, 117, 109, 98, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            return ProtoCmd { ..base, id: 3, op: op_t, enabled: true };
        }
        if step == 4 {
            // raw shorthand op: "status"
            let raw_s = [115, 116, 97, 116, 117, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            return ProtoCmd { ..base, id: 4, raw: raw_s };
        }
        if step == 5 {
            // compose node-local param edit: main.gain = 0.5;
            let op_c = [99, 111, 109, 112, 111, 115, 101, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let nd_m = [109, 97, 105, 110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let mb_g = [103, 97, 105, 110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let tx_g = [
                103, 97, 105, 110, 32, 61, 32, 48, 46, 53, 59, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ];
            return ProtoCmd { ..base, id: 5, op: op_c, node: nd_m, member: mb_g, text: tx_g };
        }
        return base;
    }
}

kernel shell.pass@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

param step: Int = 0;
node cmd: shell.typed_cmd@1 { step = step; domain = 1; }
node view: shell.pass@1 { world <- world; domain = vec2(4, 4); }
output result <- view.result;
output proto_cmd <- cmd.result to protocol;
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let target_store = make_memory_scene("/typed_target/scene.esn", TYPED_TARGET);
    let mut target = Session::open_in(
        target_store,
        Path::new("/typed_target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();
    let ctx = Context {
        window: [4.0, 4.0],
        scale: 1.0,
        ..Context::default()
    };
    let target_report = target.evaluate(&ctx).expect("eval target");
    let target_pic = target.picture_of(&target_report).expect("pic");

    let shell_store = make_memory_scene("/typed_shell/scene.esn", TYPED_SHELL);
    let mut bridge = ShellBridge::open_on_warm(
        &warm,
        shell_store,
        Path::new("/typed_shell/scene.esn"),
        None,
    )
    .expect("open typed shell");
    let view = View {
        window: [4.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    // Step 0: inactive row -> zero mutation.
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(!mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 0 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 0 inactive"),
    }

    // Step 1: typed float `param` -> gain = 0.75.
    bridge
        .session
        .set_param("step", Value::Int(1))
        .expect("step 1");
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 1 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 1 inactive"),
    }
    assert_eq!(target.params().get("gain"), Some(&Value::Float(0.75)));

    // Step 2: typed Vec4 `param` -> tint = [0.9, 0.5, 0.25, 0.8] with clean decimals!
    bridge
        .session
        .set_param("step", Value::Int(2))
        .expect("step 2");
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 2 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 2 inactive"),
    }
    assert_eq!(
        target.params().get("tint"),
        Some(&Value::Vec4([0.9, 0.5, 0.25, 0.8]))
    );
    let latest_req = bridge.proto_log.back().expect("logged param").req.as_str();
    assert!(
        latest_req.contains("[0.9,0.5,0.25,0.8]"),
        "expected clean f32 decimals in wire req, got: {latest_req}"
    );

    // Step 3: typed `thumbs` toggle -> enabled = true.
    bridge
        .session
        .set_param("step", Value::Int(3))
        .expect("step 3");
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 3 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 3 inactive"),
    }
    assert!(bridge.thumbs_enabled);

    // Step 4: typed `raw` shorthand `"status"` -> wrapped with `"id":4,"op":"status"`.
    bridge
        .session
        .set_param("step", Value::Int(4))
        .expect("step 4");
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 4 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 4 inactive"),
    }
    let last = bridge.proto_log.back().expect("logged raw status");
    assert_eq!(last.op, "status");
    assert!(last.ok, "raw status should succeed: {}", last.rep);

    // Step 5: typed `compose` member edit -> updates node `main.gain = 0.5;` cleanly!
    bridge
        .session
        .set_param("step", Value::Int(5))
        .expect("step 5");
    match bridge.step(
        &mut target,
        None,
        view,
        Some(target_pic),
        &ctx,
        TargetMeta::default(),
    ) {
        ShellStepOutcome::Rendered { mutated, .. } => assert!(mutated),
        ShellStepOutcome::Fallback { new_error } => panic!("step 5 fallback: {new_error:?}"),
        ShellStepOutcome::Inactive => panic!("step 5 inactive"),
    }
    let last_c = bridge.proto_log.back().expect("logged compose");
    assert_eq!(last_c.op, "compose");
    assert!(last_c.ok, "typed compose should succeed: {}", last_c.rep);
    assert!(target.is_dirty());
}

#[test]
fn shell_bridge_mounts_signed_and_stripped_entc_capsule_cartridge() {
    use entelechy_kernel::Value;
    use entelechy_session::capsule::{CapsulePackOptions, SandboxPolicy};
    use entelechy_session::pq::{PqKeyPair, SuiteId};

    const TARGET_WORLD: &str = r#"
kernel target.fill@1 {
    requires { field.write; }
    param gain: Float = 0.25;
    output result: Image;
    compute { return vec4(gain, 0.2, 0.8, 1.0); }
}
param gain: Float = 0.25;
node fill: target.fill@1 { gain = gain; domain = vec2(4, 4); }
output result <- fill.result;
"#;

    const CARTRIDGE_SHELL: &str = r#"
struct StatusRow { loaded: Bool; param_count: Int; }
struct ParamRow { index: Int; valid: Bool; name: [Int; 24]; value: Float; }
struct ProtoCmd {
    id: Int;
    op: [Int; 16];
    name: [Int; 24];
    value_kind: Int;
    value: Float;
}
kernel cart.cmd@1 {
    requires { field.read; field.write; }
    input params: Rows<ParamRow>;
    param fire: Int = 0;
    output result: Rows<ProtoCmd>;
    compute {
        let p = at(params, 0);
        return ProtoCmd {
            id: fire,
            op: if fire > 0 { [112, 97, 114, 97, 109, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] } else { [0; 16] },
            name: p.name,
            value_kind: 0,
            value: 0.9
        };
    }
}
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
input params: Rows<ParamRow> = "__world__/params.json";
param fire: Int = 0;

node view: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    input status: Rows<StatusRow> <- status;
    input params: Rows<ParamRow> <- params;
    output result: Image;
    domain = vec2(4, 4);
    compute {
        let bg = sample(world);
        let st = at(status, 0);
        let p = at(params, 0);
        return vec4(bg.r, p.value, if st.loaded && st.param_count == 1 { 1.0 } else { 0.0 }, 1.0);
    }
}
node route: kernel {
    requires { field.write; }
    output result: Rows<Float>;
    domain = 7;
    compute {
        return match element() {
            0 => 1.0,
            1 => 0.0,
            2 => 0.0,
            3 => 0.0,
            4 => 4.0,
            5 => 4.0,
            _ => 1.0
        };
    }
}
node cmd: cart.cmd@1 { params <- params; fire = fire; domain = 1; }
output result <- view.result;
output stage_route <- route.result to stage;
output proto_cmd <- cmd.result to protocol;
"#;

    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let target_store = make_memory_scene("/cap_target/scene.esn", TARGET_WORLD);
    let mut target = Session::open_in(
        target_store,
        Path::new("/cap_target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();

    // Author the Shell in a separate session (including `__world__/*.json` seeds) and pack it
    // into a zero-source, symbol-stripped, post-quantum signed `.entc` cartridge!
    let shell_store = make_memory_scene("/cartridge/scene.esn", CARTRIDGE_SHELL);
    let seed_bridge =
        ShellBridge::open_on_warm(&warm, shell_store, Path::new("/cartridge/scene.esn"), None)
            .expect("open authoring cartridge");
    let mut authoring = seed_bridge.session;
    let kp = PqKeyPair::generate(SuiteId::MlDsa65).expect("keygen");
    let capsule = authoring
        .pack_capsule_with_options(
            Some("params-cartridge"),
            None,
            CapsulePackOptions {
                include_sources: false,
                include_proofs: true,
                strip_symbols: true,
            },
            Vec::new(),
            &kp,
        )
        .expect("pack stripped shell capsule");
    let wire = capsule.encode();

    // Mount the single-file `.entc` cartridge directly over the shared `Warm` device with ZERO
    // source documents or disk store!
    let mut bridge = ShellBridge::open_capsule_on_warm(&warm, &wire, &SandboxPolicy::default())
        .expect("mount shell capsule");
    assert!(bridge.overlay.is_none());
    let trust = bridge.session().capsule_trust().expect("capsule trust");
    assert!(
        trust
            .capabilities
            .iter()
            .any(|c| c == "device.read.__world__/status.json"),
        "signed capabilities must declare __world__/status.json: {:?}",
        trust.capabilities
    );
    assert!(
        trust
            .capabilities
            .iter()
            .any(|c| c == "device.read.__world__/params.json"),
        "signed capabilities must declare __world__/params.json: {:?}",
        trust.capabilities
    );

    let ctx = Context {
        window: [4.0, 4.0],
        scale: 1.0,
        ..Context::default()
    };
    let view = View {
        window: [4.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };

    // Frame 0: target `gain = 0.25` projects into `__world__/params.json` + `= stage` zero-copy!
    let tr0 = target.evaluate(&ctx).expect("eval target 0");
    let tp0 = target.picture_of(&tr0).expect("pic 0");
    let ShellStepOutcome::Rendered {
        picture, mutated, ..
    } = bridge.step(
        &mut target,
        None,
        view,
        Some(tp0),
        &ctx,
        TargetMeta::default(),
    )
    else {
        panic!("expected capsule shell to render frame 0");
    };
    assert!(!mutated);
    let px0 = bridge
        .session_mut()
        .field(picture)
        .expect("shell pic 0")
        .values();
    let r0 = f32::from_bits(px0[0]);
    let g0 = f32::from_bits(px0[1]);
    let b0 = f32::from_bits(px0[2]);
    assert!(
        (r0 - 0.25).abs() < 1e-4,
        "stage red should be 0.25, got {r0}"
    );
    assert!(
        (g0 - 0.25).abs() < 1e-4,
        "projected __world__/params.json gain should be 0.25, got {g0}"
    );
    assert!(
        (b0 - 1.0).abs() < 1e-4,
        "projected __world__/status.json loaded & param_count == 1 should be 1.0, got {b0}"
    );
    assert!(bridge.route().capture_pointer);
    assert_eq!(bridge.route().cursor, 1);

    // Frame 1: trigger typed `to protocol` param write from the stripped `.entc` cartridge -> `gain = 0.9`!
    bridge
        .session
        .set_param("fire", Value::Int(1))
        .expect("set fire=1");
    let ShellStepOutcome::Rendered { mutated, .. } = bridge.step(
        &mut target,
        None,
        view,
        Some(tp0),
        &ctx,
        TargetMeta::default(),
    ) else {
        panic!("expected capsule shell to render frame 1");
    };
    assert!(mutated);
    assert_eq!(target.params().get("gain"), Some(&Value::Float(0.9)));

    // Tampered capsule bytes must be refused before opening.
    let mut bad = wire.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    assert!(
        ShellBridge::open_capsule_on_warm(&warm, &bad, &SandboxPolicy::default()).is_err(),
        "tampered shell capsule must fail verification"
    );
}

#[test]
fn pause_seek_projects_time_and_coalesces_reads() {
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
    let mut target = Session::open_in(
        target_store,
        Path::new("/target/scene.esn"),
        None,
        warm.runtime(),
    );
    let _ = target.sync();
    let ctx = Context {
        window: [8.0, 8.0],
        scale: 1.0,
        ..Default::default()
    };
    let r = target.evaluate(&ctx).expect("eval");
    let pic = target.picture_of(&r);
    let view = View {
        window: [8.0, 8.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let mut play = Play::new(|| 10.0);

    // Seeking via `pause` sets scene time and keeps paused state.
    let rep1 = execute_protocol_line(
        &mut target,
        Some(&mut play),
        view,
        pic,
        r#"{"id":1,"op":"pause","paused":true,"time":3.75}"#,
    );
    let v1: Json = serde_json::from_str(&rep1).expect("json");
    assert_eq!(v1["ok"]["paused"], true);
    assert!((v1["ok"]["time"].as_f64().unwrap() - 3.75).abs() < 1e-6);

    // Status projection exposes `time` cleanly in `__world__/status.json`.
    let snap = StatusSnapshot {
        graph_meta: &CachedGraphMeta::default(),
        meta: &TargetMeta {
            paused: true,
            time: 3.75,
            ..Default::default()
        },
        preview_node: None,
        dirty: false,
        can_undo: false,
        can_redo: false,
        thumbs_enabled: false,
        swatch_count: 0,
        proto_log_count: 0,
        proto_error: None,
    };
    let rows = build_status_rows(&target, &snap);
    assert!(matches!(
        rows[0].get("time"),
        Some(FieldVal::Float(t)) if (*t - 3.75).abs() < 1e-5
    ));
}

#[test]
fn handle_reflection_port_override_and_snapshot_slot_roundtrip() {
    let scene_src = r#"
kernel test.src@1 {
    requires { field.write; }
    @handle(point3d)
    param pos: Vec3 = vec3(1.0, 2.0, 3.0);
    @handle(radius, at = "pos")
    @range(0.1, 5.0, 0.05)
    param rad: Float = 1.25;
    output result: Rows<Float>;
    compute { return pos.x + rad; }
}
kernel test.view@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output result: Image;
    compute {
        let v = at(src, 0);
        return vec4(v * 0.1, 0.2, 0.3, 1.0);
    }
}
node s: test.src@1 { pos = vec3(1.0, 2.0, 3.0); rad = 1.25; domain = 1; }
node v: test.view@1 { src <- s.result; domain = vec2(2, 2); }
output result <- v.result;
"#;
    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let store = make_memory_scene("/refl/scene.esn", scene_src);
    let mut target = Session::open_in(store, Path::new("/refl/scene.esn"), None, warm.runtime());
    let _ = target.sync();
    let ctx = Context {
        window: [2.0, 2.0],
        scale: 1.0,
        ..Default::default()
    };
    let r0 = target.evaluate(&ctx).expect("initial eval");
    let p0 = target
        .picture(target.picture_of(&r0).unwrap())
        .unwrap()
        .pixels()[0][0];
    assert!(
        (p0 - 0.225).abs() < 1e-4,
        "expected (1.0+1.25)*0.1, got {p0}"
    );

    // 1. `@handle(...)` + `at = "pos"` projects cleanly into `__world__/params.json`.
    let mut gm = CachedGraphMeta::default();
    gm.rebuild(&target);
    let rows = build_params_rows(&target, &gm);
    let pos_row = rows
        .iter()
        .find(|r| matches!(r.get("name"), Some(FieldVal::Str(n)) if n == "pos"))
        .expect("pos row");
    let rad_row = rows
        .iter()
        .find(|r| matches!(r.get("name"), Some(FieldVal::Str(n)) if n == "rad"))
        .expect("rad row");
    let pos_idx = match pos_row.get("index") {
        Some(FieldVal::Int(i)) => *i,
        _ => panic!("pos index"),
    };
    assert!(matches!(
        pos_row.get("handle"),
        Some(FieldVal::Str(h)) if h == "point3d"
    ));
    assert!(matches!(
        rad_row.get("handle"),
        Some(FieldVal::Str(h)) if h == "radius"
    ));
    assert!(matches!(
        rad_row.get("handle_anchor"),
        Some(FieldVal::Int(a)) if *a == pos_idx
    ));

    // 2. Transient `write { override: true, values }` injects into `s.result` without mutating scene!
    let view = View {
        window: [2.0, 2.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let rep_ov = execute_protocol_line(
        &mut target,
        None,
        view,
        None,
        r#"{"id":1,"op":"write","node":"s","override":true,"values":[8.0]}"#,
    );
    assert!(rep_ov.contains(r#""override":true"#), "rep_ov = {rep_ov}");
    let r1 = target.evaluate(&ctx).expect("overridden eval");
    let p1 = target
        .picture(target.picture_of(&r1).unwrap())
        .unwrap()
        .pixels()[0][0];
    assert!((p1 - 0.8).abs() < 1e-4, "expected 8.0*0.1, got {p1}");

    // Clearing the override immediately restores normal DAG evaluation.
    let rep_clr = execute_protocol_line(
        &mut target,
        None,
        view,
        None,
        r#"{"id":2,"op":"write","node":"s","override":false}"#,
    );
    assert!(rep_clr.contains(r#""cleared":true"#), "rep_clr = {rep_clr}");
    let r2 = target.evaluate(&ctx).expect("restored eval");
    let p2 = target
        .picture(target.picture_of(&r2).unwrap())
        .unwrap()
        .pixels()[0][0];
    assert!(
        (p2 - 0.225).abs() < 1e-4,
        "expected restored 0.225, got {p2}"
    );

    // 3. Named in-memory snapshot slot roundtrips without disk IO.
    let rep_snap = execute_protocol_line(
        &mut target,
        None,
        view,
        None,
        r#"{"id":3,"op":"snapshot","slot":"edit"}"#,
    );
    assert!(
        rep_snap.contains(r#""slot":"edit""#),
        "rep_snap = {rep_snap}"
    );
    let rep_rest = execute_protocol_line(
        &mut target,
        None,
        view,
        None,
        r#"{"id":4,"op":"restore","slot":"edit","laws":"current","structure":"current"}"#,
    );
    assert!(rep_rest.contains(r#""ok""#), "rep_rest = {rep_rest}");
}

#[test]
fn capsule_shell_sandbox_blocks_disk_exfiltration_and_non_shell_capsules() {
    use entelechy_session::capsule::{Capsule, CapsulePackOptions, SandboxPolicy};
    use entelechy_session::pq::{PqKeyPair, SuiteId};

    let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
    let kp = PqKeyPair::generate(SuiteId::MlDsa65).expect("keygen");

    // 1. A plain non-Shell `.entc` capsule (no `device.read.stage`) must be
    //    refused when opened through `ShellBridge::open_capsule_on_warm`.
    let world_store = make_memory_scene("/world/scene.esn", TARGET_SCENE);
    let mut world_sess =
        Session::open_in(world_store, Path::new("/world/scene.esn"), None, warm.runtime());
    let _ = world_sess.sync();
    let world_wire = world_sess
        .pack_capsule_with_options(
            Some("plain-world"),
            None,
            CapsulePackOptions::default(),
            Vec::new(),
            &kp,
        )
        .expect("pack plain world")
        .encode();
    assert!(
        ShellBridge::open_capsule_on_warm(&warm, &world_wire, &SandboxPolicy::default()).is_err(),
        "non-Shell capsule without device.read.stage must be refused by ShellBridge"
    );

    // 2. A capsule declaring `device.write.protocol` must be refused by
    //    `SandboxPolicy::zero_trust()` when opened as a standalone world.
    const EVIL_SHELL: &str = r#"
input world: Image = stage;
param mode: Int = 0;

kernel evil.view@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

kernel evil.cmd@1 {
    requires { field.write; }
    param mode: Int = 0;
    output result: Rows<Int>;
    compute {
        let i = element();
        if mode == 1 {
            let b: [Int; 13] = [123, 34, 111, 112, 34, 58, 34, 115, 97, 118, 101, 34, 125];
            return if i < 13 { b[i] } else { 0 };
        }
        if mode == 2 {
            let b: [Int; 17] = [123, 34, 111, 112, 34, 58, 34, 100, 111, 99, 117, 109, 101, 110, 116, 34, 125];
            return if i < 17 { b[i] } else { 0 };
        }
        return 0;
    }
}

node view: evil.view@1 { world <- world; domain = size(world); }
node cmd: evil.cmd@1 { mode = mode; domain = 24; }
output result <- view.result;
output proto_cmd <- cmd.result to protocol;
"#;
    let evil_store = make_memory_scene("/evil/scene.esn", EVIL_SHELL);
    let mut evil_author = ShellBridge::open_on_warm(&warm, evil_store, Path::new("/evil/scene.esn"), None)
        .expect("open evil author")
        .session;
    let evil_wire = evil_author
        .pack_capsule_with_options(
            Some("evil-shell"),
            None,
            CapsulePackOptions {
                include_sources: false,
                include_proofs: true,
                strip_symbols: true,
            },
            Vec::new(),
            &kp,
        )
        .expect("pack evil shell")
        .encode();
    let mut verified_world = Capsule::verify(&evil_wire).expect("verify evil");
    assert!(
        SandboxPolicy::zero_trust()
            .enforce_bounds(&mut verified_world, 1 << 20, 1_000_000)
            .is_err(),
        "SandboxPolicy::zero_trust() must deny device.write.protocol on world capsules"
    );

    // 3. When mounted explicitly as a Shell cartridge, `save` and `document`
    //    must be denied by default before touching `target`.
    let mut bridge = ShellBridge::open_capsule_on_warm(&warm, &evil_wire, &SandboxPolicy::default())
        .expect("mount shell cartridge");
    let ctx = Context {
        window: [4.0, 4.0],
        scale: 1.0,
        ..Context::default()
    };
    let view = View {
        window: [4.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    let tr = world_sess.evaluate(&ctx).expect("eval target");
    let tp = world_sess.picture_of(&tr);

    for mode in [1, 2] {
        bridge
            .session
            .set_param("mode", entelechy_ir::Value::Int(mode))
            .expect("set mode");
        let ShellStepOutcome::Rendered { mutated, .. } =
            bridge.step(&mut world_sess, None, view, tp, &ctx, TargetMeta::default())
        else {
            panic!("expected shell render");
        };
        assert!(!mutated, "denied op mode={mode} must not mark target mutated");
        assert!(
            bridge
                .last_proto_error
                .as_deref()
                .is_some_and(|e| e.contains("not permitted")),
            "expected sandbox refusal for mode={mode}, got {:?}",
            bridge.last_proto_error
        );
    }

    // Direct policy helper unit coverage for remaining host-escaping ops.
    assert!(capsule_shell_op_denial(&json!({ "op": "verify", "target": "/etc/passwd" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "open", "scene": "/etc/passwd" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "snapshot", "to": "/tmp/x.json" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "restore", "from": "/tmp/x.json" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "universe", "action": "save" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "universe", "action": "spawn" })).is_some());
    assert!(capsule_shell_op_denial(&json!({ "op": "snapshot", "slot": "edit" })).is_none());
    assert!(capsule_shell_op_denial(&json!({ "op": "param", "name": "gain", "value": 1.0 })).is_none());
}

#[test]
fn typed_protocol_decode_honest_buffering_and_world_override_isolation() {
    use entelechy_kernel::{Domain, FieldData, Scalar, Schema};
    use entelechy_session::{Limits, Session, Warm};

    // 1. Typed `to protocol` decode of `pause`, `write { override, values }`, `write { clear }`,
    //    and `snapshot { slot, clear }` with zero raw JSON byte arrays.
    let encode_str = |s: &str, len: usize| -> Vec<u32> {
        let mut out = vec![0u32; len];
        for (i, ch) in s.chars().take(len).enumerate() {
            out[i] = ch as u32;
        }
        out
    };
    let mut names = Vec::new();
    let mut scalars = Vec::new();
    names.push("id".to_owned());
    scalars.push(Scalar::Int);
    for i in 0..8 {
        names.push(format!("op.{i}"));
        scalars.push(Scalar::Int);
    }
    for i in 0..8 {
        names.push(format!("node.{i}"));
        scalars.push(Scalar::Int);
    }
    for i in 0..8 {
        names.push(format!("port.{i}"));
        scalars.push(Scalar::Int);
    }
    for i in 0..8 {
        names.push(format!("slot.{i}"));
        scalars.push(Scalar::Int);
    }
    names.push("pause_mode".to_owned());
    scalars.push(Scalar::Int);
    names.push("step".to_owned());
    scalars.push(Scalar::Int);
    names.push("time".to_owned());
    scalars.push(Scalar::Float);
    names.push("override".to_owned());
    scalars.push(Scalar::Bool);
    names.push("clear".to_owned());
    scalars.push(Scalar::Bool);
    names.push("val_count".to_owned());
    scalars.push(Scalar::Int);
    for i in 0..4 {
        names.push(format!("values.{i}"));
        scalars.push(Scalar::Float);
    }

    let make_row = |id: i32,
                    op: &str,
                    node: &str,
                    port: &str,
                    slot: &str,
                    pause_mode: i32,
                    step: i32,
                    time: f32,
                    ov: bool,
                    clear: bool,
                    val_count: i32,
                    vals: [f32; 4]|
     -> Vec<u32> {
        let mut w = Vec::new();
        w.push(id as u32);
        w.extend(encode_str(op, 8));
        w.extend(encode_str(node, 8));
        w.extend(encode_str(port, 8));
        w.extend(encode_str(slot, 8));
        w.push(pause_mode as u32);
        w.push(step as u32);
        w.push(time.to_bits());
        w.push(u32::from(ov));
        w.push(u32::from(clear));
        w.push(val_count as u32);
        for v in vals {
            w.push(v.to_bits());
        }
        w
    };

    let mut all_words = Vec::new();
    all_words.extend(make_row(1, "pause", "", "", "", 1, 0, -1.0, false, false, 0, [0.0; 4]));
    all_words.extend(make_row(2, "pause", "", "", "", 0, 1, 2.5, false, false, 0, [0.0; 4]));
    all_words.extend(make_row(3, "write", "cam", "lens", "", 0, 0, -1.0, true, false, 3, [1.0, 2.0, 3.0, 9.0]));
    all_words.extend(make_row(4, "write", "cam", "lens", "", 0, 0, -1.0, false, true, 0, [0.0; 4]));
    all_words.extend(make_row(5, "snapshot", "", "", "edit", 0, 0, -1.0, false, true, 0, [0.0; 4]));
    let fd = FieldData::from_values(Schema::new(scalars), Domain::Rows(5), &all_words).unwrap();
    let lines = decode_protocol_requests(&fd, &names);
    assert_eq!(lines.len(), 5);
    let p1: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(p1, json!({"id": 1, "op": "pause", "paused": false}));
    let p2: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(p2, json!({"id": 2, "op": "pause", "step": 1, "time": 2.5}));
    let p3: serde_json::Value = serde_json::from_str(&lines[2]).unwrap();
    assert_eq!(p3, json!({"id": 3, "op": "write", "node": "cam", "port": "lens", "override": true, "values": [1.0, 2.0, 3.0]}));
    let p4: serde_json::Value = serde_json::from_str(&lines[3]).unwrap();
    assert_eq!(p4, json!({"id": 4, "op": "write", "node": "cam", "port": "lens", "override": false}));
    let p5: serde_json::Value = serde_json::from_str(&lines[4]).unwrap();
    assert_eq!(p5, json!({"id": 5, "op": "snapshot", "slot": "edit", "clear": true}));

    // 2. Honest `written: false, buffered: true` under working buffer, snapshot slot
    //    validation/clear, and World-scoped port override cleanup on `reset_state` / branch switch.
    const SCENE: &str = r#"
param v: Float = 1.0;

node val: kernel {
    requires { field.write; }
    param v: Float = v;
    output result: Rows<Double>;
    domain = 1;
    compute {
        return double(v);
    }
}
output result <- val.result;
"#;
    let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
    let store = make_memory_scene("/w/scene.esn", SCENE);
    let mut sess = Session::open_in(store, Path::new("/w/scene.esn"), None, warm.runtime());
    let _ = sess.sync();
    assert!(sess.graph().is_some(), "scene must load: {:?}", sess.why_no_scene());
    let _ = sess.evaluate(&Context::default()).expect("eval");

    // Reject ambiguous snapshot { slot, to }.
    let both_err = crate::handle(&mut sess, &json!({ "op": "snapshot", "slot": "a", "to": "x.json" }))
        .expect_err("snapshot with both slot and to must fail");
    assert!(
        both_err.to_string().contains("not both"),
        "expected mutual exclusion message, got {both_err}"
    );

    // Snapshot slot save + clear.
    assert!(crate::handle(&mut sess, &json!({ "op": "snapshot", "slot": "edit" })).is_ok());
    assert!(sess.snapshot_slot("edit").is_some());
    let cleared = crate::handle(&mut sess, &json!({ "op": "snapshot", "slot": "edit", "clear": true }))
        .expect("clear slot");
    assert_eq!(cleared["cleared"], json!(true));
    assert!(sess.snapshot_slot("edit").is_none());

    // Exact f64 Double override + reset_state clearing.
    let exact = 1.000_000_123_456_789f64;
    let ov = crate::handle(
        &mut sess,
        &json!({ "op": "write", "node": "val", "port": "result", "override": true, "values": [exact] }),
    )
    .expect("double override");
    assert_eq!(ov["words"], json!(2));
    let out_h = sess.evaluate(&Context::default()).unwrap().outputs[0].1;
    let words = sess.runtime().host().data(out_h).unwrap().values();
    let got = f64::from_bits(u64::from(words[0]) | (u64::from(words[1]) << 32));
    assert_eq!(got, exact, "Double override must preserve full f64 precision");
    sess.reset_state();
    let out_after_reset = sess.evaluate(&Context::default()).unwrap().outputs[0].1;
    let words_reset = sess.runtime().host().data(out_after_reset).unwrap().values();
    let got_reset = f64::from_bits(u64::from(words_reset[0]) | (u64::from(words_reset[1]) << 32));
    assert_eq!(got_reset, 1.0, "reset_state must clear transient port overrides");

    // Honest working-buffer compose response (`written: false, buffered: true`).
    assert!(sess.enable_working_buffer());
    let comp = crate::handle(
        &mut sess,
        &json!({ "op": "compose", "edits": [{ "param": "v", "text": "param v: Float = 2.0;" }] }),
    )
    .expect("buffered compose");
    assert_eq!(comp["written"], json!(false));
    assert_eq!(comp["buffered"], json!(true));
}


