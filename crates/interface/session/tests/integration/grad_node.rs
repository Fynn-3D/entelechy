//! End-to-end tests for native `.esn` reverse-mode differentiation nodes
//! (`node g: grad { ... }`): single-target, multi-target, explicit `cotangent`,
//! `field` + `weight`, chained 2nd-order derivatives, live `publish` hot-reload,
//! sub-graph placement, 3-backend CPU/JIT/GPU parity, real 289-weight
//! `neural-live` self-training without hand-written backprop, and standalone
//! `.bundle` export & playback.

use std::path::{Path, PathBuf};

use entelechy_kernel::Context;
use entelechy_session::bundle::Bundle;
use entelechy_session::{Limits, Session, Wait};

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("entelechy-grad-node-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_session(scene: &Path, backend: &str) -> Option<Session> {
    let runtime = Session::runtime_for(backend, Limits::default()).ok()?;
    let mut session = Session::open_with(scene, None, runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "scene failed to load on {backend}: {events:?}"
    );
    Some(session)
}

fn read_f32s(session: &mut Session, output: &str) -> Vec<f32> {
    let h = session.output(Some(output)).expect("output handle");
    session
        .field(h)
        .expect("field data")
        .values()
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect()
}

fn read_words(session: &mut Session, output: &str) -> Vec<u32> {
    let h = session.output(Some(output)).expect("output handle");
    session.field(h).expect("field data").values().to_vec()
}

#[test]
fn esn_grad_node_single_multi_cotangent_and_second_order_on_all_three_backends() {
    let dir = scratch("three-backends");
    let scene_src = r#"
struct Loss { sum: Float; count: Int; }

kernel g.make_x@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.5 + float(element()) * 0.5; }
}

kernel g.make_grid@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let c = coord();
        return 0.25 + 0.1 * c.x + 0.05 * c.y;
    }
}

kernel g.cube@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    output result: Rows<Float>;
    compute {
        let v = sample(x);
        return v * v * v;
    }
}

kernel g.mix_loss@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    input grid: Grid<Float>;
    output result: Loss;
    compute over grid {
        let idx = element() % count(x);
        let xv = at(x, idx);
        let gv = sample(grid);
        let diff = xv * gv - 1.0;
        return Loss { sum: diff * diff, count: 1 };
    }
    merge(a, b) {
        return Loss { sum: a.sum + b.sum, count: a.count + b.count };
    }
}

kernel g.seed_cot@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 2.0 + float(element()); }
}

node x: g.make_x@1 { domain = 4; }
node grid: g.make_grid@1 { domain = vec2(4, 2); }
node unused: Rows<Float> { domain = 3; value = 9.0; }
node y: g.cube@1 { x <- x.result; }
node loss: g.mix_loss@1 {
    x <- x.result;
    grid <- grid.result;
}
node cot: g.seed_cot@1 { domain = 4; }

// Single-target `wrt` with `field = sum` and `weight = 0.5` over `Reduce<Struct>`.
node d_x_loss: grad {
    of <- loss.result;
    field = sum;
    weight = 0.5;
    wrt <- x.result;
}

// Multi-target with mixed shapes (`Rows<Float>` + `Grid<Float>` + disconnected `Rows<Float>`).
node d_multi: grad {
    of <- loss.result;
    dx <- x.result;
    dgrid <- grid.result;
    dunused <- unused.result;
}

// Explicit `cotangent <- ...;` chaining.
node dy_weighted: grad {
    of <- y.result;
    cotangent <- cot.result;
    wrt <- x.result;
}

// Chained 2nd-order derivative: d(x^3)/dx = 3x^2, d^2(x^3)/dx^2 = 6x!
node dy: grad {
    of <- y.result;
    wrt <- x.result;
}
node d2y: grad {
    of <- dy.result;
    wrt <- x.result;
}

output d_x_loss <- d_x_loss.result;
output dx <- d_multi.dx;
output dgrid <- d_multi.dgrid;
output dunused <- d_multi.dunused;
output dy_weighted <- dy_weighted.result;
output dy <- dy.result;
output d2y <- d2y.result;
"#;
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, scene_src).unwrap();

    // Run on CPU reference.
    let mut cpu = open_session(&scene_path, "cpu").expect("cpu backend");
    cpu.evaluate(&Context::default()).expect("cpu evaluate");

    let x_vals = [0.5f32, 1.0, 1.5, 2.0];
    let grid_vals: Vec<f32> = (0..2)
        .flat_map(|y| (0..4).map(move |x| 0.25 + 0.1 * x as f32 + 0.05 * y as f32))
        .collect();

    // Verify analytical gradients for `mix_loss`.
    let mut exp_dx = [0.0f32; 4];
    let mut exp_dgrid = [0.0f32; 8];
    for (i, &gv) in grid_vals.iter().enumerate() {
        let idx = i % 4;
        let xv = x_vals[idx];
        let diff = xv * gv - 1.0;
        exp_dx[idx] += 2.0 * diff * gv;
        exp_dgrid[i] = 2.0 * diff * xv;
    }

    let got_d_x_loss = read_f32s(&mut cpu, "d_x_loss");
    let got_dx = read_f32s(&mut cpu, "dx");
    let got_dgrid = read_f32s(&mut cpu, "dgrid");
    let got_dunused = read_f32s(&mut cpu, "dunused");
    let got_dy_weighted = read_f32s(&mut cpu, "dy_weighted");
    let got_dy = read_f32s(&mut cpu, "dy");
    let got_d2y = read_f32s(&mut cpu, "d2y");

    for i in 0..4 {
        assert!(
            (got_d_x_loss[i] - 0.5 * exp_dx[i]).abs() < 1e-4,
            "d_x_loss[{i}] mismatch: got {}, exp {}",
            got_d_x_loss[i],
            0.5 * exp_dx[i]
        );
        assert!(
            (got_dx[i] - exp_dx[i]).abs() < 1e-4,
            "dx[{i}] mismatch: got {}, exp {}",
            got_dx[i],
            exp_dx[i]
        );
        let c = 2.0 + i as f32;
        assert!(
            (got_dy_weighted[i] - c * 3.0 * x_vals[i] * x_vals[i]).abs() < 1e-4,
            "dy_weighted[{i}] mismatch"
        );
        assert!(
            (got_dy[i] - 3.0 * x_vals[i] * x_vals[i]).abs() < 1e-4,
            "dy[{i}] mismatch"
        );
        assert!(
            (got_d2y[i] - 6.0 * x_vals[i]).abs() < 1e-4,
            "2nd-order d2y[{i}] mismatch: got {}, exp {}",
            got_d2y[i],
            6.0 * x_vals[i]
        );
    }
    for i in 0..8 {
        assert!(
            (got_dgrid[i] - exp_dgrid[i]).abs() < 1e-4,
            "dgrid[{i}] mismatch"
        );
    }
    assert_eq!(got_dunused, vec![0.0, 0.0, 0.0]);

    // Verify `Session::cached` + `Session::element_names` resolve multi-port `grad` nodes.
    let d_multi_id = entelechy_graph::NodeId::from("d_multi");
    assert!(cpu.cached(&d_multi_id, "dx").is_some());
    assert!(cpu.cached(&d_multi_id, "dgrid").is_some());
    assert_eq!(cpu.element_names(&d_multi_id, "dx").unwrap(), vec![""]);

    // Verify JIT matches CPU bit-for-bit on EVERY output (including scatter & 2nd-order!).
    if let Some(mut jit) = open_session(&scene_path, "jit") {
        jit.evaluate(&Context::default()).expect("jit evaluate");
        for out in [
            "d_x_loss",
            "dx",
            "dgrid",
            "dunused",
            "dy_weighted",
            "dy",
            "d2y",
        ] {
            assert_eq!(
                read_words(&mut jit, out),
                read_words(&mut cpu, out),
                "JIT must match CPU bit-identically on output `{out}`"
            );
        }
    }

    // Verify Metal / wgpu GPU matches CPU within float rounding on EVERY output.
    if let Some(mut gpu) = open_session(&scene_path, "gpu") {
        gpu.evaluate(&Context::default()).expect("gpu evaluate");
        for out in [
            "d_x_loss",
            "dx",
            "dgrid",
            "dunused",
            "dy_weighted",
            "dy",
            "d2y",
        ] {
            let c = read_f32s(&mut cpu, out);
            let g = read_f32s(&mut gpu, out);
            assert_eq!(c.len(), g.len(), "GPU length mismatch on `{out}`");
            for (k, (&cv, &gv)) in c.iter().zip(&g).enumerate() {
                assert!(
                    (cv - gv).abs() < 1e-4,
                    "GPU mismatch on `{out}[{k}]`: cpu={cv}, gpu={gv}"
                );
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn esn_grad_node_hot_reload_and_subgraph_placement() {
    let dir = scratch("hot-reload-subgraph");
    let poly_src = r#"
kernel sub.poly@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    output result: Rows<Float>;
    compute {
        let v = sample(x);
        return v * v;
    }
}
"#;
    let child_src = r#"
use "poly.ent";
input x: Rows<Float>;

node y: sub.poly@1 { x <- x; }
node dy: grad {
    of <- y.result;
    wrt <- x;
}

output y <- y.result;
output dy <- dy.result;
"#;
    let root_src = r#"
kernel root.x@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 1.0 + float(element()); }
}

node x: root.x@1 { domain = 4; }
node child: graph "child.esn" { x <- x.result; }

output dy <- child.dy;
"#;
    std::fs::write(dir.join("poly.ent"), poly_src).unwrap();
    std::fs::write(dir.join("child.esn"), child_src).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, root_src).unwrap();

    let mut session = open_session(&scene_path, "cpu").expect("cpu backend");
    session.evaluate(&Context::default()).expect("frame 1");
    // d(x^2)/dx = 2x for x = [1, 2, 3, 4] -> [2, 4, 6, 8].
    assert_eq!(read_f32s(&mut session, "dy"), vec![2.0, 4.0, 6.0, 8.0]);

    // Live hot-swap `sub.poly@1` from `v * v` to `5.0 * v * v`: next frame must
    // automatically re-expand the `grad` node and emit `10x` = [10, 20, 30, 40]!
    let new_law = r#"
kernel sub.poly@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    output result: Rows<Float>;
    compute {
        let v = sample(x);
        return 5.0 * v * v;
    }
}
"#;
    session
        .publish_source(new_law, entelechy_kernel::Expect::Any)
        .expect("hot-reload sub.poly@1");
    session.evaluate(&Context::default()).expect("frame 2");
    assert_eq!(
        read_f32s(&mut session, "dy"),
        vec![10.0, 20.0, 30.0, 40.0],
        "hot-reloading an upstream Kernel must immediately recompile the `grad` node's VJP"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn esn_grad_node_real_neural_live_self_training_and_standalone_bundle() {
    let dir = scratch("neural-live-auto");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap();
    let neural_pkg = repo_root.join("packages/neural.entpkg");
    let neural_live_kernels = repo_root.join("examples/neural-live/kernels");

    let esn_path = |path: &Path| -> String {
        let text = path.to_string_lossy();
        text.strip_prefix(r"\\?\")
            .unwrap_or(&text)
            .replace('\\', "/")
    };

    // Uses the REAL 289-weight Fourier MLP `neural_live.loss@1` + `packages/neural.entpkg`
    // with ZERO hand-written backprop Kernels — just 4 lines of `.esn` `grad`!
    let scene_src = format!(
        r#"
use "{}";
use "{}/";

param lr: Float = 0.045;

node init_w: neural_live.init_weights@1 {{ domain = 289; }}
node adam0: neural.adam_init@1 {{ weights <- init_w.result; }}
node anchors: neural_live.init_anchors@1 {{ domain = 256; }}

node weights_prev: neural.adam_weights@1 {{
    state <~ adam.result from adam0.result;
}}

node loss_prev: neural_live.loss@1 {{
    anchors <- anchors.result;
    weights <- weights_prev.result;
}}

node grads: grad {{
    of <- loss_prev.result;
    wrt <- weights_prev.result;
}}

node adam: neural.adam_step@1 {{
    state <~ adam.result from adam0.result;
    grads <- grads.result;
    lr = lr;
    beta1 = 0.85;
    beta2 = 0.98;
    grad_clip = 4.0;
    scale = 256.0;
}}

node weights: neural.adam_weights@1 {{
    state <- adam.result;
}}

node loss: neural_live.loss@1 {{
    anchors <- anchors.result;
    weights <- weights.result;
}}

output loss <- loss.result;
output weights <- weights.result;
"#,
        esn_path(&neural_pkg),
        esn_path(&neural_live_kernels),
    );
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, &scene_src).unwrap();

    // 1. Run 30 live `<~` training frames on CPU.
    let mut cpu = open_session(&scene_path, "cpu").expect("cpu backend");
    let mut cpu_first = 0.0f32;
    let mut cpu_last = 0.0f32;
    for step in 0..30 {
        cpu.evaluate(&Context::default()).expect("cpu step");
        let loss_sum = read_f32s(&mut cpu, "loss")[0];
        if step == 0 {
            cpu_first = loss_sum;
        }
        cpu_last = loss_sum;
    }
    assert!(
        cpu_first > 15.0,
        "expected nontrivial initial neural-live loss after step 1, got {cpu_first}"
    );
    assert!(
        cpu_last < 3.5,
        "30 frames of `.esn` `grad` + `<~` Adam must train 289-weight MLP: first={cpu_first}, last={cpu_last}"
    );
    let cpu_weights_words = read_words(&mut cpu, "weights");

    // 2. Verify JIT produces BIT-IDENTICAL trained weights after 30 full frames!
    if let Some(mut jit) = open_session(&scene_path, "jit") {
        for _ in 0..30 {
            jit.evaluate(&Context::default()).expect("jit step");
        }
        assert_eq!(
            read_words(&mut jit, "weights"),
            cpu_weights_words,
            "JIT must match CPU bit-identically across 30 frames of `.esn` `grad` training"
        );
    }

    // 3. Verify Metal / wgpu GPU trains live on-device with zero hand-written backprop!
    if let Some(mut gpu) = open_session(&scene_path, "gpu") {
        let mut gpu_last = 0.0f32;
        for _ in 0..30 {
            gpu.evaluate(&Context::default()).expect("gpu step");
            gpu_last = read_f32s(&mut gpu, "loss")[0];
        }
        assert!(
            gpu_last < 3.5,
            "GPU `.esn` `grad` training must converge equally: gpu_last={gpu_last}, cpu_last={cpu_last}"
        );
    }

    // 4. Pack into a standalone `.bundle`, decode from raw bytes with ZERO source
    //    files, and verify the standalone bundle trains itself identically!
    let mut packer = open_session(&scene_path, "cpu").expect("packer session");
    let bundle = packer
        .bundle_with_fonts(|_, _, _| Err("no fonts".to_owned()))
        .expect("bundle scene containing `grad` node");
    let encoded = bundle.encode();
    let decoded = Bundle::decode(&encoded).expect("decode standalone bundle");
    let mut bundled =
        Session::open_bundle(decoded, "cpu", Limits::default(), Wait::blocking(), false)
            .expect("open standalone bundle")
            .session;
    for _ in 0..30 {
        bundled.evaluate(&Context::default()).expect("bundle step");
    }
    assert_eq!(
        read_words(&mut bundled, "weights"),
        cpu_weights_words,
        "standalone `.bundle` with pre-expanded `grad` VJP Kernels must train bit-identically"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
