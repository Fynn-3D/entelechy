use super::*;

#[test]
fn grad_computes_exact_param_field_and_pixel_gradients_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-grad-exact-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene_src = r#"
struct Loss { sum: Float; count: Int; }

param gain: Float = 2.0;
param tint: Vec3 = vec3(0.5, 1.0, 0.25);
param mode: Int = 1;

kernel grad_test.base@1 {
    requires { field.write; }
    output result: Image;
    compute {
        let c = coord();
        return vec4((c.x + 1.0) / 8.0, (c.y + 1.0) / 8.0, 0.25, 1.0);
    }
}

kernel grad_test.shade@1 {
    requires { field.read; field.write; time.read; }
    input base: Image;
    param gain: Float = 1.0;
    param tint: Vec3 = vec3(1.0, 1.0, 1.0);
    param bias: Float = 0.25;
    param mode: Int = 0;
    output result: Image;
    compute {
        let b = sample(base);
        let t = time();
        let r = b.x * gain * tint.x + bias + 0.1 * t;
        let g = b.y * gain * tint.y;
        let bl = b.z * gain * tint.z;
        return vec4(r, g, bl, 1.0);
    }
}

kernel grad_test.loss@1 {
    requires { field.read; field.write; }
    input img: Image;
    output result: Loss;
    compute over img {
        let p = sample(img);
        let err = p.x - 0.5;
        return Loss { sum: err * err, count: 1 };
    }
    merge(a, b) {
        return Loss { sum: a.sum + b.sum, count: a.count + b.count };
    }
}

node base: grad_test.base@1 { domain = vec2(8, 8); }
node shaded: grad_test.shade@1 {
    base <- base.result;
    gain = gain;
    tint = tint;
    mode = mode;
}
node loss: grad_test.loss@1 { img <- shaded.result; }

output loss <- loss.result;
output shaded <- shaded.result;
"#;
    let path = dir.join("scene.esn");
    std::fs::write(&path, scene_src).unwrap();
    let mut session = Session::open(&path, None, entelechy_session::DEFAULT_BUDGET_WORDS);
    session.sync();

    // 1. Fresh scene before any `evaluate`: omitted `wrt` differentiates all
    //    float graph params (`gain`, `tint`, skipping discrete `mode`), and
    //    omitted `field` automatically seeds `sum` (skipping discrete `count`).
    let g_loss = handle(&mut session, &json!({ "op": "grad", "output": "loss" }))
        .expect("grad on fresh scene");
    assert!(g_loss["params"].get("mode").is_none());
    let expected_loss_val: f64 = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x, y)))
        .map(|(x, _y)| {
            let bx = (x as f64 + 1.0) / 8.0;
            let r = bx * 2.0 * 0.5 + 0.25;
            (r - 0.5) * (r - 0.5)
        })
        .sum();
    let expected_dgain: f64 = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x, y)))
        .map(|(x, _y)| {
            let bx = (x as f64 + 1.0) / 8.0;
            let r = bx * 2.0 * 0.5 + 0.25;
            2.0 * (r - 0.5) * bx * 0.5
        })
        .sum();
    let expected_dtint_x: f64 = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x, y)))
        .map(|(x, _y)| {
            let bx = (x as f64 + 1.0) / 8.0;
            let r = bx * 2.0 * 0.5 + 0.25;
            2.0 * (r - 0.5) * bx * 2.0
        })
        .sum();
    assert!(
        (g_loss["value"].as_f64().unwrap() - expected_loss_val).abs() < 1e-4,
        "loss value mismatch: {g_loss}"
    );
    assert!(
        (g_loss["params"]["gain"].as_f64().unwrap() - expected_dgain).abs() < 1e-3,
        "dloss/dgain mismatch: {g_loss}"
    );
    let dtint = g_loss["params"]["tint"].as_array().unwrap();
    assert!((dtint[0].as_f64().unwrap() - expected_dtint_x).abs() < 1e-3);
    assert!(dtint[1].as_f64().unwrap().abs() < 1e-5);
    assert!(dtint[2].as_f64().unwrap().abs() < 1e-5);

    // 2. Single-pixel channel gradient (`at: [3, 5], field: "r", weight: 0.5`)
    //    including `node_param` and upstream Field gradient (`node:base`).
    let bx = 4.0 / 8.0; // (3 + 1) / 8
    let g_pix = handle(
        &mut session,
        &json!({
            "op": "grad",
            "output": "shaded",
            "at": [3, 5],
            "field": "r",
            "weight": 0.5,
            "wrt": ["gain", "tint", "node_param:shaded.bias", "node:base"],
            "from": 5 * 8 + 3,
            "count": 1
        }),
    )
    .expect("single pixel grad");
    let expected_val = 0.5 * (bx * 2.0 * 0.5 + 0.25);
    assert!(
        (g_pix["value"].as_f64().unwrap() - expected_val).abs() < 1e-5,
        "pixel value mismatch: {g_pix}"
    );
    assert!((g_pix["params"]["gain"].as_f64().unwrap() - 0.5 * bx * 0.5).abs() < 1e-5);
    assert!((g_pix["params"]["tint"][0].as_f64().unwrap() - 0.5 * bx * 2.0).abs() < 1e-5);
    assert!((g_pix["params"]["shaded.bias"].as_f64().unwrap() - 0.5).abs() < 1e-5);
    // Upstream `base` gradient at pixel (3, 5): d(0.5 * r) / d(base.x) = 0.5 * gain * tint.x = 0.5.
    let base_grad = &g_pix["fields"]["node:base.result"];
    assert_eq!(base_grad["from"], 5 * 8 + 3);
    let base_elem = base_grad["values"][0].as_array().unwrap();
    assert!((base_elem[0].as_f64().unwrap() - 0.5).abs() < 1e-5);
    assert!(base_elem[1].as_f64().unwrap().abs() < 1e-5);

    // 3. Evaluate at `time = 0.0`, then call `grad` at `time = 3.0`: must NOT
    //    reuse stale `time = 0.0` cached primals!
    handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();
    let st_before = handle(&mut session, &json!({ "op": "status" })).unwrap();
    let mem_before = st_before["memory"]["used"].as_u64().unwrap();
    let fields_before = st_before["memory"]["fields"].as_u64().unwrap();
    let g_t3 = handle(
        &mut session,
        &json!({
            "op": "grad",
            "output": "shaded",
            "at": [3, 5],
            "field": "r",
            "time": 3.0,
            "wrt": ["gain", "node:base"],
            "format": "words"
        }),
    )
    .expect("grad at time=3.0");
    let expected_r_t3 = bx * 2.0 * 0.5 + 0.25 + 0.3;
    assert!(
        (g_t3["value"].as_f64().unwrap() - expected_r_t3).abs() < 1e-5,
        "grad must reflect new context time: {g_t3}"
    );
    assert_eq!(g_t3["fields"]["node:base.result"]["format"], "words");
    assert!(g_t3["fields"]["node:base.result"]["data"].is_string());

    // Memory and handle count must not leak across repeated `grad` calls.
    let st_after = handle(&mut session, &json!({ "op": "status" })).unwrap();
    let mem_after = st_after["memory"]["used"].as_u64().unwrap();
    let fields_after = st_after["memory"]["fields"].as_u64().unwrap();
    assert_eq!(
        mem_before, mem_after,
        "grad must release every temporary and gradient Field handle"
    );
    assert_eq!(
        fields_before, fields_after,
        "grad must not leak Field handle count"
    );

    // 4. Hot-reload `grad_test.shade@1` via `publish` and immediately call
    //    `grad` without calling `evaluate`: VJP cache must recompile for the
    //    new generation!
    let new_shade = r#"
kernel grad_test.shade@1 {
    requires { field.read; field.write; time.read; }
    input base: Image;
    param gain: Float = 1.0;
    param tint: Vec3 = vec3(1.0, 1.0, 1.0);
    param bias: Float = 0.25;
    param mode: Int = 0;
    output result: Image;
    compute {
        let b = sample(base);
        let t = time();
        let r = 3.0 * b.x * gain * tint.x + bias + 0.1 * t;
        let g = b.y * gain * tint.y;
        let bl = b.z * gain * tint.z;
        return vec4(r, g, bl, 1.0);
    }
}
"#;
    handle(
        &mut session,
        &json!({ "op": "publish", "source": new_shade }),
    )
    .unwrap();
    let g_hot = handle(
        &mut session,
        &json!({
            "op": "grad",
            "output": "shaded",
            "at": [3, 5],
            "field": "r",
            "time": 0.0,
            "wrt": ["gain"]
        }),
    )
    .expect("grad after hot-reload");
    assert!(
        (g_hot["params"]["gain"].as_f64().unwrap() - 3.0 * bx * 0.5).abs() < 1e-5,
        "hot-reloaded kernel must produce updated derivative immediately: {g_hot}"
    );

    // 5. Crisp refusal diagnostics.
    assert!(
        handle(
            &mut session,
            &json!({ "op": "grad", "output": "loss", "field": "count" })
        )
        .unwrap_err()["message"]
            .as_str()
            .unwrap()
            .contains("discrete")
    );
    assert!(
        handle(
            &mut session,
            &json!({ "op": "grad", "output": "shaded", "at": [99, 0] })
        )
        .unwrap_err()["message"]
            .as_str()
            .unwrap()
            .contains("outside")
    );
    assert!(
        handle(
            &mut session,
            &json!({ "op": "grad", "output": "loss", "wrt": ["base"] })
        )
        .unwrap_err()["message"]
            .as_str()
            .unwrap()
            .contains("node:base")
    );
    assert!(
        handle(
            &mut session,
            &json!({ "op": "grad", "output": "loss", "wrt": [] })
        )
        .unwrap_err()["message"]
            .as_str()
            .unwrap()
            .contains("at least one")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn grad_drives_end_to_end_inverse_solving_loop_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-grad-inverse-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Inverse-rendering scene: optimize `(light_pos, intensity)` through the
    // Creation Protocol alone (`grad` -> `param`) so a rendered 8x8 spotlight
    // matches a hidden target spotlight `(0.72, 0.28), intensity = 0.85`,
    // while verifying committed `<~` state is never mutated by `grad`.
    let scene_src = r#"
param light_pos: Vec2 = vec2(0.20, 0.80);
param intensity: Float = 0.20;

kernel inv.init_tick@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.0; }
}

kernel inv.tick@1 {
    requires { field.read; field.write; }
    input prev: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(prev) + 1.0; }
}

kernel inv.render@1 {
    requires { field.write; }
    param light_pos: Vec2 = vec2(0.5, 0.5);
    param intensity: Float = 1.0;
    output result: Grid<Float>;
    compute {
        let uv = (coord() + vec2(0.5, 0.5)) / 8.0;
        let d = uv - light_pos;
        let d2 = d.x * d.x + d.y * d.y;
        return intensity * exp(-4.0 * d2);
    }
}

kernel inv.target@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let uv = (coord() + vec2(0.5, 0.5)) / 8.0;
        let d = uv - vec2(0.72, 0.28);
        let d2 = d.x * d.x + d.y * d.y;
        return 0.85 * exp(-4.0 * d2);
    }
}

kernel inv.mse@1 {
    requires { field.read; field.write; }
    input pred: Grid<Float>;
    input target: Grid<Float>;
    output result: Float;
    compute over pred {
        let diff = sample(pred) - sample(target);
        return diff * diff / 64.0;
    }
    merge(a, b) { return a + b; }
}

node tick_init: inv.init_tick@1 { domain = 1; }
node ticks: inv.tick@1 { prev <~ ticks.result from tick_init.result; }
node rendered: inv.render@1 {
    domain = vec2(8, 8);
    light_pos = light_pos;
    intensity = intensity;
}
node target: inv.target@1 { domain = vec2(8, 8); }
node loss: inv.mse@1 {
    pred <- rendered.result;
    target <- target.result;
}

output loss <- loss.result;
output ticks <- ticks.result;
"#;
    let path = dir.join("scene.esn");
    std::fs::write(&path, scene_src).unwrap();
    let mut session = Session::open(&path, None, entelechy_session::DEFAULT_BUDGET_WORDS);
    session.sync();

    // Commit 1 frame so `ticks` holds committed state `1.0`.
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let tick_before = handle(
        &mut session,
        &json!({ "op": "read", "output": "ticks", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert_eq!(tick_before, 1.0);

    // Pure client-side Adam loop driven ONLY by `{ "op": "grad" }` and `{ "op": "param" }`.
    let mut lp = [0.20f64, 0.80f64];
    let mut intensity = 0.20f64;
    let mut m = [0.0f64; 3];
    let mut v = [0.0f64; 3];
    let lr = 0.05f64;
    let b1 = 0.9f64;
    let b2 = 0.999f64;
    let eps = 1e-8f64;

    let mut initial_loss = None;
    let mut final_loss = f64::INFINITY;

    for step in 1..=90 {
        let reply =
            handle(&mut session, &json!({ "op": "grad", "output": "loss" })).expect("grad step");
        let loss_val = reply["value"].as_f64().unwrap();
        if initial_loss.is_none() {
            initial_loss = Some(loss_val);
        }
        final_loss = loss_val;

        let g_lp = reply["params"]["light_pos"].as_array().unwrap();
        let g_int = reply["params"]["intensity"].as_f64().unwrap();
        let g = [g_lp[0].as_f64().unwrap(), g_lp[1].as_f64().unwrap(), g_int];
        let mut theta = [lp[0], lp[1], intensity];

        let b1_t = 1.0 - b1.powi(step);
        let b2_t = 1.0 - b2.powi(step);
        for i in 0..3 {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let m_hat = m[i] / b1_t;
            let v_hat = v[i] / b2_t;
            theta[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        lp = [theta[0], theta[1]];
        intensity = theta[2];

        handle(
            &mut session,
            &json!({
                "op": "param",
                "values": {
                    "light_pos": [lp[0], lp[1]],
                    "intensity": intensity
                }
            }),
        )
        .expect("param update");
    }

    let start = initial_loss.unwrap();
    assert!(start > 0.05, "expected nontrivial initial MSE, got {start}");
    assert!(
        final_loss < start * 1e-3,
        "protocol grad inverse-solving must drop MSE by >99.9%: start={start}, final={final_loss}, lp={lp:?}, intensity={intensity}"
    );
    assert!(
        (lp[0] - 0.72).abs() < 0.01 && (lp[1] - 0.28).abs() < 0.01,
        "recovered light_pos must match (0.72, 0.28), got {lp:?}"
    );
    assert!(
        (intensity - 0.85).abs() < 0.01,
        "recovered intensity must match 0.85, got {intensity}"
    );

    // Committed `<~` state must be untouched after 60 `grad` calls!
    let tick_after = handle(
        &mut session,
        &json!({ "op": "read", "output": "ticks", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert_eq!(
        tick_after, 1.0,
        "`grad` must never mutate committed `<~` state"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn proof_carrying_economy_equivalence_and_egraph_hotswap_over_protocol() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-prove-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
struct Ledger { alice: Float; bob: Float; }

kernel econ.init@1 {
    requires { field.write; }
    output out: Rows<Ledger>;
    compute {
        return Ledger { alice: 100.0 + float(element()), bob: 50.0 };
    }
}

kernel econ.transfer@1 {
    requires { field.read; field.write; }
    input ledger: Rows<Ledger>;
    param amt: Float = 10.0;
    output next: Rows<Ledger>;
    compute {
        let l = sample(ledger);
        return Ledger { alice: l.alice - amt, bob: l.bob + amt };
    }
}

kernel opt.heavy@1 {
    requires { field.write; }
    param k: Float = 2.5;
    param b: Float = 1.5;
    output out: Rows<Float>;
    compute {
        let x = 0.25 + float(element()) * 0.15;
        let trig = sin(x) * sin(x) + cos(x) * cos(x);
        let prod = k * x + k * b;
        return trig + prod + (x / 4.0);
    }
}

node init: econ.init@1 { domain = 8; }
node xfer: econ.transfer@1 { ledger <- init.out; }
node heavy: opt.heavy@1 { domain = 8; }

output ledger <- xfer.next;
output heavy_out <- heavy.out;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
    let mut session = Session::open_with(&scene_path, None, runtime);
    session.sync();

    // 1. Prove exact currency conservation on `econ.transfer@1`.
    let cert = handle(
        &mut session,
        &json!({
            "op": "prove",
            "action": "kernel",
            "kernel": "econ.transfer@1",
            "invariants": ["next.alice + next.bob == ledger.alice + ledger.bob"]
        }),
    )
    .unwrap();
    assert_eq!(cert["no_div_zero"]["status"], "proved");
    assert_eq!(cert["finite_output"]["status"], "proved");
    assert_eq!(
        cert["invariants"][0]["verdict"]["status"], "proved",
        "clean ledger must prove conservation: {cert}"
    );

    // 2. Catch money-duplication exploit via `action: "equivalent"` BEFORE publishing!
    let exploit_check = handle(
        &mut session,
        &json!({
            "op": "prove",
            "action": "equivalent",
            "kernel": "econ.transfer@1",
            "source": r#"
kernel econ.transfer@1 {
    struct Ledger { alice: Float; bob: Float; }
    requires { field.read; field.write; }
    input ledger: Rows<Ledger>;
    param amt: Float = 10.0;
    output next: Rows<Ledger>;
    compute {
        let l = sample(ledger);
        return Ledger { alice: l.alice - amt, bob: l.bob + amt + 1.0 };
    }
}
"#
        }),
    )
    .unwrap();
    assert_eq!(
        exploit_check["equivalence"]["verdict"]["status"], "disproved",
        "exploit candidate must be disproved with counterexample: {exploit_check}"
    );

    // 3. Prove mathematical equivalence of a simplified refactor of `opt.heavy@1`.
    let refac_check = handle(
        &mut session,
        &json!({
            "op": "prove",
            "action": "equivalent",
            "kernel": "opt.heavy@1",
            "source": r#"
kernel opt.heavy@1 {
    requires { field.write; }
    param k: Float = 2.5;
    param b: Float = 1.5;
    output out: Rows<Float>;
    compute {
        let x = 0.25 + float(element()) * 0.15;
        return 1.0 + k * (x + b) + x * 0.25;
    }
}
"#
        }),
    )
    .unwrap();
    assert_eq!(
        refac_check["equivalence"]["verdict"]["status"], "proved",
        "refactored heavy kernel must prove equivalent: {refac_check}"
    );

    // 4. Evaluate before E-Graph optimization, run `action: "optimize"` with `apply: true`,
    //    and verify instruction reduction + live hot-swap + identical numerical output!
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let before_vals: Vec<f64> = handle(
        &mut session,
        &json!({ "op": "read", "output": "heavy_out", "from": 0, "count": 8 }),
    )
    .unwrap()["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();

    let opt = handle(
        &mut session,
        &json!({
            "op": "prove",
            "action": "optimize",
            "kernel": "opt.heavy@1",
            "mode": "algebraic",
            "apply": true
        }),
    )
    .unwrap();
    assert_eq!(opt["applied"], true, "{opt}");
    assert_eq!(opt["changed"], true, "{opt}");
    assert!(
        opt["instructions_after"].as_u64().unwrap() < opt["instructions_before"].as_u64().unwrap(),
        "E-Graph optimization must strictly reduce instructions: {opt}"
    );
    assert!(
        opt["generation_after"].as_u64().unwrap() > opt["generation_before"].as_u64().unwrap(),
        "apply: true must atomically advance Kernel generation: {opt}"
    );
    assert_eq!(opt["equivalence"]["verdict"]["status"], "proved");

    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let after_vals: Vec<f64> = handle(
        &mut session,
        &json!({ "op": "read", "output": "heavy_out", "from": 0, "count": 8 }),
    )
    .unwrap()["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    for (i, (a, b)) in before_vals.iter().zip(&after_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "lane {i} diverged after live E-Graph hot-swap: before={a}, after={b}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// All Three Peaks working in concert:
/// - Peak 3 (`op: "solve"`): declarative bidirectional constraints + automatic
///   causal DAG reversal,
/// - Peak 1 (`Session::grad`): exact reverse-mode AD Jacobian for live `output(...)`,
/// - Peak 2 (`op: "universe"`): zero-copy parallel universe branches solving
///   different targets simultaneously without clobbering each other!
#[test]
fn peak3_bidirectional_causal_dag_and_three_peak_ad_multiverse_synergy() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-solve-3peaks-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
param k1: Float = 2.0;
param k2: Float = 8.0;

kernel phys.energy@1 {
    requires { field.write; }
    param a: Float = 2.0;
    param b: Float = 8.0;
    output e: Rows<Float>;
    compute {
        return a * a + 3.0 * b;
    }
}

node e: phys.energy@1 {
    domain = 1;
    a = k1;
    b = k2;
}

output energy <- e.e;
"#,
    )
    .unwrap();

    let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
    let mut session = Session::open_with(&scene_path, None, runtime);
    session.sync();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

    // Part A: Bidirectional 3-gear train — causal DAG reverses automatically based on pins!
    let fwd = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": ["r1 * w1 + r2 * w2 == 0", "r2 * w2 + r3 * w3 == 0"],
            "pins": { "r1": 2.0, "r2": 4.0, "r3": 1.0, "w1": 10.0 }
        }),
    )
    .unwrap();
    assert_eq!(fwd["status"], "solved", "{fwd}");
    assert!((fwd["values"]["w3"].as_f64().unwrap() - 20.0).abs() < 1e-9);
    assert_eq!(fwd["causal_plan"][0]["kind"], "closed_form");
    assert_eq!(fwd["causal_plan"][0]["solved_vars"], json!(["w2"]));
    assert_eq!(fwd["causal_plan"][1]["solved_vars"], json!(["w3"]));

    let rev = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": ["r1 * w1 + r2 * w2 == 0", "r2 * w2 + r3 * w3 == 0"],
            "pins": { "r1": 2.0, "r2": 4.0, "r3": 1.0, "w3": 20.0 }
        }),
    )
    .unwrap();
    assert_eq!(rev["status"], "solved", "{rev}");
    assert!((rev["values"]["w1"].as_f64().unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(rev["causal_plan"][0]["solved_vars"], json!(["w2"]));
    assert_eq!(rev["causal_plan"][1]["solved_vars"], json!(["w1"]));

    // Part B: Peak 1 (AD `grad`) × Peak 2 (`universe`) × Peak 3 (`solve`)!
    // Fork two parallel universes solving different target energies under `k1 + k2 == 10`!
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "root" }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "fork", "name": "low_energy", "checkout": true }),
    )
    .unwrap();
    let low = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": ["k1 + k2 == 10.0", "output(energy) == 34.0", "k1 >= 0.0"],
            "apply": true,
            "tolerance": 1e-5
        }),
    )
    .unwrap();
    assert_eq!(low["status"], "solved", "{low}");
    assert_eq!(low["used_adjoint"], true, "must use Peak 1 AD grad: {low}");
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let e_low = handle(
        &mut session,
        &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!(
        (e_low - 34.0).abs() < 1e-4,
        "low_energy == 34.0, got {e_low}"
    );
    let k1_low = low["values"]["k1"].as_f64().unwrap();
    let k2_low = low["values"]["k2"].as_f64().unwrap();
    assert!((k1_low + k2_low - 10.0).abs() < 1e-4);
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "solved_low" }),
    )
    .unwrap();

    // Fork `high_energy` from `main` and solve for `energy == 42.0`!
    handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "high_energy", "from": "main", "checkout": true }),
        )
        .unwrap();
    let high = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": ["k1 + k2 == 10.0", "output(energy) == 42.0", "k1 >= 0.0"],
            "apply": true,
            "tolerance": 1e-5
        }),
    )
    .unwrap();
    assert_eq!(high["status"], "solved", "{high}");
    assert_eq!(
        high["used_adjoint"], true,
        "must use Peak 1 AD grad: {high}"
    );
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let e_high = handle(
        &mut session,
        &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!(
        (e_high - 42.0).abs() < 1e-4,
        "high_energy == 42.0, got {e_high}"
    );
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "solved_high" }),
    )
    .unwrap();

    // Diff the two solved parallel universes, then merge `high_energy` into `main`!
    let diff = handle(
        &mut session,
        &json!({ "op": "universe", "action": "diff", "from": "low_energy", "to": "high_energy" }),
    )
    .unwrap();
    assert!(
        diff["params"]["changed"].as_array().unwrap().len() >= 2,
        "both k1 and k2 differ between solved universes: {diff}"
    );
    handle(
            &mut session,
            &json!({ "op": "universe", "action": "merge", "from": "high_energy", "into": "main", "checkout": true }),
        )
        .unwrap();
    handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let e_main = handle(
        &mut session,
        &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
    )
    .unwrap()["values"][0]
        .as_f64()
        .unwrap();
    assert!(
        (e_main - 42.0).abs() < 1e-4,
        "merged main energy == 42.0, got {e_main}"
    );

    // Verify MCP tool auto-derivation includes BOTH `prove` and `solve`!
    let mcp_tools = crate::mcp::protocol_tools();
    let prove_tool = mcp_tools
        .iter()
        .find(|t| t.name == "prove")
        .expect("MCP protocol_tools must expose `prove`");
    assert!(prove_tool.input_schema["properties"]["kernel"].is_object());
    assert!(prove_tool.input_schema["properties"]["invariants"].is_object());
    let solve_tool = mcp_tools
        .iter()
        .find(|t| t.name == "solve")
        .expect("MCP protocol_tools must expose `solve`");
    assert!(solve_tool.input_schema["properties"]["constraints"].is_object());
    assert!(solve_tool.input_schema["properties"]["pins"].is_object());

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn bptt_60_step_physics_jump_inverse_solve_and_grad_over_protocol() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-bptt-jump-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"
param launch_vx: Float = 4.0;
param launch_vy: Float = 5.0;
param drag: Float = 0.04;

struct Body {
    x: Float;
    y: Float;
    vx: Float;
    vy: Float;
}

kernel jump.init@1 {
    requires { field.write; }
    param vx: Float = 4.0;
    param vy: Float = 5.0;
    output state: Rows<Body>;
    compute {
        return Body { x: 0.0, y: 0.0, vx: vx, vy: vy };
    }
}

kernel jump.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Body>;
    param drag: Float = 0.04;
    output state: Rows<Body>;
    compute {
        let b = sample(prev);
        let speed = sqrt(b.vx * b.vx + b.vy * b.vy + 0.01);
        let ax = -drag * speed * b.vx;
        let ay = -9.81 - drag * speed * b.vy;
        let dt = 1.0 / 60.0;
        let nvx = b.vx + ax * dt;
        let nvy = b.vy + ay * dt;
        return Body {
            x: b.x + nvx * dt,
            y: b.y + nvy * dt,
            vx: nvx,
            vy: nvy,
        };
    }
}

node jump0: jump.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node body: jump.step@1 {
    prev <~ body.state from jump0.state;
    drag = drag;
}

output pos <- body.state;
"#,
    )
    .unwrap();

    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();
    assert!(session.graph().is_some());

    // 1. Direct 60-step checkpointed BPTT via `op: "grad"` without mutating session state.
    let grad_ans = handle(
        &mut session,
        &json!({
            "op": "grad",
            "output": "pos",
            "field": "x",
            "steps": 60,
            "dt": 1.0 / 60.0,
            "checkpoint_every": 8,
            "from_initial": true,
            "wrt": ["launch_vx", "launch_vy", "drag"]
        }),
    )
    .expect("bptt grad");
    assert_eq!(grad_ans["steps"], 60);
    assert_eq!(grad_ans["checkpoints"], 8);
    assert_eq!(grad_ans["recomputations"], 56);
    let dvx = grad_ans["params"]["launch_vx"].as_f64().unwrap();
    let ddrag = grad_ans["params"]["drag"].as_f64().unwrap();
    assert!(
        dvx > 0.5,
        "d(x_60)/d(launch_vx) must be positive, got {dvx}"
    );
    assert!(
        ddrag < -0.5,
        "d(x_60)/d(drag) must be negative, got {ddrag}"
    );
    let status_after_grad = handle(&mut session, &json!({ "op": "status" })).unwrap();
    assert_eq!(
        status_after_grad["frame"], 0,
        "BPTT grad must not mutate live frame counter"
    );

    // 2. Inverse trajectory control via `op: "solve"` coupled with 60-step BPTT:
    //    automatically discover `(launch_vx, launch_vy)` so the robot lands
    //    precisely on `(7.5, 2.0)` after 60 nonlinear-drag physics frames!
    let solve_ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": [
                "output(pos.x) == 7.5",
                "output(pos.y) == 2.0"
            ],
            "free": ["launch_vx", "launch_vy"],
            "steps": 60,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "apply": true,
            "tolerance": 1e-4
        }),
    )
    .expect("bptt trajectory solve");
    assert_eq!(solve_ans["status"], "solved", "{solve_ans}");
    assert_eq!(solve_ans["used_adjoint"], true);

    // 3. Roll out 60 real forward frames on the live session and prove the
    //    body actually lands dead-center on `(7.5, 2.0)`!
    for t in 0..60 {
        handle(
            &mut session,
            &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
        )
        .expect("forward step");
    }
    let landed = handle(
        &mut session,
        &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
    )
    .expect("read landed body");
    let body = &landed["values"][0];
    let x = body[0]
        .as_f64()
        .unwrap_or_else(|| panic!("unexpected read payload: {landed}"));
    let y = body[1]
        .as_f64()
        .unwrap_or_else(|| panic!("unexpected read payload: {landed}"));
    assert!(
        (x - 7.5).abs() < 1e-3 && (y - 2.0).abs() < 1e-3,
        "60-frame forward rollout must hit platform (7.5, 2.0), got ({x}, {y})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bptt_60_step_double_bounce_bank_shot_solve_with_physics_package_and_stop_grad() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let packages_dir = repo_root.join("packages");
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-bptt-bank-shot-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
            dir.join("scene.esn"),
            r#"
use "physics.entpkg";

param launch_vx: Float = 7.5;
param launch_vy: Float = 2.0;
param restitution: Float = 0.85;

kernel bank.init@1 {
    requires { field.write; }
    param vx: Float = 7.5;
    param vy: Float = 2.0;
    output state: Rows<Kinematic2D>;
    compute {
        return Kinematic2D {
            position: vec2(0.0, 2.0),
            velocity: vec2(vx, vy),
        };
    }
}

kernel bank.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Kinematic2D>;
    param restitution: Float = 0.85;
    output state: Rows<Kinematic2D>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let r = 0.2;
        let speed = sqrt(dot(s.velocity, s.velocity) + 0.01);
        let accel = vec2(-0.02 * speed * s.velocity.x, -9.81 - 0.02 * speed * s.velocity.y);
        let tw = toi_plane2(s.position, s.velocity, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, dt);
        let tf = toi_plane2(s.position, s.velocity, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, dt);
        let hit_wall = tw >= 0.0 && (tf < 0.0 || tw <= tf);
        let hit_floor = tf >= 0.0 && !hit_wall;
        if hit_wall {
            return step_plane_toi2(s, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, restitution, 0.0, dt);
        }
        if hit_floor {
            return step_plane_toi2(s, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, restitution, 0.0, dt);
        }
        return advance_kinematic2(s, accel, dt);
    }
}

kernel bank.unpack@1 {
    requires { field.read; field.write; }
    input state: Rows<Kinematic2D>;
    output pos: Rows<Vec2>;
    compute {
        let s = sample(state);
        // Combine active position with a zero-weight `stop_grad` probe to
        // prove `stop_grad` works cleanly end-to-end inside protocol scenes.
        let frozen_v = stop_grad(s.velocity);
        return s.position + frozen_v * 0.0;
    }
}

node start: bank.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node ball: bank.step@1 {
    prev <~ ball.state from start.state;
    restitution = restitution;
}

node probe: bank.unpack@1 {
    state <- ball.state;
}

output pos <- probe.pos;
"#,
        )
        .unwrap();

    let options = entelechy_session::SessionOptions {
        scene: Some(dir.join("scene.esn")),
        packages: vec![packages_dir],
        ..entelechy_session::SessionOptions::default()
    };
    let mut session = options.open("jit").expect("open bank shot session on jit");
    session.sync();
    assert!(
        session.graph().is_some(),
        "bank shot scene must sync cleanly"
    );

    // 1. Verify exact negative Saltation derivative d(x_60)/d(launch_vx) < 0
    //    after rebounding off the right wall x = 4.0!
    let grad_ans = handle(
        &mut session,
        &json!({
            "op": "grad",
            "output": "pos",
            "field": "x",
            "steps": 60,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "wrt": ["launch_vx", "launch_vy"]
        }),
    )
    .expect("double-bounce Saltation grad");
    let dx_dvx = grad_ans["params"]["launch_vx"].as_f64().unwrap();
    assert!(
        dx_dvx < -0.2,
        "after banking off right wall x=4.0, faster launch_vx must land further LEFT (d x_60 / d launch_vx < 0), got {dx_dvx}"
    );

    // 2. Inverse double-bounce trick-shot solve: discover `(launch_vx, launch_vy)`
    //    so the ball banks off the right wall x = 4.0 AND bounces off the floor y = 0.0
    //    to sink dead-center into the left pocket `(-0.5, 1.4)` at frame 60!
    let solve_ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": [
                "output(pos.x) == -0.5",
                "output(pos.y) == 1.4"
            ],
            "free": ["launch_vx", "launch_vy"],
            "steps": 60,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "apply": true,
            "tolerance": 1e-4
        }),
    )
    .expect("double-bounce trick-shot solve");
    assert_eq!(solve_ans["status"], "solved", "{solve_ans}");
    assert_eq!(solve_ans["used_adjoint"], true);

    // 3. Roll out 60 real forward frames and confirm BOTH bounces occurred
    //    AND the ball landed dead-center in `(-0.5, 1.4)`!
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut final_xy = (0.0f64, 0.0f64);
    for t in 0..60 {
        handle(
            &mut session,
            &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
        )
        .expect("forward frame");
        let read = handle(
            &mut session,
            &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
        )
        .expect("read pos");
        let xy = &read["values"][0];
        let x = xy[0].as_f64().unwrap();
        let y = xy[1].as_f64().unwrap();
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        final_xy = (x, y);
    }
    assert!(
        max_x >= 3.5 && min_y <= 0.45,
        "solved trick shot must bounce off BOTH right wall and floor (max_x={max_x}, min_y={min_y})"
    );
    assert!(
        (final_xy.0 - (-0.5)).abs() < 1e-3 && (final_xy.1 - 1.4).abs() < 1e-3,
        "60-frame double-bounce forward rollout must land in (-0.5, 1.4), got {final_xy:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multiverse_solve_escapes_wrong_topology_trap_in_60_frame_double_bounce_bptt() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let packages_dir = repo_root.join("packages");
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-mv-escape-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Start with `launch_vx = 1.5, launch_vy = 1.0`: the ball never reaches
    // the right bounce wall x = 4.0 in 60 frames, so local gradient pushes
    // launch_vx DOWN toward 0.0 (trapped infeasible against launch_vx >= 0).
    std::fs::write(
        dir.join("scene.esn"),
        r#"
use "physics.entpkg";

param launch_vx: Float = 1.5;
param launch_vy: Float = 1.0;

kernel trap.init@1 {
    requires { field.write; }
    param vx: Float = 1.5;
    param vy: Float = 1.0;
    output state: Rows<Kinematic2D>;
    compute {
        return Kinematic2D {
            position: vec2(0.0, 2.0),
            velocity: vec2(vx, vy),
        };
    }
}

kernel trap.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Kinematic2D>;
    output state: Rows<Kinematic2D>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let r = 0.2;
        let speed = sqrt(dot(s.velocity, s.velocity) + 0.01);
        let accel = vec2(-0.02 * speed * s.velocity.x, -9.81 - 0.02 * speed * s.velocity.y);
        let tw = toi_plane2(s.position, s.velocity, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, dt);
        let tf = toi_plane2(s.position, s.velocity, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, dt);
        let hit_wall = tw >= 0.0 && (tf < 0.0 || tw <= tf);
        let hit_floor = tf >= 0.0 && !hit_wall;
        if hit_wall {
            return step_plane_toi2(s, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, 0.85, 0.0, dt);
        }
        if hit_floor {
            return step_plane_toi2(s, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, 0.85, 0.0, dt);
        }
        return advance_kinematic2(s, accel, dt);
    }
}

kernel trap.pos@1 {
    requires { field.read; field.write; }
    input state: Rows<Kinematic2D>;
    output pos: Rows<Vec2>;
    compute {
        return sample(state).position;
    }
}

node start: trap.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node ball: trap.step@1 {
    prev <~ ball.state from start.state;
}

node probe: trap.pos@1 {
    state <- ball.state;
}

output pos <- probe.pos;
"#,
    )
    .unwrap();

    let options = entelechy_session::SessionOptions {
        scene: Some(dir.join("scene.esn")),
        packages: vec![packages_dir],
        ..entelechy_session::SessionOptions::default()
    };
    let mut session = options.open("jit").expect("open trap scene on jit");
    session.sync();
    assert!(session.graph().is_some());

    // 1. Confirm single-start local BPTT solve gets TRAPPED in the non-bouncing
    //    topology when shooting rightward (`launch_vx >= 0`) under a low
    //    launch ceiling (`launch_vy <= 2.5`) toward a leftward pocket!
    let local_ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": [
                "output(pos.x) == -0.5",
                "output(pos.y) == 1.4"
            ],
            "free": ["launch_vx", "launch_vy"],
            "bounds": { "launch_vx": [0.0, 12.0], "launch_vy": [-4.0, 2.5] },
            "steps": 60,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "tolerance": 1e-4
        }),
    )
    .expect("local solve attempt");
    assert_ne!(
        local_ans["status"], "solved",
        "single-start local solve should be trapped in non-bouncing basin: {local_ans}"
    );

    // 2. Now unleash ONE Multiverse x Adjoint hybrid solve call: screens 16
    //    deterministic Halton universes, refines 5 diverse survivors via 60-step
    //    BPTT, discovers the right-wall + floor double-bounce bank shot, keeps
    //    distinct CoW branches, and atomically merges the winner into `main`!
    let mv_ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": [
                "output(pos.x) == -0.5",
                "output(pos.y) == 1.4"
            ],
            "free": ["launch_vx", "launch_vy"],
            "bounds": { "launch_vx": [0.0, 12.0], "launch_vy": [-4.0, 2.5] },
            "minimize": "launch_vx * launch_vx + launch_vy * launch_vy",
            "universes": 16,
            "refine": 5,
            "steps": 60,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "keep_branches": true,
            "apply": true,
            "tolerance": 1e-4
        }),
    )
    .expect("multiverse hybrid solve");
    assert_eq!(mv_ans["status"], "solved", "{mv_ans}");
    assert_eq!(mv_ans["used_adjoint"], true);
    assert_eq!(mv_ans["multiverse"]["screened"], 16);
    assert_eq!(mv_ans["multiverse"]["refined"], 5);
    assert_eq!(mv_ans["multiverse"]["merged_into"], "main");
    assert!(
        mv_ans["multiverse"]["distinct_solutions"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(mv_ans["objective"].as_f64().unwrap().is_finite());

    // 3. Verify Multiverse DAG recorded real CoW branches and merge provenance.
    let tree = handle(&mut session, &json!({ "op": "universe", "action": "tree" }))
        .expect("universe tree");
    assert_eq!(tree["head_branch"], "main");
    let branches = tree["branches"].as_object().unwrap();
    assert!(
        branches.keys().any(|k| k.starts_with("solve/1/")),
        "keep_branches must materialize solve branches in multiverse: {tree}"
    );

    // 4. Roll out 60 real forward frames on live `main` and prove the ball
    //    actually banked off BOTH the right wall AND the floor into (-0.5, 1.4)!
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut final_xy = (0.0f64, 0.0f64);
    for t in 0..60 {
        handle(
            &mut session,
            &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
        )
        .expect("forward frame");
        let read = handle(
            &mut session,
            &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
        )
        .expect("read pos");
        let xy = &read["values"][0];
        let x = xy[0].as_f64().unwrap();
        let y = xy[1].as_f64().unwrap();
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        final_xy = (x, y);
    }
    assert!(
        max_x >= 3.5 && min_y <= 0.45,
        "escaped solution must hit both wall and floor (max_x={max_x}, min_y={min_y})"
    );
    assert!(
        (final_xy.0 - (-0.5)).abs() < 1e-3 && (final_xy.1 - 1.4).abs() < 1e-3,
        "60-frame rollout must land in (-0.5, 1.4), got {final_xy:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multiverse_solve_discovers_multiple_distinct_basins_and_minimizes_output_objective() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-mv-basins-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Two exact feasible basins for `output(out.x) == 0 && a + b == 2.5`:
    //   Basin 1: a = -1.5, b = 4.0  -> cost = (-1.5)^2 + 0.5*4.0^2 = 10.25
    //   Basin 2: a =  3.0, b = -0.5 -> cost = 3.0^2 + 0.5*(-0.5)^2 = 9.125 (global min!)
    // Initial guess `(a = -2.5, b = 5.0)` sits squarely inside Basin 1!
    std::fs::write(
        dir.join("scene.esn"),
        r#"
param a: Float = -2.5;
param b: Float = 5.0;

kernel bimodal.eval@1 {
    requires { field.write; }
    param a: Float = -2.5;
    param b: Float = 5.0;
    output out: Rows<Vec2>;
    compute {
        let residual = (a - 3.0) * (a + 1.5);
        let cost = a * a + 0.5 * b * b;
        return vec2(residual, cost);
    }
}

node eval: bimodal.eval@1 {
    a = a;
    b = b;
    domain = 1;
}

output out <- eval.out;
"#,
    )
    .unwrap();

    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    let ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": [
                "output(out.x) == 0.0",
                "a + b == 2.5"
            ],
            "free": ["a", "b"],
            "bounds": { "a": [-4.0, 5.0], "b": [-4.0, 6.0] },
            "minimize": "output(out.y)",
            "universes": 12,
            "refine": 6,
            "keep_branches": true,
            "apply": false,
            "tolerance": 1e-4
        }),
    )
    .expect("bimodal multiverse solve");

    assert_eq!(ans["status"], "solved", "{ans}");
    assert_eq!(ans["used_adjoint"], true);
    assert!(
        ans["multiverse"]["distinct_solutions"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "must discover BOTH feasible basins: {ans}"
    );
    let solved_a = ans["values"]["a"].as_f64().unwrap();
    let solved_b = ans["values"]["b"].as_f64().unwrap();
    let obj = ans["objective"].as_f64().unwrap();
    assert!(
        (solved_a - 3.0).abs() < 1e-3
            && (solved_b - (-0.5)).abs() < 1e-3
            && (obj - 9.125).abs() < 1e-2,
        "minimize `output(out.y)` must pick global min Basin 2 (3.0, -0.5, obj=9.125), got a={solved_a}, b={solved_b}, obj={obj}"
    );
    // Because `apply: false`, live session params must stay completely untouched!
    assert_eq!(ans["applied_params"].as_array().unwrap().len(), 0);
    let live_a = session.params().get("a");
    assert!(
        live_a.is_none(),
        "apply=false must not mutate live parameter overrides, got {live_a:?}"
    );

    // Both distinct basins must exist as inspectable CoW branches in the Multiverse DAG!
    let tree = handle(&mut session, &json!({ "op": "universe", "action": "tree" })).unwrap();
    let solve_branches: Vec<&String> = tree["branches"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| k.starts_with("solve/1/"))
        .collect();
    assert!(
        solve_branches.len() >= 2,
        "expected >= 2 distinct basin branches in multiverse tree, got {solve_branches:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multiverse_solve_races_parallel_law_branches_and_atomically_merges_winning_law() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-mv-laws-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"
param launch_vx: Float = 2.0;

kernel race.init@1 {
    requires { field.write; }
    param vx: Float = 2.0;
    output state: Rows<Vec2>;
    compute {
        return vec2(0.0, vx);
    }
}

kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.90;
        return vec2(s.x + nv * dt, nv);
    }
}

node start: race.init@1 {
    vx = launch_vx;
    domain = 1;
}

node body: race.step@1 {
    prev <~ body.state from start.state;
}

output state <- body.state;
"#,
    )
    .unwrap();

    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Commit baseline on `main`, then fork TWO parallel law universes with
    // DIFFERENT `.ent` Kernels (different semantic `IrHash`es)!
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "baseline" }),
    )
    .unwrap();

    // Branch 1: `law_damped` — heavy drag (0.80/frame), max distance at vx=8 is < 0.6 m (INFEASIBLE for target x = 3.0!).
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "fork", "name": "law_damped", "checkout": true }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({
            "op": "publish",
            "source": r#"
kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.80;
        return vec2(s.x + nv * dt, nv);
    }
}
"#
        }),
    )
    .expect("publish law_damped");
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "damped" }),
    )
    .unwrap();

    // Branch 2: `law_glider` — sleek glide (0.995/frame), easily reaches x = 3.0 within vx in [0, 8]!
    handle(
        &mut session,
        &json!({
            "op": "universe",
            "action": "fork",
            "name": "law_glider",
            "from": "main",
            "checkout": true
        }),
    )
    .unwrap();
    handle(
        &mut session,
        &json!({
            "op": "publish",
            "source": r#"
kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.995;
        return vec2(s.x + nv * dt, nv);
    }
}
"#
        }),
    )
    .expect("publish law_glider");
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "commit", "label": "glider" }),
    )
    .unwrap();

    // Return to `main` (still holding the baseline 0.90 law!).
    handle(
        &mut session,
        &json!({ "op": "universe", "action": "checkout", "target": "main" }),
    )
    .unwrap();

    // Race BOTH parallel law branches in ONE `op: "solve"` call with 30-frame BPTT!
    let race_ans = handle(
        &mut session,
        &json!({
            "op": "solve",
            "constraints": ["output(state.x) == 3.0"],
            "free": ["launch_vx"],
            "bounds": { "launch_vx": [0.0, 8.0] },
            "branches": ["law_damped", "law_glider"],
            "steps": 30,
            "dt": 1.0 / 60.0,
            "from_initial": true,
            "apply": true,
            "tolerance": 1e-4
        }),
    )
    .expect("parallel law branch race solve");

    assert_eq!(race_ans["status"], "solved", "{race_ans}");
    assert_eq!(race_ans["used_adjoint"], true);
    assert_eq!(race_ans["multiverse"]["winning_branch"], "law_glider");
    assert_eq!(race_ans["multiverse"]["merged_into"], "main");
    let cands = race_ans["multiverse"]["candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 2);
    assert_eq!(cands[0]["source_branch"], "law_glider");
    assert_eq!(cands[0]["status"], "solved");
    assert_eq!(cands[1]["source_branch"], "law_damped");
    assert_ne!(cands[1]["status"], "solved");

    // Roll out 30 real forward frames on live `main` — proves `main` atomically
    // inherited BOTH `law_glider`'s winning Kernel law AND solved `launch_vx`!
    for t in 0..30 {
        handle(
            &mut session,
            &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
        )
        .expect("evaluate merged main");
    }
    let landed = handle(
        &mut session,
        &json!({ "op": "read", "output": "state", "from": 0, "count": 1 }),
    )
    .unwrap();
    let x = landed["values"][0][0].as_f64().unwrap();
    assert!(
        (x - 3.0).abs() < 1e-3,
        "merged main with winning law_glider must land on x=3.0 after 30 frames, got {x}"
    );

    // Verify MCP `solve` tool schema exposes all new Multiverse x Adjoint controls.
    let solve_tool = crate::mcp::protocol_tools()
        .into_iter()
        .find(|t| t.name == "solve")
        .expect("solve MCP tool");
    let props = solve_tool.input_schema["properties"].as_object().unwrap();
    for key in [
        "bounds",
        "minimize",
        "universes",
        "refine",
        "seeds",
        "branches",
        "seed",
        "keep_branches",
    ] {
        assert!(props.contains_key(key), "MCP solve schema missing `{key}`");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
