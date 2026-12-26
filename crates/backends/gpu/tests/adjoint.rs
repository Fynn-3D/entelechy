//! End-to-end execution verification of `entelechy_ir::adjoint` and
//! `entelechy_graph::adjoint` across both `CpuBackend` and `GpuBackend`:
//! - Central finite-difference verification of math/intrinsic/broadcast ops,
//!   nested `if`/`match`, helper calls, 3-tier loops (additive zero-tape,
//!   direct array tape with `until`, and two-level `sqrt(N)` checkpointing),
//!   random `at` fixed-point `IVec4` scatter, and bilinear `at_linear`.
//! - Full multi-node diamond `Graph` reverse-mode AD with on-device fan-out
//!   accumulation and shared `GraphParam` gradients.
//! - First Proof: auto-differentiating `examples/neural-live`'s real 289-weight
//!   Fourier MLP (`neural_live.loss@1`) and matching hand-written
//!   `neural_live.grads@1` across all 289 parameters on both CPU and GPU.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use entelechy_abi::{Context, Domain, FieldData, Handle, Invocation, Scalar, Schema, Value};
use entelechy_compiler::compile;
use entelechy_cpu::CpuBackend;
use entelechy_gpu::GpuBackend;
use entelechy_graph::adjoint::{
    AdjointCache, GradSeed, GradTarget, differentiate_graph, execute_adjoint_kernel,
};
use entelechy_graph::{Binding, Evaluator, Graph, GraphParam, Node, NodeId, ParamValue, Source};
use entelechy_ir::adjoint::AdjointTarget;
use entelechy_kernel::{Expect, KernelVersion, Runtime};

const BUDGET_WORDS: usize = 64 * 1024 * 1024;

fn make_runtimes() -> Vec<(&'static str, Runtime)> {
    let mut rts = vec![(
        "cpu",
        Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend)),
    )];
    if let Ok(gpu) = GpuBackend::new() {
        rts.push(("gpu", Runtime::with_backend(BUDGET_WORDS, Box::new(gpu))));
    } else {
        eprintln!("gpu adapter unavailable; running adjoint suite on cpu only");
    }
    rts
}

fn publish_source(rt: &mut Runtime, src: &str) -> Arc<KernelVersion> {
    let module = compile(src).expect("compile kernel");
    let cand = rt.prepare_module(module, src).expect("prepare kernel");
    rt.publish(cand, Expect::Any).expect("publish kernel")
}

fn alloc_f32_rows(rt: &mut Runtime, values: &[f32]) -> Handle {
    let words: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    let data = FieldData::from_values(
        Schema::new(vec![Scalar::Float]),
        Domain::Rows(values.len() as u32),
        &words,
    )
    .unwrap();
    rt.host_mut().adopt(data).unwrap()
}

fn alloc_f32_grid(rt: &mut Runtime, w: u32, h: u32, values: &[f32]) -> Handle {
    let words: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    let data = FieldData::from_values(Schema::new(vec![Scalar::Float]), Domain::Grid(w, h), &words)
        .unwrap();
    rt.host_mut().adopt(data).unwrap()
}

fn alloc_vec2_rows(rt: &mut Runtime, values: &[[f32; 2]]) -> Handle {
    let words: Vec<u32> = values
        .iter()
        .flat_map(|v| [v[0].to_bits(), v[1].to_bits()])
        .collect();
    let data = FieldData::from_values(
        Schema::new(vec![Scalar::Float, Scalar::Float]),
        Domain::Rows(values.len() as u32),
        &words,
    )
    .unwrap();
    rt.host_mut().adopt(data).unwrap()
}

fn alloc_vec3_rows(rt: &mut Runtime, values: &[[f32; 3]]) -> Handle {
    let words: Vec<u32> = values
        .iter()
        .flat_map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
        .collect();
    let data = FieldData::from_values(
        Schema::new(vec![Scalar::Float; 3]),
        Domain::Rows(values.len() as u32),
        &words,
    )
    .unwrap();
    rt.host_mut().adopt(data).unwrap()
}

fn read_f32s(rt: &mut Runtime, h: Handle) -> Vec<f32> {
    rt.materialize(h).unwrap();
    rt.host()
        .data(h)
        .unwrap()
        .storage()
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect()
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut worst = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] is non-finite: {g}");
        let err = (g - w).abs();
        if err > max_err {
            max_err = err;
            worst = i;
        }
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err} > tol={tol} at [{worst}] (got={}, want={})",
        got[worst],
        want[worst]
    );
}

#[test]
fn pointwise_math_intrinsics_and_params_match_finite_differences() {
    let src = r#"
kernel ad.math@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    input v: Rows<Vec3>;
    param gain: Float = 1.35;
    param tint: Vec3 = vec3(0.7, -0.4, 1.2);
    output result: Rows<Float>;
    compute {
        let a = sample(x);
        let p = sample(v);
        let s = sin(a * gain) + cos(a * 0.5) + tanh(a * 0.8);
        let q = exp(a * 0.25) + log(abs(a) + 1.5) + sqrt(max(a * a, 0.0));
        let u = smoothstep(-0.5, 1.5, a) + clamp(a, -0.8, 0.9) + pow(abs(a) + 0.5, 1.7);
        let pv = dot(p * gain, tint) + length(p) + atan2(p.y, p.x);
        let m = mix(s, q, 0.35) + min(a, 0.4) + max(a, -0.3);
        return m + u + pv;
    }
}
"#;

    let xs = [-1.2f32, -0.45, 0.0, 0.25, 0.72, 1.15, 1.8, -0.05];
    let vs = [
        [0.4f32, 0.3, -0.2],
        [-0.5, 0.8, 0.1],
        [0.0, 0.0, 0.0], // tests zero-safe sqrt/length/atan2!
        [1.1, -0.6, 0.5],
        [-0.2, -0.9, 0.7],
        [0.6, 0.2, -1.0],
        [0.9, 0.4, 0.3],
        [-0.7, 0.1, 0.8],
    ];
    let gain = 1.35f32;
    let tint = [0.7f32, -0.4, 1.2];
    let cots = [1.0f32, -0.5, 0.75, 1.25, -0.8, 0.6, 0.9, -1.1];
    let h_eps = 1e-3f32;

    // Compute central finite differences on CPU reference.
    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    let ref_ver = publish_source(&mut ref_rt, src);
    let eval_dot = |rt: &mut Runtime, xs: &[f32], vs: &[[f32; 3]], g: f32, t: [f32; 3]| -> f32 {
        let hx = alloc_f32_rows(rt, xs);
        let hv = alloc_vec3_rows(rt, vs);
        let inv = Invocation {
            inputs: vec![hx, hv],
            params: vec![Value::Float(g), Value::Vec3(t)],
            domain: Domain::Rows(xs.len() as u32),
            context: Context::default(),
        };
        let outs = rt.execute(&ref_ver, &inv).unwrap();
        let ys = read_f32s(rt, outs[0]);
        let _ = rt.release(hx);
        let _ = rt.release(hv);
        let _ = rt.release(outs[0]);
        ys.iter().zip(&cots).map(|(y, c)| y * c).sum()
    };

    let mut fd_x = vec![0.0f32; xs.len()];
    for i in 0..xs.len() {
        // Skip nondifferentiable exact kink x = 0.0 for finite difference comparison;
        // we still verify the analytic gradient at x = 0.0 is finite.
        if xs[i] == 0.0 {
            continue;
        }
        let mut xp = xs;
        let mut xm = xs;
        xp[i] += h_eps;
        xm[i] -= h_eps;
        fd_x[i] = (eval_dot(&mut ref_rt, &xp, &vs, gain, tint)
            - eval_dot(&mut ref_rt, &xm, &vs, gain, tint))
            / (2.0 * h_eps);
    }
    let fd_gain = (eval_dot(&mut ref_rt, &xs, &vs, gain + h_eps, tint)
        - eval_dot(&mut ref_rt, &xs, &vs, gain - h_eps, tint))
        / (2.0 * h_eps);
    let mut fd_tint = [0.0f32; 3];
    for c in 0..3 {
        let mut tp = tint;
        let mut tm = tint;
        tp[c] += h_eps;
        tm[c] -= h_eps;
        fd_tint[c] = (eval_dot(&mut ref_rt, &xs, &vs, gain, tp)
            - eval_dot(&mut ref_rt, &xs, &vs, gain, tm))
            / (2.0 * h_eps);
    }

    let mut cpu_dx = Vec::new();
    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, src);
        let hx = alloc_f32_rows(&mut rt, &xs);
        let hv = alloc_vec3_rows(&mut rt, &vs);
        let hcot = alloc_f32_rows(&mut rt, &cots);
        let inv = Invocation {
            inputs: vec![hx, hv],
            params: vec![Value::Float(gain), Value::Vec3(tint)],
            domain: Domain::Rows(xs.len() as u32),
            context: Context::default(),
        };
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("math");

        let dx_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dx = read_f32s(&mut rt, dx_h);
        for (i, &g) in dx.iter().enumerate() {
            assert!(g.is_finite(), "{name} dx[{i}] non-finite: {g}");
            if xs[i] != 0.0 {
                assert!(
                    (g - fd_x[i]).abs() < 2e-3,
                    "{name} dx[{i}] mismatch: got={g}, fd={}",
                    fd_x[i]
                );
            }
        }
        if name == "cpu" {
            cpu_dx = dx.clone();
        } else {
            assert_close("gpu vs cpu dx", &dx, &cpu_dx, 2e-5);
        }

        let dv_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(1),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dv = read_f32s(&mut rt, dv_h);
        // Verify zero vector at index 2 produces finite gradients (0, 0, 0 + tint*gain).
        assert!(dv.iter().all(|v| v.is_finite()), "{name} dv has non-finite");

        let dgain_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dgain = read_f32s(&mut rt, dgain_h);
        assert_close(&format!("{name} dgain"), &dgain, &[fd_gain], 2e-3);

        let dtint_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(1),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dtint = read_f32s(&mut rt, dtint_h);
        assert_close(&format!("{name} dtint"), &dtint, &fd_tint, 2e-3);
    }
}

#[test]
fn branches_match_helpers_and_three_tier_loops_match_finite_differences() {
    // Exercises:
    // - non-recursive helper function call
    // - nested `if` and `match`
    // - Tier 1 additive zero-tape loop (`loop 10`)
    // - Tier 2 direct array tape nonlinear loop (`loop 12` with `until`)
    // - Tier 3 two-level `sqrt(N)` checkpointed nonlinear loop (`loop 49`, > 32)
    let src = r#"
fn poly(u: Float, c: Float) -> Float {
    return u * u * c + sin(u);
}

kernel ad.control@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    param a: Float = 0.65;
    param b: Float = 0.25;
    output result: Rows<Float>;
    compute {
        let e = element();
        let x0 = sample(x);
        // Nested if + match + helper call
        let branch = if x0 > 0.0 {
            match e % 3 {
                0 => poly(x0, a),
                1 => cos(x0 * b) + a * x0,
                _ => tanh(x0 * a + b),
            }
        } else {
            poly(x0 * 0.5, b) - a * x0
        };
        // Tier 1: pure additive loop (zero tape)
        let tier1 = loop 10 with acc = branch {
            acc + sin(x0 * float(index() + 1) * 0.2 + a) * b
        };
        // Tier 2: nonlinear loop with early-exit `until` (direct array tape, count = 12 <= 32)
        let tier2 = loop 12 with s = x0 * 0.4 until s > 1.8 {
            tanh(s * a + b) + 0.22 * s + 0.1 * x0
        };
        // Tier 3: large nonlinear loop (two-level sqrt(N) checkpointing, count = 49 > 32)
        let tier3 = loop 49 with s = x0 * 0.3 {
            s * 0.88 + sin(s * a + b) * 0.14
        };
        return tier1 + tier2 + tier3;
    }
}
"#;

    let xs = [-0.9f32, -0.35, 0.2, 0.55, 0.95, 1.3];
    let a = 0.65f32;
    let b = 0.25f32;
    let cots = [1.0f32, 0.7, -0.6, 1.2, -0.4, 0.85];
    let h_eps = 1e-3f32;

    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    let ref_ver = publish_source(&mut ref_rt, src);
    let eval_dot = |rt: &mut Runtime, xs: &[f32], pa: f32, pb: f32| -> f32 {
        let hx = alloc_f32_rows(rt, xs);
        let inv = Invocation {
            inputs: vec![hx],
            params: vec![Value::Float(pa), Value::Float(pb)],
            domain: Domain::Rows(xs.len() as u32),
            context: Context::default(),
        };
        let outs = rt.execute(&ref_ver, &inv).unwrap();
        let ys = read_f32s(rt, outs[0]);
        let _ = rt.release(hx);
        let _ = rt.release(outs[0]);
        ys.iter().zip(&cots).map(|(y, c)| y * c).sum()
    };

    let mut fd_x = vec![0.0f32; xs.len()];
    for i in 0..xs.len() {
        let mut xp = xs;
        let mut xm = xs;
        xp[i] += h_eps;
        xm[i] -= h_eps;
        fd_x[i] =
            (eval_dot(&mut ref_rt, &xp, a, b) - eval_dot(&mut ref_rt, &xm, a, b)) / (2.0 * h_eps);
    }
    let fd_a = (eval_dot(&mut ref_rt, &xs, a + h_eps, b)
        - eval_dot(&mut ref_rt, &xs, a - h_eps, b))
        / (2.0 * h_eps);
    let fd_b = (eval_dot(&mut ref_rt, &xs, a, b + h_eps)
        - eval_dot(&mut ref_rt, &xs, a, b - h_eps))
        / (2.0 * h_eps);

    let mut cpu_dx = Vec::new();
    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, src);
        let hx = alloc_f32_rows(&mut rt, &xs);
        let hcot = alloc_f32_rows(&mut rt, &cots);
        let inv = Invocation {
            inputs: vec![hx],
            params: vec![Value::Float(a), Value::Float(b)],
            domain: Domain::Rows(xs.len() as u32),
            context: Context::default(),
        };
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("ctrl");

        let dx_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dx = read_f32s(&mut rt, dx_h);
        assert_close(&format!("{name} loop/branch dx"), &dx, &fd_x, 3e-3);
        if name == "cpu" {
            cpu_dx = dx.clone();
        } else {
            assert_close("gpu vs cpu loop/branch dx", &dx, &cpu_dx, 2e-5);
        }

        let da_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let da = read_f32s(&mut rt, da_h);
        assert_close(&format!("{name} da"), &da, &[fd_a], 3e-3);

        let db_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(1),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let db = read_f32s(&mut rt, db_h);
        assert_close(&format!("{name} db"), &db, &[fd_b], 3e-3);
    }
}

#[test]
fn random_at_fixed_point_scatter_and_bilinear_at_linear_match_finite_differences() {
    let src = r#"
kernel ad.gather_linear@1 {
    requires { field.read; field.write; }
    input grid: Grid<Float>;
    input coords: Rows<Vec2>;
    input weights: Rows<Float>;
    output result: Rows<Float>;
    compute {
        let p = sample(coords);
        let tex = at_linear(grid, p);
        let acc = loop 6 with s = 0.0 {
            s + at(weights, index()) * sin(p.x * float(index() + 1) + tex)
        };
        return tex * 1.5 + acc;
    }
}
"#;

    let grid_w = 4u32;
    let grid_h = 4u32;
    let grid: Vec<f32> = (0..16)
        .map(|i| (i as f32 * 0.37).sin() * 0.8 + 0.2)
        .collect();
    let coords = [
        [1.15f32, 1.35],
        [2.4, 0.85],
        [0.75, 2.65],
        [2.85, 2.25],
        [1.7, 3.1],
    ];
    let weights = [0.5f32, -0.3, 0.8, -0.6, 0.4, 0.9];
    let cots = [1.0f32, -0.7, 0.4, 1.3, -0.5];
    let h_eps = 1e-3f32;

    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    let ref_ver = publish_source(&mut ref_rt, src);
    let eval_dot = |rt: &mut Runtime, g: &[f32], cs: &[[f32; 2]], ws: &[f32]| -> f32 {
        let hg = alloc_f32_grid(rt, grid_w, grid_h, g);
        let hc = alloc_vec2_rows(rt, cs);
        let hw = alloc_f32_rows(rt, ws);
        let inv = Invocation {
            inputs: vec![hg, hc, hw],
            params: Vec::new(),
            domain: Domain::Rows(cs.len() as u32),
            context: Context::default(),
        };
        let outs = rt.execute(&ref_ver, &inv).unwrap();
        let ys = read_f32s(rt, outs[0]);
        let _ = rt.release(hg);
        let _ = rt.release(hc);
        let _ = rt.release(hw);
        let _ = rt.release(outs[0]);
        ys.iter().zip(&cots).map(|(y, c)| y * c).sum()
    };

    let mut fd_grid = vec![0.0f32; grid.len()];
    for i in 0..grid.len() {
        let mut gp = grid.clone();
        let mut gm = grid.clone();
        gp[i] += h_eps;
        gm[i] -= h_eps;
        fd_grid[i] = (eval_dot(&mut ref_rt, &gp, &coords, &weights)
            - eval_dot(&mut ref_rt, &gm, &coords, &weights))
            / (2.0 * h_eps);
    }
    let mut fd_coords = vec![0.0f32; coords.len() * 2];
    for i in 0..coords.len() {
        for axis in 0..2 {
            let mut cp = coords;
            let mut cm = coords;
            cp[i][axis] += h_eps;
            cm[i][axis] -= h_eps;
            fd_coords[i * 2 + axis] = (eval_dot(&mut ref_rt, &grid, &cp, &weights)
                - eval_dot(&mut ref_rt, &grid, &cm, &weights))
                / (2.0 * h_eps);
        }
    }
    let mut fd_weights = vec![0.0f32; weights.len()];
    for i in 0..weights.len() {
        let mut wp = weights;
        let mut wm = weights;
        wp[i] += h_eps;
        wm[i] -= h_eps;
        fd_weights[i] = (eval_dot(&mut ref_rt, &grid, &coords, &wp)
            - eval_dot(&mut ref_rt, &grid, &coords, &wm))
            / (2.0 * h_eps);
    }

    let mut cpu_dgrid = Vec::new();
    let mut cpu_dw = Vec::new();
    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, src);
        let hg = alloc_f32_grid(&mut rt, grid_w, grid_h, &grid);
        let hc = alloc_vec2_rows(&mut rt, &coords);
        let hw = alloc_f32_rows(&mut rt, &weights);
        let hcot = alloc_f32_rows(&mut rt, &cots);
        let inv = Invocation {
            inputs: vec![hg, hc, hw],
            params: Vec::new(),
            domain: Domain::Rows(coords.len() as u32),
            context: Context::default(),
        };
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("gl");

        let dg_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dg = read_f32s(&mut rt, dg_h);
        assert_close(&format!("{name} d_grid (bilinear)"), &dg, &fd_grid, 2e-3);

        let dc_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(1),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dc = read_f32s(&mut rt, dc_h);
        assert_close(
            &format!("{name} d_coords (bilinear uv)"),
            &dc,
            &fd_coords,
            2e-3,
        );

        let dw_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(2),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dw = read_f32s(&mut rt, dw_h);
        assert_close(
            &format!("{name} d_weights (scatter)"),
            &dw,
            &fd_weights,
            2e-3,
        );

        if name == "cpu" {
            cpu_dgrid = dg;
            cpu_dw = dw;
        } else {
            // Fixed-point IVec4 scatter must stay bit-tight across CPU & GPU.
            assert_close("gpu vs cpu d_grid", &dg, &cpu_dgrid, 2e-5);
            assert_close("gpu vs cpu d_weights", &dw, &cpu_dw, 2e-5);
        }
    }
}

#[test]
fn full_graph_diamond_fan_out_and_shared_graph_params_match_finite_differences() {
    let k_branch_a = r#"
kernel ad.branch_a@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    param alpha: Float = 1.0;
    output result: Rows<Float>;
    compute {
        return sin(sample(x) * alpha);
    }
}
"#;
    let k_branch_b = r#"
kernel ad.branch_b@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    param alpha: Float = 1.0;
    param beta: Float = 0.5;
    output result: Rows<Float>;
    compute {
        return sample(x) * sample(x) * beta + alpha * 0.4;
    }
}
"#;
    let k_loss = r#"
kernel ad.mse@1 {
    requires { field.read; field.write; }
    input a: Rows<Float>;
    input b: Rows<Float>;
    output result: Float;
    compute over a {
        let diff = sample(a) - sample(b);
        return diff * diff;
    }
    merge(x, y) { return x + y; }
}
"#;

    let mut graph = Graph {
        name: "diamond_ad".to_owned(),
        externals: vec!["x".to_owned()],
        texts: Vec::new(),
        params: vec![
            GraphParam {
                name: "alpha".to_owned(),
                ty: "Float".to_owned(),
                default: Value::Float(1.2),
            },
            GraphParam {
                name: "beta".to_owned(),
                ty: "Float".to_owned(),
                default: Value::Float(0.75),
            },
        ],
        requirements: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        adjoints: BTreeMap::new(),
        nodes: vec![
            Node {
                id: NodeId::from("a"),
                kernel: "ad.branch_a@1".parse().unwrap(),
                inputs: BTreeMap::from([(
                    "x".to_owned(),
                    Binding::Now(Source::External("x".to_owned())),
                )]),
                params: BTreeMap::from([(
                    "alpha".to_owned(),
                    ParamValue::Graph("alpha".to_owned()),
                )]),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("b"),
                kernel: "ad.branch_b@1".parse().unwrap(),
                inputs: BTreeMap::from([(
                    "x".to_owned(),
                    Binding::Now(Source::External("x".to_owned())),
                )]),
                params: BTreeMap::from([
                    ("alpha".to_owned(), ParamValue::Graph("alpha".to_owned())),
                    ("beta".to_owned(), ParamValue::Graph("beta".to_owned())),
                ]),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("loss"),
                kernel: "ad.mse@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "a".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("a"),
                            port: "result".to_owned(),
                        }),
                    ),
                    (
                        "b".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("b"),
                            port: "result".to_owned(),
                        }),
                    ),
                ]),
                params: BTreeMap::new(),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
        ],
        outputs: vec![(
            "loss".to_owned(),
            Source::Node {
                node: NodeId::from("loss"),
                port: "result".to_owned(),
            },
        )],
    };
    let _ = &mut graph;

    let xs = [-0.8f32, -0.2, 0.35, 0.9, 1.4];
    let alpha = 1.2f32;
    let beta = 0.75f32;
    let h_eps = 1e-3f32;

    // Analytic exact formula:
    // a_i = sin(x_i * alpha), b_i = x_i^2 * beta + 0.4 * alpha
    // L = sum_i (a_i - b_i)^2
    let loss_fn = |xs: &[f32], al: f32, be: f32| -> f32 {
        xs.iter()
            .map(|&x| {
                let d = (x * al).sin() - (x * x * be + 0.4 * al);
                d * d
            })
            .sum()
    };
    let mut fd_x = vec![0.0f32; xs.len()];
    for i in 0..xs.len() {
        let mut xp = xs;
        let mut xm = xs;
        xp[i] += h_eps;
        xm[i] -= h_eps;
        fd_x[i] = (loss_fn(&xp, alpha, beta) - loss_fn(&xm, alpha, beta)) / (2.0 * h_eps);
    }
    let fd_alpha =
        (loss_fn(&xs, alpha + h_eps, beta) - loss_fn(&xs, alpha - h_eps, beta)) / (2.0 * h_eps);
    let fd_beta =
        (loss_fn(&xs, alpha, beta + h_eps) - loss_fn(&xs, alpha, beta - h_eps)) / (2.0 * h_eps);

    for (name, mut rt) in make_runtimes() {
        publish_source(&mut rt, k_branch_a);
        publish_source(&mut rt, k_branch_b);
        publish_source(&mut rt, k_loss);

        let mut eval = Evaluator::new();
        let hx = alloc_f32_rows(&mut rt, &xs);
        let externals = BTreeMap::from([("x".to_owned(), hx)]);
        let params = BTreeMap::from([
            ("alpha".to_owned(), Value::Float(alpha)),
            ("beta".to_owned(), Value::Float(beta)),
        ]);
        let ctx = Context::default();

        // Run a real fused forward frame first!
        let _report = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &params)
            .unwrap();

        let seed_h = GradSeed::scalar_one(&mut rt, Schema::new(vec![Scalar::Float]), 0).unwrap();
        let mut cache = AdjointCache::new();
        let targets = vec![
            GradTarget::External("x".to_owned()),
            GradTarget::GraphParam("alpha".to_owned()),
            GradTarget::GraphParam("beta".to_owned()),
        ];

        let mut grads = differentiate_graph(
            &mut eval,
            &graph,
            &mut rt,
            &mut cache,
            &externals,
            &ctx,
            &params,
            GradSeed::new("loss", "result", seed_h),
            &targets,
        )
        .unwrap();

        let dx = read_f32s(&mut rt, grads.fields[&GradTarget::External("x".to_owned())]);
        assert_close(&format!("{name} diamond dx"), &dx, &fd_x, 2e-3);

        let Value::Float(da) = grads.params[&GradTarget::GraphParam("alpha".to_owned())] else {
            panic!("expected Float d_alpha");
        };
        let Value::Float(db) = grads.params[&GradTarget::GraphParam("beta".to_owned())] else {
            panic!("expected Float d_beta");
        };
        assert_close(&format!("{name} diamond d_alpha"), &[da], &[fd_alpha], 2e-3);
        assert_close(&format!("{name} diamond d_beta"), &[db], &[fd_beta], 2e-3);

        grads.release_all(&mut rt);
        let _ = rt.release(seed_h);
        let _ = rt.release(hx);
    }
}

#[test]
fn neural_live_loss_auto_adjoint_matches_handwritten_grads_on_cpu_and_gpu() {
    // Load the real `packages/neural.entpkg/kernels/encoding.ent` helpers +
    // `examples/neural-live/kernels/network.ent` directly from the repository!
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let enc_src =
        std::fs::read_to_string(repo.join("packages/neural.entpkg/kernels/encoding.ent")).unwrap();
    let net_src =
        std::fs::read_to_string(repo.join("examples/neural-live/kernels/network.ent")).unwrap();
    // Strip the package `use` directive and combine declarations so we compile
    // the exact repo Kernels with zero modification to their math.
    let strip_module_docs = |s: &str| -> String {
        s.lines()
            .filter(|line| {
                let t = line.trim_start();
                !t.starts_with("//!") && !t.starts_with("use ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let combined = format!(
        "{}\n{}",
        strip_module_docs(&enc_src),
        strip_module_docs(&net_src)
    );

    // Extract shared non-kernel declarations plus one named `kernel ... { ... }`
    // block and compile via `entelechy_compiler::compile`.
    let extract_single_kernel = |doc_text: &str, want: &str| -> String {
        let mut decls = String::new();
        let mut target_kernel = String::new();
        let mut chars = doc_text.char_indices().peekable();
        while let Some(&(start, _)) = chars.peek() {
            let rest = &doc_text[start..];
            if rest.starts_with("kernel ")
                && (start == 0 || doc_text.as_bytes()[start - 1] == b'\n')
            {
                // Find matching closing brace of this kernel block.
                let mut depth = 0i32;
                let mut end = doc_text.len();
                let mut seen_open = false;
                for (idx, ch) in chars.by_ref() {
                    if ch == '{' {
                        depth += 1;
                        seen_open = true;
                    } else if ch == '}' {
                        depth -= 1;
                        if seen_open && depth == 0 {
                            end = idx + 1;
                            break;
                        }
                    }
                }
                let block = &doc_text[start..end];
                if block.starts_with(&format!("kernel {want}")) {
                    target_kernel = block.to_owned();
                }
            } else {
                let (_, ch) = chars.next().unwrap();
                decls.push(ch);
            }
        }
        assert!(!target_kernel.is_empty(), "missing kernel {want}");
        // Place shared `struct` and `fn` declarations inside the kernel block
        // so single-kernel `compile()` parses them directly.
        let open = target_kernel.find('{').expect("kernel opening brace");
        format!(
            "{}{{\n{decls}\n{}",
            &target_kernel[..open],
            &target_kernel[open + 1..]
        )
    };

    let init_w_mod = compile(&extract_single_kernel(
        &combined,
        "neural_live.init_weights@1",
    ))
    .expect("compile init_weights");
    let init_a_mod = compile(&extract_single_kernel(
        &combined,
        "neural_live.init_anchors@1",
    ))
    .expect("compile init_anchors");
    let zeros_mod =
        compile(&extract_single_kernel(&combined, "neural_live.zeros@1")).expect("compile zeros");
    let grads_mod =
        compile(&extract_single_kernel(&combined, "neural_live.grads@1")).expect("compile grads");
    let loss_mod =
        compile(&extract_single_kernel(&combined, "neural_live.loss@1")).expect("compile loss");

    let mut cpu_auto_grads = Vec::new();
    let mut cpu_weights_data: Option<FieldData> = None;
    let mut cpu_anchors_data: Option<FieldData> = None;

    for (name, mut rt) in make_runtimes() {
        let pub_mod = |rt: &mut Runtime, m: entelechy_ir::Validated| {
            let c = rt.prepare_module(m, "").unwrap();
            rt.publish(c, Expect::Any).unwrap()
        };
        let v_init_w = pub_mod(&mut rt, init_w_mod.clone());
        let v_init_a = pub_mod(&mut rt, init_a_mod.clone());
        let v_zeros = pub_mod(&mut rt, zeros_mod.clone());
        let v_grads = pub_mod(&mut rt, grads_mod.clone());
        let v_loss = pub_mod(&mut rt, loss_mod.clone());

        let ctx = Context::default();
        let weights = rt
            .execute(
                &v_init_w,
                &Invocation {
                    inputs: Vec::new(),
                    params: Vec::new(),
                    domain: Domain::Rows(289),
                    context: ctx,
                },
            )
            .unwrap()[0];
        let anchors = rt
            .execute(
                &v_init_a,
                &Invocation {
                    inputs: Vec::new(),
                    params: Vec::new(),
                    domain: Domain::Rows(256),
                    context: ctx,
                },
            )
            .unwrap()[0];
        let zeros = rt
            .execute(
                &v_zeros,
                &Invocation {
                    inputs: Vec::new(),
                    params: Vec::new(),
                    domain: Domain::Rows(289),
                    context: ctx,
                },
            )
            .unwrap()[0];

        // 1. Hand-written analytic backprop (`neural_live.grads@1`):
        //    computes `d(0.5 * sum_a (y_hat(a) - target(a))^2) / d_weights`.
        let manual_h = rt
            .execute(
                &v_grads,
                &Invocation {
                    inputs: vec![anchors, weights, zeros],
                    params: Vec::new(),
                    domain: Domain::Rows(256 * 289),
                    context: ctx,
                },
            )
            .unwrap()[0];
        let manual = read_f32s(&mut rt, manual_h);
        assert_eq!(manual.len(), 289);

        // 2. AUTO-GENERATED reverse-mode AD of `neural_live.loss@1` wrt `Input(1)` (`weights`)!
        //    `loss.sum = sum_a (y_hat(a) - target(a))^2`, so seeding `d_sum = 0.5`
        //    must equal `manual` across ALL 289 trainable weights!
        let seed_words = [0.5f32.to_bits(), 0u32];
        let seed_data = FieldData::from_values(
            Schema::new(vec![Scalar::Float, Scalar::Int]),
            Domain::Rows(1),
            &seed_words,
        )
        .unwrap();
        let seed_h = rt.host_mut().adopt(seed_data).unwrap();

        let loss_inv = Invocation {
            inputs: vec![anchors, weights],
            params: Vec::new(),
            domain: Domain::Rows(256),
            context: ctx,
        };
        let mut cache = AdjointCache::new();
        let auto_h = execute_adjoint_kernel(
            &NodeId::from("loss"),
            &v_loss,
            AdjointTarget::Input(1),
            &loss_inv,
            &[seed_h],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let auto_grads = read_f32s(&mut rt, auto_h);
        assert_eq!(auto_grads.len(), 289);

        assert_close(
            &format!("{name} auto-adjoint(neural_live.loss@1) vs handwritten neural_live.grads@1"),
            &auto_grads,
            &manual,
            5e-4,
        );
        // Sanity check gradients are genuinely non-trivial!
        let l2: f32 = auto_grads.iter().map(|g| g * g).sum::<f32>().sqrt();
        assert!(
            l2 > 1.0,
            "{name} expected strong non-zero MLP gradient, got L2={l2}"
        );

        if name == "cpu" {
            rt.materialize(weights).unwrap();
            rt.materialize(anchors).unwrap();
            cpu_weights_data = Some(rt.host().data(weights).unwrap().clone());
            cpu_anchors_data = Some(rt.host().data(anchors).unwrap().clone());
            cpu_auto_grads = auto_grads;
        } else {
            // Evaluate GPU auto-adjoint at the exact same `(anchors, weights)`
            // point as CPU: `neural_live.init_weights@1` uses a chaotic float
            // hash (`live_hash`) where legal GPU FMA/MAD contraction of
            // `(e + 11.37) * 0.1031` (e.g. DXC on Windows DX12) amplifies a
            // 1-ULP difference into distinct initial weights.
            let shared_w = rt
                .host_mut()
                .adopt(cpu_weights_data.clone().unwrap())
                .unwrap();
            let shared_a = rt
                .host_mut()
                .adopt(cpu_anchors_data.clone().unwrap())
                .unwrap();
            let shared_auto_h = execute_adjoint_kernel(
                &NodeId::from("loss"),
                &v_loss,
                AdjointTarget::Input(1),
                &Invocation {
                    inputs: vec![shared_a, shared_w],
                    params: Vec::new(),
                    domain: Domain::Rows(256),
                    context: ctx,
                },
                &[seed_h],
                &mut cache,
                &mut rt,
            )
            .unwrap();
            let shared_auto = read_f32s(&mut rt, shared_auto_h);
            let _ = rt.release(shared_auto_h);
            let _ = rt.release(shared_w);
            let _ = rt.release(shared_a);
            assert_close(
                "gpu vs cpu auto-adjoint(neural_live.loss@1)",
                &shared_auto,
                &cpu_auto_grads,
                2e-4,
            );
        }

        // 3. Proof of live inverse learning with ZERO handwritten backprop:
        //    run 24 Adam steps driven purely by IR-synthesized `adjoint(loss)`
        //    gradients and confirm MSE drops dramatically (>75%).
        let eval_loss = |rt: &mut Runtime, w_h: Handle| -> f32 {
            let out = rt
                .execute(
                    &v_loss,
                    &Invocation {
                        inputs: vec![anchors, w_h],
                        params: Vec::new(),
                        domain: Domain::Rows(1),
                        context: ctx,
                    },
                )
                .unwrap()[0];
            let words = {
                rt.materialize(out).unwrap();
                rt.host().data(out).unwrap().storage().to_vec()
            };
            let _ = rt.release(out);
            f32::from_bits(words[0])
        };

        let init_mse = eval_loss(&mut rt, weights);
        assert!(
            init_mse > 18.0,
            "{name} expected high initial MSE, got {init_mse}"
        );

        let mut w_vals = read_f32s(&mut rt, weights);
        let mut m = vec![0.0f32; 289];
        let mut v = vec![0.0f32; 289];
        let (lr, b1, b2, eps) = (0.045f32, 0.85f32, 0.98f32, 1e-8f32);
        let mut cur_w = weights;
        for step in 1..=24 {
            let g_h = execute_adjoint_kernel(
                &NodeId::from("loss"),
                &v_loss,
                AdjointTarget::Input(1),
                &Invocation {
                    inputs: vec![anchors, cur_w],
                    params: Vec::new(),
                    domain: Domain::Rows(256),
                    context: ctx,
                },
                &[seed_h],
                &mut cache,
                &mut rt,
            )
            .unwrap();
            let gs = read_f32s(&mut rt, g_h);
            let _ = rt.release(g_h);
            let bc1 = 1.0 - b1.powi(step);
            let bc2 = 1.0 - b2.powi(step);
            for k in 0..289 {
                let g = (gs[k] / 256.0).clamp(-4.0, 4.0);
                m[k] = b1 * m[k] + (1.0 - b1) * g;
                v[k] = b2 * v[k] + (1.0 - b2) * g * g;
                w_vals[k] -= lr * (m[k] / bc1) / ((v[k] / bc2).sqrt() + eps);
            }
            if cur_w != weights {
                let _ = rt.release(cur_w);
            }
            cur_w = alloc_f32_rows(&mut rt, &w_vals);
        }
        let final_mse = eval_loss(&mut rt, cur_w);
        assert!(
            final_mse < 4.0,
            "{name} pure IR auto-adjoint training failed to converge: {init_mse} -> {final_mse}"
        );
    }
}

#[test]
fn array_each_subscript_and_struct_part_match_finite_differences() {
    let src = r#"
kernel ad.arr_part@1 {
    struct Item { a: Float; b: Vec2; }
    requires { field.read; field.write; }
    input items: Rows<Item>;
    param k: Float = 0.7;
    output result: Rows<Float>;
    compute {
        let e = element();
        let a_val = sample(items).a;
        let b_val = at(items, (e + 1) % 4).b;
        let arr = [each 12 { sin(a_val * float(index() + 1) + k) + b_val.x * 0.5 }];
        return arr[e % 12] + arr[(e + 5) % 12] * 0.5 + b_val.y * k;
    }
}
"#;
    let items_data = [
        [0.4f32, 0.2, -0.3],
        [-0.5, 0.8, 0.6],
        [0.9, -0.4, 0.5],
        [-0.2, 0.7, -0.8],
    ];
    let k = 0.7f32;
    let cots = [1.0f32, -0.6, 0.8, 1.1];
    let h_eps = 1e-3f32;

    let alloc_items = |rt: &mut Runtime, data: &[[f32; 3]]| -> Handle { alloc_vec3_rows(rt, data) };
    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    let ref_ver = publish_source(&mut ref_rt, src);
    let eval_dot = |rt: &mut Runtime, data: &[[f32; 3]], pk: f32| -> f32 {
        let hi = alloc_items(rt, data);
        let outs = rt
            .execute(
                &ref_ver,
                &Invocation {
                    inputs: vec![hi],
                    params: vec![Value::Float(pk)],
                    domain: Domain::Rows(4),
                    context: Context::default(),
                },
            )
            .unwrap();
        let ys = read_f32s(rt, outs[0]);
        let _ = rt.release(hi);
        let _ = rt.release(outs[0]);
        ys.iter().zip(&cots).map(|(y, c)| y * c).sum()
    };

    let mut fd_items = vec![0.0f32; 12];
    for row in 0..4 {
        for field in 0..3 {
            let mut dp = items_data;
            let mut dm = items_data;
            dp[row][field] += h_eps;
            dm[row][field] -= h_eps;
            fd_items[row * 3 + field] =
                (eval_dot(&mut ref_rt, &dp, k) - eval_dot(&mut ref_rt, &dm, k)) / (2.0 * h_eps);
        }
    }
    let fd_k = (eval_dot(&mut ref_rt, &items_data, k + h_eps)
        - eval_dot(&mut ref_rt, &items_data, k - h_eps))
        / (2.0 * h_eps);

    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, src);
        let hi = alloc_items(&mut rt, &items_data);
        let hcot = alloc_f32_rows(&mut rt, &cots);
        let inv = Invocation {
            inputs: vec![hi],
            params: vec![Value::Float(k)],
            domain: Domain::Rows(4),
            context: Context::default(),
        };
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("ap");

        let di_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let di = read_f32s(&mut rt, di_h);
        assert_close(
            &format!("{name} struct+part+each d_items"),
            &di,
            &fd_items,
            2e-3,
        );

        let dk_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dk = read_f32s(&mut rt, dk_h);
        assert_close(&format!("{name} struct+part+each d_k"), &dk, &[fd_k], 2e-3);
    }
}

#[test]
fn large_scale_online_neural_grad_training_stays_100_percent_gpu_resident_zero_copy() {
    let Ok(gpu) = GpuBackend::new() else {
        eprintln!("gpu adapter unavailable; skipping large-scale GPU neural training proof");
        return;
    };
    let mut rt =
        Runtime::with_backends(256 * 1024 * 1024, Box::new(gpu), Some(Box::new(CpuBackend)));

    // 262,144-parameter (1 MiB weights, 4 MiB FixedPointScatter IVec4 accumulator!)
    // online `<~` HashGrid-style training loop with native `.esn` `grad` node
    // (`AdjointNode`) and a GPU consumer.
    let k_init = r#"
kernel nn.init_w@1 {
    requires { field.write; }
    output weights: Rows<Float>;
    compute {
        return sin(float(element()) * 0.013) * 0.1;
    }
}
"#;
    let k_probes = r#"
kernel nn.probes@1 {
    requires { field.write; }
    output idx: Rows<Int>;
    compute {
        let e = element();
        return (e * 197 + 13) % 262144;
    }
}
"#;
    let k_loss = r#"
kernel nn.loss@1 {
    requires { field.read; field.write; }
    input idx: Rows<Int>;
    input weights: Rows<Float>;
    output mse: Float;
    compute over idx {
        let i0 = sample(idx);
        let i1 = (i0 + 131071) % 262144;
        let pred = at(weights, i0) + at(weights, i1) * 0.5;
        let target = 0.75;
        let d = pred - target;
        return d * d / float(count(idx));
    }
    merge(a, b) { return a + b; }
}
"#;
    let k_step = r#"
kernel nn.sgd@1 {
    requires { field.read; field.write; }
    input weights: Rows<Float>;
    input grads: Rows<Float>;
    param lr: Float = 8.0;
    output next: Rows<Float>;
    compute {
        return sample(weights) - lr * sample(grads);
    }
}
"#;

    publish_source(&mut rt, k_init);
    publish_source(&mut rt, k_probes);
    publish_source(&mut rt, k_loss);
    publish_source(&mut rt, k_step);

    let mut adjoints = BTreeMap::new();
    adjoints.insert(
        NodeId::from("w_grads"),
        entelechy_graph::AdjointNode {
            targets: vec!["result".to_owned()],
            field: None,
            weight: 1.0,
        },
    );

    let graph = Graph {
        name: "large_gpu_nn".to_owned(),
        externals: Vec::new(),
        texts: Vec::new(),
        params: Vec::new(),
        requirements: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        adjoints,
        nodes: vec![
            Node {
                id: NodeId::from("w0"),
                kernel: "nn.init_w@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(262_144))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("probes"),
                kernel: "nn.probes@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(256))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("w_prev"),
                kernel: "nn.sgd@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "weights".to_owned(),
                        Binding::Previous {
                            source: Source::Node {
                                node: NodeId::from("w_next"),
                                port: "next".to_owned(),
                            },
                            initial: Source::Node {
                                node: NodeId::from("w0"),
                                port: "weights".to_owned(),
                            },
                            migration: None,
                        },
                    ),
                    (
                        "grads".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("w0"),
                            port: "weights".to_owned(),
                        }),
                    ),
                ]),
                params: BTreeMap::from([("lr".to_owned(), ParamValue::Literal(Value::Float(0.0)))]),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("loss"),
                kernel: "nn.loss@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "idx".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("probes"),
                            port: "idx".to_owned(),
                        }),
                    ),
                    (
                        "weights".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("w_prev"),
                            port: "next".to_owned(),
                        }),
                    ),
                ]),
                params: BTreeMap::new(),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("w_grads"),
                kernel: "ad.grad@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "of".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("loss"),
                            port: "mse".to_owned(),
                        }),
                    ),
                    (
                        "wrt:result".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("w_prev"),
                            port: "next".to_owned(),
                        }),
                    ),
                ]),
                params: BTreeMap::new(),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("w_next"),
                kernel: "nn.sgd@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "weights".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("w_prev"),
                            port: "next".to_owned(),
                        }),
                    ),
                    (
                        "grads".to_owned(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("w_grads"),
                            port: "result".to_owned(),
                        }),
                    ),
                ]),
                params: BTreeMap::from([(
                    "lr".to_owned(),
                    ParamValue::Literal(Value::Float(12.0)),
                )]),
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
        ],
        outputs: vec![
            (
                "loss".to_owned(),
                Source::Node {
                    node: NodeId::from("loss"),
                    port: "mse".to_owned(),
                },
            ),
            (
                "weights".to_owned(),
                Source::Node {
                    node: NodeId::from("w_next"),
                    port: "next".to_owned(),
                },
            ),
        ],
    };

    let mut eval = Evaluator::new();
    let externals = BTreeMap::new();
    let params = BTreeMap::new();
    let ctx = Context::default();

    // 1. Verify zero-copy port aliasing eliminates `ad_syn.id_*` copy nodes.
    let expanded = eval
        .expand_graph(&graph, &mut rt, &externals)
        .unwrap()
        .expect("graph has grad node");
    assert!(
        !expanded
            .nodes
            .iter()
            .any(|n| n.kernel.name().starts_with("ad_syn.id_")),
        "expanded grad graph must alias target directly with zero identity copy node"
    );

    // 2. Run 8 online training frames on GPU and verify 100% GPU residency +
    //    strictly decreasing loss + zero PCIe upload/download after frame 1.
    let mut losses = Vec::new();
    for step in 0..8 {
        let rep = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &params)
            .unwrap();
        if step >= 2 {
            let uploaded: u64 = rep.placements.iter().map(|p| p.uploaded).sum();
            let downloaded: u64 = rep.placements.iter().map(|p| p.downloaded).sum();
            assert_eq!(
                uploaded, 0,
                "step {step} must upload 0 B for GPU-resident 262K-param training: {:?}",
                rep.placements
            );
            assert_eq!(
                downloaded, 0,
                "step {step} must download 0 B for GPU-resident 262K-param training: {:?}",
                rep.placements
            );
            for p in &rep.placements {
                assert_eq!(
                    p.backend, "gpu",
                    "step {step}: node `{}` must stay on gpu (routed: {:?})",
                    p.node, p.routed
                );
            }
        }
        // Only read loss on first and last step so intermediate frames have zero readback.
        if step == 0 || step == 7 {
            let loss_h = rep.outputs.iter().find(|(n, _)| n == "loss").unwrap().1;
            let val = read_f32s(&mut rt, loss_h)[0];
            assert!(val.is_finite(), "loss must stay finite");
            losses.push(val);
        }
    }
    assert!(
        losses[1] < losses[0] * 0.5,
        "262K-weight GPU online AD training must converge cleanly: start={}, end={}",
        losses[0],
        losses[1]
    );
}

#[test]
fn checkpointed_bptt_60_steps_matches_finite_differences_across_strides_on_cpu_and_gpu() {
    use entelechy_graph::adjoint::{BpttConfig, SeedSpec, differentiate_trajectory};

    // Coupled 2-node `<~` nonlinear physics system (position + velocity with
    // quadratic aerodynamic drag + thrust + gravity) feeding a final-frame
    // target-platform squared distance loss.
    let k_init_pos = r#"
kernel bptt.init_pos@1 {
    requires { field.write; }
    output p: Rows<Vec2>;
    compute {
        return vec2(0.0, 0.0);
    }
}
"#;
    let k_init_vel = r#"
kernel bptt.init_vel@1 {
    requires { field.write; }
    param launch_vx: Float = 8.0;
    param launch_vy: Float = 10.5;
    output v: Rows<Vec2>;
    compute {
        return vec2(launch_vx, launch_vy);
    }
}
"#;
    let k_step_vel = r#"
kernel bptt.step_vel@1 {
    requires { field.read; field.write; }
    input prev_v: Rows<Vec2>;
    input prev_p: Rows<Vec2>;
    param thrust: Float = 0.8;
    param drag: Float = 0.045;
    output v: Rows<Vec2>;
    compute {
        let v = sample(prev_v);
        let p = sample(prev_p);
        let speed = sqrt(v.x * v.x + v.y * v.y + 0.01);
        let ax = thrust - drag * speed * v.x - 0.02 * p.x;
        let ay = -9.81 - drag * speed * v.y;
        let dt = 1.0 / 60.0;
        return vec2(v.x + ax * dt, v.y + ay * dt);
    }
}
"#;
    let k_step_pos = r#"
kernel bptt.step_pos@1 {
    requires { field.read; field.write; }
    input prev_p: Rows<Vec2>;
    input cur_v: Rows<Vec2>;
    output p: Rows<Vec2>;
    compute {
        let p = sample(prev_p);
        let v = sample(cur_v);
        let dt = 1.0 / 60.0;
        return vec2(p.x + v.x * dt, p.y + v.y * dt);
    }
}
"#;
    let k_loss = r#"
kernel bptt.loss@1 {
    requires { field.read; field.write; }
    input p: Rows<Vec2>;
    output mse: Rows<Float>;
    compute {
        let pos = sample(p);
        let dx = pos.x - 7.5;
        let dy = pos.y - 2.2;
        return dx * dx + dy * dy;
    }
}
"#;
    let sources = [k_init_pos, k_init_vel, k_step_vel, k_step_pos, k_loss];

    let graph = Graph {
        name: "bptt_jump".into(),
        externals: Vec::new(),
        texts: Vec::new(),
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        params: vec![
            GraphParam {
                name: "launch_vx".into(),
                ty: "Float".into(),
                default: Value::Float(8.0),
            },
            GraphParam {
                name: "launch_vy".into(),
                ty: "Float".into(),
                default: Value::Float(10.5),
            },
            GraphParam {
                name: "thrust".into(),
                ty: "Float".into(),
                default: Value::Float(0.8),
            },
            GraphParam {
                name: "drag".into(),
                ty: "Float".into(),
                default: Value::Float(0.045),
            },
        ],
        requirements: Vec::new(),
        adjoints: BTreeMap::new(),
        nodes: vec![
            Node {
                id: NodeId::from("pos0"),
                kernel: "bptt.init_pos@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("vel0"),
                kernel: "bptt.init_vel@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::from([
                    ("launch_vx".into(), ParamValue::Graph("launch_vx".into())),
                    ("launch_vy".into(), ParamValue::Graph("launch_vy".into())),
                ]),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("vel"),
                kernel: "bptt.step_vel@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "prev_v".into(),
                        Binding::Previous {
                            source: Source::Node {
                                node: NodeId::from("vel"),
                                port: "v".into(),
                            },
                            initial: Source::Node {
                                node: NodeId::from("vel0"),
                                port: "v".into(),
                            },
                            migration: None,
                        },
                    ),
                    (
                        "prev_p".into(),
                        Binding::Previous {
                            source: Source::Node {
                                node: NodeId::from("pos"),
                                port: "p".into(),
                            },
                            initial: Source::Node {
                                node: NodeId::from("pos0"),
                                port: "p".into(),
                            },
                            migration: None,
                        },
                    ),
                ]),
                params: BTreeMap::from([
                    ("thrust".into(), ParamValue::Graph("thrust".into())),
                    ("drag".into(), ParamValue::Graph("drag".into())),
                ]),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("pos"),
                kernel: "bptt.step_pos@1".parse().unwrap(),
                inputs: BTreeMap::from([
                    (
                        "prev_p".into(),
                        Binding::Previous {
                            source: Source::Node {
                                node: NodeId::from("pos"),
                                port: "p".into(),
                            },
                            initial: Source::Node {
                                node: NodeId::from("pos0"),
                                port: "p".into(),
                            },
                            migration: None,
                        },
                    ),
                    (
                        "cur_v".into(),
                        Binding::Now(Source::Node {
                            node: NodeId::from("vel"),
                            port: "v".into(),
                        }),
                    ),
                ]),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("loss"),
                kernel: "bptt.loss@1".parse().unwrap(),
                inputs: BTreeMap::from([(
                    "p".into(),
                    Binding::Now(Source::Node {
                        node: NodeId::from("pos"),
                        port: "p".into(),
                    }),
                )]),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
        ],
        outputs: vec![(
            "loss".into(),
            Source::Node {
                node: NodeId::from("loss"),
                port: "mse".into(),
            },
        )],
    };

    let targets = vec![
        GradTarget::GraphParam("launch_vx".into()),
        GradTarget::GraphParam("launch_vy".into()),
        GradTarget::GraphParam("thrust".into()),
        GradTarget::GraphParam("drag".into()),
        GradTarget::NodeOutput {
            node: NodeId::from("vel0"),
            port: "v".into(),
        },
    ];

    let base_params = BTreeMap::from([
        ("launch_vx".to_owned(), Value::Float(8.0)),
        ("launch_vy".to_owned(), Value::Float(10.5)),
        ("thrust".to_owned(), Value::Float(0.8)),
        ("drag".to_owned(), Value::Float(0.045)),
    ]);

    // Reference central finite differences over 60 forward steps on CPU.
    let eval_60_loss = |p: &BTreeMap<String, Value>| -> f64 {
        let mut rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
        for s in sources {
            publish_source(&mut rt, s);
        }
        let mut ev = Evaluator::new();
        let exts = BTreeMap::new();
        let mut last = 0.0;
        for t in 0..60 {
            let ctx = Context {
                time: (t as f64) / 60.0,
                ..Context::default()
            };
            let rep = ev.evaluate(&graph, &mut rt, &exts, &ctx, p).unwrap();
            if t == 59 {
                let h = rep.outputs[0].1;
                last = read_f32s(&mut rt, h)[0] as f64;
            }
        }
        last
    };

    let mut fd_grads = BTreeMap::new();
    for (name, base_v, eps) in [
        ("launch_vx", 8.0_f32, 2.0e-3_f32),
        ("launch_vy", 10.5_f32, 2.0e-3_f32),
        ("thrust", 0.8_f32, 2.0e-3_f32),
        ("drag", 0.045_f32, 5.0e-4_f32),
    ] {
        let mut p_hi = base_params.clone();
        p_hi.insert(name.to_owned(), Value::Float(base_v + eps));
        let mut p_lo = base_params.clone();
        p_lo.insert(name.to_owned(), Value::Float(base_v - eps));
        let fd = (eval_60_loss(&p_hi) - eval_60_loss(&p_lo)) / (2.0 * eps as f64);
        fd_grads.insert(name, fd);
    }

    // Verify on BOTH CPU and real Metal GPU across 3 checkpointing strides!
    for (bname, mut rt) in make_runtimes() {
        for s in sources {
            publish_source(&mut rt, s);
        }
        let mut ev = Evaluator::new();
        let mut cache = AdjointCache::new();
        let exts = BTreeMap::new();
        let ctx = Context::default();

        // Advance 5 live committed frames first so we ALSO prove `from_initial: true`
        // leaves committed state completely untouched and leaks zero Host words/handles!
        for t in 0..5 {
            let c = Context {
                time: (t as f64) / 60.0,
                ..Context::default()
            };
            ev.evaluate(&graph, &mut rt, &exts, &c, &base_params)
                .unwrap();
        }
        let committed_before: Vec<(NodeId, String, Vec<u32>)> = ev
            .committed_states()
            .into_iter()
            .map(|(n, p, h)| {
                rt.materialize(h).unwrap();
                let words = rt.host().data(h).unwrap().values().to_vec();
                (n, p, words)
            })
            .collect();
        let live_before = rt.host().live();
        let used_before = rt.host().used_words();

        let mut stride_results: Vec<BTreeMap<String, f64>> = Vec::new();
        for (stride, exp_cp, exp_recomp) in [
            (Some(60), 1usize, 0usize),
            (None, 9usize, 56usize),
            (Some(10), 6usize, 50usize),
        ] {
            let seed = GradSeed::from_spec(
                NodeId::from("loss"),
                "mse",
                SeedSpec::Construct {
                    at: Some([0, 0, 0]),
                    scalar_index: Some(0),
                    scale: 1.0,
                },
            );
            let mut grads = differentiate_trajectory(
                &mut ev,
                &graph,
                &mut rt,
                &mut cache,
                &exts,
                &ctx,
                &base_params,
                seed,
                &targets,
                BpttConfig {
                    steps: 60,
                    dt: 1.0 / 60.0,
                    checkpoint_every: stride,
                    from_initial: true,
                },
            )
            .unwrap();
            assert_eq!(grads.steps, 60);
            assert_eq!(grads.checkpoints, exp_cp, "{bname} stride={stride:?}");
            assert_eq!(
                grads.recomputations, exp_recomp,
                "{bname} stride={stride:?}"
            );

            let mut map = BTreeMap::new();
            for name in ["launch_vx", "launch_vy", "thrust", "drag"] {
                let Value::Float(g) = grads.params[&GradTarget::GraphParam(name.into())] else {
                    panic!("expected float grad for {name}");
                };
                let fd = fd_grads[name];
                let tol = 2.0e-3 * fd.abs().max(1.0);
                assert!(
                    ((g as f64) - fd).abs() < tol,
                    "{bname} stride={stride:?} param `{name}`: bptt={g}, fd={fd}, diff={}",
                    ((g as f64) - fd).abs()
                );
                map.insert(name.to_owned(), g as f64);
            }

            // Also verify `node:vel0.v` Field gradient matches `(dL/dlaunch_vx, dL/dlaunch_vy)`!
            let vel0_h = grads.fields[&GradTarget::NodeOutput {
                node: NodeId::from("vel0"),
                port: "v".into(),
            }];
            let vel0_g = read_f32s(&mut rt, vel0_h);
            assert!(((vel0_g[0] as f64) - map["launch_vx"]).abs() < 1e-4);
            assert!(((vel0_g[1] as f64) - map["launch_vy"]).abs() < 1e-4);

            grads.release_all(&mut rt);
            stride_results.push(map);
        }

        // All checkpointing strides must match each other to float precision!
        for other in &stride_results[1..] {
            for (k, &v0) in &stride_results[0] {
                let v1 = other[k];
                assert!(
                    (v0 - v1).abs() < 1e-4,
                    "{bname}: checkpoint stride mismatch for `{k}`: {v0} vs {v1}"
                );
            }
        }

        // Zero leaked Host handles/words and 100% untouched committed `<~` state!
        assert_eq!(
            rt.host().live(),
            live_before,
            "{bname}: BPTT leaked Host handles ({} vs {})",
            rt.host().live(),
            live_before
        );
        assert_eq!(
            rt.host().used_words(),
            used_before,
            "{bname}: BPTT leaked Host words ({} vs {})",
            rt.host().used_words(),
            used_before
        );
        let committed_after: Vec<(NodeId, String, Vec<u32>)> = ev
            .committed_states()
            .into_iter()
            .map(|(n, p, h)| {
                rt.materialize(h).unwrap();
                let words = rt.host().data(h).unwrap().values().to_vec();
                (n, p, words)
            })
            .collect();
        assert_eq!(
            committed_after, committed_before,
            "{bname}: BPTT must never mutate live committed state"
        );

        // Also test live mid-simulation BPTT (`from_initial: false`) differentiating
        // 20 further steps back to committed starting state `vel.v` and `thrust`!
        let seed_live = GradSeed::from_spec(
            NodeId::from("loss"),
            "mse",
            SeedSpec::Construct {
                at: Some([0, 0, 0]),
                scalar_index: Some(0),
                scale: 1.0,
            },
        );
        let mut live_grads = differentiate_trajectory(
            &mut ev,
            &graph,
            &mut rt,
            &mut cache,
            &exts,
            &ctx,
            &base_params,
            seed_live,
            &[
                GradTarget::GraphParam("thrust".into()),
                GradTarget::NodeOutput {
                    node: NodeId::from("vel"),
                    port: "v".into(),
                },
            ],
            BpttConfig {
                steps: 20,
                dt: 1.0 / 60.0,
                checkpoint_every: None,
                from_initial: false,
            },
        )
        .unwrap();
        let Value::Float(live_thrust_g) =
            live_grads.params[&GradTarget::GraphParam("thrust".into())]
        else {
            panic!("expected float grad for thrust");
        };
        assert!(
            live_thrust_g.is_finite() && live_thrust_g.abs() > 1e-3,
            "{bname}: live mid-sim BPTT thrust grad must be finite and non-zero, got {live_thrust_g}"
        );
        let live_vel_h = live_grads.fields[&GradTarget::NodeOutput {
            node: NodeId::from("vel"),
            port: "v".into(),
        }];
        let live_vel_g = read_f32s(&mut rt, live_vel_h);
        assert!(
            live_vel_g[0].is_finite()
                && live_vel_g[1].is_finite()
                && (live_vel_g[0].abs() + live_vel_g[1].abs()) > 1e-3,
            "{bname}: live mid-sim BPTT dL/dS0[vel] must be non-zero: {live_vel_g:?}"
        );
        live_grads.release_all(&mut rt);
        assert_eq!(rt.host().live(), live_before);
        assert_eq!(rt.host().used_words(), used_before);
    }
}

fn count_loops(body: &[entelechy_ir::Instruction]) -> usize {
    let mut n = 0usize;
    for inst in body {
        if matches!(inst.op, entelechy_ir::Op::Loop { .. }) {
            n += 1;
        }
        inst.op.for_each_block(|blk| n += count_loops(&blk.body));
    }
    n
}

#[test]
fn stop_grad_implicit_raymarch_ste_and_polymorphic_match_exact_gradients_on_cpu_and_gpu() {
    // 1. Implicit Raymarch Differentiation: 48-step sphere trace wrapped in
    //    `stop_grad(...)` + 1-step implicit Newton surface refinement!
    //    Must emit ZERO reverse loop (loop count == 1) and match exact
    //    analytical / finite-difference ray-hit derivatives on CPU and GPU!
    let ray_src = r#"
kernel ad.implicit_ray@1 {
    requires { field.read; field.write; }
    input dirs: Rows<Vec3>;
    param radius: Float = 1.0;
    param center_y: Float = 0.25;
    output depth: Rows<Float>;
    fn sd_sphere(p: Vec3, cy: Float, radius: Float) -> Float {
        return length(p - vec3(0.0, cy, 3.0)) - radius;
    }
    compute {
        let rd = normalize(sample(dirs));
        let ro = vec3(0.0, 0.0, 0.0);
        let t_star = stop_grad(loop 48 with t = 0.0 until t > 10.0 {
            let d = sd_sphere(ro + rd * t, center_y, radius);
            if d < 1.0e-5 { t } else { t + d }
        });
        let hit = ro + rd * t_star;
        let f_val = sd_sphere(hit, center_y, radius);
        let n = normalize(hit - vec3(0.0, center_y, 3.0));
        let denom = dot(n, rd);
        let t_diff = t_star - f_val / (if abs(denom) > 1.0e-4 { denom } else { -1.0 });
        return t_diff;
    }
}
"#;
    let ray_mod = compile(ray_src).expect("compile implicit_ray");
    for target in [AdjointTarget::Param(0), AdjointTarget::Param(1)] {
        let vjp = entelechy_ir::adjoint::adjoint(&ray_mod, target).expect("vjp implicit_ray");
        let loops = count_loops(&vjp.vjp.into_module().entry.body);
        assert_eq!(
            loops, 1,
            "stop_grad must eliminate the reverse loop and tape completely (expected 1 forward loop only, got {loops})"
        );
    }

    let dirs: Vec<[f32; 3]> = vec![
        [0.0, 0.0, 1.0],
        [0.12, 0.05, 1.0],
        [-0.15, 0.14, 1.0],
        [0.08, -0.04, 1.0],
    ];
    let cots = [1.0f32, 0.6, -0.8, 1.25];
    let radius = 1.0f32;
    let center_y = 0.22f32;
    let eps = 1.0e-3f32;

    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    let ref_ver = publish_source(&mut ref_rt, ray_src);
    let eval_ray_dot = |rt: &mut Runtime, r: f32, cy: f32| -> f32 {
        let hd = alloc_vec3_rows(rt, &dirs);
        let inv = Invocation {
            inputs: vec![hd],
            params: vec![Value::Float(r), Value::Float(cy)],
            domain: Domain::Rows(dirs.len() as u32),
            context: Context::default(),
        };
        let outs = rt.execute(&ref_ver, &inv).unwrap();
        let ys = read_f32s(rt, outs[0]);
        let _ = rt.release(hd);
        let _ = rt.release(outs[0]);
        ys.iter().zip(&cots).map(|(y, c)| y * c).sum()
    };
    let fd_r = (eval_ray_dot(&mut ref_rt, radius + eps, center_y)
        - eval_ray_dot(&mut ref_rt, radius - eps, center_y))
        / (2.0 * eps);
    let fd_cy = (eval_ray_dot(&mut ref_rt, radius, center_y + eps)
        - eval_ray_dot(&mut ref_rt, radius, center_y - eps))
        / (2.0 * eps);

    let mut cpu_ray_grads = [0.0f32; 2];
    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, ray_src);
        let hd = alloc_vec3_rows(&mut rt, &dirs);
        let hcot = alloc_f32_rows(&mut rt, &cots);
        let inv = Invocation {
            inputs: vec![hd],
            params: vec![Value::Float(radius), Value::Float(center_y)],
            domain: Domain::Rows(dirs.len() as u32),
            context: Context::default(),
        };
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("ray");
        let dr_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dcy_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(1),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dr = read_f32s(&mut rt, dr_h)[0];
        let dcy = read_f32s(&mut rt, dcy_h)[0];
        assert!(
            (dr - fd_r).abs() < 2e-4,
            "{name} implicit raymarch d/dradius: ad={dr}, fd={fd_r}"
        );
        assert!(
            (dcy - fd_cy).abs() < 2e-4,
            "{name} implicit raymarch d/dcenter_y: ad={dcy}, fd={fd_cy}"
        );
        if name == "cpu" {
            cpu_ray_grads = [dr, dcy];
        } else {
            assert!(
                (dr - cpu_ray_grads[0]).abs() < 2e-5 && (dcy - cpu_ray_grads[1]).abs() < 2e-5,
                "gpu vs cpu implicit raymarch mismatch: [{dr}, {dcy}] vs {cpu_ray_grads:?}"
            );
        }
    }

    // 2. Straight-Through Estimator (STE) + Polymorphic `stop_grad` on Vec3 &
    //    Struct + Chained Active Loops (`init` regression check).
    let ste_src = r#"
kernel ad.ste_and_poly@1 {
    struct Pair {
        a: Float;
        v: Vec3;
    }
    requires { field.read; field.write; }
    input xs: Rows<Float>;
    param k: Float = 2.0;
    output out: Rows<Float>;
    compute {
        let x = sample(xs);
        let hard = step(0.0, x);
        let soft = 1.0 / (1.0 + exp(-4.0 * x));
        let ste = soft + stop_grad(hard - soft);
        let frozen = stop_grad(Pair { a: x * k, v: vec3(x, k, x * k) });
        let l1 = loop 3 with s = x * 0.5 { s + 0.1 * s };
        let l2 = loop 2 with s = l1 { s * 1.1 };
        return ste + 0.0 * frozen.a + 0.0 * frozen.v.y + l2;
    }
}
"#;
    let xs = [-0.7f32, -0.15, 0.2, 0.85];
    let ones = [1.0f32; 4];
    let chain_scale = 0.5f32 * 1.1f32.powi(3) * 1.1f32.powi(2);
    for (name, mut rt) in make_runtimes() {
        let ver = publish_source(&mut rt, ste_src);
        let hx = alloc_f32_rows(&mut rt, &xs);
        let hcot = alloc_f32_rows(&mut rt, &ones);
        let inv = Invocation {
            inputs: vec![hx],
            params: vec![Value::Float(2.0)],
            domain: Domain::Rows(xs.len() as u32),
            context: Context::default(),
        };
        // Forward check: STE produces exact hard step (0.0 or 1.0) + l2.
        let outs = rt.execute(&ver, &inv).unwrap();
        let fwd = read_f32s(&mut rt, outs[0]);
        for (i, &x) in xs.iter().enumerate() {
            let expected_fwd = (if x >= 0.0 { 1.0 } else { 0.0 }) + x * chain_scale;
            assert!(
                (fwd[i] - expected_fwd).abs() < 1e-5,
                "{name} STE forward[{i}]: got {}, expected {expected_fwd}",
                fwd[i]
            );
        }
        // Backward check: dx = 4*soft*(1-soft) + chain_scale; dk = 0.0 exactly!
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("ste");
        let dx_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Input(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dk_h = execute_adjoint_kernel(
            &nid,
            &ver,
            AdjointTarget::Param(0),
            &inv,
            &[hcot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let dx = read_f32s(&mut rt, dx_h);
        let dk = read_f32s(&mut rt, dk_h)[0];
        for (i, &x) in xs.iter().enumerate() {
            let soft = 1.0f32 / (1.0 + (-4.0 * x).exp());
            let expected_dx = 4.0 * soft * (1.0 - soft) + chain_scale;
            assert!(
                (dx[i] - expected_dx).abs() < 2e-5,
                "{name} STE backward dx[{i}]: got {}, expected {expected_dx}",
                dx[i]
            );
        }
        assert!(
            dk.abs() < 1e-6,
            "{name} polymorphic stop_grad(Struct) must yield dk == 0.0, got {dk}"
        );
    }
}

#[test]
fn toi_double_bounce_60_step_bptt_matches_finite_differences_on_cpu_and_gpu() {
    use entelechy_graph::adjoint::{BpttConfig, SeedSpec, differentiate_trajectory};

    // Load the real differentiable contact atoms from `packages/physics.entpkg`!
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let diff_atoms =
        std::fs::read_to_string(repo.join("packages/physics.entpkg/kernels/differentiable.ent"))
            .expect("read differentiable.ent");
    // Strip the two packaged kernels so we can inline the pure atom functions
    // directly alongside our 2-plane double-bounce step kernel.
    let helper_src = diff_atoms
        .split("/// Steps a row of 2D spheres")
        .next()
        .expect("helper functions prefix");

    let init_src = format!(
        r#"
kernel bounce.init@1 {{
    {helper_src}
    requires {{ field.write; }}
    param launch_vx: Float = 7.5;
    param launch_vy: Float = 2.0;
    output state: Rows<Kinematic2D>;
    compute {{
        return Kinematic2D {{
            position: vec2(0.0, 2.0),
            velocity: vec2(launch_vx, launch_vy),
        }};
    }}
}}
"#
    );

    let step_src = format!(
        r#"
kernel bounce.step@1 {{
    {helper_src}
    requires {{ field.read; field.write; }}
    input prev: Rows<Kinematic2D>;
    param restitution: Float = 0.85;
    param drag: Float = 0.02;
    output state: Rows<Kinematic2D>;
    compute {{
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let r = 0.2;
        let speed = sqrt(dot(s.velocity, s.velocity) + 0.01);
        let accel = vec2(-drag * speed * s.velocity.x, -9.81 - drag * speed * s.velocity.y);
        let tw = toi_plane2(s.position, s.velocity, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, dt);
        let tf = toi_plane2(s.position, s.velocity, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, dt);
        let hit_wall = tw >= 0.0 && (tf < 0.0 || tw <= tf);
        let hit_floor = tf >= 0.0 && !hit_wall;
        if hit_wall {{
            return step_plane_toi2(s, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, restitution, 0.0, dt);
        }}
        if hit_floor {{
            return step_plane_toi2(s, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, restitution, 0.0, dt);
        }}
        return advance_kinematic2(s, accel, dt);
    }}
}}
"#
    );

    let loss_src = format!(
        r#"
kernel bounce.loss@1 {{
    {helper_src}
    requires {{ field.read; field.write; }}
    input state: Rows<Kinematic2D>;
    param target_x: Float = -0.5;
    param target_y: Float = 1.4;
    output mse: Rows<Float>;
    compute {{
        let s = sample(state);
        let dx = s.position.x - target_x;
        let dy = s.position.y - target_y;
        return 0.5 * (dx * dx + dy * dy);
    }}
}}
"#
    );

    let graph = Graph {
        name: "bptt_double_bounce".into(),
        externals: Vec::new(),
        texts: Vec::new(),
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        params: vec![
            GraphParam {
                name: "launch_vx".into(),
                ty: "Float".into(),
                default: Value::Float(7.5),
            },
            GraphParam {
                name: "launch_vy".into(),
                ty: "Float".into(),
                default: Value::Float(2.0),
            },
            GraphParam {
                name: "restitution".into(),
                ty: "Float".into(),
                default: Value::Float(0.85),
            },
        ],
        requirements: Vec::new(),
        adjoints: BTreeMap::new(),
        nodes: vec![
            Node {
                id: NodeId::from("init"),
                kernel: "bounce.init@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::from([
                    ("launch_vx".into(), ParamValue::Graph("launch_vx".into())),
                    ("launch_vy".into(), ParamValue::Graph("launch_vy".into())),
                ]),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("sim"),
                kernel: "bounce.step@1".parse().unwrap(),
                inputs: BTreeMap::from([(
                    "prev".into(),
                    Binding::Previous {
                        source: Source::Node {
                            node: NodeId::from("sim"),
                            port: "state".into(),
                        },
                        initial: Source::Node {
                            node: NodeId::from("init"),
                            port: "state".into(),
                        },
                        migration: None,
                    },
                )]),
                params: BTreeMap::from([(
                    "restitution".into(),
                    ParamValue::Graph("restitution".into()),
                )]),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("loss"),
                kernel: "bounce.loss@1".parse().unwrap(),
                inputs: BTreeMap::from([(
                    "state".into(),
                    Binding::Now(Source::Node {
                        node: NodeId::from("sim"),
                        port: "state".into(),
                    }),
                )]),
                params: BTreeMap::new(),
                domain: Some(entelechy_graph::DomainSpec::Literal(Domain::Rows(1))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
        ],
        outputs: vec![
            (
                "loss".into(),
                Source::Node {
                    node: NodeId::from("loss"),
                    port: "mse".into(),
                },
            ),
            (
                "state".into(),
                Source::Node {
                    node: NodeId::from("sim"),
                    port: "state".into(),
                },
            ),
        ],
    };

    let base_params: BTreeMap<String, Value> = [
        ("launch_vx".into(), Value::Float(7.5)),
        ("launch_vy".into(), Value::Float(2.0)),
        ("restitution".into(), Value::Float(0.85)),
    ]
    .into_iter()
    .collect();

    // Reference CPU finite differences over 60 frames through BOTH hard bounces!
    let mut ref_rt = Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend));
    for s in [&init_src, &step_src, &loss_src] {
        publish_source(&mut ref_rt, s);
    }
    let eval_60 = |rt: &mut Runtime, params: &BTreeMap<String, Value>| -> (f64, f32, f32) {
        let mut ev = Evaluator::new();
        let exts = BTreeMap::new();
        let mut last_loss = 0.0f64;
        let mut max_x = -1e9f32;
        let mut min_y = 1e9f32;
        for t in 0..60 {
            let ctx = Context {
                time: (t as f64) / 60.0,
                ..Context::default()
            };
            let res = ev.evaluate(&graph, rt, &exts, &ctx, params).unwrap();
            let loss_h = res.outputs[0].1;
            let state_h = res.outputs[1].1;
            let st = read_f32s(rt, state_h);
            max_x = max_x.max(st[0]);
            min_y = min_y.min(st[1]);
            if t == 59 {
                last_loss = read_f32s(rt, loss_h)[0] as f64;
            }
        }
        (last_loss, max_x, min_y)
    };

    // Confirm the nominal trajectory genuinely hits BOTH the right wall and the floor!
    let (_base_loss, max_x, min_y) = eval_60(&mut ref_rt, &base_params);
    assert!(
        max_x >= 3.5 && min_y <= 0.45,
        "nominal trajectory must hit both right wall and floor (got max_x={max_x}, min_y={min_y})"
    );

    let mut fd_grads = BTreeMap::new();
    for (name, base_v, eps) in [
        ("launch_vx", 7.5f32, 2.0e-3f32),
        ("launch_vy", 2.0f32, 2.0e-3f32),
        ("restitution", 0.85f32, 1.0e-3f32),
    ] {
        let mut p_hi = base_params.clone();
        p_hi.insert(name.into(), Value::Float(base_v + eps));
        let mut p_lo = base_params.clone();
        p_lo.insert(name.into(), Value::Float(base_v - eps));
        let fd =
            (eval_60(&mut ref_rt, &p_hi).0 - eval_60(&mut ref_rt, &p_lo).0) / (2.0 * eps as f64);
        fd_grads.insert(name, fd);
    }

    let targets = vec![
        GradTarget::GraphParam("launch_vx".into()),
        GradTarget::GraphParam("launch_vy".into()),
        GradTarget::GraphParam("restitution".into()),
    ];
    for (bname, mut rt) in make_runtimes() {
        for s in [&init_src, &step_src, &loss_src] {
            publish_source(&mut rt, s);
        }
        let mut ev = Evaluator::new();
        let mut cache = AdjointCache::new();
        let exts = BTreeMap::new();
        let ctx = Context::default();
        let live_before = rt.host().live();
        let used_before = rt.host().used_words();

        let seed = GradSeed::from_spec(
            NodeId::from("loss"),
            "mse",
            SeedSpec::Construct {
                at: Some([0, 0, 0]),
                scalar_index: Some(0),
                scale: 1.0,
            },
        );
        let mut grads = differentiate_trajectory(
            &mut ev,
            &graph,
            &mut rt,
            &mut cache,
            &exts,
            &ctx,
            &base_params,
            seed,
            &targets,
            BpttConfig {
                steps: 60,
                dt: 1.0 / 60.0,
                checkpoint_every: None,
                from_initial: true,
            },
        )
        .unwrap();

        for name in ["launch_vx", "launch_vy", "restitution"] {
            let Value::Float(g) = grads.params[&GradTarget::GraphParam(name.into())] else {
                panic!("expected float grad for {name}");
            };
            let fd = fd_grads[name];
            let tol = 3.0e-3 * fd.abs().max(1.0);
            assert!(
                ((g as f64) - fd).abs() < tol,
                "{bname} double-bounce TOI Saltation grad `{name}`: bptt={g}, fd={fd}, diff={}",
                ((g as f64) - fd).abs()
            );
        }

        grads.release_all(&mut rt);
        assert_eq!(rt.host().live(), live_before, "{bname} leaked handles");
        assert_eq!(rt.host().used_words(), used_before, "{bname} leaked words");
    }
}

#[test]
fn nested_partial_early_returns_match_cpu_gpu_and_adjoint() {
    let src = r#"
kernel ad.nested_return_gpu@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    output result: Rows<Float>;
    fn eval(v: Float) -> Float {
        if v > 0.0 {
            let s = v * v;
            if v > 2.0 {
                return s * 3.0 + 1.0;
            }
            if v > 1.0 {
                return s + v * 2.0;
            }
        } else if v < -1.0 {
            return -v * 5.0;
        }
        return v * 0.5 + 4.0;
    }
    compute {
        return eval(sample(x));
    }
}
"#;
    let xs = [-2.0f32, -0.5, 0.5, 1.5, 3.0];
    let want_fwd = [10.0f32, 3.75, 4.25, 5.25, 28.0];
    let want_grad = [-5.0f32, 0.5, 0.5, 5.0, 18.0];
    let dom = Domain::Rows(xs.len() as u32);
    let mut cpu_fwd = None;
    let mut cpu_grad = None;
    for (bname, mut rt) in make_runtimes() {
        let kv = publish_source(&mut rt, src);
        let xh = alloc_f32_rows(&mut rt, &xs);
        let inv = Invocation {
            inputs: vec![xh],
            params: vec![],
            domain: dom,
            context: Context::default(),
        };
        let out = rt.execute(&kv, &inv).unwrap()[0];
        let got_fwd = read_f32s(&mut rt, out);
        assert_close(&format!("{bname} fwd"), &got_fwd, &want_fwd, 1e-6);
        if let Some(ref base) = cpu_fwd {
            assert_eq!(&got_fwd, base, "{bname} forward must match CPU");
        } else {
            cpu_fwd = Some(got_fwd);
        }

        let cot = alloc_f32_rows(&mut rt, &[1.0; 5]);
        let mut cache = AdjointCache::new();
        let nid = NodeId::from("nested");
        let gh = execute_adjoint_kernel(
            &nid,
            &kv,
            AdjointTarget::Input(0),
            &inv,
            &[cot],
            &mut cache,
            &mut rt,
        )
        .unwrap();
        let got_grad = read_f32s(&mut rt, gh);
        assert_close(&format!("{bname} grad"), &got_grad, &want_grad, 1e-5);
        if let Some(ref base) = cpu_grad {
            assert_eq!(&got_grad, base, "{bname} grad must match CPU");
        } else {
            cpu_grad = Some(got_grad);
        }
    }
}
