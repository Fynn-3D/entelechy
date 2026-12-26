//! Ultimate 4-Peak Integration Suite across CPU, Cranelift JIT, and Metal GPU:
//! - Peak 4: `.safetensors` (`f16` narrow GPU weights) + binary `.ply` 3DGS
//!   import straight into one GPU-resident Typed Field `.esn` scene alongside
//!   Instant-NGP HashGrid, 3D Gaussian Splatting with symbolic depth occlusion,
//!   and real-time policy MLP inference.
//! - Peak 1: native `.esn` reverse-mode `grad` training the GPU Instant-NGP
//!   hash grid live inside `<~` with zero hand-written derivatives.
//! - Peak 2: zero-copy CoW parallel `universe` branching competing two neural
//!   learning-rate universes simultaneously and atomically merging the winner.
//! - Peak 3: compile-time `prove` certifying exact energy conservation on the
//!   symbolic skeleton, E-Graph optimization, and hybrid `solve` coupling
//!   symbolic bounds with live scene outputs.
//! - Standalone `.bundle` export & self-training playback of
//!   `examples/neuro-symbolic/scene.esn`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use entelechy_abi::Value;
use entelechy_import::ply::{self, Gaussian3D, PlyOptions};
use entelechy_import::safetensors::{self, SafeTensorsOptions};
use entelechy_kernel::{Context, KernelId};
use entelechy_session::bundle::Bundle;
use entelechy_session::{
    Limits, ProofAssumptions, RewriteMode, SaturateLimits, Session, SessionSolveRequest,
    SolveStatus, Wait,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Formats a filesystem path for an `.esn` double-quoted `use "..."` literal
/// across platforms (strips Windows verbatim `\\?\` prefix and uses `/`).
fn esn_path(path: &Path) -> String {
    let text = path.to_string_lossy();
    text.strip_prefix(r"\\?\")
        .unwrap_or(&text)
        .replace('\\', "/")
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

#[test]
fn imported_f16_safetensors_and_3dgs_ply_execute_on_all_three_backends() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-four-peaks-assets-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Author and import a real `.safetensors` archive containing a 386-weight
    //    4->16->16->2 real-time policy MLP packed into narrow `Float as f16`!
    let mut policy_w = vec![0.0f32; 386];
    policy_w[0] = 1.0; // Layer 1 unit 0 reads obs.x
    policy_w[80] = 1.0; // Layer 2 unit 0 reads a0.x
    policy_w[352] = 1.0; // Action 0 reads b0.x -> tanh(tanh(tanh(obs.x)))
    policy_w[385] = 0.5; // Action 1 bias = 0.5 -> tanh(0.5)
    let st_bytes = safetensors::encode_f32(&[("policy.weights", &[386], &policy_w)]);
    let st_path = dir.join("brain.safetensors");
    std::fs::write(&st_path, &st_bytes).unwrap();
    let st_imp = safetensors::import(
        &st_path,
        &dir,
        SafeTensorsOptions {
            f16_storage: true,
            split: false,
        },
    )
    .expect("import f16 safetensors");
    assert!(st_imp.f16_storage);
    assert_eq!(st_imp.total_elements, 386);

    // 2. Author and import a real binary 3DGS `.ply` cloud with one front crimson
    //    splat (z = 3.0) and one back blue splat (z = 6.0, behind symbolic wall at z = 4.0).
    let splats = vec![
        Gaussian3D {
            pos: [0.0, 0.0, 0.0],
            opacity: 0.9,
            scale: [0.25, 0.25, 0.25],
            rot: [0.0, 0.0, 0.0, 1.0],
            color: [0.95, 0.1, 0.05],
        },
        Gaussian3D {
            pos: [0.0, 0.0, -3.0],
            opacity: 0.95,
            scale: [0.5, 0.5, 0.5],
            rot: [0.0, 0.0, 0.0, 1.0],
            color: [0.0, 0.2, 1.0],
        },
    ];
    let ply_bytes = ply::encode_binary_le(&splats);
    let ply_path = dir.join("aura.ply");
    std::fs::write(&ply_path, &ply_bytes).unwrap();
    let ply_imp = ply::import(&ply_path, &dir, PlyOptions::default()).expect("import 3dgs ply");
    assert_eq!(ply_imp.count, 2);

    // 3. Build a unified `.esn` scene reading BOTH imported `.field` assets straight
    //    into GPU-resident Typed Fields alongside symbolic depth occlusion!
    let neural_pkg = repo_root()
        .join("packages/neural.entpkg")
        .canonicalize()
        .unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        format!(
            r#"
use "{}";

input brain_f16: Rows<Float as f16> = "brain.weights.field";
input cloud: Rows<Gaussian3D> = "aura.splats.field";

node brain: kernel {{
    requires {{ field.read; field.write; }}
    input raw: Rows<Float as f16> <- brain_f16;
    output weights: Rows<Float>;
    compute {{ return sample(raw); }}
}}

node obs: kernel {{
    requires {{ field.write; }}
    output result: Rows<Vec4>;
    domain = 1;
    compute {{ return vec4(1.0, 0.0, 0.0, 0.0); }}
}}

node actions: neural.policy_eval4_2@1 {{
    observations <- obs.result;
    weights <- brain.weights;
}}

node proj: neural.splat_project@1 {{
    splats <- cloud;
    cam_pos = vec3(0.0, 0.0, 3.0);
    focal = vec2(32.0, 32.0);
    viewport = vec2(32.0, 32.0);
}}

node sym_wall: kernel {{
    requires {{ field.write; }}
    output color: Grid<Vec4>;
    output depth: Grid<Float>;
    domain = vec2(32, 32);
    compute {{
        return {{
            color: vec4(0.0, 0.0, 0.0, 1.0),
            depth: 4.0,
        }};
    }}
}}

node img: neural.splat_composite@1 {{
    background <- sym_wall.color;
    scene_depth <- sym_wall.depth;
    projected <- proj.projected;
    max_splats = 8;
}}

output actions <- actions.actions;
output img <- img.image;
"#,
            esn_path(&neural_pkg)
        ),
    )
    .unwrap();

    for backend in ["cpu", "jit", "gpu"] {
        let Ok(runtime) = Session::runtime_for(backend, Limits::default()) else {
            continue;
        };
        let mut session = Session::open_with(&scene_path, None, runtime);
        let events = session.sync();
        assert!(
            session.graph().is_some(),
            "{backend}: unified imported neuro-symbolic scene must load: {events:?}"
        );
        session.evaluate(&Context::default()).expect("evaluate");

        // Verify f16 `.safetensors` weights evaluated through `neural.policy_eval4_2@1`.
        let act = read_f32s(&mut session, "actions");
        assert!(
            (act[0] - 0.56665).abs() < 2e-3 && (act[1] - 0.46212).abs() < 2e-3,
            "{backend}: imported f16 safetensors policy mismatch: {act:?}"
        );

        // Verify imported `.ply` 3DGS splat at center (16, 16) shows bright red
        // while back blue splat (z = 6.0 > 4.0) is occluded by symbolic wall!
        let pixels = read_f32s(&mut session, "img");
        let idx = (16 * 32 + 16) * 4;
        let (r, b) = (pixels[idx], pixels[idx + 2]);
        assert!(
            r > 0.75 && b < 0.15,
            "{backend}: imported 3DGS PLY occlusion mismatch at center: r={r}, b={b}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn four_peaks_complete_synergy_and_standalone_bundle_on_three_backends() {
    let scene_path = repo_root().join("examples/neuro-symbolic/scene.esn");
    let ctx = Context {
        window: [64.0, 36.0],
        scale: 1.0,
        ..Context::default()
    };

    for backend in ["cpu", "jit", "gpu"] {
        let Ok(runtime) = Session::runtime_for(backend, Limits::default()) else {
            continue;
        };
        let mut session = Session::open_with(&scene_path, None, runtime);
        let events = session.sync();
        assert!(
            session.graph().is_some(),
            "{backend}: examples/neuro-symbolic must load cleanly: {events:?}"
        );

        // ── Peak 3: Compile-Time Proof-Carrying Law & E-Graph Check ──────────
        let energy_id: KernelId = "ns.energy_transfer@1".parse().unwrap();
        let cert = session
            .prove_kernel(
                &energy_id,
                &ProofAssumptions::default(),
                &["next.core + next.halo == prev.core + prev.halo".to_owned()],
                SaturateLimits::default(),
            )
            .expect("prove energy conservation");
        assert!(cert.no_div_zero.is_proved(), "{backend}: {cert:?}");
        assert!(cert.finite_output.is_proved(), "{backend}: {cert:?}");
        assert!(
            cert.invariants[0].verdict.is_proved(),
            "{backend}: symbolic skeleton must prove exact energy conservation: {cert:?}"
        );

        let opt = session
            .optimize_kernel_egraph(
                &energy_id,
                RewriteMode::Exact,
                SaturateLimits::default(),
                false,
            )
            .expect("egraph exact check");
        assert!(opt.equivalence.verdict.is_proved());

        // ── Peak 1 + Peak 2 + Peak 4: Parallel CoW Multiverse Neural Evolution ──
        session.evaluate(&ctx).expect("root frame 0");
        let root_loss = read_f32s(&mut session, "loss")[0];
        assert!(
            root_loss > 0.04,
            "{backend}: initial Instant-NGP loss should start high, got {root_loss}"
        );
        session
            .universe_commit(Some("root".into()))
            .expect("commit root");

        // Fork two competing neural training universes sharing CoW root memory!
        let gentle_params = BTreeMap::from([("lr".into(), Value::Float(0.015))]);
        session
            .universe_fork("gentle_lr", None, None, Some(&gentle_params), true)
            .expect("fork gentle_lr");
        session
            .universe_step(
                Some("gentle_lr"),
                24,
                Some(1.0 / 60.0),
                None,
                None,
                None,
                true,
            )
            .expect("step gentle_lr");
        let gentle_loss = read_f32s(&mut session, "loss")[0];

        let turbo_params = BTreeMap::from([("lr".into(), Value::Float(0.14))]);
        session
            .universe_fork("turbo_lr", Some("main"), None, Some(&turbo_params), true)
            .expect("fork turbo_lr");
        session
            .universe_step(
                Some("turbo_lr"),
                24,
                Some(1.0 / 60.0),
                None,
                None,
                None,
                true,
            )
            .expect("step turbo_lr");
        let turbo_loss = read_f32s(&mut session, "loss")[0];

        assert!(
            turbo_loss < gentle_loss && turbo_loss < 0.008,
            "{backend}: turbo_lr Instant-NGP universe must beat gentle_lr (turbo={turbo_loss}, gentle={gentle_loss})"
        );

        let diff = session
            .universe_diff(Some("gentle_lr"), Some("turbo_lr"))
            .expect("diff universes");
        assert!(
            !diff.states_diverged.is_empty(),
            "{backend}: trained neural Adam states must diverge between universes"
        );

        // Atomically merge the winning trained Instant-NGP universe into `main`!
        session
            .universe_merge("turbo_lr", Some("main"), None, true)
            .expect("merge winner into main");
        session.evaluate(&ctx).expect("evaluate merged main");
        let merged_loss = read_f32s(&mut session, "loss")[0];
        assert!(
            merged_loss < 0.006,
            "{backend}: merged main must retain winning neural weights (loss={merged_loss})"
        );

        // ── Peak 3: Hybrid Constraint Solve on the Live Neuro-Symbolic Scene ──
        let solved = session
            .solve_constraints(
                &ctx,
                &SessionSolveRequest {
                    constraints: vec![
                        "orbit_radius >= 1.25".into(),
                        "orbit_radius <= 1.35".into(),
                        "output(energy.core) == 6.25".into(),
                    ],
                    apply: true,
                    tolerance: 1e-4,
                    ..Default::default()
                },
            )
            .expect("solve constraints on neuro-symbolic scene");
        assert_eq!(
            solved.result.status,
            SolveStatus::Solved,
            "{backend}: constraint solve failed: {solved:?}"
        );
        let r_solved = solved.result.values["orbit_radius"];
        assert!(
            (1.249..=1.351).contains(&r_solved),
            "{backend}: solved orbit_radius out of bounds: {r_solved}"
        );
    }

    // ── Standalone `.bundle` Export & Self-Training Playback ─────────────────
    let packer_rt = Session::runtime_for("cpu", Limits::default()).unwrap();
    let mut packer = Session::open_with(&scene_path, None, packer_rt);
    packer.sync();
    let bundle = packer
        .bundle_with_fonts(|_, _, _| Err("no fonts".to_owned()))
        .expect("bundle examples/neuro-symbolic");
    let bytes = bundle.encode();
    let decoded = Bundle::decode(&bytes).expect("decode neuro-symbolic bundle");
    let mut bundled =
        Session::open_bundle(decoded, "cpu", Limits::default(), Wait::blocking(), false)
            .expect("open neuro-symbolic bundle")
            .session;
    for i in 0..32 {
        let step_ctx = Context {
            time: f64::from(i) * (1.0 / 60.0),
            window: [64.0, 36.0],
            scale: 1.0,
            ..Context::default()
        };
        bundled.evaluate(&step_ctx).expect("bundle step");
    }
    let bundle_loss = read_f32s(&mut bundled, "loss")[0];
    assert!(
        bundle_loss < 0.004,
        "standalone `.bundle` of neuro-symbolic studio must self-train Instant-NGP cleanly (loss={bundle_loss})"
    );
}
