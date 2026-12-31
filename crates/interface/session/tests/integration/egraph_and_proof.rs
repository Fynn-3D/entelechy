//! 3-backend (`cpu`, `jit`, `gpu`) verification of Peak 3 Branch 1:
//! - E-Graph equality saturation (`RewriteMode::Exact` bit-identity and
//!   `RewriteMode::Algebraic` cost reduction + formal equivalence proof),
//! - Proof-Carrying Laws compiled directly from `.ent` sources (economy
//!   conservation & exploit rejection, path-sensitive div-zero & domain safety,
//!   Lorentzian non-negative squaring, `Reduce` monoid laws, and refactored
//!   equivalence proofs).

use std::collections::BTreeMap;

use entelechy_abi::{Context, Domain, Value};
use entelechy_compiler::compile;
use entelechy_graph::{Binding, DomainSpec, Evaluator, Graph, Node, NodeId, ParamValue, Source};
use entelechy_ir::egraph::{RewriteMode, SaturateLimits, optimize_with_egraph, prove_equivalent};
use entelechy_ir::proof::{ProofAssumptions, prove_module};
use entelechy_kernel::{Expect, Runtime};

fn runtimes_three_backends() -> Vec<(&'static str, Runtime)> {
    let mut rts = vec![(
        "cpu",
        Runtime::with_backend(16 << 20, Box::new(entelechy_cpu::CpuBackend)),
    )];
    #[cfg(all(feature = "jit", not(target_os = "ios")))]
    if let Ok(jit) = entelechy_jit::native::NativeJitBackend::new() {
        rts.push(("jit", Runtime::with_backend(16 << 20, Box::new(jit))));
    }
    if let Ok(gpu) = entelechy_gpu::GpuBackend::new() {
        rts.push(("gpu", Runtime::with_backend(16 << 20, Box::new(gpu))));
    }
    rts
}

fn eval_single_kernel_rows(
    rt: &mut Runtime,
    module: entelechy_ir::Validated,
    src_tag: &str,
    src_vals: &str,
    n: u32,
) -> (Vec<u32>, Vec<f32>) {
    let id = module.manifest.id.clone();
    let src_mod = compile(src_vals).expect("compile source generator");
    let src_id = src_mod.manifest.id.clone();

    let c_src = rt.prepare_module(src_mod, src_vals).expect("prepare src");
    rt.publish(c_src, Expect::Any).expect("publish src");

    let c_kern = rt.prepare_module(module, src_tag).expect("prepare kern");
    rt.publish(c_kern, Expect::Any).expect("publish kern");

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".into(),
        Binding::Now(Source::Node {
            node: NodeId::from("gen"),
            port: "out".into(),
        }),
    );

    let mut params = BTreeMap::new();
    params.insert("k".into(), ParamValue::Literal(Value::Float(2.75)));
    params.insert("b".into(), ParamValue::Literal(Value::Float(1.25)));

    let graph = Graph {
        name: "egraph_parity".into(),
        externals: Vec::new(),
        texts: Vec::new(),
        params: Vec::new(),
        requirements: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        nodes: vec![
            Node {
                id: NodeId::from("gen"),
                kernel: src_id,
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(DomainSpec::Literal(Domain::Rows(n))),
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
            Node {
                id: NodeId::from("kern"),
                kernel: id,
                inputs,
                params,
                domain: None,
                is_async: false,
                awake: Vec::new(),
                at: None,
            },
        ],
        outputs: vec![(
            "result".into(),
            Source::Node {
                node: NodeId::from("kern"),
                port: "out".into(),
            },
        )],
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        adjoints: BTreeMap::new(),
    };

    let mut eval = Evaluator::new();
    let ext = BTreeMap::new();
    let ctx = Context::default();
    let gparams = BTreeMap::new();
    let report = eval
        .evaluate(&graph, rt, &ext, &ctx, &gparams)
        .expect("evaluate graph");
    let handle = report
        .outputs
        .iter()
        .find(|(name, _)| name == "result")
        .map(|(_, h)| *h)
        .expect("result output");
    rt.materialize(handle).expect("materialize");
    let words = rt
        .host()
        .data(handle)
        .expect("host data")
        .storage()
        .to_vec();
    let floats = words.iter().map(|&w| f32::from_bits(w)).collect();
    (words, floats)
}

#[test]
fn three_backends_egraph_exact_is_bit_identical_and_algebraic_reduces_cost_with_proof() {
    let gen_src = r#"
kernel eg.gen@1 {
    requires { field.write; }
    output out: Rows<Float>;
    compute {
        return -1.5 + float(element()) * 0.13;
    }
}
"#;

    // Contains BOTH exact structural redundancies (`vec2(v, k).x`, `--v`, `v * 1.0`,
    // `v + 0.0 - 0.0`) AND algebraic redundancies (`sin^2 + cos^2`, `k*v + k*b`, `v / 4.0`).
    let heavy_src = r#"
kernel eg.heavy@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    param k: Float = 2.75;
    param b: Float = 1.25;
    output out: Rows<Float>;
    compute {
        let raw = sample(x);
        let projected = vec2(raw, k).x;
        let clean = -(-projected) * 1.0;
        let trig = sin(clean) * sin(clean) + cos(clean) * cos(clean);
        let factored = k * clean + k * b;
        let scaled = clean / 4.0;
        return trig + factored + scaled;
    }
}
"#;

    let original = compile(heavy_src).expect("compile heavy kernel");

    // 1. Exact mode: bit-identical structural & identity rewrites.
    let exact_res = optimize_with_egraph(&original, RewriteMode::Exact, SaturateLimits::default())
        .expect("exact egraph optimize");
    assert!(
        exact_res.instructions_after <= exact_res.instructions_before,
        "exact optimization must not inflate instruction count: {exact_res:?}"
    );
    let exact_equiv = prove_equivalent(&original, &exact_res.module, SaturateLimits::default());
    assert!(
        exact_equiv.verdict.is_proved(),
        "exact-optimized kernel must prove equivalent to original: {exact_equiv:?}"
    );

    // 2. Algebraic mode: trig collapse (`sin^2 + cos^2 -> 1`), factoring (`k*x + k*b -> k*(x+b)`),
    //    and constant reciprocal (`x / 4.0 -> x * 0.25`)!
    let alg_res =
        optimize_with_egraph(&original, RewriteMode::Algebraic, SaturateLimits::default())
            .expect("algebraic egraph optimize");
    assert!(
        alg_res.instructions_after < alg_res.instructions_before,
        "algebraic E-Graph optimization must strictly reduce instructions ({} -> {})",
        alg_res.instructions_before,
        alg_res.instructions_after
    );
    let alg_equiv = prove_equivalent(&original, &alg_res.module, SaturateLimits::default());
    assert!(
        alg_equiv.verdict.is_proved(),
        "algebraic-optimized kernel must formally prove equivalent to original: {alg_equiv:?}"
    );

    // 3. Execute original, exact-optimized, and algebraic-optimized on CPU, Cranelift JIT, and Metal GPU!
    let n = 64u32;
    let mut cpu_orig_floats: Option<Vec<f32>> = None;

    for (backend, mut rt) in runtimes_three_backends() {
        let (orig_words, orig_floats) =
            eval_single_kernel_rows(&mut rt, original.clone(), "orig", gen_src, n);
        let (exact_words, _) =
            eval_single_kernel_rows(&mut rt, exact_res.module.clone(), "exact", gen_src, n);
        let (_, alg_floats) =
            eval_single_kernel_rows(&mut rt, alg_res.module.clone(), "alg", gen_src, n);

        // Exact rewrite MUST be 100% bit-for-bit identical on every backend!
        assert_eq!(
            orig_words, exact_words,
            "{backend}: RewriteMode::Exact must match original bit-for-bit"
        );

        // Algebraic rewrite MUST match original within IEEE-754 rounding tolerance!
        for i in 0..n as usize {
            let diff = (orig_floats[i] - alg_floats[i]).abs();
            assert!(
                diff < 1e-4,
                "{backend}: algebraic optimization diverged at lane {i}: orig={}, alg={}",
                orig_floats[i],
                alg_floats[i]
            );
        }

        // Cross-backend parity against CPU baseline!
        if let Some(ref baseline) = cpu_orig_floats {
            for i in 0..n as usize {
                let diff = (baseline[i] - alg_floats[i]).abs();
                assert!(
                    diff < 1e-4,
                    "{backend} vs cpu parity diverged at lane {i}: cpu={}, {backend}={}",
                    baseline[i],
                    alg_floats[i]
                );
            }
        } else {
            cpu_orig_floats = Some(orig_floats);
        }
    }
}

#[test]
fn compiled_ent_proof_carrying_laws_economy_physics_reduce_and_equivalence() {
    // 1. Economy transfer: clean proves exact total-money conservation; exploit is disproved!
    let clean_econ_src = r#"
kernel econ.transfer@1 {
    struct Ledger { alice: Float; bob: Float; }
    requires { field.read; field.write; }
    input ledger: Rows<Ledger>;
    param amt: Float = 10.0;
    output next: Rows<Ledger>;
    compute {
        let l = sample(ledger);
        return Ledger { alice: l.alice - amt, bob: l.bob + amt };
    }
}
"#;
    let exploit_econ_src = r#"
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
"#;
    let inv = vec!["next.alice + next.bob == ledger.alice + ledger.bob".to_owned()];
    let clean_cert = prove_module(
        &compile(clean_econ_src).unwrap(),
        &ProofAssumptions::default(),
        &inv,
        SaturateLimits::default(),
    );
    assert!(clean_cert.no_div_zero.is_proved());
    assert!(clean_cert.finite_output.is_proved());
    assert!(
        clean_cert.invariants[0].verdict.is_proved(),
        "clean .ent economy kernel must prove conservation: {clean_cert:?}"
    );

    let exploit_cert = prove_module(
        &compile(exploit_econ_src).unwrap(),
        &ProofAssumptions::default(),
        &inv,
        SaturateLimits::default(),
    );
    assert!(
        exploit_cert.invariants[0].verdict.is_disproved(),
        "exploit .ent economy kernel must be disproved with counterexample: {exploit_cert:?}"
    );

    // 2. Path-sensitive safe divider vs unguarded divider + Lorentzian `1 / (x^2 + 1)`.
    let safe_div_src = r#"
kernel math.safe_div@1 {
    requires { field.write; }
    param denom: Float = 1.0;
    output out: Rows<Float>;
    compute {
        if denom > 0.01 {
            return clamp(1.0 / denom, 0.0, 100.0);
        } else {
            return 0.0;
        }
    }
}
"#;
    let unsafe_div_src = r#"
kernel math.unsafe_div@1 {
    requires { field.write; }
    param denom: Float = 1.0;
    output out: Rows<Float>;
    compute {
        return 1.0 / denom;
    }
}
"#;
    let lorentz_src = r#"
kernel math.lorentz@1 {
    requires { field.write; }
    param x: Float = 0.0;
    output out: Rows<Float>;
    compute {
        return 1.0 / (x * x + 1.0);
    }
}
"#;
    let safe_cert = prove_module(
        &compile(safe_div_src).unwrap(),
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 100.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(safe_cert.no_div_zero.is_proved(), "{safe_cert:?}");
    assert!(safe_cert.finite_output.is_proved(), "{safe_cert:?}");
    assert!(safe_cert.invariants[0].verdict.is_proved());
    assert!(safe_cert.invariants[1].verdict.is_proved());

    let unsafe_cert = prove_module(
        &compile(unsafe_div_src).unwrap(),
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !unsafe_cert.no_div_zero.is_proved(),
        "unguarded division must not claim div-zero freedom"
    );

    let lorentz_cert = prove_module(
        &compile(lorentz_src).unwrap(),
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(lorentz_cert.no_div_zero.is_proved(), "{lorentz_cert:?}");
    assert!(lorentz_cert.finite_output.is_proved(), "{lorentz_cert:?}");
    assert!(lorentz_cert.invariants[0].verdict.is_proved());
    assert!(lorentz_cert.invariants[1].verdict.is_proved());

    // 3. `Mode::Reduce` commutativity & associativity proofs directly from `.ent`.
    let sum_reduce_src = r#"
kernel red.sum@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output total: Float;
    compute over src {
        return sample(src);
    }
    merge(a, b) {
        return a + b;
    }
}
"#;
    let bad_reduce_src = r#"
kernel red.sub@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output total: Float;
    compute over src {
        return sample(src);
    }
    merge(a, b) {
        return a - b;
    }
}
"#;
    let sum_cert = prove_module(
        &compile(sum_reduce_src).unwrap(),
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    let sum_laws = sum_cert.reduce_laws.expect("reduce laws for sum");
    assert!(sum_laws.commutative.is_proved(), "{sum_laws:?}");
    assert!(sum_laws.associative.is_proved(), "{sum_laws:?}");

    let bad_cert = prove_module(
        &compile(bad_reduce_src).unwrap(),
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    let bad_laws = bad_cert.reduce_laws.expect("reduce laws for sub");
    assert!(bad_laws.commutative.is_disproved(), "{bad_laws:?}");
    assert!(bad_laws.associative.is_disproved(), "{bad_laws:?}");

    // 4. Refactored `.ent` Kernel equivalence proof (and counterexample on subtle bug).
    let naive_src = r#"
kernel refac.naive@1 {
    requires { field.read; field.write; }
    input a: Rows<Float>;
    param s: Float = 2.0;
    param b: Float = 3.0;
    output out: Rows<Float>;
    compute {
        let v = sample(a);
        return sin(v) * sin(v) + cos(v) * cos(v) + s * v + s * b;
    }
}
"#;
    let fast_src = r#"
kernel refac.fast@2 {
    requires { field.read; field.write; }
    input a: Rows<Float>;
    param s: Float = 2.0;
    param b: Float = 3.0;
    output out: Rows<Float>;
    compute {
        let v = sample(a);
        return 1.0 + s * (v + b);
    }
}
"#;
    let buggy_src = r#"
kernel refac.buggy@3 {
    requires { field.read; field.write; }
    input a: Rows<Float>;
    param s: Float = 2.0;
    param b: Float = 3.0;
    output out: Rows<Float>;
    compute {
        let v = sample(a);
        return 1.1 + s * (v + b);
    }
}
"#;
    let m_naive = compile(naive_src).unwrap();
    let m_fast = compile(fast_src).unwrap();
    let m_buggy = compile(buggy_src).unwrap();

    let ok_eq = prove_equivalent(&m_naive, &m_fast, SaturateLimits::default());
    assert!(ok_eq.verdict.is_proved(), "{ok_eq:?}");

    let bad_eq = prove_equivalent(&m_naive, &m_buggy, SaturateLimits::default());
    assert!(bad_eq.verdict.is_disproved(), "{bad_eq:?}");
}

#[test]
fn three_backends_hybrid_constraint_solve_with_gpu_grad_and_egraph_hotswap() {
    use entelechy_session::{Limits, Session, SessionSolveRequest, SolveStatus};

    let dir = std::env::temp_dir().join(format!("entelechy-3backend-peak3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
param k1: Float = 2.0;
param k2: Float = 8.0;

kernel p3.energy@1 {
    requires { field.write; }
    param a: Float = 2.0;
    param b: Float = 8.0;
    output e: Rows<Float>;
    compute {
        let unit = sin(a) * sin(a) + cos(a) * cos(a);
        return a * a + 3.0 * b + (unit - 1.0);
    }
}

node e: p3.energy@1 {
    domain = 1;
    a = k1;
    b = k2;
}

output energy <- e.e;
"#,
    )
    .unwrap();

    for backend in ["cpu", "jit", "gpu"] {
        let Ok(runtime) = Session::runtime_for(backend, Limits::default()) else {
            continue;
        };
        let mut session = Session::open_with(&scene_path, None, runtime);
        session.sync();
        assert!(session.graph().is_some(), "{backend}: scene must load");

        // 1. E-Graph algebraic optimization + formal equivalence proof + live hot-swap!
        let kid: entelechy_ir::KernelId = "p3.energy@1".parse().unwrap();
        let opt = session
            .optimize_kernel_egraph(
                &kid,
                RewriteMode::Algebraic,
                SaturateLimits::default(),
                true,
            )
            .unwrap();
        assert!(opt.applied, "{backend}: expected live hot-swap: {opt:?}");
        assert!(
            opt.instructions_after < opt.instructions_before,
            "{backend}: expected fewer instructions after E-Graph collapse"
        );
        assert!(opt.equivalence.verdict.is_proved());

        // 2. Hybrid symbolic conservation (`k1 + k2 == 10`) + live GPU/JIT/CPU `output(energy) == 42`
        //    solved using Peak 1 reverse-mode AD `Session::grad`!
        let solved = session
            .solve_constraints(
                &Context::default(),
                &SessionSolveRequest {
                    constraints: vec![
                        "k1 + k2 == 10.0".into(),
                        "output(energy) == 42.0".into(),
                        "k1 >= 0.0".into(),
                    ],
                    apply: true,
                    tolerance: 1e-4,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            solved.result.status,
            SolveStatus::Solved,
            "{backend}: hybrid solve must converge: {solved:?}"
        );
        assert!(
            solved.used_adjoint,
            "{backend}: hybrid solve must use Peak 1 AD grad"
        );

        session.evaluate(&Context::default()).unwrap();
        let h = session.output(Some("energy")).unwrap();
        let val = f32::from_bits(session.field(h).unwrap().values()[0]);
        assert!(
            (val - 42.0).abs() < 1e-3,
            "{backend}: live output after apply must be 42.0, got {val}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn egraph_optimize_never_regresses_optimal_part_narrowed_kernel_and_preserves_narrowing() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-egraph-monotonic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"
struct EnergyPair {
    core: Float;
    halo: Float;
}

kernel mono.init@1 {
    requires { field.write; }
    output out: Rows<EnergyPair>;
    compute {
        return EnergyPair { core: 6.5, halo: 3.5 };
    }
}

kernel mono.optimal_transfer@1 {
    requires { field.read; field.write; }
    input prev: Rows<EnergyPair>;
    param transfer: Float = 0.25;
    output next: Rows<EnergyPair>;
    compute {
        let p = sample(prev);
        return EnergyPair {
            core: p.core - transfer,
            halo: p.halo + transfer,
        };
    }
}

kernel mono.redundant_transfer@1 {
    requires { field.read; field.write; }
    input prev: Rows<EnergyPair>;
    param transfer: Float = 0.25;
    output next: Rows<EnergyPair>;
    compute {
        let p = sample(prev);
        return EnergyPair {
            core: (p.core + transfer) - transfer - transfer,
            halo: p.halo + transfer + (transfer - transfer),
        };
    }
}

node e0: mono.init@1 { domain = 1; }
node opt: mono.optimal_transfer@1 { prev <- e0.out; }
node red: mono.redundant_transfer@1 { prev <- e0.out; }
output out <- opt.next;
output red_out <- red.next;
"#,
    )
    .unwrap();

    let mut session = entelechy_session::Session::open(
        &scene_path,
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();
    assert!(session.graph().is_some());

    // 1. Already-optimal kernel with `Part`-narrowed struct fields and `a - b`:
    //    E-Graph must NOT inflate 6 -> 7 instructions or report `changed = true`!
    let opt_id: entelechy_ir::KernelId = "mono.optimal_transfer@1".parse().unwrap();
    let res_opt = session
        .optimize_kernel_egraph(
            &opt_id,
            RewriteMode::Algebraic,
            SaturateLimits::default(),
            true,
        )
        .unwrap();
    assert!(
        !res_opt.changed,
        "optimal kernel must report changed=false, got {res_opt:?}"
    );
    assert!(!res_opt.applied);
    assert_eq!(
        res_opt.instructions_after, res_opt.instructions_before,
        "optimal kernel must never gain instructions: {res_opt:?}"
    );
    assert_eq!(
        res_opt.semantic_hash_after, res_opt.semantic_hash_before,
        "unchanged optimal kernel must preserve its exact IrHash"
    );

    // 2. Redundant `Part`-narrowed kernel: E-Graph must strictly simplify AND
    //    post-lowering `ir::optimize` must preserve `Part` narrowing (<= 6 insts)!
    let red_id: entelechy_ir::KernelId = "mono.redundant_transfer@1".parse().unwrap();
    let res_red = session
        .optimize_kernel_egraph(
            &red_id,
            RewriteMode::Algebraic,
            SaturateLimits::default(),
            true,
        )
        .unwrap();
    assert!(
        res_red.changed,
        "redundant kernel must simplify: {res_red:?}"
    );
    assert!(res_red.applied);
    assert!(
        res_red.instructions_after < res_red.instructions_before,
        "expected strict instruction drop ({} -> {})",
        res_red.instructions_before,
        res_red.instructions_after
    );
    assert_eq!(
        res_red.instructions_after, res_opt.instructions_before,
        "post-egraph IR optimize must restore Part narrowing down to optimal 6 instructions"
    );
    assert!(res_red.equivalence.verdict.is_proved());

    let _ = std::fs::remove_dir_all(&dir);
}
