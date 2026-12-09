//! End-to-end verification of Branch 1 multiverse substrate across CPU and Metal GPU:
//! 1. Semantic `IrHash` alpha-equivalence and O(1) `PreparedCache` pipeline reuse.
//! 2. Zero-copy GPU-resident CoW `retain`/`release` and `Mode::Scatter` consumable isolation.
//! 3. Zero-copy timeline capture and switch via `Evaluator::capture_committed_handles`
//!    and `Evaluator::install_committed_handles` with static GPU cache preservation.

use std::collections::BTreeMap;
use std::sync::Arc;

use entelechy_abi::{Context, Domain, FieldData, Handle, Invocation, Scalar, Schema, Value};
use entelechy_compiler::compile;
use entelechy_cpu::CpuBackend;
use entelechy_gpu::GpuBackend;
use entelechy_graph::{
    Binding, DomainSpec, Evaluator, Graph, GraphParam, Node, NodeId, ParamValue, Report, Source,
};
use entelechy_kernel::{Expect, KernelVersion, Runtime};

const BUDGET_WORDS: usize = 32 * 1024 * 1024;

fn make_runtimes() -> Vec<(&'static str, Runtime)> {
    let mut rts = vec![(
        "cpu",
        Runtime::with_backend(BUDGET_WORDS, Box::new(CpuBackend)),
    )];
    if let Ok(gpu) = GpuBackend::new() {
        rts.push(("gpu", Runtime::with_backend(BUDGET_WORDS, Box::new(gpu))));
    } else {
        eprintln!("gpu adapter unavailable; running cow_and_hash suite on cpu only");
    }
    rts
}

fn publish_source(rt: &mut Runtime, src: &str) -> Arc<KernelVersion> {
    let module = compile(src).expect("compile kernel");
    let cand = rt.prepare_module(module, src).expect("prepare kernel");
    rt.publish(cand, Expect::Any).expect("publish kernel")
}

fn read_floats(rt: &mut Runtime, handle: Handle) -> Vec<f32> {
    rt.materialize(handle).expect("materialize handle");
    rt.host()
        .data(handle)
        .expect("read materialized data")
        .storage()
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect()
}

fn output_handle(report: &Report, name: &str) -> Handle {
    report
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, h)| *h)
        .expect("named output")
}

fn make_node(
    id: &str,
    kernel: entelechy_ir::KernelId,
    inputs: BTreeMap<String, Binding>,
    params: BTreeMap<String, ParamValue>,
    domain: Option<Domain>,
) -> Node {
    Node {
        id: NodeId::from(id),
        kernel,
        inputs,
        params,
        domain: domain.map(DomainSpec::Literal),
        is_async: false,
        awake: Vec::new(),
        at: None,
    }
}

fn make_graph(nodes: Vec<Node>, outputs: Vec<(String, Source)>, params: Vec<GraphParam>) -> Graph {
    Graph {
        name: "test".into(),
        externals: Vec::new(),
        texts: Vec::new(),
        params,
        requirements: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        nodes,
        outputs,
        fallbacks: Vec::new(),
        placed: Vec::new(),
        repeated: Vec::new(),
        adjoints: BTreeMap::new(),
    }
}

#[test]
fn semantic_ir_hash_deduplicates_gpu_and_cpu_pipelines_across_alpha_renaming() {
    let src_alice = r#"
// Alice's implementation with her own comments, struct, helper, and port names.
kernel alice.wave@1 {
    requires { field.read; field.write; }
    input src: Grid<Float>;
    param gain: Float = 2.0;
    output dst: Grid<Float>;

    struct WavePair { amp: Float; phase: Float; }

    fn shape(v: Float, k: Float) -> Float {
        let p = WavePair { amp: v * k, phase: v + 0.5 };
        return sin(p.phase) * p.amp + 0.25;
    }

    compute {
        let s = sample(src);
        let out = shape(s, gain);
        return out;
    }
}
"#;

    let src_bob = r#"
// Bob wrote the exact same mathematical law under a different KernelId,
// different port/param/struct/field/helper/local names, and an extra unused helper.
kernel bob.equivalent@7 {
    requires { field.read; field.write; }
    input input_grid: Grid<Float>;
    param scale_factor: Float = 2.0;
    output output_grid: Grid<Float>;

    struct Unused { flag: Int; }
    struct Coeffs { a: Float; b: Float; }

    fn dead_helper(z: Float) -> Float { return z * 99.0; }

    fn calc(x: Float, m: Float) -> Float {
        let c = Coeffs { a: x * m, b: x + 0.5 };
        return sin(c.b) * c.a + 0.25;
    }

    compute {
        let px = sample(input_grid);
        let res = calc(px, scale_factor);
        return res;
    }
}
"#;

    for (name, mut rt) in make_runtimes() {
        let v_alice = publish_source(&mut rt, src_alice);
        let stats_after_first = rt.prepared_cache_stats();
        assert_eq!(stats_after_first.misses, 1, "{name}: first kernel misses");
        assert_eq!(stats_after_first.hits, 0, "{name}: no hits yet");

        let v_bob = publish_source(&mut rt, src_bob);
        assert_eq!(
            v_alice.semantic_hash(),
            v_bob.semantic_hash(),
            "{name}: alpha-equivalent kernels must share semantic IrHash"
        );
        let stats_after_second = rt.prepared_cache_stats();
        assert_eq!(
            stats_after_second.misses, 1,
            "{name}: alpha-equivalent kernel must not recompile backend pipeline"
        );
        assert_eq!(
            stats_after_second.hits, 1,
            "{name}: second kernel must hit PreparedCache"
        );
        assert!(
            rt.kernel_by_hash(v_alice.semantic_hash().unwrap())
                .is_some(),
            "{name}: kernel_by_hash must resolve published hash"
        );

        // Execute both versions on identical inputs and verify bit-exact parity.
        let domain = Domain::Grid(8, 8);
        let words: Vec<u32> = (0..64).map(|i| (i as f32 * 0.125).to_bits()).collect();
        let input = rt
            .host_mut()
            .adopt(
                FieldData::from_values(Schema::new(vec![Scalar::Float]), domain, &words).unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![input],
            params: vec![Value::Float(1.75)],
            domain,
            context: Context::default(),
        };
        let out_a = rt.execute(&v_alice, &inv).unwrap()[0];
        let out_b = rt.execute(&v_bob, &inv).unwrap()[0];
        let vals_a = read_floats(&mut rt, out_a);
        let vals_b = read_floats(&mut rt, out_b);
        assert_eq!(
            vals_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vals_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{name}: deduplicated pipeline must produce bit-identical results"
        );

        rt.release(out_a).unwrap();
        rt.release(out_b).unwrap();
        rt.release(input).unwrap();
        assert_eq!(rt.host().live(), 0, "{name}: zero leaked handles");
    }
}

#[test]
fn retained_gpu_resident_base_is_isolated_from_consumable_scatter_overwrite() {
    let src_base = r#"
kernel test.cow_base@1 {
    requires { field.write; time.read; }
    param fill: Float = 1.0;
    output grid: Grid<Float>;
    compute {
        return fill + time() * 0.0;
    }
}
"#;
    let src_points = r#"
kernel test.cow_points@1 {
    requires { field.write; }
    output pts: Rows<Vec2>;
    compute {
        let i = float(element());
        return vec2(i, i);
    }
}
"#;
    let src_scatter = r#"
kernel test.cow_scatter@1 {
    requires { field.read; field.write; }
    input pts: Rows<Vec2>;
    input base: Grid<Float>;
    param add: Float = 5.0;
    output out: Grid<Float>;
    struct Pair { cell: Vec2; val: Float; }
    scatter over pts into base with sum {
        return Pair { cell: sample(pts), val: add };
    }
}
"#;

    for (name, mut rt) in make_runtimes() {
        let k_base = publish_source(&mut rt, src_base);
        let k_pts = publish_source(&mut rt, src_points);
        let k_scatter = publish_source(&mut rt, src_scatter);

        let domain = Domain::Grid(16, 16);
        let pts_domain = Domain::Rows(8);

        let graph = make_graph(
            vec![
                make_node(
                    "pts",
                    k_pts.id().clone(),
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Some(pts_domain),
                ),
                make_node(
                    "base",
                    k_base.id().clone(),
                    BTreeMap::new(),
                    BTreeMap::from([("fill".into(), ParamValue::Graph("fill".into()))]),
                    Some(domain),
                ),
                make_node(
                    "splat",
                    k_scatter.id().clone(),
                    BTreeMap::from([
                        (
                            "pts".into(),
                            Binding::Now(Source::Node {
                                node: NodeId::from("pts"),
                                port: "pts".into(),
                            }),
                        ),
                        (
                            "base".into(),
                            Binding::Now(Source::Node {
                                node: NodeId::from("base"),
                                port: "grid".into(),
                            }),
                        ),
                    ]),
                    BTreeMap::from([("add".into(), ParamValue::Graph("add".into()))]),
                    None,
                ),
            ],
            vec![(
                "out".into(),
                Source::Node {
                    node: NodeId::from("splat"),
                    port: "out".into(),
                },
            )],
            vec![
                GraphParam {
                    name: "fill".into(),
                    ty: "Float".into(),
                    default: Value::Float(1.0),
                },
                GraphParam {
                    name: "add".into(),
                    ty: "Float".into(),
                    default: Value::Float(10.0),
                },
            ],
        );
        let mut eval = Evaluator::new();
        let externals = BTreeMap::new();

        // Run frame 1 with `base` pinned so we can retain its GPU-resident handle directly.
        eval.pin(NodeId::from("base"));
        let params1 = BTreeMap::from([
            ("fill".into(), Value::Float(2.0)),
            ("add".into(), Value::Float(10.0)),
        ]);
        let r1 = eval
            .evaluate(&graph, &mut rt, &externals, &Context::default(), &params1)
            .unwrap();
        let base_handle = eval.cached(&NodeId::from("base"), "grid").unwrap();
        let out1_vals = read_floats(&mut rt, output_handle(&r1, "out"));
        assert!(
            (out1_vals[0] - 12.0).abs() < 1e-5,
            "{name}: frame 1 diagonal splat"
        );

        // Retain `base_handle` as an external Universe snapshot; budget & residency must stay flat.
        let words_before = rt.host().used_words();
        let res_before = rt.host().resident_count();
        rt.retain(base_handle).unwrap();
        assert_eq!(
            rt.host().used_words(),
            words_before,
            "{name}: zero-copy retain"
        );
        assert_eq!(
            rt.host().resident_count(),
            res_before,
            "{name}: zero extra GPU buffer"
        );
        assert_eq!(rt.host().refcount(base_handle), Ok(2));

        // Now unpin `base` and re-run scatter with a different `add` value.
        // Because `base_handle` has refcount > 1, scatter MUST NOT mutate it in place.
        eval.unpin(&NodeId::from("base"));
        let params2 = BTreeMap::from([
            ("fill".into(), Value::Float(2.0)),
            ("add".into(), Value::Float(99.0)),
        ]);
        let r2 = eval
            .evaluate(&graph, &mut rt, &externals, &Context::default(), &params2)
            .unwrap();
        let out2_vals = read_floats(&mut rt, output_handle(&r2, "out"));
        assert!(
            (out2_vals[0] - 101.0).abs() < 1e-5,
            "{name}: frame 2 scattered +99"
        );

        // Retained World A `base_handle` MUST still hold pure 2.0 everywhere!
        let base_vals = read_floats(&mut rt, base_handle);
        assert!(
            base_vals.iter().all(|&v| (v - 2.0).abs() < 1e-5),
            "{name}: retained GPU base field was corrupted by scatter!"
        );

        // Also explicitly verify `Runtime::set_consumable` refuses a shared handle directly.
        rt.set_consumable(Some(base_handle));
        let out_direct = rt
            .execute(
                &k_scatter,
                &Invocation {
                    inputs: vec![
                        eval.cached(&NodeId::from("pts"), "pts").unwrap(),
                        base_handle,
                    ],
                    params: vec![Value::Float(500.0)],
                    domain: pts_domain,
                    context: Context::default(),
                },
            )
            .unwrap()[0];
        assert!(
            !rt.take_consumed_base(),
            "{name}: shared handle must never be consumed in place"
        );
        let direct_vals = read_floats(&mut rt, out_direct);
        assert!((direct_vals[0] - 502.0).abs() < 1e-5);
        let base_still = read_floats(&mut rt, base_handle);
        assert!(
            base_still.iter().all(|&v| (v - 2.0).abs() < 1e-5),
            "{name}: direct scatter must preserve shared base handle"
        );

        // Release everything cleanly and confirm zero memory leaks.
        rt.release(out_direct).unwrap();
        rt.release(base_handle).unwrap();
        eval.clear(&mut rt);
        assert_eq!(rt.host().live(), 0, "{name}: live handles == 0");
        assert_eq!(rt.host().resident_count(), 0, "{name}: resident == 0");
        assert_eq!(rt.host().used_words(), 0, "{name}: used_words == 0");
    }
}

#[test]
fn zero_copy_capture_and_install_switches_parallel_timelines_preserving_static_cache() {
    let src_static = r#"
kernel test.static_lut@1 {
    requires { field.write; }
    output lut: Grid<Float>;
    compute {
        let c = coord();
        return c.x * 0.25 + c.y * 0.5;
    }
}
"#;
    let src_init = r#"
kernel test.state_init@1 {
    requires { field.write; }
    output state: Grid<Float>;
    compute {
        return 0.0;
    }
}
"#;
    let src_step = r#"
kernel test.state_step@1 {
    requires { field.read; field.write; }
    input prev: Grid<Float>;
    input lut: Grid<Float>;
    param delta: Float = 1.0;
    output state: Grid<Float>;
    compute {
        return sample(prev) + delta + sample(lut) * 0.0;
    }
}
"#;

    for (name, mut rt) in make_runtimes() {
        let k_static = publish_source(&mut rt, src_static);
        let k_init = publish_source(&mut rt, src_init);
        let k_step = publish_source(&mut rt, src_step);

        let domain = Domain::Grid(32, 32);
        let graph = make_graph(
            vec![
                make_node(
                    "lut",
                    k_static.id().clone(),
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Some(domain),
                ),
                make_node(
                    "init",
                    k_init.id().clone(),
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Some(domain),
                ),
                make_node(
                    "acc",
                    k_step.id().clone(),
                    BTreeMap::from([
                        (
                            "prev".into(),
                            Binding::Previous {
                                source: Source::Node {
                                    node: NodeId::from("acc"),
                                    port: "state".into(),
                                },
                                initial: Source::Node {
                                    node: NodeId::from("init"),
                                    port: "state".into(),
                                },
                                migration: None,
                            },
                        ),
                        (
                            "lut".into(),
                            Binding::Now(Source::Node {
                                node: NodeId::from("lut"),
                                port: "lut".into(),
                            }),
                        ),
                    ]),
                    BTreeMap::from([("delta".into(), ParamValue::Graph("delta".into()))]),
                    Some(domain),
                ),
            ],
            vec![(
                "out".into(),
                Source::Node {
                    node: NodeId::from("acc"),
                    port: "state".into(),
                },
            )],
            vec![GraphParam {
                name: "delta".into(),
                ty: "Float".into(),
                default: Value::Float(1.0),
            }],
        );

        let mut eval = Evaluator::new();
        let externals = BTreeMap::new();
        let ctx = Context::default();

        // Advance root timeline 2 frames (+1 each -> 2.0).
        let p_root = BTreeMap::from([("delta".into(), Value::Float(1.0))]);
        eval.evaluate(&graph, &mut rt, &externals, &ctx, &p_root)
            .unwrap();
        let r_root = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &p_root)
            .unwrap();
        assert!((read_floats(&mut rt, output_handle(&r_root, "out"))[0] - 2.0).abs() < 1e-5);

        // Zero-copy capture of root committed handles: zero bytes downloaded, zero words added!
        let _ = rt.take_moved();
        let words_before = rt.host().used_words();
        let snap_root = eval.capture_committed_handles(&mut rt).unwrap();
        assert_eq!(
            rt.take_moved().downloaded,
            0,
            "{name}: zero download on capture"
        );
        assert_eq!(
            rt.host().used_words(),
            words_before,
            "{name}: zero memory copy on capture"
        );
        assert_eq!(snap_root.len(), 1);

        // Universe A: 3 frames with delta = +10 -> 2 + 30 = 32.0.
        let p_a = BTreeMap::from([("delta".into(), Value::Float(10.0))]);
        for _ in 0..3 {
            eval.evaluate(&graph, &mut rt, &externals, &ctx, &p_a)
                .unwrap();
        }
        let snap_a = eval.capture_committed_handles(&mut rt).unwrap();
        let a_val = read_floats(&mut rt, *snap_a.values().next().unwrap())[0];
        assert!(
            (a_val - 32.0).abs() < 1e-5,
            "{name}: universe A == 32.0, got {a_val}"
        );

        // Switch back to root (zero download!) and verify static `lut` stays cached!
        let _ = rt.take_moved();
        eval.install_committed_handles(&snap_root, &mut rt).unwrap();
        assert_eq!(
            rt.take_moved().downloaded,
            0,
            "{name}: zero download on install"
        );

        // Universe B: 4 frames with delta = -1 -> 2 - 4 = -2.0; static `lut` must NOT re-execute!
        let p_b = BTreeMap::from([("delta".into(), Value::Float(-1.0))]);
        let r_b1 = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &p_b)
            .unwrap();
        assert!(
            !r_b1.executed.contains(&NodeId::from("lut")),
            "{name}: static GPU node must stay cached across universe switches"
        );
        for _ in 0..3 {
            eval.evaluate(&graph, &mut rt, &externals, &ctx, &p_b)
                .unwrap();
        }
        let snap_b = eval.capture_committed_handles(&mut rt).unwrap();
        let b_val = read_floats(&mut rt, *snap_b.values().next().unwrap())[0];
        assert!(
            (b_val - (-2.0)).abs() < 1e-5,
            "{name}: universe B == -2.0, got {b_val}"
        );

        // Ping-pong back to Universe A and advance 1 more step (+10 -> 42.0).
        eval.install_committed_handles(&snap_a, &mut rt).unwrap();
        let r_a4 = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &p_a)
            .unwrap();
        assert!((read_floats(&mut rt, output_handle(&r_a4, "out"))[0] - 42.0).abs() < 1e-5);

        // Ping-pong back to Universe B and advance 1 more step (-1 -> -3.0).
        eval.install_committed_handles(&snap_b, &mut rt).unwrap();
        let r_b5 = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &p_b)
            .unwrap();
        assert!((read_floats(&mut rt, output_handle(&r_b5, "out"))[0] - (-3.0)).abs() < 1e-5);

        // Invalid handle install fails atomically without disturbing committed state.
        let temp = rt
            .host_mut()
            .create(Schema::new(vec![Scalar::Float]), Domain::Rows(1))
            .unwrap();
        rt.release(temp).unwrap();
        let bad = BTreeMap::from([((NodeId::from("acc"), "state".into()), temp)]);
        assert!(eval.install_committed_handles(&bad, &mut rt).is_err());
        let r_b6 = eval
            .evaluate(&graph, &mut rt, &externals, &ctx, &p_b)
            .unwrap();
        assert!(
            (read_floats(&mut rt, output_handle(&r_b6, "out"))[0] - (-4.0)).abs() < 1e-5,
            "{name}: failed install must leave timeline untouched"
        );

        // Release all snapshots and clear evaluator: verify exact zero-leak cleanup.
        for h in snap_root
            .values()
            .chain(snap_a.values())
            .chain(snap_b.values())
        {
            rt.release(*h).unwrap();
        }
        eval.clear(&mut rt);
        assert_eq!(rt.host().live(), 0, "{name}: live handles == 0");
        assert_eq!(rt.host().resident_count(), 0, "{name}: resident == 0");
        assert_eq!(rt.host().used_words(), 0, "{name}: used_words == 0");
    }
}
