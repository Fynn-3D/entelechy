//! 3-backend (`cpu`, `jit`, `gpu`) verification for semantic `IrHash` pipeline
//! deduplication and zero-copy refcounted timeline switching.

use std::collections::BTreeMap;

use entelechy_abi::{Context, Domain, Value};
use entelechy_compiler::compile;
use entelechy_graph::{
    Binding, DomainSpec, Evaluator, Graph, GraphParam, Node, NodeId, ParamValue, Source,
};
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

#[test]
fn three_backends_deduplicate_alpha_equivalent_kernels_and_switch_timelines_zero_copy() {
    let src_v1 = r#"
kernel multi.step_a@1 {
    requires { field.read; field.write; }
    input prev: Rows<Float>;
    param k: Float = 1.0;
    output next: Rows<Float>;
    compute {
        let cur = sample(prev);
        return cur * 1.5 + k;
    }
}
"#;
    let src_v2 = r#"
// Semantically identical law with renamed KernelId, ports, param, and local.
kernel multi.step_b@42 {
    requires { field.read; field.write; }
    input state_in: Rows<Float>;
    param offset: Float = 1.0;
    output state_out: Rows<Float>;
    compute {
        let x = sample(state_in);
        return x * 1.5 + offset;
    }
}
"#;
    let src_init = r#"
kernel multi.init@1 {
    requires { field.write; }
    output zero: Rows<Float>;
    compute { return 2.0; }
}
"#;

    let mut baselines: Vec<(&'static str, Vec<u32>, Vec<u32>)> = Vec::new();
    for (name, mut rt) in runtimes_three_backends() {
        let c1 = rt.prepare_module(compile(src_v1).unwrap(), src_v1).unwrap();
        let v1 = rt.publish(c1, Expect::Any).unwrap();
        let c2 = rt.prepare_module(compile(src_v2).unwrap(), src_v2).unwrap();
        let v2 = rt.publish(c2, Expect::Any).unwrap();
        let c_init = rt
            .prepare_module(compile(src_init).unwrap(), src_init)
            .unwrap();
        let v_init = rt.publish(c_init, Expect::Any).unwrap();

        assert_eq!(
            v1.semantic_hash(),
            v2.semantic_hash(),
            "{name}: alpha-equivalent kernels must share IrHash"
        );
        let stats = rt.prepared_cache_stats();
        assert_eq!(
            stats.hits, 1,
            "{name}: second kernel must hit PreparedCache"
        );
        assert_eq!(
            stats.misses, 2,
            "{name}: only 2 distinct semantic laws compiled"
        );

        let domain = Domain::Rows(16);
        let graph = Graph {
            name: "three_backends".into(),
            externals: Vec::new(),
            texts: Vec::new(),
            params: vec![GraphParam {
                name: "offset".into(),
                ty: "Float".into(),
                default: Value::Float(1.0),
            }],
            requirements: Vec::new(),
            times_params: Vec::new(),
            times_rows: Vec::new(),
            nodes: vec![
                Node {
                    id: NodeId::from("init"),
                    kernel: v_init.id().clone(),
                    inputs: BTreeMap::new(),
                    params: BTreeMap::new(),
                    domain: Some(DomainSpec::Literal(domain)),
                    is_async: false,
                    awake: Vec::new(),
                    at: None,
                },
                Node {
                    id: NodeId::from("sim"),
                    kernel: v2.id().clone(),
                    inputs: BTreeMap::from([(
                        "state_in".into(),
                        Binding::Previous {
                            source: Source::Node {
                                node: NodeId::from("sim"),
                                port: "state_out".into(),
                            },
                            initial: Source::Node {
                                node: NodeId::from("init"),
                                port: "zero".into(),
                            },
                            migration: None,
                        },
                    )]),
                    params: BTreeMap::from([("offset".into(), ParamValue::Graph("offset".into()))]),
                    domain: Some(DomainSpec::Literal(domain)),
                    is_async: false,
                    awake: Vec::new(),
                    at: None,
                },
            ],
            outputs: vec![(
                "out".into(),
                Source::Node {
                    node: NodeId::from("sim"),
                    port: "state_out".into(),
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

        // Step 1 on root: 2.0 * 1.5 + 1.0 = 4.0
        eval.evaluate(
            &graph,
            &mut rt,
            &ext,
            &ctx,
            &BTreeMap::from([("offset".into(), Value::Float(1.0))]),
        )
        .unwrap();
        let root = eval.capture_committed_handles(&mut rt).unwrap();

        // Branch A (offset = 2.0): 4.0 * 1.5 + 2.0 = 8.0
        let ra = eval
            .evaluate(
                &graph,
                &mut rt,
                &ext,
                &ctx,
                &BTreeMap::from([("offset".into(), Value::Float(2.0))]),
            )
            .unwrap();
        let out_a = ra.outputs.iter().find(|(n, _)| n == "out").unwrap().1;
        rt.materialize(out_a).unwrap();
        let words_a = rt.host().data(out_a).unwrap().storage().to_vec();

        // Rewind to root zero-copy and run Branch B (offset = -1.0): 4.0 * 1.5 - 1.0 = 5.0
        eval.install_committed_handles(&root, &mut rt).unwrap();
        let rb = eval
            .evaluate(
                &graph,
                &mut rt,
                &ext,
                &ctx,
                &BTreeMap::from([("offset".into(), Value::Float(-1.0))]),
            )
            .unwrap();
        let out_b = rb.outputs.iter().find(|(n, _)| n == "out").unwrap().1;
        rt.materialize(out_b).unwrap();
        let words_b = rt.host().data(out_b).unwrap().storage().to_vec();

        assert_eq!(words_a[0], 8.0f32.to_bits(), "{name}: branch A == 8.0");
        assert_eq!(words_b[0], 5.0f32.to_bits(), "{name}: branch B == 5.0");
        baselines.push((name, words_a, words_b));

        for h in root.values() {
            rt.release(*h).unwrap();
        }
        eval.clear(&mut rt);
        assert_eq!(rt.host().live(), 0, "{name}: zero leaked handles");
    }

    // All available backends (cpu, jit, gpu) must agree bit-for-bit.
    assert!(baselines.len() >= 2, "expected cpu + jit/gpu backends");
    let (_, ref ref_a, ref ref_b) = baselines[0];
    for (name, a, b) in &baselines[1..] {
        assert_eq!(a, ref_a, "{name} branch A must match cpu bit-for-bit");
        assert_eq!(b, ref_b, "{name} branch B must match cpu bit-for-bit");
    }
}
