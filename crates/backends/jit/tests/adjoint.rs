//! Bit-identical JIT vs CPU parity for `entelechy_ir::adjoint` across
//! pointwise `Map`, `ParamReduce`, three-tier `Loop` (additive, direct tape,
//! `sqrt(N)` checkpointing), `IVec4` fixed-point `Op::Emit` scatter, and the
//! real 289-weight `examples/neural-live` Fourier MLP (`neural_live.loss@1`).

#![cfg(any(target_arch = "wasm32", feature = "cranelift", feature = "native"))]

use entelechy_abi::{
    Capabilities, Capability, Context, Domain, FieldData, Host, Invocation, Scalar, Schema, Scope,
    Value,
};
use entelechy_compiler::compile;
use entelechy_cpu::CpuBackend;
use entelechy_ir::Validated;
use entelechy_ir::adjoint::{AdjointKernel, AdjointKind, AdjointTarget, adjoint};
#[cfg(any(target_arch = "wasm32", feature = "cranelift"))]
use entelechy_jit::JitBackend;
#[cfg(all(
    feature = "native",
    not(feature = "cranelift"),
    not(target_arch = "wasm32")
))]
use entelechy_jit::native::NativeJitBackend as JitBackend;
use entelechy_rules::Backend;

fn all() -> Capabilities {
    Capability::ALL.into_iter().collect()
}

fn run_on_both(
    module: &Validated,
    inputs: &[(Schema, Domain, Vec<u32>)],
    params: Vec<Value>,
    domain: Domain,
) -> (Vec<u32>, Vec<u32>) {
    let jit = JitBackend::new().expect("init jit");
    let mut host = Host::new(1 << 24);
    let handles: Vec<_> = inputs
        .iter()
        .map(|(schema, dom, words)| {
            host.adopt(FieldData::from_values(schema.clone(), *dom, words).unwrap())
                .unwrap()
        })
        .collect();
    let inv = Invocation {
        inputs: handles,
        params,
        domain,
        context: Context::default(),
    };

    let cpu_out = {
        let mut scope = Scope::new(&mut host, all());
        CpuBackend.execute(module, &inv, &mut scope).unwrap()[0]
    };
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();

    let prepared = jit.prepare(module).expect("jit prepare");
    let jit_out = {
        let mut scope = Scope::new(&mut host, all());
        jit.execute(&*prepared, module, &inv, &mut scope).unwrap()[0]
    };
    let jit_words = host.data(jit_out).unwrap().storage().to_vec();
    (cpu_words, jit_words)
}

fn run_adjoint_both(
    adj: &AdjointKernel,
    fwd_inputs: &[(Schema, Domain, Vec<u32>)],
    cotangents: &[(Schema, Domain, Vec<u32>)],
    params: Vec<Value>,
    exec_domain: Domain,
) -> (Vec<u32>, Vec<u32>) {
    match adj.kind {
        AdjointKind::PointwiseMap => {
            let mut packed = Vec::new();
            if adj.cotangents_first {
                packed.extend_from_slice(cotangents);
                packed.extend_from_slice(fwd_inputs);
            } else {
                packed.extend_from_slice(fwd_inputs);
                packed.extend_from_slice(cotangents);
            }
            run_on_both(&adj.vjp, &packed, params, exec_domain)
        }
        AdjointKind::ParamReduce => {
            let mut packed = Vec::new();
            if adj.cotangents_first {
                packed.extend_from_slice(cotangents);
                packed.extend_from_slice(fwd_inputs);
            } else {
                packed.extend_from_slice(fwd_inputs);
                packed.extend_from_slice(cotangents);
            }
            run_on_both(&adj.vjp, &packed, params, Domain::Rows(1))
        }
        AdjointKind::FixedPointScatter { float_words } => {
            let AdjointTarget::Input(in_idx) = adj.target else {
                unreachable!()
            };
            let target_dom = fwd_inputs[in_idx as usize].1;
            let acc_len = target_dom.count() * float_words as usize;
            let acc = (
                Schema::new(vec![Scalar::Int; 4]),
                Domain::Rows(acc_len as u32),
                vec![0u32; acc_len * 4],
            );
            let mut packed = Vec::new();
            if adj.cotangents_first {
                packed.extend_from_slice(cotangents);
                packed.extend_from_slice(fwd_inputs);
            } else {
                packed.extend_from_slice(fwd_inputs);
                packed.extend_from_slice(cotangents);
            }
            packed.push(acc);
            let (cpu_acc, jit_acc) = run_on_both(&adj.vjp, &packed, params, exec_domain);
            assert_eq!(
                jit_acc, cpu_acc,
                "JIT and CPU fixed-point IVec4 scatter accumulators must be bit-identical"
            );
            let recon = adj.reconstruct.as_ref().unwrap();
            let acc_in = vec![
                (
                    Schema::new(vec![Scalar::Int; 4]),
                    Domain::Rows(acc_len as u32),
                    jit_acc,
                ),
                fwd_inputs[in_idx as usize].clone(),
            ];
            run_on_both(recon, &acc_in, Vec::new(), target_dom)
        }
    }
}

#[test]
fn jit_matches_cpu_bit_identically_on_loops_branches_and_fixed_point_scatter() {
    let src = r#"
kernel ad.jit_check@1 {
    requires { field.read; field.write; }
    input x: Rows<Float>;
    input w: Rows<Float>;
    param a: Float = 0.7;
    output result: Rows<Float>;
    compute {
        let x0 = sample(x);
        let t1 = loop 8 with s = x0 {
            s + at(w, index() % 4) * sin(x0 + float(index()) * 0.3)
        };
        let t2 = loop 10 with s = t1 * 0.25 until s > 1.5 {
            tanh(s * a + 0.15) + 0.2 * s
        };
        let t3 = loop 40 with s = t2 * 0.3 {
            s * 0.9 + sin(s * a + 0.1) * 0.12
        };
        return t3;
    }
}
"#;
    let fwd = compile(src).unwrap();
    let xs: Vec<u32> = [-0.8f32, -0.1, 0.4, 0.9, 1.3]
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let ws: Vec<u32> = [0.5f32, -0.4, 0.8, 0.2]
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let cots: Vec<u32> = [1.0f32, -0.5, 0.75, 1.25, -0.9]
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let f_schema = Schema::new(vec![Scalar::Float]);
    let fwd_in = vec![
        (f_schema.clone(), Domain::Rows(5), xs),
        (f_schema.clone(), Domain::Rows(4), ws),
    ];
    let cot_in = vec![(f_schema, Domain::Rows(5), cots)];
    let params = vec![Value::Float(0.7)];

    for target in [
        AdjointTarget::Input(0),
        AdjointTarget::Input(1),
        AdjointTarget::Param(0),
    ] {
        let adj = adjoint(&fwd, target).unwrap();
        let (cpu, jit) = run_adjoint_both(&adj, &fwd_in, &cot_in, params.clone(), Domain::Rows(5));
        assert_eq!(
            jit, cpu,
            "JIT vs CPU mismatch for {target:?} (expected bit-identical words)"
        );
    }
}

#[test]
fn jit_matches_cpu_bit_identically_on_neural_live_loss_auto_adjoint() {
    let enc_src = include_str!("../../../../packages/neural.entpkg/kernels/encoding.ent");
    let net_src = include_str!("../../../../examples/neural-live/kernels/network.ent");
    let strip = |s: &str| -> String {
        s.lines()
            .filter(|l| {
                let t = l.trim_start();
                !t.starts_with("//!") && !t.starts_with("use ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let combined = format!("{}\n{}", strip(enc_src), strip(net_src));
    let extract = |want: &str| -> Validated {
        let mut decls = String::new();
        let mut target_kernel = String::new();
        let mut chars = combined.char_indices().peekable();
        while let Some(&(start, _)) = chars.peek() {
            let rest = &combined[start..];
            if rest.starts_with("kernel ")
                && (start == 0 || combined.as_bytes()[start - 1] == b'\n')
            {
                let mut depth = 0i32;
                let mut end = combined.len();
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
                let block = &combined[start..end];
                if block.starts_with(&format!("kernel {want}")) {
                    target_kernel = block.to_owned();
                }
            } else {
                let (_, ch) = chars.next().unwrap();
                decls.push(ch);
            }
        }
        let open = target_kernel.find('{').unwrap();
        let src = format!(
            "{}{{\n{decls}\n{}",
            &target_kernel[..open],
            &target_kernel[open + 1..]
        );
        compile(&src).unwrap()
    };

    let init_w = extract("neural_live.init_weights@1");
    let init_a = extract("neural_live.init_anchors@1");
    let loss = extract("neural_live.loss@1");

    let (w_cpu, w_jit) = run_on_both(&init_w, &[], Vec::new(), Domain::Rows(289));
    assert_eq!(w_cpu, w_jit);
    let (a_cpu, a_jit) = run_on_both(&init_a, &[], Vec::new(), Domain::Rows(256));
    assert_eq!(a_cpu, a_jit);

    let anchor_schema = Schema::new(vec![
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
    ]);
    let float_schema = Schema::new(vec![Scalar::Float]);
    let loss_schema = Schema::new(vec![Scalar::Float, Scalar::Int]);

    let fwd_in = vec![
        (anchor_schema, Domain::Rows(256), a_cpu),
        (float_schema, Domain::Rows(289), w_cpu),
    ];
    let cot_in = vec![(loss_schema, Domain::Rows(1), vec![0.5f32.to_bits(), 0u32])];

    let adj = adjoint(&loss, AdjointTarget::Input(1)).unwrap();
    let (cpu_g, jit_g) = run_adjoint_both(&adj, &fwd_in, &cot_in, Vec::new(), Domain::Rows(256));
    assert_eq!(cpu_g.len(), 289);
    assert_eq!(
        jit_g, cpu_g,
        "JIT and CPU auto-adjoint of neural_live.loss@1 must match bit-for-bit across all 289 weights"
    );
}

#[test]
fn nested_partial_early_returns_match_cpu_jit_and_adjoint() {
    let src = r#"
kernel ad.nested_return@1 {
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
    let module = compile(src).unwrap_or_else(|e| panic!("{e}"));
    let xs = [-2.0f32, -0.5, 0.5, 1.5, 3.0];
    let x_words: Vec<u32> = xs.iter().map(|v| v.to_bits()).collect();
    let f_schema = Schema::new(vec![Scalar::Float]);
    let dom = Domain::Rows(xs.len() as u32);
    let fwd_in = vec![(f_schema.clone(), dom, x_words)];
    let (fwd_cpu, fwd_jit) = run_on_both(&module, &fwd_in, Vec::new(), dom);
    assert_eq!(
        fwd_cpu, fwd_jit,
        "forward CPU and JIT must be bit-identical"
    );
    let fwd_vals: Vec<f32> = fwd_cpu.iter().map(|&w| f32::from_bits(w)).collect();
    // Analytic values:
    // -2.0 -> 10.0; -0.5 -> 3.75; 0.5 -> 4.25; 1.5 -> 5.25; 3.0 -> 28.0
    assert_eq!(fwd_vals, vec![10.0, 3.75, 4.25, 5.25, 28.0]);

    let cot = vec![(f_schema, dom, vec![1.0f32.to_bits(); xs.len()])];
    let adj = adjoint(&module, AdjointTarget::Input(0)).unwrap();
    let (g_cpu, g_jit) = run_adjoint_both(&adj, &fwd_in, &cot, Vec::new(), dom);
    assert_eq!(g_cpu, g_jit, "adjoint CPU and JIT must be bit-identical");
    let grads: Vec<f32> = g_cpu.iter().map(|&w| f32::from_bits(w)).collect();
    // Analytic derivatives d(eval)/dv:
    // -2.0 -> -5.0; -0.5 -> 0.5; 0.5 -> 0.5; 1.5 -> 2*1.5 + 2 = 5.0; 3.0 -> 6*3.0 = 18.0
    assert_eq!(grads, vec![-5.0, 0.5, 0.5, 5.0, 18.0]);
}
