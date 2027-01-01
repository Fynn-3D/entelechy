//! Full conformance matrix, fuzzing, SIMD (`NEON` 4-wide / `AVX2` 8-wide / `SSE4.1` 4-wide),
//! and inline scan-put bit-exact parity tests for the first-party zero-Cranelift native JIT.

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "native",
    any(target_arch = "aarch64", target_arch = "x86_64"),
    any(target_os = "macos", target_os = "linux", target_os = "windows")
))]

fn expected_simd_path() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "native.neon_4wide"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            "native.avx2_8wide"
        } else {
            "native.sse41_4wide"
        }
    }
}

use entelechy_abi::{Capabilities, Capability, Domain, Host, Invocation, Scope};
use entelechy_compiler::compile;
use entelechy_cpu::CpuBackend;
use entelechy_jit::native::NativeJitBackend;
use entelechy_rules::Backend;

fn all() -> Capabilities {
    Capability::ALL.into_iter().collect()
}

fn differences(cases: &[entelechy_conformance::Case]) -> Vec<String> {
    let native = NativeJitBackend::new().expect("native jit");
    let mut failures = Vec::new();
    for case in cases {
        let module = match compile(&case.source) {
            Ok(module) => module,
            Err(error) => {
                failures.push(format!("{}: does not compile: {error}", case.name));
                continue;
            }
        };
        let mut host = Host::new(case.room());
        let handles: Vec<_> = case
            .inputs
            .iter()
            .map(|(schema, domain, words)| {
                host.adopt(
                    entelechy_abi::FieldData::from_values(schema.clone(), *domain, words).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let invocation = Invocation {
            inputs: handles,
            params: case.params.clone(),
            domain: case.domain,
            context: case.context,
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu = match CpuBackend.execute(&module, &invocation, &mut scope) {
            Ok(outputs) => outputs,
            Err(error) => {
                failures.push(format!("{}: cpu fails: {error}", case.name));
                continue;
            }
        };
        let prepared = match native.prepare(&module) {
            Ok(prepared) => prepared,
            Err(error) => {
                failures.push(format!("{}: native refuses: {error}", case.name));
                continue;
            }
        };
        let mut scope = Scope::new(&mut host, all());
        let out = match native.execute(prepared.as_ref(), &module, &invocation, &mut scope) {
            Ok(outputs) => outputs,
            Err(error) => {
                failures.push(format!("{}: native fails: {error}", case.name));
                continue;
            }
        };
        if cpu.len() != out.len() {
            failures.push(format!(
                "{}: {} output(s) vs cpu's {}",
                case.name,
                out.len(),
                cpu.len()
            ));
            continue;
        }
        for (which, (a, b)) in cpu.iter().zip(&out).enumerate() {
            let reference = host.data(*a).unwrap().values().into_owned();
            let candidate = host.data(*b).unwrap().values().into_owned();
            let scalars = host.schema(*a).unwrap().scalars().to_vec();
            if let Some(mismatch) =
                entelechy_conformance::compare(&scalars, &reference, &candidate, 0.0, 0.0)
            {
                failures.push(format!("{}: output {which}: {mismatch}", case.name));
            }
        }
    }
    failures
}

#[test]
fn native_every_feature_under_every_mode_matches_interpreter() {
    let cases = entelechy_conformance::cases();
    let failures = differences(&cases);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn native_every_64_bit_feature_matches_interpreter() {
    let cases = entelechy_conformance::wide_cases();
    let failures = differences(&cases);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn native_every_long_feature_matches_interpreter() {
    let cases = entelechy_conformance::long_cases();
    let failures = differences(&cases);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn native_every_scatter_shape_matches_interpreter() {
    let cases = entelechy_conformance::shape_cases();
    let failures = differences(&cases);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn native_extents_past_float_precision_match_interpreter() {
    let cases = entelechy_conformance::large_cases();
    let failures = differences(&cases);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn native_integer_sums_are_whole_totals() {
    let backend = NativeJitBackend::new().expect("native jit");
    let failures: Vec<String> = entelechy_conformance::sum_cases()
        .iter()
        .filter_map(|(case, want)| {
            let module = compile(&case.source).unwrap_or_else(|e| panic!("{}: {e}", case.name));
            let mut host = Host::new(1 << 22);
            let inputs = case
                .inputs
                .iter()
                .map(|(schema, domain, words)| {
                    host.adopt(
                        entelechy_abi::FieldData::from_values(schema.clone(), *domain, words)
                            .unwrap(),
                    )
                    .unwrap()
                })
                .collect();
            let inv = Invocation {
                inputs,
                params: case.params.clone(),
                domain: case.domain,
                context: case.context,
            };
            let mut scope = Scope::new(&mut host, all());
            let outcome = backend
                .prepare(&module)
                .map_err(entelechy_rules::ExecutionError::Device)
                .and_then(|prep| backend.execute(prep.as_ref(), &module, &inv, &mut scope))
                .and_then(|outs| Ok(scope.values(outs[0])?.into_owned()));
            want.judge(&outcome)
                .map(|why| format!("{}: {why}", case.name))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn native_random_kernels_match_interpreter() {
    let native = NativeJitBackend::new().expect("native jit");
    let cases = entelechy_conformance::random::cases(0x0f1a, 200);
    let mut failures = Vec::new();
    let mut failed_alike = 0usize;
    for case in &cases {
        let module = match compile(&case.source) {
            Ok(module) => module,
            Err(error) => {
                failures.push(format!("{}: does not compile: {error}", case.name));
                continue;
            }
        };
        let mut host = Host::new(1 << 22);
        let handles: Vec<_> = case
            .inputs
            .iter()
            .map(|(schema, domain, words)| {
                host.adopt(
                    entelechy_abi::FieldData::from_values(schema.clone(), *domain, words).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let inv = Invocation {
            inputs: handles,
            params: case.params.clone(),
            domain: case.domain,
            context: case.context,
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu = CpuBackend.execute(&module, &inv, &mut scope);
        let prepared = match native.prepare(&module) {
            Ok(p) => p,
            Err(error) => {
                failures.push(format!("{}: native refuses: {error}", case.name));
                continue;
            }
        };
        let mut scope = Scope::new(&mut host, all());
        let out = native.execute(prepared.as_ref(), &module, &inv, &mut scope);
        match (cpu, out) {
            (Ok(a), Ok(b)) => {
                for (which, (a, b)) in a.iter().zip(&b).enumerate() {
                    let reference = host.data(*a).unwrap().values().into_owned();
                    let candidate = host.data(*b).unwrap().values().into_owned();
                    let scalars = host.schema(*a).unwrap().scalars().to_vec();
                    if let Some(mismatch) =
                        entelechy_conformance::compare(&scalars, &reference, &candidate, 0.0, 0.0)
                    {
                        failures.push(format!("{}: output {which}: {mismatch}", case.name));
                    }
                }
            }
            (Err(a), Err(b)) if a == b => failed_alike += 1,
            (a, b) => failures.push(format!(
                "{}: cpu {} vs native {}",
                case.name,
                a.map_or_else(|e| format!("fails: {e}"), |_| "runs".into()),
                b.map_or_else(|e| format!("fails: {e}"), |_| "runs".into()),
            )),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} random cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert!(
        failed_alike * 2 < cases.len(),
        "{failed_alike} of {} failed",
        cases.len()
    );
}

#[test]
fn native_neon_4wide_lut_and_notes_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    let module = compile(
        "kernel demo.native_neon@1 {
            requires { field.read; field.write; }
            input ops: Rows<Int>;
            output color: Rows<Vec4>;
            compute {
                let raw = sample(ops);
                let cycles = match raw {
                    -2 => 11,
                    -1 => 22,
                    0 => 4,
                    1 => 7,
                    2 | 3 => 12,
                    5 => 16,
                    _ => 99,
                };
                let pal = match raw & 7 {
                    0 => vec4(0.1, 0.2, 0.3, 1.0),
                    1 => vec4(0.4, 0.5, 0.6, 1.0),
                    2 => vec4(0.7, 0.8, 0.9, 1.0),
                    3 => vec4(1.0, 0.0, 0.5, 1.0),
                    _ => vec4(0.0, 0.0, 0.0, 1.0),
                };
                let lo = raw & 255;
                let hi = (raw >>> 8) & 255;
                let packed = (hi << 8) | lo;
                let prod = packed * 3 - lo + (cycles & 255);
                return pal + vec4(float(prod), sin(float(lo) * 0.1), cos(float(hi) * 0.1), 0.0);
            }
        }",
    )
    .expect("valid kernel");
    let prep = native.prepare(&module).expect("prepare");
    let inputs_raw: Vec<i32> = vec![
        i32::MIN,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        1024,
        i32::MAX,
        17,
        42,
        99,
        12345,
    ];
    let words: Vec<u32> = inputs_raw.iter().map(|&v| v as u32).collect();
    let run_one = |use_native: bool| -> Vec<u32> {
        let mut host = Host::new(1 << 20);
        let h_in = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(words.len() as u32),
                    words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_in],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(words.len() as u32),
        };
        let mut scope = Scope::new(&mut host, all());
        let outs = if use_native {
            native
                .execute(prep.as_ref(), &module, &inv, &mut scope)
                .expect("native run")
        } else {
            CpuBackend
                .execute(&module, &inv, &mut scope)
                .expect("cpu run")
        };
        host.data(outs[0]).unwrap().storage().to_vec()
    };

    assert_eq!(run_one(true), run_one(false));
    let notes = native.compile_notes();
    let note = notes
        .iter()
        .find(|n| n.kernel == "demo.native_neon@1")
        .expect("native compile note recorded");
    let expected = expected_simd_path();
    assert_eq!(
        note.path, expected,
        "expected SIMD ({expected}), got {note:?}"
    );
    assert!(note.elided_checks >= 3);
    assert!(note.const_match_tables >= 2);
}

#[test]
fn native_inline_scan_put_wide_and_narrow_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    let module = compile(
        "kernel test.native_scan_put@1 {
            budget 200000;
            requires { field.read; field.write; }
            input steps: Rows<Int>;
            memory ram_u8: Rows<Int as u8>;
            memory ram_i16: Rows<Int as i16>;
            memory bus: Rows<Int>;
            memory vecs: Rows<Vec2>;
            output result: Rows<Int>;
            fn read_u8(ram_u8: Rows<Int as u8>, addr: Int) -> Int {
                return at(ram_u8, addr) & 0xFF;
            }
            fn step_hw(
                ram_u8: Rows<Int as u8>,
                ram_i16: Rows<Int as i16>,
                bus: Rows<Int>,
                vecs: Rows<Vec2>,
                k: Int
            ) -> Int {
                let addr8 = k * 5000;
                put(ram_u8, addr8, k * 13 + 7);
                put(ram_u8, -1, 99);
                put(ram_u8, 40000, 99);
                put(ram_u8, 1, read_u8(ram_u8, 1));
                put(ram_i16, k * 2500, -1000 + k * 37);
                put(bus, k * 4100, k * 101 + 3);
                put(bus, -5, 777);
                put(vecs, k * 2100, vec2(float(k), float(k) * 0.5));
                return read_u8(ram_u8, addr8) + at(bus, k * 4100);
            }
            scan over steps with acc = 0 {
                let s = step_hw(ram_u8, ram_i16, bus, vecs, index());
                return acc + s;
            }
        }",
    )
    .expect("valid scan kernel");
    let prep = native.prepare(&module).expect("prepare");
    let run_frames = |use_native: bool| -> Vec<Vec<u32>> {
        let mut host = Host::new(1 << 23);
        let h_steps = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(6),
                    vec![0, 1, 2, 3, 4, 5],
                )
                .unwrap(),
            )
            .unwrap();
        let u8_schema = entelechy_abi::Schema::encoded(
            vec![entelechy_abi::Scalar::Int],
            vec![entelechy_abi::Encoding::U8],
        )
        .unwrap();
        let i16_schema = entelechy_abi::Schema::encoded(
            vec![entelechy_abi::Scalar::Int],
            vec![entelechy_abi::Encoding::I16],
        )
        .unwrap();
        let int_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
        let vec2_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 2]);
        let mut h_u8 = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    u8_schema.clone(),
                    Domain::Rows(32000),
                    vec![0u32; u8_schema.storage_words(32000)],
                )
                .unwrap(),
            )
            .unwrap();
        let mut h_i16 = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    i16_schema.clone(),
                    Domain::Rows(16000),
                    vec![0u32; i16_schema.storage_words(16000)],
                )
                .unwrap(),
            )
            .unwrap();
        let mut h_bus = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    int_schema,
                    Domain::Rows(25000),
                    vec![0u32; 25000],
                )
                .unwrap(),
            )
            .unwrap();
        let mut h_vecs = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    vec2_schema,
                    Domain::Rows(12000),
                    vec![0u32; 24000],
                )
                .unwrap(),
            )
            .unwrap();

        let mut last = Vec::new();
        for _ in 0..3 {
            let inv = Invocation {
                inputs: vec![h_steps, h_u8, h_i16, h_bus, h_vecs],
                params: vec![],
                context: entelechy_abi::Context::default(),
                domain: Domain::Rows(6),
            };
            let outs = {
                let mut scope = Scope::new(&mut host, all());
                if use_native {
                    native
                        .execute(prep.as_ref(), &module, &inv, &mut scope)
                        .expect("native scan")
                } else {
                    CpuBackend
                        .execute(&module, &inv, &mut scope)
                        .expect("cpu scan")
                }
            };
            for old in [h_u8, h_i16, h_bus, h_vecs] {
                host.release(old).unwrap();
            }
            h_u8 = outs[1];
            h_i16 = outs[2];
            h_bus = outs[3];
            h_vecs = outs[4];
            last = outs;
        }
        last.into_iter()
            .map(|h| host.data(h).unwrap().storage().to_vec())
            .collect()
    };

    assert_eq!(run_frames(true), run_frames(false));
}

#[test]
fn native_neon_4wide_turbo_paths_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    // Exercises ALL Turbo Pass 2-4 4-wide NEON paths together:
    // - 4-wide helper functions (nested call -> helper -> helper)
    // - non-constant `match` arms with divergent execution
    // - `bound`/`until` masked loops with carried struct aliasing & work budget
    // - inline 2D `at_linear` (exact `.5` centers, fractional, negative, OOB)
    // - speculative checked-int (`+`, `-`, `*`, `/`, `%`, unary `-`) + exact trap replay!
    let module = compile(
        "kernel test.native_turbo_neon@1 {
            budget 50000;
            requires { field.read; field.write; }
            input img: Grid<Vec4>;
            input keys: Grid<Int>;
            output out: Grid<Vec4>;
            fn leaf_mix(a: Vec4, k: Int) -> Vec4 {
                return match k {
                    0 => a * 0.5 + vec4(0.1, 0.2, 0.3, 1.0),
                    1 | 2 => vec4(a.y, a.z, a.x, float(k * 3 - 1)),
                    _ => a + vec4(float(k / 2), float(k % 3), 0.0, 0.0),
                };
            }
            fn outer_step(img: Grid<Vec4>, p: Vec2, k: Int) -> Vec4 {
                let s0 = at_linear(img, p + 0.5);
                let s1 = at_linear(img, p * 0.75 + vec2(0.25, -0.5));
                let acc = loop k + 2 with v = s0 {
                    if index() >= 5 && v.x > 2.0 {
                        break v;
                    }
                    leaf_mix(v + s1 * 0.25, k + index())
                };
                return acc;
            }
            compute {
                let k = sample(keys);
                let checked = k + 1;
                let res = outer_step(img, coord(), checked - 1);
                return res;
            }
        }",
    )
    .expect("valid turbo neon kernel");
    let prep = native.prepare(&module).expect("prepare");

    let run_grid = |keys_vals: Vec<i32>, use_native: bool| {
        let mut host = Host::new(1 << 21);
        let w = 8u32;
        let h = 4u32;
        let mut img_words = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                img_words.push(((x + 1) as f32 * 0.25).to_bits());
                img_words.push(((y + 1) as f32 * 0.33).to_bits());
                img_words.push((((x + y) as f32) * 0.1).to_bits());
                img_words.push(1.0f32.to_bits());
            }
        }
        let h_img = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]),
                    Domain::Grid(w, h),
                    img_words,
                )
                .unwrap(),
            )
            .unwrap();
        let h_keys = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Grid(w, h),
                    keys_vals.into_iter().map(|v| v as u32).collect(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_img, h_keys],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Grid(w, h),
        };
        let mut scope = Scope::new(&mut host, all());
        let res = if use_native {
            native.execute(prep.as_ref(), &module, &inv, &mut scope)
        } else {
            CpuBackend.execute(&module, &inv, &mut scope)
        };
        res.map(|outs| host.data(outs[0]).unwrap().storage().to_vec())
    };

    // 1. Clean execution across divergent lanes: exact bit-for-bit parity with CpuBackend!
    let clean_keys: Vec<i32> = (0..32).map(|i| (i % 7) - 2).collect();
    let got = run_grid(clean_keys.clone(), true).expect("native clean run");
    let exp = run_grid(clean_keys, false).expect("cpu clean run");
    assert_eq!(got, exp);

    let notes = native.compile_notes();
    let note = notes
        .iter()
        .find(|n| n.kernel == "test.native_turbo_neon@1")
        .expect("compile note");
    let expected = expected_simd_path();
    assert_eq!(
        note.path, expected,
        "expected SIMD ({expected}) for turbo kernel, got {note:?}"
    );

    // 2. Speculative integer overflow in lane 13 (`i32::MAX + 1`): MUST trap & report
    // exact same error + failing coordinate as CpuBackend!
    let mut trap_keys = vec![0i32; 32];
    trap_keys[13] = i32::MAX;
    let err_native = run_grid(trap_keys.clone(), true).expect_err("expected overflow trap");
    let err_cpu = run_grid(trap_keys, false).expect_err("expected cpu overflow trap");
    assert_eq!(err_native, err_cpu);
}

#[test]
fn native_4wide_simd_edge_cases_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    // Exercises 4-wide SIMD edge cases on both AArch64 NEON and x86-64 SSE4.1:
    // - IEEE-754 minNum/maxNum signed zeros and NaN-giving-way
    // - saturating float->int conversions (NaN, +-Inf, out-of-range)
    // - single-rounding fma
    // - SignedDivMagic constant / and % for negative & positive divisors
    // - row-invariant LICM + uniform If/Match/Loop
    // - dynamic integer / and % trap replay without hardware #DE/SIGFPE
    let module = compile(
        "kernel test.native_simd_edges@1 {
            requires { field.read; field.write; }
            input fa: Grid<Float>;
            input fb: Grid<Float>;
            input ia: Grid<Int>;
            input ib: Grid<Int>;
            output out: Grid<Vec4>;
            compute {
                let a = sample(fa);
                let b = sample(fb);
                let x = sample(ia);
                let y = sample(ib);
                let c = coord();
                let row_tag = int(c.y) % 3;
                let row_bias = if row_tag == 0 {
                    1.25
                } else {
                    match row_tag {
                        1 => 2.5,
                        _ => -0.75,
                    }
                };
                let lo = min(a, b);
                let hi = max(a, b);
                let f = fma(lo, 0.5, hi + row_bias);
                let qm = add_wrap(
                    add_wrap(x / 7, x % -3),
                    add_wrap(add_wrap(x / -2, x % 10), add_wrap(x / y, x % y)),
                );
                let sat = add_wrap(int(a * 1e20), int(b));
                return vec4(lo, hi, f, float(add_wrap(qm, sat)));
            }
        }",
    )
    .expect("valid simd edges kernel");
    let prep = native.prepare(&module).expect("prepare");

    let run_case = |fa_v: Vec<f32>, fb_v: Vec<f32>, ia_v: Vec<i32>, ib_v: Vec<i32>, use_native| {
        let mut host = Host::new(1 << 21);
        let w = 8u32;
        let h = 4u32;
        let adopt_f = |host: &mut Host, v: Vec<f32>| {
            host.adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Grid(w, h),
                    v.into_iter().map(f32::to_bits).collect(),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let adopt_i = |host: &mut Host, v: Vec<i32>| {
            host.adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Grid(w, h),
                    v.into_iter().map(|n| n as u32).collect(),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let h_fa = adopt_f(&mut host, fa_v);
        let h_fb = adopt_f(&mut host, fb_v);
        let h_ia = adopt_i(&mut host, ia_v);
        let h_ib = adopt_i(&mut host, ib_v);
        let inv = Invocation {
            inputs: vec![h_fa, h_fb, h_ia, h_ib],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Grid(w, h),
        };
        let mut scope = Scope::new(&mut host, all());
        let res = if use_native {
            native.execute(prep.as_ref(), &module, &inv, &mut scope)
        } else {
            CpuBackend.execute(&module, &inv, &mut scope)
        };
        res.map(|outs| host.data(outs[0]).unwrap().storage().to_vec())
    };

    let mut fa_v = vec![0.0f32; 32];
    let mut fb_v = vec![0.0f32; 32];
    let mut ia_v = vec![0i32; 32];
    let mut ib_v = vec![1i32; 32];
    let float_pairs: [(f32, f32); 8] = [
        (-0.0, 0.0),
        (0.0, -0.0),
        (f32::NAN, 1.5),
        (1.5, f32::NAN),
        (f32::INFINITY, -f32::INFINITY),
        (-f32::INFINITY, f32::NAN),
        (2.147_483_6e9, -2.147_483_6e9),
        (-3.25, 4.75),
    ];
    let int_pairs: [(i32, i32); 8] = [
        (i32::MIN, 2),
        (i32::MAX, -3),
        (-1, -1),
        (0, 7),
        (-1000, -7),
        (1000, 3),
        (i32::MIN + 1, -1),
        (42, -5),
    ];
    for i in 0..32 {
        fa_v[i] = float_pairs[i % 8].0;
        fb_v[i] = float_pairs[i % 8].1;
        ia_v[i] = int_pairs[i % 8].0;
        ib_v[i] = int_pairs[i % 8].1;
    }

    let got = run_case(fa_v.clone(), fb_v.clone(), ia_v.clone(), ib_v.clone(), true)
        .expect("native clean edges");
    let exp = run_case(
        fa_v.clone(),
        fb_v.clone(),
        ia_v.clone(),
        ib_v.clone(),
        false,
    )
    .expect("cpu clean edges");
    assert_eq!(got, exp);

    let notes = native.compile_notes();
    let note = notes
        .iter()
        .find(|n| n.kernel == "test.native_simd_edges@1")
        .expect("compile note");
    let expected = expected_simd_path();
    assert_eq!(
        note.path, expected,
        "expected SIMD ({expected}) for edge kernel, got {note:?}"
    );

    // Division by zero in lane 11 -> must NOT SIGFPE; must match CpuBackend error!
    let mut ib_zero = ib_v.clone();
    ib_zero[11] = 0;
    assert_eq!(
        run_case(
            fa_v.clone(),
            fb_v.clone(),
            ia_v.clone(),
            ib_zero.clone(),
            true
        )
        .unwrap_err(),
        run_case(fa_v.clone(), fb_v.clone(), ia_v.clone(), ib_zero, false).unwrap_err(),
    );

    // Signed overflow (`i32::MIN / -1`) in lane 19 -> must NOT SIGFPE; must match CpuBackend!
    let mut ia_ovf = ia_v;
    let mut ib_ovf = ib_v;
    ia_ovf[19] = i32::MIN;
    ib_ovf[19] = -1;
    assert_eq!(
        run_case(
            fa_v.clone(),
            fb_v.clone(),
            ia_ovf.clone(),
            ib_ovf.clone(),
            true
        )
        .unwrap_err(),
        run_case(fa_v, fb_v, ia_ovf, ib_ovf, false).unwrap_err(),
    );
}

#[test]
fn native_4wide_simd_host_subscript_stencil_and_bitops_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    // Exercises ALL newly vectorized 4-wide SIMD features on both AArch64 NEON and x86-64 SSE4.1:
    // - host input ops: pointer_down, uniform & non-uniform key/button/stick
    // - const-array & dynamic-array Op::Subscript (uniform, const, and divergent indices)
    // - 2D affine stencil `at(img, coord() + vec2(dx, dy))` across interior + borders
    // - full 32-bit bit/unsigned intrinsics: popcount, clz, ctz, rotl, rotr, mulhi, umulhi, udiv, urem
    // - udiv-by-zero speculative trap replay (zero hardware #DE/SIGFPE)
    let module = compile(
        "kernel test.native_simd_full@1 {
            requires { field.read; field.write; input.read; }
            input img: Grid<Vec4>;
            input ia: Grid<Int>;
            input ib: Grid<Int>;
            param scheme: Int = 2;
            output out: Grid<Vec4>;
            compute {
                let c = coord();
                let x = sample(ia);
                let y = sample(ib);
                let left = at(img, c + vec2(-1.0, 0.0));
                let right = at(img, c + vec2(1.0, 0.0));
                let up = at(img, c - vec2(0.0, 1.0));
                let down = at(img, c + vec2(0.0, 1.0));
                let pal = [vec3(0.1, 0.2, 0.3), vec3(0.4, 0.5, 0.6), vec3(0.7, 0.8, 0.9), vec3(1.0, 0.5, 0.25)];
                let p_u = pal[scheme];
                let p_d = pal[x];
                let dyn_arr = [left.x, right.y, up.z, down.w];
                let d_u = dyn_arr[scheme];
                let d_d = dyn_arr[x];
                let bits = add_wrap(
                    add_wrap(popcount(x), clz(x)),
                    add_wrap(add_wrap(ctz(x), rotl(x, y)), rotr(x, y)),
                );
                let muls = add_wrap(add_wrap(mulhi(x, y), umulhi(x, y)), add_wrap(udiv(x, y), urem(x, y)));
                let host = (if pointer_down() { 1.0 } else { 0.0 })
                    + (if key(65) { 2.0 } else { 0.0 })
                    + (if button(x & 3) { 4.0 } else { 0.0 })
                    + stick(0).x + stick(x & 7).y;
                let rgb = (left.xyz + right.xyz + up.xyz + down.xyz) * 0.25 + p_u * 0.5 + p_d * 0.25;
                return vec4(rgb + vec3(d_u, d_d, host), float(add_wrap(bits, muls)));
            }
        }",
    )
    .expect("valid full simd kernel");
    let prep = native.prepare(&module).expect("prepare");

    let run_case = |ia_v: Vec<i32>, ib_v: Vec<i32>, use_native: bool| {
        let mut host = Host::new(1 << 21);
        let w = 12u32;
        let h = 4u32;
        let mut img_words = Vec::with_capacity((w * h * 4) as usize);
        for yy in 0..h {
            for xx in 0..w {
                img_words.push(((xx + 1) as f32 * 0.1).to_bits());
                img_words.push(((yy + 1) as f32 * 0.2).to_bits());
                img_words.push((((xx ^ yy) + 1) as f32 * 0.05).to_bits());
                img_words.push(1.0f32.to_bits());
            }
        }
        let h_img = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]),
                    Domain::Grid(w, h),
                    img_words,
                )
                .unwrap(),
            )
            .unwrap();
        let adopt_i = |host: &mut Host, v: Vec<i32>| {
            host.adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Grid(w, h),
                    v.into_iter().map(|n| n as u32).collect(),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let h_ia = adopt_i(&mut host, ia_v);
        let h_ib = adopt_i(&mut host, ib_v);
        let mut ctx = entelechy_abi::Context::default();
        ctx.input.set_button(0, true);
        ctx.input.set_button(2, true);
        ctx.input.set_key(65, true);
        ctx.input.sticks = [[0.25, -0.5], [-0.75, 0.5], [0.1, 0.2]];
        let inv = Invocation {
            inputs: vec![h_img, h_ia, h_ib],
            params: vec![entelechy_abi::Value::Int(2)],
            context: ctx,
            domain: Domain::Grid(w, h),
        };
        let mut scope = Scope::new(&mut host, all());
        let res = if use_native {
            native.execute(prep.as_ref(), &module, &inv, &mut scope)
        } else {
            CpuBackend.execute(&module, &inv, &mut scope)
        };
        res.map(|outs| host.data(outs[0]).unwrap().storage().to_vec())
    };

    let samples: [(i32, i32); 8] = [
        (0, 1),
        (-1, 3),
        (i32::MIN, 7),
        (i32::MAX, -5),
        (0x1234_5678, 13),
        (0x0000_0080, 31),
        (-42, 32),
        (1, -1),
    ];
    let mut ia_v = vec![0i32; 48];
    let mut ib_v = vec![1i32; 48];
    for i in 0..48 {
        ia_v[i] = samples[i % 8].0;
        ib_v[i] = samples[i % 8].1;
    }

    let got = run_case(ia_v.clone(), ib_v.clone(), true).expect("native full simd");
    let exp = run_case(ia_v.clone(), ib_v.clone(), false).expect("cpu full simd");
    assert_eq!(got, exp);

    let notes = native.compile_notes();
    let note = notes
        .iter()
        .find(|n| n.kernel == "test.native_simd_full@1" && n.path.starts_with("native."))
        .expect("compile note");
    let expected = expected_simd_path();
    assert_eq!(
        note.path, expected,
        "expected SIMD ({expected}) for full kernel, got {note:?}"
    );

    // Unsigned div-by-zero in lane 29: must NOT raise SIGFPE; must match CpuBackend!
    let mut ib_zero = ib_v;
    ib_zero[29] = 0;
    assert_eq!(
        run_case(ia_v.clone(), ib_zero.clone(), true).unwrap_err(),
        run_case(ia_v, ib_zero, false).unwrap_err(),
    );
}

#[test]
fn native_tier2_live_param_specialization_and_dynamic_retarget_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");
    let module = compile(
        "kernel test.native_tier2_spec@1 {
            requires { field.read; field.write; }
            input src: Grid<Float>;
            param mode: Int = 0;
            param gain: Float = 1.5;
            output out: Grid<Float>;
            compute {
                let c = coord();
                let a = sample(src);
                let r = at(src, c + vec2(1.0, 0.0));
                let l = at(src, c - vec2(1.0, 0.0));
                let u = at(src, c + vec2(0.0, 1.0));
                let d = at(src, c - vec2(0.0, 1.0));
                let lap = (r + l + u + d) * 0.25 - a;
                let base = if mode == 0 {
                    a + lap * gain
                } else {
                    a * gain - lap * 0.5
                };
                return base;
            }
        }",
    )
    .expect("valid tier2 kernel");
    let prep = native.prepare(&module).expect("prepare");

    let run_both = |mode: i32, gain: f32| {
        let mut host = Host::new(1 << 22);
        let w = 64u32;
        let h = 64u32;
        let words: Vec<u32> = (0..(w * h))
            .map(|i| (((i % 97) as f32) * 0.03125 - 1.0).to_bits())
            .collect();
        let h_src = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Grid(w, h),
                    words,
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_src],
            params: vec![
                entelechy_abi::Value::Int(mode),
                entelechy_abi::Value::Float(gain),
            ],
            context: entelechy_abi::Context::default(),
            domain: Domain::Grid(w, h),
        };
        let nw = {
            let mut scope = Scope::new(&mut host, all());
            let outs = native
                .execute(prep.as_ref(), &module, &inv, &mut scope)
                .expect("native");
            host.data(outs[0]).unwrap().storage().to_vec()
        };
        let cw = {
            let mut scope = Scope::new(&mut host, all());
            let outs = CpuBackend.execute(&module, &inv, &mut scope).expect("cpu");
            host.data(outs[0]).unwrap().storage().to_vec()
        };
        (nw, cw)
    };

    // Trigger Tier-2 specialization for (0, 1.5), wait briefly for async publish, verify parity.
    for _ in 0..6 {
        let (nw, cw) = run_both(0, 1.5);
        assert_eq!(nw, cw);
    }
    for _ in 0..40 {
        if native
            .compile_notes()
            .iter()
            .any(|n| n.kernel == "test.native_tier2_spec@1" && n.path.starts_with("native_tier2."))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let (nw, cw) = run_both(0, 1.5);
    assert_eq!(nw, cw);

    // Change params mid-flight -> zero-stutter fallback + dynamic re-specialization parity.
    for _ in 0..6 {
        let (nw, cw) = run_both(1, 2.25);
        assert_eq!(nw, cw);
    }
    // Switch back -> hits cached Tier-2 variant cleanly.
    let (nw_back, cw_back) = run_both(0, 1.5);
    assert_eq!(nw_back, cw_back);
}

#[test]
fn native_overdrive_edge_cases_match_cpu() {
    let native = NativeJitBackend::new().expect("native jit");

    // 1. Wide struct stack-to-stack & reg-to-stack cyclic swaps with float Const32 literals
    //    (directly locks `emit_parallel_moves` scratch safety on both x86-64 and AArch64!).
    {
        let module = compile(
            "kernel test.native_parallel_cycle_swap@1 {
                requires { field.read; field.write; }
                input seed: Rows<Int>;
                output out: Rows<Vec4>;
                struct BigCycle {
                    i0: Int; i1: Int; i2: Int; i3: Int;
                    i4: Int; i5: Int; i6: Int; i7: Int;
                    i8: Int; i9: Int; i10: Int; i11: Int;
                    f0: Float; f1: Float; f2: Float; f3: Float;
                    f4: Float; f5: Float; f6: Float; f7: Float;
                    f8: Float; f9: Float;
                }
                fn mix12(
                    a0: Float, a1: Float, a2: Float, a3: Float,
                    a4: Float, a5: Float, a6: Float, a7: Float,
                    a8: Float, a9: Float, k0: Int, k1: Int
                ) -> Float {
                    return fma(a0, a1, a2) + fma(a3, a4, a5) + fma(a6, a7, a8) + a9
                        + float(ctz(k0) + ctz(k1));
                }
                scan over seed with acc = vec4(0.0, 0.0, 0.0, 0.0) {
                    let s = at(seed, index());
                    let init = BigCycle {
                        i0: s, i1: s + 1, i2: s + 2, i3: s + 3,
                        i4: s + 4, i5: s + 5, i6: s + 6, i7: s + 7,
                        i8: s + 8, i9: s + 9, i10: s + 10, i11: s + 11,
                        f0: 3.1415927, f1: 2.7182817, f2: 1.618034, f3: -0.33333334,
                        f4: 0.70710677, f5: -7.125, f6: 19.375, f7: 0.0009765625,
                        f8: -0.0, f9: 42.125
                    };
                    let st = loop 9 with c = init {
                        let idx = index();
                        // Full 12-int cyclic rotation + 10-float cyclic rotation + float Const32 mix.
                        if (idx & 1) == 0 {
                            BigCycle {
                                i0: c.i1, i1: c.i2, i2: c.i3, i3: c.i4,
                                i4: c.i5, i5: c.i6, i6: c.i7, i7: c.i8,
                                i8: c.i9, i9: c.i10, i10: c.i11, i11: c.i0,
                                f0: c.f1, f1: c.f2, f2: c.f3, f3: c.f4,
                                f4: c.f5, f5: c.f6, f6: c.f7, f7: c.f8,
                                f8: c.f9, f9: 1.4142135
                            }
                        } else {
                            BigCycle {
                                i0: c.i11, i1: c.i0, i2: c.i9, i3: c.i2,
                                i4: c.i7, i5: c.i4, i6: c.i5, i7: c.i6,
                                i8: c.i3, i9: c.i8, i10: c.i1, i11: c.i10,
                                f0: c.f9, f1: c.f0, f2: c.f7, f3: c.f2,
                                f4: c.f5, f5: c.f4, f6: c.f3, f7: c.f6,
                                f8: c.f1, f9: c.f8
                            }
                        }
                    };
                    let m = mix12(
                        st.f9, st.f8, st.f7, st.f6, st.f5, st.f4, st.f3, st.f2, st.f1, st.f0,
                        st.i0, st.i11
                    );
                    let sum_i = st.i0 + st.i1 * 2 + st.i2 * 3 + st.i3 * 5
                        + st.i4 * 7 + st.i5 * 11 + st.i6 * 13 + st.i7 * 17
                        + st.i8 * 19 + st.i9 * 23 + st.i10 * 29 + st.i11 * 31;
                    let sum_f = st.f0 + st.f1 + st.f2 + st.f3 + st.f4
                        + st.f5 + st.f6 + st.f7 + st.f8 + st.f9;
                    return acc + vec4(float(sum_i), sum_f, m, float(ctz(0) + ctz(-2147483647 - 1)));
                }
            }",
        )
        .expect("compile parallel cycle swap");
        let prep = native.prepare(&module).expect("prepare");
        let mut host = Host::new(1 << 20);
        let h_seed = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(1),
                    vec![7u32],
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_seed],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(1),
        };
        let nw = {
            let mut scope = Scope::new(&mut host, all());
            let o = native
                .execute(prep.as_ref(), &module, &inv, &mut scope)
                .unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        let cw = {
            let mut scope = Scope::new(&mut host, all());
            let o = CpuBackend.execute(&module, &inv, &mut scope).unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        assert_eq!(nw, cw, "parallel cycle swap / 28-FPR helper mismatch");
    }

    // 2. 4-wide SIMD: coalesced loop-tail `if` (both `otherwise == carried` and mirror
    //    `then == carried`, nested tail `if`, cross-lane swap, `until` inactive-lane safety,
    //    nested pure-branchless `if`, and 16+ live values across multi-lane `call_ext`!).
    {
        let module = compile(
            "kernel test.native_simd_coalesce_and_ext@1 {
                budget 50000;
                requires { field.read; field.write; }
                input src: Grid<Vec4>;
                param k: Float = 0.75;
                output out: Grid<Vec4>;
                struct Acc { a: Float; b: Float; c: Int; d: Int; }
                fn ext_pressure(p: Vec3, k: Float) -> Vec3 {
                    let v0 = p.x + 0.1;
                    let v1 = p.y + 0.2;
                    let v2 = p.z + 0.3;
                    let v3 = v0 * 1.1 - v1;
                    let v4 = v1 * 1.2 - v2;
                    let v5 = v2 * 1.3 - v0;
                    let v6 = v3 + v4;
                    let v7 = v4 + v5;
                    let v8 = v5 + v3;
                    let s = sin(vec3(v0, v1, v2));
                    let pw = pow(vec3(abs(v3) + 0.5, abs(v4) + 0.5, abs(v5) + 0.5), vec3(1.25, 0.75, 1.5));
                    let rm = vec3(v6, v7, v8) % vec3(1.7, 2.3, 1.9);
                    let uk = sin(k) + cos(k * 1.5) + pow(abs(k) + 1.0, 0.5);
                    return s + pw + rm + vec3(v0 + v3 + v6 + uk, v1 + v4 + v7 - uk, v2 + v5 + v8);
                }
                compute {
                    let c = coord();
                    let s0 = sample(src);
                    let ix = int(c.x);
                    let iy = int(c.y);

                    // A) Unmasked loop with cross-lane swap inside coalesced tail `if`.
                    let st1 = loop 6 with cur = Acc { a: s0.x, b: s0.y, c: ix, d: iy } {
                        let j = index();
                        if ((cur.c + j) & 1) == 0 {
                            Acc { a: cur.b + 0.25, b: cur.a - 0.125, c: cur.d + 1, d: cur.c }
                        } else {
                            cur
                        }
                    };

                    // B) Masked `until` loop with divergent lane exit + nested coalesced `if`
                    //    (both `otherwise == carried` AND mirror `then == carried`) + pure branchless.
                    let st2 = loop 12 with cur = st1 {
                        if cur.c >= (ix + 4 + (ix & 3)) {
                            break cur;
                        }
                        let j = index();
                        let active_hit = ((ix + j) & 3) != 0;
                        if active_hit {
                            let inner_skip = ((iy + j) & 3) == 1;
                            if inner_skip {
                                cur
                            } else {
                                let bonus = if cur.a > cur.b {
                                    if cur.a > 1.0 { 0.5 } else { 0.25 }
                                } else {
                                    -0.125
                                };
                                let ep = ext_pressure(vec3(cur.a, cur.b, float(j) * 0.1), k);
                                Acc {
                                    a: cur.a + bonus + ep.x * 0.01,
                                    b: cur.b - bonus + ep.y * 0.01,
                                    c: cur.c + 1,
                                    d: cur.d + (int(ep.z * 4.0) & 3)
                                }
                            }
                        } else {
                            cur
                        }
                    };

                    // C) Loop that does NOT read `Op::Index` (exercises index-elision fast path).
                    let no_idx = loop 5 with cur = st2.a {
                        fma(cur, 0.5, 0.25)
                    };
                    return vec4(no_idx, st2.b, float(st2.c), float(st2.d));
                }
            }",
        )
        .expect("compile simd coalesce & ext");
        let prep = native.prepare(&module).expect("prepare");
        let w = 16u32;
        let h = 8u32;
        let mut words = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                words.push(((x as f32) * 0.37 - 2.0).to_bits());
                words.push(((y as f32) * 0.53 - 1.5).to_bits());
                words.push((((x ^ y) as f32) * 0.125).to_bits());
                words.push(1.0f32.to_bits());
            }
        }
        let mut host = Host::new(1 << 22);
        let h_src = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]),
                    Domain::Grid(w, h),
                    words,
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_src],
            params: vec![entelechy_abi::Value::Float(0.75)],
            context: entelechy_abi::Context::default(),
            domain: Domain::Grid(w, h),
        };
        let nw = {
            let mut scope = Scope::new(&mut host, all());
            let o = native
                .execute(prep.as_ref(), &module, &inv, &mut scope)
                .unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        let cw = {
            let mut scope = Scope::new(&mut host, all());
            let o = CpuBackend.execute(&module, &inv, &mut scope).unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        assert_eq!(nw, cw, "SIMD coalesced tail-if / live-across-ext mismatch");
        let note = native
            .compile_notes()
            .into_iter()
            .find(|n| {
                n.kernel == "test.native_simd_coalesce_and_ext@1" && n.path.starts_with("native.")
            })
            .expect("compile note");
        assert_eq!(note.path, expected_simd_path());
    }

    // 3. 1D / 2D / 3D `Op::AtLinear` boundary torture (NaN, ±Inf, -0.0, negatives, >2^31,
    //    degenerate 1x1x1 volume, narrow encodings, and NaN in zero-weight neighbor corners!).
    {
        let module = compile(
            "kernel test.native_linear_torture@1 {
                requires { field.read; field.write; }
                input row1d: Rows<Float>;
                input img2d: Grid<Vec4>;
                input vol3d: Volume<Vec3>;
                input deg1: Volume<Float>;
                input pos: Rows<Vec3>;
                output out: Rows<Vec4>;
                compute {
                    let p = sample(pos);
                    let a = at_linear(row1d, p.x);
                    let b = at_linear(img2d, vec2(p.x, p.y));
                    let c = at_linear(vol3d, p);
                    let d = at_linear(deg1, p);
                    return vec4(a + b.x + c.x, b.y + c.y, b.z + c.z, b.w + d);
                }
            }",
        )
        .expect("compile linear torture");
        let prep = native.prepare(&module).expect("prepare");
        let mut host = Host::new(1 << 22);
        // Put NaN at index 2 of row1d so zero-weight corner skipping MUST NOT taint index 0/1!
        let h_row = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Rows(4),
                    vec![
                        1.25f32.to_bits(),
                        2.5f32.to_bits(),
                        f32::NAN.to_bits(),
                        4.75f32.to_bits(),
                    ],
                )
                .unwrap(),
            )
            .unwrap();
        let mut img_w = Vec::new();
        for i in 0..16u32 {
            let v = if i == 15 { f32::NAN } else { (i as f32) * 0.25 };
            img_w.extend([
                v.to_bits(),
                (v + 0.5).to_bits(),
                (v + 1.0).to_bits(),
                1.0f32.to_bits(),
            ]);
        }
        let h_img = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]),
                    Domain::Grid(4, 4),
                    img_w,
                )
                .unwrap(),
            )
            .unwrap();
        let mut vol_w = Vec::new();
        for i in 0..27u32 {
            let v = (i as f32) * 0.125;
            vol_w.extend([v.to_bits(), (v * 2.0).to_bits(), (v * 3.0).to_bits()]);
        }
        let h_vol = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 3]),
                    Domain::Volume(3, 3, 3),
                    vol_w,
                )
                .unwrap(),
            )
            .unwrap();
        let h_deg = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Volume(1, 1, 1),
                    vec![9.5f32.to_bits()],
                )
                .unwrap(),
            )
            .unwrap();
        let coords: [[f32; 3]; 12] = [
            [0.5, 0.5, 0.5],               // exact cell 0 center (zero weight on +1 neighbor!)
            [1.0, 1.0, 1.0],               // exact midpoint
            [-10.0, -0.0, 0.0],            // negative & signed zero
            [f32::NAN, 1.25, 0.75],        // NaN on x
            [0.5, f32::INFINITY, 0.5],     // +Inf on y
            [0.5, 0.5, f32::NEG_INFINITY], // -Inf on z
            [1e12, 1e12, 1e12],            // huge > 2^31
            [0.4999999, 3.5, 2.5],         // boundary clamping
            [1.5, 0.5, 1.5],               // exact cell 1 center (neighbor 2 is NaN!)
            [3.5, 0.5, 2.9],               // upper edge
            [0.25, 2.75, 1.25],            // interior fractional
            [-0.5, 4.5, -1e9],             // mixed out-of-range
        ];
        let pos_w: Vec<u32> = coords
            .iter()
            .flat_map(|c| c.iter().map(|v| v.to_bits()))
            .collect();
        let h_pos = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 3]),
                    Domain::Rows(coords.len() as u32),
                    pos_w,
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![h_row, h_img, h_vol, h_deg, h_pos],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(coords.len() as u32),
        };
        let nw = {
            let mut scope = Scope::new(&mut host, all());
            let o = native
                .execute(prep.as_ref(), &module, &inv, &mut scope)
                .unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        let cw = {
            let mut scope = Scope::new(&mut host, all());
            let o = CpuBackend.execute(&module, &inv, &mut scope).unwrap();
            host.data(o[0]).unwrap().storage().to_vec()
        };
        let scalars = [entelechy_abi::Scalar::Float; 4];
        if let Some(diff) = entelechy_conformance::compare(&scalars, &cw, &nw, 0.0, 0.0) {
            panic!("1D/2D/3D AtLinear boundary torture mismatch: {diff}");
        }
        let note = native
            .compile_notes()
            .into_iter()
            .find(|n| n.kernel == "test.native_linear_torture@1" && n.path.starts_with("native."))
            .expect("compile note");
        assert_eq!(note.path, expected_simd_path());
    }

    // 4. Nested 0-arg constant helper folding + overflowing constant helper trap preservation!
    {
        let module = compile(
            "kernel test.native_const_fn_fold@1 {
                requires { field.read; field.write; }
                input trigger: Rows<Int>;
                output out: Rows<Vec4>;
                fn c_base() -> Int { return 0x0800; }
                fn c_off() -> Int { return (c_base() + 16) ^ 3; }
                fn c_vec() -> Vec3 { return vec3(0.25, -0.5, 1.5); }
                fn c_ovf() -> Int { let big = 2147483647; return big + 1; }
                compute {
                    let t = sample(trigger);
                    let v = c_vec();
                    let extra = if t > 100 { c_ovf() } else { c_off() };
                    return vec4(v.x + float(extra & 31), v.y, v.z, float(c_base()));
                }
            }",
        )
        .expect("compile const fn fold");
        let prep = native.prepare(&module).expect("prepare");
        let run_case = |vals: Vec<u32>, use_native: bool| {
            let mut host = Host::new(1 << 20);
            let h_t = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(vals.len() as u32),
                        vals,
                    )
                    .unwrap(),
                )
                .unwrap();
            let inv = Invocation {
                inputs: vec![h_t],
                params: vec![],
                context: entelechy_abi::Context::default(),
                domain: Domain::Rows(8),
            };
            let mut scope = Scope::new(&mut host, all());
            let res = if use_native {
                native.execute(prep.as_ref(), &module, &inv, &mut scope)
            } else {
                CpuBackend.execute(&module, &inv, &mut scope)
            };
            res.map(|o| host.data(o[0]).unwrap().storage().to_vec())
        };
        let clean = vec![0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            run_case(clean.clone(), true).unwrap(),
            run_case(clean, false).unwrap(),
            "const fn folding mismatch"
        );
        // Triggering `c_ovf()` in lane 5 must still trap identically to CpuBackend!
        let trap = vec![0, 1, 2, 3, 4, 200, 6, 7];
        assert_eq!(
            run_case(trap.clone(), true).unwrap_err(),
            run_case(trap, false).unwrap_err(),
            "overflowing const fn trap mismatch"
        );
    }
}

#[test]
fn native_avx2_8wide_and_loop_promotion_torture_match_cpu() {
    use entelechy_abi::{Encoding, FieldData, Scalar, Schema};
    let native = NativeJitBackend::new().expect("native jit");

    // 1. 8-wide Vec2/Vec4/5-word struct scatter, narrow U8/I8/U16/I16/Unorm8/Unorm16/Snorm8
    //    contiguous & gathered loads, divergent variable shifts (including >= 32 and < 0!),
    //    early-break `until` loop with PureThenHeavyElse + register-promoted control state,
    //    helper call + transcendentals across non-multiple-of-8 widths!
    {
        let module = compile(
            "kernel test.native_avx2_torture@1 {
                budget 64;
                requires { field.read; field.write; }
                struct Wide5 { a: Float; b: Float; c: Float; d: Int; e: Int; }
                input v2: Grid<Vec2>;
                input v4: Grid<Vec4>;
                input b_u8: Grid<Int as u8>;
                input b_i8: Grid<Int as i8>;
                input b_u16: Grid<Int as u16>;
                input b_i16: Grid<Int as i16>;
                input b_un8: Grid<Float as unorm8>;
                input b_un16: Grid<Float as unorm16>;
                input b_sn8: Grid<Float as snorm8>;
                input shifts: Grid<Int>;
                output out_v2: Grid<Vec2>;
                output out_v4: Grid<Vec4>;
                output out_w5: Grid<Wide5>;

                fn mix_helper(x: Float, k: Int) -> Vec2 {
                    let s = sin(x) + cos(x * 0.5);
                    let w = if k > 0 { s * 1.25 } else { -s * 0.75 };
                    return vec2(s, w);
                }

                compute {
                    let p = coord();
                    let a2 = sample(v2);
                    let a4 = sample(v4);
                    let sh = sample(shifts);
                    let u8v = sample(b_u8);
                    let i8v = sample(b_i8);
                    let u16v = sample(b_u16);
                    let i16v = sample(b_i16);
                    let un8v = sample(b_un8);
                    let un16v = sample(b_un16);
                    let sn8v = sample(b_sn8);

                    // Divergent shifts with counts in [0, 1, 15, 31, 32, 33, -1, 63, 100]:
                    // must mask mod 32 identically to scalar (AVX2 vps*vd saturates >= 32!).
                    let s_l = (u16v + 0x13579BDF) << sh;
                    let s_a = (i16v * 10000 - 7) >> sh;
                    let s_u = (u16v - 1000000) >>> sh;
                    let bits = (s_l ^ s_a) ^ s_u;

                    // Early-break `loop` exercising register-promoted LoopActive/LoopIdxVec/
                    // LoopLimit + PureThenHeavyElse coalescing + helper call!
                    let lim = (u8v & 7) + 1;
                    let acc = loop lim with cur = 0.0 {
                        let step = index();
                        let h = mix_helper(a2.x + float(step) * 0.25, sh);
                        if step == 3 && (u8v & 1) == 0 {
                            break cur;
                        }
                        let nb = at(v4, vec2(p.x + 1.0, p.y));
                        cur + h.x + h.y + nb.x * 0.125
                    };

                    let sum_n = un8v + un16v + sn8v + float(i8v) * 0.01;
                    return {
                        out_v2: vec2(a2.x + acc, a2.y + sum_n),
                        out_v4: vec4(a4.x + sum_n, a4.y + acc, a4.z - un8v, a4.w + sn8v),
                        out_w5: Wide5 {
                            a: acc,
                            b: sum_n,
                            c: a4.x + a2.y,
                            d: bits,
                            e: u8v + i8v + u16v + i16v,
                        },
                    };
                }
            }",
        )
        .expect("compile avx2 torture");
        let prep = native.prepare(&module).expect("prepare");

        // Test every edge width around 4 & 8 lane boundaries!
        for w in [1u32, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25] {
            let h = 2u32;
            let n = (w * h) as usize;
            let mut host = Host::new(1 << 22);
            let h_v2 = host
                .adopt(
                    FieldData::from_storage(
                        Schema::new(vec![Scalar::Float; 2]),
                        Domain::Grid(w, h),
                        (0..n * 2)
                            .map(|i| ((i as f32) * 0.13 - 2.0).to_bits())
                            .collect(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_v4 = host
                .adopt(
                    FieldData::from_storage(
                        Schema::new(vec![Scalar::Float; 4]),
                        Domain::Grid(w, h),
                        (0..n * 4)
                            .map(|i| ((i as f32) * 0.07 - 1.0).to_bits())
                            .collect(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_u8 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Int], vec![Encoding::U8]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((i * 37 + 11) & 0xFF) as u32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_i8 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Int], vec![Encoding::I8]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((((i * 53 + 128) & 0xFF) as i8) as i32) as u32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_u16 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Int], vec![Encoding::U16]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((i * 1021 + 7) & 0xFFFF) as u32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_i16 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Int], vec![Encoding::I16]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((((i as i32) * 3001 - 20000) as i16) as i32) as u32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_un8 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Float], vec![Encoding::Unorm8]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((((i * 29 + 5) & 0xFF) as f32) / 255.0).to_bits())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_un16 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Float], vec![Encoding::Unorm16]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| ((((i * 2311 + 19) & 0xFFFF) as f32) / 65535.0).to_bits())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let h_sn8 = host
                .adopt(
                    FieldData::from_values(
                        Schema::encoded(vec![Scalar::Float], vec![Encoding::Snorm8]).unwrap(),
                        Domain::Grid(w, h),
                        &(0..n)
                            .map(|i| {
                                (((((i * 41) & 0xFF) as i8) as f32) / 127.0)
                                    .clamp(-1.0, 1.0)
                                    .to_bits()
                            })
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let shift_cases: [i32; 9] = [0, 1, 15, 31, 32, 33, -1, 63, 100];
            let h_sh = host
                .adopt(
                    FieldData::from_storage(
                        Schema::new(vec![Scalar::Int]),
                        Domain::Grid(w, h),
                        (0..n)
                            .map(|i| shift_cases[i % shift_cases.len()] as u32)
                            .collect(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let inv = Invocation {
                inputs: vec![
                    h_v2, h_v4, h_u8, h_i8, h_u16, h_i16, h_un8, h_un16, h_sn8, h_sh,
                ],
                params: vec![],
                context: entelechy_abi::Context::default(),
                domain: Domain::Grid(w, h),
            };
            let n_outs: Vec<Vec<u32>> = {
                let mut scope = Scope::new(&mut host, all());
                native
                    .execute(prep.as_ref(), &module, &inv, &mut scope)
                    .unwrap()
                    .into_iter()
                    .map(|h| host.data(h).unwrap().storage().to_vec())
                    .collect()
            };
            let c_outs: Vec<Vec<u32>> = {
                let mut scope = Scope::new(&mut host, all());
                CpuBackend
                    .execute(&module, &inv, &mut scope)
                    .unwrap()
                    .into_iter()
                    .map(|h| host.data(h).unwrap().storage().to_vec())
                    .collect()
            };
            assert_eq!(n_outs, c_outs, "width {w} AVX2/SIMD torture mismatch");
        }
        let note = native
            .compile_notes()
            .into_iter()
            .find(|n| n.kernel == "test.native_avx2_torture@1" && n.path.starts_with("native."))
            .expect("compile note");
        assert_eq!(note.path, expected_simd_path());
    }

    // 2. High-half YMM trap (lane 7) and work-budget bailout (lane 6) must match CpuBackend!
    {
        let module = compile(
            "kernel test.native_avx2_high_lane_trap@1 {
                requires { field.read; field.write; }
                budget 20;
                input vals: Rows<Int>;
                output out: Rows<Int>;
                compute {
                    let v = sample(vals);
                    let b = if v > 64 { 1 } else { v };
                    let s = loop b with cur = 0 {
                        loop b with inner = cur {
                            inner + 1
                        }
                    };
                    return s + (v + 1);
                }
            }",
        )
        .expect("compile high lane trap");
        let module = entelechy_ir::account(&module).expect("account");
        let prep = native.prepare(&module).expect("prepare");
        let run_case = |vals: Vec<i32>, use_native: bool| {
            let mut host = Host::new(1 << 20);
            let h = host
                .adopt(
                    FieldData::from_storage(
                        Schema::new(vec![Scalar::Int]),
                        Domain::Rows(vals.len() as u32),
                        vals.into_iter().map(|v| v as u32).collect(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let inv = Invocation {
                inputs: vec![h],
                params: vec![],
                context: entelechy_abi::Context::default(),
                domain: Domain::Rows(16),
            };
            let mut scope = Scope::new(&mut host, all());
            let res = if use_native {
                native.execute(prep.as_ref(), &module, &inv, &mut scope)
            } else {
                CpuBackend.execute(&module, &inv, &mut scope)
            };
            res.map(|o| host.data(o[0]).unwrap().storage().to_vec())
        };
        // Clean run: 16 rows
        let clean = vec![1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1];
        assert_eq!(
            run_case(clean.clone(), true).unwrap(),
            run_case(clean, false).unwrap()
        );
        // Overflow trap on lane 7 (upper 128-bit half of first 8-wide YMM vector!)
        let mut trap7 = vec![1; 16];
        trap7[7] = i32::MAX;
        assert_eq!(
            run_case(trap7.clone(), true).unwrap_err(),
            run_case(trap7, false).unwrap_err(),
            "lane-7 overflow trap mismatch"
        );
        // Work budget exceeded on lane 6 (upper 128-bit half; 25*25 = 625 > 16*20 = 320)!
        let mut budget6 = vec![1; 16];
        budget6[6] = 25;
        assert_eq!(
            run_case(budget6.clone(), true).unwrap_err(),
            run_case(budget6, false).unwrap_err(),
            "lane-6 work budget bailout mismatch"
        );
    }
}

#[test]
fn native_unused_and_permuted_helper_args_never_alias_or_hang() {
    let native = NativeJitBackend::new().expect("native jit");
    let module = compile(
        "kernel test.unused_helper_args@1 {
            requires { field.read; field.write; }
            input seed: Rows<Int>;
            output out: Rows<Vec4>;
            // Leading and middle arguments deliberately unused (and partial Vec4 lanes
            // unused) to lock direct-arg live-interval pinning and cycle-safe prologue
            // `emit_parallel_moves` across both AArch64 and x86-64.
            fn helper(
                dead_f0: Float,
                f1: Float,
                dead_f2: Float,
                v3: Vec4,
                f7: Float,
                dead_i0: Int,
                i1: Int,
                dead_i2: Int,
                i3: Int,
                i4: Int
            ) -> Vec4 {
                let acc = loop 6 with s = vec4(f7, v3.z, f1, float(i4)) {
                    let k = float(index() + i1);
                    let m = sin(s.x * 0.25 + k * 0.1) + cos(s.y * 0.5);
                    vec4(
                        s.y + m * 0.3 + float(i3) * 0.01,
                        s.z - f1 * 0.125 + v3.x * 0.2,
                        s.x * 0.9 + f7 * 0.15,
                        s.w + float(i4 - i1) * 0.05
                    )
                };
                return acc;
            }
            scan over seed with cur = vec4(0.0, 0.0, 0.0, 0.0) {
                let x = at(seed, index());
                let fx = float(x);
                let a = helper(
                    fx * 10.0,
                    fx * 0.5 + 1.0,
                    fx * 20.0,
                    vec4(fx + 0.1, fx + 0.2, fx + 0.3, fx + 0.4),
                    fx * 0.25 - 0.75,
                    x * 100,
                    x + 3,
                    x * 200,
                    x * 5 - 1,
                    x + 11
                );
                let b = helper(
                    a.w,
                    a.z,
                    a.y,
                    vec4(a.x, a.w, a.y, a.z),
                    a.x - 0.5,
                    x + 7,
                    x - 2,
                    x + 9,
                    x * 3,
                    x + 19
                );
                return cur + a + b;
            }
        }",
    )
    .expect("compile unused helper args");
    let prep = native.prepare(&module).expect("prepare");
    let mut host = Host::new(1 << 20);
    let h_seed = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                Domain::Rows(4),
                vec![1u32, 3u32, 5u32, 7u32],
            )
            .unwrap(),
        )
        .unwrap();
    let inv = Invocation {
        inputs: vec![h_seed],
        params: vec![],
        context: entelechy_abi::Context::default(),
        domain: Domain::Rows(4),
    };
    let nw = {
        let mut scope = Scope::new(&mut host, all());
        let o = native
            .execute(prep.as_ref(), &module, &inv, &mut scope)
            .unwrap();
        host.data(o[0]).unwrap().storage().to_vec()
    };
    let cw = {
        let mut scope = Scope::new(&mut host, all());
        let o = CpuBackend.execute(&module, &inv, &mut scope).unwrap();
        host.data(o[0]).unwrap().storage().to_vec()
    };
    assert_eq!(nw, cw, "unused/permuted helper args mismatch");
}

#[test]
fn native_simd_predicated_loop_and_call_do_not_treat_inactive_lane0_as_uniform() {
    let native = NativeJitBackend::new().expect("native jit");
    let module = compile(
        "kernel test.predicated_uniform@1 {
            requires { field.write; }
            output result: Rows<IVec4>;
            fn digit_count(n: Int) -> Int {
                let digits = loop 10 with k = ivec2(abs(n) / 10, 1) until k.x == 0 {
                    ivec2(k.x / 10, k.y + 1)
                };
                return digits.y + int(n < 0);
            }
            fn digit_code(n: Int, i: Int) -> Int {
                let count = digit_count(n);
                if i < 0 || i >= count { return 32; }
                let place = count - 1 - i;
                let unit = loop place with p = 1 { p * 10 };
                return 48 + (abs(n) / unit) % 10;
            }
            fn pure_branch(x: Int) -> Int {
                if x > 0 {
                    let a = x * 3 + 7;
                    let b = a * 2 - 5;
                    return b + 11;
                }
                return 0;
            }
            compute {
                let id = element();
                if id == 1 {
                    let w = min(16, digit_count(4207));
                    let c0 = if 0 < w { digit_code(4207, 0) } else { 0 };
                    let c1 = if 1 < w { digit_code(4207, 1) } else { 0 };
                    let c2 = if 2 < w { digit_code(4207, 2) } else { 0 };
                    let c3 = if 3 < w { digit_code(4207, 3) } else { 0 };
                    return ivec4(c0, c1, c2, c3);
                }
                if id == 2 {
                    let p = pure_branch(5);
                    let flag = if p > 20 { 100 } else { -1 };
                    return ivec4(p, flag, 0, 0);
                }
                if id == 3 {
                    let outer = loop 4 with acc = 0 {
                        let inner = loop 6 with k = ivec2(4207, 0) until k.x == 0 {
                            ivec2(k.x / 10, k.y + 1)
                        };
                        acc + (if inner.y >= 4 { 10 } else { 1 })
                    };
                    return ivec4(outer, 0, 0, 0);
                }
                return ivec4(0, 0, 0, 0);
            }
        }",
    )
    .expect("compile predicated uniform regression");
    let prep = native.prepare(&module).expect("prepare");
    let mut host = Host::new(1 << 20);
    let inv = Invocation {
        inputs: vec![],
        params: vec![],
        context: entelechy_abi::Context::default(),
        domain: Domain::Rows(8),
    };
    let nw = {
        let mut scope = Scope::new(&mut host, all());
        let o = native
            .execute(prep.as_ref(), &module, &inv, &mut scope)
            .unwrap();
        host.data(o[0]).unwrap().storage().to_vec()
    };
    let cw = {
        let mut scope = Scope::new(&mut host, all());
        let o = CpuBackend.execute(&module, &inv, &mut scope).unwrap();
        host.data(o[0]).unwrap().storage().to_vec()
    };
    assert_eq!(
        nw, cw,
        "4-wide SIMD must not read inactive lane 0 for loops/calls inside predicated regions"
    );
    // Element 1 must produce ASCII '4','2','0','7' = [52, 50, 48, 55].
    assert_eq!(&nw[4..8], &[52, 50, 48, 55]);
    // Element 2 must produce pure_branch(5) = 50, flag = 100.
    assert_eq!(&nw[8..10], &[50, 100]);
    // Element 3 must produce 4 * 10 = 40.
    assert_eq!(nw[12], 40);
}
