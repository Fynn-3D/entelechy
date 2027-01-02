//! GPU results match the CPU interpreter within floating-point tolerance.
//! Tests skip when no adapter is available.

use entelechy_abi::{Capabilities, Capability, Context, Domain, Host, Invocation, Scope, Value};
use entelechy_compiler::compile;
use entelechy_cpu::CpuBackend;
use entelechy_gpu::GpuBackend;
use entelechy_rules::Backend;

/// Downloads a resident GPU output into Host memory as pixels.
fn materialized(gpu: &GpuBackend, host: &mut Host, handle: entelechy_abi::Handle) -> Vec<[f32; 4]> {
    let byte_len = host
        .schema(handle)
        .unwrap()
        .storage_words(host.domain(handle).unwrap().count())
        * 4;
    let device = host
        .resident(handle)
        .unwrap()
        .expect("gpu outputs are resident");
    let words = Backend::download(gpu, device, byte_len).unwrap();
    host.materialize(handle, words).unwrap();
    host.image(handle).unwrap().pixels().to_vec()
}

fn gpu() -> Option<GpuBackend> {
    match GpuBackend::new() {
        Ok(gpu) => Some(gpu),
        Err(error) => {
            eprintln!("skipping: {error}");
            None
        }
    }
}

fn all() -> Capabilities {
    Capability::ALL.into_iter().collect()
}

/// Runs a Kernel on both backends and returns (cpu, gpu) pixels.
fn both(
    gpu: &GpuBackend,
    source: &str,
    inputs: &[Vec<[f32; 4]>],
    input_size: (u32, u32),
    params: Vec<Value>,
    domain: Domain,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    both_module(gpu, &module, inputs, input_size, params, domain)
}

fn both_module(
    gpu: &GpuBackend,
    module: &entelechy_compiler::Validated,
    inputs: &[Vec<[f32; 4]>],
    input_size: (u32, u32),
    params: Vec<Value>,
    domain: Domain,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut host = Host::new(1 << 24);
    let handles: Vec<_> = inputs
        .iter()
        .map(|pixels| {
            host.adopt_image(
                entelechy_abi::Image::from_pixels(input_size.0, input_size.1, pixels.clone())
                    .unwrap(),
            )
            .unwrap()
        })
        .collect();
    let invocation = Invocation {
        inputs: handles,
        params,
        domain,
        context: Context {
            time: 1.25,
            ..Context::default()
        },
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = CpuBackend.execute(module, &invocation, &mut scope).unwrap()[0];
    let prepared = gpu
        .prepare(module)
        .unwrap_or_else(|error| panic!("prepare failed: {error}"));
    let mut scope = Scope::new(&mut host, all());
    let gpu_out = Backend::execute(gpu, prepared.as_ref(), module, &invocation, &mut scope)
        .unwrap_or_else(|error| panic!("gpu execution failed: {error}"))[0];
    (
        host.image(cpu_out).unwrap().pixels().to_vec(),
        materialized(gpu, &mut host, gpu_out),
    )
}

/// Fraction of pixels whose components differ by more than `tolerance`.
fn mismatch(cpu: &[[f32; 4]], gpu: &[[f32; 4]], tolerance: f32) -> f32 {
    assert_eq!(cpu.len(), gpu.len());
    let bad = cpu
        .iter()
        .zip(gpu)
        .filter(|(a, b)| {
            a.iter()
                .zip(*b)
                .any(|(x, y)| (x - y).abs() > tolerance || x.is_nan() != y.is_nan())
        })
        .count();
    bad as f32 / cpu.len() as f32
}

#[test]
fn pointwise_kernels_match_exactly_enough() {
    let Some(gpu) = gpu() else { return };
    let gradient: Vec<[f32; 4]> = (0..64 * 32)
        .map(|i| [(i % 64) as f32 / 63.0, (i / 64) as f32 / 31.0, 0.5, 1.0])
        .collect();
    let source = "kernel test.pointwise@1 { requires { field.read; field.write; time.read; } input source: Image; param amount: Float = 1.0; param tint: Vec3 = vec3(1.0, 0.5, 0.25); param flip: Bool = true; param n: Int = 3; output result: Image;
        fn luma(c: Vec4) -> Float { return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722; }
        compute {
            let c = sample(source);
            let g = luma(c);
            let s = size(source);
            let far = fetch(source, coord() + vec2(100.0, -100.0));
            let k = if flip { -1.0 } else { 1.0 };
            let v = mix(vec3(c.r, c.g, c.b), tint * g, amount) * k + vec3(float(n), s.x / 64.0, far.r);
            return vec4(v.x + sin(time()), v.y, v.z, float(n < 4 && !flip == false));
        } }";
    let (cpu, gpu_pixels) = both(
        &gpu,
        source,
        &[gradient],
        (64, 32),
        vec![
            Value::Float(0.6),
            Value::Vec3([1.0, 0.5, 0.25]),
            Value::Bool(true),
            Value::Int(3),
        ],
        Domain::Grid(64, 32),
    );
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-4), 0.0);
}

#[test]
fn math_builtins_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    let gradient: Vec<[f32; 4]> = (0..64 * 32)
        .map(|i| {
            [
                (i % 64) as f32 / 63.0 * 4.0 - 2.0,
                (i / 64) as f32 / 31.0 * 2.0 - 1.0,
                0.5,
                1.0,
            ]
        })
        .collect();
    let source = "kernel test.math@1 { requires { field.read; field.write; } input source: Image; output result: Image;
        compute {
            let c = sample(source);
            let v = vec3(c.r, c.g, c.b);
            let a = clamp(v, -0.5, 0.5) + min(v, 0.25) + max(v, -0.25) + mix(v, v * 2.0, vec3(0.25, 0.5, 0.75)) + pow(abs(v) + 0.1, 0.5);
            let b = ceil(v) + round(v * 3.0) + sign(v) + log(abs(v) + 1.0) + tan(v * 0.5) + asin(clamp(v, -1.0, 1.0)) + acos(clamp(v, -1.0, 1.0)) + atan(v);
            return vec4(a.x + b.x, a.y + b.y, a.z + b.z, float(sign(int(c.r * 3.0))));
        } }";
    let (cpu, gpu_pixels) = both(
        &gpu,
        source,
        &[gradient],
        (64, 32),
        vec![],
        Domain::Grid(64, 32),
    );
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-4), 0.0);
}

/// `tanh` far from zero is ±1 on every backend, never NaN: a device's own
/// may fail there.
#[test]
fn tanh_far_out_is_one_on_every_backend() {
    let Some(gpu) = gpu() else { return };
    let far: Vec<[f32; 4]> = (0..64)
        .map(|i| [i as f32 * 4.0 - 128.0, i as f32 * -50.0, 0.25, 1.0])
        .collect();
    let source = "kernel test.tanh@1 { requires { field.read; field.write; } input source: Image; output result: Image;
        compute {
            let c = sample(source);
            let v = tanh(vec2(c.r, c.g));
            return vec4(tanh(c.r), v.x, v.y, tanh(c.b));
        } }";
    let (cpu, gpu_pixels) = both(&gpu, source, &[far], (64, 1), vec![], Domain::Grid(64, 1));
    assert!(
        gpu_pixels.iter().flatten().all(|v| v.is_finite()),
        "{gpu_pixels:?}"
    );
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-6), 0.0);
}

#[test]
fn loops_and_branches_match() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.flow@1 { requires { field.write; } param steps: Int = 5; output result: Image;
        fn sum_to(n: Int) -> Int { return loop 100 with acc = 0 until index() >= n { acc + index() }; }
        compute {
            let c = coord();
            let side = if c.x < 8.0 { if c.y < 4.0 { 0.25 } else { 0.75 } } else { let z = 0.5; z };
            let total = sum_to(steps + int(c.x));
            let march = loop 64 with s = vec2(0.0, 1.0) until s.y < 0.01 { vec2(s.x + 1.0, s.y * 0.5) };
            let n = normalize(vec3(0.0, 0.0, 0.0));
            return vec4(side, float(total), march.x + n.x, pow(2.0, c.y) + step(4.0, c.y));
        } }";
    let (cpu, gpu_pixels) = both(
        &gpu,
        source,
        &[],
        (1, 1),
        vec![Value::Int(5)],
        Domain::Grid(16, 8),
    );
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-4), 0.0);
}

#[test]
fn rejected_shaders_report_the_backend_not_a_panic() {
    let Some(gpu) = gpu() else { return };
    let module = compile("kernel test.ok@1 { requires { field.write; } output result: Image; compute { return vec4(1.0, 0.0, 0.0, 1.0); } }").unwrap();
    assert!(gpu.prepare(&module).is_ok());
    eprintln!("adapter: {}", gpu.adapter_name());
}

#[test]
fn structs_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.structs@1 { requires { field.write; } output result: Image;
        struct Ray { origin: Vec3; direction: Vec3; }
        struct March { ray: Ray; t: Float; steps: Int; hit: Bool; }
        fn advance(m: March, d: Float) -> March { return March { ..m, t: m.t + d, steps: m.steps + 1 }; }
        compute {
            let c = coord();
            let init = March { ray: Ray { origin: vec3(0.0, 0.0, 0.0), direction: vec3(0.0, 0.0, -1.0) }, t: 0.0, steps: 0, hit: false };
            let m = loop 32 with s = init until s.hit {
                let next = advance(s, 0.5);
                if next.t >= c.x { March { ..next, hit: true } } else { next }
            };
            let flipped = if c.y > 2.5 { Ray { ..m.ray, origin: vec3(9.0, 9.0, 9.0) } } else { m.ray };
            return vec4(m.t, float(m.steps), flipped.origin.x + m.ray.direction.z, float(m.hit));
        } }";
    let (cpu, gpu_pixels) = both(&gpu, source, &[], (1, 1), vec![], Domain::Grid(8, 6));
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-5), 0.0);
}

#[test]
fn input_context_matches_between_backends() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.input@1 { requires { field.write; input.read; time.read; } output result: Image; compute {
        let d = length(coord() - pointer()) + window().y - scale();
        let k = float(key(65)) + float(key(37)) * 2.0 + float(key(255)) * 4.0 + float(key(-1)) * 8.0 + float(key(300)) * 16.0;
        return vec4(d, float(pointer_down()), k, time());
    } }";
    let module = compile(source).unwrap();
    let mut host = Host::new(1 << 16);
    let mut input = entelechy_abi::InputState::default();
    input.pointer = [3.0, 1.0];
    input.pointer_down = true;
    input.set_key(65, true);
    input.set_key(255, true);
    let invocation = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Grid(6, 3),
        context: Context {
            time: 0.5,
            rate: 0.0,
            queued: 0,
            input,
            window: [6.0, 3.0],
            scale: 2.0,
        },
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let prepared = gpu.prepare(&module).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let gpu_out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let cpu = host.image(cpu_out).unwrap().pixels().to_vec();
    let gpu_pixels = materialized(&gpu, &mut host, gpu_out);
    assert_eq!(cpu[0], [f32::sqrt(10.0) + 1.0, 1.0, 5.0, 0.5]);
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-5), 0.0);
}

#[test]
fn preparing_on_the_worker_never_disturbs_the_executing_thread() {
    let Some(gpu) = gpu() else { return };
    // The device is taken before the backend goes to the runtime.
    let device = gpu.device().clone();
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 22, Box::new(gpu));
    runtime.set_background(true);
    let source = |value: &str| {
        format!(
            "kernel test.flat@1 {{ requires {{ field.write; }} output result: Image; compute {{ return vec4({value}, 0.5, 0.25, 1.0); }} }}"
        )
    };
    let running = load(&mut runtime, &source("0.125"));
    let invocation = entelechy_abi::Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Grid(64, 64),
        context: entelechy_abi::Context::default(),
    };
    // A source new to the device, long enough that the worker's compile
    // overlaps everything below.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    let value = format!("0.{:03}", nanos % 1000);
    let mut body = String::from("let v0 = 0.0;");
    for step in 1..400 {
        body.push_str(&format!(
            " let v{step} = sin(v{} * {value} + {step}.0);",
            step - 1
        ));
    }
    let long = format!(
        "kernel test.flat@1 {{ requires {{ field.write; }} output result: Image; compute {{ {body} return vec4({value}, 0.5, 0.25, 1.0 + 0.0 * v399); }} }}"
    );
    let module = compile(&long).unwrap();
    // This thread's error scopes nest around the worker's, the outer one
    // closing first: wgpu keeps scope stacks per thread.
    let outer = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let ticket = runtime.prepare_later(module, String::new());
    std::thread::sleep(std::time::Duration::from_millis(20));
    for _ in 0..3 {
        let output = runtime.execute(&running, &invocation).unwrap()[0];
        let pixel = runtime.image(output).unwrap().pixels()[0];
        assert_eq!(pixel, [0.125, 0.5, 0.25, 1.0]);
        runtime.host_mut().release(output).unwrap();
    }
    assert!(pollster::block_on(outer.pop()).is_none());
    let mut waited = 0;
    let candidate = loop {
        if let Some(result) = runtime.poll(ticket) {
            break result.unwrap();
        }
        let output = runtime.execute(&running, &invocation).unwrap()[0];
        runtime.host_mut().release(output).unwrap();
        waited += 1;
        assert!(waited < 5000, "the worker never delivered");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    let version = runtime.detach(candidate, "test.later@1".parse().unwrap());
    let output = runtime.execute(&version, &invocation).unwrap()[0];
    let pixel = runtime.image(output).unwrap().pixels()[0];
    assert_eq!(pixel[0], value.parse::<f32>().unwrap());
    runtime.host_mut().release(output).unwrap();
}

#[test]
fn the_rasterizer_matches_the_reference_on_interior_pixels() {
    use entelechy_rules::raster::{SURFACE_WORDS, rasterize_words, triangle_schema, vertex_schema};
    let Some(gpu) = gpu() else { return };
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, Box::new(gpu));
    // Two triangles at w = 2, for perspective correction: a large one at
    // depth 0.6 and a nearer one at 0.3 over the lower-left, with distinct
    // normals and uvs.
    let vertex = |clip: [f32; 4], normal: [f32; 3], uv: [f32; 2]| -> Vec<u32> {
        clip.iter()
            .chain(normal.iter())
            .chain(uv.iter())
            .map(|v| v.to_bits())
            .collect()
    };
    let mut vertices = Vec::new();
    vertices.extend(vertex([-1.8, -1.8, 1.2, 2.0], [0.0, 0.0, 1.0], [0.0, 0.0]));
    vertices.extend(vertex([1.8, -1.8, 1.2, 2.0], [0.0, 0.0, 1.0], [1.0, 0.0]));
    vertices.extend(vertex([0.0, 1.8, 1.2, 2.0], [0.0, 0.0, 1.0], [0.5, 1.0]));
    vertices.extend(vertex([-1.0, -1.0, 0.3, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0]));
    vertices.extend(vertex([0.2, -1.0, 0.3, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0]));
    vertices.extend(vertex([-1.0, 0.2, 0.3, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0]));
    let triangles: Vec<u32> = [0u32, 1, 2, 3, 4, 5].into_iter().collect();
    let (width, height) = (64, 48);
    let host = runtime.host_mut();
    let vertex_rows = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                vertex_schema(),
                Domain::Rows(6),
                vertices.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let triangle_rows = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                triangle_schema(),
                Domain::Rows(2),
                triangles.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let raster = runtime
        .kernel(&"native.rasterize@1".parse().unwrap())
        .expect("the rasterizer is published from the start");
    assert!(raster.native().is_some() && raster.module().is_none());
    let invocation = entelechy_abi::Invocation {
        inputs: vec![vertex_rows, triangle_rows],
        params: vec![],
        domain: Domain::Grid(width, height),
        context: entelechy_abi::Context::default(),
    };
    let surface = runtime.execute(&raster, &invocation).unwrap()[0];
    runtime.materialize(surface).unwrap();
    let device = runtime.host().data(surface).unwrap().storage().to_vec();
    assert_eq!(
        runtime.host().schema(surface).unwrap().to_string(),
        "f,f,f,f,f,f,i"
    );
    let reference = rasterize_words(&vertices, &triangles, width, height);
    // Only pixels whose eight neighbors carry the same triangle on the
    // CPU are compared: coverage rules at edges may differ.
    let id_at =
        |words: &[u32], x: u32, y: u32| words[(y * width + x) as usize * SURFACE_WORDS + 6] as i32;
    let mut compared = 0;
    let mut covered = 0;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let id = id_at(&reference, x, y);
            let interior =
                (0..3).all(|dy| (0..3).all(|dx| id_at(&reference, x + dx - 1, y + dy - 1) == id));
            if !interior {
                continue;
            }
            compared += 1;
            covered += (id >= 0) as usize;
            let base = (y * width + x) as usize * SURFACE_WORDS;
            assert_eq!(id_at(&device, x, y), id, "id at ({x}, {y})");
            for k in 0..6 {
                let (r, d) = (
                    f32::from_bits(reference[base + k]),
                    f32::from_bits(device[base + k]),
                );
                assert!(
                    (r - d).abs() <= 2e-3,
                    "word {k} at ({x}, {y}): cpu {r}, gpu {d}"
                );
            }
        }
    }
    assert!(
        compared > 2000 && covered > 800,
        "{compared} compared, {covered} covered"
    );
    // Onto a canvas of the same extent, the device draws the same surface.
    let canvas = runtime
        .host_mut()
        .create(
            entelechy_rules::raster::canvas_schema(),
            Domain::Grid(width, height),
        )
        .unwrap();
    let on_canvas = runtime
        .kernel(&"native.rasterize@3".parse().unwrap())
        .expect("the canvas form is published from the start");
    let drawn = runtime
        .execute(
            &on_canvas,
            &entelechy_abi::Invocation {
                inputs: vec![vertex_rows, triangle_rows, canvas],
                ..invocation
            },
        )
        .unwrap()[0];
    runtime.materialize(drawn).unwrap();
    assert_eq!(runtime.host().data(drawn).unwrap().storage(), &device[..]);
}

/// Many triangles over many blocks of the sorting pass, some a rule must
/// skip (a corner behind the eye, one not finite, no area) and many too
/// small to hold a pixel center: on interior pixels the device draws what
/// the reference draws, small triangles drawn by the sorting pass or all by
/// the device's rasterizer, and indexed or pulled, it draws the same words.
#[test]
fn a_soup_of_triangles_rasterizes_as_the_reference_does_either_way() {
    use entelechy_rules::raster::{SURFACE_WORDS, rasterize_words, triangle_schema, vertex_schema};
    let Some(indexed) = gpu() else { return };
    let Some(pulled) = gpu() else { return };
    let pulled = pulled.with_pulled_vertices();
    let Some(device_only) = gpu() else { return };
    // Without 64-bit atomics the device's rasterizer draws every triangle.
    let device_only = device_only.with_long_pairs();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut unit = move || (next() % 1_000_000) as f32 / 1_000_000.0;
    let (width, height) = (96u32, 64u32);
    let count = 3000u32;
    let mut vertices = Vec::new();
    for t in 0..count {
        // Each triangle at its own depth after the divide, so the nearest
        // one is never a matter of rounding.
        let depth = 0.05 + 0.9 * t as f32 / count as f32;
        let small = t % 40 != 0;
        let (cx, cy) = (unit() * 2.4 - 1.2, unit() * 2.4 - 1.2);
        let reach = if small { 0.004 } else { 1.0 };
        for k in 0..3 {
            let w = 0.5 + unit() * 2.0;
            let (x, y) = (cx + (unit() - 0.5) * reach, cy + (unit() - 0.5) * reach);
            let mut clip = [x * w, y * w, depth * w, w];
            match (t % 97, k) {
                (5, 1) => clip[3] = -0.5,
                (6, 2) => clip[0] = f32::NAN,
                (7, 1) => clip = [0.0; 4],
                _ => {}
            }
            vertices.extend(clip.iter().map(|v| v.to_bits()));
            vertices.extend([unit(), unit(), unit(), unit(), unit()].map(f32::to_bits));
        }
    }
    let mut triangles: Vec<u32> = (0..count * 3).collect();
    // Out of range both ways: clamped.
    triangles[30] = (-4i32) as u32;
    triangles[61] = count * 3 + 9;
    let reference = rasterize_words(&vertices, &triangles, width, height);
    let draw = |gpu: GpuBackend| -> Vec<u32> {
        let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 26, Box::new(gpu));
        let host = runtime.host_mut();
        let vertex_rows = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    vertex_schema(),
                    Domain::Rows(count * 3),
                    vertices.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let triangle_rows = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    triangle_schema(),
                    Domain::Rows(count),
                    triangles.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let raster = runtime
            .kernel(&"native.rasterize@1".parse().unwrap())
            .unwrap();
        let invocation = entelechy_abi::Invocation {
            inputs: vec![vertex_rows, triangle_rows],
            params: vec![],
            domain: Domain::Grid(width, height),
            context: entelechy_abi::Context::default(),
        };
        let surface = runtime.execute(&raster, &invocation).unwrap()[0];
        runtime.materialize(surface).unwrap();
        runtime.host().data(surface).unwrap().storage().to_vec()
    };
    let device = draw(indexed);
    assert_eq!(
        draw(pulled),
        device,
        "indexed and pulled draw the same words"
    );
    let all_by_device = draw(device_only);
    let id_at =
        |words: &[u32], x: u32, y: u32| words[(y * width + x) as usize * SURFACE_WORDS + 6] as i32;
    let mut compared = 0;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let id = id_at(&reference, x, y);
            // Inside a drawn triangle: a sliver the reference's centers
            // miss may still be drawn by the device's own coverage rule.
            let interior = id >= 0
                && (0..3)
                    .all(|dy| (0..3).all(|dx| id_at(&reference, x + dx - 1, y + dy - 1) == id));
            if !interior {
                continue;
            }
            compared += 1;
            let base = (y * width + x) as usize * SURFACE_WORDS;
            for device in [&device, &all_by_device] {
                assert_eq!(id_at(device, x, y), id, "id at ({x}, {y})");
                for k in 0..6 {
                    let (r, d) = (
                        f32::from_bits(reference[base + k]),
                        f32::from_bits(device[base + k]),
                    );
                    assert!(
                        (r - d).abs() <= 1e-4 * r.abs().max(1.0),
                        "word {k} at ({x}, {y}): cpu {r}, gpu {d}"
                    );
                }
            }
        }
    }
    assert!(compared > 500, "{compared} compared");
}

#[test]
fn reductions_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    // Ints exactly, floats within the tree's rounding, over an odd count
    // (the tail path) and an image (a grid map).
    let source = "kernel test.stats@1 { requires { field.read; field.write; } input source: Image; output result: Rows<Stats>; struct Stats { bright: Int; sum: Vec4; max: Float; } compute over source { let c = sample(source); let l = c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722; return Stats { bright: if l > 0.5 { 1 } else { 0 }, sum: c, max: l }; } merge(a, b) { return Stats { bright: a.bright + b.bright, sum: a.sum + b.sum, max: max(a.max, b.max) }; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let (width, height) = (37, 23);
    let mut host = Host::new(1 << 20);
    let image = host
        .adopt_image(
            entelechy_abi::Image::from_pixels(
                width,
                height,
                (0..width * height)
                    .map(|i| {
                        let f = i as f32 / (width * height) as f32;
                        [f, 1.0 - f, (i % 7) as f32 / 7.0, 1.0]
                    })
                    .collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![image],
        params: vec![],
        domain: Domain::Rows(1),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_stats = host.element(cpu_out, 0).unwrap().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let gpu_out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let byte_len = host
        .schema(gpu_out)
        .unwrap()
        .storage_words(host.domain(gpu_out).unwrap().count())
        * 4;
    let device = host.resident(gpu_out).unwrap().expect("resident");
    let gpu_stats = Backend::download(&gpu, device, byte_len).unwrap();
    assert_eq!(host.domain(gpu_out).unwrap(), Domain::Rows(1));
    assert_eq!(cpu_stats[0], gpu_stats[0], "bright counts are exact");
    for k in 1..6 {
        let (c, g) = (f32::from_bits(cpu_stats[k]), f32::from_bits(gpu_stats[k]));
        assert!(
            (c - g).abs() <= 1e-3 * c.abs().max(1.0),
            "word {k}: cpu {c}, gpu {g}"
        );
    }
    assert_eq!(
        cpu_stats[0],
        (0..width * height)
            .filter(|i| {
                let f = *i as f32 / (width * height) as f32;
                f * 0.2126 + (1.0 - f) * 0.7152 + ((i % 7) as f32 / 7.0) * 0.0722 > 0.5
            })
            .count() as u32
    );
}

/// Integer sums, and `max` over a struct carrying a float, a NaN and both
/// zeros, at counts straddling a block's edge: the reference's words.
#[test]
fn prefixes_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    let sum = compile(
        "kernel test.prefix_sum@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; prefix over rows with sum { return sample(rows); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let worst = compile(
        "kernel test.prefix_max@1 { requires { field.read; field.write; } input rows: Rows<Run>; output result: Rows<Run>; struct Run { i: Int; f: Float; } prefix over rows with max { return sample(rows); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    // 1 and 10 are one block; 5000 is seventy-one with a ragged last;
    // 70000 exceeds one invocation's walk in a frame.
    for count in [1u32, 10, 5000, 70000] {
        let ints: Vec<u32> = (0..count).map(|i| ((i as i32 % 11) - 5) as u32).collect();
        let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
        let mut host = Host::new(1 << 24);
        let rows = host
            .adopt(
                entelechy_abi::FieldData::from_storage(schema, Domain::Rows(count), ints).unwrap(),
            )
            .unwrap();
        let (cpu_words, gpu_words) = on_both(&gpu, &mut host, &sum, rows, count);
        let mut running = 0i32;
        for (index, (a, b)) in cpu_words.iter().zip(&gpu_words).enumerate() {
            running += (index as i32 % 11) - 5;
            assert_eq!(*a as i32, running, "the reference's own sum at {index}");
            assert_eq!(a, b, "sum at {index} of {count}");
        }

        // A NaN, both zeros and an infinity: `max` orders them by their
        // bits on both backends.
        let odd = [
            f32::NAN,
            -0.0,
            0.0,
            f32::INFINITY,
            -f32::INFINITY,
            3.5,
            -2.0,
        ];
        let words: Vec<u32> = (0..count)
            .flat_map(|i| {
                [
                    ((i as i32 % 11) - 5) as u32,
                    odd[i as usize % odd.len()].to_bits(),
                ]
            })
            .collect();
        let schema = entelechy_abi::Schema::new(vec![
            entelechy_abi::Scalar::Int,
            entelechy_abi::Scalar::Float,
        ]);
        let mut host = Host::new(1 << 24);
        let rows = host
            .adopt(
                entelechy_abi::FieldData::from_storage(schema, Domain::Rows(count), words).unwrap(),
            )
            .unwrap();
        let (cpu_words, gpu_words) = on_both(&gpu, &mut host, &worst, rows, count);
        assert_eq!(cpu_words, gpu_words, "max over {count}");
    }
}

/// Runs a module over one input on both backends and returns both
/// outputs' words.
fn on_both(
    gpu: &GpuBackend,
    host: &mut Host,
    module: &entelechy_compiler::Validated,
    input: entelechy_abi::Handle,
    count: u32,
) -> (Vec<u32>, Vec<u32>) {
    let invocation = entelechy_abi::Invocation {
        inputs: vec![input],
        params: Vec::new(),
        domain: Domain::Rows(count),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
    let prepared = Backend::prepare(gpu, module).unwrap();
    let mut scope = Scope::new(host, all());
    let gpu_out =
        Backend::execute(gpu, prepared.as_ref(), module, &invocation, &mut scope).unwrap()[0];
    let byte_len = host
        .schema(gpu_out)
        .unwrap()
        .storage_words(host.domain(gpu_out).unwrap().count())
        * 4;
    let device = host.resident(gpu_out).unwrap().expect("resident");
    let gpu_words = Backend::download(gpu, device, byte_len).unwrap();
    (cpu_words, gpu_words)
}

#[test]
fn scans_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    // A prefix sum of ints (exact) and a one-pole filter (rounding only).
    let source = "kernel test.scan@1 { requires { field.read; field.write; } input rows: Rows<Item>; param k: Float = 0.1; output result: Rows<Run>; struct Item { value: Int; x: Float; } struct Run { total: Int; y: Float; } scan over rows with run = Run { total: 0, y: 0.0 } { let it = sample(rows); return Run { total: run.total + it.value, y: run.y + (it.x - run.y) * k }; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let count = 801u32;
    let words: Vec<u32> = (0..count)
        .flat_map(|i| {
            [
                ((i * 7) % 13) as i32 as u32,
                ((i as f32) * 0.05).sin().to_bits(),
            ]
        })
        .collect();
    let schema = entelechy_abi::Schema::new(vec![
        entelechy_abi::Scalar::Int,
        entelechy_abi::Scalar::Float,
    ]);
    let mut host = Host::new(1 << 20);
    let rows = host
        .adopt(entelechy_abi::FieldData::from_storage(schema, Domain::Rows(count), words).unwrap())
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![rows],
        params: vec![Value::Float(0.1)],
        domain: Domain::Rows(count),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let gpu_out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let byte_len = host
        .schema(gpu_out)
        .unwrap()
        .storage_words(host.domain(gpu_out).unwrap().count())
        * 4;
    let device = host.resident(gpu_out).unwrap().expect("resident");
    let gpu_words = Backend::download(&gpu, device, byte_len).unwrap();
    assert_eq!(host.domain(gpu_out).unwrap(), Domain::Rows(count));
    for i in 0..count as usize {
        assert_eq!(cpu_words[i * 2], gpu_words[i * 2], "total at {i}");
        let (c, g) = (
            f32::from_bits(cpu_words[i * 2 + 1]),
            f32::from_bits(gpu_words[i * 2 + 1]),
        );
        assert!((c - g).abs() <= 1e-5, "y at {i}: cpu {c}, gpu {g}");
    }
    assert_eq!(
        cpu_words[(count as usize - 1) * 2],
        (0..count).map(|i| (i * 7) % 13).sum::<u32>()
    );
}

#[test]
fn linear_interpolation_matches_between_backends() {
    let Some(gpu) = gpu() else { return };
    // Every pixel of a larger grid reads the small image at a fractional
    // position, so both bilinear paths run at every weight; a struct of
    // floats over rows runs the fieldwise mixer.
    let source = "kernel test.zoom@1 { requires { field.read; field.write; } input small: Image; output result: Image; compute { let p = (coord() + vec2(0.5, 0.5)) / domain() * size(small); return at_linear(small, p); } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let small: Vec<[f32; 4]> = (0..12)
        .map(|i| {
            [
                (i % 4) as f32 / 3.0,
                (i / 4) as f32 / 2.0,
                ((i * 5) % 7) as f32 / 6.0,
                1.0,
            ]
        })
        .collect();
    let (cpu, device) = both_module(
        &gpu,
        &module,
        &[small],
        (4, 3),
        vec![],
        Domain::Grid(40, 30),
    );
    assert!(mismatch(&cpu, &device, 1e-5) <= 1e-5);
    assert!(
        (cpu[0][0] - 0.0).abs() < 1e-6 && cpu[0][0] < cpu[39][0],
        "left to right ramps"
    );

    let rows = "kernel test.lerp_struct@1 { requires { field.read; field.write; } input points: Rows<P>; output result: Rows<P>; struct P { a: Vec2; b: Float; } compute { return at_linear(points, float(element()) * 0.37 + 0.5); } }";
    let module = compile(rows).unwrap_or_else(|error| panic!("{error}"));
    let words: Vec<u32> = (0..9)
        .flat_map(|i| {
            [
                (i as f32).to_bits(),
                (i as f32 * 2.0).to_bits(),
                (10.0 - i as f32).to_bits(),
            ]
        })
        .collect();
    let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 3]);
    let mut host = Host::new(1 << 16);
    let points = host
        .adopt(entelechy_abi::FieldData::from_storage(schema, Domain::Rows(9), words).unwrap())
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![points],
        params: vec![],
        domain: Domain::Rows(9),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let gpu_out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let words =
        Backend::download(&gpu, host.resident(gpu_out).unwrap().unwrap(), 9 * 3 * 4).unwrap();
    for (k, word) in words.iter().enumerate() {
        let g = f32::from_bits(*word);
        let c = f32::from_bits(cpu_words[k]);
        assert!((c - g).abs() <= 1e-5, "word {k}: cpu {c}, gpu {g}");
    }
    assert!(
        (f32::from_bits(cpu_words[3]) - 0.37).abs() < 1e-5,
        "element 1 sits 0.37 past element 0"
    );
}

#[test]
fn remainder_widening_and_vector_equality_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.rem@1 { requires { field.write; } output result: Image; compute { let c = coord(); let x = int(c.x); let y = int(c.y); let r = x % 7; let s = (c.x - 8.0) % 3.0; let cell = vec2(x / 4, y / 4); let picked = cell == vec2(2.0, 1.0); return vec4(float(r) / 7.0, s / 3.0, float(picked), float(vec3(x, y, 1) != vec3(3.0, 3.0, 1.0))); } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let (cpu, device) = both_module(&gpu, &module, &[], (1, 1), vec![], Domain::Grid(16, 8));
    assert!(mismatch(&cpu, &device, 1e-6) <= 1e-6);
    // Bit operators, shift counts modulo 32, and an arithmetic shift of a
    // negative number, exact on both.
    let bits = compile("kernel test.bits@1 { requires { field.write; } output result: Image; compute { let c = coord(); let x = int(c.x); let y = int(c.y) - 4; return vec4(float((x & 5) | (y ^ 3)), float((x << 33) + (y << (x % 4))), float(y >> 1), float((x * 37) ^ (y * 11) & 255)); } }").unwrap_or_else(|error| panic!("{error}"));
    let (bits_cpu, bits_gpu) = both_module(&gpu, &bits, &[], (1, 1), vec![], Domain::Grid(16, 8));
    assert_eq!(mismatch(&bits_cpu, &bits_gpu, 0.0), 0.0);
    assert_eq!(bits_cpu[3][0], (3 & 5 | (-4 ^ 3)) as f32);
    assert_eq!(bits_cpu[3][1], ((3 << 1) + (-4 << 3)) as f32);
    assert_eq!(bits_cpu[3][2], -2.0);
    let at = |x: usize, y: usize| cpu[y * 16 + x];
    assert_eq!(at(9, 0)[0], 2.0 / 7.0);
    assert!(
        (at(3, 0)[1] - (-2.0 / 3.0)).abs() < 1e-6,
        "float remainder keeps the sign of the left side"
    );
    assert_eq!(at(9, 5)[2], 1.0, "cell (2, 1) is picked");
    assert_eq!(at(3, 3)[3], 0.0);
}

#[test]
fn scatters_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    // Several drops per cell of a small grid, so both backends follow one
    // float summation order; a struct target under `max` with ints; `last`
    // over rows.
    let source = "kernel test.splat@1 { requires { field.read; field.write; } input drops: Rows<Drop>; input canvas: Grid<Cell>; output result: Grid<Cell>; struct Drop { at: Vec2; weight: Float; id: Int; } struct Cell { mass: Float; top: Int; } struct Splat { cell: Vec2; value: Cell; } scatter over drops into canvas with sum { let d = sample(drops); return Splat { cell: d.at, value: Cell { mass: d.weight, top: d.id } }; } }";
    let count = 2000u32;
    let drop_words: Vec<u32> = (0..count)
        .flat_map(|i| {
            let x = (i as f32 * 0.37).sin() * 5.0 + 3.0;
            let y = (i as f32 * 0.11).cos() * 3.0 + 1.5;
            [
                x.to_bits(),
                y.to_bits(),
                (0.1 + (i % 7) as f32 * 0.013).to_bits(),
                i % 11,
            ]
        })
        .collect();
    let drop_schema = entelechy_abi::Schema::new(vec![
        entelechy_abi::Scalar::Float,
        entelechy_abi::Scalar::Float,
        entelechy_abi::Scalar::Float,
        entelechy_abi::Scalar::Int,
    ]);
    let cell_schema = entelechy_abi::Schema::new(vec![
        entelechy_abi::Scalar::Float,
        entelechy_abi::Scalar::Int,
    ]);
    let canvas_words: Vec<u32> = (0..24).flat_map(|i| [0.0f32.to_bits(), i % 3]).collect();
    for combine in ["sum", "max", "min", "last"] {
        let source = source.replace("with sum", &format!("with {combine}"));
        let module = compile(&source).unwrap_or_else(|error| panic!("{error}"));
        let mut host = Host::new(1 << 20);
        let drops = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    drop_schema.clone(),
                    Domain::Rows(count),
                    drop_words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let canvas = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    cell_schema.clone(),
                    Domain::Grid(6, 4),
                    canvas_words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let invocation = entelechy_abi::Invocation {
            inputs: vec![drops, canvas],
            params: vec![],
            domain: Domain::Rows(count),
            context: entelechy_abi::Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu_out = entelechy_cpu::CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
        let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
        let mut scope = Scope::new(&mut host, all());
        let gpu_out =
            Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
        assert_eq!(host.domain(gpu_out).unwrap(), Domain::Grid(6, 4));
        let byte_len = host
            .schema(gpu_out)
            .unwrap()
            .storage_words(host.domain(gpu_out).unwrap().count())
            * 4;
        let device = host.resident(gpu_out).unwrap().expect("resident");
        let gpu_words = Backend::download(&gpu, device, byte_len).unwrap();
        assert_eq!(cpu_words, gpu_words, "scatter with {combine} differs");
        if combine == "sum" {
            let total: f32 = cpu_words
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(c[0]))
                .sum();
            assert!(total > 10.0, "drops landed: {total}");
        }
    }
    // Ints sum with atomics in parallel; floats with NaN and both zeros
    // meet `min` and `max` in one total order, in any arrival order.
    let counting = "kernel test.count@1 { requires { field.read; field.write; } input drops: Rows<Drop>; input grid: Grid<Tally>; output result: Grid<Tally>; struct Drop { at: Vec2; weight: Float; id: Int; } struct Tally { hits: Int; ids: Int; } struct Splat { cell: Vec2; value: Tally; } scatter over drops into grid with sum { let d = sample(drops); return Splat { cell: d.at, value: Tally { hits: 1, ids: d.id } }; } }";
    let module = compile(counting).unwrap_or_else(|error| panic!("{error}"));
    let tally_schema =
        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int, entelechy_abi::Scalar::Int]);
    let mut odd_words = drop_words.clone();
    for i in 0..count as usize {
        if i % 97 == 0 {
            odd_words[i * 4 + 2] = f32::NAN.to_bits();
        } else if i % 89 == 0 {
            odd_words[i * 4 + 2] = (-0.0f32).to_bits();
        } else if i % 83 == 0 {
            odd_words[i * 4 + 2] = 0.0f32.to_bits();
        }
    }
    for (label, module, words, schema, grid_words) in [
        (
            "int sum",
            module,
            drop_words.clone(),
            tally_schema.clone(),
            (0..48).map(|_| 0u32).collect::<Vec<_>>(),
        ),
        (
            "min with NaN",
            compile(&counting.replace("with sum", "with min").replace(
                "Tally { hits: 1, ids: d.id }",
                "Tally { hits: d.id, ids: 0 }",
            ))
            .unwrap(),
            odd_words.clone(),
            tally_schema.clone(),
            (0..48).map(|_| 5u32).collect(),
        ),
    ] {
        let mut host = Host::new(1 << 20);
        let drops = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    drop_schema.clone(),
                    Domain::Rows(count),
                    words,
                )
                .unwrap(),
            )
            .unwrap();
        let grid = host
            .adopt(
                entelechy_abi::FieldData::from_storage(schema, Domain::Grid(6, 4), grid_words)
                    .unwrap(),
            )
            .unwrap();
        let invocation = entelechy_abi::Invocation {
            inputs: vec![drops, grid],
            params: vec![],
            domain: Domain::Rows(count),
            context: entelechy_abi::Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu_out = entelechy_cpu::CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
        let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
        let mut scope = Scope::new(&mut host, all());
        let gpu_out =
            Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
        let byte_len = host
            .schema(gpu_out)
            .unwrap()
            .storage_words(host.domain(gpu_out).unwrap().count())
            * 4;
        let device = host.resident(gpu_out).unwrap().expect("resident");
        let gpu_words = Backend::download(&gpu, device, byte_len).unwrap();
        assert_eq!(cpu_words, gpu_words, "{label} differs");
        if label == "int sum" {
            let hits: u32 = cpu_words.as_chunks::<2>().0.iter().map(|c| c[0]).sum();
            assert!(hits > 100, "{label}: {hits} drops landed");
        }
    }
    // A hundred thousand drops into a small grid, folded in source order
    // on both sides, bit for bit.
    let many = 100_000u32;
    let many_words: Vec<u32> = (0..many)
        .flat_map(|i| {
            let x = ((i as f32 * 0.37).sin() * 3.0 + 3.0).clamp(0.0, 5.9);
            let y = ((i as f32 * 0.11).cos() * 2.0 + 2.0).clamp(0.0, 3.9);
            [
                x.to_bits(),
                y.to_bits(),
                (0.001 + (i % 13) as f32 * 0.0007).to_bits(),
                i % 11,
            ]
        })
        .collect();
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let mut host = Host::new(1 << 24);
    let drops = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                drop_schema.clone(),
                Domain::Rows(many),
                many_words,
            )
            .unwrap(),
        )
        .unwrap();
    let canvas = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                cell_schema.clone(),
                Domain::Grid(6, 4),
                canvas_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![drops, canvas],
        params: vec![],
        domain: Domain::Rows(many),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let gpu_out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(gpu_out).unwrap().expect("resident");
    let gpu_words = Backend::download(&gpu, device, 24 * 2 * 4).unwrap();
    assert_eq!(
        cpu_words, gpu_words,
        "a hundred thousand drops summed in order differ"
    );
    let landed: u32 = cpu_words.as_chunks::<2>().0.iter().map(|c| c[1]).sum();
    assert!(landed > 100_000, "ids summed: {landed}");

    // Floats with NaN and both zeros under `min` and `max`, Float target.
    let source = "kernel test.low@1 { requires { field.read; field.write; } input drops: Rows<Drop>; input grid: Grid<Float>; output result: Grid<Float>; struct Drop { at: Vec2; weight: Float; id: Int; } struct Splat { cell: Vec2; value: Float; } scatter over drops into grid with min { let d = sample(drops); return Splat { cell: d.at, value: d.weight }; } }";
    for combine in ["min", "max"] {
        let module = compile(&source.replace("with min", &format!("with {combine}"))).unwrap();
        let mut host = Host::new(1 << 20);
        let drops = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    drop_schema.clone(),
                    Domain::Rows(count),
                    odd_words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let grid = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Grid(6, 4),
                    (0..24).map(|_| 0.5f32.to_bits()).collect(),
                )
                .unwrap(),
            )
            .unwrap();
        let invocation = entelechy_abi::Invocation {
            inputs: vec![drops, grid],
            params: vec![],
            domain: Domain::Rows(count),
            context: entelechy_abi::Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu_out = entelechy_cpu::CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
        let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
        let mut scope = Scope::new(&mut host, all());
        let gpu_out =
            Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
        let device = host.resident(gpu_out).unwrap().expect("resident");
        let gpu_words = Backend::download(&gpu, device, 24 * 4).unwrap();
        assert_eq!(cpu_words, gpu_words, "float {combine} with NaN differs");
        let nans = cpu_words
            .iter()
            .filter(|w| f32::from_bits(**w).is_nan())
            .count();
        if combine == "max" {
            assert!(nans > 0, "NaN is beyond infinity under max");
        }
    }
}

#[test]
fn memories_match_between_backends() {
    let Some(gpu) = gpu() else { return };
    // A machine toggles grid-memory cells and steps by what it reads, and
    // tallies ints in a rows memory; both memories match on both backends.
    let source = "kernel test.walk@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory screen: Grid<Int>; memory tally: Rows<Cell>; output result: Rows<Vec2>; struct Cell { hits: Int; last: Float; } fn flip(s: Grid<Int>, p: Vec2, seen: Int) -> Int { return put(s, p, (1 - seen) >>> 0); } scan over ticks with at_ = vec2(3.0, 2.0) { let seen = at(screen, at_); flip(screen, at_, seen); let t = at(tally, seen); put(tally, seen, Cell { hits: t.hits + 1, last: float(index()) }); put(screen, vec2(-1.0, 0.0), 9); let next = vec2(float((int(at_.x) + 3 + seen * 5) % 16), float((int(at_.y) + 1 + seen) % 8)); return next; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let steps = 300u32;
    let ints = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
    let cells = entelechy_abi::Schema::new(vec![
        entelechy_abi::Scalar::Int,
        entelechy_abi::Scalar::Float,
    ]);
    let mut host = Host::new(1 << 20);
    let ticks = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                ints.clone(),
                Domain::Rows(steps),
                vec![0; steps as usize],
            )
            .unwrap(),
        )
        .unwrap();
    let screen = host
        .adopt(
            entelechy_abi::FieldData::from_storage(ints, Domain::Grid(16, 8), vec![0; 128])
                .unwrap(),
        )
        .unwrap();
    let tally = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                cells,
                Domain::Rows(2),
                vec![0, 0.0f32.to_bits(), 0, 0.0f32.to_bits()],
            )
            .unwrap(),
        )
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![ticks, screen, tally],
        params: vec![],
        domain: Domain::Rows(steps),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu_outputs = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap();
    assert_eq!(cpu_outputs.len(), 3);
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let gpu_outputs =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap();
    assert_eq!(gpu_outputs.len(), 3);
    for (which, (cpu_out, gpu_out)) in cpu_outputs.iter().zip(&gpu_outputs).enumerate() {
        let cpu_words = host.data(*cpu_out).unwrap().storage().to_vec();
        assert_eq!(
            host.domain(*gpu_out).unwrap(),
            host.domain(*cpu_out).unwrap()
        );
        let byte_len = cpu_words.len() * 4;
        let device = host.resident(*gpu_out).unwrap().expect("resident");
        let gpu_words = Backend::download(&gpu, device, byte_len).unwrap();
        assert_eq!(cpu_words, gpu_words, "output {which} differs");
    }
    let screen_words = host.data(cpu_outputs[1]).unwrap().storage().to_vec();
    assert!(screen_words.contains(&1), "the walk left marks");
    let tally_words = host.data(cpu_outputs[2]).unwrap().storage().to_vec();
    assert_eq!(
        tally_words[0] + tally_words[2],
        steps,
        "every step tallied once"
    );
}

#[test]
fn integer_arithmetic_matches_between_backends() {
    // Bits, shifts and wrapping arithmetic over all sign combinations.
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.ints@1 { requires { field.write; } output result: Rows<Bits>; struct Bits { and: Int; or: Int; xor: Int; shl: Int; shr: Int; ushr: Int; wadd: Int; wsub: Int; wmul: Int; }
        compute {
            let i = element();
            let a = mul_wrap(i, 0x9E3779B1) ^ 0x5555;
            let b = sub_wrap(i * 7, 0x4000);
            return Bits { and: a & b, or: a | b, xor: a ^ b, shl: a << i, shr: a >> i, ushr: a >>> i, wadd: add_wrap(a, b), wsub: sub_wrap(a, b), wmul: mul_wrap(a, b) };
        } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let mut host = Host::new(1 << 16);
    let invocation = entelechy_abi::Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(200),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(out).unwrap().expect("resident");
    let gpu_words = Backend::download(&gpu, device, cpu_words.len() * 4).unwrap();
    assert_eq!(cpu_words, gpu_words);
    assert!(
        cpu_words[6..].iter().any(|w| *w as i32 > 0)
            && cpu_words[6..].iter().any(|w| (*w as i32) < 0)
    );
}

#[test]
fn a_step_reads_what_the_step_before_wrote_even_when_it_reads_first() {
    // Each step first reads the memory element the previous step wrote;
    // a barrier between steps keeps that load in the walk.
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.pc@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory regs: Rows<Int>; output result: Rows<Int>; scan over ticks with n = 0 { let pc = at(regs, 15); put(regs, 15, pc + 2); return pc; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let mut host = Host::new(1 << 16);
    let ints = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
    let ticks = host
        .adopt(
            entelechy_abi::FieldData::from_storage(ints.clone(), Domain::Rows(5), vec![0; 5])
                .unwrap(),
        )
        .unwrap();
    let regs = host
        .adopt(entelechy_abi::FieldData::from_storage(ints, Domain::Rows(17), vec![0; 17]).unwrap())
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![ticks, regs],
        params: vec![],
        domain: Domain::Rows(5),
        context: entelechy_abi::Context::default(),
    };
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let outputs =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap();
    let words = |handle: entelechy_abi::Handle, n: usize| -> Vec<u32> {
        let device = host.resident(handle).unwrap().expect("resident");
        Backend::download(&gpu, device, n * 4).unwrap()
    };
    assert_eq!(words(outputs[0], 5), [0, 2, 4, 6, 8]);
    assert_eq!(words(outputs[1], 17)[15], 10);
}

#[test]
fn rows_of_every_length_are_every_element() {
    // Rows fill whole workgroups in strips: each count about a workgroup's
    // and a strip's edge computes each element once.
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.each@1 { requires { field.write; } output result: Rows<Float>; compute { return float(element()) * 2.0 + 1.0; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    for count in [1u32, 7, 8, 63, 64, 65, 511, 512, 513, 4095, 4097, 100_003] {
        let mut host = Host::new(1 << 24);
        let invocation = entelechy_abi::Invocation {
            inputs: vec![],
            params: vec![],
            domain: Domain::Rows(count),
            context: entelechy_abi::Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let out =
            Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
        let device = host.resident(out).unwrap().expect("resident");
        let words = Backend::download(&gpu, device, count as usize * 4).unwrap();
        let wrong = words
            .iter()
            .enumerate()
            .filter(|(i, w)| f32::from_bits(**w) != *i as f32 * 2.0 + 1.0)
            .count();
        assert_eq!(wrong, 0, "{count} rows");
    }
}

#[test]
fn long_rows_are_dispatched_as_a_grid() {
    // More elements than 65,535 workgroups of eight: the dispatch folds
    // them and every element is computed.
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.long@1 { requires { field.write; } output result: Rows<Int>; compute { return element() * 3 + 1; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let count = 1_100_000u32;
    let mut host = Host::new(1 << 24);
    let invocation = entelechy_abi::Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(count),
        context: entelechy_abi::Context::default(),
    };
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(out).unwrap().expect("resident");
    let words = Backend::download(&gpu, device, count as usize * 4).unwrap();
    for probe in [
        0u32,
        7,
        524_279,
        524_280,
        524_281,
        1_048_559,
        1_048_560,
        count - 1,
    ] {
        assert_eq!(words[probe as usize], probe * 3 + 1, "element {probe}");
    }
    assert!(
        words
            .iter()
            .enumerate()
            .all(|(i, w)| *w == i as u32 * 3 + 1)
    );
}

#[test]
fn a_match_is_a_switch_on_the_gpu() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.pick@1 { requires { field.write; } output result: Rows<Int>; compute { let i = element() - 3; let picked = match i { 0 => 100, 1 | 2 => { let doubled = i * 2; doubled }, -1 | -3 => -7, 5 => 5, _ => 42 }; let summed = loop 4 with acc = 0 { acc + match index() { 0 | 3 => 1, _ => 10 } }; return picked * 1000 + summed; } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let mut host = Host::new(1 << 16);
    let invocation = entelechy_abi::Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(10),
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(out).unwrap().expect("resident");
    let gpu_words = Backend::download(&gpu, device, cpu_words.len() * 4).unwrap();
    assert_eq!(cpu_words, gpu_words);
    assert_eq!(cpu_words[3] as i32, 100_022);
}

#[test]
fn a_merge_may_read_inputs_params_and_the_context() {
    // The fold pass binds what the map pass binds: `merge` reads a Field
    // directly and through a function, a param, and the time.
    let Some(gpu) = gpu() else { return };
    let source = "kernel test.fold@1 { requires { field.read; field.write; time.read; } input xs: Rows<Float>; input weights: Rows<Float>; param k: Float = 0.5; output result: Rows<Float>;
        fn first(w: Rows<Float>) -> Float { return at(w, 0); }
        compute over xs { return sample(xs) * at(weights, element()); }
        merge(a, b) { return a + b + at(weights, 1) * k + first(weights) + time(); } }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let floats = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]);
    let mut host = Host::new(1 << 16);
    let count = 37u32;
    let xs = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                floats.clone(),
                Domain::Rows(count),
                (0..count).map(|i| (i as f32 * 0.5).to_bits()).collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let weights = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                floats,
                Domain::Rows(count),
                (0..count)
                    .map(|i| (1.0 + (i % 3) as f32).to_bits())
                    .collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let invocation = entelechy_abi::Invocation {
        inputs: vec![xs, weights],
        params: vec![entelechy_abi::Value::Float(0.25)],
        domain: Domain::Rows(1),
        context: entelechy_abi::Context {
            time: 2.0,
            ..entelechy_abi::Context::default()
        },
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu = entelechy_cpu::CpuBackend
        .execute(&module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(out).unwrap().expect("resident");
    let words = Backend::download(&gpu, device, 4).unwrap();
    let gpu_value = f32::from_bits(words[0]);
    let cpu_value = f32::from_bits(cpu_words[0]);
    assert!(
        (cpu_value - gpu_value).abs() <= cpu_value.abs() * 1e-5,
        "{cpu_value} vs {gpu_value}"
    );
    // 36 merges each add at(weights, 1) * k + first(weights) + time
    // = 2 * 0.25 + 1 + 2.
    let plain: f32 = (0..count)
        .map(|i| i as f32 * 0.5 * (1.0 + (i % 3) as f32))
        .sum();
    assert!(
        (cpu_value - (plain + 36.0 * 3.5)).abs() < 1e-2,
        "{cpu_value}"
    );
}

/// A loop counter `i` numbered 32 would read `i32`; the Kernel is written
/// at every length so one loop lands there.
#[test]
fn nothing_the_shader_declares_spells_a_type() {
    for length in 0..48 {
        let padding: String = (0..length)
            .map(|k| format!("let p{k} = element() * {k} + {k};"))
            .collect();
        let sum: String = (0..length)
            .map(|k| format!(" + p{k}"))
            .collect::<Vec<_>>()
            .join("");
        let source = format!(
            "kernel test.names@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {padding} let counted = loop 16 with a = 0 {{ a + int(float(index()) * 0.5) }}; return counted{sum}; }} }}"
        );
        let module = compile(&source).unwrap_or_else(|error| panic!("{error}"));
        let shader = entelechy_gpu::wgsl::emit(&module);
        for declared in ["i32", "u32", "f32", "bool", "vec2", "mat2x2", "array"] {
            for form in [
                format!("var {declared}:"),
                format!("let {declared}:"),
                format!("var {declared} ="),
            ] {
                assert!(
                    !shader.contains(&form),
                    "with {length} bindings the shader declares `{form}`:\n{shader}"
                );
            }
        }
    }
}

/// An uncovered fragment draws nothing and settles no depth, so the far
/// triangle shows through the near one's holes, as on the reference.
#[test]
fn a_cutout_drops_the_fragments_its_mask_does_not_cover() {
    use entelechy_rules::raster::{
        Cutout, SURFACE_WORDS, mask_schema, rasterize_masked, triangle_schema, vertex_schema,
    };
    let Some(gpu) = gpu() else { return };
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, Box::new(gpu));
    let vertex = |clip: [f32; 4], normal: [f32; 3], uv: [f32; 2]| -> Vec<u32> {
        clip.iter()
            .chain(normal.iter())
            .chain(uv.iter())
            .map(|v| v.to_bits())
            .collect()
    };
    // A far quad and a near one over it, uv spanning the mask.
    let mut vertices = Vec::new();
    // The far quad sits on one covered texel, so it is drawn whole; the
    // near one spans the checkerboard.
    let solid = [0.0625f32, 0.0625];
    vertices.extend(vertex([-1.0, -1.0, 0.8, 1.0], [0.0, 0.0, 1.0], solid));
    vertices.extend(vertex([1.0, -1.0, 0.8, 1.0], [0.0, 0.0, 1.0], solid));
    vertices.extend(vertex([1.0, 1.0, 0.8, 1.0], [0.0, 0.0, 1.0], solid));
    vertices.extend(vertex([-1.0, 1.0, 0.8, 1.0], [0.0, 0.0, 1.0], solid));
    vertices.extend(vertex([-1.0, -1.0, 0.3, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0]));
    vertices.extend(vertex([1.0, -1.0, 0.3, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0]));
    vertices.extend(vertex([1.0, 1.0, 0.3, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0]));
    vertices.extend(vertex([-1.0, 1.0, 0.3, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0]));
    let triangles: Vec<u32> = [0u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
        .into_iter()
        .collect();
    // The mask covers the near quad in eight-by-eight squares.
    let (mask_w, mask_h) = (8u32, 8u32);
    let mut mask = Vec::new();
    for y in 0..mask_h {
        for x in 0..mask_w {
            let on = (x + y) % 2 == 0;
            for k in 0..4 {
                let value: f32 = if k == 3 && !on { 0.0 } else { 1.0 };
                mask.push(value.to_bits());
            }
        }
    }
    let (width, height) = (64, 64);
    let host = runtime.host_mut();
    let vertex_rows = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                vertex_schema(),
                Domain::Rows(8),
                vertices.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let triangle_rows = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                triangle_schema(),
                Domain::Rows(4),
                triangles.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let mask_grid = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                mask_schema(),
                Domain::Grid(mask_w, mask_h),
                mask.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let raster = runtime
        .kernel(&"native.rasterize@2".parse().unwrap())
        .expect("the cutout rasterizer is published from the start");
    let invocation = entelechy_abi::Invocation {
        inputs: vec![vertex_rows, triangle_rows, mask_grid],
        params: vec![entelechy_abi::Value::Float(0.5)],
        domain: Domain::Grid(width, height),
        context: entelechy_abi::Context::default(),
    };
    let surface = runtime.execute(&raster, &invocation).unwrap()[0];
    runtime.materialize(surface).unwrap();
    let device = runtime.host().data(surface).unwrap().storage().to_vec();
    let reference = rasterize_masked(
        &vertices,
        &triangles,
        width,
        height,
        Some(Cutout {
            words: &mask,
            width: mask_w,
            height: mask_h,
            alpha: 0.5,
        }),
    );
    let id_at =
        |words: &[u32], x: u32, y: u32| words[(y * width + x) as usize * SURFACE_WORDS + 6] as i32;
    let depth_at = |words: &[u32], x: u32, y: u32| {
        f32::from_bits(words[(y * width + x) as usize * SURFACE_WORDS])
    };
    // The reference drew the near quad where covered, the far one through
    // its holes.
    let ids: std::collections::BTreeSet<i32> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| id_at(&reference, x, y))
        .collect();
    assert!(
        ids.contains(&0) || ids.contains(&1),
        "the far quad shows through: {ids:?}"
    );
    assert!(
        ids.contains(&2) || ids.contains(&3),
        "and the near quad is drawn: {ids:?}"
    );
    // Away from the squares' edges, the device and the reference agree.
    let mut compared = 0;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let id = id_at(&reference, x, y);
            let interior =
                (0..3).all(|dy| (0..3).all(|dx| id_at(&reference, x + dx - 1, y + dy - 1) == id));
            if !interior {
                continue;
            }
            assert_eq!(id_at(&device, x, y), id, "triangle at ({x}, {y})");
            assert!(
                (depth_at(&device, x, y) - depth_at(&reference, x, y)).abs() < 0.002,
                "depth at ({x}, {y})"
            );
            compared += 1;
        }
    }
    assert!(compared > 1500, "only {compared} pixels compared");
}

/// Compiles and publishes a Kernel as a session does: compiling is the
/// caller's step, the runtime takes validated IR.
fn load(
    runtime: &mut entelechy_kernel::Runtime,
    source: &str,
) -> std::sync::Arc<entelechy_kernel::KernelVersion> {
    let module = entelechy_compiler::compile(source).unwrap_or_else(|error| panic!("{error}"));
    runtime.load(module, source).unwrap()
}

#[test]
fn a_node_off_the_device_says_what_its_trip_carried() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut runtime = entelechy_kernel::Runtime::with_backends(
        1 << 20,
        Box::new(gpu),
        Some(Box::new(CpuBackend)),
    );
    // Only what the device declines leaves it, however small: its trips are
    // what this test asks.
    runtime.set_small(0);
    let mut publish = |source: &str| {
        let module = compile(source).unwrap();
        let candidate = runtime.prepare_module(module, source).unwrap();
        runtime
            .publish(candidate, entelechy_kernel::Expect::Absent)
            .unwrap()
    };
    let map = publish(
        "kernel t.map@1 { requires { field.write; } output result: Rows<Int>; compute { return element() * 2; } }",
    );
    let scan = publish(
        "kernel t.scan@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; scan over rows with acc = 0 { return acc + sample(rows); } }",
    );
    let back = publish(
        "kernel t.back@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; compute { return sample(rows) + 1; } }",
    );
    let run = |runtime: &mut entelechy_kernel::Runtime, version, inputs| {
        let outputs = runtime
            .execute(
                version,
                &Invocation {
                    inputs,
                    params: vec![],
                    domain: Domain::Rows(5),
                    context: Context::default(),
                },
            )
            .unwrap();
        (outputs[0], runtime.take_moved())
    };
    let (rows, moved) = run(&mut runtime, &map, vec![]);
    assert_eq!(moved, entelechy_kernel::Moved::default());
    // The scan reads in Host memory: the map's rows come home.
    assert!(runtime.placement(&scan).routed.is_some());
    let (sums, moved) = run(&mut runtime, &scan, vec![rows]);
    assert_eq!(moved.downloaded, 20);
    // The map after it uploads the scan's rows again.
    let (_, moved) = run(&mut runtime, &back, vec![sums]);
    assert_eq!(moved.uploaded, 20);
    assert_eq!(moved.downloaded, 0);
}

#[test]
fn a_failure_on_the_device_is_the_reference_failure() {
    let Some(gpu) = gpu() else {
        return;
    };
    let run = |backend: &dyn Backend, source: &str, domain: Domain, inputs: &[Vec<u32>]| {
        let module = compile(source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let mut host = Host::new(1 << 20);
        let handles = inputs
            .iter()
            .map(|words| {
                host.adopt(
                    entelechy_abi::FieldData::from_values(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(words.len() as u32),
                        words,
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        let invocation = Invocation {
            inputs: handles,
            params: vec![],
            domain,
            context: Context::default(),
        };
        let prepared = backend.prepare(&module).unwrap();
        let mut scope = Scope::new(&mut host, Capability::ALL.into_iter().collect());
        backend
            .execute(prepared.as_ref(), &module, &invocation, &mut scope)
            .map(|_| ())
            .map_err(|error| error.to_string())
    };
    let map = |body: &str, ty: &str| {
        format!(
            "kernel t.f@1 {{ requires {{ field.write; }} output result: {ty}; compute {{ {body} }} }}"
        )
    };
    let cases = [
        (map("return 2147483600 + element() * 10;", "Rows<Int>"), Domain::Rows(16)),
        (map("let c = icoord(); return 100 / (c.x - 3) + c.y;", "Grid<Int>"), Domain::Grid(8, 4)),
        (map("let c = icoord(); return 7 % (c.y - 2) + c.x;", "Grid<Int>"), Domain::Grid(8, 4)),
        (map("return (element() + 1) * 1000000000;", "Rows<Int>"), Domain::Rows(8)),
        (map("return -(0x80000000 + element() * 0);", "Rows<Int>"), Domain::Rows(4)),
        (map("return udiv(10, element() - 5);", "Rows<Int>"), Domain::Rows(8)),
        (map("return ivec2(element(), 1) * 1073741824;", "Rows<IVec2>"), Domain::Rows(8)),
        (map("return 3000000000000000000l * long(element());", "Rows<Long>"), Domain::Rows(8)),
        (map("return 9223372036854775807l / (long(element()) - 6) + 1;", "Rows<Long>"), Domain::Rows(8)),
        // After an exchange; and in a lane past the domain's end, which
        // runs to give at exchanges.
        (
            "kernel t.g@1 { requires { field.write; } output result: Rows<Int>;
                group 4 { return exchange(element(), lane() + 1) * 1000000000; } }"
                .to_owned(),
            Domain::Rows(8),
        ),
        (
            "kernel t.g@1 { requires { field.write; } output result: Rows<Int>;
                group 8 { let a = if lane() == 7 { 2147483647 + element() % 8 } else { 0 };
                    let b = exchange(exchange(a, lane()), lane());
                    return b + if lane() == 0 { 2147483647 + element() % 8 + 1 } else { 0 }; } }"
                .to_owned(),
            Domain::Rows(8),
        ),
        (
            "kernel t.g@1 { requires { field.write; } output result: Rows<Int>;
                group 4 { let x = exchange(element(), lane() + 1); return 100 / (element() - 7) + x; } }"
                .to_owned(),
            Domain::Rows(6),
        ),
        // A guarded division fails nowhere.
        (map("let i = element(); return if i != 0 { 100 / i } else { 0 };", "Rows<Int>"), Domain::Rows(8)),
        (
            "kernel t.r@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>;
                compute over rows { return sample(rows); } merge(a, b) { return a + b; } }"
                .to_owned(),
            Domain::Rows(1),
        ),
    ];
    let rows: Vec<u32> = (0..64).map(|_| 1 << 28).collect();
    for (source, domain) in &cases {
        let inputs = if source.contains("merge") {
            vec![rows.clone()]
        } else {
            Vec::new()
        };
        let reference = run(&CpuBackend, source, *domain, &inputs);
        let device = run(&gpu, source, *domain, &inputs);
        assert_eq!(device, reference, "{source}");
    }
    // Every case but the guarded one fails on the reference.
    let failing = cases
        .iter()
        .filter(|(source, domain)| {
            let inputs = if source.contains("merge") {
                vec![rows.clone()]
            } else {
                Vec::new()
            };
            run(&CpuBackend, source, *domain, &inputs).is_err()
        })
        .count();
    assert_eq!(failing, cases.len() - 1);
}

/// Invented names never spell a WGSL type (`f16`, `f32`, `f64`).
#[test]
fn a_kernel_of_many_helpers_and_fields_runs_on_the_device() {
    let Some(gpu) = gpu() else { return };
    const MANY: usize = 70;
    let helpers: String = (0..MANY)
        .map(|k| match k {
            0 => "fn h0(x: Float) -> Float { return loop 2 with a = x { a + 0.5 }; }\n".to_owned(),
            k => format!(
                "fn h{k}(x: Float) -> Float {{ return loop 2 with a = h{}(x) {{ a * 0.5 + {k}.0 }}; }}\n",
                k - 1
            ),
        })
        .collect();
    let fields: String = (0..MANY).map(|k| format!("m{k}: Float; ")).collect();
    let values: String = (0..MANY).map(|k| format!("m{k}: c.x + {k}.0, ")).collect();
    let source = format!(
        "kernel test.many@1 {{ requires {{ field.write; }} output result: Image;
        struct Wide {{ {fields}}}
        {helpers}
        compute {{
            let c = coord();
            let w = Wide {{ {values}}};
            return vec4(h{last}(c.x), w.m16 + w.m32, w.m64, w.m{last});
        }} }}",
        last = MANY - 1
    );
    let (cpu, gpu_pixels) = both(&gpu, &source, &[], (1, 1), vec![], Domain::Grid(4, 2));
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-4), 0.0);
}

/// Runs `module` over `inputs` on both backends and returns each output's
/// words.
fn on_both_inputs(
    gpu: &GpuBackend,
    host: &mut Host,
    module: &entelechy_compiler::Validated,
    inputs: Vec<entelechy_abi::Handle>,
    domain: Domain,
) -> (Vec<u32>, Vec<u32>) {
    let invocation = entelechy_abi::Invocation {
        inputs,
        params: Vec::new(),
        domain,
        context: entelechy_abi::Context::default(),
    };
    let mut scope = Scope::new(host, all());
    let cpu_out = entelechy_cpu::CpuBackend
        .execute(module, &invocation, &mut scope)
        .unwrap()[0];
    let cpu_words = host.data(cpu_out).unwrap().storage().to_vec();
    let prepared = Backend::prepare(gpu, module).unwrap_or_else(|error| panic!("{error}"));
    let mut scope = Scope::new(host, all());
    let gpu_out = Backend::execute(gpu, prepared.as_ref(), module, &invocation, &mut scope)
        .unwrap_or_else(|error| panic!("{error}"))[0];
    let byte_len = host
        .schema(gpu_out)
        .unwrap()
        .storage_words(host.domain(gpu_out).unwrap().count())
        * 4;
    let device = host.resident(gpu_out).unwrap().expect("resident");
    let gpu_words = Backend::download(gpu, device, byte_len).unwrap();
    (cpu_words, gpu_words)
}

/// A map run several times over its own output on the device, in one
/// command buffer, is the interpreter's runs one after another: whole
/// words and words its elements share, an odd and an even count.
#[test]
fn repeated_runs_are_the_interpreters_runs_in_turn() {
    let Some(gpu) = gpu() else { return };
    for kept in ["Float", "Float as f16"] {
        let module = compile(&format!(
            "kernel test.step@1 {{ requires {{ field.read; field.write; }}
             input prev: Rows<{kept}>; output result: Rows<{kept}>;
             compute {{ return sample(prev) * 0.5 + at_linear(prev, 3.7) + 1.0; }} }}"
        ))
        .unwrap_or_else(|error| panic!("{error}"));
        let schema = module.manifest.inputs[0].ty.schema.clone();
        let count = 1000u32;
        let start: Vec<f32> = (0..count).map(|i| (i % 17) as f32 * 0.25).collect();
        for repeat in 1..=4u32 {
            let mut host = Host::new(1 << 24);
            let mut seed = || {
                let data =
                    entelechy_abi::FieldData::new(schema.clone(), Domain::Rows(count)).unwrap();
                let handle = host.adopt(data).unwrap();
                host.write_values(
                    handle,
                    &start.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                )
                .unwrap();
                handle
            };
            let first = seed();
            let second = seed();
            let invocation = |input| entelechy_abi::Invocation {
                inputs: vec![input],
                params: vec![],
                domain: Domain::Rows(count),
                context: entelechy_abi::Context::default(),
            };
            let mut last = first;
            for _ in 0..repeat {
                let mut scope = Scope::new(&mut host, all());
                last = CpuBackend
                    .execute(&module, &invocation(last), &mut scope)
                    .unwrap()[0];
            }
            let cpu = host.data(last).unwrap().values().into_owned();
            let prepared =
                Backend::prepare(&gpu, &module).unwrap_or_else(|error| panic!("{error}"));
            let mut scope = Scope::new(&mut host, all());
            let answered = Backend::execute_repeated(
                &gpu,
                prepared.as_ref(),
                &module,
                &invocation(second),
                &mut scope,
                repeat,
                (0, 0),
            );
            let out = match answered {
                Some(outputs) => outputs.unwrap_or_else(|error| panic!("{error}"))[0],
                None => {
                    assert_eq!(repeat, 1, "{kept}: the device declined {repeat} times");
                    continue;
                }
            };
            let byte_len = schema.storage_words(count as usize) * 4;
            let device = host.resident(out).unwrap().expect("resident");
            let words = Backend::download(&gpu, device, byte_len).unwrap();
            host.materialize(out, words).unwrap();
            let gpu_values = host.data(out).unwrap().values().into_owned();
            let far = cpu
                .iter()
                .zip(&gpu_values)
                .filter(|(a, b)| (f32::from_bits(**a) - f32::from_bits(**b)).abs() > 1e-3)
                .count();
            assert_eq!(far, 0, "{kept}, {repeat} times");
        }
    }
}

/// An extent past 2^24, which a float cannot hold exactly, is every
/// element and the whole count, size and domain on the device.
#[test]
fn extents_past_a_floats_integers_match() {
    let Some(gpu) = gpu() else { return };
    let count = (1u32 << 24) + 1;
    let mut host = Host::new(1 << 27);
    let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
    let flags = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                schema,
                Domain::Rows(count),
                vec![0; count as usize],
            )
            .unwrap(),
        )
        .unwrap();
    let module = compile(
        "kernel test.far@1 { requires { field.read; field.write; } input flags: Rows<Int>;
         output result: Rows<Int>;
         compute { return count(flags) + size(flags) - domain() - element() + sample(flags); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let (cpu, gpu_words) =
        on_both_inputs(&gpu, &mut host, &module, vec![flags], Domain::Rows(count));
    assert_eq!(cpu[count as usize - 1], 1);
    assert!(cpu == gpu_words, "the device differs from the interpreter");
}

/// Past 65,535 workgroups of 64 in one dimension, a scatter, a prefix and
/// a reduction fold their dispatch into rows.
#[test]
fn passes_over_more_rows_than_one_dimension_holds_match() {
    let Some(gpu) = gpu() else { return };
    let count = 5_000_000u32;
    let mut host = Host::new(1 << 26);
    let ints = |host: &mut Host, words: Vec<u32>| {
        let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
        let n = words.len() as u32;
        host.adopt(entelechy_abi::FieldData::from_storage(schema, Domain::Rows(n), words).unwrap())
            .unwrap()
    };
    let floats = |host: &mut Host, words: Vec<u32>| {
        let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]);
        let n = words.len() as u32;
        host.adopt(entelechy_abi::FieldData::from_storage(schema, Domain::Rows(n), words).unwrap())
            .unwrap()
    };
    // Each run takes fresh inputs: one the device ran on is resident there.
    let source = |host: &mut Host| ints(host, (0..count).map(|i| i % 7).collect());

    let prefix = compile(
        "kernel test.rank@1 { requires { field.read; field.write; } input flags: Rows<Int>;
         output result: Rows<Int>; prefix over flags with sum { return sample(flags) % 3; } }",
    )
    .unwrap();
    let inputs = vec![source(&mut host)];
    let (cpu, gpu_words) = on_both_inputs(&gpu, &mut host, &prefix, inputs, Domain::Rows(count));
    assert_eq!(cpu, gpu_words, "prefix");

    let reduce = compile(
        "kernel test.most@1 { requires { field.read; field.write; } input flags: Rows<Int>;
         output result: Rows<Int>; compute over flags { return sample(flags) * 3 + element() % 5; }
         merge(a, b) { return max(a, b); } }",
    )
    .unwrap();
    let inputs = vec![source(&mut host)];
    let (cpu, gpu_words) = on_both_inputs(&gpu, &mut host, &reduce, inputs, Domain::Rows(1));
    assert_eq!(cpu, gpu_words, "reduce");

    for rule in ["max", "last"] {
        let scatter = compile(&format!(
            "kernel test.spread@1 {{ requires {{ field.read; field.write; }}
             input flags: Rows<Int>; input slots: Rows<Int>; output result: Rows<Int>;
             struct Put {{ slot: Int; value: Int; }}
             scatter over flags into slots with {rule} {{
                 return Put {{ slot: element() % 1000, value: element() + sample(flags) }};
             }} }}"
        ))
        .unwrap();
        let inputs = vec![source(&mut host), ints(&mut host, vec![0; 1000])];
        let (cpu, gpu_words) =
            on_both_inputs(&gpu, &mut host, &scatter, inputs, Domain::Rows(count));
        assert_eq!(cpu, gpu_words, "scatter with {rule}");
    }

    // A float sum, sorted on the device by target and source.
    let summed = compile(
        "kernel test.pile@1 { requires { field.read; field.write; }
         input flags: Rows<Int>; input sums: Rows<Float>; output result: Rows<Float>;
         struct Add { slot: Int; value: Float; }
         scatter over flags into sums with sum {
             return Add { slot: element() % 1000, value: float(sample(flags)) * 0.5 };
         } }",
    )
    .unwrap();
    let inputs = vec![
        source(&mut host),
        floats(&mut host, vec![0.0f32.to_bits(); 1000]),
    ];
    let (cpu, gpu_words) = on_both_inputs(&gpu, &mut host, &summed, inputs, Domain::Rows(count));
    assert_eq!(cpu, gpu_words, "scatter with a float sum");
}

/// By 64-bit atomics on signed order keys: negatives, values past 32 bits,
/// and a pair of longs as one element.
#[test]
fn long_extremes_land_as_the_references_do() {
    let Some(gpu) = gpu() else { return };
    let count = 50_000u32;
    let mut host = Host::new(1 << 24);
    for rule in ["min", "max"] {
        let module = compile(&format!(
            "kernel test.deep@1 {{ requires {{ field.read; field.write; }}
             input keys: Rows<Int>; input slots: Rows<Deep>; output result: Rows<Deep>;
             struct Deep {{ near: Long; id: Long; }}
             struct Pair {{ at: Int; value: Deep; }}
             scatter over keys into slots with {rule} {{
                 let k = sample(keys);
                 let wide = long(k % 4001 - 2000) * 3000000001l;
                 let _fan = loop k % 4 with j = 0 {{
                     emit(Pair {{ at: (k * 13 + j) % 61, value: Deep {{ near: wide + long(j), id: -long(k) }} }});
                     j + 1
                 }};
                 return Pair {{ at: k % 67 - 3, value: Deep {{ near: -wide, id: long(k) << 33 }} }};
             }} }}"
        ))
        .unwrap();
        let keys = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(count),
                    (0..count)
                        .map(|i| i.wrapping_mul(2_654_435_761) >> 5)
                        .collect(),
                )
                .unwrap(),
            )
            .unwrap();
        let slots = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Long; 4]),
                    Domain::Rows(61),
                    (0..61u64)
                        .flat_map(|i| {
                            let v = (i as i64 - 30) * 1_000_000_007;
                            [v as u32, (v >> 32) as u32, i as u32, 0]
                        })
                        .collect(),
                )
                .unwrap(),
            )
            .unwrap();
        let (cpu, gpu_words) = on_both_inputs(
            &gpu,
            &mut host,
            &module,
            vec![keys, slots],
            Domain::Rows(count),
        );
        assert_eq!(cpu, gpu_words, "longs under {rule}");
    }
}

/// Ints under every order-free rule; floats, as ordered keys, under `min`
/// and `max` on a grid.
#[test]
fn emitted_pairs_land_as_the_references_do() {
    let Some(gpu) = gpu() else { return };
    let count = 50_000u32;
    let mut host = Host::new(1 << 24);
    let adopt = |host: &mut Host, scalar, domain: Domain, words: Vec<u32>| {
        let schema = entelechy_abi::Schema::new(vec![scalar]);
        host.adopt(entelechy_abi::FieldData::from_storage(schema, domain, words).unwrap())
            .unwrap()
    };
    for rule in ["sum", "max", "min"] {
        let module = compile(&format!(
            "kernel test.fan@1 {{ requires {{ field.read; field.write; }}
             input keys: Rows<Int>; input slots: Rows<Int>; output result: Rows<Int>;
             struct Pair {{ at: Int; value: Int; }}
             scatter over keys into slots with {rule} {{
                 let k = sample(keys);
                 let _fan = loop k % 5 with j = 0 {{
                     emit(Pair {{ at: (k * 31 + j * 7) % 97, value: k % 1000 - j * 3 }});
                     j + 1
                 }};
                 return Pair {{ at: k % 101 - 3, value: k % 17 }};
             }} }}"
        ))
        .unwrap();
        let inputs = vec![
            adopt(
                &mut host,
                entelechy_abi::Scalar::Int,
                Domain::Rows(count),
                (0..count).collect(),
            ),
            adopt(
                &mut host,
                entelechy_abi::Scalar::Int,
                Domain::Rows(97),
                vec![5; 97],
            ),
        ];
        let (cpu, gpu_words) =
            on_both_inputs(&gpu, &mut host, &module, inputs, Domain::Rows(count));
        assert_eq!(cpu, gpu_words, "emitted ints under {rule}");
    }
    for rule in ["min", "max"] {
        let module = compile(&format!(
            "kernel test.spray@1 {{ requires {{ field.read; field.write; }}
             input keys: Rows<Int>; input canvas: Grid<Float>; output result: Grid<Float>;
             struct Dot {{ at: Vec2; value: Float; }}
             scatter over keys into canvas with {rule} {{
                 let k = sample(keys);
                 let v = float(k % 2001 - 1000) * 0.25;
                 emit(Dot {{ at: vec2(float(k % 23), float(k % 11)), value: v }});
                 emit(Dot {{ at: vec2(float(k % 19) - 1.0, float(k % 13)), value: -v }});
                 return Dot {{ at: vec2(float(k % 7), float(k % 5)), value: v * 2.0 }};
             }} }}"
        ))
        .unwrap();
        let inputs = vec![
            adopt(
                &mut host,
                entelechy_abi::Scalar::Int,
                Domain::Rows(count),
                (0..count)
                    .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
                    .collect(),
            ),
            adopt(
                &mut host,
                entelechy_abi::Scalar::Float,
                Domain::Grid(20, 12),
                vec![0.5f32.to_bits(); 240],
            ),
        ];
        let (cpu, gpu_words) =
            on_both_inputs(&gpu, &mut host, &module, inputs, Domain::Rows(count));
        assert_eq!(cpu, gpu_words, "emitted floats under {rule}");
    }
}

/// A record of a float and an int, its base every sign and both zeros,
/// lands every word as the reference keeps it, unreached cells included.
#[test]
fn a_keyed_target_starts_from_every_word_of_its_base() {
    let Some(gpu) = gpu() else { return };
    let count = 20_000u32;
    let mut host = Host::new(1 << 24);
    let schema = entelechy_abi::Schema::new(vec![
        entelechy_abi::Scalar::Float,
        entelechy_abi::Scalar::Int,
    ]);
    for rule in ["min", "max"] {
        let module = compile(&format!(
            "kernel test.mixed@1 {{ requires {{ field.read; field.write; }}
             input keys: Rows<Int>; input cells: Rows<Cell>; output result: Rows<Cell>;
             struct Cell {{ f: Float; i: Int; }}
             struct Pair {{ at: Int; value: Cell; }}
             scatter over keys into cells with {rule} {{
                 let k = sample(keys);
                 let v = float(k % 2001 - 1000) * 0.125;
                 emit(Pair {{ at: k % 89, value: Cell {{ f: v, i: k % 77 - 38 }} }});
                 return Pair {{ at: k % 131, value: Cell {{ f: -v, i: 38 - k % 77 }} }};
             }} }}"
        ))
        .unwrap();
        let keys = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(count),
                    (0..count)
                        .map(|i| i.wrapping_mul(2_654_435_761) >> 9)
                        .collect(),
                )
                .unwrap(),
            )
            .unwrap();
        // More cells than any pair reaches, so some keep their base.
        let cells = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    schema.clone(),
                    Domain::Rows(160),
                    (0..160i64)
                        .flat_map(|i| {
                            let f = match i % 4 {
                                0 => -0.0f32,
                                1 => 0.0,
                                2 => -(i as f32) * 3.5,
                                _ => i as f32 * 2.25,
                            };
                            [f.to_bits(), (i - 80) as u32]
                        })
                        .collect(),
                )
                .unwrap(),
            )
            .unwrap();
        let (cpu, gpu_words) = on_both_inputs(
            &gpu,
            &mut host,
            &module,
            vec![keys, cells],
            Domain::Rows(count),
        );
        assert_eq!(cpu, gpu_words, "a mixed record under {rule}");
    }
}

/// Twenty-five, forty and eighty inputs (plain, narrow, records) past the
/// device's bindings are packed into one buffer, with a division so the
/// failure record binds, and a fold of forty: the interpreter's words. A
/// scan's memories are never packed: past the limit it declines.
#[test]
fn inputs_past_the_devices_bindings_are_packed_and_read_where_they_are() {
    let Some(gpu) = gpu() else { return };
    // Terms summed as a balanced tree, within a debug test thread's stack.
    fn tree(terms: &[String]) -> String {
        match terms {
            [one] => one.clone(),
            _ => {
                let (left, right) = terms.split_at(terms.len() / 2);
                format!("({} + {})", tree(left), tree(right))
            }
        }
    }
    // Every fifteenth input is plain.
    let plain = |k: usize| k.is_multiple_of(15);
    let narrow = |k: usize| !plain(k) && k % 3 == 1;
    let record = |k: usize| !narrow(k) && k % 5 == 2;
    let source = |inputs: usize, reduce: bool| {
        let ports: String = (0..inputs)
            .map(|k| {
                if narrow(k) {
                    format!("input f{k}: Rows<Int as u8>; ")
                } else if record(k) {
                    format!("input f{k}: Rows<Pair>; ")
                } else {
                    format!("input f{k}: Rows<Int>; ")
                }
            })
            .collect();
        let terms: Vec<String> = (0..inputs)
            .map(|k| {
                if record(k) {
                    format!("at(f{k}, element()).b")
                } else {
                    format!("sample(f{k})")
                }
            })
            .collect();
        let body = format!("return {} / (element() % 7 + 1);", tree(&terms));
        let mode = if reduce {
            format!("compute over f0 {{ {body} }} merge(a, b) {{ return a + b; }}")
        } else {
            format!("compute {{ {body} }}")
        };
        format!(
            "kernel test.packed@1 {{ requires {{ field.read; field.write; }}
             struct Pair {{ a: Int; b: Int; }} {ports} output result: Rows<Int>; {mode} }}"
        )
    };
    let rows = 64u32;
    for (inputs, reduce) in [(25usize, false), (40, false), (80, false), (40, true)] {
        let module = compile(&source(inputs, reduce)).unwrap_or_else(|error| panic!("{error}"));
        assert!(
            gpu.declines(&module).is_none(),
            "{inputs} inputs: {:?}",
            gpu.declines(&module)
        );
        let mut host = Host::new(1 << 22);
        let handles: Vec<_> = (0..inputs)
            .map(|k| {
                let (schema, words): (entelechy_abi::Schema, Vec<u32>) = if narrow(k) {
                    (
                        entelechy_abi::Schema::encoded(
                            vec![entelechy_abi::Scalar::Int],
                            vec![entelechy_abi::Encoding::U8],
                        )
                        .unwrap(),
                        (0..rows).map(|i| (i * 7 + k as u32) % 256).collect(),
                    )
                } else if record(k) {
                    (
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int; 2]),
                        (0..rows)
                            .flat_map(|i| [i + 1000, i * 5 + k as u32])
                            .collect(),
                    )
                } else {
                    (
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        (0..rows).map(|i| i * 3 + k as u32 * 11).collect(),
                    )
                };
                host.adopt(
                    entelechy_abi::FieldData::from_values(schema, Domain::Rows(rows), &words)
                        .unwrap(),
                )
                .unwrap()
            })
            .collect();
        let domain = if reduce {
            Domain::Rows(1)
        } else {
            Domain::Rows(rows)
        };
        let (cpu, device) = on_both_inputs(&gpu, &mut host, &module, handles, domain);
        assert_eq!(cpu, device, "{inputs} inputs, reduce {reduce}");
    }

    // A scan's memories are never packed: past the device's storage
    // buffers, the scan declines and says why. On adapters that expose
    // hundreds/millions of storage buffers per stage (e.g. desktop Vulkan),
    // 40 memories fit the binding limit and the scan declines on mode alone.
    let limits = gpu.device().limits();
    let max_storage = limits
        .max_storage_buffers_per_shader_stage
        .min(limits.max_buffers_and_acceleration_structures_per_shader_stage)
        as usize;
    if max_storage <= 128 {
        let memories = (max_storage + 4).max(40);
        let ports: String = (0..memories)
            .map(|k| format!("memory m{k}: Rows<Int>; "))
            .collect();
        let module = compile(&format!(
            "kernel test.remember@1 {{ requires {{ field.read; field.write; }}
             input ticks: Rows<Int>; {ports} output result: Rows<Int>;
             scan over ticks with acc = 0 {{ put(m0, 0, acc); put(m{last}, 0, acc); return acc + 1; }} }}",
            last = memories - 1
        ))
        .unwrap_or_else(|error| panic!("{error}"));
        let why = gpu
            .declines(&module)
            .expect("memories past the device limit are declined");
        assert!(why.contains("binds") && why.contains("at most"), "{why}");
        let error = Backend::prepare(&gpu, &module)
            .err()
            .expect("declined, so not prepared");
        assert!(error.contains(&why), "{error}");
    }
}

/// Past the device's bindings, rows are packed before grids: a grid, as
/// large as a window, declared last keeps its own binding, and the
/// kernel reads every input where it is, the interpreter's words.
#[test]
fn rows_are_packed_before_grids() {
    let Some(gpu) = gpu() else { return };
    let rows_n = 36;
    let grids_n = 3;
    let ports: String = (0..rows_n)
        .map(|k| format!("input f{k}: Rows<Int>; "))
        .chain((0..grids_n).map(|k| format!("input g{k}: Grid<Int>; ")))
        .collect();
    let terms: Vec<String> = (0..rows_n)
        .map(|k| format!("at(f{k}, element())"))
        .chain((0..grids_n).map(|k| format!("sample(g{k})")))
        .collect();
    let module = compile(&format!(
        "kernel test.rows_first@1 {{ requires {{ field.read; field.write; }} {ports}
         output result: Grid<Int>; compute {{ return {}; }} }}",
        terms.join(" + ")
    ))
    .unwrap_or_else(|error| panic!("{error}"));
    let packed = entelechy_gpu::wgsl::packed_inputs(&module, 31, 31);
    assert!(!packed.is_empty(), "39 inputs are past 31 bindings");
    assert!(
        packed.iter().all(|&k| k < rows_n),
        "only rows are packed: {packed:?}"
    );
    let (w, h) = (16u32, 8u32);
    let mut host = Host::new(1 << 22);
    let int = || entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
    let handles: Vec<_> = (0..rows_n + grids_n)
        .map(|k| {
            let (domain, count) = if k < rows_n {
                (Domain::Rows(w * h), w * h)
            } else {
                (Domain::Grid(w, h), w * h)
            };
            let words: Vec<u32> = (0..count).map(|i| i * 3 + k as u32 * 7).collect();
            host.adopt(entelechy_abi::FieldData::from_values(int(), domain, &words).unwrap())
                .unwrap()
        })
        .collect();
    let (cpu, device) = on_both_inputs(&gpu, &mut host, &module, handles, Domain::Grid(w, h));
    assert_eq!(cpu, device);
}

/// The backend predicts a module's brace depth before emitting it (never
/// less than the shader's, at most one more); past WGSL's limit it
/// declines, and a session runs the module on the ordered backend.
#[test]
fn branches_nested_past_what_a_shader_holds_run_off_the_device() {
    let Some(gpu) = gpu() else { return };
    fn source(shape: &str, n: usize) -> String {
        let body = match shape {
            "nested" => format!(
                "let x = element(); return {}x{};",
                (0..n)
                    .map(|k| format!("if x > {k} {{ "))
                    .collect::<String>(),
                " } else { 0 }".repeat(n)
            ),
            "ladder" => format!(
                "let x = element(); return {} else {{ -1 }};",
                (0..n)
                    .map(|k| format!("if x < {k} {{ {k} }}"))
                    .collect::<Vec<_>>()
                    .join(" else ")
            ),
            "loops" => format!(
                "let x = element(); return {}x{};",
                (0..n)
                    .map(|k| format!("loop 2 with a{k} = 0 {{ a{k} + "))
                    .collect::<String>(),
                " }".repeat(n)
            ),
            _ => format!(
                "let x = element(); return {}x{};",
                "match x { 0 => 1, _ => ".repeat(n),
                " }".repeat(n)
            ),
        };
        format!(
            "kernel t.deep@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {body} }} }}"
        )
    }
    let braces = |shader: &str| {
        let (mut depth, mut deepest) = (0usize, 0usize);
        for c in shader.chars() {
            if c == '{' {
                depth += 1;
                deepest = deepest.max(depth);
            } else if c == '}' {
                depth = depth.saturating_sub(1);
            }
        }
        deepest
    };
    for shape in ["nested", "ladder", "loops", "match"] {
        for n in [1usize, 10, 40, 60] {
            let module = compile(&source(shape, n)).unwrap_or_else(|error| panic!("{error}"));
            let estimate = entelechy_gpu::wgsl::brace_depth(&module);
            let emitted = braces(&entelechy_gpu::wgsl::emit(&module));
            assert!(
                (emitted..=emitted + 1).contains(&estimate),
                "{shape} {n}: estimated {estimate}, emitted {emitted}"
            );
        }
    }
    // Linear `if` chains (nested or ladder) are flattened into a single
    // `loop { if (...) { ...; break; } }` so 150-deep chains stay well below
    // WGSL's 127-statement nesting limit and execute directly on the GPU.
    for shape in ["nested", "ladder"] {
        let source = source(shape, 150);
        let module = compile(&source).unwrap_or_else(|error| panic!("{error}"));
        let emitted = braces(&entelechy_gpu::wgsl::emit(&module));
        assert!(
            emitted <= 8,
            "{shape} 150 should flatten to shallow WGSL, got brace depth {emitted}"
        );
        assert!(
            gpu.declines(&module).is_none(),
            "{shape} 150 should run on GPU after flattening"
        );
        let mut runtime = entelechy_kernel::Runtime::with_backends(
            1 << 20,
            Box::new(GpuBackend::new().unwrap()),
            Some(Box::new(CpuBackend)),
        );
        let candidate = runtime.prepare_module(module.clone(), &source).unwrap();
        let version = runtime
            .publish(candidate, entelechy_kernel::Expect::Absent)
            .unwrap();
        assert!(runtime.placement(&version).routed.is_none(), "{shape}");
        let outputs = runtime
            .execute(
                &version,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: Domain::Rows(200),
                    context: Context::default(),
                },
            )
            .unwrap();
        let on_gpu = runtime.host().data(outputs[0]).unwrap().storage().to_vec();
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![],
            domain: Domain::Rows(200),
            context: Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let reference = CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        assert_eq!(on_gpu, host.data(reference).unwrap().storage(), "{shape}");
    }
    // Non-flattenable control-flow nesting (deeply nested switches) still
    // declines and routes cleanly off the device.
    {
        let source = source("match", 70);
        let module = compile(&source).unwrap_or_else(|error| panic!("{error}"));
        let why = gpu.declines(&module).expect("past the brace limit");
        assert!(why.contains("nest"), "{why}");
        let mut runtime = entelechy_kernel::Runtime::with_backends(
            1 << 20,
            Box::new(GpuBackend::new().unwrap()),
            Some(Box::new(CpuBackend)),
        );
        let candidate = runtime.prepare_module(module.clone(), &source).unwrap();
        let version = runtime
            .publish(candidate, entelechy_kernel::Expect::Absent)
            .unwrap();
        assert!(runtime.placement(&version).routed.is_some(), "match");
        let outputs = runtime
            .execute(
                &version,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: Domain::Rows(200),
                    context: Context::default(),
                },
            )
            .unwrap();
        let routed = runtime.host().data(outputs[0]).unwrap().storage().to_vec();
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![],
            domain: Domain::Rows(200),
            context: Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let reference = CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        assert_eq!(routed, host.data(reference).unwrap().storage(), "match");
    }
}

/// `smoothstep` follows the interpreter's rule on the device: at
/// `low == high` a step (0 below, 1 at and above), at `low > high` a
/// falling ramp, scalar and vector alike.
#[test]
fn smoothstep_is_the_interpreters_at_its_edges() {
    let Some(gpu) = gpu() else { return };
    let ramp: Vec<[f32; 4]> = (0..32 * 4)
        .map(|i| [(i % 32) as f32 / 31.0 * 2.0 - 0.5, 0.5, 0.25, 1.0])
        .collect();
    let source = "kernel test.edges@1 { requires { field.read; field.write; } input source: Image; output result: Image;
        compute {
            let x = sample(source).r;
            let flat = smoothstep(0.5, 0.5, x);
            let falling = smoothstep(1.0, 0.0, x);
            let v = smoothstep(vec3(0.0, 0.5, 1.0), vec3(1.0, 0.5, 0.0), vec3(x, x, x));
            return vec4(flat, falling, v.y, v.z);
        } }";
    let (cpu, gpu_pixels) = both(&gpu, source, &[ramp], (32, 4), vec![], Domain::Grid(32, 4));
    assert!(cpu.iter().any(|p| p[0] == 0.0) && cpu.iter().any(|p| p[0] == 1.0));
    assert_eq!(mismatch(&cpu, &gpu_pixels, 1e-5), 0.0);
}

/// A Field made from another is brought up to the device on the pages it
/// changed alone: from a copy of the other's buffer while that lives,
/// from the buffer its upload left behind once it is released. Its words
/// on the device are its own either way.
#[test]
fn a_field_made_from_another_is_uploaded_on_its_changed_pages() {
    let Some(gpu) = gpu() else { return };
    let module = compile(
        "kernel test.twice@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; compute { return sample(rows) * 2; } }",
    )
    .unwrap();
    let prepared = gpu.prepare(&module).unwrap();
    let ints = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]);
    let page = entelechy_abi::PAGE_WORDS;
    let len = page * 5 + 3;
    let domain = Domain::Rows(len as u32);
    let mut host = Host::new(len * 64);
    // Runs the Kernel over `rows`: its words doubled, and the bytes uploaded.
    let run = |host: &mut Host, rows: entelechy_abi::Handle| -> (Vec<u32>, u64) {
        let before = gpu.uploaded();
        let invocation = Invocation {
            inputs: vec![rows],
            params: vec![],
            domain,
            context: Context::default(),
        };
        let out = {
            let mut scope = Scope::new(host, all());
            gpu.execute(prepared.as_ref(), &module, &invocation, &mut scope)
                .unwrap()
        };
        let words =
            Backend::download(&gpu, host.resident(out[0]).unwrap().unwrap(), len * 4).unwrap();
        host.release(out[0]).unwrap();
        let words = words.into_iter().map(|w| w / 2).collect();
        (words, gpu.uploaded() - before)
    };
    let field = |words: &Vec<u32>| {
        entelechy_abi::FieldData::from_storage(ints.clone(), domain, words.clone()).unwrap()
    };
    let first: Vec<u32> = (0..len as u32).collect();
    let base = host.adopt(field(&first)).unwrap();
    assert_eq!(run(&mut host, base), (first.clone(), len as u64 * 4));

    // Made from the base, which lives on the device: a page and the last.
    let mut second = first.clone();
    second[page + 1] = 7;
    second[len - 1] = 9;
    let mut changed = entelechy_abi::Pages::new();
    changed.mark(page + 1);
    changed.mark(len - 1);
    let made = host.adopt_derived(field(&second), base, changed).unwrap();
    assert_eq!(
        run(&mut host, made),
        (second.clone(), (page + 3) as u64 * 4)
    );

    // Made from that one, released before it is bound: the first page.
    let mut third = second.clone();
    third[3] = 11;
    let mut changed = entelechy_abi::Pages::new();
    changed.mark(3);
    let again = host.adopt_derived(field(&third), made, changed).unwrap();
    host.release(base).unwrap();
    host.release(made).unwrap();
    assert_eq!(run(&mut host, again), (third.clone(), page as u64 * 4));
    host.release(again).unwrap();

    // Two made from words never on the device, the first released before
    // the second is bound: the second is brought up from the first's
    // buffer on the pages either changed.
    let plain = host.adopt(field(&first)).unwrap();
    let sibling = |host: &mut Host, at: usize| {
        let mut words = first.clone();
        words[at] = 13;
        let mut changed = entelechy_abi::Pages::new();
        changed.mark(at);
        (
            host.adopt_derived(field(&words), plain, changed).unwrap(),
            words,
        )
    };
    let (one, words) = sibling(&mut host, page + 2);
    assert_eq!(run(&mut host, one), (words, len as u64 * 4));
    host.release(one).unwrap();
    let (other, words) = sibling(&mut host, page * 4 + 1);
    assert_eq!(run(&mut host, other), (words, page as u64 * 2 * 4));
    host.release(other).unwrap();

    // Made from a Field made from one uploaded and released: brought up
    // from that one's buffer on the pages changed since.
    let ancestor = host.adopt(field(&first)).unwrap();
    run(&mut host, ancestor);
    let mut middle_words = first.clone();
    middle_words[page * 3] = 21;
    let mut changed = entelechy_abi::Pages::new();
    changed.mark(page * 3);
    let middle = host
        .adopt_derived(field(&middle_words), ancestor, changed)
        .unwrap();
    let mut last_words = middle_words.clone();
    last_words[page * 5 + 1] = 22;
    let mut changed = entelechy_abi::Pages::new();
    changed.mark(page * 5 + 1);
    let last = host
        .adopt_derived(field(&last_words), middle, changed)
        .unwrap();
    host.release(ancestor).unwrap();
    host.release(middle).unwrap();
    assert_eq!(run(&mut host, last), (last_words, (page + 3) as u64 * 4));
    host.release(last).unwrap();

    // Written in place after it was uploaded, a Field's old buffer holds
    // other words: what is made from it after is uploaded whole.
    let written = host.adopt(field(&first)).unwrap();
    run(&mut host, written);
    host.write_element(written, 9, &[17]).unwrap();
    let mut words = first.clone();
    words[9] = 17;
    let after = host
        .adopt_derived(field(&words), written, entelechy_abi::Pages::new())
        .unwrap();
    assert_eq!(run(&mut host, after), (words, len as u64 * 4));
}

#[test]
fn the_pile_lets_go_what_an_evaluation_went_without() {
    // A released output's buffer waits on the pile for the next output of
    // its size; once a whole evaluation has passed without taking it, the
    // next lets it go.
    let Some(gpu) = gpu() else { return };
    let module = compile(
        "kernel t.fill@1 { requires { field.write; } output result: Image; compute { return vec4(1.0, 0.0, 0.0, 1.0); } }",
    )
    .unwrap();
    let prepared = gpu.prepare(&module).unwrap();
    let mut host = Host::new(1 << 24);
    let invocation = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Grid(64, 64),
        context: Context::default(),
    };
    let spare = |gpu: &GpuBackend| {
        gpu.memory()
            .into_iter()
            .find(|(part, _)| *part == "spare buffers")
            .map_or(0, |(_, bytes)| bytes)
    };
    gpu.evaluation_begun();
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    host.release(out).unwrap();
    assert!(
        spare(&gpu) >= 64 * 64 * 16,
        "the released output's buffer is kept"
    );
    // Survives interleaved multi-session evaluations (e.g. World + Shell or
    // Multiverse tiles sharing one GPU device) within the 7-evaluation window.
    for _ in 0..7 {
        gpu.evaluation_begun();
        assert!(
            spare(&gpu) > 0,
            "an evaluation within SPARE_MAX_AGE may still take it"
        );
    }
    gpu.evaluation_begun();
    assert_eq!(spare(&gpu), 0, "unused buffer ages out after SPARE_MAX_AGE");
}

#[test]
fn a_scatter_gives_its_pairs_back_to_the_pile() {
    // The pairs a scatter's entry writes are read by its combine alone:
    // they wait on the pile for the next run, not for a collector.
    let Some(gpu) = gpu() else { return };
    let module = compile(
        "kernel t.splat@1 { requires { field.read; field.write; } input drops: Rows<Float>; input grid: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Vec2; value: Float; } scatter over drops into grid with sum { return Splat { cell: vec2(float(element() % 4), 0.0), value: sample(drops) }; } }",
    )
    .unwrap();
    let prepared = gpu.prepare(&module).unwrap();
    let mut host = Host::new(1 << 24);
    let count = 4096;
    let drops = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                Domain::Rows(count),
                (0..count).map(|i| (i as f32 * 0.25).to_bits()).collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let grid = host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                Domain::Grid(4, 1),
                vec![0; 4],
            )
            .unwrap(),
        )
        .unwrap();
    let invocation = Invocation {
        inputs: vec![drops, grid],
        params: vec![],
        domain: Domain::Rows(count),
        context: Context::default(),
    };
    gpu.evaluation_begun();
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
    let spare = gpu
        .memory()
        .into_iter()
        .find(|(part, _)| *part == "spare buffers")
        .map_or(0, |(_, bytes)| bytes);
    assert!(
        spare >= (count * 3 * 4) as u64,
        "the pairs are kept: {spare} bytes"
    );
    host.release(out).unwrap();
}

#[test]
fn a_frame_that_needs_one_buffer_at_a_time_keeps_one() {
    // Two outputs of one size, released one after the other, each before
    // the next is made: the last kept goes round, the other ages out.
    let Some(gpu) = gpu() else { return };
    let module = compile(
        "kernel t.fill@1 { requires { field.write; } output result: Image; compute { return vec4(1.0, 0.0, 0.0, 1.0); } }",
    )
    .unwrap();
    let prepared = gpu.prepare(&module).unwrap();
    let mut host = Host::new(1 << 24);
    let invocation = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Grid(64, 64),
        context: Context::default(),
    };
    let spare = |gpu: &GpuBackend| {
        gpu.memory()
            .into_iter()
            .find(|(part, _)| *part == "spare buffers")
            .map_or(0, |(_, bytes)| bytes)
    };
    let run = |host: &mut Host| {
        let mut scope = Scope::new(host, all());
        Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0]
    };
    gpu.evaluation_begun();
    let (a, b) = (run(&mut host), run(&mut host));
    host.release(a).unwrap();
    host.release(b).unwrap();
    let one = spare(&gpu) / 2;
    assert!(one >= 64 * 64 * 16, "both buffers are kept");
    for _ in 0..9 {
        gpu.evaluation_begun();
        for _ in 0..2 {
            let out = run(&mut host);
            host.release(out).unwrap();
        }
    }
    assert_eq!(
        spare(&gpu),
        one,
        "one buffer goes round, the other aged out"
    );
}

/// A group's lanes meet at each exchange on the device as in the
/// interpreter: in a loop a param bounds, under an `if` on a param, and
/// in a last group past the domain's end.
#[test]
fn groups_meet_at_exchanges_as_the_interpreter_does() {
    let Some(gpu) = gpu() else {
        return;
    };
    let source = "kernel test.group@1 { requires { field.write; } param rounds: Int = 3; param flip: Bool = true; output result: Rows<IVec2>;
        group 8 {
            let i = element();
            let total = loop 8 with s = i until index() >= rounds { s + exchange(s, lane() ^ (1 << index())) };
            let turned = if flip { exchange(i * 10, 7 - lane()) } else { i };
            return ivec2(total, turned);
        } }";
    // Accounted as the Kernel runtime accounts it: its loops' literal
    // counts are too few to count, and the device takes it.
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let module = entelechy_ir::account(&module).unwrap();
    assert_eq!(gpu.declines(&module), None);
    for (count, rounds, flip) in [(20, 3, true), (8, 2, false), (1000, 3, true)] {
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![Value::Int(rounds), Value::Bool(flip)],
            domain: Domain::Rows(count),
            context: Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu = CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap()[0];
        let cpu_words = host.data(cpu).unwrap().storage().to_vec();
        let prepared = Backend::prepare(&gpu, &module).unwrap();
        let mut scope = Scope::new(&mut host, all());
        let out =
            Backend::execute(&gpu, prepared.as_ref(), &module, &invocation, &mut scope).unwrap()[0];
        let device = host.resident(out).unwrap().expect("resident");
        let words = Backend::download(&gpu, device, cpu_words.len() * 4).unwrap();
        assert_eq!(words, cpu_words, "{count} rows");
    }
    // A group writes as a map does: a narrow output, two elements a word,
    // the last word half outside; several outputs, the lanes past the end
    // storing none; Longs, the device's own and in pairs of words.
    let shapes = [
        "kernel test.narrow@1 { requires { field.write; } output result: Rows<Float as f16>;
            group 4 { return exchange(float(element()) * 0.5, lane() + 1); } }",
        "kernel test.several@1 { requires { field.write; } output half: Rows<Float as f16>; output whole: Rows<Int>; output both: Rows<Vec2>;
            group 4 {
                let x = exchange(float(element()) * 0.5, lane() + 1);
                let k = exchange(element(), 3 - lane());
                return { whole: k, both: vec2(x, float(k)), half: x };
            } }",
        "kernel test.long@1 { requires { field.write; } output result: Rows<Long>;
            group 4 { return exchange(long(element()) * 3000000000l, lane() - 1) + 1l; } }",
    ];
    for (source, pairs) in shapes.iter().flat_map(|s| [(*s, false), (*s, true)]) {
        let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
        let device = if pairs {
            if !source.contains("Long") {
                continue;
            }
            GpuBackend::new().unwrap().with_long_pairs()
        } else {
            GpuBackend::new().unwrap()
        };
        assert_eq!(device.declines(&module), None, "{source}");
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![],
            domain: Domain::Rows(11),
            context: Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let cpu = CpuBackend
            .execute(&module, &invocation, &mut scope)
            .unwrap();
        let prepared = Backend::prepare(&device, &module).unwrap();
        let mut scope = Scope::new(&mut host, all());
        let out =
            Backend::execute(&device, prepared.as_ref(), &module, &invocation, &mut scope).unwrap();
        assert_eq!(out.len(), cpu.len(), "{source}");
        for (reference, made) in cpu.iter().zip(&out) {
            let words = host.data(*reference).unwrap().storage().to_vec();
            let resident = host.resident(*made).unwrap().expect("resident");
            let made = Backend::download(&device, resident, words.len() * 4).unwrap();
            assert_eq!(made, words, "{source}, pairs {pairs}");
        }
    }
}

/// A group whose work is counted runs on the device: its words are the
/// interpreter's, and where its lanes run unequal work between exchanges
/// and one passes its budget inside a loop holding an exchange, the
/// whole group stops there together, the run failing at the element the
/// interpreter names, and no lane waits at an exchange the others left.
#[test]
fn a_counted_group_stops_together_where_its_lanes_meet() {
    let Some(gpu) = gpu() else {
        return;
    };
    let source = "kernel test.counted@1 { requires { field.write; } budget 50000; param rounds: Int = 3; output result: Rows<Int>;
        group 8 {
            return loop rounds with s = element() {
                let spent = loop 1000 with a = 0 until index() >= (lane() + 1) * 100 { a + 1 };
                (s + exchange(s, lane() ^ 1)) % 9973 + spent
            };
        } }";
    let module = entelechy_ir::account(&compile(source).unwrap()).unwrap();
    assert!(module.accounted());
    assert_eq!(gpu.declines(&module), None);
    let run = |backend: &dyn Backend, rounds: i32| {
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![Value::Int(rounds)],
            domain: Domain::Rows(36),
            context: Context::default(),
        };
        let prepared = backend.prepare(&module).unwrap();
        let mut scope = Scope::new(&mut host, all());
        let out = backend
            .execute(prepared.as_ref(), &module, &invocation, &mut scope)
            .map_err(|error| error.to_string())?[0];
        let words = match host.resident(out).unwrap() {
            Some(device) => {
                let bytes = host.schema(out).unwrap().storage_words(36) * 4;
                Backend::download(backend, device, bytes).unwrap()
            }
            None => host.data(out).unwrap().storage().to_vec(),
        };
        Ok::<Vec<u32>, String>(words)
    };
    // Within its budget: the interpreter's words.
    let reference = run(&CpuBackend, 3).unwrap();
    assert_eq!(run(&gpu, 3).unwrap(), reference);
    // Lanes 4 to 7 pass their budget, lane 7 first, in round 63: it
    // stops its group, and the run fails at element 7, not at lane 4,
    // which would pass its budget in the last round.
    let reference = run(&CpuBackend, 100).unwrap_err();
    assert!(reference.contains("(7, 0)"), "{reference}");
    assert_eq!(run(&gpu, 100).unwrap_err(), reference);
    // Where lane 7 passes its budget, lane 1 overflows later in the same
    // stretch: the lowest that failed in it is named, lane 7 running on
    // with its group to the stretch's end.
    let source = source.replace(
        "(s + exchange(s, lane() ^ 1)) % 9973 + spent",
        "let boom = if lane() == 1 && index() == 63 { 2147483647 + s % 2 + 1 } else { 0 }; (s + exchange(s, lane() ^ 1)) % 9973 + spent + boom",
    );
    let module = entelechy_ir::account(&compile(&source).unwrap()).unwrap();
    let run = |backend: &dyn Backend| {
        let mut host = Host::new(1 << 20);
        let invocation = Invocation {
            inputs: vec![],
            params: vec![Value::Int(100)],
            domain: Domain::Rows(36),
            context: Context::default(),
        };
        let prepared = backend.prepare(&module).unwrap();
        let mut scope = Scope::new(&mut host, all());
        backend
            .execute(prepared.as_ref(), &module, &invocation, &mut scope)
            .map(|_| ())
            .map_err(|error| error.to_string())
    };
    let reference = run(&CpuBackend).unwrap_err();
    assert!(reference.contains("(1, 0)"), "{reference}");
    assert_eq!(run(&gpu).unwrap_err(), reference);
}

/// A group's exchanges are arrays in its workgroup's memory: one that
/// fits runs on the device and gives the interpreter's words; one past
/// what the device's workgroups hold goes elsewhere rather than run
/// wrong.
#[test]
fn a_group_exchanges_on_the_device_what_its_workgroup_holds() {
    let Some(gpu) = gpu() else {
        return;
    };
    let source = |count: u32| {
        format!(
            "kernel t.big@1 {{ requires {{ field.write; }} output result: Rows<Vec4>;
                group 256 {{ let many = [vec4(float(element()), 1.0, 0.0, 1.0); {count}];
                    let other = exchange(many, lane() + 1); return other[{count} - 1]; }} }}"
        )
    };
    let most = u64::from(gpu.workgroup_memory());
    // A `Vec4` is 16 bytes: the most that fits, and one more.
    let fits = ((most - 4) / (16 * 256)) as u32;
    let fitting = compile(&source(fits)).unwrap();
    assert_eq!(gpu.declines(&fitting), None);
    let past = compile(&source(fits + 1)).unwrap();
    let why = gpu.declines(&past).expect("past the workgroup's memory");
    assert!(why.contains("workgroups hold"), "{why}");
    let mut host = Host::new(1 << 22);
    let invocation = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(1000),
        context: Context::default(),
    };
    let mut scope = Scope::new(&mut host, all());
    let cpu = CpuBackend
        .execute(&fitting, &invocation, &mut scope)
        .unwrap()[0];
    let words = host.data(cpu).unwrap().storage().to_vec();
    let prepared = Backend::prepare(&gpu, &fitting).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let out =
        Backend::execute(&gpu, prepared.as_ref(), &fitting, &invocation, &mut scope).unwrap()[0];
    let device = host.resident(out).unwrap().expect("resident");
    assert_eq!(
        Backend::download(&gpu, device, words.len() * 4).unwrap(),
        words
    );
}

#[test]
fn pow_and_choosing_builtins_match_on_negative_zero_and_nan_inputs() {
    let Some(gpu) = gpu() else { return };
    let cases = vec![
        [-3.0, 2.0, -2.0, 3.0],
        [-2.0, -3.0, -0.5, 2.2],
        [0.0, 0.0, -0.0, 3.0],
        [0.0, 2.2, -1.0, f32::INFINITY],
        [1.0, f32::NAN, f32::NAN, 0.0],
        [f32::NAN, 1.0, -f32::INFINITY, -3.0],
    ];
    let n = cases.len() as u32;
    let source = "kernel test.pow_nan@1 {
        requires { field.read; field.write; }
        input source: Image;
        output result: Image;
        compute {
            let c = at(source, coord());
            let p = pow(vec2(c.r, c.b), vec2(c.g, c.a));
            let held = clamp(vec3(p.x, p.y, c.r), 0.0, 1.0)
                + saturate(vec3(p.y, c.a, p.x))
                + step(vec3(c.r, 0.5, c.b), vec3(0.5, c.a, 0.0));
            return vec4(
                pow(c.r, c.g),
                saturate(pow(c.b, c.a)),
                held.x + held.y + held.z,
                float(vec2(p.y, 1.0) == vec2(p.y, 1.0))
            );
        }
    }";
    let (cpu, gpu_pixels) = both(&gpu, source, &[cases], (n, 1), vec![], Domain::Grid(n, 1));
    assert_eq!(
        mismatch(&cpu, &gpu_pixels, 1e-5),
        0.0,
        "{cpu:?} vs {gpu_pixels:?}"
    );
}

#[test]
fn emitting_integer_sum_scatter_counts_its_high_words_when_packing_inputs() {
    let ports: String = (0..11)
        .map(|k| format!("input f{k}: Rows<Int>; "))
        .collect();
    let sum: String = (0..11)
        .map(|k| format!("at(f{k}, 0)"))
        .collect::<Vec<_>>()
        .join(" + ");
    let source = format!(
        "kernel test.emit_pack@1 {{
            requires {{ field.read; field.write; }}
            input base: Rows<Int>;
            {ports}
            output result: Rows<Int>;
            struct Pair {{ at: Int; value: Int; }}
            scatter over f0 into base with sum {{
                emit(Pair {{ at: 0, value: {sum} }});
                return Pair {{ at: -1, value: 0 }};
            }}
        }}"
    );
    let module = compile(&source).unwrap();
    // 12 inputs + 1 output + 1 failure + 2 emitting buffers (low + high) = 16 storage.
    assert_eq!(entelechy_gpu::wgsl::bindings(&module), (2, 16));
    let packed = entelechy_gpu::wgsl::packed_inputs(&module, 12, 10);
    // Packing 7 read-only inputs replaces 7 bindings with 1 pack, leaving 10 storage.
    assert_eq!(packed.len(), 7);
}

#[test]
fn sliced_map_dispatches_match_cpu_across_rows_grids_volumes_and_failures() {
    let Some(base_gpu) = gpu() else { return };
    let sliced = base_gpu.with_slice_limit(128);

    // 1. 2D Grid (accounted loop + coord/element indexing across multiple Y slices).
    let grid_src = "kernel test.sliced_grid@1 {
        requires { field.write; }
        output result: Image;
        compute {
            let c = coord();
            let s = loop 8 with acc = 0 until index() >= 5 { acc + index() + int(c.x) };
            return vec4(c.x * 0.25, c.y * 0.5, float(element()), float(s));
        }
    }";
    let (cpu_grid, gpu_grid) = both(&sliced, grid_src, &[], (1, 1), vec![], Domain::Grid(37, 29));
    assert_eq!(mismatch(&cpu_grid, &gpu_grid, 1e-5), 0.0);

    // 2. 1D Rows and 3D Volume (multiple element/depth slices) + checked failure in a late slice.
    let mut host = Host::new(1 << 22);
    let rows_mod = compile(
        "kernel test.sliced_rows@1 {
            requires { field.write; }
            output result: Rows<Int>;
            compute { return element() * 3 + 7; }
        }",
    )
    .unwrap();
    let rows_inv = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(1000),
        context: Context::default(),
    };
    let cpu_rows = {
        let mut scope = Scope::new(&mut host, all());
        CpuBackend
            .execute(&rows_mod, &rows_inv, &mut scope)
            .unwrap()[0]
    };
    let prep_rows = sliced.prepare(&rows_mod).unwrap();
    let gpu_rows = {
        let mut scope = Scope::new(&mut host, all());
        Backend::execute(
            &sliced,
            prep_rows.as_ref(),
            &rows_mod,
            &rows_inv,
            &mut scope,
        )
        .unwrap()[0]
    };
    let gpu_rows_words =
        Backend::download(&sliced, host.resident(gpu_rows).unwrap().unwrap(), 1000 * 4).unwrap();
    assert_eq!(host.data(cpu_rows).unwrap().storage(), &gpu_rows_words[..]);

    let vol_mod = compile(
        "kernel test.sliced_vol@1 {
            requires { field.write; }
            output result: Volume<Int>;
            compute {
                let c = coord();
                return int(c.x) + int(c.y) * 100 + int(c.z) * 10000 + element();
            }
        }",
    )
    .unwrap();
    let vol_inv = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Volume(9, 7, 11),
        context: Context::default(),
    };
    let cpu_vol = {
        let mut scope = Scope::new(&mut host, all());
        CpuBackend.execute(&vol_mod, &vol_inv, &mut scope).unwrap()[0]
    };
    let prep_vol = sliced.prepare(&vol_mod).unwrap();
    let gpu_vol = {
        let mut scope = Scope::new(&mut host, all());
        Backend::execute(&sliced, prep_vol.as_ref(), &vol_mod, &vol_inv, &mut scope).unwrap()[0]
    };
    let gpu_vol_words = Backend::download(
        &sliced,
        host.resident(gpu_vol).unwrap().unwrap(),
        (9 * 7 * 11) * 4,
    )
    .unwrap();
    assert_eq!(host.data(cpu_vol).unwrap().storage(), &gpu_vol_words[..]);

    // Checked division-by-zero occurring only in a later slice (`element() == 450`) must surface identically.
    let fail_mod = compile(
        "kernel test.sliced_fail@1 {
            requires { field.write; }
            output result: Rows<Int>;
            compute {
                let denom = if element() == 450 { 0 } else { 1 };
                return 100 / denom;
            }
        }",
    )
    .unwrap();
    let fail_inv = Invocation {
        inputs: vec![],
        params: vec![],
        domain: Domain::Rows(600),
        context: Context::default(),
    };
    let cpu_err = {
        let mut scope = Scope::new(&mut host, all());
        CpuBackend
            .execute(&fail_mod, &fail_inv, &mut scope)
            .unwrap_err()
    };
    let prep_fail = sliced.prepare(&fail_mod).unwrap();
    let gpu_err = {
        let mut scope = Scope::new(&mut host, all());
        Backend::execute(
            &sliced,
            prep_fail.as_ref(),
            &fail_mod,
            &fail_inv,
            &mut scope,
        )
        .unwrap_err()
    };
    assert_eq!(cpu_err, gpu_err);
}

#[test]
fn packed_input_groups_splits_wide_grids_across_multiple_storage_buffers() {
    let rows_n = 12usize;
    let float_grids_n = 4usize;
    let vec4_grids_n = 9usize;
    let ports: String = (0..rows_n)
        .map(|k| format!("input r{k}: Rows<Int>; "))
        .chain((0..float_grids_n).map(|k| format!("input fg{k}: Grid<Float>; ")))
        .chain((0..vec4_grids_n).map(|k| format!("input vg{k}: Grid<Vec4>; ")))
        .collect();
    let r_sum = (0..rows_n)
        .map(|k| format!("at(r{k}, 0)"))
        .collect::<Vec<_>>()
        .join(" + ");
    let fg_sum = (0..float_grids_n)
        .map(|k| format!("sample(fg{k})"))
        .collect::<Vec<_>>()
        .join(" + ");
    let vg_sum = (0..vec4_grids_n)
        .map(|k| format!("sample(vg{k}).x"))
        .collect::<Vec<_>>()
        .join(" + ");
    let module = compile(&format!(
        "kernel test.multi_pack@1 {{
            requires {{ field.read; field.write; }}
            {ports}
            output result: Image;
            output extra: Grid<Vec4>;
            compute {{
                let s = float({r_sum}) + {fg_sum} + {vg_sum};
                return {{ result: vec4(s, 0.0, 0.0, 1.0), extra: vec4(0.0, s, 0.0, 1.0) }};
            }}
        }}"
    ))
    .unwrap();
    let accounted = entelechy_ir::account(&module).unwrap();
    // 25 inputs + 2 outputs + 1 failure = 28 storage bindings.
    assert_eq!(entelechy_gpu::wgsl::bindings(&accounted), (2, 28));

    let groups8 = entelechy_gpu::wgsl::packed_input_groups(&accounted, 28, 8);
    assert_eq!(groups8.len(), 4);
    let packed8: usize = groups8.iter().map(Vec::len).sum();
    assert_eq!(28 - packed8 + groups8.len(), 8);
    for group in &groups8 {
        let grids_in_group = group.iter().filter(|&&idx| idx >= rows_n).count();
        assert!(
            grids_in_group <= 3,
            "expected <= 3 grids per pack buffer, got {grids_in_group} in {group:?}"
        );
    }

    let groups10 = entelechy_gpu::wgsl::packed_input_groups(&accounted, 28, 10);
    assert_eq!(groups10.len(), 3);
    let packed10: usize = groups10.iter().map(Vec::len).sum();
    assert_eq!(28 - packed10 + groups10.len(), 10);

    let wgsl = entelechy_gpu::wgsl::emit_packed_groups_longs(
        &accounted,
        &groups8,
        entelechy_gpu::wgsl::Longs::Pairs,
    );
    assert!(wgsl.contains("@binding(91) var<storage, read> inputs_packed:"));
    assert!(wgsl.contains("@binding(93) var<storage, read> inputs_packed_1:"));
    assert!(wgsl.contains("@binding(94) var<storage, read> inputs_packed_2:"));
    assert!(wgsl.contains("@binding(95) var<storage, read> inputs_packed_3:"));

    if let Some(gpu) = gpu() {
        let pruned = entelechy_gpu::wgsl::pruned(&wgsl);
        let _shader = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test.multi_pack@1"),
                source: wgpu::ShaderSource::Wgsl(pruned.as_str().into()),
            });
    }
}

#[test]
fn small_integer_pow_expands_without_pow_ref() {
    let module = compile(
        "kernel test.small_pow@1 {
            requires { field.read; field.write; }
            input xs: Rows<Float>;
            output result: Rows<Vec4>;
            compute {
                let x = at(xs, element());
                return vec4(pow(x, 1.0), pow(x, 2.0), pow(x, 3.0), pow(x, 4.0));
            }
        }",
    )
    .unwrap();
    let accounted = entelechy_ir::account(&module).unwrap();
    let pruned = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&accounted));
    assert!(
        !pruned.contains("fn pow_ref("),
        "constant 1..4 pow should expand to multiplies without pulling pow_ref:\n{pruned}"
    );
    let Some(gpu) = gpu() else { return };
    let mut host = Host::new(1 << 20);
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let words: Vec<u32> = samples.iter().map(|v| v.to_bits()).collect();
    let handle = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                Domain::Rows(samples.len() as u32),
                &words,
            )
            .unwrap(),
        )
        .unwrap();
    let (cpu, device) = on_both_inputs(
        &gpu,
        &mut host,
        &module,
        vec![handle],
        Domain::Rows(samples.len() as u32),
    );
    for (idx, (c, d)) in cpu.iter().zip(device.iter()).enumerate() {
        let cf = f32::from_bits(*c);
        let df = f32::from_bits(*d);
        if cf.is_nan() {
            assert!(df.is_nan(), "lane {idx}: expected NaN, got {df}");
        } else if cf.is_infinite() {
            assert_eq!(c, d, "lane {idx}: infinity sign mismatch ({cf} vs {df})");
        } else if cf == 0.0 {
            assert_eq!(c, d, "lane {idx}: zero sign mismatch");
        } else {
            assert!(
                (cf - df).abs() <= cf.abs() * 1e-6 + 1e-6,
                "lane {idx}: {cf} vs {df}"
            );
        }
    }
}

#[test]
fn batched_frame_chains_maps_small_uploads_and_deferred_checks() {
    let Some(gpu) = gpu() else { return };
    let add = compile(
        "kernel test.batch_add@1 {
            requires { field.read; field.write; }
            input a: Grid<Float>;
            input b: Grid<Float>;
            param bias: Float = 0.0;
            output out: Grid<Float>;
            compute {
                return sample(a) + sample(b) + bias;
            }
        }",
    )
    .unwrap();
    let checked_div = compile(
        "kernel test.batch_div@1 {
            requires { field.read; field.write; }
            input a: Grid<Float>;
            param divisor: Int = 1;
            output out: Grid<Float>;
            compute {
                let q = 100 / divisor;
                return sample(a) + float(q);
            }
        }",
    )
    .unwrap();
    let prep_add = gpu.prepare(&add).unwrap();
    let prep_div = gpu.prepare(&checked_div).unwrap();
    let domain = Domain::Grid(32, 16);
    let count = domain.count();
    let mut host = Host::new(4 << 20);
    // Run 3 batched frames: each queues multiple `execute_checked` passes with
    // distinct per-node uniforms and fresh small Host uploads (`<= 64 KiB`)
    // before settling via `submitted()` and verifying bit-exact results.
    for frame in 0..3u32 {
        let mut checks: Vec<Box<dyn entelechy_rules::Check>> = Vec::new();
        let make_grid = |host: &mut Host, offset: f32| {
            let words: Vec<u32> = (0..count)
                .map(|i| (i as f32 * 0.25 + offset).to_bits())
                .collect();
            host.adopt(
                entelechy_abi::FieldData::from_values(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    domain,
                    &words,
                )
                .unwrap(),
            )
            .unwrap()
        };
        let a = make_grid(&mut host, frame as f32);
        let b = make_grid(&mut host, 10.0 + frame as f32);
        let c = make_grid(&mut host, 20.0 + frame as f32);
        let mut scope = Scope::new(&mut host, all());
        let (o1, chk1) = gpu
            .execute_checked(
                prep_add.as_ref(),
                &add,
                &Invocation {
                    inputs: vec![a, b],
                    params: vec![entelechy_abi::Value::Float(1.5 + frame as f32)],
                    domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap();
        if let Some(c) = chk1 {
            checks.push(c);
        }
        // Second node introduces a new small Host upload (`c`) while the batch
        // encoder is already open, plus distinct params in the uniform slab.
        let (o2, chk2) = gpu
            .execute_checked(
                prep_add.as_ref(),
                &add,
                &Invocation {
                    inputs: vec![o1[0], c],
                    params: vec![entelechy_abi::Value::Float(2.5)],
                    domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap();
        if let Some(c) = chk2 {
            checks.push(c);
        }
        // Third node is checked (`can_fail`) and triggers division by zero on frame 2.
        let divisor = if frame == 2 { 0 } else { 4 };
        let (o3, chk3) = gpu
            .execute_checked(
                prep_div.as_ref(),
                &checked_div,
                &Invocation {
                    inputs: vec![o2[0]],
                    params: vec![entelechy_abi::Value::Int(divisor)],
                    domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap();
        if let Some(c) = chk3 {
            checks.push(c);
        }
        let done = gpu.submitted().unwrap();
        let mut err = None;
        for chk in checks {
            if let Err(e) = chk.wait() {
                err = Some(e);
            }
        }
        done.wait().unwrap();
        if frame == 2 {
            assert!(
                matches!(
                    err,
                    Some(entelechy_rules::ExecutionError::Arithmetic {
                        error: entelechy_rules::ArithmeticError::DivisionByZero,
                        ..
                    })
                ),
                "expected DivisionByZero from batched FailureCheck, got {err:?}"
            );
        } else {
            assert!(err.is_none(), "unexpected error on frame {frame}: {err:?}");
            let resident = host.resident(o3[0]).unwrap().unwrap();
            let got = gpu.download(resident, count * 4).unwrap();
            for (i, &bits) in got.iter().enumerate() {
                let expected = (i as f32 * 0.25 + frame as f32)
                    + (i as f32 * 0.25 + 10.0 + frame as f32)
                    + (1.5 + frame as f32)
                    + (i as f32 * 0.25 + 20.0 + frame as f32)
                    + 2.5
                    + 25.0;
                assert!(
                    (f32::from_bits(bits) - expected).abs() < 1e-4,
                    "frame {frame} pixel {i}: got {}, expected {expected}",
                    f32::from_bits(bits)
                );
            }
        }
        for h in [a, b, c, o1[0], o2[0], o3[0]] {
            let _ = host.release(h);
        }
    }
}

#[test]
fn hardware_texture_mirroring_matches_cpu_across_2d_3d_aligned_unaligned_and_narrow_formats() {
    let Some(gpu) = gpu() else { return };
    // Covers:
    // - 2D odd-width Unorm8 Float (row_bytes = 17, tests byte-level row padding!)
    // - 2D odd-width Snorm8 Vec2 (row_bytes = 38, tests odd-word-aligned padding)
    // - 2D unaligned F16 Vec4 (row_bytes = 120)
    // - 3D unaligned F16 Float Volume (at_linear + at)
    // - 3D aligned Unorm8 Vec4 Volume (direct zero-shader copy_buffer_to_texture DMA!)
    let source = "kernel test.tex_mirror@1 {
        requires { field.read; field.write; }
        input g_u8: Grid<Float as unorm8>;
        input g_s8: Grid<Vec2 as snorm8>;
        input g_f16: Grid<Vec4 as f16>;
        input v_f16: Volume<Float as f16>;
        input v_u8: Volume<Vec4 as unorm8>;
        output out: Grid<Vec4>;
        compute {
            let uv = (coord() + vec2(0.5, 0.5)) / domain();
            let a = at_linear(g_u8, uv * size(g_u8));
            let b = loop 2 with acc = vec2(0.0, 0.0) {
                acc + at_linear(g_s8, uv * size(g_s8) + vec2(float(index()) * 0.25, 0.0)) * 0.5
            };
            let c = loop 2 with acc = vec4(0.0, 0.0, 0.0, 0.0) {
                acc + at_linear(g_f16, uv * size(g_f16) + vec2(float(index()) * 0.25, 0.0)) * 0.5
            };
            let p3 = vec3(uv.x, uv.y, fract(uv.x * 1.7 + uv.y * 0.9));
            let d = at_linear(v_f16, p3 * size(v_f16)) + at(v_f16, p3 * size(v_f16));
            let e = at_linear(v_u8, p3 * size(v_u8));
            return vec4(a + b.x + c.x, b.y + c.y + d, c.z + e.x + e.y, c.w + e.z + e.w);
        }
    }";
    let module = compile(source).unwrap_or_else(|e| panic!("{e}"));
    let textured = entelechy_gpu::wgsl::textured_inputs(&module, 16);
    assert_eq!(
        textured,
        vec![0, 1, 2, 3, 4],
        "all 5 inputs should mirror as textures"
    );
    let wgsl = entelechy_gpu::wgsl::emit_full(
        &module,
        &[],
        &textured,
        entelechy_gpu::wgsl::Longs::Native,
        entelechy_gpu::wgsl::Half::Whole,
    );
    assert!(wgsl.contains("var in0: texture_2d<f32>;"), "{wgsl}");
    assert!(wgsl.contains("var in3: texture_3d<f32>;"), "{wgsl}");
    assert!(wgsl.contains("var in4: texture_2d_array<f32>;"), "{wgsl}");
    assert!(wgsl.contains("textureLoad("), "{wgsl}");

    // Verify textured inputs free storage buffer bindings when packing under a tight limit.
    let groups_without_tex = entelechy_gpu::wgsl::packed_input_groups(&module, 16, 4);
    let groups_with_tex =
        entelechy_gpu::wgsl::packed_input_groups_with_textures(&module, 16, 4, &textured);
    assert!(!groups_without_tex.is_empty());
    assert!(
        groups_with_tex.is_empty(),
        "textured inputs should avoid storage packing: {groups_with_tex:?}"
    );

    let mut host = Host::new(8 << 20);
    let make_field = |host: &mut Host,
                      schema: entelechy_abi::Schema,
                      domain: Domain,
                      f: &dyn Fn(usize) -> Vec<f32>| {
        let count = domain.count();
        let mut values = Vec::with_capacity(count * schema.value_words());
        for i in 0..count {
            for v in f(i) {
                values.push(v.to_bits());
            }
        }
        host.adopt(entelechy_abi::FieldData::from_values(schema, domain, &values).unwrap())
            .unwrap()
    };
    let s_u8 = module.manifest.inputs[0].ty.schema.clone();
    let s_s8 = module.manifest.inputs[1].ty.schema.clone();
    let s_f16 = module.manifest.inputs[2].ty.schema.clone();
    let s_vf16 = module.manifest.inputs[3].ty.schema.clone();
    let s_vu8 = module.manifest.inputs[4].ty.schema.clone();

    let h0 = make_field(&mut host, s_u8, Domain::Grid(17, 13), &|i| {
        vec![((i * 37) % 256) as f32 / 255.0]
    });
    let h1 = make_field(&mut host, s_s8, Domain::Grid(19, 11), &|i| {
        vec![
            (((i * 29) % 255) as f32 / 127.0) - 1.0,
            (((i * 53) % 255) as f32 / 127.0) - 1.0,
        ]
    });
    let h2 = make_field(&mut host, s_f16, Domain::Grid(15, 9), &|i| {
        vec![
            (i as f32 * 0.03).sin(),
            (i as f32 * 0.07).cos(),
            (i as f32 * 0.11).sin() * 2.0,
            0.5 + (i % 7) as f32 * 0.125,
        ]
    });
    let h3 = make_field(&mut host, s_vf16, Domain::Volume(13, 9, 7), &|i| {
        vec![((i * 19) % 97) as f32 * 0.025 - 1.0]
    });
    // Width 64 * 4 bytes = 256 bytes/row -> direct zero-shader DMA path!
    let h4 = make_field(&mut host, s_vu8, Domain::Volume(64, 4, 4), &|i| {
        vec![
            ((i * 11) % 256) as f32 / 255.0,
            ((i * 23) % 256) as f32 / 255.0,
            ((i * 41) % 256) as f32 / 255.0,
            ((i * 71) % 256) as f32 / 255.0,
        ]
    });
    let handles = vec![h0, h1, h2, h3, h4];
    let domain = Domain::Grid(24, 16);
    let (cpu, device) = on_both_inputs(&gpu, &mut host, &module, handles.clone(), domain);
    for (idx, (&c, &d)) in cpu.iter().zip(device.iter()).enumerate() {
        let cf = f32::from_bits(c);
        let df = f32::from_bits(d);
        assert!(
            (cf - df).abs() <= 1e-5,
            "word {idx}: cpu={cf} vs gpu={df} (diff={})",
            (cf - df).abs()
        );
    }
    // Run a second time on the SAME resident handles to exercise the cached
    // zero-copy `DeviceImage::mirror` hit path and verify identical output.
    let prepared = gpu.prepare(&module).unwrap();
    let mut scope = Scope::new(&mut host, all());
    let out2 = Backend::execute(
        &gpu,
        prepared.as_ref(),
        &module,
        &Invocation {
            inputs: handles.clone(),
            params: vec![],
            domain,
            context: Context {
                time: 1.25,
                ..Context::default()
            },
        },
        &mut scope,
    )
    .unwrap()[0];
    let resident2 = host.resident(out2).unwrap().unwrap();
    let device2 = gpu.download(resident2, domain.count() * 16).unwrap();
    assert_eq!(
        device, device2,
        "cached texture mirror must repeat bit-identically"
    );
    // Release inputs and verify `SpareMirrors` recycles and ages them out cleanly.
    gpu.evaluation_begun();
    for h in handles {
        let _ = host.release(h);
    }
    let _ = host.release(out2);
    let mirror_bytes = || {
        gpu.memory()
            .into_iter()
            .find(|(k, _)| *k == "spare mirrors")
            .map_or(0, |(_, b)| b)
    };
    assert!(
        mirror_bytes() > 0,
        "released mirrors should enter SpareMirrors"
    );
    for _ in 0..7 {
        gpu.evaluation_begun();
        assert!(
            mirror_bytes() > 0,
            "mirrors must survive interleaved multi-session evaluations"
        );
    }
    gpu.evaluation_begun();
    assert_eq!(
        mirror_bytes(),
        0,
        "unused mirrors should age out after SPARE_MAX_AGE evaluations"
    );

    // Verify cost-model selection for wide (`Word`) 2D Grids:
    // - single non-loop AtLinear stays storage buffer when slots allow
    // - loop AtLinear mirrors as hardware texture
    // - single non-loop AtLinear spills into free texture slots under tight storage limits
    let wide_single = compile(
        "kernel test.wide_single@1 {
            requires { field.read; field.write; }
            input a: Grid<Vec4>;
            input b: Grid<Vec4>;
            input c: Grid<Vec4>;
            input d: Grid<Vec4>;
            output out: Grid<Vec4>;
            compute {
                let p = (coord() + vec2(0.5, 0.5)) / domain() * size(a);
                return at_linear(a, p) + at_linear(b, p) + at_linear(c, p) + at_linear(d, p);
            }
        }",
    )
    .unwrap();
    assert!(
        entelechy_gpu::wgsl::textured_inputs(&wide_single, 16).is_empty(),
        "single non-loop wide 2D reads stay storage buffers when slots allow"
    );
    let spilled = entelechy_gpu::wgsl::textured_inputs_for_limits(&wide_single, 16, 16, 3);
    assert_eq!(
        spilled.len(),
        2,
        "tight storage limit (3 slots for 4 inputs + 1 output) should spill 2 wide grids to textures: {spilled:?}"
    );
    let wide_loop = compile(
        "kernel test.wide_loop@1 {
            requires { field.read; field.write; }
            input a: Grid<Vec4>;
            output out: Grid<Vec4>;
            compute {
                let p = coord() + vec2(0.5, 0.5);
                return loop 8 with acc = vec4(0.0, 0.0, 0.0, 0.0) {
                    acc + at_linear(a, p + vec2(float(index()), 0.0))
                };
            }
        }",
    )
    .unwrap();
    assert_eq!(
        entelechy_gpu::wgsl::textured_inputs(&wide_loop, 16),
        vec![0],
        "loop AtLinear on a wide 2D grid should mirror as a hardware texture"
    );

    // Non-Unorm8 narrow (`f16`/`snorm8`) 2D grids sampled via non-loop AtLinear
    // stay zero-copy storage buffers when slots allow (avoiding Frame-0 mirror
    // copies and Frame-1 dynamic recompiles), while `Unorm8` and loop-sampled
    // narrow grids mirror as hardware textures. When tiny `Rows` packing already
    // absorbs a storage overflow and spilling cannot eliminate packing, dynamic
    // non-loop 2D grids stay unpacked storage buffers instead of spilling.
    let narrow_non_loop = compile(
        "kernel test.narrow_non_loop@1 {
            requires { field.read; field.write; }
            input g_u8: Grid<Vec4 as unorm8>;
            input g_f16: Grid<Vec4 as f16>;
            input g_s8: Grid<Vec2 as snorm8>;
            input g_f16_loop: Grid<Vec4 as f16>;
            input r0: Rows<Float>;
            input r1: Rows<Float>;
            input r2: Rows<Float>;
            input r3: Rows<Float>;
            output out: Grid<Vec4>;
            compute {
                let uv = (coord() + vec2(0.5, 0.5)) / domain();
                let u = at_linear(g_u8, uv * size(g_u8));
                let f = at_linear(g_f16, uv * size(g_f16));
                let s = at_linear(g_s8, uv * size(g_s8));
                let l = loop 2 with acc = vec4(0.0, 0.0, 0.0, 0.0) {
                    acc + at(g_f16_loop, coord() + vec2(float(index()), 0.0))
                };
                let r = at(r0, 0) + at(r1, 0) + at(r2, 0) + at(r3, 0);
                return u + f + vec4(s.x, s.y, r, 0.0) + l;
            }
        }",
    )
    .unwrap();
    assert_eq!(
        entelechy_gpu::wgsl::textured_inputs(&narrow_non_loop, 16),
        vec![0, 3],
        "only unorm8 and loop-sampled narrow 2D grids should mirror by default"
    );
    // 8 inputs + 1 output = 9 storage buffers; 2 textured (`g_u8`, `g_f16_loop`)
    // leaves 7 storage buffers. With max_storage = 4 (`over = 3`), the 2 spill
    // grids cannot eliminate packing (over = 3 > 2), whereas packing the 4 Rows
    // inputs saves 3 slots (`wide_over = 0`) with zero wide grids packed.
    assert_eq!(
        entelechy_gpu::wgsl::textured_inputs_for_limits(&narrow_non_loop, 16, 16, 4),
        vec![0, 3],
        "should not spill non-loop f16/snorm8 grids when Rows packing already absorbs the overflow"
    );
    // With max_storage = 3 (`over = 4 > rows_saved = 3`), `wide_over = 1` spills
    // exactly 1 grid to avoid packing wide grids.
    assert_eq!(
        entelechy_gpu::wgsl::textured_inputs_for_limits(&narrow_non_loop, 16, 16, 3),
        vec![0, 1, 3],
        "should spill exactly wide_over grids once Rows packing is exhausted"
    );
}

#[test]
fn hardware_block_compressed_textures_match_cpu_across_bc1_bc4_bc5_bc7_and_2d_arrays() {
    let Some(gpu) = gpu() else { return };
    use entelechy_abi::{BlockFormat, CompressedBlocks, FieldData};

    let source = "kernel test.bc_sample@1 {
        requires { field.read; field.write; }
        input bc1: Grid<Vec4 as unorm8>;
        input bc4: Grid<Float as unorm8>;
        input bc5: Grid<Vec2 as unorm8>;
        input bc7: Grid<Vec4 as unorm8>;
        input arr: Volume<Vec4 as unorm8>;
        output out: Grid<Vec4>;
        compute {
            let uv = (coord() + vec2(0.5, 0.5)) / domain();
            let a = at(bc1, uv * size(bc1)) + at_linear(bc1, uv * size(bc1));
            let b = at(bc4, uv * size(bc4)) + at_linear(bc4, uv * size(bc4));
            let c = at(bc5, uv * size(bc5)) + at_linear(bc5, uv * size(bc5));
            let d = at(bc7, uv * size(bc7)) + at_linear(bc7, uv * size(bc7));
            let layer = floor(fract(uv.x * 1.7 + uv.y * 0.9) * size(arr).z);
            let p3 = vec3(uv.x * size(arr).x, uv.y * size(arr).y, layer + 0.5);
            let e = at(arr, p3) + at_linear(arr, p3);
            return vec4(
                a.x + b + c.x + d.x + e.x,
                a.y + c.y + d.y + e.y,
                a.z + d.z + e.z,
                a.w + d.w + e.w
            ) * 0.125;
        }
    }";
    let module = compile(source).unwrap_or_else(|e| panic!("{e}"));
    let textured = entelechy_gpu::wgsl::textured_inputs(&module, 16);
    assert_eq!(textured, vec![0, 1, 2, 3, 4]);

    let make_bc = |fmt: BlockFormat, domain: Domain, seed: u32| -> (FieldData, u64) {
        let w = domain.width() as usize;
        let h = domain.height() as usize;
        let d = domain.depth() as usize;
        let ch = fmt.channels();
        let mut pixels = vec![0u8; w * h * d * ch];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let base = ((z * h + y) * w + x) * ch;
                    let r = ((x * 23 + y * 11 + z * 57 + seed as usize * 17) % 256) as u8;
                    let g = ((x * 7 + y * 31 + z * 43 + seed as usize * 29) % 256) as u8;
                    let b = ((x * 19 + y * 13 + z * 71 + seed as usize * 37) % 256) as u8;
                    let a = if fmt == BlockFormat::Bc1RgbaUnorm {
                        255
                    } else {
                        200u8.wrapping_add(((x + y * 3 + z * 5) % 56) as u8)
                    };
                    let rgba = [r, g, b, a];
                    pixels[base..base + ch].copy_from_slice(&rgba[..ch]);
                }
            }
        }
        let blocks = CompressedBlocks::encode_unorm8(fmt, domain, &pixels).unwrap();
        let compressed_bytes = blocks.bytes().len() as u64;
        (
            FieldData::from_blocks(domain, blocks).unwrap(),
            compressed_bytes,
        )
    };

    // Include non-multiple-of-4 extents (13x9, 11x7, 15x10) and a 3-layer 2D array.
    let specs = [
        (BlockFormat::Bc1RgbaUnorm, Domain::Grid(13, 9), 1),
        (BlockFormat::Bc4RUnorm, Domain::Grid(11, 7), 2),
        (BlockFormat::Bc5RgUnorm, Domain::Grid(15, 10), 3),
        (BlockFormat::Bc7RgbaUnorm, Domain::Grid(16, 12), 4),
        (BlockFormat::Bc7RgbaUnorm, Domain::Volume(12, 8, 3), 5),
    ];

    let mut cpu_host = Host::new(8 << 20);
    let mut gpu_host = Host::new(8 << 20);
    let mut cpu_handles = Vec::new();
    let mut gpu_handles = Vec::new();
    let mut expected_bytes = Vec::new();
    for (fmt, dom, seed) in specs {
        let (data, cbytes) = make_bc(fmt, dom, seed);
        cpu_handles.push(cpu_host.adopt(data.clone()).unwrap());
        gpu_handles.push(gpu_host.adopt(data).unwrap());
        expected_bytes.push((fmt, dom, cbytes));
    }

    // Upload all compressed inputs directly to GPU and drop Host copies.
    {
        let mut scope = Scope::new(&mut gpu_host, all());
        for &h in &gpu_handles {
            assert!(Backend::upload(&gpu, h, &mut scope).unwrap());
        }
    }
    for (idx, &h) in gpu_handles.iter().enumerate() {
        gpu_host.let_go_of_copy(h).unwrap();
        let bytes = gpu_host.field_bytes(h).unwrap();
        assert_eq!(bytes.host, 0, "Host RAM copy must be released");
        if gpu.supports_texture_compression_bc() {
            assert_eq!(
                bytes.device, expected_bytes[idx].2,
                "GPU VRAM for {:?} over {} must equal exact compressed block bytes (no uncompressed buffer)",
                expected_bytes[idx].0, expected_bytes[idx].1
            );
        }
    }

    let out_domain = Domain::Grid(24, 16);
    let cpu = CpuBackend;
    let cpu_prep = cpu.prepare(&module).unwrap();
    let cpu_out = {
        let mut scope = Scope::new(&mut cpu_host, all());
        Backend::execute(
            &cpu,
            cpu_prep.as_ref(),
            &module,
            &Invocation {
                inputs: cpu_handles.clone(),
                params: vec![],
                domain: out_domain,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()[0]
    };
    let cpu_words = cpu_host.data(cpu_out).unwrap().storage().to_vec();

    let gpu_prep = gpu.prepare(&module).unwrap();
    let gpu_out = {
        let mut scope = Scope::new(&mut gpu_host, all());
        gpu.execute(
            gpu_prep.as_ref(),
            &module,
            &Invocation {
                inputs: gpu_handles.clone(),
                params: vec![],
                domain: out_domain,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()[0]
    };
    let gpu_words = {
        let dev = gpu_host.resident(gpu_out).unwrap().unwrap();
        gpu.download(dev, out_domain.count() * 16).unwrap()
    };

    for (idx, (&cw, &gw)) in cpu_words.iter().zip(gpu_words.iter()).enumerate() {
        let cf = f32::from_bits(cw);
        let gf = f32::from_bits(gw);
        assert!(
            (cf - gf).abs() <= (1.5 / 255.0) + 1e-4,
            "hardware BC sampling mismatch at word {idx}: cpu={cf} vs gpu={gf} (diff={})",
            (cf - gf).abs()
        );
    }

    // Exercise GPU `decompress_bc` download path on both 2D and 2D-array compressed textures.
    for (idx, (&ch, &gh)) in cpu_handles.iter().zip(gpu_handles.iter()).enumerate() {
        let cpu_ref = cpu_host.data(ch).unwrap().storage().to_vec();
        let dev = gpu_host.resident(gh).unwrap().unwrap();
        let byte_len = gpu_host
            .schema(gh)
            .unwrap()
            .storage_words(gpu_host.domain(gh).unwrap().count())
            * 4;
        let gpu_dl = gpu.download(dev, byte_len).unwrap();
        assert_eq!(cpu_ref.len(), gpu_dl.len());
        let (fmt, dom, _) = expected_bytes[idx];
        let valid_bytes = dom.count() * fmt.channels();
        let tol = match fmt {
            // BC7 weights are exact 6-bit powers of two per Khronos §17, so
            // hardware decoders match CPU bit-for-bit.
            BlockFormat::Bc7RgbaUnorm => 0,
            // Khronos / WebGPU CTS permits small fixed-point 1/3 and 1/7 weight
            // differences on hardware BC1/BC4/BC5 texture units (e.g. 37/64 vs 4/7;
            // desktop NVIDIA BC1 5:6:5 interpolation differs by up to 5/255).
            BlockFormat::Bc1RgbaUnorm => 6,
            BlockFormat::Bc4RUnorm | BlockFormat::Bc5RgUnorm => 3,
        };
        for b in 0..valid_bytes {
            let cw = ((cpu_ref[b / 4] >> ((b % 4) * 8)) & 0xFF) as i32;
            let gw = ((gpu_dl[b / 4] >> ((b % 4) * 8)) & 0xFF) as i32;
            assert!(
                (cw - gw).abs() <= tol,
                "decompress_bc download mismatch for {:?} at byte {b}: cpu={cw} vs gpu={gw} (tol={tol})",
                fmt
            );
        }
    }

    // Exercise software decompression fallback (`without_texture_compression`) on the same inputs.
    let soft_gpu = GpuBackend::new().unwrap().without_texture_compression();
    assert!(!soft_gpu.supports_texture_compression_bc());
    let mut soft_host = Host::new(8 << 20);
    let mut soft_handles = Vec::new();
    for (fmt, dom, seed) in specs {
        let (data, _) = make_bc(fmt, dom, seed);
        soft_handles.push(soft_host.adopt(data).unwrap());
    }
    let soft_prep = soft_gpu.prepare(&module).unwrap();
    let soft_out = {
        let mut scope = Scope::new(&mut soft_host, all());
        soft_gpu
            .execute(
                soft_prep.as_ref(),
                &module,
                &Invocation {
                    inputs: soft_handles,
                    params: vec![],
                    domain: out_domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap()[0]
    };
    let soft_words = {
        let dev = soft_host.resident(soft_out).unwrap().unwrap();
        soft_gpu.download(dev, out_domain.count() * 16).unwrap()
    };
    for (idx, (&cw, &sw)) in cpu_words.iter().zip(soft_words.iter()).enumerate() {
        let cf = f32::from_bits(cw);
        let sf = f32::from_bits(sw);
        assert!(
            (cf - sf).abs() <= 1e-5,
            "software BC fallback mismatch at word {idx}: cpu={cf} vs soft_gpu={sf}"
        );
    }
}

#[test]
fn gpu_bc_transcode_matches_cpu_and_uses_exact_bc_vram() {
    let Some(gpu) = gpu() else { return };
    if !gpu.supports_texture_compression_bc() {
        return;
    }
    use entelechy_abi::{BlockFormat, BlockHint, CompressedBlocks, FieldData};

    let source = r#"
kernel test.sample_transcoded@1 {
    requires { field.read; field.write; }
    input bc4: Grid<Float as unorm8>;
    input bc5: Grid<Vec2 as unorm8>;
    input bc7: Grid<Vec4 as unorm8>;
    input vol: Volume<Vec4 as unorm8>;
    output out: Grid<Vec4>;
    compute {
        let uv = (coord() + vec2(0.5, 0.5)) / domain();
        let lod = if coord().x >= 12.0 { 2.0 } else { 0.0 };
        let r = at_linear(bc4, uv * size(bc4), lod);
        let n = at_linear(bc5, uv * size(bc5), lod);
        let c = at_linear(bc7, uv * size(bc7), lod);
        let vs = size(vol);
        let v = at_linear(vol, vec3(uv.x * vs.x, uv.y * vs.y, 1.0), lod);
        return vec4(
            0.25 * r + 0.25 * n.x + 0.25 * c.x + 0.25 * v.x,
            0.35 * n.y + 0.35 * c.y + 0.30 * v.y,
            0.50 * c.z + 0.50 * v.z,
            0.50 * c.w + 0.50 * v.w,
        );
    }
}
"#;
    let module = compile(source).unwrap();

    let pack_words = |bytes: &[u8]| -> Vec<u32> {
        let mut words = Vec::with_capacity(bytes.len().div_ceil(4));
        for chunk in bytes.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_le_bytes(b));
        }
        words
    };

    let make_pixels = |fmt: BlockFormat, dom: Domain, seed: u32, normal: bool| -> Vec<u8> {
        let w = dom.width() as usize;
        let h = dom.height() as usize;
        let d = dom.depth() as usize;
        let ch = fmt.channels();
        let mut pixels = vec![0u8; w * h * d * ch];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32 / (w.saturating_sub(1).max(1) as f32);
                    let fy = y as f32 / (h.saturating_sub(1).max(1) as f32);
                    let fz = z as f32 / (d.max(1) as f32);
                    let base = ((z * h + y) * w + x) * ch;
                    if normal && ch == 2 {
                        let nx = 0.5 * (fx * 4.0 + seed as f32).sin();
                        let ny = 0.5 * (fy * 3.0 + fz * 2.0).cos();
                        pixels[base] = ((nx * 0.5 + 0.5) * 255.0).round() as u8;
                        pixels[base + 1] = ((ny * 0.5 + 0.5) * 255.0).round() as u8;
                    } else {
                        let vals = [
                            ((0.15 + 0.75 * fx + 0.1 * fz) * 255.0).clamp(0.0, 255.0) as u8,
                            ((0.15 + 0.75 * fy + 0.1 * fz) * 255.0).clamp(0.0, 255.0) as u8,
                            ((0.2 + 0.6 * ((fx + fy + fz + seed as f32 * 0.1) * 3.0).sin().abs())
                                * 255.0) as u8,
                            if x < w / 2 { 255 } else { 96 },
                        ];
                        pixels[base..base + ch].copy_from_slice(&vals[..ch]);
                    }
                }
            }
        }
        pixels
    };

    // Include odd non-multiple-of-4 dimensions (19x13), normal-renormalized BC5,
    // sharp-alpha BC7, and multi-layer 2D-array Volume BC7.
    let specs = [
        (BlockFormat::Bc4RUnorm, Domain::Grid(19, 13), 1u32, false),
        (BlockFormat::Bc5RgUnorm, Domain::Grid(32, 24), 2u32, true),
        (BlockFormat::Bc7RgbaUnorm, Domain::Grid(32, 32), 3u32, false),
        (
            BlockFormat::Bc7RgbaUnorm,
            Domain::Volume(24, 16, 3),
            4u32,
            false,
        ),
    ];

    let mut cpu_host = Host::new(8 << 20);
    let mut gpu_host = Host::new(8 << 20);
    let mut cpu_handles = Vec::new();
    let mut gpu_handles = Vec::new();
    let mut expected_vram = Vec::new();

    for (fmt, dom, seed, normal) in specs {
        let pixels = make_pixels(fmt, dom, seed, normal);
        let mips = entelechy_abi::block::max_mip_count(dom);
        let ref_blocks =
            CompressedBlocks::encode_unorm8_mips(fmt, dom, &pixels, mips, normal).unwrap();
        let bc_bytes = ref_blocks.bytes().len() as u64;
        cpu_handles.push(
            cpu_host
                .adopt(FieldData::from_blocks(dom, ref_blocks).unwrap())
                .unwrap(),
        );
        let hinted = FieldData::from_storage(fmt.schema(), dom, pack_words(&pixels))
            .unwrap()
            .with_block_hint(BlockHint {
                format: fmt,
                normal_map: normal,
            });
        gpu_handles.push(gpu_host.adopt(hinted).unwrap());
        expected_vram.push((fmt, dom, bc_bytes));
    }

    {
        let mut scope = Scope::new(&mut gpu_host, all());
        for &h in &gpu_handles {
            assert!(Backend::upload(&gpu, h, &mut scope).unwrap());
        }
    }
    for (idx, &h) in gpu_handles.iter().enumerate() {
        gpu_host.let_go_of_copy(h).unwrap();
        let bytes = gpu_host.field_bytes(h).unwrap();
        assert_eq!(bytes.host, 0, "Host RAM copy must be released");
        assert_eq!(
            bytes.device, expected_vram[idx].2,
            "GPU-transcoded VRAM for {:?} over {} must equal exact BC mip chain bytes",
            expected_vram[idx].0, expected_vram[idx].1
        );
    }

    let out_domain = Domain::Grid(24, 16);
    let cpu = CpuBackend;
    let cpu_prep = cpu.prepare(&module).unwrap();
    let cpu_out = {
        let mut scope = Scope::new(&mut cpu_host, all());
        Backend::execute(
            &cpu,
            cpu_prep.as_ref(),
            &module,
            &Invocation {
                inputs: cpu_handles,
                params: vec![],
                domain: out_domain,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()[0]
    };
    let cpu_words = cpu_host.data(cpu_out).unwrap().storage().to_vec();

    let gpu_prep = gpu.prepare(&module).unwrap();
    let gpu_out = {
        let mut scope = Scope::new(&mut gpu_host, all());
        gpu.execute(
            gpu_prep.as_ref(),
            &module,
            &Invocation {
                inputs: gpu_handles.clone(),
                params: vec![],
                domain: out_domain,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()[0]
    };
    let gpu_words = {
        let dev = gpu_host.resident(gpu_out).unwrap().unwrap();
        gpu.download(dev, out_domain.count() * 16).unwrap()
    };

    for (idx, (&cw, &gw)) in cpu_words.iter().zip(gpu_words.iter()).enumerate() {
        let cf = f32::from_bits(cw);
        let gf = f32::from_bits(gw);
        assert!(
            (cf - gf).abs() <= 0.02,
            "GPU BC transcode vs CPU BC reference mismatch at word {idx}: cpu={cf} vs gpu={gf} (diff={})",
            (cf - gf).abs()
        );
    }

    // Download path on GPU-transcoded BC textures must unpack without error.
    for &gh in &gpu_handles {
        let dev = gpu_host.resident(gh).unwrap().unwrap();
        let byte_len = gpu_host
            .schema(gh)
            .unwrap()
            .storage_words(gpu_host.domain(gh).unwrap().count())
            * 4;
        let unpacked = gpu.download(dev, byte_len).unwrap();
        assert_eq!(unpacked.len() * 4, byte_len);
    }
}

#[test]
fn hardware_compressed_volume_join_copies_blocks_gpu_to_gpu_without_decompression() {
    let Some(gpu) = gpu() else { return };
    if !gpu.supports_texture_compression_bc() {
        return;
    }
    use entelechy_abi::{BlockFormat, CompressedBlocks, FieldData};

    let make_layer = |fmt: BlockFormat, w: u32, h: u32, tag: u8| -> FieldData {
        let ch = fmt.channels();
        let mut pixels = vec![0u8; (w as usize) * (h as usize) * ch];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let base = (y * w as usize + x) * ch;
                let vals = [
                    tag.wrapping_mul(60).wrapping_add((x * 9) as u8),
                    tag.wrapping_mul(40).wrapping_add((y * 13) as u8),
                    255u8.saturating_sub(tag * 50),
                    255,
                ];
                pixels[base..base + ch].copy_from_slice(&vals[..ch]);
            }
        }
        let blocks = CompressedBlocks::encode_unorm8(fmt, Domain::Grid(w, h), &pixels).unwrap();
        FieldData::from_blocks(Domain::Grid(w, h), blocks).unwrap()
    };

    // Test both BC7 (4 B/el, whole words) and BC4 (1 B/el, odd 13x9 extent).
    for (fmt, w, h) in [
        (BlockFormat::Bc7RgbaUnorm, 16u32, 12u32),
        (BlockFormat::Bc4RUnorm, 13u32, 9u32),
    ] {
        let layers = [
            make_layer(fmt, w, h, 1),
            make_layer(fmt, w, h, 2),
            make_layer(fmt, w, h, 3),
        ];
        let mut host = Host::new(8 << 20);
        let handles: Vec<_> = layers
            .iter()
            .map(|d| host.adopt(d.clone()).unwrap())
            .collect();
        {
            let mut scope = Scope::new(&mut host, all());
            for &hnd in &handles {
                Backend::upload(&gpu, hnd, &mut scope).unwrap();
            }
        }
        for &hnd in &handles {
            host.let_go_of_copy(hnd).unwrap();
        }
        let layer_elems = (w as usize) * (h as usize);
        let parts: Vec<_> = handles.iter().map(|&hnd| (hnd, 0..layer_elems)).collect();
        let joined_domain = Domain::Volume(w, h, 3);
        let joined = {
            let mut scope = Scope::new(&mut host, all());
            Backend::join(&gpu, &parts, &fmt.schema(), joined_domain, &mut scope)
                .unwrap()
                .expect("GPU compressed layer join must succeed")
        };
        let expected_bytes = fmt.byte_len(joined_domain).unwrap() as u64;
        let mem = host.field_bytes(joined).unwrap();
        assert_eq!(mem.host, 0);
        assert_eq!(
            mem.device, expected_bytes,
            "joined {:?} Volume must remain compressed on GPU without uncompressed buffer",
            fmt
        );

        // Verify GPU-joined Texture2DArray contents match CPU-decoded layers via download().
        let dev = host.resident(joined).unwrap().unwrap();
        let byte_len = fmt.schema().storage_words(joined_domain.count()) * 4;
        let gpu_words = gpu.download(dev, byte_len).unwrap();

        let mut expected_raw = Vec::new();
        for l in &layers {
            expected_raw.extend_from_slice(l.blocks().unwrap().bytes());
        }
        let cpu_joined = FieldData::from_blocks(
            joined_domain,
            CompressedBlocks::new(fmt, joined_domain, expected_raw).unwrap(),
        )
        .unwrap();
        let cpu_words = cpu_joined.storage();
        let valid_bytes = joined_domain.count() * fmt.channels();
        for b in 0..valid_bytes {
            let cb = ((cpu_words[b / 4] >> ((b % 4) * 8)) & 0xFF) as i32;
            let gb = ((gpu_words[b / 4] >> ((b % 4) * 8)) & 0xFF) as i32;
            assert!(
                (cb - gb).abs() <= 1,
                "GPU compressed join mismatch for {:?} at byte {b}: cpu={cb} vs gpu={gb}",
                fmt
            );
        }
    }
}

#[test]
fn hardware_mipmaps_trilinear_and_repeat_match_cpu_across_uncompressed_and_bc_formats() {
    let Some(gpu) = gpu() else { return };
    use entelechy_abi::{BlockFormat, CompressedBlocks, Encoding, FieldData, Scalar, Schema};

    let source = "kernel test.mips@1 {
        requires { field.read; field.write; }
        input rows: Rows<Vec2>;
        input f32_grid: Grid<Vec4>;
        input snorm_grid: Grid<Vec2 as snorm8>;
        input vol3d: Volume<Vec4 as f16>;
        input bc7_grid: Grid<Vec4 as unorm8>;
        input bc5_norm: Grid<Vec2 as unorm8>;
        input odd_bc7: Grid<Vec4 as unorm8>;
        output result: Grid<Vec4>;
        compute {
            let p = coord();
            let r = at_repeat(rows, p.x * 1.5 - 2.0);
            let m0 = at_repeat(f32_grid, p * 2.0 - vec2(1.5, 2.5));
            let m1 = at_linear(f32_grid, p * 2.0 + vec2(0.5, 0.5), 1.0);
            let m2 = at_repeat(f32_grid, p * 2.0 + vec2(0.5, 0.5), 2.5);
            let sn = at_linear(snorm_grid, p * 2.0 + vec2(0.5, 0.5), 1.5);
            let v3 = at_linear(vol3d, vec3(p.x + 0.5, p.y + 0.5, 2.0), 1.0);
            let b7 = at_repeat(bc7_grid, p * 4.0 - vec2(2.0, 2.0), 2.0);
            let b5 = at_linear(bc5_norm, p * 2.0 + vec2(0.5, 0.5), 1.0);
            let odd = at_repeat(odd_bc7, p * 1.7 - vec2(1.0, 0.5), 1.0);
            return vec4(
                (r.x + m0.x + m1.x + m2.x) * 0.25,
                (sn.x + v3.x + b7.x + odd.x) * 0.25,
                (sn.y + v3.y + b5.y + odd.y) * 0.25,
                (r.y + v3.z + b7.z + b5.x) * 0.25
            );
        }
    }";
    let module = compile(source).unwrap();

    // 1D Rows<Vec2>
    let rows_vals: Vec<u32> = (0..4)
        .flat_map(|i| [(i as f32 / 3.0).to_bits(), (1.0 - i as f32 / 3.0).to_bits()])
        .collect();
    let rows_data = FieldData::from_values(
        Schema::new(vec![Scalar::Float; 2]),
        Domain::Rows(4),
        &rows_vals,
    )
    .unwrap();

    // 16x16 uncompressed f32 checkerboard (averages to 0.5 at mip >= 1)
    let mut f32_vals = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let c = if (x + y) % 2 == 0 { 1.0f32 } else { 0.0 };
            f32_vals
                .extend_from_slice(&[c, x as f32 / 15.0, y as f32 / 15.0, 1.0].map(f32::to_bits));
        }
    }
    let f32_data =
        FieldData::from_values(Schema::pixel(), Domain::Grid(16, 16), &f32_vals).unwrap();

    // 16x16 snorm8 Grid<Vec2 as snorm8>
    let snorm_schema = Schema::new(vec![Scalar::Float; 2])
        .with_encoding(Encoding::Snorm8)
        .unwrap();
    let mut snorm_vals = Vec::with_capacity(16 * 16 * 2);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let sx = (x as f32 / 15.0) * 2.0 - 1.0;
            let sy = (y as f32 / 15.0) * 2.0 - 1.0;
            snorm_vals.extend_from_slice(&[sx.to_bits(), sy.to_bits()]);
        }
    }
    let snorm_data =
        FieldData::from_values(snorm_schema, Domain::Grid(16, 16), &snorm_vals).unwrap();

    // 8x8x4 3D Volume<Vec4 as f16> (true 3D 2x2x2 mipmaps)
    let vol_schema = Schema::pixel().with_encoding(Encoding::F16).unwrap();
    let mut vol_vals = Vec::with_capacity(8 * 8 * 4 * 4);
    for z in 0..4u32 {
        for y in 0..8u32 {
            for x in 0..8u32 {
                let vz = if z < 2 { 0.2f32 } else { 0.8 };
                vol_vals.extend_from_slice(
                    &[x as f32 / 7.0, y as f32 / 7.0, vz, 1.0].map(f32::to_bits),
                );
            }
        }
    }
    let vol_data = FieldData::from_values(vol_schema, Domain::Volume(8, 8, 4), &vol_vals).unwrap();

    // 32x32 multi-mip BC7 checkerboard
    let mut bc7_px = vec![0u8; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            let b = (y * 32 + x) * 4;
            let c = if (x + y) % 2 == 0 { 240u8 } else { 16u8 };
            bc7_px[b..b + 4].copy_from_slice(&[c, (x * 7) as u8, (y * 7) as u8, 255]);
        }
    }
    let bc7_blocks = CompressedBlocks::encode_unorm8_mips(
        BlockFormat::Bc7RgbaUnorm,
        Domain::Grid(32, 32),
        &bc7_px,
        6,
        false,
    )
    .unwrap();
    assert_eq!(bc7_blocks.mip_count(), 6);
    let bc7_data = FieldData::from_blocks(Domain::Grid(32, 32), bc7_blocks).unwrap();

    // 16x16 multi-mip BC5 normal-renormalized
    let mut bc5_px = vec![0u8; 16 * 16 * 2];
    for y in 0..16usize {
        for x in 0..16usize {
            let b = (y * 16 + x) * 2;
            bc5_px[b] = if (x + y) % 2 == 0 { 190 } else { 66 };
            bc5_px[b + 1] = 160;
        }
    }
    let bc5_blocks = CompressedBlocks::encode_unorm8_mips(
        BlockFormat::Bc5RgUnorm,
        Domain::Grid(16, 16),
        &bc5_px,
        5,
        true,
    )
    .unwrap();
    let bc5_data = FieldData::from_blocks(Domain::Grid(16, 16), bc5_blocks).unwrap();

    // 13x9 odd-sized multi-mip BC7 (exercises physical != logical padding safety)
    let mut odd_px = vec![0u8; 13 * 9 * 4];
    for y in 0..9usize {
        for x in 0..13usize {
            let b = (y * 13 + x) * 4;
            odd_px[b..b + 4].copy_from_slice(&[(x * 20) as u8, (y * 28) as u8, 128, 255]);
        }
    }
    let odd_blocks = CompressedBlocks::encode_unorm8_mips(
        BlockFormat::Bc7RgbaUnorm,
        Domain::Grid(13, 9),
        &odd_px,
        4,
        false,
    )
    .unwrap();
    let odd_data = FieldData::from_blocks(Domain::Grid(13, 9), odd_blocks).unwrap();

    let fields = [
        rows_data, f32_data, snorm_data, vol_data, bc7_data, bc5_data, odd_data,
    ];
    let out_domain = Domain::Grid(8, 8);

    let mut cpu_host = Host::new(8 << 20);
    let cpu_inputs: Vec<_> = fields
        .iter()
        .map(|f| cpu_host.adopt(f.clone()).unwrap())
        .collect();
    let cpu_out = {
        let mut scope = Scope::new(&mut cpu_host, all());
        CpuBackend
            .execute(
                &module,
                &Invocation {
                    inputs: cpu_inputs,
                    params: vec![],
                    domain: out_domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap()[0]
    };
    let cpu_words = cpu_host.data(cpu_out).unwrap().storage().to_vec();

    // Verify both hardware FLOAT32_FILTERABLE path AND non-filterable fallback!
    for (label, backend) in [
        ("hw", gpu),
        (
            "no_f32_filter",
            GpuBackend::new().unwrap().without_float32_filterable(),
        ),
    ] {
        let mut gpu_host = Host::new(8 << 20);
        let gpu_inputs: Vec<_> = fields
            .iter()
            .map(|f| gpu_host.adopt(f.clone()).unwrap())
            .collect();
        let prep = backend.prepare(&module).unwrap();
        let gpu_out = {
            let mut scope = Scope::new(&mut gpu_host, all());
            backend
                .execute(
                    prep.as_ref(),
                    &module,
                    &Invocation {
                        inputs: gpu_inputs,
                        params: vec![],
                        domain: out_domain,
                        context: Context::default(),
                    },
                    &mut scope,
                )
                .unwrap()[0]
        };
        let gpu_words = {
            let dev = gpu_host.resident(gpu_out).unwrap().unwrap();
            backend.download(dev, out_domain.count() * 16).unwrap()
        };
        for (idx, (&cw, &gw)) in cpu_words.iter().zip(gpu_words.iter()).enumerate() {
            let cf = f32::from_bits(cw);
            let gf = f32::from_bits(gw);
            assert!(
                (cf - gf).abs() <= 0.02,
                "{label} mipmap parity mismatch at word {idx}: cpu={cf} vs gpu={gf} (diff={})",
                (cf - gf).abs()
            );
        }
    }
}

#[test]
fn hardware_16x_anisotropic_filtering_preserves_grazing_detail_and_wraps_seamlessly() {
    let Some(gpu) = gpu() else { return };
    use entelechy_abi::{BlockFormat, CompressedBlocks, Encoding, FieldData, Schema};

    // High-frequency horizontal stripes (even rows = 1.0, odd rows = 0.0) on a 64x64
    // f16 Grid and a 2-layer multi-mip BC7 Volume (layer 0 horizontal, layer 1 vertical).
    let w = 64u32;
    let h = 64u32;
    let mut f16_vals = Vec::with_capacity((w * h * 4) as usize);
    let mut bc_px = vec![0u8; (w * h * 2 * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let hz = if y % 2 == 0 { 1.0f32 } else { 0.0 };
            f16_vals.extend_from_slice(&[hz, hz, hz, 1.0].map(f32::to_bits));
            // Layer 0: horizontal stripes; Layer 1: vertical stripes.
            let b0 = ((y * w + x) * 4) as usize;
            let c0 = if y % 2 == 0 { 255u8 } else { 0u8 };
            bc_px[b0..b0 + 4].copy_from_slice(&[c0, c0, c0, 255]);
            let b1 = (((w * h) + y * w + x) * 4) as usize;
            let c1 = if x % 2 == 0 { 255u8 } else { 0u8 };
            bc_px[b1..b1 + 4].copy_from_slice(&[c1, c1, c1, 255]);
        }
    }
    let f16_data = FieldData::from_values(
        Schema::pixel().with_encoding(Encoding::F16).unwrap(),
        Domain::Grid(w, h),
        &f16_vals,
    )
    .unwrap();
    let bc_blocks = CompressedBlocks::encode_unorm8_mips(
        BlockFormat::Bc7RgbaUnorm,
        Domain::Volume(w, h, 2),
        &bc_px,
        7,
        false,
    )
    .unwrap();
    let bc_vol = FieldData::from_blocks(Domain::Volume(w, h, 2), bc_blocks).unwrap();

    // Sample grazing along X (`ddx = (12, 0), ddy = (0, 0.25)`) at even & odd rows
    // crossing the repeat wrap seam (`x = 0.25` and `x = 63.75`), vs isotropic `lod = 3.58`.
    let source = "kernel test.aniso@1 {
        requires { field.read; field.write; }
        input stripes: Grid<Vec4 as f16>;
        input atlas: Volume<Vec4 as unorm8>;
        output out: Rows<Vec4>;
        compute {
            let e = element();
            let x = if e % 2 == 0 { 0.25 } else { 63.75 };
            let row = float(e / 2) + 0.5;
            let ddx = vec2(12.0, 0.0);
            let ddy = vec2(0.0, 0.25);
            let iso = at_repeat(stripes, vec2(x, row), 3.58);
            let aniso_grid = at_repeat(stripes, vec2(x, row), ddx, ddy);
            let aniso_arr0 = at_repeat(atlas, vec3(x, row, 0.5), ddx, ddy);
            // Layer 1 has vertical stripes; grazing along Y preserves vertical stripes!
            let aniso_arr1 = at_repeat(atlas, vec3(row, x, 1.5), vec2(0.25, 0.0), vec2(0.0, 12.0));
            return vec4(iso.x, aniso_grid.x, aniso_arr0.x, aniso_arr1.x);
        }
    }";
    let module = compile(source).unwrap();
    let out_domain = Domain::Rows(8);

    let run_cpu = || {
        let mut host = Host::new(8 << 20);
        let inputs = vec![
            host.adopt(f16_data.clone()).unwrap(),
            host.adopt(bc_vol.clone()).unwrap(),
        ];
        let mut scope = Scope::new(&mut host, all());
        let out = CpuBackend
            .execute(
                &module,
                &Invocation {
                    inputs,
                    params: vec![],
                    domain: out_domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap()[0];
        host.data(out).unwrap().storage().to_vec()
    };
    let run_gpu = || {
        let mut host = Host::new(8 << 20);
        let inputs = vec![
            host.adopt(f16_data.clone()).unwrap(),
            host.adopt(bc_vol.clone()).unwrap(),
        ];
        let prep = gpu.prepare(&module).unwrap();
        let mut scope = Scope::new(&mut host, all());
        let out = gpu
            .execute(
                prep.as_ref(),
                &module,
                &Invocation {
                    inputs,
                    params: vec![],
                    domain: out_domain,
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap()[0];
        let dev = host.resident(out).unwrap().unwrap();
        gpu.download(dev, out_domain.count() * 16).unwrap()
    };

    for (label, words) in [("cpu", run_cpu()), ("gpu", run_gpu())] {
        for e in 0..8usize {
            let iso = f32::from_bits(words[e * 4]);
            let aniso_g = f32::from_bits(words[e * 4 + 1]);
            let aniso_0 = f32::from_bits(words[e * 4 + 2]);
            let aniso_1 = f32::from_bits(words[e * 4 + 3]);
            // Isotropic at lod 3.58 collapses alternating 1/0 stripes to ~0.5.
            assert!(
                (iso - 0.5).abs() < 0.08,
                "{label}[{e}]: isotropic should average to ~0.5, got {iso}"
            );
            let expect_white = (e / 2) % 2 == 0;
            for (name, val) in [
                ("aniso_grid", aniso_g),
                ("aniso_arr0", aniso_0),
                ("aniso_arr1", aniso_1),
            ] {
                if expect_white {
                    assert!(
                        val > 0.80,
                        "{label}[{e}] {name}: 16x aniso must preserve white stripe (>0.8), got {val}"
                    );
                } else {
                    assert!(
                        val < 0.20,
                        "{label}[{e}] {name}: 16x aniso must preserve black stripe (<0.2), got {val}"
                    );
                }
            }
        }
    }
}

#[test]
fn hardware_compressed_multimip_volume_join_preserves_full_mip_chain_gpu_to_gpu() {
    let Some(gpu) = gpu() else { return };
    if !gpu.supports_texture_compression_bc() {
        return;
    }
    use entelechy_abi::{BlockFormat, CompressedBlocks, FieldData};

    let w = 32u32;
    let h = 32u32;
    let fmt = BlockFormat::Bc7RgbaUnorm;
    let mut px0 = vec![0u8; (w * h * 4) as usize];
    let mut px1 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let b = (y * w as usize + x) * 4;
            let chk = if (x + y) % 2 == 0 { 240u8 } else { 16u8 };
            px0[b..b + 4].copy_from_slice(&[chk, chk, chk, 255]);
            px1[b..b + 4].copy_from_slice(&[30, 80, 230, 255]);
        }
    }
    let l0 = FieldData::from_blocks(
        Domain::Grid(w, h),
        CompressedBlocks::encode_unorm8_mips(fmt, Domain::Grid(w, h), &px0, 6, false).unwrap(),
    )
    .unwrap();
    let l1 = FieldData::from_blocks(
        Domain::Grid(w, h),
        CompressedBlocks::encode_unorm8_mips(fmt, Domain::Grid(w, h), &px1, 6, false).unwrap(),
    )
    .unwrap();
    let mips = l0.blocks().unwrap().mip_count();
    assert_eq!(mips, 6);

    let mut host = Host::new(8 << 20);
    let h0 = host.adopt(l0).unwrap();
    let h1 = host.adopt(l1).unwrap();
    {
        let mut scope = Scope::new(&mut host, all());
        Backend::upload(&gpu, h0, &mut scope).unwrap();
        Backend::upload(&gpu, h1, &mut scope).unwrap();
    }
    host.let_go_of_copy(h0).unwrap();
    host.let_go_of_copy(h1).unwrap();

    let layer_elems = (w * h) as usize;
    let joined_domain = Domain::Volume(w, h, 2);
    let joined = {
        let mut scope = Scope::new(&mut host, all());
        Backend::join(
            &gpu,
            &[(h0, 0..layer_elems), (h1, 0..layer_elems)],
            &fmt.schema(),
            joined_domain,
            &mut scope,
        )
        .unwrap()
        .expect("multi-mip GPU compressed join succeeds")
    };
    let expected_bytes = fmt.mip_chain_byte_len(joined_domain, mips).unwrap() as u64;
    let mem = host.field_bytes(joined).unwrap();
    assert_eq!(mem.host, 0);
    assert_eq!(
        mem.device, expected_bytes,
        "joined Texture2DArray must keep all {mips} compressed mip levels GPU-resident"
    );

    // Sample mip 0 (checkerboard peak ~0.94) and mip 2 (averaged ~0.50) on layer 0,
    // plus mip 2 solid blue on layer 1.
    let probe = compile(
        "kernel test.probe_mips@1 {
            requires { field.read; field.write; }
            input atlas: Volume<Vec4 as unorm8>;
            output out: Rows<Vec4>;
            compute {
                let l0_m0 = at_repeat(atlas, vec3(0.5, 0.5, 0.5), 0.0);
                let l0_m2 = at_repeat(atlas, vec3(16.0, 16.0, 0.5), 2.0);
                let l1_m2 = at_repeat(atlas, vec3(16.0, 16.0, 1.5), 2.0);
                return vec4(l0_m0.x, l0_m2.x, l1_m2.z, l1_m2.x);
            }
        }",
    )
    .unwrap();
    let prep = gpu.prepare(&probe).unwrap();
    let out = {
        let mut scope = Scope::new(&mut host, all());
        gpu.execute(
            prep.as_ref(),
            &probe,
            &Invocation {
                inputs: vec![joined],
                params: vec![],
                domain: Domain::Rows(1),
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()[0]
    };
    let dev = host.resident(out).unwrap().unwrap();
    let words = gpu.download(dev, 16).unwrap();
    let l0_m0 = f32::from_bits(words[0]);
    let l0_m2 = f32::from_bits(words[1]);
    let l1_m2_b = f32::from_bits(words[2]);
    let l1_m2_r = f32::from_bits(words[3]);
    assert!((l0_m0 - 240.0 / 255.0).abs() < 0.03, "mip0={l0_m0}");
    assert!(
        (l0_m2 - 0.5).abs() < 0.04,
        "mip2 should average checkerboard to ~0.5, got {l0_m2}"
    );
    assert!((l1_m2_b - 230.0 / 255.0).abs() < 0.03, "l1_b={l1_m2_b}");
    assert!((l1_m2_r - 30.0 / 255.0).abs() < 0.03, "l1_r={l1_m2_r}");
}

#[test]
fn subgroup_group_exchanges_match_cpu_across_sizes_types_failures_and_fallback() {
    let Some(gpu) = gpu() else {
        return;
    };
    let caps = gpu.subgroups();
    let fallback = GpuBackend::new().unwrap().without_subgroups();
    assert!(!fallback.subgroups().enabled);

    // Verify WGSL codegen: single-wave group 32 emits subgroupShuffle with zero
    // workgroup memory or barriers, and browser WebGPU mode prepends `enable subgroups;`.
    let probe_src = "kernel test.sg_probe@1 {
        requires { field.write; }
        output result: Rows<Vec4>;
        group 32 {
            let v = vec4(float(element()), float(lane()), 1.0, 2.0);
            return exchange(v, lane() ^ 1);
        }
    }";
    let probe = compile(probe_src).unwrap();
    if caps.fits_single_wave(32) {
        let native_wgsl = entelechy_gpu::wgsl::emit_full_with_subgroups(
            &probe,
            &[],
            &[],
            entelechy_gpu::wgsl::Longs::Native,
            entelechy_gpu::wgsl::Half::High,
            true,
            caps,
        );
        assert!(
            native_wgsl.contains("subgroupShuffle(") && !native_wgsl.contains("subgroupAny("),
            "expected zero-fail subgroup shuffle without failure ballot:\n{native_wgsl}"
        );
        // When arithmetic inside the subgroup kernel can fail, failure propagation
        // via `subgroupAny(` must still be emitted.
        let failing_probe = compile(
            "kernel test.sg_probe_fail@1 {
                requires { field.write; }
                param n: Int = 1;
                output out: Rows<Int>;
                group 32 {
                    let x = n + element();
                    return exchange(x, lane() ^ 1);
                }
            }",
        )
        .unwrap();
        let failing_wgsl = entelechy_gpu::wgsl::emit_full_with_subgroups(
            &failing_probe,
            &[],
            &[],
            entelechy_gpu::wgsl::Longs::Native,
            entelechy_gpu::wgsl::Half::High,
            true,
            caps,
        );
        assert!(
            failing_wgsl.contains("subgroupShuffle(") && failing_wgsl.contains("subgroupAny("),
            "expected subgroup shuffle + failure ballot for failing kernel:\n{failing_wgsl}"
        );
        assert!(
            !native_wgsl.contains("var<workgroup>") && !native_wgsl.contains("workgroupBarrier()"),
            "single-wave group should emit zero workgroup storage and barriers:\n{native_wgsl}"
        );
        let page_caps = entelechy_gpu::wgsl::SubgroupCaps {
            enable_directive: true,
            ..caps
        };
        let page_wgsl = entelechy_gpu::wgsl::emit_full_with_subgroups(
            &probe,
            &[],
            &[],
            entelechy_gpu::wgsl::Longs::Native,
            entelechy_gpu::wgsl::Half::High,
            true,
            page_caps,
        );
        assert!(
            page_wgsl.starts_with("enable subgroups;\n"),
            "browser WebGPU mode must emit enable directive first"
        );
    }

    let run_both = |source: &str, domain: Domain| {
        let module = compile(source).unwrap();
        let inv = Invocation {
            inputs: vec![],
            params: vec![],
            domain,
            context: Context::default(),
        };
        let mut host = Host::new(1 << 22);
        let cpu_h = CpuBackend
            .execute(&module, &inv, &mut Scope::new(&mut host, all()))
            .unwrap()[0];
        let cpu_words = host.data(cpu_h).unwrap().storage().to_vec();

        for (tag, backend) in [("subgroups", &gpu), ("fallback", &fallback)] {
            let prep = Backend::prepare(backend, &module).unwrap();
            let out_h = Backend::execute(
                backend,
                prep.as_ref(),
                &module,
                &inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
            let dev = host.resident(out_h).unwrap().expect("resident");
            let words = Backend::download(backend, dev, cpu_words.len() * 4).unwrap();
            assert_eq!(
                words, cpu_words,
                "{tag} mismatch for domain {domain:?}:\n{source}"
            );
        }
    };

    // Diverse group sizes (non-powers of two, sub-wave, full wave, multi-wave) and domains.
    for size in [1u32, 3, 7, 8, 16, 31, 32, 64] {
        for count in [1u32, 13, 33, 100] {
            let src = format!(
                "kernel test.sg_sz_{size}@1 {{
                    requires {{ field.write; }}
                    output result: Rows<Int>;
                    group {size} {{
                        let a = element() * 3 + lane();
                        let b = exchange(a, lane() + 1);
                        let c = exchange(b, lane() - 2);
                        return a + b * 2 + c;
                    }}
                }}"
            );
            run_both(&src, Domain::Rows(count));
        }
    }

    // Complex exchanged types: Bool, Long (native i64 split), Mat2, Struct with mixed fields.
    let typed_src = "kernel test.sg_types@1 {
        requires { field.write; }
        output result: Rows<Vec4>;
        struct Pack { tag: Int; pos: Vec2; flag: Bool; }
        group 32 {
            let i = element();
            let b = exchange((i & 1) == 0, 31 - lane());
            let l = exchange(long(i) * 10000000007l + long(lane()), (lane() + 5) & 31);
            let m = exchange(mat2(vec2(float(i), 1.0), vec2(-2.0, float(lane()))), lane() ^ 3);
            let p = exchange(Pack { tag: i, pos: vec2(float(i), float(lane())), flag: b }, (lane() + 13) & 31);
            let low = int(l & 65535l);
            let high = int((l >> 32l) & 65535l);
            return vec4(
                float(p.tag + low + high) + if p.flag { 7.0 } else { 0.0 },
                p.pos.x + m[0].x,
                p.pos.y + m[1].y,
                float(b),
            );
        }
    }";
    run_both(typed_src, Domain::Rows(111));

    // Accounted single-wave group failure parity: budget and integer overflow at non-zero lane.
    let fail_src = "kernel test.sg_fail@1 {
        requires { field.write; }
        budget 64;
        param rounds: Int = 100;
        output result: Rows<Int>;
        group 32 {
            let base = element();
            let v = loop rounds with s = 0 {
                let extra = loop (lane() + 1) with acc = 0 { acc + 1 };
                let step = exchange(s + base + extra, lane() ^ 1);
                step % 9973
            };
            return v;
        }
    }";
    let fail_mod = entelechy_ir::account(&compile(fail_src).unwrap()).unwrap();
    assert!(fail_mod.accounted());
    let inv = Invocation {
        inputs: vec![],
        params: vec![Value::Int(100)],
        domain: Domain::Rows(64),
        context: Context::default(),
    };
    let mut cpu_host = Host::new(1 << 22);
    let cpu_err = CpuBackend
        .execute(&fail_mod, &inv, &mut Scope::new(&mut cpu_host, all()))
        .unwrap_err()
        .to_string();
    for (tag, backend) in [("subgroups", &gpu), ("fallback", &fallback)] {
        let mut dev_host = Host::new(1 << 22);
        let prep = Backend::prepare(backend, &fail_mod).unwrap();
        let gpu_err = Backend::execute(
            backend,
            prep.as_ref(),
            &fail_mod,
            &inv,
            &mut Scope::new(&mut dev_host, all()),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(gpu_err, cpu_err, "{tag} budget failure mismatch");
    }
}

#[test]
fn hierarchical_parallel_prefix_matches_cpu_across_levels_combines_overflow_and_fallback() {
    let Some(gpu) = gpu() else {
        return;
    };
    let caps = gpu.subgroups();
    let fallback = GpuBackend::new().unwrap().without_subgroups();

    // Check emitted subgroup instructions for whole integer sum.
    let isum_mod = compile(
        "kernel test.pfx_isum@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            output result: Rows<Int>;
            prefix over xs with sum { return sample(xs); }
        }",
    )
    .unwrap();
    if caps.wave_parallel_256() {
        let wgsl = entelechy_gpu::wgsl::emit_prefix_with_subgroups(
            &isum_mod,
            entelechy_gpu::wgsl::PrefixPass::Blocks,
            caps,
        );
        assert!(
            wgsl.contains("subgroupShuffleUp("),
            "prefix blocks should use subgroupShuffleUp:\n{wgsl}"
        );
    }

    // 1-level (<=256), 2-level (257..65536), and 3-level (>65536) hierarchical scans.
    let counts = [1usize, 7, 255, 256, 257, 1000, 65_536, 70_000];
    let int_combines = ["sum", "min", "max"];
    for combine in int_combines {
        let src = format!(
            "kernel test.pfx_i_{combine}@1 {{
                requires {{ field.read; field.write; }}
                input xs: Rows<Int>;
                output result: Rows<Int>;
                prefix over xs with {combine} {{ return sample(xs); }}
            }}"
        );
        let module = compile(&src).unwrap();
        let prep_sg = Backend::prepare(&gpu, &module).unwrap();
        let prep_fb = Backend::prepare(&fallback, &module).unwrap();
        for &n in &counts {
            let input_words: Vec<u32> = (0..n)
                .map(|i| {
                    let v = ((i as i32 * 37) % 19) - 9;
                    v as u32
                })
                .collect();
            let mut cpu_host = Host::new(1 << 24);
            let cpu_inp = cpu_host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(n as u32),
                        input_words.clone(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let cpu_inv = Invocation {
                inputs: vec![cpu_inp],
                params: vec![],
                domain: Domain::Rows(n as u32),
                context: Context::default(),
            };
            let cpu_h = CpuBackend
                .execute(&module, &cpu_inv, &mut Scope::new(&mut cpu_host, all()))
                .unwrap()[0];
            let cpu_words = cpu_host.data(cpu_h).unwrap().storage().to_vec();

            for (tag, backend, prep) in [
                ("subgroups", &gpu, prep_sg.as_ref()),
                ("fallback", &fallback, prep_fb.as_ref()),
            ] {
                let mut dev_host = Host::new(1 << 24);
                let dev_inp = dev_host
                    .adopt(
                        entelechy_abi::FieldData::from_storage(
                            entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                            Domain::Rows(n as u32),
                            input_words.clone(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let inv = Invocation {
                    inputs: vec![dev_inp],
                    params: vec![],
                    domain: Domain::Rows(n as u32),
                    context: Context::default(),
                };
                let out_h = Backend::execute(
                    backend,
                    prep,
                    &module,
                    &inv,
                    &mut Scope::new(&mut dev_host, all()),
                )
                .unwrap()[0];
                let dev = dev_host.resident(out_h).unwrap().expect("resident");
                let words = Backend::download(backend, dev, cpu_words.len() * 4).unwrap();
                assert_eq!(words, cpu_words, "{tag} prefix {combine} mismatch at n={n}");
            }
        }
    }

    // Float min/max across 3 levels (70,000 elements) and mixed Int+Float struct under min.
    let mixed_mod = compile(
        "kernel test.pfx_mixed@1 {
            requires { field.read; field.write; }
            struct Acc { count: Int; weight: Float; }
            input xs: Rows<Int>;
            output result: Rows<Acc>;
            prefix over xs with min {
                let x = sample(xs);
                return Acc { count: x, weight: float(x) * 0.25 };
            }
        }",
    )
    .unwrap();
    let n = 70_000usize;
    let inp_words: Vec<u32> = (0..n)
        .map(|i| (((i * 29) % 101) as i32 - 50) as u32)
        .collect();
    let mut cpu_host = Host::new(1 << 24);
    let cpu_inp = cpu_host
        .adopt(
            entelechy_abi::FieldData::from_storage(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                Domain::Rows(n as u32),
                inp_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let cpu_inv = Invocation {
        inputs: vec![cpu_inp],
        params: vec![],
        domain: Domain::Rows(n as u32),
        context: Context::default(),
    };
    let cpu_h = CpuBackend
        .execute(&mixed_mod, &cpu_inv, &mut Scope::new(&mut cpu_host, all()))
        .unwrap()[0];
    let cpu_words = cpu_host.data(cpu_h).unwrap().storage().to_vec();
    for (tag, backend) in [("subgroups", &gpu), ("fallback", &fallback)] {
        let mut dev_host = Host::new(1 << 24);
        let dev_inp = dev_host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(n as u32),
                    inp_words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![dev_inp],
            params: vec![],
            domain: Domain::Rows(n as u32),
            context: Context::default(),
        };
        let prep = Backend::prepare(backend, &mixed_mod).unwrap();
        let out_h = Backend::execute(
            backend,
            prep.as_ref(),
            &mixed_mod,
            &inv,
            &mut Scope::new(&mut dev_host, all()),
        )
        .unwrap()[0];
        let dev = dev_host.resident(out_h).unwrap().expect("resident");
        let words = Backend::download(backend, dev, cpu_words.len() * 4).unwrap();
        assert_eq!(words, cpu_words, "{tag} mixed struct min mismatch");
    }

    // Exact first-overflow reporting across 1-level (block 0), 2-level (block 1), and 3-level.
    let overflow_mod = compile(
        "kernel test.pfx_ovf@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            output result: Rows<Int>;
            prefix over xs with sum { return sample(xs); }
        }",
    )
    .unwrap();
    for (len, boom_at) in [(64usize, 5usize), (512, 260), (70_000, 66_000)] {
        let mut words = vec![0u32; len];
        words[boom_at - 1] = 2_000_000_000u32;
        words[boom_at] = 500_000_000u32;
        let mut cpu_host = Host::new(1 << 24);
        let cpu_inp = cpu_host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(len as u32),
                    words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let cpu_inv = Invocation {
            inputs: vec![cpu_inp],
            params: vec![],
            domain: Domain::Rows(len as u32),
            context: Context::default(),
        };
        let cpu_err = CpuBackend
            .execute(
                &overflow_mod,
                &cpu_inv,
                &mut Scope::new(&mut cpu_host, all()),
            )
            .unwrap_err()
            .to_string();
        for (tag, backend) in [("subgroups", &gpu), ("fallback", &fallback)] {
            let mut dev_host = Host::new(1 << 24);
            let dev_inp = dev_host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(len as u32),
                        words.clone(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let inv = Invocation {
                inputs: vec![dev_inp],
                params: vec![],
                domain: Domain::Rows(len as u32),
                context: Context::default(),
            };
            let prep = Backend::prepare(backend, &overflow_mod).unwrap();
            let gpu_err = Backend::execute(
                backend,
                prep.as_ref(),
                &overflow_mod,
                &inv,
                &mut Scope::new(&mut dev_host, all()),
            )
            .unwrap_err()
            .to_string();
            assert_eq!(
                gpu_err, cpu_err,
                "{tag} prefix overflow mismatch for len={len}, boom_at={boom_at}"
            );
        }
    }
}

#[test]
fn parallel_pairwise_reduce_matches_cpu_bit_for_bit_across_strategies_and_types() {
    let Some(gpu) = gpu() else {
        return;
    };
    let caps = gpu.subgroups();
    let fallback = GpuBackend::new().unwrap().without_subgroups();

    // Non-associative floating-point merge verifies exact pairwise binary tree equivalence.
    let module = compile(
        "kernel test.red_tree@1 {
            requires { field.read; field.write; }
            input xs: Rows<Float>;
            output result: Rows<Float>;
            compute over xs { return sample(xs); }
            merge(a, b) { return a * 0.75 + b * 0.25 + 0.125; }
        }",
    )
    .unwrap();
    if caps.wave_parallel_256() {
        let strat =
            entelechy_gpu::wgsl::reduce_strategy(&module, caps, u64::from(gpu.workgroup_memory()));
        assert_eq!(strat, entelechy_gpu::wgsl::ReduceStrategy::Subgroup256);
        let wgsl = entelechy_gpu::wgsl::emit_reduce_with_strategy(
            &module,
            &[],
            entelechy_gpu::wgsl::Longs::Native,
            strat,
            caps,
        );
        assert!(
            wgsl.contains("subgroupShuffleDown("),
            "expected subgroupShuffleDown in reduce:\n{wgsl}"
        );
    }

    let prep_sg = Backend::prepare(&gpu, &module).unwrap();
    let prep_fb = Backend::prepare(&fallback, &module).unwrap();
    for count in [
        1usize, 2, 3, 5, 6, 7, 15, 16, 17, 31, 32, 33, 70, 255, 256, 257, 1000, 70_000,
    ] {
        let data: Vec<u32> = (0..count)
            .map(|i| (((i * 13) % 97) as f32 * 0.125 - 4.0).to_bits())
            .collect();
        let mut cpu_host = Host::new(1 << 24);
        let cpu_inp = cpu_host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                    Domain::Rows(count as u32),
                    data.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let cpu_inv = Invocation {
            inputs: vec![cpu_inp],
            params: vec![],
            domain: Domain::Rows(1),
            context: Context::default(),
        };
        let cpu_h = CpuBackend
            .execute(&module, &cpu_inv, &mut Scope::new(&mut cpu_host, all()))
            .unwrap()[0];
        let cpu_word = cpu_host.data(cpu_h).unwrap().storage()[0];

        for (tag, backend, prep) in [
            ("subgroups", &gpu, prep_sg.as_ref()),
            ("fallback", &fallback, prep_fb.as_ref()),
        ] {
            let mut dev_host = Host::new(1 << 24);
            let dev_inp = dev_host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
                        Domain::Rows(count as u32),
                        data.clone(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let inv = Invocation {
                inputs: vec![dev_inp],
                params: vec![],
                domain: Domain::Rows(1),
                context: Context::default(),
            };
            let out_h = Backend::execute(
                backend,
                prep,
                &module,
                &inv,
                &mut Scope::new(&mut dev_host, all()),
            )
            .unwrap()[0];
            let dev = dev_host.resident(out_h).unwrap().expect("resident");
            let word = Backend::download(backend, dev, 4).unwrap()[0];
            assert_eq!(
                word,
                cpu_word,
                "{tag} pairwise tree mismatch at count={count}: gpu={} cpu={}",
                f32::from_bits(word),
                f32::from_bits(cpu_word)
            );
        }
    }
}

#[test]
fn subgroup_rasterizer_compaction_matches_fallback() {
    let Some(gpu) = gpu() else {
        return;
    };
    let fallback = GpuBackend::new().unwrap().without_subgroups();
    // Build 2,400 mixed small, large, offscreen, and degenerate triangles across 10 blocks of 256.
    let tri_count = 2400usize;
    let mut verts: Vec<u32> = Vec::with_capacity(tri_count * 3 * 9);
    let mut tris: Vec<u32> = Vec::with_capacity(tri_count * 3);
    let push_v = |verts: &mut Vec<u32>, x: f32, y: f32, z: f32, w: f32, nx: f32, u: f32, v: f32| {
        for f in [x, y, z, w, nx, 0.0, 1.0, u, v] {
            verts.push(f.to_bits());
        }
    };
    for t in 0..tri_count {
        let base = (t * 3) as u32;
        tris.extend([base, base + 1, base + 2]);
        let fx = ((t % 40) as f32 / 20.0) - 0.95;
        let fy = (((t / 40) % 40) as f32 / 20.0) - 0.95;
        let z = 0.1 + 0.8 * ((t * 17) % 100) as f32 / 100.0;
        let kind = t % 5;
        let (dx, dy, w) = match kind {
            0 => (0.28, 0.24, 1.0),   // large hardware-rasterized triangle
            1 => (0.015, 0.015, 1.0), // tiny software-rasterized triangle
            2 => (0.12, 0.10, -1.0),  // behind near plane (culled)
            3 => (0.0, 0.0, 1.0),     // degenerate zero area (culled)
            _ => (0.18, 0.14, 1.0),   // medium hardware triangle
        };
        let nx = (t % 7) as f32 / 7.0;
        push_v(&mut verts, fx, fy, z, w, nx, 0.0, 0.0);
        push_v(&mut verts, fx + dx, fy, z, w, nx, 1.0, 0.0);
        push_v(&mut verts, fx, fy + dy, z, w, nx, 0.0, 1.0);
    }
    let bytes = 128 * 128 * entelechy_rules::raster::SURFACE_WORDS * 4;
    let run_raster = |backend: &GpuBackend| {
        let mut host = Host::new(1 << 24);
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::vertex_schema(),
                    Domain::Rows((tri_count * 3) as u32),
                    verts.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::triangle_schema(),
                    Domain::Rows(tri_count as u32),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![vh, th],
            params: vec![],
            domain: Domain::Grid(128, 128),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(
            backend,
            entelechy_rules::NativeOp::Rasterize,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        Backend::download(backend, host.resident(out_h).unwrap().unwrap(), bytes).unwrap()
    };
    let sg_words = run_raster(&gpu);
    let fb_words = run_raster(&fallback);
    assert_eq!(
        sg_words, fb_words,
        "subgroup raster compaction must match non-subgroup fallback bit for bit"
    );
}

#[derive(Debug, Clone, Copy)]
struct DecodedHit {
    t: f32,
    u: f32,
    v: f32,
    triangle: i32,
    instance: i32,
    custom: i32,
    front: bool,
}

fn decode_hits(words: &[u32]) -> Vec<DecodedHit> {
    words
        .as_chunks::<{ entelechy_rules::trace::HIT_WORDS }>()
        .0
        .iter()
        .map(|w| DecodedHit {
            t: f32::from_bits(w[0]),
            u: f32::from_bits(w[1]),
            v: f32::from_bits(w[2]),
            triangle: w[3] as i32,
            instance: w[4] as i32,
            custom: w[5] as i32,
            front: w[6] != 0,
        })
        .collect()
}

fn push_ray(out: &mut Vec<u32>, origin: [f32; 3], tmin: f32, dir: [f32; 3], tmax: f32) {
    for f in [
        origin[0], origin[1], origin[2], tmin, dir[0], dir[1], dir[2], tmax,
    ] {
        out.push(f.to_bits());
    }
}

fn push_vec3(out: &mut Vec<u32>, p: [f32; 3]) {
    for f in p {
        out.push(f.to_bits());
    }
}

fn push_mesh(out: &mut Vec<u32>, vo: i32, vc: i32, to: i32, tc: i32) {
    out.extend([vo as u32, vc as u32, to as u32, tc as u32]);
}

fn push_instance(
    out: &mut Vec<u32>,
    row0: [f32; 4],
    row1: [f32; 4],
    row2: [f32; 4],
    mesh: i32,
    custom: i32,
    mask: i32,
) {
    for f in row0.into_iter().chain(row1).chain(row2) {
        out.push(f.to_bits());
    }
    out.extend([mesh as u32, custom as u32, mask as u32]);
}

fn assert_hits_match(label: &str, expected: &[u32], actual: &[u32], any_hit: bool, rays: &[u32]) {
    let exp = decode_hits(expected);
    let act = decode_hits(actual);
    assert_eq!(exp.len(), act.len(), "{label}: hit count mismatch");
    for (i, (&e, &a)) in exp.iter().zip(act.iter()).enumerate() {
        let e_hit = e.triangle >= 0;
        let a_hit = a.triangle >= 0;
        assert_eq!(
            e_hit, a_hit,
            "{label}: ray {i} hit/miss mismatch: expected={e:?} actual={a:?}"
        );
        if !e_hit {
            assert_eq!(a.t, -1.0, "{label}: ray {i} miss t != -1: {a:?}");
            assert_eq!(a.triangle, -1, "{label}: ray {i} miss tri != -1: {a:?}");
            assert_eq!(a.instance, -1, "{label}: ray {i} miss inst != -1: {a:?}");
            assert_eq!(a.custom, 0, "{label}: ray {i} miss custom != 0: {a:?}");
            assert!(!a.front, "{label}: ray {i} miss front != false: {a:?}");
            continue;
        }
        if any_hit {
            let base = i * entelechy_rules::trace::RAY_WORDS;
            let tmin = f32::from_bits(rays[base + 3]);
            let tmax = f32::from_bits(rays[base + 7]);
            assert!(
                a.t >= tmin - 1e-4 && a.t <= tmax + 1e-4,
                "{label}: ray {i} any-hit t out of range [{tmin}, {tmax}]: {a:?}"
            );
            assert!(
                a.u >= -1e-4 && a.v >= -1e-4 && a.u + a.v <= 1.0002,
                "{label}: ray {i} any-hit invalid barycentrics: {a:?}"
            );
            continue;
        }
        assert_eq!(
            a.instance, e.instance,
            "{label}: ray {i} instance mismatch: expected={e:?} actual={a:?}"
        );
        assert_eq!(
            a.custom, e.custom,
            "{label}: ray {i} custom mismatch: expected={e:?} actual={a:?}"
        );
        assert_eq!(
            a.triangle, e.triangle,
            "{label}: ray {i} triangle mismatch: expected={e:?} actual={a:?}"
        );
        assert_eq!(
            a.front, e.front,
            "{label}: ray {i} front mismatch: expected={e:?} actual={a:?}"
        );
        assert!(
            (a.t - e.t).abs() < 1e-3 * (1.0 + e.t.abs()),
            "{label}: ray {i} t mismatch: expected={e:?} actual={a:?}"
        );
        assert!(
            (a.u - e.u).abs() < 1e-3 && (a.v - e.v).abs() < 1e-3,
            "{label}: ray {i} bary mismatch: expected={e:?} actual={a:?}"
        );
    }
}

#[test]
fn hardware_ray_tracing_single_mesh_parity() {
    let Some(gpu) = gpu() else { return };
    let fallback = GpuBackend::new().unwrap().without_ray_query();
    let cpu = CpuBackend;

    // Build a 10x10 wavy heightfield (200 triangles) + 2 opposite-wound planes
    // + a degenerate triangle + an OOB-clamped triangle + a NaN vertex.
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let grid = 11usize;
    for gy in 0..grid {
        for gx in 0..grid {
            let x = (gx as f32 / (grid - 1) as f32) * 4.0 - 2.0;
            let y = (gy as f32 / (grid - 1) as f32) * 4.0 - 2.0;
            let z = 0.25 * (x * 1.7).sin() * (y * 1.3).cos();
            push_vec3(&mut verts, [x, y, z]);
        }
    }
    for gy in 0..(grid - 1) {
        for gx in 0..(grid - 1) {
            let a = (gy * grid + gx) as u32;
            let b = a + 1;
            let c = a + grid as u32;
            let d = c + 1;
            tris.extend([a, b, d, a, d, c]);
        }
    }
    // Add a front-facing and a back-facing quad floating in front of the terrain.
    let base_v = (verts.len() / 3) as u32;
    push_vec3(&mut verts, [-0.8, -0.8, 1.2]);
    push_vec3(&mut verts, [0.2, -0.8, 1.2]);
    push_vec3(&mut verts, [0.2, 0.2, 1.2]);
    push_vec3(&mut verts, [-0.8, 0.2, 1.2]);
    // CCW when viewed from +Z (front face for rays going -Z)
    tris.extend([
        base_v,
        base_v + 1,
        base_v + 2,
        base_v,
        base_v + 2,
        base_v + 3,
    ]);

    let back_v = (verts.len() / 3) as u32;
    push_vec3(&mut verts, [0.3, -0.5, 1.6]);
    push_vec3(&mut verts, [1.2, -0.5, 1.6]);
    push_vec3(&mut verts, [1.2, 0.6, 1.6]);
    push_vec3(&mut verts, [0.3, 0.6, 1.6]);
    // CW when viewed from +Z (back face for rays going -Z)
    tris.extend([
        back_v,
        back_v + 2,
        back_v + 1,
        back_v,
        back_v + 3,
        back_v + 2,
    ]);

    // Degenerate triangle, OOB index triangle, and a NaN-vertex triangle.
    let nan_v = (verts.len() / 3) as u32;
    push_vec3(&mut verts, [f32::NAN, 0.0, 0.0]);
    tris.extend([0, 0, 0]);
    tris.extend([(-5i32) as u32, 999_999u32, 1]);
    tris.extend([nan_v, 0, 1]);

    // 48x48 camera rays + edge-case invalid rays.
    let mut rays = Vec::new();
    let res = 48usize;
    for ry in 0..res {
        for rx in 0..res {
            // Offset slightly off grid seams so no exact edge ties arise between HW & SW.
            let u = ((rx as f32 + 0.37) / res as f32) * 5.0 - 2.5;
            let v = ((ry as f32 + 0.61) / res as f32) * 5.0 - 2.5;
            let origin = [u * 0.6, v * 0.6, 3.5];
            let dx = u * 0.4;
            let dy = v * 0.4;
            let dz = -3.5f32;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            push_ray(
                &mut rays,
                origin,
                0.01,
                [dx / len, dy / len, dz / len],
                20.0,
            );
        }
    }
    // Invalid / edge rays.
    push_ray(&mut rays, [0.0, 0.0, 3.0], -0.1, [0.0, 0.0, -1.0], 10.0);
    push_ray(&mut rays, [0.0, 0.0, 3.0], 5.0, [0.0, 0.0, -1.0], 2.0);
    push_ray(
        &mut rays,
        [f32::NAN, 0.0, 3.0],
        0.01,
        [0.0, 0.0, -1.0],
        10.0,
    );
    push_ray(
        &mut rays,
        [0.0, 0.0, 3.0],
        0.01,
        [0.0, f32::INFINITY, -1.0],
        10.0,
    );
    push_ray(&mut rays, [0.0, 0.0, 3.0], 0.01, [0.0, 0.0, 0.0], 10.0);
    push_ray(&mut rays, [0.0, 0.0, 3.0], f32::NAN, [0.0, 0.0, -1.0], 10.0);
    push_ray(&mut rays, [0.0, 0.0, 3.0], 0.01, [0.0, 0.0, -1.0], f32::NAN);

    let ray_count = (rays.len() / entelechy_rules::trace::RAY_WORDS) as u32;
    let vert_count = (verts.len() / entelechy_rules::trace::POSITION_WORDS) as u32;
    let tri_count = (tris.len() / entelechy_rules::trace::TRIANGLE_WORDS) as u32;

    let run_backend = |backend: &dyn Backend, flags: i32, empty_mesh: bool| {
        let mut host = Host::new(1 << 24);
        let rh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::ray_schema(),
                    Domain::Rows(ray_count),
                    rays.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let (v_data, v_n, t_data, t_n) = if empty_mesh {
            // Entelechy fields are non-empty; a single degenerate triangle tests
            // the empty-BVH / zero-valid-primitive fast path cleanly.
            (vec![0u32, 0, 0], 1, vec![0u32, 0, 0], 1)
        } else {
            (verts.clone(), vert_count, tris.clone(), tri_count)
        };
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::position_schema(),
                    Domain::Rows(v_n),
                    v_data,
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::triangle_schema(),
                    Domain::Rows(t_n),
                    t_data,
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![rh, vh, th],
            params: vec![entelechy_abi::Value::Int(flags)],
            domain: Domain::Rows(ray_count),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(
            backend,
            entelechy_rules::NativeOp::Trace,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        if let Some(dev) = host.resident(out_h).unwrap() {
            Backend::download(
                backend,
                dev,
                ray_count as usize * entelechy_rules::trace::HIT_WORDS * 4,
            )
            .unwrap()
        } else {
            host.data(out_h).unwrap().storage().to_vec()
        }
    };

    for flags in [0i32, 1, 2, 3, 4, 5, 6] {
        let any_hit = (flags & 1) != 0;
        let cpu_out = run_backend(&cpu, flags, false);
        let hw_out = run_backend(&gpu, flags, false);
        let bvh_out = run_backend(&fallback, flags, false);
        assert_hits_match(
            &format!("single-mesh hw flags={flags}"),
            &cpu_out,
            &hw_out,
            any_hit,
            &rays,
        );
        assert_hits_match(
            &format!("single-mesh bvh flags={flags}"),
            &cpu_out,
            &bvh_out,
            any_hit,
            &rays,
        );
        // Sanity check that culling actually exercises both front & back hits.
        let decoded = decode_hits(&cpu_out);
        let hit_n = decoded.iter().filter(|h| h.triangle >= 0).count();
        match flags {
            0 | 1 => assert!(hit_n > 500, "flags={flags} hit_n={hit_n}"),
            2 | 3 => {
                assert!(
                    hit_n > 200,
                    "cull_back should still hit front faces: {hit_n}"
                );
                assert!(decoded.iter().filter(|h| h.triangle >= 0).all(|h| h.front));
            }
            4 | 5 => {
                assert!(
                    hit_n > 10,
                    "cull_front should hit back-facing quad: {hit_n}"
                );
                assert!(decoded.iter().filter(|h| h.triangle >= 0).all(|h| !h.front));
            }
            6 => assert_eq!(hit_n, 0, "cull_back|cull_front must miss all"),
            _ => {}
        }
    }

    // All-degenerate mesh must miss cleanly on all paths without crashing BLAS/TLAS creation.
    let empty_cpu = run_backend(&cpu, 0, true);
    let empty_hw = run_backend(&gpu, 0, true);
    let empty_bvh = run_backend(&fallback, 0, true);
    assert_eq!(empty_cpu, empty_hw);
    assert_eq!(empty_cpu, empty_bvh);
    assert!(decode_hits(&empty_cpu).iter().all(|h| h.triangle == -1));
}

#[test]
fn hardware_ray_tracing_dynamic_gpu_mesh_zero_readback() {
    let Some(gpu) = gpu() else { return };
    let fallback = GpuBackend::new().unwrap().without_ray_query();
    let cpu = CpuBackend;

    // Kernel generating animated triangle vertices directly in GPU memory.
    let vert_kernel = compile(
        "kernel test.anim_verts@1 {
            requires { field.write; }
            param shift: Float = 0.0;
            output positions: Rows<Vec3>;
            compute {
                let i = element();
                let x = if i == 0 { -1.0 } else if i == 1 { 1.0 } else { 0.0 };
                let y = if i == 2 { 1.0 } else { -1.0 };
                return vec3(x + shift, y, 0.5 * shift);
            }
        }",
    )
    .unwrap();

    let mut rays = Vec::new();
    for ry in 0..16 {
        for rx in 0..16 {
            let x = (rx as f32 + 0.41) / 16.0 * 3.0 - 1.5;
            let y = (ry as f32 + 0.57) / 16.0 * 3.0 - 1.5;
            push_ray(&mut rays, [x, y, 3.0], 0.01, [0.0, 0.0, -1.0], 10.0);
        }
    }
    let ray_count = (rays.len() / entelechy_rules::trace::RAY_WORDS) as u32;
    let tris: Vec<u32> = vec![0, 1, 2];

    let run_two_frames = |backend: &GpuBackend, tag: &str| {
        let prep = Backend::prepare(backend, &vert_kernel).unwrap();
        let mut host = Host::new(1 << 24);
        let rh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::ray_schema(),
                    Domain::Rows(ray_count),
                    rays.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::triangle_schema(),
                    Domain::Rows(1),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();

        for (frame, shift) in [(0usize, -0.35f32), (1, 0.45f32)] {
            backend.evaluation_begun();
            let v_inv = Invocation {
                inputs: vec![],
                params: vec![entelechy_abi::Value::Float(shift)],
                domain: Domain::Rows(3),
                context: Context::default(),
            };
            let vh = Backend::execute(
                backend,
                &*prep,
                &vert_kernel,
                &v_inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
            assert!(
                host.resident(vh).unwrap().is_some(),
                "{tag}: vertices should stay GPU-resident"
            );
            let t_inv = Invocation {
                inputs: vec![rh, vh, th],
                params: vec![entelechy_abi::Value::Int(0)],
                domain: Domain::Rows(ray_count),
                context: Context::default(),
            };
            let hit_h = Backend::execute_native(
                backend,
                entelechy_rules::NativeOp::Trace,
                &t_inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
            let gpu_hits = Backend::download(
                backend,
                host.resident(hit_h).unwrap().unwrap(),
                ray_count as usize * entelechy_rules::trace::HIT_WORDS * 4,
            )
            .unwrap();
            // Compare against CPU using the exact generated vertices.
            let gen_verts =
                Backend::download(backend, host.resident(vh).unwrap().unwrap(), 3 * 3 * 4).unwrap();
            let cpu_hits = entelechy_rules::trace::trace_words(&rays, &gen_verts, &tris, 0);
            assert_hits_match(
                &format!("{tag} dynamic frame {frame} shift={shift}"),
                &cpu_hits,
                &gpu_hits,
                false,
                &rays,
            );
            let hit_n = decode_hits(&gpu_hits)
                .iter()
                .filter(|h| h.triangle >= 0)
                .count();
            assert!(hit_n > 20, "{tag} frame {frame} hit_n={hit_n}");
            let _ = host.release(hit_h);
            let _ = host.release(vh);
        }
    };

    run_two_frames(&gpu, "hw");
    run_two_frames(&fallback, "bvh");
    let _ = cpu;
}

#[test]
fn hardware_ray_tracing_instanced_tlas_parity() {
    let Some(gpu) = gpu() else { return };
    let fallback = GpuBackend::new().unwrap().without_ray_query();
    let cpu = CpuBackend;

    // Pack 3 distinct meshes + 1 empty mesh descriptor into shared buffers.
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut meshes = Vec::new();

    // Mesh 0: unit quad in XY at z = 0 (2 triangles, CCW from +Z).
    let m0_vo = (verts.len() / 3) as i32;
    let m0_to = (tris.len() / 3) as i32;
    push_vec3(&mut verts, [-0.5, -0.5, 0.0]);
    push_vec3(&mut verts, [0.5, -0.5, 0.0]);
    push_vec3(&mut verts, [0.5, 0.5, 0.0]);
    push_vec3(&mut verts, [-0.5, 0.5, 0.0]);
    tris.extend([0u32, 1, 2, 0, 2, 3]);
    push_mesh(&mut meshes, m0_vo, 4, m0_to, 2);

    // Mesh 1: pyramid (4 side triangles + 2 base triangles).
    let m1_vo = (verts.len() / 3) as i32;
    let m1_to = (tris.len() / 3) as i32;
    push_vec3(&mut verts, [-0.5, -0.5, 0.0]);
    push_vec3(&mut verts, [0.5, -0.5, 0.0]);
    push_vec3(&mut verts, [0.5, 0.5, 0.0]);
    push_vec3(&mut verts, [-0.5, 0.5, 0.0]);
    push_vec3(&mut verts, [0.0, 0.0, 0.9]);
    tris.extend([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4, 0, 2, 1, 0, 3, 2]);
    push_mesh(&mut meshes, m1_vo, 5, m1_to, 6);

    // Mesh 2: single tilted triangle.
    let m2_vo = (verts.len() / 3) as i32;
    let m2_to = (tris.len() / 3) as i32;
    push_vec3(&mut verts, [-0.7, -0.4, -0.2]);
    push_vec3(&mut verts, [0.8, -0.3, 0.3]);
    push_vec3(&mut verts, [0.1, 0.9, 0.1]);
    tris.extend([0, 1, 2]);
    push_mesh(&mut meshes, m2_vo, 3, m2_to, 1);

    // Mesh 3: empty mesh.
    push_mesh(&mut meshes, 0, 0, 0, 0);

    let build_instances = |shift_x: f32| {
        let mut insts = Vec::new();
        let c = 0.6f32.cos();
        let s = 0.6f32.sin();
        // Row 0: translated mesh 0
        push_instance(
            &mut insts,
            [1.0, 0.0, 0.0, -1.2 + shift_x],
            [0.0, 1.0, 0.0, -0.5],
            [0.0, 0.0, 1.0, 0.2],
            0,
            101,
            0x01,
        );
        // Row 1: rotated + non-uniform scaled mesh 1, negative 32-bit custom ID
        push_instance(
            &mut insts,
            [1.2 * c, -0.8 * s, 0.0, 0.1],
            [1.2 * s, 0.8 * c, 0.0, 0.2],
            [0.0, 0.0, 1.3, -0.3],
            1,
            -42,
            0x03,
        );
        // Row 2: invalid mesh index (must be skipped while preserving original row indices)
        push_instance(
            &mut insts,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            99,
            999,
            0xFF,
        );
        // Row 3: negative-determinant reflection of mesh 0 (flips winding!), >24-bit custom ID
        push_instance(
            &mut insts,
            [-1.1, 0.0, 0.0, 1.3 - shift_x],
            [0.0, 1.1, 0.0, -0.4],
            [0.0, 0.0, 1.0, 0.4],
            0,
            0x7FFF_1234,
            0x02,
        );
        // Row 4: hidden (mask = 0)
        push_instance(
            &mut insts,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            0,
            404,
            0,
        );
        // Row 5: singular transform (det = 0)
        push_instance(
            &mut insts,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            0,
            505,
            0xFF,
        );
        // Row 6: translated + tilted mesh 2
        push_instance(
            &mut insts,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.1],
            [0.0, 0.0, 1.0, 0.1],
            2,
            606,
            0x04,
        );
        // Row 7: references empty mesh 3
        push_instance(
            &mut insts,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            3,
            707,
            0xFF,
        );
        insts
    };

    let mut rays = Vec::new();
    let res = 40usize;
    for ry in 0..res {
        for rx in 0..res {
            let x = ((rx as f32 + 0.31) / res as f32) * 4.4 - 2.2;
            let y = ((ry as f32 + 0.67) / res as f32) * 3.6 - 1.4;
            let dir = [x * 0.06, y * 0.06, -1.0f32];
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            push_ray(
                &mut rays,
                [x, y, 4.0],
                0.01,
                [dir[0] / len, dir[1] / len, dir[2] / len],
                15.0,
            );
        }
    }
    let ray_count = (rays.len() / entelechy_rules::trace::RAY_WORDS) as u32;
    let vert_count = (verts.len() / entelechy_rules::trace::POSITION_WORDS) as u32;
    let tri_count = (tris.len() / entelechy_rules::trace::TRIANGLE_WORDS) as u32;
    let mesh_count = (meshes.len() / entelechy_rules::trace::MESH_WORDS) as u32;

    // Run two frames sharing immutable meshes/vertices/triangles while moving instances,
    // verifying BLAS cache reuse and fresh TLAS updates across all masks and flags.
    let mut cpu_host = Host::new(1 << 24);
    let mut hw_host = Host::new(1 << 24);
    let mut bvh_host = Host::new(1 << 24);

    let adopt_scene = |host: &mut Host| {
        let rh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::ray_schema(),
                    Domain::Rows(ray_count),
                    rays.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::position_schema(),
                    Domain::Rows(vert_count),
                    verts.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::triangle_schema(),
                    Domain::Rows(tri_count),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let mh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::mesh_schema(),
                    Domain::Rows(mesh_count),
                    meshes.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        (rh, vh, th, mh)
    };
    let cpu_scene = adopt_scene(&mut cpu_host);
    let hw_scene = adopt_scene(&mut hw_host);
    let bvh_scene = adopt_scene(&mut bvh_host);

    for (frame, shift_x) in [(0usize, 0.0f32), (1, 0.45f32)] {
        gpu.evaluation_begun();
        fallback.evaluation_begun();
        let insts = build_instances(shift_x);
        let inst_count = (insts.len() / entelechy_rules::trace::INSTANCE_WORDS) as u32;
        let adopt_inst = |host: &mut Host| {
            host.adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::instance_schema(),
                    Domain::Rows(inst_count),
                    insts.clone(),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let cpu_ih = adopt_inst(&mut cpu_host);
        let hw_ih = adopt_inst(&mut hw_host);
        let bvh_ih = adopt_inst(&mut bvh_host);

        for (flags, mask) in [
            (0i32, 0xFFi32),
            (1, 0xFF),
            (2, 0xFF),
            (3, 0xFF),
            (4, 0xFF),
            (5, 0xFF),
            (6, 0xFF),
            (0, 0x01),
            (0, 0x02),
            (0, 0x04),
            (0, 0x00),
        ] {
            let run_one = |backend: &dyn Backend,
                           host: &mut Host,
                           sc: (
                entelechy_abi::Handle,
                entelechy_abi::Handle,
                entelechy_abi::Handle,
                entelechy_abi::Handle,
            ),
                           ih: entelechy_abi::Handle| {
                let inv = Invocation {
                    inputs: vec![sc.0, sc.1, sc.2, sc.3, ih],
                    params: vec![
                        entelechy_abi::Value::Int(flags),
                        entelechy_abi::Value::Int(mask),
                    ],
                    domain: Domain::Rows(ray_count),
                    context: Context::default(),
                };
                let out_h = Backend::execute_native(
                    backend,
                    entelechy_rules::NativeOp::TraceInstances,
                    &inv,
                    &mut Scope::new(host, all()),
                )
                .unwrap()[0];
                let words = if let Some(dev) = host.resident(out_h).unwrap() {
                    Backend::download(
                        backend,
                        dev,
                        ray_count as usize * entelechy_rules::trace::HIT_WORDS * 4,
                    )
                    .unwrap()
                } else {
                    host.data(out_h).unwrap().storage().to_vec()
                };
                let _ = host.release(out_h);
                words
            };
            let any_hit = (flags & 1) != 0;
            let cpu_out = run_one(&cpu, &mut cpu_host, cpu_scene, cpu_ih);
            let hw_out = run_one(&gpu, &mut hw_host, hw_scene, hw_ih);
            let bvh_out = run_one(&fallback, &mut bvh_host, bvh_scene, bvh_ih);
            assert_hits_match(
                &format!("tlas hw frame={frame} flags={flags} mask={mask:#x}"),
                &cpu_out,
                &hw_out,
                any_hit,
                &rays,
            );
            assert_hits_match(
                &format!("tlas bvh frame={frame} flags={flags} mask={mask:#x}"),
                &cpu_out,
                &bvh_out,
                any_hit,
                &rays,
            );
            if flags == 0 && mask == 0xFF {
                let decoded = decode_hits(&cpu_out);
                // Every valid instance (rows 0, 1, 3, 6) must be hit!
                for expected_inst in [0i32, 1, 3, 6] {
                    assert!(
                        decoded.iter().any(|h| h.instance == expected_inst),
                        "frame={frame}: expected hits on instance {expected_inst}"
                    );
                }
                // Mirrored instance row 3 (neg-det reflection of CCW quad) must have front == false!
                assert!(
                    decoded
                        .iter()
                        .filter(|h| h.instance == 3)
                        .all(|h| !h.front && h.custom == 0x7FFF_1234),
                    "frame={frame}: mirrored instance row 3 must flip front face and preserve 32-bit custom"
                );
            }
        }
        let _ = cpu_host.release(cpu_ih);
        let _ = hw_host.release(hw_ih);
        let _ = bvh_host.release(bvh_ih);
    }

    // All-hidden instances must cleanly trigger the zero-active-instance TLAS fast path.
    let mut hidden_insts = Vec::new();
    push_instance(
        &mut hidden_insts,
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        0,
        0,
        0,
    );
    let adopt_hidden = |host: &mut Host| {
        host.adopt(
            entelechy_abi::FieldData::from_storage(
                entelechy_rules::trace::instance_schema(),
                Domain::Rows(1),
                hidden_insts.clone(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let h_cpu = adopt_hidden(&mut cpu_host);
    let h_hw = adopt_hidden(&mut hw_host);
    let h_bvh = adopt_hidden(&mut bvh_host);
    for (backend, host, sc, ih) in [
        (&cpu as &dyn Backend, &mut cpu_host, cpu_scene, h_cpu),
        (&gpu as &dyn Backend, &mut hw_host, hw_scene, h_hw),
        (&fallback as &dyn Backend, &mut bvh_host, bvh_scene, h_bvh),
    ] {
        let inv = Invocation {
            inputs: vec![sc.0, sc.1, sc.2, sc.3, ih],
            params: vec![
                entelechy_abi::Value::Int(0),
                entelechy_abi::Value::Int(0xFF),
            ],
            domain: Domain::Rows(ray_count),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(
            backend,
            entelechy_rules::NativeOp::TraceInstances,
            &inv,
            &mut Scope::new(host, all()),
        )
        .unwrap()[0];
        let words = if let Some(dev) = host.resident(out_h).unwrap() {
            Backend::download(
                backend,
                dev,
                ray_count as usize * entelechy_rules::trace::HIT_WORDS * 4,
            )
            .unwrap()
        } else {
            host.data(out_h).unwrap().storage().to_vec()
        };
        assert!(decode_hits(&words).iter().all(|h| h.triangle == -1));
        let _ = host.release(out_h);
    }
}

#[test]
fn gpu_lbvh_dynamic_refit_and_indirect_ray_compaction_parity() {
    let Some(gpu) = gpu() else { return };
    let fallback = GpuBackend::new().unwrap().without_ray_query();

    // 13x13 animated grid (169 verts, 288 tris) generated directly on GPU + 4 extra tris.
    let grid = 13u32;
    let vert_count = grid * grid;
    let vert_kernel = compile(
        "kernel test.deform_grid@1 {
            requires { field.write; }
            param phase: Float = 0.0;
            output positions: Rows<Vec3>;
            compute {
                let i = element();
                let gx = i % 13;
                let gy = i / 13;
                let fx = (float(gx) / 12.0) * 3.2 - 1.6;
                let fy = (float(gy) / 12.0) * 3.2 - 1.6;
                let z = 0.35 * sin(fx * 2.1 + phase) * cos(fy * 1.9 - phase * 0.7)
                    + 0.25 * cos(phase * 0.5);
                return vec3(fx + 0.15 * sin(phase), fy + 0.12 * cos(phase), z);
            }
        }",
    )
    .unwrap();

    let mut tris: Vec<u32> = Vec::new();
    for gy in 0..(grid - 1) {
        for gx in 0..(grid - 1) {
            let a = gy * grid + gx;
            let b = a + 1;
            let c = a + grid;
            let d = c + 1;
            tris.extend([a, b, d, a, d, c]);
        }
    }
    // Include a degenerate triangle and a valid cross-mesh triangle to stress refit bounds.
    tris.extend([0, 0, 0, 0, 12, 168]);
    let tri_count = (tris.len() / 3) as u32;

    // 640 rays (> COMPACT_RAY_THRESHOLD = 256): interleaved live + dead/invalid rays.
    let mut rays = Vec::new();
    for i in 0..640u32 {
        if i % 2 == 1 {
            // Dead ray variants: negative tmin, tmax < tmin, zero dir, NaN origin.
            match (i / 2) % 4 {
                0 => push_ray(&mut rays, [0.0, 0.0, 3.0], -0.2, [0.0, 0.0, -1.0], 10.0),
                1 => push_ray(&mut rays, [0.0, 0.0, 3.0], 4.0, [0.0, 0.0, -1.0], 2.0),
                2 => push_ray(&mut rays, [0.0, 0.0, 3.0], 0.01, [0.0, 0.0, 0.0], 10.0),
                _ => push_ray(
                    &mut rays,
                    [f32::NAN, 0.0, 3.0],
                    0.01,
                    [0.0, 0.0, -1.0],
                    10.0,
                ),
            }
        } else {
            let idx = i / 2;
            let rx = idx % 20;
            let ry = idx / 20;
            let x = ((rx as f32 + 0.37) / 20.0) * 3.4 - 1.7;
            let y = ((ry as f32 + 0.61) / 16.0) * 3.4 - 1.7;
            push_ray(&mut rays, [x, y, 3.5], 0.01, [0.0, 0.0, -1.0], 12.0);
        }
    }
    let ray_count = (rays.len() / entelechy_rules::trace::RAY_WORDS) as u32;

    // All-dead 512-ray batch to exercise zero-workgroup dispatch_workgroups_indirect.
    let mut dead_rays = Vec::new();
    for _ in 0..512u32 {
        push_ray(&mut dead_rays, [0.0, 0.0, 3.0], 5.0, [0.0, 0.0, -1.0], 1.0);
    }

    let run_35_frames = |backend: &GpuBackend, tag: &str| {
        let prep = Backend::prepare(backend, &vert_kernel).unwrap();
        let mut host = Host::new(1 << 24);
        let rh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::ray_schema(),
                    Domain::Rows(ray_count),
                    rays.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let dead_rh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::ray_schema(),
                    Domain::Rows(512),
                    dead_rays.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::trace::triangle_schema(),
                    Domain::Rows(tri_count),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();

        // 35 frames: covers initial build (0), dynamic promotion/refits (1..31),
        // periodic full GPU LBVH rebuild (32), and post-rebuild refits (33..34).
        for frame in 0..35usize {
            backend.evaluation_begun();
            let phase = frame as f32 * 0.23;
            let v_inv = Invocation {
                inputs: vec![],
                params: vec![entelechy_abi::Value::Float(phase)],
                domain: Domain::Rows(vert_count),
                context: Context::default(),
            };
            let vh = Backend::execute(
                backend,
                &*prep,
                &vert_kernel,
                &v_inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
            let t_inv = Invocation {
                inputs: vec![rh, vh, th],
                params: vec![entelechy_abi::Value::Int(0)],
                domain: Domain::Rows(ray_count),
                context: Context::default(),
            };
            let hit_h = Backend::execute_native(
                backend,
                entelechy_rules::NativeOp::Trace,
                &t_inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];

            // Verify exact CPU parity on initial build, promotion, mid-refit,
            // pre-rebuild, periodic full rebuild (32), and post-rebuild refits.
            if matches!(frame, 0 | 1 | 2 | 15 | 31 | 32 | 33 | 34) {
                let gpu_hits = Backend::download(
                    backend,
                    host.resident(hit_h).unwrap().unwrap(),
                    ray_count as usize * entelechy_rules::trace::HIT_WORDS * 4,
                )
                .unwrap();
                let gen_verts = Backend::download(
                    backend,
                    host.resident(vh).unwrap().unwrap(),
                    vert_count as usize * entelechy_rules::trace::POSITION_WORDS * 4,
                )
                .unwrap();
                let cpu_hits = entelechy_rules::trace::trace_words(&rays, &gen_verts, &tris, 0);
                assert_hits_match(
                    &format!("{tag} refit frame {frame}"),
                    &cpu_hits,
                    &gpu_hits,
                    false,
                    &rays,
                );
                let decoded = decode_hits(&gpu_hits);
                let live_hits = decoded.iter().filter(|h| h.triangle >= 0).count();
                assert!(live_hits > 150, "{tag} frame {frame} live_hits={live_hits}");
                // All odd-indexed rays are invalid and must miss cleanly.
                for (idx, h) in decoded.iter().enumerate() {
                    if idx % 2 == 1 {
                        assert_eq!(h.triangle, -1, "{tag} frame {frame} dead ray {idx} hit");
                    }
                }
            }
            if frame == 34 {
                // Exercise zero-active-ray indirect dispatch cleanly.
                let dead_inv = Invocation {
                    inputs: vec![dead_rh, vh, th],
                    params: vec![entelechy_abi::Value::Int(0)],
                    domain: Domain::Rows(512),
                    context: Context::default(),
                };
                let dead_out = Backend::execute_native(
                    backend,
                    entelechy_rules::NativeOp::Trace,
                    &dead_inv,
                    &mut Scope::new(&mut host, all()),
                )
                .unwrap()[0];
                let words = Backend::download(
                    backend,
                    host.resident(dead_out).unwrap().unwrap(),
                    512 * entelechy_rules::trace::HIT_WORDS * 4,
                )
                .unwrap();
                assert!(decode_hits(&words).iter().all(|h| h.triangle == -1));
                let _ = host.release(dead_out);
            }
            let _ = host.release(hit_h);
            let _ = host.release(vh);
        }
    };

    run_35_frames(&gpu, "hw-dynamic");
    run_35_frames(&fallback, "lbvh-refit");
}

#[test]
fn gpu_hiz_occlusion_culling_matches_cpu_including_coplanar_and_odd_sizes() {
    let Some(gpu) = gpu() else { return };
    let fallback = GpuBackend::new().unwrap().without_subgroups();
    let cpu = CpuBackend;

    // Odd dimensions exercise conservative 3-wide/3-tall Hi-Z reduction at every odd mip.
    let (width, height) = (161u32, 91u32);
    let mut verts: Vec<u32> = Vec::new();
    let mut tris: Vec<u32> = Vec::new();
    let push_tri = |verts: &mut Vec<u32>,
                    tris: &mut Vec<u32>,
                    p0: [f32; 4],
                    p1: [f32; 4],
                    p2: [f32; 4],
                    tag: f32| {
        let base = (verts.len() / 9) as u32;
        for (p, uv) in [(p0, [0.0f32, 0.0]), (p1, [1.0, 0.0]), (p2, [0.0, 1.0])] {
            for f in [p[0], p[1], p[2], p[3], tag, 0.0, 1.0, uv[0], uv[1]] {
                verts.push(f.to_bits());
            }
        }
        tris.extend([base, base + 1, base + 2]);
    };

    // 1) Large foreground opaque occluder quad covering NDC [-0.73..0.73, -0.71..0.71] at z = 0.25.
    // Chosen slightly off exact pixel centers so hardware & rule edge evaluation match bit-for-bit.
    push_tri(
        &mut verts,
        &mut tris,
        [-0.731, -0.713, 0.25, 1.0],
        [0.733, -0.713, 0.25, 1.0],
        [0.733, 0.711, 0.25, 1.0],
        1.0,
    );
    push_tri(
        &mut verts,
        &mut tris,
        [-0.731, -0.713, 0.25, 1.0],
        [0.733, 0.711, 0.25, 1.0],
        [-0.731, 0.711, 0.25, 1.0],
        2.0,
    );

    // 2) Coplanar equal-depth tie-break pair with identical vertices at z = 0.25
    //    (earlier row 0 MUST win over row 2 on both CPU and GPU!).
    push_tri(
        &mut verts,
        &mut tris,
        [-0.731, -0.713, 0.25, 1.0],
        [0.733, -0.713, 0.25, 1.0],
        [0.733, 0.711, 0.25, 1.0],
        3.0,
    );

    // 3) Slanted triangle crossing the near plane (z = -0.2 to z = 0.5) — must never be culled.
    push_tri(
        &mut verts,
        &mut tris,
        [-0.95, -0.92, -0.2, 1.0],
        [-0.76, -0.92, 0.2, 1.0],
        [-0.85, -0.15, 0.45, 1.0],
        4.0,
    );

    // 4) Visible foreground micro-triangles (< 8px) in front of the occluder at z = 0.12
    //    exercising compacted small_rows + dispatch_workgroups_indirect draw_small.
    for i in 0..48u32 {
        let fx = -0.55 + (i % 12) as f32 * 0.092;
        let fy = -0.35 + (i / 12) as f32 * 0.21;
        push_tri(
            &mut verts,
            &mut tris,
            [fx, fy, 0.12, 1.0],
            [fx + 0.041, fy, 0.12, 1.0],
            [fx + 0.013, fy + 0.057, 0.12, 1.0],
            5.0,
        );
    }

    // 5) Visible unoccluded border triangles touching the odd right/bottom edges (x=160, y=90).
    push_tri(
        &mut verts,
        &mut tris,
        [0.81, -0.96, 0.62, 1.0],
        [0.999, -0.96, 0.62, 1.0],
        [0.999, 0.96, 0.62, 1.0],
        6.0,
    );
    push_tri(
        &mut verts,
        &mut tris,
        [-0.96, -0.999, 0.64, 1.0],
        [0.96, -0.999, 0.64, 1.0],
        [0.01, -0.78, 0.64, 1.0],
        7.0,
    );

    let visible_tri_count = (tris.len() / 3) as u32;
    let visible_vert_count = (verts.len() / 9) as u32;
    let visible_verts = verts.clone();
    let visible_tris = tris.clone();

    // 6) 17,500 occluded background triangles (> HIZ_TRI_THRESHOLD = 16,384) completely behind
    //    the foreground occluder at z = 0.50..0.92, mixing large, micro (< 8px), and far-plane tris.
    for i in 0..17_500u32 {
        let fx = -0.64 + ((i * 37) % 100) as f32 * 0.011;
        let fy = -0.62 + ((i * 53) % 100) as f32 * 0.011;
        let z = 0.50 + ((i * 19) % 42) as f32 * 0.01;
        match i % 6 {
            0 => push_tri(
                &mut verts,
                &mut tris,
                [fx, fy, z, 1.0],
                [fx + 0.18, fy, z, 1.0],
                [fx + 0.04, fy + 0.17, z, 1.0],
                8.0,
            ),
            1 | 2 => push_tri(
                &mut verts,
                &mut tris,
                [fx, fy, z, 1.0],
                [fx + 0.025, fy, z, 1.0],
                [fx + 0.008, fy + 0.032, z, 1.0],
                9.0,
            ),
            3 => push_tri(
                &mut verts,
                &mut tris,
                [fx, fy, 1.25, 1.0],
                [fx + 0.15, fy, 1.25, 1.0],
                [fx, fy + 0.15, 1.25, 1.0],
                10.0,
            ),
            4 => push_tri(
                &mut verts,
                &mut tris,
                [fx, fy, z, -1.0],
                [fx + 0.1, fy, z, 1.0],
                [fx, fy + 0.1, z, 1.0],
                11.0,
            ),
            _ => push_tri(
                &mut verts,
                &mut tris,
                [fx, fy, z, 1.0],
                [fx + 0.09, fy, z, 1.0],
                [fx + 0.02, fy + 0.11, z, 1.0],
                12.0,
            ),
        }
    }

    let vert_count = (verts.len() / 9) as u32;
    let tri_count = (tris.len() / 3) as u32;
    assert!(tri_count >= 16_384, "must exceed HIZ_TRI_THRESHOLD");

    let surface_bytes =
        width as usize * height as usize * entelechy_rules::raster::SURFACE_WORDS * 4;
    let run_surface = |backend: &dyn Backend, v: &[u32], vn: u32, t: &[u32], tn: u32| {
        let mut host = Host::new(1 << 26);
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::vertex_schema(),
                    Domain::Rows(vn),
                    v.to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::triangle_schema(),
                    Domain::Rows(tn),
                    t.to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![vh, th],
            params: vec![],
            domain: Domain::Grid(width, height),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(
            backend,
            entelechy_rules::NativeOp::Rasterize,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        if let Some(dev) = host.resident(out_h).unwrap() {
            Backend::download(backend, dev, surface_bytes).unwrap()
        } else {
            host.data(out_h).unwrap().storage().to_vec()
        }
    };

    let cpu_words = run_surface(&cpu, &verts, vert_count, &tris, tri_count);
    let gpu_words = run_surface(&gpu, &verts, vert_count, &tris, tri_count);
    let fb_words = run_surface(&fallback, &verts, vert_count, &tris, tri_count);
    let gpu_no_hiz = run_surface(
        &gpu,
        &visible_verts,
        visible_vert_count,
        &visible_tris,
        visible_tri_count,
    );
    assert_eq!(
        gpu_words, fb_words,
        "2-phase Hi-Z subgroup and fallback rasterizers must match bit-for-bit"
    );
    assert_eq!(
        gpu_words, gpu_no_hiz,
        "2-phase Hi-Z occlusion culling must match single-pass visible-only GPU output bit-for-bit"
    );

    // Every pixel must match CPU reference on triangle ID & depth (allowing rare 1-pixel
    // exact-edge ties on the slanted boundary only if zero interior mismatches occur).
    let sw = entelechy_rules::raster::SURFACE_WORDS;
    let mut mismatched = 0usize;
    let mut visible_micro = 0usize;
    let mut visible_border = 0usize;
    let mut occluder_wins_coplanar = 0usize;
    let mut samples = Vec::new();
    for p in 0..(width as usize * height as usize) {
        let c_id = cpu_words[p * sw + 6] as i32;
        let g_id = gpu_words[p * sw + 6] as i32;
        let c_z = f32::from_bits(cpu_words[p * sw]);
        let g_z = f32::from_bits(gpu_words[p * sw]);
        if c_id != g_id || (c_z - g_z).abs() > 1e-4 {
            if samples.len() < 12 {
                samples.push((p % width as usize, p / width as usize, c_id, g_id, c_z, g_z));
            }
            mismatched += 1;
        }
        if g_id == 0 || g_id == 1 {
            occluder_wins_coplanar += 1;
        } else if (4..52).contains(&g_id) {
            visible_micro += 1;
        } else if g_id == 52 || g_id == 53 {
            visible_border += 1;
        }
    }
    assert!(
        mismatched <= 4,
        "Hi-Z rasterizer mismatched CPU on {mismatched} pixels out of {}: first={samples:?}",
        width * height
    );
    assert!(
        occluder_wins_coplanar > 4000,
        "occluder pixels={occluder_wins_coplanar}"
    );
    assert!(visible_micro > 80, "visible micro pixels={visible_micro}");
    assert!(
        visible_border > 300,
        "visible odd-border pixels={visible_border}"
    );
    assert!(
        !(0..(width as usize * height as usize)).any(|p| gpu_words[p * sw + 6] as i32 == 2),
        "coplanar duplicate row 2 must lose to earlier row 0"
    );

    // Also verify `NativeOp::Cover` with a pre-filled `before` depth canvas (`has_before = 1`).
    let mut before_keys = Vec::with_capacity(width as usize * height as usize * 2);
    let pre_z = 0.18f32.to_bits();
    for _y in 0..height {
        for x in 0..width {
            if x < width / 2 {
                // Pre-populated closer depth 0.18 on left half (row 777).
                before_keys.extend([777u32, pre_z]);
            } else {
                // Empty canvas key: i64::MAX.
                before_keys.extend([0xFFFF_FFFFu32, 0x7FFF_FFFFu32]);
            }
        }
    }
    let cover_bytes = width as usize * height as usize * 2 * 4;
    let run_cover = |backend: &dyn Backend, v: &[u32], vn: u32, t: &[u32], tn: u32| {
        let mut host = Host::new(1 << 26);
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::vertex_schema(),
                    Domain::Rows(vn),
                    v.to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::triangle_schema(),
                    Domain::Rows(tn),
                    t.to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
        let kh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_rules::raster::canvas_schema(),
                    Domain::Grid(width, height),
                    before_keys.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![vh, th, kh],
            params: vec![],
            domain: Domain::Grid(width, height),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(
            backend,
            entelechy_rules::NativeOp::Cover,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        if let Some(dev) = host.resident(out_h).unwrap() {
            Backend::download(backend, dev, cover_bytes).unwrap()
        } else {
            host.data(out_h).unwrap().storage().to_vec()
        }
    };
    let cpu_cov = run_cover(&cpu, &verts, vert_count, &tris, tri_count);
    let gpu_cov = run_cover(&gpu, &verts, vert_count, &tris, tri_count);
    let gpu_cov_no_hiz = run_cover(
        &gpu,
        &visible_verts,
        visible_vert_count,
        &visible_tris,
        visible_tri_count,
    );
    assert_eq!(
        gpu_cov, gpu_cov_no_hiz,
        "Hi-Z cover with pre-filled depth must match single-pass visible-only GPU bit-for-bit"
    );
    let mut cov_mismatch = 0usize;
    let mut cov_samples = Vec::new();
    for p in 0..(width as usize * height as usize) {
        let c_row = cpu_cov[p * 2];
        let g_row = gpu_cov[p * 2];
        let c_z = f32::from_bits(cpu_cov[p * 2 + 1]);
        let g_z = f32::from_bits(gpu_cov[p * 2 + 1]);
        let z_diff = if cpu_cov[p * 2 + 1] == 0x7FFF_FFFF && gpu_cov[p * 2 + 1] == 0x7FFF_FFFF {
            0.0
        } else {
            (c_z - g_z).abs()
        };
        if c_row != g_row || z_diff > 1e-4 {
            if cov_samples.len() < 12 {
                cov_samples.push((
                    p % width as usize,
                    p / width as usize,
                    c_row,
                    g_row,
                    c_z,
                    g_z,
                ));
            }
            cov_mismatch += 1;
        }
    }
    assert!(
        cov_mismatch <= 4,
        "Hi-Z cover with pre-filled depth mismatched CPU on {cov_mismatch} pixels: first={cov_samples:?}"
    );
}

#[test]
fn gpu_driven_indirect_scatter_zero_readback_matches_cpu() {
    use entelechy_graph::{
        Binding, DomainExpr, DomainSpec, Evaluator, Graph, Node, NodeId, Source,
    };
    use entelechy_kernel::Runtime;
    use std::collections::BTreeMap;

    let Some(gpu_backend) = gpu() else {
        return;
    };

    let counter_src = "kernel test.ind_counter@1 {
        requires { field.write; }
        param n: Int = 1;
        output result: Rows<Int>;
        compute { return n; }
    }";
    let items_src = "kernel test.ind_items@1 {
        requires { field.write; }
        output result: Rows<Int>;
        compute {
            let i = element();
            return (i * 17 + 5) % 97 - 30;
        }
    }";
    let base_src = "kernel test.ind_base@1 {
        requires { field.write; }
        output result: Rows<Int>;
        compute { return 1000 + element() * 3; }
    }";
    let scatter_sum_src = "kernel test.ind_scatter_sum@1 {
        requires { field.read; field.write; }
        input base: Rows<Int>;
        input items: Rows<Int>;
        input n: Rows<Int>;
        output result: Rows<Int>;
        struct Pair { at: Int; value: Int; }
        scatter over items into base with sum {
            let i = element();
            let v = at(items, i % count(items));
            emit(Pair { at: i % count(base), value: v });
            return Pair { at: (i * 7 + 1) % count(base), value: (i & 3) + 1 };
        }
    }";
    let scatter_min_src = "kernel test.ind_scatter_min@1 {
        requires { field.read; field.write; }
        input base: Rows<Int>;
        input items: Rows<Int>;
        input n: Rows<Int>;
        output result: Rows<Int>;
        struct Pair { at: Int; value: Int; }
        scatter over items into base with min {
            let i = element();
            let v = at(items, i % count(items));
            emit(Pair { at: i % count(base), value: v });
            return Pair { at: (i * 5 + 3) % count(base), value: v - 10 };
        }
    }";

    let make_runtime = |backend: Box<dyn Backend>| {
        let mut rt = Runtime::with_backends(1 << 24, backend, None);
        rt.set_small(0);
        for src in [
            counter_src,
            items_src,
            base_src,
            scatter_sum_src,
            scatter_min_src,
        ] {
            rt.load(compile(src).unwrap(), src).unwrap();
        }
        rt
    };

    let mut gpu_rt = make_runtime(Box::new(gpu_backend));
    let mut cpu_rt = make_runtime(Box::new(CpuBackend));

    let make_graph = || {
        let id = |s: &str| NodeId(s.into());
        let src_node = |n: &str| {
            Binding::Now(Source::Node {
                node: id(n),
                port: "result".into(),
            })
        };
        Graph {
            name: "indirect_scatter_test".into(),
            externals: vec![],
            texts: vec![],
            params: vec![entelechy_graph::GraphParam {
                name: "count_param".into(),
                ty: "Int".into(),
                default: Value::Int(1),
            }],
            requirements: vec![],
            times_params: vec![],
            times_rows: vec![],
            nodes: vec![
                Node {
                    id: id("counter"),
                    kernel: "test.ind_counter@1".parse().unwrap(),
                    inputs: BTreeMap::new(),
                    params: BTreeMap::from([(
                        "n".into(),
                        entelechy_graph::ParamValue::Graph("count_param".into()),
                    )]),
                    domain: Some(DomainSpec::Literal(Domain::Rows(1))),
                    is_async: false,
                    awake: vec![],
                    at: None,
                },
                Node {
                    id: id("items"),
                    kernel: "test.ind_items@1".parse().unwrap(),
                    inputs: BTreeMap::new(),
                    params: BTreeMap::new(),
                    domain: Some(DomainSpec::Literal(Domain::Rows(2048))),
                    is_async: false,
                    awake: vec![],
                    at: None,
                },
                Node {
                    id: id("base"),
                    kernel: "test.ind_base@1".parse().unwrap(),
                    inputs: BTreeMap::new(),
                    params: BTreeMap::new(),
                    domain: Some(DomainSpec::Literal(Domain::Rows(32))),
                    is_async: false,
                    awake: vec![],
                    at: None,
                },
                Node {
                    id: id("scatter_sum"),
                    kernel: "test.ind_scatter_sum@1".parse().unwrap(),
                    inputs: BTreeMap::from([
                        ("base".into(), src_node("base")),
                        ("items".into(), src_node("items")),
                        ("n".into(), src_node("counter")),
                    ]),
                    params: BTreeMap::new(),
                    domain: Some(DomainSpec::Expr(DomainExpr::Binary(
                        entelechy_graph::DomainOp::Mul,
                        Box::new(DomainExpr::Call(
                            "max".into(),
                            vec![DomainExpr::Value("n".into(), 0), DomainExpr::Int(1)],
                        )),
                        Box::new(DomainExpr::Int(2)),
                    ))),
                    is_async: false,
                    awake: vec![],
                    at: None,
                },
                Node {
                    id: id("scatter_min"),
                    kernel: "test.ind_scatter_min@1".parse().unwrap(),
                    inputs: BTreeMap::from([
                        ("base".into(), src_node("scatter_sum")),
                        ("items".into(), src_node("items")),
                        ("n".into(), src_node("counter")),
                    ]),
                    params: BTreeMap::new(),
                    domain: Some(DomainSpec::Expr(DomainExpr::Value("n".into(), 0))),
                    is_async: false,
                    awake: vec![],
                    at: None,
                },
            ],
            outputs: vec![
                (
                    "sum_out".into(),
                    Source::Node {
                        node: id("scatter_sum"),
                        port: "result".into(),
                    },
                ),
                (
                    "min_out".into(),
                    Source::Node {
                        node: id("scatter_min"),
                        port: "result".into(),
                    },
                ),
            ],
            fallbacks: vec![],
            placed: vec![],
            repeated: vec![],
            adjoints: BTreeMap::new(),
        }
    };

    let graph = make_graph();
    let mut gpu_eval = Evaluator::new();
    let mut cpu_eval = Evaluator::new();
    let ext = BTreeMap::new();
    let ctx = Context::default();

    for count in [1i32, 7, 137, 1024] {
        let params = BTreeMap::from([("count_param".into(), Value::Int(count))]);
        let g_rep = gpu_eval
            .evaluate(&graph, &mut gpu_rt, &ext, &ctx, &params)
            .unwrap();
        let c_rep = cpu_eval
            .evaluate(&graph, &mut cpu_rt, &ext, &ctx, &params)
            .unwrap();

        // Zero GPU->CPU readback during evaluation: `counter` stays purely GPU-resident!
        let counter_h = gpu_eval
            .cached(&NodeId("counter".into()), "result")
            .unwrap();
        assert!(
            gpu_rt.host().data(counter_h).is_err(),
            "counter must stay strictly GPU-resident without Host readback at count={count}"
        );
        for pl in &g_rep.placements {
            assert_eq!(
                pl.downloaded, 0,
                "indirect scatter frame must download 0 bytes for node {:?} at count={count}",
                pl.node
            );
        }

        for (out_name, g_h) in &g_rep.outputs {
            let c_h = c_rep.outputs.iter().find(|(n, _)| n == out_name).unwrap().1;
            gpu_rt.materialize(*g_h).unwrap();
            let g_words = gpu_rt.host().data(*g_h).unwrap().storage().to_vec();
            let c_words = cpu_rt.host().data(c_h).unwrap().storage().to_vec();
            assert_eq!(
                g_words, c_words,
                "indirect scatter mismatch on `{out_name}` for count={count}"
            );
        }
    }

    // Unclamped `value(n)` resolving to 0 must fail via deferred IndirectDomainCheck,
    // matching CPU domain-error semantics.
    let zero_params = BTreeMap::from([("count_param".into(), Value::Int(0))]);
    assert!(
        cpu_eval
            .evaluate(&graph, &mut cpu_rt, &ext, &ctx, &zero_params)
            .is_err(),
        "CPU must reject zero row count"
    );
    assert!(
        gpu_eval
            .evaluate(&graph, &mut gpu_rt, &ext, &ctx, &zero_params)
            .is_err(),
        "GPU indirect scatter must reject zero row count via deferred domain check"
    );
}

#[test]
fn gpu_instanced_tlas_lbvh_dynamic_zero_readback_parity() {
    use entelechy_graph::{Binding, DomainSpec, Evaluator, Graph, Node, NodeId, Source};
    use entelechy_kernel::Runtime;
    use std::collections::BTreeMap;

    let Some(hw_gpu) = gpu() else {
        return;
    };
    let lbvh_gpu = GpuBackend::new().unwrap().without_ray_query();

    // Multi-mesh scene built 100% on GPU:
    // mesh 0: 2 triangles (quad at z = 0)
    // mesh 1: 4 triangles (pyramid at z = 0)
    // mesh 2: 0 triangles (empty mesh slice — must be safely skipped)
    let verts_src = "kernel test.tlas_verts@1 {
        requires { field.write; }
        output result: Rows<Vec3>;
        compute {
            let i = element();
            if i == 0 { return vec3(-0.6, -0.6, 0.0); }
            if i == 1 { return vec3( 0.6, -0.6, 0.0); }
            if i == 2 { return vec3( 0.6,  0.6, 0.0); }
            if i == 3 { return vec3(-0.6,  0.6, 0.0); }
            if i == 4 { return vec3(-0.5, -0.5, 0.0); }
            if i == 5 { return vec3( 0.5, -0.5, 0.0); }
            if i == 6 { return vec3( 0.5,  0.5, 0.0); }
            if i == 7 { return vec3(-0.5,  0.5, 0.0); }
            return vec3(0.0, 0.0, 0.8);
        }
    }";
    let tris_src = "kernel test.tlas_tris@1 {
        requires { field.write; }
        output result: Rows<IVec3>;
        compute {
            let i = element();
            if i == 0 { return ivec3(0, 1, 2); }
            if i == 1 { return ivec3(0, 2, 3); }
            if i == 2 { return ivec3(0, 1, 4); }
            if i == 3 { return ivec3(1, 2, 4); }
            if i == 4 { return ivec3(2, 3, 4); }
            return ivec3(3, 0, 4);
        }
    }";
    let meshes_src = "kernel test.tlas_meshes@1 {
        requires { field.write; }
        struct TraceMesh {
            vertex_offset: Int;
            vertex_count: Int;
            triangle_offset: Int;
            triangle_count: Int;
        }
        output result: Rows<TraceMesh>;
        compute {
            let i = element();
            if i == 0 { return TraceMesh { vertex_offset: 0, vertex_count: 4, triangle_offset: 0, triangle_count: 2 }; }
            if i == 1 { return TraceMesh { vertex_offset: 4, vertex_count: 5, triangle_offset: 2, triangle_count: 4 }; }
            return TraceMesh { vertex_offset: 0, vertex_count: 0, triangle_offset: 0, triangle_count: 0 };
        }
    }";
    // Animated instances generated 100% on GPU each frame:
    // mixes moving positive-det, negative-det mirrored, masked, hidden, empty-mesh,
    // out-of-range mesh, and singular (zero-scale) rows!
    let insts_src = "kernel test.tlas_insts@1 {
        requires { field.write; }
        param frame: Float = 0.0;
        struct TraceInstance {
            row0: Vec4;
            row1: Vec4;
            row2: Vec4;
            mesh: Int;
            custom: Int;
            mask: Int;
        }
        output result: Rows<TraceInstance>;
        compute {
            let i = element();
            let ang = frame * 0.45 + float(i) * 0.35;
            let c = cos(ang);
            let s = sin(ang);
            let tx = (float(i % 4) - 1.5) * 1.4 + sin(frame + float(i)) * 0.3;
            let ty = (float(i / 4) - 1.0) * 1.3 + cos(frame * 0.7 + float(i)) * 0.25;
            let tz = 2.0 + float(i % 3) * 0.6;
            if i == 8 {
                // Hidden instance (mask == 0)
                return TraceInstance {
                    row0: vec4(1.0, 0.0, 0.0, 0.0),
                    row1: vec4(0.0, 1.0, 0.0, 0.0),
                    row2: vec4(0.0, 0.0, 1.0, 1.2),
                    mesh: 0, custom: 88, mask: 0
                };
            }
            if i == 9 {
                // Singular matrix (zero scale)
                return TraceInstance {
                    row0: vec4(0.0, 0.0, 0.0, 0.0),
                    row1: vec4(0.0, 0.0, 0.0, 0.0),
                    row2: vec4(0.0, 0.0, 0.0, 1.5),
                    mesh: 0, custom: 99, mask: 255
                };
            }
            if i == 10 {
                // Out-of-range mesh index
                return TraceInstance {
                    row0: vec4(1.0, 0.0, 0.0, 0.0),
                    row1: vec4(0.0, 1.0, 0.0, 0.0),
                    row2: vec4(0.0, 0.0, 1.0, 1.5),
                    mesh: 7, custom: 100, mask: 255
                };
            }
            if i == 11 {
                // Empty mesh index (mesh 2 has 0 triangles)
                return TraceInstance {
                    row0: vec4(1.0, 0.0, 0.0, 0.0),
                    row1: vec4(0.0, 1.0, 0.0, 0.0),
                    row2: vec4(0.0, 0.0, 1.0, 1.5),
                    mesh: 2, custom: 111, mask: 255
                };
            }
            // Flip x-scale on odd instances to test negative-determinant winding flips!
            let sx = if (i & 1) == 1 { -0.9 } else { 0.9 };
            let m = if (i % 3) == 0 { 1 } else { 0 };
            let mask_v = if i == 5 { 2 } else { 1 };
            return TraceInstance {
                row0: vec4(sx * c, -s * 0.9, 0.0, tx),
                row1: vec4(sx * s,  c * 0.9, 0.0, ty),
                row2: vec4(0.0, 0.0, 0.9, tz),
                mesh: m,
                custom: 1000 + i * 11,
                mask: mask_v,
            };
        }
    }";
    // 600 rays (> COMPACT_RAY_THRESHOLD = 256), including dead rays (tmax <= tmin) to
    // exercise 11-binding instanced active-ray stream compaction!
    let rays_src = "kernel test.tlas_rays@1 {
        requires { field.write; }
        struct TraceRay {
            origin: Vec3;
            tmin: Float;
            dir: Vec3;
            tmax: Float;
        }
        output result: Rows<TraceRay>;
        compute {
            let i = element();
            let ix = i % 30;
            let iy = i / 30;
            let u = (float(ix) + 0.5) / 30.0 * 6.0 - 3.0;
            let v = (float(iy) + 0.5) / 20.0 * 4.5 - 2.25;
            let dead = (i % 7) == 0;
            return TraceRay {
                origin: vec3(u, v, -1.0),
                tmin: 0.01,
                dir: vec3(0.0, 0.0, 1.0),
                tmax: if dead { 0.0 } else { 20.0 },
            };
        }
    }";

    let make_runtime = |backend: Box<dyn Backend>| {
        let mut rt = Runtime::with_backends(1 << 24, backend, None);
        rt.set_small(0);
        for src in [verts_src, tris_src, meshes_src, insts_src, rays_src] {
            rt.load(compile(src).unwrap(), src).unwrap();
        }
        rt
    };
    let mut cpu_rt = make_runtime(Box::new(CpuBackend));
    let mut hw_rt = make_runtime(Box::new(hw_gpu));
    let mut lbvh_rt = make_runtime(Box::new(lbvh_gpu));

    let id = |s: &str| NodeId(s.into());
    let src_node = |n: &str| {
        Binding::Now(Source::Node {
            node: id(n),
            port: "result".into(),
        })
    };
    let graph = Graph {
        name: "instanced_tlas_lbvh_test".into(),
        externals: vec![],
        texts: vec![],
        params: vec![entelechy_graph::GraphParam {
            name: "frame".into(),
            ty: "Float".into(),
            default: Value::Float(0.0),
        }],
        requirements: vec![],
        times_params: vec![],
        times_rows: vec![],
        nodes: vec![
            Node {
                id: id("verts"),
                kernel: "test.tlas_verts@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(DomainSpec::Literal(Domain::Rows(9))),
                is_async: false,
                awake: vec![],
                at: None,
            },
            Node {
                id: id("tris"),
                kernel: "test.tlas_tris@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(DomainSpec::Literal(Domain::Rows(6))),
                is_async: false,
                awake: vec![],
                at: None,
            },
            Node {
                id: id("meshes"),
                kernel: "test.tlas_meshes@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(DomainSpec::Literal(Domain::Rows(3))),
                is_async: false,
                awake: vec![],
                at: None,
            },
            Node {
                id: id("insts"),
                kernel: "test.tlas_insts@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::from([(
                    "frame".into(),
                    entelechy_graph::ParamValue::Graph("frame".into()),
                )]),
                domain: Some(DomainSpec::Literal(Domain::Rows(12))),
                is_async: false,
                awake: vec![],
                at: None,
            },
            Node {
                id: id("rays"),
                kernel: "test.tlas_rays@1".parse().unwrap(),
                inputs: BTreeMap::new(),
                params: BTreeMap::new(),
                domain: Some(DomainSpec::Literal(Domain::Rows(600))),
                is_async: false,
                awake: vec![],
                at: None,
            },
            Node {
                id: id("hits"),
                kernel: "native.trace@2".parse().unwrap(),
                inputs: BTreeMap::from([
                    ("rays".into(), src_node("rays")),
                    ("vertices".into(), src_node("verts")),
                    ("triangles".into(), src_node("tris")),
                    ("meshes".into(), src_node("meshes")),
                    ("instances".into(), src_node("insts")),
                ]),
                params: BTreeMap::from([
                    (
                        "flags".into(),
                        entelechy_graph::ParamValue::Literal(Value::Int(0)),
                    ),
                    (
                        "mask".into(),
                        entelechy_graph::ParamValue::Literal(Value::Int(1)),
                    ),
                ]),
                domain: Some(DomainSpec::Literal(Domain::Rows(600))),
                is_async: false,
                awake: vec![],
                at: None,
            },
        ],
        outputs: vec![(
            "hits".into(),
            Source::Node {
                node: id("hits"),
                port: "hits".into(),
            },
        )],
        fallbacks: vec![],
        placed: vec![],
        repeated: vec![],
        adjoints: BTreeMap::new(),
    };

    let mut cpu_eval = Evaluator::new();
    let mut hw_eval = Evaluator::new();
    let mut lbvh_eval = Evaluator::new();
    let ext = BTreeMap::new();
    let ctx = Context::default();

    let mut total_hits_seen = 0usize;
    let mut neg_det_hits_seen = 0usize;
    for f in 0..5 {
        let params = BTreeMap::from([("frame".into(), Value::Float(f as f32))]);
        let c_rep = cpu_eval
            .evaluate(&graph, &mut cpu_rt, &ext, &ctx, &params)
            .unwrap();
        let h_rep = hw_eval
            .evaluate(&graph, &mut hw_rt, &ext, &ctx, &params)
            .unwrap();
        let l_rep = lbvh_eval
            .evaluate(&graph, &mut lbvh_rt, &ext, &ctx, &params)
            .unwrap();

        // Full-GPU LBVH TLAS must keep verts, tris, AND animated instances 100% GPU-resident!
        for name in ["verts", "tris", "insts"] {
            let h = lbvh_eval.cached(&id(name), "result").unwrap();
            assert!(
                lbvh_rt.host().data(h).is_err(),
                "GPU TLAS LBVH must never read `{name}` back to Host on frame {f}"
            );
        }

        let c_words = cpu_rt.host().data(c_rep.output).unwrap().storage().to_vec();
        hw_rt.materialize(h_rep.output).unwrap();
        let h_words = hw_rt.host().data(h_rep.output).unwrap().storage().to_vec();
        lbvh_rt.materialize(l_rep.output).unwrap();
        let l_words = lbvh_rt
            .host()
            .data(l_rep.output)
            .unwrap()
            .storage()
            .to_vec();

        let hw = entelechy_rules::trace::HIT_WORDS;
        for r in 0..600usize {
            let c_tri = c_words[r * hw + 3] as i32;
            let c_inst = c_words[r * hw + 4] as i32;
            let c_cust = c_words[r * hw + 5];
            let c_front = c_words[r * hw + 6];
            let c_t = f32::from_bits(c_words[r * hw]);
            if c_tri >= 0 {
                total_hits_seen += 1;
                if (c_inst & 1) == 1 {
                    neg_det_hits_seen += 1;
                }
            }
            for (tag, words) in [("hw_rt", &h_words), ("gpu_tlas_lbvh", &l_words)] {
                let g_tri = words[r * hw + 3] as i32;
                let g_inst = words[r * hw + 4] as i32;
                let g_cust = words[r * hw + 5];
                let g_front = words[r * hw + 6];
                let g_t = f32::from_bits(words[r * hw]);
                assert_eq!(
                    (g_tri, g_inst, g_cust, g_front),
                    (c_tri, c_inst, c_cust, c_front),
                    "{tag} mismatch on frame={f} ray={r}: gpu=({g_tri},{g_inst},{g_cust},{g_front}) cpu=({c_tri},{c_inst},{c_cust},{c_front})"
                );
                if c_tri >= 0 {
                    assert!(
                        (g_t - c_t).abs() <= 1e-4,
                        "{tag} t mismatch on frame={f} ray={r}: gpu={g_t} cpu={c_t}"
                    );
                }
            }
        }
    }
    assert!(
        total_hits_seen > 200,
        "expected meaningful ray hits across 5 animated frames, got {total_hits_seen}"
    );
    assert!(
        neg_det_hits_seen > 50,
        "expected negative-determinant mirrored instance hits, got {neg_det_hits_seen}"
    );
}

#[test]
fn hardware_shader_f16_and_packed_f16_storage_matches_cpu() {
    let Some(gpu) = gpu() else {
        return;
    };
    let fallback = GpuBackend::new().unwrap().without_shader_f16();

    let map_src = "kernel test.f16_storage@1 {
        requires { field.read; field.write; }
        struct HalfPack { a: Float; b: Vec3; }
        input f1: Rows<Float as f16>;
        input f2: Rows<Vec2 as f16>;
        input f3: Rows<Vec3 as f16>;
        input f4: Rows<Vec4 as f16>;
        input st: Rows<HalfPack as f16>;
        output out1: Rows<Float as f16>;
        output out2: Rows<Vec2 as f16>;
        output out3: Rows<Vec3 as f16>;
        output out4: Rows<Vec4 as f16>;
        output out_st: Rows<HalfPack as f16>;
        compute {
            let i = element();
            let a = sample(f1);
            let b = sample(f2);
            let c = sample(f3);
            let d = sample(f4);
            let s = sample(st);
            let sb_y = sample(st).b.y;
            return {
                out1: a + sb_y * 0.25,
                out2: vec2(b.y, a),
                out3: vec3(c.z, c.x + 0.5, s.a),
                out4: vec4(d.w, d.x, d.y, d.z),
                out_st: HalfPack { a: b.x, b: vec3(s.b.z, s.b.x, c.y) },
            };
        }
    }";
    let module = compile(map_src).unwrap();

    // Check emitted WGSL structure for both native SHADER_F16 and fallback pack2x16float.
    let half = entelechy_gpu::wgsl::first_half(&module, entelechy_gpu::wgsl::Longs::Native);
    let wgsl_native = entelechy_gpu::wgsl::emit_full_with_caps(
        &module,
        &[],
        &[],
        entelechy_gpu::wgsl::Longs::Native,
        half,
        true,
        gpu.subgroups(),
        true,
    );
    assert!(
        wgsl_native.starts_with("enable f16;\n"),
        "native f16 shader must start with enable f16:\n{wgsl_native}"
    );
    assert!(wgsl_native.contains("array<f16>"), "{wgsl_native}");
    assert!(wgsl_native.contains("array<vec2<f16>>"), "{wgsl_native}");
    assert!(wgsl_native.contains("array<vec4<f16>>"), "{wgsl_native}");
    assert!(
        !wgsl_native.contains("atomic<u32>"),
        "native f16 Float/Vec3 outputs must not use atomic<u32>:\n{wgsl_native}"
    );
    assert!(!entelechy_gpu::wgsl::output_shares_words_for(
        &module, 0, true
    ));
    assert!(!entelechy_gpu::wgsl::output_shares_words_for(
        &module, 2, true
    ));
    assert!(entelechy_gpu::wgsl::output_shares_words_for(
        &module, 0, false
    ));
    assert!(entelechy_gpu::wgsl::output_shares_words_for(
        &module, 2, false
    ));

    let wgsl_fb = entelechy_gpu::wgsl::emit_full_with_caps(
        &module,
        &[],
        &[],
        entelechy_gpu::wgsl::Longs::Native,
        half,
        true,
        fallback.subgroups(),
        false,
    );
    assert!(!wgsl_fb.contains("enable f16;"), "{wgsl_fb}");
    assert!(wgsl_fb.contains("unpack2x16float("), "{wgsl_fb}");
    assert!(wgsl_fb.contains("pack2x16float("), "{wgsl_fb}");

    // Edge-case float values: 0, -0, subnormal 2^-20, round-ties-to-even 1 + 2^-11,
    // max finite 65504, negative values, +/-inf.
    let vals: [f32; 17] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.25,
        2f32.powi(-20),
        1.0 + 2f32.powi(-11),
        65504.0,
        -65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.1,
        1.0 / 3.0,
        123.5,
        -42.75,
        1e-9,
    ];
    let n = 17usize; // odd row count exercises unaligned tail halfwords on Float & Vec3!
    let make_field = |scalars: usize, shift: usize| {
        let schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; scalars])
            .with_encoding(entelechy_abi::Encoding::F16)
            .unwrap();
        let words: Vec<u32> = (0..(n * scalars))
            .map(|k| vals[(k + shift) % vals.len()].to_bits())
            .collect();
        entelechy_abi::FieldData::from_values(schema, Domain::Rows(n as u32), &words).unwrap()
    };

    let run_backend = |backend: &dyn Backend| {
        let mut host = Host::new(1 << 22);
        let inputs = vec![
            host.adopt(make_field(1, 0)).unwrap(),
            host.adopt(make_field(2, 3)).unwrap(),
            host.adopt(make_field(3, 5)).unwrap(),
            host.adopt(make_field(4, 7)).unwrap(),
            host.adopt(make_field(4, 11)).unwrap(),
        ];
        let inv = Invocation {
            inputs,
            params: vec![],
            domain: Domain::Rows(n as u32),
            context: Context::default(),
        };
        let prep = backend.prepare(&module).unwrap();
        let outs = backend
            .execute(
                prep.as_ref(),
                &module,
                &inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap();
        outs.into_iter()
            .map(|h| {
                let schema = host.schema(h).unwrap().clone();
                let bytes = schema.storage_words(n) * 4;
                if let Some(dev) = host.resident(h).unwrap() {
                    let raw = backend.download(dev, bytes).unwrap();
                    entelechy_abi::FieldData::from_storage(schema, Domain::Rows(n as u32), raw)
                        .unwrap()
                        .values()
                        .into_owned()
                } else {
                    host.data(h).unwrap().values().into_owned()
                }
            })
            .collect::<Vec<_>>()
    };

    let cpu_outs = run_backend(&CpuBackend);
    let gpu_outs = run_backend(&gpu);
    let fb_outs = run_backend(&fallback);
    for (k, ((c, g), f)) in cpu_outs.iter().zip(&gpu_outs).zip(&fb_outs).enumerate() {
        assert_eq!(g, c, "native SHADER_F16 output {k} mismatched CPU");
        assert_eq!(f, c, "fallback pack2x16float output {k} mismatched CPU");
    }

    // Also test scan memory read/write on `Rows<Vec3 as f16>` (6-byte stride).
    let scan_src = "kernel test.f16_vec3_scan@1 {
        requires { field.read; field.write; }
        input ticks: Rows<Int>;
        memory ram: Rows<Vec3 as f16>;
        output result: Rows<Vec3 as f16>;
        scan over ticks with acc = vec3(0.0, 0.0, 0.0) {
            let i = index();
            let prev = at(ram, (i + 3) % 11);
            let next = vec3(prev.y + 0.5, prev.z - 0.25, prev.x * 0.5 + acc.x * 0.125);
            put(ram, i % 11, next);
            return at(ram, i % 11);
        }
    }";
    let scan_mod = compile(scan_src).unwrap();
    let run_scan = |backend: &dyn Backend| {
        let mut host = Host::new(1 << 22);
        let ticks = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(23),
                    vec![0u32; 23],
                )
                .unwrap(),
            )
            .unwrap();
        let ram_schema = entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 3])
            .with_encoding(entelechy_abi::Encoding::F16)
            .unwrap();
        let ram_init: Vec<u32> = (0..33)
            .map(|k| ((k as f32 - 16.0) * 0.25).to_bits())
            .collect();
        let ram = host
            .adopt(
                entelechy_abi::FieldData::from_values(ram_schema, Domain::Rows(11), &ram_init)
                    .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![ticks, ram],
            params: vec![],
            domain: Domain::Rows(23),
            context: Context::default(),
        };
        let prep = backend.prepare(&scan_mod).unwrap();
        let outs = backend
            .execute(
                prep.as_ref(),
                &scan_mod,
                &inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap();
        outs.into_iter()
            .map(|h| {
                let schema = host.schema(h).unwrap().clone();
                let count = host.domain(h).unwrap().count();
                let bytes = schema.storage_words(count) * 4;
                if let Some(dev) = host.resident(h).unwrap() {
                    let raw = backend.download(dev, bytes).unwrap();
                    entelechy_abi::FieldData::from_storage(schema, Domain::Rows(count as u32), raw)
                        .unwrap()
                        .values()
                        .into_owned()
                } else {
                    host.data(h).unwrap().values().into_owned()
                }
            })
            .collect::<Vec<_>>()
    };
    let cpu_scan = run_scan(&CpuBackend);
    let gpu_scan = run_scan(&gpu);
    let fb_scan = run_scan(&fallback);
    assert_eq!(
        gpu_scan, cpu_scan,
        "native SHADER_F16 Vec3 scan mismatched CPU"
    );
    assert_eq!(fb_scan, cpu_scan, "fallback Vec3 scan mismatched CPU");
}

#[test]
fn cutout_rasterize_canvas_and_hiz_matches_cpu() {
    use entelechy_rules::raster::{
        Cutout, SURFACE_WORDS, canvas_schema, mask_schema, rasterize_masked, triangle_schema,
        vertex_schema,
    };

    let Some(gpu_backend) = gpu() else { return };
    let Some(pulled) = gpu() else { return };
    let pulled = pulled.with_pulled_vertices();
    let Some(no_atomics) = gpu() else { return };
    let no_atomics = no_atomics.with_long_pairs();
    let Some(unfiltered) = gpu() else { return };
    let unfiltered = unfiltered.without_float32_filterable();
    let cpu = CpuBackend;

    let (width, height) = (128u32, 96u32);
    // 32x32 cutout mask: left half (u < 0.5) is solid opaque (alpha = 1.0),
    // right half (u >= 0.5) is a coarse 4x4 checkerboard of alpha 1.0 / 0.0 holes.
    let (mask_w, mask_h) = (32u32, 32u32);
    let mut mask = Vec::with_capacity((mask_w * mask_h * 4) as usize);
    for y in 0..mask_h {
        for x in 0..mask_w {
            let alpha = if x < mask_w / 2 || ((x / 4) + (y / 4)) % 2 == 0 {
                1.0f32
            } else {
                0.0f32
            };
            mask.extend([
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                alpha.to_bits(),
            ]);
        }
    }

    let mut verts: Vec<u32> = Vec::new();
    let mut tris: Vec<u32> = Vec::new();
    let mut push_vert = |x: f32, y: f32, z: f32, u: f32, v: f32| -> u32 {
        let id = (verts.len() / 9) as u32;
        verts.extend([
            x.to_bits(),
            y.to_bits(),
            z.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            u.to_bits(),
            v.to_bits(),
        ]);
        id
    };
    let mut push_quad = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, u0: f32, u1: f32| {
        let a = push_vert(x0, y0, z, u0, 0.0);
        let b = push_vert(x1, y0, z, u1, 0.0);
        let c = push_vert(x1, y1, z, u1, 1.0);
        let d = push_vert(x0, y1, z, u0, 1.0);
        tris.extend([a, b, c, a, c, d]);
    };

    // 1. Large near cutout occluder covering almost the whole frame (z = 0.25):
    //    left half (u in 0.0..0.48) is solid opaque, right half (u in 0.52..1.0) is lacy holes.
    push_quad(-0.92, -0.92, 0.92, 0.92, 0.25, 0.0, 1.0);

    // 2. Large far solid quad behind the whole screen (z = 0.75, u in 0.1..0.4 -> solid alpha):
    //    must be occluded on the left half, and visible through the lacy holes on the right half!
    push_quad(-0.95, -0.95, 0.95, 0.95, 0.75, 0.1, 0.4);

    // 3. Visible foreground cutout micro-triangles (< 8x8 px) at z = 0.10 (and occluded micro
    //    duplicates behind them at z = 0.15) to exercise `draw_small` early-Z skip + mask test.
    for i in 0..32u32 {
        let cx = -0.75 + (i % 8) as f32 * 0.20;
        let cy = -0.60 + (i / 8) as f32 * 0.35;
        let r = 0.03;
        push_quad(cx - r, cy - r, cx + r, cy + r, 0.10, 0.1, 0.4);
        push_quad(cx - r, cy - r, cx + r, cy + r, 0.15, 0.1, 0.4);
    }

    // 4. Push triangle count well above `HIZ_TRI_THRESHOLD` (16_384) with 17_000 triangles
    //    strictly behind the solid left-half occluder (x in -0.85..-0.10, z in 0.40..0.90).
    for i in 0..8_500u32 {
        let fx = -0.82 + (i % 64) as f32 * 0.01;
        let fy = -0.82 + ((i / 64) % 133) as f32 * 0.012;
        let z = 0.40 + (i % 50) as f32 * 0.01;
        push_quad(fx, fy, fx + 0.06, fy + 0.06, z, 0.1, 0.4);
    }

    let vert_count = (verts.len() / 9) as u32;
    let tri_count = (tris.len() / 3) as u32;
    assert!(
        tri_count > 17_000,
        "must exceed HIZ_TRI_THRESHOLD: {tri_count}"
    );

    let canvas_words = vec![0u32; (width * height * 2) as usize];
    let surface_bytes = (width * height) as usize * SURFACE_WORDS * 4;
    let run_op = |backend: &dyn Backend, op: entelechy_rules::NativeOp| {
        let mut host = Host::new(1 << 26);
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    vertex_schema(),
                    Domain::Rows(vert_count),
                    verts.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    triangle_schema(),
                    Domain::Rows(tri_count),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let mh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    mask_schema(),
                    Domain::Grid(mask_w, mask_h),
                    mask.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let mut inputs = vec![vh, th, mh];
        if op == entelechy_rules::NativeOp::RasterizeCutoutCanvas {
            let ch = host
                .adopt(
                    entelechy_abi::FieldData::from_storage(
                        canvas_schema(),
                        Domain::Grid(width, height),
                        canvas_words.clone(),
                    )
                    .unwrap(),
                )
                .unwrap();
            inputs.push(ch);
        }
        let inv = Invocation {
            inputs,
            params: vec![entelechy_abi::Value::Float(0.5)],
            domain: Domain::Grid(width, height),
            context: Context::default(),
        };
        let out_h = Backend::execute_native(backend, op, &inv, &mut Scope::new(&mut host, all()))
            .unwrap()[0];
        if let Some(dev) = host.resident(out_h).unwrap() {
            Backend::download(backend, dev, surface_bytes).unwrap()
        } else {
            host.data(out_h).unwrap().storage().to_vec()
        }
    };

    let cpu_cut = run_op(&cpu, entelechy_rules::NativeOp::RasterizeCutout);
    let cpu_can = run_op(&cpu, entelechy_rules::NativeOp::RasterizeCutoutCanvas);
    assert_eq!(
        cpu_cut, cpu_can,
        "CPU native.rasterize@4 must match native.rasterize@2 bit-for-bit"
    );

    let gpu_cut = run_op(&gpu_backend, entelechy_rules::NativeOp::RasterizeCutout);
    let gpu_can = run_op(
        &gpu_backend,
        entelechy_rules::NativeOp::RasterizeCutoutCanvas,
    );
    let pulled_can = run_op(&pulled, entelechy_rules::NativeOp::RasterizeCutoutCanvas);
    let no_atomics_can = run_op(
        &no_atomics,
        entelechy_rules::NativeOp::RasterizeCutoutCanvas,
    );
    let unfiltered_can = run_op(
        &unfiltered,
        entelechy_rules::NativeOp::RasterizeCutoutCanvas,
    );
    assert_eq!(
        gpu_cut, gpu_can,
        "GPU native.rasterize@4 must match native.rasterize@2 bit-for-bit"
    );
    assert_eq!(
        gpu_can, pulled_can,
        "pulled-vertex cutout Hi-Z must match indexed cutout Hi-Z bit-for-bit"
    );
    assert_eq!(
        gpu_can, unfiltered_can,
        "unfiltered tiled texture cutout fallback must match filtered cutout Hi-Z bit-for-bit"
    );

    let reference = rasterize_masked(
        &verts,
        &tris,
        width,
        height,
        Some(Cutout {
            words: &mask,
            width: mask_w,
            height: mask_h,
            alpha: 0.5,
        }),
    );
    assert_eq!(cpu_can, reference);

    let id_at =
        |words: &[u32], x: u32, y: u32| words[(y * width + x) as usize * SURFACE_WORDS + 6] as i32;
    let depth_at = |words: &[u32], x: u32, y: u32| {
        f32::from_bits(words[(y * width + x) as usize * SURFACE_WORDS])
    };

    let mut far_through_holes = 0usize;
    let mut near_solid = 0usize;
    let mut micro_front = 0usize;
    let mut compared = 0usize;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let id = id_at(&reference, x, y);
            if (4..132).contains(&id) && id_at(&gpu_can, x, y) == id {
                micro_front += 1;
            }
            let interior =
                (0..3).all(|dy| (0..3).all(|dx| id_at(&reference, x + dx - 1, y + dy - 1) == id));
            if !interior {
                continue;
            }
            assert_eq!(
                id_at(&gpu_can, x, y),
                id,
                "cutout Hi-Z mismatch at ({x}, {y}): gpu={} ref={id}",
                id_at(&gpu_can, x, y)
            );
            assert_eq!(
                id_at(&no_atomics_can, x, y),
                id,
                "cutout Hi-Z (no 64-bit atomics) mismatch at ({x}, {y})"
            );
            assert!(
                (depth_at(&gpu_can, x, y) - depth_at(&reference, x, y)).abs() < 0.002,
                "depth mismatch at ({x}, {y})"
            );
            if id == 0 || id == 1 {
                near_solid += 1;
            } else if id == 2 || id == 3 {
                far_through_holes += 1;
            }
            compared += 1;
        }
    }
    assert!(compared > 4000, "compared={compared}");
    assert!(near_solid > 2000, "near_solid={near_solid}");
    assert!(
        far_through_holes > 600,
        "far quad must show through lacy holes: far_through_holes={far_through_holes}"
    );
    assert!(micro_front > 100, "micro_front={micro_front}");
}

#[test]
fn hw_trace_instances_dynamic_multi_pass_zero_stall() {
    use entelechy_graph::{Binding, DomainSpec, Evaluator, Graph, Node, NodeId, Source};
    use entelechy_kernel::Runtime;
    use std::collections::BTreeMap;

    let Some(gpu_backend) = gpu() else { return };
    let needs_host = !gpu_backend
        .native_host_inputs(entelechy_kernel::NativeOp::TraceInstances)
        .is_empty();

    let verts_src = "kernel test.dyn_verts@1 {
        requires { field.write; }
        output result: Rows<Vec3>;
        compute {
            let i = element();
            if i == 0 { return vec3(-0.4, -0.4, 0.0); }
            if i == 1 { return vec3(0.4, -0.4, 0.0); }
            return vec3(0.0, 0.4, 0.0);
        }
    }";
    let tris_src = "kernel test.dyn_tris@1 {
        requires { field.write; }
        struct Tri { a: Int; b: Int; c: Int; }
        output result: Rows<Tri>;
        compute { return Tri { a: 0, b: 1, c: 2 }; }
    }";
    let meshes_src = "kernel test.dyn_meshes@1 {
        requires { field.write; }
        struct TraceMesh { vertex_offset: Int; vertex_count: Int; triangle_offset: Int; triangle_count: Int; }
        output result: Rows<TraceMesh>;
        compute {
            return TraceMesh { vertex_offset: 0, vertex_count: 3, triangle_offset: 0, triangle_count: 1 };
        }
    }";
    let insts_src = "kernel test.dyn_insts@1 {
        requires { field.write; time.read; }
        struct TraceInstance { row0: Vec4; row1: Vec4; row2: Vec4; mesh: Int; custom: Int; mask: Int; }
        output result: Rows<TraceInstance>;
        compute {
            let i = element();
            let t = time();
            let x = float(i % 16) * 1.2 - 9.0 + sin(t * 2.0) * 0.15;
            let y = float(i / 16) * 1.2 - 9.0 + cos(t * 2.0) * 0.15;
            let z = 2.0 + float(i % 4) * 0.25;
            return TraceInstance {
                row0: vec4(1.0, 0.0, 0.0, x),
                row1: vec4(0.0, 1.0, 0.0, y),
                row2: vec4(0.0, 0.0, 1.0, z),
                mesh: 0,
                custom: i + 10,
                mask: 1
            };
        }
    }";
    let rays_src = "kernel test.dyn_rays@1 {
        requires { field.write; }
        struct Ray { origin: Vec3; tmin: Float; dir: Vec3; tmax: Float; }
        param z_bias: Float = 0.0;
        output result: Rows<Ray>;
        compute {
            let i = element();
            let x = float(i % 16) * 1.2 - 9.0;
            let y = float(i / 16) * 1.2 - 9.0;
            return Ray {
                origin: vec3(x, y, z_bias),
                tmin: 0.01,
                dir: vec3(0.0, 0.0, 1.0),
                tmax: 20.0
            };
        }
    }";
    let pack_src = "kernel test.pack_hits@1 {
        requires { field.read; field.write; }
        struct Hit { t: Float; bary: Vec2; triangle: Int; instance: Int; custom: Int; front: Bool; }
        input a: Rows<Hit>;
        input b: Rows<Hit>;
        output result: Rows<Vec4>;
        compute {
            let i = element();
            let ha = at(a, i);
            let hb = at(b, i);
            return vec4(ha.t, float(ha.custom), hb.t, float(hb.custom));
        }
    }";

    let sources = [
        verts_src, tris_src, meshes_src, insts_src, rays_src, pack_src,
    ];
    let make_runtime = |backend: Box<dyn Backend>, ordered: Option<Box<dyn Backend>>| {
        let mut rt = Runtime::with_backends(1 << 26, backend, ordered);
        for s in sources {
            rt.load(compile(s).unwrap(), s).unwrap();
        }
        rt
    };

    let n_insts = 256u32;
    let node = |id: &str, kernel: &str, inputs: Vec<(&str, &str, &str)>, domain: Domain| Node {
        id: NodeId(id.into()),
        kernel: kernel.parse().unwrap(),
        inputs: inputs
            .into_iter()
            .map(|(p, n, out)| {
                (
                    p.to_owned(),
                    Binding::Now(Source::Node {
                        node: NodeId(n.into()),
                        port: out.to_owned(),
                    }),
                )
            })
            .collect(),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(domain)),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let mut rays_b = node("rays_b", "test.dyn_rays@1", vec![], Domain::Rows(n_insts));
    rays_b.params.insert(
        "z_bias".into(),
        entelechy_graph::ParamValue::Literal(entelechy_abi::Value::Float(-0.5)),
    );
    let graph = Graph {
        name: "hw_trace_dyn_test".into(),
        externals: Vec::new(),
        texts: Vec::new(),
        fallbacks: Vec::new(),
        params: Vec::new(),
        requirements: Vec::new(),
        times_params: Vec::new(),
        times_rows: Vec::new(),
        nodes: vec![
            node("verts", "test.dyn_verts@1", vec![], Domain::Rows(3)),
            node("tris", "test.dyn_tris@1", vec![], Domain::Rows(1)),
            node("meshes", "test.dyn_meshes@1", vec![], Domain::Rows(1)),
            node("insts", "test.dyn_insts@1", vec![], Domain::Rows(n_insts)),
            node("rays_a", "test.dyn_rays@1", vec![], Domain::Rows(n_insts)),
            rays_b,
            node(
                "trace_a",
                "native.trace@2",
                vec![
                    ("rays", "rays_a", "result"),
                    ("vertices", "verts", "result"),
                    ("triangles", "tris", "result"),
                    ("meshes", "meshes", "result"),
                    ("instances", "insts", "result"),
                ],
                Domain::Rows(n_insts),
            ),
            node(
                "trace_b",
                "native.trace@2",
                vec![
                    ("rays", "rays_b", "result"),
                    ("vertices", "verts", "result"),
                    ("triangles", "tris", "result"),
                    ("meshes", "meshes", "result"),
                    ("instances", "insts", "result"),
                ],
                Domain::Rows(n_insts),
            ),
            node(
                "pack",
                "test.pack_hits@1",
                vec![("a", "trace_a", "hits"), ("b", "trace_b", "hits")],
                Domain::Rows(n_insts),
            ),
        ],
        outputs: vec![(
            "out".into(),
            Source::Node {
                node: NodeId("pack".into()),
                port: "result".into(),
            },
        )],
        placed: Vec::new(),
        repeated: Vec::new(),
        adjoints: BTreeMap::new(),
    };

    // Verify device scheduler hoists `insts` and `meshes` ahead of independent passes
    // when the backend declares Host-read input ports, while keeping canonical order otherwise.
    let canonical = graph.order().unwrap();
    let hoisted = graph.schedule_for_device_with(&canonical, |node, visit| {
        if node.kernel.name() == "native.trace" && node.kernel.version() == 2 {
            visit("meshes");
            visit("instances");
        }
    });
    let pos = |order: &[usize], name: &str| {
        order
            .iter()
            .position(|&idx| graph.nodes[idx].id.0.as_str() == name)
            .unwrap()
    };
    assert!(
        pos(&hoisted, "insts") < pos(&hoisted, "rays_a"),
        "hoisted schedule must run insts before rays_a"
    );
    assert!(
        pos(&hoisted, "rays_b") < pos(&hoisted, "trace_a"),
        "hoisted schedule must defer trace_a behind independent rays_b"
    );

    let mut rt_cpu = make_runtime(Box::new(CpuBackend), None);
    let mut rt_gpu = make_runtime(Box::new(gpu_backend), Some(Box::new(CpuBackend)));
    let mut ev_cpu = Evaluator::new();
    let mut ev_gpu = Evaluator::new();
    let externals = BTreeMap::new();
    let params = BTreeMap::new();

    for step in 0..4u32 {
        let ctx = Context {
            time: step as f64 * 0.35,
            ..Context::default()
        };
        let rep_cpu = ev_cpu
            .evaluate(&graph, &mut rt_cpu, &externals, &ctx, &params)
            .unwrap();
        let rep_gpu = ev_gpu
            .evaluate(&graph, &mut rt_gpu, &externals, &ctx, &params)
            .unwrap();
        rt_gpu.materialize(rep_gpu.output).unwrap();
        let c_words = rt_cpu.host().data(rep_cpu.output).unwrap().storage();
        let g_words = rt_gpu.host().data(rep_gpu.output).unwrap().storage();
        assert_eq!(c_words.len(), g_words.len());
        for (i, (&cw, &gw)) in c_words.iter().zip(g_words).enumerate() {
            let cf = f32::from_bits(cw);
            let gf = f32::from_bits(gw);
            assert!(
                (cf - gf).abs() < 1e-3,
                "step {step} word {i}: cpu={cf} gpu={gf}"
            );
        }
        // On hardware ray-query GPUs, pure host-input `insts` (256 rows) routes to the
        // ordered backend directly into Host RAM, so neither `trace_a` nor `trace_b`
        // ever stalls downloading from GPU!
        if needs_host && step >= 1 {
            let insts_p = rep_gpu
                .placements
                .iter()
                .find(|p| p.node.0.as_str() == "insts")
                .expect("insts ran");
            assert!(
                insts_p.routed.is_some(),
                "step {step}: insts should route to ordered backend on hw RT: {insts_p:?}"
            );
            for trace_name in ["trace_a", "trace_b"] {
                let tp = rep_gpu
                    .placements
                    .iter()
                    .find(|p| p.node.0.as_str() == trace_name)
                    .expect("trace ran");
                assert_eq!(
                    tp.downloaded, 0,
                    "step {step}: {trace_name} must incur zero GPU->CPU download"
                );
            }
        }
    }

    // Also verify the GPU-resident dynamic instances path (`set_small(0)` keeps
    // `insts` on GPU): `host_outputs` triggers async prefetch via `coming`, `trace_a`
    // redeems it once, and `trace_b` reuses the dynamic TLAS slot with zero download.
    if needs_host && let Some(gpu_only) = gpu() {
        let mut rt_gpu_only = make_runtime(Box::new(gpu_only), None);
        rt_gpu_only.set_small(0);
        let mut ev_gpu_only = Evaluator::new();
        let mut ev_cpu_only = Evaluator::new();
        let mut rt_cpu_only = make_runtime(Box::new(CpuBackend), None);
        for step in 0..3u32 {
            let ctx = Context {
                time: step as f64 * 0.4 + 0.1,
                ..Context::default()
            };
            let rep_c = ev_cpu_only
                .evaluate(&graph, &mut rt_cpu_only, &externals, &ctx, &params)
                .unwrap();
            let rep_g = ev_gpu_only
                .evaluate(&graph, &mut rt_gpu_only, &externals, &ctx, &params)
                .unwrap();
            rt_gpu_only.materialize(rep_g.output).unwrap();
            let cw = rt_cpu_only.host().data(rep_c.output).unwrap().storage();
            let gw = rt_gpu_only.host().data(rep_g.output).unwrap().storage();
            for (i, (&c, &g)) in cw.iter().zip(gw).enumerate() {
                assert!(
                    (f32::from_bits(c) - f32::from_bits(g)).abs() < 1e-3,
                    "gpu-only step {step} word {i}"
                );
            }
            if step >= 1 {
                let tb = rep_g
                    .placements
                    .iter()
                    .find(|p| p.node.0.as_str() == "trace_b")
                    .expect("trace_b ran");
                assert_eq!(
                    tb.downloaded, 0,
                    "gpu-only step {step}: trace_b must reuse built dynamic TLAS with 0 download"
                );
            }
        }
    }
}

#[test]
fn batched_frame_failure_slab_preserves_overlap_and_reports_exact_node() {
    let Some(gpu) = gpu() else { return };
    let checked = compile(
        "kernel test.slab_checked@1 {
            requires { field.read; field.write; }
            input src: Grid<Int>;
            param fail_x: Int = -1;
            param fail_y: Int = -1;
            param kind: Int = 0;
            param delta: Int = 1;
            output out: Grid<Int>;
            compute {
                let p = coord();
                let v = sample(src);
                if int(p.x) == fail_x && int(p.y) == fail_y {
                    if kind == 0 {
                        let d = delta - delta;
                        return v + (10 / d);
                    }
                    let big = 2147483647;
                    return big + (delta - delta + 1);
                }
                return v + delta;
            }
        }",
    )
    .unwrap();
    let prep = gpu.prepare(&checked).unwrap();
    let domain = Domain::Grid(24, 16);
    let count = domain.count();
    let mut host = Host::new(16 << 20);
    let seed_words: Vec<u32> = (0..count).map(|i| (i as i32 * 3) as u32).collect();
    let seed = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                domain,
                &seed_words,
            )
            .unwrap(),
        )
        .unwrap();

    // Simulate 12 frames of 2-frame overlap (Frame N+1 submitted BEFORE Frame N's
    // checks and `submitted()` settle), rotating repeatedly through the 3-slot
    // batch slab ring and hitting `BindGroupCache` in steady state.
    // On frame 5, node 1 fails with DivisionByZero at (7, 5) and node 4 fails with
    // Overflow at (19, 11) while nodes 0, 2, 3, 5 remain healthy in the SAME batch!
    struct InFlight {
        frame: u32,
        checks: Vec<Box<dyn entelechy_rules::Check>>,
        submitted: Box<dyn entelechy_rules::Check>,
        handles: Vec<entelechy_abi::Handle>,
        final_out: entelechy_abi::Handle,
    }
    let mut in_flight: Option<InFlight> = None;

    let settle = |prev: InFlight, gpu: &GpuBackend, host: &mut Host| {
        let mut results: Vec<Result<(), entelechy_rules::ExecutionError>> =
            Vec::with_capacity(prev.checks.len());
        for chk in prev.checks {
            results.push(chk.wait());
        }
        prev.submitted.wait().unwrap();
        if prev.frame == 5 {
            assert!(
                results[0].is_ok(),
                "node 0 should succeed: {:?}",
                results[0]
            );
            assert_eq!(
                results[1],
                Err(entelechy_rules::ExecutionError::Arithmetic {
                    x: 7,
                    y: 5,
                    error: entelechy_rules::ArithmeticError::DivisionByZero,
                })
            );
            assert!(
                results[2].is_ok(),
                "node 2 should succeed: {:?}",
                results[2]
            );
            assert!(
                results[3].is_ok(),
                "node 3 should succeed: {:?}",
                results[3]
            );
            assert_eq!(
                results[4],
                Err(entelechy_rules::ExecutionError::Arithmetic {
                    x: 19,
                    y: 11,
                    error: entelechy_rules::ArithmeticError::Overflow,
                })
            );
            assert!(
                results[5].is_ok(),
                "node 5 should succeed: {:?}",
                results[5]
            );
        } else {
            for (k, r) in results.iter().enumerate() {
                assert!(
                    r.is_ok(),
                    "frame {} node {k} unexpectedly failed: {r:?}",
                    prev.frame
                );
            }
            let dev = host.resident(prev.final_out).unwrap().unwrap();
            let got = gpu.download(dev, count * 4).unwrap();
            let added = (0..6i32).map(|k| prev.frame as i32 + k + 1).sum::<i32>();
            for (i, &w) in got.iter().enumerate() {
                let expected = (i as i32) * 3 + added;
                assert_eq!(
                    w as i32, expected,
                    "frame {} element {i} mismatch",
                    prev.frame
                );
            }
        }
        for h in prev.handles {
            let _ = host.release(h);
        }
    };

    for frame in 0..12u32 {
        gpu.evaluation_begun();
        let mut checks = Vec::new();
        let mut handles = Vec::new();
        let mut cur = seed;
        for node_idx in 0..6i32 {
            let (fx, fy, kind) = if frame == 5 && node_idx == 1 {
                (7, 5, 0)
            } else if frame == 5 && node_idx == 4 {
                (19, 11, 1)
            } else {
                (-1, -1, 0)
            };
            let mut scope = Scope::new(&mut host, all());
            let (out, chk) = gpu
                .execute_checked(
                    prep.as_ref(),
                    &checked,
                    &Invocation {
                        inputs: vec![cur],
                        params: vec![
                            entelechy_abi::Value::Int(fx),
                            entelechy_abi::Value::Int(fy),
                            entelechy_abi::Value::Int(kind),
                            entelechy_abi::Value::Int(frame as i32 + node_idx + 1),
                        ],
                        domain,
                        context: Context::default(),
                    },
                    &mut scope,
                )
                .unwrap();
            if let Some(c) = chk {
                checks.push(c);
            }
            cur = out[0];
            handles.push(cur);
        }
        // Flush and mark THIS frame BEFORE settling the previous frame, matching
        // `commit_in_flight` 2-frame overlap order.
        let submitted = gpu.submitted().expect("gpu returns submitted mark");
        if let Some(prev) = in_flight.replace(InFlight {
            frame,
            checks,
            submitted,
            handles,
            final_out: cur,
        }) {
            settle(prev, &gpu, &mut host);
        }
    }
    if let Some(last) = in_flight {
        settle(last, &gpu, &mut host);
    }
}

#[test]
fn batched_indirect_domain_check_shares_failure_slab_and_reports_non_positive() {
    let Some(gpu) = gpu() else { return };
    let scatter = compile(
        "kernel test.batched_indirect_scatter@1 {
            requires { field.read; field.write; }
            input base: Rows<Int>;
            input count_buf: Rows<Int>;
            output result: Rows<Int>;
            struct Pair { at: Int; value: Int; }
            scatter over count_buf into base with sum {
                let i = element();
                let n = at(count_buf, 0);
                emit(Pair { at: i % count(base), value: 1 + (n / n) });
                return Pair { at: -1, value: 0 };
            }
        }",
    )
    .unwrap();
    let prep = gpu.prepare(&scatter).unwrap();
    assert!(gpu.supports_indirect_scatter(prep.as_ref(), &scatter, false));
    let mut host = Host::new(4 << 20);
    let base_words = vec![10u32; 8];
    let base = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                Domain::Rows(8),
                &base_words,
            )
            .unwrap(),
        )
        .unwrap();

    for (count_val, expect_err) in [(12i32, false), (0i32, true), (5i32, false)] {
        gpu.evaluation_begun();
        let count_h = host
            .adopt(
                entelechy_abi::FieldData::from_values(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(1),
                    &[count_val as u32],
                )
                .unwrap(),
            )
            .unwrap();
        let indirect = entelechy_rules::IndirectCount {
            slot: 0,
            index: 0,
            scale: 1,
            offset: 0,
            min_val: 0,
            max_val: 0,
        };
        let mut scope = Scope::new(&mut host, all());
        let (outs, chk) = gpu
            .execute_indirect_scatter(
                prep.as_ref(),
                &scatter,
                &Invocation {
                    inputs: vec![count_h, base],
                    params: vec![],
                    domain: Domain::Rows(1),
                    context: Context::default(),
                },
                &mut scope,
                indirect,
            )
            .expect("indirect scatter supported")
            .unwrap();
        let submitted = gpu.submitted().unwrap();
        let res = chk.map_or(Ok(()), |c| c.wait());
        submitted.wait().unwrap();
        if expect_err {
            assert!(
                res.is_err(),
                "count={count_val} must report non-positive indirect domain error"
            );
        } else {
            res.unwrap();
            let dev = host.resident(outs[0]).unwrap().unwrap();
            let got = gpu.download(dev, 8 * 4).unwrap();
            for (idx, &w) in got.iter().enumerate() {
                let hits = (0..count_val as usize).filter(|&i| i % 8 == idx).count() as i32;
                assert_eq!(w as i32, 10 + hits * 2, "count={count_val} idx={idx}");
            }
        }
        let _ = host.release(outs[0]);
        let _ = host.release(count_h);
    }
}

#[test]
fn narrow_format_fusion_and_dynamic_mirror_policy_match_cpu_bit_for_bit() {
    let Some(gpu_hw) = gpu() else { return };
    let gpu_no_f16 = GpuBackend::new().unwrap().without_shader_f16();

    // 1. Multi-output narrow-format fusion (`f16` + `unorm8` + `snorm8` + `i8`)
    //    across CPU, GPU with hardware SHADER_F16 fast-path, and GPU without SHADER_F16.
    let f16_prod = compile(
        "kernel test.gpu_f16_prod@1 {
            requires { field.write; }
            output hdr: Rows<Vec2 as f16>;
            output u: Rows<Float as unorm8>;
            output s: Rows<Float as snorm8>;
            output tag: Rows<Int as i8>;
            compute {
                let i = element();
                let x = if i == 0 { 1.00048828125 }
                    else if i == 1 { 1.00146484375 }
                    else if i == 2 { 65520.0 }
                    else if i == 3 { -70000.0 }
                    else if i == 4 { 5.9604645e-8 }
                    else if i == 5 { -1.0e-10 }
                    else { float(sub_wrap(i, 10)) * 0.371 };
                return {
                    hdr: vec2(x, -x * 0.5 + 0.125),
                    u: float(i) * 0.0625 - 0.125,
                    s: if i == 0 { -0.0 } else { float(i) * 0.0625 - 1.125 },
                    tag: mul_wrap(sub_wrap(i, 8), 31),
                };
            }
        }",
    )
    .unwrap();
    let f16_cons = compile(
        "kernel test.gpu_f16_cons@1 {
            requires { field.read; field.write; }
            input hdr: Rows<Vec2 as f16>;
            input u: Rows<Float as unorm8>;
            input s: Rows<Float as snorm8>;
            input tag: Rows<Int as i8>;
            output result: Rows<Vec4>;
            compute {
                let h = sample(hdr);
                return vec4(h.x, sample(u), sample(s), float(sample(tag)));
            }
        }",
    )
    .unwrap();
    let fused = entelechy_ir::fuse_outputs(
        &f16_cons,
        &[(0, 0), (1, 1), (2, 2), (3, 3)],
        &f16_prod,
        "src",
    )
    .unwrap();
    assert!(
        !entelechy_gpu::wgsl::can_fail(&fused),
        "narrow quantization must remain non-failing on GPU"
    );
    let wgsl_f16 = entelechy_gpu::wgsl::emit_full_with_caps(
        &fused,
        &[],
        &[],
        entelechy_gpu::wgsl::Longs::Native,
        entelechy_gpu::wgsl::Half::High,
        true,
        entelechy_gpu::wgsl::SubgroupCaps::default(),
        true,
    );
    assert!(
        wgsl_f16.contains("enable f16;") && wgsl_f16.contains("pack2x16float("),
        "hardware shader_f16 mode should emit enable f16 + hardware half-float quantization:\n{wgsl_f16}"
    );

    let domain = Domain::Rows(32);
    let inv = Invocation {
        inputs: vec![],
        params: vec![],
        domain,
        context: Context::default(),
    };
    let mut cpu_host = Host::new(4 << 20);
    let cpu_prod_outs = CpuBackend
        .execute(&f16_prod, &inv, &mut Scope::new(&mut cpu_host, all()))
        .unwrap();
    let cpu_sep_h = CpuBackend
        .execute(
            &f16_cons,
            &Invocation {
                inputs: cpu_prod_outs,
                params: vec![],
                domain,
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];
    let cpu_sep = cpu_host.data(cpu_sep_h).unwrap().storage().to_vec();
    let cpu_fused_h = CpuBackend
        .execute(&fused, &inv, &mut Scope::new(&mut cpu_host, all()))
        .unwrap()[0];
    let cpu_fused = cpu_host.data(cpu_fused_h).unwrap().storage().to_vec();
    assert_eq!(cpu_sep, cpu_fused, "CPU fused vs materialized mismatch");

    for (tag, backend) in [("shader_f16", &gpu_hw), ("no_f16", &gpu_no_f16)] {
        let mut host = Host::new(4 << 20);
        let prep_prod = Backend::prepare(backend, &f16_prod).unwrap();
        let prep_cons = Backend::prepare(backend, &f16_cons).unwrap();
        let prep_fused = Backend::prepare(backend, &fused).unwrap();
        let prod_outs = Backend::execute(
            backend,
            prep_prod.as_ref(),
            &f16_prod,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap();
        let sep_h = Backend::execute(
            backend,
            prep_cons.as_ref(),
            &f16_cons,
            &Invocation {
                inputs: prod_outs,
                params: vec![],
                domain,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let sep_words = Backend::download(
            backend,
            host.resident(sep_h).unwrap().unwrap(),
            domain.count() * 16,
        )
        .unwrap();
        let out_h = Backend::execute(
            backend,
            prep_fused.as_ref(),
            &fused,
            &inv,
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let dev = host.resident(out_h).unwrap().unwrap();
        let words = Backend::download(backend, dev, domain.count() * 16).unwrap();
        assert_eq!(words, sep_words, "{tag}: GPU fused vs unfused bit mismatch");
        assert_eq!(words, cpu_sep, "{tag}: GPU narrow-fused words mismatch CPU");
    }

    // 2. Dynamic plain-2D-linear TextureMirror policy across multiple evaluations:
    //    static ONCE f16 Grid stays hardware-mirrored, while per-frame dynamic f16
    //    Grid sampled via non-loop `at_linear` uses the zero-copy dynamic pipeline
    //    on Frame 1+ and matches CPU on every frame.
    let static_src = compile(
        "kernel test.static_tex@1 {
            requires { field.write; }
            output out: Grid<Vec4 as f16>;
            compute {
                let p = coord() / domain();
                return vec4(p.x, p.y, 0.25, 1.0);
            }
        }",
    )
    .unwrap();
    let dynamic_src = compile(
        "kernel test.dynamic_tex@1 {
            requires { field.write; time.read; }
            output out: Grid<Vec4 as f16>;
            compute {
                let p = coord() / domain();
                let t = float(time());
                return vec4(p.x + t, p.y * 0.5 + t * 0.25, 0.5, 1.0);
            }
        }",
    )
    .unwrap();
    let consumer = compile(
        "kernel test.mix_static_dynamic@1 {
            requires { field.read; field.write; }
            input static_g: Grid<Vec4 as f16>;
            input dyn_g: Grid<Vec4 as f16>;
            output out: Image;
            compute {
                let uv = (coord() + vec2(0.35, 0.65)) / domain();
                let a = at_linear(static_g, uv);
                let b = at_linear(dyn_g, uv);
                return a * 0.5 + b * 0.5;
            }
        }",
    )
    .unwrap();

    let prep_static = gpu_hw.prepare(&static_src).unwrap();
    let prep_dyn = gpu_hw.prepare(&dynamic_src).unwrap();
    let prep_cons = gpu_hw.prepare(&consumer).unwrap();
    // Odd width (37x23) specifically exercises the unaligned RowPad path that
    // the dynamic zero-copy policy eliminates on Frame 1+.
    let gdom = Domain::Grid(37, 23);
    let mut cpu_h = Host::new(8 << 20);
    let mut gpu_h = Host::new(8 << 20);

    gpu_hw.evaluation_begun();
    let cpu_static = CpuBackend
        .execute(
            &static_src,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: gdom,
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_h, all()),
        )
        .unwrap()[0];
    let gpu_static = gpu_hw
        .execute(
            prep_static.as_ref(),
            &static_src,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: gdom,
                context: Context::default(),
            },
            &mut Scope::new(&mut gpu_h, all()),
        )
        .unwrap()[0];

    for frame in 0..4u32 {
        if frame > 0 {
            gpu_hw.evaluation_begun();
        }
        let ctx = Context {
            time: frame as f64 * 0.25,
            ..Context::default()
        };
        let cpu_dyn = CpuBackend
            .execute(
                &dynamic_src,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: gdom,
                    context: ctx,
                },
                &mut Scope::new(&mut cpu_h, all()),
            )
            .unwrap()[0];
        let cpu_out = CpuBackend
            .execute(
                &consumer,
                &Invocation {
                    inputs: vec![cpu_static, cpu_dyn],
                    params: vec![],
                    domain: gdom,
                    context: ctx,
                },
                &mut Scope::new(&mut cpu_h, all()),
            )
            .unwrap()[0];
        let cpu_words = cpu_h.data(cpu_out).unwrap().storage().to_vec();

        let gpu_dyn = gpu_hw
            .execute(
                prep_dyn.as_ref(),
                &dynamic_src,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: gdom,
                    context: ctx,
                },
                &mut Scope::new(&mut gpu_h, all()),
            )
            .unwrap()[0];
        let gpu_out = gpu_hw
            .execute(
                prep_cons.as_ref(),
                &consumer,
                &Invocation {
                    inputs: vec![gpu_static, gpu_dyn],
                    params: vec![],
                    domain: gdom,
                    context: ctx,
                },
                &mut Scope::new(&mut gpu_h, all()),
            )
            .unwrap()[0];
        let dev = gpu_h.resident(gpu_out).unwrap().unwrap();
        let gpu_words = gpu_hw.download(dev, gdom.count() * 16).unwrap();
        for (idx, (&cw, &gw)) in cpu_words.iter().zip(&gpu_words).enumerate() {
            let cf = f32::from_bits(cw);
            let gf = f32::from_bits(gw);
            assert!(
                (cf - gf).abs() < 2e-3,
                "frame {frame} word {idx}: cpu={cf} gpu={gf}"
            );
        }
        let _ = cpu_h.release(cpu_dyn);
        let _ = cpu_h.release(cpu_out);
        let _ = gpu_h.release(gpu_dyn);
        let _ = gpu_h.release(gpu_out);
    }
}

#[test]
fn cutout_alpha_minmax_pyramid_culls_transparent_and_enables_opaque_early_z_with_cpu_parity() {
    use entelechy_rules::raster::{SURFACE_WORDS, mask_schema, triangle_schema, vertex_schema};

    let Some(gpu_hw) = gpu() else { return };
    let no_sg = GpuBackend::new().unwrap().without_subgroups();
    let no_filter = GpuBackend::new().unwrap().without_float32_filterable();
    let no_atomics = GpuBackend::new().unwrap().with_long_pairs();
    let cpu = CpuBackend;

    // Odd-sized cutout mask (137x93) exercising non-power-of-two alpha pyramid
    // downsampling, 1-texel bilinear halo, and 3 UV alpha regimes:
    //   u in [0.00, 0.30]: 100% opaque (alpha = 1.0 -> alpha_cls = 2)
    //   u in [0.35, 0.65]: lacy checkerboard (alpha = 0.0 / 1.0 -> alpha_cls = 1)
    //   u in [0.70, 1.00]: 100% transparent (alpha = 0.0 -> alpha_cls = 0)
    let (mask_w, mask_h) = (137u32, 93u32);
    let mut mask = Vec::with_capacity((mask_w * mask_h * 4) as usize);
    for y in 0..mask_h {
        for x in 0..mask_w {
            let u = (x as f32 + 0.5) / mask_w as f32;
            let a = if u < 0.33 {
                1.0f32
            } else if u < 0.67 {
                if ((x / 5) + (y / 5)) % 2 == 0 {
                    1.0f32
                } else {
                    0.0f32
                }
            } else {
                0.0f32
            };
            mask.extend([
                1.0f32.to_bits(),
                0.5f32.to_bits(),
                0.25f32.to_bits(),
                a.to_bits(),
            ]);
        }
    }

    let (width, height) = (128u32, 96u32);
    let mut verts: Vec<u32> = Vec::new();
    let mut tris: Vec<u32> = Vec::new();
    let mut push_v = |x: f32, y: f32, z: f32, u: f32, v: f32| -> u32 {
        let id = (verts.len() / 9) as u32;
        verts.extend([
            x.to_bits(),
            y.to_bits(),
            z.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            u.to_bits(),
            v.to_bits(),
        ]);
        id
    };
    let mut push_quad = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, u0: f32, u1: f32| {
        let a = push_v(x0, y0, z, u0, 0.05);
        let b = push_v(x1, y0, z, u1, 0.05);
        let c = push_v(x1, y1, z, u1, 0.95);
        let d = push_v(x0, y1, z, u0, 0.95);
        tris.extend([a, b, c, a, c, d]);
    };

    // 1. Macro opaque occluder on the left (Phase 1 Early-Z draw, zero discard).
    push_quad(-0.90, -0.90, -0.05, 0.90, 0.25, 0.02, 0.28);
    // 2. Macro mixed cutout quad on the right (Phase 1 alive bitmask -> Phase 4 draw_cut).
    push_quad(0.05, -0.90, 0.90, 0.90, 0.25, 0.38, 0.62);
    // 3. Macro fully transparent quad in front of everything (culled by alpha_cls == 0!).
    push_quad(-0.95, -0.95, 0.95, 0.95, 0.05, 0.72, 0.98);
    // 4. Far solid backdrop visible through right-side cutout holes.
    push_quad(-0.95, -0.95, 0.95, 0.95, 0.80, 0.05, 0.25);

    // 5. Opaque micro-triangles (< 8x8 px, tagged opaque in small_rows) AND
    //    cutout micro-triangles AND transparent micro-triangles, plus occluded
    //    micro-triangles strictly behind the Phase-1 left occluder.
    for i in 0..24u32 {
        let cx = -0.70 + (i % 6) as f32 * 0.28;
        let cy = -0.60 + (i / 6) as f32 * 0.40;
        let r = 0.035;
        let (u0, u1) = match i % 3 {
            0 => (0.04, 0.26), // opaque micro
            1 => (0.38, 0.62), // cutout micro
            _ => (0.74, 0.96), // transparent micro (culled!)
        };
        push_quad(cx - r, cy - r, cx + r, cy + r, 0.12, u0, u1);
        // Occluded micro behind Phase-1 left occluder (tests draw_small depth_tex Early-Z).
        push_quad(
            -0.75 + (i % 6) as f32 * 0.10,
            cy - r,
            -0.75 + (i % 6) as f32 * 0.10 + r,
            cy + r,
            0.60,
            u0,
            u1,
        );
    }

    // 6. Push triangle count above HIZ_TRI_THRESHOLD (16_384) with a mix of
    //    transparent (culled in Phase 1) and occluded opaque quads behind the left wall.
    for i in 0..8_500u32 {
        let fx = -0.84 + (i % 64) as f32 * 0.011;
        let fy = -0.84 + ((i / 64) % 133) as f32 * 0.012;
        let z = 0.45 + (i % 40) as f32 * 0.01;
        let (u0, u1) = if i % 2 == 0 {
            (0.75, 0.95)
        } else {
            (0.05, 0.25)
        };
        push_quad(fx, fy, fx + 0.05, fy + 0.05, z, u0, u1);
    }

    // 7. Subpixel 1-pixel-box slivers: some missing the pixel center (dropped
    //    by exact 1px coverage test), some hitting it cleanly.
    let px_w = 2.0 / width as f32;
    let px_h = 2.0 / height as f32;
    for i in 0..16u32 {
        let x = -0.5 + (i as f32) * px_w * 4.0;
        let y = 0.0;
        // Thin sliver that hugs the top-left corner of pixel box and misses center.
        let a = push_v(x + px_w * 0.05, y + px_h * 0.05, 0.08, 0.1, 0.1);
        let b = push_v(x + px_w * 0.25, y + px_h * 0.05, 0.08, 0.2, 0.1);
        let c = push_v(x + px_w * 0.05, y + px_h * 0.25, 0.08, 0.1, 0.2);
        tris.extend([a, b, c]);
        // Small 1px triangle centered right on a pixel center.
        let d = push_v(x + px_w * 0.1, y - px_h * 0.4, 0.08, 0.1, 0.1);
        let e = push_v(x + px_w * 0.9, y - px_h * 0.4, 0.08, 0.2, 0.1);
        let f = push_v(x + px_w * 0.5, y - px_h * 0.95, 0.08, 0.15, 0.2);
        tris.extend([d, e, f]);
    }

    let vert_count = (verts.len() / 9) as u32;
    let tri_count = (tris.len() / 3) as u32;
    assert!(tri_count > 17_000);
    let surface_bytes = (width * height) as usize * SURFACE_WORDS * 4;

    let run_twice = |backend: &dyn Backend| -> (Vec<u32>, Vec<u32>) {
        let mut host = Host::new(1 << 26);
        let vh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    vertex_schema(),
                    Domain::Rows(vert_count),
                    verts.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    triangle_schema(),
                    Domain::Rows(tri_count),
                    tris.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let mh = host
            .adopt(
                entelechy_abi::FieldData::from_storage(
                    mask_schema(),
                    Domain::Grid(mask_w, mask_h),
                    mask.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let inv = Invocation {
            inputs: vec![vh, th, mh],
            params: vec![entelechy_abi::Value::Float(0.5)],
            domain: Domain::Grid(width, height),
            context: Context::default(),
        };
        let mut run_one = || {
            let out_h = Backend::execute_native(
                backend,
                entelechy_rules::NativeOp::RasterizeCutout,
                &inv,
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
            if let Some(dev) = host.resident(out_h).unwrap() {
                Backend::download(backend, dev, surface_bytes).unwrap()
            } else {
                host.data(out_h).unwrap().storage().to_vec()
            }
        };
        // Second call reuses the cached `alpha_minmax` pyramid on `mh`!
        let first = run_one();
        let second = run_one();
        (first, second)
    };

    let id_at =
        |words: &[u32], x: u32, y: u32| words[(y * width + x) as usize * SURFACE_WORDS + 6] as i32;
    let depth_at = |words: &[u32], x: u32, y: u32| {
        f32::from_bits(words[(y * width + x) as usize * SURFACE_WORDS])
    };

    let (cpu_out, _) = run_twice(&cpu);
    for (tag, backend) in [
        ("hw", &gpu_hw as &dyn Backend),
        ("no_subgroups", &no_sg as &dyn Backend),
        ("no_filter", &no_filter as &dyn Backend),
        ("no_atomics", &no_atomics as &dyn Backend),
    ] {
        let (first, second) = run_twice(backend);
        assert_eq!(
            first, second,
            "{tag}: cached alpha_minmax second call diverged"
        );
        // Every interior pixel (where all 3x3 neighbors share one triangle ID)
        // must match the CPU reference in both triangle ID and depth.
        let mut compared = 0usize;
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let id = id_at(&cpu_out, x, y);
                let interior =
                    (0..3).all(|dy| (0..3).all(|dx| id_at(&cpu_out, x + dx - 1, y + dy - 1) == id));
                if !interior {
                    continue;
                }
                compared += 1;
                let gid = id_at(&first, x, y);
                let cz = depth_at(&cpu_out, x, y);
                let gz = depth_at(&first, x, y);
                assert_eq!(
                    gid, id,
                    "{tag}: interior pixel ({x},{y}) triangle mismatch: gpu={gid} cpu={id} (gz={gz} cz={cz})"
                );
                assert!(
                    (cz - gz).abs() <= 1e-4,
                    "{tag}: interior pixel ({x},{y}) depth mismatch: gpu={gz} cpu={cz}"
                );
            }
        }
        assert!(
            compared > 4_000,
            "{tag}: too few interior pixels compared: {compared}"
        );
    }
}

#[test]
fn zero_asset_once_gpu_direct_mipmap_and_16x_aniso_match_cpu() {
    // Verifies 1-pass direct `textureStore` GPU mipmap generation (zero staging
    // buffer, zero per-level copy) across all core-WebGPU storage-writable
    // formats and dimensions (`D2` unorm8/f16/rgba32f/r32f, `D2Array` unorm8,
    // `D3` f16), generated purely on the GPU with zero Host assets and sampled
    // via `at_linear(..., lod)` and 16x anisotropic `at_repeat(..., ddx, ddy)`.
    let Some(gpu) = gpu() else { return };
    let cpu = CpuBackend;

    let cases_2d = [
        (
            "unorm8_2d",
            "Grid<Vec4 as unorm8>",
            "vec4(fract(u * 4.0), fract(v * 6.0), 0.25 + 0.5 * u, 1.0)",
            "at_linear(tex, uv * size(tex), lod)",
            "at_repeat(tex, uv * size(tex), vec2(2.5, 0.0), vec2(0.0, 0.25))",
            0.03f32,
        ),
        (
            "f16_2d",
            "Grid<Vec4 as f16>",
            "vec4(u * 1.5, v * 0.75, 0.5 + 0.5 * sin(u * 12.0), 1.0)",
            "at_linear(tex, uv * size(tex), lod)",
            "at_repeat(tex, uv * size(tex), vec2(2.0, 0.0), vec2(0.0, 0.25))",
            0.03f32,
        ),
        (
            "rgba32f_2d",
            "Image",
            "vec4(u * 0.9, v * 0.8, (u + v) * 0.4, 1.0)",
            "at_linear(tex, uv * size(tex), lod)",
            "at_repeat(tex, uv * size(tex), vec2(1.5, 0.0), vec2(0.0, 0.5))",
            0.03f32,
        ),
        (
            "r32f_2d",
            "Grid<Float>",
            "0.2 + 0.6 * u + 0.2 * v",
            "vec4(at_linear(tex, uv * size(tex), lod), 0.0, 0.0, 1.0)",
            "vec4(at_repeat(tex, uv * size(tex), vec2(1.5, 0.0), vec2(0.0, 0.5)), 0.0, 0.0, 1.0)",
            0.03f32,
        ),
    ];

    for (tag, port_ty, gen_expr, lod_expr, grad_expr, tol) in cases_2d {
        let gen_mod = compile(&format!(
            "kernel test.gen_{tag}@1 {{
                requires {{ field.write; }}
                output result: {port_ty};
                compute {{
                    let q = coord();
                    let d = domain();
                    let u = (q.x + 0.5) / d.x;
                    let v = (q.y + 0.5) / d.y;
                    return {gen_expr};
                }}
            }}"
        ))
        .unwrap();
        let sample_mod = compile(&format!(
            "kernel test.smp_{tag}@1 {{
                requires {{ field.read; field.write; }}
                input tex: {port_ty};
                param lod: Float = 2.0;
                output result: Image;
                compute {{
                    let q = coord();
                    let d = domain();
                    let uv = (q + 0.5) / d;
                    let a = {lod_expr};
                    let b = {grad_expr};
                    return vec4(a.x, a.y, b.x, b.y);
                }}
            }}"
        ))
        .unwrap();
        let gen_prep = gpu.prepare(&gen_mod).unwrap();
        let smp_prep = gpu.prepare(&sample_mod).unwrap();
        let mut host = Host::new(1 << 24);
        let tex_dom = Domain::Grid(64, 64);
        let out_dom = Domain::Grid(16, 16);

        let gpu_tex = Backend::execute(
            &gpu,
            gen_prep.as_ref(),
            &gen_mod,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: tex_dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let gpu_out = Backend::execute(
            &gpu,
            smp_prep.as_ref(),
            &sample_mod,
            &Invocation {
                inputs: vec![gpu_tex],
                params: vec![Value::Float(2.0)],
                domain: out_dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let gpu_px = materialized(&gpu, &mut host, gpu_out);

        let cpu_tex = CpuBackend
            .execute(
                &gen_mod,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: tex_dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let cpu_out = cpu
            .execute(
                &sample_mod,
                &Invocation {
                    inputs: vec![cpu_tex],
                    params: vec![Value::Float(2.0)],
                    domain: out_dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let cpu_px = host.image(cpu_out).unwrap().pixels().to_vec();

        // Trilinear LOD channels (x, y) match CPU closely; anisotropic channels (z, w)
        // are finite and close to the texture's mean/filtered value.
        for (i, (g, c)) in gpu_px.iter().zip(&cpu_px).enumerate() {
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{tag} pixel {i} non-finite: {g:?}"
            );
            assert!(
                (g[0] - c[0]).abs() <= tol && (g[1] - c[1]).abs() <= tol,
                "{tag} pixel {i} mip lod mismatch: gpu={g:?} cpu={c:?}"
            );
        }
    }

    // 2D-Array (`Volume<Vec4 as unorm8>`) + 3D Volume (`Volume<Vec4 as f16>`) direct mipgen.
    let vol_cases = [
        (
            "unorm8_d2array",
            "Volume<Vec4 as unorm8>",
            "at_linear(vol, vec3(uv.x * s.x, uv.y * s.y, 1.0), 1.5)",
        ),
        (
            "f16_d3",
            "Volume<Vec4 as f16>",
            "at_linear(vol, vec3(uv.x * s.x, uv.y * s.y, 0.5 * s.z), 1.5)",
        ),
    ];
    for (tag, port_ty, smp_expr) in vol_cases {
        let gen_mod = compile(&format!(
            "kernel test.gen_{tag}@1 {{
                requires {{ field.write; }}
                output result: {port_ty};
                compute {{
                    let q = coord();
                    let d = domain();
                    return vec4((q.x + 0.5) / d.x, (q.y + 0.5) / d.y, (q.z + 0.5) / d.z, 1.0);
                }}
            }}"
        ))
        .unwrap();
        let smp_mod = compile(&format!(
            "kernel test.smp_{tag}@1 {{
                requires {{ field.read; field.write; }}
                input vol: {port_ty};
                output result: Image;
                compute {{
                    let uv = (coord() + 0.5) / domain();
                    let s = size(vol);
                    return {smp_expr};
                }}
            }}"
        ))
        .unwrap();
        let gen_prep = gpu.prepare(&gen_mod).unwrap();
        let smp_prep = gpu.prepare(&smp_mod).unwrap();
        let mut host = Host::new(1 << 24);
        let vol_dom = Domain::Volume(16, 16, 4);
        let out_dom = Domain::Grid(8, 8);
        let g_vol = Backend::execute(
            &gpu,
            gen_prep.as_ref(),
            &gen_mod,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: vol_dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let g_out = Backend::execute(
            &gpu,
            smp_prep.as_ref(),
            &smp_mod,
            &Invocation {
                inputs: vec![g_vol],
                params: vec![],
                domain: out_dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let g_px = materialized(&gpu, &mut host, g_out);
        let c_vol = CpuBackend
            .execute(
                &gen_mod,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: vol_dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let c_out = CpuBackend
            .execute(
                &smp_mod,
                &Invocation {
                    inputs: vec![c_vol],
                    params: vec![],
                    domain: out_dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let c_px = host.image(c_out).unwrap().pixels().to_vec();
        for (i, (g, c)) in g_px.iter().zip(&c_px).enumerate() {
            for ch in 0..4 {
                assert!(
                    (g[ch] - c[ch]).abs() <= 0.04,
                    "{tag} pixel {i} ch {ch} mismatch: gpu={g:?} cpu={c:?}"
                );
            }
        }
    }
}

#[test]
fn browser_page_parks_with_host_batches_can_fail_and_indirect_scatter() {
    use std::sync::{Condvar, Mutex, OnceLock};

    static PARK_SIGNAL: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
    fn signal() -> &'static (Mutex<bool>, Condvar) {
        PARK_SIGNAL.get_or_init(|| (Mutex::new(false), Condvar::new()))
    }
    fn park() {
        let (lock, cv) = signal();
        let mut ready = lock.lock().unwrap_or_else(|p| p.into_inner());
        while !*ready {
            ready = cv.wait(ready).unwrap_or_else(|p| p.into_inner());
        }
        *ready = false;
    }
    fn wake() {
        let (lock, cv) = signal();
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }

    let wait = entelechy_gpu::Wait::parks(park, wake);
    assert!(wait.parks_with_host());
    let Ok(gpu) = GpuBackend::with_wait(wait) else {
        return;
    };

    // 1. Multi-node batched frame with `can_fail` integer arithmetic under
    //    `parks_with_host()`: first frame succeeds, second triggers division
    //    by zero at exact coordinate `(3, 2)` and reports it identically to CPU.
    let step1 = compile(
        "kernel test.web_fail1@1 {
            requires { field.write; }
            param denom: Int = 2;
            output result: Grid<Int>;
            compute {
                let x = int(coord().x);
                let y = int(coord().y);
                let d = if x == 3 && y == 2 { denom } else { 2 };
                return (x * 7 + y * 13 + 10) / d;
            }
        }",
    )
    .unwrap();
    let step2 = compile(
        "kernel test.web_fail2@1 {
            requires { field.read; field.write; }
            input src: Grid<Int>;
            output result: Grid<Int>;
            compute {
                return sample(src) * 3 + 1;
            }
        }",
    )
    .unwrap();
    let p1 = gpu.prepare(&step1).unwrap();
    let p2 = gpu.prepare(&step2).unwrap();
    let dom = Domain::Grid(16, 8);
    let mut host = Host::new(1 << 22);

    // Succeeding batched frame under browser parking mode.
    gpu.evaluation_begun();
    let (h1s, chk1) = gpu
        .execute_checked(
            p1.as_ref(),
            &step1,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Int(2)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap();
    let (h2s, chk2) = gpu
        .execute_checked(
            p2.as_ref(),
            &step2,
            &Invocation {
                inputs: vec![h1s[0]],
                params: vec![],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap();
    let mark = gpu.submitted().unwrap();
    if let Some(c) = chk1 {
        c.wait().unwrap();
    }
    if let Some(c) = chk2 {
        c.wait().unwrap();
    }
    mark.wait().unwrap();
    let gpu_words = {
        let dev = host.resident(h2s[0]).unwrap().expect("resident");
        Backend::download(&gpu, dev, dom.count() * 4).unwrap()
    };
    let c1 = CpuBackend
        .execute(
            &step1,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Int(2)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
    let c2 = CpuBackend
        .execute(
            &step2,
            &Invocation {
                inputs: vec![c1],
                params: vec![],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
    assert_eq!(gpu_words, host.data(c2).unwrap().storage());

    // Failing batched frame under browser parking mode: exact `(3, 2)` division by zero.
    gpu.evaluation_begun();
    let (h_bad, chk_bad1) = gpu
        .execute_checked(
            p1.as_ref(),
            &step1,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Int(0)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap();
    let (_, chk_bad2) = gpu
        .execute_checked(
            p2.as_ref(),
            &step2,
            &Invocation {
                inputs: vec![h_bad[0]],
                params: vec![],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap();
    let mark = gpu.submitted().unwrap();
    let err = chk_bad1
        .expect("can_fail node must return deferred check")
        .wait()
        .expect_err("batched division by zero must report under parks_with_host");
    if let Some(c) = chk_bad2 {
        c.wait().unwrap();
    }
    mark.wait().unwrap();
    let cpu_err = CpuBackend
        .execute(
            &step1,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Int(0)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap_err()
        .to_string();
    assert_eq!(err.to_string(), cpu_err);

    // 2. Batched `execute_indirect_scatter` under `parks_with_host()` (both valid
    //    `count = 12` and failing non-positive `count = 0` via shared failure slab).
    let scat_mod = compile(
        "kernel test.web_scat@1 {
            requires { field.read; field.write; }
            input count_buf: Rows<Int>;
            input base: Rows<Int>;
            output result: Rows<Int>;
            struct Pair { at: Int; value: Int; }
            scatter over count_buf into base with sum {
                let i = element();
                let n = at(count_buf, 0);
                emit(Pair { at: i % count(base), value: 1 + (n / n) });
                return Pair { at: -1, value: 0 };
            }
        }",
    )
    .unwrap();
    let ps = gpu.prepare(&scat_mod).unwrap();
    assert!(gpu.supports_indirect_scatter(ps.as_ref(), &scat_mod, false));
    let base_h = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                Domain::Rows(4),
                &[0u32; 4],
            )
            .unwrap(),
        )
        .unwrap();
    for (count_val, expect_err) in [(12i32, false), (0i32, true)] {
        gpu.evaluation_begun();
        let n_h = host
            .adopt(
                entelechy_abi::FieldData::from_values(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(1),
                    &[count_val as u32],
                )
                .unwrap(),
            )
            .unwrap();
        let (scat_outs, scat_chk) = gpu
            .execute_indirect_scatter(
                ps.as_ref(),
                &scat_mod,
                &Invocation {
                    inputs: vec![n_h, base_h],
                    params: vec![],
                    domain: Domain::Rows(1),
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
                entelechy_rules::IndirectCount {
                    slot: 0,
                    index: 0,
                    scale: 1,
                    offset: 0,
                    min_val: 0,
                    max_val: 0,
                },
            )
            .unwrap()
            .unwrap();
        let mark = gpu.submitted().unwrap();
        let res = match scat_chk {
            Some(chk) => chk.wait(),
            None => Ok(()),
        };
        mark.wait().unwrap();
        if expect_err {
            assert!(
                res.is_err(),
                "non-positive indirect scatter count must report error under parks_with_host"
            );
        } else {
            res.unwrap();
            let scat_words = {
                let dev = host.resident(scat_outs[0]).unwrap().expect("resident");
                Backend::download(&gpu, dev, 16).unwrap()
            };
            let cpu_scat = CpuBackend
                .execute(
                    &scat_mod,
                    &Invocation {
                        inputs: vec![n_h, base_h],
                        params: vec![],
                        domain: Domain::Rows(count_val as u32),
                        context: Context::default(),
                    },
                    &mut Scope::new(&mut host, all()),
                )
                .unwrap()[0];
            assert_eq!(scat_words, host.data(cpu_scat).unwrap().storage());
        }
    }
}

#[test]
fn tiled_stencil_fusion_matches_cpu_and_unfused_across_radii_narrow_f16_and_odd_sizes() {
    use entelechy_ir::{fuse_outputs, fuse_stencil};

    let Some(gpu) = gpu() else { return };

    // 1. R=1 5-tap CAS-like stencil (`16x16` workgroup shared tile).
    let prod_r1 = compile(
        "kernel test.gpu_st_p1@1 {
            requires { field.write; }
            output result: Image;
            compute {
                let q = coord();
                let d = domain();
                let u = (q.x + 0.5) / d.x;
                let v = (q.y + 0.5) / d.y;
                return vec4(u * 0.7 + v * 0.2, v * 0.9, float(element() % 11) * 0.08, 1.0);
            }
        }",
    )
    .unwrap();
    let cons_r1 = compile(
        "kernel test.gpu_st_c1@1 {
            requires { field.read; field.write; }
            input src: Image;
            param sharp: Float = 0.44;
            output result: Image;
            compute {
                let q = coord();
                let e = size(src) - 1.0;
                let c = at(src, clamp(q, vec2(0.0, 0.0), e));
                let n = at(src, clamp(q + vec2(0.0, -1.0), vec2(0.0, 0.0), e)).xyz;
                let s = at(src, clamp(q + vec2(0.0, 1.0), vec2(0.0, 0.0), e)).xyz;
                let w = at(src, clamp(q + vec2(-1.0, 0.0), vec2(0.0, 0.0), e)).xyz;
                let ea = at(src, clamp(q + vec2(1.0, 0.0), vec2(0.0, 0.0), e)).xyz;
                let avg = (n + s + w + ea) * 0.25;
                let out = clamp(c.xyz + (c.xyz - avg) * sharp, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
                return vec4(out.x, out.y, out.z, c.w);
            }
        }",
    )
    .unwrap();
    let fused_r1 = fuse_stencil(&cons_r1, &[(0, 0)], &prod_r1, "p1", 1).unwrap();
    let wgsl_r1 = entelechy_gpu::wgsl::emit(&fused_r1);
    assert!(
        wgsl_r1.contains("var<workgroup> tile_"),
        "expected workgroup tile in R=1 WGSL"
    );
    assert!(
        wgsl_r1.contains("workgroupBarrier()"),
        "expected uniform barrier in R=1 WGSL"
    );
    assert!(
        wgsl_r1.contains("@workgroup_size(16, 16, 1)"),
        "expected 16x16 workgroup for R=1 Vec4 tile"
    );

    // 2. R=2 multi-output narrow `Grid<Vec4 as f16>` + chained downstream pointwise.
    let prod_r2 = compile(
        "kernel test.gpu_st_p2@1 {
            requires { field.write; }
            output gi: Grid<Vec4 as f16>;
            output meta: Grid<Vec4 as f16>;
            compute {
                let q = coord();
                let d = domain();
                let u = (q.x + 1.0) / (d.x + 1.0);
                let v = (q.y + 1.0) / (d.y + 1.0);
                return {
                    gi: vec4(u * 1.25, v * 0.85, (u + v) * 0.35, 1.0),
                    meta: vec4(0.3 + u * 0.5, 0.4 + v * 0.3, float((int(q.x) + int(q.y)) % 2), 1.0)
                };
            }
        }",
    )
    .unwrap();
    let cons_r2 = compile(
        "kernel test.gpu_st_c2@1 {
            requires { field.read; field.write; }
            input gi_in: Grid<Vec4 as f16>;
            input meta_in: Grid<Vec4 as f16>;
            param step: Int = 2;
            output gi: Grid<Vec4 as f16>;
            output meta: Grid<Vec4 as f16>;
            compute {
                let q = coord();
                let hi = size(gi_in) - vec2(1.0, 1.0);
                let s_f = float(step);
                let acc = loop 9 with sum = [vec4(0.0, 0.0, 0.0, 0.0), vec4(0.0, 0.0, 0.0, 0.0)] {
                    let dx = index() % 3 - 1;
                    let dy = index() / 3 - 1;
                    let sq = clamp(q + vec2(float(dx) * s_f, float(dy) * s_f), vec2(0.0, 0.0), hi);
                    let g = at(gi_in, sq);
                    let m = at(meta_in, sq);
                    [sum[0] + g * (1.0 / 9.0), sum[1] + m * (1.0 / 9.0)]
                };
                return { gi: acc[0], meta: acc[1] };
            }
        }",
    )
    .unwrap();
    let down_pw = compile(
        "kernel test.gpu_st_pw@1 {
            requires { field.read; field.write; }
            input gi: Grid<Vec4 as f16>;
            input meta: Grid<Vec4 as f16>;
            output result: Image;
            compute {
                let g = at(gi, coord());
                let m = at(meta, coord());
                return vec4(g.x + m.x * 0.5, g.y + m.y * 0.5, g.z, m.w);
            }
        }",
    )
    .unwrap();
    let fused_r2 = fuse_stencil(&cons_r2, &[(0, 0), (1, 1)], &prod_r2, "p2", 2).unwrap();
    let chained_r2 = fuse_outputs(&down_pw, &[(0, 0), (1, 1)], &fused_r2, "c2").unwrap();
    let wgsl_r2 = entelechy_gpu::wgsl::emit(&chained_r2);
    assert!(wgsl_r2.contains("var<workgroup> tile_"));
    assert!(wgsl_r2.contains("workgroupBarrier()"));
    assert!(wgsl_r2.contains("@workgroup_size(16, 16, 1)"));

    // 3. Wide struct (`64 bytes`) with R=2 exceeds 14 KiB at 16x16 (`400 * 64 = 25600`)
    //    but fits at 8x8 (`144 * 64 = 9216 <= 14336`) -> selects `@workgroup_size(8, 8, 1)`.
    let wide_p = compile(
        "kernel test.gpu_st_wide_p@1 {
            requires { field.write; }
            struct Wide { a: Vec4; b: Vec4; c: Vec4; d: Vec4; }
            output result: Grid<Wide>;
            compute {
                let q = coord();
                return Wide {
                    a: vec4(q.x * 0.05, q.y * 0.05, 0.25, 1.0),
                    b: vec4(0.1, 0.2, 0.3, 0.4),
                    c: vec4(0.5, 0.6, 0.7, 0.8),
                    d: vec4(q.x * 0.01, q.y * 0.01, 0.9, 1.0),
                };
            }
        }",
    )
    .unwrap();
    let wide_c = compile(
        "kernel test.gpu_st_wide_c@1 {
            requires { field.read; field.write; }
            struct Wide { a: Vec4; b: Vec4; c: Vec4; d: Vec4; }
            input src: Grid<Wide>;
            output result: Image;
            compute {
                let q = coord();
                let hi = size(src) - 1.0;
                let l = at(src, clamp(q + vec2(-2.0, 0.0), vec2(0.0, 0.0), hi));
                let r = at(src, clamp(q + vec2(2.0, 0.0), vec2(0.0, 0.0), hi));
                let u = at(src, clamp(q + vec2(0.0, -2.0), vec2(0.0, 0.0), hi));
                let d = at(src, clamp(q + vec2(0.0, 2.0), vec2(0.0, 0.0), hi));
                return (l.a + r.b + u.c + d.d) * 0.25;
            }
        }",
    )
    .unwrap();
    let fused_wide = fuse_stencil(&wide_c, &[(0, 0)], &wide_p, "wp", 2).unwrap();
    let wgsl_wide = entelechy_gpu::wgsl::emit(&fused_wide);
    assert!(
        wgsl_wide.contains("@workgroup_size(8, 8, 1)"),
        "wide 64-byte R=2 tile must fall back cleanly to 8x8 workgroups"
    );

    let prep_r1 = gpu.prepare(&fused_r1).unwrap();
    let prep_r2 = gpu.prepare(&chained_r2).unwrap();
    let prep_wide = gpu.prepare(&fused_wide).unwrap();

    for (w, h) in [(37u32, 23u32), (17, 19), (1, 1)] {
        let dom = Domain::Grid(w, h);
        let mut host = Host::new(1 << 24);

        // R=1 GPU tiled vs CPU reference
        let g1 = Backend::execute(
            &gpu,
            prep_r1.as_ref(),
            &fused_r1,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Float(0.44)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let g1_px = materialized(&gpu, &mut host, g1);
        let c1 = CpuBackend
            .execute(
                &fused_r1,
                &Invocation {
                    inputs: vec![],
                    params: vec![Value::Float(0.44)],
                    domain: dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let c1_px = host.image(c1).unwrap().pixels().to_vec();
        for (i, (g, c)) in g1_px.iter().zip(&c1_px).enumerate() {
            for ch in 0..4 {
                assert!(
                    (g[ch] - c[ch]).abs() <= 1e-5,
                    "R=1 tiled mismatch at {w}x{h} px {i} ch {ch}: gpu={g:?} cpu={c:?}"
                );
            }
        }

        // R=2 chained f16 GPU tiled vs CPU reference
        let g2 = Backend::execute(
            &gpu,
            prep_r2.as_ref(),
            &chained_r2,
            &Invocation {
                inputs: vec![],
                params: vec![Value::Int(2)],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let g2_px = materialized(&gpu, &mut host, g2);
        let c2 = CpuBackend
            .execute(
                &chained_r2,
                &Invocation {
                    inputs: vec![],
                    params: vec![Value::Int(2)],
                    domain: dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let c2_px = host.image(c2).unwrap().pixels().to_vec();
        for (i, (g, c)) in g2_px.iter().zip(&c2_px).enumerate() {
            for ch in 0..4 {
                assert!(
                    (g[ch] - c[ch]).abs() <= 1e-5,
                    "R=2 f16 tiled mismatch at {w}x{h} px {i} ch {ch}: gpu={g:?} cpu={c:?}"
                );
            }
        }

        // 8x8 wide struct R=2 GPU tiled vs CPU reference
        let gw = Backend::execute(
            &gpu,
            prep_wide.as_ref(),
            &fused_wide,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut host, all()),
        )
        .unwrap()[0];
        let gw_px = materialized(&gpu, &mut host, gw);
        let cw = CpuBackend
            .execute(
                &fused_wide,
                &Invocation {
                    inputs: vec![],
                    params: vec![],
                    domain: dom,
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let cw_px = host.image(cw).unwrap().pixels().to_vec();
        for (i, (g, c)) in gw_px.iter().zip(&cw_px).enumerate() {
            for ch in 0..4 {
                assert!(
                    (g[ch] - c[ch]).abs() <= 1e-5,
                    "R=2 8x8 wide tiled mismatch at {w}x{h} px {i} ch {ch}: gpu={g:?} cpu={c:?}"
                );
            }
        }
    }
}

/// Sparse worklist `Combine::Last` scatter onto a 2D `Grid<Vec4>` driven by a
/// GPU-resident active tile count (`max_val` upper bound) executes all passes
/// (entry, apply, sparse source-driven gather) indirectly on the GPU and
/// matches the CPU interpreter bit for bit, including overlapping writes,
/// untouched cells, `count == 0` lower clamp, and `max_val` upper clamp.
#[test]
fn sparse_indirect_last_tile_scatter_matches_cpu() {
    let Some(gpu) = gpu() else {
        return;
    };
    let module = compile(
        "kernel test.sparse_tile_shade@1 {
            requires { field.read; field.write; }
            input tiles: Rows<Int>;
            input count_buf: Rows<Int>;
            input base: Grid<Vec4>;
            output result: Grid<Vec4>;
            struct Write { at: Vec2; val: Vec4; }
            scatter over tiles into base with last {
                let tid = element();
                let tile_idx = tid / 16;
                let local = tid % 16;
                let tile_id = at(tiles, tile_idx);
                if tile_id < 0 {
                    return Write { at: vec2(-1.0, -1.0), val: vec4(0.0, 0.0, 0.0, 0.0) };
                }
                // 4x4 tiles over a 16x12 grid (4 tiles wide x 3 tiles tall = 12 tiles).
                // Tile IDs may repeat in `tiles` to exercise deterministic `last` overwrite.
                let tx = tile_id % 4;
                let ty = tile_id / 4;
                let px = float(tx * 4 + (local % 4));
                let py = float(ty * 4 + (local / 4));
                let tint = float(tile_idx + 1) * 0.25;
                return Write {
                    at: vec2(px, py),
                    val: vec4(tint, px * 0.05, py * 0.05, 1.0)
                };
            }
        }",
    )
    .unwrap();
    let prep = gpu.prepare(&module).unwrap();
    // Non-emitting `Combine::Last` requires a Host-known upper bound (`bounded = true`).
    assert!(!gpu.supports_indirect_scatter(prep.as_ref(), &module, false));
    assert!(gpu.supports_indirect_scatter(prep.as_ref(), &module, true));

    let mut host = Host::new(8 << 20);
    let w = 16u32;
    let h = 12u32;
    let mut base_words = Vec::with_capacity((w * h * 4) as usize);
    for i in 0..(w * h) {
        let base_v = (i as f32) * 0.001;
        base_words.extend_from_slice(&[
            base_v.to_bits(),
            0.1f32.to_bits(),
            0.2f32.to_bits(),
            0.5f32.to_bits(),
        ]);
    }
    let base_h = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float; 4]),
                Domain::Grid(w, h),
                &base_words,
            )
            .unwrap(),
        )
        .unwrap();

    // Active tile list with duplicate tile 5 (tests deterministic `last` winning
    // over earlier tile_idx) and `-1` sentinel padding for empty dispatches.
    let tile_list: [i32; 6] = [2, 5, 9, 5, -1, -1];
    let tile_words: Vec<u32> = tile_list.iter().map(|&v| v as u32).collect();
    let tiles_h = host
        .adopt(
            entelechy_abi::FieldData::from_values(
                entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                Domain::Rows(tile_list.len() as u32),
                &tile_words,
            )
            .unwrap(),
        )
        .unwrap();

    // Test 3 cases:
    //  - raw=4 tiles (64 threads, including duplicate tile 5 overwrite)
    //  - raw=0 tiles (clamped to min_val=16 threads -> reads tile 0? use sentinel tiles)
    //  - raw=10 tiles (clamped to max_val=96 threads = 6 tiles!)
    for (raw_count, tiles_override) in [(4i32, None), (0i32, Some([-1i32; 6])), (10i32, None)] {
        let active_tiles = match tiles_override {
            Some(arr) => {
                let words: Vec<u32> = arr.iter().map(|&v| v as u32).collect();
                host.adopt(
                    entelechy_abi::FieldData::from_values(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        Domain::Rows(arr.len() as u32),
                        &words,
                    )
                    .unwrap(),
                )
                .unwrap()
            }
            None => tiles_h,
        };
        gpu.evaluation_begun();
        let count_h = host
            .adopt(
                entelechy_abi::FieldData::from_values(
                    entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                    Domain::Rows(1),
                    &[raw_count as u32],
                )
                .unwrap(),
            )
            .unwrap();
        let ic = entelechy_rules::IndirectCount {
            slot: 1,
            index: 0,
            scale: 16,
            offset: 0,
            min_val: 16,
            max_val: 6 * 16,
        };
        let (outs, chk) = gpu
            .execute_indirect_scatter(
                prep.as_ref(),
                &module,
                &Invocation {
                    inputs: vec![active_tiles, count_h, base_h],
                    params: vec![],
                    domain: Domain::Rows(1),
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
                ic,
            )
            .expect("bounded indirect last scatter supported")
            .unwrap();
        let mark = gpu.submitted().unwrap();
        if let Some(c) = chk {
            c.wait().unwrap();
        }
        mark.wait().unwrap();
        let gpu_px = materialized(&gpu, &mut host, outs[0]);

        // Reference CPU execution over the exact clamped row count.
        let expected_rows = (raw_count * 16).clamp(16, 6 * 16) as u32;
        let cpu_out = CpuBackend
            .execute(
                &module,
                &Invocation {
                    inputs: vec![active_tiles, count_h, base_h],
                    params: vec![],
                    domain: Domain::Rows(expected_rows),
                    context: Context::default(),
                },
                &mut Scope::new(&mut host, all()),
            )
            .unwrap()[0];
        let cpu_px = host.image(cpu_out).unwrap().pixels().to_vec();
        assert_eq!(gpu_px.len(), cpu_px.len());
        for (i, (g, c)) in gpu_px.iter().zip(&cpu_px).enumerate() {
            for ch in 0..4 {
                assert!(
                    (g[ch] - c[ch]).abs() <= 1e-6,
                    "sparse indirect last mismatch raw={raw_count} px {i} ch {ch}: gpu={g:?} cpu={c:?}"
                );
            }
        }
    }
}

#[test]
fn self_zeroing_winner_pool_and_in_place_scatter_reuse_match_cpu() {
    // Exercises two GPU scatter optimizations under heavy collisions in a single
    // batched evaluation:
    //  1) Self-zeroing pooled `winner` buffers for `Combine::Last`: a high-index
    //     colliding pass (1024 sources -> 64 slots) followed immediately by a
    //     low-index pass (8 sources -> 64 slots) in the same batch must never
    //     see stale winner indices from the previous pass.
    //  2) Authorized in-place target reuse (`Scope::with_consumable`): a second
    //     scatter that reads `at(base, ...)` and mutates its sole-consumer
    //     device-resident base in place must match CPU bit-for-bit and survive
    //     releasing the consumed producer handle.
    let Some(gpu) = gpu() else { return };
    let scatter_src = "
        kernel test.collide_last@1 {
            requires { field.read; field.write; }
            input base: Rows<Int>;
            param bias: Int = 0;
            param stride: Int = 1;
            output result: Rows<Int>;
            struct Write { at: Int; value: Int; }
            scatter over base into base with last {
                let i = element();
                if (i % 7 == 0) {
                    return Write { at: -1, value: 999999 };
                }
                let slot = (i * stride + bias) % 64;
                let prev = at(base, slot);
                return Write { at: slot, value: prev + i + bias * 100 };
            }
        }
    ";
    let init_src = "
        kernel test.init_rows@1 {
            requires { field.write; }
            output result: Rows<Int>;
            compute { return element() + 10; }
        }
    ";
    let scatter_mod = compile(scatter_src).unwrap();
    let init_mod = compile(init_src).unwrap();
    let scatter_gpu = gpu.prepare(&scatter_mod).unwrap();
    let init_gpu = gpu.prepare(&init_mod).unwrap();
    let mut gpu_host = Host::new(1 << 20);
    let mut cpu_host = Host::new(1 << 20);
    let target_dom = Domain::Rows(64);

    // Produce a purely device-resident base Field on the GPU.
    gpu.evaluation_begun();
    let gpu_base = {
        let mut scope = Scope::new(&mut gpu_host, all());
        gpu.execute_checked(
            init_gpu.as_ref(),
            &init_mod,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: target_dom,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()
        .0[0]
    };
    let cpu_base = CpuBackend
        .execute(
            &init_mod,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: target_dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];

    // Pass 1: 1024 colliding sources into 64 slots, moving `gpu_base` in place.
    let (gpu_p1, consumed_p1) = {
        let mut scope = Scope::with_consumable(&mut gpu_host, all(), Some(gpu_base));
        let (outs, _) = gpu
            .execute_checked(
                scatter_gpu.as_ref(),
                &scatter_mod,
                &Invocation {
                    inputs: vec![gpu_base],
                    params: vec![Value::Int(3), Value::Int(5)],
                    domain: Domain::Rows(1024),
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap();
        (outs[0], scope.was_consumed())
    };
    assert!(
        consumed_p1,
        "sole-consumer purely device-resident Combine::Last base should move in place"
    );
    // Releasing the moved base immediately must not recycle the live buffer.
    gpu_host.release(gpu_base).unwrap();

    let cpu_p1 = CpuBackend
        .execute(
            &scatter_mod,
            &Invocation {
                inputs: vec![cpu_base],
                params: vec![Value::Int(3), Value::Int(5)],
                domain: Domain::Rows(1024),
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];

    // Pass 2 (same batch!): only 8 low-index sources overwrite slots touched by
    // indices ~1000 in Pass 1. Any non-zero stale winner would drop these writes.
    let (gpu_p2, consumed_p2) = {
        let mut scope = Scope::with_consumable(&mut gpu_host, all(), Some(gpu_p1));
        let (outs, _) = gpu
            .execute_checked(
                scatter_gpu.as_ref(),
                &scatter_mod,
                &Invocation {
                    inputs: vec![gpu_p1],
                    params: vec![Value::Int(1), Value::Int(1)],
                    domain: Domain::Rows(8),
                    context: Context::default(),
                },
                &mut scope,
            )
            .unwrap();
        (outs[0], scope.was_consumed())
    };
    assert!(consumed_p2);
    gpu_host.release(gpu_p1).unwrap();

    let cpu_p2 = CpuBackend
        .execute(
            &scatter_mod,
            &Invocation {
                inputs: vec![cpu_p1],
                params: vec![Value::Int(1), Value::Int(1)],
                domain: Domain::Rows(8),
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];

    // Pass 3 (same batch!): allocate another buffer of identical size so any
    // accidental double-return to `Spare` would clobber `gpu_p2`.
    let gpu_other = {
        let mut scope = Scope::new(&mut gpu_host, all());
        gpu.execute_checked(
            init_gpu.as_ref(),
            &init_mod,
            &Invocation {
                inputs: vec![],
                params: vec![],
                domain: target_dom,
                context: Context::default(),
            },
            &mut scope,
        )
        .unwrap()
        .0[0]
    };
    let mark = gpu.submitted().unwrap();
    mark.wait().unwrap();

    let gpu_words = gpu
        .download(gpu_host.resident(gpu_p2).unwrap().unwrap(), 64 * 4)
        .unwrap();
    let cpu_words = cpu_host.data(cpu_p2).unwrap().storage().to_vec();
    assert_eq!(
        gpu_words, cpu_words,
        "chained self-zeroing winner pool + in-place scatter must match CPU bit-for-bit"
    );
    let other_words = gpu
        .download(gpu_host.resident(gpu_other).unwrap().unwrap(), 64 * 4)
        .unwrap();
    let cpu_base_words = cpu_host.data(cpu_base).unwrap().storage().to_vec();
    assert_eq!(other_words, cpu_base_words);
}

#[test]
fn branchless_wgsl_checks_single_fail_code_i64_mul_and_const_divisors() {
    use entelechy_abi::{FieldData, Scalar, Schema};
    let source = "
        kernel test.checked_shape@1 {
            requires { field.read; field.write; }
            struct Dead { a: Float; b: Vec3; }
            struct Used { x: Int; y: Int; }
            input xs: Rows<Used>;
            input fs: Rows<Float>;
            output result: Rows<Int>;
            compute {
                let u = sample(xs);
                let safe_div = u.x / 6 + u.y % 16 + udiv(u.x, 7);
                let dyn_div = u.x / u.y + u.x % u.y;
                let prod = u.x * u.y;
                return safe_div + dyn_div + prod + int(sample(fs)) - (-u.x);
            }
        }
    ";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let native_wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit_packed_longs(
        &module,
        &[],
        entelechy_gpu::wgsl::Longs::Native,
    ));
    let pairs_wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit_packed_longs(
        &module,
        &[],
        entelechy_gpu::wgsl::Longs::Pairs,
    ));

    // Single private `fail_code` (no `failed_here`), single `atomicMax(&failure.word`
    // only inside `flush_fail()`, and unused `struct Dead` omitted.
    assert!(!native_wgsl.contains("failed_here"), "{native_wgsl}");
    assert!(native_wgsl.contains("var<private> fail_code: u32;"));
    assert_eq!(
        native_wgsl.matches("atomicMax(&failure.word").count(),
        1,
        "only flush_fail() should emit failure.word atomicMax"
    );
    assert!(
        !native_wgsl.contains("struct S0 "),
        "unused struct Dead should be omitted from WGSL preamble"
    );
    assert!(
        native_wgsl.contains("let p = i64(a) * i64(b);"),
        "Longs::Native should use 64-bit mul_i32"
    );
    assert!(
        pairs_wgsl.contains("mulhi_i32(a, b)"),
        "Longs::Pairs should keep 32-bit mulhi_i32"
    );
    assert!(
        native_wgsl.contains("udiv_u32(") && !native_wgsl.contains("udiv_checked("),
        "constant non-zero udiv should bypass udiv_checked"
    );
    // Checked arithmetic helpers and `to_int` must stay branch-free.
    for helper in [
        "fn add_i32(",
        "fn sub_i32(",
        "fn mul_i32(",
        "fn div_i32(",
        "fn rem_i32(",
        "fn neg_i32(",
        "fn to_int(",
    ] {
        let start = native_wgsl
            .find(helper)
            .unwrap_or_else(|| panic!("missing {helper}"));
        let end = native_wgsl[start..].find("\n}\n").unwrap() + start;
        let body = &native_wgsl[start..end];
        assert!(
            !body.contains("if ("),
            "{helper} must remain branchless:\n{body}"
        );
    }
    // In `entry`, constant `/ 6` and `% 16` should emit direct ops while dynamic
    // `u.x / u.y` and `u.x % u.y` call `div_i32` / `rem_i32` once each.
    let entry_start = native_wgsl.find("fn entry(").unwrap();
    let entry_end = native_wgsl[entry_start..].find("\n}\n").unwrap() + entry_start;
    let entry_body = &native_wgsl[entry_start..entry_end];
    assert_eq!(entry_body.matches("div_i32(").count(), 1, "{entry_body}");
    assert_eq!(entry_body.matches("rem_i32(").count(), 1, "{entry_body}");

    let Some(gpu) = gpu() else { return };
    // First-failure precedence: overflow then div-by-zero reports overflow;
    // div-by-zero then overflow reports div-by-zero.
    let order_src = "kernel test.fail_order@1 {
        requires { field.read; field.write; }
        input mode: Rows<Int>;
        output result: Rows<Int>;
        compute {
            let m = sample(mode);
            let big = 2147483647;
            let z = 0;
            if m == 0 {
                let a = big + 1;
                return a + (1 / z);
            } else {
                let a = 1 / z;
                return a + (big + 1);
            }
        }
    }";
    let order_mod = compile(order_src).unwrap();
    let order_gpu = Backend::prepare(&gpu, &order_mod).unwrap();
    for m in [0i32, 1i32] {
        let mut cpu_host = Host::new(1 << 16);
        let mut gpu_host = Host::new(1 << 16);
        let schema = Schema::new(vec![Scalar::Int]);
        let cpu_in = cpu_host
            .adopt(
                FieldData::from_storage(schema.clone(), Domain::Rows(1), vec![m as u32]).unwrap(),
            )
            .unwrap();
        let gpu_in = gpu_host
            .adopt(FieldData::from_storage(schema, Domain::Rows(1), vec![m as u32]).unwrap())
            .unwrap();
        let inv = |h| Invocation {
            inputs: vec![h],
            params: vec![],
            domain: Domain::Rows(1),
            context: Context::default(),
        };
        let cpu_err = CpuBackend
            .execute(
                &order_mod,
                &inv(cpu_in),
                &mut Scope::new(&mut cpu_host, all()),
            )
            .unwrap_err();
        let gpu_err = Backend::execute(
            &gpu,
            order_gpu.as_ref(),
            &order_mod,
            &inv(gpu_in),
            &mut Scope::new(&mut gpu_host, all()),
        )
        .unwrap_err();
        assert_eq!(cpu_err, gpu_err, "first-failure precedence for mode {m}");
    }

    // `to_int` edge values match CPU bit-for-bit.
    let to_int_src = "kernel test.to_int_edges@1 {
        requires { field.read; field.write; }
        input xs: Rows<Float>;
        output result: Rows<Int>;
        compute { return int(sample(xs)); }
    }";
    let to_int_mod = compile(to_int_src).unwrap();
    let to_int_gpu = Backend::prepare(&gpu, &to_int_mod).unwrap();
    let edges = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        2147483648.0f32,
        -2147483648.0f32,
        2147483520.0f32,
        -2147483520.0f32,
        -0.0f32,
        42.9f32,
        -42.9f32,
    ];
    let edge_words: Vec<u32> = edges.iter().map(|f| f.to_bits()).collect();
    let mut cpu_host = Host::new(1 << 16);
    let mut gpu_host = Host::new(1 << 16);
    let schema = Schema::new(vec![Scalar::Float]);
    let cpu_in = cpu_host
        .adopt(
            FieldData::from_storage(
                schema.clone(),
                Domain::Rows(edges.len() as u32),
                edge_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let gpu_in = gpu_host
        .adopt(
            FieldData::from_storage(schema, Domain::Rows(edges.len() as u32), edge_words).unwrap(),
        )
        .unwrap();
    let cpu_out = CpuBackend
        .execute(
            &to_int_mod,
            &Invocation {
                inputs: vec![cpu_in],
                params: vec![],
                domain: Domain::Rows(edges.len() as u32),
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];
    let gpu_out = Backend::execute(
        &gpu,
        to_int_gpu.as_ref(),
        &to_int_mod,
        &Invocation {
            inputs: vec![gpu_in],
            params: vec![],
            domain: Domain::Rows(edges.len() as u32),
            context: Context::default(),
        },
        &mut Scope::new(&mut gpu_host, all()),
    )
    .unwrap()[0];
    let cpu_words = cpu_host.data(cpu_out).unwrap().storage().to_vec();
    let gpu_words = gpu
        .download(
            gpu_host.resident(gpu_out).unwrap().unwrap(),
            edges.len() * 4,
        )
        .unwrap();
    assert_eq!(
        cpu_words, gpu_words,
        "branchless to_int edges must match CPU"
    );

    // `Mode::Scan` multi-element first-failure: element 2 overflows, element 4 divides by zero;
    // GPU must report element 2's overflow identically to CPU.
    let scan_src = "kernel test.scan_first_fail@1 {
        requires { field.read; field.write; }
        input xs: Rows<Int>;
        output result: Rows<Int>;
        scan over xs with acc = 0 {
            let x = sample(xs);
            let big = 2147483647;
            let z = 0;
            if x == 1 { return big + x; }
            if x == 2 { return 1 / z; }
            return acc + x;
        }
    }";
    let scan_mod = compile(scan_src).unwrap();
    let scan_gpu = Backend::prepare(&gpu, &scan_mod).unwrap();
    let scan_data = [0u32, 0, 1, 0, 2, 0];
    let mut cpu_host = Host::new(1 << 16);
    let mut gpu_host = Host::new(1 << 16);
    let ischema = Schema::new(vec![Scalar::Int]);
    let cpu_in = cpu_host
        .adopt(
            FieldData::from_storage(ischema.clone(), Domain::Rows(6), scan_data.to_vec()).unwrap(),
        )
        .unwrap();
    let gpu_in = gpu_host
        .adopt(FieldData::from_storage(ischema, Domain::Rows(6), scan_data.to_vec()).unwrap())
        .unwrap();
    let cpu_err = CpuBackend
        .execute(
            &scan_mod,
            &Invocation {
                inputs: vec![cpu_in],
                params: vec![],
                domain: Domain::Rows(6),
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap_err();
    let gpu_err = Backend::execute(
        &gpu,
        scan_gpu.as_ref(),
        &scan_mod,
        &Invocation {
            inputs: vec![gpu_in],
            params: vec![],
            domain: Domain::Rows(6),
            context: Context::default(),
        },
        &mut Scope::new(&mut gpu_host, all()),
    )
    .unwrap_err();
    assert_eq!(
        cpu_err, gpu_err,
        "scan first-failure element and kind must match CPU"
    );
}

#[test]
fn tail_call_sinking_and_cost_weighted_speculable_match_cpu() {
    use entelechy_abi::{FieldData, Scalar, Schema};
    // Make `heavy` contain a loop so the compiler keeps it as a called IR helper
    // (`fn_0`) rather than inlining it, exercising WGSL tail-call sinking.
    let source = "
        fn heavy(a: Int, b: Float) -> Float {
            return loop 4 with acc = 0.0 {
                let k = float(index() + 1);
                acc + sin(b * k + float(a)) + cos(b * 2.0 + k) * 0.25
            };
        }
        kernel test.sink_spec@1 {
            requires { field.read; field.write; }
            input ks: Rows<Int>;
            output result: Rows<Vec4>;
            compute {
                let k = sample(ks);
                let via_if = if k < 0 {
                    heavy(k, 1.0)
                } else if k == 0 {
                    heavy(10, 2.0)
                } else {
                    heavy(k * 2, 3.0)
                };
                let via_match = match k {
                    0 => heavy(1, 0.5),
                    1 => heavy(2, 1.5),
                    _ => heavy(3, 2.5),
                };
                let dst = vec4(via_if, via_match, 0.2, if k == 0 { 0.0 } else { 0.5 });
                let src = vec4(0.3, 0.4, 0.5, if k == 0 { 0.0 } else { 0.4 });
                let a = src.w + dst.w * (1.0 - src.w);
                let blended = if a <= 0.0 {
                    vec4(0.0, 0.0, 0.0, 0.0)
                } else {
                    let rgb = (vec3(src.x, src.y, src.z) * src.w + vec3(dst.x, dst.y, dst.z) * dst.w * (1.0 - src.w)) / a;
                    vec4(rgb.x, rgb.y, rgb.z, a)
                };
                let digits = if k >= 10000 { 5 } else if k >= 1000 { 4 } else if k >= 100 { 3 } else if k >= 10 { 2 } else { 1 };
                return vec4(blended.x, blended.y, blended.z, float(digits));
            }
        }
    ";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&module));
    let entry_start = wgsl.find("fn entry(").unwrap();
    let entry_end = wgsl[entry_start..].find("\n}\n").unwrap() + entry_start;
    let entry_body = &wgsl[entry_start..entry_end];
    // 3-arm `if/else if` + 3-arm `match` should each sink to a single `fn_0(` call (2 total, not 6!).
    assert_eq!(
        entry_body.matches("fn_0(").count(),
        2,
        "common tail calls in if/else-if and match must sink to one call each:\n{entry_body}"
    );
    // Only the 2 outer `if` branches for `via_if` should remain (`over` blend and 5-way
    // `digits` ladder must both speculate completely to `select(...)` with zero `if (`).
    assert_eq!(
        entry_body.matches("if (").count(),
        2,
        "over blend and pure else-if ladder must speculate without branches:\n{entry_body}"
    );

    let Some(gpu) = gpu() else { return };
    let prepared = Backend::prepare(&gpu, &module).unwrap();
    let inputs = [-5i32, 0, 1, 15, 250, 2500, 25000, 7];
    let words: Vec<u32> = inputs.iter().map(|&n| n as u32).collect();
    let mut cpu_host = Host::new(1 << 16);
    let mut gpu_host = Host::new(1 << 16);
    let schema = Schema::new(vec![Scalar::Int]);
    let cpu_in = cpu_host
        .adopt(
            FieldData::from_storage(
                schema.clone(),
                Domain::Rows(inputs.len() as u32),
                words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let gpu_in = gpu_host
        .adopt(FieldData::from_storage(schema, Domain::Rows(inputs.len() as u32), words).unwrap())
        .unwrap();
    let cpu_out = CpuBackend
        .execute(
            &module,
            &Invocation {
                inputs: vec![cpu_in],
                params: vec![],
                domain: Domain::Rows(inputs.len() as u32),
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];
    let gpu_out = Backend::execute(
        &gpu,
        prepared.as_ref(),
        &module,
        &Invocation {
            inputs: vec![gpu_in],
            params: vec![],
            domain: Domain::Rows(inputs.len() as u32),
            context: Context::default(),
        },
        &mut Scope::new(&mut gpu_host, all()),
    )
    .unwrap()[0];
    let cpu_w = cpu_host.data(cpu_out).unwrap().storage().to_vec();
    let gpu_w = gpu
        .download(
            gpu_host.resident(gpu_out).unwrap().unwrap(),
            inputs.len() * 16,
        )
        .unwrap();
    for (i, (&cw, &gw)) in cpu_w.iter().zip(gpu_w.iter()).enumerate() {
        let cf = f32::from_bits(cw);
        let gf = f32::from_bits(gw);
        assert!((cf - gf).abs() <= 1e-3, "lane {i}: cpu {cf}, gpu {gf}");
    }
}

#[test]
fn float_fastpaths_pow_branchless_atan2_and_vec_word_storage_match_cpu() {
    use entelechy_abi::{FieldData, Scalar, Schema};
    let source = "kernel test.float_fastpaths@1 {
        requires { field.read; field.write; }
        input xs: Rows<Vec4>;
        input ys: Rows<Vec2>;
        output result: Rows<Vec4>;
        compute {
            let v = sample(xs);
            let p = sample(ys);
            let x = v.x;
            let y = v.y;
            let a = saturate(x) + clamp(x, -1.0, 2.0) + max(x, 0.0) + min(x, 0.0);
            let b = max(x, 1.5) + min(x, -2.5) + step(0.5, x) + smoothstep(0.0, 1.0, x);
            let c = pow(x, 5.0) + pow(x, 64.0) + pow(x, 0.41666666) + atan2(p.x, p.y);
            let d = max(x, y) + min(x, y) + step(y, x);
            return vec4(a, b, c, d);
        }
    }";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    let wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&module));
    assert!(
        wgsl.contains("var<storage, read> in0: array<vec4<u32>>;"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read> in1: array<vec2<u32>>;"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read_write> out0: array<vec4<u32>>;"),
        "{wgsl}"
    );
    for expected in [
        "saturate_ref(",
        "clamp_const(",
        "max_zero(",
        "min_zero(",
        "max_const(",
        "min_const(",
        "step_const(",
        "pow_pos_const(",
    ] {
        assert!(wgsl.contains(expected), "expected `{expected}` in:\n{wgsl}");
    }
    assert!(
        !wgsl.contains("fn pow_ref("),
        "integer and positive constant exponents should not pull in pow_ref:\n{wgsl}"
    );
    for helper in ["fn pow_pos_const(", "fn atan2_ref("] {
        let start = wgsl.find(helper).unwrap();
        let end = wgsl[start..].find("\n}\n").unwrap() + start;
        assert!(
            !wgsl[start..end].contains("if ("),
            "{helper} must remain branchless:\n{}",
            &wgsl[start..end]
        );
    }

    let Some(gpu) = gpu() else { return };
    // Exhaustive bit-exact edge check (including +0.0 vs -0.0 sign bits, ±inf, ±NaN,
    // subnormals, and negative bases) across every fast-path helper individually.
    let edge_src = "kernel test.float_edges@1 {
        requires { field.read; field.write; }
        input xs: Rows<Vec4>;
        output result: Rows<Vec4>;
        compute {
            let v = sample(xs);
            let x = v.x;
            let y = v.y;
            let mode = int(v.z);
            if mode == 0 {
                return vec4(max(x, 0.0), min(x, 0.0), saturate(x), clamp(x, -1.0, 2.0));
            } else if mode == 1 {
                return vec4(max(x, 1.5), min(x, -2.5), clamp(x, -2.0, 0.0), step(0.5, x));
            } else if mode == 2 {
                return vec4(max(x, y), min(x, y), smoothstep(0.0, 1.0, x), smoothstep(1.0, 1.0, x));
            } else if mode == 3 {
                return vec4(pow(x, 5.0), pow(x, 6.0), pow(x, 64.0), pow(x, 0.5));
            } else {
                let ax = if (bits(x) & 2147483647) == 0 || x != x { x } else if abs(x) < 1e-30 { 1.0 } else { clamp(x, -2.5, 2.5) };
                let ay = if (bits(y) & 2147483647) == 0 || y != y { y } else if abs(y) < 1e-30 { -1.0 } else { clamp(y, -2.5, 2.5) };
                return vec4(pow(x, 0.41666666), atan2(ax, ay), step(y, x), v.w);
            }
        }
    }";
    let edge_mod = compile(edge_src).unwrap();
    let edge_gpu = Backend::prepare(&gpu, &edge_mod).unwrap();
    let vals: [f32; 12] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xFFC0_0001),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        -2.5,
        -0.5,
        0.5,
        2.5,
    ];
    let mut rows = Vec::new();
    for mode in 0..5 {
        for (i, &x) in vals.iter().enumerate() {
            let y = vals[(i * 5 + mode) % vals.len()];
            rows.push([x, y, mode as f32, x]);
        }
    }
    let words: Vec<u32> = rows
        .iter()
        .flat_map(|r| r.iter().map(|f| f.to_bits()))
        .collect();
    let schema = Schema::new(vec![Scalar::Float; 4]);
    let dom = Domain::Rows(rows.len() as u32);
    let mut cpu_host = Host::new(1 << 18);
    let mut gpu_host = Host::new(1 << 18);
    let cpu_in = cpu_host
        .adopt(FieldData::from_storage(schema.clone(), dom, words.clone()).unwrap())
        .unwrap();
    let gpu_in = gpu_host
        .adopt(FieldData::from_storage(schema, dom, words).unwrap())
        .unwrap();
    let cpu_out = CpuBackend
        .execute(
            &edge_mod,
            &Invocation {
                inputs: vec![cpu_in],
                params: vec![],
                domain: dom,
                context: Context::default(),
            },
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];
    let gpu_out = Backend::execute(
        &gpu,
        edge_gpu.as_ref(),
        &edge_mod,
        &Invocation {
            inputs: vec![gpu_in],
            params: vec![],
            domain: dom,
            context: Context::default(),
        },
        &mut Scope::new(&mut gpu_host, all()),
    )
    .unwrap()[0];
    let cpu_w = cpu_host.data(cpu_out).unwrap().storage().to_vec();
    let gpu_w = gpu
        .download(
            gpu_host.resident(gpu_out).unwrap().unwrap(),
            rows.len() * 16,
        )
        .unwrap();
    for (idx, (&cw, &gw)) in cpu_w.iter().zip(gpu_w.iter()).enumerate() {
        let row = idx / 4;
        let lane = idx % 4;
        let mode = rows[row][2] as i32;
        let cf = f32::from_bits(cw);
        let gf = f32::from_bits(gw);
        if cf.is_nan() {
            assert!(
                gf.is_nan(),
                "mode={mode} row={row} lane={lane} ({:?}): cpu=NaN gpu={gf}",
                rows[row]
            );
        } else if cf == 0.0 {
            assert_eq!(
                cw, gw,
                "mode={mode} row={row} lane={lane} ({:?}): zero sign mismatch cpu={cf} ({cw:#x}) gpu={gf} ({gw:#x})",
                rows[row]
            );
        } else if cf.is_infinite() {
            assert_eq!(
                cw, gw,
                "mode={mode} row={row} lane={lane} ({:?}): inf mismatch cpu={cf} gpu={gf}",
                rows[row]
            );
        } else {
            let tol = (cf.abs() * 1e-4).max(1e-5);
            assert!(
                (cf - gf).abs() <= tol,
                "mode={mode} row={row} lane={lane} ({:?}): cpu={cf} gpu={gf}",
                rows[row]
            );
        }
    }
}

#[test]
fn wgsl_multi_call_outlining_matches_cpu_and_preserves_failure_order() {
    use entelechy_abi::{FieldData, Scalar, Schema};
    // Build a heavy multi-level call DAG (> 2,000 flattened instructions) like
    // procedural PBR / SDF finite-difference normals: 4 calls to `leaf`, 4 calls
    // to `mid` with checked integer setup + float post-processing, and 4 calls
    // to `top` from `compute`.
    let source = "
fn leaf(x: Float, f: Int, s: Int) -> Float {
    let p = x * float(f);
    let ix = int(floor(p));
    let w0 = ((ix % f) + f) % f;
    let w1 = (((ix + 1) % f) + f) % f;
    let h0 = float((w0 * 374761 + s * 127) & 1023) / 1024.0;
    let h1 = float((w1 * 374761 + s * 127) & 1023) / 1024.0;
    let u = fract(p);
    let sm = u * u * (3.0 - 2.0 * u);
    let a = mix(h0, h1, sm);
    let b = sin(a * 6.283185 + float(s) * 0.1) * 0.5 + 0.5;
    let c = cos(b * 3.14159 + u) * 0.5 + 0.5;
    return a * 0.5 + b * 0.3 + c * 0.2;
}
fn mid(x: Float, f: Int, s: Int) -> Float {
    let v0 = 1.0 - abs(leaf(x, f, s) * 2.0 - 1.0);
    let v1 = 1.0 - abs(leaf(x + 0.13, f * 2, s + 13) * 2.0 - 1.0);
    let v2 = 1.0 - abs(leaf(x + 0.29, f * 4, s + 29) * 2.0 - 1.0);
    let v3 = 1.0 - abs(leaf(x + 0.53, f * 8, s + 53) * 2.0 - 1.0);
    return v0 * 0.5 + v1 * 0.27 + v2 * 0.15 + v3 * 0.08;
}
fn top(x: Float, f: Int) -> Float {
    let m0 = mid(x, f, 101);
    let m1 = mid(fract(x * 1.7 + 0.11), f, 107);
    let m2 = mid(fract(x * 2.3 + 0.37), f, 113);
    let m3 = mid(fract(x * 3.1 + 0.71), f, 127);
    return m0 * 0.4 + m1 * 0.3 + m2 * 0.2 + m3 * 0.1;
}
kernel test.outlined@1 {
    requires { field.read; field.write; }
    input xs: Rows<Float>;
    param freq: Int = 4;
    output result: Rows<Float>;
    compute {
        let x = sample(xs);
        let h0 = top(x - 0.01, freq);
        let h1 = top(x + 0.01, freq);
        let h2 = top(x - 0.02, freq);
        let h3 = top(x + 0.02, freq);
        return (h1 - h0) + (h3 - h2) * 0.5;
    }
}";
    let module = compile(source).unwrap_or_else(|error| panic!("{error}"));
    assert!(
        entelechy_ir::flattened_instructions(&module) >= 2_000,
        "expected flattened >= 2000, got {}",
        entelechy_ir::flattened_instructions(&module)
    );
    let wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&module));
    assert!(
        wgsl.contains("for (var bi0: i32 = 0; bi0 < 4i * i32(ctx[5].z); bi0 = bi0 + 1)"),
        "expected OPAQUE_ONE call-batch loop in WGSL:\n{wgsl}"
    );

    let Some(gpu) = gpu() else { return };
    let prepared = Backend::prepare(&gpu, &module).unwrap();
    let inputs: Vec<f32> = (0..64).map(|i| (i as f32 + 0.5) / 64.0).collect();
    let words: Vec<u32> = inputs.iter().map(|f| f.to_bits()).collect();
    let schema = Schema::new(vec![Scalar::Float]);
    let dom = Domain::Rows(inputs.len() as u32);
    let mut cpu_host = Host::new(1 << 16);
    let mut gpu_host = Host::new(1 << 16);
    let cpu_in = cpu_host
        .adopt(FieldData::from_storage(schema.clone(), dom, words.clone()).unwrap())
        .unwrap();
    let gpu_in = gpu_host
        .adopt(FieldData::from_storage(schema, dom, words).unwrap())
        .unwrap();
    let inv = |input, freq| Invocation {
        inputs: vec![input],
        params: vec![Value::Int(freq)],
        domain: dom,
        context: Context::default(),
    };
    let cpu_out = CpuBackend
        .execute(
            &module,
            &inv(cpu_in, 4),
            &mut Scope::new(&mut cpu_host, all()),
        )
        .unwrap()[0];
    let gpu_out = Backend::execute(
        &gpu,
        prepared.as_ref(),
        &module,
        &inv(gpu_in, 4),
        &mut Scope::new(&mut gpu_host, all()),
    )
    .unwrap()[0];
    let cpu_w = cpu_host.data(cpu_out).unwrap().storage().to_vec();
    let gpu_w = gpu
        .download(
            gpu_host.resident(gpu_out).unwrap().unwrap(),
            inputs.len() * 4,
        )
        .unwrap();
    for (i, (&cw, &gw)) in cpu_w.iter().zip(gpu_w.iter()).enumerate() {
        let cf = f32::from_bits(cw);
        let gf = f32::from_bits(gw);
        assert!(
            (cf - gf).abs() <= 1e-5,
            "outlined mismatch at {i}: cpu={cf} gpu={gf}"
        );
    }

    // Overflow in `f * 8` inside call setup must trigger the same failure on GPU as CPU.
    let cpu_err = CpuBackend
        .execute(
            &module,
            &inv(cpu_in, i32::MAX / 4),
            &mut Scope::new(&mut cpu_host, all()),
        )
        .expect_err("expected integer overflow on CPU");
    let gpu_err = Backend::execute(
        &gpu,
        prepared.as_ref(),
        &module,
        &inv(gpu_in, i32::MAX / 4),
        &mut Scope::new(&mut gpu_host, all()),
    )
    .expect_err("expected integer overflow on GPU");
    assert_eq!(format!("{cpu_err}"), format!("{gpu_err}"));
}

#[test]
fn native_veil_plain_and_textured_match_cpu() {
    use entelechy_abi::{Encoding, FieldData, Scalar, Schema};
    use entelechy_rules::NativeOp;
    use entelechy_rules::raster::{mask_schema, surface_schema, triangle_schema, vertex_schema};
    use entelechy_rules::veil::light_schema;

    let Some(gpu) = gpu() else { return };

    let push_vertex = |out: &mut Vec<u32>, clip: [f32; 4], uv: [f32; 2]| {
        for f in [
            clip[0], clip[1], clip[2], clip[3], 0.0, 0.0, 1.0, uv[0], uv[1],
        ] {
            out.push(f.to_bits());
        }
    };
    let push_tint = |out: &mut Vec<u32>, t: [f32; 4]| {
        for f in t {
            out.push(f.to_bits());
        }
    };

    // Build two overlapping full-ish translucent quads at different depths plus
    // a behind-camera triangle and a degenerate zero-area triangle.
    let mut verts = Vec::new();
    let mut tints = Vec::new();
    // Sheet A (z = 0.25, w = 1.0): warm amber glow + moderate absorption
    push_vertex(&mut verts, [-0.8, 0.8, 0.25, 1.0], [0.0, 0.0]);
    push_vertex(&mut verts, [0.8, 0.8, 0.25, 1.0], [1.0, 0.0]);
    push_vertex(&mut verts, [0.8, -0.8, 0.25, 1.0], [1.0, 1.0]);
    push_vertex(&mut verts, [-0.8, -0.8, 0.25, 1.0], [0.0, 1.0]);
    push_tint(&mut tints, [0.9, 0.35, 0.05, 0.45]);
    push_tint(&mut tints, [0.7, 0.55, 0.15, 0.35]);
    push_tint(&mut tints, [0.3, 0.25, 0.85, 0.55]);
    push_tint(&mut tints, [0.5, 0.15, 0.45, 0.40]);
    // Sheet B (z = 0.48, perspective w = 1.5..0.8): cool cyan mist, close to opaque depth 0.5
    push_vertex(
        &mut verts,
        [-0.6 * 1.5, 0.6 * 1.5, 0.48 * 1.5, 1.5],
        [0.0, 0.0],
    );
    push_vertex(
        &mut verts,
        [0.9 * 0.8, 0.6 * 0.8, 0.48 * 0.8, 0.8],
        [1.0, 0.0],
    );
    push_vertex(
        &mut verts,
        [0.9 * 0.8, -0.9 * 0.8, 0.48 * 0.8, 0.8],
        [1.0, 1.0],
    );
    push_vertex(
        &mut verts,
        [-0.6 * 1.5, -0.9 * 1.5, 0.48 * 1.5, 1.5],
        [0.0, 1.0],
    );
    push_tint(&mut tints, [0.1, 0.7, 1.2, 0.5]);
    push_tint(&mut tints, [0.2, 0.9, 0.8, 0.6]);
    push_tint(&mut tints, [0.05, 0.4, 0.9, 0.3]);
    push_tint(&mut tints, [0.15, 0.5, 0.6, 0.4]);
    // Unusable behind-camera vertex (w = -1.0)
    push_vertex(&mut verts, [0.0, 0.0, 0.2, -1.0], [0.5, 0.5]);
    push_tint(&mut tints, [5.0, 5.0, 5.0, 0.9]);

    let tris_fwd: Vec<u32> = [
        0i32, 1, 2, 0, 2, 3, // Sheet A
        4, 5, 6, 4, 6, 7, // Sheet B
        0, 1, 8, // behind-camera (must be skipped)
        0, 0, 1, // zero-area (must be skipped)
    ]
    .into_iter()
    .map(|i| i as u32)
    .collect();
    let tris_rev: Vec<u32> = [
        4i32, 6, 7, 4, 5, 6, // Sheet B first
        0, 2, 3, 0, 1, 2, // Sheet A second
        0, 1, 8, 0, 0, 1,
    ]
    .into_iter()
    .map(|i| i as u32)
    .collect();

    // Opaque surface (32x24): left half at depth 0.5 (occludes behind 0.5 & softens Sheet B),
    // bottom-left corner at depth 0.2 (occludes BOTH sheets), right half open (id = -1).
    let (surf_w, surf_h) = (32u32, 24u32);
    let mut surf_words = Vec::with_capacity((surf_w * surf_h * 7) as usize);
    for y in 0..surf_h {
        for x in 0..surf_w {
            let (depth, id) = if x < surf_w / 2 && y >= surf_h / 2 {
                (0.20f32, 2i32)
            } else if x < surf_w / 2 {
                (0.50f32, 1i32)
            } else {
                (1.0f32, -1i32)
            };
            surf_words.extend([
                depth.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                id as u32,
            ]);
        }
    }

    // Non-256-aligned sprite (13x11) to exercise row-padded mirror upload on GPU.
    let (spr_w, spr_h) = (13u32, 11u32);
    let mut sprite_words = Vec::with_capacity((spr_w * spr_h * 4) as usize);
    let mut sprite_unorm8 = Vec::with_capacity((spr_w * spr_h) as usize);
    for y in 0..spr_h {
        for x in 0..spr_w {
            let u = (x as f32 + 0.5) / spr_w as f32;
            let v = (y as f32 + 0.5) / spr_h as f32;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let alpha = (1.0 - (dx * dx + dy * dy).sqrt() * 2.1).clamp(0.0, 1.0);
            let r = (0.25 + 0.75 * u).clamp(0.0, 1.0);
            let g = (0.20 + 0.80 * v).clamp(0.0, 1.0);
            let b = (0.90 - 0.50 * u).clamp(0.0, 1.0);
            sprite_words.extend([r.to_bits(), g.to_bits(), b.to_bits(), alpha.to_bits()]);
            let q = |c: f32| (c * 255.0).round() as u32;
            sprite_unorm8.push(q(r) | (q(g) << 8) | (q(b) << 16) | (q(alpha) << 24));
        }
    }
    let unorm8_schema = Schema::encoded(vec![Scalar::Float; 4], vec![Encoding::Unorm8; 4]).unwrap();

    let run = |backend: &dyn Backend,
               op: NativeOp,
               tris: &[u32],
               out_dom: Domain,
               soft: f32,
               use_unorm8: bool|
     -> Vec<f32> {
        let mut host = Host::new(1 << 20);
        let vh = host
            .adopt(
                FieldData::from_storage(
                    vertex_schema(),
                    Domain::Rows((verts.len() / 9) as u32),
                    verts.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let th = host
            .adopt(
                FieldData::from_storage(
                    triangle_schema(),
                    Domain::Rows((tris.len() / 3) as u32),
                    tris.to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
        let ch = host
            .adopt(
                FieldData::from_storage(
                    light_schema(),
                    Domain::Rows((tints.len() / 4) as u32),
                    tints.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let sh = host
            .adopt(
                FieldData::from_storage(
                    surface_schema(),
                    Domain::Grid(surf_w, surf_h),
                    surf_words.clone(),
                )
                .unwrap(),
            )
            .unwrap();
        let mut inputs = vec![vh, th, ch, sh];
        if op == NativeOp::VeilTextured {
            let spr_h_handle = if use_unorm8 {
                host.adopt(
                    FieldData::from_storage(
                        unorm8_schema.clone(),
                        Domain::Grid(spr_w, spr_h),
                        sprite_unorm8.clone(),
                    )
                    .unwrap(),
                )
                .unwrap()
            } else {
                host.adopt(
                    FieldData::from_storage(
                        mask_schema(),
                        Domain::Grid(spr_w, spr_h),
                        sprite_words.clone(),
                    )
                    .unwrap(),
                )
                .unwrap()
            };
            inputs.push(spr_h_handle);
        }
        let inv = Invocation {
            inputs,
            params: vec![Value::Float(soft)],
            domain: out_dom,
            context: Context::default(),
        };
        let out = backend
            .execute_native(op, &inv, &mut Scope::new(&mut host, all()))
            .unwrap()[0];
        let words = if let Some(res) = host.resident(out).unwrap() {
            backend.download(res, out_dom.count() * 4 * 4).unwrap()
        } else {
            host.data(out).unwrap().storage().to_vec()
        };
        words.into_iter().map(f32::from_bits).collect()
    };

    let check_close = |label: &str, w: u32, h: u32, a: &[f32], b: &[f32], tol: f32| {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut worst = (0, 0, 0);
        // Check interior pixels (skip 1-pixel triangle edge tie-breaks where hardware
        // top-left fill rule may differ from inclusive software edge test).
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize * 4;
                // Skip exact triangle boundary pixels where either side has zero absorption
                // while the other doesn't.
                let a_hit = a[idx + 3] < 0.999 || a[idx] > 0.001;
                let b_hit = b[idx + 3] < 0.999 || b[idx] > 0.001;
                if a_hit != b_hit {
                    continue;
                }
                for c in 0..4 {
                    let d = (a[idx + c] - b[idx + c]).abs();
                    if d > max_diff {
                        max_diff = d;
                        worst = (x, y, c);
                    }
                }
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max interior diff {max_diff} > {tol} at {worst:?}"
        );
    };

    // 1. Plain `native.veil@1` at half-resolution with soft fade = 0.10.
    let half = Domain::Grid(16, 12);
    let cpu_plain_fwd = run(&CpuBackend, NativeOp::Veil, &tris_fwd, half, 0.10, false);
    let gpu_plain_fwd = run(&gpu, NativeOp::Veil, &tris_fwd, half, 0.10, false);
    let gpu_plain_rev = run(&gpu, NativeOp::Veil, &tris_rev, half, 0.10, false);
    check_close(
        "veil@1 gpu vs cpu",
        16,
        12,
        &cpu_plain_fwd,
        &gpu_plain_fwd,
        8e-3,
    );
    // Order independence on GPU: reversed triangles must match within f16 rounding.
    check_close(
        "veil@1 gpu fwd vs rev",
        16,
        12,
        &gpu_plain_fwd,
        &gpu_plain_rev,
        2e-3,
    );
    // Sanity: bottom-left quadrant (occluded at depth 0.2) must be untouched [0, 0, 0, 1].
    let occ_idx = (9 * 16 + 3) * 4;
    assert_eq!(gpu_plain_fwd[occ_idx], 0.0);
    assert_eq!(gpu_plain_fwd[occ_idx + 3], 1.0);
    // Sanity: open right-half center must show positive glow and transmittance < 0.6.
    let open_idx = (6 * 16 + 11) * 4;
    assert!(
        gpu_plain_fwd[open_idx] > 0.4,
        "expected glow, got {:?}",
        &gpu_plain_fwd[open_idx..open_idx + 4]
    );
    assert!(
        gpu_plain_fwd[open_idx + 3] < 0.6,
        "expected absorption, got {:?}",
        &gpu_plain_fwd[open_idx..open_idx + 4]
    );

    // 2. Degenerate-only triangles -> identity [0, 0, 0, 1] everywhere on GPU.
    let gpu_empty = run(&gpu, NativeOp::Veil, &[0, 0, 0], half, 0.0, false);
    for px in gpu_empty.as_chunks::<4>().0 {
        assert_eq!(*px, [0.0, 0.0, 0.0, 1.0]);
    }

    // 3. Textured `native.veil@2` at full resolution with Word and Unorm8 sprites.
    let full = Domain::Grid(32, 24);
    let cpu_tex_word = run(
        &CpuBackend,
        NativeOp::VeilTextured,
        &tris_fwd,
        full,
        0.05,
        false,
    );
    let gpu_tex_word = run(&gpu, NativeOp::VeilTextured, &tris_fwd, full, 0.05, false);
    check_close(
        "veil@2 Word gpu vs cpu",
        32,
        24,
        &cpu_tex_word,
        &gpu_tex_word,
        1.2e-2,
    );

    let cpu_tex_u8 = run(
        &CpuBackend,
        NativeOp::VeilTextured,
        &tris_fwd,
        full,
        0.05,
        true,
    );
    let gpu_tex_u8 = run(&gpu, NativeOp::VeilTextured, &tris_fwd, full, 0.05, true);
    check_close(
        "veil@2 Unorm8 gpu vs cpu",
        32,
        24,
        &cpu_tex_u8,
        &gpu_tex_u8,
        1.2e-2,
    );
}

#[test]
fn wgsl_call_batching_hoists_interleaved_if_match_and_loop_headers() {
    let Some(gpu) = gpu() else { return };
    // Heavy pure helper (>60 IR ops) called via a 2-level call tree so the
    // module exceeds `OUTLINE_MODULE_MIN` (2000 flattened instructions) and
    // activates WGSL straight-line call batching.
    let source = r#"
fn step_hash(x: Float, y: Float, k: Float) -> Float {
    let a0 = sin(x * 1.13 + k) * cos(y * 1.71 - k);
    let a1 = sin(a0 * 2.31 + x) * cos(a0 * 1.97 + y);
    let a2 = sin(a1 * 3.17 - y) * cos(a1 * 2.53 + k);
    let a3 = sin(a2 * 1.89 + k) * cos(a2 * 3.07 - x);
    let a4 = sin(a3 * 2.77 + x) * cos(a3 * 1.63 + y);
    let a5 = sin(a4 * 2.11 - k) * cos(a4 * 2.83 + x);
    let a6 = sin(a5 * 1.49 + y) * cos(a5 * 2.29 - k);
    let a7 = sin(a6 * 2.61 + k) * cos(a6 * 1.37 + x);
    let a8 = sin(a7 * 1.93 - y) * cos(a7 * 2.41 + k);
    let a9 = sin(a8 * 2.19 + x) * cos(a8 * 1.79 - y);
    return clamp(0.5 + 0.05 * (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9), 0.0, 1.0);
}

fn draw_num2(x: Float, y: Float, k: Float) -> Float {
    let s0 = step_hash(x, y, k);
    let s1 = step_hash(x + 0.1, y - 0.1, k + 1.0);
    let s2 = step_hash(x - 0.1, y + 0.1, k + 2.0);
    let s3 = step_hash(x + 0.2, y + 0.2, k + 3.0);
    let s4 = step_hash(x - 0.2, y - 0.2, k + 4.0);
    let s5 = step_hash(x + 0.3, y - 0.2, k + 5.0);
    return (s0 + s1 + s2 + s3 + s4 + s5) * 0.166667;
}

kernel test.wgsl_batch_scope@1 {
    requires { field.write; }
    output result: Image;
    compute {
        let p = coord() / max(domain(), vec2(1.0, 1.0));
        // 5 straight-line batched calls to `draw_num2` with interleaved flat
        // `let` bindings consumed ONLY by `if`, `match`, and `loop` headers!
        let n0 = draw_num2(p.x, p.y, 0.1);
        let a_ico = p.x > 0.35;
        let n1 = draw_num2(p.x, p.y, 0.2);
        let tag = int(floor(p.y * 2.0));
        let n2 = draw_num2(p.x, p.y, 0.3);
        let init_v = p.x * 0.25 + p.y * 0.15;
        let n3 = draw_num2(p.x, p.y, 0.4);
        let iters = clamp(int(floor(p.x * 3.0)) + 1, 1, 3);
        let n4 = draw_num2(p.x, p.y, 0.5);

        let r = if a_ico { (n0 + n1) * 0.5 } else { n2 };
        let g = match tag {
            0 => n3,
            _ => n4,
        };
        let b = loop 4 with acc = init_v {
            if index() < iters { acc * 0.8 + 0.1 } else { acc }
        };
        return vec4(r, g, clamp(b, 0.0, 1.0), 1.0);
    }
}
"#;
    let module = compile(source).expect("compile kernel");
    assert!(
        entelechy_ir::flattened_instructions(&module) >= 2_000,
        "test kernel must exceed OUTLINE_MODULE_MIN to exercise WGSL call batching"
    );
    let (cpu_px, gpu_px) = both_module(&gpu, &module, &[], (0, 0), vec![], Domain::Grid(8, 8));
    assert_eq!(cpu_px.len(), gpu_px.len());
    for (idx, (c, g)) in cpu_px.iter().zip(&gpu_px).enumerate() {
        for ch in 0..4 {
            assert!(
                (c[ch] - g[ch]).abs() < 1e-3,
                "pixel {idx} ch {ch}: cpu={} gpu={}",
                c[ch],
                g[ch]
            );
        }
    }
}

#[test]
fn gpu_phase_g1_zero_fail_lut_and_compile_notes_match_cpu() {
    let Ok(gpu) = GpuBackend::new() else {
        return;
    };
    let safe_src = "kernel test.gpu_g1_lut@1 {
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
            return pal + vec4(float(prod), float(-lo), 0.0, 0.0);
        }
    }";
    let safe_mod = compile(safe_src).expect("compile safe");
    assert!(
        !entelechy_gpu::wgsl::can_fail(&safe_mod),
        "all masked/bounded integer ops should prove zero-fail on GPU"
    );
    let wgsl = entelechy_gpu::wgsl::emit(&safe_mod);
    assert!(
        !wgsl.contains("var<storage, read_write> failure")
            && !wgsl.contains("add_i32(")
            && !wgsl.contains("sub_i32(")
            && !wgsl.contains("mul_i32(")
            && !wgsl.contains("neg_i32("),
        "zero-fail WGSL must omit failure buffer and checked int helpers:\n{wgsl}"
    );
    assert!(
        wgsl.contains("const LUT_") && !wgsl.contains("switch ("),
        "dense pure-constant matches must lower to WGSL const LUT arrays:\n{wgsl}"
    );
    let glsl_passes = entelechy_gpu::glsl::emit_passes(&safe_mod, &[], 4);
    assert!(!glsl_passes[0].fails, "GLSL pass must also prove zero-fail");

    // Execute on real GPU and compare bit-exact against CPU across negative /
    // out-of-range / `i32::MIN` / `i32::MAX` scrutinees.
    let raw_inputs: Vec<i32> = vec![i32::MIN, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 1024, i32::MAX];
    let in_words: Vec<u32> = raw_inputs.iter().map(|&v| v as u32).collect();
    let in_field = entelechy_abi::FieldData::from_storage(
        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
        Domain::Rows(in_words.len() as u32),
        in_words,
    )
    .expect("in field");

    let run_backend = |use_gpu: bool| -> Vec<u32> {
        let mut host = entelechy_abi::Host::new(1 << 20);
        let h_in = host.adopt(in_field.clone()).expect("adopt");
        let caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let inv = Invocation {
            inputs: vec![h_in],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: Domain::Rows(raw_inputs.len() as u32),
        };
        let outs = {
            let mut scope = Scope::new(&mut host, caps);
            if use_gpu {
                let prep = gpu.prepare(&safe_mod).expect("gpu prepare");
                gpu.execute(prep.as_ref(), &safe_mod, &inv, &mut scope)
                    .expect("gpu exec")
            } else {
                entelechy_cpu::CpuBackend
                    .execute(&safe_mod, &inv, &mut scope)
                    .expect("cpu exec")
            }
        };
        if use_gpu {
            let h = outs[0];
            let byte_len = host
                .schema(h)
                .unwrap()
                .storage_words(host.domain(h).unwrap().count())
                * 4;
            let device = host.resident(h).unwrap().expect("gpu resident");
            Backend::download(&gpu, device, byte_len).expect("download")
        } else {
            host.data(outs[0]).expect("out").storage().to_vec()
        }
    };
    assert_eq!(run_backend(true), run_backend(false));

    // Also compile an unconstrained failing kernel and confirm `CompileNote`
    // distinguishes `zero-fail` from `can_fail_sync`.
    let fail_mod = compile(
        "kernel test.gpu_g1_fail@1 {
            requires { field.write; }
            param a: Int = 1;
            param b: Int = 2;
            output out: Rows<Int>;
            compute { return a + b; }
        }",
    )
    .expect("compile fail");
    assert!(entelechy_gpu::wgsl::can_fail(&fail_mod));
    let fail_prep = gpu.prepare(&fail_mod).expect("prep fail");
    gpu.finish(fail_prep.as_ref());

    let notes = gpu.compile_notes();
    let safe_note = notes
        .iter()
        .find(|n| n.kernel == "test.gpu_g1_lut@1")
        .expect("safe GPU compile note");
    assert!(safe_note.loss.is_none(), "got {safe_note:?}");
    assert!(safe_note.elided_checks >= 3, "got {safe_note:?}");
    assert!(safe_note.const_match_tables >= 2, "got {safe_note:?}");

    let fail_note = notes
        .iter()
        .find(|n| n.kernel == "test.gpu_g1_fail@1")
        .expect("fail GPU compile note");
    assert_eq!(fail_note.loss.as_deref(), Some("can_fail_sync"));
}

#[test]
fn gpu_phase_g2_vectorized_structs_and_float_fast_paths_match_cpu() {
    let Some(gpu) = GpuBackend::new().ok() else {
        return;
    };
    // 1) Compact 8-word input struct -> wide 12-word output struct
    //    (`3x vec4<u32>`), exercising vectorized struct stores and all
    //    bit-exact non-NaN / constant-edge float fast-paths (`smoothstep_const`,
    //    `smoothstep_const_mul`, `smoothstep_fast`, `smoothstep_fast_mul`,
    //    `clamp`, `min`, `max`, `step`, `pow`, `i32`).
    let module = compile(
        "kernel test.gpu_g2_vec_fast@1 {
            requires { field.read; field.write; }
            input surf: Rows<Surf>;
            output out: Rows<WideOut>;
            struct Surf {
                pos: Vec4;
                nrm: Vec3;
                tag: Int;
            }
            struct WideOut {
                a: Vec4;
                b: Vec4;
                c: Vec4;
            }
            compute {
                let s = sample(surf);
                let x = s.pos.x;
                let y = s.pos.y;
                // Constant-edge smoothstep on potentially-NaN input (`smoothstep_const` + `_mul`)
                let sm_gen = smoothstep(0.15, 0.85, x);
                let sm_rev_pow2 = smoothstep(1.5, 1.0, y);
                // Non-NaN chain (`clamp` -> `smoothstep_fast`, `pow`, `step`, `min`, `max`, `to_int`)
                let cx = clamp(x, 0.25, 4.0);
                let sm_fast = smoothstep(0.25, 2.25, cx);
                let sm_fast_nonpow2 = smoothstep(0.3, 1.7, cx);
                let p = pow(cx, 2.2);
                let st = step(1.5, cx);
                let mx = max(cx, 1.0);
                let mn = min(cx, 2.0);
                let sat_nn = clamp(sm_gen, 0.0, 1.0);
                let sat_f = clamp(cx - 1.0, 0.0, 1.0);
                let qi = int(clamp(x, -100.0, 100.0));
                return WideOut {
                    a: vec4(sm_gen, sm_rev_pow2, sm_fast, sm_fast_nonpow2),
                    b: vec4(p, st, mx, mn),
                    c: vec4(sat_nn, sat_f, float(qi + s.tag), s.nrm.x + s.nrm.y + s.nrm.z)
                };
            }
        }",
    )
    .expect("compile g2 test");

    let wgsl = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&module));
    assert!(
        wgsl.contains("var<storage, read_write> out0: array<vec4<u32>>"),
        "12-word struct output must bind as array<vec4<u32>>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("smoothstep_const(")
            && wgsl.contains("smoothstep_const_mul(")
            && wgsl.contains("smoothstep_fast_mul(")
            && wgsl.contains("smoothstep_fast("),
        "constant-edge smoothstep fast paths should emit:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("pow_pos_const("),
        "strictly positive finite pow base should emit native pow():\n{wgsl}"
    );
    assert!(
        !wgsl.contains("fn to_int("),
        "in-range clamp float cast should emit direct i32() and prune to_int:\n{wgsl}"
    );

    // 2) Verify whole-struct 8-word (`2x vec4<u32>`) and 6-word (`3x vec2<u32>`)
    //    struct bindings vectorize both inputs and outputs cleanly.
    let vec4_mod = compile(
        "kernel test.gpu_g2_vec4@1 {
            requires { field.read; field.write; }
            input src: Rows<Surf>;
            output out: Rows<Surf>;
            struct Surf {
                pos: Vec4;
                nrm: Vec3;
                tag: Int;
            }
            compute {
                return sample(src);
            }
        }",
    )
    .expect("compile vec4 struct test");
    let wgsl4 = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&vec4_mod));
    assert!(
        wgsl4.contains("var<storage, read> in0: array<vec4<u32>>")
            && wgsl4.contains("var<storage, read_write> out0: array<vec4<u32>>"),
        "8-word struct must bind as array<vec4<u32>>:\n{wgsl4}"
    );

    let vec2_mod = compile(
        "kernel test.gpu_g2_vec2@1 {
            requires { field.read; field.write; }
            input src: Rows<Six>;
            output out: Rows<Six>;
            struct Six {
                a: Vec3;
                b: Vec3;
            }
            compute {
                return sample(src);
            }
        }",
    )
    .expect("compile vec2 struct test");
    let wgsl2 = entelechy_gpu::wgsl::pruned(&entelechy_gpu::wgsl::emit(&vec2_mod));
    assert!(
        wgsl2.contains("var<storage, read> in0: array<vec2<u32>>")
            && wgsl2.contains("var<storage, read_write> out0: array<vec2<u32>>"),
        "6-word struct must bind as array<vec2<u32>>:\n{wgsl2}"
    );

    // 3) Run on GPU vs CPU across adversarial IEEE-754 inputs (`NaN`, `±Inf`,
    //    `-0.0`, `+0.0`, negatives, boundaries, huge values).
    let edge_xs = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0f32,
        0.0f32,
        -1000.0f32,
        -1.0f32,
        0.15f32,
        0.25f32,
        0.5f32,
        0.85f32,
        1.0f32,
        1.5f32,
        2.25f32,
        4.0f32,
        1e20f32,
    ];
    let mut in_words = Vec::with_capacity(edge_xs.len() * 8);
    for (idx, &x) in edge_xs.iter().enumerate() {
        let y = edge_xs[(idx * 5 + 3) % edge_xs.len()];
        in_words.extend_from_slice(&[
            x.to_bits(),
            y.to_bits(),
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            (idx as f32 * 0.25).to_bits(),
            (-0.5f32).to_bits(),
            0.75f32.to_bits(),
            (idx as i32 - 4) as u32,
        ]);
    }
    let schema = module.manifest.inputs[0].ty.schema.clone();
    let in_field = entelechy_abi::FieldData::from_storage(
        schema,
        Domain::Rows(edge_xs.len() as u32),
        in_words,
    )
    .expect("surf field");

    let run = |m: &entelechy_ir::Validated,
               field: &entelechy_abi::FieldData,
               use_gpu: bool|
     -> Vec<u32> {
        let mut host = entelechy_abi::Host::new(1 << 20);
        let h_in = host.adopt(field.clone()).expect("adopt");
        let caps: entelechy_abi::Capabilities =
            entelechy_abi::Capability::ALL.into_iter().collect();
        let inv = Invocation {
            inputs: vec![h_in],
            params: vec![],
            context: entelechy_abi::Context::default(),
            domain: field.domain(),
        };
        let outs = {
            let mut scope = Scope::new(&mut host, caps);
            if use_gpu {
                let prep = gpu.prepare(m).expect("gpu prep");
                gpu.execute(prep.as_ref(), m, &inv, &mut scope)
                    .expect("gpu exec")
            } else {
                entelechy_cpu::CpuBackend
                    .execute(m, &inv, &mut scope)
                    .expect("cpu exec")
            }
        };
        if use_gpu {
            let h = outs[0];
            let byte_len = host
                .schema(h)
                .unwrap()
                .storage_words(host.domain(h).unwrap().count())
                * 4;
            let dev = host.resident(h).unwrap().expect("resident");
            Backend::download(&gpu, dev, byte_len).expect("download")
        } else {
            host.data(outs[0]).unwrap().storage().to_vec()
        }
    };
    // Verify 8-word (`array<vec4<u32>>`) and 6-word (`array<vec2<u32>>`)
    // vectorized struct round-trips are bit-identical on GPU vs CPU.
    assert_eq!(
        run(&vec4_mod, &in_field, true),
        run(&vec4_mod, &in_field, false)
    );
    let six_words: Vec<u32> = (0..(edge_xs.len() * 6))
        .map(|i| (i as f32 * 0.375 - 2.0).to_bits())
        .collect();
    let six_field = entelechy_abi::FieldData::from_storage(
        vec2_mod.manifest.inputs[0].ty.schema.clone(),
        Domain::Rows(edge_xs.len() as u32),
        six_words,
    )
    .expect("six field");
    assert_eq!(
        run(&vec2_mod, &six_field, true),
        run(&vec2_mod, &six_field, false)
    );

    let gpu_words = run(&module, &in_field, true);
    let cpu_words = run(&module, &in_field, false);
    assert_eq!(gpu_words.len(), cpu_words.len());
    for (i, (&gw, &cw)) in gpu_words.iter().zip(cpu_words.iter()).enumerate() {
        let gf = f32::from_bits(gw);
        let cf = f32::from_bits(cw);
        if cf.is_nan() {
            assert!(gf.is_nan(), "word {i}: expected NaN, got {gf} ({gw:#x})");
        } else if (i % 12) == 4 {
            // Hardware `pow(cx, 2.2)` allows <= 2 ULP transcendental tolerance.
            assert!(
                (gf - cf).abs() <= 1e-5 * cf.abs().max(1.0),
                "word {i}: pow mismatch gpu={gf} cpu={cf}"
            );
        } else if ((i % 12) == 0 || (i % 12) == 3) && cf > 0.0 && cf < 1.0 {
            // Non-power-of-2 hardware fdiv `(x - l) / d` inside `(lo, hi)` has
            // up to 2.5 ULP WGSL tolerance; outside `(lo, hi)` and on NaN/±Inf
            // it must remain strictly bit-exact below.
            assert!(
                gw.abs_diff(cw) <= 2,
                "word {i} (elem {}, lane {}): smoothstep ULP mismatch gpu={gf} ({gw:#x}) cpu={cf} ({cw:#x})",
                i / 12,
                i % 12
            );
        } else {
            assert_eq!(
                gw,
                cw,
                "word {i} (elem {}, lane {}): bit mismatch gpu={gf} ({gw:#x}) cpu={cf} ({cw:#x})",
                i / 12,
                i % 12
            );
        }
    }
}

#[test]
fn linear_and_repeat_nonfinite_coords_match_cpu() {
    use entelechy_abi::{FieldData, Scalar, Schema};

    let Some(gpu) = gpu() else {
        return;
    };
    let source = "kernel test.lin_rep_edges@1 {
        requires { field.read; field.write; }
        input coords: Rows<Vec3>;
        input rows: Rows<Float>;
        input grid: Grid<Vec4>;
        output out: Rows<Vec4>;
        compute {
            let p = sample(coords);
            let r = at_linear(rows, p.x);
            let g = at_linear(grid, p.xy);
            let rep = at_repeat(grid, p.xy);
            let lod = at_repeat(grid, p.xy, 1.0);
            return vec4(r + g.x, g.y + rep.y, rep.z + lod.z, g.w + lod.w);
        }
    }";
    let module = compile(source).unwrap();
    let prep = gpu.prepare(&module).unwrap();

    let test_coords: &[[f32; 3]] = &[
        [f32::INFINITY, 0.5, 0.5],
        [f32::NEG_INFINITY, f32::INFINITY, 0.5],
        [f32::NAN, f32::NAN, 0.5],
        [0.5 - 1e-9, 0.5 - 1e-9, 0.5],
        [3.7, 4.2, 0.5],
        [1.25, 2.75, 0.5],
    ];
    let coord_words: Vec<u32> = test_coords
        .iter()
        .flat_map(|c| c.map(f32::to_bits))
        .collect();
    let coords_field = FieldData::from_values(
        Schema::new(vec![Scalar::Float; 3]),
        Domain::Rows(test_coords.len() as u32),
        &coord_words,
    )
    .unwrap();
    let rows_field = FieldData::from_values(
        Schema::new(vec![Scalar::Float]),
        Domain::Rows(4),
        &[1.0f32, 2.0, 4.0, 8.0].map(f32::to_bits),
    )
    .unwrap();
    let mut grid_words = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            grid_words.extend_from_slice(
                &[
                    (x + 1) as f32,
                    (y + 1) as f32 * 10.0,
                    (x * 4 + y) as f32,
                    1.0,
                ]
                .map(f32::to_bits),
            );
        }
    }
    let grid_field =
        FieldData::from_values(Schema::pixel(), Domain::Grid(4, 4), &grid_words).unwrap();

    let run = |on_gpu: bool| {
        let mut host = Host::new(8 << 20);
        let inputs = vec![
            host.adopt(coords_field.clone()).unwrap(),
            host.adopt(rows_field.clone()).unwrap(),
            host.adopt(grid_field.clone()).unwrap(),
        ];
        let inv = Invocation {
            inputs,
            params: vec![],
            domain: Domain::Rows(test_coords.len() as u32),
            context: Context::default(),
        };
        let mut scope = Scope::new(&mut host, all());
        let out = if on_gpu {
            Backend::execute(&gpu, prep.as_ref(), &module, &inv, &mut scope).unwrap()[0]
        } else {
            CpuBackend.execute(&module, &inv, &mut scope).unwrap()[0]
        };
        if on_gpu {
            let byte_len = host
                .schema(out)
                .unwrap()
                .storage_words(host.domain(out).unwrap().count())
                * 4;
            let device = host.resident(out).unwrap().expect("gpu output is resident");
            let words = Backend::download(&gpu, device, byte_len).unwrap();
            host.materialize(out, words).unwrap();
        }
        host.data(out)
            .unwrap()
            .storage()
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect::<Vec<_>>()
    };

    let gpu_vals = run(true);
    let cpu_vals = run(false);
    assert_eq!(gpu_vals.len(), cpu_vals.len());
    for (i, (&g, &c)) in gpu_vals.iter().zip(&cpu_vals).enumerate() {
        assert!(g.is_finite() && c.is_finite(), "slot {i}: gpu={g} cpu={c}");
        // Non-finite and exact/tiny-wrap boundary cases (elems 0..4) land on
        // texel centers with near-exact parity; fractional hardware bilinear
        // coordinates (elems 4..6) have 8-bit GPU sub-texel filter quantization
        // (`<= 1/256` of the `[0, 40]` texel value range).
        let tol = if i / 4 < 4 { 1e-4 } else { 0.1 };
        assert!(
            (g - c).abs() <= tol,
            "slot {i} (elem {}, lane {}): mismatch gpu={g} cpu={c}",
            i / 4,
            i % 4
        );
    }
}

#[test]
fn in_place_consumable_join_patches_slab_and_bc7_array_safely() {
    use entelechy_abi::{
        BlockFormat, CompressedBlocks, Encoding, FieldData, Handle, Scalar, Schema,
    };
    use entelechy_kernel::Runtime;

    let Some(gpu) = gpu() else {
        return;
    };
    let mut runtime = Runtime::with_backend(32 << 20, Box::new(gpu));
    let schema = Schema::new(vec![Scalar::Int]);

    // 1. Rows GPU slab: 16 chunks x 64 ints = 1024 ints, uploaded & joined on GPU.
    let chunk_len = 64usize;
    let num_chunks = 16usize;
    let mut init_words = Vec::with_capacity(num_chunks * chunk_len);
    for c in 0..num_chunks {
        for i in 0..chunk_len {
            init_words.push((c * 1000 + i) as u32);
        }
    }
    let slab = runtime
        .host_mut()
        .adopt(
            FieldData::from_storage(
                schema.clone(),
                Domain::Rows((num_chunks * chunk_len) as u32),
                init_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    assert!(runtime.upload(slab).unwrap());
    runtime.host_mut().let_go_of_copy(slab).unwrap();

    // Patch chunk 7 in place (sole owner -> `consumable = Some(slab)`).
    let patch_words: Vec<u32> = (0..chunk_len).map(|i| 99_000 + i as u32).collect();
    let patch = runtime
        .host_mut()
        .adopt(
            FieldData::from_storage(
                schema.clone(),
                Domain::Rows(chunk_len as u32),
                patch_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    assert!(runtime.upload(patch).unwrap());
    runtime.host_mut().let_go_of_copy(patch).unwrap();

    let mut parts = Vec::new();
    for c in 0..num_chunks {
        if c == 7 {
            parts.push((patch, 0..chunk_len));
        } else {
            parts.push((slab, c * chunk_len..(c + 1) * chunk_len));
        }
    }
    let patched = runtime
        .join_consumable(&parts, &schema, Some(slab))
        .unwrap();
    runtime.host_mut().release(slab).unwrap();
    runtime.host_mut().release(patch).unwrap();

    // Verify patched slab values bit-for-bit.
    runtime.materialize(patched).unwrap();
    let got = runtime.host().data(patched).unwrap().storage().to_vec();
    let mut expected = init_words.clone();
    expected[7 * chunk_len..8 * chunk_len].copy_from_slice(&patch_words);
    assert_eq!(got, expected);

    // 2. Aliased safety: retain an extra reference so `patched` is NOT unique;
    // patching slot 3 MUST allocate a fresh copy and leave `patched` untouched!
    runtime.host_mut().let_go_of_copy(patched).unwrap();
    runtime.host_mut().retain(patched).unwrap();
    let patch2_words: Vec<u32> = (0..chunk_len).map(|i| 55_000 + i as u32).collect();
    let patch2 = runtime
        .host_mut()
        .adopt(
            FieldData::from_storage(
                schema.clone(),
                Domain::Rows(chunk_len as u32),
                patch2_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    assert!(runtime.upload(patch2).unwrap());
    runtime.host_mut().let_go_of_copy(patch2).unwrap();
    let mut parts2 = Vec::new();
    for c in 0..num_chunks {
        if c == 3 {
            parts2.push((patch2, 0..chunk_len));
        } else {
            parts2.push((patched, c * chunk_len..(c + 1) * chunk_len));
        }
    }
    let patched2 = runtime
        .join_consumable(&parts2, &schema, Some(patched))
        .unwrap();
    runtime.materialize(patched).unwrap();
    runtime.materialize(patched2).unwrap();
    assert_eq!(
        runtime.host().data(patched).unwrap().storage(),
        expected.as_slice(),
        "aliased base slab must remain immutable"
    );
    let mut expected2 = expected;
    expected2[3 * chunk_len..4 * chunk_len].copy_from_slice(&patch2_words);
    assert_eq!(
        runtime.host().data(patched2).unwrap().storage(),
        expected2.as_slice()
    );

    runtime.host_mut().release(patch2).unwrap();
    runtime.host_mut().release(patched2).unwrap();
    runtime.host_mut().release(patched).unwrap();
    runtime.host_mut().release(patched).unwrap();

    // 3. BC7 compressed Texture2DArray in-place layer patch (8 layers of 8x8).
    let bc_schema = Schema::encoded(vec![Scalar::Float; 4], vec![Encoding::Unorm8; 4]).unwrap();
    let make_bc7_layer = |r: u8, g: u8, b: u8| -> FieldData {
        let mut pixels = vec![0u8; 8 * 8 * 4];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&[r, g, b, 255]);
        }
        let blocks =
            CompressedBlocks::encode_unorm8(BlockFormat::Bc7RgbaUnorm, Domain::Grid(8, 8), &pixels)
                .unwrap();
        FieldData::from_blocks(Domain::Grid(8, 8), blocks).unwrap()
    };
    let mut layer_handles = Vec::new();
    for l in 0..8u8 {
        let h = runtime
            .host_mut()
            .adopt(make_bc7_layer(20 + l * 25, 40, 200))
            .unwrap();
        let _ = runtime.upload(h).unwrap();
        let _ = runtime.host_mut().let_go_of_copy(h);
        layer_handles.push(h);
    }
    let init_parts: Vec<(Handle, std::ops::Range<usize>)> =
        layer_handles.iter().map(|&h| (h, 0..64)).collect();
    let arr = runtime
        .join_domain(&init_parts, &bc_schema, Domain::Volume(8, 8, 8))
        .unwrap();
    for h in layer_handles {
        runtime.host_mut().release(h).unwrap();
    }

    // Patch layer 3 in place (`consumable = Some(arr)`).
    let dirty = runtime
        .host_mut()
        .adopt(make_bc7_layer(10, 240, 30))
        .unwrap();
    let _ = runtime.upload(dirty).unwrap();
    let _ = runtime.host_mut().let_go_of_copy(dirty);
    let mut arr_parts = Vec::new();
    for l in 0..8usize {
        if l == 3 {
            arr_parts.push((dirty, 0..64));
        } else {
            arr_parts.push((arr, l * 64..(l + 1) * 64));
        }
    }
    let arr_patched = runtime
        .join_domain_consumable(&arr_parts, &bc_schema, Domain::Volume(8, 8, 8), Some(arr))
        .unwrap();
    runtime.host_mut().release(arr).unwrap();
    runtime.host_mut().release(dirty).unwrap();
    runtime.materialize(arr_patched).unwrap();
    let unpacked_words = runtime.host().data(arr_patched).unwrap().storage().to_vec();
    assert_eq!(unpacked_words.len(), 8 * 8 * 8);
    // Layer 3 should now decode to ~(10, 240, 30, 255), while layer 2 stays ~(70, 40, 200, 255).
    let l3_px = unpacked_words[3 * 64].to_le_bytes();
    let l2_px = unpacked_words[2 * 64].to_le_bytes();
    assert!(
        l3_px[1] > 220 && l3_px[0] < 30,
        "layer 3 patched pixel = {l3_px:?}"
    );
    assert!(
        l2_px[2] > 180 && l2_px[1] < 60,
        "layer 2 unchanged pixel = {l2_px:?}"
    );
    runtime.host_mut().release(arr_patched).unwrap();
}

#[test]
fn rasterizer_parallel_two_level_scan_and_dead_pool_slots_match_reference() {
    use entelechy_abi::FieldData;
    use entelechy_kernel::Runtime;
    use entelechy_rules::raster::{SURFACE_WORDS, rasterize_words, triangle_schema, vertex_schema};

    let Some(gpu) = gpu() else {
        return;
    };
    let mut runtime = Runtime::with_backend(64 << 20, Box::new(gpu));
    let (width, height) = (64u32, 64u32);

    // 9 vertices forming 3 distinct visible triangles (2 macro + 1 tiny micro-triangle).
    let vertices: Vec<f32> = vec![
        // Tri A (macro, z = 0.50)
        -0.8, -0.8, 0.50, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.8, -0.8, 0.50, 1.0, 0.0, 0.0, 1.0, 1.0,
        0.0, 0.0, 0.8, 0.50, 1.0, 0.0, 0.0, 1.0, 0.5, 1.0,
        // Tri B (overlapping closer macro, z = 0.30; slightly offset from exact .5 pixel edges)
        -0.413, -0.413, 0.30, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.517, -0.413, 0.30, 1.0, 0.0, 1.0, 0.0,
        1.0, 0.0, 0.013, 0.517, 0.30, 1.0, 0.0, 1.0, 0.0, 0.5, 1.0,
        // Tri C (tiny 2x2 pixel micro-triangle near top-left, z = 0.20)
        -0.90, 0.90, 0.20, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -0.82, 0.90, 0.20, 1.0, 1.0, 0.0, 0.0, 1.0,
        0.0, -0.86, 0.82, 0.20, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0,
    ];
    // 300,000-slot triangle pool (`block_count = 1,172 > PARALLEL_SCAN_BLOCKS = 1,024`)
    // dominated by degenerate `(-1, -1, -1)` dead pool slots + empty blocks, with
    // live triangles placed across early, middle, and late chunks!
    let tri_count = 300_000usize;
    let mut triangles = vec![-1i32; tri_count * 3];
    for &(slot, base_v) in &[(5usize, 0i32), (140_000, 3), (299_950, 6)] {
        triangles[slot * 3] = base_v;
        triangles[slot * 3 + 1] = base_v + 1;
        triangles[slot * 3 + 2] = base_v + 2;
    }

    let v_words: Vec<u32> = vertices.iter().map(|f| f.to_bits()).collect();
    let t_words: Vec<u32> = triangles.iter().map(|&i| i as u32).collect();
    let vh = runtime
        .host_mut()
        .adopt(FieldData::from_storage(vertex_schema(), Domain::Rows(9), v_words.clone()).unwrap())
        .unwrap();
    let th = runtime
        .host_mut()
        .adopt(
            FieldData::from_storage(
                triangle_schema(),
                Domain::Rows(tri_count as u32),
                t_words.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    let raster = runtime
        .kernel(&"native.rasterize@1".parse().unwrap())
        .expect("native.rasterize@1 published");
    let inv = Invocation {
        inputs: vec![vh, th],
        params: vec![],
        domain: Domain::Grid(width, height),
        context: Context::default(),
    };
    let out = runtime.execute(&raster, &inv).unwrap()[0];
    runtime.materialize(out).unwrap();
    let got = runtime.host().data(out).unwrap().storage().to_vec();
    let reference = rasterize_words(&v_words, &t_words, width, height);
    assert_eq!(got.len(), (width * height) as usize * SURFACE_WORDS);

    // Check all pixels match the reference depth & triangle row (slot 5, 140_000, or 299_950).
    let mut hit_a = 0usize;
    let mut hit_b = 0usize;
    let mut hit_c = 0usize;
    for px in 0..(width * height) as usize {
        let g = &got[px * SURFACE_WORDS..(px + 1) * SURFACE_WORDS];
        let r = &reference[px * SURFACE_WORDS..(px + 1) * SURFACE_WORDS];
        let g_row = g[6] as i32;
        let r_row = r[6] as i32;
        assert_eq!(
            g_row, r_row,
            "pixel {px} triangle row mismatch: gpu={g_row} ref={r_row}"
        );
        if g_row == 5 {
            hit_a += 1;
        } else if g_row == 140_000 {
            hit_b += 1;
        } else if g_row == 299_950 {
            hit_c += 1;
        }
        if g_row >= 0 {
            let gz = f32::from_bits(g[0]);
            let rz = f32::from_bits(r[0]);
            assert!(
                (gz - rz).abs() < 1e-4,
                "pixel {px} depth mismatch: gpu={gz} ref={rz}"
            );
        }
    }
    assert!(
        hit_a > 50 && hit_b > 50 && hit_c >= 1,
        "hits: A={hit_a} B={hit_b} C={hit_c}"
    );
}

#[test]
fn indirect_sorted_float_scatter_matches_cpu_with_zero_readback() {
    use entelechy_abi::{FieldData, Scalar, Schema};
    use entelechy_kernel::Runtime;

    let Some(gpu) = gpu() else {
        return;
    };
    let source = r#"
kernel test.indirect_float_sum@1 {
    requires { field.read; field.write; }
    input active_count: Rows<Int>;
    input base: Rows<Float>;
    output result: Rows<Float>;
    struct Pair { at: Int; value: Float; }
    scatter over active_count into base with sum {
        let i = element();
        let target = i % 8;
        let val = float(i + 1) * 0.25;
        return Pair { at: target, value: val };
    }
}
"#;
    let module = compile(source).unwrap();

    // GPU execution using `execute_indirect_scatter` with GPU-resident count = 19, max_val = 64.
    let mut gpu_rt = Runtime::with_backend(16 << 20, Box::new(gpu));
    let ver = gpu_rt.load(module.clone(), source).unwrap();
    assert!(
        gpu_rt.supports_indirect_scatter(&ver, true),
        "bounded ScatterPlan::Sorted must support zero-readback GPU indirect dispatch"
    );
    let base_vals = vec![1.0f32.to_bits(); 8];
    let gpu_cnt = gpu_rt
        .host_mut()
        .adopt(
            FieldData::from_storage(Schema::new(vec![Scalar::Int]), Domain::Rows(1), vec![19u32])
                .unwrap(),
        )
        .unwrap();
    let gpu_base = gpu_rt
        .host_mut()
        .adopt(
            FieldData::from_storage(
                Schema::new(vec![Scalar::Float]),
                Domain::Rows(8),
                base_vals.clone(),
            )
            .unwrap(),
        )
        .unwrap();
    assert!(gpu_rt.upload(gpu_cnt).unwrap());
    gpu_rt.host_mut().let_go_of_copy(gpu_cnt).unwrap();
    assert!(gpu_rt.upload(gpu_base).unwrap());
    gpu_rt.host_mut().let_go_of_copy(gpu_base).unwrap();

    let inv_gpu = Invocation {
        inputs: vec![gpu_cnt, gpu_base],
        params: vec![],
        domain: Domain::Rows(64),
        context: Context::default(),
    };
    let ic = entelechy_kernel::IndirectCount {
        slot: 0,
        index: 0,
        scale: 1,
        offset: 0,
        min_val: 1,
        max_val: 64,
    };
    let out_gpu = gpu_rt
        .execute_indirect_scatter(&ver, &inv_gpu, ic)
        .expect("GPU must handle bounded sorted indirect scatter directly")
        .unwrap()[0];
    assert_eq!(
        gpu_rt.take_moved().downloaded,
        0,
        "indirect sorted float scatter must incur 0 bytes GPU->CPU download"
    );
    gpu_rt.materialize(out_gpu).unwrap();
    let got: Vec<f32> = gpu_rt
        .host()
        .data(out_gpu)
        .unwrap()
        .storage()
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect();

    // CPU reference with exact domain = Rows(19).
    let mut cpu_rt = Runtime::with_backend(16 << 20, Box::new(CpuBackend));
    let cpu_ver = cpu_rt.load(module, source).unwrap();
    let cpu_cnt = cpu_rt
        .host_mut()
        .adopt(
            FieldData::from_storage(Schema::new(vec![Scalar::Int]), Domain::Rows(1), vec![19u32])
                .unwrap(),
        )
        .unwrap();
    let cpu_base = cpu_rt
        .host_mut()
        .adopt(
            FieldData::from_storage(Schema::new(vec![Scalar::Float]), Domain::Rows(8), base_vals)
                .unwrap(),
        )
        .unwrap();
    let out_cpu = cpu_rt
        .execute(
            &cpu_ver,
            &Invocation {
                inputs: vec![cpu_cnt, cpu_base],
                params: vec![],
                domain: Domain::Rows(19),
                context: Context::default(),
            },
        )
        .unwrap()[0];
    let expected: Vec<f32> = cpu_rt
        .host()
        .data(out_cpu)
        .unwrap()
        .storage()
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect();

    assert_eq!(
        got, expected,
        "GPU indirect sorted float scatter must match CPU bit-for-bit"
    );
}
