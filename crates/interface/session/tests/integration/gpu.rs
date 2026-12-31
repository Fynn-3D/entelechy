//! The GPU held to the interpreter on graphs keeping state on the
//! device. These need the scene language and the runtime together, held
//! by the session layer.

use entelechy_abi::{Context, Value};
use entelechy_gpu::GpuBackend;
use entelechy_rules::Backend;

fn gpu() -> Option<GpuBackend> {
    match GpuBackend::new() {
        Ok(gpu) => Some(gpu),
        Err(error) => {
            eprintln!("skipping: {error}");
            None
        }
    }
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
fn chains_and_state_stay_resident_until_observed() {
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    load(
        &mut runtime,
        "kernel test.zero@1 { requires { field.write; } output result: Image; compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    load(
        &mut runtime,
        "kernel test.increment@1 { requires { field.read; field.write; } input previous: Image; output result: Image; compute { let c = sample(previous); return vec4(c.r + 1.0, c.g, c.b, 1.0); } }",
    );
    load(
        &mut runtime,
        "kernel test.blur@1 { requires { field.read; field.write; } input source: Image; output result: Image; compute { let c = coord(); return (fetch(source, c) + fetch(source, c + vec2(1.0, 0.0))) * 0.5; } }",
    );
    let graph = entelechy_scene::parse(
        "node seed: test.zero@1 { domain = vec2(8, 8); }
         node count: test.increment@1 { previous <~ count.result from seed.result; }
         node soft: test.blur@1 { source <- count.result; }
         output result <- soft.result;",
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
        std::collections::BTreeMap::new();
    let no_params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    for frame in 1..=3 {
        let report = evaluator
            .evaluate(
                &graph,
                &mut runtime,
                &empty,
                &Context::default(),
                &no_params,
            )
            .unwrap();
        assert_eq!(
            runtime.host().resident_count(),
            runtime.host().live(),
            "nothing came back to the Host during evaluation"
        );
        if frame == 3 {
            let image = runtime.image(report.output).unwrap();
            assert_eq!(image.pixels()[0][0], 3.0, "state advanced on the device");
            // Observed, it is in Host memory and still on the device.
            assert_eq!(runtime.host().resident_count(), runtime.host().live());
        }
    }
    // The observed image is an input again, read from the device as is.
    let report = evaluator
        .evaluate(
            &graph,
            &mut runtime,
            &empty,
            &Context::default(),
            &no_params,
        )
        .unwrap();
    assert_eq!(runtime.image(report.output).unwrap().pixels()[0][0], 4.0);
}

#[test]
fn state_at_a_fixed_point_on_the_device_stops_advancing() {
    // State that keeps itself: the run its committed state calls for gives
    // the same words, compared on the device, so the state keeps its
    // Field, the node and what reads it are not run again, and nothing
    // comes back to the Host.
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    load(
        &mut runtime,
        "kernel test.ramp@1 { requires { field.write; } output result: Image; compute { return vec4(coord().x, coord().y, 0.0, 1.0); } }",
    );
    load(
        &mut runtime,
        "kernel test.keep@1 { requires { field.read; field.write; } input previous: Image; output result: Image; compute { return sample(previous); } }",
    );
    load(
        &mut runtime,
        "kernel test.double@1 { requires { field.read; field.write; } input source: Image; output result: Image; compute { return sample(source) * 2.0; } }",
    );
    let graph = entelechy_scene::parse(
        "node seed: test.ramp@1 { domain = vec2(64, 64); }
         node kept: test.keep@1 { previous <~ kept.result from seed.result; }
         node twice: test.double@1 { source <- kept.result; }
         output result <- twice.result;",
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    evaluator.set_fusion(false);
    let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
        std::collections::BTreeMap::new();
    let no_params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    let mut frame = || {
        evaluator
            .evaluate(
                &graph,
                &mut runtime,
                &empty,
                &Context::default(),
                &no_params,
            )
            .unwrap()
    };
    let names = |nodes: &[entelechy_graph::NodeId]| {
        nodes.iter().map(|n| n.0.to_string()).collect::<Vec<_>>()
    };
    let first = frame();
    assert_eq!(names(&first.executed), ["seed", "kept", "twice"]);
    // Its state changed from the seed to its own first Field: it runs for
    // that alone, gives the same words, and keeps its Field.
    let second = frame();
    assert_eq!(names(&second.executed), ["kept"]);
    assert_eq!(names(&second.reused.to_vec()), ["seed", "twice"]);
    assert_eq!(second.output, first.output);
    let third = frame();
    assert!(third.executed.is_empty(), "the state is at rest");
    assert_eq!(
        runtime.host().resident_count(),
        runtime.host().live(),
        "nothing came back to the Host"
    );
    let image = runtime.image(third.output).unwrap();
    assert_eq!(image.pixels()[3 * 64 + 5][0], 10.0);
}

#[test]
fn fields_flow_through_the_gpu_exactly() {
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    load(
        &mut runtime,
        "kernel test.seed@1 { requires { field.write; } output result: Rows<Particle>; struct Particle { position: Vec2; life: Int; alive: Bool; } compute { let i = element(); return Particle { position: vec2(float(i), float(i) * 0.5), life: i * 3, alive: i / 2 * 2 == i }; } }",
    );
    load(
        &mut runtime,
        "kernel test.step@1 { requires { field.read; field.write; } input previous: Rows<Particle>; output result: Rows<Particle>; struct Particle { position: Vec2; life: Int; alive: Bool; } compute { let p = sample(previous); let n = at(previous, element() + 1); return Particle { position: p.position + n.position, life: p.life - 1 + count(previous), alive: !p.alive }; } }",
    );
    load(
        &mut runtime,
        "kernel test.draw@1 { requires { field.read; field.write; } input particles: Rows<Particle>; output result: Image; struct Particle { position: Vec2; life: Int; alive: Bool; } compute { let p = at(particles, int(coord().x)); return vec4(p.position.x, p.position.y, float(p.life), float(p.alive)); } }",
    );
    let graph = entelechy_scene::parse(
        "node seed: test.seed@1 { domain = 8; }
         node step: test.step@1 { previous <~ step.result from seed.result; }
         node draw: test.draw@1 { source <- step.result; domain = vec2(8, 1); }
         output result <- draw.result;"
            .replace("source <-", "particles <-")
            .as_str(),
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    let none: std::collections::BTreeMap<String, entelechy_abi::Handle> = Default::default();
    let params: std::collections::BTreeMap<String, Value> = Default::default();
    let report = evaluator
        .evaluate(&graph, &mut runtime, &none, &Context::default(), &params)
        .unwrap();
    assert_eq!(runtime.host().resident_count(), runtime.host().live());
    let image = runtime.image(report.output).unwrap();
    // Element 2 after one step: position (2,1)+(3,1.5), life 6-1+8,
    // alive flipped.
    assert_eq!(image.pixels()[2], [5.0, 2.5, 13.0, 0.0]);
    // Element 7 reads its clamped neighbor (itself).
    assert_eq!(image.pixels()[7], [14.0, 7.0, 28.0, 1.0]);
}

#[test]
fn a_small_output_found_unchanged_on_the_device_spares_what_reads_it() {
    // A choice made each frame from state that moves (`pick`, one word,
    // run on the device for fresh inputs) is compared there: unchanged,
    // the costly Field made from it is not made again; changed, it is.
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    load(
        &mut runtime,
        "kernel test.zero@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.0; } }",
    );
    load(
        &mut runtime,
        "kernel test.clock@1 { requires { field.read; field.write; time.read; } input previous: Rows<Float>; output result: Rows<Float>; compute { return sample(previous) * 0.0 + time(); } }",
    );
    load(
        &mut runtime,
        "kernel test.pick@1 { requires { field.read; field.write; } input clock: Rows<Float>; param every: Float = 0.0; output result: Rows<Int>; compute { return 3 + int(at(clock, 0) * every); } }",
    );
    load(
        &mut runtime,
        "kernel test.costly@1 { requires { field.read; field.write; } input pick: Rows<Int>; output result: Image; compute { return vec4(float(at(pick, 0)) + coord().x, 0.0, 0.0, 1.0); } }",
    );
    let names = |nodes: &[entelechy_graph::NodeId]| {
        nodes.iter().map(|n| n.0.to_string()).collect::<Vec<_>>()
    };
    let mut run = |every: f32| {
        let graph = entelechy_scene::parse(&format!(
            "node zero: test.zero@1 {{ domain = 1; }}
             node clock: test.clock@1 {{ previous <~ clock.result from zero.result; domain = 1; }}
             node pick: test.pick@1 {{ clock <- clock.result; every = {every}; domain = 1; }}
             node costly: test.costly@1 {{ pick <- pick.result; domain = vec2(256, 256); }}
             output result <- costly.result;"
        ))
        .unwrap();
        let mut evaluator = entelechy_graph::Evaluator::new();
        evaluator.set_fusion(false);
        let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
            std::collections::BTreeMap::new();
        let no_params: std::collections::BTreeMap<String, Value> =
            std::collections::BTreeMap::new();
        (1..=4)
            .map(|k| {
                let context = Context {
                    time: k as f64,
                    ..Context::default()
                };
                let report = evaluator
                    .evaluate(&graph, &mut runtime, &empty, &context, &no_params)
                    .unwrap();
                names(&report.executed).contains(&"costly".to_owned())
            })
            .collect::<Vec<bool>>()
    };
    // The pick stays 3: made once (the first frame, and the one before the
    // first comparison finds it at rest), then spared.
    let steady = run(0.0);
    assert!(steady[0] && !steady[2] && !steady[3], "{steady:?}");
    // The pick moves with the clock: made every frame.
    assert_eq!(run(1.0), [true, true, true, true]);
}

/// A device that counts its comparisons, otherwise the GPU.
struct Counted {
    gpu: GpuBackend,
    compared: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Backend for Counted {
    fn name(&self) -> &'static str {
        self.gpu.name()
    }
    fn declines(&self, module: &entelechy_ir::Validated) -> Option<String> {
        self.gpu.declines(module)
    }
    fn repeats_exactly(&self) -> bool {
        self.gpu.repeats_exactly()
    }
    fn uploaded(&self) -> u64 {
        self.gpu.uploaded()
    }
    fn prepare(
        &self,
        module: &entelechy_ir::Validated,
    ) -> Result<Box<dyn entelechy_rules::Prepared>, String> {
        self.gpu.prepare(module)
    }
    fn finish(&self, prepared: &dyn entelechy_rules::Prepared) {
        self.gpu.finish(prepared);
    }
    fn execute(
        &self,
        prepared: &dyn entelechy_rules::Prepared,
        module: &entelechy_ir::Validated,
        invocation: &entelechy_abi::Invocation,
        scope: &mut entelechy_abi::Scope<'_>,
    ) -> Result<Vec<entelechy_abi::Handle>, entelechy_rules::ExecutionError> {
        self.gpu.execute(prepared, module, invocation, scope)
    }
    fn execute_checked(
        &self,
        prepared: &dyn entelechy_rules::Prepared,
        module: &entelechy_ir::Validated,
        invocation: &entelechy_abi::Invocation,
        scope: &mut entelechy_abi::Scope<'_>,
    ) -> Result<entelechy_rules::backend::Checked, entelechy_rules::ExecutionError> {
        self.gpu
            .execute_checked(prepared, module, invocation, scope)
    }
    fn has_device(&self) -> bool {
        true
    }
    fn settle_device(&self) {
        self.gpu.settle_device();
    }
    fn submitted(&self) -> Option<Box<dyn entelechy_rules::Check>> {
        self.gpu.submitted()
    }
    fn download(
        &self,
        device: &(dyn std::any::Any + Send + Sync),
        byte_len: usize,
    ) -> Result<Vec<u32>, String> {
        self.gpu.download(device, byte_len)
    }
    fn same_resident(
        &self,
        a: &(dyn std::any::Any + Send + Sync),
        b: &(dyn std::any::Any + Send + Sync),
        byte_len: usize,
    ) -> Result<bool, String> {
        self.compared
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.gpu.same_resident(a, b, byte_len)
    }
}

#[test]
fn a_small_output_found_unchanged_while_sparing_nothing_rests() {
    // The pick stays 3 while the clock moves. Where the costly Field reads
    // the clock as well, finding the pick unchanged spares nothing, and
    // the pick is compared seldom; where it reads the pick alone, it is
    // compared each frame.
    let compares = |reads_clock: bool| {
        let gpu = gpu()?;
        let compared = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let backend: Box<dyn Backend> = Box::new(Counted {
            gpu,
            compared: std::sync::Arc::clone(&compared),
        });
        let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
        runtime.set_small(0);
        load(
            &mut runtime,
            "kernel test.zero@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.0; } }",
        );
        load(
            &mut runtime,
            "kernel test.clock@1 { requires { field.read; field.write; time.read; } input previous: Rows<Float>; output result: Rows<Float>; compute { return sample(previous) * 0.0 + time(); } }",
        );
        load(
            &mut runtime,
            "kernel test.pick@1 { requires { field.read; field.write; } input clock: Rows<Float>; output result: Rows<Int>; compute { return 3 + int(at(clock, 0) * 0.0); } }",
        );
        load(
            &mut runtime,
            "kernel test.costly@1 { requires { field.read; field.write; } input pick: Rows<Int>; input clock: Rows<Float>; param every: Float = 0.0; output result: Image; compute { return vec4(float(at(pick, 0)) + at(clock, 0) * every + coord().x, 0.0, 0.0, 1.0); } }",
        );
        let costly_clock = if reads_clock {
            "clock.result"
        } else {
            "zero.result"
        };
        let graph = entelechy_scene::parse(&format!(
            "node zero: test.zero@1 {{ domain = 1; }}
             node clock: test.clock@1 {{ previous <~ clock.result from zero.result; domain = 1; }}
             node pick: test.pick@1 {{ clock <- clock.result; domain = 1; }}
             node costly: test.costly@1 {{ pick <- pick.result; clock <- {costly_clock}; every = 1.0; domain = vec2(64, 64); }}
             output result <- costly.result;"
        ))
        .unwrap();
        let mut evaluator = entelechy_graph::Evaluator::new();
        evaluator.set_fusion(false);
        let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
            std::collections::BTreeMap::new();
        let no_params: std::collections::BTreeMap<String, Value> =
            std::collections::BTreeMap::new();
        for k in 1..=40 {
            let context = Context {
                time: k as f64,
                ..Context::default()
            };
            evaluator
                .evaluate(&graph, &mut runtime, &empty, &context, &no_params)
                .unwrap();
        }
        Some(compared.load(std::sync::atomic::Ordering::SeqCst))
    };
    let (Some(sparing), Some(sparing_nothing)) = (compares(false), compares(true)) else {
        return;
    };
    assert!(sparing >= 35, "{sparing}");
    assert!(sparing_nothing <= 16, "{sparing_nothing}");
}

#[test]
fn a_small_output_read_by_a_fused_node_that_runs_all_the_same_rests() {
    // The pick stays 3 while the clock moves, and what reads it is fused
    // into the costly Field, which reads the clock as well: the fused
    // reader has no run of its own, yet it ran with the Field it is part
    // of, so finding the pick unchanged spares nothing and the pick is
    // compared seldom.
    let Some(gpu) = gpu() else { return };
    let compared = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let backend: Box<dyn Backend> = Box::new(Counted {
        gpu,
        compared: std::sync::Arc::clone(&compared),
    });
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    runtime.set_small(0);
    load(
        &mut runtime,
        "kernel test.zero@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.0; } }",
    );
    load(
        &mut runtime,
        "kernel test.clock@1 { requires { field.read; field.write; time.read; } input previous: Rows<Float>; output result: Rows<Float>; compute { return sample(previous) * 0.0 + time(); } }",
    );
    load(
        &mut runtime,
        "kernel test.pick@1 { requires { field.read; field.write; } input clock: Rows<Float>; output result: Rows<Int>; compute { return 3 + int(at(clock, 0) * 0.0); } }",
    );
    load(
        &mut runtime,
        "kernel test.spread@1 { requires { field.read; field.write; } input pick: Rows<Int>; output result: Image; compute { return vec4(float(at(pick, 0)) + coord().x, 0.0, 0.0, 1.0); } }",
    );
    load(
        &mut runtime,
        "kernel test.costly@1 { requires { field.read; field.write; } input spread: Image; input clock: Rows<Float>; output result: Image; compute { return sample(spread) + vec4(at(clock, 0), 0.0, 0.0, 0.0); } }",
    );
    let graph = entelechy_scene::parse(
        "node zero: test.zero@1 { domain = 1; }
         node clock: test.clock@1 { previous <~ clock.result from zero.result; domain = 1; }
         node pick: test.pick@1 { clock <- clock.result; domain = 1; }
         node spread: test.spread@1 { pick <- pick.result; domain = vec2(64, 64); }
         node costly: test.costly@1 { spread <- spread.result; clock <- clock.result; domain = vec2(64, 64); }
         output result <- costly.result;",
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
        std::collections::BTreeMap::new();
    let no_params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    let mut fused = false;
    for k in 1..=40 {
        let context = Context {
            time: k as f64,
            ..Context::default()
        };
        let report = evaluator
            .evaluate(&graph, &mut runtime, &empty, &context, &no_params)
            .unwrap();
        fused |= !report.executed.iter().any(|id| id.0 == "spread");
    }
    assert!(
        fused,
        "the reader of the pick was to be fused into the costly Field"
    );
    let compared = compared.load(std::sync::atomic::Ordering::SeqCst);
    assert!(compared <= 16, "{compared}");
}

#[test]
fn every_wait_for_the_device_is_counted() {
    // A download waits for the run before it; the time it was blocked is
    // the backend's to tell, summed.
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    load(
        &mut runtime,
        "kernel test.heavy@1 { requires { field.write; } output result: Rows<Float>; compute { return loop 4000 with a = float(element()) { a * 0.999 + sin(a) }; } }",
    );
    let graph = entelechy_scene::parse(
        "node heavy: test.heavy@1 { domain = 65536; }
         output result <- heavy.result;",
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
        std::collections::BTreeMap::new();
    let no_params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    let before = runtime.device_waited();
    let report = evaluator
        .evaluate(
            &graph,
            &mut runtime,
            &empty,
            &Context::default(),
            &no_params,
        )
        .unwrap();
    runtime.materialize(report.output).unwrap();
    assert!(runtime.device_waited() > before);
}

#[test]
fn a_clocked_frame_gives_the_devices_busy_time_without_waiting_for_it() {
    // Clocked, each frame's runs are stamped by the device's clock and read
    // once it has done them: a frame later, its busy time is there.
    let Some(gpu) = gpu() else { return };
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    runtime.set_small(0);
    load(
        &mut runtime,
        "kernel test.wave@1 { requires { field.write; time.read; } output result: Image; compute { let p = coord(); return vec4(sin(p.x * 0.01 + time()), cos(p.y * 0.01), 0.0, 1.0); } }",
    );
    let graph = entelechy_scene::parse(
        "node wave: test.wave@1 { domain = vec2(512, 512); } output result <- wave.result;",
    )
    .unwrap();
    let mut evaluator = entelechy_graph::Evaluator::new();
    let empty: std::collections::BTreeMap<String, entelechy_abi::Handle> =
        std::collections::BTreeMap::new();
    let no_params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    assert_eq!(runtime.frame_device_time(), None, "nothing clocked yet");
    runtime.set_clocked(true);
    let mut busy = None;
    for k in 0..200 {
        let context = Context {
            time: k as f64 * 0.1,
            ..Context::default()
        };
        evaluator
            .evaluate(&graph, &mut runtime, &empty, &context, &no_params)
            .unwrap();
        runtime.end_frame();
        busy = runtime.frame_device_time();
        if busy.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    // An adapter without timestamps keeps no clock: nothing to read.
    let Some(busy) = busy else { return };
    assert!(
        busy > std::time::Duration::ZERO && busy < std::time::Duration::from_secs(1),
        "{busy:?}"
    );
    runtime.set_clocked(false);
    assert_eq!(
        runtime.frame_device_time(),
        None,
        "unclocked, nothing is kept"
    );
}

#[test]
fn a_clocked_frames_device_time_is_shared_out_to_the_nodes_that_ran() {
    // Two nodes on the device, clocked: once the device has done a frame,
    // each has its runs' busy time by name, and with what ran between
    // nodes they make up the frame's.
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("entelechy-node-clock-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Offset by 8 texels (past the 1..=2 tiled stencil fusion halo) so `wave`
    // and `blur` stay two distinct GPU nodes with separate device timestamps.
    std::fs::write(
        dir.join("lib.ent"),
        "kernel t.wave@1 { requires { field.write; time.read; } output result: Image; compute { let p = coord(); return vec4(sin(p.x * 0.01 + time()), cos(p.y * 0.01), 0.0, 1.0); } }
kernel t.blur@1 { requires { field.read; field.write; } input picture: Image; output result: Image; compute { let p = coord(); let n = size(picture); return (at(picture, p) + at(picture, min(p + vec2(8.0, 0.0), n - vec2(1.0, 1.0)))) * 0.5; } }",
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "use \"lib.ent\";\nnode wave: t.wave@1 { domain = vec2(512, 512); }\nnode blur: t.blur@1 { picture <- wave.result; }\noutput result <- blur.result;\n",
    )
    .unwrap();
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 26, backend);
    runtime.set_small(0);
    let mut session = entelechy_session::Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.sync();
    assert_eq!(session.device_times(), None, "nothing clocked yet");
    session.set_clocked(true);
    let mut told = None;
    for k in 0..300 {
        let context = Context {
            time: k as f64 * 0.1,
            ..Context::default()
        };
        session.evaluate(&context).unwrap();
        told = session.device_times();
        if told.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let _ = std::fs::remove_dir_all(&dir);
    // An adapter that tells nothing done keeps no clock.
    let Some(times) = told else { return };
    let names: Vec<String> = times.nodes.iter().map(|(n, _)| n.to_string()).collect();
    assert_eq!(names, ["wave", "blur"], "in evaluation order, by name");
    assert!(
        times
            .nodes
            .iter()
            .all(|(_, busy)| *busy > std::time::Duration::ZERO),
        "{times:?}"
    );
    let shared: std::time::Duration = times
        .nodes
        .iter()
        .map(|(_, busy)| *busy)
        .sum::<std::time::Duration>()
        + times.between;
    assert_eq!(
        shared, times.busy,
        "the nodes and what ran between them make up the frame"
    );
    session.set_clocked(false);
    session.evaluate(&Context::default()).unwrap();
    assert_eq!(session.device_times(), None, "unclocked, nothing is told");
}

#[test]
fn two_sessions_on_one_warm_gpu_isolate_clocked_frame_timings() {
    // Regression test: when a target world and an active Shell alternate frames
    // on the same shared `Warm` GPU device, each session must report its own
    // GPU frame time and per-node timestamps instead of being overwritten by
    // the other session's most recent `end_frame()`.
    let Ok(warm) = entelechy_session::Warm::open("gpu", entelechy_session::Limits::default())
    else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("entelechy-warm-clock-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let world_dir = dir.join("world");
    let shell_dir = dir.join("shell");
    std::fs::create_dir_all(&world_dir).unwrap();
    std::fs::create_dir_all(&shell_dir).unwrap();
    std::fs::write(
        world_dir.join("scene.esn"),
        "kernel w.heavy@1 { requires { field.write; time.read; } output result: Image; compute { let p = coord(); let t = time(); let acc = loop 64 with s = 0.0 { s + sin(p.x * 0.02 + float(index()) * 0.1 + t) * cos(p.y * 0.02) }; return vec4(acc * 0.01, 0.2, 0.4, 1.0); } }
node heavy: w.heavy@1 { domain = vec2(512, 512); }
output result <- heavy.result;\n",
    )
    .unwrap();
    std::fs::write(
        shell_dir.join("scene.esn"),
        "kernel s.ui@1 { requires { field.write; time.read; } output result: Image; compute { return vec4(0.1, 0.2, fract(time()), 1.0); } }
node ui_pass: s.ui@1 { domain = vec2(128, 128); }
output result <- ui_pass.result;\n",
    )
    .unwrap();

    let mut world =
        entelechy_session::Session::open_with(&world_dir.join("scene.esn"), None, warm.runtime());
    let mut shell =
        entelechy_session::Session::open_with(&shell_dir.join("scene.esn"), None, warm.runtime());
    world.sync();
    shell.sync();
    world.set_clocked(true);

    let mut world_times = None;
    let mut world_busy = None;
    for k in 0..300 {
        let ctx = Context {
            time: k as f64 * 0.016,
            ..Context::default()
        };
        world.evaluate(&ctx).unwrap();
        // Shell evaluates immediately after world on the same shared Warm GPU!
        shell.evaluate(&ctx).unwrap();
        world_times = world.device_times();
        world_busy = world.frame_device_time();
        if world_times.is_some() && world_busy.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let _ = std::fs::remove_dir_all(&dir);
    let Some(times) = world_times else { return };
    let busy = world_busy.expect("world frame_device_time present");
    assert_eq!(busy, times.busy);
    let names: Vec<String> = times.nodes.iter().map(|(n, _)| n.to_string()).collect();
    assert_eq!(
        names,
        ["heavy"],
        "world must report its own GPU node, never the shell's `ui_pass`"
    );
    assert!(times.busy > std::time::Duration::ZERO, "{times:?}");
}

#[test]
fn a_large_input_on_the_device_lets_its_host_copy_go_once() {
    // An input of a megabyte or more goes on the device as it is read and
    // keeps no copy in Host memory, before any frame runs; read on the
    // processor, it comes back and stays.
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("entelechy-input-copy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("big.bin"), vec![7u8; 300_000]).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "input big: Rows<Int> = bytes \"big.bin\";
kernel t.twice@1 { requires { field.read; field.write; time.read; } input x: Rows<Int>; output result: Rows<Int>; compute { return sample(x) * 2 + int(time()); } }
node twice: t.twice@1 { x <- big; }
output result <- twice.result;
",
    )
    .unwrap();
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut runtime = entelechy_kernel::Runtime::with_backend(1 << 26, backend);
    runtime.set_small(0);
    let mut session = entelechy_session::Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.sync();
    let input = |session: &entelechy_session::Session| {
        session
            .memory_map()
            .held
            .into_iter()
            .find(|entry| entry.owner == "big")
            .expect("the input is held")
            .bytes
    };
    let bytes = input(&session);
    assert_eq!(bytes.device, 300_000 * 4, "on the device as it is read");
    assert_eq!(bytes.host, 0, "its Host copy let go");
    session.evaluate(&Context::default()).unwrap();
    let bytes = input(&session);
    assert_eq!(bytes.device, 300_000 * 4, "the frame reads it there");
    assert_eq!(bytes.host, 0, "and keeps no copy");
    // Read on the processor, the words come back and stay.
    let handle = session.external("big").expect("an input");
    assert_eq!(session.field(handle).unwrap().values()[0], 7);
    session
        .evaluate(&Context {
            time: 1.0,
            ..Context::default()
        })
        .unwrap();
    assert_eq!(input(&session).host, 300_000 * 4, "brought back once, kept");
}

#[test]
fn sparse_tile_worklist_indirect_scatter_stays_on_device_and_matches_cpu() {
    // End-to-end sparse tile dispatch: classify tiles -> exclusive scan ->
    // compact active tile list -> bounded indirect scatter with Combine::Last
    // (`domain = min(max(value(active_count.result), 1), count(tiles)) * 16`).
    // Every pass stays on the device with zero GPU->CPU readback and matches
    // the CPU reference interpreter bit-for-bit across dynamic active counts.
    let Some(gpu) = gpu() else { return };
    let sources = [
        "kernel test.tile_bg@1 {
            requires { field.write; }
            output result: Grid<Vec4>;
            compute {
                let p = coord();
                return vec4(p.x * 0.01, p.y * 0.01, 0.0, 1.0);
            }
        }",
        "kernel test.tile_zeros@1 {
            requires { field.write; }
            output result: Rows<Int>;
            compute { return -1; }
        }",
        "kernel test.tile_flags@1 {
            requires { field.write; time.read; }
            output result: Rows<Int>;
            compute {
                let t = element();
                let phase = int(time() + 0.5);
                if (phase == 0) { return 0; }
                if (phase == 1) {
                    if (t == 1 || t == 5 || t == 10) { return 1; }
                    return 0;
                }
                if (t % 2 == 0 || t == 9) { return 1; }
                return 0;
            }
        }",
        "kernel test.tile_scan@1 {
            requires { field.read; field.write; }
            input flags: Rows<Int>;
            output result: Rows<Int>;
            prefix over flags with sum {
                return int(sample(flags) != 0);
            }
        }",
        "kernel test.tile_count@1 {
            requires { field.read; field.write; }
            input flags: Rows<Int>;
            output result: Rows<Int>;
            compute over flags { return int(sample(flags) != 0); }
            merge(a, b) { return a + b; }
        }",
        "kernel test.tile_compact@1 {
            requires { field.read; field.write; }
            input flags: Rows<Int>;
            input offsets: Rows<Int>;
            input empty: Rows<Int>;
            output result: Rows<Int>;
            struct Pair { at: Int; value: Int; }
            scatter over flags into empty with max {
                let t = element();
                if (at(flags, t) == 0) {
                    return Pair { at: -1, value: 0 };
                }
                return Pair { at: at(offsets, t) - 1, value: t };
            }
        }",
        "kernel test.tile_shade@1 {
            requires { field.read; field.write; time.read; }
            input tiles: Rows<Int>;
            input active: Rows<Int>;
            input target: Grid<Vec4>;
            output result: Grid<Vec4>;
            struct Pair { at: Vec2; value: Vec4; }
            scatter over tiles into target with last {
                let i = element();
                let n_active = at(active, 0);
                let slot = i / 16;
                if (slot >= n_active) {
                    return Pair { at: vec2(-1.0, -1.0), value: vec4(0.0, 0.0, 0.0, 0.0) };
                }
                let tile_id = at(tiles, slot);
                if (tile_id < 0) {
                    return Pair { at: vec2(-1.0, -1.0), value: vec4(0.0, 0.0, 0.0, 0.0) };
                }
                let local = i % 16;
                let tx = tile_id % 4;
                let ty = tile_id / 4;
                let px = tx * 4 + (local % 4);
                let py = ty * 4 + (local / 4);
                let phase = time();
                return Pair {
                    at: vec2(float(px), float(py)),
                    value: vec4(float(tile_id + 1), float(local), phase, 1.0),
                };
            }
        }",
    ];
    let scene = "
        node bg: test.tile_bg@1 { domain = vec2(16, 12); }
        node empty_tiles: test.tile_zeros@1 { domain = 12; }
        node flags: test.tile_flags@1 { domain = 12; }
        node offsets: test.tile_scan@1 { flags <- flags.result; }
        node active: test.tile_count@1 { flags <- flags.result; }
        node tiles: test.tile_compact@1 {
            flags <- flags.result;
            offsets <- offsets.result;
            empty <- empty_tiles.result;
        }
        node shaded: test.tile_shade@1 {
            tiles <- tiles.result;
            active <- active.result;
            target <- bg.result;
            domain = min(max(value(active), 1), count(tiles)) * 16;
        }
        output result <- shaded.result;
    ";
    let graph = entelechy_scene::parse(scene).unwrap();
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut gpu_rt = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    gpu_rt.set_small(0);
    let mut cpu_rt =
        entelechy_kernel::Runtime::with_backend(1 << 24, Box::new(entelechy_cpu::CpuBackend));
    for src in sources {
        load(&mut gpu_rt, src);
        load(&mut cpu_rt, src);
    }
    let mut gpu_eval = entelechy_graph::Evaluator::new();
    let mut cpu_eval = entelechy_graph::Evaluator::new();
    let empty = std::collections::BTreeMap::new();
    let no_params = std::collections::BTreeMap::new();
    for phase in [0.0_f64, 1.0, 2.0] {
        let ctx = Context {
            time: phase,
            ..Context::default()
        };
        let gpu_report = gpu_eval
            .evaluate(&graph, &mut gpu_rt, &empty, &ctx, &no_params)
            .unwrap();
        let cpu_report = cpu_eval
            .evaluate(&graph, &mut cpu_rt, &empty, &ctx, &no_params)
            .unwrap();
        let downloaded: u64 = gpu_report.placements.iter().map(|p| p.downloaded).sum();
        assert_eq!(
            downloaded, 0,
            "phase {phase}: sparse indirect tile scatter must not read back to Host: {:?}",
            gpu_report.placements
        );
        assert_eq!(
            gpu_rt.host().resident_count(),
            gpu_rt.host().live(),
            "phase {phase}: all fields stay device-resident until observed"
        );
        let gpu_pixels = gpu_rt.image(gpu_report.output).unwrap().pixels().to_vec();
        let cpu_pixels = cpu_rt.image(cpu_report.output).unwrap().pixels().to_vec();
        assert_eq!(
            gpu_pixels, cpu_pixels,
            "phase {phase}: GPU sparse indirect tile shading must match CPU bit-for-bit"
        );
    }
}

#[test]
fn chained_dynamic_scatters_reuse_target_in_place_and_protect_static_pinned_and_failures() {
    // Verifies sole-consumer in-place scatter reuse in the graph evaluator:
    //  1) Dynamic intermediates (`dyn_bg -> pass_a -> pass_b -> pass_c`) are
    //     moved in place and chilled immediately while matching CPU bit-for-bit
    //     even when later passes read `at(canvas, p)`.
    //  2) Static frame-0 producers (`static_bg`) are never stolen or re-run.
    //  3) Paused frames (identical context) skip all nodes cleanly via `Cold`.
    //  4) Pinning an intermediate (`pass_b`) disables in-place consumption for
    //     that node so its cached output stays observable and intact.
    //  5) A runtime failure inside a scatter that consumed its base leaves
    //     committed state intact and recovers cleanly on the next valid frame.
    let Some(gpu) = gpu() else { return };
    let sources = [
        "kernel test.static_bg@1 {
            requires { field.write; }
            output result: Grid<Vec4>;
            compute {
                let p = coord();
                return vec4(p.x * 0.05, p.y * 0.05, 0.25, 1.0);
            }
        }",
        "kernel test.dyn_bg@1 {
            requires { field.write; time.read; }
            output result: Grid<Vec4>;
            compute {
                let p = coord();
                return vec4(p.x * 0.02 + time(), p.y * 0.02, 0.5, 1.0);
            }
        }",
        "kernel test.blend_scatter@1 {
            requires { field.read; field.write; time.read; }
            input canvas: Grid<Vec4>;
            param tag: Float = 1.0;
            param stride: Int = 3;
            param denom: Int = 1;
            output result: Grid<Vec4>;
            struct Write { at: Vec2; value: Vec4; }
            scatter over canvas into canvas with last {
                let c = coord();
                let d = domain();
                let i = int(c.y) * int(d.x) + int(c.x);
                let check = i / denom;
                let w = int(size(canvas).x);
                let h = int(size(canvas).y);
                let idx = (i * stride + int(time() * 3.0) + check * 0) % (w * h);
                let p = vec2(float(idx % w), float(idx / w));
                let prev = at(canvas, p);
                return Write {
                    at: p,
                    value: vec4(prev.x + tag, prev.y + 0.25, prev.z + 0.125, 1.0),
                };
            }
        }",
    ];
    let scene = "
        param fail_denom: Int = 1;
        node static_bg: test.static_bg@1 { domain = vec2(16, 12); }
        node dyn_bg: test.dyn_bg@1 { domain = vec2(16, 12); }
        node pass_a: test.blend_scatter@1 {
            canvas <- dyn_bg.result;
            tag = 1.0;
            stride = 5;
            domain = vec2(8, 5);
        }
        node pass_b: test.blend_scatter@1 {
            canvas <- pass_a.result;
            tag = 2.0;
            stride = 7;
            denom = fail_denom;
            domain = vec2(8, 5);
        }
        node pass_c: test.blend_scatter@1 {
            canvas <- pass_b.result;
            tag = 4.0;
            stride = 11;
            domain = vec2(8, 5);
        }
        node from_static: test.blend_scatter@1 {
            canvas <- static_bg.result;
            tag = 8.0;
            stride = 3;
            domain = vec2(6, 4);
        }
        output result <- pass_c.result;
        output static_out <- from_static.result;
    ";
    let graph = entelechy_scene::parse(scene).unwrap();
    let backend: Box<dyn Backend> = Box::new(gpu);
    let mut gpu_rt = entelechy_kernel::Runtime::with_backend(1 << 24, backend);
    gpu_rt.set_small(0);
    let mut cpu_rt =
        entelechy_kernel::Runtime::with_backend(1 << 24, Box::new(entelechy_cpu::CpuBackend));
    for src in sources {
        load(&mut gpu_rt, src);
        load(&mut cpu_rt, src);
    }
    let mut gpu_eval = entelechy_graph::Evaluator::new();
    let mut cpu_eval = entelechy_graph::Evaluator::new();
    let empty = std::collections::BTreeMap::new();
    let no_params = std::collections::BTreeMap::new();

    let id = |name: &str| entelechy_graph::NodeId::from(name);

    // Frames 0..3: dynamic intermediates are moved in place and chilled while
    // `static_bg` stays cached and never re-runs after frame 0.
    for frame in 0..3 {
        let ctx = Context {
            time: frame as f64 + 1.0,
            ..Context::default()
        };
        let gpu_report = gpu_eval
            .evaluate(&graph, &mut gpu_rt, &empty, &ctx, &no_params)
            .unwrap();
        let cpu_report = cpu_eval
            .evaluate(&graph, &mut cpu_rt, &empty, &ctx, &no_params)
            .unwrap();
        assert!(
            gpu_eval.is_cold(&id("dyn_bg")),
            "frame {frame}: dyn_bg chilled"
        );
        assert!(
            gpu_eval.is_cold(&id("pass_a")),
            "frame {frame}: pass_a chilled"
        );
        assert!(
            gpu_eval.is_cold(&id("pass_b")),
            "frame {frame}: pass_b chilled"
        );
        assert!(
            !gpu_eval.is_cold(&id("static_bg"))
                && gpu_eval.cached(&id("static_bg"), "result").is_some(),
            "frame {frame}: static_bg must stay cached"
        );
        if frame > 0 {
            assert!(
                !gpu_report.executed.contains(&id("static_bg")),
                "frame {frame}: static_bg must not re-run"
            );
        }
        assert_eq!(
            gpu_rt.image(gpu_report.outputs[0].1).unwrap().pixels(),
            cpu_rt.image(cpu_report.outputs[0].1).unwrap().pixels(),
            "frame {frame}: chained result must match CPU bit-for-bit"
        );
        assert_eq!(
            gpu_rt.image(gpu_report.outputs[1].1).unwrap().pixels(),
            cpu_rt.image(cpu_report.outputs[1].1).unwrap().pixels(),
            "frame {frame}: static_out must match CPU bit-for-bit"
        );
    }

    // Paused frame (same time as frame 2): `Cold` keys let every node skip.
    let paused_ctx = Context {
        time: 3.0,
        ..Context::default()
    };
    let paused = gpu_eval
        .evaluate(&graph, &mut gpu_rt, &empty, &paused_ctx, &no_params)
        .unwrap();
    assert!(
        paused.executed.is_empty(),
        "paused frame should reuse cached/cold entries without running nodes: {:?}",
        paused.executed
    );

    // Pinning `pass_b` prevents `pass_c` from consuming `pass_b` in place.
    gpu_eval.pin(id("pass_b"));
    cpu_eval.pin(id("pass_b"));
    let pinned_ctx = Context {
        time: 4.0,
        ..Context::default()
    };
    let gpu_pinned = gpu_eval
        .evaluate(&graph, &mut gpu_rt, &empty, &pinned_ctx, &no_params)
        .unwrap();
    let cpu_pinned = cpu_eval
        .evaluate(&graph, &mut cpu_rt, &empty, &pinned_ctx, &no_params)
        .unwrap();
    assert!(
        !gpu_eval.is_cold(&id("pass_b")),
        "pinned pass_b must not be chilled"
    );
    let gpu_b_handle = gpu_eval.cached(&id("pass_b"), "result").unwrap();
    let cpu_b_handle = cpu_eval.cached(&id("pass_b"), "result").unwrap();
    assert_eq!(
        gpu_rt.image(gpu_b_handle).unwrap().pixels(),
        cpu_rt.image(cpu_b_handle).unwrap().pixels(),
        "pinned intermediate pass_b must stay intact and match CPU"
    );
    assert_eq!(
        gpu_rt.image(gpu_pinned.output).unwrap().pixels(),
        cpu_rt.image(cpu_pinned.output).unwrap().pixels(),
        "downstream pass_c must match CPU when producer is pinned"
    );
    gpu_eval.unpin(&id("pass_b"));
    cpu_eval.unpin(&id("pass_b"));

    // Runtime failure inside `pass_b` after consuming `pass_a` in place must
    // fail cleanly and recover bit-identically on the next valid frame.
    let fail_params = std::collections::BTreeMap::from([("fail_denom".to_owned(), Value::Int(0))]);
    let fail_ctx = Context {
        time: 5.0,
        ..Context::default()
    };
    assert!(
        gpu_eval
            .evaluate(&graph, &mut gpu_rt, &empty, &fail_ctx, &fail_params)
            .is_err(),
        "division by zero in pass_b must fail the frame"
    );
    assert!(
        gpu_eval.is_cold(&id("pass_a")) || gpu_eval.cached(&id("pass_a"), "result").is_none(),
        "consumed pass_a must not remain cached after pass_b fails"
    );
    let recover_gpu = gpu_eval
        .evaluate(&graph, &mut gpu_rt, &empty, &fail_ctx, &no_params)
        .unwrap();
    let recover_cpu = cpu_eval
        .evaluate(&graph, &mut cpu_rt, &empty, &fail_ctx, &no_params)
        .unwrap();
    assert_eq!(
        gpu_rt.image(recover_gpu.output).unwrap().pixels(),
        cpu_rt.image(recover_cpu.output).unwrap().pixels(),
        "recovery frame after in-place scatter failure must match CPU bit-for-bit"
    );
}
