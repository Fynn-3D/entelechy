//! Where a run goes by its size, as the runtime holds it, on IR written
//! here and two backends that run only it: a device and the processor
//! beside it. A run a little too large for the processor goes there when
//! the small runs that read it would otherwise stay on the device beside
//! it, and stays there from then on; with too few such readers it stays
//! on the device, its readers with it.

use std::any::Any;

use entelechy_ir::{Function, Instruction, Mode, Module, Op, Port, PortType, Type, ValueId};
use entelechy_kernel::{
    Backend, Capability, Context, Domain, ExecutionError, Handle, Invocation, Manifest, Prepared,
    Runtime, Scope, Validated, Value,
};

/// Kernel `id`, reading `inputs` images and giving each element of its
/// one image `vec4(1, 0, 0, 1)`; its parameter `which` says nothing.
fn constant(id: &str, inputs: usize) -> Validated {
    let module = Module {
        manifest: Manifest {
            id: id.parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: (0..inputs)
                .map(|k| Port {
                    name: format!("in{k}"),
                    ty: PortType::image(),
                })
                .collect(),
            params: vec![entelechy_ir::Param {
                name: "which".into(),
                ty: Type::Int,
                default: Value::Int(0),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType::image(),
            }],
            memories: vec![],
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![Instruction {
                id: ValueId(0),
                ty: Type::Vec4,
                op: Op::Const(Value::Vec4([1.0, 0.0, 0.0, 1.0])),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    };
    entelechy_ir::validate(module).unwrap()
}

/// What the stub prepares a module to: the value its entry returns.
struct Given([f32; 4]);

impl Prepared for Given {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A backend for the Kernels written here, named `name`, a device when
/// `device`: each element of its output is the value the entry returns.
struct Stub {
    name: &'static str,
    device: bool,
}

impl Backend for Stub {
    fn name(&self) -> &'static str {
        self.name
    }

    fn has_device(&self) -> bool {
        self.device
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        match &module.entry.body[..] {
            [
                Instruction {
                    op: Op::Const(Value::Vec4(value)),
                    ..
                },
            ] => Ok(Box::new(Given(*value))),
            _ => Err("the stub runs a constant alone".into()),
        }
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let Given(value) = prepared.as_any().downcast_ref::<Given>().unwrap();
        let words: Vec<u32> = value.iter().map(|v| v.to_bits()).collect();
        let port = &module.manifest.outputs[0];
        Ok(vec![scope.adopt_storage(
            port.ty.schema.clone(),
            invocation.domain,
            words.repeat(invocation.domain.count()),
        )?])
    }
}

fn invocation(inputs: Vec<Handle>, elements: u32, which: i32) -> Invocation {
    Invocation {
        inputs,
        params: vec![Value::Int(which)],
        domain: Domain::Grid(elements, 1),
        context: Context::default(),
    }
}

/// A device and the processor beside it, the processor taking runs of
/// at most 100 elements of the Kernels written here.
fn runtime() -> Runtime {
    let mut runtime = Runtime::with_backends(
        1 << 16,
        Box::new(Stub {
            name: "device",
            device: true,
        }),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.reader@1", 1).typical_work().max(1);
    runtime.set_small(100 * typical);
    runtime
}

/// Evaluations of a producer of 200 elements, twice what the processor
/// takes, and `readers` runs of 80 elements reading it, each small enough
/// alone: where the producer and the readers went, by evaluation.
fn placed(readers: usize, evaluations: usize) -> Vec<(&'static str, Vec<&'static str>)> {
    let mut runtime = runtime();
    let producer = runtime.load(constant("test.producer@1", 0), "").unwrap();
    let reader = runtime.load(constant("test.reader@1", 1), "").unwrap();
    let mut placed = Vec::new();
    for _ in 0..evaluations {
        runtime.begin_evaluation();
        let made = runtime
            .execute(&producer, &invocation(vec![], 200, 0))
            .unwrap()[0];
        let made_on = runtime.last_placement().unwrap().backend;
        let mut read_on = Vec::new();
        for _ in 0..readers {
            let read = runtime
                .execute(&reader, &invocation(vec![made], 80, 0))
                .unwrap()[0];
            read_on.push(runtime.last_placement().unwrap().backend);
            runtime.host_mut().release(read).unwrap();
        }
        runtime.host_mut().release(made).unwrap();
        placed.push((made_on, read_on));
    }
    placed
}

#[test]
fn a_run_its_small_readers_spare_goes_to_the_processor_with_them() {
    // Six readers spare it 20 elements' work each, more than the 100 it
    // is over by: the first evaluation finds them, the rest hold.
    let placed = placed(6, 4);
    assert_eq!(placed[0], ("device", vec!["device"; 6]));
    for later in &placed[1..] {
        assert_eq!(*later, ("processor", vec!["processor"; 6]));
    }
}

#[test]
fn a_run_keeps_what_its_readers_spared_it_while_none_of_them_runs() {
    // Six readers send the producer to the processor. Then it runs alone,
    // evaluation after evaluation, as it does when what it makes is found
    // unchanged and its readers are passed by: it stays where they sent
    // it, and they find it there when they run again.
    let mut runtime = runtime();
    let producer = runtime.load(constant("test.producer@1", 0), "").unwrap();
    let reader = runtime.load(constant("test.reader@1", 1), "").unwrap();
    let mut placed = Vec::new();
    for evaluation in 0..7 {
        runtime.begin_evaluation();
        let made = runtime
            .execute(&producer, &invocation(vec![], 200, 0))
            .unwrap()[0];
        placed.push(runtime.last_placement().unwrap().backend);
        if !(2..5).contains(&evaluation) {
            for _ in 0..6 {
                let read = runtime
                    .execute(&reader, &invocation(vec![made], 80, 0))
                    .unwrap()[0];
                assert_eq!(
                    runtime.last_placement().unwrap().backend,
                    placed[evaluation],
                    "a reader runs beside what it reads"
                );
                runtime.host_mut().release(read).unwrap();
            }
        }
        runtime.host_mut().release(made).unwrap();
    }
    assert_eq!(placed[0], "device");
    assert_eq!(placed[1..], ["processor"; 6]);
}

#[test]
fn a_run_too_few_readers_spare_stays_on_the_device_with_them() {
    let placed = placed(2, 4);
    for each in &placed {
        assert_eq!(*each, ("device", vec!["device"; 2]));
    }
}

#[test]
fn two_runs_of_one_kernel_apart_by_a_parameter_are_spared_apart() {
    // Of two producers alike but for a parameter, the one six readers
    // spare goes to the processor; the one nothing reads stays.
    let mut runtime = runtime();
    let producer = runtime.load(constant("test.producer@1", 0), "").unwrap();
    let reader = runtime.load(constant("test.reader@1", 1), "").unwrap();
    let mut placed = Vec::new();
    for _ in 0..3 {
        runtime.begin_evaluation();
        let read = runtime
            .execute(&producer, &invocation(vec![], 200, 0))
            .unwrap()[0];
        let read_on = runtime.last_placement().unwrap().backend;
        let alone = runtime
            .execute(&producer, &invocation(vec![], 200, 1))
            .unwrap()[0];
        let alone_on = runtime.last_placement().unwrap().backend;
        for _ in 0..6 {
            let out = runtime
                .execute(&reader, &invocation(vec![read], 80, 0))
                .unwrap()[0];
            runtime.host_mut().release(out).unwrap();
        }
        runtime.host_mut().release(read).unwrap();
        runtime.host_mut().release(alone).unwrap();
        placed.push((read_on, alone_on));
    }
    assert_eq!(placed[0], ("device", "device"));
    assert_eq!(placed[1..], [("processor", "device"); 2]);
}

#[test]
fn a_chain_of_small_runs_goes_to_the_processor_whole() {
    // Six readers of 80 elements spare the middle run of 90 what it needs
    // and more; what is left it spares the head of 200, which its own
    // readers alone (the middle, 10) would leave on the device for the
    // middle to wait on. The chain settles on the processor whole.
    let mut runtime = runtime();
    let head = runtime.load(constant("test.producer@1", 0), "").unwrap();
    let middle = runtime.load(constant("test.middle@1", 1), "").unwrap();
    let reader = runtime.load(constant("test.reader@1", 1), "").unwrap();
    let mut placed = Vec::new();
    for _ in 0..6 {
        runtime.begin_evaluation();
        let made = runtime.execute(&head, &invocation(vec![], 200, 0)).unwrap()[0];
        let head_on = runtime.last_placement().unwrap().backend;
        let passed = runtime
            .execute(&middle, &invocation(vec![made], 90, 0))
            .unwrap()[0];
        let middle_on = runtime.last_placement().unwrap().backend;
        for _ in 0..6 {
            let read = runtime
                .execute(&reader, &invocation(vec![passed], 80, 0))
                .unwrap()[0];
            runtime.host_mut().release(read).unwrap();
        }
        runtime.host_mut().release(passed).unwrap();
        runtime.host_mut().release(made).unwrap();
        placed.push((head_on, middle_on));
    }
    assert_eq!(placed[0], ("device", "device"));
    assert_eq!(placed[4..], [("processor", "processor"); 2]);
}

/// Counting backend that records `prepare` and `finish` calls and can decline
/// specific Kernel IDs.
struct CountingBackend {
    name: &'static str,
    device: bool,
    decline: Option<&'static str>,
    prepared: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finished: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Backend for CountingBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn has_device(&self) -> bool {
        self.device
    }

    fn declines(&self, module: &Validated) -> Option<String> {
        self.decline
            .filter(|id| module.manifest.id.to_string() == *id)
            .map(|_| "declined by test".into())
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        self.prepared
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Stub {
            name: self.name,
            device: self.device,
        }
        .prepare(module)
    }

    fn finish(&self, _prepared: &dyn Prepared) {
        self.finished
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        Stub {
            name: self.name,
            device: self.device,
        }
        .execute(prepared, module, invocation, scope)
    }
}

#[test]
fn finish_ordered_builds_only_on_ordered_backend_without_touching_device() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let dev_prep = Arc::new(AtomicUsize::new(0));
    let dev_fin = Arc::new(AtomicUsize::new(0));
    let ord_prep = Arc::new(AtomicUsize::new(0));
    let ord_fin = Arc::new(AtomicUsize::new(0));
    let mut runtime = Runtime::with_backends(
        1 << 16,
        Box::new(CountingBackend {
            name: "device",
            device: true,
            decline: Some("test.routed@1"),
            prepared: Arc::clone(&dev_prep),
            finished: Arc::clone(&dev_fin),
        }),
        Some(Box::new(CountingBackend {
            name: "processor",
            device: false,
            decline: None,
            prepared: Arc::clone(&ord_prep),
            finished: Arc::clone(&ord_fin),
        })),
    );
    let normal = runtime.load(constant("test.small@1", 0), "").unwrap();
    let routed = runtime.load(constant("test.routed@1", 0), "").unwrap();
    assert_eq!(dev_prep.load(Ordering::SeqCst), 1);
    assert_eq!(ord_prep.load(Ordering::SeqCst), 1);
    assert_eq!(dev_fin.load(Ordering::SeqCst), 0);
    assert_eq!(ord_fin.load(Ordering::SeqCst), 0);

    let preparer = runtime.preparer();
    preparer.finish_ordered(&normal);
    assert_eq!(
        dev_fin.load(Ordering::SeqCst),
        0,
        "finish_ordered must not compile device pipelines"
    );
    assert_eq!(ord_prep.load(Ordering::SeqCst), 2);
    assert_eq!(ord_fin.load(Ordering::SeqCst), 1);
    let stage = |name: &str| {
        runtime
            .progress()
            .now()
            .seeds
            .iter()
            .find(|seed| seed.id.name() == name)
            .map(|seed| seed.stage)
    };
    assert_ne!(
        stage("test.small"),
        Some(entelechy_kernel::Stage::Built),
        "side-channel ordered warmup must not mark a kernel as built on the device"
    );

    // Calling finish_ordered on an already-routed kernel finishes it on ordered
    // without preparing it a second time, and records its primary build stage.
    preparer.finish_ordered(&routed);
    assert_eq!(dev_fin.load(Ordering::SeqCst), 0);
    assert_eq!(ord_prep.load(Ordering::SeqCst), 2);
    assert_eq!(ord_fin.load(Ordering::SeqCst), 2);
    assert_eq!(stage("test.routed"), Some(entelechy_kernel::Stage::Built));
}

#[test]
fn finish_ordered_falls_back_to_main_when_single_backend() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let prep = Arc::new(AtomicUsize::new(0));
    let fin = Arc::new(AtomicUsize::new(0));
    let mut runtime = Runtime::with_backends(
        1 << 16,
        Box::new(CountingBackend {
            name: "jit",
            device: false,
            decline: None,
            prepared: Arc::clone(&prep),
            finished: Arc::clone(&fin),
        }),
        None,
    );
    let version = runtime.load(constant("test.single@1", 0), "").unwrap();
    runtime.preparer().finish_ordered(&version);
    assert_eq!(prep.load(Ordering::SeqCst), 1);
    assert_eq!(fin.load(Ordering::SeqCst), 1);
}

/// Device backend that stores resident buffers as `Vec<u32>` so `download`
/// materializes them into Host memory on promotion.
struct ResidentDevice;

impl Backend for ResidentDevice {
    fn name(&self) -> &'static str {
        "device"
    }

    fn has_device(&self) -> bool {
        true
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        Stub {
            name: "device",
            device: true,
        }
        .prepare(module)
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let Given(value) = prepared.as_any().downcast_ref::<Given>().unwrap();
        let words: Vec<u32> = value.iter().map(|v| v.to_bits()).collect();
        let port = &module.manifest.outputs[0];
        let payload = words.repeat(invocation.domain.count());
        Ok(vec![scope.adopt_resident(
            port.ty.schema.clone(),
            invocation.domain,
            Box::new(payload),
        )?])
    }

    fn download(
        &self,
        device: &(dyn Any + Send + Sync),
        byte_len: usize,
    ) -> Result<Vec<u32>, String> {
        let words = device
            .downcast_ref::<Vec<u32>>()
            .ok_or_else(|| "missing resident payload".to_owned())?;
        Ok(words[..byte_len / 4].to_vec())
    }
}

#[test]
fn few_runs_promote_settled_static_inputs_once_but_stay_on_device_for_active_large_or_compressed() {
    // Budget 4 MiB -> static_promote_cap() == 1 MiB.
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.prod@1", 0).typical_work().max(1);
    runtime.set_small(100 * typical);
    let schema = entelechy_abi::Schema::pixel();
    let producer = runtime.load(constant("test.prod@1", 0), "").unwrap();
    let reader1 = runtime.load(constant("test.read1@1", 1), "").unwrap();
    let reader2 = runtime.load(constant("test.read2@1", 2), "").unwrap();

    // 1. Settled static uncompressed input within cap (64 KiB <= 1 MiB):
    //    `<= FEW_ELEMENTS` promotes it once into Host memory and runs on processor.
    let static_small = runtime
        .host_mut()
        .adopt_resident(
            schema.clone(),
            Domain::Grid(64, 64),
            Box::new(vec![0u32; 64 * 64 * 4]),
        )
        .unwrap();
    assert!(runtime.host().data(static_small).is_err());
    runtime.begin_evaluation();
    let out = runtime
        .execute(&reader1, &invocation(vec![static_small], 1, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    assert_eq!(runtime.last_held_on_device(), 0);
    assert!(
        runtime.host().data(static_small).is_ok(),
        "settled static input promoted once into Host memory"
    );
    runtime.host_mut().release(out).unwrap();

    // 2. `> FEW_ELEMENTS` (`small` budget) run does NOT promote a device-only input.
    let static_for_small = runtime
        .host_mut()
        .adopt_resident(
            schema.clone(),
            Domain::Grid(32, 32),
            Box::new(vec![0u32; 32 * 32 * 4]),
        )
        .unwrap();
    let out = runtime
        .execute(&reader1, &invocation(vec![static_for_small], 80, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    assert!(runtime.host().data(static_for_small).is_err());
    runtime.host_mut().release(out).unwrap();

    // 3. Oversized (> cap) static input stays on device even for `domain = 1`.
    let static_huge = runtime
        .host_mut()
        .adopt_resident(
            schema.clone(),
            Domain::Grid(512, 256),
            Box::new(vec![0u32; 512 * 256 * 4]),
        )
        .unwrap();
    let out = runtime
        .execute(&reader1, &invocation(vec![static_huge], 1, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    assert_eq!(runtime.last_held_on_device(), 512 * 256 * 16);
    assert!(runtime.host().data(static_huge).is_err());
    runtime.host_mut().release(out).unwrap();

    // 4. Aggregate of multiple settled inputs exceeding cap stays on device.
    let half_a = runtime
        .host_mut()
        .adopt_resident(
            schema.clone(),
            Domain::Grid(256, 192),
            Box::new(vec![0u32; 256 * 192 * 4]),
        )
        .unwrap();
    let half_b = runtime
        .host_mut()
        .adopt_resident(
            schema.clone(),
            Domain::Grid(256, 192),
            Box::new(vec![0u32; 256 * 192 * 4]),
        )
        .unwrap();
    let out = runtime
        .execute(&reader2, &invocation(vec![half_a, half_b], 1, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    assert!(runtime.host().data(half_a).is_err());
    assert!(runtime.host().data(half_b).is_err());
    runtime.host_mut().release(out).unwrap();

    // 5. Block-compressed resident texture never promotes.
    let compressed = runtime
        .host_mut()
        .adopt_resident_bytes(schema.clone(), Domain::Grid(4, 4), 16, Box::new(()))
        .unwrap();
    let out = runtime
        .execute(&reader1, &invocation(vec![compressed], 1, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    assert!(runtime.host().data(compressed).is_err());
    runtime.host_mut().release(out).unwrap();

    // 6. Active `fresh` (Frame 1) and `prev_fresh` (Frame 2) device outputs hold
    //    `few` readers on device; once settled (Frame 3), promotes once.
    runtime.begin_evaluation();
    let made = runtime
        .execute(&producer, &invocation(vec![], 1000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    let r1 = runtime
        .execute(&reader1, &invocation(vec![made], 1, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "device",
        "same-frame fresh GPU output stays on device"
    );
    runtime.host_mut().release(r1).unwrap();

    runtime.begin_evaluation();
    let r2 = runtime
        .execute(&reader1, &invocation(vec![made], 1, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "device",
        "previous-frame in-flight GPU output stays on device"
    );
    runtime.host_mut().release(r2).unwrap();

    runtime.begin_evaluation();
    let r3 = runtime
        .execute(&reader1, &invocation(vec![made], 1, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "processor",
        "settled cached GPU output promotes once into Host memory"
    );
    assert!(runtime.host().data(made).is_ok());
    runtime.host_mut().release(r3).unwrap();
    runtime.host_mut().release(made).unwrap();
}

#[test]
fn prefers_prefetch_and_cross_residency_same_words() {
    use entelechy_abi::{Domain, FieldData, Scalar, Schema};

    struct CrossDevice;
    impl Backend for CrossDevice {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn declines(&self, module: &Validated) -> Option<String> {
            (module.manifest.id.to_string() == "test.declined@1").then(|| "declined".into())
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([0.0; 4])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![7u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_resident(
                port.ty.schema.clone(),
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn download(
            &self,
            device: &(dyn Any + Send + Sync),
            _byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            Ok(device.downcast_ref::<Vec<u32>>().unwrap().clone())
        }
    }

    struct AnyProcessor;
    impl Backend for AnyProcessor {
        fn name(&self) -> &'static str {
            "processor"
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([0.0; 4])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![0u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_storage(
                port.ty.schema.clone(),
                invocation.domain,
                words,
            )?])
        }
    }

    let long_module = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.long@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![entelechy_ir::Param {
                name: "which".into(),
                ty: Type::Int,
                default: Value::Int(0),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType::image(),
            }],
            memories: vec![],
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Vec4,
                    op: Op::Const(Value::Vec4([1.0, 0.0, 0.0, 1.0])),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Vec4,
                    op: Op::Loop {
                        count: 500,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: entelechy_ir::Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(2),
                                    ty: Type::Vec4,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(3),
                                    ty: Type::Vec4,
                                    op: Op::Loop {
                                        count: 500,
                                        bound: None,
                                        init: ValueId(2),
                                        until: None,
                                        body: entelechy_ir::Block {
                                            body: vec![Instruction {
                                                id: ValueId(4),
                                                ty: Type::Vec4,
                                                op: Op::Carried,
                                            }],
                                            result: ValueId(4),
                                        },
                                    },
                                },
                            ],
                            result: ValueId(3),
                        },
                    },
                },
            ],
            results: vec![ValueId(1)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let mut runtime =
        Runtime::with_backends(1 << 20, Box::new(CrossDevice), Some(Box::new(AnyProcessor)));
    let declined = runtime.load(constant("test.declined@1", 0), "").unwrap();
    let short = runtime.load(constant("test.short@1", 0), "").unwrap();
    let long = runtime.load(long_module, "").unwrap();

    // Declined -> prefers_prefetch = true.
    let h = runtime
        .execute(&declined, &invocation(vec![], 1, 0))
        .unwrap()[0];
    assert!(
        runtime
            .last_placement()
            .unwrap()
            .routed
            .as_ref()
            .unwrap()
            .prefers_prefetch()
    );
    runtime.host_mut().release(h).unwrap();

    // Cheap `<= FEW_ELEMENTS` -> prefers_prefetch = false.
    let h = runtime.execute(&short, &invocation(vec![], 1, 0)).unwrap()[0];
    assert!(
        !runtime
            .last_placement()
            .unwrap()
            .routed
            .as_ref()
            .unwrap()
            .prefers_prefetch()
    );
    runtime.host_mut().release(h).unwrap();

    // Long `<= FEW_ELEMENTS` (`work > FEW_LONG_WORK`) -> prefers_prefetch = true.
    let h = runtime.execute(&long, &invocation(vec![], 1, 0)).unwrap()[0];
    assert!(
        runtime
            .last_placement()
            .unwrap()
            .routed
            .as_ref()
            .unwrap()
            .prefers_prefetch()
    );
    runtime.host_mut().release(h).unwrap();

    // `same_words` compares Host vs device-resident Fields accurately.
    let schema = Schema::new(vec![Scalar::Int]);
    let domain = Domain::Rows(4);
    let host_same = runtime
        .host_mut()
        .adopt(FieldData::from_storage(schema.clone(), domain, vec![7, 7, 7, 7]).unwrap())
        .unwrap();
    let host_diff = runtime
        .host_mut()
        .adopt(FieldData::from_storage(schema.clone(), domain, vec![7, 7, 7, 8]).unwrap())
        .unwrap();
    let dev = runtime
        .host_mut()
        .adopt_resident(schema.clone(), domain, Box::new(vec![7u32, 7, 7, 7]))
        .unwrap();
    let compressed = runtime
        .host_mut()
        .adopt_resident_bytes(schema, domain, 16, Box::new(vec![7u32, 7, 7, 7]))
        .unwrap();

    assert!(runtime.same_words(host_same, dev));
    assert!(runtime.same_words(dev, host_same));
    assert!(!runtime.same_words(host_diff, dev));
    assert!(!runtime.same_words(host_same, compressed));
}

#[test]
fn diamond_dag_sparing_does_not_compound_exponentially() {
    // Reproduces the 10-stage diamond DAG shape of `parallel.entpkg/graphs/sort.esn`:
    // each stage has `zeros(order, keys)` and `placed(order, zeros, keys)`. Without
    // budget conservation (`spare / distinct_producers`), `spared` doubles per stage
    // across frames (`> 2^12 * small`) and pulls a heavy upstream GPU producer onto
    // the CPU/JIT processor.
    let mut runtime = runtime();
    let heavy = runtime.load(constant("test.heavy@1", 0), "").unwrap();
    let keys = runtime.load(constant("test.keys@1", 1), "").unwrap();
    let zeros = runtime.load(constant("test.zeros@1", 2), "").unwrap();
    let placed_k = runtime.load(constant("test.placed@1", 3), "").unwrap();

    // `small` is 100 elements; `heavy` is 2_000 elements (20x `small`).
    for eval in 0..25 {
        runtime.begin_evaluation();
        let h_heavy = runtime
            .execute(&heavy, &invocation(vec![], 2_000, 0))
            .unwrap()[0];
        assert_eq!(
            runtime.last_placement().unwrap().backend,
            "device",
            "heavy upstream producer must stay on device on evaluation {eval}"
        );
        let h_keys = runtime
            .execute(&keys, &invocation(vec![h_heavy], 80, 0))
            .unwrap()[0];
        let mut order = h_keys;
        let mut intermediates = Vec::new();
        for stage in 0..10 {
            let h_zeros = runtime
                .execute(&zeros, &invocation(vec![order, h_keys], 70, stage))
                .unwrap()[0];
            let h_placed = runtime
                .execute(
                    &placed_k,
                    &invocation(vec![order, h_zeros, h_keys], 75, stage),
                )
                .unwrap()[0];
            intermediates.push(h_zeros);
            intermediates.push(h_placed);
            order = h_placed;
        }
        for h in intermediates {
            runtime.host_mut().release(h).unwrap();
        }
        runtime.host_mut().release(h_keys).unwrap();
        runtime.host_mut().release(h_heavy).unwrap();
    }
}

#[test]
fn multi_port_reader_does_not_multiply_spared_budget() {
    // A producer of 150 elements (`small = 100`, needs 50 spared) read three times
    // by a single 80-element reader (which can spare at most 20) must receive 20,
    // not 3 * 20 = 60, and therefore stay on the device.
    let mut runtime = runtime();
    let producer = runtime.load(constant("test.prod@1", 0), "").unwrap();
    let reader3 = runtime.load(constant("test.read3@1", 3), "").unwrap();

    for eval in 0..5 {
        runtime.begin_evaluation();
        let made = runtime
            .execute(&producer, &invocation(vec![], 150, 0))
            .unwrap()[0];
        assert_eq!(
            runtime.last_placement().unwrap().backend,
            "device",
            "single reader reading multiple ports must not multiply spared budget (eval {eval})"
        );
        let out = runtime
            .execute(&reader3, &invocation(vec![made, made, made], 80, 0))
            .unwrap()[0];
        runtime.host_mut().release(out).unwrap();
        runtime.host_mut().release(made).unwrap();
    }
}

#[test]
fn wide_fanout_sparing_is_capped_by_max_spared_multiple() {
    // Even 32 small readers (each sparing 80, raw sum 2_560) must not pull a heavy
    // producer beyond `small * (1 + MAX_SPARED_MULTIPLE)` onto the processor.
    let mut runtime = runtime();
    let producer = runtime.load(constant("test.wide_prod@1", 0), "").unwrap();
    let reader = runtime.load(constant("test.wide_read@1", 1), "").unwrap();
    let heavy_elems = (entelechy_kernel::MAX_SPARED_MULTIPLE as u32 + 3) * 100;

    for eval in 0..5 {
        runtime.begin_evaluation();
        let made = runtime
            .execute(&producer, &invocation(vec![], heavy_elems, 0))
            .unwrap()[0];
        assert_eq!(
            runtime.last_placement().unwrap().backend,
            "device",
            "wide fan-out sparing must stay capped on eval {eval}"
        );
        for _ in 0..32 {
            let out = runtime
                .execute(&reader, &invocation(vec![made], 20, 0))
                .unwrap()[0];
            runtime.host_mut().release(out).unwrap();
        }
        runtime.host_mut().release(made).unwrap();
    }
}

#[test]
fn gpu_consumed_ordered_producer_promotes_to_device_and_chains_upstream() {
    // Two `> FEW_ELEMENTS` producers (`512` Vec4 elements = 8 KiB >= DEVICE_PROMOTE_BYTES)
    // sized under `small = 1_000 * typical` start on `"processor"`, while a heavy
    // `5_000`-element GPU consumer reads the second producer. Single-frame
    // transitive device affinity promotes both upstream producers onto `"device"`
    // together on the very next evaluation, eliminating repeated Host->GPU uploads.
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.aff_a@1", 0).typical_work().max(1);
    runtime.set_small(1_000 * typical);
    let prod_a = runtime.load(constant("test.aff_a@1", 0), "").unwrap();
    let prod_b = runtime.load(constant("test.aff_b@1", 1), "").unwrap();
    let gpu_view = runtime.load(constant("test.aff_view@1", 1), "").unwrap();

    let mut placements = Vec::new();
    for _ in 0..4 {
        runtime.begin_evaluation();
        let a = runtime
            .execute(&prod_a, &invocation(vec![], 512, 0))
            .unwrap()[0];
        let a_on = runtime.last_placement().unwrap().backend;
        let b = runtime
            .execute(&prod_b, &invocation(vec![a], 512, 0))
            .unwrap()[0];
        let b_on = runtime.last_placement().unwrap().backend;
        let v = runtime
            .execute(&gpu_view, &invocation(vec![b], 5_000, 0))
            .unwrap()[0];
        let v_on = runtime.last_placement().unwrap().backend;
        placements.push((a_on, b_on, v_on));
        runtime.host_mut().release(v).unwrap();
        runtime.host_mut().release(b).unwrap();
        runtime.host_mut().release(a).unwrap();
    }

    assert_eq!(placements[0], ("processor", "processor", "device"));
    assert_eq!(placements[1], ("device", "device", "device"));
    assert_eq!(placements[2], ("device", "device", "device"));
    assert_eq!(placements[3], ("device", "device", "device"));
}

#[test]
fn tiny_few_element_control_producer_stays_on_processor_when_read_by_device() {
    // A 1-element control struct (`<= FEW_ELEMENTS`, 16 bytes) read by a heavy
    // GPU consumer must stay on `"processor"` forever.
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.ctrl@1", 0).typical_work().max(1);
    runtime.set_small(1_000 * typical);
    let ctrl = runtime.load(constant("test.ctrl@1", 0), "").unwrap();
    let gpu_view = runtime.load(constant("test.ctrl_view@1", 1), "").unwrap();

    for eval in 0..5 {
        runtime.begin_evaluation();
        let c = runtime.execute(&ctrl, &invocation(vec![], 1, 0)).unwrap()[0];
        assert_eq!(
            runtime.last_placement().unwrap().backend,
            "processor",
            "1-element control node must stay on processor (eval {eval})"
        );
        let v = runtime
            .execute(&gpu_view, &invocation(vec![c], 5_000, 0))
            .unwrap()[0];
        assert_eq!(runtime.last_placement().unwrap().backend, "device");
        runtime.host_mut().release(v).unwrap();
        runtime.host_mut().release(c).unwrap();
    }
}

#[test]
fn host_forced_reader_vetoes_device_promotion() {
    // When a `512`-element (`8 KiB`) producer feeds both a GPU consumer and a
    // `prefer_host` (`execute_for_host`) consumer, Host demand vetoes GPU
    // promotion so the Field never bounces across PCIe.
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.veto_p@1", 0).typical_work().max(1);
    runtime.set_small(1_000 * typical);
    let prod = runtime.load(constant("test.veto_p@1", 0), "").unwrap();
    let gpu_view = runtime.load(constant("test.veto_gpu@1", 1), "").unwrap();
    let host_reader = runtime.load(constant("test.veto_host@1", 1), "").unwrap();

    for eval in 0..5 {
        runtime.begin_evaluation();
        let p = runtime.execute(&prod, &invocation(vec![], 512, 0)).unwrap()[0];
        assert_eq!(
            runtime.last_placement().unwrap().backend,
            "processor",
            "host-forced consumer must veto device promotion (eval {eval})"
        );
        let v = runtime
            .execute(&gpu_view, &invocation(vec![p], 5_000, 0))
            .unwrap()[0];
        assert_eq!(runtime.last_placement().unwrap().backend, "device");
        let h = runtime
            .execute_for_host(&host_reader, &invocation(vec![p], 32, 0))
            .unwrap()[0];
        assert_eq!(runtime.last_placement().unwrap().backend, "processor");
        runtime.host_mut().release(h).unwrap();
        runtime.host_mut().release(v).unwrap();
        runtime.host_mut().release(p).unwrap();
    }
}

#[test]
fn gpu_batch_few_run_reading_large_inflight_weights_stays_on_device() {
    // A 32-element (`>= GPU_BATCH_MIN_ELEMENTS`) long compute run (`work > FEW_LONG_WORK`)
    // reading a 256 KiB (`> GPU_BATCH_FRESH_BYTES`) in-flight GPU weight buffer
    // must stay on `"device"` rather than stalling and downloading 256 KiB.
    let long_batch = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.long_batch@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![Port {
                name: "weights".into(),
                ty: PortType::image(),
            }],
            params: vec![entelechy_ir::Param {
                name: "which".into(),
                ty: Type::Int,
                default: Value::Int(0),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType::image(),
            }],
            memories: vec![],
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Vec4,
                    op: Op::Const(Value::Vec4([1.0, 0.0, 0.0, 1.0])),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Vec4,
                    op: Op::Loop {
                        count: 4_000,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: entelechy_ir::Block {
                            body: vec![Instruction {
                                id: ValueId(2),
                                ty: Type::Vec4,
                                op: Op::Carried,
                            }],
                            result: ValueId(2),
                        },
                    },
                },
            ],
            results: vec![ValueId(1)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    struct BatchDevice;
    impl Backend for BatchDevice {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([1.0, 0.0, 0.0, 1.0])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![0u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_resident(
                port.ty.schema.clone(),
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn download(
            &self,
            device: &(dyn Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            let words = device.downcast_ref::<Vec<u32>>().unwrap();
            Ok(words[..byte_len / 4].to_vec())
        }
    }

    struct AnyBatchProcessor;
    impl Backend for AnyBatchProcessor {
        fn name(&self) -> &'static str {
            "processor"
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([0.0; 4])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![0u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_storage(
                port.ty.schema.clone(),
                invocation.domain,
                words,
            )?])
        }
    }

    let mut runtime = Runtime::with_backends(
        8 << 20,
        Box::new(BatchDevice),
        Some(Box::new(AnyBatchProcessor)),
    );
    let typical = constant("test.weights@1", 0).typical_work().max(1);
    runtime.set_small(1_000 * typical);
    let weights_k = runtime.load(constant("test.weights@1", 0), "").unwrap();
    let batch_k = runtime.load(long_batch, "").unwrap();

    runtime.begin_evaluation();
    // 16,384 Vec4 elements = 256 KiB in-flight on device.
    let w = runtime
        .execute(&weights_k, &invocation(vec![], 16_384, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    // 32-element batch (`>= GPU_BATCH_MIN_ELEMENTS`) with work > FEW_LONG_WORK
    // reading 256 KiB in-flight GPU weights must stay on device (zero download).
    let out = runtime
        .execute(&batch_k, &invocation(vec![w], 32, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "device",
        "32-element batch reading 256 KiB GPU weights must not stall/download to CPU"
    );
    assert!(
        runtime.host().data(w).is_err(),
        "GPU weights must remain device-only without download"
    );
    runtime.host_mut().release(out).unwrap();
    runtime.host_mut().release(w).unwrap();
}

#[test]
fn device_consumed_multi_hop_chain_promotes_all_hops_in_one_frame() {
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.hop_a@1", 0).typical_work().max(1);
    runtime.set_small(4_096 * typical);
    let hop_a = runtime.load(constant("test.hop_a@1", 0), "").unwrap();
    let hop_b = runtime.load(constant("test.hop_b@1", 1), "").unwrap();
    let hop_c = runtime.load(constant("test.hop_c@1", 1), "").unwrap();
    let render = runtime.load(constant("test.hop_render@1", 1), "").unwrap();

    // Frame 1: a -> b -> c all run on processor (each 512 * 16 B = 8 KiB),
    // then large GPU render reads c. All three hops must promote at once.
    runtime.begin_evaluation();
    let a1 = runtime
        .execute(&hop_a, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let b1 = runtime
        .execute(&hop_b, &invocation(vec![a1], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let c1 = runtime
        .execute(&hop_c, &invocation(vec![b1], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let r1 = runtime
        .execute(&render, &invocation(vec![c1], 10_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    // Frame 2: ALL THREE hops (a, b, c) land on device immediately in one frame!
    runtime.begin_evaluation();
    let a2 = runtime
        .execute(&hop_a, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    let b2 = runtime
        .execute(&hop_b, &invocation(vec![a2], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    let c2 = runtime
        .execute(&hop_c, &invocation(vec![b2], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    let r2 = runtime
        .execute(&render, &invocation(vec![c2], 10_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    for h in [a1, b1, c1, r1, a2, b2, c2, r2] {
        runtime.host_mut().release(h).unwrap();
    }
}

#[test]
fn long_few_feedback_reader_transitively_vetoes_small_chain_gpu_promotion() {
    // Models a hybrid interactive scene (`pkf (256 elems, 4 KiB)` -> `meta (32 elems)` ->
    // `gpu_view (10_000 elems)` AND `<~ state (1 elem, work > FEW_LONG_WORK)`):
    // once the long `<= FEW_ELEMENTS` feedback reader consumes `meta` from the
    // previous frame, both `meta` and its small upstream producer `pkf` stay on
    // `"processor"` permanently (even on frames where `state` is cached),
    // preventing mid-frame GPU->CPU flush/download stalls.
    let long_state_mod = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.long_state@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![Port {
                name: "prev_meta".into(),
                ty: PortType::image(),
            }],
            params: vec![entelechy_ir::Param {
                name: "which".into(),
                ty: Type::Int,
                default: Value::Int(0),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType::image(),
            }],
            memories: vec![],
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Vec4,
                    op: Op::Const(Value::Vec4([1.0, 0.0, 0.0, 1.0])),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Vec4,
                    op: Op::Loop {
                        count: 60_000,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: entelechy_ir::Block {
                            body: vec![Instruction {
                                id: ValueId(2),
                                ty: Type::Vec4,
                                op: Op::Carried,
                            }],
                            result: ValueId(2),
                        },
                    },
                },
            ],
            results: vec![ValueId(1)],
            bindings: vec![],
        },
        init: None,
        merge: None,
    })
    .unwrap();
    assert!(2 * long_state_mod.typical_work() > entelechy_kernel::FEW_LONG_WORK);

    struct AnyDev;
    impl Backend for AnyDev {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([0.0; 4])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![0u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_resident(
                port.ty.schema.clone(),
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn download(
            &self,
            device: &(dyn Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            let words = device.downcast_ref::<Vec<u32>>().unwrap();
            Ok(words[..byte_len / 4].to_vec())
        }
    }

    struct AnyProc;
    impl Backend for AnyProc {
        fn name(&self) -> &'static str {
            "processor"
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given([0.0; 4])))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let port = &module.manifest.outputs[0];
            let words = vec![0u32; invocation.domain.count() * port.ty.schema.value_words()];
            Ok(vec![scope.adopt_storage(
                port.ty.schema.clone(),
                invocation.domain,
                words,
            )?])
        }
    }

    let mut runtime = Runtime::with_backends(1 << 20, Box::new(AnyDev), Some(Box::new(AnyProc)));
    let typical = constant("test.pkf@1", 0).typical_work().max(1);
    runtime.set_small(4_096 * typical);
    let pkf_k = runtime.load(constant("test.pkf@1", 0), "").unwrap();
    let meta_k = runtime.load(constant("test.meta@1", 1), "").unwrap();
    let gpu_k = runtime.load(constant("test.view@1", 1), "").unwrap();
    let state_k = runtime.load(long_state_mod, "").unwrap();

    // Frame 1: `pkf` (512 elems = 8 KiB) -> `meta` (32 elems) -> `gpu_view`.
    // `gpu_view` promotes `pkf` to GPU before `state` sees `meta` via `<~`.
    runtime.begin_evaluation();
    let pkf1 = runtime
        .execute(&pkf_k, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let meta1 = runtime
        .execute(&meta_k, &invocation(vec![pkf1], 32, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let view1 = runtime
        .execute(&gpu_k, &invocation(vec![meta1], 10_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    // Frame 2: `state` (`Why::Few { long: true }`) reads `meta1` via `<~`,
    // transitively vetoing `meta` and `pkf` from GPU promotion.
    runtime.begin_evaluation();
    let st2 = runtime
        .execute(&state_k, &invocation(vec![meta1], 2, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let pkf2 = runtime
        .execute(&pkf_k, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "processor",
        "transitive host veto must keep pkf on processor"
    );
    let meta2 = runtime
        .execute(&meta_k, &invocation(vec![pkf2], 32, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let view2 = runtime
        .execute(&gpu_k, &invocation(vec![meta2], 10_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    // Frame 3: even when `state` is cached (does not run), `host_vetoed`
    // remembers the veto so `pkf` and `meta` never oscillate back to GPU!
    runtime.begin_evaluation();
    let pkf3 = runtime
        .execute(&pkf_k, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let meta3 = runtime
        .execute(&meta_k, &invocation(vec![pkf3], 32, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let view3 = runtime
        .execute(&gpu_k, &invocation(vec![meta3], 10_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");

    for h in [
        pkf1, meta1, view1, st2, pkf2, meta2, view2, pkf3, meta3, view3,
    ] {
        runtime.host_mut().release(h).unwrap();
    }
}

#[test]
fn large_gpu_buffer_is_not_vetoed_by_host_probe_and_veto_recovers_after_removal() {
    let mut runtime = Runtime::with_backends(
        1 << 22,
        Box::new(ResidentDevice),
        Some(Box::new(Stub {
            name: "processor",
            device: false,
        })),
    );
    let typical = constant("test.big_buf@1", 0).typical_work().max(1);
    // High `small` threshold so both large (128 KiB) and small (8 KiB) producers
    // start on processor and rely on `device_wanted` for GPU promotion.
    runtime.set_small(20_000 * typical);

    let big_k = runtime.load(constant("test.big_buf@1", 0), "").unwrap();
    let small_k = runtime.load(constant("test.small_buf@1", 0), "").unwrap();
    let gpu_k = runtime.load(constant("test.gpu_use@1", 1), "").unwrap();
    let host_k = runtime.load(constant("test.host_probe@1", 1), "").unwrap();

    // Part 1: A large producer (`8_192` Vec4 = 128 KiB > GPU_BATCH_FRESH_BYTES)
    // read by BOTH a GPU consumer and a `prefer_host` probe must NOT be vetoed
    // onto CPU — it promotes onto GPU on the next frame.
    runtime.begin_evaluation();
    let big1 = runtime
        .execute(&big_k, &invocation(vec![], 8_192, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let g1 = runtime
        .execute(&gpu_k, &invocation(vec![big1], 30_000, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "device");
    let h1 = runtime
        .execute_for_host(&host_k, &invocation(vec![big1], 4, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");

    runtime.begin_evaluation();
    let big2 = runtime
        .execute(&big_k, &invocation(vec![], 8_192, 0))
        .unwrap()[0];
    assert_eq!(
        runtime.last_placement().unwrap().backend,
        "device",
        "large >64 KiB GPU-consumed buffer must not be vetoed onto CPU by a Host probe"
    );
    for h in [big1, g1, h1, big2] {
        runtime.host_mut().release(h).unwrap();
    }

    // Part 2: A small producer (`512` Vec4 = 8 KiB <= GPU_BATCH_FRESH_BYTES)
    // IS vetoed while the Host probe runs, stays vetoed across idle/cached frames,
    // and recovers onto GPU once the Host probe is removed (hot-reload topology edit).
    runtime.begin_evaluation();
    let s0 = runtime
        .execute(&small_k, &invocation(vec![], 512, 0))
        .unwrap()[0];
    let hs0 = runtime
        .execute_for_host(&host_k, &invocation(vec![s0], 4, 0))
        .unwrap()[0];
    let gs0 = runtime
        .execute(&gpu_k, &invocation(vec![s0], 30_000, 0))
        .unwrap()[0];
    for h in [s0, hs0, gs0] {
        runtime.host_mut().release(h).unwrap();
    }

    // Idle evaluations where `small_k` is cached (does not execute) must NOT decay TTL.
    for _ in 0..5 {
        runtime.begin_evaluation();
    }

    // Next active frame without Host probe: still vetoed (grace TTL = 2 -> 1).
    runtime.begin_evaluation();
    let s1 = runtime
        .execute(&small_k, &invocation(vec![], 512, 0))
        .unwrap()[0];
    assert_eq!(runtime.last_placement().unwrap().backend, "processor");
    let gs1 = runtime
        .execute(&gpu_k, &invocation(vec![s1], 30_000, 0))
        .unwrap()[0];
    runtime.host_mut().release(gs1).unwrap();
    runtime.host_mut().release(s1).unwrap();

    // After Host reader stays absent across active GPU-consumed frames, veto expires
    // and `small_k` cleanly promotes onto GPU without restarting the runtime.
    let mut recovered_on_device = false;
    for _ in 0..5 {
        runtime.begin_evaluation();
        let s = runtime
            .execute(&small_k, &invocation(vec![], 512, 0))
            .unwrap()[0];
        if runtime.last_placement().unwrap().backend == "device" {
            recovered_on_device = true;
        }
        let g = runtime
            .execute(&gpu_k, &invocation(vec![s], 30_000, 0))
            .unwrap()[0];
        runtime.host_mut().release(g).unwrap();
        runtime.host_mut().release(s).unwrap();
        if recovered_on_device {
            break;
        }
    }
    assert!(
        recovered_on_device,
        "small producer should automatically recover onto GPU after Host reader is removed"
    );
}
