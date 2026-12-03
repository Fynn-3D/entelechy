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
