//! Composition as the evaluator holds it, on a graph and IR written here
//! and a backend that runs only that IR: nodes bind Kernels by id, a node
//! runs again only when what it reads changed, a failure names its node
//! and keeps the last good results, and a malformed graph is refused
//! before anything runs.

use std::any::Any;
use std::collections::BTreeMap;

use entelechy_graph::{
    Binding, Context, Domain, DomainSpec, EvaluateError, Evaluator, Graph, GraphError, Node,
    NodeId, Report, Source,
};
use entelechy_ir::{Function, Instruction, Mode, Module, Op, Port, PortType, Type, ValueId};
use entelechy_kernel::{
    Backend, Capability, ExecutionError, Handle, Invocation, Manifest, Prepared, Runtime, Scope,
    Validated, Value,
};

/// Kernel `id` reading one image `source` when `reads`, giving each
/// element `vec4(red, 0, 0, 1)`, plus the whole seconds of the clock when
/// it requires `time.read`.
fn kernel(id: &str, red: f32, reads: bool, requires: &[Capability]) -> Validated {
    let mut requires: Vec<Capability> = requires.to_vec();
    requires.push(Capability::FieldWrite);
    if reads {
        requires.push(Capability::FieldRead);
    }
    let image = |name: &str| Port {
        name: name.into(),
        ty: PortType::image(),
    };
    let module = Module {
        manifest: Manifest {
            id: id.parse().unwrap(),
            mode: Mode::Map,
            requires: requires.into_iter().collect(),
            inputs: if reads { vec![image("source")] } else { vec![] },
            params: vec![],
            outputs: vec![image("result")],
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
                op: Op::Const(Value::Vec4([red, 0.0, 0.0, 1.0])),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    };
    entelechy_ir::validate(module).unwrap()
}

/// What the stub prepares a module to.
struct Given {
    value: [f32; 4],
    clocked: bool,
    fails: bool,
}

impl Prepared for Given {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A backend for the Kernels written here: each element is the constant
/// the entry returns, its red raised by the clock's whole seconds for a
/// Kernel that reads it; a Kernel whose id holds `fails` fails.
struct Stub;

impl Backend for Stub {
    fn name(&self) -> &'static str {
        "stub"
    }

    fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
        let [
            Instruction {
                op: Op::Const(Value::Vec4(value)),
                ..
            },
        ] = &module.entry.body[..]
        else {
            return Err("the stub runs a constant alone".into());
        };
        Ok(Box::new(Given {
            value: *value,
            clocked: module.manifest.requires.contains(Capability::TimeRead),
            fails: module.manifest.id.to_string().contains("fails"),
        }))
    }

    fn execute(
        &self,
        prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let given = prepared.as_any().downcast_ref::<Given>().unwrap();
        if given.fails {
            return Err(ExecutionError::Device("it fails".into()));
        }
        let mut value = given.value;
        if given.clocked {
            value[0] += invocation.context.time.floor() as f32;
        }
        let words: Vec<u32> = value.iter().map(|v| v.to_bits()).collect();
        let port = &module.manifest.outputs[0];
        Ok(vec![scope.adopt_storage(
            port.ty.schema.clone(),
            invocation.domain,
            words.repeat(invocation.domain.count()),
        )?])
    }
}

/// A runtime holding `test.source@1` (a 2x1 image, red 0.25),
/// `test.middle@1` (red 0.5) and `test.last@1` (red 0.75), the last two
/// reading an image.
fn runtime() -> Runtime {
    let mut runtime = Runtime::with_backend(1 << 12, Box::new(Stub));
    for module in [
        kernel("test.source@1", 0.25, false, &[]),
        kernel("test.middle@1", 0.5, true, &[]),
        kernel("test.last@1", 0.75, true, &[]),
    ] {
        runtime.load(module, "").unwrap();
    }
    runtime
}

fn id(name: &str) -> NodeId {
    NodeId(name.into())
}

fn ids(names: &[&str]) -> Vec<NodeId> {
    names.iter().map(|name| id(name)).collect()
}

/// Node `name` running `kernel`, reading `from`'s result, or over a 2x1
/// grid when it reads nothing.
fn node(name: &str, kernel: &str, from: Option<&str>) -> Node {
    Node {
        id: id(name),
        kernel: kernel.parse().unwrap(),
        inputs: from
            .map(|from| {
                (
                    "source".to_string(),
                    Binding::Now(Source::Node {
                        node: id(from),
                        port: "result".into(),
                    }),
                )
            })
            .into_iter()
            .collect(),
        params: BTreeMap::new(),
        domain: from
            .is_none()
            .then_some(DomainSpec::Literal(Domain::Grid(2, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    }
}

/// `nodes`, giving `output`'s result.
fn graph(nodes: Vec<Node>, output: &str) -> Graph {
    Graph {
        name: "test".into(),
        externals: vec![],
        texts: vec![],
        params: vec![],
        requirements: vec![],
        times_params: vec![],
        times_rows: vec![],
        nodes,
        outputs: vec![(
            "result".into(),
            Source::Node {
                node: id(output),
                port: "result".into(),
            },
        )],
        fallbacks: vec![],
        placed: vec![],
        repeated: vec![],
        adjoints: BTreeMap::new(),
    }
}

/// source -> middle -> last.
fn chain() -> Graph {
    graph(
        vec![
            node("source", "test.source@1", None),
            node("middle", "test.middle@1", Some("source")),
            node("last", "test.last@1", Some("middle")),
        ],
        "last",
    )
}

fn evaluator() -> Evaluator {
    let mut evaluator = Evaluator::new();
    evaluator.set_fusion(false);
    evaluator
}

fn at(time: f64) -> Context {
    Context {
        time,
        ..Context::default()
    }
}

fn frame(
    evaluator: &mut Evaluator,
    graph: &Graph,
    runtime: &mut Runtime,
    context: &Context,
) -> Result<Report, EvaluateError> {
    evaluator.evaluate(graph, runtime, &BTreeMap::new(), context, &BTreeMap::new())
}

fn red(runtime: &Runtime, handle: Handle) -> f32 {
    runtime.host().read_pixel(handle, 1, 0).unwrap()[0]
}

#[test]
fn nodes_bind_kernels_by_id_and_an_unchanged_graph_reuses_every_result() {
    let graph = chain();
    let mut runtime = runtime();
    let mut evaluator = evaluator();
    let first = frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();
    assert_eq!(first.executed, ids(&["source", "middle", "last"]));
    assert_eq!(red(&runtime, first.output), 0.75);
    assert_eq!(runtime.host().live(), 3);

    let again = frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();
    assert!(again.executed.is_empty());
    assert_eq!(again.reused, ids(&["source", "middle", "last"]));
    assert_eq!(again.output, first.output);
}

#[test]
fn republishing_a_kernel_runs_again_only_its_nodes_and_what_reads_them() {
    let graph = chain();
    let mut runtime = runtime();
    let mut evaluator = evaluator();
    frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();

    runtime
        .load(kernel("test.middle@1", 0.1, true, &[]), "")
        .unwrap();
    let report = frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();
    assert_eq!(report.reused, ids(&["source"]));
    assert_eq!(report.executed, ids(&["middle", "last"]));
    assert_eq!(
        red(&runtime, evaluator.cached(&id("middle"), "result").unwrap()),
        0.1
    );
    assert_eq!(runtime.host().live(), 3, "replaced outputs were released");
}

/// A node that reads the clock runs again as time advances; within a
/// second it gives the same words, so what reads it is spared.
#[test]
fn only_nodes_reading_the_clock_run_again_as_time_advances() {
    let mut runtime = runtime();
    runtime
        .load(
            kernel("test.second@1", 0.0, true, &[Capability::TimeRead]),
            "",
        )
        .unwrap();
    let graph = graph(
        vec![
            node("source", "test.source@1", None),
            node("second", "test.second@1", Some("source")),
            node("last", "test.last@1", Some("second")),
        ],
        "last",
    );
    let mut evaluator = evaluator();
    let first = frame(&mut evaluator, &graph, &mut runtime, &at(0.25)).unwrap();
    assert_eq!(first.executed, ids(&["source", "second", "last"]));

    let same = frame(&mut evaluator, &graph, &mut runtime, &at(0.5)).unwrap();
    assert_eq!(same.executed, ids(&["second"]));
    assert_eq!(same.reused, ids(&["source", "last"]));
    assert_eq!(same.output, first.output);

    let later = frame(&mut evaluator, &graph, &mut runtime, &at(1.5)).unwrap();
    assert_eq!(later.executed, ids(&["second", "last"]));
    assert_eq!(
        red(&runtime, evaluator.cached(&id("second"), "result").unwrap()),
        1.0
    );
    assert_eq!(runtime.host().live(), 3, "the Fields that gave way went");

    let still = frame(&mut evaluator, &graph, &mut runtime, &at(1.5)).unwrap();
    assert!(still.executed.is_empty(), "same time, nothing runs again");
}

#[test]
fn a_failure_names_its_node_and_the_last_good_results_survive() {
    let graph = chain();
    let mut runtime = runtime();
    let mut evaluator = evaluator();
    let first = frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();

    let failing = graph_with_last(&graph, "test.fails@1");
    runtime
        .load(kernel("test.fails@1", 0.0, true, &[]), "")
        .unwrap();
    let error = frame(&mut evaluator, &failing, &mut runtime, &Context::default()).unwrap_err();
    assert!(
        matches!(&error, EvaluateError::Execution { node, error: ExecutionError::Device(_) } if node.0 == "last"),
        "{error}"
    );
    assert_eq!(evaluator.cached(&id("last"), "result"), Some(first.output));
    assert_eq!(red(&runtime, first.output), 0.75);

    // The graph that ran runs again from what it kept.
    let back = frame(&mut evaluator, &graph, &mut runtime, &Context::default()).unwrap();
    assert_eq!(back.output, first.output);
}

/// `graph` with its last node bound to `kernel`.
fn graph_with_last(graph: &Graph, kernel: &str) -> Graph {
    let mut changed = graph.clone();
    changed.nodes.last_mut().unwrap().kernel = kernel.parse().unwrap();
    changed
}

#[test]
fn a_malformed_graph_is_refused_before_anything_runs() {
    let refused = |graph: Graph| {
        let mut runtime = runtime();
        let error = frame(&mut evaluator(), &graph, &mut runtime, &Context::default()).unwrap_err();
        assert_eq!(runtime.host().live(), 0, "nothing ran before {error}");
        error
    };

    let cycle = graph(
        vec![
            node("a", "test.middle@1", Some("b")),
            node("b", "test.middle@1", Some("a")),
        ],
        "a",
    );
    assert!(matches!(cycle.order(), Err(GraphError::Cycle(_))));
    assert!(matches!(
        refused(cycle),
        EvaluateError::Graph(GraphError::Cycle(_))
    ));

    let dangling = graph(vec![node("a", "test.middle@1", Some("nowhere"))], "a");
    assert!(matches!(
        dangling.order(),
        Err(GraphError::UnknownSource { .. })
    ));

    // A node, a port and a Kernel id one letter out are suggested.
    let mut near = chain();
    near.nodes[1].inputs.insert(
        "source".into(),
        Binding::Now(Source::Node {
            node: id("sorce"),
            port: "result".into(),
        }),
    );
    let message = near.order().unwrap_err().to_string();
    assert!(message.ends_with("did you mean `source`?"), "{message}");

    let mut typo_port = chain();
    let binding = typo_port.nodes[1].inputs.remove("source").unwrap();
    typo_port.nodes[1].inputs.insert("sorce".into(), binding);
    let message = refused(typo_port).to_string();
    assert!(message.ends_with("did you mean `source`?"), "{message}");

    let mut unknown_param = chain();
    unknown_param.nodes[0].params.insert(
        "gain".into(),
        entelechy_graph::ParamValue::Literal(Value::Int(2)),
    );
    assert!(matches!(
        refused(unknown_param),
        EvaluateError::UnknownPort { .. }
    ));

    let typo = graph_with_last(&chain(), "test.lsat@1");
    let message = refused(typo).to_string();
    assert!(
        message.ends_with("did you mean `test.last@1`?"),
        "{message}"
    );

    let mut no_output = chain();
    no_output.outputs.clear();
    assert!(matches!(no_output.order(), Err(GraphError::NoOutput)));

    let mut no_domain = chain();
    no_domain.nodes[0].domain = None;
    assert_eq!(refused(no_domain), EvaluateError::NoDomain(id("source")));
}

/// A producer that only one node reads, run apart from it, is named in
/// that node's plan with why: here pinned, and read neither at the
/// reader's own element nor at an offset of a row.
#[test]
fn the_plan_says_why_a_sole_reader_does_not_absorb_its_producer() {
    let mut runtime = runtime();
    let mut evaluator = Evaluator::new();
    evaluator.pin(id("source"));
    let chain = graph(
        vec![
            node("source", "test.source@1", None),
            node("middle", "test.middle@1", Some("source")),
            node("last", "test.last@1", Some("middle")),
        ],
        "last",
    );
    let plan = evaluator
        .plan_summary(
            &chain,
            &mut runtime,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &Context::default(),
        )
        .unwrap();
    let apart = |name: &str| {
        plan.iter()
            .find(|entry| entry.node == id(name))
            .map(|entry| entry.apart.clone())
            .unwrap()
    };
    assert_eq!(
        apart("middle"),
        vec![(id("source"), "it is pinned".to_owned())]
    );
    let last = apart("last");
    assert_eq!(last.len(), 1, "{last:?}");
    assert_eq!(last[0].0, id("middle"));
    assert!(last[0].1.contains("sample"), "{}", last[0].1);
    assert!(apart("source").is_empty());
}

/// A plan is made under the context it is asked with: a node sized by
/// `window()` runs over the window given.
#[test]
fn a_plan_is_made_for_the_window_asked() {
    let mut runtime = runtime();
    let mut evaluator = Evaluator::new();
    let mut source = node("source", "test.source@1", None);
    source.domain = Some(DomainSpec::Expr(entelechy_graph::DomainExpr::Context(
        "window".into(),
    )));
    let windowed = graph(vec![source], "source");
    let context = Context {
        window: [6.0, 4.0],
        ..Context::default()
    };
    let plan = evaluator
        .plan_summary(
            &windowed,
            &mut runtime,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &context,
        )
        .unwrap();
    assert_eq!(plan[0].domain, Some(Domain::Grid(6, 4)));
}

/// State made on a device and read `<~` on the processor queues its readback
/// as soon as its producer runs, ahead of the device work that follows it.
#[test]
fn state_read_on_the_processor_queues_its_readback_when_made() {
    use std::sync::{Arc, Mutex};

    struct ResidentWords(Vec<u32>);
    struct Queued {
        words: Vec<u32>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl entelechy_kernel::Downloading for Queued {
        fn take(self: Box<Self>) -> Result<Vec<u32>, String> {
            self.events.lock().unwrap().push("take");
            Ok(self.words)
        }
    }
    struct LoggedDevice {
        events: Arc<Mutex<Vec<&'static str>>>,
        decline_step: bool,
    }
    impl Backend for LoggedDevice {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn declines(&self, module: &Validated) -> Option<String> {
            (self.decline_step && module.manifest.id.to_string().contains("step"))
                .then(|| "processor only".into())
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Stub.prepare(module)
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let name = module.manifest.id.to_string();
            let tag = if name.contains("depths") {
                "depths"
            } else if name.contains("step") {
                "step"
            } else {
                "picture"
            };
            self.events.lock().unwrap().push(tag);
            let given = prepared.as_any().downcast_ref::<Given>().unwrap();
            let words: Vec<u32> = given
                .value
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
                .repeat(invocation.domain.count());
            let port = &module.manifest.outputs[0];
            Ok(vec![scope.adopt_resident(
                port.ty.schema.clone(),
                invocation.domain,
                Box::new(ResidentWords(words)),
            )?])
        }
        fn download(
            &self,
            device: &(dyn Any + Send + Sync),
            _byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            self.events.lock().unwrap().push("download");
            Ok(device.downcast_ref::<ResidentWords>().unwrap().0.clone())
        }
        fn download_later(
            &self,
            device: &(dyn Any + Send + Sync),
            _byte_len: usize,
        ) -> Result<Box<dyn entelechy_kernel::Downloading>, String> {
            self.events.lock().unwrap().push("download_later");
            Ok(Box::new(Queued {
                words: device.downcast_ref::<ResidentWords>().unwrap().0.clone(),
                events: Arc::clone(&self.events),
            }))
        }
    }

    let run_scene = |decline_step: bool| -> Vec<&'static str> {
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut runtime = Runtime::with_backends(
            1 << 20,
            Box::new(LoggedDevice {
                events: Arc::clone(&events),
                decline_step,
            }),
            Some(Box::new(Stub)),
        );
        runtime.set_small(10);
        runtime
            .load(kernel("test.init@1", 0.0, false, &[]), "")
            .unwrap();
        runtime
            .load(
                kernel("test.step@1", 1.0, true, &[Capability::TimeRead]),
                "",
            )
            .unwrap();
        runtime
            .load(kernel("test.depths@1", 2.0, true, &[]), "")
            .unwrap();
        runtime
            .load(kernel("test.picture@1", 3.0, true, &[]), "")
            .unwrap();

        let mut init = node("init", "test.init@1", None);
        init.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));

        let mut step = node("step", "test.step@1", None);
        step.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));
        step.inputs.insert(
            "source".into(),
            Binding::Previous {
                source: Source::Node {
                    node: id("depths"),
                    port: "result".into(),
                },
                initial: Source::Node {
                    node: id("init"),
                    port: "result".into(),
                },
                migration: None,
            },
        );

        let mut depths = node("depths", "test.depths@1", Some("step"));
        depths.domain = Some(DomainSpec::Literal(Domain::Grid(128, 1)));

        let mut picture = node("picture", "test.picture@1", Some("depths"));
        picture.domain = Some(DomainSpec::Literal(Domain::Grid(128, 1)));

        let scene = graph(vec![init, step, depths, picture], "picture");
        let mut evaluator = Evaluator::new();

        for t in [0.0, 1.0] {
            let context = Context {
                time: t,
                ..Context::default()
            };
            evaluator
                .evaluate(
                    &scene,
                    &mut runtime,
                    &BTreeMap::new(),
                    &context,
                    &BTreeMap::new(),
                )
                .unwrap();
        }
        events.lock().unwrap().clone()
    };

    // Processor-bound `<~` reader (declined by device): prefetches `depths`
    // ahead of `picture` so readback overlaps.
    assert_eq!(
        run_scene(true),
        vec![
            "depths",
            "download_later",
            "picture",
            "take",
            "depths",
            "download_later",
            "picture",
        ]
    );

    // Cheap device-capable `<~` reader: stays on the device on Frame 2 via
    // `prev_fresh` with zero readback prefetch or mid-frame sync.
    assert_eq!(
        run_scene(false),
        vec!["depths", "picture", "step", "depths", "picture"]
    );
}

#[test]
fn fusion_stops_past_instruction_bound() {
    use entelechy_ir::BinaryOp;

    let heavy_kernel = |id: &str, reads: bool, ops: usize| -> Validated {
        let mut requires = vec![Capability::FieldWrite];
        if reads {
            requires.push(Capability::FieldRead);
        }
        let image = |name: &str| Port {
            name: name.into(),
            ty: PortType::image(),
        };
        let mut body = Vec::with_capacity(ops + 1);
        let mut cur = if reads {
            body.push(Instruction {
                id: ValueId(0),
                ty: Type::Vec4,
                op: Op::Sample(0),
            });
            ValueId(0)
        } else {
            body.push(Instruction {
                id: ValueId(0),
                ty: Type::Vec4,
                op: Op::Const(Value::Vec4([0.25, 0.5, 0.75, 1.0])),
            });
            ValueId(0)
        };
        for next in (body.len() as u32..).take(ops) {
            let id_now = ValueId(next);
            body.push(Instruction {
                id: id_now,
                ty: Type::Vec4,
                op: Op::Binary(BinaryOp::Add, cur, cur),
            });
            cur = id_now;
        }
        entelechy_ir::validate(Module {
            manifest: Manifest {
                id: id.parse().unwrap(),
                mode: Mode::Map,
                requires: requires.into_iter().collect(),
                inputs: if reads { vec![image("source")] } else { vec![] },
                params: vec![],
                outputs: vec![image("result")],
                memories: vec![],
                budget: entelechy_ir::DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "compute".into(),
                args: vec![],
                body,
                results: vec![cur],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap()
    };

    struct CountOnly;
    impl Backend for CountOnly {
        fn name(&self) -> &'static str {
            "count_only"
        }
        fn prepare(&self, _module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Given {
                value: [1.0, 0.0, 0.0, 1.0],
                clocked: false,
                fails: false,
            }))
        }
        fn execute(
            &self,
            _prepared: &dyn Prepared,
            _module: &Validated,
            _invocation: &Invocation,
            _scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            unreachable!("plan_summary executes nothing")
        }
    }

    let mut runtime = Runtime::with_backends(1 << 20, Box::new(CountOnly), None);
    runtime
        .load(heavy_kernel("test.prod@1", false, 9_000), "")
        .unwrap();
    runtime
        .load(heavy_kernel("test.cons@1", true, 9_000), "")
        .unwrap();

    let mut prod = node("prod", "test.prod@1", None);
    prod.domain = Some(DomainSpec::Literal(Domain::Grid(16, 16)));
    let mut cons = node("cons", "test.cons@1", Some("prod"));
    cons.domain = Some(DomainSpec::Literal(Domain::Grid(16, 16)));
    let scene = graph(vec![prod, cons], "cons");

    let mut evaluator = Evaluator::new();
    let entries = evaluator
        .plan_summary(
            &scene,
            &mut runtime,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &Context::default(),
        )
        .unwrap();
    assert_eq!(
        entries.len(),
        2,
        "producer and consumer stay apart: {entries:?}"
    );
    let cons_entry = entries.iter().find(|e| e.node == id("cons")).unwrap();
    assert!(cons_entry.absorbed.is_empty());
    assert!(
        cons_entry
            .apart
            .iter()
            .any(|(who, why)| *who == id("prod") && why.contains("past 5000")),
        "expected instruction-bound apart reason, got: {:?}",
        cons_entry.apart
    );
}

#[test]
fn order_hoists_value_count_producers_and_defers_consumers() {
    let mut indep_a = node("indep_a", "test.a@1", None);
    indep_a.domain = Some(DomainSpec::Literal(Domain::Rows(64)));
    let mut indep_b = node("indep_b", "test.b@1", Some("indep_a"));
    indep_b.domain = Some(DomainSpec::Literal(Domain::Rows(64)));

    let mut count_src = node("count_src", "test.c@1", None);
    count_src.domain = Some(DomainSpec::Literal(Domain::Rows(16)));
    let mut count_node = node("count_node", "test.d@1", Some("count_src"));
    count_node.domain = Some(DomainSpec::Literal(Domain::Rows(1)));

    let mut consumer = Node {
        id: id("consumer"),
        kernel: "test.e@1".parse().unwrap(),
        inputs: BTreeMap::from([
            (
                "n".into(),
                Binding::Now(Source::Node {
                    node: id("count_node"),
                    port: "result".into(),
                }),
            ),
            (
                "data".into(),
                Binding::Now(Source::Node {
                    node: id("indep_b"),
                    port: "result".into(),
                }),
            ),
        ]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Expr(entelechy_graph::DomainExpr::Value(
            "n".into(),
            0,
        ))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let mut out = node("out", "test.out@1", Some("consumer"));
    out.domain = Some(DomainSpec::Literal(Domain::Rows(64)));

    // Put independent heavy work first in declaration order; readback-aware
    // scheduling must hoist `count_src -> count_node` ahead of `indep_a -> indep_b`
    // and schedule `consumer` after independent work to hide prefetch latency.
    let g = graph(
        vec![
            indep_a,
            indep_b,
            count_src,
            count_node,
            consumer.clone(),
            out,
        ],
        "out",
    );
    let ordered: Vec<&str> = g
        .execution_order()
        .unwrap()
        .into_iter()
        .map(|i| g.nodes[i].id.0.as_ref())
        .collect();
    let pos = |name: &str| ordered.iter().position(|n| *n == name).unwrap();
    assert!(
        pos("count_src") < pos("count_node"),
        "dependency violated: {ordered:?}"
    );
    assert!(
        pos("count_node") < pos("indep_a"),
        "count producer should be hoisted ahead of independent work: {ordered:?}"
    );
    assert!(
        pos("indep_b") < pos("consumer"),
        "independent work should execute before value(port) consumer: {ordered:?}"
    );

    // Canonical `order()` preserves declaration DFS order for graph tools.
    let canonical: Vec<&str> = g
        .order()
        .unwrap()
        .into_iter()
        .map(|i| g.nodes[i].id.0.as_ref())
        .collect();
    assert_eq!(
        canonical,
        vec![
            "indep_a",
            "indep_b",
            "count_src",
            "count_node",
            "consumer",
            "out"
        ]
    );

    // Graphs without `value(...)` domains keep exact original order.
    consumer.domain = Some(DomainSpec::Literal(Domain::Rows(16)));
    let plain = graph(
        vec![
            node("indep_a", "test.a@1", None),
            node("indep_b", "test.b@1", Some("indep_a")),
            node("count_src", "test.c@1", None),
            node("count_node", "test.d@1", Some("count_src")),
            consumer,
            node("out", "test.out@1", Some("consumer")),
        ],
        "out",
    );
    let plain_order: Vec<&str> = plain
        .execution_order()
        .unwrap()
        .into_iter()
        .map(|i| plain.nodes[i].id.0.as_ref())
        .collect();
    assert_eq!(
        plain_order,
        vec![
            "indep_a",
            "indep_b",
            "count_src",
            "count_node",
            "consumer",
            "out"
        ]
    );
}

#[test]
fn indirect_rows_spec_parses_bounded_tile_worklist_domains() {
    use entelechy_graph::{DomainExpr, DomainOp};
    // min(max(value(kept_count), 1), count(tiles)) * 64
    let expr = DomainExpr::Binary(
        DomainOp::Mul,
        Box::new(DomainExpr::Call(
            "min".into(),
            vec![
                DomainExpr::Call(
                    "max".into(),
                    vec![
                        DomainExpr::Value("kept_count".into(), 0),
                        DomainExpr::Int(1),
                    ],
                ),
                DomainExpr::Count("tiles".into()),
            ],
        )),
        Box::new(DomainExpr::Int(64)),
    );
    let spec = expr
        .indirect_rows_spec()
        .expect("bounded worklist domain parses as indirect spec");
    assert_eq!(spec.port, "kept_count");
    assert_eq!(spec.index, 0);
    assert_eq!(spec.scale, 64);
    assert_eq!(spec.offset, 0);
    assert_eq!(spec.min_val, 64);
    let max_expr = spec.max_expr.expect("upper bound expression preserved");
    let resolved = max_expr
        .resolve(
            &|name| (name == "tiles").then_some(Domain::Rows(150)),
            &|_| None,
            &|_| None,
            &|_, _| None,
        )
        .unwrap();
    assert_eq!(resolved, Domain::Rows(150 * 64));
}

#[test]
fn runs_off_device_accounts_for_device_externals_state_edges_and_small_chains() {
    struct DeviceStub;
    impl Backend for DeviceStub {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Stub.prepare(module)
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            Stub.execute(prepared, module, invocation, scope)
        }
    }

    let mut runtime = Runtime::with_backends(1 << 20, Box::new(DeviceStub), Some(Box::new(Stub)));
    runtime
        .load(kernel("test.src@1", 0.1, false, &[]), "")
        .unwrap();
    runtime
        .load(kernel("test.read@1", 0.2, true, &[]), "")
        .unwrap();

    let schema = entelechy_ir::schema_of(Type::Vec4, &[]).unwrap();
    let host_ext = runtime
        .host_mut()
        .adopt(
            entelechy_abi::FieldData::from_storage(schema.clone(), Domain::Rows(4), vec![0u32; 16])
                .unwrap(),
        )
        .unwrap();
    // Settled static device-only external within `static_promote_cap` (256 KiB <= 1 MiB):
    // promotable once into Host memory for `<= FEW_ELEMENTS` runs.
    let settled_dev_ext = runtime
        .host_mut()
        .adopt_resident(schema.clone(), Domain::Grid(128, 128), Box::new(()))
        .unwrap();
    // Oversized device-only external (> 1 MiB cap for 4 MiB test budget): stays on device.
    let device_ext = runtime
        .host_mut()
        .adopt_resident(schema, Domain::Grid(512, 256), Box::new(()))
        .unwrap();

    // 1. Pure `few` node + self-loop `<~` state `few` node.
    let mut zero = node("zero", "test.src@1", None);
    zero.domain = Some(DomainSpec::Literal(Domain::Rows(1)));
    let self_state = Node {
        id: id("self_state"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Previous {
                source: Source::Node {
                    node: id("self_state"),
                    port: "result".into(),
                },
                initial: Source::Node {
                    node: id("zero"),
                    port: "result".into(),
                },
                migration: None,
            },
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };

    // 2. Host external reader and settled-promotable external reader stay `few`;
    // oversized device-only external reader and its downstream `domain = 1`
    // consumer stay on the device.
    let reads_host_ext = Node {
        id: id("reads_host_ext"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Now(Source::External("host_ext".into())),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let reads_settled_dev_ext = Node {
        id: id("reads_settled_dev_ext"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Now(Source::External("settled_dev_ext".into())),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let reads_dev_ext = Node {
        id: id("reads_dev_ext"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Now(Source::External("dev_ext".into())),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let mut after_dev_ext = node("after_dev_ext", "test.read@1", Some("reads_dev_ext"));
    after_dev_ext.domain = Some(DomainSpec::Literal(Domain::Rows(1)));

    // 3. Large GPU node (`work > small_budget`) feeding a `<~` state edge
    // whose initial source is off-device (`zero`): fix-point removes both
    // `gpu_feedback` and `after_gpu_feedback` from `few` and `small`.
    let mut big_gpu = node("big_gpu", "test.src@1", None);
    big_gpu.domain = Some(DomainSpec::Literal(Domain::Grid(1024, 1024)));
    let gpu_feedback = Node {
        id: id("gpu_feedback"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Previous {
                source: Source::Node {
                    node: id("big_gpu"),
                    port: "result".into(),
                },
                initial: Source::Node {
                    node: id("zero"),
                    port: "result".into(),
                },
                migration: None,
            },
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let mut after_gpu_feedback = node("after_gpu_feedback", "test.read@1", Some("gpu_feedback"));
    after_gpu_feedback.domain = Some(DomainSpec::Literal(Domain::Rows(1)));

    // 4. Unsupplied external falling back to `big_gpu`: stays on the device.
    let reads_gpu_fallback = Node {
        id: id("reads_gpu_fallback"),
        kernel: "test.read@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Now(Source::External("missing_gpu".into())),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Rows(1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };

    // 5. Small-budget chain (`domain = 200`, low typical work <= small_budget)
    // feeding a `domain = 1` node (`after_small`): neither suppresses device
    // builds (`few`), both are classified in `small` for parallel ordered warm.
    let mut small_prod = node("small_prod", "test.src@1", None);
    small_prod.domain = Some(DomainSpec::Literal(Domain::Rows(200)));
    let mut after_small = node("after_small", "test.read@1", Some("small_prod"));
    after_small.domain = Some(DomainSpec::Literal(Domain::Rows(1)));

    let mut scene = graph(
        vec![
            zero,
            self_state,
            reads_host_ext,
            reads_settled_dev_ext,
            reads_dev_ext,
            after_dev_ext,
            big_gpu,
            gpu_feedback,
            after_gpu_feedback,
            reads_gpu_fallback,
            small_prod,
            after_small,
        ],
        "big_gpu",
    );
    scene.externals = vec![
        "host_ext".into(),
        "settled_dev_ext".into(),
        "dev_ext".into(),
        "missing_gpu".into(),
    ];
    scene.fallbacks.push((
        "missing_gpu".into(),
        Source::Node {
            node: id("big_gpu"),
            port: "result".into(),
        },
    ));
    scene.order().expect("test graph must order cleanly");

    let externals = BTreeMap::from([
        ("host_ext".into(), host_ext),
        ("settled_dev_ext".into(), settled_dev_ext),
        ("dev_ext".into(), device_ext),
    ]);
    let mut evaluator = Evaluator::new();
    let off = evaluator.runs_off_device(
        &scene,
        &runtime,
        &externals,
        &BTreeMap::new(),
        &Context::default(),
    );

    assert!(off.few.contains(&id("zero")), "{off:?}");
    assert!(off.few.contains(&id("self_state")), "{off:?}");
    assert!(off.few.contains(&id("reads_host_ext")), "{off:?}");
    assert!(off.few.contains(&id("reads_settled_dev_ext")), "{off:?}");

    for held_on_device in [
        "reads_dev_ext",
        "after_dev_ext",
        "big_gpu",
        "gpu_feedback",
        "after_gpu_feedback",
        "reads_gpu_fallback",
    ] {
        assert!(
            !off.few.contains(&id(held_on_device)),
            "{held_on_device}: {off:?}"
        );
        assert!(
            !off.small.contains(&id(held_on_device)),
            "{held_on_device}: {off:?}"
        );
    }

    assert!(!off.few.contains(&id("small_prod")), "{off:?}");
    assert!(!off.few.contains(&id("after_small")), "{off:?}");
    assert!(off.small.contains(&id("small_prod")), "{off:?}");
    assert!(off.small.contains(&id("after_small")), "{off:?}");

    assert_eq!(
        evaluator.runs_few(
            &scene,
            &runtime,
            &externals,
            &BTreeMap::new(),
            &Context::default(),
        ),
        off.few
    );
}

#[test]
fn static_gpu_producer_materializes_once_for_dynamic_few_state_reader() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct ResidentStub {
        downloads: Arc<AtomicUsize>,
    }

    impl Backend for ResidentStub {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Stub.prepare(module)
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let Given { value, .. } = prepared.as_any().downcast_ref::<Given>().unwrap();
            let pixel: Vec<u32> = value.iter().map(|v| v.to_bits()).collect();
            let words = pixel.repeat(invocation.domain.count());
            let schema = module.manifest.outputs[0].ty.schema.clone();
            Ok(vec![scope.adopt_resident(
                schema,
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn download(
            &self,
            device: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            self.downloads.fetch_add(1, Ordering::SeqCst);
            let words = device
                .downcast_ref::<Vec<u32>>()
                .ok_or_else(|| "missing resident words".to_owned())?;
            Ok(words[..byte_len / 4].to_vec())
        }
    }

    let downloads = Arc::new(AtomicUsize::new(0));
    let mut runtime = Runtime::with_backends(
        1 << 22,
        Box::new(ResidentStub {
            downloads: Arc::clone(&downloads),
        }),
        Some(Box::new(Stub)),
    );
    // Small budget below `tiles` (400 elems) so `tiles` runs on GPU on Frame 1.
    runtime.set_small(100);
    runtime
        .load(kernel("test.tiles@1", 0.5, false, &[]), "")
        .unwrap();
    runtime
        .load(kernel("test.zero@1", 0.0, false, &[]), "")
        .unwrap();

    // `game` reads `previous <~ game.result`, `tiles <- tiles.result`, and `time.read`.
    let game_mod = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.game@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [
                Capability::FieldRead,
                Capability::FieldWrite,
                Capability::TimeRead,
            ]
            .into_iter()
            .collect(),
            inputs: vec![
                Port {
                    name: "previous".into(),
                    ty: PortType::image(),
                },
                Port {
                    name: "tiles".into(),
                    ty: PortType::image(),
                },
            ],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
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
                op: Op::Const(Value::Vec4([0.25, 0.0, 0.0, 1.0])),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    runtime.load(game_mod, "").unwrap();

    let mut tiles = node("tiles", "test.tiles@1", None);
    tiles.domain = Some(DomainSpec::Literal(Domain::Grid(20, 20)));
    let mut zero = node("zero", "test.zero@1", None);
    zero.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));
    let game = Node {
        id: id("game"),
        kernel: "test.game@1".parse().unwrap(),
        inputs: BTreeMap::from([
            (
                "previous".into(),
                Binding::Previous {
                    source: Source::Node {
                        node: id("game"),
                        port: "result".into(),
                    },
                    initial: Source::Node {
                        node: id("zero"),
                        port: "result".into(),
                    },
                    migration: None,
                },
            ),
            (
                "tiles".into(),
                Binding::Now(Source::Node {
                    node: id("tiles"),
                    port: "result".into(),
                }),
            ),
        ]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let scene = graph(vec![tiles, zero, game], "game");
    let mut evaluator = Evaluator::new();
    evaluator.set_fusion(false);

    for step in 0..4 {
        let report = evaluator
            .evaluate(
                &scene,
                &mut runtime,
                &BTreeMap::new(),
                &Context {
                    time: step as f64,
                    ..Context::default()
                },
                &BTreeMap::new(),
            )
            .unwrap();
        let game_placed = report
            .placements
            .iter()
            .find(|p| p.node == id("game"))
            .expect("game executed");
        assert_eq!(
            game_placed.backend, "stub",
            "frame {step}: game must run on ordered backend without entering a GPU <~ self-loop"
        );
    }
    assert_eq!(
        downloads.load(Ordering::SeqCst),
        1,
        "static GPU producer output is materialized exactly once on Frame 1"
    );
}

#[test]
fn moving_input_gpu_state_node_rests_when_no_reader_is_spared() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct CountingResidentDevice {
        compares: Arc<AtomicUsize>,
    }

    impl Backend for CountingResidentDevice {
        fn name(&self) -> &'static str {
            "device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Stub.prepare(module)
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let Given { value, clocked, .. } = prepared.as_any().downcast_ref::<Given>().unwrap();
            let mut pixel = *value;
            if *clocked {
                pixel[0] += invocation.context.time as f32;
            }
            let raw: Vec<u32> = pixel.iter().map(|v| v.to_bits()).collect();
            let words = raw.repeat(invocation.domain.count());
            let schema = module.manifest.outputs[0].ty.schema.clone();
            Ok(vec![scope.adopt_resident(
                schema,
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn same_resident(
            &self,
            a: &(dyn std::any::Any + Send + Sync),
            b: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<bool, String> {
            self.compares.fetch_add(1, Ordering::SeqCst);
            let wa = a.downcast_ref::<Vec<u32>>().unwrap();
            let wb = b.downcast_ref::<Vec<u32>>().unwrap();
            Ok(wa[..byte_len / 4] == wb[..byte_len / 4])
        }
    }

    let compares = Arc::new(AtomicUsize::new(0));
    let mut runtime = Runtime::with_backend(
        1 << 20,
        Box::new(CountingResidentDevice {
            compares: Arc::clone(&compares),
        }),
    );
    runtime.set_small(0);
    runtime
        .load(kernel("test.zero@1", 0.0, false, &[]), "")
        .unwrap();
    runtime
        .load(
            kernel("test.driver@1", 1.0, false, &[Capability::TimeRead]),
            "",
        )
        .unwrap();
    // `steady_state` reads `previous <~ steady_state.result` and `driver <- driver.result`,
    // always returning the same constant words.
    let state_mod = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.state@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![
                Port {
                    name: "previous".into(),
                    ty: PortType::image(),
                },
                Port {
                    name: "driver".into(),
                    ty: PortType::image(),
                },
            ],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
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
                op: Op::Const(Value::Vec4([0.5, 0.0, 0.0, 1.0])),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    runtime.load(state_mod, "").unwrap();
    // `sink` reads both `steady_state` and `driver`, so it runs every frame anyway.
    let sink_mod = entelechy_ir::validate(Module {
        manifest: Manifest {
            id: "test.sink@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![
                Port {
                    name: "state".into(),
                    ty: PortType::image(),
                },
                Port {
                    name: "driver".into(),
                    ty: PortType::image(),
                },
            ],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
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
                op: Op::Const(Value::Vec4([0.75, 0.0, 0.0, 1.0])),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    runtime.load(sink_mod, "").unwrap();

    let mut zero = node("zero", "test.zero@1", None);
    zero.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));
    let mut driver = node("driver", "test.driver@1", None);
    driver.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));
    let steady_state = Node {
        id: id("steady_state"),
        kernel: "test.state@1".parse().unwrap(),
        inputs: BTreeMap::from([
            (
                "previous".into(),
                Binding::Previous {
                    source: Source::Node {
                        node: id("steady_state"),
                        port: "result".into(),
                    },
                    initial: Source::Node {
                        node: id("zero"),
                        port: "result".into(),
                    },
                    migration: None,
                },
            ),
            (
                "driver".into(),
                Binding::Now(Source::Node {
                    node: id("driver"),
                    port: "result".into(),
                }),
            ),
        ]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let sink = Node {
        id: id("sink"),
        kernel: "test.sink@1".parse().unwrap(),
        inputs: BTreeMap::from([
            (
                "state".into(),
                Binding::Now(Source::Node {
                    node: id("steady_state"),
                    port: "result".into(),
                }),
            ),
            (
                "driver".into(),
                Binding::Now(Source::Node {
                    node: id("driver"),
                    port: "result".into(),
                }),
            ),
        ]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(64, 64))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let scene = graph(vec![zero, driver, steady_state, sink], "sink");
    let mut evaluator = Evaluator::new();
    evaluator.set_fusion(false);

    for step in 1..=40 {
        evaluator
            .evaluate(
                &scene,
                &mut runtime,
                &BTreeMap::new(),
                &Context {
                    time: step as f64,
                    ..Context::default()
                },
                &BTreeMap::new(),
            )
            .unwrap();
    }
    let total_compares = compares.load(Ordering::SeqCst);
    assert!(
        total_compares <= 20,
        "moving-input GPU state node whose readers all run must rest instead of comparing every frame (got {total_compares})"
    );
}

#[test]
fn evict_outputs_releases_intermediates_and_preserves_committed_state() {
    let mut rt = runtime();
    let source = node("source", "test.source@1", None);
    let state = Node {
        id: id("state"),
        kernel: "test.middle@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "source".into(),
            Binding::Previous {
                source: Source::Node {
                    node: id("state"),
                    port: "result".into(),
                },
                initial: Source::Node {
                    node: id("source"),
                    port: "result".into(),
                },
                migration: None,
            },
        )]),
        params: BTreeMap::new(),
        domain: None,
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let last = node("last", "test.last@1", Some("state"));
    let scene = graph(vec![source, state, last], "last");
    let mut ev = evaluator();

    ev.evaluate(
        &scene,
        &mut rt,
        &BTreeMap::new(),
        &Context::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let committed_before = ev.committed_states();
    assert_eq!(committed_before.len(), 1);
    let committed_handle = committed_before[0].2;
    let live_before = rt.host().live();
    assert_eq!(ev.cached_output_nodes(), 3);

    let released = ev.evict_outputs(&mut rt);
    assert!(
        released >= 2,
        "must release source and last intermediate outputs, got {released}"
    );
    assert_eq!(ev.cached_output_nodes(), 0);
    assert!(
        rt.host().live() < live_before,
        "live Host handles must drop after evicting intermediates"
    );
    assert_eq!(
        ev.committed_states(),
        committed_before,
        "committed `<~` state Handle must stay intact after eviction"
    );
    assert!(
        rt.host().data(committed_handle).is_ok(),
        "committed `<~` Handle must remain live in Host"
    );

    // Resuming re-computes intermediates cleanly from the preserved `<~` state.
    ev.evaluate(
        &scene,
        &mut rt,
        &BTreeMap::new(),
        &Context::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(ev.cached(&id("last"), "result").is_some());

    ev.clear(&mut rt);
    assert_eq!(rt.host().live(), 0);
}

#[test]
fn unreachable_unbound_draft_node_stays_dormant_during_live_frame() {
    let mut rt = Runtime::with_backend(1 << 20, Box::new(Stub));
    rt.load(kernel("test.src@1", 0.5, false, &[]), "").unwrap();
    rt.load(kernel("test.flt@1", 0.9, true, &[]), "").unwrap();

    // `draft` has a required input `source` left unbound, and is not wired into `output`.
    let live = node("live", "test.src@1", None);
    let draft = node("draft", "test.flt@1", None);
    let scene = graph(vec![live, draft], "live");

    let mut ev = Evaluator::new();
    let report = ev
        .evaluate(
            &scene,
            &mut rt,
            &BTreeMap::new(),
            &Context::default(),
            &BTreeMap::new(),
        )
        .expect("live frame must ignore unreachable unwired draft node");
    assert!(report.executed.contains(&id("live")));
    assert!(!report.executed.contains(&id("draft")));

    // Pinning the draft node makes it demanded, immediately surfacing its unbound input.
    ev.pin(id("draft"));
    let pinned_err = ev
        .evaluate(
            &scene,
            &mut rt,
            &BTreeMap::new(),
            &Context::default(),
            &BTreeMap::new(),
        )
        .expect_err("pinning an unwired draft node must report UnboundInput");
    assert!(matches!(
        pinned_err,
        EvaluateError::UnboundInput { ref node, ref port }
            if node == &id("draft") && port == "source"
    ));

    // Unpinning returns the live frame to healthy execution immediately.
    ev.unpin(&id("draft"));
    ev.evaluate(
        &scene,
        &mut rt,
        &BTreeMap::new(),
        &Context::default(),
        &BTreeMap::new(),
    )
    .expect("unpinning must restore live evaluation");

    // Strict whole-graph inspection (`plan_summary`) still refuses the unbound node.
    let strict_err = ev
        .plan_summary(
            &scene,
            &mut rt,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &Context::default(),
        )
        .expect_err("strict plan_summary must still report unbound draft nodes");
    assert!(matches!(strict_err, EvaluateError::UnboundInput { .. }));
}

#[test]
fn reader_aware_gpu_same_resident_skips_doomed_and_light_readers() {
    use entelechy_abi::{Capabilities, Context, Domain, Invocation, Scope};
    use entelechy_ir::{
        Function, Instruction, Manifest, Mode, Module, Op, Port, PortType, Type, Value, ValueId,
    };
    use entelechy_kernel::{Backend, ExecutionError, Prepared};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Given {
        value: [f32; 4],
        clocked: bool,
    }
    impl Prepared for Given {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    struct CountingDevice {
        compares: Arc<AtomicUsize>,
    }
    impl Backend for CountingDevice {
        fn name(&self) -> &'static str {
            "counting-g2"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &entelechy_ir::Validated) -> Result<Box<dyn Prepared>, String> {
            let value = match module.entry.body.first().map(|i| &i.op) {
                Some(Op::Const(Value::Vec4(v))) => *v,
                _ => [0.0, 0.0, 0.0, 1.0],
            };
            Ok(Box::new(Given {
                value,
                clocked: module.manifest.requires.contains(Capability::TimeRead),
            }))
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &entelechy_ir::Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let Given { value, clocked } = prepared.as_any().downcast_ref::<Given>().unwrap();
            let mut pixel = *value;
            if *clocked {
                pixel[0] += invocation.context.time as f32;
            }
            let raw: Vec<u32> = pixel.iter().map(|v| v.to_bits()).collect();
            let words = raw.repeat(invocation.domain.count());
            let schema = module.manifest.outputs[0].ty.schema.clone();
            Ok(vec![scope.adopt_resident(
                schema,
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn same_resident(
            &self,
            a: &(dyn std::any::Any + Send + Sync),
            b: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<bool, String> {
            self.compares.fetch_add(1, Ordering::SeqCst);
            let wa = a.downcast_ref::<Vec<u32>>().unwrap();
            let wb = b.downcast_ref::<Vec<u32>>().unwrap();
            Ok(wa[..byte_len / 4] == wb[..byte_len / 4])
        }
        fn download(
            &self,
            device: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            let w = device.downcast_ref::<Vec<u32>>().unwrap();
            Ok(w[..byte_len / 4].to_vec())
        }
    }

    let make_mod = |name: &str, inputs: &[&str], value: [f32; 4], req: &[Capability]| {
        let mut requires: Capabilities = [Capability::FieldWrite].into_iter().collect();
        if !inputs.is_empty() {
            requires.insert(Capability::FieldRead);
        }
        for &c in req {
            requires.insert(c);
        }
        entelechy_ir::validate(Module {
            manifest: Manifest {
                id: name.parse().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: inputs
                    .iter()
                    .map(|&n| Port {
                        name: n.into(),
                        ty: PortType::image(),
                    })
                    .collect(),
                params: vec![],
                outputs: vec![Port {
                    name: "result".into(),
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
                    op: Op::Const(Value::Vec4(value)),
                }],
                results: vec![ValueId(0)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap()
    };

    let compares = Arc::new(AtomicUsize::new(0));
    let mut rt = Runtime::with_backend(
        1 << 20,
        Box::new(CountingDevice {
            compares: Arc::clone(&compares),
        }),
    );
    rt.set_small(0);
    rt.load(
        make_mod(
            "test.drv@1",
            &[],
            [1.0, 0.0, 0.0, 1.0],
            &[Capability::TimeRead],
        ),
        "",
    )
    .unwrap();
    rt.load(
        make_mod("test.small_mid@1", &["src"], [0.5, 0.0, 0.0, 1.0], &[]),
        "",
    )
    .unwrap();
    rt.load(
        make_mod("test.light_mid@1", &["src"], [0.25, 0.0, 0.0, 1.0], &[]),
        "",
    )
    .unwrap();
    rt.load(
        make_mod(
            "test.sink3@1",
            &["a", "b", "drv"],
            [0.75, 0.0, 0.0, 1.0],
            &[],
        ),
        "",
    )
    .unwrap();

    // `small_doomed` feeds `sink` which ALSO reads moving `drv` (already doomed).
    // `small_light` feeds ONLY `light_mid` (single-input light pass), which feeds doomed `sink`.
    // Neither non-state intermediate should trigger a synchronous `same_resident` compare!
    let mut drv = node("drv", "test.drv@1", None);
    drv.domain = Some(DomainSpec::Literal(Domain::Grid(128, 128)));
    let small_doomed = Node {
        id: id("small_doomed"),
        kernel: "test.small_mid@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "src".into(),
            Binding::Now(Source::Node {
                node: id("drv"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let small_light = Node {
        id: id("small_light"),
        kernel: "test.small_mid@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "src".into(),
            Binding::Now(Source::Node {
                node: id("drv"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let light_mid = Node {
        id: id("light_mid"),
        kernel: "test.light_mid@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "src".into(),
            Binding::Now(Source::Node {
                node: id("small_light"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: None,
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let sink = Node {
        id: id("sink"),
        kernel: "test.sink3@1".parse().unwrap(),
        inputs: BTreeMap::from([
            (
                "a".into(),
                Binding::Now(Source::Node {
                    node: id("small_doomed"),
                    port: "result".into(),
                }),
            ),
            (
                "b".into(),
                Binding::Now(Source::Node {
                    node: id("light_mid"),
                    port: "result".into(),
                }),
            ),
            (
                "drv".into(),
                Binding::Now(Source::Node {
                    node: id("drv"),
                    port: "result".into(),
                }),
            ),
        ]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(128, 128))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let scene = graph(
        vec![drv, small_doomed, small_light, light_mid, sink],
        "sink",
    );
    let mut ev = Evaluator::new();
    ev.set_fusion(false);
    for step in 1..=8 {
        ev.evaluate(
            &scene,
            &mut rt,
            &BTreeMap::new(),
            &Context {
                time: step as f64,
                ..Context::default()
            },
            &BTreeMap::new(),
        )
        .unwrap();
    }
    assert_eq!(
        compares.load(Ordering::SeqCst),
        0,
        "doomed and light-only small non-state GPU intermediates must never stall with same_resident"
    );
}

#[test]
fn transitive_prefer_host_prefetches_small_feedback_and_unlocks_control_chain() {
    use entelechy_abi::{Capabilities, Context, Domain, Invocation, Scope};
    use entelechy_ir::{
        Function, Instruction, Manifest, Mode, Module, Op, Port, PortType, Type, Value, ValueId,
    };
    use entelechy_kernel::{Backend, Downloading, ExecutionError, Prepared};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Pass;
    impl Prepared for Pass {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    struct ReadyDownload(Vec<u32>);
    impl Downloading for ReadyDownload {
        fn take(self: Box<Self>) -> Result<Vec<u32>, String> {
            Ok(self.0)
        }
    }

    struct SplitDevice {
        downloads_later: Arc<AtomicUsize>,
        sync_downloads: Arc<AtomicUsize>,
    }
    impl Backend for SplitDevice {
        fn name(&self) -> &'static str {
            "split-device"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, _: &entelechy_ir::Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Pass))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &entelechy_ir::Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let schema = module.manifest.outputs[0].ty.schema.clone();
            let v = (invocation.context.time as f32 + 1.0).to_bits();
            let words = vec![v; schema.storage_words(invocation.domain.count())];
            Ok(vec![scope.adopt_resident(
                schema,
                invocation.domain,
                Box::new(words),
            )?])
        }
        fn download(
            &self,
            device: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Vec<u32>, String> {
            self.sync_downloads.fetch_add(1, Ordering::SeqCst);
            let w = device.downcast_ref::<Vec<u32>>().unwrap();
            Ok(w[..byte_len / 4].to_vec())
        }
        fn download_later(
            &self,
            device: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<Box<dyn Downloading>, String> {
            self.downloads_later.fetch_add(1, Ordering::SeqCst);
            let w = device.downcast_ref::<Vec<u32>>().unwrap();
            Ok(Box::new(ReadyDownload(w[..byte_len / 4].to_vec())))
        }
        fn same_resident(
            &self,
            a: &(dyn std::any::Any + Send + Sync),
            b: &(dyn std::any::Any + Send + Sync),
            byte_len: usize,
        ) -> Result<bool, String> {
            let wa = a.downcast_ref::<Vec<u32>>().unwrap();
            let wb = b.downcast_ref::<Vec<u32>>().unwrap();
            Ok(wa[..byte_len / 4] == wb[..byte_len / 4])
        }
    }

    struct OrderedCpu;
    impl Backend for OrderedCpu {
        fn name(&self) -> &'static str {
            "ordered-cpu"
        }
        fn prepare(&self, _: &entelechy_ir::Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Pass))
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            module: &entelechy_ir::Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let schema = module.manifest.outputs[0].ty.schema.clone();
            let v = (invocation.context.time as f32 + 2.0).to_bits();
            let words = vec![v; schema.storage_words(invocation.domain.count())];
            Ok(vec![scope.adopt_storage(
                schema,
                invocation.domain,
                words,
            )?])
        }
    }

    let make_mod = |name: &str, inputs: &[&str], clocked: bool| {
        let mut requires: Capabilities = [Capability::FieldWrite].into_iter().collect();
        if !inputs.is_empty() {
            requires.insert(Capability::FieldRead);
        }
        if clocked {
            requires.insert(Capability::TimeRead);
        }
        entelechy_ir::validate(Module {
            manifest: Manifest {
                id: name.parse().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: inputs
                    .iter()
                    .map(|&n| Port {
                        name: n.into(),
                        ty: PortType::image(),
                    })
                    .collect(),
                params: vec![],
                outputs: vec![Port {
                    name: "result".into(),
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
        })
        .unwrap()
    };

    let downloads_later = Arc::new(AtomicUsize::new(0));
    let sync_downloads = Arc::new(AtomicUsize::new(0));
    let mut rt = Runtime::with_backends(
        1 << 24,
        Box::new(SplitDevice {
            downloads_later: Arc::clone(&downloads_later),
            sync_downloads: Arc::clone(&sync_downloads),
        }),
        Some(Box::new(OrderedCpu)),
    );
    rt.load(make_mod("test.init0@1", &[], false), "").unwrap();
    rt.load(make_mod("test.ctrl@1", &["prev_probe"], true), "")
        .unwrap();
    rt.load(make_mod("test.inst@1", &["ctrl"], false), "")
        .unwrap();
    // Large enough to run on GPU (`200x200` > small budget) and produce a tiny
    // `<~` feedback result (`16 B`) via `probe`.
    rt.load(make_mod("test.big@1", &["inst"], false), "")
        .unwrap();
    rt.load(make_mod("test.probe@1", &["big"], false), "")
        .unwrap();

    let mut init0 = node("init0", "test.init0@1", None);
    init0.domain = Some(DomainSpec::Literal(Domain::Grid(1, 1)));
    let ctrl = Node {
        id: id("ctrl"),
        kernel: "test.ctrl@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "prev_probe".into(),
            Binding::Previous {
                source: Source::Node {
                    node: id("probe"),
                    port: "result".into(),
                },
                initial: Source::Node {
                    node: id("init0"),
                    port: "result".into(),
                },
                migration: None,
            },
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let inst = Node {
        id: id("inst"),
        kernel: "test.inst@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "ctrl".into(),
            Binding::Now(Source::Node {
                node: id("ctrl"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(2, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let big = Node {
        id: id("big"),
        kernel: "test.big@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "inst".into(),
            Binding::Now(Source::Node {
                node: id("inst"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1000, 1000))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };
    let probe = Node {
        id: id("probe"),
        kernel: "test.probe@1".parse().unwrap(),
        inputs: BTreeMap::from([(
            "big".into(),
            Binding::Now(Source::Node {
                node: id("big"),
                port: "result".into(),
            }),
        )]),
        params: BTreeMap::new(),
        domain: Some(DomainSpec::Literal(Domain::Grid(1, 1))),
        is_async: false,
        awake: Vec::new(),
        at: None,
    };

    let mut scene = graph(vec![init0, ctrl, inst, big, probe], "inst");
    scene.outputs = vec![
        (
            "inst_out".into(),
            Source::Node {
                node: id("inst"),
                port: "result".into(),
            },
        ),
        (
            "probe_out".into(),
            Source::Node {
                node: id("probe"),
                port: "result".into(),
            },
        ),
    ];
    let mut ev = Evaluator::new();
    ev.set_fusion(false);
    // Mark `inst_out` as a Host-read output (same `prefer_host` seed as
    // `native_host_inputs` for `native.trace@2`).
    ev.set_host_outputs(std::collections::BTreeSet::from(["inst_out".into()]));

    let mut last_report = None;
    for step in 1..=4 {
        let rep = ev
            .evaluate(
                &scene,
                &mut rt,
                &BTreeMap::new(),
                &Context {
                    time: step as f64,
                    ..Context::default()
                },
                &BTreeMap::new(),
            )
            .unwrap();
        last_report = Some(rep);
    }
    let rep = last_report.unwrap();
    let ctrl_placed = rep
        .placements
        .iter()
        .find(|p| p.node == id("ctrl"))
        .unwrap();
    let inst_placed = rep
        .placements
        .iter()
        .find(|p| p.node == id("inst"))
        .unwrap();
    assert_eq!(ctrl_placed.backend, "ordered-cpu");
    assert_eq!(inst_placed.backend, "ordered-cpu");
    assert!(
        downloads_later.load(Ordering::SeqCst) >= 3,
        "probe's tiny <~ feedback must be prefetched asynchronously"
    );
    assert_eq!(
        sync_downloads.load(Ordering::SeqCst),
        0,
        "control chain must incur zero synchronous mid-frame downloads"
    );
}
