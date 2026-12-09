//! Content-addressed `IrHash` pipeline deduplication and refcounted handle
//! sharing tests on the Kernel Runtime.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use entelechy_abi::{
    Capabilities, Capability, Context, Domain, Invocation, PortType, Scalar, Schema, Scope, Shape,
    Type, Value,
};
use entelechy_ir::{
    BinaryOp, DEFAULT_BUDGET, Function, Instruction, KernelId, Manifest, Mode, Module, Op, Param,
    Port, Validated, ValueId, validate,
};
use entelechy_kernel::{Expect, Runtime};
use entelechy_rules::{Backend, ExecutionError, Prepared};

struct CountedPrepared;
impl Prepared for CountedPrepared {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct CountingBackend {
    prepares: Arc<AtomicUsize>,
}

impl Backend for CountingBackend {
    fn name(&self) -> &'static str {
        "counting"
    }

    fn shares_prepared_by_semantic_hash(&self) -> bool {
        true
    }

    fn prepare(&self, _module: &Validated) -> Result<Box<dyn Prepared>, String> {
        self.prepares.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(CountedPrepared))
    }

    fn execute(
        &self,
        _prepared: &dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
    ) -> Result<Vec<entelechy_abi::Handle>, ExecutionError> {
        let out = &module.manifest.outputs[0];
        let handle = scope
            .create(out.ty.schema.clone(), invocation.domain)
            .map_err(ExecutionError::Abi)?;
        Ok(vec![handle])
    }
}

fn alpha_variant(
    id: &str,
    in_name: &str,
    out_name: &str,
    param_name: &str,
    addend: f32,
) -> Validated {
    let mut requires = Capabilities::default();
    requires.insert(Capability::FieldWrite);
    validate(Module {
        manifest: Manifest {
            id: id.parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: in_name.into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            params: vec![Param {
                name: param_name.into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: out_name.into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(addend)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![(ValueId(2), format!("local_{param_name}"))],
        },
        merge: None,
        init: None,
    })
    .unwrap()
}

#[test]
fn alpha_equivalent_kernels_deduplicate_backend_preparation() {
    let prepares = Arc::new(AtomicUsize::new(0));
    let mut rt = Runtime::with_backend(
        1 << 16,
        Box::new(CountingBackend {
            prepares: Arc::clone(&prepares),
        }),
    );

    let first = rt
        .load(alpha_variant("alice.law@1", "a", "out", "gain", 2.0), "v1")
        .unwrap();
    assert_eq!(prepares.load(Ordering::SeqCst), 1);
    let stats = rt.prepared_cache_stats();
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.main_entries, 1);

    // Prepare 5 alpha-equivalent Kernels inline and through `Preparer`.
    let preparer = rt.preparer();
    for i in 2..=6 {
        let id = format!("bob.clone_{i}@1");
        let cand = preparer
            .prepare(
                alpha_variant(
                    &id,
                    &format!("in_{i}"),
                    &format!("dst_{i}"),
                    &format!("p_{i}"),
                    2.0,
                ),
                "clone",
            )
            .unwrap();
        assert_eq!(cand.semantic_hash(), first.semantic_hash().unwrap());
        let ver = rt.publish(cand, Expect::Any).unwrap();
        assert_eq!(ver.semantic_hash(), first.semantic_hash());
    }
    assert_eq!(
        prepares.load(Ordering::SeqCst),
        1,
        "alpha-equivalent Kernels must reuse the compiled pipeline without calling backend.prepare()"
    );
    let stats = rt.prepared_cache_stats();
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 5);
    assert!(rt.kernel_by_hash(first.semantic_hash().unwrap()).is_some());

    // A semantically distinct Kernel misses the cache and prepares once.
    let distinct = rt
        .load(
            alpha_variant("carol.other@1", "a", "out", "gain", 3.0),
            "v2",
        )
        .unwrap();
    assert_ne!(distinct.semantic_hash(), first.semantic_hash());
    assert_eq!(prepares.load(Ordering::SeqCst), 2);
    assert_eq!(rt.prepared_cache_stats().misses, 2);
}

#[test]
fn runtime_retain_and_release_share_fields_without_extra_budget() {
    let prepares = Arc::new(AtomicUsize::new(0));
    let mut rt = Runtime::with_backend(
        1 << 16,
        Box::new(CountingBackend {
            prepares: Arc::clone(&prepares),
        }),
    );
    let ver = rt
        .load(alpha_variant("test.make@1", "a", "out", "gain", 1.0), "")
        .unwrap();
    let input = rt
        .host_mut()
        .create(Schema::new(vec![Scalar::Float]), Domain::Rows(16))
        .unwrap();
    let out = rt
        .execute(
            &ver,
            &Invocation {
                inputs: vec![input],
                params: vec![Value::Float(1.0)],
                domain: Domain::Rows(16),
                context: Context::default(),
            },
        )
        .unwrap()[0];

    let used_before = rt.host().used_words();
    rt.retain(out).unwrap();
    rt.retain(out).unwrap();
    assert_eq!(rt.host().refcount(out), Ok(3));
    assert_eq!(rt.host().used_words(), used_before);

    // Non-final releases leave the handle live.
    rt.release(out).unwrap();
    rt.release(out).unwrap();
    assert_eq!(rt.host().refcount(out), Ok(1));

    // Final release frees both handles completely.
    rt.release(out).unwrap();
    rt.release(input).unwrap();
    assert_eq!(rt.host().live(), 0);
    assert_eq!(rt.host().used_words(), 0);
}
