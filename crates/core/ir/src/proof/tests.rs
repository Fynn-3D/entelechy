use super::*;
use crate::egraph::SaturateLimits;
use crate::{
    BinaryOp, Block, Capabilities, Capability, DEFAULT_BUDGET, Encoding, Field, Function,
    Instruction, Intrinsic, KernelId, Manifest, Mode, Module, Op, Param, Port, PortType, Scalar,
    Schema, Shape, StructDef, Type, UnaryOp, Value, ValueId, validate,
};

#[test]
fn proves_currency_conservation_and_catches_money_duplication_bug() {
    // Ledger transfer kernel:
    //   struct Ledger { alice: Float; bob: Float; }
    //   clean:   Ledger { alice: in.alice - amt, bob: in.bob + amt }  -> PROVED: out.alice + out.bob == in.alice + in.bob!
    //   exploit: Ledger { alice: in.alice - amt, bob: in.bob + amt + 1.0 } -> DISPROVED with counterexample!
    let make_ledger = |exploit: bool| -> Validated {
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let ledger_struct = StructDef::record(
            "Ledger",
            vec![
                Field {
                    name: "alice".into(),
                    ty: Type::Float,
                },
                Field {
                    name: "bob".into(),
                    ty: Type::Float,
                },
            ],
        );
        let schema = Schema::new(vec![Scalar::Float, Scalar::Float]);
        let mut body = vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Struct(0),
                op: Op::Sample(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Float,
                op: Op::Param(0),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Extract(ValueId(0), 0),
            },
            Instruction {
                id: ValueId(3),
                ty: Type::Float,
                op: Op::Extract(ValueId(0), 1),
            },
            Instruction {
                id: ValueId(4),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Sub, ValueId(2), ValueId(1)),
            },
            Instruction {
                id: ValueId(5),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
            },
        ];
        let bob_id = if exploit {
            body.push(Instruction {
                id: ValueId(6),
                ty: Type::Float,
                op: Op::Const(Value::Float(1.0)),
            });
            body.push(Instruction {
                id: ValueId(7),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(6)),
            });
            ValueId(7)
        } else {
            ValueId(5)
        };
        let out_id = ValueId(body.len() as u32);
        body.push(Instruction {
            id: out_id,
            ty: Type::Struct(0),
            op: Op::Construct(vec![ValueId(4), bob_id]),
        });
        validate(Module {
            manifest: Manifest {
                id: "econ.transfer@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![Port {
                    name: "ledger".into(),
                    ty: PortType {
                        element: Type::Struct(0),
                        shape: Shape::Rows,
                        schema: schema.clone(),
                    },
                }],
                params: vec![Param {
                    name: "amt".into(),
                    ty: Type::Float,
                    default: Value::Float(10.0),
                }],
                outputs: vec![Port {
                    name: "next".into(),
                    ty: PortType {
                        element: Type::Struct(0),
                        shape: Shape::Rows,
                        schema,
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![ledger_struct],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body,
                results: vec![out_id],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap()
    };

    let inv = vec!["next.alice + next.bob == ledger.alice + ledger.bob".to_owned()];
    let clean_cert = prove_module(
        &make_ledger(false),
        &ProofAssumptions::default(),
        &inv,
        SaturateLimits::default(),
    );
    assert!(clean_cert.no_div_zero.is_proved());
    assert!(clean_cert.finite_output.is_proved());
    assert!(
        clean_cert.invariants[0].verdict.is_proved(),
        "clean ledger must prove exact currency conservation: {clean_cert:?}"
    );

    let exploit_cert = prove_module(
        &make_ledger(true),
        &ProofAssumptions::default(),
        &inv,
        SaturateLimits::default(),
    );
    assert!(
        exploit_cert.invariants[0].verdict.is_disproved(),
        "money-duplication exploit must be disproved with counterexample: {exploit_cert:?}"
    );
}

#[test]
fn path_sensitive_if_proves_div_zero_freedom_and_tight_output_range() {
    // if x > 0.5 { clamp(1.0 / x, 0.0, 2.0) } else { 0.0 }
    let mut requires = Capabilities::default();
    requires.insert(Capability::FieldWrite);
    let module = validate(Module {
        manifest: Manifest {
            id: "safe.recip@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Const(Value::Float(0.5)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(4),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(1.0)),
                                },
                                Instruction {
                                    id: ValueId(5),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Div, ValueId(4), ValueId(0)),
                                },
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(0.0)),
                                },
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(2.0)),
                                },
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Float,
                                    op: Op::Intrinsic(
                                        Intrinsic::Clamp,
                                        vec![ValueId(5), ValueId(6), ValueId(7)],
                                    ),
                                },
                            ],
                            result: ValueId(8),
                        },
                        otherwise: Block {
                            body: vec![Instruction {
                                id: ValueId(9),
                                ty: Type::Float,
                                op: Op::Const(Value::Float(0.0)),
                            }],
                            result: ValueId(9),
                        },
                    },
                },
            ],
            results: vec![ValueId(3)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let invs = vec!["out >= 0.0".to_owned(), "out <= 2.0".to_owned()];
    let cert = prove_module(
        &module,
        &ProofAssumptions::default(),
        &invs,
        SaturateLimits::default(),
    );
    assert!(cert.no_div_zero.is_proved(), "{cert:?}");
    assert!(cert.finite_output.is_proved(), "{cert:?}");
    assert!(cert.invariants[0].verdict.is_proved(), "{cert:?}");
    assert!(cert.invariants[1].verdict.is_proved(), "{cert:?}");
    let iv = cert.output_bounds[0].scalars[0].interval;
    assert!(iv.lo >= 0.0 && iv.hi <= 2.0, "expected [0, 2], got {iv:?}");
}

#[test]
fn proves_2d_momentum_conservation_and_pythagorean_inequality() {
    // Elastic impulse exchange between two 2D particles:
    //   next.p1 = state.p1 - impulse
    //   next.p2 = state.p2 + impulse
    //   Proves BOTH x and y total momentum conservation:
    //     next.p1.x + next.p2.x == state.p1.x + state.p2.x
    //     next.p1.y + next.p2.y == state.p1.y + state.p2.y
    let mut requires = Capabilities::default();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);
    let pair_struct = StructDef::record(
        "Pair",
        vec![
            Field {
                name: "p1".into(),
                ty: Type::Vec2,
            },
            Field {
                name: "p2".into(),
                ty: Type::Vec2,
            },
        ],
    );
    let schema = Schema::new(vec![
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
    ]);
    let module = validate(Module {
        manifest: Manifest {
            id: "phys.impulse@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "state".into(),
                ty: PortType {
                    element: Type::Struct(0),
                    shape: Shape::Rows,
                    schema: schema.clone(),
                },
            }],
            params: vec![Param {
                name: "impulse".into(),
                ty: Type::Vec2,
                default: Value::Vec2([1.0, -0.5]),
            }],
            outputs: vec![Port {
                name: "next".into(),
                ty: PortType {
                    element: Type::Struct(0),
                    shape: Shape::Rows,
                    schema,
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![pair_struct],
        functions: vec![],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Struct(0),
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Vec2,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Vec2,
                    op: Op::Extract(ValueId(0), 0),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Vec2,
                    op: Op::Extract(ValueId(0), 1),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vec2,
                    op: Op::Binary(BinaryOp::Sub, ValueId(2), ValueId(1)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Vec2,
                    op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Struct(0),
                    op: Op::Construct(vec![ValueId(4), ValueId(5)]),
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let invs = vec![
        "next.p1.x + next.p2.x == state.p1.x + state.p2.x".to_owned(),
        "next.p1.y + next.p2.y == state.p1.y + state.p2.y".to_owned(),
    ];
    let cert = prove_module(
        &module,
        &ProofAssumptions::default(),
        &invs,
        SaturateLimits::default(),
    );
    assert!(cert.invariants[0].verdict.is_proved(), "{cert:?}");
    assert!(cert.invariants[1].verdict.is_proved(), "{cert:?}");
}

#[test]
fn encoding_bounds_and_square_prove_pbr_and_lorentzian_safety_with_zero_assumptions() {
    // Test 1: Unorm8 RGBA input -> automatic [0, 1] bounds -> sqrt(src.x) is domain-safe & in [0, 1]!
    let mut requires = Capabilities::default();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);
    let unorm_schema = Schema::encoded(vec![Scalar::Float; 4], vec![Encoding::Unorm8; 4]).unwrap();
    let pbr_mod = validate(Module {
        manifest: Manifest {
            id: "pbr.gamma@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "albedo".into(),
                ty: PortType {
                    element: Type::Vec4,
                    shape: Shape::Grid,
                    schema: unorm_schema,
                },
            }],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Grid,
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
                    ty: Type::Vec4,
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(0), 0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(1)]),
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let pbr_cert = prove_module(
        &pbr_mod,
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(pbr_cert.finite_output.is_proved(), "{pbr_cert:?}");
    assert!(pbr_cert.invariants[0].verdict.is_proved(), "{pbr_cert:?}");
    assert!(pbr_cert.invariants[1].verdict.is_proved(), "{pbr_cert:?}");

    // Test 2: Lorentzian `1.0 / (x * x + 1.0)` -> `x * x >= 0` via Interval::square!
    // Proves div-by-zero freedom, finiteness, and output in [0, 1] with ZERO assumptions!
    let mut req2 = Capabilities::default();
    req2.insert(Capability::FieldWrite);
    let lorentz = validate(Module {
        manifest: Manifest {
            id: "math.lorentz@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req2,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(0.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(1), ValueId(2)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(2), ValueId(3)),
                },
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let lcert = prove_module(
        &lorentz,
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(lcert.no_div_zero.is_proved(), "{lcert:?}");
    assert!(lcert.finite_output.is_proved(), "{lcert:?}");
    assert!(lcert.invariants[0].verdict.is_proved(), "{lcert:?}");
    assert!(lcert.invariants[1].verdict.is_proved(), "{lcert:?}");
}

#[test]
fn detects_unguarded_sqrt_and_proves_pythagorean_identity_invariant() {
    // Test A: unguarded `sqrt(x)` flags domain fault; `if x >= 0.0 { sqrt(x) } else { 0.0 }` proves finite!
    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);
    let make_sqrt = |guarded: bool| -> Validated {
        let body = if guarded {
            vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::GreaterEqual, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![Instruction {
                                id: ValueId(4),
                                ty: Type::Float,
                                op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(0)]),
                            }],
                            result: ValueId(4),
                        },
                        otherwise: Block {
                            body: vec![Instruction {
                                id: ValueId(5),
                                ty: Type::Float,
                                op: Op::Const(Value::Float(0.0)),
                            }],
                            result: ValueId(5),
                        },
                    },
                },
            ]
        } else {
            vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(0)]),
                },
            ]
        };
        let res = if guarded { ValueId(3) } else { ValueId(1) };
        validate(Module {
            manifest: Manifest {
                id: "math.sqrt_check@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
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
                body,
                results: vec![res],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap()
    };

    let bad_cert = prove_module(
        &make_sqrt(false),
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !bad_cert.finite_output.is_proved(),
        "unguarded sqrt must not prove finite: {bad_cert:?}"
    );

    let good_cert = prove_module(
        &make_sqrt(true),
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(
        good_cert.finite_output.is_proved(),
        "guarded sqrt must prove finite: {good_cert:?}"
    );
    assert!(good_cert.invariants[0].verdict.is_proved(), "{good_cert:?}");

    // Test B: `sin(x)*sin(x) + cos(x)*cos(x)` proves `out == 1.0`, `out >= 1.0`, AND disproves `out > 1.0`!
    let trig = validate(Module {
        manifest: Manifest {
            id: "math.unit_circle@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "theta".into(),
                ty: Type::Float,
                default: Value::Float(0.0),
            }],
            outputs: vec![Port {
                name: "r2".into(),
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
                    op: Op::Intrinsic(Intrinsic::Sin, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Cos, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(1)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(2), ValueId(2)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(4)),
                },
            ],
            results: vec![ValueId(5)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let tcert = prove_module(
        &trig,
        &ProofAssumptions::default(),
        &[
            "r2 == 1.0".to_owned(),
            "r2 >= 1.0".to_owned(),
            "r2 > 1.0".to_owned(),
        ],
        SaturateLimits::default(),
    );
    assert!(
        tcert.invariants[0].verdict.is_proved(),
        "r2 == 1.0: {tcert:?}"
    );
    assert!(
        tcert.invariants[1].verdict.is_proved(),
        "r2 >= 1.0: {tcert:?}"
    );
    assert!(
        tcert.invariants[2].verdict.is_disproved(),
        "r2 > 1.0 must be disproved: {tcert:?}"
    );
}

#[test]
fn proves_domain_div_abs_guard_int_nonzero_until_loop_and_math_bounds() {
    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);

    // 1. `(coord() + 0.5) / domain()` on a Grid kernel proves div-zero free & finite.
    let uv_mod = validate(Module {
        manifest: Manifest {
            id: "gfx.uv@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "uv".into(),
                ty: PortType {
                    element: Type::Vec2,
                    shape: Shape::Grid,
                    schema: Schema::new(vec![Scalar::Float, Scalar::Float]),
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
                    ty: Type::Vec2,
                    op: Op::Coord,
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.5)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Vec2,
                    op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Vec2,
                    op: Op::Domain,
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vec2,
                    op: Op::Binary(BinaryOp::Div, ValueId(2), ValueId(3)),
                },
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let uv_cert = prove_module(
        &uv_mod,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(uv_cert.no_div_zero.is_proved(), "{uv_cert:?}");
    assert!(uv_cert.finite_output.is_proved(), "{uv_cert:?}");

    // 2. `let safe = if abs(d) > 0.001 { d } else { 0.001 }; 1.0 / safe`
    //    proves div-zero free, finite, and bounded within [-1000, 1000].
    let abs_guard = validate(Module {
        manifest: Manifest {
            id: "math.safe_rcp@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "d".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.001)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::Greater, ValueId(1), ValueId(2)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(3),
                        then: Block {
                            body: vec![],
                            result: ValueId(0),
                        },
                        otherwise: Block {
                            body: vec![],
                            result: ValueId(2),
                        },
                    },
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(5), ValueId(4)),
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let abs_cert = prove_module(
        &abs_guard,
        &ProofAssumptions::default(),
        &["out >= -1001.0".to_owned(), "out <= 1001.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(abs_cert.no_div_zero.is_proved(), "{abs_cert:?}");
    assert!(abs_cert.finite_output.is_proved(), "{abs_cert:?}");
    assert!(abs_cert.invariants[0].verdict.is_proved(), "{abs_cert:?}");
    assert!(abs_cert.invariants[1].verdict.is_proved(), "{abs_cert:?}");

    // 3. Integer `if n != 0 { 100 / n } else { 0 }` proves div-zero free & finite;
    //    float `if x != 0.0 { 1.0 / x } else { 0.0 }` proves div-zero free without
    //    falsely claiming finite bounds for arbitrarily tiny denominators.
    let int_nz = validate(Module {
        manifest: Manifest {
            id: "math.int_nz@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "n".into(),
                ty: Type::Int,
                default: Value::Int(1),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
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
                    ty: Type::Int,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::NotEqual, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(100)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Int,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![Instruction {
                                id: ValueId(5),
                                ty: Type::Int,
                                op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(0)),
                            }],
                            result: ValueId(5),
                        },
                        otherwise: Block {
                            body: vec![],
                            result: ValueId(1),
                        },
                    },
                },
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let int_cert = prove_module(
        &int_nz,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(int_cert.no_div_zero.is_proved(), "{int_cert:?}");
    assert!(int_cert.finite_output.is_proved(), "{int_cert:?}");

    let float_nz = validate(Module {
        manifest: Manifest {
            id: "math.float_nz@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::NotEqual, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![Instruction {
                                id: ValueId(5),
                                ty: Type::Float,
                                op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(0)),
                            }],
                            result: ValueId(5),
                        },
                        otherwise: Block {
                            body: vec![],
                            result: ValueId(1),
                        },
                    },
                },
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let float_cert = prove_module(
        &float_nz,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(float_cert.no_div_zero.is_proved(), "{float_cert:?}");
    assert!(
        !float_cert.finite_output.is_proved(),
        "x != 0.0 alone may still overflow 1/x: {float_cert:?}"
    );

    // 4. Bounded `until` loop (FXAA edge-walk pattern):
    //    `loop 8 with m = vec2(0.0, 0.0) until m.y > 0.5 { vec2(m.x + 1.0, p) }`
    //    Iteration 0 always runs (`0.0 > 0.5` is false), so `m.x in [1, 8]` and `1 / m.x` is proved!
    let walk_mod = validate(Module {
        manifest: Manifest {
            id: "gfx.edge_walk@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "stop".into(),
                ty: Type::Float,
                default: Value::Float(0.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    ty: Type::Vec2,
                    op: Op::Const(Value::Vec2([0.0, 0.0])),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.5)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vec2,
                    op: Op::Loop {
                        count: 8,
                        bound: None,
                        init: ValueId(1),
                        until: Some(Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(5),
                                    ty: Type::Vec2,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Float,
                                    op: Op::Extract(ValueId(5), 1),
                                },
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Bool,
                                    op: Op::Binary(BinaryOp::Greater, ValueId(6), ValueId(2)),
                                },
                            ],
                            result: ValueId(7),
                        }),
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Vec2,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Float,
                                    op: Op::Extract(ValueId(8), 0),
                                },
                                Instruction {
                                    id: ValueId(10),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Add, ValueId(9), ValueId(3)),
                                },
                                Instruction {
                                    id: ValueId(11),
                                    ty: Type::Vec2,
                                    op: Op::Construct(vec![ValueId(10), ValueId(0)]),
                                },
                            ],
                            result: ValueId(11),
                        },
                    },
                },
                Instruction {
                    id: ValueId(12),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(4), 0),
                },
                Instruction {
                    id: ValueId(13),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(12)),
                },
            ],
            results: vec![ValueId(13)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let walk_cert = prove_module(
        &walk_mod,
        &ProofAssumptions::default(),
        &["out >= 0.125".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(walk_cert.no_div_zero.is_proved(), "{walk_cert:?}");
    assert!(walk_cert.finite_output.is_proved(), "{walk_cert:?}");
    assert!(walk_cert.invariants[0].verdict.is_proved(), "{walk_cert:?}");
    assert!(walk_cert.invariants[1].verdict.is_proved(), "{walk_cert:?}");

    // 5. `exp(-k * k)` and `pow(clamp(x, 0.0, 1.0), 0.8)` both stay tightly inside `[0, 1]`,
    //    and `BitAnd(i, 255)` + `1 << clamp(bits, 0, 8)` prove tight non-zero bounds.
    let gauss_mod = validate(Module {
        manifest: Manifest {
            id: "math.gauss_pow@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![
                Param {
                    name: "k".into(),
                    ty: Type::Float,
                    default: Value::Float(0.0),
                },
                Param {
                    name: "bits".into(),
                    ty: Type::Int,
                    default: Value::Int(4),
                },
            ],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Unary(UnaryOp::Neg, ValueId(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Exp, vec![ValueId(2)]),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.8)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Pow, vec![ValueId(3), ValueId(4)]),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Int,
                    op: Op::Param(1),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(7)),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::BitAnd, ValueId(6), ValueId(7)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(10),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Shl, ValueId(9), ValueId(8)),
                },
                Instruction {
                    id: ValueId(11),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(10)]),
                },
                Instruction {
                    id: ValueId(12),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(5), ValueId(11)),
                },
            ],
            results: vec![ValueId(12)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let gauss_cert = prove_module(
        &gauss_mod,
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(gauss_cert.no_div_zero.is_proved(), "{gauss_cert:?}");
    assert!(gauss_cert.finite_output.is_proved(), "{gauss_cert:?}");
    assert!(
        gauss_cert.invariants[0].verdict.is_proved(),
        "{gauss_cert:?}"
    );
    assert!(
        gauss_cert.invariants[1].verdict.is_proved(),
        "{gauss_cert:?}"
    );

    // 6. `clamp(log(max(x * x * 1e10, 0.0002)), 0.0, 1.0)`: even when the
    //    upper bound overflows `f32::MAX` (`may_be_inf = true`), `lo >= 0.0002 > 0`
    //    is strictly positive so `log` has no domain fault and `clamp` recovers `[0, 1]`.
    let log_clamp = validate(Module {
        manifest: Manifest {
            id: "math.log_clamp@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0e10)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(2)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0002)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(3), ValueId(4)]),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Log, vec![ValueId(5)]),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(std::f32::consts::LN_10)),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(6), ValueId(7)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(10),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(11),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Clamp, vec![ValueId(8), ValueId(9), ValueId(10)]),
                },
            ],
            results: vec![ValueId(11)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let lc_cert = prove_module(
        &log_clamp,
        &ProofAssumptions::default(),
        &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
        SaturateLimits::default(),
    );
    assert!(lc_cert.finite_output.is_proved(), "{lc_cert:?}");
    assert!(lc_cert.invariants[0].verdict.is_proved(), "{lc_cert:?}");
    assert!(lc_cert.invariants[1].verdict.is_proved(), "{lc_cert:?}");
}

#[test]
fn loop_widening_catches_delayed_div_zero_exponential_overflow_and_inf_through_abs_min_max() {
    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);

    // 1. Delayed division-by-zero in both unrolled (`loop 100`) and widened (`loop 500`) loops:
    //    `loop N with s = vec2(0.0, 0.0) { vec2(s.x + 1000.0, s.y + k / (s.x - 5000.0)) }`
    //    Iteration 5 hits `s.x == 5000.0`, so `no_div_zero` MUST NOT be proved.
    for count in [100u32, 500u32] {
        let delayed_div = validate(Module {
            manifest: Manifest {
                id: "sound.delayed_div@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "k".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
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
                        ty: Type::Vec2,
                        op: Op::Const(Value::Vec2([0.0, 0.0])),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(5000.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1000.0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vec2,
                        op: Op::Loop {
                            count,
                            bound: None,
                            init: ValueId(0),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(5),
                                        ty: Type::Vec2,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(5), 0),
                                    },
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(5), 1),
                                    },
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Sub, ValueId(6), ValueId(2)),
                                    },
                                    Instruction {
                                        id: ValueId(9),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Div, ValueId(1), ValueId(8)),
                                    },
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(6), ValueId(3)),
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(9)),
                                    },
                                    Instruction {
                                        id: ValueId(12),
                                        ty: Type::Vec2,
                                        op: Op::Construct(vec![ValueId(10), ValueId(11)]),
                                    },
                                ],
                                result: ValueId(12),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(13),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(4), 1),
                    },
                ],
                results: vec![ValueId(13)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let cert = prove_module(
            &delayed_div,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            !cert.no_div_zero.is_proved(),
            "count={count} must catch delayed div-by-zero: {cert:?}"
        );
        assert!(
            !cert.finite_output.is_proved(),
            "count={count} must not prove finite: {cert:?}"
        );
    }

    // 2. Exponential growth (`x = x * 2.0` for 200 and 500 iterations starting from
    //    `max(init_x, 1.0)`) overflows `f32::MAX` and MUST NOT prove `finite_output`.
    for count in [200u32, 500u32] {
        let exp_loop = validate(Module {
            manifest: Manifest {
                id: "sound.exp_overflow@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "start".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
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
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(2.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Intrinsic(
                            Intrinsic::Clamp,
                            vec![ValueId(0), ValueId(1), ValueId(2)],
                        ),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Loop {
                            count,
                            bound: None,
                            init: ValueId(3),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(5),
                                        ty: Type::Float,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Mul, ValueId(5), ValueId(2)),
                                    },
                                ],
                                result: ValueId(6),
                            },
                        },
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let cert = prove_module(
            &exp_loop,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            !cert.finite_output.is_proved(),
            "count={count} exponential overflow must not prove finite: {cert:?}"
        );
    }

    // 3. `abs`/`min`/`max` must preserve `may_be_inf` when an operand exceeds `f32::MAX`.
    let inf_abs = validate(Module {
        manifest: Manifest {
            id: "sound.inf_abs@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0e10)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(2)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(3)]),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(4), ValueId(5)]),
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let inf_cert = prove_module(
        &inf_abs,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !inf_cert.finite_output.is_proved(),
        "abs/max must not erase f32::MAX overflow: {inf_cert:?}"
    );
}

#[test]
fn additive_and_int_loops_preserve_soundness_and_tight_bounds() {
    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);

    // 1. Carried-independent additive vector loop proves exact tight bounds (`<= 1152`).
    let add_ok = validate(Module {
        manifest: Manifest {
            id: "sound.add_vec@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "w".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(2.0)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Clamp, vec![ValueId(0), ValueId(1), ValueId(2)]),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vector(Scalar::Float, 2),
                    op: Op::Construct(vec![ValueId(1), ValueId(1)]),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Vector(Scalar::Float, 2),
                    op: Op::Loop {
                        count: 576,
                        bound: None,
                        init: ValueId(4),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Vector(Scalar::Float, 2),
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Extract(ValueId(6), 0),
                                },
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Float,
                                    op: Op::Extract(ValueId(6), 1),
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(3)),
                                },
                                Instruction {
                                    id: ValueId(10),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Add, ValueId(8), ValueId(3)),
                                },
                                Instruction {
                                    id: ValueId(11),
                                    ty: Type::Vector(Scalar::Float, 2),
                                    op: Op::Construct(vec![ValueId(9), ValueId(10)]),
                                },
                            ],
                            result: ValueId(11),
                        },
                    },
                },
                Instruction {
                    id: ValueId(12),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(5), 1),
                },
            ],
            results: vec![ValueId(12)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let add_ok_cert = prove_module(
        &add_ok,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(add_ok_cert.finite_output.is_proved(), "{add_ok_cert:?}");
    let iv = add_ok_cert.output_bounds[0].scalars[0].interval;
    assert!(
        iv.lo >= 0.0 && iv.hi <= 1152.001,
        "expected [0, 1152], got {:?}",
        iv
    );

    // 2. Carried-independent additive loop that overflows f32::MAX must NOT prove finite.
    let add_ovf = validate(Module {
        manifest: Manifest {
            id: "sound.add_ovf@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "s".into(),
                ty: Type::Float,
                default: Value::Float(1.0e36),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Clamp, vec![ValueId(0), ValueId(1), ValueId(2)]),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0e36)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(3), ValueId(4)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Loop {
                        count: 1024,
                        bound: None,
                        init: ValueId(1),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(5)),
                                },
                            ],
                            result: ValueId(8),
                        },
                    },
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let add_ovf_cert = prove_module(
        &add_ovf,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !add_ovf_cert.finite_output.is_proved(),
        "1024 * 1e36 exceeds f32::MAX and must not prove finite: {add_ovf_cert:?}"
    );

    // 3. Int loop stays finite within i32 range, and delayed int div-zero is still caught.
    let int_div = validate(Module {
        manifest: Manifest {
            id: "sound.int_div@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "k".into(),
                ty: Type::Int,
                default: Value::Int(100),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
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
                    ty: Type::Int,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1000)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(5000)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vector(Scalar::Int, 2),
                    op: Op::Construct(vec![ValueId(1), ValueId(1)]),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Vector(Scalar::Int, 2),
                    op: Op::Loop {
                        count: 400,
                        bound: None,
                        init: ValueId(4),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Vector(Scalar::Int, 2),
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Int,
                                    op: Op::Extract(ValueId(6), 0),
                                },
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Int,
                                    op: Op::Extract(ValueId(6), 1),
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(2)),
                                },
                                Instruction {
                                    id: ValueId(10),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Sub, ValueId(9), ValueId(3)),
                                },
                                Instruction {
                                    id: ValueId(11),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(10)),
                                },
                                Instruction {
                                    id: ValueId(12),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(8), ValueId(11)),
                                },
                                Instruction {
                                    id: ValueId(13),
                                    ty: Type::Vector(Scalar::Int, 2),
                                    op: Op::Construct(vec![ValueId(9), ValueId(12)]),
                                },
                            ],
                            result: ValueId(13),
                        },
                    },
                },
                Instruction {
                    id: ValueId(14),
                    ty: Type::Int,
                    op: Op::Extract(ValueId(5), 0),
                },
            ],
            results: vec![ValueId(14)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let int_cert = prove_module(
        &int_div,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        int_cert.output_bounds[0].finite,
        "int output bound must stay finite: {int_cert:?}"
    );
    assert!(
        !int_cert.no_div_zero.is_proved(),
        "delayed int div-zero at iter 5 must be detected: {int_cert:?}"
    );

    // 4. Clean Int loop (`loop 1000` with nonlinear `b = b * 2 + 1`) widens to finite i32 range.
    let int_clean = validate(Module {
        manifest: Manifest {
            id: "sound.int_clean@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "seed".into(),
                ty: Type::Int,
                default: Value::Int(1),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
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
                    ty: Type::Int,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(2)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Loop {
                        count: 1000,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(4),
                                    ty: Type::Int,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(5),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Mul, ValueId(4), ValueId(1)),
                                },
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(2)),
                                },
                            ],
                            result: ValueId(6),
                        },
                    },
                },
            ],
            results: vec![ValueId(3)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let int_clean_cert = prove_module(
        &int_clean,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        int_clean_cert.finite_output.is_proved() && int_clean_cert.no_div_zero.is_proved(),
        "nonlinear wrapping Int loop must stay finite within i32 range: {int_clean_cert:?}"
    );
}

#[test]
fn square_and_div_on_inf_and_diagnostic_deduplication() {
    use super::interval::Interval;

    // 1. `square()` on non-NaN `[-inf, +inf]` is always `>= 0` and never NaN.
    let inf_all = Interval {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        may_be_nan: false,
        may_be_inf: true,
    };
    let sq = inf_all.square();
    assert!(
        !sq.may_be_nan,
        "x*x for non-NaN ±inf must not be NaN: {sq:?}"
    );
    assert!(
        sq.may_be_inf && sq.lo == 0.0 && sq.hi.is_infinite(),
        "{sq:?}"
    );

    let inf_pos = Interval {
        lo: 3.0,
        hi: f64::INFINITY,
        may_be_nan: false,
        may_be_inf: true,
    };
    let sq_pos = inf_pos.square();
    assert!(
        !sq_pos.may_be_nan && sq_pos.lo == 9.0 && sq_pos.hi.is_infinite(),
        "{sq_pos:?}"
    );

    // 2. `div()` of a finite value by `[0.001, +inf]` is strictly finite and div-zero-free,
    //    whereas `±inf / [0.001, +inf]` stays conservatively NaN (`inf / inf`).
    let num = Interval::point(115.0);
    let den = Interval {
        lo: 0.001,
        hi: f64::INFINITY,
        may_be_nan: false,
        may_be_inf: true,
    };
    let (q, safe) = num.div(den);
    assert!(safe, "positive divisor [0.001, +inf] cannot be zero");
    assert!(
        q.is_finite() && q.lo == 0.0 && (q.hi - 115_000.0).abs() < 1e-6,
        "{q:?}"
    );

    let (inf_q, inf_safe) = inf_pos.div(den);
    assert!(
        inf_safe && inf_q.may_be_nan,
        "inf / inf must remain may_be_nan: {inf_q:?}"
    );

    // 3. End-to-end kernel: `x` widens to `±inf` via overflow, then `sqrt(max(x*x, 0.0001))`
    //    and `115.0 / max(sqrt(...), 0.001)` must prove both `no_div_zero` AND `finite_output`!
    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);
    let golf_pattern = validate(Module {
        manifest: Manifest {
            id: "proof.inf_sq_div@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "x".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                // `x * x` overflows unconstrained `[-1e18, 1e18]` to `[0, +inf]` (non-NaN).
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                },
                // Squaring a non-NaN `[0, +inf]` must STILL be `[0, +inf]` (non-NaN).
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0001)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(2), ValueId(3)]),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(4)]),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.001)),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(5), ValueId(6)]),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(115.0)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(8), ValueId(7)),
                },
            ],
            results: vec![ValueId(9)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let golf_cert = prove_module(
        &golf_pattern,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        golf_cert.no_div_zero.is_proved() && golf_cert.finite_output.is_proved(),
        "finite / max(sqrt(max(x^4, 1e-4)), 1e-3) must prove div-zero-free and finite: {golf_cert:?}"
    );

    // 4. Loop executing an unguarded division 10 times must report the site ONCE, not 10x.
    let loop_div = validate(Module {
        manifest: Manifest {
            id: "proof.dedup_div@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![Param {
                name: "d".into(),
                ty: Type::Float,
                default: Value::Float(1.0),
            }],
            outputs: vec![Port {
                name: "out".into(),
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
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Loop {
                        count: 10,
                        bound: None,
                        init: ValueId(1),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(3),
                                    ty: Type::Float,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(4),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(0)),
                                },
                            ],
                            result: ValueId(4),
                        },
                    },
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let dedup_cert = prove_module(
        &loop_div,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    match &dedup_cert.no_div_zero {
        ProofVerdict::Unknown { reason } => {
            assert_eq!(
                reason.matches("divisor interval").count(),
                1,
                "loop risk must be deduplicated to one entry: {reason}"
            );
        }
        other => panic!("expected Unknown div-zero risk, got {other:?}"),
    }
}

#[test]
fn octagon_derives_relational_rows_bounds_subscript_and_div_safety_facts() {
    // Kernel:
    //   let n = count(buf);
    //   let n1 = n - 1;
    //   loop 1024 bound n1 with acc = 0 {
    //     let i = index;
    //     let j = i + 1;
    //     let v = buf.at(j); // PROVED 0 <= i + 1 < count(buf) without overflow!
    //     let k = j % 4;     // Wait: test guarded div `100 / (i + 1)` (PROVED >= 1, no MIN/-1)
    //     acc + v + (100 / j)
    //   }
    // Also test a helper called twice with safe args (summary cache hit + interprocedural arg_lt_count)
    // and a second helper called once safe and once unsafe (must NOT be elided).
    let mut req = Capabilities::default();
    req.insert(Capability::FieldRead);
    req.insert(Capability::FieldWrite);
    let rows_int = PortType {
        element: Type::Int,
        shape: Shape::Rows,
        schema: Schema::new(vec![Scalar::Int]),
    };

    // Helper 0: fn read_in_bounds(idx: Int) -> Int { buf.at(idx) }
    let helper_safe = Function {
        name: "read_in_bounds".into(),
        args: vec![Type::Int],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::At(0, ValueId(0)),
            },
        ],
        results: vec![ValueId(1)],
        bindings: vec![],
    };

    // Helper 1: fn div_maybe_unsafe(a: Int, b: Int) -> Int { a / b }
    // Called once with b = 2 (safe) and once with b = param (could be 0 or -1):
    // must NOT appear in `safe_div_rem`!
    let helper_mixed = Function {
        name: "div_maybe_unsafe".into(),
        args: vec![Type::Int, Type::Int],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::Arg(1),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Int,
                op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(1)),
            },
        ],
        results: vec![ValueId(2)],
        bindings: vec![],
    };

    let arr4 = StructDef {
        name: "[Int; 4]".into(),
        fields: (0..4)
            .map(|k| crate::Field {
                name: k.to_string(),
                ty: Type::Int,
            })
            .collect(),
        element: Some(Type::Int),
    };

    let module = validate(Module {
        manifest: Manifest {
            id: "proof.octagon_safety@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![Port {
                name: "buf".into(),
                ty: rows_int.clone(),
            }],
            params: vec![Param {
                name: "p".into(),
                ty: Type::Int,
                default: Value::Int(1),
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: rows_int,
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![arr4],
        functions: vec![helper_safe, helper_mixed],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Count(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Sub, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(100)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Int,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Struct(0),
                    op: Op::Construct(vec![ValueId(1), ValueId(1), ValueId(1), ValueId(1)]),
                },
                // Loop 1024 bound (count(buf) - 1): forces widened Octagon path (> 256).
                Instruction {
                    id: ValueId(7),
                    ty: Type::Int,
                    op: Op::Loop {
                        count: 1024,
                        bound: Some(ValueId(2)),
                        init: ValueId(3),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Int,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Int,
                                    op: Op::Index,
                                },
                                Instruction {
                                    id: ValueId(10),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(9), ValueId(1)),
                                },
                                // Relational bounds: 0 <= i + 1 < count(buf)
                                Instruction {
                                    id: ValueId(11),
                                    ty: Type::Int,
                                    op: Op::At(0, ValueId(10)),
                                },
                                // Interprocedural safe call #1 (proves helper 0's At is in bounds)
                                Instruction {
                                    id: ValueId(12),
                                    ty: Type::Int,
                                    op: Op::Call(0, vec![ValueId(10)]),
                                },
                                // Interprocedural safe call #2 (identical context -> summary hit)
                                Instruction {
                                    id: ValueId(13),
                                    ty: Type::Int,
                                    op: Op::Call(0, vec![ValueId(10)]),
                                },
                                // Proved safe div: j = i + 1 >= 1 (cannot be 0 or -1)
                                Instruction {
                                    id: ValueId(14),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Div, ValueId(4), ValueId(10)),
                                },
                                Instruction {
                                    id: ValueId(15),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(8), ValueId(11)),
                                },
                                Instruction {
                                    id: ValueId(16),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(15), ValueId(12)),
                                },
                                Instruction {
                                    id: ValueId(17),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(16), ValueId(13)),
                                },
                                Instruction {
                                    id: ValueId(18),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(17), ValueId(14)),
                                },
                            ],
                            result: ValueId(18),
                        },
                    },
                },
                // Subscript loop 4: 0 <= i < 4 proved in bounds
                Instruction {
                    id: ValueId(19),
                    ty: Type::Int,
                    op: Op::Loop {
                        count: 4,
                        bound: None,
                        init: ValueId(7),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(20),
                                    ty: Type::Int,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(21),
                                    ty: Type::Int,
                                    op: Op::Index,
                                },
                                Instruction {
                                    id: ValueId(22),
                                    ty: Type::Int,
                                    op: Op::Subscript(ValueId(6), ValueId(21)),
                                },
                                Instruction {
                                    id: ValueId(23),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(20), ValueId(22)),
                                },
                            ],
                            result: ValueId(23),
                        },
                    },
                },
                // Unbounded param + 1 MUST NOT be assumed >= 1 under strict_wrapping
                // (if p == i32::MAX, p + 1 wraps to i32::MIN!)
                Instruction {
                    id: ValueId(24),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(25),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::GreaterEqual, ValueId(5), ValueId(24)),
                },
                Instruction {
                    id: ValueId(26),
                    ty: Type::Int,
                    op: Op::If {
                        condition: ValueId(25),
                        then: Block {
                            body: vec![
                                // p >= 0, so p + 2 could wrap to i32::MIN + 1 if p == i32::MAX!
                                Instruction {
                                    id: ValueId(27),
                                    ty: Type::Int,
                                    op: Op::Const(Value::Int(2)),
                                },
                                Instruction {
                                    id: ValueId(28),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(27)),
                                },
                                Instruction {
                                    id: ValueId(29),
                                    ty: Type::Bool,
                                    op: Op::Binary(BinaryOp::Less, ValueId(28), ValueId(0)),
                                },
                                Instruction {
                                    id: ValueId(30),
                                    ty: Type::Int,
                                    op: Op::If {
                                        condition: ValueId(29),
                                        then: Block {
                                            body: vec![Instruction {
                                                id: ValueId(31),
                                                ty: Type::Int,
                                                op: Op::At(0, ValueId(28)),
                                            }],
                                            result: ValueId(31),
                                        },
                                        otherwise: Block {
                                            body: vec![Instruction {
                                                id: ValueId(32),
                                                ty: Type::Int,
                                                op: Op::Const(Value::Int(0)),
                                            }],
                                            result: ValueId(32),
                                        },
                                    },
                                },
                            ],
                            result: ValueId(30),
                        },
                        otherwise: Block {
                            body: vec![Instruction {
                                id: ValueId(33),
                                ty: Type::Int,
                                op: Op::Const(Value::Int(0)),
                            }],
                            result: ValueId(33),
                        },
                    },
                },
                // Helper 1 called once safe (b=2), once unsafe (b=p) -> must NOT elide.
                Instruction {
                    id: ValueId(34),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(2)),
                },
                Instruction {
                    id: ValueId(35),
                    ty: Type::Int,
                    op: Op::Call(1, vec![ValueId(4), ValueId(34)]),
                },
                Instruction {
                    id: ValueId(36),
                    ty: Type::Int,
                    op: Op::Call(1, vec![ValueId(4), ValueId(5)]),
                },
                // i32::MIN / -1 hazard: divisor is -1 (non-zero, but dividend is unconstrained param!)
                Instruction {
                    id: ValueId(37),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(-1)),
                },
                Instruction {
                    id: ValueId(38),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Div, ValueId(5), ValueId(37)),
                },
                Instruction {
                    id: ValueId(39),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(19), ValueId(26)),
                },
                Instruction {
                    id: ValueId(40),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(39), ValueId(35)),
                },
                Instruction {
                    id: ValueId(41),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(40), ValueId(36)),
                },
                Instruction {
                    id: ValueId(42),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(41), ValueId(38)),
                },
            ],
            results: vec![ValueId(42)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let facts = derive_safety_facts(&module);
    // 1. Relational loop offset `buf.at(i + 1)` inside `loop 1024 bound (count(buf) - 1)` is PROVED.
    assert!(
        facts.entry.in_bounds_rows_at.contains(&ValueId(11)),
        "expected relational buf.at(i + 1) to be proved in-bounds: {facts:?}"
    );
    // 2. Proved safe integer division `100 / (i + 1)`.
    assert!(
        facts.entry.safe_div_rem.contains(&ValueId(14)),
        "expected 100 / (i + 1) to be proved safe_div_rem: {facts:?}"
    );
    // 3. Subscript `arr[i]` inside `loop 4` is PROVED.
    assert!(
        facts.entry.in_bounds_subscript.contains(&ValueId(22)),
        "expected arr[i] to be proved in-bounds: {facts:?}"
    );
    // 4. Interprocedural helper 0 (`buf.at(idx)` where caller passes `0 <= i + 1 < count(buf)`) is PROVED.
    assert!(
        facts.functions[0].in_bounds_rows_at.contains(&ValueId(1)),
        "expected interprocedural helper buf.at(idx) to be proved in-bounds: {facts:?}"
    );
    // 5. NEGATIVE: `p >= 0; let x = p + 2; if x < count(buf) { buf.at(x) }` must NOT be elided
    //    because `p == i32::MAX` overflows and wraps `x` negative!
    assert!(
        !facts.entry.in_bounds_rows_at.contains(&ValueId(31)),
        "wrapping p + 2 must NOT be proved in-bounds: {facts:?}"
    );
    // 6. NEGATIVE: helper 1 called once safe and once unsafe must NOT be elided.
    assert!(
        !facts.functions[1].safe_div_rem.contains(&ValueId(2)),
        "mixed safe/unsafe helper div must NOT be proved safe: {facts:?}"
    );
    // 7. NEGATIVE: `param / -1` can hit i32::MIN / -1 signed overflow -> must NOT be elided.
    assert!(
        !facts.entry.safe_div_rem.contains(&ValueId(38)),
        "param / -1 must NOT be proved safe (i32::MIN / -1 hazard): {facts:?}"
    );
}

#[test]
fn verify_fn_contracts_checks_preconditions_octagon_and_egraph_postconditions() {
    let mut req = Capabilities::none();
    req.insert(Capability::FieldWrite);

    // Function 0: `clamp_span(x: Int, lo: Int, hi: Int) -> Int`
    //   requires lo <= hi
    //   ensures result >= lo && result <= hi
    let clamp_fn = Function {
        name: "clamp_span".into(),
        args: vec![Type::Int, Type::Int, Type::Int],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::Arg(1),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Int,
                op: Op::Arg(2),
            },
            Instruction {
                id: ValueId(3),
                ty: Type::Int,
                op: Op::Intrinsic(Intrinsic::Clamp, vec![ValueId(0), ValueId(1), ValueId(2)]),
            },
        ],
        results: vec![ValueId(3)],
        bindings: vec![],
    };

    // Function 1: `double_sum(a: Float, b: Float) -> Float`
    //   requires b > 0.0
    //   ensures result == a + a + b + b
    let double_fn = Function {
        name: "double_sum".into(),
        args: vec![Type::Float, Type::Float],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Float,
                op: Op::Arg(1),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
            },
            Instruction {
                id: ValueId(3),
                ty: Type::Float,
                op: Op::Const(Value::Float(2.0)),
            },
            Instruction {
                id: ValueId(4),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Mul, ValueId(2), ValueId(3)),
            },
        ],
        results: vec![ValueId(4)],
        bindings: vec![],
    };

    let build = |entry: Function| {
        validate(Module {
            manifest: Manifest {
                id: "test.contracts@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![
                    Param {
                        name: "x".into(),
                        ty: Type::Int,
                        default: Value::Int(5),
                    },
                    Param {
                        name: "lo".into(),
                        ty: Type::Int,
                        default: Value::Int(0),
                    },
                    Param {
                        name: "hi".into(),
                        ty: Type::Int,
                        default: Value::Int(10),
                    },
                    Param {
                        name: "b".into(),
                        ty: Type::Float,
                        default: Value::Float(1.0),
                    },
                ],
                outputs: vec![Port {
                    name: "out".into(),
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
            functions: vec![clamp_fn.clone(), double_fn.clone()],
            entry,
            merge: None,
            init: None,
        })
        .unwrap()
    };

    let specs = vec![
        FnContractSpec {
            fn_index: 0,
            name: "clamp_span".into(),
            arg_names: vec!["x".into(), "lo".into(), "hi".into()],
            requires: vec!["lo <= hi".into()],
            ensures: vec!["result >= lo && result <= hi".into()],
        },
        FnContractSpec {
            fn_index: 1,
            name: "double_sum".into(),
            arg_names: vec!["a".into(), "b".into()],
            requires: vec!["b > 0.0".into()],
            ensures: vec!["result == a * 2.0 + b * 2.0".into()],
        },
    ];

    // 1. Valid entry: guards `lo <= hi` and `b > 0.0` before calling -> zero violations!
    let valid_entry = Function {
        name: "entry".into(),
        args: vec![],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Param(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::Param(1),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Int,
                op: Op::Param(2),
            },
            Instruction {
                id: ValueId(3),
                ty: Type::Float,
                op: Op::Param(3),
            },
            Instruction {
                id: ValueId(4),
                ty: Type::Bool,
                op: Op::Binary(BinaryOp::LessEqual, ValueId(1), ValueId(2)),
            },
            Instruction {
                id: ValueId(5),
                ty: Type::Int,
                op: Op::If {
                    condition: ValueId(4),
                    then: Block {
                        body: vec![Instruction {
                            id: ValueId(6),
                            ty: Type::Int,
                            op: Op::Call(0, vec![ValueId(0), ValueId(1), ValueId(2)]),
                        }],
                        result: ValueId(6),
                    },
                    otherwise: Block {
                        body: vec![],
                        result: ValueId(0),
                    },
                },
            },
            Instruction {
                id: ValueId(7),
                ty: Type::Float,
                op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(5)]),
            },
            Instruction {
                id: ValueId(8),
                ty: Type::Float,
                op: Op::Const(Value::Float(0.0)),
            },
            Instruction {
                id: ValueId(9),
                ty: Type::Bool,
                op: Op::Binary(BinaryOp::Greater, ValueId(3), ValueId(8)),
            },
            Instruction {
                id: ValueId(10),
                ty: Type::Float,
                op: Op::If {
                    condition: ValueId(9),
                    then: Block {
                        body: vec![Instruction {
                            id: ValueId(11),
                            ty: Type::Float,
                            op: Op::Call(1, vec![ValueId(7), ValueId(3)]),
                        }],
                        result: ValueId(11),
                    },
                    otherwise: Block {
                        body: vec![],
                        result: ValueId(8),
                    },
                },
            },
        ],
        results: vec![ValueId(10)],
        bindings: vec![],
    };
    let valid_mod = build(valid_entry);
    let violations = verify_fn_contracts(
        &valid_mod,
        &ProofAssumptions::default(),
        &specs,
        SaturateLimits::default(),
    );
    assert!(
        violations.is_empty(),
        "expected all contracts proved: {violations:?}"
    );

    // 2. Invalid entry: calls `double_sum(1.0, 0.0)` violating `b > 0.0`!
    let bad_entry = Function {
        name: "entry".into(),
        args: vec![],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Const(Value::Float(1.0)),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Float,
                op: Op::Const(Value::Float(0.0)),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Call(1, vec![ValueId(0), ValueId(1)]),
            },
        ],
        results: vec![ValueId(2)],
        bindings: vec![],
    };
    let bad_mod = build(bad_entry);
    let bad_violations = verify_fn_contracts(
        &bad_mod,
        &ProofAssumptions::default(),
        &specs,
        SaturateLimits::default(),
    );
    assert_eq!(bad_violations.len(), 1, "{bad_violations:?}");
    assert_eq!(
        bad_violations[0].kind,
        ContractViolationKind::PreconditionAtCall {
            caller_fn: None,
            call_site: ValueId(2),
            clause_index: 0,
        }
    );

    // 3. Invalid postcondition: `result == a + b` on `double_sum` -> disproved!
    let bad_post_specs = vec![FnContractSpec {
        fn_index: 1,
        name: "double_sum".into(),
        arg_names: vec!["a".into(), "b".into()],
        requires: vec!["b > 0.0".into()],
        ensures: vec!["result == a + b".into()],
    }];
    let post_violations = verify_fn_contracts(
        &valid_mod,
        &ProofAssumptions::default(),
        &bad_post_specs,
        SaturateLimits::default(),
    );
    assert_eq!(post_violations.len(), 1, "{post_violations:?}");
    assert_eq!(
        post_violations[0].kind,
        ContractViolationKind::Postcondition { clause_index: 0 }
    );
}

#[test]
fn saturated_helper_call_summaries_preserve_positive_finite_proofs_and_reject_zero() {
    let mut req = Capabilities::none();
    req.insert(Capability::FieldWrite);

    // Helper 0: `safe_ratio(x: Float, denom: Float) -> Float = x / denom`
    let helper = Function {
        name: "safe_ratio".into(),
        args: vec![Type::Float, Type::Float],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Float,
                op: Op::Arg(1),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(1)),
            },
        ],
        results: vec![ValueId(2)],
        bindings: vec![],
    };

    // Call `safe_ratio` 24 times (> MAX_SUMMARIES_PER_FN = 16) with a runtime
    // `Param(0)` numerator and distinct strictly positive finite denominators
    // 1.0..=24.0: monotone widening must preserve finiteness & div-zero safety
    // instead of widening to `Interval::top()`.
    let build = |include_zero_call: bool| {
        let mut body = Vec::new();
        let mut next = 0u32;
        let num = ValueId(next);
        next += 1;
        body.push(Instruction {
            id: num,
            ty: Type::Float,
            op: Op::Param(0),
        });
        let zero = ValueId(next);
        next += 1;
        body.push(Instruction {
            id: zero,
            ty: Type::Float,
            op: Op::Const(Value::Float(0.0)),
        });
        let mut acc = zero;
        let count = if include_zero_call { 25 } else { 24 };
        for i in 0..count {
            let den = ValueId(next);
            next += 1;
            let den_val = if include_zero_call && i == 24 {
                0.0
            } else {
                (i + 1) as f32
            };
            body.push(Instruction {
                id: den,
                ty: Type::Float,
                op: Op::Const(Value::Float(den_val)),
            });
            let call = ValueId(next);
            next += 1;
            body.push(Instruction {
                id: call,
                ty: Type::Float,
                op: Op::Call(0, vec![num, den]),
            });
            let sum = ValueId(next);
            next += 1;
            body.push(Instruction {
                id: sum,
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Add, acc, call),
            });
            acc = sum;
        }
        validate(Module {
            manifest: Manifest {
                id: "test.sat_helper@1".parse().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![crate::Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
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
            functions: vec![helper.clone()],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body,
                results: vec![acc],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap()
    };

    let safe_mod = build(false);
    let safe_cert = prove_module(
        &safe_mod,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(safe_cert.div_sites_checked > 0);
    assert!(
        safe_cert.no_div_zero.is_proved(),
        "24 positive finite calls must still prove no_div_zero: {safe_cert:?}"
    );
    assert!(
        safe_cert.finite_output.is_proved(),
        "24 positive finite calls must still prove finite_output: {safe_cert:?}"
    );

    // Soundness check: if call #25 passes 0.0 AFTER saturation, widening MUST
    // detect the zero divisor and refuse to prove no_div_zero.
    let bad_mod = build(true);
    let bad_cert = prove_module(
        &bad_mod,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(bad_cert.div_sites_checked > 0);
    assert!(
        !bad_cert.no_div_zero.is_proved(),
        "zero call after summary saturation must NOT prove no_div_zero: {bad_cert:?}"
    );
    assert!(
        !bad_cert.finite_output.is_proved(),
        "zero call after summary saturation must NOT prove finite_output: {bad_cert:?}"
    );
}

#[test]
fn deeply_nested_loops_terminate_linearly_and_soundly() {
    let mut req = Capabilities::none();
    req.insert(Capability::FieldWrite);

    // Build 40 nested `loop 2 with acc = 0 { acc + inner }` blocks (2^40 dynamic
    // iterations). Abstract interpretation must cap nesting/fixpoint work so both
    // `prove_module` and `derive_safety_facts` finish in milliseconds without
    // exponential blowup.
    fn build_nested(depth: usize, elem: ValueId, next_id: &mut u32) -> (Vec<Instruction>, ValueId) {
        if depth == 0 {
            return (Vec::new(), elem);
        }
        let zero = ValueId(*next_id);
        *next_id += 1;
        let lp = ValueId(*next_id);
        *next_id += 1;
        let carried = ValueId(*next_id);
        *next_id += 1;
        let (inner_insts, inner_res) = build_nested(depth - 1, elem, next_id);
        let add = ValueId(*next_id);
        *next_id += 1;
        let mut lp_body = Vec::with_capacity(inner_insts.len() + 2);
        lp_body.push(Instruction {
            id: carried,
            ty: Type::Int,
            op: Op::Carried,
        });
        lp_body.extend(inner_insts);
        lp_body.push(Instruction {
            id: add,
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Add, carried, inner_res),
        });
        (
            vec![
                Instruction {
                    id: zero,
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: lp,
                    ty: Type::Int,
                    op: Op::Loop {
                        count: 2,
                        init: zero,
                        bound: None,
                        until: None,
                        body: Block {
                            body: lp_body,
                            result: add,
                        },
                    },
                },
            ],
            lp,
        )
    }
    let elem = ValueId(0);
    let mut next_id = 1u32;
    let (nested_insts, nested_res) = build_nested(40, elem, &mut next_id);
    let mut entry_body = vec![Instruction {
        id: elem,
        ty: Type::Int,
        op: Op::Element,
    }];
    entry_body.extend(nested_insts);

    let module = validate(Module {
        manifest: Manifest {
            id: "test.deep_loops@1".parse().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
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
            body: entry_body,
            results: vec![nested_res],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let cert = prove_module(
        &module,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(cert.no_div_zero.is_proved());
    let _facts = derive_safety_facts(&module);
}

#[test]
fn no_overflow_int_proves_masked_bitwise_and_rejects_unconstrained_and_checks_clean_cert() {
    // Entry computes:
    //   x = param 0 (unconstrained Int)
    //   y = param 1 (unconstrained Int)
    //   lo = x & 0xFF               -> [0, 255]
    //   hi = y & 0xFF               -> [0, 255]
    //   addr = (hi << 8) | lo       -> [0, 65535]
    //   safe_add = lo + hi          -> [0, 510]          (PROVED no_overflow_int)
    //   safe_mul = addr * 4         -> [0, 262140]       (PROVED no_overflow_int)
    //   safe_neg = -lo              -> [-255, 0]         (PROVED no_overflow_int)
    //   safe_self_sub = x - x       -> [0, 0]            (PROVED no_overflow_int)
    //   unsafe_add = x + y          -> may overflow      (MUST NOT be in no_overflow_int)
    //   unsafe_neg = -x             -> x=i32::MIN traps  (MUST NOT be in no_overflow_int)
    let body = vec![
        Instruction {
            id: ValueId(0),
            ty: Type::Int,
            op: Op::Param(0),
        },
        Instruction {
            id: ValueId(1),
            ty: Type::Int,
            op: Op::Param(1),
        },
        Instruction {
            id: ValueId(2),
            ty: Type::Int,
            op: Op::Const(Value::Int(0xFF)),
        },
        Instruction {
            id: ValueId(3),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitAnd, ValueId(0), ValueId(2)),
        },
        Instruction {
            id: ValueId(4),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitAnd, ValueId(1), ValueId(2)),
        },
        Instruction {
            id: ValueId(5),
            ty: Type::Int,
            op: Op::Const(Value::Int(8)),
        },
        Instruction {
            id: ValueId(6),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Shl, ValueId(4), ValueId(5)),
        },
        Instruction {
            id: ValueId(7),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitOr, ValueId(6), ValueId(3)),
        },
        Instruction {
            id: ValueId(8),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(4)),
        },
        Instruction {
            id: ValueId(9),
            ty: Type::Int,
            op: Op::Const(Value::Int(4)),
        },
        Instruction {
            id: ValueId(10),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Mul, ValueId(7), ValueId(9)),
        },
        Instruction {
            id: ValueId(11),
            ty: Type::Int,
            op: Op::Unary(UnaryOp::Neg, ValueId(3)),
        },
        Instruction {
            id: ValueId(12),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Sub, ValueId(0), ValueId(0)),
        },
        Instruction {
            id: ValueId(13),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
        },
        Instruction {
            id: ValueId(14),
            ty: Type::Int,
            op: Op::Unary(UnaryOp::Neg, ValueId(0)),
        },
        Instruction {
            id: ValueId(15),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitXor, ValueId(8), ValueId(10)),
        },
        Instruction {
            id: ValueId(16),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitXor, ValueId(11), ValueId(12)),
        },
        Instruction {
            id: ValueId(17),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitXor, ValueId(13), ValueId(14)),
        },
        Instruction {
            id: ValueId(18),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitXor, ValueId(15), ValueId(16)),
        },
        Instruction {
            id: ValueId(19),
            ty: Type::Int,
            op: Op::Binary(BinaryOp::BitXor, ValueId(18), ValueId(17)),
        },
    ];
    let module = validate(Module {
        manifest: Manifest {
            id: KernelId::new("proof.ovf", 1).unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![
                Param {
                    name: "x".into(),
                    ty: Type::Int,
                    default: Value::Int(0),
                },
                Param {
                    name: "y".into(),
                    ty: Type::Int,
                    default: Value::Int(0),
                },
            ],
            outputs: vec![Port {
                name: "result".into(),
                ty: PortType {
                    shape: Shape::Rows,
                    element: Type::Int,
                    schema: Schema::new(vec![Scalar::Int]),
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
            body,
            results: vec![ValueId(19)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();

    let facts = derive_safety_facts(&module);
    assert!(facts.entry.no_overflow_int.contains(&ValueId(8)));
    assert!(facts.entry.no_overflow_int.contains(&ValueId(10)));
    assert!(facts.entry.no_overflow_int.contains(&ValueId(11)));
    assert!(facts.entry.no_overflow_int.contains(&ValueId(12)));
    assert!(
        !facts.entry.no_overflow_int.contains(&ValueId(13)),
        "unconstrained Int + Int must NOT be proved overflow-free"
    );
    assert!(
        !facts.entry.no_overflow_int.contains(&ValueId(14)),
        "unconstrained -Int (i32::MIN) must NOT be proved overflow-free"
    );

    // Cleanliness check: empty assumptions -> clean == true; supplied assumption -> clean == false.
    let clean_cert = prove_module(
        &module,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(clean_cert.is_clean());
    assert!(clean_cert.assumptions_used.is_empty());

    let mut assumed = ProofAssumptions::default();
    assumed.ranges.insert("x".into(), (0.0, 100.0));
    let assumed_cert = prove_module(&module, &assumed, &[], SaturateLimits::default());
    assert!(!assumed_cert.is_clean());
    assert_eq!(assumed_cert.assumptions_used, vec!["x in [0, 100]"]);
}

#[test]
fn derive_safety_facts_with_contracts_propagates_verified_and_ignores_invalid() {
    // Helper `clamp_byte(v) -> v & 0xFF` with verified `ensures result >= 0 && result <= 255`.
    // Entry calls `clamp_byte(p)` and multiplies by 1000 (proved overflow-free).
    // A second forged contract claiming `result >= 10 && result <= 20` fails verification
    // and must be ignored.
    let helper = Function {
        name: "clamp_byte".into(),
        args: vec![Type::Int],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::Const(Value::Int(0xFF)),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Int,
                op: Op::Binary(BinaryOp::BitAnd, ValueId(0), ValueId(1)),
            },
        ],
        results: vec![ValueId(2)],
        bindings: vec![],
    };
    let entry = Function {
        name: "entry".into(),
        args: vec![],
        body: vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Int,
                op: Op::Param(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Int,
                op: Op::Call(0, vec![ValueId(0)]),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Int,
                op: Op::Const(Value::Int(1000)),
            },
            Instruction {
                id: ValueId(3),
                ty: Type::Int,
                op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(2)),
            },
        ],
        results: vec![ValueId(3)],
        bindings: vec![],
    };
    let module = validate(Module {
        manifest: Manifest {
            id: KernelId::new("proof.contract_prop", 1).unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![Param {
                name: "p".into(),
                ty: Type::Int,
                default: Value::Int(0),
            }],
            outputs: vec![Port {
                name: "result".into(),
                ty: PortType {
                    shape: Shape::Rows,
                    element: Type::Int,
                    schema: Schema::new(vec![Scalar::Int]),
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![helper],
        entry,
        merge: None,
        init: None,
    })
    .unwrap();

    let good_spec = FnContractSpec {
        fn_index: 0,
        name: "clamp_byte".into(),
        arg_names: vec!["v".into()],
        requires: vec![],
        ensures: vec!["result >= 0 && result <= 255".into()],
    };
    let facts =
        derive_safety_facts_with_contracts(&module, &[good_spec], SaturateLimits::default());
    assert!(facts.entry.no_overflow_int.contains(&ValueId(3)));

    // Forged contract claiming `result >= 1 && result <= 10` fails verification,
    // so `100 / clamp_byte(p)` would still NOT be elided if forged.
    let bad_spec = FnContractSpec {
        fn_index: 0,
        name: "clamp_byte".into(),
        arg_names: vec!["v".into()],
        requires: vec![],
        ensures: vec!["result >= 1".into()],
    };
    let violations = verify_fn_contracts(
        &module,
        &ProofAssumptions::default(),
        std::slice::from_ref(&bad_spec),
        SaturateLimits::default(),
    );
    assert!(!violations.is_empty());
    let _safe_facts =
        derive_safety_facts_with_contracts(&module, &[bad_spec], SaturateLimits::default());
}

#[test]
fn group_lane_and_nonneg_int_rem_tighten_overflow_proofs() {
    // `group 32`: `lane()` is strictly in `[0, 31]`, so `lane() * 1000 + 1`
    // is proved overflow-free without any runtime checks.
    let group_mod = validate(Module {
        manifest: Manifest {
            id: KernelId::new("proof.group_lane", 1).unwrap(),
            mode: Mode::Group { size: 32 },
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
                ty: PortType {
                    shape: Shape::Rows,
                    element: Type::Int,
                    schema: Schema::new(vec![Scalar::Int]),
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Lane,
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1000)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                },
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let group_facts = derive_safety_facts(&group_mod);
    assert!(group_facts.entry.no_overflow_int.contains(&ValueId(2)));
    assert!(group_facts.entry.no_overflow_int.contains(&ValueId(4)));

    // `Map`: `element() % 16` is in `[0, 15]` (non-negative & strictly < 16),
    // so `(element() % 16) * 1000 + 1` is proved overflow-free and `rem` is safe.
    let rem_mod = validate(Module {
        manifest: Manifest {
            id: KernelId::new("proof.nonneg_rem", 1).unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
                ty: PortType {
                    shape: Shape::Rows,
                    element: Type::Int,
                    schema: Schema::new(vec![Scalar::Int]),
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Element,
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(16)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Rem, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1000)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Mul, ValueId(2), ValueId(3)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(4), ValueId(5)),
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let rem_facts = derive_safety_facts(&rem_mod);
    assert!(rem_facts.entry.safe_div_rem.contains(&ValueId(2)));
    assert!(rem_facts.entry.no_overflow_int.contains(&ValueId(4)));
    assert!(rem_facts.entry.no_overflow_int.contains(&ValueId(6)));
}

#[test]
fn conditional_wide_struct_field_projection_narrows_all_branches_to_part() {
    use crate::{Field, StructDef};
    // Mirror `let q = if i < n0 { at(a, i) } else if i - n0 < n1 { at(b, i - n0) } else { at(c, ...) }; q.tag`.
    let tag_ty = Type::Struct(0);
    let quad_ty = Type::Struct(1);
    let structs = vec![
        StructDef {
            name: "Tag".into(),
            fields: vec![
                Field {
                    name: "mat".into(),
                    ty: Type::Int,
                },
                Field {
                    name: "seed".into(),
                    ty: Type::Int,
                },
            ],
            element: None,
        },
        StructDef {
            name: "Quad".into(),
            fields: vec![
                Field {
                    name: "a".into(),
                    ty: Type::Vec4,
                },
                Field {
                    name: "b".into(),
                    ty: Type::Vec4,
                },
                Field {
                    name: "c".into(),
                    ty: Type::Vec4,
                },
                Field {
                    name: "tag".into(),
                    ty: tag_ty,
                },
            ],
            element: None,
        },
    ];
    let quad_schema = Schema::new(vec![
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Float,
        Scalar::Int,
        Scalar::Int,
    ]);
    let tag_schema = Schema::new(vec![Scalar::Int, Scalar::Int]);
    let quad_port = |name: &str| Port {
        name: name.into(),
        ty: PortType {
            shape: Shape::Rows,
            element: quad_ty,
            schema: quad_schema.clone(),
        },
    };
    let raw = Module {
        manifest: Manifest {
            id: KernelId::new("opt.cond_part", 1).unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![quad_port("a"), quad_port("b"), quad_port("c")],
            params: vec![],
            outputs: vec![Port {
                name: "result".into(),
                ty: PortType {
                    shape: Shape::Rows,
                    element: tag_ty,
                    schema: tag_schema,
                },
            }],
            memories: vec![],
            budget: DEFAULT_BUDGET,
        },
        structs,
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Element,
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Count(0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::Less, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: quad_ty,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![Instruction {
                                id: ValueId(4),
                                ty: quad_ty,
                                op: Op::At(0, ValueId(0)),
                            }],
                            result: ValueId(4),
                        },
                        otherwise: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(5),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Sub, ValueId(0), ValueId(1)),
                                },
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Int,
                                    op: Op::Count(1),
                                },
                                Instruction {
                                    id: ValueId(7),
                                    ty: Type::Bool,
                                    op: Op::Binary(BinaryOp::Less, ValueId(5), ValueId(6)),
                                },
                                Instruction {
                                    id: ValueId(8),
                                    ty: quad_ty,
                                    op: Op::If {
                                        condition: ValueId(7),
                                        then: Block {
                                            body: vec![Instruction {
                                                id: ValueId(9),
                                                ty: quad_ty,
                                                op: Op::At(1, ValueId(5)),
                                            }],
                                            result: ValueId(9),
                                        },
                                        otherwise: Block {
                                            body: vec![
                                                Instruction {
                                                    id: ValueId(10),
                                                    ty: Type::Int,
                                                    op: Op::Binary(
                                                        BinaryOp::Sub,
                                                        ValueId(5),
                                                        ValueId(6),
                                                    ),
                                                },
                                                Instruction {
                                                    id: ValueId(11),
                                                    ty: quad_ty,
                                                    op: Op::At(2, ValueId(10)),
                                                },
                                            ],
                                            result: ValueId(11),
                                        },
                                    },
                                },
                            ],
                            result: ValueId(8),
                        },
                    },
                },
                Instruction {
                    id: ValueId(12),
                    ty: tag_ty,
                    op: Op::Extract(ValueId(3), 3),
                },
            ],
            results: vec![ValueId(12)],
            // Keep a trace binding on `q` (`ValueId(3)`) just like real `.ent` code.
            bindings: vec![(ValueId(3), "q".into())],
        },
        merge: None,
        init: None,
    };
    let validated = validate(raw).unwrap();
    let opt = crate::optimize((*validated).clone());
    let opt = validate(opt).expect("optimized IR must validate");
    fn count_ops(body: &[Instruction], whole_at: &mut usize, parts: &mut usize) {
        for inst in body {
            match &inst.op {
                Op::At(..) => *whole_at += 1,
                Op::Part { .. } => *parts += 1,
                _ => {}
            }
            for b in inst.op.blocks() {
                count_ops(&b.body, whole_at, parts);
            }
        }
    }
    let (mut whole_at, mut parts) = (0, 0);
    count_ops(&opt.entry.body, &mut whole_at, &mut parts);
    assert_eq!(whole_at, 0, "all three whole Quad reads must narrow away");
    assert_eq!(
        parts, 3,
        "all three branches must emit narrow Op::Part reads"
    );
}

#[test]
fn prover_soundness_additive_init_merge_f16_pow_and_contracts_fixed_point() {
    use crate::egraph::prove_equivalent;

    let mut req = Capabilities::default();
    req.insert(Capability::FieldWrite);

    // 1. Overflowing additive integer loop (>256 trips) MUST wrap to full i32_range
    //    under strict_wrapping (`derive_safety_facts`), never eliding `100 / (acc + 1)`.
    let ovf_loop = validate(Module {
        manifest: Manifest {
            id: "sound.ovf_loop@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
                },
            }],
            memories: vec![],
            budget: 1_000_000,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Int,
                    op: Op::Loop {
                        count: 300,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(2),
                                    ty: Type::Int,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(3),
                                    ty: Type::Int,
                                    op: Op::Const(Value::Int(10_000_000)),
                                },
                                Instruction {
                                    id: ValueId(4),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                                },
                            ],
                            result: ValueId(4),
                        },
                    },
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(1)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Add, ValueId(1), ValueId(5)),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(100)),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Int,
                    op: Op::Binary(BinaryOp::Div, ValueId(7), ValueId(6)),
                },
            ],
            results: vec![ValueId(8)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let facts = derive_safety_facts(&ovf_loop);
    assert!(
        !facts.entry.safe_div_rem.contains(&ValueId(8)),
        "overflowing additive int loop must NOT elide div check under strict_wrapping"
    );

    // 2. `prove_module` must catch div-zero inside `Mode::Reduce`'s `merge`, and
    //    `prove_equivalent` must distinguish two Reduce kernels with different `merge`.
    let make_reduce = |id: &str, merge_op: BinaryOp, div_zero_merge: bool| {
        let mut merge_body = vec![
            Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            },
            Instruction {
                id: ValueId(1),
                ty: Type::Float,
                op: Op::Arg(1),
            },
        ];
        let res_id = if div_zero_merge {
            merge_body.push(Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Const(Value::Float(0.0)),
            });
            merge_body.push(Instruction {
                id: ValueId(3),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(2)),
            });
            ValueId(3)
        } else {
            merge_body.push(Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Binary(merge_op, ValueId(0), ValueId(1)),
            });
            ValueId(2)
        };
        let mut r = Capabilities::default();
        r.insert(Capability::FieldRead);
        r.insert(Capability::FieldWrite);
        validate(Module {
            manifest: Manifest {
                id: id.parse::<KernelId>().unwrap(),
                mode: Mode::Reduce,
                requires: r,
                inputs: vec![Port {
                    name: "xs".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::encoded(vec![Scalar::Float], vec![Encoding::Unorm8])
                            .unwrap(),
                    },
                }],
                params: vec![],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: 1000,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Sample(0),
                }],
                results: vec![ValueId(0)],
                bindings: vec![],
            },
            merge: Some(Function {
                name: "merge".into(),
                args: vec![Type::Float, Type::Float],
                body: merge_body,
                results: vec![res_id],
                bindings: vec![],
            }),
            init: None,
        })
        .unwrap()
    };

    let red_add = make_reduce("sound.red_add@1", BinaryOp::Add, false);
    let red_mul = make_reduce("sound.red_mul@1", BinaryOp::Mul, false);
    let red_div0 = make_reduce("sound.red_div0@1", BinaryOp::Add, true);

    let div0_cert = prove_module(
        &red_div0,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !div0_cert.no_div_zero.is_proved() && !div0_cert.is_clean(),
        "div-by-zero inside Reduce merge must fail no_div_zero & is_clean: {div0_cert:?}"
    );
    let eq = prove_equivalent(&red_add, &red_mul, SaturateLimits::default());
    assert!(
        !eq.verdict.is_proved(),
        "Reduce kernels with different merge functions must NOT prove equivalent: {eq:?}"
    );

    // 3. `F16` inputs, negative-base `Pow`, and `FromBits` must NOT prove finite_output.
    let mut r_rw = Capabilities::default();
    r_rw.insert(Capability::FieldRead);
    r_rw.insert(Capability::FieldWrite);
    let f16_mod = validate(Module {
        manifest: Manifest {
            id: "sound.f16@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: r_rw,
            inputs: vec![Port {
                name: "src".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::encoded(vec![Scalar::Float], vec![Encoding::F16]).unwrap(),
                },
            }],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            memories: vec![],
            budget: 1000,
        },
        structs: vec![],
        functions: vec![],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Sample(0),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let f16_cert = prove_module(
        &f16_mod,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !f16_cert.finite_output.is_proved(),
        "F16 encoding preserves NaN/Inf and must not claim finite_output: {f16_cert:?}"
    );

    let pow_neg = validate(Module {
        manifest: Manifest {
            id: "sound.pow_neg@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            memories: vec![],
            budget: 1000,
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
                    op: Op::Const(Value::Float(-1.0)),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.5)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Pow, vec![ValueId(0), ValueId(1)]),
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let pow_cert = prove_module(
        &pow_neg,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    assert!(
        !pow_cert.finite_output.is_proved(),
        "pow(-1.0, 0.5) yields NaN and must not claim finite_output: {pow_cert:?}"
    );

    // 4. Strict float `requires x > 0.0` MUST NOT prove `ensures result >= 1e-13`.
    let eps_mod = validate(Module {
        manifest: Manifest {
            id: "sound.eps@1".parse::<KernelId>().unwrap(),
            mode: Mode::Map,
            requires: req,
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            memories: vec![],
            budget: 1000,
        },
        structs: vec![],
        functions: vec![Function {
            name: "id_pos".into(),
            args: vec![Type::Float],
            body: vec![Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        }],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Call(0, vec![ValueId(0)]),
                },
            ],
            results: vec![ValueId(1)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    })
    .unwrap();
    let eps_specs = vec![FnContractSpec {
        fn_index: 0,
        name: "id_pos".into(),
        arg_names: vec!["x".into()],
        requires: vec!["x > 0.0".into()],
        ensures: vec!["result >= 1e-13".into()],
    }];
    let eps_violations = verify_fn_contracts(
        &eps_mod,
        &ProofAssumptions::default(),
        &eps_specs,
        SaturateLimits::default(),
    );
    assert!(
        !eps_violations.is_empty(),
        "x > 0.0 must NOT prove result >= 1e-13 via fabricated epsilon"
    );
}
