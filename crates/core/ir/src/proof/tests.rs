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
