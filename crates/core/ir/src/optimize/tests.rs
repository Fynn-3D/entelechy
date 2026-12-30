use std::collections::BTreeMap;

use super::tables::{IdDefs, IdMap, IdSet};
use super::*;
use crate::{Capability, Manifest, Mode, Port, PortType, Value};

#[test]
fn typed_cse_rolls_back_sibling_branch_scopes_and_preserves_signed_zero() {
    // Outer computes `x = element()`; `then` and `otherwise` each compute
    // `x + 1.0`, which must stay scoped to each branch (rollback on exit),
    // while `-0.0` and `+0.0` remain distinct constants.
    let module = Module {
        manifest: Manifest {
            id: "test.cse@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    shape: crate::Shape::Rows,
                    schema: crate::schema_of(Type::Vec2, &[]).unwrap(),
                    element: Type::Vec2,
                },
            }],
            memories: vec![],
            budget: crate::DEFAULT_BUDGET,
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
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(-0.0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![Instruction {
                                id: ValueId(6),
                                ty: Type::Float,
                                op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(0)]),
                            }],
                            result: ValueId(6),
                        },
                        otherwise: Block {
                            body: vec![Instruction {
                                id: ValueId(7),
                                ty: Type::Float,
                                op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(0)]),
                            }],
                            result: ValueId(7),
                        },
                    },
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(3)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Vec2,
                    op: Op::Construct(vec![ValueId(8), ValueId(4)]),
                },
            ],
            results: vec![ValueId(9)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    };
    let optimized = optimize(module);
    // Validation enforces SSA scoping: if `otherwise` illegally reused
    // `then`'s CSE entry, validation fails immediately.
    let validated = crate::validate(optimized).expect("optimized IR must validate");
    let neg_zero =
        validated.entry.body.iter().any(
            |i| matches!(i.op, Op::Const(Value::Float(v)) if v == 0.0 && v.is_sign_negative()),
        );
    let pos_zero =
        validated.entry.body.iter().any(
            |i| matches!(i.op, Op::Const(Value::Float(v)) if v == 0.0 && v.is_sign_positive()),
        );
    assert!(
        neg_zero && pos_zero,
        "signed zeros must not be merged by CSE"
    );
}

#[test]
fn renumbered_handles_sparse_u32_max_ids_like_round_apart() {
    // Mirrors `entelechy-session`'s `--round-apart`, which synthesizes
    // temporary instructions counting down from `u32::MAX` before calling
    // `renumbered`. Dense storage must remain O(instruction_count).
    let func = Function {
        name: "compute".into(),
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
                id: ValueId(u32::MAX),
                ty: Type::Float,
                op: Op::Const(Value::Float(1.0)),
            },
            Instruction {
                id: ValueId(u32::MAX - 1),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Div, ValueId(u32::MAX), ValueId(1)),
            },
            Instruction {
                id: ValueId(2),
                ty: Type::Float,
                op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(u32::MAX - 1)),
            },
        ],
        results: vec![ValueId(2)],
        bindings: vec![(ValueId(u32::MAX - 1), "inv".into())],
    };

    let dense = renumbered(func.clone());
    let ids: Vec<u32> = dense.body.iter().map(|i| i.id.0).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        dense.body[3].op,
        Op::Binary(BinaryOp::Div, ValueId(2), ValueId(1))
    );
    assert_eq!(
        dense.body[4].op,
        Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(3))
    );
    assert_eq!(dense.results, vec![ValueId(4)]);
    assert_eq!(dense.bindings, vec![(ValueId(3), "inv".into())]);

    let (dense_from, map) = renumbered_from(func);
    assert_eq!(dense_from, dense);
    assert_eq!(
        map,
        BTreeMap::from([(0, 0), (1, 1), (2, 4), (u32::MAX - 1, 3), (u32::MAX, 2),])
    );
}

#[test]
fn id_tables_keep_dense_bounded_and_handle_u32_max_sentinel() {
    let mut map = IdMap::new(8);
    assert_eq!(map.dense.len(), 8);
    map.insert(0, u32::MAX);
    map.insert(u32::MAX, 42);
    map.insert(u32::MAX - 1, u32::MAX);
    assert_eq!(map.dense.len(), 8);
    assert_eq!(map.get(0), Some(u32::MAX));
    assert_eq!(map.get(1), None);
    assert_eq!(map.get(u32::MAX), Some(42));
    assert_eq!(map.get(u32::MAX - 1), Some(u32::MAX));
    map.insert(0, 7);
    assert_eq!(map.get(0), Some(7));
    let btree = map.into_btree_map();
    assert_eq!(
        btree,
        BTreeMap::from([(0, 7), (u32::MAX - 1, u32::MAX), (u32::MAX, 42)])
    );

    let mut set = IdSet::new(8);
    set.insert(3);
    set.insert(u32::MAX);
    assert_eq!(set.dense.len(), 8);
    assert!(set.contains(3));
    assert!(!set.contains(4));
    assert!(set.contains(u32::MAX));
    assert!(!set.contains(u32::MAX - 1));

    let mut defs = IdDefs::new(8);
    defs.insert(2, (Type::Int, None));
    defs.insert(u32::MAX, (Type::Float, Some(Op::Const(Value::Float(1.0)))));
    assert_eq!(defs.dense.len(), 8);
    assert_eq!(defs.get(2).map(|(ty, _)| *ty), Some(Type::Int));
    assert!(defs.get(1).is_none());
    assert_eq!(defs.get(u32::MAX).map(|(ty, _)| *ty), Some(Type::Float));
}

#[test]
fn loop_scoped_cse_dedups_carried_and_index_and_folds_short_circuits_and_const_vecs() {
    // Outer loop carries `Vec2`; inner `if` short-circuit uses `Carried`
    // and outer CSE'd `false`; a nested loop has its own `Carried` and
    // `Index` which must never alias the outer loop's; constant `Construct`
    // folds into `Op::Const(Vec2)` while preserving `-0.0`.
    let module = Module {
        manifest: Manifest {
            id: "test.loop_cse@1".parse().unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldWrite].into_iter().collect(),
            inputs: vec![],
            params: vec![],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    shape: crate::Shape::Rows,
                    schema: crate::schema_of(Type::Vec2, &[]).unwrap(),
                    element: Type::Vec2,
                },
            }],
            memories: vec![],
            budget: crate::DEFAULT_BUDGET,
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
                    ty: Type::Float,
                    op: Op::Const(Value::Float(-0.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Vec2,
                    op: Op::Construct(vec![ValueId(1), ValueId(2)]),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Bool,
                    op: Op::Const(Value::Bool(false)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Bool,
                    op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(5)),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Vec2,
                    op: Op::Loop {
                        count: 4,
                        bound: Some(ValueId(0)),
                        init: ValueId(3),
                        until: None,
                        body: Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Vec2,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Int,
                                    op: Op::Index,
                                },
                                // Second `Carried` and `Index` in same loop must CSE.
                                Instruction {
                                    id: ValueId(10),
                                    ty: Type::Vec2,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(11),
                                    ty: Type::Int,
                                    op: Op::Index,
                                },
                                // Short-circuit `&&` yielding outer `const false` (`%4`)
                                // with `ToInt` + `Carried` must fold into `BinaryOp::And`.
                                Instruction {
                                    id: ValueId(12),
                                    ty: Type::Bool,
                                    op: Op::If {
                                        condition: ValueId(6),
                                        then: Block {
                                            body: vec![
                                                Instruction {
                                                    id: ValueId(13),
                                                    ty: Type::Float,
                                                    op: Op::Extract(ValueId(10), 0),
                                                },
                                                Instruction {
                                                    id: ValueId(14),
                                                    ty: Type::Int,
                                                    op: Op::Intrinsic(
                                                        Intrinsic::ToInt,
                                                        vec![ValueId(13)],
                                                    ),
                                                },
                                                Instruction {
                                                    id: ValueId(15),
                                                    ty: Type::Bool,
                                                    op: Op::Binary(
                                                        BinaryOp::Equal,
                                                        ValueId(14),
                                                        ValueId(11),
                                                    ),
                                                },
                                            ],
                                            result: ValueId(15),
                                        },
                                        otherwise: Block {
                                            body: vec![],
                                            result: ValueId(4),
                                        },
                                    },
                                },
                                // Identical second short-circuit must CSE with the first.
                                Instruction {
                                    id: ValueId(16),
                                    ty: Type::Bool,
                                    op: Op::If {
                                        condition: ValueId(6),
                                        then: Block {
                                            body: vec![
                                                Instruction {
                                                    id: ValueId(17),
                                                    ty: Type::Float,
                                                    op: Op::Extract(ValueId(8), 0),
                                                },
                                                Instruction {
                                                    id: ValueId(18),
                                                    ty: Type::Int,
                                                    op: Op::Intrinsic(
                                                        Intrinsic::ToInt,
                                                        vec![ValueId(17)],
                                                    ),
                                                },
                                                Instruction {
                                                    id: ValueId(19),
                                                    ty: Type::Bool,
                                                    op: Op::Binary(
                                                        BinaryOp::Equal,
                                                        ValueId(18),
                                                        ValueId(9),
                                                    ),
                                                },
                                            ],
                                            result: ValueId(19),
                                        },
                                        otherwise: Block {
                                            body: vec![],
                                            result: ValueId(4),
                                        },
                                    },
                                },
                                // Nested loop must get distinct `Carried` and `Index`.
                                Instruction {
                                    id: ValueId(20),
                                    ty: Type::Int,
                                    op: Op::Loop {
                                        count: 2,
                                        bound: Some(ValueId(0)),
                                        init: ValueId(9),
                                        until: None,
                                        body: Block {
                                            body: vec![
                                                Instruction {
                                                    id: ValueId(21),
                                                    ty: Type::Int,
                                                    op: Op::Carried,
                                                },
                                                Instruction {
                                                    id: ValueId(22),
                                                    ty: Type::Int,
                                                    op: Op::Index,
                                                },
                                                Instruction {
                                                    id: ValueId(23),
                                                    ty: Type::Int,
                                                    op: Op::Binary(
                                                        BinaryOp::BitXor,
                                                        ValueId(21),
                                                        ValueId(22),
                                                    ),
                                                },
                                            ],
                                            result: ValueId(23),
                                        },
                                    },
                                },
                                Instruction {
                                    id: ValueId(24),
                                    ty: Type::Float,
                                    op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(20)]),
                                },
                                Instruction {
                                    id: ValueId(25),
                                    ty: Type::Bool,
                                    op: Op::Binary(BinaryOp::Or, ValueId(12), ValueId(16)),
                                },
                                Instruction {
                                    id: ValueId(26),
                                    ty: Type::Float,
                                    op: Op::If {
                                        condition: ValueId(25),
                                        then: Block {
                                            body: vec![],
                                            result: ValueId(24),
                                        },
                                        otherwise: Block {
                                            body: vec![],
                                            result: ValueId(2),
                                        },
                                    },
                                },
                                Instruction {
                                    id: ValueId(27),
                                    ty: Type::Float,
                                    op: Op::Extract(ValueId(8), 1),
                                },
                                Instruction {
                                    id: ValueId(28),
                                    ty: Type::Vec2,
                                    op: Op::Construct(vec![ValueId(26), ValueId(27)]),
                                },
                            ],
                            result: ValueId(28),
                        },
                    },
                },
            ],
            results: vec![ValueId(7)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    };
    let optimized = optimize(module);
    let validated = crate::validate(optimized).expect("optimized IR must validate");
    // Constant `vec2(-0.0, 1.0)` must fold with `-0.0` sign preserved.
    assert!(validated.entry.body.iter().any(|i| matches!(
        i.op,
        Op::Const(Value::Vec2([x, y])) if x == 0.0 && x.is_sign_negative() && y == 1.0
    )));
    let outer_body = validated
        .entry
        .body
        .iter()
        .find_map(|i| match &i.op {
            Op::Loop { body, .. } => Some(&body.body),
            _ => None,
        })
        .expect("outer loop present");
    let outer_carried = outer_body
        .iter()
        .filter(|i| matches!(i.op, Op::Carried))
        .count();
    let outer_index = outer_body
        .iter()
        .filter(|i| matches!(i.op, Op::Index))
        .count();
    assert_eq!(outer_carried, 1, "duplicate Carried in same loop must CSE");
    assert_eq!(outer_index, 1, "duplicate Index in same loop must CSE");
    // Both short-circuit `if`s folded into one CSE'd `And`, leaving only the final `if`.
    let if_count = outer_body
        .iter()
        .filter(|i| matches!(i.op, Op::If { .. }))
        .count();
    assert_eq!(
        if_count, 1,
        "short-circuit ifs with outer const false and ToInt must fold and CSE"
    );
    // `can_fail` must accurately distinguish failing vs total integer ops.
    assert!(can_fail(Type::Int, &Op::Unary(UnaryOp::Neg, ValueId(0))));
    assert!(can_fail(
        Type::Int,
        &Op::Intrinsic(Intrinsic::Udiv, vec![ValueId(0), ValueId(1)])
    ));
    assert!(!can_fail(
        Type::Int,
        &Op::Intrinsic(Intrinsic::ToInt, vec![ValueId(0)])
    ));
    assert!(!can_fail(
        Type::Int,
        &Op::Binary(BinaryOp::BitAnd, ValueId(0), ValueId(1))
    ));
}

#[test]
fn reuse_live_loads_replaces_redundant_part_only_when_parent_survives_sweep() {
    let pair_ty = Type::Struct(0);
    let pair_def = StructDef {
        name: "Pair".into(),
        fields: vec![
            crate::Field {
                name: "a".into(),
                ty: Type::Float,
            },
            crate::Field {
                name: "b".into(),
                ty: Type::Float,
            },
        ],
        element: None,
    };
    let structs = vec![pair_def];
    let pair_schema = crate::schema_of(pair_ty, &structs).unwrap();
    let make_module = |keep_whole: bool, is_memory: bool| Module {
        manifest: Manifest {
            id: "test.reuse_loads@1".parse().unwrap(),
            mode: if is_memory { Mode::Scan } else { Mode::Map },
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: if is_memory {
                vec![
                    Port {
                        name: "xs".into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: crate::schema_of(Type::Float, &structs).unwrap(),
                            element: Type::Float,
                        },
                    },
                    Port {
                        name: "pairs".into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: pair_schema.clone(),
                            element: pair_ty,
                        },
                    },
                ]
            } else {
                vec![Port {
                    name: "pairs".into(),
                    ty: PortType {
                        shape: crate::Shape::Rows,
                        schema: pair_schema.clone(),
                        element: pair_ty,
                    },
                }]
            },
            params: vec![],
            outputs: if keep_whole {
                vec![
                    Port {
                        name: "out".into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: pair_schema.clone(),
                            element: pair_ty,
                        },
                    },
                    Port {
                        name: if is_memory { "pairs" } else { "kept" }.into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: pair_schema.clone(),
                            element: pair_ty,
                        },
                    },
                ]
            } else {
                vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        shape: crate::Shape::Rows,
                        schema: crate::schema_of(Type::Float, &structs).unwrap(),
                        element: Type::Float,
                    },
                }]
            },
            memories: if is_memory {
                vec!["pairs".into()]
            } else {
                vec![]
            },
            budget: crate::DEFAULT_BUDGET,
        },
        structs: structs.clone(),
        functions: vec![],
        entry: Function {
            name: "compute".into(),
            args: vec![],
            body: if keep_whole {
                let pair_input = u32::from(is_memory);
                vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Element,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: pair_ty,
                        op: Op::At(pair_input, ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Part {
                            input: pair_input,
                            at: Some(ValueId(0)),
                            path: vec![Step::Field(0)],
                        },
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(1), 1),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: pair_ty,
                        op: Op::Construct(vec![ValueId(4), ValueId(3)]),
                    },
                ]
            } else {
                vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Element,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: pair_ty,
                        op: Op::At(0, ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(1), 0),
                    },
                ]
            },
            results: if keep_whole && !is_memory {
                vec![ValueId(5), ValueId(1)]
            } else if keep_whole {
                vec![ValueId(5)]
            } else {
                vec![ValueId(2)]
            },
            bindings: vec![],
        },
        merge: None,
        init: is_memory.then(|| Function {
            name: "init".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(1),
                    ty: pair_ty,
                    op: Op::Construct(vec![ValueId(0), ValueId(0)]),
                },
            ],
            results: vec![ValueId(1)],
            bindings: vec![],
        }),
    };

    // 1. Live whole load: redundant `Op::Part` collapses to `Op::Extract`.
    let live = crate::validate(optimize(make_module(true, false))).unwrap();
    assert!(
        live.entry
            .body
            .iter()
            .all(|i| !matches!(i.op, Op::Part { .. })),
        "redundant Part must become Extract when whole At survived sweep: {:?}",
        live.entry.body
    );

    // 2. Dead whole load: `narrowed` + `sweep` still drop the whole `Op::At`.
    let narrowed = crate::validate(optimize(make_module(false, false))).unwrap();
    assert!(
        narrowed
            .entry
            .body
            .iter()
            .all(|i| !matches!(i.op, Op::At(..))),
        "dead whole At must stay swept: {:?}",
        narrowed.entry.body
    );
    assert!(
        narrowed
            .entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Part { .. })),
        "narrowed Part must remain when whole At was dead"
    );

    // 3. Memory input: `Op::Part` is never rewritten across mutable memory.
    let mem = crate::validate(optimize(make_module(true, true))).unwrap();
    assert!(
        mem.entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Part { .. })),
        "memory input must not rewrite Part into Extract"
    );
}

#[test]
fn folds_constant_subscript_to_extract_and_cancels_construct() {
    let inst = |id, ty, op| Instruction {
        id: ValueId(id),
        ty,
        op,
    };
    let arr_ty = Type::Struct(0);
    let arr_struct = crate::StructDef {
        name: "[Float; 3]".into(),
        fields: (0..3)
            .map(|i| crate::Field {
                name: i.to_string(),
                ty: Type::Float,
            })
            .collect(),
        element: Some(Type::Float),
    };
    let manifest = crate::Manifest {
        id: crate::KernelId::new("test.const_subscript", 1).unwrap(),
        mode: crate::Mode::Map,
        requires: [crate::Capability::FieldRead, crate::Capability::FieldWrite]
            .into_iter()
            .collect(),
        inputs: vec![crate::Port {
            name: "x".into(),
            ty: crate::PortType {
                element: Type::Float,
                shape: crate::Shape::Rows,
                schema: entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
            },
        }],
        outputs: vec![crate::Port {
            name: "out".into(),
            ty: crate::PortType {
                element: Type::Float,
                shape: crate::Shape::Rows,
                schema: entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Float]),
            },
        }],
        params: vec![],
        memories: vec![],
        budget: crate::DEFAULT_BUDGET,
    };
    let module = crate::Module {
        manifest,
        structs: vec![arr_struct],
        functions: vec![],
        entry: Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Float, Op::Const(Value::Float(10.0))),
                inst(2, Type::Float, Op::Const(Value::Float(20.0))),
                inst(
                    3,
                    arr_ty,
                    Op::Construct(vec![ValueId(0), ValueId(1), ValueId(2)]),
                ),
                // Negative index clamps to 0 -> Sample(0).
                inst(4, Type::Int, Op::Const(Value::Int(-5))),
                inst(5, Type::Float, Op::Subscript(ValueId(3), ValueId(4))),
                // Out-of-bounds positive index clamps to 2 -> 20.0.
                inst(6, Type::Int, Op::Const(Value::Int(99))),
                inst(7, Type::Float, Op::Subscript(ValueId(3), ValueId(6))),
                inst(
                    8,
                    Type::Float,
                    Op::Binary(BinaryOp::Add, ValueId(5), ValueId(7)),
                ),
            ],
            results: vec![ValueId(8)],
            bindings: vec![],
        },
        merge: None,
        init: None,
    };
    let opt = crate::validate(optimize(module)).expect("optimized module validates");
    assert!(
        !opt.entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Subscript(..) | Op::Construct(_))),
        "constant subscripts must fold directly through Construct: {:?}",
        opt.entry.body
    );
    assert!(
        opt.entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Const(Value::Float(v)) if (v - 20.0).abs() < 1e-6)),
        "clamped index 99 must select slot 2 (20.0): {:?}",
        opt.entry.body
    );
}
