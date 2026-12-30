use entelechy_compiler::{CompileError, compile};
use entelechy_ir::{Capability, Op, Type};
use entelechy_language::Span;

const GRAYSCALE: &str = r#"
kernel image.grayscale@1 {
    requires { field.read; field.write; }
    input source: Image;
    param amount: Float = 1.0;
    output result: Image;
    fn luma(c: Vec4) -> Float {
        return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
    }
    compute {
        let c = sample(source);
        let g = luma(c);
        return mix(c, vec4(g, g, g, c.a), amount);
    }
}
"#;

fn semantic(source: &str) -> (Span, String) {
    match compile(source).unwrap_err() {
        CompileError::Semantic { span, message, .. } => (span, message),
        other => panic!("expected a semantic error, got {other}"),
    }
}

#[test]
fn grayscale_compiles_to_validated_ir() {
    let module = compile(GRAYSCALE).unwrap();
    let manifest = &module.manifest;
    assert_eq!(manifest.id.to_string(), "image.grayscale@1");
    assert!(manifest.requires.contains(Capability::FieldRead));
    assert_eq!(manifest.inputs[0].name, "source");
    assert_eq!(manifest.params[0].name, "amount");
    assert_eq!(manifest.outputs[0].ty, entelechy_ir::PortType::image());
    // The lowering keeps the helper; the optimizer inlines it and drops
    // the uncalled function.
    let lowered = entelechy_compiler::compile_unoptimized(GRAYSCALE).unwrap();
    assert_eq!(lowered.functions.len(), 1);
    assert_eq!(lowered.functions[0].args, vec![Type::Vec4]);
    assert!(module.functions.is_empty());
    assert!(module.entry.body.iter().any(|i| i.op == Op::Sample(0)));
    // The optimizer inlines a short function: the call is in the lowering,
    // the arithmetic in the entry.
    let written = entelechy_compiler::compile_unoptimized(GRAYSCALE).unwrap();
    assert!(
        written
            .entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Call(0, _)))
    );
    assert!(
        !module
            .entry
            .body
            .iter()
            .any(|i| matches!(i.op, Op::Call(..)))
    );
    let text = module.to_string();
    assert!(text.contains("host sample input0"), "{text}");
    assert!(text.contains("mix("), "{text}");
}

#[test]
fn diagnostics_name_the_problem_and_the_position() {
    let (span, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input a: Image; output r: Image; compute { return sample(b); } }",
    );
    assert_eq!(message, "`b` is not an input");
    assert_eq!(span.column, 111);

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { return 1.0; } }",
    );
    assert!(message.contains("needs a Vec4 per element"), "{message}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { return vec4(true, 0.0, 0.0, 1.0); } }",
    );
    assert!(
        message.contains("must be Float, Int or a shorter vector, found Bool"),
        "{message}"
    );

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; fn f(x: Float) -> Float { return coord().x; } compute { return vec4(f(1.0), 0.0, 0.0, 1.0); } }",
    );
    assert!(
        message.contains("only available inside `compute`"),
        "{message}"
    );

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; fn f(x: Float) -> Float { return g(x); } fn g(x: Float) -> Float { return f(x); } compute { return vec4(f(1.0), 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("f -> g -> f"), "{message}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { file.write; } output r: Image; compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    assert_eq!(message, "unknown capability `file.write`");
}

#[test]
fn undeclared_capabilities_are_rejected_before_execution() {
    let source = "kernel t.k@1 { requires { field.write; } input a: Image; output r: Image; compute { return sample(a); } }";
    let (span, message) = semantic(source);
    assert_eq!(message, "`sample` needs `field.read`; add it to `requires`");
    assert_eq!(span.column, 92);
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; } output r: Image; compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("`field.write`"), "{message}");
}

#[test]
fn parameter_defaults_are_constants_of_the_declared_type() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; } param scale: Vec2 = vec2(1.0, -2.0); param n: Int = -3; param f: Float = 2; output r: Image; compute { return vec4(scale.x, float(n), f, 1.0); } }",
    )
    .unwrap();
    assert_eq!(
        module.manifest.params[0].default,
        entelechy_ir::Value::Vec2([1.0, -2.0])
    );
    assert_eq!(
        module.manifest.params[1].default,
        entelechy_ir::Value::Int(-3)
    );
    assert_eq!(
        module.manifest.params[2].default,
        entelechy_ir::Value::Float(2.0)
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } param f: Float = 1.0 + 1.0; output r: Image; compute { return vec4(f, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("expected a literal"), "{message}");
}

/// A float may be written with an exponent: a `Float`, a `Double` with
/// `d`, never a `Long`.
#[test]
fn a_float_is_written_with_an_exponent() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; } param a: Float = 1e30; param b: Float = 2.5e-3; param c: Float = 4E+2; param d: Double = 3e2d; param e: Float = 7.0; output r: Rows<Float>; compute { return a + b + c + float(d) + e; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let defaults: Vec<_> = module
        .manifest
        .params
        .iter()
        .map(|p| p.default.clone())
        .collect();
    assert_eq!(
        defaults,
        [
            entelechy_ir::Value::Float(1e30),
            entelechy_ir::Value::Float(2.5e-3),
            entelechy_ir::Value::Float(400.0),
            entelechy_ir::Value::Double(300.0),
            entelechy_ir::Value::Float(7.0),
        ]
    );
    // A `Long` is a whole number, however written.
    let refused = compile(
        "kernel t.k@1 { requires { field.write; } param a: Long = 1e5l; output r: Rows<Float>; compute { return 1.0; } }",
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("a `Long` is a whole number"), "{refused}");
}

#[test]
fn time_and_vec3_are_typed_and_gated() {
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { return vec4(time(), 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("`time.read`"), "{message}");
    let module = compile(
        "kernel t.k@1 { requires { field.write; time.read; } param tint: Vec3 = vec3(1.0, 0.5, 0.25); output r: Image; compute { let c = tint * time(); return vec4(c.x, c.y, c.z, 1.0); } }",
    )
    .unwrap();
    assert_eq!(
        module.manifest.params[0].default,
        entelechy_ir::Value::Vec3([1.0, 0.5, 0.25])
    );
    assert!(module.to_string().contains("context time"));
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let v = vec3(1.0, 0.0, 0.0); return vec4(v.w, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("no component `.w`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let d = dot(vec3(1.0, 0.0, 0.0), vec2(0.0, 1.0)); return vec4(d, 0.0, 0.0, 1.0); } }",
    );
    assert!(
        message.contains("`dot` cannot be applied to (Vec3, Vec2)"),
        "{message}"
    );
}

#[test]
fn control_flow_is_scoped_and_typed() {
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = if 1.0 { 1.0 } else { 2.0 }; return vec4(a, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("needs a Bool condition"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = if true { 1.0 } else { 2 }; return vec4(a, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("branches give Float and Int"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = if true { let z = 1.0; z } else { 2.0 }; return vec4(z, 0.0, 0.0, 1.0); } }",
    );
    assert_eq!(message, "`z` is not defined");
    // Every unknown-name diagnostic suggests a name one letter out.
    for (source, expected) in [
        (
            "kernel t.k@1 { requires { field.write; } output r: Image; compute { let value = 1.0; return vec4(valeu, 0.0, 0.0, 1.0); } }",
            "`valeu` is not defined; did you mean `value`?",
        ),
        (
            "kernel t.k@1 { requires { field.read; field.write; } input source: Image; output r: Image; compute { return sample(sorce); } }",
            "`sorce` is not an input; did you mean `source`?",
        ),
        (
            "kernel t.k@1 { requires { field.write; } output r: Image; struct Point { x: Float; } compute { let p = Ponit { x: 1.0 }; return vec4(p.x, 0.0, 0.0, 1.0); } }",
            "`Ponit` is not a struct; did you mean `Point`?",
        ),
        (
            "kernel t.k@1 { requires { field.write; } output r: Image; param k: Flaot = 1.0; compute { return vec4(k, 0.0, 0.0, 1.0); } }",
            "unknown type `Flaot`; did you mean `Float`?",
        ),
    ] {
        let (_, message) = semantic(source);
        assert_eq!(message, expected);
    }
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { return vec4(lenght(vec2(1.0, 2.0)), 0.0, 0.0, 1.0); } }",
    );
    assert!(message.ends_with("did you mean `length`?"), "{message}");
    // A name near nothing gets no suggestion.
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { return vec4(nope, 0.0, 0.0, 1.0); } }",
    );
    assert_eq!(message, "`nope` is not defined");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = loop 4 with x = 1.0 { 2 }; return vec4(a, 0.0, 0.0, 1.0); } }",
    );
    assert!(
        message.contains("carries Float but the body gives Int"),
        "{message}"
    );
    // An inner loop reads the outer loop's carried value by name.
    compile(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = loop 4 with x = 1.0 { loop 2 with y = 0.0 { x } }; return vec4(a, 0.0, 0.0, 1.0); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let i = index(); return vec4(float(i), 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("inside a loop"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; compute { let a = loop 4 with x = 1.0 until x { x }; return vec4(a, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("`until` needs a Bool"), "{message}");
    let module = compile(
        "kernel t.k@1 { requires { field.write; } param on: Bool = true; output r: Image; compute { let a = if on && !(1 > 2) { 1.0 } else { 0.0 }; return vec4(a, a, a, 1.0); } }",
    )
    .unwrap();
    assert_eq!(
        module.manifest.params[0].default,
        entelechy_ir::Value::Bool(true)
    );
    let text = module.to_string();
    assert!(text.contains("= if %"), "{text}");
}

#[test]
fn structs_are_checked_by_name_and_field() {
    let prefix = "kernel t.k@1 { requires { field.write; } output r: Image; struct Hit { t: Float; id: Int; }";
    let ok = compile(&format!("{prefix} compute {{ let h = Hit {{ t: 1.0, id: 2 }}; let g = Hit {{ ..h, t: 3.0 }}; return vec4(g.t, float(g.id), 0.0, 1.0); }} }}")).unwrap();
    assert!(
        ok.to_string()
            .contains("struct S0 Hit { t: Float, id: Int }"),
        "{ok}"
    );

    let (_, message) = semantic(&format!(
        "{prefix} compute {{ let h = Hit {{ t: 1.0 }}; return vec4(h.t, 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(message.contains("needs field `id`"), "{message}");
    let (_, message) = semantic(&format!(
        "{prefix} compute {{ let h = Hit {{ t: 1.0, id: 2, z: 3 }}; return vec4(h.t, 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(message.contains("no field `z`"), "{message}");
    let (_, message) = semantic(&format!(
        "{prefix} compute {{ let h = Hit {{ t: element(), id: 2 }}; return vec4(h.t, 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(
        message.contains("`Hit.t` expects Float, found Int"),
        "{message}"
    );
    // A written integer has no width; a float field takes it.
    compile(&format!(
        "{prefix} compute {{ let h = Hit {{ t: 1, id: 2 }}; return vec4(h.t, 0.0, 0.0, 1.0); }} }}"
    ))
    .unwrap();
    let (_, message) = semantic(&format!(
        "{prefix} compute {{ let h = Hit {{ t: 1.0, id: 2 }}; return vec4(h.w, 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(message.contains("`Hit` has no field `w`"), "{message}");
    let (_, message) = semantic(&format!(
        "{prefix} compute {{ let h = Hit {{ ..1.0, t: 1.0 }}; return vec4(h.t, 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(message.contains("`..base` must be a `Hit`"), "{message}");
    let (_, message) = semantic(&format!(
        "{prefix} fn f(h: Hit) -> Float {{ return h.t; }} compute {{ return vec4(f(1.0), 0.0, 0.0, 1.0); }} }}"
    ));
    assert!(
        message.contains("expects Hit here, found Float"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; struct Hit { t: Float; } param h: Hit = vec2(1.0, 2.0); compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("a Hit default must be"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; struct Node { next: Node; } compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    assert!(message.contains("cannot contain itself"), "{message}");
    let error = compile("kernel t.k@1 { requires { field.write; } output r: Image; struct hit { t: Float; } compute { return vec4(0.0, 0.0, 0.0, 1.0); } }").unwrap_err();
    assert!(error.to_string().contains("uppercase"), "{error}");
}

/// A struct may name one declared after it, as functions call in any
/// order; two that contain each other are refused, naming both. The order
/// written stays the order laid out where it already holds.
#[test]
fn a_struct_names_one_declared_after_it() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; } output r: Image; struct Hit { t: Float; at: Spot; } struct Spot { x: Float; y: Float; } compute { let h = Hit { t: 1.0, at: Spot { x: 0.5, y: 0.25 } }; return vec4(h.t, h.at.x, h.at.y, 1.0); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(
        text.contains("struct S0 Spot") && text.contains("struct S1 Hit"),
        "{text}"
    );
    let module = compile(
        "kernel t.k@1 { requires { field.write; } output r: Image; struct Spot { x: Float; y: Float; } struct Hit { t: Float; at: Spot; } compute { let h = Hit { t: 1.0, at: Spot { x: 0.5, y: 0.25 } }; return vec4(h.t, h.at.x, h.at.y, 1.0); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(
        text.contains("struct S0 Spot") && text.contains("struct S1 Hit"),
        "{text}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Image; struct A { b: B; } struct B { a: [A; 2]; } compute { return vec4(0.0, 0.0, 0.0, 1.0); } }",
    );
    assert!(
        message.contains("structs `A` and `B` contain one another"),
        "{message}"
    );
}

#[test]
fn merge_makes_a_reduction_and_is_checked() {
    let module = compile(
        "kernel test.mean@1 { requires { field.read; field.write; } input source: Image; output result: Rows<Vec2>; compute over source { let c = sample(source); return vec2(c.r, 1.0); } merge(a, b) { return a + b; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(module.manifest.mode, entelechy_ir::Mode::Reduce);
    let text = module.to_string();
    assert!(text.contains("mode reduce"), "{text}");
    assert!(text.contains("fn merge(arg0: Vec2, arg1: Vec2)"), "{text}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input source: Image; output result: Image; compute over source { return sample(source); } merge(a, b) { return a + b; } }",
    );
    assert!(message.contains("must be `Rows<T>`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { return 1.0; } merge(a, b) { return a + b; } }",
    );
    assert!(
        message.contains("an input it names after `compute`; declare one"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input source: Image; output result: Rows<Float>; compute over source { return 1.0; } merge(a, b) { return vec2(a, b); } }",
    );
    assert!(message.contains("`merge` must give a Float"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input source: Rows<Float>; output result: Rows<Float>; compute over source { return coord().x; } merge(a, b) { return a + b; } }",
    );
    assert!(message.contains("use `element()`"), "{message}");
}

#[test]
fn scan_carries_a_value_and_is_checked() {
    let module = compile(
        "kernel test.prefix@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; scan over rows with total = 0 { return total + sample(rows); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(module.manifest.mode, entelechy_ir::Mode::Scan);
    let text = module.to_string();
    assert!(text.contains("mode scan"), "{text}");
    assert!(text.contains("fn init()"), "{text}");
    assert!(text.contains("carried"), "{text}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Image; scan over rows with total = 0 { return total; } }",
    );
    assert!(message.contains("produces a `Rows` output"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; scan over rows with total = 0.5 { return total; } }",
    );
    assert!(message.contains("initial value is Float"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; scan over rows with total = 0 { return total; } merge(a, b) { return a + b; } }",
    );
    assert!(message.contains("not both"), "{message}");
    let error = compile(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; compute { return 1; } scan over rows with total = 0 { return total; } }",
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("one of `compute`, `scan`, `scatter`, `prefix`, or `group`"),
        "{error}"
    );
}

/// A function's capabilities are its callers' to hold: a Kernel that
/// never calls it compiles without them, one that calls it (itself or
/// through another function) is refused where it calls, naming the
/// function and the builtin that needs them.
#[test]
fn a_function_needs_its_capabilities_only_where_it_is_called() {
    let document = entelechy_language::parse_document(
        "fn beat(t: Float) -> Float { return t * rate(); }
fn twice(t: Float) -> Float { return beat(t) * 2.0; }
kernel t.plain@1 { requires { field.write; } output result: Rows<Float>; compute { return 2.0; } }
kernel t.held@1 { requires { field.write; time.read; } output result: Rows<Float>; compute { return twice(1.0); } }
kernel t.direct@1 { requires { field.write; } output result: Rows<Float>; compute { return beat(1.0); } }
kernel t.through@1 { requires { field.write; } output result: Rows<Float>; compute { return twice(1.0); } }",
    )
    .unwrap();
    let compiled = |name: &str| {
        let kernel = document
            .kernels
            .iter()
            .find(|k| k.id.as_ref().is_some_and(|id| id.value == name))
            .unwrap();
        entelechy_compiler::compile_kernel(kernel, None)
    };
    compiled("t.plain@1").unwrap_or_else(|e| panic!("{e}"));
    compiled("t.held@1").unwrap_or_else(|e| panic!("{e}"));
    let refused = |name: &str| compiled(name).unwrap_err().to_string();
    assert!(
        refused("t.direct@1").contains("`beat` calls `rate`, which needs `time.read`"),
        "{}",
        refused("t.direct@1")
    );
    assert!(
        refused("t.through@1").contains("`twice` calls `rate`, which needs `time.read`"),
        "{}",
        refused("t.through@1")
    );
}

#[test]
fn rate_is_context_under_time_read() {
    let module = compile(
        "kernel test.hz@1 { requires { field.write; time.read; } output result: Rows<Float>; compute { return rate() + time(); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(module.to_string().contains("context rate"), "{module}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { return rate(); } }",
    );
    assert!(message.contains("needs `time.read`"), "{message}");
}

#[test]
fn queued_is_context_under_time_read() {
    let module = compile(
        "kernel test.ahead@1 { requires { field.write; time.read; } output result: Rows<Int>; compute { return queued() + 1; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(module.to_string().contains("context queued"), "{module}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { return queued(); } }",
    );
    assert!(message.contains("needs `time.read`"), "{message}");
}

#[test]
fn functions_with_field_parameters_are_instantiated_per_port() {
    // The lowering is inspected; the optimizer inlines short functions.
    let module = entelechy_compiler::compile_unoptimized(
        "kernel test.peek@1 { requires { field.read; field.write; } input a: Grid<Float>; input b: Grid<Float>; output result: Grid<Float>;
            fn half(x: Float) -> Float { return x * 0.5; }
            fn peek(f: Grid<Float>, c: Vec2) -> Float { return half(at(f, c)) + at(f, c + vec2(1.0, 0.0)); }
            fn both(f: Grid<Float>, g: Grid<Float>, c: Vec2) -> Float { return peek(f, c) + peek(g, c) + size(g).x; }
            compute { let c = coord(); return peek(a, c) + peek(b, c) + peek(a, c * 2.0) + both(a, b, c); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(
        text.contains("peek<a>") && text.contains("peek<b>") && text.contains("both<a, b>"),
        "{text}"
    );
    assert_eq!(
        module.functions.len(),
        4,
        "half, peek<a>, peek<b>, both<a, b>: {text}"
    );
    assert!(text.contains("host at input1"), "{text}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input a: Grid<Float>; input r: Rows<Float>; output result: Grid<Float>; fn peek(f: Grid<Float>, c: Vec2) -> Float { return at(f, c); } compute { return peek(r, coord()); } }",
    );
    assert!(message.contains("expects Grid<Float> for `f`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input a: Grid<Float>; output result: Grid<Float>; fn peek(f: Grid<Float>, c: Vec2) -> Float { return peek(f, c); } compute { return peek(a, coord()); } }",
    );
    assert!(message.contains("calls itself"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input a: Grid<Float>; output result: Grid<Float>; fn peek(f: Grid<Float>) -> Float { return sample(f); } compute { return peek(a); } }",
    );
    assert!(
        message.contains("only available inside `compute`"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input a: Grid<Float>; output result: Grid<Float>; fn peek(f: Nope, c: Vec2) -> Float { return 1.0; } compute { return peek(a, coord()); } }",
    );
    assert!(message.contains("is not a type"), "{message}");
}

#[test]
fn math_builtins_take_vectors_and_broadcast_floats() {
    let module = compile(
        "kernel test.math@1 { requires { field.write; } output result: Rows<Vec3>; compute {
            let v = vec3(float(element()) - 1.5, 0.25, 2.0);
            let a = clamp(v, 0.0, 1.0) + min(v, 0.5) + max(v, 0.5) + mix(v, v * 2.0, v) + pow(v, 2.0);
            let b = ceil(v) + round(v) + sign(v) + log(abs(v)) + tan(v) + asin(clamp(v, -1.0, 1.0)) + acos(clamp(v, -1.0, 1.0)) + atan(v);
            let n = sign(-3) + abs(-2);
            return a + b + vec3(float(n), 0.0, 0.0);
        } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(module.to_string().contains("round"), "{module}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Vec3>; compute { return clamp(vec3(1.0, 1.0, 1.0), vec2(0.0, 0.0), 1.0); } }",
    );
    assert!(message.contains("cannot be applied"), "{message}");
}

#[test]
fn buttons_and_the_wheel_are_context_under_input_read() {
    let module = compile(
        "kernel test.stir@1 { requires { field.write; input.read; } output result: Rows<Float>; compute { return if button(1) { wheel().y } else { 0.0 }; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(
        text.contains("context button") && text.contains("context wheel"),
        "{text}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { return wheel().x; } }",
    );
    assert!(message.contains("needs `input.read`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; input.read; } output result: Rows<Bool>; compute { return button(1.0); } }",
    );
    assert!(message.contains("Int"), "{message}");
}

#[test]
fn remainder_widening_and_vector_equality_type_check() {
    let module = compile(
        "kernel test.ops@1 { requires { field.write; } output result: Rows<Bool>; compute { let n = element() % 4; let p = vec2(n, 1); return p == vec2(1.0, 1.0) && n % 2 == 0 && fract(2.5 % 1.0) == 0.5; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(text.contains(" % "), "{text}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Bool>; compute { return vec2(1.0, 2.0) == vec3(1.0, 2.0, 3.0); } }",
    );
    assert!(message.contains("cannot apply `==`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Bool>; compute { return vec2(true, 1.0) == vec2(1.0, 1.0); } }",
    );
    assert!(
        message.contains("must be Float, Int or a shorter vector"),
        "{message}"
    );
}

#[test]
fn a_prefix_names_a_rule_that_folds_in_any_order() {
    let module = compile(
        "kernel test.rank@1 { requires { field.read; field.write; } input flags: Rows<Int>; output result: Rows<Int>; prefix over flags with sum { return sample(flags); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        module.manifest.mode,
        entelechy_ir::Mode::Prefix {
            combine: entelechy_ir::Combine::Sum
        }
    );
    let text = module.to_string();
    assert!(text.contains("mode prefix with sum"), "{text}");

    // Each refusal says what to write instead.
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Float>; output result: Rows<Float>; prefix over rows with sum { return sample(rows); } }",
    );
    assert!(message.contains("walk it with `scan`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; prefix over rows with last { return sample(rows); } }",
    );
    assert!(message.contains("write a `compute` block"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Int>; output result: Rows<Int>; prefix over rows with average { return sample(rows); } }",
    );
    assert!(message.contains("`sum`, `min`, or `max`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input cells: Grid<Int>; output result: Grid<Int>; prefix over cells with sum { return sample(cells); } }",
    );
    assert!(message.contains("`Rows<T>` input"), "{message}");
    // A float touched only by `min` or `max` is accepted: they order
    // floats the same everywhere.
    compile(
        "kernel t.k@1 { requires { field.read; field.write; } input rows: Rows<Float>; output result: Rows<Float>; prefix over rows with max { return sample(rows); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn scatter_names_its_target_and_rule_and_is_checked() {
    let module = compile(
        "kernel test.splat@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Vec2; mass: Float; } scatter over drops into canvas with sum { return Splat { cell: sample(drops), mass: 1.0 }; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        module.manifest.mode,
        entelechy_ir::Mode::Scatter {
            base: 1,
            combine: entelechy_ir::Combine::Sum
        }
    );
    let text = module.to_string();
    assert!(
        text.contains("mode scatter into input 1 with sum"),
        "{text}"
    );

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Vec2; mass: Float; } scatter over drops into nowhere with sum { return Splat { cell: sample(drops), mass: 1.0 }; } }",
    );
    assert!(message.contains("not an input"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Vec2; mass: Float; } scatter over drops into canvas with average { return Splat { cell: sample(drops), mass: 1.0 }; } }",
    );
    assert!(
        message.contains("`sum`, `min`, `max`, or `last`"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Image; struct Splat { cell: Vec2; mass: Float; } scatter over drops into canvas with sum { return Splat { cell: sample(drops), mass: 1.0 }; } }",
    );
    assert!(
        message.contains("shaped and laid out like `canvas`"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Int; mass: Float; } scatter over drops into canvas with sum { return Splat { cell: 1, mass: 1.0 }; } }",
    );
    assert!(
        message.contains("an address (Vec2) and a value (Float)"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input flags: Grid<Bool>; output result: Grid<Bool>; struct Splat { cell: Vec2; on: Bool; } scatter over drops into flags with sum { return Splat { cell: sample(drops), on: true }; } }",
    );
    assert!(message.contains("scatter with `last`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input drops: Rows<Vec2>; input canvas: Grid<Float>; output result: Grid<Float>; struct Splat { cell: Vec2; mass: Float; } scatter over drops into canvas with sum { return Splat { cell: sample(drops), mass: 1.0 }; } merge(a, b) { return a + b; } }",
    );
    assert!(message.contains("not both"), "{message}");
}

#[test]
fn window_and_scale_are_context_under_input_read() {
    let module = compile(
        "kernel test.fit@1 { requires { field.write; input.read; } output result: Rows<Vec2>; compute { return window() / scale(); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(text.contains("context window"), "{text}");
    assert!(text.contains("context scale"), "{text}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Vec2>; compute { return window(); } }",
    );
    assert!(message.contains("needs `input.read`"), "{message}");
}

#[test]
fn bit_operators_take_ints_only() {
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { return 1.5 & 2.0; } }",
    );
    assert!(message.contains("cannot apply `&`"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { return 1 << 2.0; } }",
    );
    assert!(message.contains("cannot apply `<<`"), "{message}");
}

#[test]
fn memories_are_ordered_work_written_with_put() {
    let module = compile(
        "kernel test.tally@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; scan over ticks with acc = 0 { let cell = index() % 4; let v = at(ram, cell) + 1; put(ram, cell, v); return acc + v; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(module.manifest.memories, ["ram"]);
    assert_eq!(
        module.manifest.inputs.len(),
        2,
        "a memory is bound like an input"
    );
    assert_eq!(module.manifest.outputs.len(), 2, "and read like an output");
    let text = module.to_string();
    assert!(text.contains("memory ram: Rows<Int>"), "{text}");
    assert!(text.contains("host put input1"), "{text}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; compute { return 1; } }",
    );
    assert!(message.contains("needs ordered work"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; input ram: Rows<Int>; output result: Rows<Int>; scan over ticks with acc = 0 { put(ram, 0, 1); return acc; } }",
    );
    assert!(message.contains("is not one"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; scan over ticks with acc = 0 { put(ram, 0.5, 1); return acc; } }",
    );
    assert!(message.contains("it takes Int"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; scan over ticks with acc = 0 { put(ram, 0, 1.5); return acc; } }",
    );
    assert!(message.contains("whose element is Int"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } memory ram: Rows<Int>; output result: Rows<Int>; scan over ram with acc = 0 { return acc; } }",
    );
    assert!(message.contains("cannot be walked"), "{message}");
}

#[test]
fn a_function_writes_a_memory_for_the_steps_but_init_does_not() {
    let prefix = "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; fn store(m: Rows<Int>, a: Int, v: Int) -> Int { return put(m, a, v); }";
    compile(&format!(
        "{prefix} scan over ticks with acc = 0 {{ store(ram, index(), acc); return acc + 1; }} }}"
    ))
    .unwrap_or_else(|error| panic!("{error}"));
    let message = compile(&format!(
        "{prefix} scan over ticks with acc = store(ram, 0, 1) {{ return acc + 1; }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(message.contains("before the first step"), "{message}");
    let message = compile(
        "kernel t.k@1 { requires { field.read; field.write; } input ticks: Rows<Int>; memory ram: Rows<Int>; output result: Rows<Int>; fn store(m: Rows<Int>, a: Int, v: Int) -> Int { return put(m, a, v); } compute { return store(ram, 0, 1); } }",
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("use `scan`"), "{message}");
}

#[test]
fn a_match_is_checked_for_its_values_types_and_last_arm() {
    let prefix = "kernel t.k@1 { requires { field.write; } output r: Rows<Int>; compute { let i = element();";
    compile(&format!(
        "{prefix} return match i {{ 1 => 10, 2 | 3 => {{ let x = i; x }}, _ => 0 }}; }} }}"
    ))
    .unwrap_or_else(|error| panic!("{error}"));
    let message = compile(&format!(
        "{prefix} return match i {{ 1 => 10, 2 | 1 => 20, _ => 0 }}; }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(message.contains("already has an arm for 1"), "{message}");
    let message = compile(&format!(
        "{prefix} return match i {{ 1 => 10, _ => 0.5 }}; }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(message.contains("must agree"), "{message}");
    let message = compile(&format!(
        "{prefix} return match float(i) {{ 1 => 10, _ => 0 }}; }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(message.contains("takes an Int"), "{message}");
    let message = compile(&format!(
        "{prefix} return match i {{ 1 => 10, 2 => 20 }}; }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(message.contains("`_ => ...`"), "{message}");
}

#[test]
fn a_nested_loop_reads_the_enclosing_loops_carried_value() {
    // The inner loop reads `outer`, carried by the loop around it; a
    // scan's step reads its own carried value inside a loop.
    compile("kernel t.k@1 { requires { field.write; } output r: Rows<Int>; compute { return loop 3 with outer = 1 { loop 2 with inner = outer { inner + outer } }; } }")
        .unwrap_or_else(|error| panic!("{error}"));
    compile("kernel t.s@1 { requires { field.read; field.write; } input rows: Rows<Int>; output r: Rows<Int>; scan over rows with acc = 0 { return loop 2 with k = acc { k + acc + sample(rows) }; } }")
        .unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn arrays_are_typed_built_indexed_and_checked() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; }
            struct Table { rows: [Int; 4]; scale: Float; }
            output r: Rows<Int>;
            fn roll(t: [Int; 4], by: Int) -> [Int; 4] { return [t[by % 4], t[1], t[2], t[3]]; }
            compute {
                let i = element();
                let lut = [3, 1, 4, 1];
                let same = [i; 4];
                let grid = [[1, 2], [3, 4]];
                let t = Table { rows: roll(lut, i), scale: 0.5 };
                return lut[i % 4] + same[2] + grid[i % 2][1] + t.rows[-0] + int(t.scale);
            } }",
    )
    .unwrap();
    let names: Vec<&str> = module.structs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["[Int; 4]", "Table", "[Int; 2]", "[[Int; 2]; 2]"]
    );
    assert_eq!(module.structs[0].element, Some(Type::Int));
    assert_eq!(module.structs[3].element, Some(Type::Struct(2)));
    assert!(module.structs[1].element.is_none());
    let text = module.to_string();
    assert!(text.contains("subscript"), "{text}");
    assert!(text.contains("extract %"), "{text}");

    let head = "kernel t.k@1 { requires { field.write; } output r: Rows<Int>; compute { let i = element(); ";
    let (_, message) = semantic(&format!("{head}let a = [1, 2.0]; return a[0]; }} }}"));
    assert_eq!(
        message,
        "an array's elements are all one type: this one is Float, the first Int"
    );
    let (_, message) = semantic(&format!("{head}let a = [1, 2]; return a[2]; }} }}"));
    assert_eq!(
        message,
        "index 2 is outside [Int; 2], whose indices are 0 to 1"
    );
    let (_, message) = semantic(&format!("{head}let a = [1, 2]; return a[1.5]; }} }}"));
    assert_eq!(message, "an array takes an Int index, found Float");
    let (_, message) = semantic(&format!("{head}let a = [1, 2]; return a.x; }} }}"));
    assert_eq!(
        message,
        "`[Int; 2]` is an array; take an element with `[index]`"
    );
    let (_, message) = semantic(&format!("{head}return i[0]; }} }}"));
    assert_eq!(
        message,
        "`[index]` takes an element of an array, a column of a matrix or a component of a vector, found Int"
    );
    let (_, message) = semantic(&format!("{head}let a = [1; 5000]; return a[0]; }} }}"));
    assert_eq!(message, "an array has 1 to 4096 elements, not 5000");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } param p: [Int; 2] = 0; output r: Rows<Int>; compute { return 0; } }",
    );
    assert_eq!(
        message,
        "a [Int; 2] default must be a literal of that type; `0` is not"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } param p: Float = 1e39; output r: Rows<Float>; compute { return p; } }",
    );
    assert_eq!(
        message,
        "`1e39` is past the largest `Float`; write it as a `Double`, `1e39d`"
    );
    let module = compile(
        "kernel t.k@1 { requires { field.write; } param p: Double = 1e39; output r: Rows<Double>; compute { return p; } }",
    )
    .unwrap();
    assert_eq!(
        module.manifest.params[0].default,
        entelechy_ir::Value::Double(1e39)
    );
}

#[test]
fn two_kinds_of_number_are_refused_with_the_conversion_that_joins_them() {
    let kernel = |body: &str| {
        format!(
            "kernel t.k@1 {{ requires {{ field.write; }} output r: Rows<Float>; compute {{ {body} }} }}"
        )
    };
    for (body, says) in [
        (
            "let x = 1.0; return x + element();",
            "cannot apply `+` to Float and Int; they meet through a conversion: `float(..)` the int, or `int(..)` the float",
        ),
        (
            "return float(1.0d + element());",
            "cannot apply `+` to Double and Int; they meet through a conversion: `double(..)` the int, or `int(..)` the double",
        ),
        (
            "return (vec2(1.0, 2.0) * element()).x;",
            "cannot apply `*` to Vec2 and Int; convert: `float(..)` the int",
        ),
    ] {
        let (_, message) = semantic(&kernel(body));
        assert_eq!(message, says, "{body}");
    }
}

#[test]
fn a_value_converted_to_its_own_kind_is_itself_and_a_written_one_takes_that_width() {
    let kernel = |ty: &str, body: &str| {
        format!(
            "kernel t.k@1 {{ requires {{ field.write; }} output r: Rows<{ty}>; compute {{ {body} }} }}"
        )
    };
    for (ty, body) in [
        ("Int", "return int(element());"),
        ("Int", "return int(1);"),
        ("Float", "return float(1.5);"),
        ("Double", "return double(1.5d);"),
        ("Long", "return long(1l);"),
        ("Float", "return float(vec2(1.0, 2.0)).x;"),
    ] {
        assert!(compile(&kernel(ty, body)).is_ok(), "{ty}: {body}");
    }
    // `float(0.1)` is a Float, which a Double meets only through a conversion.
    let (_, message) = semantic(&kernel("Double", "return float(0.1) + 1.0d;"));
    assert!(
        message.contains("cannot apply `+` to Float and Double"),
        "{message}"
    );
    // A type named in a message takes its article.
    let (_, message) = semantic(&kernel("IVec2", "return 1.5;"));
    assert!(message.contains("needs an IVec2 per element"), "{message}");
}

#[test]
fn calls_nested_past_the_limit_are_refused_not_a_crash() {
    // `f<n>` calls `f<n-1>`, down to `f0`.
    let chain = |n: usize| {
        let mut source = String::from(
            "kernel t.k@1 { requires { field.write; } output r: Rows<Float>;\nfn f0(x: Float) -> Float { return x + 1.0; }\n",
        );
        for i in 1..n {
            source.push_str(&format!(
                "fn f{i}(x: Float) -> Float {{ return f{}(x) * 0.5; }}\n",
                i - 1
            ));
        }
        source.push_str(&format!("compute {{ return f{}(0.0); }} }}", n - 1));
        source
    };
    assert!(compile(&chain(entelechy_language::MAX_NESTING)).is_ok());
    for n in [entelechy_language::MAX_NESTING + 1, 30000] {
        let (_, message) = semantic(&chain(n));
        assert!(
            message.contains("calls nest more than 256 deep"),
            "{n}: {message}"
        );
    }
}

/// A loop counting rounds of the loop limit, `(n + 65535) / 65536`, runs
/// once for any count one loop can take, and is estimated so: a walk in
/// rounds is typical work as the plain walk is, not four times it.
#[test]
fn a_walk_in_rounds_of_the_loop_limit_is_estimated_as_one_round() {
    let kernel = |walk: &str| {
        compile(&format!(
            "kernel t.k@1 {{ requires {{ field.read; field.write; }} input ends: Rows<Int>; output r: Rows<Int>; compute {{ let n = at(ends, element()); return {walk}; }} }}"
        ))
        .unwrap()
        .typical_work()
    };
    let plain = kernel("loop n with u = 0 { u + 1 }");
    let rounds = kernel(
        "loop (n + 65535) / 65536 with t = 0 { t + loop clamp(n - index() * 65536, 0, 65536) with u = 0 { u + 1 } }",
    );
    let nested = kernel("loop n with t = 0 { t + loop n with u = 0 { u + 1 } }");
    assert!(rounds < nested, "{rounds} {nested}");
    assert!(rounds <= plain * 2, "{rounds} {plain}");
}

#[test]
fn a_number_written_past_the_largest_float_that_stays_a_float_is_refused() {
    let kernel = |ty: &str, body: &str| {
        format!(
            "kernel t.k@1 {{ requires {{ field.write; }} output r: Rows<{ty}>; compute {{ {body} }} }}"
        )
    };
    for body in [
        "return 1e39;",
        "return 1e20 * 1e20;",
        "return -1e39;",
        "let x = 1e39; return x;",
        "let v = vec2(1e39, 1.0); return v.x;",
    ] {
        let (_, message) = semantic(&kernel("Float", body));
        assert!(
            message.contains("past the largest `Float`"),
            "{body}: {message}"
        );
    }
    // A Double takes it, and a fold that comes back within a Float is one.
    for (ty, body) in [
        ("Double", "return 1e39;"),
        ("Double", "return 1e20 * 1e20;"),
        ("Float", "return 1e39 * 1e-10;"),
        ("Float", "return float(element()) + 3e38;"),
    ] {
        assert!(compile(&kernel(ty, body)).is_ok(), "{ty}: {body}");
    }
}

#[test]
fn matrices_are_built_from_columns_multiplied_and_checked() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; }
            struct Frame { basis: Mat3; origin: Vec3; }
            output r: Rows<Vec3>;
            fn spin(a: Float) -> Mat2 { return mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a))); }
            compute {
                let i = element();
                let m = mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, 2.0, 0.0), vec3(0.0, 0.0, 3.0));
                let f = Frame { basis: m * transpose(m) + mat3(1.0) * 0.5, origin: vec3(1.0, 2.0, 3.0) };
                let w = inverse(f.basis) * f.origin + f.origin * f.basis;
                let s = spin(0.5) * vec2(1.0, 0.0);
                let d = determinant(mat4(2.0)) + m[i % 3].x + m[2][2] + w[i % 3] + s.y;
                return -m * w * d + (f.basis == m) * w;
            } }",
    );
    let (_, message) = match module {
        Ok(_) => panic!("a Bool times a Vec3 must be refused"),
        Err(CompileError::Semantic { span, message, .. }) => (span, message),
        Err(other) => panic!("{other}"),
    };
    assert_eq!(message, "cannot apply `*` to Bool and Vec3");

    let head = "kernel t.k@1 { requires { field.write; } output r: Rows<Float>; compute { let i = element(); ";
    let ok = compile(&format!(
        "{head}let m = mat2(vec2(1.0, 2.0), vec2(3.0, 4.0)); let n = mat3(1.0); let p = mat4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0), vec4(0.0, 0.0, 0.0, 1.0)); return determinant(m) + determinant(n) + determinant(p) + (transpose(m) * 2.0 - m)[1].y + (2.0 * n)[i % 3][1] + (m * m)[0][0] + float(m != m); }} }}"
    ))
    .unwrap();
    assert_eq!(ok.manifest.outputs[0].element(), Type::Float);
    // A matrix builtin lowers to its formula.
    assert!(!ok.to_string().contains("transpose("), "{ok}");
    assert!(ok.to_string().contains("subscript"), "{ok}");

    let (_, message) = semantic(&format!(
        "{head}let m = mat2(vec3(1.0, 2.0, 3.0), vec2(0.0, 1.0)); return m[0].x; }} }}"
    ));
    assert_eq!(message, "`mat2` takes Vec2 columns, found Vec3");
    let (_, message) = semantic(&format!(
        "{head}let m = mat3(element()); return m[0].x; }} }}"
    ));
    assert_eq!(
        message,
        "`mat3` takes 3 Vec3 columns, or one Float for the diagonal; found Int"
    );
    let (_, message) = semantic(&format!("{head}let m = mat2(1.0); return m[2].x; }} }}"));
    assert_eq!(message, "index 2 is outside Mat2, whose indices are 0 to 1");
    let (_, message) = semantic(&format!("{head}let m = mat2(1.0); return m.x; }} }}"));
    assert_eq!(message, "Mat2 is a matrix; take a column with `[index]`");
    let (_, message) = semantic(&format!(
        "{head}let m = mat2(1.0); return (m * mat3(1.0))[0].x; }} }}"
    ));
    assert_eq!(message, "cannot apply `*` to Mat2 and Mat3");
    let (_, message) = semantic(&format!(
        "{head}let m = mat2(1.0); return (m + 1.0)[0].x; }} }}"
    ));
    assert_eq!(message, "cannot apply `+` to Mat2 and Float");
    let (_, message) = semantic(&format!(
        "{head}let m = mat2(1.0); return (m * vec3(1.0, 0.0, 0.0)).x; }} }}"
    ));
    assert_eq!(message, "cannot apply `*` to Mat2 and Vec3");
    let (_, message) = semantic(&format!("{head}return determinant(vec2(1.0, 0.0)); }} }}"));
    assert_eq!(message, "`determinant` cannot be applied to (Vec2)");
    let (_, message) = semantic(&format!(
        "{head}let v = vec3(1.0, 2.0, 3.0); return v[3]; }} }}"
    ));
    assert_eq!(message, "index 3 is outside Vec3, whose indices are 0 to 2");
}

#[test]
fn integer_vectors_address_fields_without_conversions_in_the_source() {
    // The lowering is inspected; the optimizer inlines short functions.
    let module = entelechy_compiler::compile_unoptimized(
        "kernel t.k@1 { requires { field.read; field.write; }
            struct Site { cell: IVec2; weight: Int; }
            input cells: Grid<Int>;
            output r: Grid<Int>;
            fn walk(c: IVec2, d: IVec2) -> IVec2 { return (c + d) % isize(cells); }
            compute {
                let c = icoord();
                let site = Site { cell: walk(c, ivec2(1, -1)), weight: c.x };
                let far = c + idomain() * 2 - ivec2(3, 4) / 2 + abs(-c) + min(c, 5) + clamp(c, ivec2(0, 0), ivec2(7, 7));
                let f = float(far) * 0.5;
                let back = int(f);
                return at(cells, site.cell) + at(cells, back) + far[c.y % 2] + int(c == back);
            } }",
    )
    .unwrap();
    let text = module.to_string();
    // Every `at` addresses the grid with a Vec2: the integer one converted.
    assert!(text.contains("float("), "{text}");
    assert!(!text.contains("icoord"), "{text}");
    assert_eq!(module.functions[0].args, vec![Type::IVec2, Type::IVec2]);

    // A scatter's integer-vector address converts into a synthesized
    // struct with a float address.
    let scatter = compile(
        "kernel t.s@1 { requires { field.read; field.write; }
            input seeds: Rows<Int>; input canvas: Grid<Int>;
            output r: Grid<Int>;
            struct Drop { at: IVec2; value: Int; }
            scatter over seeds into canvas with sum {
                let i = element();
                return Drop { at: ivec2(i % 8, i / 8), value: 1 };
            } }",
    )
    .unwrap();
    let pair = scatter.entry.body.last().unwrap();
    let Type::Struct(index) = pair.ty else {
        panic!("{scatter}")
    };
    let def = &scatter.structs[index as usize];
    assert_eq!(def.name, "(Vec2, Int)");
    assert_eq!(def.fields[0].ty, Type::Vec2);

    let head = "kernel t.k@1 { requires { field.read; field.write; } input g: Grid<Float>; output r: Rows<Float>; compute { let i = element(); ";
    let (_, message) = semantic(&format!("{head}let c = ivec2(1.5, 2); return 0.0; }} }}"));
    assert_eq!(
        message,
        "`ivec2` components must be Int or a shorter integer vector, found Float; a Float truncates with int()"
    );
    let (_, message) = semantic(&format!(
        "{head}let c = ivec2(1, 2) + vec2(1.0, 2.0); return 0.0; }} }}"
    ));
    assert_eq!(
        message,
        "cannot apply `+` to IVec2 and Vec2; they meet through a conversion: `int(..)` the Vec2, or `float(..)` the IVec2"
    );
    let (_, message) = semantic(&format!(
        "{head}let c = ivec2(1, 2) + ivec3(1, 2, 3); return 0.0; }} }}"
    ));
    assert_eq!(message, "cannot apply `+` to IVec2 and IVec3");
    let (_, message) = semantic(&format!("{head}return at(g, ivec3(1, 2, 3)); }} }}"));
    assert_eq!(
        message,
        "`at` addresses `g`, a Grid, with Vec2 or its integer vector, found IVec3"
    );
    let (_, message) = semantic(&format!("{head}let c = ivec2(1, 2); return c.z; }} }}"));
    assert_eq!(message, "IVec2 has no component `.z`");
    let (_, message) = semantic(&format!("{head}return at_linear(g, ivec2(1, 2)); }} }}"));
    assert_eq!(
        message,
        "`at_linear` addresses `g`, a Grid, with Vec2, found IVec2"
    );
}

#[test]
fn vectors_build_from_vectors_swizzle_and_functions_may_take_a_math_builtins_name() {
    const SHADOWING: &str = "kernel t.k@1 { requires { field.write; }
            output r: Rows<Vec4>;
            fn step(a: Vec2, b: Vec2) -> Vec2 { return a + b * 2.0; }
            fn mix(a: Int) -> Int { return a * 3; }
            compute {
                let i = element();
                let v = vec3(1.0, 2.0, 3.0);
                let p = vec4(v, 1.0);
                let q = vec4(vec2(1.0, 2.0), 3, 4.0);
                let s = vec3(i, vec2(0.5, 0.25));
                let w = p.wzyx + q.xyzw + vec4(s.zz, s.xy) + vec4(p.rgb, p.a);
                let iv = ivec3(ivec2(i, 2), 3).zx;
                let m = step(v.xy, s.yx) + vec2(float(mix(i)), float(iv.y));
                return w + vec4(m, m.yx);
            } }";
    let module = compile(SHADOWING).unwrap();
    let text = module.to_string();
    // The calls name the document's `step` and `mix`, not the builtins;
    // the lowering is inspected, before inlining.
    let written = entelechy_compiler::compile_unoptimized(SHADOWING)
        .unwrap()
        .to_string();
    assert!(written.contains("call fn0("), "{written}");
    assert!(written.contains("call fn1("), "{written}");
    let body = &text[text.find("fn compute()").unwrap_or(0)..];
    assert!(!body.contains("step("), "{body}");
    assert!(!body.contains("mix("), "{body}");

    let head = "kernel t.k@1 { requires { field.write; } output r: Rows<Float>; compute { let i = element(); let v = vec3(1.0, 2.0, 3.0); ";
    let (_, message) = semantic(&format!("{head}return vec4(v, v).x; }} }}"));
    assert_eq!(
        message,
        "`vec4` takes 4 components, found 6 in (Vec3, Vec3)"
    );
    let (_, message) = semantic(&format!("{head}return vec2(v).x; }} }}"));
    assert_eq!(message, "`vec2` takes 2 components, found 3 in (Vec3)");
    let (_, message) = semantic(&format!("{head}return v.xq; }} }}"));
    assert_eq!(
        message,
        "`.xq` is not a component or a swizzle; use x, y, z, w or r, g, b, a, one to four of one alphabet"
    );
    let (_, message) = semantic(&format!("{head}return v.xr; }} }}"));
    assert!(
        message.starts_with("`.xr` is not a component or a swizzle"),
        "{message}"
    );
    let (_, message) = semantic(&format!("{head}return v.xyw.x; }} }}"));
    assert_eq!(message, "Vec3 has no component `.w`");
    // Four integers are an IVec4; four longs are no type.
    compile(&format!(
        "{head}return float(ivec3(1, 2, 3).xyzz.w + ivec4(ivec2(i, 1), 2, 3).w); }} }}"
    ))
    .unwrap_or_else(|e| panic!("{e}"));
    let (_, message) = semantic(&format!("{head}return float(lvec3(1, 2, 3).xyzz.x); }} }}"));
    assert_eq!(
        message,
        "`.xyzz` would be a vector of four Longs, which there is none"
    );
    let (_, message) = semantic(&format!("{head}return ivec2(1.5, v).x; }} }}"));
    assert_eq!(
        message,
        "`ivec2` components must be Int or a shorter integer vector, found Float; a Float truncates with int()"
    );
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.read; field.write; } input g: Rows<Float>; output r: Rows<Float>; fn at(a: Float) -> Float { return a; } compute { return 0.0; } }",
    );
    assert_eq!(
        message,
        "`at` is a builtin of the language; a function cannot take its name (a math builtin's, like `step`, it can, and stands for it here)"
    );
}

/// `pads()` reads how many pads are connected, behind `input.read`; a
/// document's own function named `pads` stands for it, so a source that
/// declared one keeps it.
#[test]
fn pads_is_a_builtin_a_function_may_stand_for() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; input.read; } output r: Rows<Int>; compute { return pads(); } }",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(module.to_string().contains("context pads"), "{module}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output r: Rows<Int>; compute { return pads(); } }",
    );
    assert!(message.contains("input.read"), "{message}");
    let own = compile(
        "kernel t.k@1 { requires { field.write; } output r: Rows<Int>; fn pads() -> Int { return 3; } compute { return pads(); } }",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(!own.to_string().contains("context pads"), "{own}");
}

#[test]
fn a_manifest_says_what_its_ports_hold_by_name() {
    let module = compile(
        "kernel t.k@1 { requires { field.read; field.write; } struct Note { at: Float; pitch: Int; } input song: Rows<Note>; memory desk: Rows<Note>; output result: Rows<Note>; scan over song with n = Note { at: 0.0, pitch: 0 } { let here = at(song, index()); put(desk, index(), here); return here; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let named = module.manifest.named(&module.structs).to_string();
    assert!(named.contains("input song: Rows<Note>"), "{named}");
    assert!(named.contains("output result: Rows<Note>"), "{named}");
    assert!(named.contains("memory desk: Rows<Note>"), "{named}");
    // Without the name table, a manifest prints structurally and says so.
    let bare = module.manifest.to_string();
    assert!(bare.contains("input song: Rows<S0>"), "{bare}");
    // A module prints its manifest with its own names.
    assert!(
        module.to_string().contains("input song: Rows<Note>"),
        "{module}"
    );
}

#[test]
fn no_chain_of_calls_reaches_back_to_a_function() {
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; fn fact(n: Int) -> Int { return if n <= 1 { 1 } else { n * fact(n - 1) }; } compute { return fact(element()); } }",
    );
    assert!(
        message.contains("calls itself") && message.contains("no stack"),
        "{message}"
    );
    // In any order: `a` calls `b`, written below it.
    compile(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; fn a(n: Int) -> Int { return b(n); } fn b(n: Int) -> Int { return n; } compute { return a(element()); } }",
    )
    .expect("a function calls one written below it");
    // A cycle of three, named whole where it closes.
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; fn a(n: Int) -> Int { return b(n); } fn b(n: Int) -> Int { return c(n); } fn c(n: Int) -> Int { return a(n); } compute { return a(element()); } }",
    );
    assert!(
        message.contains("a -> b -> c -> a") && message.contains("no stack"),
        "{message}"
    );
    // Through a template: `twice` calls `step`, which calls `twice`.
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; fn twice<T>(v: T) -> T { return step(v); } fn step(v: Float) -> Float { return twice(v); } compute { return twice(1.0); } }",
    );
    assert!(message.contains("twice -> step -> twice"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { return nowhere(element()); } }",
    );
    assert!(message.contains("is not a builtin"), "{message}");
}

#[test]
fn a_type_parameter_is_bound_by_the_call() {
    // The lowering is inspected; the optimizer inlines short functions.
    let module = entelechy_compiler::compile_unoptimized(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>;
            fn twice<T>(v: T) -> T { return v + v; }
            compute { let i = element(); return twice(float(i)) + twice(vec2(1.0, 2.0)).x + float(twice(i)); } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(
        text.contains("twice<Float>")
            && text.contains("twice<Vec2>")
            && text.contains("twice<Int>"),
        "{text}"
    );
    assert_eq!(module.functions.len(), 3, "one instance a type: {text}");

    // The same types again are the same instance.
    let module = entelechy_compiler::compile_unoptimized(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; fn twice<T>(v: T) -> T { return v + v; } compute { return twice(1.0) + twice(2.0); } }",
    )
    .unwrap();
    assert_eq!(module.functions.len(), 1);

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; fn pick<T>(a: T, b: T) -> T { return a; } compute { return pick(1.0, element()); } }",
    );
    assert!(message.contains("as Int here, but as Float"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; fn make<T>(n: Int) -> T { return n; } compute { return make(1); } }",
    );
    assert!(message.contains("which no argument binds"), "{message}");
    // A body that fails for its types says so, naming the instance.
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; fn twice<T>(v: T) -> T { return v + v; } compute { return float(twice(element() > 2)); } }",
    );
    assert!(
        message.contains("cannot apply `+`") && message.contains("in `twice` with `T` as Bool"),
        "{message}"
    );
}

#[test]
fn a_break_stops_its_own_loop_and_gives_its_value() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>;
            compute { let i = element(); return loop 20 with best = -1 { let c = i + index(); if c % 7 == 0 { break c; } best }; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    // The loop carries the value and whether it stopped; the test reads
    // the second with existing operations.
    let text = module.to_string();
    assert!(text.contains("(Int, stopped)"), "{text}");

    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { let i = element(); if i > 2 { break i; } return i; } }",
    );
    assert!(message.contains("gives a `loop` its value"), "{message}");
    let (_, message) = semantic(
        "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { return loop 4 with a = 0 { if a > 2 { break 1.5; } a + 1 }; } }",
    );
    assert!(
        message.contains("loop carries Int but `break` gives Float"),
        "{message}"
    );
}

#[test]
fn a_map_writes_several_outputs_given_by_name() {
    // Given out of order, through an `if` of records with a guard's
    // `return`: the entry gives one value per output, in declaration order.
    let module = compile(
        "kernel shade.split@1 {
            requires { field.write; }
            output color: Image;
            output depth: Grid<Float>;
            output hit: Grid<Bool>;
            compute {
                let uv = coord() / domain();
                if uv.x < 0.5 {
                    return { depth: uv.x, hit: true, color: vec4(uv, 0.0, 1.0) };
                }
                let r = { color: vec4(0.0, 0.0, 0.0, 1.0), depth: 1.0, hit: false };
                if uv.y < 0.5 { { hit: r.hit, depth: r.depth, color: r.color } } else { r }
            }
        }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let names: Vec<&str> = module
        .manifest
        .outputs
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(names, ["color", "depth", "hit"]);
    assert_eq!(module.entry.results.len(), 3);
}

#[test]
fn several_outputs_are_a_maps_and_are_checked() {
    let reduce = semantic(
        "kernel s.r@1 { requires { field.read; field.write; } input a: Rows<Float>;
            output sum: Rows<Float>; output most: Rows<Float>;
            compute over a { return sample(a); } merge(x, y) { return x + y; } }",
    );
    assert!(
        reduce.1.contains("a reduction folds one element"),
        "{}",
        reduce.1
    );
    assert!(reduce.1.contains("one struct"), "{}", reduce.1);
    let scan = semantic(
        "kernel s.s@1 { requires { field.read; field.write; } input a: Rows<Float>;
            output y: Rows<Float>; output z: Rows<Float>;
            scan over a with acc = 0.0 { return acc + sample(a); } }",
    );
    assert!(scan.1.contains("a scan carries one value"), "{}", scan.1);
    let shapes = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image; output b: Rows<Float>;
            compute { return { a: vec4(1.0, 1.0, 1.0, 1.0), b: 1.0 }; } }",
    );
    assert!(shapes.1.contains("share a shape"), "{}", shapes.1);
    let bare = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image; output b: Grid<Float>;
            compute { return vec4(1.0, 1.0, 1.0, 1.0); } }",
    );
    assert!(bare.1.contains("`{ a: .., b: .. }`"), "{}", bare.1);
    let missing = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image; output b: Grid<Float>;
            compute { return { a: vec4(1.0, 1.0, 1.0, 1.0) }; } }",
    );
    assert!(missing.1.contains("`b` is missing"), "{}", missing.1);
    let twice = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image; output b: Grid<Float>;
            compute { return { a: vec4(1.0, 1.0, 1.0, 1.0), b: 1.0, a: vec4(0.0, 0.0, 0.0, 1.0) }; } }",
    );
    assert!(twice.1.contains("given twice"), "{}", twice.1);
    let unknown = semantic(
        "kernel s.m@1 { requires { field.write; } output color: Image; output b: Grid<Float>;
            compute { return { colr: vec4(1.0, 1.0, 1.0, 1.0), b: 1.0 }; } }",
    );
    assert!(unknown.1.contains("did you mean `color`"), "{}", unknown.1);
    let typed = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image; output b: Grid<Float>;
            compute { return { a: vec4(1.0, 1.0, 1.0, 1.0), b: element() }; } }",
    );
    assert!(typed.1.contains("output `b` needs a Float"), "{}", typed.1);
    let single = semantic(
        "kernel s.m@1 { requires { field.write; } output a: Image;
            compute { return { a: vec4(1.0, 1.0, 1.0, 1.0) }; } }",
    );
    assert!(single.1.contains("one output"), "{}", single.1);
}

#[test]
fn a_port_keeps_its_scalars_as_the_type_says() {
    let module = compile(
        "kernel image.pack@1 {
            requires { field.read; field.write; }
            input source: Image;
            input bytes: Rows<Int as u8>;
            output result: Grid<Vec4 as unorm8>;
            compute { return sample(source) * float(at(bytes, 0)); }
        }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let manifest = &module.manifest;
    assert_eq!(manifest.inputs[1].ty.to_string(), "Rows<Int as u8>");
    assert_eq!(manifest.outputs[0].ty.to_string(), "Grid<Vec4 as unorm8>");
    assert_eq!(manifest.outputs[0].ty.schema.element_bytes(), 4);
    // The Kernel sees a Vec4 and an Int whatever their storage.
    assert_eq!(manifest.outputs[0].element(), Type::Vec4);

    let unknown = semantic(
        "kernel k.a@1 { requires { field.write; } output r: Grid<Float as u9>; compute { return 0.0; } }",
    );
    assert!(
        unknown.1.contains("`u9` is not an encoding"),
        "{}",
        unknown.1
    );
    assert!(unknown.1.contains("unorm8"), "{}", unknown.1);
    let unfit = semantic(
        "kernel k.a@1 { requires { field.write; } output r: Grid<Float as u8>; compute { return 0.0; } }",
    );
    assert!(unfit.1.contains("cannot be kept as `u8`"), "{}", unfit.1);
    let folded = semantic(
        "kernel k.r@1 { requires { field.read; field.write; } input a: Rows<Float>;
            output r: Rows<Float as f16>;
            compute over a { return sample(a); } merge(x, y) { return x + y; } }",
    );
    assert!(
        folded.1.contains("folds into its output in place"),
        "{}",
        folded.1
    );
}

#[test]
fn a_parameter_is_any_value_a_kernel_can_hold() {
    let module = compile(
        "kernel scene.light@1 {
            requires { field.write; }
            struct Light { dir: Vec3; color: Vec3; power: Float; }
            param view: Mat4 = mat4(1.0);
            param turn: Mat2 = mat2(vec2(0.0, 1.0), vec2(-1.0, 0.0));
            param cell: IVec2 = -ivec2(3, 4);
            param sun: Light = Light { color: vec3(1, 1, 1), dir: vec3(0.0, 1.0, 0.0), power: 2 };
            param ramp: [Float; 3] = [0, 0.5, 1];
            param same: [Int; 4] = [7; 4];
            output result: Image;
            compute {
                let p = view * vec4(1.0, 2.0, 3.0, 1.0);
                let t = turn * vec2(1.0, 0.0);
                return vec4(p.x + t.y + float(cell.x + same[2]), sun.color.y * sun.power, ramp[1], 1.0);
            }
        }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let params = &module.manifest.params;
    let names: Vec<String> = params
        .iter()
        .map(|p| entelechy_ir::type_name(p.ty, &module.structs))
        .collect();
    assert_eq!(
        names,
        ["Mat4", "Mat2", "IVec2", "Light", "[Float; 3]", "[Int; 4]"]
    );
    use entelechy_ir::Value;
    let mut identity = [0.0f32; 16];
    for k in 0..4 {
        identity[k * 5] = 1.0;
    }
    assert_eq!(params[0].default, Value::Mat4(Box::new(identity)));
    assert_eq!(params[1].default, Value::Mat2([0.0, 1.0, -1.0, 0.0]));
    assert_eq!(params[2].default, Value::IVec2([-3, -4]));
    // Fields in declaration order, integers widened where floats are.
    assert_eq!(
        params[3].default,
        Value::Record(vec![
            Value::Vec3([0.0, 1.0, 0.0]),
            Value::Vec3([1.0, 1.0, 1.0]),
            Value::Float(2.0),
        ])
    );
    assert_eq!(
        params[4].default,
        Value::Record(vec![
            Value::Float(0.0),
            Value::Float(0.5),
            Value::Float(1.0)
        ])
    );
    assert_eq!(params[5].default, Value::Record(vec![Value::Int(7); 4]));

    let (_, missing) = semantic(
        "kernel k.a@1 { requires { field.write; } struct L { a: Float; b: Float; } param l: L = L { a: 1.0 }; output r: Image; compute { return vec4(l.a); } }",
    );
    assert!(missing.contains("`L` needs field `b`"), "{missing}");
    let (_, short) = semantic(
        "kernel k.a@1 { requires { field.write; } param m: Mat3 = mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)); output r: Image; compute { return vec4(m[0], 1.0); } }",
    );
    assert!(short.contains("is not a literal of numbers"), "{short}");
    let (_, wrong) = semantic(
        "kernel k.a@1 { requires { field.write; } param c: IVec2 = vec2(1.5, 2.0); output r: Image; compute { return vec4(float(c.x)); } }",
    );
    assert!(wrong.contains("an IVec2 default must be"), "{wrong}");
}

/// Every loop is followed by a spend of the iterations whose body ran,
/// every element looks when it finishes, and only a loop able to exceed
/// `LOOK_WORK` alone looks each iteration. Accounting is idempotent.
#[test]
fn work_is_accounted_in_the_ir() {
    fn ops(instructions: &[entelechy_ir::Instruction], out: &mut Vec<String>) {
        for instruction in instructions {
            match &instruction.op {
                Op::Loop { until, body, .. } => {
                    out.push("loop".into());
                    if let Some(until) = until {
                        out.push("until".into());
                        ops(&until.body, out);
                    }
                    ops(&body.body, out);
                    out.push("end".into());
                }
                Op::If {
                    then, otherwise, ..
                } => {
                    ops(&then.body, out);
                    ops(&otherwise.body, out);
                }
                Op::Spend(_) => out.push("spend".into()),
                Op::Look => out.push("look".into()),
                _ => {}
            }
        }
    }
    let shape = |module: &entelechy_ir::Validated| {
        let mut out = Vec::new();
        ops(&module.entry.body, &mut out);
        out.join(" ")
    };
    let kernel = |compute: &str| {
        compile(&format!(
            "kernel t.w@1 {{ requires {{ field.write; }} param n: Int = 3; output result: Rows<Int>; compute {{ {compute} }} }}"
        ))
        .unwrap()
    };

    // A loop bounded where written that can fill a block is counted, and
    // the element looks when it finishes.
    let counted = account_ok(&kernel("return loop 2000 with a = 0 { a + n };"));
    assert_eq!(shape(&counted), "loop end spend look");
    assert!(counted.accounted());

    // A loop counted at run time has no bound but the budget: it looks
    // each iteration, so an element stops within LOOK_WORK of its budget.
    let run_time = account_ok(&kernel("return loop n with a = 0 { a + 1 };"));
    assert_eq!(shape(&run_time), "loop until look end spend look");

    // A nest able to exceed LOOK_WORK looks each outer iteration, before
    // its `until`; an inner loop counted at run time looks each of its own.
    let nested = account_ok(&kernel(
        "return loop 64 with a = 0 until a > n { loop n with b = a { b + 1 } };",
    ));
    assert_eq!(
        shape(&nested),
        "loop until look loop until look end spend end spend look"
    );

    // A smaller nest looks when it finishes.
    let small = account_ok(&kernel(
        "return loop 9 with a = 0 { loop 2000 with b = a { b + n } };",
    ));
    assert_eq!(shape(&small), "loop loop end spend end spend look");

    // Literal-bounded loops within a block: unchanged.
    let literal = kernel("return loop 30 with a = 0 { loop 30 with b = a { b + 1 } };");
    let unchanged = account_ok(&literal);
    assert!(!unchanged.accounted());
    assert_eq!(unchanged.to_string(), literal.to_string());

    // Accounting is idempotent.
    assert_eq!(account_ok(&counted).to_string(), counted.to_string());
}

/// A spend counts the loop right before it: the validator refuses it
/// anywhere else, so a backend may use the loop's own counter.
#[test]
fn a_spend_follows_its_loop() {
    let module = account_ok(
        &compile(
            "kernel t.w@1 { requires { field.write; } param n: Int = 3; output result: Rows<Int>; compute { let x = loop n with a = 0 { a + 1 }; return x * 2; } }",
        )
        .unwrap(),
    )
    .into_module();
    let mut moved = module.clone();
    // Swap the spend with the instruction after it.
    let at = moved
        .entry
        .body
        .iter()
        .position(|instruction| matches!(instruction.op, Op::Spend(_)))
        .unwrap();
    let (a, b) = (moved.entry.body[at].id, moved.entry.body[at + 1].id);
    moved.entry.body.swap(at, at + 1);
    moved.entry.body[at].id = a;
    moved.entry.body[at + 1].id = b;
    let error = entelechy_ir::validate(moved).unwrap_err().to_string();
    assert!(error.contains("not the loop right before it"), "{error}");
    assert!(entelechy_ir::validate(module).is_ok());
}

#[test]
fn emit_belongs_to_a_scatter_whose_rule_ignores_order() {
    let outside = "kernel test.map@1 { requires { field.write; } output result: Rows<Int>;
        struct Put { at: Int; value: Int; }
        compute { let _p = emit(Put { at: 0, value: 1 }); return 1; } }";
    let error = compile(outside).unwrap_err().to_string();
    assert!(error.contains("only `scatter`"), "{error}");
    for rule in ["last", "sum"] {
        let ordered = format!(
            "kernel test.keep@1 {{ requires {{ field.read; field.write; }}
            input values: Rows<Float>; input slots: Rows<Float>; output result: Rows<Float>;
            struct Put {{ at: Int; value: Float; }}
            scatter over values into slots with {rule} {{
                emit(Put {{ at: 0, value: sample(values) }});
                return Put {{ at: -1, value: 0.0 }};
            }} }}"
        );
        let error = compile(&ordered).unwrap_err().to_string();
        assert!(error.contains("same in any order"), "{rule}: {error}");
    }
    let wrong = "kernel test.shape@1 { requires { field.read; field.write; }
        input values: Rows<Int>; input slots: Rows<Int>; output result: Rows<Int>;
        struct Put { at: Int; value: Int; }
        scatter over values into slots with max {
            emit(sample(values));
            return Put { at: -1, value: 0 };
        } }";
    let error = compile(wrong).unwrap_err().to_string();
    assert!(error.contains("two fields"), "{error}");
}

/// A module holds only what its entry reaches, even beside a helper
/// returning a `Long`: a function lowers where it is first called,
/// optimized or not.
#[test]
fn a_helper_the_kernel_never_calls_is_not_in_its_module() {
    let module = compile(
        "kernel t.rank@1 { requires { field.read; field.write; }
         fn keyed(z: Float, t: Int) -> Long { return (long(bits(z)) << 32) | long(t); }
         fn twice(x: Int) -> Int { return x + x; }
         fn quad(x: Int) -> Int { return twice(twice(x)); }
         input counts: Rows<Int>; output result: Rows<Int>;
         prefix over counts with sum { return quad(sample(counts)); } }",
    )
    .unwrap();
    assert!(!module.holds(Type::Long));
    assert!(
        module.functions.len() <= 2,
        "{} functions",
        module.functions.len()
    );
    // What it calls, and what that calls, it keeps.
    let unoptimized = entelechy_compiler::compile_unoptimized(
        "kernel t.rank@1 { requires { field.read; field.write; }
         fn keyed(z: Float, t: Int) -> Long { return (long(bits(z)) << 32) | long(t); }
         input counts: Rows<Int>; output result: Rows<Int>;
         prefix over counts with sum { return sample(counts); } }",
    )
    .unwrap();
    assert!(
        !unoptimized.holds(Type::Long),
        "a helper never called is never lowered"
    );
    assert!(unoptimized.functions.is_empty(), "{unoptimized}");
}

/// `[each ...]` copies multiply when nested: the count is checked before
/// the first copy and as copies add up. A reasonable builder compiles.
#[test]
fn nested_builders_are_refused_before_they_run_away() {
    let kernel = |body: &str| {
        format!(
            "kernel t.each@1 {{ requires {{ field.write; }} output result: Rows<Float>; compute {{ let a = {body}; return a[0]; }} }}"
        )
    };
    let started = std::time::Instant::now();
    let nested = kernel("[each 4096 { [each 4096 { [each 4096 { float(index()) }][0] }][0] }]");
    let error = compile(&nested).unwrap_err().to_string();
    assert!(error.contains("past 262144 values"), "{error}");
    let zero = kernel("[each 0 { 1.0 }]");
    let error = compile(&zero).unwrap_err().to_string();
    assert!(error.contains("positive integer count"), "{error}");
    let over = kernel("[each 5000 { [each 5000 { 1.0 }][0] }]");
    let error = compile(&over).unwrap_err().to_string();
    assert!(error.contains("not 5000"), "{error}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
    assert!(compile(&kernel("[each 64 { [each 64 { float(index()) }][3] }]")).is_ok());
}

fn account_ok(module: &entelechy_ir::Validated) -> entelechy_ir::Validated {
    entelechy_ir::account(module).unwrap_or_else(|error| panic!("{error}"))
}

/// A written division with a remainder is an integer, refused beside a
/// float; an exact one is a written number like any other.
#[test]
fn a_written_division_with_a_remainder_is_no_float() {
    let kernel = |body: &str| {
        format!(
            "kernel t.h@1 {{ requires {{ field.write; }} output result: Rows<Float>; compute {{ {body} }} }}"
        )
    };
    for body in [
        "let x = 3.0; return x * (1 / 2);",
        "return (1 / 2) + 0.5;",
        "let x = 3.0; return x * (7 / 2 * 2);",
        "let v = vec2(1 / 2, 1.0); return v.x;",
        "return pow(3.0, 1 / 2);",
    ] {
        let (_, message) = semantic(&kernel(body));
        assert!(
            message.contains("Int") || message.contains("whole"),
            "{body}: {message}"
        );
    }
    let (_, message) = semantic(&kernel("let x = 3.0; return x * (1 / 2);"));
    assert!(message.contains("write `1.0 / 2`"), "{message}");
    // Exact, or named as the integer it is: taken as written.
    for body in [
        "let x = 3.0; return x * (4 / 2);",
        "return 1.0 / 2;",
        "let h = 7 / 2; return float(h);",
    ] {
        compile(&kernel(body)).unwrap_or_else(|e| panic!("{body}: {e}"));
    }
}

/// Functions call each other in any order, however a Kernel's calls
/// order their lowering: `b`, lowered first for the Kernel, is the one
/// `a` calls.
#[test]
fn functions_call_each_other_in_any_order_whatever_is_lowered_first() {
    compile(
        "kernel t.k@1 { requires { field.write; }
         fn a(x: Float) -> Float { return b(x) * 2.0; }
         fn b(x: Float) -> Float { return x + 1.0; }
         output result: Rows<Float>;
         compute { return b(1.0) + a(1.0); } }",
    )
    .expect("a calls b, written below it");
}

/// A document's functions are checked once, called or not.
#[test]
fn a_documents_functions_are_checked_called_or_not() {
    let document = entelechy_language::parse_document(
        "fn fine(x: Float) -> Float { return x; }
fn broken(x: Float) -> Float { return x * nope; }",
    )
    .unwrap();
    let error = entelechy_compiler::check_functions(&document, (&[], &[], &[])).unwrap_err();
    assert_eq!(error.declaration(), Some("broken"), "{error}");
    assert!(
        error.to_string().contains("`nope` is not defined"),
        "{error}"
    );
    let fine =
        entelechy_language::parse_document("fn fine(x: Float) -> Float { return x * rate(); }")
            .unwrap();
    entelechy_compiler::check_functions(&fine, (&[], &[], &[]))
        .unwrap_or_else(|e| panic!("a capability is its callers': {e}"));
}

/// A template, a function with a Field parameter, is checked once with
/// that parameter bound to a port of its declared type, called or not;
/// one a scan calls may `put` to it.
#[test]
fn a_documents_templates_are_checked_called_or_not() {
    let check = |source: &str| {
        let document = entelechy_language::parse_document(source).unwrap();
        entelechy_compiler::check_functions(&document, (&[], &[], &[]))
    };
    let error = check("fn broken(f: Grid<Float>, c: IVec2) -> Float { return at(f, c) + nope; }")
        .unwrap_err();
    assert_eq!(error.declaration(), Some("broken"), "{error}");
    assert!(
        error.to_string().contains("`nope` is not defined"),
        "{error}"
    );
    let error = check("fn wrong(f: Grid<Vec4>, c: IVec2) -> Vec4 { return vec4(at(f, c), 1.0); }")
        .unwrap_err();
    assert!(error.to_string().contains("found 5"), "{error}");
    check(
        "fn flip(cells: Grid<Int>, c: IVec2) -> Int { let v = at(cells, c); put(cells, c, 1 - v); return v; }
fn twice(cells: Grid<Int>, c: IVec2) -> Int { return flip(cells, c) + flip(cells, c); }",
    )
    .unwrap_or_else(|e| panic!("a template a scan calls writes its memory: {e}"));
}

/// An enum names `Int`s: a type a value, a field, a port's element and a
/// parameter may have, declared once for every Kernel of a document; a
/// `match` naming its variants names every one or ends with `_`.
#[test]
fn an_enum_names_its_variants_and_a_match_names_them_all() {
    let source = "type Mood = enum { Calm, Wary, Angry };
        struct Tag { mood: Mood; }
        kernel t.first@1 { requires { field.write; } param start: Mood = Mood.Angry; output r: Rows<Mood>; compute { return start; } }
        kernel t.second@1 { requires { field.read; field.write; } input moods: Rows<Mood>; output r: Rows<Int>;
            compute { let tag = Tag { mood: sample(moods) }; return match tag.mood { Mood.Calm => 1, Mood.Wary => 2, Mood.Angry => 3 }; } }";
    let document = entelechy_language::parse_document(source).unwrap();
    for kernel in &document.kernels {
        entelechy_compiler::compile_kernel(kernel, None).unwrap_or_else(|error| panic!("{error}"));
    }
    let first = entelechy_compiler::compile_kernel(&document.kernels[0], None).unwrap();
    assert_eq!(
        first.manifest.params[0].default,
        entelechy_ir::Value::Int(2)
    );
    assert_eq!(first.manifest.outputs[0].element(), Type::Int);

    let kernel = |body: &str| {
        format!(
            "kernel t.k@1 {{ requires {{ field.write; }} type Mood = enum {{ Calm, Wary, Angry }}; type Hue = enum {{ Red, Blue }}; output r: Rows<Int>; compute {{ let m = element(); {body} }} }}"
        )
    };
    let refused = |body: &str| compile(&kernel(body)).unwrap_err().to_string();
    let said = refused("return match m { Mood.Calm => 1, Mood.Angry => 3 };");
    assert!(said.contains("leaves out `Mood.Wary`"), "{said}");
    let said = refused("return Mood.Wery;");
    assert!(
        said.contains("no variant `Wery`") && said.contains("Wary"),
        "{said}"
    );
    let said = refused("return match m { Mood.Calm => 1, Hue.Red => 2, _ => 0 };");
    assert!(said.contains("one enum"), "{said}");
    let said = refused("return match m { Mood.Calm | Mood.Calm => 1, _ => 0 };");
    assert!(said.contains("already has an arm for Mood.Calm"), "{said}");
    // Arms naming numbers still end with `_`.
    let said = refused("return match m { 0 => 1, 1 => 2 };");
    assert!(said.contains("`_ => ...`"), "{said}");
    // With `_`, a match may name some variants and numbers beside them.
    compile(&kernel(
        "return match m { Mood.Calm => 1, 7 => 2, _ => 0 };",
    ))
    .unwrap_or_else(|error| panic!("{error}"));
    let said = compile("kernel t.k@1 { requires { field.write; } type Mood = enum { Calm, calm }; output r: Rows<Int>; compute { return 0; } }")
        .unwrap_err()
        .to_string();
    assert!(
        said.contains("must start with an uppercase letter"),
        "{said}"
    );
    let said = compile("kernel t.k@1 { requires { field.write; } type Mood = enum { Calm }; struct Mood { a: Int; } output r: Rows<Int>; compute { return 0; } }")
        .unwrap_err()
        .to_string();
    assert!(said.contains("already an enum"), "{said}");
}

/// A variant is the number written after it, else one past the variant
/// before it, the first 0; two variants are never one number.
#[test]
fn a_variant_is_its_written_number_or_one_past_the_last() {
    let module = compile(
        "kernel t.k@1 { requires { field.write; } type Mode = enum { Idle, Walk, Attack = 10, Guard }; type Level = enum { Low = -1, Mid, High };
            param a: Mode = Mode.Walk; param b: Mode = Mode.Guard; param c: Level = Level.Mid; param d: Level = Level.Low;
            output r: Rows<Int>; compute { return match element() { Mode.Idle => a, Mode.Walk => b, Mode.Attack | Mode.Guard => c + d }; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let defaults: Vec<_> = module
        .manifest
        .params
        .iter()
        .map(|p| p.default.clone())
        .collect();
    assert_eq!(
        defaults,
        [1, 11, 0, -1].map(entelechy_ir::Value::Int).to_vec()
    );
    let said = compile(
        "kernel t.k@1 { requires { field.write; } type Mode = enum { A = 1, B = 0, C }; output r: Rows<Int>; compute { return 0; } }",
    )
    .unwrap_err()
    .to_string();
    assert!(said.contains("`C` is 1, as `A` is"), "{said}");
    let said = compile(
        "kernel t.k@1 { requires { field.write; } type Mode = enum { A, B, A = 5 }; output r: Rows<Int>; compute { return 0; } }",
    )
    .unwrap_err()
    .to_string();
    assert!(said.contains("`A` is named twice"), "{said}");
}

#[test]
fn a_type_past_the_value_bounds_is_refused() {
    let head = "kernel t.k@1 { requires { field.write; } output r: Rows<Int>; compute {";
    let (_, message) = semantic(&format!(
        "{head} let a = [[element(); 4096]; 17]; return a[1][2]; }} }}"
    ));
    assert!(message.contains("is too large"), "{message}");
    let chain: String = (1..=entelechy_ir::MAX_TYPE_DEPTH)
        .map(|k| format!("struct S{k} {{ a: S{}; }}\n", k - 1))
        .collect();
    let (_, message) = semantic(&format!(
        "kernel t.k@1 {{ requires {{ field.write; }} output r: Rows<Int>; struct S0 {{ a: Int; }}\n{chain} compute {{ return 0; }} }}"
    ));
    assert!(message.contains("nests at most"), "{message}");
    let deep = entelechy_language::MAX_NESTING + 1;
    let ty = format!("{}Int{}", "[".repeat(deep), "; 1]".repeat(deep));
    let refused = compile(&format!(
        "kernel t.k@1 {{ requires {{ field.write; }} param p: {ty} = 0; output r: Rows<Int>; compute {{ return 0; }} }}"
    ));
    assert!(
        refused
            .as_ref()
            .is_err_and(|error| error.to_string().contains("more than")),
        "{refused:?}"
    );
}

/// A fault in a declaration names it, whatever part holds it: a
/// struct's field, a type's shape, a function's signature or body.
#[test]
fn a_fault_names_the_declaration_that_holds_it() {
    for (source, value, declaration) in [
        ("struct Pair { a: Nope; }", "1", "Pair"),
        ("type Cells = Rows<Nope>;", "1", "Cells"),
        (
            "type Mode = enum { On }; type Mode = enum { Off };",
            "Mode.On",
            "Mode",
        ),
        ("fn twice(x: Nope) -> Int { return 2; }", "1", "twice"),
        (
            "fn twice(x: Int) -> Int { return nope; }",
            "twice(1)",
            "twice",
        ),
    ] {
        let error = compile(&format!(
            "kernel t.k@1 {{ requires {{ field.write; }} {source} output result: Rows<Int>; compute {{ return {value}; }} }}"
        ))
        .expect_err(source);
        assert_eq!(error.declaration(), Some(declaration), "{source}: {error}");
    }
    let error = compile(
        "kernel t.k@1 { requires { field.write; } input a: Rows<Nope>; output result: Rows<Int>; compute { return 1; } }",
    )
    .unwrap_err();
    assert_eq!(error.declaration(), None, "{error}");
}

/// A function of a builtin's name stands for it; a call that fits the
/// builtin and not the function says the function hides the builtin.
#[test]
fn a_call_to_a_function_hiding_a_builtin_says_so() {
    let error = compile(
        "kernel t.k@1 { requires { field.write; } fn dot(a: Int) -> Int { return a; } output result: Rows<Float>; compute { return dot(vec2(1.0, 0.0), vec2(1.0, 0.0)); } }",
    )
    .unwrap_err();
    let said = error.to_string();
    assert!(
        said.contains("`dot` takes 1 argument(s), found 2"),
        "{said}"
    );
    assert!(said.contains("hides the builtin `dot`"), "{said}");
    // A function no builtin is named for says nothing of one.
    let error = compile(
        "kernel t.k@1 { requires { field.write; } fn twice(a: Int) -> Int { return a * 2; } output result: Rows<Int>; compute { return twice(1, 2); } }",
    )
    .unwrap_err();
    assert!(!error.to_string().contains("hides"), "{error}");
}

/// A group's exchanges are reached by every lane alike: one under a
/// branch or a loop that turns on what a lane holds alone is refused
/// where it is written, as is one in a function, and `lane` and
/// `exchange` outside a group.
#[test]
fn a_group_refuses_exchanges_its_lanes_may_not_all_reach() {
    let group = |body: &str| {
        format!(
            "kernel t.g@1 {{ requires {{ field.read; field.write; }} input rows: Rows<Int>; param n: Int = 2; output result: Rows<Int>;
            fn give(v: Int) -> Int {{ return exchange(v, 0); }}
            group 8 {{ {body} }} }}"
        )
    };
    let varying = [
        "return if lane() < 4 { exchange(1, 0) } else { 2 };",
        "let i = element() % 3; return loop i with s = 0 { s + exchange(s, 1) };",
        "return loop 4 with s = 0 until sample(rows) > s { exchange(s, 1) };",
        "let h = exchange(lane(), 1); return match h { 0 => exchange(1, 0), _ => 2 };",
    ];
    for body in varying {
        let source = group(body).replace("fn give(v: Int) -> Int { return exchange(v, 0); }", "");
        let (_, message) = semantic(&source);
        assert!(
            message.contains("by every lane of a group alike"),
            "{body}: {message}"
        );
    }
    // What the whole group holds may steer one.
    let uniform =
        group("return if n > 1 { loop n with s = element() { s + exchange(s, 1) } } else { 0 };")
            .replace("fn give(v: Int) -> Int { return exchange(v, 0); }", "");
    compile(&uniform).unwrap_or_else(|error| panic!("{error}"));
    let (_, message) = semantic(&group("return give(element());"));
    assert!(message.contains("never in a function"), "{message}");
    let map = "kernel t.m@1 { requires { field.write; } output result: Rows<Int>; compute { return lane(); } }";
    let (_, message) = semantic(map);
    assert!(message.contains("only a `group` Kernel"), "{message}");
    // What crosses an exchange is held as the array of the lanes: one past
    // what a value may hold is refused where the group is written.
    let (_, message) = semantic(
        "kernel t.g@1 { requires { field.write; } output result: Rows<Vec4>;
            group 256 { let many = [vec4(float(element()), 0.0, 0.0, 1.0); 100];
                let other = exchange(many, lane() + 1); return other[3]; } }",
    );
    assert!(message.contains("does not fit"), "{message}");
    compile(
        "kernel t.g@1 { requires { field.write; } output result: Rows<Vec4>;
            group 16 { let many = [vec4(float(element()), 0.0, 0.0, 1.0); 100];
                let other = exchange(many, lane() + 1); return other[3]; } }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    for size in ["0", "257", "1.5"] {
        let source = format!(
            "kernel t.g@1 {{ requires {{ field.write; }} output result: Rows<Int>; group {size} {{ return lane(); }} }}"
        );
        assert!(compile(&source).is_err(), "group {size}");
    }
}

#[test]
fn nested_partial_early_returns_and_breaks_lower_cleanly() {
    // Deeply nested partial early returns in `fn`, generic `fn`, arrays,
    // structs, and `Double` written literals (`1e39`, `1`, `2`).
    let module = compile(
        "kernel t.nested@1 {
            requires { field.write; }
            struct Pair { a: Float; b: Int; }
            output result: Rows<Double>;
            fn pick<T>(cond: Bool, inner: Bool, x: T, y: T) -> T {
                if cond {
                    if inner {
                        return x;
                    }
                }
                return y;
            }
            fn arr_exit(i: Int) -> [Float; 16] {
                if i > 0 {
                    if i == 3 {
                        return [1.0; 16];
                    }
                }
                return [2.0; 16];
            }
            fn classify(i: Int) -> Double {
                if i > 0 {
                    let k = i * 2;
                    if k == 4 {
                        return 1e39;
                    }
                    if k > 10 {
                        if i == 7 {
                            return 7;
                        }
                    }
                } else if i < -2 {
                    return -2;
                }
                let arr = arr_exit(i);
                let p = pick(i > 1, i == 2, Pair { a: arr[0], b: 1 }, Pair { a: 0.5, b: 0 });
                let local = if i >= 0 {
                    if i > 2 {
                        if i == 3 { return 3; }
                    }
                    4.0d
                } else {
                    5.0d
                };
                return local + double(p.a) + double(p.b);
            }
            compute {
                let i = element();
                if i > 0 {
                    if i == 1 {
                        return 1;
                    }
                }
                return classify(i);
            }
        }",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let text = module.to_string();
    assert!(text.contains("exited"), "{text}");

    // Linear O(N) IR size: adding sequential nested partial guards before a
    // heavy tail must not duplicate the tail.
    let single = compile(
        "kernel t.one@1 { requires { field.write; } output result: Rows<Int>;
            compute {
                let i = element();
                if i > 0 { if i == 1 { return 1; } }
                let t = i + 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8;
                return t * t;
            } }",
    )
    .unwrap();
    let many = compile(
        "kernel t.many@1 { requires { field.write; } output result: Rows<Int>;
            compute {
                let i = element();
                if i > 0 { if i == 1 { return 1; } }
                if i > 1 { if i == 2 { return 2; } }
                if i > 2 { if i == 3 { return 3; } }
                if i > 3 { if i == 4 { return 4; } }
                if i > 4 { if i == 5 { return 5; } }
                if i > 5 { if i == 6 { return 6; } }
                let t = i + 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8;
                return t * t;
            } }",
    )
    .unwrap();
    let single_size = entelechy_ir::flattened_instructions(&single);
    let many_size = entelechy_ir::flattened_instructions(&many);
    assert!(
        many_size < single_size * 5,
        "IR grew non-linearly: single={single_size}, many={many_size}"
    );

    // Multi-output record, scan + put, scatter + emit (integer address),
    // merge, and loop with nested break + return all compile cleanly.
    for source in [
        "kernel t.multi@1 { requires { field.write; } output color: Image; output depth: Grid<Float>;
            compute {
                let uv = coord() / domain();
                if uv.x < 0.5 {
                    if uv.y < 0.5 { return { color: vec4(1.0, 0.0, 0.0, 1.0), depth: 0.1 }; }
                }
                return { color: vec4(0.0, 0.0, 1.0, 1.0), depth: 1.0 };
            } }",
        "kernel t.scan@1 { requires { field.read; field.write; } input xs: Rows<Int>; memory m: Rows<Int>; output result: Rows<Int>;
            scan over xs with acc = 0 {
                let x = sample(xs);
                if x > 0 {
                    put(m, 0, x);
                    if x == 5 { return acc + 10; }
                    put(m, 1, x);
                }
                return acc + x;
            } }",
        "kernel t.scatter@1 { requires { field.read; field.write; } input pts: Rows<IVec2>; input base: Grid<Float>; output result: Grid<Float>;
            struct Splat { cell: IVec2; heat: Float; }
            scatter over pts into base with max {
                let p = sample(pts);
                if p.x >= 0 {
                    if p.y == 0 {
                        emit(Splat { cell: p, heat: 2.0 });
                        return Splat { cell: p, heat: 5.0 };
                    }
                    emit(Splat { cell: p, heat: 1.0 });
                }
                return Splat { cell: ivec2(-1, -1), heat: 0.0 };
            } }",
        "kernel t.reduce@1 { requires { field.read; field.write; } input xs: Rows<Int>; output result: Rows<Int>;
            compute over xs { return sample(xs); }
            merge(a, b) {
                if a > 0 { if b > 0 { return a + b; } }
                return max(a, b);
            } }",
        "kernel t.loop_break@1 { requires { field.write; } output result: Rows<Int>;
            compute {
                let i = element();
                return loop 8 with acc = 0 {
                    if acc > 1 {
                        if index() == 3 { break acc * 10; }
                        if index() == 4 { return acc + 100; }
                    }
                    acc + i + 1
                };
            } }",
    ] {
        compile(source).unwrap_or_else(|error| panic!("{source}\n{error}"));
    }

    // Type mismatches and invalid `break` inside nested partial exits are
    // diagnosed with the offending path's span and context.
    let (_, message) = semantic(
        "kernel t.e1@1 { requires { field.write; } output result: Rows<Int>;
            fn bad(a: Bool, b: Bool) -> Int { if a { if b { return 1.5; } } return 2; }
            compute { return bad(true, true); } }",
    );
    assert!(
        message.contains("function `bad` returns Int but this path gives Float"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.e2@1 { requires { field.write; } output result: Rows<Int>;
            compute { let i = element(); if i > 0 { if i == 1 { return 1.5; } } return 2; } }",
    );
    assert!(
        message.contains("output `result` needs an Int per element, but this path gives Float"),
        "{message}"
    );
    let (_, message) = semantic(
        "kernel t.e3@1 { requires { field.write; } output result: Rows<Int>;
            compute { let i = element(); if i > 0 { if i == 1 { break 1; } } return 2; } }",
    );
    assert!(message.contains("gives a `loop` its value"), "{message}");
    let (_, message) = semantic(
        "kernel t.e4@1 { requires { field.write; } output result: Rows<Int>;
            compute { return loop 4 with a = 0 { if a > 0 { if index() == 2 { break 1.5; } } a + 1 }; } }",
    );
    assert!(
        message.contains("loop carries Int but `break` gives Float"),
        "{message}"
    );
    // Group uniformity is still enforced across lane-varying nested partial exits.
    let (_, message) = semantic(
        "kernel t.e5@1 { requires { field.write; } output result: Rows<Int>;
            group 8 {
                if lane() > 0 { if lane() == 2 { return 1; } }
                return exchange(lane(), 0);
            } }",
    );
    assert!(
        message.contains("by every lane of a group alike"),
        "{message}"
    );
}

#[test]
fn ssa_var_assignment_tuples_and_multi_carry_loops_compile_and_diagnose() {
    // 1. Local `var`, reassignment, compound ops, nested path/vector/array assignment,
    //    control-flow SSA threading (`if`/`else if`/`else`, `match`, `Guard`, `loop`, `break;`).
    let module = compile(
        r#"
        kernel test.ssa_all@1 {
            requires { field.write; }
            struct Cam { pos: Vec2; zoom: Float; }
            struct State { cam: Cam; score: Int; }
            param seed: Int = 3;
            output out: Rows<Int>;
            fn step_pair(x: Int, y: Float) -> (Int, Float) {
                var a: Int = x;
                var b: Float = y;
                if a > 0 {
                    a += 2;
                    b *= 1.5;
                } else if a == 0 {
                    a = 1;
                } else {
                    a -= 1;
                    b /= 2.0;
                }
                match a {
                    1 => { a += 10; },
                    2 | 3 => { a += 20; },
                    _ => { a += 30; },
                }
                return (a, b);
            }
            compute {
                let (p0, p1) = step_pair(seed, 2.0);
                var (u, v) = (p0, int(p1));
                u += v;
                // Partial-exit Guard with mutated `var`:
                if u > 1000 {
                    return -1;
                } else {
                    u += 5;
                }
                // Nested struct field, vector lane/swizzle, literal + dynamic array write:
                var st = State { cam: Cam { pos: vec2(1.0, 2.0), zoom: 1.0 }, score: u };
                st.cam.zoom = 2.5;
                st.cam.pos.x += 3.0;
                st.cam.pos.xy = vec2(4.0, 5.0);
                let st2 = State { ..st, cam.zoom: 3.0, cam.pos.y: 9.0 };
                var arr = [1, 2, 3, 4, 5, 6];
                arr[0] = 10;
                var dyn_idx = 2;
                arr[dyn_idx] += 20;
                // Statement `loop` with nested `loop`, `until`, and `break;` inside `Guard`:
                var total = 0;
                var k = 0;
                loop 10 until k >= 6 {
                    if k == 4 {
                        total += 100;
                        break;
                    } else {
                        total += arr[k];
                    }
                    loop 2 {
                        total += 1;
                    }
                    k += 1;
                }
                // Multi-carry expression `loop` + nested tuple projection `t.0.1`:
                let res = loop 5 with (acc = 0, step = 1) {
                    return (acc + step, step + 1);
                };
                let nested: ((Int, Float), Int) = ((res.0, st2.cam.zoom), res.1);
                let z = int(nested.0.1);
                // `var` remains unreserved as an identifier in `let var = ...`:
                let var = total + st2.score + nested.0.0 + z;
                return var;
            }
        }
        "#,
    )
    .expect("all Step 4 SSA/tuple/multi-loop forms compile and validate");
    assert_eq!(module.manifest.outputs.len(), 1);

    // 2. Tuple parameter defaults and `Rows<(Int, Float)>` ports.
    compile(
        r#"
        kernel test.tuple_port@1 {
            requires { field.read; field.write; }
            input pairs: Rows<(Int, Float)>;
            param bias: (Int, Float) = (1, 0.5);
            output out: Rows<(Int, Float)>;
            compute {
                let (a, b) = sample(pairs);
                return (a + bias.0, b + bias.1);
            }
        }
        "#,
    )
    .expect("tuple ports and defaults compile");

    // 3. Negative diagnostics:
    // Assigning to immutable `let`:
    let (_, msg) = semantic(
        "kernel t.imm@1 { requires { field.write; } output out: Rows<Int>;
            compute { let x = 1; x = 2; return x; } }",
    );
    assert!(
        msg.contains("cannot assign to immutable binding `x`"),
        "{msg}"
    );

    // Assigning to function parameter:
    let (_, msg) = semantic(
        "kernel t.arg@1 { requires { field.write; } output out: Rows<Int>;
            fn f(a: Int) -> Int { a = 2; return a; }
            compute { return f(1); } }",
    );
    assert!(
        msg.contains("cannot assign to function parameter `a`"),
        "{msg}"
    );

    // Assigning to outer `var` inside a pure expression `if`:
    let (_, msg) = semantic(
        "kernel t.expr_mut@1 { requires { field.write; } output out: Rows<Int>;
            compute { var x = 1; let y = if true { x = 2; return x; } else { return x; }; return y; } }",
    );
    assert!(msg.contains("cannot assign to outer `var` `x`"), "{msg}");

    // Bare `break;` in a value-carrying `loop with`:
    let (_, msg) = semantic(
        "kernel t.bare_break@1 { requires { field.write; } output out: Rows<Int>;
            compute { return loop 4 with a = 0 { if a == 2 { break; } return a + 1; }; } }",
    );
    assert!(msg.contains("needs `break value;`"), "{msg}");

    // Value `break x;` in a statement `loop`:
    let (_, msg) = semantic(
        "kernel t.val_break@1 { requires { field.write; } output out: Rows<Int>;
            compute { var a = 0; loop 4 { if a == 2 { break 1; } a += 1; } return a; } }",
    );
    assert!(msg.contains("takes `break;` with no value"), "{msg}");

    // Nested struct update without `..base`:
    let (_, msg) = semantic(
        "kernel t.nobase@1 { requires { field.write; }
            struct A { x: Int; } struct B { a: A; }
            output out: Rows<Int>;
            compute { let b = B { a.x: 1 }; return b.a.x; } }",
    );
    assert!(msg.contains("needs `..base`"), "{msg}");
}

#[test]
fn payloaded_enums_and_exhaustive_match_destructuring_compile_and_diagnose() {
    // 1. Unit, tuple, and struct variants; exact-type slot packing; `Rows<Hit>` port;
    //    `param` default; struct <-> enum mutual composition; expression `match`,
    //    statement `match` mutating `var`, `Guard` partial-exit `match`, and `StmtLoop` `match`.
    let module = compile(
        r#"
        kernel test.adt_all@1 {
            requires { field.read; field.write; }
            struct Material { albedo: Vec3; rough: Float; }
            type Hit = enum {
                Miss,
                Circle(Float),
                Line(Float),
                Box(Vec2, Float),
                Node { id: Int; dist: Float; mat: Material; },
            };
            struct RayPacket { hit: Hit; bounces: Int; }
            input hits: Rows<Hit>;
            param fallback: Hit = Hit.Circle(2.0);
            output out: Rows<Hit>;
            fn eval_hit(h: Hit) -> Float {
                return match h {
                    Hit.Miss => 0.0,
                    Hit.Circle(r) => r * 2.0,
                    Hit.Line(d) => d + 1.0,
                    Hit.Box(sz, r) => sz.x + sz.y + r,
                    Hit.Node { id, dist: d, mat } => float(id) + d + mat.rough,
                };
            }
            compute {
                let h = sample(hits);
                let pkt = RayPacket { hit: h, bounces: 1 };
                var score = eval_hit(pkt.hit) + eval_hit(fallback);
                // Statement `match` mutating `var`:
                match h {
                    Hit.Miss => { score += 1.0; },
                    Hit.Circle(r) => { score += r; },
                    Hit.Node { id } => { score += float(id); },
                    _ => { score += 0.5; },
                }
                // Partial-exit `Guard` `match` with payload destructuring:
                match h {
                    Hit.Circle(r) => {
                        if r < 0.0 {
                            return Hit.Miss;
                        }
                        score += r;
                    },
                    _ => {},
                }
                // Statement `loop` with `match` + `break;`:
                var cur = h;
                loop 3 {
                    match cur {
                        Hit.Miss => { break; },
                        Hit.Circle(r) => { cur = Hit.Line(r + 1.0); },
                        Hit.Line(d) => { cur = Hit.Box(vec2(d, score), d); },
                        Hit.Box(sz, r) => {
                            cur = Hit.Node {
                                id: int(sz.x),
                                dist: r,
                                mat: Material { albedo: vec3(1.0, 0.5, 0.25), rough: 0.2 },
                            };
                        },
                        Hit.Node { dist } => {
                            score += dist;
                            break;
                        },
                    }
                }
                return cur;
            }
        }
        "#,
    )
    .expect("payloaded enum ADT compiles and validates");
    // Exact-type slot packing: Circle(Float), Line(Float), Box(_, Float), Node { dist: Float }
    // all share ONE Float slot: {$tag: Int, $p0: Float, $p1: Vec2, $p2: Int, $p3: Material} = 5 fields!
    let hit_def = module
        .structs
        .iter()
        .find(|s| s.name == "Hit")
        .expect("Hit struct emitted");
    assert_eq!(
        hit_def.fields.len(),
        5,
        "exact-type slot packing should reuse Float slot across Circle/Line/Box/Node: {:?}",
        hit_def.fields
    );

    // 2. Unit-only enums keep exact Type::Int representation (100% backwards compatible).
    let unit_mod = compile(
        r#"
        kernel test.unit_enum_compat@1 {
            requires { field.write; }
            type Mode = enum { Idle, Walk = 10 };
            output out: Rows<Mode>;
            compute {
                let m = Mode.Walk;
                return match m {
                    Mode.Idle => 0,
                    Mode.Walk => 10,
                };
            }
        }
        "#,
    )
    .expect("unit enum stays Type::Int");
    assert_eq!(
        unit_mod.manifest.outputs[0].element(),
        entelechy_ir::Type::Int
    );

    // 3. Negative diagnostics:
    // Missing variant in exhaustive match:
    let (_, msg) = semantic(
        "kernel t.miss@1 { requires { field.write; }
            type Opt = enum { None, Some(Float) };
            output out: Rows<Float>;
            compute { let o = Opt.None; return match o { Opt.Some(x) => x }; } }",
    );
    assert!(msg.contains("leaves out `Opt.None`"), "{msg}");

    // Direct recursive enum rejected:
    let (_, msg) = semantic(
        "kernel t.rec1@1 { requires { field.write; }
            type List = enum { Nil, Cons(Int, List) };
            output out: Rows<Int>;
            compute { return 0; } }",
    );
    assert!(msg.contains("cannot contain itself"), "{msg}");

    // Indirect recursive enum <-> struct cycle rejected:
    let (_, msg) = semantic(
        "kernel t.rec2@1 { requires { field.write; }
            struct Wrap { next: Node; }
            type Node = enum { Leaf, Branch(Wrap) };
            output out: Rows<Int>;
            compute { return 0; } }",
    );
    assert!(msg.contains("contain one another"), "{msg}");

    // Direct `.field` access on payloaded enum rejected:
    let (_, msg) = semantic(
        "kernel t.field@1 { requires { field.write; }
            type Opt = enum { None, Some(Float) };
            output out: Rows<Int>;
            compute { let o = Opt.Some(1.0); return o.tag; } }",
    );
    assert!(msg.contains("inspect its variants with `match`"), "{msg}");

    // Wrong tuple arity in pattern:
    let (_, msg) = semantic(
        "kernel t.arity@1 { requires { field.write; }
            type Pair = enum { Empty, Two(Int, Float) };
            output out: Rows<Int>;
            compute { let p = Pair.Empty; return match p { Pair.Empty => 0, Pair.Two(a) => a }; } }",
    );
    assert!(
        msg.contains("carries 2 value(s), but pattern binds 1"),
        "{msg}"
    );

    // Matching payloaded variant without bindings:
    let (_, msg) = semantic(
        "kernel t.nobind@1 { requires { field.write; }
            type Opt = enum { None, Some(Float) };
            output out: Rows<Float>;
            compute { let o = Opt.None; return match o { Opt.None => 0.0, Opt.Some => 1.0 }; } }",
    );
    assert!(msg.contains("carries 1 value(s)"), "{msg}");
}

#[test]
fn generic_types_const_n_higher_order_lambdas_and_contracts_compile_and_diagnose() {
    // 1. Generic structs, generic payloaded enums, nested `>>`, `const N` array
    //    generics, higher-order `fn(...) -> ...` parameters with named functions,
    //    builtins, capturing lambdas, forwarding, and verified `requires`/`ensures`.
    let module = compile(
        r#"
        kernel test.step6_all@1 {
            requires { field.read; field.write; }
            struct Pair<A, B> { first: A; second: B; }
            struct Buf<T, const N> { items: [T; N]; len: Int; }
            type Option<T> = enum { None, Some(T) };

            input xs: Rows<Option<Float>>;
            param fallback: Option<Float> = Option<Float>.Some(2.0);
            param scale: Float = 3.0;
            output out: Rows<Float>;

            fn unwrap_or<T>(opt: Option<T>, fb: T) -> T {
                return match opt {
                    Option.Some(v) => v,
                    Option.None => fb,
                };
            }

            fn square(x: Float) -> Float { return x * x; }

            fn map_arr<T, U, const N>(a: [T; N], f: fn(T) -> U) -> [U; N] {
                return [each N { f(a[index()]) }];
            }

            fn apply_twice<T>(x: T, f: fn(T) -> T) -> T {
                return f(f(x));
            }

            fn sum_arr<const N>(a: [Float; N]) -> Float {
                var acc = 0.0;
                loop N {
                    acc += a[index()];
                }
                return acc + float(N);
            }

            fn safe_div(a: Float, b: Float) -> Float
                requires b > 0.0
                ensures result >= 0.0
            {
                return abs(a) / b;
            }

            fn clamp_span(x: Int, lo: Int, hi: Int) -> Int
                requires lo <= hi
                ensures result >= lo && result <= hi
            {
                return clamp(x, lo, hi);
            }

            fn double_sum(a: Float, b: Float) -> Float
                ensures result == a * 2.0 + b * 2.0
            {
                return (a + b) * 2.0;
            }

            compute {
                let x = unwrap_or(sample(xs), unwrap_or(fallback, 1.0));
                let nested: Option<Pair<Int, Float>> = Option<Pair<Int, Float>>.Some(
                    Pair<Int, Float> { first: 2, second: x }
                );
                let base = match nested {
                    Option.Some(p) => float(p.first) + p.second,
                    Option.None => 0.0,
                };
                let bias = base * 0.5;
                let ints = [1, 2, 3, 4];
                // Capturing lambda + generic const N + inferred return type U:
                let mapped = map_arr(ints, |v| float(v) * scale + bias);
                // Named user function + math builtin + forwarding lambda:
                let sq = map_arr(mapped, square);
                let ab = map_arr(sq, abs);
                let buf = Buf<Float, 4> { items: ab, len: 4 };
                let s = sum_arr(buf.items);
                let twice = apply_twice(base, |v| v + bias);
                let clamped = float(clamp_span(element(), 0, 10));
                let q = if scale > 0.0 { safe_div(s, scale) } else { 0.0 };
                return double_sum(q, twice) + clamped;
            }
        }
        "#,
    )
    .expect("Step 6 generics, const N, higher-order lambdas, and fn contracts compile");
    assert!(
        module.structs.iter().any(|s| s.name == "Option<Float>"),
        "monomorphized Option<Float>"
    );
    assert!(
        module
            .structs
            .iter()
            .any(|s| s.name == "Option<Pair<Int, Float>>"),
        "monomorphized nested Option<Pair<Int, Float>>"
    );

    // 2. Kernel `require` / `ensure` conservation law proved at compile time!
    compile(
        r#"
        kernel test.conserve_ok@1 {
            requires { field.read; field.write; }
            struct Account { a: Float; b: Float; }
            input src: Rows<Account>;
            param transfer: Float = 1.0;
            output out: Rows<Account>;
            require src.a >= 10.0;
            require src.b >= 0.0;
            require transfer >= 0.0 && transfer <= 10.0;
            ensure out.a + out.b == src.a + src.b;
            ensure out.a >= 0.0;
            compute {
                let s = sample(src);
                return Account { a: s.a - transfer, b: s.b + transfer };
            }
        }
        "#,
    )
    .expect("kernel conservation and inequality contracts prove at compile time");

    // 3. Negative diagnostics:
    // Kernel conservation law violated (money duplication bug):
    let (_, msg) = semantic(
        r#"
        kernel test.conserve_bad@1 {
            requires { field.read; field.write; }
            struct Account { a: Float; b: Float; }
            input src: Rows<Account>;
            param transfer: Float = 1.0;
            output out: Rows<Account>;
            ensure out.a + out.b == src.a + src.b;
            compute {
                let s = sample(src);
                return Account { a: s.a - transfer, b: s.b + transfer * 2.0 };
            }
        }
        "#,
    );
    assert!(msg.contains("disproved at compile time"), "{msg}");

    // Fn precondition violated at call site (`safe_div(1.0, 0.0)`):
    let (_, msg) = semantic(
        r#"
        kernel test.pre_bad@1 {
            requires { field.write; }
            output out: Rows<Float>;
            fn safe_div(a: Float, b: Float) -> Float
                requires b > 0.0
            {
                return a / b;
            }
            compute { return safe_div(1.0, 0.0); }
        }
        "#,
    );
    assert!(msg.contains("violates precondition"), "{msg}");

    // Fn postcondition violated:
    let (_, msg) = semantic(
        r#"
        kernel test.post_bad@1 {
            requires { field.write; }
            output out: Rows<Float>;
            fn bad_abs(x: Float) -> Float
                ensures result >= 0.0
            {
                return x - 1.0;
            }
            compute { return bad_abs(1.0); }
        }
        "#,
    );
    assert!(
        msg.contains("postcondition `ensures result >= 0.0` failed"),
        "{msg}"
    );

    // Direct recursive generic struct rejected:
    let (_, msg) = semantic(
        r#"
        kernel test.rec_gstruct@1 {
            requires { field.write; }
            struct Node<T> { val: T; next: Node<T>; }
            output out: Rows<Int>;
            compute { let n: Node<Int> = Node<Int> { val: 1, next: Node<Int> { val: 2, next: 0 } }; return n.val; }
        }
        "#,
    );
    assert!(msg.contains("cannot contain itself"), "{msg}");

    // Indirect / polymorphic recursive generic type rejected:
    let (_, msg) = semantic(
        r#"
        kernel test.rec_gcycle@1 {
            requires { field.write; }
            struct A<T> { b: B<T>; }
            struct B<T> { a: A<T>; }
            output out: Rows<Int>;
            compute { let x: A<Int> = A<Int> { b: B<Int> { a: 0 } }; return 0; }
        }
        "#,
    );
    assert!(msg.contains("recursive generic type"), "{msg}");

    // Recursive generic enum rejected:
    let (_, msg) = semantic(
        r#"
        kernel test.rec_genum@1 {
            requires { field.write; }
            type List<T> = enum { Nil, Cons(T, List<T>) };
            output out: Rows<Int>;
            compute { let x = List<Int>.Nil; return 0; }
        }
        "#,
    );
    assert!(msg.contains("cannot contain itself"), "{msg}");

    // Standalone / escaping lambda rejected:
    let (_, msg) = semantic(
        r#"
        kernel test.escape_lam@1 {
            requires { field.write; }
            output out: Rows<Float>;
            compute { let f = |x: Float| x + 1.0; return 0.0; }
        }
        "#,
    );
    assert!(msg.contains("compile-time arguments"), "{msg}");

    // Function type used outside `fn` parameter position rejected:
    let (_, msg) = semantic(
        r#"
        kernel test.fn_port@1 {
            requires { field.write; }
            output out: fn(Float) -> Float;
            compute { return 0.0; }
        }
        "#,
    );
    assert!(msg.contains("not a port type"), "{msg}");
}
