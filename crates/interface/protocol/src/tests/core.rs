use super::*;

/// The context a request gives is named field by field, as a window
/// that reads its own input says what it did not read.
#[test]
fn the_context_a_request_gives_is_named() {
    let given = crate::context_given(
        &json!({ "op": "evaluate", "keys": [37], "time": 1.0, "measure": true }),
    );
    assert_eq!(given, vec!["time", "keys"]);
    assert!(crate::context_given(&json!({ "op": "evaluate" })).is_empty());
}

/// `docs/PROTOCOL.md`'s table is the operations' rendering, and every
/// operation is answered; `ENTELECHY_BLESS=1` writes the table again.
#[test]
fn the_document_shows_every_operation_and_every_operation_is_answered() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/PROTOCOL.md");
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("\r\n", "\n");
    let start = text
        .find("\n| op |")
        .expect("PROTOCOL.md has the operations table")
        + 1;
    let end = start + text[start..].find("\n\n").expect("the table ends") + 1;
    let table = ops::table();
    if text[start..end] != table {
        if std::env::var_os("ENTELECHY_BLESS").is_some() {
            std::fs::write(&path, format!("{}{table}{}", &text[..start], &text[end..])).unwrap();
        } else {
            panic!(
                "docs/PROTOCOL.md's table is not the operations'; write it again with \
                     ENTELECHY_BLESS=1 cargo test -p entelechy-protocol\nexpected:\n{table}"
            );
        }
    }
    let (dir, mut session) = session("table");
    session.sync();
    for op in ops::names() {
        // A bare request may lack a field; its name is still known.
        if let Err(error) = handle(&mut session, &json!({ "op": op })) {
            assert!(
                error.get("operations").is_none(),
                "`{op}` is in the table but the server does not answer it: {error}"
            );
        }
    }
    let error = handle(&mut session, &json!({ "op": "compile" })).unwrap_err();
    assert_eq!(error["operations"], json!(ops::names()));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A field an operation does not take, or a missing one it needs, is
/// refused with the fields it takes; the near miss is named.
#[test]
fn a_request_is_held_to_its_operations_fields() {
    let (dir, mut session) = session("fields");
    session.sync();
    let error = handle(&mut session, &json!({ "op": "publish", "sorce": "x" })).unwrap_err();
    assert_eq!(
        error["fields"],
        json!(["source", "sources", "kernel", "expect", "persist"]),
        "{error}"
    );
    assert_eq!(error["similar"], json!(["source"]), "{error}");
    let error = handle(&mut session, &json!({ "op": "prepare" })).unwrap_err();
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .starts_with("`prepare` needs `source`"),
        "{error}"
    );
    assert!(handle(&mut session, &json!({ "op": "publish" })).is_err());
    let error = handle(&mut session, &json!({ "op": "status", "verbose": true })).unwrap_err();
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("takes no fields"),
        "{error}"
    );
    assert!(handle(&mut session, &json!({ "op": "status", "id": 7 })).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unknown_name_in_help_lists_the_similar_ones_as_data() {
    let (dir, mut session) = session("help");
    let error = handle(&mut session, &json!({ "op": "help", "name": "clmap" })).unwrap_err();
    assert_eq!(error["similar"][0], "clamp", "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A field of the wrong type is refused before its operation reads it,
/// naming the type it is; nested values are named by where they are.
#[test]
fn a_field_is_held_to_its_type() {
    let (dir, mut session) = session("types");
    session.sync();
    let mut refused = |request: Json| {
        let error = handle(&mut session, &request).unwrap_err();
        error["message"].as_str().unwrap().to_owned()
    };
    assert!(
        refused(json!({ "op": "evaluate", "time": "0" })).contains("`time` is number, not \"0\"")
    );
    assert!(
        refused(json!({ "op": "publish", "source": "x", "expect": "anyy" }))
            .contains("`expect` is \"absent\" | \"any\" | integer")
    );
    assert!(refused(json!({ "op": "read", "format": "jpeg" })).contains(
        "\"png\" | \"rgba32f\" | \"ppm\" | \"wav\" | \"summary\" | \"words\" | \"field\""
    ));
    assert!(refused(json!({ "op": "evaluate", "pointer": [1] })).contains("`pointer` is [x, y]"));
    assert!(
        refused(json!({ "op": "evaluate", "keys": [65, "B"] })).contains("`keys[1]` is integer")
    );
    assert!(refused(json!({ "op": "evaluate", "text": 7 })).contains("`text` is string"));
    // An evaluation holds 32 characters typed.
    assert!(
        refused(json!({ "op": "evaluate", "text": "a".repeat(33) }))
            .contains("`text` holds at most 32 characters")
    );
    assert!(
        refused(json!({ "op": "compose", "edits": [{ "node": 3, "text": null }] }))
            .contains("`edits[0].node` is string")
    );
    // The type is the operation's to take further: a wrong one never
    // reaches it.
    assert!(
        handle(
            &mut session,
            &json!({ "op": "evaluate", "time": 0.5, "pointer": [1, 2] })
        )
        .is_ok()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A float answers as the decimal written for it.
#[test]
fn a_float_is_its_shortest_decimal() {
    assert_eq!(value_json(&Value::Float(0.3)).to_string(), "0.3");
    assert_eq!(
        value_json(&Value::Vec2([0.1, 2.5])).to_string(),
        "[0.1,2.5]"
    );
}

#[test]
fn values_round_trip_through_json() {
    for value in [
        Value::Int(3),
        Value::Float(1.5),
        Value::Bool(true),
        Value::Vec2([1.0, 2.0]),
        Value::Vec3([1.0, 2.0, 3.0]),
        Value::Vec4([1.0, 2.0, 3.0, 4.0]),
        Value::IVec2([3, -4]),
        Value::Mat2([1.0, 0.0, 0.5, 1.0]),
        Value::Record(vec![Value::Vec3([0.0, 1.0, 0.0]), Value::Int(2)]),
        Value::Double(500000.123456789),
        Value::Double(0.1),
        Value::Long(5),
        Value::Long(-(1 << 60) - 3),
        Value::DVec3(Box::new([0.1, -4000000.987654321, 2.0])),
        Value::LVec2([1 << 62, -7]),
        Value::DMat2(Box::new([1.0, 0.1, -0.1, 1.0])),
        Value::Record(vec![Value::DVec2([0.25, 0.5]), Value::Long(1 << 40)]),
    ] {
        // JSON is untyped; what the value is read as is its shape.
        let back = value_from_json(&value_json(&value)).unwrap();
        assert_eq!(back.shaped_like(&value), Some(value));
    }
    // A long a double cannot hold travels as its digits.
    assert_eq!(
        value_json(&Value::Long((1 << 53) + 1)),
        json!("9007199254740993")
    );
    assert_eq!(
        value_json(&Value::Long(1 << 53)),
        json!(9007199254740992i64)
    );
    // A number with a fraction is exact until a width is asked of it.
    assert_eq!(
        value_from_json(&json!(0.1))
            .unwrap()
            .shaped_like(&Value::Float(0.0)),
        Some(Value::Float(0.1))
    );
    assert!(value_from_json(&json!("no")).is_err());
}

#[test]
fn a_diagnostic_carries_its_place_as_data() {
    let json = diagnostic_json(&entelechy_session::Diagnostic {
        message: "`oops` is not defined".into(),
        at: Some((4, 20)),
        fix: None,
    });
    assert_eq!(json["line"], 4);
    assert_eq!(json["column"], 20);
    assert_eq!(json["message"], "`oops` is not defined");
    assert!(json["fix"].is_null());
    // One that a `use` mends carries it as an item of compose's `documents`.
    let mended = diagnostic_json(&entelechy_session::Diagnostic {
        message: "`deep` is declared in c.ent, which this document does not use".into(),
        at: Some((2, 9)),
        fix: Some(Box::new(entelechy_session::Fix {
            document: std::path::PathBuf::from("scene/a.ent"),
            using: "c.ent".into(),
            text: None,
        })),
    });
    assert_eq!(
        mended["fix"],
        json!({ "path": "scene/a.ent", "edits": [{ "use": "c.ent", "text": "use \"c.ent\";" }] })
    );
    // A message starting with numbers carries no place.
    let plain = diagnostic_json(&entelechy_session::Diagnostic::new("3:4 is a ratio"));
    assert!(plain["line"].is_null());
    assert_eq!(plain["message"], "3:4 is a ratio");
}

/// What a document renders between `<!-- rendered: <what> -->` and
/// `<!-- end -->`: the wire, or the whole reference.
fn rendering(what: &str) -> Option<String> {
    match what {
        "wire" => Some(crate::envelope::table()),
        "reference" => Some(crate::help::reference()),
        _ => None,
    }
}

/// Every rendered region of the documents is its rendering;
/// `ENTELECHY_BLESS=1` writes the regions again.
#[test]
fn the_documents_render_what_they_show() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut files = vec![root.join("README.md")];
    for entry in std::fs::read_dir(root.join("docs")).unwrap().flatten() {
        if entry.path().extension().is_some_and(|ext| ext == "md") {
            files.push(entry.path());
        }
    }
    let bless = std::env::var_os("ENTELECHY_BLESS").is_some();
    let mut wrong = Vec::new();
    let mut regions = 0;
    for path in files {
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace("\r\n", "\n");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        // Each region, replaced by its rendering.
        let mut out = String::new();
        let mut rest = text.as_str();
        while let Some(at) = rest.find("<!-- rendered: ") {
            let open_end = at + rest[at..].find("-->").expect("a marker closes") + 3;
            let what = rest[at + 15..open_end - 3].trim().to_owned();
            let body_start = open_end + 1;
            let close = body_start
                + rest[body_start..]
                    .find("<!-- end -->")
                    .unwrap_or_else(|| panic!("{name}: `{what}` has no `<!-- end -->`"));
            out.push_str(&rest[..body_start]);
            match rendering(&what) {
                Some(rendered) => {
                    if rest[body_start..close] != rendered {
                        wrong.push(format!("{name}: `{what}` is not its rendering"));
                    }
                    out.push_str(&rendered);
                }
                None => {
                    wrong.push(format!("{name}: nothing renders `{what}`"));
                    out.push_str(&rest[body_start..close]);
                }
            }
            regions += 1;
            rest = &rest[close..];
        }
        out.push_str(rest);
        if bless && out != text {
            std::fs::write(&path, out).unwrap();
        }
    }
    assert!(regions > 0, "no document renders anything");
    if !bless {
        assert!(
            wrong.is_empty(),
            "{}\nwrite the regions again with ENTELECHY_BLESS=1 cargo test -p entelechy-protocol",
            wrong.join("\n")
        );
    }
}

#[test]
fn warp_advances_state_skips_unasked_outputs_and_stops_on_until_settled_or_nonfinite() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-warp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // `view` divides by zero (`1 / 0`) if ever executed while `gate == 0`,
    // proving `warp` never evaluates unasked viewport outputs!
    let scene = "\
kernel w.seed@1 { requires { field.write; } output result: Rows<Int>; compute { return 0; } }
kernel w.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    param cap: Int = 1000;
    output result: Rows<Int>;
    compute {
        let v = at(prev, 0);
        if v < cap { return v + 1; }
        return v;
    }
}
kernel w.done@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    param target: Int = 25;
    output result: Rows<Bool>;
    compute { return at(count, 0) >= target; }
}
kernel w.boom@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    output result: Rows<Float>;
    compute {
        if at(count, 0) >= 30 { return 0.0 / 0.0; }
        return 0.0;
    }
}
kernel w.view@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    param gate: Int = 0;
    output result: Image;
    compute {
        let safe = 1 / gate;
        return vec4(float(at(count, 0) + safe) / 100.0, 0.0, 0.0, 1.0);
    }
}
param cap: Int = 1000;
param target: Int = 25;
param gate: Int = 0;
node seed: w.seed@1 { domain = 1; }
node counter: w.step@1 { prev <~ counter.result from seed.result; cap = cap; domain = 1; }
node reached: w.done@1 { count <- counter.result; target = target; domain = 1; }
node unstable: w.boom@1 { count <- counter.result; domain = 1; }
node view: w.view@1 { count <- counter.result; gate = gate; domain = vec2(8, 8); }
output result <- view.result;
";
    std::fs::write(dir.join("scene.esn"), scene).unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // 1. Step 10 ticks without `until`: `view` (`1 / 0`) is never run.
    let w1 = handle(
        &mut session,
        &json!({ "op": "evaluate", "steps": 10, "dt": 0.1 }),
    )
    .unwrap();
    assert_eq!(w1["steps"], 10);
    assert_eq!(w1["active"], 10);
    assert_eq!(w1["stopped"], "steps");
    assert!((w1["time"].as_f64().unwrap() - 0.9).abs() < 1e-9);
    assert!(!w1["executed"].as_array().unwrap().contains(&json!("view")));

    // 2. Next step run without `time` continues from 1.0 s and stops when `reached` becomes true (at count == 25, 15 ticks later).
    let w2 = handle(
        &mut session,
        &json!({ "op": "evaluate", "steps": 100, "dt": 0.1, "until": "reached" }),
    )
    .unwrap();
    assert_eq!(w2["steps"], 15, "{w2}");
    assert_eq!(w2["stopped"], "until", "{w2}");
    assert_eq!(w2["until"], 1.0, "{w2}");
    assert!((w2["time"].as_f64().unwrap() - 2.4).abs() < 1e-9);
    let c_summary = handle(&mut session, &json!({ "op": "read", "node": "counter" })).unwrap();
    assert_eq!(c_summary["summary"][0]["max"], 25.0);

    // 3. Stepping with `until: "unstable"` stops immediately on NaN at count == 30 (5 ticks later).
    let w3 = handle(
        &mut session,
        &json!({ "op": "evaluate", "steps": 100, "dt": 0.1, "until": "unstable" }),
    )
    .unwrap();
    assert_eq!(w3["steps"], 5, "{w3}");
    assert_eq!(w3["stopped"], "nonfinite", "{w3}");
    assert_eq!(w3["until"], "NaN", "{w3}");

    // 4. Cap the counter at 32 in a clockless scene: stepping 500 ticks stops early once settled!
    handle(
        &mut session,
        &json!({ "op": "param", "name": "cap", "value": 32 }),
    )
    .unwrap();
    let w4 = handle(
        &mut session,
        &json!({ "op": "evaluate", "steps": 500, "dt": 0.1 }),
    )
    .unwrap();
    assert_eq!(w4["stopped"], "settled", "{w4}");
    assert!(w4["steps"].as_u64().unwrap() <= 4, "{w4}");

    // 5. Open `gate = 1` and run a Porch `evaluate`: viewport renders count == 32 cleanly.
    handle(
        &mut session,
        &json!({ "op": "param", "name": "gate", "value": 1 }),
    )
    .unwrap();
    let ev = handle(&mut session, &json!({ "op": "evaluate", "time": 4.0 })).unwrap();
    assert!(ev["executed"].as_array().unwrap().contains(&json!("view")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_dt_without_steps_or_until_advances_single_tick() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-dt-single-step-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = "\
kernel d.zero@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
}
kernel d.inc@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return at(prev, 0) + 1; }
}
kernel d.reached@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    output result: Rows<Float>;
    compute { return if at(count, 0) >= 8 { 1.0 } else { 0.0 }; }
}
node seed: d.zero@1 { domain = 1; }
node counter: d.inc@1 { prev <~ counter.result from seed.result; domain = 1; }
node reached: d.reached@1 { count <- counter.result; domain = 1; }
output result <- reached.result;
";
    std::fs::write(dir.join("scene.esn"), scene).unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Passing `dt` alone (without `steps` or `until`) advances exactly 1 tick.
    let s1 = handle(&mut session, &json!({ "op": "evaluate", "dt": 0.1 })).unwrap();
    assert_eq!(s1["steps"], 1, "{s1}");
    assert_eq!(s1["stopped"], "steps", "{s1}");
    assert!((s1["time"].as_f64().unwrap() - 0.0).abs() < 1e-9, "{s1}");

    let s2 = handle(&mut session, &json!({ "op": "evaluate", "dt": 0.25 })).unwrap();
    assert_eq!(s2["steps"], 1, "{s2}");
    assert!((s2["time"].as_f64().unwrap() - 0.25).abs() < 1e-9, "{s2}");
    let c2 = handle(&mut session, &json!({ "op": "read", "node": "counter" })).unwrap();
    assert_eq!(c2["summary"][0]["max"], 2.0);

    // `step_for_window` with `dt` alone also advances 1 tick and reports `advanced == dt`.
    let win_ctx = entelechy_kernel::Context::default();
    let (w1, advanced) = crate::step_for_window(
        &mut session,
        &json!({ "op": "evaluate", "dt": 0.05 }),
        &win_ctx,
    )
    .unwrap();
    assert_eq!(w1["steps"], 1, "{w1}");
    assert!((advanced - 0.05).abs() < 1e-9, "{advanced}");

    // `until` without `steps` still uses the 100,000-step ceiling until satisfied.
    let u = handle(
        &mut session,
        &json!({ "op": "evaluate", "dt": 0.1, "until": "reached" }),
    )
    .unwrap();
    assert_eq!(u["steps"], 5, "{u}");
    assert_eq!(u["stopped"], "until", "{u}");

    // Out-of-range `steps` is refused up front.
    let err = handle(&mut session, &json!({ "op": "evaluate", "steps": 100_001 })).unwrap_err();
    assert!(
        err["message"].as_str().unwrap().contains("1 and 100000"),
        "{err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn summary_reports_rms_extrema_coordinates_and_nonfinite_places_for_trace() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-summary-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = "\
kernel s.grid@1 {
    requires { field.write; }
    output result: Grid<Vec2>;
    compute {
        let c = coord();
        let x = float(c.x - 1) * 3.0 + float(c.y) * 4.0;
        if c.x == 2 && c.y == 1 {
            return vec2(x, 0.0 / 0.0);
        }
        if c.x == 3 && c.y == 1 {
            return vec2(x, 1.0 / 0.0);
        }
        return vec2(x, -2.0);
    }
}
kernel s.pic@1 {
    requires { field.read; field.write; }
    input g: Grid<Vec2>;
    output result: Image;
    compute { return vec4(sample(g).x, 0.0, 0.0, 1.0); }
}
node g: s.grid@1 { domain = vec2(4, 2); }
node pic: s.pic@1 { g <- g.result; domain = vec2(4, 2); }
output result <- pic.result;
";
    std::fs::write(dir.join("scene.esn"), scene).unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();
    handle(&mut session, &json!({ "op": "pin", "node": "g" })).unwrap();
    handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();

    let digest = handle(
        &mut session,
        &json!({ "op": "read", "node": "g", "format": "summary" }),
    )
    .unwrap();
    let ch0 = &digest["summary"][0];
    // At (0, 0): -3; at (3, 1): (3-1)*3 + 1*4 = 10.
    assert_eq!(ch0["min"], -3.0);
    assert_eq!(ch0["min_at"], json!([0, 0]));
    assert_eq!(ch0["max"], 10.0);
    assert_eq!(ch0["max_at"], json!([3, 1]));
    assert!(ch0["rms"].as_f64().unwrap() > 0.0);
    assert!(ch0.get("nonfinite").is_none());

    let ch1 = &digest["summary"][1];
    assert_eq!(ch1["nonfinite"], 2);
    assert_eq!(ch1["nan"], 1);
    assert_eq!(ch1["inf"], 1);
    assert_eq!(ch1["first_nonfinite"], json!([2, 1]));
    assert!((ch1["rms"].as_f64().unwrap() - 2.0).abs() < 1e-9);

    // Feed `first_nonfinite` straight into `trace`!
    let traced = handle(
        &mut session,
        &json!({ "op": "trace", "node": "g", "at": ch1["first_nonfinite"] }),
    )
    .unwrap();
    assert_eq!(traced["at"], json!([2, 1, 0]));

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn status_last_frame_and_catalog_report_objective_facts() {
    let (dir, mut session) = session("status_catalog");
    // Add a local kernel file beside the scene for `catalog`.
    std::fs::write(
            dir.join("helpers.ent"),
            "/// Doubles a float row.\nkernel local.double@1 {\n    requires { field.read; field.write; }\n    input source: Rows<Float>;\n    output result: Rows<Float>;\n    compute { return sample(source) * 2.0; }\n}\n",
        )
        .unwrap();
    session.sync();

    let cat = handle(
        &mut session,
        &json!({ "op": "catalog", "package": "local", "query": "double" }),
    )
    .unwrap();
    assert_eq!(cat["total"], 1);
    assert_eq!(cat["entries"][0]["id"], "local.double@1");
    assert_eq!(cat["entries"][0]["mode"], "map");

    let before = handle(&mut session, &json!({ "op": "status" })).unwrap();
    assert!(before["last_frame"].is_null());
    assert!(before["failing"].is_null());

    handle(&mut session, &json!({ "op": "evaluate", "measure": true })).unwrap();
    let after = handle(&mut session, &json!({ "op": "status" })).unwrap();
    assert_eq!(after["loaded"], true);
    assert!(after["failing"].is_null());
    assert!(after["last_frame"]["frame_ms"].as_f64().is_some());
    assert_eq!(after["last_frame"]["downloaded_bytes"], 0);
    assert!(!after["last_frame"]["nodes"].as_array().unwrap().is_empty());
    assert!(after["memory"]["budget"].as_u64().unwrap() > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_inspects_scene_inputs_before_any_frame() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-read-input-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let verts = entelechy_formats::file::encode(
        &entelechy_kernel::Schema::new(vec![
            entelechy_kernel::Scalar::Float,
            entelechy_kernel::Scalar::Float,
            entelechy_kernel::Scalar::Float,
            entelechy_kernel::Scalar::Int,
        ]),
        entelechy_kernel::Domain::Rows(3),
        &[
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            5,
            4.0f32.to_bits(),
            5.0f32.to_bits(),
            6.0f32.to_bits(),
            2,
            7.0f32.to_bits(),
            8.0f32.to_bits(),
            9.0f32.to_bits(),
            5,
        ],
    );
    std::fs::write(dir.join("verts.field"), verts).unwrap();
    std::fs::write(
        dir.join("k.ent"),
        r#"struct Vertex { pos: Vec3; part: Int; }
kernel test.read_part@1 {
    requires { field.read; field.write; }
    input verts: Rows<Vertex>;
    output result: Rows<Int>;
    compute { return sample(verts).part; }
}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"use "k.ent";
input verts_in: Rows<Vertex> = "verts.field";
node pass: test.read_part@1 {
    verts <- verts_in;
    domain = count(verts);
}
output result <- pass.result;
"#,
    )
    .unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Readable immediately before any `evaluate` call, with struct field names.
    let summary = handle(&mut session, &json!({ "op": "read", "input": "verts_in" })).unwrap();
    assert_eq!(summary["count"], 3);
    assert_eq!(
        summary["fields"],
        json!(["pos.x", "pos.y", "pos.z", "part"])
    );
    assert_eq!(summary["summary"][3]["min"], 2.0);
    assert_eq!(summary["summary"][3]["max"], 5.0);

    let elems = handle(
        &mut session,
        &json!({ "op": "read", "input": "verts_in", "from": 1, "count": 2 }),
    )
    .unwrap();
    assert_eq!(elems["values"][0], json!([4.0, 5.0, 6.0, 2]));
    assert_eq!(elems["values"][1], json!([7.0, 8.0, 9.0, 5]));

    // Unknown input suggests near miss.
    let err = handle(&mut session, &json!({ "op": "read", "input": "vert_in" })).unwrap_err();
    assert!(
        err["message"].as_str().unwrap().contains("verts_in"),
        "{err}"
    );

    // Mutually exclusive with `node`.
    let conflict = handle(
        &mut session,
        &json!({ "op": "read", "input": "verts_in", "node": "pass" }),
    )
    .unwrap_err();
    assert!(
        conflict["message"]
            .as_str()
            .unwrap()
            .contains("one of `input`, `node`"),
        "{conflict}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn batch_param_sets_multiple_atomically_and_rejects_bad_batches_without_partial_writes() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-batch-param-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"param r: Float = 0.0;
param g: Float = 0.0;
kernel test.paint@1 {
    requires { field.write; }
    param r: Float = 0.0;
    param g: Float = 0.0;
    output result: Image;
    compute { return vec4(r, g, 0.0, 1.0); }
}
node paint: test.paint@1 {
    r = r;
    g = g;
    domain = vec2(2, 2);
}
output result <- paint.result;
"#,
    )
    .unwrap();
    let mut session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    session.sync();

    // Batch update sets both params in one call.
    let batch = handle(
        &mut session,
        &json!({ "op": "param", "values": { "r": 0.75, "g": 0.25 } }),
    )
    .unwrap();
    assert_eq!(batch["values"]["r"], 0.75);
    assert_eq!(batch["values"]["g"], 0.25);

    let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
    let sum = handle(
        &mut session,
        &json!({ "op": "read", "node": "paint", "format": "summary" }),
    )
    .unwrap();
    assert_eq!(sum["summary"][0]["mean"], 0.75);
    assert_eq!(sum["summary"][1]["mean"], 0.25);

    // Unknown param in batch rejects atomically: `r` stays 0.75.
    let err = handle(
        &mut session,
        &json!({ "op": "param", "values": { "r": 0.1, "missing": 1.0 } }),
    )
    .unwrap_err();
    assert!(
        err["message"].as_str().unwrap().contains("missing"),
        "{err}"
    );
    assert_eq!(session.params().get("r"), Some(&Value::Float(0.75)));

    // Type mismatch in batch rejects atomically: `r` stays 0.75.
    let err = handle(
        &mut session,
        &json!({ "op": "param", "values": { "r": 0.2, "g": [1.0, 2.0] } }),
    )
    .unwrap_err();
    assert!(err["message"].as_str().unwrap().contains("Float"), "{err}");
    assert_eq!(session.params().get("r"), Some(&Value::Float(0.75)));

    // Combining `name` and `values`, or empty `values`, is refused.
    assert!(
        handle(
            &mut session,
            &json!({ "op": "param", "name": "r", "value": 0.5, "values": { "g": 0.5 } })
        )
        .is_err()
    );
    assert!(handle(&mut session, &json!({ "op": "param", "values": {} })).is_err());

    // Single-param form stays backwards-compatible.
    let single = handle(
        &mut session,
        &json!({ "op": "param", "name": "r", "value": 0.5 }),
    )
    .unwrap();
    assert_eq!(single["name"], "r");
    assert_eq!(single["value"], 0.5);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_op_is_refused_cleanly_on_headless_serve() {
    let (dir, mut session) = session("open-refused");
    session.sync();
    let err = handle(&mut session, &json!({ "op": "open", "scene": "other.esn" })).unwrap_err();
    assert!(
        err["message"]
            .as_str()
            .unwrap()
            .contains("entelechy-player"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_encodes_sound_fields_as_wav_with_stats_and_refuses_pictures() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-read-wav-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"kernel test.tone@1 {
    requires { field.write; }
    output result: Rows<Vec2>;
    compute {
        let s = sin(float(element()) * 0.25) * 0.5;
        return vec2(s, -s);
    }
}
node synth: test.tone@1 { domain = 128; }
output sound <- synth.result to sound;
"#,
    )
    .unwrap();
    let mut sound_session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    sound_session.sync();
    let _ = handle(&mut sound_session, &json!({ "op": "evaluate" })).unwrap();

    let wav = handle(
        &mut sound_session,
        &json!({ "op": "read", "output": "sound", "format": "wav", "rate": 24000 }),
    )
    .unwrap();
    assert_eq!(wav["format"], "wav");
    assert_eq!(wav["frames"], 128);
    assert_eq!(wav["channels"], 2);
    assert_eq!(wav["rate"], 24000);
    assert_eq!(wav["clipped"], 0);
    assert!(wav["peak"].as_f64().unwrap() > 0.45 && wav["peak"].as_f64().unwrap() <= 0.51);
    assert!(wav["rms"].as_f64().unwrap() > 0.2);
    let b64 = wav["data"].as_str().unwrap();
    // RIFF header starts with "UklGR" in base64.
    assert!(
        b64.starts_with("UklGR"),
        "expected RIFF WAV base64, got {b64}"
    );

    // Invalid sample rate refused cleanly.
    assert!(
        handle(
            &mut sound_session,
            &json!({ "op": "read", "output": "sound", "format": "wav", "rate": 0 }),
        )
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);

    // Picture Field refuses `format: "wav"` cleanly.
    let (pic_dir, mut pic_session) = session("wav-on-pic");
    pic_session.sync();
    let _ = handle(&mut pic_session, &json!({ "op": "evaluate" })).unwrap();
    let err = handle(&mut pic_session, &json!({ "op": "read", "format": "wav" })).unwrap_err();
    assert!(
        err["message"].as_str().unwrap().contains("sound Field"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&pic_dir);
}

#[test]
fn read_wav_materializes_offloaded_audio_output_without_advancing_state() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-offloaded-wav-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"kernel test.tick0@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
}
kernel test.tick@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return at(prev, 0) + 1; }
}
kernel test.pic@1 {
    requires { field.read; field.write; }
    input st: Rows<Int>;
    output result: Image;
    compute { return vec4(float(at(st, 0)) * 0.1, 0.2, 0.3, 1.0); }
}
kernel test.tone@1 {
    requires { field.read; field.write; time.read; }
    input st: Rows<Int>;
    param gain: Float = 1.0;
    output result: Rows<Float>;
    compute {
        let amp = min(float(at(st, 0)) * 0.25 * gain, 0.9);
        return sin(float(element()) * 0.2 + time() * 10.0) * amp;
    }
}
kernel test.apu@1 {
    requires { field.read; field.write; }
    input mono: Rows<Float>;
    output result: Rows<Vec2>;
    compute {
        let s = at(mono, element());
        return vec2(s, -s);
    }
}
param gain: Float = 1.0;
node st0: test.tick0@1 { domain = 1; }
node st: test.tick@1 { prev <~ st.result from st0.result; domain = 1; }
node pic: test.pic@1 { st <- st.result; domain = vec2(4, 4); }
node tone: test.tone@1 { st <- st.result; gain = gain; domain = 128; }
node apu: test.apu@1 { mono <- tone.result; domain = 128; }
output result <- pic.result;
output sound <- apu.result to sound;
"#,
    )
    .unwrap();
    let mut s = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    s.sync();

    // Simulate `entelechy-player`'s dedicated audio-worker offload.
    let slice = s
        .audio_slice(&[])
        .expect("scene has offloadable audio cone");
    s.set_audio_offload(Some(&slice));
    assert!(s.is_audio_offloaded());
    assert!(s.is_offloaded_node(&entelechy_graph::NodeId("apu".into())));

    // Main frame skips `apu`, advancing `st` from 0 -> 1.
    let eval1 = handle(&mut s, &json!({ "op": "evaluate", "time": 0.25 })).unwrap();
    let executed: Vec<&str> = eval1["executed"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Json::as_str)
        .collect();
    assert!(
        !executed.contains(&"apu"),
        "apu should be offloaded: {executed:?}"
    );

    // Reading `output: "sound"` materializes `apu` on demand without advancing `st`!
    let wav1 = handle(
        &mut s,
        &json!({ "op": "read", "output": "sound", "format": "wav", "rate": 48000 }),
    )
    .unwrap();
    assert_eq!(wav1["format"], "wav");
    assert_eq!(wav1["frames"], 128);
    assert_eq!(wav1["channels"], 2);
    let peak1 = wav1["peak"].as_f64().unwrap();
    assert!(
        (peak1 - 0.25).abs() < 0.03,
        "expected peak ~0.25 on tick 1, got {peak1}"
    );

    // Verify `st` stayed at 1 (non-committing trial did not double-tick state!).
    let st_read = handle(
        &mut s,
        &json!({ "op": "read", "node": "st", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(st_read["values"][0], 1);

    // Changing a graph param and reading `output: "sound"` again on the SAME tick
    // refreshes the entire offloaded audio chain (`tone -> apu`) without advancing `st`!
    let _ = handle(
        &mut s,
        &json!({ "op": "param", "name": "gain", "value": 2.0 }),
    )
    .unwrap();
    let wav1_boosted = handle(
        &mut s,
        &json!({ "op": "read", "output": "sound", "format": "wav", "rate": 48000 }),
    )
    .unwrap();
    let peak1_boosted = wav1_boosted["peak"].as_f64().unwrap();
    assert!(
        (peak1_boosted - 0.50).abs() < 0.03,
        "expected refreshed peak ~0.50 after param change on tick 1, got {peak1_boosted}"
    );
    let st_read_again = handle(
        &mut s,
        &json!({ "op": "read", "node": "st", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(st_read_again["values"][0], 1);
    let _ = handle(
        &mut s,
        &json!({ "op": "param", "name": "gain", "value": 1.0 }),
    )
    .unwrap();

    // Next main frame advances `st` to 2; reading `node: "apu"` must produce fresh peak ~0.50!
    let _ = handle(&mut s, &json!({ "op": "evaluate", "time": 0.50 })).unwrap();
    let wav2 = handle(
        &mut s,
        &json!({ "op": "read", "node": "apu", "format": "wav", "rate": 48000 }),
    )
    .unwrap();
    let peak2 = wav2["peak"].as_f64().unwrap();
    assert!(
        (peak2 - 0.50).abs() < 0.03,
        "expected fresh peak ~0.50 on tick 2, got {peak2}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_after_step_state_materializes_deferred_outputs_without_advancing_state() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-step-read-materialize-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"kernel sr.seed@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
}
kernel sr.inc@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return at(prev, 0) + 1; }
}
kernel sr.mid@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    param scale: Float = 1.0;
    output result: Rows<Float>;
    compute { return float(at(count, 0)) * scale; }
}
kernel sr.view@1 {
    requires { field.read; field.write; time.read; }
    input mid: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(mid) + time() * 10.0; }
}
kernel sr.tone@1 {
    requires { field.read; field.write; }
    input count: Rows<Int>;
    output result: Rows<Float>;
    compute {
        let amp = min(float(at(count, 0)) * 0.05, 0.9);
        return sin(float(element()) * 0.25) * amp;
    }
}
kernel sr.lonely@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 42.0; }
}
param scale: Float = 1.0;
node seed: sr.seed@1 { domain = 1; }
node counter: sr.inc@1 { prev <~ counter.result from seed.result; domain = 1; }
node mid: sr.mid@1 { count <- counter.result; scale = scale; domain = 1; }
node view: sr.view@1 { mid <- mid.result; domain = 1; }
node tone: sr.tone@1 { count <- counter.result; domain = 64; }
node lonely: sr.lonely@1 { domain = 1; }
output result <- view.result;
output sound <- tone.result to sound;
"#,
    )
    .unwrap();
    let mut s = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    s.sync();

    // 1. Before any evaluate or step, reading an output still requires evaluating first.
    let err = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap_err();
    assert!(
        err["message"]
            .as_str()
            .unwrap_or("")
            .contains("evaluate before reading an output"),
        "{err}"
    );

    // 2. Fresh multi-step warp skips stateless outputs during stepping, then `read`
    //    materializes `result` and `sound` on demand at exact tick 5 (time = 0.4)
    //    without advancing committed `<~` state.
    let w1 = handle(&mut s, &json!({ "op": "evaluate", "steps": 5, "dt": 0.1 })).unwrap();
    assert_eq!(w1["steps"], 5);
    assert!(!w1["executed"].as_array().unwrap().contains(&json!("view")));
    assert!(!w1["executed"].as_array().unwrap().contains(&json!("tone")));

    let r1 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // counter == 5, scale == 1.0, time == 0.4 -> 5.0 + 4.0 = 9.0.
    assert!(
        (r1["values"][0].as_f64().unwrap() - 9.0).abs() < 1e-4,
        "expected 9.0, got {r1}"
    );

    let wav = handle(
        &mut s,
        &json!({ "op": "read", "output": "sound", "format": "wav" }),
    )
    .unwrap();
    assert_eq!(wav["format"], "wav");
    assert_eq!(wav["frames"], 64);
    assert_eq!(wav["rate"], 48_000);
    assert!(
        (wav["peak"].as_f64().unwrap() - 0.25).abs() < 0.02,
        "expected peak ~0.25 at counter=5, got {wav}"
    );

    let c1 = handle(
        &mut s,
        &json!({ "op": "read", "node": "counter", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(
        c1["values"][0], 5,
        "reads must not advance committed `<~` state"
    );

    // 3. Unread node and fused unpinned node contracts stay intact.
    let lonely_err = handle(
        &mut s,
        &json!({ "op": "read", "node": "lonely", "from": 0, "count": 1 }),
    )
    .unwrap_err();
    assert!(
        lonely_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("nothing reads node `lonely`"),
        "{lonely_err}"
    );
    let mid_err = handle(
        &mut s,
        &json!({ "op": "read", "node": "mid", "from": 0, "count": 1 }),
    )
    .unwrap_err();
    assert!(
        mid_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("fused into `view`"),
        "{mid_err}"
    );
    handle(&mut s, &json!({ "op": "pin", "node": "mid" })).unwrap();
    let mid_pinned = handle(
        &mut s,
        &json!({ "op": "read", "node": "mid", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((mid_pinned["values"][0].as_f64().unwrap() - 5.0).abs() < 1e-4);
    handle(&mut s, &json!({ "op": "unpin", "node": "mid" })).unwrap();

    // 4. Full evaluate caches `view` at counter=6 (time=1.0 -> 16.0), then a
    //    subsequent warp advances counter to 10 (time=1.4 -> 24.0): reading
    //    `output: "result"` must refresh the stale cache rather than returning 16.0.
    let _ = handle(&mut s, &json!({ "op": "evaluate", "time": 1.0 })).unwrap();
    let r_full = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((r_full["values"][0].as_f64().unwrap() - 16.0).abs() < 1e-4);

    let _ = handle(&mut s, &json!({ "op": "evaluate", "steps": 4, "dt": 0.1 })).unwrap();
    let r_stepped = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!(
        (r_stepped["values"][0].as_f64().unwrap() - 24.0).abs() < 1e-4,
        "expected refreshed 24.0 after warp, got {r_stepped}"
    );

    // 5. Updating a stateless param or publishing a stateless kernel after
    //    stepping refreshes `read` immediately without ticking `counter`.
    handle(
        &mut s,
        &json!({ "op": "param", "name": "scale", "value": 3.0 }),
    )
    .unwrap();
    let r_param = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // counter == 10, scale == 3.0, time == 1.4 -> 30.0 + 14.0 = 44.0.
    assert!(
        (r_param["values"][0].as_f64().unwrap() - 44.0).abs() < 1e-4,
        "expected 44.0 after param change, got {r_param}"
    );

    handle(
        &mut s,
        &json!({
            "op": "publish",
            "source": r#"kernel sr.view@1 {
    requires { field.read; field.write; time.read; }
    input mid: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(mid) + time() * 10.0 + 100.0; }
}"#
        }),
    )
    .unwrap();
    let r_pub = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!(
        (r_pub["values"][0].as_f64().unwrap() - 144.0).abs() < 1e-4,
        "expected 144.0 after live publish, got {r_pub}"
    );
    let c_final = handle(
        &mut s,
        &json!({ "op": "read", "node": "counter", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert_eq!(
        c_final["values"][0], 10,
        "state counter must stay at 10 across deferred reads"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn publish_and_prepare_resolve_relative_uses_from_kernel_owner_directory() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-publish-owner-use-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels/helpers")).unwrap();
    std::fs::create_dir_all(dir.join("kernels/sub")).unwrap();

    std::fs::write(
        dir.join("shared_root.ent"),
        "fn root_bias() -> Float { return 10.0; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/helpers/palette.ent"),
        "fn pal_base() -> Float { return 3.0; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/materials.ent"),
        "use \"helpers/palette.ent\";\nfn mat_gain() -> Float { return pal_base() * 2.0; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/cycle_peer.ent"),
        "use \"world.ent\";\nfn peer_val() -> Float { return 1.0; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/world.ent"),
        r#"use "materials.ent";
kernel test.world@1 {
    requires { field.write; }
    @range(0.0, 10.0)
    param boost: Float = 1.0;
    output result: Rows<Float>;
    compute { return mat_gain() * boost; }
}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/sub/post.ent"),
        r#"use "../materials.ent";
kernel test.post@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(src) + mat_gain(); }
}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"use "kernels/world.ent";
use "kernels/sub/post.ent";
node world: test.world@1 { domain = 1; }
node post: test.post@1 { src <- world.result; domain = 1; }
output result <- post.result;
"#,
    )
    .unwrap();

    let mut s = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    s.sync();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r0 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((r0["values"][0].as_f64().unwrap() - 12.0).abs() < 1e-4);

    // 1. `prepare` and `publish` accept verbatim subdirectory source with sibling `use "materials.ent";`.
    let edited_world = r#"use "materials.ent";
kernel test.world@1 {
    requires { field.write; }
    @range(0.0, 10.0)
    param boost: Float = 1.0;
    output result: Rows<Float>;
    compute { return mat_gain() * boost * 5.0; }
}
"#;
    let prep = handle(&mut s, &json!({ "op": "prepare", "source": edited_world })).unwrap();
    assert_eq!(prep["id"], "test.world@1");
    let pub1 = handle(&mut s, &json!({ "op": "publish", "source": edited_world })).unwrap();
    assert_eq!(pub1["id"], "test.world@1");
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r1 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // 6.0 * 5.0 + 6.0 = 36.0.
    assert!((r1["values"][0].as_f64().unwrap() - 36.0).abs() < 1e-4);

    // 2. `kernel_ui_meta` and `trace` still resolve sibling `use` after hot-publish.
    let world_id: entelechy_kernel::KernelId = "test.world@1".parse().unwrap();
    let meta = s.kernel_ui_meta(&world_id);
    let boost_meta = meta
        .params
        .get("boost")
        .expect("kernel_ui_meta should preserve @range after hot-publishing a subdirectory kernel");
    assert_eq!((boost_meta.min, boost_meta.max), (Some(0.0), Some(10.0)));
    let traced = handle(
        &mut s,
        &json!({ "op": "trace", "node": "world", "at": [0] }),
    )
    .unwrap();
    assert_eq!(traced["node"], "world");

    // 3. Mixed `use` resolution: sibling relative (`materials.ent`), scene-root relative
    //    (`shared_root.ent`), and legacy scene-relative (`kernels/helpers/palette.ent`) work together.
    let mixed_world = r#"use "materials.ent";
use "shared_root.ent";
use "kernels/helpers/palette.ent";
kernel test.world@1 {
    requires { field.write; }
    @range(0.0, 10.0)
    param boost: Float = 1.0;
    output result: Rows<Float>;
    compute { return (mat_gain() + root_bias() + pal_base()) * boost; }
}
"#;
    handle(&mut s, &json!({ "op": "publish", "source": mixed_world })).unwrap();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r2 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // (6.0 + 10.0 + 3.0) + 6.0 = 25.0.
    assert!((r2["values"][0].as_f64().unwrap() - 25.0).abs() < 1e-4);

    // 4. Atomic multi-kernel batch `publish({ sources })` resolves each Kernel against its own owner dir.
    let batch_world = r#"use "materials.ent";
kernel test.world@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return mat_gain() + 2.0; }
}
"#;
    let batch_post = r#"use "../materials.ent";
kernel test.post@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(src) + mat_gain() * 3.0; }
}
"#;
    let batch = handle(
        &mut s,
        &json!({
            "op": "publish",
            "sources": [
                { "source": batch_world },
                { "source": batch_post }
            ]
        }),
    )
    .unwrap();
    assert_eq!(batch["published"].as_array().unwrap().len(), 2);
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r3 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // (6.0 + 2.0) + 18.0 = 26.0.
    assert!((r3["values"][0].as_f64().unwrap() - 26.0).abs() < 1e-4);

    // 5. Cycle detection rooted at owner file rejects circular `use` without breaking live kernel.
    let cyclic = r#"use "cycle_peer.ent";
kernel test.world@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return peer_val(); }
}
"#;
    let cyc_err = handle(&mut s, &json!({ "op": "publish", "source": cyclic })).unwrap_err();
    assert!(
        cyc_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("use each other"),
        "expected cycle refusal, got {cyc_err}"
    );

    // 6. Missing `use` fails cleanly and preserves the running Kernel.
    let missing = r#"use "no_such_sibling.ent";
kernel test.world@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.0; }
}
"#;
    assert!(handle(&mut s, &json!({ "op": "publish", "source": missing })).is_err());
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r_still = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!((r_still["values"][0].as_f64().unwrap() - 26.0).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn kernel_op_bare_source_round_trips_through_prepare_publish_prove_and_snapshot_restore() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-kernel-bare-roundtrip-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(dir.join("mypkg.entpkg")).unwrap();

    // Local package beside the scene exposing two functions (one unused initially).
    std::fs::write(
        dir.join("mypkg.entpkg/package.esn"),
        "package mypkg@1 { language = 3; ir = 1; }\nuse \"ops.ent\";\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("mypkg.entpkg/ops.ent"),
        "fn base_scale() -> Float { return 2.0; }\nfn bonus_shift() -> Float { return 7.0; }\n",
    )
    .unwrap();

    // Sibling library defining `dup_fn` (which `multi.ent` shadows) and `sib_call` (which calls sibling's `dup_fn`).
    std::fs::write(
        dir.join("kernels/sibling.ent"),
        "fn dup_fn() -> Float { return 1.0; }\nfn sib_call() -> Float { return dup_fn() + 10.0; }\n",
    )
    .unwrap();
    // Extra sibling library added later on top of a bare kernel edit.
    std::fs::write(
        dir.join("kernels/extra.ent"),
        "fn extra_add() -> Float { return 5.0; }\n",
    )
    .unwrap();

    // Multi-kernel library file with file-local struct, type alias, shadowing helper, and two Kernels.
    std::fs::write(
        dir.join("kernels/multi.ent"),
        r#"use "../mypkg.entpkg";
use "sibling.ent";

struct Pair {
    a: Float;
    b: Float;
}
type PairRows = Rows<Pair>;

fn dup_fn() -> Float { return 3.0; }
fn local_mix(p: Pair) -> Float {
    return (p.a + p.b) * mypkg::base_scale() + sib_call() + dup_fn();
}

kernel lib.primary@1 {
    requires { field.write; }
    @range(0.0, 20.0)
    param k: Float = 1.0;
    output result: Rows<Float>;
    compute {
        let p = Pair { a: k, b: k };
        return local_mix(p);
    }
}

kernel lib.secondary@1 {
    requires { field.read; field.write; }
    input src: Rows<Float>;
    output result: Rows<Float>;
    compute {
        return sample(src) + dup_fn();
    }
}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        r#"use "kernels/multi.ent";
node primary: lib.primary@1 { domain = 1; }
node secondary: lib.secondary@1 { src <- primary.result; domain = 1; }
output result <- secondary.result;
"#,
    )
    .unwrap();

    let mut s = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    s.sync();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r0 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // local_mix(Pair{1,1}) = (1+1)*2 + (1+10) + 3 = 18; secondary = 18 + 3 = 21.
    assert!(
        (r0["values"][0].as_f64().unwrap() - 21.0).abs() < 1e-4,
        "expected baseline 21.0, got {r0}"
    );

    // Capture a snapshot before hot-publishing so we can prove `restore(laws: "snapshot")`
    // also recompiles bare multi-kernel sources cleanly.
    let snap = handle(&mut s, &json!({ "op": "snapshot" })).unwrap();

    // 1. Fetch bare source from `op: "kernel"`, verify it omits `use`/helpers, edit it
    //    (including adding a NEW qualified package call `mypkg::bonus_shift()`), and
    //    round-trip straight through `prepare` + `publish`!
    let k_info = handle(
        &mut s,
        &json!({ "op": "kernel", "kernel": "lib.primary@1" }),
    )
    .unwrap();
    let bare_source = k_info["source"].as_str().unwrap();
    assert!(
        !bare_source.contains("use "),
        "kernel op returns bare kernel: {bare_source}"
    );
    assert!(
        !bare_source.contains("fn local_mix"),
        "kernel op should not inline sibling file helpers: {bare_source}"
    );
    let edited_bare = bare_source.replace(
        "return local_mix(p);",
        "return local_mix(p) + mypkg::bonus_shift();",
    );
    let prep = handle(&mut s, &json!({ "op": "prepare", "source": edited_bare })).unwrap();
    assert_eq!(prep["id"], "lib.primary@1");
    let published = handle(&mut s, &json!({ "op": "publish", "source": edited_bare })).unwrap();
    assert_eq!(published["id"], "lib.primary@1");

    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r1 = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // 18 + 7 + 3 = 28.
    assert!(
        (r1["values"][0].as_f64().unwrap() - 28.0).abs() < 1e-4,
        "expected 28.0 after bare kernel publish, got {r1}"
    );

    // `kernel_ui_meta` and `trace` keep working after bare multi-kernel publish.
    let primary_id: entelechy_kernel::KernelId = "lib.primary@1".parse().unwrap();
    let meta = s.kernel_ui_meta(&primary_id);
    let k_meta = meta.params.get("k").expect("k param @range metadata");
    assert_eq!((k_meta.min, k_meta.max), (Some(0.0), Some(20.0)));
    let traced = handle(
        &mut s,
        &json!({ "op": "trace", "node": "primary", "at": [0] }),
    )
    .unwrap();
    assert_eq!(traced["node"], "primary");

    // 2. `prove({ action: "equivalent", source })` compiles a bare refactored candidate
    //    (even under a distinct candidate id) using `lib.primary@1`'s owner scope!
    let refactored = edited_bare
        .replace("lib.primary@1", "lib.candidate@1")
        .replace(
            "return local_mix(p) + mypkg::bonus_shift();",
            "return mypkg::bonus_shift() + local_mix(p);",
        );
    let eq = handle(
        &mut s,
        &json!({
            "op": "prove",
            "action": "equivalent",
            "kernel": "lib.primary@1",
            "source": refactored
        }),
    )
    .unwrap();
    assert_eq!(
        eq["equivalence"]["verdict"]["status"], "proved",
        "expected algebraic equivalence: {eq}"
    );

    // 3. `restore({ laws: "snapshot" })` recompiles the snapshot's bare multi-kernel
    //    source cleanly and restores the baseline value 21.0.
    handle(
        &mut s,
        &json!({
            "op": "restore",
            "snapshot": snap,
            "laws": "snapshot"
        }),
    )
    .unwrap();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r_restored = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    assert!(
        (r_restored["values"][0].as_f64().unwrap() - 21.0).abs() < 1e-4,
        "expected restored 21.0, got {r_restored}"
    );

    // 4. Overriding a file-local helper above the bare kernel wins while preserving
    //    sibling shadowing (`sib_call()` still calls sibling's `dup_fn() == 1.0`).
    let overridden = format!("fn dup_fn() -> Float {{ return 20.0; }}\n{bare_source}");
    handle(&mut s, &json!({ "op": "publish", "source": overridden })).unwrap();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r_override = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // local_mix = (1+1)*2 + (1+10) + 20 = 35; secondary still uses owner dup_fn = 3 -> 38.
    assert!(
        (r_override["values"][0].as_f64().unwrap() - 38.0).abs() < 1e-4,
        "expected 38.0 with top-level helper override, got {r_override}"
    );

    // 5. Adding an extra explicit `use "extra.ent";` above the bare kernel works alongside
    //    inherited owner-document helpers (`local_mix`, `Pair`).
    let with_extra = format!(
        "use \"extra.ent\";\n{}",
        bare_source.replace("return local_mix(p);", "return local_mix(p) + extra_add();")
    );
    handle(&mut s, &json!({ "op": "publish", "source": with_extra })).unwrap();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r_extra = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // 18 + 5 + 3 = 26.
    assert!(
        (r_extra["values"][0].as_f64().unwrap() - 26.0).abs() < 1e-4,
        "expected 26.0 with extra sibling use + inherited owner helpers, got {r_extra}"
    );

    // 6. Unknown package-qualified call in a bare kernel surfaces a clear package error.
    let bad_pkg = bare_source.replace("return local_mix(p);", "return bogus::missing();");
    let pkg_err = handle(&mut s, &json!({ "op": "publish", "source": bad_pkg })).unwrap_err();
    assert!(
        pkg_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("bogus::missing"),
        "expected package diagnostic, got {pkg_err}"
    );

    // 7. A self-contained `publish` still succeeds even if the owning `.ent` file on disk
    //    currently contains broken syntax.
    std::fs::write(dir.join("kernels/multi.ent"), "fn broken( { !!!").unwrap();
    let self_contained = r#"kernel lib.primary@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 99.0; }
}"#;
    handle(
        &mut s,
        &json!({ "op": "publish", "source": self_contained }),
    )
    .unwrap();
    handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
    let r_recover = handle(
        &mut s,
        &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
    )
    .unwrap();
    // 99 + 3 = 102.
    assert!(
        (r_recover["values"][0].as_f64().unwrap() - 102.0).abs() < 1e-4,
        "expected 102.0 when recovering over broken disk owner, got {r_recover}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
