//! The creation protocol: JSON lines over stdin and stdout.
//!
//! Any agent drives a live session through the operations the CLI and the
//! Player use. The contract is these operations and the session's
//! authority rules.
//!
//! The envelope, and every operation with its fields and answer, are in
//! `docs/PROTOCOL.md`, *Operations*, rendered from [`ops`], which the
//! server checks every request against.
//!
//! Each operation lives in the module for what it may do: [`inspect`]
//! reads the session, [`create`] changes the scene and its Kernels, [`run`]
//! runs them, [`fields`] reads and writes a node's Fields. [`wire`] is the
//! JSON shape of values and results; [`transport`] carries the lines.

#![warn(missing_docs)]

mod answers;
pub mod attention;
mod create;
pub mod envelope;
mod fields;
mod grad;
pub mod help;
mod inspect;
pub mod mcp;
pub mod ops;
pub mod organ;
mod prove;
mod request;
mod run;
mod solve;
mod transport;
mod trial;
mod universe;
pub mod websocket;
mod wire;

use serde_json::{Value as Json, json};

use entelechy_session::Session;

use crate::request::Request;

pub use answers::{Answers, Served};
pub use envelope::{envelope, parse_request};
pub use inspect::{catalog_result_json, parse_catalog_query, verify_target, versions};
pub use run::{evaluation_json, measure_asked, step_for_window, steps_asked};
pub use transport::{Incoming, Reply, listen, serve, stdin_into, stdin_lines};
pub use wire::{
    CONTEXT_FIELDS, context_given, context_of, report_json, trace_json, type_name, value_from_json,
    value_json, words_json, words_text,
};

/// Answers one incoming request; true when the process should end (a
/// `quit` on standard input). A `quit` on a socket closes that connection.
pub fn answer(session: &mut Session, incoming: Incoming) -> bool {
    let (response, quit) = respond_from(session, &incoming);
    incoming.reply.send(response);
    if quit && !incoming.local {
        incoming.reply.send(String::new());
    }
    quit && incoming.local
}

/// Answers as [`respond_line`] does, recording changes as from the
/// request's channel.
pub fn respond_from(session: &mut Session, incoming: &Incoming) -> (String, bool) {
    let before = session.act_for(entelechy_session::Origin::Protocol(incoming.from.clone()));
    let answered = respond_parsed(session, &incoming.parsed);
    session.act_for(before);
    answered
}

/// Answers one request line; the flag says whether it asked to quit.
pub fn respond_line(session: &mut Session, line: &str) -> (String, bool) {
    respond_parsed(session, &parse_request(line))
}

/// Answers one request line with live [`entelechy_session::play::Play`] window
/// context so `attention` probes, crops, and targeting reticles work inside
/// embedded hosts (such as browser WASM FFI) just like `entelechy-player`.
pub fn respond_line_with_play(
    session: &mut Session,
    play: &mut entelechy_session::play::Play,
    view: entelechy_session::play::View,
    displayed: Option<entelechy_kernel::Handle>,
    line: &str,
) -> (String, bool) {
    match parse_request(line) {
        Ok((id, request)) => {
            let op = request.get("op").and_then(Json::as_str);
            if op == Some("attention") {
                let res = ops::check(&request).and_then(|()| {
                    attention::handle_window(session, play, view, displayed, &request)
                });
                return (envelope(&id, res), false);
            }
            let quit = op == Some("quit");
            (envelope(&id, handle(session, &request)), quit)
        }
        Err(error) => (envelope(&Json::Null, Err(error)), false),
    }
}

/// Answers a request line already read ([`parse_request`]).
fn respond_parsed(session: &mut Session, parsed: &Result<(Json, Json), Json>) -> (String, bool) {
    match parsed {
        Ok((id, request)) => {
            let quit = request.get("op").and_then(Json::as_str) == Some("quit");
            (envelope(id, handle(session, request)), quit)
        }
        Err(error) => (envelope(&Json::Null, Err(error.clone())), false),
    }
}

/// The operations that run or read the scene.
const RUNS_THE_SCENE: [&str; 6] = ["evaluate", "read", "write", "trace", "grad", "universe"];

fn mutates_documents(request: &Request) -> bool {
    match request.op() {
        "compose" | "publish" => true,
        "trial" => request.get("commit").and_then(Json::as_bool) == Some(true),
        _ => false,
    }
}

/// Handles one request by the function for the operation it names.
///
/// When the request carries `"universe": "<branch>"`, executes the operation
/// inside that branch's isolated workspace (auto-isolating forked branches on
/// `compose`, `publish`, or committing `trial`) and restores `HEAD` atomically
/// before returning.
pub fn handle(session: &mut Session, request: &Json) -> Result<Json, Json> {
    ops::check(request)?;
    let target_universe = request
        .get("universe")
        .and_then(Json::as_str)
        .map(str::to_owned);
    let request = Request::new(request)?;
    let mutates = mutates_documents(&request);
    if let Some(branch) = target_universe {
        return session
            .with_universe(&branch, mutates, |scoped| handle_inner(scoped, &request))
            .map_err(wire::failure)?;
    }
    let head_to_isolate = mutates
        .then(|| {
            session
                .multiverse_head()
                .and_then(|(b, _, _, _, _)| b.filter(|name| *name != "main").map(str::to_owned))
        })
        .flatten();
    if let Some(head_branch) = head_to_isolate {
        session
            .ensure_branch_isolated(&head_branch)
            .map_err(wire::failure)?;
    }
    handle_inner(session, &request)
}

fn handle_inner(session: &mut Session, request: &Request) -> Result<Json, Json> {
    // What runs or reads the scene is refused while none is loaded,
    // saying why and what to do.
    if RUNS_THE_SCENE.contains(&request.op())
        && let Some(why) = session.why_no_scene()
    {
        // The inline form's example is the smallest whole scene.
        return Err(wire::failure(format!(
            "no scene is loaded: {why}; `compose` one"
        )));
    }
    match request.op() {
        "status" => inspect::status(session),
        "kernels" => inspect::kernels(session),
        "catalog" => inspect::catalog(session, request),
        "kernel" => inspect::kernel(session, request),
        "graph" => inspect::graph(session),
        "document" => inspect::document(session, request),
        "history" => inspect::history(session, request),
        "help" => inspect::help(request),
        "verify" => inspect::verify(request),
        "compose" => create::compose(session, request),
        "trial" => trial::trial(session, request),
        "sync" => create::sync(session),
        "prepare" => create::prepare(session, request),
        "publish" => create::publish(session, request),
        "retire" => create::retire(session, request),
        "param" => create::param(session, request),
        "evaluate" => run::evaluate(session, request),
        "reset" => run::reset(session, request),
        // A window's clock is its own (the Player answers this); a serve's
        // is its caller's.
        "pause" => Err(wire::failure(
            "`pause` holds a window's clock, and here the caller gives the time: `evaluate` with the same `time` holds it, a later one steps it".to_owned(),
        )),
        // Switching scenes over a warm window belongs to the Player.
        "open" => Err(wire::failure(
            "`open` switches the scene of a running `entelechy-player --serve` window; headless `entelechy serve` holds one scene (use `compose` to replace it or `entelechy mcp` with `local: true` to open another)".to_owned(),
        )),
        "read" => fields::read(session, request),
        "snapshot" => fields::snapshot(session, request),
        "restore" => fields::restore(session, request),
        "write" => fields::write(session, request),
        "trace" => fields::trace(session, request),
        "grad" => grad::grad(session, request),
        "universe" => universe::universe(session, request),
        "prove" => prove::prove(session, request),
        "solve" => solve::solve(session, request),
        "pin" => fields::pin(session, request),
        "unpin" => fields::unpin(session, request),
        "attention" => attention::handle_headless(session, request),
        "quit" => Ok(json!({ "bye": true })),
        other => {
            let near = entelechy_language::nearest(other, ops::names());
            Err(json!({
                "message": format!(
                    "unknown op `{other}`; the operations are {}{}",
                    ops::names().join(", "),
                    entelechy_language::suggestion(near)
                ),
                "operations": ops::names(),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::diagnostic_json;
    use entelechy_kernel::Value;

    /// A picture of 8 by 8 texels, the whole scene a request is put to.
    const SCENE: &str = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0); } }\noutput result <- gradient.result;\n";

    /// A session over [`SCENE`], written into a directory of its own.
    fn session(name: &str) -> (std::path::PathBuf, Session) {
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
        let session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        (dir, session)
    }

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
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/PROTOCOL.md");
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
                std::fs::write(&path, format!("{}{table}{}", &text[..start], &text[end..]))
                    .unwrap();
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
            json!(["source", "sources", "expect"]),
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
            refused(json!({ "op": "evaluate", "time": "0" }))
                .contains("`time` is number, not \"0\"")
        );
        assert!(
            refused(json!({ "op": "publish", "source": "x", "expect": "anyy" }))
                .contains("`expect` is \"absent\" | \"any\" | integer")
        );
        assert!(refused(json!({ "op": "read", "format": "jpeg" })).contains(
            "\"png\" | \"rgba32f\" | \"ppm\" | \"wav\" | \"summary\" | \"words\" | \"field\""
        ));
        assert!(
            refused(json!({ "op": "evaluate", "pointer": [1] })).contains("`pointer` is [x, y]")
        );
        assert!(
            refused(json!({ "op": "evaluate", "keys": [65, "B"] }))
                .contains("`keys[1]` is integer")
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
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-warp-{}", std::process::id()));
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
    fn trial_rejects_bad_edits_without_touching_disk_and_commits_clean_ones() {
        let (dir, mut session) = session("trial_gates");
        session.sync();
        // Establish baseline live evaluation.
        handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();
        let disk_before = std::fs::read_to_string(dir.join("scene.esn")).unwrap();

        // 1) Compile error is caught cleanly with zero disk changes.
        let bad_syntax = handle(
            &mut session,
            &json!({
                "op": "trial",
                "text": "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return nope; } }\noutput result <- gradient.result;\n",
                "commit": true
            }),
        )
        .unwrap();
        assert_eq!(bad_syntax["passed"], false);
        assert_eq!(bad_syntax["committed"], false);
        assert_eq!(bad_syntax["written"], false);
        assert_eq!(bad_syntax["gates"][0]["name"], "compile");
        assert_eq!(bad_syntax["gates"][0]["passed"], false);
        assert!(
            bad_syntax["fault"]["message"]
                .as_str()
                .unwrap()
                .contains("nope")
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            disk_before
        );

        // 2) NaN output is rejected by the `finite` gate with automatic element `trace`
        //    even when `commit: true`, leaving disk and live session untouched!
        let nan_scene = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { let bad = if icoord().x == 3 && icoord().y == 2 { 0.0 / 0.0 } else { 0.5 }; return vec4(bad, 0.2, 0.4, 1.0); } }\noutput result <- gradient.result;\n";
        let nan_trial = handle(
            &mut session,
            &json!({
                "op": "trial",
                "text": nan_scene,
                "forbid_nonfinite": true,
                "commit": true
            }),
        )
        .unwrap();
        assert_eq!(nan_trial["passed"], false);
        assert_eq!(nan_trial["committed"], false);
        assert_eq!(nan_trial["written"], false);
        let finite_gate = nan_trial["gates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "finite")
            .unwrap();
        assert_eq!(finite_gate["passed"], false);
        assert_eq!(finite_gate["nonfinite"], 1);
        assert_eq!(nan_trial["trace"]["at"], json!([3, 2, 0]));
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            disk_before
        );

        // 3) Valid edit passes dry-run trial (`commit: false`), computes diff vs baseline,
        //    and leaves disk untouched.
        let bright_scene = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return vec4(1.0, coord().y / 8.0, 0.5, 1.0); } }\noutput result <- gradient.result;\n";
        let dry = handle(
            &mut session,
            &json!({
                "op": "trial",
                "text": bright_scene,
                "steps": 2,
                "include_png": true,
                "commit": false
            }),
        )
        .unwrap();
        assert_eq!(dry["passed"], true);
        assert_eq!(dry["committed"], false);
        assert_eq!(dry["written"], false);
        assert_eq!(dry["steps"], 2);
        assert!(dry["outputs"][0]["diff"]["changed"].as_u64().unwrap() > 0);
        assert!(dry["outputs"][0]["png"].as_str().is_some());
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            disk_before
        );

        // 4) Valid edit with `commit: true` atomically writes and syncs into live session.
        let promoted = handle(
            &mut session,
            &json!({
                "op": "trial",
                "text": bright_scene,
                "commit": true
            }),
        )
        .unwrap();
        assert_eq!(promoted["passed"], true);
        assert_eq!(promoted["committed"], true);
        assert_eq!(promoted["written"], true);
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            bright_scene
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trial_branches_competes_parallel_worlds_and_promotes_winner_atomically() {
        let (dir, mut session) = session("trial_branches");
        let base_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.2 * gain, coord().y / 8.0, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
        std::fs::write(dir.join("scene.esn"), base_scene).unwrap();
        session.sync();
        handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();

        let broken_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return missing_var; } }\noutput result <- gradient.result;\n";
        let nan_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { let v = if icoord().x == 2 && icoord().y == 1 { 0.0 / 0.0 } else { 0.2 }; return vec4(v, 0.2, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
        let subtle_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.25 * gain, coord().y / 8.0, 0.2, 1.0); } }\noutput result <- gradient.result;\n";
        let bold_scene = "param gain: Float = 1.0;\nnode gradient: kernel { requires { field.write; } param gain: Float = 1.0; output result: Image; domain = vec2(8, 8); compute { return vec4(0.45 * gain, coord().y / 8.0, 0.8, 1.0); } }\noutput result <- gradient.result;\n";

        // 1) Four competing branches: compile fail + NaN fail + subtle + bold.
        //    Under `select: "max_diff"` with `commit: true`, `bold` wins and
        //    promotes both its scene document and its parameter override.
        let res = handle(
            &mut session,
            &json!({
                "op": "trial",
                "select": "max_diff",
                "commit": true,
                "branches": [
                    { "name": "broken", "text": broken_scene },
                    { "name": "nan_boom", "text": nan_scene },
                    { "name": "subtle", "text": subtle_scene },
                    { "name": "bold", "text": bold_scene, "params": { "gain": 2.0 } }
                ]
            }),
        )
        .unwrap();
        assert_eq!(res["passed"], true);
        assert_eq!(res["select"], "max_diff");
        assert_eq!(res["winner"], "bold");
        assert_eq!(res["passed_count"], 2);
        assert_eq!(res["failed_count"], 2);
        assert_eq!(res["committed"], true);
        assert_eq!(res["written"], true);
        assert_eq!(res["params"]["gain"], json!(2.0));
        assert!(res["ir_cache"]["memory_hits"].as_u64().is_some());

        let reports = res["branches"].as_array().unwrap();
        assert_eq!(reports.len(), 4);
        assert_eq!(reports[0]["name"], "broken");
        assert_eq!(reports[0]["passed"], false);
        assert_eq!(reports[0]["selected"], false);
        assert_eq!(reports[1]["name"], "nan_boom");
        assert_eq!(reports[1]["passed"], false);
        assert_eq!(reports[1]["trace"]["at"], json!([2, 1, 0]));
        assert_eq!(reports[2]["name"], "subtle");
        assert_eq!(reports[2]["passed"], true);
        assert_eq!(reports[2]["selected"], false);
        assert_eq!(reports[3]["name"], "bold");
        assert_eq!(reports[3]["passed"], true);
        assert_eq!(reports[3]["selected"], true);

        // Live disk + param both reflect the winning branch.
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            bold_scene
        );
        let graph = handle(&mut session, &json!({ "op": "graph" })).unwrap();
        assert_eq!(graph["params"][0]["name"], "gain");
        assert_eq!(graph["params"][0]["value"], json!(2.0));

        // 2) Param-only parallel sweep (no document edits) commits winner param
        //    without writing disk.
        let sweep = handle(
            &mut session,
            &json!({
                "op": "trial",
                "select": "warm",
                "commit": true,
                "branches": [
                    { "name": "cool", "params": { "gain": 0.5 } },
                    { "name": "warm", "params": { "gain": 1.75 } }
                ]
            }),
        )
        .unwrap();
        assert_eq!(sweep["passed"], true);
        assert_eq!(sweep["winner"], "warm");
        assert_eq!(sweep["committed"], true);
        assert_eq!(sweep["written"], false);
        assert_eq!(sweep["params"]["gain"], json!(1.75));
        let graph = handle(&mut session, &json!({ "op": "graph" })).unwrap();
        assert_eq!(graph["params"][0]["value"], json!(1.75));

        // 3) When all branches fail, nothing is committed and live state is untouched.
        let all_bad = handle(
            &mut session,
            &json!({
                "op": "trial",
                "commit": true,
                "branches": [
                    { "name": "a", "text": broken_scene },
                    { "name": "b", "text": nan_scene }
                ]
            }),
        )
        .unwrap();
        assert_eq!(all_bad["passed"], false);
        assert!(all_bad["winner"].is_null());
        assert_eq!(all_bad["committed"], false);
        assert_eq!(all_bad["written"], false);
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            bold_scene
        );

        // 4) Validation errors: duplicate names and unknown `select`.
        let dup = handle(
            &mut session,
            &json!({
                "op": "trial",
                "branches": [
                    { "name": "same", "params": { "gain": 1.0 } },
                    { "name": "same", "params": { "gain": 2.0 } }
                ]
            }),
        );
        assert!(dup.is_err());
        let bad_sel = handle(
            &mut session,
            &json!({
                "op": "trial",
                "select": "nonexistent",
                "branches": [{ "name": "only", "params": { "gain": 1.0 } }]
            }),
        );
        assert!(bad_sel.is_err());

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
    fn multi_file_compose_reports_used_ent_path_on_parse_and_compile_errors() {
        let (dir, mut s) = session("compose-error-path");
        s.sync();

        // Parse error inside a newly composed `use`d `.ent` file must report `broken.ent`, not `scene.esn`.
        let bad_parse = "kernel demo.bad@1 {\n    requires { field.write; }\n    output result: Rows<Int>;\n    compute {\n        let i = element();\n        if i > 1 {\n            if i == 2 { 1 }\n        }\n        return 0;\n    }\n}\n";
        let scene_using =
            "use \"broken.ent\";\nnode n: demo.bad@1 { domain = 4; }\noutput result <- n.result;\n";
        let err = handle(
            &mut s,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "broken.ent", "text": bad_parse },
                    { "text": scene_using }
                ]
            }),
        )
        .unwrap_err();
        assert_eq!(err["written"], false);
        assert_eq!(err["line"], 7, "expected line 7 in broken.ent: {err}");
        assert!(
            err["path"].as_str().unwrap().ends_with("broken.ent"),
            "expected error path to name broken.ent, not scene.esn: {err}"
        );

        // Compile error inside a used `.ent` file must also report `broken.ent`.
        let bad_compile = "kernel demo.bad@1 {\n    requires { field.write; }\n    output result: Rows<Int>;\n    compute {\n        return vec2(1.0, 2.0);\n    }\n}\n";
        let err2 = handle(
            &mut s,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "broken.ent", "text": bad_compile },
                    { "text": scene_using }
                ]
            }),
        )
        .unwrap_err();
        assert_eq!(err2["written"], false);
        assert!(
            err2["path"].as_str().unwrap().ends_with("broken.ent"),
            "expected compile error path to name broken.ent: {err2}"
        );

        // Nested `use` chain (`scene.esn` -> `sub/leaf.ent`) must also resolve `sub/leaf.ent`.
        let scene_nested = "use \"sub/leaf.ent\";\nnode n: demo.bad@1 { domain = 4; }\noutput result <- n.result;\n";
        let err3 = handle(
            &mut s,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "sub/leaf.ent", "text": bad_parse },
                    { "text": scene_nested }
                ]
            }),
        )
        .unwrap_err();
        assert_eq!(err3["written"], false);
        assert_eq!(err3["line"], 7, "expected line 7 in sub/leaf.ent: {err3}");
        assert!(
            err3["path"].as_str().unwrap().ends_with("leaf.ent"),
            "expected nested use error path to name leaf.ent: {err3}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn document_list_and_all_snapshot_detects_and_folds_in_memory_published_kernels() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-doc-snapshot-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kernels")).unwrap();
        std::fs::create_dir_all(dir.join("tests")).unwrap();
        std::fs::write(
            dir.join("kernels/paint.ent"),
            "kernel demo.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.2, 0.3, 0.4, 1.0); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            "use \"kernels/paint.ent\";\nnode pic: demo.paint@1 { domain = vec2(4, 4); }\noutput result <- pic.result;\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("tests/smoke.replay"),
            "scene ../scene.esn\nframe 0.0\nexpect 0 0 = 0.2 0.3 0.4 0.02\n",
        )
        .unwrap();

        let mut s = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        s.sync();

        let listed = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
        assert_eq!(listed["memory_backed"], false);
        assert_eq!(listed["root_relative"], "scene.esn");
        let paths: Vec<&str> = listed["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["path"].as_str().unwrap())
            .collect();
        assert_eq!(
            paths,
            vec!["scene.esn", "kernels/paint.ent", "tests/smoke.replay"]
        );
        assert!(listed["in_memory_kernels"].as_array().unwrap().is_empty());

        // Hot-swap `demo.paint@1` purely in memory via `publish`.
        let patched = "kernel demo.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.9, 0.1, 0.1, 1.0); }\n}";
        let _ = handle(&mut s, &json!({ "op": "publish", "source": patched })).unwrap();

        let listed2 = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
        let mem = listed2["in_memory_kernels"].as_array().unwrap();
        assert_eq!(mem.len(), 1);
        assert_eq!(mem[0]["id"], "demo.paint@1");
        assert_eq!(mem[0]["owner"], "kernels/paint.ent");

        // `all: true` + `include_published: true` folds the live kernel into `kernels/paint.ent`.
        let snap = handle(
            &mut s,
            &json!({ "op": "document", "all": true, "include_published": true }),
        )
        .unwrap();
        assert_eq!(snap["folded_kernels"], json!(["demo.paint@1"]));
        assert!(snap["in_memory_kernels"].as_array().unwrap().is_empty());
        let paint_doc = snap["documents"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["path"] == "kernels/paint.ent")
            .unwrap();
        assert!(
            paint_doc["text"]
                .as_str()
                .unwrap()
                .contains("vec4(0.9, 0.1, 0.1, 1.0)"),
            "expected folded publish body: {paint_doc}"
        );

        // Verify a `Kept` in-memory session reports `memory_backed: true`.
        let base = std::sync::Arc::new(entelechy_session::Disk::default());
        let kept = std::sync::Arc::new(entelechy_session::Kept::new(base));
        let stage_scene = std::path::PathBuf::from("__stage_test__/scene.esn");
        use entelechy_session::Store;
        kept.write(
            &stage_scene,
            b"kernel m.k@1 {\n requires { field.write; }\n output result: Rows<Int>;\n compute { return 7; }\n}\nnode n: m.k@1 { domain = 1; }\noutput result <- n.result;\n",
        )
        .unwrap();
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut mem_session = Session::open_in(kept, &stage_scene, None, runtime);
        mem_session.sync();
        let mem_list =
            handle(&mut mem_session, &json!({ "op": "document", "list": true })).unwrap();
        assert_eq!(mem_list["memory_backed"], true);
        assert_eq!(mem_list["root_relative"], "scene.esn");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn organ_archive_overlay_composes_declared_text_inputs_and_resets_state() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-organ-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let archive_path = dir.join("sculpt_lab.json");
        let archive = json!({
            "id": "sculpt_lab",
            "title": "Sculpt Lab",
            "scene": "work/scene.esn",
            "window": [64, 48],
            "editable_defaults": {
                "work/recipe.cad": "A"
            },
            "files": {
                "work/scene.esn": concat!(
                    "use \"kernels/draw.ent\";\n",
                    "input recipe: Rows<Int> = bytes \"recipe.cad\";\n",
                    "input tag: Rows<Int> = bytes \"assets/tag.bin\";\n",
                    "kernel lab.tick0@1 {\n",
                    "    requires { field.write; }\n",
                    "    output result: Rows<Int>;\n",
                    "    compute { return 0; }\n",
                    "}\n",
                    "kernel lab.tick@1 {\n",
                    "    requires { field.read; field.write; }\n",
                    "    input prev: Rows<Int>;\n",
                    "    output result: Rows<Int>;\n",
                    "    compute { return at(prev, 0) + 1; }\n",
                    "}\n",
                    "node t0: lab.tick0@1 { domain = 1; }\n",
                    "node tick: lab.tick@1 { prev <~ tick.result from t0.result; domain = 1; }\n",
                    "node out: lab.draw@1 { recipe <- recipe; tag <- tag; tick <- tick.result; domain = 1; }\n",
                    "output result <- out.result;\n",
                ),
                "work/kernels/draw.ent": concat!(
                    "kernel lab.draw@1 {\n",
                    "    requires { field.read; field.write; }\n",
                    "    input recipe: Rows<Int>;\n",
                    "    input tag: Rows<Int>;\n",
                    "    input tick: Rows<Int>;\n",
                    "    output result: Rows<Int>;\n",
                    "    compute { return at(recipe, 0) + at(tag, 0) + at(tick, 0); }\n",
                    "}\n",
                ),
                "work/recipe.cad": "A",
                "work/assets/tag.bin": { "base64": "AQID" }
            }
        });
        std::fs::write(
            &archive_path,
            serde_json::to_string_pretty(&archive).unwrap(),
        )
        .unwrap();

        let discovered = crate::organ::discover_organs(std::slice::from_ref(&dir));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].id, "sculpt_lab");
        assert_eq!(discovered[0].title, "Sculpt Lab");
        assert_eq!(discovered[0].base_files_count, 4);
        assert_eq!(discovered[0].window, Some((64, 48)));
        assert_eq!(discovered[0].editable_defaults, vec!["recipe.cad"]);

        let base_store: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let prepared =
            crate::organ::prepare_organ("sculpt_lab", std::slice::from_ref(&dir), base_store)
                .unwrap();
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut s = Session::open_in(prepared.store, &prepared.scene, None, runtime);
        s.set_organ_info(Some(prepared.info));
        s.restrict_reads().unwrap();
        s.sync();

        let st = handle(&mut s, &json!({ "op": "status" })).unwrap();
        assert_eq!(st["loaded"], true);
        assert_eq!(st["organ"]["id"], "sculpt_lab");
        assert_eq!(st["organ"]["base_files_count"], 4);
        assert_eq!(st["organ"]["editable_defaults"], json!(["recipe.cad"]));
        assert_eq!(st["organ"]["overlay_files"], json!(["recipe.cad"]));

        // `document({ list: true })` hides read-only base code docs while surfacing editable inputs.
        let listed = handle(&mut s, &json!({ "op": "document", "list": true })).unwrap();
        assert!(
            listed["documents"].as_array().unwrap().is_empty(),
            "base code docs should stay out of overlay list: {listed}"
        );
        let editable = listed["editable_inputs"].as_array().unwrap();
        assert_eq!(editable.len(), 1);
        assert_eq!(editable[0]["path"], "recipe.cad");

        // Read declared data input directly via `document({ path })`.
        let doc = handle(&mut s, &json!({ "op": "document", "path": "recipe.cad" })).unwrap();
        assert_eq!(doc["text"], "A");

        // Advance 2 warp steps + 1 full evaluate: 'A' (65) + tag[0] (1) + tick (3) = 69.
        let _ = handle(
            &mut s,
            &json!({ "op": "evaluate", "steps": 2, "dt": 0.016 }),
        )
        .unwrap();
        let _ = handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
        let before = handle(
            &mut s,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        assert_eq!(before["values"][0], 69);

        // Compose the declared `.cad` text input in the overlay and atomically reset `<~` state!
        let composed = handle(
            &mut s,
            &json!({ "op": "compose", "path": "recipe.cad", "text": "Z", "reset": true }),
        )
        .unwrap();
        assert_eq!(composed["reset"], true);
        let _ = handle(&mut s, &json!({ "op": "evaluate" })).unwrap();
        let after = handle(
            &mut s,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        // 'Z' (90) + tag[0] (1) + tick (1, reset!) = 92.
        assert_eq!(after["values"][0], 92);

        // Undeclared text files and binary asset extensions remain refused.
        assert!(
            handle(
                &mut s,
                &json!({ "op": "compose", "path": "undeclared.txt", "text": "no" })
            )
            .is_err()
        );
        assert!(
            handle(
                &mut s,
                &json!({ "op": "compose", "path": "assets/tag.bin", "text": "no" })
            )
            .is_err()
        );

        // Verify `decode_archive_files` strips `work/` and decodes binary base64 cleanly.
        let decoded = crate::organ::decode_archive_files(&archive_path).unwrap();
        assert!(decoded.scene_subdir.as_os_str().is_empty());
        assert_eq!(decoded.files.len(), 4);
        assert!(
            decoded
                .files
                .iter()
                .any(|(p, _)| p == std::path::Path::new("scene.esn"))
        );
        assert_eq!(
            decoded
                .files
                .iter()
                .find(|(p, _)| p == std::path::Path::new("assets/tag.bin"))
                .unwrap()
                .1,
            vec![1, 2, 3]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_describing_organs_expose_guide_and_seed_prelinked_ir_packs() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-organ-self-describing-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_organ = dir.join("forge_lab");
        std::fs::create_dir_all(&dir_organ).unwrap();
        let scene_text = concat!(
            "kernel forge.pulse@1 {\n",
            "    requires { field.write; }\n",
            "    output result: Rows<Float>;\n",
            "    compute { return 42.0; }\n",
            "}\n",
            "node p: forge.pulse@1 { domain = 4; }\n",
            "output result <- p.result;\n",
        );
        std::fs::write(dir_organ.join("scene.esn"), scene_text).unwrap();
        std::fs::write(
            dir_organ.join("ORGAN.md"),
            "# Forge Lab\n\nEdit `recipe.txt` or tweak params to sculpt live.\n",
        )
        .unwrap();

        // 1) Open once to compile and export a deterministic pre-linked `organ.ir` pack.
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let disk: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let mut seed_session = Session::open_in(disk, &dir_organ.join("scene.esn"), None, runtime);
        seed_session.sync();
        let (pack_bytes, pack_count) = seed_session.export_ir_pack();
        assert_eq!(pack_count, 1);
        assert!(!pack_bytes.is_empty());
        std::fs::write(dir_organ.join("organ.ir"), &pack_bytes).unwrap();

        // 2) Also write a portable `.json` organ archive carrying both `guide` and `ir_cache`.
        let archive_path = dir.join("packed_forge.json");
        let archive = json!({
            "id": "packed_forge",
            "title": "Packed Forge",
            "scene": "scene.esn",
            "guide": "Use `compose` on `scene.esn` to sculpt meshes in 60 FPS.",
            "ir_cache": entelechy_formats::base64::base64(&pack_bytes),
            "files": {
                "scene.esn": scene_text
            }
        });
        std::fs::write(
            &archive_path,
            serde_json::to_string_pretty(&archive).unwrap(),
        )
        .unwrap();

        // 3) Discovery reports `has_guide`, `guide_summary`, and `has_ir_cache` for both.
        let discovered = crate::organ::discover_organs(std::slice::from_ref(&dir));
        assert_eq!(discovered.len(), 2);
        let dir_item = discovered.iter().find(|o| o.id == "forge_lab").unwrap();
        assert!(dir_item.guide.as_deref().unwrap().contains("Forge Lab"));
        assert!(dir_item.has_ir_cache);
        let dir_json = dir_item.to_json();
        assert_eq!(dir_json["has_guide"], true);
        assert_eq!(dir_json["has_ir_cache"], true);
        assert!(
            dir_json["guide_summary"]
                .as_str()
                .unwrap()
                .contains("Edit `recipe.txt`")
        );

        let arc_item = discovered.iter().find(|o| o.id == "packed_forge").unwrap();
        assert!(arc_item.has_ir_cache);
        assert_eq!(arc_item.to_json()["has_guide"], true);

        // 4) Mounting the packed archive seeds the IR cache and surfaces `guide` + `seeded_ir_modules` in `status`.
        let base_store: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let prepared =
            crate::organ::prepare_organ("packed_forge", std::slice::from_ref(&dir), base_store)
                .unwrap();
        assert_eq!(prepared.info.seeded_ir_modules, 1);
        assert!(prepared.info.guide.as_deref().unwrap().contains("60 FPS"));
        let rt2 = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut mounted = Session::open_in(prepared.store, &prepared.scene, None, rt2);
        mounted.set_organ_info(Some(prepared.info));
        mounted.sync();
        let st = handle(&mut mounted, &json!({ "op": "status" })).unwrap();
        assert_eq!(st["organ"]["seeded_ir_modules"], 1);
        assert!(
            st["organ"]["guide"]
                .as_str()
                .unwrap()
                .contains("sculpt meshes")
        );
        assert!(st["ir_cache"]["entries"].as_u64().unwrap() >= 1);
        assert!(st["ir_cache"]["pack_seeded"].as_u64().unwrap() >= 1);

        // 5) Corrupt `organ.ir` bytes degrade gracefully (zero seeded modules, scene still mounts).
        std::fs::write(dir_organ.join("organ.ir"), b"corrupt-ir-bytes").unwrap();
        let base_store2: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let prep_dir =
            crate::organ::prepare_organ("forge_lab", std::slice::from_ref(&dir), base_store2)
                .unwrap();
        assert_eq!(prep_dir.info.seeded_ir_modules, 0);
        assert!(prep_dir.info.guide.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn portable_ir_cache_hits_across_different_directories_with_imported_helpers() {
        let root = std::env::temp_dir().join(format!(
            "entelechy-protocol-portable-ir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let dir_a = root.join("place_alpha");
        let dir_b = root.join("place_beta");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let helper = "struct Gain { k: Float; }\nfn boost(x: Float, g: Gain) -> Float { return x * g.k + 1.0; }\n";
        let scene = "use \"helpers.ent\";\nkernel portable.test@1 {\n    requires { field.write; }\n    output result: Rows<Float>;\n    compute { return boost(float(element()), Gain { k: 3.0 }); }\n}\nnode p: portable.test@1 { domain = 4; }\noutput result <- p.result;\n";
        for d in [&dir_a, &dir_b] {
            std::fs::write(d.join("helpers.ent"), helper).unwrap();
            std::fs::write(d.join("scene.esn"), scene).unwrap();
        }

        let disk_a: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let rt_a = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut sess_a = Session::open_in(disk_a, &dir_a.join("scene.esn"), None, rt_a);
        sess_a.sync();
        let (pack_a, count_a) = sess_a.export_ir_pack();
        assert_eq!(count_a, 1);

        let disk_b: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let rt_b = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut sess_b = Session::open_in(disk_b, &dir_b.join("scene.esn"), None, rt_b);
        sess_b.sync();
        let (pack_b, count_b) = sess_b.export_ir_pack();
        assert_eq!(count_b, 1);
        assert_eq!(
            pack_a, pack_b,
            "identical kernels with imported helpers in different directories must produce the exact same content-addressed IR cache digest and pack bytes"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn organ_rejects_unsafe_id_and_scene_paths() {
        let root = std::env::temp_dir().join(format!(
            "entelechy-protocol-organ-safety-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Archive with path-traversal `id` must be refused before mounting.
        let bad_archive = root.join("bad.json");
        std::fs::write(
            &bad_archive,
            r#"{"id":"../../escape","scene":"scene.esn","files":{"scene.esn":"output r <- a.r;"}}"#,
        )
        .unwrap();
        let base: std::sync::Arc<dyn entelechy_session::Store> =
            std::sync::Arc::new(entelechy_session::Disk::default());
        let err = organ::prepare_organ(
            bad_archive.to_str().unwrap(),
            &[],
            std::sync::Arc::clone(&base),
        )
        .err()
        .expect("traversal id must fail");
        assert!(err.contains("unsafe organ id"), "unexpected error: {err}");

        // Directory manifest with path-traversal `scene` must also be refused.
        let bad_dir = root.join("bad_dir");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(
            bad_dir.join("organ.json"),
            r#"{"id":"ok_id","scene":"../../outside.esn"}"#,
        )
        .unwrap();
        let err = organ::prepare_organ(bad_dir.to_str().unwrap(), &[], base)
            .err()
            .expect("traversal scene must fail");
        assert!(
            err.contains("unsafe organ scene path"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn grad_computes_exact_param_field_and_pixel_gradients_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-grad-exact-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let scene_src = r#"
struct Loss { sum: Float; count: Int; }

param gain: Float = 2.0;
param tint: Vec3 = vec3(0.5, 1.0, 0.25);
param mode: Int = 1;

kernel grad_test.base@1 {
    requires { field.write; }
    output result: Image;
    compute {
        let c = coord();
        return vec4((c.x + 1.0) / 8.0, (c.y + 1.0) / 8.0, 0.25, 1.0);
    }
}

kernel grad_test.shade@1 {
    requires { field.read; field.write; time.read; }
    input base: Image;
    param gain: Float = 1.0;
    param tint: Vec3 = vec3(1.0, 1.0, 1.0);
    param bias: Float = 0.25;
    param mode: Int = 0;
    output result: Image;
    compute {
        let b = sample(base);
        let t = time();
        let r = b.x * gain * tint.x + bias + 0.1 * t;
        let g = b.y * gain * tint.y;
        let bl = b.z * gain * tint.z;
        return vec4(r, g, bl, 1.0);
    }
}

kernel grad_test.loss@1 {
    requires { field.read; field.write; }
    input img: Image;
    output result: Loss;
    compute over img {
        let p = sample(img);
        let err = p.x - 0.5;
        return Loss { sum: err * err, count: 1 };
    }
    merge(a, b) {
        return Loss { sum: a.sum + b.sum, count: a.count + b.count };
    }
}

node base: grad_test.base@1 { domain = vec2(8, 8); }
node shaded: grad_test.shade@1 {
    base <- base.result;
    gain = gain;
    tint = tint;
    mode = mode;
}
node loss: grad_test.loss@1 { img <- shaded.result; }

output loss <- loss.result;
output shaded <- shaded.result;
"#;
        let path = dir.join("scene.esn");
        std::fs::write(&path, scene_src).unwrap();
        let mut session = Session::open(&path, None, entelechy_session::DEFAULT_BUDGET_WORDS);
        session.sync();

        // 1. Fresh scene before any `evaluate`: omitted `wrt` differentiates all
        //    float graph params (`gain`, `tint`, skipping discrete `mode`), and
        //    omitted `field` automatically seeds `sum` (skipping discrete `count`).
        let g_loss = handle(&mut session, &json!({ "op": "grad", "output": "loss" }))
            .expect("grad on fresh scene");
        assert!(g_loss["params"].get("mode").is_none());
        let expected_loss_val: f64 = (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .map(|(x, _y)| {
                let bx = (x as f64 + 1.0) / 8.0;
                let r = bx * 2.0 * 0.5 + 0.25;
                (r - 0.5) * (r - 0.5)
            })
            .sum();
        let expected_dgain: f64 = (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .map(|(x, _y)| {
                let bx = (x as f64 + 1.0) / 8.0;
                let r = bx * 2.0 * 0.5 + 0.25;
                2.0 * (r - 0.5) * bx * 0.5
            })
            .sum();
        let expected_dtint_x: f64 = (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .map(|(x, _y)| {
                let bx = (x as f64 + 1.0) / 8.0;
                let r = bx * 2.0 * 0.5 + 0.25;
                2.0 * (r - 0.5) * bx * 2.0
            })
            .sum();
        assert!(
            (g_loss["value"].as_f64().unwrap() - expected_loss_val).abs() < 1e-4,
            "loss value mismatch: {g_loss}"
        );
        assert!(
            (g_loss["params"]["gain"].as_f64().unwrap() - expected_dgain).abs() < 1e-3,
            "dloss/dgain mismatch: {g_loss}"
        );
        let dtint = g_loss["params"]["tint"].as_array().unwrap();
        assert!((dtint[0].as_f64().unwrap() - expected_dtint_x).abs() < 1e-3);
        assert!(dtint[1].as_f64().unwrap().abs() < 1e-5);
        assert!(dtint[2].as_f64().unwrap().abs() < 1e-5);

        // 2. Single-pixel channel gradient (`at: [3, 5], field: "r", weight: 0.5`)
        //    including `node_param` and upstream Field gradient (`node:base`).
        let bx = 4.0 / 8.0; // (3 + 1) / 8
        let g_pix = handle(
            &mut session,
            &json!({
                "op": "grad",
                "output": "shaded",
                "at": [3, 5],
                "field": "r",
                "weight": 0.5,
                "wrt": ["gain", "tint", "node_param:shaded.bias", "node:base"],
                "from": 5 * 8 + 3,
                "count": 1
            }),
        )
        .expect("single pixel grad");
        let expected_val = 0.5 * (bx * 2.0 * 0.5 + 0.25);
        assert!(
            (g_pix["value"].as_f64().unwrap() - expected_val).abs() < 1e-5,
            "pixel value mismatch: {g_pix}"
        );
        assert!((g_pix["params"]["gain"].as_f64().unwrap() - 0.5 * bx * 0.5).abs() < 1e-5);
        assert!((g_pix["params"]["tint"][0].as_f64().unwrap() - 0.5 * bx * 2.0).abs() < 1e-5);
        assert!((g_pix["params"]["shaded.bias"].as_f64().unwrap() - 0.5).abs() < 1e-5);
        // Upstream `base` gradient at pixel (3, 5): d(0.5 * r) / d(base.x) = 0.5 * gain * tint.x = 0.5.
        let base_grad = &g_pix["fields"]["node:base.result"];
        assert_eq!(base_grad["from"], 5 * 8 + 3);
        let base_elem = base_grad["values"][0].as_array().unwrap();
        assert!((base_elem[0].as_f64().unwrap() - 0.5).abs() < 1e-5);
        assert!(base_elem[1].as_f64().unwrap().abs() < 1e-5);

        // 3. Evaluate at `time = 0.0`, then call `grad` at `time = 3.0`: must NOT
        //    reuse stale `time = 0.0` cached primals!
        handle(&mut session, &json!({ "op": "evaluate", "time": 0.0 })).unwrap();
        let st_before = handle(&mut session, &json!({ "op": "status" })).unwrap();
        let mem_before = st_before["memory"]["used"].as_u64().unwrap();
        let fields_before = st_before["memory"]["fields"].as_u64().unwrap();
        let g_t3 = handle(
            &mut session,
            &json!({
                "op": "grad",
                "output": "shaded",
                "at": [3, 5],
                "field": "r",
                "time": 3.0,
                "wrt": ["gain", "node:base"],
                "format": "words"
            }),
        )
        .expect("grad at time=3.0");
        let expected_r_t3 = bx * 2.0 * 0.5 + 0.25 + 0.3;
        assert!(
            (g_t3["value"].as_f64().unwrap() - expected_r_t3).abs() < 1e-5,
            "grad must reflect new context time: {g_t3}"
        );
        assert_eq!(g_t3["fields"]["node:base.result"]["format"], "words");
        assert!(g_t3["fields"]["node:base.result"]["data"].is_string());

        // Memory and handle count must not leak across repeated `grad` calls.
        let st_after = handle(&mut session, &json!({ "op": "status" })).unwrap();
        let mem_after = st_after["memory"]["used"].as_u64().unwrap();
        let fields_after = st_after["memory"]["fields"].as_u64().unwrap();
        assert_eq!(
            mem_before, mem_after,
            "grad must release every temporary and gradient Field handle"
        );
        assert_eq!(
            fields_before, fields_after,
            "grad must not leak Field handle count"
        );

        // 4. Hot-reload `grad_test.shade@1` via `publish` and immediately call
        //    `grad` without calling `evaluate`: VJP cache must recompile for the
        //    new generation!
        let new_shade = r#"
kernel grad_test.shade@1 {
    requires { field.read; field.write; time.read; }
    input base: Image;
    param gain: Float = 1.0;
    param tint: Vec3 = vec3(1.0, 1.0, 1.0);
    param bias: Float = 0.25;
    param mode: Int = 0;
    output result: Image;
    compute {
        let b = sample(base);
        let t = time();
        let r = 3.0 * b.x * gain * tint.x + bias + 0.1 * t;
        let g = b.y * gain * tint.y;
        let bl = b.z * gain * tint.z;
        return vec4(r, g, bl, 1.0);
    }
}
"#;
        handle(
            &mut session,
            &json!({ "op": "publish", "source": new_shade }),
        )
        .unwrap();
        let g_hot = handle(
            &mut session,
            &json!({
                "op": "grad",
                "output": "shaded",
                "at": [3, 5],
                "field": "r",
                "time": 0.0,
                "wrt": ["gain"]
            }),
        )
        .expect("grad after hot-reload");
        assert!(
            (g_hot["params"]["gain"].as_f64().unwrap() - 3.0 * bx * 0.5).abs() < 1e-5,
            "hot-reloaded kernel must produce updated derivative immediately: {g_hot}"
        );

        // 5. Crisp refusal diagnostics.
        assert!(
            handle(
                &mut session,
                &json!({ "op": "grad", "output": "loss", "field": "count" })
            )
            .unwrap_err()["message"]
                .as_str()
                .unwrap()
                .contains("discrete")
        );
        assert!(
            handle(
                &mut session,
                &json!({ "op": "grad", "output": "shaded", "at": [99, 0] })
            )
            .unwrap_err()["message"]
                .as_str()
                .unwrap()
                .contains("outside")
        );
        assert!(
            handle(
                &mut session,
                &json!({ "op": "grad", "output": "loss", "wrt": ["base"] })
            )
            .unwrap_err()["message"]
                .as_str()
                .unwrap()
                .contains("node:base")
        );
        assert!(
            handle(
                &mut session,
                &json!({ "op": "grad", "output": "loss", "wrt": [] })
            )
            .unwrap_err()["message"]
                .as_str()
                .unwrap()
                .contains("at least one")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grad_drives_end_to_end_inverse_solving_loop_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-grad-inverse-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Inverse-rendering scene: optimize `(light_pos, intensity)` through the
        // Creation Protocol alone (`grad` -> `param`) so a rendered 8x8 spotlight
        // matches a hidden target spotlight `(0.72, 0.28), intensity = 0.85`,
        // while verifying committed `<~` state is never mutated by `grad`.
        let scene_src = r#"
param light_pos: Vec2 = vec2(0.20, 0.80);
param intensity: Float = 0.20;

kernel inv.init_tick@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.0; }
}

kernel inv.tick@1 {
    requires { field.read; field.write; }
    input prev: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(prev) + 1.0; }
}

kernel inv.render@1 {
    requires { field.write; }
    param light_pos: Vec2 = vec2(0.5, 0.5);
    param intensity: Float = 1.0;
    output result: Grid<Float>;
    compute {
        let uv = (coord() + vec2(0.5, 0.5)) / 8.0;
        let d = uv - light_pos;
        let d2 = d.x * d.x + d.y * d.y;
        return intensity * exp(-4.0 * d2);
    }
}

kernel inv.target@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let uv = (coord() + vec2(0.5, 0.5)) / 8.0;
        let d = uv - vec2(0.72, 0.28);
        let d2 = d.x * d.x + d.y * d.y;
        return 0.85 * exp(-4.0 * d2);
    }
}

kernel inv.mse@1 {
    requires { field.read; field.write; }
    input pred: Grid<Float>;
    input target: Grid<Float>;
    output result: Float;
    compute over pred {
        let diff = sample(pred) - sample(target);
        return diff * diff / 64.0;
    }
    merge(a, b) { return a + b; }
}

node tick_init: inv.init_tick@1 { domain = 1; }
node ticks: inv.tick@1 { prev <~ ticks.result from tick_init.result; }
node rendered: inv.render@1 {
    domain = vec2(8, 8);
    light_pos = light_pos;
    intensity = intensity;
}
node target: inv.target@1 { domain = vec2(8, 8); }
node loss: inv.mse@1 {
    pred <- rendered.result;
    target <- target.result;
}

output loss <- loss.result;
output ticks <- ticks.result;
"#;
        let path = dir.join("scene.esn");
        std::fs::write(&path, scene_src).unwrap();
        let mut session = Session::open(&path, None, entelechy_session::DEFAULT_BUDGET_WORDS);
        session.sync();

        // Commit 1 frame so `ticks` holds committed state `1.0`.
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let tick_before = handle(
            &mut session,
            &json!({ "op": "read", "output": "ticks", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert_eq!(tick_before, 1.0);

        // Pure client-side Adam loop driven ONLY by `{ "op": "grad" }` and `{ "op": "param" }`.
        let mut lp = [0.20f64, 0.80f64];
        let mut intensity = 0.20f64;
        let mut m = [0.0f64; 3];
        let mut v = [0.0f64; 3];
        let lr = 0.05f64;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8f64;

        let mut initial_loss = None;
        let mut final_loss = f64::INFINITY;

        for step in 1..=90 {
            let reply = handle(&mut session, &json!({ "op": "grad", "output": "loss" }))
                .expect("grad step");
            let loss_val = reply["value"].as_f64().unwrap();
            if initial_loss.is_none() {
                initial_loss = Some(loss_val);
            }
            final_loss = loss_val;

            let g_lp = reply["params"]["light_pos"].as_array().unwrap();
            let g_int = reply["params"]["intensity"].as_f64().unwrap();
            let g = [g_lp[0].as_f64().unwrap(), g_lp[1].as_f64().unwrap(), g_int];
            let mut theta = [lp[0], lp[1], intensity];

            let b1_t = 1.0 - b1.powi(step);
            let b2_t = 1.0 - b2.powi(step);
            for i in 0..3 {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                let m_hat = m[i] / b1_t;
                let v_hat = v[i] / b2_t;
                theta[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
            lp = [theta[0], theta[1]];
            intensity = theta[2];

            handle(
                &mut session,
                &json!({
                    "op": "param",
                    "values": {
                        "light_pos": [lp[0], lp[1]],
                        "intensity": intensity
                    }
                }),
            )
            .expect("param update");
        }

        let start = initial_loss.unwrap();
        assert!(start > 0.05, "expected nontrivial initial MSE, got {start}");
        assert!(
            final_loss < start * 1e-3,
            "protocol grad inverse-solving must drop MSE by >99.9%: start={start}, final={final_loss}, lp={lp:?}, intensity={intensity}"
        );
        assert!(
            (lp[0] - 0.72).abs() < 0.01 && (lp[1] - 0.28).abs() < 0.01,
            "recovered light_pos must match (0.72, 0.28), got {lp:?}"
        );
        assert!(
            (intensity - 0.85).abs() < 0.01,
            "recovered intensity must match 0.85, got {intensity}"
        );

        // Committed `<~` state must be untouched after 60 `grad` calls!
        let tick_after = handle(
            &mut session,
            &json!({ "op": "read", "output": "ticks", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert_eq!(
            tick_after, 1.0,
            "`grad` must never mutate committed `<~` state"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Peak 1 (`op: "grad"`) + Peak 2 (`op: "universe"`): parallel Darwinian
    /// evolution over a non-convex double-well landscape where a single
    /// gradient-descent trajectory gets trapped in a false local minimum,
    /// while 4 CoW-forked parallel universes explore both basins via `grad`
    /// and atomically merge the global optimum back into `main`.
    #[test]
    fn multiverse_darwinian_evolution_combines_grad_and_universe_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-multiverse-darwin-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Double-well objective:
        //   L(x, y) = 0.05 * (x^2 - 4)^2 + 0.5 * x + (y - 1)^2
        // False local minimum near x ~ +1.87 (L ~ +0.94);
        // True global minimum near x ~ -2.12 (L ~ -1.03, y = 1.0).
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            r#"
kernel well.init@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.0; }
}

kernel well.counter@1 {
    requires { field.read; field.write; }
    input prev: Rows<Float>;
    output result: Rows<Float>;
    compute { return sample(prev) + 1.0; }
}

kernel well.loss@1 {
    requires { field.write; }
    param x: Float = 0.5;
    param y: Float = 0.0;
    output result: Rows<Float>;
    compute {
        let q = x * x - 4.0;
        let dy = y - 1.0;
        return 0.05 * q * q + 0.5 * x + dy * dy;
    }
}

param x: Float = 0.5;
param y: Float = 0.0;

node c0: well.init@1 { domain = 4; }
node counter: well.counter@1 {
    prev <~ counter.result from c0.result;
    domain = 4;
}
node loss: well.loss@1 {
    x = x;
    y = y;
    domain = 1;
}

output loss <- loss.result;
output ticks <- counter.result;
"#,
        )
        .unwrap();

        let mut session = entelechy_session::Session::open(&scene_path, None, 1 << 20);
        session.sync();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

        // Verify `kernels` exposes semantic `IrHash` and `status` exposes `prepared_cache`.
        let kernels_reply = handle(&mut session, &json!({ "op": "kernels" })).unwrap();
        let kernel_list = kernels_reply["kernels"].as_array().unwrap();
        let user_kernels: Vec<&Json> = kernel_list
            .iter()
            .filter(|k| k["generation"].as_u64() != Some(0))
            .collect();
        assert_eq!(user_kernels.len(), 3);
        assert!(
            user_kernels
                .iter()
                .all(|k| { k["semantic_hash"].as_str().is_some_and(|h| h.len() == 64) }),
            "every published non-native kernel must expose a 64-char semantic_hash: {kernels_reply}"
        );

        // Fork 4 parallel universes exploring distinct basins in zero-copy CoW.
        let seeds: [(&str, f64, f64); 4] = [
            ("basin_neg", -3.0, -1.5),
            ("basin_mid_neg", -0.5, 2.5),
            ("basin_mid_pos", 0.5, -0.5),
            ("basin_pos", 3.0, 2.0),
        ];
        for (name, sx, sy) in seeds {
            let forked = handle(
                &mut session,
                &json!({
                    "op": "universe",
                    "action": "fork",
                    "name": name,
                    "from": "main",
                    "params": { "x": sx, "y": sy }
                }),
            )
            .unwrap();
            assert_eq!(forked["branch"], name);
        }

        // Run reverse-mode `grad` descent inside each parallel universe!
        let mut results: Vec<(&str, f64, f64, f64)> = Vec::new();
        for (name, mut px, mut py) in seeds {
            handle(
                &mut session,
                &json!({ "op": "universe", "action": "checkout", "target": name }),
            )
            .unwrap();
            let mut last_val = f64::INFINITY;
            for _ in 0..25 {
                let g = handle(
                    &mut session,
                    &json!({ "op": "grad", "output": "loss", "wrt": ["x", "y"] }),
                )
                .unwrap();
                last_val = g["value"].as_f64().unwrap();
                let gx = g["params"]["x"].as_f64().unwrap();
                let gy = g["params"]["y"].as_f64().unwrap();
                px -= 0.15 * gx;
                py -= 0.25 * gy;
                handle(
                    &mut session,
                    &json!({ "op": "param", "values": { "x": px, "y": py } }),
                )
                .unwrap();
            }
            handle(
                &mut session,
                &json!({ "op": "universe", "action": "commit", "label": format!("converged_{name}") }),
            )
            .unwrap();
            results.push((name, last_val, px, py));
        }

        // Verify `basin_pos` got trapped in the false local minimum (loss > +0.8),
        // while `basin_neg` discovered the true global minimum (loss < -0.95)!
        let pos = results.iter().find(|r| r.0 == "basin_pos").unwrap();
        assert!(
            pos.1 > 0.8 && pos.2 > 1.5,
            "basin_pos should be trapped in false local min: {pos:?}"
        );
        let winner = results.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        assert!(
            winner.1 < -0.95 && winner.2 < -1.8 && (winner.3 - 1.0).abs() < 0.05,
            "winning universe must reach global minimum near (-2.1, 1.0): {results:?}"
        );

        // Atomically merge the winning reality back into `main` and check it out.
        let merged = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "merge",
                "from": winner.0,
                "into": "main",
                "checkout": true
            }),
        )
        .unwrap();
        assert!(merged["universe"]["merged_from"].is_string());

        // Evaluate `main` and confirm live reality now holds the global minimum!
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let main_loss = handle(
            &mut session,
            &json!({ "op": "read", "output": "loss", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!(
            main_loss < -0.95,
            "merged main must produce global minimum loss < -0.95, got {main_loss}"
        );

        // Drop all 4 experimental branches and verify `status` & `tree` stay clean.
        for (name, _, _) in seeds {
            handle(
                &mut session,
                &json!({ "op": "universe", "action": "drop", "target": name }),
            )
            .unwrap();
        }
        let status = handle(&mut session, &json!({ "op": "status" })).unwrap();
        assert_eq!(status["universe"]["head_branch"], "main");
        assert_eq!(status["universe"]["branches"], 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verifies semantic `IrHash` alpha-equivalence detection in `universe diff`,
    /// O(1) compiled pipeline reuse across law branches, and MCP tool schema/call.
    #[test]
    fn multiverse_semantic_ir_hash_diff_law_branching_and_mcp_tool() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-multiverse-laws-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            r#"
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let x = float(element());
        return x * 2.0 + 1.0;
    }
}
node f: law.f@1 { domain = 8; }
output result <- f.result;
"#,
        )
        .unwrap();

        let mut session = entelechy_session::Session::open(&scene_path, None, 1 << 20);
        session.sync();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

        // Fork `law_alpha` and hot-swap an alpha-equivalent Kernel (renamed local + comment).
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "law_alpha", "checkout": true }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({
                "op": "publish",
                "source": r#"
// Alpha-equivalent rewrite: different comment & local variable name, exact same math.
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let idx_f = float(element());
        return idx_f * 2.0 + 1.0;
    }
}
"#
            }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit" }),
        )
        .unwrap();

        // Diff `main` -> `law_alpha`: must classify `law.f@1` under `alpha_equivalent`,
        // with ZERO semantic `changed` kernels and `prepared_cache.hits >= 1`!
        let diff_alpha = handle(
            &mut session,
            &json!({ "op": "universe", "action": "diff", "from": "main", "to": "law_alpha" }),
        )
        .unwrap();
        assert_eq!(
            diff_alpha["kernels"]["changed"].as_array().unwrap().len(),
            0
        );
        let alpha_list = diff_alpha["kernels"]["alpha_equivalent"]
            .as_array()
            .unwrap();
        assert_eq!(alpha_list.len(), 1);
        assert_eq!(alpha_list[0]["id"], "law.f@1");

        let status = handle(
            &mut session,
            &json!({ "op": "universe", "action": "status" }),
        )
        .unwrap();
        assert!(
            status["prepared_cache"]["hits"].as_u64().unwrap() >= 1,
            "alpha-equivalent law publish must hit semantic IrHash prepared_cache: {status}"
        );

        // Fork `law_beta` from `main` with a genuinely different mathematical law (`* 5.0`).
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "law_beta", "from": "main", "checkout": true }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({
                "op": "publish",
                "source": r#"
kernel law.f@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let x = float(element());
        return x * 5.0 + 1.0;
    }
}
"#
            }),
        )
        .unwrap();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let beta_val = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 2, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!((beta_val - 11.0).abs() < 1e-5, "beta at index 2 == 11.0");

        let diff_beta = handle(
            &mut session,
            &json!({ "op": "universe", "action": "diff", "from": "main", "to": "law_beta" }),
        )
        .unwrap();
        let changed = diff_beta["kernels"]["changed"].as_array().unwrap();
        assert_eq!(changed.len(), 1);
        assert_ne!(changed[0]["from_hash"], changed[0]["to_hash"]);

        // Switching back to `main` reinstates the original `law.f@1` (* 2.0) in O(1)!
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "checkout", "target": "main" }),
        )
        .unwrap();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let main_val = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 2, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!(
            (main_val - 5.0).abs() < 1e-5,
            "main reinstated at index 2 == 5.0"
        );

        // Verify MCP tool auto-derivation includes `universe`.
        let mcp_tools = crate::mcp::protocol_tools();
        let uni_tool = mcp_tools
            .iter()
            .find(|t| t.name == "universe")
            .expect("MCP protocol_tools must expose `universe`");
        assert!(uni_tool.input_schema["properties"]["action"].is_object());
        assert!(uni_tool.input_schema["properties"]["params"].is_object());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn proof_carrying_economy_equivalence_and_egraph_hotswap_over_protocol() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-prove-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            r#"
struct Ledger { alice: Float; bob: Float; }

kernel econ.init@1 {
    requires { field.write; }
    output out: Rows<Ledger>;
    compute {
        return Ledger { alice: 100.0 + float(element()), bob: 50.0 };
    }
}

kernel econ.transfer@1 {
    requires { field.read; field.write; }
    input ledger: Rows<Ledger>;
    param amt: Float = 10.0;
    output next: Rows<Ledger>;
    compute {
        let l = sample(ledger);
        return Ledger { alice: l.alice - amt, bob: l.bob + amt };
    }
}

kernel opt.heavy@1 {
    requires { field.write; }
    param k: Float = 2.5;
    param b: Float = 1.5;
    output out: Rows<Float>;
    compute {
        let x = 0.25 + float(element()) * 0.15;
        let trig = sin(x) * sin(x) + cos(x) * cos(x);
        let prod = k * x + k * b;
        return trig + prod + (x / 4.0);
    }
}

node init: econ.init@1 { domain = 8; }
node xfer: econ.transfer@1 { ledger <- init.out; }
node heavy: opt.heavy@1 { domain = 8; }

output ledger <- xfer.next;
output heavy_out <- heavy.out;
"#,
        )
        .unwrap();

        let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
        let mut session = Session::open_with(&scene_path, None, runtime);
        session.sync();

        // 1. Prove exact currency conservation on `econ.transfer@1`.
        let cert = handle(
            &mut session,
            &json!({
                "op": "prove",
                "action": "kernel",
                "kernel": "econ.transfer@1",
                "invariants": ["next.alice + next.bob == ledger.alice + ledger.bob"]
            }),
        )
        .unwrap();
        assert_eq!(cert["no_div_zero"]["status"], "proved");
        assert_eq!(cert["finite_output"]["status"], "proved");
        assert_eq!(
            cert["invariants"][0]["verdict"]["status"], "proved",
            "clean ledger must prove conservation: {cert}"
        );

        // 2. Catch money-duplication exploit via `action: "equivalent"` BEFORE publishing!
        let exploit_check = handle(
            &mut session,
            &json!({
                "op": "prove",
                "action": "equivalent",
                "kernel": "econ.transfer@1",
                "source": r#"
kernel econ.transfer@1 {
    struct Ledger { alice: Float; bob: Float; }
    requires { field.read; field.write; }
    input ledger: Rows<Ledger>;
    param amt: Float = 10.0;
    output next: Rows<Ledger>;
    compute {
        let l = sample(ledger);
        return Ledger { alice: l.alice - amt, bob: l.bob + amt + 1.0 };
    }
}
"#
            }),
        )
        .unwrap();
        assert_eq!(
            exploit_check["equivalence"]["verdict"]["status"], "disproved",
            "exploit candidate must be disproved with counterexample: {exploit_check}"
        );

        // 3. Prove mathematical equivalence of a simplified refactor of `opt.heavy@1`.
        let refac_check = handle(
            &mut session,
            &json!({
                "op": "prove",
                "action": "equivalent",
                "kernel": "opt.heavy@1",
                "source": r#"
kernel opt.heavy@1 {
    requires { field.write; }
    param k: Float = 2.5;
    param b: Float = 1.5;
    output out: Rows<Float>;
    compute {
        let x = 0.25 + float(element()) * 0.15;
        return 1.0 + k * (x + b) + x * 0.25;
    }
}
"#
            }),
        )
        .unwrap();
        assert_eq!(
            refac_check["equivalence"]["verdict"]["status"], "proved",
            "refactored heavy kernel must prove equivalent: {refac_check}"
        );

        // 4. Evaluate before E-Graph optimization, run `action: "optimize"` with `apply: true`,
        //    and verify instruction reduction + live hot-swap + identical numerical output!
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let before_vals: Vec<f64> = handle(
            &mut session,
            &json!({ "op": "read", "output": "heavy_out", "from": 0, "count": 8 }),
        )
        .unwrap()["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();

        let opt = handle(
            &mut session,
            &json!({
                "op": "prove",
                "action": "optimize",
                "kernel": "opt.heavy@1",
                "mode": "algebraic",
                "apply": true
            }),
        )
        .unwrap();
        assert_eq!(opt["applied"], true, "{opt}");
        assert_eq!(opt["changed"], true, "{opt}");
        assert!(
            opt["instructions_after"].as_u64().unwrap()
                < opt["instructions_before"].as_u64().unwrap(),
            "E-Graph optimization must strictly reduce instructions: {opt}"
        );
        assert!(
            opt["generation_after"].as_u64().unwrap() > opt["generation_before"].as_u64().unwrap(),
            "apply: true must atomically advance Kernel generation: {opt}"
        );
        assert_eq!(opt["equivalence"]["verdict"]["status"], "proved");

        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let after_vals: Vec<f64> = handle(
            &mut session,
            &json!({ "op": "read", "output": "heavy_out", "from": 0, "count": 8 }),
        )
        .unwrap()["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        for (i, (a, b)) in before_vals.iter().zip(&after_vals).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "lane {i} diverged after live E-Graph hot-swap: before={a}, after={b}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// All Three Peaks working in concert:
    /// - Peak 3 (`op: "solve"`): declarative bidirectional constraints + automatic
    ///   causal DAG reversal,
    /// - Peak 1 (`Session::grad`): exact reverse-mode AD Jacobian for live `output(...)`,
    /// - Peak 2 (`op: "universe"`): zero-copy parallel universe branches solving
    ///   different targets simultaneously without clobbering each other!
    #[test]
    fn peak3_bidirectional_causal_dag_and_three_peak_ad_multiverse_synergy() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-solve-3peaks-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            r#"
param k1: Float = 2.0;
param k2: Float = 8.0;

kernel phys.energy@1 {
    requires { field.write; }
    param a: Float = 2.0;
    param b: Float = 8.0;
    output e: Rows<Float>;
    compute {
        return a * a + 3.0 * b;
    }
}

node e: phys.energy@1 {
    domain = 1;
    a = k1;
    b = k2;
}

output energy <- e.e;
"#,
        )
        .unwrap();

        let runtime = Session::runtime_for("cpu", entelechy_session::Limits::default()).unwrap();
        let mut session = Session::open_with(&scene_path, None, runtime);
        session.sync();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

        // Part A: Bidirectional 3-gear train — causal DAG reverses automatically based on pins!
        let fwd = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": ["r1 * w1 + r2 * w2 == 0", "r2 * w2 + r3 * w3 == 0"],
                "pins": { "r1": 2.0, "r2": 4.0, "r3": 1.0, "w1": 10.0 }
            }),
        )
        .unwrap();
        assert_eq!(fwd["status"], "solved", "{fwd}");
        assert!((fwd["values"]["w3"].as_f64().unwrap() - 20.0).abs() < 1e-9);
        assert_eq!(fwd["causal_plan"][0]["kind"], "closed_form");
        assert_eq!(fwd["causal_plan"][0]["solved_vars"], json!(["w2"]));
        assert_eq!(fwd["causal_plan"][1]["solved_vars"], json!(["w3"]));

        let rev = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": ["r1 * w1 + r2 * w2 == 0", "r2 * w2 + r3 * w3 == 0"],
                "pins": { "r1": 2.0, "r2": 4.0, "r3": 1.0, "w3": 20.0 }
            }),
        )
        .unwrap();
        assert_eq!(rev["status"], "solved", "{rev}");
        assert!((rev["values"]["w1"].as_f64().unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(rev["causal_plan"][0]["solved_vars"], json!(["w2"]));
        assert_eq!(rev["causal_plan"][1]["solved_vars"], json!(["w1"]));

        // Part B: Peak 1 (AD `grad`) × Peak 2 (`universe`) × Peak 3 (`solve`)!
        // Fork two parallel universes solving different target energies under `k1 + k2 == 10`!
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "root" }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "low_energy", "checkout": true }),
        )
        .unwrap();
        let low = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": ["k1 + k2 == 10.0", "output(energy) == 34.0", "k1 >= 0.0"],
                "apply": true,
                "tolerance": 1e-5
            }),
        )
        .unwrap();
        assert_eq!(low["status"], "solved", "{low}");
        assert_eq!(low["used_adjoint"], true, "must use Peak 1 AD grad: {low}");
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let e_low = handle(
            &mut session,
            &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!(
            (e_low - 34.0).abs() < 1e-4,
            "low_energy == 34.0, got {e_low}"
        );
        let k1_low = low["values"]["k1"].as_f64().unwrap();
        let k2_low = low["values"]["k2"].as_f64().unwrap();
        assert!((k1_low + k2_low - 10.0).abs() < 1e-4);
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "solved_low" }),
        )
        .unwrap();

        // Fork `high_energy` from `main` and solve for `energy == 42.0`!
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "high_energy", "from": "main", "checkout": true }),
        )
        .unwrap();
        let high = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": ["k1 + k2 == 10.0", "output(energy) == 42.0", "k1 >= 0.0"],
                "apply": true,
                "tolerance": 1e-5
            }),
        )
        .unwrap();
        assert_eq!(high["status"], "solved", "{high}");
        assert_eq!(
            high["used_adjoint"], true,
            "must use Peak 1 AD grad: {high}"
        );
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let e_high = handle(
            &mut session,
            &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!(
            (e_high - 42.0).abs() < 1e-4,
            "high_energy == 42.0, got {e_high}"
        );
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "solved_high" }),
        )
        .unwrap();

        // Diff the two solved parallel universes, then merge `high_energy` into `main`!
        let diff = handle(
            &mut session,
            &json!({ "op": "universe", "action": "diff", "from": "low_energy", "to": "high_energy" }),
        )
        .unwrap();
        assert!(
            diff["params"]["changed"].as_array().unwrap().len() >= 2,
            "both k1 and k2 differ between solved universes: {diff}"
        );
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "merge", "from": "high_energy", "into": "main", "checkout": true }),
        )
        .unwrap();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let e_main = handle(
            &mut session,
            &json!({ "op": "read", "output": "energy", "from": 0, "count": 1 }),
        )
        .unwrap()["values"][0]
            .as_f64()
            .unwrap();
        assert!(
            (e_main - 42.0).abs() < 1e-4,
            "merged main energy == 42.0, got {e_main}"
        );

        // Verify MCP tool auto-derivation includes BOTH `prove` and `solve`!
        let mcp_tools = crate::mcp::protocol_tools();
        let prove_tool = mcp_tools
            .iter()
            .find(|t| t.name == "prove")
            .expect("MCP protocol_tools must expose `prove`");
        assert!(prove_tool.input_schema["properties"]["kernel"].is_object());
        assert!(prove_tool.input_schema["properties"]["invariants"].is_object());
        let solve_tool = mcp_tools
            .iter()
            .find(|t| t.name == "solve")
            .expect("MCP protocol_tools must expose `solve`");
        assert!(solve_tool.input_schema["properties"]["constraints"].is_object());
        assert!(solve_tool.input_schema["properties"]["pins"].is_object());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_attention_tracks_human_focus_probes_fields_crops_png_and_marks_reticle() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-attention-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            r#"
node cam: kernel {
    requires { field.write; }
    output result: Rows<Vec3>;
    domain = 1;
    compute { return vec3(1.5, 2.25, -6.75); }
}
node view: kernel {
    requires { field.write; }
    output color: Image;
    output depth: Grid<Float>;
    domain = vec2(64, 64);
    compute {
        let u = coord().x / 64.0;
        let v = coord().y / 64.0;
        return { color: vec4(u, v, 0.25, 1.0), depth: 1.0 + u * 10.0 + v * 20.0 };
    }
}
output result <- view.color;
output depth <- view.depth;
output cam <- cam.result;
"#,
        )
        .unwrap();
        let mut session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        let mut play = entelechy_session::play::Play::new(|| 10.0);
        let view = entelechy_session::play::View {
            window: [640.0, 640.0],
            scale: 2.0,
            rate: 0.0,
            queued: 0,
        };
        let shown = match play.frame(&mut session, view) {
            entelechy_session::play::Frame::Shown(shown) => shown,
            _ => panic!("expected shown frame"),
        };
        assert!(play.confirm(&mut session));
        play.landed(
            Some(entelechy_session::play::Placement {
                x: 0,
                y: 0,
                width: 640,
                height: 640,
            }),
            (64, 64),
        );

        // Simulate human hover, clean click at (320, 160) -> output (32, 16), then focus loss.
        play.pointer(320.0, 160.0);
        play.button(0, true);
        play.button(0, false);
        play.wheel(0.0, 1.5);
        play.focused(false);

        let summary = crate::attention::summary_json(&play);
        assert_eq!(summary["focused"], false);
        assert_eq!(summary["last_click"]["at"], json!([32.0, 16.0]));
        assert!(summary["seq"].as_u64().unwrap() >= 3);

        // Full two-way attention op: probe click + extra nodes + 32x32 PNG crop + live reticle mark.
        let req = json!({
            "op": "attention",
            "probe": true,
            "crop": 32,
            "nodes": ["view.depth", "cam"],
            "mark": { "target": "click", "label": "Gem Highlight", "ttl_s": 5.0 },
        });
        assert!(ops::check(&req).is_ok());
        let ans = crate::attention::handle_window(
            &mut session,
            &mut play,
            view,
            Some(shown.picture),
            &req,
        )
        .expect("window attention op succeeds");
        assert_eq!(ans["window"], true);
        assert_eq!(ans["probe"]["source"], "click");
        assert_eq!(ans["probe"]["pixel"], json!([32, 16]));
        assert_eq!(ans["probe"]["rgba"][0], json!(0.5));
        assert_eq!(ans["probe"]["rgba"][1], json!(0.25));
        assert_eq!(ans["probe"]["nodes"]["view.depth"]["at"], json!([32, 16]));
        assert_eq!(ans["probe"]["nodes"]["view.depth"]["value"], json!(11.0));
        assert_eq!(
            ans["probe"]["nodes"]["cam"]["value"],
            json!({ "x": 1.5, "y": 2.25, "z": -6.75 })
        );
        assert_eq!(ans["crop"]["width"], 32);
        assert_eq!(ans["crop"]["height"], 32);
        assert_eq!(ans["crop"]["format"], "png");
        let crop_b64 = ans["crop"]["data"].as_str().unwrap();
        let crop_bytes = entelechy_formats::base64::unbase64(crop_b64).unwrap();
        assert_eq!(&crop_bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(ans["mark"]["label"], "Gem Highlight");
        assert!(play.active_reticle().is_some());

        // Clear the AI reticle cleanly.
        let cleared = crate::attention::handle_window(
            &mut session,
            &mut play,
            view,
            Some(shown.picture),
            &json!({ "op": "attention", "mark": null }),
        )
        .unwrap();
        assert!(cleared.get("mark").is_none());
        assert!(play.active_reticle().is_none());

        // Native Atom Pen strokes: circle #1 around (32, 16) and #2 around (12, 48),
        // verify explicit `stroke_id`, 2D image & Grid Field region stats,
        // PNG stroke burn-in, labeled reticle snapping, and `clear_strokes`.
        play.set_pen_active(true);
        for i in 0..12 {
            let a = (i as f32 / 12.0) * std::f32::consts::TAU * 0.92;
            let pt = entelechy_session::play::attention::AttentionPoint::from_output(
                32.0 + 10.0 * a.cos(),
                16.0 + 10.0 * a.sin(),
                (64, 64),
                true,
            );
            if i == 0 {
                play.pen_begin_at(pt, Some("main".into()));
            } else {
                play.pen_move_at(pt);
            }
        }
        let committed = play.pen_end().expect("stroke #1 committed");
        assert!(committed.closed);
        // Second stroke in cyan so `stroke_id: 1` selects the earlier stroke cleanly.
        play.set_pen_color(entelechy_session::play::attention::PenColor::Cyan);
        play.pen_begin_at(
            entelechy_session::play::attention::AttentionPoint::from_output(
                12.0,
                48.0,
                (64, 64),
                true,
            ),
            Some("main".into()),
        );
        let _ = play.pen_end().expect("stroke #2 committed");

        let pen_summary = crate::attention::summary_json(&play);
        assert_eq!(pen_summary["pen_active"], true);
        assert_eq!(pen_summary["stroke_count"], 2);
        assert_eq!(pen_summary["last_stroke"]["id"], 2);

        let pen_req = json!({
            "op": "attention",
            "stroke_id": 1,
            "probe": true,
            "nodes": ["view.depth"],
            "crop": 32,
            "mark": { "stroke_id": 1, "label": "Checked #1" },
            "clear_strokes": true,
        });
        assert!(ops::check(&pen_req).is_ok());
        let pen_ans = crate::attention::handle_window(
            &mut session,
            &mut play,
            view,
            Some(shown.picture),
            &pen_req,
        )
        .expect("atom pen attention op succeeds");
        assert_eq!(pen_ans["pen_active"], true);
        assert_eq!(pen_ans["probe"]["source"], "stroke");
        assert_eq!(pen_ans["probe"]["stroke_id"], 1);
        assert_eq!(pen_ans["probe"]["region"]["inside_polygon"], true);
        assert!(pen_ans["probe"]["region"]["samples"].as_u64().unwrap() > 20);
        assert_eq!(pen_ans["probe"]["region"]["nonfinite_count"], 0);
        assert!(
            pen_ans["probe"]["nodes"]["view.depth"]["region"]["samples"]
                .as_u64()
                .unwrap()
                > 20
        );
        assert_eq!(
            pen_ans["probe"]["nodes"]["view.depth"]["region"]["nonfinite_count"],
            0
        );
        assert_eq!(pen_ans["mark"]["label"], "Checked #1");
        assert_eq!(pen_ans["crop"]["strokes_drawn"], 1);
        assert_eq!(pen_ans["strokes_cleared"], 2);
        assert_eq!(pen_ans["strokes"], json!([]));
        assert!(play.attention().strokes().is_empty());
        play.clear_attention_mark();
        play.set_pen_active(false);

        // Verify MCP tool schema exposes `attention` AND promotes `crop.data` to native `image/png`.
        struct LocalAttentionHost(Session);
        impl crate::mcp::McpHost for LocalAttentionHost {
            fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, Json> {
                let mut req = serde_json::Map::new();
                req.insert("op".to_owned(), json!(name));
                if let Some(obj) = arguments.as_object() {
                    for (k, v) in obj {
                        req.insert(k.clone(), v.clone());
                    }
                }
                handle(&mut self.0, &Json::Object(req))
            }

            fn resources(&self) -> Vec<crate::mcp::ResourceSpec> {
                Vec::new()
            }

            fn read_resource(&mut self, _uri: &str) -> Result<(String, &'static str), Json> {
                Err(json!({ "message": "unused" }))
            }
        }
        let mut host = LocalAttentionHost(session);
        let reply = crate::mcp::handle_message(
            &mut host,
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "attention",
                    "arguments": { "at": [32, 16], "probe": true, "crop": 32 }
                }
            }),
        )
        .expect("mcp reply");
        let content = reply["result"]["content"].as_array().unwrap();
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "image" && c["mimeType"] == "image/png"),
            "attention crop must be promoted to native MCP image/png block: {reply}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bptt_60_step_physics_jump_inverse_solve_and_grad_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-bptt-jump-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            r#"
param launch_vx: Float = 4.0;
param launch_vy: Float = 5.0;
param drag: Float = 0.04;

struct Body {
    x: Float;
    y: Float;
    vx: Float;
    vy: Float;
}

kernel jump.init@1 {
    requires { field.write; }
    param vx: Float = 4.0;
    param vy: Float = 5.0;
    output state: Rows<Body>;
    compute {
        return Body { x: 0.0, y: 0.0, vx: vx, vy: vy };
    }
}

kernel jump.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Body>;
    param drag: Float = 0.04;
    output state: Rows<Body>;
    compute {
        let b = sample(prev);
        let speed = sqrt(b.vx * b.vx + b.vy * b.vy + 0.01);
        let ax = -drag * speed * b.vx;
        let ay = -9.81 - drag * speed * b.vy;
        let dt = 1.0 / 60.0;
        let nvx = b.vx + ax * dt;
        let nvy = b.vy + ay * dt;
        return Body {
            x: b.x + nvx * dt,
            y: b.y + nvy * dt,
            vx: nvx,
            vy: nvy,
        };
    }
}

node jump0: jump.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node body: jump.step@1 {
    prev <~ body.state from jump0.state;
    drag = drag;
}

output pos <- body.state;
"#,
        )
        .unwrap();

        let mut session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        session.sync();
        assert!(session.graph().is_some());

        // 1. Direct 60-step checkpointed BPTT via `op: "grad"` without mutating session state.
        let grad_ans = handle(
            &mut session,
            &json!({
                "op": "grad",
                "output": "pos",
                "field": "x",
                "steps": 60,
                "dt": 1.0 / 60.0,
                "checkpoint_every": 8,
                "from_initial": true,
                "wrt": ["launch_vx", "launch_vy", "drag"]
            }),
        )
        .expect("bptt grad");
        assert_eq!(grad_ans["steps"], 60);
        assert_eq!(grad_ans["checkpoints"], 8);
        assert_eq!(grad_ans["recomputations"], 56);
        let dvx = grad_ans["params"]["launch_vx"].as_f64().unwrap();
        let ddrag = grad_ans["params"]["drag"].as_f64().unwrap();
        assert!(
            dvx > 0.5,
            "d(x_60)/d(launch_vx) must be positive, got {dvx}"
        );
        assert!(
            ddrag < -0.5,
            "d(x_60)/d(drag) must be negative, got {ddrag}"
        );
        let status_after_grad = handle(&mut session, &json!({ "op": "status" })).unwrap();
        assert_eq!(
            status_after_grad["frame"], 0,
            "BPTT grad must not mutate live frame counter"
        );

        // 2. Inverse trajectory control via `op: "solve"` coupled with 60-step BPTT:
        //    automatically discover `(launch_vx, launch_vy)` so the robot lands
        //    precisely on `(7.5, 2.0)` after 60 nonlinear-drag physics frames!
        let solve_ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": [
                    "output(pos.x) == 7.5",
                    "output(pos.y) == 2.0"
                ],
                "free": ["launch_vx", "launch_vy"],
                "steps": 60,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "apply": true,
                "tolerance": 1e-4
            }),
        )
        .expect("bptt trajectory solve");
        assert_eq!(solve_ans["status"], "solved", "{solve_ans}");
        assert_eq!(solve_ans["used_adjoint"], true);

        // 3. Roll out 60 real forward frames on the live session and prove the
        //    body actually lands dead-center on `(7.5, 2.0)`!
        for t in 0..60 {
            handle(
                &mut session,
                &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
            )
            .expect("forward step");
        }
        let landed = handle(
            &mut session,
            &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
        )
        .expect("read landed body");
        let body = &landed["values"][0];
        let x = body[0]
            .as_f64()
            .unwrap_or_else(|| panic!("unexpected read payload: {landed}"));
        let y = body[1]
            .as_f64()
            .unwrap_or_else(|| panic!("unexpected read payload: {landed}"));
        assert!(
            (x - 7.5).abs() < 1e-3 && (y - 2.0).abs() < 1e-3,
            "60-frame forward rollout must hit platform (7.5, 2.0), got ({x}, {y})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bptt_60_step_double_bounce_bank_shot_solve_with_physics_package_and_stop_grad() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let packages_dir = repo_root.join("packages");
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-bptt-bank-shot-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            r#"
use "physics.entpkg";

param launch_vx: Float = 7.5;
param launch_vy: Float = 2.0;
param restitution: Float = 0.85;

kernel bank.init@1 {
    requires { field.write; }
    param vx: Float = 7.5;
    param vy: Float = 2.0;
    output state: Rows<Kinematic2D>;
    compute {
        return Kinematic2D {
            position: vec2(0.0, 2.0),
            velocity: vec2(vx, vy),
        };
    }
}

kernel bank.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Kinematic2D>;
    param restitution: Float = 0.85;
    output state: Rows<Kinematic2D>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let r = 0.2;
        let speed = sqrt(dot(s.velocity, s.velocity) + 0.01);
        let accel = vec2(-0.02 * speed * s.velocity.x, -9.81 - 0.02 * speed * s.velocity.y);
        let tw = toi_plane2(s.position, s.velocity, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, dt);
        let tf = toi_plane2(s.position, s.velocity, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, dt);
        let hit_wall = tw >= 0.0 && (tf < 0.0 || tw <= tf);
        let hit_floor = tf >= 0.0 && !hit_wall;
        if hit_wall {
            return step_plane_toi2(s, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, restitution, 0.0, dt);
        }
        if hit_floor {
            return step_plane_toi2(s, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, restitution, 0.0, dt);
        }
        return advance_kinematic2(s, accel, dt);
    }
}

kernel bank.unpack@1 {
    requires { field.read; field.write; }
    input state: Rows<Kinematic2D>;
    output pos: Rows<Vec2>;
    compute {
        let s = sample(state);
        // Combine active position with a zero-weight `stop_grad` probe to
        // prove `stop_grad` works cleanly end-to-end inside protocol scenes.
        let frozen_v = stop_grad(s.velocity);
        return s.position + frozen_v * 0.0;
    }
}

node start: bank.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node ball: bank.step@1 {
    prev <~ ball.state from start.state;
    restitution = restitution;
}

node probe: bank.unpack@1 {
    state <- ball.state;
}

output pos <- probe.pos;
"#,
        )
        .unwrap();

        let options = entelechy_session::SessionOptions {
            scene: Some(dir.join("scene.esn")),
            packages: vec![packages_dir],
            ..entelechy_session::SessionOptions::default()
        };
        let mut session = options.open("jit").expect("open bank shot session on jit");
        session.sync();
        assert!(
            session.graph().is_some(),
            "bank shot scene must sync cleanly"
        );

        // 1. Verify exact negative Saltation derivative d(x_60)/d(launch_vx) < 0
        //    after rebounding off the right wall x = 4.0!
        let grad_ans = handle(
            &mut session,
            &json!({
                "op": "grad",
                "output": "pos",
                "field": "x",
                "steps": 60,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "wrt": ["launch_vx", "launch_vy"]
            }),
        )
        .expect("double-bounce Saltation grad");
        let dx_dvx = grad_ans["params"]["launch_vx"].as_f64().unwrap();
        assert!(
            dx_dvx < -0.2,
            "after banking off right wall x=4.0, faster launch_vx must land further LEFT (d x_60 / d launch_vx < 0), got {dx_dvx}"
        );

        // 2. Inverse double-bounce trick-shot solve: discover `(launch_vx, launch_vy)`
        //    so the ball banks off the right wall x = 4.0 AND bounces off the floor y = 0.0
        //    to sink dead-center into the left pocket `(-0.5, 1.4)` at frame 60!
        let solve_ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": [
                    "output(pos.x) == -0.5",
                    "output(pos.y) == 1.4"
                ],
                "free": ["launch_vx", "launch_vy"],
                "steps": 60,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "apply": true,
                "tolerance": 1e-4
            }),
        )
        .expect("double-bounce trick-shot solve");
        assert_eq!(solve_ans["status"], "solved", "{solve_ans}");
        assert_eq!(solve_ans["used_adjoint"], true);

        // 3. Roll out 60 real forward frames and confirm BOTH bounces occurred
        //    AND the ball landed dead-center in `(-0.5, 1.4)`!
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut final_xy = (0.0f64, 0.0f64);
        for t in 0..60 {
            handle(
                &mut session,
                &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
            )
            .expect("forward frame");
            let read = handle(
                &mut session,
                &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
            )
            .expect("read pos");
            let xy = &read["values"][0];
            let x = xy[0].as_f64().unwrap();
            let y = xy[1].as_f64().unwrap();
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            final_xy = (x, y);
        }
        assert!(
            max_x >= 3.5 && min_y <= 0.45,
            "solved trick shot must bounce off BOTH right wall and floor (max_x={max_x}, min_y={min_y})"
        );
        assert!(
            (final_xy.0 - (-0.5)).abs() < 1e-3 && (final_xy.1 - 1.4).abs() < 1e-3,
            "60-frame double-bounce forward rollout must land in (-0.5, 1.4), got {final_xy:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiverse_solve_escapes_wrong_topology_trap_in_60_frame_double_bounce_bptt() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let packages_dir = repo_root.join("packages");
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-mv-escape-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Start with `launch_vx = 1.5, launch_vy = 1.0`: the ball never reaches
        // the right bounce wall x = 4.0 in 60 frames, so local gradient pushes
        // launch_vx DOWN toward 0.0 (trapped infeasible against launch_vx >= 0).
        std::fs::write(
            dir.join("scene.esn"),
            r#"
use "physics.entpkg";

param launch_vx: Float = 1.5;
param launch_vy: Float = 1.0;

kernel trap.init@1 {
    requires { field.write; }
    param vx: Float = 1.5;
    param vy: Float = 1.0;
    output state: Rows<Kinematic2D>;
    compute {
        return Kinematic2D {
            position: vec2(0.0, 2.0),
            velocity: vec2(vx, vy),
        };
    }
}

kernel trap.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Kinematic2D>;
    output state: Rows<Kinematic2D>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let r = 0.2;
        let speed = sqrt(dot(s.velocity, s.velocity) + 0.01);
        let accel = vec2(-0.02 * speed * s.velocity.x, -9.81 - 0.02 * speed * s.velocity.y);
        let tw = toi_plane2(s.position, s.velocity, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, dt);
        let tf = toi_plane2(s.position, s.velocity, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, dt);
        let hit_wall = tw >= 0.0 && (tf < 0.0 || tw <= tf);
        let hit_floor = tf >= 0.0 && !hit_wall;
        if hit_wall {
            return step_plane_toi2(s, accel, vec2(4.0, 0.0), vec2(-1.0, 0.0), r, 0.85, 0.0, dt);
        }
        if hit_floor {
            return step_plane_toi2(s, accel, vec2(0.0, 0.0), vec2(0.0, 1.0), r, 0.85, 0.0, dt);
        }
        return advance_kinematic2(s, accel, dt);
    }
}

kernel trap.pos@1 {
    requires { field.read; field.write; }
    input state: Rows<Kinematic2D>;
    output pos: Rows<Vec2>;
    compute {
        return sample(state).position;
    }
}

node start: trap.init@1 {
    vx = launch_vx;
    vy = launch_vy;
    domain = 1;
}

node ball: trap.step@1 {
    prev <~ ball.state from start.state;
}

node probe: trap.pos@1 {
    state <- ball.state;
}

output pos <- probe.pos;
"#,
        )
        .unwrap();

        let options = entelechy_session::SessionOptions {
            scene: Some(dir.join("scene.esn")),
            packages: vec![packages_dir],
            ..entelechy_session::SessionOptions::default()
        };
        let mut session = options.open("jit").expect("open trap scene on jit");
        session.sync();
        assert!(session.graph().is_some());

        // 1. Confirm single-start local BPTT solve gets TRAPPED in the non-bouncing
        //    topology when shooting rightward (`launch_vx >= 0`) under a low
        //    launch ceiling (`launch_vy <= 2.5`) toward a leftward pocket!
        let local_ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": [
                    "output(pos.x) == -0.5",
                    "output(pos.y) == 1.4"
                ],
                "free": ["launch_vx", "launch_vy"],
                "bounds": { "launch_vx": [0.0, 12.0], "launch_vy": [-4.0, 2.5] },
                "steps": 60,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "tolerance": 1e-4
            }),
        )
        .expect("local solve attempt");
        assert_ne!(
            local_ans["status"], "solved",
            "single-start local solve should be trapped in non-bouncing basin: {local_ans}"
        );

        // 2. Now unleash ONE Multiverse x Adjoint hybrid solve call: screens 16
        //    deterministic Halton universes, refines 5 diverse survivors via 60-step
        //    BPTT, discovers the right-wall + floor double-bounce bank shot, keeps
        //    distinct CoW branches, and atomically merges the winner into `main`!
        let mv_ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": [
                    "output(pos.x) == -0.5",
                    "output(pos.y) == 1.4"
                ],
                "free": ["launch_vx", "launch_vy"],
                "bounds": { "launch_vx": [0.0, 12.0], "launch_vy": [-4.0, 2.5] },
                "minimize": "launch_vx * launch_vx + launch_vy * launch_vy",
                "universes": 16,
                "refine": 5,
                "steps": 60,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "keep_branches": true,
                "apply": true,
                "tolerance": 1e-4
            }),
        )
        .expect("multiverse hybrid solve");
        assert_eq!(mv_ans["status"], "solved", "{mv_ans}");
        assert_eq!(mv_ans["used_adjoint"], true);
        assert_eq!(mv_ans["multiverse"]["screened"], 16);
        assert_eq!(mv_ans["multiverse"]["refined"], 5);
        assert_eq!(mv_ans["multiverse"]["merged_into"], "main");
        assert!(
            mv_ans["multiverse"]["distinct_solutions"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        assert!(mv_ans["objective"].as_f64().unwrap().is_finite());

        // 3. Verify Multiverse DAG recorded real CoW branches and merge provenance.
        let tree = handle(&mut session, &json!({ "op": "universe", "action": "tree" }))
            .expect("universe tree");
        assert_eq!(tree["head_branch"], "main");
        let branches = tree["branches"].as_object().unwrap();
        assert!(
            branches.keys().any(|k| k.starts_with("solve/1/")),
            "keep_branches must materialize solve branches in multiverse: {tree}"
        );

        // 4. Roll out 60 real forward frames on live `main` and prove the ball
        //    actually banked off BOTH the right wall AND the floor into (-0.5, 1.4)!
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut final_xy = (0.0f64, 0.0f64);
        for t in 0..60 {
            handle(
                &mut session,
                &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
            )
            .expect("forward frame");
            let read = handle(
                &mut session,
                &json!({ "op": "read", "output": "pos", "from": 0, "count": 1 }),
            )
            .expect("read pos");
            let xy = &read["values"][0];
            let x = xy[0].as_f64().unwrap();
            let y = xy[1].as_f64().unwrap();
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            final_xy = (x, y);
        }
        assert!(
            max_x >= 3.5 && min_y <= 0.45,
            "escaped solution must hit both wall and floor (max_x={max_x}, min_y={min_y})"
        );
        assert!(
            (final_xy.0 - (-0.5)).abs() < 1e-3 && (final_xy.1 - 1.4).abs() < 1e-3,
            "60-frame rollout must land in (-0.5, 1.4), got {final_xy:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiverse_solve_discovers_multiple_distinct_basins_and_minimizes_output_objective() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-mv-basins-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Two exact feasible basins for `output(out.x) == 0 && a + b == 2.5`:
        //   Basin 1: a = -1.5, b = 4.0  -> cost = (-1.5)^2 + 0.5*4.0^2 = 10.25
        //   Basin 2: a =  3.0, b = -0.5 -> cost = 3.0^2 + 0.5*(-0.5)^2 = 9.125 (global min!)
        // Initial guess `(a = -2.5, b = 5.0)` sits squarely inside Basin 1!
        std::fs::write(
            dir.join("scene.esn"),
            r#"
param a: Float = -2.5;
param b: Float = 5.0;

kernel bimodal.eval@1 {
    requires { field.write; }
    param a: Float = -2.5;
    param b: Float = 5.0;
    output out: Rows<Vec2>;
    compute {
        let residual = (a - 3.0) * (a + 1.5);
        let cost = a * a + 0.5 * b * b;
        return vec2(residual, cost);
    }
}

node eval: bimodal.eval@1 {
    a = a;
    b = b;
    domain = 1;
}

output out <- eval.out;
"#,
        )
        .unwrap();

        let mut session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        session.sync();

        let ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": [
                    "output(out.x) == 0.0",
                    "a + b == 2.5"
                ],
                "free": ["a", "b"],
                "bounds": { "a": [-4.0, 5.0], "b": [-4.0, 6.0] },
                "minimize": "output(out.y)",
                "universes": 12,
                "refine": 6,
                "keep_branches": true,
                "apply": false,
                "tolerance": 1e-4
            }),
        )
        .expect("bimodal multiverse solve");

        assert_eq!(ans["status"], "solved", "{ans}");
        assert_eq!(ans["used_adjoint"], true);
        assert!(
            ans["multiverse"]["distinct_solutions"]
                .as_u64()
                .unwrap_or(0)
                >= 2,
            "must discover BOTH feasible basins: {ans}"
        );
        let solved_a = ans["values"]["a"].as_f64().unwrap();
        let solved_b = ans["values"]["b"].as_f64().unwrap();
        let obj = ans["objective"].as_f64().unwrap();
        assert!(
            (solved_a - 3.0).abs() < 1e-3
                && (solved_b - (-0.5)).abs() < 1e-3
                && (obj - 9.125).abs() < 1e-2,
            "minimize `output(out.y)` must pick global min Basin 2 (3.0, -0.5, obj=9.125), got a={solved_a}, b={solved_b}, obj={obj}"
        );
        // Because `apply: false`, live session params must stay completely untouched!
        assert_eq!(ans["applied_params"].as_array().unwrap().len(), 0);
        let live_a = session.params().get("a");
        assert!(
            live_a.is_none(),
            "apply=false must not mutate live parameter overrides, got {live_a:?}"
        );

        // Both distinct basins must exist as inspectable CoW branches in the Multiverse DAG!
        let tree = handle(&mut session, &json!({ "op": "universe", "action": "tree" })).unwrap();
        let solve_branches: Vec<&String> = tree["branches"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with("solve/1/"))
            .collect();
        assert!(
            solve_branches.len() >= 2,
            "expected >= 2 distinct basin branches in multiverse tree, got {solve_branches:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiverse_solve_races_parallel_law_branches_and_atomically_merges_winning_law() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-mv-laws-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            r#"
param launch_vx: Float = 2.0;

kernel race.init@1 {
    requires { field.write; }
    param vx: Float = 2.0;
    output state: Rows<Vec2>;
    compute {
        return vec2(0.0, vx);
    }
}

kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.90;
        return vec2(s.x + nv * dt, nv);
    }
}

node start: race.init@1 {
    vx = launch_vx;
    domain = 1;
}

node body: race.step@1 {
    prev <~ body.state from start.state;
}

output state <- body.state;
"#,
        )
        .unwrap();

        let mut session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        session.sync();

        // Commit baseline on `main`, then fork TWO parallel law universes with
        // DIFFERENT `.ent` Kernels (different semantic `IrHash`es)!
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "baseline" }),
        )
        .unwrap();

        // Branch 1: `law_damped` — heavy drag (0.80/frame), max distance at vx=8 is < 0.6 m (INFEASIBLE for target x = 3.0!).
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "law_damped", "checkout": true }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({
                "op": "publish",
                "source": r#"
kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.80;
        return vec2(s.x + nv * dt, nv);
    }
}
"#
            }),
        )
        .expect("publish law_damped");
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "damped" }),
        )
        .unwrap();

        // Branch 2: `law_glider` — sleek glide (0.995/frame), easily reaches x = 3.0 within vx in [0, 8]!
        handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "fork",
                "name": "law_glider",
                "from": "main",
                "checkout": true
            }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({
                "op": "publish",
                "source": r#"
kernel race.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Vec2>;
    output state: Rows<Vec2>;
    compute {
        let s = sample(prev);
        let dt = 1.0 / 60.0;
        let nv = s.y * 0.995;
        return vec2(s.x + nv * dt, nv);
    }
}
"#
            }),
        )
        .expect("publish law_glider");
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "commit", "label": "glider" }),
        )
        .unwrap();

        // Return to `main` (still holding the baseline 0.90 law!).
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "checkout", "target": "main" }),
        )
        .unwrap();

        // Race BOTH parallel law branches in ONE `op: "solve"` call with 30-frame BPTT!
        let race_ans = handle(
            &mut session,
            &json!({
                "op": "solve",
                "constraints": ["output(state.x) == 3.0"],
                "free": ["launch_vx"],
                "bounds": { "launch_vx": [0.0, 8.0] },
                "branches": ["law_damped", "law_glider"],
                "steps": 30,
                "dt": 1.0 / 60.0,
                "from_initial": true,
                "apply": true,
                "tolerance": 1e-4
            }),
        )
        .expect("parallel law branch race solve");

        assert_eq!(race_ans["status"], "solved", "{race_ans}");
        assert_eq!(race_ans["used_adjoint"], true);
        assert_eq!(race_ans["multiverse"]["winning_branch"], "law_glider");
        assert_eq!(race_ans["multiverse"]["merged_into"], "main");
        let cands = race_ans["multiverse"]["candidates"].as_array().unwrap();
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0]["source_branch"], "law_glider");
        assert_eq!(cands[0]["status"], "solved");
        assert_eq!(cands[1]["source_branch"], "law_damped");
        assert_ne!(cands[1]["status"], "solved");

        // Roll out 30 real forward frames on live `main` — proves `main` atomically
        // inherited BOTH `law_glider`'s winning Kernel law AND solved `launch_vx`!
        for t in 0..30 {
            handle(
                &mut session,
                &json!({ "op": "evaluate", "time": (t as f64) / 60.0 }),
            )
            .expect("evaluate merged main");
        }
        let landed = handle(
            &mut session,
            &json!({ "op": "read", "output": "state", "from": 0, "count": 1 }),
        )
        .unwrap();
        let x = landed["values"][0][0].as_f64().unwrap();
        assert!(
            (x - 3.0).abs() < 1e-3,
            "merged main with winning law_glider must land on x=3.0 after 30 frames, got {x}"
        );

        // Verify MCP `solve` tool schema exposes all new Multiverse x Adjoint controls.
        let solve_tool = crate::mcp::protocol_tools()
            .into_iter()
            .find(|t| t.name == "solve")
            .expect("solve MCP tool");
        let props = solve_tool.input_schema["properties"].as_object().unwrap();
        for key in [
            "bounds",
            "minimize",
            "universes",
            "refine",
            "seeds",
            "branches",
            "seed",
            "keep_branches",
        ] {
            assert!(props.contains_key(key), "MCP solve schema missing `{key}`");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Four completely different architectural variants of one game ("Dig")
    /// coexist inside ONE Session: isolated CoW `fork`, auto-isolated plain
    /// `fork` on `compose`, envelope `"universe"` routing leaving `HEAD` and
    /// disk untouched, 2x2 live `stage`, batch `step`, cross-workspace atomic
    /// `merge` of the winner into `main`, disk `save`, and clean `drop` GC.
    #[test]
    fn parallel_multiverse_four_dig_variants_compose_stage_merge_and_save_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-dig-multiverse-{}",
            std::process::id()
        ));
        let save_dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-dig-saved-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&save_dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base_scene = "\
node dig_voxel: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.90, 0.55, 0.15, 1.0); }\n\
}\n\
output result <- dig_voxel.result;\n";
        std::fs::write(dir.join("scene.esn"), base_scene).unwrap();

        let mut session = Session::open(
            &dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        session.sync();

        // Fork 3 sibling architectures of "Dig":
        // - `dig_sand` & `dig_sdf` explicitly isolated + mounted on the stage
        // - `dig_mech` plain fork (NOT isolated up front) to prove auto-isolation on `compose`!
        let f_sand = handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "dig_sand", "isolate": true, "stage": true }),
        )
        .expect("fork dig_sand");
        assert_eq!(f_sand["isolated"], true);
        assert_eq!(f_sand["staged"], true);

        handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "dig_sdf", "isolate": true, "stage": true }),
        )
        .expect("fork dig_sdf");
        let f_mech = handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "dig_mech" }),
        )
        .expect("fork dig_mech");
        assert_eq!(f_mech["isolated"], false);

        // Concurrently rewrite EACH branch's full topology via envelope `"universe"` routing!
        let sand_scene = "\
node sand_grid: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.10, 0.80, 0.90, 1.0); }\n\
}\n\
output result <- sand_grid.result;\n";
        let sdf_scene = "\
node clay_sdf: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.20, 0.90, 0.35, 1.0); }\n\
}\n\
output result <- clay_sdf.result;\n";
        let mech_scene = "\
node mech_drill: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(8, 8);\n\
    compute { return vec4(0.70, 0.25, 0.95, 1.0); }\n\
}\n\
output result <- mech_drill.result;\n";

        handle(
            &mut session,
            &json!({ "op": "compose", "universe": "dig_sand", "text": sand_scene }),
        )
        .expect("compose dig_sand");
        handle(
            &mut session,
            &json!({ "op": "compose", "universe": "dig_sdf", "text": sdf_scene }),
        )
        .expect("compose dig_sdf");
        handle(
            &mut session,
            &json!({ "op": "compose", "universe": "dig_mech", "text": mech_scene }),
        )
        .expect("compose dig_mech auto-isolates");

        // Verify disk on `main` is completely untouched and HEAD stayed on `main`.
        assert_eq!(
            std::fs::read_to_string(dir.join("scene.esn")).unwrap(),
            base_scene,
            "isolated parallel edits must never mutate main on disk"
        );
        let status = handle(
            &mut session,
            &json!({ "op": "universe", "action": "status" }),
        )
        .expect("universe status");
        assert_eq!(status["head"]["branch"], "main");
        assert_eq!(
            status["branches"]["dig_mech"]["isolated"], true,
            "plain fork must auto-isolate on compose"
        );

        // Stage all 4 worlds into a 2x2 live split-screen grid.
        let stage = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "stage",
                "branches": ["main", "dig_sand", "dig_sdf", "dig_mech"],
                "focus": "dig_sdf"
            }),
        )
        .expect("stage 4 dig variants");
        assert_eq!(stage["active"], true);
        assert_eq!(stage["cols"], 2);
        assert_eq!(stage["rows"], 2);
        assert_eq!(stage["focused_branch"], "dig_sdf");

        // Batch-step two variants in one call.
        let stepped = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "step",
                "branches": ["dig_sand", "dig_sdf"],
                "steps": 3
            }),
        )
        .expect("batch step");
        assert_eq!(stepped["batch"], true);
        assert_eq!(stepped["results"].as_array().unwrap().len(), 2);

        // Read each variant's output via `"universe"` routing and confirm distinct colors!
        for (branch, want_r, want_g) in [
            ("main", 0.90f64, 0.55f64),
            ("dig_sand", 0.10, 0.80),
            ("dig_sdf", 0.20, 0.90),
            ("dig_mech", 0.70, 0.25),
        ] {
            handle(
                &mut session,
                &json!({ "op": "evaluate", "universe": branch }),
            )
            .expect("eval variant");
            let read = handle(
                &mut session,
                &json!({ "op": "read", "universe": branch, "output": "result", "from": 0, "count": 1 }),
            )
            .expect("read variant");
            let r = read["values"][0][0].as_f64().unwrap();
            let g = read["values"][0][1].as_f64().unwrap();
            assert!(
                (r - want_r).abs() < 1e-3 && (g - want_g).abs() < 1e-3,
                "variant `{branch}` expected ({want_r}, {want_g}), got ({r}, {g})"
            );
        }

        // Save `dig_sand` cleanly to a brand-new project directory on disk.
        let saved = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "save",
                "target": "dig_sand",
                "dir": save_dir.display().to_string()
            }),
        )
        .expect("save dig_sand");
        assert_eq!(saved["branch"], "dig_sand");
        let saved_text = std::fs::read_to_string(save_dir.join("scene.esn")).unwrap();
        assert!(saved_text.contains("sand_grid"), "saved file: {saved_text}");

        // Atomically merge winning topology (`dig_sdf`) into `main`.
        handle(
            &mut session,
            &json!({ "op": "universe", "action": "merge", "from": "dig_sdf", "into": "main", "checkout": true }),
        )
        .expect("merge dig_sdf into main");
        handle(&mut session, &json!({ "op": "evaluate" })).expect("eval merged main");
        let merged_read = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .expect("read merged main");
        assert!(
            (merged_read["values"][0][1].as_f64().unwrap() - 0.90).abs() < 1e-3,
            "merged main should now render dig_sdf green channel 0.90: {merged_read}"
        );

        // Verify MCP tool schemas expose envelope `"universe"` on scene ops
        // and all new actions on `universe`.
        let tools = crate::mcp::protocol_tools();
        for op_name in ["compose", "publish", "evaluate", "read", "status", "graph"] {
            let tool = tools.iter().find(|t| t.name == op_name).unwrap();
            assert!(
                tool.input_schema["properties"].get("universe").is_some(),
                "MCP tool `{op_name}` must expose `universe` routing field"
            );
        }

        // Drop all experimental branches cleanly.
        for b in ["dig_sand", "dig_sdf", "dig_mech"] {
            handle(
                &mut session,
                &json!({ "op": "universe", "action": "drop", "target": b }),
            )
            .expect("drop branch");
        }
        let final_stage = handle(
            &mut session,
            &json!({ "op": "universe", "action": "stage" }),
        )
        .expect("stage status");
        assert_eq!(final_stage["active"], false);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&save_dir);
    }

    /// Two completely independent mini-games in separate disk directories that
    /// BOTH define `game.step@1` with conflicting laws run and edit concurrently
    /// inside one `Session` with zero `KernelId` collision and zero cross-folder
    /// disk interference.
    #[test]
    fn parallel_independent_minigames_with_conflicting_kernel_ids_and_isolated_dirs() {
        let root_tmp = std::env::temp_dir().join(format!(
            "entelechy-protocol-minigames-{}",
            std::process::id()
        ));
        let dig_dir = root_tmp.join("game_dig");
        let rhythm_dir = root_tmp.join("game_rhythm");
        let _ = std::fs::remove_dir_all(&root_tmp);
        std::fs::create_dir_all(&dig_dir).unwrap();
        std::fs::create_dir_all(&rhythm_dir).unwrap();

        let dig_v1 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.80, 0.40, 0.10, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
        let rhythm_v1 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.15, 0.25, 0.95, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
        std::fs::write(dig_dir.join("scene.esn"), dig_v1).unwrap();
        std::fs::write(rhythm_dir.join("scene.esn"), rhythm_v1).unwrap();

        let mut session = Session::open(
            &dig_dir.join("scene.esn"),
            None,
            entelechy_session::DEFAULT_BUDGET_WORDS,
        );
        session.sync();

        // Spawn the second independent project from its own directory into the same Session.
        let spawned = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "spawn",
                "name": "rhythm",
                "scene": rhythm_dir.join("scene.esn").display().to_string(),
                "stage": true
            }),
        )
        .expect("spawn rhythm game");
        assert_eq!(spawned["branch"], "rhythm");
        assert_eq!(spawned["stage"]["active"], true);
        assert_eq!(spawned["stage"]["cols"], 2);
        assert_eq!(spawned["stage"]["rows"], 1);

        // Edit `rhythm` directly on disk via `"universe": "rhythm"` without touching `game_dig`!
        let rhythm_v2 = "\
kernel game.step@1 {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    compute { return vec4(0.95, 0.10, 0.85, 1.0); }\n\
}\n\
node view: game.step@1 { domain = vec2(8, 8); }\n\
output result <- view.result;\n";
        handle(
            &mut session,
            &json!({ "op": "compose", "universe": "rhythm", "text": rhythm_v2 }),
        )
        .expect("compose rhythm");

        assert_eq!(
            std::fs::read_to_string(dig_dir.join("scene.esn")).unwrap(),
            dig_v1,
            "game_dig on disk must remain untouched"
        );
        assert_eq!(
            std::fs::read_to_string(rhythm_dir.join("scene.esn")).unwrap(),
            rhythm_v2,
            "game_rhythm on disk must persist its own edit"
        );

        // Verify both independent games render their own conflicting `game.step@1` cleanly!
        handle(
            &mut session,
            &json!({ "op": "evaluate", "universe": "main" }),
        )
        .unwrap();
        let dig_px = handle(
            &mut session,
            &json!({ "op": "read", "universe": "main", "from": 0, "count": 1 }),
        )
        .unwrap();
        handle(
            &mut session,
            &json!({ "op": "evaluate", "universe": "rhythm" }),
        )
        .unwrap();
        let rhythm_px = handle(
            &mut session,
            &json!({ "op": "read", "universe": "rhythm", "from": 0, "count": 1 }),
        )
        .unwrap();

        assert!(
            (dig_px["values"][0][0].as_f64().unwrap() - 0.80).abs() < 1e-3,
            "dig must keep r=0.80, got {dig_px}"
        );
        assert!(
            (rhythm_px["values"][0][2].as_f64().unwrap() - 0.85).abs() < 1e-3,
            "rhythm must render updated b=0.85, got {rhythm_px}"
        );

        let _ = std::fs::remove_dir_all(&root_tmp);
    }

    #[test]
    fn multiverse_pagination_prefix_staging_and_sleep_over_protocol() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-stage-pages-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene = "\
param gain: Float = 1.0;
node zero: Grid<Float> { domain = vec2(4, 4); }
node acc: kernel {
    requires { field.read; field.write; }
    input prev: Grid<Float> <~ acc.result from zero.result;
    param gain: Float = gain;
    output result: Grid<Float>;
    compute { return sample(prev) + gain; }
}
node pic: kernel {
    requires { field.read; field.write; }
    input a: Grid<Float> <- acc.result;
    output result: Image;
    compute {
        let v = clamp(sample(a) * 0.1, 0.0, 1.0);
        return vec4(v, 0.2, 0.5, 1.0);
    }
}
output result <- pic.result;
";
        let root = dir.join("scene.esn");
        std::fs::write(&root, scene).unwrap();
        let mut session = Session::open(&root, None, 4 << 20);
        session.sync();

        for i in 0..10u32 {
            let ns = if i < 6 { "dig" } else { "art" };
            handle(
                &mut session,
                &json!({
                    "op": "universe",
                    "action": "fork",
                    "name": format!("{ns}/v{i}"),
                    "from": "main",
                    "isolate": true,
                    "params": { "gain": (i + 1) as f64 }
                }),
            )
            .unwrap();
        }

        // Mount all 11 universes with page_size = 4 (3 pages).
        let st = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "stage",
                "all": true,
                "page_size": 4
            }),
        )
        .unwrap();
        assert_eq!(st["total_branches"], 11);
        assert_eq!(st["page_size"], 4);
        assert_eq!(st["total_pages"], 3);
        assert_eq!(st["page"], 0);
        assert_eq!(st["tiles"].as_array().unwrap().len(), 4);

        // Jump to page 2 (0-based, final 3 worlds).
        let p2 = handle(
            &mut session,
            &json!({ "op": "universe", "action": "stage", "page": 2 }),
        )
        .unwrap();
        assert_eq!(p2["page"], 2);
        assert_eq!(p2["tiles"].as_array().unwrap().len(), 3);

        // Fullscreen mode (`enabled: false`) + page flip must STILL switch active HEAD!
        let fs_p0 = handle(
            &mut session,
            &json!({ "op": "universe", "action": "stage", "enabled": false, "page": 0 }),
        )
        .unwrap();
        assert_eq!(fs_p0["active"], false);
        let head_p0 = fs_p0["focused_branch"].as_str().unwrap().to_owned();
        let fs_p1 = handle(
            &mut session,
            &json!({ "op": "universe", "action": "stage", "page": 1 }),
        )
        .unwrap();
        let head_p1 = fs_p1["focused_branch"].as_str().unwrap().to_owned();
        assert_ne!(head_p0, head_p1, "fullscreen page flip must advance focus");
        let st_after = handle(
            &mut session,
            &json!({ "op": "universe", "action": "status" }),
        )
        .unwrap();
        assert_eq!(
            st_after["head"]["branch"].as_str(),
            Some(head_p1.as_str()),
            "fullscreen page flip must switch active HEAD branch"
        );

        // `attention` reports the active focused universe and stage page directly!
        let att = handle(&mut session, &json!({ "op": "attention" })).unwrap();
        assert_eq!(att["universe"].as_str(), Some(head_p1.as_str()));
        assert_eq!(att["stage"]["page"], 1);
        assert_eq!(att["stage"]["total_pages"], 3);
        assert_eq!(att["stage"]["total_branches"], 11);

        // Filter stage to `dig/` namespace only (6 worlds -> 2 pages at page_size 4).
        let dig = handle(
            &mut session,
            &json!({ "op": "universe", "action": "stage", "prefix": "dig/" }),
        )
        .unwrap();
        assert_eq!(dig["total_branches"], 6);
        assert_eq!(dig["total_pages"], 2);

        // Sleep off-stage branches over protocol.
        let slept = handle(
            &mut session,
            &json!({ "op": "universe", "action": "sleep" }),
        )
        .unwrap();
        assert_eq!(slept["action"], "sleep");
        assert!(slept["slept_branches"].is_array());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scoped_trial_commit_auto_isolates_forked_universe_without_moving_head() {
        let dir =
            std::env::temp_dir().join(format!("entelechy_scoped_trial_iso_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            "node draw: kernel {\n  requires { field.write; }\n  output result: Image;\n  domain = vec2(2, 2);\n  compute { return vec4(1.0, 0.0, 0.0, 1.0); }\n}\noutput result <- draw.result;\n",
        )
        .unwrap();

        let mut session = Session::open(&scene_path, None, 1_048_576);
        let _ = session.sync();

        let forked = handle(
            &mut session,
            &json!({ "op": "universe", "action": "fork", "name": "exp" }),
        )
        .unwrap();
        assert_eq!(forked["branch"], "exp");

        // Commit a `trial` targeted exclusively at `"exp"` while HEAD stays on `"main"`.
        let committed = handle(
            &mut session,
            &json!({
                "op": "trial",
                "universe": "exp",
                "commit": true,
                "steps": 1,
                "text": "node draw: kernel {\n  requires { field.write; }\n  output result: Image;\n  domain = vec2(2, 2);\n  compute { return vec4(0.0, 1.0, 0.0, 1.0); }\n}\noutput result <- draw.result;\n"
            }),
        )
        .unwrap();
        assert_eq!(committed["passed"], true);
        assert_eq!(committed["committed"], true);

        // HEAD must remain on `main` with its original red law completely intact.
        let st = handle(
            &mut session,
            &json!({ "op": "universe", "action": "status" }),
        )
        .unwrap();
        assert_eq!(st["head"]["branch"], "main");
        let main_doc = handle(
            &mut session,
            &json!({ "op": "document", "universe": "main" }),
        )
        .unwrap();
        let exp_doc = handle(
            &mut session,
            &json!({ "op": "document", "universe": "exp" }),
        )
        .unwrap();
        assert!(
            main_doc["text"]
                .as_str()
                .unwrap()
                .contains("vec4(1.0, 0.0, 0.0, 1.0)"),
            "main document must remain isolated from forked trial commit"
        );
        assert!(
            exp_doc["text"]
                .as_str()
                .unwrap()
                .contains("vec4(0.0, 1.0, 0.0, 1.0)"),
            "exp document must reflect committed scoped trial"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn status_reports_pq_capsule_provenance_without_panicking_on_bundled_session() {
        use entelechy_session::Store;
        use entelechy_session::capsule::SandboxPolicy;
        use entelechy_session::pq::{PqKeyPair, SuiteId};
        use std::sync::Arc;

        let mem = Arc::new(entelechy_session::Memory::default());
        let root = std::path::PathBuf::from("/virtual/proto_pq/scene.esn");
        let kern = std::path::PathBuf::from("/virtual/proto_pq/kernels/k.ent");
        mem.write(
            &kern,
            b"kernel protopq.k@1 {\n  requires { field.write; }\n  output out: Image;\n  compute { return vec4(0.2, 0.4, 0.6, 1.0); }\n}\n",
        )
        .unwrap();
        mem.write(
            &root,
            b"use \"kernels/k.ent\";\nnode n: protopq.k@1 { domain = vec2(4, 4); }\noutput main <- n.out;\n",
        )
        .unwrap();
        let built = Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut src = Session::open_in(mem, &root, None, built.runtime);
        let _ = src.sync();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x33; 48]);
        let wire = src
            .pack_capsule(Some("Protocol PQ World"), None, true, true, Vec::new(), &kp)
            .unwrap()
            .encode();

        let mut loaded = Session::open_capsule(
            &wire,
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
            false,
            &SandboxPolicy::zero_trust(),
        )
        .unwrap();
        let st = handle(&mut loaded.session, &json!({ "op": "status" })).unwrap();
        assert_eq!(st["loaded"], true);
        assert!(st["scene"].as_str().unwrap().starts_with("ent://"));
        assert_eq!(st["capsule"]["suite"], "ml-dsa-65");
        assert_eq!(st["capsule"]["standard"], "NIST FIPS 204");
        assert_eq!(st["capsule"]["title"], "Protocol PQ World");
        assert_eq!(st["capsule"]["sandboxed"], true);
        assert_eq!(st["capsule"]["forkable"], true);
        assert_eq!(st["capsule"]["packages"], json!([]));
    }

    #[test]
    fn verify_op_and_status_packages_lineage_round_trip() {
        use entelechy_session::capsule::{PackageArchive, PackageMeta, SandboxPolicy};
        use entelechy_session::pq::{PqKeyPair, SuiteId};
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-pkg-lineage-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);
        let pkg = PackageArchive::pack(
            PackageMeta {
                name: "proto_organ".to_owned(),
                edition: 1,
                language: 1,
                ir: 1,
                capabilities: vec!["field.write".to_owned()],
            },
            vec![
                (
                    "package.esn".to_owned(),
                    b"package proto_organ@1 { language = 1; ir = 1; }\nuse \"k.ent\";\n".to_vec(),
                ),
                (
                    "k.ent".to_owned(),
                    b"kernel proto_organ.fill@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.1, 0.7, 0.3, 1.0); }\n}\n".to_vec(),
                ),
            ],
            Some(&kp),
        )
        .unwrap();
        let pkg_bytes = pkg.encode();
        let pkg_path = dir.join("proto_organ.entpkg");
        std::fs::write(&pkg_path, &pkg_bytes).unwrap();

        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            "use \"proto_organ.entpkg\";\nnode n: proto_organ.fill@1 { domain = vec2(4, 4); }\noutput main <- n.result;\n",
        )
        .unwrap();

        let store = Arc::new(entelechy_session::Disk::with_packages(vec![dir.clone()]));
        let built = Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut s = Session::open_in(store, &scene_path, None, built.runtime);
        let _ = s.sync();

        // 1. Document-backed session surfaces mounted `.entpkg` lineage in `status`.
        let st = handle(&mut s, &json!({ "op": "status" })).unwrap();
        assert_eq!(st["packages"][0]["name"], "proto_organ");
        assert_eq!(
            st["packages"][0]["author_fingerprint"],
            kp.public.fingerprint()
        );

        // 2. Protocol `verify` op verifies `.entpkg` and rejects tampered bytes.
        let v_pkg = handle(
            &mut s,
            &json!({ "op": "verify", "target": pkg_path.to_str().unwrap() }),
        )
        .unwrap();
        assert_eq!(v_pkg["kind"], "package");
        assert_eq!(v_pkg["verified"], true);
        assert_eq!(v_pkg["name"], "proto_organ");
        assert_eq!(v_pkg["signed"], true);
        assert_eq!(v_pkg["author_fingerprint"], kp.public.fingerprint());

        // 3. Packed `.entc` inherits lineage and exposes it in both `verify` and `status`.
        let cap_bytes = s
            .pack_capsule(Some("Lineage Scene"), None, true, true, Vec::new(), &kp)
            .unwrap()
            .encode();
        let cap_path = dir.join("lineage.entc");
        std::fs::write(&cap_path, &cap_bytes).unwrap();
        let v_cap = handle(
            &mut s,
            &json!({ "op": "verify", "target": cap_path.to_str().unwrap() }),
        )
        .unwrap();
        assert_eq!(v_cap["kind"], "capsule");
        assert_eq!(v_cap["packages"][0]["name"], "proto_organ");
        assert_eq!(v_cap["packages"][0]["pkg_hash"], v_pkg["pkg_hash"]);

        let mut loaded = Session::open_capsule(
            &cap_bytes,
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
            false,
            &SandboxPolicy::zero_trust(),
        )
        .unwrap();
        let cap_st = handle(&mut loaded.session, &json!({ "op": "status" })).unwrap();
        assert_eq!(cap_st["capsule"]["packages"][0]["name"], "proto_organ");
        assert_eq!(cap_st["packages"][0]["pkg_hash"], v_pkg["pkg_hash"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_multi_kernel_publish_swaps_all_or_none_and_status_reports_bottleneck() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-atomic-batch-publish-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Float>;
    compute { return 0.25; }
}
kernel pair.cons@1 {
    requires { field.read; field.write; }
    input src: Grid<Float>;
    output picture: Image;
    compute {
        let v = sample(src);
        return vec4(v, 0.0, 0.0, 1.0);
    }
}
node p: pair.prod@1 { domain = vec2(4, 4); }
node c: pair.cons@1 { src <- p.val; domain = vec2(4, 4); }
output result <- c.picture;
";
        let scene_path = dir.join("scene.esn");
        std::fs::write(&scene_path, scene).unwrap();
        let built = Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut session = Session::open_in(
            std::sync::Arc::new(entelechy_session::Disk::default()),
            &scene_path,
            None,
            built.runtime,
        );
        let _ = session.sync();

        let before_ks = handle(&mut session, &json!({ "op": "kernels" })).unwrap();
        let gen_of = |id: &str| {
            before_ks["kernels"]
                .as_array()
                .unwrap()
                .iter()
                .find(|k| k["id"] == id)
                .unwrap()["generation"]
                .as_u64()
                .unwrap()
        };
        let prod_g = gen_of("pair.prod@1");
        let cons_g = gen_of("pair.cons@1");

        // 1. Atomic multi-kernel interface change (Float -> Vec4 across producer & consumer) succeeds in one revision!
        let prod_v2 = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Vec4>;
    compute { return vec4(0.8, 0.4, 0.2, 1.0); }
}";
        let cons_v2 = "\
kernel pair.cons@1 {
    requires { field.read; field.write; }
    input src: Grid<Vec4>;
    output picture: Image;
    compute { return sample(src); }
}";
        let batch_ok = handle(
            &mut session,
            &json!({
                "op": "publish",
                "sources": [
                    { "source": prod_v2, "expect": prod_g },
                    { "source": cons_v2, "expect": cons_g }
                ]
            }),
        )
        .expect("atomic batch publish");
        assert_eq!(batch_ok["atomic"], true);
        assert_eq!(batch_ok["count"], 2);
        let prod_g2 = batch_ok["published"][0]["generation"].as_u64().unwrap();
        let cons_g2 = batch_ok["published"][1]["generation"].as_u64().unwrap();
        assert!(prod_g2 > prod_g);
        assert!(cons_g2 > cons_g);

        let _ = handle(&mut session, &json!({ "op": "evaluate" })).expect("evaluate after swap");
        // `status.last_frame` exposes structured `device`, `bottleneck`, and `nodes[].share_pct`.
        let st = handle(&mut session, &json!({ "op": "status" })).unwrap();
        assert!(st["last_frame"]["device"].is_object());
        assert!(st["last_frame"]["bottleneck"]["node"].is_string());
        assert!(st["last_frame"]["nodes"][0]["share_pct"].is_number());
        let px = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        assert!((px["values"][0][0].as_f64().unwrap() - 0.8).abs() < 1e-4);

        // 2. Failing second kernel (stale expect) refuses the ENTIRE batch — first kernel stays untouched!
        let prod_v3 = "\
kernel pair.prod@1 {
    requires { field.write; }
    output val: Grid<Vec4>;
    compute { return vec4(0.1, 0.9, 0.1, 1.0); }
}";
        let stale_err = handle(
            &mut session,
            &json!({
                "op": "publish",
                "sources": [
                    { "source": prod_v3, "expect": prod_g2 },
                    { "source": cons_v2, "expect": 99 }
                ]
            }),
        )
        .unwrap_err();
        assert!(stale_err["message"].as_str().unwrap().contains("99"));

        // Confirm `pair.prod@1` stayed untouched at generation 2 (0.8 red, not 0.1)!
        let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let px2 = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        assert!((px2["values"][0][0].as_f64().unwrap() - 0.8).abs() < 1e-4);

        // 3. `attention` change-aware `include_frame: "if_changed"` skips unchanged and attaches PNG on change!
        let att_png = handle(
            &mut session,
            &json!({ "op": "attention", "include_frame": true }),
        )
        .unwrap();
        let vseq = att_png["visual_seq"].as_u64().unwrap();
        assert_eq!(att_png["frame"]["format"], "png");
        assert!(att_png["frame"]["luma_mean"].as_f64().unwrap() > 0.3);
        let promoted = crate::mcp::tool_result(Ok(att_png.clone()));
        assert_eq!(promoted["content"][1]["type"], "image");
        assert_eq!(promoted["content"][1]["mimeType"], "image/png");

        let att_same = handle(
            &mut session,
            &json!({ "op": "attention", "since_visual": vseq, "include_frame": "if_changed" }),
        )
        .unwrap();
        assert_eq!(att_same["frame"]["unchanged"], true);
        assert!(att_same["frame"].get("data").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refused_multi_document_compose_retains_draft_and_retries_with_single_file_edit() {
        let (dir, mut session) = session("compose_draft_retry");
        session.sync();

        let doc_a = "fn base_val() -> Int { return 3; }\n";
        let doc_b_broken = "\
use \"a.ent\";
fn helper() -> Int { return undefined_sym; }
kernel draft.run@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return base_val() + helper(); }
}
";
        let scene_new = "\
use \"kernels/b.ent\";
node run: draft.run@1 { domain = 1; }
output result <- run.result;
";

        // 1. Atomic multi-file compose fails in `kernels/b.ent`: nothing reaches disk,
        //    but all three candidate documents stay staged in memory under `draft`.
        let err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "kernels/a.ent", "text": doc_a },
                    { "path": "kernels/b.ent", "text": doc_b_broken },
                    { "text": scene_new }
                ]
            }),
        )
        .unwrap_err();
        assert_eq!(err["written"], false, "{err}");
        assert!(!dir.join("kernels/a.ent").exists());
        assert!(!dir.join("kernels/b.ent").exists());
        let draft_id = err["draft"].as_str().expect("refusal carries draft id");
        assert!(!draft_id.is_empty());
        assert_eq!(
            err["draft_documents"],
            json!(["kernels/a.ent", "kernels/b.ent", "scene.esn"])
        );

        // 2. Patch ONLY `kernels/b.ent` using a declarative target-less upsert edit
        //    directly on the staged draft text — no need to resend `a.ent` or `scene.esn`!
        let ok = handle(
            &mut session,
            &json!({
                "op": "compose",
                "draft": draft_id,
                "path": "kernels/b.ent",
                "edits": [{
                    "text": "fn extra() -> Int { return 4; }\nfn helper() -> Int { return extra(); }"
                }]
            }),
        )
        .unwrap();
        assert_eq!(ok["written"], true, "{ok}");
        assert!(dir.join("kernels/a.ent").exists());
        assert!(dir.join("kernels/b.ent").exists());

        let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let read = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        assert_eq!(read["values"], json!([7]), "{read}");

        // 3. Draft is automatically cleared once committed.
        let gone =
            handle(&mut session, &json!({ "op": "compose", "draft": draft_id })).unwrap_err();
        assert!(
            gone["message"]
                .as_str()
                .unwrap()
                .contains("no compose draft is staged"),
            "{gone}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refused_multi_document_compose_retains_valid_siblings_when_one_edit_fails() {
        let (dir, mut session) = session("compose_draft_partial");
        session.sync();

        let good_kernel = "\
kernel sibling.one@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 42; }
}
";
        // `kernels/good.ent` resolves cleanly while `scene.esn` has a bad removal edit.
        let err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "kernels/good.ent", "text": good_kernel },
                    { "edits": [{ "node": "does_not_exist", "text": null }] }
                ]
            }),
        )
        .unwrap_err();
        assert_eq!(err["written"], false, "{err}");
        assert!(!dir.join("kernels/good.ent").exists());
        assert_eq!(err["draft_documents"], json!(["kernels/good.ent"]));

        // Resume active draft via `draft: true` and send only the fixed scene edits.
        let ok = handle(
            &mut session,
            &json!({
                "op": "compose",
                "draft": true,
                "edits": [{
                    "text": "use \"kernels/good.ent\";\nnode answer: sibling.one@1 { domain = 1; }\noutput result <- answer.result;"
                }]
            }),
        )
        .unwrap();
        assert_eq!(ok["written"], true, "{ok}");
        let _ = handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let read = handle(
            &mut session,
            &json!({ "op": "read", "output": "result", "from": 0, "count": 1 }),
        )
        .unwrap();
        assert_eq!(read["values"], json!([42]), "{read}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compose_draft_guards_external_edits_isolates_plain_compose_and_clears() {
        let (dir, mut session) = session("compose_draft_guards");
        session.sync();

        let err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "kernels/ok.ent", "text": "fn k() -> Int { return 1; }\n" },
                    { "text": "use \"kernels/ok.ent\";\nnode broken: missing.k@1 {}\noutput result <- broken.result;\n" }
                ]
            }),
        )
        .unwrap_err();
        let draft_id = err["draft"].as_str().unwrap().to_owned();

        // Wrong draft id is refused and echoes the active draft id.
        let wrong = handle(
            &mut session,
            &json!({ "op": "compose", "draft": "deadbeef" }),
        )
        .unwrap_err();
        assert_eq!(wrong["draft"], draft_id, "{wrong}");

        // External disk edit to a staged untouched file blocks stale draft resume.
        let scene_path = dir.join("scene.esn");
        let original = std::fs::read_to_string(&scene_path).unwrap();
        std::fs::write(&scene_path, format!("// external edit\n{original}")).unwrap();
        let stale = handle(
            &mut session,
            &json!({
                "op": "compose",
                "draft": draft_id,
                "path": "kernels/ok.ent",
                "text": "fn k() -> Int { return 2; }\n"
            }),
        )
        .unwrap_err();
        assert!(
            stale["message"]
                .as_str()
                .unwrap()
                .contains("changed in the store"),
            "{stale}"
        );

        // Explicit discard with `draft: null` clears it cleanly.
        let cleared = handle(&mut session, &json!({ "op": "compose", "draft": null })).unwrap();
        assert_eq!(cleared["draft_cleared"], true);
        assert_eq!(cleared["written"], false);
        let cleared_again =
            handle(&mut session, &json!({ "op": "compose", "draft": null })).unwrap();
        assert_eq!(cleared_again["draft_cleared"], false);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quickstart_guide_templates_compile_and_run_cleanly_and_overflow_carries_wrap_hint() {
        let (dir, mut session) = session("quickstart-verify");
        session.sync();

        let ans = handle(&mut session, &json!({ "op": "help", "name": "quickstart" })).unwrap();
        let guide = ans["guide"].as_str().expect("quickstart guide text");
        assert!(guide.contains("mul_wrap") && guide.contains("loop count with acc = init"));

        // Extract every ```ent ... ``` / ```esn ... ``` pair from the guide and
        // verify each compiles and evaluates cleanly in a real session.
        let mut blocks: Vec<(&str, String)> = Vec::new();
        let mut rest = guide;
        while let Some(open) = rest.find("```") {
            let after_open = &rest[open + 3..];
            let Some(nl) = after_open.find('\n') else {
                break;
            };
            let lang = after_open[..nl].trim();
            let body_start = &after_open[nl + 1..];
            let Some(close) = body_start.find("\n```") else {
                break;
            };
            if lang == "ent" || lang == "esn" {
                blocks.push((lang, body_start[..close].to_owned()));
            }
            rest = &body_start[close + 4..];
        }
        assert_eq!(
            blocks.len(),
            6,
            "expected 3 paired (ent, esn) starter templates in quickstart"
        );

        let ent_paths = ["kernels/pic.ent", "kernels/game.ent", "kernels/audio.ent"];
        for (pair_idx, pair) in blocks.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0].0, "ent");
            assert_eq!(pair[1].0, "esn");
            let composed = handle(
                &mut session,
                &json!({
                    "op": "compose",
                    "documents": [
                        { "path": ent_paths[pair_idx], "text": pair[0].1 },
                        { "text": pair[1].1 }
                    ]
                }),
            )
            .unwrap_or_else(|e| panic!("quickstart template {pair_idx} failed to compose: {e}"));
            assert_eq!(composed["written"], true);
            handle(
                &mut session,
                &json!({ "op": "evaluate", "window": [32, 18], "time": 0.25 }),
            )
            .unwrap_or_else(|e| panic!("quickstart template {pair_idx} failed to evaluate: {e}"));
        }

        // Runtime integer overflow keeps its exact message and attaches a wrapping hint.
        let overflow_scene = "node boom: kernel {\n\
            requires { field.write; }\n\
            output result: Rows<Int>;\n\
            domain = 4;\n\
            compute { return (element() + 1) * 2000000000; }\n\
        }\n\
        output result <- boom.result;\n";
        handle(
            &mut session,
            &json!({ "op": "compose", "text": overflow_scene }),
        )
        .unwrap();
        let err = handle(&mut session, &json!({ "op": "evaluate" })).unwrap_err();
        assert!(
            err["message"]
                .as_str()
                .unwrap()
                .contains("integer overflow"),
            "{err}"
        );
        assert!(
            err["hint"].as_str().unwrap().contains("mul_wrap"),
            "expected wrapping builtin hint on integer overflow: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_type_error_preview_stays_concise() {
        let (dir, mut session) = session("oversized_preview");
        let _ = session.sync();
        let huge = "a".repeat(5000);
        let err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": { "kernels/big.ent": huge }
            }),
        )
        .unwrap_err();
        let msg = err["message"].as_str().unwrap();
        assert!(
            msg.len() < 512,
            "error message should summarize oversized object, got {} bytes",
            msg.len()
        );
        assert!(
            msg.contains("object with 1 key: \"kernels/big.ent\""),
            "expected concise key summary, got: {msg}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_png_alpha_false_produces_opaque_rgb() {
        let (dir, mut session) = session("read_png_alpha_false");
        let _ = session.sync();
        handle(
            &mut session,
            &json!({
                "op": "compose",
                "text": "node hdr: kernel {\n\
                    requires { field.write; }\n\
                    output result: Image;\n\
                    domain = vec2(2, 2);\n\
                    compute { return vec4(1.0, 0.5, 0.0, 0.0); }\n\
                }\n\
                output result <- hdr.result;\n"
            }),
        )
        .unwrap();
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();

        let transparent = handle(&mut session, &json!({ "op": "read", "format": "png" })).unwrap();
        let raw_t = crate::organ::decode_base64(transparent["data"].as_str().unwrap()).unwrap();
        let dec_t = entelechy_formats::png::decode(&raw_t).unwrap();
        assert_eq!(dec_t.channels, 4);
        assert_eq!(dec_t.samples[3], 0.0);

        let opaque = handle(
            &mut session,
            &json!({ "op": "read", "format": "png", "alpha": false }),
        )
        .unwrap();
        let raw_o = crate::organ::decode_base64(opaque["data"].as_str().unwrap()).unwrap();
        let dec_o = entelechy_formats::png::decode(&raw_o).unwrap();
        assert_eq!(dec_o.channels, 4);
        assert!((dec_o.samples[0] - 1.0).abs() < 0.02);
        assert!((dec_o.samples[1] - 0.5).abs() < 0.02);
        assert_eq!(dec_o.samples[3], 1.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn virtual_stage_and_capsule_fork_emit_honest_uris_and_verify_ir_modules() {
        use std::path::PathBuf;
        use std::sync::Arc;

        use entelechy_session::capsule::{Capsule, CapsuleForkMode, open_verified_capsule_session};
        use entelechy_session::pq::{PqKeyPair, SuiteId};
        use entelechy_session::{Kept, SessionOptions, Store};

        // 1. Pure-memory empty stage reports `storage: "memory"` and `mem://stage/...` URIs.
        let kept = Arc::new(Kept::new(Arc::new(entelechy_session::Disk::default())));
        let stage_root = PathBuf::from("__stage__/scene.esn");
        kept.write(
            &stage_root,
            b"node n: kernel {\n\
                requires { field.write; }\n\
                output result: Image;\n\
                domain = vec2(2, 2);\n\
                compute { return vec4(0.2, 0.4, 0.8, 1.0); }\n\
            }\n\
            output result <- n.result;\n",
        )
        .unwrap();
        let opts = SessionOptions {
            scene: Some(stage_root),
            ..SessionOptions::default()
        };
        let runtime = Session::runtime_for("cpu", opts.limits).unwrap();
        let mut mem_session = opts.open_over_in(runtime, kept).unwrap();
        let _ = mem_session.sync();

        let st = handle(&mut mem_session, &json!({ "op": "status" })).unwrap();
        assert_eq!(st["storage"], "memory");
        assert_eq!(st["scene"], "mem://stage/scene.esn");
        assert!(
            st["watched"]
                .as_array()
                .unwrap()
                .iter()
                .all(|w| w.as_str().unwrap().starts_with("mem://stage/")),
            "watched paths must use mem://stage/ URI: {}",
            st["watched"]
        );

        let composed = handle(
            &mut mem_session,
            &json!({
                "op": "compose",
                "documents": [
                    {
                        "path": "kernels/k.ent",
                        "text": "kernel stage.k@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return vec4(0.1, 0.8, 0.3, 1.0); }\n}\n"
                    },
                    {
                        "path": "scene.esn",
                        "text": "use \"kernels/k.ent\";\nnode n: stage.k@1 { domain = vec2(2, 2); }\noutput result <- n.result;\n"
                    }
                ]
            }),
        )
        .unwrap();
        assert_eq!(composed["path"], "mem://stage/scene.esn");
        assert!(
            composed["documents"]
                .as_array()
                .unwrap()
                .iter()
                .all(|d| d["path"].as_str().unwrap().starts_with("mem://stage/")),
            "compose documents must use mem://stage/ URI: {}",
            composed["documents"]
        );

        // 2. Pack to .entc, verify reports `ir_modules`, and live-fork reports `fork://ent/...`.
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);
        let capsule = mem_session
            .pack_capsule(Some("URI Test"), None, true, true, Vec::new(), &kp)
            .unwrap();
        let wire = capsule.encode();
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-verify-ir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entc_path = dir.join("world.entc");
        std::fs::write(&entc_path, &wire).unwrap();

        let ver = handle(
            &mut mem_session,
            &json!({ "op": "verify", "target": entc_path.to_str().unwrap() }),
        )
        .unwrap();
        assert_eq!(ver["verified"], true);
        assert_eq!(ver["ir_modules"], 1);

        let verified = Capsule::verify(&wire).unwrap();
        let hash_hex = verified.trust.world_hash_hex();
        let mut opened = open_verified_capsule_session(
            verified,
            &SessionOptions::default(),
            "cpu",
            CapsuleForkMode::RequireFork,
        )
        .unwrap();
        let fork_st = handle(&mut opened.session, &json!({ "op": "status" })).unwrap();
        assert_eq!(fork_st["storage"], "fork");
        assert_eq!(fork_st["scene"], format!("fork://ent/{hash_hex}/scene.esn"));
        assert!(
            fork_st["watched"].as_array().unwrap().iter().all(|w| w
                .as_str()
                .unwrap()
                .starts_with(&format!("fork://ent/{hash_hex}/"))),
            "forked watched paths must use fork://ent/ URI: {}",
            fork_st["watched"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_data_inputs_shadow_validation_and_zero_recompile_hot_reload() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-data-layer-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            "node base: kernel {\n\
                requires { field.write; }\n\
                output result: Image;\n\
                domain = vec2(2, 2);\n\
                compute { return vec4(0.1, 0.1, 0.1, 1.0); }\n\
            }\n\
            output result <- base.result;\n",
        )
        .unwrap();

        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_with(&scene_path, None, runtime);
        session.restrict_reads().unwrap();
        let _ = session.sync();

        let scene_with_csv = "\
struct Swatch { r: Float; g: Float; b: Float; }
input palette: Rows<Swatch> = \"data/palette.csv\";
node draw: kernel {
    requires { field.read; field.write; }
    input pal: Rows<Swatch> <- palette;
    output result: Image;
    domain = vec2(2, 2);
    compute {
        let s = at(pal, 0);
        return vec4(s.r, s.g, s.b, 1.0);
    }
}
output result <- draw.result;
";

        // 1. Zero-trust: undeclared orphan CSV, binary file, and path escape are refused.
        let orphan_err = handle(
            &mut session,
            &json!({
                "op": "trial",
                "commit": true,
                "documents": [
                    { "path": "data/orphan.csv", "text": "x\n1\n" },
                    { "path": "scene.esn", "text": "node b: kernel {\n requires { field.write; }\n output result: Image;\n domain = vec2(2, 2);\n compute { return vec4(0.2, 0.2, 0.2, 1.0); }\n}\noutput result <- b.result;\n" }
                ]
            }),
        )
        .unwrap();
        assert_eq!(
            orphan_err["passed"], false,
            "undeclared orphan CSV must be refused"
        );

        let bin_err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "data/pic.png", "text": "not-binary" },
                    { "path": "scene.esn", "text": scene_with_csv }
                ]
            }),
        );
        assert!(bin_err.is_err(), "binary asset extension must be refused");

        let escape_err = handle(
            &mut session,
            &json!({
                "op": "compose",
                "documents": [
                    { "path": "../escape.csv", "text": "r,g,b\n1,0,0\n" },
                    { "path": "scene.esn", "text": scene_with_csv }
                ]
            }),
        );
        assert!(
            escape_err.is_err(),
            "path outside scene directory must be refused"
        );

        // 2. Atomic creation of `data/palette.csv` + wiring in `scene.esn` in ONE `trial`.
        let initial_csv = "r,g,b\n0.25,0.75,0.5\n";
        let atomic = handle(
            &mut session,
            &json!({
                "op": "trial",
                "steps": 1,
                "commit": true,
                "documents": [
                    { "path": "data/palette.csv", "text": initial_csv },
                    { "path": "scene.esn", "text": scene_with_csv }
                ]
            }),
        )
        .unwrap();
        assert_eq!(
            atomic["passed"], true,
            "atomic CSV+scene trial failed: {atomic}"
        );
        assert_eq!(atomic["committed"], true);
        assert!(
            atomic["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "loaded" && e["name"] == "palette"),
            "expected loaded event for palette: {}",
            atomic["events"]
        );

        let all_docs = handle(&mut session, &json!({ "op": "document", "all": true })).unwrap();
        let editable = all_docs["editable_inputs"].as_array().unwrap();
        assert!(
            editable
                .iter()
                .any(|d| d["path"] == "data/palette.csv" && d["text"] == initial_csv),
            "editable_inputs must expose newly declared data/palette.csv: {all_docs}"
        );

        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let px0 = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
        let ch0 = px0["summary"].as_array().unwrap();
        assert!((ch0[0]["mean"].as_f64().unwrap() - 0.25).abs() < 1e-3);
        assert!((ch0[1]["mean"].as_f64().unwrap() - 0.75).abs() < 1e-3);

        // 3. Malformed CSV edit is rejected inside Shadow Trial Gate 1 with exact line number;
        // disk and live output remain untouched.
        let bad_csv = "r,g,b\nnot_a_float,0.1,0.2\n";
        let bad_trial = handle(
            &mut session,
            &json!({
                "op": "trial",
                "steps": 1,
                "commit": true,
                "path": "data/palette.csv",
                "text": bad_csv
            }),
        )
        .unwrap();
        assert_eq!(
            bad_trial["passed"], false,
            "malformed CSV must fail shadow trial"
        );
        assert_eq!(bad_trial["committed"], false);
        assert_eq!(
            bad_trial["fault"]["line"], 2,
            "CSV fault should carry line 2: {bad_trial}"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("data/palette.csv")).unwrap(),
            initial_csv,
            "disk CSV must remain untouched after rejected shadow trial"
        );

        // 4. Valid CSV hot-reload alone commits with zero Kernel recompile (`loaded`, no `published`)
        // and updates live rendered output immediately.
        let hot_csv = "r,g,b\n0.9,0.1,0.2\n";
        let hot_trial = handle(
            &mut session,
            &json!({
                "op": "trial",
                "steps": 1,
                "commit": true,
                "path": "data/palette.csv",
                "text": hot_csv
            }),
        )
        .unwrap();
        assert_eq!(
            hot_trial["passed"], true,
            "valid CSV hot-reload failed: {hot_trial}"
        );
        assert_eq!(hot_trial["committed"], true);
        let hot_events = hot_trial["events"].as_array().unwrap();
        assert!(
            hot_events
                .iter()
                .any(|e| e["kind"] == "loaded" && e["name"] == "palette"),
            "hot-reload must emit loaded event: {hot_events:?}"
        );
        assert!(
            !hot_events.iter().any(|e| e["kind"] == "published"),
            "pure CSV hot-reload must not recompile Kernels: {hot_events:?}"
        );

        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let px1 = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
        let ch1 = px1["summary"].as_array().unwrap();
        assert!((ch1[0]["mean"].as_f64().unwrap() - 0.9).abs() < 1e-3);
        assert!((ch1[1]["mean"].as_f64().unwrap() - 0.1).abs() < 1e-3);

        // 5. Packing into a PQ capsule preserves the declared CSV input in forkable sources.
        let kp = entelechy_session::pq::PqKeyPair::from_seed(
            entelechy_session::pq::SuiteId::MlDsa65,
            &[0x55; 48],
        );
        let capsule = session
            .pack_capsule(Some("Data Layer Test"), None, true, true, Vec::new(), &kp)
            .unwrap();
        assert!(
            capsule
                .sources
                .iter()
                .any(|(p, text)| p == "data/palette.csv" && text == hot_csv),
            "capsule must bundle live CSV data input"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn typed_field_freeze_shadow_verify_zero_trust_and_capsule_fork_round_trip() {
        use entelechy_session::SessionOptions;
        use entelechy_session::capsule::{Capsule, CapsuleForkMode, open_verified_capsule_session};
        use entelechy_session::pq::{PqKeyPair, SuiteId};

        let dir = std::env::temp_dir().join(format!(
            "entelechy-protocol-typed-field-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        let gen_scene = "\
node gen: kernel {
    requires { field.write; }
    output result: Grid<Float>;
    domain = vec2(4, 4);
    compute {
        let p = coord();
        return clamp((p.x + p.y) * 0.5, 0.0, 1.0);
    }
}
node view: kernel {
    requires { field.read; field.write; }
    input h: Grid<Float> <- gen.result;
    output result: Image;
    compute {
        let v = sample(h);
        return vec4(v, v * 0.5, 0.25, 1.0);
    }
}
output result <- view.result;
";
        std::fs::write(&scene_path, gen_scene).unwrap();

        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_with(&scene_path, None, runtime);
        session.restrict_reads().unwrap();
        let init_events = session.sync();
        assert!(
            session.graph().is_some(),
            "gen_scene failed: {init_events:?}"
        );
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let baseline = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
        let base_r = baseline["summary"][0]["mean"].as_f64().unwrap();

        // 1. Zero-trust: undeclared orphan .field, wrong extension, and escape path are refused.
        let orphan = handle(
            &mut session,
            &json!({
                "op": "trial",
                "commit": true,
                "path": "data/orphan.field",
                "from_node": "gen"
            }),
        )
        .unwrap();
        assert_eq!(
            orphan["passed"], false,
            "undeclared orphan .field must fail"
        );

        let bad_ext = handle(
            &mut session,
            &json!({
                "op": "compose",
                "path": "data/not_field.png",
                "from_node": "gen"
            }),
        );
        assert!(
            bad_ext.is_err(),
            "non-.field target extension must be refused"
        );

        let escape = handle(
            &mut session,
            &json!({
                "op": "compose",
                "path": "../escape.field",
                "from_node": "gen"
            }),
        );
        assert!(escape.is_err(), "path outside scene dir must be refused");

        // 2. Atomic freeze of live `gen.result` into `data/height.field` + replacing the
        // generator node with `input height: Grid<Float> = "data/height.field";` in ONE trial!
        let frozen_scene = "\
input height: Grid<Float> = \"data/height.field\";
node view: kernel {
    requires { field.read; field.write; }
    input h: Grid<Float> <- height;
    output result: Image;
    compute {
        let v = sample(h);
        return vec4(v, v * 0.5, 0.25, 1.0);
    }
}
output result <- view.result;
";
        let frozen = handle(
            &mut session,
            &json!({
                "op": "trial",
                "steps": 1,
                "commit": true,
                "documents": [
                    { "path": "data/height.field", "from_node": "gen", "port": "result" },
                    { "path": "scene.esn", "text": frozen_scene }
                ]
            }),
        )
        .unwrap();
        assert_eq!(
            frozen["passed"], true,
            "atomic .field freeze failed: {frozen}"
        );
        assert_eq!(frozen["committed"], true);
        assert!(
            frozen["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "loaded" && e["name"] == "height"),
            "expected loaded event for frozen .field: {}",
            frozen["events"]
        );
        assert!(dir.join("data/height.field").exists());

        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let after = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
        let after_r = after["summary"][0]["mean"].as_f64().unwrap();
        assert!(
            (after_r - base_r).abs() < 1e-5,
            "frozen .field render must match live generator bit-for-bit ({after_r} vs {base_r})"
        );

        // 3. `document({ all: true })` exposes `field_inputs` with schema, domain, and channel stats.
        let docs = handle(&mut session, &json!({ "op": "document", "all": true })).unwrap();
        let field_inputs = docs["field_inputs"].as_array().unwrap();
        let entry = field_inputs
            .iter()
            .find(|f| f["path"] == "data/height.field")
            .expect("field_inputs must expose data/height.field");
        assert_eq!(entry["name"], "height");
        assert_eq!(entry["loaded"], true);
        assert_eq!(entry["shape"], "Grid");
        assert_eq!(entry["extent"], json!([4, 4, 1]));
        assert_eq!(entry["count"], 16);
        assert_eq!(entry["schema"], "f");
        assert_eq!(entry["layout"], "one float");
        assert!(entry["summary"].is_array());

        // 4. Pack into PQ `.entc` capsule and live-fork (`RequireFork`): bundled `.field`
        // input automatically materializes into the fork overlay and renders identically!
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x66; 48]);
        let capsule = session
            .pack_capsule(
                Some("Frozen Field World"),
                None,
                true,
                true,
                Vec::new(),
                &kp,
            )
            .unwrap();
        let wire = capsule.encode();
        let verified = Capsule::verify(&wire).unwrap();
        let mut opened = open_verified_capsule_session(
            verified,
            &SessionOptions::default(),
            "cpu",
            CapsuleForkMode::RequireFork,
        )
        .expect("capsule carrying .field input must live-fork losslessly");
        assert!(opened.forked_overlay);
        handle(&mut opened.session, &json!({ "op": "evaluate" })).unwrap();
        let forked_px = handle(
            &mut opened.session,
            &json!({ "op": "read", "format": "summary" }),
        )
        .unwrap();
        let forked_r = forked_px["summary"][0]["mean"].as_f64().unwrap();
        assert!(
            (forked_r - base_r).abs() < 1e-5,
            "forked capsule .field render mismatch ({forked_r} vs {base_r})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn universe_adopt_copies_sibling_kernels_and_data_without_touching_head_scene() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-protocol-adopt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let main_scene = "\
node base: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
output result <- base.result;
";
        let scene_path = dir.join("scene.esn");
        std::fs::write(&scene_path, main_scene).unwrap();

        let mut session = Session::open(&scene_path, None, 1_048_576);
        let _ = session.sync_settled();

        // Spawn a sibling RAM universe `fx` owning a reusable `.ent` Kernel and data file.
        let glow_ent = "\
kernel fx.glow@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.9, 0.4, 0.1, 1.0); }
}
";
        let fx_scene = "\
use \"kernels/glow.ent\";
node g: fx.glow@1 { domain = vec2(8, 8); }
output result <- g.result;
";
        let spawned = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "spawn",
                "name": "fx",
                "text": fx_scene,
                "documents": [
                    { "path": "kernels/glow.ent", "text": glow_ent },
                    { "path": "data/palette.csv", "text": "r,g,b\n0.9,0.4,0.1\n" }
                ]
            }),
        )
        .unwrap();
        assert_eq!(spawned["action"], "spawn");

        // Adopt only `kernels/` from `fx` into `main` (skipping `fx`'s `scene.esn`).
        let adopted = handle(
            &mut session,
            &json!({
                "op": "universe",
                "action": "adopt",
                "from": "fx",
                "path": "kernels/"
            }),
        )
        .unwrap();
        assert_eq!(adopted["action"], "adopt");
        assert_eq!(adopted["from"], "fx");
        assert_eq!(adopted["into"], "main");
        assert_eq!(adopted["copied"], json!(["kernels/glow.ent"]));

        // `main`'s original `scene.esn` is intact, and `kernels/glow.ent` is now live in `main`.
        assert_eq!(
            std::fs::read_to_string(&scene_path).unwrap(),
            main_scene,
            "adopt must not overwrite main's scene.esn"
        );
        assert!(dir.join("kernels/glow.ent").exists());

        // Wire the adopted Kernel in `main` and prove it compiles and evaluates cleanly.
        let wired_main = "\
use \"kernels/glow.ent\";
node g: fx.glow@1 { domain = vec2(8, 8); }
output result <- g.result;
";
        let composed = handle(
            &mut session,
            &json!({ "op": "compose", "path": "scene.esn", "text": wired_main }),
        )
        .unwrap();
        assert!(composed["error"].is_null());
        handle(&mut session, &json!({ "op": "evaluate" })).unwrap();
        let px = handle(&mut session, &json!({ "op": "read", "format": "summary" })).unwrap();
        let r = px["summary"][0]["mean"].as_f64().unwrap();
        assert!(
            (r - 0.9).abs() < 1e-4,
            "expected adopted glow red 0.9, got {r}"
        );

        // Adopting with no path filter copies all non-root files (both kernels/ and data/).
        let all_adopted = handle(
            &mut session,
            &json!({ "op": "universe", "action": "adopt", "from": "fx" }),
        )
        .unwrap();
        assert_eq!(
            all_adopted["copied"],
            json!(["data/palette.csv", "kernels/glow.ent"])
        );
        assert!(dir.join("data/palette.csv").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
