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
pub mod shell;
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

/// Applies a live-window non-destructive `preview` request to `play`, toggling
/// off when `node` matches the currently previewed node or is omitted/empty.
pub fn handle_window_preview(
    session: &mut Session,
    play: &mut entelechy_stage::Play,
    request: &Json,
) -> Json {
    let req_node = request
        .get("node")
        .and_then(Json::as_str)
        .filter(|s| !s.is_empty());
    let next = match req_node {
        None => None,
        Some(name) if play.preview_node().map(|n| n.0.as_str()) == Some(name) => None,
        Some(name) => Some(entelechy_graph::NodeId::from(name)),
    };
    play.set_preview_node(session, next);
    play.wake();
    json!({
        "preview": play.preview_node().map(ToString::to_string),
    })
}

/// Answers one request line with live [`entelechy_stage::Play`] window
/// context so `attention` probes, `pause`, non-destructive `preview`, crops,
/// and targeting reticles work uniformly across `entelechy-player`, self-hosted
/// Shells, and browser WASM FFI.
pub fn respond_line_with_play(
    session: &mut Session,
    play: &mut entelechy_stage::Play,
    view: entelechy_stage::View,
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
            if op == Some("pause") {
                let res = ops::check(&request).map(|()| {
                    let paused_arg = request.get("paused").and_then(Json::as_bool);
                    let time_arg = request.get("time").and_then(Json::as_f64);
                    let step_arg = request.get("step").and_then(Json::as_i64);
                    if let Some(paused) = paused_arg {
                        play.pause(paused);
                    }
                    if let Some(seconds) = time_arg {
                        play.seek(seconds);
                    }
                    if let Some(step) = step_arg {
                        play.step(step.clamp(-100_000, 100_000) as i32);
                    }
                    if paused_arg.is_none() && time_arg.is_none() && step_arg.is_none() {
                        play.pause(!play.paused());
                    }
                    json!({
                        "paused": play.paused(),
                        "time": play.time(),
                    })
                });
                return (envelope(&id, res), false);
            }
            if op == Some("preview") {
                return (
                    envelope(&id, Ok(handle_window_preview(session, play, &request))),
                    false,
                );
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
        "verify" => inspect::verify(session, request),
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
mod tests;
