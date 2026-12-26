//! Operations that run the scene: one evaluation, multi-tick headless
//! warps, and the state runs see.

use serde_json::{Value as Json, json};

use entelechy_session::{Session, StepError, StepOutcome};

use crate::request::Request;
use crate::wire::{context_of, evaluation_error, failure, place_json, report_json};

/// Whether an `evaluate` request asks for multi-tick causal state stepping
/// (`steps`, `dt`, or `until` given).
pub fn steps_asked(request: &Json) -> bool {
    request.get("steps").is_some() || request.get("dt").is_some() || request.get("until").is_some()
}

/// Evaluates the scene once, or steps causal state across `steps` ticks when
/// `steps` / `until` is given.
pub(crate) fn evaluate(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let context = context_of(session, request.json())?;
    if steps_asked(request.json()) {
        let time_given = request.get("time").is_some();
        return step_with_context(session, request.json(), &context, time_given)
            .map(|(answer, _)| answer);
    }
    if request.get("settle").and_then(Json::as_bool) == Some(true) {
        session.settle().map_err(|e| evaluation_error(&e, None))?;
    }
    // Clocked, the device times the frames as they run, from this one on.
    if let Some(clock) = request.get("clock").and_then(Json::as_bool) {
        session.set_clocked(clock);
    }
    // Measured, each node waits for the device, this evaluation alone.
    let measured = measure_asked(request.json());
    session.set_measured(measured);
    let report = match request.get("nodes").and_then(Json::as_array) {
        Some(nodes) => {
            let demand = nodes
                .iter()
                .filter_map(Json::as_str)
                .map(|node| entelechy_graph::NodeId(node.to_owned().into()))
                .collect();
            session.evaluate_for(&context, &demand)
        }
        None => session.evaluate(&context),
    };
    if measured {
        session.set_measured(false);
    }
    let report = report.map_err(|e| {
        let mut json = evaluation_error(&e, None);
        // Where in the Kernel an element failed, traced again.
        if let Some(place) = session.failure_place(&e, &context) {
            place_json(&mut json, &place);
        }
        json
    })?;
    Ok(evaluation_json(session, &report, measured))
}

/// Whether an `evaluate` request asks each node's time by the device's
/// clock (`measure: true`).
pub fn measure_asked(request: &Json) -> bool {
    request.get("measure").and_then(Json::as_bool) == Some(true)
}

/// What an `evaluate` answers: its report, whether it was measured, and
/// the latest clocked frame the device has done.
pub fn evaluation_json(
    session: &Session,
    report: &entelechy_graph::Report,
    measured: bool,
) -> Json {
    let mut answer = report_json(session, report);
    answer["measured"] = json!(measured);
    answer["device"] = device_json(session.device_times(), session.device_clock_source());
    answer
}

/// The latest clocked frame the device has done, node by node, or null.
fn device_json(
    times: Option<entelechy_session::DeviceTimes>,
    source: Option<&'static str>,
) -> Json {
    let millis = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
    match times {
        None => Json::Null,
        Some(times) => json!({
            "frame": times.frame,
            "source": source,
            "busy": millis(times.busy),
            "between": millis(times.between),
            "nodes": times.nodes.iter().map(|(node, busy)| json!({ "node": node.to_string(), "millis": millis(*busy) })).collect::<Vec<_>>(),
        }),
    }
}

/// Forgets all committed state, or one port's with `node` (and `port`,
/// default `result`).
pub(crate) fn reset(session: &mut Session, request: &Request) -> Result<Json, Json> {
    if request.get("node").is_none() {
        if request.get("port").is_some() {
            return Err(failure("`port` names a port of `node`; name the node too"));
        }
        session.reset_state();
        return Ok(json!({ "reset": true }));
    }
    let node = request.text("node")?;
    let port = match request.get("port") {
        None => "result",
        Some(port) => port
            .as_str()
            .ok_or_else(|| failure("`port` must be a string"))?,
    };
    session
        .reset_port(&entelechy_graph::NodeId(node.clone().into()), port)
        .map_err(|e| failure(e.to_string()))?;
    Ok(json!({ "reset": true, "node": node, "port": port }))
}

/// Runs a stepping `evaluate` request under `window_context` for a served
/// Player window, also returning the causal seconds advanced so the window's
/// `Play` clock advances in lockstep.
pub fn step_for_window(
    session: &mut Session,
    request: &Json,
    window_context: &entelechy_kernel::Context,
) -> Result<(Json, f64), Json> {
    crate::ops::check(request)?;
    let mut base = *window_context;
    let time_given = request.get("time").is_some();
    if let Some(t) = request.get("time").and_then(Json::as_f64) {
        base.time = t;
    }
    step_with_context(session, request, &base, time_given)
}

fn step_with_context(
    session: &mut Session,
    request: &Json,
    context: &entelechy_kernel::Context,
    time_given: bool,
) -> Result<(Json, f64), Json> {
    let until = request.get("until").and_then(Json::as_str);
    let steps = match request.get("steps") {
        Some(val) => {
            let n = val
                .as_i64()
                .ok_or_else(|| failure("`steps` must be a positive integer"))?;
            if !(1..=100_000).contains(&n) {
                return Err(failure(format!(
                    "`steps` must be between 1 and 100000, got {n}"
                )));
            }
            n as u64
        }
        // Only condition-driven stepping (`until` without `steps`) uses the
        // safety ceiling; passing `dt` alone advances a single causal tick.
        None => {
            if until.is_some() {
                100_000
            } else {
                1
            }
        }
    };
    let dt = request
        .get("dt")
        .and_then(Json::as_f64)
        .unwrap_or(1.0 / 60.0);
    if request.get("settle").and_then(Json::as_bool) == Some(true) {
        session.settle().map_err(|e| evaluation_error(&e, None))?;
    }
    let nodes: Vec<entelechy_graph::NodeId> = request
        .get("nodes")
        .and_then(Json::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Json::as_str)
                .map(|node| entelechy_graph::NodeId(node.to_owned().into()))
                .collect()
        })
        .unwrap_or_default();
    let outcome = session
        .step_state(context, time_given, steps, dt, &nodes, until)
        .map_err(|err| match err {
            StepError::Message(msg) => failure(msg),
            StepError::Evaluate {
                step,
                context: step_ctx,
                error,
            } => {
                let mut json = evaluation_error(&error, None);
                if step > 0 {
                    json["step"] = json!(step);
                    json["time"] = json!(step_ctx.time);
                }
                if let Some(place) = session.failure_place(&error, &step_ctx) {
                    place_json(&mut json, &place);
                }
                json
            }
        })?;
    let advanced_seconds = (outcome.steps as f64) * dt;
    Ok((step_json(&outcome), advanced_seconds))
}

fn step_json(outcome: &StepOutcome) -> Json {
    let mut answer = json!({
        "steps": outcome.steps,
        "active": outcome.active,
        "time": outcome.time,
        "millis": outcome.elapsed.as_secs_f64() * 1000.0,
        "stopped": outcome.stopped.as_str(),
        "executed": outcome.last.executed.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "reused": outcome.last.reused.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "committed": outcome.last.committed.iter().map(|(node, port)| json!([node.to_string(), port])).collect::<Vec<_>>(),
        "let_go": outcome.last.let_go,
    });
    if let Some(value) = outcome.until_value {
        answer["until"] = if value.is_finite() {
            json!(value)
        } else if value.is_nan() {
            json!("NaN")
        } else if value.is_sign_positive() {
            json!("Infinity")
        } else {
            json!("-Infinity")
        };
    }
    answer
}
