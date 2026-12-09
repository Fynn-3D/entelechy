//! Declarative bidirectional constraint solving & automatic causal DAG
//! synthesis (`op: "solve"`), coupled with Peak 1 reverse-mode AD (`grad`) for
//! live scene outputs.

use std::collections::BTreeMap;

use entelechy_session::{Session, SessionSolveRequest};
use serde_json::{Map, Value as Json, json};

use crate::grad::parse_bptt;
use crate::request::Request;
use crate::wire::failure;

/// Solves declarative bidirectional constraints, synthesizes the directed
/// causal execution DAG from `pins`, and optionally applies solved parameters
/// atomically to the live session.
pub(crate) fn solve(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let raw_constraints = request
        .get("constraints")
        .and_then(Json::as_array)
        .ok_or_else(|| failure("`solve` needs `constraints` (list of constraint expressions)"))?;
    let mut constraints = Vec::with_capacity(raw_constraints.len());
    for item in raw_constraints {
        let Some(s) = item.as_str() else {
            return Err(failure("each entry in `constraints` must be a string"));
        };
        constraints.push(s.to_owned());
    }

    let mut pins = BTreeMap::new();
    if let Some(obj) = request.get("pins").and_then(Json::as_object) {
        for (k, v) in obj {
            let Some(num) = v.as_f64().filter(|x| x.is_finite()) else {
                return Err(failure(format!("`pins.{k}` must be a finite number")));
            };
            pins.insert(k.clone(), num);
        }
    }

    let free = if let Some(list) = request.get("free").and_then(Json::as_array) {
        let mut vars = Vec::with_capacity(list.len());
        for item in list {
            let Some(s) = item.as_str() else {
                return Err(failure("each entry in `free` must be a string"));
            };
            vars.push(s.to_owned());
        }
        Some(vars)
    } else {
        None
    };

    let apply = request
        .get("apply")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let max_iters = match request.get("max_iters").and_then(Json::as_u64) {
        None => 120,
        Some(n) if (1..=2000).contains(&n) => n as usize,
        Some(_) => return Err(failure("`max_iters` must be in 1..=2000")),
    };
    let tolerance = match request.get("tolerance").and_then(Json::as_f64) {
        None => 1.0e-5,
        Some(t) if t.is_finite() && t > 0.0 => t,
        Some(_) => return Err(failure("`tolerance` must be a positive finite number")),
    };

    let mut context = session.last_context();
    if let Some(time) = request.get("time").and_then(Json::as_f64) {
        if !time.is_finite() {
            return Err(failure("`time` must be finite"));
        }
        context.time = time;
    }

    let bptt = parse_bptt(request)?;

    let req = SessionSolveRequest {
        constraints,
        pins,
        free,
        apply,
        max_iters,
        tolerance,
        bptt,
    };
    let outcome = session.solve_constraints(&context, &req).map_err(failure)?;

    let mut vals_obj = Map::new();
    for (k, &v) in &outcome.result.values {
        vals_obj.insert(k.clone(), if v.is_finite() { json!(v) } else { Json::Null });
    }

    let causal_plan: Vec<Json> = outcome
        .result
        .causal_plan
        .iter()
        .map(|stage| {
            json!({
                "kind": stage.kind.as_str(),
                "equations": stage.equations,
                "solved_vars": stage.solved_vars,
                "depends_on": stage.depends_on,
            })
        })
        .collect();

    let per_constraint: Vec<Json> = outcome
        .result
        .per_constraint
        .iter()
        .map(|cr| {
            json!({
                "constraint": cr.constraint,
                "residual": if cr.residual.is_finite() { json!(cr.residual) } else { Json::Null },
                "violation": if cr.violation.is_finite() { json!(cr.violation) } else { Json::Null },
                "satisfied": cr.satisfied,
            })
        })
        .collect();

    Ok(json!({
        "status": outcome.result.status.as_str(),
        "values": Json::Object(vals_obj),
        "applied_params": outcome.applied_params,
        "used_adjoint": outcome.used_adjoint,
        "oracle_evals": outcome.oracle_evals,
        "max_violation": if outcome.result.max_violation.is_finite() {
            json!(outcome.result.max_violation)
        } else {
            Json::Null
        },
        "iterations": outcome.result.iterations,
        "causal_plan": causal_plan,
        "per_constraint": per_constraint,
    }))
}
