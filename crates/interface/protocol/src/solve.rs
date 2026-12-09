//! Declarative bidirectional constraint solving, automatic causal DAG
//! synthesis, and Multiverse × Adjoint global-local hybrid solving
//! (`op: "solve"`).

use std::collections::BTreeMap;

use entelechy_session::{MultiverseSolveReport, Session, SessionSolveRequest};
use serde_json::{Map, Value as Json, json};

use crate::grad::parse_bptt;
use crate::request::Request;
use crate::wire::failure;

/// Solves declarative bidirectional constraints, synthesizes the directed
/// causal execution DAG from `pins`, optionally explores parallel universes
/// (deterministic Halton multi-start, explicit seeds, or existing Multiverse
/// branches) with two-stage screening + AD/BPTT refinement and objective
/// selection, and optionally applies / CoW-merges the winning universe onto the
/// live session.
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

    let mut bounds = BTreeMap::new();
    if let Some(obj) = request.get("bounds").and_then(Json::as_object) {
        for (k, v) in obj {
            let Some(pair) = v.as_array() else {
                return Err(failure(format!("`bounds.{k}` must be `[min, max]`")));
            };
            if pair.len() != 2 {
                return Err(failure(format!(
                    "`bounds.{k}` must have exactly two numbers `[min, max]`"
                )));
            }
            let Some(lo) = pair[0].as_f64().filter(|x| x.is_finite()) else {
                return Err(failure(format!("`bounds.{k}[0]` must be a finite number")));
            };
            let Some(hi) = pair[1].as_f64().filter(|x| x.is_finite()) else {
                return Err(failure(format!("`bounds.{k}[1]` must be a finite number")));
            };
            if lo > hi {
                return Err(failure(format!(
                    "`bounds.{k}` min ({lo}) must not exceed max ({hi})"
                )));
            }
            bounds.insert(k.clone(), (lo, hi));
        }
    }

    let minimize = match request.get("minimize") {
        None => None,
        Some(v) => {
            let Some(s) = v.as_str() else {
                return Err(failure("`minimize` must be an expression string"));
            };
            if s.trim().is_empty() {
                return Err(failure("`minimize` must not be empty"));
            }
            Some(s.to_owned())
        }
    };

    let universes = match request.get("universes") {
        None => 1usize,
        Some(v) => {
            let Some(n) = v.as_u64() else {
                return Err(failure("`universes` must be an integer in 1..=64"));
            };
            if !(1..=64).contains(&n) {
                return Err(failure("`universes` must be in 1..=64"));
            }
            n as usize
        }
    };

    let refine = match request.get("refine") {
        None => None,
        Some(v) => {
            let Some(n) = v.as_u64() else {
                return Err(failure("`refine` must be an integer in 1..=64"));
            };
            if !(1..=64).contains(&n) {
                return Err(failure("`refine` must be in 1..=64"));
            }
            Some(n as usize)
        }
    };

    let mut seeds = Vec::new();
    if let Some(list) = request.get("seeds").and_then(Json::as_array) {
        if list.len() > 64 {
            return Err(failure("`seeds` may contain at most 64 entries"));
        }
        for (idx, item) in list.iter().enumerate() {
            let Some(obj) = item.as_object() else {
                return Err(failure(format!(
                    "`seeds[{idx}]` must be an object mapping variable names to numbers"
                )));
            };
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                let Some(num) = v.as_f64().filter(|x| x.is_finite()) else {
                    return Err(failure(format!(
                        "`seeds[{idx}].{k}` must be a finite number"
                    )));
                };
                map.insert(k.clone(), num);
            }
            seeds.push(map);
        }
    }

    let mut branches = Vec::new();
    if let Some(list) = request.get("branches").and_then(Json::as_array) {
        if list.len() > 64 {
            return Err(failure("`branches` may contain at most 64 entries"));
        }
        for (idx, item) in list.iter().enumerate() {
            let Some(s) = item.as_str() else {
                return Err(failure(format!(
                    "`branches[{idx}]` must be a branch name or `uN` universe id"
                )));
            };
            branches.push(s.to_owned());
        }
    }

    let seed = match request.get("seed") {
        None => 0u64,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| failure("`seed` must be a non-negative integer"))?,
    };

    let keep_branches = request
        .get("keep_branches")
        .and_then(Json::as_bool)
        .unwrap_or(false);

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
        bounds,
        minimize,
        universes,
        refine,
        seeds,
        branches,
        seed,
        keep_branches,
        apply,
        max_iters,
        tolerance,
        bptt,
    };
    let outcome = session.solve_constraints(&context, &req).map_err(failure)?;

    let mut vals_obj = Map::new();
    for (k, &v) in &outcome.result.values {
        vals_obj.insert(k.clone(), finite_json(v));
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
                "residual": finite_json(cr.residual),
                "violation": finite_json(cr.violation),
                "satisfied": cr.satisfied,
            })
        })
        .collect();

    let mut out = Map::new();
    out.insert("status".into(), json!(outcome.result.status.as_str()));
    out.insert("values".into(), Json::Object(vals_obj));
    if let Some(obj) = outcome.objective {
        out.insert("objective".into(), finite_json(obj));
    }
    out.insert("applied_params".into(), json!(outcome.applied_params));
    out.insert("used_adjoint".into(), json!(outcome.used_adjoint));
    out.insert("oracle_evals".into(), json!(outcome.oracle_evals));
    out.insert(
        "max_violation".into(),
        finite_json(outcome.result.max_violation),
    );
    out.insert("iterations".into(), json!(outcome.result.iterations));
    out.insert("causal_plan".into(), json!(causal_plan));
    out.insert("per_constraint".into(), json!(per_constraint));
    if let Some(mv) = &outcome.multiverse {
        out.insert("multiverse".into(), multiverse_report_json(mv));
    }

    Ok(Json::Object(out))
}

fn finite_json(v: f64) -> Json {
    if v.is_finite() { json!(v) } else { Json::Null }
}

fn scalar_map_json(map: &BTreeMap<String, f64>) -> Json {
    let mut obj = Map::new();
    for (k, &v) in map {
        obj.insert(k.clone(), finite_json(v));
    }
    Json::Object(obj)
}

fn multiverse_report_json(mv: &MultiverseSolveReport) -> Json {
    let candidates: Vec<Json> = mv
        .candidates
        .iter()
        .map(|c| {
            json!({
                "rank": c.rank,
                "candidate_index": c.candidate_index,
                "source_branch": c.source_branch,
                "source_universe": c.source_universe.map(|u| u.to_string()),
                "branch": c.branch,
                "universe_id": c.universe_id.map(|u| u.to_string()),
                "world_hash": c.world_hash.map(|h| h.to_string()),
                "status": c.status.as_str(),
                "max_violation": finite_json(c.max_violation),
                "objective": c.objective.map(finite_json),
                "iterations": c.iterations,
                "oracle_evals": c.oracle_evals,
                "start": scalar_map_json(&c.start),
                "values": scalar_map_json(&c.values),
                "distinct_basin": c.distinct_basin,
            })
        })
        .collect();

    let sharing = mv.sharing.map(|s| {
        json!({
            "unique_handles": s.unique_handles,
            "total_handle_refs": s.total_handle_refs,
            "shared_handles": s.shared_handles,
            "logical_bytes": s.logical_bytes,
            "physical_bytes": s.physical_bytes,
            "saved_bytes": s.saved_bytes,
            "sharing_ratio": s.sharing_ratio,
        })
    });

    json!({
        "screened": mv.screened,
        "refined": mv.refined,
        "distinct_solutions": mv.distinct_solutions,
        "winning_branch": mv.winning_branch,
        "winning_universe": mv.winning_universe.map(|u| u.to_string()),
        "merged_into": mv.merged_into,
        "sharing": sharing,
        "candidates": candidates,
    })
}
