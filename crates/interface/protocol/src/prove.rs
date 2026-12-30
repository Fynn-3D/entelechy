//! Proof-carrying Kernel verification, E-Graph equivalence proving, and
//! E-Graph cost-guided optimization (`op: "prove"`).

use entelechy_kernel::KernelId;
use entelechy_session::{
    EquivalenceResult, Interval, ProofAssumptions, ProofCertificate, ProofVerdict, RewriteMode,
    SaturateLimits, Session,
};
use serde_json::{Map, Value as Json, json};

use crate::request::Request;
use crate::wire::failure;

/// Dispatches `op: "prove"` by `action` (`"kernel"` | `"equivalent"` | `"optimize"`).
pub(crate) fn prove(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let action = request
        .get("action")
        .and_then(Json::as_str)
        .unwrap_or("kernel");
    let kernel_raw = request
        .get("kernel")
        .and_then(Json::as_str)
        .ok_or_else(|| failure("`prove` needs `kernel`"))?;
    let kernel_id: KernelId = kernel_raw
        .parse()
        .map_err(|e| failure(format!("invalid kernel id `{kernel_raw}`: {e}")))?;
    let limits = parse_limits(request)?;

    match action {
        "kernel" => {
            let assumptions = parse_assumptions(request)?;
            let invariants = parse_invariants(request)?;
            let cert = session
                .prove_kernel(&kernel_id, &assumptions, &invariants, limits)
                .map_err(failure)?;
            Ok(certificate_json(&cert))
        }
        "equivalent" => {
            let other_raw = request.get("other").and_then(Json::as_str);
            let source_raw = request.get("source").and_then(Json::as_str);
            let res = match (other_raw, source_raw) {
                (Some(other_str), None) => {
                    let other_id: KernelId = other_str.parse().map_err(|e| {
                        failure(format!("invalid `other` kernel id `{other_str}`: {e}"))
                    })?;
                    session
                        .prove_equivalent_kernels(&kernel_id, &other_id, limits)
                        .map_err(failure)?
                }
                (None, Some(src)) => session
                    .prove_equivalent_source(&kernel_id, src, limits)
                    .map_err(failure)?,
                (Some(_), Some(_)) => {
                    return Err(failure(
                        "`prove` with `action: \"equivalent\"` takes either `other` or `source`, not both",
                    ));
                }
                (None, None) => {
                    return Err(failure(
                        "`prove` with `action: \"equivalent\"` needs `other` (kernel id) or `source` (.ent text)",
                    ));
                }
            };
            Ok(json!({
                "action": "equivalent",
                "kernel": kernel_id.to_string(),
                "other": other_raw,
                "equivalence": equivalence_json(&res),
            }))
        }
        "optimize" => {
            let mode = match request.get("mode").and_then(Json::as_str) {
                None | Some("algebraic") => RewriteMode::Algebraic,
                Some("exact") => RewriteMode::Exact,
                Some(other) => {
                    return Err(failure(format!(
                        "`mode` must be \"exact\" or \"algebraic\", got `{other}`"
                    )));
                }
            };
            let apply = request
                .get("apply")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let outcome = session
                .optimize_kernel_egraph(&kernel_id, mode, limits, apply)
                .map_err(failure)?;
            let mode_name = match outcome.mode {
                RewriteMode::Exact => "exact",
                RewriteMode::Algebraic => "algebraic",
            };
            Ok(json!({
                "action": "optimize",
                "kernel": outcome.kernel.to_string(),
                "mode": mode_name,
                "changed": outcome.changed,
                "applied": outcome.applied,
                "semantic_hash_before": outcome.semantic_hash_before.to_hex(),
                "semantic_hash_after": outcome.semantic_hash_after.to_hex(),
                "generation_before": outcome.generation_before.0,
                "generation_after": outcome.generation_after.0,
                "instructions_before": outcome.instructions_before,
                "instructions_after": outcome.instructions_after,
                "rules_fired": outcome.rules_fired,
                "iterations": outcome.iterations,
                "eclasses": outcome.eclasses,
                "equivalence": equivalence_json(&outcome.equivalence),
            }))
        }
        other => Err(failure(format!(
            "`prove`: unknown `action` `{other}`; expected \"kernel\", \"equivalent\", or \"optimize\""
        ))),
    }
}

fn parse_limits(request: &Request) -> Result<SaturateLimits, Json> {
    let mut limits = SaturateLimits::default();
    if let Some(iters) = request.get("max_iters").and_then(Json::as_u64) {
        if iters == 0 || iters > 64 {
            return Err(failure("`max_iters` must be in 1..=64"));
        }
        limits.max_iters = iters as usize;
    }
    if let Some(nodes) = request.get("max_nodes").and_then(Json::as_u64) {
        if !(64..=200_000).contains(&nodes) {
            return Err(failure("`max_nodes` must be in 64..=200000"));
        }
        limits.max_nodes = nodes as usize;
    }
    Ok(limits)
}

fn parse_assumptions(request: &Request) -> Result<ProofAssumptions, Json> {
    let mut out = ProofAssumptions::default();
    let Some(obj) = request.get("assumptions").and_then(Json::as_object) else {
        return Ok(out);
    };
    for (name, val) in obj {
        let Some(arr) = val.as_array() else {
            return Err(failure(format!(
                "`assumptions.{name}` must be `[min, max]`"
            )));
        };
        if arr.len() != 2 {
            return Err(failure(format!(
                "`assumptions.{name}` must have exactly 2 numbers `[min, max]`"
            )));
        }
        let Some(lo) = arr[0].as_f64().filter(|x| x.is_finite()) else {
            return Err(failure(format!("`assumptions.{name}[0]` must be finite")));
        };
        let Some(hi) = arr[1].as_f64().filter(|x| x.is_finite()) else {
            return Err(failure(format!("`assumptions.{name}[1]` must be finite")));
        };
        out.ranges.insert(name.clone(), (lo, hi));
    }
    Ok(out)
}

fn parse_invariants(request: &Request) -> Result<Vec<String>, Json> {
    let Some(list) = request.get("invariants").and_then(Json::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let Some(s) = item.as_str() else {
            return Err(failure("each entry in `invariants` must be a string"));
        };
        out.push(s.to_owned());
    }
    Ok(out)
}

fn verdict_json(v: &ProofVerdict) -> Json {
    match v {
        ProofVerdict::Proved {
            rules_used,
            iterations,
            eclasses,
        } => json!({
            "status": "proved",
            "rules_used": rules_used,
            "iterations": iterations,
            "eclasses": eclasses,
        }),
        ProofVerdict::Disproved { reason } => json!({
            "status": "disproved",
            "reason": reason,
        }),
        ProofVerdict::Unknown { reason } => json!({
            "status": "unknown",
            "reason": reason,
        }),
    }
}

fn interval_json(iv: Interval) -> Json {
    let mut m = Map::new();
    m.insert(
        "lo".into(),
        if iv.lo.is_finite() {
            json!(iv.lo)
        } else {
            Json::Null
        },
    );
    m.insert(
        "hi".into(),
        if iv.hi.is_finite() {
            json!(iv.hi)
        } else {
            Json::Null
        },
    );
    m.insert("finite".into(), json!(iv.is_finite()));
    m.insert("may_be_nan".into(), json!(iv.may_be_nan));
    m.insert("may_be_inf".into(), json!(iv.may_be_inf));
    Json::Object(m)
}

fn certificate_json(cert: &ProofCertificate) -> Json {
    let bounds: Vec<Json> = cert
        .output_bounds
        .iter()
        .map(|ob| {
            let scalars: Vec<Json> = ob
                .scalars
                .iter()
                .map(|sb| {
                    json!({
                        "name": sb.name,
                        "interval": interval_json(sb.interval),
                    })
                })
                .collect();
            json!({
                "port": ob.port,
                "finite": ob.finite,
                "scalars": scalars,
            })
        })
        .collect();

    let reduce_laws = cert.reduce_laws.as_ref().map(|r| {
        json!({
            "commutative": verdict_json(&r.commutative),
            "associative": verdict_json(&r.associative),
        })
    });

    let invariants: Vec<Json> = cert
        .invariants
        .iter()
        .map(|inv| {
            json!({
                "expression": inv.expression,
                "verdict": verdict_json(&inv.verdict),
            })
        })
        .collect();

    json!({
        "action": "kernel",
        "kernel": cert.kernel.to_string(),
        "semantic_hash": cert.semantic_hash.to_hex(),
        "clean": cert.is_clean(),
        "assumptions": cert.assumptions_used,
        "no_div_zero": verdict_json(&cert.no_div_zero),
        "div_sites_checked": cert.div_sites_checked,
        "finite_output": verdict_json(&cert.finite_output),
        "output_bounds": bounds,
        "reduce_laws": reduce_laws,
        "invariants": invariants,
    })
}

fn equivalence_json(eq: &EquivalenceResult) -> Json {
    json!({
        "verdict": verdict_json(&eq.verdict),
        "alpha_identical": eq.alpha_identical,
        "per_output": eq.per_output.iter().map(verdict_json).collect::<Vec<_>>(),
    })
}
