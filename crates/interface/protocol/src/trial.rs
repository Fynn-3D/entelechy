//! Speculative shadow verification and multi-branch world evolution (`trial`).
//!
//! `trial` tests one candidate change — or up to 16 named parallel `branches`
//! forked from the exact same committed `<~` world snapshot — inside isolated
//! in-memory shadow sessions (`Kept` overlay + shared content-addressed IR
//! cache) against automated mechanical gates (compile, runtime, numerical
//! finiteness, frame budget, zero mid-frame downloads) before optionally
//! committing the winning branch's documents and parameter overrides atomically
//! to the live session. Failed trials leave both disk and the live world
//! untouched.

use std::collections::BTreeSet;

use serde_json::{Map as JsonMap, Value as Json, json};

use entelechy_formats::base64::base64;
use entelechy_graph::Source;
use entelechy_rules::clock;
use entelechy_session::{Session, Snapshot, ir_cache};

use crate::create::{
    StagedChange, apply_param_map, document_version, resolve_changes, resolve_changes_from_value,
};
use crate::fields::{diff_fields, field_stats};
use crate::request::Request;
use crate::wire::{
    context_given, context_of, diagnostic_json, evaluation_error, events_json, failure, place_json,
    trace_json,
};

/// Maximum frames a single `trial` branch evaluates.
const MAX_TRIAL_STEPS: u64 = 60;

/// Maximum parallel speculative branches in one `trial({ branches })` call.
const MAX_TRIAL_BRANCHES: usize = 16;

struct TrialOptions {
    steps: u64,
    dt: f64,
    fresh_state: bool,
    measure: bool,
    forbid_nonfinite: bool,
    max_frame_ms: Option<f64>,
    forbid_download: bool,
    include_png: bool,
    commit: bool,
    wanted_outputs: Option<BTreeSet<String>>,
}

struct CandidateOutcome {
    passed: bool,
    frame_ms: Option<f64>,
    aggregate_diff_mean_abs: Option<f64>,
    report: Json,
}

fn parse_steps(val: Option<&Json>, default_steps: u64) -> Result<u64, Json> {
    match val {
        None => Ok(default_steps),
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| failure("`steps` must be an integer between 1 and 60"))?;
            if !(1..=MAX_TRIAL_STEPS as i64).contains(&n) {
                return Err(failure(format!(
                    "`steps` must be between 1 and {MAX_TRIAL_STEPS}, got {n}"
                )));
            }
            Ok(n as u64)
        }
    }
}

fn parse_dt(val: Option<&Json>, default_dt: f64) -> Result<f64, Json> {
    let dt = val.and_then(Json::as_f64).unwrap_or(default_dt);
    if !dt.is_finite() || dt < 0.0 {
        return Err(failure("`dt` must be a non-negative finite number"));
    }
    Ok(dt)
}

fn parse_params_map(val: Option<&Json>) -> Result<Option<JsonMap<String, Json>>, Json> {
    match val {
        None => Ok(None),
        Some(v) => {
            let obj = v.as_object().ok_or_else(|| {
                failure("`params` must be an object mapping param names to values")
            })?;
            Ok(Some(obj.clone()))
        }
    }
}

fn parse_options(request: &Request) -> Result<TrialOptions, Json> {
    let steps = parse_steps(request.get("steps"), 1)?;
    let dt = parse_dt(request.get("dt"), 1.0 / 60.0)?;
    let fresh_state = request
        .get("fresh_state")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let measure = request
        .get("measure")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let forbid_nonfinite = request
        .get("forbid_nonfinite")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let max_frame_ms = request.get("max_frame_ms").and_then(Json::as_f64);
    if let Some(budget) = max_frame_ms
        && (!budget.is_finite() || budget <= 0.0)
    {
        return Err(failure("`max_frame_ms` must be a positive finite number"));
    }
    let forbid_download = request
        .get("forbid_download")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let include_png = request
        .get("include_png")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let commit = request
        .get("commit")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let wanted_outputs: Option<BTreeSet<String>> = request
        .get("read_outputs")
        .and_then(Json::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Json::as_str)
                .map(str::to_owned)
                .collect()
        });
    Ok(TrialOptions {
        steps,
        dt,
        fresh_state,
        measure,
        forbid_nonfinite,
        max_frame_ms,
        forbid_download,
        include_png,
        commit,
        wanted_outputs,
    })
}

fn resolve_base_context(
    session: &Session,
    request: &Request,
) -> Result<entelechy_kernel::Context, Json> {
    // In `trial`, `text` carries document source (like `compose`), never
    // keyboard input, so strip it before reading evaluation context fields.
    let ctx_json = match request.json().as_object() {
        Some(obj) if obj.contains_key("text") => {
            let mut stripped = obj.clone();
            stripped.remove("text");
            Json::Object(stripped)
        }
        _ => request.json().clone(),
    };
    let mut base_ctx = if context_given(&ctx_json).is_empty() {
        session.last_context()
    } else {
        context_of(session, &ctx_json)?
    };
    if (base_ctx.window[0] <= 0.0 || base_ctx.window[1] <= 0.0)
        && let Some((w, s)) = session.window()
    {
        base_ctx.window = w;
        base_ctx.scale = s;
    }
    Ok(base_ctx)
}

/// Tests candidate document/param changes (or parallel `branches`) in isolated
/// shadow sessions against verification gates, optionally promoting the passing
/// candidate or winning branch atomically to the live session.
pub(crate) fn trial(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let opts = parse_options(request)?;
    let base_ctx = resolve_base_context(session, request)?;

    if request.get("branches").is_some() {
        return trial_branches(session, request, &opts, base_ctx);
    }

    let changes = resolve_changes(session, request, true)?;
    let params = parse_params_map(request.get("params"))?;
    let (snapshot, snap_err) = if !opts.fresh_state && session.has_evaluated() {
        match session.snapshot() {
            Ok(snap) => (Some(snap), None),
            Err(why) => (None, Some(why)),
        }
    } else {
        (None, None)
    };

    let outcome = evaluate_candidate(
        session,
        &changes,
        params.as_ref(),
        snapshot.as_ref(),
        snap_err.as_deref(),
        base_ctx,
        opts.steps,
        opts.dt,
        &opts,
    )?;

    let mut answer = outcome.report;
    if opts.commit && outcome.passed {
        promote_candidate(session, &changes, params.as_ref(), &mut answer)?;
    }
    Ok(answer)
}

fn trial_branches(
    session: &mut Session,
    request: &Request,
    opts: &TrialOptions,
    base_ctx: entelechy_kernel::Context,
) -> Result<Json, Json> {
    if ["text", "edits", "path", "documents", "expect"]
        .iter()
        .any(|k| request.get(k).is_some())
    {
        return Err(failure(
            "`branches` carries each branch's own document edits; do not mix with top-level `text`, `edits`, `path`, `documents`, or `expect`",
        ));
    }
    let raw_branches = request
        .get("branches")
        .and_then(Json::as_array)
        .ok_or_else(|| failure("`branches` must be an array of branch objects"))?;
    if raw_branches.is_empty() || raw_branches.len() > MAX_TRIAL_BRANCHES {
        return Err(failure(format!(
            "`branches` must hold between 1 and {MAX_TRIAL_BRANCHES} branches, got {}",
            raw_branches.len()
        )));
    }

    let top_params = parse_params_map(request.get("params"))?;
    let select = request
        .get("select")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("fastest");

    struct ParsedBranch {
        name: String,
        changes: Vec<StagedChange>,
        params: Option<JsonMap<String, Json>>,
        steps: u64,
        dt: f64,
        fresh_state: bool,
    }

    let mut seen_names = BTreeSet::new();
    let mut branches = Vec::with_capacity(raw_branches.len());
    for raw in raw_branches {
        let name = raw
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| failure("each branch in `branches` needs a non-empty `name`"))?
            .to_owned();
        if !seen_names.insert(name.clone()) {
            return Err(failure(format!(
                "duplicate branch name `{name}` in `branches`"
            )));
        }
        let changes = resolve_changes_from_value(session, raw, true)?;
        let branch_params = parse_params_map(raw.get("params"))?;
        let merged_params = match (&top_params, branch_params) {
            (None, None) => None,
            (Some(base), None) => Some(base.clone()),
            (None, Some(over)) => Some(over),
            (Some(base), Some(over)) => {
                let mut m = base.clone();
                for (k, v) in over {
                    m.insert(k, v);
                }
                Some(m)
            }
        };
        let steps = parse_steps(raw.get("steps"), opts.steps)?;
        let dt = parse_dt(raw.get("dt"), opts.dt)?;
        let fresh_state = raw
            .get("fresh_state")
            .and_then(Json::as_bool)
            .unwrap_or(opts.fresh_state);
        branches.push(ParsedBranch {
            name,
            changes,
            params: merged_params,
            steps,
            dt,
            fresh_state,
        });
    }

    let builtin_policy = matches!(select, "fastest" | "first_passed" | "max_diff" | "min_diff");
    if !builtin_policy && !seen_names.contains(select) {
        return Err(failure(format!(
            "`select` must be `fastest`, `first_passed`, `max_diff`, `min_diff`, or one of the branch names ({})",
            seen_names.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }

    // Capture the live `<~` world state ONCE so every non-fresh branch forks
    // from the exact same committed universe.
    let need_snapshot = branches.iter().any(|b| !b.fresh_state) && session.has_evaluated();
    let (shared_snapshot, snap_err) = if need_snapshot {
        match session.snapshot() {
            Ok(snap) => (Some(snap), None),
            Err(why) => (None, Some(why)),
        }
    } else {
        (None, None)
    };

    let cache_before = ir_cache::stats();
    let mut outcomes = Vec::with_capacity(branches.len());
    for branch in &branches {
        let snap_ref = if branch.fresh_state {
            None
        } else {
            shared_snapshot.as_ref()
        };
        let warn_ref = if branch.fresh_state {
            None
        } else {
            snap_err.as_deref()
        };
        let outcome = evaluate_candidate(
            session,
            &branch.changes,
            branch.params.as_ref(),
            snap_ref,
            warn_ref,
            base_ctx,
            branch.steps,
            branch.dt,
            opts,
        )?;
        outcomes.push(outcome);
    }
    let cache_after = ir_cache::stats();

    let winner_idx = select_winner(select, &branches, &outcomes, |b| b.name.as_str());
    let passed_count = outcomes.iter().filter(|o| o.passed).count();
    let failed_count = outcomes.len() - passed_count;

    let mut branch_reports = Vec::with_capacity(branches.len());
    for (idx, (branch, outcome)) in branches.iter().zip(outcomes.into_iter()).enumerate() {
        let mut obj = outcome.report;
        if let Some(map) = obj.as_object_mut() {
            map.insert("name".to_owned(), json!(branch.name));
            map.insert("selected".to_owned(), json!(winner_idx == Some(idx)));
        }
        branch_reports.push(obj);
    }

    let winner_name = winner_idx.map(|i| branches[i].name.clone());
    let mut answer = json!({
        "passed": winner_idx.is_some(),
        "committed": false,
        "written": false,
        "select": select,
        "winner": winner_name,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "ir_cache": {
            "memory_hits": cache_after.memory_hits.saturating_sub(cache_before.memory_hits),
            "disk_hits": cache_after.disk_hits.saturating_sub(cache_before.disk_hits),
            "misses": cache_after.misses.saturating_sub(cache_before.misses),
        },
        "branches": branch_reports,
    });

    if opts.commit
        && let Some(idx) = winner_idx
    {
        let win = &branches[idx];
        promote_candidate(session, &win.changes, win.params.as_ref(), &mut answer)?;
    }

    Ok(answer)
}

fn select_winner<B>(
    select: &str,
    branches: &[B],
    outcomes: &[CandidateOutcome],
    name_of: impl Fn(&B) -> &str,
) -> Option<usize> {
    let passing: Vec<usize> = outcomes
        .iter()
        .enumerate()
        .filter_map(|(i, o)| o.passed.then_some(i))
        .collect();
    if passing.is_empty() {
        return None;
    }
    match select {
        "first_passed" => passing.first().copied(),
        "fastest" => passing.into_iter().min_by(|&a, &b| {
            let fa = outcomes[a].frame_ms.unwrap_or(f64::INFINITY);
            let fb = outcomes[b].frame_ms.unwrap_or(f64::INFINITY);
            fa.total_cmp(&fb).then_with(|| a.cmp(&b))
        }),
        "max_diff" => passing.into_iter().max_by(|&a, &b| {
            let da = outcomes[a].aggregate_diff_mean_abs.unwrap_or(-1.0);
            let db = outcomes[b].aggregate_diff_mean_abs.unwrap_or(-1.0);
            da.total_cmp(&db).then_with(|| b.cmp(&a))
        }),
        "min_diff" => passing.into_iter().min_by(|&a, &b| {
            let da = outcomes[a].aggregate_diff_mean_abs.unwrap_or(f64::INFINITY);
            let db = outcomes[b].aggregate_diff_mean_abs.unwrap_or(f64::INFINITY);
            da.total_cmp(&db).then_with(|| a.cmp(&b))
        }),
        explicit => passing
            .into_iter()
            .find(|&i| name_of(&branches[i]) == explicit),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    session: &mut Session,
    changes: &[StagedChange],
    params: Option<&JsonMap<String, Json>>,
    snapshot: Option<&Snapshot>,
    snap_warning: Option<&str>,
    base_ctx: entelechy_kernel::Context,
    steps: u64,
    dt: f64,
    opts: &TrialOptions,
) -> Result<CandidateOutcome, Json> {
    let (texts, fields) = StagedChange::split_texts_and_fields(changes);

    // Gate 1: Compile & load in isolated in-memory shadow session.
    let opened = session
        .shadow_for_with_snapshot_and_fields(&texts, &fields, snapshot, &base_ctx)
        .map_err(failure)?;
    let entelechy_session::ShadowOpen {
        session: mut shadow,
        mut state_warning,
    } = match opened {
        Ok(shadow) => shadow,
        Err(refusal) => {
            let mut fault = diagnostic_json(&refusal.diagnostic);
            fault["path"] = json!(refusal.path.display().to_string());
            if let Some(change) = changes.iter().find(|c| c.path == refusal.path) {
                fault["version"] = json!(change.version);
                if change.edited
                    && let Some(text) = change.as_text()
                {
                    fault["text"] = json!(text);
                }
            }
            return Ok(CandidateOutcome {
                passed: false,
                frame_ms: None,
                aggregate_diff_mean_abs: None,
                report: json!({
                    "passed": false,
                    "committed": false,
                    "written": false,
                    "steps": 0,
                    "gates": [{ "name": "compile", "passed": false, "reason": refusal.diagnostic.message }],
                    "fault": fault,
                    "trace": null,
                    "outputs": [],
                }),
            });
        }
    };
    if state_warning.is_none() {
        state_warning = snap_warning.map(str::to_owned);
    }

    let mut applied_params = None;
    if let Some(param_map) = params
        && !param_map.is_empty()
    {
        match apply_param_map(&mut shadow, param_map) {
            Ok(applied) => {
                shadow.claim_scene();
                let _ = shadow.sync_settled();
                applied_params = Some(applied);
            }
            Err(err) => {
                let reason = err
                    .get("message")
                    .and_then(Json::as_str)
                    .unwrap_or("invalid parameter override")
                    .to_owned();
                return Ok(CandidateOutcome {
                    passed: false,
                    frame_ms: None,
                    aggregate_diff_mean_abs: None,
                    report: json!({
                        "passed": false,
                        "committed": false,
                        "written": false,
                        "steps": 0,
                        "gates": [
                            { "name": "compile", "passed": true },
                            { "name": "params", "passed": false, "reason": reason },
                        ],
                        "fault": err,
                        "trace": null,
                        "outputs": [],
                    }),
                });
            }
        }
    }

    let mut gates = vec![json!({ "name": "compile", "passed": true })];

    // Gate 2: Evaluate `steps` frames in shadow.
    let mut last_report = None;
    let mut last_wall_ms = 0.0f64;
    let mut last_ctx = base_ctx;
    for step in 0..steps {
        let mut ctx = base_ctx;
        ctx.time = base_ctx.time + (step as f64) * dt;
        last_ctx = ctx;
        let measure_this = opts.measure && (step + 1 == steps);
        shadow.set_measured(measure_this);
        let started = clock::now();
        let evaluated = shadow.evaluate(&ctx);
        let took_ms = clock::since(started).as_secs_f64() * 1000.0;
        if measure_this {
            shadow.set_measured(false);
        }
        match evaluated {
            Ok(report) => {
                last_wall_ms = took_ms;
                last_report = Some(report);
            }
            Err(error) => {
                let mut fault = evaluation_error(&error, Some(step));
                if let Some(place) = shadow.failure_place(&error, &ctx) {
                    place_json(&mut fault, &place);
                }
                let traced = shadow.failure_trace(&error, &ctx).map(|(node, t)| {
                    trace_json(&t.module, &node, &t.kernel, &t.trace, t.place.as_ref())
                });
                gates.push(json!({
                    "name": "runtime",
                    "passed": false,
                    "step": step,
                    "reason": shadow.told(&error),
                }));
                return Ok(CandidateOutcome {
                    passed: false,
                    frame_ms: None,
                    aggregate_diff_mean_abs: None,
                    report: json!({
                        "passed": false,
                        "committed": false,
                        "written": false,
                        "steps": step,
                        "gates": gates,
                        "state_warning": state_warning,
                        "fault": fault,
                        "trace": traced,
                        "outputs": [],
                    }),
                });
            }
        }
    }
    gates.push(json!({ "name": "runtime", "passed": true, "steps": steps }));

    let report = last_report.expect("steps >= 1");
    let device_ms = shadow.device_times().map(|d| d.busy.as_secs_f64() * 1000.0);
    let timings_sum_ms: f64 = report
        .timings
        .iter()
        .map(|(_, d)| d.as_secs_f64() * 1000.0)
        .sum();
    let fallback_ms = if timings_sum_ms > 0.0 {
        timings_sum_ms
    } else {
        last_wall_ms
    };
    let frame_ms = device_ms.unwrap_or(fallback_ms);
    let uploaded_bytes: u64 = report.placements.iter().map(|p| p.uploaded).sum();
    let downloaded_bytes: u64 = report.placements.iter().map(|p| p.downloaded).sum();

    // Gate 3: Numerical finiteness + output summaries & baseline diff.
    let output_names: Vec<(String, Source)> = shadow
        .graph()
        .map(|g| g.outputs.clone())
        .unwrap_or_default();
    let mut total_nonfinite = 0u64;
    let mut bad_outputs = Vec::new();
    let mut first_nonfinite_trace: Option<Json> = None;
    let mut output_reports = Vec::new();
    let mut diff_sum = 0.0f64;
    let mut diff_count = 0usize;

    for (name, source) in &output_names {
        let Ok(handle) = shadow.output(Some(name)) else {
            continue;
        };
        let stats = field_stats(&mut shadow, handle)?;
        if stats.nonfinite > 0 {
            total_nonfinite += stats.nonfinite;
            bad_outputs.push(json!({
                "output": name,
                "nonfinite": stats.nonfinite,
                "nan": stats.nan,
                "inf": stats.inf,
                "first_nonfinite": stats.first_nonfinite,
            }));
            if first_nonfinite_trace.is_none()
                && let (Source::Node { node, .. }, Some(at)) = (source, stats.first_nonfinite_at)
                && let Ok(t) = shadow.trace(node, at, &last_ctx)
            {
                first_nonfinite_trace = Some(trace_json(
                    &t.module,
                    &node.to_string(),
                    &t.kernel,
                    &t.trace,
                    t.place.as_ref(),
                ));
            }
        }
        let include_detail = opts
            .wanted_outputs
            .as_ref()
            .is_none_or(|set| set.contains(name));
        if include_detail {
            let diff = match (session.output(Some(name)), shadow.field(handle)) {
                (Ok(base_h), Ok(trial_data)) => {
                    let trial_clone = trial_data.clone();
                    session
                        .field(base_h)
                        .ok()
                        .and_then(|base_data| diff_fields(base_data, &trial_clone))
                }
                _ => None,
            };
            if let Some(mean_abs) = diff
                .as_ref()
                .and_then(|d| d.get("mean_abs"))
                .and_then(Json::as_f64)
                && mean_abs.is_finite()
            {
                diff_sum += mean_abs;
                diff_count += 1;
            }
            let mut entry = json!({
                "name": name,
                "nonfinite": stats.nonfinite,
                "nan": stats.nan,
                "inf": stats.inf,
                "summary": stats.summary,
                "diff": diff,
            });
            if opts.include_png
                && shadow.is_picture(handle)
                && let Ok(image) = shadow.picture(handle)
            {
                let bytes =
                    entelechy_formats::png::encode(image.width(), image.height(), image.pixels());
                entry["width"] = json!(image.width());
                entry["height"] = json!(image.height());
                entry["png"] = json!(base64(&bytes));
            }
            output_reports.push(entry);
        }
    }

    if opts.forbid_nonfinite {
        let mut gate = json!({
            "name": "finite",
            "passed": total_nonfinite == 0,
            "nonfinite": total_nonfinite,
        });
        if !bad_outputs.is_empty() {
            gate["bad_outputs"] = Json::Array(bad_outputs);
        }
        gates.push(gate);
    }

    // Gate 4a: Frame time budget gate.
    if let Some(limit_ms) = opts.max_frame_ms {
        gates.push(json!({
            "name": "budget",
            "passed": frame_ms <= limit_ms,
            "frame_ms": frame_ms,
            "max_frame_ms": limit_ms,
        }));
    }

    // Gate 4b: Zero mid-frame GPU->CPU download stall gate.
    if opts.forbid_download {
        let stalls: Vec<Json> = report
            .placements
            .iter()
            .filter(|p| p.downloaded > 0)
            .map(|p| json!({ "node": p.node.to_string(), "bytes": p.downloaded }))
            .collect();
        gates.push(json!({
            "name": "no_download",
            "passed": downloaded_bytes == 0,
            "downloaded_bytes": downloaded_bytes,
            "stalls": stalls,
        }));
    }

    let passed = gates
        .iter()
        .all(|g| g.get("passed").and_then(Json::as_bool) == Some(true));

    let timings: Vec<Json> = report
        .timings
        .iter()
        .map(|(node, d)| json!({ "node": node.to_string(), "millis": d.as_secs_f64() * 1000.0 }))
        .collect();
    let placements: Vec<Json> = report
        .placements
        .iter()
        .map(|p| {
            json!({
                "node": p.node.to_string(),
                "backend": p.backend,
                "routed": p.routed.as_deref(),
                "uploaded": p.uploaded,
                "downloaded": p.downloaded,
                "read_bytes": p.read_bytes,
                "written_bytes": p.written_bytes,
                "held_on_device": p.held_on_device,
            })
        })
        .collect();

    drop(shadow);

    let mut out = json!({
        "passed": passed,
        "committed": false,
        "written": false,
        "steps": steps,
        "gates": gates,
        "frame_ms": frame_ms,
        "wall_ms": last_wall_ms,
        "device_ms": device_ms,
        "uploaded_bytes": uploaded_bytes,
        "downloaded_bytes": downloaded_bytes,
        "timings": timings,
        "placements": placements,
        "outputs": output_reports,
        "state_warning": state_warning,
        "trace": first_nonfinite_trace,
    });
    if let Some(p) = applied_params {
        out["params"] = Json::Object(p);
    }

    Ok(CandidateOutcome {
        passed,
        frame_ms: Some(frame_ms),
        aggregate_diff_mean_abs: (diff_count > 0).then_some(diff_sum / diff_count as f64),
        report: out,
    })
}

fn promote_candidate(
    session: &mut Session,
    changes: &[StagedChange],
    params: Option<&JsonMap<String, Json>>,
    answer: &mut Json,
) -> Result<(), Json> {
    let (texts, fields) = StagedChange::split_texts_and_fields(changes);
    let has_docs = !texts.is_empty() || !fields.is_empty();
    let has_params = params.is_some_and(|m| !m.is_empty());
    if !has_docs && !has_params {
        return Ok(());
    }

    if has_docs {
        match session
            .write_documents_with_fields(&texts, &fields)
            .map_err(|e| failure(e.to_string()))?
        {
            Ok(()) => {
                session.claim_scene();
                let events = session.sync_settled();
                let scene_ver = session
                    .scene_text()
                    .map(|t| document_version(&t))
                    .unwrap_or_default();
                answer["written"] = json!(true);
                answer["version"] = json!(scene_ver);
                answer["events"] = json!(events_json(&events));
                answer["documents"] = json!(
                    changes
                        .iter()
                        .map(|c| {
                            let mut item = json!({
                                "path": session.display_path(&c.path),
                                "version": c.new_version(),
                            });
                            if let crate::create::StagedContent::Field { detail, .. } = &c.content {
                                item["field"] = json!(detail);
                            }
                            item
                        })
                        .collect::<Vec<_>>()
                );
            }
            Err(refusal) => {
                answer["passed"] = json!(false);
                answer["fault"] = diagnostic_json(&refusal.diagnostic);
                return Ok(());
            }
        }
    }

    if let Some(param_map) = params
        && !param_map.is_empty()
    {
        let applied = apply_param_map(session, param_map)?;
        session.claim_scene();
        let events = session.sync_settled();
        answer["params"] = Json::Object(applied);
        let mut param_events = events_json(&events);
        if has_docs && let Some(existing) = answer.get_mut("events").and_then(Json::as_array_mut) {
            existing.append(&mut param_events);
        } else {
            answer["events"] = Json::Array(param_events);
        }
    }

    answer["committed"] = json!(true);
    Ok(())
}
