//! Studio `:solve` command parser, live Multiverse × Adjoint solve telemetry
//! snapshot, zero-dependency protocol JSON mirror, and parameter applicator.

use std::collections::BTreeMap;

use entelechy_kernel::Value;
use entelechy_session::{
    BpttConfig, MAX_BPTT_STEPS, Session, SessionSolveRequest, SessionSolveResult, SolveStatus,
};

/// Parsed `:solve` command action.
#[derive(Clone, Debug)]
pub enum SolveCommand {
    /// Dismiss the active Solve Basin Card from `SESSION`.
    Clear,
    /// Execute a constraint / Multiverse × Adjoint solve against the live session.
    Run(Box<SessionSolveRequest>),
}

/// One refined candidate universe row displayed in the `SESSION` Solve Basin Card.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveCandidateRow {
    /// Zero-based rank (`0` is the winner).
    pub rank: usize,
    /// Local convergence status.
    pub status: SolveStatus,
    /// Maximum constraint + bound violation.
    pub max_violation: f64,
    /// Evaluated objective value when `minimize` was specified.
    pub objective: Option<f64>,
    /// True when this candidate occupies a distinct solution basin.
    pub distinct_basin: bool,
    /// Materialized Multiverse branch name when `keep_branches` was enabled.
    pub branch: Option<String>,
    /// Source branch raced, when racing existing branches.
    pub source_branch: Option<String>,
    /// Solved scalar variable assignment.
    pub values: Vec<(String, f64)>,
}

/// Complete telemetry snapshot rendered by the frosted Solve Basin Card.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSnapshot {
    /// Constraint expressions solved.
    pub constraints: Vec<String>,
    /// Optional objective expression minimized.
    pub minimize: Option<String>,
    /// Winning convergence verdict.
    pub status: SolveStatus,
    /// Winning maximum residual violation.
    pub max_violation: f64,
    /// Winning objective value, if minimized.
    pub objective: Option<f64>,
    /// Iterations consumed by the winning universe.
    pub iterations: usize,
    /// Total live scene oracle evaluations across all universes/stages.
    pub oracle_evals: usize,
    /// Whether Peak 1 reverse-mode AD supplied exact scene output Jacobians.
    pub used_adjoint: bool,
    /// Multi-frame BPTT horizon (`1` for single-frame).
    pub bptt_steps: usize,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f32,
    /// Number of causal DAG stages synthesized by Dulmage–Mendelsohn decomposition.
    pub causal_stages: usize,
    /// Winning variable assignment sorted by name.
    pub values: Vec<(String, f64)>,
    /// Scene parameter names atomically applied by the solve.
    pub applied_params: Vec<String>,
    /// Stage-1 screened candidate count (`1` for single-universe solve).
    pub screened: usize,
    /// Stage-2 refined candidate count (`1` for single-universe solve).
    pub refined: usize,
    /// Distinct feasible solution basins discovered.
    pub distinct_solutions: usize,
    /// Winning Multiverse branch name, if any.
    pub winning_branch: Option<String>,
    /// Target branch merged into on `apply`, if any.
    pub merged_into: Option<String>,
    /// Top refined candidates sorted best-first.
    pub candidates: Vec<SolveCandidateRow>,
    /// Actor that triggered this solve (`"studio"`, `"@gemini"`, `"cmd"`, ...).
    pub origin: String,
}

impl SolveSnapshot {
    /// Builds a snapshot directly from [`Session::solve_constraints`].
    pub fn from_session_result(
        req: &SessionSolveRequest,
        out: &SessionSolveResult,
        elapsed_ms: f32,
        origin: impl Into<String>,
    ) -> Self {
        let values: Vec<(String, f64)> = out
            .result
            .values
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        let (screened, refined, distinct_solutions, winning_branch, merged_into, candidates) =
            if let Some(mv) = &out.multiverse {
                let rows = mv
                    .candidates
                    .iter()
                    .take(12)
                    .map(|c| SolveCandidateRow {
                        rank: c.rank,
                        status: c.status,
                        max_violation: c.max_violation,
                        objective: c.objective,
                        distinct_basin: c.distinct_basin,
                        branch: c.branch.clone(),
                        source_branch: c.source_branch.clone(),
                        values: c.values.iter().map(|(k, &v)| (k.clone(), v)).collect(),
                    })
                    .collect();
                (
                    mv.screened,
                    mv.refined,
                    mv.distinct_solutions,
                    mv.winning_branch.clone(),
                    mv.merged_into.clone(),
                    rows,
                )
            } else {
                let single = SolveCandidateRow {
                    rank: 0,
                    status: out.result.status,
                    max_violation: out.result.max_violation,
                    objective: out.objective,
                    distinct_basin: out.result.status == SolveStatus::Solved,
                    branch: None,
                    source_branch: None,
                    values: values.clone(),
                };
                (
                    1,
                    1,
                    usize::from(out.result.status == SolveStatus::Solved),
                    None,
                    None,
                    vec![single],
                )
            };

        Self {
            constraints: req.constraints.clone(),
            minimize: req.minimize.clone(),
            status: out.result.status,
            max_violation: out.result.max_violation,
            objective: out.objective,
            iterations: out.result.iterations,
            oracle_evals: out.oracle_evals,
            used_adjoint: out.used_adjoint,
            bptt_steps: req.bptt.steps.max(1),
            elapsed_ms,
            causal_stages: out.result.causal_plan.len(),
            values,
            applied_params: out.applied_params.clone(),
            screened,
            refined,
            distinct_solutions,
            winning_branch,
            merged_into,
            candidates,
            origin: origin.into(),
        }
    }

    /// Mirrors an MCP / JSON Creation Protocol `op: "solve"` exchange into a
    /// live Studio [`SolveSnapshot`] with zero external JSON crate dependencies.
    pub fn from_protocol_json(
        request_line: &str,
        response_line: &str,
        elapsed_ms: f32,
        origin: impl Into<String>,
    ) -> Option<Self> {
        let payload = json_object_slice(response_line, "ok").unwrap_or(response_line);
        let status_str = json_str(payload, "status")?;
        let status = parse_status(status_str)?;
        let max_violation = json_f64(payload, "max_violation").unwrap_or(0.0);
        let objective = json_f64(payload, "objective");
        let iterations = json_usize(payload, "iterations").unwrap_or(0);
        let oracle_evals = json_usize(payload, "oracle_evals").unwrap_or(0);
        let used_adjoint = json_bool(payload, "used_adjoint").unwrap_or(false);
        let bptt_steps = json_usize(request_line, "steps").unwrap_or(1).max(1);
        let constraints = json_str_array(request_line, "constraints");
        let minimize = json_str(request_line, "minimize").map(str::to_owned);
        let values = json_f64_object(payload, "values");
        let applied_params = json_str_array(payload, "applied_params");
        let causal_stages = json_array_len(payload, "causal_plan");

        let (screened, refined, distinct_solutions, winning_branch, merged_into, candidates) =
            if let Some(mv_obj) = json_object_slice(payload, "multiverse") {
                let screened = json_usize(mv_obj, "screened").unwrap_or(1);
                let refined = json_usize(mv_obj, "refined").unwrap_or(1);
                let distinct = json_usize(mv_obj, "distinct_solutions").unwrap_or(0);
                let win_br = json_str(mv_obj, "winning_branch").map(str::to_owned);
                let merged = json_str(mv_obj, "merged_into").map(str::to_owned);
                let mut rows = parse_candidate_array(mv_obj);
                if rows.is_empty() {
                    rows.push(SolveCandidateRow {
                        rank: 0,
                        status,
                        max_violation,
                        objective,
                        distinct_basin: status == SolveStatus::Solved,
                        branch: win_br.clone(),
                        source_branch: None,
                        values: values.clone(),
                    });
                }
                (screened, refined, distinct, win_br, merged, rows)
            } else {
                let row = SolveCandidateRow {
                    rank: 0,
                    status,
                    max_violation,
                    objective,
                    distinct_basin: status == SolveStatus::Solved,
                    branch: None,
                    source_branch: None,
                    values: values.clone(),
                };
                (
                    1,
                    1,
                    usize::from(status == SolveStatus::Solved),
                    None,
                    None,
                    vec![row],
                )
            };

        Some(Self {
            constraints,
            minimize,
            status,
            max_violation,
            objective,
            iterations,
            oracle_evals,
            used_adjoint,
            bptt_steps,
            elapsed_ms,
            causal_stages,
            values,
            applied_params,
            screened,
            refined,
            distinct_solutions,
            winning_branch,
            merged_into,
            candidates,
            origin: origin.into(),
        })
    }

    /// Concise one-line summary for console output and toasts.
    pub fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        let ad = if self.used_adjoint && self.bptt_steps > 1 {
            format!("BPTT x{}", self.bptt_steps)
        } else if self.used_adjoint {
            "AD".to_owned()
        } else {
            String::new()
        };
        if ad.is_empty() {
            parts.push(format!("solve {}", self.status.as_str()));
        } else {
            parts.push(format!("solve {} ({ad})", self.status.as_str()));
        }
        if self.screened > 1 || self.candidates.len() > 1 {
            parts.push(format!(
                "{}->{}u · {} basin(s)",
                self.screened, self.refined, self.distinct_solutions
            ));
        }
        parts.push(format!("viol {:.2e}", self.max_violation));
        if let Some(obj) = self.objective {
            parts.push(format!("obj {}", fmt_scalar(obj)));
        }
        if !self.values.is_empty() {
            let vals: Vec<String> = self
                .values
                .iter()
                .take(4)
                .map(|(k, v)| format!("{k}={}", fmt_scalar(*v)))
                .collect();
            let extra = if self.values.len() > 4 { " ..." } else { "" };
            parts.push(format!("{}{extra}", vals.join(" ")));
        }
        if !self.applied_params.is_empty() {
            parts.push(format!("applied {}", self.applied_params.join(",")));
        }
        parts.join(" · ")
    }

    /// Returns the best materialized candidate branch that still exists in
    /// `live_branches` and differs from `focused_branch` for one-click `[A|B]`
    /// Wipe Curtain comparison.
    pub fn comparable_branch(
        &self,
        focused_branch: &str,
        live_branches: &[String],
    ) -> Option<String> {
        let alive = |b: &str| b != focused_branch && live_branches.iter().any(|x| x == b);
        if let Some(wb) = &self.winning_branch
            && alive(wb)
        {
            return Some(wb.clone());
        }
        self.candidates
            .iter()
            .filter_map(|c| c.branch.as_ref())
            .find(|b| alive(b))
            .cloned()
    }

    /// Returns `true` when at least one solved variable matches a declared scalar
    /// scene `param` in `session`.
    pub fn has_applicable_scene_params(&self, session: &Session) -> bool {
        let Some(graph) = session.graph() else {
            return false;
        };
        self.values
            .iter()
            .any(|(name, v)| v.is_finite() && graph.params.iter().any(|p| p.name == *name))
    }
}

/// Applies every finite `(name, value)` in `values` whose name matches a
/// declared scalar scene parameter in `session`, returning applied parameter names.
pub fn apply_solved_values_to_session(
    session: &mut Session,
    values: &[(String, f64)],
) -> Result<Vec<String>, String> {
    let Some(graph) = session.graph() else {
        return Err("no scene is loaded".to_owned());
    };
    let declared: BTreeMap<String, Value> = graph
        .params
        .iter()
        .map(|p| (p.name.clone(), p.default.clone()))
        .collect();
    let mut applied = Vec::new();
    for (name, v) in values {
        if !v.is_finite() {
            continue;
        }
        let Some(default_val) = declared.get(name) else {
            continue;
        };
        let typed = match default_val {
            Value::Float(_) => Value::Float(*v as f32),
            Value::Double(_) => Value::Double(*v),
            Value::Int(_) => Value::Int(v.round() as i32),
            Value::Long(_) => Value::Long(v.round() as i64),
            Value::Bool(_) => Value::Bool(*v >= 0.5),
            _ => continue,
        };
        session
            .set_param(name, typed)
            .map_err(|e| format!("failed to set `{name}`: {e}"))?;
        applied.push(name.clone());
    }
    if applied.is_empty() {
        return Err("no solved variables match declared scene `param`s".to_owned());
    }
    Ok(applied)
}

/// Parses `:solve` raw argument string into a [`SolveCommand`].
///
/// Supports ergonomic unquoted constraints separated by `;` plus inline flags:
/// - `min=<expr>` / `minimize=<expr>`: scalar objective to minimize
/// - `u=<1..64>` / `universes=<1..64>`: parallel Halton universes
/// - `refine=<1..64>`: Stage-2 AD/BPTT refinement budget
/// - `steps=<1..64>` / `bptt=<1..64>`: multi-frame BPTT trajectory horizon
/// - `seed=<u64>`: deterministic Halton sequence offset
/// - `iters=<1..2000>`: max nonlinear iterations per coupled block
/// - `tol=<f64>`: convergence tolerance
/// - `pin=<var>:<val>` or `pin <var>=<val>`: pin variable(s)
/// - `bound=<var>:<lo>..<hi>` or `bound <var>=<lo>..<hi>`: box bounds
/// - `branches=<b1,b2,...>`: race existing Multiverse branches
/// - `keep`: commit distinct solution basins as zero-copy Multiverse branches
/// - `apply`: atomically apply winning parameters (and CoW-merge winner)
/// - `off` / `clear` / `close`: dismiss the Solve Basin Card
pub fn parse_solve_command(raw_args: &str) -> Result<SolveCommand, String> {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return Err(
            "usage: solve <c1>[; <c2>] [min=<expr>] [u=<1..64>] [steps=<T>] [keep] [apply]"
                .to_owned(),
        );
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "off" | "clear" | "close" | "hide"
    ) {
        return Ok(SolveCommand::Clear);
    }

    let mut req = SessionSolveRequest::default();
    let segments = split_unquoted(trimmed, ';');
    for seg in segments {
        let tokens = split_shell_words(seg.trim())?;
        if tokens.is_empty() {
            continue;
        }
        let mut expr_tokens: Vec<String> = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let tok = &tokens[i];
            let lower = tok.to_ascii_lowercase();
            if lower == "keep" || lower == "keep_branches" {
                req.keep_branches = true;
                i += 1;
                continue;
            }
            if lower == "apply" {
                req.apply = true;
                i += 1;
                continue;
            }
            if lower == "pin" {
                let Some(spec) = tokens.get(i + 1) else {
                    return Err("`pin` requires `<var>=<val>` (e.g. `pin x=3`)".to_owned());
                };
                parse_pin_spec(spec, &mut req.pins)?;
                i += 2;
                continue;
            }
            if lower == "bound" {
                let Some(spec) = tokens.get(i + 1) else {
                    return Err(
                        "`bound` requires `<var>=<lo>..<hi>` (e.g. `bound x=-5..5`)".to_owned()
                    );
                };
                parse_bound_spec(spec, &mut req.bounds)?;
                i += 2;
                continue;
            }
            if !tok.contains("==")
                && !tok.contains("<=")
                && !tok.contains(">=")
                && let Some((k, v)) = tok.split_once('=')
            {
                let kl = k.trim().to_ascii_lowercase();
                let val = strip_outer_quotes(v.trim());
                let handled = match kl.as_str() {
                    "min" | "minimize" => {
                        if val.is_empty() {
                            return Err("`min=` requires an expression".to_owned());
                        }
                        req.minimize = Some(val.to_owned());
                        true
                    }
                    "u" | "universes" => {
                        let n: usize = val
                            .parse()
                            .map_err(|_| format!("invalid `u={val}` (expected 1..=64)"))?;
                        if !(1..=64).contains(&n) {
                            return Err(format!("`u` must be between 1 and 64, got {n}"));
                        }
                        req.universes = n;
                        true
                    }
                    "refine" => {
                        let n: usize = val
                            .parse()
                            .map_err(|_| format!("invalid `refine={val}` (expected 1..=64)"))?;
                        if !(1..=64).contains(&n) {
                            return Err(format!("`refine` must be between 1 and 64, got {n}"));
                        }
                        req.refine = Some(n);
                        true
                    }
                    "steps" | "bptt" => {
                        let n: usize = val.parse().map_err(|_| {
                            format!("invalid `steps={val}` (expected 1..={MAX_BPTT_STEPS})")
                        })?;
                        if n == 0 || n > MAX_BPTT_STEPS {
                            return Err(format!(
                                "`steps` must be between 1 and {MAX_BPTT_STEPS}, got {n}"
                            ));
                        }
                        req.bptt = BpttConfig {
                            steps: n,
                            ..req.bptt
                        };
                        true
                    }
                    "dt" => {
                        let dt: f64 = val
                            .parse()
                            .map_err(|_| format!("invalid `dt={val}` (expected positive float)"))?;
                        if !dt.is_finite() || dt <= 0.0 {
                            return Err(format!("`dt` must be positive and finite, got `{val}`"));
                        }
                        req.bptt.dt = dt;
                        true
                    }
                    "seed" => {
                        req.seed = val
                            .parse()
                            .map_err(|_| format!("invalid `seed={val}` (expected integer)"))?;
                        true
                    }
                    "iters" | "max_iters" => {
                        let n: usize = val
                            .parse()
                            .map_err(|_| format!("invalid `iters={val}` (expected 1..=2000)"))?;
                        if !(1..=2000).contains(&n) {
                            return Err(format!("`iters` must be in 1..=2000, got {n}"));
                        }
                        req.max_iters = n;
                        true
                    }
                    "tol" | "tolerance" => {
                        let t: f64 = val.parse().map_err(|_| {
                            format!("invalid `tol={val}` (expected positive number)")
                        })?;
                        if !t.is_finite() || t <= 0.0 {
                            return Err(format!("`tol` must be positive and finite, got `{val}`"));
                        }
                        req.tolerance = t;
                        true
                    }
                    "branches" => {
                        for b in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            req.branches.push(b.to_owned());
                        }
                        true
                    }
                    "free" => {
                        let vars: Vec<String> = val
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .collect();
                        if !vars.is_empty() {
                            req.free = Some(vars);
                        }
                        true
                    }
                    "pin" => {
                        parse_pin_spec(val, &mut req.pins)?;
                        true
                    }
                    "bound" => {
                        parse_bound_spec(val, &mut req.bounds)?;
                        true
                    }
                    _ => false,
                };
                if handled {
                    i += 1;
                    continue;
                }
            }
            expr_tokens.push(strip_outer_quotes(tok).to_owned());
            i += 1;
        }
        let expr = expr_tokens.join(" ");
        let expr = expr.trim();
        if !expr.is_empty() {
            req.constraints.push(expr.to_owned());
        }
    }

    if req.constraints.is_empty() {
        return Err(
            "solve needs at least one constraint (e.g. `solve x + y == 10; x - y == 2`)".to_owned(),
        );
    }
    Ok(SolveCommand::Run(Box::new(req)))
}

fn parse_pin_spec(raw: &str, pins: &mut BTreeMap<String, f64>) -> Result<(), String> {
    let (var, val_str) = raw
        .split_once(':')
        .or_else(|| raw.split_once('='))
        .ok_or_else(|| format!("invalid pin `{raw}` (use `pin var=val` or `pin=var:val`)"))?;
    let var = var.trim();
    if var.is_empty() {
        return Err(format!("empty variable name in pin `{raw}`"));
    }
    let v: f64 = val_str
        .trim()
        .parse()
        .ok()
        .filter(|x: &f64| x.is_finite())
        .ok_or_else(|| format!("invalid finite number in pin `{raw}`"))?;
    pins.insert(var.to_owned(), v);
    Ok(())
}

fn parse_bound_spec(raw: &str, bounds: &mut BTreeMap<String, (f64, f64)>) -> Result<(), String> {
    let (var, range) = raw
        .split_once(':')
        .or_else(|| raw.split_once('='))
        .ok_or_else(|| {
            format!("invalid bound `{raw}` (use `bound var=lo..hi` or `bound=var:lo..hi`)")
        })?;
    let var = var.trim();
    let (lo_s, hi_s) = range
        .split_once("..")
        .or_else(|| range.split_once(','))
        .ok_or_else(|| format!("invalid bound range `{raw}` (expected `lo..hi`)"))?;
    let lo: f64 = lo_s
        .trim()
        .parse()
        .ok()
        .filter(|x: &f64| x.is_finite())
        .ok_or_else(|| format!("invalid lower bound in `{raw}`"))?;
    let hi: f64 = hi_s
        .trim()
        .parse()
        .ok()
        .filter(|x: &f64| x.is_finite())
        .ok_or_else(|| format!("invalid upper bound in `{raw}`"))?;
    if lo > hi {
        return Err(format!("bound `{var}` min ({lo}) > max ({hi})"));
    }
    bounds.insert(var.to_owned(), (lo, hi));
    Ok(())
}

fn split_unquoted(input: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut quote: Option<char> = None;
    let mut start = 0;
    for (idx, ch) in input.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == sep => {
                parts.push(&input[start..idx]);
                start = idx + ch.len_utf8();
            }
            None => {}
        }
    }
    parts.push(&input[start..]);
    parts
}

fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => {
                cur.push(ch);
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                cur.push(ch);
            }
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if quote.is_some() {
        return Err("unclosed quote in `solve` command".to_owned());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

fn strip_outer_quotes(s: &str) -> &str {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Compact scalar formatter shared by solve summaries and the Basin Card.
pub fn fmt_scalar(v: f64) -> String {
    if !v.is_finite() {
        return if v.is_nan() {
            "NaN".to_owned()
        } else if v.is_sign_positive() {
            "+inf".to_owned()
        } else {
            "-inf".to_owned()
        };
    }
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if !(1e-3..1e4).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn parse_status(s: &str) -> Option<SolveStatus> {
    match s {
        "solved" => Some(SolveStatus::Solved),
        "max_iterations" => Some(SolveStatus::MaxIterations),
        "infeasible" => Some(SolveStatus::Infeasible),
        _ => None,
    }
}

// ---- Minimal zero-dependency JSON field extractors for mirroring AI `op: "solve"` ----

fn find_json_key<'a>(src: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            b'"' => {
                if depth == 1 && src[i..].starts_with(&needle) {
                    let after = src[i + needle.len()..].trim_start();
                    if let Some(rest) = after.strip_prefix(':') {
                        return Some(rest.trim_start());
                    }
                }
                in_str = true;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn json_str<'a>(src: &'a str, key: &str) -> Option<&'a str> {
    let rest = find_json_key(src, key)?.strip_prefix('"')?;
    let mut esc = false;
    for (i, ch) in rest.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if ch == '\\' {
            esc = true;
            continue;
        }
        if ch == '"' {
            return Some(&rest[..i]);
        }
    }
    None
}

fn json_f64(src: &str, key: &str) -> Option<f64> {
    let rest = find_json_key(src, key)?;
    let end = rest
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

fn json_usize(src: &str, key: &str) -> Option<usize> {
    let rest = find_json_key(src, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<usize>().ok()
}

fn json_bool(src: &str, key: &str) -> Option<bool> {
    let rest = find_json_key(src, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn matched_bracket_slice(rest: &str, open: u8, close: u8) -> Option<&str> {
    let bytes = rest.as_bytes();
    if bytes.first().copied() != Some(open) {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(&rest[..=i]);
            }
        }
    }
    None
}

fn json_object_slice<'a>(src: &'a str, key: &str) -> Option<&'a str> {
    let rest = find_json_key(src, key)?;
    matched_bracket_slice(rest, b'{', b'}')
}

fn json_str_array(src: &str, key: &str) -> Vec<String> {
    let Some(rest) = find_json_key(src, key) else {
        return Vec::new();
    };
    let Some(arr) = matched_bracket_slice(rest, b'[', b']') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let inner = &arr[1..arr.len().saturating_sub(1)];
    let mut rest = inner.trim_start();
    while !rest.is_empty() {
        if let Some(s) = rest.strip_prefix('"') {
            let mut esc = false;
            let mut end = None;
            for (i, ch) in s.char_indices() {
                if esc {
                    esc = false;
                    continue;
                }
                if ch == '\\' {
                    esc = true;
                    continue;
                }
                if ch == '"' {
                    end = Some(i);
                    break;
                }
            }
            let Some(end) = end else { break };
            out.push(s[..end].to_owned());
            rest = s[end + 1..].trim_start();
            if let Some(r) = rest.strip_prefix(',') {
                rest = r.trim_start();
            }
        } else {
            break;
        }
    }
    out
}

fn json_array_len(src: &str, key: &str) -> usize {
    let Some(rest) = find_json_key(src, key) else {
        return 0;
    };
    let Some(arr) = matched_bracket_slice(rest, b'[', b']') else {
        return 0;
    };
    let inner = arr[1..arr.len().saturating_sub(1)].trim();
    if inner.is_empty() {
        return 0;
    }
    let mut count = 1usize;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for b in inner.bytes() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            b',' if depth == 0 => count += 1,
            _ => {}
        }
    }
    count
}

fn json_f64_object(src: &str, key: &str) -> Vec<(String, f64)> {
    let Some(obj) = json_object_slice(src, key) else {
        return Vec::new();
    };
    let inner = obj[1..obj.len().saturating_sub(1)].trim();
    let mut out = Vec::new();
    let mut rest = inner;
    while !rest.is_empty() {
        let Some(s) = rest.strip_prefix('"') else {
            break;
        };
        let Some(q) = s.find('"') else { break };
        let k = &s[..q];
        let after = s[q + 1..].trim_start();
        let Some(after) = after.strip_prefix(':') else {
            break;
        };
        let after = after.trim_start();
        let end = after
            .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
            .unwrap_or(after.len());
        if let Ok(v) = after[..end].parse::<f64>()
            && v.is_finite()
        {
            out.push((k.to_owned(), v));
        }
        let next = after[end..].trim_start();
        if let Some(comma) = next.find(',') {
            rest = next[comma + 1..].trim_start();
        } else {
            break;
        }
    }
    out
}

fn parse_candidate_array(mv_obj: &str) -> Vec<SolveCandidateRow> {
    let Some(rest) = find_json_key(mv_obj, "candidates") else {
        return Vec::new();
    };
    let Some(arr) = matched_bracket_slice(rest, b'[', b']') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cur = arr[1..arr.len().saturating_sub(1)].trim_start();
    while !cur.is_empty() && out.len() < 12 {
        let Some(item) = matched_bracket_slice(cur, b'{', b'}') else {
            break;
        };
        let rank = json_usize(item, "rank").unwrap_or(out.len());
        let status = json_str(item, "status")
            .and_then(parse_status)
            .unwrap_or(SolveStatus::MaxIterations);
        let max_violation = json_f64(item, "max_violation").unwrap_or(0.0);
        let objective = json_f64(item, "objective");
        let distinct_basin = json_bool(item, "distinct_basin").unwrap_or(false);
        let branch = json_str(item, "branch").map(str::to_owned);
        let source_branch = json_str(item, "source_branch").map(str::to_owned);
        let values = json_f64_object(item, "values");
        out.push(SolveCandidateRow {
            rank,
            status,
            max_violation,
            objective,
            distinct_basin,
            branch,
            source_branch,
            values,
        });
        cur = cur[item.len()..].trim_start();
        if let Some(r) = cur.strip_prefix(',') {
            cur = r.trim_start();
        }
    }
    out
}
