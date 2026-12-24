//! Bidirectional constraint solving, automatic causal DAG synthesis, and
//! Multiverse × Adjoint global-local hybrid solving on a live [`Session`].
//!
//! Couples:
//! - L6 [`entelechy_graph::constraint`] (Dulmage–Mendelsohn causal DAG +
//!   projected Augmented-Lagrangian Levenberg–Marquardt),
//! - Peak 1 reverse-mode GPU/JIT automatic differentiation & $O(\sqrt{T})$
//!   checkpointed multi-frame BPTT ([`Session::grad_trajectory`]), and
//! - Peak 2 zero-copy Copy-on-Write Multiverse Runtime ([`crate::multiverse`])
//!   for deterministic Halton multi-start exploration, diversity-preserving
//!   basin screening, parallel law-branch racing, objective selection, and
//!   atomic CoW winner merging.

use std::collections::{BTreeMap, BTreeSet};

use entelechy_abi::{Context, Scalar, Value};
use entelechy_graph::adjoint::{BpttConfig, GradSeed, GradTarget, SeedSpec};
use entelechy_graph::constraint::{
    CExpr, Constraint, OracleSample, OutputOracle, OutputRef, SolveRequest, SolveResult,
    SolveStatus, eval_expr, evaluate_max_violation, extract_simple_bounds, parse_constraint,
    parse_expr, solve_system,
};
use entelechy_graph::{Graph, NodeId};
use entelechy_ir::IrHash;

use crate::multiverse::{MultiverseSharing, UniverseId};

use super::Session;

/// Maximum total candidate universes allowed in one multiverse solve call.
pub const MAX_SOLVE_UNIVERSES: usize = 64;

/// Declarative constraint-solving request against a live [`Session`].
#[derive(Clone, Debug)]
pub struct SessionSolveRequest {
    /// Constraint expressions (`lhs == rhs`, `lhs <= rhs`, `lhs >= rhs`),
    /// optionally referencing live scene outputs via `output(name[.field][@idx])`.
    pub constraints: Vec<String>,
    /// Variables pinned to fixed scalar values (reverses causal DAG automatically).
    pub pins: BTreeMap<String, f64>,
    /// Optional explicit list of free variables to solve. When `None`, every
    /// unpinned variable in `constraints` is solved.
    pub free: Option<Vec<String>>,
    /// Optional box bounds `(min, max)` on free variables used both for
    /// deterministic multi-start exploration and projected local steps.
    pub bounds: BTreeMap<String, (f64, f64)>,
    /// Optional scalar objective expression to minimize among feasible
    /// (`Solved`) universes (same syntax as constraint sides, including
    /// `output(name[.field][@idx])`).
    pub minimize: Option<String>,
    /// Number of parallel starting universes to explore deterministically per
    /// source branch (`1..=64`, default `1`). Candidate 0 is always the branch's
    /// current assignment (strict monotonicity).
    pub universes: usize,
    /// Number of Stage-1 screened candidates to polish with exact AD/BPTT in
    /// Stage 2 (`None` defaults to `min(total_candidates, 6)` when
    /// `total_candidates > 6`, otherwise refines every candidate).
    pub refine: Option<usize>,
    /// Optional explicit starting parameter hypotheses evaluated before Halton
    /// low-discrepancy points.
    pub seeds: Vec<BTreeMap<String, f64>>,
    /// Optional existing Multiverse branch names or `uN` universe ids to race
    /// in parallel (each with its own Kernel laws, committed `<~` GPU state
    /// handles, and parameters).
    pub branches: Vec<String>,
    /// Deterministic offset into the Halton quasi-random low-discrepancy
    /// sequence (default `0`).
    pub seed: u64,
    /// When `true`, commits each distinct refined basin into the live CoW
    /// Multiverse DAG as inspectable zero-copy branches (`solve/N/cK`).
    pub keep_branches: bool,
    /// Whether to atomically apply the winning solved parameters (and CoW-merge
    /// the winning universe when racing branches or keeping branches) back onto
    /// the live session when converged.
    pub apply: bool,
    /// Maximum nonlinear iterations per coupled block.
    pub max_iters: usize,
    /// Maximum acceptable constraint violation.
    pub tolerance: f64,
    /// Multi-frame BPTT configuration (`steps = 1` for single-frame solving,
    /// `steps > 1` for checkpointed multi-frame trajectory inverse solving).
    pub bptt: BpttConfig,
}

impl Default for SessionSolveRequest {
    fn default() -> Self {
        Self {
            constraints: Vec::new(),
            pins: BTreeMap::new(),
            free: None,
            bounds: BTreeMap::new(),
            minimize: None,
            universes: 1,
            refine: None,
            seeds: Vec::new(),
            branches: Vec::new(),
            seed: 0,
            keep_branches: false,
            apply: false,
            max_iters: 120,
            tolerance: 1.0e-5,
            bptt: BpttConfig::default(),
        }
    }
}

/// Summary of one refined candidate universe in a Multiverse × Adjoint solve.
#[derive(Clone, Debug)]
pub struct SolveCandidate {
    /// Zero-based rank after lexicographic selection (`0` is the winner).
    pub rank: usize,
    /// Original deterministic candidate index before sorting.
    pub candidate_index: usize,
    /// Source branch name if racing existing Multiverse branches.
    pub source_branch: Option<String>,
    /// Source immutable [`UniverseId`] if run against the Multiverse DAG.
    pub source_universe: Option<UniverseId>,
    /// Committed branch name in the Multiverse DAG when `keep_branches` saved
    /// this candidate.
    pub branch: Option<String>,
    /// Committed [`UniverseId`] when materialized in the Multiverse DAG.
    pub universe_id: Option<UniverseId>,
    /// Content-addressed SHA-256 `world_hash` when materialized in the DAG.
    pub world_hash: Option<IrHash>,
    /// Local AD/BPTT convergence verdict.
    pub status: SolveStatus,
    /// Final maximum constraint + bound violation.
    pub max_violation: f64,
    /// Evaluated `minimize` objective at the solved assignment (when requested).
    pub objective: Option<f64>,
    /// Local solver iterations consumed by this candidate.
    pub iterations: usize,
    /// Live scene oracle evaluations consumed by this candidate.
    pub oracle_evals: usize,
    /// Starting values of free variables for this candidate.
    pub start: BTreeMap<String, f64>,
    /// Final solved variable assignment.
    pub values: BTreeMap<String, f64>,
    /// Whether this candidate represents a distinct basin (not a duplicate of a
    /// higher-ranked candidate in the same source universe).
    pub distinct_basin: bool,
}

/// Structured telemetry from a Multiverse × Adjoint global-local solve.
#[derive(Clone, Debug)]
pub struct MultiverseSolveReport {
    /// Total initial candidate universes generated and screened in Stage 1.
    pub screened: usize,
    /// Number of survivors polished with exact reverse-mode AD / BPTT in Stage 2.
    pub refined: usize,
    /// Number of distinct feasible (`Solved`) solution basins discovered.
    pub distinct_solutions: usize,
    /// Winning branch name (source or committed branch), if applicable.
    pub winning_branch: Option<String>,
    /// Winning [`UniverseId`], if materialized in the Multiverse DAG.
    pub winning_universe: Option<UniverseId>,
    /// Target branch into which the winning universe was CoW-merged on `apply`.
    pub merged_into: Option<String>,
    /// Updated CoW structural-sharing telemetry when the Multiverse DAG was used.
    pub sharing: Option<MultiverseSharing>,
    /// All refined candidates sorted best-first (`candidates[0]` is the winner).
    pub candidates: Vec<SolveCandidate>,
}

/// Outcome of [`Session::solve_constraints`].
#[derive(Clone, Debug)]
pub struct SessionSolveResult {
    /// Underlying L6 constraint solver result of the winning universe.
    pub result: SolveResult,
    /// Evaluated `minimize` objective of the winning universe (when requested).
    pub objective: Option<f64>,
    /// Scene graph parameter names that were atomically updated when `apply` was
    /// `true` and solving succeeded.
    pub applied_params: Vec<String>,
    /// Whether Peak 1 reverse-mode AD (`Session::grad`) supplied exact output
    /// Jacobians during the solve.
    pub used_adjoint: bool,
    /// Total number of live scene oracle evaluations executed across all stages.
    pub oracle_evals: usize,
    /// Present whenever Multiverse global-local exploration (`universes > 1`,
    /// `seeds`, `branches`, or `keep_branches`) was used.
    pub multiverse: Option<MultiverseSolveReport>,
}

#[derive(Clone, Debug)]
struct ResolvedOutput {
    node: NodeId,
    port: String,
    scalar_index: usize,
    element_index: Option<usize>,
}

#[derive(Clone, Debug)]
struct BranchContext {
    source_branch: Option<String>,
    source_universe: Option<UniverseId>,
    base_params: BTreeMap<String, Value>,
}

#[derive(Clone, Debug)]
struct CandidateSeed {
    candidate_index: usize,
    branch_ctx_idx: usize,
    initial: BTreeMap<String, f64>,
    start_free: BTreeMap<String, f64>,
    primal_violation: f64,
    primal_objective: Option<f64>,
}

struct RefinedCandidate {
    seed: CandidateSeed,
    result: SolveResult,
    objective: Option<f64>,
    oracle_evals: usize,
    used_adjoint: bool,
    distinct_basin: bool,
    branch: Option<String>,
    universe_id: Option<UniverseId>,
    world_hash: Option<IrHash>,
}

impl Session {
    /// Synthesizes a directed causal DAG from declarative bidirectional
    /// constraints and solves all free variables, using Peak 1 reverse-mode
    /// [`Session::grad_trajectory`] for live `output(...)` probes without
    /// mutating committed `<~` state.
    ///
    /// When `req.universes > 1`, `req.seeds`, `req.branches`, or
    /// `req.keep_branches` is active, runs the two-stage **Multiverse × Adjoint**
    /// hybrid solver: deterministic Halton exploration + diversity-preserving
    /// primal screening + exact AD/BPTT polish + optional zero-copy CoW branch
    /// commits and atomic winner merge.
    pub fn solve_constraints(
        &mut self,
        context: &Context,
        req: &SessionSolveRequest,
    ) -> Result<SessionSolveResult, String> {
        if req.constraints.is_empty() {
            return Err("`solve` requires at least one constraint".into());
        }
        if req.universes == 0 || req.universes > MAX_SOLVE_UNIVERSES {
            return Err(format!(
                "`universes` must be between 1 and {MAX_SOLVE_UNIVERSES}, got {}",
                req.universes
            ));
        }
        if let Some(refine) = req.refine
            && (refine == 0 || refine > MAX_SOLVE_UNIVERSES)
        {
            return Err(format!(
                "`refine` must be between 1 and {MAX_SOLVE_UNIVERSES}, got {refine}"
            ));
        }
        for (v, &(lo, hi)) in &req.bounds {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(format!("invalid bounds for `{v}`: [{lo}, {hi}]"));
            }
        }

        let mut parsed = Vec::with_capacity(req.constraints.len());
        for src in &req.constraints {
            parsed.push(parse_constraint(src)?);
        }
        let minimize_expr = match &req.minimize {
            Some(src) => Some(parse_expr(src)?),
            None => None,
        };

        let original_params = self.params().clone();
        let graph = self.world.backing.shared_graph().cloned();
        let param_defaults: BTreeMap<String, Value> = graph
            .as_ref()
            .map(|g| {
                g.params
                    .iter()
                    .map(|p| (p.name.clone(), p.default.clone()))
                    .collect()
            })
            .unwrap_or_default();

        // Resolve every `output(...)` reference in `constraints` and `minimize`.
        let mut resolved_outputs: BTreeMap<OutputRef, ResolvedOutput> = BTreeMap::new();
        let mut all_output_refs: BTreeSet<OutputRef> = BTreeSet::new();
        for c in &parsed {
            for oref in c.outputs() {
                all_output_refs.insert(oref);
            }
        }
        if let Some(expr) = &minimize_expr {
            expr.collect_outputs(&mut all_output_refs);
        }
        for oref in all_output_refs {
            if let std::collections::btree_map::Entry::Vacant(slot) = resolved_outputs.entry(oref) {
                let g = graph.as_ref().ok_or_else(|| {
                    format!(
                        "constraint references `{}`, but no scene is loaded in this session",
                        slot.key()
                    )
                })?;
                let res = resolve_output_ref(self, g, slot.key())?;
                slot.insert(res);
            }
        }

        let is_multiverse = req.universes > 1
            || !req.seeds.is_empty()
            || !req.branches.is_empty()
            || req.keep_branches;

        if !is_multiverse {
            return self.solve_single_universe(
                context,
                req,
                parsed,
                minimize_expr.as_ref(),
                &original_params,
                &param_defaults,
                &resolved_outputs,
            );
        }

        self.solve_multiverse(
            context,
            req,
            &parsed,
            minimize_expr.as_ref(),
            &original_params,
            &param_defaults,
            &resolved_outputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_single_universe(
        &mut self,
        context: &Context,
        req: &SessionSolveRequest,
        parsed: Vec<Constraint>,
        minimize_expr: Option<&CExpr>,
        original_params: &BTreeMap<String, Value>,
        param_defaults: &BTreeMap<String, Value>,
        resolved_outputs: &BTreeMap<OutputRef, ResolvedOutput>,
    ) -> Result<SessionSolveResult, String> {
        let initial = scalar_params_map(param_defaults, original_params);
        let solve_req = SolveRequest {
            constraints: parsed,
            pins: req.pins.clone(),
            initial,
            free: req.free.clone(),
            bounds: req.bounds.clone(),
            max_iters: req.max_iters,
            tolerance: req.tolerance,
        };

        let mut oracle = SessionOutputOracle {
            session: self,
            context: *context,
            param_defaults,
            resolved_outputs,
            bptt: req.bptt,
            used_adjoint: false,
            eval_count: 0,
        };
        let solve_outcome = solve_system(&solve_req, &mut oracle);
        let objective = match (&solve_outcome, minimize_expr) {
            (Ok(res), Some(expr)) => {
                eval_objective_with_oracle(&mut oracle, expr, &res.values).ok()
            }
            _ => None,
        };
        let used_adjoint = oracle.used_adjoint;
        let oracle_evals = oracle.eval_count;

        // Always restore original parameter overrides first so history and
        // rollback invariants stay spotless.
        self.replace_params_direct(original_params)?;

        let result = solve_outcome?;
        let mut applied_params = Vec::new();
        if req.apply && result.status == SolveStatus::Solved {
            for (name, &val) in &result.values {
                if let Some(def) = param_defaults.get(name)
                    && let Some(typed) = f64_as_value(val, def)
                {
                    self.set_param(name, typed)?;
                    applied_params.push(name.clone());
                }
            }
        }

        Ok(SessionSolveResult {
            result,
            objective,
            applied_params,
            used_adjoint,
            oracle_evals,
            multiverse: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_multiverse(
        &mut self,
        context: &Context,
        req: &SessionSolveRequest,
        parsed: &[Constraint],
        minimize_expr: Option<&CExpr>,
        original_params: &BTreeMap<String, Value>,
        param_defaults: &BTreeMap<String, Value>,
        resolved_outputs: &BTreeMap<OutputRef, ResolvedOutput>,
    ) -> Result<SessionSolveResult, String> {
        let touch_multiverse = req.keep_branches || !req.branches.is_empty();
        let orig_head = if touch_multiverse {
            Some(self.multiverse_ensure_and_sync()?)
        } else {
            None
        };

        // Resolve source branch contexts up front before mutating anything.
        let branch_contexts: Vec<BranchContext> = if !req.branches.is_empty() {
            let mut contexts = Vec::with_capacity(req.branches.len());
            for target in &req.branches {
                let (branch_opt, uid) = self.multiverse_resolve_target(target)?;
                let base_params = self
                    .multiverse_node_params(uid)
                    .ok_or_else(|| format!("universe `{uid}` does not exist"))?;
                contexts.push(BranchContext {
                    source_branch: Some(branch_opt.unwrap_or_else(|| target.clone())),
                    source_universe: Some(uid),
                    base_params,
                });
            }
            contexts
        } else {
            vec![BranchContext {
                source_branch: orig_head.as_ref().and_then(|(b, _)| b.clone()),
                source_universe: orig_head.as_ref().map(|(_, id)| *id),
                base_params: original_params.clone(),
            }]
        };

        // Determine free variables & effective search boxes for deterministic exploration.
        let free_vars = resolve_free_vars(parsed, minimize_expr, &req.pins, req.free.as_deref());
        let inferred_bounds = extract_simple_bounds(parsed);
        let baseline_scalars = scalar_params_map(param_defaults, original_params);
        let search_boxes =
            build_search_boxes(&free_vars, &baseline_scalars, &req.bounds, &inferred_bounds);

        // Generate deterministic candidate starting points across all branch contexts.
        let mut candidates = generate_candidates(
            &branch_contexts,
            param_defaults,
            &free_vars,
            &search_boxes,
            &req.bounds,
            &req.seeds,
            req.universes,
            req.seed,
        );
        if candidates.len() > MAX_SOLVE_UNIVERSES {
            candidates.truncate(MAX_SOLVE_UNIVERSES);
        }

        let screened = candidates.len();
        let default_refine = if screened > 6 {
            6.max(branch_contexts.len())
        } else {
            screened
        };
        let refine_budget = req
            .refine
            .unwrap_or(default_refine)
            .clamp(1, screened.max(1));

        // Execute Stage 1 screening + Stage 2 AD/BPTT refinement inside a
        // guarded closure so original HEAD & params are ALWAYS restored on error.
        let run_result = (|| -> Result<(Vec<RefinedCandidate>, usize, bool), String> {
            let mut total_oracle_evals = 0usize;
            let mut any_adjoint = false;
            let mut active_node: Option<UniverseId> = orig_head.as_ref().map(|(_, id)| *id);

            let constraint_outputs: Vec<OutputRef> = {
                let mut set = BTreeSet::new();
                for c in parsed {
                    for o in c.outputs() {
                        set.insert(o);
                    }
                }
                if let Some(expr) = minimize_expr {
                    expr.collect_outputs(&mut set);
                }
                set.into_iter().collect()
            };

            // Stage 1: Fast primal screening (zero backward AD) when `screened > refine_budget`.
            let survivors: Vec<CandidateSeed> = if screened > refine_budget {
                for cand in &mut candidates {
                    let ctx = &branch_contexts[cand.branch_ctx_idx];
                    if let Some(uid) = ctx.source_universe
                        && active_node != Some(uid)
                    {
                        self.multiverse_install_node(uid)?;
                        active_node = Some(uid);
                    }
                    let mut oracle = SessionOutputOracle {
                        session: self,
                        context: *context,
                        param_defaults,
                        resolved_outputs,
                        bptt: req.bptt,
                        used_adjoint: false,
                        eval_count: 0,
                    };
                    let mut probe_vars = cand.initial.clone();
                    for (k, &v) in &req.pins {
                        probe_vars.insert(k.clone(), v);
                    }
                    let sample = if constraint_outputs.is_empty() {
                        OracleSample::default()
                    } else {
                        oracle
                            .eval(&probe_vars, &constraint_outputs, &[])
                            .unwrap_or_default()
                    };
                    total_oracle_evals += oracle.eval_count;
                    cand.primal_violation =
                        evaluate_max_violation(parsed, &probe_vars, &sample.values, &req.bounds)
                            .unwrap_or(f64::INFINITY);
                    cand.primal_objective = minimize_expr.and_then(|expr| {
                        eval_expr(expr, &probe_vars, &sample.values)
                            .ok()
                            .filter(|v| v.is_finite())
                    });
                }
                select_diverse_survivors(
                    candidates,
                    refine_budget,
                    branch_contexts.len(),
                    &free_vars,
                    &search_boxes,
                )
            } else {
                candidates
            };

            // Stage 2: Exact reverse-mode AD / checkpointed BPTT polish per survivor.
            // Sort temporarily by `branch_ctx_idx` to minimize universe node switches.
            let mut ordered = survivors;
            ordered.sort_by_key(|c| (c.branch_ctx_idx, c.candidate_index));

            let mut refined = Vec::with_capacity(ordered.len());
            for cand in ordered {
                let ctx = &branch_contexts[cand.branch_ctx_idx];
                if let Some(uid) = ctx.source_universe
                    && active_node != Some(uid)
                {
                    self.multiverse_install_node(uid)?;
                    active_node = Some(uid);
                }
                // Reset branch base parameters cleanly before each candidate's solve.
                self.replace_params_direct(&ctx.base_params)?;

                let solve_req = SolveRequest {
                    constraints: parsed.to_vec(),
                    pins: req.pins.clone(),
                    initial: cand.initial.clone(),
                    free: req.free.clone(),
                    bounds: req.bounds.clone(),
                    max_iters: req.max_iters,
                    tolerance: req.tolerance,
                };
                let mut oracle = SessionOutputOracle {
                    session: self,
                    context: *context,
                    param_defaults,
                    resolved_outputs,
                    bptt: req.bptt,
                    used_adjoint: false,
                    eval_count: 0,
                };
                let res = solve_system(&solve_req, &mut oracle)?;
                let objective = match minimize_expr {
                    Some(expr) => eval_objective_with_oracle(&mut oracle, expr, &res.values).ok(),
                    None => None,
                };
                let evals = oracle.eval_count;
                let adj = oracle.used_adjoint;
                total_oracle_evals += evals;
                any_adjoint |= adj;

                refined.push(RefinedCandidate {
                    seed: cand,
                    result: res,
                    objective,
                    oracle_evals: evals,
                    used_adjoint: adj,
                    distinct_basin: false,
                    branch: None,
                    universe_id: None,
                    world_hash: None,
                });
            }

            Ok((refined, total_oracle_evals, any_adjoint))
        })();

        // Always restore original live state & HEAD cleanly before committing or returning.
        if let Some((ref orig_branch, orig_node)) = orig_head {
            self.multiverse_restore_head(orig_branch.clone(), orig_node)?;
        } else {
            self.replace_params_direct(original_params)?;
        }

        let (mut refined, total_oracle_evals, any_adjoint) = run_result?;

        // Stage 3: Deterministic lexicographic ranking + distinct basin marking.
        let has_objective = minimize_expr.is_some();
        refined.sort_by(|a, b| compare_refined(a, b, has_objective, &free_vars, &baseline_scalars));
        let distinct_solutions =
            mark_distinct_basins(&mut refined, &branch_contexts, &free_vars, &search_boxes);

        // Stage 4: Optional zero-copy CoW Multiverse branch commits + atomic winner apply/merge.
        let mut applied_params = Vec::new();
        let mut merged_into = None;

        if touch_multiverse {
            let prefix = self.multiverse_next_solve_prefix();
            if req.keep_branches {
                let multi_source = branch_contexts.len() > 1;
                for (rank, cand) in refined.iter_mut().enumerate() {
                    if !cand.distinct_basin && rank != 0 {
                        continue;
                    }
                    let ctx = &branch_contexts[cand.seed.branch_ctx_idx];
                    let Some(base_uid) = ctx.source_universe else {
                        continue;
                    };
                    let overrides = typed_param_overrides(&cand.result.values, param_defaults);
                    let branch_name = if multi_source {
                        let tag = sanitize_branch_tag(ctx.source_branch.as_deref().unwrap_or("u"));
                        format!("{prefix}/{tag}_c{rank}")
                    } else {
                        format!("{prefix}/c{rank}")
                    };
                    let label = match cand.objective {
                        Some(obj) if obj.is_finite() => format!(
                            "solve rank {rank} ({}, obj={obj:.4})",
                            cand.result.status.as_str()
                        ),
                        _ => format!(
                            "solve rank {rank} ({}, viol={:.2e})",
                            cand.result.status.as_str(),
                            cand.result.max_violation
                        ),
                    };
                    let summary = self.multiverse_commit_solution_child(
                        base_uid,
                        Some(&branch_name),
                        label,
                        &overrides,
                    )?;
                    cand.branch = Some(branch_name);
                    cand.universe_id = Some(summary.id);
                    cand.world_hash = Some(summary.world_hash);
                }
            }

            // Apply / CoW-merge the winning universe onto live HEAD when `apply == true`.
            if req.apply && refined[0].result.status == SolveStatus::Solved {
                let winner = &mut refined[0];
                let ctx = &branch_contexts[winner.seed.branch_ctx_idx];
                let overrides = typed_param_overrides(&winner.result.values, param_defaults);
                applied_params = overrides.keys().cloned().collect();

                let winner_uid = match winner.universe_id {
                    Some(uid) => uid,
                    None => {
                        let base_uid = ctx
                            .source_universe
                            .expect("multiverse solve always has a source universe");
                        let summary = self.multiverse_commit_solution_child(
                            base_uid,
                            None,
                            format!(
                                "solve winner from {}",
                                ctx.source_branch.as_deref().unwrap_or("head")
                            ),
                            &overrides,
                        )?;
                        winner.universe_id = Some(summary.id);
                        winner.world_hash = Some(summary.world_hash);
                        summary.id
                    }
                };

                if let Some((Some(orig_branch), _)) = &orig_head {
                    let from_ref = winner
                        .branch
                        .clone()
                        .unwrap_or_else(|| winner_uid.to_string());
                    let label = Some(format!("solve merge {from_ref} into {orig_branch}"));
                    self.universe_merge(&from_ref, Some(orig_branch), label, true)?;
                    merged_into = Some(orig_branch.clone());
                } else {
                    self.universe_checkout(&winner_uid.to_string(), true)?;
                }
            } else if let Some((ref orig_branch, orig_node)) = orig_head {
                // Ensure HEAD stayed cleanly on original branch/node when not applying.
                self.multiverse_restore_head(orig_branch.clone(), orig_node)?;
            }
        } else if req.apply && refined[0].result.status == SolveStatus::Solved {
            for (name, &val) in &refined[0].result.values {
                if let Some(def) = param_defaults.get(name)
                    && let Some(typed) = f64_as_value(val, def)
                {
                    self.set_param(name, typed)?;
                    applied_params.push(name.clone());
                }
            }
        }

        let sharing = touch_multiverse.then(|| self.multiverse_sharing());
        let winning_branch = refined[0].branch.clone().or_else(|| {
            branch_contexts[refined[0].seed.branch_ctx_idx]
                .source_branch
                .clone()
        });
        let winning_universe = refined[0]
            .universe_id
            .or(branch_contexts[refined[0].seed.branch_ctx_idx].source_universe);

        let report_candidates: Vec<SolveCandidate> = refined
            .iter()
            .enumerate()
            .map(|(rank, cand)| {
                let ctx = &branch_contexts[cand.seed.branch_ctx_idx];
                SolveCandidate {
                    rank,
                    candidate_index: cand.seed.candidate_index,
                    source_branch: ctx.source_branch.clone(),
                    source_universe: ctx.source_universe,
                    branch: cand.branch.clone(),
                    universe_id: cand.universe_id,
                    world_hash: cand.world_hash,
                    status: cand.result.status,
                    max_violation: cand.result.max_violation,
                    objective: cand.objective,
                    iterations: cand.result.iterations,
                    oracle_evals: cand.oracle_evals,
                    start: cand.seed.start_free.clone(),
                    values: cand.result.values.clone(),
                    distinct_basin: cand.distinct_basin,
                }
            })
            .collect();

        let winner = refined.into_iter().next().expect("at least one candidate");
        let refined_count = report_candidates.len();

        Ok(SessionSolveResult {
            result: winner.result,
            objective: winner.objective,
            applied_params,
            used_adjoint: any_adjoint || winner.used_adjoint,
            oracle_evals: total_oracle_evals,
            multiverse: Some(MultiverseSolveReport {
                screened,
                refined: refined_count,
                distinct_solutions,
                winning_branch,
                winning_universe,
                merged_into,
                sharing,
                candidates: report_candidates,
            }),
        })
    }
}

struct SessionOutputOracle<'a> {
    session: &'a mut Session,
    context: Context,
    param_defaults: &'a BTreeMap<String, Value>,
    resolved_outputs: &'a BTreeMap<OutputRef, ResolvedOutput>,
    bptt: BpttConfig,
    used_adjoint: bool,
    eval_count: usize,
}

impl SessionOutputOracle<'_> {
    fn install_vars(&mut self, vars: &BTreeMap<String, f64>) -> Result<(), String> {
        for (name, &val) in vars {
            if let Some(def) = self.param_defaults.get(name)
                && let Some(typed) = f64_as_value(val, def)
            {
                self.session.apply_param_direct(name, typed)?;
            }
        }
        Ok(())
    }

    fn seed_for(res: &ResolvedOutput) -> GradSeed {
        GradSeed::from_spec(
            res.node.clone(),
            res.port.clone(),
            SeedSpec::Construct {
                at: Some([res.element_index.unwrap_or(0) as u32, 0, 0]),
                scalar_index: Some(res.scalar_index),
                scale: 1.0,
            },
        )
    }

    fn probe_value_only(&mut self, res: &ResolvedOutput) -> Result<f64, String> {
        let seed = Self::seed_for(res);
        let mut grads = self
            .session
            .grad_trajectory(&self.context, seed, &[], self.bptt)
            .map_err(|e| format!("failed to probe output `{}.{}`: {e}", res.node, res.port))?;
        let val = grads.value;
        self.session.release_gradients(&mut grads);
        val.ok_or_else(|| format!("missing scalar probe value for `{}.{}`", res.node, res.port))
    }
}

impl OutputOracle for SessionOutputOracle<'_> {
    fn eval(
        &mut self,
        vars: &BTreeMap<String, f64>,
        outputs: &[OutputRef],
        wrt_vars: &[String],
    ) -> Result<OracleSample, String> {
        self.eval_count += 1;
        self.install_vars(vars)?;

        // Collect differentiable scene `GraphParam` targets requested by the solver.
        let mut grad_targets: Vec<(String, GradTarget)> = Vec::new();
        for name in wrt_vars {
            if let Some(def) = self.param_defaults.get(name)
                && def
                    .scalars()
                    .iter()
                    .any(|s| matches!(s, Scalar::Float | Scalar::Double))
            {
                grad_targets.push((name.clone(), GradTarget::GraphParam(name.clone())));
            }
        }
        let targets: Vec<GradTarget> = grad_targets.iter().map(|(_, t)| t.clone()).collect();

        let mut sample = OracleSample::default();
        for oref in outputs {
            let res = self
                .resolved_outputs
                .get(oref)
                .ok_or_else(|| format!("unresolved output `{oref}`"))?;
            let seed = Self::seed_for(res);

            if targets.is_empty() {
                let val = self.probe_value_only(res)?;
                sample.values.insert(oref.clone(), val);
                sample.gradients.insert(oref.clone(), BTreeMap::new());
                continue;
            }

            // Primary path: exact reverse-mode AD (single-frame or multi-frame BPTT)!
            match self
                .session
                .grad_trajectory(&self.context, seed, &targets, self.bptt)
            {
                Ok(mut grads) => {
                    self.used_adjoint = true;
                    let val = grads.value.ok_or_else(|| {
                        format!("missing primal value for `{oref}` during adjoint evaluation")
                    })?;
                    let mut gmap = BTreeMap::new();
                    for (name, target) in &grad_targets {
                        if let Some(v) = grads.params.get(target)
                            && let Some(d) = value_as_f64(v)
                            && d.is_finite()
                        {
                            gmap.insert(name.clone(), d);
                        }
                    }
                    self.session.release_gradients(&mut grads);
                    sample.values.insert(oref.clone(), val);
                    sample.gradients.insert(oref.clone(), gmap);
                }
                Err(_) => {
                    // Fallback for Kernels with non-differentiable ops: central
                    // finite differences over state-safe primal probes!
                    let base = self.probe_value_only(res)?;
                    let mut gmap = BTreeMap::new();
                    let mut scratch = vars.clone();
                    for (name, _) in &grad_targets {
                        let cur = vars.get(name).copied().unwrap_or(0.0);
                        let eps = 1.0e-3_f64.max(cur.abs() * 1.0e-4);
                        scratch.insert(name.clone(), cur + eps);
                        self.install_vars(&scratch)?;
                        let hi = self.probe_value_only(res)?;
                        scratch.insert(name.clone(), cur - eps);
                        self.install_vars(&scratch)?;
                        let lo = self.probe_value_only(res)?;
                        scratch.insert(name.clone(), cur);
                        gmap.insert(name.clone(), (hi - lo) / (2.0 * eps));
                    }
                    self.install_vars(vars)?;
                    sample.values.insert(oref.clone(), base);
                    sample.gradients.insert(oref.clone(), gmap);
                }
            }
        }

        Ok(sample)
    }
}

fn eval_objective_with_oracle(
    oracle: &mut SessionOutputOracle<'_>,
    expr: &CExpr,
    vars: &BTreeMap<String, f64>,
) -> Result<f64, String> {
    let mut outs = BTreeSet::new();
    expr.collect_outputs(&mut outs);
    let sample = if outs.is_empty() {
        OracleSample::default()
    } else {
        let list: Vec<OutputRef> = outs.into_iter().collect();
        oracle.eval(vars, &list, &[])?
    };
    eval_expr(expr, vars, &sample.values)
}

fn scalar_params_map(
    param_defaults: &BTreeMap<String, Value>,
    overrides: &BTreeMap<String, Value>,
) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    for (name, def) in param_defaults {
        let cur = overrides.get(name).unwrap_or(def);
        if let Some(s) = value_as_f64(cur) {
            map.insert(name.clone(), s);
        }
    }
    map
}

fn typed_param_overrides(
    values: &BTreeMap<String, f64>,
    param_defaults: &BTreeMap<String, Value>,
) -> BTreeMap<String, Value> {
    let mut overrides = BTreeMap::new();
    for (name, &val) in values {
        if let Some(def) = param_defaults.get(name)
            && let Some(typed) = f64_as_value(val, def)
        {
            overrides.insert(name.clone(), typed);
        }
    }
    overrides
}

fn resolve_free_vars(
    constraints: &[Constraint],
    minimize: Option<&CExpr>,
    pins: &BTreeMap<String, f64>,
    explicit_free: Option<&[String]>,
) -> Vec<String> {
    if let Some(list) = explicit_free {
        let set: BTreeSet<String> = list
            .iter()
            .filter(|v| !pins.contains_key(*v))
            .cloned()
            .collect();
        return set.into_iter().collect();
    }
    let mut vars = BTreeSet::new();
    for c in constraints {
        c.lhs.collect_vars(&mut vars);
        c.rhs.collect_vars(&mut vars);
    }
    if let Some(expr) = minimize {
        expr.collect_vars(&mut vars);
    }
    vars.into_iter().filter(|v| !pins.contains_key(v)).collect()
}

fn build_search_boxes(
    free_vars: &[String],
    baseline: &BTreeMap<String, f64>,
    explicit_bounds: &BTreeMap<String, (f64, f64)>,
    inferred_bounds: &BTreeMap<String, (Option<f64>, Option<f64>)>,
) -> BTreeMap<String, (f64, f64)> {
    let mut boxes = BTreeMap::new();
    for v in free_vars {
        if let Some(&(lo, hi)) = explicit_bounds.get(v) {
            boxes.insert(v.clone(), (lo, hi));
            continue;
        }
        let x0 = baseline.get(v).copied().unwrap_or(0.0);
        let span = x0.abs().max(1.0) * 2.5;
        let (inf_lo, inf_hi) = inferred_bounds.get(v).copied().unwrap_or((None, None));
        let pair = match (inf_lo, inf_hi) {
            (Some(lo), Some(hi)) if lo <= hi => (lo, hi),
            (Some(lo), None) => (lo, lo + span * 2.0),
            (None, Some(hi)) => (hi - span * 2.0, hi),
            _ => (x0 - span, x0 + span),
        };
        boxes.insert(v.clone(), pair);
    }
    boxes
}

/// Deterministic Halton quasi-random low-discrepancy coordinate in `(0, 1)`.
fn halton(mut index: u64, base: u64) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn generate_candidates(
    branch_contexts: &[BranchContext],
    param_defaults: &BTreeMap<String, Value>,
    free_vars: &[String],
    search_boxes: &BTreeMap<String, (f64, f64)>,
    hard_bounds: &BTreeMap<String, (f64, f64)>,
    explicit_seeds: &[BTreeMap<String, f64>],
    universes_per_branch: usize,
    seed_offset: u64,
) -> Vec<CandidateSeed> {
    const PRIMES: [u64; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
    let target_per_branch = universes_per_branch
        .max(1)
        .max(explicit_seeds.len().saturating_add(1));
    let mut out = Vec::with_capacity(branch_contexts.len() * target_per_branch);
    let mut next_idx = 0usize;

    for (ctx_idx, ctx) in branch_contexts.iter().enumerate() {
        let base_initial = scalar_params_map(param_defaults, &ctx.base_params);
        let push_candidate = |out: &mut Vec<CandidateSeed>,
                              next_idx: &mut usize,
                              mut initial: BTreeMap<String, f64>| {
            for (v, &(lo, hi)) in hard_bounds {
                if let Some(val) = initial.get_mut(v) {
                    *val = val.clamp(lo, hi);
                }
            }
            let start_free: BTreeMap<String, f64> = free_vars
                .iter()
                .map(|v| (v.clone(), initial.get(v).copied().unwrap_or(0.0)))
                .collect();
            out.push(CandidateSeed {
                candidate_index: *next_idx,
                branch_ctx_idx: ctx_idx,
                initial,
                start_free,
                primal_violation: f64::INFINITY,
                primal_objective: None,
            });
            *next_idx += 1;
        };

        // Candidate 0: current live assignment (guarantees monotonicity).
        push_candidate(&mut out, &mut next_idx, base_initial.clone());

        // Explicit domain-hypothesis seeds.
        for s in explicit_seeds {
            let mut init = base_initial.clone();
            for (k, &v) in s {
                init.insert(k.clone(), v);
            }
            push_candidate(&mut out, &mut next_idx, init);
        }

        // Remaining candidates via deterministic Halton low-discrepancy sequence.
        let extra = target_per_branch.saturating_sub(1 + explicit_seeds.len());
        for k in 0..extra {
            let mut init = base_initial.clone();
            for (dim, v) in free_vars.iter().enumerate() {
                let (lo, hi) = search_boxes.get(v).copied().unwrap_or((-1.0, 1.0));
                let prime = PRIMES[dim % PRIMES.len()];
                let h_idx = seed_offset
                    .saturating_add(k as u64)
                    .saturating_add(1)
                    .saturating_add((dim / PRIMES.len()) as u64 * 17)
                    .saturating_add((ctx_idx as u64) * 31);
                let u = halton(h_idx, prime);
                init.insert(v.clone(), lo + u * (hi - lo));
            }
            push_candidate(&mut out, &mut next_idx, init);
        }
    }
    out
}

/// Selects `budget` Stage-2 survivors from Stage-1 screened candidates:
/// guarantees per-branch coverage + exploitation of lowest-violation valleys +
/// greedy farthest-point diversity across distinct basins / homotopy classes.
fn select_diverse_survivors(
    candidates: Vec<CandidateSeed>,
    budget: usize,
    branch_count: usize,
    free_vars: &[String],
    search_boxes: &BTreeMap<String, (f64, f64)>,
) -> Vec<CandidateSeed> {
    let n = candidates.len();
    if budget >= n {
        return candidates;
    }

    let cmp_primal = |a: &CandidateSeed, b: &CandidateSeed| {
        let va = if a.primal_violation.is_finite() {
            a.primal_violation
        } else {
            f64::INFINITY
        };
        let vb = if b.primal_violation.is_finite() {
            b.primal_violation
        } else {
            f64::INFINITY
        };
        va.total_cmp(&vb)
            .then_with(|| {
                let oa = a.primal_objective.unwrap_or(f64::INFINITY);
                let ob = b.primal_objective.unwrap_or(f64::INFINITY);
                oa.total_cmp(&ob)
            })
            .then_with(|| a.candidate_index.cmp(&b.candidate_index))
    };

    let mut ranked: Vec<usize> = (0..n).collect();
    ranked.sort_by(|&i, &j| cmp_primal(&candidates[i], &candidates[j]));

    let mut chosen: Vec<usize> = Vec::with_capacity(budget);
    let mut picked = vec![false; n];

    // 1. Guarantee best candidate from each source branch when racing branches.
    if branch_count > 1 {
        for b in 0..branch_count {
            if chosen.len() >= budget {
                break;
            }
            if let Some(&idx) = ranked.iter().find(|&&i| candidates[i].branch_ctx_idx == b)
                && !picked[idx]
            {
                picked[idx] = true;
                chosen.push(idx);
            }
        }
    }

    // 2. Exploit lowest-violation valleys for half of remaining slots.
    let remaining = budget.saturating_sub(chosen.len());
    let exploit_count = remaining.div_ceil(2);
    for &idx in &ranked {
        if chosen.len() >= budget || chosen.len() >= (budget - remaining + exploit_count) {
            break;
        }
        if !picked[idx] {
            picked[idx] = true;
            chosen.push(idx);
        }
    }

    // 3. Fill remaining slots via greedy max-min farthest-point diversity among
    //    the top 75% finite candidates so alternative homotopy basins survive.
    let pool_len = (n * 3).div_ceil(4).max(budget).min(n);
    let pool = &ranked[..pool_len];
    while chosen.len() < budget {
        let mut best_cand: Option<(usize, f64)> = None;
        for &idx in pool {
            if picked[idx] {
                continue;
            }
            let min_dist = chosen
                .iter()
                .map(|&c| {
                    normalized_distance(
                        &candidates[idx].start_free,
                        &candidates[c].start_free,
                        free_vars,
                        search_boxes,
                    )
                })
                .fold(f64::INFINITY, f64::min);
            match best_cand {
                None => best_cand = Some((idx, min_dist)),
                Some((_, best_d)) if min_dist > best_d + 1.0e-12 => {
                    best_cand = Some((idx, min_dist))
                }
                _ => {}
            }
        }
        if let Some((idx, _)) = best_cand {
            picked[idx] = true;
            chosen.push(idx);
        } else {
            break;
        }
    }

    // Fallback if anything remained unfilled.
    for &idx in &ranked {
        if chosen.len() >= budget {
            break;
        }
        if !picked[idx] {
            picked[idx] = true;
            chosen.push(idx);
        }
    }

    chosen.sort_unstable();
    let keep: BTreeSet<usize> = chosen.into_iter().collect();
    candidates
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| keep.contains(&i).then_some(c))
        .collect()
}

fn normalized_distance(
    a: &BTreeMap<String, f64>,
    b: &BTreeMap<String, f64>,
    free_vars: &[String],
    search_boxes: &BTreeMap<String, (f64, f64)>,
) -> f64 {
    if free_vars.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for v in free_vars {
        let (lo, hi) = search_boxes.get(v).copied().unwrap_or((0.0, 1.0));
        let scale = (hi - lo).abs().max(1.0e-6);
        let d = (a.get(v).copied().unwrap_or(0.0) - b.get(v).copied().unwrap_or(0.0)) / scale;
        sum_sq += d * d;
    }
    sum_sq.sqrt()
}

fn status_rank(s: SolveStatus) -> u8 {
    match s {
        SolveStatus::Solved => 0,
        SolveStatus::MaxIterations => 1,
        SolveStatus::Infeasible => 2,
    }
}

fn compare_refined(
    a: &RefinedCandidate,
    b: &RefinedCandidate,
    has_objective: bool,
    free_vars: &[String],
    baseline: &BTreeMap<String, f64>,
) -> std::cmp::Ordering {
    let sa = status_rank(a.result.status);
    let sb = status_rank(b.result.status);
    if sa != sb {
        return sa.cmp(&sb);
    }
    if a.result.status == SolveStatus::Solved && has_objective {
        let oa = a
            .objective
            .filter(|v| v.is_finite())
            .unwrap_or(f64::INFINITY);
        let ob = b
            .objective
            .filter(|v| v.is_finite())
            .unwrap_or(f64::INFINITY);
        let ord = oa.total_cmp(&ob);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    let va = if a.result.max_violation.is_finite() {
        a.result.max_violation
    } else {
        f64::INFINITY
    };
    let vb = if b.result.max_violation.is_finite() {
        b.result.max_violation
    } else {
        f64::INFINITY
    };
    if a.result.status != SolveStatus::Solved || !has_objective {
        let ord = va.total_cmp(&vb);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    let disp = |vals: &BTreeMap<String, f64>| -> f64 {
        free_vars
            .iter()
            .map(|v| {
                let d =
                    vals.get(v).copied().unwrap_or(0.0) - baseline.get(v).copied().unwrap_or(0.0);
                d * d
            })
            .sum::<f64>()
    };
    disp(&a.result.values)
        .total_cmp(&disp(&b.result.values))
        .then_with(|| a.seed.candidate_index.cmp(&b.seed.candidate_index))
}

fn mark_distinct_basins(
    refined: &mut [RefinedCandidate],
    branch_contexts: &[BranchContext],
    free_vars: &[String],
    search_boxes: &BTreeMap<String, (f64, f64)>,
) -> usize {
    let mut distinct_solved = 0usize;
    let mut seen: Vec<(Option<UniverseId>, SolveStatus, BTreeMap<String, f64>)> = Vec::new();
    for cand in refined.iter_mut() {
        let src_uid = branch_contexts[cand.seed.branch_ctx_idx].source_universe;
        let dup = seen.iter().any(|(uid, status, vals)| {
            *uid == src_uid
                && *status == cand.result.status
                && is_same_basin(vals, &cand.result.values, free_vars, search_boxes)
        });
        cand.distinct_basin = !dup;
        if cand.distinct_basin {
            if cand.result.status == SolveStatus::Solved {
                distinct_solved += 1;
            }
            seen.push((src_uid, cand.result.status, cand.result.values.clone()));
        }
    }
    distinct_solved
}

fn is_same_basin(
    a: &BTreeMap<String, f64>,
    b: &BTreeMap<String, f64>,
    free_vars: &[String],
    search_boxes: &BTreeMap<String, (f64, f64)>,
) -> bool {
    if free_vars.is_empty() {
        return true;
    }
    free_vars.iter().all(|v| {
        let (lo, hi) = search_boxes.get(v).copied().unwrap_or((0.0, 1.0));
        let scale = (hi - lo).abs().max(1.0);
        let diff = (a.get(v).copied().unwrap_or(0.0) - b.get(v).copied().unwrap_or(0.0)).abs();
        diff <= 1.5e-2 * scale
    })
}

fn sanitize_branch_tag(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(24)
        .collect();
    if out.is_empty() {
        out.push('b');
    }
    out
}

fn resolve_output_ref(
    session: &Session,
    graph: &Graph,
    oref: &OutputRef,
) -> Result<ResolvedOutput, String> {
    let Some((node_id, port_name)) = session.output_source(Some(&oref.output)) else {
        let known: Vec<&str> = graph.outputs.iter().map(|(n, _)| n.as_str()).collect();
        return Err(format!(
            "`{}` is not an output of this scene (known outputs: [{}])",
            oref.output,
            known.join(", ")
        ));
    };
    let node = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| format!("node `{node_id}` for output `{}` not found", oref.output))?;
    let version = session.runtime.kernel(&node.kernel).ok_or_else(|| {
        format!(
            "kernel `{}` for node `{node_id}` is not published",
            node.kernel
        )
    })?;
    let port = version
        .manifest()
        .outputs
        .iter()
        .find(|p| p.name == port_name)
        .ok_or_else(|| format!("port `{port_name}` not found on `{node_id}`"))?;
    let structs = version
        .module()
        .map(|m| m.structs.as_slice())
        .unwrap_or(&[]);
    let names =
        entelechy_ir::number_names(port.ty.element, structs).unwrap_or_else(|| vec![String::new()]);

    let scalar_index = match &oref.field {
        None => 0,
        Some(field) => {
            if let Some(idx) = names.iter().position(|n| n == field) {
                idx
            } else {
                // Support `.r/.g/.b/.a` aliases on Vec3/Vec4 just like `op: "grad"`.
                let is_vec4 = names.len() == 4
                    && names[0] == "x"
                    && names[1] == "y"
                    && names[2] == "z"
                    && names[3] == "w";
                let is_vec3 =
                    names.len() == 3 && names[0] == "x" && names[1] == "y" && names[2] == "z";
                let alias = if is_vec4 || is_vec3 {
                    match field.as_str() {
                        "r" => Some(0),
                        "g" => Some(1),
                        "b" => Some(2),
                        "a" if is_vec4 => Some(3),
                        _ => None,
                    }
                } else {
                    None
                };
                alias.ok_or_else(|| {
                    format!(
                        "output `{}` has no field `{field}` (available fields: [{}])",
                        oref.output,
                        names.join(", ")
                    )
                })?
            }
        }
    };

    Ok(ResolvedOutput {
        node: node_id,
        port: port_name,
        scalar_index,
        element_index: oref.index,
    })
}

fn value_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Float(x) => Some(f64::from(*x)),
        Value::Double(x) => Some(*x),
        Value::Int(x) => Some(f64::from(*x)),
        Value::Long(x) => Some(*x as f64),
        _ => None,
    }
}

fn f64_as_value(x: f64, template: &Value) -> Option<Value> {
    match template {
        Value::Float(_) => Some(Value::Float(x as f32)),
        Value::Double(_) => Some(Value::Double(x)),
        Value::Int(_) => Some(Value::Int(x.round() as i32)),
        Value::Long(_) => Some(Value::Long(x.round() as i64)),
        _ => None,
    }
}
