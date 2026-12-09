//! Bidirectional constraint solving & automatic causal DAG synthesis on a
//! live [`Session`], coupling L6 [`entelechy_graph::constraint`] with Peak 1
//! reverse-mode GPU automatic differentiation ([`Session::grad`]).

use std::collections::BTreeMap;

use entelechy_abi::{Context, Scalar, Value};
use entelechy_graph::adjoint::{BpttConfig, GradSeed, GradTarget, SeedSpec};
use entelechy_graph::constraint::{
    OracleSample, OutputOracle, OutputRef, SolveRequest, SolveResult, SolveStatus,
    parse_constraint, solve_system,
};
use entelechy_graph::{Graph, NodeId};

use super::Session;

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
    /// Whether to atomically apply solved scene parameters back onto the live
    /// session when converged.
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
            apply: false,
            max_iters: 120,
            tolerance: 1.0e-5,
            bptt: BpttConfig::default(),
        }
    }
}

/// Outcome of [`Session::solve_constraints`].
#[derive(Clone, Debug)]
pub struct SessionSolveResult {
    /// Underlying L6 constraint solver result (status, values, synthesized
    /// causal execution DAG, per-constraint residuals).
    pub result: SolveResult,
    /// Scene graph parameter names that were atomically updated when `apply` was
    /// `true` and solving succeeded.
    pub applied_params: Vec<String>,
    /// Whether Peak 1 reverse-mode AD (`Session::grad`) supplied exact output
    /// Jacobians during the solve.
    pub used_adjoint: bool,
    /// Number of live scene oracle evaluations executed.
    pub oracle_evals: usize,
}

#[derive(Clone, Debug)]
struct ResolvedOutput {
    node: NodeId,
    port: String,
    scalar_index: usize,
    element_index: Option<usize>,
}

impl Session {
    /// Synthesizes a directed causal DAG from declarative bidirectional
    /// constraints and solves all free variables, using Peak 1 reverse-mode
    /// [`Session::grad`] for live `output(...)` probes without mutating
    /// committed `<~` state.
    pub fn solve_constraints(
        &mut self,
        context: &Context,
        req: &SessionSolveRequest,
    ) -> Result<SessionSolveResult, String> {
        if req.constraints.is_empty() {
            return Err("`solve` requires at least one constraint".into());
        }
        let mut parsed = Vec::with_capacity(req.constraints.len());
        for src in &req.constraints {
            parsed.push(parse_constraint(src)?);
        }

        // Snapshot current graph parameters so trial evaluations never corrupt
        // the session on error or when `apply == false`.
        let original_params = self.params().clone();
        let graph = self.backing.shared_graph().cloned();
        let param_defaults: BTreeMap<String, Value> = graph
            .as_ref()
            .map(|g| {
                g.params
                    .iter()
                    .map(|p| (p.name.clone(), p.default.clone()))
                    .collect()
            })
            .unwrap_or_default();

        // Populate starting values for all scalar scene parameters from live
        // overrides overlaid on declared defaults.
        let mut initial: BTreeMap<String, f64> = BTreeMap::new();
        for (name, def) in &param_defaults {
            let current = original_params.get(name).unwrap_or(def);
            if let Some(s) = value_as_f64(current) {
                initial.insert(name.clone(), s);
            }
        }

        // Validate that any `output(...)` references resolve against the active scene.
        let mut resolved_outputs: BTreeMap<OutputRef, ResolvedOutput> = BTreeMap::new();
        for c in &parsed {
            for oref in c.outputs() {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    resolved_outputs.entry(oref)
                {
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
        }

        let solve_req = SolveRequest {
            constraints: parsed,
            pins: req.pins.clone(),
            initial,
            free: req.free.clone(),
            max_iters: req.max_iters,
            tolerance: req.tolerance,
        };

        let mut oracle = SessionOutputOracle {
            session: self,
            context: *context,
            param_defaults: &param_defaults,
            resolved_outputs: &resolved_outputs,
            bptt: req.bptt,
            used_adjoint: false,
            eval_count: 0,
        };
        let solve_outcome = solve_system(&solve_req, &mut oracle);
        let used_adjoint = oracle.used_adjoint;
        let oracle_evals = oracle.eval_count;

        // Always restore original parameter overrides first so history and
        // rollback invariants stay spotless.
        self.replace_params_direct(&original_params)?;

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
            applied_params,
            used_adjoint,
            oracle_evals,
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
