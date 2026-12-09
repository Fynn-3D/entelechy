//! Bidirectional Constraint Solver & Automatic Causal DAG Synthesizer (L6).
//!
//! Instead of forcing authors or agents to hard-wire one-way causality, a scene
//! or caller declares **bidirectional equations and inequalities** over scene
//! parameters and live outputs:
//! - `"r1 * w1 + r2 * w2 == 0"`
//! - `"leg_fl == floor_y"`
//! - `"seat_y - leg_len == leg_fl"`
//! - `"seat_y >= 0.45"`
//! - `"output(energy) == 42.0"`
//!
//! Given whichever variables are pinned (`pins`), [`solve_system`] runs:
//! 1. **Dulmage–Mendelsohn Causal Decomposition** (Kuhn augmenting-path
//!    maximum bipartite matching + Tarjan strongly connected components) to
//!    automatically derive a directed **causal execution DAG** whose direction
//!    reverses cleanly when different variables are pinned.
//! 2. **Exact Symbolic & Linear Block Solvers**: 1-variable affine stages solve
//!    in a single closed-form step; coupled affine SCCs solve via Gaussian
//!    elimination with partial pivoting; 1-variable nonlinear stages use damped
//!    Newton with exact symbolic derivatives.
//! 3. **Augmented-Lagrangian + Levenberg–Marquardt Coupled Solver**: solves
//!    nonlinear blocks, inequality constraints (`<=`, `>=`), under-determined
//!    minimum-displacement systems, and hybrid constraints referencing live
//!    scene/GPU outputs (`output(...)`) via the pluggable [`OutputOracle`]
//!    (which `entelechy-session` wires directly to reverse-mode GPU AD).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Relational operator of a declarative constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintOp {
    /// Exact equality (`lhs == rhs`).
    Eq,
    /// Upper bound (`lhs <= rhs`).
    Le,
    /// Lower bound (`lhs >= rhs`).
    Ge,
}

impl ConstraintOp {
    /// Source spelling of the relation operator.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Le => "<=",
            Self::Ge => ">=",
        }
    }
}

/// Reference to a scalar produced by a live scene output:
/// `output(name)`, `output(name.field)`, `output(name@index)`, or
/// `output(name.field@index)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputRef {
    /// Scene output name.
    pub output: String,
    /// Optional struct/vector scalar field path (e.g. `"x"`, `"r"`, `"pos.y"`).
    pub field: Option<String>,
    /// Optional element index (defaults to `0`, or scalar for `One`).
    pub index: Option<usize>,
}

impl fmt::Display for OutputRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "output({}", self.output)?;
        if let Some(field) = &self.field {
            write!(f, ".{field}")?;
        }
        if let Some(idx) = self.index {
            write!(f, "@{idx}")?;
        }
        write!(f, ")")
    }
}

/// Binary arithmetic operator inside a constraint expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Exponentiation (`^`).
    Pow,
}

/// Pure scalar math function supported inside constraint expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathFn {
    /// Sine (`sin(x)`).
    Sin,
    /// Cosine (`cos(x)`).
    Cos,
    /// Tangent (`tan(x)`).
    Tan,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Absolute value (`abs(x)`).
    Abs,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Natural logarithm (`log(x)`).
    Log,
    /// Minimum (`min(a, b)`).
    Min,
    /// Maximum (`max(a, b)`).
    Max,
    /// Clamp (`clamp(x, lo, hi)`).
    Clamp,
}

/// Scalar expression tree inside a bidirectional constraint.
#[derive(Clone, Debug, PartialEq)]
pub enum CExpr {
    /// Constant real number.
    Num(f64),
    /// Named variable (scene parameter or auxiliary unknown).
    Var(String),
    /// Live scene/GPU output probe (`output(...)`).
    Output(OutputRef),
    /// Unary negation (`-x`).
    Neg(Box<CExpr>),
    /// Binary arithmetic (`+`, `-`, `*`, `/`, `^`).
    Bin(BinOp, Box<CExpr>, Box<CExpr>),
    /// Pure math call (`sin`, `cos`, `sqrt`, ...).
    Call(MathFn, Vec<CExpr>),
}

impl CExpr {
    /// Collects every variable name referenced by this expression.
    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Num(_) | Self::Output(_) => {}
            Self::Var(name) => {
                out.insert(name.clone());
            }
            Self::Neg(a) => a.collect_vars(out),
            Self::Bin(_, a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
            Self::Call(_, args) => {
                for arg in args {
                    arg.collect_vars(out);
                }
            }
        }
    }

    /// Collects every live output probe referenced by this expression.
    pub fn collect_outputs(&self, out: &mut BTreeSet<OutputRef>) {
        match self {
            Self::Num(_) | Self::Var(_) => {}
            Self::Output(r) => {
                out.insert(r.clone());
            }
            Self::Neg(a) => a.collect_outputs(out),
            Self::Bin(_, a, b) => {
                a.collect_outputs(out);
                b.collect_outputs(out);
            }
            Self::Call(_, args) => {
                for arg in args {
                    arg.collect_outputs(out);
                }
            }
        }
    }

    /// Whether this expression references any live scene output.
    pub fn has_outputs(&self) -> bool {
        match self {
            Self::Output(_) => true,
            Self::Num(_) | Self::Var(_) => false,
            Self::Neg(a) => a.has_outputs(),
            Self::Bin(_, a, b) => a.has_outputs() || b.has_outputs(),
            Self::Call(_, args) => args.iter().any(Self::has_outputs),
        }
    }

    /// Whether this expression is strictly affine (degree <= 1) with respect to
    /// `active_vars` (treating every other variable as a fixed constant).
    pub fn is_affine_in(&self, active_vars: &BTreeSet<String>) -> bool {
        self.affine_degree(active_vars).is_some_and(|d| d <= 1)
    }

    fn affine_degree(&self, active_vars: &BTreeSet<String>) -> Option<u8> {
        match self {
            Self::Num(_) => Some(0),
            Self::Var(v) => Some(u8::from(active_vars.contains(v))),
            Self::Output(_) => None,
            Self::Neg(a) => a.affine_degree(active_vars),
            Self::Bin(BinOp::Add | BinOp::Sub, a, b) => Some(
                a.affine_degree(active_vars)?
                    .max(b.affine_degree(active_vars)?),
            ),
            Self::Bin(BinOp::Mul, a, b) => {
                let da = a.affine_degree(active_vars)?;
                let db = b.affine_degree(active_vars)?;
                let sum = da + db;
                (sum <= 1).then_some(sum)
            }
            Self::Bin(BinOp::Div, a, b) => {
                let da = a.affine_degree(active_vars)?;
                let db = b.affine_degree(active_vars)?;
                (db == 0).then_some(da)
            }
            Self::Bin(BinOp::Pow, a, b) => {
                let da = a.affine_degree(active_vars)?;
                let db = b.affine_degree(active_vars)?;
                if da == 0 && db == 0 { Some(0) } else { None }
            }
            Self::Call(_, args) => {
                let mut all_const = true;
                for arg in args {
                    if arg.affine_degree(active_vars)? != 0 {
                        all_const = false;
                    }
                }
                all_const.then_some(0)
            }
        }
    }
}

/// Parsed declarative constraint (`lhs == rhs`, `lhs <= rhs`, or `lhs >= rhs`).
#[derive(Clone, Debug, PartialEq)]
pub struct Constraint {
    /// Original constraint source text.
    pub source: String,
    /// Relation (`==`, `<=`, `>=`).
    pub op: ConstraintOp,
    /// Left-hand expression.
    pub lhs: CExpr,
    /// Right-hand expression.
    pub rhs: CExpr,
}

impl Constraint {
    /// Returns every variable name appearing in `lhs` or `rhs`.
    pub fn vars(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.lhs.collect_vars(&mut out);
        self.rhs.collect_vars(&mut out);
        out
    }

    /// Returns every `output(...)` reference appearing in `lhs` or `rhs`.
    pub fn outputs(&self) -> BTreeSet<OutputRef> {
        let mut out = BTreeSet::new();
        self.lhs.collect_outputs(&mut out);
        self.rhs.collect_outputs(&mut out);
        out
    }

    /// Whether this constraint references any live `output(...)`.
    pub fn has_outputs(&self) -> bool {
        self.lhs.has_outputs() || self.rhs.has_outputs()
    }

    /// Normalized residual expression:
    /// - `lhs == rhs` -> `lhs - rhs` (target `== 0`)
    /// - `lhs <= rhs` -> `lhs - rhs` (target `<= 0`)
    /// - `lhs >= rhs` -> `rhs - lhs` (target `<= 0`)
    pub fn residual_expr(&self) -> CExpr {
        match self.op {
            ConstraintOp::Eq | ConstraintOp::Le => CExpr::Bin(
                BinOp::Sub,
                Box::new(self.lhs.clone()),
                Box::new(self.rhs.clone()),
            ),
            ConstraintOp::Ge => CExpr::Bin(
                BinOp::Sub,
                Box::new(self.rhs.clone()),
                Box::new(self.lhs.clone()),
            ),
        }
    }
}

/// Evaluation of live `output(...)` probes at one candidate variable assignment,
/// paired with exact (or fallback) partial derivatives `∂output / ∂var`.
#[derive(Clone, Debug, Default)]
pub struct OracleSample {
    /// Concrete scalar value of each requested [`OutputRef`].
    pub values: BTreeMap<OutputRef, f64>,
    /// Partial derivative `∂output / ∂var` for each requested [`OutputRef`].
    pub gradients: BTreeMap<OutputRef, BTreeMap<String, f64>>,
}

/// Pluggable oracle supplied by the host layer (`entelechy-session`) to evaluate
/// live `output(...)` expressions and their gradients (e.g. via reverse-mode AD).
pub trait OutputOracle {
    /// Evaluates every requested `outputs` probe at `vars` and returns their
    /// values together with `∂output / ∂v` for each `v` in `wrt_vars`.
    fn eval(
        &mut self,
        vars: &BTreeMap<String, f64>,
        outputs: &[OutputRef],
        wrt_vars: &[String],
    ) -> Result<OracleSample, String>;
}

/// No-op oracle for purely symbolic constraint systems with no `output(...)`.
#[derive(Default)]
pub struct SymbolicOnlyOracle;

impl OutputOracle for SymbolicOnlyOracle {
    fn eval(
        &mut self,
        _vars: &BTreeMap<String, f64>,
        outputs: &[OutputRef],
        _wrt_vars: &[String],
    ) -> Result<OracleSample, String> {
        if let Some(first) = outputs.first() {
            Err(format!(
                "constraint references live `{first}`, which requires a live scene oracle"
            ))
        } else {
            Ok(OracleSample::default())
        }
    }
}

/// Configuration for [`solve_system`].
#[derive(Clone, Debug)]
pub struct SolveRequest {
    /// Parsed declarative constraints (`==`, `<=`, `>=`).
    pub constraints: Vec<Constraint>,
    /// Pinned variable values held fixed during synthesis and solving.
    pub pins: BTreeMap<String, f64>,
    /// Starting values for unpinned variables (used as initial guess and
    /// minimum-displacement reference for under-constrained systems).
    pub initial: BTreeMap<String, f64>,
    /// Optional explicit allow-list of free variables. When `None`, every
    /// variable appearing in `constraints` that is not in `pins` is free.
    pub free: Option<Vec<String>>,
    /// Optional box bounds `(min, max)` on free variables enforced via
    /// projected steps during nonlinear solving and checked at final audit.
    pub bounds: BTreeMap<String, (f64, f64)>,
    /// Maximum nonlinear solver iterations per coupled block.
    pub max_iters: usize,
    /// Maximum acceptable constraint violation (`|r|` for `==`, `max(0, r)` for
    /// `<=`/`>=`).
    pub tolerance: f64,
}

impl Default for SolveRequest {
    fn default() -> Self {
        Self {
            constraints: Vec::new(),
            pins: BTreeMap::new(),
            initial: BTreeMap::new(),
            free: None,
            bounds: BTreeMap::new(),
            max_iters: 120,
            tolerance: 1.0e-5,
        }
    }
}

/// Kind of synthesized causal execution stage in the derived DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    /// 1 affine equation solved directly for 1 variable in exact closed form.
    ClosedForm,
    /// 1 nonlinear equation solved for 1 variable via damped Newton.
    Newton1D,
    /// Coupled linear SCC (`k >= 2`) solved via Gaussian elimination.
    LinearScc,
    /// Coupled nonlinear SCC (`k >= 2`) solved via Levenberg–Marquardt.
    NonlinearScc,
    /// Coupled system with inequalities, under/over-determined equations, or
    /// live `output(...)` probes solved via Augmented-Lagrangian LM.
    CoupledSystem,
}

impl StageKind {
    /// Stable lowercase identifier for protocol & diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ClosedForm => "closed_form",
            Self::Newton1D => "newton_1d",
            Self::LinearScc => "linear_scc",
            Self::NonlinearScc => "nonlinear_scc",
            Self::CoupledSystem => "coupled_system",
        }
    }
}

/// One topologically ordered stage of the synthesized causal execution DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalStage {
    /// Solver strategy synthesized for this stage.
    pub kind: StageKind,
    /// Indices into [`SolveRequest::constraints`] owned by this stage.
    pub equations: Vec<usize>,
    /// Variables whose values are computed by this stage.
    pub solved_vars: Vec<String>,
    /// Upstream/pinned variables read by this stage.
    pub depends_on: Vec<String>,
}

/// Convergence status of [`solve_system`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    /// Every constraint was satisfied within `tolerance`.
    Solved,
    /// Constraints appear contradictory or locally infeasible from the initial guess.
    Infeasible,
    /// Reached `max_iters` before achieving `tolerance`.
    MaxIterations,
}

impl SolveStatus {
    /// Stable lowercase identifier for protocol & diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::Infeasible => "infeasible",
            Self::MaxIterations => "max_iterations",
        }
    }
}

/// Residual audit for one constraint at the solved assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintResidual {
    /// Original constraint source text.
    pub constraint: String,
    /// Signed normalized residual (`lhs - rhs` for `==`/`<=`, `rhs - lhs` for `>=`).
    pub residual: f64,
    /// Non-negative violation (`|residual|` for `==`, `max(0, residual)` for `<=`/`>=`).
    pub violation: f64,
    /// Whether `violation <= tolerance`.
    pub satisfied: bool,
}

/// Full outcome of bidirectional causal synthesis and solving.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveResult {
    /// Convergence verdict.
    pub status: SolveStatus,
    /// Final variable map (includes both pinned and solved variables).
    pub values: BTreeMap<String, f64>,
    /// Synthesized directed causal execution DAG (in topological order).
    pub causal_plan: Vec<CausalStage>,
    /// Maximum constraint violation across all constraints.
    pub max_violation: f64,
    /// Total solver iterations executed across all stages.
    pub iterations: usize,
    /// Per-constraint residual audit.
    pub per_constraint: Vec<ConstraintResidual>,
}

/// Parses a standalone scalar expression (such as a `minimize` objective)
/// using the same syntax as constraint sides (`+ - * / ^`, math functions,
/// variables, and `output(name[.field][@idx])`).
pub fn parse_expr(source: &str) -> Result<CExpr, String> {
    let toks = tokenize(source)?;
    let mut parser = Parser { toks, pos: 0 };
    let expr = parser.parse_expr()?;
    if let Some(extra) = parser.peek() {
        return Err(format!(
            "unexpected trailing token `{extra:?}` in expression `{source}`"
        ));
    }
    Ok(expr)
}

/// Evaluates a parsed [`CExpr`] at concrete variable values and live output
/// samples without computing gradients.
pub fn eval_expr(
    expr: &CExpr,
    vars: &BTreeMap<String, f64>,
    outputs: &BTreeMap<OutputRef, f64>,
) -> Result<f64, String> {
    let empty_g = BTreeMap::new();
    let (v, _) = eval_with_grad(expr, vars, outputs, &empty_g)?;
    Ok(v)
}

/// Evaluates the maximum constraint + box-bound violation at a candidate point
/// using primal output samples alone (used for fast Stage-1 multiverse screening).
pub fn evaluate_max_violation(
    constraints: &[Constraint],
    vars: &BTreeMap<String, f64>,
    outputs: &BTreeMap<OutputRef, f64>,
    bounds: &BTreeMap<String, (f64, f64)>,
) -> Result<f64, String> {
    let empty_g = BTreeMap::new();
    let mut max_v = 0.0_f64;
    for c in constraints {
        let (r, _) = eval_with_grad(&c.residual_expr(), vars, outputs, &empty_g)?;
        let viol = match c.op {
            ConstraintOp::Eq => r.abs(),
            ConstraintOp::Le | ConstraintOp::Ge => r.max(0.0),
        };
        if !viol.is_finite() {
            return Ok(f64::INFINITY);
        }
        max_v = max_v.max(viol);
    }
    for (v, &(lo, hi)) in bounds {
        if let Some(&val) = vars.get(v) {
            if !val.is_finite() {
                return Ok(f64::INFINITY);
            }
            if val < lo {
                max_v = max_v.max(lo - val);
            }
            if val > hi {
                max_v = max_v.max(val - hi);
            }
        }
    }
    Ok(max_v)
}

/// Extracts simple constant box bounds (`var >= c`, `var <= c`, `c <= var`,
/// `c >= var`) declared directly in `constraints` so multi-start exploration
/// can infer search boxes automatically.
pub fn extract_simple_bounds(
    constraints: &[Constraint],
) -> BTreeMap<String, (Option<f64>, Option<f64>)> {
    fn const_val(expr: &CExpr) -> Option<f64> {
        match expr {
            CExpr::Num(n) if n.is_finite() => Some(*n),
            CExpr::Neg(inner) => const_val(inner).map(|n| -n),
            _ => None,
        }
    }
    let mut out: BTreeMap<String, (Option<f64>, Option<f64>)> = BTreeMap::new();
    for c in constraints {
        let update = |out: &mut BTreeMap<String, (Option<f64>, Option<f64>)>,
                      var: &str,
                      is_lower: bool,
                      val: f64| {
            let entry = out.entry(var.to_owned()).or_insert((None, None));
            if is_lower {
                entry.0 = Some(entry.0.map_or(val, |prev| prev.max(val)));
            } else {
                entry.1 = Some(entry.1.map_or(val, |prev| prev.min(val)));
            }
        };
        match (&c.lhs, c.op, &c.rhs) {
            (CExpr::Var(v), ConstraintOp::Ge, rhs) => {
                if let Some(n) = const_val(rhs) {
                    update(&mut out, v, true, n);
                }
            }
            (CExpr::Var(v), ConstraintOp::Le, rhs) => {
                if let Some(n) = const_val(rhs) {
                    update(&mut out, v, false, n);
                }
            }
            (lhs, ConstraintOp::Le, CExpr::Var(v)) => {
                if let Some(n) = const_val(lhs) {
                    update(&mut out, v, true, n);
                }
            }
            (lhs, ConstraintOp::Ge, CExpr::Var(v)) => {
                if let Some(n) = const_val(lhs) {
                    update(&mut out, v, false, n);
                }
            }
            _ => {}
        }
    }
    out
}

/// Parses a declarative bidirectional constraint (`lhs == rhs`, `lhs <= rhs`,
/// or `lhs >= rhs`).
pub fn parse_constraint(source: &str) -> Result<Constraint, String> {
    let toks = tokenize(source)?;
    let mut parser = Parser { toks, pos: 0 };
    let lhs = parser.parse_expr()?;
    let op = match parser.next() {
        Some(Tok::EqEq) => ConstraintOp::Eq,
        Some(Tok::Le) => ConstraintOp::Le,
        Some(Tok::Ge) => ConstraintOp::Ge,
        other => {
            return Err(format!(
                "expected `==`, `<=`, or `>=` in constraint `{source}`, got {other:?}"
            ));
        }
    };
    let rhs = parser.parse_expr()?;
    if let Some(extra) = parser.peek() {
        return Err(format!(
            "unexpected trailing token `{extra:?}` in constraint `{source}`"
        ));
    }
    Ok(Constraint {
        source: source.trim().to_owned(),
        op,
        lhs,
        rhs,
    })
}

/// Synthesizes a directed causal DAG from bidirectional constraints + pins and
/// solves all free variables using exact closed-form/Gaussian stages coupled
/// with Augmented-Lagrangian Levenberg–Marquardt (and `oracle` for live scene
/// outputs).
pub fn solve_system(
    request: &SolveRequest,
    oracle: &mut impl OutputOracle,
) -> Result<SolveResult, String> {
    // 1. Gather all referenced variables and initialize the working assignment.
    let mut all_vars: BTreeSet<String> = BTreeSet::new();
    for c in &request.constraints {
        c.lhs.collect_vars(&mut all_vars);
        c.rhs.collect_vars(&mut all_vars);
    }
    for v in request.pins.keys() {
        all_vars.insert(v.clone());
    }
    if let Some(free_list) = &request.free {
        for v in free_list {
            all_vars.insert(v.clone());
        }
    }

    for (v, &(lo, hi)) in &request.bounds {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(format!("invalid bounds for `{v}`: [{lo}, {hi}]"));
        }
    }

    let mut values: BTreeMap<String, f64> = BTreeMap::new();
    for v in &all_vars {
        let mut start = request
            .pins
            .get(v)
            .copied()
            .or_else(|| request.initial.get(v).copied())
            .unwrap_or(0.0);
        if !request.pins.contains_key(v)
            && let Some(&(lo, hi)) = request.bounds.get(v)
        {
            start = start.clamp(lo, hi);
        }
        values.insert(v.clone(), start);
    }
    let initial_snapshot = values.clone();

    // Determine the set of free variables.
    let mut free_set: BTreeSet<String> = match &request.free {
        Some(list) => list
            .iter()
            .filter(|v| !request.pins.contains_key(*v))
            .cloned()
            .collect(),
        None => all_vars
            .iter()
            .filter(|v| !request.pins.contains_key(*v))
            .cloned()
            .collect(),
    };

    // Known variables start as every non-free variable (pins + fixed initial params).
    let mut known_vars: BTreeSet<String> = all_vars
        .iter()
        .filter(|v| !free_set.contains(*v))
        .cloned()
        .collect();

    // Precompute residual expressions and variable sets per constraint.
    let residuals: Vec<CExpr> = request
        .constraints
        .iter()
        .map(Constraint::residual_expr)
        .collect();
    let c_vars: Vec<BTreeSet<String>> = request.constraints.iter().map(Constraint::vars).collect();

    // 2. Dulmage–Mendelsohn causal decomposition on pure-symbolic equalities.
    //    Any pure-symbolic equality SCC whose external inputs are ALREADY in
    //    `known_vars` (and whose variables are not forced into a coupled
    //    inequality / output-driven system? Wait: if an equality SCC uniquely
    //    determines its variables purely from `known_vars`, those variables are
    //    mathematically fixed regardless of downstream constraints!).
    let mut solved_eqs: BTreeSet<usize> = BTreeSet::new();
    let mut causal_plan: Vec<CausalStage> = Vec::new();
    let mut total_iters: usize = 0;

    // Collect pure-symbolic equalities eligible for bipartite causal matching.
    let pure_eq_indices: Vec<usize> = request
        .constraints
        .iter()
        .enumerate()
        .filter(|(_, c)| c.op == ConstraintOp::Eq && !c.has_outputs())
        .map(|(i, _)| i)
        .collect();

    // Build bipartite matching between `pure_eq_indices` and `free_set`.
    let free_vec: Vec<String> = free_set.iter().cloned().collect();
    let var_to_idx: BTreeMap<String, usize> = free_vec
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(pure_eq_indices.len());
    for &eq_idx in &pure_eq_indices {
        let mut row = Vec::new();
        for v in &c_vars[eq_idx] {
            if let Some(&vi) = var_to_idx.get(v) {
                row.push(vi);
            }
        }
        adj.push(row);
    }

    let (match_var_to_eq_pos, _match_eq_pos_to_var) = max_bipartite_matching(&adj, free_vec.len());

    // Build dependency digraph among matched variables:
    // If variable `u` appears in the equation matched to variable `v`, `v` depends on `u`.
    // Note: if an unmatched free variable `w` appears in `eq(v)`, then `v` depends on `w`
    // (which is NOT uniquely determined by pins alone, so `v`'s SCC cannot run purely upstream!).
    let n_vars = free_vec.len();
    let mut matched_vars: Vec<bool> = vec![false; n_vars];
    let mut depends_on_unmatched: Vec<bool> = vec![false; n_vars];
    let mut dep_edges: Vec<Vec<usize>> = vec![Vec::new(); n_vars];

    for vi in 0..n_vars {
        if let Some(eq_pos) = match_var_to_eq_pos[vi] {
            matched_vars[vi] = true;
            for &uj in &adj[eq_pos] {
                if uj != vi {
                    if match_var_to_eq_pos[uj].is_some() {
                        dep_edges[vi].push(uj);
                    } else {
                        depends_on_unmatched[vi] = true;
                    }
                }
            }
        }
    }

    // Check which variables are also constrained by an unmatched equality (over-determined
    // symbolic sub-block) — if an extra equality constrains variables already matched, we
    // solve upstream acyclic/determined SCCs first ONLY if no unmatched equality touches them
    // before checking them, wait: even if an extra equality touches them, solving a uniquely
    // determined SCC first and letting the audit check the redundant equality is exact when
    // feasible, AND detects contradiction cleanly!
    // What about inequalities or output constraints? If a variable is UNIQUELY determined by
    // pure equalities from pinned variables alone (zero degrees of freedom!), its value is
    // uniquely fixed by those equalities! Wait: what if `leg_fl == floor_y` and `floor_y` is
    // pinned -> `leg_fl` is uniquely fixed; what if `k1 + k2 == 10.0` AND `output(energy) == 42.0`
    // where NEITHER `k1` nor `k2` is pinned? Here `k1` matches `k1 + k2 == 10.0`, while `k2`
    // is UNMATCHED -> `depends_on_unmatched[k1] == true` -> so BOTH `k1` and `k2` go to the
    // coupled solver where `output(energy) == 42.0` + `k1 + k2 == 10.0` solve jointly!
    // That Dulmage-Mendelsohn invariant (`!depends_on_unmatched` transitively) is MATHEMATICALLY
    // EXACT!! Let's double check that!
    // Suppose we have `k1 + k2 == 10`, `k1` matched to eq0, `k2` unmatched.
    // `eq0` touches `k2` (unmatched) -> `depends_on_unmatched[k1] = true` -> `k1` stays coupled!
    // Suppose we ALSO have `r1 * w1 + r2 * w2 == 0` with `w1` pinned -> `w2` matched to eq1,
    // touches NO unmatched var -> `w2` solves upfront in exact `ClosedForm`!

    // Tarjan SCC on `dep_edges` (where `vi -> uj` means `vi` depends on `uj`).
    // Tarjan emits SCCs in reverse topological order of `dep_edges` — i.e. dependencies FIRST!
    let sccs = tarjan_sccs(n_vars, &dep_edges);

    // Propagate `depends_on_unmatched` transitively across SCCs (in dependency-first order).
    let mut var_in_coupled = vec![false; n_vars];
    for scc in &sccs {
        let tainted = scc.iter().any(|&v| {
            !matched_vars[v]
                || depends_on_unmatched[v]
                || dep_edges[v].iter().any(|&u| var_in_coupled[u])
        });
        if tainted {
            for &v in scc {
                var_in_coupled[v] = true;
            }
            continue;
        }

        // This SCC is self-contained and uniquely determined by `known_vars`!
        let mut stage_eqs: Vec<usize> = scc
            .iter()
            .map(|&v| pure_eq_indices[match_var_to_eq_pos[v].unwrap()])
            .collect();
        stage_eqs.sort_unstable();
        let mut stage_vars: Vec<String> = scc.iter().map(|&v| free_vec[v].clone()).collect();
        stage_vars.sort();

        let stage_var_set: BTreeSet<String> = stage_vars.iter().cloned().collect();
        let mut deps: BTreeSet<String> = BTreeSet::new();
        for &eq_idx in &stage_eqs {
            for v in &c_vars[eq_idx] {
                if !stage_var_set.contains(v) {
                    deps.insert(v.clone());
                }
            }
        }

        let all_affine = stage_eqs
            .iter()
            .all(|&eq_idx| residuals[eq_idx].is_affine_in(&stage_var_set));

        let stage_kind = if stage_vars.len() == 1 && all_affine {
            solve_1d_closed_form(&residuals[stage_eqs[0]], &stage_vars[0], &mut values)?;
            total_iters += 1;
            StageKind::ClosedForm
        } else if all_affine {
            solve_linear_scc(&stage_eqs, &residuals, &stage_vars, &mut values)?;
            total_iters += 1;
            StageKind::LinearScc
        } else if stage_vars.len() == 1 {
            let iters = solve_1d_newton(
                &residuals[stage_eqs[0]],
                &stage_vars[0],
                &mut values,
                request.bounds.get(&stage_vars[0]).copied(),
                request.max_iters,
                request.tolerance,
            )?;
            total_iters += iters;
            StageKind::Newton1D
        } else {
            let iters = solve_coupled_block(
                &stage_eqs,
                &request.constraints,
                &residuals,
                &stage_vars,
                &initial_snapshot,
                &request.bounds,
                &mut values,
                oracle,
                request.max_iters,
                request.tolerance,
            )?;
            total_iters += iters;
            StageKind::NonlinearScc
        };

        for &eq_idx in &stage_eqs {
            solved_eqs.insert(eq_idx);
        }
        for v in &stage_vars {
            free_set.remove(v);
            known_vars.insert(v.clone());
        }
        causal_plan.push(CausalStage {
            kind: stage_kind,
            equations: stage_eqs,
            solved_vars: stage_vars,
            depends_on: deps.into_iter().collect(),
        });
    }

    // 3. Remaining constraints (coupled nonlinear/under-determined equalities,
    //    inequalities, and live GPU `output(...)` constraints).
    let remaining_eqs: Vec<usize> = (0..request.constraints.len())
        .filter(|i| !solved_eqs.contains(i))
        .collect();
    let remaining_vars: Vec<String> = free_set.iter().cloned().collect();

    if !remaining_eqs.is_empty() && !remaining_vars.is_empty() {
        let rem_var_set: BTreeSet<String> = remaining_vars.iter().cloned().collect();
        let mut deps: BTreeSet<String> = BTreeSet::new();
        for &eq_idx in &remaining_eqs {
            for v in &c_vars[eq_idx] {
                if !rem_var_set.contains(v) {
                    deps.insert(v.clone());
                }
            }
        }
        let iters = solve_coupled_block(
            &remaining_eqs,
            &request.constraints,
            &residuals,
            &remaining_vars,
            &initial_snapshot,
            &request.bounds,
            &mut values,
            oracle,
            request.max_iters,
            request.tolerance,
        )?;
        total_iters += iters;
        causal_plan.push(CausalStage {
            kind: StageKind::CoupledSystem,
            equations: remaining_eqs,
            solved_vars: remaining_vars,
            depends_on: deps.into_iter().collect(),
        });
    }

    // 4. Final audit of every constraint (evaluating live outputs once at final `values`).
    let all_outputs: Vec<OutputRef> = {
        let mut set = BTreeSet::new();
        for c in &request.constraints {
            c.lhs.collect_outputs(&mut set);
            c.rhs.collect_outputs(&mut set);
        }
        set.into_iter().collect()
    };
    let final_oracle = if all_outputs.is_empty() {
        OracleSample::default()
    } else {
        oracle.eval(&values, &all_outputs, &[])?
    };

    let mut per_constraint = Vec::with_capacity(request.constraints.len());
    let mut max_violation = 0.0_f64;
    for (c, res_expr) in request.constraints.iter().zip(&residuals) {
        let (r, _) = eval_with_grad(
            res_expr,
            &values,
            &final_oracle.values,
            &final_oracle.gradients,
        )?;
        let violation = match c.op {
            ConstraintOp::Eq => r.abs(),
            ConstraintOp::Le | ConstraintOp::Ge => r.max(0.0),
        };
        if !violation.is_finite() {
            max_violation = f64::INFINITY;
        } else {
            max_violation = max_violation.max(violation);
        }
        per_constraint.push(ConstraintResidual {
            constraint: c.source.clone(),
            residual: r,
            violation,
            satisfied: violation.is_finite() && violation <= request.tolerance,
        });
    }

    for (v, &(lo, hi)) in &request.bounds {
        if let Some(&val) = values.get(v) {
            if !val.is_finite() {
                max_violation = f64::INFINITY;
            } else if val < lo {
                max_violation = max_violation.max(lo - val);
            } else if val > hi {
                max_violation = max_violation.max(val - hi);
            }
        }
    }

    let status = if max_violation.is_finite() && max_violation <= request.tolerance {
        SolveStatus::Solved
    } else if total_iters >= request.max_iters && !free_set.is_empty() {
        SolveStatus::MaxIterations
    } else {
        SolveStatus::Infeasible
    };

    Ok(SolveResult {
        status,
        values,
        causal_plan,
        max_violation,
        iterations: total_iters,
        per_constraint,
    })
}

// ── Exact Symbolic & Linear Stage Solvers ──────────────────────────────────

fn solve_1d_closed_form(
    residual: &CExpr,
    var: &str,
    values: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
    // Residual is affine in `var`: `r(x) = a * x + b`.
    // Evaluate at `x = 0` to extract exact `b = r(0)` and `a = ∂r/∂x`!
    values.insert(var.to_owned(), 0.0);
    let empty_o = BTreeMap::new();
    let empty_g = BTreeMap::new();
    let (b, grad) = eval_with_grad(residual, values, &empty_o, &empty_g)?;
    let a = grad.get(var).copied().unwrap_or(0.0);
    if a.abs() > 1.0e-15 {
        values.insert(var.to_owned(), -b / a);
    }
    Ok(())
}

fn solve_linear_scc(
    eqs: &[usize],
    residuals: &[CExpr],
    vars: &[String],
    values: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
    let n = vars.len();
    for v in vars {
        values.insert(v.clone(), 0.0);
    }
    let empty_o = BTreeMap::new();
    let empty_g = BTreeMap::new();

    let mut a = vec![vec![0.0_f64; n]; n];
    let mut rhs = vec![0.0_f64; n];
    for (row, &eq_idx) in eqs.iter().enumerate() {
        let (b_val, grad) = eval_with_grad(&residuals[eq_idx], values, &empty_o, &empty_g)?;
        rhs[row] = -b_val;
        for (col, v) in vars.iter().enumerate() {
            a[row][col] = grad.get(v).copied().unwrap_or(0.0);
        }
    }

    if let Some(sol) = gaussian_solve(&a, &rhs) {
        for (v, val) in vars.iter().zip(sol) {
            if val.is_finite() {
                values.insert(v.clone(), val);
            }
        }
    }
    Ok(())
}

fn solve_1d_newton(
    residual: &CExpr,
    var: &str,
    values: &mut BTreeMap<String, f64>,
    bound: Option<(f64, f64)>,
    max_iters: usize,
    tol: f64,
) -> Result<usize, String> {
    let empty_o = BTreeMap::new();
    let empty_g = BTreeMap::new();
    let clamp_x = |v: f64| match bound {
        Some((lo, hi)) => v.clamp(lo, hi),
        None => v,
    };
    let mut x = clamp_x(values.get(var).copied().unwrap_or(0.0));
    let mut iters = 0;

    for _ in 0..max_iters {
        iters += 1;
        values.insert(var.to_owned(), x);
        let (r, grad) = eval_with_grad(residual, values, &empty_o, &empty_g)?;
        if r.abs() <= tol {
            break;
        }
        let dr = grad.get(var).copied().unwrap_or(0.0);
        if !dr.is_finite() || dr.abs() < 1.0e-14 {
            // Nudge slightly off stationary point (e.g. x = 0 for x^2 == 4).
            let mut nudged = clamp_x(x + 0.125);
            if (nudged - x).abs() < 1.0e-12 {
                nudged = clamp_x(x - 0.125);
            }
            values.insert(var.to_owned(), nudged);
            let (rn, gn) = eval_with_grad(residual, values, &empty_o, &empty_g)?;
            let drn = gn.get(var).copied().unwrap_or(0.0);
            if drn.abs() < 1.0e-14 || !rn.is_finite() {
                break;
            }
            x = nudged;
            continue;
        }
        // Backtracking damped Newton step.
        let step = -r / dr;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..12 {
            let cand = clamp_x(x + alpha * step);
            values.insert(var.to_owned(), cand);
            if let Ok((rc, _)) = eval_with_grad(residual, values, &empty_o, &empty_g)
                && rc.is_finite()
                && rc.abs() < r.abs()
            {
                x = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            values.insert(var.to_owned(), x);
            break;
        }
    }
    values.insert(var.to_owned(), x);
    Ok(iters)
}

// ── Augmented-Lagrangian + Levenberg–Marquardt Coupled Solver ──────────────

#[allow(clippy::too_many_arguments)]
fn solve_coupled_block(
    eq_indices: &[usize],
    constraints: &[Constraint],
    residuals: &[CExpr],
    vars: &[String],
    initial_snapshot: &BTreeMap<String, f64>,
    bounds: &BTreeMap<String, (f64, f64)>,
    values: &mut BTreeMap<String, f64>,
    oracle: &mut impl OutputOracle,
    max_iters: usize,
    tol: f64,
) -> Result<usize, String> {
    let n = vars.len();
    let m = eq_indices.len();
    if n == 0 || m == 0 {
        return Ok(0);
    }

    let block_outputs: Vec<OutputRef> = {
        let mut set = BTreeSet::new();
        for &idx in eq_indices {
            constraints[idx].lhs.collect_outputs(&mut set);
            constraints[idx].rhs.collect_outputs(&mut set);
        }
        set.into_iter().collect()
    };

    let x0: Vec<f64> = vars
        .iter()
        .map(|v| initial_snapshot.get(v).copied().unwrap_or(0.0))
        .collect();
    let mut x: Vec<f64> = vars
        .iter()
        .map(|v| values.get(v).copied().unwrap_or(0.0))
        .collect();

    // Augmented-Lagrangian multipliers for inequality constraints (`<=` / `>=`).
    let mut lambda = vec![0.0_f64; m];
    let mut rho = 2.0_f64;
    let mut mu = 1.0e-3_f64;
    let reg: f64 = if n > m { 1.0e-7 } else { 1.0e-11 };

    let mut total_iters = 0usize;
    let mut best_x = x.clone();
    let mut best_viol = f64::INFINITY;

    type EvalBatch = (Vec<f64>, Vec<Vec<f64>>, f64);

    let eval_state = |cand: &[f64],
                      values: &mut BTreeMap<String, f64>,
                      oracle: &mut dyn OutputOracle|
     -> Result<EvalBatch, String> {
        for (v, &val) in vars.iter().zip(cand) {
            values.insert(v.clone(), val);
        }
        let sample = if block_outputs.is_empty() {
            OracleSample::default()
        } else {
            oracle.eval(values, &block_outputs, vars)?
        };
        let mut r_vec = Vec::with_capacity(m);
        let mut j_mat = Vec::with_capacity(m);
        let mut max_v = 0.0_f64;
        for &idx in eq_indices {
            let (r, g) =
                eval_with_grad(&residuals[idx], values, &sample.values, &sample.gradients)?;
            let viol = match constraints[idx].op {
                ConstraintOp::Eq => r.abs(),
                ConstraintOp::Le | ConstraintOp::Ge => r.max(0.0),
            };
            max_v = max_v.max(viol);
            r_vec.push(r);
            let row: Vec<f64> = vars
                .iter()
                .map(|v| g.get(v).copied().unwrap_or(0.0))
                .collect();
            j_mat.push(row);
        }
        Ok((r_vec, j_mat, max_v))
    };

    let build_objective = |r_raw: &[f64],
                           j_raw: &[Vec<f64>],
                           cand: &[f64],
                           lambda: &[f64],
                           rho: f64|
     -> (Vec<f64>, Vec<Vec<f64>>, f64) {
        let mut eff_r = Vec::with_capacity(m + n);
        let mut eff_j = Vec::with_capacity(m + n);
        for i in 0..m {
            let op = constraints[eq_indices[i]].op;
            match op {
                ConstraintOp::Eq => {
                    eff_r.push(r_raw[i]);
                    eff_j.push(j_raw[i].clone());
                }
                ConstraintOp::Le | ConstraintOp::Ge => {
                    let shifted = r_raw[i] + lambda[i] / rho;
                    if shifted > 0.0 {
                        let w = rho.sqrt();
                        eff_r.push(w * shifted);
                        eff_j.push(j_raw[i].iter().map(|&g| w * g).collect());
                    }
                }
            }
        }
        // Minimum-displacement tie-breaker so under-determined systems stay
        // as close as possible to the current parameter values.
        let rw = reg.sqrt();
        for j in 0..n {
            eff_r.push(rw * (cand[j] - x0[j]));
            let mut row = vec![0.0; n];
            row[j] = rw;
            eff_j.push(row);
        }
        let cost = 0.5 * eff_r.iter().map(|v| v * v).sum::<f64>();
        (eff_r, eff_j, cost)
    };

    let (mut r_raw, mut j_raw, mut max_v) = eval_state(&x, values, oracle)?;
    if max_v < best_viol {
        best_viol = max_v;
        best_x = x.clone();
    }

    let has_ineq = eq_indices
        .iter()
        .any(|&i| constraints[i].op != ConstraintOp::Eq);
    let mut stalled_steps = 0usize;

    while total_iters < max_iters {
        if max_v <= tol {
            break;
        }
        total_iters += 1;

        let (eff_r, eff_j, cur_cost) = build_objective(&r_raw, &j_raw, &x, &lambda, rho);

        // Assemble normal equations: (J^T J + mu * diag) dx = -J^T r.
        let mut h = vec![vec![0.0_f64; n]; n];
        let mut g = vec![0.0_f64; n];
        for (row, &rv) in eff_j.iter().zip(&eff_r) {
            for a in 0..n {
                let ja = row[a];
                if ja == 0.0 {
                    continue;
                }
                g[a] -= ja * rv;
                for b in a..n {
                    h[a][b] += ja * row[b];
                }
            }
        }
        for a in 0..n {
            let (upper, lower) = h.split_at_mut(a);
            let row_a = &mut lower[0];
            for (dst, row_b) in row_a.iter_mut().zip(upper.iter()) {
                *dst = row_b[a];
            }
            let diag_scale = row_a[a].max(1.0);
            row_a[a] += mu * diag_scale;
        }

        let Some(dx) = gaussian_solve(&h, &g) else {
            mu *= 10.0;
            if mu > 1.0e12 {
                break;
            }
            continue;
        };

        let step_norm = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
        if !step_norm.is_finite() {
            mu *= 10.0;
            if mu > 1.0e12 {
                break;
            }
            continue;
        }

        // If gradient vanished at a singular point (e.g. `x = 0` for `x^2 == 25`),
        // apply a small deterministic symmetry-breaking perturbation once.
        let dx = if step_norm < 1.0e-13 && max_v > tol && stalled_steps == 0 {
            stalled_steps += 1;
            (0..n).map(|k| 0.05 * ((k % 3) as f64 + 1.0)).collect()
        } else {
            dx
        };

        // Clamp gigantic steps so `exp`/`pow` cannot immediately overflow.
        let max_step = 50.0;
        let actual_norm = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
        let scale = if actual_norm > max_step {
            max_step / actual_norm
        } else {
            1.0
        };
        let cand: Vec<f64> = x
            .iter()
            .zip(&dx)
            .enumerate()
            .map(|(idx, (&xi, &di))| {
                let next = xi + scale * di;
                match bounds.get(&vars[idx]) {
                    Some(&(lo, hi)) => next.clamp(lo, hi),
                    None => next,
                }
            })
            .collect();

        let (cand_r, cand_j, cand_viol) = match eval_state(&cand, values, oracle) {
            Ok(res) => res,
            Err(_) => {
                mu *= 10.0;
                if mu > 1.0e12 {
                    break;
                }
                continue;
            }
        };

        let (_, _, cand_cost) = build_objective(&cand_r, &cand_j, &cand, &lambda, rho);

        if cand_cost < cur_cost || cand_viol < max_v {
            x = cand;
            r_raw = cand_r;
            j_raw = cand_j;
            max_v = cand_viol;
            mu = (mu * 0.3).max(1.0e-12);
            if max_v < best_viol {
                best_viol = max_v;
                best_x = x.clone();
            }
            if step_norm < 1.0e-12 {
                stalled_steps += 1;
            } else {
                stalled_steps = 0;
            }
        } else {
            mu *= 5.0;
            stalled_steps += 1;
        }

        // Update Augmented-Lagrangian multipliers periodically when inequalities are present.
        if has_ineq && (total_iters.is_multiple_of(4) || stalled_steps >= 2) {
            let mut max_ineq_v = 0.0_f64;
            for i in 0..m {
                if constraints[eq_indices[i]].op != ConstraintOp::Eq {
                    lambda[i] = (lambda[i] + rho * r_raw[i]).max(0.0);
                    max_ineq_v = max_ineq_v.max(r_raw[i].max(0.0));
                }
            }
            if max_ineq_v > tol {
                rho = (rho * 2.5).min(1.0e8);
            }
        }

        if mu > 1.0e12 || stalled_steps >= 8 {
            break;
        }
    }

    for (v, &val) in vars.iter().zip(&best_x) {
        values.insert(v.clone(), val);
    }
    Ok(total_iters)
}

// ── Exact Symbolic Evaluation + Reverse/Forward Chain-Rule Gradients ───────

fn eval_with_grad(
    expr: &CExpr,
    vars: &BTreeMap<String, f64>,
    outputs: &BTreeMap<OutputRef, f64>,
    output_grads: &BTreeMap<OutputRef, BTreeMap<String, f64>>,
) -> Result<(f64, BTreeMap<String, f64>), String> {
    match expr {
        CExpr::Num(v) => Ok((*v, BTreeMap::new())),
        CExpr::Var(name) => {
            let v = vars.get(name).copied().unwrap_or(0.0);
            let mut g = BTreeMap::new();
            g.insert(name.clone(), 1.0);
            Ok((v, g))
        }
        CExpr::Output(oref) => {
            let v = outputs
                .get(oref)
                .copied()
                .ok_or_else(|| format!("missing oracle sample for `{oref}`"))?;
            let g = output_grads.get(oref).cloned().unwrap_or_default();
            Ok((v, g))
        }
        CExpr::Neg(a) => {
            let (va, mut ga) = eval_with_grad(a, vars, outputs, output_grads)?;
            for d in ga.values_mut() {
                *d = -*d;
            }
            Ok((-va, ga))
        }
        CExpr::Bin(op, a, b) => {
            let (va, ga) = eval_with_grad(a, vars, outputs, output_grads)?;
            let (vb, gb) = eval_with_grad(b, vars, outputs, output_grads)?;
            match op {
                BinOp::Add => Ok((va + vb, combine_grads(1.0, &ga, 1.0, &gb))),
                BinOp::Sub => Ok((va - vb, combine_grads(1.0, &ga, -1.0, &gb))),
                BinOp::Mul => Ok((va * vb, combine_grads(vb, &ga, va, &gb))),
                BinOp::Div => {
                    if vb.abs() < 1.0e-15 {
                        return Err("division by zero while evaluating constraint".into());
                    }
                    Ok((va / vb, combine_grads(1.0 / vb, &ga, -va / (vb * vb), &gb)))
                }
                BinOp::Pow => {
                    let val = va.powf(vb);
                    if !val.is_finite() {
                        return Err("non-finite exponentiation in constraint".into());
                    }
                    let da = if va == 0.0 && vb > 1.0 {
                        0.0
                    } else if va == 0.0 && vb == 1.0 {
                        1.0
                    } else {
                        vb * va.powf(vb - 1.0)
                    };
                    let db = if !gb.is_empty() && va > 0.0 {
                        val * va.ln()
                    } else {
                        0.0
                    };
                    Ok((val, combine_grads(da, &ga, db, &gb)))
                }
            }
        }
        CExpr::Call(func, args) => match (func, args.as_slice()) {
            (MathFn::Sin, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                Ok((v.sin(), scale_grad(v.cos(), g)))
            }
            (MathFn::Cos, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                Ok((v.cos(), scale_grad(-v.sin(), g)))
            }
            (MathFn::Tan, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                let c = v.cos();
                Ok((v.tan(), scale_grad(1.0 / (c * c).max(1.0e-12), g)))
            }
            (MathFn::Sqrt, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                if v < 0.0 {
                    return Err("sqrt of negative number in constraint".into());
                }
                let s = v.sqrt();
                let ds = if s > 1.0e-12 { 0.5 / s } else { 0.0 };
                Ok((s, scale_grad(ds, g)))
            }
            (MathFn::Abs, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                let s = if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                Ok((v.abs(), scale_grad(s, g)))
            }
            (MathFn::Exp, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                let e = v.exp();
                Ok((e, scale_grad(e, g)))
            }
            (MathFn::Log, [a]) => {
                let (v, g) = eval_with_grad(a, vars, outputs, output_grads)?;
                if v <= 0.0 {
                    return Err("log of non-positive number in constraint".into());
                }
                Ok((v.ln(), scale_grad(1.0 / v, g)))
            }
            (MathFn::Min, [a, b]) => {
                let (va, ga) = eval_with_grad(a, vars, outputs, output_grads)?;
                let (vb, gb) = eval_with_grad(b, vars, outputs, output_grads)?;
                if va <= vb { Ok((va, ga)) } else { Ok((vb, gb)) }
            }
            (MathFn::Max, [a, b]) => {
                let (va, ga) = eval_with_grad(a, vars, outputs, output_grads)?;
                let (vb, gb) = eval_with_grad(b, vars, outputs, output_grads)?;
                if va >= vb { Ok((va, ga)) } else { Ok((vb, gb)) }
            }
            (MathFn::Clamp, [x, lo, hi]) => {
                let (vx, gx) = eval_with_grad(x, vars, outputs, output_grads)?;
                let (vlo, glo) = eval_with_grad(lo, vars, outputs, output_grads)?;
                let (vhi, ghi) = eval_with_grad(hi, vars, outputs, output_grads)?;
                if vx < vlo {
                    Ok((vlo, glo))
                } else if vx > vhi {
                    Ok((vhi, ghi))
                } else {
                    Ok((vx, gx))
                }
            }
            _ => Err(format!(
                "invalid argument count for `{func:?}` in constraint"
            )),
        },
    }
}

fn scale_grad(factor: f64, mut g: BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    if factor == 0.0 {
        return BTreeMap::new();
    }
    for d in g.values_mut() {
        *d *= factor;
    }
    g
}

fn combine_grads(
    sa: f64,
    ga: &BTreeMap<String, f64>,
    sb: f64,
    gb: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    if sa != 0.0 {
        for (k, &v) in ga {
            *out.entry(k.clone()).or_insert(0.0) += sa * v;
        }
    }
    if sb != 0.0 {
        for (k, &v) in gb {
            *out.entry(k.clone()).or_insert(0.0) += sb * v;
        }
    }
    out
}

// ── Graph Algorithms: Kuhn Bipartite Matching, Tarjan SCC, Gaussian Solve ──

fn max_bipartite_matching(
    adj: &[Vec<usize>],
    n_right: usize,
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let n_left = adj.len();
    let mut match_right: Vec<Option<usize>> = vec![None; n_right];
    let mut match_left: Vec<Option<usize>> = vec![None; n_left];

    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        seen: &mut [bool],
        match_right: &mut [Option<usize>],
        match_left: &mut [Option<usize>],
    ) -> bool {
        for &v in &adj[u] {
            if seen[v] {
                continue;
            }
            seen[v] = true;
            if match_right[v].is_none()
                || dfs(match_right[v].unwrap(), adj, seen, match_right, match_left)
            {
                match_right[v] = Some(u);
                match_left[u] = Some(v);
                return true;
            }
        }
        false
    }

    for u in 0..n_left {
        let mut seen = vec![false; n_right];
        dfs(u, adj, &mut seen, &mut match_right, &mut match_left);
    }
    (match_right, match_left)
}

fn tarjan_sccs(n: usize, edges: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct State<'a> {
        edges: &'a [Vec<usize>],
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    fn strongconnect(v: usize, st: &mut State<'_>) {
        st.indices[v] = Some(st.index);
        st.lowlink[v] = st.index;
        st.index += 1;
        st.stack.push(v);
        st.on_stack[v] = true;

        for &w in &st.edges[v] {
            if st.indices[w].is_none() {
                strongconnect(w, st);
                st.lowlink[v] = st.lowlink[v].min(st.lowlink[w]);
            } else if st.on_stack[w] {
                st.lowlink[v] = st.lowlink[v].min(st.indices[w].unwrap());
            }
        }

        if st.lowlink[v] == st.indices[v].unwrap() {
            let mut scc = Vec::new();
            while let Some(w) = st.stack.pop() {
                st.on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            st.sccs.push(scc);
        }
    }

    let mut st = State {
        edges,
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if st.indices[v].is_none() {
            strongconnect(v, &mut st);
        }
    }
    st.sccs
}

/// Gaussian elimination with partial pivoting solving `A x = b`.
fn gaussian_solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n {
        return Some(Vec::new());
    }
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.push(b[i]);
            r
        })
        .collect();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = m[col][col].abs();
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if !pivot_val.is_finite() || pivot_val < 1.0e-15 {
            return None;
        }
        if pivot_row != col {
            m.swap(col, pivot_row);
        }
        let (head, tail) = m.split_at_mut(col + 1);
        let pivot_line = &head[col];
        let diag = pivot_line[col];
        for row in tail {
            let factor = row[col] / diag;
            if factor == 0.0 {
                continue;
            }
            for (dst, &src) in row[col..=n].iter_mut().zip(&pivot_line[col..=n]) {
                *dst -= factor * src;
            }
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = m[i][n];
        for j in (i + 1)..n {
            sum -= m[i][j] * x[j];
        }
        x[i] = sum / m[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

// ── Recursive-Descent Constraint Parser ────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Dot,
    At,
    Comma,
    LParen,
    RParen,
    EqEq,
    Le,
    Ge,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'^' => {
                out.push(Tok::Caret);
                i += 1;
            }
            b'.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            b'@' => {
                out.push(Tok::At);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::EqEq);
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Le);
                i += 2;
            }
            b'>' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Ge);
                i += 2;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len()
                    && bytes[i] == b'.'
                    && out.last() != Some(&Tok::Dot)
                    && out.last() != Some(&Tok::At)
                {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        i = save;
                    }
                }
                let text = &s[start..i];
                let val = text
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number `{text}` in constraint"))?;
                out.push(Tok::Num(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(s[start..i].to_owned()));
            }
            other => {
                return Err(format!(
                    "unexpected character `{}` in constraint `{s}`",
                    other as char
                ));
            }
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_term()?;
            lhs = CExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_power()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_power()?;
            lhs = CExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<CExpr, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some(&Tok::Caret) {
            self.next();
            let exp = self.parse_power()?;
            return Ok(CExpr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<CExpr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(CExpr::Neg(Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<CExpr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(CExpr::Num(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if self.next() != Some(Tok::RParen) {
                    return Err("expected `)` in constraint".into());
                }
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    if name == "output" {
                        return self.parse_output_ref();
                    }
                    let func = match name.as_str() {
                        "sin" => MathFn::Sin,
                        "cos" => MathFn::Cos,
                        "tan" => MathFn::Tan,
                        "sqrt" => MathFn::Sqrt,
                        "abs" => MathFn::Abs,
                        "exp" => MathFn::Exp,
                        "log" | "ln" => MathFn::Log,
                        "min" => MathFn::Min,
                        "max" => MathFn::Max,
                        "clamp" => MathFn::Clamp,
                        other => return Err(format!("unknown function `{other}` in constraint")),
                    };
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if self.next() != Some(Tok::RParen) {
                        return Err(format!("expected `)` after `{name}(...)`"));
                    }
                    return Ok(CExpr::Call(func, args));
                }

                // Allow dotted parameter names like `chair.seat_y` or `pos.x`.
                let mut full = name;
                while self.peek() == Some(&Tok::Dot) {
                    self.next();
                    match self.next() {
                        Some(Tok::Ident(seg)) => {
                            full.push('.');
                            full.push_str(&seg);
                        }
                        Some(Tok::Num(v)) if v >= 0.0 && v.fract() == 0.0 => {
                            full.push('.');
                            full.push_str(&(v as usize).to_string());
                        }
                        other => {
                            return Err(format!(
                                "expected identifier after `.` in constraint, got {other:?}"
                            ));
                        }
                    }
                }
                Ok(CExpr::Var(full))
            }
            other => Err(format!("expected expression in constraint, got {other:?}")),
        }
    }

    fn parse_output_ref(&mut self) -> Result<CExpr, String> {
        let output = match self.next() {
            Some(Tok::Ident(name)) => name,
            other => {
                return Err(format!(
                    "expected output name inside `output(...)`, got {other:?}"
                ));
            }
        };
        let mut field_parts: Vec<String> = Vec::new();
        while self.peek() == Some(&Tok::Dot) {
            self.next();
            match self.next() {
                Some(Tok::Ident(seg)) => field_parts.push(seg),
                Some(Tok::Num(v)) if v >= 0.0 && v.fract() == 0.0 => {
                    field_parts.push((v as usize).to_string());
                }
                other => {
                    return Err(format!(
                        "expected field segment after `.` in `output(...)`, got {other:?}"
                    ));
                }
            }
        }
        let mut index = None;
        if self.peek() == Some(&Tok::At) {
            self.next();
            match self.next() {
                Some(Tok::Num(v)) if v >= 0.0 && v.fract() == 0.0 => {
                    index = Some(v as usize);
                }
                other => {
                    return Err(format!(
                        "expected non-negative integer index after `@` in `output(...)`, got {other:?}"
                    ));
                }
            }
        }
        if self.next() != Some(Tok::RParen) {
            return Err("expected `)` closing `output(...)`".into());
        }
        let field = if field_parts.is_empty() {
            None
        } else {
            Some(field_parts.join("."))
        };
        Ok(CExpr::Output(OutputRef {
            output,
            field,
            index,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(lines: &[&str]) -> Vec<Constraint> {
        lines
            .iter()
            .map(|s| parse_constraint(s).expect(s))
            .collect()
    }

    #[test]
    fn gear_train_automatically_reverses_causal_dag_based_on_pins() {
        // Meshing 3-gear train (no-slip contact & angular velocity laws):
        //   r1 * w1 + r2 * w2 == 0
        //   r2 * w2 + r3 * w3 == 0
        let constraints = parse_all(&["r1 * w1 + r2 * w2 == 0", "r2 * w2 + r3 * w3 == 0"]);
        let radii = BTreeMap::from([
            ("r1".to_owned(), 2.0),
            ("r2".to_owned(), 4.0),
            ("r3".to_owned(), 1.0),
        ]);

        // Direction 1: pin input gear `w1 = 10` -> solver synthesizes w1 -> w2 -> w3!
        let mut pins_fwd = radii.clone();
        pins_fwd.insert("w1".to_owned(), 10.0);
        let fwd = solve_system(
            &SolveRequest {
                constraints: constraints.clone(),
                pins: pins_fwd,
                ..Default::default()
            },
            &mut SymbolicOnlyOracle,
        )
        .unwrap();
        assert_eq!(fwd.status, SolveStatus::Solved, "{fwd:?}");
        assert!((fwd.values["w2"] - (-5.0)).abs() < 1e-12);
        assert!((fwd.values["w3"] - 20.0).abs() < 1e-12);
        assert_eq!(fwd.causal_plan.len(), 2);
        assert_eq!(fwd.causal_plan[0].kind, StageKind::ClosedForm);
        assert_eq!(fwd.causal_plan[0].solved_vars, vec!["w2"]);
        assert_eq!(fwd.causal_plan[1].kind, StageKind::ClosedForm);
        assert_eq!(fwd.causal_plan[1].solved_vars, vec!["w3"]);

        // Direction 2: pin output gear `w3 = 20` -> SAME constraints, causal DAG REVERSES to w3 -> w2 -> w1!
        let mut pins_rev = radii;
        pins_rev.insert("w3".to_owned(), 20.0);
        let rev = solve_system(
            &SolveRequest {
                constraints,
                pins: pins_rev,
                ..Default::default()
            },
            &mut SymbolicOnlyOracle,
        )
        .unwrap();
        assert_eq!(rev.status, SolveStatus::Solved, "{rev:?}");
        assert!((rev.values["w2"] - (-5.0)).abs() < 1e-12);
        assert!((rev.values["w1"] - 10.0).abs() < 1e-12);
        assert_eq!(rev.causal_plan.len(), 2);
        assert_eq!(rev.causal_plan[0].kind, StageKind::ClosedForm);
        assert_eq!(rev.causal_plan[0].solved_vars, vec!["w2"]);
        assert_eq!(rev.causal_plan[1].kind, StageKind::ClosedForm);
        assert_eq!(rev.causal_plan[1].solved_vars, vec!["w1"]);
    }

    #[test]
    fn chair_on_floor_coupled_linear_scc_and_infeasibility_detection() {
        // Chair 4 legs on floor + coupled linear SCC (`x + y == 10`, `2*x - y == 5`) + clearance bound!
        let constraints = parse_all(&[
            "leg_fl == floor_y",
            "leg_fr == floor_y",
            "leg_bl == floor_y",
            "leg_br == floor_y",
            "seat_y - leg_len == leg_fl",
            "seat_y >= 0.45",
            "x + y == 10",
            "2 * x - y == 5",
        ]);
        let res = solve_system(
            &SolveRequest {
                constraints,
                pins: BTreeMap::from([("floor_y".to_owned(), 0.1), ("leg_len".to_owned(), 0.5)]),
                ..Default::default()
            },
            &mut SymbolicOnlyOracle,
        )
        .unwrap();
        assert_eq!(res.status, SolveStatus::Solved, "{res:?}");
        assert!((res.values["leg_fl"] - 0.1).abs() < 1e-12);
        assert!((res.values["leg_br"] - 0.1).abs() < 1e-12);
        assert!((res.values["seat_y"] - 0.6).abs() < 1e-12);
        assert!((res.values["x"] - 5.0).abs() < 1e-12);
        assert!((res.values["y"] - 5.0).abs() < 1e-12);
        assert!(
            res.causal_plan
                .iter()
                .any(|s| s.kind == StageKind::LinearScc),
            "coupled linear block must synthesize LinearScc: {:?}",
            res.causal_plan
        );

        // Contradictory inequalities must cleanly report `Infeasible`.
        let bad = solve_system(
            &SolveRequest {
                constraints: parse_all(&["z >= 10", "z <= 5"]),
                ..Default::default()
            },
            &mut SymbolicOnlyOracle,
        )
        .unwrap();
        assert_eq!(bad.status, SolveStatus::Infeasible, "{bad:?}");
    }

    #[test]
    fn nonlinear_circle_line_and_live_output_oracle_hybrid_solve() {
        // 1. Nonlinear 2D intersection: `x^2 + y^2 == 25`, `y == x + 1`, `x >= 0` -> (3, 4)!
        let res = solve_system(
            &SolveRequest {
                constraints: parse_all(&["x^2 + y^2 == 25", "y == x + 1", "x >= 0"]),
                initial: BTreeMap::from([("x".to_owned(), 1.5), ("y".to_owned(), 2.0)]),
                tolerance: 1e-7,
                ..Default::default()
            },
            &mut SymbolicOnlyOracle,
        )
        .unwrap();
        assert_eq!(res.status, SolveStatus::Solved, "{res:?}");
        assert!((res.values["x"] - 3.0).abs() < 1e-6, "{res:?}");
        assert!((res.values["y"] - 4.0).abs() < 1e-6, "{res:?}");

        // 2. Hybrid symbolic conservation (`k1 + k2 == 10`) + nonlinear oracle (`output(energy) == 42`)
        //    where oracle computes `energy = k1^2 + 3 * k2` with exact AD gradient!
        struct EnergyOracle;
        impl OutputOracle for EnergyOracle {
            fn eval(
                &mut self,
                vars: &BTreeMap<String, f64>,
                outputs: &[OutputRef],
                _wrt: &[String],
            ) -> Result<OracleSample, String> {
                let k1 = vars.get("k1").copied().unwrap_or(0.0);
                let k2 = vars.get("k2").copied().unwrap_or(0.0);
                let mut sample = OracleSample::default();
                for o in outputs {
                    sample.values.insert(o.clone(), k1 * k1 + 3.0 * k2);
                    sample.gradients.insert(
                        o.clone(),
                        BTreeMap::from([("k1".to_owned(), 2.0 * k1), ("k2".to_owned(), 3.0)]),
                    );
                }
                Ok(sample)
            }
        }

        // Exact positive solution: k1 + k2 = 10, k1^2 + 3*(10 - k1) = 42 -> k1^2 - 3*k1 - 12 = 0
        // -> k1 = (3 + sqrt(57)) / 2 ≈ 5.2749172176, k2 = 10 - k1 ≈ 4.7250827824!
        let hybrid = solve_system(
            &SolveRequest {
                constraints: parse_all(&["k1 + k2 == 10", "output(energy) == 42", "k1 >= 0"]),
                initial: BTreeMap::from([("k1".to_owned(), 4.0), ("k2".to_owned(), 6.0)]),
                tolerance: 1e-7,
                ..Default::default()
            },
            &mut EnergyOracle,
        )
        .unwrap();
        assert_eq!(hybrid.status, SolveStatus::Solved, "{hybrid:?}");
        let k1 = hybrid.values["k1"];
        let k2 = hybrid.values["k2"];
        assert!((k1 + k2 - 10.0).abs() < 1e-6);
        assert!((k1 * k1 + 3.0 * k2 - 42.0).abs() < 1e-6);
        assert!(k1 >= -1e-6);
    }
}
