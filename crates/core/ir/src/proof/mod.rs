//! Proof-Carrying Laws: compile-time static abstract interpretation and
//! E-Graph symbolic conservation law verification over Entelechy IR (L3).
//!
//! Before a Kernel executes a single frame, [`prove_module`] derives machine-
//! checkable mathematical certificates:
//! - **Division-by-zero freedom** (`no_div_zero`), with path-sensitive `if`
//!   branch condition refinement (e.g. `if denom > 0.001 { 1.0 / denom }`).
//! - **Finiteness** (`finite_output`): proves no `0/0`, `sqrt(<0)`, `log(<=0)`,
//!   `asin`/`acos` outside `[-1, 1]`, or floating-point overflow to infinity.
//! - **Tight output interval bounds** (`output_bounds`): guaranteed `[lo, hi]`
//!   range per output scalar, automatically leveraging typed Field storage
//!   encodings (`unorm8`/`unorm16` in `[0, 1]`, `snorm8` in `[-1, 1]`).
//! - **Reduction laws** (`reduce_laws`): proves commutativity and associativity
//!   of `Mode::Reduce` `merge` functions.
//! - **Symbolic conservation & inequality invariants** (`invariants`): proves
//!   laws like `out.alice + out.bob == in.alice + in.bob` (currency/mass
//!   conservation), `out.p1 + out.p2 == in.p1 + in.p2` (momentum conservation),
//!   or `out >= 0.0` for all possible real inputs via E-Graph equality
//!   saturation + interval arithmetic, or emits concrete counterexamples when
//!   violated.

mod additive;
mod contract;
mod interp;
mod interval;
mod invariant;
mod octagon;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::{ProofVerdict, ReduceLawsProof, SaturateLimits, prove_reduce_laws};
use crate::{IrHash, KernelId, Module, Validated, ValueId, number_names};

pub use contract::{ContractViolation, ContractViolationKind, FnContractSpec, verify_fn_contracts};
pub use interval::Interval;

use interp::{CallRelContext, FnScope, IntervalInterp};
use invariant::prove_invariant;

/// Per-function statically proved runtime check elisions derived by the
/// Octagon + path-sensitive interval abstract interpreter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionSafety {
    /// Integer `Op::Binary(Div | Rem)` instructions proven to have a non-zero
    /// divisor and to be free of `MIN / -1` signed overflow on every path.
    pub safe_div_rem: BTreeSet<ValueId>,
    /// `Op::Subscript(array, index)` instructions proven `0 <= index < len` on
    /// every path.
    pub in_bounds_subscript: BTreeSet<ValueId>,
    /// `Op::At(input, index)` and `Op::Part { input, at: Some(index), .. }`
    /// instructions on 1D `Rows` inputs proven `0 <= index < count(input)` on
    /// every path.
    pub in_bounds_rows_at: BTreeSet<ValueId>,
    /// Integer `Op::Binary(Add | Sub | Mul)` and `Op::Unary(Neg)` instructions
    /// proven free of signed integer overflow on every path.
    pub no_overflow_int: BTreeSet<ValueId>,
}

impl FunctionSafety {
    /// Total number of proved check elision sites inside this function.
    pub fn total(&self) -> usize {
        self.safe_div_rem.len()
            + self.in_bounds_subscript.len()
            + self.in_bounds_rows_at.len()
            + self.no_overflow_int.len()
    }
}

/// Machine-checked safety facts for a validated IR [`Module`], keyed by exact
/// function and instruction [`ValueId`] so JIT and GPU backends can elide
/// redundant bounds clamps and division-by-zero checks with zero semantic change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SafetyFacts {
    /// Proved sites in `module.entry`.
    pub entry: FunctionSafety,
    /// Proved sites in `module.merge` (when `Mode::Reduce`).
    pub merge: FunctionSafety,
    /// Proved sites in `module.init` (when `Mode::Scan`).
    pub init: FunctionSafety,
    /// Proved sites in `module.functions[i]`.
    pub functions: Vec<FunctionSafety>,
}

impl SafetyFacts {
    /// Total number of proved check elision sites across the whole module.
    pub fn total_elided(&self) -> usize {
        self.entry.total()
            + self.merge.total()
            + self.init.total()
            + self
                .functions
                .iter()
                .map(FunctionSafety::total)
                .sum::<usize>()
    }
}

/// Derives sound per-instruction [`SafetyFacts`] directly over `module`'s
/// exact instruction [`ValueId`]s (without re-optimizing or renumbering) so
/// backends (`entelechy-jit`, `entelechy-gpu`) can elide proved checks safely.
pub fn derive_safety_facts(module: &Module) -> SafetyFacts {
    derive_safety_facts_inner(module, &[])
}

/// Derives per-instruction [`SafetyFacts`] while also propagating any
/// compile-time-verified function `requires`/`ensures` contracts in `specs`
/// across function boundaries.
///
/// Only contracts that pass [`verify_fn_contracts`] with zero violations are
/// admitted into the abstract domain, preserving 100% soundness even if a
/// caller supplies unverified specs.
pub fn derive_safety_facts_with_contracts(
    module: &Validated,
    specs: &[FnContractSpec],
    limits: SaturateLimits,
) -> SafetyFacts {
    if specs.is_empty() {
        return derive_safety_facts_inner(module, &[]);
    }
    let assumptions = ProofAssumptions::default();
    let violations = verify_fn_contracts(module, &assumptions, specs, limits);
    let failed: BTreeSet<usize> = violations.iter().map(|v| v.spec_index).collect();
    let verified: Vec<FnContractSpec> = specs
        .iter()
        .enumerate()
        .filter(|(idx, _)| !failed.contains(idx))
        .map(|(_, s)| s.clone())
        .collect();
    derive_safety_facts_inner(module, &verified)
}

fn derive_safety_facts_inner(module: &Module, verified_specs: &[FnContractSpec]) -> SafetyFacts {
    let assumptions = ProofAssumptions::default();
    let mut interp = IntervalInterp::new(module, &assumptions)
        .with_strict_wrapping()
        .with_verified_contracts(verified_specs);
    let _ = interp.eval_function_in(
        FnScope::Entry,
        &module.entry,
        &[],
        &CallRelContext::default(),
    );
    if let Some(init) = &module.init {
        let _ = interp.eval_function_in(FnScope::Init, init, &[], &CallRelContext::default());
    }
    if let Some(merge) = &module.merge {
        let args: Vec<_> = merge
            .args
            .iter()
            .map(|&ty| interp.unconstrained_for_type(ty))
            .collect();
        let _ = interp.eval_function_in(FnScope::Merge, merge, &args, &CallRelContext::default());
    }
    interp.into_safety_facts()
}

/// Optional input/parameter range assumptions supplied to [`prove_module`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProofAssumptions {
    /// Range `[min, max]` for named parameters or inputs (e.g. `"mass"` ->
    /// `(0.1, 100.0)` or `"src.x"` -> `(0.0, 1.0)`).
    pub ranges: BTreeMap<String, (f64, f64)>,
}

/// Proven range for one scalar channel of a Kernel output.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarBound {
    /// Logical scalar name (`""` for plain scalar, `"x"`/`"r"`/`"pos.x"` for
    /// vectors and structs).
    pub name: String,
    /// Proven interval enclosure.
    pub interval: Interval,
}

/// Proven bounds for one manifest output port.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputBound {
    /// Output port name.
    pub port: String,
    /// Per-scalar interval bounds in schema order.
    pub scalars: Vec<ScalarBound>,
    /// Whether every scalar of this output is proven strictly finite.
    pub finite: bool,
}

/// Proof outcome for one user-declared conservation or inequality invariant.
#[derive(Clone, Debug, PartialEq)]
pub struct InvariantProof {
    /// Original invariant expression text.
    pub expression: String,
    /// Proof verdict (`Proved`, `Disproved` with counterexample, or `Unknown`).
    pub verdict: ProofVerdict,
}

/// Machine-checkable compile-time proof certificate for one Kernel module.
#[derive(Clone, Debug, PartialEq)]
pub struct ProofCertificate {
    /// Kernel id proved.
    pub kernel: KernelId,
    /// Content-addressed semantic [`IrHash`] of the proved IR.
    pub semantic_hash: IrHash,
    /// Whether every division/remainder site is proven division-by-zero-free.
    pub no_div_zero: ProofVerdict,
    /// Number of division/remainder operations statically checked.
    pub div_sites_checked: usize,
    /// Whether every output scalar is proven strictly finite (no NaN or Inf).
    pub finite_output: ProofVerdict,
    /// Tightest proven interval bounds per output port and scalar.
    pub output_bounds: Vec<OutputBound>,
    /// Commutativity and associativity proof for `Mode::Reduce` Kernels.
    pub reduce_laws: Option<ReduceLawsProof>,
    /// Proofs of user-supplied conservation and inequality invariants.
    pub invariants: Vec<InvariantProof>,
    /// External input/parameter range assumptions supplied to the prover
    /// (`"name in [lo, hi]"`). Empty when proved purely from IR and Field
    /// storage encodings with zero external assumptions.
    pub assumptions_used: Vec<String>,
}

impl ProofCertificate {
    /// Returns `true` only when every verdict in this certificate is statically
    /// proved AND zero external [`ProofAssumptions`] were relied upon.
    pub fn is_clean(&self) -> bool {
        self.assumptions_used.is_empty()
            && matches!(self.no_div_zero, ProofVerdict::Proved { .. })
            && matches!(self.finite_output, ProofVerdict::Proved { .. })
            && self.reduce_laws.as_ref().is_none_or(|r| {
                matches!(r.commutative, ProofVerdict::Proved { .. })
                    && matches!(r.associative, ProofVerdict::Proved { .. })
            })
            && self
                .invariants
                .iter()
                .all(|inv| matches!(inv.verdict, ProofVerdict::Proved { .. }))
    }
}

/// Runs compile-time static proof-carrying analysis and symbolic invariant
/// verification on `module`.
pub fn prove_module(
    module: &Validated,
    assumptions: &ProofAssumptions,
    invariants: &[String],
    limits: SaturateLimits,
) -> ProofCertificate {
    let semantic_hash = module.semantic_hash();
    let opt = crate::optimize((**module).clone());

    // 1. Path-sensitive interval + Octagon abstract interpretation over `entry`,
    //    `init` (`Mode::Scan`), and `merge` (`Mode::Reduce`).
    let mut interp = IntervalInterp::new(&opt, assumptions);
    let results = interp.eval_function(&opt.entry, &[]);

    let mut output_bounds = Vec::with_capacity(opt.manifest.outputs.len());
    let mut all_finite = true;
    let mut non_finite_reasons = Vec::new();

    for (port, abs) in opt.manifest.outputs.iter().zip(&results) {
        let names =
            number_names(port.ty.element, &opt.structs).unwrap_or_else(|| vec![String::new()]);
        let intervals = abs.flatten_intervals();
        let mut scalars = Vec::with_capacity(intervals.len());
        let mut port_finite = true;
        for (i, iv) in intervals.into_iter().enumerate() {
            let name = names.get(i).cloned().unwrap_or_else(|| i.to_string());
            if !iv.is_finite() {
                port_finite = false;
                all_finite = false;
                let ch = if name.is_empty() {
                    port.name.clone()
                } else {
                    format!("{}.{name}", port.name)
                };
                non_finite_reasons.push(format!(
                    "`{ch}` interval [{}, {}] (nan={}, inf={})",
                    iv.lo, iv.hi, iv.may_be_nan, iv.may_be_inf
                ));
            }
            scalars.push(ScalarBound { name, interval: iv });
        }
        output_bounds.push(OutputBound {
            port: port.name.clone(),
            scalars,
            finite: port_finite,
        });
    }

    if let Some(init) = &opt.init {
        let init_results =
            interp.eval_function_in(FnScope::Init, init, &[], &CallRelContext::default());
        for (r_idx, abs) in init_results.iter().enumerate() {
            for (c_idx, iv) in abs.flatten_intervals().into_iter().enumerate() {
                if !iv.is_finite() {
                    all_finite = false;
                    non_finite_reasons.push(format!(
                        "`init` result {r_idx}.{c_idx} interval [{}, {}] (nan={}, inf={})",
                        iv.lo, iv.hi, iv.may_be_nan, iv.may_be_inf
                    ));
                }
            }
        }
    }

    if let Some(merge) = &opt.merge {
        let merge_args: Vec<_> = merge
            .args
            .iter()
            .map(|&ty| {
                results
                    .first()
                    .cloned()
                    .unwrap_or_else(|| interp.unconstrained_for_type(ty))
            })
            .collect();
        let merge_results = interp.eval_function_in(
            FnScope::Merge,
            merge,
            &merge_args,
            &CallRelContext::default(),
        );
        for (r_idx, abs) in merge_results.iter().enumerate() {
            for (c_idx, iv) in abs.flatten_intervals().into_iter().enumerate() {
                if !iv.is_finite() {
                    all_finite = false;
                    non_finite_reasons.push(format!(
                        "`merge` result {r_idx}.{c_idx} interval [{}, {}] (nan={}, inf={})",
                        iv.lo, iv.hi, iv.may_be_nan, iv.may_be_inf
                    ));
                }
            }
        }
    }

    let no_div_zero = if interp.div_zero_risks.is_empty() {
        ProofVerdict::Proved {
            rules_used: vec!["interval_path_sensitive_div_check".to_owned()],
            iterations: 1,
            eclasses: interp.div_sites_checked,
        }
    } else {
        ProofVerdict::Unknown {
            reason: interp.div_zero_risks.join("; "),
        }
    };

    let finite_output =
        if all_finite && interp.domain_faults.is_empty() && interp.div_zero_risks.is_empty() {
            ProofVerdict::Proved {
                rules_used: vec!["interval_finiteness_soundness".to_owned()],
                iterations: 1,
                eclasses: output_bounds.iter().map(|b| b.scalars.len()).sum(),
            }
        } else {
            let mut reasons = non_finite_reasons;
            reasons.extend(interp.domain_faults.clone());
            reasons.extend(interp.div_zero_risks.clone());
            ProofVerdict::Unknown {
                reason: reasons.join("; "),
            }
        };

    // 2. Reduction laws for `Mode::Reduce`.
    let reduce_laws = prove_reduce_laws(module, limits);

    // 3. User-supplied symbolic conservation & inequality invariants.
    let inv_proofs: Vec<InvariantProof> = invariants
        .iter()
        .map(|expr_text| InvariantProof {
            expression: expr_text.clone(),
            verdict: prove_invariant(&opt, &results, assumptions, expr_text, limits),
        })
        .collect();

    let assumptions_used: Vec<String> = assumptions
        .ranges
        .iter()
        .map(|(name, (lo, hi))| format!("{name} in [{lo}, {hi}]"))
        .collect();

    ProofCertificate {
        kernel: module.manifest.id.clone(),
        semantic_hash,
        no_div_zero,
        div_sites_checked: interp.div_sites_checked,
        finite_output,
        output_bounds,
        reduce_laws,
        invariants: inv_proofs,
        assumptions_used,
    }
}
