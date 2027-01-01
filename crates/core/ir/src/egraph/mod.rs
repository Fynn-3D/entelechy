//! E-Graph Equality Saturation, Cost-Guided Synthesis, and Algebraic Provers
//! for Entelechy IR (L3).
//!
//! Built with zero external dependencies directly over Entelechy's typed SSA IR:
//! - [`optimize_with_egraph`]: lifts pure SSA expression DAGs into an
//!   [`EGraph`], saturates under [`RewriteMode::Exact`] (bit-identical) or
//!   [`RewriteMode::Algebraic`] (real-number identities, factoring, FMA,
//!   Pythagorean trig), and extracts minimum-cost validated IR.
//! - [`prove_equivalent`]: proves two Kernels algebraically equivalent across
//!   different ASTs and different [`crate::IrHash`]es, returning a rule witness
//!   or concrete mismatch details.
//! - [`prove_reduce_laws`]: statically proves that a [`Mode::Reduce`] Kernel's
//!   `merge(a, b)` function is commutative and associative.

pub mod core;
mod opaque;
pub mod rules;

use std::collections::{BTreeSet, HashMap};

use crate::{
    BinaryOp, Function, Instruction, Intrinsic, Mode, Module, Op, StructDef, Type, UnaryOp,
    Validated, ValidationError, Value, ValueId, validate,
};

pub use self::core::{
    ConstVal, EClass, EGraph, ENode, ExtractedExpr, ExtractedNode, Id, SaturateLimits,
    SaturationReport,
};
pub use self::rules::{RewriteMode, saturate, saturate_until};

/// Outcome of cost-guided E-Graph optimization of a Kernel module.
#[derive(Clone, Debug)]
pub struct EGraphOptimizeResult {
    /// Optimized and re-validated IR module.
    pub module: Validated,
    /// Aggregate saturation statistics across optimized functions.
    pub report: SaturationReport,
    /// Total instructions in `entry` + `merge` + `init` before optimization.
    pub instructions_before: usize,
    /// Total instructions after extraction.
    pub instructions_after: usize,
    /// Total local cost of lifted pure expressions before saturation.
    pub cost_before: u64,
    /// Total local cost of extracted expressions after saturation.
    pub cost_after: u64,
}

/// Verdict of a symbolic proof query.
#[derive(Clone, Debug, PartialEq)]
pub enum ProofVerdict {
    /// Mathematically proven for all inputs under the given rewrite axioms.
    Proved {
        /// Rewrite rules that participated in the equivalence derivation.
        rules_used: Vec<String>,
        /// Saturation iterations taken.
        iterations: usize,
        /// E-classes explored.
        eclasses: usize,
    },
    /// Concrete counterexample found showing the claim is false.
    Disproved {
        /// Human-readable description of the witness.
        reason: String,
    },
    /// Saturation budget was reached without proving or disproving the claim.
    Unknown {
        /// Diagnostic note explaining why the prover could not decide.
        reason: String,
    },
}

impl ProofVerdict {
    /// Whether the claim was mathematically proven.
    pub fn is_proved(&self) -> bool {
        matches!(self, Self::Proved { .. })
    }

    /// Whether a concrete counterexample disproved the claim.
    pub fn is_disproved(&self) -> bool {
        matches!(self, Self::Disproved { .. })
    }
}

/// Result of proving two Kernels algebraically equivalent.
#[derive(Clone, Debug, PartialEq)]
pub struct EquivalenceResult {
    /// Overall verdict across all outputs.
    pub verdict: ProofVerdict,
    /// Whether both modules already had the exact same alpha-canonical
    /// [`crate::IrHash`] before E-Graph saturation.
    pub alpha_identical: bool,
    /// Per-output verdicts (`output_index -> ProofVerdict`).
    pub per_output: Vec<ProofVerdict>,
}

/// Compile-time algebraic law proof for a [`Mode::Reduce`] Kernel's `merge`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReduceLawsProof {
    /// Whether `merge(a, b) == merge(b, a)` was proven.
    pub commutative: ProofVerdict,
    /// Whether `merge(merge(a, b), c) == merge(a, merge(b, c))` was proven.
    pub associative: ProofVerdict,
}

/// Result of lifting a function's top-level body into an [`EGraph`].
pub(crate) struct LiftedFunction {
    /// E-class id corresponding to each `ValueId` in the function.
    pub(crate) value_ids: HashMap<ValueId, Id>,
    /// E-class ids of `function.results` in order.
    pub(crate) results: Vec<Id>,
    /// Opaque (control-flow, side-effecting, or unsupported) instructions anchored
    /// in original order: `opaque_idx -> (original Instruction, lifted operand Ids)`.
    pub(crate) opaques: Vec<OpaqueAnchor>,
    /// Next free opaque leaf id.
    pub(crate) next_opaque: u32,
}

#[derive(Clone)]
pub(crate) struct OpaqueAnchor {
    pub(crate) opaque_id: u32,
    pub(crate) orig_id: ValueId,
    pub(crate) ty: Type,
    pub(crate) op: Op,
    /// Lifted e-class id of every direct `ValueId` operand referenced by `op`.
    pub(crate) operand_classes: HashMap<ValueId, Id>,
}

/// Optimizes a validated Kernel module using E-Graph equality saturation and
/// cost-guided extraction, returning a freshly re-validated [`Validated`]
/// module.
pub fn optimize_with_egraph(
    module: &Validated,
    mode: RewriteMode,
    limits: SaturateLimits,
) -> Result<EGraphOptimizeResult, ValidationError> {
    let instructions_before = count_module_instructions(module);
    let mut out: Module = (**module).clone();
    let mut agg_report = SaturationReport {
        saturated: true,
        ..SaturationReport::default()
    };
    let mut all_rules = std::collections::BTreeSet::new();
    let mut total_cost_before = 0u64;
    let mut total_cost_after = 0u64;
    let mut any_improved = false;

    let structs = out.structs.clone();
    let inputs = out.manifest.inputs.clone();
    let mut opt_fn = |func: &mut Function| {
        let (rep, cb, ca, improved) = optimize_function(func, &structs, &inputs, mode, limits);
        agg_report.iterations = agg_report.iterations.max(rep.iterations);
        agg_report.saturated &= rep.saturated;
        agg_report.rewrites_applied += rep.rewrites_applied;
        agg_report.eclasses += rep.eclasses;
        agg_report.enodes += rep.enodes;
        for r in rep.rules_fired {
            all_rules.insert(r);
        }
        total_cost_before += cb;
        total_cost_after += ca;
        any_improved |= improved;
    };

    for f in &mut out.functions {
        opt_fn(f);
    }
    opt_fn(&mut out.entry);
    if let Some(merge) = &mut out.merge {
        opt_fn(merge);
    }
    if let Some(init) = &mut out.init {
        opt_fn(init);
    }

    agg_report.rules_fired = all_rules.into_iter().collect();

    // Strict monotonicity gate: if no function achieved a lower DAG cost, keep
    // the original validated module verbatim so E-Graph exploration never
    // inflates instruction count or causes spurious hash churn.
    if !any_improved || total_cost_after >= total_cost_before {
        return Ok(EGraphOptimizeResult {
            module: module.clone(),
            report: agg_report,
            instructions_before,
            instructions_after: instructions_before,
            cost_before: total_cost_before,
            cost_after: total_cost_before,
        });
    }

    for f in &mut out.functions {
        *f = crate::renumbered(std::mem::replace(
            f,
            Function {
                name: String::new(),
                args: Vec::new(),
                body: Vec::new(),
                results: Vec::new(),
                bindings: Vec::new(),
            },
        ));
    }
    out.entry = crate::renumbered(out.entry);
    out.merge = out.merge.map(crate::renumbered);
    out.init = out.init.map(crate::renumbered);
    // Re-run standard IR optimization after Algebraic E-Graph lowering so
    // compiler passes such as `Part` field-read narrowing, CSE, and DCE polish
    // the rewritten IR. In `RewriteMode::Exact`, `optimize_function` already
    // preserves `Op::Part` and anchors potentially-trapping integer ops in
    // exact order, so skipping `optimize()` prevents DCE from sweeping an
    // anchored trap whose value was simplified away.
    let out = if mode == RewriteMode::Algebraic {
        crate::optimize(out)
    } else {
        out
    };
    let instructions_after = count_module_instructions(&out);
    let validated = validate(out)?;
    Ok(EGraphOptimizeResult {
        module: validated,
        report: agg_report,
        instructions_before,
        instructions_after,
        cost_before: total_cost_before,
        cost_after: total_cost_after,
    })
}

/// Proves whether two validated Kernel modules compute algebraically equivalent
/// outputs for all inputs, even when they have different ASTs and different
/// [`crate::IrHash`]es.
pub fn prove_equivalent(a: &Validated, b: &Validated, limits: SaturateLimits) -> EquivalenceResult {
    let alpha_identical = a.semantic_hash() == b.semantic_hash();
    if alpha_identical {
        let count = a.manifest.outputs.len();
        let proved = ProofVerdict::Proved {
            rules_used: vec!["alpha_canonical_ir_hash".to_owned()],
            iterations: 0,
            eclasses: 0,
        };
        return EquivalenceResult {
            verdict: proved.clone(),
            alpha_identical: true,
            per_output: vec![proved; count],
        };
    }

    // Check structural ABI compatibility first.
    if a.manifest.mode != b.manifest.mode {
        let v = ProofVerdict::Disproved {
            reason: format!(
                "execution modes differ: {} vs {}",
                a.manifest.mode, b.manifest.mode
            ),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    if a.manifest.outputs.len() != b.manifest.outputs.len() {
        let v = ProofVerdict::Disproved {
            reason: format!(
                "output counts differ: {} vs {}",
                a.manifest.outputs.len(),
                b.manifest.outputs.len()
            ),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    for (idx, (oa, ob)) in a
        .manifest
        .outputs
        .iter()
        .zip(&b.manifest.outputs)
        .enumerate()
    {
        if oa.ty.shape != ob.ty.shape || oa.ty.schema != ob.ty.schema {
            let v = ProofVerdict::Disproved {
                reason: format!("output {idx} layout differs"),
            };
            return EquivalenceResult {
                verdict: v,
                alpha_identical: false,
                per_output: Vec::new(),
            };
        }
    }
    if a.manifest.inputs.len() != b.manifest.inputs.len() {
        let v = ProofVerdict::Disproved {
            reason: format!(
                "input counts differ: {} vs {}",
                a.manifest.inputs.len(),
                b.manifest.inputs.len()
            ),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    for (idx, (ia, ib)) in a.manifest.inputs.iter().zip(&b.manifest.inputs).enumerate() {
        if ia.ty.shape != ib.ty.shape || ia.ty.schema != ib.ty.schema {
            let v = ProofVerdict::Disproved {
                reason: format!("input {idx} layout differs"),
            };
            return EquivalenceResult {
                verdict: v,
                alpha_identical: false,
                per_output: Vec::new(),
            };
        }
    }
    if a.manifest.params.len() != b.manifest.params.len() {
        let v = ProofVerdict::Disproved {
            reason: format!(
                "param counts differ: {} vs {}",
                a.manifest.params.len(),
                b.manifest.params.len()
            ),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    for (idx, (pa, pb)) in a.manifest.params.iter().zip(&b.manifest.params).enumerate() {
        if crate::schema_of(pa.ty, &a.structs) != crate::schema_of(pb.ty, &b.structs) {
            let v = ProofVerdict::Disproved {
                reason: format!("param {idx} layout differs"),
            };
            return EquivalenceResult {
                verdict: v,
                alpha_identical: false,
                per_output: Vec::new(),
            };
        }
    }

    if a.manifest.memories != b.manifest.memories {
        let v = ProofVerdict::Disproved {
            reason: "memory declarations differ".into(),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    if a.init.is_some() != b.init.is_some() {
        let v = ProofVerdict::Disproved {
            reason: "scan `init` presence differs".into(),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }
    if a.merge.is_some() != b.merge.is_some() {
        let v = ProofVerdict::Disproved {
            reason: "reduce `merge` presence differs".into(),
        };
        return EquivalenceResult {
            verdict: v,
            alpha_identical: false,
            per_output: Vec::new(),
        };
    }

    // Optimize (inline short helpers + fold constants) before lifting both into
    // one shared E-Graph so helper-factored vs inlined expressions match cleanly.
    let ma = crate::optimize((**a).clone());
    let mb = crate::optimize((**b).clone());

    let mut eg = EGraph::new();
    let mut shared_opaques = opaque::OpaqueTable::default();
    let lifted_a = lift_function_with_opaques(
        &mut eg,
        &ma.entry,
        &ma.structs,
        &ma.functions,
        &ma.manifest.inputs,
        None,
        0,
        Some(&mut shared_opaques),
    );
    let lifted_b = lift_function_with_opaques(
        &mut eg,
        &mb.entry,
        &mb.structs,
        &mb.functions,
        &mb.manifest.inputs,
        None,
        lifted_a.next_opaque,
        Some(&mut shared_opaques),
    );

    let mut next_opaque = lifted_b.next_opaque;
    let init_pairs: Vec<(Id, Id)> = if let (Some(ia), Some(ib)) = (&ma.init, &mb.init) {
        let la = lift_function_with_opaques(
            &mut eg,
            ia,
            &ma.structs,
            &ma.functions,
            &ma.manifest.inputs,
            None,
            next_opaque,
            Some(&mut shared_opaques),
        );
        let lb = lift_function_with_opaques(
            &mut eg,
            ib,
            &mb.structs,
            &mb.functions,
            &mb.manifest.inputs,
            None,
            la.next_opaque,
            Some(&mut shared_opaques),
        );
        next_opaque = lb.next_opaque;
        if la.results.len() != lb.results.len() {
            return EquivalenceResult {
                verdict: ProofVerdict::Disproved {
                    reason: format!(
                        "init result counts differ: {} vs {}",
                        la.results.len(),
                        lb.results.len()
                    ),
                },
                alpha_identical: false,
                per_output: Vec::new(),
            };
        }
        la.results.into_iter().zip(lb.results).collect()
    } else {
        Vec::new()
    };

    let merge_pairs: Vec<(Id, Id)> =
        if let (Some(fa), Some(fb)) = (&ma.merge, &mb.merge) {
            if fa.args.len() != fb.args.len() {
                return EquivalenceResult {
                    verdict: ProofVerdict::Disproved {
                        reason: format!(
                            "merge arg counts differ: {} vs {}",
                            fa.args.len(),
                            fb.args.len()
                        ),
                    },
                    alpha_identical: false,
                    per_output: Vec::new(),
                };
            }
            let sym_args: Vec<Id> = fa
                .args
                .iter()
                .enumerate()
                .map(|(i, &ty)| eg.add(ty, ENode::Arg(i as u32)))
                .collect();
            let la = lift_function_with_opaques(
                &mut eg,
                fa,
                &ma.structs,
                &ma.functions,
                &ma.manifest.inputs,
                Some(&sym_args),
                next_opaque,
                Some(&mut shared_opaques),
            );
            let lb = lift_function_with_opaques(
                &mut eg,
                fb,
                &mb.structs,
                &mb.functions,
                &mb.manifest.inputs,
                Some(&sym_args),
                la.next_opaque,
                Some(&mut shared_opaques),
            );
            if la.results.len() != lb.results.len() {
                return EquivalenceResult {
                    verdict: ProofVerdict::Disproved {
                        reason: format!(
                            "merge result counts differ: {} vs {}",
                            la.results.len(),
                            lb.results.len()
                        ),
                    },
                    alpha_identical: false,
                    per_output: Vec::new(),
                };
            }
            la.results.into_iter().zip(lb.results).collect()
        } else {
            Vec::new()
        };

    let report = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
        lifted_a
            .results
            .iter()
            .zip(&lifted_b.results)
            .all(|(&ra, &rb)| g.equiv(ra, rb))
            && init_pairs.iter().all(|&(ra, rb)| g.equiv(ra, rb))
            && merge_pairs.iter().all(|&(ra, rb)| g.equiv(ra, rb))
    });

    let mut per_output = Vec::with_capacity(lifted_a.results.len());
    let mut all_proved = true;
    let mut first_failure: Option<ProofVerdict> = None;

    for (idx, (&ra, &rb)) in lifted_a.results.iter().zip(&lifted_b.results).enumerate() {
        if eg.equiv(ra, rb) {
            per_output.push(ProofVerdict::Proved {
                rules_used: report.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
                iterations: report.iterations,
                eclasses: report.eclasses,
            });
        } else {
            all_proved = false;
            // Probe concrete sample values only when every opaque leaf is shared
            // between both outputs so ununified control-flow blocks never produce
            // fraudulent `Disproved` verdicts.
            let verdict = match probe_disagreement(&eg, &ma.structs, &mb.structs, ra, rb, &[]) {
                Some(reason) => ProofVerdict::Disproved {
                    reason: format!("output {idx}: {reason}"),
                },
                None => ProofVerdict::Unknown {
                    reason: format!(
                        "output {idx} did not unify within {} iterations ({} e-classes)",
                        report.iterations, report.eclasses
                    ),
                },
            };
            if first_failure.is_none() {
                first_failure = Some(verdict.clone());
            }
            per_output.push(verdict);
        }
    }

    for (idx, &(ra, rb)) in init_pairs.iter().enumerate() {
        if !eg.equiv(ra, rb) {
            all_proved = false;
            if first_failure.is_none() {
                let verdict = match probe_disagreement(&eg, &ma.structs, &mb.structs, ra, rb, &[]) {
                    Some(reason) => ProofVerdict::Disproved {
                        reason: format!("init {idx}: {reason}"),
                    },
                    None => ProofVerdict::Unknown {
                        reason: format!(
                            "init {idx} did not unify within {} iterations ({} e-classes)",
                            report.iterations, report.eclasses
                        ),
                    },
                };
                first_failure = Some(verdict);
            }
        }
    }

    for (idx, &(ra, rb)) in merge_pairs.iter().enumerate() {
        if !eg.equiv(ra, rb) {
            all_proved = false;
            if first_failure.is_none() {
                let verdict = match probe_disagreement(&eg, &ma.structs, &mb.structs, ra, rb, &[]) {
                    Some(reason) => ProofVerdict::Disproved {
                        reason: format!("merge {idx}: {reason}"),
                    },
                    None => ProofVerdict::Unknown {
                        reason: format!(
                            "merge {idx} did not unify within {} iterations ({} e-classes)",
                            report.iterations, report.eclasses
                        ),
                    },
                };
                first_failure = Some(verdict);
            }
        }
    }

    let verdict = if all_proved {
        ProofVerdict::Proved {
            rules_used: report.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
            iterations: report.iterations,
            eclasses: report.eclasses,
        }
    } else {
        first_failure.unwrap_or_else(|| ProofVerdict::Unknown {
            reason: "equivalence could not be proven".into(),
        })
    };

    EquivalenceResult {
        verdict,
        alpha_identical: false,
        per_output,
    }
}

/// Statically proves commutativity and associativity of a [`Mode::Reduce`]
/// Kernel's `merge(a, b)` function using E-Graph equality saturation.
/// Returns `None` for non-`Reduce` Kernels.
pub fn prove_reduce_laws(module: &Validated, limits: SaturateLimits) -> Option<ReduceLawsProof> {
    if module.manifest.mode != Mode::Reduce {
        return None;
    }
    let opt = crate::optimize((**module).clone());
    let merge = opt.merge.as_ref()?;
    if merge.args.len() != 2 || merge.results.len() != 1 {
        return None;
    }
    let elem_ty = merge.args[0];

    // 1. Commutativity: merge(X, Y) == merge(Y, X)
    let commutative = {
        let mut eg = EGraph::new();
        let mut shared_opaques = opaque::OpaqueTable::default();
        let x = eg.add(elem_ty, ENode::Opaque(100_000));
        let y = eg.add(elem_ty, ENode::Opaque(100_001));
        let xy = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[x, y]),
            0,
            Some(&mut shared_opaques),
        );
        let yx = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[y, x]),
            xy.next_opaque,
            Some(&mut shared_opaques),
        );
        let lhs = xy.results[0];
        let rhs = yx.results[0];
        let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
            g.equiv(lhs, rhs)
        });
        if eg.equiv(lhs, rhs) {
            ProofVerdict::Proved {
                rules_used: rep.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
                iterations: rep.iterations,
                eclasses: rep.eclasses,
            }
        } else if let Some(reason) = probe_disagreement(
            &eg,
            &opt.structs,
            &opt.structs,
            lhs,
            rhs,
            &[100_000, 100_001],
        ) {
            ProofVerdict::Disproved {
                reason: format!("merge(a, b) != merge(b, a): {reason}"),
            }
        } else {
            ProofVerdict::Unknown {
                reason: "could not prove commutativity within saturation budget".into(),
            }
        }
    };

    // 2. Associativity: merge(merge(X, Y), Z) == merge(X, merge(Y, Z))
    let associative = {
        let mut eg = EGraph::new();
        let mut shared_opaques = opaque::OpaqueTable::default();
        let x = eg.add(elem_ty, ENode::Opaque(200_000));
        let y = eg.add(elem_ty, ENode::Opaque(200_001));
        let z = eg.add(elem_ty, ENode::Opaque(200_002));
        let xy = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[x, y]),
            0,
            Some(&mut shared_opaques),
        );
        let xy_z = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[xy.results[0], z]),
            xy.next_opaque,
            Some(&mut shared_opaques),
        );
        let yz = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[y, z]),
            xy_z.next_opaque,
            Some(&mut shared_opaques),
        );
        let x_yz = lift_function_with_opaques(
            &mut eg,
            merge,
            &opt.structs,
            &opt.functions,
            &opt.manifest.inputs,
            Some(&[x, yz.results[0]]),
            yz.next_opaque,
            Some(&mut shared_opaques),
        );
        let lhs = xy_z.results[0];
        let rhs = x_yz.results[0];
        let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
            g.equiv(lhs, rhs)
        });
        if eg.equiv(lhs, rhs) {
            ProofVerdict::Proved {
                rules_used: rep.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
                iterations: rep.iterations,
                eclasses: rep.eclasses,
            }
        } else if let Some(reason) = probe_disagreement(
            &eg,
            &opt.structs,
            &opt.structs,
            lhs,
            rhs,
            &[200_000, 200_001, 200_002],
        ) {
            ProofVerdict::Disproved {
                reason: format!("merge(merge(a, b), c) != merge(a, merge(b, c)): {reason}"),
            }
        } else {
            ProofVerdict::Unknown {
                reason: "could not prove associativity within saturation budget".into(),
            }
        }
    };

    Some(ReduceLawsProof {
        commutative,
        associative,
    })
}

/// Lifts a function's top-level SSA body into `eg`, optionally substituting
/// `Op::Arg(i)` with caller-provided e-class ids.
pub(crate) fn lift_function(
    eg: &mut EGraph,
    function: &Function,
    structs: &[StructDef],
    inputs: &[crate::Port],
    args_override: Option<&[Id]>,
    start_opaque: u32,
) -> LiftedFunction {
    lift_function_inner(
        eg,
        function,
        structs,
        &[],
        inputs,
        args_override,
        start_opaque,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn lift_function_with_opaques(
    eg: &mut EGraph,
    function: &Function,
    structs: &[StructDef],
    functions: &[Function],
    inputs: &[crate::Port],
    args_override: Option<&[Id]>,
    start_opaque: u32,
    opaque_table: Option<&mut opaque::OpaqueTable>,
) -> LiftedFunction {
    lift_function_inner(
        eg,
        function,
        structs,
        functions,
        inputs,
        args_override,
        start_opaque,
        opaque_table,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn lift_function_inner(
    eg: &mut EGraph,
    function: &Function,
    structs: &[StructDef],
    functions: &[Function],
    inputs: &[crate::Port],
    args_override: Option<&[Id]>,
    start_opaque: u32,
    mut opaque_table: Option<&mut opaque::OpaqueTable>,
    anchor_failing: bool,
) -> LiftedFunction {
    let mut value_ids: HashMap<ValueId, Id> = HashMap::new();
    let mut opaques = Vec::new();
    let mut next_opaque = start_opaque;

    for inst in &function.body {
        let id = lift_instruction(
            eg,
            inst,
            structs,
            functions,
            inputs,
            args_override,
            &value_ids,
            &mut opaques,
            &mut next_opaque,
            opaque_table.as_deref_mut(),
            anchor_failing,
        );
        value_ids.insert(inst.id, id);
    }

    let results = function.results.iter().map(|r| value_ids[r]).collect();

    LiftedFunction {
        value_ids,
        results,
        opaques,
        next_opaque,
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_instruction(
    eg: &mut EGraph,
    inst: &Instruction,
    structs: &[StructDef],
    functions: &[Function],
    inputs: &[crate::Port],
    args_override: Option<&[Id]>,
    value_ids: &HashMap<ValueId, Id>,
    opaques: &mut Vec<OpaqueAnchor>,
    next_opaque: &mut u32,
    mut opaque_table: Option<&mut opaque::OpaqueTable>,
    anchor_failing: bool,
) -> Id {
    let ty = inst.ty;
    // When rewriting executable IR (`optimize_function`), anchor any
    // potentially-trapping integer arithmetic (`can_fail`: checked signed
    // Add/Sub/Mul/Div/Rem/Neg and Udiv/Urem) as an ordered opaque leaf so
    // E-Graph extraction never drops dead trapping statements, reorders traps,
    // or reassociates checked integer overflow across operand boundaries.
    let must_anchor = anchor_failing && crate::optimize::can_fail(ty, &inst.op);
    if !must_anchor {
        match &inst.op {
            Op::Const(val) => {
                if let Some(id) = lift_const_value(eg, ty, val, structs) {
                    return id;
                }
            }
            Op::Param(i) => return eg.add(ty, ENode::Param(*i)),
            Op::Arg(i) => {
                if let Some(args) = args_override
                    && let Some(&override_id) = args.get(*i as usize)
                {
                    return override_id;
                }
                return eg.add(ty, ENode::Arg(*i));
            }
            Op::Sample(i) => return eg.add(ty, ENode::Sample(*i)),
            Op::Count(i) => return eg.add(ty, ENode::Count(*i)),
            Op::Size(i) => return eg.add(ty, ENode::Size(*i)),
            Op::Coord => return eg.add(ty, ENode::Coord),
            Op::Domain => return eg.add(ty, ENode::Domain),
            Op::Element => return eg.add(ty, ENode::Element),
            Op::Time => return eg.add(ty, ENode::Time),
            Op::Clock => return eg.add(ty, ENode::Clock),
            Op::Lane => return eg.add(ty, ENode::Lane),
            Op::Unary(op, a) => {
                if let Some(&ea) = value_ids.get(a) {
                    return eg.add(ty, ENode::Unary(*op, ea));
                }
            }
            Op::Binary(op, a, b) => {
                if let (Some(&ea), Some(&eb)) = (value_ids.get(a), value_ids.get(b)) {
                    return eg.add(ty, ENode::Binary(*op, ea, eb));
                }
            }
            Op::Intrinsic(intr, args) => {
                let lifted: Option<Vec<Id>> =
                    args.iter().map(|a| value_ids.get(a).copied()).collect();
                if let Some(lifted) = lifted {
                    return eg.add(ty, ENode::Intrinsic(*intr, lifted));
                }
            }
            Op::Construct(parts) => {
                let lifted: Option<Vec<Id>> =
                    parts.iter().map(|p| value_ids.get(p).copied()).collect();
                if let Some(lifted) = lifted {
                    return eg.add(ty, ENode::Construct(lifted));
                }
            }
            Op::Extract(src, idx) => {
                if let Some(&es) = value_ids.get(src) {
                    return eg.add(ty, ENode::Extract(es, *idx));
                }
            }
            Op::Part {
                input,
                at: None,
                path,
            } if !anchor_failing && path.iter().all(|s| matches!(s, crate::Step::Field(_))) => {
                // Lift static field projections of `sample(input)` identically to
                // `Extract(..., k)` so `optimize()`'s `Part`-narrowing stays 100%
                // transparent to equivalence and conservation proofs!
                if let Some(port) = inputs.get(*input as usize) {
                    let mut cur_ty = port.ty.element;
                    let mut cur_id = eg.add(cur_ty, ENode::Sample(*input));
                    let mut ok = true;
                    for step in path {
                        let crate::Step::Field(k) = step else {
                            ok = false;
                            break;
                        };
                        let Some((_, next_ty)) = crate::part_at(structs, cur_ty, *k as usize)
                        else {
                            ok = false;
                            break;
                        };
                        cur_id = eg.add(next_ty, ENode::Extract(cur_id, *k));
                        cur_ty = next_ty;
                    }
                    if ok && cur_ty == ty {
                        return cur_id;
                    }
                }
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                if let Some(table) = opaque_table.as_deref_mut()
                    && let Some(&cond_id) = value_ids.get(condition)
                    && opaque::is_block_pure(then, functions)
                    && opaque::is_block_pure(otherwise, functions)
                {
                    let then_id = lift_block_for_proof(
                        eg,
                        then,
                        structs,
                        functions,
                        inputs,
                        args_override,
                        value_ids,
                        opaques,
                        next_opaque,
                        table,
                    );
                    let else_id = lift_block_for_proof(
                        eg,
                        otherwise,
                        structs,
                        functions,
                        inputs,
                        args_override,
                        value_ids,
                        opaques,
                        next_opaque,
                        table,
                    );
                    return eg.add(ty, ENode::If(cond_id, then_id, else_id));
                }
            }
            _ => {}
        }
    }

    // Anything side-effecting, control-flow (`If`/`Match`/`Loop`/`Each`),
    // `Call`, `At`, `Part`, `Put`, `Emit`, or matrix const stays anchored as an
    // opaque leaf preserving exact execution order! When lifting two modules
    // into a shared E-Graph for equivalence proofs, identical pure opaque
    // computations reuse the same opaque id.
    let oid = opaque_table
        .and_then(|table| table.intern(eg, inst, structs, functions, value_ids, next_opaque))
        .unwrap_or_else(|| {
            let fresh = *next_opaque;
            *next_opaque += 1;
            fresh
        });
    let mut operand_classes = HashMap::new();
    inst.op.for_each_operand(|v| {
        if let Some(&cid) = value_ids.get(&v) {
            operand_classes.insert(v, cid);
        }
    });
    opaques.push(OpaqueAnchor {
        opaque_id: oid,
        orig_id: inst.id,
        ty,
        op: inst.op.clone(),
        operand_classes,
    });
    eg.add(ty, ENode::Opaque(oid))
}

#[allow(clippy::too_many_arguments)]
fn lift_block_for_proof(
    eg: &mut EGraph,
    block: &crate::Block,
    structs: &[StructDef],
    functions: &[Function],
    inputs: &[crate::Port],
    args_override: Option<&[Id]>,
    outer_values: &HashMap<ValueId, Id>,
    opaques: &mut Vec<OpaqueAnchor>,
    next_opaque: &mut u32,
    table: &mut opaque::OpaqueTable,
) -> Id {
    let mut scope = outer_values.clone();
    for inst in &block.body {
        let id = lift_instruction(
            eg,
            inst,
            structs,
            functions,
            inputs,
            args_override,
            &scope,
            opaques,
            next_opaque,
            Some(table),
            false,
        );
        scope.insert(inst.id, id);
    }
    scope[&block.result]
}

fn lift_const_value(eg: &mut EGraph, ty: Type, val: &Value, structs: &[StructDef]) -> Option<Id> {
    match val {
        Value::Float(v) => Some(eg.add(Type::Float, ENode::Const(ConstVal::Float(v.to_bits())))),
        Value::Double(v) => Some(eg.add(Type::Double, ENode::Const(ConstVal::Double(v.to_bits())))),
        Value::Int(v) => Some(eg.add(Type::Int, ENode::Const(ConstVal::Int(*v)))),
        Value::Long(v) => Some(eg.add(Type::Long, ENode::Const(ConstVal::Long(*v)))),
        Value::Bool(v) => Some(eg.add(Type::Bool, ENode::Const(ConstVal::Bool(*v)))),
        Value::Vec2(arr) => {
            let parts = arr
                .iter()
                .map(|x| eg.add(Type::Float, ENode::Const(ConstVal::Float(x.to_bits()))))
                .collect();
            Some(eg.add(Type::Vec2, ENode::Construct(parts)))
        }
        Value::Vec3(arr) => {
            let parts = arr
                .iter()
                .map(|x| eg.add(Type::Float, ENode::Const(ConstVal::Float(x.to_bits()))))
                .collect();
            Some(eg.add(Type::Vec3, ENode::Construct(parts)))
        }
        Value::Vec4(arr) => {
            let parts = arr
                .iter()
                .map(|x| eg.add(Type::Float, ENode::Const(ConstVal::Float(x.to_bits()))))
                .collect();
            Some(eg.add(Type::Vec4, ENode::Construct(parts)))
        }
        Value::IVec2(arr) => {
            let parts = arr
                .iter()
                .map(|&x| eg.add(Type::Int, ENode::Const(ConstVal::Int(x))))
                .collect();
            Some(eg.add(Type::IVec2, ENode::Construct(parts)))
        }
        Value::IVec3(arr) => {
            let parts = arr
                .iter()
                .map(|&x| eg.add(Type::Int, ENode::Const(ConstVal::Int(x))))
                .collect();
            Some(eg.add(Type::IVec3, ENode::Construct(parts)))
        }
        Value::IVec4(arr) => {
            let parts = arr
                .iter()
                .map(|&x| eg.add(Type::Int, ENode::Const(ConstVal::Int(x))))
                .collect();
            Some(eg.add(Type::IVec4, ENode::Construct(parts)))
        }
        Value::Record(fields) => {
            if let Type::Struct(sidx) = ty
                && let Some(def) = structs.get(sidx as usize)
                && def.fields.len() == fields.len()
            {
                let mut parts = Vec::with_capacity(fields.len());
                for (fdef, fval) in def.fields.iter().zip(fields) {
                    parts.push(lift_const_value(eg, fdef.ty, fval, structs)?);
                }
                return Some(eg.add(ty, ENode::Construct(parts)));
            }
            None
        }
        _ => None,
    }
}

/// Optimizes a single function's top-level pure DAG via E-Graph saturation
/// while preserving any nested control-flow / opaque blocks intact.
fn optimize_function(
    func: &mut Function,
    structs: &[StructDef],
    inputs: &[crate::Port],
    mode: RewriteMode,
    limits: SaturateLimits,
) -> (SaturationReport, u64, u64, bool) {
    // Only rewrite top-level pure expressions when there are no opaque nested
    // blocks that capture outer SSA `ValueId`s (otherwise keep `func` untouched
    // to preserve nested block scoping invariants cleanly).
    let has_nested_blocks = func.body.iter().any(|i| i.op.any_block(|_| true));
    if has_nested_blocks {
        return (
            SaturationReport {
                saturated: true,
                ..SaturationReport::default()
            },
            0,
            0,
            false,
        );
    }

    let exact = mode == RewriteMode::Exact;
    let mut eg = EGraph::new();
    let lifted = lift_function_inner(&mut eg, func, structs, &[], inputs, None, 0, None, exact);

    // Collect every pure root whose value must be lowered (opaque operands +
    // function results + debug bindings in Exact mode) so baseline and
    // post-saturation DAG costs are compared identically with shared
    // subexpressions charged once.
    let mut roots: Vec<Id> = Vec::with_capacity(
        lifted.results.len()
            + lifted
                .opaques
                .iter()
                .map(|a| a.operand_classes.len())
                .sum::<usize>()
            + if exact { func.bindings.len() } else { 0 },
    );
    for anchor in &lifted.opaques {
        for &op_cid in anchor.operand_classes.values() {
            roots.push(op_cid);
        }
    }
    roots.extend_from_slice(&lifted.results);
    if exact {
        for (orig_vid, _) in &func.bindings {
            if let Some(&cid) = lifted.value_ids.get(orig_vid) {
                roots.push(cid);
            }
        }
    }

    let best_before = eg.best_choices();
    let cost_before = eg.dag_cost(&best_before, &roots);

    let report = saturate(&mut eg, mode, limits);

    let best_after = eg.best_choices();
    let cost_after = eg.dag_cost(&best_after, &roots);

    // Never accept a non-improving rewrite: leaving `func` untouched preserves
    // `Part` narrowing, instruction order, and semantic hash identically.
    if cost_after >= cost_before {
        return (report, cost_before, cost_before, false);
    }

    // Lower extracted minimal-cost expressions back to SSA `Instruction`s with
    // full DAG sharing across all opaque operands and results.
    let mut new_body: Vec<Instruction> = Vec::new();
    let mut next_vid = 0u32;
    let mut opaque_vids: HashMap<u32, ValueId> = HashMap::new();
    let mut lowered_eclass: HashMap<Id, ValueId> = HashMap::new();

    // Emit anchored opaque instructions in original order first (emitting their
    // minimal-cost operands right before each opaque instruction).
    for anchor in &lifted.opaques {
        let mut operand_map: HashMap<ValueId, ValueId> = HashMap::new();
        let mut sorted_ops: Vec<(ValueId, Id)> = anchor
            .operand_classes
            .iter()
            .map(|(&v, &c)| (v, c))
            .collect();
        sorted_ops.sort_by_key(|(v, _)| v.0);
        for (orig_op_vid, op_eclass) in sorted_ops {
            let vid = lower_eclass_with_best(
                &eg,
                &best_after,
                op_eclass,
                &opaque_vids,
                &mut lowered_eclass,
                &mut new_body,
                &mut next_vid,
            );
            operand_map.insert(orig_op_vid, vid);
        }
        let remapped_op = remap_op_operands(&anchor.op, &operand_map);
        let vid = ValueId(next_vid);
        next_vid += 1;
        new_body.push(Instruction {
            id: vid,
            ty: anchor.ty,
            op: remapped_op,
        });
        opaque_vids.insert(anchor.opaque_id, vid);
        let anchor_class = eg.find(lifted.value_ids[&anchor.orig_id]);
        lowered_eclass.insert(anchor_class, vid);
    }

    let mut new_results = Vec::with_capacity(lifted.results.len());
    for &res_class in &lifted.results {
        let vid = lower_eclass_with_best(
            &eg,
            &best_after,
            res_class,
            &opaque_vids,
            &mut lowered_eclass,
            &mut new_body,
            &mut next_vid,
        );
        new_results.push(vid);
    }

    // Remap debug bindings that survived into lowered e-classes (in Exact
    // mode, also lower any binding e-class that was a root so trace names stay
    // intact).
    let mut new_bindings = Vec::new();
    for (orig_vid, name) in &func.bindings {
        if let Some(&cid) = lifted.value_ids.get(orig_vid) {
            let root = eg.find(cid);
            let mapped = if let Some(&existing) = lowered_eclass.get(&root) {
                Some(existing)
            } else if exact {
                Some(lower_eclass_with_best(
                    &eg,
                    &best_after,
                    cid,
                    &opaque_vids,
                    &mut lowered_eclass,
                    &mut new_body,
                    &mut next_vid,
                ))
            } else {
                None
            };
            if let Some(mapped) = mapped {
                new_bindings.push((mapped, name.clone()));
            }
        }
    }

    func.body = new_body;
    func.results = new_results;
    func.bindings = new_bindings;
    (report, cost_before, cost_after, true)
}

fn lower_eclass_with_best(
    eg: &EGraph,
    best: &HashMap<Id, (u64, ENode, Type)>,
    cid: Id,
    opaque_vids: &HashMap<u32, ValueId>,
    lowered: &mut HashMap<Id, ValueId>,
    out: &mut Vec<Instruction>,
    next_vid: &mut u32,
) -> ValueId {
    let root = eg.find(cid);
    if let Some(&vid) = lowered.get(&root) {
        return vid;
    }
    let (_, node, ty) = best.get(&root).expect("reachable eclass has acyclic node");
    let vid = match node {
        ENode::Opaque(oid) => opaque_vids[oid],
        ENode::Const(ConstVal::Float(b)) => emit_inst(
            out,
            next_vid,
            *ty,
            Op::Const(Value::Float(f32::from_bits(*b))),
        ),
        ENode::Const(ConstVal::Double(b)) => emit_inst(
            out,
            next_vid,
            *ty,
            Op::Const(Value::Double(f64::from_bits(*b))),
        ),
        ENode::Const(ConstVal::Int(v)) => emit_inst(out, next_vid, *ty, Op::Const(Value::Int(*v))),
        ENode::Const(ConstVal::Long(v)) => {
            emit_inst(out, next_vid, *ty, Op::Const(Value::Long(*v)))
        }
        ENode::Const(ConstVal::Bool(v)) => {
            emit_inst(out, next_vid, *ty, Op::Const(Value::Bool(*v)))
        }
        ENode::Param(i) => emit_inst(out, next_vid, *ty, Op::Param(*i)),
        ENode::Arg(i) => emit_inst(out, next_vid, *ty, Op::Arg(*i)),
        ENode::Sample(i) => emit_inst(out, next_vid, *ty, Op::Sample(*i)),
        ENode::Count(i) => emit_inst(out, next_vid, *ty, Op::Count(*i)),
        ENode::Size(i) => emit_inst(out, next_vid, *ty, Op::Size(*i)),
        ENode::Coord => emit_inst(out, next_vid, *ty, Op::Coord),
        ENode::Domain => emit_inst(out, next_vid, *ty, Op::Domain),
        ENode::Element => emit_inst(out, next_vid, *ty, Op::Element),
        ENode::Time => emit_inst(out, next_vid, *ty, Op::Time),
        ENode::Clock => emit_inst(out, next_vid, *ty, Op::Clock),
        ENode::Lane => emit_inst(out, next_vid, *ty, Op::Lane),
        ENode::Unary(op, a) => {
            let va = lower_eclass_with_best(eg, best, *a, opaque_vids, lowered, out, next_vid);
            emit_inst(out, next_vid, *ty, Op::Unary(*op, va))
        }
        ENode::Binary(op, a, b) => {
            let va = lower_eclass_with_best(eg, best, *a, opaque_vids, lowered, out, next_vid);
            let vb = lower_eclass_with_best(eg, best, *b, opaque_vids, lowered, out, next_vid);
            emit_inst(out, next_vid, *ty, Op::Binary(*op, va, vb))
        }
        ENode::Intrinsic(intr, args) => {
            let vargs = args
                .iter()
                .map(|&a| lower_eclass_with_best(eg, best, a, opaque_vids, lowered, out, next_vid))
                .collect();
            emit_inst(out, next_vid, *ty, Op::Intrinsic(*intr, vargs))
        }
        ENode::Construct(parts) => {
            let vparts = parts
                .iter()
                .map(|&p| lower_eclass_with_best(eg, best, p, opaque_vids, lowered, out, next_vid))
                .collect();
            emit_inst(out, next_vid, *ty, Op::Construct(vparts))
        }
        ENode::Extract(src, idx) => {
            let vs = lower_eclass_with_best(eg, best, *src, opaque_vids, lowered, out, next_vid);
            emit_inst(out, next_vid, *ty, Op::Extract(vs, *idx))
        }
        ENode::If(..) => unreachable!("ENode::If is only created during proof lifting"),
    };
    lowered.insert(root, vid);
    vid
}

fn emit_inst(out: &mut Vec<Instruction>, next_vid: &mut u32, ty: Type, op: Op) -> ValueId {
    let vid = ValueId(*next_vid);
    *next_vid += 1;
    out.push(Instruction { id: vid, ty, op });
    vid
}

fn remap_op_operands(op: &Op, map: &HashMap<ValueId, ValueId>) -> Op {
    let m = |v: ValueId| map.get(&v).copied().unwrap_or(v);
    match op {
        Op::Unary(u, a) => Op::Unary(*u, m(*a)),
        Op::Binary(b, x, y) => Op::Binary(*b, m(*x), m(*y)),
        Op::Construct(ps) => Op::Construct(ps.iter().map(|&p| m(p)).collect()),
        Op::Extract(s, i) => Op::Extract(m(*s), *i),
        Op::Subscript(a, i) => Op::Subscript(m(*a), m(*i)),
        Op::Call(f, args) => Op::Call(*f, args.iter().map(|&a| m(a)).collect()),
        Op::Intrinsic(intr, args) => Op::Intrinsic(*intr, args.iter().map(|&a| m(a)).collect()),
        Op::At(i, at) => Op::At(*i, m(*at)),
        Op::AtLinear(i, at) => Op::AtLinear(*i, m(*at)),
        Op::AtFiltered {
            input,
            at,
            repeat,
            lod,
            grad,
        } => Op::AtFiltered {
            input: *input,
            at: m(*at),
            repeat: *repeat,
            lod: lod.map(m),
            grad: grad.map(|(dx, dy)| (m(dx), m(dy))),
        },
        Op::Part { input, at, path } => Op::Part {
            input: *input,
            at: at.map(m),
            path: path
                .iter()
                .map(|s| match s {
                    crate::Step::Field(k) => crate::Step::Field(*k),
                    crate::Step::Index(v) => crate::Step::Index(m(*v)),
                })
                .collect(),
        },
        Op::Key(v) => Op::Key(m(*v)),
        Op::Typed(v) => Op::Typed(m(*v)),
        Op::Button(v) => Op::Button(m(*v)),
        Op::Stick(v) => Op::Stick(m(*v)),
        Op::Put(mem, addr, val) => Op::Put(*mem, m(*addr), m(*val)),
        Op::Exchange(val, lane) => Op::Exchange(m(*val), m(*lane)),
        Op::Emit(v) => Op::Emit(m(*v)),
        Op::Spend(v) => Op::Spend(m(*v)),
        Op::Meet(v) => Op::Meet(v.map(m)),
        other => other.clone(),
    }
}

fn count_module_instructions(module: &Module) -> usize {
    module
        .functions
        .iter()
        .chain(std::iter::once(&module.entry))
        .chain(module.merge.iter())
        .chain(module.init.iter())
        .map(Function::slot_count)
        .sum()
}

/// Evaluates extracted expressions of `lhs` and `rhs` on several deterministic
/// concrete test points to produce a fast concrete counterexample when two
/// expressions are genuinely unequal.
///
/// Soundness invariant: if either side references an `ENode::Opaque(id)` that
/// is neither shared by both sides nor listed in `known_independent` (such as
/// distinct symbolic `merge` arguments), returns `None` so callers report
/// [`ProofVerdict::Unknown`] instead of a spurious counterexample.
pub(crate) fn probe_disagreement(
    eg: &EGraph,
    structs_a: &[StructDef],
    structs_b: &[StructDef],
    lhs: Id,
    rhs: Id,
    known_independent: &[u32],
) -> Option<String> {
    let ea = eg.extract(lhs);
    let eb = eg.extract(rhs);
    let opaques_a: BTreeSet<u32> = ea
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            ENode::Opaque(id) => Some(id),
            _ => None,
        })
        .collect();
    let opaques_b: BTreeSet<u32> = eb
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            ENode::Opaque(id) => Some(id),
            _ => None,
        })
        .collect();
    let all_sound = opaques_a
        .symmetric_difference(&opaques_b)
        .all(|id| known_independent.contains(id));
    if !all_sound {
        return None;
    }
    for seed in [1u64, 7, 23, 97, 311] {
        let va = eval_extracted(&ea, structs_a, seed)?;
        let vb = eval_extracted(&eb, structs_b, seed)?;
        if !values_close(&va, &vb) {
            return Some(format!(
                "counterexample at probe #{seed}: lhs = {}, rhs = {}",
                format_probe(&va),
                format_probe(&vb)
            ));
        }
    }
    None
}

#[derive(Clone, Debug)]
enum ProbeVal {
    Float(f64),
    Int(i64),
    Bool(bool),
    Tuple(Vec<ProbeVal>),
}

fn values_close(a: &ProbeVal, b: &ProbeVal) -> bool {
    match (a, b) {
        (ProbeVal::Float(x), ProbeVal::Float(y)) => {
            if !x.is_finite() || !y.is_finite() {
                return false;
            }
            let diff = (x - y).abs();
            let scale = x.abs().max(y.abs()).max(1.0);
            diff <= 1e-4 * scale
        }
        (ProbeVal::Int(x), ProbeVal::Int(y)) => x == y,
        (ProbeVal::Bool(x), ProbeVal::Bool(y)) => x == y,
        (ProbeVal::Tuple(xs), ProbeVal::Tuple(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| values_close(x, y))
        }
        _ => false,
    }
}

fn format_probe(v: &ProbeVal) -> String {
    match v {
        ProbeVal::Float(x) => format!("{x:.6}"),
        ProbeVal::Int(x) => x.to_string(),
        ProbeVal::Bool(b) => b.to_string(),
        ProbeVal::Tuple(xs) => {
            let inner: Vec<String> = xs.iter().map(format_probe).collect();
            format!("({})", inner.join(", "))
        }
    }
}

fn probe_leaf(ty: Type, structs: &[StructDef], key: u64, seed: u64) -> Option<ProbeVal> {
    let h = key
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let frac = ((h >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
    let fval = 0.25 + frac * 3.5; // strictly positive in [0.25, 3.75] so sqrt/log/div stay defined
    let ival = ((h % 19) as i64) + 1;
    match ty {
        Type::Float | Type::Double => Some(ProbeVal::Float(fval)),
        Type::Int | Type::Long => Some(ProbeVal::Int(ival)),
        Type::Bool => Some(ProbeVal::Bool((h & 1) == 1)),
        Type::Vector(s, n) => {
            let lane_ty = Type::Scalar(s);
            let mut parts = Vec::with_capacity(usize::from(n));
            for lane in 0..u64::from(n) {
                parts.push(probe_leaf(
                    lane_ty,
                    structs,
                    key.wrapping_mul(31).wrapping_add(lane + 1),
                    seed,
                )?);
            }
            Some(ProbeVal::Tuple(parts))
        }
        Type::Matrix(s, n) => {
            let col_ty = Type::Vector(s, n);
            let mut parts = Vec::with_capacity(usize::from(n));
            for col in 0..u64::from(n) {
                parts.push(probe_leaf(
                    col_ty,
                    structs,
                    key.wrapping_mul(37).wrapping_add(col + 1),
                    seed,
                )?);
            }
            Some(ProbeVal::Tuple(parts))
        }
        Type::Struct(idx) => {
            let def = structs.get(idx as usize)?;
            let mut parts = Vec::with_capacity(def.fields.len());
            for (fi, field) in def.fields.iter().enumerate() {
                parts.push(probe_leaf(
                    field.ty,
                    structs,
                    key.wrapping_mul(43).wrapping_add(fi as u64 + 1),
                    seed,
                )?);
            }
            Some(ProbeVal::Tuple(parts))
        }
    }
}

fn eval_extracted(expr: &ExtractedExpr, structs: &[StructDef], seed: u64) -> Option<ProbeVal> {
    fn eval_node(
        expr: &ExtractedExpr,
        structs: &[StructDef],
        seed: u64,
        idx: usize,
        memo: &mut [Option<ProbeVal>],
    ) -> Option<ProbeVal> {
        if let Some(cached) = &memo[idx] {
            return Some(cached.clone());
        }
        let node = expr.nodes.get(idx)?;
        let v = match &node.op {
            ENode::Const(ConstVal::Float(b)) => ProbeVal::Float(f64::from(f32::from_bits(*b))),
            ENode::Const(ConstVal::Double(b)) => ProbeVal::Float(f64::from_bits(*b)),
            ENode::Const(ConstVal::Int(x)) => ProbeVal::Int(i64::from(*x)),
            ENode::Const(ConstVal::Long(x)) => ProbeVal::Int(*x),
            ENode::Const(ConstVal::Bool(b)) => ProbeVal::Bool(*b),
            ENode::Param(i) => probe_leaf(node.ty, structs, 1000 + u64::from(*i), seed)?,
            ENode::Arg(i) => probe_leaf(node.ty, structs, 2000 + u64::from(*i), seed)?,
            ENode::Sample(i) => probe_leaf(node.ty, structs, 3000 + u64::from(*i), seed)?,
            ENode::Count(i) => probe_leaf(node.ty, structs, 4000 + u64::from(*i), seed)?,
            ENode::Size(i) => probe_leaf(node.ty, structs, 5000 + u64::from(*i), seed)?,
            ENode::Coord => probe_leaf(node.ty, structs, 6001, seed)?,
            ENode::Domain => probe_leaf(node.ty, structs, 6002, seed)?,
            ENode::Element => probe_leaf(node.ty, structs, 6003, seed)?,
            ENode::Time => probe_leaf(node.ty, structs, 6004, seed)?,
            ENode::Clock => probe_leaf(node.ty, structs, 6005, seed)?,
            ENode::Lane => probe_leaf(node.ty, structs, 6006, seed)?,
            ENode::Opaque(i) => probe_leaf(node.ty, structs, 10_000 + u64::from(*i), seed)?,
            ENode::Unary(op, a) => {
                let va = eval_node(expr, structs, seed, a.0 as usize, memo)?;
                eval_probe_unary(*op, &va)?
            }
            ENode::Binary(op, a, b) => {
                let va = eval_node(expr, structs, seed, a.0 as usize, memo)?;
                let vb = eval_node(expr, structs, seed, b.0 as usize, memo)?;
                eval_probe_binary(*op, &va, &vb)?
            }
            ENode::Intrinsic(intr, args) => {
                let mut av = Vec::with_capacity(args.len());
                for a in args {
                    av.push(eval_node(expr, structs, seed, a.0 as usize, memo)?);
                }
                let refs: Vec<&ProbeVal> = av.iter().collect();
                eval_probe_intrinsic(*intr, &refs)?
            }
            ENode::Construct(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(eval_node(expr, structs, seed, p.0 as usize, memo)?);
                }
                ProbeVal::Tuple(out)
            }
            ENode::Extract(src, idx) => {
                match eval_node(expr, structs, seed, src.0 as usize, memo)? {
                    ProbeVal::Tuple(parts) => parts.get(*idx as usize)?.clone(),
                    _ => return None,
                }
            }
            ENode::If(c, t, e) => match eval_node(expr, structs, seed, c.0 as usize, memo)? {
                ProbeVal::Bool(true) => eval_node(expr, structs, seed, t.0 as usize, memo)?,
                ProbeVal::Bool(false) => eval_node(expr, structs, seed, e.0 as usize, memo)?,
                _ => return None,
            },
        };
        memo[idx] = Some(v.clone());
        Some(v)
    }

    let mut memo = vec![None; expr.nodes.len()];
    eval_node(expr, structs, seed, expr.root.0 as usize, &mut memo)
}

fn eval_probe_unary(op: UnaryOp, a: &ProbeVal) -> Option<ProbeVal> {
    match (op, a) {
        (UnaryOp::Neg, ProbeVal::Float(x)) => Some(ProbeVal::Float(-x)),
        (UnaryOp::Neg, ProbeVal::Int(x)) => x.checked_neg().map(ProbeVal::Int),
        (UnaryOp::Neg, ProbeVal::Tuple(xs)) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(eval_probe_unary(op, x)?);
            }
            Some(ProbeVal::Tuple(out))
        }
        (UnaryOp::Not, ProbeVal::Bool(b)) => Some(ProbeVal::Bool(!b)),
        _ => None,
    }
}

fn eval_probe_binary(op: BinaryOp, a: &ProbeVal, b: &ProbeVal) -> Option<ProbeVal> {
    match (a, b) {
        (ProbeVal::Float(x), ProbeVal::Float(y)) => match op {
            BinaryOp::Add => Some(ProbeVal::Float(x + y)),
            BinaryOp::Sub => Some(ProbeVal::Float(x - y)),
            BinaryOp::Mul => Some(ProbeVal::Float(x * y)),
            BinaryOp::Div if *y != 0.0 => Some(ProbeVal::Float(x / y)),
            BinaryOp::Rem if *y != 0.0 => Some(ProbeVal::Float(x % y)),
            BinaryOp::Less => Some(ProbeVal::Bool(x < y)),
            BinaryOp::LessEqual => Some(ProbeVal::Bool(x <= y)),
            BinaryOp::Greater => Some(ProbeVal::Bool(x > y)),
            BinaryOp::GreaterEqual => Some(ProbeVal::Bool(x >= y)),
            BinaryOp::Equal => Some(ProbeVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ProbeVal::Bool(x != y)),
            _ => None,
        },
        (ProbeVal::Int(x), ProbeVal::Int(y)) => match op {
            BinaryOp::Add => x.checked_add(*y).map(ProbeVal::Int),
            BinaryOp::Sub => x.checked_sub(*y).map(ProbeVal::Int),
            BinaryOp::Mul => x.checked_mul(*y).map(ProbeVal::Int),
            BinaryOp::Div if *y != 0 => x.checked_div(*y).map(ProbeVal::Int),
            BinaryOp::Rem if *y != 0 => x.checked_rem(*y).map(ProbeVal::Int),
            BinaryOp::BitAnd => Some(ProbeVal::Int(x & y)),
            BinaryOp::BitOr => Some(ProbeVal::Int(x | y)),
            BinaryOp::BitXor => Some(ProbeVal::Int(x ^ y)),
            BinaryOp::Less => Some(ProbeVal::Bool(x < y)),
            BinaryOp::LessEqual => Some(ProbeVal::Bool(x <= y)),
            BinaryOp::Greater => Some(ProbeVal::Bool(x > y)),
            BinaryOp::GreaterEqual => Some(ProbeVal::Bool(x >= y)),
            BinaryOp::Equal => Some(ProbeVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ProbeVal::Bool(x != y)),
            _ => None,
        },
        (ProbeVal::Bool(x), ProbeVal::Bool(y)) => match op {
            BinaryOp::And => Some(ProbeVal::Bool(*x && *y)),
            BinaryOp::Or => Some(ProbeVal::Bool(*x || *y)),
            BinaryOp::Equal => Some(ProbeVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ProbeVal::Bool(x != y)),
            _ => None,
        },
        (ProbeVal::Tuple(xs), ProbeVal::Tuple(ys)) if xs.len() == ys.len() => {
            let mut out = Vec::with_capacity(xs.len());
            for (x, y) in xs.iter().zip(ys) {
                out.push(eval_probe_binary(op, x, y)?);
            }
            Some(ProbeVal::Tuple(out))
        }
        (ProbeVal::Tuple(xs), scalar @ (ProbeVal::Float(_) | ProbeVal::Int(_))) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(eval_probe_binary(op, x, scalar)?);
            }
            Some(ProbeVal::Tuple(out))
        }
        (scalar @ (ProbeVal::Float(_) | ProbeVal::Int(_)), ProbeVal::Tuple(ys)) => {
            let mut out = Vec::with_capacity(ys.len());
            for y in ys {
                out.push(eval_probe_binary(op, scalar, y)?);
            }
            Some(ProbeVal::Tuple(out))
        }
        _ => None,
    }
}

fn eval_probe_intrinsic(intr: Intrinsic, args: &[&ProbeVal]) -> Option<ProbeVal> {
    match (intr, args) {
        (Intrinsic::StopGrad, [a]) => Some((*a).clone()),
        (Intrinsic::ToFloat, [ProbeVal::Int(x)]) => Some(ProbeVal::Float(*x as f64)),
        (Intrinsic::ToFloat, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(*x)),
        (Intrinsic::ToInt, [ProbeVal::Float(x)]) => Some(ProbeVal::Int(*x as i64)),
        (Intrinsic::ToInt, [ProbeVal::Int(x)]) => Some(ProbeVal::Int(*x)),
        (Intrinsic::ToDouble, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(*x)),
        (Intrinsic::ToDouble, [ProbeVal::Int(x)]) => Some(ProbeVal::Float(*x as f64)),
        (Intrinsic::ToLong, [ProbeVal::Int(x)]) => Some(ProbeVal::Int(*x)),
        (Intrinsic::ToLong, [ProbeVal::Float(x)]) => Some(ProbeVal::Int(*x as i64)),
        // Componentwise vector evaluation for elementwise intrinsics (with scalar broadcast).
        (_, args) if args.iter().any(|a| matches!(a, ProbeVal::Tuple(_))) => {
            let len = args.iter().find_map(|a| match a {
                ProbeVal::Tuple(xs) => Some(xs.len()),
                _ => None,
            })?;
            let mut out = Vec::with_capacity(len);
            let mut lane_args: Vec<&ProbeVal> = Vec::with_capacity(args.len());
            for i in 0..len {
                lane_args.clear();
                for a in args {
                    match a {
                        ProbeVal::Tuple(xs) if xs.len() == len => lane_args.push(&xs[i]),
                        ProbeVal::Tuple(_) => return None,
                        scalar => lane_args.push(scalar),
                    }
                }
                out.push(eval_probe_intrinsic(intr, &lane_args)?);
            }
            Some(ProbeVal::Tuple(out))
        }
        (Intrinsic::Sin, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.sin())),
        (Intrinsic::Cos, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.cos())),
        (Intrinsic::Exp, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.exp())),
        (Intrinsic::Log, [ProbeVal::Float(x)]) if *x > 0.0 => Some(ProbeVal::Float(x.ln())),
        (Intrinsic::Sqrt, [ProbeVal::Float(x)]) if *x >= 0.0 => Some(ProbeVal::Float(x.sqrt())),
        (Intrinsic::Abs, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.abs())),
        (Intrinsic::Abs, [ProbeVal::Int(x)]) => x.checked_abs().map(ProbeVal::Int),
        (Intrinsic::Min, [ProbeVal::Float(a), ProbeVal::Float(b)]) => {
            Some(ProbeVal::Float(a.min(*b)))
        }
        (Intrinsic::Max, [ProbeVal::Float(a), ProbeVal::Float(b)]) => {
            Some(ProbeVal::Float(a.max(*b)))
        }
        (Intrinsic::Min, [ProbeVal::Int(a), ProbeVal::Int(b)]) => Some(ProbeVal::Int(*a.min(b))),
        (Intrinsic::Max, [ProbeVal::Int(a), ProbeVal::Int(b)]) => Some(ProbeVal::Int(*a.max(b))),
        (Intrinsic::Fma, [ProbeVal::Float(a), ProbeVal::Float(b), ProbeVal::Float(c)]) => {
            Some(ProbeVal::Float(a.mul_add(*b, *c)))
        }
        (Intrinsic::Mix, [ProbeVal::Float(a), ProbeVal::Float(b), ProbeVal::Float(t)]) => {
            Some(ProbeVal::Float(a + (b - a) * t))
        }
        (Intrinsic::Pow, [ProbeVal::Float(a), ProbeVal::Float(b)]) => {
            Some(ProbeVal::Float(a.powf(*b)))
        }
        (Intrinsic::Clamp, [ProbeVal::Float(x), ProbeVal::Float(lo), ProbeVal::Float(hi)]) => {
            Some(ProbeVal::Float(x.max(*lo).min(*hi)))
        }
        (Intrinsic::Floor, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.floor())),
        (Intrinsic::Ceil, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.ceil())),
        (Intrinsic::Round, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.round())),
        (Intrinsic::Trunc, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x.trunc())),
        (Intrinsic::Fract, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(x - x.floor())),
        (Intrinsic::Step, [ProbeVal::Float(edge), ProbeVal::Float(x)]) => {
            Some(ProbeVal::Float(if *x < *edge { 0.0 } else { 1.0 }))
        }
        (Intrinsic::Sign, [ProbeVal::Float(x)]) => Some(ProbeVal::Float(if *x > 0.0 {
            1.0
        } else if *x < 0.0 {
            -1.0
        } else {
            0.0
        })),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Capabilities, Capability, DEFAULT_BUDGET, KernelId, Manifest, Param, Port, PortType,
        Scalar, Schema, Shape,
    };

    #[test]
    fn egraph_proves_pythagorean_trig_and_factoring_equivalence() {
        // Prove: sin(x)*sin(x) + cos(x)*cos(x) + a*b + a*c == 1.0 + a*(b + c)
        let mut eg = EGraph::new();
        let x = eg.add(Type::Float, ENode::Param(0));
        let a = eg.add(Type::Float, ENode::Param(1));
        let b = eg.add(Type::Float, ENode::Param(2));
        let c = eg.add(Type::Float, ENode::Param(3));

        let sx = eg.add(Type::Float, ENode::Intrinsic(Intrinsic::Sin, vec![x]));
        let cx = eg.add(Type::Float, ENode::Intrinsic(Intrinsic::Cos, vec![x]));
        let s2 = eg.add(Type::Float, ENode::Binary(BinaryOp::Mul, sx, sx));
        let c2 = eg.add(Type::Float, ENode::Binary(BinaryOp::Mul, cx, cx));
        let ab = eg.add(Type::Float, ENode::Binary(BinaryOp::Mul, a, b));
        let ac = eg.add(Type::Float, ENode::Binary(BinaryOp::Mul, a, c));
        let t1 = eg.add(Type::Float, ENode::Binary(BinaryOp::Add, s2, ab));
        let t2 = eg.add(Type::Float, ENode::Binary(BinaryOp::Add, t1, c2));
        let lhs = eg.add(Type::Float, ENode::Binary(BinaryOp::Add, t2, ac));

        let one = eg.add(Type::Float, ENode::Const(ConstVal::Float(1.0f32.to_bits())));
        let bc = eg.add(Type::Float, ENode::Binary(BinaryOp::Add, b, c));
        let abc = eg.add(Type::Float, ENode::Binary(BinaryOp::Mul, a, bc));
        let rhs = eg.add(Type::Float, ENode::Binary(BinaryOp::Add, one, abc));

        let before = eg.extract(lhs);
        let rep = saturate(&mut eg, RewriteMode::Algebraic, SaturateLimits::default());
        assert!(
            eg.equiv(lhs, rhs),
            "E-Graph must prove sin(x)^2 + a*b + cos(x)^2 + a*c == 1 + a*(b+c); report={rep:?}"
        );
        let after = eg.extract(lhs);
        assert!(
            after.cost < before.cost,
            "extracted cost must drop dramatically: before={}, after={}",
            before.cost,
            after.cost
        );
    }

    #[test]
    fn egraph_proves_reduce_commutativity_and_associativity_and_catches_non_assoc() {
        let make_reduce = |op: BinaryOp| -> Validated {
            let mut requires = Capabilities::default();
            requires.insert(Capability::FieldRead);
            requires.insert(Capability::FieldWrite);
            validate(Module {
                manifest: Manifest {
                    id: "test.red@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Reduce,
                    requires,
                    inputs: vec![Port {
                        name: "xs".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    params: vec![],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body: vec![Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Sample(0),
                    }],
                    results: vec![ValueId(0)],
                    bindings: vec![],
                },
                merge: Some(Function {
                    name: "merge".into(),
                    args: vec![Type::Float, Type::Float],
                    body: vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Float,
                            op: Op::Arg(0),
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: Type::Float,
                            op: Op::Arg(1),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Binary(op, ValueId(0), ValueId(1)),
                        },
                    ],
                    results: vec![ValueId(2)],
                    bindings: vec![],
                }),
                init: None,
            })
            .unwrap()
        };

        let add_laws = prove_reduce_laws(&make_reduce(BinaryOp::Add), SaturateLimits::default())
            .expect("reduce proof");
        assert!(add_laws.commutative.is_proved(), "{add_laws:?}");
        assert!(add_laws.associative.is_proved(), "{add_laws:?}");

        let sub_laws = prove_reduce_laws(&make_reduce(BinaryOp::Sub), SaturateLimits::default())
            .expect("reduce proof");
        assert!(sub_laws.commutative.is_disproved(), "{sub_laws:?}");
        assert!(sub_laws.associative.is_disproved(), "{sub_laws:?}");
    }

    #[test]
    fn egraph_optimizes_module_and_proves_equivalent_to_original() {
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldWrite);
        let mk_mod = |body: Vec<Instruction>, result: ValueId| -> Validated {
            validate(Module {
                manifest: Manifest {
                    id: "test.opt@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires,
                    inputs: vec![],
                    params: vec![
                        Param {
                            name: "x".into(),
                            ty: Type::Float,
                            default: Value::Float(1.0),
                        },
                        Param {
                            name: "a".into(),
                            ty: Type::Float,
                            default: Value::Float(2.0),
                        },
                    ],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body,
                    results: vec![result],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap()
        };

        // sin(x)^2 + cos(x)^2 + a * 1.0 + (x - x)
        let original = mk_mod(
            vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Param(1),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Sin, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(2), ValueId(2)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Cos, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(4), ValueId(4)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(5)),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(7)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Sub, ValueId(0), ValueId(0)),
                },
                Instruction {
                    id: ValueId(10),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(6), ValueId(8)),
                },
                Instruction {
                    id: ValueId(11),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(10), ValueId(9)),
                },
            ],
            ValueId(11),
        );

        let opt =
            optimize_with_egraph(&original, RewriteMode::Algebraic, SaturateLimits::default())
                .expect("egraph optimize");
        assert!(
            opt.instructions_after < opt.instructions_before,
            "expected instruction reduction: before={}, after={}",
            opt.instructions_before,
            opt.instructions_after
        );
        assert!(opt.cost_after < opt.cost_before);

        // Prove the optimized module is algebraically equivalent to the original!
        let eq = prove_equivalent(&original, &opt.module, SaturateLimits::default());
        assert!(
            eq.verdict.is_proved(),
            "expected proved equivalence: {eq:?}"
        );
    }

    #[test]
    fn prove_equivalent_unifies_shared_opaques_and_returns_unknown_for_unshared_opaques() {
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldWrite);
        let mk = |body: Vec<Instruction>, result: ValueId| -> Validated {
            validate(Module {
                manifest: Manifest {
                    id: "test.opaque@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires,
                    inputs: vec![],
                    params: vec![
                        Param {
                            name: "x".into(),
                            ty: Type::Float,
                            default: Value::Float(1.0),
                        },
                        Param {
                            name: "y".into(),
                            ty: Type::Float,
                            default: Value::Float(2.0),
                        },
                        Param {
                            name: "flag".into(),
                            ty: Type::Bool,
                            default: Value::Bool(true),
                        },
                    ],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body,
                    results: vec![result],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap()
        };

        // Shared opaque: `let a = loop 4 init x { carried + 1.0 }; let b = if flag { y * 2.0 } else { y };`
        let make_with_combine = |loop_step: f32, combine: BinaryOp, swap: bool| -> Validated {
            let body = vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Param(1),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Bool,
                    op: Op::Param(2),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Loop {
                        count: 4,
                        bound: None,
                        init: ValueId(0),
                        until: None,
                        body: crate::Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(4),
                                    ty: Type::Float,
                                    op: Op::Carried,
                                },
                                Instruction {
                                    id: ValueId(5),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(loop_step)),
                                },
                                Instruction {
                                    id: ValueId(6),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Add, ValueId(4), ValueId(5)),
                                },
                            ],
                            result: ValueId(6),
                        },
                    },
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::If {
                        condition: ValueId(2),
                        then: crate::Block {
                            body: vec![
                                Instruction {
                                    id: ValueId(8),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(2.0)),
                                },
                                Instruction {
                                    id: ValueId(9),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(8)),
                                },
                            ],
                            result: ValueId(9),
                        },
                        otherwise: crate::Block {
                            body: vec![],
                            result: ValueId(1),
                        },
                    },
                },
                Instruction {
                    id: ValueId(10),
                    ty: Type::Float,
                    op: Op::Binary(
                        combine,
                        if swap { ValueId(7) } else { ValueId(3) },
                        if swap { ValueId(3) } else { ValueId(7) },
                    ),
                },
            ];
            mk(body, ValueId(10))
        };

        // 1. Identical opaque loop + if with commuted final addition -> Proved!
        let m_ab = make_with_combine(1.0, BinaryOp::Add, false);
        let m_ba = make_with_combine(1.0, BinaryOp::Add, true);
        let eq_proved = prove_equivalent(&m_ab, &m_ba, SaturateLimits::default());
        assert!(
            eq_proved.verdict.is_proved(),
            "commuted addition over shared opaque loop/if must be Proved: {eq_proved:?}"
        );

        // 2. Same shared opaques with genuinely different algebra (+ vs -) -> Disproved!
        let m_sub = make_with_combine(1.0, BinaryOp::Sub, false);
        let eq_disproved = prove_equivalent(&m_ab, &m_sub, SaturateLimits::default());
        assert!(
            eq_disproved.verdict.is_disproved(),
            "a + b vs a - b over shared opaques must be Disproved: {eq_disproved:?}"
        );

        // 3. Differing unlifted loop bodies (unshared opaque) -> Unknown (NEVER spurious Disproved!).
        let m_other_loop = make_with_combine(2.0, BinaryOp::Add, false);
        let eq_unknown = prove_equivalent(&m_ab, &m_other_loop, SaturateLimits::default());
        assert!(
            matches!(eq_unknown.verdict, ProofVerdict::Unknown { .. }),
            "unshared opaque loop blocks must report Unknown, not spurious Disproved: {eq_unknown:?}"
        );

        // 4. Symbolic equality invariant comparing an unlifted `if` output to a pure expression -> Unknown!
        let cert = crate::proof::prove_module(
            &m_ab,
            &crate::proof::ProofAssumptions::default(),
            &["out == x + y".to_owned()],
            SaturateLimits::default(),
        );
        assert!(
            matches!(cert.invariants[0].verdict, ProofVerdict::Unknown { .. }),
            "equality invariant involving unshared opaque must be Unknown, not Disproved: {:?}",
            cert.invariants[0]
        );
    }

    #[test]
    fn egraph_exact_optimize_preserves_dead_trapping_integer_ops() {
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldWrite);
        let module = validate(Module {
            manifest: Manifest {
                id: "test.dead_div@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![],
                params: vec![Param {
                    name: "n".into(),
                    ty: Type::Int,
                    default: Value::Int(0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Int,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Int]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(1)),
                    },
                    // Dead integer division by param `n` — MUST NOT be dropped!
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Int,
                        op: Op::Binary(BinaryOp::Div, ValueId(1), ValueId(0)),
                    },
                    // Redundant pure expression whose cost drops (`abs(abs(n)) -> abs(n)`),
                    // forcing `optimize_function` to actually emit rewritten IR.
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Int,
                        op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(0)]),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Int,
                        op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(3)]),
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let res = optimize_with_egraph(&module, RewriteMode::Exact, SaturateLimits::default())
            .expect("exact egraph optimize");
        assert!(
            res.module
                .entry
                .body
                .iter()
                .any(|i| matches!(i.op, Op::Binary(BinaryOp::Div, _, _))),
            "dead trapping integer division must survive Exact E-Graph optimization: {:?}",
            res.module.entry.body
        );
    }
}
