//! Proof-carrying Kernel verification, E-Graph equivalence proving, and
//! cost-guided E-Graph optimization with optional atomic hot-swap on a live
//! [`Session`].

use entelechy_ir::IrHash;
use entelechy_ir::egraph::{
    EquivalenceResult, RewriteMode, SaturateLimits, optimize_with_egraph, prove_equivalent,
};
use entelechy_ir::proof::{ProofAssumptions, ProofCertificate, prove_module};
use entelechy_kernel::{Expect, Generation, KernelId};

use super::Session;

/// Result of E-Graph equality-saturation optimization on a live Kernel,
/// optionally hot-swapped atomically into the running [`Session`].
#[derive(Clone, Debug)]
pub struct EGraphOptimizeOutcome {
    /// Kernel identifier optimized.
    pub kernel: KernelId,
    /// Rewrite regime used (`Exact` or `Algebraic`).
    pub mode: RewriteMode,
    /// Whether the E-Graph produced a semantically/structurally distinct module.
    pub changed: bool,
    /// Whether the optimized module was atomically hot-swapped into the live runtime.
    pub applied: bool,
    /// Semantic hash before optimization.
    pub semantic_hash_before: IrHash,
    /// Semantic hash after optimization.
    pub semantic_hash_after: IrHash,
    /// Live generation before optimization.
    pub generation_before: Generation,
    /// Live generation after optimization (equals `generation_before` if not applied).
    pub generation_after: Generation,
    /// Instruction count before optimization.
    pub instructions_before: usize,
    /// Instruction count after optimization.
    pub instructions_after: usize,
    /// Rewrite rules that fired during saturation.
    pub rules_fired: Vec<&'static str>,
    /// Saturation iterations run.
    pub iterations: usize,
    /// Final e-class count.
    pub eclasses: usize,
    /// Formal equivalence proof between the original and optimized IR.
    pub equivalence: EquivalenceResult,
}

impl Session {
    /// Runs compile-time proof-carrying static analysis and symbolic invariant
    /// verification on a published Kernel in this session.
    pub fn prove_kernel(
        &self,
        id: &KernelId,
        assumptions: &ProofAssumptions,
        invariants: &[String],
        limits: SaturateLimits,
    ) -> Result<ProofCertificate, String> {
        let version = self
            .runtime
            .kernel(id)
            .ok_or_else(|| format!("kernel `{id}` is not published in this session"))?;
        let module = version
            .module()
            .ok_or_else(|| format!("kernel `{id}` has no IR module to prove"))?;
        Ok(prove_module(module, assumptions, invariants, limits))
    }

    /// Formally proves mathematical equivalence between two published Kernels
    /// via E-Graph equality saturation, returning a concrete counterexample
    /// when they disagree.
    pub fn prove_equivalent_kernels(
        &self,
        a: &KernelId,
        b: &KernelId,
        limits: SaturateLimits,
    ) -> Result<EquivalenceResult, String> {
        let va = self
            .runtime
            .kernel(a)
            .ok_or_else(|| format!("kernel `{a}` is not published in this session"))?;
        let vb = self
            .runtime
            .kernel(b)
            .ok_or_else(|| format!("kernel `{b}` is not published in this session"))?;
        let ma = va
            .module()
            .ok_or_else(|| format!("kernel `{a}` has no IR module to compare"))?;
        let mb = vb
            .module()
            .ok_or_else(|| format!("kernel `{b}` has no IR module to compare"))?;
        Ok(prove_equivalent(ma, mb, limits))
    }

    /// Compiles `candidate_source` (without publishing it) and proves whether
    /// it is mathematically equivalent to the currently published `id`.
    #[cfg(feature = "documents")]
    pub fn prove_equivalent_source(
        &self,
        id: &KernelId,
        candidate_source: &str,
        limits: SaturateLimits,
    ) -> Result<EquivalenceResult, String> {
        let va = self
            .runtime
            .kernel(id)
            .ok_or_else(|| format!("kernel `{id}` is not published in this session"))?;
        let ma = va
            .module()
            .ok_or_else(|| format!("kernel `{id}` has no IR module to compare"))?;
        let candidate = match &self.world.backing {
            super::Backing::Documents(docs) => docs
                .scene
                .compile_source_for(candidate_source, &docs.kernels, docs.kernels.owner(id))
                .map_err(|e| format!("failed to compile candidate source: {e}"))?,
            super::Backing::Bundled(_) => entelechy_compiler::compile(candidate_source)
                .map_err(|e| format!("failed to compile candidate source: {e}"))?,
        };
        Ok(prove_equivalent(ma, &candidate, limits))
    }

    /// Optimizes a published Kernel via E-Graph equality saturation and
    /// cost-guided extraction, formally proves equivalence to the original, and
    /// when `apply` is `true` atomically hot-swaps the faster IR into the live
    /// runtime without stopping the world.
    pub fn optimize_kernel_egraph(
        &mut self,
        id: &KernelId,
        mode: RewriteMode,
        limits: SaturateLimits,
        apply: bool,
    ) -> Result<EGraphOptimizeOutcome, String> {
        let version = self
            .runtime
            .kernel(id)
            .ok_or_else(|| format!("kernel `{id}` is not published in this session"))?;
        let module = version
            .module()
            .ok_or_else(|| format!("kernel `{id}` has no IR module to optimize"))?;
        let hash_before = module.semantic_hash();
        let gen_before = version.generation();

        let opt = optimize_with_egraph(module, mode, limits)
            .map_err(|e| format!("e-graph optimization produced invalid IR: {e}"))?;
        let improved =
            opt.cost_after < opt.cost_before || opt.instructions_after < opt.instructions_before;
        let (out_module, instructions_after) = if improved {
            (opt.module, opt.instructions_after)
        } else {
            (module.clone(), opt.instructions_before)
        };
        let hash_after = out_module.semantic_hash();
        let changed = improved && hash_after != hash_before;
        let equivalence = prove_equivalent(module, &out_module, limits);

        let mut applied = false;
        let mut gen_after = gen_before;
        if apply && changed && equivalence.verdict.is_proved() {
            let source = version.source().to_owned();
            let candidate = self
                .runtime
                .prepare_module(out_module, &source)
                .map_err(|e| format!("failed to prepare e-graph optimized kernel `{id}`: {e}"))?;
            let published = self
                .runtime
                .publish(candidate, Expect::Any)
                .map_err(|e| format!("failed to hot-swap e-graph optimized kernel `{id}`: {e}"))?;
            gen_after = published.generation();
            applied = true;
        }

        Ok(EGraphOptimizeOutcome {
            kernel: id.clone(),
            mode,
            changed,
            applied,
            semantic_hash_before: hash_before,
            semantic_hash_after: hash_after,
            generation_before: gen_before,
            generation_after: gen_after,
            instructions_before: opt.instructions_before,
            instructions_after,
            rules_fired: opt.report.rules_fired,
            iterations: opt.report.iterations,
            eclasses: opt.report.eclasses,
            equivalence,
        })
    }
}
