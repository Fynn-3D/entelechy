//! Pure compile-time IR proof certification and independent re-verification for
//! Post-Quantum Entelechy World Capsules (`.entc`).
//!
//! Runs `entelechy_ir::proof::prove_module` (path-sensitive interval abstract
//! interpretation, division-by-zero checking, finiteness soundness, and
//! `Mode::Reduce` commutativity/associativity proofs) with zero external
//! dependencies, zero backend coupling, and zero IO.

use std::collections::BTreeMap;

use entelechy_ir::egraph::{ProofVerdict, SaturateLimits};
use entelechy_ir::proof::{OutputBound, ProofAssumptions, ProofCertificate, prove_module};
use entelechy_ir::{Module, Sha256, Validated};

use crate::bundle::Bundle;
use crate::codec::CapsuleProof;
use crate::hash::hash_str;

/// Proof kind tag for automatically derived and independently re-verified
/// compile-time IR interval/finiteness/reduction certificates.
pub const IR_PROOF_KIND: &str = "ir-interval-certificate";

/// Maximum number of finite output ports summarized inline in a proof's
/// human-readable `summary` string.
const MAX_SUMMARY_PORTS: usize = 3;

/// Derives a canonical, machine-checkable [`CapsuleProof`] certificate for one
/// already-validated IR module.
pub fn certify_module_proof(module: &Validated) -> CapsuleProof {
    let cert = prove_module(
        module,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    let kernel_id = cert.kernel.to_string();
    let summary = format_certificate_summary(&cert);
    let digest = proof_digest(&kernel_id, cert.semantic_hash.as_bytes(), &summary);
    CapsuleProof {
        kernel_id,
        kind: IR_PROOF_KIND.to_owned(),
        summary,
        digest,
    }
}

/// Derives canonical [`CapsuleProof`] certificates for every IR module in
/// `bundle`, ordered by canonical `"name@version"` Kernel identifier.
pub fn certify_bundle_proofs(bundle: &Bundle) -> Result<Vec<CapsuleProof>, String> {
    let mut modules_sorted: Vec<&Module> = bundle.modules.iter().collect();
    modules_sorted.sort_by(|a, b| a.manifest.id.to_string().cmp(&b.manifest.id.to_string()));

    let mut proofs = Vec::with_capacity(modules_sorted.len());
    for module in modules_sorted {
        let validated = entelechy_ir::validate(module.clone()).map_err(|e| {
            format!(
                "capsule IR proof validation failed for `{}`: {e}",
                module.manifest.id
            )
        })?;
        proofs.push(certify_module_proof(&validated));
    }
    Ok(proofs)
}

/// Independently verifies every [`CapsuleProof`] attached to a capsule against
/// its decoded [`Bundle`]:
/// 1. Every proof's `kernel_id` must name a module actually present in `bundle`.
/// 2. Every [`IR_PROOF_KIND`] proof is independently re-derived from the
///    decoded IR module and must match both `summary` and `digest` bit-for-bit,
///    so even a valid PQ signature from a malicious author cannot forge a false
///    mathematical safety claim.
///
/// Returns the number of independently re-verified [`IR_PROOF_KIND`] certificates.
pub fn verify_bundle_proofs(bundle: &Bundle, proofs: &[CapsuleProof]) -> Result<usize, String> {
    if proofs.is_empty() {
        return Ok(0);
    }
    let mut by_id: BTreeMap<String, &Module> = BTreeMap::new();
    for module in &bundle.modules {
        by_id.insert(module.manifest.id.to_string(), module);
    }

    let mut verified_ir = 0usize;
    for proof in proofs {
        let Some(module) = by_id.get(&proof.kernel_id) else {
            return Err(format!(
                "capsule proof references unknown Kernel `{}`",
                proof.kernel_id
            ));
        };
        if proof.kind == IR_PROOF_KIND {
            let validated = entelechy_ir::validate((*module).clone()).map_err(|e| {
                format!(
                    "capsule IR proof validation failed for `{}`: {e}",
                    proof.kernel_id
                )
            })?;
            let expected = certify_module_proof(&validated);
            if proof.summary != expected.summary || proof.digest != expected.digest {
                return Err(format!(
                    "capsule proof certificate for `{}` does not match verified IR proof (claimed `{}`, verified `{}`)",
                    proof.kernel_id, proof.summary, expected.summary
                ));
            }
            verified_ir += 1;
        }
    }
    Ok(verified_ir)
}

fn proof_digest(kernel_id: &str, semantic_hash: &[u8; 32], summary: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"entelechy.proof.v1\0");
    hash_str(&mut h, kernel_id);
    h.update(semantic_hash);
    hash_str(&mut h, IR_PROOF_KIND);
    hash_str(&mut h, summary);
    h.finalize()
}

fn format_certificate_summary(cert: &ProofCertificate) -> String {
    let mut parts = Vec::with_capacity(4);

    let div = match &cert.no_div_zero {
        ProofVerdict::Proved { .. } => {
            if cert.div_sites_checked > 0 {
                format!("div_zero=proved({} sites)", cert.div_sites_checked)
            } else {
                "div_zero=proved".to_owned()
            }
        }
        ProofVerdict::Disproved { .. } => "div_zero=disproved".to_owned(),
        ProofVerdict::Unknown { .. } => "div_zero=unknown".to_owned(),
    };
    parts.push(div);

    let fin = match &cert.finite_output {
        ProofVerdict::Proved { .. } => "finite=proved",
        ProofVerdict::Disproved { .. } => "finite=disproved",
        ProofVerdict::Unknown { .. } => "finite=unknown",
    };
    parts.push(fin.to_owned());

    if let Some(laws) = &cert.reduce_laws {
        parts.push(format!(
            "reduce=comm:{},assoc:{}",
            verdict_tag(&laws.commutative),
            verdict_tag(&laws.associative)
        ));
    }

    let bounds: Vec<String> = cert
        .output_bounds
        .iter()
        .filter(|b| b.finite && !b.scalars.is_empty())
        .take(MAX_SUMMARY_PORTS)
        .filter_map(format_output_bound)
        .collect();
    if !bounds.is_empty() {
        parts.push(format!("bounds={}", bounds.join(",")));
    }

    parts.join("; ")
}

fn verdict_tag(v: &ProofVerdict) -> &'static str {
    match v {
        ProofVerdict::Proved { .. } => "proved",
        ProofVerdict::Disproved { .. } => "disproved",
        ProofVerdict::Unknown { .. } => "unknown",
    }
}

fn format_output_bound(bound: &OutputBound) -> Option<String> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for s in &bound.scalars {
        if !s.interval.is_finite() {
            return None;
        }
        lo = lo.min(s.interval.lo);
        hi = hi.max(s.interval.hi);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    Some(format!("{}:[{},{}]", bound.port, fmt_num(lo), fmt_num(hi)))
}

fn fmt_num(x: f64) -> String {
    // Normalize -0.0 to 0 and format compactly with deterministic rounding.
    let v = if x == 0.0 { 0.0 } else { x };
    if v.fract() == 0.0 && v.abs() < 1e12 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.4}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}
