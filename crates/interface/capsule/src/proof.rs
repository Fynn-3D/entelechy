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
/// 2. Every [`IR_PROOF_KIND`] proof's `digest` must bind `kernel_id`, the
///    module's semantic hash, and `summary`, and the independently re-derived
///    IR proof certificate must mathematically entail every safety claim and
///    output interval bound asserted in `summary`.
///
/// Exact matches pass immediately; conservative summaries signed by an earlier
/// prover pass when the verifier proves strictly stronger safety or tighter
/// bounds, while forged or stronger-than-verified claims are always rejected.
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
            let cert = prove_module(
                &validated,
                &ProofAssumptions::default(),
                &[],
                SaturateLimits::default(),
            );
            let expected_summary = format_certificate_summary(&cert);
            let expected_digest = proof_digest(
                &proof.kernel_id,
                cert.semantic_hash.as_bytes(),
                &proof.summary,
            );
            if proof.digest != expected_digest {
                return Err(format!(
                    "capsule proof certificate for `{}` does not match verified IR proof (claimed `{}`, verified `{}`)",
                    proof.kernel_id, proof.summary, expected_summary
                ));
            }
            if proof.summary != expected_summary && !verified_entails_claimed(&cert, &proof.summary)
            {
                return Err(format!(
                    "capsule proof certificate for `{}` does not match verified IR proof (claimed `{}`, verified `{}`)",
                    proof.kernel_id, proof.summary, expected_summary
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

/// Returns `true` iff every claim in `claimed_summary` is well-formed and
/// mathematically entailed by `verified`:
/// - `unknown` claims make no safety assertion and are entailed by any verdict;
/// - `proved` / `proved(N sites)` claims require `verified` to prove the same
///   universal property (matching zero vs non-zero division-site presence; exact
///   dynamic visit counts `N` depend on fixpoint iteration count);
/// - `disproved` claims require `verified` to disprove the same property;
/// - each claimed `port:[c_lo,c_hi]` bound requires `verified` to prove a
///   finite output interval `[v_lo,v_hi]` enclosed inside `[c_lo,c_hi]`.
fn verified_entails_claimed(verified: &ProofCertificate, claimed_summary: &str) -> bool {
    let mut saw_div = false;
    let mut saw_fin = false;
    let mut saw_reduce = false;
    let mut saw_bounds = false;

    for raw_part in claimed_summary.split("; ") {
        let part = raw_part.trim();
        if let Some(val) = part.strip_prefix("div_zero=") {
            if saw_div {
                return false;
            }
            saw_div = true;
            if !div_zero_entailed(verified, val) {
                return false;
            }
        } else if let Some(val) = part.strip_prefix("finite=") {
            if saw_fin {
                return false;
            }
            saw_fin = true;
            if !verdict_entails(&verified.finite_output, val) {
                return false;
            }
        } else if let Some(val) = part.strip_prefix("reduce=") {
            if saw_reduce {
                return false;
            }
            saw_reduce = true;
            let Some(laws) = &verified.reduce_laws else {
                return false;
            };
            let Some((comm_part, assoc_part)) = val.split_once(',') else {
                return false;
            };
            let Some(comm_tag) = comm_part.strip_prefix("comm:") else {
                return false;
            };
            let Some(assoc_tag) = assoc_part.strip_prefix("assoc:") else {
                return false;
            };
            if !verdict_entails(&laws.commutative, comm_tag)
                || !verdict_entails(&laws.associative, assoc_tag)
            {
                return false;
            }
        } else if let Some(val) = part.strip_prefix("bounds=") {
            if saw_bounds || val.is_empty() {
                return false;
            }
            saw_bounds = true;
            if !bounds_entailed(verified, val) {
                return false;
            }
        } else {
            return false;
        }
    }

    saw_div && saw_fin
}

fn div_zero_entailed(verified: &ProofCertificate, claimed: &str) -> bool {
    match claimed {
        "unknown" => true,
        "proved" => verified.no_div_zero.is_proved() && verified.div_sites_checked == 0,
        "disproved" => verified.no_div_zero.is_disproved(),
        other => {
            let Some(inner) = other
                .strip_prefix("proved(")
                .and_then(|s| s.strip_suffix(" sites)"))
            else {
                return false;
            };
            let Ok(sites) = inner.parse::<usize>() else {
                return false;
            };
            sites > 0 && verified.no_div_zero.is_proved() && verified.div_sites_checked > 0
        }
    }
}

fn verdict_entails(verified: &ProofVerdict, claimed_tag: &str) -> bool {
    match claimed_tag {
        "unknown" => true,
        "proved" => verified.is_proved(),
        "disproved" => verified.is_disproved(),
        _ => false,
    }
}

fn bounds_entailed(verified: &ProofCertificate, claimed_bounds: &str) -> bool {
    // Entries have the form `port:[lo,hi]` separated by `,` outside `[...]`.
    let mut rest = claimed_bounds;
    let mut count = 0usize;
    while !rest.is_empty() {
        let Some((port, after_colon)) = rest.split_once(":[") else {
            return false;
        };
        let Some((range_str, tail)) = after_colon.split_once(']') else {
            return false;
        };
        let Some((lo_s, hi_s)) = range_str.split_once(',') else {
            return false;
        };
        let (Ok(c_lo), Ok(c_hi)) = (lo_s.parse::<f64>(), hi_s.parse::<f64>()) else {
            return false;
        };
        if !c_lo.is_finite() || !c_hi.is_finite() || c_lo > c_hi {
            return false;
        }
        let Some(bound) = verified.output_bounds.iter().find(|b| b.port == port) else {
            return false;
        };
        if !bound.finite || bound.scalars.is_empty() {
            return false;
        }
        let mut v_lo = f64::INFINITY;
        let mut v_hi = f64::NEG_INFINITY;
        for s in &bound.scalars {
            if !s.interval.is_finite() {
                return false;
            }
            v_lo = v_lo.min(s.interval.lo);
            v_hi = v_hi.max(s.interval.hi);
        }
        let Ok(v_lo_fmt) = fmt_num(v_lo).parse::<f64>() else {
            return false;
        };
        let Ok(v_hi_fmt) = fmt_num(v_hi).parse::<f64>() else {
            return false;
        };
        if c_lo > v_lo_fmt || v_hi_fmt > c_hi {
            return false;
        }
        count += 1;
        if let Some(next) = tail.strip_prefix(',') {
            if next.is_empty() {
                return false;
            }
            rest = next;
        } else if tail.is_empty() {
            rest = "";
        } else {
            return false;
        }
    }
    count > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use entelechy_ir::{
        BinaryOp, Capabilities, Capability, DEFAULT_BUDGET, Function, Instruction, KernelId,
        Manifest, Mode, Op, Port, PortType, Scalar, Schema, Shape, Type, ValueId, validate,
    };

    fn sample_uv_module() -> Module {
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldWrite);
        Module {
            manifest: Manifest {
                id: "test.uv@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![],
                params: vec![],
                outputs: vec![Port {
                    name: "result".into(),
                    ty: PortType {
                        element: Type::Vec2,
                        shape: Shape::Grid,
                        schema: Schema::new(vec![Scalar::Float, Scalar::Float]),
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
                        ty: Type::Vec2,
                        op: Op::Coord,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Vec2,
                        op: Op::Domain,
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Vec2,
                        op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(1)),
                    },
                ],
                results: vec![ValueId(2)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        }
    }

    #[test]
    fn entailment_accepts_weaker_historical_claims_and_rejects_forgeries() {
        let module = sample_uv_module();
        let validated = validate(module.clone()).unwrap();
        let cert = prove_module(
            &validated,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(cert.no_div_zero.is_proved());
        assert!(cert.finite_output.is_proved());

        // Conservative legacy claims from an older prover are entailed.
        assert!(verified_entails_claimed(
            &cert,
            "div_zero=unknown; finite=unknown"
        ));
        assert!(verified_entails_claimed(
            &cert,
            "div_zero=proved(1 sites); finite=proved; bounds=result:[-1000000000000000000,1000000000000000000]"
        ));

        // Different dynamic visit counts for `proved(N sites)` still entail the
        // same universal div-zero theorem when the module has checked divisions.
        assert!(verified_entails_claimed(
            &cert,
            "div_zero=proved(99 sites); finite=proved"
        ));
        // Forged tighter bounds, div-count presence mismatch, or malformed claims are rejected.
        assert!(!verified_entails_claimed(
            &cert,
            "div_zero=proved(1 sites); finite=proved; bounds=result:[0,1]"
        ));
        let mut zero_div_cert = cert.clone();
        zero_div_cert.div_sites_checked = 0;
        assert!(!verified_entails_claimed(
            &zero_div_cert,
            "div_zero=proved(1 sites); finite=proved"
        ));
        assert!(!verified_entails_claimed(
            &cert,
            "div_zero=proved; finite=proved"
        ));
        assert!(!verified_entails_claimed(&cert, "div_zero=proved; bogus=1"));

        // Even claims at `[-1e18, 1e18]` must strictly enclose the verified interval
        // (no wildcard bypass when the verified bound is wider, e.g. `[-1e35, 1e35]`).
        let mut wide_cert = cert.clone();
        wide_cert.output_bounds[0].scalars[0].interval =
            entelechy_ir::proof::Interval::range(-1.0e35, 1.0e35);
        assert!(!verified_entails_claimed(
            &wide_cert,
            "div_zero=proved(1 sites); finite=proved; bounds=result:[-1000000000000000000,1000000000000000000]"
        ));
    }
}
