//! Cached Proof-Carrying Kernel certificates and E-Graph equivalence
//! optimization outcomes for the `GRAPH` canvas and inspector.
//!
//! Zero cost on idle frames: static interval proofs (`Session::prove_kernel`)
//! and E-Graph optimizations (`Session::optimize_kernel_egraph`) run on demand
//! via the `[prove]` / `[opt]` inspector buttons or `:prove` / `:opt` commands,
//! and cache cleanly per `(KernelId, Generation)` so hot-swaps automatically
//! invalidate stale badges.

use std::collections::BTreeMap;

use entelechy_kernel::KernelId;
use entelechy_session::{ProofAssumptions, ProofCertificate, RewriteMode, SaturateLimits, Session};

use crate::graph_canvas::ProofBadge;

/// Compact cached proof-carrying summary for one `(KernelId, Generation)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CachedProof {
    pub(super) kernel_id: String,
    pub(super) generation: u64,
    pub(super) badge: ProofBadge,
    pub(super) finite_ok: bool,
    pub(super) div_ok: bool,
    pub(super) div_sites: usize,
    pub(super) bounds_line: String,
    pub(super) detail_line: String,
    pub(super) egraph_line: Option<String>,
}

/// Per-session cache of Kernel proof certificates and E-Graph optimization notes.
#[derive(Clone, Debug, Default)]
pub(super) struct ProofCache {
    entries: BTreeMap<(String, u64), CachedProof>,
}

impl ProofCache {
    /// Clears all cached proof certificates (e.g., on scene switch).
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Looks up a previously computed proof certificate for `(kernel_id, generation)`.
    pub(super) fn get(&self, kernel_id: &str, generation: u64) -> Option<&CachedProof> {
        self.entries.get(&(kernel_id.to_owned(), generation))
    }

    /// Runs `Session::prove_kernel` for `kernel_id`, caches the resulting
    /// [`CachedProof`], and returns a reference to it.
    pub(super) fn prove(
        &mut self,
        session: &Session,
        kernel_id: &KernelId,
    ) -> Result<&CachedProof, String> {
        let generation = session
            .runtime()
            .kernel(kernel_id)
            .map(|kv| kv.generation().0)
            .ok_or_else(|| format!("kernel `{kernel_id}` is not loaded in this session"))?;
        let cert = session.prove_kernel(
            kernel_id,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        )?;
        let prev_egraph = self
            .entries
            .get(&(kernel_id.to_string(), generation))
            .and_then(|c| c.egraph_line.clone());
        let cached = summarize_certificate(kernel_id, generation, &cert, prev_egraph);
        let key = (kernel_id.to_string(), generation);
        self.entries.insert(key.clone(), cached);
        Ok(self.entries.get(&key).expect("just inserted"))
    }

    /// Runs `Session::optimize_kernel_egraph(..., apply: true)`, re-proves the
    /// resulting generation, caches both results, and returns a concise toast summary.
    pub(super) fn optimize(
        &mut self,
        session: &mut Session,
        kernel_id: &KernelId,
    ) -> Result<(String, ProofBadge), String> {
        let out = session.optimize_kernel_egraph(
            kernel_id,
            RewriteMode::Algebraic,
            SaturateLimits::default(),
            true,
        )?;
        let egraph_line = if out.applied {
            format!(
                "e-graph: {} -> {} ops · equiv proved · gen {}",
                out.instructions_before, out.instructions_after, out.generation_after.0
            )
        } else if out.changed {
            format!(
                "e-graph: {} -> {} ops (not applied: {})",
                out.instructions_before,
                out.instructions_after,
                if out.equivalence.verdict.is_proved() {
                    "unchanged"
                } else {
                    "equiv unproved"
                }
            )
        } else {
            format!("e-graph: already optimal ({} ops)", out.instructions_before)
        };
        let generation = out.generation_after.0;
        let cert = session.prove_kernel(
            kernel_id,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        )?;
        let cached = summarize_certificate(kernel_id, generation, &cert, Some(egraph_line.clone()));
        let badge = cached.badge;
        self.entries
            .insert((kernel_id.to_string(), generation), cached);
        Ok((egraph_line, badge))
    }
}

fn summarize_certificate(
    kernel_id: &KernelId,
    generation: u64,
    cert: &ProofCertificate,
    egraph_line: Option<String>,
) -> CachedProof {
    let finite_ok = cert.finite_output.is_proved();
    let div_ok = cert.no_div_zero.is_proved();
    let badge = if finite_ok && div_ok {
        ProofBadge::Proved
    } else {
        ProofBadge::Caution
    };
    let bounds_line = format_bounds(cert);
    let detail_line = if finite_ok && div_ok {
        if cert.div_sites_checked > 0 {
            format!(
                "proved · finite ok · div0 ok ({} sites)",
                cert.div_sites_checked
            )
        } else {
            "proved · finite ok · div0-free".to_owned()
        }
    } else {
        let mut parts = Vec::new();
        if !finite_ok {
            parts.push("finite?");
        }
        if !div_ok {
            parts.push("div0?");
        }
        format!("caution · {} · review bounds", parts.join(" & "))
    };
    CachedProof {
        kernel_id: kernel_id.to_string(),
        generation,
        badge,
        finite_ok,
        div_ok,
        div_sites: cert.div_sites_checked,
        bounds_line,
        detail_line,
        egraph_line,
    }
}

fn format_bounds(cert: &ProofCertificate) -> String {
    let Some(first) = cert.output_bounds.first() else {
        return "no scalar outputs".to_owned();
    };
    if first.scalars.is_empty() {
        return format!("{}: (empty)", first.port);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any_nan = false;
    let mut any_inf = false;
    for sc in &first.scalars {
        if sc.interval.may_be_nan {
            any_nan = true;
        }
        if sc.interval.may_be_inf || !sc.interval.lo.is_finite() || !sc.interval.hi.is_finite() {
            any_inf = true;
        } else {
            lo = lo.min(sc.interval.lo);
            hi = hi.max(sc.interval.hi);
        }
    }
    let range = if any_inf || !lo.is_finite() || !hi.is_finite() {
        "[-inf, +inf]".to_owned()
    } else {
        format!("[{lo:.2}, {hi:.2}]")
    };
    let warn = if any_nan { " (nan?)" } else { "" };
    if first.scalars.len() == 1 {
        format!("{}: {range}{warn}", first.port)
    } else {
        format!("{}: {range} ({}ch){warn}", first.port, first.scalars.len())
    }
}
