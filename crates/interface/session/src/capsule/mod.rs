//! Session-level integration for Post-Quantum Entelechy World Capsules
//! (`.entc`), deterministic replay attestations (`.entattest`), and capsule
//! transport.
//!
//! All pure cryptography lives in `entelechy-pq`; all pure capsule encoding,
//! verification, semantic `world_hash`, zero-trust policy, attestation codec,
//! and URI/HTTP-402 parsing live in `entelechy-capsule` (zero external
//! dependencies, zero backend coupling, zero IO).

pub mod attest;
pub mod transport;

#[cfg(feature = "documents")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "documents")]
use std::path::PathBuf;
#[cfg(feature = "documents")]
use std::sync::Arc;

#[cfg(feature = "documents")]
use crate::bundle::{Bundle, BundledAtlas};
#[cfg(feature = "documents")]
use crate::pq::{PqKeyPair, encode_hex};
use crate::{Limits, Session};

pub use entelechy_capsule::{
    BundleManifest, CAPSULE_MAGIC, CAPSULE_SIGN_CTX, CAPSULE_VERSION, Capsule, CapsuleProof,
    CapsuleTrust, DEFAULT_SANDBOX_WORDS, DEFAULT_SANDBOX_WORK, IR_PROOF_KIND, MAX_CAPSULE_BYTES,
    SandboxPolicy, VerifiedCapsule, certify_bundle_proofs, certify_module_proof, clean_source_path,
    compute_bundle_manifest, compute_world_hash, hash_domain, hash_field_data, is_capsule_bytes,
    verify_bundle_proofs,
};

/// Enforces `policy` on `verified` and clamps `requested` Host [`Limits`].
pub fn enforce_limits(
    policy: &SandboxPolicy,
    verified: &mut VerifiedCapsule,
    requested: Limits,
) -> Result<Limits, String> {
    let (words, work) = policy.enforce_bounds(verified, requested.words, requested.work)?;
    Ok(Limits {
        words,
        work,
        small: requested.small,
    })
}

/// Session-level integration for PQ World Capsules.
impl Session {
    /// Verified Post-Quantum trust metadata when this session was opened from
    /// a `.entc` capsule.
    pub fn capsule_trust(&self) -> Option<&CapsuleTrust> {
        self.capsule_trust.as_ref()
    }

    /// Signed relative project sources carried by a capsule session (empty
    /// when non-forkable or not opened from a capsule).
    pub fn capsule_sources(&self) -> &[(String, String)] {
        &self.capsule_sources
    }

    /// Parent `world_hash` when this live document session was forked from a
    /// verified PQ capsule.
    pub fn forked_from(&self) -> Option<[u8; 32]> {
        self.forked_from
    }

    /// Records the parent `world_hash` this live session was forked from.
    pub fn set_forked_from(&mut self, parent_world_hash: Option<[u8; 32]>) {
        self.forked_from = parent_world_hash;
    }

    /// Verifies a Post-Quantum World Capsule (`.entc`), enforces `policy`,
    /// clamps `limits`, and opens the compiled [`crate::bundle::Bundle`] on
    /// `backend`.
    pub fn open_capsule(
        bytes: &[u8],
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
        turns: bool,
        policy: &SandboxPolicy,
    ) -> Result<crate::LoadedBundle, String> {
        let verified = Capsule::verify(bytes)?;
        Self::open_verified_capsule(verified, backend, limits, wait, turns, policy)
    }

    /// Enforces `policy` on an already-verified [`VerifiedCapsule`], clamps
    /// `limits`, and opens the compiled [`crate::bundle::Bundle`] on `backend`.
    pub fn open_verified_capsule(
        mut verified: VerifiedCapsule,
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
        turns: bool,
        policy: &SandboxPolicy,
    ) -> Result<crate::LoadedBundle, String> {
        let clamped = enforce_limits(policy, &mut verified, limits)?;
        let mut loaded = Self::open_bundle(verified.bundle, backend, clamped, wait, turns)?;
        loaded.session.capsule_trust = Some(verified.trust);
        loaded.session.capsule_sources = verified.sources;
        Ok(loaded)
    }

    /// Opens an already-verified, policy-enforced [`VerifiedCapsule`] over an
    /// existing `runtime` (such as one created via
    /// [`crate::Warm::runtime_with_limits`]), attaching its PQ trust metadata
    /// and signed sources to the resulting session.
    pub fn open_capsule_on(
        runtime: entelechy_kernel::Runtime,
        verified: VerifiedCapsule,
        turns: bool,
    ) -> Result<(Self, Vec<String>), String> {
        let (mut session, said) = Self::open_bundle_on(runtime, verified.bundle, turns)?;
        session.capsule_trust = Some(verified.trust);
        session.capsule_sources = verified.sources;
        Ok((session, said))
    }

    /// Packs the currently loaded document-backed scene into a [`Bundle`],
    /// automatically baking any declared `font` nodes using compact contours.
    #[cfg(feature = "documents")]
    pub fn bundle_default_fonts(&mut self) -> Result<Bundle, String> {
        let store = Arc::clone(self.backing.docs().scene.store());
        let mut font_cache: BTreeMap<PathBuf, entelechy_formats::font::CompactFont> =
            BTreeMap::new();
        self.bundle_with_fonts(|_node, path, static_chars| {
            let compact = if let Some(cached) = font_cache.get(path) {
                cached.clone()
            } else {
                let bytes = store
                    .read(path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let parsed = entelechy_documents::read_compact_font(&bytes, static_chars, true)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                font_cache.insert(path.to_path_buf(), parsed.clone());
                parsed
            };
            Ok(BundledAtlas::Compact(compact))
        })
    }

    /// Compiles and signs the currently loaded document-backed scene into a
    /// Post-Quantum [`Capsule`]. When `include_proofs` is `true`, automatically
    /// runs `certify_bundle_proofs` to embed independently verifiable compile-time
    /// IR interval/finiteness/reduction proof certificates before any caller-supplied
    /// `extra_proofs`.
    #[cfg(feature = "documents")]
    pub fn pack_capsule(
        &mut self,
        title: Option<&str>,
        parent_world_hash: Option<[u8; 32]>,
        include_sources: bool,
        include_proofs: bool,
        extra_proofs: Vec<CapsuleProof>,
        keypair: &PqKeyPair,
    ) -> Result<Capsule, String> {
        let default_title = title
            .map(str::to_owned)
            .or_else(|| {
                self.graph()
                    .map(|g| g.name.clone())
                    .filter(|n| !n.is_empty())
            })
            .unwrap_or_else(|| "untitled-world".to_owned());
        let parent = parent_world_hash.or(self.forked_from);

        let sources = if include_sources {
            let snapshot = self.project_documents(true)?;
            let mut out = Vec::new();
            let mut seen = BTreeSet::new();
            for doc in snapshot
                .documents
                .into_iter()
                .chain(snapshot.editable_inputs.into_iter())
            {
                if seen.insert(doc.relative.clone()) {
                    out.push((doc.relative, doc.text));
                }
            }
            out
        } else {
            Vec::new()
        };

        let bundle = self.bundle_default_fonts()?;
        let mut proofs = if include_proofs {
            certify_bundle_proofs(&bundle)?
        } else {
            Vec::new()
        };
        proofs.extend(extra_proofs);
        Capsule::pack_and_sign(bundle, default_title, parent, sources, proofs, keypair)
    }
}

/// Materializes a verified capsule's signed source documents into an in-memory
/// [`crate::Kept`] overlay over `under` (preserving access to installed
/// packages without touching disk) and returns `(overlay_store, root_scene_path)`.
#[cfg(feature = "documents")]
pub fn materialize_fork_overlay(
    sources: &[(String, String)],
    parent_world_hash: [u8; 32],
    fork_name: Option<&str>,
    under: Arc<dyn crate::Store>,
) -> Result<(Arc<crate::Kept>, PathBuf), String> {
    if sources.is_empty() {
        return Err(
            "this capsule does not carry signed source documents and cannot be forked".into(),
        );
    }
    let slug = fork_name
        .map(sanitize_fork_slug)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("fork-{}", encode_hex(&parent_world_hash[..6])));
    let root_dir = std::env::temp_dir().join("entelechy-fork").join(slug);
    let kept = Arc::new(crate::Kept::new(under));
    let mut root_scene = None;
    for (idx, (rel, text)) in sources.iter().enumerate() {
        let clean = clean_source_path(rel)?;
        let dest = root_dir.join(&clean);
        crate::Store::write(kept.as_ref(), &dest, text.as_bytes())
            .map_err(|e| format!("failed to materialize forked `{clean}`: {e}"))?;
        if idx == 0 {
            root_scene = Some(dest);
        }
    }
    let root_scene = root_scene.ok_or_else(|| "capsule sources had no root scene".to_owned())?;
    Ok((kept, root_scene))
}

#[cfg(feature = "documents")]
fn sanitize_fork_slug(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_owned()
}

#[cfg(all(test, feature = "documents"))]
mod tests {
    use super::*;
    use crate::Store;
    use crate::pq::{PqKeyPair, SuiteId, sha256};

    fn sample_scene_session() -> Session {
        let mem = Arc::new(crate::Memory::default());
        let root = PathBuf::from("/virtual/pq_test/scene.esn");
        let kernel = PathBuf::from("/virtual/pq_test/kernels/fill.ent");
        mem.write(
            &kernel,
            br#"kernel pq.fill@1 {
    requires { field.write; }
    output out: Image;
    param level: Float = 0.5;
    compute {
        return vec4(level, 0.25, 0.75, 1.0);
    }
}
"#,
        )
        .expect("write kernel");
        mem.write(
            &root,
            br#"use "kernels/fill.ent";

node img: pq.fill@1 {
    domain = vec2(8, 8);
}

output main <- img.out;
"#,
        )
        .expect("write scene");
        let built = Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking())
            .expect("cpu backend");
        let mut session = Session::open_in(mem, &root, None, built.runtime);
        let events = session.sync();
        assert!(
            session.graph().is_some(),
            "scene must load cleanly: {events:?}"
        );
        session
    }

    #[test]
    fn capsule_pack_verify_sandbox_and_fork_across_all_pq_suites() {
        let mut session = sample_scene_session();
        let parent = sha256(b"genesis-parent");

        for (i, suite) in [
            SuiteId::MlDsa65,
            SuiteId::SlhDsaSha2_128s,
            SuiteId::SlhDsaSha2_128f,
        ]
        .into_iter()
        .enumerate()
        {
            let seed = [0x21u8.wrapping_add(i as u8); 48];
            let kp = PqKeyPair::from_seed(suite, &seed);
            let proof = CapsuleProof {
                kernel_id: "pq.fill@1".into(),
                kind: "interval-invariant".into(),
                summary: "out in [0.0, 1.0]".into(),
                digest: sha256(b"proof-body"),
            };
            let capsule = session
                .pack_capsule(
                    Some("PQ Demo World"),
                    Some(parent),
                    true,
                    true,
                    vec![proof.clone()],
                    &kp,
                )
                .expect("pack capsule");
            let wire = capsule.encode();
            assert!(is_capsule_bytes(&wire));

            let verified = Capsule::verify(&wire).expect("verify capsule");
            assert_eq!(verified.trust.suite, suite);
            assert_eq!(verified.trust.title, "PQ Demo World");
            assert_eq!(verified.trust.parent_world_hash, Some(parent));
            assert!(verified.trust.forkable);
            assert_eq!(verified.trust.source_count, 2);
            assert_eq!(verified.trust.proofs.len(), 2);
            assert_eq!(verified.trust.proofs[0].kind, IR_PROOF_KIND);
            assert_eq!(verified.trust.proofs[0].kernel_id, "pq.fill@1");
            assert!(
                verified.trust.proofs[0].summary.contains("div_zero=proved"),
                "auto proof summary: {}",
                verified.trust.proofs[0].summary
            );
            assert_eq!(verified.trust.proofs[1], proof);
            assert_eq!(verified.trust.capabilities, vec!["field.write".to_owned()]);
            assert_eq!(verified.trust.ir_hashes.len(), 1);

            let mut tampered = wire.clone();
            let mid = tampered.len() / 2;
            tampered[mid] ^= 0x01;
            assert!(
                Capsule::verify(&tampered).is_err(),
                "tampered capsule must be rejected for {}",
                suite.name()
            );

            let policy = SandboxPolicy::zero_trust();
            let mut loaded = Session::open_capsule(
                &wire,
                "cpu",
                Limits::default(),
                entelechy_gpu::Wait::blocking(),
                false,
                &policy,
            )
            .expect("open sandboxed capsule");
            let trust = loaded
                .session
                .capsule_trust()
                .expect("trust metadata")
                .clone();
            assert!(trust.sandboxed);
            assert!(trust.badge_label().contains("zero-trust"));
            assert!(
                loaded
                    .session
                    .evaluate(&entelechy_abi::Context::default())
                    .is_ok()
            );

            let under = Arc::new(crate::Memory::default());
            let (kept, fork_root) = materialize_fork_overlay(
                loaded.session.capsule_sources(),
                trust.world_hash,
                Some("my-remix"),
                under,
            )
            .expect("fork overlay");
            let built = Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking())
                .expect("cpu");
            let mut forked = Session::open_in(kept, &fork_root, None, built.runtime);
            forked.set_forked_from(Some(trust.world_hash));
            let _ = forked.sync();
            assert!(forked.graph().is_some(), "forked scene must load");
            assert_eq!(forked.forked_from(), Some(trust.world_hash));
            assert!(forked.evaluate(&entelechy_abi::Context::default()).is_ok());
        }
    }

    #[test]
    fn zero_trust_sandbox_refuses_disallowed_clipboard_and_save_capabilities() {
        let mut session = sample_scene_session();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);

        let mut bundle = session.bundle_default_fonts().expect("bundle");
        bundle
            .feeds
            .push(("clip_in".to_owned(), crate::devices::CLIPBOARD.to_owned()));
        let capsule = Capsule::pack_and_sign(
            bundle,
            "Clipboard Probe".into(),
            None,
            Vec::new(),
            Vec::new(),
            &kp,
        )
        .expect("pack");
        let wire = capsule.encode();
        let err = Session::open_capsule(
            &wire,
            "cpu",
            Limits::default(),
            entelechy_gpu::Wait::blocking(),
            false,
            &SandboxPolicy::zero_trust(),
        )
        .err()
        .expect("zero-trust must reject clipboard.read");
        assert!(err.contains("clipboard.read"), "unexpected error: {err}");

        let allowed = SandboxPolicy::zero_trust().with_clipboard(true);
        assert!(
            Session::open_capsule(
                &wire,
                "cpu",
                Limits::default(),
                entelechy_gpu::Wait::blocking(),
                false,
                &allowed,
            )
            .is_ok()
        );
    }

    #[test]
    fn capsule_verify_rejects_spoofed_capability_header() {
        let mut session = sample_scene_session();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x55; 48]);
        let mut capsule = session
            .pack_capsule(Some("Spoof Test"), None, false, false, Vec::new(), &kp)
            .expect("pack");
        capsule.capabilities.clear();
        let digest = capsule.signing_digest();
        capsule.signature = kp.sign(&digest, CAPSULE_SIGN_CTX).expect("sign");
        let wire = capsule.encode();
        let err = Capsule::verify(&wire).expect_err("spoofed header must be rejected");
        assert!(
            err.contains("capability manifest"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn capsule_verify_rejects_forged_ir_proof_certificate() {
        let mut session = sample_scene_session();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x66; 48]);
        let mut capsule = session
            .pack_capsule(Some("Forged Proof"), None, false, true, Vec::new(), &kp)
            .expect("pack");
        assert_eq!(capsule.proofs.len(), 1);
        assert_eq!(capsule.proofs[0].kind, IR_PROOF_KIND);

        // Even if the author signs a tampered proof claim with their own valid
        // ML-DSA-65 private key, `Capsule::verify` independently re-derives the
        // IR proof certificate and rejects the forgery.
        capsule.proofs[0].summary = "div_zero=proved; finite=proved; bounds=out:[0,0]".into();
        let digest = capsule.signing_digest();
        capsule.signature = kp.sign(&digest, CAPSULE_SIGN_CTX).expect("re-sign");
        let wire = capsule.encode();
        let err = Capsule::verify(&wire).expect_err("forged IR proof must be rejected");
        assert!(
            err.contains("does not match verified IR proof"),
            "unexpected error: {err}"
        );
    }
}
