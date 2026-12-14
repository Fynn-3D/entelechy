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
use crate::pq::{PqKeyPair, PqPublicKey, encode_hex};
use crate::{Limits, Session};

pub use entelechy_capsule::{
    BundleManifest, CAPSULE_MAGIC, CAPSULE_SIGN_CTX, CAPSULE_VERSION, CAPSULE_VERSION_V1, Capsule,
    CapsuleProof, CapsuleTrust, DEFAULT_SANDBOX_WORDS, DEFAULT_SANDBOX_WORK, IR_PROOF_KIND,
    MAX_CAPSULE_BYTES, MAX_PACKAGE_BYTES, PACKAGE_ARCHIVE_MAGIC, PACKAGE_ARCHIVE_V1,
    PACKAGE_ARCHIVE_V2, PACKAGE_SIGN_CTX, PackageArchive, PackageLineage, PackageMeta,
    PackageSignature, PackageTrust, PackageUri, PreparedCapsule, SandboxPolicy, VerifiedCapsule,
    VerifiedPackage, certify_bundle_proofs, certify_module_proof, clean_package_name,
    clean_source_path, compute_bundle_manifest, compute_package_hash, compute_world_hash,
    hash_domain, hash_field_data, is_capsule_bytes, is_package_archive_bytes, verify_bundle_proofs,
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

    /// Collects the sorted, deduplicated cryptographic [`PackageLineage`] of
    /// every `.entpkg` capability package referenced by the currently loaded
    /// document-backed scene (including preset graphs, Kernels, fonts, and
    /// package-backed assets).
    #[cfg(feature = "documents")]
    pub fn used_package_lineage(&self) -> Vec<PackageLineage> {
        let Some(docs) = self.backing.try_docs() else {
            return Vec::new();
        };
        let store = docs.scene.store().as_ref();
        let mut pkg_roots: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();
        let mut consider = |path: &std::path::Path| {
            let located = entelechy_documents::sources::file_at(store, path);
            let candidate = store.canonical(&located).unwrap_or(located);
            if let Some(root) = entelechy_documents::sources::package_holding(store, &candidate) {
                let key = store.canonical(&root).unwrap_or_else(|_| root.clone());
                pkg_roots.entry(key).or_insert(root);
            }
        };

        for (path, _) in docs
            .scene
            .placed()
            .chain(docs.kernels.stamps())
            .chain(docs.scene.depends())
        {
            consider(path);
        }
        let files = docs.scene.files();
        for asset in &files.assets {
            consider(&asset.path);
        }
        for (_, path, _, _) in &files.sequences {
            consider(path);
        }
        for (_, path) in files
            .checks
            .iter()
            .chain(files.files.iter())
            .chain(files.outlines.iter())
        {
            consider(path);
        }
        for font in &files.fonts {
            consider(&font.path);
        }
        for node in &files.file_nodes {
            consider(&node.dir);
        }
        for node in &files.field_nodes {
            consider(&node.dir);
        }

        let mut lineage = Vec::new();
        for root in pkg_roots.into_values() {
            if let Ok(entry) = entelechy_documents::package::package_lineage(store, &root) {
                lineage.push(entry);
            }
        }
        lineage.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then(a.edition.cmp(&b.edition))
                .then(a.pkg_hash.cmp(&b.pkg_hash))
        });
        lineage
    }

    /// Compiles, certifies IR proofs, and prepares a canonical unsigned
    /// [`PreparedCapsule`] bound to `author_pubkey` without requiring the
    /// author's secret key. The caller signs `prepared.signing_digest` under
    /// [`CAPSULE_SIGN_CTX`] on the client device and finishes with
    /// [`PreparedCapsule::seal`] or [`Capsule::seal_encoded`].
    #[cfg(feature = "documents")]
    pub fn prepare_capsule(
        &mut self,
        title: Option<&str>,
        parent_world_hash: Option<[u8; 32]>,
        include_sources: bool,
        include_proofs: bool,
        extra_proofs: Vec<CapsuleProof>,
        author_pubkey: &PqPublicKey,
    ) -> Result<PreparedCapsule, String> {
        let default_title = title
            .map(str::to_owned)
            .or_else(|| {
                self.graph()
                    .map(|g| g.name.clone())
                    .filter(|n| !n.is_empty())
            })
            .unwrap_or_else(|| "untitled-world".to_owned());
        let parent = parent_world_hash.or(self.forked_from);
        let packages = self.used_package_lineage();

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
        Capsule::prepare_with_packages(
            bundle,
            default_title,
            parent,
            sources,
            proofs,
            packages,
            author_pubkey.clone(),
        )
    }

    /// Compiles and signs the currently loaded document-backed scene into a
    /// Post-Quantum [`Capsule`]. When `include_proofs` is `true`, automatically
    /// runs `certify_bundle_proofs` to embed independently verifiable compile-time
    /// IR interval/finiteness/reduction proof certificates before any caller-supplied
    /// `extra_proofs`, and records the cryptographic `.entpkg` dependency lineage.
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
        let prepared = self.prepare_capsule(
            title,
            parent_world_hash,
            include_sources,
            include_proofs,
            extra_proofs,
            &keypair.public,
        )?;
        let signature = keypair.sign(&prepared.signing_digest, CAPSULE_SIGN_CTX)?;
        prepared.seal(signature)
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

#[cfg(test)]
#[cfg(feature = "documents")]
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

    #[test]
    fn signed_entpkg_mounts_directly_and_flows_cryptographic_lineage_into_entc() {
        let base = std::env::temp_dir().join(format!(
            "entelechy-entpkg-lineage-e2e-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let shelf = base.join("shelf");
        let scene_dir = base.join("world");
        let dir_pkg = base.join("dir_shelf").join("organ_demo.entpkg");
        std::fs::create_dir_all(&shelf).unwrap();
        std::fs::create_dir_all(&scene_dir).unwrap();
        std::fs::create_dir_all(dir_pkg.join("kernels")).unwrap();

        let manifest_bytes =
            b"package organ_demo@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n".to_vec();
        let kernel_bytes = br#"kernel organ_demo.tint@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.25, 0.75, 0.5, 1.0); }
}
"#
        .to_vec();
        std::fs::write(dir_pkg.join("package.esn"), &manifest_bytes).unwrap();
        std::fs::write(dir_pkg.join("kernels/tint.ent"), &kernel_bytes).unwrap();

        // Author A signs the `.entpkg` capability organ.
        let pkg_author = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x11; 48]);
        let files = vec![
            ("package.esn".to_owned(), manifest_bytes),
            ("kernels/tint.ent".to_owned(), kernel_bytes),
        ];
        let pkg_archive = PackageArchive::pack(
            PackageMeta {
                name: "organ_demo".into(),
                edition: 1,
                language: 1,
                ir: 1,
                capabilities: vec!["field.write".into()],
            },
            files,
            Some(&pkg_author),
        )
        .expect("pack organ_demo");
        let pkg_wire = pkg_archive.encode();
        let pkg_verified = PackageArchive::verify(&pkg_wire).expect("verify organ_demo");
        std::fs::write(shelf.join("organ_demo.entpkg"), &pkg_wire).unwrap();

        // Scene uses `organ_demo.entpkg` directly from the single-file archive without unpacking.
        let scene_path = scene_dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            "use \"organ_demo.entpkg\";\nnode n: organ_demo.tint@1 { domain = vec2(8, 8); }\noutput picture <- n.result;\n",
        )
        .unwrap();

        let disk = Arc::new(crate::Disk::with_packages(vec![shelf.clone()]));
        let built = Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking())
            .expect("build cpu");
        let mut session = Session::open_in(disk, &scene_path, None, built.runtime);
        let _ = session.sync();
        assert!(
            session.graph().is_some(),
            "scene using mounted .entpkg must load"
        );

        // Author B packs the world into a PQ `.entc` capsule.
        let world_author = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x22; 48]);
        let capsule = session
            .pack_capsule(
                Some("Organ World"),
                None,
                true,
                true,
                Vec::new(),
                &world_author,
            )
            .expect("pack world capsule");
        let cap_wire = capsule.encode();
        let verified_cap = Capsule::verify(&cap_wire).expect("verify v2 world capsule");

        assert_eq!(
            verified_cap.trust.author_fingerprint,
            world_author.public.fingerprint()
        );
        assert_eq!(verified_cap.trust.packages.len(), 1);
        let dep = &verified_cap.trust.packages[0];
        assert_eq!(dep.name, "organ_demo");
        assert_eq!(dep.edition, 1);
        assert_eq!(dep.pkg_hash, pkg_verified.trust.pkg_hash);
        assert_eq!(
            dep.author_fingerprint().as_deref(),
            Some(pkg_author.public.fingerprint().as_str())
        );

        // Tampering with package lineage invalidates the world capsule's PQ signature.
        let mut forged = Capsule::decode(&cap_wire).expect("decode");
        forged.packages[0].pkg_hash[0] ^= 0xff;
        assert!(Capsule::verify(&forged.encode()).is_err());

        // Plain directory package produces the exact bit-identical `pkg_hash` in lineage.
        let dir_disk = Arc::new(crate::Disk::with_packages(vec![base.join("dir_shelf")]));
        let built2 = Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking())
            .expect("build cpu");
        let mut dir_session = Session::open_in(dir_disk, &scene_path, None, built2.runtime);
        let _ = dir_session.sync();
        let dir_lineage = dir_session.used_package_lineage();
        assert_eq!(dir_lineage.len(), 1);
        assert_eq!(dir_lineage[0].pkg_hash, pkg_verified.trust.pkg_hash);
        assert!(dir_lineage[0].author_pubkey.is_none());

        // Legacy v1 capsules (without package lineage) still decode & verify seamlessly.
        let mut v1 = Capsule::decode(&cap_wire).expect("decode");
        v1.version = CAPSULE_VERSION_V1;
        v1.packages.clear();
        let v1_digest = v1.signing_digest();
        v1.signature = world_author
            .sign(&v1_digest, CAPSULE_SIGN_CTX)
            .expect("sign v1");
        let v1_verified = Capsule::verify(&v1.encode()).expect("v1 verify");
        assert!(v1_verified.trust.packages.is_empty());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn two_phase_prepare_and_seal_matches_pack_capsule_bit_for_bit() {
        let mut session = sample_scene_session();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x77; 48]);
        let wrong_kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x88; 48]);

        let one_shot = session
            .pack_capsule(Some("Two-Phase World"), None, true, true, Vec::new(), &kp)
            .expect("one-shot pack")
            .encode();

        let prepared = session
            .prepare_capsule(
                Some("Two-Phase World"),
                None,
                true,
                true,
                Vec::new(),
                &kp.public,
            )
            .expect("prepare");
        let unsigned_wire = prepared.encode_unsigned();

        // Unsigned prepared capsules can never pass zero-trust verification.
        assert!(Capsule::verify(&unsigned_wire).is_err());

        // Detached client-side signing over only the 32-byte digest.
        let sig = kp
            .sign(&prepared.signing_digest, CAPSULE_SIGN_CTX)
            .expect("detached sign");
        let sealed = Capsule::seal_encoded(&unsigned_wire, &sig)
            .expect("seal")
            .encode();
        assert_eq!(sealed, one_shot, "two-phase .entc must be bit-identical");

        let verified = Capsule::verify(&sealed).expect("verify sealed");
        assert_eq!(verified.trust.world_hash_hex(), prepared.world_hash_hex());
        assert_eq!(verified.trust.author_fingerprint, kp.public.fingerprint());

        // Wrong key, tampered unsigned bytes, and double-sealing are rejected.
        let bad_sig = wrong_kp
            .sign(&prepared.signing_digest, CAPSULE_SIGN_CTX)
            .expect("wrong sign");
        assert!(Capsule::seal_encoded(&unsigned_wire, &bad_sig).is_err());
        let mut tampered = unsigned_wire.clone();
        tampered[20] ^= 0x01;
        assert!(Capsule::seal_encoded(&tampered, &sig).is_err());
        assert!(Capsule::seal_encoded(&sealed, &sig).is_err());
    }
}
