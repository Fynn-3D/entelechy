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
    BundleManifest, CAPSULE_MAGIC, CAPSULE_SIGN_CTX, CAPSULE_VERSION, CAPSULE_VERSION_V1,
    CAPSULE_VERSION_V2, Capsule, CapsuleProof, CapsuleTrust, DEFAULT_SANDBOX_WORDS,
    DEFAULT_SANDBOX_WORK, IR_PROOF_KIND, MAX_CAPSULE_BYTES, MAX_PACKAGE_BYTES,
    PACKAGE_ARCHIVE_MAGIC, PACKAGE_ARCHIVE_V1, PACKAGE_ARCHIVE_V2, PACKAGE_SIGN_CTX,
    PackageArchive, PackageLineage, PackageMeta, PackageSignature, PackageTrust, PackageUri,
    PreparedCapsule, SandboxPolicy, VerifiedCapsule, VerifiedPackage, certify_bundle_proofs,
    certify_module_proof, clean_package_name, clean_source_path, compute_bundle_manifest,
    compute_package_hash, compute_world_hash, hash_domain, hash_field_data, is_capsule_bytes,
    is_package_archive_bytes, verify_bundle_proofs,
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

/// Packaging options for [`Session::prepare_capsule_with_options`] and
/// [`Session::pack_capsule_with_options`].
#[cfg(feature = "documents")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapsulePackOptions {
    /// Embed signed project source documents so the capsule can be forked or unfolded.
    pub include_sources: bool,
    /// Automatically certify and embed compile-time IR interval/finiteness/reduction proofs.
    pub include_proofs: bool,
    /// Anonymize internal implementation symbols in the compiled [`Bundle`]
    /// (`Bundle::strip_symbols`). Implies `include_sources = false` and omits
    /// `.entpkg` dependency lineage names from the capsule header.
    pub strip_symbols: bool,
}

#[cfg(feature = "documents")]
impl Default for CapsulePackOptions {
    fn default() -> Self {
        Self {
            include_sources: true,
            include_proofs: true,
            strip_symbols: false,
        }
    }
}

/// Session-level integration for PQ World Capsules.
impl Session {
    /// Verified Post-Quantum trust metadata when this session was opened from
    /// a `.entc` capsule.
    pub fn capsule_trust(&self) -> Option<&CapsuleTrust> {
        self.world.capsule_trust.as_ref()
    }

    /// Signed relative project sources carried by a capsule session (empty
    /// when non-forkable or not opened from a capsule).
    pub fn capsule_sources(&self) -> &[(String, String)] {
        &self.world.capsule_sources
    }

    /// Parent `world_hash` when this live document session was forked from a
    /// verified PQ capsule.
    pub fn forked_from(&self) -> Option<[u8; 32]> {
        self.world.forked_from
    }

    /// Records the parent `world_hash` this live session was forked from.
    pub fn set_forked_from(&mut self, parent_world_hash: Option<[u8; 32]>) {
        self.world.forked_from = parent_world_hash;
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
        #[cfg(feature = "documents")]
        {
            // Keep the capsule's own Runtime clamped to `clamped` while letting
            // trusted companion worlds (such as a self-hosted Studio Shell)
            // mounted on `loaded.warm` use the host's full `limits`.
            loaded.warm = loaded.warm.with_limits(limits);
        }
        loaded.session.world.capsule_trust = Some(verified.trust);
        loaded.session.world.capsule_sources = verified.sources;
        loaded.session.world.sandbox_work = Some(clamped.work);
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
        let sandboxed = verified.trust.sandboxed;
        let (mut session, said) = Self::open_bundle_on(runtime, verified.bundle, turns)?;
        session.world.capsule_trust = Some(verified.trust);
        session.world.capsule_sources = verified.sources;
        if sandboxed {
            session.world.sandbox_work = Some(session.runtime.host().work());
        }
        Ok((session, said))
    }

    /// Forks a verified open-source `.entc` capsule session in-place into a
    /// writable in-memory Copy-on-Write [`crate::Kept`] overlay backed by
    /// `under`, reusing the live GPU/JIT/CPU `Runtime` and recording
    /// `forked_from` parent lineage.
    ///
    /// Atomic: if loading or compiling the forked sources fails (for example,
    /// because an external `.entpkg` capability package is missing from
    /// `under`), the running sealed capsule is restored intact.
    #[cfg(feature = "documents")]
    pub fn fork_capsule_in_place(
        &mut self,
        fork_name: Option<&str>,
        under: Arc<dyn crate::Store>,
    ) -> Result<String, String> {
        let Some(trust) = self.world.capsule_trust.clone() else {
            return Err("active session is not a signed PQ capsule".into());
        };
        if self.world.capsule_sources.is_empty() {
            return Err(
                "this PQ capsule carries no signed source documents and cannot be forked".into(),
            );
        }
        let sources = self.world.capsule_sources.clone();
        let (kept, root_scene) =
            materialize_fork_overlay(&sources, trust.world_hash, fork_name, under)?;

        // Carry over any baked `.field` binary inputs already held by the
        // bundled runtime so scenes with embedded field assets fork intact.
        let handle_pairs: Vec<(String, entelechy_kernel::Handle)> = match &self.world.backing {
            crate::session::Backing::Bundled(b) => {
                b.handles.iter().map(|(k, &h)| (k.clone(), h)).collect()
            }
            _ => Vec::new(),
        };
        if !handle_pairs.is_empty() {
            let mut bundle_inputs = Vec::with_capacity(handle_pairs.len());
            for (name, handle) in handle_pairs {
                if let Ok(data) = self.field(handle) {
                    bundle_inputs.push((name, data.clone()));
                }
            }
            materialize_fork_fields(kept.as_ref(), &root_scene, &sources, &bundle_inputs)?;
        }

        let kept_overlay = Arc::clone(&kept);
        let prev_backing = std::mem::replace(
            &mut self.world.backing,
            Self::make_docs_backing(kept, &root_scene, None),
        );
        let prev_trust = self.world.capsule_trust.take();
        let prev_sources = std::mem::take(&mut self.world.capsule_sources);
        let prev_forked = self.world.forked_from;
        let prev_background = self.background();

        self.start_from_nothing_saved();
        let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
        if turns {
            self.set_background(true);
        }
        let events = self.sync_a_turn();
        let mut rejections = Vec::new();
        for event in &events {
            match event {
                crate::Event::SceneRejected(err) => rejections.push(err.to_string()),
                crate::Event::Rejected { path, error } => {
                    rejections.push(format!("{}: {error}", path.display()));
                }
                _ => {}
            }
        }
        let loaded_ok =
            rejections.is_empty() && (self.graph().is_some() || (turns && self.scene_waiting()));
        if !loaded_ok {
            self.world.backing = prev_backing;
            self.world.capsule_trust = prev_trust;
            self.world.capsule_sources = prev_sources;
            self.world.forked_from = prev_forked;
            self.set_background(prev_background);
            let why = if rejections.is_empty() {
                "forked capsule scene did not load".to_owned()
            } else {
                rejections.join("; ")
            };
            return Err(why);
        }

        // Release old bundled handles now that the writable document session owns fresh ones.
        if let crate::session::Backing::Bundled(old) = prev_backing {
            for handle in old.handles.into_values() {
                let _ = self.runtime.release(handle);
            }
        }
        self.world.forked_from = Some(trust.world_hash);
        let _ = self.restrict_reads();
        if self.multiverse.is_active() {
            let ws_key = self.multiverse.active_workspace.clone();
            if !ws_key.is_empty() {
                self.multiverse
                    .workspaces
                    .entry(ws_key)
                    .or_default()
                    .overlay = Some(kept_overlay);
            }
            let _ = self.commit_live_head(Some(format!("fork {}", trust.title)), true);
            if let Some(head) = self.multiverse.head_branch.clone() {
                self.multiverse_invalidate_tile_output(&head);
            }
        }
        Ok(format!(
            "forked `{}` into writable RAM overlay · parent ent://{}",
            trust.title,
            trust.world_hash_short()
        ))
    }

    /// Packs the currently loaded document-backed scene into a [`Bundle`],
    /// automatically baking any declared `font` nodes using compact contours.
    #[cfg(feature = "documents")]
    pub fn bundle_default_fonts(&mut self) -> Result<Bundle, String> {
        let store = Arc::clone(self.world.backing.docs().scene.store());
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
        let Some(docs) = self.world.backing.try_docs() else {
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
        self.prepare_capsule_with_options(
            title,
            parent_world_hash,
            CapsulePackOptions {
                include_sources,
                include_proofs,
                strip_symbols: false,
            },
            extra_proofs,
            author_pubkey,
        )
    }

    /// Compiles, optionally strips internal symbols, certifies IR proofs, and
    /// prepares a canonical unsigned [`PreparedCapsule`] according to `options`.
    #[cfg(feature = "documents")]
    pub fn prepare_capsule_with_options(
        &mut self,
        title: Option<&str>,
        parent_world_hash: Option<[u8; 32]>,
        options: CapsulePackOptions,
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
        let parent = parent_world_hash.or(self.world.forked_from);
        let include_sources = options.include_sources && !options.strip_symbols;
        let packages = if options.strip_symbols {
            Vec::new()
        } else {
            self.used_package_lineage()
        };

        let sources = if include_sources {
            let snapshot = self.project_documents(true)?;
            let mut out = Vec::new();
            let mut seen = BTreeSet::new();
            for doc in snapshot
                .documents
                .into_iter()
                .chain(snapshot.editable_inputs)
            {
                if seen.insert(doc.relative.clone()) {
                    out.push((doc.relative, doc.text));
                }
            }
            out
        } else {
            Vec::new()
        };

        let mut bundle = self.bundle_default_fonts()?;
        if options.strip_symbols {
            bundle.strip_symbols();
        }
        let mut proofs = if options.include_proofs {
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
        self.pack_capsule_with_options(
            title,
            parent_world_hash,
            CapsulePackOptions {
                include_sources,
                include_proofs,
                strip_symbols: false,
            },
            extra_proofs,
            keypair,
        )
    }

    /// Compiles, optionally strips internal symbols, and signs the currently
    /// loaded document-backed scene into a Post-Quantum [`Capsule`].
    #[cfg(feature = "documents")]
    pub fn pack_capsule_with_options(
        &mut self,
        title: Option<&str>,
        parent_world_hash: Option<[u8; 32]>,
        options: CapsulePackOptions,
        extra_proofs: Vec<CapsuleProof>,
        keypair: &PqKeyPair,
    ) -> Result<Capsule, String> {
        let prepared = self.prepare_capsule_with_options(
            title,
            parent_world_hash,
            options,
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
    let hash_tag = encode_hex(&parent_world_hash[..6]);
    let base_slug = fork_name
        .map(sanitize_fork_slug)
        .filter(|s| !s.is_empty())
        .map(|s| format!("{s}-{hash_tag}"))
        .unwrap_or_else(|| format!("fork-{hash_tag}"));
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let root_dir = PathBuf::from("__fork__").join(&base_slug);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let root_dir = {
        let fork_root = std::env::temp_dir().join("entelechy-fork");
        // Ensure the virtual overlay root never collides with pre-existing files
        // on disk (which `Kept` would otherwise expose through its underlying store).
        let mut root_dir = fork_root.join(&base_slug);
        if root_dir.exists() {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let mut salt = 0u32;
            loop {
                let candidate = fork_root.join(format!("{base_slug}-{nanos}-{salt}"));
                if !candidate.exists() {
                    root_dir = candidate;
                    break;
                }
                salt = salt.wrapping_add(1);
            }
        }
        root_dir
    };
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

/// How [`open_capsule_target`] and [`open_verified_capsule_session`] should
/// mount a verified `.entc` World Capsule into a live [`Session`].
#[cfg(feature = "documents")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapsuleForkMode {
    /// If the capsule carries signed sources, open them in a zero-disk-touch
    /// in-memory Copy-on-Write [`crate::Kept`] overlay (ready for live editing,
    /// `compose`, `publish`, `trial`, `grad`, and re-folding with parent
    /// lineage); fall back to the compiled zero-trust [`Bundle`] if the capsule
    /// is `--no-source` or if a live source fork needs an uninstalled package
    /// or baked binary asset.
    Auto,
    /// Always open the compiled zero-trust [`Bundle`] directly (read-only
    /// playback / inspection without recompiling sources).
    BundleOnly,
    /// Require signed sources and mount them into a live in-memory overlay;
    /// return an error when the capsule is `--no-source` or fails to load.
    RequireFork,
}

/// A live [`Session`] opened from a verified Post-Quantum `.entc` capsule.
#[cfg(feature = "documents")]
pub struct OpenedCapsuleSession {
    /// Live session (either forked into an in-memory `Kept` overlay or running
    /// the compiled zero-trust `Bundle` directly).
    pub session: Session,
    /// Verified Post-Quantum provenance, capability manifest, proofs, and
    /// `.entpkg` dependency lineage of the source capsule.
    pub trust: CapsuleTrust,
    /// `true` when opened as a writable in-memory CoW overlay forked from the
    /// capsule's signed sources (`session.forked_from()` carries the parent
    /// `world_hash`); `false` when running the compiled bundle directly.
    pub forked_overlay: bool,
    /// Non-fatal diagnostics (for example, an `Auto` fallback from source fork
    /// to compiled bundle when an optional package is not installed locally).
    pub warnings: Vec<String>,
}

/// Fetches, verifies, enforces [`SandboxPolicy::zero_trust`], caches in the
/// local `ent://` CAS, and opens a `.entc` capsule (local file, `ent://<hash>`,
/// or `http(s)://...`) into a live [`Session`].
#[cfg(feature = "documents")]
pub fn open_capsule_target(
    target: &str,
    options: &crate::SessionOptions,
    default_backend: &str,
    fork_mode: CapsuleForkMode,
) -> Result<OpenedCapsuleSession, String> {
    let uri = transport::WorldUri::parse(target)?;
    let bytes = match transport::fetch_capsule(&uri)? {
        transport::FetchOutcome::Ready(bytes) => bytes,
        transport::FetchOutcome::PaymentRequired(challenge) => return Err(challenge.summary()),
    };
    let verified = Capsule::verify(&bytes)?;
    let _ = transport::cache_put(&verified, &bytes);
    open_verified_capsule_session(verified, options, default_backend, fork_mode)
}

/// Enforces [`SandboxPolicy::zero_trust`] on an already-verified
/// [`VerifiedCapsule`] and opens it into a live [`Session`] according to
/// `fork_mode`.
#[cfg(feature = "documents")]
pub fn open_verified_capsule_session(
    mut verified: VerifiedCapsule,
    options: &crate::SessionOptions,
    default_backend: &str,
    fork_mode: CapsuleForkMode,
) -> Result<OpenedCapsuleSession, String> {
    let policy = SandboxPolicy::zero_trust();
    let clamped = enforce_limits(&policy, &mut verified, options.limits)?;
    let backend = options.backend.as_deref().unwrap_or(default_backend);

    let wants_fork = match fork_mode {
        CapsuleForkMode::BundleOnly => false,
        CapsuleForkMode::Auto => !verified.sources.is_empty(),
        CapsuleForkMode::RequireFork => {
            if verified.sources.is_empty() {
                return Err(format!(
                    "capsule `{}` (ent://{}) was packed with `--no-source` and carries no signed source documents to fork",
                    verified.trust.title,
                    verified.trust.world_hash_short()
                ));
            }
            true
        }
    };

    let mut warnings = Vec::new();
    if wants_fork {
        let fork_attempt = (|| -> Result<Session, String> {
            let mut fork_opts = options.clone();
            fork_opts.limits = clamped;
            // Untrusted capsules never inherit ambient filesystem/clipboard
            // allowances from the caller's environment.
            fork_opts.allow.clear();
            let (kept, root_scene) = materialize_fork_overlay(
                &verified.sources,
                verified.trust.world_hash,
                Some(&verified.trust.title),
                fork_opts.store(),
            )?;
            materialize_fork_fields(
                kept.as_ref(),
                &root_scene,
                &verified.sources,
                &verified.bundle.inputs,
            )?;
            fork_opts.scene = Some(root_scene);
            let runtime = Session::runtime_for(backend, clamped)?;
            let mut session = fork_opts.open_over_in(runtime, kept)?;
            session.start_from_nothing_saved();
            session.set_forked_from(Some(verified.trust.world_hash));
            session.restrict_reads()?;
            let events = session.sync();
            let mut rejections = Vec::new();
            for event in &events {
                match event {
                    crate::Event::SceneRejected(err) => rejections.push(err.to_string()),
                    crate::Event::Rejected { path, error } => {
                        rejections.push(format!("{}: {error}", path.display()));
                    }
                    _ => {}
                }
            }
            if !rejections.is_empty() {
                return Err(rejections.join("; "));
            }
            if session.graph().is_none() {
                return Err("forked capsule scene did not load".to_owned());
            }
            Ok(session)
        })();

        match fork_attempt {
            Ok(session) => {
                return Ok(OpenedCapsuleSession {
                    session,
                    trust: verified.trust,
                    forked_overlay: true,
                    warnings,
                });
            }
            Err(why) if fork_mode == CapsuleForkMode::RequireFork => return Err(why),
            Err(why) => {
                warnings.push(format!(
                    "opened compiled zero-trust bundle (read-only) because live source fork failed: {why}"
                ));
            }
        }
    }

    let trust = verified.trust.clone();
    let loaded = Session::open_verified_capsule(
        verified,
        backend,
        clamped,
        entelechy_gpu::Wait::blocking(),
        false,
        &policy,
    )?;
    warnings.extend(loaded.said);
    Ok(OpenedCapsuleSession {
        session: loaded.session,
        trust,
        forked_overlay: false,
        warnings,
    })
}

#[cfg(feature = "documents")]
fn materialize_fork_fields(
    kept: &crate::Kept,
    root_scene: &std::path::Path,
    sources: &[(String, String)],
    bundle_inputs: &[(String, entelechy_kernel::FieldData)],
) -> Result<(), String> {
    if bundle_inputs.is_empty() {
        return Ok(());
    }
    let Some(root_dir) = root_scene.parent() else {
        return Ok(());
    };
    for (rel, text) in sources {
        if !rel.to_ascii_lowercase().ends_with(".esn") {
            continue;
        }
        let Ok(doc) = entelechy_language::parse_document(text) else {
            continue;
        };
        let doc_clean = clean_source_path(rel)?;
        let doc_dir = std::path::Path::new(&doc_clean)
            .parent()
            .filter(|p| !p.as_os_str().is_empty());
        for input in &doc.inputs {
            let Some(file_lit) = &input.file else {
                continue;
            };
            if !file_lit.value.to_ascii_lowercase().ends_with(".field") {
                continue;
            }
            let joined = match doc_dir {
                Some(d) => d.join(&file_lit.value),
                None => PathBuf::from(&file_lit.value),
            };
            let rel_field = joined.to_string_lossy().replace('\\', "/");
            let Ok(clean) = clean_source_path(&rel_field) else {
                continue;
            };
            let dest = root_dir.join(&clean);
            if crate::Store::kind(kept, &dest).is_some() {
                continue;
            }
            let suffix = format!("/{}", input.name.value);
            let matched = bundle_inputs
                .iter()
                .find(|(name, _)| *name == input.name.value)
                .or_else(|| {
                    bundle_inputs
                        .iter()
                        .find(|(name, _)| name.ends_with(&suffix))
                });
            if let Some((_, data)) = matched {
                let encoded = entelechy_formats::file::encode_data(data);
                crate::Store::write(kept, &dest, &encoded)
                    .map_err(|e| format!("failed to materialize forked field `{clean}`: {e}"))?;
            }
        }
    }
    Ok(())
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

    #[test]
    fn open_verified_capsule_session_auto_forks_editable_overlay_and_handles_no_source() {
        let mut src_session = sample_scene_session();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x55; 48]);

        // 1. Forkable capsule opens directly into an editable in-memory overlay with parent lineage.
        let forkable_wire = src_session
            .pack_capsule(Some("Forkable Capsule"), None, true, true, Vec::new(), &kp)
            .expect("pack forkable")
            .encode();
        let verified = Capsule::verify(&forkable_wire).expect("verify forkable");
        let parent_hash = verified.trust.world_hash;
        let opts = crate::SessionOptions::default();

        let mut opened =
            open_verified_capsule_session(verified, &opts, "cpu", CapsuleForkMode::Auto)
                .expect("open auto fork");
        assert!(opened.forked_overlay);
        assert!(opened.warnings.is_empty());
        assert_eq!(opened.session.forked_from(), Some(parent_hash));
        assert!(opened.session.graph().is_some());

        // Re-packing the forked overlay automatically inherits parent_world_hash!
        let child = opened
            .session
            .pack_capsule(Some("Child Capsule"), None, true, true, Vec::new(), &kp)
            .expect("pack child");
        let child_verified = Capsule::verify(&child.encode()).expect("verify child");
        assert_eq!(child_verified.trust.parent_world_hash, Some(parent_hash));

        // 2. BundleOnly mode opens compiled bundle read-only without forking.
        let verified_ro = Capsule::verify(&forkable_wire).expect("verify ro");
        let opened_ro =
            open_verified_capsule_session(verified_ro, &opts, "cpu", CapsuleForkMode::BundleOnly)
                .expect("open bundle only");
        assert!(!opened_ro.forked_overlay);
        assert_eq!(opened_ro.session.forked_from(), None);
        assert!(opened_ro.session.capsule_trust().is_some());

        // 3. `--no-source` capsule opens cleanly in Auto (read-only bundle) and refuses RequireFork.
        let nosrc_wire = src_session
            .pack_capsule(Some("Closed Capsule"), None, false, true, Vec::new(), &kp)
            .expect("pack no-source")
            .encode();
        let verified_ns = Capsule::verify(&nosrc_wire).expect("verify no-source");
        let opened_ns =
            open_verified_capsule_session(verified_ns, &opts, "cpu", CapsuleForkMode::Auto)
                .expect("open no-source auto");
        assert!(!opened_ns.forked_overlay);
        assert!(opened_ns.session.capsule_trust().is_some());

        let verified_ns2 = Capsule::verify(&nosrc_wire).expect("verify no-source 2");
        let err =
            open_verified_capsule_session(verified_ns2, &opts, "cpu", CapsuleForkMode::RequireFork)
                .err()
                .expect("require fork must refuse --no-source");
        assert!(err.contains("--no-source"), "unexpected error: {err}");
    }

    #[test]
    fn materialize_fork_overlay_avoids_disk_collision_and_binds_world_hash() {
        let parent = sha256(b"collision-guard-parent");
        let hash_tag = encode_hex(&parent[..6]);
        let decoy = std::env::temp_dir()
            .join("entelechy-fork")
            .join(format!("same-title-{hash_tag}"));
        std::fs::create_dir_all(&decoy).expect("create decoy dir");
        std::fs::write(decoy.join("secret.txt"), b"should-not-leak").expect("write decoy file");

        let sources = vec![(
            "scene.esn".to_owned(),
            "kernel k@1 { requires { field.write; } output out: Image; compute { return vec4(1.0); } }\nnode n: k@1 { domain = vec2(2, 2); }\noutput main <- n.out;\n"
                .to_owned(),
        )];
        let under = Arc::new(crate::Disk::default());
        let (kept, root_scene) =
            materialize_fork_overlay(&sources, parent, Some("Same Title"), under)
                .expect("materialize overlay");
        let root_dir = root_scene.parent().expect("overlay root dir");
        assert!(
            root_dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(&hash_tag)),
            "virtual root should carry world_hash tag: {}",
            root_dir.display()
        );
        assert_ne!(
            root_dir,
            decoy.as_path(),
            "virtual root must sidestep pre-existing disk directory"
        );
        assert!(
            kept.read(&root_dir.join("secret.txt")).is_err(),
            "decoy disk file must not bleed into forked overlay"
        );

        let _ = std::fs::remove_dir_all(&decoy);
    }

    #[test]
    fn stripped_capsule_executes_bit_identically_and_preserves_public_params() {
        let mem = Arc::new(crate::Memory::default());
        let root = PathBuf::from("/virtual/strip_test/scene.esn");
        let kernel = PathBuf::from("/virtual/strip_test/kernels/shade.ent");
        mem.write(
            &kernel,
            br#"struct ProprietaryBrdf {
    secret_albedo: Float;
    secret_tint: Float;
}

fn secret_curve(x: Float) -> Float {
    let secret_temp = x * 0.5 + 0.125;
    return secret_temp;
}

kernel studio.proprietary_shade@1 {
    requires { field.write; }
    output proprietary_color: Image;
    param secret_gain: Float = 1.0;
    compute {
        let mat = ProprietaryBrdf {
            secret_albedo: secret_curve(secret_gain),
            secret_tint: 0.25,
        };
        let p = coord();
        return vec4(mat.secret_albedo, mat.secret_tint, float(p.x) * 0.125, 1.0);
    }
}
"#,
        )
        .expect("write kernel");
        mem.write(
            &root,
            br#"use "kernels/shade.ent";

param exposure: Float = 0.8;

node secret_pass: studio.proprietary_shade@1 {
    domain = vec2(4, 4);
    secret_gain = exposure;
}

output picture <- secret_pass.proprietary_color;
"#,
        )
        .expect("write scene");

        let built =
            Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking()).expect("cpu");
        let mut session = Session::open_in(mem, &root, None, built.runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "scene must load: {events:?}");

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x99; 48]);
        let normal_wire = session
            .pack_capsule_with_options(
                Some("Protected World"),
                None,
                CapsulePackOptions {
                    include_sources: false,
                    include_proofs: true,
                    strip_symbols: false,
                },
                Vec::new(),
                &kp,
            )
            .expect("pack normal")
            .encode();
        let stripped_wire = session
            .pack_capsule_with_options(
                Some("Protected World"),
                None,
                CapsulePackOptions {
                    include_sources: true,
                    include_proofs: true,
                    strip_symbols: true,
                },
                Vec::new(),
                &kp,
            )
            .expect("pack stripped")
            .encode();

        let verified = Capsule::verify(&stripped_wire).expect("verify stripped");
        assert!(!verified.trust.forkable);
        assert_eq!(verified.trust.source_count, 0);
        assert!(verified.trust.packages.is_empty());
        assert_eq!(verified.trust.proofs.len(), 1);
        assert_eq!(verified.trust.proofs[0].kernel_id, "k.m0@1");

        // Zero internal symbols leak into the compressed/raw capsule payload.
        let bundle_wire = verified.bundle.encode();
        let bundle_text = String::from_utf8_lossy(&bundle_wire);
        for secret in [
            "ProprietaryBrdf",
            "secret_albedo",
            "secret_tint",
            "secret_curve",
            "secret_temp",
            "proprietary_shade",
            "proprietary_color",
            "secret_gain",
            "secret_pass",
        ] {
            assert!(
                !bundle_text.contains(secret),
                "stripped bundle wire leaked `{secret}`"
            );
        }

        // Open both capsules under zero-trust sandbox and verify bit-identical output
        // both with defaults and after overriding the public `exposure` parameter.
        let policy = SandboxPolicy::zero_trust();
        let mut a = Session::open_capsule(
            &normal_wire,
            "cpu",
            Limits::default(),
            entelechy_gpu::Wait::blocking(),
            false,
            &policy,
        )
        .expect("open normal")
        .session;
        let mut b = Session::open_capsule(
            &stripped_wire,
            "cpu",
            Limits::default(),
            entelechy_gpu::Wait::blocking(),
            false,
            &policy,
        )
        .expect("open stripped")
        .session;

        let ctx = entelechy_abi::Context::default();
        let read_picture = |s: &mut Session| -> Vec<u32> {
            let report = s.evaluate(&ctx).expect("evaluate capsule");
            let handle = report
                .outputs
                .iter()
                .find(|(n, _)| n == "picture")
                .map(|(_, h)| *h)
                .expect("picture output");
            s.runtime()
                .host()
                .data(handle)
                .expect("read picture FieldData")
                .storage()
                .to_vec()
        };
        let out_a1 = read_picture(&mut a);
        let out_b1 = read_picture(&mut b);
        assert_eq!(out_a1, out_b1, "default pixels must be bit-identical");

        a.set_param("exposure", entelechy_abi::Value::Float(0.25))
            .expect("set_param normal");
        b.set_param("exposure", entelechy_abi::Value::Float(0.25))
            .expect("set_param stripped");
        let out_a2 = read_picture(&mut a);
        let out_b2 = read_picture(&mut b);
        assert_eq!(
            out_a2, out_b2,
            "overridden param pixels must be bit-identical"
        );
        assert_ne!(out_a1, out_a2, "exposure override must affect output");
    }

    #[test]
    fn multiverse_stage_spawns_multiple_pq_capsules_switches_provenance_sleeps_and_forks_in_place()
    {
        let pack_color_capsule = |tag: &str, title: &str, rgb: &str, seed_byte: u8| -> Vec<u8> {
            let dir = std::env::temp_dir()
                .join(format!("entelechy-mv-capsule-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("kernels")).unwrap();
            // Intentionally use the SAME KernelId (`paint@1`) across capsules to verify
            // per-workspace `Arc<KernelVersion>` switching with zero collisions.
            std::fs::write(
                dir.join("kernels/paint.ent"),
                format!(
                    "kernel paint@1 {{\n\
                        requires {{ field.write; }}\n\
                        output picture: Image;\n\
                        compute {{ return vec4({rgb}, 1.0); }}\n\
                    }}\n"
                ),
            )
            .unwrap();
            std::fs::write(
                dir.join("scene.esn"),
                "use \"kernels/paint.ent\";\n\
                 node p: paint@1 {\n\
                     domain = vec2(8, 8);\n\
                 }\n\
                 output picture <- p.picture;\n",
            )
            .unwrap();
            let opts = crate::SessionOptions {
                scene: Some(dir.join("scene.esn")),
                backend: Some("cpu".to_owned()),
                ..Default::default()
            };
            let mut s = opts.open("cpu").expect("open temp scene");
            let events = s.sync();
            assert!(s.graph().is_some(), "temp scene must load: {events:?}");
            let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[seed_byte; 48]);
            let cap = s
                .pack_capsule(Some(title), None, true, true, Vec::new(), &kp)
                .expect("pack capsule");
            let _ = std::fs::remove_dir_all(&dir);
            cap.encode()
        };

        let wire_a = pack_color_capsule("a", "Crimson World", "0.9, 0.1, 0.1", 0x11);
        let wire_b = pack_color_capsule("b", "Emerald World", "0.1, 0.85, 0.2", 0x22);
        let wire_c = pack_color_capsule("c", "Azure World", "0.1, 0.2, 0.95", 0x33);

        let verified_a = Capsule::verify(&wire_a).expect("verify a");
        let verified_b = Capsule::verify(&wire_b).expect("verify b");
        let verified_c = Capsule::verify(&wire_c).expect("verify c");
        let hash_a = verified_a.trust.world_hash;
        let hash_b = verified_b.trust.world_hash;
        let hash_c = verified_c.trust.world_hash;

        // Write capsule C to disk to also verify `universe_spawn(scene: Some(path.entc))`.
        let tmp_c =
            std::env::temp_dir().join(format!("entelechy-mv-spawn-c-{}.entc", std::process::id()));
        std::fs::write(&tmp_c, &wire_c).unwrap();

        let policy = SandboxPolicy::zero_trust();
        let mut session = Session::open_capsule(
            &wire_a,
            "cpu",
            Limits::default(),
            entelechy_gpu::Wait::blocking(),
            false,
            &policy,
        )
        .expect("open capsule A")
        .session;

        session
            .universe_spawn_capsule("emerald", verified_b, &policy, false, true, None)
            .expect("spawn capsule B onto stage");
        session
            .universe_spawn(crate::UniverseSpawnRequest {
                name: "azure".to_owned(),
                scene: Some(tmp_c.clone()),
                stage: true,
                ..crate::UniverseSpawnRequest::default()
            })
            .expect("spawn capsule C via universe_spawn(.entc)");
        let _ = std::fs::remove_file(&tmp_c);

        assert!(session.stage_is_active());
        assert_eq!(session.stage_tile_count(), 3);
        let st = session.stage_status();
        assert_eq!(st.tiles[0].scene_root.as_deref(), Some("Crimson World"));
        assert_eq!(st.tiles[1].scene_root.as_deref(), Some("Emerald World"));
        assert_eq!(st.tiles[2].scene_root.as_deref(), Some("Azure World"));

        // Evaluate all three tiles in one shared Session (including `sync_due = true`
        // as used by the live 4 Hz hot-reload poll) and verify distinct outputs.
        let ctx = entelechy_abi::Context::default();
        let stage_frame = session.evaluate_stage_frame_with_sync(&ctx, &ctx, 256, 256, 1.0, true);
        assert_eq!(stage_frame.tiles.len(), 3);
        let pixels: Vec<Vec<u32>> = stage_frame
            .tiles
            .iter()
            .map(|tile| {
                assert!(
                    tile.error.is_none(),
                    "tile {} errored: {:?}",
                    tile.branch,
                    tile.error
                );
                let h = tile.picture.expect("tile must produce a picture");
                session
                    .runtime()
                    .host()
                    .data(h)
                    .expect("read tile picture")
                    .storage()
                    .to_vec()
            })
            .collect();
        assert_ne!(
            pixels[0], pixels[1],
            "Crimson vs Emerald pixels must differ"
        );
        assert_ne!(pixels[1], pixels[2], "Emerald vs Azure pixels must differ");
        assert_ne!(pixels[0], pixels[2], "Crimson vs Azure pixels must differ");

        // Switching focus swaps per-workspace PQ trust and signed sources in O(1).
        assert_eq!(session.capsule_trust().map(|t| t.world_hash), Some(hash_a));
        session.stage_focus_index(1).expect("focus emerald");
        assert_eq!(session.capsule_trust().map(|t| t.world_hash), Some(hash_b));
        assert!(
            session
                .capsule_sources()
                .iter()
                .any(|(p, src)| p == "kernels/paint.ent" && src.contains("0.1, 0.85, 0.2"))
        );
        session.stage_focus_index(2).expect("focus azure");
        assert_eq!(session.capsule_trust().map(|t| t.world_hash), Some(hash_c));
        session.stage_focus_index(0).expect("focus crimson");
        assert_eq!(session.capsule_trust().map(|t| t.world_hash), Some(hash_a));

        // Read-only guards remain active on sealed capsule workspaces.
        assert!(
            session
                .universe_merge("emerald", Some("main"), None, false)
                .is_err()
        );
        assert!(session.universe_save(Some("main"), None).is_err());

        // Zero-trust policy rejects spawning a capsule requesting clipboard.read.
        let mut bad_bundle = Capsule::verify(&wire_b).unwrap().bundle;
        bad_bundle
            .feeds
            .push(("clip_in".to_owned(), crate::devices::CLIPBOARD.to_owned()));
        let kp_bad = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x44; 48]);
        let bad_cap = Capsule::pack_and_sign(
            bad_bundle,
            "Clipboard Probe".into(),
            None,
            Vec::new(),
            Vec::new(),
            &kp_bad,
        )
        .expect("pack bad");
        let bad_verified = Capsule::verify(&bad_cap.encode()).expect("verify bad");
        let err = session
            .universe_spawn_capsule("bad", bad_verified, &policy, false, true, None)
            .expect_err("zero-trust must reject clipboard.read capsule on stage");
        assert!(err.contains("clipboard.read"), "unexpected error: {err}");

        // Sleep + resume works cleanly across capsule branches.
        let slept = session.universe_sleep(Some("azure")).expect("sleep azure");
        assert!(slept.slept_branches.iter().any(|b| b == "azure"));

        // Forking the focused capsule tile in-place makes THAT tile writable while
        // keeping sibling capsule tiles sealed with their original PQ provenance.
        session.stage_focus_index(1).expect("focus emerald");
        let under: Arc<dyn crate::Store> = Arc::new(crate::Memory::default());
        let fork_msg = session
            .fork_capsule_in_place(Some("emerald_remix"), under)
            .expect("in-place fork of focused tile");
        assert!(fork_msg.contains("Emerald World"));
        assert!(session.capsule_trust().is_none());
        assert_eq!(session.forked_from(), Some(hash_b));

        // Sibling tile 0 (`main`) still preserves its sealed Crimson PQ trust!
        session.stage_focus_index(0).expect("focus crimson");
        assert_eq!(session.capsule_trust().map(|t| t.world_hash), Some(hash_a));

        // Dropping an inactive capsule branch releases its workspace cleanly.
        let dropped = session.universe_drop("azure").expect("drop azure");
        assert_eq!(dropped.dropped_branch, "azure");
        assert_eq!(session.stage_tile_count(), 2);
    }

    #[test]
    fn multiverse_spawn_capsule_enforces_sandbox_work_and_memory_bounds() {
        let pack_loop_capsule =
            |loops: u32, extra_words: usize, title: &str, seed: u8| -> Vec<u8> {
                let mem = Arc::new(crate::Memory::default());
                let root = PathBuf::from("scene.esn");
                mem.write(
                    &PathBuf::from("kernels/work.ent"),
                    format!(
                        r#"kernel mv.work@1 {{
    requires {{ field.write; time.read; }}
    output out: Image;
    compute {{
        let seed = float(element()) * 0.001 + time();
        let acc = loop {loops} with s = seed {{ sin(s) * 0.5 + 0.5 }};
        return vec4(acc, 0.2, 0.4, 1.0);
    }}
}}
"#
                    )
                    .as_bytes(),
                )
                .expect("write kernel");
                mem.write(
                    &root,
                    br#"use "kernels/work.ent";

node img: mv.work@1 {
    domain = vec2(2, 2);
}

output result <- img.out;
"#,
                )
                .expect("write scene");
                let built =
                    Session::build("cpu", Limits::default(), entelechy_gpu::Wait::blocking())
                        .expect("cpu");
                let mut s = Session::open_in(mem, &root, None, built.runtime);
                let events = s.sync();
                assert!(s.graph().is_some(), "scene must load: {events:?}");
                let mut bundle = s.bundle_default_fonts().expect("bundle");
                if extra_words > 0 {
                    let field = entelechy_abi::FieldData::new(
                        entelechy_abi::Schema::new(vec![entelechy_abi::Scalar::Int]),
                        entelechy_abi::Domain::Rows(extra_words as u32),
                    )
                    .expect("extra field");
                    bundle.inputs.push(("payload".into(), field));
                }
                let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[seed; 48]);
                Capsule::pack_and_sign(bundle, title.into(), None, Vec::new(), Vec::new(), &kp)
                    .expect("pack")
                    .encode()
            };

        // Open a trusted document session with a generous baseline work budget (500M).
        let mem = Arc::new(crate::Memory::default());
        let root = PathBuf::from("scene.esn");
        mem.write(
            &PathBuf::from("kernels/host.ent"),
            br#"kernel host.ok@1 {
    requires { field.write; time.read; }
    output out: Image;
    compute {
        let seed = float(element()) * 0.001 + time();
        let acc = loop 1500 with s = seed { sin(s) * 0.5 + 0.5 };
        return vec4(acc, 0.5, 0.5, 1.0);
    }
}
"#,
        )
        .expect("write host kernel");
        mem.write(
            &root,
            br#"use "kernels/host.ent";

node img: host.ok@1 {
    domain = vec2(2, 2);
}

output result <- img.out;
"#,
        )
        .expect("write host scene");
        let high_limits = Limits {
            words: 16_000_000,
            work: 500_000_000,
            small: 0,
        };
        let built =
            Session::build("cpu", high_limits, entelechy_gpu::Wait::blocking()).expect("cpu");
        let mut session = Session::open_in(mem, &root, None, built.runtime);
        let events = session.sync();
        assert!(
            session.graph().is_some(),
            "host scene must load: {events:?}"
        );
        assert_eq!(session.runtime().host().work(), 500_000_000);

        // 1. Oversized bundled assets must be rejected before mounting on the shared stage.
        let heavy_wire = pack_loop_capsule(4, 256, "Heavy Capsule", 0x61);
        let heavy_verified = Capsule::verify(&heavy_wire).expect("verify heavy");
        let tight_mem_policy = SandboxPolicy {
            max_words: 64,
            ..SandboxPolicy::zero_trust()
        };
        let err = session
            .universe_spawn_capsule(
                "heavy",
                heavy_verified,
                &tight_mem_policy,
                false,
                true,
                None,
            )
            .expect_err("oversized bundled capsule must be refused");
        assert!(
            err.contains("exceeding sandbox cap"),
            "unexpected error: {err}"
        );
        assert_eq!(session.runtime().host().work(), 500_000_000);

        // 2. Spawning a sandboxed capsule with a stricter work cap clamps host work ONLY
        //    while that capsule world is active, and enforces it during execution.
        //    (1500 >= WORK_BLOCK(1024) so work is accounted; 2*2*1500 = 6,000 > cap 2,000.)
        let tight_wire = pack_loop_capsule(1500, 0, "Tight Work Capsule", 0x62);
        let tight_verified = Capsule::verify(&tight_wire).expect("verify tight");
        let tight_work_policy = SandboxPolicy {
            max_work: 2_000,
            ..SandboxPolicy::zero_trust()
        };
        session
            .universe_spawn_capsule(
                "tight",
                tight_verified,
                &tight_work_policy,
                false,
                true,
                None,
            )
            .expect("spawn tight capsule");

        // HEAD remained on `main`: trusted baseline work cap is preserved.
        assert_eq!(session.runtime().host().work(), 500_000_000);

        // Focusing the sandboxed capsule tile clamps host work to 2,000; switching back restores 500M.
        session.stage_focus_index(1).expect("focus tight");
        assert_eq!(session.runtime().host().work(), 2_000);
        session.stage_focus_index(0).expect("focus main");
        assert_eq!(session.runtime().host().work(), 500_000_000);

        // Evaluating the mixed stage runs `main` (6,000 iters < 500M -> succeeds) while
        // `tight` (6,000 iters > 2,000 -> fails with work-limit error), and leaves `main`
        // restored to its 500M baseline afterwards.
        let ctx = entelechy_abi::Context::default();
        let frame = session.evaluate_stage_frame_with_sync(&ctx, &ctx, 64, 64, 1.0, false);
        assert_eq!(frame.tiles.len(), 2);
        assert!(
            frame.tiles[0].error.is_none(),
            "trusted main tile should succeed: {:?}",
            frame.tiles[0].error
        );
        assert!(
            frame.tiles[1].error.is_some(),
            "sandboxed tight tile must fail under its 2,000-iteration work cap"
        );
        assert_eq!(session.runtime().host().work(), 500_000_000);
    }
}
