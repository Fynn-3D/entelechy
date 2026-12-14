//! Binary wire format, signing, and zero-trust structural verification for
//! Post-Quantum Entelechy World Capsules (`.entc`).

use std::collections::BTreeSet;

use entelechy_ir::{IrHash, Sha256};
use entelechy_pq::{PqKeyPair, PqPublicKey, SuiteId, encode_hex, sha256};

use crate::bundle::Bundle;
use crate::hash::{compute_bundle_manifest, hash_bytes, hash_str, hash_u32, hash_u64};

/// Sixteen-byte binary header identifying an Entelechy PQ World Capsule (`.entc`).
pub const CAPSULE_MAGIC: &[u8; 16] = b"ENTCAPSULE\0\0\0\0\0\0";

/// Legacy v1 PQ World Capsule wire format version (without package lineage).
pub const CAPSULE_VERSION_V1: u32 = 1;

/// Current PQ World Capsule wire format version (with cryptographic `.entpkg`
/// dependency lineage).
pub const CAPSULE_VERSION: u32 = 2;

/// Domain-separation context string bound into every capsule signature.
pub const CAPSULE_SIGN_CTX: &[u8] = b"entelechy.capsule.v1";

/// Hard upper bound on an encoded capsule payload (128 MiB).
pub const MAX_CAPSULE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum number of IR hash entries permitted in a capsule header.
const MAX_CAPSULE_MODULES: usize = 65_536;

/// Maximum number of declared capability strings permitted in a capsule header.
const MAX_CAPSULE_CAPS: usize = 1024;

/// Maximum number of proof certificates carried by a capsule.
const MAX_CAPSULE_PROOFS: usize = 4096;

/// Maximum number of signed source documents carried by a capsule.
const MAX_CAPSULE_SOURCES: usize = 4096;

/// Maximum number of `.entpkg` dependency lineage records carried by a capsule.
const MAX_CAPSULE_PACKAGES: usize = 1024;

/// Maximum byte length of a single text metadata field or source file (16 MiB).
const MAX_TEXT_BYTES: usize = 16 * 1024 * 1024;

/// Returns `true` when `bytes` begins with [`CAPSULE_MAGIC`].
pub fn is_capsule_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= CAPSULE_MAGIC.len() && &bytes[..CAPSULE_MAGIC.len()] == CAPSULE_MAGIC
}

/// Validates and normalizes a capsule source document's relative path,
/// rejecting empty names, `..`, leading slashes, drive prefixes, dot-hidden
/// segments, and control characters.
pub fn clean_source_path(raw: &str) -> Result<String, String> {
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') || normalized.contains(':') {
        return Err(format!("capsule source `{raw}` must be a relative path"));
    }
    let mut parts = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." || seg.starts_with('.') || seg.chars().any(|c| c.is_control()) {
            return Err(format!(
                "capsule source `{raw}` contains disallowed path segment `{seg}`"
            ));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err("capsule source path is empty".into());
    }
    Ok(parts.join("/"))
}

/// A proof certificate carried inside a signed capsule (for example an interval
/// invariant proof or an E-Graph equivalence certificate).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapsuleProof {
    /// Target Kernel identifier (`name@version`).
    pub kernel_id: String,
    /// Proof category (e.g. `"interval-invariant"`, `"egraph-equiv"`).
    pub kind: String,
    /// Concise human-readable proof summary.
    pub summary: String,
    /// 256-bit digest binding the proof payload.
    pub digest: [u8; 32],
}

/// Cryptographic lineage entry binding an `.entpkg` capability package used to
/// build a `.entc` World Capsule: package name, edition, canonical `pkg_hash`,
/// and (when built from a PQ-signed `.entpkg`) the package author's public key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageLineage {
    /// Package name without `.entpkg` suffix (e.g. `"rt_cinema"`).
    pub name: String,
    /// Manifest edition (`package name@edition`).
    pub edition: u32,
    /// Canonical 256-bit content hash (`pkg_hash`) of the package's files.
    pub pkg_hash: [u8; 32],
    /// Post-quantum suite of the package author when built from a signed `.entpkg`.
    pub author_suite: Option<SuiteId>,
    /// Package author's post-quantum public key when built from a signed `.entpkg`.
    pub author_pubkey: Option<PqPublicKey>,
}

impl PackageLineage {
    /// Full 64-character lowercase hex encoding of `pkg_hash`.
    pub fn pkg_hash_hex(&self) -> String {
        encode_hex(&self.pkg_hash)
    }

    /// Content-addressed package URI (`entpkg://<64-hex>`).
    pub fn uri(&self) -> String {
        format!("entpkg://{}", self.pkg_hash_hex())
    }

    /// Short stable package author fingerprint (`pq:<16-hex>`), when signed.
    pub fn author_fingerprint(&self) -> Option<String> {
        self.author_pubkey.as_ref().map(PqPublicKey::fingerprint)
    }
}

/// Verified cryptographic identity, capability manifest, and sandbox status of
/// a loaded [`Capsule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapsuleTrust {
    /// Post-quantum signature suite that signed the capsule.
    pub suite: SuiteId,
    /// Signer's post-quantum public key.
    pub author_pubkey: PqPublicKey,
    /// Short stable author fingerprint (`pq:<16-hex>`).
    pub author_fingerprint: String,
    /// Canonical 256-bit semantic content hash of the world.
    pub world_hash: [u8; 32],
    /// Optional parent `world_hash` when forked from an earlier capsule.
    pub parent_world_hash: Option<[u8; 32]>,
    /// Human-readable world title.
    pub title: String,
    /// Sorted `(KernelId, IrHash)` semantic identity map of every Kernel in the world.
    pub ir_hashes: Vec<(String, IrHash)>,
    /// Sorted canonical capability list required by Kernels and Host devices.
    pub capabilities: Vec<String>,
    /// Peak per-element loop iteration budget across all Kernels in the world.
    pub max_budget: u32,
    /// Signed proof certificates attached to the capsule.
    pub proofs: Vec<CapsuleProof>,
    /// Cryptographic `.entpkg` capability packages referenced when compiling this world.
    pub packages: Vec<PackageLineage>,
    /// Whether the capsule carries signed source documents enabling `:fork`.
    pub forkable: bool,
    /// Number of signed source documents carried by the capsule.
    pub source_count: usize,
    /// Whether [`crate::SandboxPolicy::enforce_bounds`] validated and clamped this capsule.
    pub sandboxed: bool,
}

impl CapsuleTrust {
    /// Full 64-character lowercase hex encoding of `world_hash`.
    pub fn world_hash_hex(&self) -> String {
        encode_hex(&self.world_hash)
    }

    /// Abbreviated 12-character hex prefix of `world_hash`.
    pub fn world_hash_short(&self) -> String {
        encode_hex(&self.world_hash[..6])
    }

    /// Full 64-character hex encoding of `parent_world_hash`, if present.
    pub fn parent_world_hash_hex(&self) -> Option<String> {
        self.parent_world_hash.as_ref().map(|h| encode_hex(h))
    }

    /// Compact trust badge suitable for window titles and status bars.
    pub fn badge_label(&self) -> String {
        let mode = if self.sandboxed {
            "zero-trust"
        } else {
            "verified"
        };
        format!(
            "[{} · {} · {mode}]",
            self.author_fingerprint,
            self.suite.name()
        )
    }
}

/// A signed Post-Quantum Entelechy World Capsule (`.entc`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capsule {
    /// Wire format version ([`CAPSULE_VERSION`]).
    pub version: u32,
    /// Post-quantum signature suite.
    pub suite: SuiteId,
    /// Author's post-quantum public key.
    pub author_pubkey: PqPublicKey,
    /// Human-readable world title.
    pub title: String,
    /// Canonical 256-bit semantic world hash.
    pub world_hash: [u8; 32],
    /// Optional parent `world_hash` for cryptographic fork lineage.
    pub parent_world_hash: Option<[u8; 32]>,
    /// Sorted `(KernelId, IrHash)` semantic identity map.
    pub ir_hashes: Vec<(String, IrHash)>,
    /// Sorted union of required Kernel ABI and Host device capabilities.
    pub capabilities: Vec<String>,
    /// Maximum declared Kernel loop budget across all modules.
    pub max_budget: u32,
    /// Proof certificates attached by the author.
    pub proofs: Vec<CapsuleProof>,
    /// Cryptographic `.entpkg` dependency lineage entries (v2+).
    pub packages: Vec<PackageLineage>,
    /// Optional signed project sources `(relative_path, utf8_text)`, root scene first.
    pub sources: Vec<(String, String)>,
    /// Encoded compiled [`Bundle`] payload.
    pub bundle_bytes: Vec<u8>,
    /// Post-quantum signature over [`Capsule::signing_digest`] under [`CAPSULE_SIGN_CTX`].
    pub signature: Vec<u8>,
}

/// Unsigned Post-Quantum World Capsule ready for detached client-side signing.
///
/// Carries the canonical unsigned [`Capsule`] (with empty `signature`) and its
/// 256-bit [`Capsule::signing_digest`] so a headless host can compile, certify
/// IR proofs, and compute the canonical payload while the author's private key
/// stays on the client device to sign only the 32-byte digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedCapsule {
    /// Canonical unsigned capsule (`signature` is empty).
    pub capsule: Capsule,
    /// 256-bit digest to be signed under [`CAPSULE_SIGN_CTX`].
    pub signing_digest: [u8; 32],
}

impl PreparedCapsule {
    /// Full 64-character lowercase hex encoding of `signing_digest`.
    pub fn signing_digest_hex(&self) -> String {
        encode_hex(&self.signing_digest)
    }

    /// Full 64-character lowercase hex encoding of `world_hash`.
    pub fn world_hash_hex(&self) -> String {
        encode_hex(&self.capsule.world_hash)
    }

    /// Canonical wire encoding of the unsigned capsule (empty signature).
    pub fn encode_unsigned(&self) -> Vec<u8> {
        self.capsule.encode()
    }

    /// Verifies `signature` against `author_pubkey` over `signing_digest` under
    /// [`CAPSULE_SIGN_CTX`] and seals the final signed [`Capsule`].
    pub fn seal(self, signature: Vec<u8>) -> Result<Capsule, String> {
        self.capsule.seal_signature(signature)
    }
}

/// Output of [`Capsule::verify`]: verified trust metadata, decoded validated
/// [`Bundle`], and verified signed sources.
#[derive(Clone, Debug)]
pub struct VerifiedCapsule {
    /// Cryptographically and structurally verified trust metadata.
    pub trust: CapsuleTrust,
    /// Decoded compiled world bundle whose modules passed `entelechy_ir::validate`.
    pub bundle: Bundle,
    /// Signed relative project sources (root `.esn` first), empty if non-forkable.
    pub sources: Vec<(String, String)>,
}

impl Capsule {
    /// Prepares a canonical unsigned [`PreparedCapsule`] bound to
    /// `author_pubkey` (with empty `.entpkg` lineage) without requiring the
    /// author's secret key.
    pub fn prepare(
        bundle: Bundle,
        title: String,
        parent_world_hash: Option<[u8; 32]>,
        sources: Vec<(String, String)>,
        proofs: Vec<CapsuleProof>,
        author_pubkey: PqPublicKey,
    ) -> Result<PreparedCapsule, String> {
        Self::prepare_with_packages(
            bundle,
            title,
            parent_world_hash,
            sources,
            proofs,
            Vec::new(),
            author_pubkey,
        )
    }

    /// Prepares a canonical unsigned [`PreparedCapsule`] carrying compiled IR,
    /// proofs, cryptographic `.entpkg` lineage, and optional sources bound to
    /// `author_pubkey` without requiring the author's secret key.
    pub fn prepare_with_packages(
        bundle: Bundle,
        title: String,
        parent_world_hash: Option<[u8; 32]>,
        sources: Vec<(String, String)>,
        proofs: Vec<CapsuleProof>,
        packages: Vec<PackageLineage>,
        author_pubkey: PqPublicKey,
    ) -> Result<PreparedCapsule, String> {
        if title.len() > MAX_TEXT_BYTES {
            return Err("capsule title exceeds maximum length".into());
        }
        if proofs.len() > MAX_CAPSULE_PROOFS {
            return Err("capsule exceeds maximum proof count".into());
        }
        if packages.len() > MAX_CAPSULE_PACKAGES {
            return Err("capsule exceeds maximum package lineage count".into());
        }
        if sources.len() > MAX_CAPSULE_SOURCES {
            return Err("capsule exceeds maximum source count".into());
        }
        let mut clean_packages = Vec::with_capacity(packages.len());
        let mut seen_pkgs = BTreeSet::new();
        for mut pkg in packages {
            pkg.name = crate::pkg::clean_package_name(&pkg.name)?;
            match (&pkg.author_suite, &pkg.author_pubkey) {
                (None, None) => {}
                (Some(s), Some(pk)) if pk.suite == *s => {}
                _ => {
                    return Err(format!(
                        "package lineage `{}` has mismatched author suite and public key",
                        pkg.name
                    ));
                }
            }
            if seen_pkgs.insert((pkg.name.clone(), pkg.edition, pkg.pkg_hash)) {
                clean_packages.push(pkg);
            }
        }
        clean_packages.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then(a.edition.cmp(&b.edition))
                .then(a.pkg_hash.cmp(&b.pkg_hash))
        });

        let mut clean_sources = Vec::with_capacity(sources.len());
        let mut seen_paths = BTreeSet::new();
        for (raw_path, text) in sources {
            let clean = clean_source_path(&raw_path)?;
            if text.len() > MAX_TEXT_BYTES {
                return Err(format!("capsule source `{clean}` exceeds maximum length"));
            }
            if !seen_paths.insert(clean.clone()) {
                return Err(format!("duplicate capsule source path `{clean}`"));
            }
            clean_sources.push((clean, text));
        }

        let manifest = compute_bundle_manifest(&bundle)?;
        let bundle_bytes = bundle.encode();
        let suite = author_pubkey.suite;

        let capsule = Self {
            version: CAPSULE_VERSION,
            suite,
            author_pubkey,
            title,
            world_hash: manifest.world_hash,
            parent_world_hash,
            ir_hashes: manifest.ir_hashes,
            capabilities: manifest.capabilities,
            max_budget: manifest.max_budget,
            proofs,
            packages: clean_packages,
            sources: clean_sources,
            bundle_bytes,
            signature: Vec::new(),
        };
        let signing_digest = capsule.signing_digest();
        Ok(PreparedCapsule {
            capsule,
            signing_digest,
        })
    }

    /// Attaches and verifies a detached Post-Quantum `signature` over this
    /// capsule's [`Self::signing_digest`] under [`CAPSULE_SIGN_CTX`].
    pub fn seal_signature(mut self, signature: Vec<u8>) -> Result<Self, String> {
        let expected_len = self.suite.sig_bytes();
        if signature.len() != expected_len {
            return Err(format!(
                "{} signature must be {expected_len} bytes, got {}",
                self.suite.name(),
                signature.len()
            ));
        }
        let digest = self.signing_digest();
        if !self
            .author_pubkey
            .verify(&digest, CAPSULE_SIGN_CTX, &signature)
        {
            return Err(format!(
                "post-quantum signature verification failed ({})",
                self.suite.name()
            ));
        }
        self.signature = signature;
        Ok(self)
    }

    /// Decodes an unsigned capsule produced by [`PreparedCapsule::encode_unsigned`],
    /// attaches and verifies `signature`, and returns the sealed [`Capsule`].
    pub fn seal_encoded(unsigned_bytes: &[u8], signature: &[u8]) -> Result<Self, String> {
        let unsigned = Self::decode(unsigned_bytes)?;
        if !unsigned.signature.is_empty() {
            return Err("capsule is already signed; expected an unsigned prepared capsule".into());
        }
        unsigned.seal_signature(signature.to_vec())
    }

    /// Packs `bundle`, metadata, optional proofs, and optional project sources
    /// into a Post-Quantum signed [`Capsule`] (with empty `.entpkg` lineage).
    pub fn pack_and_sign(
        bundle: Bundle,
        title: String,
        parent_world_hash: Option<[u8; 32]>,
        sources: Vec<(String, String)>,
        proofs: Vec<CapsuleProof>,
        keypair: &PqKeyPair,
    ) -> Result<Self, String> {
        Self::pack_and_sign_with_packages(
            bundle,
            title,
            parent_world_hash,
            sources,
            proofs,
            Vec::new(),
            keypair,
        )
    }

    /// Packs `bundle`, metadata, optional proofs, cryptographic `.entpkg`
    /// dependency lineage, and optional project sources into a Post-Quantum
    /// signed [`Capsule`].
    pub fn pack_and_sign_with_packages(
        bundle: Bundle,
        title: String,
        parent_world_hash: Option<[u8; 32]>,
        sources: Vec<(String, String)>,
        proofs: Vec<CapsuleProof>,
        packages: Vec<PackageLineage>,
        keypair: &PqKeyPair,
    ) -> Result<Self, String> {
        let prepared = Self::prepare_with_packages(
            bundle,
            title,
            parent_world_hash,
            sources,
            proofs,
            packages,
            keypair.public.clone(),
        )?;
        let signature = keypair.sign(&prepared.signing_digest, CAPSULE_SIGN_CTX)?;
        prepared.seal(signature)
    }

    /// Computes the 256-bit digest covered by the Post-Quantum signature.
    pub fn signing_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"entelechy.capsule.sign.v1\0");
        hash_u32(&mut h, self.version);
        h.update(&[self.suite.wire_id()]);
        hash_bytes(&mut h, &self.author_pubkey.bytes);
        hash_str(&mut h, &self.title);
        h.update(&self.world_hash);
        match &self.parent_world_hash {
            None => h.update(&[0]),
            Some(parent) => {
                h.update(&[1]);
                h.update(parent);
            }
        }
        hash_u32(&mut h, self.ir_hashes.len() as u32);
        for (id, ir) in &self.ir_hashes {
            hash_str(&mut h, id);
            h.update(ir.as_bytes());
        }
        hash_u32(&mut h, self.capabilities.len() as u32);
        for cap in &self.capabilities {
            hash_str(&mut h, cap);
        }
        hash_u32(&mut h, self.max_budget);
        hash_u32(&mut h, self.proofs.len() as u32);
        for proof in &self.proofs {
            hash_str(&mut h, &proof.kernel_id);
            hash_str(&mut h, &proof.kind);
            hash_str(&mut h, &proof.summary);
            h.update(&proof.digest);
        }
        hash_u32(&mut h, self.sources.len() as u32);
        for (path, text) in &self.sources {
            hash_str(&mut h, path);
            hash_str(&mut h, text);
        }
        if self.version >= CAPSULE_VERSION {
            hash_u32(&mut h, self.packages.len() as u32);
            for pkg in &self.packages {
                hash_str(&mut h, &pkg.name);
                hash_u32(&mut h, pkg.edition);
                h.update(&pkg.pkg_hash);
                match (&pkg.author_suite, &pkg.author_pubkey) {
                    (Some(suite), Some(pk)) => {
                        h.update(&[1, suite.wire_id()]);
                        hash_bytes(&mut h, &pk.bytes);
                    }
                    _ => h.update(&[0]),
                }
            }
        }
        hash_u64(&mut h, self.bundle_bytes.len() as u64);
        h.update(&sha256(&self.bundle_bytes));
        h.finalize()
    }

    /// Encodes the signed capsule into its canonical binary `.entc` byte stream.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bundle_bytes.len() + self.signature.len() + 4096);
        out.extend_from_slice(CAPSULE_MAGIC);
        put_u32(&mut out, self.version);
        out.push(self.suite.wire_id());
        put_bytes(&mut out, &self.author_pubkey.bytes);
        put_str(&mut out, &self.title);
        out.extend_from_slice(&self.world_hash);
        match &self.parent_world_hash {
            None => out.push(0),
            Some(parent) => {
                out.push(1);
                out.extend_from_slice(parent);
            }
        }
        put_u32(&mut out, self.ir_hashes.len() as u32);
        for (id, ir) in &self.ir_hashes {
            put_str(&mut out, id);
            out.extend_from_slice(ir.as_bytes());
        }
        put_u32(&mut out, self.capabilities.len() as u32);
        for cap in &self.capabilities {
            put_str(&mut out, cap);
        }
        put_u32(&mut out, self.max_budget);
        put_u32(&mut out, self.proofs.len() as u32);
        for proof in &self.proofs {
            put_str(&mut out, &proof.kernel_id);
            put_str(&mut out, &proof.kind);
            put_str(&mut out, &proof.summary);
            out.extend_from_slice(&proof.digest);
        }
        put_u32(&mut out, self.sources.len() as u32);
        for (path, text) in &self.sources {
            put_str(&mut out, path);
            put_str(&mut out, text);
        }
        if self.version >= CAPSULE_VERSION {
            put_u32(&mut out, self.packages.len() as u32);
            for pkg in &self.packages {
                put_str(&mut out, &pkg.name);
                put_u32(&mut out, pkg.edition);
                out.extend_from_slice(&pkg.pkg_hash);
                match (&pkg.author_suite, &pkg.author_pubkey) {
                    (Some(suite), Some(pk)) => {
                        out.push(1);
                        out.push(suite.wire_id());
                        put_bytes(&mut out, &pk.bytes);
                    }
                    _ => out.push(0),
                }
            }
        }
        put_bytes(&mut out, &self.bundle_bytes);
        put_bytes(&mut out, &self.signature);
        out
    }

    /// Decodes a binary `.entc` stream without verifying its signature or IR.
    /// Call [`Capsule::verify`] for untrusted input.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_CAPSULE_BYTES {
            return Err(format!(
                "capsule exceeds maximum size of {MAX_CAPSULE_BYTES} bytes"
            ));
        }
        let mut r = Reader::new(bytes);
        let magic = r.take(16)?;
        if magic != CAPSULE_MAGIC {
            return Err("not an Entelechy PQ World Capsule (bad magic header)".into());
        }
        let version = r.u32()?;
        if version != CAPSULE_VERSION_V1 && version != CAPSULE_VERSION {
            return Err(format!(
                "unsupported capsule version {version} (expected {CAPSULE_VERSION_V1} or {CAPSULE_VERSION})"
            ));
        }
        let suite_byte = r.u8()?;
        let suite = SuiteId::from_wire_id(suite_byte)
            .ok_or_else(|| format!("unknown post-quantum suite id `{suite_byte}`"))?;
        let pk_bytes = r.bytes(65_536)?;
        let author_pubkey = PqPublicKey::from_bytes(suite, pk_bytes)?;
        let title = r.string(MAX_TEXT_BYTES)?;
        let world_hash = r.arr32()?;
        let has_parent = r.u8()?;
        let parent_world_hash = match has_parent {
            0 => None,
            1 => Some(r.arr32()?),
            other => {
                return Err(format!("malformed capsule: invalid parent flag `{other}`"));
            }
        };

        let ir_count = r.u32()? as usize;
        if ir_count > MAX_CAPSULE_MODULES {
            return Err(format!("capsule declares too many IR modules ({ir_count})"));
        }
        let mut ir_hashes = Vec::with_capacity(ir_count);
        for _ in 0..ir_count {
            let id = r.string(4096)?;
            let digest = IrHash::from_bytes(r.arr32()?);
            ir_hashes.push((id, digest));
        }

        let cap_count = r.u32()? as usize;
        if cap_count > MAX_CAPSULE_CAPS {
            return Err(format!(
                "capsule declares too many capabilities ({cap_count})"
            ));
        }
        let mut capabilities = Vec::with_capacity(cap_count);
        for _ in 0..cap_count {
            capabilities.push(r.string(256)?);
        }
        let max_budget = r.u32()?;

        let proof_count = r.u32()? as usize;
        if proof_count > MAX_CAPSULE_PROOFS {
            return Err(format!("capsule declares too many proofs ({proof_count})"));
        }
        let mut proofs = Vec::with_capacity(proof_count);
        for _ in 0..proof_count {
            let kernel_id = r.string(4096)?;
            let kind = r.string(256)?;
            let summary = r.string(65_536)?;
            let digest = r.arr32()?;
            proofs.push(CapsuleProof {
                kernel_id,
                kind,
                summary,
                digest,
            });
        }

        let source_count = r.u32()? as usize;
        if source_count > MAX_CAPSULE_SOURCES {
            return Err(format!(
                "capsule declares too many source files ({source_count})"
            ));
        }
        let mut sources = Vec::with_capacity(source_count);
        let mut seen_paths = BTreeSet::new();
        for _ in 0..source_count {
            let raw_path = r.string(4096)?;
            let clean = clean_source_path(&raw_path)?;
            if clean != raw_path {
                return Err(format!(
                    "capsule source path `{raw_path}` is not normalized"
                ));
            }
            if !seen_paths.insert(clean.clone()) {
                return Err(format!("duplicate capsule source path `{clean}`"));
            }
            let text = r.string(MAX_TEXT_BYTES)?;
            sources.push((clean, text));
        }

        let mut packages = Vec::new();
        if version >= CAPSULE_VERSION {
            let pkg_count = r.u32()? as usize;
            if pkg_count > MAX_CAPSULE_PACKAGES {
                return Err(format!(
                    "capsule declares too many package lineage entries ({pkg_count})"
                ));
            }
            packages.reserve(pkg_count);
            for _ in 0..pkg_count {
                let raw_name = r.string(256)?;
                let name = crate::pkg::clean_package_name(&raw_name)?;
                let edition = r.u32()?;
                let pkg_hash = r.arr32()?;
                let has_author = r.u8()?;
                let (author_suite, author_pubkey) = match has_author {
                    0 => (None, None),
                    1 => {
                        let s_byte = r.u8()?;
                        let s = SuiteId::from_wire_id(s_byte).ok_or_else(|| {
                            format!("unknown package lineage PQ suite id `{s_byte}`")
                        })?;
                        let pk_bytes = r.bytes(65_536)?;
                        let pk = PqPublicKey::from_bytes(s, pk_bytes)?;
                        (Some(s), Some(pk))
                    }
                    other => {
                        return Err(format!(
                            "malformed capsule: invalid package author flag `{other}`"
                        ));
                    }
                };
                packages.push(PackageLineage {
                    name,
                    edition,
                    pkg_hash,
                    author_suite,
                    author_pubkey,
                });
            }
        }

        let bundle_bytes = r.bytes(MAX_CAPSULE_BYTES)?;
        let signature = r.bytes(65_536)?;
        if !r.is_empty() {
            return Err(format!(
                "malformed capsule: {} trailing bytes after signature",
                r.remaining()
            ));
        }

        Ok(Self {
            version,
            suite,
            author_pubkey,
            title,
            world_hash,
            parent_world_hash,
            ir_hashes,
            capabilities,
            max_budget,
            proofs,
            packages,
            sources,
            bundle_bytes,
            signature,
        })
    }

    /// Performs full zero-trust verification of a binary `.entc` capsule:
    /// 1. Bounds-checked binary decoding and source path validation.
    /// 2. NIST Post-Quantum signature verification (`ML-DSA-65` / `SLH-DSA`).
    /// 3. Compiled [`Bundle`] decoding and `entelechy_ir::validate` on every IR module.
    /// 4. Re-derivation and exact equality check of `world_hash`, `ir_hashes`,
    ///    `capabilities`, and `max_budget` against the signed header.
    pub fn verify(bytes: &[u8]) -> Result<VerifiedCapsule, String> {
        let capsule = Self::decode(bytes)?;
        let digest = capsule.signing_digest();
        let valid_sig = capsule
            .author_pubkey
            .verify(&digest, CAPSULE_SIGN_CTX, &capsule.signature);
        if !valid_sig {
            return Err(format!(
                "post-quantum signature verification failed ({})",
                capsule.suite.name()
            ));
        }

        let bundle = Bundle::decode(&capsule.bundle_bytes)
            .map_err(|e| format!("capsule bundle decode failed: {e}"))?;
        let computed = compute_bundle_manifest(&bundle)?;

        if computed.world_hash != capsule.world_hash {
            return Err(format!(
                "capsule world_hash mismatch: header {}, computed {}",
                encode_hex(&capsule.world_hash),
                encode_hex(&computed.world_hash)
            ));
        }
        if computed.ir_hashes != capsule.ir_hashes {
            return Err("capsule header IR hash list does not match decoded IR modules".into());
        }
        if computed.capabilities != capsule.capabilities {
            return Err(
                "capsule header capability manifest does not match decoded IR/Graph capabilities"
                    .into(),
            );
        }
        if computed.max_budget != capsule.max_budget {
            return Err(format!(
                "capsule header max_budget ({}) does not match decoded IR ({})",
                capsule.max_budget, computed.max_budget
            ));
        }
        crate::proof::verify_bundle_proofs(&bundle, &capsule.proofs)?;

        let author_fingerprint = capsule.author_pubkey.fingerprint();
        let source_count = capsule.sources.len();
        let trust = CapsuleTrust {
            suite: capsule.suite,
            author_pubkey: capsule.author_pubkey,
            author_fingerprint,
            world_hash: capsule.world_hash,
            parent_world_hash: capsule.parent_world_hash,
            title: capsule.title,
            ir_hashes: capsule.ir_hashes,
            capabilities: capsule.capabilities,
            max_budget: capsule.max_budget,
            proofs: capsule.proofs,
            packages: capsule.packages,
            forkable: source_count > 0,
            source_count,
            sandboxed: false,
        };
        Ok(VerifiedCapsule {
            trust,
            bundle,
            sources: capsule.sources,
        })
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_bytes(out, s.as_bytes());
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "capsule read overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err("unexpected end of capsule data".into());
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn arr32(&mut self) -> Result<[u8; 32], String> {
        let b = self.take(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn bytes(&mut self, max_len: usize) -> Result<Vec<u8>, String> {
        let len = self.u32()? as usize;
        if len > max_len {
            return Err(format!(
                "capsule field length {len} exceeds bound {max_len}"
            ));
        }
        Ok(self.take(len)?.to_vec())
    }

    fn string(&mut self, max_len: usize) -> Result<String, String> {
        let raw = self.bytes(max_len)?;
        String::from_utf8(raw).map_err(|_| "capsule contains invalid UTF-8 text".into())
    }
}
