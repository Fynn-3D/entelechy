//! Pure Post-Quantum Entelechy Capability Package (`.entpkg`) binary codec,
//! canonical content hashing (`pkg_hash`), capability manifest, and zero-trust
//! verification.
//!
//! Supports both format v1 (legacy uncompressed archives) and format v2
//! (zlib-compressed archives with canonical `pkg_hash`, capability union, and
//! optional NIST Post-Quantum signatures). Performs zero IO.

use std::collections::BTreeSet;

use entelechy_ir::Sha256;
use entelechy_pq::{PqKeyPair, PqPublicKey, SuiteId, encode_hex, sha256};

use crate::codec::{PackageLineage, clean_source_path};
use crate::hash::{hash_bytes, hash_str, hash_u32, hash_u64};

/// Thirteen-byte binary magic header identifying a single-file `.entpkg` archive.
pub const PACKAGE_ARCHIVE_MAGIC: &[u8; 13] = b"ENTELECHYPKG\n";

/// Legacy uncompressed `.entpkg` archive format version.
pub const PACKAGE_ARCHIVE_V1: u32 = 1;

/// Current compressed, content-addressed, PQ-signable `.entpkg` archive version.
pub const PACKAGE_ARCHIVE_V2: u32 = 2;

/// Domain-separation context string bound into every `.entpkg` v2 signature.
pub const PACKAGE_SIGN_CTX: &[u8] = b"entelechy.pkg.v2";

/// Hard upper bound on a decoded or encoded `.entpkg` archive payload (128 MiB).
pub const MAX_PACKAGE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum number of files permitted inside one `.entpkg` archive.
pub const MAX_PACKAGE_FILES: usize = 16_384;

/// Maximum number of declared capabilities permitted in a package header.
pub const MAX_PACKAGE_CAPS: usize = 1024;

/// Maximum byte length of a single file path or metadata field.
const MAX_FIELD_BYTES: usize = 4096;

/// Returns `true` when `bytes` begins with [`PACKAGE_ARCHIVE_MAGIC`].
pub fn is_package_archive_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= PACKAGE_ARCHIVE_MAGIC.len()
        && &bytes[..PACKAGE_ARCHIVE_MAGIC.len()] == PACKAGE_ARCHIVE_MAGIC
}

/// Validates a package name (non-empty ASCII identifier without path separators
/// or `.entpkg` suffix).
pub fn clean_package_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let base = trimmed.strip_suffix(".entpkg").unwrap_or(trimmed);
    if base.is_empty() || base.len() > 128 {
        return Err(format!("invalid package name `{raw}`"));
    }
    if !base
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "package name `{raw}` may contain only ASCII letters, digits, `_`, or `-`"
        ));
    }
    Ok(base.to_owned())
}

/// Computes the canonical 256-bit content hash (`pkg_hash`) of a package's
/// relative files. Input order does not matter: paths are validated and sorted
/// lexicographically before domain-separated SHA-256 hashing so a directory on
/// disk and its packed `.entpkg` archive produce bit-identical hashes.
pub fn compute_package_hash(files: &[(String, Vec<u8>)]) -> Result<[u8; 32], String> {
    let mut normalized: Vec<(String, &[u8])> = Vec::with_capacity(files.len());
    let mut seen = BTreeSet::new();
    for (raw_path, data) in files {
        let clean = clean_source_path(raw_path)?;
        if !seen.insert(clean.clone()) {
            return Err(format!("duplicate package file `{clean}`"));
        }
        normalized.push((clean, data.as_slice()));
    }
    normalized.sort_by(|a, b| a.0.cmp(&b.0));

    let mut h = Sha256::new();
    h.update(b"entelechy.pkg.content.v2\0");
    hash_u32(&mut h, normalized.len() as u32);
    for (path, data) in normalized {
        hash_str(&mut h, &path);
        hash_u64(&mut h, data.len() as u64);
        h.update(&sha256(data));
    }
    Ok(h.finalize())
}

/// Declarative package header metadata carried in a v2 `.entpkg` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageMeta {
    /// Package name without `.entpkg` suffix (e.g. `"rt_cinema"`).
    pub name: String,
    /// Manifest edition (`package name@edition`).
    pub edition: u32,
    /// Minimum Entelechy language version required by `package.esn`.
    pub language: u32,
    /// Minimum Entelechy IR version required by `package.esn`.
    pub ir: u32,
    /// Sorted unique union of ABI capabilities declared by the package's Kernels.
    pub capabilities: Vec<String>,
}

/// Post-Quantum signature attached to a v2 `.entpkg` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSignature {
    /// Post-quantum signature suite.
    pub suite: SuiteId,
    /// Author's post-quantum public key.
    pub author_pubkey: PqPublicKey,
    /// Signature bytes over [`PackageArchive::signing_digest`] under [`PACKAGE_SIGN_CTX`].
    pub signature: Vec<u8>,
}

/// Verified identity, content hash, and capability summary of an `.entpkg` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageTrust {
    /// Archive wire format version (`1` or `2`).
    pub format_version: u32,
    /// Package name (empty for legacy v1 archives until read from `package.esn`).
    pub name: String,
    /// Manifest edition (`0` for legacy v1 archives until read from `package.esn`).
    pub edition: u32,
    /// Minimum required language version (`0` for legacy v1 archives).
    pub language: u32,
    /// Minimum required IR version (`0` for legacy v1 archives).
    pub ir: u32,
    /// Canonical 256-bit content hash of the package files.
    pub pkg_hash: [u8; 32],
    /// Sorted capability union declared in the package header.
    pub capabilities: Vec<String>,
    /// Number of files contained in the package archive.
    pub file_count: usize,
    /// Whether the v2 file table payload was zlib-compressed.
    pub compressed: bool,
    /// Post-quantum suite when the archive is signed.
    pub suite: Option<SuiteId>,
    /// Author's post-quantum public key when the archive is signed.
    pub author_pubkey: Option<PqPublicKey>,
    /// Short stable author fingerprint (`pq:<16-hex>`) when signed.
    pub author_fingerprint: Option<String>,
}

impl PackageTrust {
    /// Full 64-character lowercase hex encoding of `pkg_hash`.
    pub fn pkg_hash_hex(&self) -> String {
        encode_hex(&self.pkg_hash)
    }

    /// Abbreviated 12-character hex prefix of `pkg_hash`.
    pub fn pkg_hash_short(&self) -> String {
        encode_hex(&self.pkg_hash[..6])
    }

    /// Content-addressed URI (`entpkg://<64-hex>`).
    pub fn uri(&self) -> String {
        format!("entpkg://{}", self.pkg_hash_hex())
    }

    /// Returns `true` when this package carries a verified Post-Quantum signature.
    pub fn is_signed(&self) -> bool {
        self.author_pubkey.is_some()
    }

    /// Converts this verified package trust record into a [`PackageLineage`] entry
    /// suitable for embedding into a `.entc` World Capsule.
    pub fn to_lineage(&self) -> PackageLineage {
        PackageLineage {
            name: self.name.clone(),
            edition: self.edition,
            pkg_hash: self.pkg_hash,
            author_suite: self.suite,
            author_pubkey: self.author_pubkey.clone(),
        }
    }
}

/// A decoded `.entpkg` capability package archive (v1 or v2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageArchive {
    /// Wire format version ([`PACKAGE_ARCHIVE_V1`] or [`PACKAGE_ARCHIVE_V2`]).
    pub version: u32,
    /// Package metadata (populated in v2; default zeros/empty in v1).
    pub meta: PackageMeta,
    /// Canonical 256-bit content hash of `files`.
    pub pkg_hash: [u8; 32],
    /// Whether the decoded/encoded v2 payload is zlib-compressed.
    pub compressed: bool,
    /// Optional Post-Quantum signature (v2 only).
    pub signature: Option<PackageSignature>,
    /// Normalized relative files `(relative_path, bytes)` sorted by path.
    pub files: Vec<(String, Vec<u8>)>,
}

/// Output of [`PackageArchive::verify`]: verified trust summary and normalized files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPackage {
    /// Verified content hash, capability manifest, and optional PQ signature identity.
    pub trust: PackageTrust,
    /// Normalized relative files sorted lexicographically by path.
    pub files: Vec<(String, Vec<u8>)>,
}

impl PackageArchive {
    /// Packs `meta` and `files` into a canonical v2 [`PackageArchive`],
    /// optionally signing it with `keypair`.
    pub fn pack(
        meta: PackageMeta,
        files: Vec<(String, Vec<u8>)>,
        keypair: Option<&PqKeyPair>,
    ) -> Result<Self, String> {
        let name = clean_package_name(&meta.name)?;
        if files.is_empty() {
            return Err("package archive must contain at least one file".into());
        }
        if files.len() > MAX_PACKAGE_FILES {
            return Err(format!(
                "package archive exceeds maximum of {MAX_PACKAGE_FILES} files"
            ));
        }

        let mut clean_files = Vec::with_capacity(files.len());
        let mut seen = BTreeSet::new();
        let mut total_bytes = 0usize;
        for (raw_path, data) in files {
            let clean = clean_source_path(&raw_path)?;
            if !seen.insert(clean.clone()) {
                return Err(format!("duplicate package file `{clean}`"));
            }
            total_bytes = total_bytes
                .checked_add(data.len())
                .ok_or_else(|| "package total size overflow".to_owned())?;
            if total_bytes > MAX_PACKAGE_BYTES {
                return Err(format!(
                    "package payload exceeds maximum size of {MAX_PACKAGE_BYTES} bytes"
                ));
            }
            clean_files.push((clean, data));
        }
        clean_files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut caps: Vec<String> = meta
            .capabilities
            .into_iter()
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect();
        caps.sort();
        caps.dedup();
        if caps.len() > MAX_PACKAGE_CAPS {
            return Err(format!(
                "package exceeds maximum of {MAX_PACKAGE_CAPS} capabilities"
            ));
        }

        let pkg_hash = compute_package_hash(&clean_files)?;
        let clean_meta = PackageMeta {
            name,
            edition: meta.edition,
            language: meta.language,
            ir: meta.ir,
            capabilities: caps,
        };

        let mut archive = Self {
            version: PACKAGE_ARCHIVE_V2,
            meta: clean_meta,
            pkg_hash,
            compressed: false,
            signature: None,
            files: clean_files,
        };

        if let Some(kp) = keypair {
            let digest = archive.signing_digest(&kp.suite, &kp.public);
            let sig_bytes = kp.sign(&digest, PACKAGE_SIGN_CTX)?;
            archive.signature = Some(PackageSignature {
                suite: kp.suite,
                author_pubkey: kp.public.clone(),
                signature: sig_bytes,
            });
        }
        Ok(archive)
    }

    /// Computes the 256-bit domain-separated digest covered by a v2 package PQ signature.
    pub fn signing_digest(&self, suite: &SuiteId, author_pubkey: &PqPublicKey) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"entelechy.pkg.sign.v2\0");
        hash_u32(&mut h, self.version);
        h.update(&[suite.wire_id()]);
        hash_bytes(&mut h, &author_pubkey.bytes);
        hash_str(&mut h, &self.meta.name);
        hash_u32(&mut h, self.meta.edition);
        hash_u32(&mut h, self.meta.language);
        hash_u32(&mut h, self.meta.ir);
        h.update(&self.pkg_hash);
        hash_u32(&mut h, self.meta.capabilities.len() as u32);
        for cap in &self.meta.capabilities {
            hash_str(&mut h, cap);
        }
        h.finalize()
    }

    /// Encodes the archive into its canonical binary `.entpkg` v2 byte stream,
    /// automatically applying pure-Rust zlib compression whenever it shrinks the
    /// payload.
    pub fn encode(&self) -> Vec<u8> {
        let raw_table = encode_file_table(&self.files);
        let compressed_table = entelechy_formats::deflate::zlib(&raw_table);
        let (compression_flag, payload) = if compressed_table.len() < raw_table.len() {
            (1u8, compressed_table)
        } else {
            (0u8, raw_table)
        };

        let mut out = Vec::with_capacity(payload.len() + 512);
        out.extend_from_slice(PACKAGE_ARCHIVE_MAGIC);
        put_u32(&mut out, PACKAGE_ARCHIVE_V2);
        put_str(&mut out, &self.meta.name);
        put_u32(&mut out, self.meta.edition);
        put_u32(&mut out, self.meta.language);
        put_u32(&mut out, self.meta.ir);
        out.extend_from_slice(&self.pkg_hash);
        put_u32(&mut out, self.meta.capabilities.len() as u32);
        for cap in &self.meta.capabilities {
            put_str(&mut out, cap);
        }
        match &self.signature {
            None => out.push(0),
            Some(sig) => {
                out.push(1);
                out.push(sig.suite.wire_id());
                put_bytes(&mut out, &sig.author_pubkey.bytes);
                put_bytes(&mut out, &sig.signature);
            }
        }
        out.push(compression_flag);
        put_u64(&mut out, raw_table_len(&self.files) as u64);
        put_bytes(&mut out, &payload);
        out
    }

    /// Decodes a binary `.entpkg` archive (v1 or v2) without checking signatures
    /// or recomputing `pkg_hash`. Use [`PackageArchive::verify`] for untrusted input.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_PACKAGE_BYTES {
            return Err(format!(
                "package archive exceeds maximum size of {MAX_PACKAGE_BYTES} bytes"
            ));
        }
        let mut r = Reader::new(bytes);
        let magic = r.take(PACKAGE_ARCHIVE_MAGIC.len())?;
        if magic != PACKAGE_ARCHIVE_MAGIC {
            return Err("not an .entpkg archive (bad magic header)".into());
        }
        let version = r.u32()?;
        match version {
            PACKAGE_ARCHIVE_V1 => decode_v1(&mut r),
            PACKAGE_ARCHIVE_V2 => decode_v2(&mut r),
            other => Err(format!(
                "unsupported .entpkg archive format {other} (supported: 1..={PACKAGE_ARCHIVE_V2})"
            )),
        }
    }

    /// Performs full zero-trust verification of a binary `.entpkg` archive:
    /// 1. Bounds-checked decoding and path sanitization (v1 or v2).
    /// 2. Re-derivation and exact equality check of `pkg_hash` (v2).
    /// 3. NIST Post-Quantum signature verification when a signature is present.
    pub fn verify(bytes: &[u8]) -> Result<VerifiedPackage, String> {
        let archive = Self::decode(bytes)?;
        let computed_hash = compute_package_hash(&archive.files)?;
        if archive.version >= PACKAGE_ARCHIVE_V2 && computed_hash != archive.pkg_hash {
            return Err(format!(
                "package pkg_hash mismatch: header {}, computed {}",
                encode_hex(&archive.pkg_hash),
                encode_hex(&computed_hash)
            ));
        }

        let (suite, author_pubkey, author_fingerprint) = match &archive.signature {
            None => (None, None, None),
            Some(sig) => {
                let digest = archive.signing_digest(&sig.suite, &sig.author_pubkey);
                if !sig
                    .author_pubkey
                    .verify(&digest, PACKAGE_SIGN_CTX, &sig.signature)
                {
                    return Err(format!(
                        "package post-quantum signature verification failed ({})",
                        sig.suite.name()
                    ));
                }
                (
                    Some(sig.suite),
                    Some(sig.author_pubkey.clone()),
                    Some(sig.author_pubkey.fingerprint()),
                )
            }
        };

        let trust = PackageTrust {
            format_version: archive.version,
            name: archive.meta.name,
            edition: archive.meta.edition,
            language: archive.meta.language,
            ir: archive.meta.ir,
            pkg_hash: computed_hash,
            capabilities: archive.meta.capabilities,
            file_count: archive.files.len(),
            compressed: archive.compressed,
            suite,
            author_pubkey,
            author_fingerprint,
        };
        Ok(VerifiedPackage {
            trust,
            files: archive.files,
        })
    }
}

fn decode_v1(r: &mut Reader<'_>) -> Result<PackageArchive, String> {
    let files = decode_file_table(r)?;
    if !r.is_empty() {
        return Err(format!(
            "malformed v1 .entpkg archive: {} trailing bytes",
            r.remaining()
        ));
    }
    let pkg_hash = compute_package_hash(&files)?;
    Ok(PackageArchive {
        version: PACKAGE_ARCHIVE_V1,
        meta: PackageMeta {
            name: String::new(),
            edition: 0,
            language: 0,
            ir: 0,
            capabilities: Vec::new(),
        },
        pkg_hash,
        compressed: false,
        signature: None,
        files,
    })
}

fn decode_v2(r: &mut Reader<'_>) -> Result<PackageArchive, String> {
    let raw_name = r.string(MAX_FIELD_BYTES)?;
    let name = clean_package_name(&raw_name)?;
    let edition = r.u32()?;
    let language = r.u32()?;
    let ir = r.u32()?;
    let pkg_hash = r.arr32()?;

    let cap_count = r.u32()? as usize;
    if cap_count > MAX_PACKAGE_CAPS {
        return Err(format!(
            "package declares too many capabilities ({cap_count})"
        ));
    }
    let mut capabilities = Vec::with_capacity(cap_count);
    for _ in 0..cap_count {
        capabilities.push(r.string(256)?);
    }

    let has_sig = r.u8()?;
    let signature = match has_sig {
        0 => None,
        1 => {
            let suite_byte = r.u8()?;
            let suite = SuiteId::from_wire_id(suite_byte)
                .ok_or_else(|| format!("unknown post-quantum suite id `{suite_byte}`"))?;
            let pk_bytes = r.bytes(65_536)?;
            let author_pubkey = PqPublicKey::from_bytes(suite, pk_bytes)?;
            let sig_bytes = r.bytes(65_536)?;
            Some(PackageSignature {
                suite,
                author_pubkey,
                signature: sig_bytes,
            })
        }
        other => {
            return Err(format!(
                "malformed .entpkg archive: invalid signature flag `{other}`"
            ));
        }
    };

    let compression = r.u8()?;
    let raw_len_u64 = r.u64()?;
    let raw_len = usize::try_from(raw_len_u64).map_err(|_| {
        format!("package uncompressed size {raw_len_u64} exceeds addressable memory")
    })?;
    if raw_len > MAX_PACKAGE_BYTES {
        return Err(format!(
            "package uncompressed size {raw_len} exceeds bound {MAX_PACKAGE_BYTES}"
        ));
    }
    let payload = r.bytes(MAX_PACKAGE_BYTES)?;
    if !r.is_empty() {
        return Err(format!(
            "malformed v2 .entpkg archive: {} trailing bytes",
            r.remaining()
        ));
    }

    let (compressed, table_bytes) = match compression {
        0 => {
            if payload.len() != raw_len {
                return Err(format!(
                    "uncompressed package table length mismatch: got {}, expected {raw_len}",
                    payload.len()
                ));
            }
            (false, payload)
        }
        1 => {
            let inflated = entelechy_formats::inflate::unzlib(&payload, raw_len)
                .map_err(|e| format!("package zlib decompression failed: {e}"))?;
            if inflated.len() != raw_len {
                return Err(format!(
                    "package inflated to {} byte(s), expected {raw_len}",
                    inflated.len()
                ));
            }
            (true, inflated)
        }
        other => {
            return Err(format!("unsupported .entpkg compression mode `{other}`"));
        }
    };

    let mut table_reader = Reader::new(&table_bytes);
    let files = decode_file_table(&mut table_reader)?;
    if !table_reader.is_empty() {
        return Err(format!(
            "malformed .entpkg file table: {} trailing bytes",
            table_reader.remaining()
        ));
    }

    Ok(PackageArchive {
        version: PACKAGE_ARCHIVE_V2,
        meta: PackageMeta {
            name,
            edition,
            language,
            ir,
            capabilities,
        },
        pkg_hash,
        compressed,
        signature,
        files,
    })
}

fn raw_table_len(files: &[(String, Vec<u8>)]) -> usize {
    let mut total = 4usize;
    for (path, data) in files {
        total += 4 + path.len() + 8 + data.len();
    }
    total
}

fn encode_file_table(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_table_len(files));
    put_u32(&mut out, files.len() as u32);
    for (path, data) in files {
        put_u32(&mut out, path.len() as u32);
        out.extend_from_slice(path.as_bytes());
        put_u64(&mut out, data.len() as u64);
        out.extend_from_slice(data);
    }
    out
}

fn decode_file_table(r: &mut Reader<'_>) -> Result<Vec<(String, Vec<u8>)>, String> {
    let count = r.u32()? as usize;
    if count > MAX_PACKAGE_FILES {
        return Err(format!("package archive declares too many files ({count})"));
    }
    let mut files = Vec::with_capacity(count.min(1024));
    let mut seen = BTreeSet::new();
    let mut total_bytes = 0usize;
    for _ in 0..count {
        let raw_path = r.string(MAX_FIELD_BYTES)?;
        let clean = clean_source_path(&raw_path)?;
        if !seen.insert(clean.clone()) {
            return Err(format!("duplicate file `{clean}` in package archive"));
        }
        let data_len_u64 = r.u64()?;
        let data_len = usize::try_from(data_len_u64).map_err(|_| {
            format!("package file `{clean}` size {data_len_u64} exceeds addressable memory")
        })?;
        if data_len > MAX_PACKAGE_BYTES {
            return Err(format!(
                "package file `{clean}` exceeds maximum size ({data_len} bytes)"
            ));
        }
        total_bytes = total_bytes
            .checked_add(data_len)
            .ok_or_else(|| "package payload size overflow".to_owned())?;
        if total_bytes > MAX_PACKAGE_BYTES {
            return Err(format!(
                "package payload exceeds maximum size of {MAX_PACKAGE_BYTES} bytes"
            ));
        }
        let data = r.take(data_len)?.to_vec();
        files.push((clean, data));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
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
            .ok_or_else(|| "package read overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err("package archive ends early".into());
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

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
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
                "package field length {len} exceeds bound {max_len}"
            ));
        }
        Ok(self.take(len)?.to_vec())
    }

    fn string(&mut self, max_len: usize) -> Result<String, String> {
        let raw = self.bytes(max_len)?;
        String::from_utf8(raw).map_err(|_| "package contains invalid UTF-8 text".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_files() -> Vec<(String, Vec<u8>)> {
        vec![
            (
                "package.esn".into(),
                b"package demo@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n".to_vec(),
            ),
            (
                "kernels/math.ent".into(),
                b"kernel demo.add@1 {\n  requires { field.read; field.write; }\n  input a: Grid<Float>;\n  output out: Grid<Float>;\n  compute { return sample(a) + 1.0; }\n}\n"
                    .repeat(8),
            ),
        ]
    }

    #[test]
    fn v2_signed_roundtrip_compresses_and_verifies() {
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x42; 48]);
        let files = sample_files();
        let meta = PackageMeta {
            name: "demo".into(),
            edition: 1,
            language: 1,
            ir: 1,
            capabilities: vec![
                "field.write".into(),
                "field.read".into(),
                "field.read".into(),
            ],
        };
        let archive = PackageArchive::pack(meta, files.clone(), Some(&kp)).expect("pack");
        let wire = archive.encode();
        assert!(is_package_archive_bytes(&wire));

        let verified = PackageArchive::verify(&wire).expect("verify");
        assert_eq!(verified.trust.format_version, PACKAGE_ARCHIVE_V2);
        assert_eq!(verified.trust.name, "demo");
        assert_eq!(verified.trust.edition, 1);
        assert_eq!(
            verified.trust.capabilities,
            vec!["field.read", "field.write"]
        );
        assert!(
            verified.trust.compressed,
            "repetitive payload should zlib-compress"
        );
        assert!(verified.trust.is_signed());
        assert_eq!(
            verified.trust.author_fingerprint.as_deref(),
            Some(kp.public.fingerprint().as_str())
        );
        assert_eq!(
            verified.trust.pkg_hash,
            compute_package_hash(&files).unwrap()
        );
        assert_eq!(verified.files.len(), 2);

        // Tampering a single bit in the payload must fail verification.
        let mut tampered = wire.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(PackageArchive::verify(&tampered).is_err());

        // Tampering header metadata (e.g. edition) must invalidate PQ signature.
        let mut decoded = PackageArchive::decode(&wire).expect("decode");
        decoded.meta.edition = 99;
        let forged = decoded.encode();
        assert!(PackageArchive::verify(&forged).is_err());
    }

    #[test]
    fn legacy_v1_archive_decodes_and_hashes_identically() {
        let files = sample_files();
        let mut v1 = Vec::new();
        v1.extend_from_slice(PACKAGE_ARCHIVE_MAGIC);
        put_u32(&mut v1, PACKAGE_ARCHIVE_V1);
        v1.extend_from_slice(&encode_file_table(&files));

        let verified = PackageArchive::verify(&v1).expect("v1 verify");
        assert_eq!(verified.trust.format_version, PACKAGE_ARCHIVE_V1);
        assert!(!verified.trust.is_signed());
        assert_eq!(
            verified.trust.pkg_hash,
            compute_package_hash(&files).unwrap()
        );
    }

    #[test]
    fn package_hash_is_order_independent() {
        let f1 = sample_files();
        let mut f2 = f1.clone();
        f2.reverse();
        assert_eq!(
            compute_package_hash(&f1).unwrap(),
            compute_package_hash(&f2).unwrap()
        );
    }
}
