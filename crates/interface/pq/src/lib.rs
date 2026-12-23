#![warn(missing_docs)]
//! Genesis Post-Quantum Cryptography for the Entelechy World Protocol (`PQ-EWP`).
//!
//! Zero external dependencies, 100% safe Rust (`#![forbid(unsafe_code)]`),
//! compiling cleanly across native desktops, iOS, WASI, and `wasm32-unknown-unknown`.
//!
//! Supported NIST Post-Quantum standards (selected explicitly by `SuiteId` for
//! long-term cryptographic agility):
//! - [`SuiteId::MlDsa65`]: NIST FIPS 204 `ML-DSA-65` (Module-Lattice, ~0.1 ms verify, 3,309 B sig)
//! - [`SuiteId::SlhDsaSha2_128s`]: NIST FIPS 205 `SLH-DSA-SHA2-128s` (pure SHA-256, 32 B pk, 7,856 B sig)
//! - [`SuiteId::SlhDsaSha2_128f`]: NIST FIPS 205 `SLH-DSA-SHA2-128f` (pure SHA-256 fast, 32 B pk, 17,088 B sig)

pub mod keccak;
pub mod ml_dsa;
pub mod slh_dsa;

use std::fmt;

use entelechy_ir::Sha256;

/// Cryptographic agility suite identifier embedded in every signed capsule,
/// attestation, and creator key file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SuiteId {
    /// NIST FIPS 204 `ML-DSA-65` (Module-Lattice Dilithium, Category 3).
    #[default]
    MlDsa65 = 1,
    /// NIST FIPS 205 `SLH-DSA-SHA2-128s` (pure SHA-256, compact signature, Category 1).
    SlhDsaSha2_128s = 2,
    /// NIST FIPS 205 `SLH-DSA-SHA2-128f` (pure SHA-256, fast signing, Category 1).
    SlhDsaSha2_128f = 3,
}

impl SuiteId {
    /// Wire byte code.
    pub const fn wire_id(self) -> u8 {
        self as u8
    }

    /// Parses a wire byte code.
    pub const fn from_wire_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::MlDsa65),
            2 => Some(Self::SlhDsaSha2_128s),
            3 => Some(Self::SlhDsaSha2_128f),
            _ => None,
        }
    }

    /// Canonical algorithm name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::MlDsa65 => "ml-dsa-65",
            Self::SlhDsaSha2_128s => "slh-dsa-sha2-128s",
            Self::SlhDsaSha2_128f => "slh-dsa-sha2-128f",
        }
    }

    /// NIST standard citation label.
    pub const fn standard(self) -> &'static str {
        match self {
            Self::MlDsa65 => "NIST FIPS 204",
            Self::SlhDsaSha2_128s | Self::SlhDsaSha2_128f => "NIST FIPS 205",
        }
    }

    /// Parses a CLI or key-file suite name.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ml-dsa-65" | "mldsa65" | "fips204" => Some(Self::MlDsa65),
            "slh-dsa-sha2-128s" | "slh-dsa-128s" | "slh128s" | "fips205s" => {
                Some(Self::SlhDsaSha2_128s)
            }
            "slh-dsa-sha2-128f" | "slh-dsa-128f" | "slh128f" | "fips205f" => {
                Some(Self::SlhDsaSha2_128f)
            }
            _ => None,
        }
    }

    /// Public key size in bytes.
    pub const fn pk_bytes(self) -> usize {
        match self {
            Self::MlDsa65 => ml_dsa::PK_BYTES,
            Self::SlhDsaSha2_128s | Self::SlhDsaSha2_128f => slh_dsa::PK_BYTES,
        }
    }

    /// Secret key size in bytes.
    pub const fn sk_bytes(self) -> usize {
        match self {
            Self::MlDsa65 => ml_dsa::SK_BYTES,
            Self::SlhDsaSha2_128s | Self::SlhDsaSha2_128f => slh_dsa::SK_BYTES,
        }
    }

    /// Signature size in bytes.
    pub const fn sig_bytes(self) -> usize {
        match self {
            Self::MlDsa65 => ml_dsa::SIG_BYTES,
            Self::SlhDsaSha2_128s => slh_dsa::SHA2_128S.sig_bytes,
            Self::SlhDsaSha2_128f => slh_dsa::SHA2_128F.sig_bytes,
        }
    }
}

impl fmt::Display for SuiteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Post-Quantum public key carrying its explicit [`SuiteId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PqPublicKey {
    /// Algorithm suite.
    pub suite: SuiteId,
    /// Raw NIST-encoded public key bytes.
    pub bytes: Vec<u8>,
}

impl PqPublicKey {
    /// Constructs a public key after checking exact length for `suite`.
    pub fn from_bytes(suite: SuiteId, bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() != suite.pk_bytes() {
            return Err(format!(
                "{suite} public key must be {} bytes, got {}",
                suite.pk_bytes(),
                bytes.len()
            ));
        }
        Ok(Self { suite, bytes })
    }

    /// Full 32-byte SHA-256 key fingerprint (`SHA-256("entelechy.pq.pk.v1" || suite_id || bytes)`).
    pub fn fingerprint_bytes(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"entelechy.pq.pk.v1\0");
        h.update(&[self.suite.wire_id()]);
        h.update(&self.bytes);
        h.finalize()
    }

    /// Compact 16-hex creator identity fingerprint (`pq:<16-hex>`).
    pub fn fingerprint(&self) -> String {
        let d = self.fingerprint_bytes();
        let mut out = String::from("pq:");
        for &b in &d[..8] {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    /// Verifies `sig` over `msg` under domain context `ctx`.
    pub fn verify(&self, msg: &[u8], ctx: &[u8], sig: &[u8]) -> bool {
        match self.suite {
            SuiteId::MlDsa65 => {
                let Ok(pk): Result<&[u8; ml_dsa::PK_BYTES], _> = self.bytes.as_slice().try_into()
                else {
                    return false;
                };
                ml_dsa::verify(pk, msg, sig, ctx)
            }
            SuiteId::SlhDsaSha2_128s => {
                let Ok(pk): Result<&[u8; slh_dsa::PK_BYTES], _> = self.bytes.as_slice().try_into()
                else {
                    return false;
                };
                slh_dsa::verify(slh_dsa::SHA2_128S, msg, sig, ctx, pk)
            }
            SuiteId::SlhDsaSha2_128f => {
                let Ok(pk): Result<&[u8; slh_dsa::PK_BYTES], _> = self.bytes.as_slice().try_into()
                else {
                    return false;
                };
                slh_dsa::verify(slh_dsa::SHA2_128F, msg, sig, ctx, pk)
            }
        }
    }

    /// Encodes as portable text (`entpk1:<suite>:<hex>`).
    pub fn encode_text(&self) -> String {
        format!("entpk1:{}:{}", self.suite.name(), encode_hex(&self.bytes))
    }

    /// Decodes a portable public key text string.
    pub fn decode_text(text: &str) -> Result<Self, String> {
        let mut parts = text.trim().split(':');
        let prefix = parts.next().unwrap_or("");
        let suite_s = parts
            .next()
            .ok_or_else(|| "invalid public key: missing suite".to_owned())?;
        let hex_s = parts
            .next()
            .ok_or_else(|| "invalid public key: missing payload".to_owned())?;
        if prefix != "entpk1" || parts.next().is_some() {
            return Err("public key must have the form `entpk1:<suite>:<hex>`".into());
        }
        let suite =
            SuiteId::parse(suite_s).ok_or_else(|| format!("unknown PQ suite `{suite_s}`"))?;
        let bytes = decode_hex(hex_s)?;
        Self::from_bytes(suite, bytes)
    }
}

/// Post-Quantum signing keypair (`suite`, public key, and secret key).
#[derive(Clone, PartialEq, Eq)]
pub struct PqKeyPair {
    /// Algorithm suite.
    pub suite: SuiteId,
    /// Public verification key.
    pub public: PqPublicKey,
    /// Raw NIST-encoded secret signing key bytes.
    pub secret: Vec<u8>,
}

impl fmt::Debug for PqKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqKeyPair")
            .field("suite", &self.suite)
            .field("fingerprint", &self.public.fingerprint())
            .finish()
    }
}

impl PqKeyPair {
    /// Deterministically derives a keypair for `suite` from a 48-byte seed.
    pub fn from_seed(suite: SuiteId, seed: &[u8; 48]) -> Self {
        match suite {
            SuiteId::MlDsa65 => {
                let mut xi = [0u8; 32];
                xi.copy_from_slice(&seed[..32]);
                let (sk, pk) = ml_dsa::keygen_internal(&xi);
                Self {
                    suite,
                    public: PqPublicKey {
                        suite,
                        bytes: pk.to_vec(),
                    },
                    secret: sk.to_vec(),
                }
            }
            SuiteId::SlhDsaSha2_128s | SuiteId::SlhDsaSha2_128f => {
                let mut sk_seed = [0u8; 16];
                let mut sk_prf = [0u8; 16];
                let mut pk_seed = [0u8; 16];
                sk_seed.copy_from_slice(&seed[0..16]);
                sk_prf.copy_from_slice(&seed[16..32]);
                pk_seed.copy_from_slice(&seed[32..48]);
                let params = if suite == SuiteId::SlhDsaSha2_128s {
                    slh_dsa::SHA2_128S
                } else {
                    slh_dsa::SHA2_128F
                };
                let (sk, pk) = slh_dsa::keygen_internal(params, sk_seed, sk_prf, pk_seed);
                Self {
                    suite,
                    public: PqPublicKey {
                        suite,
                        bytes: pk.to_vec(),
                    },
                    secret: sk.to_vec(),
                }
            }
        }
    }

    /// Generates a fresh keypair using OS cryptographic entropy.
    pub fn generate(suite: SuiteId) -> Result<Self, String> {
        let seed = os_random_48()?;
        Ok(Self::from_seed(suite, &seed))
    }

    /// Signs `msg` deterministically under domain context `ctx`.
    pub fn sign(&self, msg: &[u8], ctx: &[u8]) -> Result<Vec<u8>, String> {
        match self.suite {
            SuiteId::MlDsa65 => {
                let sk: &[u8; ml_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt ML-DSA-65 secret key length".to_owned())?;
                ml_dsa::sign(sk, msg, ctx, None).map(|sig| sig.to_vec())
            }
            SuiteId::SlhDsaSha2_128s => {
                let sk: &[u8; slh_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt SLH-DSA secret key length".to_owned())?;
                slh_dsa::sign(slh_dsa::SHA2_128S, msg, ctx, sk, None)
            }
            SuiteId::SlhDsaSha2_128f => {
                let sk: &[u8; slh_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt SLH-DSA secret key length".to_owned())?;
                slh_dsa::sign(slh_dsa::SHA2_128F, msg, ctx, sk, None)
            }
        }
    }

    /// Encodes as a self-describing key file (`.pqkey`):
    /// line 1: public key (`entpk1:...`), line 2: secret key (`entsk1:...`).
    pub fn encode_keyfile(&self) -> String {
        format!(
            "# Entelechy Post-Quantum Creator Key ({}, {})\n# fingerprint: {}\n{}\nentsk1:{}:{}\n",
            self.suite.name(),
            self.suite.standard(),
            self.public.fingerprint(),
            self.public.encode_text(),
            self.suite.name(),
            encode_hex(&self.secret),
        )
    }

    /// Decodes a `.pqkey` text keyfile.
    pub fn decode_keyfile(text: &str) -> Result<Self, String> {
        let mut pub_key: Option<PqPublicKey> = None;
        let mut sec: Option<(SuiteId, Vec<u8>)> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with("entpk1:") {
                pub_key = Some(PqPublicKey::decode_text(trimmed)?);
            } else if let Some(rest) = trimmed.strip_prefix("entsk1:") {
                let (suite_s, hex_s) = rest
                    .split_once(':')
                    .ok_or_else(|| "invalid secret key line: missing suite".to_owned())?;
                let suite = SuiteId::parse(suite_s)
                    .ok_or_else(|| format!("unknown PQ suite `{suite_s}`"))?;
                let bytes = decode_hex(hex_s)?;
                if bytes.len() != suite.sk_bytes() {
                    return Err(format!(
                        "{suite} secret key must be {} bytes, got {}",
                        suite.sk_bytes(),
                        bytes.len()
                    ));
                }
                sec = Some((suite, bytes));
            }
        }
        let public = pub_key.ok_or_else(|| "keyfile is missing `entpk1:` public key".to_owned())?;
        let (sk_suite, secret) =
            sec.ok_or_else(|| "keyfile is missing `entsk1:` secret key".to_owned())?;
        if public.suite != sk_suite {
            return Err("public and secret key suites do not match".into());
        }
        Ok(Self {
            suite: sk_suite,
            public,
            secret,
        })
    }
}

/// One-shot SHA-256 digest using Entelechy's zero-dependency [`Sha256`].
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lowercase hex encoding helper shared across the PQ and capsule modules.
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0F)] as char);
    }
    out
}

/// Strict hex decoding helper.
pub fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if !s.len().is_multiple_of(2) {
        return Err("hex string must have even length".into());
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex character `{}`", b as char)),
    }
}

/// Zero-dependency cross-platform 48-byte OS CSPRNG seed.
fn os_random_48() -> Result<[u8; 48], String> {
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("cannot read OS entropy from /dev/urandom: {e}"))?;
        let mut buf = [0u8; 48];
        f.read_exact(&mut buf)
            .map_err(|e| format!("failed to read OS entropy: {e}"))?;
        Ok(buf)
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let mut pool = [0u8; 64];
        for i in 0..8 {
            let s = RandomState::new();
            let mut h = s.build_hasher();
            h.write_usize(i);
            let v = h.finish().to_le_bytes();
            pool[i * 8..(i + 1) * 8].copy_from_slice(&v);
        }
        let d0 = sha256(&pool);
        let mut h1 = Sha256::new();
        h1.update(&d0);
        h1.update(&pool);
        let d1 = h1.finalize();
        let mut out = [0u8; 48];
        out[..32].copy_from_slice(&d0);
        out[32..48].copy_from_slice(&d1[..16]);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyfile_and_all_three_pq_suites_sign_verify_roundtrip() {
        let seed = [0x42u8; 48];
        for suite in [
            SuiteId::MlDsa65,
            SuiteId::SlhDsaSha2_128f,
            SuiteId::SlhDsaSha2_128s,
        ] {
            let kp = PqKeyPair::from_seed(suite, &seed);
            let text = kp.encode_keyfile();
            let parsed = PqKeyPair::decode_keyfile(&text).expect("keyfile parses");
            assert_eq!(parsed.public, kp.public);
            assert_eq!(parsed.secret, kp.secret);
            assert!(parsed.public.fingerprint().starts_with("pq:"));

            let sig = parsed
                .sign(b"entelechy world capsule", b"entelechy.capsule.v1")
                .expect("sign");
            assert_eq!(sig.len(), suite.sig_bytes());
            assert!(parsed.public.verify(
                b"entelechy world capsule",
                b"entelechy.capsule.v1",
                &sig
            ));
            assert!(
                !parsed
                    .public
                    .verify(b"tampered", b"entelechy.capsule.v1", &sig)
            );
        }
    }
}
