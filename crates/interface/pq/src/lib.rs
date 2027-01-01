#![forbid(unsafe_code)]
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

    /// Deterministic NIST seed size in bytes (`32` for `ML-DSA-65`, `48` for `SLH-DSA-128s/f`).
    pub const fn seed_bytes(self) -> usize {
        match self {
            Self::MlDsa65 => ml_dsa::SEED_BYTES,
            Self::SlhDsaSha2_128s | Self::SlhDsaSha2_128f => slh_dsa::SEED_BYTES,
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

    /// Compact 16-hex creator display fingerprint (`pq:<16-hex>`).
    ///
    /// # Security
    /// This 64-bit truncated label has a `2^32` birthday collision bound and is
    /// strictly for human-readable display. Never use it for trust allowlists,
    /// signature verification, or access control; compare [`Self::fingerprint_bytes`]
    /// (full 256-bit SHA-256) or the complete [`PqPublicKey`] instead.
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
///
/// The secret key bytes are encapsulated to preserve keypair invariants and are
/// wiped from memory on [`Drop`].
#[derive(Clone)]
pub struct PqKeyPair {
    /// Algorithm suite.
    pub suite: SuiteId,
    /// Public verification key.
    pub public: PqPublicKey,
    /// Raw NIST-encoded secret signing key bytes (wiped on `Drop`).
    secret: Vec<u8>,
}

impl PartialEq for PqKeyPair {
    fn eq(&self, other: &Self) -> bool {
        self.suite == other.suite
            && self.public == other.public
            && ct_eq_bytes(&self.secret, &other.secret)
    }
}

impl Eq for PqKeyPair {}

impl Drop for PqKeyPair {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.secret);
    }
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
    /// Returns the raw NIST-encoded secret key bytes (read-only).
    pub fn secret_bytes(&self) -> &[u8] {
        &self.secret
    }

    /// Deterministically derives a keypair from an exact NIST seed slice:
    /// - `32` bytes for [`SuiteId::MlDsa65`] (FIPS 204 `xi`)
    /// - `48` bytes for [`SuiteId::SlhDsaSha2_128s`] / [`SuiteId::SlhDsaSha2_128f`]
    ///   (FIPS 205 `SK.seed || SK.prf || PK.seed`)
    ///
    /// Rejects any other length instead of silently truncating or zero-padding.
    pub fn from_seed_slice(suite: SuiteId, seed: &[u8]) -> Result<Self, String> {
        if seed.len() != suite.seed_bytes() {
            return Err(format!(
                "{suite} requires an exact {}-byte seed, got {}",
                suite.seed_bytes(),
                seed.len()
            ));
        }
        match suite {
            SuiteId::MlDsa65 => {
                let mut xi = [0u8; ml_dsa::SEED_BYTES];
                xi.copy_from_slice(seed);
                let (mut sk, pk) = ml_dsa::keygen_internal(&xi);
                zeroize_bytes(&mut xi);
                let secret = sk.to_vec();
                zeroize_bytes(&mut sk);
                Ok(Self {
                    suite,
                    public: PqPublicKey {
                        suite,
                        bytes: pk.to_vec(),
                    },
                    secret,
                })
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
                let (mut sk, pk) = slh_dsa::keygen_internal(params, sk_seed, sk_prf, pk_seed);
                zeroize_bytes(&mut sk_seed);
                zeroize_bytes(&mut sk_prf);
                let secret = sk.to_vec();
                zeroize_bytes(&mut sk);
                Ok(Self {
                    suite,
                    public: PqPublicKey {
                        suite,
                        bytes: pk.to_vec(),
                    },
                    secret,
                })
            }
        }
    }

    /// Deterministically derives a keypair for `suite` from a 48-byte seed.
    ///
    /// - For `SLH-DSA-SHA2-128s/f`, all 48 bytes map directly to FIPS 205
    ///   `(SK.seed, SK.prf, PK.seed)`.
    /// - For `ML-DSA-65`, all 48 bytes are mixed through domain-separated
    ///   `SHAKE256` into the 32-byte FIPS 204 seed `xi` so no input entropy is
    ///   ever discarded. Use [`Self::from_seed_slice`] with a 32-byte slice to
    ///   pass a raw FIPS 204 `xi` directly.
    pub fn from_seed(suite: SuiteId, seed: &[u8; 48]) -> Self {
        match suite {
            SuiteId::MlDsa65 => {
                let mut xi = [0u8; ml_dsa::SEED_BYTES];
                keccak::shake256_into(&[b"entelechy.pq.seed48.ml-dsa-65.v1\0", seed], &mut xi);
                let kp = Self::from_seed_slice(suite, &xi).expect("32-byte xi");
                zeroize_bytes(&mut xi);
                kp
            }
            SuiteId::SlhDsaSha2_128s | SuiteId::SlhDsaSha2_128f => {
                Self::from_seed_slice(suite, seed).expect("48-byte SLH-DSA seed")
            }
        }
    }

    /// Deterministically derives a suite-specific keypair from an arbitrary
    /// root seed of at least 32 bytes (e.g., a 64-byte BIP-39 root seed) using
    /// domain-separated `SHAKE256`.
    pub fn derive_from_root_seed(suite: SuiteId, root_seed: &[u8]) -> Result<Self, String> {
        if root_seed.len() < 32 {
            return Err(format!(
                "root seed must be at least 32 bytes, got {}",
                root_seed.len()
            ));
        }
        let len_le = (root_seed.len() as u64).to_le_bytes();
        let suite_wire = [suite.wire_id()];
        let mut derived = vec![0u8; suite.seed_bytes()];
        keccak::shake256_into(
            &[
                b"entelechy.pq.root-seed.v1\0",
                &suite_wire,
                &len_le,
                root_seed,
            ],
            &mut derived,
        );
        let res = Self::from_seed_slice(suite, &derived);
        zeroize_bytes(&mut derived);
        res
    }

    /// Generates a fresh keypair using OS cryptographic entropy.
    ///
    /// Fails closed on targets without a safe built-in OS CSPRNG (such as
    /// `wasm32` or Windows); on those targets obtain cryptographic entropy
    /// from the host (`crypto.getRandomValues` / `BCryptGenRandom`) and pass
    /// it to [`Self::from_seed_slice`] or [`Self::derive_from_root_seed`].
    pub fn generate(suite: SuiteId) -> Result<Self, String> {
        match suite {
            SuiteId::MlDsa65 => {
                let mut seed = os_random_bytes::<{ ml_dsa::SEED_BYTES }>()?;
                let res = Self::from_seed_slice(suite, &seed);
                zeroize_bytes(&mut seed);
                res
            }
            SuiteId::SlhDsaSha2_128s | SuiteId::SlhDsaSha2_128f => {
                let mut seed = os_random_bytes::<{ slh_dsa::SEED_BYTES }>()?;
                let res = Self::from_seed_slice(suite, &seed);
                zeroize_bytes(&mut seed);
                res
            }
        }
    }

    /// Signs `msg` deterministically under domain context `ctx`.
    ///
    /// Deterministic signatures are reproducible (useful for two-phase capsule
    /// sealing and deterministic tests). For online or fault-injection threat
    /// models, prefer [`Self::sign_hedged`] or [`Self::sign_with_randomness`].
    pub fn sign(&self, msg: &[u8], ctx: &[u8]) -> Result<Vec<u8>, String> {
        self.sign_inner(msg, ctx, None)
    }

    /// Signs `msg` under domain context `ctx` in FIPS 204/205 **hedged**
    /// (randomized) mode using fresh OS cryptographic entropy.
    ///
    /// Fails closed if OS CSPRNG entropy is unavailable on the current target;
    /// use [`Self::sign_with_randomness`] to supply host CSPRNG bytes directly.
    pub fn sign_hedged(&self, msg: &[u8], ctx: &[u8]) -> Result<Vec<u8>, String> {
        let mut rnd = os_random_bytes::<32>()?;
        let res = self.sign_with_randomness(msg, ctx, &rnd);
        zeroize_bytes(&mut rnd);
        res
    }

    /// Signs `msg` under domain context `ctx` in FIPS 204/205 **hedged** mode
    /// using caller-supplied cryptographic randomness `rnd`.
    ///
    /// Uses all 32 bytes for `ML-DSA-65` and the first 16 bytes (`N = 16`) for
    /// `SLH-DSA-SHA2-128s/f`.
    pub fn sign_with_randomness(
        &self,
        msg: &[u8],
        ctx: &[u8],
        rnd: &[u8; 32],
    ) -> Result<Vec<u8>, String> {
        self.sign_inner(msg, ctx, Some(*rnd))
    }

    fn sign_inner(
        &self,
        msg: &[u8],
        ctx: &[u8],
        mut rnd: Option<[u8; 32]>,
    ) -> Result<Vec<u8>, String> {
        let res = match self.suite {
            SuiteId::MlDsa65 => {
                let sk: &[u8; ml_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt ML-DSA-65 secret key length".to_owned())?;
                ml_dsa::sign(sk, msg, ctx, rnd).map(|sig| sig.to_vec())
            }
            SuiteId::SlhDsaSha2_128s => {
                let sk: &[u8; slh_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt SLH-DSA secret key length".to_owned())?;
                let addrnd = rnd.map(|r| {
                    let mut n = [0u8; slh_dsa::N];
                    n.copy_from_slice(&r[..slh_dsa::N]);
                    n
                });
                slh_dsa::sign(slh_dsa::SHA2_128S, msg, ctx, sk, addrnd)
            }
            SuiteId::SlhDsaSha2_128f => {
                let sk: &[u8; slh_dsa::SK_BYTES] = self
                    .secret
                    .as_slice()
                    .try_into()
                    .map_err(|_| "corrupt SLH-DSA secret key length".to_owned())?;
                let addrnd = rnd.map(|r| {
                    let mut n = [0u8; slh_dsa::N];
                    n.copy_from_slice(&r[..slh_dsa::N]);
                    n
                });
                slh_dsa::sign(slh_dsa::SHA2_128F, msg, ctx, sk, addrnd)
            }
        };
        if let Some(ref mut r) = rnd {
            zeroize_bytes(r);
        }
        res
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

    /// Decodes and cryptographically validates a `.pqkey` text keyfile.
    ///
    /// Verifies exact key lengths, absence of duplicate key entries, suite
    /// agreement, `ML-DSA-65` secret coefficient bounds and algebraic keypair
    /// consistency (`rho`, `tr`, `A*s1 + s2 == t`), and `SLH-DSA` `PK.seed` /
    /// `PK.root` derivation from `SK.seed`.
    pub fn decode_keyfile(text: &str) -> Result<Self, String> {
        let mut pub_key: Option<PqPublicKey> = None;
        let mut sec: Option<(SuiteId, Vec<u8>)> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with("entpk1:") {
                if pub_key.is_some() {
                    if let Some((_, mut s)) = sec.take() {
                        zeroize_bytes(&mut s);
                    }
                    return Err("keyfile contains duplicate `entpk1:` public key".into());
                }
                pub_key = Some(PqPublicKey::decode_text(trimmed)?);
            } else if let Some(rest) = trimmed.strip_prefix("entsk1:") {
                if sec.is_some() {
                    if let Some((_, mut s)) = sec.take() {
                        zeroize_bytes(&mut s);
                    }
                    return Err("keyfile contains duplicate `entsk1:` secret key".into());
                }
                let (suite_s, hex_s) = rest
                    .split_once(':')
                    .ok_or_else(|| "invalid secret key line: missing suite".to_owned())?;
                let suite = SuiteId::parse(suite_s)
                    .ok_or_else(|| format!("unknown PQ suite `{suite_s}`"))?;
                let mut bytes = decode_hex(hex_s)?;
                if bytes.len() != suite.sk_bytes() {
                    let got = bytes.len();
                    zeroize_bytes(&mut bytes);
                    return Err(format!(
                        "{suite} secret key must be {} bytes, got {got}",
                        suite.sk_bytes(),
                    ));
                }
                sec = Some((suite, bytes));
            }
        }
        let Some(public) = pub_key else {
            if let Some((_, mut s)) = sec.take() {
                zeroize_bytes(&mut s);
            }
            return Err("keyfile is missing `entpk1:` public key".to_owned());
        };
        let (sk_suite, mut secret) =
            sec.ok_or_else(|| "keyfile is missing `entsk1:` secret key".to_owned())?;
        if public.suite != sk_suite {
            zeroize_bytes(&mut secret);
            return Err("public and secret key suites do not match".into());
        }
        let validation = match sk_suite {
            SuiteId::MlDsa65 => {
                let sk_arr: &[u8; ml_dsa::SK_BYTES] =
                    secret.as_slice().try_into().expect("length checked above");
                let pk_arr: &[u8; ml_dsa::PK_BYTES] = public
                    .bytes
                    .as_slice()
                    .try_into()
                    .expect("length checked by PqPublicKey::from_bytes");
                ml_dsa::validate_keypair(sk_arr, pk_arr)
            }
            SuiteId::SlhDsaSha2_128s => {
                let sk_arr: &[u8; slh_dsa::SK_BYTES] =
                    secret.as_slice().try_into().expect("length checked above");
                let pk_arr: &[u8; slh_dsa::PK_BYTES] = public
                    .bytes
                    .as_slice()
                    .try_into()
                    .expect("length checked by PqPublicKey::from_bytes");
                slh_dsa::validate_keypair(slh_dsa::SHA2_128S, sk_arr, pk_arr)
            }
            SuiteId::SlhDsaSha2_128f => {
                let sk_arr: &[u8; slh_dsa::SK_BYTES] =
                    secret.as_slice().try_into().expect("length checked above");
                let pk_arr: &[u8; slh_dsa::PK_BYTES] = public
                    .bytes
                    .as_slice()
                    .try_into()
                    .expect("length checked by PqPublicKey::from_bytes");
                slh_dsa::validate_keypair(slh_dsa::SHA2_128F, sk_arr, pk_arr)
            }
        };
        if let Err(err) = validation {
            zeroize_bytes(&mut secret);
            return Err(err);
        }
        Ok(Self {
            suite: sk_suite,
            public,
            secret,
        })
    }
}

/// Best-effort compiler-barriered zeroization of sensitive bytes in 100% safe Rust.
#[inline(never)]
pub fn zeroize_bytes(buf: &mut [u8]) {
    buf.fill(0);
    std::hint::black_box(buf);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[inline(never)]
pub(crate) fn wipe_i32(buf: &mut [i32]) {
    buf.fill(0);
    std::hint::black_box(buf);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[inline(never)]
pub(crate) fn wipe_u64(buf: &mut [u64]) {
    buf.fill(0);
    std::hint::black_box(buf);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Constant-time byte-slice equality (for equal-length slices).
#[inline(never)]
pub(crate) fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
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

/// Zero-dependency OS CSPRNG reader (`#[cfg(unix)]`: `/dev/urandom`;
/// non-Unix targets fail closed instead of fabricating non-cryptographic entropy).
fn os_random_bytes<const N: usize>() -> Result<[u8; N], String> {
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("cannot read OS entropy from /dev/urandom: {e}"))?;
        let mut buf = [0u8; N];
        f.read_exact(&mut buf)
            .map_err(|e| format!("failed to read OS entropy: {e}"))?;
        Ok(buf)
    }
    #[cfg(not(unix))]
    {
        Err(
            "OS CSPRNG is unavailable on this target inside pure-safe entelechy-pq; \
             obtain cryptographic entropy from the host (e.g. BCryptGenRandom or \
             crypto.getRandomValues) and pass it to PqKeyPair::from_seed_slice, \
             PqKeyPair::derive_from_root_seed, or PqKeyPair::sign_with_randomness"
                .to_owned(),
        )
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
            assert_eq!(parsed.secret_bytes(), kp.secret_bytes());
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

    #[test]
    fn seed_derivation_uses_all_entropy_and_rejects_mismatched_lengths() {
        // Flipping tail byte 47 must change the derived ML-DSA-65 keypair.
        let seed_a = [0x11u8; 48];
        let mut seed_b = seed_a;
        seed_b[47] ^= 0x01;
        let kp_a = PqKeyPair::from_seed(SuiteId::MlDsa65, &seed_a);
        let kp_b = PqKeyPair::from_seed(SuiteId::MlDsa65, &seed_b);
        assert_ne!(kp_a.public, kp_b.public);

        // Exact NIST seed slice matches keygen_internal bit-for-bit and rejects other sizes.
        let xi = [0x22u8; 32];
        let kp_exact = PqKeyPair::from_seed_slice(SuiteId::MlDsa65, &xi).unwrap();
        let (raw_sk, raw_pk) = ml_dsa::keygen_internal(&xi);
        assert_eq!(kp_exact.public.bytes.as_slice(), &raw_pk);
        assert_eq!(kp_exact.secret_bytes(), &raw_sk);
        assert!(PqKeyPair::from_seed_slice(SuiteId::MlDsa65, &[0u8; 31]).is_err());
        assert!(PqKeyPair::from_seed_slice(SuiteId::MlDsa65, &[0u8; 48]).is_err());
        assert!(PqKeyPair::from_seed_slice(SuiteId::SlhDsaSha2_128f, &[0u8; 32]).is_err());
        assert!(PqKeyPair::from_seed_slice(SuiteId::SlhDsaSha2_128f, &[0u8; 64]).is_err());

        // Arbitrary >=32-byte root seed (e.g. 64-byte BIP-39) uses all bytes and domain-separates suites.
        let root_a = [0x33u8; 64];
        let mut root_b = root_a;
        root_b[63] ^= 0x80;
        let r_a = PqKeyPair::derive_from_root_seed(SuiteId::MlDsa65, &root_a).unwrap();
        let r_b = PqKeyPair::derive_from_root_seed(SuiteId::MlDsa65, &root_b).unwrap();
        assert_ne!(r_a.public, r_b.public);
        assert!(PqKeyPair::derive_from_root_seed(SuiteId::MlDsa65, &[0u8; 31]).is_err());
    }

    #[test]
    fn hedged_signing_and_zeroize_work_across_suites() {
        let seed = [0x55u8; 48];
        for suite in [SuiteId::MlDsa65, SuiteId::SlhDsaSha2_128f] {
            let kp = PqKeyPair::from_seed(suite, &seed);
            let msg = b"hedged signature check";
            let ctx = b"entelechy.test.v1";
            let det = kp.sign(msg, ctx).unwrap();
            let hedged_rnd = kp.sign_with_randomness(msg, ctx, &[0xA5u8; 32]).unwrap();
            assert_ne!(det, hedged_rnd);
            assert!(kp.public.verify(msg, ctx, &hedged_rnd));

            #[cfg(unix)]
            {
                let os_hedged = kp.sign_hedged(msg, ctx).unwrap();
                assert_ne!(det, os_hedged);
                assert!(kp.public.verify(msg, ctx, &os_hedged));
            }
        }

        let mut buf = [0xFFu8; 64];
        zeroize_bytes(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn decode_keyfile_rejects_corrupt_mismatched_and_duplicate_keys() {
        for suite in [SuiteId::MlDsa65, SuiteId::SlhDsaSha2_128f] {
            let kp1 = PqKeyPair::from_seed(suite, &[0x10u8; 48]);
            let kp2 = PqKeyPair::from_seed(suite, &[0x20u8; 48]);

            // Mismatched public and secret keys.
            let mismatched = format!(
                "{}\nentsk1:{}:{}\n",
                kp1.public.encode_text(),
                suite.name(),
                encode_hex(kp2.secret_bytes())
            );
            assert!(PqKeyPair::decode_keyfile(&mismatched).is_err());

            // Tampered secret key byte.
            let mut bad_sk = kp1.secret_bytes().to_vec();
            bad_sk[0] ^= 0x01;
            let tampered = format!(
                "{}\nentsk1:{}:{}\n",
                kp1.public.encode_text(),
                suite.name(),
                encode_hex(&bad_sk)
            );
            assert!(PqKeyPair::decode_keyfile(&tampered).is_err());

            // Duplicate public key line.
            let dup_pk = format!(
                "{}\n{}\nentsk1:{}:{}\n",
                kp1.public.encode_text(),
                kp1.public.encode_text(),
                suite.name(),
                encode_hex(kp1.secret_bytes())
            );
            assert!(PqKeyPair::decode_keyfile(&dup_pk).is_err());
        }
    }
}
