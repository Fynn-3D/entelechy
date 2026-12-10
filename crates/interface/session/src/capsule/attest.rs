//! Post-Quantum Deterministic Execution Attestations (`.entattest`).
//!
//! An [`ExecutionAttestation`] cryptographically binds:
//! - the canonical semantic `world_hash` and `IrHash` set of a scene;
//! - the exact SHA-256 digest of a declarative `.replay` script (`replay_hash`);
//! - the exact number of evaluated frames and execution backend;
//! - the canonical 256-bit `end_state_hash` of all committed `<~` states and
//!   declared graph outputs on the final frame;
//! - a NIST Post-Quantum signature ([`SuiteId`]) under `entelechy.attest.v1`.
//!
//! Because `jit` and `cpu` share bit-identical IEEE-754 semantics, any
//! independent verifier can re-run the replay on either backend and confirm
//! that the attested state digest matches bit-for-bit.

#[cfg(feature = "documents")]
use std::collections::BTreeSet;
#[cfg(feature = "documents")]
use std::path::Path;
#[cfg(feature = "documents")]
use std::sync::Arc;

use entelechy_graph::{Held, Report};
use entelechy_ir::{IrHash, Sha256};

use super::hash_field_data;
#[cfg(feature = "documents")]
use super::{compute_bundle_manifest, compute_world_hash};
use crate::Session;
#[cfg(feature = "documents")]
use crate::pq::sha256;
use crate::pq::{PqKeyPair, PqPublicKey, SuiteId, decode_hex, encode_hex};

/// Current attestation wire format version.
pub const ATTESTATION_VERSION: u32 = 1;

/// Domain-separation context string bound into every execution attestation signature.
pub const ATTESTATION_SIGN_CTX: &[u8] = b"entelechy.attest.v1";

/// Header line identifying a serialized `.entattest` document.
const HEADER_LINE: &str = "entelechy-attestation v1";

/// Post-Quantum signed proof that running a deterministic `.replay` against a
/// scene produced a specific canonical final state digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionAttestation {
    /// Format version ([`ATTESTATION_VERSION`]).
    pub version: u32,
    /// Post-quantum signature suite.
    pub suite: SuiteId,
    /// Canonical 256-bit semantic world hash of the scene.
    pub world_hash: [u8; 32],
    /// SHA-256 digest of the exact `.replay` document text.
    pub replay_hash: [u8; 32],
    /// Exact number of frames evaluated by the replay.
    pub frames: u64,
    /// Backend that produced the attestation (e.g. `"jit"` or `"cpu"`).
    pub backend: String,
    /// Canonical SHA-256 digest of all committed `<~` states and declared
    /// graph outputs after the final frame.
    pub end_state_hash: [u8; 32],
    /// Sorted `(KernelId, IrHash)` semantic identity map of the scene's Kernels.
    pub ir_hashes: Vec<(String, IrHash)>,
    /// Attester's post-quantum public key.
    pub author_pubkey: PqPublicKey,
    /// Post-quantum signature over [`ExecutionAttestation::signing_digest`].
    pub signature: Vec<u8>,
}

/// Summary returned by [`verify_replay_attestation`] when re-execution
/// confirms an [`ExecutionAttestation`].
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestationVerification {
    /// Signer fingerprint (`pq:<16-hex>`).
    pub author_fingerprint: String,
    /// Suite that signed the attestation.
    pub suite: SuiteId,
    /// Backend used during verification.
    pub verified_backend: String,
    /// Frames re-executed and confirmed.
    pub frames: u64,
    /// Confirmed canonical `world_hash`.
    pub world_hash: [u8; 32],
    /// Confirmed canonical `end_state_hash`.
    pub end_state_hash: [u8; 32],
}

impl ExecutionAttestation {
    /// Computes the canonical 256-bit digest covered by the PQ signature.
    pub fn signing_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"entelechy.attest.sign.v1\0");
        h.update(&self.version.to_le_bytes());
        h.update(&[self.suite.wire_id()]);
        h.update(&(self.author_pubkey.bytes.len() as u32).to_le_bytes());
        h.update(&self.author_pubkey.bytes);
        h.update(&self.world_hash);
        h.update(&self.replay_hash);
        h.update(&self.frames.to_le_bytes());
        h.update(&(self.backend.len() as u32).to_le_bytes());
        h.update(self.backend.as_bytes());
        h.update(&self.end_state_hash);
        h.update(&(self.ir_hashes.len() as u32).to_le_bytes());
        for (id, ir) in &self.ir_hashes {
            h.update(&(id.len() as u32).to_le_bytes());
            h.update(id.as_bytes());
            h.update(ir.as_bytes());
        }
        h.finalize()
    }

    /// Signs a newly populated attestation with `keypair`.
    #[allow(clippy::too_many_arguments)]
    pub fn sign(
        world_hash: [u8; 32],
        replay_hash: [u8; 32],
        frames: u64,
        backend: String,
        end_state_hash: [u8; 32],
        mut ir_hashes: Vec<(String, IrHash)>,
        keypair: &PqKeyPair,
    ) -> Result<Self, String> {
        ir_hashes.sort_by(|a, b| a.0.cmp(&b.0));
        let mut attest = Self {
            version: ATTESTATION_VERSION,
            suite: keypair.suite,
            world_hash,
            replay_hash,
            frames,
            backend,
            end_state_hash,
            ir_hashes,
            author_pubkey: keypair.public.clone(),
            signature: Vec::new(),
        };
        let digest = attest.signing_digest();
        attest.signature = keypair.sign(&digest, ATTESTATION_SIGN_CTX)?;
        Ok(attest)
    }

    /// Verifies the Post-Quantum signature on this attestation.
    pub fn verify_signature(&self) -> Result<(), String> {
        if self.version != ATTESTATION_VERSION {
            return Err(format!(
                "unsupported attestation version {} (expected {ATTESTATION_VERSION})",
                self.version
            ));
        }
        if self.author_pubkey.suite != self.suite {
            return Err("attestation public key suite disagrees with header suite".into());
        }
        let digest = self.signing_digest();
        let ok = self
            .author_pubkey
            .verify(&digest, ATTESTATION_SIGN_CTX, &self.signature);
        if !ok {
            return Err(format!(
                "post-quantum attestation signature verification failed ({})",
                self.suite.name()
            ));
        }
        Ok(())
    }

    /// Encodes the attestation into its human-inspectable `.entattest` text format.
    pub fn encode_text(&self) -> String {
        let mut out = String::new();
        out.push_str(HEADER_LINE);
        out.push('\n');
        out.push_str(&format!("suite: {}\n", self.suite.name()));
        out.push_str(&format!("world-hash: {}\n", encode_hex(&self.world_hash)));
        out.push_str(&format!("replay-hash: {}\n", encode_hex(&self.replay_hash)));
        out.push_str(&format!("frames: {}\n", self.frames));
        out.push_str(&format!("backend: {}\n", self.backend));
        out.push_str(&format!(
            "end-state-hash: {}\n",
            encode_hex(&self.end_state_hash)
        ));
        for (id, ir) in &self.ir_hashes {
            out.push_str(&format!("ir: {id} {}\n", ir.to_hex()));
        }
        out.push_str(&format!("author: {}\n", self.author_pubkey.encode_text()));
        out.push_str(&format!("signature: {}\n", encode_hex(&self.signature)));
        out
    }

    /// Decodes a `.entattest` text document (without verifying its signature).
    pub fn decode_text(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let first = lines
            .next()
            .ok_or_else(|| "empty attestation document".to_owned())?;
        if first != HEADER_LINE {
            return Err(format!(
                "invalid attestation header `{first}` (expected `{HEADER_LINE}`)"
            ));
        }
        let mut suite = None;
        let mut world_hash = None;
        let mut replay_hash = None;
        let mut frames = None;
        let mut backend = None;
        let mut end_state_hash = None;
        let mut ir_hashes = Vec::new();
        let mut author_pubkey = None;
        let mut signature = None;

        for line in lines {
            let (key, val) = line
                .split_once(':')
                .ok_or_else(|| format!("malformed attestation line `{line}`"))?;
            let key = key.trim();
            let val = val.trim();
            match key {
                "suite" => {
                    suite = Some(
                        SuiteId::parse(val)
                            .ok_or_else(|| format!("unknown suite `{val}` in attestation"))?,
                    );
                }
                "world-hash" => world_hash = Some(decode_hash32("world-hash", val)?),
                "replay-hash" => replay_hash = Some(decode_hash32("replay-hash", val)?),
                "frames" => {
                    frames = Some(
                        val.parse::<u64>()
                            .map_err(|_| format!("invalid frames count `{val}`"))?,
                    );
                }
                "backend" => backend = Some(val.to_owned()),
                "end-state-hash" => end_state_hash = Some(decode_hash32("end-state-hash", val)?),
                "ir" => {
                    let (id, hex) = val
                        .split_once(' ')
                        .ok_or_else(|| format!("malformed `ir:` entry `{val}`"))?;
                    let ir = IrHash::from_hex(hex.trim())
                        .ok_or_else(|| format!("invalid IR hash for `{id}`"))?;
                    ir_hashes.push((id.trim().to_owned(), ir));
                }
                "author" => author_pubkey = Some(PqPublicKey::decode_text(val)?),
                "signature" => signature = Some(decode_hex(val)?),
                other => {
                    return Err(format!("unknown attestation field `{other}`"));
                }
            }
        }

        let suite = suite.ok_or_else(|| "attestation missing `suite`".to_owned())?;
        let world_hash = world_hash.ok_or_else(|| "attestation missing `world-hash`".to_owned())?;
        let replay_hash =
            replay_hash.ok_or_else(|| "attestation missing `replay-hash`".to_owned())?;
        let frames = frames.ok_or_else(|| "attestation missing `frames`".to_owned())?;
        let backend = backend.ok_or_else(|| "attestation missing `backend`".to_owned())?;
        let end_state_hash =
            end_state_hash.ok_or_else(|| "attestation missing `end-state-hash`".to_owned())?;
        let author_pubkey =
            author_pubkey.ok_or_else(|| "attestation missing `author`".to_owned())?;
        let signature = signature.ok_or_else(|| "attestation missing `signature`".to_owned())?;

        Ok(Self {
            version: ATTESTATION_VERSION,
            suite,
            world_hash,
            replay_hash,
            frames,
            backend,
            end_state_hash,
            ir_hashes,
            author_pubkey,
            signature,
        })
    }

    /// Returns `true` when `text` starts with the `.entattest` header.
    pub fn is_attestation_text(text: &str) -> bool {
        text.lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            == Some(HEADER_LINE)
    }
}

fn decode_hash32(field: &str, hex: &str) -> Result<[u8; 32], String> {
    let raw = decode_hex(hex).map_err(|e| format!("invalid `{field}`: {e}"))?;
    if raw.len() != 32 {
        return Err(format!(
            "`{field}` must be 32 bytes (64 hex chars), got {} bytes",
            raw.len()
        ));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

/// Computes the canonical 256-bit digest of all committed `<~` states and
/// declared graph outputs in `report`, independent of backend fusion or
/// intermediate cache layout.
pub fn compute_session_state_hash(
    session: &mut Session,
    report: &Report,
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"entelechy.state.v1\0");

    // 1. Every committed `<~` state, sorted by `(node, port)`.
    let mut states: Vec<_> = session
        .holdings()
        .into_iter()
        .filter(|holding| holding.held == Held::State)
        .collect();
    states.sort_by(|a, b| a.node.cmp(&b.node).then_with(|| a.port.cmp(&b.port)));
    h.update(&(states.len() as u32).to_le_bytes());
    for holding in states {
        let node_name = holding.node.0.as_str();
        h.update(&(node_name.len() as u32).to_le_bytes());
        h.update(node_name.as_bytes());
        h.update(&(holding.port.len() as u32).to_le_bytes());
        h.update(holding.port.as_bytes());
        let data = session
            .field(holding.handle)
            .map_err(|e| format!("state `{}.{}`: {e}", holding.node, holding.port))?
            .clone();
        hash_field_data(&mut h, &data);
    }

    // 2. Every declared graph output on this frame, sorted by output name.
    let mut outputs = report.outputs.clone();
    outputs.sort_by(|a, b| a.0.cmp(&b.0));
    h.update(&(outputs.len() as u32).to_le_bytes());
    for (name, handle) in outputs {
        h.update(&(name.len() as u32).to_le_bytes());
        h.update(name.as_bytes());
        let data = session
            .field(handle)
            .map_err(|e| format!("output `{name}`: {e}"))?
            .clone();
        hash_field_data(&mut h, &data);
    }

    Ok(h.finalize())
}

#[cfg(feature = "documents")]
type WorldIdentity = ([u8; 32], Vec<(String, IrHash)>);

#[cfg(feature = "documents")]
fn session_world_identity(session: &mut Session) -> Result<WorldIdentity, String> {
    // Prefer the exact compiled bundle manifest when bundleable so a scene's
    // `world_hash` in `.entattest` matches its `.entc` capsule bit-for-bit.
    if let Ok(bundle) = session.bundle_default_fonts() {
        let manifest = compute_bundle_manifest(&bundle)?;
        return Ok((manifest.world_hash, manifest.ir_hashes));
    }

    // Fallback for dynamic scenes that cannot be statically bundled: hash the
    // running Graph topology, published IR hashes, active params, and inputs.
    let graph = session
        .graph()
        .cloned()
        .ok_or_else(|| "no scene is loaded".to_owned())?;
    let mut kernel_ids = BTreeSet::new();
    for node in &graph.nodes {
        kernel_ids.insert(node.kernel.clone());
    }
    let mut ir_hashes = Vec::new();
    for id in kernel_ids {
        if let Some(version) = session.runtime().kernel(&id)
            && let Some(module) = version.module()
        {
            ir_hashes.push((id.to_string(), entelechy_ir::semantic_hash(module)));
        }
    }
    ir_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let params = session.params().clone();
    let world_hash = compute_world_hash(&ir_hashes, &graph, &params, &[], &[], &[], &[], &[]);
    Ok((world_hash, ir_hashes))
}

/// Runs `replay_path` against `store` on `backend` (default `"jit"` or `"cpu"`),
/// asserting that all replay checks pass, and returns a Post-Quantum signed
/// [`ExecutionAttestation`].
#[cfg(feature = "documents")]
pub fn attest_replay_in(
    store: Arc<dyn crate::Store>,
    replay_path: &Path,
    keypair: &PqKeyPair,
    backend: &str,
) -> Result<ExecutionAttestation, String> {
    let raw_text = store
        .read_text(replay_path)
        .map_err(|e| format!("{}: {e}", replay_path.display()))?;
    let replay_hash = sha256(raw_text.as_bytes());
    let base = replay_path.parent().unwrap_or_else(|| Path::new("."));
    let replay = crate::replay::parse(&raw_text, base)
        .map_err(|e| format!("{}: {e}", replay_path.display()))?;

    let built = Session::build(
        backend,
        crate::Limits::default(),
        entelechy_gpu::Wait::blocking(),
    )
    .map_err(|e| format!("backend `{backend}`: {e}"))?;

    let mut world_identity: Option<WorldIdentity> = None;
    let mut end_state_hash: Option<[u8; 32]> = None;

    let mut each = |session: &mut Session, report: &Report| -> Result<(), String> {
        if world_identity.is_none() {
            world_identity = Some(session_world_identity(session)?);
        }
        end_state_hash = Some(compute_session_state_hash(session, report)?);
        Ok(())
    };
    let outcome = crate::replay::run_each(&replay, store, built.runtime, true, Some(&mut each))?;
    if !outcome.failures.is_empty() {
        return Err(format!(
            "cannot attest failing replay ({} failures): {}",
            outcome.failures.len(),
            outcome.failures.join("; ")
        ));
    }
    if outcome.frames == 0 {
        return Err("cannot attest replay with zero frames".into());
    }
    let (world_hash, ir_hashes) =
        world_identity.ok_or_else(|| "replay produced no world identity".to_owned())?;
    let end_state_hash =
        end_state_hash.ok_or_else(|| "replay produced no final state hash".to_owned())?;

    ExecutionAttestation::sign(
        world_hash,
        replay_hash,
        outcome.frames as u64,
        backend.to_owned(),
        end_state_hash,
        ir_hashes,
        keypair,
    )
}

/// Runs `replay_path` using the environment store and returns a signed
/// [`ExecutionAttestation`].
#[cfg(feature = "documents")]
pub fn attest_replay(
    replay_path: &Path,
    keypair: &PqKeyPair,
    backend: &str,
) -> Result<ExecutionAttestation, String> {
    let store = crate::SessionOptions::from_environment().store();
    attest_replay_in(store, replay_path, keypair, backend)
}

/// Verifies both the Post-Quantum signature of `attestation` and bit-exact
/// re-execution of `replay_path` on `backend` against `store`.
#[cfg(feature = "documents")]
pub fn verify_replay_attestation_in(
    store: Arc<dyn crate::Store>,
    attestation: &ExecutionAttestation,
    replay_path: &Path,
    backend: &str,
) -> Result<AttestationVerification, String> {
    attestation.verify_signature()?;

    let raw_text = store
        .read_text(replay_path)
        .map_err(|e| format!("{}: {e}", replay_path.display()))?;
    let replay_hash = sha256(raw_text.as_bytes());
    if replay_hash != attestation.replay_hash {
        return Err(format!(
            "replay hash mismatch: attested {}, actual {}",
            encode_hex(&attestation.replay_hash),
            encode_hex(&replay_hash)
        ));
    }

    let base = replay_path.parent().unwrap_or_else(|| Path::new("."));
    let replay = crate::replay::parse(&raw_text, base)
        .map_err(|e| format!("{}: {e}", replay_path.display()))?;
    let built = Session::build(
        backend,
        crate::Limits::default(),
        entelechy_gpu::Wait::blocking(),
    )
    .map_err(|e| format!("backend `{backend}`: {e}"))?;

    let mut world_identity: Option<WorldIdentity> = None;
    let mut end_state_hash: Option<[u8; 32]> = None;
    let mut each = |session: &mut Session, report: &Report| -> Result<(), String> {
        if world_identity.is_none() {
            world_identity = Some(session_world_identity(session)?);
        }
        end_state_hash = Some(compute_session_state_hash(session, report)?);
        Ok(())
    };
    let outcome = crate::replay::run_each(&replay, store, built.runtime, true, Some(&mut each))?;
    if !outcome.failures.is_empty() {
        return Err(format!(
            "re-executed replay failed: {}",
            outcome.failures.join("; ")
        ));
    }
    if outcome.frames as u64 != attestation.frames {
        return Err(format!(
            "frame count mismatch: attested {}, actual {}",
            attestation.frames, outcome.frames
        ));
    }
    let (world_hash, ir_hashes) =
        world_identity.ok_or_else(|| "re-execution produced no world identity".to_owned())?;
    let end_state_hash =
        end_state_hash.ok_or_else(|| "re-execution produced no final state hash".to_owned())?;

    if world_hash != attestation.world_hash {
        return Err(format!(
            "world_hash mismatch: attested {}, actual {}",
            encode_hex(&attestation.world_hash),
            encode_hex(&world_hash)
        ));
    }
    if ir_hashes != attestation.ir_hashes {
        return Err("re-executed IR hash set does not match attestation".into());
    }
    if end_state_hash != attestation.end_state_hash {
        return Err(format!(
            "end_state_hash mismatch: attested {}, actual {}",
            encode_hex(&attestation.end_state_hash),
            encode_hex(&end_state_hash)
        ));
    }

    Ok(AttestationVerification {
        author_fingerprint: attestation.author_pubkey.fingerprint(),
        suite: attestation.suite,
        verified_backend: backend.to_owned(),
        frames: attestation.frames,
        world_hash,
        end_state_hash,
    })
}

/// Verifies `attestation` by re-executing `replay_path` using the environment store.
#[cfg(feature = "documents")]
pub fn verify_replay_attestation(
    attestation: &ExecutionAttestation,
    replay_path: &Path,
    backend: &str,
) -> Result<AttestationVerification, String> {
    let store = crate::SessionOptions::from_environment().store();
    verify_replay_attestation_in(store, attestation, replay_path, backend)
}

#[cfg(all(test, feature = "documents"))]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::Store;

    #[test]
    fn deterministic_replay_attestation_matches_across_cpu_and_jit_and_rejects_tamper() {
        let mem = Arc::new(crate::Memory::default());
        let scene_path = PathBuf::from("/virtual/attest_demo/scene.esn");
        let kernel_path = PathBuf::from("/virtual/attest_demo/kernels/step.ent");
        let replay_path = PathBuf::from("/virtual/attest_demo/tests/run.replay");

        mem.write(
            &kernel_path,
            br#"kernel attest.seed@1 {
    requires { field.write; }
    output out: Rows<Int>;
    compute {
        return element() + 1;
    }
}

kernel attest.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output out: Rows<Int>;
    compute {
        return at(prev, element()) + 3;
    }
}
"#,
        )
        .expect("write kernel");
        mem.write(
            &scene_path,
            br#"use "kernels/step.ent";

node init: attest.seed@1 {
    domain = 4;
}

node step: attest.step@1 {
    prev <~ step.out from init.out;
    domain = 4;
}

output main <- step.out;
"#,
        )
        .expect("write scene");
        mem.write(
            &replay_path,
            b"scene ../scene.esn\nframe 0.0\nframe 0.1\nframe 0.2\nexpect step.out[0] = 10\n",
        )
        .expect("write replay");

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x77; 48]);
        let attest = attest_replay_in(Arc::clone(&mem) as Arc<dyn Store>, &replay_path, &kp, "cpu")
            .expect("attest on cpu");
        assert_eq!(attest.frames, 3);

        // Text round-trip preserves exact signature validity.
        let encoded = attest.encode_text();
        assert!(ExecutionAttestation::is_attestation_text(&encoded));
        let decoded = ExecutionAttestation::decode_text(&encoded).expect("decode text");
        assert_eq!(decoded, attest);
        decoded.verify_signature().expect("sig ok");

        // Verify on CPU (and on JIT when compiled in) -> bit-identical state hash!
        let verified_cpu = verify_replay_attestation_in(
            Arc::clone(&mem) as Arc<dyn Store>,
            &decoded,
            &replay_path,
            "cpu",
        )
        .expect("verify on cpu");
        assert_eq!(verified_cpu.end_state_hash, attest.end_state_hash);

        #[cfg(all(feature = "jit", not(target_os = "ios")))]
        {
            let verified_jit = verify_replay_attestation_in(
                Arc::clone(&mem) as Arc<dyn Store>,
                &decoded,
                &replay_path,
                "jit",
            )
            .expect("cpu-attested replay must verify bit-identically on jit");
            assert_eq!(verified_jit.end_state_hash, attest.end_state_hash);
        }

        // Tampering with end-state-hash breaks verification immediately.
        let mut tampered = decoded.clone();
        tampered.end_state_hash[0] ^= 0xff;
        assert!(tampered.verify_signature().is_err());

        // Modifying the kernel law so state diverges breaks re-execution verification.
        mem.write(
            &kernel_path,
            br#"kernel attest.seed@1 {
    requires { field.write; }
    output out: Rows<Int>;
    compute {
        return element() + 2;
    }
}

kernel attest.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output out: Rows<Int>;
    compute {
        return at(prev, element()) + 3;
    }
}
"#,
        )
        .expect("rewrite kernel");
        assert!(
            verify_replay_attestation_in(
                Arc::clone(&mem) as Arc<dyn Store>,
                &decoded,
                &replay_path,
                "cpu",
            )
            .is_err()
        );
    }
}
