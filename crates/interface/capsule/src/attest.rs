//! Pure Post-Quantum Deterministic Execution Attestation (`.entattest`) codec
//! and signature verification.
//!
//! Re-executing `.replay` scripts to mint or confirm an attestation lives in
//! `entelechy_session::capsule::attest`; this module contains only the pure
//! cryptographic structure and text codec with zero backend or IO coupling.

use entelechy_ir::{IrHash, Sha256};
use entelechy_pq::{PqKeyPair, PqPublicKey, SuiteId, decode_hex, encode_hex};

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

#[cfg(test)]
mod tests {
    use entelechy_pq::sha256;

    use super::*;

    #[test]
    fn attestation_text_codec_and_signature_roundtrip() {
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x42; 48]);
        let att = ExecutionAttestation::sign(
            sha256(b"world"),
            sha256(b"replay"),
            60,
            "jit".into(),
            sha256(b"state"),
            vec![("demo.step@1".into(), IrHash::from_bytes(sha256(b"ir")))],
            &kp,
        )
        .expect("sign");
        let text = att.encode_text();
        assert!(ExecutionAttestation::is_attestation_text(&text));
        let decoded = ExecutionAttestation::decode_text(&text).expect("decode");
        assert_eq!(decoded, att);
        decoded.verify_signature().expect("verify");

        let mut tampered = decoded.clone();
        tampered.frames += 1;
        assert!(tampered.verify_signature().is_err());
    }
}
