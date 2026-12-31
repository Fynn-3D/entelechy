//! Deterministic replay execution and verification for Post-Quantum
//! [`ExecutionAttestation`]s (`.entattest`).
//!
//! Pure `.entattest` encoding and signature verification live in
//! `entelechy_capsule::attest`; this module provides the session/replay
//! execution hooks that compute canonical final state hashes and confirm
//! bit-exact reproduction across `cpu` and `jit` backends.

#[cfg(feature = "documents")]
use std::collections::BTreeSet;
#[cfg(feature = "documents")]
use std::path::Path;
#[cfg(feature = "documents")]
use std::sync::Arc;

use entelechy_graph::{Held, Report};
#[cfg(feature = "documents")]
use entelechy_ir::IrHash;
use entelechy_ir::Sha256;

use super::hash_field_data;
#[cfg(feature = "documents")]
use super::{compute_bundle_manifest, compute_world_hash};
use crate::Session;
#[cfg(feature = "documents")]
use crate::pq::{PqKeyPair, SuiteId, encode_hex, sha256};

pub use entelechy_capsule::attest::{
    ATTESTATION_SIGN_CTX, ATTESTATION_VERSION, ExecutionAttestation,
};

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

        let encoded = attest.encode_text();
        assert!(ExecutionAttestation::is_attestation_text(&encoded));
        let decoded = ExecutionAttestation::decode_text(&encoded).expect("decode text");
        assert_eq!(decoded, attest);
        decoded.verify_signature().expect("sig ok");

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

        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows"),
            any(feature = "jit", feature = "native-jit")
        ))]
        {
            let verified_native = verify_replay_attestation_in(
                Arc::clone(&mem) as Arc<dyn Store>,
                &decoded,
                &replay_path,
                "native",
            )
            .expect("cpu-attested replay must verify bit-identically on native");
            assert_eq!(verified_native.end_state_hash, attest.end_state_hash);
        }

        let mut tampered = decoded.clone();
        tampered.end_state_hash[0] ^= 0xff;
        assert!(tampered.verify_signature().is_err());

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

    #[test]
    fn dotted_kernel_names_attest_and_verify_identically() {
        // Regression test: ASCII '.' (46) < '@' (64), so `"foo.grad@1"` sorts
        // before `"foo@1"` as a string while `KernelId::Ord` puts `"foo@1"`
        // first. `compute_bundle_manifest` and `ExecutionAttestation::sign`
        // must agree on canonical `"name@version"` order.
        let mem = Arc::new(crate::Memory::default());
        let scene_path = PathBuf::from("/virtual/dotted_attest/scene.esn");
        let kernel_path = PathBuf::from("/virtual/dotted_attest/kernels/ad.ent");
        let replay_path = PathBuf::from("/virtual/dotted_attest/tests/run.replay");

        mem.write(
            &kernel_path,
            br#"kernel ad.loss@1 {
    requires { field.write; }
    output out: Rows<Int>;
    compute {
        return element() + 1;
    }
}

kernel ad.loss.grad@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output out: Rows<Int>;
    compute {
        return at(prev, element()) * 2;
    }
}
"#,
        )
        .expect("write kernel");
        mem.write(
            &scene_path,
            br#"use "kernels/ad.ent";

node base: ad.loss@1 {
    domain = 4;
}

node grad: ad.loss.grad@1 {
    prev <- base.out;
    domain = 4;
}

output main <- grad.out;
"#,
        )
        .expect("write scene");
        mem.write(
            &replay_path,
            b"scene ../scene.esn\nframe 0.0\nexpect grad.out[0] = 2\n",
        )
        .expect("write replay");

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x88; 48]);
        let attest = attest_replay_in(Arc::clone(&mem) as Arc<dyn Store>, &replay_path, &kp, "cpu")
            .expect("attest dotted kernels on cpu");
        assert_eq!(attest.ir_hashes.len(), 2);
        assert_eq!(attest.ir_hashes[0].0, "ad.loss.grad@1");
        assert_eq!(attest.ir_hashes[1].0, "ad.loss@1");

        let verified_cpu = verify_replay_attestation_in(
            Arc::clone(&mem) as Arc<dyn Store>,
            &attest,
            &replay_path,
            "cpu",
        )
        .expect("verify dotted kernels on cpu");
        assert_eq!(verified_cpu.end_state_hash, attest.end_state_hash);

        #[cfg(all(feature = "jit", not(target_os = "ios")))]
        {
            let verified_jit = verify_replay_attestation_in(
                Arc::clone(&mem) as Arc<dyn Store>,
                &attest,
                &replay_path,
                "jit",
            )
            .expect("verify dotted kernels on jit");
            assert_eq!(verified_jit.end_state_hash, attest.end_state_hash);
        }
    }
}
