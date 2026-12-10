#![warn(missing_docs)]
//! Pure Post-Quantum Entelechy World Capsules (`.entc`), compiled scene
//! [`bundle::Bundle`] streams, canonical semantic `world_hash`, zero-trust
//! [`SandboxPolicy`], `.entattest` execution attestation codecs, and
//! protocol-agnostic URI / HTTP 402 parsing.
//!
//! This crate has **zero external dependencies**, **zero `unsafe`**, **zero
//! backend coupling** (no GPU, JIT, or CPU execution engine), and **zero
//! filesystem, network, or subprocess IO**: every function is a pure
//! byte-to-structure / cryptographic / mathematical verification primitive.

pub mod attest;
pub mod bundle;
pub mod codec;
pub mod hash;
pub mod policy;
pub mod proof;
pub mod uri;

pub use attest::{ATTESTATION_SIGN_CTX, ATTESTATION_VERSION, ExecutionAttestation};
pub use codec::{
    CAPSULE_MAGIC, CAPSULE_SIGN_CTX, CAPSULE_VERSION, Capsule, CapsuleProof, CapsuleTrust,
    MAX_CAPSULE_BYTES, VerifiedCapsule, clean_source_path, is_capsule_bytes,
};
pub use hash::{
    BundleManifest, compute_bundle_manifest, compute_world_hash, hash_domain, hash_field_data,
};
pub use policy::{DEFAULT_SANDBOX_WORDS, DEFAULT_SANDBOX_WORK, SandboxPolicy};
pub use proof::{IR_PROOF_KIND, certify_bundle_proofs, certify_module_proof, verify_bundle_proofs};
pub use uri::{FetchOutcome, PaymentChallenge, WorldUri, parse_http_402};
