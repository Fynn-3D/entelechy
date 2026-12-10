//! Post-Quantum Entelechy World Capsules (`.entc`): cryptographically signed,
//! content-addressed, proof-carrying compiled worlds with zero-trust sandbox
//! enforcement and optional signed sources for live `:fork` co-creation.
//!
//! A capsule wraps a compiled [`Bundle`] together with:
//! - a canonical semantic `world_hash` over validated IR modules (`IrHash`),
//!   lowered graph topology, parameters, static inputs, device bindings, and
//!   bundled font atlases;
//! - an explicit capability manifest and peak Kernel work budget, re-derived
//!   and checked against the decoded bundle during [`Capsule::verify`];
//! - optional parent lineage (`parent_world_hash`) forming a cryptographic
//!   fork DAG across worlds;
//! - optional proof certificates ([`CapsuleProof`]) and signed project sources;
//! - a NIST Post-Quantum signature ([`SuiteId::MlDsa65`],
//!   [`SuiteId::SlhDsaSha2_128s`], or [`SuiteId::SlhDsaSha2_128f`]).

pub mod attest;
pub mod transport;

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "documents")]
use std::path::PathBuf;
#[cfg(feature = "documents")]
use std::sync::Arc;

use entelechy_abi::{Domain, Scalar, Value};
use entelechy_graph::{Binding, DomainExpr, DomainOp, DomainSpec, Graph, ParamValue, Source};
use entelechy_ir::{IrHash, Module, Sha256, semantic_hash};
use entelechy_kernel::FieldData;

use crate::bundle::{Bundle, BundledAtlas, BundledFont, BundledSave};
use crate::pq::{PqKeyPair, PqPublicKey, SuiteId, encode_hex, sha256};
use crate::{Limits, Session};

/// Sixteen-byte binary header identifying an Entelechy PQ World Capsule (`.entc`).
pub const CAPSULE_MAGIC: &[u8; 16] = b"ENTCAPSULE\0\0\0\0\0\0";

/// Current PQ World Capsule wire format version.
pub const CAPSULE_VERSION: u32 = 1;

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
    /// Whether the capsule carries signed source documents enabling `:fork`.
    pub forkable: bool,
    /// Number of signed source documents carried by the capsule.
    pub source_count: usize,
    /// Whether [`SandboxPolicy::enforce`] validated and clamped this capsule.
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
    /// Optional signed project sources `(relative_path, utf8_text)`, root scene first.
    pub sources: Vec<(String, String)>,
    /// Encoded compiled [`Bundle`] payload.
    pub bundle_bytes: Vec<u8>,
    /// Post-quantum signature over [`Capsule::signing_digest`] under [`CAPSULE_SIGN_CTX`].
    pub signature: Vec<u8>,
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

/// Canonical manifest extracted from a compiled [`Bundle`] (or live scene).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleManifest {
    /// Canonical 256-bit semantic world hash.
    pub world_hash: [u8; 32],
    /// Sorted `(KernelId, IrHash)` list.
    pub ir_hashes: Vec<(String, IrHash)>,
    /// Sorted union of required Kernel and Host device capabilities.
    pub capabilities: Vec<String>,
    /// Peak Kernel loop budget across all modules.
    pub max_budget: u32,
}

/// Zero-trust execution policy enforced before opening an untrusted capsule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Maximum Host memory budget in 32-bit words (default: 512 MiB).
    pub max_words: usize,
    /// Maximum loop iterations per Kernel run (default: 1,000,000,000).
    pub max_work: u64,
    /// Capabilities that cause immediate refusal when requested by a capsule.
    pub denied_capabilities: BTreeSet<String>,
    /// Whether persistent save slots (`bundle.saves`) are permitted.
    pub allow_saves: bool,
    /// Whether host clipboard read/write devices are permitted.
    pub allow_clipboard: bool,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self::zero_trust()
    }
}

impl SandboxPolicy {
    /// Default zero-trust world-browser sandbox: 512 MiB Host memory cap, 1B
    /// work-unit cap, no filesystem access, no persistent saves, no clipboard.
    pub fn zero_trust() -> Self {
        let denied = [
            "file.read",
            "file.write",
            "file.delete",
            "clipboard.read",
            "clipboard.write",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        Self {
            max_words: crate::budget_of_megabytes(512),
            max_work: 1_000_000_000,
            denied_capabilities: denied,
            allow_saves: false,
            allow_clipboard: false,
        }
    }

    /// Allows persistent saves (`file.read`, `file.write`) when `allow` is true.
    pub fn with_saves(mut self, allow: bool) -> Self {
        self.allow_saves = allow;
        if allow {
            self.denied_capabilities.remove("file.read");
            self.denied_capabilities.remove("file.write");
        } else {
            self.denied_capabilities.insert("file.read".to_owned());
            self.denied_capabilities.insert("file.write".to_owned());
        }
        self
    }

    /// Allows clipboard access (`clipboard.read`, `clipboard.write`) when `allow` is true.
    pub fn with_clipboard(mut self, allow: bool) -> Self {
        self.allow_clipboard = allow;
        if allow {
            self.denied_capabilities.remove("clipboard.read");
            self.denied_capabilities.remove("clipboard.write");
        } else {
            self.denied_capabilities.insert("clipboard.read".to_owned());
            self.denied_capabilities
                .insert("clipboard.write".to_owned());
        }
        self
    }

    /// Validates a verified capsule against this sandbox policy, strips
    /// disallowed device hooks, clamps `requested` Host limits, and marks
    /// `verified.trust.sandboxed = true`.
    pub fn enforce(
        &self,
        verified: &mut VerifiedCapsule,
        requested: Limits,
    ) -> Result<Limits, String> {
        for cap in &verified.trust.capabilities {
            if self.denied_capabilities.contains(cap) {
                return Err(format!(
                    "zero-trust sandbox refused capsule `{}`: disallowed capability `{cap}`",
                    verified.trust.title
                ));
            }
        }
        if !self.allow_saves {
            verified.bundle.saves.clear();
        }
        if !self.allow_clipboard {
            verified
                .bundle
                .feeds
                .retain(|(_, dev)| dev != crate::devices::CLIPBOARD);
            verified
                .bundle
                .presented
                .retain(|(_, dev)| dev != crate::devices::CLIPBOARD);
        }
        verified.trust.sandboxed = true;
        Ok(Limits {
            words: requested.words.min(self.max_words),
            work: requested.work.min(self.max_work),
            small: requested.small,
        })
    }
}

/// Validates every IR module in `bundle` and computes its canonical
/// [`BundleManifest`] (`world_hash`, `ir_hashes`, `capabilities`, `max_budget`).
pub fn compute_bundle_manifest(bundle: &Bundle) -> Result<BundleManifest, String> {
    let mut modules_sorted: Vec<&Module> = bundle.modules.iter().collect();
    modules_sorted.sort_by(|a, b| a.manifest.id.cmp(&b.manifest.id));

    let mut ir_hashes = Vec::with_capacity(modules_sorted.len());
    let mut caps = BTreeSet::new();
    let mut max_budget = 0u32;

    for module in &modules_sorted {
        entelechy_ir::validate((*module).clone()).map_err(|e| {
            format!(
                "capsule IR validation failed for `{}`: {e}",
                module.manifest.id
            )
        })?;
        ir_hashes.push((module.manifest.id.to_string(), semantic_hash(module)));
        for cap in module.manifest.requires.iter() {
            caps.insert(cap.name().to_owned());
        }
        max_budget = max_budget.max(module.manifest.budget);
    }

    for (_, device) in &bundle.feeds {
        if device == crate::devices::CLIPBOARD {
            caps.insert("clipboard.read".to_owned());
        } else {
            caps.insert(format!("device.read.{device}"));
        }
    }
    for (_, device) in &bundle.presented {
        if device == crate::devices::CLIPBOARD {
            caps.insert("clipboard.write".to_owned());
        } else {
            caps.insert(format!("device.write.{device}"));
        }
    }
    if !bundle.saves.is_empty() {
        caps.insert("file.write".to_owned());
        if bundle.saves.iter().any(|s| !s.inputs.is_empty()) {
            caps.insert("file.read".to_owned());
        }
    }

    let world_hash = compute_world_hash(
        &ir_hashes,
        &bundle.graph,
        &bundle.params,
        &bundle.inputs,
        &bundle.presented,
        &bundle.feeds,
        &bundle.fonts,
        &bundle.saves,
    );

    Ok(BundleManifest {
        world_hash,
        ir_hashes,
        capabilities: caps.into_iter().collect(),
        max_budget,
    })
}

/// Computes the canonical 256-bit semantic world hash over sorted IR hashes,
/// graph topology, parameter overrides, static Field inputs, device bindings,
/// fonts, and save slots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_world_hash(
    ir_hashes: &[(String, IrHash)],
    graph: &Graph,
    params: &BTreeMap<String, Value>,
    inputs: &[(String, FieldData)],
    presented: &[(String, String)],
    feeds: &[(String, String)],
    fonts: &[BundledFont],
    saves: &[BundledSave],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"entelechy.world.v1\0");

    // 1. Semantic IR module hashes (sorted by KernelId).
    let mut ir_sorted = ir_hashes.to_vec();
    ir_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    hash_u32(&mut h, ir_sorted.len() as u32);
    for (id, digest) in &ir_sorted {
        hash_str(&mut h, id);
        h.update(digest.as_bytes());
    }

    // 2. Graph topology (independent of node document ordering / source spans).
    hash_str(&mut h, &graph.name);

    let mut exts = graph.externals.clone();
    exts.sort();
    hash_u32(&mut h, exts.len() as u32);
    for ext in &exts {
        hash_str(&mut h, ext);
    }

    let mut texts = graph.texts.clone();
    texts.sort();
    hash_u32(&mut h, texts.len() as u32);
    for (name, text) in &texts {
        hash_str(&mut h, name);
        hash_str(&mut h, text);
    }

    let mut gparams: Vec<&_> = graph.params.iter().collect();
    gparams.sort_by(|a, b| a.name.cmp(&b.name));
    hash_u32(&mut h, gparams.len() as u32);
    for gp in gparams {
        hash_str(&mut h, &gp.name);
        hash_str(&mut h, &gp.ty);
        hash_value(&mut h, &gp.default);
    }

    let mut nodes: Vec<&_> = graph.nodes.iter().collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    hash_u32(&mut h, nodes.len() as u32);
    for node in nodes {
        hash_str(&mut h, node.id.0.as_str());
        hash_str(&mut h, &node.kernel.to_string());
        hash_u32(&mut h, node.inputs.len() as u32);
        for (port, binding) in &node.inputs {
            hash_str(&mut h, port);
            hash_binding(&mut h, binding);
        }
        hash_u32(&mut h, node.params.len() as u32);
        for (name, pval) in &node.params {
            hash_str(&mut h, name);
            match pval {
                ParamValue::Literal(v) => {
                    h.update(&[0]);
                    hash_value(&mut h, v);
                }
                ParamValue::Graph(g) => {
                    h.update(&[1]);
                    hash_str(&mut h, g);
                }
            }
        }
        match &node.domain {
            None => h.update(&[0]),
            Some(spec) => {
                h.update(&[1]);
                hash_domain_spec(&mut h, spec);
            }
        }
        h.update(&[u8::from(node.is_async)]);
        hash_u32(&mut h, node.awake.len() as u32);
        for awake in &node.awake {
            hash_source(&mut h, &awake.source);
            hash_u32(&mut h, awake.row);
        }
    }

    // Outputs preserve authored presentation order (index 0 is the primary output).
    hash_u32(&mut h, graph.outputs.len() as u32);
    for (name, source) in &graph.outputs {
        hash_str(&mut h, name);
        hash_source(&mut h, source);
    }

    let mut fallbacks = graph.fallbacks.clone();
    fallbacks.sort_by(|a, b| a.0.cmp(&b.0));
    hash_u32(&mut h, fallbacks.len() as u32);
    for (name, source) in &fallbacks {
        hash_str(&mut h, name);
        hash_source(&mut h, source);
    }

    // 3. Active graph parameter overrides.
    hash_u32(&mut h, params.len() as u32);
    for (name, value) in params {
        hash_str(&mut h, name);
        hash_value(&mut h, value);
    }

    // 4. Static external Field inputs (sorted by external name).
    let mut input_refs: Vec<(&str, &FieldData)> =
        inputs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    input_refs.sort_by(|a, b| a.0.cmp(b.0));
    hash_u32(&mut h, input_refs.len() as u32);
    for (name, data) in input_refs {
        hash_str(&mut h, name);
        hash_field_data(&mut h, data);
    }

    // 5. Device bindings (sorted).
    let mut pres = presented.to_vec();
    pres.sort();
    hash_u32(&mut h, pres.len() as u32);
    for (out, dev) in &pres {
        hash_str(&mut h, out);
        hash_str(&mut h, dev);
    }

    let mut fd = feeds.to_vec();
    fd.sort();
    hash_u32(&mut h, fd.len() as u32);
    for (inp, dev) in &fd {
        hash_str(&mut h, inp);
        hash_str(&mut h, dev);
    }

    // 6. Bundled font atlases (sorted by node name).
    let mut font_refs: Vec<&BundledFont> = fonts.iter().collect();
    font_refs.sort_by(|a, b| a.node.cmp(&b.node));
    hash_u32(&mut h, font_refs.len() as u32);
    for font in font_refs {
        hash_str(&mut h, &font.node);
        hash_source(&mut h, &font.codes);
        for out in &font.outputs {
            hash_str(&mut h, out);
        }
        match &*font.atlas {
            BundledAtlas::Compact(compact) => {
                h.update(&[0]);
                let mut buf = Vec::new();
                compact.write_to(&mut buf);
                hash_bytes(&mut h, &buf);
            }
            BundledAtlas::Fields {
                glyphs,
                segments,
                metrics,
            } => {
                h.update(&[1]);
                hash_field_data(&mut h, glyphs);
                hash_field_data(&mut h, segments);
                hash_field_data(&mut h, metrics);
            }
        }
    }

    // 7. Declared save slots (sorted by slot).
    let mut save_refs: Vec<&BundledSave> = saves.iter().collect();
    save_refs.sort_by(|a, b| a.slot.cmp(&b.slot));
    hash_u32(&mut h, save_refs.len() as u32);
    for save in save_refs {
        hash_str(&mut h, &save.slot);
        hash_str(&mut h, &save.output);
        h.update(&[u8::from(save.bytes)]);
        hash_u32(&mut h, save.inputs.len() as u32);
        for (inp, ty) in &save.inputs {
            hash_str(&mut h, inp);
            match ty {
                None => h.update(&[0]),
                Some(t) => {
                    h.update(&[1]);
                    hash_str(&mut h, t);
                }
            }
        }
        hash_u32(&mut h, save.columns.len() as u32);
        for col in &save.columns {
            hash_str(&mut h, col);
        }
    }

    h.finalize()
}

fn hash_u32(h: &mut Sha256, v: u32) {
    h.update(&v.to_le_bytes());
}

fn hash_u64(h: &mut Sha256, v: u64) {
    h.update(&v.to_le_bytes());
}

fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    hash_u64(h, bytes.len() as u64);
    h.update(bytes);
}

fn hash_str(h: &mut Sha256, s: &str) {
    hash_bytes(h, s.as_bytes());
}

fn hash_source(h: &mut Sha256, source: &Source) {
    match source {
        Source::External(name) => {
            h.update(&[0]);
            hash_str(h, name);
        }
        Source::Node { node, port } => {
            h.update(&[1]);
            hash_str(h, node.0.as_str());
            hash_str(h, port);
        }
    }
}

fn hash_binding(h: &mut Sha256, binding: &Binding) {
    match binding {
        Binding::Now(src) => {
            h.update(&[0]);
            hash_source(h, src);
        }
        Binding::Previous {
            source,
            initial,
            migration,
        } => {
            h.update(&[1]);
            hash_source(h, source);
            hash_source(h, initial);
            match migration {
                None => h.update(&[0]),
                Some(k) => {
                    h.update(&[1]);
                    hash_str(h, &k.to_string());
                }
            }
        }
    }
}

fn hash_domain_expr(h: &mut Sha256, expr: &DomainExpr) {
    match expr {
        DomainExpr::Int(v) => {
            h.update(&[0]);
            h.update(&v.to_le_bytes());
        }
        DomainExpr::Float(v) => {
            h.update(&[1]);
            h.update(&v.to_bits().to_le_bytes());
        }
        DomainExpr::Name(name) => {
            h.update(&[2]);
            hash_str(h, name);
        }
        DomainExpr::Count(port) => {
            h.update(&[3]);
            hash_str(h, port);
        }
        DomainExpr::Size(port) => {
            h.update(&[4]);
            hash_str(h, port);
        }
        DomainExpr::Value(port, row) => {
            h.update(&[5]);
            hash_str(h, port);
            hash_u32(h, *row);
        }
        DomainExpr::Context(name) => {
            h.update(&[6]);
            hash_str(h, name);
        }
        DomainExpr::Vector(items) => {
            h.update(&[7]);
            hash_u32(h, items.len() as u32);
            for item in items {
                hash_domain_expr(h, item);
            }
        }
        DomainExpr::Call(name, args) => {
            h.update(&[8]);
            hash_str(h, name);
            hash_u32(h, args.len() as u32);
            for arg in args {
                hash_domain_expr(h, arg);
            }
        }
        DomainExpr::Neg(inner) => {
            h.update(&[9]);
            hash_domain_expr(h, inner);
        }
        DomainExpr::Binary(op, left, right) => {
            h.update(&[10]);
            let tag = match op {
                DomainOp::Add => 0u8,
                DomainOp::Sub => 1,
                DomainOp::Mul => 2,
                DomainOp::Div => 3,
                DomainOp::Shl => 4,
            };
            h.update(&[tag]);
            hash_domain_expr(h, left);
            hash_domain_expr(h, right);
        }
    }
}

fn hash_domain_spec(h: &mut Sha256, spec: &DomainSpec) {
    match spec {
        DomainSpec::Literal(domain) => {
            h.update(&[0]);
            hash_domain(h, *domain);
        }
        DomainSpec::Expr(expr) => {
            h.update(&[1]);
            hash_domain_expr(h, expr);
        }
    }
}

pub(crate) fn hash_domain(h: &mut Sha256, domain: Domain) {
    match domain {
        Domain::Rows(n) => {
            h.update(&[0]);
            hash_u32(h, n);
        }
        Domain::Grid(w, ht) => {
            h.update(&[1]);
            hash_u32(h, w);
            hash_u32(h, ht);
        }
        Domain::Volume(w, ht, d) => {
            h.update(&[2]);
            hash_u32(h, w);
            hash_u32(h, ht);
            hash_u32(h, d);
        }
    }
}

pub(crate) fn hash_field_data(h: &mut Sha256, data: &FieldData) {
    let scalars = data.schema().scalars();
    hash_u32(h, scalars.len() as u32);
    for scalar in scalars {
        let tag = match scalar {
            Scalar::Float => 0u8,
            Scalar::Int => 1,
            Scalar::Bool => 2,
            Scalar::Double => 3,
            Scalar::Long => 4,
        };
        h.update(&[tag]);
    }
    h.update(&[u8::from(data.schema().is_pixel())]);
    hash_domain(h, data.domain());
    if let Some(blocks) = data.blocks() {
        h.update(&[1]);
        h.update(&[blocks.format() as u8]);
        hash_bytes(h, blocks.bytes());
    } else {
        h.update(&[0]);
        let words = data.storage();
        hash_u64(h, words.len() as u64);
        for &word in words {
            h.update(&word.to_le_bytes());
        }
    }
}

fn hash_value(h: &mut Sha256, value: &Value) {
    match value {
        Value::Float(x) => {
            h.update(&[0]);
            h.update(&x.to_bits().to_le_bytes());
        }
        Value::Int(x) => {
            h.update(&[1]);
            h.update(&x.to_le_bytes());
        }
        Value::Bool(x) => {
            h.update(&[2, u8::from(*x)]);
        }
        Value::Vec2(v) => {
            h.update(&[3]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Vec3(v) => {
            h.update(&[4]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Vec4(v) => {
            h.update(&[5]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::IVec2(v) => {
            h.update(&[6]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::IVec3(v) => {
            h.update(&[7]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::IVec4(v) => {
            h.update(&[8]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::Mat2(v) => {
            h.update(&[9]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Mat3(v) => {
            h.update(&[10]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Mat4(v) => {
            h.update(&[11]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Double(x) => {
            h.update(&[12]);
            h.update(&x.to_bits().to_le_bytes());
        }
        Value::Long(x) => {
            h.update(&[13]);
            h.update(&x.to_le_bytes());
        }
        Value::DVec2(v) => {
            h.update(&[14]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DVec3(v) => {
            h.update(&[15]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DVec4(v) => {
            h.update(&[16]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::LVec2(v) => {
            h.update(&[17]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::LVec3(v) => {
            h.update(&[18]);
            for x in v.iter() {
                h.update(&x.to_le_bytes());
            }
        }
        Value::DMat2(v) => {
            h.update(&[19]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DMat3(v) => {
            h.update(&[20]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DMat4(v) => {
            h.update(&[21]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Record(fields) => {
            h.update(&[22]);
            hash_u32(h, fields.len() as u32);
            for field in fields {
                hash_value(h, field);
            }
        }
    }
}

impl Capsule {
    /// Packs `bundle`, metadata, optional proofs, and optional project sources
    /// into a Post-Quantum signed [`Capsule`].
    pub fn pack_and_sign(
        bundle: Bundle,
        title: String,
        parent_world_hash: Option<[u8; 32]>,
        sources: Vec<(String, String)>,
        proofs: Vec<CapsuleProof>,
        keypair: &PqKeyPair,
    ) -> Result<Self, String> {
        if title.len() > MAX_TEXT_BYTES {
            return Err("capsule title exceeds maximum length".into());
        }
        if proofs.len() > MAX_CAPSULE_PROOFS {
            return Err("capsule exceeds maximum proof count".into());
        }
        if sources.len() > MAX_CAPSULE_SOURCES {
            return Err("capsule exceeds maximum source count".into());
        }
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
        let author_pubkey = keypair.public.clone();
        let suite = keypair.suite;

        let mut capsule = Self {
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
            sources: clean_sources,
            bundle_bytes,
            signature: Vec::new(),
        };
        let digest = capsule.signing_digest();
        capsule.signature = keypair.sign(&digest, CAPSULE_SIGN_CTX)?;
        Ok(capsule)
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
        if version != CAPSULE_VERSION {
            return Err(format!(
                "unsupported capsule version {version} (expected {CAPSULE_VERSION})"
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
    /// clamps `limits`, and opens the compiled [`Bundle`] on `backend`.
    pub fn open_capsule(
        bytes: &[u8],
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
        turns: bool,
        policy: &SandboxPolicy,
    ) -> Result<crate::LoadedBundle, String> {
        let mut verified = Capsule::verify(bytes)?;
        let clamped = policy.enforce(&mut verified, limits)?;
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

    /// Compiles and signs the currently loaded document-backed scene into a
    /// Post-Quantum [`Capsule`].
    #[cfg(feature = "documents")]
    pub fn pack_capsule(
        &mut self,
        title: Option<&str>,
        parent_world_hash: Option<[u8; 32]>,
        include_sources: bool,
        proofs: Vec<CapsuleProof>,
        keypair: &PqKeyPair,
    ) -> Result<Capsule, String> {
        let default_title = title
            .map(str::to_owned)
            .or_else(|| {
                self.graph()
                    .map(|g| g.name.clone())
                    .filter(|n| !n.is_empty())
            })
            .unwrap_or_else(|| "untitled-world".to_owned());
        let parent = parent_world_hash.or(self.forked_from);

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
        Capsule::pack_and_sign(bundle, default_title, parent, sources, proofs, keypair)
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

#[cfg(all(test, feature = "documents"))]
mod tests {
    use super::*;
    use crate::Store;
    use crate::pq::{PqKeyPair, SuiteId};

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
            assert_eq!(verified.trust.proofs, vec![proof]);
            assert_eq!(verified.trust.capabilities, vec!["field.write".to_owned()]);
            assert_eq!(verified.trust.ir_hashes.len(), 1);

            // Tampering with 1 bit of the encoded capsule must fail PQ verification.
            let mut tampered = wire.clone();
            let mid = tampered.len() / 2;
            tampered[mid] ^= 0x01;
            assert!(
                Capsule::verify(&tampered).is_err(),
                "tampered capsule must be rejected for {}",
                suite.name()
            );

            // Open under zero-trust sandbox and evaluate a frame!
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

            // Fork the signed sources into an editable live overlay and verify it loads!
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

        // Build a bundle with a clipboard feed and verify the sandbox blocks it!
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

        // Opting in explicitly allows it.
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
            .pack_capsule(Some("Spoof Test"), None, false, Vec::new(), &kp)
            .expect("pack");
        // Attacker signs a capsule whose header claims NO capabilities even though
        // the embedded IR module requires `field.write`.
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
}
