# PQ-EWP: A Post-Quantum, Proof-Carrying, Zero-Trust Protocol for Content-Addressed Interactive Worlds

**Technical Paper (v2.0) — Anchored to Repository Commit `b41a826e`**  
**Author:** Fynn (`Fynn-3D`), Independent Researcher · Entelechy Project  
**DOI:** [10.5281/zenodo.25039166](https://doi.org/10.5281/zenodo.25039166) · **Repository:** `https://github.com/Fynn-3D/entelechy` · **License:** CC BY 4.0  
**Companion Paper:** *Entelechy: A Unified Typed-Field Dynamic Kernel Runtime for Differentiable, Verifiable, and Multiverse Interactive Systems* ([DOI: 10.5281/zenodo.25037803](https://doi.org/10.5281/zenodo.25037803))  
**Keywords:** Post-Quantum Cryptography, ML-DSA, SLH-DSA, Proof-Carrying Code, Capability Sandboxing, Content-Addressed Worlds, Deterministic Execution Attestation, HTTP 402

---

## Abstract

Distributing rich interactive software—games, physical simulations, neural worlds, and creative tools—across the open internet currently forces an undesirable trilemma: ship opaque native executables with ambient OS privileges, run bloated JavaScript/DOM web applications bound to mutable TLS hosts, or adopt Web3 stacks whose classical signatures (ECDSA/Ed25519) face quantum obsolescence and whose payment middleware centralizes trust.

We present **PQ-EWP (Post-Quantum Entelechy World Protocol)**, an open zero-trust protocol for signing, distributing, independently verifying, sandboxing, attesting, and live-forking interactive worlds compiled to **Entelechy IR**. PQ-EWP rests on two standalone, zero-external-dependency, `#![forbid(unsafe_code)]`, backend-free Rust crates: **`entelechy-pq`** (2,546 LOC), implementing **NIST FIPS 202** (`SHAKE128/256`), **NIST FIPS 204** (`ML-DSA-65`), and **NIST FIPS 205** (`SLH-DSA-SHA2-128s/128f`) verified bit-for-bit against official NIST ACVP Known-Answer Test vectors; and **`entelechy-capsule`** (4,436 LOC), implementing pure, zero-I/O verification of **`.entc` Post-Quantum World Capsules**, compile-time IR proof certification, and **`.entattest` Deterministic Execution Attestations**.

Every `.entc` capsule binds a compiled multi-backend world bundle, a canonical semantic `world_hash` (`ent://<64-hex>`), optional cryptographic fork lineage (`parent_world_hash`), compile-time IR interval/finiteness/reduction proof certificates, and optional signed sources under a crypto-agile post-quantum signature. Across desktop Player, CLI, Creation Protocol, and native C/WebAssembly/mobile FFI, opening any local, `ent://`, or `http(s)://` capsule verifies the PQ signature, validates every embedded IR module, **independently re-derives and checks** `world_hash`, per-Kernel `IrHash` digests, required capabilities, loop budgets, and every `ir-interval-certificate` proof—defeating both capability spoofing and author-forged safety claims—and enforces a default **Zero-Trust Sandbox** (512 MiB memory cap, $10^9$ work-unit cap, no filesystem or clipboard access). Signed forkable worlds unpack via `:fork` into an in-memory Copy-on-Write overlay for live remixing and re-sign via `:capsule` into child capsules automatically linked to their parent hash. Finally, `.entattest` binds deterministic `.replay` execution to fusion-invariant final state hashes verified **100% bit-for-bit** from Cranelift `jit` to reference `cpu` across Conway's Life (6 frames), 107-frame reverse-mode AD optimization ($10.6\times$ JIT speedup), and 63-frame unified neuro-symbolic training ($15.0\times$ JIT speedup), while keeping commerce strictly outside the runtime via a protocol-agnostic RFC 9110 HTTP 402 hook. Real proof-carrying capsules span **10.0 KB** (3 IR proofs, **3.3 ms** cold verify) to **85.5 KB** (20 IR proofs + full forkable source, **14.0 ms** cold verify) on Apple M4.

---

## 1. Introduction

For three decades, the World Wide Web demonstrated universal, zero-install access to hypertext documents. Yet when stretched to high-performance interactive worlds—3D simulations, differentiable neural environments, real-time audio/graphics instruments, and collaborative agent sandboxes—the classical stack exhibits four foundational defects:

1. **Host-Centric Rather Than Content-Addressed Trust.** URLs locate mutable servers authenticated by short-lived classical X.509/TLS certificates rather than immutable, self-verifying mathematical worlds. Once a domain expires or an operator swaps a CDN payload, provenance disappears.
2. **Quantum Vulnerability of Long-Lived Artifacts.** Interactive software artifacts, creative remix lineages, and reproducible scientific/simulation proofs are intended to remain verifiable for decades. Classical signatures (RSA-2048, ECDSA, Ed25519) fall in polynomial time to Shor's algorithm on a cryptographically relevant quantum computer (CRQC) [Shor 1994; NIST FIPS 204/205].
3. **Opaque Execution Without Verifiable Safety Proofs.** Shipping arbitrary JavaScript or native machine code forces browsers into multi-million-line JIT/DOM sandboxes while giving receivers no pre-execution mathematical proof of what resources, devices, loop budgets, or numeric safety invariants an untrusted world satisfies.
4. **Protocol Bloat and Payment-Rail Coupling.** Emerging agentic-web and Web3 standards frequently entangle execution runtimes with specific blockchains, custodian wallets, or centralized settlement facilitators, importing systemic governance and security failure modes into the core runtime.

### Design Principles

Built directly over Entelechy's typed-field SSA IR (Companion Paper 1), **PQ-EWP** replaces trusted servers and opaque binaries with **post-quantum signed, proof-carrying, capability-bounded World Capsules (`.entc`)**:

- **Zero External Cryptographic Supply Chain.** All post-quantum primitives (`SHAKE`, `ML-DSA-65`, `SLH-DSA-SHA2-128s/f`) are implemented in pure, safe Rust (`#![forbid(unsafe_code)]`, 0 third-party crates), compiling identically across desktop, mobile, WASI, and `wasm32-unknown-unknown`.
- **Triple Cryptographic + Structural + Mathematical Verification.** Post-quantum signatures authenticate *who* signed the world; Entelechy IR validation and manifest re-derivation prove *what capabilities and budgets* it requires; and independent IR interval/E-Graph proof re-derivation proves *numeric and algebraic safety claims* without trusting the author's prover.
- **Zero-Overhead Deterministic Execution Proofs.** Because Entelechy's Cranelift JIT and CPU reference interpreter share bit-identical semantics, `.entattest` proofs verify execution outcomes bit-for-bit across architectures with $1\times$ prover overhead.
- **Commerce as an External Hook, Never a Runtime Dependency.** PQ-EWP parses standard RFC 9110 HTTP `402 Payment Required` challenges without embedding a single wallet, key, token, or facilitator SDK.

---

## 2. Threat Model, Security Goals, and System Overview

### 2.1 Adversary Model

We consider an active adversary $\mathcal{A}$ controlling untrusted networks, mirrors, repositories, and arbitrary creator keys:

- **T1 — Post-Quantum / Long-Horizon Forger:** $\mathcal{A}$ gains access to a CRQC capable of breaking classical discrete-log and factoring schemes (ECDSA, Ed25519, RSA) to forge world authorship or retroactively rewrite historical execution attestations.
- **T2 — Malicious World Author:** $\mathcal{A}$ signs and distributes a valid `.entc` capsule attempting to escape the sandbox, read user files or system clipboard contents, exhaust RAM/VRAM, or lock up the host GPU with unbounded loops.
- **T3 — Header / Capability / Proof Spoofer:** $\mathcal{A}$ generates a legitimate PQ keypair, embeds Kernels that demand restricted capabilities or contain division-by-zero risks, rewrites the capsule header to claim benign capabilities (`capabilities = []`, `max_budget = 1`) or falsified `ir-interval-certificate` safety summaries, and signs the forged header with $\mathcal{A}$'s own valid PQ private key.
- **T4 — Tampering Mirror or Dishonest Execution Prover:** $\mathcal{A}$ modifies capsule bytes in transit, poisons a local cache, swaps compiled IR while keeping benign sources, or emits a fraudulent `.entattest` claiming a replay reached a desired final state without executing the declared Kernel laws.
- **T5 — Compromised Payment Facilitator / Supply-Chain Dependency:** As demonstrated by 2026 security audits of centralized HTTP 402 payment facilitators (e.g., *Free Shopping*, *Asset Theft*, and *Gas Abuse* vectors in x402 v1), embedding settlement middleware or third-party crypto SDKs inside a world browser exposes all receivers to upstream compromise.

*Out of Scope:* Compromised host OS kernels, malicious GPU hardware drivers, and physical/microarchitectural side-channel extraction on a compromised signing machine (discussed in §10).

### 2.2 Security Properties

PQ-EWP enforces six explicit properties:

1. **P1 (Post-Quantum EUF-CMA Authenticity):** Forging a valid `.entc` or `.entattest` signature under an honest author's key reduces directly to breaking NIST FIPS 204 (`ML-DSA-65`) or NIST FIPS 205 (`SLH-DSA-SHA2-128s/f`).
2. **P2 (Semantic Content Integrity & Lineage):** `ent://<world_hash>` cryptographically binds alpha-canonical IR semantics, Graph topology, parameters, static Field inputs, device bindings, font atlases, and save declarations; `parent_world_hash` anchors immutable remix DAG lineage.
3. **P3 (Anti-Spoofing Capability, Budget & Proof Non-Forgeability):** Even a valid PQ signature from a malicious author cannot conceal any Kernel capability, Host device binding, save slot, loop budget, or falsified `ir-interval-certificate` proof.
4. **P4 (Zero-Trust Resource & Device Isolation):** Untrusted capsules execute under clamped Host memory (`512 MiB`) and bounded Kernel loop work (`10^9`), with filesystem and clipboard devices refused and detached across desktop, WebAssembly, and native C/mobile hosts.
5. **P5 (Fusion-Invariant Bit-Exact Attestation):** Any honest verifier re-executing a `.replay` on `cpu` or `jit` derives the identical canonical `end_state_hash`, rejecting any drift in replay script, Kernel law, or final state.
6. **P6 (Zero-Coupling Commerce Boundary):** The runtime contains zero wallets, zero payment keys, zero blockchain state, and zero payment SDK dependencies.

### 2.3 End-to-End Trust and Remix Lifecycle

```text
  Author Machine (creator.pqkey)
       │  compile Bundle v3 + auto-derive IR Proofs + clean Sources
       ▼  sign(signing_digest, "entelechy.capsule.v1")
  ┌─────────────────────────────────────────────────────────────────────┐
  │  .entc Post-Quantum World Capsule  (ent://<world_hash>)             │
  │  [PQ PubKey | WorldHash | Parent | IrHashes | Caps | Proofs | IR]   │
  └──────────────────────────────┬──────────────────────────────────────┘
                                 │  Local File / ent:// CAS / http(s)://
                                 │  (optional HTTP 402 → ENTELECHY_402_HELPER)
                                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Pure Zero-I/O Verifier (entelechy-pq + entelechy-capsule)          │
  │  1. Bounds-checked decode & path sanitization (clean_source_path)   │
  │  2. NIST FIPS 204/205 PQ signature verification                     │
  │  3. Bundle decode + entelechy_ir::validate on every IR module       │
  │  4. Re-derive & assert world_hash, ir_hashes, capabilities, budget  │
  │  5. Independently re-derive & assert every ir-interval-certificate  │
  │  6. Enforce SandboxPolicy::zero_trust() (512 MiB, 10^9 work, no IO) │
  └──────────────┬───────────────────────────────────────┬──────────────┘
                 │                                       │
                 ▼                                       ▼
    Desktop Player / Protocol                 C ABI / Web WASM / iOS / Android
    (Title Badge + :trust)                    (entelechy_open_capsule + trust_json)
                 │
                 │  :fork [name]  →  In-memory Kept overlay (forked_from = parent)
                 │  Live human/AI edits + F4 Atom Pen + Multiverse
                 │  :capsule child.entc key.pqkey [title]
                 ▼
    Child .entc Capsule  (parent_world_hash = parent.world_hash, fresh IR proofs)
```

---

## 3. Zero-Dependency Post-Quantum Cryptography (`entelechy-pq`)

### 3.1 Crypto-Agile Dual-Assumption Genesis Suites

Every public key (`entpk1:<suite>:<hex>`), keyfile (`.pqkey`), capsule (`.entc`), and attestation (`.entattest`) carries an explicit wire `SuiteId` (`crates/interface/pq/src/lib.rs`):

| `SuiteId` | Wire Byte | Standard | Mathematical Basis | Public Key | Secret Key | Signature | Role in PQ-EWP |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| `MlDsa65` | `1` | **NIST FIPS 204** [Ducas et al. 2018] | Module-LWE / Module-SIS (NIST Cat. 3) | 1,952 B | 4,032 B | 3,309 B | Default fast capsules & attestations |
| `SlhDsaSha2_128s` | `2` | **NIST FIPS 205** [Bernstein et al. 2019] | Pure SHA-256 hash security (NIST Cat. 1) | 32 B | 64 B | 7,856 B | Compact-key archival / root world authority |
| `SlhDsaSha2_128f` | `3` | **NIST FIPS 205** [Bernstein et al. 2019] | Pure SHA-256 hash security (NIST Cat. 1) | 32 B | 64 B | 17,088 B | Fast lattice-free pure-hash signing |

Pairing Module-Lattice (`ML-DSA-65`) with stateless pure-hash (`SLH-DSA-SHA2`) provides **cryptographic assumption diversity**: even if structured lattices were weakened by an unforeseen cryptanalytic advance, root worlds and identities signed under `SLH-DSA-SHA2` remain secure under SHA-256 preimage/second-preimage resistance alone.

### 3.2 Pure Safe Implementation and NIST ACVP Verification

`crates/interface/pq` comprises **2,546 source lines** across four modules (`lib.rs`, `keccak.rs`, `ml_dsa.rs`, `slh_dsa.rs`), depending solely on `entelechy-ir` (for zero-dependency FIPS 180-4 SHA-256). It enforces `#![forbid(unsafe_code)]`, pulls zero third-party crates (enforced in `layers.rs`), and compiles cleanly on native desktop, mobile, `wasm32-wasip1`, and `wasm32-unknown-unknown`.

Automated unit tests verify every algorithm bit-for-bit against official **NIST ACVP** Known-Answer Test vectors:
- **NIST FIPS 202 (`keccak.rs`):** `SHAKE128` and `SHAKE256` against official empty and `"abc"` digest vectors.
- **NIST FIPS 204 (`ml_dsa.rs`):** `ML-DSA-65` against official ACVP `ML-DSA-keyGen-FIPS204` (`pk_sha256` and `sk_sha256` exact match) and `ML-DSA-sigGen-FIPS204-tr1` external deterministic signature vector (`sig_sha256 = 4056c69b...90ad`).
- **NIST FIPS 205 (`slh_dsa.rs`):** Both `SLH-DSA-SHA2-128s` and `SLH-DSA-SHA2-128f` against official ACVP `SLH-DSA-keyGen-FIPS205` (`tcId: 1`, `tcId: 21`) and `SLH-DSA-sigGen-FIPS205` deterministic signature vectors (matching exact 7,856 B and 17,088 B signature SHA-256 digests).

### 3.3 Strict Domain Separation Hierarchy

To prevent cross-protocol signature or hash replay between public-key fingerprints, IR modules, world addresses, capsules, proof digests, runtime state snapshots, and execution attestations, every cryptographic hash and FIPS 204/205 context parameter uses a unique, versioned, NUL-delimited domain separator:

| Cryptographic Object | Domain Separator / Context String | Primitive | Source Module |
| --- | --- | --- | --- |
| Public Key Fingerprint | `"entelechy.pq.pk.v1\0"` | SHA-256 (prefix 8 B $\to$ `pq:<16-hex>`) | `pq/src/lib.rs` |
| Alpha-Canonical IR Hash | `"entelechy.ir.semantic.v1\0"` | SHA-256 | `ir/src/hash.rs` |
| Semantic `world_hash` | `"entelechy.world.v1\0"` | SHA-256 | `capsule/src/hash.rs` |
| IR Proof Certificate Digest | `"entelechy.proof.v1\0"` | SHA-256 | `capsule/src/proof.rs` |
| Capsule Signing Pre-Hash | `"entelechy.capsule.sign.v1\0"` | SHA-256 | `capsule/src/codec.rs` |
| Capsule PQ Signature Context | `"entelechy.capsule.v1"` | FIPS 204/205 `ctx` | `capsule/src/codec.rs` |
| Fusion-Invariant State Hash | `"entelechy.state.v1\0"` | SHA-256 | `session/src/capsule/attest.rs` |
| Attestation Signing Pre-Hash | `"entelechy.attest.sign.v1\0"` | SHA-256 | `capsule/src/attest.rs` |
| Attestation PQ Signature Context | `"entelechy.attest.v1"` | FIPS 204/205 `ctx` | `capsule/src/attest.rs` |

---

## 4. Proof-Carrying World Capsules (`.entc`) and Pure Verification

### 4.1 Wire Format and Canonical Semantic World Hash

A `.entc` capsule (`crates/interface/capsule/src/codec.rs`) uses a strictly bounds-checked, little-endian binary envelope capped at `MAX_CAPSULE_BYTES = 128 MiB` with zero trailing bytes permitted:

```text
Capsule :=
  magic[16]               ("ENTCAPSULE\0\0\0\0\0\0")
  version: u32            (= 1)
  suite_id: u8            (1 = ML-DSA-65, 2 = SLH-DSA-128s, 3 = SLH-DSA-128f)
  author_pubkey: Bytes    (exact length checked against suite.pk_bytes())
  title: String           (UTF-8)
  world_hash: [u8; 32]    (canonical semantic world identity)
  parent_world_hash: Opt<[u8; 32]>  (cryptographic fork lineage)
  ir_hashes: Vec<(KernelId, IrHash)>  (canonical "name@version" string order)
  capabilities: Vec<String>
  max_budget: u32
  proofs: Vec<CapsuleProof>         (kernel_id, kind, summary, 32-byte digest)
  sources: Vec<(RelPath, String)>   (path-sanitized, root .esn first; empty if non-forkable)
  bundle_bytes: Bytes               (compiled Bundle v3: IR + Graph + Fields + compact fonts)
  signature: Bytes                  (PQ signature over signing_digest under "entelechy.capsule.v1")
```

`compute_world_hash` (`crates/interface/capsule/src/hash.rs`) commits to the canonical mathematical semantics of the world independently of source formatting or node declaration order: sorted `(KernelId, IrHash)` pairs, sorted Graph topology/parameters/inputs/bindings/presentation outputs, active parameter overrides, static external Field inputs (schema, pixel flag, domain, exact words or hardware BC blocks), sorted device bindings, compact font atlases, and save slot declarations.

### 4.2 Automatic Compile-Time IR Proof Certification

By default, every `.entc` capsule packed via `Session::pack_capsule` (CLI `entelechy capsule` or Player `:capsule`) runs `certify_bundle_proofs` (`crates/interface/capsule/src/proof.rs`) over every validated IR module:
- Executes `entelechy_ir::proof::prove_module` (path-sensitive interval abstract interpretation, division/modulo zero checking, output finiteness soundness, and E-Graph commutativity/associativity proofs for `Mode::Reduce` Kernels).
- Formats a canonical deterministic summary (e.g., `div_zero=proved(18 sites); finite=proved; bounds=result:[0,60]` or `reduce=comm:proved,assoc:proved`) and binds it to `(kernel_id, semantic_hash, "ir-interval-certificate", summary)` under `"entelechy.proof.v1\0"`.
- Signs all resulting `CapsuleProof` entries into the capsule envelope (opt-out via `--no-proofs`).

### 4.3 Formal Security Theorems

**Theorem 1 (Post-Quantum Authenticity, Anti-Spoofing, and Proof-Carrying Non-Forgeability).** *Let `Capsule::verify(bytes)` return `Ok(VerifiedCapsule { trust, bundle, sources })` on arbitrary adversarial input `bytes`. Under EUF-CMA security of `trust.suite` (NIST FIPS 204 or 205) and collision resistance of SHA-256:*
1. *(Authorship & Integrity)* Every field of `trust`, `sources`, and `bundle_bytes` was signed by the holder of `trust.author_pubkey`'s secret key under context `"entelechy.capsule.v1"`.
2. *(Path Safety)* Every path in `sources` is a unique, normalized relative path containing no leading `/`, drive prefix `:`, `..`, dot-hidden segment, or control characters (`clean_source_path`).
3. *(IR Soundness)* Every module $M \in \text{bundle.modules}$ passes full SSA, type, capability, and work-budget validation (`entelechy_ir::validate`).
4. *(Header Completeness)* `trust.world_hash`, `trust.ir_hashes`, `trust.capabilities`, and `trust.max_budget` equal the exact values freshly recomputed from `bundle` by `compute_bundle_manifest(&bundle)`.
5. *(Proof-Carrying Non-Forgeability)* Every proof in `trust.proofs` references a module present in `bundle`, and every `ir-interval-certificate` proof matches the exact summary and SHA-256 digest independently re-derived from the decoded IR module via `verify_bundle_proofs`. Even a malicious adversary signing with their own valid PQ private key cannot forge a false division-by-zero, finiteness, or reduction-law safety claim.

*Proof Sketch.* Step 1 (`Capsule::decode`) checks total byte limits, strict length bounds, non-trailing EOF, and `clean_source_path` normalization, establishing (2). Step 2 computes `signing_digest` committing to all header fields, `proofs`, `sources`, and `SHA-256(bundle_bytes)` under `"entelechy.capsule.sign.v1\0"` and runs `author_pubkey.verify(digest, "entelechy.capsule.v1", signature)`; forging any byte without the secret key yields either a SHA-256 collision or an EUF-CMA forgery against FIPS 204/205, establishing (1). Step 3 decodes `bundle_bytes` and calls `compute_bundle_manifest(&bundle)`, validating every module (establishing (3)) and recomputing the complete capability union across Kernel ABI manifests, device bindings, and save slots, plus `max_budget`, sorted `ir_hashes`, and `world_hash`. Step 4 asserts exact equality of all four fields against the signed header, establishing (4). Step 5 executes `verify_bundle_proofs(&bundle, &capsule.proofs)`, rejecting unknown Kernel IDs and independently re-running `certify_module_proof` on every `ir-interval-certificate` entry, asserting exact equality of both `summary` and `digest`, establishing (5). $\square$

**Theorem 2 (Cross-Context Domain Separation and Fork Lineage Integrity).** *(a) No valid `.entattest` signature can be replayed as a `.entc` capsule signature (or vice versa), even when signed by the same PQ keypair. (b) Any chain of forked capsules $C_0 \leftarrow C_1 \leftarrow \dots \leftarrow C_k$ where $C_i.\texttt{parent\_world\_hash} = C_{i-1}.\texttt{world\_hash}$ forms an immutable, post-quantum authenticated Merkle lineage DAG.*

*Proof Sketch.* (a) Both FIPS 204 (`ML-DSA-65`) and FIPS 205 (`SLH-DSA`) bind the distinct context strings `"entelechy.capsule.v1"` vs `"entelechy.attest.v1"` inside the standardized `M' = 0x00 || len(ctx) || ctx || msg` prefix before hashing, and the signed messages themselves use disjoint SHA-256 domain prefixes (`"entelechy.capsule.sign.v1\0"` vs `"entelechy.attest.sign.v1\0"`). (b) Each $C_i$ signs `parent_world_hash` inside its PQ `signing_digest`, and $C_{i-1}.\texttt{world\_hash}$ commits collision-resistantly to the complete semantics of $C_{i-1}$; altering any ancestor invalidates either the hash link or a descendant's PQ signature. $\square$

### 4.4 Pure Backend-Free, Zero-I/O Verification Crate

`crates/interface/capsule` (**4,436 LOC**) has **zero external dependencies**, **`#![forbid(unsafe_code)]`**, **zero backend dependencies**, and **zero OS I/O**. Workspace guard `layers::pq_and_capsule_reach_no_backend_and_capsule_does_no_io` mechanically asserts on every commit that neither `entelechy-pq` nor `entelechy-capsule` transitively touches `crates/backends/*` and that `crates/interface/capsule/src` contains zero references to `std::fs`, `std::net`, `std::process`, or `TcpStream` outside tests. Edge verifiers, offline auditors, and WebAssembly sandboxes can therefore verify `.entc` capsules purely from byte slices without linking graphics or compiler stacks.

---

## 5. Zero-Trust World Browser, Closed `:fork → :capsule` Lineage, and Universal FFI

### 5.1 Desktop Zero-Trust World Browser (`entelechy-player`)

Opening any `.entc` file, `ent://<world_hash>`, or `http(s)://` URL in `entelechy-player`—via CLI, drag-and-drop, `Cmd+O`, `:open`, or Creation Protocol `open`—runs a zero-trust pipeline on an isolated background loader thread (`crates/interface/player/src/main.rs`):

1. **Fetch & Verify:** Resolve bytes via `fetch_capsule`, run `Capsule::verify(&bytes)`, and atomically cache verified bytes into local CAS (`ent://<world_hash>`) via `Disk` Store.
2. **Enforce `SandboxPolicy::zero_trust()` (`crates/interface/capsule/src/policy.rs`):**
   - Refuse any capsule whose verified capability set intersects `{file.read, file.write, file.delete, clipboard.read, clipboard.write}`, naming the exact blocked capability.
   - Strip `bundle.saves` and clipboard bindings as defense-in-depth.
   - Clamp Host limits to `max_words = 512 MiB` and `max_work = 10^9` loop iterations per Kernel run, constructing an isolated Host via `Warm::runtime_with_limits` that shares only the window's warm GPU `Display` and immutable `IrHash` pipeline cache.
   - Omit `SystemClipboard` wiring whenever `trust.sandboxed` is true.
3. **Visible Provenance & Live Inspection:** Window titles display the PQ Trust Badge `[pq:<16-hex> · ml-dsa-65 · zero-trust]`. `:trust` inspects the full NIST suite, author fingerprint, `ent://` URI, parent hash, sandbox caps, `IrHash` list, and independently verified proof certificates; Creation Protocol `status` and `open` expose identical JSON under `capsule`.
4. **Closed Live Remix & Re-Sign Loop (`:fork` $\to$ `:capsule`):** Running `:fork [name]` calls `materialize_fork_overlay`, unpacking signed sources into an in-memory `Kept` overlay (zero disk writes), recording `session.set_forked_from(Some(trust.world_hash))`, and hot-switching into a live editable Multiverse session with `F4` Atom Pen and AI co-creation. Once edited, running `:capsule child.entc creator.pqkey [title]` compiles the remix, auto-derives fresh IR proof certificates, inherits `forked_from` as `parent_world_hash`, signs under the creator's PQ key, self-verifies via `Capsule::verify`, writes atomically via `Disk` Store, and populates local `ent://` CAS—closing the full post-quantum World Lineage DAG inside the window.

### 5.2 Universal Host Reach via C ABI and WebAssembly FFI (`entelechy-ffi`)

To deliver identical zero-trust `.entc` verification in web browsers (`wasm32-unknown-unknown`), iOS, Android, and C/C++ hosts without duplicating cryptography, `crates/interface/ffi` (`include/entelechy.h`) exports:
- `entelechy_open_capsule(data, len, backend)` and `entelechy_open_capsule_owned(data, len, backend)`: execute full `Capsule::verify` + `SandboxPolicy::zero_trust()`, refusing unsigned bundles and freeing owned WASM buffers immediately after verification to minimize peak linear memory;
- `entelechy_capsule_trust_json(session)`: returns an immutable NUL-terminated JSON provenance object (suite, standard, author fingerprint, `world_hash`, `uri`, `parent_world_hash`, capabilities, budget, proof certificates, sandbox status) with zero `serde_json` dependency;
- **Transparent `.entc` upgrade:** `entelechy_open_bundle`, `entelechy_open_bundle_owned`, and `entelechy_bundle_wasm` automatically detect `CAPSULE_MAGIC` and enforce full PQ + IR proof + zero-trust verification before compiling or executing a single WebAssembly Kernel module.

---

## 6. Bit-Exact Deterministic Execution Attestations (`.entattest`)

Static world verification authenticates *laws*; open simulations, tournaments, scientific benchmarks, and autonomous agent evaluations also require verifying *dynamic execution outcomes*. PQ-EWP introduces **`.entattest`** (`crates/interface/capsule/src/attest.rs` + `crates/interface/session/src/capsule/attest.rs`):

```text
entelechy-attestation v1
suite: ml-dsa-65
world-hash: a5f940b15c948bd702a5956362721dfdff4af85559030137ddc7a4b0de35e468
replay-hash: 2a3729b65d7cd3b85a4f612c2bb2a65fd1892ee59c2025ca760bc828f163fc8d
frames: 107
backend: jit
end-state-hash: bd98ac06ad9355ac86a9caa1bc0b100eee935dcf4d5de4fd0fa804388bbd8b9f
ir: ad_syn.seed_2086cbac66294ff0@1 18732b4e...
...
author: entpk1:ml-dsa-65:...
signature: ...
```

### Fusion-Invariant Canonical State Hashing

Compiler optimizations such as pointwise IR fusion alter which *intermediate* nodes materialize in memory. `compute_session_state_hash` makes attestations invariant to backend fusion and cache layout by hashing **only**:
1. Every committed `<~` temporal state Field (`Held::State`, sorted by `(node, port)`), which fusion never eliminates; and
2. Every declared Graph output materialized on the final frame (`report.outputs`, sorted by name),

hashing each Field's schema scalars, pixel flag, domain, and exact storage words under `"entelechy.state.v1\0"`.

**Theorem 3 (Attestation Soundness and Optimization Invariance).** *Let `verify_replay_attestation(attest, replay, backend_v)` succeed on `backend_v` $\in \{\texttt{cpu}, \texttt{jit}\}$. Then (1) `attest` carries a valid PQ signature under `attest.author_pubkey` and `"entelechy.attest.v1"`; (2) `SHA-256(replay) == attest.replay_hash`; and (3) executing `replay` against a world with identical `world_hash` and `ir_hashes` on `backend_v` produces bit-for-bit identical committed `<~` states and declared outputs at frame `attest.frames`, independently of pointwise IR fusion or intermediate cache eviction.*

*Proof Sketch.* `verify_replay_attestation_in` checks the PQ signature, exact SHA-256 replay text hash, frame count, canonical `world_hash`, canonical `"name@version"`-sorted `ir_hashes`, and canonical `end_state_hash` computed solely over `Held::State` and declared `report.outputs`. By Theorem 4 of Companion Paper 1 (CPU–JIT bit-exactness) and the preservation of committed states and declared outputs under pointwise IR fusion, honest `cpu` and `jit` verifiers derive identical hashes while any 1-bit change in replay inputs, Kernel law, or final state breaks hash equality with overwhelming probability. $\square$

---

## 7. Content-Addressed Transport and Decoupled HTTP 402 Analysis

### 7.1 Local CAS and Anti-Poisoning Transport

`WorldUri` (`crates/interface/capsule/src/uri.rs`) parses `ent://<64-hex>`, `http(s)://`, and local `.entc` paths. Local CAS entries live at `~/.cache/entelechy/worlds/<world_hash>.entc` (`ENTELECHY_WORLD_CACHE`). Every cache write routes strictly through `entelechy_documents::store::Disk` (atomic symlink-safe rename, enforced by `owners.rs`), and every `cache_get` re-runs `Capsule::verify` and asserts `verified.trust.world_hash == requested_hash`, neutralizing local cache poisoning. Plain `http://` uses a zero-dependency `TcpStream` HTTP/1.1 client; `https://` invokes the host's `curl` via explicit argument arrays (zero shell interpolation, bounded at `MAX_CAPSULE_BYTES`).

### 7.2 Why PQ-EWP Keeps Commerce Strictly Outside the Runtime

Industry protocols such as **x402** (launched May 2025, backed by edge infrastructure providers, and transitioned to the Linux Foundation in 2026) revived RFC 9110 HTTP `402 Payment Required` [Fielding et al. 2022] for machine-to-machine micropayments. However, 2026 empirical audits surfaced two decisive architectural lessons:
1. Early x402 deployments centralized settlement through shared third-party facilitators, creating systemic single-point-of-failure exploits (*Free Shopping*, *Asset Theft*, *Gas Abuse*) across merchants; and
2. Payment rails churn far faster than core computational runtimes (classical stablecoins today, compliance-layered v2 or post-quantum payment channels tomorrow).

PQ-EWP therefore enforces a clean boundary: **zero wallets, zero payment keys, zero tokens, and zero payment SDKs live inside Entelechy.** Instead, `entelechy-capsule::uri` provides a pure 25-line RFC 9110 HTTP 402 parser (`parse_http_402`, inspecting `PAYMENT-REQUIRED`, `X-PAYMENT-REQUIRED`, or `WWW-Authenticate`), and `entelechy-session::capsule::transport` optionally invokes a user-configured external process (`ENTELECHY_402_HELPER`). When unset, a 402 endpoint cleanly reports its challenge; when set, the external helper handles any rail (x402 v2, Lightning L402, fiat bearer tokens, or future PQ rails) completely outside the runtime's trust boundary and returns a single `PAYMENT-SIGNATURE` header for retry.

---

## 8. Empirical Evaluation

All measurements were collected on an **Apple M4** (macOS 26.2, `rustc 1.93`, `--release` binaries built from commit `b41a826e`).

### 8.1 Standalone Crate Footprint and Compile Speed

| Crate | Source LOC | External Deps | Backends | I/O | Debug Build | Release Test Suite | `wasm32` Check |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `entelechy-pq` | 2,546 | **0** | **0** | OS RNG only | 0.42 s | 0.46 s (5 ACVP KATs) | 0.26 s |
| `entelechy-capsule` | 4,436 | **0** | **0** | **None** | 2.65 s | 0.00 s (5 unit tests) | 0.34 s |

### 8.2 Real Proof-Carrying World Capsule Sizes and End-to-End Latencies

We packed and verified five real Entelechy worlds—from a 1-Kernel procedural logo to a 20-Kernel unified neuro-symbolic scene—with **automatic IR proof certification and independent receiver-side proof re-derivation enabled by default**, measuring exact wire sizes across all three NIST PQ suites and median cold-process CLI wall-clock latency (5 runs, including OS process spawn, decoding, IR validation, independent proof re-derivation, and PQ cryptography):

| World Scene | IR Modules & Proofs | Sources | `ML-DSA-65` (forkable) | `ML-DSA-65` (`--no-source`) | `SLH-DSA-128s` | `SLH-DSA-128f` | Cold CLI Pack (ms) | Cold CLI Verify (ms) | Verified Capabilities | Zero-Trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `examples/life` | 3 (3 proofs) | 2 | **10,017 B** | 7,060 B | 12,644 B | 21,876 B | 5.7 | **3.3** | `field.read`, `field.write`, `input.read` | Pass |
| `examples/logo` | 1 (1 proof) | 4 | **28,723 B** | 9,895 B | 31,350 B | 40,582 B | 12.1 | **4.7** | `field.write` | Pass |
| `examples/voxel` | 7 (7 proofs) | 2 | **46,775 B** | 25,393 B | 49,402 B | 58,634 B | 27.4 | **6.4** | `field.read`, `field.write`, `input.read` | Pass |
| `examples/differentiable` | 16 (16 proofs) | 4 | **80,741 B** | 58,279 B | 83,368 B | 92,600 B | 44.3 | **14.7** | `field.read`, `field.write`, `input.read` | Pass |
| `examples/neuro-symbolic` | 20 (20 proofs) | 4 | **85,482 B** | 54,252 B | 88,109 B | 97,341 B | 42.9 | **14.0** | `field.read`, `field.write`, `input.read`, `time.read` | Pass |

A complete, playable, forkable, NIST FIPS 204 post-quantum signed interactive world (`examples/life`) carrying 3 independently re-verified IR safety proofs (statically proving all 19 division/modulo sites division-by-zero-free and every output finite) occupies **10.0 KB** and verifies cold in **3.3 ms** (**3.5 ms** under `SLH-DSA-128s`, **4.1 ms** under `SLH-DSA-128f`). Even the 20-Kernel neuro-symbolic world carrying 20 embedded IR proofs (including E-Graph commutativity and associativity proofs on `ns.field_loss@1`) plus full forkable source fits in **85.5 KB** and verifies end-to-end in **14.0 ms**.

### 8.3 Wire-Size and Proof-Reverification Cost Ablation

To isolate the exact overhead of proof-carrying certificates and forkable sources under `ML-DSA-65` (median of 7 cold CLI `verify` runs):

| World Scene | Base Capsule (`--no-source --no-proofs`) | `+ IR Proofs` (`--no-source`) | Proof Overhead (Size / Verify $\Delta$) | `+ Forkable Sources` (Default) | Source Overhead |
| --- | ---: | ---: | ---: | ---: | ---: |
| `examples/life` (3 Kernels) | 6,631 B (3.3 ms) | 7,060 B (3.9 ms) | **+429 B (+0.6 ms)** | 10,017 B (3.7 ms) | +2,957 B |
| `examples/differentiable` (16 Kernels) | 55,700 B (5.0 ms) | 58,279 B (20.6 ms) | **+2,579 B (+15.6 ms)** | 80,741 B (23.7 ms) | +22,462 B |
| `examples/neuro-symbolic` (20 Kernels) | 51,154 B (13.6 ms) | 54,252 B (20.0 ms) | **+3,098 B (+6.4 ms)** | 85,482 B (23.9 ms) | +31,230 B |

Embedding machine-checkable IR proof certificates adds just **0.4–3.1 KB** on the wire (~143–161 bytes per Kernel) and **0.6–15.6 ms** of independent receiver-side mathematical re-derivation (dominated by E-Graph commutativity/associativity saturation on `Mode::Reduce` loss Kernels).

### 8.4 Cross-Backend Bit-Exact Execution Attestation (`jit` $\to$ `cpu`)

We attested three real replays on Cranelift `jit` and independently re-executed every attestation on the reference `cpu` interpreter (`entelechy verify <file.entattest> --replay <file.replay> --backend cpu`):

| Replay Benchmark | Frames | IR Modules | `.entattest` Size | `jit` Attest (ms) | `cpu` Verify (ms) | JIT Speedup | Bit-Exact Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `examples/life/tests/blinker.replay` | 6 | 3 | 11,104 B | 5.8 | 7.7 | 1.3× | **PASS** (`562c7385...`) |
| `examples/differentiable/tests/differentiable.replay` | 107 | 16 | 12,372 B | 263.9 | 2,795.8 | **10.6×** | **PASS** (`bd98ac06...`) |
| `examples/neuro-symbolic/tests/neuro_symbolic.replay` | 63 | 20 | 12,731 B | 209.7 | 3,150.6 | **15.0×** | **PASS** (`ac3be4e1...`) |

All three benchmarks—including 107 frames of reverse-mode AD VJP + Adam optimization and 63 frames of unified neural-symbolic HashGrid training + 3DGS compositing—confirm **100% bit-exact agreement** across `world_hash`, `ir_hashes`, and `end_state_hash` between native Cranelift machine code and the reference interpreter. (Notably, initial v1.0 cross-backend benchmarking exposed a subtle ordering mismatch between structured `KernelId::Ord` in `compute_bundle_manifest` and `"name@version"` string ordering in `ExecutionAttestation::sign` on dotted synthesized AD helpers where ASCII `'.' < '@'`; unifying both to canonical `"name@version"` ordering resolved it cleanly and is locked by `dotted_kernel_names_attest_and_verify_identically`.)

### 8.5 Threat-to-Defense Verification Matrix

Every adversary vector in §2.1 is verified by automated workspace tests within the 14-stage `cargo xtask verify` suite:

| Threat | Property | Defense Mechanism | Automated Test Coverage | Verified Result |
| --- | --- | --- | --- | --- |
| **T1** (Quantum Forger) | **P1** | Pure-Rust NIST FIPS 204 (`ML-DSA-65`) & FIPS 205 (`SLH-DSA-128s/f`) | `entelechy-pq` (5 official NIST ACVP KATs) | **Pass** (bit-exact KAT match) |
| **T2** (Sandbox Escape / DoS) | **P4** | `SandboxPolicy::zero_trust()`, `Warm::runtime_with_limits`, `account` work cap | `zero_trust_sandbox_refuses_disallowed_clipboard_and_save_capabilities`, `pq_capsule_verifies_sandboxes_and_reports_trust_through_c_abi` | **Pass** (`clipboard.read` & `file.write` refused on Session & C/WASM FFI) |
| **T3** (Header / Proof Spoofer) | **P3** | `compute_bundle_manifest` + `verify_bundle_proofs` inside `Capsule::verify` | `capsule_verify_rejects_spoofed_capability_header`, `capsule_verify_rejects_forged_ir_proof_certificate` | **Pass** (rejected even under valid author PQ signature) |
| **T4** (Tamper / Dishonest Prover) | **P2, P5** | PQ sig + semantic `world_hash` + bit-exact `cpu`/`jit` `.entattest` re-run | `capsule_pack_verify_sandbox_and_fork_across_all_pq_suites`, `deterministic_replay_attestation_matches_across_cpu_and_jit_and_rejects_tamper` | **Pass** (1-bit tamper & law drift immediately rejected) |
| **T5** (Facilitator Compromise) | **P6** | Pure RFC 9110 parser + external `ENTELECHY_402_HELPER` + zero-dep `layers.rs` | `plain_http_fetch_handles_200_and_402_cleanly`, `pq_and_capsule_reach_no_backend_and_capsule_does_no_io` | **Pass** (0 payment deps, 0 IO in `capsule`) |

---

## 9. Related Work

| System | Quantum-Resistant Auth | Structural & Proof Check | Content-Addressed Semantics | Deterministic Execution Proof | Live Editable `:fork` & Lineage | Zero-Coupling Commerce |
| --- | --- | --- | --- | --- | --- | --- |
| **Web / TLS + JS** | Hybrid TLS in transition | Coarse Origin/Permission APIs | Host-bound URLs | No | View-source only (broken deps) | Browser APIs / extensions |
| **WebAssembly / WASI** [Haas et al. 2017] | External signing | WASI imports (no GPU/field IR) | Optional OCI hash | Floating-point NaN caveats | No source lineage | External |
| **PCC / TAL** [Necula 1997; Morrisett et al. 1999] | Classical / none | Formal memory/type safety proof | Binary hash | Safety only (not output state) | No | N/A |
| **IPFS / IPLD** [Benet 2014] | External | None (opaque bytes) | CID Merkle DAG | No | Static files only | External |
| **Sigstore** [Newman et al. 2022] | Classical ECDSA (PQ planned) | External SLSA metadata | Artifact digest | Build provenance only | No | N/A |
| **RISC Zero / ZK-VMs** | STARK hash-based (PQ) | None (general RISC-V) | ImageID | Succinct ZK proof ($10^3$–$10^5\times$ overhead) | No | Often chain-coupled |
| **x402 / L402** | Classical ECDSA/EdDSA | None (HTTP middleware) | URL | None | No | Tightly coupled to Facilitators/chains |
| **PQ-EWP (Ours)** | **Native NIST FIPS 204 & 205 (zero-dep)** | **IR validation + re-derived caps + re-derived IR proofs** | **Semantic `WorldHash` + `IrHash` + `parent`** | **Bit-exact CPU/JIT `.entattest` ($1\times$ overhead)** | **In-memory `Kept` `:fork` $\to$ `:capsule` DAG** | **RFC 9110 HTTP 402 hook (`ENTELECHY_402_HELPER`)** |

PQ-EWP directly synthesizes three historically separate research threads: **Proof-Carrying Code** [Necula 1997] (realized practically via fast interval + E-Graph IR proof re-derivation rather than heavy theorem provers), **Content-Addressed Merkle Systems** [Benet 2014] (upgraded from raw byte CIDs to alpha-canonical semantic `WorldHash` + live remix lineage), and **NIST Standardized Post-Quantum Signatures** [NIST FIPS 204/205] (implemented with zero external supply chain so verification runs natively everywhere from desktop GPUs to 32-bit browser WASM).

---

## 10. Limitations and Future Work

1. **Constant-Time Hardening and Formal Side-Channel Audit.** Our zero-dependency pure-Rust `ML-DSA-65` and `SLH-DSA` implementations are verified bit-for-bit against NIST ACVP functional KAT vectors and are memory-safe (`#![forbid(unsafe_code)]`), but have not yet undergone formal microarchitectural constant-time verification (`dudect` / timing-leak analysis) against local cache-timing attackers during secret-key signing. Verification (`verify`) operates exclusively on public data and is unaffected.
2. **Decentralized Discovery and Trust Web.** PQ-EWP v1 resolves `ent://<world_hash>` via local CAS and configurable HTTP gateways (`ENTELECHY_WORLD_GATEWAY`) and displays creator fingerprints (`pq:<16-hex>`). Adding decentralized content routing (DHT / peer mirrors) and human-readable key-to-identity endorsement registries (TOFU / Web-of-Trust / DNSSEC-PQ) remains future work.
3. **Succinct Zero-Knowledge Attestations.** `.entattest` relies on fast deterministic re-execution ($1\times$ prover overhead, $O(T)$ verifier time). For very long simulations or private-input worlds, lowering Entelechy's bounded deterministic SSA IR to a post-quantum hash-based STARK prover is a natural extension preserving the exact `.entattest` envelope.

---

## 11. Conclusion

PQ-EWP demonstrates that an open, post-quantum, proof-carrying, zero-trust interactive world protocol requires neither sprawling browser engines, centralized payment facilitators, nor opaque third-party cryptographic dependency trees. By pairing a 2.5K-line zero-dependency NIST FIPS 202/204/205 crate with a 4.4K-line pure, zero-I/O World Capsule and IR-proof verifier over Entelechy's capability-bounded IR, interactive worlds shrink to tens of kilobytes, independently verify cryptographic authorship and mathematical safety proofs in milliseconds across desktop, WebAssembly, and native C/mobile hosts, execute safely without ambient authority, attest deterministic outcomes bit-for-bit across backends, and fork-and-resign live into human–AI co-creation with unbroken cryptographic lineage.

---

## Appendix A: Artifact Reproducibility Guide

All benchmarks, security checks, and attestations in this paper reproduce directly from repository commit `b41a826e`:

```sh
# 1. Build release CLI and verify pure PQ / Capsule / FFI / layer tests
cargo build --release -p entelechy
cargo test -p entelechy-pq -p entelechy-capsule -p entelechy-ffi
cargo test -p entelechy-session --lib capsule
cargo test -p entelechy --test cli -- layers owners

# 2. Generate NIST FIPS 204 / 205 keypairs and pack proof-carrying `.entc` capsules (§8.2)
./target/release/entelechy keygen --suite ml-dsa-65 --out /tmp/creator.pqkey
./target/release/entelechy capsule examples/life/scene.esn --key /tmp/creator.pqkey --out /tmp/life.entc
./target/release/entelechy verify /tmp/life.entc
./target/release/entelechy capsule examples/neuro-symbolic/scene.esn --key /tmp/creator.pqkey --out /tmp/neuro.entc
./target/release/entelechy verify /tmp/neuro.entc

# 3. Cross-backend bit-exact execution attestation: jit -> cpu (§8.4)
./target/release/entelechy attest examples/differentiable/tests/differentiable.replay \
  --key /tmp/creator.pqkey --backend jit --out /tmp/diff.entattest
./target/release/entelechy verify /tmp/diff.entattest \
  --replay examples/differentiable/tests/differentiable.replay --backend cpu

./target/release/entelechy attest examples/neuro-symbolic/tests/neuro_symbolic.replay \
  --key /tmp/creator.pqkey --backend jit --out /tmp/neuro.entattest
./target/release/entelechy verify /tmp/neuro.entattest \
  --replay examples/neuro-symbolic/tests/neuro_symbolic.replay --backend cpu
```

---

## References

- Benet, J. (2014). *IPFS — Content Addressed, Versioned, P2P File System*. arXiv:1407.3561.
- Bernstein, D. J., Hülsing, A., Kölbl, S., Niederhagen, R., Rijneveld, J., & Schwabe, P. (2019). The SPHINCS+ signature framework. *ACM CCS '19*, 2129–2146.
- Cousot, P., & Cousot, R. (1977). Abstract interpretation: A unified lattice model for static analysis of programs by construction or approximation of fixpoints. *POPL '77*, 238–252.
- Ducas, L., Kiltz, E., Lepoint, T., Lyubashevsky, V., Schwabe, P., Seiler, G., & Stehlé, D. (2018). CRYSTALS-Dilithium: A lattice-based digital signature scheme. *IACR TCHES*, 2018(1), 238–268.
- Fielding, R., Nottingham, M., & Reschke, J. (2022). *HTTP Semantics*. IETF RFC 9110.
- Haas, A., Rossberg, A., Schuff, D. L., Titzer, B. L., Holman, M., Gohman, D., Wagner, L., Zakai, A., & Bastien, J. F. (2017). Bringing the web up to speed with WebAssembly. *PLDI '17*, 185–200.
- Morrisett, G., Walker, D., Crary, K., & Glew, N. (1999). From System F to typed assembly language. *ACM TOPLAS*, 21(3), 527–568.
- National Institute of Standards and Technology (NIST). (2015). *SHA-3 Standard: Permutation-Based Hash and Extendable-Output Functions* (FIPS PUB 202).
- National Institute of Standards and Technology (NIST). (2024a). *Module-Lattice-Based Digital Signature Standard (ML-DSA)* (FIPS PUB 204).
- National Institute of Standards and Technology (NIST). (2024b). *Stateless Hash-Based Digital Signature Standard (SLH-DSA)* (FIPS PUB 205).
- Necula, G. C. (1997). Proof-carrying code. *POPL '97*, 106–119.
- Newman, Z., Meyers, J. S., & Torres-Arias, S. (2022). Sigstore: Software signing for everybody. *ACM CCS '22*, 2353–2367.
- Shor, P. W. (1994). Algorithms for quantum computation: discrete logarithms and factoring. *FOCS '94*, 124–134.
- Willsey, M., Nandi, C., Wang, Y. R., Flatt, O., Tatlock, Z., & Panchekha, P. (2021). egg: Fast and extensible equality saturation. *POPL '21*, 23:1–23:29.

---

## Citation (BibTeX)

```bibtex
@misc{fynn2026pqewp,
  title     = {PQ-EWP: A Post-Quantum, Proof-Carrying, Zero-Trust Protocol for Content-Addressed Interactive Worlds},
  author    = {Fynn (Fynn-3D)},
  year      = {2026},
  version   = {v2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25039166},
  url       = {https://doi.org/10.5281/zenodo.25039166},
  note      = {Anchored to commit b41a826e (https://github.com/Fynn-3D/entelechy)}
}
```
