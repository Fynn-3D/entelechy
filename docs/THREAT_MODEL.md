# Entelechy Threat Model & Trust Boundaries

**Answers:** what Entelechy statically proves, what `.entc` / `entelechy verify` guarantees, what sits inside the Trusted Computing Base (TCB), and what is explicitly out of scope.

---

## 1. Security Model at a Glance

Entelechy separates world execution into six strict layers:

`Host Core -> Capability ABI -> Entelechy IR -> Kernel Runtime -> Graph Runtime -> AI / Interface`

Untrusted worlds (`.entc` v3 World Capsules, `.entpkg` v2 Capability Packages, or remote scenes) execute **only** through validated Entelechy IR (`IR_VERSION = 1`) and explicitly granted Host Capabilities. A Kernel never executes arbitrary native code, never dereferences raw pointers, never allocates unbounded memory, and never mutates another Kernel's state outside declared Graph wires and `Mode::Scan` memories.

---

## 2. What Is Verified (And What `"clean": true` Means)

Both `op: "prove"` (Creation Protocol / MCP) and `entelechy verify` report an explicit `"clean"` boolean alongside any caveats (`"assumptions"` / `"trust_notes"`).

### A. Compile-Time IR Proofs (`prove_module` / `op: "prove"`)

`"clean": true` holds **if and only if**:

1. **Zero external range assumptions** (`"assumptions": []`): every bound was derived strictly from validated IR instructions and declared Field storage encodings (`unorm8`, `u8`, `u16`, `snorm8`, etc.). If the caller supplied external `ProofAssumptions` ranges, `"clean"` is `false` and every assumed range is listed verbatim.
2. **Division-by-zero freedom** (`no_div_zero` = `proved`): every integer and floating-point division/remainder site on every reachable path is proven free of zero divisors and `MIN / -1` signed overflow.
3. **Output finiteness** (`finite_output` = `proved`): every output scalar channel is proven free of `NaN` and `±Inf` (including `sqrt(<0)`, `log(<=0)`, `asin`/`acos` out of domain, and floating-point overflow).
4. **Algebraic laws & user invariants** (`reduce_laws`, `invariants`): every `Mode::Reduce` `merge` law (when present) and every requested conservation/inequality invariant is statically proved by interval/Octagon/E-Graph analysis.

### B. Safety Fact Check Elision (`derive_safety_facts`)

Before JIT, WebAssembly, or GPU lowering, `derive_safety_facts` runs in **strict wrapping mode** (`strict_wrapping = true`) with **zero external assumptions**. An instruction is added to `FunctionSafety` (`safe_div_rem`, `in_bounds_subscript`, `in_bounds_rows_at`, `no_overflow_int`) only if **every** reachable branch, loop fixpoint iteration, and call context proves it safe; any single unsafe or widened path permanently poisons that `ValueId`. Contracts supplied to `derive_safety_facts_with_contracts` are admitted only after passing `verify_fn_contracts` with zero violations.

### C. Zero-Trust Capsules, Packages & Attestations (`entelechy verify`)

* **`.entc` World Capsule**: `"clean": true` requires:
  1. Valid post-quantum cryptographic signature (`ML-DSA-65` / FIPS 204 or `SLH-DSA-128s/f` / FIPS 205) binding the canonical `world_hash`.
  2. Zero-trust `SandboxPolicy::zero_trust()` enforcement passes (no forbidden host capabilities, memory and work budgets within ceiling).
  3. **Independent proof re-verification**: every embedded IR module has an `ir-interval-certificate` whose cryptographic digest matches its semantic `IrHash` and whose claimed safety/bounds are mathematically entailed by a fresh local run of `prove_module`, with **zero** `unknown` or `disproved` verdicts.
  4. Every embedded dependency package carries a verified author public key.
* **`.entpkg` Capability Package**: `"clean": true` requires both content-hash integrity and a valid post-quantum author signature. Unsigned packages report `"verified": true, "clean": false` with an explicit trust note.
* **`.entattest` Execution Attestation**: `"clean": true` requires both signature verification and deterministic `--replay` re-execution confirming bit-identical output state hash.

### D. Self-Hosted Shell Cartridge Containment (`--shell` / `ShellBridge`)

A mounted Shell scene or signed `.entc` Shell cartridge (`= stage` / `to stage` / `to protocol`) executes in a separate sandboxed session over the target world:

1. **No ambient host or multiverse escape**: a Shell's `to protocol` output is rejected for privileged host operations (`open`, `organ`, `capsule` pack/unfold/keygen, and `universe` spawn/switch/merge/adopt/remove/stage); it may only inspect and edit the currently mounted target world through explicit, validated protocol operations.
2. **Scoped world mutations & per-world isolation**: `write { override: true, values }` is restricted to declared node outputs and stored per-world/per-universe so overrides never bleed across scene reloads or multiverse branches; in-memory `snapshot { slot }` / `restore { slot }` slots are bounded to the active session.
3. **Fail-safe atomic fallback**: any compilation, validation, or runtime fault inside a Shell cartridge isolates to the Shell and leaves the underlying target world and audio stream alive.

---

## 3. Trusted Computing Base (TCB)

The following components are **trusted**, not formally verified:

1. **Entelechy Rust Host, IR Validator, Prover, and Runtime**: `entelechy-abi`, `entelechy-ir` (including `validate`, `proof`, `egraph`, `binary`), `entelechy-rules`, `entelechy-kernel`, `entelechy-graph`, `entelechy-capsule`, and `entelechy-pq`.
2. **Code Generators & Hardware Drivers**:
   * Entelechy's first-party zero-dependency Native JIT & AOT emitter (`aarch64` NEON and `x86_64` AVX2/SSE4.1), the WebAssembly JIT emitter (`wasm32`), optional Cranelift (`--features cranelift`: `cranelift-codegen`, `cranelift-jit`), and the host CPU ISA (all verified empirically against the `cpu` reference interpreter via parity, matrix, native, adjoint, and fuzz suites).
   * `wgpu` / Naga / WebGPU / WebGL2 / Metal / Vulkan / DX12 shader compilers and GPU kernel drivers.
   * Rust standard library and `rustc` / LLVM toolchain.
3. **Post-Quantum Cryptography Primitives**: the `ML-DSA-65` and `SLH-DSA-128s/f` implementations and FIPS 180-4 SHA-256.
4. **Operating System & Hardware**: OS process isolation, filesystem atomic rename guarantees, and non-compromised CPU/GPU microarchitecture.

---

## 4. Cache & Serialization Hygiene

* **Content-Addressed Persistent IR Cache** (`ENTELECHY_IR_CACHE`): entries are keyed by SHA-256 over cache salt, crate version, `IR_VERSION`, `ABI_VERSION`, `LANGUAGE_VERSION`, canonical `KernelId`, kernel source, and declarations. Before any entry is committed to disk, the serialized bytes are decoded back through `entelechy_ir::binary::decode_module` and verified to reproduce the exact `semantic_hash()`, then written atomically via temporary file + rename. On read, any corrupt or version-mismatched file is discarded and falls back cleanly to fresh compilation.
* **Integrity-Verified GPU Pipeline Cache** (`ENTELECHY_PIPELINE_CACHE`): native disk pipeline caches are wrapped in an `ENTPCAC1` envelope (magic, payload length, and FIPS 180-4 SHA-256 digest over key + payload) and written atomically via temporary file + rename. On load, any truncated, tampered, or mismatched file is discarded before reaching `wgpu::Device::create_pipeline_cache`, falling back cleanly to fresh shader compilation.
* **Capsule & Package CAS**: downloaded `.entc` and `.entpkg` artifacts are verified cryptographically before entering the local cache shelf.

---

## 5. Explicitly Out of Scope

Entelechy's verification and zero-trust sandbox do **not** defend against:

* **Microarchitectural & timing side channels** (Spectre/Meltdown, cache-timing, power/EM leakage).
* **Compromised host OS, malicious GPU firmware/drivers, or untrusted local binaries**.
* **Semantic aesthetics or subjective intent**: proving `finite_output` and `no_div_zero` guarantees mathematical well-definedness, not that a shader looks pleasing or that a game rule is fun.
* **GPU floating-point non-determinism across vendors**: `cpu` and `jit` (scalar and 4-wide SIMD) enforce strict bit-for-bit parity; GPU backends permit hardware FMA/transcendental rounding differences as documented in [DECISIONS.md](DECISIONS.md).
* **Explicitly granted dangerous capabilities**: if a user overrides `SandboxPolicy::zero_trust()` with `--allow` flags (e.g. `clipboard.read` or host filesystem outputs), those capabilities are trusted to the user's explicit consent.
