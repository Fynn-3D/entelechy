# Entelechy: A Unified Typed-Field Dynamic Kernel Runtime for Differentiable, Verifiable, and Multiverse Interactive Systems

**Technical Paper (v2.0) — Anchored to Repository Commit `b41a826e`**  
**Author:** Fynn (`Fynn-3D`), Independent Researcher · Entelechy Project  
**DOI:** [10.5281/zenodo.25037803](https://doi.org/10.5281/zenodo.25037803) · **Repository:** `https://github.com/Fynn-3D/entelechy` · **License:** CC BY 4.0  
**Keywords:** Interactive Systems, Typed Fields, Intermediate Representations, Hot Reload, Automatic Differentiation, Equality Saturation, Copy-on-Write Multiverse, AI-Native Creation Protocols

---

## Abstract

Interactive software systems—spanning real-time graphics, physical simulation, audio synthesis, neural rendering, and autonomous agent environments—remain fragmented across incompatible abstractions. Contemporary engines split computation across host scripts, GPU shaders, physics middleware, external neural frameworks, and opaque asset pipelines, sacrificing cross-backend determinism, live hot-swappability, formal verification, and safe AI co-creation.

We present **Entelechy**, an AI-native dynamic kernel runtime built around four orthogonal primitives: a minimal **Host Core** governing typed memory and execution budgets, pure **Kernels** ($Y = K(X, P, C)$) gated by an explicit four-capability **ABI**, declarative **Graphs** owning composition and explicit temporal state (`<~`), and a provider-agnostic **Creation Protocol** through which humans and AI agents evolve live worlds without restarting the runtime. Rather than introducing separate resource managers per media domain, Entelechy unifies images, audio buffers, triangle meshes, voxel volumes, neural parameters, 3D Gaussian Splats, and UI state under a single refcounted Copy-on-Write **Typed Field** abstraction (`Rows<T>`, `Grid<T>`, `Volume<T>`). All Kernels compile into a zero-dependency, six-mode structured SSA intermediate representation (**Entelechy IR**) executed across three conforming backends: a reference CPU interpreter, a bit-identical Cranelift/WebAssembly JIT, and a wgpu WGSL/GLSL GPU backend.

Because every domain lowers to one pure, capability-bounded, finite-domain IR, four traditionally disjoint mathematical capabilities emerge natively from the same core substrate without bolt-on frameworks: (1) IR-level reverse-mode automatic differentiation with 3-tier loop checkpointing and multi-step backpropagation through time (BPTT); (2) zero-dependency equality saturation (E-Graphs) and path-sensitive interval proof certificates; (3) Dulmage–Mendelsohn causal DAG decomposition for bidirectional constraint solving coupled to GPU adjoints; and (4) a content-addressed, zero-copy Copy-on-Write **Multiverse** DAG enabling 32+ parallel live world branches over a single shared GPU device. Across **25 Rust crates** (**247,171 source lines**, zero external dependencies in all 10 core/frontend/conformance crates and 4 pure interface crates), **1,283 automated tests**, and **135 cross-backend replay suites** on Apple M4, Entelechy achieves up to **$26.5\times$ bit-identical JIT acceleration** and **$374.7\times$ GPU acceleration** over the reference interpreter ($0.68\text{ ms/frame}$ at $320\times 180$ and $4.52\text{ ms/frame}$ at $1280\times 720$ on a 20-Kernel unified neuro-symbolic scene, and $0.44\text{ ms/frame}$ at $1280\times 720$ on 2D Navier–Stokes fluid simulation), while preserving zero-downtime atomic hot reload and machine-enforced layer boundaries.

---

## 1. Introduction

Interactive computing engines face a structural mismatch in the era of AI-assisted creation. Dominant engines (Unreal Engine, Unity, Godot, Bevy) assume human engineers author static native C++/C#/Rust modules ahead of time, write platform-specific shader dialects separately, and restart or re-link the process whenever core laws change. When a human or autonomous AI agent attempts to synthesize, inspect, formally verify, differentiate, or compare competing interactive worlds inside such architectures, it confronts five systemic barriers:

1. **Fragmented Resource and Execution Lifecycles.** Rendering textures, compute buffers, audio rings, physics bodies, scene hierarchies, and neural tensors reside in separate subsystems with ad-hoc host/device synchronization and incompatible memory ownership.
2. **Unsafe and Non-Atomic Live Mutation.** Editing or injecting native host code risks memory corruption, unbounded loops, hidden global state, or crashing a live session upon syntax or type failure.
3. **Absence of Cross-Backend Determinism.** Host scripts, compute shaders, and physics plugins diverge silently across CPU, GPU, desktop, and browser targets, defeating reproducible testing and exact execution proofs.
4. **Disconnected Mathematical Tooling.** Differentiable graphics/physics (Slang, Taichi, JAX), formal static verification (interval abstract interpretation, E-Graph rewriting), and constraint solvers operate as offline external pipelines rather than first-class live primitives over the running world.
5. **Single-Timeline Authoring.** Exploring competing physics laws, shader aesthetics, or agent policies requires duplicating projects or spawning separate processes that cannot share GPU pipelines or VRAM allocations.

### Architectural Thesis

Entelechy resolves these tensions by collapsing engine complexity into four strictly separated abstractions:

> **The Host defines the world. Kernels define pure laws inside it. Graphs define structure and explicit state. Humans and AI evolve worlds through typed contracts.**

Every interactive subsystem—triangle rasterization, ray tracing, rigid-body dynamics, vector font rendering, Instant-NGP spatial hash grids, tile-binned 3D Gaussian Splatting, audio synthesis, and UI layout—is authored in one typed Kernel language (`.ent`) and wired in one declarative Graph language (`.esn`). The Host contains **zero application or product logic**; it provides only bounded typed memory, explicit capabilities, opaque handles, and conforming backend execution.

### Contributions

This paper makes five technical contributions, all implemented and empirically verified in the open-source Entelechy runtime (commit `b41a826e`):

1. **Seven-Layer Runtime with Machine-Enforced Architectural Purity (§2).** A unidirectional dependency lattice (`Host Core → Capability ABI → Entelechy IR → Kernel Runtime → Graph Runtime → Interface / Creation Protocol`) whose zero-dependency core, `#![forbid(unsafe_code)]` safety perimeter, and single-owner write isolation are mechanically checked on every build.
2. **Unified Refcounted Copy-on-Write Typed Field Model (§3).** One typed, extent-indexed, optionally narrow-encoded or hardware block-compressed resource unifying graphics, audio, geometry, neural parameters, and UI without parallel resource managers.
3. **Formal Semantics, Six-Mode SSA IR, Alpha-Canonical Identity, and Atomic Hot Reload (§4).** An operational semantics and four system theorems governing bounded termination, atomic generation swapping with `<~` state migration, alpha-canonical `IrHash` pipeline deduplication, and bit-exact CPU/JIT conformance.
4. **Four Unified Mathematical Peaks via Structural Closure (§5).** Native reverse-mode AD + multi-step BPTT (§5.1), zero-dependency E-Graph saturation and interval proof certificates (§5.2), Dulmage–Mendelsohn causal DAG constraint synthesis (§5.3), and a zero-copy CoW Multiverse DAG (§5.4), unified by one shared set of five IR preconditions (§5.5).
5. **AI-Native Creation Protocol and Comprehensive Evaluation (§6–§7).** Provider-agnostic JSON-lines / WebSocket / native MCP co-creation featuring speculative multi-branch `trial`, pre-linked Creation Organs, and non-destructive `F4` Atom Pen attention, validated across 1,283 automated tests, 135 cross-backend replays, multi-resolution benchmarks, and 32-universe CoW stress tests.

---

## 2. Layered Architecture and Machine-Enforced Invariants

### 2.1 Seven-Layer Stack

Entelechy partitions its **25 Rust workspace crates** into four strictly ordered directories (`crates/core`, `crates/frontend`, `crates/backends`, `crates/interface`) implementing a seven-layer runtime:

```text
  Layer 7: AI / Interface       entelechy (CLI), player, protocol (JSON/WS/MCP), ffi (C ABI),
                                export, import, session, documents, formats, pq, capsule
  ─────────────────────────────────────────────────────────────────────────────────────────────
  Layer 6: Graph Runtime        entelechy-graph   (composition, <~ state, AD expand, constraints)
  Layer 5: Kernel Runtime       entelechy-kernel  (registry, atomic hot swap, IrHash cache)
  Layer 4: Frontend / Backends  language, compiler, scene  |  cpu, jit (Cranelift), gpu (wgpu)
  Layer 3: Entelechy IR         entelechy-ir      (SSA IR, validator, IrHash, VJP, E-Graph, proof)
  Layer 2: Capability ABI       entelechy-abi     (types, Scope, 4 capabilities, opaque Handles)
  Layer 1: Host Core            entelechy-host    (FieldData, CoW handles, budgets, narrow/BC)
```

### 2.2 Machine-Enforced Invariants

Architectural boundaries in long-lived engines routinely erode under deadline pressure. Entelechy enforces its architecture as executable tests (`crates/interface/entelechy/tests/cli/layers.rs` and `owners.rs`) executed on every verification pass:

- **Invariant I1 (Unidirectional Dependency Lattice).** Core crates depend only on core; frontend crates depend only on core and frontend; backend crates depend only on core and **never on one another** (`cpu`, `jit`, and `gpu` are mutually isolated). No transitive cycle may exist even across `dev-dependencies`.
- **Invariant I2 (Zero-Dependency Core & Plain Interfaces).** All 6 core crates, all 3 frontend crates, `entelechy-cpu`, `entelechy-conformance`, and 4 pure interface crates (`formats`, `documents`, `pq`, `capsule`) take **zero third-party crates** (15 of 25 crates). Below the shell interface layer, only `entelechy-jit` (Cranelift) and `entelechy-gpu` (wgpu + browser bindings) may import machine-specific crates.
- **Invariant I3 (Memory Safety Perimeter).** The workspace enforces `#![forbid(unsafe_code)]` globally; only three crates permit tightly scoped `unsafe`: `entelechy-jit` (invoking JIT-emitted native code), `entelechy-ffi` (dereferencing C caller pointers), and `entelechy-gpu` (scoped native hardware ray-query opt-in under `#![deny(unsafe_code)]`).
- **Invariant I4 (Host Purity & Single-Owner Write Isolation).** No non-test source file under `crates/core` may reference `std::fs`, `std::path`, or `PathBuf`. Across the interface crates (`session`, `documents`, `pq`, `capsule`, `protocol`, `ffi`, `player`, `formats`), all disk mutations must route exclusively through `entelechy_documents::store::Disk`, which uses symlink-safe `create_new` temporary files and atomic renames.
- **Invariant I5 (Closed Static Capability Gate).** Every Kernel declares capabilities from a closed set $\mathcal{C}_{\text{ABI}} = \{\texttt{field.read},\ \texttt{field.write},\ \texttt{time.read},\ \texttt{input.read}\}$. IR validation rejects any instruction whose required capability is absent from the Kernel manifest, and runtime execution passes an opaque ABI `Scope` containing only granted capabilities. Kernels never possess filesystem, clipboard, or network authority; all external I/O occurs explicitly at the Graph boundary under Host policy.

| Layer | Crates | Source LOC (`b41a826e`) | External Crates Allowed | `unsafe` Allowed |
| --- | ---: | ---: | --- | --- |
| `core` | 6 (`host`, `abi`, `ir`, `kernel`, `graph`, `rules`) | 66,203 | **0** | **No** |
| `frontend` | 3 (`language`, `compiler`, `scene`) | 18,533 | **0** | **No** |
| `backends` | 4 (`cpu`, `jit`, `gpu`, `conformance`) | 55,919 | `jit`: Cranelift; `gpu`: wgpu | `jit`, `gpu` (scoped) |
| `interface` (plain) | 4 (`formats`, `documents`, `pq`, `capsule`) | 31,060 | **0** | **No** |
| `interface` (shell) | 8 (`session`, `protocol`, `player`, `entelechy`, `export`, `import`, `ffi`, `xtask`) | 75,456 | Window/audio/JSON/codecs | `ffi` only |
| **Total** | **25 crates** | **247,171** | **15 / 25 zero-dep** | **3 / 25 crates** |

### 2.3 Worked Example: Pure Laws, Typed Fields, and Explicit State

To make the separation between **Kernel (law)** and **Graph (structure + state)** concrete, consider the complete Conway's Game of Life world (`examples/life`):

```text
// examples/life/kernels/life.ent
struct Cell { alive: Bool; age: Int; }
type Cells = Grid<Cell>;

kernel life.step@1 {
    requires { field.read; field.write; input.read; }
    input previous: Cells;
    param brush: Float = 2.0;
    output result: Cells;

    fn alive_at(p: Vec2) -> Int { return int(at(previous, p).alive); }

    compute {
        let c = coord();
        let me = sample(previous);
        let n = loop 9 with sum = 0 {
            let offset = vec2(float(index() % 3), float(index() / 3)) - 1.0;
            sum + if index() == 4 { 0 } else { alive_at(c + offset) }
        };
        let survives = me.alive && (n == 2 || n == 3);
        let born = !me.alive && n == 3;
        let painted = pointer_down() && length(c - pointer()) <= brush;
        let alive = (survives || born || painted) && !key(67);
        let age = if alive { min(me.age + 1, 60) } else { 0 };
        return Cell { alive: alive, age: age };
    }
}
```

```text
// examples/life/scene.esn
use "kernels/";

node seed: life.seed@1 { domain = vec2(160, 120); noise = 0.3; }
node life: life.step@1 { previous <~ life.result from seed.result; brush = 2.0; }
node show: life.show@1 { cells <- life.result; }
output result <- show.result;
```

Notice five architectural consequences visible in just 25 lines:
1. **Typed Domain State, Not Encoded Pixels:** `Grid<Cell>` stores a real `Bool` (`alive`) and exact `Int` (`age`); only `life.show@1` turns cells into `Image` (`Grid<Vec4>`).
2. **Zero Hidden State in Kernels:** `life.step@1` is mathematically pure; temporal recurrence lives exclusively on the Graph edge `previous <~ life.result from seed.result`.
3. **Static Capability Audit:** `life.seed@1` requires only `field.write`; `life.step@1` explicitly adds `input.read` because it reads `pointer_down()` and `key(67)`. Removing `input.read` from `requires` fails IR validation before execution.
4. **Static Proof-Carrying Safety:** Entelechy's compile-time interval prover statically certifies all 18 integer division/modulo sites in `life.step@1` (`index() % 3`, `index() / 3`) division-by-zero-free and bounds every output scalar strictly finite (`age` $\in [0, 60]$).
5. **Zero-Restart Evolution:** Editing the survival rule (`n == 2 || n == 3` $\to$ `n == 2 || n == 3 || n == 6`) hot-swaps `life.step@1` atomically on CPU, JIT, or Metal GPU while preserving the live `Grid<Cell>` state across the transition.

---

## 3. Unified Typed-Field Data Model

Entelechy eliminates the historical fragmentation between textures, vertex buffers, audio streams, simulation grids, and ML tensors. Every bulk resource owned by the Host is a **Typed Field**:

$$F = \langle \sigma,\ D,\ \epsilon,\ B \rangle$$

- **Schema $\sigma = [s_0, \dots, s_{k-1}]$** is a flat tuple of primitive scalars $s_i \in \{\texttt{Float}, \texttt{Int}, \texttt{Bool}, \texttt{Double}, \texttt{Long}\}$, flattened canonically from user structs and fixed-size arrays (`Image` is a semantic compatibility view over `Grid<Vec4>` with `is_pixel = true`).
- **Domain $D$** is a finite, static-rank integer extent: $\texttt{Rows}(n)$ (1D, $|D| = n$), $\texttt{Grid}(w, h)$ (2D, $|D| = wh$), or $\texttt{Volume}(w, h, d)$ (3D, $|D| = whd$).
- **Storage Encoding $\epsilon$** maps logical 32/64-bit Kernel scalars onto compact physical storage through one Host-owned encoding layer (`crates/core/host/src/encoding.rs`): full-width scalars, 8 narrow encodings (`as unorm8`, `as snorm8`, `as u8`, `as i8`, `as f16`, `as u16`, `as i16`, `as unorm16`), or hardware block-compressed textures (`BC1`, `BC4`, `BC5`, `BC7`) with mipmap chains and frequency-domain `dct+zlib` assets transcoded directly on the GPU.
- **Residency & Copy-on-Write Backing $B$** stores opaque `Handle` ownership with explicit reference counts (`retain`, `release_and_check`), per-session Host memory word budgets (`DEFAULT_BUDGET_WORDS = 512M` words = 2 GiB), and lazy Host $\leftrightarrow$ GPU residency migration.

### Copy-on-Write Isolation Guarantee

Any handle whose reference count exceeds $1$ is strictly immutable at the Host boundary: attempting in-place mutation returns `HostError::Shared`. Because every Kernel emits newly allocated output handles rather than mutating input handles in place, retaining gigabytes of static meshes, textures, neural weights, or unchanged `<~` state across timeline snapshots, speculative AI trials, or 32 parallel multiverse branches costs $O(1)$ handle increments and **zero bytes of copied memory**.

### Subsystem Emergence Across 20 Standard Packages

Because `Rows<T>`, `Grid<T>`, and `Volume<T>` subsume every numeric domain, Entelechy's **20 official standard packages** (`packages/*.entpkg`) implement complete domain engines purely in `.ent` + `.esn` without expanding the Host:

- **Rasterization & Ray Tracing (`raster`, `geometry`):** Multi-million-triangle visibility rasterization via `Scatter(Min)` over packed 64-bit `Long` depth/ID keys, plus Möller–Trumbore ray tracing over `Rows<TraceRay>` (with optional hardware RT fast-path `native.trace`).
- **Physics & Navigation (`physics`, `navigation`):** Impulse rigid-body collision solvers via `Scatter(Sum)` and `times` substeps; grid pathfinding and flow fields over cost `Grid` Fields.
- **Vector Graphics, Fonts & UI (`vector`, `text`, `ui`):** Analytic fill rules via `Prefix(Sum)` + `Scatter(Max)`, compact glyph contour atlases, and declarative interactive widgets.
- **Neural Fields & 3D Gaussian Splatting (`neural`):** Multi-resolution Instant-NGP spatial hash encodings, LayerNorm/RMSNorm, scaled dot-product attention, LoRA adapters, online `NeuralAdam`, and 16×16 / 32×32 tile-binned EWA 3DGS rasterization—operating directly on Typed Fields with zero external ML framework.

---

## 4. Formal Semantics, Six-Mode SSA IR, and Atomic Hot Reload

### 4.1 Formal Operational Semantics

We formalize a running Entelechy world as a four-tuple:

$$W = (\mathcal{R},\ G,\ \Theta,\ \Sigma)$$

where:
- $\mathcal{R} : \text{KernelId} \rightharpoonup (\text{Gen} \times M \times \text{Prepared})$ is the Kernel Registry mapping logical identifiers (`name@version`) to their active generation number $g \in \mathbb{N}$, validated IR module $M$, and backend-prepared executable;
- $G = (V, E_{\text{now}}, E_{\text{prev}}, O)$ is the flattened Graph with nodes $V$, intra-frame dataflow edges $E_{\text{now}}$ (acyclic), temporal recurrence edges $E_{\text{prev}}$ (`<~` with initial source and optional migration Kernel), and declared outputs $O$;
- $\Theta : \text{ParamName} \to \text{Value}$ maps graph parameters to current typed values;
- $\Sigma : (V \times \text{Port}) \rightharpoonup \text{Handle}$ is the committed temporal state table holding refcounted Host handles for every `<~` edge.

**Kernel Evaluation Judgment.** Given Host state $H$ (with memory budget $W_{\max}$ and global work budget $B_{\text{Host}}$), granted capability set $\mathcal{G} \subseteq \mathcal{C}_{\text{ABI}}$, validated IR module $M$ (with declared capability requirements $\text{reqs}(M)$ and per-element loop budget $B_M$), input handles $X$, parameters $P$, and context $C$, a single Kernel invocation satisfies:

$$\frac{\text{reqs}(M) \subseteq \mathcal{G} \quad \forall e \in D_{\text{out}},\ (H, M, X, P, C) \vdash e \Downarrow (y_e, w_e) \quad \forall e,\ w_e \le B_M \quad \sum_{e} w_e \le B_{\text{Host}} \quad \text{words}(H') \le W_{\max}}{(H, \mathcal{G}) \vdash M(X, P, C) \Downarrow (H', Y, \sum_e w_e)}$$

If any guard fails (undeclared capability, work budget overflow, or memory budget exhaustion), evaluation aborts cleanly with an explicit `KernelError` / `HostError` without mutating any pre-existing handle in $H$.

**Atomic Frame Transition.** Let $V = [v_1, \dots, v_m]$ be a topological order of $(V, E_{\text{now}})$. Evaluating frame $t$ under external input $I_t$ computes provisional outputs $\widehat{Y}$ reading previous states exclusively from $\Sigma_t$ and staging new `<~` handles into $\Sigma'_{t+1}$:

$$W_t \xrightarrow{\ I_t\ } W_{t+1} = \begin{cases} (\mathcal{R}, G, \Theta, \Sigma'_{t+1}) & \text{if every } v_k \in V \text{ succeeds,} \\ W_t & \text{if any } v_k \text{ fails (all provisional handles released).} \end{cases}$$

### 4.2 Six Backend-Independent Parallel Modes

`.ent` source compiles via `entelechy-language` and `entelechy-compiler` into **Entelechy IR** (`entelechy-ir`), a statically typed, structured SSA representation with structured `if`/`else` and bounded `loop` constructs (instrumented with explicit `work spend` checks):

| Mode | Parallel Iteration Domain | Algebraic / Ordering Contract | Typical Applications |
| --- | --- | --- | --- |
| `Map` | Output domain $D_{\text{out}}$ | Element-independent $y[i] = f(i, X, P, C)$ | Shading, post-FX, ray tracing, neural inference |
| `Reduce` | Input domain $D_{\text{in}}$ | Associative & commutative `merge` tree $\to \texttt{Rows}(1)$ | Loss aggregation, energy totals, bounding boxes |
| `Scan` | Input `Rows(n)` | Sequential ordered carry (`init` + `Carried`) $\to \texttt{Rows}(n)$ | Audio IIR/state synthesis, stateful accumulators |
| `Scatter(base, combine)` | Input domain $D_{\text{in}}$ | Atomic/ordered `combine` (`Sum`, `Min`, `Max`, `Overwrite`) into `base` | Triangle rasterization, spatial hashing, VJP adjoints |
| `Prefix(combine)` | Input `Rows(n)` | Order-free inclusive scan (`Sum`, `Min`, `Max`) | Stream compaction, radix sort, tile binning |
| `Group(size)` | Output domain $D_{\text{out}}$ | Cooperative workgroup tile + shared local memory (`Group` barrier) | Tiled matrix multiply, 3DGS tile splatting |

### 4.3 Alpha-Canonical Semantic Identity (`IrHash`)

Every validated IR module carries a deterministic 256-bit semantic identity (`entelechy_ir::semantic_hash`):

$$\text{IrHash}(M) = \text{SHA-256}\bigl(\texttt{"entelechy.ir.semantic.v1\textbackslash 0"} \,\|\, \text{Canon}(M)\bigr)$$

$\text{Canon}(M)$ erases non-semantic provenance—`KernelId` name/version, comments, whitespace, local `let` names, port/parameter/struct/helper identifiers, unreachable definitions, and `match` arm ordering—while canonically hashing ABI/IR versions, execution mode, capabilities, types, schemas, storage encodings, defaults, budgets, and alpha-renamed SSA value graphs.

### 4.4 Four Core System Theorems

**Theorem 1 (Termination and Resource Boundedness).** *For every module $M$ passing `entelechy_ir::validate` and `entelechy_ir::account`, every invocation on any conforming backend (`cpu`, `jit`, `gpu`) executes at most $\min(B_M \cdot |D|, B_{\text{Host}})$ loop iterations and allocates at most $W_{\max}$ total live Host words.*

*Proof Sketch.* Entelechy IR forbids unstructured `goto`, dynamic recursion, and heap allocation inside Kernels. Every loop body is statically instrumented by `entelechy_ir::account` with a monotonic `work spend` instruction checking both the per-element budget $B_M$ and the atomic global counter $B_{\text{Host}}$ before each back-edge. All output Fields are pre-allocated by the Host before dispatch against the running `used_words <= W_max` invariant (`crates/core/host`). Hence execution always terminates within bounded time and memory without OS watchdogs. $\square$

**Theorem 2 (Atomic Hot-Reload and CoW Non-Interference).** *Suppose a running world $W_t = (\mathcal{R}, G, \Theta, \Sigma_t)$ attempts to publish a replacement Kernel $M'$ for identifier $k$ currently at generation $g$. (a) If compilation, IR validation, capability checking, or backend preparation of $M'$ fails, then $\mathcal{R}(k)$ remains at generation $g$ and $\Sigma_t$ is completely unchanged. (b) If preparation succeeds, the swap $g \to g{+}1$ is atomic with respect to frame boundaries; if the output schema of $k$ changed, committed state $\Sigma_t$ is either migrated atomically via the declared `migrate` Kernel or reset cleanly to `from initial`. (c) No live branch or speculative trial sharing handles with $\Sigma_t$ can observe in-place mutation.*

*Proof Sketch.* `entelechy_kernel::Runtime` performs all four fallible phases (`compile`, `validate`, `capability check`, `backend.prepare`) strictly before acquiring the registry write slot to advance generation $g \to g{+}1$ and invalidate dependent cached outputs. Frame evaluation commits $\Sigma'_{t+1}$ only after every node in topological order succeeds; failed frames drop provisional handles. Because `Handle` refcounting enforces `refcount > 1 => HostError::Shared`, concurrent branches or `Kept` trials holding handles to $\Sigma_t$ are structurally isolated from all writes. $\square$

**Theorem 3 (Alpha-Canonical Equivalence and Pipeline Cache Soundness).** *Under collision resistance of SHA-256, if $\text{IrHash}(M_1) = \text{IrHash}(M_2)$, then $M_1$ and $M_2$ are semantically isomorphic up to alpha-renaming: for all conforming inputs $(X, P, C)$, $\llbracket M_1 \rrbracket(X, P, C) = \llbracket M_2 \rrbracket(X, P, C)$, and sharing one compiled backend executable `Arc<dyn Prepared>` keyed by `IrHash` is behaviorally exact.*

*Proof Sketch.* $\text{Canon}(M)$ hashes every semantic determinant of execution—ABI/IR version tags, mode, capability set, port/param types, encodings, default literals, work budget, and de Bruijn / DFS-indexed SSA instruction graph—omitting only human identifiers and unreachable dead declarations. Two modules producing the same canonical byte stream are identical up to bijective renaming of bound identifiers, which has no observable effect on evaluation or generated machine/WGSL code. $\square$

**Theorem 4 (CPU–JIT Bit-Exact Conformance).** *Across Entelechy's conformance matrix (36 language features $\times$ 7 execution forms, 8 narrow encodings, 64-bit `Double`/`Long` arithmetic, and randomized differential fuzzing), the Cranelift/WASM JIT backend (`entelechy-jit`) produces bit-for-bit identical output words to the reference interpreter (`entelechy-cpu`): $\forall M, X, P, C,\ \text{words}(\llbracket M \rrbracket_{\text{jit}}) \equiv \text{words}(\llbracket M \rrbracket_{\text{cpu}})$.*

*Evidence.* Verified continuously by `crates/backends/jit/tests/matrix.rs` and cross-backend replay attestation (Companion Paper 2, confirming bit-exact SHA-256 final state equality across 107 frames of live reverse-mode AD + Adam and 63 frames of neuro-symbolic hashgrid training). $\square$

### 4.5 Multi-Backend Lowering and Automatic IR Fusion

Three independent backends implement one `Backend` trait (`crates/core/rules/src/backend.rs`):
- **`cpu` (`entelechy-cpu`)**: Reference word-code interpreter defining authoritative semantics and per-element `trace` inspection.
- **`jit` (`entelechy-jit`)**: Native Cranelift code generation plus position-independent WebAssembly emission for browser pages, bit-identical to `cpu`.
- **`gpu` (`entelechy-gpu`)**: Compute shader lowering to WGSL (Metal, Vulkan, DX12, WebGPU) and GLSL ES 3.00 (WebGL2), with automatic pointwise producer–consumer **IR fusion** (`entelechy_ir::fuse`) eliminating intermediate VRAM round-trips and automatic small-work routing (`--small`) sending tiny ordered passes to JIT/CPU to avoid GPU launch stalls.

---

## 5. Four Mathematical Peaks Unified on One IR

### 5.1 Peak 1: In-Graph Reverse-Mode AD and Multi-Step BPTT

`entelechy_ir::adjoint` synthesizes exact reverse-mode Vector–Jacobian Product (VJP) IR modules directly from any validated Kernel:
- **IR-to-IR Differentiation:** Arithmetic, trigonometric, vector/matrix, struct/array, `if`/`else`, and bounded `loop` instructions differentiate into pure Entelechy IR that runs identically on `cpu`, `jit`, and `gpu`.
- **Three-Tier Loop Checkpointing:** Small static loops unroll into register tapes; medium/dynamic loops record bounded reverse tapes; long loops apply binomial checkpointing (Revolve-style [Griewank & Walther 2008]) to bound memory while preserving exact gradients.
- **GPU-Resident Scatter Adjoints:** `Map` inputs indexed by computed addresses (`at` / `sample`) accumulate reverse gradients via fixed-point `IVec4` atomic `Scatter(Sum)` Kernels, keeping the entire forward + reverse + Adam step resident in VRAM with zero CPU readbacks.
- **First-Class `grad` Nodes & 60-Step BPTT:** Graphs declare live `grad` nodes directly in `.esn` (expanded into hot-reloadable, bundle-exportable VJP subgraphs) or invoke multi-step **Backpropagation Through Time** across `<~` recurrence edges (`Session::grad`, up to `MAX_BPTT_STEPS = 256`, with explicit `stop_grad` boundaries) to invert 60-frame double-bounce physical trajectories in real time.

### 5.2 Peak 2: Zero-Dependency Equality Saturation and Proof-Carrying Kernels

`entelechy_ir::egraph` and `entelechy_ir::proof` provide algebraic optimization and static safety certification over IR with **zero external SMT/SAT crates**:
- **Equality Saturation (E-Graphs):** Lifts pure SSA DAGs into hash-consed e-classes [Willsey et al. 2021], saturating under `Exact` (IEEE-754 bit-preserving) or `Algebraic` rules within bounded `SaturateLimits` (`max_iters: 24, max_nodes: 6000, max_eclasses: 3000`). Extraction enforces a **strict non-degradation gate** (`cost_after < cost_before` and non-increasing instruction count) before live hot-swap. The same engine proves cross-AST Kernel equivalence (`prove_equivalent`) and certifies `Mode::Reduce` merge operators as commutative and associative (`prove_reduce_laws`).
- **Path-Sensitive Interval Proof Certificates:** Abstract interpretation [Cousot & Cousot 1977] propagates scalar/vector interval enclosures across branches, narrow encodings (`unorm8` $\in [0, 1]$, `snorm8` $\in [-1, 1]$), and loops to emit inspectable `ProofCertificate`s certifying division-by-zero freedom, strict output finiteness (`!NaN && !Inf`), output envelopes, and symbolic conservation/inequality invariants—returning concrete counterexamples when a claimed invariant is false. In Companion Paper 2 (*PQ-EWP*), these certificates are automatically embedded into `.entc` World Capsules and independently re-derived by receivers.

### 5.3 Peak 3: Bidirectional Causal Constraint Synthesis

`entelechy_graph::constraint` and `Session::solve` bridge symbolic inverse solving and GPU differentiation:
1. Users or AI declare equations and inequalities over Graph parameters and live Field outputs (e.g., `mass * v^2 = 2 * E`, `output.hit_x = 12.0`).
2. Constructing the bipartite variable–constraint incidence graph, the solver runs **Dulmage–Mendelsohn decomposition** [Dulmage & Mendelsohn 1958] (Kuhn maximum matching + Tarjan SCCs [Tarjan 1972]) to partition constraints into a minimal ordered **Causal DAG**.
3. Acyclic scalar/linear blocks solve instantaneously via exact closed-form or Gaussian elimination; coupled nonlinear blocks and `OutputOracle` blocks referencing simulated Graph outputs invoke an **Augmented-Lagrangian Levenberg–Marquardt** optimizer fed directly by exact reverse-mode `Session::grad` Jacobians (with finite-difference fallback across non-differentiable branches).
4. Paired with Multiverse (§5.4), `solve` explores competing parameter basins or Kernel laws in parallel to escape local minima (verified on 60-frame double-bounce bank-shot inversion).

### 5.4 Peak 4: Content-Addressed Copy-on-Write Multiverse

`crates/interface/session/src/multiverse/` lifts Git-style branching from text files to **live executing GPU worlds**:
- **Semantic World Identity (`WorldHash`):** Each universe node hashes its Graph topology, active Kernel `IrHash` digests, parameter overrides, and committed `<~` Field contents.
- **Zero-Copy CoW Forking:** `fork` retains refcounted `<~` Field handles in $O(1)$ without copying VRAM buffers. Forking **32 parallel universes** across `cpu`, `jit`, and `gpu` allocates **0 extra Field words** (`sharing_ratio >= 32.9×`), paying memory only when individual branches step and diverge.
- **Paginated Live Split-Screen Stage:** A single `entelechy-player` window sharing one `wgpu::Device` and `IrHash` pipeline cache drives 32+ parallel worlds across paginated split-screen grids (`1x1` to `3x3`), routing pointer, keyboard, gamepad, and audio focus to the selected tile while placing off-page worlds into **low-VRAM dormancy** (evicting transient intermediates while retaining `<~` state).
- **Semantic Diffing, Atomic Merge & GC:** Diffing two universes inspects changed `IrHash` laws, parameter deltas, and divergent `<~` ports in $O(1)$ per Kernel; winning branches merge atomically, and dropped branches trigger mark-and-sweep reclamation of unreachable DAG nodes and VRAM handles.

### 5.5 The Unifying Closure Property: Why Four Peaks Emerged Instead of Being Bolted On

A natural question for systems reviewers is *why* Entelechy can unify AD, formal proofs, causal constraint solving, and 32-way GPU Multiverse inside one 247K-line zero-dep-core runtime when larger engines cannot. The answer lies in a **Unifying Closure Property**—all four peaks depend on the **exact same five structural IR preconditions**:

| Structural Precondition in Entelechy | Enables Reverse-Mode AD & BPTT | Enables E-Graph & Interval Proofs | Enables Causal Constraint Synthesis | Enables Zero-Copy CoW Multiverse |
| --- | --- | --- | --- | --- |
| **Pure value semantics** (no globals / aliasing) | Alias-free VJP & scatter adjoints | Sound congruence closure & interval transfer | Clean Jacobian `OutputOracle` evaluation | Refcounted $O(1)$ handle sharing (`HostError::Shared`) |
| **Finite static-rank typed domains** (`Rows`/`Grid`/`Volume`) | Exact tape sizing & GPU scatter domains | Exact per-scalar schema bounds & encoding priors | Typed output projections into solver residuals | Uniform Host/VRAM residency & eviction |
| **Structured bounded control flow** (`if`, bounded `loop`) | 3-tier static/dynamic/binomial checkpointing | Path-sensitive termination without undecidable loops | Bounded forward/adjoint evaluation cost | Predictable frame budgets across 32 tiles |
| **Explicit `<~` Graph recurrence edges** | Automatic multi-step BPTT unrolling + `stop_grad` | Separation of pure Kernel proof from state lifecycle | Direct state-aware trajectory inversion | Complete world snapshotting via `Held::State` |
| **Closed 4-cap ABI + `IrHash` identity** | Safe synthesized VJP Kernels under same ABI | Static capability & proof non-forgeability | Safe multi-law candidate evaluation | Cross-universe pipeline dedup + $O(1)$ law diff |

Traditional engines violate all five preconditions at their foundation (mutable pointer graphs, unbounded host loops, hidden per-object state, opaque native binaries). Once these five preconditions hold at Layer 1–3, all four mathematical peaks become *closed transformations over the exact same IR*.

---

## 6. AI-Native Creation Protocol and Shared Human–AI Attention

Entelechy exposes a model-agnostic **Creation Protocol** (`crates/interface/protocol`, 27 core operations + window/MCP tools) over stdio JSON-lines, TCP/WebSocket (`--serve --listen`), and native **Model Context Protocol (MCP)** stdio (`entelechy mcp`, converting PNG frame reads into native MCP image blocks and WAV renders into native MCP audio blocks):

- **Speculative Multi-Branch `trial`:** Agents submit multiple candidate Kernel edits, Graph changes, or parameter sets in one request; Entelechy forks isolated in-memory `Kept` shadows from the live `<~` snapshot, enforces compile/runtime/finiteness/budget/download gates with optional per-element auto-tracing, compares candidates, and atomically commits only the winner—never touching disk or disrupting the live window on failure.
- **Self-Describing Creation Organs:** Read-only project bases paired with differential in-memory `Kept` overlays and pre-linked `organ.ir` binary IR caches enable instant zero-compile mounting of specialized studios (mesh editors, map stages, look-dev benches).
- **Non-Destructive Viewport Atom Pen (`attention`):** Inside `entelechy-player`, pressing `F4` arms a presenter-layer anti-aliased vector overlay (`Overlay::keyed`, 0 Hz quiescent idle, fully decoupled from scene input) letting a human circle regions of interest on any universe tile. Querying `op: "attention"` returns UV-normalized strokes, cropped PNGs with burned-in ink, and exact 2D bounding-box / polygon statistics over underlying `Grid` Fields—grounding visual human intent directly into typed Kernel edits.

---

## 7. Empirical Evaluation

All measurements were conducted on an **Apple M4** workstation running macOS 26.2 (`rustc 1.93`, `--release` binaries built directly from commit `b41a826e`, Metal GPU backend via `wgpu`, Cranelift JIT backend).

### 7.1 Full 14-Stage Verification Matrix

Running `cargo xtask verify` on commit `b41a826e` passes all 14 stages in **2 min 30 s** with zero warnings or failures:

| Verification Stage | Scope | Outcome |
| --- | --- | --- |
| `fmt` & `packages` | Workspace `rustfmt` + 20 atom package naming contracts | Pass |
| `clippy` (5 targets) | Workspace `--all-targets`, `wasm32`, `clippy-page`, `clippy-single`, `clippy-runner` (`-D warnings`) | Pass |
| `tests` | **1,283 automated tests** (conformance, fuzzing, AD/BPTT, E-Graph, proof, constraint solver, 32-universe multiverse, PQ/capsule, FFI header/ABI, `layers`/`owners` guards) | **1,283 / 1,283 Pass** |
| `bridges` | Headless Chrome WebGPU/WebGL2/WASM, C ABI, Godot, AI bridge tests | Pass |
| `release` | Native release binaries (`entelechy`, `entelechy-player`, `entelechy-runner`, `entelechy-import`, `entelechy-export`) | Pass |
| `replays` | **135 declarative `.replay` suites** across 38 `examples/` & 20 `packages/` | **135 / 135 Pass** |
| `wasi` | `wasm32-wasip1` WASI build & `wasmtime` execution | Pass |

### 7.2 Multi-Backend Steady-State Performance (`320×180` and `1280×720` HD)

We measured four representative worlds across all three backends (`entelechy bench --backend all --frames 15 --repeat 3 --window 320x180`, steady-state minimum frame time excluding first-frame compilation):

| Scene | Kernels | Workload | CPU Ref (ms) | JIT (ms) | JIT vs CPU | GPU Metal (ms) | GPU vs CPU | GPU Host CPU (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `examples/life` | 3 | Stateful 2D `Grid<Cell>` CA + brush | 3.99 | 0.29 | **13.9×** | 0.33 | 12.0× | 0.04 |
| `examples/differentiable` | 16 | In-graph reverse-mode AD + scatter VJP + live Adam | 57.31 | 3.87 | **14.8×** | 0.52 | **111.1×** | 0.16 |
| `examples/voxel` | 7 | 3D `Volume` DDA raymarch + lighting | 179.33 | 9.76 | **18.4×** | 0.58 | **308.2×** | 0.23 |
| `examples/neuro-symbolic` | 20 | Unified 4-peak neural hashgrid + AD + 3DGS | 253.56 | 9.56 | **26.5×** | 0.68 | **374.7×** | 0.18 |

Scaling to **HD `1280×720`** on Apple M4 Metal (`entelechy bench --backend gpu --frames 15..20 --repeat 3 --window 1280x720`):

| HD Scene (`1280×720`) | GPU Frame (ms) | Effective FPS | Host CPU Work (ms) | Notes / IR Fusion Ablation |
| --- | ---: | ---: | ---: | --- |
| `examples/fluid` | **0.44** | **2,273 FPS** | 0.09 | 2D Navier–Stokes vorticity + advection |
| `examples/voxel` | **3.05** | **328 FPS** | 0.05 | 3D Volume DDA raymarching @ 921K pixels |
| `examples/neuro-symbolic` | **4.52** | **221 FPS** | 0.18 | Live 20-Kernel neural training + 3DGS render |
| `examples/darkroom` (fused) | **17.18** | **58 FPS** | 0.38 | Multi-pass JFA outline + neon + vignette (`fused.outline_signed@1`, `fused.shown@1`) |
| `examples/darkroom` (`--no-fusion`) | 17.95 | 56 FPS | 0.39 | Disabling pointwise IR fusion adds **+0.77 ms/frame** (+4.5% wall time) |

Key empirical takeaways:
1. **Small-Work Crossover:** On tiny grids like `examples/life` ($160\times 120$), Cranelift `jit` ($0.29\text{ ms}$) actually outperforms Metal `gpu` ($0.33\text{ ms}$) because Metal command submission dominates 0.04 ms of actual work—validating Entelechy's automatic `--small` hybrid work router.
2. **Sub-Millisecond Differentiable & Neuro-Symbolic GPU Execution:** As soon as arithmetic intensity increases, Metal GPU accelerates the 16-Kernel differentiable studio by **$111\times$** ($0.52\text{ ms}$) and the 20-Kernel neuro-symbolic flagship by **$375\times$** ($0.68\text{ ms}$ at $320\times 180$; **$4.52\text{ ms}$ / 221 FPS at $1280\times 720$**) with only $0.18\text{ ms}$ host CPU time per frame.
3. **Bit-Exact Native Acceleration:** Across all four workloads, `jit` delivers $13.9\times$–$26.5\times$ speedup over `cpu` while preserving bit-for-bit identical output and `<~` state words.

### 7.3 Multiverse CoW Sharing and Four-Peak End-to-End Verification

Automated integration tests (`crates/interface/session/tests/integration/multiverse.rs` and `four_peaks.rs`) confirm:
- **32-Universe Zero-Copy Forking (3 Backends):** Forking 32 parallel branches on `cpu`, `jit`, and `gpu` allocates **0 additional Field words**, yields **`sharing_ratio >= 32.9×`** (33 live worlds backed by 1 physical state allocation), steps all 32 branches independently by 5 frames without mutating `main`, and reclaims 100% of divergent branch storage via mark-and-sweep GC upon drop.
- **Four-Peak Closed Loop:** `four_peaks.rs` verifies simultaneous reverse-mode 60-step BPTT bank-shot inversion, E-Graph optimization under strict non-degradation gates, compile-time interval proof certification (accepting safe Kernels and rejecting div-zero exploits), and Dulmage–Mendelsohn causal solving over live simulated Field outputs.

---

## 8. Related Work

| System | Unified Data Model | Multi-Backend (CPU/JIT/GPU/Web) | Atomic Live Hot Reload | In-Runtime AD / BPTT | Formal E-Graph & Proof | CoW Parallel Multiverse | AI Protocol & Capability ABI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Halide** [Ragan-Kelley et al. 2013] | Image/Buffer pipelines | AOT CPU/GPU | No | Offline Gradient Halide | No | No | No |
| **Taichi** [Hu et al. 2019] | Sparse/dense SNode tensors | Python-hosted JIT/GPU | Script restart | Tape / source AD | No | No | No (Python host) |
| **Slang / JAX** [He et al. 2018; Bradbury et al. 2018] | Shaders / XLA arrays | GPU shaders / XLA | Partial shader reload | Strong AD | XLA passes (no user proofs) | No | No |
| **Unreal Engine 5 / Unity** | Fragmented (UObject, RHI, Niagara, Audio) | Native/Console/Mobile | Non-atomic live coding | External plugins | No | No | External scripting / MCP wrappers |
| **Bevy** | Rust ECS (host-compiled) | Native / WASM | Requires Rust recompile | No | No | No | No |
| **Unison** [Chiusano & Bjarnason] | Content-addressed functional AST | Unison VM (CPU) | Content-addressed defs | No | Type system only | No | No |
| **Entelechy (Ours)** | **Single CoW Typed Field** | **CPU = JIT (bit-exact) + GPU (WGSL/WebGL2) + WASI** | **Atomic Gen swap + `<~` migration** | **Native IR VJP + 3-tier tape + 60-step BPTT** | **Zero-dep E-Graph + Interval Proofs + Causal Solver** | **32+ WorldHash CoW DAG on 1 GPU** | **Native 4-cap ABI + JSON/WS/MCP + Atom Pen** |

Unlike **Halide**, **Taichi**, and **JAX**—which target offline or host-language-embedded array computation without live hot-reloadable multi-domain world graphs—Entelechy runs complete interactive applications (rendering, audio, physics, UI, neural training) inside a single self-contained runtime with zero Python dependency. Unlike **UE5**, **Unity**, and **Bevy**, Entelechy never exposes native host memory to application logic, enabling safe live AI hot-swapping, mathematical verification, and zero-copy GPU world branching.

---

## 9. Limitations and Threats to Validity

1. **GPU Floating-Point Rounding Drift.** While `cpu` and `jit` agree bit-for-bit, GPU hardware (`gpu`) permits FMA contraction and transcendental approximations within IEEE-754/WGSL tolerances. Entelechy surfaces cross-device rounding sensitivity via `--round-apart` fuzz testing and restricts cryptographic execution attestations (Companion Paper 2) to bit-exact `cpu`/`jit` backends.
2. **Browser WebAssembly Peak Memory Retention.** On 32-bit `wasm32-unknown-unknown`, linear memory cannot shrink below its high-water mark; although Host spare buffer retention is capped at 16 MiB on 32-bit WASM, complex 200+ Kernel scenes still peak near ~66 MB during initial prefix/scan passes.
3. **Deep `use` Chain Compilation Scaling.** Lowering remains sub-second on 50–200 Kernel games (0.3 s `check`, 0.23 ms idle sync on a 53-Kernel scene), but transitive `use` graphs hundreds of files deep remain super-linear and are slated for incremental module indexing.
4. **Windows WebGPU Driver TDR Watchdogs.** Windows WDDM enforces 2-second GPU TDR watchdogs under Chromium's ANGLE/DX12 stack; Entelechy employs sliding-window async pipeline warming (`WARM_AHEAD = 8`, `MAX_HEAVY_IN_FLIGHT = 3`) and sliced 3D dispatches to stay clear of driver resets, though broad Windows driver matrix validation remains ongoing.

---

## 10. Conclusion

Entelechy demonstrates that an interactive runtime need not grow by accreting disconnected engines. By keeping the Host Core minimal and dependency-free, gating Kernels behind a four-capability ABI over one Copy-on-Write Typed Field resource, and lowering every domain into a six-mode structured SSA IR, four capabilities historically siloed across compilers, formal methods, differentiable ML, and game engines emerge as unified, hot-reloadable runtime primitives. In our companion paper (*PQ-EWP*), we show how this exact semantic IR, interval prover, and capability substrate directly enables post-quantum signed, proof-carrying, zero-trust interactive worlds across desktop, WebAssembly, and mobile hosts.

---

## Appendix A: Artifact Reproducibility Guide

All tables and claims in this paper can be reproduced directly from repository commit `b41a826e`:

```sh
# 1. Full 14-stage workspace verification (fmt, 5 clippy targets, 1,283 tests, bridges, 135 replays, WASI)
cargo xtask verify

# 2. Architectural layer & single-owner invariant guards
cargo test -p entelechy --test cli -- layers owners

# 3. Three-backend steady-state benchmarks (Table 7.2)
cargo build --release -p entelechy
./target/release/entelechy bench examples/life/scene.esn --backend all --frames 15 --repeat 3 --window 320x180
./target/release/entelechy bench examples/differentiable/scene.esn --backend all --frames 15 --repeat 3 --window 320x180
./target/release/entelechy bench examples/voxel/scene.esn --backend all --frames 15 --repeat 3 --window 320x180
./target/release/entelechy bench examples/neuro-symbolic/scene.esn --backend all --frames 15 --repeat 3 --window 320x180

# 4. HD 720p GPU benchmarks & pointwise IR fusion ablation (Table 7.2)
./target/release/entelechy bench examples/fluid/scene.esn --backend gpu --frames 15 --repeat 3 --window 1280x720
./target/release/entelechy bench examples/neuro-symbolic/scene.esn --backend gpu --frames 15 --repeat 3 --window 1280x720
./target/release/entelechy bench examples/darkroom/scene.esn --backend gpu --frames 20 --repeat 3 --window 1280x720
./target/release/entelechy bench examples/darkroom/scene.esn --backend gpu --no-fusion --frames 20 --repeat 3 --window 1280x720

# 5. 32-universe 3-backend zero-copy CoW Multiverse & Four-Peak integration tests (§7.3)
cargo test -p entelechy-session --test integration multiverse four_peaks
```

---

## References

- Bradbury, J., Frostig, R., Hawkins, P., Johnson, M. J., Leary, C., Maclaurin, D., Necula, G., Paszke, A., VanderPlas, J., Wanderman-Milne, S., & Zhang, Q. (2018). *JAX: Composable transformations of Python+NumPy programs*.
- Chiusano, P., & Bjarnason, R. *Unison: A friendly programming language from the future* (Content-addressed AST design).
- Cousot, P., & Cousot, R. (1977). Abstract interpretation: A unified lattice model for static analysis of programs by construction or approximation of fixpoints. *POPL '77*, 238–252.
- Dulmage, A. L., & Mendelsohn, N. S. (1958). Coverings of bipartite graphs. *Canadian Journal of Mathematics*, 10, 517–534.
- Griewank, A., & Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation* (2nd ed.). SIAM.
- He, Y., Fatahalian, K., & Foley, T. (2018). Slang: Language mechanisms for extensible real-time shading systems. *ACM Transactions on Graphics (SIGGRAPH)*, 37(4), 141:1–141:13.
- Hu, Y., Li, T.-M., Anderson, L., Ragan-Kelley, J., & Durand, F. (2019). Taichi: A language for high-performance computation on spatially sparse data structures. *ACM Transactions on Graphics (SIGGRAPH Asia)*, 38(6), 201:1–201:16.
- Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). 3D Gaussian Splatting for real-time radiance field rendering. *ACM Transactions on Graphics (SIGGRAPH)*, 42(4).
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
- Müller, T., Evans, A., Schied, C., & Keller, A. (2022). Instant neural graphics primitives with a multiresolution hash encoding. *ACM Transactions on Graphics (SIGGRAPH)*, 41(4).
- Necula, G. C. (1997). Proof-carrying code. *POPL '97*, 106–119.
- Ragan-Kelley, J., Barnes, C., Adams, A., Paris, S., Durand, F., & Amarasinghe, S. (2013). Halide: A language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. *PLDI '13*, 519–530.
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146–160.
- Willsey, M., Nandi, C., Wang, Y. R., Flatt, O., Tatlock, Z., & Panchekha, P. (2021). egg: Fast and extensible equality saturation. *POPL '21*, 23:1–23:29.

---

## Citation (BibTeX)

```bibtex
@misc{fynn2026entelechy,
  title     = {Entelechy: A Unified Typed-Field Dynamic Kernel Runtime for Differentiable, Verifiable, and Multiverse Interactive Systems},
  author    = {Fynn (Fynn-3D)},
  year      = {2026},
  version   = {v2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25037803},
  url       = {https://doi.org/10.5281/zenodo.25037803},
  note      = {Anchored to commit b41a826e (https://github.com/Fynn-3D/entelechy)}
}
```
