<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/entelechy-logo-dark.png">
    <img src="docs/media/entelechy-logo-light.png" alt="Entelechy" width="380">
  </picture>
</p>

<h3 align="center">A Differentiable, Content-Addressed, Proof-Carrying Runtime for Live Computation</h3>

<p align="center">
  <a href="https://crates.io/crates/entelechy"><img src="https://img.shields.io/crates/v/entelechy?style=flat-square&color=f59e0b" alt="Crates.io"></a>
  <a href="https://github.com/Fynn-3D/entelechy/releases"><img src="https://img.shields.io/github/v/release/Fynn-3D/entelechy?style=flat-square&color=38bdf8" alt="GitHub Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-94a3b8?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://entelechy.run">Website</a> ·
  <a href="https://entelechy.run/download">Download</a> ·
  <a href="https://play.entelechy.run">Playground</a> ·
  <a href="https://docs.entelechy.run">Documentation</a> ·
  <a href="https://github.com/Fynn-3D/entelechy_demo">Demos</a> ·
  <a href="https://github.com/entpkg">Packages</a> ·
  <a href="docs/REFERENCE.md">Reference</a> ·
  <a href="docs/PROTOCOL.md">Protocol</a> ·
  <a href="papers/README.md">Papers</a> ·
  <a href="CORE-ARCHITECTURE.md">Architecture</a>
</p>

---

## Abstract

**Entelechy** is a deterministic, hot-swappable runtime for interactive simulation, rendering, audio synthesis, neural-symbolic computation, and embeddable machine control. Programs are factored into pure, typed computational laws (`.ent` Kernels of the form $Y = K(X, P, C)$) and declarative reactive graphs (`.esn` Scenes) operating over a single numerical resource abstraction—the **Typed Field** (`Rows<T>`, `Grid<T>`, `Volume<T>`).

Every Kernel lowers to one backend-neutral, SSA-structured intermediate representation (**Entelechy IR**) that supports: (1) source-to-IR reverse-mode automatic differentiation with zero-tape loop pruning (`stop_grad`) and $O(\sqrt{T})$ checkpointed backpropagation through time (BPTT); (2) semantic content addressing (`IrHash`) over a Copy-on-Write multiverse DAG (`universe`); (3) static interval verification, monotonic-cost E-Graph rewriting (`prove`), and bidirectional causal constraint solving coupled with multi-universe search (`solve`); and (4) deterministic execution across five compilation targets (`cpu`, first-party zero-dependency native `jit`, WebAssembly/WASI `jit`, WGSL `gpu`, and GLSL `gpu`) plus a zero-copy C ABI (`entelechy-ffi`).

---

## 1. System Architecture

Entelechy is structured as a strict six-layer acyclic crate hierarchy enforced by workspace tests:

```text
Layer 6  Interface Layer   CLI · Player · Runner · Creation Protocol / MCP · Export · C ABI · Bridges
Layer 5  Graph Runtime     Typed port wiring · Explicit <~ feedback · Checkpointed BPTT · Causal Solver
Layer 4  Kernel Runtime    Versioned registry · Capability enforcement · Atomic frame-boundary hot-swap
Layer 3  Entelechy IR      Typed SSA · Adjoint VJP pass · Interval prover · E-Graph · Semantic IrHash
Layer 2  Capability ABI    Explicit `requires` grants · Opaque Field handles · Bounded memory & work
Layer 1  Host Core         Memory allocation · Compute dispatch · Devices · Files · Clocks · Budgets
```

### Structural Invariants

- **Layer isolation and dependency discipline.** `core` depends exclusively on `core`; `frontend` depends on `core`; each backend (`cpu`, `jit`, `gpu`) depends exclusively on `core`; only `interface` bridges multiple layers. All of `core`, `frontend`, the `cpu` reference backend, and the `jit` backend carry **zero external crate dependencies**. `unsafe` Rust is restricted solely to `entelechy-jit` (invoking emitted machine code), `entelechy-ffi` (marshaling raw C pointers), and two isolated native `wgpu` opt-ins inside `#![deny(unsafe_code)]` `entelechy-gpu` (hardware ray queries and disk pipeline caches).
- **Unified numerical substrate.** Images, PCM audio, triangle meshes, signed distance fields, skeletal rigs, physics state, neural weights, and virtual-machine memory share one storage and lifetime model: a [`Typed Field`](docs/TYPED-FIELD-ARCHITECTURE.md) parameterized by `(Schema, Domain, Residency)`. Kernels execute in six pure/structured modes: pointwise `Map`, named `Multi-Output`, associative `Reduce` (`merge`), sequential `Scan`, deterministic atomic `Scatter`, and off-frame `Async` ([`examples/modes`](examples/modes/README.md)).
- **Atomic hot-swap.** Replacing a Kernel or Graph compiles, type-checks, capability-checks, and prepares the candidate beside the active graph, then commits atomically at the frame boundary. Rejected candidates report exact `file:line:column` diagnostics without mutating committed `<~` state.

---

## 2. Core Technical Mechanisms

### 2.1 Differentiable World IR & Checkpointed BPTT

Automatic differentiation is implemented as a pure `IR -> Adjoint IR` transformation rather than a host-level tape interpreter. The synthesized Vector-Jacobian Product (VJP) module is validated and compiled through the exact same backends (`cpu`, `jit`, `gpu`) as forward Kernels:

- **In-graph and protocol AD.** Scenes declare first-class reverse-mode nodes (`node g: grad { of <- loss; wrt <- weights; }`) for 60+ FPS on-device optimization, while external agents query exact scalar/Field gradients via `op: "grad"`. Random gather ops (`at`, `at_linear`, `part`) lower to deterministic power-of-two fixed-point `Rows<IVec4>` scatter accumulators so CPU, JIT, and GPU gradients agree closely across hardware.
- **Zero-tape gradient barriers (`stop_grad`).** `stop_grad(x: T) -> T` is a polymorphic identity in forward execution with zero codegen overhead on every backend and $\partial/\partial x = 0$ in reverse mode. Reverse activity analysis prunes forward loops isolated behind `stop_grad`, emitting zero tape storage and zero reverse loops—enabling zero-tape implicit raymarch differentiation and Straight-Through Estimators.
- **Checkpointed multi-frame BPTT & differentiable contacts.** `grad` and `solve` differentiate through stateful `<~` temporal loops over $T \in [1, 4096]$ steps using $O(\sqrt{T})$ Griewank state checkpointing without mutating committed session state. Continuous-time time-of-impact (TOI) plane bounces—whose analytical splitting automatically produces exact Saltation gradients—together with smooth softplus barriers, $C^2$ IPC log-barriers, and regularized Coulomb friction live purely as Layer 2 `.ent` atoms in [`packages/physics.entpkg`](packages/physics.entpkg/README.md).

### 2.2 Content-Addressed Multiverse Runtime

Every validated Kernel module is assigned a canonical, alpha-invariant SHA-256 semantic digest (`IrHash`). The session runtime maintains a persistent multiverse DAG (`op: "universe"`):

- Each `UniverseNode` captures active `Arc<KernelVersion>` laws, parameter overrides, frame/clock metadata, and committed `<~` Field handles retained strictly by Host reference count—incurring **zero Field copies and zero GPU-to-CPU readbacks**.
- Operations `fork`, `checkout`, `step`, `diff` (reporting semantic `IrHash` deltas, alpha-equivalent republishes, parameter changes, and Copy-on-Write shared bytes), `merge`, and `drop` (mark-and-sweep handle GC) enable parallel multi-timeline exploration inside a single runtime process.

### 2.3 Static Verification, E-Graph Rewriting & Hybrid Constraint Solving

- **Proof-carrying laws (`op: "prove"`).** Interval abstract interpretation over Entelechy IR certifies division-by-zero freedom (`no_div_zero`), finite output bounds (`finite_output`), user-supplied algebraic/conservation invariants (`invariants`), and formal equivalence between Kernel versions (`action: "equivalent"`). An equality-saturation pass (`action: "optimize"`) rewrites IR under strict monotonic DAG-cost gating before optional atomic hot-swap.
- **Causal DAG synthesis & Multiverse × Adjoint solving (`op: "solve"`).** Given declarative bidirectional constraints (`==`, `<=`, `>=`) over parameters and live scene probes (`output(name[.field][@idx])`), the solver applies Dulmage–Mendelsohn bipartite matching and Tarjan SCC decomposition to synthesize a directed causal execution plan, solving coupled nonlinear blocks via projected Augmented-Lagrangian Levenberg–Marquardt backed by reverse-mode AD / BPTT.
- **Global-local hybrid search.** Supplying `universes`, `bounds`, `seeds`, `branches`, or `minimize` activates a two-stage funnel: (1) deterministic Halton low-discrepancy generation (and/or existing multiverse branches carrying distinct `.ent` laws and `<~` states) screened by cheap primal probes with farthest-point basin diversity preservation; (2) exact AD/BPTT local refinement on survivors, lexicographic ranking by feasibility and `minimize` objective, optional zero-copy branch retention (`keep_branches`), and atomic CoW merge (`apply: true`) of the winning law and parameters onto `HEAD`.

### 2.4 Neuro-Symbolic Unified Execution

Because neural parameters, spatial hash tables, 3D Gaussian primitives, and Adam optimizer moments are ordinary typed Fields (`Rows<Float>`, `Rows<Vec2>`, `Rows<Gaussian3D>`), symbolic geometry/physics Kernels and learned neural modules execute in the same frame graph over shared device memory ([`packages/neural.entpkg`](packages/neural.entpkg/README.md), [`examples/neuro-symbolic`](examples/neuro-symbolic/README.md)). No external Python interpreter, tensor runtime, or PCIe host synchronization is required.

---

## 3. Programming Model

A complete Entelechy project consists solely of three declarative text document types:

### Kernel Specification (`.ent`)

Pure, strongly typed computation with explicit capability declarations (`requires`):

```text
// kernels/implicit_hit.ent
kernel ray.implicit_hit@1 {
    requires { field.read; field.write; }
    input dirs: Rows<Vec3>;
    param radius: Float = 1.0;
    output depth: Rows<Float>;
    fn sd_sphere(p: Vec3, r: Float) -> Float {
        return length(p - vec3(0.0, 0.0, 3.0)) - r;
    }
    compute {
        let rd = normalize(sample(dirs));
        let t_star = stop_grad(loop 48 with t = 0.0 until t > 10.0 {
            let d = sd_sphere(rd * t, radius);
            if d < 1.0e-5 { t } else { t + d }
        });
        let hit = rd * t_star;
        let n = normalize(hit - vec3(0.0, 0.0, 3.0));
        return t_star - sd_sphere(hit, radius) / dot(n, rd);
    }
}
```

### Graph Composition (`.esn`)

Nodes bind versioned `KernelID`s, wire typed ports (`<-`), carry explicit temporal feedback (`<~`), and instantiate in-graph `grad` nodes:

```text
// scene.esn
use "../../packages/neural.entpkg";
use "kernels/";

node params_prev: neural.adam_weights@1 { state <~ adam.result from adam0.result; }
node loss_prev:   diff_light.loss@1     { target <- target.result; params <- params_prev.result; }
node grads:       grad                  { of <- loss_prev.result; wrt <- params_prev.result; }
node adam:        neural.adam_step@1    { state <~ adam.result from adam0.result; grads <- grads.result; lr = 0.14; }

output result <- view.result;
```

### Verification Replay (`.replay`)

Declarative input scripts assert exact pixels or typed Field elements across `cpu`, `jit`, and `gpu` without recompiling Rust:

```text
# tests/differentiable.replay
scene differentiable.esn
frame 8
expect step2.result[0].position = 1.6 0.6988 0.001
expect step2.result[0].velocity = 2.0 -0.1390 0.001
```

---

## 4. Programmatic Control Interface (Creation Protocol & MCP)

External tools and AI agents interact with a live session through one schema-validated wire contract over stdio JSON-Lines (`entelechy serve`), TCP/WebSocket (`entelechy player --serve`), native **Model Context Protocol** (`entelechy mcp`), or in-process C calls (`entelechy_request`):

- **Access & resource control.** Execution is bounded by granted capabilities (`--grant`), explicit filesystem allowances (`--allow`), Host memory budgets (`--memory`), and per-element work limits (`--work`).
- **Observability & shared focus.** Callers inspect numerical summaries (`read`), trace per-element execution (`trace`), profile per-node GPU/CPU timings (`evaluate { measure: true }`), capture viewport frames (`frame`), and exchange viewport coordinates, pixel/Field probes, and overlay reticles (`attention`).
- **Verification & inverse solving over the wire:**

```json
{"op":"prove","action":"kernel","kernel":"ns.energy_transfer@1","invariants":["out.core + out.aura == prev.core + prev.aura"]}
```

```json
{"op":"solve","constraints":["output(pos.x) == -0.5","output(pos.y) == 1.4"],"free":["launch_vx","launch_vy"],"bounds":{"launch_vx":[0,12],"launch_vy":[-4,2.5]},"minimize":"launch_vx^2 + launch_vy^2","universes":16,"refine":5,"steps":60,"from_initial":true,"keep_branches":true,"apply":true}
```

The authoritative operation table and syntax reference are generated directly from the runtime implementation: [`docs/PROTOCOL.md`](docs/PROTOCOL.md) and [`docs/REFERENCE.md`](docs/REFERENCE.md).

---

## 5. Backends, Export & Interoperability

| Target | Implementation | Characteristics |
| --- | --- | --- |
| `cpu` | `entelechy-cpu` | Zero-dependency reference interpreter; authoritative bit-level specification |
| `jit` (native) | `entelechy-jit` (first-party) | Zero-dependency native machine code (AArch64 NEON, x86-64 AVX2/SSE4.1) matching `cpu` bit-for-bit |
| `jit` (WebAssembly) | `entelechy-jit` (WASM) | Browser and WASI execution matching `cpu` bit-for-bit |
| `gpu` (WGSL) | `entelechy-gpu` (`wgpu`) | Metal, Vulkan, DirectX 12, and WebGPU compute shaders; persistent device residency |
| `gpu` (GLSL) | `entelechy-gpu` | WebGL fallback compute/fragment emission from the same IR |

- **Standalone bundles and application export.** `entelechy export <scene.esn|scene.bundle> --out <target>` compiles validated IR, lowered graphs, baked Fields, subsetted font contours, and persistent save slots into binary `.bundle` archives, single-file offline `.html` pages, standalone desktop executables (`.app`, `.exe`, `.bin`), and mobile Xcode/NDK projects (`.ios`, `.android`).
- **Asset interchange.** `entelechy import` and `entelechy export` convert glTF/GLB meshes and skinned rigs, WAV/MIDI audio, SVG paths, and OpenType/WOFF fonts to and from typed Fields ([`docs/USAGE.md`](docs/USAGE.md)).
- **Embeddable C ABI & external bridges.** [`entelechy-ffi`](crates/interface/ffi/include/entelechy.h) compiles to `libentelechy_ffi.a` / `.so` / `.dylib` (and supports `--no-default-features` for minimal bundle-only playback), allowing C, C++, Zig, Swift, C#, Python, external game engines, robotics loops, and edge Linux/ARM64 hosts to evaluate compiled scenes and read typed Fields in place without copying ([C](bridges/c/README.md) · [Blender](bridges/blender/README.md) · [Godot](bridges/godot/README.md) · [Web](bridges/web/README.md) · [iOS](bridges/ios/README.md) · [Android](bridges/android/README.md)).

---

## 6. Install, Build & Quick Start

### Option A — Install via Cargo (`crates.io`)

Install the CLI and live native GPU Player directly from [crates.io](https://crates.io/crates/entelechy) (all 20 official standard `.entpkg` atom packages are embedded via `entelechy-std-packages`, requiring zero manual `ENTELECHY_PACKAGES` setup):

```sh
cargo install entelechy entelechy-player
# Optional asset interchange & standalone exporter tools:
cargo install entelechy-import entelechy-export
```

### Option B — Prebuilt Release Binaries

Download precompiled archives from [GitHub Releases](https://github.com/Fynn-3D/entelechy/releases) or [entelechy.run/download](https://entelechy.run/download) for **macOS (Apple Silicon)**, **Windows (x86_64)**, **Linux (x86_64)**, **Web / WebGPU**, and **WASI**. Every platform archive ships with the compiled binaries, all 20 official `packages/`, offline `docs/` (`REFERENCE.md`, `PROTOCOL.md`, `USAGE.md`, `DOCUMENTS.md`), and unified `SHA256SUMS.txt`.

### Option C — Build from Source

Requires Rust 1.93 or later. `cargo build --release` writes `entelechy`, `entelechy-player`, `entelechy-import`, and `entelechy-export` to `target/release/`:

```sh
cargo build --release
```

### Quick Start

```sh
entelechy new hello                                          # scaffold .ent, .esn and .replay
entelechy player hello/scene.esn                             # run interactively with live hot-swap
entelechy mcp                                                # start native MCP server
entelechy replay hello/tests/hello.replay                    # verify deterministically across backends
entelechy run examples/trajectory/scene.esn --out traj.png   # evaluate one frame to file
entelechy export examples/voxel/scene.esn --out voxel.html   # export self-contained offline HTML
entelechy export examples/voxel/scene.esn --out Voxel.app    # export standalone desktop bundle
entelechy help                                               # print live syntax, builtins & protocol
```

---

## 7. Standard Packages & Reference Programs

### Official Packages ([`packages/`](packages/README.md))

Reusable primitive domains are packaged as `.entpkg` modules outside the Host, layered acyclicly, tested across backends, and embedded directly into `entelechy` and `entelechy-player` via `entelechy-std-packages` (setting `ENTELECHY_PACKAGES` still takes precedence for local overrides or extra packages). Higher-level composed packages (such as 3A PBR sky/weather rendering, eroded terrain, and 3D GPU pyro fluids) live in the [`entpkg`](https://github.com/entpkg) organization.

| Layer | Packages |
| --- | --- |
| **Foundation** | [`random`](packages/random.entpkg/README.md) · [`geometry`](packages/geometry.entpkg/README.md) · [`parallel`](packages/parallel.entpkg/README.md) · [`signal`](packages/signal.entpkg/README.md) · [`navigation`](packages/navigation.entpkg/README.md) · [`neural`](packages/neural.entpkg/README.md) |
| **Graphics** | [`image`](packages/image.entpkg/README.md) · [`raster`](packages/raster.entpkg/README.md) · [`voxel`](packages/voxel.entpkg/README.md) · [`vector`](packages/vector.entpkg/README.md) · [`mesh`](packages/mesh.entpkg/README.md) · [`terrain`](packages/terrain.entpkg/README.md) · [`texture`](packages/texture.entpkg/README.md) |
| **Media** | [`audio`](packages/audio.entpkg/README.md) · [`music`](packages/music.entpkg/README.md) |
| **Simulation** | [`physics`](packages/physics.entpkg/README.md) · [`animation`](packages/animation.entpkg/README.md) |
| **Interaction** | [`text`](packages/text.entpkg/README.md) · [`ui`](packages/ui.entpkg/README.md) · [`controls`](packages/controls.entpkg/README.md) |

### Reference Programs ([`examples/`](examples/README.md))

In-repo minimal reference scenes verified across backends (for larger standalone 3D showcases and live interactive worlds, see [`Fynn-3D/entelechy_demo`](https://github.com/Fynn-3D/entelechy_demo)):

| Category | Examples |
| --- | --- |
| **Differentiable & Neuro-Symbolic** | [`differentiable`](examples/differentiable/README.md) (GPU inverse rendering), [`trajectory`](examples/trajectory/README.md) (60-frame BPTT), [`neuro-symbolic`](examples/neuro-symbolic/README.md) (CSG + Instant-NGP + 3DGS), [`neural-live`](examples/neural-live/README.md), [`neural`](examples/neural/README.md), [`genesis`](examples/genesis/README.md), [`cube-puzzle`](examples/cube-puzzle/README.md) |
| **Rendering & Geometry** | [`path`](examples/path/README.md), [`showcase`](examples/showcase/README.md), [`mesh`](examples/mesh/README.md), [`culled`](examples/culled/README.md), [`surface`](examples/surface/README.md), [`nebula`](examples/nebula/README.md), [`vector`](examples/vector/README.md), [`logo`](examples/logo/README.md) (self-bootstrapped mark & blueprint) |
| **Simulation** | [`physics`](examples/physics/README.md), [`fluid`](examples/fluid/README.md), [`swarm`](examples/swarm/README.md), [`collapse`](examples/collapse/README.md) |
| **Audio & Animation** | [`sound`](examples/sound/README.md), [`animation`](examples/animation/README.md) |
| **Interactive Systems & VMs** | [`voxel`](examples/voxel/README.md), [`slg`](examples/slg/README.md), [`arcade`](examples/arcade/README.md), [`ui`](examples/ui/README.md), [`machines`](examples/machines/README.md) (CHIP-8 & ARM7TDMI Thumb) |

---

## 8. Documentation Index

| Topic | Document |
| --- | --- |
| Architectural boundaries and roadmap | [CORE-ARCHITECTURE.md](CORE-ARCHITECTURE.md) · [ARCHITECTURE-PLAN.md](ARCHITECTURE-PLAN.md) |
| Unified resource model | [docs/TYPED-FIELD-ARCHITECTURE.md](docs/TYPED-FIELD-ARCHITECTURE.md) |
| Language, scene, and runtime reference | [docs/REFERENCE.md](docs/REFERENCE.md) · [docs/DOCUMENTS.md](docs/DOCUMENTS.md) |
| Wire protocol and CLI usage | [docs/PROTOCOL.md](docs/PROTOCOL.md) · [docs/USAGE.md](docs/USAGE.md) · [docs/RIGS.md](docs/RIGS.md) |
| Design rationale and implementation map | [docs/DECISIONS.md](docs/DECISIONS.md) · [IMPLEMENTATION.md](IMPLEMENTATION.md) |
| Technical papers (frozen archival snapshots) | [papers/README.md](papers/README.md) · [Paper 1: Runtime](papers/01-entelechy-runtime/paper.md) ([DOI](https://doi.org/10.5281/zenodo.25037803)) · [Paper 2: PQ-EWP](papers/02-pq-ewp/paper.md) ([DOI](https://doi.org/10.5281/zenodo.25039166)) |
| Contribution and engineering contract | [AGENTS.md](AGENTS.md) · [PROCESS.md](PROCESS.md) |

## License

MIT. See [LICENSE](LICENSE).
