<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/entelechy-logo-dark.png">
    <img src="docs/media/entelechy-logo-light.png" alt="Entelechy: a solar-amber seed grows one node, then two, then three, then the ten thousand above an invariant horizon" width="520">
  </picture>
</p>

<h3 align="center">Where worlds awaken, and capability grows itself.</h3>

<p align="center">
A differentiable, proof-carrying, multiverse runtime where worlds, tools and machines are written as pure typed laws,<br>
composed as live graphs, evolved by gradients and parallel realities while running, and carried anywhere.
</p>

<p align="center">
  <a href="https://entelechy.run"><b>Website</b></a> ·
  <a href="https://play.entelechy.run"><b>Playground</b></a> ·
  <a href="https://docs.entelechy.run"><b>Documentation</b></a>
</p>

<p align="center">
  <a href="#beyond-forward-engines">Four dimensions</a> ·
  <a href="#how-a-world-becomes">How it works</a> ·
  <a href="#inhabit-what-you-create">MCP &amp; AI protocol</a> ·
  <a href="#one-ir-everywhere">Portability</a> ·
  <a href="#start">Start</a> ·
  <a href="packages/README.md">Packages</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/REFERENCE.md">Reference</a>
</p>

> **Host is the world.**  
> **Kernel is the law.**  
> **Graph is the structure.**  
> **AI is the creator.**

## Everything here was computed

<table>
  <tr>
    <td width="33%"><a href="examples/differentiable/README.md"><img src="docs/media/gallery-differentiable.jpg" alt="Living Inverse Light Studio"></a><br><sub><b>Inverse rendering, live on GPU.</b> Native <code>node grads: grad</code> solves 3D studio lighting at 60+ FPS with zero hand-written derivatives.</sub></td>
    <td width="33%"><a href="examples/trajectory/README.md"><img src="docs/media/gallery-trajectory.jpg" alt="60-Frame BPTT Trajectory Observatory"></a><br><sub><b>60-frame checkpointed BPTT.</b> Differentiating through drag and a swirling crosswind vortex to land dead-center in one <code>solve</code> call.</sub></td>
    <td width="33%"><a href="examples/neuro-symbolic/README.md"><img src="docs/media/gallery-neuro-symbolic.jpg" alt="Unified Neuro-Symbolic World"></a><br><sub><b>Neuro-symbolic in one Field.</b> Symbolic CSG, a provable conservation law, a live-trained Instant-NGP core and 3D Gaussian Splats sharing GPU memory.</sub></td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/showcase/README.md"><img src="docs/media/gallery-showcase.jpg" alt="A gamepad"></a><br><sub><b>A product shot,</b> modeled by signed distances and lit by physically based shading.</sub></td>
    <td width="33%"><a href="examples/path/README.md"><img src="docs/media/gallery-path.jpg" alt="A path-traced scene"></a><br><sub><b>Light, traced.</b> A progressive path tracer: samples and bounces are graph parameters.</sub></td>
    <td width="33%"><a href="examples/nebula/README.md"><img src="docs/media/gallery-nebula.jpg" alt="A nebula"></a><br><sub><b>A nebula from noise,</b> finished as film: glow, depth of field, grain.</sub></td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/README.md"><img src="docs/media/gallery-physics.jpg" alt="Boxes and balls"></a><br><sub><b>Rigid bodies &amp; differentiable contacts</b> that fall, stack, slide and bounce, stepped by the <code>physics</code> package.</sub></td>
    <td width="33%"><a href="examples/cube-puzzle/README.md"><img src="docs/media/gallery-cube-puzzle.jpg" alt="A cube puzzle"></a><br><sub><b>A network learns</b> how far a cube puzzle is scrambled, trained by gradient descent.</sub></td>
    <td width="33%"><a href="examples/voxel/README.md"><img src="docs/media/gallery-voxel.jpg" alt="A voxel editor"></a><br><sub><b>A voxel editor</b> over a <code>Volume&lt;Int&gt;</code>, ray-walked with undo, an axis compass and a toolbar.</sub></td>
  </tr>
</table>

Every pixel, gradient, collision, neural weight, waveform and widget above — [the logo at the top of this page included](examples/logo/README.md) — is computed by `.ent` Kernels, composed by `.esn` scenes, and verified by `.replay` scripts, none with a line of application Rust. The Host knows no light, no neural network, no rigid body, no editor. It knows memory, compute, devices, files, time and budgets.

## Beyond forward engines

Conventional engines separate rendering, differentiable simulation, formal verification, and AI tooling into incompatible stacks. Entelechy unifies four native dimensions over one minimal IR and one `Typed Field` substrate:

| Dimension | Traditional Engines | Entelechy |
| --- | --- | --- |
| **1. Differentiable World IR** | Forward-only black box; trial-and-error tuning | Native reverse-mode AD over the IR (`grad` nodes & ops), zero-tape `stop_grad(x: T) -> T` for implicit raymarch differentiation & STE, $O(\sqrt{T})$ checkpointed multi-frame BPTT across `<~` state, GPU-resident zero-copy training, and pure-`.ent` continuous-time TOI Saltation & IPC/Barrier contacts in [`physics`](packages/physics.entpkg/README.md) |
| **2. Content-Addressed Multiverse** | Single mutable timeline; heavy manual snapshots | Every Kernel law is identified by semantic `IrHash`; `universe` forks, steps, diffs and atomically merges parallel realities with zero-copy Copy-on-Write GPU state sharing |
| **3. Proof-Carrying & Constraint World** | Imperative one-way scripts; runtime failures | `prove` certifies no-div-zero, finite bounds, conservation invariants and monotonic E-Graph rewrites before execution; `solve` synthesizes bidirectional causal DAGs and couples **Multiverse exploration with Adjoint/BPTT refinement** to escape local traps, minimize live `output(...)` objectives, and race parallel `.ent` laws |
| **4. Neuro-Symbolic Unified Field** | PyTorch isolated from 60 FPS graphics, physics & audio | Symbolic CAD/physics Kernels, live-trained neural fields (Fourier MLPs, Instant-NGP hash grids, policies) and 3D Gaussian Splats share one GPU-resident `Typed Field` with zero PCIe readback and deterministic replay |

## How a world becomes

**A law (`.ent`).** A Kernel is a pure typed function, `Y = K(X, P, C)`. It reaches the machine only through explicit capabilities (`requires`) and supports zero-overhead gradient control (`stop_grad`) when differentiating through iterative solvers:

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
        // Zero-tape sphere trace forward; exact 1-step implicit derivative backward.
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

**A structure (`.esn`).** A scene wires versioned `KernelID`s through typed ports, carries temporal state explicitly through `<~`, composes subgraphs as nodes, and can wire reverse-mode `grad` directly inside the live frame:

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

**A proof (`.replay`).** A declarative replay feeds inputs, steps frames, and checks pixels or typed Field elements across backends with no native rebuild:

```text
# tests/differentiable.replay
scene differentiable.esn
frame 8
expect step2.result[0].position = 1.6 0.6988 0.001
expect step2.result[0].velocity = 2.0 -0.1390 0.001
```

**Evolution while running.** Edit a `.ent` law or `.esn` graph and the replacement is compiled, validated and prepared beside the living graph, then swapped atomically at the frame boundary. A broken mutation is refused at `file:line:column` and the running world keeps its momentum intact. In [`genesis`](examples/genesis/README.md), a running world writes a new `.ent` law through an explicit `to files` output, reads diagnostics back through `= checks`, and hot-swaps its own law of growth on the next frame.

## Inhabit what you create

Entelechy is built for AI and humans to inhabit the same living world through one open contract — native **MCP** (`entelechy mcp`), JSON lines over stdio/socket/WebSocket (`entelechy serve`), or the C ABI (`entelechy_request`). Any model, any agent, any CLI; identical authority and validation for all.

```sh
entelechy mcp                                  # native MCP server (zero-terminal full lifecycle)
entelechy player scene.esn --serve --listen 127.0.0.1:7788   # live 60 FPS window + protocol
```

```text
→ {"op":"attention","probe":true,"crop":64}
← {"ok":{"target":"click","at":[412,218],"probe":{"hex":"#FFB000",...},"crop":{...}}}

→ {"op":"prove","action":"kernel","kernel":"ns.energy_transfer@1","invariants":["out.core + out.aura == prev.core + prev.aura"]}
← {"ok":{"no_div_zero":"proved","finite_output":"proved","invariants":[{"verdict":"proved"}]}}

→ {"op":"solve","constraints":["output(pos.x) == -0.5","output(pos.y) == 1.4"],
   "free":["launch_vx","launch_vy"],"bounds":{"launch_vx":[0,12],"launch_vy":[-4,2.5]},
   "minimize":"launch_vx^2 + launch_vy^2","universes":16,"refine":5,
   "steps":60,"from_initial":true,"keep_branches":true,"apply":true}
← {"ok":{"status":"solved","used_adjoint":true,"multiverse":{"screened":16,"refined":5,"merged_into":"main",...}}}
```

The safe path is the powerful path:

- **Authority is granted.** A Kernel runs only with declared and granted capabilities; file reads and writes stay inside explicit allowances.
- **Every law is validated and provable first.** Compilation, capability checks, interval proofs and E-Graph equivalence run before anything touches the living world.
- **State commits only when truth is valid.** A frame's `<~` state and file outputs commit atomically only when evaluation succeeds whole.
- **Shared human–AI perception.** `frame` returns live pixels, `attention` shares live clicks, drags, probes and visual reticles on the Player viewport, `read` and `trace` inspect exact Field values, and `universe` lets agents explore and merge competing worlds without disturbing reality.

`entelechy help` renders the exact syntax and API directly from the compiler and protocol tables ([the same reference](docs/REFERENCE.md)); wire contracts live in [the protocol guide](docs/PROTOCOL.md).

## One IR, everywhere

Images, audio buffers, meshes, skeletons, signed distance fields, neural weights, UI layouts and virtual-machine memory share one representation: a **typed Field** (`Rows<T>`, `Grid<T>`, `Volume<T>`, `Image`), executed through element maps, named multi-outputs, `merge` reductions, `scan` over memory, atomic `scatter` and off-frame `async` nodes ([`modes`](examples/modes/README.md), [Typed Fields](docs/TYPED-FIELD-ARCHITECTURE.md)).

Every Kernel lowers to one backend-neutral IR and executes deterministically across five targets:

- **`cpu`** — the zero-dependency reference interpreter.
- **`jit`** — native machine code through Cranelift, and WebAssembly in browsers and under WASI, bit-identical to `cpu`.
- **`gpu`** — WGSL compute shaders via `wgpu` (Metal, Vulkan, DirectX 12, WebGPU) and GLSL (WebGL), keeping Fields resident on device across nodes, frames and training steps.

Because the entire core (`host`, `abi`, `ir`, `rules`, `kernel`, `graph`, `cpu`, `compiler`, `scene`) carries **zero external dependencies**, Entelechy travels cleanly from virtual worlds to physical devices:

- **Standalone distribution.** `entelechy export <scene.esn|scene.bundle> --out <target>` packs validated IR, lowered Graph, baked Fields, font contours and persistent save slots into a binary `.bundle`, a single offline `.html` page, a standalone desktop application (`.app`, `.exe`, `.bin`), or a mobile Xcode/NDK project (`.ios`, `.android`).
- **Embeddable C ABI (`entelechy-ffi`).** Static and dynamic libraries (`libentelechy_ffi.a` / `.so` / `.dylib`) expose [one C header](crates/interface/ffi/include/entelechy.h) so any C, C++, Zig, Swift, C#, Python, game engine, robotics controller or edge Linux/ARM64 device can evaluate compiled `.bundle` worlds and read typed Fields in place with zero copies ([C bridge](bridges/c/README.md)).
- **Asset & tool bridges.** `entelechy import` and `entelechy export` round-trip glTF/GLB meshes and skinned rigs, WAV/MIDI audio, SVG vectors and OpenType/WOFF fonts; open bridges connect [Blender](bridges/blender/README.md), [Godot](bridges/godot/README.md), [Web](bridges/web/README.md), [iOS](bridges/ios/README.md), [Android](bridges/android/README.md) and [C](bridges/c/README.md).

## Start

From source (Rust 1.93 or later), `cargo build --release` builds the workspace binaries in `target/release/`:

```sh
entelechy new hello                                          # scaffold Kernel, scene and replay test
entelechy player hello/scene.esn                             # open live; edit .ent/.esn while it runs
entelechy mcp                                                # start native MCP server for AI co-creation
entelechy replay hello/tests/hello.replay                    # verify frame by frame across backends
entelechy run examples/trajectory/scene.esn --out traj.png   # evaluate once and write an output
entelechy export examples/voxel/scene.esn --out voxel.html   # pack runtime + scene into one HTML page
entelechy export examples/voxel/scene.esn --out Voxel.app    # pack runner + scene into a standalone app
entelechy help                                               # inspect syntax, builtins and protocol live
```

See [Usage](docs/USAGE.md) for all commands, profiling, replay assertions, import/export formats and server flags.

## Capabilities grow as packages

The Host stays boring, stable and small; the language stays quiet. Reusable domains live in [`packages/`](packages/README.md). Each `.entpkg` bundles pure functions, versioned Kernels, subgraph presets and cross-backend replay proofs:

| Layer | Packages |
| --- | --- |
| **Foundation** | [`random`](packages/random.entpkg/README.md) · [`geometry`](packages/geometry.entpkg/README.md) · [`parallel`](packages/parallel.entpkg/README.md) · [`signal`](packages/signal.entpkg/README.md) · [`navigation`](packages/navigation.entpkg/README.md) · [`neural`](packages/neural.entpkg/README.md) |
| **Graphics** | [`image`](packages/image.entpkg/README.md) · [`raster`](packages/raster.entpkg/README.md) · [`voxel`](packages/voxel.entpkg/README.md) · [`vector`](packages/vector.entpkg/README.md) · [`mesh`](packages/mesh.entpkg/README.md) · [`terrain`](packages/terrain.entpkg/README.md) · [`texture`](packages/texture.entpkg/README.md) |
| **Media** | [`audio`](packages/audio.entpkg/README.md) · [`music`](packages/music.entpkg/README.md) |
| **Simulation** | [`physics`](packages/physics.entpkg/README.md) · [`animation`](packages/animation.entpkg/README.md) |
| **Interaction** | [`text`](packages/text.entpkg/README.md) · [`ui`](packages/ui.entpkg/README.md) · [`controls`](packages/controls.entpkg/README.md) |

## What runs on it

| Domain | Programs in [`examples/`](examples/README.md) |
| --- | --- |
| **Differentiable & Neuro-Symbolic** | [live GPU inverse rendering](examples/differentiable/README.md), [60-frame BPTT trajectory observatory](examples/trajectory/README.md), [unified neuro-symbolic CSG + Instant-NGP + 3DGS world](examples/neuro-symbolic/README.md), [online 60 FPS neural sculpting](examples/neural-live/README.md), [SIREN implicit sculpture](examples/neural/README.md), [self-rewriting `.ent` world](examples/genesis/README.md), [gradient-trained cube puzzle](examples/cube-puzzle/README.md) |
| **Rendering** | [path tracing](examples/path/README.md), [signed-distance PBR](examples/showcase/README.md), [software & native rasterization](examples/mesh/README.md), [ten million culled triangles](examples/culled/README.md), [marching surfaces](examples/surface/README.md), [nebula & film look](examples/nebula/README.md), [vector art](examples/vector/README.md), [constructed logo & blueprint](examples/logo/README.md) |
| **Simulation** | [a million bodies & spatial hashing](examples/swarm/README.md), [Navier-Stokes smoke](examples/fluid/README.md), [rigid bodies & differentiable contacts](examples/physics/README.md), [wave function collapse](examples/collapse/README.md) |
| **Sound** | [synthesizer, FFT spectrum, plucked strings, drum sampler, MIDI & procedural score](examples/sound/README.md) |
| **Rigs** | [glTF and Blender skeletons posed, blended, aimed and walked](examples/animation/README.md) |
| **Games, editors & machines** | [voxel editor & lit crypt](examples/voxel/README.md), [turn-based tactics](examples/slg/README.md), [falling blocks & snake](examples/arcade/README.md), [settings & HUD](examples/ui/README.md), [CHIP-8 & ARM7TDMI Thumb cores](examples/machines/README.md) |

## How it is built

```text
Host Core        memory, devices, files, time, budgets
Capability ABI   declared capabilities, opaque handles
Entelechy IR     typed SSA, adjoint VJP, interval proofs, E-Graph, IrHash
Kernel Runtime   prepare, validate, atomic hot-swap
Graph Runtime    composition by KernelID, <~ state, BPTT, causal constraint DAG
Interfaces       CLI, Player, Runner, MCP & Creation Protocol, Multiverse, export, C ABI, bridges
```

Rust in strict architectural layers enforced by tests: `core` depends on `core` alone, `frontend` on `core`, each backend on `core` alone, and only `interface` depends on everything. `core`, `frontend`, and `cpu` take zero external dependencies; `unsafe` is confined strictly to `entelechy-jit` (invoking generated machine code) and `entelechy-ffi` (reading C pointers at the FFI boundary). Verified continuously across native macOS (Apple Silicon / Metal), Cranelift JIT, WASI, WebAssembly, WebGPU and WebGL.

## Read further

| Question | Document |
| --- | --- |
| The architecture and its boundaries | [CORE-ARCHITECTURE](CORE-ARCHITECTURE.md), [ARCHITECTURE-PLAN](ARCHITECTURE-PLAN.md) |
| Why one resource | [Typed Fields](docs/TYPED-FIELD-ARCHITECTURE.md) |
| Reusable capability domains | [Packages](packages/README.md) |
| Whole runnable programs | [Examples](examples/README.md) |
| Everything a Kernel, a scene and an agent may write | [Reference](docs/REFERENCE.md) |
| How a Kernel or a scene is written | [Documents](docs/DOCUMENTS.md) |
| What an agent sends over the wire | [Protocol](docs/PROTOCOL.md) |
| Which command does what | [Usage](docs/USAGE.md) |
| How skeletons, weights and clips are stored | [Rigs](docs/RIGS.md) |
| Why it is this way | [Decisions](docs/DECISIONS.md) |
| Where the code and its evidence are | [Implementation](IMPLEMENTATION.md) |
| The rules for working on Entelechy | [AGENTS](AGENTS.md), [PROCESS](PROCESS.md) |

## License

MIT, see [LICENSE](LICENSE).

> **Keep the world stable.**  
> **Keep the laws replaceable.**  
> **Keep composition open.**  
> **Let capability grow.**
