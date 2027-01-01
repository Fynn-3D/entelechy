# Entelechy

**A differentiable, content-addressed, proof-carrying Rust live engine built for AI agents and interactive worlds.**

[Website](https://entelechy.run) · [Documentation](https://docs.entelechy.run/en/) · [Live Playground](https://play.entelechy.run) · [GitHub](https://github.com/Fynn-3D/entelechy)

## Install

```bash
cargo install entelechy entelechy-player
```

`entelechy` bundles all 20 official standard atom packages (`geometry`, `image`, `random`, `mesh`, `physics`, `terrain`, `audio`, `music`, `neural`, `ui`, `controls`, `text`, `raster`, `voxel`, `vector`, `texture`, `signal`, `animation`, `navigation`, `parallel`) out of the box—no `ENTELECHY_PACKAGES` setup required. Setting `ENTELECHY_PACKAGES` still takes precedence whenever you want local overrides or extra packages.

## Quick Start

```bash
# Check a scene graph and its .ent kernels
entelechy check scene.esn

# Run deterministic replay verification on JIT or GPU
entelechy replay tests/*.replay --backend gpu

# Start the live Creation Protocol server over stdio JSON-lines
entelechy serve scene.esn

# Start the native Model Context Protocol (MCP) server for AI coding agents
entelechy mcp

# Open an interactive native GPU viewport (requires `entelechy-player`)
entelechy-player scene.esn
```

## Key Capabilities

- **Live hot-swap with zero restarts**: Compile, type-check, and prepare `.ent` kernels and `.esn` scene graphs beside the running world, then commit atomically at the frame boundary.
- **Native GPU, JIT, CPU & WebAssembly**: One typed SSA IR lowered to WGSL (`wgpu`), first-party zero-dependency native JIT, reference CPU interpreter, and sub-1 MB single-file HTML/WebGPU exports.
- **Differentiable IR & causal solving**: Built-in reverse-mode automatic differentiation (`grad`), checkpointed BPTT through temporal `<~` loops, interval proof certificates (`prove`), and hybrid multiverse constraint solving (`solve`).
- **Post-quantum signed `.entpkg` & `.entc` capsules**: Pure safe-Rust NIST FIPS 202/204/205 verification and zero-copy multiverse DAG branching (`universe`).

## License

MIT — see [LICENSE](https://github.com/Fynn-3D/entelechy/blob/main/LICENSE).
