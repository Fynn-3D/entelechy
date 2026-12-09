# Neuro-Symbolic World

One `.esn` graph unifying symbolic geometry/conservation laws, a live-trained
GPU-resident Instant-NGP spatial hash grid, and depth-occluded 3D Gaussian
Splats over one shared Typed Field memory with zero PCIe readback:

- **Symbolic skeleton** (`kernels/symbolic.ent`): analytical CSG sculpture and
  pedestal + exact energy-conserving `ns.energy_transfer@1` (provable via
  `op: "prove"`).
- **Neural flesh** (`kernels/neural_field.ent`): 4-level Instant-NGP hash grid
  (`Rows<Vec2>` via `neural.entpkg`) live-trained every frame inside `<~` using
  Entelechy's native `.esn` reverse-mode `node hg_grads: grad` and
  `neural.adam_step@1` with zero hand-written derivatives.
- **3D Gaussian Splatting aura**: 96 tangentially aligned luminous anisotropic
  stardust splats projected by `neural.splat_project@1` and occluded against
  the ray-marched symbolic depth buffer by `neural.splat_composite@1`.

## Run

```sh
entelechy-player examples/neuro-symbolic/scene.esn
entelechy replay examples/neuro-symbolic/tests/neuro_symbolic.replay --backend gpu
```
