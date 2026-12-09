# Trajectory BPTT Observatory

A 60-frame nonlinear physics trajectory showcase demonstrating Entelechy's
$O(\sqrt{T})$ checkpointed multi-frame backpropagation through time (BPTT)
across `<~` state cycles (`op: "grad"` and `op: "solve"` with `steps: 60`).

- **Nonlinear `<~` law** (`kernels/physics.ent`): launches a kinetic probe from
  `(-5.2, 0.2)` through gravity, quadratic aerodynamic drag, and a swirling
  mid-canyon crosswind vortex (`traj.init@1` -> `traj.step@1`).
- **Live arc & observatory view** (`kernels/render.ent`): renders the full
  60-frame luminous arc, 10-frame milestone ticks, swirling vortex field,
  looping comet probe, floating landing beacon, and obsidian mirror reflection.

## Run & Solve Live

```sh
entelechy-player examples/trajectory/scene.esn
entelechy replay examples/trajectory/tests/trajectory.replay --backend gpu
```

Over Creation Protocol / MCP, move `(target_x, target_y)` anywhere and solve
exact launch velocities across 60 nonlinear physics frames in one call:

```json
{"op":"solve","constraints":["output(probe.x) == 4.0","output(probe.y) == 3.5"],"free":["launch_vx","launch_vy"],"steps":60,"from_initial":true,"apply":true}
```
