# neural-live

A living, online-learning 3D neural world powered by
[`packages/neural.entpkg`](../../packages/neural.entpkg/README.md) with zero
Python, zero offline checkpoints, and zero Host extensions.

On Frame 0, a 289-parameter Fourier-encoded MLP (`10 -> 24 -> 1`) starts
completely untrained as flat primordial mist. Every frame at 60+ FPS,
`neural_live.grads@1` scatters exact analytic MSE backpropagation gradients
across 256 spatial anchors, and `neural.adam_step@1` updates the weights live
inside `<~` while `neural_live.render@1` ray-marches the emerging 3D neural
archipelago with cut-away geological sides, soft sun shadows, topographic
isolines, and a real-time loss convergence sparkline HUD.

## Controls

- **Left-drag** on the 3D island: sculpt glowing golden mountain peaks live.
- **Right-drag** (or hold `2` + drag): carve deep bioluminescent lagoons.
- **`R`**: reset target back to the volcanic crescent archipelago.
- **`C`**: flatten target to a blank ocean canvas.

## Run

```sh
entelechy-player examples/neural-live/scene.esn
```

## Verify

```sh
entelechy replay examples/neural-live/tests/neural_live.replay --backend cpu
entelechy replay examples/neural-live/tests/neural_live.replay --backend jit
entelechy replay examples/neural-live/tests/neural_live.replay --backend gpu
```
