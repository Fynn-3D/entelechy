# neural

A GPU-resident neuro-symbolic implicit sculpture powered by
[`packages/neural.entpkg`](../../packages/neural.entpkg/README.md).

`neural_demo.weights@1` builds a 404-float `Rows<Float>` weight Field for a
`3 -> 16 -> 16 -> 4` SIREN MLP (which can be swapped cleanly for an externally
trained `.field` checkpoint or a live `<~` training loop). `neural_demo.render@1`
evaluates `siren_eval3_16_4` completely in registers inside a sphere-traced PBR
ray-marcher, sculpting a hybrid symbolic + neural signed distance surface with
analytic tetrahedron normals, 3-point studio lighting, and neural iridescence.
Drag the pointer in `entelechy-player` to orbit the sculpture live.

## Run

```sh
entelechy-player examples/neural/scene.esn
```

## Verify

```sh
entelechy replay examples/neural/tests/neural.replay --backend cpu
entelechy replay examples/neural/tests/neural.replay --backend jit
entelechy replay examples/neural/tests/neural.replay --backend gpu
```
