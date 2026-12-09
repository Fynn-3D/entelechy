# Living Inverse Light Studio (`differentiable`)

Real-time 60+ FPS inverse rendering driven purely by Entelechy's native `.esn`
reverse-mode differentiation node (`node grads: grad { of <- loss_prev.result;
wrt <- params_prev.result; }`).

## What it proves

- **Zero hand-written backprop**: `kernels/shade.ent` defines a physically-based
  3D studio raytracer (analytical sphere/floor intersections, soft shadows,
  specular lobes, Fresnel rim lighting, multi-light RGB decoding). `scene.esn`
  differentiates the entire forward lighting law automatically on CPU, JIT, and
  GPU.
- **100% GPU-resident closed loop**: forward loss (`diff_light.loss@1`) ->
  auto-synthesized reverse-mode VJP (`node grads: grad`) -> Adam update
  (`neural.adam_step@1`) -> live 3D studio render (`diff_light.render@1`) execute
  inside one `<~` frame with zero CPU readback.
- **Interactive inverse solving**:
  - Keys `1`, `2`, `3`: switch target studio lighting moods (Golden Hour, Cyber
    Neon Split, Emerald Gallery)
  - Drag mouse: steer a custom specular target hotspot live on the 3D scene
  - Key `R`: scramble lights back to initial dim state

## Run

```sh
entelechy-player examples/differentiable/scene.esn
entelechy replay examples/differentiable/tests/differentiable.replay
```
