# neural

Neural network primitives over Typed Fields, pure `.ent` with zero Host
extensions and deterministic bit behavior across CPU, JIT, and GPU:

- **`kernels/activation.ent`**: elementwise activations (`relu`, `leaky_relu`,
  `sigmoid_act`, `silu`, `gelu`, `softplus`, `siren_act`, `neural_activate`).
- **`kernels/encoding.ent`**: Fourier harmonic positional encodings
  (`fourier_freq`, `fourier_sin`, `fourier_cos`, `fourier_feature3`) and the
  batched `neural.encode_fourier@1` Kernel.
- **`kernels/layer.ent`**: general batched Kernels (`neural.linear@1` with
  4-wide `Vec4` FMA, 128-bit packed `neural.pack_vec4@1` + `neural.linear_vec4@1`
  for 256–512+ wide hidden layers, workgroup-tiled `neural.linear_tiled@1`
  (`group 256`), `neural.layer_norm@1`, `neural.rms_norm@1`, `neural.softmax@1`,
  `neural.siren_grid@1`) plus register-resident SIREN coordinate MLP evaluators
  (`siren_eval3_16_1`, `siren_eval3_16_4`) for real-time neural implicit
  surfaces, textures, and policies.
- **`kernels/train.ent`**: online GPU-resident Adam optimizer primitives
  (`NeuralAdam`, `adam_update`, `neural.adam_init@1`, `neural.adam_step@1`,
  `neural.adam_weights@1`) for live `<~` training loops.
- **`kernels/hashgrid.ent`**: multi-resolution Instant-NGP spatial hash grid
  encoding (`HashFeat8`, `hashgrid_index`, `hashgrid_sample_level`,
  `hashgrid_eval4`, `hashgrid_mlp_8_16_1`, `neural.hashgrid_encode@1`),
  natively differentiable through `grad` back into hashed lattice entries.
- **`kernels/splat.ent`** & **`kernels/splat_tiled.ent`** + **`graphs/splat_tiled.esn`**:
  3D Gaussian Splatting primitives (`Gaussian3D`, `ProjectedSplat`, `project_gaussian`,
  `eval_splat_alpha`, `splat_depth_key`, `neural.splat_project@1`,
  `neural.splat_composite@1`) matching `entelechy-import <scene.ply>`, plus a
  full tile-binned GPU rasterization pipeline (`splat_tiled.esn`, configurable
  16×16 or 32×32 tiles, built on `parallel.entpkg` compaction, stable radix sort,
  zero-atomic binary-search tile ranges, and coalesced `splat_gather_sorted@1`)
  with frustum/opacity culling and depth-aware symbolic early exit scaling to
  100K+ splats at 60+ FPS on GPU.
- **`kernels/policy.ent`**: low-rank weight adapters (`neural.lora_apply@1`),
  scaled dot-product self-attention (`neural.attention@1`), and
  register-resident real-time control policy MLPs (`policy_mlp_4_16_2`,
  `neural.policy_eval4_2@1`).

## Usage

```text
use "neural.entpkg";
```

## Testing

```sh
entelechy replay packages/neural.entpkg/tests/neural.replay --backend jit
entelechy replay packages/neural.entpkg/tests/neural.replay --backend gpu
```
