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

## Usage

```text
use "neural.entpkg";
```

## Testing

```sh
entelechy replay packages/neural.entpkg/tests/neural.replay --backend jit
entelechy replay packages/neural.entpkg/tests/neural.replay --backend gpu
```
