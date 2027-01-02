# Implementation evidence

**Answers:** where the code is, and which test establishes each contract.

Every line points at code or a test; the test is the claim, this is the
index to it. Syntax is in [DOCUMENTS](docs/DOCUMENTS.md), the wire in
[PROTOCOL](docs/PROTOCOL.md), commands in [USAGE](docs/USAGE.md), reasons
in [DECISIONS](docs/DECISIONS.md).

## The four proofs

| Proof | Where it is exercised |
| --- | --- |
| `.ent` compiles | [compiler tests](crates/frontend/compiler/tests/compile.rs) |
| Kernel calls Host only through ABI | [scope tests](crates/core/abi/src/lib.rs), [denied execution](crates/backends/cpu/tests/execute.rs), [validator capability checks](crates/core/ir/src/validate.rs) |
| Kernel hot-swaps without restart | [hot swap tests](crates/core/kernel/tests/swap.rs), [a scene's change swapped whole](crates/interface/session/tests/integration/scene_change.rs), [session tests](crates/interface/entelechy/tests/cli/session.rs) |
| Graph references KernelID | [composition tests](crates/core/graph/tests/composition.rs), [example scene](examples/grayscale/scene.esn) |

## Layers

The crates sit by layer in `crates/core`, `crates/frontend`,
`crates/backends` and `crates/interface`. Layer direction, external
dependency discipline, and `unsafe` boundaries are enforced by
[layers](crates/interface/entelechy/tests/cli/layers.rs).

| Layer | Implementation | Evidence |
| --- | --- | --- |
| Host Core | [host](crates/core/host/src/lib.rs) (CoW refcounted handles, budgets, bounds); `.field` in [formats](crates/interface/formats/src/file.rs) | [host tests](crates/core/host/src/lib.rs), [pinned `.field` bytes](crates/interface/formats/tests/field_file.rs) |
| Capability ABI | [abi](crates/core/abi/src/lib.rs), [names](crates/core/abi/src/names.rs) | [capability set pinned to `ABI_VERSION`](crates/core/abi/tests/contract.rs) |
| Entelechy IR | [ir](crates/core/ir/src/lib.rs), [validate](crates/core/ir/src/validate.rs), [hash](crates/core/ir/src/hash.rs), [binary](crates/core/ir/src/binary.rs), [display](crates/core/ir/src/display.rs), [fuse](crates/core/ir/src/fuse.rs), [math](crates/core/ir/src/math.rs) (deterministic cross-platform `f32` transcendentals), [optimize](crates/core/ir/src/optimize/mod.rs), [adjoint](crates/core/ir/src/adjoint/mod.rs), [egraph](crates/core/ir/src/egraph/mod.rs), [proof](crates/core/ir/src/proof/mod.rs) | [fusion bit-identity](crates/backends/cpu/tests/fusion.rs), [binary round trip](crates/core/ir/src/binary.rs), [semantic hash](crates/core/ir/src/hash.rs), [JIT adjoint](crates/backends/jit/tests/adjoint.rs), [GPU adjoint](crates/backends/gpu/tests/adjoint.rs), [E-Graph & proof](crates/interface/session/tests/integration/egraph_and_proof.rs) |
| Kernel language | [language](crates/frontend/language/src/lib.rs), [parser](crates/frontend/language/src/parser.rs), [lexer](crates/frontend/language/src/lexer.rs), [scope](crates/frontend/language/src/scope.rs) | parser tests in place; [document scope](crates/interface/session/tests/integration/scope.rs) |
| Compiler | [compiler](crates/frontend/compiler/src/lib.rs), [lowering](crates/frontend/compiler/src/lower/), [help](crates/frontend/compiler/src/help.rs) | [compile](crates/frontend/compiler/tests/compile.rs), [surface lock](crates/frontend/compiler/tests/surface.rs), [help examples](crates/frontend/compiler/tests/help_examples.rs), [help signatures](crates/frontend/compiler/tests/help_signatures.rs) |
| File writes & self-writing laws | [writes](crates/interface/documents/src/writes.rs), [saves](crates/interface/session/src/session/saves.rs), [history](crates/interface/documents/src/history.rs), [store](crates/interface/documents/src/store.rs), [template](packages/text.entpkg/graphs/template.esn) | [writes](crates/interface/session/tests/integration/writes.rs), [bundle saves](crates/interface/session/tests/integration/bundle.rs), [runner saves](crates/interface/player/tests/runner.rs), [save replay](examples/data/tests/save.replay), [genesis](crates/interface/session/tests/integration/genesis.rs), [genesis replay](examples/genesis/tests/genesis.replay) |
| Shared rules | [rules](crates/core/rules/src/lib.rs), [`Backend`](crates/core/rules/src/backend.rs), [reduce](crates/core/rules/src/reduce.rs), [raster](crates/core/rules/src/raster.rs), [trace](crates/core/rules/src/trace.rs) | every backend's parity test |
| Reference backend | [cpu](crates/backends/cpu/src/lib.rs), [word code](crates/backends/cpu/src/eval/) | [execute](crates/backends/cpu/tests/execute.rs), [optimizer](crates/backends/cpu/tests/optimizer.rs) |
| JIT backend | [jit](crates/backends/jit/src/lib.rs), [native codegen](crates/backends/jit/src/native/mod.rs) (zero-dep AArch64 NEON & x86-64 AVX2/SSE4.1 across `Map`/`Reduce`/`Prefix`/`Scatter`, inline/vector transcendentals [vmath](crates/backends/jit/src/vmath.rs), Tier-2 specialization), [AOT object emitter](crates/backends/jit/src/native/object.rs), [WebAssembly emission](crates/backends/jit/src/wasm) (scalar + `v128` SIMD) | [native parity](crates/backends/jit/tests/native.rs), [AOT](crates/backends/jit/tests/aot.rs), [JIT parity](crates/backends/jit/tests/parity.rs), [matrix](crates/backends/jit/tests/matrix.rs), [WebAssembly in node](crates/interface/entelechy/tests/cli/wasm.rs) |
| GPU backend | [gpu](crates/backends/gpu/src/lib.rs), [WGSL](crates/backends/gpu/src/wgsl/mod.rs), [GLSL ES 3.00](crates/backends/gpu/src/glsl/mod.rs), [WebGL2](crates/backends/gpu/src/webgl.rs), [indirect](crates/backends/gpu/src/indirect.rs), [raster](crates/backends/gpu/src/raster.rs), [trace](crates/backends/gpu/src/trace.rs), [present](crates/backends/gpu/src/present.rs), [wait](crates/backends/gpu/src/wait.rs) | [parity](crates/backends/gpu/tests/parity.rs), [matrix](crates/backends/gpu/tests/matrix.rs), [shader names](crates/backends/gpu/tests/names.rs), [WebGL2](bridges/web/test.html) |
| Conformance matrix | [conformance](crates/backends/conformance/src/lib.rs) | [JIT matrix](crates/backends/jit/tests/matrix.rs), [GPU matrix](crates/backends/gpu/tests/matrix.rs) |
| Kernel Runtime | [runtime](crates/core/kernel/src/lib.rs), [prepared cache](crates/core/kernel/src/cache.rs), [placement](crates/core/kernel/src/placement.rs), [async](crates/core/kernel/src/later.rs), [clock](crates/core/kernel/src/clock.rs) | [hot swap](crates/core/kernel/tests/swap.rs), [pipeline dedup](crates/core/kernel/tests/dedup.rs), [placement](crates/core/kernel/tests/placement.rs), [async](crates/interface/session/tests/integration/later.rs), [mixed backends](crates/interface/session/tests/integration/mixed.rs) |
| Scene documents | [scene](crates/frontend/scene/src/lib.rs), [domain](crates/frontend/scene/src/domain.rs) | lowering tests in place, [scene surface lock](crates/frontend/scene/tests/surface.rs) |
| Graph Runtime | [graph](crates/core/graph/src/lib.rs), [evaluator](crates/core/graph/src/evaluate/mod.rs), [state](crates/core/graph/src/evaluate/state.rs), [domain](crates/core/graph/src/domain.rs), [adjoint](crates/core/graph/src/adjoint.rs), [adjoint expansion](crates/core/graph/src/adjoint_expand.rs), [constraint](crates/core/graph/src/constraint.rs) | [composition](crates/core/graph/tests/composition.rs), [compiler+graph](crates/interface/session/tests/integration/composition.rs), [GPU CoW & IrHash](crates/backends/gpu/tests/cow_and_hash.rs), [3-backend CoW](crates/interface/session/tests/integration/cow_and_hash.rs), [`grad` node](crates/interface/session/tests/integration/grad_node.rs), [differentiable replay](examples/differentiable/tests/differentiable.replay), [constraint tests](crates/core/graph/src/constraint.rs) |
| Documents & Formats | [documents](crates/interface/documents/src/lib.rs) ([scene](crates/interface/documents/src/scene.rs), [kernels](crates/interface/documents/src/kernels.rs), [ir_cache](crates/interface/documents/src/ir_cache.rs) (content-addressed IR, function-check, and replay verdict store with bounded disk eviction), [inputs](crates/interface/documents/src/inputs/mod.rs), [sources](crates/interface/documents/src/sources.rs), [catalog](crates/interface/documents/src/catalog.rs), [store](crates/interface/documents/src/store.rs)), [formats](crates/interface/formats/src/lib.rs) | [ir_cache tests](crates/interface/documents/src/ir_cache.rs), [layers](crates/interface/entelechy/tests/cli/layers.rs) |
| Post-Quantum crypto | [pq](crates/interface/pq/src/lib.rs) (zero-dep, `#![forbid(unsafe_code)]` SHAKE, ML-DSA-65, SLH-DSA-SHA2-128s/f) | [NIST ACVP KATs](crates/interface/pq/src/lib.rs), [layers](crates/interface/entelechy/tests/cli/layers.rs) |
| World capsules | [capsule](crates/interface/capsule/src/lib.rs) (zero-dep, zero-IO `.entc` v2, `.entpkg` v2 [pkg](crates/interface/capsule/src/pkg.rs), [proof](crates/interface/capsule/src/proof.rs), `SandboxPolicy`, `.entattest`) | [capsule tests](crates/interface/capsule/src/lib.rs), [layers](crates/interface/entelechy/tests/cli/layers.rs) |
| Session | [session](crates/interface/session/src/session.rs), [capsule](crates/interface/session/src/capsule/mod.rs) ([attest](crates/interface/session/src/capsule/attest.rs), [transport](crates/interface/session/src/capsule/transport.rs)), [multiverse](crates/interface/session/src/multiverse/mod.rs), [grad](crates/interface/session/src/session/grad.rs), [prove](crates/interface/session/src/session/prove.rs), [solve](crates/interface/session/src/session/solve.rs), [observe](crates/interface/session/src/observe.rs), [bench](crates/interface/session/src/bench.rs) | [session](crates/interface/entelechy/tests/cli/session.rs), [capsule tests](crates/interface/session/src/capsule/mod.rs), [multiverse](crates/interface/session/tests/integration/multiverse.rs), [bundle](crates/interface/session/tests/integration/bundle.rs) |
| Creation protocol & MCP | [protocol](crates/interface/protocol/src/lib.rs) ([inspect](crates/interface/protocol/src/inspect.rs), [create](crates/interface/protocol/src/create.rs), [trial](crates/interface/protocol/src/trial.rs), [run](crates/interface/protocol/src/run.rs), [fields](crates/interface/protocol/src/fields.rs), [grad](crates/interface/protocol/src/grad.rs), [universe](crates/interface/protocol/src/universe.rs), [prove](crates/interface/protocol/src/prove.rs), [solve](crates/interface/protocol/src/solve.rs), [wire](crates/interface/protocol/src/wire.rs), [transport](crates/interface/protocol/src/transport.rs), [websocket](crates/interface/protocol/src/websocket.rs), [mcp](crates/interface/protocol/src/mcp.rs)), [MCP host & 18-tool surface](crates/interface/entelechy/src/mcp_surface.rs) | [client](crates/interface/entelechy/tests/cli/protocol.rs), [protocol tests](crates/interface/protocol/src/lib.rs), [MCP stdio](crates/interface/entelechy/tests/cli/mcp.rs), [live agents](crates/interface/entelechy/tests/cli/agent.rs), [findings](crates/interface/entelechy/tests/findings/) |
| Command line | [entelechy](crates/interface/entelechy/src/main.rs), [commands](crates/interface/entelechy/src/commands.rs), [pq_cmd](crates/interface/entelechy/src/pq_cmd.rs), [replay](crates/interface/session/src/replay.rs), [render](crates/interface/entelechy/src/render.rs), [package](crates/interface/entelechy/src/package.rs), [scaffold](crates/interface/entelechy/src/scaffold.rs) | [commands](crates/interface/entelechy/tests/cli/commands.rs), [docs](crates/interface/entelechy/tests/cli/docs.rs), [owners](crates/interface/entelechy/tests/cli/owners.rs), all replays on three backends |
| C ABI | [ffi](crates/interface/ffi/src/lib.rs), [header](crates/interface/ffi/include/entelechy.h) | [ABI](crates/interface/ffi/tests/abi.rs), [header](crates/interface/ffi/tests/header.rs), [C example](bridges/c/hello.c) |
| Player & Runner | [stage](crates/interface/stage/src/lib.rs) ([hud](crates/interface/stage/src/hud/mod.rs), [devices](crates/interface/documents/src/devices.rs)), [window](crates/interface/player/src/window/mod.rs), [Player](crates/interface/player/src/main.rs), [Runner](crates/interface/player/src/runner.rs), [audio](crates/interface/player/src/audio.rs), [gamepad](crates/interface/player/src/gamepad.rs); web [player.js](bridges/web/player.js), [single.js](bridges/web/single.js) over [`entelechy_play_*`](crates/interface/ffi/src/play.rs) | [play](crates/interface/stage/tests/integration/play.rs), [pointer](crates/interface/stage/tests/integration/pointer.rs), [usage](crates/interface/player/tests/usage.rs), [runner](crates/interface/player/tests/runner.rs), [ABI](crates/interface/ffi/tests/abi.rs) |
| Import & Export | [import](crates/interface/import/src/) (glTF, `.safetensors`, `.ply`, audio, MIDI, SVG, fonts, BC textures), [export](crates/interface/export/src/) (web `.html`, `.bundle`, native `.app`/`.exe`/`.bin`/`.entapp`/`.ios`/`.android` + AOT, external assets) | [MIDI](crates/interface/formats/tests/midi.rs), [safetensors](crates/interface/import/src/safetensors.rs), [3DGS PLY](crates/interface/import/src/ply.rs), [round trip](crates/interface/export/tests/round_trip.rs), [font](crates/interface/export/tests/font.rs), [page](crates/interface/export/tests/page.rs) ([single.html](bridges/web/single.html), [browser test](bridges/web/page.test.mjs)), [native](crates/interface/export/tests/native.rs) ([iOS](bridges/ios/App.m), [Android](bridges/android/app/src/main/cpp/main.c)), [SVG](crates/interface/import/src/svg.rs) |
| Bridges | [bridges](bridges/) | [bridge tests](crates/interface/entelechy/tests/bridges.rs) |

## Libraries

Packages built from existing modes, with no engine feature of their own.

| Library | Built from | Evidence |
| --- | --- | --- |
| [Stream compaction](packages/parallel.entpkg/kernels/compact.ent) | `prefix with sum`, reduce, scatter, `value(port)` | [culled replay](examples/culled/tests/culled.replay) |
| [Radix sort](packages/parallel.entpkg/kernels/sort.ent) | prefix and scatter | [neighbors replay](examples/swarm/tests/neighbors.replay) |
| [Generational slot pool, sparse spatial hash & jagged CSR](packages/parallel.entpkg/kernels/sparse.ent) | `prefix with sum`, `compact.esn`, `sort.esn`, `jagged.esn`, indirect scatter | [sparse replay](packages/parallel.entpkg/tests/sparse.replay) |
| [Mip levels](packages/image.entpkg/graphs/mipmap.esn) | `times`, `carry`, the rasterizer's `uv` | [mipmap replay](examples/mipmap/tests/ground.replay) |
| [Text](packages/text.entpkg/kernels/glyph.ent) | `Rows<Glyph>`, a `Grid<Float>` atlas | [text replay](examples/text/tests/text.replay) |
| [Skinning](packages/animation.entpkg/kernels/skin.ent), [rig contract](docs/RIGS.md) | maps over rows, `<~` | [rig tests](crates/interface/entelechy/tests/cli/rigs.rs); [blend](examples/animation/tests/blend.replay), [crowd](examples/animation/tests/crowd.replay), [aim](examples/animation/tests/aim.replay), [package aim](packages/animation.entpkg/tests/aim.replay), [stride](examples/animation/tests/stride.replay) |
| [Rasterization](packages/raster.entpkg/kernels/triangle.ent) | scatter `min` of `Long` keys with `emit` | [edges](examples/mesh/tests/edges.replay), [cutout](examples/mesh/tests/cutout.replay), [session](crates/interface/entelechy/tests/cli/session.rs), [ten million](examples/mesh/tests/ten_million.esn) |
| [Ray tracing](packages/geometry.entpkg/kernels/trace.ent) | maps over `Rows<TraceRay>`, accelerated by `native.trace@1`/`@2` | [trace replay](packages/geometry.entpkg/tests/trace.replay), [GPU parity](crates/backends/gpu/tests/parity.rs) |
| [Vector drawing](packages/vector.entpkg/kernels/fill.ent) | `prefix with sum`, scatter `max` with `emit`, `value(port)` | [vector replays](examples/vector/tests/) |
| [Rigid bodies](packages/physics.entpkg/kernels/solve.ent) | math package, scatter `sum`, `times` with `carry`, `<~` | [physics replays](examples/physics/tests/) |
| [Widgets and letters](packages/ui.entpkg/README.md) | maps over grids, `<~` navigation state, `value`/`count` extents | [ui replay](examples/ui/tests/ui.replay) |
| [Font import](crates/interface/import/src/font.rs) | glyph outlines as `Rows` of segments | [font importer tests](crates/interface/import/src/font.rs) |
| [Image](packages/image.entpkg/package.esn) | maps, scatter/prefix `sum`, `times` with `carry` | [operations replay](packages/image.entpkg/tests/operations.replay) |
| [Noise](packages/random.entpkg/kernels/noise.ent) | integer bit functions (`mul_wrap`, `>>>`) | [noise replay](packages/random.entpkg/tests/noise.replay) |
| [Camera finish](examples/nebula/graphs/finish.esn) | maps over grids, `size(port)` domains, math package | [nebula replay](examples/nebula/tests/nebula.replay) |
| [Ways over a grid](packages/navigation.entpkg/kernels/grid_path.ent) | `times` with a carried pass over a cost grid | [skirmish replay](examples/slg/tests/skirmish.replay) |
| [Synthesis](packages/audio.entpkg/kernels/clock.ent) | `<~` clock, `rate()`, functions of time | [skirmish replay](examples/slg/tests/skirmish.replay) |
| [Neural fields](packages/neural.entpkg/README.md) | hash encodings, linear/attention/LoRA layers, 3DGS tiled splatting ([`splat_tiled.esn`](packages/neural.entpkg/graphs/splat_tiled.esn)), `NeuralAdam`, SIREN MLPs over Typed Fields | [neural](packages/neural.entpkg/tests/neural.replay), [splat_tiled](packages/neural.entpkg/tests/splat_tiled.replay), [3DGS parity](crates/interface/session/tests/integration/tiled_3dgs.rs), [neural example](examples/neural/tests/neural.replay), [neural-live](examples/neural-live/tests/neural_live.replay), [neuro-symbolic](examples/neuro-symbolic/tests/neuro_symbolic.replay), [four_peaks](crates/interface/session/tests/integration/four_peaks.rs) |

## Where each contract is enforced

### Resource and residency

- One resource ([decision](docs/TYPED-FIELD-ARCHITECTURE.md)): a Field of
  words ([host](crates/core/host/src/lib.rs)); bindings checked by shape
  and layout ([bind](crates/core/graph/src/evaluate/bind.rs)).
- `Double` and `Long`: two words, low first
  ([schema](crates/core/host/src/lib.rs), [word code](crates/backends/cpu/src/eval/code.rs),
  [JIT](crates/backends/jit/src/native/mod.rs), [`adapt`](crates/frontend/compiler/src/lower/mod.rs),
  [`Number::as_kind`](crates/core/abi/src/lib.rs)); held by
  [wide](crates/backends/cpu/tests/wide.rs) and [data](examples/data/README.md).
- Narrow storage (`as unorm8`, `as f16`, …): one encoding rule in the Host
  ([encoding](crates/core/host/src/encoding.rs)), native `SHADER_F16` or
  packed fallback on GPU ([storage](crates/backends/gpu/src/wgsl/storage.rs)),
  written only by map or scan ([validate](crates/core/ir/src/validate.rs),
  [plan](crates/core/graph/src/evaluate/plan.rs)); held by
  [GPU parity](crates/backends/gpu/tests/parity.rs) and the matrix.
- Compressed textures (`BC1`/`BC4`/`BC5`/`BC7`, `dct+zlib` `.field`, `.ktx2`/`.dds`)
  and mipmap pyramids: Host codec & reference filter
  ([block](crates/core/host/src/block.rs), [mip](crates/core/host/src/mip.rs)),
  containers & GPU transcoding ([texture](crates/interface/formats/src/texture.rs),
  [dct](crates/interface/formats/src/dct.rs), [bc_encode](crates/backends/gpu/src/bc_encode.rs),
  [bundle](crates/interface/session/src/bundle.rs), [import](crates/interface/import/src/texture.rs)),
  GPU texture residency & mip generation ([gpu texture](crates/backends/gpu/src/texture.rs),
  [prelude](crates/backends/gpu/src/wgsl/prelude.rs)), and streamed `fields`
  volumes ([store](crates/interface/documents/src/store.rs),
  [field_nodes](crates/interface/documents/src/inputs/field_nodes.rs),
  [fields tests](crates/interface/session/tests/integration/fields_node.rs)).
- Residency and page tracking: the Host owns every Field; words read back
  only at observation ([runtime](crates/core/kernel/src/lib.rs),
  [present](crates/backends/gpu/src/present.rs)); scan memories copy and
  upload changed pages alone ([host](crates/core/host/src/lib.rs),
  [jit](crates/backends/jit/src/lib.rs), [gpu stage](crates/backends/gpu/src/stage.rs)).

### Execution modes

Each mode's determinism rule lives in [ir](crates/core/ir/src/lib.rs),
checked by [validate](crates/core/ir/src/validate.rs) and
[declare](crates/frontend/compiler/src/lower/declare.rs), and held by the
[conformance matrix](crates/backends/conformance/src/lib.rs).

| Mode | Rule | Where |
| --- | --- | --- |
| map | per element; supports multiple outputs | [lowering](crates/frontend/compiler/src/lower/mod.rs), [WGSL](crates/backends/gpu/src/wgsl/map.rs), [GLSL](crates/backends/gpu/src/glsl/emitter.rs) |
| reduce (`merge`) | fixed pairwise tree independent of thread count | [reduce](crates/core/rules/src/reduce.rs), [WGSL](crates/backends/gpu/src/wgsl/reduce.rs), [JIT parity](crates/backends/jit/tests/parity.rs) |
| scan | element order; memory committed only on success | [rules](crates/core/rules/src/lib.rs) |
| scatter | source-order semantics; out-of-bounds drops; device-driven indirect dispatch when 1D count is GPU-resident | [WGSL](crates/backends/gpu/src/wgsl/scatter.rs), [indirect](crates/backends/gpu/src/indirect.rs), [domain](crates/core/graph/src/domain.rs) |
| prefix | integer `sum`, `min`, `max` only | [rules](crates/core/rules/src/lib.rs), [WGSL](crates/backends/gpu/src/wgsl/prefix.rs), [JIT](crates/backends/jit/src/lib.rs) |
| group (`group N`) | lanes meet uniformly at `exchange`; lane-by-lane off-device ([lanes](crates/core/ir/src/lanes.rs)) | [group](crates/core/ir/src/group.rs), [cpu](crates/backends/cpu/src/lib.rs), [JIT parity](crates/backends/jit/tests/parity.rs), [GPU parity](crates/backends/gpu/tests/parity.rs) |

Unsupported or declined GPU Kernels route transparently to the JIT and
report placement ([`Backend::takes`](crates/core/rules/src/backend.rs),
[packing](crates/backends/gpu/src/wgsl/mod.rs), [mixed](crates/interface/session/tests/integration/mixed.rs),
[few](crates/interface/session/tests/integration/few.rs), [unbuilt](crates/interface/session/tests/integration/unbuilt.rs)).
Pipelines build lazily or ahead of need ([`Evaluator::plan_ahead`](crates/core/graph/src/evaluate/plan.rs),
[fused_built_ahead](crates/interface/session/tests/integration/fused_built_ahead.rs),
[turns](crates/interface/session/tests/integration/turns.rs),
[lazy](crates/interface/session/tests/integration/lazy.rs),
[compile_ahead](crates/interface/session/tests/integration/compile_ahead.rs));
`entelechy check` warns on large carried state, unused Kernels, and dead
or narrowable inputs ([size](crates/core/ir/src/size.rs),
[usage](crates/core/ir/src/usage.rs), [check](crates/interface/documents/src/check.rs),
[large](crates/interface/session/tests/integration/large.rs)).

### Fusion, repetition, native operations

- Fusion: pointwise, multi-output, indexed row-reads, narrow encodings,
  and 2D halo stencils (`1..=2` shared-memory tiled on GPU) fuse within
  node/instruction/carried-word bounds
  ([fuse](crates/core/ir/src/fuse.rs), [plan](crates/core/graph/src/evaluate/plan.rs),
  [map](crates/backends/gpu/src/wgsl/map.rs),
  [decision](docs/DECISIONS.md#work-is-spared-only-where-the-answer-is-the-same));
  bit-identical ([fusion](crates/backends/cpu/tests/fusion.rs),
  [offset](crates/interface/session/tests/integration/offset.rs),
  [GPU parity](crates/backends/gpu/tests/parity.rs)). Non-map modes never fuse.
- Dynamic repetition (`TimesRow`) and repeated groups:
  [graph](crates/core/graph/src/lib.rs), [scene](crates/frontend/scene/src/lib.rs),
  [counted](crates/interface/session/tests/integration/counted.rs),
  [`Backend::execute_repeated`](crates/core/rules/src/backend.rs).
- Output arity is enforced per execution
  ([`held_to`](crates/core/kernel/src/lib.rs), [swap](crates/core/kernel/tests/swap.rs)).
- Native operations (generation 0 in [`NativeOp`](crates/core/rules/src/backend.rs)):
  - Rasterizer (`native.rasterize@1..@4`, `native.cover@1`): near-plane
    clipping and exact coverage ([rules](crates/core/rules/src/raster.rs),
    [near replay](packages/raster.entpkg/tests/near.replay),
    [native replay](examples/mesh/tests/native.replay)), GPU 2-phase Hi-Z
    and cutout alpha-pyramid path ([raster](crates/backends/gpu/src/raster.rs),
    [Hi-Z](crates/backends/gpu/src/raster_hiz.rs)).
  - Ray tracer (`native.trace@1`, `@2`): pure-Rust SAH BVH on CPU/JIT
    ([rules](crates/core/rules/src/trace.rs)) and hardware ray queries or
    full-GPU LBVH on GPU ([trace](crates/backends/gpu/src/trace.rs),
    [LBVH](crates/backends/gpu/src/trace_lbvh.rs),
    [trace replay](packages/geometry.entpkg/tests/trace.replay),
    [GPU parity](crates/backends/gpu/tests/parity.rs)).

### Graph, state and composition

- State `<~` commits atomically and persists across hot-swaps; shape
  mismatches run an optional `migrate` Kernel
  ([state](crates/core/graph/src/evaluate/state.rs),
  [composition](crates/interface/session/tests/integration/composition.rs),
  [protocol](crates/interface/entelechy/tests/cli/protocol.rs)).
- `times = N` expands in [scene](crates/frontend/scene/src/lib.rs);
  `recall` reuses cached named runs
  ([recall](crates/core/graph/src/evaluate/recall.rs),
  [recall test](crates/interface/session/tests/integration/recall.rs));
  `use` scope and cycle rules live in [sources](crates/interface/documents/src/sources.rs),
  [scope](crates/frontend/language/src/scope.rs), and
  [scope tests](crates/interface/session/tests/integration/scope.rs).
- Parameters support any value type, layout-checked across bindings
  ([ir](crates/core/ir/src/lib.rs), [abi](crates/core/abi/src/lib.rs),
  [scene](crates/interface/documents/src/scene.rs),
  [bind](crates/core/graph/src/evaluate/bind.rs),
  [GPU slots](crates/backends/gpu/src/wgsl/storage.rs),
  [image](examples/image/README.md)).

### Domain

- `domain` expressions round-trip through [graph](crates/core/graph/src/domain.rs)
  and [scene](crates/frontend/scene/src/domain.rs); `value(port)` is
  bounded by `VALUE_MAX_ELEMENTS` ([bind](crates/core/graph/src/evaluate/bind.rs)),
  hoisted on device schedules ([`Graph::schedule_for_device`](crates/core/graph/src/lib.rs)),
  and bypassed via indirect dispatch for GPU-resident 1D scatters
  ([indirect](crates/backends/gpu/src/indirect.rs)).
- GPU execution batches all five compute modes per encoder with ringed
  uniform/failure slabs, dynamic-offset bind group caching, and deferred
  waiter polling ([batch](crates/backends/gpu/src/batch.rs),
  [failure](crates/backends/gpu/src/failure.rs),
  [modes](crates/backends/gpu/src/modes.rs),
  [later](crates/backends/gpu/src/later.rs),
  [pool](crates/backends/gpu/src/pool.rs),
  [prepare](crates/backends/gpu/src/prepare.rs),
  [wait](crates/backends/gpu/src/wait.rs),
  [`Runtime::sized_off`](crates/core/kernel/src/lib.rs)).
- Window size and scale are part of every node's cache key.

### The language

- Syntax desugaring and formula builtins lower once so every backend
  computes the same formula ([parser](crates/frontend/language/src/parser.rs),
  [lower](crates/frontend/compiler/src/lower/mod.rs),
  [composite](crates/frontend/compiler/src/lower/composite.rs),
  [matrix](crates/frontend/compiler/src/lower/matrix.rs),
  [WGSL emitter](crates/backends/gpu/src/wgsl/emitter.rs)).
- Work bounds ([decision](docs/DECISIONS.md#the-host-bounds-work-and-memory)):
  [`account`](crates/core/ir/src/account.rs), [ir](crates/core/ir/src/lib.rs),
  [host](crates/core/host/src/lib.rs), [rules](crates/core/rules/src/lib.rs),
  [runtime](crates/core/kernel/src/lib.rs); held by
  [compile](crates/frontend/compiler/tests/compile.rs) and
  [session](crates/interface/entelechy/tests/cli/session.rs).
- Checked integer arithmetic matches the reference everywhere
  ([`can_fail`](crates/backends/gpu/src/wgsl/mod.rs),
  [`Check`](crates/core/rules/src/backend.rs),
  [GPU parity](crates/backends/gpu/tests/parity.rs)).
- Only nodes declaring `time.read` or `input.read` re-run on clock/input
  changes ([composition](crates/core/graph/tests/composition.rs)).
- `entelechy help` generates directly from typing/lowering rules with
  near-miss suggestions ([help](crates/frontend/compiler/src/help.rs),
  [names](crates/core/abi/src/names.rs)).

### Context, files and interfaces

- Input, gamepad, window, and sample rate flow through `Context`
  ([abi](crates/core/abi/src/lib.rs), [pad](crates/interface/stage/src/pad.rs));
  audio drains a lock-free ring ([audio](crates/interface/player/src/audio.rs)).
- Live format codecs ([formats](crates/interface/formats/src/lib.rs):
  [png](crates/interface/formats/src/png.rs), [wav](crates/interface/formats/src/wav.rs),
  [inflate](crates/interface/formats/src/inflate.rs), [midi](crates/interface/formats/src/midi.rs),
  [table](crates/interface/formats/src/table.rs),
  [table tests](crates/interface/session/tests/integration/tables.rs)).
- Protocol, C ABI lifetimes, and declarative `.replay` tests:
  [protocol](crates/interface/protocol/src/lib.rs),
  [header](crates/interface/ffi/include/entelechy.h),
  [replay](crates/interface/session/src/replay.rs).

### Runtime and backends

- Backends sit behind [`Backend`](crates/core/rules/src/backend.rs)
  selected via [`runtime_for`](crates/interface/session/src/session.rs);
  `prepare` compiles/validates off the live path and `publish` swaps
  atomically ([swap](crates/core/kernel/tests/swap.rs),
  [prime](crates/interface/session/tests/integration/prime.rs),
  [spread](crates/interface/documents/src/spread.rs)).
- The interpreter defines reference row-major failure order and powers
  `trace` ([compile](crates/backends/cpu/src/eval/compile.rs),
  [cpu](crates/backends/cpu/src/lib.rs), [places](crates/frontend/compiler/src/lib.rs));
  the optimizer preserves exact semantics and never moves failing ops
  ([optimize](crates/core/ir/src/optimize/mod.rs),
  [optimizer tests](crates/backends/cpu/tests/optimizer.rs)).
- Platform fallbacks without threads, symlinks, native JIT, or clocks
  preserve semantics ([decision](docs/DECISIONS.md#a-platform-is-the-hosts-world-what-a-scene-computes-is-not),
  [later](crates/core/kernel/src/later.rs), [store](crates/interface/documents/src/store.rs),
  [clock](crates/core/kernel/src/clock.rs), [bridges](crates/interface/entelechy/tests/bridges.rs)).

### Measuring

- Profiles subtract `Backend::measurement_floor`
  ([runtime](crates/core/kernel/src/lib.rs), [bench](crates/interface/session/src/bench.rs));
  GPU buffer reuse bounds waste at 2× ([pool](crates/backends/gpu/src/pool.rs));
  handle liveness and node lookup are debug-verified against walks
  ([ledger](crates/core/graph/src/evaluate/ledger.rs),
  [`Graph::index`](crates/core/graph/src/lib.rs)).

## Device facts

Each is a hardware/driver workaround guarded by a test; remove one only
after running that test on the device.

- Metal hoists a scan step's first memory load out of the loop: a
  `storageBarrier()` sits between steps ([parity](crates/backends/gpu/tests/parity.rs)).
- One dispatch dimension holds 65,535 workgroups: long `Rows` dispatch as
  a 2D grid ([wgsl](crates/backends/gpu/src/wgsl/mod.rs)).
- Metal mis-compiles narrow 16-bit division by a constant: `/` and `%`
  multiply by `OPAQUE_ONE` (matrix row `narrow division`).
- `u32 / u32` with the top bit set is wrong on some drivers: `udiv` and
  `urem` halve dividends through signed division.
- WGSL float `%` rounds the quotient: Float remainder uses FMA `fmod`.
- Fast math may fold `inf * 0`: existing NaNs test `bitcast<u32>` words
  and `pow` goes through `ent_pow` ([prelude](crates/backends/gpu/src/wgsl/prelude.rs),
  [parity](crates/backends/gpu/tests/parity.rs)).
- Narrow `unorm8` and fallback `f16` outputs sharing a 32-bit word use
  `atomicOr`; `SHADER_F16` pure-`f16` outputs bind native `array<f16>`
  ([storage](crates/backends/gpu/src/wgsl/storage.rs)).
- wgpu error scopes are thread-local only with its `std` feature enabled.
- Uniform updates order against submissions via `queue.write_buffer`; on
  pages (`Wait::parks_with_host`), unsettled submissions drain periodically
  and deep `Map` runs slice across `ctx[5].w` to stay under Windows TDR limits.
