# Packages

A package is a domain of reusable capability with a stable interface: a
directory with a `package.esn` naming it and the least language and IR it
needs, a `kernels/` directory it `use`s, `graphs/` presets a scene places
as nodes, and, as it needs them, `data/` tables and `assets/` files. A
scene, an example or another package uses it whole, `use "…/name.entpkg";`,
never a file inside it, so the manifest's versions hold; a preset, a table
or an asset is reached by its path inside it
(`input font: Grid<Float> = "text.entpkg/assets/font.png";`). Every package
has a README and its own `tests/`: scenes and their replays, run on every
backend, that reach every Kernel it declares, so a package carried alone
is proved alone. Examples show what a whole program does with packages;
they are not what tests them. `entelechy pack` carries one as a single `.entpkg` file and
`entelechy unpack` opens it again; `entelechy package <dir>` prints what
one holds.

## How a package is made

- **Entry.** A word enters when a probe finds it missing: a domain
  written from the packages there are, outside the repository, sticks
  where a general word is lacking, one easy to write wrongly that a
  test can hold. The commit adding it carries what the probe measured,
  and the copies of it the packages held give way to it
  ([DECISIONS](../docs/DECISIONS.md#a-word-enters-by-what-a-probe-could-not-write)).
- **Name.** One English noun in lower case naming its domain: `image`,
  `raster`, `physics`. No verbs, no abbreviations, no `utils`.
- **Layer.** A package sits in one layer and uses packages of its own
  layer or those below, never one above, and no two use each other.
- **Files.** `kernels/<topic>.ent` and `graphs/<product>.esn`, singular
  nouns in snake_case, never the package's own name: `color.ent`,
  `tone_map.ent`, `broad_phase.ent`.
- **Words.** A package speaks in four layers
  ([DECISIONS](../docs/DECISIONS.md#a-package-speaks-in-functions-kernels-graph-presets-and-data)):
  functions composed inside a Kernel on one element; Kernels, the
  Graph's nodes, where work crosses elements, frames or sizes, their
  bodies calling the functions; graph presets placed as subgraphs, built
  only of what a scene could place itself; and data, a look as rows a
  node makes and another reads. No keys or pointer outside `controls`,
  no switch between two looks, no content one program alone holds.
- **Tests.** `tests/<topic>.esn` and its `<topic>.replay`, with whatever
  data they read under `tests/data/`; a test uses the package by
  `use "../kernels/";` and its presets by `graph "../graphs/…"`, and other
  packages by name.
- **Kernels.** An id begins with the package's name and says what it
  makes or does: `raster.cover@4`, `parallel.sort_place@1`,
  `image.blur@1`.
- **Names.** A function is a verb or a noun phrase in snake_case, a struct
  or type a noun in PascalCase. No name is declared twice among all the
  packages, and a general word is qualified by its topic (`text_ink`,
  `TilePlace`), so a scene using every package calls each name plainly.
- **Spelling.** American English, in names and in prose: `color`,
  `center`, `gray`.

A project's own packages are named by two words or more (`game_music`,
`pals_island`), so they never meet these; a scene using one that declares
one of these names writes it with the package's name before it,
`random::fbm2`. `cargo xtask packages` holds the packages to all of this
and checks that the embedded archives in `crates/interface/std-packages`
match `packages/*.entpkg` (updated with `cargo xtask sync-std-packages`),
and `cargo xtask verify` runs it.

## Reaching a package

A scene reaches a package by path:

```text
use "../../packages/image.entpkg";
node soft: graph "../../packages/image.entpkg/graphs/blur.esn" { ... }
```

or by name, when `ENTELECHY_PACKAGES` lists the directory it is in:

```sh
ENTELECHY_PACKAGES=/path/to/entelechy/packages entelechy run scene.esn
```

Native builds of `entelechy` and `entelechy-player` also embed these
standard atom packages as a zero-config fallback (`entelechy-std-packages`),
while `ENTELECHY_PACKAGES` and a release's `packages/` directory always
take precedence.

A package names the packages it uses by name, `use "random.entpkg";`, and
finds them beside itself. A directory is named for the package its
manifest declares, `name@1` in `name.entpkg`, and a scene reaches one
package of a name: two editions of one are refused, naming both. A
Kernel's own id carries the version its interface is held to.

## The packages

### Foundation

Arithmetic and the algorithms everything else builds on.

| Package | Holds |
| --- | --- |
| [`random`](random.entpkg/README.md) | Hashes, noise and samples a Kernel can repeat, the same bits on every backend |
| [`geometry`](geometry.entpkg/README.md) | Quaternions, transforms, camera projection, curves, signed distances and the warps of space |
| [`parallel`](parallel.entpkg/README.md) | Sorting, compaction, runs and connected components over rows |
| [`signal`](signal.entpkg/README.md) | Fast Fourier transforms of rows and cubes, forward and inverse |
| [`navigation`](navigation.entpkg/README.md) | Ways over a grid of costs |
| [`neural`](neural.entpkg/README.md) | Activations, Fourier encodings, dense layers, normalization, softmax and SIREN coordinate MLPs over Typed Fields |

### Graphics

Pictures, and the shapes they are drawn from.

| Package | Holds |
| --- | --- |
| [`image`](image.entpkg/README.md) | A picture alone: color, blending and masks, filters, tone, scaling, antialiasing, histograms, distance fields, mipmaps, pixel art |
| [`raster`](raster.entpkg/README.md) | Triangles rasterized alike on every backend, plain, tiled, cut out or translucent |
| [`voxel`](voxel.entpkg/README.md) | Rays walked through voxels, shapes as data, bodies posed by joints |
| [`vector`](vector.entpkg/README.md) | SVG drawings filled pixel by pixel, whole or tiled |
| [`mesh`](mesh.entpkg/README.md) | Triangle meshes as points and faces: lattices, primitives, placement, joining, subdivision and surfaces from fields |
| [`terrain`](terrain.entpkg/README.md) | Ground as heights: sampled, ray-marched, eroded and meshed |
| [`texture`](texture.entpkg/README.md) | Patterns, projections, layers and normals a material is drawn with |

### Media

Sound and music.

| Package | Holds |
| --- | --- |
| [`audio`](audio.entpkg/README.md) | Clocks, cues, noise, tones, envelopes, filters and delay lines for blocks of samples |
| [`music`](music.entpkg/README.md) | Scales, chords and an instrument's note |

### Simulation

Bodies and skeletons.

| Package | Holds |
| --- | --- |
| [`physics`](physics.entpkg/README.md) | Rigid bodies in the plane |
| [`animation`](animation.entpkg/README.md) | Skeletons, clips, walking, aiming and skinning |

### Interaction

What a person reads and does.

| Package | Holds |
| --- | --- |
| [`text`](text.entpkg/README.md) | A bitmap font, glyph rows, letters, wide-glyph atlases, numbers written, templates filled and text written to files |
| [`ui`](ui.entpkg/README.md) | A screen's rectangles, shapes, text and list navigation |
| [`controls`](controls.entpkg/README.md) | Actions from the keyboard and a pad alike |
