# Logo

Entelechy's self-bootstrapped Solar-Seed v2.0 logo, drawn purely by Entelechy
with no external font or image assets: a quiet Host horizon bar carries a
solar-amber seed (`#FFB000`) that grows an open DAG — one, two, three squares
rising on an integer lattice, still open at the crown. Beside it sits the bold
lowercase geometric wordmark `entelechy`, constructed from signed-distance
primitives inside the same Kernel.

- **A strict lattice construction.** Every node of the mark is a `u x u`
  square on a 5-column integer grid: Row 2 holds the single Solar Seed at
  column 2; Row 1 branches to columns 1 and 3 (forming the open central
  diamond); Row 0 opens to columns 0, 2 and 4. The quiet Host horizon bar
  (`2u x 0.2u`) rests `0.6u` beneath the seed. `kernels/logo.ent` defines each
  piece as a pure function.
- **Its own blueprint sheet.** `construction.esn` renders the construction
  sheet from the exact same functions in `kernels/logo.ent`: the integer
  lattice, 45-degree bifurcation diagonals, structural row/column guides,
  dashed causal DAG rays (`1 -> 2 -> 3`), blueprint outlines, and the faint
  Solar-Seed mark beneath — so the mark and its sheet can never drift apart.
- **One Kernel, every variant.** `light`, `ink`, `alone` and `clear` choose
  obsidian dark or crisp white ground, brand color or single ink (`ink = 2`
  pure black or white), full lockup or standalone icon, and opaque or
  transparent alpha.

```sh
entelechy player examples/logo/scene.esn
entelechy player examples/logo/construction.esn --window 800x800
entelechy run examples/logo/scene.esn --param clear=1 --param light=0 --param width=1200 --param height=360 --out docs/media/entelechy-logo-dark.png
entelechy run examples/logo/scene.esn --param clear=1 --param light=1 --param width=1200 --param height=360 --out docs/media/entelechy-logo-light.png
entelechy run examples/logo/scene.esn --param alone=1 --param width=1024 --param height=1024 --out mark.png
entelechy replay examples/logo/tests/logo.replay examples/logo/tests/construction.replay --backend gpu
```

The repository README's dark and light logos are generated directly from this
scene at `1200 x 360` with `clear=1`, `light=0` and `light=1`.

`tests/logo.replay` verifies the dark obsidian ground, Solar Seed (`#FFB000`),
bifurcation and crown squares, hollow diamond center, quiet Host horizon bar,
and wordmark across dark, light, and single-ink modes;
`tests/construction.replay` verifies the blueprint paper, seed guide dot, faint
seed fill, and structural lattice outlines.
