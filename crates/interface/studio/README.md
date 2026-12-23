# entelechy-studio

Hardware-independent Studio UI crate for Entelechy:

- `inspector`: Collapsible `CAPSULE | GRAPH | DEBUG | SESSION` workbench.
- `graph_canvas`: Interactive node graph layout, rasterization, and drag/pan/zoom canvas.
- `cmd`: Interactive command palette, autocomplete, `@agent` mention parser, and multiverse commands.
- `theme`: Four Studio palettes (`soul`, `void`, `anime`, `blender`).

`entelechy-studio` has zero third-party dependencies and zero hardware/windowing
coupling, allowing `entelechy-player` to mount it optionally while standalone
`entelechy-runner` builds omit it completely.
