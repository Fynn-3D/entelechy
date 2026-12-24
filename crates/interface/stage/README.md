# entelechy-stage

Hardware-independent interactive stage crate for Entelechy:

- `Play` (`lib.rs`): Device-free frame loop, input state, clock hold/stepping (`F5`/`F7`/`F8`/`F9`), picture/sound selection, replay driving, and viewport placement.
- `pad`: Standard gamepad button and axis mappings.
- `attention`: Shared human–AI viewport focus, Atom Pen strokes, visual reticle, and `@agent` mention state.
- `hud`: Zero-dependency software `Panel` rasterizer, bitmap glyphs, performance overlay, loading/stage cards, and Multiverse Stage grid chrome.

`entelechy-stage` takes zero third-party dependencies and sits cleanly between
`entelechy-session` (computational world truth) and `entelechy-studio` /
`entelechy-player` / `entelechy-ffi` (optional authoring UI and OS/WASM shells),
so headless CLI and export tools depend only on `entelechy-session`.
