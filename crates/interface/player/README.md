# Entelechy Player

**Native GPU live viewport and standalone Bundle runner for [Entelechy](https://entelechy.run).**

[Website](https://entelechy.run) · [Documentation](https://docs.entelechy.run/en/) · [Live Playground](https://play.entelechy.run) · [GitHub](https://github.com/Fynn-3D/entelechy)

## Install

```bash
cargo install entelechy-player
```

This installs two binaries:

- `entelechy-player` — interactive live GPU viewport (`wgpu` Metal / Vulkan / DX12) with zero-restart `.ent`/`.esn` hot-swap, real-time audio (`cpal`), gamepad input, multiverse stage view, and built-in WebSocket/TCP Creation Protocol server (`--serve --listen 127.0.0.1:7788`).
- `entelechy-runner` — slim standalone runtime for launching compiled `.ent` scene bundles.

All 20 official standard atom packages (`geometry.entpkg`, `image.entpkg`, `physics.entpkg`, `controls.entpkg`, etc.) are bundled directly in `entelechy-player`, so scenes resolve out of the box with zero configuration.

## Usage

```bash
# Open a scene live with automatic file-watch hot-reload
entelechy-player scene.esn

# Open a scene and expose the live Creation Protocol for AI agents
entelechy-player scene.esn --serve --listen 127.0.0.1:7788

# Launch directly into a verified .entc World Capsule
entelechy-player world.entc
```

## License

MIT — see [LICENSE](https://github.com/Fynn-3D/entelechy/blob/main/LICENSE).
