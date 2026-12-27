// Entelechy's Player in a page: the page's devices for the play every
// interface shares (`entelechy_session::play`, reached through the C ABI's
// `entelechy_play_*`). What the keys mean, how a pad is a keyboard, what the
// line of frame data says, which output is the picture and which the
// sound, and how a replay drives the scene are the play's; this is only
// the canvas, the page's events, the Gamepad API, WebAudio, and the
// served files watched and handed in. A classic script after entelechy.js; it
// defines `EntelechyPlayer`.

(() => {
const { EntelechyInPage } = Entelechy;

/// The Gamepad API's standard mapping, button by button, in the play's
/// names; the triggers (6, 7) are axes.
const PAD_BUTTONS = [
  "south", "east", "west", "north", "left_shoulder", "right_shoulder", null, null,
  "select", "start", "left_thumb", "right_thumb", "up", "down", "left", "right",
];
const PAD_AXES = ["left_x", "left_y", "right_x", "right_y", "left_trigger", "right_trigger"];
function isUsableGamepad(pad) {
  return Boolean(
    pad &&
    pad.connected !== false &&
    (pad.mapping === "standard" || pad.buttons?.length > 0 || pad.axes?.length > 0)
  );
}

/// A page's pointer button as the play's: 0 left, 1 right, 2 middle.
const BUTTON = { 0: 0, 1: 2, 2: 1 };

/// Keys the page would act on itself, which the scene has instead.
/// The blocks the card holds at most, as the Player's ring.
const BLOCKS_AHEAD = 8;

/// `canvas` made to show the pointer `look` (`EntelechyInPage.pointerLook`):
/// the scene's picture as the page's pointer, its hotspot where it
/// points, or the page's own again.
function wear(canvas, look) {
  if (look === null) return;
  if (look === "system") {
    canvas.style.cursor = "";
    return;
  }
  const drawn = document.createElement("canvas");
  drawn.width = look.width;
  drawn.height = look.height;
  drawn.getContext("2d").putImageData(new ImageData(look.rgba, look.width, look.height), 0, 0);
  canvas.style.cursor = `url(${drawn.toDataURL()}) ${look.hotspot[0]} ${look.hotspot[1]}, auto`;
}
/// What a step answers when the card is still ahead: no frame was made.
const AHEAD = "ahead";

/// What a key press writes, if it writes a character: its own text, when
/// no command is held with it.
function written(event) {
  return event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.isComposing ? event.key : "";
}

const HELD = new Set(["Tab", "Escape", "F1", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F12", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", " ", "Space"]);
const CODE_KEYS = {
  Space: "Space", Enter: "Enter", NumpadEnter: "Enter", Escape: "Escape",
  Backspace: "Backspace", Tab: "Tab",
  ShiftLeft: "Shift", ShiftRight: "Shift",
  ControlLeft: "Control", ControlRight: "Control",
  AltLeft: "Alt", AltRight: "Alt",
  MetaLeft: "Meta", MetaRight: "Meta",
  PageUp: "PageUp", PageDown: "PageDown", End: "End", Home: "Home",
  ArrowLeft: "ArrowLeft", ArrowUp: "ArrowUp", ArrowRight: "ArrowRight", ArrowDown: "ArrowDown",
  Delete: "Delete",
  Semicolon: ";", Equal: "=", Comma: ",", Minus: "-", Period: ".", Slash: "/",
  Backquote: "`", BracketLeft: "[", Backslash: "\\", BracketRight: "]", Quote: "'",
};
let rawPointerSupported = true;

function codeKey(event) {
  const code = event.code || "";
  if (code.length === 4 && code.startsWith("Key")) return code.slice(3);
  if (code.length === 6 && code.startsWith("Digit")) return code.slice(5);
  if (code.length === 7 && code.startsWith("Numpad")) {
    const d = code.charCodeAt(6);
    if (d >= 48 && d <= 57) return code.slice(6);
  }
  if (/^F([1-9]|1[0-2])$/.test(code)) return code;
  return CODE_KEYS[code] || event.key || "";
}

function lockPointer(canvas, onRefused) {
  if (typeof canvas.requestPointerLock !== "function") {
    onRefused();
    return;
  }
  const attempt = (raw) => {
    try {
      const asked = raw ? canvas.requestPointerLock({ unadjustedMovement: true }) : canvas.requestPointerLock();
      if (asked && typeof asked.catch === "function") {
        asked.catch((error) => {
          if (raw) {
            if (error && error.name === "NotSupportedError") rawPointerSupported = false;
            attempt(false);
          } else {
            onRefused();
          }
        });
      }
    } catch {
      if (raw) {
        rawPointerSupported = false;
        attempt(false);
      } else {
        onRefused();
      }
    }
  };
  attempt(rawPointerSupported);
}

/// The sound card: a worklet that plays the blocks it is handed, in
/// order, and says how many samples it holds, which paces the frames as
/// the Player's ring does.
const WORKLET = `
class EntelechySound extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = Math.max(16384, Math.floor(sampleRate * 2));
    this.maxAhead = Math.floor(sampleRate * 0.5);
    this.left = new Float32Array(this.capacity);
    this.right = new Float32Array(this.capacity);
    this.head = 0;
    this.fill = 0;
    this.received = 0;
    this.gen = 0;
    this.quanta = 0;
    this.lastL = 0;
    this.lastR = 0;
    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.clear) {
        this.fill = 0;
        this.head = 0;
        this.received = 0;
        this.lastL = 0;
        this.lastR = 0;
        if (typeof msg.gen === "number") this.gen = msg.gen;
        return;
      }
      if (typeof msg.gen === "number" && msg.gen !== this.gen) return;
      const samples = msg.samples;
      const ch = msg.channels || 2;
      const n = Math.floor(samples.length / ch);
      if (!n) return;
      this.received += n;
      let tail = (this.head + this.fill) % this.capacity;
      for (let i = 0; i < n; i++) {
        const l = samples[i * ch];
        const r = ch === 2 ? samples[i * 2 + 1] : l;
        this.left[tail] = l;
        this.right[tail] = r;
        tail = tail + 1 === this.capacity ? 0 : tail + 1;
      }
      this.fill += n;
      const limit = Math.min(this.capacity, this.maxAhead);
      if (this.fill > limit) {
        const over = this.fill - limit;
        this.head = (this.head + over) % this.capacity;
        this.fill = limit;
      }
    };
  }
  process(inputs, outputs) {
    const out = outputs[0];
    const outL = out[0];
    const outR = out[1] || outL;
    const frames = outL.length;
    const take = Math.min(frames, this.fill);
    for (let i = 0; i < take; i++) {
      const l = this.left[this.head];
      const r = this.right[this.head];
      outL[i] = l;
      if (outR !== outL) outR[i] = r;
      this.lastL = l;
      this.lastR = r;
      this.head = this.head + 1 === this.capacity ? 0 : this.head + 1;
    }
    this.fill -= take;
    for (let i = take; i < frames; i++) {
      this.lastL *= 0.94;
      this.lastR *= 0.94;
      outL[i] = this.lastL;
      if (outR !== outL) outR[i] = this.lastR;
    }
    if (++this.quanta % 4 === 0) {
      this.port.postMessage({ fill: this.fill, received: this.received, at: currentTime, gen: this.gen });
    }
    return true;
  }
}
registerProcessor("entelechy-sound", EntelechySound);
`;
const WORKLET_URL = `data:text/javascript;charset=utf-8,${encodeURIComponent(WORKLET)}`;

class EntelechyPlayer {
  /// Plays `entelechy` (an EntelechyInPage with its scene open) on `canvas`, the
  /// page's window, with `shown` a canvas over it that takes no pointer,
  /// where the GPU presents.
  constructor(entelechy, canvas, shown, pointer = "free", studio = false) {
    this.entelechy = entelechy;
    this.x = entelechy.x;
    this.canvas = canvas;
    this.shown = shown;
    this.pointer = pointer || "free";
    this.studio = Boolean(studio) && typeof this.x.entelechy_play_set_studio === "function";
    this.context = canvas.getContext("2d");
    const promising = (name) =>
      typeof this.x[name] !== "function"
        ? null
        : typeof WebAssembly.promising === "function"
          ? WebAssembly.promising(this.x[name])
          : this.x[name];
    this.frame = promising("entelechy_play_frame");
    this.present = promising("entelechy_play_present");
    this.pixels = promising("entelechy_play_pixels");
    this.sound = promising("entelechy_play_sound");
    this.running = false;
    this.disposed = false;
    this.inStep = false;
    this.shownFrames = 0;
    this.pads = new Map();
    this.audio = null;
    this.startingSound = null;
    this.startingAudioContext = null;
    this.held = 0;
    this.audioPostedTotal = 0;
    this.audioGen = 0;
    this.audioMuted = false;
    this.audioReport = { fill: 0, received: 0, at: 0 };
    // The samples the card may hold, as the Player's ring: four of the
    // first block (`BLOCKS_AHEAD`), set when it comes.
    this.ring = 0;
    this.said = [];
    this.onsaid = (line) => console.log(line);
    this.onframeerror = null;
    this.failed = null;
    // What the person did, handed to the play between frames: a frame
    // waiting on the device has Entelechy suspended, and nothing may reach
    // into it until it is done.
    this.hands = [];
    // Requests of the creation protocol, answered between frames as the
    // Player's window answers `--serve`: an agent in the page creates in
    // the world a person is playing.
    this.requests = [];
    this.answerTimer = 0;
    this.downByCode = new Map();
    this.heldAt = [0, 0];
    this.swallowedButton = null;
    this.lockFailedOnce = false;
    this.composing = false;
    this.customPointerActive = false;
    this.lastStudioCursor = "default";
    this.lastTouchMode = false;
    this.touchPoints = new Map();
    this.touchGesture = null;
    this.longPressTimer = 0;
    this.longPressOrigin = null;
    this.longPressFired = false;
    this.imeInput = null;
    this.imeComposing = false;
    this.onStudioAction = null;
    this.onStudioDownload = null;
    this.lastStudioDownload = null;
    this.shownIdPtr = 0;
    this.shownIdLen = 0;
    this.soundFieldPtr = 0;
    this.cleanups = [];
    if (this.studio) {
      this.x.entelechy_play_set_studio(this.session, 1);
    }
    this.listen();
  }

  /// Opens a scene or a replay (paths among `files`, [path, bytes]
  /// pairs, or [path, length] for a file the page's server keeps, read
  /// from there when it is read), on `backend`, or as the Player does
  /// when none is named: the GPU, else the JIT, else the interpreter.
  static async open({ glue, host, wasm, files, scene, replay, backend, pointer, canvas, shown, studio = false, onloading, onpreparing, enforceComputeGpu = false }) {
    globalThis.entelechy_webgl_canvas = shown || null;
    const entelechy = await EntelechyInPage.load(glue, host, wasm);
    if (onloading) entelechy.onloading = onloading;
    if (onpreparing) entelechy.onpreparing = onpreparing;
    globalThis.entelechy_files_base = new URL(".", location.href).href;
    for (const [path, bytes] of files) {
      if (typeof bytes === "number") entelechy.putElsewhere(path, bytes);
      else entelechy.put(path, bytes);
    }
    // "best" is Entelechy's to decide, as for the Player: the backends it
    // passed over are among what the play says.
    const on = backend || "best";
    if (replay) await entelechy.openReplay(replay, on);
    else await entelechy.open(scene, on, { enforceComputeGpu });
    return new EntelechyPlayer(entelechy, canvas, shown, pointer, studio);
  }

  /// Opens a signed `.entc` PQ World Capsule or compiled `.bundle` directly
  /// into the Web Player (optionally mounting the native Rust Studio UI).
  static async openBundle({ glue, host, wasm, bytes, backend, pointer, canvas, shown, studio = false, onloading, onpreparing, enforceComputeGpu = false }) {
    globalThis.entelechy_webgl_canvas = shown || null;
    const entelechy = await EntelechyInPage.load(glue, host, wasm);
    if (onloading) entelechy.onloading = onloading;
    if (onpreparing) entelechy.onpreparing = onpreparing;
    const on = backend || "best";
    const trust = await entelechy.openBundle(bytes, on, { enforceComputeGpu });
    const player = new EntelechyPlayer(entelechy, canvas, shown, pointer, studio);
    player.capsuleTrust = trust;
    return player;
  }

  /// Opens the canonical native Rust `EMPTY_STAGE` (zero target file) with
  /// the live Rust `hud::stage_card` and mounted Studio, matching launching
  /// native `entelechy-player` with no arguments. Optional `files` (such as
  /// `/packages/*.entpkg`) are mounted before opening so the Node Picker
  /// Catalog is populated immediately on Web empty stages.
  static async openEmptyStage({ glue, host, wasm, files = [], backend, pointer, canvas, shown, studio = true, onloading, onpreparing }) {
    globalThis.entelechy_webgl_canvas = shown || null;
    const entelechy = await EntelechyInPage.load(glue, host, wasm);
    if (onloading) entelechy.onloading = onloading;
    if (onpreparing) entelechy.onpreparing = onpreparing;
    for (const [path, bytes] of files || []) {
      if (typeof bytes === "number") entelechy.putElsewhere(path, bytes);
      else entelechy.put(path, bytes);
    }
    const src =
      typeof entelechy.x.entelechy_play_empty_stage_source === "function"
        ? entelechy.text(entelechy.x.entelechy_play_empty_stage_source())
        : "node void: kernel { requires { field.write; } output result: Image; domain = vec2(1, 1); compute { return vec4(0.0, 0.0, 0.0, 1.0); } }\noutput result <- void.result;\n";
    entelechy.put("__stage__/scene.esn", new TextEncoder().encode(src));
    const on = backend || "best";
    await entelechy.open("__stage__/scene.esn", on, { enforceComputeGpu: false });
    const player = new EntelechyPlayer(entelechy, canvas, shown, pointer, studio);
    const rawBackend = player.backendName();
    const badge = rawBackend === "gpu" ? "web · webgpu" : rawBackend ? `web · ${rawBackend}` : "web · ready";
    const isMac = /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || "");
    const prompt = isMac
      ? "cmd+o or drop a .esn / .entc / .replay"
      : "ctrl+o or drop a .esn / .entc / .replay";
    player.setStageCard(badge, "", prompt, -1, false);
    return player;
  }

  setStageCard(badge, title = "", detail = "", progress = -1, failed = false) {
    if (!this.session || typeof this.x.entelechy_play_set_stage_card !== "function") return;
    if (!badge) {
      this.x.entelechy_play_set_stage_card(this.session, 0, 0, 0, -1, 0);
      return;
    }
    this.entelechy.withText(badge, (badgePtr) =>
      this.entelechy.withText(title || "", (titlePtr) =>
        this.entelechy.withText(detail || "", (detailPtr) =>
          this.x.entelechy_play_set_stage_card(
            this.session,
            badgePtr,
            title ? titlePtr : 0,
            detailPtr,
            progress,
            failed ? 1 : 0,
          ),
        ),
      ),
    );
  }

  backendName() {
    return this.entelechy.backend();
  }

  get session() {
    return this.entelechy.session;
  }

  setStudio(mounted) {
    if (typeof this.x.entelechy_play_set_studio !== "function") return;
    this.studio = Boolean(mounted);
    this.hands.push(() => {
      if (this.session) this.x.entelechy_play_set_studio(this.session, mounted ? 1 : 0);
    });
  }

  studioActive() {
    if (!this.session || typeof this.x.entelechy_play_studio_active !== "function") return false;
    return this.x.entelechy_play_studio_active(this.session) === 1;
  }

  studioWantsPointerFree() {
    if (!this.session || typeof this.x.entelechy_play_studio_wants_pointer_free !== "function") return false;
    return this.x.entelechy_play_studio_wants_pointer_free(this.session) === 1;
  }

  studioWantsTextInput() {
    if (!this.session || typeof this.x.entelechy_play_studio_wants_text_input !== "function") return false;
    return this.x.entelechy_play_studio_wants_text_input(this.session) === 1;
  }

  studioWantsGraphKeys() {
    if (!this.session || typeof this.x.entelechy_play_studio_wants_graph_keys !== "function") return false;
    return this.x.entelechy_play_studio_wants_graph_keys(this.session) === 1;
  }

  setStudioTouchMode(touch) {
    const next = Boolean(touch);
    this.lastTouchMode = next;
    if (!this.session || typeof this.x.entelechy_play_studio_set_touch !== "function") return;
    this.x.entelechy_play_studio_set_touch(this.session, next ? 1 : 0);
  }

  studioPan(dx, dy) {
    if (!this.session || typeof this.x.entelechy_play_studio_pan !== "function") return false;
    return this.x.entelechy_play_studio_pan(this.session, dx, dy) === 1;
  }

  studioZoom(x, y, factor) {
    if (!this.session || typeof this.x.entelechy_play_studio_zoom !== "function") return false;
    return this.x.entelechy_play_studio_zoom(this.session, x, y, factor) === 1;
  }

  syncVirtualKeyboard() {
    if (!this.imeInput) return;
    const want = this.lastTouchMode && this.studioWantsTextInput();
    if (want) {
      if (document.activeElement !== this.imeInput) {
        try {
          this.imeInput.focus({ preventScroll: true });
        } catch {
          try { this.imeInput.focus(); } catch {}
        }
      }
    } else if (document.activeElement === this.imeInput) {
      try { this.imeInput.blur(); } catch {}
    }
  }

  /// Sets or clears the live MCP bridge listen address displayed in Studio's
  /// `SESSION` tab (e.g. `"127.0.0.1:7788"` when bridged by `serve.mjs --mcp`).
  setProtocolBridge(listenAddr) {
    if (!this.session || typeof this.x.entelechy_play_studio_set_bridge !== "function") return;
    if (!listenAddr) {
      this.x.entelechy_play_studio_set_bridge(this.session, 0);
      return;
    }
    this.entelechy.withText(listenAddr, (ptr) => this.x.entelechy_play_studio_set_bridge(this.session, ptr));
  }

  /// Exports the active Studio workspace layout (dock, dimensions, maximized,
  /// skin theme, active tab, pane splits, graph mode) so switching worlds via
  /// drag-and-drop preserves the human's layout identically to Native Player.
  async saveStudioLayout() {
    if (!this.session || typeof this.x.entelechy_play_studio_save_layout !== "function") return "";
    return this.entelechy.inTurn(() => {
      if (!this.session) return "";
      this.handOver();
      const ptr = this.x.entelechy_play_studio_save_layout(this.session);
      if (!ptr || this.entelechy.memory()[ptr] === 0) return "";
      return this.entelechy.text(ptr);
    });
  }

  /// Restores a Studio workspace layout previously captured by `saveStudioLayout`.
  loadStudioLayout(layout) {
    if (!layout || !this.session || typeof this.x.entelechy_play_studio_load_layout !== "function") return;
    this.entelechy.withText(layout, (ptr) => this.x.entelechy_play_studio_load_layout(this.session, ptr));
    this.studio = this.studioActive();
  }

  syncStudioHostSideEffects() {
    if (!this.session) return;
    const mem = this.entelechy.memory();
    if (typeof this.x.entelechy_play_studio_cursor === "function" && !this.customPointerActive) {
      const ptr = this.x.entelechy_play_studio_cursor(this.session);
      const cur = ptr && mem[ptr] !== 0 ? this.entelechy.text(ptr) : "default";
      if (cur !== this.lastStudioCursor) {
        this.lastStudioCursor = cur;
        this.canvas.style.cursor = cur === "default" ? "" : cur;
      }
    }
    this.syncVirtualKeyboard();
    if (typeof this.x.entelechy_play_studio_take_copy === "function") {
      const ptr = this.x.entelechy_play_studio_take_copy(this.session);
      if (ptr && mem[ptr] !== 0 && navigator.clipboard?.writeText) {
        const copied = this.entelechy.text(ptr);
        if (copied) navigator.clipboard.writeText(copied).catch(() => {});
      }
    }
    if (typeof this.x.entelechy_play_studio_take_action === "function") {
      const ptr = this.x.entelechy_play_studio_take_action(this.session);
      if (ptr && this.entelechy.memory()[ptr] !== 0) {
        const action = this.entelechy.text(ptr);
        if (action.startsWith("download:")) {
          const filename = action.slice("download:".length) || "world.entc";
          this.drainStudioDownload(filename);
        } else if (action.startsWith("fullscreen:")) {
          const mode = action.slice("fullscreen:".length);
          if (this.onStudioAction?.(action) !== true && typeof document !== "undefined") {
            const target = this.canvas?.parentElement || this.canvas;
            const isFs = Boolean(document.fullscreenElement);
            const wantFs = mode === "on" ? true : mode === "off" ? false : !isFs;
            if (wantFs && !isFs) {
              target?.requestFullscreen?.()?.catch?.(() => {});
            } else if (!wantFs && isFs) {
              document.exitFullscreen?.()?.catch?.(() => {});
            }
          }
        } else if (action && this.onStudioAction) {
          setTimeout(() => {
            if (!this.disposed) this.onStudioAction?.(action);
          }, 0);
        }
      }
    }
  }

  /// Drains verified `.entc` capsule bytes queued by `:capsule` and triggers a
  /// browser file download (or hands them to `onStudioDownload` when set).
  drainStudioDownload(filename) {
    if (!this.session || typeof this.x.entelechy_play_studio_take_download !== "function") return;
    const lenPtr = this.x.entelechy_alloc(4);
    if (!lenPtr) return;
    let bytes = null;
    try {
      const ptr = this.x.entelechy_play_studio_take_download(this.session, lenPtr);
      const len = new Uint32Array(this.x.memory.buffer, lenPtr, 1)[0];
      if (ptr && len > 0) {
        bytes = new Uint8Array(this.x.memory.buffer, ptr, len).slice();
      }
    } finally {
      this.x.entelechy_free(lenPtr, 4);
    }
    if (!bytes) return;
    this.lastStudioDownload = { filename, bytes };
    if (this.onStudioDownload?.(filename, bytes) === true) return;
    try {
      const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch {}
  }

  /// Forks an active signed PQ capsule in-place with an explicit package store
  /// (invoked after `"fork-need-packages:<name>"` when a capsule imports std packages).
  async forkCapsuleWithFiles(name, files) {
    if (!this.session || typeof this.x.entelechy_play_studio_fork_with_files !== "function") return false;
    return this.entelechy.inTurn(() => {
      if (!this.session) return false;
      const handle = this.x.entelechy_files();
      if (!handle) return false;
      try {
        for (const [path, rawBytes] of files || []) {
          const raw = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
          this.entelechy.withText(path, (pathPtr) => {
            const bufPtr = this.x.entelechy_alloc(raw.length);
            if (!bufPtr) return;
            this.entelechy.memory().set(raw, bufPtr);
            this.x.entelechy_files_put(handle, pathPtr, bufPtr, raw.length);
            this.x.entelechy_free(bufPtr, raw.length);
          });
        }
        return this.entelechy.withText(name || "", (namePtr) =>
          this.x.entelechy_play_studio_fork_with_files(this.session, name ? namePtr : 0, handle) === 0,
        );
      } finally {
        this.x.entelechy_files_free(handle);
      }
    });
  }

  /// Hands characters typed to the play.
  typed(text) {
    this.entelechy.withText(text, (at) => this.x.entelechy_play_typed(this.session, at));
  }

  /// Hands a key to the play.
  key(name, down) {
    this.entelechy.withText(name, (at) => this.x.entelechy_play_key(this.session, at, down ? 1 : 0));
  }

  /// Hands a full keyboard event (with modifiers and optional paste text)
  /// through the embedded Rust Studio before falling through to the scene.
  keyExt(name, typedText, down, repeat, mods, pasteText = "") {
    if (typeof this.x.entelechy_play_key_ext !== "function") {
      if (typedText && down) this.typed(typedText);
      if (!repeat) this.key(name, down);
      return;
    }
    this.entelechy.withText(name, (namePtr) =>
      this.entelechy.withText(typedText || "", (typedPtr) =>
        this.entelechy.withText(pasteText || "", (pastePtr) =>
          this.x.entelechy_play_key_ext(
            this.session,
            namePtr,
            typedText ? typedPtr : 0,
            down ? 1 : 0,
            repeat ? 1 : 0,
            mods.shift ? 1 : 0,
            mods.ctrl ? 1 : 0,
            mods.alt ? 1 : 0,
            mods.meta ? 1 : 0,
            pasteText ? pastePtr : 0,
          ),
        ),
      ),
    );
  }

  dispose() {
    this.disposed = true;
    this.running = false;
    if (this.answerTimer) {
      clearTimeout(this.answerTimer);
      this.answerTimer = 0;
    }
    if (this.longPressTimer) {
      clearTimeout(this.longPressTimer);
      this.longPressTimer = 0;
    }
    this.touchPoints.clear();
    this.touchGesture = null;
    if (this.imeInput) {
      try { this.imeInput.remove(); } catch {}
      this.imeInput = null;
    }
    for (const off of this.cleanups) {
      try { off(); } catch {}
    }
    this.cleanups = [];
    this.canvas.style.cursor = "";
    if (this.startingAudioContext) {
      this.startingAudioContext.close().catch(() => {});
      this.startingAudioContext = null;
    }
    if (this.audio?.context) {
      this.audio.context.close().catch(() => {});
      this.audio = null;
    }
    if (this.shownIdPtr) {
      try { this.x.entelechy_free(this.shownIdPtr, this.shownIdLen); } catch {}
      this.shownIdPtr = 0;
      this.shownIdLen = 0;
    }
    if (this.soundFieldPtr) {
      try { this.x.entelechy_free(this.soundFieldPtr, 36); } catch {}
      this.soundFieldPtr = 0;
    }
    if (this.entelechy?.session) {
      const s = this.entelechy.session;
      this.entelechy.session = 0;
      try { this.x.entelechy_close(s); } catch {}
    }
  }

  /// One request of the creation protocol (`write`, `publish`, `read`,
  /// ...), answered between frames, or in its own turn while the scene is
  /// stopped; the same promise `EntelechyInPage.call` gives. Everything that
  /// reaches into Entelechy, a frame, a hand, a request, waits for its turn,
  /// so nothing reaches in while a call inside waits for the device.
  call(op, fields = {}) {
    const asked = new Promise((resolve, reject) => this.requests.push({ op, fields, resolve, reject }));
    this.scheduleAnswer();
    return asked;
  }

  /// Sends a raw Creation Protocol JSON line (preserving `id` / `ok` / `error`)
  /// cleanly between frames so `entelechy mcp --attach` drives this tab live.
  requestLine(rawLine) {
    const asked = new Promise((resolve, reject) => this.requests.push({ rawLine, resolve, reject }));
    this.scheduleAnswer();
    return asked;
  }

  /// Ensures queued protocol requests drain promptly even when the tab is
  /// stopped, hidden, or occluded (where browsers pause requestAnimationFrame).
  scheduleAnswer() {
    if (!this.running || document.hidden) {
      this.entelechy.inTurn(() => this.answerNow());
      return;
    }
    if (this.answerTimer) return;
    this.answerTimer = setTimeout(() => {
      this.answerTimer = 0;
      if (!this.disposed && this.requests.length) {
        this.entelechy.inTurn(() => this.answerNow());
      }
    }, 50);
  }

  /// Answers the requests that came since the last turn, inside one.
  async answerNow() {
    if (this.answerTimer) {
      clearTimeout(this.answerTimer);
      this.answerTimer = 0;
    }
    const requests = this.requests;
    this.requests = [];
    for (const req of requests) {
      if (req.rawLine !== undefined) {
        await this.entelechy.requestRawNow(req.rawLine).then(req.resolve, req.reject);
      } else {
        await this.entelechy.callNow(req.op, req.fields).then(req.resolve, req.reject);
      }
    }
  }

  /// What the person did since the last frame, handed to the play now.
  handOver() {
    const hands = this.hands;
    this.hands = [];
    for (const hand of hands) hand();
    return true;
  }

  releaseAll() {
    this.downByCode.clear();
    this.swallowedButton = null;
    this.activeTouchId = null;
    this.touchPoints.clear();
    this.touchGesture = null;
    this.longPressFired = false;
    this.longPressOrigin = null;
    if (this.longPressTimer) {
      clearTimeout(this.longPressTimer);
      this.longPressTimer = 0;
    }
    this.hands.push(() => {
      if (this.x.entelechy_play_release) this.x.entelechy_play_release(this.session);
    });
  }

  listen() {
    this.activeTouchId = null;
    this.canvas.style.touchAction = "none";
    this.canvas.style.webkitUserSelect = "none";
    this.canvas.style.webkitTouchCallout = "none";
    const on = (target, type, fn, opts) => {
      target.addEventListener(type, fn, opts);
      this.cleanups.push(() => target.removeEventListener(type, fn, opts));
    };
    const modsOf = (event) => ({
      shift: Boolean(event.shiftKey),
      ctrl: Boolean(event.ctrlKey),
      alt: Boolean(event.altKey),
      meta: Boolean(event.metaKey),
    });
    const studioShortcut = (event, key) => {
      const sc = event.ctrlKey || event.metaKey;
      if (key === "F1" || key === "F4" || key === "F10" || key === "F12") return true;
      if (sc && (key === "\\" || key === "F" || key === "K" || key === "P")) return true;
      if (sc && (this.studioWantsGraphKeys() || this.studioWantsTextInput())) {
        if (
          key === "A" ||
          key === "C" ||
          key === "D" ||
          key === "V" ||
          key === "Z" ||
          key === "Y" ||
          key === "U"
        ) {
          return true;
        }
      }
      if ((key === "Backspace" || key === "Delete") && (this.studioWantsGraphKeys() || this.studioWantsTextInput())) {
        return true;
      }
      return false;
    };

    // Off-screen 16px input proxy so iOS Safari and Android Chrome summon the
    // OS soft virtual keyboard & CJK IME whenever a Studio text box is focused
    // (16px font-size prevents iOS Safari from auto-zooming the viewport).
    if (this.studio && typeof document !== "undefined" && document.body) {
      const ime = document.createElement("input");
      ime.type = "text";
      ime.autocomplete = "off";
      ime.autocapitalize = "off";
      ime.spellcheck = false;
      ime.setAttribute("autocorrect", "off");
      ime.setAttribute("enterkeyhint", "done");
      ime.setAttribute("aria-label", "Studio input");
      Object.assign(ime.style, {
        position: "fixed",
        left: "0px",
        top: "0px",
        width: "2px",
        height: "2px",
        opacity: "0.001",
        fontSize: "16px",
        color: "transparent",
        background: "transparent",
        caretColor: "transparent",
        border: "0",
        padding: "0",
        outline: "none",
        userSelect: "text",
        webkitUserSelect: "text",
        pointerEvents: "none",
        zIndex: "-1",
      });
      document.body.appendChild(ime);
      this.imeInput = ime;
      on(ime, "compositionstart", () => {
        this.imeComposing = true;
      });
      on(ime, "compositionend", (event) => {
        this.imeComposing = false;
        const committed = event.data || ime.value || "";
        ime.value = "";
        if (committed) {
          this.hands.push(() => this.typed(committed));
          if (!this.running && !this.disposed) this.run();
        }
      });
      on(ime, "input", () => {
        if (this.imeComposing) return;
        const val = ime.value;
        ime.value = "";
        if (val) {
          this.hands.push(() => this.typed(val));
          if (!this.running && !this.disposed) this.run();
        }
      });
      on(ime, "keydown", (event) => {
        const key = codeKey(event);
        const mods = modsOf(event);
        const special =
          key === "Backspace" ||
          key === "Delete" ||
          key === "Enter" ||
          key === "Escape" ||
          key === "Tab" ||
          key === "ArrowLeft" ||
          key === "ArrowRight" ||
          key === "ArrowUp" ||
          key === "ArrowDown" ||
          key === "Home" ||
          key === "End";
        if (special) {
          event.preventDefault();
          event.stopPropagation();
          this.hands.push(() => this.keyExt(key, "", true, event.repeat, mods, ""));
          if (key === "Enter" || key === "Escape") {
            setTimeout(() => this.syncVirtualKeyboard(), 30);
          }
          if (!this.running && !this.disposed) this.run();
        } else if (!event.ctrlKey && !event.metaKey) {
          // Let `input` / `compositionend` deliver the text cleanly without double-firing `window` keydown.
          event.stopPropagation();
        }
      });
    }

    on(window, "compositionstart", () => { this.composing = true; });
    if (typeof document !== "undefined") {
      on(document, "fullscreenchange", () => {
        if (!this.session || this.disposed) return;
        const isFs = Boolean(document.fullscreenElement);
        this.x.entelechy_play_studio_set_fullscreen?.(this.session, isFs ? 1 : 0);
        if (!this.running && !this.disposed) this.run();
      });
    }
    on(window, "compositionend", (event) => {
      if (event.target === this.imeInput) return;
      this.composing = false;
      if (event.data) {
        const committed = event.data;
        this.hands.push(() => this.typed(committed));
      }
    });
    on(window, "keydown", (event) => {
      if (event.target === this.imeInput) return;
      const key = codeKey(event);
      const mods = modsOf(event);
      const hasExt = typeof this.x.entelechy_play_key_ext === "function";
      if (HELD.has(event.key) || HELD.has(key) || (hasExt && studioShortcut(event, key))) {
        event.preventDefault();
      }
      if (!key) return;
      if (event.code && !event.repeat) this.downByCode.set(event.code, key);
      this.startSound().catch(() => {});
      const text = this.composing ? "" : written(event);
      const sc = event.ctrlKey || event.metaKey;
      // Only touch system clipboard when a text box is focused; graph node paste
      // (`Ctrl+V` on canvas) uses Studio's in-memory clipboard with zero permission prompt.
      if (
        hasExt &&
        sc &&
        key === "V" &&
        !event.repeat &&
        this.studioWantsTextInput() &&
        navigator.clipboard?.readText
      ) {
        event.preventDefault();
        navigator.clipboard.readText()
          .then((clip) => {
            if (!this.disposed) this.hands.push(() => this.keyExt(key, "", true, false, mods, clip || ""));
          })
          .catch(() => {
            if (!this.disposed) this.hands.push(() => this.keyExt(key, "", true, false, mods, ""));
          });
        if (!this.running && !this.disposed) this.run();
        return;
      }
      if (hasExt) {
        this.hands.push(() => this.keyExt(key, text, true, event.repeat, mods, ""));
      } else {
        if (text) this.hands.push(() => this.typed(text));
        if (!event.repeat) this.hands.push(() => this.key(key, true));
      }
      if (!this.running && !this.disposed) this.run();
    });
    on(window, "keyup", (event) => {
      if (event.target === this.imeInput) return;
      const key = (event.code && this.downByCode.get(event.code)) || codeKey(event);
      const mods = modsOf(event);
      if (event.code) this.downByCode.delete(event.code);
      if (HELD.has(event.key) || HELD.has(key)) event.preventDefault();
      if (!key) return;
      if (typeof this.x.entelechy_play_key_ext === "function") {
        this.hands.push(() => this.keyExt(key, "", false, false, mods, ""));
      } else {
        this.hands.push(() => this.key(key, false));
      }
    });
    on(window, "blur", () => this.releaseAll());
    on(document, "visibilitychange", () => {
      if (document.hidden) this.releaseAll();
    });
    on(document, "pointerlockchange", () => {
      if (document.pointerLockElement === this.canvas) this.lockFailedOnce = false;
      else this.releaseAll();
    });
    const scale = () => window.devicePixelRatio || 1;
    const canvasPoint = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const maxX = Math.max(0, this.canvas.width - 1);
        const maxY = Math.max(0, this.canvas.height - 1);
        return [
          Math.min(maxX, Math.max(0, (event.clientX - rect.left) * (this.canvas.width / rect.width))),
          Math.min(maxY, Math.max(0, (event.clientY - rect.top) * (this.canvas.height / rect.height))),
        ];
      }
      const s = scale();
      return [event.offsetX * s, event.offsetY * s];
    };
    const clampHeld = (dx, dy) => {
      const mostX = Math.max(0, this.canvas.width - 1);
      const mostY = Math.max(0, this.canvas.height - 1);
      this.heldAt = [
        Math.min(mostX, Math.max(0, this.heldAt[0] + dx)),
        Math.min(mostY, Math.max(0, this.heldAt[1] + dy)),
      ];
      return this.heldAt;
    };
    const clearLongPress = () => {
      if (this.longPressTimer) {
        clearTimeout(this.longPressTimer);
        this.longPressTimer = 0;
      }
      this.longPressOrigin = null;
    };
    const syncTouchModeQueued = (isTouch) => {
      if (this.lastTouchMode !== isTouch) {
        this.lastTouchMode = isTouch;
        this.hands.push(() => this.setStudioTouchMode(isTouch));
      }
    };
    // On mobile touch tap release, flush queued hands synchronously ONLY when
    // no async WASM frame is currently suspended (`!this.inStep`) so
    // `studioWantsTextInput()` updates inside iOS Safari's user-gesture stack.
    const flushTouchKeyboardHint = () => {
      if (!this.lastTouchMode || !this.imeInput) return;
      if (this.session && !this.inStep && this.hands.length > 0) {
        try { this.handOver(); } catch {}
      }
      this.syncVirtualKeyboard();
    };
    on(this.canvas, "touchmove", (event) => {
      event.preventDefault();
    }, { passive: false });
    on(this.canvas, "pointermove", (event) => {
      const isTouch = event.pointerType === "touch";
      syncTouchModeQueued(isTouch);
      if (isTouch) {
        if (!this.touchPoints.has(event.pointerId)) return;
        const pt = canvasPoint(event);
        this.touchPoints.set(event.pointerId, pt);
        if (this.touchGesture?.mode === "pinch" && this.touchPoints.size >= 2) {
          const pts = Array.from(this.touchPoints.values());
          const midX = (pts[0][0] + pts[1][0]) * 0.5;
          const midY = (pts[0][1] + pts[1][1]) * 0.5;
          const dist = Math.max(1, Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]));
          const dx = midX - this.touchGesture.midX;
          const dy = midY - this.touchGesture.midY;
          const factor = dist / this.touchGesture.dist;
          this.touchGesture.midX = midX;
          this.touchGesture.midY = midY;
          this.touchGesture.dist = dist;
          const wantsStudio = this.studioWantsPointerFree();
          const pinchFn = () => {
            if (wantsStudio) {
              if (Math.abs(dx) > 0.01 || Math.abs(dy) > 0.01) this.studioPan(dx, dy);
              if (Math.abs(factor - 1.0) > 0.002) this.studioZoom(midX, midY, factor);
            } else if (Math.abs(factor - 1.0) > 0.004) {
              this.x.entelechy_play_wheel(this.session, 0, Math.log(factor) * 8.0);
            }
          };
          this.hands.push(pinchFn);
          return;
        }
        if (this.longPressFired) return;
        if (this.longPressOrigin) {
          const moved = Math.hypot(pt[0] - this.longPressOrigin[0], pt[1] - this.longPressOrigin[1]);
          if (moved > 10 * scale()) clearLongPress();
        }
        if (this.activeTouchId !== null && event.pointerId !== this.activeTouchId) {
          return;
        }
      }
      const s = scale();
      if (document.pointerLockElement === this.canvas) {
        const [dx, dy] = [event.movementX * s, event.movementY * s];
        if (this.pointer === "lock" && this.x.entelechy_play_pointer_moved) {
          this.hands.push(() => this.x.entelechy_play_pointer_moved(this.session, dx, dy));
        } else {
          const [x, y] = clampHeld(dx, dy);
          this.hands.push(() => this.x.entelechy_play_pointer(this.session, x, y));
        }
        return;
      }
      if (this.pointer === "lock" && !this.studioWantsPointerFree()) {
        if (event.buttons !== 0 && this.x.entelechy_play_pointer_moved) {
          const [dx, dy] = [event.movementX * s, event.movementY * s];
          this.hands.push(() => this.x.entelechy_play_pointer_moved(this.session, dx, dy));
        }
        return;
      }
      const [x, y] = canvasPoint(event);
      this.heldAt = [x, y];
      const moveFn = () => this.x.entelechy_play_pointer(this.session, x, y);
      moveFn._coalesce = "pointer";
      const last = this.hands.length > 0 ? this.hands[this.hands.length - 1] : null;
      if (last && last._coalesce === "pointer") {
        this.hands[this.hands.length - 1] = moveFn;
      } else {
        this.hands.push(moveFn);
      }
    });
    on(this.canvas, "pointerdown", (event) => {
      const isTouch = event.pointerType === "touch";
      syncTouchModeQueued(isTouch);
      this.canvas.focus({ preventScroll: true });
      event.preventDefault();
      this.startSound().catch(() => {});
      const [x, y] = canvasPoint(event);
      this.heldAt = [x, y];
      if (isTouch) {
        if (this.touchPoints.size >= 2 && !this.touchPoints.has(event.pointerId)) {
          return;
        }
        this.touchPoints.set(event.pointerId, [x, y]);
        if (this.canvas.setPointerCapture) {
          try { this.canvas.setPointerCapture(event.pointerId); } catch {}
        }
        if (this.touchPoints.size === 2) {
          // Second finger landed: promote cleanly into two-finger pan + pinch-zoom.
          clearLongPress();
          if (this.activeTouchId !== null) {
            this.activeTouchId = null;
            this.hands.push(() => {
              if (this.x.entelechy_play_release) this.x.entelechy_play_release(this.session);
            });
          }
          const pts = Array.from(this.touchPoints.values());
          const midX = (pts[0][0] + pts[1][0]) * 0.5;
          const midY = (pts[0][1] + pts[1][1]) * 0.5;
          const dist = Math.max(1, Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]));
          this.touchGesture = { mode: "pinch", midX, midY, dist };
          if (!this.running && !this.disposed) this.run();
          return;
        }
        this.activeTouchId = event.pointerId;
        this.touchGesture = null;
        this.longPressFired = false;
        this.hands.push(() => this.x.entelechy_play_pointer(this.session, x, y));
        this.hands.push(() => this.x.entelechy_play_button(this.session, 0, 1));
        clearLongPress();
        if (this.studioActive() && this.studioWantsPointerFree()) {
          this.longPressOrigin = [x, y];
          this.longPressTimer = setTimeout(() => {
            this.longPressTimer = 0;
            if (this.disposed || this.touchPoints.size !== 1 || this.activeTouchId !== event.pointerId) return;
            this.longPressFired = true;
            this.longPressOrigin = null;
            if (navigator.vibrate) {
              try { navigator.vibrate(12); } catch {}
            }
            this.hands.push(() => {
              if (this.x.entelechy_play_release) this.x.entelechy_play_release(this.session);
              this.x.entelechy_play_pointer(this.session, x, y);
              this.x.entelechy_play_button(this.session, 1, 1);
              this.x.entelechy_play_button(this.session, 1, 0);
            });
            if (!this.running && !this.disposed) this.run();
          }, 450);
        }
        if (!this.running && !this.disposed) this.run();
        return;
      }

      const button = BUTTON[event.button] ?? 0;
      const wantsFree = this.studioWantsPointerFree();
      if (!wantsFree && (this.pointer === "lock" || this.pointer === "hold") && document.pointerLockElement !== this.canvas) {
        const swallow = this.pointer === "lock" && !this.lockFailedOnce;
        lockPointer(this.canvas, () => {
          this.lockFailedOnce = true;
        });
        if (swallow) {
          this.swallowedButton = button;
          if (!this.running) this.run();
          return;
        }
      }
      if (document.pointerLockElement !== this.canvas && this.canvas.setPointerCapture) {
        try {
          this.canvas.setPointerCapture(event.pointerId);
        } catch {}
      }
      if (this.pointer !== "lock" || wantsFree) {
        this.hands.push(() => this.x.entelechy_play_pointer(this.session, x, y));
      }
      this.hands.push(() => this.x.entelechy_play_button(this.session, button, 1));
      if (!this.running && !this.disposed) this.run();
    });
    const releasePointer = (event) => {
      const isTouch = event.pointerType === "touch" || this.touchPoints.has(event.pointerId);
      if (isTouch) {
        clearLongPress();
        this.touchPoints.delete(event.pointerId);
        if (this.touchGesture?.mode === "pinch") {
          if (this.touchPoints.size === 0) {
            this.touchGesture = null;
          }
          return;
        }
        if (this.longPressFired) {
          if (this.touchPoints.size === 0) {
            this.longPressFired = false;
            this.activeTouchId = null;
          }
          flushTouchKeyboardHint();
          return;
        }
        if (this.activeTouchId !== event.pointerId) {
          return;
        }
        this.activeTouchId = null;
        if (event.type === "pointerup") {
          const [x, y] = canvasPoint(event);
          this.heldAt = [x, y];
          this.hands.push(() => this.x.entelechy_play_pointer(this.session, x, y));
        }
        this.hands.push(() => this.x.entelechy_play_button(this.session, 0, 0));
        flushTouchKeyboardHint();
        return;
      }
      const button = BUTTON[event.button] ?? 0;
      if (this.swallowedButton === button) {
        this.swallowedButton = null;
        return;
      }
      if (event.type === "pointerup" && (this.pointer !== "lock" || this.studioWantsPointerFree())) {
        const [x, y] = canvasPoint(event);
        this.heldAt = [x, y];
        this.hands.push(() => this.x.entelechy_play_pointer(this.session, x, y));
      }
      this.hands.push(() => this.x.entelechy_play_button(this.session, button, 0));
    };
    const releaseActiveTouch = (event) => {
      if (!this.touchPoints.has(event.pointerId) && this.activeTouchId !== event.pointerId) {
        return;
      }
      releasePointer(event);
    };
    on(this.canvas, "pointerup", releasePointer);
    on(this.canvas, "pointercancel", releasePointer);
    on(this.canvas, "lostpointercapture", releaseActiveTouch);
    on(window, "pointerup", releaseActiveTouch);
    on(window, "pointercancel", releaseActiveTouch);
    on(this.canvas, "contextmenu", (event) => event.preventDefault());
    on(this.canvas, "wheel", (event) => {
      event.preventDefault();
      // Trackpad pinch-to-zoom arrives as `wheel` with `ctrlKey === true` in modern browsers.
      if (event.ctrlKey && this.studioActive() && typeof this.x.entelechy_play_studio_zoom === "function") {
        const [x, y] = canvasPoint(event);
        const factor = Math.exp(-event.deltaY * 0.01);
        this.hands.push(() => {
          if (!this.studioZoom(x, y, factor)) {
            const unit = event.deltaMode === 1 ? 1 : 1 / 40;
            this.x.entelechy_play_wheel(this.session, event.deltaX * unit, -event.deltaY * unit);
          }
        });
        return;
      }
      const unit = event.deltaMode === 1 ? 1 : 1 / 40;
      // Lines, y positive away from the person.
      const [x, y] = [event.deltaX * unit, -event.deltaY * unit];
      this.hands.push(() => this.x.entelechy_play_wheel(this.session, x, y));
    }, { passive: false });
    // Both canvases are the window: sized by the one always shown, since
    // the other is hidden, and so sizeless, until the device draws on it.
    const fit = () => {
      const width = Math.max(1, Math.round(this.canvas.clientWidth * scale()));
      const height = Math.max(1, Math.round(this.canvas.clientHeight * scale()));
      for (const canvas of [this.canvas, this.shown]) {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
      }
    };
    const ro = new ResizeObserver(fit);
    ro.observe(this.canvas);
    this.cleanups.push(() => ro.disconnect());
    fit();
  }

  /// Hands the pads' buttons and axes to the play, where they changed,
  /// and how many are connected.
  pollPads() {
    let rawPads;
    try {
      rawPads = navigator.getGamepads ? navigator.getGamepads() : [];
    } catch {
      return;
    }
    const active = new Set();
    let connected = 0;
    for (const pad of rawPads || []) {
      if (!isUsableGamepad(pad)) continue;
      connected += 1;
      active.add(pad.index);
      const last = this.pads.get(pad.index) || { buttons: [], axes: [] };
      const rawBtns = pad.buttons || [];
      const rawAxes = pad.axes || [];
      const buttons = [];
      for (let at = 0; at < rawBtns.length; at++) {
        const button = rawBtns[at];
        const pressed = Boolean(button && (button.pressed || button.value > 0.5));
        buttons.push(pressed);
        const name = PAD_BUTTONS[at];
        if (name && last.buttons[at] !== pressed) {
          this.entelechy.withText(name, (text) => this.x.entelechy_play_pad(this.session, text, pressed ? 1 : 0));
        }
      }
      // A page's stick reads down as positive; the play's up is.
      const axes = [
        Number.isFinite(rawAxes[0]) ? rawAxes[0] : 0,
        Number.isFinite(rawAxes[1]) ? -rawAxes[1] : 0,
        Number.isFinite(rawAxes[2]) ? rawAxes[2] : 0,
        Number.isFinite(rawAxes[3]) ? -rawAxes[3] : 0,
        Number.isFinite(rawBtns[6]?.value) ? rawBtns[6].value : 0,
        Number.isFinite(rawBtns[7]?.value) ? rawBtns[7].value : 0,
      ];
      for (let at = 0; at < PAD_AXES.length; at++) {
        if (last.axes[at] !== axes[at]) {
          this.entelechy.withText(PAD_AXES[at], (text) => this.x.entelechy_play_axis(this.session, text, axes[at]));
        }
      }
      this.pads.set(pad.index, { buttons, axes });
    }
    for (const [idx, last] of this.pads.entries()) {
      if (active.has(idx)) continue;
      for (let at = 0; at < PAD_BUTTONS.length; at++) {
        const name = PAD_BUTTONS[at];
        if (name && last.buttons[at]) {
          this.entelechy.withText(name, (text) => this.x.entelechy_play_pad(this.session, text, 0));
        }
      }
      for (let at = 0; at < PAD_AXES.length; at++) {
        if (last.axes[at]) {
          this.entelechy.withText(PAD_AXES[at], (text) => this.x.entelechy_play_axis(this.session, text, 0));
        }
      }
      this.pads.delete(idx);
    }
    this.x.entelechy_play_pads(this.session, connected);
  }

  /// What the play said, to the page's console and to whoever listens.
  say() {
    const ptr = this.x.entelechy_play_said(this.session);
    if (!ptr || this.entelechy.memory()[ptr] === 0) return;
    const said = this.entelechy.text(ptr);
    for (const line of said.split("\n").filter(Boolean)) {
      this.said.push(line);
      this.onsaid(line);
    }
  }

  /// One frame: the play's, shown on the page, in its turn.
  step() {
    return this.entelechy.inTurn(() => this.stepNow());
  }

  audioRunning() {
    return Boolean(this.audio && this.audio.context && this.audio.context.state === "running");
  }

  resetAudioQueue() {
    this.audioGen += 1;
    this.audioPostedTotal = 0;
    this.held = 0;
    this.audioReport = { fill: 0, received: 0, at: this.audio?.context?.currentTime || 0 };
    if (this.audio?.node?.port) {
      try {
        this.audio.node.port.postMessage({ clear: true, gen: this.audioGen });
      } catch {}
    }
  }

  async setMuted(muted) {
    this.audioMuted = Boolean(muted);
    if (this.audioMuted) {
      this.resetAudioQueue();
      if (this.audio?.context && this.audio.context.state === "running") {
        await this.audio.context.suspend().catch(() => {});
      }
      return;
    }
    await this.startSound(true).catch(() => {});
    this.resetAudioQueue();
  }

  queuedAudioFrames() {
    if (!this.audioRunning()) {
      this.held = 0;
      return 0;
    }
    const inFlight = Math.max(0, this.audioPostedTotal - this.audioReport.received);
    const elapsed = this.audioReport.at > 0
      ? Math.max(0, this.audio.context.currentTime - this.audioReport.at)
      : 0;
    const queued = Math.max(
      0,
      Math.round(this.audioReport.fill + inFlight - elapsed * this.audio.context.sampleRate),
    );
    this.held = queued;
    return queued;
  }

  async stepNow() {
    this.inStep = true;
    try {
      if (!this.handOver()) return;
      this.pollPads();
      await this.answerNow();
      this.say();
      // With sound, the card sets the pace, as the Player's ring does: a
      // frame is made while its ring has room for a frame's worth at 60 Hz,
      // and asked again soon while it has not.
      const audioActive = this.audioRunning();
      const queued = audioActive ? this.queuedAudioFrames() : 0;
      if (audioActive && this.ring && queued + this.audio.context.sampleRate / 60 > this.ring) return AHEAD;
      const rate = audioActive ? this.audio.context.sampleRate : 0;
      const scale = window.devicePixelRatio || 1;
      // What the card holds, which the frame's `queued()` reads.
      this.x.entelechy_play_sound_queued(this.session, queued);
      const framed = await this.frame(this.session, this.canvas.width, this.canvas.height, scale, rate);
      this.say();
      if (framed === 0) {
        this.failed = null;
        this.shownFrames++;
        await this.play();
        await this.show();
        const look = this.entelechy.pointerLook();
        if (look === "system") this.customPointerActive = false;
        else if (look !== null) this.customPointerActive = true;
        wear(this.canvas, look);
      } else if (framed < 0) {
        // The title holds what the page has room for; the console the whole.
        const error = this.entelechy.text(this.x.entelechy_error(this.session));
        document.title = `Entelechy: ${error}`;
        if (error !== this.failed) {
          console.error(`Entelechy: ${error}`);
          this.failed = error;
          if (typeof this.onframeerror === "function") {
            try { this.onframeerror(error); } catch {}
          }
        }
      }
      this.syncStudioHostSideEffects();
    } finally {
      this.inStep = false;
    }
  }

  /// The picture: from the device where it can, else drawn on the CPU.
  async show() {
    if (!this.shownIdPtr) {
      const encoded = new TextEncoder().encode(`${this.shown.id}\0`);
      const ptr = this.x.entelechy_alloc(encoded.length);
      if (ptr) {
        this.entelechy.memory().set(encoded, ptr);
        this.shownIdPtr = ptr;
        this.shownIdLen = encoded.length;
      }
    }
    if (this.shown && this.backendName() === "gpu" && this.shown.style.display !== "block") {
      this.shown.style.display = "block";
    }
    const presented = this.shownIdPtr
      ? await this.present(this.session, this.shownIdPtr)
      : await this.entelechy.withText(this.shown.id, (id) => this.present(this.session, id));
    this.shown.style.display = presented === 0 ? "block" : "none";
    if (presented === 0) return;
    const { width, height } = this.canvas;
    const pointer = await this.pixels(this.session, width, height);
    if (!pointer) return;
    const words = new Uint32Array(this.x.memory.buffer, pointer, width * height);
    const image = this.context.createImageData(width, height);
    for (let i = 0; i < words.length; i++) {
      const word = words[i];
      image.data[i * 4] = (word >> 16) & 255;
      image.data[i * 4 + 1] = (word >> 8) & 255;
      image.data[i * 4 + 2] = word & 255;
      image.data[i * 4 + 3] = 255;
    }
    this.context.putImageData(image, 0, 0);
  }

  /// The frame's sound, to the card once it is open.
  async play() {
    if (!this.audioRunning() || !this.audio.node) return;
    if (!this.soundFieldPtr) {
      this.soundFieldPtr = this.x.entelechy_alloc(36);
      if (!this.soundFieldPtr) return;
    }
    if ((await this.sound(this.session, this.soundFieldPtr)) !== 0) return;
    const at = new Uint32Array(this.x.memory.buffer, this.soundFieldPtr, 9);
    const [words, , , , count, stride] = at;
    if (!count || !stride) return;
    const samples = new Float32Array(new Float32Array(this.x.memory.buffer, words, count * stride));
    if (!this.ring) {
      this.ring = Math.max(count * BLOCKS_AHEAD, Math.floor(this.audio.context.sampleRate * 0.22), 9600);
    }
    this.audioPostedTotal += count;
    this.audio.node.port.postMessage({ samples, channels: stride, gen: this.audioGen }, [samples.buffer]);
    this.queuedAudioFrames();
  }

  /// Opens the sound card at the person's first touch, as a page may; the
  /// play hears of it between frames.
  async startSound(force = false) {
    if (this.disposed || (!force && this.audioMuted)) return;
    if (this.audio) {
      if (this.audio.context.state === "suspended") {
        this.audio.context.resume().then(() => {
          if (this.audio?.context?.state === "running") {
            this.resetAudioQueue();
          }
        }).catch(() => {});
      }
      return;
    }
    if (this.startingSound) {
      if (this.startingAudioContext?.state === "suspended") {
        this.startingAudioContext.resume().catch(() => {});
      }
      return this.startingSound;
    }
    let context;
    try {
      context = new AudioContext({ latencyHint: "playback" });
    } catch {
      context = new AudioContext();
    }
    this.startingAudioContext = context;
    if (context.state === "suspended") {
      context.resume().catch(() => {});
    }
    this.startingSound = (async () => {
      try {
        await context.audioWorklet.addModule(WORKLET_URL);
        if (this.disposed || (!force && this.audioMuted)) {
          await context.close().catch(() => {});
          return;
        }
        const node = new AudioWorkletNode(context, "entelechy-sound", { outputChannelCount: [2] });
        this.audioGen += 1;
        this.audioPostedTotal = 0;
        this.audioReport = { fill: 0, received: 0, at: context.currentTime };
        node.port.postMessage({ clear: true, gen: this.audioGen });
        node.port.onmessage = (event) => {
          const d = event.data;
          if (d && typeof d === "object") {
            if (typeof d.gen === "number" && d.gen !== this.audioGen) return;
            this.audioReport = { fill: d.fill || 0, received: d.received || 0, at: d.at || context.currentTime };
            this.queuedAudioFrames();
          } else if (typeof d === "number") {
            this.held = d;
          }
        };
        context.addEventListener("statechange", () => {
          if (this.audio?.context === context) {
            this.resetAudioQueue();
          }
        });
        node.connect(context.destination);
        this.audio = { context, node };
        if (context.state === "suspended") {
          context.resume().catch(() => {});
        }
        const described = `${context.sampleRate} Hz`;
        this.hands.push(() => this.entelechy.withText(described, (text) => this.x.entelechy_play_sound_opened(this.session, text)));
      } catch (error) {
        await context.close().catch(() => {});
        throw error;
      } finally {
        this.startingAudioContext = null;
        this.startingSound = null;
      }
    })();
    return this.startingSound;
  }

  /// Frame after frame, a frame each time the page draws.
  async run() {
    if (this.running) return;
    this.running = true;
    document.title = "Entelechy Player";
    while (this.running) {
      let stepped;
      try {
        stepped = await this.step();
      } catch (error) {
        this.onsaid(`stopped: ${error.message}`);
        this.running = false;
        return;
      }
      await new Promise((done) => (stepped === AHEAD ? setTimeout(done, 1) : requestAnimationFrame(done)));
    }
  }

  /// Watches the served files under `roots` and hands in the ones that
  /// changed, as a window's session watches its disk; the next frame
  /// reads them. Only a page served by serve.mjs can.
  watch(roots, every = 500) {
    let stamps = null;
    const look = async () => {
      try {
        const now = await (await fetch(`/stamps?roots=${roots.join(",")}`)).json();
        if (stamps) {
          for (const [path, stamp] of Object.entries(now)) {
            if (stamps[path] !== stamp) {
              const bytes = new Uint8Array(await (await fetch(`/${path}`)).arrayBuffer());
              this.hands.push(() => this.entelechy.put(path, bytes));
            }
          }
        }
        stamps = now;
      } catch (error) {
        return;
      }
      setTimeout(look, every);
    };
    look();
  }
}

/// The Player with Entelechy in a worker (player-worker.js): the page keeps
/// its events, the pads and the sound card, and hands them over; loading,
/// preparing and every frame run in the worker, so they never hold the
/// page. The device draws on `shown`, handed to the worker; a frame drawn
/// on the CPU comes back to be put on `canvas`.
class EntelechyWorkerPlayer {
  constructor(worker, canvas, shown, pointer = "free") {
    this.worker = worker;
    this.canvas = canvas;
    this.shown = shown;
    this.pointer = pointer || "free";
    this.context = canvas.getContext("2d");
    this.said = [];
    this.onsaid = (line) => console.log(line);
    this.onpreparing = null;
    this.onloading = null;
    this.onfirstframe = null;
    this.backend = "";
    this.audio = null;
    this.startingSound = null;
    this.startingAudioContext = null;
    this.asked = new Map();
    this.next = 0;
    this.pads = "";
    this.downByCode = new Map();
    this.heldAt = [0, 0];
    this.swallowedButton = null;
    this.lockFailedOnce = false;
  }

  /// Opens a scene or a replay in a new worker, as `EntelechyPlayer.open`
  /// opens one in the page; `worker` is the URL of player-worker.js,
  /// `onpreparing` hears how many Kernels still wait to prepare; `trace`
  /// has the console told each pipeline the device is asked to compile,
  /// before and after. Resolves once the scene has loaded and its frames
  /// run.
  static openInWorker({ worker, glue, files, scene, replay, backend, pointer, canvas, shown, onpreparing, onloading, onfirstframe, trace, webgl, enforceComputeGpu = false }) {
    const at = new URL(worker || "player-worker.js", location.href);
    const host = new URL("entelechy-host.mjs", at).href;
    const player = new EntelechyWorkerPlayer(new Worker(at), canvas, shown, pointer);
    player.onpreparing = onpreparing || null;
    player.onloading = onloading || null;
    player.onfirstframe = onfirstframe || null;
    const offscreen = shown.transferControlToOffscreen();
    shown.style.display = "block";
    return new Promise((resolve, reject) => {
      player.worker.onmessage = ({ data }) => player.heard(data, resolve, reject);
      player.worker.onerror = (event) => reject(new Error(event.message || "the worker failed"));
      // A file given as its length stays with the page's server; the
      // worker reads it from there when it is read.
      const buffers = files.filter(([, bytes]) => typeof bytes !== "number").map(([, bytes]) => bytes.buffer);
      player.worker.postMessage(
        {
          open: { glue: new URL(glue, location.href).href, host, files, base: new URL(".", location.href).href, scene, replay, backend, canvas: offscreen, id: shown.id, trace: !!trace, webgl: !!webgl, enforceComputeGpu: !!enforceComputeGpu },
          size: player.fit(),
        },
        [offscreen, ...buffers],
      );
      player.listen();
    });
  }

  backendName() {
    return this.backend;
  }

  /// The window's size in device pixels: both canvases, and the worker's.
  fit() {
    const scale = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(this.canvas.clientWidth * scale));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * scale));
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    return { width, height, scale };
  }

  heard(data, opened, refused) {
    if (data.said !== undefined) {
      this.said.push(data.said);
      this.onsaid(data.said);
    } else if (data.preparing !== undefined) {
      if (this.onpreparing) this.onpreparing(data.preparing);
    } else if (data.loading !== undefined) {
      if (data.loading.backend) this.backend = data.loading.backend;
      if (this.onloading) this.onloading(data.loading);
    } else if (data.firstFrame) {
      if (this.onfirstframe) {
        const done = this.onfirstframe;
        this.onfirstframe = null;
        done();
      }
    } else if (data.opened) {
      if (typeof data.opened === "object" && data.opened.backend) this.backend = data.opened.backend;
      opened(this);
    } else if (data.presented !== undefined) {
      this.shown.style.display = data.presented ? "block" : "none";
    } else if (data.pointer !== undefined) {
      wear(this.canvas, data.pointer);
    } else if (data.pixels) {
      const image = this.context.createImageData(data.width, data.height);
      for (let i = 0; i < data.pixels.length; i++) {
        const word = data.pixels[i];
        image.data[i * 4] = (word >> 16) & 255;
        image.data[i * 4 + 1] = (word >> 8) & 255;
        image.data[i * 4 + 2] = word & 255;
        image.data[i * 4 + 3] = 255;
      }
      this.context.putImageData(image, 0, 0);
    } else if (data.failed !== undefined) {
      // The title holds what the page has room for; the console the whole.
      document.title = `Entelechy: ${data.failed}`;
      if (data.fatal) {
        const err = new Error(data.failed);
        if (data.code) err.code = data.code;
        if (data.reason) err.reason = data.reason;
        if (data.hasWebgl !== undefined) err.hasWebgl = data.hasWebgl;
        refused(err);
      } else {
        console.error(`Entelechy: ${data.failed}`);
      }
    } else if (data.stopped !== undefined) {
      this.onsaid(`stopped: ${data.stopped}`);
    } else if (data.answer !== undefined) {
      const asked = this.asked.get(data.answer);
      this.asked.delete(data.answer);
      if (!asked) return;
      if (data.error) {
        const error = new Error(data.error.message);
        error.line = data.error.line;
        error.column = data.error.column;
        asked.reject(error);
      } else {
        asked.resolve(data.ok);
      }
    }
  }

  /// One request of the creation protocol, answered between frames in
  /// the worker; the same promise `EntelechyPlayer.call` gives.
  call(op, fields = {}) {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.asked.set(id, { resolve, reject });
      this.worker.postMessage({ call: { id, op, fields } });
    });
  }

  /// Hands a file in again, as one changed on disk: the next sync reads it.
  put(path, bytes) {
    this.worker.postMessage({ put: path, bytes });
  }

  listen() {
    this.activeTouchId = null;
    const send = (message) => this.worker.postMessage(message);
    const releaseAll = () => {
      this.downByCode.clear();
      this.swallowedButton = null;
      this.activeTouchId = null;
      send({ release: true });
    };
    window.addEventListener("keydown", (event) => {
      const text = written(event);
      if (text) send({ typed: text });
      const key = codeKey(event);
      if (HELD.has(event.key) || HELD.has(key)) event.preventDefault();
      if (event.repeat || !key) return;
      if (event.code) this.downByCode.set(event.code, key);
      this.startSound().catch(() => {});
      send({ key, down: true });
    });
    window.addEventListener("keyup", (event) => {
      const key = (event.code && this.downByCode.get(event.code)) || codeKey(event);
      if (event.code) this.downByCode.delete(event.code);
      if (HELD.has(event.key) || HELD.has(key)) event.preventDefault();
      if (!key) return;
      send({ key, down: false });
    });
    window.addEventListener("blur", releaseAll);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) releaseAll();
    });
    document.addEventListener("pointerlockchange", () => {
      if (document.pointerLockElement === this.canvas) this.lockFailedOnce = false;
      else releaseAll();
    });
    const scale = () => window.devicePixelRatio || 1;
    const canvasPoint = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const maxX = Math.max(0, this.canvas.width - 1);
        const maxY = Math.max(0, this.canvas.height - 1);
        return [
          Math.min(maxX, Math.max(0, (event.clientX - rect.left) * (this.canvas.width / rect.width))),
          Math.min(maxY, Math.max(0, (event.clientY - rect.top) * (this.canvas.height / rect.height))),
        ];
      }
      const s = scale();
      return [event.offsetX * s, event.offsetY * s];
    };
    const clampHeld = (dx, dy) => {
      const mostX = Math.max(0, this.canvas.width - 1);
      const mostY = Math.max(0, this.canvas.height - 1);
      this.heldAt = [
        Math.min(mostX, Math.max(0, this.heldAt[0] + dx)),
        Math.min(mostY, Math.max(0, this.heldAt[1] + dy)),
      ];
      return this.heldAt;
    };
    // The page's canvas takes the pointer; the worker's draws over it.
    const releaseActiveTouch = (event) => {
      if (this.activeTouchId === null || event.pointerId !== this.activeTouchId) {
        return;
      }
      this.activeTouchId = null;
      if (this.swallowedButton === 0) {
        this.swallowedButton = null;
        return;
      }
      if (event.type === "pointerup") {
        const at = canvasPoint(event);
        this.heldAt = at;
        send({ pointer: at });
      }
      send({ button: 0, down: false });
    };
    window.addEventListener("pointerup", releaseActiveTouch);
    window.addEventListener("pointercancel", releaseActiveTouch);
    for (const target of [this.canvas, this.shown]) {
      target.style.touchAction = "none";
      target.style.webkitUserSelect = "none";
      target.style.webkitTouchCallout = "none";
      target.addEventListener("touchmove", (event) => event.preventDefault(), { passive: false });
      target.addEventListener("pointermove", (event) => {
        const isTouch = event.pointerType === "touch";
        if (isTouch && this.activeTouchId !== null && event.pointerId !== this.activeTouchId) {
          return;
        }
        const s = scale();
        if (document.pointerLockElement === this.canvas) {
          const [dx, dy] = [event.movementX * s, event.movementY * s];
          if (this.pointer === "lock") send({ pointerMoved: [dx, dy] });
          else send({ pointer: clampHeld(dx, dy) });
          return;
        }
        if (this.pointer === "lock") {
          if (event.buttons !== 0) send({ pointerMoved: [event.movementX * s, event.movementY * s] });
          return;
        }
        const at = canvasPoint(event);
        this.heldAt = at;
        send({ pointer: at });
      });
      target.addEventListener("pointerdown", (event) => {
        const isTouch = event.pointerType === "touch";
        if (isTouch) {
          if (this.activeTouchId !== null && this.activeTouchId !== event.pointerId) {
            event.preventDefault();
            return;
          }
          this.activeTouchId = event.pointerId;
        }
        this.canvas.focus({ preventScroll: true });
        event.preventDefault();
        this.startSound().catch(() => {});
        const at = canvasPoint(event);
        this.heldAt = at;
        const button = BUTTON[event.button] ?? 0;
        if (!isTouch && (this.pointer === "lock" || this.pointer === "hold") && document.pointerLockElement !== this.canvas) {
          const swallow = this.pointer === "lock" && !this.lockFailedOnce;
          lockPointer(this.canvas, () => {
            this.lockFailedOnce = true;
          });
          if (swallow) {
            this.swallowedButton = button;
            return;
          }
        }
        if (document.pointerLockElement !== this.canvas && target.setPointerCapture) {
          try {
            target.setPointerCapture(event.pointerId);
          } catch {}
        }
        if (this.pointer !== "lock" || isTouch) {
          send({ pointer: at });
        }
        send({ button, down: true });
      });
      const releasePointer = (event) => {
        const isTouch = event.pointerType === "touch";
        if (isTouch) {
          if (this.activeTouchId !== event.pointerId) {
            return;
          }
          this.activeTouchId = null;
        }
        const button = BUTTON[event.button] ?? 0;
        if (this.swallowedButton === button) {
          this.swallowedButton = null;
          return;
        }
        if (event.type === "pointerup" && (this.pointer !== "lock" || isTouch)) {
          const at = canvasPoint(event);
          this.heldAt = at;
          send({ pointer: at });
        }
        send({ button, down: false });
      };
      target.addEventListener("pointerup", releasePointer);
      target.addEventListener("pointercancel", releasePointer);
      target.addEventListener("lostpointercapture", releaseActiveTouch);
      target.addEventListener("contextmenu", (event) => event.preventDefault());
      target.addEventListener("wheel", (event) => {
        event.preventDefault();
        const unit = event.deltaMode === 1 ? 1 : 1 / 40;
        send({ wheel: [event.deltaX * unit, -event.deltaY * unit] });
      }, { passive: false });
    }
    new ResizeObserver(() => send({ size: this.fit() })).observe(this.canvas);
    // The pads, read each time the page draws, handed over when they change.
    const poll = () => {
      const seen = [];
      let rawPads = [];
      try { rawPads = navigator.getGamepads ? navigator.getGamepads() : []; } catch {}
      for (const pad of rawPads || []) {
        if (!isUsableGamepad(pad)) continue;
        const rawBtns = pad.buttons || [];
        const rawAxes = pad.axes || [];
        seen.push({
          index: pad.index,
          buttons: Array.from(rawBtns, (button) => Boolean(button && (button.pressed || button.value > 0.5))),
          // A page's stick reads down as positive; the play's up is.
          axes: [
            Number.isFinite(rawAxes[0]) ? rawAxes[0] : 0,
            Number.isFinite(rawAxes[1]) ? -rawAxes[1] : 0,
            Number.isFinite(rawAxes[2]) ? rawAxes[2] : 0,
            Number.isFinite(rawAxes[3]) ? -rawAxes[3] : 0,
            Number.isFinite(rawBtns[6]?.value) ? rawBtns[6].value : 0,
            Number.isFinite(rawBtns[7]?.value) ? rawBtns[7].value : 0,
          ],
        });
      }
      const now = JSON.stringify(seen);
      if (now !== this.pads) {
        this.pads = now;
        send({ pads: seen });
      }
      requestAnimationFrame(poll);
    };
    requestAnimationFrame(poll);
  }

  /// Opens the sound card at the person's first touch, as a page may, and
  /// hands its worklet's port to the worker, which plays into it.
  async startSound() {
    if (this.audio) {
      if (this.audio.context.state === "suspended") {
        this.audio.context.resume().catch(() => {});
      }
      return;
    }
    if (this.startingSound) {
      if (this.startingAudioContext?.state === "suspended") {
        this.startingAudioContext.resume().catch(() => {});
      }
      return this.startingSound;
    }
    let context;
    try {
      context = new AudioContext({ latencyHint: "playback" });
    } catch {
      context = new AudioContext();
    }
    this.startingAudioContext = context;
    if (context.state === "suspended") {
      context.resume().catch(() => {});
    }
    this.startingSound = (async () => {
      try {
        await context.audioWorklet.addModule(WORKLET_URL);
        const node = new AudioWorkletNode(context, "entelechy-sound", { outputChannelCount: [2] });
        node.connect(context.destination);
        this.audio = { context, node };
        context.addEventListener("statechange", () => {
          this.worker.postMessage({ soundRunning: context.state === "running" });
        });
        if (context.state === "suspended") {
          context.resume().catch(() => {});
        }
        this.worker.postMessage(
          { sound: node.port, rate: context.sampleRate, running: context.state === "running" },
          [node.port],
        );
      } catch (error) {
        await context.close().catch(() => {});
        throw error;
      } finally {
        this.startingAudioContext = null;
        this.startingSound = null;
      }
    })();
    return this.startingSound;
  }
}

EntelechyPlayer.openInWorker = (options) => EntelechyWorkerPlayer.openInWorker(options);

globalThis.EntelechyPlayer = EntelechyPlayer;
globalThis.EntelechyWorkerPlayer = EntelechyWorkerPlayer;
})();
