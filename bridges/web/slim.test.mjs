// Regression test for the slim (`--no-default-features`) WebAssembly capsule
// runtime under Node 22+ (no Chrome required). Verifies:
//   1. The slim `.wasm` exports `__indirect_function_table` (`--keep-lld-exports`)
//      and all required capsule/play/save C ABI functions.
//   2. `EntelechyInPage` (`bridges/web/entelechy.js`) constructs cleanly under
//      strict JSPI (`WebAssembly.promising` throwing on non-function inputs)
//      when optional `full`-only exports are absent.
//   3. A signed `.entc` PQ capsule verifies, opens, compiles its kernels into
//      `__indirect_function_table`, evaluates a frame, and renders lit pixels.
//   4. `Entelechy.host().load()` logs an actionable `--keep-lld-exports` error
//      when `__indirect_function_table` is missing.
//
// Usage:
//   node bridges/web/slim.test.mjs --glue <path/to/entelechy_single.js> \
//                                  --capsule <path/to/world.entc>

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const option = (name) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : null;
};

const gluePath = option("--glue");
const capsulePath = option("--capsule");
assert(gluePath, "--glue <path/to/entelechy_single.js> is required");
assert(capsulePath, "--capsule <path/to/world.entc> is required");

const resolvedGlue = resolve(gluePath);
const wasmPath = resolvedGlue.replace(/\.js$/, "_bg.wasm");
const wasmBytes = readFileSync(wasmPath);
const capsuleBytes = new Uint8Array(readFileSync(resolve(capsulePath)));

// 1. Verify required slim WASM exports, including `--keep-lld-exports` table.
const module = new WebAssembly.Module(wasmBytes);
const moduleExports = WebAssembly.Module.exports(module);
const byName = new Map(moduleExports.map((e) => [e.name, e.kind]));
assert.equal(
  byName.get("__indirect_function_table"),
  "table",
  "slim wasm must export __indirect_function_table (build with wasm-bindgen --keep-lld-exports)",
);
assert.equal(byName.get("memory"), "memory", "slim wasm must export memory");
for (const fn of [
  "entelechy_alloc",
  "entelechy_free",
  "entelechy_open_capsule_owned",
  "entelechy_capsule_trust_json",
  "entelechy_play_frame",
  "entelechy_play_pixels",
  "entelechy_play_sound",
  "entelechy_save_flush",
  "entelechy_close",
]) {
  assert.equal(byName.get(fn), "function", `slim wasm must export function ${fn}`);
}
console.log("ok: slim wasm exports __indirect_function_table and capsule ABI");

// 2. Load `bridges/web/entelechy.js` under a strict JSPI `WebAssembly.promising`
//    shim (matching Chrome's TypeError on non-function arguments).
const strictPromising = (fn) => {
  if (typeof fn !== "function") {
    throw new TypeError("WebAssembly.promising(): argument 0 must be a function");
  }
  return (...a) => Promise.resolve(fn(...a));
};
const sandbox = {
  console,
  performance,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  TextEncoder,
  TextDecoder,
  Uint8Array,
  Uint32Array,
  Float32Array,
  Int32Array,
  DataView,
  ArrayBuffer,
  URL,
  Blob,
  Map,
  Set,
  Promise,
  Error,
  TypeError,
  WebAssembly: {
    Module: WebAssembly.Module,
    Instance: WebAssembly.Instance,
    Memory: WebAssembly.Memory,
    Table: WebAssembly.Table,
    Global: WebAssembly.Global,
    CompileError: WebAssembly.CompileError,
    LinkError: WebAssembly.LinkError,
    RuntimeError: WebAssembly.RuntimeError,
    instantiate: WebAssembly.instantiate.bind(WebAssembly),
    compile: WebAssembly.compile.bind(WebAssembly),
    validate: WebAssembly.validate.bind(WebAssembly),
    promising: strictPromising,
  },
};
sandbox.globalThis = sandbox;
vm.runInNewContext(readFileSync(resolve(here, "entelechy.js"), "utf8"), sandbox, {
  filename: "entelechy.js",
});
const { EntelechyInPage, host } = sandbox.Entelechy;

// 3. Verify actionable diagnostic when `__indirect_function_table` is absent.
const errors = [];
sandbox.console = { ...console, error: (msg) => errors.push(String(msg)) };
const brokenHost = host(() => ({ exports: { memory: new WebAssembly.Memory({ initial: 1 }) } }));
assert.equal(brokenHost.load(0, 8, 0, 0, 1), -1, "missing table must return -1");
assert(
  errors.some((m) => m.includes("__indirect_function_table") && m.includes("--keep-lld-exports")),
  `expected actionable table diagnostic, got: ${errors.join(" | ")}`,
);
sandbox.console = console;
console.log("ok: missing __indirect_function_table logs actionable diagnostic");

// 4. Instantiate the real slim WASM via its wasm-bindgen glue, pointing
//    `"entelechy"` imports at `host(() => instance)`.
let boundExports = null;
const hosted = host(() => ({ exports: boundExports }));
const hostModuleUrl = `data:text/javascript;base64,${Buffer.from(
  `const h = globalThis.__entelechy_slim_test_host;\n` +
    `export const { load, unload, wait, wake, now, fetch, fetch_start, fetch_state, fetch_copy, fetch_end } = h;\n`,
).toString("base64")}`;
globalThis.__entelechy_slim_test_host = hosted;

const patchedGlue = readFileSync(resolvedGlue, "utf8").replaceAll(
  'from "entelechy"',
  `from ${JSON.stringify(hostModuleUrl)}`,
);
const glueUrl = `data:text/javascript;base64,${Buffer.from(patchedGlue).toString("base64")}`;
const glueMod = await import(glueUrl);
const rawExports = await glueMod.default({ module_or_path: wasmBytes });
boundExports = rawExports;

// 5. Construct `EntelechyInPage` over the slim exports under strict JSPI.
const page = new EntelechyInPage(rawExports);
assert.equal(page.open_files, null, "slim build omits open_files");
assert.equal(page.files, 0, "slim build sets files handle to 0");
assert(typeof page.open_capsule === "function", "slim build exposes open_capsule");
console.log("ok: EntelechyInPage boots on slim wasm under strict JSPI");

// 6. Open the signed `.entc` PQ capsule on JIT, run frame 0, and verify lit pixels.
const trust = await page.openCapsule(capsuleBytes, "jit");
assert(trust && trust.suite, "capsule trust provenance should be populated");
assert.equal(trust.sandboxed, true, "capsule must run in zero-trust sandbox");

const framed = await page.play_frame(page.session, 64, 64, 1, 0);
assert.equal(
  framed,
  0,
  `slim JIT first frame failed: ${framed < 0 ? page.text(rawExports.entelechy_error(page.session)) : framed}`,
);
const ptr = rawExports.entelechy_play_pixels(page.session, 64, 64);
assert(ptr !== 0, "entelechy_play_pixels returned null");
const pixels = new Uint32Array(rawExports.memory.buffer, ptr, 64 * 64);
let lit = 0;
for (let i = 0; i < pixels.length; i++) {
  if ((pixels[i] & 0x00ffffff) !== 0) lit++;
}
assert(lit > 0, "slim JIT rendered an all-black frame");
page.close();
console.log(`ok: slim capsule rendered ${lit}/4096 lit pixels (suite=${trust.suite})`);

// 7. Verify mobile continuous touch-drag guards in `play.html`, `single.html`,
//    and `EntelechyPlayer.listen()` (`touch-action: none`, non-passive
//    `touchmove` preventDefault, and primary-touch `activeTouchId` isolation).
for (const pageFile of ["play.html", "single.html"]) {
  const html = readFileSync(resolve(here, pageFile), "utf8");
  assert(
    html.includes("touch-action: none") && html.includes("overscroll-behavior: none"),
    `${pageFile} must disable native touch panning and overscroll for continuous dragging`,
  );
}
const mockListeners = (target) => {
  const map = new Map();
  target.addEventListener = (type, fn, opts) => {
    if (!map.has(type)) map.set(type, []);
    map.get(type).push({ fn, opts });
  };
  target.removeEventListener = (type, fn) => {
    const list = map.get(type);
    if (!list) return;
    const at = list.findIndex((item) => item.fn === fn);
    if (at >= 0) list.splice(at, 1);
  };
  target.emit = (type, ev) => {
    for (const item of map.get(type) || []) item.fn(ev);
  };
  target._listeners = map;
  return target;
};
const mockWindow = mockListeners({ devicePixelRatio: 1 });
const mockDocument = mockListeners({ hidden: false, pointerLockElement: null });
const mockCanvas = mockListeners({
  width: 270,
  height: 480,
  clientWidth: 270,
  clientHeight: 480,
  style: {},
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 270, height: 480 }),
  getContext: () => ({}),
  focus: () => {},
  setPointerCapture: () => {},
});
const mockShown = mockListeners({ width: 270, height: 480, style: {} });
const playerSandbox = {
  ...sandbox,
  window: mockWindow,
  document: mockDocument,
  Element: class {},
  ResizeObserver: class { observe() {} disconnect() {} },
  navigator: { getGamepads: () => [] },
  URL: { ...URL, createObjectURL: () => "blob:mock", revokeObjectURL: () => {} },
  Entelechy: sandbox.Entelechy,
};
playerSandbox.globalThis = playerSandbox;
vm.runInNewContext(readFileSync(resolve(here, "player.js"), "utf8"), playerSandbox, {
  filename: "player.js",
});
const events = [];
const stubPlayer = Object.create(playerSandbox.EntelechyPlayer.prototype);
Object.assign(stubPlayer, {
  canvas: mockCanvas,
  shown: mockShown,
  pointer: "free",
  hands: [],
  cleanups: [],
  downByCode: new Map(),
  swallowedButton: null,
  heldAt: [0, 0],
  running: true,
  disposed: false,
  lastTouchMode: false,
  touchPoints: new Map(),
  touchGesture: null,
  activeTouchId: null,
  longPressTimer: 0,
  longPressOrigin: null,
  longPressFired: false,
  entelechy: { session: 1 },
  x: {
    entelechy_play_pointer: (_s, x, y) => events.push(["move", x, y]),
    entelechy_play_button: (_s, b, d) => events.push(["btn", b, d]),
    entelechy_play_release: () => events.push(["release"]),
    entelechy_play_wheel: (_s, dx, dy) => events.push(["wheel", dx, Math.sign(dy)]),
  },
  startSound: () => Promise.resolve(),
  studioActive: () => false,
  studioWantsPointerFree: () => false,
  setStudioTouchMode: () => {},
  syncVirtualKeyboard: () => {},
  run: () => {},
});
stubPlayer.listen();
assert.equal(mockCanvas.style.touchAction, "none", "listen() must set canvas.style.touchAction = 'none'");
const tmRegs = mockCanvas._listeners.get("touchmove") || [];
assert(
  tmRegs.some((r) => r.opts && r.opts.passive === false),
  "listen() must register non-passive touchmove guard",
);
let tmPrevented = false;
mockCanvas.emit("touchmove", { preventDefault: () => { tmPrevented = true; } });
assert.equal(tmPrevented, true, "touchmove must call preventDefault()");

// Primary single-finger drag coalesces pointer moves and handles idempotent window pointerup + lostpointercapture.
mockCanvas.emit("pointerdown", { pointerType: "touch", pointerId: 1, button: 0, clientX: 40, clientY: 100, preventDefault: () => {} });
mockCanvas.emit("pointermove", { pointerType: "touch", pointerId: 1, clientX: 120, clientY: 100 });
mockCanvas.emit("pointermove", { pointerType: "touch", pointerId: 1, clientX: 200, clientY: 100 });
const primaryUp = { type: "pointerup", pointerType: "touch", pointerId: 1, button: 0, clientX: 200, clientY: 100 };
mockCanvas.emit("pointerup", primaryUp);
// Bubbled pointerup to window and subsequent lostpointercapture must be idempotent (no duplicate release).
mockWindow.emit("pointerup", primaryUp);
mockCanvas.emit("lostpointercapture", { type: "lostpointercapture", pointerType: "touch", pointerId: 1, button: 0 });
for (const fn of stubPlayer.hands) fn();
stubPlayer.hands.length = 0;
assert.deepEqual(events, [
  ["move", 40, 100],
  ["btn", 0, 1],
  ["move", 200, 100],
  ["move", 200, 100],
  ["btn", 0, 0],
]);

// Two-finger pinch promotes cleanly via release + wheel and clears gesture state once both fingers lift.
events.length = 0;
mockCanvas.emit("pointerdown", { pointerType: "touch", pointerId: 10, button: 0, clientX: 50, clientY: 100, preventDefault: () => {} });
mockCanvas.emit("pointerdown", { pointerType: "touch", pointerId: 11, button: 0, clientX: 150, clientY: 100, preventDefault: () => {} });
mockCanvas.emit("pointermove", { pointerType: "touch", pointerId: 11, clientX: 220, clientY: 100 });
mockCanvas.emit("pointerup", { type: "pointerup", pointerType: "touch", pointerId: 11, button: 0, clientX: 220, clientY: 100 });
mockCanvas.emit("pointerup", { type: "pointerup", pointerType: "touch", pointerId: 10, button: 0, clientX: 50, clientY: 100 });
for (const fn of stubPlayer.hands) fn();
stubPlayer.hands.length = 0;
assert.deepEqual(events, [
  ["move", 50, 100],
  ["btn", 0, 1],
  ["release"],
  ["wheel", 0, 1],
]);
assert.equal(stubPlayer.touchGesture, null, "pinch gesture must reset when all touch points lift");

// Lost pointer capture without pointerup must release activeTouchId so the next drag works.
events.length = 0;
mockCanvas.emit("pointerdown", { pointerType: "touch", pointerId: 3, button: 0, clientX: 30, clientY: 50, preventDefault: () => {} });
mockCanvas.emit("lostpointercapture", { type: "lostpointercapture", pointerType: "", pointerId: 3, button: -1 });
// Stale pointerup after capture loss must not emit a duplicate release.
mockCanvas.emit("pointerup", { type: "pointerup", pointerType: "touch", pointerId: 3, button: 0, clientX: 30, clientY: 50 });
mockCanvas.emit("pointerdown", { pointerType: "touch", pointerId: 4, button: 0, clientX: 80, clientY: 90, preventDefault: () => {} });
// Finger lifts outside canvas when setPointerCapture failed: window pointerup releases it cleanly.
mockWindow.emit("pointerup", { type: "pointerup", pointerType: "touch", pointerId: 4, button: 0, clientX: 95, clientY: 90 });
for (const fn of stubPlayer.hands) fn();
assert.deepEqual(events, [
  ["move", 30, 50],
  ["btn", 0, 1],
  ["btn", 0, 0],
  ["move", 80, 90],
  ["btn", 0, 1],
  ["move", 95, 90],
  ["btn", 0, 0],
]);
const singleSrc = readFileSync(resolve(here, "single.js"), "utf8");
assert(
  singleSrc.includes('"lostpointercapture"') && singleSrc.includes('window.addEventListener("pointerup"'),
  "single.js must release stuck touch drags on lostpointercapture and window pointerup",
);
console.log("ok: web player disables touch panning, handles drag/pinch, and recovers capture loss");

// 8. Verify WebGL2 bridge packed sampler uniform name and context-loss guards
//    in both `entelechy.js` and `single.js`.
for (const bridgeFile of ["entelechy.js", "single.js"]) {
  const src = readFileSync(resolve(here, bridgeFile), "utf8");
  assert(
    src.includes('getUniformLocation(prog, "u_inputs_packed")'),
    `${bridgeFile} must bind packed sampler uniform "u_inputs_packed"`,
  );
  assert(
    !src.includes('getUniformLocation(prog, "u_packed")'),
    `${bridgeFile} must not look up mismatched uniform name "u_packed"`,
  );
  assert(
    src.includes("gl.isContextLost()") && src.includes("WebGL2 context was lost"),
    `${bridgeFile} must guard WebGL2 host operations against silent context loss`,
  );
}
console.log("ok: webgl2 host binds u_inputs_packed and guards context loss");

// 9. Verify startSound() calls AudioContext.resume() synchronously BEFORE
//    awaiting audioWorklet.addModule() and never deadlocks when an initial
//    autoplay-blocked resume() promise stays pending.
{
  const order = [];
  let releaseWorklet;
  let unblockResume;
  let resumeCalls = 0;
  let stateListeners = [];
  class MockAudioContext {
    constructor() {
      this.state = "suspended";
      this.sampleRate = 48000;
      this.currentTime = 0;
      this.destination = {};
      this.audioWorklet = {
        addModule: () => new Promise((r) => {
          order.push("addModule");
          releaseWorklet = r;
        }),
      };
    }
    resume() {
      resumeCalls += 1;
      order.push(`resume#${resumeCalls}`);
      if (resumeCalls < 3) {
        // Autoplay-blocked: stays pending forever without a real gesture.
        return new Promise(() => {});
      }
      return new Promise((r) => {
        unblockResume = () => {
          this.state = "running";
          for (const fn of stateListeners) fn();
          r();
        };
      });
    }
    addEventListener(type, fn) {
      if (type === "statechange") stateListeners.push(fn);
    }
    close() { return Promise.resolve(); }
  }
  class MockAudioWorkletNode {
    constructor() {
      this.port = { postMessage() {}, onmessage: null };
    }
    connect() {}
  }
  const prevAC = playerSandbox.AudioContext;
  const prevAWN = playerSandbox.AudioWorkletNode;
  playerSandbox.AudioContext = MockAudioContext;
  playerSandbox.AudioWorkletNode = MockAudioWorkletNode;

  const audioStub = Object.create(playerSandbox.EntelechyPlayer.prototype);
  audioStub.audio = null;
  audioStub.startingSound = null;
  audioStub.startingAudioContext = null;
  audioStub.audioMuted = false;
  audioStub.audioGen = 0;
  audioStub.audioPostedTotal = 0;
  audioStub.audioReport = { fill: 0, received: 0, at: 0 };
  audioStub.hands = [];
  audioStub.wake = () => {};
  audioStub.resetAudioQueue = () => {};
  audioStub.queuedAudioFrames = () => 0;
  audioStub.entelechy = { session: 1, withText: (_s, fn) => fn(0) };
  audioStub.x = { entelechy_play_sound_opened() {} };

  // First call: resume#1 MUST run synchronously before addModule().
  const p1 = audioStub.startSound();
  assert.deepEqual(order.slice(0, 2), ["resume#1", "addModule"], "resume() must run synchronously before addModule()");

  // Second gesture while addModule is still loading must invoke resume#2 synchronously.
  audioStub.startSound();
  assert.equal(resumeCalls, 2, "gesture during in-flight startSound must retry resume()");

  // Complete addModule while resume() is still autoplay-blocked: startSound must resolve (no deadlock!).
  releaseWorklet();
  await p1;
  assert(audioStub.audio !== null, "audio node must finish wiring even while context is still suspended");
  assert.equal(audioStub.startingSound, null, "startingSound must clear so subsequent gestures can unlock");

  // Third gesture unlocks AudioContext to running cleanly.
  const prevCalls = resumeCalls;
  audioStub.startSound();
  assert(resumeCalls > prevCalls, "subsequent gesture must call resume() on suspended audio context");
  if (unblockResume) unblockResume();
  assert.equal(audioStub.audio.context.state, "running", "subsequent gesture must unlock suspended AudioContext");

  assert(
    singleSrc.includes("this.startingAudioContext = context;") &&
      singleSrc.indexOf("context.resume()") < singleSrc.indexOf("context.audioWorklet.addModule"),
    "single.js must call context.resume() before awaiting audioWorklet.addModule",
  );

  playerSandbox.AudioContext = prevAC;
  playerSandbox.AudioWorkletNode = prevAWN;
}
console.log("ok: web player unlocks AudioContext synchronously and never deadlocks on suspended resume");
console.log("RESULT: ok");

