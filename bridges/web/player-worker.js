// Entelechy's Player in a worker: Entelechy itself (WebAssembly), its Kernels
// prepared in turns, and the play's frames, all off the page's thread, so a
// scene loading or a frame waiting for the device never holds the page.
// The page keeps what only a page has (`EntelechyPlayer.openInWorker` in
// player.js): its events, the Gamepad API and the sound card, handed here
// as messages; the device draws on the canvas the page handed over (an
// OffscreenCanvas, kept in `entelechy_canvases` by its id, where
// Entelechy's present finds it). A classic worker script beside entelechy.js.

importScripts("entelechy.js");

const { EntelechyInPage } = Entelechy;

/// The play's names for the Gamepad API's standard buttons; the triggers
/// (6, 7) are axes.
const PAD_BUTTONS = [
  "south", "east", "west", "north", "left_shoulder", "right_shoulder", null, null,
  "select", "start", "left_thumb", "right_thumb", "up", "down", "left", "right",
];

self.entelechy_canvases = {};

let entelechy = null;
let x = null;
let frame, present, pixels, sound;
let shown = "";
let size = { width: 1, height: 1, scale: 1 };
// What the page handed over since the last frame, handed to the play then:
// a frame waiting on the device has Entelechy suspended.
let hands = [];
// Requests of the creation protocol, answered between frames.
let requests = [];
let pads = new Map();
let sounding = null;
let held = 0;
let audioPostedTotal = 0;
let audioGen = 0;
let audioReport = { fill: 0, received: 0, atMs: 0 };
// The samples the card may hold, as the Player's ring: six of the first
// block (`BLOCKS_AHEAD`), set when it comes.
let ring = 0;
let failed = "";
let running = false;
let shownFirst = false;

/// The blocks the card holds at most, as the Player's ring.
const BLOCKS_AHEAD = 6;

function audioRunning() {
  return Boolean(sounding && sounding.running !== false);
}

function resetAudioQueue() {
  audioGen += 1;
  audioPostedTotal = 0;
  held = 0;
  audioReport = { fill: 0, received: 0, atMs: performance.now() };
  if (sounding?.port) {
    try {
      sounding.port.postMessage({ clear: true, gen: audioGen });
    } catch {}
  }
}

function queuedAudioFrames() {
  if (!audioRunning()) {
    held = 0;
    return 0;
  }
  const inFlight = Math.max(0, audioPostedTotal - audioReport.received);
  const elapsedS = audioReport.atMs > 0 ? Math.max(0, (performance.now() - audioReport.atMs) / 1000) : 0;
  held = Math.max(0, Math.round(audioReport.fill + inFlight - elapsedS * sounding.rate));
  return held;
}
/// What a step answers when the card is still ahead: no frame was made.
const AHEAD = "ahead";

const post = (message, transfer) => self.postMessage(message, transfer || []);

function say() {
  const said = entelechy.text(x.entelechy_play_said(entelechy.session));
  for (const line of said.split("\n").filter(Boolean)) post({ said: line });
}

function withText(text, use) {
  return entelechy.withText(text, use);
}

/// The pads as the page last saw them: what changed is handed to the play.
function padsNow(seen) {
  const session = entelechy.session;
  const active = new Set();
  for (const pad of seen) {
    active.add(pad.index);
    const last = pads.get(pad.index) || { buttons: [], axes: [] };
    pad.buttons.forEach((pressed, at) => {
      const name = PAD_BUTTONS[at];
      if (name && last.buttons[at] !== pressed) withText(name, (t) => x.entelechy_play_pad(session, t, pressed ? 1 : 0));
    });
    ["left_x", "left_y", "right_x", "right_y", "left_trigger", "right_trigger"].forEach((name, at) => {
      if (last.axes[at] !== pad.axes[at]) withText(name, (t) => x.entelechy_play_axis(session, t, pad.axes[at]));
    });
    pads.set(pad.index, pad);
  }
  for (const [idx, last] of pads.entries()) {
    if (active.has(idx)) continue;
    PAD_BUTTONS.forEach((name, at) => {
      if (name && last.buttons[at]) withText(name, (t) => x.entelechy_play_pad(session, t, 0));
    });
    ["left_x", "left_y", "right_x", "right_y", "left_trigger", "right_trigger"].forEach((name, at) => {
      if (last.axes[at]) withText(name, (t) => x.entelechy_play_axis(session, t, 0));
    });
    pads.delete(idx);
  }
  x.entelechy_play_pads(session, seen.length);
}

async function answer() {
  const asked = requests;
  requests = [];
  for (const { id, op, fields } of asked) {
    try {
      post({ answer: id, ok: await entelechy.callNow(op, fields) });
    } catch (error) {
      post({ answer: id, error: { message: error.message, line: error.line, column: error.column } });
    }
  }
}

async function step() {
  const session = entelechy.session;
  for (const hand of hands.splice(0)) hand();
  await answer();
  say();
  // With sound, the card sets the pace, as the Player's ring does: a
  // frame is made while its ring has room for a frame's worth at 60 Hz,
  // and asked again soon (`AHEAD`) while it has not.
  const audioActive = audioRunning();
  const queued = audioActive ? queuedAudioFrames() : 0;
  if (audioActive && ring && queued + sounding.rate / 60 > ring) return AHEAD;
  // What the card holds, which the frame's `queued()` reads.
  x.entelechy_play_sound_queued(session, queued);
  const framed = await frame(session, size.width, size.height, size.scale, audioActive ? sounding.rate : 0);
  say();
  if (framed === 0) {
    await show();
    await play();
    const look = entelechy.pointerLook();
    if (look !== null) post({ pointer: look }, look === "system" ? [] : [look.rgba.buffer]);
    if (!shownFirst) {
      shownFirst = true;
      post({ firstFrame: true });
    }
  } else if (framed === 1) {
    post({ preparing: x.entelechy_play_preparing(session) });
  } else if (framed < 0) {
    const error = entelechy.text(x.entelechy_error(session));
    if (error !== failed) post({ failed: error });
    failed = error;
  }
}

/// The picture: from the device on the handed-over canvas, else drawn on
/// the CPU and handed to the page.
async function show() {
  const session = entelechy.session;
  const presented = await withText(shown, (id) => present(session, id));
  post({ presented: presented === 0 });
  if (presented === 0) return;
  const pointer = await pixels(session, size.width, size.height);
  if (!pointer) return;
  const words = new Uint32Array(x.memory.buffer, pointer, size.width * size.height).slice();
  post({ pixels: words, width: size.width, height: size.height }, [words.buffer]);
}

/// The frame's sound, to the card's worklet through the port the page
/// handed over.
async function play() {
  if (!audioRunning()) return;
  const field = x.entelechy_alloc(36);
  try {
    if ((await sound(entelechy.session, field)) !== 0) return;
    const [words, , , , count, stride] = new Uint32Array(x.memory.buffer, field, 9);
    if (!count || !stride) return;
    const samples = new Float32Array(new Float32Array(x.memory.buffer, words, count * stride));
    if (!ring) ring = Math.max(count * BLOCKS_AHEAD, Math.floor(sounding.rate * 0.12), 4800);
    audioPostedTotal += count;
    sounding.port.postMessage({ samples, channels: stride, gen: audioGen }, [samples.buffer]);
    queuedAudioFrames();
  } finally {
    x.entelechy_free(field, 36);
  }
}

const next = (work) =>
  typeof self.requestAnimationFrame === "function" ? self.requestAnimationFrame(work) : setTimeout(work, 16);

function run() {
  if (running) return;
  running = true;
  const loop = async () => {
    let stepped;
    try {
      stepped = await entelechy.inTurn(step);
    } catch (error) {
      post({ stopped: error.message });
      running = false;
      return;
    }
    if (stepped === AHEAD) setTimeout(loop, 1);
    else next(loop);
  };
  next(loop);
}

async function open({ glue, host, files, base, scene, replay, backend, canvas, id, trace, webgl, enforceComputeGpu }) {
  // Entelechy's device tells the console each pipeline it compiles.
  self.entelechy_trace = !!trace;
  self.entelechy_webgl_only = !!webgl;
  self.entelechy_webgl_canvas = canvas || null;
  entelechy = await EntelechyInPage.load(glue, host);
  x = entelechy.x;
  const promising = (name) =>
    typeof x[name] !== "function"
      ? null
      : typeof WebAssembly.promising === "function"
        ? WebAssembly.promising(x[name])
        : x[name];
  frame = promising("entelechy_play_frame");
  present = promising("entelechy_play_present");
  pixels = promising("entelechy_play_pixels");
  sound = promising("entelechy_play_sound");
  shown = id;
  self.entelechy_canvases[id] = canvas;
  canvas.width = size.width;
  canvas.height = size.height;
  // A file given as its length stays with the page, read from `base`.
  self.entelechy_files_base = base;
  for (const [path, bytes] of files) {
    if (typeof bytes === "number") entelechy.putElsewhere(path, bytes);
    else entelechy.put(path, bytes);
  }
  entelechy.onpreparing = (left) => post({ preparing: left });
  entelechy.onloading = (info) => post({ loading: info });
  const on = backend || "best";
  if (replay) await entelechy.openReplay(replay, on);
  else await entelechy.open(scene, on, { enforceComputeGpu: !!enforceComputeGpu });
  say();
  post({ opened: { backend: entelechy.backend() } });
  run();
}

self.onmessage = ({ data }) => {
  if (data.open) {
    size = data.size;
    open(data.open).catch((error) =>
      post({
        failed: error.message,
        code: error.code,
        reason: error.reason,
        hasWebgl: error.hasWebgl,
        fatal: true,
      }),
    );
    return;
  }
  if (data.size) {
    size = data.size;
    const canvas = self.entelechy_canvases[shown];
    if (canvas) {
      canvas.width = size.width;
      canvas.height = size.height;
    }
    return;
  }
  if (data.call) {
    requests.push(data.call);
    return;
  }
  if (!entelechy || !entelechy.session) return;
  const session = () => entelechy.session;
  if (data.typed) hands.push(() => withText(data.typed, (t) => x.entelechy_play_typed(session(), t)));
  else if (data.key) hands.push(() => withText(data.key, (t) => x.entelechy_play_key(session(), t, data.down ? 1 : 0)));
  else if (data.pointer) hands.push(() => x.entelechy_play_pointer(session(), data.pointer[0], data.pointer[1]));
  else if (data.pointerMoved) hands.push(() => x.entelechy_play_pointer_moved && x.entelechy_play_pointer_moved(session(), data.pointerMoved[0], data.pointerMoved[1]));
  else if (data.release) hands.push(() => x.entelechy_play_release && x.entelechy_play_release(session()));
  else if (data.button !== undefined) hands.push(() => x.entelechy_play_button(session(), data.button, data.down ? 1 : 0));
  else if (data.wheel) hands.push(() => x.entelechy_play_wheel(session(), data.wheel[0], data.wheel[1]));
  else if (data.pads) hands.push(() => padsNow(data.pads));
  else if (data.put) hands.push(() => entelechy.put(data.put, data.bytes));
  else if (data.soundRunning !== undefined) {
    if (sounding) {
      sounding.running = Boolean(data.soundRunning);
      resetAudioQueue();
    }
  }
  else if (data.sound) {
    sounding = { port: data.sound, rate: data.rate, running: data.running !== false };
    audioGen += 1;
    audioPostedTotal = 0;
    held = 0;
    audioReport = { fill: 0, received: 0, atMs: performance.now() };
    sounding.port.postMessage({ clear: true, gen: audioGen });
    sounding.port.onmessage = (event) => {
      const d = event.data;
      if (d && typeof d === "object") {
        if (typeof d.gen === "number" && d.gen !== audioGen) return;
        audioReport = { fill: d.fill || 0, received: d.received || 0, atMs: performance.now() };
        queuedAudioFrames();
      } else if (typeof d === "number") {
        held = d;
      }
    };
    hands.push(() => withText(`${data.rate} Hz`, (t) => x.entelechy_play_sound_opened(session(), t)));
  }
};
