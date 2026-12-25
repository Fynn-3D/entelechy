// Runs the bridge's test page headless: serves the text and voxel examples,
// serves the repository's files to the page over HTTP (for Entelechy in the
// page, when `--glue` names what `wasm-bindgen` wrote for it), opens test.html in a
// headless Chrome over the DevTools protocol, waits for its RESULT line,
// prints the page's log, and exits 0 when it passed. Node 22 or later
// (for its WebSocket) and a Chrome; nothing installed.
//
//   node bridges/web/test.mjs [--entelechy target/release/entelechy] [--chrome <path>]
//                             [--glue target/page/entelechy_ffi.js]

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { serve as serveFiles } from "./serve.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : fallback;
};
const entelechy = resolve(root, option("--entelechy", "target/release/entelechy"));
const chrome = option(
  "--chrome",
  process.platform === "darwin"
    ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    : "google-chrome",
);

/// Starts `entelechy serve` on a free port and resolves with the port. It
/// admits a page opened from a file, as the README says to.
function serve(scene, backend) {
  return new Promise((resolvePort, reject) => {
    const listen = ["--listen", "127.0.0.1:0", "--allow-origin", "null"];
    const child = spawn(entelechy, ["serve", join(root, scene), "--backend", backend, ...listen], {
      stdio: ["pipe", "ignore", "pipe"],
    });
    let text = "";
    child.log = () => text;
    child.stderr.on("data", (chunk) => {
      text += chunk;
      const match = text.match(/listening on 127\.0\.0\.1:(\d+)/);
      if (match) resolvePort({ child, port: Number(match[1]) });
    });
    child.on("exit", (code) => reject(new Error(`${scene} exited with ${code}: ${text}`)));
  });
}

/// Launches Chrome headless with remote debugging and resolves with the
/// browser's DevTools socket URL.
function launch(profile) {
  return new Promise((resolveUrl, reject) => {
    const child = spawn(
      chrome,
      ["--headless=new", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"],
      { stdio: ["ignore", "ignore", "pipe"] },
    );
    let text = "";
    child.stderr.on("data", (chunk) => {
      text += chunk;
      const match = text.match(/DevTools listening on (ws:\/\/\S+)/);
      if (match) resolveUrl({ child, url: match[1] });
    });
    child.on("exit", (code) => reject(new Error(`chrome exited with ${code}: ${text}`)));
  });
}

/// A small DevTools client: numbered commands, answers by id, events ignored.
class DevTools {
  constructor(socket) {
    this.socket = socket;
    this.next = 1;
    this.pending = new Map();
    this.problems = [];
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (message.method === "Runtime.exceptionThrown") {
        const details = message.params.exceptionDetails;
        this.problems.push(details.exception?.description || details.text);
      }
      if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
        this.problems.push(message.params.args.map((arg) => arg.value ?? arg.description).join(" "));
      }
      const waiting = this.pending.get(message.id);
      if (!waiting) return;
      this.pending.delete(message.id);
      if (message.error) waiting.reject(new Error(message.error.message));
      else waiting.resolve(message.result);
    };
  }
  static open(url) {
    return new Promise((resolveClient, reject) => {
      const socket = new WebSocket(url);
      socket.onopen = () => resolveClient(new DevTools(socket));
      socket.onerror = () => reject(new Error(`cannot reach ${url}`));
    });
  }
  send(method, params = {}, sessionId) {
    const id = this.next++;
    return new Promise((resolveResult, reject) => {
      this.pending.set(id, { resolve: resolveResult, reject });
      this.socket.send(JSON.stringify({ id, method, params, sessionId }));
    });
  }
}

const sleep = (millis) => new Promise((done) => setTimeout(done, millis));

const children = [];
const closers = [];
const profile = mkdtempSync(join(tmpdir(), "entelechy-web-"));
let status = 1;
try {
  const [text, voxel] = await Promise.all([
    serve("examples/text/scene.esn", "cpu"),
    serve("examples/voxel/scene.esn", "gpu"),
  ]);
  children.push(text.child, voxel.child);
  const browser = await launch(profile);
  children.push(browser.child);
  const devtools = await DevTools.open(browser.url);
  const served = await serveFiles();
  closers.push(() => served.close());
  const origin = `http://127.0.0.1:${served.address().port}`;
  const glue = option("--glue", "target/page/entelechy_ffi.js");
  const inPage = existsSync(resolve(root, glue));
  if (!inPage) console.log(`in the page: skipped, no ${glue}`);
  const gluePath = relative(root, resolve(root, glue)).split(sep).join("/");
  const glueQuery = inPage ? `&glue=${encodeURIComponent(gluePath)}` : "";
  const page = `${origin}/bridges/web/test.html?text=${text.port}&voxel=${voxel.port}${glueQuery}`;
  const { targetId } = await devtools.send("Target.createTarget", { url: page });
  const { sessionId } = await devtools.send("Target.attachToTarget", { targetId, flatten: true });
  await devtools.send("Runtime.enable", {}, sessionId);
  const deadline = Date.now() + 60_000;
  let log = "";
  while (Date.now() < deadline) {
    await sleep(250);
    const evaluated = await devtools.send(
      "Runtime.evaluate",
      { expression: "document.getElementById('log') ? document.getElementById('log').textContent : ''", returnByValue: true },
      sessionId,
    );
    log = evaluated.result.value || "";
    if (log.includes("RESULT:")) break;
  }
  process.stdout.write(log.endsWith("\n") ? log : `${log}\n`);
  // The Player in a page (with embedded native Rust Studio): a replay played
  // to its end on GPU/WebGL2/JIT, F5/F6/Studio keys (F12 + Shift+F12), and worker mode.
  if (log.includes("RESULT: ok") && inPage) {
    const glued = encodeURIComponent(`/${gluePath}`);
    const play = async (query, act) => {
      const created = await devtools.send("Target.createTarget", { url: `${origin}/bridges/web/play.html?${query}&glue=${glued}` });
      const attached = await devtools.send("Target.attachToTarget", { targetId: created.targetId, flatten: true });
      await devtools.send("Runtime.enable", {}, attached.sessionId);
      const said = () =>
        devtools
          .send("Runtime.evaluate", { expression: "globalThis.player ? player.said.join('\\n') : ''", returnByValue: true }, attached.sessionId)
          .then((r) => r.result.value || "");
      const key = async (key) => {
        for (const type of ["keyDown", "keyUp"]) {
          await devtools.send("Input.dispatchKeyEvent", { type, key, code: key }, attached.sessionId);
        }
      };
      const run = (expression) =>
        devtools
          .send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, attached.sessionId)
          .then((r) => r.result.value);
      return act({ said, key, run });
    };
    const until = async (said, pattern, seconds) => {
      const deadline = Date.now() + seconds * 1000;
      let text = "";
      while (Date.now() < deadline) {
        text = await said();
        if (pattern.test(text)) return text;
        await sleep(250);
      }
      return `timed out: ${text}`;
    };
    for (const [label, query] of [
      ["gpu", "on=gpu"],
      ["webgl2", "on=gpu&webgl=1"],
      ["jit", "on=jit"],
    ]) {
      const text = await play(`replay=examples/ant/tests/ant.replay&${query}`, ({ said }) =>
        until(said, /replay: ok \(2 frames, 14 checks\)/, 30),
      );
      const ok = /replay: ok/.test(text) && (label !== "webgl2" || /WebGL2/.test(text));
      console.log(`play.html on the ${label}: ${ok ? "the replay played to its end, every check held" : text}`);
      if (!ok) log = log.replace("RESULT: ok", `RESULT: failed: play.html on the ${label}`);
    }
    const keys = await play("scene=examples/ant/scene.esn&on=jit", async ({ said, key, run }) => {
      await until(said, /scene loaded/, 30);
      await sleep(500);
      // Native Rust Studio starts mounted on interactive scenes; F12 opens drawer.
      const studioOn = await run("player.studioActive()");
      await key("F12");
      await sleep(250);
      const studioOpen = await run("player.studioWantsPointerFree()");
      await key("F12");
      await sleep(250);
      await key("F5");
      await key("F6");
      const pressed = await until(said, /state reset[\s\S]*previewing/, 10);
      // An agent in the page, answered between frames as `--serve` is.
      const backend = await run("player.call('status').then((s) => s.backend)");
      if (!studioOn || !studioOpen) return `studio did not open on F12 (on=${studioOn}, open=${studioOpen})`;
      return backend === "jit" ? pressed : `the protocol in the page answered ${backend}`;
    });
    const ok = /previewing/.test(keys);
    console.log(`play.html keys: ${ok ? "F5 and F6 reached the play, and the protocol was answered between frames" : keys}`);
    if (!ok) log = log.replace("RESULT: ok", "RESULT: failed: play.html keys");
    // Entelechy in a worker: the scene loads and plays off the page's thread,
    // and the protocol is answered in the worker.
    const worked = await play("scene=examples/ant/scene.esn&on=jit&worker=1", async ({ said, run }) => {
      await until(said, /scene loaded/, 30);
      const backend = await run("player.call('status').then((s) => s.backend)");
      const frames = await run("new Promise((done) => setTimeout(() => player.call('status').then((s) => done(s.frame)), 500))");
      return backend === "jit" && frames > 0 ? "answered" : `the protocol in the worker answered ${backend} at frame ${frames}`;
    });
    const inWorker = worked === "answered";
    console.log(`play.html in a worker: ${inWorker ? "the scene loaded and played in the worker, and the protocol was answered there" : worked}`);
    if (!inWorker) log = log.replace("RESULT: ok", "RESULT: failed: play.html in a worker");
    const workedWebGl = await play("scene=examples/voxel/scene.esn&on=gpu&webgl=1&worker=1", async ({ said, run }) => {
      const loadedText = await until(said, /scene loaded/, 30);
      const backend = await run("player.call('status').then((s) => s.backend)");
      const frames = await run("new Promise((done) => setTimeout(() => player.call('status').then((s) => done(s.frame)), 500))");
      const shown = await run("document.getElementById('shown').style.display");
      return backend === "gpu" && shown === "block" && frames > 0 && !/runs on jit/.test(loadedText)
        ? "answered"
        : `webgl2 worker answered ${backend} (shown=${shown}) at frame ${frames}: ${loadedText}`;
    });
    const inWebGlWorker = workedWebGl === "answered";
    console.log(`play.html on webgl2 in a worker: ${inWebGlWorker ? "voxel scene loaded, rendered on OffscreenCanvas, and answered protocol" : workedWebGl}`);
    if (!inWebGlWorker) log = log.replace("RESULT: ok", "RESULT: failed: play.html on webgl2 in a worker");

    const exporterBin = resolve(dirname(entelechy), process.platform === "win32" ? "entelechy-export.exe" : "entelechy-export");
    if (existsSync(exporterBin)) {
      const bundlePath = join(profile, "ant.bundle");
      await new Promise((done, fail) => {
        const p = spawn(exporterBin, [join(root, "examples/ant/scene.esn"), "--out", bundlePath]);
        p.on("exit", (code) => (code === 0 ? done() : fail(new Error(`entelechy-export exited ${code}`))));
      });
      const bundleB64 = (await import("node:fs")).readFileSync(bundlePath).toString("base64");
      const aotCheck = await play("scene=examples/ant/scene.esn&on=jit", async ({ said, run }) => {
        await until(said, /scene loaded/, 30);
        return run(`(() => {
          const raw = Uint8Array.from(atob(${JSON.stringify(bundleB64)}), (c) => c.charCodeAt(0));
          const x = player.x;
          const bPtr = x.entelechy_alloc(raw.length);
          const lenPtr = x.entelechy_alloc(4);
          new Uint8Array(x.memory.buffer, bPtr, raw.length).set(raw);
          let count = 0;
          for (let i = 0; ; i++) {
            const wPtr = x.entelechy_bundle_wasm(bPtr, raw.length, i, lenPtr);
            const wLen = new Uint32Array(x.memory.buffer, lenPtr, 1)[0];
            if (!wPtr) {
              if (wLen !== 0) return "error at " + i + ": " + wLen;
              break;
            }
            const code = new Uint8Array(x.memory.buffer, wPtr, wLen).slice();
            if (!WebAssembly.validate(code)) return "invalid wasm at " + i;
            const inst = new WebAssembly.Instance(new WebAssembly.Module(code), {
              env: { memory: x.memory, table: x.__indirect_function_table },
            });
            if (!(inst.exports.frame instanceof WebAssembly.Global)) return "missing mutable frame export at " + i;
            inst.exports.frame.value = 64;
            count++;
          }
          x.entelechy_free(bPtr, raw.length);
          x.entelechy_free(lenPtr, 4);
          return count > 0 ? "ok:" + count : "zero modules";
        })()`);
      });
      const aotOk = typeof aotCheck === "string" && aotCheck.startsWith("ok:");
      console.log(`entelechy_bundle_wasm: ${aotOk ? `compiled ${aotCheck.slice(3)} valid PIC WebAssembly Kernels from ant.bundle` : aotCheck}`);
      if (!aotOk) log = log.replace("RESULT: ok", "RESULT: failed: entelechy_bundle_wasm");

      // Bare play.html keeps the Rust empty-stage card visible past ResizeObserver's
      // initial fire, and dropping a bundle preserves the active Studio layout.
      const dropCheck = await play("on=jit", async ({ said, run }) => {
        const readyDeadline = Date.now() + 30_000;
        while (Date.now() < readyDeadline) {
          if (await run("Boolean(globalThis.player && player.studioActive() && player.shownFrames > 0)")) break;
          await sleep(150);
        }
        await sleep(400);
        const before = await run(`(async () => {
          if (!globalThis.player || !player.studioActive()) return { err: "empty stage studio not ready" };
          const c = document.getElementById("view");
          const ctx = c.getContext("2d");
          const cx = Math.max(0, Math.floor(c.width / 2) - 100);
          const cy = Math.max(0, Math.floor(c.height / 2) - 80);
          const data = ctx.getImageData(cx, cy, Math.min(200, c.width - cx), Math.min(160, c.height - cy)).data;
          let lit = 0;
          for (let i = 0; i < data.length; i += 4) {
            if (data[i] > 180 || data[i + 1] > 150 || data[i + 2] > 180) lit++;
          }
          if (lit < 50) return { err: "empty stage card disappeared after initial ResizeObserver (lit=" + lit + ")" };
          player.loadStudioLayout("mounted=1\\nopen=1\\ndock=right\\ntheme=blender\\ntab=capsule\\nside_w=420.00\\ncapsule_split=0.4100\\ngraph_mode=ring\\n");
          const prevSession = player.session;
          const raw = Uint8Array.from(atob(${JSON.stringify(bundleB64)}), (c) => c.charCodeAt(0));
          const dt = new DataTransfer();
          dt.items.add(new File([raw], "ant.bundle"));
          window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
          return { prevSession };
        })()`);
        if (before?.err) return before.err;
        const switchDeadline = Date.now() + 30_000;
        while (Date.now() < switchDeadline) {
          const switched = await run(
            `Boolean(globalThis.player && player.session && player.session !== ${before.prevSession} && player.shownFrames > 0)`,
          );
          if (switched) break;
          await sleep(150);
        }
        await until(said, /scene loaded/, 15);
        const after = await run(`(async () => ({
          active: player.studioActive(),
          pointerFree: player.studioWantsPointerFree(),
          layout: await player.saveStudioLayout(),
        }))()`);
        const preserved =
          after?.active &&
          after?.pointerFree &&
          /open=1/.test(after.layout) &&
          /dock=right/.test(after.layout) &&
          /theme=blender/.test(after.layout) &&
          /tab=capsule/.test(after.layout) &&
          /side_w=420/.test(after.layout) &&
          /graph_mode=ring/.test(after.layout);
        return preserved ? "preserved" : `layout lost after drop: ${JSON.stringify(after)}`;
      });
      const dropOk = dropCheck === "preserved";
      console.log(`play.html drop layout: ${dropOk ? "Studio layout preserved across bundle drop" : dropCheck}`);
      if (!dropOk) log = log.replace("RESULT: ok", "RESULT: failed: play.html drop layout");

      // Web SESSION commands closed loop: `:capsule` ML-DSA-65 signs & downloads
      // a verified `.entc` in-browser, dropping it back verifies it, and `:fork`
      // unlocks it in-place into a writable RAM overlay.
      const cmdLoop = await play("scene=examples/ant/scene.esn&on=jit", async ({ said, run }) => {
        await until(said, /scene loaded/, 30);
        const packed = await run(`(async () => {
          player.onStudioDownload = () => true;
          const sendCmd = (cmd) => {
            player.hands.push(() => player.keyExt(":", ":", true, false, {}));
            player.hands.push(() => player.keyExt("A", cmd, true, false, {}));
            player.hands.push(() => player.keyExt("Enter", "", true, false, {}));
          };
          sendCmd("capsule ant_web.entc auto Ant Web");
          for (let i = 0; i < 60 && !player.lastStudioDownload; i++) {
            await new Promise((r) => setTimeout(r, 50));
          }
          const dl = player.lastStudioDownload;
          if (!dl || dl.filename !== "ant_web.entc" || !dl.bytes?.length) {
            return { err: "capsule download did not trigger" };
          }
          const prevSession = player.session;
          const dt = new DataTransfer();
          dt.items.add(new File([dl.bytes], dl.filename));
          window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
          return { prevSession, len: dl.bytes.length };
        })()`);
        if (packed?.err) return packed.err;
        const capDeadline = Date.now() + 30_000;
        while (Date.now() < capDeadline) {
          const okCap = await run(
            `Boolean(globalThis.player && player.session && player.session !== ${packed.prevSession} && player.capsuleTrust?.title === "Ant Web" && player.shownFrames > 0)`,
          );
          if (okCap) break;
          await sleep(150);
        }
        const forked = await run(`(async () => {
          if (player.capsuleTrust?.title !== "Ant Web") {
            return { err: "dropped capsule did not verify as Ant Web: " + JSON.stringify(player.capsuleTrust) };
          }
          player.hands.push(() => player.keyExt(":", ":", true, false, {}));
          player.hands.push(() => player.keyExt("A", "fork ant-remix", true, false, {}));
          player.hands.push(() => player.keyExt("Enter", "", true, false, {}));
          for (let i = 0; i < 80; i++) {
            await new Promise((r) => setTimeout(r, 50));
            const st = await player.call("status");
            if (st && st.frame >= 0 && !player.x.entelechy_capsule_trust_json(player.session)) {
              return { ok: true, frame: st.frame, len: ${packed.len} };
            }
          }
          return { err: "fork did not unlock sealed capsule into writable RAM overlay" };
        })()`);
        return forked?.ok ? `ok:${forked.len}` : (forked?.err || "fork failed");
      });
      const cmdLoopOk = typeof cmdLoop === "string" && cmdLoop.startsWith("ok:");
      console.log(`play.html SESSION cmd loop: ${cmdLoopOk ? `:capsule (${cmdLoop.slice(3)} B) -> drop verify -> :fork RAM overlay closed` : cmdLoop}`);
      if (!cmdLoopOk) log = log.replace("RESULT: ok", "RESULT: failed: play.html SESSION cmd loop");

      // Web & Mobile/Touch Studio Graph authoring E2E:
      // verifies Web shortcuts (`F12`, `Ctrl+A`, `Ctrl+D`, `Ctrl+Z`), empty-stage
      // served packages in Node Picker (`Tab`), touch mode pan/pinch-zoom, and
      // automatic mobile virtual keyboard (`imeInput`) focus/blur synchronization.
      const graphWebCheck = await play("on=jit", async ({ run }) => {
        const readyDeadline = Date.now() + 30_000;
        while (Date.now() < readyDeadline) {
          if (await run("Boolean(globalThis.player && player.studioActive() && player.shownFrames > 0)")) break;
          await sleep(150);
        }
        return run(`(async () => {
          const wait = (ms) => new Promise((r) => setTimeout(r, ms));
          // 1. Open Studio drawer (F12) -> GRAPH tab active, graph keys claimed.
          window.dispatchEvent(new KeyboardEvent("keydown", { key: "F12", code: "F12", bubbles: true, cancelable: true }));
          window.dispatchEvent(new KeyboardEvent("keyup", { key: "F12", code: "F12", bubbles: true, cancelable: true }));
          await wait(250);
          if (!player.studioWantsGraphKeys()) return "F12 did not activate GRAPH keys";

          // 2. Ctrl+A + Ctrl+D duplicates inline void node cleanly (and prevents browser bookmark!).
          const dEv = new KeyboardEvent("keydown", { key: "d", code: "KeyD", ctrlKey: true, bubbles: true, cancelable: true });
          const aEv = new KeyboardEvent("keydown", { key: "a", code: "KeyA", ctrlKey: true, bubbles: true, cancelable: true });
          window.dispatchEvent(aEv);
          if (!aEv.defaultPrevented) return "Ctrl+A was not preventDefault-ed in Web GRAPH";
          await wait(120);
          window.dispatchEvent(dEv);
          if (!dEv.defaultPrevented) return "Ctrl+D was not preventDefault-ed in Web GRAPH";
          await wait(300);
          const g1 = await player.call("graph");
          if (!g1?.nodes?.some((n) => n.id === "void_2")) {
            return "Ctrl+D did not duplicate inline node on Web empty stage: " + JSON.stringify(g1?.nodes?.map((n) => n.id));
          }

          // 3. Ctrl+Z undoes duplication cleanly.
          const zEv = new KeyboardEvent("keydown", { key: "z", code: "KeyZ", ctrlKey: true, bubbles: true, cancelable: true });
          window.dispatchEvent(zEv);
          if (!zEv.defaultPrevented) return "Ctrl+Z was not preventDefault-ed in Web GRAPH";
          await wait(300);
          const g2 = await player.call("graph");
          if (g2?.nodes?.some((n) => n.id === "void_2")) {
            return "Ctrl+Z did not undo Web graph duplication";
          }

          // 4. Touch mode: pan/pinch C ABI + Node Picker (Tab) auto-focuses 16px mobile IME input and blurs on Escape.
          player.setStudioTouchMode(true);
          const panned = player.studioPan(24, -12);
          const zoomed = player.studioZoom(Math.floor(player.canvas.width / 2), Math.floor(player.canvas.height * 0.78), 1.2);
          if (!panned || !zoomed) return "touch pan/zoom failed (pan=" + panned + ", zoom=" + zoomed + ")";
          window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", code: "Tab", bubbles: true, cancelable: true }));
          await wait(250);
          if (!player.studioWantsTextInput()) return "Tab picker did not request text input";
          if (!player.imeInput || document.activeElement !== player.imeInput) {
            return (
              "mobile virtual keyboard proxy did not auto-focus on touch text input (hasIme=" +
              Boolean(player.imeInput) +
              ", touch=" +
              player.lastTouchMode +
              ", active=" +
              (document.activeElement?.tagName || "none") +
              ", hasFocus=" +
              document.hasFocus() +
              ")"
            );
          }
          player.imeInput.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true, cancelable: true }));
          await wait(250);
          if (player.studioWantsTextInput()) return "Escape on imeInput did not close picker";
          if (document.activeElement === player.imeInput) return "imeInput did not blur after closing picker";
          return "ok";
        })()`);
      });
      const graphWebOk = graphWebCheck === "ok";
      console.log(`play.html Web/Touch GRAPH authoring: ${graphWebOk ? "Ctrl+A/D/Z, touch pan/pinch, and mobile IME proxy verified end-to-end" : graphWebCheck}`);
      if (!graphWebOk) log = log.replace("RESULT: ok", "RESULT: failed: play.html Web/Touch GRAPH authoring");

      // Native `entelechy mcp --attach` driving a live Chrome Web Player tab via
      // `serve.mjs --mcp` TCP <-> WebSocket relay (status + PNG frame + attention).
      const mcpBin =
        process.platform === "win32" && !entelechy.toLowerCase().endsWith(".exe") && existsSync(`${entelechy}.exe`)
          ? `${entelechy}.exe`
          : entelechy;
      if (existsSync(mcpBin)) {
        const mcpServed = await serveFiles(0, { mcpPort: 0 });
        closers.push(() => mcpServed.close());
        const mcpOrigin = `http://127.0.0.1:${mcpServed.address().port}`;
        const created = await devtools.send("Target.createTarget", {
          url: `${mcpOrigin}/bridges/web/play.html?scene=examples/ant/scene.esn&on=jit&glue=${glued}`,
        });
        const attached = await devtools.send("Target.attachToTarget", { targetId: created.targetId, flatten: true });
        await devtools.send("Runtime.enable", {}, attached.sessionId);
        const readyDeadline = Date.now() + 30_000;
        while (Date.now() < readyDeadline) {
          const ok = await devtools
            .send(
              "Runtime.evaluate",
              { expression: "Boolean(globalThis.player && player.shownFrames > 0)", returnByValue: true },
              attached.sessionId,
            )
            .then((r) => Boolean(r.result.value));
          if (ok) break;
          await sleep(150);
        }
        await sleep(300);
        const mcpResult = await new Promise((resolveMcp) => {
          const proc = spawn(mcpBin, ["mcp", "--attach", mcpServed.mcpAddress], {
            stdio: ["pipe", "pipe", "pipe"],
          });
          let outBuf = "";
          let errBuf = "";
          const answers = new Map();
          const timer = setTimeout(() => {
            proc.kill();
            resolveMcp(`timed out: ${errBuf}`);
          }, 25_000);
          proc.stderr.on("data", (c) => { errBuf += c.toString(); });
          proc.stdout.on("data", (c) => {
            outBuf += c.toString();
            let nl;
            while ((nl = outBuf.indexOf("\n")) >= 0) {
              const line = outBuf.slice(0, nl).trim();
              outBuf = outBuf.slice(nl + 1);
              if (!line) continue;
              try {
                const msg = JSON.parse(line);
                if (msg.id !== undefined) answers.set(msg.id, msg);
              } catch {}
            }
            if (answers.has(1) && answers.has(2) && answers.has(3) && answers.has(4) && answers.has(5)) {
              clearTimeout(timer);
              proc.kill();
              const statusTxt = answers.get(2)?.result?.content?.find((x) => x.type === "text")?.text || "";
              const frameImg = answers.get(3)?.result?.content?.find((x) => x.type === "image");
              const attTxt = answers.get(4)?.result?.content?.find((x) => x.type === "text")?.text || "";
              const spawnTxt = answers.get(5)?.result?.content?.find((x) => x.type === "text")?.text || "";
              if (!statusTxt.includes("attached")) {
                resolveMcp(`status unexpected: ${statusTxt}`);
              } else if (!frameImg || frameImg.mimeType !== "image/png" || !(frameImg.data?.length > 100)) {
                resolveMcp(`frame did not return PNG: ${JSON.stringify(answers.get(3))}`);
              } else if (answers.get(4)?.result?.isError) {
                resolveMcp(`attention failed: ${attTxt}`);
              } else if (answers.get(5)?.result?.isError || !spawnTxt.includes("alt_world")) {
                resolveMcp(`universe spawn failed: ${spawnTxt}`);
              } else {
                resolveMcp(`ok:${frameImg.data.length}`);
              }
            }
          });
          proc.on("exit", (code) => {
            if (!answers.has(5)) {
              clearTimeout(timer);
              resolveMcp(`mcp exited ${code}: ${errBuf}`);
            }
          });
          const rpc = (obj) => proc.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", ...obj })}\n`);
          rpc({ id: 1, method: "initialize", params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "web-test", version: "1" } } });
          rpc({ method: "notifications/initialized" });
          rpc({ id: 2, method: "tools/call", params: { name: "status", arguments: {} } });
          rpc({ id: 3, method: "tools/call", params: { name: "frame", arguments: {} } });
          rpc({ id: 4, method: "tools/call", params: { name: "attention", arguments: { agent: "mcp-ci" } } });
          rpc({ id: 5, method: "tools/call", params: { name: "universe", arguments: { action: "spawn", name: "alt_world", stage: true } } });
        });
        const mcpOk = typeof mcpResult === "string" && mcpResult.startsWith("ok:");
        console.log(`entelechy mcp --attach -> play.html: ${mcpOk ? `native MCP drove live Chrome tab (status + ${mcpResult.slice(3)} B PNG frame + attention + multiverse spawn)` : mcpResult}`);
        if (!mcpOk) log = log.replace("RESULT: ok", "RESULT: failed: entelechy mcp -> play.html");
      }
    }
  }
  for (const problem of devtools.problems) console.log(`page: ${problem}`);
  if (!log.includes("RESULT:")) console.log("RESULT: timed out");
  status = log.includes("RESULT: ok") ? 0 : 1;
  if (status !== 0) {
    for (const [name, served] of [["text", text], ["voxel", voxel]]) {
      const tail = served.child.log().trim().split("\n").slice(-4).join("\n  ");
      console.log(`${name} session said:\n  ${tail}`);
    }
  }
  devtools.socket.close();
} catch (error) {
  console.error(`error: ${error.message}`);
} finally {
  for (const close of closers) close();
  await Promise.all(
    children.map(
      (child) =>
        new Promise((done) => {
          child.once("exit", done);
          child.kill();
          setTimeout(done, 3000);
        }),
    ),
  );
  rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
}
process.exit(status);
