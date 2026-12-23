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
console.log("RESULT: ok");
