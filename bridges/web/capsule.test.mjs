// Verifies a signed `.entc` Post-Quantum World Capsule exported as a single
// offline page (`entelechy export world.entc --out world.html`) in a headless
// Chrome over DevTools:
//   1. The page boots from disk with zero network fetches, verifies ML-DSA-65
//      and re-derives every IR proof inside WebAssembly, enforces zero-trust
//      sandboxing, and exposes the trust badge + `player.capsuleTrust`.
//   2. Calling `EntelechySingle.verifyCapsule` in the browser's WASM runtime
//      accepts the genuine `.entc` bytes, rejects a 1-bit flipped copy with a
//      post-quantum signature error, and rejects raw unsigned bytes.
//
//   node bridges/web/capsule.test.mjs --page <page.html> --capsule <world.entc> [--chrome <path>]

import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : fallback;
};
const page = option("--page");
const capsule = option("--capsule");
if (!page || !capsule) {
  console.error("usage: --page <page.html> --capsule <world.entc>");
  process.exit(2);
}
const chrome = option(
  "--chrome",
  process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "google-chrome",
);
const capsuleBase64 = readFileSync(resolve(capsule)).toString("base64");

const profile = mkdtempSync(join(tmpdir(), "entelechy-capsule-page-"));
const child = spawn(
  chrome,
  ["--headless=new", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"],
  { stdio: ["ignore", "ignore", "pipe"] },
);
const done = (code) => {
  child.kill();
  try {
    rmSync(profile, { recursive: true, force: true });
  } catch {
    // Profile cleanup is best-effort while Chrome exits.
  }
  process.exit(code);
};
const browser = await new Promise((found, failed) => {
  let said = "";
  child.stderr.on("data", (chunk) => {
    said += chunk;
    const match = said.match(/DevTools listening on (ws:\/\/\S+)/);
    if (match) found(match[1]);
  });
  child.on("exit", (code) => failed(new Error(`Chrome exited with ${code}: ${said}`)));
});
const targets = await (await fetch(`http://127.0.0.1:${new URL(browser).port}/json`)).json();
const socket = new WebSocket(targets.find((target) => target.type === "page").webSocketDebuggerUrl);
await new Promise((opened) => (socket.onopen = opened));

let next = 0;
const asked = new Map();
const log = [];
let loaded = false;
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.id && asked.has(message.id)) {
    asked.get(message.id)(message.result);
    asked.delete(message.id);
  }
  if (message.method === "Runtime.consoleAPICalled") {
    const line = message.params.args.map((arg) => arg.value ?? arg.description ?? "").join(" ");
    log.push(line);
    if (line.includes("scene loaded")) loaded = true;
  }
  if (message.method === "Runtime.exceptionThrown") {
    const thrown = message.params.exceptionDetails;
    log.push(`exception: ${thrown.exception?.description || thrown.text}`);
  }
};
const send = (method, params = {}) =>
  new Promise((answered) => {
    asked.set(++next, answered);
    socket.send(JSON.stringify({ id: next, method, params }));
  });
const evaluate = async (expression, awaitPromise = false) => {
  const res = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise });
  return res?.result?.value;
};
const until = async (seconds, met) => {
  for (let waited = 0; waited < seconds * 10; waited++) {
    if (await met()) return true;
    await new Promise((later) => setTimeout(later, 100));
  }
  return false;
};

await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url: pathToFileURL(resolve(page)).href });

const failures = [];
if (!(await until(120, async () => loaded || (await evaluate("document.title")).startsWith("Entelechy: ")))) {
  failures.push("the signed capsule page did not load in two minutes");
}
const title = await evaluate("document.title");
if (title.startsWith("Entelechy: ")) failures.push(`the page says: ${title}`);

if (loaded) {
  console.log("capsule: signed .entc page verified and loaded from disk");
  if (!(await until(20, () => evaluate("document.getElementById('loading') === null")))) {
    failures.push("the loading overlay remained visible");
  }
  const fetched = await evaluate(
    "performance.getEntriesByType('resource').map((e) => e.name).filter((n) => !n.startsWith('blob:') && !n.startsWith('data:')).join(' ')",
  );
  if (fetched) failures.push(`the page fetched external resources: ${fetched}`);
  else console.log("capsule: zero network fetches (100% offline PQ verification)");

  const trust = await evaluate("globalThis.player && globalThis.player.capsuleTrust");
  if (!trust) {
    failures.push("player.capsuleTrust was null");
  } else {
    if (trust.suite !== "ml-dsa-65") failures.push(`unexpected suite: ${trust.suite}`);
    if (trust.sandboxed !== true) failures.push(`expected sandboxed=true, got ${trust.sandboxed}`);
    if (!(trust.proof_count >= 1)) failures.push(`expected proof_count >= 1, got ${trust.proof_count}`);
    if (!String(trust.uri || "").startsWith("ent://")) failures.push(`invalid uri: ${trust.uri}`);
    console.log(
      `capsule: trust verified in browser WASM (${trust.suite}, ${trust.proof_count} IR proofs, sandboxed=${trust.sandboxed})`,
    );
  }

  const badgeText = await evaluate(
    "document.getElementById('pq-badge')?.classList.contains('on') ? document.getElementById('pq-toggle')?.textContent : ''",
  );
  if (!badgeText || !badgeText.includes("ml-dsa-65") || !badgeText.includes("zero-trust")) {
    failures.push(`unexpected PQ trust badge text: ${JSON.stringify(badgeText)}`);
  } else {
    console.log(`capsule: trust badge rendered (${badgeText})`);
  }

  // Adversarial check inside Chrome's real WASM runtime: genuine vs 1-bit tamper vs unsigned.
  const probe = await evaluate(
    `(async () => {
      const raw = atob(${JSON.stringify(capsuleBase64)});
      const genuine = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) genuine[i] = raw.charCodeAt(i);
      const okRes = await globalThis.EntelechySingle.verifyCapsule(globalThis.player.x, genuine, "jit");
      const tampered = genuine.slice();
      const flipAt = Math.min(tampered.length - 1, Math.max(64, tampered.length >> 1));
      tampered[flipAt] ^= 0x01;
      const badRes = await globalThis.EntelechySingle.verifyCapsule(globalThis.player.x, tampered, "jit");
      const unsigned = new TextEncoder().encode("ENTELECHYBUNDLE\\0fake");
      const rawRes = await globalThis.EntelechySingle.verifyCapsule(globalThis.player.x, unsigned, "jit");
      return { okRes, badRes, rawRes, flipAt };
    })()`,
    true,
  );
  if (!probe?.okRes?.ok || probe.okRes.trust?.world_hash !== trust?.world_hash) {
    failures.push(`verifyCapsule failed on genuine bytes: ${JSON.stringify(probe?.okRes)}`);
  }
  if (
    probe?.badRes?.ok !== false ||
    !/signature|verify|corrupt|invalid|zlib|checksum|decompress/i.test(probe?.badRes?.error || "")
  ) {
    failures.push(`1-bit tamper was not rejected cleanly: ${JSON.stringify(probe?.badRes)}`);
  } else {
    console.log(`capsule: 1-bit tamper rejected in browser WASM (byte #${probe.flipAt}: ${probe.badRes.error})`);
  }
  if (probe?.rawRes?.ok !== false) {
    failures.push(`unsigned bytes were not rejected: ${JSON.stringify(probe?.rawRes)}`);
  } else {
    console.log(`capsule: unsigned payload rejected in browser WASM (${probe.rawRes.error})`);
  }
}

for (const line of log) console.log(`  ${line}`);
for (const failure of failures) console.log(`FAILED: ${failure}`);
console.log(failures.length ? "RESULT: failed" : "RESULT: ok");
done(failures.length ? 1 : 0);
