//! End-to-end offline verification of the L7 AI Meta-Runtime (`bridges/ai`)
//! against the real `entelechy serve` binary (no network, no API keys).
//!
//! Covers:
//!   1. Observe -> dynamic `catalog` search -> compile error auto-repair ->
//!      `finite` gate NaN rejection + automatic element `trace` -> repaired
//!      package composition (`image.grayscale@1`) -> atomic promotion (`commit: true`).
//!   2. Multi-document evolution: adding a new `.ent` Kernel file and wiring it
//!      in `scene.esn` inside an in-memory shadow trial before atomic promotion.
//!   3. Live TCP socket co-creation (`entelechy serve --listen 127.0.0.1:0`).
//!   4. Zero-pollution guarantee when all retry attempts fail verification gates.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { EntelechyClient } from "./client.mjs";
import { createProvider, createVisionStager, extractJson, summarizeStreamingJson } from "./providers.mjs";
import { buildTrialRequest, evolve, watchMentions } from "./runtime.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "../..");

function findBinary() {
  if (process.env.ENTELECHY_BIN && existsSync(process.env.ENTELECHY_BIN)) {
    return process.env.ENTELECHY_BIN;
  }
  const ext = process.platform === "win32" ? ".exe" : "";
  for (const rel of [`target/debug/entelechy${ext}`, `target/release/entelechy${ext}`]) {
    const candidate = join(REPO_ROOT, rel);
    if (existsSync(candidate)) return candidate;
  }
  throw new Error("entelechy binary not found; build with `cargo build -p entelechy` or set ENTELECHY_BIN");
}

const BASE_SCENE = `node gradient: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        return vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0);
    }
}
output result <- gradient.result;
`;

function tempScene(name) {
  const dir = mkdtempSync(join(tmpdir(), `entelechy-ai-${name}-`));
  const scenePath = join(dir, "scene.esn");
  writeFileSync(scenePath, BASE_SCENE, "utf8");
  return { dir, scenePath };
}

function scriptedProvider(steps) {
  let idx = 0;
  return {
    name: "mock-scripted",
    async complete({ messages }) {
      const fn = steps[idx++];
      assert.ok(fn, `unexpected extra provider call #${idx}`);
      const lastMsg = messages[messages.length - 1];
      const lastUser = JSON.parse(lastMsg.content);
      return fn(lastUser, idx, lastMsg.images || []);
    },
  };
}

async function testSearchRepairGateAndPromote(bin, env) {
  const { dir, scenePath } = tempScene("repair");
  const client = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });
  try {
    await client.evaluate({ time: 0.0 });

    const provider = scriptedProvider([
      // Turn 1: Observe world & search catalog for an Image desaturation capability.
      (ctx) => {
        assert.equal(ctx.status.loaded, true);
        assert.equal(ctx.status.failing, null);
        assert.equal(ctx.last_frame.downloaded_bytes, 0);
        assert.ok(ctx.catalog.packages.some((p) => p.name === "image"));
        return { action: "search", query: "saturation", input: "Image" };
      },
      // Turn 2: Receives `image.adjust@1` from catalog, then proposes a deliberate compile bug.
      (ctx) => {
        assert.ok(
          ctx.catalog_result.entries.some((e) => e.id === "image.adjust@1"),
          "catalog must discover image.adjust@1",
        );
        return {
          action: "propose",
          summary: "Broken syntax attempt",
          text: BASE_SCENE.replace("0.5", "undefined_symbol"),
        };
      },
      // Turn 3: Sees compile fault line/message + numbered fault_excerpt, fixes syntax,
      // but injects NaN at (2, 1).
      (ctx) => {
        assert.equal(ctx.trial_rejected, true);
        assert.equal(ctx.failed_gates[0].name, "compile");
        assert.match(ctx.fault.message, /undefined_symbol/);
        assert.match(
          ctx.fault_excerpt || "",
          />> L\d+:.*undefined_symbol/,
          "compile rejection must attach numbered fault_excerpt around fault.line",
        );
        assert.equal(readFileSync(scenePath, "utf8"), BASE_SCENE, "disk must remain untouched after compile fail");
        return {
          action: "propose",
          summary: "NaN pixel attempt",
          text: `node gradient: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let r = if icoord().x == 2 && icoord().y == 1 { 0.0 / 0.0 } else { coord().x / 8.0 };
        return vec4(r, coord().y / 8.0, 0.5, 1.0);
    }
}
output result <- gradient.result;
`,
        };
      },
      // Turn 4: Sees `finite` gate rejection + auto-captured `trace` at [2, 1, 0];
      // composes clean desaturated scene using `image.adjust@1` from `image.entpkg`.
      (ctx) => {
        assert.equal(ctx.trial_rejected, true);
        assert.equal(ctx.failed_gates[0].name, "finite");
        assert.equal(ctx.failed_gates[0].nonfinite, 1);
        assert.deepEqual(ctx.trace.at, [2, 1, 0]);
        assert.equal(readFileSync(scenePath, "utf8"), BASE_SCENE, "disk must remain untouched after finite gate fail");
        return {
          action: "propose",
          summary: "Apply image.adjust@1 (saturation = 0.0) from image.entpkg",
          text: `use "image.entpkg";
node gradient: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        return vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0);
    }
}
node gray: image.adjust@1 {
    source <- gradient.result;
    saturation = 0.0;
}
output result <- gray.result;
`,
        };
      },
    ]);

    const res = await evolve(client, {
      intent: "Convert gradient to grayscale using existing packages",
      provider,
      maxAttempts: 4,
      gates: { steps: 2, forbid_nonfinite: true, forbid_download: true, max_frame_ms: 500 },
    });

    assert.equal(res.ok, true);
    assert.equal(res.promoted, true);
    assert.equal(res.attempts, 3);
    assert.ok(res.trial.outputs[0].diff.changed > 0, "grayscale output must differ from color baseline");
    assert.match(readFileSync(scenePath, "utf8"), /image\.adjust@1/);

    const postObs = await client.observe({ measure: true });
    assert.equal(postObs.status.loaded, true);
    assert.equal(postObs.status.failing, null);
    assert.equal(postObs.last_frame.downloaded_bytes, 0);
    assert.equal(postObs.outputs[0].nonfinite, 0);
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testMultiDocumentShadowCreation(bin, env) {
  const { dir, scenePath } = tempScene("multidoc");
  const client = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });
  try {
    const newKernel = `kernel custom.invert@1 {
    requires { field.read; field.write; }
    input source: Image;
    output result: Image;
    compute {
        let c = sample(source);
        return vec4(1.0 - c.r, 1.0 - c.g, 1.0 - c.b, c.a);
    }
}
`;
    const newScene = `use "kernels/";
node gradient: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        return vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0);
    }
}
node inv: custom.invert@1 {
    source <- gradient.result;
}
output result <- inv.result;
`;

    // Dry-run first: must NOT create kernels/invert.ent on disk!
    const dryRes = await evolve(client, {
      intent: "Invert colors with a new Kernel file",
      dryRun: true,
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Create kernels/invert.ent and wire custom.invert@1",
          documents: [
            { path: "kernels/invert.ent", text: newKernel },
            { text: newScene },
          ],
        }),
      ]),
    });
    assert.equal(dryRes.ok, true);
    assert.equal(dryRes.promoted, false);
    assert.equal(existsSync(join(dir, "kernels/invert.ent")), false, "dry-run must not write new files");

    // Promote: atomically writes both files and loads them into the live session!
    const liveRes = await evolve(client, {
      intent: "Invert colors with a new Kernel file",
      dryRun: false,
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Create kernels/invert.ent and wire custom.invert@1",
          documents: [
            { path: "kernels/invert.ent", text: newKernel },
            { text: newScene },
          ],
        }),
      ]),
    });
    assert.equal(liveRes.ok, true);
    assert.equal(liveRes.promoted, true);
    assert.equal(existsSync(join(dir, "kernels/invert.ent")), true);
    assert.match(readFileSync(scenePath, "utf8"), /custom\.invert@1/);

    // Follow-up evolution: verify `local_files` AND pre-loaded `local_documents`
    // include `kernels/invert.ent` on Turn 1, and `inspect` still works on demand.
    const inspectRes = await evolve(client, {
      intent: "Blend inverted colors halfway with original using mix",
      provider: scriptedProvider([
        (ctx) => {
          assert.ok(
            ctx.local_files.includes("kernels/invert.ent"),
            `expected kernels/invert.ent in local_files: ${JSON.stringify(ctx.local_files)}`,
          );
          assert.ok(
            Array.isArray(ctx.local_documents) &&
              ctx.local_documents.some(
                (d) => d.path === "kernels/invert.ent" && /custom\.invert@1/.test(d.text),
              ),
            "Stage 1 observe must pre-load small local .ent files into local_documents",
          );
          return { action: "inspect", paths: ["kernels/invert.ent"], help: ["mix"] };
        },
        (ctx) => {
          const docs = ctx.inspect_result.documents;
          assert.equal(docs.length, 1);
          assert.match(docs[0].text, /custom\.invert@1/);
          const helps = ctx.inspect_result.help;
          assert.equal(helps.length, 1);
          assert.equal(helps[0].error, undefined);
          return {
            action: "propose",
            summary: "Blend custom.invert@1 halfway via mix()",
            path: "kernels/invert.ent",
            text: docs[0].text.replace(
              "return vec4(1.0 - c.r, 1.0 - c.g, 1.0 - c.b, c.a);",
              "return vec4(mix(c.rgb, vec3(1.0, 1.0, 1.0) - c.rgb, 0.5), c.a);",
            ),
          };
        },
      ]),
    });
    assert.equal(inspectRes.ok, true);
    assert.equal(inspectRes.promoted, true);
    assert.match(readFileSync(join(dir, "kernels/invert.ent"), "utf8"), /mix\(c\.rgb/);
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testVisualReviewClosedLoop(bin, env) {
  const { dir, scenePath } = tempScene("visual");
  const client = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });
  try {
    await client.evaluate({ time: 0.0 });
    const stages = [];

    const res = await evolve(client, {
      intent: "Make the scene bright warm gold and verify visually before committing",
      maxAttempts: 3,
      visualReview: true,
      gates: { steps: 1, forbid_nonfinite: true, include_png: true },
      onEvent: (ev) => stages.push(ev.stage),
      provider: scriptedProvider([
        // Turn 1: Receives baseline live PNG in Stage 1 observe; proposes a dark draft.
        (ctx, _turn, images) => {
          assert.equal(ctx.visual_review, true);
          assert.equal(images.length, 1, "Stage 1 observe must attach baseline PNG");
          assert.ok(images[0].length > 20, "baseline PNG must be non-empty base64");
          return {
            action: "propose",
            summary: "First draft (too dark)",
            text: BASE_SCENE.replace("vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0)", "vec4(0.1, 0.05, 0.0, 1.0)"),
          };
        },
        // Turn 2: Mechanical gates passed in shadow, NOT committed yet! Provider sees shadow PNG,
        // rejects visually, and proposes bright gold instead.
        (ctx, _turn, images) => {
          assert.equal(ctx.visual_review_needed, true);
          assert.equal(images.length, 1, "visual review must attach shadow PNG");
          assert.equal(
            readFileSync(scenePath, "utf8"),
            BASE_SCENE,
            "disk must remain untouched while awaiting visual acceptance",
          );
          return {
            action: "propose",
            summary: "Bright warm gold revision",
            text: BASE_SCENE.replace("vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0)", "vec4(1.0, 0.82, 0.2, 1.0)"),
          };
        },
        // Turn 3: Sees second shadow PNG, approves visually -> atomic commit!
        (ctx, _turn, images) => {
          assert.equal(ctx.visual_review_needed, true);
          assert.equal(images.length, 1);
          assert.equal(readFileSync(scenePath, "utf8"), BASE_SCENE, "disk still untouched before accept");
          return {
            action: "accept",
            summary: "Warm gold verified visually; promote live",
          };
        },
      ]),
    });

    assert.equal(res.ok, true);
    assert.equal(res.promoted, true);
    assert.equal(res.attempts, 2);
    assert.ok(stages.includes("visual_review"));
    assert.ok(stages.includes("promoted"));
    assert.match(readFileSync(scenePath, "utf8"), /1\.0, 0\.82, 0\.2/);
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testTcpLiveCoCreationAndZeroPollution(bin, env) {
  const { dir, scenePath } = tempScene("tcp");
  const server = spawn(bin, ["serve", scenePath, "--backend", "cpu", "--listen", "127.0.0.1:0"], {
    stdio: ["pipe", "ignore", "pipe"],
    env,
  });

  const addr = await new Promise((resolveAddr, reject) => {
    let buf = "";
    server.stderr.on("data", (c) => {
      buf += c.toString();
      const m = buf.match(/listening on (\S+)\r?\n/);
      if (m) resolveAddr(m[1]);
    });
    server.once("exit", (code) => reject(new Error(`serve exited ${code}: ${buf}`)));
  });

  const client = await EntelechyClient.connect(addr);
  try {
    // Exhausted retries leave disk and live session untouched.
    const failed = await evolve(client, {
      intent: "Always fail budget/compile",
      maxAttempts: 2,
      provider: scriptedProvider([
        () => ({ action: "propose", summary: "bad 1", text: "node broken: missing@1 {}" }),
        () => ({ action: "propose", summary: "bad 2", text: "node broken2: missing@1 {}" }),
      ]),
    });
    assert.equal(failed.ok, false);
    assert.equal(failed.promoted, false);
    assert.equal(readFileSync(scenePath, "utf8"), BASE_SCENE);

    // Clean promotion over live TCP socket succeeds.
    const promoted = await evolve(client, {
      intent: "Shift blue channel to 1.0",
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Set blue channel to 1.0",
          text: BASE_SCENE.replace("0.5", "1.0"),
        }),
      ]),
    });
    assert.equal(promoted.ok, true);
    assert.equal(promoted.promoted, true);
    assert.match(readFileSync(scenePath, "utf8"), /1\.0, 1\.0/);
  } finally {
    await client.close();
    server.stdin.write(`${JSON.stringify({ op: "quit" })}\n`);
    server.stdin.end();
    await new Promise((r) => server.once("exit", r));
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testResidentWatchMentionLoop(bin, env) {
  const { dir, scenePath } = tempScene("watch");
  const baseClient = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });
  const attentionLog = [];
  const state = {
    seq: 2,
    strokes: [
      {
        id: 1,
        universe: "main",
        color: "crimson",
        closed: true,
        center: [4, 4],
        center_uv: [0.5, 0.5],
      },
    ],
    mentions: [
      {
        id: 1,
        seq: 1,
        role: "human",
        sender: "human",
        target: "agent",
        text: "Earlier setup turn",
        status: "done",
      },
      {
        id: 2,
        seq: 2,
        role: "human",
        sender: "human",
        target: "gemini",
        text: "Make the circled region #1 warmer gold",
        status: "pending",
        stroke_ids: [1],
        selected_node: "gradient",
        universe: "main",
      },
    ],
  };

  const client = baseClient;
  client.attention = async (fields = {}) => {
    attentionLog.push({ ...fields });
    if (fields.intent_id != null) {
      const m = state.mentions.find((x) => x.id === fields.intent_id);
      if (m && fields.intent_status) m.status = fields.intent_status;
      if (fields.reply) {
        state.seq += 1;
        state.mentions.push({
          id: state.mentions.length + 1,
          seq: state.seq,
          role: "agent",
          sender: fields.agent || "gemini",
          target: "human",
          text: fields.reply,
          status: "done",
          reply_to: fields.intent_id,
        });
      }
    }
    if (fields.clear_strokes) state.strokes = [];
    return {
      window: true,
      seq: state.seq,
      selected_node: "gradient",
      strokes: state.strokes,
      mentions: state.mentions,
      pending_mentions: state.mentions.filter(
        (m) => m.role === "human" && m.status === "pending",
      ),
      ...(fields.probe ? { probe: { hex: "#404080", stroke_id: fields.stroke_id } } : {}),
    };
  };

  try {
    await baseClient.evaluate({ time: 0.0 });
    const res = await watchMentions(client, {
      agentName: "gemini",
      watchMs: 10,
      maxTurns: 1,
      provider: scriptedProvider([
        (ctx) => {
          assert.equal(ctx.human_attention.mention.id, 2);
          assert.equal(ctx.human_attention.mention.selected_node, "gradient");
          assert.equal(ctx.human_attention.strokes.length, 1);
          assert.equal(ctx.human_attention.probe.hex, "#404080");
          assert.equal(ctx.conversation_history.length, 1);
          assert.equal(ctx.conversation_history[0].text, "Earlier setup turn");
          return {
            action: "propose",
            summary: "Warmed circled gradient to gold",
            text: BASE_SCENE.replace("0.5, 1.0", "0.12, 1.0"),
          };
        },
      ]),
    });

    assert.equal(res.turns, 1);
    assert.ok(
      attentionLog.some((a) => a.intent_id === 2 && a.intent_status === "working" && a.progress),
      "must acknowledge mention as working with live progress before evolving",
    );
    const doneCall = attentionLog.find(
      (a) => a.intent_id === 2 && a.intent_status === "done" && a.reply,
    );
    assert.ok(doneCall, "must post done status and reply back into SESSION");
    assert.equal(doneCall.clear_strokes, true);
    assert.match(doneCall.reply, /Warmed circled gradient to gold/);
    assert.equal(state.strokes.length, 0, "strokes cleared on completion");
    assert.match(readFileSync(scenePath, "utf8"), /0\.12, 1\.0/);

    // Direct conversational reply turn leaves scene untouched and posts reply verbatim.
    state.seq += 1;
    state.mentions.push({
      id: 4,
      seq: state.seq,
      role: "human",
      sender: "human",
      target: "agent",
      text: "能看到我发的吗？",
      status: "pending",
      stroke_ids: [],
    });
    const chatRes = await watchMentions(client, {
      agentName: "gemini",
      watchMs: 10,
      maxTurns: 1,
      provider: scriptedProvider([
        () => ({ action: "reply", text: "能看到！当前场景运行正常。" }),
      ]),
    });
    assert.equal(chatRes.turns, 1);
    const chatReply = attentionLog.find((a) => a.intent_id === 4 && a.intent_status === "done");
    assert.equal(chatReply?.reply, "能看到！当前场景运行正常。");

    // Interrupt & supersede: cancelling an in-flight mention fires AbortSignal,
    // prevents stale commits/replies, and immediately picks up the corrected prompt!
    const sceneBeforeCancel = readFileSync(scenePath, "utf8");
    state.seq += 1;
    state.mentions.push({
      id: 10,
      seq: state.seq,
      role: "human",
      sender: "human",
      target: "gemini",
      text: "Mistyped prompt that should be interrupted",
      status: "pending",
      stroke_ids: [],
    });
    const events = [];
    let abortedFirst = false;
    let callNum = 0;
    const cancelProvider = {
      name: "mock-cancellable",
      async complete({ signal }) {
        callNum += 1;
        if (callNum === 1) {
          // Simulate human hitting [stop] / sending a corrected prompt mid-generation.
          setTimeout(() => {
            const m10 = state.mentions.find((m) => m.id === 10);
            if (m10) m10.status = "cancelled";
            state.seq += 1;
            state.mentions.push({
              id: 11,
              seq: state.seq,
              role: "human",
              sender: "human",
              target: "gemini",
              text: "Corrected prompt: reply cleanly",
              status: "pending",
              stroke_ids: [],
            });
          }, 30);
          return new Promise((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => {
                abortedFirst = true;
                const e = new Error("cancelled");
                e.name = "AbortError";
                reject(e);
              },
              { once: true },
            );
          });
        }
        return { action: "reply", text: "已按新指令响应。" };
      },
    };
    const cancelRes = await watchMentions(client, {
      agentName: "gemini",
      watchMs: 10,
      maxTurns: 2,
      provider: cancelProvider,
      onEvent: (ev) => events.push(ev),
    });
    assert.equal(cancelRes.turns, 2);
    assert.equal(abortedFirst, true, "AbortSignal must fire immediately on cancel");
    assert.ok(
      events.some((e) => e.stage === "mention_cancelled" && e.id === 10),
      "must emit mention_cancelled for interrupted #10",
    );
    assert.equal(
      attentionLog.some((a) => a.intent_id === 10 && a.reply),
      false,
      "cancelled mention #10 must never post a stale reply",
    );
    const reply11 = attentionLog.find((a) => a.intent_id === 11 && a.intent_status === "done");
    assert.equal(reply11?.reply, "已按新指令响应。");
    assert.equal(readFileSync(scenePath, "utf8"), sceneBeforeCancel);

    // `extractJson` repairs raw unescaped newlines/tabs inside multiline code strings,
    // `summarizeStreamingJson` parses partial streaming replies & code tails cleanly,
    // and `action: "param"` live-tunes declared scene params via `{ values }` in 1 turn.
    const dirtyJson = `{\n  "action": "propose",\n  "summary": "multiline",\n  "text": "kernel a@1 {\n\treturn 1.0;\n}"\n}`;
    const parsedDirty = extractJson(dirtyJson);
    assert.equal(parsedDirty.action, "propose");
    assert.match(parsedDirty.text, /kernel a@1/);

    const partialReply = summarizeStreamingJson(`{"action":"reply","text":"第一行\\n第二行正在流式输出`);
    assert.equal(partialReply.action, "reply");
    assert.equal(partialReply.replyText, "第一行\n第二行正在流式输出");
    const partialCode = summarizeStreamingJson(
      `{"action":"propose","summary":"Add sparks","path":"kernels/fire.ent","text":"kernel fire@1 {\\n  let a = 1.0;\\n  let b = 2.0;`,
    );
    assert.equal(partialCode.action, "propose");
    assert.equal(partialCode.targetPath, "kernels/fire.ent");
    assert.equal(partialCode.summary, "Add sparks");
    assert.ok(partialCode.codeTail.some((l) => l.includes("let b = 2.0;")));

    const paramScene = `use "image.entpkg";
param gain: Float = 1.0;
${BASE_SCENE.replace("output result <- gradient.result;", "node adj: image.adjust@1 { source <- gradient.result; saturation = gain; }\noutput result <- adj.result;")}`;
    await baseClient.compose({ text: paramScene });
    const paramRes = await evolve(baseClient, {
      intent: "Set gain to 0.75",
      provider: scriptedProvider([
        () => ({ action: "param", params: { gain: 0.75 }, reply: "已调整 gain 为 0.75" }),
      ]),
    });
    assert.equal(paramRes.ok, true);
    assert.equal(paramRes.promoted, true);
    const afterGraph = await baseClient.graph();
    assert.equal(afterGraph.params.find((p) => p.name === "gain")?.value, 0.75);

    // Clearing/replacing a scene that removes a previously overridden param (`gain=0.75`)
    // must pass `trial` cleanly on attempt 1 (matching live hot-reload param retention).
    const clearRes = await evolve(baseClient, {
      intent: "Clear scene without gain param",
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Replace with minimal scene removing gain param",
          documents: [
            // Deliberately include common LLM quirks: extra keys, `content` alias,
            // absolute path, duplicate entry, and stale `expect` hash — all sanitized cleanly!
            { path: "scene.esn", text: "stale duplicate", extra_key: true },
            {
              path: join(dir, "scene.esn"),
              content: BASE_SCENE,
              expect: "stale_wrong_hash",
              description: "stripped before protocol",
            },
          ],
        }),
      ]),
    });
    assert.equal(clearRes.ok, true);
    assert.equal(clearRes.promoted, true);
    assert.equal(clearRes.attempts, 1, "sanitized proposal + removed param must succeed on attempt 1");

    const sanitizedReq = buildTrialRequest(
      {
        documents: [
          { path: "./kernels\\ice.ent", content: "kernel k@1 {}", expect: "nonexistent", note: "drop" },
        ],
      },
      {},
      true,
      { rootAbs: join(dir, "scene.esn"), rootRel: "scene.esn", knownVersions: new Map() },
    );
    assert.deepEqual(sanitizedReq.documents, [{ path: "kernels/ice.ent", text: "kernel k@1 {}" }]);

    // Warm resident session context pruning: unchanged document & catalog are elided
    // on Turn 2 while persistent context is alive, then auto-rehydrated if the CLI restarts.
    let statefulAlive = false;
    const capturedCtx = [];
    const statefulProvider = {
      name: "mock-stateful-cli",
      hasContext() {
        return statefulAlive;
      },
      async complete({ messages }) {
        const ctx = JSON.parse(messages[messages.length - 1].content);
        capturedCtx.push(ctx);
        statefulAlive = true;
        return { action: "reply", text: "ok" };
      },
    };
    const sessCache = {
      docVersions: new Map(),
      catalogSent: false,
      catalogCount: 0,
      seenMentionIds: new Set(),
    };
    await evolve(baseClient, {
      intent: "你好，看下状态",
      provider: statefulProvider,
      sessionCache: sessCache,
    });
    assert.equal(typeof capturedCtx[0].document.text, "string");
    assert.ok(Array.isArray(capturedCtx[0].catalog.packages));
    assert.equal(capturedCtx[0].catalog.entries, undefined, "no unsolicited entries without keywords");

    await evolve(baseClient, {
      intent: "再聊一句",
      provider: statefulProvider,
      sessionCache: sessCache,
    });
    assert.equal(capturedCtx[1].document.unchanged, true, "unchanged doc elided on warm resident turn");
    assert.equal(capturedCtx[1].document.text, undefined);
    assert.equal(capturedCtx[1].catalog.packages_unchanged, true, "unchanged catalog elided on warm resident turn");

    // Simulate CLI restart (`hasContext() -> false`): full context re-hydrates automatically.
    statefulAlive = false;
    await evolve(baseClient, {
      intent: "重启后检查",
      provider: statefulProvider,
      sessionCache: sessCache,
    });
    assert.equal(typeof capturedCtx[2].document.text, "string", "full doc re-hydrated after CLI restart");
    assert.ok(Array.isArray(capturedCtx[2].catalog.packages), "full catalog re-hydrated after CLI restart");

    // On-demand `action: "look"` attaches live PNG + numerical summary for vision providers.
    const visionLookRes = await evolve(baseClient, {
      intent: "Look at current frame then reply",
      provider: {
        name: "mock-vision-look",
        supportsVision: true,
        async complete({ messages }) {
          const last = messages[messages.length - 1];
          const body = JSON.parse(last.content);
          if (!body.look_result) {
            assert.equal(body.supports_vision, true);
            return { action: "look" };
          }
          assert.equal(body.look_result.png?.attached, true);
          assert.equal((last.images || []).length, 1);
          return { action: "reply", text: "frame looked ok" };
        },
      },
    });
    assert.equal(visionLookRes.ok, true);
    assert.equal(visionLookRes.reply, "frame looked ok");

    // On-demand `propose({ look_after: true })` triggers shadow PNG visual review ONLY for
    // that visual edit while global `visualReview` remains false (zero overhead on other turns).
    let lookAfterTurns = 0;
    const lookAfterRes = await evolve(baseClient, {
      intent: "Tweak gradient and visually inspect before promoting",
      visualReview: false,
      provider: {
        name: "mock-look-after",
        supportsVision: true,
        async complete({ messages }) {
          lookAfterTurns += 1;
          const last = messages[messages.length - 1];
          const body = JSON.parse(last.content);
          if (lookAfterTurns === 1) {
            assert.equal(body.visual_review, false);
            assert.equal((last.images || []).length, 0, "turn 1 attaches zero images by default");
            return {
              action: "propose",
              summary: "Brighten blue channel and check render",
              text: BASE_SCENE.replace("0.5, 1.0", "0.85, 1.0"),
              look_after: true,
            };
          }
          assert.equal(body.visual_review_needed, true);
          assert.equal((last.images || []).length, 1, "look_after must attach shadow PNG");
          assert.ok(
            readFileSync(scenePath, "utf8").includes("0.5, 1.0"),
            "disk must remain untouched while pending look_after acceptance",
          );
          return { action: "accept", summary: "Visual check passed" };
        },
      },
    });
    assert.equal(lookAfterRes.ok, true);
    assert.equal(lookAfterRes.promoted, true);
    assert.equal(lookAfterTurns, 2);
    assert.ok(readFileSync(scenePath, "utf8").includes("0.85, 1.0"));

    // Vision stager stays lazy on text-only turns, bounds staged PNGs, and cleans up cleanly.
    const stager = createVisionStager("entelechy-test-vision");
    assert.deepEqual(stager.stage([]), []);
    assert.equal(existsSync(stager.dir), false, "text-only turns must create zero temp dirs");
    const sampleB64 = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).toString("base64");
    const staged = stager.stage([sampleB64]);
    assert.equal(staged.length, 1);
    assert.equal(existsSync(staged[0]), true);
    assert.deepEqual(readFileSync(staged[0]), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
    stager.cleanup();
    assert.equal(existsSync(stager.dir), false, "cleanup must remove temp vision dir");

    const agyProv = createProvider({ provider: "agy" });
    const codexProv = createProvider({ provider: "codex" });
    assert.equal(agyProv.supportsVision, true, "agy CLI provider must advertise vision");
    assert.equal(codexProv.supportsVision, true, "codex CLI provider must advertise vision");
    await agyProv.close?.();
    await codexProv.close?.();
  } finally {
    await baseClient.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testDataLayerAtomicCreationShadowRepairAndDeltaCache(bin, env) {
  const { dir, scenePath } = tempScene("data");
  const client = EntelechyClient.spawn(bin, scenePath, {
    args: ["--backend", "cpu"],
    env,
  });

  try {
    const csvScene = `struct Swatch { r: Float; g: Float; b: Float; }
input palette: Rows<Swatch> = "data/palette.csv";
node draw: kernel {
    requires { field.read; field.write; }
    input pal: Rows<Swatch> <- palette;
    output result: Image;
    domain = vec2(4, 4);
    compute {
        let s = at(pal, 0);
        return vec4(s.r, s.g, s.b, 1.0);
    }
}
output result <- draw.result;
`;

    // 1. Atomic creation of `data/palette.csv` + wiring in `scene.esn`.
    let statefulAlive = false;
    const sessCache = {
      docVersions: new Map(),
      catalogSent: false,
      catalogCount: 0,
      seenMentionIds: new Set(),
    };
    const createRes = await evolve(client, {
      intent: "Create data/palette.csv and wire it into scene.esn",
      sessionCache: sessCache,
      provider: {
        name: "mock-data-creator",
        hasContext: () => statefulAlive,
        async complete() {
          statefulAlive = true;
          return {
            action: "propose",
            summary: "Create data/palette.csv and draw from Swatch table",
            documents: [
              { path: "data/palette.csv", text: "r,g,b\n0.2,0.4,0.8\n" },
              { path: "scene.esn", text: csvScene },
            ],
          };
        },
      },
    });
    assert.equal(createRes.ok, true);
    assert.equal(createRes.promoted, true);

    // 2. Next turn observes `data_inputs` with `unchanged: true` on warm cache,
    // proposes malformed CSV (line 2), receives numbered `fault_excerpt`, and self-repairs!
    let attempt = 0;
    let sawWarmUnchanged = false;
    let sawFaultExcerpt = false;
    const repairRes = await evolve(client, {
      intent: "Update palette color to fiery orange",
      sessionCache: sessCache,
      provider: {
        name: "mock-data-repair",
        hasContext: () => statefulAlive,
        async complete({ messages }) {
          attempt += 1;
          const payload = JSON.parse(messages[messages.length - 1].content);
          if (attempt === 1) {
            const entry = (payload.data_inputs || []).find((d) => d.path === "data/palette.csv");
            sawWarmUnchanged = Boolean(entry && entry.unchanged === true);
            return {
              action: "propose",
              summary: "Bad CSV row to test shadow gate",
              path: "data/palette.csv",
              text: "r,g,b\nwhoops,0.5,0.1\n",
            };
          }
          assert.equal(payload.trial_rejected, true);
          assert.equal(payload.fault?.line, 2);
          sawFaultExcerpt =
            typeof payload.fault_excerpt === "string" &&
            payload.fault_excerpt.includes(">> L2: whoops,0.5,0.1");
          return {
            action: "propose",
            summary: "Fix CSV row to valid fiery orange",
            path: "data/palette.csv",
            text: "r,g,b\n0.95,0.45,0.05\n",
          };
        },
      },
    });
    assert.equal(repairRes.ok, true);
    assert.equal(repairRes.promoted, true);
    assert.equal(repairRes.attempts, 2);
    assert.equal(sawWarmUnchanged, true, "warm turn must elide unchanged data/palette.csv");
    assert.equal(sawFaultExcerpt, true, "malformed CSV must feed numbered L2 fault_excerpt");

    // 3. Resident @agent pure data edit receipt emits `[数据热重载 · ...]`.
    const mentionState = {
      seq: 1,
      mentions: [
        {
          id: 1,
          seq: 1,
          role: "human",
          sender: "human",
          target: "agent",
          text: "把调色板改成纯绿",
          status: "pending",
          stroke_ids: [],
        },
      ],
    };
    const postedReplies = [];
    client.attention = async (fields = {}) => {
      if (fields.intent_id != null) {
        const m = mentionState.mentions.find((x) => x.id === fields.intent_id);
        if (m && fields.intent_status) m.status = fields.intent_status;
        if (fields.reply) {
          postedReplies.push(fields.reply);
          mentionState.seq += 1;
        }
      }
      return {
        seq: mentionState.seq,
        strokes: [],
        mentions: mentionState.mentions,
        pending_mentions: mentionState.mentions.filter((m) => m.status === "pending"),
      };
    };
    const watchRes = await watchMentions(client, {
      agentName: "agent",
      maxTurns: 1,
      watchMs: 10,
      provider: scriptedProvider([
        (ctx) => {
          const entry = (ctx.data_inputs || []).find((d) => d.path === "data/palette.csv");
          assert.ok(entry && entry.text.includes("0.95,0.45,0.05"), "cold watch must pre-load data_inputs text");
          return {
            action: "propose",
            summary: "已更新调色板为纯绿",
            path: "data/palette.csv",
            text: "r,g,b\n0.1,0.9,0.2\n",
          };
        },
      ]),
    });
    assert.equal(watchRes.turns, 1);
    assert.ok(
      postedReplies.some((r) => r.includes("[数据热重载 ·")),
      `expected CJK data hot-reload receipt, got: ${JSON.stringify(postedReplies)}`,
    );

    // 4. Typed Field (.field) atomic freeze (`from_node`) + `field_inputs` x-ray + receipt!
    const fieldScene = `input baked_img: Grid<Vec4> = "data/baked.field";
node show: kernel {
    requires { field.read; field.write; }
    input src: Grid<Vec4> <- baked_img;
    output result: Image;
    compute { return sample(src); }
}
output result <- show.result;
`;
    const freezeMention = {
      seq: 2,
      mentions: [
        {
          id: 2,
          seq: 2,
          role: "human",
          sender: "human",
          target: "agent",
          text: "把当前 draw 节点烘焙成 data/baked.field",
          status: "pending",
          stroke_ids: [],
        },
      ],
    };
    const freezeReplies = [];
    client.attention = async (fields = {}) => {
      if (fields.intent_id != null) {
        const m = freezeMention.mentions.find((x) => x.id === fields.intent_id);
        if (m && fields.intent_status) m.status = fields.intent_status;
        if (fields.reply) {
          freezeReplies.push(fields.reply);
          freezeMention.seq += 1;
        }
      }
      return {
        seq: freezeMention.seq,
        strokes: [],
        mentions: freezeMention.mentions,
        pending_mentions: freezeMention.mentions.filter((m) => m.status === "pending"),
      };
    };
    const freezeWatch = await watchMentions(client, {
      agentName: "agent",
      maxTurns: 1,
      watchMs: 10,
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "已将 draw 烘焙为 data/baked.field",
          documents: [
            { path: "data/baked.field", from_node: "draw", port: "result" },
            { path: "scene.esn", text: fieldScene },
          ],
        }),
      ]),
    });
    assert.equal(freezeWatch.turns, 1);
    assert.ok(
      freezeReplies.some((r) => r.includes("[Typed Field 烘焙 ·")),
      `expected CJK Typed Field bake receipt, got: ${JSON.stringify(freezeReplies)}`,
    );

    // Next observe exposes `worldContext.field_inputs` with schema, domain, and channel stats.
    let observedField = null;
    await evolve(client, {
      intent: "Check field_inputs metadata",
      provider: scriptedProvider([
        (ctx) => {
          observedField = (ctx.field_inputs || []).find((f) => f.path === "data/baked.field");
          return { action: "reply", text: "ok" };
        },
      ]),
    });
    assert.ok(observedField, "worldContext.field_inputs must expose data/baked.field");
    assert.equal(observedField.loaded, true);
    assert.equal(observedField.shape, "Grid");
    assert.deepEqual(observedField.extent, [4, 4, 1]);
    assert.ok(Array.isArray(observedField.summary));
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testMultiverseParallelAgentsAndScopedRouting(bin, env) {
  const dir = mkdtempSync(join(tmpdir(), "entelechy-ai-multiverse-"));
  const scenePath = join(dir, "scene.esn");
  writeFileSync(scenePath, BASE_SCENE, "utf8");

  const client = EntelechyClient.spawn(bin, scenePath, {
    args: ["--backend", "cpu"],
    env,
  });

  try {
    await client.evaluate({ time: 0.0 });
    // Fork an alternate universe `alt` while keeping HEAD strictly on `main`.
    const forked = await client.request("universe", { action: "fork", name: "alt" });
    assert.equal(forked.branch, "alt");

    // Two pending @agy mentions arrive at the same time on `main` and `alt`.
    const state = {
      seq: 2,
      live_branches: ["main", "alt"],
      mentions: [
        {
          id: 1,
          seq: 1,
          role: "human",
          sender: "human",
          target: "agy",
          text: "Turn main pure red",
          status: "pending",
          stroke_ids: [],
          universe: "main",
        },
        {
          id: 2,
          seq: 2,
          role: "human",
          sender: "human",
          target: "agy",
          text: "Turn alt pure green",
          status: "pending",
          stroke_ids: [],
          universe: "alt",
        },
      ],
    };
    const replies = [];
    client.attention = async (fields = {}) => {
      if (fields.intent_id != null) {
        const m = state.mentions.find((x) => x.id === fields.intent_id);
        if (m && fields.intent_status) m.status = fields.intent_status;
        if (fields.reply) {
          state.seq += 1;
          replies.push({ id: fields.intent_id, reply: fields.reply, status: fields.intent_status });
          state.mentions.push({
            id: state.mentions.length + 1,
            seq: state.seq,
            role: "agent",
            sender: fields.agent || "agy",
            target: "human",
            text: fields.reply,
            status: "done",
            reply_to: fields.intent_id,
            universe: m?.universe ?? "main",
          });
        }
      }
      return {
        window: true,
        seq: state.seq,
        live_branches: state.live_branches,
        strokes: [],
        mentions: state.mentions,
        pending_mentions: state.mentions.filter(
          (m) => m.role === "human" && m.status === "pending",
        ),
      };
    };

    // Synchronize both universe providers with a 2-party barrier to prove TRUE
    // parallel execution across universes using separate provider instances.
    let arrived = 0;
    let releaseBarrier;
    const barrier = new Promise((r) => {
      releaseBarrier = r;
    });
    let createdProviders = 0;
    let closedExtraProviders = 0;
    let reclaimedWhileRunning = [];
    let thirdTurnTriggered = false;
    const baseAttention = client.attention;
    client.attention = async (fields = {}) => {
      const res = await baseAttention(fields);
      if (replies.length === 2 && !thirdTurnTriggered) {
        thirdTurnTriggered = true;
        // Verify `alt` received pure green cleanly before dropping it.
        const altBeforeDrop = await client.forUniverse("alt").document();
        assert.ok(
          altBeforeDrop.text.includes("vec4(0.0, 1.0, 0.0, 1.0)"),
          "alt universe must hold pure green before drop",
        );
        // Drop `alt` while watchMentions is STILL alive, then push a 3rd turn on `main`
        // so we prove `alt`'s provider is closed immediately on `:drop` before exit!
        await client.request("universe", { action: "drop", target: "alt" });
        state.live_branches = ["main"];
        state.seq += 1;
        state.mentions.push({
          id: 99,
          seq: state.seq,
          role: "human",
          sender: "human",
          target: "agy",
          text: "Confirm main still alive after dropping alt",
          status: "pending",
          stroke_ids: [],
          universe: "main",
        });
        return {
          ...res,
          seq: state.seq,
          live_branches: state.live_branches,
          mentions: state.mentions,
          pending_mentions: state.mentions.filter(
            (m) => m.role === "human" && m.status === "pending",
          ),
        };
      }
      return res;
    };

    const makeConcurrentProvider = (tag) => ({
      name: `mock-${tag}`,
      stateful: true,
      async complete({ messages }) {
        const ctx = JSON.parse(messages[0].content);
        const u = ctx.human_attention?.mention?.universe;
        if (ctx.human_attention?.mention?.id === 99) {
          assert.equal(
            closedExtraProviders,
            1,
            "dropped `alt` provider must be reclaimed BEFORE next turn while worker is still running",
          );
          return { action: "reply", text: "main alive and alt reclaimed" };
        }
        arrived += 1;
        if (arrived === 2) releaseBarrier();
        await Promise.race([
          barrier,
          new Promise((_, reject) =>
            setTimeout(() => reject(new Error("parallel universe barrier timed out")), 3000),
          ),
        ]);
        if (u === "main") {
          return {
            action: "propose",
            summary: "Painted main pure red",
            text: BASE_SCENE.replace(
              "vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0)",
              "vec4(1.0, 0.0, 0.0, 1.0)",
            ),
          };
        }
        if (u === "alt") {
          return {
            action: "propose",
            summary: "Painted alt pure green",
            text: BASE_SCENE.replace(
              "vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0)",
              "vec4(0.0, 1.0, 0.0, 1.0)",
            ),
          };
        }
        throw new Error(`unexpected universe: ${u}`);
      },
      async close() {
        closedExtraProviders += 1;
      },
    });

    const res = await watchMentions(client, {
      agentName: "agy",
      maxTurns: 3,
      watchMs: 20,
      provider: makeConcurrentProvider("primary"),
      providerFactory: () => {
        createdProviders += 1;
        return makeConcurrentProvider(`extra-${createdProviders}`);
      },
      onEvent: (ev) => {
        if (ev.stage === "universe_reclaimed") reclaimedWhileRunning.push(ev.universe);
      },
    });

    assert.equal(res.turns, 3);
    assert.equal(arrived, 2, "both universes must execute concurrently in parallel");
    assert.equal(createdProviders, 1, "second universe must spawn its own isolated provider");
    assert.equal(closedExtraProviders, 1, "extra universe provider must close cleanly once on drop");
    assert.deepEqual(reclaimedWhileRunning, ["alt"]);
    assert.equal(replies.length, 3);

    // HEAD must still be `main` holding pure red (`alt` was cleanly dropped).
    const st = await client.request("universe", { action: "status" });
    assert.equal(st.head.branch, "main");
    const mainDoc = await client.forUniverse("main").document();
    assert.ok(
      mainDoc.text.includes("vec4(1.0, 0.0, 0.0, 1.0)"),
      "main universe must hold pure red",
    );
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testShadowDraftSurgicalEditsAndNoFullRewrite(bin, env) {
  const { dir, scenePath } = tempScene("surgical-draft");
  const client = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });

  const kernelText = `kernel surgical.tint@1 {
    requires { field.write; }
    param tint: Vec3 = vec3(1.0, 0.4, 0.1);
    output result: Image;
    compute {
        return vec4(tint, 1.0);
    }
}
`;
  const brokenScene = `use "kernels/tint.ent";
node draw: surgical.tint@1 {
    domain = vec2(8, 8);
    tint = vec3(0.2, 0.9, 0.3);
}
output result <- missing_node.result;
`;

  try {
    await client.evaluate({ time: 0.0 });

    // Turn 1: Create new `kernels/tint.ent` + broken `scene.esn` -> fails compile on scene.esn.
    // Attempt 2: Patch ONLY 1 line in `scene.esn` via surgical `edits: [{old, new}]`,
    // COMPLETELY OMITTING `kernels/tint.ent` — runtime carries it forward from `draftDocs`!
    const res1 = await evolve(client, {
      intent: "Add tinted kernel with surgical retry",
      maxAttempts: 3,
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Initial multi-file draft with deliberate scene wiring typo",
          documents: [
            { path: "kernels/tint.ent", text: kernelText },
            { path: "scene.esn", text: brokenScene },
          ],
        }),
        (feedback) => {
          assert.equal(feedback.trial_rejected, true);
          assert.ok(feedback.fault_excerpt, "fault_excerpt must point at broken scene line");
          return {
            action: "propose",
            summary: "Surgical 1-line fix on scene.esn without rewriting kernels/tint.ent",
            documents: [
              {
                path: "scene.esn",
                edits: [
                  {
                    old: "output result <- missing_node.result;",
                    new: "output result <- draw.result;",
                  },
                ],
              },
            ],
          };
        },
      ]),
    });
    assert.equal(res1.ok, true);
    assert.equal(res1.promoted, true);
    assert.equal(res1.attempts, 2);

    const after1 = await client.document({ all: true });
    const kDoc1 = after1.documents.find((d) => d.path === "kernels/tint.ent");
    assert.ok(kDoc1 && kDoc1.text.includes("surgical.tint@1"), "carried draft kernel must commit");

    // Turn 2: Surgical 1-line edit directly against the already-live `kernels/tint.ent`
    // without touching or rewriting `scene.esn` or the whole kernel!
    const res2 = await evolve(client, {
      intent: "Brighten tint alpha path surgically",
      maxAttempts: 2,
      provider: scriptedProvider([
        () => ({
          action: "propose",
          summary: "Surgical 1-line edit on live kernels/tint.ent",
          path: "kernels/tint.ent",
          edits: [
            {
              old: "return vec4(tint, 1.0);",
              new: "return vec4(tint * 0.5, 1.0);",
            },
          ],
        }),
      ]),
    });
    assert.equal(res2.ok, true);
    assert.equal(res2.promoted, true);
    assert.equal(res2.attempts, 1);

    const after2 = await client.document({ path: "kernels/tint.ent" });
    assert.ok(
      after2.text.includes("return vec4(tint * 0.5, 1.0);"),
      "surgical live edit must update only the target line",
    );
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function testIdleMultiUniverseHibernationAndWakeup(bin, env) {
  const { dir, scenePath } = tempScene("hibernation");
  const client = EntelechyClient.spawn(bin, scenePath, { args: ["--backend", "cpu"], env });
  try {
    await client.request("universe", { action: "spawn", name: "idle_world" });

    let nextPid = 1;
    const spawned = [];
    const closedPids = [];
    const seenHistoryOnWake = [];

    const makeStatefulProvider = () => {
      const pid = nextPid++;
      spawned.push(pid);
      return {
        name: `fake-cli#${pid}`,
        stateful: true,
        async complete({ messages }) {
          const userMsg = [...messages].reverse().find((m) => m.role === "user");
          const payload = JSON.parse(userMsg.content);
          if (payload.conversation_history) {
            seenHistoryOnWake.push({ pid, history: payload.conversation_history });
          }
          return {
            action: "reply",
            text: `ack from cli#${pid}`,
          };
        },
        async close() {
          closedPids.push(pid);
        },
      };
    };

    const mentions = [
      {
        id: 1,
        seq: 1,
        role: "human",
        sender: "human",
        target: "agy",
        universe: "idle_world",
        text: "first prompt on idle_world",
        status: "pending",
        stroke_ids: [],
      },
    ];
    let seq = 1;
    let queuedMain = false;
    let queuedWake = false;
    const events = [];

    const origAttention = client.attention.bind(client);
    client.attention = async (fields = {}) => {
      if (fields.intent_id != null) {
        const m = mentions.find((x) => x.id === fields.intent_id);
        if (m && fields.intent_status) m.status = fields.intent_status;
        if (fields.reply) {
          seq += 1;
        }
      }
      // Queue `main` turn after `idle_world` finishes so `main` is strictly warmer.
      if (!queuedMain && mentions[0].status === "done") {
        queuedMain = true;
        await new Promise((r) => setTimeout(r, 15));
        seq += 1;
        mentions.push({
          id: 2,
          seq,
          role: "human",
          sender: "human",
          target: "agy",
          universe: "main",
          text: "keep main warm",
          status: "pending",
          stroke_ids: [],
        });
      }
      // Once idle_world hibernates, enqueue a follow-up mention to verify transparent wake-up.
      if (!queuedWake && events.some((e) => e.stage === "universe_hibernated" && e.universe === "idle_world")) {
        queuedWake = true;
        seq += 1;
        mentions.push({
          id: 3,
          seq,
          role: "human",
          sender: "human",
          target: "agy",
          universe: "idle_world",
          text: "wake idle_world back up",
          status: "pending",
          stroke_ids: [],
        });
      }
      // Small delay on empty polls so idleTtlMs elapses cleanly without spinning.
      const pending = mentions.filter((m) => m.status === "pending");
      if (pending.length === 0 && !fields.intent_id) {
        await new Promise((r) => setTimeout(r, 20));
      }
      return {
        seq,
        strokes: [],
        mentions,
        pending_mentions: pending,
        live_branches: ["main", "idle_world"],
      };
    };

    const primaryProvider = makeStatefulProvider();
    const res = await watchMentions(client, {
      agentName: "agy",
      provider: primaryProvider,
      providerFactory: makeStatefulProvider,
      idleTtlMs: 45,
      watchMs: 25,
      maxTurns: 3,
      onEvent: (ev) => events.push(ev),
    });

    client.attention = origAttention;

    assert.equal(res.turns, 3, "all 3 turns (idle_world, main, woken idle_world) must finish");
    assert.ok(
      events.some((e) => e.stage === "universe_hibernated" && e.universe === "idle_world"),
      `expected idle_world hibernation event, got: ${JSON.stringify(events)}`,
    );
    assert.ok(
      events.some((e) => e.stage === "universe_woken" && e.universe === "idle_world"),
      `expected idle_world wake-up event, got: ${JSON.stringify(events)}`,
    );
    assert.ok(
      closedPids.includes(1),
      `hibernated provider #1 must have been closed, closed=${JSON.stringify(closedPids)}`,
    );
    assert.ok(
      spawned.length >= 3,
      `expected fresh provider #3 on wake-up, spawned=${JSON.stringify(spawned)}`,
    );
    const wakeCall = seenHistoryOnWake.find((h) => h.pid === 3);
    assert.ok(
      wakeCall &&
        wakeCall.history.some((m) => String(m.text || "").includes("first prompt on idle_world")),
      `woken CLI must inherit preserved universe history, got: ${JSON.stringify(seenHistoryOnWake)}`,
    );
    await primaryProvider.close?.();
  } finally {
    await client.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

async function main() {
  const bin = findBinary();
  const env = {
    ...process.env,
    ENTELECHY_PACKAGES: join(REPO_ROOT, "packages"),
  };

  await testSearchRepairGateAndPromote(bin, env);
  console.log("ai bridge: search + compile repair + finite gate/trace + atomic promote ok");
  await testMultiDocumentShadowCreation(bin, env);
  console.log("ai bridge: multi-document shadow trial, inspect (.ent + help) & atomic promote ok");
  await testVisualReviewClosedLoop(bin, env);
  console.log("ai bridge: multimodal visual review (shadow PNG -> revise -> accept -> commit) ok");
  await testTcpLiveCoCreationAndZeroPollution(bin, env);
  console.log("ai bridge: live TCP co-creation & zero-pollution rollback ok");
  await testResidentWatchMentionLoop(bin, env);
  console.log("ai bridge: resident --watch @agent mention -> working -> evolve -> reply ok");
  await testDataLayerAtomicCreationShadowRepairAndDeltaCache(bin, env);
  console.log("ai bridge: data layer atomic CSV + shadow repair + delta cache + receipt ok");
  await testMultiverseParallelAgentsAndScopedRouting(bin, env);
  console.log("ai bridge: multiverse parallel per-universe @agent + scoped protocol routing ok");
  await testShadowDraftSurgicalEditsAndNoFullRewrite(bin, env);
  console.log("ai bridge: shadow draft carryover + surgical edits without full rewrite ok");
  await testIdleMultiUniverseHibernationAndWakeup(bin, env);
  console.log("ai bridge: idle multi-universe CLI hibernation + transparent wake-up ok");
  console.log("RESULT: ok");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
