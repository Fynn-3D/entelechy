//! Model-agnostic LLM providers using Node 20+ built-in `fetch` and optional
//! local subscription CLI bridges (zero external deps).
//! Supports HTTP APIs (`openai`, `gemini`, `anthropic`, `ollama`) and local
//! resident/resumable CLIs (`agy`, `claude`, `codex`, `gemini-cli`).

import { spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

const CLI_DIRECTIVE =
  "IMPORTANT: Do NOT call local shell, file, or browser tools. Reply with ONLY one raw JSON action object matching the schema below; the Entelechy L7 bridge executes every inspect, search, param, shadow trial, and reply over the Creation Protocol. Match the human's language in `reply` / `summary`.";

const CLI_DIRECTIVE_VISION_FILE =
  "IMPORTANT: Do NOT call local shell, write, edit, or browser tools, and do NOT read project source files directly. The ONLY permitted local tool call is `read_file` on PNG paths explicitly listed under `[Attached live render PNG(s)]` when inspecting visuals. Reply with ONLY one raw JSON action object matching the schema below; the Entelechy L7 bridge executes every inspect, search, param, shadow trial, and reply over the Creation Protocol. Match the human's language in `reply` / `summary`.";

/**
 * Lazily stages base64 PNG renders into a private per-process temp directory
 * for CLI providers that inspect images by file path (`agy`, `codex`).
 * Writes zero files on text-only turns and cleans up automatically on close/exit.
 */
export function createVisionStager(prefix = "entelechy-vision") {
  const dir = join(
    tmpdir(),
    `${prefix}-${process.pid}-${Math.random().toString(36).slice(2, 8)}`,
  );
  let created = false;
  let seq = 0;
  const files = [];
  const ensureDir = () => {
    if (!created) {
      mkdirSync(dir, { recursive: true });
      created = true;
    }
    return dir;
  };
  const stage = (base64Pngs) => {
    if (!Array.isArray(base64Pngs) || base64Pngs.length === 0) return [];
    ensureDir();
    seq += 1;
    const written = [];
    for (let i = 0; i < base64Pngs.length; i += 1) {
      const p = join(dir, `frame_${seq}_${i}.png`);
      writeFileSync(p, Buffer.from(base64Pngs[i], "base64"));
      written.push(p.replace(/\\/g, "/"));
      files.push(p);
    }
    while (files.length > 6) {
      const old = files.shift();
      try {
        rmSync(old, { force: true });
      } catch {
        // ignore best-effort temp cleanup
      }
    }
    return written;
  };
  const cleanup = () => {
    if (!created) return;
    created = false;
    files.length = 0;
    try {
      rmSync(dir, { recursive: true, force: true });
    } catch {
      // ignore best-effort temp cleanup
    }
  };
  process.once("exit", cleanup);
  return { dir, ensureDir, stage, cleanup };
}

function formatCliTurn(
  system,
  messages,
  isFirstTurn,
  { allowVisionRead = false, hasStagedImages = false } = {},
) {
  const last = messages[messages.length - 1];
  const userText = String(last?.content || "");
  if (isFirstTurn) {
    const directive = allowVisionRead ? CLI_DIRECTIVE_VISION_FILE : CLI_DIRECTIVE;
    return `${directive}\n\n${system}\n\n---\nCurrent turn input (JSON):\n${userText}`;
  }
  if (allowVisionRead && hasStagedImages) {
    return `Next turn input (JSON). Inspect the attached PNG path(s) via read_file, then reply with ONLY one JSON action object:\n${userText}`;
  }
  return `Next turn input (JSON). Reply with ONLY one JSON action object (no tool calls):\n${userText}`;
}

function unescapePartialJsonString(raw) {
  let out = "";
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch !== "\\") {
      out += ch;
      continue;
    }
    if (i + 1 >= raw.length) break;
    const next = raw[++i];
    if (next === "n") out += "\n";
    else if (next === "r") out += "";
    else if (next === "t") out += "  ";
    else if (next === '"') out += '"';
    else if (next === "\\") out += "\\";
    else if (next === "/") out += "/";
    else if (next === "u" && i + 4 < raw.length) {
      const hex = raw.slice(i + 1, i + 5);
      if (/^[0-9a-fA-F]{4}$/.test(hex)) {
        out += String.fromCharCode(parseInt(hex, 16));
        i += 4;
      }
    } else {
      out += next;
    }
  }
  return out;
}

function extractPartialStringField(buf, key) {
  const re = new RegExp(`"${key}"\\s*:\\s*"`, "g");
  let match;
  let lastEnd = -1;
  while ((match = re.exec(buf)) !== null) {
    lastEnd = match.index + match[0].length;
  }
  if (lastEnd < 0) return null;
  let end = lastEnd;
  let escaped = false;
  while (end < buf.length) {
    const ch = buf[end];
    if (escaped) {
      escaped = false;
    } else if (ch === "\\") {
      escaped = true;
    } else if (ch === '"') {
      break;
    }
    end += 1;
  }
  return unescapePartialJsonString(buf.slice(lastEnd, end));
}

export function summarizeStreamingJson(buf) {
  const actionMatch = buf.match(/"action"\s*:\s*"([^"]+)"/);
  const action = actionMatch ? actionMatch[1] : null;
  const chars = buf.length;
  const sizeTag = chars >= 1000 ? `${(chars / 1000).toFixed(1)}k` : `${chars}`;

  if (action === "reply") {
    const fullReply = extractPartialStringField(buf, "text");
    if (fullReply && fullReply.trim()) {
      const replyText = fullReply.length > 960 ? fullReply.slice(-960) : fullReply;
      return { action, replyText, preview: replyText.replace(/\s+/g, " ").slice(0, 48), sizeTag };
    }
  }
  if (action === "propose") {
    const summary = extractPartialStringField(buf, "summary");
    const targetPath = extractPartialStringField(buf, "path");
    const codeText = extractPartialStringField(buf, "text");
    let codeTail = null;
    if (codeText && codeText.trim()) {
      const lines = codeText
        .split("\n")
        .map((l) => l.trimEnd())
        .filter((l) => l.trim().length > 0);
      if (lines.length > 0) {
        codeTail = lines.slice(-8).map((l) => `> ${l.slice(0, 72)}`);
      }
    }
    return {
      action,
      summary: summary ? summary.replace(/\s+/g, " ").trim().slice(0, 120) : null,
      targetPath: targetPath ? targetPath.trim() : null,
      codeTail,
      preview: summary ? summary.replace(/\s+/g, " ").trim().slice(0, 44) : null,
      sizeTag,
    };
  }
  if (action === "param") {
    const replyText = extractPartialStringField(buf, "reply");
    return {
      action,
      replyText: replyText ? replyText.trim() : null,
      preview: replyText ? replyText.replace(/\s+/g, " ").slice(0, 44) : null,
      sizeTag,
    };
  }
  return { action, preview: null, sizeTag };
}

function makeAbortError(msg = "cancelled") {
  const err = new Error(msg);
  err.name = "AbortError";
  return err;
}

function createStreamJsonCliProvider({
  label,
  command,
  args,
  formatInput,
  parseResult,
  parseProgress = null,
  supportsVision = false,
  allowVisionRead = false,
  onStart = null,
  onClose = null,
}) {
  let child = null;
  let rl = null;
  let stderr = "";
  let sentTurns = 0;
  let pending = null;

  const ensureStarted = () => {
    if (child && child.exitCode === null && !child.killed) {
      return;
    }
    sentTurns = 0;
    stderr = "";
    onStart?.();
    const proc = spawn(command, args, { stdio: ["pipe", "pipe", "pipe"] });
    child = proc;
    proc.stderr.on("data", (chunk) => {
      if (child !== proc) return;
      stderr += chunk.toString();
      if (stderr.length > 8192) stderr = stderr.slice(-8192);
    });
    const procRl = createInterface({ input: proc.stdout, crlfDelay: Infinity });
    rl = procRl;
    procRl.on("line", (line) => {
      if (child !== proc) return;
      const trimmed = line.trim();
      if (!trimmed || !pending) return;
      let ev;
      try {
        ev = JSON.parse(trimmed);
      } catch {
        return;
      }
      if (parseProgress && pending.onProgress) {
        const prog = parseProgress(ev, pending.state);
        if (prog) {
          try {
            pending.onProgress(prog);
          } catch {
            // ignore progress callback errors
          }
        }
      }
      const res = parseResult(ev);
      if (!res) return;
      const cur = pending;
      pending = null;
      cur.cleanup?.();
      if (res.error) {
        cur.reject(new Error(`${label}: ${res.error}`));
      } else {
        cur.resolve(res.text);
      }
    });
    proc.on("exit", (code, sig) => {
      if (child !== proc) return;
      if (pending) {
        const cur = pending;
        pending = null;
        cur.cleanup?.();
        cur.reject(
          new Error(
            `${label} exited unexpectedly (code=${code}, sig=${sig}): ${stderr.trim().slice(-400)}`,
          ),
        );
      }
      child = null;
      rl = null;
    });
    proc.on("error", (err) => {
      if (child !== proc) return;
      if (pending) {
        const cur = pending;
        pending = null;
        cur.cleanup?.();
        cur.reject(new Error(`failed to launch ${label}: ${err.message}`));
      }
      child = null;
      rl = null;
    });
  };

  return {
    name: label,
    supportsVision,
    stateful: true,
    hasContext() {
      return Boolean(child && child.exitCode === null && !child.killed && sentTurns > 0);
    },
    warmup() {
      try {
        ensureStarted();
      } catch {
        // Defer error reporting until the first active turn.
      }
    },
    async complete({ system, messages, onProgress = null, signal = null }) {
      if (signal?.aborted) {
        throw makeAbortError();
      }
      ensureStarted();
      const lastImages = supportsVision ? messages[messages.length - 1]?.images || [] : [];
      const prompt = formatCliTurn(system, messages, sentTurns === 0, {
        allowVisionRead,
        hasStagedImages: allowVisionRead && lastImages.length > 0,
      });
      sentTurns += 1;
      const rawText = await new Promise((resolve, reject) => {
        const onAbort = () => {
          if (pending !== entry) return;
          pending = null;
          const proc = child;
          child = null;
          rl = null;
          sentTurns = 0;
          try {
            proc?.stdin?.end();
          } catch {
            // ignore
          }
          try {
            proc?.kill();
          } catch {
            // ignore
          }
          reject(makeAbortError());
        };
        const cleanup = () => {
          if (signal) signal.removeEventListener("abort", onAbort);
        };
        const entry = {
          resolve,
          reject,
          onProgress,
          cleanup,
          state: { buf: "", thinkingChars: 0 },
        };
        pending = entry;
        if (signal) {
          signal.addEventListener("abort", onAbort, { once: true });
        }
        child.stdin.write(`${JSON.stringify(formatInput(prompt, lastImages))}\n`);
      });
      return extractJson(rawText);
    },
    async close() {
      const proc = child;
      child = null;
      rl = null;
      if (proc && proc.exitCode === null) {
        try {
          proc.stdin.end();
        } catch {
          // ignore
        }
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            try {
              proc.kill();
            } catch {
              // ignore
            }
            resolve();
          }, 1500);
          proc.once("exit", () => {
            clearTimeout(timer);
            resolve();
          });
        });
      }
      onClose?.();
    },
  };
}

function runStdinCli(command, args, stdinText, signal = null) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(makeAbortError());
      return;
    }
    const child = spawn(command, args, {
      stdio: ["pipe", "pipe", "pipe"],
      shell: process.platform === "win32" && /\.(cmd|bat|ps1)$/i.test(command),
    });
    let stdout = "";
    let stderr = "";
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      try {
        child.kill();
      } catch {
        // ignore
      }
      reject(makeAbortError());
    };
    const cleanup = () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    };
    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }
    child.stdout.on("data", (c) => {
      stdout += c.toString();
    });
    child.stderr.on("data", (c) => {
      stderr += c.toString();
    });
    child.on("error", (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(`failed to launch ${command}: ${err.message}`));
    });
    child.on("exit", (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (code === 0) {
        resolve({ stdout, stderr });
      } else {
        reject(new Error(`${command} exited ${code}: ${(stderr || stdout).trim().slice(-500)}`));
      }
    });
    child.stdin.write(stdinText, "utf8");
    child.stdin.end();
  });
}

function escapeControlCharsInJsonStrings(src) {
  let out = "";
  let inString = false;
  let escaped = false;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (!inString) {
      if (ch === '"') inString = true;
      out += ch;
      continue;
    }
    if (escaped) {
      escaped = false;
      out += ch;
      continue;
    }
    if (ch === "\\") {
      escaped = true;
      out += ch;
      continue;
    }
    if (ch === '"') {
      inString = false;
      out += ch;
      continue;
    }
    const code = ch.charCodeAt(0);
    if (code < 0x20) {
      if (ch === "\n") out += "\\n";
      else if (ch === "\r") out += "\\r";
      else if (ch === "\t") out += "\\t";
      else out += `\\u${code.toString(16).padStart(4, "0")}`;
    } else {
      out += ch;
    }
  }
  return out;
}

function tryParseJson(candidate) {
  try {
    return { ok: true, value: JSON.parse(candidate) };
  } catch (firstErr) {
    try {
      return { ok: true, value: JSON.parse(escapeControlCharsInJsonStrings(candidate)) };
    } catch {
      return { ok: false, error: firstErr };
    }
  }
}

/**
 * Extracts a JSON object from a model reply (handling markdown code fences
 * and raw unescaped control characters inside multiline code strings).
 */
export function extractJson(text) {
  const raw = String(text || "").trim();
  if (!raw) {
    const err = new Error("provider returned an empty response");
    err.code = "JSON_PARSE_ERROR";
    throw err;
  }
  const fence = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const body = fence ? fence[1].trim() : raw;
  const direct = tryParseJson(body);
  if (direct.ok) return direct.value;

  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start >= 0 && end > start) {
    const sliced = tryParseJson(body.slice(start, end + 1));
    if (sliced.ok) return sliced.value;
    const err = new Error(sliced.error?.message || `invalid JSON object in provider reply`);
    err.code = "JSON_PARSE_ERROR";
    throw err;
  }
  const err = new Error(`provider reply did not contain valid JSON: ${body.slice(0, 240)}`);
  err.code = "JSON_PARSE_ERROR";
  throw err;
}

export function createProvider({
  provider = "openai",
  model,
  apiKey,
  baseUrl,
  temperature = 0.1,
  effort = null,
} = {}) {
  const name = String(provider).toLowerCase();

  if (name === "openai") {
    const key = apiKey || process.env.OPENAI_API_KEY;
    const url = (baseUrl || process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/$/, "");
    const modelId = model || process.env.OPENAI_MODEL || "gpt-4o-mini";
    return {
      name: `openai:${modelId}`,
      supportsVision: true,
      async complete({ system, messages, signal = null }) {
        if (!key && url.startsWith("https://api.openai.com")) {
          throw new Error("OPENAI_API_KEY is required for OpenAI provider");
        }
        const apiMessages = [
          { role: "system", content: system },
          ...messages.map((m) => ({
            role: m.role,
            content: m.images?.length
              ? [
                  { type: "text", text: m.content },
                  ...m.images.map((png) => ({
                    type: "image_url",
                    image_url: { url: `data:image/png;base64,${png}` },
                  })),
                ]
              : m.content,
          })),
        ];
        const headers = { "content-type": "application/json" };
        if (key) headers.authorization = `Bearer ${key}`;
        const res = await fetch(`${url}/chat/completions`, {
          method: "POST",
          headers,
          ...(signal ? { signal } : {}),
          body: JSON.stringify({
            model: modelId,
            temperature,
            response_format: { type: "json_object" },
            messages: apiMessages,
          }),
        });
        if (!res.ok) {
          throw new Error(`OpenAI API ${res.status}: ${await res.text()}`);
        }
        const data = await res.json();
        return extractJson(data.choices?.[0]?.message?.content);
      },
    };
  }

  if (name === "gemini") {
    const key = apiKey || process.env.GEMINI_API_KEY;
    const url = (baseUrl || "https://generativelanguage.googleapis.com/v1beta").replace(/\/$/, "");
    const modelId = model || process.env.GEMINI_MODEL || "gemini-2.5-flash";
    return {
      name: `gemini:${modelId}`,
      supportsVision: true,
      async complete({ system, messages, signal = null }) {
        if (!key) {
          throw new Error("GEMINI_API_KEY is required for Gemini provider");
        }
        const contents = messages.map((m) => {
          const parts = [{ text: m.content }];
          for (const png of m.images || []) {
            parts.push({ inline_data: { mime_type: "image/png", data: png } });
          }
          return { role: m.role === "assistant" ? "model" : "user", parts };
        });
        const res = await fetch(
          `${url}/models/${encodeURIComponent(modelId)}:generateContent?key=${encodeURIComponent(key)}`,
          {
            method: "POST",
            headers: { "content-type": "application/json" },
            ...(signal ? { signal } : {}),
            body: JSON.stringify({
              system_instruction: { parts: [{ text: system }] },
              contents,
              generationConfig: {
                temperature,
                responseMimeType: "application/json",
              },
            }),
          },
        );
        if (!res.ok) {
          throw new Error(`Gemini API ${res.status}: ${await res.text()}`);
        }
        const data = await res.json();
        const text = data.candidates?.[0]?.content?.parts?.map((p) => p.text || "").join("") || "";
        return extractJson(text);
      },
    };
  }

  if (name === "anthropic") {
    const key = apiKey || process.env.ANTHROPIC_API_KEY;
    const url = (baseUrl || "https://api.anthropic.com/v1").replace(/\/$/, "");
    const modelId = model || process.env.ANTHROPIC_MODEL || "claude-sonnet-4-20250514";
    return {
      name: `anthropic:${modelId}`,
      supportsVision: true,
      async complete({ system, messages, signal = null }) {
        if (!key) {
          throw new Error("ANTHROPIC_API_KEY is required for Anthropic provider");
        }
        const apiMessages = messages.map((m) => ({
          role: m.role,
          content: m.images?.length
            ? [
                { type: "text", text: m.content },
                ...m.images.map((png) => ({
                  type: "image",
                  source: { type: "base64", media_type: "image/png", data: png },
                })),
              ]
            : m.content,
        }));
        const res = await fetch(`${url}/messages`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
          },
          ...(signal ? { signal } : {}),
          body: JSON.stringify({
            model: modelId,
            max_tokens: 4096,
            temperature,
            system,
            messages: apiMessages,
          }),
        });
        if (!res.ok) {
          throw new Error(`Anthropic API ${res.status}: ${await res.text()}`);
        }
        const data = await res.json();
        const text = data.content?.filter((b) => b.type === "text").map((b) => b.text).join("") || "";
        return extractJson(text);
      },
    };
  }

  if (name === "ollama") {
    const url = (baseUrl || process.env.OLLAMA_HOST || "http://127.0.0.1:11434").replace(/\/$/, "");
    const modelId = model || process.env.OLLAMA_MODEL || "qwen2.5-coder:14b";
    return {
      name: `ollama:${modelId}`,
      supportsVision: true,
      async complete({ system, messages, signal = null }) {
        const res = await fetch(`${url}/api/chat`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          ...(signal ? { signal } : {}),
          body: JSON.stringify({
            model: modelId,
            stream: false,
            format: "json",
            options: { temperature },
            messages: [
              { role: "system", content: system },
              ...messages.map((m) => ({
                role: m.role,
                content: m.content,
                ...(m.images?.length ? { images: m.images } : {}),
              })),
            ],
          }),
        });
        if (!res.ok) {
          throw new Error(`Ollama API ${res.status}: ${await res.text()}`);
        }
        const data = await res.json();
        return extractJson(data.message?.content);
      },
    };
  }

  if (name === "agy" || name === "antigravity") {
    const bin = process.env.ENTELECHY_AGY_BIN || "agy";
    const eff = String(effort || process.env.ENTELECHY_AGENT_EFFORT || "medium").trim();
    const visionStager = createVisionStager("entelechy-agy-vision");
    const args = [
      "--input-format",
      "stream-json",
      "--output-format",
      "stream-json",
      "--disable-slash-commands",
      "--add-dir",
      visionStager.dir,
    ];
    if (eff && eff !== "default") args.push("--effort", eff);
    if (model) args.push("--model", model);
    return createStreamJsonCliProvider({
      label: model ? `agy:${model}` : eff ? `agy:${eff}` : "agy",
      command: bin,
      args,
      supportsVision: true,
      allowVisionRead: true,
      onStart: () => {
        visionStager.ensureDir();
      },
      onClose: () => {
        visionStager.cleanup();
      },
      formatInput: (prompt, images = []) => {
        const paths = visionStager.stage(images);
        const content = paths.length
          ? `${prompt}\n\n[Attached live render PNG(s) — call \`read_file\` on each path below to inspect the actual pixels before emitting your JSON action]:\n${paths.map((p) => `- ${p}`).join("\n")}`
          : prompt;
        return {
          event: "user",
          message: { role: "user", content },
        };
      },
      parseResult: (ev) => {
        if (ev?.event !== "result" || !ev.result) return null;
        if (ev.result.status !== "SUCCESS") {
          return { error: ev.result.error || ev.result.status || "turn failed" };
        }
        return { text: ev.result.response || "" };
      },
      parseProgress: (ev, state) => {
        if (ev?.event !== "step_update" || !ev.step_update) return null;
        const su = ev.step_update;
        const delta = typeof su.text_delta === "string" ? su.text_delta : "";
        if (su.step_type === "agent_response") {
          if (delta) state.buf += delta;
          if (!state.buf) return null;
          return { kind: "stream", ...summarizeStreamingJson(state.buf) };
        }
        if (su.step_type === "tool" && su.tool_name === "read_file") {
          return { kind: "vision", tool: "read_file" };
        }
        if (su.step_type && su.step_type !== "user_input") {
          state.thinkingChars += delta.length || 1;
          return { kind: "thinking", chars: state.thinkingChars };
        }
        return null;
      },
    });
  }

  if (name === "claude" || name === "claude-cli") {
    const bin =
      process.env.ENTELECHY_CLAUDE_BIN ||
      (process.platform === "win32" ? "claude.cmd" : "claude");
    const args = ["-p", "--input-format", "stream-json", "--output-format", "stream-json"];
    if (model) args.push("--model", model);
    return createStreamJsonCliProvider({
      label: model ? `claude:${model}` : "claude",
      command: bin,
      args,
      supportsVision: true,
      formatInput: (prompt, images = []) => ({
        type: "user",
        message: {
          role: "user",
          content: images.length
            ? [
                { type: "text", text: prompt },
                ...images.map((png) => ({
                  type: "image",
                  source: { type: "base64", media_type: "image/png", data: png },
                })),
              ]
            : prompt,
        },
      }),
      parseResult: (ev) => {
        if (ev?.type !== "result") return null;
        if (ev.is_error) {
          return { error: ev.result || "claude turn failed" };
        }
        return { text: ev.result || "" };
      },
    });
  }

  if (name === "codex" || name === "codex-cli") {
    const bin =
      process.env.ENTELECHY_CODEX_BIN ||
      (process.platform === "win32" ? "codex.cmd" : "codex");
    const visionStager = createVisionStager("entelechy-codex-vision");
    let threadId = null;
    return {
      name: model ? `codex:${model}` : "codex",
      supportsVision: true,
      stateful: true,
      hasContext() {
        return threadId !== null;
      },
      async complete({ system, messages, signal = null }) {
        const prompt = formatCliTurn(system, messages, threadId === null);
        const lastImages = messages[messages.length - 1]?.images || [];
        const imgPaths = visionStager.stage(lastImages);
        const args = threadId
          ? ["exec", "resume", threadId, "--json", "--skip-git-repo-check"]
          : ["exec", "--json", "--skip-git-repo-check", "-s", "read-only"];
        for (const p of imgPaths) {
          args.push("-i", p);
        }
        if (model) args.push("-m", model);
        args.push("-");
        const { stdout } = await runStdinCli(bin, args, prompt, signal);
        let replyText = "";
        for (const rawLine of stdout.split(/\r?\n/)) {
          const line = rawLine.trim();
          if (!line) continue;
          try {
            const ev = JSON.parse(line);
            if (ev.thread_id) threadId = ev.thread_id;
            if (ev.type === "item.completed" && ev.item?.type === "agent_message" && ev.item.text) {
              replyText = ev.item.text;
            } else if (ev.type === "message" && ev.role === "assistant" && ev.text) {
              replyText = ev.text;
            }
          } catch {
            // ignore non-JSON progress lines
          }
        }
        return extractJson(replyText || stdout);
      },
      async close() {
        visionStager.cleanup();
      },
    };
  }

  if (name === "gemini-cli") {
    const bin =
      process.env.ENTELECHY_GEMINI_BIN ||
      (process.platform === "win32" ? "gemini.cmd" : "gemini");
    return {
      name: model ? `gemini-cli:${model}` : "gemini-cli",
      async complete({ system, messages, signal = null }) {
        const prompt = formatCliTurn(system, messages, true);
        const args = ["-p", "", "--output-format", "json"];
        if (model) args.push("-m", model);
        const { stdout } = await runStdinCli(bin, args, prompt, signal);
        try {
          const parsed = JSON.parse(stdout);
          if (typeof parsed?.response === "string") {
            return extractJson(parsed.response);
          }
        } catch {
          // fall through to direct JSON extraction
        }
        return extractJson(stdout);
      },
    };
  }

  throw new Error(
    `unknown provider "${provider}"; use openai, gemini, anthropic, ollama, agy, claude, codex, or gemini-cli`,
  );
}
