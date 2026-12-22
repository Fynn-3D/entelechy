//! L7 AI Meta-Runtime: 5-stage deterministic capability compiler loop over
//! the Entelechy Creation Protocol (`observe -> search -> plan -> shadow trial
//! & auto-repair -> atomic promote`).
//!
//! Never accesses the Host directly: every world read, capability discovery,
//! speculative shadow verification, and atomic promotion flows strictly
//! through the minimal Creation Protocol (`status`, `graph`, `document`,
//! `read`, `catalog`, `trial`).

const STOP_WORDS = new Set([
  "a", "an", "the", "to", "for", "of", "in", "on", "with", "and", "or",
  "add", "make", "create", "update", "change", "keep", "scene", "this",
  "that", "into", "from", "using", "under", "over", "fps", "ms",
]);

const SYSTEM_PROMPT = `You are the Entelechy L7 Capability Compiler.
You evolve a live Entelechy scene (.esn graph + .ent Kernels) through structured JSON actions.

Core Entelechy rules:
1. Reuse existing capabilities from the catalog ("use \\"<pkg>.entpkg\\";" or "node x: graph \\"<pkg>.entpkg/graphs/g.esn\\" { ... }") before writing new Kernels.
2. Never invent language keywords or builtins. Every Kernel declares explicit "requires { ... }", typed inputs/params/outputs, and a bounded body.
3. Fast 1-turn execution: all small local .ent/.esn files are ALREADY provided in \`local_documents\` and declared scene-local text data tables (.csv/.json/.txt) in \`data_inputs\` (unchanged files already in your session history appear as \`{"path": ..., "unchanged": true}\`; call \`inspect\` only if you need to re-read one or inspect a builtin). Prefer answering in ONE turn: emit \`reply\` for questions, \`param\` for live parameter tweaks, or \`propose\` directly when editing Kernels, scene, or data tables. Only call \`search\` when you need package entry signatures not yet listed.
4. Every proposed change is verified inside an isolated in-memory shadow session via the protocol's \`trial\` operation before it ever touches disk or the live world.

Entelechy .ent / .esn compact reference:
- Types: Float, Int, Bool, Vec2, Vec3, Vec4, Image (alias for Grid<Vec4>), Grid<T>, Rows<T>.
- Capabilities: requires { field.read; field.write; time.read; input.read; } (declare only what is used).
- Builtins: coord() -> Vec2, icoord() -> Vec2 (integer cell coords), size() -> Vec2, time() -> Float, dt() -> Float, pointer() -> Vec2, pointer_down() -> Bool, sample(img) -> Vec4, at(field, pos), at_linear(field, pos), int(x) -> Int, float(x) -> Float.
- Math & bits: abs, min, max, clamp, mix, step, smoothstep, floor, ceil, fract, mod, sin, cos, atan2, sqrt, exp, pow, dot, length, normalize; integer bitwise operators are & | ^ << >> >>> (not function names).
- Control flow: immutable let x = ...; expression if cond { a } else { b } (NO ?: ternary!); match i { 0 => a, _ => b }; bounded loop N with acc = init { next } (or loop N with acc = init until done { next }). No for/while/let mut/recursion; avoid NaN/Inf/div-by-zero.
- Data layer (.csv / .json / .txt): separate tunable tables/configs from Kernel law via scene inputs: \`input mobs: Rows<MobSpec> = "data/mobs.csv";\` (CSV headers or JSON object keys match struct fields by name; vector lanes use \`.x/.y/.z/.w\`), or \`input txt: Rows<Int> = bytes "data/levels.txt";\`. Create brand-new \`data/*.csv\`, \`data/*.json\`, or \`data/*.txt\` files atomically alongside \`scene.esn\` in \`propose.documents\`. Editing already-declared data files alone hot-reloads immediately with zero Kernel recompile. Author \`tests/*.replay\` only when the human asks for regression tests or locks final behavior.
- Typed Field assets (.field): Entelechy's native zero-copy binary tensor/table format. Declared \`.field\` inputs appear in \`field_inputs\` with schema, domain, and channel stats (never raw binary). Never write raw text for \`.field\`; to freeze/bake any live node/output/input into a scene-local \`.field\` asset and wire it atomically in ONE \`propose.documents\` call, emit \`{"path": "data/map.field", "from_node": "gen", "port": "result"}\` (or \`from_output\` / \`from_input\`) alongside \`{"text": "...updated scene.esn declaring input map: Grid<Float> = \\"data/map.field\\";..."}\`.

Reply with ONE JSON object matching one of these actions:

1) Search the capability catalog for existing packages, Kernels, or preset graphs:
{
  "action": "search",
  "query": "blur",
  "package": null,
  "kind": null,
  "mode": null,
  "input": "Image",
  "output": null
}

2) Inspect local scene documents (.ent/.esn) or look up live language/builtin help:
{
  "action": "inspect",
  "paths": ["kernels/sim.ent"],
  "help": ["at_linear"]
}

3) Propose a candidate scene/Kernel change to run through shadow verification gates:
{
  "action": "propose",
  "summary": "Brief description of the change",
  "path": null,
  "text": "...full document text (omit if using edits or documents)...",
  "edits": null,
  "documents": null,
  "reset": null,
  "look_after": false
}
Note: for multi-file changes (such as adding/editing a local .ent Kernel or data/*.csv|json|txt file and wiring it in scene.esn), use "documents": [{"path": "data/mobs.csv", "text": "..."}, {"text": "...root scene.esn..."}]. If you resize a \`<~\` state node's domain/element count or change its initial layout, set \`"reset": "node_name"\` (or \`true\`) so live \`<~\` state re-initializes from the new initial source. Leave \`"look_after"\` omitted/false for routine logic, data, or param edits so hot-swaps finish in ONE turn; set \`"look_after": true\` ONLY when \`supports_vision: true\` and you want to visually inspect the shadow-rendered PNG (e.g. checking UI/menu alignment, palette, or VFX appearance) before promoting with \`accept\`.

4) Accept a shadow-verified visual preview (ONLY when prompted with \`visual_review_needed: true\`):
{
  "action": "accept",
  "summary": "Visual check passed; promote shadow change to the live world"
}

5) Live-tune one or more declared scene parameters instantly (zero recompile, ideal when the user asks to tweak an existing param like palette/intensity/wind/speed):
{
  "action": "param",
  "params": { "palette": 1.0 },
  "reply": "Brief explanation in the human's language"
}

6) Reply directly in natural language without changing the scene (for questions, explanations, status checks, or casual conversation):
{
  "action": "reply",
  "text": "Helpful concise reply in the human's language"
}

7) Inspect the live rendered frame visually/numerically on demand (attaches PNG when \`supports_vision: true\` plus channel stats for any output or node). Use \`look\` ONLY when visual appearance, UI alignment, palette, or VFX quality matters (or when asked how it looks); skip \`look\` for pure logic/data/param edits so turns stay fast:
{
  "action": "look",
  "output": null,
  "node": null
}`;

function extractKeywords(intent) {
  const words = String(intent || "")
    .toLowerCase()
    .replace(/[^a-z0-9_.\- ]+/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !STOP_WORDS.has(w));
  return [...new Set(words)].slice(0, 4);
}

function summarizeCatalog(cat, { compact = false, includeEntries = true, maxEntries = 24 } = {}) {
  const packages = (cat?.packages || []).map((p) =>
    compact
      ? {
          name: p.name,
          use_path: p.use_path,
          kernels: p.kernels,
          graphs: p.graphs,
        }
      : {
          name: p.name,
          id: p.id,
          use_path: p.use_path,
          kernels: p.kernels,
          graphs: p.graphs,
          doc: p.doc,
        },
  );
  const out = {
    packages,
    total: cat?.total ?? 0,
  };
  if (includeEntries) {
    out.entries = (cat?.entries || []).slice(0, maxEntries).map((e) =>
      compact
        ? {
            kind: e.kind,
            id: e.id,
            use: e.use,
            inputs: e.inputs,
            params: e.params,
            outputs: e.outputs,
          }
        : {
            kind: e.kind,
            id: e.id,
            package: e.package,
            use: e.use,
            mode: e.mode,
            doc: e.doc,
            inputs: e.inputs,
            params: e.params,
            outputs: e.outputs,
          },
    );
  } else {
    out.hint = 'call action:"search" to inspect package entry signatures';
  }
  return out;
}

function isAbortError(err, signal) {
  return Boolean(signal?.aborted || err?.name === "AbortError");
}

function throwIfAborted(signal) {
  if (signal?.aborted) {
    const err = new Error("cancelled");
    err.name = "AbortError";
    throw err;
  }
}

async function applyStateReset(client, resetSpec) {
  if (!resetSpec) return;
  if (resetSpec === true || resetSpec === "*") {
    await client.request("reset", {}).catch(() => {});
    return;
  }
  const nodes = Array.isArray(resetSpec) ? resetSpec : [resetSpec];
  for (const n of nodes) {
    const name = String(n || "").trim();
    if (!name) continue;
    await client.request("reset", { node: name }).catch(() => {});
  }
}

function normalizeRelPath(rawPath, rootAbs, rootRel) {
  if (typeof rawPath !== "string") return null;
  const trimmed = rawPath.trim();
  if (!trimmed) return null;
  const slash = trimmed.replace(/\\/g, "/");
  const absNorm = typeof rootAbs === "string" ? rootAbs.replace(/\\/g, "/") : "";
  const relName = (rootRel || "scene.esn").replace(/\\/g, "/");
  if (absNorm && slash.toLowerCase() === absNorm.toLowerCase()) {
    return relName;
  }
  const absDir = absNorm.includes("/") ? absNorm.slice(0, absNorm.lastIndexOf("/") + 1) : "";
  if (absDir && slash.toLowerCase().startsWith(absDir.toLowerCase())) {
    const sub = slash.slice(absDir.length).replace(/^\/+/, "");
    return sub || relName;
  }
  if (/^fork:\/\//i.test(slash)) {
    const idx = slash.lastIndexOf("/");
    return idx >= 0 ? slash.slice(idx + 1) : relName;
  }
  return slash.replace(/^\.\//, "").replace(/^\/+/, "");
}

function sanitizeDocEntry(raw, docCtx) {
  if (!raw || typeof raw !== "object") return null;
  const clean = {};
  const normPath = normalizeRelPath(raw.path, docCtx?.rootAbs, docCtx?.rootRel);
  if (normPath) clean.path = normPath;
  const fromNode = typeof raw.from_node === "string" && raw.from_node.trim() ? raw.from_node.trim() : null;
  const fromOutput = typeof raw.from_output === "string" && raw.from_output.trim() ? raw.from_output.trim() : null;
  const fromInput = typeof raw.from_input === "string" && raw.from_input.trim() ? raw.from_input.trim() : null;
  if (fromNode || fromOutput || fromInput) {
    if (!clean.path) return null;
    if (fromNode) clean.from_node = fromNode;
    else if (fromOutput) clean.from_output = fromOutput;
    else if (fromInput) clean.from_input = fromInput;
    if (typeof raw.port === "string" && raw.port.trim()) {
      clean.port = raw.port.trim();
    }
    return clean;
  }
  const text =
    typeof raw.text === "string"
      ? raw.text
      : typeof raw.content === "string"
        ? raw.content
        : null;
  if (text != null) {
    clean.text = text;
  } else if (Array.isArray(raw.edits) && raw.edits.length > 0) {
    clean.edits = raw.edits;
  } else {
    return null;
  }
  if (typeof raw.expect === "string" && raw.expect.trim()) {
    const target = clean.path || docCtx?.rootRel || "scene.esn";
    const knownVersion = docCtx?.knownVersions?.get(target);
    // Drop stale/invented `expect` hashes or `expect` on brand-new files.
    if (knownVersion && knownVersion === raw.expect.trim()) {
      clean.expect = raw.expect.trim();
    }
  }
  return clean;
}

export function buildTrialRequest(proposal, gates, commit, docCtx = null) {
  const req = {
    steps: gates.steps ?? 2,
    measure: gates.measure ?? true,
    forbid_nonfinite: gates.forbid_nonfinite ?? true,
    forbid_download: gates.forbid_download ?? false,
    include_png: gates.include_png ?? false,
    commit,
  };
  if (gates.max_frame_ms != null) req.max_frame_ms = gates.max_frame_ms;
  if (gates.dt != null) req.dt = gates.dt;
  if (gates.fresh_state != null || proposal.reset) {
    req.fresh_state = Boolean(gates.fresh_state || proposal.reset);
  }
  if (gates.read_outputs != null) req.read_outputs = gates.read_outputs;
  if (gates.window != null) req.window = gates.window;
  if (gates.scale != null) req.scale = gates.scale;
  if (proposal.params && typeof proposal.params === "object" && !Array.isArray(proposal.params)) {
    req.params = proposal.params;
  }

  if (Array.isArray(proposal.documents) && proposal.documents.length > 0) {
    const dedup = new Map();
    const relRoot = (docCtx?.rootRel || "scene.esn").replace(/\\/g, "/");
    for (const entry of proposal.documents) {
      const clean = sanitizeDocEntry(entry, docCtx);
      if (!clean) continue;
      const key = (clean.path || relRoot).toLowerCase();
      dedup.set(key, clean);
    }
    const cleanedDocs = [...dedup.values()];
    if (cleanedDocs.length > 0) {
      req.documents = cleanedDocs;
    }
  } else {
    const clean = sanitizeDocEntry(proposal, docCtx);
    if (clean) {
      if (clean.path != null) req.path = clean.path;
      if (clean.from_node != null) req.from_node = clean.from_node;
      else if (clean.from_output != null) req.from_output = clean.from_output;
      else if (clean.from_input != null) req.from_input = clean.from_input;
      else if (clean.text != null) req.text = clean.text;
      else if (clean.edits != null) req.edits = clean.edits;
      if (clean.port != null) req.port = clean.port;
      if (clean.expect != null) req.expect = clean.expect;
    }
  }
  return req;
}

function extractFaultExcerpt(proposal, fault, docCtx) {
  let lineNo = Number(fault?.line);
  if (!Number.isInteger(lineNo) || lineNo < 1) {
    const m = String(fault?.message || "").match(/\bline\s+(\d+)\b/i);
    lineNo = m ? Number(m[1]) : NaN;
  }
  if (!Number.isInteger(lineNo) || lineNo < 1) return null;
  const faultPath = normalizeRelPath(fault?.path, docCtx?.rootAbs, docCtx?.rootRel);
  const relRoot = (docCtx?.rootRel || "scene.esn").replace(/\\/g, "/");
  let source = null;
  if (Array.isArray(proposal?.documents) && proposal.documents.length > 0) {
    const match =
      proposal.documents.find((d) => {
        const p = normalizeRelPath(d?.path, docCtx?.rootAbs, docCtx?.rootRel) || relRoot;
        return faultPath && p.toLowerCase() === faultPath.toLowerCase();
      }) || proposal.documents[0];
    source = typeof match?.text === "string" ? match.text : typeof match?.content === "string" ? match.content : null;
  } else if (typeof proposal?.text === "string") {
    source = proposal.text;
  } else if (typeof proposal?.content === "string") {
    source = proposal.content;
  }
  if (!source) return null;
  const lines = source.split(/\r?\n/);
  if (lineNo > lines.length) return null;
  const start = Math.max(1, lineNo - 3);
  const end = Math.min(lines.length, lineNo + 3);
  const excerpt = [];
  for (let i = start; i <= end; i += 1) {
    const marker = i === lineNo ? ">>" : "  ";
    excerpt.push(`${marker} L${i}: ${lines[i - 1]}`);
  }
  return excerpt.join("\n");
}

/**
 * Runs the closed-loop L7 capability evolution cycle against a live Entelechy client:
 *   observe (+ optional PNG) -> search/inspect (catalog, local .ent docs, help) ->
 *   shadow trial gates & auto-repair -> optional multimodal visual review -> atomic promote.
 *
 * @param {import("./client.mjs").EntelechyClient} client
 * @param {object} options
 * @param {string} options.intent - Natural-language goal.
 * @param {{ name?: string, complete: (req: { system: string, messages: Array<{role: string, content: string, images?: string[]}> }) => Promise<object> }} options.provider
 * @param {number} [options.maxAttempts=4] - Maximum shadow trial attempts.
 * @param {number} [options.maxSearches=4] - Maximum mid-loop catalog lookups.
 * @param {number} [options.maxInspects=6] - Maximum mid-loop document/help lookups.
 * @param {object} [options.gates] - Verification gates forwarded to `trial`.
 * @param {boolean} [options.visualReview] - When true (default when `gates.include_png` is true), hold passing shadow renders for model visual confirmation (`accept` vs `propose`) before committing.
 * @param {boolean} [options.dryRun=false] - If true, verify in shadow without committing.
 * @param {number} [options.catalogLimit=24] - Max entries returned per catalog search.
 * @param {object|null} [options.context=null] - Optional live human attention context (`mention`, `strokes`, `selected_node`, `probe`).
 * @param {Array<object>|null} [options.history=null] - Optional recent shared conversation history turns.
 * @param {Array<string>} [options.extraImages=[]] - Optional base64 PNGs (such as Atom Pen crops) attached to turn 1.
 * @param {(event: object) => void} [options.onEvent] - Optional progress hook.
 */
export async function evolve(
  client,
  {
    intent,
    provider,
    maxAttempts = 4,
    maxSearches = 4,
    maxInspects = 6,
    gates = {},
    visualReview = Boolean(gates.include_png),
    dryRun = false,
    catalogLimit = 24,
    context = null,
    history = null,
    extraImages = [],
    cachedCatalog = null,
    sessionCache = null,
    onEvent = () => {},
    signal = null,
  },
) {
  if (!intent || !String(intent).trim()) {
    throw new Error("evolve requires a non-empty `intent`");
  }
  if (!provider || typeof provider.complete !== "function") {
    throw new Error("evolve requires a `provider` with a `complete` method");
  }
  throwIfAborted(signal);

  const effectiveGates = visualReview ? { ...gates, include_png: true } : gates;
  const hasPriorContext = Boolean(sessionCache && provider.hasContext?.());
  if (sessionCache && !hasPriorContext) {
    sessionCache.docVersions.clear();
    sessionCache.catalogSent = false;
    sessionCache.seenMentionIds.clear();
  }

  // Stage 1: Observe the running world and pre-load small local `.ent`/`.esn`
  // documents in a single round-trip so the model does not waste an entire LLM
  // turn calling `inspect` before writing code.
  onEvent({ stage: "observe" });
  const [observation, docSnap] = await Promise.all([
    client.observe({
      measure: true,
      checkOutputs: true,
      includePng: Boolean(effectiveGates.include_png),
    }),
    client
      .document({ all: true })
      .catch(() => client.document()),
  ]);
  throwIfAborted(signal);

  const rootRel = docSnap?.root_relative || "scene.esn";
  const rootAbs = docSnap?.root || null;
  const normRootRel = rootRel.replace(/\\/g, "/");
  let document;
  const localDocuments = [];
  const knownVersions = new Map();
  const docFileSet = new Set(observation.local_files || []);
  if (Array.isArray(docSnap?.documents) && docSnap.documents.length > 0) {
    const rootDoc =
      docSnap.documents.find((d) => rootRel && d.path === rootRel) || docSnap.documents[0];
    const rootUnchanged =
      hasPriorContext &&
      Boolean(rootDoc.version) &&
      sessionCache.docVersions.get(normRootRel) === rootDoc.version;
    document = rootUnchanged
      ? { path: rootRel, version: rootDoc.version, unchanged: true }
      : { path: rootRel, version: rootDoc.version, text: rootDoc.text };
    if (rootDoc.version) {
      knownVersions.set(normRootRel, rootDoc.version);
    }
    const MAX_PRELOAD_FILES = 6;
    const MAX_PRELOAD_BYTES = 36_000;
    let totalBytes = 0;
    for (const d of docSnap.documents) {
      if (!d?.path || d.path === rootDoc.path) continue;
      const normP = d.path.replace(/\\/g, "/");
      docFileSet.add(normP);
      if (d.version) knownVersions.set(normP, d.version);
      const docUnchanged =
        hasPriorContext &&
        Boolean(d.version) &&
        sessionCache.docVersions.get(normP) === d.version;
      if (docUnchanged) {
        localDocuments.push({ path: normP, version: d.version, unchanged: true });
        continue;
      }
      const txt = typeof d.text === "string" ? d.text : "";
      if (
        localDocuments.length < MAX_PRELOAD_FILES &&
        txt.length > 0 &&
        totalBytes + txt.length <= MAX_PRELOAD_BYTES
      ) {
        localDocuments.push({ path: normP, version: d.version, text: txt });
        totalBytes += txt.length;
      }
    }
  } else {
    const rootUnchanged =
      hasPriorContext &&
      Boolean(docSnap?.version) &&
      sessionCache.docVersions.get(normRootRel) === docSnap.version;
    document = rootUnchanged
      ? { path: rootRel, version: docSnap?.version, unchanged: true }
      : { path: rootRel, version: docSnap?.version, text: docSnap?.text };
    if (docSnap?.version) {
      knownVersions.set(normRootRel, docSnap.version);
    }
  }
  const dataInputs = [];
  if (Array.isArray(docSnap?.editable_inputs) && docSnap.editable_inputs.length > 0) {
    const MAX_DATA_FILES = 8;
    const MAX_DATA_BYTES = 24_000;
    let totalDataBytes = 0;
    for (const d of docSnap.editable_inputs) {
      if (!d?.path) continue;
      const normP = d.path.replace(/\\/g, "/");
      docFileSet.add(normP);
      if (d.version) knownVersions.set(normP, d.version);
      const dataUnchanged =
        hasPriorContext &&
        Boolean(d.version) &&
        sessionCache.docVersions.get(normP) === d.version;
      if (dataUnchanged) {
        dataInputs.push({ path: normP, version: d.version, unchanged: true });
        continue;
      }
      const txt = typeof d.text === "string" ? d.text : "";
      if (
        dataInputs.length < MAX_DATA_FILES &&
        totalDataBytes + txt.length <= MAX_DATA_BYTES
      ) {
        dataInputs.push({ path: normP, version: d.version, text: txt });
        totalDataBytes += txt.length;
      }
    }
  }
  const fieldInputs = [];
  if (Array.isArray(docSnap?.field_inputs) && docSnap.field_inputs.length > 0) {
    for (const f of docSnap.field_inputs.slice(0, 16)) {
      if (!f?.path) continue;
      const normP = f.path.replace(/\\/g, "/");
      docFileSet.add(normP);
      fieldInputs.push({
        name: f.name,
        path: normP,
        loaded: Boolean(f.loaded),
        ...(f.shape ? { shape: f.shape } : {}),
        ...(f.extent ? { extent: f.extent } : {}),
        ...(f.count != null ? { count: f.count } : {}),
        ...(f.layout ? { layout: f.layout } : {}),
        ...(f.bytes != null ? { bytes: f.bytes } : {}),
        ...(f.nonfinite != null ? { nonfinite: f.nonfinite } : {}),
        ...(Array.isArray(f.summary) ? { summary: f.summary } : {}),
      });
    }
  }
  const docCtx = { rootAbs, rootRel, knownVersions };
  const localFiles = [...docFileSet].sort();
  const {
    status,
    graph,
    last_frame: lastFrame,
    outputs,
    images: initialImages,
  } = observation;
  onEvent({
    stage: "observed",
    docs: localDocuments.length + 1,
    data_inputs: dataInputs.length,
    field_inputs: fieldInputs.length,
    frame_ms: typeof lastFrame?.frame_ms === "number" ? lastFrame.frame_ms : null,
  });

  // Stage 2: Initial capability discovery via `catalog`.
  // Trim verbose catalog docs on Turn 1 and elide the static package index on
  // warm persistent turns unless the prompt introduces search keywords.
  const keywords = extractKeywords(intent);
  let catalogPayload;
  if (hasPriorContext && sessionCache.catalogSent && keywords.length === 0) {
    catalogPayload = {
      packages_unchanged: true,
      packages_count: sessionCache.catalogCount,
      hint: 'call action:"search" to query packages or entries',
    };
  } else {
    let initialCatalog;
    if (cachedCatalog && keywords.length === 0) {
      initialCatalog = cachedCatalog;
    } else {
      onEvent({ stage: "catalog", keywords });
      initialCatalog = await client.catalog({
        ...(keywords.length ? { query: keywords[0] } : {}),
        limit: keywords.length ? Math.min(catalogLimit, 8) : catalogLimit,
      });
      throwIfAborted(signal);
    }
    if (sessionCache && Array.isArray(initialCatalog?.packages)) {
      sessionCache.catalogCount = initialCatalog.packages.length;
    }
    if (hasPriorContext && sessionCache.catalogSent) {
      catalogPayload = {
        packages_unchanged: true,
        packages_count: sessionCache.catalogCount,
        entries: summarizeCatalog(initialCatalog, {
          compact: true,
          includeEntries: true,
          maxEntries: 8,
        }).entries,
      };
    } else {
      catalogPayload = summarizeCatalog(initialCatalog, {
        compact: true,
        includeEntries: keywords.length > 0,
        maxEntries: 8,
      });
    }
  }

  const trimmedHistory = Array.isArray(history)
    ? history
        .filter((h) => !hasPriorContext || h?.id == null || !sessionCache.seenMentionIds.has(h.id))
        .map((h) => ({
          ...h,
          text:
            typeof h?.text === "string" && h.text.length > 500
              ? `${h.text.slice(0, 480)}...`
              : h?.text,
        }))
    : [];

  const worldContext = {
    intent,
    visual_review: visualReview,
    supports_vision: Boolean(provider.supportsVision),
    ...(context ? { human_attention: context } : {}),
    ...(trimmedHistory.length ? { conversation_history: trimmedHistory } : {}),
    status: {
      backend: status.backend,
      scene: status.scene,
      loaded: status.loaded,
      refused: status.refused,
      failing: status.failing,
      revision: status.revision,
      frame: status.frame,
      grants: status.grants,
      memory: {
        used: status.memory?.used,
        budget: status.memory?.budget,
        cold: status.memory?.cold,
      },
    },
    local_files: localFiles,
    ...(localDocuments.length ? { local_documents: localDocuments } : {}),
    ...(dataInputs.length ? { data_inputs: dataInputs } : {}),
    ...(fieldInputs.length ? { field_inputs: fieldInputs } : {}),
    document,
    graph: graph
      ? {
          params: graph.params,
          nodes: graph.nodes.map((n) => ({
            id: n.id,
            kernel: n.kernel,
            backend: n.backend,
            domain: n.domain,
          })),
          outputs: graph.outputs,
        }
      : null,
    last_frame: lastFrame
      ? {
          frame_ms: lastFrame.frame_ms,
          device_ms: lastFrame.device_ms,
          uploaded_bytes: lastFrame.uploaded_bytes,
          downloaded_bytes: lastFrame.downloaded_bytes,
          fused_groups: lastFrame.fused_groups,
          refused: lastFrame.refused,
          nodes: (lastFrame.nodes || []).slice(0, 8),
        }
      : null,
    outputs: outputs.map((o) => ({ name: o.name, nonfinite: o.nonfinite })),
    catalog: catalogPayload,
    gates: {
      steps: effectiveGates.steps ?? 2,
      forbid_nonfinite: effectiveGates.forbid_nonfinite ?? true,
      max_frame_ms: effectiveGates.max_frame_ms ?? null,
      forbid_download: effectiveGates.forbid_download ?? false,
      include_png: Boolean(effectiveGates.include_png),
    },
  };

  const commitSessionCache = (promotedDocs = null) => {
    if (!sessionCache || !provider.hasContext?.()) return;
    sessionCache.catalogSent = true;
    for (const [p, ver] of knownVersions.entries()) {
      if (ver) sessionCache.docVersions.set(p, ver);
    }
    if (Array.isArray(promotedDocs)) {
      for (const d of promotedDocs) {
        const p = normalizeRelPath(d?.path, rootAbs, rootRel);
        if (p && d?.version) {
          sessionCache.docVersions.set(p, d.version);
        }
      }
    }
    if (Array.isArray(history)) {
      for (const h of history) {
        if (h?.id != null) sessionCache.seenMentionIds.add(h.id);
      }
    }
    if (context?.mention?.id != null) {
      sessionCache.seenMentionIds.add(context.mention.id);
    }
  };

  const combinedImages = [
    ...(Array.isArray(initialImages) ? initialImages : []),
    ...(Array.isArray(extraImages) ? extraImages.filter(Boolean) : []),
  ];
  const messages = [
    {
      role: "user",
      content: JSON.stringify(worldContext, null, 2),
      ...(combinedImages.length ? { images: combinedImages } : {}),
    },
  ];

  const audit = [];
  let trialCount = 0;
  let searchCount = 0;
  let inspectCount = 0;
  let parseRetries = 0;
  let pendingVerified = null;

  // Stage 3-6: Plan -> Search/Inspect -> Shadow Trial -> Visual Review -> Atomic Promote.
  while (trialCount < maxAttempts || pendingVerified !== null) {
    throwIfAborted(signal);
    onEvent({
      stage: pendingVerified ? "visual_decision" : "plan",
      attempt: pendingVerified ? trialCount : trialCount + 1,
      maxAttempts,
    });
    let action;
    try {
      action = await provider.complete({
        system: SYSTEM_PROMPT,
        messages,
        onProgress: (prog) => {
          if (!signal?.aborted) onEvent({ stage: "stream", ...prog });
        },
        signal,
      });
    } catch (err) {
      if (isAbortError(err, signal)) throw err;
      if (
        (err?.code === "JSON_PARSE_ERROR" || err instanceof SyntaxError) &&
        parseRetries < 1
      ) {
        parseRetries += 1;
        audit.push({ kind: "parse_error", error: err.message });
        onEvent({ stage: "parse_retry", error: err.message });
        messages.push({
          role: "user",
          content: JSON.stringify({
            parse_error: err.message,
            instruction:
              "Your previous reply could not be parsed as strict JSON. Re-emit ONLY one valid JSON action object (escape newlines inside string literals as \\n).",
          }),
        });
        continue;
      }
      throw err;
    }
    throwIfAborted(signal);
    messages.push({ role: "assistant", content: JSON.stringify(action) });

    if (action?.action === "search") {
      if (searchCount >= maxSearches) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            notice: "Search budget exhausted; now emit a `propose` or `accept` action.",
          }),
        });
        continue;
      }
      searchCount += 1;
      const queryReq = { limit: catalogLimit };
      for (const key of ["query", "package", "kind", "mode", "input", "output", "requires"]) {
        if (action[key] != null) queryReq[key] = action[key];
      }
      onEvent({ stage: "search", index: searchCount, query: queryReq });
      const found = await client.catalog(queryReq);
      audit.push({ kind: "search", query: queryReq, total: found.total });
      messages.push({
        role: "user",
        content: JSON.stringify({
          catalog_result: summarizeCatalog(found),
        }),
      });
      continue;
    }

    if (action?.action === "inspect") {
      if (inspectCount >= maxInspects) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            notice: "Inspect budget exhausted; now emit a `propose` or `accept` action.",
          }),
        });
        continue;
      }
      inspectCount += 1;
      const rawPaths = Array.isArray(action.paths)
        ? action.paths
        : action.path != null
          ? [action.path]
          : [];
      const rawHelps = Array.isArray(action.help)
        ? action.help
        : action.help != null
          ? [action.help]
          : [];
      onEvent({ stage: "inspect", index: inspectCount, paths: rawPaths, help: rawHelps });

      const documents = [];
      for (const p of rawPaths.slice(0, 6)) {
        try {
          const doc = await client.document({ path: String(p) });
          const normP = normalizeRelPath(doc.path || String(p), rootAbs, rootRel) || String(p);
          if (doc.version) knownVersions.set(normP, doc.version);
          documents.push({ path: normP, version: doc.version, text: doc.text });
        } catch (err) {
          documents.push({ path: String(p), error: err.payload?.message || err.message });
        }
      }

      const helpResults = [];
      for (const name of rawHelps.slice(0, 6)) {
        try {
          const h = await client.help({ name: String(name) });
          helpResults.push({ name: String(name), result: h });
        } catch (err) {
          helpResults.push({
            name: String(name),
            error: err.payload?.message || err.message,
            similar: err.payload?.similar || null,
          });
        }
      }

      audit.push({ kind: "inspect", paths: rawPaths, help: rawHelps });
      messages.push({
        role: "user",
        content: JSON.stringify({ inspect_result: { documents, help: helpResults } }, null, 2),
      });
      continue;
    }

    if (action?.action === "look") {
      if (inspectCount >= maxInspects) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            notice: "Inspect/look budget reached; emit `propose` or `reply` now.",
          }),
        });
        continue;
      }
      inspectCount += 1;
      const target = {};
      if (typeof action.node === "string" && action.node.trim()) {
        target.node = action.node.trim();
      } else if (typeof action.output === "string" && action.output.trim()) {
        target.output = action.output.trim();
      }
      onEvent({ stage: "look", index: inspectCount, target });
      const summary = await client
        .read({ ...target, format: "summary" })
        .catch((err) => ({ error: err.payload?.message || err.message }));
      const lookImages = [];
      let pngMeta = null;
      if (provider.supportsVision) {
        const pic = await client.read({ ...target, format: "png" }).catch(() => null);
        if (pic?.data && pic.format === "png") {
          lookImages.push(pic.data);
          pngMeta = { width: pic.width ?? null, height: pic.height ?? null, attached: true };
        }
      }
      audit.push({ kind: "look", target, attached_png: lookImages.length > 0 });
      messages.push({
        role: "user",
        content: JSON.stringify(
          {
            look_result: {
              target,
              summary,
              ...(pngMeta ? { png: pngMeta } : { png_attached: false }),
            },
          },
          null,
          2,
        ),
        ...(lookImages.length ? { images: lookImages } : {}),
      });
      continue;
    }

    if (action?.action === "reply") {
      const text = String(action.text || action.reply || action.summary || "").trim();
      commitSessionCache();
      onEvent({ stage: "reply", summary: text });
      audit.push({ kind: "reply", text });
      return {
        ok: true,
        promoted: false,
        dryRun,
        attempts: trialCount,
        summary: text || "Replied.",
        reply: text || "OK.",
        audit,
      };
    }

    if (action?.action === "param") {
      const params = action.params && typeof action.params === "object" ? action.params : null;
      if (!params || Object.keys(params).length === 0) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            notice: "`param` action needs a non-empty `params` object mapping declared param names to values.",
          }),
        });
        continue;
      }
      try {
        throwIfAborted(signal);
        await client.request("param", { values: params });
        throwIfAborted(signal);
        const replyText =
          String(action.reply || action.summary || "").trim() ||
          `Updated params: ${Object.entries(params)
            .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
            .join(", ")}`;
        commitSessionCache();
        onEvent({ stage: "param", summary: replyText, params });
        audit.push({ kind: "param", params });
        return {
          ok: true,
          promoted: true,
          dryRun,
          attempts: trialCount,
          summary: replyText,
          reply: replyText,
          audit,
        };
      } catch (err) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            param_error: err?.payload?.message || err?.message || String(err),
            instruction: "Check `graph.params` for declared names/types or emit `propose`/`reply`.",
          }),
        });
        continue;
      }
    }

    if (action?.action === "accept") {
      if (!pendingVerified) {
        messages.push({
          role: "user",
          content: JSON.stringify({
            error: "No verified shadow proposal is pending review; emit `propose` first.",
          }),
        });
        continue;
      }
      const { proposal, trial: shadowTrial } = pendingVerified;
      const finalSummary = action.summary || proposal.summary || "";
      pendingVerified = null;

      if (dryRun) {
        audit.push({ kind: "accept", dryRun: true, summary: finalSummary });
        onEvent({
          stage: "verified",
          attempt: trialCount,
          frame_ms: shadowTrial.frame_ms,
        });
        return {
          ok: true,
          promoted: false,
          dryRun: true,
          attempts: trialCount,
          summary: finalSummary,
          trial: shadowTrial,
          audit,
        };
      }

      throwIfAborted(signal);
      const commitReq = buildTrialRequest(proposal, { ...effectiveGates, include_png: false }, true, docCtx);
      const committed = await client.trial(commitReq);
      throwIfAborted(signal);
      audit.push({
        kind: "accept",
        summary: finalSummary,
        passed: committed.passed,
        committed: committed.committed,
        frame_ms: committed.frame_ms,
      });
      if (committed.passed && committed.committed) {
        if (proposal.reset) {
          await applyStateReset(client, proposal.reset);
        }
        commitSessionCache(committed.documents);
        onEvent({
          stage: "promoted",
          attempt: trialCount,
          frame_ms: committed.frame_ms,
          version: committed.version || null,
        });
        return {
          ok: true,
          promoted: true,
          dryRun: false,
          attempts: trialCount,
          summary: finalSummary,
          trial: committed,
          audit,
        };
      }
      // Rare race (e.g. disk changed during visual review): report back and retry if budget remains.
      messages.push({
        role: "user",
        content: JSON.stringify({
          commit_failed: true,
          fault: committed.fault || null,
          gates: committed.gates || [],
          instruction: "Live session changed during review; emit a refreshed `propose`.",
        }),
      });
      continue;
    }

    if (action?.action !== "propose") {
      if (pendingVerified && trialCount >= maxAttempts) {
        pendingVerified = null;
        break;
      }
      trialCount += 1;
      audit.push({ kind: "invalid_action", action });
      messages.push({
        role: "user",
        content: JSON.stringify({
          error: `Unsupported action "${action?.action}". Reply with \`search\`, \`inspect\`, \`propose\`, or \`accept\`.`,
        }),
      });
      continue;
    }

    if (trialCount >= maxAttempts) {
      // Model declined visual acceptance and had no remaining trial budget.
      pendingVerified = null;
      break;
    }

    pendingVerified = null;
    trialCount += 1;
    onEvent({
      stage: "trial",
      attempt: trialCount,
      maxAttempts,
      summary: action.summary || "",
    });

    throwIfAborted(signal);
    const wantVisualCheck =
      visualReview || (Boolean(action.look_after) && Boolean(provider.supportsVision));
    const shouldCommitNow = !dryRun && !wantVisualCheck;
    const stepGates = wantVisualCheck ? { ...effectiveGates, include_png: true } : effectiveGates;
    const trialReq = buildTrialRequest(action, stepGates, shouldCommitNow, docCtx);
    let result;
    try {
      result = await client.trial(trialReq);
      throwIfAborted(signal);
    } catch (err) {
      if (isAbortError(err, signal)) throw err;
      const feedback = {
        trial_error: err.payload || { message: err.message },
        instruction: "Fix the request structure or expect version and propose again.",
      };
      audit.push({ kind: "trial_error", attempt: trialCount, error: feedback.trial_error });
      onEvent({ stage: "trial_error", attempt: trialCount, error: feedback.trial_error });
      messages.push({ role: "user", content: JSON.stringify(feedback) });
      continue;
    }

    audit.push({
      kind: "trial",
      attempt: trialCount,
      summary: action.summary || "",
      passed: result.passed,
      committed: result.committed,
      gates: result.gates,
      frame_ms: result.frame_ms,
      downloaded_bytes: result.downloaded_bytes,
      fault: result.fault || null,
    });

    if (result.passed) {
      if (wantVisualCheck) {
        const shadowImages = [];
        for (const out of result.outputs || []) {
          if (out.png) shadowImages.push(out.png);
        }
        pendingVerified = { proposal: action, trial: result };
        onEvent({
          stage: "visual_review",
          attempt: trialCount,
          frame_ms: result.frame_ms,
          images: shadowImages.length,
        });
        const reviewPayload = {
          visual_review_needed: true,
          attempt: trialCount,
          remaining_attempts: maxAttempts - trialCount,
          frame_ms: result.frame_ms,
          downloaded_bytes: result.downloaded_bytes,
          outputs: (result.outputs || []).map((o) => ({
            name: o.name,
            nonfinite: o.nonfinite,
            diff: o.diff,
          })),
          instruction:
            "All mechanical gates passed in shadow (live world and disk are NOT yet modified). Inspect the attached rendered shadow image(s): reply {\"action\":\"accept\",\"summary\":\"...\"} to promote atomically, OR reply {\"action\":\"propose\",...} to fix any visual defect.",
        };
        messages.push({
          role: "user",
          content: JSON.stringify(reviewPayload, null, 2),
          ...(shadowImages.length ? { images: shadowImages } : {}),
        });
        continue;
      }

      if (result.committed && action.reset) {
        await applyStateReset(client, action.reset);
      }
      commitSessionCache(result.committed ? result.documents : null);
      onEvent({
        stage: result.committed ? "promoted" : "verified",
        attempt: trialCount,
        frame_ms: result.frame_ms,
        version: result.version || null,
      });
      return {
        ok: true,
        promoted: Boolean(result.committed),
        dryRun,
        attempts: trialCount,
        summary: action.summary || "",
        trial: result,
        audit,
      };
    }

    // Shadow gate failed: feed exact compile/runtime/finite/budget diagnostics + auto-trace back!
    const failedGates = (result.gates || []).filter((g) => !g.passed);
    onEvent({
      stage: "gate_failed",
      attempt: trialCount,
      failedGates: failedGates.map((g) => g.name),
      fault: result.fault || null,
    });

    const images = [];
    if (effectiveGates.include_png) {
      for (const out of result.outputs || []) {
        if (out.png) images.push(out.png);
      }
    }

    const faultExcerpt = extractFaultExcerpt(action, result.fault, docCtx);
    const repairFeedback = {
      trial_rejected: true,
      attempt: trialCount,
      remaining_attempts: maxAttempts - trialCount,
      failed_gates: failedGates,
      fault: result.fault || null,
      ...(faultExcerpt ? { fault_excerpt: faultExcerpt } : {}),
      trace: result.trace || null,
      frame_ms: result.frame_ms,
      downloaded_bytes: result.downloaded_bytes,
      timings: result.timings || [],
      outputs: (result.outputs || []).map((o) => ({
        name: o.name,
        nonfinite: o.nonfinite,
        nan: o.nan,
        inf: o.inf,
        diff: o.diff,
      })),
      instruction:
        "Inspect `failed_gates`, `fault` (line/column/fix), and `trace` (element bindings & calls), then emit a repaired `propose` action (or `inspect` local files / `help`). Disk and the live scene were NOT modified.",
    };
    messages.push({
      role: "user",
      content: JSON.stringify(repairFeedback, null, 2),
      ...(images.length ? { images } : {}),
    });
  }

  onEvent({ stage: "exhausted", attempts: trialCount });
  return {
    ok: false,
    promoted: false,
    dryRun,
    attempts: trialCount,
    audit,
  };
}

function matchesAgentTarget(mention, agentName) {
  if (!mention || mention.role !== "human" || mention.status !== "pending") {
    return false;
  }
  const target = String(mention.target || "agent").trim().toLowerCase();
  return target === "agent" || target === "all" || target === String(agentName).trim().toLowerCase();
}

/**
 * Resident `@agent` watch loop over the Entelechy Creation Protocol.
 *
 * Stays connected to a live `entelechy-player --serve` window, heartbeating
 * agent presence via `attention({ agent, since, watch_ms })`, maintaining both
 * in-process multi-turn memory and hydrating from world-level `attention.mentions`,
 * enriching each prompt with attached Atom Pen strokes / PNG crop and Graph
 * node selection, running `evolve()` through shadow verification gates, and
 * posting structured replies back into Player `SESSION`.
 */
export async function watchMentions(
  client,
  {
    provider,
    agentName = "agent",
    maxAttempts = 4,
    gates = {},
    visualReview = Boolean(gates.include_png),
    dryRun = false,
    watchMs = 25_000,
    maxTurns = Infinity,
    onEvent = () => {},
    signal = null,
  },
) {
  const normName = String(agentName || "agent").trim().toLowerCase() || "agent";
  const memory = [];
  const handled = new Set();
  let since = 0;
  let turns = 0;
  let cachedCatalog = null;
  const sessionCache = {
    docVersions: new Map(),
    catalogSent: false,
    catalogCount: 0,
    seenMentionIds: new Set(),
  };
  let warmed = false;

  while (turns < maxTurns && !signal?.aborted) {
    let att;
    try {
      att = await client.attention({
        agent: normName,
        since,
        watch_ms: warmed ? Math.max(0, Math.min(30_000, Math.floor(watchMs))) : 0,
      });
    } catch (err) {
      if (signal?.aborted) break;
      throw err;
    }
    if (!warmed) {
      warmed = true;
      provider.warmup?.();
      client
        .catalog({ limit: 24 })
        .then((cat) => {
          cachedCatalog = cat;
        })
        .catch(() => {});
    }
    if (typeof att?.seq === "number" && att.seq > since) {
      since = att.seq;
    }

    const pending = Array.isArray(att?.pending_mentions) ? att.pending_mentions : [];
    const nextMention = pending.find(
      (m) => !handled.has(m.id) && matchesAgentTarget(m, normName),
    );
    if (!nextMention) {
      continue;
    }

    handled.add(nextMention.id);
    turns += 1;
    onEvent({ stage: "mention_claimed", id: nextMention.id, text: nextMention.text });

    // Acknowledge immediately so Player SESSION shows the live thinking banner.
    const isCjk = /[\u3400-\u9FFF]/.test(nextMention.text || "");
    const turnAbort = new AbortController();
    const onOuterAbort = () => turnAbort.abort();
    if (signal) {
      if (signal.aborted) {
        turnAbort.abort();
      } else {
        signal.addEventListener("abort", onOuterAbort, { once: true });
      }
    }
    let finished = false;
    let lastProgText = "";
    let lastProgAt = 0;
    const checkCancelledPayload = (res) => {
      if (!res) return false;
      if (res.cancelled === true) return true;
      const cur = Array.isArray(res.mentions)
        ? res.mentions.find((m) => m.id === nextMention.id)
        : null;
      return Boolean(cur && cur.status === "cancelled");
    };
    const pushProgress = (text, force = false) => {
      if (finished || turnAbort.signal.aborted || !text) return;
      const clean = String(text).trim();
      if (!clean || clean === lastProgText) return;
      const nowMs = Date.now();
      if (!force && nowMs - lastProgAt < 220) return;
      lastProgText = clean;
      lastProgAt = nowMs;
      client
        .attention({
          agent: normName,
          intent_id: nextMention.id,
          intent_status: "working",
          progress: clean,
        })
        .then((res) => {
          if (checkCancelledPayload(res)) {
            turnAbort.abort();
          }
        })
        .catch(() => {});
    };

    const milestones = [];
    const addMilestone = (line) => {
      if (!line || milestones[milestones.length - 1] === line) return;
      milestones.push(line);
      while (milestones.length > 6) milestones.shift();
    };
    const renderWorkbench = (currentLine, extraLines = []) => {
      const out = [...milestones];
      if (currentLine) out.push(currentLine);
      for (const l of extraLines) {
        if (l) out.push(l);
      }
      return out.join("\n");
    };

    const formatStageProgress = (ev) => {
      switch (ev.stage) {
        case "observe":
          return renderWorkbench("thinking: observing scene & graph...");
        case "observed": {
          const ms = typeof ev.frame_ms === "number" ? ` · ${ev.frame_ms.toFixed(2)}ms` : "";
          const dataPart = ev.data_inputs > 0 ? `, ${ev.data_inputs} data` : "";
          const fieldPart = ev.field_inputs > 0 ? `, ${ev.field_inputs} field` : "";
          addMilestone(`ok: observed ${ev.docs ?? 1} doc(s)${dataPart}${fieldPart}${ms}`);
          return renderWorkbench("thinking: planning...");
        }
        case "catalog":
          return renderWorkbench("thinking: searching capability catalog...");
        case "plan":
          return renderWorkbench(
            `thinking: designing (${ev.attempt ?? 1}/${ev.maxAttempts ?? maxAttempts})...`,
          );
        case "search":
          addMilestone(`ok: catalog ${ev.query?.query || ev.query?.package || "..."}`);
          return renderWorkbench("thinking: reviewing catalog...");
        case "inspect": {
          const items = [...(ev.paths || []), ...(ev.help || [])].slice(0, 3).join(", ");
          addMilestone(`ok: inspect ${items || "..."}`);
          return renderWorkbench("thinking: reading docs...");
        }
        case "look":
          addMilestone(`ok: look ${ev.target?.node || ev.target?.output || "frame"}`);
          return renderWorkbench("thinking: inspecting frame...");
        case "stream":
          if (ev.kind === "vision") {
            return renderWorkbench("thinking: inspecting screenshot...");
          }
          if (ev.kind === "thinking") {
            return renderWorkbench("thinking: reasoning...");
          }
          if (ev.action === "reply" && ev.replyText) {
            return `working: replying\n${ev.replyText}`;
          }
          if (ev.action === "propose") {
            const target = ev.targetPath ? ` ${ev.targetPath}` : "";
            const extra = [];
            if (ev.summary) extra.push(ev.summary);
            if (Array.isArray(ev.codeTail)) extra.push(...ev.codeTail);
            return renderWorkbench(`working: writing${target} (${ev.sizeTag})`, extra);
          }
          if (ev.action === "param") {
            const extra = ev.replyText ? [ev.replyText] : [];
            return renderWorkbench("working: tuning live params...", extra);
          }
          if (ev.action === "inspect" || ev.action === "search") {
            return renderWorkbench("thinking: preparing lookup...");
          }
          return renderWorkbench(`working: streaming (${ev.sizeTag || "..."})`);
        case "trial":
          return renderWorkbench(
            `working: shadow trial (${ev.attempt ?? 1}/${maxAttempts})`,
            ev.summary ? [ev.summary] : [],
          );
        case "parse_retry":
          addMilestone("err: invalid json output, retrying");
          return renderWorkbench("thinking: retrying...");
        case "trial_error": {
          const msg = ev.error?.message ? `: ${String(ev.error.message).slice(0, 72)}` : "";
          addMilestone(`err: trial #${ev.attempt ?? 1} [request]${msg}`);
          return renderWorkbench("working: auto-repairing...");
        }
        case "gate_failed": {
          const loc = ev.fault?.line ? ` L${ev.fault.line}` : "";
          const msg = ev.fault?.message ? `: ${String(ev.fault.message).slice(0, 72)}` : "";
          addMilestone(`err: trial #${ev.attempt ?? 1} [${(ev.failedGates || []).join(",")}]${loc}${msg}`);
          return renderWorkbench("working: auto-repairing...");
        }
        case "visual_review":
          addMilestone(`ok: shadow verified (${ev.frame_ms?.toFixed(2) ?? "?"}ms)`);
          return renderWorkbench("thinking: reviewing render...");
        case "param":
          addMilestone("ok: live params applied");
          return renderWorkbench("working: finalizing...");
        case "promoted":
          addMilestone(`ok: promoted live (${ev.frame_ms?.toFixed(2) ?? "?"}ms)`);
          return renderWorkbench("working: finalizing...");
        default:
          return null;
      }
    };

    const initialProg = "thinking: observing scene...";
    lastProgText = initialProg;
    lastProgAt = Date.now();
    const claimAck = await client
      .attention({
        agent: normName,
        intent_id: nextMention.id,
        intent_status: "working",
        progress: initialProg,
      })
      .catch(() => null);
    let watchSeq = typeof claimAck?.seq === "number" ? claimAck.seq : since;
    if (typeof claimAck?.seq === "number" && claimAck.seq > since) {
      since = claimAck.seq;
    }
    if (checkCancelledPayload(claimAck) || turnAbort.signal.aborted) {
      finished = true;
      if (signal) signal.removeEventListener("abort", onOuterAbort);
      onEvent({ stage: "mention_cancelled", id: nextMention.id });
      continue;
    }

    // Background cancellation watcher multiplexed over the same Creation Protocol
    // connection: wakes in <16ms when the human clicks [stop], hits Ctrl+C/Esc,
    // runs :stop, or submits a superseding @agent prompt.
    const cancelWatchMs = Math.max(50, Math.min(5_000, Math.floor(watchMs)));
    (async () => {
      while (!finished && !turnAbort.signal.aborted && !signal?.aborted) {
        let w;
        try {
          w = await client.attention({
            agent: normName,
            since: watchSeq,
            watch_ms: cancelWatchMs,
          });
        } catch {
          break;
        }
        if (finished || turnAbort.signal.aborted) break;
        if (typeof w?.seq === "number" && w.seq > watchSeq) {
          watchSeq = w.seq;
        }
        if (checkCancelledPayload(w)) {
          turnAbort.abort();
          break;
        }
        if (!w?.watched) {
          await new Promise((r) => setTimeout(r, 25));
        }
      }
    })();

    // Capture magnified Atom Pen crop + probe if strokes are attached.
    const extraImages = [];
    let probe = null;
    const strokeIds = Array.isArray(nextMention.stroke_ids) ? nextMention.stroke_ids : [];
    if (strokeIds.length > 0 && !turnAbort.signal.aborted) {
      try {
        const focus = await client.attention({
          agent: normName,
          stroke_id: strokeIds[0],
          probe: true,
          crop: 256,
        });
        if (focus?.probe) probe = focus.probe;
        if (focus?.crop?.data) extraImages.push(focus.crop.data);
      } catch {
        // Headless or cleared stroke: proceed gracefully with geometry metadata.
      }
    }

    const allStrokes = Array.isArray(att?.strokes) ? att.strokes : [];
    const attachedStrokes = strokeIds.length
      ? allStrokes.filter((s) => strokeIds.includes(s.id))
      : [];

    // Hydrate world-level shared memory (allows seamless switching between AI partners).
    const worldMentions = Array.isArray(att?.mentions)
      ? att.mentions
          .filter((m) => m.id !== nextMention.id)
          .slice(-16)
          .map((m) => ({
            id: m.id,
            role: m.role,
            sender: m.sender,
            target: m.target,
            text: m.text,
            status: m.status,
            reply_to: m.reply_to ?? null,
          }))
      : [];
    const history = worldMentions.length ? worldMentions : memory.slice(-16);

    const humanContext = {
      mention: {
        id: nextMention.id,
        target: nextMention.target,
        text: nextMention.text,
        stroke_ids: strokeIds,
        selected_node: nextMention.selected_node ?? att?.selected_node ?? null,
        preview: nextMention.preview ?? att?.preview ?? null,
        universe: nextMention.universe ?? att?.universe ?? null,
      },
      strokes: attachedStrokes,
      ...(probe ? { probe } : {}),
    };

    let status = "done";
    let reply = "";
    let wasCancelled = false;
    try {
      const res = await evolve(client, {
        intent: nextMention.text,
        provider,
        maxAttempts,
        visualReview,
        dryRun,
        gates,
        context: humanContext,
        history,
        extraImages,
        cachedCatalog,
        sessionCache,
        signal: turnAbort.signal,
        onEvent: (ev) => {
          const msg = formatStageProgress(ev);
          if (msg) {
            pushProgress(msg, ev.stage !== "stream");
          }
          if (ev.stage !== "stream") {
            onEvent(ev);
          }
        },
      });
      if (turnAbort.signal.aborted) {
        wasCancelled = true;
      } else if (res.ok) {
        if (typeof res.reply === "string" && res.reply.trim()) {
          const baseReply = res.reply.trim();
          const paramEntry = (res.audit || []).find((a) => a.kind === "param" && a.params);
          if (paramEntry) {
            const pairs = Object.entries(paramEntry.params)
              .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
              .join(", ");
            const tag = isCjk ? `[实时调参 ${pairs}]` : `[params ${pairs}]`;
            reply = `${baseReply}\n${tag}`;
          } else {
            reply = baseReply;
          }
        } else {
          const shortDoc = (p) => {
            const parts = String(p || "").replace(/\\/g, "/").split("/").filter(Boolean);
            const file = parts[parts.length - 1] || "";
            const parent = parts[parts.length - 2] || "";
            if (!parent || file === "scene.esn") return file;
            return `${parent}/${file}`;
          };
          const docs = Array.isArray(res.trial?.documents)
            ? res.trial.documents.map((d) => shortDoc(d.path)).filter(Boolean)
            : [];
          const ms =
            typeof res.trial?.frame_ms === "number"
              ? `${res.trial.frame_ms.toFixed(2)}ms`
              : null;
          const summary = res.summary || (res.promoted ? "Updated live scene." : "Verified in shadow.");
          const hasField = docs.some((d) => /\.field$/i.test(d));
          const isDataOnly =
            docs.length > 0 && docs.every((d) => !/\.(ent|esn|replay)$/i.test(d));
          const receiptParts = [];
          if (res.promoted) {
            receiptParts.push(
              hasField && !isDataOnly
                ? isCjk
                  ? "Typed Field 烘焙"
                  : "field baked"
                : hasField && isDataOnly
                  ? isCjk
                    ? "Typed Field 热重载"
                    : "field hot-reloaded"
                  : isDataOnly
                    ? isCjk
                      ? "数据热重载"
                      : "data hot-reloaded"
                    : isCjk
                      ? "热替换"
                      : "hot-swapped",
            );
          }
          if (docs.length) receiptParts.push(docs.join(", "));
          if (ms) receiptParts.push(ms);
          reply = receiptParts.length
            ? `${summary}\n[${receiptParts.join(" · ")}]`
            : summary;
        }
        status = "done";
      } else {
        reply = `Could not satisfy verification gates after ${res.attempts} attempt(s); live world untouched.`;
        status = "failed";
      }
    } catch (err) {
      if (isAbortError(err, turnAbort.signal)) {
        wasCancelled = true;
      } else {
        status = "failed";
        reply = `Error: ${err?.message || String(err)}`;
      }
    } finally {
      finished = true;
      if (signal) signal.removeEventListener("abort", onOuterAbort);
    }

    if (wasCancelled) {
      onEvent({ stage: "mention_cancelled", id: nextMention.id });
      continue;
    }

    memory.push(
      { role: "human", sender: "human", text: nextMention.text },
      { role: "agent", sender: normName, text: reply, reply_to: nextMention.id },
    );
    while (memory.length > 24) memory.shift();

    const ack = await client.attention({
      agent: normName,
      intent_id: nextMention.id,
      intent_status: status,
      reply,
      clear_strokes: Boolean(status === "done" && strokeIds.length > 0),
    });
    const hasUnhandledPending =
      Array.isArray(ack?.pending_mentions) &&
      ack.pending_mentions.some(
        (m) => !handled.has(m.id) && matchesAgentTarget(m, normName),
      );
    if (!hasUnhandledPending && typeof ack?.seq === "number" && ack.seq > since) {
      since = ack.seq;
    }
    onEvent({ stage: "mention_replied", id: nextMention.id, status, reply });
  }
  return { turns, memory };
}
