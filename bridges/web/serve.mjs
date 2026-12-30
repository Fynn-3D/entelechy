// Serves the repository's files, read only, to a page on this machine:
// what Entelechy in the page needs, since a page that loads modules (the glue
// `wasm-bindgen` writes) is served rather than opened from a file.
// `/list?roots=a,b` answers every file under those directories, which a
// test hands in, and `/stamps?roots=a,b` when each was last changed,
// which a page watches; nothing but GET is answered, and nothing outside
// the repository.
//
// With `--mcp [port]` (default 7788), also opens a zero-dependency TCP
// Creation Protocol door (`127.0.0.1:<port>`) relayed over WebSocket `/ws` to
// the live `play.html` browser tab, so native `entelechy mcp --attach 127.0.0.1:<port>`
// drives the browser Player identically to Native Rust `entelechy-player --serve`.
//
//   node bridges/web/serve.mjs [port] [--capsules <dir>] [--mcp [tcpPort]]
//                              [--shell <dir|scene.esn>] [--world <dir|scene.esn>]
//                              [--packages <dir>]

import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { createServer as createTcpServer } from "node:net";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const types = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".entc": "application/octet-stream",
  ".bundle": "application/octet-stream",
};

function wsEncodeFrame(opcode, payload) {
  const len = payload.length;
  let header;
  if (len < 126) {
    header = Buffer.allocUnsafe(2);
    header[0] = 0x80 | opcode;
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.allocUnsafe(4);
    header[0] = 0x80 | opcode;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.allocUnsafe(10);
    header[0] = 0x80 | opcode;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  return Buffer.concat([header, payload]);
}

function wsSendText(socket, text) {
  if (!socket.destroyed && socket.writable) {
    socket.write(wsEncodeFrame(0x1, Buffer.from(text, "utf8")));
  }
}

function attachWsReader(socket, head, onMessage, onClose) {
  let buf = head && head.length ? Buffer.from(head) : Buffer.alloc(0);
  let fragChunks = [];
  let fragOpcode = 0;

  const pump = () => {
    while (buf.length >= 2) {
      const b0 = buf[0];
      const b1 = buf[1];
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let len = b1 & 0x7f;
      let offset = 2;
      if (len === 126) {
        if (buf.length < 4) return;
        len = buf.readUInt16BE(2);
        offset = 4;
      } else if (len === 127) {
        if (buf.length < 10) return;
        const big = buf.readBigUInt64BE(2);
        if (big > 64n * 1024n * 1024n) {
          socket.destroy();
          return;
        }
        len = Number(big);
        offset = 10;
      }
      const need = offset + (masked ? 4 : 0) + len;
      if (buf.length < need) return;
      let payload;
      if (masked) {
        const mask = buf.subarray(offset, offset + 4);
        payload = Buffer.from(buf.subarray(offset + 4, need));
        for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      } else {
        payload = Buffer.from(buf.subarray(offset, need));
      }
      buf = buf.subarray(need);

      if (opcode === 0x8) {
        if (!socket.destroyed && socket.writable) socket.write(wsEncodeFrame(0x8, Buffer.alloc(0)));
        socket.end();
        return;
      }
      if (opcode === 0x9) {
        if (!socket.destroyed && socket.writable) socket.write(wsEncodeFrame(0xa, payload));
        continue;
      }
      if (opcode === 0xa) continue;
      if (opcode === 0x1 || opcode === 0x2) {
        fragOpcode = opcode;
        fragChunks = [payload];
      } else if (opcode === 0x0) {
        fragChunks.push(payload);
      }
      if (fin && (fragOpcode === 0x1 || fragOpcode === 0x2)) {
        const full = fragChunks.length === 1 ? fragChunks[0] : Buffer.concat(fragChunks);
        fragChunks = [];
        fragOpcode = 0;
        if (full.length) onMessage(full.toString("utf8"));
      }
    }
  };

  socket.on("data", (chunk) => {
    buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
    pump();
  });
  socket.on("close", onClose);
  socket.on("error", () => {});
  if (buf.length) pump();
}

/// Resolves a `--shell` or `--world` argument (either a directory containing
/// `scene.esn` or an explicit `.esn` file) into `{ dir, entry }`.
function resolveProjectEntry(rawPath) {
  if (!rawPath) return null;
  const full = resolve(rawPath);
  if (!existsSync(full)) return null;
  if (statSync(full).isDirectory()) {
    return { dir: full, entry: "scene.esn" };
  }
  return { dir: dirname(full), entry: basename(full) };
}

/// Lists all non-hidden files under `dir`, returning paths prefixed with `prefix`.
function listMounted(dir, prefix) {
  const walk = (cur) =>
    readdirSync(cur).flatMap((name) => {
      if (name.startsWith(".")) return [];
      const full = join(cur, name);
      if (statSync(full).isDirectory()) return walk(full);
      const rel = relative(dir, full).split(sep).join("/");
      return [`${prefix}/${rel}`];
    });
  return walk(dir);
}

/// Resolves a URL subpath under `prefix/` safely inside `baseDir` (read-only).
function resolveMountedFile(baseDir, prefix, pathname) {
  const head = `/${prefix}/`;
  if (!pathname.startsWith(head)) return null;
  const rel = decodeURIComponent(pathname.slice(head.length));
  if (!rel || rel.includes("\0")) return null;
  const target = resolve(baseDir, rel);
  if (!target.startsWith(baseDir + sep) || !existsSync(target) || statSync(target).isDirectory()) {
    return null;
  }
  return target;
}

/// Starts serving on `port` (0 for any free one) and resolves with the server.
/// Pass `mcpPort` (number, e.g. `7788` or `0` for an ephemeral port) to also
/// expose a TCP Creation Protocol door relayed to `/ws` on the live browser tab.
export function serve(port = 0, options = {}) {
  const capsuleDir = options.capsuleDir ? resolve(options.capsuleDir) : null;
  const shellMount = resolveProjectEntry(options.shellPath);
  const worldMount = resolveProjectEntry(options.worldPath);
  const extraPackageDirs = (options.packageDirs || [])
    .flatMap((entry) => String(entry).split(/[;,]/))
    .map((entry) => entry.trim())
    .filter(Boolean)
    .map((dir) => resolve(dir))
    .filter((dir) => existsSync(dir) && statSync(dir).isDirectory());
  const wantMcp = typeof options.mcpPort === "number" && Number.isFinite(options.mcpPort);
  const list = (dir) =>
    readdirSync(dir).flatMap((name) => {
      if (name.startsWith(".")) return [];
      const path = join(dir, name);
      return statSync(path).isDirectory() ? list(path) : [relative(root, path).split(sep).join("/")];
    });
  const listExtraPackages = () => {
    const seen = new Set();
    const out = [];
    for (const dir of extraPackageDirs) {
      for (const name of readdirSync(dir)) {
        if (name.startsWith(".") || !name.endsWith(".entpkg")) continue;
        const pkgDir = join(dir, name);
        if (!statSync(pkgDir).isDirectory()) continue;
        for (const rel of listMounted(pkgDir, `packages/${name}`)) {
          if (!seen.has(rel)) {
            seen.add(rel);
            out.push(rel);
          }
        }
      }
    }
    return out;
  };
  const findExtraPackageFile = (pathname) => {
    if (!pathname.startsWith("/packages/")) return null;
    const rel = decodeURIComponent(pathname.slice("/packages/".length));
    const slash = rel.indexOf("/");
    if (slash <= 0) return null;
    const pkgName = rel.slice(0, slash);
    if (!pkgName.endsWith(".entpkg")) return null;
    const rest = rel.slice(slash + 1);
    for (const dir of extraPackageDirs) {
      const pkgDir = resolve(dir, pkgName);
      if (!pkgDir.startsWith(dir + sep) || !existsSync(pkgDir) || !statSync(pkgDir).isDirectory()) {
        continue;
      }
      const target = resolve(pkgDir, rest);
      if (target.startsWith(pkgDir + sep) && existsSync(target) && !statSync(target).isDirectory()) {
        return target;
      }
    }
    return null;
  };
  const serveFile = (response, fullPath) => {
    const type = types[fullPath.slice(fullPath.lastIndexOf("."))] || "application/octet-stream";
    response.writeHead(200, { "content-type": type, "cache-control": "no-store" });
    response.end(readFileSync(fullPath));
  };
  const server = createServer((request, response) => {
    const url = new URL(request.url, "http://localhost");
    if (request.method !== "GET") return response.writeHead(405).end();
    if (url.pathname === "/" || url.pathname === "/index.html") {
      response.writeHead(302, { location: `/bridges/web/play.html${url.search}` });
      return response.end();
    }
    if (url.pathname === "/mcp-bridge") {
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify({ listen: mcpAddress }));
    }
    if (url.pathname === "/shell-manifest") {
      const payload = shellMount
        ? {
            scene: `__shell__/${shellMount.entry}`,
            files: listMounted(shellMount.dir, "__shell__"),
          }
        : { scene: null, files: [] };
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(payload));
    }
    if (url.pathname === "/shell-stamps") {
      const stamps = shellMount
        ? Object.fromEntries(
            listMounted(shellMount.dir, "__shell__").map((p) => [
              p,
              statSync(resolve(shellMount.dir, p.slice("__shell__/".length))).mtimeMs,
            ]),
          )
        : {};
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(stamps));
    }
    if (shellMount && url.pathname.startsWith("/__shell__/")) {
      const target = resolveMountedFile(shellMount.dir, "__shell__", url.pathname);
      if (!target) return response.writeHead(404).end();
      return serveFile(response, target);
    }
    if (url.pathname === "/world-manifest") {
      const payload = worldMount
        ? {
            scene: `__world_src__/${worldMount.entry}`,
            files: listMounted(worldMount.dir, "__world_src__"),
          }
        : { scene: null, files: [] };
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(payload));
    }
    if (url.pathname === "/world-stamps") {
      const stamps = worldMount
        ? Object.fromEntries(
            listMounted(worldMount.dir, "__world_src__").map((p) => [
              p,
              statSync(resolve(worldMount.dir, p.slice("__world_src__/".length))).mtimeMs,
            ]),
          )
        : {};
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(stamps));
    }
    if (worldMount && url.pathname.startsWith("/__world_src__/")) {
      const target = resolveMountedFile(worldMount.dir, "__world_src__", url.pathname);
      if (!target) return response.writeHead(404).end();
      return serveFile(response, target);
    }
    if (url.pathname === "/capsules") {
      const names =
        capsuleDir && existsSync(capsuleDir)
          ? readdirSync(capsuleDir)
              .filter((name) => !name.startsWith(".") && /\.(entc|bundle)$/i.test(name))
              .sort()
          : [];
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(names));
    }
    if (capsuleDir && url.pathname.startsWith("/capsules/")) {
      const name = decodeURIComponent(url.pathname.slice("/capsules/".length));
      const target = resolve(capsuleDir, name);
      if (
        !name ||
        name.includes("/") ||
        name.includes("\\") ||
        !target.startsWith(capsuleDir + sep) ||
        !existsSync(target) ||
        statSync(target).isDirectory()
      ) {
        return response.writeHead(404).end();
      }
      response.writeHead(200, { "content-type": "application/octet-stream", "cache-control": "no-store" });
      return response.end(readFileSync(target));
    }
    if (url.pathname === "/list") {
      const roots = (url.searchParams.get("roots") || "").split(",").filter(Boolean);
      const inside = roots.map((dir) => resolve(root, dir)).filter((dir) => dir.startsWith(root + sep) && existsSync(dir));
      const listed = inside.flatMap(list);
      if (roots.includes("packages") && extraPackageDirs.length) {
        const seen = new Set(listed);
        for (const extra of listExtraPackages()) {
          if (!seen.has(extra)) {
            seen.add(extra);
            listed.push(extra);
          }
        }
      }
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(listed));
    }
    // What each file under the roots was last changed at, for a page
    // that watches them as a window's session watches its disk.
    if (url.pathname === "/stamps") {
      const roots = (url.searchParams.get("roots") || "").split(",").filter(Boolean);
      const inside = roots.map((dir) => resolve(root, dir)).filter((dir) => dir.startsWith(root + sep) && existsSync(dir));
      const stamps = Object.fromEntries(inside.flatMap(list).map((path) => [path, statSync(resolve(root, path)).mtimeMs]));
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      return response.end(JSON.stringify(stamps));
    }
    const path = resolve(root, `.${decodeURIComponent(url.pathname)}`);
    if (!path.startsWith(root + sep) || !existsSync(path) || statSync(path).isDirectory()) {
      const extraPkg = findExtraPackageFile(url.pathname);
      if (extraPkg) return serveFile(response, extraPkg);
      return response.writeHead(404).end();
    }
    // Never kept: what is served is what is on disk now, as a page that
    // watches the files, and Entelechy rebuilt, must find.
    serveFile(response, path);
  });

  let mcpServer = null;
  const wsClients = new Set();
  const tcpClients = new Set();
  const pending = new Map();
  let activeTab = null;
  let nextBridgeId = 1;
  let mcpAddress = null;

  const failPendingFor = (tab, reason) => {
    for (const [bridgeId, entry] of pending.entries()) {
      if (entry.tab !== tab) continue;
      pending.delete(bridgeId);
      if (!entry.tcp.destroyed && entry.tcp.writable) {
        entry.tcp.write(
          `${JSON.stringify({ id: entry.clientId, error: { code: "browser_disconnected", message: reason } })}\n`,
        );
      }
    }
  };

  server.on("upgrade", (req, socket, head) => {
    const url = new URL(req.url, "http://localhost");
    if (!wantMcp || url.pathname !== "/ws") {
      socket.write("HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
      socket.destroy();
      return;
    }
    const key = req.headers["sec-websocket-key"];
    if (!key) {
      socket.destroy();
      return;
    }
    const accept = createHash("sha1").update(String(key) + WS_MAGIC).digest("base64");
    socket.write(
      `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );
    socket.setNoDelay(true);
    wsClients.add(socket);
    activeTab = socket;
    if (mcpAddress) {
      wsSendText(socket, JSON.stringify({ __entelechy_bridge__: "ready", listen: mcpAddress }));
    }
    attachWsReader(
      socket,
      head,
      (text) => {
        let msg;
        try {
          msg = JSON.parse(text);
        } catch {
          return;
        }
        if (typeof msg?.__res__ === "number" && typeof msg.line === "string") {
          const entry = pending.get(msg.__res__);
          if (!entry) return;
          pending.delete(msg.__res__);
          if (!entry.tcp.destroyed && entry.tcp.writable) {
            entry.tcp.write(`${msg.line.replace(/\r?\n/g, "")}\n`);
          }
        }
      },
      () => {
        wsClients.delete(socket);
        failPendingFor(socket, "Web Player tab disconnected");
        if (activeTab === socket) {
          activeTab = wsClients.size ? Array.from(wsClients)[wsClients.size - 1] : null;
        }
      },
    );
  });

  const startHttp = () =>
    new Promise((done) => server.listen(port, "127.0.0.1", () => done(server)));

  if (!wantMcp) {
    return startHttp();
  }

  return startHttp().then(
    () =>
      new Promise((resolveServer, rejectServer) => {
        const httpPort = server.address().port;
        mcpServer = createTcpServer((tcp) => {
          tcp.setNoDelay(true);
          tcpClients.add(tcp);
          let lineBuf = "";
          tcp.on("data", (chunk) => {
            lineBuf += chunk.toString("utf8");
            let nl;
            while ((nl = lineBuf.indexOf("\n")) >= 0) {
              const rawLine = lineBuf.slice(0, nl).trim();
              lineBuf = lineBuf.slice(nl + 1);
              if (!rawLine) continue;
              let clientId = null;
              try {
                clientId = JSON.parse(rawLine).id ?? null;
              } catch {}
              if (!activeTab || activeTab.destroyed) {
                tcp.write(
                  `${JSON.stringify({
                    id: clientId,
                    error: {
                      code: "no_browser_tab",
                      message: `no Web Player tab connected; open http://127.0.0.1:${httpPort}/bridges/web/play.html`,
                    },
                  })}\n`,
                );
                continue;
              }
              const bridgeId = nextBridgeId++;
              pending.set(bridgeId, { tcp, clientId, tab: activeTab });
              wsSendText(activeTab, JSON.stringify({ __req__: bridgeId, line: rawLine }));
            }
          });
          tcp.on("close", () => {
            tcpClients.delete(tcp);
            for (const [bridgeId, entry] of pending.entries()) {
              if (entry.tcp === tcp) pending.delete(bridgeId);
            }
          });
          tcp.on("error", () => {});
        });
        mcpServer.on("error", rejectServer);
        mcpServer.listen(options.mcpPort, "127.0.0.1", () => {
          const actualMcpPort = mcpServer.address().port;
          mcpAddress = `127.0.0.1:${actualMcpPort}`;
          server.mcpPort = actualMcpPort;
          server.mcpAddress = mcpAddress;
          const origClose = server.close.bind(server);
          server.close = (cb) => {
            for (const s of wsClients) s.destroy();
            for (const s of tcpClients) s.destroy();
            if (mcpServer) mcpServer.close();
            return origClose(cb);
          };
          resolveServer(server);
        });
      }),
  );
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  let port = 7789;
  let capsuleDir = null;
  let shellPath = null;
  let worldPath = null;
  const packageDirs = [];
  let mcpPort = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--capsules" && args[i + 1]) {
      capsuleDir = args[++i];
    } else if (args[i] === "--shell" && args[i + 1]) {
      shellPath = args[++i];
    } else if (args[i] === "--world" && args[i + 1]) {
      worldPath = args[++i];
    } else if (args[i] === "--packages" && args[i + 1]) {
      packageDirs.push(args[++i]);
    } else if (args[i] === "--mcp") {
      if (args[i + 1] && /^\d+$/.test(args[i + 1])) mcpPort = Number(args[++i]);
      else mcpPort = 7788;
    } else if (/^\d+$/.test(args[i])) {
      port = Number(args[i]);
    }
  }
  const server = await serve(port, { capsuleDir, shellPath, worldPath, packageDirs, mcpPort });
  console.log(`serving ${root} on http://127.0.0.1:${server.address().port}/bridges/web/play.html`);
  if (shellPath) console.log(`shell mounted from ${resolve(shellPath)}`);
  if (worldPath) console.log(`world mounted from ${resolve(worldPath)}`);
  if (packageDirs.length) console.log(`extra packages: ${packageDirs.join(", ")}`);
  if (server.mcpAddress) {
    console.log(`mcp bridge listening on ${server.mcpAddress} · entelechy mcp --attach ${server.mcpAddress}`);
  }
}
