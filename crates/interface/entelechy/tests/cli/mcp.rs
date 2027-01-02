//! End-to-end tests for the native `entelechy mcp` stdio server:
//! idle mode (`help`/`check`/`inspect`/resources/prompts), warm local session
//! (`open` -> `frame` native PNG -> `publish` hot-swap -> `trace` -> `detach`),
//! and live TCP bridge (`--attach` to a running `entelechy serve --listen`).

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use serde_json::{Value as Json, json};

const KERNEL_RED: &str = r#"kernel demo.paint@1 {
    requires { field.write; }
    output result: Image;
    compute {
        return vec4(1.0, 0.0, 0.0, 1.0);
    }
}
"#;

const KERNEL_GREEN: &str = r#"kernel demo.paint@1 {
    requires { field.write; }
    output result: Image;
    compute {
        return vec4(0.0, 1.0, 0.0, 1.0);
    }
}
"#;

const SCENE_SRC: &str = r#"use "paint.ent";
node paint: demo.paint@1 { domain = vec2(8, 8); }
output result <- paint.result;
"#;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-mcp-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct McpProc {
    child: Child,
    reader: BufReader<std::process::ChildStdout>,
    next_id: u64,
}

impl McpProc {
    fn spawn(args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("mcp")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn entelechy mcp");
        let stdout = child.stdout.take().expect("mcp stdout");
        Self {
            child,
            reader: BufReader::new(stdout),
            next_id: 1,
        }
    }

    fn request(&mut self, method: &str, params: Json) -> Json {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let stdin = self.child.stdin.as_mut().expect("mcp stdin");
        writeln!(stdin, "{msg}").expect("write mcp request");
        stdin.flush().expect("flush mcp request");
        let mut line = String::new();
        let n = self.reader.read_line(&mut line).expect("read mcp reply");
        assert!(n > 0, "unexpected EOF waiting for reply to `{method}`");
        let reply: Json = serde_json::from_str(line.trim()).expect("valid JSON-RPC reply");
        assert_eq!(reply["jsonrpc"], "2.0");
        assert_eq!(reply["id"], id);
        reply
    }

    fn notify(&mut self, method: &str) {
        let msg = json!({ "jsonrpc": "2.0", "method": method });
        let stdin = self.child.stdin.as_mut().expect("mcp stdin");
        writeln!(stdin, "{msg}").expect("write mcp notification");
        stdin.flush().expect("flush mcp notification");
    }

    fn call_tool(&mut self, name: &str, arguments: Json) -> Json {
        let reply = self.request(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert!(
            reply.get("error").is_none(),
            "JSON-RPC error calling `{name}`: {reply}"
        );
        reply["result"].clone()
    }

    fn finish(mut self) {
        drop(self.child.stdin.take());
        let status = self.child.wait().expect("wait mcp exit");
        assert!(status.success(), "entelechy mcp exited with {status}");
    }
}

#[test]
fn idle_mode_serves_handshake_tools_resources_prompts_check_and_inspect() {
    let dir = temp_dir("idle");
    let kernel_path = dir.join("paint.ent");
    let scene_path = dir.join("scene.esn");
    let csv_path = dir.join("table.csv");
    std::fs::write(&kernel_path, KERNEL_RED).unwrap();
    std::fs::write(&scene_path, SCENE_SRC).unwrap();
    std::fs::write(&csv_path, "id,score\n1,42\n2,99\n").unwrap();

    let mut mcp = McpProc::spawn(&[]);

    // Initialize + initialized notification + ping.
    let init = mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], "entelechy");
    assert!(
        init["result"]["instructions"]
            .as_str()
            .expect("instructions")
            .contains("publish")
    );
    mcp.notify("notifications/initialized");
    let ping = mcp.request("ping", json!({}));
    assert!(ping["result"].is_object());

    // Default tools/list exposes the converged 18-tool minimalist surface,
    // with no duplicates and compact total byte budget.
    let tools_reply = mcp.request("tools/list", json!({}));
    let tools = tools_reply["result"]["tools"].as_array().expect("tools");
    let mut seen = std::collections::HashSet::new();
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name");
        assert!(seen.insert(name), "duplicate tool `{name}` in tools/list");
    }
    let expected_converged = [
        "stage",
        "compose",
        "frame",
        "param",
        "inspect",
        "status",
        "document",
        "catalog",
        "help",
        "attention",
        "trial",
        "universe",
        "solve",
        "prove",
        "replay",
        "capsule",
        "import",
        "export",
    ];
    assert_eq!(tools.len(), expected_converged.len());
    for required in expected_converged {
        assert!(
            tools.iter().any(|t| t["name"] == required),
            "missing converged tool `{required}`"
        );
    }
    let tools_wire_bytes = serde_json::to_string(&tools_reply).unwrap().len();
    assert!(
        tools_wire_bytes < 28_000,
        "converged 18-tool tools/list exceeded budget: {tools_wire_bytes} bytes"
    );

    // Converged tools (`compose({ check })`, `inspect({ paths })`) AND legacy
    // direct tool names (`check`, `inspect`) work seamlessly in idle mode.
    let checked_converged = mcp.call_tool(
        "compose",
        json!({ "check": [scene_path.to_str().unwrap()] }),
    );
    assert_eq!(checked_converged["structuredContent"]["ok"], true);
    assert_eq!(checked_converged["structuredContent"]["problems"], 0);

    // Idle status, help, check, and inspect work without opening a scene.
    let status = mcp.call_tool("status", json!({}));
    assert_eq!(status["structuredContent"]["mode"], "idle");
    assert_eq!(status["structuredContent"]["loaded"], false);

    let help = mcp.call_tool("help", json!({ "name": "sample" }));
    assert!(help.get("isError").is_none());

    let checked = mcp.call_tool("check", json!({ "paths": [scene_path.to_str().unwrap()] }));
    assert_eq!(checked["structuredContent"]["ok"], true);
    assert_eq!(checked["structuredContent"]["problems"], 0);

    let inspected = mcp.call_tool(
        "inspect",
        json!({ "paths": [csv_path.to_str().unwrap()], "head": 2 }),
    );
    assert_eq!(inspected["structuredContent"]["kind"], "table");
    assert_eq!(inspected["structuredContent"]["rows"], 2);

    // Resources and prompts work in idle mode.
    let res_list = mcp.request("resources/list", json!({}));
    let uris: Vec<&str> = res_list["result"]["resources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["uri"].as_str())
        .collect();
    assert!(uris.contains(&"entelechy://status"));
    assert!(uris.contains(&"entelechy://reference"));

    let ref_doc = mcp.request("resources/read", json!({ "uri": "entelechy://reference" }));
    assert!(
        ref_doc["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Kernel")
    );

    let prompts = mcp.request("prompts/list", json!({}));
    assert!(
        prompts["result"]["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["name"] == "debug_kernel")
    );
    let prompt = mcp.request(
        "prompts/get",
        json!({ "name": "debug_kernel", "arguments": { "node": "paint" } }),
    );
    assert!(
        prompt["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("paint")
    );

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn warm_session_open_frame_png_publish_hotswap_trace_and_detach() {
    let dir = temp_dir("warm");
    std::fs::write(dir.join("paint.ent"), KERNEL_RED).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, SCENE_SRC).unwrap();

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    // Open scene on CPU backend for fast deterministic test execution.
    let opened = mcp.call_tool(
        "open",
        json!({ "scene": scene_path.to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(opened.get("isError").is_none(), "open failed: {opened}");
    assert_eq!(opened["structuredContent"]["mode"], "local");
    let summary = &opened["structuredContent"]["summary"];
    assert_eq!(summary["loaded"], true);
    assert_eq!(summary["backend"], "cpu");
    assert_eq!(summary["outputs"], json!(["result"]));
    assert!(
        summary.get("memory").is_none() && summary.get("watched").is_none(),
        "open summary must stay compact, got: {summary}"
    );

    // Evaluate + capture native MCP PNG image in one `frame` call.
    let frame1 = mcp.call_tool("frame", json!({}));
    assert!(frame1.get("isError").is_none(), "frame failed: {frame1}");
    assert_eq!(frame1["structuredContent"]["width"], 8);
    assert_eq!(frame1["structuredContent"]["height"], 8);
    assert_eq!(frame1["structuredContent"]["target"], "result");
    let content = frame1["content"].as_array().expect("content");
    assert_eq!(content.len(), 2);
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    let png_b64 = content[1]["data"].as_str().expect("png base64");
    assert!(
        png_b64.starts_with("iVBORw0KGgo"),
        "expected PNG magic header in base64, got: {}",
        &png_b64[..png_b64.len().min(20)]
    );

    // Summary shows pure red (r=1, g=0).
    let sum1 = mcp.call_tool("read", json!({ "node": "paint", "format": "summary" }));
    assert_eq!(sum1["structuredContent"]["summary"][0]["mean"], 1.0);
    assert_eq!(sum1["structuredContent"]["summary"][1]["mean"], 0.0);

    // Hot-swap kernel in place via `publish` (red -> green) without reopening.
    let pub_res = mcp.call_tool("publish", json!({ "source": KERNEL_GREEN }));
    assert!(
        pub_res.get("isError").is_none(),
        "publish failed: {pub_res}"
    );

    let frame2 = mcp.call_tool("frame", json!({}));
    assert!(frame2.get("isError").is_none());
    let sum2 = mcp.call_tool("read", json!({ "node": "paint", "format": "summary" }));
    assert_eq!(sum2["structuredContent"]["summary"][0]["mean"], 0.0);
    assert_eq!(sum2["structuredContent"]["summary"][1]["mean"], 1.0);

    // Trace one pixel.
    let traced = mcp.call_tool("trace", json!({ "node": "paint", "at": [0, 0] }));
    assert!(traced.get("isError").is_none(), "trace failed: {traced}");
    assert_eq!(traced["structuredContent"]["node"], "paint");

    // Reverse-mode grad over MCP tool schema on one pixel.
    let graded = mcp.call_tool(
        "grad",
        json!({ "node": "paint", "at": [0, 0], "field": "g", "wrt": ["node:paint"] }),
    );
    assert!(graded.get("isError").is_none(), "grad failed: {graded}");
    assert_eq!(graded["structuredContent"]["value"], 1.0);

    // Proof-carrying safety check and bidirectional constraint solve over MCP!
    let proved = mcp.call_tool(
        "prove",
        json!({ "action": "kernel", "kernel": "demo.paint@1" }),
    );
    assert!(proved.get("isError").is_none(), "prove failed: {proved}");
    assert_eq!(
        proved["structuredContent"]["no_div_zero"]["status"],
        "proved"
    );
    assert_eq!(
        proved["structuredContent"]["finite_output"]["status"],
        "proved"
    );

    let solved = mcp.call_tool(
        "solve",
        json!({
            "constraints": ["2 * a + b == 10", "a - b == 2"],
            "pins": {}
        }),
    );
    assert!(solved.get("isError").is_none(), "solve failed: {solved}");
    assert_eq!(solved["structuredContent"]["status"], "solved");
    assert!((solved["structuredContent"]["values"]["a"].as_f64().unwrap() - 4.0).abs() < 1e-9);
    assert!((solved["structuredContent"]["values"]["b"].as_f64().unwrap() - 2.0).abs() < 1e-9);

    // Active session resources are exposed and readable.
    let scene_res = mcp.request("resources/read", json!({ "uri": "entelechy://scene" }));
    assert!(
        scene_res["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("demo.paint@1")
    );

    // Detach returns cleanly to idle.
    let det = mcp.call_tool("detach", json!({}));
    assert_eq!(det["structuredContent"]["mode"], "idle");
    let st = mcp.call_tool("status", json!({}));
    assert_eq!(st["structuredContent"]["mode"], "idle");

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn attach_bridges_live_served_session_with_png_and_hotswap() {
    let dir = temp_dir("attach");
    std::fs::write(dir.join("paint.ent"), KERNEL_RED).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, SCENE_SRC).unwrap();

    // Start a live Creation Protocol TCP server on an ephemeral port.
    let mut server = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args([
            "serve",
            scene_path.to_str().unwrap(),
            "--backend",
            "cpu",
            "--listen",
            "127.0.0.1:0",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn entelechy serve");

    let mut srv_err = BufReader::new(server.stderr.take().expect("server stderr"));
    let mut address = String::new();
    for _ in 0..32 {
        let mut line = String::new();
        let n = srv_err.read_line(&mut line).expect("read server stderr");
        if n == 0 {
            break;
        }
        if let Some(rest) = line.trim().strip_prefix("listening on ") {
            address = rest.trim().to_owned();
            break;
        }
    }
    assert!(
        !address.is_empty(),
        "server did not report listening address"
    );

    // Attach `entelechy mcp` directly to the running server.
    let mut mcp = McpProc::spawn(&["--attach", &address]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    let status = mcp.call_tool("status", json!({}));
    assert_eq!(status["structuredContent"]["mode"], "attached");
    assert_eq!(status["structuredContent"]["address"], address);
    assert_eq!(status["structuredContent"]["loaded"], true);

    // Capture a live PNG frame over the TCP bridge.
    let frame = mcp.call_tool("frame", json!({}));
    assert!(
        frame.get("isError").is_none(),
        "attached frame failed: {frame}"
    );
    assert_eq!(frame["content"][1]["type"], "image");
    assert_eq!(frame["content"][1]["mimeType"], "image/png");

    // Hot-swap the remote server's Kernel through MCP and verify green pixels.
    let pub_res = mcp.call_tool("publish", json!({ "source": KERNEL_GREEN }));
    assert!(
        pub_res.get("isError").is_none(),
        "attached publish failed: {pub_res}"
    );
    let _ = mcp.call_tool("evaluate", json!({}));
    let sum = mcp.call_tool("read", json!({ "node": "paint", "format": "summary" }));
    assert_eq!(sum["structuredContent"]["summary"][0]["mean"], 0.0);
    assert_eq!(sum["structuredContent"]["summary"][1]["mean"], 1.0);

    mcp.finish();

    // Shut down the server cleanly via `quit` on stdin.
    if let Some(mut stdin) = server.stdin.take() {
        let _ = writeln!(stdin, "{{\"id\":1,\"op\":\"quit\"}}");
        let _ = stdin.flush();
    }
    let _ = server.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_refuses_scene_and_attach_together() {
    let output = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["mcp", "scene.esn", "--attach", "127.0.0.1:7788"])
        .stdin(Stdio::null())
        .output()
        .expect("run entelechy mcp");
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(
        err.contains("not both"),
        "expected mutual exclusion error, got: {err}"
    );
}

#[test]
fn batch_param_and_atomic_frame_params_render_fresh_pixels_in_one_call() {
    let dir = temp_dir("atomic-frame");
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        r#"param r: Float = 0.0;
param g: Float = 0.0;
param b: Float = 0.0;
kernel demo.rgb@1 {
    requires { field.write; }
    param r: Float = 0.0;
    param g: Float = 0.0;
    param b: Float = 0.0;
    output result: Image;
    compute { return vec4(r, g, b, 1.0); }
}
node paint: demo.rgb@1 {
    r = r;
    g = g;
    b = b;
    domain = vec2(4, 4);
}
output result <- paint.result;
"#,
    )
    .unwrap();

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    let opened = mcp.call_tool(
        "open",
        json!({ "scene": scene_path.to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(opened.get("isError").is_none(), "open failed: {opened}");
    assert_eq!(
        opened["structuredContent"]["summary"]["params"],
        json!({ "r": 0.0, "g": 0.0, "b": 0.0 })
    );

    // One atomic `frame({ params })` call sets all 3 params, evaluates fresh,
    // and returns a compact evaluation summary + PNG block.
    let frame = mcp.call_tool(
        "frame",
        json!({ "params": { "r": 0.25, "g": 0.5, "b": 0.75 } }),
    );
    assert!(frame.get("isError").is_none(), "frame failed: {frame}");
    assert_eq!(frame["content"][1]["type"], "image");
    assert_eq!(frame["content"][1]["mimeType"], "image/png");
    assert_eq!(
        frame["structuredContent"]["params"],
        json!({ "r": 0.25, "g": 0.5, "b": 0.75 })
    );
    assert!(
        frame["structuredContent"]["evaluation"]
            .get("placements")
            .is_none(),
        "default frame evaluation should stay compact without placements"
    );

    let sum = mcp.call_tool("read", json!({ "node": "paint", "format": "summary" }));
    assert_eq!(sum["structuredContent"]["summary"][0]["mean"], 0.25);
    assert_eq!(sum["structuredContent"]["summary"][1]["mean"], 0.5);
    assert_eq!(sum["structuredContent"]["summary"][2]["mean"], 0.75);

    // `measure: true` returns full evaluation report including timings & placements.
    let measured = mcp.call_tool("frame", json!({ "measure": true }));
    assert!(measured.get("isError").is_none());
    assert!(
        measured["structuredContent"]["evaluation"]["timings"].is_array()
            && measured["structuredContent"]["evaluation"]["placements"].is_array()
    );

    // Contradictory `params` + `skip_evaluate: true` is refused cleanly.
    let bad = mcp.call_tool(
        "frame",
        json!({ "params": { "r": 1.0 }, "skip_evaluate": true }),
    );
    assert_eq!(bad["isError"], true);

    // Atomic batch `param` rejects bad entry without mutating `r`.
    let bad_batch = mcp.call_tool("param", json!({ "values": { "r": 1.0, "nope": 2.0 } }));
    assert_eq!(bad_batch["isError"], true);
    let _ = mcp.call_tool("evaluate", json!({}));
    let sum2 = mcp.call_tool("read", json!({ "node": "paint", "format": "summary" }));
    assert_eq!(sum2["structuredContent"]["summary"][0]["mean"], 0.25);

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn attached_open_forwards_to_live_player_and_local_flag_switches_headless() {
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    let dir = temp_dir("attached-open");
    std::fs::write(dir.join("paint.ent"), KERNEL_RED).unwrap();
    let local_scene = dir.join("scene.esn");
    std::fs::write(&local_scene, SCENE_SRC).unwrap();

    // Minimal mock Player TCP server answering `status`, `graph`, and `open`.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock player");
    let addr = listener.local_addr().unwrap().to_string();
    let opened_paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let opened_log = Arc::clone(&opened_paths);

    let mock_thread = std::thread::spawn(move || {
        let Ok((stream, _)) = listener.accept() else {
            return;
        };
        let mut writer = stream.try_clone().unwrap();
        let reader = BufReader::new(stream);
        let mut current_scene = "/virtual/initial.esn".to_owned();
        let mut current_graph = "initial".to_owned();
        for line in reader.lines().map_while(Result::ok) {
            if line.trim().is_empty() {
                continue;
            }
            let req: Json = serde_json::from_str(&line).unwrap();
            let id = req.get("id").cloned().unwrap_or(Json::Null);
            let op = req.get("op").and_then(Json::as_str).unwrap_or("");
            let reply = match op {
                "status" => json!({
                    "id": id,
                    "ok": {
                        "loaded": true,
                        "scene": current_scene,
                        "backend": "gpu",
                        "nodes": 3,
                        "kernels": 2,
                        "frame": 12,
                        "watched": ["a.ent", "b.ent"],
                        "memory": { "used": 1024, "budget": 4096 },
                        "last_frame": { "frame_ms": 4.25 },
                    }
                }),
                "graph" => json!({
                    "id": id,
                    "ok": {
                        "name": current_graph,
                        "outputs": [{ "name": "result", "source": "main.result", "to": null }],
                        "params": [{ "name": "yaw", "type": "Float", "default": 0.0, "value": 0.5 }],
                    }
                }),
                "open" => {
                    let scene = req["scene"].as_str().unwrap().to_owned();
                    opened_log.lock().unwrap().push(scene.clone());
                    current_scene = scene.clone();
                    current_graph = "switched_world".to_owned();
                    json!({
                        "id": id,
                        "ok": {
                            "opened": scene,
                            "scene": current_scene,
                            "title": "switched_world",
                            "kind": "scene",
                            "loaded": true,
                            "refused": null,
                        }
                    })
                }
                other => {
                    json!({ "id": id, "error": { "message": format!("unexpected op {other}") } })
                }
            };
            writeln!(writer, "{reply}").unwrap();
            writer.flush().unwrap();
        }
    });

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    // Attach returns a concise summary (not the raw memory/watched dump).
    let attached = mcp.call_tool("attach", json!({ "address": addr }));
    assert!(
        attached.get("isError").is_none(),
        "attach failed: {attached}"
    );
    assert_eq!(attached["structuredContent"]["mode"], "attached");
    let sum0 = &attached["structuredContent"]["summary"];
    assert_eq!(sum0["graph"], "initial");
    assert_eq!(sum0["params"], json!({ "yaw": 0.5 }));
    assert!(sum0.get("memory").is_none() && sum0.get("watched").is_none());

    // `open` while attached forwards to the live Player in place!
    let switched = mcp.call_tool("open", json!({ "scene": "/virtual/second.esn" }));
    assert!(
        switched.get("isError").is_none(),
        "attached open failed: {switched}"
    );
    assert_eq!(switched["structuredContent"]["mode"], "attached");
    assert_eq!(switched["structuredContent"]["title"], "switched_world");
    assert_eq!(
        switched["structuredContent"]["summary"]["graph"],
        "switched_world"
    );
    assert_eq!(
        opened_paths.lock().unwrap().as_slice(),
        &["/virtual/second.esn".to_owned()]
    );

    // Passing `local: true` leaves the attached Player and opens a local session.
    let local = mcp.call_tool(
        "open",
        json!({ "scene": local_scene.to_str().unwrap(), "local": true, "backend": "cpu" }),
    );
    assert!(local.get("isError").is_none(), "local open failed: {local}");
    assert_eq!(local["structuredContent"]["mode"], "local");
    assert_eq!(local["structuredContent"]["summary"]["backend"], "cpu");

    mcp.finish();
    let _ = mock_thread.join();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pure_mcp_zero_to_delivery_new_compose_audio_wav_replay_and_export() {
    let dir = temp_dir("pure-mcp-e2e");
    let proj_dir = dir.join("my_synth");

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    // 1. Scaffold and auto-open a complete sound+visual project from scratch.
    let created = mcp.call_tool(
        "new",
        json!({
            "dir": proj_dir.to_str().unwrap(),
            "kind": "sound",
            "backend": "cpu",
        }),
    );
    assert!(created.get("isError").is_none(), "new failed: {created}");
    assert_eq!(created["structuredContent"]["kind"], "sound");
    assert_eq!(
        created["structuredContent"]["opened"]["summary"]["loaded"],
        true
    );
    assert_eq!(
        created["structuredContent"]["opened"]["summary"]["params"]["pitch"],
        220.0
    );

    // 2. Atomically set `pitch` and render a fresh PNG frame in one call.
    let frame = mcp.call_tool(
        "frame",
        json!({ "params": { "pitch": 440.0 }, "window": [64, 40] }),
    );
    assert!(frame.get("isError").is_none(), "frame failed: {frame}");
    assert_eq!(frame["content"][1]["type"], "image");
    assert_eq!(frame["content"][1]["mimeType"], "image/png");

    // 3. Hear the generated audio output directly as a native MCP `audio/wav` block.
    let wav = mcp.call_tool(
        "read",
        json!({ "output": "sound", "format": "wav", "rate": 48000 }),
    );
    assert!(wav.get("isError").is_none(), "read wav failed: {wav}");
    let wav_content = wav["content"].as_array().expect("wav content");
    assert_eq!(wav_content.len(), 2);
    assert_eq!(wav_content[1]["type"], "audio");
    assert_eq!(wav_content[1]["mimeType"], "audio/wav");
    assert!(
        wav_content[1]["data"]
            .as_str()
            .expect("wav base64")
            .starts_with("UklGR")
    );
    assert_eq!(wav["structuredContent"]["frames"], 800);
    assert_eq!(wav["structuredContent"]["channels"], 1);
    assert_eq!(wav["structuredContent"]["clipped"], 0);
    assert!(wav["structuredContent"]["peak"].as_f64().unwrap() > 0.1);

    // 4. Author a second `.replay` test purely via MCP `compose`.
    let wrote_replay = mcp.call_tool(
        "compose",
        json!({
            "path": "tests/extra.replay",
            "text": "scene ../scene.esn\nwindow 64 40 1\nparam pitch 440.0\nframe 0.0\nexpect count voice.result = 800\n",
        }),
    );
    assert!(
        wrote_replay.get("isError").is_none(),
        "compose replay failed: {wrote_replay}"
    );

    // 5. Run both `.replay` files together in-process via MCP `replay`.
    let r1 = proj_dir.join("tests/my_synth.replay");
    let r2 = proj_dir.join("tests/extra.replay");
    let replayed = mcp.call_tool(
        "replay",
        json!({
            "paths": [r1.to_str().unwrap(), r2.to_str().unwrap()],
            "backend": "cpu",
        }),
    );
    assert!(
        replayed.get("isError").is_none(),
        "replay failed: {replayed}"
    );
    assert_eq!(replayed["structuredContent"]["ok"], true);
    assert_eq!(replayed["structuredContent"]["passed"], 2);
    assert_eq!(replayed["structuredContent"]["failed"], 0);
    assert_eq!(replayed["structuredContent"]["total_checks"], 3);

    // 5b. Re-running the unchanged `.replay` suite through MCP hits the
    // persistent replay verdict store without re-opening a backend.
    let replayed_cached = mcp.call_tool(
        "replay",
        json!({
            "paths": [r1.to_str().unwrap(), r2.to_str().unwrap()],
            "backend": "cpu",
        }),
    );
    assert!(
        replayed_cached.get("isError").is_none(),
        "cached replay failed: {replayed_cached}"
    );
    assert_eq!(replayed_cached["structuredContent"]["ok"], true);
    assert_eq!(replayed_cached["structuredContent"]["passed"], 2);
    assert_eq!(replayed_cached["structuredContent"]["total_checks"], 3);
    assert_eq!(
        replayed_cached["structuredContent"]["results"][0]["cached"],
        true
    );
    assert_eq!(
        replayed_cached["structuredContent"]["results"][1]["cached"],
        true
    );

    // 6. Export standalone `.bundle` defaulting to the active scene when sibling
    // `entelechy-export` is built beside `entelechy`.
    let exe_dir = std::path::Path::new(env!("CARGO_BIN_EXE_entelechy"))
        .parent()
        .unwrap();
    let export_bin = exe_dir.join(format!("entelechy-export{}", std::env::consts::EXE_SUFFIX));
    if export_bin.is_file() {
        let bundle_out = dir.join("my_synth.bundle");
        let exported = mcp.call_tool("export", json!({ "out": bundle_out.to_str().unwrap() }));
        assert!(
            exported.get("isError").is_none(),
            "export failed: {exported}"
        );
        assert_eq!(exported["structuredContent"]["ok"], true);
        assert!(exported["structuredContent"]["bytes"].as_u64().unwrap() > 64);
        assert!(bundle_out.is_file());
    }

    // 7. Import a tiny WAV file via MCP `import` when sibling `entelechy-import` is built.
    let import_bin = exe_dir.join(format!("entelechy-import{}", std::env::consts::EXE_SUFFIX));
    if import_bin.is_file() {
        let raw_wav = dir.join("beep.wav");
        let words: Vec<u32> = (0..64)
            .map(|i| ((i as f32 * 0.2).sin() * 0.5).to_bits())
            .collect();
        std::fs::write(&raw_wav, entelechy_formats::wav::encode(&words, 1, 24000)).unwrap();
        let out_dir = dir.join("imported");
        let imported = mcp.call_tool(
            "import",
            json!({ "source": raw_wav.to_str().unwrap(), "out": out_dir.to_str().unwrap() }),
        );
        assert!(
            imported.get("isError").is_none(),
            "import failed: {imported}"
        );
        assert_eq!(imported["structuredContent"]["ok"], true);
        assert!(out_dir.join("beep.wav").is_file());
    }

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_flushes_publish_in_place_and_materializes_memory_stage_with_ram_replay_and_export() {
    use entelechy_session::Store;
    use std::sync::Arc;

    let dir = temp_dir("mcp-save-closure");
    let proj_dir = dir.join("disk_game");
    let copy_dir = dir.join("disk_copy");
    let saved_mem_dir = dir.join("from_ram");

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));

    // 1. Disk project: `new`, run stateful frames, live-patch via `publish`, then flush via `save({})`.
    let created = mcp.call_tool(
        "new",
        json!({ "dir": proj_dir.to_str().unwrap(), "kind": "picture", "backend": "cpu" }),
    );
    assert!(created.get("isError").is_none(), "new failed: {created}");

    // Replace with a minimal `<~` stateful scene so we prove `save({})` preserves live state too!
    let composed = mcp.call_tool(
        "compose",
        json!({
            "documents": [
                {
                    "path": "kernels/paint.ent",
                    "text": "kernel save.paint@1 {\n    requires { field.read; field.write; }\n    input st: Rows<Int>;\n    output result: Image;\n    compute { return vec4(0.1, float(at(st, 0)) * 0.1, 0.2, 1.0); }\n}\n"
                },
                {
                    "text": "use \"kernels/paint.ent\";\nkernel save.st0@1 {\n    requires { field.write; }\n    output result: Rows<Int>;\n    compute { return 0; }\n}\nkernel save.st@1 {\n    requires { field.read; field.write; }\n    input prev: Rows<Int>;\n    output result: Rows<Int>;\n    compute { return at(prev, 0) + 1; }\n}\nnode st0: save.st0@1 { domain = 1; }\nnode st: save.st@1 { prev <~ st.result from st0.result; domain = 1; }\nnode pic: save.paint@1 { st <- st.result; domain = vec2(4, 4); }\noutput result <- pic.result;\n"
                }
            ]
        }),
    );
    assert!(
        composed.get("isError").is_none(),
        "compose failed: {composed}"
    );
    let stepped = mcp.call_tool("frame", json!({ "steps": 3, "dt": 0.016 }));
    assert!(
        stepped.get("isError").is_none(),
        "frame with steps failed: {stepped}"
    );
    assert!(
        stepped["content"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["type"] == "image" && c["mimeType"] == "image/png"),
        "expected PNG after stepped frame: {stepped}"
    );
    let st_before = mcp.call_tool("read", json!({ "node": "st", "from": 0, "count": 1 }));
    assert_eq!(st_before["structuredContent"]["values"][0], 3);

    // Hot-swap `save.paint@1` purely in memory via `publish` (red = 0.85).
    let published = mcp.call_tool(
        "publish",
        json!({
            "source": "kernel save.paint@1 {\n    requires { field.read; field.write; }\n    input st: Rows<Int>;\n    output result: Image;\n    compute { return vec4(0.85, float(at(st, 0)) * 0.1, 0.2, 1.0); }\n}"
        }),
    );
    assert!(
        published.get("isError").is_none(),
        "publish failed: {published}"
    );

    // Flush live `publish` edit back into `kernels/paint.ent` in place via `save({})`.
    let flushed = mcp.call_tool("save", json!({}));
    assert!(
        flushed.get("isError").is_none(),
        "in-place save failed: {flushed}"
    );
    assert_eq!(flushed["structuredContent"]["mode"], "in_place");
    assert_eq!(
        flushed["structuredContent"]["folded_kernels"],
        json!(["save.paint@1"])
    );
    let on_disk = std::fs::read_to_string(proj_dir.join("kernels/paint.ent")).unwrap();
    assert!(
        on_disk.contains("0.85"),
        "expected persisted publish body: {on_disk}"
    );
    // Verify `<~` state stayed at 3!
    let st_after = mcp.call_tool("read", json!({ "node": "st", "from": 0, "count": 1 }));
    assert_eq!(st_after["structuredContent"]["values"][0], 3);
    // Calling `save({})` again reports already up-to-date.
    let again = mcp.call_tool("save", json!({}));
    assert_eq!(again["structuredContent"]["up_to_date"], true);

    // Save a copy to `copy_dir`, and verify overwrite guard works.
    let copied = mcp.call_tool(
        "save",
        json!({ "dir": copy_dir.to_str().unwrap(), "open": false }),
    );
    assert!(
        copied.get("isError").is_none(),
        "save copy failed: {copied}"
    );
    assert!(copy_dir.join("scene.esn").is_file());
    assert!(copy_dir.join("kernels/paint.ent").is_file());
    let refused = mcp.call_tool(
        "save",
        json!({ "dir": copy_dir.to_str().unwrap(), "open": false }),
    );
    assert_eq!(refused["isError"], true);

    // 2. Pure-memory (`Kept`) stage over TCP (identical to empty-stage `entelechy-player`):
    // compose multi-file scene + replay in RAM, hot-swap with `publish`, run `replay` in RAM,
    // `export` directly from RAM, and materialize onto disk with `save({ dir })`!
    let (tx, rx) = std::sync::mpsc::channel();
    let addr = entelechy_protocol::listen(
        "127.0.0.1:0",
        tx,
        entelechy_protocol::websocket::Origins::default(),
    )
    .expect("listen kept server");
    let server_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_flag = Arc::clone(&server_stop);
    let server_thread = std::thread::spawn(move || {
        let base = Arc::new(entelechy_session::Disk::default());
        let kept = Arc::new(entelechy_session::Kept::new(base));
        let stage = std::path::PathBuf::from("__stage_mcp_test__/scene.esn");
        kept.write(
            &stage,
            b"kernel stage.init@1 {\n requires { field.write; }\n output result: Image;\n compute { return vec4(0.0, 0.0, 0.0, 1.0); }\n}\nnode p: stage.init@1 { domain = vec2(4, 4); }\noutput result <- p.result;\n",
        )
        .unwrap();
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut session = entelechy_session::Session::open_in(kept, &stage, None, runtime);
        session.sync();
        while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(incoming) => {
                    let _ = entelechy_protocol::answer(&mut session, incoming);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let attached = mcp.call_tool("attach", json!({ "address": addr.to_string() }));
    assert!(
        attached.get("isError").is_none(),
        "attach failed: {attached}"
    );

    let ram_compose = mcp.call_tool(
        "compose",
        json!({
            "documents": [
                {
                    "path": "lib.ent",
                    "text": "kernel ram.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.2, 0.4, 0.6, 1.0); }\n}\n"
                },
                {
                    "text": "use \"lib.ent\";\nnode pic: ram.paint@1 { domain = vec2(8, 8); }\noutput result <- pic.result;\n"
                },
                {
                    "path": "tests/smoke.replay",
                    "text": "scene ../scene.esn\nframe 0.0\nexpect 0 0 = 0.75 0.25 0.5 0.02\n"
                }
            ]
        }),
    );
    assert!(
        ram_compose.get("isError").is_none(),
        "ram compose failed: {ram_compose}"
    );

    // Patch `ram.paint@1` live in memory via `publish` to match the replay assertion!
    let ram_pub = mcp.call_tool(
        "publish",
        json!({
            "source": "kernel ram.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.75, 0.25, 0.5, 1.0); }\n}"
        }),
    );
    assert!(
        ram_pub.get("isError").is_none(),
        "ram publish failed: {ram_pub}"
    );

    // Run `replay` directly against the pure-RAM scene (including the live `publish`ed edit)!
    let ram_replay = mcp.call_tool(
        "replay",
        json!({ "paths": ["tests/smoke.replay"], "backend": "cpu" }),
    );
    assert!(
        ram_replay.get("isError").is_none(),
        "ram replay failed: {ram_replay}"
    );
    assert_eq!(ram_replay["structuredContent"]["ok"], true);
    assert_eq!(ram_replay["structuredContent"]["passed"], 1);
    assert_eq!(ram_replay["structuredContent"]["total_checks"], 1);

    // Export standalone `.bundle` directly from RAM when `entelechy-export` sits beside `entelechy`.
    let exe_dir = std::path::Path::new(env!("CARGO_BIN_EXE_entelechy"))
        .parent()
        .unwrap();
    let export_bin = exe_dir.join(format!("entelechy-export{}", std::env::consts::EXE_SUFFIX));
    if export_bin.is_file() {
        let ram_bundle = dir.join("from_ram.bundle");
        let exported = mcp.call_tool("export", json!({ "out": ram_bundle.to_str().unwrap() }));
        assert!(
            exported.get("isError").is_none(),
            "ram export failed: {exported}"
        );
        assert_eq!(exported["structuredContent"]["staged_from_memory"], true);
        assert_eq!(
            exported["structuredContent"]["folded_kernels"],
            json!(["ram.paint@1"])
        );
        assert!(ram_bundle.is_file());
    }

    // `save({})` without `dir` on pure-memory scene asks cleanly for `dir`.
    let need_dir = mcp.call_tool("save", json!({}));
    assert_eq!(need_dir["isError"], true);

    // `save({ dir, open: false })` materializes all virtual files + folded `publish` edit to disk!
    let saved = mcp.call_tool(
        "save",
        json!({ "dir": saved_mem_dir.to_str().unwrap(), "open": false }),
    );
    assert!(saved.get("isError").is_none(), "ram save failed: {saved}");
    assert_eq!(
        saved["structuredContent"]["mode"],
        "materialized_from_memory"
    );
    assert_eq!(
        saved["structuredContent"]["folded_kernels"],
        json!(["ram.paint@1"])
    );
    assert!(saved_mem_dir.join("scene.esn").is_file());
    assert!(saved_mem_dir.join("tests/smoke.replay").is_file());
    let saved_lib = std::fs::read_to_string(saved_mem_dir.join("lib.ent")).unwrap();
    assert!(
        saved_lib.contains("0.75, 0.25, 0.5"),
        "expected folded publish edit in saved lib.ent: {saved_lib}"
    );

    mcp.finish();
    server_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = server_thread.join();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_frame_visual_diff_if_changed_viewport_resource_and_inverse_prompt() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-mcp-visual-diff-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = "\
param brightness: Float = 0.2;
kernel shade.flat@1 {
    requires { field.write; }
    param b: Float = 0.2;
    output result: Image;
    compute { return vec4(b, b, b, 1.0); }
}
node s: shade.flat@1 { b = brightness; domain = vec2(32, 18); }
output picture <- s.result;
";
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, scene).unwrap();

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp.notify("notifications/initialized");

    let opened = mcp.call_tool(
        "open",
        json!({ "scene": scene_path.to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(opened.get("isError").is_none(), "open failed: {opened}");

    // 1. First frame returns PNG + visual_diff.first == true.
    let f1 = mcp.call_tool("frame", json!({}));
    assert!(f1.get("isError").is_none(), "f1 failed: {f1}");
    assert_eq!(f1["structuredContent"]["visual_diff"]["first"], true);
    assert_eq!(f1["structuredContent"]["visual_diff"]["changed"], true);
    assert_eq!(f1["content"][1]["type"], "image");

    // 2. Identical frame with `if_changed: true` reports unchanged and omits PNG!
    let f2 = mcp.call_tool("frame", json!({ "if_changed": true }));
    assert!(f2.get("isError").is_none(), "f2 failed: {f2}");
    assert_eq!(f2["structuredContent"]["unchanged"], true);
    assert_eq!(f2["structuredContent"]["visual_diff"]["changed"], false);
    assert_eq!(f2["content"].as_array().unwrap().len(), 1);

    // 3. Changing `brightness` produces non-zero `mean_abs_diff` and returns PNG even with `if_changed: true`.
    let f3 = mcp.call_tool(
        "frame",
        json!({ "params": { "brightness": 0.9 }, "if_changed": true }),
    );
    assert!(f3.get("isError").is_none(), "f3 failed: {f3}");
    assert_eq!(f3["structuredContent"]["visual_diff"]["changed"], true);
    assert!(
        f3["structuredContent"]["visual_diff"]["mean_abs_diff"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert_eq!(f3["content"][1]["type"], "image");

    // 4. `entelechy://viewport` resource and `inverse_optimize` prompt are available.
    let vp = mcp.request("resources/read", json!({ "uri": "entelechy://viewport" }));
    let vp_text = vp["result"]["contents"][0]["text"].as_str().unwrap();
    let vp_json: serde_json::Value = serde_json::from_str(vp_text).unwrap();
    assert!(vp_json["last_frame"]["bottleneck"]["node"].is_string());

    let prompt = mcp.request(
        "prompts/get",
        json!({ "name": "inverse_optimize", "arguments": { "objective": "match target key light" } }),
    );
    let ptext = prompt["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(ptext.contains("neural.entpkg") && ptext.contains("grad"));

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn idle_mcp_exposes_quickstart_onboarding_loop_via_instructions_resource_prompt_and_help() {
    let mut mcp = McpProc::spawn(&[]);
    let init = mcp.request(
        "initialize",
        json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "rookie-test", "version": "1.0" }
        }),
    );
    let instructions = init["result"]["instructions"].as_str().unwrap();
    assert!(instructions.contains("First-Time Quickstart"));
    assert!(instructions.contains("mul_wrap"));
    assert!(instructions.contains("pow(max(col, 0.0), 1.0 / 2.2)"));
    assert!(!instructions.contains("pow(max(col, vec3(0.0))"));

    // Idle status hint guides directly to `stage({ action: "player" })`, `new`, and `quickstart`.
    let status = mcp.call_tool("status", json!({}));
    assert_eq!(status["structuredContent"]["mode"], "idle");
    let hint = status["structuredContent"]["hint"].as_str().unwrap();
    assert!(
        hint.contains("stage({ action: \"player\" })") && hint.contains("quickstart"),
        "{hint}"
    );

    // `entelechy://quickstart` resource is readable right in idle mode.
    let res_list = mcp.request("resources/list", json!({}));
    let uris: Vec<&str> = res_list["result"]["resources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["uri"].as_str())
        .collect();
    assert_eq!(uris.first().copied(), Some("entelechy://quickstart"));
    let qs_res = mcp.request("resources/read", json!({ "uri": "entelechy://quickstart" }));
    let qs_text = qs_res["result"]["contents"][0]["text"].as_str().unwrap();
    assert!(qs_text.contains("Three-Step Live Creation Loop") && qs_text.contains("mul_wrap"));

    // `help({ name: "quickstart" })` works in idle mode too.
    let qs_help = mcp.call_tool("help", json!({ "name": "quickstart" }));
    assert_eq!(qs_help["structuredContent"]["name"], "quickstart");
    assert_eq!(
        qs_help["structuredContent"]["guide"].as_str().unwrap(),
        qs_text
    );

    // `quickstart` prompt template is listed and renders with optional goal.
    let prompt = mcp.request(
        "prompts/get",
        json!({ "name": "quickstart", "arguments": { "goal": "8-bit pixel fireball" } }),
    );
    let ptext = prompt["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(
        ptext.contains("8-bit pixel fireball") && ptext.contains("stage({ action: \"player\" })")
    );

    mcp.finish();

    // `--all-tools` exposes all raw protocol/host tools in `tools/list`.
    let mut full = McpProc::spawn(&["--all-tools"]);
    let _ = full.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    let full_tools = full.request("tools/list", json!({}));
    let list = full_tools["result"]["tools"].as_array().unwrap();
    assert!(
        list.len() >= 40,
        "expected full tool list, got {}",
        list.len()
    );
    for raw in [
        "open", "player", "publish", "evaluate", "read", "trace", "grad", "verify",
    ] {
        assert!(
            list.iter().any(|t| t["name"] == raw),
            "missing `{raw}` in --all-tools"
        );
    }
    full.finish();
}

#[test]
fn pure_mcp_entc_v2_closed_loop_keygen_pack_live_fork_refold_unfold_and_no_source() {
    let dir = temp_dir("entc_v2_loop");
    let key_path = dir.join("creator.pqkey");
    let proj_dir = dir.join("seed_world");
    let v1_path = dir.join("world_v1.entc");
    let v2_path = dir.join("world_v2.entc");
    let nosrc_path = dir.join("closed.entc");
    let unfold_dir = dir.join("unfolded");

    let mut mcp = McpProc::spawn(&["--backend", "cpu"]);
    mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp.notify("notifications/initialized");

    // 1. Generate a PQ creator key via MCP without leaking any secret bytes.
    let kg = mcp.call_tool(
        "capsule",
        json!({
            "action": "keygen",
            "suite": "ml-dsa-65",
            "out": key_path.to_str().unwrap(),
        }),
    );
    assert!(kg.get("isError").is_none(), "keygen failed: {kg}");
    let kg_sc = &kg["structuredContent"];
    assert_eq!(kg_sc["ok"], true);
    assert_eq!(kg_sc["suite"], "ml-dsa-65");
    assert!(kg_sc["fingerprint"].as_str().unwrap().starts_with("pq:"));
    assert!(!kg.to_string().contains("secret-key"));
    assert!(key_path.is_file());

    // Offline two-phase detached digest signing via MCP (never echoes secret key bytes).
    let sample_digest = "ab".repeat(32);
    let sd = mcp.call_tool(
        "capsule",
        json!({
            "action": "sign_digest",
            "key": key_path.to_str().unwrap(),
            "digest": sample_digest,
        }),
    );
    assert!(sd.get("isError").is_none(), "sign_digest failed: {sd}");
    assert_eq!(sd["structuredContent"]["ok"], true);
    assert_eq!(sd["structuredContent"]["ctx"], "entelechy.capsule.v1");
    assert_eq!(
        sd["structuredContent"]["author_fingerprint"],
        kg_sc["fingerprint"]
    );
    assert!(
        sd["structuredContent"]["signature_bytes"].as_u64().unwrap() > 1000,
        "expected ML-DSA-65 signature bytes: {sd}"
    );
    assert!(!sd.to_string().contains("secret-key"));

    // 2. Scaffold a minimal project, pack & PQ-sign v1.entc (with sources + proofs).
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::write(proj_dir.join("paint.ent"), KERNEL_RED).unwrap();
    std::fs::write(proj_dir.join("scene.esn"), SCENE_SRC).unwrap();

    let open_src = mcp.call_tool(
        "open",
        json!({ "scene": proj_dir.join("scene.esn").to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(
        open_src.get("isError").is_none(),
        "open src failed: {open_src}"
    );

    let pack_v1 = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
            "out": v1_path.to_str().unwrap(),
            "title": "Crimson Origin",
        }),
    );
    assert!(
        pack_v1.get("isError").is_none(),
        "pack v1 failed: {pack_v1}"
    );
    let v1_sc = &pack_v1["structuredContent"];
    assert_eq!(v1_sc["verified"], true);
    assert_eq!(v1_sc["zero_trust"], true);
    assert_eq!(v1_sc["capsule"]["title"], "Crimson Origin");
    assert_eq!(v1_sc["capsule"]["forkable"], true);
    let v1_hash = v1_sc["capsule"]["world_hash"].as_str().unwrap().to_owned();

    // Also pack a `--no-source` executable capsule for read-only verification below.
    let pack_ns = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
            "out": nosrc_path.to_str().unwrap(),
            "title": "Closed Origin",
            "include_sources": false,
        }),
    );
    assert!(
        pack_ns.get("isError").is_none(),
        "pack ns failed: {pack_ns}"
    );
    assert_eq!(pack_ns["structuredContent"]["capsule"]["forkable"], false);

    // 3. Detach and delete the original source directory: v1.entc is now the ONLY file!
    mcp.call_tool("detach", json!({}));
    std::fs::remove_dir_all(&proj_dir).unwrap();

    // 4. Open v1.entc directly via MCP -> auto-forks into a zero-disk writable CoW overlay!
    let opened_v1 = mcp.call_tool(
        "open",
        json!({ "scene": v1_path.to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(
        opened_v1.get("isError").is_none(),
        "open v1.entc failed: {opened_v1}"
    );
    let ov1 = &opened_v1["structuredContent"];
    assert_eq!(ov1["capsule"]["forked_overlay"], true);
    assert_eq!(ov1["capsule"]["world_hash"], v1_hash);
    assert_eq!(ov1["summary"]["forked_from"], format!("ent://{v1_hash}"));

    // Live frame renders red from the forked .entc!
    let f1 = mcp.call_tool("frame", json!({}));
    assert!(f1.get("isError").is_none(), "frame v1 failed: {f1}");
    assert!(
        f1["content"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["type"] == "image")
    );

    // 5. Hot-swap live law on the forked .entc overlay (red -> green) and fold into child v2.entc!
    let pub_green = mcp.call_tool("publish", json!({ "source": KERNEL_GREEN }));
    assert!(
        pub_green.get("isError").is_none(),
        "publish green failed: {pub_green}"
    );

    let pack_v2 = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
            "out": v2_path.to_str().unwrap(),
            "title": "Emerald Child",
        }),
    );
    assert!(
        pack_v2.get("isError").is_none(),
        "pack v2 failed: {pack_v2}"
    );
    let v2_sc = &pack_v2["structuredContent"];
    assert_eq!(v2_sc["verified"], true);
    assert_eq!(v2_sc["capsule"]["parent_world_hash"], v1_hash);
    let v2_hash = v2_sc["capsule"]["world_hash"].as_str().unwrap().to_owned();
    assert_ne!(v2_hash, v1_hash);

    // Verify v2.entc via MCP verify tool.
    let ver_v2 = mcp.call_tool("verify", json!({ "target": v2_path.to_str().unwrap() }));
    assert!(
        ver_v2.get("isError").is_none(),
        "verify v2 failed: {ver_v2}"
    );
    assert_eq!(ver_v2["structuredContent"]["parent_world_hash"], v1_hash);

    // 6. Unfold v2.entc to disk via MCP and verify the green kernel was folded into sources!
    let unfolded = mcp.call_tool(
        "capsule",
        json!({
            "action": "unfold",
            "target": v2_path.to_str().unwrap(),
            "out": unfold_dir.to_str().unwrap(),
        }),
    );
    assert!(
        unfolded.get("isError").is_none(),
        "unfold v2 failed: {unfolded}"
    );
    let u_sc = &unfolded["structuredContent"];
    assert_eq!(u_sc["ok"], true);
    let root_scene = PathBuf::from(u_sc["root_scene"].as_str().unwrap());
    assert!(root_scene.is_file());
    let unfolded_kernel = std::fs::read_to_string(unfold_dir.join("paint.ent")).unwrap();
    assert!(
        unfolded_kernel.contains("vec4(0.0, 1.0, 0.0, 1.0)"),
        "unfolded kernel must carry hot-swapped green law: {unfolded_kernel}"
    );
    let chk = mcp.call_tool("check", json!({ "paths": [root_scene.to_str().unwrap()] }));
    assert_eq!(chk["structuredContent"]["ok"], true);

    // 7. `--no-source` capsule opens cleanly in read-only bundle mode and renders frames,
    //    while refusing explicit `fork: true` and `unfold`.
    let opened_ns = mcp.call_tool(
        "open",
        json!({ "scene": nosrc_path.to_str().unwrap(), "backend": "cpu" }),
    );
    assert!(
        opened_ns.get("isError").is_none(),
        "open nosrc failed: {opened_ns}"
    );
    assert_eq!(
        opened_ns["structuredContent"]["capsule"]["forked_overlay"],
        false
    );
    let f_ns = mcp.call_tool("frame", json!({}));
    assert!(f_ns.get("isError").is_none(), "frame nosrc failed: {f_ns}");

    let refuse_fork = mcp.call_tool(
        "open",
        json!({ "scene": nosrc_path.to_str().unwrap(), "backend": "cpu", "fork": true }),
    );
    assert_eq!(refuse_fork["isError"], true);

    let refuse_unfold = mcp.call_tool(
        "capsule",
        json!({
            "action": "unfold",
            "target": nosrc_path.to_str().unwrap(),
            "out": dir.join("should_not_exist").to_str().unwrap(),
        }),
    );
    assert_eq!(refuse_unfold["isError"], true);
    assert!(!dir.join("should_not_exist").exists());

    mcp.finish();

    // 8. CLI `entelechy mcp <world_v2.entc>` boots directly into the live forked overlay,
    //    and CLI `entelechy unfold <world_v2.entc> --out ... --json` works cleanly too!
    let mut mcp_cli = McpProc::spawn(&["--backend", "cpu", v2_path.to_str().unwrap()]);
    mcp_cli.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp_cli.notify("notifications/initialized");
    let st_cli = mcp_cli.call_tool("status", json!({}));
    assert_eq!(st_cli["structuredContent"]["loaded"], true);
    assert_eq!(
        st_cli["structuredContent"]["forked_from"],
        format!("ent://{v2_hash}")
    );
    mcp_cli.finish();

    let cli_unfold_dir = dir.join("cli_unfolded");
    let cli_out = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args([
            "unfold",
            v2_path.to_str().unwrap(),
            "--out",
            cli_unfold_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run entelechy unfold");
    assert!(
        cli_out.status.success(),
        "cli unfold failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Json = serde_json::from_slice(&cli_out.stdout).expect("unfold json");
    assert_eq!(cli_json["verified"], true);
    assert_eq!(cli_json["world_hash"], v2_hash);
    assert_eq!(cli_json["parent_world_hash"], v1_hash);
    assert!(cli_unfold_dir.join("scene.esn").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn capsule_pack_from_attached_memory_stage_works_end_to_end() {
    use entelechy_session::Store;
    use std::sync::Arc;

    let dir = temp_dir("mcp-attached-capsule");
    let key_path = dir.join("creator.pqkey");
    let out_capsule = dir.join("nested/stage_world.entc");

    let (tx, rx) = std::sync::mpsc::channel();
    let addr = entelechy_protocol::listen(
        "127.0.0.1:0",
        tx,
        entelechy_protocol::websocket::Origins::default(),
    )
    .expect("listen attached stage server");
    let server_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_flag = Arc::clone(&server_stop);
    let server_thread = std::thread::spawn(move || {
        let base = Arc::new(entelechy_session::Disk::default());
        let kept = Arc::new(entelechy_session::Kept::new(base));
        let stage = PathBuf::from("__stage_capsule_test__/scene.esn");
        kept.write(
            &stage,
            b"kernel stage.void@1 {\n requires { field.write; }\n output result: Image;\n compute { return vec4(0.0, 0.0, 0.0, 1.0); }\n}\nnode p: stage.void@1 { domain = vec2(4, 4); }\noutput result <- p.result;\n",
        )
        .unwrap();
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut session = entelechy_session::Session::open_in(kept, &stage, None, runtime);
        session.sync();
        while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(incoming) => {
                    let _ = entelechy_protocol::answer(&mut session, incoming);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let mut mcp = McpProc::spawn(&[]);
    mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp.notify("notifications/initialized");

    let kg = mcp.call_tool(
        "capsule",
        json!({ "action": "keygen", "out": key_path.to_str().unwrap() }),
    );
    assert!(kg.get("isError").is_none(), "keygen failed: {kg}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "MCP keygen must write 0600 keyfile");
    }

    let attached = mcp.call_tool("attach", json!({ "address": addr.to_string() }));
    assert!(
        attached.get("isError").is_none(),
        "attach failed: {attached}"
    );

    let composed = mcp.call_tool(
        "compose",
        json!({
            "documents": [
                {
                    "path": "kernels/glow.ent",
                    "text": "kernel stage.glow@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.2, 0.8, 0.95, 1.0); }\n}\n"
                },
                {
                    "text": "use \"kernels/glow.ent\";\nnode pic: stage.glow@1 { domain = vec2(8, 8); }\noutput result <- pic.result;\n"
                }
            ]
        }),
    );
    assert!(
        composed.get("isError").is_none(),
        "compose failed: {composed}"
    );

    let packed = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
            "out": out_capsule.to_str().unwrap(),
            "title": "Attached Stage Glow",
            "include_sources": true,
            "include_proofs": true,
        }),
    );
    assert!(
        packed.get("isError").is_none(),
        "attached capsule pack failed: {packed}"
    );
    let sc = &packed["structuredContent"];
    assert_eq!(sc["verified"], true);
    assert_eq!(sc["zero_trust"], true);
    assert_eq!(sc["capsule"]["title"], "Attached Stage Glow");
    assert_eq!(sc["capsule"]["forkable"], true);
    assert_eq!(sc["capsule"]["source_count"], 2);
    assert!(out_capsule.is_file());
    let v1_hash = sc["capsule"]["world_hash"].as_str().unwrap().to_owned();

    // Hot-swap law on the attached session and re-fold WITHOUT `out` or `parent`:
    // it must atomically overwrite `out_capsule` and chain `parent_world_hash = v1_hash`!
    let pub_v2 = mcp.call_tool(
        "publish",
        json!({
            "source": "kernel stage.glow@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.95, 0.35, 0.15, 1.0); }\n}"
        }),
    );
    assert!(
        pub_v2.get("isError").is_none(),
        "attached publish failed: {pub_v2}"
    );
    let packed_v2 = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
        }),
    );
    assert!(
        packed_v2.get("isError").is_none(),
        "attached re-fold pack failed: {packed_v2}"
    );
    let sc2 = &packed_v2["structuredContent"];
    assert_eq!(sc2["verified"], true);
    assert_eq!(sc2["out"], out_capsule.to_str().unwrap());
    assert_eq!(sc2["capsule"]["title"], "Attached Stage Glow");
    assert_eq!(sc2["capsule"]["parent_world_hash"], v1_hash);
    assert_ne!(sc2["capsule"]["world_hash"], v1_hash);

    let ver = mcp.call_tool("verify", json!({ "target": out_capsule.to_str().unwrap() }));
    assert!(ver.get("isError").is_none(), "verify failed: {ver}");
    assert_eq!(ver["structuredContent"]["verified"], true);
    assert_eq!(ver["structuredContent"]["parent_world_hash"], v1_hash);

    mcp.finish();
    server_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = server_thread.join();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pure_memory_new_and_multi_universe_direct_capsule_pack() {
    use entelechy_session::Store;
    use std::sync::Arc;

    let dir = temp_dir("mcp-ram-multiverse-entc");
    let key_path = dir.join("creator.pqkey");

    let mut mcp = McpProc::spawn(&[]);
    mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp.notify("notifications/initialized");

    let kg = mcp.call_tool(
        "capsule",
        json!({ "action": "keygen", "out": key_path.to_str().unwrap() }),
    );
    assert!(kg.get("isError").is_none(), "keygen failed: {kg}");

    // 1. Boot a pure-memory local headless session via `new` WITHOUT `dir`.
    let created = mcp.call_tool(
        "new",
        json!({
            "kind": "picture",
            "name": "seed",
            "backend": "cpu",
            "window": [32, 32],
        }),
    );
    assert!(
        created.get("isError").is_none(),
        "pure-memory new failed: {created}"
    );
    let created_sc = &created["structuredContent"];
    assert_eq!(created_sc["mode"], "memory");
    assert_eq!(created_sc["name"], "seed");
    assert_eq!(created_sc["scene"], "mem://seed/scene.esn");

    let st_main = mcp.call_tool("status", json!({}));
    assert_eq!(st_main["structuredContent"]["storage"], "memory");
    assert_eq!(
        st_main["structuredContent"]["scene"],
        "mem://seed/scene.esn"
    );

    // Spawning a universe with a broken sibling `.ent` must fail fast with an honest `mem://` URI.
    let bad_spawn = mcp.call_tool(
        "universe",
        json!({
            "action": "spawn",
            "name": "broken_mem",
            "text": "use \"kernels/bad.ent\";\nnode pic: broken.k@1 { domain = vec2(8, 8); }\noutput result <- pic.result;\n",
            "documents": [{
                "path": "kernels/bad.ent",
                "text": "kernel broken.k@1 { requires { nonexistent.cap; } output result: Image; compute { return vec4(1.0); } }\n",
            }],
        }),
    );
    assert_eq!(bad_spawn["isError"], true);
    assert!(
        bad_spawn
            .to_string()
            .contains("mem://broken_mem/kernels/bad.ent"),
        "expected honest mem:// path in spawn error: {bad_spawn}"
    );

    // 2. Spawn 3 independent pure-RAM universes with sibling `.ent` files and zero disk source files.
    let specs: [(&str, &str, [f64; 3]); 3] = [
        ("u_red", "Crimson RAM World", [0.9, 0.1, 0.1]),
        ("u_green", "Emerald RAM World", [0.1, 0.85, 0.2]),
        ("u_blue", "Cobalt RAM World", [0.1, 0.25, 0.95]),
    ];
    for (branch, _title, [r, g, b]) in &specs {
        let k_src = format!(
            "kernel {branch}.paint@1 {{\n    requires {{ field.write; }}\n    output result: Image;\n    compute {{ return vec4({r:.2}, {g:.2}, {b:.2}, 1.0); }}\n}}\n"
        );
        let s_src = format!(
            "use \"kernels/paint.ent\";\nnode pic: {branch}.paint@1 {{ domain = vec2(8, 8); }}\noutput result <- pic.result;\n"
        );
        let spawned = mcp.call_tool(
            "universe",
            json!({
                "action": "spawn",
                "name": branch,
                "text": s_src,
                "documents": [{ "path": "kernels/paint.ent", "text": k_src }],
                "stage": true,
            }),
        );
        assert!(
            spawned.get("isError").is_none(),
            "spawn {branch} failed: {spawned}"
        );
    }

    // Hot-swap `u_blue` live in RAM without moving HEAD from `main`.
    let pub_blue = mcp.call_tool(
        "publish",
        json!({
            "universe": "u_blue",
            "source": "kernel u_blue.paint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.05, 0.40, 0.98, 1.0); }\n}"
        }),
    );
    assert!(
        pub_blue.get("isError").is_none(),
        "publish u_blue failed: {pub_blue}"
    );

    // Verify each universe evaluates and renders its own distinct pixel colors & reports storage=memory.
    let expected_rgb: [(&str, [f64; 3]); 3] = [
        ("u_red", [0.9, 0.1, 0.1]),
        ("u_green", [0.1, 0.85, 0.2]),
        ("u_blue", [0.05, 0.40, 0.98]),
    ];
    for (branch, [er, eg, eb]) in expected_rgb {
        let st = mcp.call_tool("status", json!({ "universe": branch }));
        assert_eq!(st["structuredContent"]["storage"], "memory");
        assert_eq!(
            st["structuredContent"]["scene"],
            format!("mem://{branch}/scene.esn")
        );
        let ev = mcp.call_tool("evaluate", json!({ "universe": branch }));
        assert!(
            ev.get("isError").is_none(),
            "evaluate {branch} failed: {ev}"
        );
        let px = mcp.call_tool(
            "read",
            json!({ "universe": branch, "output": "result", "from": 0, "count": 1 }),
        );
        assert!(px.get("isError").is_none(), "read {branch} failed: {px}");
        let rgba = px["structuredContent"]["values"][0].as_array().unwrap();
        assert!(
            (rgba[0].as_f64().unwrap() - er).abs() < 0.02,
            "{branch}: {rgba:?}"
        );
        assert!(
            (rgba[1].as_f64().unwrap() - eg).abs() < 0.02,
            "{branch}: {rgba:?}"
        );
        assert!(
            (rgba[2].as_f64().unwrap() - eb).abs() < 0.02,
            "{branch}: {rgba:?}"
        );
    }

    // Combining `scene` and `universe` on `capsule(pack)` must be rejected cleanly.
    let bad_combo = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "scene": "scene.esn",
            "universe": "u_red",
            "key": key_path.to_str().unwrap(),
        }),
    );
    assert_eq!(bad_combo["isError"], true);

    // 3. Pack all 3 universes directly from RAM into signed `.entc` capsules without moving HEAD!
    let mut hashes = std::collections::BTreeSet::new();
    for (branch, title, _) in &specs {
        let out_path = dir.join(format!("{branch}.entc"));
        let packed = mcp.call_tool(
            "capsule",
            json!({
                "action": "pack",
                "universe": branch,
                "key": key_path.to_str().unwrap(),
                "out": out_path.to_str().unwrap(),
                "title": title,
                "include_sources": true,
                "include_proofs": true,
            }),
        );
        assert!(
            packed.get("isError").is_none(),
            "pack {branch} failed: {packed}"
        );
        let sc = &packed["structuredContent"];
        assert_eq!(sc["ok"], true);
        assert_eq!(sc["verified"], true);
        assert_eq!(sc["zero_trust"], true);
        assert_eq!(sc["universe"], *branch);
        assert_eq!(sc["capsule"]["title"], *title);
        assert_eq!(sc["capsule"]["forkable"], true);
        assert_eq!(sc["capsule"]["source_count"], 2);
        assert!(out_path.is_file());
        hashes.insert(sc["capsule"]["world_hash"].as_str().unwrap().to_owned());

        let ver = mcp.call_tool("verify", json!({ "target": out_path.to_str().unwrap() }));
        assert!(
            ver.get("isError").is_none(),
            "verify {branch} failed: {ver}"
        );
        assert_eq!(ver["structuredContent"]["verified"], true);
    }
    assert_eq!(
        hashes.len(),
        3,
        "each packed universe must have a distinct world_hash"
    );

    // Verify the folded hot-swap landed inside `u_blue.entc` sources!
    let blue_bytes = std::fs::read(dir.join("u_blue.entc")).unwrap();
    let blue_verified = entelechy_session::capsule::Capsule::verify(&blue_bytes).unwrap();
    assert!(
        blue_verified
            .sources
            .iter()
            .any(|(p, t)| p == "kernels/paint.ent" && t.contains("0.05, 0.40, 0.98")),
        "expected hot-swapped u_blue kernel folded into u_blue.entc sources"
    );

    // HEAD must still be `main`, untouched by branch packing.
    let u_st = mcp.call_tool("universe", json!({ "action": "status" }));
    assert_eq!(u_st["structuredContent"]["head"]["branch"], "main");
    assert_eq!(
        u_st["structuredContent"]["branches"]
            .as_object()
            .unwrap()
            .len(),
        4
    );

    // Confirm zero `.esn`/`.ent` source files exist in `dir` — only `.pqkey` and `.entc` artifacts!
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        assert!(
            ext == "pqkey" || ext == "entc",
            "unexpected non-capsule file on disk: {}",
            path.display()
        );
    }

    // 4. Also verify `capsule(pack, universe: ...)` works in `Target::Attached` mode!
    let (tx, rx) = std::sync::mpsc::channel();
    let addr = entelechy_protocol::listen(
        "127.0.0.1:0",
        tx,
        entelechy_protocol::websocket::Origins::default(),
    )
    .expect("listen attached multiverse server");
    let server_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_flag = Arc::clone(&server_stop);
    let server_thread = std::thread::spawn(move || {
        let base = Arc::new(entelechy_session::Disk::default());
        let kept = Arc::new(entelechy_session::Kept::new(base));
        let stage = PathBuf::from("__stage__/scene.esn");
        kept.write(
            &stage,
            b"kernel stage.seed@1 {\n requires { field.write; }\n output result: Image;\n compute { return vec4(0.1, 0.1, 0.1, 1.0); }\n}\nnode p: stage.seed@1 { domain = vec2(4, 4); }\noutput result <- p.result;\n",
        )
        .unwrap();
        let runtime = entelechy_session::Warm::open("cpu", entelechy_session::Limits::default())
            .unwrap()
            .runtime();
        let mut session = entelechy_session::Session::open_in(kept, &stage, None, runtime);
        session.sync();
        while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(incoming) => {
                    let _ = entelechy_protocol::answer(&mut session, incoming);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let attached = mcp.call_tool("attach", json!({ "address": addr.to_string() }));
    assert!(
        attached.get("isError").is_none(),
        "attach failed: {attached}"
    );
    let att_spawn = mcp.call_tool(
        "universe",
        json!({
            "action": "spawn",
            "name": "att_gold",
            "text": "kernel att.gold@1 {\n requires { field.write; }\n output result: Image;\n compute { return vec4(1.0, 0.8, 0.2, 1.0); }\n}\nnode g: att.gold@1 { domain = vec2(8, 8); }\noutput result <- g.result;\n",
        }),
    );
    assert!(
        att_spawn.get("isError").is_none(),
        "attached spawn failed: {att_spawn}"
    );
    let att_out = dir.join("att_gold.entc");
    let att_pack = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "universe": "att_gold",
            "key": key_path.to_str().unwrap(),
            "out": att_out.to_str().unwrap(),
            "title": "Attached Gold",
        }),
    );
    assert!(
        att_pack.get("isError").is_none(),
        "attached branch pack failed: {att_pack}"
    );
    assert_eq!(att_pack["structuredContent"]["verified"], true);
    assert_eq!(att_pack["structuredContent"]["universe"], "att_gold");
    assert_eq!(
        att_pack["structuredContent"]["capsule"]["title"],
        "Attached Gold"
    );
    assert!(att_out.is_file());

    // Attached `new` without `dir` must refuse with a clear hint.
    let att_new_no_dir = mcp.call_tool("new", json!({ "kind": "picture" }));
    assert_eq!(att_new_no_dir["isError"], true);

    mcp.finish();
    server_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = server_thread.join();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn converged_18_tool_surface_closed_loop_with_default_headless_window() {
    let dir = temp_dir("converged-18");
    let proj_dir = dir.join("orb");
    let key_path = dir.join("creator.pqkey");
    let cap_path = dir.join("orb.entc");

    let mut mcp = McpProc::spawn(&[]);
    let _ = mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
    );
    mcp.notify("notifications/initialized");

    // 1. `stage(new)` without `window` must initialize a default headless window
    //    so `domain = window();` scenes render on the very first `frame({})` call!
    let created = mcp.call_tool(
        "stage",
        json!({
            "action": "new",
            "dir": proj_dir.to_str().unwrap(),
            "kind": "picture",
            "backend": "cpu",
        }),
    );
    assert!(
        created.get("isError").is_none(),
        "stage(new) failed: {created}"
    );
    let scene_path = proj_dir.join("scene.esn");

    // 2. Turn-1 `frame({})` renders native 512x512 PNG + visual_diff immediately.
    let f1 = mcp.call_tool("frame", json!({}));
    assert!(f1.get("isError").is_none(), "turn-1 frame failed: {f1}");
    assert_eq!(f1["structuredContent"]["width"], 512);
    assert_eq!(f1["structuredContent"]["height"], 512);
    assert_eq!(f1["structuredContent"]["visual_diff"]["first"], true);
    assert_eq!(f1["content"][1]["type"], "image");

    // 3. `frame({ headless: true, params })` applies params atomically without PNG
    //    and keeps evaluation compact (no placements).
    let f2 = mcp.call_tool(
        "frame",
        json!({ "headless": true, "params": { "rate": 1.25 }, "time": 0.5 }),
    );
    assert!(f2.get("isError").is_none(), "headless frame failed: {f2}");
    assert_eq!(f2["structuredContent"]["params"]["rate"], 1.25);
    assert!(f2["structuredContent"].get("placements").is_none());
    assert_eq!(f2["content"].as_array().unwrap().len(), 1);

    // 4. `inspect({})` auto-infers `graph`; `node` infers `read`; `at` infers `trace`.
    let g = mcp.call_tool("inspect", json!({}));
    assert!(g.get("isError").is_none(), "inspect({{}}) failed: {g}");
    assert!(g["structuredContent"]["outputs"].is_array());

    let rd = mcp.call_tool("inspect", json!({ "node": "picture", "format": "summary" }));
    assert!(rd.get("isError").is_none(), "inspect(read) failed: {rd}");
    assert!(rd["structuredContent"]["summary"].is_array());

    let tr = mcp.call_tool("inspect", json!({ "node": "picture", "at": [0, 0] }));
    assert!(tr.get("isError").is_none(), "inspect(trace) failed: {tr}");
    assert_eq!(tr["structuredContent"]["node"], "picture");

    // 5. `compose({ source })` auto-infers `publish` live hot-swap; single-string `check` works too.
    let swapped = mcp.call_tool(
        "compose",
        json!({
            "source": r#"kernel orb.draw@1 {
    requires { field.write; time.read; }
    param rate: Float = 0.35;
    output result: Image;
    compute {
        return vec4(saturate(rate * 0.5), 0.25, 0.75, 1.0);
    }
}
"#
        }),
    );
    assert!(
        swapped.get("isError").is_none(),
        "compose(source) failed: {swapped}"
    );
    let chk = mcp.call_tool("compose", json!({ "check": scene_path.to_str().unwrap() }));
    assert_eq!(chk["structuredContent"]["ok"], true);

    // 6. `solve` auto-infers `grad` when `wrt` is given, and `solve` when `constraints` is given.
    let grad = mcp.call_tool(
        "solve",
        json!({ "output": "result", "field": "r", "at": [0, 0], "wrt": ["rate"] }),
    );
    assert!(grad.get("isError").is_none(), "solve(grad) failed: {grad}");
    assert!(
        (grad["structuredContent"]["params"]["rate"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-4,
        "unexpected d(r)/d(rate): {grad}"
    );

    let eq = mcp.call_tool(
        "solve",
        json!({ "constraints": ["2 * x == 10"], "pins": {} }),
    );
    assert!(
        eq.get("isError").is_none(),
        "solve(constraints) failed: {eq}"
    );
    assert!((eq["structuredContent"]["values"]["x"].as_f64().unwrap() - 5.0).abs() < 1e-9);

    // 7. `capsule` now covers `keygen`, `pack`, and `verify` under one tool.
    let kg = mcp.call_tool(
        "capsule",
        json!({ "action": "keygen", "out": key_path.to_str().unwrap() }),
    );
    assert!(kg.get("isError").is_none(), "capsule(keygen) failed: {kg}");
    let pk = mcp.call_tool(
        "capsule",
        json!({
            "action": "pack",
            "key": key_path.to_str().unwrap(),
            "out": cap_path.to_str().unwrap(),
            "title": "Converged Orb",
        }),
    );
    assert!(pk.get("isError").is_none(), "capsule(pack) failed: {pk}");
    let vf = mcp.call_tool(
        "capsule",
        json!({ "action": "verify", "target": cap_path.to_str().unwrap() }),
    );
    assert!(vf.get("isError").is_none(), "capsule(verify) failed: {vf}");
    assert_eq!(vf["structuredContent"]["verified"], true);

    // 8. `stage(detach)` returns cleanly to idle.
    let det = mcp.call_tool("stage", json!({ "action": "detach" }));
    assert!(det.get("isError").is_none(), "stage(detach) failed: {det}");
    assert_eq!(det["structuredContent"]["mode"], "idle");

    mcp.finish();
    let _ = std::fs::remove_dir_all(&dir);
}
