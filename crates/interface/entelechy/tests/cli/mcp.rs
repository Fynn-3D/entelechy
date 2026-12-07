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

    // tools/list includes both local workflow tools and Creation Protocol ops.
    let tools_reply = mcp.request("tools/list", json!({}));
    let tools = tools_reply["result"]["tools"].as_array().expect("tools");
    for required in [
        "open", "attach", "detach", "frame", "check", "inspect", "publish", "compose", "evaluate",
        "read", "trace", "help", "catalog",
    ] {
        assert!(
            tools.iter().any(|t| t["name"] == required),
            "missing tool `{required}`"
        );
    }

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
    assert_eq!(opened["structuredContent"]["status"]["loaded"], true);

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
