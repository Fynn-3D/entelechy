use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value as Json, json};

/// Conway's Life: a seed, a step fed back to itself, a picture of it.
const LIFE_SCENE: &str = r#"// seed -> life (fed back to itself) -> show
use "kernels/";

node seed: life.seed@1 {
    domain = vec2(160, 120);
    noise = 0.3;
}

node life: life.step@1 {
    previous <~ life.result from seed.result;
    brush = 2.0;
}

node show: life.show@1 {
    cells <- life.result;
}

output result <- show.result;
"#;

/// The cells are a Grid<Cell>, not an image; only `show` makes pixels.
const LIFE_KERNELS: &str = r#"struct Cell { alive: Bool; age: Int; }
type Cells = Grid<Cell>;

/// Initial cells: a blinker at a fixed spot plus deterministic noise.
kernel life.seed@1 {
    requires { field.write; }
    param noise: Float = 0.3;
    param blinker: Vec2 = vec2(10.0, 10.0);
    output result: Cells;

    fn hash(p: Vec2) -> Float {
        // Sin-free so the CPU and GPU agree on every cell.
        let q = fract(p * vec2(0.1031, 0.1030));
        let d = dot(q, vec2(q.y, q.x) + vec2(33.33, 33.33));
        let r = q + vec2(d, d);
        return fract((r.x + r.y) * (r.x - r.y + 1.0));
    }

    compute {
        let c = coord();
        let in_blinker = c.y == blinker.y && c.x >= blinker.x && c.x <= blinker.x + 2.0;
        let alive = in_blinker || hash(c) < noise;
        return Cell { alive: alive, age: 0 };
    }
}

/// One generation. `previous` is this node's own output from the last frame.
/// Hold the pointer to paint live cells; hold C to clear.
kernel life.step@1 {
    requires { field.read; field.write; input.read; }
    input previous: Cells;
    param brush: Float = 2.0;
    output result: Cells;

    fn alive_at(x: Float, y: Float) -> Int {
        return if at(previous, vec2(x, y)).alive { 1 } else { 0 };
    }

    compute {
        let c = coord();
        let me = sample(previous);
        let n = alive_at(c.x - 1.0, c.y - 1.0) + alive_at(c.x, c.y - 1.0) + alive_at(c.x + 1.0, c.y - 1.0)
              + alive_at(c.x - 1.0, c.y) + alive_at(c.x + 1.0, c.y)
              + alive_at(c.x - 1.0, c.y + 1.0) + alive_at(c.x, c.y + 1.0) + alive_at(c.x + 1.0, c.y + 1.0);
        let survives = me.alive && (n == 2 || n == 3);
        let born = !me.alive && n == 3;
        let painted = pointer_down() && length(c - pointer()) <= brush;
        let alive = (survives || born || painted) && !key(67);
        let age = if alive { min(me.age + 1, 60) } else { 0 };
        return Cell { alive: alive, age: age };
    }
}

/// Colors cells by age: fresh cells glow, old cells settle.
kernel life.show@1 {
    requires { field.read; field.write; }
    input cells: Cells;
    output result: Image;
    compute {
        let cell = sample(cells);
        let dead = vec3(0.07, 0.09, 0.14);
        let fresh = vec3(1.0, 0.85, 0.45);
        let old = vec3(0.55, 0.75, 0.95);
        let color = if cell.alive { mix(fresh, old, clamp(float(cell.age) / 20.0, 0.0, 1.0)) } else { dead };
        return vec4(color.x, color.y, color.z, 1.0);
    }
}
"#;

/// The Life scene in its own directory, one per `name`.
fn scratch_in(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(dir.join("kernels/life.ent"), LIFE_KERNELS).unwrap();
    std::fs::write(dir.join("scene.esn"), LIFE_SCENE).unwrap();
    dir
}

/// Sends requests one per line and returns the responses in order.
fn talk(scene: &Path, requests: &[Json]) -> Vec<Json> {
    talk_with(scene, &[], requests)
}

/// [`talk`] to a session started with `flags` after the scene.
fn talk_with(scene: &Path, flags: &[&str], requests: &[Json]) -> Vec<Json> {
    talk_in(scene, flags, &[], requests)
}

/// [`talk_with`], the session's environment holding `environment` too.
fn talk_in(
    scene: &Path,
    flags: &[&str],
    environment: &[(&str, &Path)],
    requests: &[Json],
) -> Vec<Json> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .arg("serve")
        .arg(scene)
        .args(flags)
        .envs(environment.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    // The child's stderr, drained as it comes and kept for a diagnosis.
    let mut stderr = child.stderr.take().unwrap();
    let said = std::thread::spawn(move || {
        let mut said = String::new();
        let _ = std::io::Read::read_to_string(&mut stderr, &mut said);
        said
    });
    let mut lines = stdout.lines();
    let mut responses = Vec::new();
    for request in requests {
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
        // A missing answer is the child gone: report how, with its stderr.
        let Some(line) = lines.next() else {
            drop(stdin);
            let status = child.wait().unwrap();
            let said = said.join().unwrap_or_default();
            panic!(
                "`entelechy serve` answered nothing to {request}: it exited with {status}, having said:\n{said}"
            );
        };
        let line = line.unwrap();
        responses.push(serde_json::from_str(&line).unwrap());
    }
    drop(stdin);
    child.wait().unwrap();
    let _ = said.join();
    responses
}

const BRIGHT_SHOW: &str = "kernel life.show@1 { requires { field.read; field.write; } input cells: Image; output result: Image; compute { let c = sample(cells); return if c.r > 0.5 { vec4(1.0, 1.0, 1.0, 1.0) } else { vec4(0.0, 0.0, 0.0, 1.0) }; } }";

/// Requests sent all at once and then the end of input are all answered,
/// in order: a `publish` still being prepared when input ends, and what
/// was queued behind it, a `quit` included.
#[test]
fn requests_piped_at_once_are_all_answered_before_the_end() {
    let dir = scratch_in("-piped");
    let scene = dir.join("scene.esn");
    let batch = |requests: &[Json]| -> Vec<Json> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(&scene)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        for request in requests {
            writeln!(stdin, "{request}").unwrap();
        }
        drop(stdin);
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let publish = json!({ "id": 1, "op": "publish", "source": BRIGHT_SHOW, "expect": "any" });
    let answers = batch(&[
        publish.clone(),
        json!({ "id": 2, "op": "status" }),
        json!({ "id": 3, "op": "quit" }),
    ]);
    let ids: Vec<&Json> = answers.iter().map(|answer| &answer["id"]).collect();
    assert_eq!(ids, [&json!(1), &json!(2), &json!(3)], "{answers:?}");
    assert_eq!(answers[0]["ok"]["id"], "life.show@1", "{answers:?}");
    let answers = batch(&[publish]);
    assert_eq!(answers.len(), 1, "{answers:?}");
    assert_eq!(answers[0]["ok"]["id"], "life.show@1", "{answers:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// An `if` two hundred deep in an arm of an `if` is read once.
#[test]
fn a_kernel_too_deep_to_compile_is_refused_and_the_session_lives_on() {
    let dir = scratch_in("-deep");
    let scene = dir.join("scene.esn");
    let kernel = |body: String| {
        format!(
            "kernel deep.k@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {body} }} }}"
        )
    };
    let chained = kernel(format!(
        "return element(){};",
        (0..20_000)
            .map(|k| format!(" + {}", k % 7))
            .collect::<String>()
    ));
    let nested = kernel(format!(
        "return {}element(){};",
        "(".repeat(60_000),
        ")".repeat(60_000)
    ));
    let branches = 100;
    let ifs = kernel(format!(
        "let x = element(); return {}x{};",
        (0..branches)
            .map(|k| format!("if x > {k} {{ "))
            .collect::<String>(),
        " } else { 0 }".repeat(branches)
    ));
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "publish", "source": chained }),
            json!({ "id": 2, "op": "publish", "source": nested }),
            json!({ "id": 3, "op": "publish", "source": ifs }),
            json!({ "id": 4, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 5, "op": "status" }),
            json!({ "id": 6, "op": "quit" }),
        ],
    );
    for index in [0, 1] {
        let message = responses[index]["error"]["message"]
            .as_str()
            .unwrap_or_default();
        assert!(message.contains("deep"), "{}", responses[index]);
    }
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    assert!(responses[3].get("error").is_none(), "{}", responses[3]);
    assert_eq!(responses[4]["ok"]["nodes"], 3, "{}", responses[4]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_agent_can_inspect_prepare_publish_evaluate_and_read() {
    let dir = scratch_in("-inspect");
    let scene = dir.join("scene.esn");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "status" }),
            json!({ "id": 2, "op": "kernels" }),
            json!({ "id": 3, "op": "graph" }),
            json!({ "id": 4, "op": "prepare", "source": "kernel x.y@1 {\n  requires { field.write; }\n  output result: Image;\n  compute { return nope; }\n}" }),
            json!({ "id": 5, "op": "publish", "source": BRIGHT_SHOW, "expect": 999 }),
            json!({ "id": 6, "op": "kernel", "kernel": "life.show@1" }),
            json!({ "id": 7, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 8, "op": "read", "format": "rgba32f" }),
            json!({ "id": 9, "op": "param", "name": "nothing", "value": [1, 2] }),
            json!({ "id": 10, "op": "compose", "text": "node broken: {" }),
            json!({ "id": 11, "op": "evaluate", "time": 0.1, "pointer": [40.0, 40.0], "down": true, "keys": [65] }),
            json!({ "id": 12, "op": "retire", "id": "life.show@1" }),
            json!({ "id": 13, "op": "evaluate", "time": 0.2 }),
            json!({ "id": 14, "op": "nonsense" }),
            json!({ "id": 15, "op": "quit" }),
        ],
    );
    let ok = |index: usize| -> &Json {
        let response = &responses[index];
        assert!(response.get("error").is_none(), "{response}");
        &response["ok"]
    };
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(ok(0)["backend"], "jit");
    assert_eq!(ok(0)["nodes"], 3);

    let kernels = ok(1)["kernels"].as_array().unwrap();
    let step = kernels.iter().find(|k| k["id"] == "life.step@1").unwrap();
    assert_eq!(step["inputs"][0]["name"], "previous");
    assert_eq!(step["inputs"][0]["type"], "Grid<Cell>");
    assert_eq!(step["outputs"][0]["type"], "Grid<Cell>");
    assert_eq!(step["params"][0]["name"], "brush");
    assert_eq!(step["params"][0]["default"], 2.0);
    assert!(
        step["requires"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "input.read")
    );

    let graph = ok(2);
    assert_eq!(graph["nodes"][1]["id"], "life");
    assert_eq!(graph["nodes"][1]["inputs"]["previous"]["kind"], "previous");
    assert_eq!(
        graph["nodes"][1]["inputs"]["previous"]["initial"],
        "seed.result"
    );
    assert_eq!(graph["outputs"][0]["source"], "show.result");

    let error = &responses[3]["error"];
    assert_eq!(error["line"], 4);
    assert_eq!(error["column"], 20);
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("`nope` is not defined"),
        "{error}"
    );

    let stale = &responses[4]["error"];
    assert!(
        stale["message"]
            .as_str()
            .unwrap()
            .contains("registry holds"),
        "{stale}"
    );

    let show = ok(5);
    assert_eq!(show["id"], "life.show@1");
    let generation = show["generation"].as_u64().unwrap();
    assert!(show["source"].as_str().unwrap().contains("life.show@1"));

    let report = ok(6);
    assert_eq!(report["executed"].as_array().unwrap().len(), 3);
    assert_eq!(report["committed"][0][0], "life");
    assert_eq!(report["outputs"][0]["width"], 160);

    let read = ok(7);
    assert_eq!(read["format"], "rgba32f");
    let data = read["data"].as_str().unwrap();
    assert_eq!(data.len(), (160 * 120 * 16usize).div_ceil(3) * 4);

    assert!(
        responses[8]["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("`nothing` is not a param the scene declares")),
        "{}",
        responses[8]
    );

    // A refused compose is an error, at its place.
    let refused = &responses[9]["error"];
    assert!(refused["line"].is_number(), "{refused}");
    assert_eq!(refused["written"], false, "{refused}");

    let report = ok(10);
    assert!(
        report["executed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "life"),
        "{report}"
    );

    assert_eq!(ok(11)["retired"], true);
    let error = &responses[12]["error"]["message"];
    assert!(error.as_str().unwrap().contains("life.show@1"), "{error}");
    assert!(
        responses[13]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown op")
    );
    assert_eq!(ok(14)["bye"], true);
    let _ = generation;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fields_come_in_through_write_and_buttons_reach_kernels() {
    // Its own directory, apart from `scratch`.
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-write-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("k.ent"),
        "kernel t.zero@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.0; } }
kernel t.count@1 { requires { field.read; field.write; } input previous: Rows<Float>; output result: Rows<Float>; compute { return sample(previous) + 1.0; } }
kernel t.stir@1 { requires { field.write; input.read; } output result: Rows<Float>; compute { return (if button(1) { 1.0 } else { 0.0 }) + wheel().y * 10.0; } }
struct Pair { a: Float; b: Float; }
fn twice(x: Float) -> Float { return x * 2.0; }",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"k.ent\";
node seed: t.zero@1 { domain = 2; }
node count: t.count@1 { previous <~ count.result from seed.result; }
node stir: t.stir@1 { domain = 1; }
output result <- count.result;
output stirred <- stir.result;
",
    )
    .unwrap();
    let words = |values: &[f32]| {
        entelechy_formats::base64::base64(
            &values
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    };
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "read", "node": "count" , "format": "words" }),
            json!({ "id": 3, "op": "write", "node": "count", "data": words(&[40.0, 50.0]) }),
            json!({ "id": 4, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 5, "op": "read", "node": "count" , "format": "words" }),
            json!({ "id": 6, "op": "write", "node": "seed", "data": words(&[1.0, 2.0]) }),
            json!({ "id": 7, "op": "write", "node": "count", "data": words(&[1.0]) }),
            json!({ "id": 8, "op": "evaluate", "time": 0.2, "buttons": [1], "wheel": [0.0, -1.0] }),
            json!({ "id": 9, "op": "read", "output": "stirred", "format": "words" }),
            // A published Kernel sees the scene's declarations.
            json!({ "id": 10, "op": "publish", "source": "kernel t.pair@1 { requires { field.write; } output result: Rows<Pair>; compute { return Pair { a: twice(1.0), b: 2.0 }; } }" }),
            json!({ "id": 11, "op": "prepare", "source": "struct Own { x: Float; }\nkernel t.own@1 { requires { field.write; } output result: Rows<Own>; compute { return Own { x: 1.0 }; } }" }),
            json!({ "id": 12, "op": "prepare", "source": "kernel t.a@1 { requires { field.write; } output result: Rows<Float>; compute { return 1.0; } }\nkernel t.b@1 { requires { field.write; } output result: Rows<Float>; compute { return 2.0; } }" }),
            json!({ "id": 13, "op": "read", "node": "count", "format": "field" }),
            json!({ "id": 14, "op": "quit" }),
        ],
    );
    let file =
        entelechy_formats::base64::unbase64(responses[12]["ok"]["data"].as_str().unwrap()).unwrap();
    assert!(
        file.starts_with(b"ENTELECHYFIELD 1\nRows 2 1 1 f\n"),
        "{:?}",
        String::from_utf8_lossy(&file[..24])
    );
    let again = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "write", "node": "count", "format": "field", "data": entelechy_formats::base64::base64(&file) }),
            json!({ "id": 3, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 4, "op": "read", "node": "count" , "format": "words" }),
            json!({ "id": 5, "op": "write", "node": "count", "format": "field", "data": entelechy_formats::base64::base64(&entelechy_formats::file::encode(&"f".parse().unwrap(), entelechy_kernel::Domain::Rows(3), &[0, 0, 0])) }),
            json!({ "id": 6, "op": "quit" }),
        ],
    );
    let back: Vec<f32> =
        entelechy_formats::base64::unbase64(again[3]["ok"]["data"].as_str().unwrap())
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
    assert_eq!(
        back,
        vec![43.0, 53.0],
        "the saved count came back and counted on"
    );
    assert!(
        again[4]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("but `count.result` is"),
        "{}",
        again[4]
    );
    let floats = |index: usize| -> Vec<f32> {
        let response = &responses[index];
        assert!(response.get("error").is_none(), "{response}");
        let data = response["ok"]["data"].as_str().unwrap();
        entelechy_formats::base64::unbase64(data)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    };
    assert_eq!(floats(1), vec![1.0, 1.0]);
    assert_eq!(responses[2]["ok"]["words"], 2, "{}", responses[2]);
    assert_eq!(
        floats(4),
        vec![41.0, 51.0],
        "the next frame counts on from what was written"
    );
    let message = |index: usize| {
        responses[index]["error"]["message"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert!(message(5).contains("not state"), "{}", message(5));
    assert!(message(6).contains("holds 2 words"), "{}", message(6));
    assert_eq!(
        floats(8),
        vec![-9.0],
        "the right button and the wheel reached the Kernel"
    );
    assert_eq!(responses[9]["ok"]["id"], "t.pair@1", "{}", responses[9]);
    assert_eq!(responses[10]["ok"]["id"], "t.own@1", "{}", responses[10]);
    assert!(message(11).contains("one kernel"), "{}", message(11));
}

/// A listening server, killed on drop; closing its stdin does not stop it.
struct Server(std::process::Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn the_protocol_serves_sockets_and_a_quit_ends_only_its_connection() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    let dir = scratch_in("-sockets");
    let mut child = Server(
        Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(dir.join("scene.esn"))
            .args(["--listen", "127.0.0.1:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = BufReader::new(child.0.stderr.take().unwrap());
    let port = stderr
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            line.strip_prefix("listening on 127.0.0.1:")
                .map(str::to_owned)
        })
        .expect("the server names its port");
    let talk = |requests: &[Json]| -> Vec<Json> {
        let stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        let mut writer = stream.try_clone().unwrap();
        let mut reader = BufReader::new(stream);
        let mut responses = Vec::new();
        for request in requests {
            writeln!(writer, "{request}").unwrap();
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            responses.push(serde_json::from_str(&line).unwrap());
        }
        let mut rest = String::new();
        reader.read_line(&mut rest).unwrap();
        assert!(rest.is_empty(), "the connection closed after quit: {rest}");
        responses
    };
    let first = talk(&[
        json!({ "id": 1, "op": "status" }),
        json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
        json!({ "id": 3, "op": "quit" }),
    ]);
    assert_eq!(first[0]["ok"]["nodes"], 3, "{}", first[0]);
    assert_eq!(first[1]["ok"]["executed"].as_array().unwrap().len(), 3);
    assert_eq!(first[2]["ok"]["bye"], true);
    // The server outlives a client's quit; a second client is served.
    let second = talk(&[
        json!({ "id": 4, "op": "status" }),
        json!({ "id": 5, "op": "quit" }),
    ]);
    // The scene's three; the rasterizer (plain, cutout, canvas, cutout-canvas),
    // the cover, single-mesh/instanced ray tracing, and plain/textured veil are
    // natives.
    assert_eq!(second[0]["ok"]["kernels"], 3, "{}", second[0]);
    assert_eq!(second[0]["ok"]["natives"], 9, "{}", second[0]);
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({ "id": 6, "op": "quit" })).unwrap();
    drop(stdin);
    assert!(child.0.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_browser_speaks_the_protocol_over_a_websocket() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    let dir = scratch_in("-websocket");
    let mut child = Server(
        Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(dir.join("scene.esn"))
            .args(["--listen", "127.0.0.1:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = BufReader::new(child.0.stderr.take().unwrap());
    let port = stderr
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            line.strip_prefix("listening on 127.0.0.1:")
                .map(str::to_owned)
        })
        .expect("the server names its port");
    // The RFC 6455 handshake, with its example key.
    let mut stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    write!(
        stream,
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut head = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
        head.push_str(&line);
    }
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    assert!(
        head.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
        "{head}"
    );
    // Requests go in masked text frames; answers come unmasked.
    let send = |stream: &mut TcpStream, text: &str| {
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let bytes = text.as_bytes();
        let mut frame = vec![0x81u8];
        if bytes.len() < 126 {
            frame.push(0x80 | bytes.len() as u8);
        } else {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        frame.extend(bytes.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        stream.write_all(&frame).unwrap();
    };
    let receive = |reader: &mut BufReader<TcpStream>| -> (u8, Vec<u8>) {
        let mut head = [0u8; 2];
        reader.read_exact(&mut head).unwrap();
        let mut length = (head[1] & 0x7f) as usize;
        if length == 126 {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).unwrap();
            length = u16::from_be_bytes(ext) as usize;
        } else if length == 127 {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).unwrap();
            length = u64::from_be_bytes(ext) as usize;
        }
        let mut payload = vec![0u8; length];
        reader.read_exact(&mut payload).unwrap();
        (head[0] & 0x0f, payload)
    };
    send(&mut stream, &json!({ "id": 1, "op": "status" }).to_string());
    let (opcode, payload) = receive(&mut reader);
    assert_eq!(opcode, 1);
    let status: Json = serde_json::from_slice(&payload).unwrap();
    assert_eq!(status["id"], 1);
    assert_eq!(status["ok"]["nodes"], 3, "{status}");
    send(
        &mut stream,
        &json!({ "id": 2, "op": "evaluate", "time": 0.0 }).to_string(),
    );
    let (_, payload) = receive(&mut reader);
    let evaluated: Json = serde_json::from_slice(&payload).unwrap();
    assert_eq!(evaluated["ok"]["executed"].as_array().unwrap().len(), 3);
    // A read's answer is longer than a short frame allows.
    send(
        &mut stream,
        &json!({ "id": 3, "op": "read", "format": "ppm" }).to_string(),
    );
    let (_, payload) = receive(&mut reader);
    let read: Json = serde_json::from_slice(&payload).unwrap();
    assert_eq!(read["ok"]["format"], "ppm", "{read}");
    assert!(read["ok"]["data"].as_str().unwrap().len() > 125);
    stream
        .write_all(&[0x89, 0x82, 1, 2, 3, 4, b'h' ^ 1, b'i' ^ 2])
        .unwrap();
    let (opcode, payload) = receive(&mut reader);
    assert_eq!((opcode, payload.as_slice()), (0xA, &b"hi"[..]));
    send(&mut stream, &json!({ "id": 4, "op": "quit" }).to_string());
    let (_, payload) = receive(&mut reader);
    let bye: Json = serde_json::from_slice(&payload).unwrap();
    assert_eq!(bye["ok"]["bye"], true);
    let (opcode, _) = receive(&mut reader);
    assert_eq!(opcode, 0x8, "a close frame follows the quit");
    let mut plain = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    write!(plain, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
    let mut answer = String::new();
    plain.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 426"), "{answer}");
    assert!(answer.contains("creation protocol"), "{answer}");
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({ "id": 6, "op": "quit" })).unwrap();
    drop(stdin);
    assert!(child.0.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_peer_claiming_an_endless_request_is_refused_and_the_server_lives() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    let dir = scratch_in("-endless");
    let mut child = Server(
        Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(dir.join("scene.esn"))
            .args(["--listen", "127.0.0.1:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = BufReader::new(child.0.stderr.take().unwrap());
    let port = stderr
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            line.strip_prefix("listening on 127.0.0.1:")
                .map(str::to_owned)
        })
        .expect("the server names its port");
    let mut stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    write!(
        stream,
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    // A text frame that says it carries 2^63 bytes.
    let mut frame = vec![0x81u8, 0x80 | 127];
    frame.extend_from_slice(&(u64::MAX >> 1).to_be_bytes());
    frame.extend_from_slice(&[1, 2, 3, 4]);
    stream.write_all(&frame).unwrap();
    let mut answer = Vec::new();
    reader.read_to_end(&mut answer).unwrap();
    let answer = String::from_utf8_lossy(&answer);
    assert!(answer.contains("at most"), "{answer}");
    let stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);
    writeln!(writer, "{}", json!({ "id": 1, "op": "status" })).unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let status: Json = serde_json::from_str(&line).unwrap();
    assert_eq!(status["ok"]["nodes"], 3, "{status}");
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({ "id": 2, "op": "quit" })).unwrap();
    drop(stdin);
    assert!(child.0.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_peer_that_never_reads_its_answers_is_held_back_and_others_are_served() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    let dir = scratch_in("-unread");
    let mut child = Server(
        Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(dir.join("scene.esn"))
            .args(["--listen", "127.0.0.1:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = BufReader::new(child.0.stderr.take().unwrap());
    let port = stderr
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            line.strip_prefix("listening on 127.0.0.1:")
                .map(str::to_owned)
        })
        .expect("the server names its port");
    // 32 MB of requests, sent as fast as they are taken, none of their
    // answers read.
    let request = format!("{}\n", json!({ "id": 1, "op": "nonsense" }));
    let all = request.repeat((32 << 20) / request.len());
    let mut greedy = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    greedy.set_nonblocking(true).unwrap();
    let mut sent = 0;
    let mut still = std::time::Instant::now();
    while sent < all.len() && still.elapsed() < std::time::Duration::from_secs(2) {
        let end = (sent + 65_536).min(all.len());
        match greedy.write(&all.as_bytes()[sent..end]) {
            Ok(n) => {
                sent += n;
                still = std::time::Instant::now();
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => panic!("{error}"),
        }
    }
    assert!(sent < all.len(), "all {sent} bytes were taken");
    // Another peer is answered meanwhile.
    let stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);
    writeln!(writer, "{}", json!({ "id": 2, "op": "status" })).unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let status: Json = serde_json::from_str(&line).unwrap();
    assert_eq!(status["ok"]["nodes"], 3, "{status}");
    drop(greedy);
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({ "id": 3, "op": "quit" })).unwrap();
    drop(stdin);
    assert!(child.0.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_headless_session_takes_a_window_for_window_shaped_scenes() {
    let dir = scratch_in("-window");
    std::fs::write(
        dir.join("window.esn"),
        "node fill: kernel { requires { field.write; input.read; } output result: Image; domain = window(); compute { let w = window(); return vec4(w.x / 100.0, scale(), 0.0, 1.0); } }
output result <- fill.result;
",
    )
    .unwrap();
    let responses = talk(
        &dir.join("window.esn"),
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1, "window": [8, 4], "scale": 2 }),
            json!({ "id": 3, "op": "read", "format": "rgba32f" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.2, "window": [6, 3] }),
            json!({ "id": 5, "op": "evaluate", "time": 0.3 }),
        ],
    );
    let no_window = |at: usize| {
        responses[at]["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("no window"))
    };
    assert!(no_window(0), "{}", responses[0]);
    assert_eq!(responses[1]["ok"]["outputs"][0]["width"], 8);
    assert_eq!(responses[1]["ok"]["outputs"][0]["height"], 4);
    let bytes = {
        let data = responses[2]["ok"]["data"].as_str().unwrap();
        entelechy_formats::base64::unbase64(data).unwrap()
    };
    let first = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let second = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    assert_eq!(
        (first, second),
        (0.08, 2.0),
        "window() and scale() reach the Kernel"
    );
    // Each evaluation names its window; one that names none has none.
    assert_eq!(responses[3]["ok"]["outputs"][0]["width"], 6);
    assert!(no_window(4), "{}", responses[4]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A machine's step, with a struct binding and a branch it does not take,
/// and a window-sized picture.
const MACHINE_SCENE: &str = "node machine: kernel t.step@1 {
    requires { field.write; }
    output result: Rows<Int>;
    struct Draw { row: Int; hit: Int; }
    domain = 2;
    compute {
        let pc = 512 + element() * 2;
        let drawn = Draw { row: pc, hit: 1 };
        let next = if pc < 0 { let back = pc - 1; back } else { drawn.row + drawn.hit };
        return next;
    }
}
node view: kernel { requires { field.write; input.read; } output result: Image; domain = window(); compute { return vec4(0.5, 0.25, 0.0, 1.0); } }
output result <- view.result;
";

#[test]
fn a_trace_follows_the_version_running_not_the_one_its_document_wrote() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-trace-published-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("k.ent"),
        "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { let a = float(element()); return a * 2.0; } }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"k.ent\";\nnode n: t.k@1 { domain = 4; }\noutput result <- n.result;\n",
    )
    .unwrap();
    // A source published apart replaces the document's Kernel: the trace
    // computes what runs.
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate" }),
            json!({ "id": 2, "op": "trace", "node": "n", "element": 3 }),
            json!({ "id": 3, "op": "publish", "expect": "any", "source": "kernel t.k@1 { requires { field.write; } output result: Rows<Float>; compute { let b = float(element()) + 100.0; return b * 3.0; } }" }),
            json!({ "id": 4, "op": "evaluate" }),
            json!({ "id": 5, "op": "trace", "node": "n", "element": 3 }),
        ],
    );
    assert_eq!(
        responses[1]["ok"]["results"][0]["value"], 6.0,
        "{}",
        responses[1]
    );
    let after = &responses[4]["ok"];
    assert_eq!(after["results"][0]["value"], 309.0, "{after}");
    assert!(
        after["bindings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["name"] == "b"),
        "the published source's own values: {after}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A trace that names no context runs under the last frame's: its time
/// and window, as a Player's frame saw them; one that names any runs
/// under the request's.
#[test]
fn a_trace_without_context_sees_the_last_frame() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-trace-last-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("k.ent"),
        "kernel t.k@1 { requires { field.write; time.read; input.read; } output result: Rows<Float>; compute { let t = time(); let w = window().x; return t + w; } }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"k.ent\";\nnode n: t.k@1 { domain = 4; }\noutput result <- n.result;\n",
    )
    .unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 2.5, "window": [64, 32] }),
            json!({ "id": 2, "op": "trace", "node": "n", "element": 0 }),
            json!({ "id": 3, "op": "trace", "node": "n", "element": 0, "time": 1.0 }),
        ],
    );
    assert_eq!(
        responses[1]["ok"]["results"][0]["value"], 66.5,
        "{}",
        responses[1]
    );
    assert_eq!(
        responses[2]["ok"]["results"][0]["value"], 1.0,
        "{}",
        responses[2]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A trace names its values' structs by the module it ran: the document's
/// unoptimized one, whose struct table the running module need not share
/// (here it leaves out `Spare`, which nothing uses, and so numbers the
/// others apart).
#[test]
fn a_trace_names_structs_by_the_module_it_ran() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-trace-structs-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("k.ent"),
        "struct Spare { a: Int; }\n\
         struct Folded { a: Float; b: Float; c: Float; }\n\
         struct Pair { x: Int; y: Int; }\n\
         kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute {\n\
             let folded = Folded { a: 1.0, b: 2.0, c: 3.0 };\n\
             let pair = Pair { x: element(), y: int(folded.c) };\n\
             return pair.x + pair.y;\n\
         } }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"k.ent\";\nnode n: t.k@1 { domain = 4; }\noutput result <- n.result;\n",
    )
    .unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate" }),
            json!({ "id": 2, "op": "trace", "node": "n", "element": 2 }),
        ],
    );
    let trace = &responses[1]["ok"];
    let bindings = trace["bindings"].as_array().unwrap();
    let binding = |name: &str| bindings.iter().find(|b| b["name"] == name).unwrap().clone();
    assert_eq!(binding("folded")["type"], "Folded", "{trace}");
    assert_eq!(binding("folded")["value"]["c"], 3.0, "{trace}");
    assert_eq!(binding("pair")["type"], "Pair", "{trace}");
    assert_eq!(
        binding("pair")["value"],
        json!({ "x": 2, "y": 3 }),
        "{trace}"
    );
    assert_eq!(trace["results"][0]["value"], 5, "{trace}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_trace_shows_one_element_of_a_node_and_reports_carry_timings() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-trace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(&scene, MACHINE_SCENE).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0, "window": [128, 64] }),
            json!({ "id": 2, "op": "trace", "node": "machine", "element": 0, "window": [128, 64] }),
            json!({ "id": 3, "op": "trace", "node": "view", "at": [4, 4], "window": [128, 64] }),
            json!({ "id": 4, "op": "trace", "node": "nowhere", "element": 0 }),
            json!({ "id": 5, "op": "trace", "node": "machine" }),
            // Element 2^32 is past the end, not element 0 again.
            json!({ "id": 6, "op": "trace", "node": "machine", "element": 4_294_967_296u64, "window": [128, 64] }),
        ],
    );
    let timings = responses[0]["ok"]["timings"].as_array().unwrap();
    assert!(
        timings
            .iter()
            .any(|t| t["node"] == "view" && t["millis"].is_number()),
        "{timings:?}"
    );
    // Nothing reads `machine`, so the frame does not run it; a trace runs
    // it all the same.
    assert!(
        !responses[0]["ok"]["executed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "machine"),
        "{}",
        responses[0]
    );
    let trace = &responses[1]["ok"];
    assert_eq!(trace["kernel"], "t.step@1");
    assert_eq!(trace["at"], json!([0, 0, 0]));
    let bindings = trace["bindings"].as_array().unwrap();
    let pc = bindings.iter().find(|b| b["name"] == "pc").unwrap();
    assert_eq!(pc["type"], "Int");
    assert!(pc["value"].as_i64().unwrap() >= 512, "{pc}");
    assert!(
        bindings
            .iter()
            .any(|b| b["name"] == "drawn" && b["type"] == "Draw" && b["value"].is_object())
    );
    assert!(
        bindings.iter().any(|b| b["ran"] == false),
        "a branch not taken is marked"
    );
    assert!(
        trace["calls"].is_array() && trace["calls_truncated"] == false,
        "{trace}"
    );
    assert_eq!(trace["results"][0]["type"], "Int");
    let view = &responses[2]["ok"];
    assert_eq!(view["at"], json!([4, 4, 0]));
    assert!(
        view["results"][0]["value"].as_array().unwrap().len() == 4,
        "{view}"
    );
    assert!(
        responses[3]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("nowhere")
    );
    assert!(
        responses[4]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("element")
    );
    assert!(responses[5]["error"].is_object(), "{}", responses[5]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A failed element comes with where its operation is written, in the
/// error of an evaluation and in the trace of the failing node.
#[test]
fn a_failed_element_is_placed_in_its_document() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-fault-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "node k: kernel {
    requires { field.write; }
    output result: Rows<Int>;
    fn grow(x: Int) -> Int { let big = x * 1000000; return big * 1000; }
    compute { let v = grow(element() + 1); return v; }
    domain = 8;
}
output result <- k.result;
",
    )
    .unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate" }),
            json!({ "id": 2, "op": "trace", "node": "k", "element": 2 }),
        ],
    );
    let error = &responses[0]["error"];
    assert_eq!(error["node"], "k", "{error}");
    assert_eq!(
        (error["line"].clone(), error["column"].clone()),
        (json!(4), json!(60))
    );
    assert!(
        error["path"].as_str().unwrap().ends_with("scene.esn"),
        "{error}"
    );
    let fault = &responses[1]["ok"]["fault"];
    assert!(
        fault["message"].as_str().unwrap().contains("overflow"),
        "{fault}"
    );
    assert_eq!(fault["function"], "grow");
    assert_eq!(
        (fault["line"].clone(), fault["column"].clone()),
        (json!(4), json!(60))
    );
    assert!(
        fault["bindings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["name"] == "big" && b["value"] == 3_000_000 && b["ran"] == true),
        "{fault}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `help` answers the whole reference, every section of it, or every item
/// of a name in full.
#[test]
fn help_answers_the_reference_or_a_name() {
    let dir = scratch_in("-help");
    let responses = talk(
        &dir.join("scene.esn"),
        &[
            json!({ "id": 1, "op": "help" }),
            json!({ "id": 2, "op": "help", "name": "mix" }),
            json!({ "id": 3, "op": "help", "name": "mixx" }),
            json!({ "id": 4, "op": "help", "name": "each" }),
            json!({ "id": 5, "op": "help", "name": "window" }),
            json!({ "id": 6, "op": "help", "name": "publish" }),
            json!({ "id": 7, "op": "help", "name": "value" }),
        ],
    );
    let reference = responses[0]["ok"]["reference"].as_str().unwrap();
    for section in [
        "types",
        "builtins",
        "kernel",
        "scene",
        "authority",
        "packages",
        "protocol",
        "wire",
        "replay",
    ] {
        assert!(
            reference.contains(&format!("\n## {section}: ")),
            "{section}"
        );
    }
    assert!(responses[0]["ok"]["versions"]["language"].is_u64());
    let mix = &responses[1]["ok"]["found"][0];
    assert_eq!(mix["kind"], "math");
    assert!(
        mix["signatures"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "mix(a: Vec3, b: Vec3, t: Float) -> Vec3")
    );
    assert_eq!(
        responses[2]["error"]["similar"][0], "mix",
        "{}",
        responses[2]
    );
    let each = &responses[3]["ok"]["found"][0];
    assert_eq!(each["section"], "kernel");
    assert_eq!(each["shape"], "[each n { body }]");
    let window: Vec<&str> = responses[4]["ok"]["found"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["section"].as_str().unwrap())
        .collect();
    assert_eq!(window, ["builtins", "scene", "replay"]);
    let publish = &responses[5]["ok"]["found"][0];
    assert_eq!(publish["fields"][0]["name"], "source");
    assert_eq!(publish["fields"][1]["name"], "sources");
    assert_eq!(publish["fields"][0]["required"], false);
    let value = &responses[6]["ok"]["found"][0];
    assert_eq!(
        (&value["section"], &value["kind"]),
        (&json!("scene"), &json!("domain"))
    );
}

/// `read` shows a picture as PNG and sums up any other Field; numbers come
/// from `from` and `count`, at most 4096 at once.
#[test]
fn read_shows_a_picture_and_sums_up_any_other_field() {
    let dir = scratch_in("-read");
    let scene = dir.join("scene.esn");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "read" }),
            json!({ "id": 3, "op": "read", "node": "life" }),
            json!({ "id": 4, "op": "read", "node": "life", "from": 160, "count": 3 }),
            json!({ "id": 5, "op": "read", "node": "life", "count": 5000 }),
            json!({ "id": 6, "op": "read", "node": "life", "format": "ppm" }),
            json!({ "id": 7, "op": "read", "node": "life", "from": 0, "format": "words" }),
        ],
    );
    // A row of Vec4s is numbers, not a picture one pixel high.
    let original = std::fs::read_to_string(&scene).unwrap();
    let rows = format!(
        "{original}\nnode r: kernel {{ requires {{ field.write; }} domain = 4; output result: Rows<Vec4>; compute {{ return vec4(1.0, 2.0, 3.0, 4.0); }} }}\nstruct Mark {{ pos: Vec2; hp: Int; }}\nnode m: kernel {{ requires {{ field.write; }} domain = 2; output result: Rows<Mark>; compute {{ return Mark {{ pos: vec2(1.0, 2.0), hp: 3 }}; }} }}\n"
    );
    let row = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": rows }),
            json!({ "id": 2, "op": "pin", "node": "r" }),
            json!({ "id": 3, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 4, "op": "read", "node": "r" }),
            json!({ "id": 5, "op": "pin", "node": "m" }),
            json!({ "id": 6, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 7, "op": "read", "node": "m", "from": 0, "count": 1 }),
        ],
    );
    let answers = row;
    let row = &answers[3]["ok"];
    assert_eq!(row["format"], "summary", "{answers:?}");
    assert_eq!(row["summary"][3]["max"], 4.0, "{row}");
    // Each number of an element is named, in the order the values come.
    assert_eq!(row["fields"], json!(["x", "y", "z", "w"]), "{row}");
    let mark = &answers[6]["ok"];
    assert_eq!(
        mark["fields"],
        json!(["pos.x", "pos.y", "hp"]),
        "{answers:?}"
    );
    assert_eq!(mark["values"], json!([[1.0, 2.0, 3]]), "{mark}");
    let picture = &responses[1]["ok"];
    assert_eq!(picture["format"], "png");
    assert_eq!(
        (&picture["width"], &picture["height"]),
        (&json!(160), &json!(120))
    );
    let png = entelechy_formats::base64::unbase64(picture["data"].as_str().unwrap()).unwrap();
    assert!(png.starts_with(b"\x89PNG"));
    let summed = &responses[2]["ok"];
    assert_eq!(summed["format"], "summary", "{summed}");
    assert_eq!(summed["count"], 160 * 120);
    assert!(summed.get("data").is_none());
    let alive = &summed["summary"][0];
    assert_eq!(
        (&alive["min"], &alive["max"]),
        (&json!(0.0), &json!(1.0)),
        "{summed}"
    );
    let share = alive["mean"].as_f64().unwrap();
    assert!(share > 0.0 && share < 1.0, "{summed}");
    let values = responses[3]["ok"]["values"].as_array().unwrap();
    assert_eq!(values.len(), 3);
    assert!(
        values
            .iter()
            .all(|cell| cell[0].is_boolean() && cell[1].is_i64()),
        "a Cell is its alive and its age: {values:?}"
    );
    assert_eq!(responses[3]["ok"]["fields"], json!(["alive", "age"]));
    for (at, words) in [
        (4, "1 to 4096"),
        (5, "a picture's encoding"),
        (6, "name one"),
    ] {
        let message = responses[at]["error"]["message"]
            .as_str()
            .unwrap_or_default();
        assert!(message.contains(words), "{at}: {}", responses[at]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// A picture whose every pixel differs from its neighbors, so an effect
/// on it can be measured.
const PICTURE_KERNEL: &str = "kernel picture.draw@1 {
    requires { field.write; }
    output result: Image;
    compute {
        let c = coord() + 0.5;
        let u = c / domain();
        return vec4(0.9 * u.x, 0.55 * u.y, 0.25 + 0.5 * u.x * u.y, 1.0);
    }
}
";

/// The scene the agent starts from, or the one it composes with its
/// effect at `strength`.
fn picture_scene(strength: Option<&str>) -> String {
    match strength {
        None => "use \"kernels/\";\nnode picture: picture.draw@1 { domain = vec2(8, 6); }\noutput result <- picture.result;\n".to_owned(),
        Some(strength) => format!(
            "use \"kernels/\";\nnode picture: picture.draw@1 {{ domain = vec2(8, 6); }}\nnode scan: scanline.effect@1 {{ source <- picture.result; strength = {strength}; }}\noutput result <- scan.result;\n"
        ),
    }
}

/// The agent's effect, its odd rows chosen by `dark`.
fn scanline_effect(dark: &str) -> String {
    format!(
        "// Scanlines: every other row of the picture darkened by `strength`.\nkernel scanline.effect@1 {{\n    requires {{ field.read; field.write; }}\n    input source: Image;\n    param strength: Float = 0.5;\n    output result: Image;\n    compute {{\n        let c = sample(source);\n        let dark = {dark};\n        return if dark {{ vec4(c.rgb * (1.0 - strength), c.a) }} else {{ c }};\n    }}\n}}\n"
    )
}

/// An agent reads a running scene, has a Kernel refused, repairs it,
/// publishes it and composes it into the scene, and reads the effect.
#[test]
fn an_agent_creates_a_capability_while_the_scene_runs() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-agent-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(dir.join("kernels/picture.ent"), PICTURE_KERNEL).unwrap();
    std::fs::write(dir.join("scene.esn"), picture_scene(None)).unwrap();
    let effect = scanline_effect("icoord().y % 2 == 1");
    let requests = vec![
        json!({ "id": 1, "op": "status" }),
        json!({ "id": 2, "op": "kernels" }),
        json!({ "id": 3, "op": "help", "name": "coord" }),
        json!({ "id": 4, "op": "evaluate", "time": 0.0 }),
        json!({ "id": 5, "op": "read", "format": "rgba32f" }),
        json!({ "id": 6, "op": "prepare", "source": scanline_effect("coord().y & 1 == 1") }),
        json!({ "id": 7, "op": "help", "name": "icoord" }),
        json!({ "id": 8, "op": "prepare", "source": effect }),
        json!({ "id": 9, "op": "publish", "source": effect, "expect": "absent" }),
        json!({ "id": 10, "op": "document" }),
        json!({ "id": 11, "op": "compose", "text": picture_scene(Some("0.5")) }),
        json!({ "id": 12, "op": "evaluate", "time": 0.0 }),
        json!({ "id": 13, "op": "read", "format": "rgba32f" }),
        json!({ "id": 14, "op": "compose", "text": picture_scene(Some("0.8")) }),
        json!({ "id": 15, "op": "evaluate", "time": 0.0 }),
        json!({ "id": 16, "op": "read", "format": "rgba32f" }),
        json!({ "id": 17, "op": "kernel", "kernel": "scanline.effect@1" }),
        json!({ "id": 18, "op": "quit" }),
    ];
    let responses = talk(&dir.join("scene.esn"), &requests);
    let ok = |index: usize| -> &Json {
        assert!(
            responses[index].get("ok").is_some(),
            "request {} failed: {}",
            requests[index]["id"],
            responses[index]
        );
        &responses[index]["ok"]
    };
    assert_eq!(ok(0)["nodes"], 1);
    assert!(
        ok(1)["kernels"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k["id"] == "picture.draw@1")
    );
    assert_eq!(ok(2)["name"], "coord");
    // The first proposal is refused at the expression: a Float `&` an Int
    // on line 9.
    let error = &responses[5]["error"];
    assert_eq!(
        error["message"],
        "cannot apply `&` to Float and Int; convert: `int(..)` the float"
    );
    assert_eq!(
        (error["line"].as_u64(), error["column"].as_u64()),
        (Some(9), Some(20))
    );
    assert_eq!(ok(7)["id"], "scanline.effect@1");
    assert_eq!(ok(7)["current"], Json::Null);
    assert_eq!(ok(8)["id"], "scanline.effect@1");
    assert!(ok(8)["generation"].as_u64().unwrap() >= 1);
    for index in [10, 13] {
        let events = ok(index)["events"].as_array().unwrap();
        assert!(
            events.iter().any(|e| e["kind"] == "scene_loaded")
                && !events.iter().any(|e| e["kind"] == "scene_rejected"),
            "{}",
            responses[index]
        );
    }
    // Even rows unchanged; odd rows darkened by 0.5, then 0.8.
    let pixels = |index: usize| -> (usize, usize, Vec<f32>) {
        let image = ok(index);
        let bytes = entelechy_formats::base64::unbase64(image["data"].as_str().unwrap()).unwrap();
        let floats = bytes
            .chunks(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (
            image["width"].as_u64().unwrap() as usize,
            image["height"].as_u64().unwrap() as usize,
            floats,
        )
    };
    let (w, h, before) = pixels(4);
    let (_, _, half) = pixels(12);
    let (_, _, strong) = pixels(15);
    assert_eq!((w, h), (8, 6));
    for y in 0..h {
        for x in 0..w {
            for k in 0..3 {
                let at = (y * w + x) * 4 + k;
                let (dim_half, dim_strong): (f32, f32) =
                    if y % 2 == 1 { (0.5, 0.2) } else { (1.0, 1.0) };
                assert!(
                    (half[at] - before[at] * dim_half).abs() < 1e-5,
                    "({x}, {y})"
                );
                assert!(
                    (strong[at] - before[at] * dim_strong).abs() < 1e-5,
                    "({x}, {y})"
                );
            }
        }
    }
    assert!(
        ok(16)["source"]
            .as_str()
            .unwrap()
            .contains("icoord().y % 2 == 1")
    );
    assert_eq!(ok(17)["bye"], true);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A tally: one row of state that counts the evaluations.
const TALLY_KERNELS: &str = "struct Tally { count: Int; }

kernel tally.zero@1 {
    requires { field.write; }
    output result: Rows<Tally>;
    compute { return Tally { count: 0 }; }
}

kernel tally.step@1 {
    requires { field.read; field.write; }
    input previous: Rows<Tally>;
    output result: Rows<Tally>;
    compute {
        let t = sample(previous);
        return Tally { count: t.count + 1 };
    }
}
";

/// The tally's scene, its state carried by `migrate` when given.
fn tally_scene(migrate: &str) -> String {
    format!(
        "use \"kernels/\";\n\nnode seed: tally.zero@1 {{ domain = 1; }}\nnode count: tally.step@1 {{ previous <~ count.result from seed.result{migrate}; }}\n\noutput result <- count.result;\n"
    )
}

/// With a migration the tally goes on; without one, the old layout
/// returns and the tally restarts.
#[test]
fn an_agent_changes_a_running_states_layout_and_the_state_is_carried_over() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-migrate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(dir.join("kernels/tally.ent"), TALLY_KERNELS).unwrap();
    std::fs::write(dir.join("scene.esn"), tally_scene("")).unwrap();
    let upgrade = "kernel tally.upgrade@1 {
    requires { field.read; field.write; }
    struct Old { count: Int; }
    struct Tally { count: Int; doubled: Int; }
    input old: Rows<Old>;
    output result: Rows<Tally>;
    compute {
        let o = sample(old);
        return Tally { count: o.count, doubled: o.count * 2 };
    }
}
";
    let doubled = "kernel tally.step@1 {
    requires { field.read; field.write; }
    struct Tally { count: Int; doubled: Int; }
    input previous: Rows<Tally>;
    output result: Rows<Tally>;
    compute {
        let t = sample(previous);
        return Tally { count: t.count + 1, doubled: (t.count + 1) * 2 };
    }
}
";
    let single = "kernel tally.step@1 {
    requires { field.read; field.write; }
    struct Tally { count: Int; }
    input previous: Rows<Tally>;
    output result: Rows<Tally>;
    compute {
        let t = sample(previous);
        return Tally { count: t.count + 1 };
    }
}
";
    let read = |id: u32| json!({ "id": id, "op": "read", "node": "count", "format": "words" });
    let evaluate = |id: u32, time: f64| json!({ "id": id, "op": "evaluate", "time": time });
    let requests = vec![
        json!({ "id": 1, "op": "status" }),
        evaluate(2, 0.0),
        evaluate(3, 0.1),
        evaluate(4, 0.2),
        read(5),
        json!({ "id": 6, "op": "publish", "source": upgrade, "expect": "absent" }),
        json!({ "id": 7, "op": "publish", "source": doubled, "expect": "any" }),
        json!({ "id": 8, "op": "document" }),
        json!({ "id": 9, "op": "compose", "text": tally_scene(" migrate tally.upgrade@1") }),
        evaluate(10, 0.3),
        read(11),
        evaluate(12, 0.4),
        read(13),
        json!({ "id": 14, "op": "compose", "text": tally_scene("") }),
        json!({ "id": 15, "op": "publish", "source": single, "expect": "any" }),
        evaluate(16, 0.5),
        read(17),
        json!({ "id": 18, "op": "quit" }),
    ];
    let responses = talk(&dir.join("scene.esn"), &requests);
    let ok = |index: usize| -> &Json {
        assert!(
            responses[index].get("ok").is_some(),
            "request {} failed: {}",
            requests[index]["id"],
            responses[index]
        );
        &responses[index]["ok"]
    };
    let state = |index: usize| -> Vec<i32> {
        entelechy_formats::base64::unbase64(ok(index)["data"].as_str().unwrap())
            .unwrap()
            .chunks(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    assert_eq!(state(4), vec![3], "three evaluations counted");
    assert_eq!(ok(5)["id"], "tally.upgrade@1");
    assert_eq!(ok(6)["id"], "tally.step@1");
    assert_eq!(
        ok(9)["migrated"],
        json!([{ "node": "count", "port": "previous", "kernel": "tally.upgrade@1" }])
    );
    assert_eq!(ok(9)["reset"], json!([]));
    assert_eq!(
        state(10),
        vec![4, 8],
        "the count went on, the double from it"
    );
    assert_eq!(ok(11)["migrated"], json!([]));
    assert_eq!(state(12), vec![5, 10]);
    assert_eq!(ok(15)["migrated"], json!([]));
    let reset = ok(15)["reset"].as_array().unwrap();
    assert_eq!(reset.len(), 1, "{}", responses[15]);
    assert_eq!(reset[0]["node"], "count");
    let reason = reset[0]["reason"].as_str().unwrap();
    assert!(
        reason.contains("an element of") && reason.contains("integer"),
        "{reason}"
    );
    assert_eq!(state(16), vec![1]);
    assert_eq!(ok(17)["bye"], true);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `pin` refuses a name that is not a node, a placed graph's nodes named
/// by their place.
#[test]
fn a_name_that_is_not_a_node_is_refused_by_the_op_that_takes_it() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-names-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("level.esn"),
        "input mesh: Rows<Int>;
node vertices: kernel { requires { field.read; field.write; } input mesh: Rows<Int> <- mesh; output result: Rows<Int>; domain = count(mesh) * 2; compute { return at(mesh, element() / 2); } }
output vertices <- vertices.result;
",
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "node torus: kernel { requires { field.write; } output result: Rows<Int>; domain = 3; compute { return element(); } }
node subdivided: graph \"level.esn\" { mesh <- torus.result; }
output result <- subdivided.vertices;
",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "pin", "node": "vertices" }),
            json!({ "id": 2, "op": "pin", "node": "subdivided.vertice" }),
            json!({ "id": 3, "op": "pin", "node": "subdivided.vertices" }),
            json!({ "id": 4, "op": "unpin", "node": "nowhere" }),
            json!({ "id": 5, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 6, "op": "read", "node": "verticez" }),
            json!({ "id": 7, "op": "read", "node": "subdivided.vertices" }),
            json!({ "id": 8, "op": "quit" }),
        ],
    );
    let message = |at: usize| -> String {
        responses[at]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };
    assert!(
        message(0).contains("`vertices` is not a node of this scene"),
        "{}",
        message(0)
    );
    assert!(
        message(1).contains("did you mean `subdivided.vertices`?"),
        "{}",
        message(1)
    );
    assert!(responses[2]["ok"].is_object(), "{:?}", responses[2]);
    assert!(message(3).contains("not a node"), "{}", message(3));
    assert!(message(5).contains("not a node"), "{}", message(5));
    assert!(responses[6]["ok"].is_object(), "{:?}", responses[6]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_matrix_or_a_struct_parameter_crosses_the_protocol_as_arrays() {
    // A JSON value takes the shape of the parameter it is given to, or is
    // refused with that shape.
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-shapes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("draw.ent"),
        "struct Style { ground: Vec3; edge: Vec3; width: Float; }
kernel t.draw@1 {
    requires { field.write; }
    param lens: Mat4 = mat4(vec4(2.2, 0.0, 0.0, 0.0), vec4(0.0, 2.2, 0.0, 0.0), vec4(0.0, 0.0, 1.0, -1.0), vec4(0.0, 0.0, 0.0, 0.0));
    param style: Style = Style { ground: vec3(0.06, 0.07, 0.1), edge: vec3(1.0, 0.95, 0.8), width: 1.0 };
    output result: Image;
    compute {
        let p = lens * vec4(coord().x, coord().y, 1.0, 1.0);
        let color = if p.x > style.width { style.edge } else { style.ground };
        return vec4(color, 1.0);
    }
}
",
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "use \"draw.ent\";
param lens: Mat4 = mat4(vec4(2.2, 0.0, 0.0, 0.0), vec4(0.0, 2.2, 0.0, 0.0), vec4(0.0, 0.0, 1.0, -1.0), vec4(0.0, 0.0, 0.0, 0.0));
param style: Style = Style { ground: vec3(0.06, 0.07, 0.1), edge: vec3(1.0, 0.95, 0.8), width: 1.0 };
node draw: t.draw@1 { domain = vec2(4, 4); lens = lens; style = style; }
output result <- draw.result;
",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    let replies = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "param", "name": "lens", "value": [[3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 1, -1], [0, 0, 0, 0]] }),
            json!({ "id": 2, "op": "param", "name": "style", "value": [[0.9, 0.9, 0.9], [0.8, 0.1, 0.1], 2] }),
            json!({ "id": 3, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 4, "op": "param", "name": "lens", "value": [1, 2, 3] }),
            json!({ "id": 5, "op": "graph" }),
        ],
    );
    assert_eq!(
        replies[0]["ok"]["value"],
        json!([
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 0.0, 0.0]
        ])
    );
    assert!(replies[1].get("ok").is_some(), "{}", replies[1]);
    assert!(replies[2].get("ok").is_some(), "{}", replies[2]);
    let message = replies[3]["error"].to_string();
    assert!(
        message.contains("param `lens` is of type Mat4"),
        "{message}"
    );
    let params = replies[4]["ok"]["params"].as_array().unwrap();
    let style = params.iter().find(|p| p["name"] == "style").unwrap();
    assert_eq!(style["type"], "Style");
    assert_eq!(style["value"][2], json!(2.0));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A text that would be rejected never reaches the disk; with `expect`, a
/// writer holding an older version is refused.
#[test]
fn compose_checks_before_it_writes_and_against_the_version_read() {
    let dir = scratch_in("-compose");
    let scene = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene).unwrap();
    let inline_broken = original.replace(
        "node show: life.show@1 {",
        "node bad: kernel { requires { field.write; } output result: Image; compute { return nope; } }\nnode show: life.show@1 {",
    );
    let grown = original.replace("brush = 2.0;", "brush = 3.0;");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "document" }),
            json!({ "id": 2, "op": "compose", "text": "node broken: {" }),
            json!({ "id": 3, "op": "compose", "text": inline_broken }),
            json!({ "id": 4, "op": "compose", "text": grown, "expect": "0000000000000000" }),
            json!({ "id": 5, "op": "document" }),
            json!({ "id": 6, "op": "evaluate", "time": 0.0 }),
        ],
    );
    let version = responses[0]["ok"]["version"].as_str().unwrap().to_owned();
    assert_eq!(responses[0]["ok"]["text"], original);
    for (index, what) in [(1, "syntax"), (2, "an inline Kernel")] {
        let answer = &responses[index]["error"];
        assert!(
            answer["message"].is_string(),
            "{what}: {}",
            responses[index]
        );
        assert_eq!(answer["version"], version, "{what}");
        assert_eq!(answer["written"], false, "{what}");
        assert_eq!(answer["path"], scene.display().to_string(), "{what}");
    }
    assert!(
        responses[2]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("`nope` is not defined"),
        "{}",
        responses[2]
    );
    let stale = &responses[3]["error"];
    assert!(
        stale["message"]
            .as_str()
            .unwrap()
            .contains("changed since it was read"),
        "{stale}"
    );
    assert_eq!(stale["version"], version);
    assert_eq!(responses[4]["ok"]["text"], original);
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), original);
    assert!(responses[5].get("error").is_none(), "{}", responses[5]);

    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": grown, "expect": version }),
            json!({ "id": 2, "op": "document" }),
        ],
    );
    let taken = &responses[0]["ok"];
    assert!(
        taken["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "scene_loaded"),
        "{taken}"
    );
    assert_ne!(taken["version"], json!(version));
    assert_eq!(taken["written"], true);
    assert_eq!(taken["path"], scene.display().to_string());
    assert_eq!(responses[1]["ok"]["version"], taken["version"]);
    assert_eq!(responses[1]["ok"]["text"], grown);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `compose` writes the scene's other documents too: by `path`, or several
/// at once under `documents`, all checked together, all written or none;
/// only `.ent` and `.esn` files under the scene's directory, each one the
/// scene uses or places, none in a package directory; `document` reads
/// them by `path`.
#[test]
fn compose_writes_the_scenes_documents_together_or_none() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-documents-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("shelf/kept.entpkg/kernels")).unwrap();
    std::fs::write(
        dir.join("shelf/kept.entpkg/package.esn"),
        "package kept@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("shelf/kept.entpkg/kernels/kept.ent"),
        "fn kept() -> Float { return 1.0; }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    let start = "node k: kernel { requires { field.write; } output result: Rows<Float>; domain = 3; compute { return 1.0; } }\noutput result <- k.result;\n";
    std::fs::write(&scene, start).unwrap();
    let twice = |by: &str| {
        format!(
            "kernel a.twice@1 {{ requires {{ field.read; field.write; }} input xs: Rows<Float>; output result: Rows<Float>; compute {{ return sample(xs) * {by}; }} }}\n"
        )
    };
    let largest = |answer: &Json| answer["ok"]["summary"][0]["max"].as_f64();
    let responses = talk_in(
        &scene,
        &[],
        &[("ENTELECHY_PACKAGES", &dir.join("shelf"))],
        &[
            // A new document, and the scene using it, at once.
            json!({ "id": 1, "op": "compose", "documents": [
                { "path": "kernels/a.ent", "text": twice("2.0") },
                { "edits": [
                    { "use": "kernels/a.ent", "text": "use \"kernels/a.ent\";" },
                    { "node": "t", "text": "node t: a.twice@1 { xs <- k.result; }" },
                    { "output": "result", "text": "output result <- t.result;" },
                ] },
            ] }),
            json!({ "id": 2, "op": "evaluate" }),
            json!({ "id": 3, "op": "read", "format": "summary" }),
            json!({ "id": 4, "op": "document", "path": "kernels/a.ent" }),
        ],
    );
    let written = &responses[0]["ok"];
    assert_eq!(written["written"], true, "{}", responses[0]);
    let named: Vec<&str> = written["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["path"].as_str().unwrap())
        .collect();
    assert!(
        named.len() == 2
            && std::path::Path::new(named[0]).ends_with("kernels/a.ent")
            && std::path::Path::new(named[1]).ends_with("scene.esn"),
        "{named:?}"
    );
    assert_eq!(largest(&responses[2]), Some(2.0), "{}", responses[2]);
    let read = &responses[3]["ok"];
    assert_eq!(read["text"], twice("2.0"), "{}", responses[3]);
    assert_eq!(read["version"], written["documents"][0]["version"]);
    let version = read["version"].as_str().unwrap().to_owned();

    let stale = version.clone();
    let responses = talk_in(
        &scene,
        &[],
        &[("ENTELECHY_PACKAGES", &dir.join("shelf"))],
        &[
            // Edited by `path`, answered once its Kernel runs.
            json!({ "id": 1, "op": "compose", "path": "kernels/a.ent", "expect": version, "edits": [
                { "kernel": "a.twice@1", "text": twice("3.0").trim() },
            ] }),
            json!({ "id": 2, "op": "evaluate" }),
            json!({ "id": 3, "op": "read", "format": "summary" }),
            // A fault is said in its document, which stays as it was.
            json!({ "id": 4, "op": "compose", "path": "kernels/a.ent", "text": twice("2.0").replace("sample(xs)", "sample(nope)") }),
            // A new document the scene does not use; one outside its
            // directory; one not a document; one in a package directory.
            json!({ "id": 5, "op": "compose", "path": "kernels/b.ent", "text": "fn b() -> Float { return 1.0; }\n" }),
            json!({ "id": 6, "op": "compose", "path": "../outside.ent", "text": "fn o() -> Float { return 1.0; }\n" }),
            json!({ "id": 7, "op": "compose", "path": "notes.txt", "text": "notes" }),
            json!({ "id": 8, "op": "compose", "path": "shelf/kept.entpkg/kernels/kept.ent", "text": "fn kept() -> Float { return 2.0; }\n" }),
            // All or none: a right document beside a wrong scene.
            json!({ "id": 9, "op": "compose", "documents": [
                { "path": "kernels/a.ent", "text": twice("5.0") },
                { "edits": [{ "node": "t", "text": "node t: a.twice@1 { xs <- missing.result; }" }] },
            ] }),
            json!({ "id": 10, "op": "compose", "path": "kernels/a.ent", "expect": stale, "text": twice("6.0") }),
            json!({ "id": 11, "op": "compose", "text": start, "documents": [] }),
            // A fault a node says where it is written is the scene's, at that line.
            json!({ "id": 13, "op": "compose", "documents": [
                { "path": "kernels/e.ent", "text": "kernel e.one@1 { requires { field.write; } output result: Rows<Float>; compute { return 1.0; } }\n" },
                { "path": "kernels/a.ent", "text": format!("use \"e.ent\";\n{}", twice("3.0")) },
                { "edits": [{ "node": "k", "text": "node k: e.one@1 { domain = 3; }" }] },
            ] }),
            // A new document whose own use reaches nothing is refused for that, not as unused.
            json!({ "id": 12, "op": "compose", "documents": [
                { "path": "kernels/c.ent", "text": "use \"nowhere.ent\";\nfn c() -> Float { return 1.0; }\n" },
                { "edits": [{ "use": "kernels/c.ent", "text": "use \"kernels/c.ent\";" }] },
            ] }),
        ],
    );
    assert_eq!(responses[0]["ok"]["written"], true, "{}", responses[0]);
    assert_eq!(
        largest(&responses[2]),
        Some(3.0),
        "the edit runs once compose answers: {}",
        responses[2]
    );
    let fault = &responses[3]["error"];
    assert!(
        std::path::Path::new(fault["path"].as_str().unwrap_or_default()).ends_with("kernels/a.ent"),
        "{fault}"
    );
    assert!(
        fault["message"]
            .as_str()
            .unwrap_or_default()
            .contains("`nope` is not an input"),
        "{fault}"
    );
    assert_eq!(fault["line"], 1, "{fault}");
    assert_eq!(fault["written"], false, "{fault}");
    for (index, says) in [
        (4, "neither uses nor places it"),
        (5, "outside the scene's directory"),
        (6, "is not a document"),
        (7, "in the package directory"),
        (8, "refers to unknown source `missing.result`"),
        (9, "changed since it was read"),
        (10, "they stand in each"),
        (11, "which the scene does not publish"),
        (12, "nowhere.ent"),
    ] {
        let answer = &responses[index]["error"];
        assert!(
            answer["message"]
                .as_str()
                .unwrap_or_default()
                .contains(says),
            "{index}: {}",
            responses[index]
        );
    }
    assert!(
        responses[8]["error"]["path"]
            .as_str()
            .unwrap_or_default()
            .ends_with("scene.esn"),
        "{}",
        responses[8]
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("kernels/a.ent")).unwrap(),
        twice("3.0")
    );
    assert!(!dir.join("kernels/b.ent").exists());
    assert!(!dir.join("kernels/c.ent").exists());
    let placed = &responses[11]["error"];
    assert!(
        placed["path"]
            .as_str()
            .unwrap_or_default()
            .ends_with("scene.esn"),
        "{placed}"
    );
    assert!(placed["line"].as_u64().is_some(), "{placed}");
    assert!(!dir.with_file_name("outside.ent").exists());
    assert_eq!(
        std::fs::read_to_string(dir.join("shelf/kept.entpkg/kernels/kept.ent")).unwrap(),
        "fn kept() -> Float { return 1.0; }\n"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `compose` writes a scene's replays too, whole, once each parses and
/// names a scene there; what it wrote plays as any replay does.
#[test]
fn compose_writes_the_scenes_replays_and_they_play() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-replays-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "node k: kernel { requires { field.write; } output result: Rows<Float>; domain = 3; compute { return float(element()); } }\noutput result <- k.result;\n",
    )
    .unwrap();
    let replay = "scene ../scene.esn\nframe 0.0\nexpect k.result[2] = 2.0\n";
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "path": "tests/k.replay", "text": replay }),
            json!({ "id": 2, "op": "document", "path": "tests/k.replay" }),
            json!({ "id": 3, "op": "compose", "path": "tests/bad.replay", "text": "scene ../scene.esn\nframe soon\n" }),
            json!({ "id": 4, "op": "compose", "path": "tests/lost.replay", "text": "scene ../nowhere.esn\nframe 0.0\n" }),
            json!({ "id": 5, "op": "compose", "path": "tests/k.replay", "edits": [{ "node": "k", "text": null }] }),
            json!({ "id": 6, "op": "compose", "path": "../away.replay", "text": replay }),
        ],
    );
    let written = &responses[0]["ok"];
    assert_eq!(written["written"], true, "{}", responses[0]);
    assert!(
        std::path::Path::new(written["documents"][0]["path"].as_str().unwrap())
            .ends_with("tests/k.replay"),
        "{written}"
    );
    assert_eq!(responses[1]["ok"]["text"], replay, "{}", responses[1]);
    let bad = &responses[2]["error"];
    assert!(
        std::path::Path::new(bad["path"].as_str().unwrap_or_default())
            .ends_with("tests/bad.replay"),
        "{bad}"
    );
    assert_eq!(bad["line"], 2, "{bad}");
    for (index, says) in [
        (3, "is not a scene document there"),
        (4, "written whole, by `text`"),
        (5, "outside the scene's directory"),
    ] {
        let answer = &responses[index]["error"];
        assert!(
            answer["message"]
                .as_str()
                .unwrap_or_default()
                .contains(says),
            "{index}: {}",
            responses[index]
        );
    }
    assert!(!dir.join("tests/bad.replay").exists());
    assert!(!dir.join("tests/lost.replay").exists());
    // What the protocol wrote is a test as any other: it plays and holds.
    let played = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .arg("replay")
        .arg(dir.join("tests/k.replay"))
        .arg("--backend")
        .arg("cpu")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&played.stdout);
    assert!(
        played.status.success(),
        "{said}{}",
        String::from_utf8_lossy(&played.stderr)
    );
    assert!(said.contains(": ok"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a compose writes is remembered, each document's version: `history`
/// lists them, `document` with a `path` and a `version` reads one back, and
/// composing it again rolls that document back.
#[test]
fn composed_documents_are_remembered_and_rolled_back() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-remembered-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "node k: kernel { requires { field.write; } output result: Rows<Float>; domain = 3; compute { return 1.0; } }\noutput result <- k.result;\n",
    )
    .unwrap();
    let times = |by: &str| {
        format!(
            "kernel a.times@1 {{ requires {{ field.read; field.write; }} input xs: Rows<Float>; output result: Rows<Float>; compute {{ return sample(xs) * {by}; }} }}\n"
        )
    };
    let wired = "use \"kernels/a.ent\";\nnode k: kernel { requires { field.write; } output result: Rows<Float>; domain = 3; compute { return 1.0; } }\nnode t: a.times@1 { xs <- k.result; }\noutput result <- t.result;\n";
    let version = |text: &str| format!("{:016x}", entelechy_session::history::digest(text));
    let largest = |answer: &Json| answer["ok"]["summary"][0]["max"].as_f64();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "documents": [
                { "path": "kernels/a.ent", "text": times("2.0") },
                { "text": wired },
            ] }),
            json!({ "id": 2, "op": "compose", "path": "kernels/a.ent", "text": times("3.0") }),
            json!({ "id": 3, "op": "evaluate" }),
            json!({ "id": 4, "op": "read", "format": "summary" }),
            json!({ "id": 5, "op": "history" }),
            // The first version read back, and composed again: rolled back.
            json!({ "id": 6, "op": "document", "path": "kernels/a.ent", "version": version(&times("2.0")) }),
            json!({ "id": 7, "op": "compose", "path": "kernels/a.ent", "text": times("2.0") }),
            json!({ "id": 8, "op": "evaluate" }),
            json!({ "id": 9, "op": "read", "format": "summary" }),
            // A version never written is not remembered; the scene's are, by its path too.
            json!({ "id": 10, "op": "document", "path": "kernels/a.ent", "version": "0000000000000000" }),
            json!({ "id": 11, "op": "document", "path": "scene.esn", "version": version(wired) }),
        ],
    );
    assert_eq!(largest(&responses[3]), Some(3.0), "{}", responses[3]);
    let remembered: Vec<&Json> = responses[4]["ok"]["changes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|change| change["kind"] == "documents")
        .collect();
    assert_eq!(remembered.len(), 2, "{}", responses[4]);
    let first: Vec<(&str, &str)> = remembered[0]["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| (d["path"].as_str().unwrap(), d["version"].as_str().unwrap()))
        .collect();
    assert!(
        first.len() == 2
            && std::path::Path::new(first[0].0).ends_with("kernels/a.ent")
            && std::path::Path::new(first[1].0).ends_with("scene.esn"),
        "{first:?}"
    );
    assert_eq!(first[0].1, version(&times("2.0")));
    assert!(
        remembered[0]["origin"]["protocol"].is_string(),
        "{}",
        responses[4]
    );
    assert_eq!(responses[5]["ok"]["text"], times("2.0"), "{}", responses[5]);
    assert_eq!(
        largest(&responses[8]),
        Some(2.0),
        "rolled back: {}",
        responses[8]
    );
    assert!(
        responses[9]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("not one the session remembers"),
        "{}",
        responses[9]
    );
    assert_eq!(responses[10]["ok"]["text"], wired, "{}", responses[10]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file elsewhere is refused by name, and read once `--allow file.read`
/// names its directory.
#[test]
fn a_served_scene_reads_beside_its_documents_or_where_allowed() {
    let base =
        std::env::temp_dir().join(format!("entelechy-protocol-reads-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (dir, elsewhere) = (base.join("scene"), base.join("elsewhere"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::write(dir.join("beside.bin"), b"ab").unwrap();
    std::fs::write(elsewhere.join("secret.bin"), b"xyz").unwrap();
    let scene = dir.join("scene.esn");
    let text = |path: &str| {
        format!(
            "input data: Rows<Int> = bytes \"{path}\";\n\
             node copy: kernel {{ requires {{ field.read; field.write; }} input bytes: Rows<Int> <- data; output result: Rows<Int>; domain = 1; compute {{ return at(bytes, 0); }} }}\n\
             output result <- copy.result;\n"
        )
    };
    std::fs::write(&scene, text("beside.bin")).unwrap();
    let secret = elsewhere
        .join("secret.bin")
        .display()
        .to_string()
        .replace('\\', "/");
    let escape = "../elsewhere/secret.bin";
    let kinds = |answer: &Json| -> Vec<String> {
        answer["ok"]["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| {
                format!(
                    "{} {}",
                    event["kind"].as_str().unwrap_or_default(),
                    event["message"]
                        .as_str()
                        .or(event["error"].as_str())
                        .unwrap_or_default()
                )
            })
            .collect()
    };
    let closed = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": text(&secret) }),
            json!({ "id": 2, "op": "compose", "text": text(escape) }),
            json!({ "id": 3, "op": "compose", "text": text("beside.bin") }),
        ],
    );
    for refused in &closed[..2] {
        let said = kinds(refused).join("\n");
        assert!(
            said.contains("outside the directories the scene's documents are in or use"),
            "{said}"
        );
    }
    assert!(
        kinds(&closed[2]).iter().any(|k| k.starts_with("loaded")),
        "{:?}",
        kinds(&closed[2])
    );

    let allow = format!("file.read={}", elsewhere.display());
    let open = talk_with(
        &scene,
        &["--allow", &allow],
        &[json!({ "id": 1, "op": "compose", "text": text(&secret) })],
    );
    assert!(
        kinds(&open[0]).iter().any(|k| k.starts_with("loaded")),
        "{:?}",
        kinds(&open[0])
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// A served scene reads where the documents it uses use documents in
/// turn, in another directory, on every sync: a param changed later
/// reads them again.
#[test]
fn a_served_scene_reads_where_its_documents_use_documents() {
    let base =
        std::env::temp_dir().join(format!("entelechy-protocol-reach-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (dir, library) = (base.join("scene"), base.join("library"));
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(&library).unwrap();
    std::fs::write(
        library.join("twice.ent"),
        "fn twice(x: Int) -> Int { return x * 2; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("kernels/k.ent"),
        "use \"../../library/twice.ent\";\nkernel t.k@1 { requires { field.write; } param n: Int = 1; output result: Rows<Int>; compute { return twice(n); } }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"kernels/\";\nparam n: Int = 1;\nnode k: t.k@1 { n = n; domain = 1; }\noutput result <- k.result;\n",
    )
    .unwrap();
    let answers = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "param", "name": "n", "value": 4 }),
            json!({ "id": 2, "op": "evaluate" }),
            json!({ "id": 3, "op": "read", "output": "result", "from": 0 }),
        ],
    );
    let events = answers[0]["ok"]["events"].to_string();
    assert!(!events.contains("outside the directories"), "{events}");
    assert_eq!(answers[2]["ok"]["values"], json!([8]), "{:?}", answers[2]);
    let _ = std::fs::remove_dir_all(&base);
}

/// A served scene whose used library uses a package reads that package
/// again when the library changes: the package's manifest lies where the
/// library's reach goes, and the changed library is taken while the scene
/// is served.
#[test]
fn a_served_scene_takes_a_changed_library_that_uses_a_package() {
    use std::io::{BufRead, Write};
    let base = std::env::temp_dir().join(format!(
        "entelechy-protocol-package-reach-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let (dir, library, package) = (
        base.join("scene"),
        base.join("library"),
        base.join("three.entpkg"),
    );
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(&library).unwrap();
    std::fs::create_dir_all(package.join("kernels")).unwrap();
    std::fs::write(
        package.join("package.esn"),
        "package three@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n",
    )
    .unwrap();
    std::fs::write(
        package.join("kernels/three.ent"),
        "fn three() -> Int { return 3; }\n",
    )
    .unwrap();
    let twice = |times: i32| {
        format!(
            "use \"../three.entpkg\";\nfn twice(x: Int) -> Int {{ return x * {times} + three() - 3; }}\n"
        )
    };
    std::fs::write(library.join("twice.ent"), twice(2)).unwrap();
    std::fs::write(
        dir.join("kernels/k.ent"),
        "use \"../../library/twice.ent\";\nkernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { return twice(4); } }\n",
    )
    .unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "use \"kernels/\";\nnode k: t.k@1 { domain = 1; }\noutput result <- k.result;\n",
    )
    .unwrap();
    let mut server = Command::new(env!("CARGO_BIN_EXE_entelechy"))
        .args(["serve"])
        .arg(&scene)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    let mut output = std::io::BufReader::new(server.stdout.take().unwrap());
    let mut ask = |request: Json| -> Json {
        writeln!(input, "{request}").unwrap();
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };
    let value = |ask: &mut dyn FnMut(Json) -> Json| {
        ask(json!({ "op": "evaluate" }));
        ask(json!({ "op": "read", "output": "result", "from": 0 }))["ok"]["values"].clone()
    };
    assert_eq!(value(&mut ask), json!([8]));
    std::fs::write(library.join("twice.ent"), twice(3)).unwrap();
    // The changed library is prepared off the serving thread, then taken.
    let mut events = String::new();
    let mut taken = json!(null);
    for _ in 0..100 {
        events.push_str(&ask(json!({ "op": "sync" }))["ok"]["events"].to_string());
        taken = value(&mut ask);
        if taken == json!([12]) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(!events.contains("outside the directories"), "{events}");
    assert_eq!(taken, json!([12]), "{events}");
    drop(input);
    let _ = server.wait();
    let _ = std::fs::remove_dir_all(&base);
}

/// Once the scene is read, holding its reads is refused.
#[test]
fn reads_are_held_from_the_start_or_not_at_all() {
    let dir = scratch_in("-held-late");
    let mut session = entelechy_session::Session::open(&dir.join("scene.esn"), None, 1 << 20);
    session.sync();
    let refused = session.restrict_reads().unwrap_err();
    assert!(
        refused.contains("from before the scene is first read"),
        "{refused}"
    );
    let mut held = entelechy_session::Session::open(&dir.join("scene.esn"), None, 1 << 20);
    held.restrict_reads().unwrap();
    held.sync();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A foreign origin is refused unless `--allow-origin` names it; a
/// non-upgrade HTTP request is answered and closed, its body unread.
#[test]
fn a_page_elsewhere_can_neither_open_a_socket_nor_post_requests() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    let dir = scratch_in("-origins");
    let scene = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene).unwrap();
    let mut child = Server(
        Command::new(env!("CARGO_BIN_EXE_entelechy"))
            .arg("serve")
            .arg(&scene)
            .args([
                "--listen",
                "127.0.0.1:0",
                "--allow-origin",
                "https://studio.example",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = BufReader::new(child.0.stderr.take().unwrap());
    let port = stderr
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            line.strip_prefix("listening on 127.0.0.1:")
                .map(str::to_owned)
        })
        .expect("the server names its port");
    let answer = |request: String| -> String {
        let mut stream = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut head = [0u8; 12];
        stream.read_exact(&mut head).unwrap();
        String::from_utf8_lossy(&head).into_owned()
    };
    let upgrade = |origin: &str| {
        format!(
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nOrigin: {origin}\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
    };
    assert_eq!(answer(upgrade("https://evil.example")), "HTTP/1.1 403");
    assert_eq!(
        answer(upgrade("http://localhost.evil.example")),
        "HTTP/1.1 403"
    );
    // A sandboxed frame on any site says `null`, as a file page does.
    assert_eq!(answer(upgrade("null")), "HTTP/1.1 403");
    assert_eq!(answer(upgrade("http://localhost:5173")), "HTTP/1.1 101");
    assert_eq!(answer(upgrade("https://studio.example")), "HTTP/1.1 101");
    let compose = json!({ "id": 1, "op": "compose", "text": "node broken: {" }).to_string();
    let post = format!(
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{compose}\n",
        compose.len() + 1
    );
    assert_eq!(answer(post), "HTTP/1.1 400");
    // Nothing the page sent reached the session.
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({ "id": 2, "op": "quit" })).unwrap();
    drop(stdin);
    assert!(child.0.wait().unwrap().success());
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), original);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `status` lists the grants; a published Kernel requiring more is refused
/// with what it lacks, the running one kept.
#[test]
fn a_served_kernel_gets_only_what_the_server_grants() {
    let dir = scratch_in("-grants");
    let reads_clock = BRIGHT_SHOW.replace(
        "requires { field.read; field.write; }",
        "requires { field.read; field.write; time.read; }",
    );
    let responses = talk_with(
        &dir.join("scene.esn"),
        &["--grant", "field.read,field.write", "--grant", "input.read"],
        &[
            json!({ "id": 1, "op": "status" }),
            json!({ "id": 2, "op": "publish", "source": reads_clock, "expect": "any" }),
            json!({ "id": 3, "op": "kernel", "kernel": "life.show@1" }),
            json!({ "id": 4, "op": "publish", "source": BRIGHT_SHOW, "expect": "any" }),
        ],
    );
    assert_eq!(
        responses[0]["ok"]["grants"],
        json!(["field.read", "field.write", "input.read"])
    );
    let why = responses[1]["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(
        why.contains("requires time.read, which this session does not grant"),
        "{}",
        responses[1]
    );
    assert_eq!(responses[2]["ok"]["generation"], 3, "{}", responses[2]);
    assert!(responses[3].get("error").is_none(), "{}", responses[3]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A publish is a change with its origin, a refused one moves nothing, an
/// old generation's source reads, and frames count within a revision.
#[test]
fn history_says_what_changed_the_world_and_what_was_refused() {
    let dir = scratch_in("-history");
    // The example's show with lighter dead cells; `Cells` is the scene's,
    // inherited by the published Kernel.
    let lighter = "kernel life.show@1 { requires { field.read; field.write; } input cells: Cells; output result: Image; compute { let cell = sample(cells); let dead = vec3(0.2, 0.2, 0.25); let color = if cell.alive { vec3(1.0, 0.85, 0.45) } else { dead }; return vec4(color.x, color.y, color.z, 1.0); } }";
    let broken = lighter.replace("sample(cells)", "nope");
    let responses = talk(
        &dir.join("scene.esn"),
        &[
            json!({ "id": 1, "op": "status" }),
            json!({ "id": 2, "op": "publish", "source": lighter, "expect": "any" }),
            json!({ "id": 3, "op": "publish", "source": broken, "expect": "any" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 5, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 6, "op": "status" }),
            json!({ "id": 7, "op": "history", "since": 0 }),
            json!({ "id": 8, "op": "kernel", "kernel": "life.show@1", "generation": 3 }),
            json!({ "id": 9, "op": "kernel", "kernel": "life.show@1", "generation": 99 }),
        ],
    );
    let ok = |i: usize| -> &Json {
        assert!(responses[i].get("error").is_none(), "{}", responses[i]);
        &responses[i]["ok"]
    };
    let before = ok(0)["revision"].as_u64().unwrap();
    ok(3);
    ok(4);
    // The publish makes one revision, the refused one none; two frames
    // ran in it.
    assert_eq!(ok(5)["revision"], before + 1, "{}", ok(5));
    assert_eq!(ok(5)["frame"], 2);
    let history = ok(6);
    let changes = history["changes"].as_array().unwrap();
    let published = changes.last().unwrap();
    assert_eq!(published["kind"], "published", "{published}");
    assert_eq!(published["kernel"], "life.show@1");
    assert_eq!(published["from"], 3);
    assert_eq!(published["to"], 4);
    assert_eq!(published["origin"], json!({ "protocol": "stdin" }));
    assert!(
        changes.iter().any(|c| c["kind"] == "published"
            && c["origin"]["document"]
                .as_str()
                .is_some_and(|d| d.ends_with("life.ent"))),
        "{history}"
    );
    let attempt = history["attempts"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(attempt["subject"], "life.show@1", "{attempt}");
    assert!(
        attempt["why"].as_str().unwrap().contains("`nope`"),
        "{attempt}"
    );
    assert_eq!(attempt["revision"], before + 1);
    // The document's show, generation 3, which the publish replaced.
    let old = ok(7)["source"].as_str().unwrap();
    assert!(
        old.contains("kernel life.show@1") && old.contains("0.07"),
        "{old}"
    );
    let forgotten = responses[8]["error"]["message"].as_str().unwrap();
    assert!(
        forgotten.contains("not one the session remembers"),
        "{forgotten}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A snapshot takes the committed world: after a failed evaluation, `read`
/// shows the uncommitted output and the snapshot the state that stands.
/// It carries every Kernel's source, and is written only where writes are
/// allowed.
#[test]
fn a_snapshot_takes_committed_state_and_the_laws_it_ran_under() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-snapshot-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("saves")).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "node zero: Rows<Int> { domain = 1; }\n\
         node tally: kernel {\n\
             requires { field.read; field.write; }\n\
             input previous: Rows<Int> <~ tally.result from zero.result;\n\
             output result: Rows<Int>;\n\
             domain = 1;\n\
             compute { return at(previous, 0) + 1; }\n\
         }\n\
         node check: kernel {\n\
             requires { field.read; field.write; }\n\
             input count: Rows<Int> <- tally.result;\n\
             output result: Rows<Int>;\n\
             domain = 1;\n\
             compute { return 100 / (at(count, 0) - 3); }\n\
         }\n\
         output result <- check.result;\n",
    )
    .unwrap();
    let words = |response: &Json| -> Vec<u32> {
        let data = response["data"].as_str().unwrap();
        let bytes = entelechy_formats::base64::unbase64(data).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };
    let allow = format!("file.write={}", dir.join("saves").display());
    let responses = talk_with(
        &dir.join("scene.esn"),
        &["--allow", &allow],
        &[
            json!({ "id": 1, "op": "pin", "node": "tally" }),
            json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 3, "op": "evaluate", "time": 0.1 }),
            // The third count divides by zero: nothing of it commits.
            json!({ "id": 4, "op": "evaluate", "time": 0.2 }),
            json!({ "id": 5, "op": "read", "node": "tally" , "format": "words" }),
            json!({ "id": 6, "op": "snapshot" }),
            json!({ "id": 7, "op": "snapshot", "to": "saves/world.json" }),
            json!({ "id": 8, "op": "snapshot", "to": "elsewhere.json" }),
        ],
    );
    assert!(responses[3].get("error").is_some(), "{}", responses[3]);
    // The cache holds the uncommitted count...
    assert_eq!(words(&responses[4]["ok"]), [3], "{}", responses[4]);
    // ...and the snapshot the count that stands.
    let snapshot = &responses[5]["ok"];
    assert_eq!(snapshot["snapshot"], 1);
    let states = snapshot["states"].as_array().unwrap();
    let tally = states.iter().find(|s| s["node"] == "tally").unwrap();
    assert_eq!(words(tally), [2], "{tally}");
    assert_eq!(tally["shape"], "Rows");
    assert_eq!(tally["extent"], json!([1, 1, 1]));
    let laws = snapshot["laws"].as_array().unwrap();
    assert!(
        laws.iter().any(|l| l["source"]
            .as_str()
            .is_some_and(|s| s.contains("at(previous, 0) + 1"))),
        "{snapshot}"
    );
    let written = &responses[6]["ok"];
    let file = std::fs::read_to_string(written["path"].as_str().unwrap()).unwrap();
    let file: Json = serde_json::from_str(&file).unwrap();
    assert_eq!(file["states"], snapshot["states"]);
    let refused = responses[7]["error"]["message"].as_str().unwrap();
    assert!(refused.contains("outside every directory"), "{refused}");
    assert!(!dir.join("elsewhere.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A tally in its own library, replaceable by id, with a check that fails
/// when the count reaches `fail_at`.
fn tally_world(name: &str, fail_at: i32) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("lib.ent"),
        "kernel t.tally@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + 1; } }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        format!(
            "use \"lib.ent\";\n\
             node zero: Rows<Int> {{ domain = 1; }}\n\
             node tally: t.tally@1 {{ previous <~ tally.result from zero.result; domain = 1; }}\n\
             node check: kernel {{\n\
                 requires {{ field.read; field.write; }}\n\
                 input count: Rows<Int> <- tally.result;\n\
                 output result: Rows<Int>;\n\
                 domain = 1;\n\
                 compute {{ return 100 / (at(count, 0) - {fail_at}); }}\n\
             }}\n\
             output result <- check.result;\n"
        ),
    )
    .unwrap();
    dir.join("scene.esn")
}

fn counted(snapshot: &Json) -> u32 {
    let tally = snapshot["states"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["node"] == "tally")
        .unwrap();
    let bytes = entelechy_formats::base64::unbase64(tally["data"].as_str().unwrap()).unwrap();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// The trial frame commits nothing; the next frame counts on from the
/// snapshot. A restore names its laws, or is refused.
#[test]
fn a_restored_world_is_the_snapshots_and_counts_on_from_it() {
    let scene = tally_world("restore", 1_000_000);
    // The snapshot is taken in one session and restored in another.
    let first = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 3, "op": "evaluate", "time": 0.2 }),
            json!({ "id": 4, "op": "snapshot" }),
        ],
    );
    let taken = first[3]["ok"].clone();
    assert_eq!(counted(&taken), 3);
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "restore", "snapshot": taken }),
            json!({ "id": 3, "op": "restore", "snapshot": taken, "laws": "current" }),
            json!({ "id": 4, "op": "snapshot" }),
            json!({ "id": 5, "op": "evaluate", "time": 0.3 }),
            json!({ "id": 6, "op": "snapshot" }),
            json!({ "id": 7, "op": "history" }),
        ],
    );
    let why = responses[1]["error"]["message"].as_str().unwrap();
    assert!(why.contains("`laws`"), "{why}");
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    // The trial frame commits nothing: the world is the snapshot's...
    assert_eq!(counted(&responses[3]["ok"]), 3);
    // ...and the next frame follows it.
    assert_eq!(counted(&responses[5]["ok"]), 4);
    let changes = responses[6]["ok"]["changes"].as_array().unwrap();
    let restored = changes.iter().find(|c| c["kind"] == "restored").unwrap();
    assert_eq!(restored["laws"], "current");
    assert_eq!(restored["origin"], json!({ "protocol": "stdin" }));
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// The attempt is recorded with its reason.
#[test]
fn a_world_that_cannot_run_is_refused_and_the_world_stands() {
    // The check divides by zero when the count reaches 3.
    let scene = tally_world("refused", 3);
    let ten = entelechy_formats::base64::base64(&10u32.to_le_bytes());
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 3, "op": "snapshot" }),
            json!({ "id": 4, "op": "write", "node": "tally", "data": ten }),
            json!({ "id": 5, "op": "status" }),
        ],
    );
    let at_two = responses[2]["ok"].clone();
    assert_eq!(counted(&at_two), 2);
    let revision = responses[4]["ok"]["revision"].clone();
    // Restored, the count of 2 would step to 3 and divide by zero.
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "write", "node": "tally", "data": ten }),
            json!({ "id": 3, "op": "restore", "snapshot": at_two, "laws": "current" }),
            json!({ "id": 4, "op": "snapshot" }),
            json!({ "id": 5, "op": "history" }),
        ],
    );
    let why = responses[2]["error"]["message"].as_str().unwrap();
    assert!(why.contains("does not run"), "{why}");
    assert_eq!(
        counted(&responses[3]["ok"]),
        10,
        "the state that stood stands"
    );
    let attempts = responses[4]["ok"]["attempts"].as_array().unwrap();
    assert!(
        attempts.last().unwrap()["subject"]
            .as_str()
            .unwrap()
            .contains("snapshot")
    );
    let _ = revision;
    // With its laws, the same: the snapshot's law is taken back with the
    // state, and the running law stays.
    let faster = "kernel t.tally@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + 10; } }";
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "publish", "source": faster, "expect": "any" }),
            json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 3, "op": "restore", "snapshot": at_two, "laws": "snapshot" }),
            json!({ "id": 4, "op": "kernel", "kernel": "t.tally@1" }),
            json!({ "id": 5, "op": "snapshot" }),
        ],
    );
    assert!(responses[2].get("error").is_some(), "{}", responses[2]);
    let source = responses[3]["ok"]["source"].as_str().unwrap();
    assert!(source.contains("+ 10;"), "the law that ran runs: {source}");
    assert_eq!(counted(&responses[4]["ok"]), 10);
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

#[test]
fn a_world_restored_with_its_laws_runs_as_it_ran() {
    let scene = tally_world("laws", 1_000_000);
    let faster = "kernel t.tally@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + 10; } }";
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "snapshot" }),
            json!({ "id": 3, "op": "publish", "source": faster, "expect": "any" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 5, "op": "snapshot" }),
        ],
    );
    let at_one = responses[1]["ok"].clone();
    assert_eq!(counted(&at_one), 1);
    assert_eq!(counted(&responses[4]["ok"]), 11, "the faster law ran");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "publish", "source": faster, "expect": "any" }),
            json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 3, "op": "restore", "snapshot": at_one, "laws": "snapshot" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 5, "op": "snapshot" }),
            json!({ "id": 6, "op": "kernel", "kernel": "t.tally@1" }),
        ],
    );
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    assert_eq!(
        counted(&responses[4]["ok"]),
        2,
        "one, and one step of the old law"
    );
    let source = responses[5]["ok"]["source"].as_str().unwrap();
    assert!(source.contains("+ 1;"), "{source}");
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// Every scene the session loaded is kept by version: `document` reads an
/// old one, and composing it against the standing version rolls back.
#[test]
fn a_scene_has_a_history_and_rolls_back_by_compose() {
    let scene = tally_world("structure", 1_000_000);
    let first = std::fs::read_to_string(&scene).unwrap();
    let second = first.replace("100 / (at(count, 0) - 1000000)", "7 + at(count, 0)");
    assert_ne!(first, second);
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "document" }),
            json!({ "id": 2, "op": "compose", "text": second }),
            json!({ "id": 3, "op": "history" }),
        ],
    );
    let old = responses[0]["ok"]["version"].as_str().unwrap().to_owned();
    let now = responses[1]["ok"]["version"].as_str().unwrap().to_owned();
    let scenes: Vec<&Json> = responses[2]["ok"]["changes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "scene")
        .collect();
    assert_eq!(scenes.first().unwrap()["version"], old.as_str());
    assert_eq!(scenes.last().unwrap()["version"], now.as_str());
    assert_eq!(
        scenes.last().unwrap()["origin"],
        json!({ "protocol": "stdin" })
    );
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": first }),
            json!({ "id": 2, "op": "compose", "text": second }),
            json!({ "id": 3, "op": "document", "version": old }),
        ],
    );
    let text = responses[2]["ok"]["text"].as_str().unwrap().to_owned();
    assert_eq!(text, first);
    let responses = talk(
        &scene,
        &[json!({ "id": 1, "op": "compose", "text": text, "expect": now })],
    );
    assert!(responses[0].get("error").is_none(), "{}", responses[0]);
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), first);
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// With `structure: "snapshot"` the snapshot's scene returns before its
/// state; if the world then cannot run, the standing scene is put back
/// with the state.
#[test]
fn a_world_restored_with_its_structure_and_put_back_when_it_cannot_run() {
    let scene = tally_world("restructure", 3);
    let first = std::fs::read_to_string(&scene).unwrap();
    let relaxed = first.replace("- 3)", "- 1000000)");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": relaxed }),
            json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 3, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 4, "op": "snapshot" }),
        ],
    );
    let relaxed_at_two = responses[3]["ok"].clone();
    assert_eq!(counted(&relaxed_at_two), 2);
    assert!(
        relaxed_at_two["scene"]["text"]
            .as_str()
            .unwrap()
            .contains("1000000")
    );
    // The scene on disk is strict (the check fails at 3); restoring the
    // relaxed structure runs, and the scene is the snapshot's.
    std::fs::write(&scene, &first).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "restore", "snapshot": relaxed_at_two, "laws": "current", "structure": "snapshot" }),
            json!({ "id": 2, "op": "document" }),
            json!({ "id": 3, "op": "evaluate", "time": 0.2 }),
        ],
    );
    assert!(responses[0].get("error").is_none(), "{}", responses[0]);
    assert!(
        responses[1]["ok"]["text"]
            .as_str()
            .unwrap()
            .contains("1000000")
    );
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    // A strict snapshot at two, restored with its structure, divides by
    // zero on its trial: the relaxed scene and its state are put back.
    std::fs::write(&scene, &first).unwrap();
    let strict = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 3, "op": "snapshot" }),
        ],
    );
    let strict_at_two = strict[2]["ok"].clone();
    std::fs::write(&scene, &relaxed).unwrap();
    let ten = entelechy_formats::base64::base64(&10u32.to_le_bytes());
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "write", "node": "tally", "data": ten }),
            json!({ "id": 3, "op": "restore", "snapshot": strict_at_two, "laws": "current", "structure": "snapshot" }),
            json!({ "id": 4, "op": "document" }),
            json!({ "id": 5, "op": "snapshot" }),
        ],
    );
    assert!(responses[2].get("error").is_some(), "{}", responses[2]);
    assert_eq!(
        responses[3]["ok"]["text"].as_str().unwrap(),
        relaxed,
        "the scene that stood"
    );
    assert_eq!(counted(&responses[4]["ok"]), 10, "the state that stood");
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// The scene is put back from memory, not from a document on disk that
/// does not load, and history records the refusal.
#[test]
fn a_refused_restore_puts_back_the_scene_that_ran_whatever_is_on_disk() {
    use entelechy_kernel::Context;
    use entelechy_session::{Laws, Session, Structure};
    let scene = tally_world("put-back", 3);
    let strict = std::fs::read_to_string(&scene).unwrap();
    let relaxed = strict.replace("- 3)", "- 1000000)");
    let context = |time: f64| Context {
        time,
        ..Context::default()
    };
    // A strict snapshot at two: its trial divides by zero.
    let mut session = Session::open(&scene, None, 1 << 20);
    session.sync();
    session.evaluate(&context(0.0)).unwrap();
    session.evaluate(&context(0.1)).unwrap();
    let strict_at_two = session.snapshot().unwrap();
    // The relaxed scene runs; then a half-typed edit lands on disk.
    std::fs::write(&scene, &relaxed).unwrap();
    session.sync();
    session.evaluate(&context(0.2)).unwrap();
    let half = format!("{relaxed}node oops: ");
    std::fs::write(&scene, &half).unwrap();
    let (revision, _) = session.position();
    let refused = session.restore(
        &strict_at_two,
        Laws::Current,
        Structure::Snapshot,
        &context(0.3),
    );
    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(
        session.snapshot().unwrap().scene.as_deref(),
        Some(relaxed.as_str()),
        "the scene that ran"
    );
    session
        .evaluate(&context(0.4))
        .expect("the scene that ran runs on");
    assert_eq!(
        std::fs::read_to_string(&scene).unwrap(),
        half,
        "the edit on disk stands"
    );
    let (after, _) = session.position();
    assert!(after >= revision);
    assert!(
        session
            .attempts_since(revision)
            .iter()
            .any(|attempt| format!("{attempt:?}").contains("snapshot")),
        "the refused restore is recorded"
    );
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// A refused restore moves nothing: revision, generations, the scene on
/// disk, and an unread edit there all stay. Only the attempt is recorded.
#[test]
fn a_refused_restore_moves_nothing() {
    let scene = tally_world("refused-whole", 1_000_000);
    let taken = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "snapshot" }),
        ],
    )[1]["ok"]
        .clone();
    let with = |edit: &dyn Fn(&mut Json)| {
        let mut snapshot = taken.clone();
        edit(&mut snapshot);
        snapshot
    };
    // Its laws differ and its states name a non-state port.
    let not_state = with(&|s| {
        s["laws"][0]["source"] = json!(
            s["laws"][0]["source"]
                .as_str()
                .unwrap()
                .replace("+ 1;", "+ 2;")
        );
        s["states"][0]["node"] = json!("zero");
    });
    // Its scene defines the tally the library publishes: that Kernel is
    // refused.
    let clash = with(&|s| {
        let text = s["scene"]["text"].as_str().unwrap().to_owned()
            + "kernel t.tally@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + 5; } }\n";
        s["scene"]["text"] = json!(text);
    });
    let on_disk = std::fs::read_to_string(&scene).unwrap();
    let edited = format!("{on_disk}// a person's edit, not read yet\n");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "status" }),
            json!({ "id": 3, "op": "kernel", "kernel": "t.tally@1" }),
            json!({ "id": 4, "op": "restore", "snapshot": not_state, "laws": "snapshot" }),
            json!({ "id": 5, "op": "status" }),
            json!({ "id": 6, "op": "kernel", "kernel": "t.tally@1" }),
        ],
    );
    assert!(responses[3].get("error").is_some(), "{}", responses[3]);
    let (before, after) = (&responses[1]["ok"], &responses[4]["ok"]);
    assert_eq!(after["revision"], before["revision"], "no revision");
    assert_eq!(
        responses[5]["ok"]["generation"], responses[2]["ok"]["generation"],
        "no generation"
    );
    assert!(
        responses[5]["ok"]["source"]
            .as_str()
            .unwrap()
            .contains("+ 1;")
    );
    // An edit waits on disk while a structure restore is refused.
    std::fs::write(&scene, &edited).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "restore", "snapshot": clash, "laws": "current", "structure": "snapshot" }),
            json!({ "id": 2, "op": "kernel", "kernel": "t.tally@1" }),
            json!({ "id": 3, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 4, "op": "history" }),
        ],
    );
    assert!(responses[0].get("error").is_some(), "{}", responses[0]);
    assert_eq!(
        std::fs::read_to_string(&scene).unwrap(),
        edited,
        "the edit stands"
    );
    assert!(
        responses[1]["ok"]["source"]
            .as_str()
            .unwrap()
            .contains("+ 1;"),
        "{}",
        responses[1]
    );
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    let attempts = responses[3]["ok"]["attempts"].as_array().unwrap();
    assert!(
        attempts
            .iter()
            .any(|a| a["subject"].as_str().unwrap().contains("snapshot"))
    );
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// A snapshot carries every local `.ent` and placed `.esn` document the
/// running scene reaches (excluding packages and the root scene itself), and
/// `restore` with `structure: "snapshot"` writes them back so the restored
/// world runs identically now and in a fresh session.
#[test]
fn a_snapshot_carries_and_restores_local_documents_whole() {
    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-snap-docs-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("shelf/kept.entpkg/kernels")).unwrap();
    std::fs::create_dir_all(dir.join("helpers")).unwrap();
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(
        dir.join("shelf/kept.entpkg/package.esn"),
        "package kept@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("shelf/kept.entpkg/kernels/kept.ent"),
        "fn pkg_zero() -> Int { return 0; }\n",
    )
    .unwrap();
    let bias_v1 = "fn bias() -> Int { return 1; }\n";
    let step_v1 = "use \"../helpers/bias.ent\";\nuse \"kept.entpkg\";\nkernel t.step@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + bias() + pkg_zero(); } }\n";
    let sub_v1 = "input x: Rows<Int>;\nnode scale: kernel { requires { field.read; field.write; } input x: Rows<Int> <- x; output result: Rows<Int>; domain = 1; compute { return at(x, 0) * 2; } }\noutput result <- scale.result;\n";
    let scene_text = "use \"kernels/step.ent\";\nnode zero: kernel { requires { field.write; } output result: Rows<Int>; domain = 1; compute { return 0; } }\nnode step: t.step@1 { previous <~ step.result from zero.result; }\nnode part: graph \"sub/part.esn\" { x <- step.result; }\noutput result <- part.result;\n";
    let scene = dir.join("scene.esn");
    std::fs::write(dir.join("helpers/bias.ent"), bias_v1).unwrap();
    std::fs::write(dir.join("kernels/step.ent"), step_v1).unwrap();
    std::fs::write(dir.join("sub/part.esn"), sub_v1).unwrap();
    std::fs::write(&scene, scene_text).unwrap();

    let env = [("ENTELECHY_PACKAGES", dir.join("shelf"))];
    let env_ref = [(env[0].0, env[0].1.as_path())];
    let words = |response: &Json| -> Vec<u32> {
        let data = response["data"].as_str().unwrap();
        let bytes = entelechy_formats::base64::unbase64(data).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };

    // Frame 0: step=1, part=2. Frame 1: step=2, part=4.
    let responses = talk_in(
        &scene,
        &[],
        &env_ref,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 3, "op": "read", "format": "words" }),
            json!({ "id": 4, "op": "snapshot" }),
        ],
    );
    assert_eq!(words(&responses[2]["ok"]), [4], "{}", responses[2]);
    let snap_v1 = responses[3]["ok"].clone();
    assert_eq!(snap_v1["snapshot"], 1);
    let docs = snap_v1["documents"].as_array().unwrap();
    let paths: Vec<&str> = docs.iter().map(|d| d["path"].as_str().unwrap()).collect();
    assert_eq!(
        paths,
        vec!["helpers/bias.ent", "kernels/step.ent", "sub/part.esn"],
        "local documents only, excluding root scene and packages: {docs:?}"
    );
    assert_eq!(docs[0]["text"], bias_v1);
    assert_eq!(docs[1]["text"], step_v1);
    assert_eq!(docs[2]["text"], sub_v1);
    assert_eq!(
        docs[0]["version"],
        format!("{:016x}", entelechy_session::history::digest(bias_v1))
    );

    // Change ONLY local documents (leaving root scene.esn untouched).
    let bias_v2 = "fn bias() -> Int { return 10; }\n";
    let step_v2 = step_v1.replace("+ pkg_zero()", "+ pkg_zero() + 100");
    let sub_v2 = sub_v1.replace("* 2;", "* 3;");
    std::fs::write(dir.join("helpers/bias.ent"), bias_v2).unwrap();
    std::fs::write(dir.join("kernels/step.ent"), &step_v2).unwrap();
    std::fs::write(dir.join("sub/part.esn"), &sub_v2).unwrap();

    // Run under v2 (frame 0: step=110, part=330), then restore snap_v1 whole.
    let responses = talk_in(
        &scene,
        &[],
        &env_ref,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "read", "format": "words" }),
            json!({ "id": 3, "op": "restore", "snapshot": snap_v1, "laws": "snapshot", "structure": "snapshot" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.2 }),
            json!({ "id": 5, "op": "read", "format": "words" }),
        ],
    );
    assert_eq!(words(&responses[1]["ok"]), [330], "v2 ran");
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    // Restored at step=2, then one frame of v1: step=3, part=6.
    assert_eq!(words(&responses[4]["ok"]), [6], "{}", responses[4]);
    // Disk matches snap_v1 verbatim for every local document.
    assert_eq!(
        std::fs::read_to_string(dir.join("helpers/bias.ent")).unwrap(),
        bias_v1
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("kernels/step.ent")).unwrap(),
        step_v1
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("sub/part.esn")).unwrap(),
        sub_v1
    );
    // A brand-new session started from disk runs v1 (frame 0: step=1, part=2).
    let fresh = talk_in(
        &scene,
        &[],
        &env_ref,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "read", "format": "words" }),
        ],
    );
    assert_eq!(
        words(&fresh[1]["ok"]),
        [2],
        "restored disk survives restart"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A snapshot captures the last accepted text of every local document even
/// when unread syntax errors or synced-and-rejected type errors wait on disk.
#[test]
fn a_snapshot_keeps_accepted_local_documents_when_broken_edits_wait_on_disk() {
    use entelechy_kernel::Context;
    use entelechy_session::Session;

    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-snap-accepted-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("helpers")).unwrap();
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    let bias_ok = "fn bias() -> Int { return 1; }\n";
    let step_ok = "use \"../helpers/bias.ent\";\nkernel t.step@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + bias(); } }\n";
    let scene_text = "use \"kernels/step.ent\";\nnode zero: kernel { requires { field.write; } output result: Rows<Int>; domain = 1; compute { return 0; } }\nnode step: t.step@1 { previous <~ step.result from zero.result; }\noutput result <- step.result;\n";
    let scene = dir.join("scene.esn");
    std::fs::write(dir.join("helpers/bias.ent"), bias_ok).unwrap();
    std::fs::write(dir.join("kernels/step.ent"), step_ok).unwrap();
    std::fs::write(&scene, scene_text).unwrap();

    let mut session = Session::open(&scene, None, 1 << 20);
    session.sync_settled();
    session.evaluate(&Context::default()).unwrap();

    // Unread half-typed syntax error on disk in kernels/step.ent.
    std::fs::write(dir.join("kernels/step.ent"), "kernel t.step@1 { oops").unwrap();
    let snap = session.snapshot().unwrap();
    assert_eq!(
        snap.documents,
        vec![
            (PathBuf::from("helpers/bias.ent"), bias_ok.to_owned()),
            (PathBuf::from("kernels/step.ent"), step_ok.to_owned()),
        ],
        "unread syntax error must not enter snapshot"
    );

    // Restore step.ent on disk, write a syntactically valid type error in
    // helpers/bias.ent, and sync so the session rejects it.
    std::fs::write(dir.join("kernels/step.ent"), step_ok).unwrap();
    std::fs::write(
        dir.join("helpers/bias.ent"),
        "fn bias() -> Int { return 1.5; }\n",
    )
    .unwrap();
    let bump = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
    for rel in ["kernels/step.ent", "helpers/bias.ent"] {
        std::fs::File::options()
            .write(true)
            .open(dir.join(rel))
            .unwrap()
            .set_modified(bump)
            .unwrap();
    }
    let events = session.sync_settled();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, entelechy_session::Event::Rejected { .. })),
        "type error in helper should be rejected: {events:?}"
    );
    let snap = session.snapshot().unwrap();
    assert_eq!(
        snap.documents,
        vec![
            (PathBuf::from("helpers/bias.ent"), bias_ok.to_owned()),
            (PathBuf::from("kernels/step.ent"), step_ok.to_owned()),
        ],
        "synced type error must not enter snapshot"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// When a multi-document `restore` fails its trial frame, every file it
/// overwrote is put back (preserving unread broken edits on disk), every file
/// and empty directory it recreated is removed again, and the standing world
/// runs on.
#[test]
fn a_refused_multi_document_restore_puts_back_every_document_on_disk() {
    use entelechy_kernel::Context;
    use entelechy_session::{Laws, Session, Structure};

    let dir = std::env::temp_dir().join(format!(
        "entelechy-protocol-snap-rollback-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("helpers")).unwrap();
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    let extra_strict = "fn limit() -> Int { return 3; }\n";
    let check_strict = "use \"../helpers/extra.ent\";\nkernel t.check@1 { requires { field.read; field.write; } input count: Rows<Int>; output result: Rows<Int>; compute { return 100 / (at(count, 0) - limit()); } }\n";
    let tally = "kernel t.tally@1 { requires { field.read; field.write; } input previous: Rows<Int>; output result: Rows<Int>; compute { return at(previous, 0) + 1; } }\n";
    let scene_text = "use \"kernels/tally.ent\";\nuse \"kernels/check.ent\";\nnode zero: kernel { requires { field.write; } output result: Rows<Int>; domain = 1; compute { return 0; } }\nnode tally: t.tally@1 { previous <~ tally.result from zero.result; }\nnode check: t.check@1 { count <- tally.result; }\noutput result <- check.result;\n";
    let scene = dir.join("scene.esn");
    std::fs::write(dir.join("helpers/extra.ent"), extra_strict).unwrap();
    std::fs::write(dir.join("kernels/tally.ent"), tally).unwrap();
    std::fs::write(dir.join("kernels/check.ent"), check_strict).unwrap();
    std::fs::write(&scene, scene_text).unwrap();

    let ctx = |time: f64| Context {
        time,
        ..Context::default()
    };
    // Strict snapshot at count=2: its trial frame hits count=3 and divides by zero.
    let mut session = Session::open(&scene, None, 1 << 20);
    session.sync_settled();
    session.evaluate(&ctx(0.0)).unwrap();
    session.evaluate(&ctx(0.1)).unwrap();
    let strict_at_two = session.snapshot().unwrap();
    assert!(
        strict_at_two
            .documents
            .iter()
            .any(|(p, _)| p == Path::new("helpers/extra.ent"))
    );

    // Move to a relaxed check that drops helpers/extra.ent, and remove it.
    let check_relaxed = "kernel t.check@1 { requires { field.read; field.write; } input count: Rows<Int>; output result: Rows<Int>; compute { return 100 / (at(count, 0) - 1000000); } }\n";
    std::fs::write(dir.join("kernels/check.ent"), check_relaxed).unwrap();
    std::fs::remove_dir_all(dir.join("helpers")).unwrap();
    let bump = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
    std::fs::File::options()
        .write(true)
        .open(dir.join("kernels/check.ent"))
        .unwrap()
        .set_modified(bump)
        .unwrap();
    session.sync_settled();
    session.evaluate(&ctx(0.2)).unwrap();

    // Leave a half-typed edit waiting on disk in kernels/check.ent.
    let half = format!("{check_relaxed}kernel oops {{");
    std::fs::write(dir.join("kernels/check.ent"), &half).unwrap();
    let bump2 = bump + std::time::Duration::from_secs(2);
    std::fs::File::options()
        .write(true)
        .open(dir.join("kernels/check.ent"))
        .unwrap()
        .set_modified(bump2)
        .unwrap();

    let (revision, _) = session.position();
    let refused = session.restore(
        &strict_at_two,
        Laws::Current,
        Structure::Snapshot,
        &ctx(0.3),
    );
    assert!(refused.is_err(), "{refused:?}");

    // Half-typed edit stands on disk, recreated helper file & empty dir are gone.
    assert_eq!(
        std::fs::read_to_string(dir.join("kernels/check.ent")).unwrap(),
        half,
        "half-typed edit on disk stands"
    );
    assert!(
        !dir.join("helpers/extra.ent").exists(),
        "recreated file must be removed on refused restore"
    );
    assert!(
        !dir.join("helpers").exists(),
        "recreated empty directory must be removed on refused restore"
    );
    // Standing relaxed world keeps evaluating cleanly and snapshots clean accepted docs.
    session
        .evaluate(&ctx(0.4))
        .expect("standing relaxed world runs on");
    let after_snap = session.snapshot().unwrap();
    assert_eq!(
        after_snap.documents,
        vec![
            (PathBuf::from("kernels/check.ent"), check_relaxed.to_owned()),
            (PathBuf::from("kernels/tally.ent"), tally.to_owned()),
        ]
    );
    assert!(
        session
            .attempts_since(revision)
            .iter()
            .any(|attempt| format!("{attempt:?}").contains("snapshot")),
        "refused restore is recorded"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Older v1 snapshots without a `documents` array remain valid, and snapshots
/// carrying escaping, absolute, root-colliding, replay, or duplicate document
/// paths are refused without touching disk.
#[test]
fn older_v1_snapshots_without_documents_restore_and_bad_document_paths_are_refused() {
    let scene = tally_world("snap-compat-paths", 1_000_000);
    let dir = scene.parent().unwrap().to_path_buf();
    let original_scene = std::fs::read_to_string(&scene).unwrap();
    let original_lib = std::fs::read_to_string(dir.join("lib.ent")).unwrap();

    let taken = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "snapshot" }),
        ],
    )[1]["ok"]
        .clone();

    // Strip `documents` to emulate an older v1 snapshot.
    let mut legacy = taken.clone();
    legacy.as_object_mut().unwrap().remove("documents");
    let edited_scene = original_scene.replace("1000000", "2000000");
    std::fs::write(&scene, &edited_scene).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "restore", "snapshot": legacy, "laws": "snapshot", "structure": "snapshot" }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
        ],
    );
    assert!(responses[0].get("error").is_none(), "{}", responses[0]);
    assert!(responses[1].get("error").is_none(), "{}", responses[1]);
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), original_scene);

    // Every invalid document path is refused before touching disk.
    let bad_cases = [
        vec![json!({ "path": "../escape.ent", "text": original_lib })],
        vec![json!({ "path": "/tmp/absolute.ent", "text": original_lib })],
        vec![json!({ "path": "scene.esn", "text": original_scene })],
        vec![json!({ "path": "tests/run.replay", "text": "scene \"../scene.esn\"\n" })],
        vec![
            json!({ "path": "lib.ent", "text": original_lib }),
            json!({ "path": "lib.ent", "text": original_lib }),
        ],
    ];
    for (idx, docs) in bad_cases.into_iter().enumerate() {
        let mut bad = taken.clone();
        bad["documents"] = Json::Array(docs);
        bad["scene"]["text"] = json!(edited_scene);
        let responses = talk(
            &scene,
            &[json!({
                "id": 1,
                "op": "restore",
                "snapshot": bad,
                "laws": "snapshot",
                "structure": "snapshot"
            })],
        );
        assert!(
            responses[0].get("error").is_some(),
            "case {idx} should be refused: {}",
            responses[0]
        );
        assert_eq!(
            std::fs::read_to_string(&scene).unwrap(),
            original_scene,
            "case {idx} must not touch disk"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("lib.ent")).unwrap(),
            original_lib,
            "case {idx} must not touch lib.ent"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A scene edited on disk and found by a request's sync is its document's
/// change; a composed scene is the request's. `document` by version reads
/// scenes only.
#[test]
fn a_change_found_on_disk_is_its_documents_and_versions_name_scenes() {
    let scene = tally_world("provenance", 1_000_000);
    let first = std::fs::read_to_string(&scene).unwrap();
    let mut child = talk(
        &scene,
        &[json!({ "id": 1, "op": "kernel", "kernel": "t.tally@1" })],
    );
    let tally_digest = format!(
        "{:016x}",
        entelechy_session::history::digest(child.remove(0)["ok"]["source"].as_str().unwrap())
    );
    std::fs::write(&scene, format!("{first}// edited on disk\n")).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "status" }),
            json!({ "id": 2, "op": "document", "version": tally_digest }),
            json!({ "id": 3, "op": "compose", "text": first }),
            json!({ "id": 4, "op": "history" }),
        ],
    );
    assert!(
        responses[1].get("error").is_some(),
        "a Kernel's source is no scene: {}",
        responses[1]
    );
    let scenes: Vec<&Json> = responses[3]["ok"]["changes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "scene")
        .collect();
    assert!(
        scenes[0]["origin"]["document"].as_str().is_some(),
        "{:?}",
        scenes
    );
    assert_eq!(
        scenes.last().unwrap()["origin"],
        json!({ "protocol": "stdin" })
    );
    // Edited on disk and found by a protocol sync: its document's.
    let runtime = entelechy_session::Session::runtime_for("cpu", Default::default()).unwrap();
    let mut session = entelechy_session::Session::open_with(&scene, None, runtime);
    session.sync();
    session.act_for(entelechy_session::Origin::Protocol("socket 1".into()));
    std::fs::write(&scene, format!("{first}// edited again\n")).unwrap();
    let file = std::fs::File::options().write(true).open(&scene).unwrap();
    file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(2))
        .unwrap();
    session.sync();
    let found = session
        .changes_since(0)
        .into_iter()
        .rev()
        .find(|r| matches!(r.change, entelechy_session::Change::Scene { .. }));
    assert_eq!(
        found.unwrap().origin,
        entelechy_session::Origin::Document(scene.clone())
    );
    let _ = std::fs::remove_dir_all(scene.parent().unwrap());
}

/// `reset` with a `node` restarts that port; history names it.
#[test]
fn a_reset_can_start_one_port_again_and_leave_the_rest() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-reset-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.esn");
    std::fs::write(
        &scene,
        "kernel t.zero@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.0; } }
kernel t.count@1 { requires { field.read; field.write; } input previous: Rows<Float>; output result: Rows<Float>; compute { return sample(previous) + 1.0; } }
node seed: t.zero@1 { domain = 1; }
node a: t.count@1 { previous <~ a.result from seed.result; }
node b: t.count@1 { previous <~ b.result from seed.result; }
output a <- a.result;
output b <- b.result;
",
    )
    .unwrap();
    let responses = talk(
        &scene,
        &[
            // Three frames, each an evaluation.
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 3, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 4, "op": "reset", "node": "a" }),
            json!({ "id": 5, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 6, "op": "read", "node": "a" , "format": "words" }),
            json!({ "id": 7, "op": "read", "node": "b" , "format": "words" }),
            json!({ "id": 8, "op": "reset", "node": "seed" }),
            json!({ "id": 9, "op": "reset", "port": "result" }),
            json!({ "id": 10, "op": "reset", "node": "a", "port": 3 }),
            json!({ "id": 11, "op": "reset" }),
            json!({ "id": 12, "op": "history" }),
        ],
    );
    let ok = |i: usize| -> &Json {
        assert!(responses[i].get("error").is_none(), "{}", responses[i]);
        &responses[i]["ok"]
    };
    let failed = |i: usize| -> &str {
        responses[i]["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{}", responses[i]))
    };
    assert_eq!(
        ok(3),
        &json!({ "reset": true, "node": "a", "port": "result" })
    );
    let value = |i: usize| {
        let bytes = entelechy_formats::base64::unbase64(ok(i)["data"].as_str().unwrap()).unwrap();
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    assert_eq!((value(5), value(6)), (1.0, 4.0), "a again, b on");
    assert!(failed(7).contains("is not state"), "{}", failed(7));
    assert!(failed(8).contains("name the node"), "{}", failed(8));
    assert!(
        failed(9).contains("`port` is string, not 3"),
        "{}",
        failed(9)
    );
    assert_eq!(ok(10), &json!({ "reset": true }));
    let changes = ok(11)["changes"].as_array().unwrap();
    let resets: Vec<&Json> = changes.iter().filter(|c| c["kind"] == "reset").collect();
    assert_eq!(
        resets.len(),
        2,
        "the refused ones moved nothing: {changes:?}"
    );
    assert_eq!(resets[0]["node"], "a");
    assert_eq!(resets[0]["port"], "result");
    assert!(resets[1].get("node").is_none(), "{}", resets[1]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An impossible edit, or a result that does not load, leaves the
/// document as it was.
#[test]
fn compose_edits_the_document_where_it_changes() {
    let dir = scratch_in("-compose-edits");
    let scene = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene).unwrap();
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "document" }),
            // A member changed, a node added, the output moved to it.
            json!({ "id": 2, "op": "compose", "edits": [
                { "node": "life", "member": "brush", "text": "brush = 3.0;" },
                { "node": "dim", "text": "node dim: life.show@1 { cells <- life.result; }" },
                { "output": "result", "text": "output result <- dim.result;" },
            ] }),
            json!({ "id": 3, "op": "document" }),
            json!({ "id": 4, "op": "evaluate", "time": 0.0 }),
            // Removing a node another reads does not load.
            json!({ "id": 5, "op": "compose", "edits": [ { "node": "life", "text": null } ] }),
            // An impossible edit writes nothing, the others with it.
            json!({ "id": 6, "op": "compose", "edits": [
                { "node": "life", "member": "brush", "text": "brush = 9.0;" },
                { "node": "nowhere", "text": null },
            ] }),
            json!({ "id": 7, "op": "compose", "edits": [ { "node": "life", "member": "brush" } ] }),
            json!({ "id": 8, "op": "compose", "edits": [ { "output": "result", "member": "x", "text": "x = 1;" } ] }),
            json!({ "id": 9, "op": "compose", "text": original, "edits": [] }),
            json!({ "id": 10, "op": "document" }),
        ],
    );
    let ok = |i: usize| -> &Json {
        assert!(responses[i].get("error").is_none(), "{}", responses[i]);
        &responses[i]["ok"]
    };
    let failed = |i: usize| -> &str {
        responses[i]["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{}", responses[i]))
    };
    let edited = original
        .replace("brush = 2.0;", "brush = 3.0;")
        .replace(
            "node show: life.show@1 {\n    cells <- life.result;\n}\n",
            "node show: life.show@1 {\n    cells <- life.result;\n}\n\nnode dim: life.show@1 { cells <- life.result; }\n",
        )
        .replace("output result <- show.result;", "output result <- dim.result;");
    assert!(
        ok(1)["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "scene_loaded"),
        "{}",
        ok(1)
    );
    // Written as the edits say, the top comment kept.
    assert_eq!(ok(2)["text"], edited);
    assert_eq!(ok(2)["version"], ok(1)["version"]);
    ok(3);
    // Refused, with the text the edits made, which its line counts in.
    let refused = &responses[4]["error"];
    assert!(
        refused["text"]
            .as_str()
            .is_some_and(|t| !t.contains("node life:")),
        "{refused}"
    );
    assert!(
        refused["message"]
            .as_str()
            .is_some_and(|m| m.contains("`life.result`")),
        "{refused}"
    );
    assert!(
        failed(5).contains("edit 1: there is no node `nowhere` to remove"),
        "{}",
        failed(5)
    );
    assert!(failed(6).contains("needs `text`"), "{}", failed(6));
    assert!(
        failed(7).contains("only a node has members"),
        "{}",
        failed(7)
    );
    assert!(failed(8).contains("not both"), "{}", failed(8));
    assert_eq!(ok(9)["text"], edited, "nothing refused reached the disk");
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), edited);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `param` reaches only a declared `param`; a node's own value changes by
/// editing the document.
#[test]
fn a_nodes_own_value_is_the_documents() {
    let dir = scratch_in("-node-values");
    let scene = dir.join("scene.esn");
    let brush = |graph: &Json| {
        graph["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["id"] == "life")
            .map(|n| n["params"]["brush"].clone())
            .unwrap()
    };
    let responses = talk(
        &scene,
        &[
            // `brush` is life's own value, not a scene param.
            json!({ "id": 1, "op": "param", "name": "brush", "value": 5.0 }),
            json!({ "id": 2, "op": "graph" }),
            // An edit of the node changes it in the document.
            json!({ "id": 3, "op": "compose", "edits": [
                { "node": "life", "member": "brush", "text": "brush = 5.0;" },
            ] }),
            json!({ "id": 4, "op": "graph" }),
            json!({ "id": 5, "op": "sync" }),
            json!({ "id": 6, "op": "graph" }),
            // A declared param reaches the node naming it; the document
            // stays as written.
            json!({ "id": 7, "op": "compose", "edits": [
                { "param": "size", "text": "param size: Float = 2.0;" },
                { "node": "life", "member": "brush", "text": "brush = size;" },
            ] }),
            json!({ "id": 8, "op": "document" }),
            json!({ "id": 9, "op": "param", "name": "size", "value": 7.0 }),
            json!({ "id": 10, "op": "graph" }),
            json!({ "id": 11, "op": "document" }),
            json!({ "id": 12, "op": "param", "name": "sise", "value": 7.0 }),
            // The name is judged before the value.
            json!({ "id": 13, "op": "param", "name": "brush", "value": "big" }),
            json!({ "id": 14, "op": "param", "name": "size", "value": "big" }),
        ],
    );
    let ok = |i: usize| -> &Json {
        assert!(responses[i].get("error").is_none(), "{}", responses[i]);
        &responses[i]["ok"]
    };
    let refused = responses[0]["error"]["message"].as_str().unwrap();
    assert!(
        refused.contains("`brush` is not a param the scene declares")
            && refused.contains("node `life` sets its own `brush`")
            && refused.contains("member `brush`"),
        "{refused}"
    );
    assert_eq!(
        brush(ok(1)),
        json!(2.0),
        "the refused param reached nothing"
    );
    ok(2);
    assert_eq!(brush(ok(3)), json!(5.0));
    assert!(ok(4)["events"].as_array().unwrap().is_empty(), "{}", ok(4));
    assert_eq!(brush(ok(5)), json!(5.0), "read again, the document says 5");
    ok(6);
    let version = ok(7)["version"].clone();
    assert!(ok(7)["text"].as_str().unwrap().contains("brush = size;"));
    assert_eq!(ok(8)["value"], json!(7.0));
    assert_eq!(brush(ok(9)), json!({ "param": "size" }));
    let size = ok(9)["params"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "size")
        .unwrap()
        .clone();
    assert_eq!(
        (size["default"].clone(), size["value"].clone()),
        (json!(2.0), json!(7.0))
    );
    assert_eq!(
        ok(10)["version"],
        version,
        "a param is not written into the document"
    );
    let near = responses[11]["error"]["message"].as_str().unwrap();
    assert!(near.contains("did you mean `size`?"), "{near}");
    let elsewhere = responses[12]["error"]["message"].as_str().unwrap();
    assert!(
        elsewhere.contains("node `life` sets its own `brush`"),
        "{elsewhere}"
    );
    let typed = responses[13]["error"]["message"].as_str().unwrap();
    assert!(
        typed.starts_with("param `size` is of type Float;"),
        "{typed}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A composed text whose Kernel needs an ungranted capability is refused
/// before reaching the disk.
#[test]
fn a_scene_update_that_cannot_run_leaves_the_scene_running() {
    let dir = scratch_in("-atomic-scene");
    let scene = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene).unwrap();
    let wanting = original.replace(
        "output result <- show.result;",
        "node t: kernel { requires { field.read; field.write; time.read; } input source: Image <- show.result; output result: Image; compute { let c = sample(source); return vec4(c.r * time(), c.g, c.b, 1.0); } }\noutput result <- t.result;",
    );
    assert_ne!(wanting, original);
    let responses = talk_with(
        &scene,
        &["--grant", "field.read,field.write,input.read"],
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0 }),
            json!({ "id": 2, "op": "compose", "text": wanting }),
            json!({ "id": 3, "op": "evaluate", "time": 0.1 }),
        ],
    );
    let refused = &responses[1]["error"];
    assert!(
        refused["message"]
            .as_str()
            .is_some_and(|m| m.contains("does not grant")),
        "{refused}"
    );
    assert!(responses[2].get("error").is_none(), "{}", responses[2]);
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), original);

    let _ = std::fs::remove_dir_all(&dir);
}

/// A composed document cannot widen what a served scene may read; a file
/// outside is refused before anything is read.
#[test]
fn a_composed_scene_cannot_widen_what_it_may_read() {
    let dir = scratch_in("-held-reads");
    let outside = std::env::temp_dir().join(format!("entelechy-outside-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&outside);
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("far.ent"), "kernel far.away@1 { requires { field.write; } output result: Image; compute { return vec4(1.0, 0.0, 0.0, 1.0); } }").unwrap();
    std::fs::write(outside.join("secret.txt"), "not for the agent").unwrap();
    let scene = dir.join("scene.esn");
    let original = std::fs::read_to_string(&scene).unwrap();
    let using = format!(
        "use \"{}/\";\n{original}",
        outside.display().to_string().replace('\\', "/")
    );
    let placing = format!(
        "{original}\nnode far: graph \"{}\" {{ }}\n",
        outside
            .join("secret.txt")
            .display()
            .to_string()
            .replace('\\', "/")
    );
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "compose", "text": using }),
            json!({ "id": 2, "op": "compose", "text": placing }),
            json!({ "id": 3, "op": "kernels" }),
        ],
    );
    for response in &responses[..2] {
        let answer = &response["error"];
        let message = answer["message"].as_str().unwrap_or_default();
        assert!(message.contains("is not read"), "{message}");
        assert!(
            !message.contains("not for the agent"),
            "nothing of the file is said: {message}"
        );
    }
    assert!(
        !responses[2].to_string().contains("far.away"),
        "{}",
        responses[2]
    );
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), original);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}

#[test]
fn a_native_operation_is_neither_retired_nor_replaced() {
    let dir = scratch_in("-native-kept");
    let replacement = "kernel native.rasterize@1 { requires { field.read; field.write; } input source: Image; output result: Image; compute { return sample(source); } }";
    let responses = talk(
        &dir.join("scene.esn"),
        &[
            json!({ "id": 1, "op": "retire", "kernel": "native.rasterize@1" }),
            json!({ "id": 2, "op": "publish", "source": replacement, "expect": "any" }),
            json!({ "id": 3, "op": "publish", "source": replacement, "expect": "absent" }),
            json!({ "id": 4, "op": "kernel", "kernel": "native.rasterize@1" }),
        ],
    );
    let retired = responses[0]["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(retired.contains("native operation"), "{}", responses[0]);
    for i in [1, 2] {
        assert!(responses[i].get("error").is_some(), "{}", responses[i]);
    }
    assert_eq!(responses[3]["ok"]["generation"], 0, "{}", responses[3]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The interpreter with a slow prepare, so an off-frame replacement is
/// still preparing after its request is read.
struct Slow;

impl entelechy_kernel::Backend for Slow {
    fn name(&self) -> &'static str {
        "slow"
    }

    fn prepare(
        &self,
        module: &entelechy_kernel::Validated,
    ) -> Result<Box<dyn entelechy_kernel::Prepared>, String> {
        std::thread::sleep(std::time::Duration::from_millis(40));
        entelechy_kernel::Backend::prepare(&entelechy_cpu::CpuBackend, module)
    }

    fn execute(
        &self,
        prepared: &dyn entelechy_kernel::Prepared,
        module: &entelechy_kernel::Validated,
        invocation: &entelechy_kernel::Invocation,
        scope: &mut entelechy_kernel::Scope<'_>,
    ) -> Result<Vec<entelechy_kernel::Handle>, entelechy_kernel::ExecutionError> {
        entelechy_kernel::Backend::execute(
            &entelechy_cpu::CpuBackend,
            prepared,
            module,
            invocation,
            scope,
        )
    }
}

/// Meanwhile other connections are answered at once; only later requests
/// on its own connection wait.
#[test]
fn a_change_is_answered_once_it_stands_and_nothing_waits_for_it() {
    use entelechy_protocol::{Answers, Incoming, Reply};
    use std::sync::mpsc::{Receiver, channel};
    let dir = scratch_in("-later");
    let scene = dir.join("scene.esn");
    let text = |red: &str| {
        format!(
            "node wave: kernel k.wave@1 {{ requires {{ field.write; }} output result: Image; domain = vec2(4, 4); compute {{ return vec4({red}, 0.5, 0.25, 1.0); }} }}\noutput result <- wave.result;\n"
        )
    };
    std::fs::write(&scene, text("0.1")).unwrap();
    let runtime = entelechy_kernel::Runtime::with_backend(1 << 20, Box::new(Slow));
    let mut session = entelechy_session::Session::open_with(&scene, None, runtime);
    session.sync();
    session.set_background(true);
    let mut answers = Answers::new();
    let connection = |from: &str| {
        let (send, receive) = channel::<String>();
        (from.to_owned(), send, receive)
    };
    let (agent, to_agent, agent_hears) = connection("socket 1");
    let (other, to_other, other_hears) = connection("socket 2");
    let ask = |answers: &mut Answers,
               session: &mut entelechy_session::Session,
               from: &str,
               to: &std::sync::mpsc::Sender<String>,
               request: Json| {
        let incoming = Incoming::new(
            &request.to_string(),
            Reply::Connection(to.clone()),
            false,
            from.to_owned(),
        );
        answers.answer(session, incoming);
    };
    let heard = |receiver: &Receiver<String>| -> Option<Json> {
        receiver
            .try_recv()
            .ok()
            .map(|line| serde_json::from_str(&line).unwrap())
    };
    let wait = |answers: &mut Answers,
                session: &mut entelechy_session::Session,
                receiver: &Receiver<String>|
     -> Json {
        for _ in 0..10_000 {
            answers.poll(session);
            if let Some(answer) = heard(receiver) {
                return answer;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("never answered");
    };

    ask(
        &mut answers,
        &mut session,
        &agent,
        &to_agent,
        json!({ "id": 1, "op": "compose", "text": text("0.9") }),
    );
    ask(
        &mut answers,
        &mut session,
        &agent,
        &to_agent,
        json!({ "id": 2, "op": "status" }),
    );
    ask(
        &mut answers,
        &mut session,
        &other,
        &to_other,
        json!({ "id": 3, "op": "status" }),
    );
    assert!(answers.waiting(), "the compose waits for its Kernel");
    assert!(
        heard(&agent_hears).is_none(),
        "nor is what came after it answered"
    );
    let now = heard(&other_hears).expect("another connection is answered at once");
    assert_eq!(now["id"], 3);
    let composed = wait(&mut answers, &mut session, &agent_hears);
    assert_eq!(composed["id"], 1, "{composed}");
    let kinds: Vec<&str> = composed["ok"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|event| event["kind"].as_str())
        .collect();
    assert!(
        kinds.contains(&"published") && kinds.contains(&"scene_loaded"),
        "{kinds:?}"
    );
    assert_eq!(
        heard(&agent_hears).expect("then what came after it")["id"],
        2
    );

    let source = "kernel k.wave@1 { requires { field.write; } output result: Image; compute { return vec4(0.3, 0.5, 0.25, 1.0); } }";
    ask(
        &mut answers,
        &mut session,
        &agent,
        &to_agent,
        json!({ "id": 4, "op": "publish", "source": source, "expect": "any" }),
    );
    assert!(answers.waiting());
    ask(
        &mut answers,
        &mut session,
        &other,
        &to_other,
        json!({ "id": 5, "op": "status" }),
    );
    assert_eq!(heard(&other_hears).expect("answered at once")["id"], 5);
    let published = wait(&mut answers, &mut session, &agent_hears);
    assert_eq!(published["id"], 4, "{published}");
    assert!(
        published["ok"]["generation"].as_u64().unwrap() >= 2,
        "{published}"
    );
    assert!(!answers.waiting());
    let _ = std::fs::remove_dir_all(&dir);
}

/// An evaluation asked to `measure` waits for the device at every node and
/// says so; the next is not measured.
#[test]
fn an_evaluation_measures_its_nodes_when_asked_and_only_then() {
    let dir = scratch_in("-measure");
    let scene = dir.join("scene.esn");
    let responses = talk(
        &scene,
        &[
            json!({ "id": 1, "op": "evaluate", "time": 0.0, "measure": true }),
            json!({ "id": 2, "op": "evaluate", "time": 0.1 }),
            json!({ "id": 3, "op": "quit" }),
        ],
    );
    let measured = &responses[0]["ok"];
    assert_eq!(measured["measured"], true, "{measured}");
    assert!(
        !measured["timings"].as_array().unwrap().is_empty(),
        "{measured}"
    );
    assert_eq!(responses[1]["ok"]["measured"], false, "{}", responses[1]);
}

/// A refusal a `use` mends carries the mending as `fix`, an item of
/// `documents` handed back as it is: the change's own text with the item
/// added when the change wrote the document, else `edits` of the document
/// on disk; a scene refused as it syncs says it with the rejection.
/// Composed in their items' place, they land.
#[test]
fn a_refusal_a_use_mends_hands_back_the_change_that_mends_it() {
    let dir = std::env::temp_dir().join(format!("entelechy-protocol-fix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let kernel = |name: &str, body: &str| {
        format!(
            "kernel t.{name}@1 {{ requires {{ field.write; }} output result: Rows<Float>; compute {{ return {body}; }} }}\n"
        )
    };
    for (file, text) in [
        (
            "c.ent",
            format!(
                "fn deep() -> Float {{ return 3.0; }}\n{}",
                kernel("deep", "deep()")
            ),
        ),
        (
            "b.ent",
            "use \"c.ent\";\nfn mid() -> Float { return deep(); }\n".to_owned(),
        ),
        ("a.ent", format!("use \"b.ent\";\n{}", kernel("k", "mid()"))),
        (
            "scene.esn",
            "use \"a.ent\";\nnode k: t.k@1 { domain = 1; }\noutput result <- k.result;\n"
                .to_owned(),
        ),
    ] {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let scene = dir.join("scene.esn");
    let wanted = format!("use \"b.ent\";\n{}", kernel("k", "deep()"));
    let refused = talk_in(
        &scene,
        &[],
        &[],
        &[
            // A's new text calls what only b's `use` reaches; the scene
            // places what only a's `use` reaches.
            json!({ "id": 1, "op": "compose", "documents": [{ "path": "a.ent", "text": wanted }] }),
            json!({ "id": 2, "op": "compose", "edits": [
                { "node": "d", "text": "node d: t.deep@1 { domain = 1; }" },
            ] }),
        ],
    );
    let fix = &refused[0]["error"]["fix"];
    assert!(
        fix["path"].as_str().unwrap().ends_with("a.ent"),
        "{}",
        refused[0]
    );
    assert_eq!(
        fix["text"],
        format!("use \"b.ent\";\nuse \"c.ent\";\n{}", kernel("k", "deep()"))
    );
    assert_eq!(fix.get("edits"), None, "{fix}");
    // Written, the scene is refused as it syncs; the refusal says the
    // edits of the scene on disk that mend it.
    let rejected = refused[1]["ok"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "rejected")
        .unwrap_or_else(|| panic!("{}", refused[1]));
    let on_disk = &rejected["fix"];
    assert!(
        on_disk["path"].as_str().unwrap().ends_with("scene.esn"),
        "{rejected}"
    );
    assert_eq!(
        on_disk["edits"],
        json!([{ "use": "c.ent", "text": "use \"c.ent\";" }])
    );

    let mended = talk_in(
        &scene,
        &[],
        &[],
        &[
            json!({ "id": 1, "op": "compose", "documents": [fix, on_disk] }),
            json!({ "id": 2, "op": "evaluate" }),
            json!({ "id": 3, "op": "read", "format": "summary" }),
        ],
    );
    assert_eq!(mended[0]["ok"]["written"], true, "{}", mended[0]);
    assert_eq!(
        mended[2]["ok"]["summary"][0]["max"].as_f64(),
        Some(3.0),
        "{}",
        mended[2]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
