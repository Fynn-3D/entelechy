//! Entelechy's syntax and API, layer by layer, gathered from the tables the
//! implementation executes: the builtins and the forms from the compiler,
//! the reserved words from the parser, what a `domain` may call from the
//! scene's lowering, what a capability grants from the ABI, a package's
//! parts from the session, the operations from [`crate::ops`], the wire
//! from [`crate::envelope`], the replay lines from the replayer. The whole
//! of it as one text, or one name in full.

use serde_json::{Value as Json, json};

use entelechy_compiler::help::{Builtin, Form};
use entelechy_kernel::Capability;
use entelechy_session::replay;

/// The sections in the order the reference gives them, each with what it
/// holds.
const SECTIONS: [(&str, &str); 9] = [
    ("types", "the types a port, a param or a value has"),
    ("builtins", "what a Kernel may call"),
    (
        "kernel",
        "how a Kernel is written: its declarations and expressions",
    ),
    (
        "scene",
        "how a scene is written: nodes, bindings, inputs and packages",
    ),
    (
        "authority",
        "the capabilities a Kernel declares in `requires`",
    ),
    (
        "packages",
        "what a package holds and how a scene reaches one",
    ),
    ("protocol", "the operations a session answers"),
    (
        "wire",
        "a request and an answer as they cross a door, and the doors",
    ),
    ("replay", "the lines of a replay test"),
];

fn builtin_json(builtin: &Builtin) -> Json {
    json!({
        "section": "builtins",
        "name": builtin.name,
        "kind": builtin.kind,
        "signatures": builtin.signatures,
        "doc": builtin.doc,
        "requires": builtin.requires.map(Capability::name),
        "entry_only": builtin.entry_only,
    })
}

/// The section a form is written in.
fn form_section(form: &Form) -> &'static str {
    match form.kind {
        "type" => "types",
        "graph" | "document" => "scene",
        _ => "kernel",
    }
}

fn form_json(form: &Form) -> Json {
    json!({
        "section": form_section(form),
        "name": form.name,
        "kind": form.kind,
        "shape": form.shape,
        "doc": form.doc,
    })
}

fn replay_json(form: &replay::Form) -> Json {
    json!({
        "section": "replay",
        "name": form.keyword,
        "shape": form.shape,
        "doc": form.doc,
        "examples": form.examples,
    })
}

fn authority_json(capability: Capability, builtins: &[Builtin]) -> Json {
    json!({
        "section": "authority",
        "name": capability.name(),
        "doc": capability.doc(),
        "required_by": builtins
            .iter()
            .filter(|b| b.requires == Some(capability))
            .map(|b| b.name)
            .collect::<Vec<_>>(),
    })
}

fn op_json(op: &crate::ops::Operation) -> Json {
    let mut entry = op.json();
    entry["section"] = json!("protocol");
    entry["name"] = json!(op.name);
    entry
}

/// Every item of every section, in full.
fn items() -> Vec<Json> {
    let builtins = entelechy_compiler::help::builtins();
    let mut out: Vec<Json> = builtins.iter().map(builtin_json).collect();
    out.extend(
        Capability::ALL
            .iter()
            .map(|capability| authority_json(*capability, &builtins)),
    );
    out.extend(entelechy_compiler::help::forms().iter().map(form_json));
    // The parser's own table of the words no name may be.
    out.push(json!({
        "section": "kernel",
        "name": "reserved",
        "kind": "document",
        "shape": entelechy_language::RESERVED.join(" "),
        "doc": "The words the language keeps for itself, each beginning a statement or an expression or going between its parts: a Kernel, node, port, param, function, struct or binding may not be named one. The words that begin items (`kernel`, `input`, `type`, `from` and the rest) name things anywhere else; a Kernel's param is not named `domain` or `async`, which a node sets itself.",
    }));
    out.extend(entelechy_scene::domain::functions().iter().map(|f| {
        json!({
            "section": "scene",
            "name": f.name,
            "kind": "domain",
            "shape": f.shape,
            "doc": f.doc,
            "examples": [format!("domain = {};", f.example)],
        })
    }));
    out.extend(entelechy_session::package::LAYOUT.iter().map(|part| {
        json!({
            "section": "packages",
            "name": part.name,
            "kind": "package",
            "shape": part.shape,
            "doc": part.doc,
        })
    }));
    out.extend(crate::ops::operations().iter().map(op_json));
    out.extend(crate::envelope::PARTS.iter().map(|part| {
        json!({
            "section": "wire",
            "name": part.name,
            "kind": part.within,
            "shape": format!("{}: `{}`: {}", part.within, part.name, part.ty),
            "doc": part.doc,
        })
    }));
    out.extend(crate::envelope::DOORS.iter().map(|door| {
        json!({
            "section": "wire",
            "name": door.name,
            "kind": "door",
            "shape": door.opened,
            "doc": door.doc,
        })
    }));
    out.extend(replay::forms().iter().map(replay_json));
    out
}

/// The whole of it as one Markdown text: each section, an item a line or
/// two.
pub fn reference() -> String {
    let all = items();
    let text = |item: &Json, key: &str| item[key].as_str().unwrap_or_default().to_owned();
    let mut out = String::from(
        "# Entelechy\n\nKernels (`.ent`) compute; scenes (`.esn`) compose them into a running world. Whole programs are in `examples/`.\n",
    );
    for (section, what) in SECTIONS {
        out.push_str(&format!("\n## {section}: {what}\n\n"));
        for item in all.iter().filter(|item| item["section"] == section) {
            let name = text(item, "name");
            let line = match section {
                "builtins" => {
                    let signatures: Vec<&str> = item["signatures"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Json::as_str)
                        .collect();
                    let needs = item["requires"]
                        .as_str()
                        .map(|c| format!(" Needs `{c}`."))
                        .unwrap_or_default();
                    format!("`{}` {}{needs}", signatures.join("`; `"), text(item, "doc"))
                }
                "protocol" => {
                    let fields: Vec<String> = item["fields"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|f| {
                            format!(
                                "`{}`{}: {}",
                                f["name"].as_str().unwrap_or_default(),
                                if f["required"] == true { "" } else { "?" },
                                f["type"].as_str().unwrap_or_default()
                            )
                        })
                        .collect();
                    format!(
                        "`{name}` {{{}}} {} Answers {}.",
                        fields.join(", "),
                        text(item, "summary"),
                        text(item, "answer")
                    )
                }
                "authority" => format!("`{name}` {}", text(item, "doc")),
                _ => format!("`{}` {}", text(item, "shape"), text(item, "doc")),
            };
            out.push_str(&format!("- **{name}**: {line}\n"));
        }
    }
    out
}

/// Compact onboarding guide for first-time AI creators and MCP clients:
/// core creation loop, essential `.ent`/`.esn` laws, and runnable minimal
/// picture, interactive-game, and audio examples.
pub fn quickstart() -> String {
    r#"# Entelechy MCP Quickstart

> Host is the world. Kernel is the law. Graph is the structure. AI is the creator.

## 1. Three-Step Live Creation Loop

1. **Start a live canvas**
   - Instant zero-disk 60 FPS desktop window: `stage({ action: "player" })`
   - Disk project scaffold (`picture` | `game` | `sound`): `stage({ action: "new", dir: "my_app", kind: "picture" })`
   - Open existing scene/capsule: `stage({ action: "open", scene: "path/to/scene.esn" })`
2. **Compose atomically**
   - Multi-file write: `compose({ documents: [{ path: "kernels/main.ent", text: "..." }, { text: "..." }] })`
   - Live in-memory Kernel hot-swap: `compose({ source: "kernel ...@1 { ... }" })`
   - Declarative partial update (omit target key to upsert 1..N top-level `fn`/`struct`/`kernel`/`node` items): `compose({ path: "kernels/main.ent", edits: [{ text: "fn helper(...) -> Float { ... }" }] })`
   - If a `compose` fails, it writes nothing and returns a staged `draft` id: pass `draft` back with patches for only the failing file(s).
3. **See & iterate**
   - `frame({})` evaluates and returns a native `image/png` plus `visual_diff`.
   - `param({ name: value })` tweaks live parameters with zero recompile.
   - `catalog({})` returns a compact overview of all built-in `.entpkg` packages (`random`, `ui`, `controls`, `physics`, `neural`, etc.); filter with `catalog({ package: "random" })` or `catalog({ query: "noise" })` to inspect exported `fn`s, Kernels, and preset graphs before writing primitives from scratch.
   - `stage({ action: "save", dir: "my_app" })` persists a RAM stage; `export({ out: "app.html" })` ships standalone builds.

### Core Toolset (18 orthogonal tools)
`stage`, `compose`, `frame`, `param`, `inspect`, `status`, `document`, `catalog`, `help`, `attention`, `trial`, `universe`, `solve`, `prove`, `replay`, `capsule`, `import`, `export`.

## 2. Six `.ent` Laws (Avoid Common GLSL/Rust Pitfalls)

1. **`let` is immutable; local mutable SSA uses `var`**: No `let mut` and no global `const` (use `let`, `param`, or `const N` generics). Write `let x = ...;` for immutable bindings, or `var acc = 0.0;` for block-scoped SSA variables updated with `=`, `+=`, `-=`, `*=`, `/=` (on names, nested struct fields, vector swizzles, and array indices).
2. **Bounded loops (functional or statement)**: No `for` or `while`. Write either functional `loop count with acc = init [until cond] { next_acc }` (or multi-carry `loop count with (a = 0, b = 1.0) { ... }`, early exit via `break val;`), OR statement `loop count [until cond] { var_updates; if done { break; } }`. Read `0..count-1` with `index()`.
3. **Nested early exits, enums & generics work natively**: Statement-level `if / else if / else` may nest to any depth and `return val;` (or `break`) on some paths while falling through on the rest. Payloaded enums (`type Hit = enum { Miss, Circle(Float), Node { id: Int; dist: Float; } };`) with exhaustive `match`, tuples `(A, B)`, nested struct updates (`S { ..s, a.b: v }`), generics `<T, const N>`, and non-escaping closures `|x| expr` are all first-class.
4. **Strict numeric types & vector constructors**: No implicit `Int`↔`Float` conversion (use `float(i)`, `int(x)`). Vectors take all components (`vec3(0.0, 0.0, 0.0)`—not `vec3(0.0)`), while scalars broadcast beside vectors in arithmetic and `max`/`min`/`clamp`/`mix`/`pow`.
5. **Checked integer arithmetic**: Integer `+`, `-`, `*` fail the element on overflow. For hashes, PRNGs, or intentional wraparound, use `add_wrap`, `sub_wrap`, `mul_wrap`.
6. **Explicit capabilities & sRGB**: Declare every capability in `requires { field.write; ... }` (`field.read` for `sample`/`at`, `time.read` for `time()`/`clock()`/`rate()`, `input.read` for `key()`/`pointer()`). `Image` outputs are Display-Referred sRGB in `[0..1]`: apply `pow(max(col, 0.0), 1.0 / 2.2)` when lighting linearly.

## 3. Minimal Runnable Templates

### Picture (`kernels/pic.ent` + `scene.esn`)
```ent
// kernels/pic.ent
kernel demo.pic@1 {
    requires { field.write; time.read; }
    param speed: Float = 1.5;
    output result: Image;
    compute {
        let uv = coord() / max(domain(), vec2(1.0, 1.0));
        let wave = 0.5 + 0.5 * sin(uv.x * 6.28318 + time() * speed);
        let linear = vec3(uv.x * wave, uv.y * 0.6, 0.85 - uv.y * 0.5);
        let srgb = pow(max(linear, 0.0), 1.0 / 2.2);
        return vec4(srgb, 1.0);
    }
}
```
```esn
// scene.esn
use "kernels/pic.ent";
param speed: Float = 1.5;
node pic: demo.pic@1 { speed = speed; domain = window(); }
output result <- pic.result;
```

### Interactive Stateful Game (`<~` Feedback + `input.read` + `mul_wrap` + `loop`/`break`)
```ent
// kernels/game.ent
fn hash_u(x: Int, y: Int) -> Int {
    let h = add_wrap(mul_wrap(x, 374761393), mul_wrap(y, 668265263));
    return (mul_wrap(h ^ (h >>> 13), 1274126177) >>> 1) & 0x7FFFFFFF;
}

kernel demo.step@1 {
    requires { field.read; field.write; time.read; input.read; }
    input prev: Rows<Vec4>;
    output result: Rows<Vec4>;
    compute {
        let s = at(prev, 0);
        let now = time();
        let vx = float(int(key(39)) - int(key(37))) * 0.6;
        let vy = float(int(key(40)) - int(key(38))) * 0.6;
        let d = clamp(now - s.z, 0.0, 0.05);
        return vec4(clamp(s.x + vx * d, 0.05, 0.95), clamp(s.y + vy * d, 0.05, 0.95), now, 1.0);
    }
}

kernel demo.draw@1 {
    requires { field.read; field.write; }
    input state: Rows<Vec4>;
    output result: Image;
    compute {
        let uv = coord() / max(domain(), vec2(1.0, 1.0));
        let p = at(state, 0).xy;
        let ring = loop 4 with hit = 0 {
            let k = index();
            let r = 0.04 + float(k) * 0.03;
            if abs(length(uv - p) - r) < 0.008 {
                if k == 0 { break 2; }
                break 1;
            }
            hit
        };
        if ring == 2 { return vec4(1.0, 0.92, 0.55, 1.0); }
        if ring == 1 { return vec4(0.30, 0.82, 1.0, 1.0); }
        let grain = float(hash_u(icoord().x, icoord().y) % 16) * 0.003;
        return vec4(0.06 + grain, 0.07 + grain, 0.12 + grain, 1.0);
    }
}
```
```esn
// scene.esn
use "kernels/game.ent";
node init: Rows<Vec4> { domain = 1; value = vec4(0.5, 0.5, 0.0, 1.0); }
node sim: demo.step@1 { prev <~ sim.result from init.result; domain = 1; }
node view: demo.draw@1 { state <- sim.result; domain = window(); }
output result <- view.result;
```

### Live Audio (`Rows<Float>` + `to sound`)
```ent
// kernels/audio.ent
kernel demo.synth@1 {
    requires { field.write; time.read; }
    param pitch: Float = 220.0;
    output result: Rows<Float>;
    compute {
        let hz = if rate() > 0.0 { rate() } else { 48000.0 };
        let t = time() + float(element()) / hz;
        return sin(t * pitch * 6.2831853) * 0.2;
    }
}
```
```esn
// scene.esn
use "kernels/audio.ent";
node synth: demo.synth@1 { domain = 800; }
output audio <- synth.result to sound;
```

## 4. Lookup & Debugging
- Lookup any single builtin/form/op: `help({ name: "loop" })`, `help({ name: "mul_wrap" })`, `help({ name: "compose" })`.
- Full language & API reference: `help({})` or resource `entelechy://reference`.
- Diagnose NaNs/faults/values: `status`, `inspect({ node: "...", format: "summary" })`, `inspect({ node: "...", at: [0, 0] })`.
"#
    .to_owned()
}

/// Every item named `name`, in full: a name may be a builtin, a form, a
/// replay step and an operation at once (`window`, `reset`). `quickstart`
/// returns the compact onboarding guide for new MCP agents.
pub fn named(name: &str) -> Result<Json, Json> {
    if name == "quickstart" {
        return Ok(json!({
            "name": "quickstart",
            "guide": quickstart(),
            "versions": crate::versions(),
        }));
    }
    let all = items();
    let found: Vec<Json> = all
        .iter()
        .filter(|item| item["name"] == name)
        .cloned()
        .collect();
    if found.is_empty() {
        let mut names: Vec<&str> = all
            .iter()
            .filter_map(|item| item["name"].as_str())
            .collect();
        names.push("quickstart");
        names.sort_unstable();
        names.dedup();
        let near = entelechy_language::nearest(name, names.iter().copied());
        return Err(json!({
            "message": format!("nothing named `{name}`{}", entelechy_language::suggestion(near)),
            "similar": near.into_iter().collect::<Vec<_>>(),
        }));
    }
    Ok(json!({ "name": name, "found": found }))
}
