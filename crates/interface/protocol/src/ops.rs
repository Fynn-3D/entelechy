//! Every operation the protocol answers, as data: what it does, the fields
//! it takes and what it answers. The server checks each request against
//! it, `help` answers from it, and `docs/PROTOCOL.md`'s table is its
//! rendering.

use serde_json::{Value as Json, json};

use crate::wire::failure;

/// One operation.
#[derive(Clone, Debug)]
pub struct Operation {
    /// Its name, the request's `op`.
    pub name: &'static str,
    /// What it does, in one sentence.
    pub summary: &'static str,
    /// The fields it takes, beside `op` and `id`.
    pub fields: Vec<Field>,
    /// What it answers.
    pub answer: &'static str,
}

/// One field of a request.
#[derive(Clone, Debug)]
pub struct Field {
    /// Its name.
    pub name: &'static str,
    /// The JSON it holds, which the server checks.
    pub ty: Ty,
    /// Whether a request must carry it.
    pub required: bool,
    /// What it means.
    pub doc: &'static str,
}

/// The JSON a field holds: what the server checks a request against,
/// what `help` shows and what a schema says.
#[derive(Clone, Debug)]
pub enum Ty {
    /// A string.
    Str,
    /// A whole number.
    Int,
    /// A number.
    Num,
    /// true or false.
    Bool,
    /// null.
    Null,
    /// Any value: a param's literal, which the operation reads by the
    /// param's own type.
    Value,
    /// Any object, as an operation answered it: a snapshot.
    Object,
    /// One of these strings.
    Words(&'static [&'static str]),
    /// An array of numbers, one a name: `[x, y]`.
    Numbers(&'static [&'static str]),
    /// An array of values of one type.
    List(Box<Ty>),
    /// An object of these fields and no others.
    Record(Vec<Field>),
    /// An object whose every key (the name says what one is) holds a
    /// value of one type.
    Map(&'static str, Box<Ty>),
    /// One of these.
    Either(Vec<Ty>),
}

impl Ty {
    /// As `help` and the protocol document show it.
    pub fn describe(&self) -> String {
        match self {
            Self::Str => "string".into(),
            Self::Int => "integer".into(),
            Self::Num => "number".into(),
            Self::Bool => "bool".into(),
            Self::Null => "null".into(),
            Self::Value => "value".into(),
            Self::Object => "object".into(),
            Self::Words(words) => words
                .iter()
                .map(|w| format!("\"{w}\""))
                .collect::<Vec<_>>()
                .join(" | "),
            Self::Numbers(names) => format!("[{}]", names.join(", ")),
            Self::List(item) => format!("[{}]", item.describe()),
            Self::Record(fields) => format!(
                "{{{}}}",
                fields
                    .iter()
                    .map(|f| format!(
                        "{}{}: {}",
                        f.name,
                        if f.required { "" } else { "?" },
                        f.ty.describe()
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Map(key, value) => format!("{{{key}: {}}}", value.describe()),
            Self::Either(tys) => tys.iter().map(Ty::describe).collect::<Vec<_>>().join(" | "),
        }
    }

    /// Whether `value` is of this type; else what is wrong, naming where
    /// in it by `at`.
    pub fn check(&self, value: &Json, at: &str) -> Result<(), String> {
        let is = |ok: bool| {
            if ok {
                Ok(())
            } else {
                Err(format!(
                    "`{at}` is {}, not {}",
                    self.describe(),
                    preview_value(value)
                ))
            }
        };
        match self {
            Self::Str => is(value.is_string()),
            Self::Int => is(value.as_i64().is_some() || value.as_u64().is_some()),
            Self::Num => is(value.is_number()),
            Self::Bool => is(value.is_boolean()),
            Self::Null => is(value.is_null()),
            Self::Value => Ok(()),
            Self::Object => is(value.is_object()),
            Self::Words(words) => is(value.as_str().is_some_and(|w| words.contains(&w))),
            Self::Numbers(names) => is(value.as_array().is_some_and(|items| {
                items.len() == names.len() && items.iter().all(Json::is_number)
            })),
            Self::List(item) => {
                let items = value.as_array().ok_or_else(|| {
                    format!(
                        "`{at}` is {}, not {}",
                        self.describe(),
                        preview_value(value)
                    )
                })?;
                for (index, element) in items.iter().enumerate() {
                    item.check(element, &format!("{at}[{index}]"))?;
                }
                Ok(())
            }
            Self::Record(fields) => {
                let object = value.as_object().ok_or_else(|| {
                    format!(
                        "`{at}` is {}, not {}",
                        self.describe(),
                        preview_value(value)
                    )
                })?;
                for key in object.keys() {
                    if !fields.iter().any(|f| f.name == key) {
                        return Err(format!(
                            "`{at}` is {}; `{key}` is none of its fields",
                            self.describe()
                        ));
                    }
                }
                for field in fields {
                    match object.get(field.name) {
                        Some(inner) => field.ty.check(inner, &format!("{at}.{}", field.name))?,
                        None if field.required => {
                            return Err(format!("`{at}` needs `{}` ({})", field.name, field.doc));
                        }
                        None => {}
                    }
                }
                Ok(())
            }
            Self::Map(_, inner) => {
                let object = value.as_object().ok_or_else(|| {
                    format!(
                        "`{at}` is {}, not {}",
                        self.describe(),
                        preview_value(value)
                    )
                })?;
                for (key, element) in object {
                    inner.check(element, &format!("{at}.{key}"))?;
                }
                Ok(())
            }
            Self::Either(tys) => is(tys.iter().any(|ty| ty.check(value, at).is_ok())),
        }
    }

    /// Standard JSON Schema representation of this field type, used by
    /// MCP tool discovery (`tools/list`) so schemas stay in lockstep with
    /// [`Ty::check`].
    pub fn json_schema(&self) -> Json {
        match self {
            Self::Str => json!({ "type": "string" }),
            Self::Int => json!({ "type": "integer" }),
            Self::Num => json!({ "type": "number" }),
            Self::Bool => json!({ "type": "boolean" }),
            Self::Null => json!({ "type": "null" }),
            Self::Value => json!({}),
            Self::Object => json!({ "type": "object", "additionalProperties": true }),
            Self::Words(words) => json!({ "type": "string", "enum": words }),
            Self::Numbers(names) => json!({
                "type": "array",
                "items": { "type": "number" },
                "minItems": names.len(),
                "maxItems": names.len(),
            }),
            Self::List(item) => json!({
                "type": "array",
                "items": item.json_schema(),
            }),
            Self::Record(fields) => fields_object_schema(fields),
            Self::Map(_, inner) => json!({
                "type": "object",
                "additionalProperties": inner.json_schema(),
            }),
            Self::Either(tys) => json!({
                "anyOf": tys.iter().map(Ty::json_schema).collect::<Vec<_>>(),
            }),
        }
    }
}

/// Builds a JSON Schema `object` descriptor for a slice of [`Field`]s.
pub fn fields_object_schema(fields: &[Field]) -> Json {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    for field in fields {
        let mut schema = field.ty.json_schema();
        if let Some(obj) = schema.as_object_mut() {
            obj.insert("description".to_owned(), Json::String(field.doc.to_owned()));
        }
        properties.insert(field.name.to_owned(), schema);
        if field.required {
            required.push(Json::String(field.name.to_owned()));
        }
    }
    let mut out = serde_json::Map::new();
    out.insert("type".to_owned(), Json::String("object".to_owned()));
    out.insert("properties".to_owned(), Json::Object(properties));
    if !required.is_empty() {
        out.insert("required".to_owned(), Json::Array(required));
    }
    out.insert("additionalProperties".to_owned(), Json::Bool(false));
    Json::Object(out)
}

/// One of `compose`'s `edits`: a statement by its kind and name, or a
/// node's member, and its new text.
/// One document of a compose of several.
fn document_change() -> Ty {
    Ty::Record(vec![
        may(
            "path",
            Ty::Str,
            "the document, from the scene's directory; the scene when not given",
        ),
        may("text", Ty::Str, "its whole text; or `edits`"),
        may(
            "edits",
            Ty::List(Box::new(edit())),
            "edits of it as it stands",
        ),
        may(
            "from_node",
            Ty::Str,
            "freeze this live node's Typed Field output directly into a scene-local `.field` asset at `path` (no base64)",
        ),
        may(
            "port",
            Ty::Str,
            "output port of `from_node` to freeze (`result` by default)",
        ),
        may(
            "from_output",
            Ty::Str,
            "freeze this live scene output's Typed Field into a scene-local `.field` asset at `path`",
        ),
        may(
            "from_input",
            Ty::Str,
            "freeze this live scene input's Typed Field (e.g. a decoded table) into a scene-local `.field` asset at `path`",
        ),
        may("expect", Ty::Str, "its version `document` answered"),
    ])
}

fn trial_branch() -> Ty {
    Ty::Record(vec![
        needs(
            "name",
            Ty::Str,
            "unique branch label for comparison and selection",
        ),
        may(
            "text",
            Ty::Str,
            "whole document text for this branch; or `edits`",
        ),
        may(
            "edits",
            Ty::List(Box::new(edit())),
            "edits applied to the document for this branch",
        ),
        may("expect", Ty::Str, "expected document version"),
        may(
            "path",
            Ty::Str,
            "target document path relative to the scene directory",
        ),
        may(
            "documents",
            Ty::List(Box::new(document_change())),
            "several documents staged together in this branch",
        ),
        may(
            "params",
            Ty::Map("param", Box::new(Ty::Value)),
            "graph parameter overrides tested in this branch",
        ),
        may(
            "steps",
            Ty::Int,
            "frames to evaluate for this branch (1 to 1000; intermediate ticks step causal state headlessly)",
        ),
        may("dt", Ty::Num, "seconds per step when `steps` > 1"),
        may(
            "fresh_state",
            Ty::Bool,
            "start this branch from initial `<~` state instead of the live snapshot",
        ),
    ])
}

fn edit() -> Ty {
    let named = |kind: &'static str, doc: &'static str| may(kind, Ty::Str, doc);
    Ty::Record(vec![
        named("node", "a node, by name"),
        named("output", "an output, by name"),
        named("param", "a param, by name"),
        named("require", "a requirement, by name"),
        named("input", "an input, by name"),
        named("kernel", "a Kernel, by id"),
        named("struct", "a struct, by name"),
        named("type", "a type alias, by name"),
        named("fn", "a function, by name"),
        named("use", "a use, by its path"),
        may(
            "member",
            Ty::Str,
            "a member of the node named: one binding or setting",
        ),
        needs(
            "text",
            Ty::Either(vec![Ty::Str, Ty::Null]),
            "the new text (or one or more top-level declarations when no target key is given); null removes a named target",
        ),
    ])
}

fn needs(name: &'static str, ty: Ty, doc: &'static str) -> Field {
    Field {
        name,
        ty,
        required: true,
        doc,
    }
}

fn may(name: &'static str, ty: Ty, doc: &'static str) -> Field {
    Field {
        name,
        ty,
        required: false,
        doc,
    }
}

/// The context an evaluation runs under, which every operation that
/// evaluates takes.
fn context() -> Vec<Field> {
    vec![
        may("time", Ty::Num, "session time in seconds; 0 when not given"),
        may(
            "rate",
            Ty::Num,
            "the sound clock, frames a second, which Kernels read as rate()",
        ),
        may(
            "queued",
            Ty::Num,
            "the samples (per channel) the sound device holds and has not played, which Kernels read as queued(); 0 when not given",
        ),
        may(
            "pointer",
            Ty::Numbers(&["x", "y"]),
            "the pointer in the output's pixels from its top left, as a Kernel's `pointer()` reads it",
        ),
        may(
            "down",
            Ty::Bool,
            "whether the pointer is pressed, what `pointer_down()` reads",
        ),
        may(
            "buttons",
            Ty::List(Box::new(Ty::Int)),
            "buttons held: 0 left, 1 right, 2 middle, then a pad's",
        ),
        may(
            "wheel",
            Ty::Numbers(&["x", "y"]),
            "the scroll for this frame",
        ),
        may(
            "sticks",
            Ty::List(Box::new(Ty::Numbers(&["x", "y"]))),
            "a pad's left stick, right stick and triggers, up to three pairs",
        ),
        may(
            "pads",
            Ty::Int,
            "how many pads are connected, what `pads()` reads",
        ),
        may(
            "keys",
            Ty::List(Box::new(Ty::Int)),
            "keys held, by the browser's codes",
        ),
        may(
            "text",
            Ty::Str,
            "the characters typed since the last evaluation, what `typed()` reads; 32 at most",
        ),
        may(
            "window",
            Ty::Numbers(&["w", "h"]),
            "the window in pixels; else the session's",
        ),
        may(
            "scale",
            Ty::Num,
            "the window's scale factor, with `window`; 1 when not given",
        ),
    ]
}

fn with_context(mut fields: Vec<Field>) -> Vec<Field> {
    fields.extend(context());
    fields
}

/// Evaluation context fields for operations that already use `text` for
/// document source (such as `trial`), omitting keyboard `text`.
fn with_trial_context(mut fields: Vec<Field>) -> Vec<Field> {
    fields.extend(context().into_iter().filter(|f| f.name != "text"));
    fields
}

fn op(
    name: &'static str,
    summary: &'static str,
    fields: Vec<Field>,
    answer: &'static str,
) -> Operation {
    Operation {
        name,
        summary,
        fields,
        answer,
    }
}

/// Operations that accept the optional envelope-level `universe` routing field
/// to target a specific parallel Multiverse branch without moving `HEAD`.
pub(crate) fn accepts_universe(op: &str) -> bool {
    matches!(
        op,
        "status"
            | "kernels"
            | "kernel"
            | "graph"
            | "document"
            | "history"
            | "compose"
            | "trial"
            | "sync"
            | "prepare"
            | "publish"
            | "retire"
            | "param"
            | "evaluate"
            | "read"
            | "write"
            | "snapshot"
            | "restore"
            | "reset"
            | "trace"
            | "grad"
            | "prove"
            | "solve"
            | "pin"
            | "unpin"
    )
}

/// Every operation, in the order an agent meets them.
pub fn operations() -> Vec<Operation> {
    vec![
        op(
            "status",
            "The session at a glance.",
            vec![],
            "backend, scene, storage (`\"disk\"` | `\"memory\"` | `\"fork\"` | `\"capsule\"` | `\"organ\"` | `\"bundle\"`), watched, kernels (published Kernels), natives (the backend's native operations), nodes, loaded (whether a scene is), refused (why not, when not), failing (why the last frame failed, or null), revision (moved by every change but running), frame (the frames committed since that revision), fusion, grants, memory (`used` and `budget`, the Host's bytes; `cold`, the nodes whose outputs are let go, made again when read; where the bytes are: `host`, `device`, `kept` (resident Fields' Host copies), `spare`, `loose` (Fields nothing holds), `backends` (what each keeps of its own) and `top`, the largest Fields with what holds each), last_frame (read-only facts from the latest frame: `frame_ms`, `nodes_ms`, `device_ms`, `device` (`clocked`, `source`: `\"gpu_timestamp\"` | `\"queue_wait\"`, `frame`, `busy_ms`, `between_ms`), `bottleneck` (top node + `gpu_millis`/`millis`/`share_pct`), `uploaded_bytes`, `downloaded_bytes`, `fused_groups`, `refused`, and per-node `nodes` sorted slowest-first with `gpu_millis` & `share_pct`; null before the first frame), ir_cache (process-wide validated IR cache counters: `entries`, `memory_hits`, `disk_hits`, `misses`, `pack_seeded`), prepared_cache (semantic `IrHash` backend pipeline dedup counters: `hits`, `misses`, `main_entries`, `ordered_entries`), universe (when multiverse is active: `head_branch`, `head_node`, `world_hash`, `branches`, `nodes`, optional `stage`), organ (when mounted over an organ overlay: `id`, `title`, `source`, `base_files_count`, `editable_defaults`, `overlay_files`, optional `guide`, and optional `seeded_ir_modules`), capsule (when running a verified Post-Quantum `.entc` World Capsule: `suite`, `standard`, `author_fingerprint`, `world_hash`, `uri`, `parent_world_hash`, `title`, `capabilities`, `max_budget`, `ir_modules`, `proof_count`, `packages`, `forkable`, `source_count`, `sandboxed`), packages (optional cryptographic `.entpkg` dependency lineage used by the active scene or capsule: `name`, `edition`, `pkg_hash`, `uri`, `author_fingerprint`, `author_pubkey`), forked_from (optional `ent://<world_hash>` when forked from a verified capsule), attention (when served from a live Player window: `window`, `output`, `scale`, `focused`, `paused`, `preview`, `selected_node`, `pointer`, `pointer_uv`, `last_click`, `last_drag`, `active_age_s`, `pending_mentions`, `agents_online`, `seq`, `visual_seq`, `visual_reason`, `resting`, `mark`), versions (`entelechy`, `api`, `language`, `ir`, `package`)",
        ),
        op(
            "kernels",
            "Every published Kernel, with its generation and semantic IR hash.",
            vec![],
            "a list of manifests, each with its generation (which `publish`'s `expect` names) and content-addressed `semantic_hash`",
        ),
        op(
            "catalog",
            "Searches available packages, Kernels, and preset graphs reachable from the session's store without loading them.",
            vec![
                may(
                    "query",
                    Ty::Str,
                    "free-text tokens matched against id, package, docs, port names, and types",
                ),
                may(
                    "package",
                    Ty::Str,
                    "filter to one package name (with or without `.entpkg`), or `\"local\"`",
                ),
                may(
                    "kind",
                    Ty::Words(&["kernel", "graph"]),
                    "filter to Kernels or preset graphs alone",
                ),
                may(
                    "mode",
                    Ty::Words(&["map", "reduce", "scan", "scatter", "prefix", "group"]),
                    "filter Kernels by execution mode",
                ),
                may(
                    "input",
                    Ty::Str,
                    "match entries with an input port of this type (`Image` matches `Grid<Vec4>`)",
                ),
                may(
                    "output",
                    Ty::Str,
                    "match entries with an output port of this type (`Image` matches `Grid<Vec4>`)",
                ),
                may(
                    "requires",
                    Ty::Str,
                    "filter by required capability name, or `\"pure\"` for no `time.read`/`input.read`",
                ),
                may(
                    "limit",
                    Ty::Int,
                    "maximum entries returned (50 by default, 1 to 500)",
                ),
            ],
            "packages (name, id, doc, use_path, kernels, graphs), total (matches before limit), entries (kind, id, package, use, path, doc, mode, requires, inputs, params, outputs)",
        ),
        op(
            "kernel",
            "One Kernel's manifest and source.",
            vec![
                may(
                    "kernel",
                    Ty::Str,
                    "the Kernel's id, `name@version`; else `id` names it",
                ),
                may(
                    "generation",
                    Ty::Int,
                    "one the session remembers (a document of the scene as a change loaded it or a compose wrote it); the current when not given",
                ),
            ],
            "manifest, generation, source, as `publish` takes it",
        ),
        op(
            "graph",
            "The running scene's structure.",
            vec![],
            "inputs, params, nodes, outputs (each with its `source`, and `to`: the Host device it is given to, or null), fonts (each font node: id, path, codes, its outputs and the inputs they are in), files (each files node: id, path, paths, its outputs and the inputs they are in), fields (each fields node: id, type, path, paths, its outputs and the inputs they are in)",
        ),
        op(
            "document",
            "The scene document's text, another document of the scene, or a project listing/snapshot.",
            vec![
                may(
                    "version",
                    Ty::Str,
                    "one the session remembers; the current when not given",
                ),
                may(
                    "path",
                    Ty::Str,
                    "a document of the scene, from its directory, as `compose` names it; the scene when not given",
                ),
                may(
                    "list",
                    Ty::Bool,
                    "list every project document (path, version, bytes), local assets, and in-memory published Kernels without bodies",
                ),
                may(
                    "all",
                    Ty::Bool,
                    "return every project document's text, local assets, and in-memory published Kernels",
                ),
                may(
                    "include_published",
                    Ty::Bool,
                    "with `all: true`, fold live in-memory `publish`ed Kernels into their owning project documents (default false)",
                ),
            ],
            "path, text, and version, which `compose`'s `expect` names; or project `documents` with `list` / `all`",
        ),
        op(
            "history",
            "What changed the world, and what was refused.",
            vec![may(
                "since",
                Ty::Int,
                "a revision; everything when not given",
            )],
            "revision, frame (the frames committed since that revision), the changes after `since` and the attempts refused since, each with its origin",
        ),
        op(
            "compose",
            "Changes the scene: rewrites its document on disk (`document` and `status` name it), or with `path` or `documents` the scene's other documents too, once the texts are checked; answered once the scene stands. A refused text writes nothing and is an error: why, at `line` and `column`, the document's `version`, for `edits` the `text` they made, and a staged `draft` id (with `draft_documents`) retaining candidate files in memory so you can pass `draft` back with patches for only the failing file(s).",
            vec![
                may("text", Ty::Str, "the whole document; or `edits`"),
                may(
                    "edits",
                    Ty::List(Box::new(edit())),
                    "each names a statement or a node's `member` with its new `text` (or null to remove), or omits the target key to upsert one or more top-level declarations from `text` by their own kind and name",
                ),
                may(
                    "expect",
                    Ty::Str,
                    "the version `document` answered; refused when the scene changed since",
                ),
                may(
                    "path",
                    Ty::Str,
                    "another document of the scene, from its directory: a `.ent` or `.esn` under it that the scene uses or places, a new one this compose makes it use, a `.replay` naming a scene there, a declared scene-local text data input, or a `.field` asset paired with `from_node`/`from_output`/`from_input`",
                ),
                may(
                    "from_node",
                    Ty::Str,
                    "freeze this live node's Typed Field output directly into a scene-local `.field` asset at `path`",
                ),
                may(
                    "port",
                    Ty::Str,
                    "output port of `from_node` to freeze (`result` by default)",
                ),
                may(
                    "from_output",
                    Ty::Str,
                    "freeze this live scene output's Typed Field into a scene-local `.field` asset at `path`",
                ),
                may(
                    "from_input",
                    Ty::Str,
                    "freeze this live scene input's Typed Field into a scene-local `.field` asset at `path`",
                ),
                may(
                    "documents",
                    Ty::List(Box::new(document_change())),
                    "several documents changed as one: all checked together, all written or none",
                ),
                may(
                    "draft",
                    Ty::Either(vec![Ty::Str, Ty::Bool, Ty::Null]),
                    "resume a refused compose's staged draft by its `draft` id (or `true` for the active draft) so you only send patches for the failing file(s); pass `null` or `false` to discard the active draft",
                ),
                may(
                    "reset",
                    Ty::Either(vec![Ty::Bool, Ty::Str, Ty::List(Box::new(Ty::Str))]),
                    "reset `<~` state right after syncing (`true` or `\"*\"` resets all state; a node name or list resets those nodes)",
                ),
            ],
            "events, version, path (the scene), written; with `path`, `documents` or `draft`, documents (each written document's path and version); with `draft: null` alone, `draft_cleared` and `written: false`",
        ),
        op(
            "trial",
            "Tests candidate document/param changes — or up to 16 parallel `branches` forked from the same live snapshot — in isolated in-memory shadow sessions against automated gates (compile, runtime, finiteness, frame budget, zero mid-frame downloads), optionally promoting the passing candidate or winning branch atomically to the live scene.",
            with_trial_context(vec![
                may("text", Ty::Str, "the whole document; or `edits`"),
                may(
                    "edits",
                    Ty::List(Box::new(edit())),
                    "each names a statement, or a node's `member`, with its new `text` or null to remove it",
                ),
                may(
                    "expect",
                    Ty::Str,
                    "the version `document` answered; refused when the scene changed since",
                ),
                may(
                    "path",
                    Ty::Str,
                    "another document of the scene, from its directory",
                ),
                may(
                    "from_node",
                    Ty::Str,
                    "freeze this live node's Typed Field output directly into a scene-local `.field` asset at `path`",
                ),
                may(
                    "port",
                    Ty::Str,
                    "output port of `from_node` to freeze (`result` by default)",
                ),
                may(
                    "from_output",
                    Ty::Str,
                    "freeze this live scene output's Typed Field into a scene-local `.field` asset at `path`",
                ),
                may(
                    "from_input",
                    Ty::Str,
                    "freeze this live scene input's Typed Field into a scene-local `.field` asset at `path`",
                ),
                may(
                    "documents",
                    Ty::List(Box::new(document_change())),
                    "several documents tested together in shadow",
                ),
                may(
                    "params",
                    Ty::Map("param", Box::new(Ty::Value)),
                    "graph parameter overrides tested in shadow (and promoted atomically on `commit: true`)",
                ),
                may(
                    "branches",
                    Ty::List(Box::new(trial_branch())),
                    "parallel speculative branches (1 to 16) forked from the same live snapshot, evaluated against every gate, and compared before optional atomic promotion of the winning branch",
                ),
                may(
                    "select",
                    Ty::Str,
                    "winner selection policy when `branches` is set: `\"fastest\"` (default), `\"first_passed\"`, `\"max_diff\"`, `\"min_diff\"`, `\"min_output:<output>[.<channel>]\"`, `\"max_output:<output>[.<channel>]\"`, or a specific branch name",
                ),
                may(
                    "steps",
                    Ty::Int,
                    "frames to evaluate in shadow (1 by default, 1 to 1000; intermediate ticks step causal state headlessly)",
                ),
                may(
                    "dt",
                    Ty::Num,
                    "seconds per step when `steps` > 1 (1/60 by default)",
                ),
                may(
                    "fresh_state",
                    Ty::Bool,
                    "start shadow from initial `<~` state instead of the live session's committed state (false by default)",
                ),
                may(
                    "measure",
                    Ty::Bool,
                    "measure per-node timings and device transfers on the last shadow step (true by default)",
                ),
                may(
                    "forbid_nonfinite",
                    Ty::Bool,
                    "fail the `finite` gate if any output contains NaN or Inf, auto-tracing the first bad element (true by default)",
                ),
                may(
                    "max_frame_ms",
                    Ty::Num,
                    "fail the `budget` gate if shadow frame time exceeds this limit in milliseconds",
                ),
                may(
                    "forbid_download",
                    Ty::Bool,
                    "fail the `no_download` gate if any node downloads bytes from device mid-frame (false by default)",
                ),
                may(
                    "read_outputs",
                    Ty::List(Box::new(Ty::Str)),
                    "outputs to include detailed summary and baseline diff for (all outputs by default)",
                ),
                may(
                    "include_png",
                    Ty::Bool,
                    "attach base64 PNG encodings for picture outputs in `outputs` (false by default)",
                ),
                may(
                    "commit",
                    Ty::Bool,
                    "atomically write and sync the changes into the live session only when every gate passes (false by default)",
                ),
            ]),
            "passed, committed, written, steps, gates, frame_ms, wall_ms, device_ms, uploaded_bytes, downloaded_bytes, timings, placements, outputs (summary, baseline diff, optional png), state_warning, fault (on compile/runtime failure), trace (auto-captured on fault or first nonfinite element); with `branches`, select, winner, optional `winner_score` (for `min_output:`/`max_output:`), passed_count, failed_count, ir_cache, and per-branch reports (with `score` for output objectives); when committed, version, events, documents, params",
        ),
        op(
            "sync",
            "Reads every changed document again.",
            vec![],
            "events",
        ),
        op(
            "prepare",
            "Compiles a Kernel and says what is wrong with it; publishes nothing.",
            vec![needs(
                "source",
                Ty::Str,
                "a document with one Kernel; it inherits the scene's declarations",
            )],
            "id, manifest; or an error at a line and column",
        ),
        op(
            "publish",
            "Compiles, validates and prepares one Kernel (`source`) or several Kernels atomically (`sources`), then swaps them in whole; answered once they stand. With `sources`, every Kernel compiles, prepares, and passes `expect` before any swaps (all land in one revision or none do, avoiding transient interface mismatches). By default the running world changes in memory without touching files; set `persist: true` to atomically splice the published Kernel(s) back into their owning project `.ent`/`.esn` document(s) (preserving sibling Kernels, helpers, and comments), or pass `kernel` with `persist: true` to write back an already-live hot-published Kernel.",
            vec![
                may(
                    "source",
                    Ty::Str,
                    "a document with one Kernel (single publish)",
                ),
                may(
                    "sources",
                    Ty::List(Box::new(Ty::Either(vec![
                        Ty::Str,
                        Ty::Record(vec![
                            needs("source", Ty::Str, "a document with one Kernel"),
                            may(
                                "expect",
                                Ty::Either(vec![Ty::Words(&["absent", "any"]), Ty::Int]),
                                "optional per-Kernel expectation (`absent`, generation number, or `any`)",
                            ),
                        ]),
                    ]))),
                    "non-empty list of Kernel source strings or `{source, expect?}` entries swapped atomically as one revision",
                ),
                may(
                    "kernel",
                    Ty::Str,
                    "already-published live Kernel id (`name@version`) to persist back into its owning project document (requires `persist: true`; mutually exclusive with `source`/`sources`)",
                ),
                may(
                    "expect",
                    Ty::Either(vec![Ty::Words(&["absent", "any"]), Ty::Int]),
                    "`absent` for a new Kernel, a generation `kernels` answered, or `any`; `any` when not given (also serves as default for `sources` entries without `expect`)",
                ),
                may(
                    "persist",
                    Ty::Bool,
                    "atomically splice the published Kernel(s) back into their owning project `.ent`/`.esn` document(s) and sync (false by default; refuses read-only `.entpkg` packages, unowned Kernels, native ops, and inline `node` Kernels)",
                ),
            ],
            "id, generation (or `atomic`, `count`, `published: [{ id, generation, keeps?, reset? }]` for `sources`); when `persist: true`, `written`, `events`, and `path`/`version` (single) or `documents: [{ path, version }]` (batch); and when any Kernel computes a `<~` port's initial source, `keeps` and `reset`",
        ),
        op(
            "retire",
            "Removes a published Kernel.",
            vec![may(
                "kernel",
                Ty::Str,
                "the Kernel's id; else `id` names it",
            )],
            "retired",
        ),
        op(
            "param",
            "Sets one parameter (`name` and `value`) or several atomically (`values`) that the scene declares.",
            vec![
                may("name", Ty::Str, "a param the scene declares (with `value`)"),
                may(
                    "value",
                    Ty::Value,
                    "a literal of the param's type: a number, a bool, or an array (with `name`)",
                ),
                may(
                    "values",
                    Ty::Map("param", Box::new(Ty::Value)),
                    "several `{param: value}` pairs set atomically; every entry is checked before any takes effect",
                ),
            ],
            "name, value, events (or `values`, events for a batch); a node's own value is refused, and changes by `compose`",
        ),
        op(
            "evaluate",
            "Runs one frame, or steps causal state across `steps` ticks without evaluating unasked outputs.",
            with_context(vec![
                may(
                    "nodes",
                    Ty::List(Box::new(Ty::Str)),
                    "evaluate only these nodes, the state and never-produced outputs (or keep them materialized across `steps`)",
                ),
                may(
                    "steps",
                    Ty::Int,
                    "causal ticks to advance (1 to 100000), skipping unasked outputs; one full frame when not given",
                ),
                may(
                    "dt",
                    Ty::Num,
                    "seconds between ticks when stepping; 1/60 when not given (without `steps` or `until`, advances 1 tick by `dt`)",
                ),
                may(
                    "until",
                    Ty::Str,
                    "a `node` or `node.port` whose element 0's first number stops stepping once non-zero or non-finite",
                ),
                may(
                    "settle",
                    Ty::Bool,
                    "first wait for every `async` run to land",
                ),
                may(
                    "measure",
                    Ty::Bool,
                    "wait for the device after each node, so `timings` are the work and not its submission",
                ),
                may(
                    "clock",
                    Ty::Bool,
                    "time the frames on the device as they run, waiting for nothing, from this evaluation on (false stops); `device` is the latest one done, node by node",
                ),
            ]),
            "executed, reused, committed, outputs, timings, measured, device, let_go (nodes let go to make room in the Host); when `steps` or `until` is given, steps, active, time, millis, stopped (`\"steps\"` | `\"until\"` | `\"settled\"` | `\"nonfinite\"`), until; in the Player, ignored (the context fields it gave, which the window's own input stands in for) and a note",
        ),
        op(
            "read",
            "Reads an output, a node's port, or a scene input.",
            vec![
                may(
                    "output",
                    Ty::Str,
                    "a scene output; the first when none of `output`, `node` or `input` is given",
                ),
                may("node", Ty::Str, "a node, with `port`"),
                may("port", Ty::Str, "the node's port; `result` when not given"),
                may(
                    "input",
                    Ty::Str,
                    "a scene input, readable before or after any frame",
                ),
                may(
                    "format",
                    Ty::Words(&["png", "rgba32f", "ppm", "wav", "summary", "words", "field"]),
                    "a picture (a Grid of pixels) as `png` (when not given), `rgba32f` or `ppm`; a sound (`Rows<Float>` mono or `Rows<Vec2>` stereo) as `wav`; any Field as its `summary` (when not given and not a picture), its `words` or the Host's `field` file",
                ),
                may(
                    "alpha",
                    Ty::Bool,
                    "preserve the alpha channel when encoding `png`; `false` emits opaque RGB (`a = 1.0`) for inspecting multi-channel HDR buffers; `true` when not given",
                ),
                may(
                    "rate",
                    Ty::Int,
                    "sample rate in Hz when encoding a sound Field as `wav`; 48000 when not given",
                ),
                may(
                    "from",
                    Ty::Int,
                    "the first element to answer as numbers, counted along the Field, x fastest, then y, then z; 0 when not given",
                ),
                may(
                    "count",
                    Ty::Int,
                    "how many elements from `from` to answer as numbers, at most 4096; 1 when not given",
                ),
            ],
            "a picture: width, height, format, data (base64). A sound (`wav`): frames, channels, rate, duration_s, peak, rms, clipped, format, data (base64). Any other Field: shape, extent, count, schema, `fields` (each number's name in an element of several, `hp`, `pos.x`), and its summary (each number's min, max, min_at, max_at, sum, mean, rms, how many were not zero, and when any were not finite: nonfinite, nan, inf, first_nonfinite), or `values` from `from` (a number, or a list for an element of several), or format and data (base64)",
        ),
        op(
            "write",
            "Replaces a node's committed state, or sets/clears a transient non-destructive output override.",
            vec![
                needs("node", Ty::Str, "the node"),
                may("port", Ty::Str, "its port; `result` when not given"),
                may(
                    "data",
                    Ty::Str,
                    "base64 words, or a `field` file with `format` (for committed state)",
                ),
                may(
                    "format",
                    Ty::Words(&["words", "field"]),
                    "how `data` is written; words when not given",
                ),
                may(
                    "override",
                    Ty::Bool,
                    "true to set a transient port override from `values`; false to clear it",
                ),
                may(
                    "values",
                    Ty::List(Box::new(Ty::Num)),
                    "flat numeric values for `override: true`, matching the port's schema and extent",
                ),
            ],
            "the state replaced or transient override updated",
        ),
        op(
            "snapshot",
            "The whole world: its Kernels, its scene and local documents, and every committed state.",
            vec![
                may(
                    "to",
                    Ty::Str,
                    "a file to write it to, where `--allow file.write` allows",
                ),
                may(
                    "slot",
                    Ty::Str,
                    "an in-memory slot name to keep the snapshot in without disk IO",
                ),
                may(
                    "clear",
                    Ty::Bool,
                    "when true with `slot`, removes that in-memory snapshot slot instead of saving",
                ),
            ],
            "the world's revision and frame (the frames committed since it), every Kernel with its generation and source, its scene and local documents, every port's committed state; or the file/slot written",
        ),
        op(
            "restore",
            "Puts a snapshot's world back, after a trial frame that commits nothing: the state is the snapshot's, which the next frame reads; until then `read` shows the trial frame's outputs.",
            with_context(vec![
                may(
                    "snapshot",
                    Ty::Object,
                    "as `snapshot` gave it; or `from` / `slot`",
                ),
                may("from", Ty::Str, "a file `snapshot` wrote"),
                may("slot", Ty::Str, "an in-memory slot `snapshot` saved"),
                needs(
                    "laws",
                    Ty::Words(&["current", "snapshot"]),
                    "which Kernels the restored world runs under",
                ),
                may(
                    "structure",
                    Ty::Words(&["current", "snapshot"]),
                    "which scene and local documents; `current` when not given",
                ),
            ]),
            "revision, frame, report",
        ),
        op(
            "pause",
            "Holds a window's scene time still, lets it run, seeks to a time, or steps it a frame (F8, F9 and F7 in the window).",
            vec![
                may(
                    "paused",
                    Ty::Bool,
                    "hold the time still (true) or let it run (false); as it is when not given",
                ),
                may(
                    "time",
                    Ty::Num,
                    "scene time in seconds to seek to (clamped at zero)",
                ),
                may(
                    "step",
                    Ty::Int,
                    "frames of 1/60 s to move the held time, back when below zero; pauses first",
                ),
            ],
            "paused, time (the scene's, in seconds); refused where the caller gives the time (`serve`: `evaluate`'s `time`)",
        ),
        op(
            "open",
            "Switches the running Player window in place to another `.esn` scene, `.entc` Post-Quantum World Capsule (`ent://` / `http(s)://` / local file), `.replay`, `.ent` Kernel's scene, project folder, or read-only Creation Organ over its warm backend.",
            vec![
                may(
                    "scene",
                    Ty::Str,
                    "path or URI to a `.esn` scene, `.entc` PQ capsule (`ent://<world_hash>`, `http(s)://...`, or file), `.replay`, `.ent`, or project folder",
                ),
                may(
                    "organ",
                    Ty::Str,
                    "mount a read-only Creation Organ by id (from `ENTELECHY_ORGANS`), `.json` archive, or directory path over a writable in-memory overlay",
                ),
                may(
                    "overlay",
                    Ty::Bool,
                    "mount `scene` read-only under a writable in-memory overlay so disk files stay untouched",
                ),
                may(
                    "fork",
                    Ty::Bool,
                    "for `.entc` / `ent://` capsules: omit for automatic mode (forks signed sources into a writable CoW overlay when serving, falling back to read-only bundle); pass `true` to require a live fork or `false` to open the compiled bundle read-only",
                ),
            ],
            "opened, scene, title, kind, loaded, refused, optional capsule provenance, and optional organ metadata (Player only; refused on headless `serve`)",
        ),
        op(
            "reset",
            "Forgets committed state; `<~` readers start from their initial sources.",
            vec![
                may("node", Ty::Str, "one node; every node when not given"),
                may("port", Ty::Str, "one port of it; `result` when not given"),
            ],
            "what was reset",
        ),
        op(
            "help",
            "Entelechy's syntax and API, layer by layer: all of it, `quickstart` for a compact starter guide, or one name in full.",
            vec![may(
                "name",
                Ty::Str,
                "`quickstart`, or one builtin, form, capability, operation or replay step",
            )],
            "`reference`, the whole of it as one Markdown text, and `versions`; with `name: \"quickstart\"`, the compact `guide`; or with another `name`, every item of that name in full. An unknown name is an error with `similar`",
        ),
        op(
            "trace",
            "Runs one element of a node's Kernel and shows every step of it; with no context fields, under the last frame's context.",
            with_context(vec![
                needs("node", Ty::Str, "the node"),
                may(
                    "at",
                    Ty::Either(vec![
                        Ty::Numbers(&["x"]),
                        Ty::Numbers(&["x", "y"]),
                        Ty::Numbers(&["x", "y", "z"]),
                    ]),
                    "the element in rows, a grid or a volume; or `element`",
                ),
                may("element", Ty::Int, "the element in rows, or a scan's step"),
            ]),
            "kernel, at, bindings, results, calls, and when the element failed, fault: its message, the function it failed in with that function's bindings, and the operation's path, line and column",
        ),
        op(
            "grad",
            "Differentiates a scene output or node port in reverse mode across one frame or `steps` checkpointed BPTT time steps across `<~` state without mutating committed state; with no context fields, under the last frame's context.",
            with_context(vec![
                may(
                    "output",
                    Ty::Str,
                    "a scene output to differentiate; the primary output when neither `output` nor `node` is given",
                ),
                may("node", Ty::Str, "a node to differentiate, with `port`"),
                may(
                    "port",
                    Ty::Str,
                    "the node's output port; `result` when not given",
                ),
                may(
                    "at",
                    Ty::Either(vec![
                        Ty::Numbers(&["x"]),
                        Ty::Numbers(&["x", "y"]),
                        Ty::Numbers(&["x", "y", "z"]),
                    ]),
                    "one element to seed; all elements uniformly when neither `at` nor `element` is given",
                ),
                may("element", Ty::Int, "one element index in rows to seed"),
                may(
                    "field",
                    Ty::Str,
                    "scalar field or channel name within an element to seed (`sum`, `r`, `x`, `pos.y`); all floating-point fields when not given",
                ),
                may("weight", Ty::Num, "cotangent multiplier; 1 when not given"),
                may(
                    "wrt",
                    Ty::List(Box::new(Ty::Str)),
                    "targets to differentiate with respect to: a graph param (`exposure` or `param:exposure`), `node_param:<node>.<param>`, `node:<node>[.<port>]`, or `input:<name>`; all differentiable scene params when not given",
                ),
                may(
                    "steps",
                    Ty::Int,
                    "time steps to unroll across `<~` feedback state via checkpointed BPTT (1..=4096; 1 for single-frame AD when not given)",
                ),
                may(
                    "dt",
                    Ty::Num,
                    "time increment in seconds between consecutive BPTT steps (default 1/60)",
                ),
                may(
                    "checkpoint_every",
                    Ty::Int,
                    "state checkpoint stride in steps for BPTT (`isqrt(steps)` when not given)",
                ),
                may(
                    "from_initial",
                    Ty::Bool,
                    "start step 0 from `<~` initial sources rather than committed state (without resetting the live session)",
                ),
                may(
                    "format",
                    Ty::Words(&["summary", "words", "field"]),
                    "how Field gradients in `fields` are returned; `summary` when not given",
                ),
                may(
                    "from",
                    Ty::Int,
                    "first element of each Field gradient to return as `values`; 0 when not given",
                ),
                may(
                    "count",
                    Ty::Int,
                    "how many elements from `from` of each Field gradient to return as `values`, at most 4096; 1 when not given",
                ),
            ]),
            "value (the exact scalar objective differentiated), seed, steps, checkpoints, recomputations, nodes_differentiated, params (`{name: gradient}`), and fields (`{target: summary | values | data}`)",
        ),
        op(
            "universe",
            "Spawns, forks, stages, steps, diffs, merges, adopts, saves, and drops content-addressed parallel universes over the live session, sharing one Host, GPU device, and semantic `IrHash` pipeline cache with zero-copy CoW state and optional per-branch isolated workspaces.",
            vec![
                may(
                    "action",
                    Ty::Words(&[
                        "status", "tree", "commit", "fork", "spawn", "checkout", "step", "diff",
                        "merge", "drop", "stage", "save", "sleep", "adopt",
                    ]),
                    "multiverse operation to run; `status` when not given",
                ),
                may("name", Ty::Str, "new branch name for `fork` or `spawn`"),
                may(
                    "target",
                    Ty::Str,
                    "branch name or universe id (`uN`) for `checkout`, `step`, `drop`, `save`, or `sleep`",
                ),
                may(
                    "from",
                    Ty::Str,
                    "source branch or universe id (`uN`) for `fork`, `diff`, `merge`, or `adopt`",
                ),
                may(
                    "to",
                    Ty::Str,
                    "comparison target branch or universe id (`uN`) for `diff`; `HEAD` when not given",
                ),
                may(
                    "into",
                    Ty::Str,
                    "destination branch for `merge`; active `HEAD` branch or `main` when not given",
                ),
                may(
                    "label",
                    Ty::Str,
                    "optional checkpoint label for `commit`, `fork`, `spawn`, `step`, or `merge`",
                ),
                may(
                    "params",
                    Ty::Map("param", Box::new(Ty::Value)),
                    "graph parameter overrides applied on `fork` or `step`",
                ),
                may(
                    "steps",
                    Ty::Int,
                    "frames to advance in `step` (1..=1000); 1 when not given",
                ),
                may(
                    "dt",
                    Ty::Num,
                    "time delta per frame in `step`; 1/60 when not given",
                ),
                may("time", Ty::Num, "explicit starting session time in `step`"),
                may(
                    "checkout",
                    Ty::Bool,
                    "whether `fork`, `spawn`, `step`, or `merge` leaves `HEAD` on the target branch",
                ),
                may(
                    "discard",
                    Ty::Bool,
                    "for `checkout`: discard uncommitted live progress on the previous branch instead of committing it first",
                ),
                may(
                    "isolate",
                    Ty::Bool,
                    "for `fork`: give the branch a private CoW document overlay so `compose` edits can rewrite topology without touching `from` or disk",
                ),
                may(
                    "stage",
                    Ty::Bool,
                    "for `fork` or `spawn`: also add the new branch to the live split-screen Multiverse Stage grid",
                ),
                may(
                    "scene",
                    Ty::Str,
                    "for `spawn`: path to an existing `.esn` scene file or project directory to mount alongside the active universe",
                ),
                may(
                    "dir",
                    Ty::Str,
                    "for `spawn` (dedicated project directory to create/mount) or `save` (target disk directory to materialize the branch into)",
                ),
                may(
                    "path",
                    Ty::Str,
                    "for `adopt`: optional relative file, filename, or directory prefix (e.g. `kernels/fx.ent` or `data/`) to copy from `from` into `HEAD`",
                ),
                may(
                    "text",
                    Ty::Str,
                    "for `spawn`: inline `.esn` scene text for a zero-disk in-memory parallel universe",
                ),
                may(
                    "documents",
                    Ty::List(Box::new(Ty::Record(vec![
                        needs(
                            "path",
                            Ty::Str,
                            "document path relative to the spawned universe root",
                        ),
                        needs("text", Ty::Str, "document source text"),
                    ]))),
                    "for `spawn`: additional `.ent`/`.esn`/data files seeded into the new universe store",
                ),
                may(
                    "overlay",
                    Ty::Bool,
                    "for `spawn`: mount `scene` or `dir` read-only under a writable in-memory CoW overlay so edits never touch disk",
                ),
                may(
                    "branches",
                    Ty::List(Box::new(Ty::Str)),
                    "for `stage` (replace staged playlist, paginated beyond 9) or `step` (advance multiple branches in one batch call)",
                ),
                may(
                    "add",
                    Ty::Str,
                    "for `stage`: add a branch to the live split-screen Multiverse Stage",
                ),
                may(
                    "remove",
                    Ty::Str,
                    "for `stage`: remove a branch from the live Multiverse Stage",
                ),
                may(
                    "focus",
                    Ty::Str,
                    "for `stage`: route keyboard, pointer, gamepad, and audio focus to this branch (jumps to its page)",
                ),
                may(
                    "enabled",
                    Ty::Bool,
                    "for `stage`: show the split-screen grid (`true`) or single-universe fullscreen (`false`)",
                ),
                may(
                    "background",
                    Ty::Words(&["live", "frozen"]),
                    "for `stage`: whether unfocused tiles keep evaluating every frame (`live`) or hold their cached GPU output (`frozen`)",
                ),
                may(
                    "page",
                    Ty::Int,
                    "for `stage`: 0-based page index when viewing > `page_size` staged universes",
                ),
                may(
                    "page_size",
                    Ty::Int,
                    "for `stage`: visible tiles per page (`1..=9`, or `0` for auto up to 9)",
                ),
                may(
                    "all",
                    Ty::Bool,
                    "for `stage`: mount every live branch in the multiverse onto the paginated stage",
                ),
                may(
                    "prefix",
                    Ty::Str,
                    "for `stage`: mount every branch whose name starts with this prefix (e.g. `dig/`)",
                ),
                may(
                    "clear",
                    Ty::Bool,
                    "for `stage`: clear the split-screen stage and return to single-universe mode",
                ),
            ],
            "action-specific payload: `status` (head, branches, sharing, prepared_cache, stage), `tree` (DAG nodes and branches), `commit`/`fork`/`spawn`/`checkout`/`merge` (universe summary), `adopt` (from, into, copied), `step` (branch, universe, steps_ran, sharing; or `results` for batch `branches`), `diff` (semantic IrHash kernel diffs, param diffs, and CoW shared vs diverged state ports), `stage` (enabled, active, cols, rows, focused_index, focused_branch, background, page, total_pages, page_size, total_branches, dormant_count, tiles), `save` (branch, directory, written), `sleep` (slept_branches, released_handles, freed_bytes, sharing), or `drop` (freed_nodes, released_handles, sharing)",
        ),
        op(
            "prove",
            "Proves compile-time safety and symbolic conservation laws on a Kernel, checks E-Graph equivalence against another Kernel or candidate source, or runs cost-guided E-Graph optimization with optional atomic hot-swap.",
            vec![
                may(
                    "action",
                    Ty::Words(&["kernel", "equivalent", "optimize"]),
                    "what to prove: `kernel` (default, safety/bounds/conservation certificate), `equivalent` (compare `kernel` with `other` or `source`), or `optimize` (E-Graph rewrite + equivalence proof)",
                ),
                needs(
                    "kernel",
                    Ty::Str,
                    "published Kernel id (e.g. `econ.transfer@1`)",
                ),
                may(
                    "other",
                    Ty::Str,
                    "second published Kernel id for `action: \"equivalent\"`",
                ),
                may(
                    "source",
                    Ty::Str,
                    "candidate `.ent` Kernel source for `action: \"equivalent\"` (compiled without publishing)",
                ),
                may(
                    "invariants",
                    Ty::List(Box::new(Ty::Str)),
                    "conservation or inequality invariants to prove (e.g. `next.alice + next.bob == ledger.alice + ledger.bob`, `out >= 0.0`)",
                ),
                may(
                    "assumptions",
                    Ty::Map("name", Box::new(Ty::Numbers(&["min", "max"]))),
                    "optional `[min, max]` range assumptions for named inputs or params",
                ),
                may(
                    "mode",
                    Ty::Words(&["exact", "algebraic"]),
                    "rewrite regime for `action: \"optimize\"`: `exact` (bit-identical) or `algebraic` (default)",
                ),
                may(
                    "apply",
                    Ty::Bool,
                    "for `action: \"optimize\"`: atomically hot-swap the proven-equivalent optimized IR into the live runtime",
                ),
                may(
                    "max_iters",
                    Ty::Int,
                    "E-Graph saturation iteration cap (1..=64)",
                ),
                may(
                    "max_nodes",
                    Ty::Int,
                    "E-Graph e-node budget cap (64..=200000)",
                ),
            ],
            "action-specific proof certificate: `kernel` (semantic_hash, no_div_zero, finite_output, output_bounds, reduce_laws, invariants), `equivalent` (verdict, alpha_identical, per_output), or `optimize` (changed, applied, instructions_before/after, rules_fired, equivalence)",
        ),
        op(
            "solve",
            "Synthesizes a directed causal DAG from declarative bidirectional constraints (`==`, `<=`, `>=`) and solves all free variables, coupling reverse-mode GPU `grad` / BPTT with optional Multiverse global-local exploration, objective minimization, and CoW branch merging.",
            vec![
                needs(
                    "constraints",
                    Ty::List(Box::new(Ty::Str)),
                    "bidirectional equations/inequalities over params and optional `output(name[.field][@idx])` probes",
                ),
                may(
                    "pins",
                    Ty::Map("var", Box::new(Ty::Num)),
                    "pinned variable values held fixed (causal direction reverses automatically when pins change)",
                ),
                may(
                    "free",
                    Ty::List(Box::new(Ty::Str)),
                    "explicit free variables to solve (defaults to every unpinned variable in `constraints`)",
                ),
                may(
                    "bounds",
                    Ty::Map("var", Box::new(Ty::Numbers(&["min", "max"]))),
                    "optional `[min, max]` box bounds per free variable used for projected steps and Halton exploration",
                ),
                may(
                    "minimize",
                    Ty::Str,
                    "optional scalar objective expression to minimize among feasible solutions (supports params and `output(...)`)",
                ),
                may(
                    "universes",
                    Ty::Int,
                    "parallel starting universes to explore deterministically per branch (1..=64; default 1)",
                ),
                may(
                    "refine",
                    Ty::Int,
                    "number of Stage-1 screened universes polished with exact AD/BPTT in Stage 2 (1..=64; default min(total, 6))",
                ),
                may(
                    "seeds",
                    Ty::List(Box::new(Ty::Map("var", Box::new(Ty::Num)))),
                    "optional explicit starting parameter hypotheses tested alongside Halton candidates",
                ),
                may(
                    "branches",
                    Ty::List(Box::new(Ty::Str)),
                    "optional existing Multiverse branch names or `uN` ids to race in parallel (each keeping its own laws and CoW `<~` states)",
                ),
                may(
                    "seed",
                    Ty::Int,
                    "deterministic integer offset into the Halton quasi-random exploration sequence (default 0)",
                ),
                may(
                    "keep_branches",
                    Ty::Bool,
                    "commit each distinct refined solution basin into the live CoW Multiverse DAG as inspectable branches (default false)",
                ),
                may(
                    "apply",
                    Ty::Bool,
                    "atomically apply solved scene parameters (and CoW-merge the winning universe when racing/keeping branches) when converged",
                ),
                may(
                    "max_iters",
                    Ty::Int,
                    "maximum nonlinear iterations per coupled stage (default 120)",
                ),
                may(
                    "tolerance",
                    Ty::Num,
                    "maximum acceptable constraint violation (default 1e-5)",
                ),
                may(
                    "time",
                    Ty::Num,
                    "optional session time for live `output(...)` probes",
                ),
                may(
                    "steps",
                    Ty::Int,
                    "optional BPTT rollout steps across `<~` state for trajectory inverse solving (1..=4096; default 1)",
                ),
                may(
                    "dt",
                    Ty::Num,
                    "time increment in seconds between consecutive BPTT steps (default 1/60)",
                ),
                may(
                    "checkpoint_every",
                    Ty::Int,
                    "state checkpoint stride in steps for BPTT (`isqrt(steps)` when not given)",
                ),
                may(
                    "from_initial",
                    Ty::Bool,
                    "start step 0 from `<~` initial sources rather than committed state when probing `output(...)`",
                ),
            ],
            "status (`solved` | `infeasible` | `max_iterations`), values, optional objective, applied_params, used_adjoint, oracle_evals, max_violation, iterations, causal_plan, per_constraint residuals, and optional multiverse report (screened, refined, distinct_solutions, winning_branch, winning_universe, merged_into, sharing, candidates)",
        ),
        op(
            "pin",
            "Keeps a node materialized so `read` can see it.",
            vec![needs("node", Ty::Str, "the node")],
            "pinned",
        ),
        op(
            "unpin",
            "Lets fusion have a pinned node back.",
            vec![needs("node", Ty::Str, "the node")],
            "unpinned",
        ),
        op(
            "attention",
            "Inspects shared human-AI viewport focus (live pointer, clicks, drags, scroll, keys, preview, selected Graph node, pause, `@agent` mentions, online agent presence, and recent events), probes exact pixel colors and node Fields at the focus spot with an optional magnified PNG crop, posts agent status/replies back into shared session memory, and places or clears a live Solar-Gold visual reticle on the Player overlay without modifying the scene.",
            vec![
                may(
                    "since",
                    Ty::Int,
                    "only return `recent` interaction events with sequence number greater than `since`",
                ),
                may(
                    "since_visual",
                    Ty::Int,
                    "visual-change sequence watermark (from previous `visual_seq`); used with `include_frame: \"if_changed\"` and `watch_ms` to skip unchanged frames",
                ),
                may(
                    "include_frame",
                    Ty::Either(vec![Ty::Bool, Ty::Words(&["if_changed"])]),
                    "attach the live viewport PNG (`true`, or `\"if_changed\"` to emit PNG only when `seq > since` or `visual_seq > since_visual`) with luma/nonfinite telemetry",
                ),
                may(
                    "watch_ms",
                    Ty::Int,
                    "wait up to this many milliseconds (0..=30000) on an attached live Player until a new human interaction or `@agent` mention (`seq > since`) or visual frame change (`visual_seq > since_visual`) arrives, then return immediately",
                ),
                may(
                    "agent",
                    Ty::Str,
                    "optional agent name (e.g. `\"gemini\"`, `\"claude\"`, `\"art\"`) to register live presence and attribute `intent_status` updates or `reply` messages",
                ),
                may(
                    "intent_id",
                    Ty::Int,
                    "human `@agent` mention id to acknowledge (`intent_status`) or reply to (`reply`)",
                ),
                may(
                    "intent_status",
                    Ty::Words(&["working", "done", "failed", "cancelled"]),
                    "update the live status badge of `intent_id` (`working`, `done`, `failed`, or `cancelled`)",
                ),
                may(
                    "progress",
                    Ty::Str,
                    "ephemeral live stage or streaming thought status shown on `intent_id` while working (cleared automatically when `done`, `failed`, or `cancelled`)",
                ),
                may(
                    "reply",
                    Ty::Str,
                    "post an agent reply back into world-level shared memory (links to `intent_id` when supplied and defaults its status to `done`)",
                ),
                may(
                    "probe",
                    Ty::Bool,
                    "sample exact RGBA/sRGB/hex pixel color at the resolved focus point (default false)",
                ),
                may(
                    "pin",
                    Ty::Bool,
                    "record the resolved `at`/`uv` coordinate as a live human pixel pin (advances `seq`, wakes `watch_ms` listeners, and sets the persistent pixel reticle mark)",
                ),
                may(
                    "target",
                    Ty::Words(&["click", "pointer", "mark"]),
                    "which live focus point to probe or crop (`click`, `pointer`, or `mark`; defaults to the newest click, else active mark, else pointer)",
                ),
                may(
                    "at",
                    Ty::Numbers(&["x", "y"]),
                    "explicit output pixel coordinate `[x, y]` to probe, pin, or crop",
                ),
                may(
                    "uv",
                    Ty::Numbers(&["u", "v"]),
                    "explicit normalized viewport coordinate `[u, v]` in `[0, 1]` to probe, pin, or crop",
                ),
                may(
                    "nodes",
                    Ty::List(Box::new(Ty::Str)),
                    "additional scene `node` or `node.port` Fields to sample at the focus coordinate (e.g. `[\"view.depth\", \"cam\"]`)",
                ),
                may(
                    "crop",
                    Ty::Int,
                    "square magnified crop size in output pixels (32..=512) centered on the focus point with Solar-Gold targeting ticks, returned as PNG",
                ),
                may(
                    "mark",
                    Ty::Either(vec![
                        Ty::Null,
                        Ty::Record(vec![
                            may(
                                "at",
                                Ty::Numbers(&["x", "y"]),
                                "output pixel coordinate `[x, y]` for the reticle",
                            ),
                            may(
                                "uv",
                                Ty::Numbers(&["u", "v"]),
                                "normalized coordinate `[u, v]` in `[0, 1]` for the reticle",
                            ),
                            may(
                                "target",
                                Ty::Words(&["click", "pointer"]),
                                "snap reticle to the human's latest `click` or current `pointer`",
                            ),
                            may(
                                "label",
                                Ty::Str,
                                "short text label (up to 40 chars) displayed beside the reticle",
                            ),
                            may(
                                "ttl_s",
                                Ty::Num,
                                "reticle lifetime in seconds (0.5..=60.0, default 6.0; 0 keeps it visible until cleared)",
                            ),
                        ]),
                    ]),
                    "place a live Solar-Gold visual reticle on the Player overlay, or `null` to clear it",
                ),
            ],
            "window (bool), window_size, output_size, scale, focused, paused, time, preview, selected_node, pointer_mode, pointer, dwell_s, buttons, keys, dragging, last_click, last_drag, last_wheel, last_key, active_age_s, mentions, pending_mentions, agents_online, optional `reply_id`, optional `cancelled`, seq, visual_seq, visual_reason, resting, recent, mark, optional `universe` / `universe_node` / `world_hash_short` / `stage`, optional `probe` (`pixel`, `rgba`, `srgb8`, `hex`, `nodes`), optional `crop` (`width`, `height`, `origin`, `center`, `format`: \"png\", `data`), and optional `frame` (`width`, `height`, `visual_seq`, `luma_mean`, `nonfinite_count`, `format`: \"png\", `data`, or `{ unchanged: true }`)",
        ),
        op(
            "verify",
            "Cryptographically verifies a `.entc` World Capsule, `.entpkg` Capability Package archive, or `.entattest` Execution Attestation, optionally caching verified capsules and packages locally.",
            vec![
                needs(
                    "target",
                    Ty::Str,
                    "local path, `ent://<world_hash>`, `entpkg://<pkg_hash>`, or `http(s)://...` URL",
                ),
                may(
                    "cache",
                    Ty::Bool,
                    "also store a verified `.entc` capsule or `.entpkg` package in the local CAS and mounted shelf (default false)",
                ),
            ],
            "kind (`capsule` | `package` | `attestation`), verified, cryptographic identity (`world_hash`/`pkg_hash`, `uri`, `suite`, `author_fingerprint`), declared `capabilities`, `.entc` `proofs` and `packages` lineage, and optional `cached_path` / `cached_shelf` when `cache: true`",
        ),
        op(
            "quit",
            "Ends the connection, or on standard input the process.",
            vec![],
            "bye",
        ),
    ]
}

/// The operation named `name`.
pub fn operation(name: &str) -> Option<Operation> {
    operations().into_iter().find(|op| op.name == name)
}

/// Every operation's name, in order.
pub fn names() -> Vec<&'static str> {
    operations().iter().map(|op| op.name).collect()
}

/// Refuses a request that carries a field its operation does not take, or
/// lacks one it needs, naming the fields it takes. An unknown operation is
/// left to [`crate::handle`].
pub fn check(request: &Json) -> Result<(), Json> {
    let Some(object) = request.as_object() else {
        return Err(failure("a request is a JSON object"));
    };
    let Some(op) = object.get("op").and_then(Json::as_str).and_then(operation) else {
        return Ok(());
    };
    let takes: Vec<&str> = op.fields.iter().map(|field| field.name).collect();
    let listed = || {
        if takes.is_empty() {
            "no fields".to_owned()
        } else {
            takes
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    for key in object.keys() {
        if key == "op"
            || key == "id"
            || (key == "universe" && accepts_universe(op.name))
            || takes.contains(&key.as_str())
        {
            continue;
        }
        let similar = entelechy_language::nearest(key, takes.iter().copied());
        return Err(json!({
            "message": format!(
                "`{}` takes {}; `{key}` is not one of them{}",
                op.name,
                listed(),
                entelechy_language::suggestion(similar)
            ),
            "fields": takes,
            "similar": similar.into_iter().collect::<Vec<_>>(),
        }));
    }
    if let Some(missing) = op
        .fields
        .iter()
        .find(|field| field.required && !object.contains_key(field.name))
    {
        return Err(json!({
            "message": format!("`{}` needs `{}` ({}); it takes {}", op.name, missing.name, missing.doc, listed()),
            "fields": takes,
        }));
    }
    if accepts_universe(op.name)
        && let Some(value) = object.get("universe")
        && let Err(why) = Ty::Str.check(value, "universe")
    {
        return Err(json!({
            "message": format!("`{}`: {why}", op.name),
            "fields": takes,
            "field": "universe",
            "expected": Ty::Str.describe(),
        }));
    }
    for field in &op.fields {
        if let Some(value) = object.get(field.name)
            && let Err(why) = field.ty.check(value, field.name)
        {
            return Err(json!({
                "message": format!("`{}`: {why}", op.name),
                "fields": takes,
                "field": field.name,
                "expected": field.ty.describe(),
            }));
        }
    }
    Ok(())
}

impl Operation {
    /// The operation in full, as `help` answers it.
    pub fn json(&self) -> Json {
        json!({
            "op": self.name,
            "summary": self.summary,
            "fields": self.fields.iter().map(|field| json!({
                "name": field.name,
                "type": field.ty.describe(),
                "required": field.required,
                "doc": field.doc,
            })).collect::<Vec<_>>(),
            "answer": self.answer,
        })
    }

    /// Standard JSON Schema for this operation's arguments, matching
    /// [`check`].
    pub fn input_schema(&self) -> Json {
        let mut schema = fields_object_schema(&self.fields);
        if accepts_universe(self.name)
            && let Some(props) = schema.get_mut("properties").and_then(Json::as_object_mut)
        {
            props.insert(
                "universe".to_owned(),
                json!({
                    "type": "string",
                    "description": "Optional Multiverse branch name to target for this call without disturbing HEAD or other parallel agents' branches."
                }),
            );
        }
        schema
    }
}

/// The operations as `docs/PROTOCOL.md` shows them: one row each.
pub fn table() -> String {
    let mut out = String::from("| op | fields | answer |\n| --- | --- | --- |\n");
    for op in operations() {
        let fields = op
            .fields
            .iter()
            .map(|field| {
                format!(
                    "`{}`{}: {}",
                    field.name,
                    if field.required { "" } else { "?" },
                    field.ty.describe().replace('|', "\\|")
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!(
            "| `{}` | {} | {} |\n",
            op.name,
            fields,
            op.answer.replace('|', "\\|")
        ));
    }
    out
}

/// Concise preview of an offending JSON value for type-check diagnostics so
/// oversized document payloads never flood logs or agent context windows.
fn preview_value(value: &Json) -> String {
    const MAX_PREVIEW_CHARS: usize = 120;
    let rendered = value.to_string();
    if rendered.chars().count() <= MAX_PREVIEW_CHARS {
        return rendered;
    }
    match value {
        Json::String(s) => format!("\"<string, {} chars>\"", s.chars().count()),
        Json::Array(items) => format!("[array of {} items]", items.len()),
        Json::Object(map) => {
            if map.len() == 1
                && let Some((key, _)) = map.iter().next()
            {
                let short_key = if key.chars().count() > 48 {
                    let prefix: String = key.chars().take(48).collect();
                    format!("{prefix}...")
                } else {
                    key.clone()
                };
                format!("{{object with 1 key: \"{short_key}\"}}")
            } else {
                let mut keys: Vec<String> = map.keys().take(3).cloned().collect();
                keys.sort();
                let suffix = if map.len() > 3 { ", ..." } else { "" };
                format!(
                    "{{object with {} keys: {}{suffix}}}",
                    map.len(),
                    keys.join(", ")
                )
            }
        }
        _ => rendered.chars().take(MAX_PREVIEW_CHARS).collect(),
    }
}
