//! Operations that create: writing the scene, preparing, publishing and
//! retiring Kernels, setting parameters. A publish is checked against the
//! expected generation; a rejected change leaves the running version.

use entelechy_kernel::{Expect, Generation};
use serde_json::{Value as Json, json};

use entelechy_session::Session;

use crate::request::Request;
use crate::wire::{
    diagnostic_json, events_json, failure, manifest_json, value_from_json, value_json,
};

/// Replaces the scene document and syncs. The text is checked before it
/// reaches disk; with `expect`, the document must still be that version.
/// The text comes whole (`text`) or as `edits` of the one on disk, each
/// changing only the bytes of the statement or node member it names.
pub(crate) fn compose(session: &mut Session, request: &Request) -> Result<Json, Json> {
    compose_with(session, request, true)
}

/// [`compose`]; with `settle`, answered once the scene lands, otherwise
/// with the sync's events while the scene may still wait for its Kernels
/// ([`crate::Answers`] answers it once it lands).
pub(crate) fn compose_with(
    session: &mut Session,
    request: &Request,
    settle: bool,
) -> Result<Json, Json> {
    if request.get("documents").is_some() || request.get("path").is_some() {
        return compose_documents(session, request, settle);
    }
    let root = session.root().to_path_buf();
    let written = session.scene_text();
    let current = written
        .as_ref()
        .map(|text| document_version(text))
        .unwrap_or_default();
    if let Some(expect) = request.get("expect") {
        let expect = expect
            .as_str()
            .ok_or_else(|| failure("`expect` is the `version` `document` answered"))?;
        if current != expect {
            let mut refused = failure(format!(
                "the scene is at version {current}, not {expect}: it changed since it was read"
            ));
            refused["version"] = json!(current);
            // The document as it stands, to compose against.
            return Err(refused);
        }
    }
    let text = match (request.get("text"), request.get("edits")) {
        (Some(_), Some(_)) => {
            return Err(failure("`compose` takes `text` or `edits`, not both"));
        }
        (None, Some(edits)) => {
            let written = written.map_err(|e| failure(format!("{}: {e}", root.display())))?;
            entelechy_scene::edit::edit(&written, &edits_from_json(edits)?)
                .map_err(|e| failure(e.to_string()))?
        }
        _ => request.text("text")?,
    };
    // A text a sync rejects leaves the disk and the running scene as they
    // are; an accepted one replaces the file whole, so every reader,
    // the session's watcher included, sees one version.
    // A refusal is an error, as a refused publish is: why and where, the
    // document untouched at its version, and for `edits` the text they
    // made, which `line` counts in.
    if let Err(why) = session
        .write_scene(&text)
        .map_err(|e| failure(e.to_string()))?
    {
        let mut refused = diagnostic_json(&why);
        refused["version"] = json!(current);
        refused["path"] = json!(root.display().to_string());
        refused["written"] = json!(false);
        if request.get("edits").is_some() {
            refused["text"] = json!(text);
        }
        return Err(refused);
    }
    // The scene read here is this request's change: its Kernels published
    // and the scene replaced, or refused, as one.
    session.claim_scene();
    let events = if settle {
        session.sync_settled()
    } else {
        session.sync()
    };
    let reset_applied = apply_compose_reset(session, request.get("reset"))?;
    let mut out = json!({
        "events": events_json(&events),
        "version": document_version(&text),
        "path": root.display().to_string(),
        "written": true,
    });
    if reset_applied {
        out["reset"] = json!(true);
    }
    Ok(out)
}

/// One resolved document change prepared for `compose` or `trial`.
pub(crate) struct StagedChange {
    pub(crate) path: std::path::PathBuf,
    pub(crate) text: String,
    pub(crate) version: String,
    pub(crate) edited: bool,
}

/// Resolves document changes (`text` / `edits` / `path` / `documents` /
/// `expect`) against `session` without writing anything to the store.
/// Returns `Ok(vec![])` only when `allow_empty` is true and none of the
/// change fields were supplied.
pub(crate) fn resolve_changes(
    session: &Session,
    request: &Request,
    allow_empty: bool,
) -> Result<Vec<StagedChange>, Json> {
    resolve_changes_from_value(session, request.json(), allow_empty)
}

/// Resolves document changes from any JSON object (top-level request or one
/// speculative `trial` branch) against `session` without writing to the store.
pub(crate) fn resolve_changes_from_value(
    session: &Session,
    value: &Json,
    allow_empty: bool,
) -> Result<Vec<StagedChange>, Json> {
    let has_any = ["text", "edits", "path", "documents", "expect"]
        .iter()
        .any(|k| value.get(*k).is_some());
    if !has_any && allow_empty {
        return Ok(Vec::new());
    }
    let scene_name = session
        .root()
        .file_name()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| session.root().to_path_buf());
    let items: Vec<&serde_json::Map<String, Json>> = match value.get("documents") {
        Some(documents) => {
            if ["path", "text", "edits", "expect"]
                .iter()
                .any(|key| value.get(*key).is_some())
            {
                return Err(failure(
                    "`documents` carries each document's own `path`, `text` or `edits`, and `expect`; they stand in each, not beside it",
                ));
            }
            let list = documents
                .as_array()
                .ok_or_else(|| failure("`documents` is an array, one object a document"))?;
            if list.is_empty() {
                return Err(failure("`documents` names at least one document"));
            }
            list.iter()
                .map(|item| {
                    item.as_object()
                        .ok_or_else(|| failure("each of `documents` is an object"))
                })
                .collect::<Result<_, _>>()?
        }
        None => vec![
            value
                .as_object()
                .ok_or_else(|| failure("a request is an object"))?,
        ],
    };
    let mut changes = Vec::new();
    for item in items {
        let named = match item.get("path") {
            None => scene_name.clone(),
            Some(Json::String(path)) => std::path::PathBuf::from(path),
            Some(_) => {
                return Err(failure(
                    "`path` is a document's path, from the scene's directory",
                ));
            }
        };
        let (path, current) = session.composed_document(&named).map_err(|why| {
            let mut refused = failure(why);
            refused["path"] = json!(named.display().to_string());
            refused["written"] = json!(false);
            refused
        })?;
        let version = current.as_deref().map(document_version).unwrap_or_default();
        let at_fault = |message: String| {
            let mut refused = failure(message);
            refused["path"] = json!(path.display().to_string());
            refused["version"] = json!(version);
            refused["written"] = json!(false);
            refused
        };
        if let Some(expect) = item.get("expect") {
            let expect = expect
                .as_str()
                .ok_or_else(|| at_fault("`expect` is the `version` `document` answered".into()))?;
            if version != expect {
                return Err(at_fault(format!(
                    "`{}` is at version {}, not {expect}: it changed since it was read",
                    path.display(),
                    if version.is_empty() {
                        "none (it is not written)"
                    } else {
                        &version
                    }
                )));
            }
        }
        let text = match (item.get("text"), item.get("edits")) {
            (Some(_), Some(_)) => {
                return Err(at_fault(
                    "a document takes `text` or `edits`, not both".into(),
                ));
            }
            (None, Some(_))
                if !matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("ent" | "esn")
                ) =>
            {
                return Err(at_fault(
                    "replays and data inputs are written whole, by `text`; `edits` name a scene's or a Kernel document's statements".into(),
                ));
            }
            (None, Some(edits)) => entelechy_scene::edit::edit(
                current.as_deref().unwrap_or(""),
                &edits_from_json(edits)?,
            )
            .map_err(|e| at_fault(e.to_string()))?,
            (Some(Json::String(text)), None) => text.clone(),
            (Some(_), None) => return Err(at_fault("`text` is the document's whole text".into())),
            (None, None) => return Err(at_fault("a document changes by `text` or `edits`".into())),
        };
        changes.push(StagedChange {
            path,
            text,
            version,
            edited: item.get("edits").is_some(),
        });
    }
    Ok(changes)
}

/// [`compose`] of documents of the scene other than its root, or of
/// several at once: `path` names one (from the scene's directory), or
/// `documents` lists each with its own `path` (none for the scene),
/// `text` or `edits`, and `expect`. All are checked together before any
/// is written, and all are written or none.
fn compose_documents(session: &mut Session, request: &Request, settle: bool) -> Result<Json, Json> {
    let changes = resolve_changes(session, request, false)?;
    let texts: Vec<(std::path::PathBuf, String)> = changes
        .iter()
        .map(|c| (c.path.clone(), c.text.clone()))
        .collect();
    if let Err(refusal) = session
        .write_documents(&texts)
        .map_err(|e| failure(e.to_string()))?
    {
        let mut refused = diagnostic_json(&refusal.diagnostic);
        refused["path"] = json!(refusal.path.display().to_string());
        refused["written"] = json!(false);
        if let Some(change) = changes.iter().find(|c| c.path == refusal.path) {
            refused["version"] = json!(change.version);
            if change.edited {
                refused["text"] = json!(change.text);
            }
        }
        return Err(refused);
    }
    session.claim_scene();
    let events = if settle {
        session.sync_settled()
    } else {
        session.sync()
    };
    let reset_applied = apply_compose_reset(session, request.get("reset"))?;
    let root = session.root().display().to_string();
    let scene = session
        .scene_text()
        .map(|text| document_version(&text))
        .unwrap_or_default();
    let mut out = json!({
        "events": events_json(&events),
        "version": scene,
        "path": root,
        "written": true,
        "documents": changes.iter().map(|c| json!({ "path": c.path.display().to_string(), "version": document_version(&c.text) })).collect::<Vec<_>>(),
    });
    if reset_applied {
        out["reset"] = json!(true);
    }
    Ok(out)
}

fn apply_compose_reset(session: &mut Session, reset: Option<&Json>) -> Result<bool, Json> {
    let Some(val) = reset else {
        return Ok(false);
    };
    match val {
        Json::Bool(false) | Json::Null => Ok(false),
        Json::Bool(true) => {
            session.reset_state();
            Ok(true)
        }
        Json::String(s) if s.trim() == "*" => {
            session.reset_state();
            Ok(true)
        }
        Json::String(node) => {
            let id = entelechy_graph::NodeId(node.trim().to_owned().into());
            session
                .reset_port(&id, "result")
                .map_err(|e| failure(e.to_string()))?;
            Ok(true)
        }
        Json::Array(list) => {
            let mut any = false;
            for item in list {
                let Some(name) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err(failure("`reset` array entries must be node name strings"));
                };
                if name == "*" {
                    session.reset_state();
                    return Ok(true);
                }
                let id = entelechy_graph::NodeId(name.to_owned().into());
                session
                    .reset_port(&id, "result")
                    .map_err(|e| failure(e.to_string()))?;
                any = true;
            }
            Ok(any)
        }
        _ => Err(failure(
            "`reset` takes `true`, `\"*\"`, a node name, or a list of node names",
        )),
    }
}

/// `edits` as the scene takes them: each object names its target by kind
/// (`node`, `output`, `param`, `require`, `input`, `kernel`, `struct`,
/// `type`, `fn`, `use`), optionally a node's `member`, and `text`, the whole statement
/// or member, or null to remove it.
fn edits_from_json(edits: &Json) -> Result<Vec<entelechy_scene::edit::Edit>, Json> {
    use entelechy_scene::edit::{Edit, StatementKind, Target};
    const KINDS: [(&str, StatementKind); 10] = [
        ("node", StatementKind::Node),
        ("output", StatementKind::Output),
        ("param", StatementKind::Param),
        ("require", StatementKind::Require),
        ("input", StatementKind::Input),
        ("kernel", StatementKind::Kernel),
        ("struct", StatementKind::Struct),
        ("type", StatementKind::Type),
        ("fn", StatementKind::Fn),
        ("use", StatementKind::Use),
    ];
    let edits = edits
        .as_array()
        .ok_or_else(|| failure("`edits` is an array of edits"))?;
    edits
        .iter()
        .enumerate()
        .map(|(index, edit)| {
            let bad = |message: String| failure(format!("edit {index}: {message}"));
            let object = edit
                .as_object()
                .ok_or_else(|| bad("an edit is an object".into()))?;
            let named: Vec<(StatementKind, &str)> = KINDS
                .iter()
                .filter_map(|(key, kind)| {
                    object.get(*key).map(|name| (*kind, name.as_str().unwrap_or("")))
                })
                .collect();
            let [(kind, name)] = named.as_slice() else {
                return Err(bad(
                    "an edit names one thing: `node`, `output`, `param`, `require`, `input`, `kernel`, `struct`, `type`, `fn`, or `use`, and its name".into(),
                ));
            };
            if name.is_empty() {
                return Err(bad(format!("`{}` is a name", kind.keyword())));
            }
            let target = match object.get("member") {
                None => Target::Statement {
                    kind: *kind,
                    name: (*name).to_owned(),
                },
                Some(member) if *kind == StatementKind::Node => Target::Member {
                    node: (*name).to_owned(),
                    member: member
                        .as_str()
                        .filter(|m| !m.is_empty())
                        .ok_or_else(|| bad("`member` is a name".into()))?
                        .to_owned(),
                },
                Some(_) => return Err(bad("only a node has members".into())),
            };
            let text = match object.get("text") {
                Some(Json::Null) => None,
                Some(Json::String(text)) => Some(text.clone()),
                Some(_) => return Err(bad("`text` is a string, or null to remove".into())),
                None => {
                    return Err(bad(
                        "`text` is what stands there from now on, or null to remove it".into(),
                    ));
                }
            };
            Ok(Edit { target, text })
        })
        .collect()
}

/// A document's version: the digest of its text
/// ([`entelechy_session::history::digest`]), stable across builds and platforms.
pub(crate) fn document_version(text: &str) -> String {
    format!("{:016x}", entelechy_session::history::digest(text))
}

/// Reads again what changed on disk.
pub(crate) fn sync(session: &mut Session) -> Result<Json, Json> {
    Ok(json!({ "events": events_json(&session.sync()) }))
}

/// Prepares a Kernel without publishing it.
pub(crate) fn prepare(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let source = request.text("source")?;
    let candidate = session
        .prepare_source(&source)
        .map_err(|e| diagnostic_json(&e))?;
    let current = session
        .runtime()
        .kernel(candidate.id())
        .map(|version| version.generation().0);
    let mut json = manifest_json(
        candidate.manifest(),
        Generation(0),
        &candidate.module().structs,
    );
    json["generation"] = Json::Null;
    json["current"] = current.map_or(Json::Null, Json::from);
    Ok(json)
}

/// One in-flight `publish`: either a single Kernel or an atomic batch.
pub(crate) enum PublishInFlight {
    Single(entelechy_session::Publishing),
    Batch(entelechy_session::PublishingBatch),
}

fn parse_expect_value(raw: Option<&Json>) -> Result<Expect, Json> {
    match raw {
        None | Some(Json::Null) => Ok(Expect::Any),
        Some(Json::String(s)) if s == "any" => Ok(Expect::Any),
        Some(Json::String(s)) if s == "absent" => Ok(Expect::Absent),
        Some(Json::Number(n)) => Ok(Expect::Generation(Generation(
            n.as_u64()
                .ok_or_else(|| failure("`expect` generation must be a whole number"))?,
        ))),
        Some(_) => Err(failure(
            "`expect` is \"absent\", \"any\", or a generation number",
        )),
    }
}

/// Publishes one Kernel (`source`) or several atomically (`sources`).
pub(crate) fn publish(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let mut in_flight = publish_begin(session, request)?;
    loop {
        if let Some(answer) = publish_poll(session, &mut in_flight) {
            return answer;
        }
        session.wait_a_turn();
    }
}

/// A begun `publish`: every source compiled, and prepared off the frame
/// where the session does so.
pub(crate) fn publish_begin(
    session: &mut Session,
    request: &Request,
) -> Result<PublishInFlight, Json> {
    let has_single = request.get("source").is_some();
    let has_batch = request.get("sources").is_some();
    if has_single && has_batch {
        return Err(failure(
            "`publish` takes either `source` or `sources`, not both",
        ));
    }
    let default_expect = parse_expect_value(request.get("expect"))?;
    if has_batch {
        let list = request
            .get("sources")
            .and_then(Json::as_array)
            .ok_or_else(|| {
                failure("`sources` must be a non-empty array of Kernel source strings or `{source, expect?}` objects")
            })?;
        if list.is_empty() {
            return Err(failure("`sources` must contain at least one Kernel"));
        }
        let mut items = Vec::with_capacity(list.len());
        for (idx, entry) in list.iter().enumerate() {
            match entry {
                Json::String(src) => items.push((src.clone(), default_expect)),
                Json::Object(obj) => {
                    let src = obj.get("source").and_then(Json::as_str).ok_or_else(|| {
                        failure(format!("`sources[{idx}]` object requires string `source`"))
                    })?;
                    let item_expect = match obj.get("expect") {
                        Some(val) => parse_expect_value(Some(val))?,
                        None => default_expect,
                    };
                    items.push((src.to_owned(), item_expect));
                }
                _ => {
                    return Err(failure(format!(
                        "`sources[{idx}]` must be a Kernel source string or `{{\"source\": ..., \"expect\"?: ...}}`"
                    )));
                }
            }
        }
        let batch = session
            .publish_batch_later(&items)
            .map_err(|e| diagnostic_json(&e))?;
        return Ok(PublishInFlight::Batch(batch));
    }
    let source = request.text("source")?;
    let single = session
        .publish_later(&source, default_expect)
        .map_err(|e| diagnostic_json(&e))?;
    Ok(PublishInFlight::Single(single))
}

/// Polls an in-flight single or batch `publish`, returning `Some(answer)` once
/// all candidates have settled and swapped atomically (or refused).
pub(crate) fn publish_poll(
    session: &mut Session,
    in_flight: &mut PublishInFlight,
) -> Option<Result<Json, Json>> {
    match in_flight {
        PublishInFlight::Single(publishing) => session
            .publishing(publishing)
            .map(|published| published_json(session, published)),
        PublishInFlight::Batch(batch) => session
            .publishing_batch(batch)
            .map(|published| published_batch_json(session, published)),
    }
}

/// What a finished single `publish` answers.
pub(crate) fn published_json(
    session: &Session,
    published: Result<
        std::sync::Arc<entelechy_kernel::KernelVersion>,
        entelechy_session::Diagnostic,
    >,
) -> Result<Json, Json> {
    let version = published.map_err(|e| diagnostic_json(&e))?;
    let mut answer =
        json!({ "id": version.id().to_string(), "generation": version.generation().0 });
    // State this Kernel starts keeps what it committed; reset starts it
    // from the new law.
    let kept = session.started_by(version.id());
    if !kept.is_empty() {
        let resets: Vec<Json> = kept
            .iter()
            .filter_map(|at| entelechy_graph::split_port(at))
            .map(|(node, port)| json!({ "op": "reset", "node": *node.0, "port": port }))
            .collect();
        answer["keeps"] = json!(kept);
        answer["reset"] = Json::Array(resets);
    }
    Ok(answer)
}

/// What a finished atomic multi-Kernel `publish` answers.
pub(crate) fn published_batch_json(
    session: &Session,
    published: Result<
        Vec<std::sync::Arc<entelechy_kernel::KernelVersion>>,
        entelechy_session::Diagnostic,
    >,
) -> Result<Json, Json> {
    let versions = published.map_err(|e| diagnostic_json(&e))?;
    let mut entries = Vec::with_capacity(versions.len());
    let mut all_kept = Vec::new();
    let mut seen_kept = std::collections::BTreeSet::new();
    for version in &versions {
        let mut entry =
            json!({ "id": version.id().to_string(), "generation": version.generation().0 });
        let kept = session.started_by(version.id());
        if !kept.is_empty() {
            let resets: Vec<Json> = kept
                .iter()
                .filter_map(|at| entelechy_graph::split_port(at))
                .map(|(node, port)| json!({ "op": "reset", "node": *node.0, "port": port }))
                .collect();
            for k in &kept {
                if seen_kept.insert(k.clone()) {
                    all_kept.push(k.clone());
                }
            }
            entry["keeps"] = json!(kept);
            entry["reset"] = Json::Array(resets);
        }
        entries.push(entry);
    }
    let mut answer = json!({
        "atomic": true,
        "count": entries.len(),
        "published": entries,
    });
    if !all_kept.is_empty() {
        let resets: Vec<Json> = all_kept
            .iter()
            .filter_map(|at| entelechy_graph::split_port(at))
            .map(|(node, port)| json!({ "op": "reset", "node": *node.0, "port": port }))
            .collect();
        answer["keeps"] = json!(all_kept);
        answer["reset"] = Json::Array(resets);
    }
    Ok(answer)
}

/// Retires a published Kernel.
pub(crate) fn retire(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let id = request.kernel()?;
    if session
        .runtime()
        .kernel(&id)
        .is_some_and(|version| version.native().is_some())
    {
        return Err(failure(format!(
            "`{id}` is a native operation of the Host: it is neither retired nor replaced"
        )));
    }
    Ok(json!({ "retired": session.retire_kernel(&id) }))
}

/// Sets one graph parameter (`name` + `value`) or several atomically (`values`).
pub(crate) fn param(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let has_values = request.get("values").is_some();
    let has_single = request.get("name").is_some() || request.get("value").is_some();
    if has_values && has_single {
        return Err(failure(
            "`param` takes either `name` and `value`, or `values`, not both",
        ));
    }
    if has_values {
        return param_batch(session, request);
    }
    let name = request.text("name")?;
    let raw = request.field("value")?;
    let (ty, given) = validate_param_entry(session, &name, raw)?;
    apply_param_entry(session, &name, given, &ty, raw)?;
    let value = session.params().get(&name).cloned().expect("just set");
    // A param that sizes the graph lowers the document now, as this
    // request's change.
    session.claim_scene();
    let events = session.sync();
    Ok(json!({ "name": name, "value": value_json(&value), "events": events_json(&events) }))
}

fn validate_param_entry(
    session: &mut Session,
    name: &str,
    raw: &Json,
) -> Result<(Option<String>, entelechy_kernel::Value), Json> {
    // The name is judged before the value, so a value for a param that
    // lives elsewhere is answered with where it lives.
    let ty = session.param_type(name).map_err(failure)?;
    let given = value_from_json(raw).map_err(|mut refused| {
        if let (Some(ty), Some(message)) = (&ty, refused["message"].as_str()) {
            refused["message"] = json!(format!("param `{name}` is of type {ty}; {message}"));
        }
        refused
    })?;
    if let Some(graph) = session.graph()
        && let Some(declared) = graph.params.iter().find(|p| p.name == name)
        && given.shaped_like(&declared.default).is_none()
    {
        return Err(failure(format!(
            "param `{name}` is of type {}; {raw} is not one",
            declared.ty
        )));
    }
    Ok((ty, given))
}

fn apply_param_entry(
    session: &mut Session,
    name: &str,
    given: entelechy_kernel::Value,
    ty: &Option<String>,
    raw: &Json,
) -> Result<(), Json> {
    // A value of another shape is refused as the caller wrote it.
    session.set_param(name, given).map_err(|why| match ty {
        Some(ty) => failure(format!("param `{name}` is of type {ty}; {raw} is not one")),
        None => failure(why),
    })
}

/// Validates every `{name: value}` entry against `session` before applying any,
/// returning the applied parameter map serialized as JSON.
pub(crate) fn apply_param_map(
    session: &mut Session,
    values: &serde_json::Map<String, Json>,
) -> Result<serde_json::Map<String, Json>, Json> {
    let mut validated = Vec::with_capacity(values.len());
    for (name, raw) in values {
        let (ty, given) = validate_param_entry(session, name, raw)?;
        validated.push((name.clone(), ty, raw, given));
    }
    for (name, ty, raw, given) in validated {
        apply_param_entry(session, &name, given, &ty, raw)?;
    }
    let mut applied = serde_json::Map::with_capacity(values.len());
    for name in values.keys() {
        let value = session.params().get(name).cloned().expect("just set");
        applied.insert(name.clone(), value_json(&value));
    }
    Ok(applied)
}

fn param_batch(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let values = request
        .field("values")?
        .as_object()
        .ok_or_else(|| failure("`values` must be an object mapping param names to values"))?;
    if values.is_empty() {
        return Err(failure("`values` must set at least one param"));
    }
    let applied = apply_param_map(session, values)?;
    session.claim_scene();
    let events = session.sync();
    Ok(json!({ "values": applied, "events": events_json(&events) }))
}
