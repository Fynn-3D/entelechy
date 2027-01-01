//! Operations that create: writing the scene, preparing, publishing and
//! retiring Kernels, setting parameters. A publish is checked against the
//! expected generation; a rejected change leaves the running version.

use std::collections::BTreeMap;
use std::path::PathBuf;

use entelechy_kernel::{Expect, Generation};
use serde_json::{Value as Json, json};

use entelechy_session::{ComposeDraft, DraftDocument, Session};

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
    if let Some(draft_field) = request.get("draft") {
        let has_changes = [
            "text",
            "edits",
            "path",
            "documents",
            "expect",
            "from_node",
            "from_output",
            "from_input",
        ]
        .iter()
        .any(|k| request.get(k).is_some());
        match draft_field {
            Json::Null | Json::Bool(false) => {
                let cleared = session.clear_compose_draft();
                if !has_changes {
                    return Ok(json!({
                        "draft_cleared": cleared,
                        "written": false,
                    }));
                }
            }
            Json::Bool(true) | Json::String(_) => {
                return compose_documents(session, request, settle);
            }
            _ => {
                return Err(failure(
                    "`draft` takes a draft id string, `true` to resume the active draft, or `null`/`false` to discard it",
                ));
            }
        }
    }
    if request.get("documents").is_some()
        || request.get("path").is_some()
        || request.get("from_node").is_some()
        || request.get("from_output").is_some()
        || request.get("from_input").is_some()
    {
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
    // made, which `line` counts in. Retain the candidate in the session's
    // in-memory draft so the caller can patch only the failing declaration.
    if let Err(why) = session
        .write_scene(&text)
        .map_err(|e| failure(e.to_string()))?
    {
        let mut refused = diagnostic_json(&why);
        refused["version"] = json!(current);
        refused["path"] = json!(session.display_path(&root));
        refused["written"] = json!(false);
        if request.get("edits").is_some() {
            refused["text"] = json!(text);
        }
        if let Ok(landed) = session.composable(&root) {
            let mut staged = BTreeMap::new();
            staged.insert(
                landed.clone(),
                DraftDocument {
                    path: landed,
                    text,
                    base_version: current,
                },
            );
            if let Some(draft) = session.set_compose_draft(staged) {
                attach_draft_error(session, &mut refused, &draft);
            }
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
        "path": session.display_path(&root),
    });
    mark_write_persistence(session, &mut out);
    if reset_applied {
        out["reset"] = json!(true);
    }
    Ok(out)
}

/// Records whether a committed document mutation actually flushed to disk
/// (`written: true`) or was staged into an active Shell working buffer
/// (`written: false, buffered: true`) until explicit `save`.
pub(crate) fn mark_write_persistence(session: &Session, out: &mut Json) {
    let buffered = session.has_working_buffer();
    out["written"] = json!(!buffered);
    if buffered {
        out["buffered"] = json!(true);
    }
}

fn attach_draft_error(session: &Session, refused: &mut Json, draft: &ComposeDraft) {
    let docs: Vec<String> = draft
        .documents
        .keys()
        .map(|path| session.relative_document_path(path))
        .collect();
    refused["draft"] = json!(draft.id);
    refused["draft_documents"] = json!(docs);
}

/// Payload of one staged change in `compose` or `trial`.
pub(crate) enum StagedContent {
    /// UTF-8 document or text data file.
    Text(String),
    /// Canonical `.field` Typed Field bytes frozen from a live Host Handle.
    Field { bytes: Vec<u8>, detail: String },
}

/// One resolved document or frozen `.field` change prepared for `compose` or `trial`.
pub(crate) struct StagedChange {
    pub(crate) path: std::path::PathBuf,
    pub(crate) content: StagedContent,
    pub(crate) version: String,
    pub(crate) edited: bool,
}

type StagedTextsAndFields = (Vec<(PathBuf, String)>, Vec<(PathBuf, Vec<u8>)>);

impl StagedChange {
    pub(crate) fn new_version(&self) -> String {
        match &self.content {
            StagedContent::Text(text) => document_version(text),
            StagedContent::Field { bytes, .. } => document_version_bytes(bytes),
        }
    }

    pub(crate) fn as_text(&self) -> Option<&str> {
        match &self.content {
            StagedContent::Text(text) => Some(text.as_str()),
            StagedContent::Field { .. } => None,
        }
    }

    pub(crate) fn split_texts_and_fields(changes: &[Self]) -> StagedTextsAndFields {
        let mut texts = Vec::new();
        let mut fields = Vec::new();
        for c in changes {
            match &c.content {
                StagedContent::Text(text) => texts.push((c.path.clone(), text.clone())),
                StagedContent::Field { bytes, .. } => fields.push((c.path.clone(), bytes.clone())),
            }
        }
        (texts, fields)
    }
}

/// Resolves document changes (`text` / `edits` / `from_node` / `from_output` /
/// `from_input` / `path` / `documents` / `expect`) against `session` without
/// writing anything to the store. Returns `Ok(vec![])` only when `allow_empty`
/// is true and none of the change fields were supplied.
pub(crate) fn resolve_changes(
    session: &mut Session,
    request: &Request,
    allow_empty: bool,
) -> Result<Vec<StagedChange>, Json> {
    resolve_changes_from_value(session, request.json(), allow_empty)
}

/// Resolves document changes from any JSON object (top-level request or one
/// speculative `trial` branch) against `session` without writing to the store.
pub(crate) fn resolve_changes_from_value(
    session: &mut Session,
    value: &Json,
    allow_empty: bool,
) -> Result<Vec<StagedChange>, Json> {
    let (changes, first_err) = resolve_changes_partial(session, value, allow_empty, None);
    match first_err {
        Some(err) => Err(err),
        None => Ok(changes),
    }
}

/// Resolves as many document changes as possible against `session` (and an
/// optional staged [`ComposeDraft`] base for `edits`). Returns every document
/// that resolved cleanly alongside the first refusal error, if any, so a
/// multi-document `compose` can retain valid candidate files in its draft even
/// when one sibling document's `edits` fail.
fn resolve_changes_partial(
    session: &mut Session,
    value: &Json,
    allow_empty: bool,
    draft_base: Option<&BTreeMap<PathBuf, DraftDocument>>,
) -> (Vec<StagedChange>, Option<Json>) {
    let has_any = [
        "text",
        "edits",
        "path",
        "documents",
        "expect",
        "from_node",
        "from_output",
        "from_input",
    ]
    .iter()
    .any(|k| value.get(*k).is_some());
    if !has_any && allow_empty {
        return (Vec::new(), None);
    }
    let scene_name = session
        .root()
        .file_name()
        .map(PathBuf::from)
        .unwrap_or_else(|| session.root().to_path_buf());
    let items: Vec<&serde_json::Map<String, Json>> = match value.get("documents") {
        Some(documents) => {
            if [
                "path",
                "text",
                "edits",
                "expect",
                "from_node",
                "port",
                "from_output",
                "from_input",
            ]
            .iter()
            .any(|key| value.get(*key).is_some())
            {
                return (
                    Vec::new(),
                    Some(failure(
                        "`documents` carries each document's own `path`, `text` or `edits`, and `expect`; they stand in each, not beside it",
                    )),
                );
            }
            let Some(list) = documents.as_array() else {
                return (
                    Vec::new(),
                    Some(failure("`documents` is an array, one object a document")),
                );
            };
            if list.is_empty() {
                return (
                    Vec::new(),
                    Some(failure("`documents` names at least one document")),
                );
            }
            let mut objs = Vec::with_capacity(list.len());
            for item in list {
                let Some(obj) = item.as_object() else {
                    return (
                        Vec::new(),
                        Some(failure("each of `documents` is an object")),
                    );
                };
                objs.push(obj);
            }
            objs
        }
        None => match value.as_object() {
            Some(obj) => vec![obj],
            None => return (Vec::new(), Some(failure("a request is an object"))),
        },
    };
    let root_canon = session
        .composable(session.root())
        .unwrap_or_else(|_| session.root().to_path_buf());
    let batch_touches_scene = items.iter().any(|item| match item.get("path") {
        None => true,
        Some(Json::String(path)) => {
            session
                .composable(std::path::Path::new(path))
                .ok()
                .as_deref()
                == Some(root_canon.as_path())
        }
        Some(_) => false,
    }) || draft_base.is_some_and(|draft| draft.contains_key(&root_canon));
    let mut changes = Vec::new();
    let mut first_err: Option<Json> = None;
    for item in items {
        let mut fail = |err: Json| {
            if first_err.is_none() {
                first_err = Some(err);
            }
        };
        let named = match item.get("path") {
            None => scene_name.clone(),
            Some(Json::String(path)) => PathBuf::from(path),
            Some(_) => {
                fail(failure(
                    "`path` is a document's path, from the scene's directory",
                ));
                continue;
            }
        };
        let from_node = item.get("from_node").and_then(Json::as_str);
        let from_output = item.get("from_output").and_then(Json::as_str);
        let from_input = item.get("from_input").and_then(Json::as_str);
        let freeze_sources = usize::from(from_node.is_some())
            + usize::from(from_output.is_some())
            + usize::from(from_input.is_some());
        if freeze_sources > 0 {
            if freeze_sources > 1 || item.get("text").is_some() || item.get("edits").is_some() {
                fail(failure(
                    "a frozen `.field` entry takes exactly one of `from_node`, `from_output`, or `from_input` (and no `text`/`edits`)",
                ));
                continue;
            }
            if item.get("path").is_none() {
                fail(failure(
                    "freezing a Typed Field requires `path` ending in `.field` (e.g. `\"data/map.field\"`)",
                ));
                continue;
            }
            let path = match session.composable_field_path(&named) {
                Ok(p) => p,
                Err(why) => {
                    let mut refused = failure(why);
                    refused["path"] = json!(session.display_path(&named));
                    refused["written"] = json!(false);
                    fail(refused);
                    continue;
                }
            };
            let port = item.get("port").and_then(Json::as_str);
            let (bytes, detail) =
                match session.encode_live_field(from_node, port, from_output, from_input) {
                    Ok(encoded) => encoded,
                    Err(why) => {
                        let mut refused = failure(why);
                        refused["path"] = json!(session.display_path(&path));
                        refused["written"] = json!(false);
                        fail(refused);
                        continue;
                    }
                };
            changes.push(StagedChange {
                path,
                content: StagedContent::Field { bytes, detail },
                version: String::new(),
                edited: false,
            });
            continue;
        }
        let (path, current) = match session.composed_document_in_batch(&named, batch_touches_scene)
        {
            Ok(found) => found,
            Err(why) => {
                let mut refused = failure(why);
                refused["path"] = json!(session.display_path(&named));
                refused["written"] = json!(false);
                fail(refused);
                continue;
            }
        };
        let version = current.as_deref().map(document_version).unwrap_or_default();
        let at_fault = |message: String| {
            let mut refused = failure(message);
            refused["path"] = json!(session.display_path(&path));
            refused["version"] = json!(version);
            refused["written"] = json!(false);
            refused
        };
        if let Some(expect) = item.get("expect") {
            let Some(expect) = expect.as_str() else {
                fail(at_fault(
                    "`expect` is the `version` `document` answered".into(),
                ));
                continue;
            };
            if version != expect {
                fail(at_fault(format!(
                    "`{}` is at version {}, not {expect}: it changed since it was read",
                    path.display(),
                    if version.is_empty() {
                        "none (it is not written)"
                    } else {
                        &version
                    }
                )));
                continue;
            }
        }
        let text = match (item.get("text"), item.get("edits")) {
            (Some(_), Some(_)) => {
                fail(at_fault(
                    "a document takes `text` or `edits`, not both".into(),
                ));
                continue;
            }
            (None, Some(_))
                if !matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("ent" | "esn")
                ) =>
            {
                fail(at_fault(
                    "replays and data inputs are written whole, by `text`; `edits` name a scene's or a Kernel document's statements".into(),
                ));
                continue;
            }
            (None, Some(edits)) => {
                let parsed_edits = match edits_from_json(edits) {
                    Ok(e) => e,
                    Err(e) => {
                        fail(e);
                        continue;
                    }
                };
                // When resuming a draft, apply `edits` on top of the staged draft
                // version of this document so callers can patch even newly staged
                // files without resending them whole.
                let base_text = draft_base
                    .and_then(|base| base.get(&path))
                    .map(|doc| doc.text.as_str())
                    .or(current.as_deref())
                    .unwrap_or("");
                match entelechy_scene::edit::edit(base_text, &parsed_edits) {
                    Ok(edited) => edited,
                    Err(e) => {
                        fail(at_fault(e.to_string()));
                        continue;
                    }
                }
            }
            (Some(Json::String(text)), None) => text.clone(),
            (Some(_), None) => {
                fail(at_fault("`text` is the document's whole text".into()));
                continue;
            }
            (None, None) => {
                fail(at_fault("a document changes by `text` or `edits`".into()));
                continue;
            }
        };
        changes.push(StagedChange {
            path,
            content: StagedContent::Text(text),
            version,
            edited: item.get("edits").is_some(),
        });
    }
    (changes, first_err)
}

/// [`compose`] of documents of the scene other than its root, of several at
/// once, or resuming a staged `draft`: `path` names one (from the scene's
/// directory), or `documents` lists each with its own `path` (none for the
/// scene), `text` or `edits`, and `expect`. All are checked together before
/// any is written, and all are written or none. When refused, candidate
/// documents are retained in memory under a returned `draft` id so the caller
/// can patch only the failing file(s) on retry.
fn compose_documents(session: &mut Session, request: &Request, settle: bool) -> Result<Json, Json> {
    let draft_base: Option<ComposeDraft> = match request.get("draft") {
        Some(Json::Bool(true)) => match session.compose_draft().cloned() {
            Some(draft) => Some(draft),
            None => {
                let mut err = failure("no compose draft is staged");
                err["written"] = json!(false);
                return Err(err);
            }
        },
        Some(Json::String(want_id)) => match session.compose_draft().cloned() {
            Some(draft) if draft.id == *want_id => Some(draft),
            Some(draft) => {
                let mut err = failure(format!("compose draft is `{}`, not `{want_id}`", draft.id));
                err["written"] = json!(false);
                attach_draft_error(session, &mut err, &draft);
                return Err(err);
            }
            None => {
                let mut err = failure(format!(
                    "no compose draft is staged (requested `{want_id}`)"
                ));
                err["written"] = json!(false);
                return Err(err);
            }
        },
        _ => None,
    };

    let resuming = draft_base.is_some();
    let base_map = draft_base.as_ref().map(|d| &d.documents);
    let (resolved, resolve_err) =
        resolve_changes_partial(session, request.json(), resuming, base_map);

    if let Some(mut err) = resolve_err {
        // Retain all cleanly resolved candidate documents (plus any prior draft
        // entries) so a single bad edit in a multi-file batch never discards
        // sibling files the caller already sent.
        let mut staged: BTreeMap<PathBuf, DraftDocument> =
            draft_base.map(|d| d.documents).unwrap_or_default();
        for change in &resolved {
            if let Some(text) = change.as_text() {
                staged.insert(
                    change.path.clone(),
                    DraftDocument {
                        path: change.path.clone(),
                        text: text.to_owned(),
                        base_version: change.version.clone(),
                    },
                );
            }
        }
        if !staged.is_empty()
            && (resuming || resolved.len() > 1 || request.get("documents").is_some())
            && let Some(saved) = session.set_compose_draft(staged)
        {
            attach_draft_error(session, &mut err, &saved);
        }
        return Err(err);
    }

    // Merge staged draft documents with the newly resolved patches while
    // guarding against concurrent external modifications to untouched draft files.
    let root_canon = session
        .composable(session.root())
        .unwrap_or_else(|_| session.root().to_path_buf());
    let merged_touches_scene = resolved.iter().any(|c| c.path == root_canon)
        || draft_base
            .as_ref()
            .is_some_and(|d| d.documents.contains_key(&root_canon));
    let mut merged: Vec<StagedChange> = Vec::new();
    if let Some(draft) = &draft_base {
        for (path, doc) in &draft.documents {
            if resolved.iter().any(|c| c.path == *path) {
                continue;
            }
            let (_, current) = session
                .composed_document_in_batch(path, merged_touches_scene)
                .map_err(|why| {
                    let mut refused = failure(why);
                    refused["path"] = json!(session.display_path(path));
                    refused["written"] = json!(false);
                    refused
                })?;
            let current_ver = current.as_deref().map(document_version).unwrap_or_default();
            if current_ver != doc.base_version {
                let mut refused = failure(format!(
                    "`{}` changed in the store (version {}) since draft `{}` was staged (expected {}); re-read it or clear the draft with `draft: null`",
                    session.display_path(path),
                    if current_ver.is_empty() {
                        "none"
                    } else {
                        &current_ver
                    },
                    draft.id,
                    if doc.base_version.is_empty() {
                        "none (new)"
                    } else {
                        &doc.base_version
                    }
                ));
                refused["path"] = json!(session.display_path(path));
                refused["version"] = json!(current_ver);
                refused["written"] = json!(false);
                return Err(refused);
            }
            merged.push(StagedChange {
                path: path.clone(),
                content: StagedContent::Text(doc.text.clone()),
                version: doc.base_version.clone(),
                edited: false,
            });
        }
    }
    merged.extend(resolved);
    if merged.is_empty() {
        return Err(failure("`compose` has no documents to write"));
    }

    let (texts, fields) = StagedChange::split_texts_and_fields(&merged);
    if let Err(refusal) = session
        .write_documents_with_fields(&texts, &fields)
        .map_err(|e| failure(e.to_string()))?
    {
        let mut refused = diagnostic_json(&refusal.diagnostic);
        refused["path"] = json!(session.display_path(&refusal.path));
        refused["written"] = json!(false);
        if let Some(change) = merged.iter().find(|c| c.path == refusal.path) {
            refused["version"] = json!(change.version);
            if change.edited
                && let Some(text) = change.as_text()
            {
                refused["text"] = json!(text);
            }
        }
        let mut staged = BTreeMap::new();
        for change in &merged {
            if let Some(text) = change.as_text() {
                staged.insert(
                    change.path.clone(),
                    DraftDocument {
                        path: change.path.clone(),
                        text: text.to_owned(),
                        base_version: change.version.clone(),
                    },
                );
            }
        }
        if let Some(saved) = session.set_compose_draft(staged) {
            attach_draft_error(session, &mut refused, &saved);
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
    let root = session.scene_display_uri();
    let scene = session
        .scene_text()
        .map(|text| document_version(&text))
        .unwrap_or_default();
    let mut out = json!({
        "events": events_json(&events),
        "version": scene,
        "path": root,
        "documents": merged.iter().map(|c| {
            let mut item = json!({ "path": session.display_path(&c.path), "version": c.new_version() });
            if let StagedContent::Field { detail, .. } = &c.content {
                item["field"] = json!(detail);
            }
            item
        }).collect::<Vec<_>>(),
    });
    mark_write_persistence(session, &mut out);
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
            let target = match named.as_slice() {
                [] => {
                    if object.get("member").is_some() {
                        return Err(bad("a `member` edit names its `node`".into()));
                    }
                    if text.is_none() {
                        return Err(bad(
                            "removal (`text`: null) must name the statement or node member to remove".into(),
                        ));
                    }
                    Target::Declarations
                }
                [(kind, name)] => {
                    if name.is_empty() {
                        return Err(bad(format!("`{}` is a name", kind.keyword())));
                    }
                    match object.get("member") {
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
                    }
                }
                _ => {
                    return Err(bad(
                        "an edit names at most one target: `node`, `output`, `param`, `require`, `input`, `kernel`, `struct`, `type`, `fn`, or `use`".into(),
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

/// Stable 64-bit content version digest for binary `.field` assets.
pub(crate) fn document_version_bytes(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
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

/// One in-flight `publish`: a single Kernel, an atomic batch, or an immediate
/// persistence of an already-published live Kernel (`kernel` + `persist: true`).
pub(crate) enum PublishInFlight {
    Single {
        publishing: entelechy_session::Publishing,
        source: String,
        persist: bool,
    },
    Batch {
        batch: entelechy_session::PublishingBatch,
        sources: Vec<String>,
        persist: bool,
    },
    Persisted(Option<Result<Json, Json>>),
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

/// Extracts the single top-level `kernel` id from `source`, if it parses and
/// declares exactly one Kernel. Returns `None` when parsing fails so the full
/// Kernel compiler produces line/column diagnostics.
fn extract_single_kernel_id(source: &str) -> Option<entelechy_kernel::KernelId> {
    let outline = entelechy_language::outline(source).ok()?;
    let mut kernels = outline
        .statements
        .iter()
        .filter(|s| s.kind == entelechy_language::StatementKind::Kernel);
    let first = kernels.next()?;
    if kernels.next().is_some() {
        return None;
    }
    first.name.parse().ok()
}

/// Plans AST-preserving write-back of one or more `(KernelId, source)` entries
/// into their owning project `.ent`/`.esn` documents without touching disk.
/// Multiple Kernels owned by the same file are spliced sequentially in order so
/// they never clobber one another.
fn stage_persist_documents(
    session: &Session,
    items: &[(entelechy_kernel::KernelId, String)],
) -> Result<Vec<(PathBuf, String)>, Json> {
    use entelechy_scene::edit::{Edit, StatementKind, Target};

    let mut order: Vec<PathBuf> = Vec::new();
    let mut staged: BTreeMap<PathBuf, String> = BTreeMap::new();

    for (id, source) in items {
        if session
            .runtime()
            .kernel(id)
            .is_some_and(|version| version.native().is_some())
        {
            return Err(failure(format!(
                "`{id}` is a native operation of the Host and cannot be persisted to a document"
            )));
        }
        let Some(owner) = session.kernel_owner(id) else {
            return Err(failure(format!(
                "`{id}` has no owning project document; use `compose` to add it to a `.ent` or `.esn` file"
            )));
        };
        if owner
            .components()
            .any(|c| c.as_os_str().to_string_lossy().ends_with(".entpkg"))
        {
            return Err(failure(format!(
                "`{id}` belongs to a read-only `.entpkg` package and cannot be persisted"
            )));
        }
        let (landed, existing) = session.composed_document(&owner).map_err(|why| {
            let mut refused = failure(format!("cannot persist `{id}`: {why}"));
            refused["written"] = json!(false);
            refused
        })?;
        let current = if let Some(prev) = staged.get(&landed) {
            prev.clone()
        } else {
            existing.ok_or_else(|| {
                failure(format!(
                    "owning document `{}` for `{id}` does not exist in the store",
                    session.display_path(&landed)
                ))
            })?
        };
        let doc_outline = entelechy_language::outline(&current).map_err(|e| {
            failure(format!(
                "owning document `{}` does not parse: {e}",
                session.display_path(&landed)
            ))
        })?;
        let id_str = id.to_string();
        let has_top_level_kernel = doc_outline
            .statements
            .iter()
            .any(|s| s.kind == StatementKind::Kernel && s.name == id_str);
        if !has_top_level_kernel {
            return Err(failure(format!(
                "`{id}` is not a top-level `kernel` declaration in `{}` (inline `node` Kernels are edited with `compose`)",
                session.display_path(&landed)
            )));
        }
        let updated = entelechy_scene::edit::edit(
            &current,
            &[Edit {
                target: Target::Declarations,
                text: Some(source.clone()),
            }],
        )
        .map_err(|e| {
            failure(format!(
                "cannot splice `{id}` into `{}`: {e}",
                session.display_path(&landed)
            ))
        })?;
        if !staged.contains_key(&landed) {
            order.push(landed.clone());
        }
        staged.insert(landed, updated);
    }

    Ok(order
        .into_iter()
        .map(|path| {
            let text = staged.remove(&path).expect("staged path present");
            (path, text)
        })
        .collect())
}

fn check_persist_documents(session: &Session, planned: &[(PathBuf, String)]) -> Result<(), Json> {
    if let Err(refusal) = session.check_documents(planned) {
        let mut refused = diagnostic_json(&refusal.diagnostic);
        refused["path"] = json!(session.display_path(&refusal.path));
        refused["written"] = json!(false);
        return Err(refused);
    }
    Ok(())
}

fn write_and_sync_persisted(
    session: &mut Session,
    planned: &[(PathBuf, String)],
) -> Result<Vec<entelechy_session::Event>, Json> {
    match session
        .write_documents(planned)
        .map_err(|e| failure(e.to_string()))?
    {
        Ok(()) => {
            session.claim_scene();
            Ok(session.sync_settled())
        }
        Err(refusal) => {
            let mut refused = diagnostic_json(&refusal.diagnostic);
            refused["path"] = json!(session.display_path(&refusal.path));
            refused["written"] = json!(false);
            Err(refused)
        }
    }
}

fn attach_kept_resets(session: &Session, id: &entelechy_kernel::KernelId, target: &mut Json) {
    let kept = session.started_by(id);
    if !kept.is_empty() {
        let resets: Vec<Json> = kept
            .iter()
            .filter_map(|at| entelechy_graph::split_port(at))
            .map(|(node, port)| json!({ "op": "reset", "node": *node.0, "port": port }))
            .collect();
        target["keeps"] = json!(kept);
        target["reset"] = Json::Array(resets);
    }
}

/// Publishes one Kernel (`source`), several atomically (`sources`), or persists
/// an already-live published Kernel (`kernel` with `persist: true`).
pub(crate) fn publish(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let mut in_flight = publish_begin(session, request)?;
    loop {
        if let Some(answer) = publish_poll(session, &mut in_flight) {
            return answer;
        }
        session.wait_a_turn();
    }
}

/// A begun `publish`: every source compiled, pre-flight persist checks run when
/// `persist: true`, and prepared off the frame where the session does so.
pub(crate) fn publish_begin(
    session: &mut Session,
    request: &Request,
) -> Result<PublishInFlight, Json> {
    let has_single = request.get("source").is_some();
    let has_batch = request.get("sources").is_some();
    let has_kernel = request.get("kernel").is_some();
    let persist = request
        .get("persist")
        .and_then(Json::as_bool)
        .unwrap_or(false);

    if has_kernel && (has_single || has_batch) {
        return Err(failure(
            "`publish` takes one of `source`, `sources`, or `kernel` (with `persist: true`)",
        ));
    }
    if has_single && has_batch {
        return Err(failure(
            "`publish` takes either `source` or `sources`, not both",
        ));
    }
    let default_expect = parse_expect_value(request.get("expect"))?;

    if has_kernel {
        if !persist {
            return Err(failure(
                "`kernel` persists an already-published live Kernel to its owning document and requires `persist: true`",
            ));
        }
        let id = request.kernel()?;
        let version = session
            .runtime()
            .kernel(&id)
            .ok_or_else(|| failure(format!("no Kernel `{id}` is published")))?;
        if version.native().is_some() {
            return Err(failure(format!(
                "`{id}` is a native operation of the Host and cannot be persisted to a document"
            )));
        }
        match default_expect {
            Expect::Any => {}
            Expect::Generation(want) if version.generation() == want => {}
            Expect::Generation(want) => {
                return Err(failure(format!(
                    "`{id}` is at generation {}, not {}",
                    version.generation().0,
                    want.0
                )));
            }
            Expect::Absent => {
                return Err(failure(format!(
                    "`expect: \"absent\"` cannot be used with `kernel` (`{id}` is already published)"
                )));
            }
        }
        let source = version.source().to_owned();
        let prev_gen = version.generation().0;
        let planned = stage_persist_documents(session, &[(id.clone(), source)])?;
        let events = write_and_sync_persisted(session, &planned)?;
        let generation = session
            .runtime()
            .kernel(&id)
            .map_or(prev_gen, |v| v.generation().0);
        let (path, text) = &planned[0];
        let mut answer = json!({
            "id": id.to_string(),
            "generation": generation,
            "path": session.display_path(path),
            "version": document_version(text),
            "events": events_json(&events),
        });
        mark_write_persistence(session, &mut answer);
        attach_kept_resets(session, &id, &mut answer);
        return Ok(PublishInFlight::Persisted(Some(Ok(answer))));
    }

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
        let mut sources = Vec::with_capacity(list.len());
        for (idx, entry) in list.iter().enumerate() {
            match entry {
                Json::String(src) => {
                    items.push((src.clone(), default_expect));
                    sources.push(src.clone());
                }
                Json::Object(obj) => {
                    let src = obj.get("source").and_then(Json::as_str).ok_or_else(|| {
                        failure(format!("`sources[{idx}]` object requires string `source`"))
                    })?;
                    let item_expect = match obj.get("expect") {
                        Some(val) => parse_expect_value(Some(val))?,
                        None => default_expect,
                    };
                    items.push((src.to_owned(), item_expect));
                    sources.push(src.to_owned());
                }
                _ => {
                    return Err(failure(format!(
                        "`sources[{idx}]` must be a Kernel source string or `{{\"source\": ..., \"expect\"?: ...}}`"
                    )));
                }
            }
        }
        let preflight_planned = if persist {
            let parsed_ids: Option<Vec<(entelechy_kernel::KernelId, String)>> = sources
                .iter()
                .map(|src| extract_single_kernel_id(src).map(|id| (id, src.clone())))
                .collect();
            match parsed_ids {
                Some(pairs) => Some(stage_persist_documents(session, &pairs)?),
                None => None,
            }
        } else {
            None
        };
        let batch = session
            .publish_batch_later(&items)
            .map_err(|e| diagnostic_json(&e))?;
        if let Some(planned) = &preflight_planned {
            check_persist_documents(session, planned)?;
        }
        return Ok(PublishInFlight::Batch {
            batch,
            sources,
            persist,
        });
    }

    let source = request.text("source")?;
    let preflight_planned = if persist {
        match extract_single_kernel_id(&source) {
            Some(id) => Some(stage_persist_documents(session, &[(id, source.clone())])?),
            None => None,
        }
    } else {
        None
    };
    let publishing = session
        .publish_later(&source, default_expect)
        .map_err(|e| diagnostic_json(&e))?;
    if let Some(planned) = &preflight_planned {
        check_persist_documents(session, planned)?;
    }
    Ok(PublishInFlight::Single {
        publishing,
        source,
        persist,
    })
}

/// Polls an in-flight single or batch `publish`, returning `Some(answer)` once
/// all candidates have settled and swapped atomically (and optionally persisted
/// to their owning documents), or refused.
pub(crate) fn publish_poll(
    session: &mut Session,
    in_flight: &mut PublishInFlight,
) -> Option<Result<Json, Json>> {
    match in_flight {
        PublishInFlight::Persisted(slot) => slot.take(),
        PublishInFlight::Single {
            publishing,
            source,
            persist,
        } => session.publishing(publishing).map(|published| {
            let mut answer = published_json(session, published)?;
            if *persist {
                let id: entelechy_kernel::KernelId = answer["id"]
                    .as_str()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| failure("published Kernel id missing"))?;
                let planned = stage_persist_documents(session, &[(id.clone(), source.clone())])?;
                let events = write_and_sync_persisted(session, &planned)?;
                if let Some(live) = session.runtime().kernel(&id) {
                    answer["generation"] = json!(live.generation().0);
                }
                let (path, text) = &planned[0];
                mark_write_persistence(session, &mut answer);
                answer["path"] = json!(session.display_path(path));
                answer["version"] = json!(document_version(text));
                answer["events"] = json!(events_json(&events));
            }
            Ok(answer)
        }),
        PublishInFlight::Batch {
            batch,
            sources,
            persist,
        } => session.publishing_batch(batch).map(|published| {
            let mut answer = published_batch_json(session, published)?;
            if *persist {
                let pairs: Vec<(entelechy_kernel::KernelId, String)> = answer["published"]
                    .as_array()
                    .ok_or_else(|| failure("published batch entries missing"))?
                    .iter()
                    .zip(sources.iter())
                    .map(|(entry, src)| {
                        let id: entelechy_kernel::KernelId = entry["id"]
                            .as_str()
                            .and_then(|s| s.parse().ok())
                            .ok_or_else(|| failure("published Kernel id missing"))?;
                        Ok((id, src.clone()))
                    })
                    .collect::<Result<_, Json>>()?;
                let planned = stage_persist_documents(session, &pairs)?;
                let events = write_and_sync_persisted(session, &planned)?;
                if let Some(entries) = answer["published"].as_array_mut() {
                    for (entry, (id, _)) in entries.iter_mut().zip(&pairs) {
                        if let Some(live) = session.runtime().kernel(id) {
                            entry["generation"] = json!(live.generation().0);
                        }
                    }
                }
                mark_write_persistence(session, &mut answer);
                answer["documents"] = json!(
                    planned
                        .iter()
                        .map(|(path, text)| {
                            json!({
                                "path": session.display_path(path),
                                "version": document_version(text),
                            })
                        })
                        .collect::<Vec<_>>()
                );
                answer["events"] = json!(events_json(&events));
            }
            Ok(answer)
        }),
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
    // Only a param that sizes the graph (`times`) or an unlowered/pending scene
    // needs a synchronous re-lower; ordinary runtime uniform overrides take
    // effect immediately without scanning disk documents on every drag tick.
    let needs_sync = session.graph().is_none()
        || session.scene_waiting()
        || session
            .graph()
            .is_some_and(|g| g.times_params.iter().any(|p| p == &name));
    let events = if needs_sync {
        session.claim_scene();
        session.sync()
    } else {
        Vec::new()
    };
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
    let needs_sync = session.graph().is_none()
        || session.scene_waiting()
        || session.graph().is_some_and(|g| {
            values
                .keys()
                .any(|name| g.times_params.iter().any(|p| p == name))
        });
    let events = if needs_sync {
        session.claim_scene();
        session.sync()
    } else {
        Vec::new()
    };
    Ok(json!({ "values": applied, "events": events_json(&events) }))
}
