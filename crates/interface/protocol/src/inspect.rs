//! Read-only operations: the session, published Kernels, the scene and the
//! language's builtins. Each takes the session by shared reference.

use serde_json::{Value as Json, json};

use entelechy_session::Session;

use crate::request::Request;
use crate::wire::{failure, graph_json, manifest_json};

/// The session at a glance, and the versions it speaks.
pub(crate) fn status(session: &Session) -> Result<Json, Json> {
    let cache = entelechy_session::ir_cache::stats();
    let prepared = session.runtime().prepared_cache_stats();
    let mut out = json!({
        "versions": versions(),
        "backend": session.runtime().backend_name(),
        "scene": session.scene_display_uri(),
        "storage": session.storage_mode(),
        "watched": session.watched().iter().map(|p| session.display_path(p)).collect::<Vec<_>>(),
        "kernels": session.runtime().kernels().filter(|v| v.native().is_none()).count(),
        "natives": session.runtime().kernels().filter(|v| v.native().is_some()).count(),
        "nodes": session.graph().map_or(0, |graph| graph.nodes.len()),
        "loaded": session.graph().is_some(),
        "refused": session.why_no_scene(),
        "failing": session.failing(),
        "fusion": session.fusion(),
        "revision": session.position().0,
        "frame": session.position().1,
        "grants": session.runtime().grants().iter().map(|c| c.name()).collect::<Vec<_>>(),
        "memory": memory_json(session),
        "last_frame": last_frame_json(session),
        "ir_cache": {
            "entries": entelechy_session::ir_cache::memory_len(),
            "memory_hits": cache.memory_hits,
            "disk_hits": cache.disk_hits,
            "misses": cache.misses,
            "fn_check_hits": cache.fn_check_hits,
            "replay_hits": cache.replay_hits,
        },
        "prepared_cache": {
            "hits": prepared.hits,
            "misses": prepared.misses,
            "main_entries": prepared.main_entries,
            "ordered_entries": prepared.ordered_entries,
        },
    });
    let compile_notes = session.runtime().compile_notes();
    if !compile_notes.is_empty() {
        out["compile_notes"] = json!(
            compile_notes
                .iter()
                .map(|note| json!({
                    "kernel": note.kernel,
                    "path": note.path,
                    "loss": note.loss,
                    "pass": note.pass,
                    "reason": note.reason,
                    "elided_checks": note.elided_checks,
                    "const_match_tables": note.const_match_tables,
                }))
                .collect::<Vec<_>>()
        );
    }
    if let Some((head_branch, head_node, world_hash, branches, nodes)) = session.multiverse_head() {
        let mut universe = json!({
            "head_branch": head_branch,
            "head_node": head_node.to_string(),
            "world_hash": world_hash.to_string(),
            "world_hash_short": world_hash.short(),
            "branches": branches,
            "nodes": nodes,
        });
        if session.stage_tile_count() > 0 {
            universe["stage"] = crate::universe::stage_json(&session.stage_status());
        }
        out["universe"] = universe;
    }
    if let Some(trust) = session.capsule_trust() {
        let packages: Vec<Json> = trust.packages.iter().map(package_lineage_json).collect();
        out["capsule"] = json!({
            "suite": trust.suite.name(),
            "standard": trust.suite.standard(),
            "author_fingerprint": trust.author_fingerprint,
            "world_hash": trust.world_hash_hex(),
            "uri": format!("ent://{}", trust.world_hash_hex()),
            "parent_world_hash": trust.parent_world_hash_hex(),
            "title": trust.title,
            "capabilities": trust.capabilities,
            "max_budget": trust.max_budget,
            "ir_modules": trust.ir_hashes.len(),
            "proof_count": trust.proofs.len(),
            "packages": packages,
            "forkable": trust.forkable,
            "source_count": trust.source_count,
            "sandboxed": trust.sandboxed,
        });
    }
    let lineage: Vec<Json> = if let Some(trust) = session.capsule_trust() {
        trust.packages.iter().map(package_lineage_json).collect()
    } else {
        session
            .used_package_lineage()
            .iter()
            .map(package_lineage_json)
            .collect()
    };
    if !lineage.is_empty() {
        out["packages"] = Json::Array(lineage);
    }
    if let Some(parent) = session.forked_from() {
        out["forked_from"] = json!(format!(
            "ent://{}",
            entelechy_session::pq::encode_hex(&parent)
        ));
    }
    Ok(out)
}

fn package_lineage_json(pkg: &entelechy_session::capsule::PackageLineage) -> Json {
    json!({
        "name": pkg.name,
        "edition": pkg.edition,
        "pkg_hash": pkg.pkg_hash_hex(),
        "uri": pkg.uri(),
        "author_fingerprint": pkg.author_fingerprint(),
        "author_pubkey": pkg.author_pubkey.as_ref().map(|pk| pk.encode_text()),
    })
}

/// Pure read-only facts from the most recent evaluated frame (no side effects).
fn last_frame_json(session: &Session) -> Json {
    let Some(rep) = session.last_report() else {
        return Json::Null;
    };
    struct NodeRow {
        node: String,
        millis: f64,
        gpu_millis: Option<f64>,
        backend: Option<&'static str>,
        routed: Option<String>,
        uploaded: u64,
        downloaded: u64,
    }
    let device = session.device_times();
    let device_ms = device.as_ref().map(|d| d.busy.as_secs_f64() * 1000.0);
    let gpu_by_node: std::collections::HashMap<String, f64> = device
        .as_ref()
        .map(|d| {
            d.nodes
                .iter()
                .map(|(node, dur)| (node.to_string(), dur.as_secs_f64() * 1000.0))
                .collect()
        })
        .unwrap_or_default();
    let mut rows: Vec<NodeRow> = rep
        .timings
        .iter()
        .map(|(node, dur)| {
            let name = node.to_string();
            let placed = rep.placements.iter().find(|p| p.node == *node);
            let gpu_millis = gpu_by_node.get(&name).copied();
            NodeRow {
                node: name,
                millis: dur.as_secs_f64() * 1000.0,
                gpu_millis,
                backend: placed.map(|p| p.backend),
                routed: placed.and_then(|p| p.routed.as_deref().map(str::to_owned)),
                uploaded: placed.map_or(0, |p| p.uploaded),
                downloaded: placed.map_or(0, |p| p.downloaded),
            }
        })
        .collect();
    let nodes_ms: f64 = rows.iter().map(|r| r.millis).sum();
    let frame_ms = device_ms.unwrap_or(nodes_ms);
    rows.sort_by(|a, b| {
        b.gpu_millis
            .unwrap_or(b.millis)
            .total_cmp(&a.gpu_millis.unwrap_or(a.millis))
    });
    let uploaded_bytes: u64 = rep.placements.iter().map(|p| p.uploaded).sum();
    let downloaded_bytes: u64 = rep.placements.iter().map(|p| p.downloaded).sum();
    let denom = if frame_ms > 1e-6 { frame_ms } else { 0.0 };
    let pct = |ms: f64| {
        if denom > 0.0 {
            Some(((ms / denom) * 1000.0).round() / 10.0)
        } else {
            None
        }
    };
    let bottleneck = rows.first().map(|top| {
        let hot_ms = top.gpu_millis.unwrap_or(top.millis);
        let mut b = json!({
            "node": top.node,
            "millis": top.millis,
            "backend": top.backend,
            "routed": top.routed,
        });
        if let Some(gpu) = top.gpu_millis {
            b["gpu_millis"] = json!(gpu);
        }
        if let Some(share) = pct(hot_ms) {
            b["share_pct"] = json!(share);
        }
        b
    });
    let device_info = match &device {
        Some(d) => json!({
            "clocked": session.is_clocked(),
            "source": session.device_clock_source(),
            "frame": d.frame,
            "busy_ms": d.busy.as_secs_f64() * 1000.0,
            "between_ms": d.between.as_secs_f64() * 1000.0,
        }),
        None => json!({
            "clocked": session.is_clocked(),
            "source": session.device_clock_source(),
        }),
    };
    json!({
        "frame_ms": frame_ms,
        "nodes_ms": nodes_ms,
        "device_ms": device_ms,
        "device": device_info,
        "bottleneck": bottleneck,
        "uploaded_bytes": uploaded_bytes,
        "downloaded_bytes": downloaded_bytes,
        "fused_groups": rep.fused.len(),
        "refused": rep.refused.iter().map(|rf| json!({
            "node": rf.node.to_string(),
            "members": rf.members.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "reason": rf.reason,
        })).collect::<Vec<_>>(),
        "nodes": rows.into_iter().map(|r| {
            let hot_ms = r.gpu_millis.unwrap_or(r.millis);
            let mut item = json!({
                "node": r.node,
                "millis": r.millis,
                "backend": r.backend,
                "routed": r.routed,
                "uploaded": r.uploaded,
                "downloaded": r.downloaded,
            });
            if let Some(gpu) = r.gpu_millis {
                item["gpu_millis"] = json!(gpu);
            }
            if let Some(share) = pct(hot_ms) {
                item["share_pct"] = json!(share);
            }
            item
        }).collect::<Vec<_>>(),
    })
}

/// How many of the largest held Fields `status` names.
const MEMORY_TOP: usize = 20;

/// Where the session's memory is ([`Session::memory_map`]): the Host's
/// budget and use, its bytes in Host memory, on devices and kept beside
/// them, its spare buffers, the backends' own parts, and the largest
/// Fields held, each with what holds it.
fn memory_json(session: &Session) -> Json {
    let host = session.runtime().host();
    let map = session.memory_map();
    json!({
        "used": host.used_words() as u64 * 4,
        "budget": host.budget_words() as u64 * 4,
        "cold": session.cold_nodes().iter().map(|node| node.0.to_string()).collect::<Vec<_>>(),
        "fields": map.census.fields,
        "host": map.census.host,
        "device": map.census.device,
        "kept": map.census.kept,
        "spare": map.census.spare,
        "loose": { "host": map.loose.host, "device": map.loose.device },
        "backends": map.backends.iter().map(|(part, bytes)| json!({ "part": part, "bytes": bytes })).collect::<Vec<_>>(),
        "top": map.held.iter().take(MEMORY_TOP).map(|entry| json!({
            "owner": entry.owner, "kind": entry.kind, "host": entry.bytes.host, "device": entry.bytes.device,
        })).collect::<Vec<_>>(),
    })
}

/// A published version's manifest with its structs, from a Kernel's
/// module or a native operation's table.
fn version_json(version: &entelechy_kernel::KernelVersion) -> Json {
    let native = version.native().map(|op| op.structs());
    let structs = match (version.module(), &native) {
        (Some(module), _) => &module.structs[..],
        (None, Some(structs)) => &structs[..],
        (None, None) => &[][..],
    };
    let mut json = manifest_json(version.manifest(), version.generation(), structs);
    if let Some(hash) = version.semantic_hash() {
        json["semantic_hash"] = Json::String(hash.to_string());
    }
    with_docs(&mut json, version.source());
    json
}

/// Adds what the Kernel's source says of it and of its ports and params,
/// its `///` lines, as `doc`.
fn with_docs(json: &mut Json, source: &str) {
    let docs = entelechy_language::doc::kernel_docs(source);
    if let Some(doc) = docs.doc {
        json["doc"] = Json::String(doc);
    }
    for list in ["inputs", "params", "outputs"] {
        if let Some(entries) = json[list].as_array_mut() {
            for entry in entries {
                if let Some((_, doc)) = docs.ports.iter().find(|(name, _)| entry["name"] == *name) {
                    entry["doc"] = Json::String(doc.clone());
                }
            }
        }
    }
}

/// Every published Kernel and native operation, by its manifest.
pub(crate) fn kernels(session: &Session) -> Result<Json, Json> {
    Ok(json!({
        "kernels": session
            .runtime()
            .kernels()
            .map(|version| version_json(version))
            .collect::<Vec<_>>()
    }))
}

/// Searches reachable packages, Kernels, preset graphs, and exported functions without loading them.
pub(crate) fn catalog(session: &Session, request: &Request) -> Result<Json, Json> {
    let args = request.json();
    let mut filter = parse_catalog_query(args)?;
    let bare = is_bare_catalog_query(args);
    if bare {
        filter.limit = None;
    }
    Ok(catalog_result_json_with_mode(
        &session.catalog(&filter),
        bare,
    ))
}

/// Whether `args` requests an unfiltered overview (`catalog({})`).
pub fn is_bare_catalog_query(args: &Json) -> bool {
    [
        "query", "package", "kind", "mode", "input", "output", "requires", "limit",
    ]
    .iter()
    .all(|key| args.get(*key).is_none())
}

/// Parses a `catalog` request JSON object into a [`entelechy_session::catalog::CatalogQuery`].
pub fn parse_catalog_query(args: &Json) -> Result<entelechy_session::catalog::CatalogQuery, Json> {
    use entelechy_session::catalog::{CatalogKind, CatalogQuery};
    let kind = match args.get("kind").and_then(Json::as_str) {
        None => None,
        Some("kernel") => Some(CatalogKind::Kernel),
        Some("graph") => Some(CatalogKind::Graph),
        Some("fn") => Some(CatalogKind::Fn),
        Some(other) => {
            return Err(failure(format!(
                "`kind` is \"kernel\", \"graph\", or \"fn\", not `{other}`"
            )));
        }
    };
    let limit = match args.get("limit") {
        None => Some(50usize),
        Some(val) => {
            let n = val
                .as_i64()
                .ok_or_else(|| failure("`limit` must be an integer between 1 and 500"))?;
            if !(1..=500).contains(&n) {
                return Err(failure(format!(
                    "`limit` must be between 1 and 500, got {n}"
                )));
            }
            Some(n as usize)
        }
    };
    Ok(CatalogQuery {
        query: args.get("query").and_then(Json::as_str).map(str::to_owned),
        package: args
            .get("package")
            .and_then(Json::as_str)
            .map(str::to_owned),
        kind,
        mode: args.get("mode").and_then(Json::as_str).map(str::to_owned),
        input: args.get("input").and_then(Json::as_str).map(str::to_owned),
        output: args.get("output").and_then(Json::as_str).map(str::to_owned),
        requires: args
            .get("requires")
            .and_then(Json::as_str)
            .map(str::to_owned),
        limit,
    })
}

/// Formats a [`entelechy_session::catalog::CatalogResult`] in the protocol's JSON shape.
pub fn catalog_result_json(res: &entelechy_session::catalog::CatalogResult) -> Json {
    catalog_result_json_with_mode(res, false)
}

/// Formats a [`entelechy_session::catalog::CatalogResult`]; when `overview_only`
/// is true (unfiltered `catalog({})`), returns the package overview plus local
/// scene entries only so an initial discovery call stays compact.
pub fn catalog_result_json_with_mode(
    res: &entelechy_session::catalog::CatalogResult,
    overview_only: bool,
) -> Json {
    let entries_iter = res
        .entries
        .iter()
        .filter(|e| !overview_only || e.package.is_none());
    let packages: Vec<Json> = res
        .packages
        .iter()
        .map(|p| {
            let mut obj = serde_json::Map::new();
            obj.insert("name".into(), json!(p.name));
            obj.insert("use_path".into(), json!(p.use_path));
            if let Some(doc) = &p.doc {
                let shown_doc = if overview_only {
                    doc.lines().next().unwrap_or(doc).trim()
                } else {
                    doc.as_str()
                };
                if !shown_doc.is_empty() {
                    obj.insert("doc".into(), json!(shown_doc));
                }
            }
            obj.insert("kernels".into(), json!(p.kernels));
            obj.insert("graphs".into(), json!(p.graphs));
            obj.insert("functions".into(), json!(p.functions));
            if !overview_only {
                obj.insert("id".into(), json!(p.id));
                obj.insert("path".into(), json!(p.path.display().to_string()));
                if let Some(hash) = &p.pkg_hash {
                    obj.insert("pkg_hash".into(), json!(hash));
                }
                if let Some(fp) = &p.author_fingerprint {
                    obj.insert("author_fingerprint".into(), json!(fp));
                }
            }
            Json::Object(obj)
        })
        .collect();
    let entries: Vec<Json> = entries_iter
        .map(|e| {
            let mut obj = serde_json::Map::new();
            obj.insert("kind".into(), json!(e.kind.as_str()));
            obj.insert("id".into(), json!(e.id));
            if let Some(pkg) = &e.package {
                obj.insert("package".into(), json!(pkg));
            }
            obj.insert("use".into(), json!(e.use_stmt));
            if e.kind == entelechy_session::catalog::CatalogKind::Fn {
                let args = e
                    .inputs
                    .iter()
                    .map(|p| format!("{}: {}", p.name, p.ty))
                    .collect::<Vec<_>>()
                    .join(", ");
                let ret = match e.outputs.as_slice() {
                    [ret_port, ..] => ret_port.ty.as_str(),
                    [] => "Void",
                };
                obj.insert("sig".into(), json!(format!("fn {}({args}) -> {ret}", e.id)));
                if let Some(doc) = &e.doc {
                    let first = doc.lines().next().unwrap_or(doc).trim();
                    if !first.is_empty() {
                        obj.insert("doc".into(), json!(first));
                    }
                }
                return Json::Object(obj);
            }
            obj.insert("path".into(), json!(e.path.display().to_string()));
            if let Some(doc) = &e.doc {
                obj.insert("doc".into(), json!(doc));
            }
            if let Some(mode) = &e.mode {
                obj.insert("mode".into(), json!(mode));
            }
            if !e.requires.is_empty() {
                obj.insert("requires".into(), json!(e.requires));
            }
            let port_json = |p: &entelechy_session::catalog::PortEntry| {
                let mut m = serde_json::Map::new();
                m.insert("name".into(), json!(p.name));
                m.insert("type".into(), json!(p.ty));
                if let Some(doc) = &p.doc {
                    m.insert("doc".into(), json!(doc));
                }
                Json::Object(m)
            };
            if !e.inputs.is_empty() {
                obj.insert(
                    "inputs".into(),
                    Json::Array(e.inputs.iter().map(port_json).collect()),
                );
            }
            if !e.params.is_empty() {
                obj.insert(
                    "params".into(),
                    Json::Array(
                        e.params
                            .iter()
                            .map(|p| {
                                let mut m = serde_json::Map::new();
                                m.insert("name".into(), json!(p.name));
                                m.insert("type".into(), json!(p.ty));
                                m.insert("default".into(), json!(p.default));
                                if let Some(doc) = &p.doc {
                                    m.insert("doc".into(), json!(doc));
                                }
                                Json::Object(m)
                            })
                            .collect(),
                    ),
                );
            }
            if !e.outputs.is_empty() {
                obj.insert(
                    "outputs".into(),
                    Json::Array(e.outputs.iter().map(port_json).collect()),
                );
            }
            Json::Object(obj)
        })
        .collect();
    let mut out = serde_json::Map::new();
    out.insert("packages".into(), Json::Array(packages));
    out.insert("total".into(), json!(res.total));
    out.insert("entries".into(), Json::Array(entries));
    if overview_only {
        out.insert(
            "hint".into(),
            json!(
                "Showing package overview and local entries. Pass `package` (e.g. `package: \"random\"` or `package: \"ui\"`), `query`, `kind` (\"kernel\" | \"graph\" | \"fn\"), `input`, `output`, or `limit` to inspect package entries."
            ),
        );
    }
    Json::Object(out)
}

/// One Kernel's manifest and the source `publish` takes.
pub(crate) fn kernel(session: &Session, request: &Request) -> Result<Json, Json> {
    let id = request.kernel()?;
    // A generation the registry released comes from the session's
    // record of the change that published it.
    if let Some(generation) = request.get("generation").and_then(Json::as_u64) {
        let source = session
            .source_at(&id, entelechy_kernel::Generation(generation))
            .ok_or_else(|| {
                failure(format!(
                    "{id} generation {generation} is not one the session remembers"
                ))
            })?;
        return Ok(json!({ "id": id.to_string(), "generation": generation, "source": source }));
    }
    let version = session
        .runtime()
        .kernel(&id)
        .ok_or_else(|| failure(format!("{id} is not published")))?;
    let mut json = version_json(&version);
    json["source"] = Json::String(version.source().to_owned());
    // What it calls or builds that its document declares beside it.
    if let Some((document, shared)) = session.shared_with(&id)
        && !shared.is_empty()
    {
        json["document"] = json!(document.display().to_string());
        json["shared"] = json!(shared);
    }
    Ok(json)
}

/// The changes that made revisions after `since` and the attempts refused
/// since, each with its origin, as far back as the session remembers.
pub(crate) fn history(session: &Session, request: &Request) -> Result<Json, Json> {
    let since = request.get("since").and_then(Json::as_u64).unwrap_or(0);
    let (revision, frame) = session.position();
    let origin = |origin: &entelechy_session::Origin| match origin {
        entelechy_session::Origin::Document(path) => {
            json!({ "document": path.display().to_string() })
        }
        entelechy_session::Origin::Protocol(channel) => json!({ "protocol": channel }),
        entelechy_session::Origin::Local => json!("local"),
        entelechy_session::Origin::Output(output) => json!({ "output": output }),
    };
    let generation = |g: &Option<entelechy_kernel::Generation>| g.map(|g| g.0);
    let versions = |documents: &[(std::path::PathBuf, u64)]| {
        documents
            .iter()
            .map(|(path, version)| json!({ "path": path.display().to_string(), "version": format!("{version:016x}") }))
            .collect::<Vec<_>>()
    };
    let changes: Vec<Json> = session
        .changes_since(since)
        .iter()
        .map(|record| {
            let mut json = match &record.change {
                entelechy_session::Change::Published {
                    id,
                    from,
                    to,
                    source,
                } => json!({
                    "kind": "published", "kernel": id.to_string(), "from": generation(from),
                    "to": to.0, "source": format!("{source:016x}"),
                }),
                entelechy_session::Change::Retired { id, from } => {
                    json!({ "kind": "retired", "kernel": id.to_string(), "from": generation(from) })
                }
                entelechy_session::Change::Scene { document, documents } => json!({
                    "kind": "scene",
                    "version": format!("{document:016x}"),
                    "documents": versions(documents),
                }),
                entelechy_session::Change::Documents { written } => json!({
                    "kind": "documents",
                    "documents": versions(written),
                }),
                entelechy_session::Change::Param { name } => json!({ "kind": "param", "name": name }),
                entelechy_session::Change::Written { node, port } => {
                    json!({ "kind": "written", "node": node, "port": port })
                }
                entelechy_session::Change::Reset => json!({ "kind": "reset" }),
                entelechy_session::Change::ResetPort { node, port } => {
                    json!({ "kind": "reset", "node": node, "port": port })
                }
                entelechy_session::Change::Restored { revision, laws } => {
                    json!({ "kind": "restored", "snapshot_revision": revision, "laws": if *laws { "snapshot" } else { "current" } })
                }
            };
            json["revision"] = json!(record.revision);
            json["after_frames"] = json!(record.after_frames);
            json["wall"] = json!(record.wall);
            json["origin"] = origin(&record.origin);
            json
        })
        .collect();
    let attempts: Vec<Json> = session
        .attempts_since(since)
        .iter()
        .map(|attempt| {
            json!({
                "revision": attempt.revision, "frame": attempt.frame, "wall": attempt.wall,
                "origin": origin(&attempt.origin), "subject": attempt.subject, "why": attempt.why,
                "source": attempt.source.map(|s| format!("{s:016x}")),
            })
        })
        .collect();
    Ok(json!({ "revision": revision, "frame": frame, "changes": changes, "attempts": attempts }))
}

/// The Graph the scene lowered to.
pub(crate) fn graph(session: &Session) -> Result<Json, Json> {
    let graph = session
        .graph()
        .ok_or_else(|| failure("no scene is loaded"))?;
    Ok(graph_json(
        graph,
        session.params(),
        &session.placements(),
        session.fonts(),
        session.file_nodes(),
        session.field_nodes(),
        session.devices(),
    ))
}

/// The scene document on disk, or with `version`, a version the session
/// remembers from a change that loaded it; with `path`, the document of
/// the scene there (from the scene's directory), as a compose names it;
/// with `list` or `all`, every project document under the scene directory.
pub(crate) fn document(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let list = request.get("list").and_then(Json::as_bool) == Some(true);
    let all = request.get("all").and_then(Json::as_bool) == Some(true);
    if list || all {
        if request.get("path").is_some() || request.get("version").is_some() {
            return Err(failure(
                "`list` and `all` cannot be combined with `path` or `version`",
            ));
        }
        let include_published =
            all && request.get("include_published").and_then(Json::as_bool) == Some(true);
        let snap = session
            .project_documents(include_published)
            .map_err(failure)?;
        let docs: Vec<Json> = snap
            .documents
            .iter()
            .map(|doc| {
                let version = crate::create::document_version(&doc.text);
                if all {
                    json!({
                        "path": doc.relative,
                        "text": doc.text,
                        "version": version,
                    })
                } else {
                    json!({
                        "path": doc.relative,
                        "bytes": doc.text.len(),
                        "version": version,
                    })
                }
            })
            .collect();
        let editable_inputs: Vec<Json> = snap
            .editable_inputs
            .iter()
            .map(|doc| {
                let version = crate::create::document_version(&doc.text);
                if all {
                    json!({
                        "path": doc.relative,
                        "text": doc.text,
                        "version": version,
                    })
                } else {
                    json!({
                        "path": doc.relative,
                        "bytes": doc.text.len(),
                        "version": version,
                    })
                }
            })
            .collect();
        let in_memory: Vec<Json> = snap
            .in_memory_kernels
            .iter()
            .map(|k| {
                let mut item = json!({
                    "id": k.id,
                    "generation": k.generation,
                    "owner": k.owner,
                });
                if all {
                    item["source"] = json!(k.source);
                }
                item
            })
            .collect();
        let field_inputs: Vec<Json> = snap
            .field_inputs
            .iter()
            .map(|f| {
                let mut item = json!({
                    "name": f.name,
                    "path": f.relative,
                    "loaded": false,
                });
                if let Some(handle) = session.external(&f.name)
                    && let (Ok(schema), Ok(domain)) = (
                        session.runtime().host().schema(handle).cloned(),
                        session.runtime().host().domain(handle),
                    )
                {
                    let bytes = session
                        .runtime()
                        .host()
                        .field_bytes(handle)
                        .map(|b| b.host.max(b.device))
                        .unwrap_or(0);
                    item["loaded"] = json!(true);
                    item["shape"] = json!(domain.shape().to_string());
                    item["extent"] = json!([domain.width(), domain.height(), domain.depth()]);
                    item["count"] = json!(domain.count());
                    item["schema"] = json!(schema.to_string());
                    item["layout"] = json!(schema.describe());
                    item["bytes"] = json!(bytes);
                    // Attach compact channel stats for host-resident or small/medium fields
                    // without stalling on huge GPU-only textures.
                    let cheap_summary = all
                        && (session.runtime().host().data(handle).is_ok()
                            || domain.count() <= 65_536);
                    if cheap_summary && let Ok(stats) = crate::fields::field_stats(session, handle)
                    {
                        item["nonfinite"] = json!(stats.nonfinite);
                        item["summary"] = json!(stats.summary);
                    }
                }
                item
            })
            .collect();
        let mut out = json!({
            "root": snap.root.display().to_string(),
            "root_relative": snap.root_relative,
            "memory_backed": snap.memory_backed,
            "documents": docs,
            "editable_inputs": editable_inputs,
            "field_inputs": field_inputs,
            "assets": snap.assets,
            "in_memory_kernels": in_memory,
        });
        if all {
            out["folded_kernels"] = json!(snap.folded_kernels);
        }
        return Ok(out);
    }
    if let Some(path) = request.get("path") {
        let path = path
            .as_str()
            .ok_or_else(|| failure("`path` is a document's path, from the scene's directory"))?;
        if let Some(version) = request.get("version").and_then(Json::as_str) {
            let digest = u64::from_str_radix(version, 16)
                .map_err(|_| failure(format!("version {version} is not one `document` answers")))?;
            let text = session
                .document_at(std::path::Path::new(path), digest)
                .map_err(failure)?;
            let (landed, _) = session
                .composed_document(std::path::Path::new(path))
                .map_err(failure)?;
            return Ok(
                json!({ "path": landed.display().to_string(), "text": text, "version": version }),
            );
        }
        let (landed, text) = session
            .composed_document(std::path::Path::new(path))
            .map_err(failure)?;
        let text = text.ok_or_else(|| {
            failure(format!(
                "`{}` is not written yet: a compose may make it",
                landed.display()
            ))
        })?;
        let version = crate::create::document_version(&text);
        return Ok(
            json!({ "path": landed.display().to_string(), "text": text, "version": version }),
        );
    }
    if let Some(version) = request.get("version").and_then(Json::as_str) {
        let text = u64::from_str_radix(version, 16)
            .ok()
            .and_then(|digest| session.scene_at(digest))
            .ok_or_else(|| {
                failure(format!(
                    "version {version} is not one the session remembers"
                ))
            })?;
        return Ok(
            json!({ "path": session.root().display().to_string(), "text": text, "version": version }),
        );
    }
    let text = session
        .scene_text()
        .map_err(|e| failure(format!("{}: {e}", session.root().display())))?;
    let version = crate::create::document_version(&text);
    Ok(json!({ "path": session.root().display().to_string(), "text": text, "version": version }))
}

/// The versions an answer about Entelechy holds for.
pub fn versions() -> Json {
    json!({
        "entelechy": env!("CARGO_PKG_VERSION"),
        "api": entelechy_kernel::ABI_VERSION,
        "language": entelechy_language::LANGUAGE_VERSION,
        "ir": entelechy_ir::IR_VERSION,
        "package": entelechy_session::PACKAGE_VERSION,
    })
}

/// The whole reference, or the items named; see [`crate::help`].
pub(crate) fn help(request: &Request) -> Result<Json, Json> {
    match request.get("name").and_then(Json::as_str) {
        Some(name) => crate::help::named(name),
        None => Ok(json!({
            "reference": crate::help::reference(),
            "versions": versions(),
        })),
    }
}

/// Cryptographically verifies a `.entc` World Capsule, `.entpkg` Capability
/// Package archive, or `.entattest` Execution Attestation (local path,
/// `ent://<hash>`, `entpkg://<hash>`, or `http(s)://...`), optionally caching
/// a verified capsule or package into the local CAS and mounted shelf.
///
/// Enforces the active [`Session`]'s read/write authority: local paths must
/// satisfy [`Session::allowed_read`], and restricted sessions (`serve`,
/// `--serve`, MCP, capsules) refuse remote `http(s)://` fetches and ungranted
/// `cache: true` disk writes.
pub(crate) fn verify(session: &Session, request: &Request) -> Result<Json, Json> {
    use entelechy_session::capsule::transport::{PackageUri, WorldUri};

    let args = request.json();
    let target = args
        .get("target")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| failure("`verify` needs a non-empty string `target`"))?;
    let store_in_cache = args.get("cache").and_then(Json::as_bool).unwrap_or(false);

    if PackageUri::is_package_target(target) {
        match PackageUri::parse(target).map_err(failure)? {
            PackageUri::Local(path) => {
                session.allowed_read(&path).map_err(failure)?;
            }
            PackageUri::Http(_) if session.reads_restricted() => {
                return Err(failure(
                    "`verify` may not fetch remote HTTP(S) URLs on a restricted session",
                ));
            }
            PackageUri::EntPkg { .. } | PackageUri::Http(_) => {}
        }
    } else {
        match WorldUri::parse(target).map_err(failure)? {
            WorldUri::Local(path) => {
                session.allowed_read(&path).map_err(failure)?;
            }
            WorldUri::Http(_) if session.reads_restricted() => {
                return Err(failure(
                    "`verify` may not fetch remote HTTP(S) URLs on a restricted session",
                ));
            }
            WorldUri::Ent { .. } | WorldUri::Http(_) => {}
        }
    }
    if store_in_cache && session.reads_restricted() {
        let probe = entelechy_session::capsule::transport::cache_dir().join("verify.probe");
        session.allowed_write(&probe).map_err(|_| {
            failure(
                "`verify` with `cache: true` is refused without `--allow file.write` for the cache directory",
            )
        })?;
    }
    verify_target(args)
}

/// Standalone verification handler shared by the Creation Protocol's `verify`
/// op and idle `entelechy mcp` calls.
pub fn verify_target(args: &Json) -> Result<Json, Json> {
    use entelechy_session::capsule::attest::ExecutionAttestation;
    use entelechy_session::capsule::transport::{
        FetchOutcome, PackageUri, WorldUri, cache_put, fetch_capsule, fetch_package, pkg_cache_put,
    };
    use entelechy_session::capsule::{
        Capsule, PackageArchive, SandboxPolicy, enforce_limits, is_capsule_bytes,
        is_package_archive_bytes,
    };
    use entelechy_session::pq::encode_hex;

    let target = args
        .get("target")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| failure("`verify` needs a non-empty string `target`"))?;
    let store_in_cache = args.get("cache").and_then(Json::as_bool).unwrap_or(false);

    let bytes = if PackageUri::is_package_target(target) {
        let uri = PackageUri::parse(target).map_err(failure)?;
        match fetch_package(&uri).map_err(failure)? {
            FetchOutcome::Ready(bytes) => bytes,
            FetchOutcome::PaymentRequired(challenge) => return Err(failure(challenge.summary())),
        }
    } else {
        let uri = WorldUri::parse(target).map_err(failure)?;
        match fetch_capsule(&uri).map_err(failure)? {
            FetchOutcome::Ready(bytes) => bytes,
            FetchOutcome::PaymentRequired(challenge) => return Err(failure(challenge.summary())),
        }
    };

    if is_package_archive_bytes(&bytes) {
        let verified = PackageArchive::verify(&bytes).map_err(failure)?;
        let (cached_hash, cached_shelf) = if store_in_cache {
            let (h, s) = pkg_cache_put(&verified, &bytes).map_err(failure)?;
            (Some(h), s)
        } else {
            (None, None)
        };
        let t = &verified.trust;
        let mut out = json!({
            "kind": "package",
            "verified": true,
            "format_version": t.format_version,
            "name": t.name,
            "edition": t.edition,
            "language": t.language,
            "ir": t.ir,
            "pkg_hash": t.pkg_hash_hex(),
            "uri": t.uri(),
            "capabilities": t.capabilities,
            "file_count": t.file_count,
            "compressed": t.compressed,
            "signed": t.is_signed(),
            "suite": t.suite.map(|s| s.name()),
            "standard": t.suite.map(|s| s.standard()),
            "author_fingerprint": t.author_fingerprint,
            "author_pubkey": t.author_pubkey.as_ref().map(|pk| pk.encode_text()),
            "size_bytes": bytes.len(),
        });
        if let Some(p) = &cached_hash {
            out["cached_path"] = json!(p.display().to_string());
        }
        if let Some(s) = &cached_shelf {
            out["cached_shelf"] = json!(s.display().to_string());
        }
        return Ok(out);
    }

    if is_capsule_bytes(&bytes) {
        let mut verified = Capsule::verify(&bytes).map_err(failure)?;
        let cached_at = if store_in_cache {
            Some(cache_put(&verified, &bytes).map_err(failure)?)
        } else {
            None
        };
        let policy = SandboxPolicy::zero_trust();
        let (zero_trust_ok, zero_trust_note) =
            match enforce_limits(&policy, &mut verified, entelechy_session::Limits::default()) {
                Ok(_) => (true, "passed".to_owned()),
                Err(why) => (false, why),
            };
        let t = &verified.trust;
        let ir_map: serde_json::Map<String, Json> = t
            .ir_hashes
            .iter()
            .map(|(k, v)| (k.clone(), Json::String(v.to_hex())))
            .collect();
        let proofs: Vec<Json> = t
            .proofs
            .iter()
            .map(|p| {
                json!({
                    "kernel_id": p.kernel_id,
                    "kind": p.kind,
                    "summary": p.summary,
                    "digest": encode_hex(&p.digest),
                })
            })
            .collect();
        let packages: Vec<Json> = t.packages.iter().map(package_lineage_json).collect();
        let mut out = json!({
            "kind": "capsule",
            "verified": true,
            "suite": t.suite.name(),
            "standard": t.suite.standard(),
            "author_fingerprint": t.author_fingerprint,
            "author_pubkey": t.author_pubkey.encode_text(),
            "title": t.title,
            "world_hash": t.world_hash_hex(),
            "uri": format!("ent://{}", t.world_hash_hex()),
            "parent_world_hash": t.parent_world_hash_hex(),
            "ir_modules": t.ir_hashes.len(),
            "ir_hashes": ir_map,
            "capabilities": t.capabilities,
            "max_budget": t.max_budget,
            "proof_count": t.proofs.len(),
            "proofs": proofs,
            "packages": packages,
            "forkable": t.forkable,
            "source_count": t.source_count,
            "zero_trust_ok": zero_trust_ok,
            "zero_trust_note": zero_trust_note,
            "size_bytes": bytes.len(),
        });
        if let Some(c) = &cached_at {
            out["cached_path"] = json!(c.display().to_string());
        }
        return Ok(out);
    }

    if store_in_cache {
        return Err(failure(
            "`cache: true` applies to `.entc` capsules and `.entpkg` packages, not `.entattest` files",
        ));
    }

    let text = std::str::from_utf8(&bytes).map_err(|_| {
        failure("target is not an Entelechy `.entc` capsule, `.entpkg` package, or `.entattest` attestation")
    })?;
    if !ExecutionAttestation::is_attestation_text(text) {
        return Err(failure(
            "target is not an Entelechy `.entc` capsule, `.entpkg` package, or `.entattest` attestation",
        ));
    }
    let attest = ExecutionAttestation::decode_text(text).map_err(failure)?;
    attest.verify_signature().map_err(failure)?;
    Ok(json!({
        "kind": "attestation",
        "verified": true,
        "suite": attest.suite.name(),
        "standard": attest.suite.standard(),
        "author_fingerprint": attest.author_pubkey.fingerprint(),
        "world_hash": encode_hex(&attest.world_hash),
        "replay_hash": encode_hex(&attest.replay_hash),
        "frames": attest.frames,
        "attested_backend": attest.backend,
        "end_state_hash": encode_hex(&attest.end_state_hash),
        "ir_modules": attest.ir_hashes.len(),
    }))
}
