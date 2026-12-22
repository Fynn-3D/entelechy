//! Content-addressed Multiverse Runtime protocol operation (`op: "universe"`).
//!
//! Exposes zero-copy Copy-on-Write universe branching, stepping, diffing,
//! atomic merging, and garbage-collecting drop over the Creation Protocol
//! (JSON lines, WebSocket, Player `--serve`, and MCP).

use std::collections::BTreeMap;
use std::path::PathBuf;

use entelechy_kernel::Value;
use entelechy_session::{
    MultiverseSharing, MultiverseStatus, MultiverseTree, Session, StageBackground, StageConfig,
    StageStatus, UniverseDiff, UniverseDropResult, UniverseSaveResult, UniverseSleepResult,
    UniverseSpawnRequest, UniverseStepResult, UniverseSummary,
};
use serde_json::{Map, Value as Json, json};

use crate::request::Request;
use crate::wire::{failure, value_from_json, value_json};

/// Dispatches `op: "universe"` by `action` (default `"status"`).
pub(crate) fn universe(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let action = request
        .get("action")
        .and_then(Json::as_str)
        .unwrap_or("status");
    match action {
        "status" => {
            let status = session.universe_status().map_err(failure)?;
            let stage = session.stage_status();
            Ok(status_json(&status, &stage))
        }
        "tree" => {
            let tree = session.universe_tree().map_err(failure)?;
            Ok(tree_json(&tree))
        }
        "commit" => {
            let label = request
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let summary = session.universe_commit(label).map_err(failure)?;
            Ok(json!({
                "action": "commit",
                "universe": summary_json(&summary),
            }))
        }
        "fork" => {
            let name = request
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| failure("`fork` requires `name` (new branch name)"))?;
            let from = request.get("from").and_then(Json::as_str);
            let label = request
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let params = parse_params_map(session, request)?;
            let checkout = request
                .get("checkout")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let isolate = request
                .get("isolate")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let stage = request
                .get("stage")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let summary = session
                .universe_fork_ext(name, from, label, params.as_ref(), checkout, isolate, stage)
                .map_err(failure)?;
            let mut out = json!({
                "action": "fork",
                "branch": name,
                "checked_out": checkout,
                "isolated": summary.isolated,
                "staged": stage,
                "universe": summary_json(&summary),
            });
            if stage {
                out["stage"] = stage_json(&session.stage_status());
            }
            Ok(out)
        }
        "spawn" => {
            let name = request
                .get("name")
                .and_then(Json::as_str)
                .ok_or_else(|| failure("`spawn` requires `name` (new branch name)"))?
                .to_owned();
            let scene = request
                .get("scene")
                .and_then(Json::as_str)
                .map(PathBuf::from);
            let dir = request.get("dir").and_then(Json::as_str).map(PathBuf::from);
            let text = request
                .get("text")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let mut documents = Vec::new();
            if let Some(list) = request.get("documents").and_then(Json::as_array) {
                for item in list {
                    let path = item
                        .get("path")
                        .and_then(Json::as_str)
                        .ok_or_else(|| failure("each `documents` entry requires `path`"))?;
                    let body = item
                        .get("text")
                        .and_then(Json::as_str)
                        .ok_or_else(|| failure("each `documents` entry requires `text`"))?;
                    documents.push((PathBuf::from(path), body.to_owned()));
                }
            }
            let overlay = request
                .get("overlay")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let checkout = request
                .get("checkout")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let stage = request
                .get("stage")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let label = request
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let summary = session
                .universe_spawn(UniverseSpawnRequest {
                    name: name.clone(),
                    scene,
                    dir,
                    text,
                    documents,
                    overlay,
                    checkout,
                    stage,
                    label,
                })
                .map_err(failure)?;
            let mut out = json!({
                "action": "spawn",
                "branch": name,
                "checked_out": checkout,
                "staged": stage,
                "universe": summary_json(&summary),
            });
            if stage {
                out["stage"] = stage_json(&session.stage_status());
            }
            Ok(out)
        }
        "checkout" => {
            let target = request
                .get("target")
                .and_then(Json::as_str)
                .or_else(|| request.get("name").and_then(Json::as_str))
                .ok_or_else(|| failure("`checkout` requires `target` (branch name or `uN`)"))?;
            let discard = request
                .get("discard")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let summary = session
                .universe_checkout(target, discard)
                .map_err(failure)?;
            Ok(json!({
                "action": "checkout",
                "target": target,
                "discarded": discard,
                "universe": summary_json(&summary),
            }))
        }
        "step" => {
            let steps = match request.get("steps") {
                None => 1u64,
                Some(v) => {
                    let n = v
                        .as_i64()
                        .ok_or_else(|| failure("`steps` must be an integer between 1 and 1000"))?;
                    if !(1..=1000).contains(&n) {
                        return Err(failure(format!(
                            "`steps` must be between 1 and 1000, got {n}"
                        )));
                    }
                    n as u64
                }
            };
            let dt = request.get("dt").and_then(Json::as_f64);
            let time = request.get("time").and_then(Json::as_f64);
            let label = request
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let checkout = request
                .get("checkout")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            if let Some(branch_list) = request.get("branches").and_then(Json::as_array) {
                if branch_list.is_empty() {
                    return Err(failure("`branches` in `step` cannot be empty"));
                }
                let mut results = Vec::with_capacity(branch_list.len());
                for item in branch_list {
                    let branch = item
                        .as_str()
                        .ok_or_else(|| failure("each entry in `branches` must be a branch name"))?;
                    let params = parse_params_map_for(session, Some(branch), request)?;
                    let res = session
                        .universe_step(
                            Some(branch),
                            steps,
                            dt,
                            time,
                            params.as_ref(),
                            label.clone(),
                            false,
                        )
                        .map_err(failure)?;
                    results.push(step_json(&res));
                }
                let status = session.universe_status().map_err(failure)?;
                return Ok(json!({
                    "action": "step",
                    "batch": true,
                    "steps": steps,
                    "results": results,
                    "sharing": sharing_json(&status.sharing),
                }));
            }
            let target = request.get("target").and_then(Json::as_str);
            let params = parse_params_map_for(session, target, request)?;
            let result = session
                .universe_step(target, steps, dt, time, params.as_ref(), label, checkout)
                .map_err(failure)?;
            Ok(step_json(&result))
        }
        "stage" => {
            let has_mutation = [
                "branches",
                "add",
                "remove",
                "focus",
                "enabled",
                "background",
                "page",
                "page_size",
                "all",
                "prefix",
                "clear",
            ]
            .iter()
            .any(|k| request.get(k).is_some());
            if !has_mutation {
                let mut out = stage_json(&session.stage_status());
                out["action"] = json!("stage");
                return Ok(out);
            }
            let branches = match request.get("branches").and_then(Json::as_array) {
                Some(list) => {
                    let mut names = Vec::with_capacity(list.len());
                    for item in list {
                        let name = item
                            .as_str()
                            .ok_or_else(|| failure("`branches` entries must be branch names"))?;
                        names.push(name.to_owned());
                    }
                    Some(names)
                }
                None => None,
            };
            let background = match request.get("background").and_then(Json::as_str) {
                Some("live") => Some(StageBackground::Live),
                Some("frozen") => Some(StageBackground::Frozen),
                Some(other) => {
                    return Err(failure(format!(
                        "`background` must be `live` or `frozen`, not `{other}`"
                    )));
                }
                None => None,
            };
            let page = match request.get("page") {
                None => None,
                Some(v) => {
                    let n = v
                        .as_i64()
                        .ok_or_else(|| failure("`page` must be a non-negative integer"))?;
                    if n < 0 {
                        return Err(failure(format!("`page` must be >= 0, got {n}")));
                    }
                    Some(n as usize)
                }
            };
            let page_size = match request.get("page_size") {
                None => None,
                Some(v) => {
                    let n = v
                        .as_i64()
                        .ok_or_else(|| failure("`page_size` must be an integer between 0 and 9"))?;
                    if !(0..=9).contains(&n) {
                        return Err(failure(format!(
                            "`page_size` must be between 0 and 9, got {n}"
                        )));
                    }
                    Some(n as usize)
                }
            };
            let cfg = StageConfig {
                branches,
                add: request.get("add").and_then(Json::as_str).map(str::to_owned),
                remove: request
                    .get("remove")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                focus: request
                    .get("focus")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                enabled: request.get("enabled").and_then(Json::as_bool),
                background,
                page,
                page_size,
                all: request.get("all").and_then(Json::as_bool).unwrap_or(false),
                prefix: request
                    .get("prefix")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                clear: request
                    .get("clear")
                    .and_then(Json::as_bool)
                    .unwrap_or(false),
            };
            let stage = session.universe_stage(cfg).map_err(failure)?;
            let mut out = stage_json(&stage);
            out["action"] = json!("stage");
            Ok(out)
        }
        "sleep" => {
            let target = request
                .get("target")
                .and_then(Json::as_str)
                .or_else(|| request.get("name").and_then(Json::as_str));
            let slept = session.universe_sleep(target).map_err(failure)?;
            Ok(sleep_json(&slept))
        }
        "save" => {
            let target = request
                .get("target")
                .and_then(Json::as_str)
                .or_else(|| request.get("name").and_then(Json::as_str));
            let dir = request.get("dir").and_then(Json::as_str).map(PathBuf::from);
            let saved = session
                .universe_save(target, dir.as_deref())
                .map_err(failure)?;
            Ok(save_json(&saved))
        }
        "diff" => {
            let from = request.get("from").and_then(Json::as_str);
            let to = request
                .get("to")
                .and_then(Json::as_str)
                .or_else(|| request.get("target").and_then(Json::as_str));
            let diff = session.universe_diff(from, to).map_err(failure)?;
            Ok(diff_json(&diff))
        }
        "merge" => {
            let from = request
                .get("from")
                .and_then(Json::as_str)
                .or_else(|| request.get("target").and_then(Json::as_str))
                .ok_or_else(|| failure("`merge` requires `from` (source branch or `uN`)"))?;
            let into = request.get("into").and_then(Json::as_str);
            let label = request
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let checkout = request
                .get("checkout")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let summary = session
                .universe_merge(from, into, label, checkout)
                .map_err(failure)?;
            Ok(json!({
                "action": "merge",
                "from": from,
                "universe": summary_json(&summary),
            }))
        }
        "adopt" => {
            let from = request
                .get("from")
                .and_then(Json::as_str)
                .or_else(|| request.get("target").and_then(Json::as_str))
                .ok_or_else(|| failure("`adopt` requires `from` (source branch name)"))?;
            let path = request.get("path").and_then(Json::as_str);
            let adopted = session.universe_adopt(from, path).map_err(failure)?;
            Ok(json!({
                "action": "adopt",
                "from": adopted.from_branch,
                "into": adopted.into_branch,
                "copied": adopted.copied,
            }))
        }
        "drop" => {
            let target = request
                .get("target")
                .and_then(Json::as_str)
                .or_else(|| request.get("name").and_then(Json::as_str))
                .ok_or_else(|| failure("`drop` requires `target` (branch name to remove)"))?;
            let dropped = session.universe_drop(target).map_err(failure)?;
            Ok(drop_json(&dropped))
        }
        other => Err(failure(format!(
            "unknown universe action `{other}`; expected one of status, tree, commit, fork, spawn, checkout, step, diff, merge, adopt, drop, stage, save, sleep"
        ))),
    }
}

fn parse_params_map_for(
    session: &mut Session,
    target: Option<&str>,
    request: &Request,
) -> Result<Option<BTreeMap<String, Value>>, Json> {
    if request.get("params").is_none() {
        return Ok(None);
    }
    if let Some(branch) = target {
        return session
            .with_universe(branch, false, |s| parse_params_map(s, request))
            .map_err(failure)?;
    }
    parse_params_map(session, request)
}

fn parse_params_map(
    session: &Session,
    request: &Request,
) -> Result<Option<BTreeMap<String, Value>>, Json> {
    let Some(obj) = request.get("params").and_then(Json::as_object) else {
        return Ok(None);
    };
    let mut parsed = BTreeMap::new();
    let graph = session.graph();
    for (name, raw) in obj {
        let given = value_from_json(raw).map_err(|mut refused| {
            if let Some(msg) = refused["message"].as_str() {
                refused["message"] = json!(format!("param `{name}`: {msg}"));
            }
            refused
        })?;
        let coerced =
            if let Some(declared) = graph.and_then(|g| g.params.iter().find(|p| &p.name == name)) {
                given.shaped_like(&declared.default).ok_or_else(|| {
                    failure(format!(
                        "param `{name}` is of type {}; {raw} is not one",
                        declared.ty
                    ))
                })?
            } else {
                given
            };
        parsed.insert(name.clone(), coerced);
    }
    Ok(Some(parsed))
}

fn sharing_json(s: &MultiverseSharing) -> Json {
    json!({
        "unique_handles": s.unique_handles,
        "total_handle_refs": s.total_handle_refs,
        "shared_handles": s.shared_handles,
        "logical_bytes": s.logical_bytes,
        "physical_bytes": s.physical_bytes,
        "saved_bytes": s.saved_bytes,
        "sharing_ratio": s.sharing_ratio,
    })
}

fn summary_json(u: &UniverseSummary) -> Json {
    json!({
        "id": u.id.to_string(),
        "parent": u.parent.map(|p| p.to_string()),
        "merged_from": u.merged_from.map(|m| m.to_string()),
        "label": u.label,
        "world_hash": u.world_hash.to_string(),
        "world_hash_short": u.world_hash.short(),
        "frame": u.frame,
        "time": u.time,
        "kernel_count": u.kernel_count,
        "param_count": u.param_count,
        "state_ports": u.state_ports,
        "branches": u.branches,
        "workspace": u.workspace,
        "scene_root": u.scene_root,
        "isolated": u.isolated,
        "dormant": u.dormant,
    })
}

pub(crate) fn stage_json(s: &StageStatus) -> Json {
    json!({
        "enabled": s.enabled,
        "active": s.active,
        "cols": s.cols,
        "rows": s.rows,
        "focused_index": s.focused_index,
        "focused_branch": s.focused_branch,
        "background": s.background.as_str(),
        "page": s.page,
        "total_pages": s.total_pages,
        "page_size": s.page_size,
        "total_branches": s.total_branches,
        "dormant_count": s.dormant_count,
        "tiles": s.tiles.iter().map(|t| json!({
            "index": t.index,
            "branch": t.branch,
            "world_hash_short": t.world_hash_short,
            "scene_root": t.scene_root,
            "focused": t.focused,
            "frame_ms": t.frame_ms,
            "error": t.error,
        })).collect::<Vec<_>>(),
    })
}

fn sleep_json(s: &UniverseSleepResult) -> Json {
    json!({
        "action": "sleep",
        "slept_branches": s.slept_branches,
        "released_handles": s.released_handles,
        "freed_bytes": s.freed_bytes,
        "sharing": sharing_json(&s.sharing),
    })
}

fn save_json(s: &UniverseSaveResult) -> Json {
    json!({
        "action": "save",
        "branch": s.branch,
        "directory": s.directory.display().to_string(),
        "written": s.written,
    })
}

fn status_json(s: &MultiverseStatus, stage: &StageStatus) -> Json {
    let mut branches = Map::new();
    for (name, summary) in &s.branches {
        branches.insert(name.clone(), summary_json(summary));
    }
    json!({
        "action": "status",
        "head": {
            "branch": s.head_branch,
            "node": s.head_node.to_string(),
            "world_hash": s.head_world_hash.to_string(),
            "world_hash_short": s.head_world_hash.short(),
            "dirty": s.head_dirty,
        },
        "node_count": s.node_count,
        "branches": Json::Object(branches),
        "sharing": sharing_json(&s.sharing),
        "prepared_cache": {
            "hits": s.prepared_cache.hits,
            "misses": s.prepared_cache.misses,
            "main_entries": s.prepared_cache.main_entries,
            "ordered_entries": s.prepared_cache.ordered_entries,
        },
        "stage": stage_json(stage),
    })
}

fn tree_json(t: &MultiverseTree) -> Json {
    let mut branches = Map::new();
    for (name, id) in &t.branches {
        branches.insert(name.clone(), json!(id.to_string()));
    }
    json!({
        "action": "tree",
        "head_branch": t.head_branch,
        "head_node": t.head_node.to_string(),
        "head_dirty": t.head_dirty,
        "branches": Json::Object(branches),
        "nodes": t.nodes.iter().map(summary_json).collect::<Vec<_>>(),
        "sharing": sharing_json(&t.sharing),
    })
}

fn step_json(r: &UniverseStepResult) -> Json {
    json!({
        "action": "step",
        "branch": r.branch,
        "steps_ran": r.steps_ran,
        "restored_head": r.restored_head,
        "universe": summary_json(&r.node),
        "sharing": sharing_json(&r.sharing),
    })
}

fn diff_json(d: &UniverseDiff) -> Json {
    let mut params_added = Map::new();
    for (k, v) in &d.params_added {
        params_added.insert(k.clone(), value_json(v));
    }
    let mut params_removed = Map::new();
    for (k, v) in &d.params_removed {
        params_removed.insert(k.clone(), value_json(v));
    }
    json!({
        "action": "diff",
        "same_world": d.same_world,
        "from": summary_json(&d.from),
        "to": summary_json(&d.to),
        "kernels": {
            "added": d.kernels_added.iter().map(|(id, h)| json!({
                "id": id.to_string(),
                "semantic_hash": h.map(|x| x.to_string()),
            })).collect::<Vec<_>>(),
            "removed": d.kernels_removed.iter().map(|(id, h)| json!({
                "id": id.to_string(),
                "semantic_hash": h.map(|x| x.to_string()),
            })).collect::<Vec<_>>(),
            "changed": d.kernels_changed.iter().map(|k| json!({
                "id": k.id.to_string(),
                "from_hash": k.from_hash.map(|x| x.to_string()),
                "to_hash": k.to_hash.map(|x| x.to_string()),
                "from_generation": k.from_generation.0,
                "to_generation": k.to_generation.0,
            })).collect::<Vec<_>>(),
            "alpha_equivalent": d.kernels_alpha_equivalent.iter().map(|k| json!({
                "id": k.id.to_string(),
                "semantic_hash": k.hash.to_string(),
                "from_generation": k.from_generation.0,
                "to_generation": k.to_generation.0,
            })).collect::<Vec<_>>(),
            "unchanged": d.kernels_unchanged,
        },
        "params": {
            "added": Json::Object(params_added),
            "removed": Json::Object(params_removed),
            "changed": d.params_changed.iter().map(|(name, from, to)| json!({
                "name": name,
                "from": value_json(from),
                "to": value_json(to),
            })).collect::<Vec<_>>(),
        },
        "states": {
            "shared": d.states_shared,
            "diverged": d.states_diverged.iter().map(|s| json!({
                "port": s.port,
                "from_handle": s.from_handle.to_string(),
                "to_handle": s.to_handle.to_string(),
                "to_bytes": s.to_bytes,
            })).collect::<Vec<_>>(),
            "added": d.states_added,
            "removed": d.states_removed,
            "cow_shared_bytes": d.cow_shared_bytes,
        },
    })
}

fn drop_json(d: &UniverseDropResult) -> Json {
    json!({
        "action": "drop",
        "dropped_branch": d.dropped_branch,
        "freed_nodes": d.freed_nodes,
        "released_handles": d.released_handles,
        "sharing": sharing_json(&d.sharing),
    })
}
