//! Human-readable Creation Protocol request & envelope summarizers for `SESSION`.

#[cfg(feature = "studio")]
use std::sync::mpsc::Receiver;
#[cfg(feature = "studio")]
use std::time::Instant;

use serde_json::Value as Json;

#[cfg(feature = "studio")]
pub(crate) struct ProtocolTap {
    pub(crate) op: String,
    pub(crate) from: String,
    pub(crate) detail: String,
    pub(crate) req_preview: String,
    pub(crate) touched_params: Vec<String>,
    pub(crate) universe: Option<String>,
    pub(crate) silent_if_ok: bool,
    pub(crate) started_at: Instant,
    pub(crate) original_reply: entelechy_protocol::Reply,
    pub(crate) rx: Receiver<String>,
}

pub(crate) struct ProtocolRequestSummary {
    pub(crate) op: String,
    #[cfg_attr(not(feature = "studio"), allow(dead_code))]
    pub(crate) detail: String,
    pub(crate) req_preview: String,
    #[cfg_attr(not(feature = "studio"), allow(dead_code))]
    pub(crate) touched_params: Vec<String>,
    #[cfg_attr(not(feature = "studio"), allow(dead_code))]
    pub(crate) universe: Option<String>,
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push_str("...");
    out
}

fn short_doc_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(rest) = trimmed.strip_prefix("ent://") {
        let short: String = rest.chars().take(10).collect();
        return if rest.chars().count() > 10 {
            format!("ent://{short}..")
        } else {
            format!("ent://{short}")
        };
    }
    let normalized = trimmed.replace('\\', "/");
    let parts: Vec<&str> = normalized.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() >= 2 {
        let parent = parts[parts.len() - 2];
        let leaf = parts[parts.len() - 1];
        if matches!(
            parent,
            "kernels" | "graphs" | "shaders" | "assets" | "tests" | "packages"
        ) {
            return format!("{parent}/{leaf}");
        }
        if leaf == "scene.esn" {
            let clean_parent = parent
                .split_once('-')
                .filter(|(pid, rest)| {
                    !pid.is_empty() && pid.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty()
                })
                .map(|(_, rest)| rest)
                .unwrap_or(parent);
            return format!("{clean_parent}/{leaf}");
        }
    }
    parts.last().copied().unwrap_or(trimmed).to_owned()
}

fn compact_json_val(v: &Json) -> String {
    match v {
        Json::Null => "null".to_owned(),
        Json::Bool(b) => b.to_string(),
        Json::Number(n) => {
            if let Some(f) = n.as_f64() {
                if n.is_i64() || n.is_u64() {
                    n.to_string()
                } else {
                    let s = format!("{f:.3}");
                    s.trim_end_matches('0').trim_end_matches('.').to_owned()
                }
            } else {
                n.to_string()
            }
        }
        Json::String(s) => {
            if s.len() > 96 {
                let lines = s.lines().count();
                if lines > 1 {
                    format!("<{lines}L>")
                } else {
                    format!("<{}B>", s.len())
                }
            } else if s.contains('\n') {
                format!("\"{}\"", truncate_chars(s.lines().next().unwrap_or(""), 28))
            } else {
                format!("\"{}\"", truncate_chars(s, 28))
            }
        }
        Json::Array(arr) => {
            if arr.len() <= 4
                && arr
                    .iter()
                    .all(|x| matches!(x, Json::Number(_) | Json::Bool(_) | Json::Null))
            {
                let items: Vec<String> = arr.iter().map(compact_json_val).collect();
                format!("[{}]", items.join(","))
            } else {
                format!("[{}]", arr.len())
            }
        }
        Json::Object(obj) => format!("{{{} keys}}", obj.len()),
    }
}

fn extract_kernel_ids(src: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let rest = trimmed
            .strip_prefix("kernel ")
            .or_else(|| trimmed.strip_prefix("pub kernel "));
        if let Some(rest) = rest {
            let id: String = rest
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && *c != '(' && *c != '{' && *c != ':')
                .collect();
            if !id.is_empty() && !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn extract_code_preview(src: &str, max_lines: usize) -> Vec<String> {
    if max_lines == 0 {
        return Vec::new();
    }
    let mut structural = Vec::new();
    let mut fallback = Vec::new();
    for raw in src.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if fallback.len() < max_lines {
            fallback.push(format!("> {}", truncate_chars(trimmed, 72)));
        }
        if structural.len() < max_lines
            && [
                "kernel ", "fn ", "param ", "node ", "output ", "to ", "struct ", "use ",
            ]
            .iter()
            .any(|prefix| trimmed.starts_with(prefix))
        {
            structural.push(format!("> {}", truncate_chars(trimmed, 72)));
        }
    }
    if !structural.is_empty() {
        structural
    } else {
        fallback
    }
}

fn summarize_edits(edits: &[Json]) -> (String, Vec<String>) {
    let mut labels = Vec::new();
    let mut preview = Vec::new();
    for edit in edits {
        let Some(obj) = edit.as_object() else {
            continue;
        };
        let label = if let Some(t) = obj.get("target").and_then(Json::as_str) {
            t.to_owned()
        } else if let Some(name) = obj.get("kernel").and_then(Json::as_str) {
            format!("kernel {name}")
        } else if let Some(name) = obj.get("fn").and_then(Json::as_str) {
            format!("fn {name}")
        } else if let Some(name) = obj.get("node").and_then(Json::as_str) {
            format!("node {name}")
        } else if let Some(name) = obj.get("param").and_then(Json::as_str) {
            format!("param {name}")
        } else if let Some(name) = obj.get("name").and_then(Json::as_str) {
            let kind = obj.get("kind").and_then(Json::as_str).unwrap_or("edit");
            format!("{kind} {name}")
        } else if let Some(op) = obj
            .get("op")
            .or_else(|| obj.get("action"))
            .and_then(Json::as_str)
        {
            op.to_owned()
        } else {
            "patch".to_owned()
        };
        let body = obj
            .get("text")
            .or_else(|| obj.get("replace"))
            .or_else(|| obj.get("with"))
            .or_else(|| obj.get("source"))
            .and_then(Json::as_str);
        if preview.len() < 4 {
            match body {
                Some(src) => {
                    let lines = src.lines().count();
                    let first = src
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty() && !l.starts_with("//"))
                        .unwrap_or("");
                    if first.is_empty() {
                        preview.push(format!("edit {label} ({lines}L)"));
                    } else {
                        preview.push(format!(
                            "edit {label} ({lines}L): {}",
                            truncate_chars(first, 56)
                        ));
                    }
                }
                None => preview.push(format!("edit {label}")),
            }
        }
        labels.push(label);
    }
    let compact = if labels.len() > 2 {
        format!("{}, {} +{}", labels[0], labels[1], labels.len() - 2)
    } else {
        labels.join(", ")
    };
    (compact, preview)
}

pub(crate) fn summarize_protocol_request_json(req: &Json) -> ProtocolRequestSummary {
    let op = req
        .get("op")
        .and_then(Json::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let mut touched = Vec::new();
    let mut preview_lines: Vec<String> = Vec::new();

    let detail = match op.as_str() {
        "param" => {
            if let Some(name) = req.get("name").and_then(Json::as_str) {
                touched.push(name.to_owned());
                match req.get("value") {
                    Some(v) => format!("{name}={}", compact_json_val(v)),
                    None => name.to_owned(),
                }
            } else if let Some(obj) = req
                .get("values")
                .or_else(|| req.get("params"))
                .and_then(Json::as_object)
            {
                let mut pairs = Vec::new();
                for (k, v) in obj {
                    touched.push(k.clone());
                    pairs.push(format!("{k}={}", compact_json_val(v)));
                }
                if pairs.len() > 2 {
                    preview_lines.push(format!("params: {}", pairs.join(", ")));
                    format!("{}, {} +{}", pairs[0], pairs[1], pairs.len() - 2)
                } else {
                    pairs.join(", ")
                }
            } else {
                String::new()
            }
        }
        "publish" => {
            if let Some(src) = req.get("source").and_then(Json::as_str) {
                let ids = extract_kernel_ids(src);
                let lines = src.lines().count();
                preview_lines.extend(extract_code_preview(src, 4));
                if ids.is_empty() {
                    format!("({lines}L)")
                } else if ids.len() <= 2 {
                    format!("{} ({lines}L)", ids.join(", "))
                } else {
                    format!("{} +{} ({lines}L)", ids[0], ids.len() - 1)
                }
            } else if let Some(sources) = req.get("sources").and_then(Json::as_array) {
                let mut all_ids = Vec::new();
                let mut total_lines = 0usize;
                for item in sources {
                    if let Some(src) = item
                        .as_str()
                        .or_else(|| item.get("source").and_then(Json::as_str))
                    {
                        total_lines += src.lines().count();
                        all_ids.extend(extract_kernel_ids(src));
                        if preview_lines.len() < 4 {
                            let rem = 4 - preview_lines.len();
                            preview_lines.extend(extract_code_preview(src, rem.min(2)));
                        }
                    }
                }
                if all_ids.is_empty() {
                    format!("{} sources ({total_lines}L)", sources.len())
                } else if all_ids.len() <= 2 {
                    format!("{} ({total_lines}L)", all_ids.join(", "))
                } else {
                    format!(
                        "{}, {} +{} ({total_lines}L)",
                        all_ids[0],
                        all_ids[1],
                        all_ids.len() - 2
                    )
                }
            } else {
                req.get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_default()
            }
        }
        "compose" => {
            let is_draft = matches!(req.get("draft"), Some(Json::Bool(true) | Json::String(_)));
            let draft_prefix = if is_draft { "draft " } else { "" };
            if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut names = Vec::new();
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                for doc in docs {
                    let path = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "doc".to_owned());
                    names.push(path.clone());
                    if let Some(text) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{path} ({}L)", text.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(text, rem.min(2)));
                        }
                    } else if let Some(edits) = doc.get("edits").and_then(Json::as_array) {
                        let (lbl, ep) = summarize_edits(edits);
                        doc_sizes.push(format!("{path} [{lbl}]"));
                        for line in ep {
                            if snippets.len() < 4 {
                                snippets.push(line);
                            }
                        }
                    } else {
                        doc_sizes.push(path);
                    }
                }
                if !doc_sizes.is_empty() {
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
                let short_list = if names.len() > 2 {
                    format!("{}, {} +{}", names[0], names[1], names.len() - 2)
                } else {
                    names.join(", ")
                };
                format!("{draft_prefix}{short_list}")
            } else {
                let target = req
                    .get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned());
                if let Some(edits) = req.get("edits").and_then(Json::as_array) {
                    let (lbl, ep) = summarize_edits(edits);
                    preview_lines.extend(ep);
                    if lbl.is_empty() {
                        format!("{draft_prefix}{target}")
                    } else {
                        format!("{draft_prefix}{target} [{lbl}]")
                    }
                } else if let Some(text) = req.get("text").and_then(Json::as_str) {
                    let lines = text.lines().count();
                    preview_lines.extend(extract_code_preview(text, 4));
                    format!("{draft_prefix}{target} ({lines}L)")
                } else if matches!(req.get("draft"), Some(Json::Null | Json::Bool(false))) {
                    "clear draft".to_owned()
                } else {
                    format!("{draft_prefix}{target}")
                }
            }
        }
        "trial" => {
            let is_commit = req.get("commit").and_then(Json::as_bool) == Some(true);
            let mode_prefix = if is_commit { "commit " } else { "shadow " };
            if let Some(params) = req.get("params").and_then(Json::as_object)
                && !params.is_empty()
            {
                let mut pairs = Vec::new();
                for (k, v) in params {
                    touched.push(k.clone());
                    pairs.push(format!("{k}={}", compact_json_val(v)));
                }
                preview_lines.push(format!("params: {}", pairs.join(", ")));
            }
            if let Some(branches) = req.get("branches").and_then(Json::as_array) {
                let names: Vec<&str> = branches
                    .iter()
                    .filter_map(|b| b.get("name").and_then(Json::as_str))
                    .take(3)
                    .collect();
                if names.is_empty() {
                    format!("{mode_prefix}{} branches", branches.len())
                } else {
                    format!("{mode_prefix}{} ({})", branches.len(), names.join(", "))
                }
            } else if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut names = Vec::new();
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                for doc in docs {
                    let path = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "scene.esn".to_owned());
                    names.push(path.clone());
                    if let Some(text) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{path} ({}L)", text.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(text, rem.min(2)));
                        }
                    } else if let Some(edits) = doc.get("edits").and_then(Json::as_array) {
                        let (lbl, ep) = summarize_edits(edits);
                        doc_sizes.push(format!("{path} [{lbl}]"));
                        for line in ep {
                            if snippets.len() < 4 {
                                snippets.push(line);
                            }
                        }
                    } else {
                        doc_sizes.push(path);
                    }
                }
                if !doc_sizes.is_empty() {
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
                let short_list = if names.len() > 2 {
                    format!("{}, {} +{}", names[0], names[1], names.len() - 2)
                } else {
                    names.join(", ")
                };
                format!("{mode_prefix}{short_list}")
            } else {
                let target = req
                    .get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned());
                if let Some(edits) = req.get("edits").and_then(Json::as_array) {
                    let (lbl, ep) = summarize_edits(edits);
                    preview_lines.extend(ep);
                    if lbl.is_empty() {
                        format!("{mode_prefix}{target}")
                    } else {
                        format!("{mode_prefix}{target} [{lbl}]")
                    }
                } else if let Some(text) = req.get("text").and_then(Json::as_str) {
                    let lines = text.lines().count();
                    preview_lines.extend(extract_code_preview(text, 4));
                    format!("{mode_prefix}{target} ({lines}L)")
                } else {
                    format!("{mode_prefix}{target}")
                }
            }
        }
        "universe" => {
            let action = req.get("action").and_then(Json::as_str).unwrap_or("");
            let name = req
                .get("name")
                .or_else(|| req.get("target"))
                .or_else(|| req.get("branch"))
                .and_then(Json::as_str);
            let mut parts = Vec::new();
            if !action.is_empty() {
                parts.push(action.to_owned());
            }
            if let Some(n) = name {
                parts.push(n.to_owned());
            } else if action == "diff"
                && let (Some(a), Some(b)) = (
                    req.get("a").and_then(Json::as_str),
                    req.get("b").and_then(Json::as_str),
                )
            {
                parts.push(format!("{a}..{b}"));
            } else if action == "step"
                && let Some(steps) = req.get("steps").and_then(Json::as_u64)
            {
                parts.push(format!("{steps}"));
            } else if action == "stage"
                && let Some(mode) = req
                    .get("mode")
                    .or_else(|| req.get("layout"))
                    .and_then(Json::as_str)
            {
                parts.push(mode.to_owned());
            }

            if let Some(docs) = req.get("documents").and_then(Json::as_array) {
                let mut doc_sizes = Vec::new();
                let mut snippets = Vec::new();
                if let Some(scene_txt) = req.get("text").and_then(Json::as_str) {
                    doc_sizes.push(format!("scene.esn ({}L)", scene_txt.lines().count()));
                    snippets.extend(extract_code_preview(scene_txt, 2));
                }
                for doc in docs {
                    let p = doc
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "doc".to_owned());
                    if let Some(t) = doc.get("text").and_then(Json::as_str) {
                        doc_sizes.push(format!("{p} ({}L)", t.lines().count()));
                        if snippets.len() < 4 {
                            let rem = 4 - snippets.len();
                            snippets.extend(extract_code_preview(t, rem.min(2)));
                        }
                    }
                }
                if !doc_sizes.is_empty() {
                    parts.push(format!("({} docs)", doc_sizes.len()));
                    preview_lines.push(format!("docs: {}", doc_sizes.join(", ")));
                }
                preview_lines.extend(snippets);
            } else if let Some(scene_txt) = req.get("text").and_then(Json::as_str) {
                parts.push(format!("({}L)", scene_txt.lines().count()));
                preview_lines.extend(extract_code_preview(scene_txt, 4));
            } else if let Some(scene_path) = req.get("scene").and_then(Json::as_str) {
                parts.push(short_doc_path(scene_path));
            }
            if let Some(params) = req.get("params").and_then(Json::as_object)
                && !params.is_empty()
            {
                let pairs: Vec<String> = params
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}={}", compact_json_val(v)))
                    .collect();
                preview_lines.push(format!("params: {}", pairs.join(", ")));
            }
            parts.join(" ")
        }
        "attention" => {
            let mut parts = Vec::new();
            let who = req
                .get("agent")
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(reply) = req
                .get("reply")
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let target = req
                    .get("intent_id")
                    .and_then(Json::as_u64)
                    .map(|id| format!(" #{id}"))
                    .unwrap_or_default();
                let by = who.map(|w| format!(" (@{w})")).unwrap_or_default();
                parts.push(format!("reply{target}{by}"));
                preview_lines.push(format!("reply: {}", truncate_chars(reply, 96)));
            } else if let Some(status) = req.get("intent_status").and_then(Json::as_str) {
                let target = req
                    .get("intent_id")
                    .and_then(Json::as_u64)
                    .map(|id| format!(" #{id}"))
                    .unwrap_or_default();
                let by = who.map(|w| format!(" (@{w})")).unwrap_or_default();
                parts.push(format!("{status}{target}{by}"));
            }
            if let Some(mark) = req.get("mark") {
                if mark.is_null() || mark.as_bool() == Some(false) {
                    parts.push("clear mark".to_owned());
                } else if let Some(label) = mark.get("label").and_then(Json::as_str) {
                    parts.push(format!("mark \"{}\"", truncate_chars(label, 20)));
                    if let Some(uv) = mark.get("uv").and_then(Json::as_array)
                        && uv.len() == 2
                    {
                        preview_lines.push(format!(
                            "mark: \"{label}\" @ uv({},{})",
                            compact_json_val(&uv[0]),
                            compact_json_val(&uv[1])
                        ));
                    }
                } else {
                    parts.push("mark".to_owned());
                }
            }
            if req.get("probe").is_some_and(|p| p != &Json::Bool(false)) {
                if let Some(uv) = req.get("uv").and_then(Json::as_array)
                    && uv.len() == 2
                {
                    parts.push(format!(
                        "probe {},{}",
                        compact_json_val(&uv[0]),
                        compact_json_val(&uv[1])
                    ));
                } else {
                    parts.push("probe".to_owned());
                }
            }
            if req.get("crop").is_some_and(|c| c != &Json::Bool(false)) {
                parts.push("crop".to_owned());
            }
            if req.get("clear_strokes").and_then(Json::as_bool) == Some(true) {
                parts.push("clear strokes".to_owned());
            }
            if let Some(inc) = req.get("include_frame")
                && (inc.as_bool() == Some(true) || inc.as_str().is_some())
            {
                parts.push("frame".to_owned());
            }
            if parts.is_empty() {
                if let Some(w) = req.get("watch_ms").and_then(Json::as_u64)
                    && w > 0
                {
                    format!("watch {w}ms")
                } else {
                    "peek".to_owned()
                }
            } else {
                parts.join(" · ")
            }
        }
        "open" => req
            .get("scene")
            .or_else(|| req.get("organ"))
            .and_then(Json::as_str)
            .map(short_doc_path)
            .unwrap_or_default(),
        "evaluate" => {
            let mut parts = Vec::new();
            if let Some(steps) = req.get("steps").and_then(Json::as_u64) {
                parts.push(format!("steps={steps}"));
            }
            if let Some(t) = req.get("t").and_then(Json::as_f64) {
                parts.push(format!("t={t:.2}s"));
            }
            if req.get("measure").and_then(Json::as_bool) == Some(true) {
                parts.push("measure".to_owned());
            }
            if let Some(u) = req.get("universe").and_then(Json::as_str) {
                parts.push(format!("@{u}"));
            }
            parts.join(" ")
        }
        "capsule" => {
            let action = req.get("action").and_then(Json::as_str).unwrap_or("");
            let target = req
                .get("out")
                .or_else(|| req.get("path"))
                .or_else(|| req.get("target"))
                .and_then(Json::as_str)
                .map(short_doc_path)
                .unwrap_or_default();
            if target.is_empty() {
                action.to_owned()
            } else {
                format!("{action} {target}")
            }
        }
        "document" => {
            if req.get("all").and_then(Json::as_bool) == Some(true) {
                "all".to_owned()
            } else if req.get("list").and_then(Json::as_bool) == Some(true) {
                "list".to_owned()
            } else {
                req.get("path")
                    .and_then(Json::as_str)
                    .map(short_doc_path)
                    .unwrap_or_else(|| "scene.esn".to_owned())
            }
        }
        "help" => req
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("reference")
            .to_owned(),
        "kernel" | "retire" | "prepare" | "prove" => req
            .get("id")
            .or_else(|| req.get("kernel"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "read" | "write" | "trace" | "pin" | "unpin" | "reset" => {
            let node = req.get("node").and_then(Json::as_str).unwrap_or("");
            let port = req.get("port").and_then(Json::as_str);
            match (node, port) {
                ("", _) => String::new(),
                (n, Some(p)) if !p.is_empty() && p != "result" => format!("{n}.{p}"),
                (n, _) => n.to_owned(),
            }
        }
        "pause" => {
            if let Some(p) = req.get("paused").and_then(Json::as_bool) {
                if p { "pause" } else { "resume" }.to_owned()
            } else if let Some(s) = req.get("step").and_then(Json::as_i64) {
                format!("step {s:+}")
            } else {
                String::new()
            }
        }
        "catalog" => req
            .get("query")
            .or_else(|| req.get("package"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned(),
        "save" | "export" | "import" | "replay" | "verify" => req
            .get("out")
            .or_else(|| req.get("dir"))
            .or_else(|| req.get("path"))
            .or_else(|| req.get("target"))
            .and_then(Json::as_str)
            .map(short_doc_path)
            .unwrap_or_default(),
        _ => String::new(),
    };

    let universe = req
        .get("universe")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .map(str::to_owned);

    ProtocolRequestSummary {
        op,
        detail,
        req_preview: preview_lines.join("\n"),
        touched_params: touched,
        universe,
    }
}

#[cfg(any(feature = "studio", test))]
pub(crate) fn summarize_protocol_request(
    incoming: &entelechy_protocol::Incoming,
) -> ProtocolRequestSummary {
    let Ok((_, req)) = incoming.parsed.as_ref() else {
        return ProtocolRequestSummary {
            op: "invalid".to_owned(),
            detail: "malformed json".to_owned(),
            req_preview: String::new(),
            touched_params: Vec::new(),
            universe: None,
        };
    };
    summarize_protocol_request_json(req)
}

fn extract_published_from_events(obj: &serde_json::Map<String, Json>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(events) = obj.get("events").and_then(Json::as_array) else {
        return out;
    };
    for ev in events {
        let Some(kind) = ev.get("kind").and_then(Json::as_str) else {
            continue;
        };
        if kind == "published"
            && let Some(id) = ev
                .get("id")
                .or_else(|| ev.get("kernel"))
                .and_then(Json::as_str)
        {
            if let Some(generation) = ev.get("generation").and_then(Json::as_u64) {
                out.push(format!("{id} g{generation}"));
            } else {
                out.push(id.to_owned());
            }
        }
    }
    out
}

fn extract_loaded_from_events(obj: &serde_json::Map<String, Json>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(events) = obj.get("events").and_then(Json::as_array) else {
        return out;
    };
    for ev in events {
        let Some(kind) = ev.get("kind").and_then(Json::as_str) else {
            continue;
        };
        if kind == "loaded" {
            let name = ev.get("name").and_then(Json::as_str).unwrap_or("input");
            let path = ev
                .get("path")
                .and_then(Json::as_str)
                .map(short_doc_path)
                .unwrap_or_default();
            let detail = ev.get("detail").and_then(Json::as_str).unwrap_or("");
            let entry = match (path.is_empty(), detail.is_empty()) {
                (false, false) => format!("{name} <- {path} ({detail})"),
                (false, true) => format!("{name} <- {path}"),
                (true, false) => format!("{name} ({detail})"),
                (true, true) => name.to_owned(),
            };
            out.push(entry);
        }
    }
    out
}

fn format_generic_object(obj: &serde_json::Map<String, Json>) -> String {
    let mut parts = Vec::new();
    for (k, v) in obj {
        if matches!(
            k.as_str(),
            "png_base64" | "image_base64" | "bytes_base64" | "data_base64"
        ) {
            if let Some(s) = v.as_str() {
                let kb = (s.len() * 3 / 4) / 1024;
                parts.push(format!("{k}=<{kb}KB>"));
            }
            continue;
        }
        if k == "events"
            && let Some(arr) = v.as_array()
            && arr.is_empty()
        {
            continue;
        }
        parts.push(format!("{k}={}", compact_json_val(v)));
        if parts.len() >= 5 {
            break;
        }
    }
    if parts.is_empty() {
        "ok".to_owned()
    } else {
        parts.join(" · ")
    }
}

pub(crate) fn summarize_protocol_envelope(
    op: &str,
    line: &str,
    req_preview: &str,
) -> (bool, String) {
    let Ok(val) = serde_json::from_str::<Json>(line) else {
        return (false, line.trim().to_owned());
    };
    if let Some(err) = val.get("error") {
        let mut lines = Vec::new();
        let msg = err
            .get("message")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string());
        if let Some(path) = err.get("path").and_then(Json::as_str) {
            let loc = match (
                err.get("line").and_then(Json::as_u64),
                err.get("column").and_then(Json::as_u64),
            ) {
                (Some(l), Some(c)) => format!("{}:{l}:{c}", short_doc_path(path)),
                (Some(l), None) => format!("{}:{l}", short_doc_path(path)),
                _ => short_doc_path(path),
            };
            lines.push(format!("{loc}: {msg}"));
        } else {
            lines.push(msg);
        }
        if let Some(hint) = err.get("hint").and_then(Json::as_str)
            && !hint.is_empty()
        {
            lines.push(format!("hint: {hint}"));
        }
        if !req_preview.is_empty() {
            lines.push(req_preview.to_owned());
        }
        return (false, lines.join("\n"));
    }
    let Some(ok) = val.get("ok") else {
        return (true, "ok".to_owned());
    };
    let mut lines: Vec<String> = Vec::new();
    if let Some(s) = ok.as_str() {
        lines.push(s.to_owned());
    } else if let Some(obj) = ok.as_object() {
        match op {
            "compose" => {
                if obj.get("draft_cleared").and_then(Json::as_bool) == Some(true) {
                    lines.push("draft cleared".to_owned());
                } else {
                    let written_docs: Vec<String> = obj
                        .get("documents")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|d| d.get("path").and_then(Json::as_str))
                                .map(short_doc_path)
                                .collect()
                        })
                        .unwrap_or_default();
                    let prefix = if obj.get("written").and_then(Json::as_bool) == Some(true) {
                        "written"
                    } else if obj.get("draft").is_some() {
                        "draft"
                    } else {
                        "composed"
                    };
                    if !written_docs.is_empty() {
                        lines.push(format!("{prefix}: {}", written_docs.join(", ")));
                    } else if let Some(path) = obj.get("path").and_then(Json::as_str) {
                        lines.push(format!("{prefix}: {}", short_doc_path(path)));
                    }
                    let published = extract_published_from_events(obj);
                    if !published.is_empty() {
                        lines.push(format!("published: {}", published.join(", ")));
                    }
                    let loaded = extract_loaded_from_events(obj);
                    if !loaded.is_empty() {
                        lines.push(format!("loaded: {}", loaded.join(", ")));
                    }
                    if obj.get("reset").and_then(Json::as_bool) == Some(true) {
                        lines.push("state reset".to_owned());
                    }
                }
            }
            "trial" => {
                let passed = obj.get("passed").and_then(Json::as_bool).unwrap_or(false);
                let committed = obj
                    .get("committed")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let frame_ms = obj.get("frame_ms").and_then(Json::as_f64);
                let written_docs: Vec<String> = obj
                    .get("documents")
                    .and_then(Json::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|d| d.get("path").and_then(Json::as_str))
                            .map(short_doc_path)
                            .collect()
                    })
                    .unwrap_or_default();
                let published = extract_published_from_events(obj);
                let loaded = extract_loaded_from_events(obj);
                if passed {
                    let mut parts = vec![if committed {
                        "written: promoted".to_owned()
                    } else {
                        "verified (shadow)".to_owned()
                    }];
                    if let Some(ms) = frame_ms {
                        parts.push(format!("{ms:.2}ms"));
                    }
                    if !written_docs.is_empty() {
                        parts.push(written_docs.join(", "));
                    }
                    lines.push(parts.join(" · "));
                    if !published.is_empty() {
                        lines.push(format!("published: {}", published.join(", ")));
                    }
                    if !loaded.is_empty() {
                        lines.push(format!("loaded: {}", loaded.join(", ")));
                    }
                } else {
                    let failed_gates: Vec<&str> = obj
                        .get("gates")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter(|g| g.get("passed").and_then(Json::as_bool) == Some(false))
                                .filter_map(|g| g.get("name").and_then(Json::as_str))
                                .collect()
                        })
                        .unwrap_or_default();
                    let gate_tag = if failed_gates.is_empty() {
                        "gate failed".to_owned()
                    } else {
                        format!("gate failed [{}]", failed_gates.join(", "))
                    };
                    if let Some(fault) = obj.get("fault").and_then(Json::as_object) {
                        let msg = fault
                            .get("message")
                            .and_then(Json::as_str)
                            .unwrap_or("fault");
                        let loc = fault.get("path").and_then(Json::as_str).map(|p| {
                            match fault.get("line").and_then(Json::as_u64) {
                                Some(l) => format!("{}:{l}", short_doc_path(p)),
                                None => short_doc_path(p),
                            }
                        });
                        if let Some(loc) = loc {
                            lines.push(format!("{gate_tag}: {loc}: {msg}"));
                        } else {
                            lines.push(format!("{gate_tag}: {msg}"));
                        }
                    } else {
                        lines.push(gate_tag);
                    }
                }
            }
            "help" => {
                if let Some(items) = obj.get("items").and_then(Json::as_array) {
                    let names: Vec<&str> = items
                        .iter()
                        .filter_map(|it| it.get("name").and_then(Json::as_str))
                        .take(4)
                        .collect();
                    if names.is_empty() {
                        lines.push(format!("{} help item(s)", items.len()));
                    } else {
                        lines.push(format!("help: {}", names.join(", ")));
                    }
                } else if obj.get("guide").is_some() {
                    lines.push("help: quickstart".to_owned());
                } else {
                    lines.push("help reference".to_owned());
                }
            }
            "publish" => {
                if let Some(list) = obj.get("published").and_then(Json::as_array) {
                    let entries: Vec<String> = list
                        .iter()
                        .filter_map(|item| {
                            let id = item.get("id").and_then(Json::as_str)?;
                            let generation = item.get("generation").and_then(Json::as_u64);
                            Some(match generation {
                                Some(g) => format!("{id} g{g}"),
                                None => id.to_owned(),
                            })
                        })
                        .collect();
                    lines.push(format!(
                        "published ({}): {}",
                        entries.len(),
                        entries.join(", ")
                    ));
                } else if let Some(id) = obj.get("id").and_then(Json::as_str) {
                    let generation = obj.get("generation").and_then(Json::as_u64);
                    let lbl = match generation {
                        Some(g) => format!("{id} g{g}"),
                        None => id.to_owned(),
                    };
                    lines.push(format!("published: {lbl}"));
                }
                if let Some(kept) = obj.get("keeps").and_then(Json::as_array)
                    && !kept.is_empty()
                {
                    let names: Vec<&str> = kept.iter().filter_map(Json::as_str).collect();
                    if !names.is_empty() {
                        lines.push(format!("keeps state: {}", names.join(", ")));
                    }
                }
            }
            "param" => {
                if let Some(name) = obj.get("name").and_then(Json::as_str) {
                    let v = obj
                        .get("value")
                        .map(compact_json_val)
                        .unwrap_or_else(|| "?".to_owned());
                    lines.push(format!("set {name} = {v}"));
                } else if let Some(values) = obj.get("values").and_then(Json::as_object) {
                    let pairs: Vec<String> = values
                        .iter()
                        .map(|(k, v)| format!("{k}={}", compact_json_val(v)))
                        .collect();
                    lines.push(format!("set {}", pairs.join(", ")));
                }
                let published = extract_published_from_events(obj);
                if !published.is_empty() {
                    lines.push(format!("published: {}", published.join(", ")));
                }
            }
            "universe" => {
                let action = obj
                    .get("action")
                    .and_then(Json::as_str)
                    .unwrap_or("universe");
                let mut head_parts = vec![action.to_owned()];
                if let Some(branch) = obj
                    .get("branch")
                    .or_else(|| obj.get("target"))
                    .and_then(Json::as_str)
                {
                    head_parts.push(branch.to_owned());
                }
                if let Some(u) = obj.get("universe").and_then(Json::as_object) {
                    if let Some(id) = u.get("id").and_then(Json::as_str) {
                        head_parts.push(id.to_owned());
                    }
                    if let Some(h) = u.get("world_hash").and_then(Json::as_str) {
                        let short: String = h.chars().take(8).collect();
                        if !short.is_empty() {
                            head_parts.push(format!("#{short}"));
                        }
                    }
                }
                if obj.get("checked_out").and_then(Json::as_bool) == Some(true) {
                    head_parts.push("active".to_owned());
                }
                if obj.get("staged").and_then(Json::as_bool) == Some(true) {
                    head_parts.push("staged".to_owned());
                }
                if let Some(head) = obj.get("head").and_then(Json::as_object)
                    && let Some(b) = head.get("branch").and_then(Json::as_str)
                {
                    head_parts.push(format!("head={b}"));
                }
                if let Some(list) = obj.get("universes").and_then(Json::as_array) {
                    let branches: Vec<&str> = list
                        .iter()
                        .filter_map(|u| u.get("branch").and_then(Json::as_str))
                        .take(5)
                        .collect();
                    if !branches.is_empty() {
                        head_parts.push(format!("{} worlds ({})", list.len(), branches.join(", ")));
                    }
                }
                lines.push(head_parts.join(" · "));
            }
            "attention" => {
                let mut parts = Vec::new();
                if let Some(mark) = obj.get("mark").and_then(Json::as_object) {
                    let lbl = mark.get("label").and_then(Json::as_str).unwrap_or("");
                    if let Some(uv) = mark.get("uv").and_then(Json::as_array)
                        && uv.len() == 2
                    {
                        parts.push(format!(
                            "mark \"{}\" @ ({},{})",
                            truncate_chars(lbl, 24),
                            compact_json_val(&uv[0]),
                            compact_json_val(&uv[1])
                        ));
                    } else if !lbl.is_empty() {
                        parts.push(format!("mark \"{}\"", truncate_chars(lbl, 24)));
                    }
                }
                if let Some(probe) = obj.get("probe").and_then(Json::as_object) {
                    let hex = probe.get("hex").and_then(Json::as_str).unwrap_or("");
                    if let Some(px) = probe.get("pixel").and_then(Json::as_array)
                        && px.len() == 2
                    {
                        parts.push(format!(
                            "probe ({},{}) {hex}",
                            compact_json_val(&px[0]),
                            compact_json_val(&px[1])
                        ));
                    } else if !hex.is_empty() {
                        parts.push(format!("probe {hex}"));
                    }
                }
                if let Some(frame) = obj.get("frame").and_then(Json::as_object)
                    && let (Some(w), Some(h)) = (
                        frame.get("width").and_then(Json::as_u64),
                        frame.get("height").and_then(Json::as_u64),
                    )
                {
                    parts.push(format!("frame {w}x{h}"));
                }
                if let Some(cleared) = obj.get("strokes_cleared").and_then(Json::as_u64) {
                    parts.push(format!("cleared {cleared} strokes"));
                } else if let Some(strokes) = obj.get("strokes").and_then(Json::as_array)
                    && !strokes.is_empty()
                {
                    parts.push(format!("{} strokes", strokes.len()));
                }
                if let Some(u) = obj.get("universe").and_then(Json::as_str) {
                    parts.push(format!("@{u}"));
                }
                if parts.is_empty() {
                    let focused = obj.get("focused").and_then(Json::as_bool).unwrap_or(false);
                    parts.push(if focused {
                        "focused · no changes".to_owned()
                    } else {
                        "idle".to_owned()
                    });
                }
                lines.push(parts.join(" · "));
            }
            "status" => {
                let mut parts = Vec::new();
                if let Some(scene) = obj.get("scene").and_then(Json::as_str) {
                    parts.push(short_doc_path(scene));
                }
                if let Some(backend) = obj.get("backend").and_then(Json::as_str) {
                    parts.push(backend.to_owned());
                }
                if let Some(frame) = obj.get("frame").and_then(Json::as_u64) {
                    parts.push(format!("f{frame}"));
                }
                if let Some(nodes) = obj.get("nodes").and_then(Json::as_u64) {
                    parts.push(format!("{nodes}n"));
                }
                if let Some(kernels) = obj.get("kernels").and_then(Json::as_u64) {
                    parts.push(format!("{kernels}k"));
                }
                if let Some(h) = obj.get("world_hash").and_then(Json::as_str) {
                    let short: String = h.chars().take(8).collect();
                    if !short.is_empty() {
                        parts.push(format!("#{short}"));
                    }
                }
                if !parts.is_empty() {
                    lines.push(parts.join(" · "));
                }
            }
            "graph" => {
                let mut parts = Vec::new();
                if let Some(name) = obj.get("name").and_then(Json::as_str) {
                    parts.push(name.to_owned());
                }
                if let Some(nodes) = obj.get("nodes").and_then(Json::as_array) {
                    let ids: Vec<&str> = nodes
                        .iter()
                        .filter_map(|n| n.get("id").and_then(Json::as_str))
                        .take(5)
                        .collect();
                    parts.push(format!("{} nodes ({})", nodes.len(), ids.join(", ")));
                }
                if let Some(params) = obj.get("params").and_then(Json::as_array) {
                    parts.push(format!("{} params", params.len()));
                }
                if !parts.is_empty() {
                    lines.push(parts.join(" · "));
                }
            }
            "kernels" => {
                if let Some(list) = obj.get("kernels").and_then(Json::as_array) {
                    let ids: Vec<String> = list
                        .iter()
                        .filter_map(|k| {
                            let id = k.get("id").and_then(Json::as_str)?;
                            let generation = k.get("generation").and_then(Json::as_u64);
                            Some(match generation {
                                Some(g) => format!("{id} g{g}"),
                                None => id.to_owned(),
                            })
                        })
                        .take(5)
                        .collect();
                    lines.push(format!("{} kernels: {}", list.len(), ids.join(", ")));
                }
            }
            "pause" => {
                let paused = obj.get("paused").and_then(Json::as_bool).unwrap_or(false);
                if let Some(t) = obj.get("time").and_then(Json::as_f64) {
                    lines.push(format!("paused={paused} · t={t:.2}s"));
                } else {
                    lines.push(format!("paused={paused}"));
                }
            }
            "document" => {
                if let Some(docs) = obj.get("documents").and_then(Json::as_array) {
                    let names: Vec<String> = docs
                        .iter()
                        .filter_map(|d| d.get("path").and_then(Json::as_str))
                        .map(short_doc_path)
                        .take(5)
                        .collect();
                    if names.is_empty() {
                        lines.push(format!("{} docs", docs.len()));
                    } else {
                        lines.push(format!("{} docs: {}", docs.len(), names.join(", ")));
                    }
                } else {
                    let path = obj
                        .get("path")
                        .and_then(Json::as_str)
                        .map(short_doc_path)
                        .unwrap_or_else(|| "scene.esn".to_owned());
                    if let Some(text) = obj.get("text").and_then(Json::as_str) {
                        lines.push(format!("{path} ({}L)", text.lines().count()));
                        lines.extend(extract_code_preview(text, 3));
                    } else {
                        lines.push(path);
                    }
                }
            }
            _ => {
                if let Some(msg) = obj.get("message").and_then(Json::as_str) {
                    lines.push(msg.to_owned());
                } else if let Some(scene) = obj.get("scene").and_then(Json::as_str) {
                    let loaded = obj.get("loaded").and_then(Json::as_bool).unwrap_or(true);
                    lines.push(format!("scene={} loaded={loaded}", short_doc_path(scene)));
                } else {
                    lines.push(format_generic_object(obj));
                }
            }
        }
        if lines.is_empty() {
            lines.push(format_generic_object(obj));
        }
    } else {
        lines.push(compact_json_val(ok));
    }

    if !req_preview.is_empty() {
        for piece in req_preview.lines() {
            if !lines.iter().any(|existing| existing == piece) {
                lines.push(piece.to_owned());
            }
        }
    }

    (true, lines.join("\n"))
}

#[cfg(any(feature = "studio", test))]
pub(crate) fn extract_touched_kernels_from_envelope(line: &str) -> Vec<String> {
    let Ok(val) = serde_json::from_str::<Json>(line) else {
        return Vec::new();
    };
    let Some(obj) = val.get("ok").and_then(Json::as_object) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    if let Some(id) = obj.get("id").and_then(Json::as_str) {
        ids.push(id.to_owned());
    }
    if let Some(list) = obj.get("published").and_then(Json::as_array) {
        for item in list {
            if let Some(id) = item.get("id").and_then(Json::as_str) {
                ids.push(id.to_owned());
            }
        }
    }
    if let Some(events) = obj.get("events").and_then(Json::as_array) {
        for ev in events {
            if ev.get("kind").and_then(Json::as_str) == Some("published")
                && let Some(id) = ev
                    .get("id")
                    .or_else(|| ev.get("kernel"))
                    .and_then(Json::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}

pub(crate) fn attention_is_mutating(req: &Json) -> bool {
    req.get("mark").is_some()
        || req.get("reply").is_some()
        || req.get("progress").is_some()
        || req.get("intent_status").is_some()
        || req.get("clear_strokes").and_then(Json::as_bool) == Some(true)
}

#[cfg(feature = "studio")]
pub(crate) fn attention_is_silent_poll(req: &Json) -> bool {
    if req.get("op").and_then(Json::as_str) != Some("attention") {
        return false;
    }
    let has_visible_write = req.get("mark").is_some()
        || (req.get("clear_strokes").and_then(Json::as_bool) == Some(true)
            && req.get("reply").is_none());
    if has_visible_write {
        return false;
    }
    let has_active_read = req.get("probe").and_then(Json::as_bool) == Some(true)
        || req.get("crop").is_some()
        || req
            .get("nodes")
            .and_then(Json::as_array)
            .is_some_and(|a| !a.is_empty());
    !has_active_read
        && (req.get("agent").is_some()
            || req.get("progress").is_some()
            || req.get("intent_status").is_some()
            || req.get("reply").is_some()
            || req
                .get("watch_ms")
                .and_then(Json::as_u64)
                .is_some_and(|w| w > 0))
}
