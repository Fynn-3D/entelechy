//! Operations on a node's Fields: read, write committed state, trace one
//! element, and pin for reading.

use entelechy_kernel::Number;
use serde_json::{Value as Json, json};

use entelechy_formats::base64::{base64, unbase64};
use entelechy_formats::ppm;
use entelechy_session::Session;

use crate::request::Request;
use crate::wire::{context_given, context_of, failure, trace_json};

/// Refuses a name that is not a node of the loaded scene, naming the near
/// miss where there is one.
fn known_node(session: &Session, node: &str) -> Result<(), Json> {
    let Some(graph) = session.graph() else {
        return Err(failure("no scene is loaded"));
    };
    if graph.nodes.iter().any(|n| n.id.0 == node) {
        return Ok(());
    }
    Err(unknown_node(graph, node))
}

/// `node` is not a node of `graph`: the near miss named.
fn unknown_node(graph: &entelechy_graph::Graph, node: &str) -> Json {
    let known: Vec<&str> = graph.nodes.iter().map(|n| n.id.0.as_str()).collect();
    let near = entelechy_language::nearest(node, known.iter().copied());
    failure(format!(
        "`{node}` is not a node of this scene{}",
        entelechy_language::suggestion(near)
    ))
}

/// Runs one element of a node on the interpreter, every binding shown.
pub(crate) fn trace(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let node = request.text("node")?;
    let at = match (
        request.get("at").and_then(Json::as_array),
        request.get("element").and_then(Json::as_u64),
    ) {
        (Some(list), _) => {
            // A coordinate past 32 bits saturates, staying past the end.
            let axis = |i: usize| {
                list.get(i)
                    .and_then(Json::as_u64)
                    .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))
            };
            [axis(0), axis(1), axis(2)]
        }
        (None, Some(element)) => [u32::try_from(element).unwrap_or(u32::MAX), 0, 0],
        (None, None) => {
            return Err(failure(
                "`trace` names the element as `at`: [x, y, z] or `element`: n",
            ));
        }
    };
    known_node(session, &node)?;
    // No context named: the element as the last frame made it.
    let context = if context_given(request.json()).is_empty() {
        session.last_context()
    } else {
        context_of(session, request.json())?
    };
    let id = entelechy_graph::NodeId(node.clone().into());
    let entelechy_session::Traced {
        trace,
        module,
        kernel,
        place,
    } = session.trace(&id, at, &context).map_err(failure)?;
    Ok(trace_json(&module, &node, &kernel, &trace, place.as_ref()))
}

/// Replaces a node's committed state.
pub(crate) fn write(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let node = request.text("node")?;
    let port = request
        .get("port")
        .and_then(Json::as_str)
        .unwrap_or("result")
        .to_owned();
    let data = request.text("data")?;
    let bytes = unbase64(&data).map_err(failure)?;
    let words: Vec<u32> = if request.get("format").and_then(Json::as_str) == Some("field") {
        // A Field file: its layout and extent must be the port's.
        let data = entelechy_formats::file::decode(&bytes).map_err(|e| failure(e.to_string()))?;
        let current = session
            .cached(&entelechy_graph::NodeId(node.clone().into()), &port)
            .ok_or_else(|| failure(format!("`{node}.{port}` has no value yet; evaluate first")))?;
        let host = session.runtime().host();
        let (schema, domain) = (
            host.schema(current)
                .map_err(|e| failure(e.to_string()))?
                .clone(),
            host.domain(current).map_err(|e| failure(e.to_string()))?,
        );
        if data.schema() != &schema || data.domain() != domain {
            return Err(failure(format!(
                "the file is {} {} {}, but `{node}.{port}` is {} {} {}",
                data.domain().shape(),
                data.domain().count(),
                data.schema(),
                domain.shape(),
                domain.count(),
                schema
            )));
        }
        data.values().into_owned()
    } else {
        if bytes.len() % 4 != 0 {
            return Err(failure("`data` must be whole 32-bit words"));
        }
        bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    };
    let count = words.len();
    session
        .write(&entelechy_graph::NodeId(node.clone().into()), &port, words)
        .map_err(|e| failure(e.to_string()))?;
    Ok(json!({ "node": node, "port": port, "words": count }))
}

/// Reads an output or a node's port: pixels, words, or a Field file.
pub(crate) fn read(session: &mut Session, request: &Request) -> Result<Json, Json> {
    session
        .graph()
        .ok_or_else(|| failure("no scene is loaded"))?;
    let handle = if let Some(node) = request.get("node").and_then(Json::as_str) {
        let port = request
            .get("port")
            .and_then(Json::as_str)
            .unwrap_or("result");
        // Outputs let go cold are made again to be read.
        session
            .warm(&entelechy_graph::NodeId(node.to_owned().into()), port)
            .map_err(|e| failure(e.to_string()))?;
        let graph = session
            .graph()
            .ok_or_else(|| failure("no scene is loaded"))?;
        session
            .cached(&entelechy_graph::NodeId(node.to_owned().into()), port)
            .ok_or_else(|| {
                // An unknown node name is reported before the pin hint.
                if !graph.nodes.iter().any(|n| n.id.0 == node) {
                    return unknown_node(graph, node);
                }
                // Folded into its reader, it keeps a value only pinned;
                // otherwise evaluating gives it one.
                let id = entelechy_graph::NodeId(node.to_owned().into());
                let why = failure(session.why_no_value(&id, port));
                match session.fused_into(&id) {
                    Some(_) => why,
                    None => why,
                }
            })?
    } else {
        let name = request.get("output").and_then(Json::as_str);
        session.output(name).map_err(failure)?
    };
    let (domain, schema) = {
        let host = session.runtime().host();
        (
            host.domain(handle).map_err(|e| failure(e.to_string()))?,
            host.schema(handle)
                .map_err(|e| failure(e.to_string()))?
                .clone(),
        )
    };
    let mut described = json!({
        "shape": domain.shape().to_string(),
        "extent": [domain.width(), domain.height(), domain.depth()],
        "count": domain.count(),
        "schema": schema.to_string(),
    });
    // An element of several numbers names each, in the order they come.
    let named = match request.get("node").and_then(Json::as_str) {
        Some(node) => (
            node.to_owned(),
            request
                .get("port")
                .and_then(Json::as_str)
                .unwrap_or("result")
                .to_owned(),
        ),
        None => (
            request
                .get("output")
                .and_then(Json::as_str)
                .map(str::to_owned)
                .or_else(|| graph_output(session))
                .unwrap_or_default(),
            "result".to_owned(),
        ),
    };
    if let Ok(names) = session.element_names(&entelechy_graph::NodeId(named.0.into()), &named.1)
        && names.len() > 1
    {
        described["fields"] = json!(names);
    }
    let picture = schema.is_picture(domain);
    let format = request.get("format").and_then(Json::as_str);
    let from = request.get("from").and_then(Json::as_u64);
    let count = request.get("count").and_then(Json::as_u64);
    if from.is_some() || count.is_some() {
        if format.is_some() {
            return Err(failure(
                "`from` and `count` answer numbers, `format` the whole Field; name one",
            ));
        }
        return values(
            session,
            handle,
            described,
            (from.unwrap_or(0), count.unwrap_or(1)),
        );
    }
    let format = format.unwrap_or(if picture { "png" } else { "summary" });
    match format {
        "summary" => summary(session, handle, described),
        "words" | "field" => {
            let data = session.field(handle).map_err(|e| failure(e.to_string()))?;
            let bytes: Vec<u8> = if format == "field" {
                entelechy_formats::file::encode_data(data)
            } else {
                data.values().iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            let mut answer = described;
            answer["format"] = json!(format);
            answer["data"] = json!(base64(&bytes));
            Ok(answer)
        }
        "png" | "rgba32f" | "ppm" if picture => {
            let image = session
                .picture(handle)
                .map_err(|e| failure(e.to_string()))?;
            let bytes = match format {
                "png" => {
                    entelechy_formats::png::encode(image.width(), image.height(), image.pixels())
                }
                "ppm" => ppm::encode(&image),
                _ => image
                    .pixels()
                    .iter()
                    .flat_map(|pixel| pixel.iter().flat_map(|v| v.to_le_bytes()))
                    .collect(),
            };
            Ok(json!({
                "width": image.width(),
                "height": image.height(),
                "format": format,
                "data": base64(&bytes),
            }))
        }
        other => Err(failure(format!(
            "`{other}` is a picture's encoding, and this Field is {} {} {}: read its `summary`, numbers with `from` and `count`, or `words` or `field`",
            domain.shape(),
            domain.count(),
            schema
        ))),
    }
}

/// The most elements one `read` answers as numbers.
const MOST_VALUES: u64 = 4096;

/// A number as JSON: a float that is not finite is `null`.
fn number_json(number: Number) -> Json {
    match number {
        Number::Float(v) => json!(v),
        Number::Double(v) => json!(v),
        Number::Int(v) => json!(v),
        Number::Long(v) => json!(v),
        Number::Bool(v) => json!(v),
    }
}

/// Elements `from` onward, `count` of them, as numbers: one element a
/// number, or a list of its numbers in order.
fn values(
    session: &mut Session,
    handle: entelechy_kernel::Handle,
    described: Json,
    (from, count): (u64, u64),
) -> Result<Json, Json> {
    let total = described["count"].as_u64().unwrap_or(0);
    if count == 0 || count > MOST_VALUES {
        return Err(failure(format!(
            "`count` is 1 to {MOST_VALUES}; read more in parts, or the whole Field as `words` or `field`"
        )));
    }
    if from >= total {
        return Err(failure(format!(
            "`from` {from} is past the Field's {total} elements"
        )));
    }
    let data = session.field(handle).map_err(|e| failure(e.to_string()))?;
    let schema = data.schema().clone();
    let per = schema.value_words().max(1);
    let words = data.values();
    let end = (from + count).min(total) as usize;
    let values: Vec<Json> = (from as usize..end)
        .map(|element| {
            let numbers = Number::of_element(&schema, &words[element * per..(element + 1) * per]);
            match numbers.as_slice() {
                [one] => number_json(*one),
                _ => Json::Array(numbers.into_iter().map(number_json).collect()),
            }
        })
        .collect();
    let mut answer = described;
    answer["from"] = json!(from);
    answer["values"] = Json::Array(values);
    Ok(answer)
}

/// Coordinate of flat element `index` in `domain`: a whole index for `Rows`,
/// `[x, y]` for `Grid`, or `[x, y, z]` for `Volume` (matching `trace`).
fn coord_json(domain: entelechy_kernel::Domain, index: usize) -> Json {
    match domain {
        entelechy_kernel::Domain::Rows(_) => json!(index),
        entelechy_kernel::Domain::Grid(w, _) => {
            let w = (w as usize).max(1);
            json!([index % w, index / w])
        }
        entelechy_kernel::Domain::Volume(w, h, _) => {
            let w = (w as usize).max(1);
            let h = (h as usize).max(1);
            let plane = w * h;
            json!([index % w, (index / w) % h, index / plane])
        }
    }
}

/// Summary statistics for one Field, used by `read` and `trial`.
pub(crate) struct FieldStats {
    pub(crate) summary: Vec<Json>,
    pub(crate) nonfinite: u64,
    pub(crate) nan: u64,
    pub(crate) inf: u64,
    pub(crate) first_nonfinite: Option<Json>,
    pub(crate) first_nonfinite_at: Option<[u32; 3]>,
}

fn coord_triple(domain: entelechy_kernel::Domain, index: usize) -> [u32; 3] {
    match domain {
        entelechy_kernel::Domain::Rows(_) => [index as u32, 0, 0],
        entelechy_kernel::Domain::Grid(w, _) => {
            let w = (w as usize).max(1);
            [(index % w) as u32, (index / w) as u32, 0]
        }
        entelechy_kernel::Domain::Volume(w, h, _) => {
            let w = (w as usize).max(1);
            let h = (h as usize).max(1);
            let plane = w * h;
            [
                (index % w) as u32,
                ((index / w) % h) as u32,
                (index / plane) as u32,
            ]
        }
    }
}

/// Computes per-component statistics and nonfinite totals across every element
/// of `handle`.
pub(crate) fn field_stats(
    session: &mut Session,
    handle: entelechy_kernel::Handle,
) -> Result<FieldStats, Json> {
    let data = session.field(handle).map_err(|e| failure(e.to_string()))?;
    let domain = data.domain();
    let schema = data.schema().clone();
    let per = schema.value_words().max(1);
    let words = data.values();
    #[derive(Clone)]
    struct Stat {
        least: f64,
        least_at: Option<usize>,
        most: f64,
        most_at: Option<usize>,
        sum: f64,
        sum_sq: f64,
        finite: u64,
        nan: u64,
        inf: u64,
        first_nonfinite: Option<usize>,
        nonzero: u64,
    }
    impl Default for Stat {
        fn default() -> Self {
            Self {
                least: f64::INFINITY,
                least_at: None,
                most: f64::NEG_INFINITY,
                most_at: None,
                sum: 0.0,
                sum_sq: 0.0,
                finite: 0,
                nan: 0,
                inf: 0,
                first_nonfinite: None,
                nonzero: 0,
            }
        }
    }
    let mut seen: Vec<Stat> = Vec::new();
    let mut first_bad: Option<usize> = None;
    for (idx, element) in words.chunks_exact(per).enumerate() {
        let numbers = Number::of_element(&schema, element);
        if seen.is_empty() {
            seen = vec![Stat::default(); numbers.len()];
        }
        for (slot, number) in seen.iter_mut().zip(numbers) {
            let v = match number {
                Number::Float(v) => f64::from(v),
                Number::Double(v) => v,
                Number::Int(v) => f64::from(v),
                Number::Long(v) => v as f64,
                Number::Bool(v) => f64::from(u8::from(v)),
            };
            if v != 0.0 {
                slot.nonzero += 1;
            }
            if v.is_finite() {
                if v < slot.least || slot.least_at.is_none() {
                    slot.least = v;
                    slot.least_at = Some(idx);
                }
                if v > slot.most || slot.most_at.is_none() {
                    slot.most = v;
                    slot.most_at = Some(idx);
                }
                slot.sum += v;
                slot.sum_sq += v * v;
                slot.finite += 1;
            } else {
                if v.is_nan() {
                    slot.nan += 1;
                } else {
                    slot.inf += 1;
                }
                if slot.first_nonfinite.is_none() {
                    slot.first_nonfinite = Some(idx);
                }
                if first_bad.is_none() {
                    first_bad = Some(idx);
                }
            }
        }
    }
    let total_nan: u64 = seen.iter().map(|s| s.nan).sum();
    let total_inf: u64 = seen.iter().map(|s| s.inf).sum();
    let each: Vec<Json> = seen
        .into_iter()
        .map(|stat| {
            let nonfinite = stat.nan + stat.inf;
            let mut one = if stat.finite == 0 {
                json!({
                    "min": null,
                    "max": null,
                    "min_at": null,
                    "max_at": null,
                    "sum": null,
                    "mean": null,
                    "rms": null,
                })
            } else {
                let n = stat.finite as f64;
                json!({
                    "min": stat.least,
                    "max": stat.most,
                    "min_at": stat.least_at.map(|at| coord_json(domain, at)),
                    "max_at": stat.most_at.map(|at| coord_json(domain, at)),
                    "sum": stat.sum,
                    "mean": stat.sum / n,
                    "rms": (stat.sum_sq / n).sqrt(),
                })
            };
            one["nonzero"] = json!(stat.nonzero);
            if nonfinite > 0 {
                one["nonfinite"] = json!(nonfinite);
                one["nan"] = json!(stat.nan);
                one["inf"] = json!(stat.inf);
                one["first_nonfinite"] =
                    json!(stat.first_nonfinite.map(|at| coord_json(domain, at)));
            }
            one
        })
        .collect();
    Ok(FieldStats {
        summary: each,
        nonfinite: total_nan + total_inf,
        nan: total_nan,
        inf: total_inf,
        first_nonfinite: first_bad.map(|at| coord_json(domain, at)),
        first_nonfinite_at: first_bad.map(|at| coord_triple(domain, at)),
    })
}

/// Element-wise numeric delta between two Fields of identical schema and domain.
pub(crate) fn diff_fields(
    base: &entelechy_kernel::FieldData,
    trial: &entelechy_kernel::FieldData,
) -> Option<Json> {
    if base.schema() != trial.schema() || base.domain() != trial.domain() {
        return None;
    }
    let schema = base.schema();
    let per = schema.value_words().max(1);
    let bw = base.values();
    let tw = trial.values();
    let total = base.domain().count();
    if total == 0 {
        return Some(json!({
            "mean_abs": 0.0,
            "max_abs": 0.0,
            "changed": 0,
            "total": 0,
            "fraction": 0.0,
        }));
    }
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut components = 0u64;
    let mut changed = 0u64;
    for (be, te) in bw.chunks_exact(per).zip(tw.chunks_exact(per)) {
        let bn = Number::of_element(schema, be);
        let tn = Number::of_element(schema, te);
        let mut elem_changed = false;
        for (a, b) in bn.into_iter().zip(tn) {
            let va = match a {
                Number::Float(v) => f64::from(v),
                Number::Double(v) => v,
                Number::Int(v) => f64::from(v),
                Number::Long(v) => v as f64,
                Number::Bool(v) => f64::from(u8::from(v)),
            };
            let vb = match b {
                Number::Float(v) => f64::from(v),
                Number::Double(v) => v,
                Number::Int(v) => f64::from(v),
                Number::Long(v) => v as f64,
                Number::Bool(v) => f64::from(u8::from(v)),
            };
            let d = if va.is_finite() && vb.is_finite() {
                (va - vb).abs()
            } else if va.is_nan() && vb.is_nan() {
                0.0
            } else {
                f64::INFINITY
            };
            if d > 1e-6 {
                elem_changed = true;
            }
            if d.is_finite() {
                sum_abs += d;
                if d > max_abs {
                    max_abs = d;
                }
            }
            components += 1;
        }
        if elem_changed {
            changed += 1;
        }
    }
    let mean_abs = if components > 0 {
        sum_abs / (components as f64)
    } else {
        0.0
    };
    Some(json!({
        "mean_abs": mean_abs,
        "max_abs": max_abs,
        "changed": changed,
        "total": total,
        "fraction": (changed as f64) / (total as f64),
    }))
}

/// Each number of the elements, over every element: its least, its most,
/// where each first appears (`min_at`, `max_at`), its sum, mean and
/// root-mean-square (`rms`, a truth value counted as 0 or 1), how many were
/// not zero, and when any were not finite: `nonfinite`, `nan`, `inf`, and
/// `first_nonfinite`.
fn summary(
    session: &mut Session,
    handle: entelechy_kernel::Handle,
    described: Json,
) -> Result<Json, Json> {
    let stats = field_stats(session, handle)?;
    let mut answer = described;
    answer["format"] = json!("summary");
    answer["summary"] = Json::Array(stats.summary);
    Ok(answer)
}

/// Keeps a node materialized so `read` can see it.
pub(crate) fn pin(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let node = request.text("node")?;
    known_node(session, &node)?;
    session.pin(entelechy_graph::NodeId(node.clone().into()));
    Ok(json!({ "pinned": node }))
}

/// Lets a node be fused away again.
pub(crate) fn unpin(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let node = request.text("node")?;
    known_node(session, &node)?;
    session.unpin(&entelechy_graph::NodeId(node.clone().into()));
    Ok(json!({ "unpinned": node }))
}

/// The snapshot format's version, checked on read.
pub const SNAPSHOT_VERSION: u32 = 1;

/// The whole world's committed state: the position, every published Kernel
/// with generation and source, every port's state with layout, extent and
/// words. Returned, or written to `to` where `--allow file.write` allows;
/// the session keeps no copy.
pub(crate) fn snapshot(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let snapshot = session.snapshot().map_err(failure)?;
    let laws: Vec<Json> = snapshot
        .laws
        .iter()
        .map(|(id, generation, source)| {
            json!({ "kernel": id.to_string(), "generation": generation.0, "source": source })
        })
        .collect();
    let states: Vec<Json> = snapshot
        .states
        .iter()
        .map(|state| {
            let bytes: Vec<u8> = state.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            json!({
                "node": state.node,
                "port": state.port,
                "layout": state.schema.to_string(),
                "shape": state.domain.shape().to_string(),
                "extent": [state.domain.width(), state.domain.height(), state.domain.depth()],
                "data": base64(&bytes),
            })
        })
        .collect();
    let documents: Vec<Json> = snapshot
        .documents
        .iter()
        .map(|(path, text)| {
            json!({
                "path": slash_path(path),
                "version": crate::create::document_version(text),
                "text": text,
            })
        })
        .collect();
    let json = json!({
        "snapshot": SNAPSHOT_VERSION,
        "revision": snapshot.revision,
        "frame": snapshot.frame,
        "laws": laws,
        "states": states,
        "scene": snapshot.scene.as_ref().map(|text| json!({
            "version": crate::create::document_version(text),
            "text": text,
        })),
        "documents": documents,
    });
    let Some(to) = request.get("to") else {
        return Ok(json);
    };
    let to = to.as_str().ok_or_else(|| failure("`to` is a file path"))?;
    let path = std::path::Path::new(to);
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        session
            .root()
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join(path)
    };
    // Written whole, only where the session's grants allow.
    let target = session
        .write_file(&path, json.to_string().as_bytes())
        .map_err(|why| {
            // Held in the answer instead, it goes back to `restore` whole.
            failure(format!("cannot write the snapshot: {why}"))
        })?;
    Ok(json!({
        "path": target.display().to_string(),
        "revision": snapshot.revision,
        "frame": snapshot.frame,
    }))
}

/// Restores a snapshot given inline or read `from` a file the session may
/// read. `laws` (required) chooses the snapshot's Kernels or the running
/// ones. The world stands only if a trial frame under the given `evaluate`
/// context succeeds; that frame commits nothing.
pub(crate) fn restore(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let laws = match request.get("laws").and_then(Json::as_str) {
        Some("current") => entelechy_session::Laws::Current,
        Some("snapshot") => entelechy_session::Laws::Snapshot,
        _ => {
            return Err(failure(
                "`laws` says what the restored world runs under: \"current\" or \"snapshot\"",
            ));
        }
    };
    let read;
    let json = match (request.get("snapshot"), request.get("from")) {
        (Some(json), None) => json,
        (None, Some(Json::String(from))) => {
            let path = std::path::Path::new(from);
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                session
                    .root()
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join(path)
            };
            let text = session
                .read_file(&path)
                .map_err(|why| failure(format!("cannot read the snapshot: {why}")))?;
            read = serde_json::from_str::<Json>(&text)
                .map_err(|e| failure(format!("{}: not a snapshot: {e}", path.display())))?;
            &read
        }
        _ => return Err(failure("`restore` takes a `snapshot`, or a file `from`")),
    };
    // The structure defaults to the current scene.
    let structure = match request.get("structure").and_then(Json::as_str) {
        None | Some("current") => entelechy_session::Structure::Current,
        Some("snapshot") => entelechy_session::Structure::Snapshot,
        Some(other) => {
            return Err(failure(format!(
                "`structure` is \"current\" or \"snapshot\", not `{other}`"
            )));
        }
    };
    let snapshot = snapshot_from(json)?;
    let context = context_of(session, request.json())?;
    let report = session
        .restore(&snapshot, laws, structure, &context)
        .map_err(failure)?;
    let (revision, frame) = session.position();
    Ok(json!({
        "revision": revision,
        "frame": frame,
        "report": crate::report_json(session, &report),
    }))
}

/// A snapshot read back from what `snapshot` wrote.
fn snapshot_from(json: &Json) -> Result<entelechy_session::Snapshot, Json> {
    let bad = |what: &str| failure(format!("not a snapshot: {what}"));
    if json.get("snapshot").and_then(Json::as_u64) != Some(u64::from(SNAPSHOT_VERSION)) {
        return Err(bad(&format!(
            "`snapshot` is the format's version, {SNAPSHOT_VERSION}"
        )));
    }
    let number = |key: &str| json.get(key).and_then(Json::as_u64).ok_or_else(|| bad(key));
    let mut laws = Vec::new();
    for law in json
        .get("laws")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("laws"))?
    {
        let id = law
            .get("kernel")
            .and_then(Json::as_str)
            .and_then(|id| id.parse().ok())
            .ok_or_else(|| bad("a law's kernel"))?;
        let generation = law
            .get("generation")
            .and_then(Json::as_u64)
            .ok_or_else(|| bad("a law's generation"))?;
        let source = law
            .get("source")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("a law's source"))?;
        laws.push((
            id,
            entelechy_kernel::Generation(generation),
            source.to_owned(),
        ));
    }
    let mut states = Vec::new();
    for state in json
        .get("states")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("states"))?
    {
        let text = |key: &str| {
            state
                .get(key)
                .and_then(Json::as_str)
                .ok_or_else(|| bad(&format!("a state's {key}")))
        };
        let schema: entelechy_kernel::Schema = text("layout")?
            .parse()
            .map_err(|e: String| bad(&format!("a state's layout: {e}")))?;
        // Exactly three sides, each a whole u32.
        let extent: Option<Vec<u32>> = state.get("extent").and_then(Json::as_array).map(|sides| {
            sides
                .iter()
                .map(|side| side.as_u64().and_then(|side| u32::try_from(side).ok()))
                .collect::<Option<Vec<u32>>>()
                .unwrap_or_default()
        });
        let Some([w, h, d]) = extent.as_deref().and_then(|e| <[u32; 3]>::try_from(e).ok()) else {
            return Err(bad("a state's extent is three whole sides"));
        };
        let domain = match text("shape")? {
            "Rows" => entelechy_kernel::Domain::Rows(w),
            "Grid" => entelechy_kernel::Domain::Grid(w, h),
            "Volume" => entelechy_kernel::Domain::Volume(w, h, d),
            other => return Err(bad(&format!("`{other}` is no shape"))),
        };
        let bytes = unbase64(text("data")?).map_err(|e| bad(&format!("a state's data: {e}")))?;
        if bytes.len() % 4 != 0 {
            return Err(bad("a state's data is whole words"));
        }
        let words = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        states.push(entelechy_session::StateCopy {
            node: text("node")?.to_owned(),
            port: text("port")?.to_owned(),
            schema,
            domain,
            words,
        });
    }
    let scene = json
        .get("scene")
        .and_then(|scene| scene.get("text"))
        .and_then(Json::as_str)
        .map(str::to_owned);
    let mut documents = Vec::new();
    if let Some(list) = json.get("documents").filter(|value| !value.is_null()) {
        let items = list.as_array().ok_or_else(|| bad("documents"))?;
        for doc in items {
            let path = doc
                .get("path")
                .and_then(Json::as_str)
                .ok_or_else(|| bad("a document's path"))?;
            let text = doc
                .get("text")
                .and_then(Json::as_str)
                .ok_or_else(|| bad("a document's text"))?;
            documents.push((std::path::PathBuf::from(path), text.to_owned()));
        }
    }
    Ok(entelechy_session::Snapshot {
        revision: number("revision")?,
        frame: number("frame")?,
        laws,
        states,
        scene,
        documents,
    })
}

/// Formats a scene-relative path with forward slashes so snapshots are portable
/// across platforms.
fn slash_path(path: &std::path::Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// The name of the scene's first output, which a read naming none reads.
fn graph_output(session: &Session) -> Option<String> {
    session
        .graph()?
        .primary_output()
        .map(|(name, _)| name.clone())
}
