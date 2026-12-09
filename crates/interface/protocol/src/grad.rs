//! Reverse-mode automatic differentiation over the active single-frame Graph
//! (`op: "grad"`).
//!
//! Pure differentiation primitive: computes exact `∂L / ∂params` and
//! `∂L / ∂fields` for a seeded output/node without mutating committed `<~`
//! state or embedding any optimizer logic in the Host.

use entelechy_graph::NodeId;
use entelechy_kernel::{Handle, Scalar};
use entelechy_session::{BpttConfig, GradSeed, GradTarget, MAX_BPTT_STEPS, SeedSpec, Session};
use serde_json::{Map, Value as Json, json};

use entelechy_formats::base64::base64;

use crate::fields::{known_node, summary, unknown_node, values};
use crate::request::Request;
use crate::wire::{context_given, context_of, failure, value_json};

/// Differentiates a scene output or node port back to requested parameters and
/// upstream Fields in one reverse-mode pass.
pub(crate) fn grad(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let (seed_node, seed_port, output_name) = resolve_seed_target(session, request)?;
    let at = parse_coordinate(request)?;
    let weight = parse_weight(request)?;
    let (scalar_index, field_name) = resolve_seed_field(session, &seed_node, &seed_port, request)?;
    let (targets, target_keys) = parse_wrt(session, request)?;
    let field_view = parse_field_view(request)?;
    let bptt = parse_bptt(request)?;

    // Match `trace`: when no context fields are given, differentiate under the
    // last evaluated frame's context.
    let context = if context_given(request.json()).is_empty() {
        session.last_context()
    } else {
        context_of(session, request.json())?
    };

    let seed = GradSeed::from_spec(
        seed_node.clone(),
        seed_port.clone(),
        SeedSpec::Construct {
            at,
            scalar_index,
            scale: weight,
        },
    );

    let mut grads = session
        .grad_trajectory(&context, seed, &targets, bptt)
        .map_err(|e| failure(e.to_string()))?;

    // Always release every Field handle returned by `session.grad` before
    // returning, whether formatting succeeds or fails.
    let response = format_gradients(
        session,
        &grads,
        &targets,
        &target_keys,
        &seed_node,
        &seed_port,
        output_name.as_deref(),
        at,
        field_name.as_deref(),
        weight,
        field_view,
    );
    session.release_gradients(&mut grads);
    response
}

/// Resolves the `(node, port, optional_output_name)` to differentiate.
fn resolve_seed_target(
    session: &Session,
    request: &Request,
) -> Result<(NodeId, String, Option<String>), Json> {
    let graph = session
        .graph()
        .ok_or_else(|| failure("no scene is loaded"))?;
    let output = request.get("output").and_then(Json::as_str);
    let node = request.get("node").and_then(Json::as_str);
    let port = request.get("port").and_then(Json::as_str);

    if output.is_some() && node.is_some() {
        return Err(failure("`grad` takes either `output` or `node`, not both"));
    }
    if output.is_some() && port.is_some() {
        return Err(failure("`port` goes with `node`, not `output`"));
    }

    if let Some(node_name) = node {
        known_node(session, node_name)?;
        let port_name = port.unwrap_or("result").to_owned();
        return Ok((NodeId(node_name.to_owned().into()), port_name, None));
    }

    if let Some(out_name) = output {
        let Some((src_node, src_port)) = session.output_source(Some(out_name)) else {
            let known: Vec<&str> = graph
                .outputs
                .iter()
                .map(|(name, _)| name.as_str())
                .collect();
            let near = entelechy_language::nearest(out_name, known.iter().copied());
            return Err(failure(format!(
                "`{out_name}` is not an output of this scene{}",
                entelechy_language::suggestion(near)
            )));
        };
        return Ok((src_node, src_port, Some(out_name.to_owned())));
    }

    let Some((primary_name, _)) = graph.primary_output() else {
        return Err(failure(
            "this scene has no declared outputs; name a `node` to differentiate",
        ));
    };
    let Some((src_node, src_port)) = session.output_source(Some(primary_name)) else {
        return Err(failure(format!(
            "cannot resolve scene output `{primary_name}`"
        )));
    };
    Ok((src_node, src_port, Some(primary_name.clone())))
}

/// Parses optional `at` or `element` single-element coordinates.
fn parse_coordinate(request: &Request) -> Result<Option<[u32; 3]>, Json> {
    let at = request.get("at");
    let element = request.get("element");
    if at.is_some() && element.is_some() {
        return Err(failure("`grad` takes either `at` or `element`, not both"));
    }
    if let Some(list) = at.and_then(Json::as_array) {
        let parse_axis = |i: usize| -> Result<u32, Json> {
            let Some(val) = list.get(i) else {
                return Ok(0);
            };
            let n = val.as_u64().or_else(|| {
                val.as_f64()
                    .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                    .map(|f| f as u64)
            });
            n.and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| failure(format!("`at[{i}]` must be a non-negative 32-bit integer")))
        };
        return Ok(Some([parse_axis(0)?, parse_axis(1)?, parse_axis(2)?]));
    }
    if let Some(el) = element {
        let idx = el
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| failure("`element` must be a non-negative 32-bit integer"))?;
        return Ok(Some([idx, 0, 0]));
    }
    Ok(None)
}

/// Parses optional multi-frame BPTT parameters shared by `op: "grad"` and
/// `op: "solve"`.
pub(crate) fn parse_bptt(request: &Request) -> Result<BpttConfig, Json> {
    let mut cfg = BpttConfig::default();
    if let Some(v) = request.get("steps") {
        let Some(n) = v.as_u64() else {
            return Err(failure(format!(
                "`steps` must be an integer in 1..={MAX_BPTT_STEPS}"
            )));
        };
        if n == 0 || n > MAX_BPTT_STEPS as u64 {
            return Err(failure(format!(
                "`steps` must be between 1 and {MAX_BPTT_STEPS}"
            )));
        }
        cfg.steps = n as usize;
    }
    if let Some(v) = request.get("dt") {
        let Some(dt) = v.as_f64().filter(|x| x.is_finite() && *x >= 0.0) else {
            return Err(failure("`dt` must be a finite non-negative number"));
        };
        cfg.dt = dt;
    }
    if let Some(v) = request.get("checkpoint_every") {
        let Some(k) = v.as_u64().filter(|&n| n >= 1) else {
            return Err(failure("`checkpoint_every` must be an integer >= 1"));
        };
        cfg.checkpoint_every = Some(k as usize);
    }
    if let Some(v) = request.get("from_initial") {
        let Some(b) = v.as_bool() else {
            return Err(failure("`from_initial` must be a boolean"));
        };
        cfg.from_initial = b;
    }
    Ok(cfg)
}

/// Parses optional finite `weight` cotangent multiplier (default `1.0`).
fn parse_weight(request: &Request) -> Result<f64, Json> {
    match request.get("weight") {
        None => Ok(1.0),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or_else(|| failure("`weight` must be a finite number")),
    }
}

/// Resolves optional `field` name to a logical scalar index on `(node, port)`.
fn resolve_seed_field(
    session: &Session,
    node: &NodeId,
    port: &str,
    request: &Request,
) -> Result<(Option<usize>, Option<String>), Json> {
    let Some(name) = request.get("field").and_then(Json::as_str) else {
        return Ok((None, None));
    };
    let names = session.element_names(node, port).map_err(failure)?;
    if let Some(idx) = names.iter().position(|n| n == name) {
        return Ok((Some(idx), Some(name.to_owned())));
    }
    // Convenience RGBA color aliases for `Vec4` / `Image` and RGB for `Vec3`.
    let is_vec4 = names.len() == 4
        && names[0] == "x"
        && names[1] == "y"
        && names[2] == "z"
        && names[3] == "w";
    let is_vec3 = names.len() == 3 && names[0] == "x" && names[1] == "y" && names[2] == "z";
    if is_vec4 || is_vec3 {
        let alias = match name {
            "r" => Some(0),
            "g" => Some(1),
            "b" => Some(2),
            "a" if is_vec4 => Some(3),
            _ => None,
        };
        if let Some(idx) = alias {
            return Ok((Some(idx), Some(name.to_owned())));
        }
    }
    let display: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    if display.is_empty() {
        return Err(failure(format!(
            "`{node}.{port}` is a single scalar and has no named subfield `{name}`; omit `field`"
        )));
    }
    let near = entelechy_language::nearest(name, display.iter().copied());
    Err(failure(format!(
        "`{name}` is not a field of `{node}.{port}` (fields: {}){}",
        display.join(", "),
        entelechy_language::suggestion(near)
    )))
}

/// Parses optional `wrt` list into `(Vec<GradTarget>, Vec<String>)` response keys.
fn parse_wrt(session: &Session, request: &Request) -> Result<(Vec<GradTarget>, Vec<String>), Json> {
    let graph = session
        .graph()
        .ok_or_else(|| failure("no scene is loaded"))?;
    let mut targets = Vec::new();
    let mut keys = Vec::new();

    let Some(list) = request.get("wrt").and_then(Json::as_array) else {
        // Default: every scene `param` containing at least one floating-point scalar.
        for param in &graph.params {
            let is_float = param
                .default
                .scalars()
                .iter()
                .any(|s| matches!(s, Scalar::Float | Scalar::Double));
            if is_float {
                targets.push(GradTarget::GraphParam(param.name.clone()));
                keys.push(param.name.clone());
            }
        }
        if targets.is_empty() {
            return Err(failure(
                "this scene has no differentiable `param`s; pass `wrt` naming `node_param:<node>.<param>`, `node:<node>`, or `input:<name>`",
            ));
        }
        return Ok((targets, keys));
    };

    if list.is_empty() {
        return Err(failure("`wrt` must name at least one target"));
    }

    let param_names: Vec<&str> = graph.params.iter().map(|p| p.name.as_str()).collect();
    for entry in list {
        let Some(raw) = entry.as_str() else {
            return Err(failure("each `wrt` entry must be a string"));
        };
        let (target, key) = if let Some(name) = raw.strip_prefix("param:") {
            validate_graph_param(name, &param_names)?;
            (GradTarget::GraphParam(name.to_owned()), name.to_owned())
        } else if let Some(rest) = raw.strip_prefix("node_param:") {
            let Some((node_id, param_name)) = entelechy_graph::split_port(rest) else {
                return Err(failure(format!(
                    "`{raw}` must have the form `node_param:<node>.<param>`"
                )));
            };
            validate_node_param(session, graph, &node_id.0, &param_name)?;
            let key = format!("{}.{param_name}", node_id.0);
            (
                GradTarget::NodeParam {
                    node: node_id,
                    param: param_name,
                },
                key,
            )
        } else if let Some(rest) = raw.strip_prefix("node:") {
            let (node_id, port_name) = if graph.nodes.iter().any(|n| n.id.0 == rest) {
                (NodeId(rest.to_owned().into()), "result".to_owned())
            } else if let Some((id, port)) = entelechy_graph::split_port(rest) {
                (id, port)
            } else {
                (NodeId(rest.to_owned().into()), "result".to_owned())
            };
            validate_node_port(session, graph, &node_id.0, &port_name)?;
            let key = format!("node:{}.{port_name}", node_id.0);
            (
                GradTarget::NodeOutput {
                    node: node_id,
                    port: port_name,
                },
                key,
            )
        } else if let Some(name) = raw.strip_prefix("input:") {
            validate_external_input(session, name)?;
            (
                GradTarget::External(name.to_owned()),
                format!("input:{name}"),
            )
        } else if raw.contains(':') {
            return Err(failure(format!(
                "unknown `wrt` target `{raw}`; use `<param>`, `param:<name>`, `node_param:<node>.<param>`, `node:<node>[.<port>]`, or `input:<name>`"
            )));
        } else if param_names.contains(&raw) {
            (GradTarget::GraphParam(raw.to_owned()), raw.to_owned())
        } else if graph.nodes.iter().any(|n| n.id.0 == raw) {
            return Err(failure(format!(
                "`{raw}` is a node, not a graph `param`; pass `node:{raw}` to differentiate with respect to its output"
            )));
        } else if session.external(raw).is_some() {
            return Err(failure(format!(
                "`{raw}` is a scene input, not a graph `param`; pass `input:{raw}` to differentiate with respect to it"
            )));
        } else {
            let near = entelechy_language::nearest(raw, param_names.iter().copied());
            return Err(failure(format!(
                "`{raw}` is not a `param` of this scene{}; pass `node:<node>` or `input:<name>` for Fields",
                entelechy_language::suggestion(near)
            )));
        };

        if !targets.contains(&target) {
            targets.push(target);
            keys.push(key);
        }
    }

    Ok((targets, keys))
}

fn validate_graph_param(name: &str, known: &[&str]) -> Result<(), Json> {
    if known.contains(&name) {
        return Ok(());
    }
    let near = entelechy_language::nearest(name, known.iter().copied());
    Err(failure(format!(
        "`{name}` is not a `param` of this scene{}",
        entelechy_language::suggestion(near)
    )))
}

fn validate_node_param(
    session: &Session,
    graph: &entelechy_graph::Graph,
    node_name: &str,
    param_name: &str,
) -> Result<(), Json> {
    let Some(node) = graph.nodes.iter().find(|n| n.id.0 == node_name) else {
        return Err(unknown_node(graph, node_name));
    };
    let Some(version) = session.runtime().kernel(&node.kernel) else {
        return Err(failure(format!(
            "node `{node_name}` references missing kernel `{}`",
            node.kernel
        )));
    };
    let known: Vec<&str> = version
        .manifest()
        .params
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    if known.contains(&param_name) {
        return Ok(());
    }
    let near = entelechy_language::nearest(param_name, known.iter().copied());
    Err(failure(format!(
        "node `{node_name}` has no parameter `{param_name}`{}",
        entelechy_language::suggestion(near)
    )))
}

fn validate_node_port(
    session: &Session,
    graph: &entelechy_graph::Graph,
    node_name: &str,
    port_name: &str,
) -> Result<(), Json> {
    let Some(node) = graph.nodes.iter().find(|n| n.id.0 == node_name) else {
        return Err(unknown_node(graph, node_name));
    };
    if let Some(adj) = graph.adjoint(&node.id) {
        let known: Vec<&str> = adj.targets.iter().map(String::as_str).collect();
        if known.contains(&port_name) {
            return Ok(());
        }
        let near = entelechy_language::nearest(port_name, known.iter().copied());
        return Err(failure(format!(
            "grad node `{node_name}` has no output port `{port_name}`{}",
            entelechy_language::suggestion(near)
        )));
    }
    let Some(version) = session.runtime().kernel(&node.kernel) else {
        return Err(failure(format!(
            "node `{node_name}` references missing kernel `{}`",
            node.kernel
        )));
    };
    let known: Vec<&str> = version
        .manifest()
        .outputs
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    if known.contains(&port_name) {
        return Ok(());
    }
    let near = entelechy_language::nearest(port_name, known.iter().copied());
    Err(failure(format!(
        "node `{node_name}` has no output port `{port_name}`{}",
        entelechy_language::suggestion(near)
    )))
}

fn validate_external_input(session: &Session, name: &str) -> Result<(), Json> {
    if session.external(name).is_some() {
        return Ok(());
    }
    let known = session.input_names();
    let near = entelechy_language::nearest(name, known.iter().map(String::as_str));
    Err(failure(format!(
        "`{name}` is not a loaded input of this scene{}",
        entelechy_language::suggestion(near)
    )))
}

#[derive(Clone, Copy)]
enum FieldView<'a> {
    Format(&'a str),
    Values(u64, u64),
}

fn parse_field_view<'a>(request: &'a Request<'a>) -> Result<FieldView<'a>, Json> {
    let format = request.get("format").and_then(Json::as_str);
    let from = request.get("from").and_then(Json::as_u64);
    let count = request.get("count").and_then(Json::as_u64);
    if from.is_some() || count.is_some() {
        if format.is_some() {
            return Err(failure(
                "`from` and `count` answer numbers, `format` the whole Field; name one",
            ));
        }
        return Ok(FieldView::Values(from.unwrap_or(0), count.unwrap_or(1)));
    }
    Ok(FieldView::Format(format.unwrap_or("summary")))
}

#[allow(clippy::too_many_arguments)]
fn format_gradients(
    session: &mut Session,
    grads: &entelechy_session::GraphGradients,
    targets: &[GradTarget],
    keys: &[String],
    seed_node: &NodeId,
    seed_port: &str,
    output_name: Option<&str>,
    at: Option<[u32; 3]>,
    field_name: Option<&str>,
    weight: f64,
    field_view: FieldView<'_>,
) -> Result<Json, Json> {
    let mut params_obj = Map::new();
    let mut fields_obj = Map::new();

    for (target, key) in targets.iter().zip(keys) {
        match target {
            GradTarget::GraphParam(_) | GradTarget::NodeParam { .. } => {
                if let Some(val) = grads.params.get(target) {
                    params_obj.insert(key.clone(), value_json(val));
                }
            }
            GradTarget::NodeOutput { node, port } => {
                if let Some(&handle) = grads.fields.get(target) {
                    let names = session.element_names(node, port).ok();
                    let formatted = format_field_grad(session, handle, names, field_view)?;
                    fields_obj.insert(key.clone(), formatted);
                }
            }
            GradTarget::External(name) => {
                if let Some(&handle) = grads.fields.get(target) {
                    let names = session.input_element_names(name).ok();
                    let formatted = format_field_grad(session, handle, names, field_view)?;
                    fields_obj.insert(key.clone(), formatted);
                }
            }
        }
    }

    let nodes_differentiated: Vec<String> = grads
        .nodes_differentiated
        .iter()
        .map(|id| id.0.to_string())
        .collect();

    let mut seed_meta = json!({
        "node": &*seed_node.0,
        "port": seed_port,
        "weight": weight,
    });
    if let Some(out) = output_name {
        seed_meta["output"] = json!(out);
    }
    if let Some(coord) = at {
        seed_meta["at"] = json!(coord);
    }
    if let Some(fname) = field_name {
        seed_meta["field"] = json!(fname);
    }

    let mut answer = json!({
        "value": grads.value,
        "seed": seed_meta,
        "steps": grads.steps,
        "checkpoints": grads.checkpoints,
        "recomputations": grads.recomputations,
        "nodes_differentiated": nodes_differentiated,
        "params": Json::Object(params_obj),
        "fields": Json::Object(fields_obj),
    });
    if let Some(v) = grads.value
        && !v.is_finite()
    {
        answer["nonfinite"] = json!(true);
    }
    Ok(answer)
}

fn format_field_grad(
    session: &mut Session,
    handle: Handle,
    element_names: Option<Vec<String>>,
    view: FieldView<'_>,
) -> Result<Json, Json> {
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
    if let Some(names) = element_names
        && names.len() > 1
    {
        described["fields"] = json!(names);
    }
    match view {
        FieldView::Values(from, count) => values(session, handle, described, (from, count)),
        FieldView::Format("summary") => summary(session, handle, described),
        FieldView::Format(format @ ("words" | "field")) => {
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
        FieldView::Format(other) => Err(failure(format!(
            "unsupported `grad` format `{other}`; use `summary`, `words`, or `field`"
        ))),
    }
}
