//! Observations that leave computation unchanged: a saved output, a
//! pixel, an element's field, an element trace, an exported picture.
//!
//! Each observation receives only the parts it reads (the Graph, the
//! evaluator's cache, the runtime), never the session, so it cannot
//! reach the ledger, the inputs or the scene's documents.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use entelechy_graph::{Evaluator, Graph, Node, NodeId};
use entelechy_kernel::{Context, Handle, KernelVersion, Runtime, Validated, Value};

use crate::SessionError;
use crate::summary::ElementIndex;

/// A vector component by letter (`xyzw` or `rgba`): its word and type.
fn component_of(ty: entelechy_ir::Type, name: &str) -> Option<(usize, entelechy_ir::Type)> {
    use entelechy_ir::Type;
    let (lanes, element) = match ty {
        Type::Vec2 => (2, Type::Float),
        Type::Vec3 => (3, Type::Float),
        Type::Vec4 => (4, Type::Float),
        Type::IVec2 => (2, Type::Int),
        Type::IVec3 => (3, Type::Int),
        Type::IVec4 => (4, Type::Int),
        _ => return None,
    };
    let at = ["xyzw", "rgba"]
        .iter()
        .find_map(|alphabet| alphabet.find(name))?;
    (name.len() == 1 && at < lanes).then_some((at, element))
}

/// What an observation target names: a node's output port (`node.port`)
/// or a scene-level graph `input` (`name`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FieldTarget {
    /// A node's output port (`node.port`, or `place.node.port` for a placed graph).
    Port {
        /// The producing node.
        node: String,
        /// The output port.
        port: String,
    },
    /// A scene-level graph `input` (no dot).
    Input(String),
}

impl std::fmt::Display for FieldTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Port { node, port } => write!(f, "{node}.{port}"),
            Self::Input(name) => f.write_str(name),
        }
    }
}

/// Parses `node.port` (cut at the last dot) or a bare graph `input` name.
pub fn parse_field_target(text: &str) -> Result<FieldTarget, String> {
    if let Some((node, port)) = entelechy_graph::split_port(text) {
        return Ok(FieldTarget::Port {
            node: node.0.to_string(),
            port,
        });
    }
    if !text.is_empty() && !text.contains('.') {
        return Ok(FieldTarget::Input(text.to_owned()));
    }
    Err("name `node.port` or a scene `input`".to_string())
}

/// Parses `target[index].field.field` where `target` is `node.port` or a
/// bare graph `input` name and `index` is `i`, `x, y`, or `x, y, z`.
pub fn parse_field_target_index(
    text: &str,
) -> Result<(FieldTarget, ElementIndex, Vec<String>), String> {
    let (head, rest) = text
        .split_once('[')
        .ok_or_else(|| "name an element as `node.port[index]` or `input[index]`".to_string())?;
    let (index, tail) = rest
        .split_once(']')
        .ok_or_else(|| "name an element as `node.port[index]` or `input[index]`".to_string())?;
    let target = parse_field_target(head)?;
    let element = ElementIndex::parse(index)?;
    let path: Vec<String> = tail
        .split('.')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    Ok((target, element, path))
}

/// Parses `node.port[index].field.field` (where `index` is `i`, `x, y`, or
/// `x, y, z`) into node, port, element coordinate and field path.
pub fn parse_target_index(
    text: &str,
) -> Result<(String, String, ElementIndex, Vec<String>), String> {
    let (target, element, path) = parse_field_target_index(text)?;
    match target {
        FieldTarget::Port { node, port } => Ok((node, port, element, path)),
        FieldTarget::Input(_) => Err("name `node.port`".to_string()),
    }
}

/// Parses `node.port[index].field.field` with a flat element index into node,
/// port, element index and field path.
pub fn parse_target(text: &str) -> Result<(String, String, u32, Vec<String>), String> {
    let (node, port, index, path) = parse_target_index(text)?;
    match index {
        ElementIndex::Flat(i) => Ok((node, port, i, path)),
        other => Err(format!("expected a flat element index, found `[{other}]`")),
    }
}

/// Why a node's output has no value: the name is a placed graph without
/// that output, no node, a node folded into its reader, or one that has
/// not run since it was placed.
pub(crate) fn why_no_value(
    graph: Option<&Graph>,
    evaluator: &Evaluator,
    failing: Option<&str>,
    node: &NodeId,
    port: &str,
) -> String {
    let Some(graph) = graph else {
        return format!("`{node}.{port}` has no value; no scene is loaded");
    };
    let named: Vec<&str> = graph
        .nodes
        .iter()
        .map(|n| n.id.0.as_str())
        .filter(|id| {
            id.starts_with(&format!("{node}."))
                || id.starts_with(&format!("{node}/"))
                || id.split('/').next() == Some(node.0.as_str())
        })
        .collect();
    if !graph.nodes.iter().any(|n| n.id == *node) {
        if let Some(last) = named.last() {
            return format!(
                "`{node}` is not a node: it is placed as {} of them, the last `{last}`, which is what a `--save` names (or give the scene an `output`)",
                named.len()
            );
        }
        return format!("`{node}` is not a node of this scene");
    }
    // A frame runs what something reads; a node nothing reads has no value
    // until it is pinned.
    if !graph
        .read_through(evaluator.pins().iter().cloned())
        .contains(node)
    {
        return format!(
            "nothing reads node `{node}` (no output, state or pin reaches it), so a frame does not run it; pin it and evaluate again"
        );
    }
    match evaluator.fused_into(node) {
        Some(reader) => format!(
            "node `{node}` runs fused into `{reader}` and keeps no `{port}` of its own; pin it and evaluate again"
        ),
        // A frame that fails keeps nothing: the failure is why.
        None => match failing {
            Some(failure) => format!(
                "node `{node}` has no `{port}` yet: it has not run since it was placed, and the last evaluation failed: {failure}"
            ),
            None => format!(
                "node `{node}` has no `{port}` yet: it has not run since it was placed; evaluate"
            ),
        },
    }
}

/// Encodes a node's evaluated output into the format `path`'s extension names,
/// without writing to disk; see [`save`] and [`crate::Session::encode_node`].
pub(crate) fn encode(
    graph: Option<&Graph>,
    evaluator: &Evaluator,
    runtime: &mut Runtime,
    node: &NodeId,
    port: &str,
    path: &Path,
) -> Result<Vec<u8>, String> {
    // A placed graph's output, or a scene output, stands for the node
    // that gives it.
    let (node, port) = graph
        .and_then(|graph| graph.producer(node, port))
        .unwrap_or_else(|| (node.clone(), port.to_owned()));
    let (node, port) = (&node, port.as_str());
    let Some(handle) = evaluator.cached(node, port) else {
        return Err(why_no_value(graph, evaluator, None, node, port));
    };
    // A data table names its columns by the numbers of the element.
    let names = if entelechy_formats::table::is_table(&entelechy_formats::extension(path)) {
        Some(element_names(graph, runtime, (node, port))?)
    } else {
        None
    };
    encode_handle(runtime, handle, path, names.as_deref()).map_err(|why| match why {
        Written::Unfit(what) => format!("`{node}.{port}` is {what}; save it as .field"),
        other => other.to_string(),
    })
}

/// Encodes a loaded scene input into the format `path`'s extension names,
/// without writing to disk; see [`crate::Session::encode_input`].
pub(crate) fn encode_input(
    graph: Option<&Graph>,
    runtime: &mut Runtime,
    handle: Handle,
    name: &str,
    path: &Path,
) -> Result<Vec<u8>, String> {
    let names = if entelechy_formats::table::is_table(&entelechy_formats::extension(path)) {
        Some(input_element_names(graph, runtime, handle, name)?)
    } else {
        None
    };
    encode_handle(runtime, handle, path, names.as_deref()).map_err(|why| match why {
        Written::Unfit(what) => format!("`{name}` is {what}; save it as .field"),
        other => other.to_string(),
    })
}

/// Writes a node's output as a file; see [`crate::Session::save`].
pub(crate) fn save(
    store: &dyn crate::Store,
    graph: Option<&Graph>,
    evaluator: &Evaluator,
    runtime: &mut Runtime,
    node: &NodeId,
    port: &str,
    path: &Path,
) -> Result<(), String> {
    let bytes = encode(graph, evaluator, runtime, node, port, path)?;
    store
        .write(path, &bytes)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Why a Field was not written to a file.
pub(crate) enum Written {
    /// Reading the Field back from the device failed.
    Observe(String),
    /// The file's extension names no format, or a table cannot be made.
    Encode(entelechy_formats::EncodeError),
    /// The Field does not fit the format the extension names.
    Unfit(&'static str),
    /// The store refused it.
    Io(std::path::PathBuf, std::io::Error),
}

impl std::fmt::Display for Written {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Observe(why) => f.write_str(why),
            Self::Encode(why) => write!(f, "{why}"),
            Self::Unfit(what) => write!(f, "it is {what}"),
            Self::Io(path, e) => write!(f, "{}: {e}", path.display()),
        }
    }
}

/// Materializes a Field and encodes it into the format `path`'s extension
/// names; `names` names a data table's columns.
pub(crate) fn encode_handle(
    runtime: &mut Runtime,
    handle: Handle,
    path: &Path,
    names: Option<&[String]>,
) -> Result<Vec<u8>, Written> {
    runtime
        .materialize(handle)
        .map_err(|e| Written::Observe(e.to_string()))?;
    let data = runtime
        .host()
        .data(handle)
        .map_err(|e| Written::Observe(e.to_string()))?;
    entelechy_formats::encode(data, &entelechy_formats::extension(path), None, names).map_err(
        |why| match why {
            entelechy_formats::EncodeError::Unfit(what) => Written::Unfit(what),
            other => Written::Encode(other),
        },
    )
}

/// Materializes a Field and writes it to `path` in the format its
/// extension names, through `store`: the session's one Field-to-file
/// path, for `save` and `export`; `names` names a data table's columns.
pub(crate) fn write(
    store: &dyn crate::Store,
    runtime: &mut Runtime,
    handle: Handle,
    path: &Path,
    names: Option<&[String]>,
) -> Result<(), Written> {
    let bytes = encode_handle(runtime, handle, path, names)?;
    store
        .write(path, &bytes)
        .map_err(|e| Written::Io(path.to_path_buf(), e))
}

/// How many elements a node's output holds; see
/// [`crate::Session::element_count`].
pub(crate) fn element_count(
    evaluator: &Evaluator,
    runtime: &Runtime,
    node: &NodeId,
    port: &str,
) -> Result<usize, String> {
    let handle = evaluator
        .cached(node, port)
        .ok_or_else(|| "the node has no materialized output; is it wired?".to_string())?;
    runtime
        .host()
        .domain(handle)
        .map(|domain| domain.count())
        .map_err(|e| e.to_string())
}

/// The node and Kernel version a trace runs; a trace requires a scene
/// node whose published Kernel has a module (not a native operation).
pub(crate) fn trace_target(
    graph: Option<&Graph>,
    runtime: &Runtime,
    node: &NodeId,
) -> Result<(Node, Arc<KernelVersion>), String> {
    let graph = graph.ok_or("no scene is loaded")?;
    let target = graph
        .nodes
        .iter()
        .find(|n| &n.id == node)
        .ok_or_else(|| format!("no node named `{node}`"))?
        .clone();
    let version = runtime
        .kernel(&target.kernel)
        .ok_or_else(|| format!("`{}` is not published", target.kernel))?;
    if version.module().is_none() {
        return Err(format!(
            "`{}` is a native operation; there is nothing to trace",
            target.kernel
        ));
    }
    Ok((target, version))
}

/// The nodes whose Fields a trace of `target` reads and so keeps.
pub(crate) fn trace_sources(target: &Node) -> Vec<NodeId> {
    let mut sources = Vec::new();
    for binding in target.inputs.values() {
        let read = match binding {
            entelechy_graph::Binding::Now(source) => vec![source],
            entelechy_graph::Binding::Previous {
                source, initial, ..
            } => vec![source, initial],
        };
        for source in read {
            if let entelechy_graph::Source::Node { node, .. } = source {
                sources.push(node.clone());
            }
        }
    }
    sources.sort();
    sources.dedup();
    sources
}

/// Runs element `at` of `target` on the interpreter with the current
/// invocation, and gives the module it ran, which the trace's types
/// name structs of. `written` is the owning document's unoptimized
/// module; without it the running module is traced.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_element(
    graph: &Graph,
    evaluator: &Evaluator,
    runtime: &mut Runtime,
    inputs: &BTreeMap<String, Handle>,
    params: &BTreeMap<String, Value>,
    written: Option<&Validated>,
    (target, version): (&Node, &Arc<KernelVersion>),
    context: &Context,
    at: [u32; 3],
) -> Result<(entelechy_cpu::Trace, Validated), String> {
    let invocation = evaluator
        .invocation(graph, target, version, runtime, inputs, context, params)
        .map_err(|error| error.to_string())?;
    for handle in &invocation.inputs {
        runtime
            .materialize(*handle)
            .map_err(|error| error.to_string())?;
    }
    // Unoptimized, so the trace keeps the source's calls and `let`s.
    let module = written.unwrap_or_else(|| version.module().expect("a traced Kernel has a module"));
    // Work-accounted, as a backend runs it.
    let (module, renumbering) =
        entelechy_ir::account_renumbered(module).map_err(|error| error.to_string())?;
    // Only the required capabilities the session grants.
    let granted: entelechy_kernel::Capabilities = module
        .manifest
        .requires
        .iter()
        .filter(|capability| runtime.grants().contains(*capability))
        .collect();
    let mut scope = entelechy_kernel::Scope::new(runtime.host_mut(), granted);
    let mut trace = entelechy_cpu::trace(&module, &invocation, &mut scope, at)
        .map_err(|error| error.to_string())?;
    // A failure names its values as the written module numbers them.
    if let Some(fault) = &mut trace.fault {
        let function = fault
            .function
            .as_ref()
            .and_then(|name| module.functions.iter().position(|f| &f.name == name));
        fault.value = fault
            .value
            .and_then(|value| renumbering.given(function, value));
        fault.entry_value = fault
            .entry_value
            .and_then(|value| renumbering.given(None, value));
    }
    Ok((trace, module))
}

/// Where a field of a node's output element is: its type, the word it
/// starts at in the element, how many words it is, and the struct table
/// its Kernel names its fields by.
struct Located {
    ty: entelechy_ir::Type,
    offset: usize,
    words: usize,
    structs: Vec<entelechy_ir::StructDef>,
}

fn locate_in(
    mut ty: entelechy_ir::Type,
    structs: Vec<entelechy_ir::StructDef>,
    path: &[String],
    describe_unnamed: &str,
) -> Result<Located, String> {
    use entelechy_ir::Type;
    let mut offset = 0usize;
    let words_of = |ty: Type| entelechy_ir::schema_of(ty, &structs).map_or(1, |s| s.value_words());
    for field in path {
        if let Some((component, element)) = component_of(ty, field) {
            offset += component;
            ty = element;
            continue;
        }
        let Type::Struct(id) = ty else {
            return Err(format!(
                "`{field}` names a field or a component, but the value is a {ty}"
            ));
        };
        let def = structs
            .get(id as usize)
            .ok_or_else(|| describe_unnamed.to_owned())?;
        let mut found = None;
        for f in &def.fields {
            if &f.name == field {
                found = Some(f.ty);
                break;
            }
            offset += words_of(f.ty);
        }
        ty = found.ok_or_else(|| {
            // An array's elements are its fields, named by their index.
            let hint = field
                .split_once('[')
                .filter(|(_, rest)| rest.ends_with(']'))
                .map(|(name, rest)| {
                    format!(
                        "; an array's element is named by its index: `{name}.{}`",
                        &rest[..rest.len() - 1]
                    )
                })
                .unwrap_or_default();
            format!("struct `{}` has no field `{field}`{hint}", def.name)
        })?;
    }
    let words = words_of(ty);
    Ok(Located {
        ty,
        offset,
        words,
        structs,
    })
}

fn locate(
    graph: Option<&Graph>,
    runtime: &Runtime,
    (node, port): (&NodeId, &str),
    path: &[String],
) -> Result<Located, String> {
    let found = graph
        .and_then(|graph| graph.nodes.iter().find(|n| &n.id == node))
        .ok_or_else(|| format!("no node `{node}` in the scene"))?;
    // A `grad` node's output port carries the exact element layout of its target.
    if let Some(g) = graph
        && g.adjoint(&found.id).is_some()
    {
        let target = Graph::adjoint_target(found, port)
            .ok_or_else(|| format!("grad node `{node}` has no output `{port}`"))?;
        return match target {
            entelechy_graph::Source::Node {
                node: up,
                port: up_port,
            } => locate(graph, runtime, (up, up_port), path),
            entelechy_graph::Source::External(name) => {
                // Find any Kernel reading this external for its element type.
                for reader in &g.nodes {
                    if g.adjoint(&reader.id).is_some() {
                        continue;
                    }
                    let Some(ver) = runtime.kernel(&reader.kernel) else {
                        continue;
                    };
                    for in_port in &ver.manifest().inputs {
                        if let Some(entelechy_graph::Binding::Now(
                            entelechy_graph::Source::External(ext),
                        )) = reader.inputs.get(&in_port.name)
                            && ext == name
                        {
                            let structs: Vec<entelechy_ir::StructDef> =
                                match (ver.module(), ver.native()) {
                                    (Some(m), _) => m.structs.clone(),
                                    (None, Some(op)) => op.structs(),
                                    (None, None) => Vec::new(),
                                };
                            return locate_in(
                                in_port.element(),
                                structs,
                                path,
                                &format!("`{node}.{port}` does not name the fields of `{name}`"),
                            );
                        }
                    }
                }
                Err(format!(
                    "cannot determine element layout of external `{name}`"
                ))
            }
        };
    }
    let kernel = found.kernel.clone();
    let version = runtime
        .kernel(&kernel)
        .ok_or_else(|| format!("`{kernel}` is not published"))?;
    let output = version
        .manifest()
        .outputs
        .iter()
        .find(|o| o.name == port)
        .ok_or_else(|| format!("`{kernel}` has no output `{port}`"))?;
    // Struct table: the module's, or a native operation's own.
    let structs: Vec<entelechy_ir::StructDef> = match (version.module(), version.native()) {
        (Some(module), _) => module.structs.clone(),
        (None, Some(op)) => op.structs(),
        (None, None) => Vec::new(),
    };
    locate_in(
        output.element(),
        structs,
        path,
        &format!("`{kernel}` does not name the fields of its `{port}`"),
    )
}

/// Converts a Host scalar layout into an IR element type (and synthetic
/// struct table when an element has more than 4 or mixed scalars and no
/// reading Kernel gives its fields names).
fn type_from_schema(
    schema: &entelechy_kernel::Schema,
    name: &str,
) -> (entelechy_ir::Type, Vec<entelechy_ir::StructDef>) {
    use entelechy_ir::{Field, StructDef, Type};
    use entelechy_kernel::Scalar;
    let scalar_ty = |s: Scalar| match s {
        Scalar::Float => Type::Float,
        Scalar::Double => Type::Double,
        Scalar::Int => Type::Int,
        Scalar::Long => Type::Long,
        Scalar::Bool => Type::Bool,
    };
    let scalars = schema.scalars();
    match scalars {
        [s] => (scalar_ty(*s), Vec::new()),
        [Scalar::Float, Scalar::Float] => (Type::Vec2, Vec::new()),
        [Scalar::Float, Scalar::Float, Scalar::Float] => (Type::Vec3, Vec::new()),
        [Scalar::Float, Scalar::Float, Scalar::Float, Scalar::Float] => (Type::Vec4, Vec::new()),
        [Scalar::Int, Scalar::Int] => (Type::IVec2, Vec::new()),
        [Scalar::Int, Scalar::Int, Scalar::Int] => (Type::IVec3, Vec::new()),
        [Scalar::Int, Scalar::Int, Scalar::Int, Scalar::Int] => (Type::IVec4, Vec::new()),
        many => {
            let fields = many
                .iter()
                .enumerate()
                .map(|(i, s)| Field {
                    name: format!("_{i}"),
                    ty: scalar_ty(*s),
                })
                .collect();
            (
                Type::Struct(0),
                vec![StructDef {
                    name: name.to_owned(),
                    fields,
                    element: None,
                }],
            )
        }
    }
}

/// Finds the element type and struct table for scene input `name` from the
/// first Kernel reading it whose input schema matches the loaded Field; falls
/// back to the Host schema when no node reads the input.
fn input_type_and_structs(
    graph: Option<&Graph>,
    runtime: &Runtime,
    handle: Handle,
    name: &str,
) -> Result<(entelechy_ir::Type, Vec<entelechy_ir::StructDef>), String> {
    let host_schema = runtime
        .host()
        .schema(handle)
        .map_err(|e| e.to_string())?
        .clone();
    let mut fallback: Option<(entelechy_ir::Type, Vec<entelechy_ir::StructDef>)> = None;
    if let Some(graph) = graph {
        for node in &graph.nodes {
            let Some(version) = runtime.kernel(&node.kernel) else {
                continue;
            };
            let structs: Vec<entelechy_ir::StructDef> = match (version.module(), version.native()) {
                (Some(module), _) => module.structs.clone(),
                (None, Some(op)) => op.structs(),
                (None, None) => Vec::new(),
            };
            for (port, binding) in &node.inputs {
                let reads = match binding {
                    entelechy_graph::Binding::Now(source) => {
                        matches!(source, entelechy_graph::Source::External(n) if n == name)
                    }
                    entelechy_graph::Binding::Previous {
                        source, initial, ..
                    } => {
                        matches!(source, entelechy_graph::Source::External(n) if n == name)
                            || matches!(initial, entelechy_graph::Source::External(n) if n == name)
                    }
                };
                if !reads {
                    continue;
                }
                let Some(input) = version.manifest().inputs.iter().find(|i| &i.name == port) else {
                    continue;
                };
                let ty = input.element();
                let matches_schema = entelechy_ir::schema_of(ty, &structs)
                    .is_some_and(|s| s.scalars() == host_schema.scalars());
                if !matches_schema {
                    continue;
                }
                if matches!(ty, entelechy_ir::Type::Struct(_)) {
                    return Ok((ty, structs));
                }
                if fallback.is_none() {
                    fallback = Some((ty, structs.clone()));
                }
            }
        }
    }
    Ok(fallback.unwrap_or_else(|| type_from_schema(&host_schema, name)))
}

fn locate_input(
    graph: Option<&Graph>,
    runtime: &Runtime,
    handle: Handle,
    name: &str,
    path: &[String],
) -> Result<Located, String> {
    let (ty, structs) = input_type_and_structs(graph, runtime, handle, name)?;
    locate_in(
        ty,
        structs,
        path,
        &format!("input `{name}` does not name its fields"),
    )
}

/// One element field of a node's output; see
/// [`crate::Session::element_field_at`].
pub(crate) fn element_field_at(
    graph: Option<&Graph>,
    evaluator: &Evaluator,
    runtime: &mut Runtime,
    (node, port): (&NodeId, &str),
    index: ElementIndex,
    path: &[String],
) -> Result<(entelechy_ir::Type, Vec<u32>), String> {
    let at = locate(graph, runtime, (node, port), path)?;
    let handle = evaluator
        .cached(node, port)
        .ok_or_else(|| "the node has no materialized output; is it wired?".to_string())?;
    let domain = runtime.host().domain(handle).map_err(|e| e.to_string())?;
    let flat = index.to_flat(domain)?;
    runtime.materialize(handle).map_err(|e| e.to_string())?;
    let element = runtime
        .host()
        .element(handle, flat)
        .map_err(|e| e.to_string())?;
    Ok((at.ty, element[at.offset..at.offset + at.words].to_vec()))
}

/// The fields of a struct a path names in a node's output element, in
/// order; none for a value that is not a struct. See
/// [`crate::Session::element_fields`].
pub(crate) fn element_fields(
    graph: Option<&Graph>,
    runtime: &Runtime,
    (node, port): (&NodeId, &str),
    path: &[String],
) -> Result<Vec<String>, String> {
    let at = locate(graph, runtime, (node, port), path)?;
    Ok(match at.ty {
        entelechy_ir::Type::Struct(id) => at
            .structs
            .get(id as usize)
            .map(|def| def.fields.iter().map(|f| f.name.clone()).collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    })
}

/// The name of each number in an element of a node's output, in the
/// order a read gives them; see [`crate::Session::element_names`].
pub(crate) fn element_names(
    graph: Option<&Graph>,
    runtime: &Runtime,
    (node, port): (&NodeId, &str),
) -> Result<Vec<String>, String> {
    let at = locate(graph, runtime, (node, port), &[])?;
    entelechy_ir::number_names(at.ty, &at.structs)
        .ok_or_else(|| format!("`{node}.{port}` holds a struct its Kernel does not describe"))
}

/// One element field of a loaded scene input; see
/// [`crate::Session::input_element_field_at`].
pub(crate) fn input_element_field_at(
    graph: Option<&Graph>,
    runtime: &mut Runtime,
    handle: Handle,
    name: &str,
    index: ElementIndex,
    path: &[String],
) -> Result<(entelechy_ir::Type, Vec<u32>), String> {
    let at = locate_input(graph, runtime, handle, name, path)?;
    let domain = runtime.host().domain(handle).map_err(|e| e.to_string())?;
    let flat = index.to_flat(domain)?;
    runtime.materialize(handle).map_err(|e| e.to_string())?;
    let element = runtime
        .host()
        .element(handle, flat)
        .map_err(|e| e.to_string())?;
    Ok((at.ty, element[at.offset..at.offset + at.words].to_vec()))
}

/// The fields of a struct a path names in a loaded scene input's element, in
/// order; none for a value that is not a struct.
pub(crate) fn input_element_fields(
    graph: Option<&Graph>,
    runtime: &Runtime,
    handle: Handle,
    name: &str,
    path: &[String],
) -> Result<Vec<String>, String> {
    let at = locate_input(graph, runtime, handle, name, path)?;
    Ok(match at.ty {
        entelechy_ir::Type::Struct(id) => at
            .structs
            .get(id as usize)
            .map(|def| def.fields.iter().map(|f| f.name.clone()).collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    })
}

/// The name of each number in an element of a loaded scene input, in the
/// order a read gives them; see [`crate::Session::input_element_names`].
pub(crate) fn input_element_names(
    graph: Option<&Graph>,
    runtime: &Runtime,
    handle: Handle,
    name: &str,
) -> Result<Vec<String>, String> {
    let at = locate_input(graph, runtime, handle, name, &[])?;
    entelechy_ir::number_names(at.ty, &at.structs)
        .ok_or_else(|| format!("input `{name}` holds a struct its Kernel does not describe"))
}

/// How many elements a loaded scene input holds.
pub(crate) fn input_element_count(runtime: &Runtime, handle: Handle) -> Result<usize, String> {
    runtime
        .host()
        .domain(handle)
        .map(|domain| domain.count())
        .map_err(|e| e.to_string())
}

/// One pixel of a cached image; see [`crate::Session::read_pixel`].
pub(crate) fn read_pixel(
    runtime: &mut Runtime,
    image: Handle,
    x: u32,
    y: u32,
) -> Result<entelechy_kernel::Pixel, SessionError> {
    // Reads four words of the materialized Field; the picture is not
    // copied.
    runtime
        .materialize(image)
        .map_err(|e| SessionError::Observe(e.to_string()))?;
    let host = runtime.host();
    let domain = host.domain(image).map_err(SessionError::Host)?;
    if !host.schema(image).map_err(SessionError::Host)?.is_pixel() {
        return Err(SessionError::Observe(
            "the output is not a picture".to_owned(),
        ));
    }
    let (width, height) = (domain.width(), domain.height() * domain.depth());
    if x >= width || y >= height {
        return Err(SessionError::Host(
            entelechy_kernel::HostError::OutOfBounds {
                x,
                y,
                width,
                height,
            },
        ));
    }
    let words = host
        .element(image, y * width + x)
        .map_err(SessionError::Host)?;
    Ok([
        f32::from_bits(words[0]),
        f32::from_bits(words[1]),
        f32::from_bits(words[2]),
        f32::from_bits(words[3]),
    ])
}
