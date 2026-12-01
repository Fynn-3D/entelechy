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

/// Element coordinate inside `node.port[...]`: flat index `[i]`, 2D grid
/// `[x, y]`, or 3D volume `[x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementIndex {
    /// Linear index along the Field (`x` fastest, then `y`, then `z`).
    Flat(u32),
    /// 2D column and row on a `Grid`.
    Grid(u32, u32),
    /// 3D column, row, and depth slice on a `Volume`.
    Volume(u32, u32, u32),
}

impl std::fmt::Display for ElementIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Flat(i) => write!(f, "{i}"),
            Self::Grid(x, y) => write!(f, "{x}, {y}"),
            Self::Volume(x, y, z) => write!(f, "{x}, {y}, {z}"),
        }
    }
}

/// Parses `node.port[index].field.field` (where `index` is `i`, `x, y`, or
/// `x, y, z`) into node, port, element coordinate and field path.
pub fn parse_target_index(
    text: &str,
) -> Result<(String, String, ElementIndex, Vec<String>), String> {
    let (head, rest) = text
        .split_once('[')
        .ok_or_else(|| "name an element as `node.port[index]`".to_string())?;
    let (index, tail) = rest
        .split_once(']')
        .ok_or_else(|| "name an element as `node.port[index]`".to_string())?;
    let (node, port) =
        entelechy_graph::split_port(head).ok_or_else(|| "name `node.port`".to_string())?;
    let parts: Vec<&str> = index.split(',').map(str::trim).collect();
    let coord = |part: &str| {
        part.parse::<u32>()
            .map_err(|_| format!("element index `{part}` is not a whole number"))
    };
    let element = match parts.as_slice() {
        [i] => ElementIndex::Flat(coord(i)?),
        [x, y] => ElementIndex::Grid(coord(x)?, coord(y)?),
        [x, y, z] => ElementIndex::Volume(coord(x)?, coord(y)?, coord(z)?),
        _ => {
            return Err(
                "element index takes 1, 2, or 3 whole numbers: `[i]`, `[x, y]`, or `[x, y, z]`"
                    .to_string(),
            );
        }
    };
    let path: Vec<String> = tail
        .split('.')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    Ok((node.0.to_string(), port, element, path))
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

fn locate(
    graph: Option<&Graph>,
    runtime: &Runtime,
    (node, port): (&NodeId, &str),
    path: &[String],
) -> Result<Located, String> {
    use entelechy_ir::Type;
    let kernel = graph
        .and_then(|graph| graph.nodes.iter().find(|n| &n.id == node))
        .map(|n| n.kernel.clone())
        .ok_or_else(|| format!("no node `{node}` in the scene"))?;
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
    // Follow the path to a word offset and type.
    let mut ty = output.element();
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
            .ok_or_else(|| format!("`{kernel}` does not name the fields of its `{port}`"))?;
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

/// Resolves an [`ElementIndex`] against `domain` into a flat element offset.
pub(crate) fn resolve_index(
    domain: entelechy_abi::Domain,
    index: ElementIndex,
) -> Result<u32, String> {
    use entelechy_abi::Domain;
    match index {
        ElementIndex::Flat(i) => Ok(i),
        ElementIndex::Grid(x, y) => match domain {
            Domain::Grid(w, h) => {
                if x >= w || y >= h {
                    return Err(format!("coordinate ({x}, {y}) is outside {w}x{h} grid"));
                }
                Ok(y * w + x)
            }
            other => Err(format!(
                "2D index `[{x}, {y}]` requires a Grid output, found {other}"
            )),
        },
        ElementIndex::Volume(x, y, z) => match domain {
            Domain::Volume(w, h, d) => {
                if x >= w || y >= h || z >= d {
                    return Err(format!(
                        "coordinate ({x}, {y}, {z}) is outside {w}x{h}x{d} volume"
                    ));
                }
                Ok((z * h + y) * w + x)
            }
            other => Err(format!(
                "3D index `[{x}, {y}, {z}]` requires a Volume output, found {other}"
            )),
        },
    }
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
    let flat = resolve_index(domain, index)?;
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
