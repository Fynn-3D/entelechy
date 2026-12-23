//! Lowering of parsed `.esn` scene documents into flattened [`Graph`]s.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use entelechy_abi::Value;
use entelechy_graph::{
    AdjointNode, Awake, Binding, GRAD_KERNEL, Graph, GraphParam, Node, NodeId, ParamValue,
    Requirement, Source,
};
use entelechy_ir::KernelId;
use entelechy_language::{
    BindingDecl, Document, Expr, ExprKind, NodeDecl, NodeKind, NodeMember, SourceRef, Span, Spanned,
};

use crate::place::{Inputs, Level, Place, Placement, check_placement};
use crate::print::literal_text;
use crate::types::{
    Asset, Declare, DocumentError, Expanded, FIELDS_OUTPUTS, FILES_OUTPUTS, FONT_OUTPUTS, Feed,
    FieldsNode, Files, FilesNode, FontNode, InlineKernel, Loader, Lowered, MAX_PLACED, Present,
    Write, anonymous_id, compiled, declared_elsewhere, domain_spec, error, publishable_text,
    resolved, written_at, zero_of,
};

/// State shared across one lowering.
struct Lowering<'a, 'b> {
    loader: &'a mut Loader<'b>,
    declare: &'a mut Declare<'b>,
    /// The caller's parameter values, which a root node's `times` reads.
    overrides: &'a BTreeMap<String, Value>,
    out: Lowered,
    /// Documents on the current placement path, to refuse recursion.
    stack: Vec<PathBuf>,
    /// The declarations of the document being lowered, own and
    /// inherited, which fills and synthesized Kernels resolve through.
    aliases: Vec<entelechy_language::TypeAlias>,
    structs: Vec<entelechy_language::StructDecl>,
    functions: Vec<entelechy_language::FnDecl>,
    /// Nodes placed so far, every level together.
    placed: usize,
    /// Each sub-graph document placed so far, read, parsed and declared
    /// once however often it is placed, by where its file is.
    read: BTreeMap<PathBuf, std::rc::Rc<Read>>,
    /// Where the file a written path names is, as the loader said.
    located: BTreeMap<PathBuf, PathBuf>,
}

/// A sub-graph document as a placement uses it: its text, its parse with
/// what it inherits, and the declarations its level sees.
struct Read {
    text: String,
    document: Document,
    aliases: Vec<entelechy_language::TypeAlias>,
    structs: Vec<entelechy_language::StructDecl>,
    functions: Vec<entelechy_language::FnDecl>,
}
pub(crate) fn lower(
    document: &Document,
    text: &str,
    name: &str,
    base: &Path,
    loader: &mut Loader<'_>,
    declare: &mut Declare<'_>,
    overrides: &BTreeMap<String, Value>,
) -> Result<Lowered, DocumentError> {
    let mut document = document.clone();
    let entelechy_language::Declarations {
        structs,
        types,
        functions,
        qualified,
    } = declare(base, &document.uses, entelechy_language::Own::of(&document))
        .map_err(|message| error(Span::default(), message))?;
    document.unqualify(&qualified);
    document.resolve((&structs, &types, &functions));
    let document = &document;
    let mut lowering = Lowering {
        loader,
        declare,
        overrides,
        out: Lowered {
            graph: Graph {
                name: name.to_owned(),
                externals: Vec::new(),
                texts: Vec::new(),
                params: Vec::new(),
                requirements: Vec::new(),
                times_params: Vec::new(),
                times_rows: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                fallbacks: Vec::new(),
                placed: Vec::new(),
                repeated: Vec::new(),
                adjoints: BTreeMap::new(),
            },
            files: Files::default(),
            inline: Vec::new(),
            uses: Vec::new(),
            documents: Vec::new(),
        },
        aliases: types.iter().chain(&document.types).cloned().collect(),
        structs: structs.iter().chain(&document.structs).cloned().collect(),
        functions: functions
            .iter()
            .chain(&document.functions)
            .cloned()
            .collect(),
        stack: Vec::new(),
        placed: 0,
        read: BTreeMap::new(),
        located: BTreeMap::new(),
    };
    let level = lowering.level(document, text, name, base, &PathBuf::from(name), None)?;
    // The root's inputs, then the font and files nodes' Fields, every
    // level's.
    let fonts: Vec<String> = std::mem::take(&mut lowering.out.graph.externals);
    lowering.out.graph.externals = level.externals;
    lowering.out.graph.externals.extend(fonts);
    lowering.out.files.assets = level.assets;
    lowering.out.graph.texts = level.texts;
    lowering.out.files.sequences = level.sequences;
    lowering.out.files.checks = level.checks;
    lowering.out.files.files = level.files;
    lowering.out.files.outlines = level.outlines;
    lowering.out.files.feeds = level.feeds;
    lowering.out.graph.params = level.params;
    lowering.out.graph.outputs = level.outputs;
    lowering.out.graph.fallbacks = level.fallbacks;
    lowering.out.files.writes = level.writes;
    lowering.out.files.presented = level.presented;
    // A requirement the parameters as given break is refused as the
    // document loads; one that reads the window waits for an evaluation,
    // which checks every one again.
    let graph = &lowering.out.graph;
    let param = |name: &str| {
        overrides.get(name).cloned().or_else(|| {
            graph
                .params
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.default.clone())
        })
    };
    for requirement in graph.requirements.iter().filter(|r| !r.reads_context()) {
        requirement
            .check(&param, &|_| None)
            .map_err(|e| error(Span::default(), format!("requirement {}", e.message)))?;
    }
    Ok(lowering.out)
}
impl Lowering<'_, '_> {
    /// What a literal of this document may name: the structs, own and
    /// used, and the enums.
    fn known(&self) -> Known {
        Known {
            structs: self.known_structs(),
            enums: self
                .aliases
                .iter()
                .filter_map(|alias| {
                    let variants = alias.variants()?;
                    Some((
                        alias.name.value.clone(),
                        variants
                            .into_iter()
                            .map(|(variant, number)| (variant.to_owned(), number))
                            .collect(),
                    ))
                })
                .collect(),
        }
    }

    /// The structs, own and used, a literal of this document may name,
    /// with their fields in order.
    fn known_structs(&self) -> Vec<(String, Vec<String>)> {
        self.structs
            .iter()
            .map(|decl| {
                let fields = decl
                    .fields
                    .iter()
                    .map(|(field, _)| field.value.clone())
                    .collect();
                (decl.name.value.clone(), fields)
            })
            .collect()
    }

    /// A node with `times = N;` stands for nodes `name/1` to `name/N`,
    /// each wired as written, except that `carry port <- output;` feeds
    /// the port from the previous time's output from the second time on;
    /// `name.port` means the last time's. At `times = 0` there is no node
    /// and a carried output is what its port is first bound to; an output
    /// no carry names has no value. `N` is a literal or a param, resolved
    /// from the placing graph, the caller's overrides, or the default; a
    /// root param that sizes the graph is recorded so changing it lowers
    /// the document again.
    fn expand_times(
        &mut self,
        document: &Document,
        placement: Option<&Placement>,
        params: &[GraphParam],
        fallbacks: &mut [SourceRef],
    ) -> Result<Expanded, DocumentError> {
        let mut nodes: Vec<NodeDecl> = Vec::new();
        let mut renames: BTreeMap<String, String> = BTreeMap::new();
        // Nodes placed no times: each carried output and what it passes
        // through.
        let mut passed: BTreeMap<String, BTreeMap<String, SourceRef>> = BTreeMap::new();
        for decl in &document.nodes {
            let times = decl.members.iter().find_map(|member| match member {
                NodeMember::Set(name, expr) if name.value == "times" => Some((name, expr)),
                _ => None,
            });
            let Some((times_name, expr)) = times else {
                nodes.push(decl.clone());
                continue;
            };
            let value = match &expr.kind {
                ExprKind::Name(param) => {
                    if !params.iter().any(|p| &p.name == param) {
                        return Err(error(
                            expr.span,
                            format!(
                                "`{param}` is not a param of this graph; `times` is a literal or a graph param"
                            ),
                        ));
                    }
                    match placement.and_then(|p| p.params.get(param)) {
                        Some(ParamValue::Literal(v)) => v.clone(),
                        Some(ParamValue::Graph(root)) => {
                            // The root param it is passed from sizes the
                            // graph too, however deep it is placed.
                            if !self.out.graph.times_params.contains(root) {
                                self.out.graph.times_params.push(root.clone());
                            }
                            self.overrides
                                .get(root)
                                .cloned()
                                .or_else(|| {
                                    self.out
                                        .graph
                                        .params
                                        .iter()
                                        .find(|p| &p.name == root)
                                        .map(|p| p.default.clone())
                                })
                                .unwrap_or_else(|| {
                                    params
                                        .iter()
                                        .find(|p| &p.name == param)
                                        .map(|p| p.default.clone())
                                        .unwrap()
                                })
                        }
                        None => {
                            if placement.is_none() && !self.out.graph.times_params.contains(param) {
                                self.out.graph.times_params.push(param.clone());
                            }
                            self.overrides
                                .get(param)
                                .cloned()
                                .filter(|_| placement.is_none())
                                .unwrap_or_else(|| {
                                    params
                                        .iter()
                                        .find(|p| &p.name == param)
                                        .map(|p| p.default.clone())
                                        .unwrap()
                                })
                        }
                    }
                }
                // A row says how many: the count the caller holds for
                // this node, none before a frame has made the row.
                ExprKind::Call(name, args) if name == "value" => {
                    let usage = "`times` is a whole number, a graph param, or `value(node.port)` / `value(node.port, row)`: as many times as that row held when the last frame ended";
                    if placement.is_some() {
                        return Err(error(
                            expr.span,
                            "`times = value(...)` is written in the scene itself; a placed graph takes its count by a param",
                        ));
                    }
                    let source = match args.first().map(|arg| &arg.kind) {
                        Some(ExprKind::Member(node, port)) if args.len() <= 2 => match &node.kind {
                            ExprKind::Name(node) => (node.clone(), port.clone()),
                            _ => return Err(error(args[0].span, usage)),
                        },
                        _ => return Err(error(expr.span, usage)),
                    };
                    if source.0 == decl.name.value
                        || !document
                            .nodes
                            .iter()
                            .any(|other| other.name.value == source.0)
                    {
                        return Err(error(
                            args[0].span,
                            format!(
                                "`{}` is not another node of this scene; `times = value(node.port)` reads a node's output",
                                source.0
                            ),
                        ));
                    }
                    let row = match args.get(1).map(|arg| &arg.kind) {
                        None => 0,
                        Some(ExprKind::Int(row)) if (0..=i64::from(u32::MAX)).contains(row) => {
                            *row as u32
                        }
                        Some(_) => {
                            return Err(error(
                                args[1].span,
                                "`times`'s row is a whole number, 0 or more",
                            ));
                        }
                    };
                    let held = self
                        .overrides
                        .get(&entelechy_graph::TimesRow::param(&decl.name.value))
                        .cloned()
                        .unwrap_or(Value::Int(0));
                    self.out.graph.times_rows.push(entelechy_graph::TimesRow {
                        node: decl.name.value.clone(),
                        source,
                        row,
                    });
                    held
                }
                _ => literal(expr, &self.known())?,
            };
            let count = match value {
                Value::Int(n) if n >= 0 => n as usize,
                other => {
                    return Err(error(
                        times_name.span,
                        format!("`times` must be a whole number of at least 0, found {other:?}"),
                    ));
                }
            };
            // Refused before its copies are made, with the nodes placed
            // and those expanded so far; each is counted as it is placed.
            if self
                .placed
                .saturating_add(nodes.len())
                .saturating_add(count)
                > MAX_PLACED
            {
                return Err(error(
                    times_name.span,
                    format!(
                        "`times = {count}` places more than {MAX_PLACED} nodes in the scene, every level together"
                    ),
                ));
            }
            let carries: Vec<(String, String)> = decl
                .members
                .iter()
                .filter_map(|member| match member {
                    NodeMember::Carry(port, output) => {
                        Some((port.value.clone(), output.value.clone()))
                    }
                    _ => None,
                })
                .collect();
            for (port, _) in &carries {
                let bound = decl.members.iter().any(|member| match member {
                    NodeMember::Bind(p, _) | NodeMember::Previous { port: p, .. } => {
                        &p.value == port
                    }
                    _ => false,
                });
                if !bound {
                    return Err(error(
                        times_name.span,
                        format!("carried port `{port}` needs a binding for the first time"),
                    ));
                }
            }
            let base_name = decl.name.value.clone();
            if count == 0 {
                let mut through = BTreeMap::new();
                for (port, output) in &carries {
                    let first = decl.members.iter().find_map(|member| match member {
                        NodeMember::Bind(p, source) if &p.value == port => Some(Ok(source)),
                        NodeMember::Previous { port: p, .. } if &p.value == port => Some(Err(p)),
                        _ => None,
                    });
                    match first {
                        Some(Ok(source)) => {
                            through.insert(output.clone(), source.clone());
                        }
                        Some(Err(p)) => {
                            return Err(error(
                                p.span,
                                format!(
                                    "carried port `{port}` is bound with `<~`, which has no value to pass through at `times = 0`"
                                ),
                            ));
                        }
                        None => {}
                    }
                }
                passed.insert(base_name, through);
                continue;
            }
            if count == 1 {
                // One time is the node itself, under its own name.
                let mut copy = decl.clone();
                copy.members.retain(|member| {
                    !matches!(member, NodeMember::Carry(..))
                        && !matches!(member, NodeMember::Set(name, _) if name.value == "times")
                });
                nodes.push(copy);
                continue;
            }
            renames.insert(base_name.clone(), format!("{base_name}/{count}"));
            for k in 1..=count {
                let mut copy = decl.clone();
                copy.name.value = format!("{base_name}/{k}");
                copy.members = decl
                    .members
                    .iter()
                    .filter_map(|member| match member {
                        NodeMember::Set(name, _) if name.value == "times" => None,
                        NodeMember::Carry(..) => None,
                        NodeMember::Bind(port, _) | NodeMember::Previous { port, .. }
                            if k > 1 && carries.iter().any(|(p, _)| p == &port.value) =>
                        {
                            let output = &carries.iter().find(|(p, _)| p == &port.value).unwrap().1;
                            Some(NodeMember::Bind(
                                port.clone(),
                                SourceRef {
                                    node: Some(format!("{base_name}/{}", k - 1)),
                                    name: output.clone(),
                                    span: port.span,
                                },
                            ))
                        }
                        other => Some(other.clone()),
                    })
                    .collect();
                nodes.push(copy);
            }
        }
        // `name.port` means the last time's; a carried output of a node
        // placed no times resolves, through chains, to what it passes.
        let rename = |reference: &mut SourceRef| -> Result<(), DocumentError> {
            for _ in 0..=passed.len() {
                let Some(through) = reference.node.as_ref().and_then(|node| passed.get(node))
                else {
                    break;
                };
                let Some(source) = through.get(&reference.name) else {
                    return Err(error(
                        reference.span,
                        format!(
                            "`{}.{}` has no value at `times = 0`: only a carried output passes through",
                            reference.node.as_deref().unwrap_or(""),
                            reference.name
                        ),
                    ));
                };
                *reference = SourceRef {
                    span: reference.span,
                    ..source.clone()
                };
            }
            if let Some(node) = &reference.node
                && let Some(last) = renames.get(node)
            {
                reference.node = Some(last.clone());
            }
            Ok(())
        };
        if !renames.is_empty() || !passed.is_empty() {
            for node in &mut nodes {
                for member in &mut node.members {
                    match member {
                        NodeMember::Bind(_, reference) => rename(reference)?,
                        NodeMember::Previous {
                            source, initial, ..
                        } => {
                            rename(source)?;
                            rename(initial)?;
                        }
                        NodeMember::Set(..) | NodeMember::Carry(..) => {}
                    }
                }
                if let NodeKind::Inline(kernel) = &mut node.kind {
                    for input in &mut kernel.inputs {
                        match &mut input.binding {
                            Some(BindingDecl::Now(reference)) => rename(reference)?,
                            Some(BindingDecl::Previous {
                                source, initial, ..
                            }) => {
                                rename(source)?;
                                rename(initial)?;
                            }
                            None => {}
                        }
                    }
                }
            }
        }
        let mut outputs = document.outputs.clone();
        for (_, reference) in &mut outputs {
            rename(reference)?;
        }
        for reference in fallbacks {
            rename(reference)?;
        }
        Ok((nodes, outputs, renames))
    }

    /// The inputs the document declares: every name, and those the
    /// caller supplies from a file, as text, or as frames. A placed
    /// graph's inputs are wired by its placer only.
    fn inputs(
        &self,
        document: &Document,
        base: &Path,
        placement: Option<&Placement>,
    ) -> Result<Inputs, DocumentError> {
        let mut externals = Vec::new();
        let mut assets = Vec::new();
        let mut texts = Vec::new();
        let mut sequences = Vec::new();
        let mut checks = Vec::new();
        let mut files = Vec::new();
        let mut outlines = Vec::new();
        let mut feeds = Vec::new();
        for input in &document.inputs {
            // What arrives is checked by shape and layout where it binds.
            if input.binding.is_some() {
                return Err(error(
                    input.name.span,
                    "a graph input is supplied by the caller and cannot be wired",
                ));
            }
            if let Some(file) = &input.file {
                if placement.is_some() {
                    return Err(error(
                        file.span,
                        "a placed graph's input is wired by the placing graph; it cannot name a file",
                    ));
                }
                assets.push(Asset {
                    name: input.name.value.clone(),
                    path: base.join(&file.value),
                    ty: resolved(&input.ty.value, &self.aliases),
                    bytes: false,
                });
            }
            if let Some(bytes) = &input.bytes {
                if placement.is_some() {
                    return Err(error(
                        bytes.span,
                        "a placed graph's input is wired by the placing graph; it cannot name a file",
                    ));
                }
                assets.push(Asset {
                    name: input.name.value.clone(),
                    path: base.join(&bytes.value),
                    ty: resolved(&input.ty.value, &self.aliases),
                    bytes: true,
                });
            }
            if let Some(text) = &input.text {
                if placement.is_some() {
                    return Err(error(
                        text.span,
                        "a placed graph's input is wired by the placing graph; it cannot hold text",
                    ));
                }
                if text.value.is_empty() {
                    return Err(error(
                        text.span,
                        "an input's text needs at least one character; a Field has no empty extent",
                    ));
                }
                texts.push((input.name.value.clone(), text.value.clone()));
            }
            if let Some(frames) = &input.frames {
                if placement.is_some() {
                    return Err(error(
                        frames.dir.span,
                        "a placed graph's input is wired by the placing graph; it cannot read frames",
                    ));
                }
                sequences.push((
                    input.name.value.clone(),
                    base.join(&frames.dir.value),
                    resolved(&input.ty.value, &self.aliases),
                    frames.rate,
                ));
            }
            if let Some(checked) = &input.checks {
                if placement.is_some() {
                    return Err(error(
                        checked.span,
                        "a placed graph's input is wired by the placing graph; it cannot check documents",
                    ));
                }
                let ty = resolved(&input.ty.value, &self.aliases);
                if ty != "Rows<Int>" {
                    return Err(error(
                        input.ty.span,
                        format!(
                            "what `checks` finds is text, a character a row: `Rows<Int>`, not `{ty}`"
                        ),
                    ));
                }
                checks.push((input.name.value.clone(), base.join(&checked.value)));
            }
            if let Some(dir) = &input.files {
                if placement.is_some() {
                    return Err(error(
                        dir.span,
                        "a placed graph's input is wired by the placing graph; it cannot read a directory's files",
                    ));
                }
                let ty = resolved(&input.ty.value, &self.aliases);
                if ty != "Rows<Int>" {
                    return Err(error(
                        input.ty.span,
                        format!(
                            "a directory's files are read as words, their paths and bytes: `Rows<Int>`, not `{ty}`"
                        ),
                    ));
                }
                files.push((input.name.value.clone(), base.join(&dir.value)));
            }
            if let Some(outlined) = &input.outline {
                if placement.is_some() {
                    return Err(error(
                        outlined.span,
                        "a placed graph's input is wired by the placing graph; it cannot read what documents define",
                    ));
                }
                let ty = resolved(&input.ty.value, &self.aliases);
                if ty != "Rows<Int>" {
                    return Err(error(
                        input.ty.span,
                        format!(
                            "what `outline` finds is text, a character a row: `Rows<Int>`, not `{ty}`"
                        ),
                    ));
                }
                outlines.push((input.name.value.clone(), base.join(&outlined.value)));
            }
            // A device fills the scene's own inputs; placed, an input is
            // wired by the placing graph, as a placed graph's outputs are.
            if let Some(device) = input.device.as_ref().filter(|_| placement.is_none()) {
                feeds.push(Feed {
                    input: input.name.value.clone(),
                    device: device.value.clone(),
                    ty: resolved(&input.ty.value, &self.aliases),
                    at: device.span,
                });
            }
            externals.push(input.name.value.clone());
        }
        Ok(Inputs {
            externals,
            assets,
            texts,
            sequences,
            checks,
            files,
            outlines,
            feeds,
        })
    }

    /// The structs in reach, their fields' types read through the
    /// aliases in reach, as the compiler reads a literal of them: an enum a
    /// used document declares is an `Int` there too.
    fn resolved_structs(&self) -> Vec<entelechy_language::StructDecl> {
        let field_type = |ty: &str| match ty
            .strip_prefix('[')
            .and_then(|inner| inner.strip_suffix(']'))
        {
            Some(array) => match array.split_once(';') {
                Some((element, count)) => {
                    format!("[{};{count}]", resolved(element.trim(), &self.aliases))
                }
                None => ty.to_owned(),
            },
            None => resolved(ty, &self.aliases),
        };
        self.structs
            .iter()
            .map(|decl| entelechy_language::StructDecl {
                fields: decl
                    .fields
                    .iter()
                    .map(|(name, ty)| {
                        (
                            name.clone(),
                            entelechy_language::Spanned {
                                value: field_type(&ty.value),
                                span: ty.span,
                            },
                        )
                    })
                    .collect(),
                ..decl.clone()
            })
            .collect()
    }

    /// The params the document declares, each read in its own type.
    fn params(&self, document: &Document) -> Result<Vec<GraphParam>, DocumentError> {
        let mut params = Vec::new();
        for decl in &document.params {
            // Read in the param's declared type, with the document's
            // structs.
            let ty = entelechy_language::Spanned {
                value: resolved(&decl.ty.value, &self.aliases),
                span: decl.ty.span,
            };
            let default = self.known().with_variants(&decl.default)?;
            let structs = self.resolved_structs();
            let default =
                entelechy_compiler::literal_of_type(&default, &ty, &structs).map_err(|e| {
                    match declared_elsewhere(&structs, e) {
                        Ok(said) => DocumentError {
                            span: decl.default.span,
                            ..said
                        },
                        Err(e) => compiled(decl.default.span, e),
                    }
                })?;
            if params
                .iter()
                .any(|p: &GraphParam| p.name == decl.name.value)
            {
                return Err(error(
                    decl.name.span,
                    format!("param `{}` is declared twice", decl.name.value),
                ));
            }
            params.push(GraphParam {
                name: decl.name.value.clone(),
                ty: resolved(&decl.ty.value, &self.aliases),
                default,
            });
        }
        Ok(params)
    }

    /// Lowers the document a `graph` node `id` places, with the inputs
    /// and params the node gives, and returns its declared outputs. The
    /// placed document's declarations are in scope while it is lowered.
    fn place(
        &mut self,
        sub_path: &Spanned<String>,
        base: &Path,
        id: &NodeId,
        inputs: BTreeMap<String, Binding>,
        node_params: BTreeMap<String, ParamValue>,
        awake: Vec<Awake>,
    ) -> Result<Vec<(String, Source)>, DocumentError> {
        // A document is the file it is in: placed from two levels, or
        // written two ways, it is one document, its Kernels one set.
        let written = base.join(&sub_path.value);
        let (resolved, text) = match self.located.get(&written) {
            Some(at) => (at.clone(), None),
            None => {
                let (at, text) = (self.loader)(&written).map_err(|message| {
                    error(
                        sub_path.span,
                        format!("cannot load `{}`: {message}", sub_path.value),
                    )
                })?;
                self.located.insert(written, at.clone());
                (at, Some(text))
            }
        };
        if self.stack.contains(&resolved) {
            return Err(error(
                sub_path.span,
                format!("sub-graph `{}` places itself", sub_path.value),
            ));
        }
        let read = match (self.read.get(&resolved), text) {
            (Some(read), _) => std::rc::Rc::clone(read),
            (None, None) => unreachable!("a located document is read where it is located"),
            (None, Some(text)) => {
                let mut document = entelechy_language::parse_document(&text)
                    .map_err(|e| error(sub_path.span, format!("{}:{e}", sub_path.value)))?;
                let sub_base = resolved.parent().unwrap_or_else(|| Path::new("."));
                let entelechy_language::Declarations {
                    structs,
                    types,
                    functions,
                    qualified,
                } = (self.declare)(
                    sub_base,
                    &document.uses,
                    entelechy_language::Own::of(&document),
                )
                .map_err(|m| error(sub_path.span, format!("{}: {m}", sub_path.value)))?;
                document.unqualify(&qualified);
                document.resolve((&structs, &types, &functions));
                let read = std::rc::Rc::new(Read {
                    aliases: types.iter().chain(&document.types).cloned().collect(),
                    structs: structs.iter().chain(&document.structs).cloned().collect(),
                    functions: functions
                        .iter()
                        .chain(&document.functions)
                        .cloned()
                        .collect(),
                    text,
                    document,
                });
                self.read
                    .insert(resolved.clone(), std::rc::Rc::clone(&read));
                read
            }
        };
        let outer = (
            std::mem::replace(&mut self.aliases, read.aliases.clone()),
            std::mem::replace(&mut self.structs, read.structs.clone()),
            std::mem::replace(&mut self.functions, read.functions.clone()),
        );
        let sub_name = resolved
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("graph")
            .to_owned();
        let sub_base = resolved.parent().unwrap_or(base).to_path_buf();
        self.out.documents.push(resolved.clone());
        self.stack.push(resolved.clone());
        let placed = Placement {
            prefix: format!("{}.", id.0),
            inputs,
            params: node_params,
            awake,
        };
        let level = self
            .level(
                &read.document,
                &read.text,
                &sub_name,
                &sub_base,
                &resolved,
                Some(&placed),
            )
            .map_err(|e| {
                // `path:line:col: why` where the fault is placed in it,
                // else `path: why`.
                let gap = if e.span.is_placed() { "" } else { " " };
                error(sub_path.span, format!("{}:{gap}{e}", sub_path.value))
            });
        self.stack.pop();
        (self.aliases, self.structs, self.functions) = outer;
        let level = level?;
        Ok(level.outputs)
    }

    /// Lowers one document whose source is `text`. `placement` is `None`
    /// for the root.
    fn level(
        &mut self,
        document: &Document,
        text: &str,
        name: &str,
        base: &Path,
        path: &Path,
        placement: Option<&Placement>,
    ) -> Result<Level, DocumentError> {
        let prefix = placement.map(|p| p.prefix.as_str()).unwrap_or("");
        for item in &document.uses {
            self.out
                .uses
                .push((base.join(&item.path.value), item.path.value.ends_with('/')));
        }
        let Inputs {
            externals,
            assets,
            texts,
            sequences,
            checks,
            files,
            outlines,
            feeds,
        } = self.inputs(document, base, placement)?;
        let params = self.params(document)?;
        // The root's params, read before any sub-graph: a sub-graph's
        // `times` may name one through its placement.
        if placement.is_none() {
            self.out.graph.params = params.clone();
        }
        if let Some(placement) = placement {
            check_placement(placement, &externals, &params)?;
        }
        let place = Place {
            prefix,
            placement,
            params: &params,
            known: self.known(),
            nodes: document
                .nodes
                .iter()
                .map(|node| node.name.value.clone())
                .collect(),
        };
        for decl in &document.requires {
            let requirement = place.requirement(decl)?;
            self.out.graph.requirements.push(Requirement {
                at: Some(written_at(path, decl.name.span)),
                ..requirement
            });
        }
        let mut aliases: BTreeMap<String, Vec<(String, Source)>> = BTreeMap::new();
        let first_node = self.out.graph.nodes.len();
        let mut fonts: Vec<FontNode> = Vec::new();
        let mut file_nodes: Vec<FilesNode> = Vec::new();
        let mut field_nodes: Vec<FieldsNode> = Vec::new();
        // Each file input's fallback while the file is absent, renamed
        // with the nodes it may name.
        let mut fallback_refs: Vec<SourceRef> = document
            .inputs
            .iter()
            .filter_map(|input| input.otherwise.clone())
            .collect();
        let (nodes, declared_outputs, repeated) =
            self.expand_times(document, placement, &params, &mut fallback_refs)?;
        // A repeated node's name stays readable as its last time's.
        self.out
            .graph
            .repeated
            .extend(repeated.into_iter().map(|(name, last)| {
                (
                    format!("{prefix}{name}"),
                    NodeId(format!("{prefix}{last}").into()),
                )
            }));
        for decl in &nodes {
            self.placed += 1;
            if self.placed > MAX_PLACED {
                return Err(error(
                    decl.name.span,
                    format!("the scene places more than {MAX_PLACED} nodes, every level together"),
                ));
            }
            let id = NodeId(format!("{prefix}{}", decl.name.value).into());
            let mut inputs = BTreeMap::new();
            let mut node_params = BTreeMap::new();
            let mut domain = None;
            let mut is_async = false;
            let mut grad_field: Option<(String, Span)> = None;
            // What the node is awake by: its placement's, then its own.
            let mut awake: Vec<Awake> = placement.map(|p| p.awake.clone()).unwrap_or_default();
            let mut own_awake: Vec<Awake> = Vec::new();
            let mut bind = |port: &entelechy_language::Spanned<String>, binding: Binding| {
                if inputs.insert(port.value.clone(), binding).is_some() {
                    return Err(error(
                        port.span,
                        format!("port `{}` is bound twice", port.value),
                    ));
                }
                Ok(())
            };
            for member in &decl.members {
                match member {
                    NodeMember::Set(name, expr) if name.value == "domain" => {
                        if domain.replace(domain_spec(expr)?).is_some() {
                            return Err(error(name.span, "`domain` is set twice"));
                        }
                    }
                    NodeMember::Set(name, expr) if name.value == "async" => {
                        let ExprKind::Bool(value) = &expr.kind else {
                            return Err(error(expr.span, "`async` is `true` or `false`"));
                        };
                        is_async = *value;
                    }
                    NodeMember::Set(name, expr) if name.value == "awake" => {
                        own_awake.push(place.awake(expr)?);
                    }
                    NodeMember::Set(name, expr)
                        if matches!(decl.kind, NodeKind::Grad) && name.value == "field" =>
                    {
                        let field_name = grad_field_path(expr)?;
                        if grad_field.replace((field_name, name.span)).is_some() {
                            return Err(error(name.span, "`field` is set twice"));
                        }
                    }
                    NodeMember::Set(name, expr) => {
                        if node_params
                            .insert(name.value.clone(), place.value(expr)?)
                            .is_some()
                        {
                            return Err(error(
                                name.span,
                                format!("parameter `{}` is set twice", name.value),
                            ));
                        }
                    }
                    NodeMember::Bind(port, reference) => bind(port, place.now(reference)?)?,
                    NodeMember::Previous {
                        port,
                        source,
                        initial,
                        migration,
                    } => bind(port, place.previous(source, initial, migration.as_ref())?)?,
                    NodeMember::Carry(port, _) => {
                        return Err(error(port.span, "`carry` needs `times = N;` on the node"));
                    }
                }
            }
            awake.extend(own_awake.iter().cloned());
            match &decl.kind {
                NodeKind::Reference(kernel) => {
                    let kernel_id = kernel
                        .value
                        .parse::<KernelId>()
                        .map_err(|e| error(kernel.span, e.to_string()))?;
                    let domain = place.domain(domain, &node_params)?;
                    self.out.graph.nodes.push(Node {
                        at: Some(written_at(path, decl.name.span)),
                        id,
                        kernel: kernel_id,
                        inputs,
                        params: node_params,
                        domain,
                        is_async,
                        awake: awake.clone(),
                    });
                }
                NodeKind::Inline(kernel) => {
                    let kernel_id = match &kernel.id {
                        Some(written) => written
                            .value
                            .parse::<KernelId>()
                            .map_err(|e| error(written.span, e.to_string()))?,
                        None => anonymous_id(name, &decl.name.value),
                    };
                    for input in &kernel.inputs {
                        match &input.binding {
                            Some(BindingDecl::Now(reference)) => {
                                bind(&input.name, place.now(reference)?)?;
                            }
                            Some(BindingDecl::Previous {
                                source,
                                initial,
                                migration,
                            }) => {
                                bind(
                                    &input.name,
                                    place.previous(source, initial, migration.as_ref())?,
                                )?;
                            }
                            None => {
                                return Err(error(
                                    input.name.span,
                                    format!(
                                        "inline kernel input `{}` must be wired: `input {}: Image <- source;`",
                                        input.name.value, input.name.value
                                    ),
                                ));
                            }
                        }
                    }
                    if let Some(expr) = &kernel.domain {
                        domain = Some(domain_spec(expr)?);
                    }
                    // Param defaults that name a graph param become node
                    // values; the compiled Kernel keeps a literal default,
                    // the graph param's as declared, so its text is the
                    // same wherever the graph is placed.
                    let mut compiled = (**kernel).clone();
                    let mut edits = Vec::new();
                    for param in &mut compiled.params {
                        if let ExprKind::Name(written) = &param.default.kind {
                            let value = place.value(&param.default)?;
                            let literal = place
                                .declared(written)
                                .unwrap_or_else(|| place.default_of(&value));
                            edits.push((param.default_range.clone(), literal.to_string()));
                            param.default = literal_expr(literal, param.default.span);
                            node_params.insert(param.name.value.clone(), value);
                        }
                    }
                    let text = publishable_text(text, kernel, &kernel_id, edits);
                    self.out.inline.push(InlineKernel {
                        node: id.clone(),
                        id: kernel_id.clone(),
                        kernel: compiled,
                        text,
                        document: path.to_path_buf(),
                    });
                    let domain = place.domain(domain, &node_params)?;
                    self.out.graph.nodes.push(Node {
                        at: Some(written_at(path, decl.name.span)),
                        id,
                        kernel: kernel_id,
                        inputs,
                        params: node_params,
                        domain,
                        is_async,
                        awake: awake.clone(),
                    });
                }
                NodeKind::Fill(ty) => {
                    if domain.is_none() {
                        return Err(error(
                            ty.span,
                            "a filled Field needs a `domain`: `domain = 65;`, `domain = vec2(96, 64);`",
                        ));
                    }
                    let kernel_id = anonymous_id(name, &decl.name.value);
                    // The fill is the node's `value` parameter, defaulting
                    // to the element's zero.
                    let spelled = resolved(&ty.value, &self.aliases);
                    let zero = zero_of(&spelled).ok_or_else(|| {
                        error(
                            ty.span,
                            format!(
                                "a filled Field holds Float, Int, Bool, Vec2, Vec3 or Vec4 (and `Image` holds a pixel); `{}` holds something else, so a Kernel fills it",
                                ty.value
                            ),
                        )
                    })?;
                    // A written number takes the Field element's width.
                    let value = match node_params.get("value") {
                        Some(given) => {
                            let given = place.default_of(given);
                            given.shaped_like(&zero).ok_or_else(|| {
                                error(
                                    ty.span,
                                    format!(
                                        "`value = {}` does not fill a `{}`: give one of its elements",
                                        literal_text(&given),
                                        ty.value
                                    ),
                                )
                            })?
                        }
                        None => zero,
                    };
                    let text = format!(
                        "kernel {kernel_id} {{\n    requires {{ field.write; }}\n    param value: {} = {};\n    output result: {};\n    compute {{ return value; }}\n}}\n",
                        value
                            .ty()
                            .map_or_else(|| ty.value.clone(), |t| t.to_string()),
                        literal_text(&value),
                        ty.value
                    );
                    let mut kernel = entelechy_language::parse(&text).map_err(|e| {
                        error(ty.span, format!("a filled Field of `{}`: {e}", ty.value))
                    })?;
                    // It inherits the document's declarations, aliases
                    // included.
                    kernel.structs = self.structs.clone();
                    kernel.types = self.aliases.clone();
                    kernel.functions = self.functions.clone();
                    self.out.inline.push(InlineKernel {
                        node: id.clone(),
                        id: kernel_id.clone(),
                        kernel,
                        text,
                        document: path.to_path_buf(),
                    });
                    let domain = place.domain(domain, &node_params)?;
                    self.out.graph.nodes.push(Node {
                        at: Some(written_at(path, decl.name.span)),
                        id,
                        kernel: kernel_id,
                        inputs,
                        params: node_params,
                        domain,
                        is_async,
                        awake: awake.clone(),
                    });
                }
                NodeKind::Font(font_path) => {
                    if domain.is_some()
                        || is_async
                        || !own_awake.is_empty()
                        || !node_params.is_empty()
                    {
                        return Err(error(
                            font_path.span,
                            "a font node takes no `domain`, `async`, `awake` or parameters: it is a row a code of `codes`",
                        ));
                    }
                    if let Some(other) = inputs.keys().find(|port| port.as_str() != "codes") {
                        return Err(error(
                            font_path.span,
                            format!("a font node's one input is `codes`, not `{other}`"),
                        ));
                    }
                    let codes = match inputs.remove("codes") {
                        Some(Binding::Now(source)) => source,
                        Some(Binding::Previous { .. }) => {
                            return Err(error(
                                font_path.span,
                                "a font node reads `codes` as last evaluated already: write `codes <- node.port;`",
                            ));
                        }
                        None => {
                            return Err(error(
                                font_path.span,
                                "a font node needs `codes <- node.port;`, the characters it gives the glyphs of",
                            ));
                        }
                    };
                    let outputs: Vec<(String, String)> = FONT_OUTPUTS
                        .iter()
                        .map(|port| ((*port).to_owned(), format!("{}.{port}", id.0)))
                        .collect();
                    for (_, external) in &outputs {
                        self.out.graph.externals.push(external.clone());
                    }
                    aliases.insert(
                        id.0.to_string(),
                        outputs
                            .iter()
                            .map(|(port, external)| {
                                (port.clone(), Source::External(external.clone()))
                            })
                            .collect(),
                    );
                    fonts.push(FontNode {
                        node: id.0.to_string(),
                        path: base.join(&font_path.value),
                        codes,
                        outputs,
                    });
                }
                NodeKind::Files(dir_path) => {
                    if domain.is_some()
                        || is_async
                        || !own_awake.is_empty()
                        || !node_params.is_empty()
                    {
                        return Err(error(
                            dir_path.span,
                            "a files node takes no `domain`, `async`, `awake` or parameters: its outputs are as long as what it lists and reads",
                        ));
                    }
                    if let Some(other) = inputs.keys().find(|port| port.as_str() != "paths") {
                        return Err(error(
                            dir_path.span,
                            format!("a files node's one input is `paths`, not `{other}`"),
                        ));
                    }
                    let paths = match inputs.remove("paths") {
                        Some(Binding::Now(source)) => source,
                        Some(Binding::Previous { .. }) => {
                            return Err(error(
                                dir_path.span,
                                "a files node reads `paths` as last evaluated already: write `paths <- node.port;`",
                            ));
                        }
                        None => {
                            return Err(error(
                                dir_path.span,
                                "a files node needs `paths <- node.port;`, the files it reads (each path's bytes ended by a 0)",
                            ));
                        }
                    };
                    let outputs: Vec<(String, String)> = FILES_OUTPUTS
                        .iter()
                        .map(|port| ((*port).to_owned(), format!("{}.{port}", id.0)))
                        .collect();
                    for (_, external) in &outputs {
                        self.out.graph.externals.push(external.clone());
                    }
                    aliases.insert(
                        id.0.to_string(),
                        outputs
                            .iter()
                            .map(|(port, external)| {
                                (port.clone(), Source::External(external.clone()))
                            })
                            .collect(),
                    );
                    file_nodes.push(FilesNode {
                        node: id.0.to_string(),
                        dir: base.join(&dir_path.value),
                        paths,
                        outputs,
                    });
                }
                NodeKind::Fields { ty, dir } => {
                    if domain.is_some()
                        || is_async
                        || !own_awake.is_empty()
                        || !node_params.is_empty()
                    {
                        return Err(error(
                            dir.span,
                            "a fields node takes no `domain`, `async`, `awake` or parameters: its result is as long as the files it holds",
                        ));
                    }
                    let resolved_ty = resolved(&ty.value, &self.aliases);
                    if !resolved_ty.starts_with("Rows<") && !resolved_ty.starts_with("Volume<") {
                        return Err(error(
                            ty.span,
                            format!(
                                "a fields node's files follow one another in its result: a `Rows` of their element (or a `Volume` of 2D texture layers), not `{resolved_ty}`"
                            ),
                        ));
                    }
                    if let Some(other) = inputs.keys().find(|port| port.as_str() != "paths") {
                        return Err(error(
                            dir.span,
                            format!("a fields node's one input is `paths`, not `{other}`"),
                        ));
                    }
                    let paths = match inputs.remove("paths") {
                        Some(Binding::Now(source)) => source,
                        Some(Binding::Previous { .. }) => {
                            return Err(error(
                                dir.span,
                                "a fields node reads `paths` as last evaluated already: write `paths <- node.port;`",
                            ));
                        }
                        None => {
                            return Err(error(
                                dir.span,
                                "a fields node needs `paths <- node.port;`, the Field files it reads (each path's bytes ended by a 0)",
                            ));
                        }
                    };
                    let outputs: Vec<(String, String)> = FIELDS_OUTPUTS
                        .iter()
                        .map(|port| ((*port).to_owned(), format!("{}.{port}", id.0)))
                        .collect();
                    for (_, external) in &outputs {
                        self.out.graph.externals.push(external.clone());
                    }
                    aliases.insert(
                        id.0.to_string(),
                        outputs
                            .iter()
                            .map(|(port, external)| {
                                (port.clone(), Source::External(external.clone()))
                            })
                            .collect(),
                    );
                    field_nodes.push(FieldsNode {
                        node: id.0.to_string(),
                        dir: base.join(&dir.value),
                        ty: resolved_ty,
                        paths,
                        outputs,
                    });
                }
                NodeKind::SubGraph(sub_path) => {
                    if domain.is_some() {
                        return Err(error(
                            sub_path.span,
                            "a sub-graph takes no `domain`; its nodes set their own",
                        ));
                    }
                    if is_async {
                        return Err(error(
                            sub_path.span,
                            "a sub-graph takes no `async`; its nodes say which of them run off the frame",
                        ));
                    }
                    let outputs =
                        self.place(sub_path, base, &id, inputs, node_params, awake.clone())?;
                    self.out
                        .graph
                        .placed
                        .push((id.0.to_string(), outputs.clone()));
                    aliases.insert(id.0.to_string(), outputs);
                }
                NodeKind::Grad => {
                    if domain.is_some() {
                        return Err(error(
                            decl.name.span,
                            "a `grad` node takes no `domain`; each gradient inherits its target's domain",
                        ));
                    }
                    if is_async {
                        return Err(error(decl.name.span, "a `grad` node takes no `async`"));
                    }
                    let mut weight_value = 1.0f64;
                    let mut weight_set = false;
                    for (pname, pval) in &node_params {
                        if pname != "weight" {
                            return Err(error(
                                decl.name.span,
                                format!(
                                    "a `grad` node takes only `field` and `weight` settings, not `{pname}`"
                                ),
                            ));
                        }
                        let ParamValue::Literal(val) = pval else {
                            return Err(error(
                                decl.name.span,
                                "`weight` on a `grad` node must be a finite numeric literal",
                            ));
                        };
                        let w = match *val {
                            Value::Float(v) => f64::from(v),
                            Value::Double(v) => v,
                            Value::Int(n) => f64::from(n),
                            Value::Long(n) => n as f64,
                            _ => {
                                return Err(error(
                                    decl.name.span,
                                    "`weight` on a `grad` node must be a number",
                                ));
                            }
                        };
                        if !w.is_finite() {
                            return Err(error(
                                decl.name.span,
                                "`weight` on a `grad` node must be finite",
                            ));
                        }
                        weight_value = w;
                        weight_set = true;
                    }
                    let Some(of_binding) = inputs.remove("of") else {
                        return Err(error(
                            decl.name.span,
                            "a `grad` node needs `of <- source;`, the output to differentiate",
                        ));
                    };
                    let Binding::Now(of_source) = of_binding else {
                        return Err(error(
                            decl.name.span,
                            "`of` on a `grad` node must use `<-`, not `<~`",
                        ));
                    };
                    let cotangent_source = match inputs.remove("cotangent") {
                        None => None,
                        Some(Binding::Now(src)) => Some(src),
                        Some(Binding::Previous { .. }) => {
                            return Err(error(
                                decl.name.span,
                                "`cotangent` on a `grad` node must use `<-`, not `<~`",
                            ));
                        }
                    };
                    if cotangent_source.is_some() && (grad_field.is_some() || weight_set) {
                        return Err(error(
                            decl.name.span,
                            "a `grad` node takes either `cotangent <- ...` or `field`/`weight`, not both",
                        ));
                    }
                    let mut grad_inputs = BTreeMap::new();
                    grad_inputs.insert("of".to_owned(), Binding::Now(of_source));
                    if let Some(cot) = cotangent_source {
                        grad_inputs.insert("cotangent".to_owned(), Binding::Now(cot));
                    }
                    // Preserve authored order of target bindings so outputs are deterministic.
                    let mut targets: Vec<String> = Vec::new();
                    for member in &decl.members {
                        let port_name = match member {
                            NodeMember::Bind(p, _) | NodeMember::Previous { port: p, .. } => {
                                &p.value
                            }
                            _ => continue,
                        };
                        if port_name == "of" || port_name == "cotangent" {
                            continue;
                        }
                        let Some(binding) = inputs.remove(port_name.as_str()) else {
                            continue;
                        };
                        let Binding::Now(target_src) = binding else {
                            return Err(error(
                                decl.name.span,
                                format!(
                                    "target `{port_name}` on a `grad` node must use `<-`, not `<~`"
                                ),
                            ));
                        };
                        let out_port = if port_name == "wrt" {
                            "result".to_owned()
                        } else {
                            port_name.clone()
                        };
                        if targets.contains(&out_port) {
                            return Err(error(
                                decl.name.span,
                                format!(
                                    "output port `{out_port}` is declared twice on `grad` node `{}` (note `wrt` produces `result`)",
                                    decl.name.value
                                ),
                            ));
                        }
                        grad_inputs.insert(format!("wrt:{out_port}"), Binding::Now(target_src));
                        targets.push(out_port);
                    }
                    if targets.is_empty() {
                        return Err(error(
                            decl.name.span,
                            "a `grad` node needs at least one target such as `wrt <- node.port;`",
                        ));
                    }
                    self.out.graph.adjoints.insert(
                        id.clone(),
                        AdjointNode {
                            field: grad_field.map(|(name, _)| name),
                            weight: weight_value,
                            targets,
                        },
                    );
                    self.out.graph.nodes.push(Node {
                        at: Some(written_at(path, decl.name.span)),
                        id,
                        kernel: GRAD_KERNEL.parse().expect("valid grad kernel id"),
                        inputs: grad_inputs,
                        params: BTreeMap::new(),
                        domain: None,
                        is_async: false,
                        awake: awake.clone(),
                    });
                }
            }
        }
        // Sources that named a placed sub-graph now point at its outputs.
        let resolve = |source: &mut Source| -> Result<(), DocumentError> {
            if let Source::Node { node, port } = source
                && let Some(outputs) = aliases.get(node.0.as_str())
            {
                *source = outputs
                    .iter()
                    .find(|(name, _)| name == port)
                    .map(|(_, source)| source.clone())
                    .ok_or_else(|| {
                        // Where the document wrote it, and what it has.
                        let span = document
                            .source_refs()
                            .into_iter()
                            .find(|r| {
                                r.node
                                    .as_ref()
                                    .is_some_and(|n| format!("{prefix}{n}") == node.0)
                                    && &r.name == port
                            })
                            .map_or(Span::default(), |r| r.span);
                        let names: Vec<&str> =
                            outputs.iter().map(|(name, _)| name.as_str()).collect();
                        let near = entelechy_language::nearest(port, names.iter().copied());
                        error(
                            span,
                            format!(
                                "sub-graph `{node}` has no output `{port}`{}; its outputs are {}",
                                entelechy_language::suggestion(near),
                                names
                                    .iter()
                                    .map(|name| format!("`{name}`"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        )
                    })?;
            }
            Ok(())
        };
        for font in &mut fonts {
            resolve(&mut font.codes)?;
        }
        self.out.files.fonts.extend(fonts);
        for files in &mut file_nodes {
            resolve(&mut files.paths)?;
        }
        self.out.files.file_nodes.extend(file_nodes);
        for fields in &mut field_nodes {
            resolve(&mut fields.paths)?;
        }
        self.out.files.field_nodes.extend(field_nodes);
        for node in &mut self.out.graph.nodes[first_node..] {
            for awake in &mut node.awake {
                resolve(&mut awake.source)?;
            }
            for binding in node.inputs.values_mut() {
                match binding {
                    Binding::Now(source) => resolve(source)?,
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        resolve(source)?;
                        resolve(initial)?;
                    }
                }
            }
        }
        // A document with nodes, or with nothing at all, is a scene; one
        // of declarations alone (Kernels, functions, structs, types, uses,
        // a manifest) is a library and shows nothing.
        let a_scene = !document.nodes.is_empty()
            || (document.kernels.is_empty()
                && document.uses.is_empty()
                && document.functions.is_empty()
                && document.structs.is_empty()
                && document.types.is_empty()
                && document.package.is_none());
        if placement.is_none() && declared_outputs.is_empty() && a_scene {
            return Err(error(
                Span::default(),
                "the scene declares no output; it shows one of its nodes' outputs with `output name <- node.port;`",
            ));
        }
        let mut outputs: Vec<(String, Source)> = Vec::new();
        for (output, reference) in &declared_outputs {
            let mut source = match place.now(reference)? {
                Binding::Now(source) => source,
                Binding::Previous { .. } => {
                    return Err(error(reference.span, "an output must be a current value"));
                }
            };
            resolve(&mut source)?;
            if outputs.iter().any(|(name, _)| name == &output.value) {
                return Err(error(
                    output.span,
                    format!("output `{}` is declared twice", output.value),
                ));
            }
            outputs.push((output.value.clone(), source));
        }
        let mut fallbacks = Vec::new();
        let otherwise = document
            .inputs
            .iter()
            .filter_map(|input| input.otherwise.as_ref().map(|_| &input.name.value));
        for (input, reference) in otherwise.zip(&fallback_refs) {
            let mut source = match place.now(reference)? {
                Binding::Now(source) => source,
                Binding::Previous { .. } => {
                    return Err(error(reference.span, "a fallback must be a current value"));
                }
            };
            resolve(&mut source)?;
            if source == Source::External(input.clone()) {
                return Err(error(
                    reference.span,
                    format!("input `{input}` cannot fall back on itself"),
                ));
            }
            fallbacks.push((input.clone(), source));
        }
        let mut writes = Vec::new();
        for write in &document.writes {
            if placement.is_some() {
                return Err(error(
                    write.path.span,
                    "only the scene itself writes files; a placed graph's outputs are wired by the placing graph",
                ));
            }
            if writes
                .iter()
                .any(|w: &Write| w.path == base.join(&write.path.value))
            {
                return Err(error(
                    write.path.span,
                    format!("`{}` is written by two outputs", write.path.value),
                ));
            }
            writes.push(Write {
                output: write.output.clone(),
                path: base.join(&write.path.value),
                bytes: write.bytes,
                files: write.files,
            });
        }
        // A document's devices are its own when it is the scene; placed,
        // its outputs are wired by the placing graph, as its first output is
        // the window's only when it is the scene.
        let mut presented: Vec<Present> = Vec::new();
        for present in document.presents.iter().filter(|_| placement.is_none()) {
            if presented.iter().any(|p| p.device == present.device.value) {
                return Err(error(
                    present.device.span,
                    format!(
                        "two outputs go `to {}`; a device takes one",
                        present.device.value
                    ),
                ));
            }
            presented.push(Present {
                output: present.output.clone(),
                device: present.device.value.clone(),
                at: present.device.span,
            });
        }
        Ok(Level {
            externals,
            assets,
            texts,
            sequences,
            checks,
            files,
            outlines,
            feeds,
            params,
            outputs,
            fallbacks,
            writes,
            presented,
        })
    }
}

/// What a literal of a document may name: its structs, each with its
/// fields in order, and its enums, each with its variants' numbers.
#[derive(Clone, Debug, Default)]
pub(crate) struct Known {
    pub(crate) structs: Vec<(String, Vec<String>)>,
    pub(crate) enums: Vec<(String, Vec<(String, i32)>)>,
}

impl Known {
    /// `expr` with the variants it names written as their `Int`s.
    fn with_variants(&self, expr: &Expr) -> Result<Expr, DocumentError> {
        let variants_of = |name: &str| {
            self.enums
                .iter()
                .find(|(declared, _)| declared == name)
                .map(|(_, variants)| variants.clone())
        };
        entelechy_compiler::with_variants(expr, &variants_of).map_err(|e| compiled(expr.span, e))
    }
}

/// A literal as a scene writes it: any value a Kernel can hold, a struct
/// literal of one of `known`, or a variant of one of its enums. A number
/// is kept exact (a written float as a `Double`); the Kernel's param gives
/// its width.
pub(crate) fn literal(expr: &Expr, known: &Known) -> Result<Value, DocumentError> {
    let expr = known.with_variants(expr)?;
    let fields_of = |name: &str| {
        known
            .structs
            .iter()
            .find(|(struct_name, _)| struct_name == name)
            .map(|(_, fields)| fields.clone())
    };
    entelechy_compiler::literal_exact(&expr, &fields_of).map_err(|e| compiled(expr.span, e))
}

/// A value's own literal as an expression, for rewriting param defaults.
fn literal_expr(value: Value, span: Span) -> Expr {
    let mut expr = entelechy_language::parse_literal(&value.to_string())
        .expect("a value's literal reads back");
    expr.span = span;
    expr
}
/// Extracts a dotted scalar field path (such as `sum`, `r`, or `pos.y`) from
/// a `field = ...;` expression on a `grad` node.
fn grad_field_path(expr: &Expr) -> Result<String, DocumentError> {
    match &expr.kind {
        ExprKind::Name(name) => Ok(name.clone()),
        ExprKind::Member(base, field) => {
            let prefix = grad_field_path(base)?;
            Ok(format!("{prefix}.{field}"))
        }
        _ => Err(error(
            expr.span,
            "`field` on a `grad` node names a scalar field or channel such as `sum`, `r`, or `pos.y`",
        )),
    }
}
