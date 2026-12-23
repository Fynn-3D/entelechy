//! Sub-graph placement checking and name-rebinding helpers.

use std::collections::BTreeMap;
use std::path::PathBuf;

use entelechy_abi::Value;
use entelechy_graph::{
    Awake, Binding, DomainExpr, DomainSpec, GraphParam, NodeId, ParamValue, Requirement, Source,
};
use entelechy_ir::KernelId;
use entelechy_language::{Expr, ExprKind, SourceRef, Span, Spanned};

use crate::domain;
use crate::lower::{Known, literal};
use crate::types::{Asset, DocumentError, Feed, Present, Write, error, number, spec_of};

/// What a placed sub-graph receives from its parent.
pub(crate) struct Placement {
    /// Node-name prefix, e.g. `fx.`.
    pub(crate) prefix: String,
    /// Parent bindings for the sub-graph's inputs, in the parent's
    /// flattened names.
    pub(crate) inputs: BTreeMap<String, Binding>,
    /// Parent values for the sub-graph's params, already resolved.
    pub(crate) params: BTreeMap<String, ParamValue>,
    /// What every node of the sub-graph is awake by (its placement's and
    /// theirs), in the parent's flattened names.
    pub(crate) awake: Vec<Awake>,
}

/// What one document level exposes to its parent.
pub(crate) struct Level {
    pub(crate) externals: Vec<String>,
    pub(crate) assets: Vec<Asset>,
    pub(crate) texts: Vec<(String, String)>,
    pub(crate) sequences: Vec<(String, PathBuf, String, u32)>,
    pub(crate) checks: Vec<(String, PathBuf)>,
    pub(crate) files: Vec<(String, PathBuf)>,
    pub(crate) outlines: Vec<(String, PathBuf)>,
    pub(crate) feeds: Vec<Feed>,
    pub(crate) params: Vec<GraphParam>,
    /// Outputs in declaration order; the first is the primary.
    pub(crate) outputs: Vec<(String, Source)>,
    /// What each input read from a file falls back on.
    pub(crate) fallbacks: Vec<(String, Source)>,
    /// The outputs written to files (the root's only).
    pub(crate) writes: Vec<Write>,
    /// The outputs Host devices take (the root's only).
    pub(crate) presented: Vec<Present>,
}

/// Whether a placed graph and its placer agree: every input wired, and
/// every input or param given is declared. A refusal names the node that
/// places the graph, the name nearest one it lacks, and those it has.
pub(crate) fn check_placement(
    placement: &Placement,
    externals: &[String],
    params: &[GraphParam],
) -> Result<(), DocumentError> {
    let node = placement.prefix.trim_end_matches('.');
    let lacks = |what: &str, name: &str, names: Vec<&str>| {
        let listed = if names.is_empty() {
            "none".to_owned()
        } else {
            names
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        error(
            Span::default(),
            format!(
                "sub-graph `{node}` has no {what} `{name}`{}; its {what}s are {listed}",
                entelechy_language::suggestion(entelechy_language::nearest(
                    name,
                    names.iter().copied()
                ))
            ),
        )
    };
    for input in placement.inputs.keys() {
        if !externals.contains(input) {
            return Err(lacks(
                "input",
                input,
                externals.iter().map(String::as_str).collect(),
            ));
        }
    }
    for external in externals {
        if !placement.inputs.contains_key(external) {
            return Err(error(
                Span::default(),
                format!("sub-graph `{node}` input `{external}` must be wired where it is placed"),
            ));
        }
    }
    for param in placement.params.keys() {
        if !params.iter().any(|p| &p.name == param) {
            return Err(lacks(
                "param",
                param,
                params.iter().map(|p| p.name.as_str()).collect(),
            ));
        }
    }
    Ok(())
}

/// What a document's inputs come to: every one's name, and those the
/// caller supplies from a file, as text, or as frames.
pub(crate) struct Inputs {
    pub(crate) externals: Vec<String>,
    pub(crate) assets: Vec<Asset>,
    pub(crate) texts: Vec<(String, String)>,
    pub(crate) sequences: Vec<(String, PathBuf, String, u32)>,
    pub(crate) checks: Vec<(String, PathBuf)>,
    pub(crate) files: Vec<(String, PathBuf)>,
    pub(crate) outlines: Vec<(String, PathBuf)>,
    pub(crate) feeds: Vec<Feed>,
}

/// Where a document is lowered: its node prefix, what its placing graph
/// gives it, and its params. The one place a written name becomes a
/// flattened one, for values, domains and sources.
pub(crate) struct Place<'a> {
    /// The prefix of every node the document names.
    pub(crate) prefix: &'a str,
    /// What the placing graph gives; `None` at the root.
    pub(crate) placement: Option<&'a Placement>,
    /// The params the document declares.
    pub(crate) params: &'a [GraphParam],
    /// The structs a literal may build and the enums it may name.
    pub(crate) known: Known,
    /// The nodes the document declares, by name.
    pub(crate) nodes: Vec<String>,
}

impl Place<'_> {
    /// A value written in the document: a literal, or a graph param,
    /// which in a placed sub-graph is what the parent passed or the
    /// default.
    pub(crate) fn value(&self, expr: &Expr) -> Result<ParamValue, DocumentError> {
        if let ExprKind::Name(param) = &expr.kind {
            let declared = self.params.iter().find(|p| &p.name == param).ok_or_else(|| {
                error(
                    expr.span,
                    format!("`{param}` is not a param of this graph; values are literals or graph params"),
                )
            })?;
            return Ok(match self.placement.and_then(|p| p.params.get(param)) {
                Some(from_parent) => from_parent.clone(),
                None if self.placement.is_some() => ParamValue::Literal(declared.default.clone()),
                None => ParamValue::Graph(param.clone()),
            });
        }
        let value = literal(expr, &self.known)?;
        Ok(ParamValue::Literal(value))
    }

    /// A value before any override.
    /// The default the document declares for its param `name`.
    pub(crate) fn declared(&self, name: &str) -> Option<Value> {
        self.params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.default.clone())
    }

    pub(crate) fn default_of(&self, value: &ParamValue) -> Value {
        match value {
            ParamValue::Literal(v) => v.clone(),
            ParamValue::Graph(name) => self
                .params
                .iter()
                .find(|p| &p.name == name)
                .map(|p| p.default.clone())
                .unwrap_or(Value::Float(0.0)),
        }
    }

    /// A domain in the flattened graph: each name of the placed graph's
    /// params becomes what the parent passed, as a value does; a name
    /// the node sets itself stays the node's.
    pub(crate) fn domain(
        &self,
        domain: Option<DomainSpec>,
        node_params: &BTreeMap<String, ParamValue>,
    ) -> Result<Option<DomainSpec>, DocumentError> {
        let (Some(placement), Some(DomainSpec::Expr(expr))) = (self.placement, &domain) else {
            return Ok(domain);
        };
        let given = |name: &str| -> Option<DomainExpr> {
            if node_params.contains_key(name) {
                return None;
            }
            self.passed(placement, name)
        };
        spec_of(expr.with_names(&given), Span::default()).map(Some)
    }

    /// What the placing graph passes for the placed graph's param `name`
    /// in a count: its own param, the value it gave, or the default.
    fn passed(&self, placement: &Placement, name: &str) -> Option<DomainExpr> {
        let declared = self.params.iter().find(|p| p.name == name)?;
        match placement.params.get(name) {
            Some(ParamValue::Graph(root)) => Some(DomainExpr::Name(root.clone())),
            Some(ParamValue::Literal(value)) => number(value),
            None => number(&declared.default),
        }
    }

    /// A requirement in the flattened graph: named with the prefix, each
    /// param what the parent passed. Every name it reads is a param of
    /// this graph.
    pub(crate) fn requirement(
        &self,
        decl: &entelechy_language::RequireDecl,
    ) -> Result<Requirement, DocumentError> {
        let requirement = domain::requirement(decl)?;
        let unknown = std::cell::RefCell::new(None);
        let _ = requirement.with_names(&|name| {
            if !self.params.iter().any(|p| p.name == name) {
                unknown.borrow_mut().get_or_insert_with(|| name.to_owned());
            }
            None
        });
        if let Some(name) = unknown.into_inner() {
            return Err(error(
                decl.condition.span,
                format!(
                    "`require {}` names `{name}`, which is not a param of this graph",
                    decl.name.value
                ),
            ));
        }
        let requirement = match self.placement {
            Some(placement) => requirement.with_names(&|name| self.passed(placement, name)),
            None => requirement,
        };
        Ok(Requirement {
            name: format!("{}{}", self.prefix, requirement.name),
            ..requirement
        })
    }

    /// A source in the flattened graph: a node's name prefixed, a
    /// document input replaced by the parent's binding.
    /// `awake = value(source)` or `awake = value(source, row)`: what the
    /// node is awake by, a source as a `<-` names one.
    pub(crate) fn awake(&self, expr: &Expr) -> Result<Awake, DocumentError> {
        let usage = "`awake` is `value(source)` or `value(source, row)`: the node sleeps while that row is 0";
        let ExprKind::Call(name, args) = &expr.kind else {
            return Err(error(expr.span, usage));
        };
        if name != "value" || args.is_empty() || args.len() > 2 {
            return Err(error(expr.span, usage));
        }
        let reference = match &args[0].kind {
            ExprKind::Name(name) => SourceRef {
                node: None,
                name: name.clone(),
                span: args[0].span,
            },
            ExprKind::Member(node, port) => match &node.kind {
                ExprKind::Name(node) => SourceRef {
                    node: Some(node.clone()),
                    name: port.clone(),
                    span: args[0].span,
                },
                _ => return Err(error(args[0].span, usage)),
            },
            _ => return Err(error(args[0].span, usage)),
        };
        let row = match args.get(1).map(|arg| &arg.kind) {
            None => 0,
            Some(ExprKind::Int(row)) if (0..=i64::from(u32::MAX)).contains(row) => *row as u32,
            Some(_) => {
                return Err(error(
                    args[1].span,
                    "`awake`'s row is a whole number, 0 or more",
                ));
            }
        };
        let Binding::Now(source) = self.now(&reference)? else {
            return Err(error(args[0].span, usage));
        };
        Ok(Awake { source, row })
    }

    pub(crate) fn now(&self, reference: &SourceRef) -> Result<Binding, DocumentError> {
        let prefix = self.prefix;
        if reference.node.is_none() && self.nodes.contains(&reference.name) {
            let node = &reference.name;
            return Err(error(
                reference.span,
                format!(
                    "`{node}` is a node; a source names one of its outputs, `{node}.<output>` (`{node}.result` for a Kernel's `result`)"
                ),
            ));
        }
        match &reference.node {
            Some(node) => Ok(Binding::Now(Source::Node {
                node: NodeId(format!("{prefix}{node}").into()),
                port: reference.name.clone(),
            })),
            None => match self.placement {
                Some(placement) => {
                    placement
                        .inputs
                        .get(&reference.name)
                        .cloned()
                        .ok_or_else(|| {
                            error(
                                reference.span,
                                format!("`{}` is not an input of this graph", reference.name),
                            )
                        })
                }
                None => Ok(Binding::Now(Source::External(reference.name.clone()))),
            },
        }
    }

    /// A `<~` binding written in the document, in the flattened graph.
    pub(crate) fn previous(
        &self,
        source: &SourceRef,
        initial: &SourceRef,
        migration: Option<&Spanned<String>>,
    ) -> Result<Binding, DocumentError> {
        let prefix = self.prefix;
        let migration = match migration {
            Some(named) => Some(
                named
                    .value
                    .parse::<KernelId>()
                    .map_err(|e| error(named.span, format!("`migrate` names a kernel id: {e}")))?,
            ),
            None => None,
        };
        let Some(node) = &source.node else {
            return Err(error(
                source.span,
                "`<~` reads a node output; graph inputs carry no state",
            ));
        };
        let initial = match self.now(initial)? {
            Binding::Now(source) => source,
            Binding::Previous { .. } => {
                return Err(error(
                    initial.span,
                    "the `from` source of a `<~` binding must be a current value",
                ));
            }
        };
        Ok(Binding::Previous {
            source: Source::Node {
                node: NodeId(format!("{prefix}{node}").into()),
                port: source.name.clone(),
            },
            initial,
            migration,
        })
    }
}
