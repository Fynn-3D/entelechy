#![warn(missing_docs)]
//! Graph Runtime (L6).
//!
//! A Graph is a program: nodes bound to stable [`KernelId`]s, typed
//! connections between their ports, and named outputs. The Graph owns
//! composition; each Kernel owns its computation. The [`Evaluator`] runs a
//! Graph against a `Runtime`, caches node outputs, re-executes a node
//! only when its inputs changed, and commits state between evaluations.
//! The Graph binds nodes by id; it never sees source or Kernel bodies.

pub mod adjoint;
mod adjoint_expand;
mod bptt;
pub mod constraint;
mod domain;
mod evaluate;
mod hash;

pub use domain::{Compare, DomainError, DomainExpr, DomainOp, DomainSpec, Requirement};
pub use entelechy_abi::{Context, Domain, InputState, Value};
pub use entelechy_ir::KernelId;
#[cfg(feature = "specialize")]
pub use evaluate::specialize_graph_for_bundle;
pub use evaluate::{
    AheadGroup, Bound, EvaluateError, Evaluator, Fusions, Held, Holding, OffDevice, Placed,
    PlanEntry, Refused, Report, Reused, StateStep, binding_fault, borrowed_domain, type_fault,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// A graph as an evaluation takes it: borrowed, or shared. A shared graph
/// the evaluator still holds is known unchanged by its identity alone, as
/// none can change it while held; a borrowed one is compared whole.
pub trait AsGraph {
    /// The graph.
    fn graph(&self) -> &Graph;
    /// The graph shared, when it is.
    fn shared(&self) -> Option<&Arc<Graph>> {
        None
    }
}

impl AsGraph for Graph {
    fn graph(&self) -> &Graph {
        self
    }
}

impl AsGraph for Arc<Graph> {
    fn graph(&self) -> &Graph {
        self
    }
    fn shared(&self) -> Option<&Arc<Graph>> {
        Some(self)
    }
}

/// Name of a node within a graph. A copy is a count, not a copy of its text.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub Name);

/// A node's name: text shared by every copy, read as a `str`, ordered,
/// hashed and compared as one.
#[derive(Clone, Eq, PartialOrd, Ord)]
pub struct Name(Arc<str>);

/// Two copies of one name are the same text without reading it.
impl PartialEq for Name {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

/// Hashed as its text, as equal names are equal text.
impl std::hash::Hash for Name {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl Name {
    /// The name as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for Name {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for Name {
    fn from(text: String) -> Self {
        Self(Arc::from(text))
    }
}

impl From<&str> for Name {
    fn from(text: &str) -> Self {
        Self(Arc::from(text))
    }
}

impl From<&String> for Name {
    fn from(text: &String) -> Self {
        Self(Arc::from(text.as_str()))
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl PartialEq<String> for Name {
    fn eq(&self, other: &String) -> bool {
        *self.0 == **other
    }
}

impl PartialEq<Name> for String {
    fn eq(&self, other: &Name) -> bool {
        **self == *other.0
    }
}

impl PartialEq<Name> for str {
    fn eq(&self, other: &Name) -> bool {
        *self == *other.0
    }
}

impl PartialEq<Name> for &str {
    fn eq(&self, other: &Name) -> bool {
        **self == *other.0
    }
}

impl std::borrow::Borrow<str> for Name {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<String> for NodeId {
    fn from(text: String) -> Self {
        Self(Name::from(text))
    }
}

impl From<&str> for NodeId {
    fn from(text: &str) -> Self {
        Self(Name::from(text))
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Splits `node.port` at the last dot (placed node ids contain dots:
/// `fx.gray.out`); `None` when the text names no port.
pub fn split_port(text: &str) -> Option<(NodeId, String)> {
    let (node, port) = text.rsplit_once('.')?;
    if node.is_empty() || port.is_empty() {
        return None;
    }
    Some((NodeId(node.to_owned().into()), port.to_owned()))
}

/// Where an input port receives its image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// An image supplied by the caller under this name.
    External(String),
    /// An output port of another node.
    Node {
        /// The producing node.
        node: NodeId,
        /// The output port name.
        port: String,
    },
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::External(name) => f.write_str(name),
            Self::Node { node, port } => write!(f, "{node}.{port}"),
        }
    }
}

/// How an input port is fed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Binding {
    /// The source's value from this evaluation.
    Now(Source),
    /// The source's value committed by the previous successful evaluation;
    /// `initial` feeds the port before the first commit and after a state
    /// reset. State lives in the Graph; Kernels stay pure.
    Previous {
        /// A node output; read from the last commit.
        source: Source,
        /// What to read before the first commit.
        initial: Source,
        /// The Kernel that maps committed state into the port's layout
        /// when a republished Kernel changed it; without one, state
        /// restarts from `initial` when the layouts disagree.
        migration: Option<KernelId>,
    },
}

impl fmt::Display for Binding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Now(source) => write!(f, "<- {source}"),
            Self::Previous {
                source,
                initial,
                migration,
            } => {
                write!(f, "<~ {source} from {initial}")?;
                if let Some(kernel) = migration {
                    write!(f, " migrate {kernel}")?;
                }
                Ok(())
            }
        }
    }
}

/// A parameter value on a node: a literal, or a graph parameter by name.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// A fixed value.
    Literal(Value),
    /// The graph parameter with this name, resolved at evaluation from the
    /// caller's overrides or the graph's defaults.
    Graph(String),
}

/// A graph parameter: part of the graph's interface, like a Kernel's.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphParam {
    /// Parameter name.
    pub name: String,
    /// Its type as written; a record is read back by it.
    pub ty: String,
    /// Default value, of that type; a value given for it takes its shape.
    pub default: Value,
}

/// A node: a Kernel binding plus its connections and parameter overrides.
#[derive(Clone, Debug)]
pub struct Node {
    /// Node name; a placed sub-graph's nodes carry a dotted prefix.
    pub id: NodeId,
    /// The Kernel this node executes.
    pub kernel: KernelId,
    /// Input port bindings.
    pub inputs: BTreeMap<String, Binding>,
    /// Parameter overrides; unlisted parameters use manifest defaults.
    pub params: BTreeMap<String, ParamValue>,
    /// Output extent; defaults to the first input's extent.
    pub domain: Option<DomainSpec>,
    /// `async = true;`: the node runs on a thread off the frame. Until a
    /// run lands, readers take its last output and the state it feeds
    /// stays. Its first run is on the frame.
    pub is_async: bool,
    /// `awake = value(source, row);`, its own and its placements': while
    /// any reads 0 the node sleeps. See [`Awake`].
    pub awake: Vec<Awake>,
    /// Where the node was written, `file:line:column`, for diagnostics.
    pub at: Option<String>,
}

/// Equality ignores `at`: where a node was written is provenance, not
/// identity.
impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.kernel == other.kernel
            && self.inputs == other.inputs
            && self.params == other.params
            && self.domain == other.domain
            && self.is_async == other.is_async
            && self.awake == other.awake
    }
}

/// When a node is awake: while row `row` of `source` (a count, as
/// `value()` reads one in a `domain`) is not 0. A frame reads the row as
/// the last frame left it; a node asleep is not run, its readers take its
/// last outputs, the state it feeds stays, and what only it reads does not
/// run either. A node that has never run runs once, as nothing of it is
/// there to take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Awake {
    /// What holds the row.
    pub source: Source,
    /// The row.
    pub row: u32,
}

/// A node placed as many times as a row says: `times = value(source,
/// row);`. The count is the row's as the last frame left it, and none
/// before a frame has made it. A scene's params never hold it: it is
/// given to the lowering under [`TimesRow::param`], a name no document
/// can write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimesRow {
    /// The node placed, by the name the document gives it.
    pub node: String,
    /// The node whose output holds the row, and the output.
    pub source: (String, String),
    /// The row.
    pub row: u32,
}

impl TimesRow {
    /// The name the count of the node `node` is given to a lowering
    /// under.
    pub fn param(node: &str) -> String {
        format!("{node}/#times")
    }
}

/// What a node reads across evaluations: see [`Graph::reads`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    /// A port reads the node `<~`: what it gives is state, kept from one
    /// evaluation to the next.
    pub holds_state: bool,
    /// Nodes holding state it reads `<-`: as this evaluation made them.
    pub new_state: Vec<NodeId>,
    /// Nodes it reads `<~`: as the last evaluation committed them.
    pub committed: Vec<NodeId>,
}

/// Synthetic `KernelId` tag carried by in-graph reverse-mode differentiation
/// nodes (`node g: grad { ... }`) prior to adjoint expansion.
pub const GRAD_KERNEL: &str = "native.grad@1";

/// Specification of an in-graph reverse-mode automatic differentiation node
/// (`node g: grad { of <- loss.result; wrt <- weights.result; }`).
///
/// The `of`, optional `cotangent`, and differentiation target [`Source`]s live
/// in [`Node::inputs`] under `"of"`, `"cotangent"`, and `"wrt:<port>"` so
/// sub-graph aliasing, fallback substitution, topological ordering, and
/// reachability always stay consistent with normal nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct AdjointNode {
    /// Optional scalar field or channel name to seed when `cotangent` is
    /// omitted (e.g. `"sum"`, `"r"`, `"pos.y"`).
    pub field: Option<String>,
    /// Scalar multiplier applied to the seeded cotangent when `cotangent` is
    /// omitted (`1.0` by default).
    pub weight: f64,
    /// Output port names in authored order; each port reads its target
    /// [`Source`] from `Node::inputs["wrt:<port>"]`.
    pub targets: Vec<String>,
}

/// A graph document.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    /// Graph name.
    pub name: String,
    /// External Field names the caller must supply.
    pub externals: Vec<String>,
    /// Text externals: name and text, supplied as `Rows<Int>` of the
    /// characters' codes.
    pub texts: Vec<(String, String)>,
    /// Parameters the caller may override.
    pub params: Vec<GraphParam>,
    /// What its parameters must hold, checked before each evaluation.
    pub requirements: Vec<Requirement>,
    /// Parameters that size the graph (a node's `times`); changing one
    /// lowers the document again.
    pub times_params: Vec<String>,
    /// Each node a row sizes (`times = value(source, row);`): the session
    /// reads the row as a frame left it and lowers the document again
    /// when the count it holds has changed.
    pub times_rows: Vec<TimesRow>,
    /// Nodes in document order, sub-graphs flattened in place.
    pub nodes: Vec<Node>,
    /// Named results in document order; interfaces present the first.
    pub outputs: Vec<(String, Source)>,
    /// Fallbacks: an external's name and the source it reads while the
    /// caller supplies nothing (its file absent or unreadable).
    pub fallbacks: Vec<(String, Source)>,
    /// Each placed graph's outputs, by the id it was placed under, each
    /// wired to the node that gives it.
    pub placed: Vec<(String, Vec<(String, Source)>)>,
    /// Each node placed `times = N` (N at least one), by its name, to the
    /// node of its last time, `name/N`, which `name.port` means.
    pub repeated: Vec<(String, NodeId)>,
    /// In-graph reverse-mode differentiation nodes (`node g: grad { ... }`),
    /// keyed by node id. Empty for graphs without `grad` nodes.
    pub adjoints: BTreeMap<NodeId, AdjointNode>,
}

/// Structural problems with a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// Two nodes or externals share a name.
    DuplicateName(String),
    /// A port or the output refers to a name that is neither a node nor an external.
    UnknownSource {
        /// The node whose port is bound, or the graph output.
        node: NodeId,
        /// The port.
        port: String,
        /// The missing name.
        source: Source,
        /// The node it was probably meant to be.
        near: Option<String>,
    },
    /// Nodes depend on each other in a cycle.
    Cycle(Vec<NodeId>),
    /// A graph output refers to an unknown source.
    UnknownOutput(Source),
    /// The graph declares no output.
    NoOutput,
    /// A `<~` binding reads an external; only node outputs carry state.
    FeedbackNeedsNode {
        /// The node whose port is bound.
        node: NodeId,
        /// The port.
        port: String,
    },
    /// Two `<~` readers of one state name different migrations for it.
    TwoMigrations {
        /// The state: a node's output.
        state: Source,
        /// One reader's migration.
        first: KernelId,
        /// Another reader's.
        second: KernelId,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(f, "`{name}` is declared twice"),
            Self::UnknownSource {
                node,
                port,
                source,
                near,
            } => {
                let hint = entelechy_abi::names::suggestion(near.as_deref());
                write!(
                    f,
                    "node `{node}` port `{port}` refers to unknown source `{source}`{hint}"
                )
            }
            Self::Cycle(nodes) => {
                let names = nodes
                    .iter()
                    .map(|node| node.0.as_str())
                    .collect::<Vec<_>>()
                    .join(" -> ");
                write!(f, "nodes form a cycle: {names}")
            }
            Self::UnknownOutput(source) => write!(f, "output refers to unknown source `{source}`"),
            Self::NoOutput => write!(f, "the graph declares no output"),
            Self::FeedbackNeedsNode { node, port } => write!(
                f,
                "node `{node}` port `{port}` reads previous state from an external image; use a node output"
            ),
            Self::TwoMigrations {
                state,
                first,
                second,
            } => write!(
                f,
                "the state of `{state}` is migrated by `{first}` and by `{second}`; its readers name one migration, or one of them does"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

impl Graph {
    /// Whether this graph contains any `grad` differentiation nodes.
    pub fn has_adjoints(&self) -> bool {
        !self.adjoints.is_empty()
    }

    /// The [`AdjointNode`] specification for `id`, if `id` is a `grad` node.
    pub fn adjoint(&self, id: &NodeId) -> Option<&AdjointNode> {
        self.adjoints.get(id)
    }

    /// The `of` source differentiated by `grad` node `node`, if present.
    pub fn adjoint_of(node: &Node) -> Option<&Source> {
        match node.inputs.get("of") {
            Some(Binding::Now(src)) => Some(src),
            _ => None,
        }
    }

    /// The optional explicit `cotangent` source of `grad` node `node`.
    pub fn adjoint_cotangent(node: &Node) -> Option<&Source> {
        match node.inputs.get("cotangent") {
            Some(Binding::Now(src)) => Some(src),
            _ => None,
        }
    }

    /// The differentiation target source for output port `port` of `grad` node
    /// `node`.
    pub fn adjoint_target<'a>(node: &'a Node, port: &str) -> Option<&'a Source> {
        let key = format!("wrt:{port}");
        match node.inputs.get(&key) {
            Some(Binding::Now(src)) => Some(src),
            _ => None,
        }
    }
    /// The node and port that produce what `node.port` names: a node's
    /// own port; a repeated node's last time's (`grow.result` is
    /// `grow/12.result`); a placed graph's output (`kept.count`), by the
    /// node inside it that gives it; or the graph's own output named
    /// `node`, as `node.result`. `None` when the name is none of these.
    pub fn producer(&self, node: &NodeId, port: &str) -> Option<(NodeId, String)> {
        if self.node(node).is_some() {
            return Some((node.clone(), port.to_owned()));
        }
        // The last time may itself be a placed graph, whose output the
        // node inside it gives.
        if let Some((_, last)) = self.repeated.iter().find(|(name, _)| *name == node.0) {
            return self.producer(last, port);
        }
        let wired = |source: &Source| match source {
            Source::Node { node, port } => Some((node.clone(), port.clone())),
            Source::External(_) => None,
        };
        if let Some((_, outputs)) = self.placed.iter().find(|(id, _)| *id == node.0) {
            let (_, source) = outputs.iter().find(|(name, _)| name == port)?;
            return wired(source);
        }
        if port == "result" {
            let (_, source) = self.outputs.iter().find(|(name, _)| *name == node.0)?;
            return wired(source);
        }
        None
    }

    /// The first declared output.
    pub fn primary_output(&self) -> Option<&(String, Source)> {
        self.outputs.first()
    }

    /// Looks up a node.
    pub fn node(&self, id: &NodeId) -> Option<&Node> {
        self.nodes.iter().find(|node| &node.id == id)
    }

    /// Node index by name; an evaluation builds it once for lookups.
    pub fn index(&self) -> BTreeMap<&NodeId, usize> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(at, node)| (&node.id, at))
            .collect()
    }

    /// The nodes a frame runs: what something reads. Every output's node
    /// (a file's too), every state's (what a `<~` carries and the source it
    /// starts from), every node an `awake` reads, the nodes in `also`
    /// (those pinned to be read), and every node they read through `<-`,
    /// in turn. A node none of them reads computes nothing anyone sees, so
    /// it does not run. Every node is taken as awake: see
    /// [`Graph::read_awake`].
    pub fn read_through(&self, also: impl IntoIterator<Item = NodeId>) -> BTreeSet<NodeId> {
        self.read_awake(also, &BTreeSet::new())
    }

    /// [`Graph::read_through`] with the nodes in `asleep` asleep: each is
    /// still reached, as its readers take what it last gave, but what it
    /// reads is reached only through another reader.
    pub fn read_awake(
        &self,
        also: impl IntoIterator<Item = NodeId>,
        asleep: &BTreeSet<NodeId>,
    ) -> BTreeSet<NodeId> {
        let mut seeds: BTreeSet<NodeId> = also.into_iter().collect();
        for node in &self.nodes {
            for awake in &node.awake {
                if let Source::Node { node, .. } = &awake.source {
                    seeds.insert(node.clone());
                }
            }
        }
        for (_, source) in &self.outputs {
            if let Source::Node { node, .. } = source {
                seeds.insert(node.clone());
            }
        }
        for node in &self.nodes {
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, initial, ..
                } = binding
                {
                    for source in [source, initial] {
                        if let Source::Node { node, .. } = source {
                            seeds.insert(node.clone());
                        }
                    }
                }
            }
        }
        self.read_by_awake(seeds, asleep)
    }

    /// The nodes a headless state step runs: every state producer and its
    /// initial source (`<~`), `also`, what they read through `<-` while
    /// awake, and any `awake` row producer of the nodes reached. Unasked
    /// graph outputs (`picture`, `sound`) and the subgraphs only they read
    /// stay untouched.
    pub fn read_state_awake(
        &self,
        also: impl IntoIterator<Item = NodeId>,
        asleep: &BTreeSet<NodeId>,
    ) -> BTreeSet<NodeId> {
        let mut seeds: BTreeSet<NodeId> = also.into_iter().collect();
        for node in &self.nodes {
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, initial, ..
                } = binding
                {
                    for source in [source, initial] {
                        if let Source::Node { node, .. } = source {
                            seeds.insert(node.clone());
                        }
                    }
                }
            }
        }
        let mut reached = self.read_by_awake(seeds, asleep);
        let at = self.index();
        loop {
            let mut awake_seeds = BTreeSet::new();
            for id in &reached {
                let Some(node) = at.get(id).map(|idx| &self.nodes[*idx]) else {
                    continue;
                };
                for awake in &node.awake {
                    if let Source::Node { node: source, .. } = &awake.source
                        && !reached.contains(source)
                    {
                        awake_seeds.insert(source.clone());
                    }
                }
            }
            if awake_seeds.is_empty() {
                return reached;
            }
            reached.extend(self.read_by_awake(awake_seeds, asleep));
        }
    }

    /// `seeds` and every node they read through `<-`, in turn.
    pub fn read_by(&self, seeds: BTreeSet<NodeId>) -> BTreeSet<NodeId> {
        self.read_by_awake(seeds, &BTreeSet::new())
    }

    /// [`Graph::read_by`], reading nothing through the nodes in `asleep`.
    fn read_by_awake(
        &self,
        seeds: BTreeSet<NodeId>,
        asleep: &BTreeSet<NodeId>,
    ) -> BTreeSet<NodeId> {
        let at = self.index();
        let mut read = seeds;
        let mut frontier: Vec<NodeId> = read.iter().cloned().collect();
        while let Some(id) = frontier.pop() {
            if asleep.contains(&id) {
                continue;
            }
            let Some(node) = at.get(&id).map(|at| &self.nodes[*at]) else {
                continue;
            };
            for binding in node.inputs.values() {
                if let Binding::Now(Source::Node { node: producer, .. }) = binding
                    && read.insert(producer.clone())
                {
                    frontier.push(producer.clone());
                }
            }
        }
        read
    }

    /// What an external reads while the caller supplies nothing for it.
    pub fn fallback(&self, external: &str) -> Option<&Source> {
        self.fallbacks
            .iter()
            .find(|(name, _)| name == external)
            .map(|(_, source)| source)
    }

    /// What node `id` reads across evaluations: whether it holds state
    /// (a port reads it `<~`, as the last evaluation committed it), the
    /// nodes holding state it reads `<-` (their new state, made earlier in
    /// this evaluation), and the nodes it reads `<~` (as the last
    /// evaluation committed them). `None` for no such node.
    pub fn reads(&self, id: &NodeId) -> Option<Reads> {
        let node = self.node(id)?;
        let holds = |n: &NodeId| {
            self.nodes.iter().any(|other| {
                other.inputs.values().any(|binding| {
                    matches!(binding, Binding::Previous { source: Source::Node { node, .. }, .. } if node == n)
                })
            })
        };
        let mut reads = Reads {
            holds_state: holds(id),
            ..Reads::default()
        };
        for binding in node.inputs.values() {
            match binding {
                Binding::Now(Source::Node { node: from, .. }) if from != id && holds(from) => {
                    if !reads.new_state.contains(from) {
                        reads.new_state.push(from.clone());
                    }
                }
                Binding::Previous {
                    source: Source::Node { node: from, .. },
                    ..
                } if from != id && !reads.committed.contains(from) => {
                    reads.committed.push(from.clone());
                }
                _ => {}
            }
        }
        reads.new_state.sort();
        reads.committed.sort();
        Some(reads)
    }

    /// The nodes whose outputs reach only what is shown: no state reads
    /// them, through any chain of nodes (a `<~` source or its initial
    /// value), nor any output outside `presented`, the outputs an
    /// interface shows or plays and keeps nothing of. What such a node
    /// computes is seen and not kept, so a run of it may differ from the
    /// next by a device's rounding and nothing that follows depends on
    /// which.
    pub fn shown_only(&self, presented: &BTreeSet<String>) -> BTreeSet<NodeId> {
        let mut kept: BTreeSet<NodeId> = BTreeSet::new();
        let mut frontier: Vec<NodeId> = Vec::new();
        let keep = |source: &Source, kept: &mut BTreeSet<NodeId>, frontier: &mut Vec<NodeId>| {
            if let Source::Node { node, .. } = source
                && kept.insert(node.clone())
            {
                frontier.push(node.clone());
            }
        };
        for node in &self.nodes {
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, initial, ..
                } = binding
                {
                    keep(source, &mut kept, &mut frontier);
                    keep(initial, &mut kept, &mut frontier);
                }
            }
        }
        let kept_outputs = self
            .outputs
            .iter()
            .filter(|(name, _)| !presented.contains(name));
        for (_, source) in kept_outputs.chain(&self.fallbacks) {
            keep(source, &mut kept, &mut frontier);
        }
        let index = self.index();
        while let Some(id) = frontier.pop() {
            let Some(&at) = index.get(&id) else {
                continue;
            };
            for binding in self.nodes[at].inputs.values() {
                if let Binding::Now(source) = binding {
                    keep(source, &mut kept, &mut frontier);
                }
            }
        }
        self.nodes
            .iter()
            .map(|node| node.id.clone())
            .filter(|id| !kept.contains(id))
            .collect()
    }

    /// Checks names and dependencies and returns node indices in an order
    /// where every producer precedes its consumers.
    pub fn order(&self) -> Result<Vec<usize>, GraphError> {
        let mut names = std::collections::BTreeSet::new();
        for name in self
            .externals
            .iter()
            .map(String::as_str)
            .chain(self.nodes.iter().map(|node| node.id.0.as_str()))
        {
            if !names.insert(name) {
                return Err(GraphError::DuplicateName(name.to_owned()));
            }
        }
        let index = self.index();
        let index_of = |id: &NodeId| index.get(id).copied();
        for node in &self.nodes {
            for (port, binding) in &node.inputs {
                let sources: Vec<&Source> = match binding {
                    Binding::Now(source) => vec![source],
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        if let Source::External(_) = source {
                            return Err(GraphError::FeedbackNeedsNode {
                                node: node.id.clone(),
                                port: port.clone(),
                            });
                        }
                        vec![source, initial]
                    }
                };
                for source in sources {
                    let known = match source {
                        Source::External(name) => self.externals.contains(name),
                        Source::Node { node, .. } => index_of(node).is_some(),
                    };
                    if !known {
                        // Every name, for the closest-match suggestion.
                        let near = match source {
                            Source::Node { node, .. } => entelechy_abi::names::nearest(
                                &node.0,
                                self.nodes.iter().map(|n| n.id.0.as_str()),
                            ),
                            Source::External(name) => entelechy_abi::names::nearest(
                                name,
                                self.externals.iter().map(String::as_str),
                            ),
                        }
                        .map(str::to_owned);
                        return Err(GraphError::UnknownSource {
                            node: node.id.clone(),
                            port: port.clone(),
                            source: source.clone(),
                            near,
                        });
                    }
                }
            }
        }
        // A state's migration is the state's: its `<~` readers name at most
        // one between them.
        let mut migrations: Vec<(&Source, &KernelId)> = Vec::new();
        for node in &self.nodes {
            for binding in node.inputs.values() {
                let Binding::Previous {
                    source,
                    migration: Some(kernel),
                    ..
                } = binding
                else {
                    continue;
                };
                let first = migrations
                    .iter()
                    .find(|(state, _)| *state == source)
                    .map(|(_, first)| *first);
                if first.is_none() {
                    migrations.push((source, kernel));
                }
                if let Some(first) = first
                    && first != kernel
                {
                    return Err(GraphError::TwoMigrations {
                        state: source.clone(),
                        first: first.clone(),
                        second: kernel.clone(),
                    });
                }
            }
        }
        for (name, source) in &self.fallbacks {
            let known = self.externals.contains(name)
                && match source {
                    Source::External(other) => self.externals.contains(other),
                    Source::Node { node, .. } => index_of(node).is_some(),
                };
            if !known {
                return Err(GraphError::UnknownOutput(source.clone()));
            }
        }
        if self.outputs.is_empty() {
            return Err(GraphError::NoOutput);
        }
        for (_, source) in &self.outputs {
            let known = match source {
                Source::External(name) => self.externals.contains(name),
                Source::Node { node, .. } => index_of(node).is_some(),
            };
            if !known {
                return Err(GraphError::UnknownOutput(source.clone()));
            }
        }

        // Depth-first topological sort with cycle detection.
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            None,
            Active,
            Done,
        }
        // What each node waits for, computed once. An external with a
        // fallback waits for the node the fallback reads, supplied or not.
        let producer = |source: &Source| match source {
            Source::Node { node, .. } => index_of(node),
            Source::External(name) => match self.fallback(name) {
                Some(Source::Node { node, .. }) => index_of(node),
                _ => None,
            },
        };
        let waits_for: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|node| {
                node.inputs
                    .values()
                    .filter_map(|binding| match binding {
                        Binding::Now(source)
                        | Binding::Previous {
                            initial: source, ..
                        } => producer(source),
                    })
                    .collect()
            })
            .collect();
        let mut marks = vec![Mark::None; self.nodes.len()];
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for root in 0..self.nodes.len() {
            if marks[root] != Mark::None {
                continue;
            }
            marks[root] = Mark::Active;
            stack.push((root, 0));
            while let Some((current, next_input)) = stack.last().copied() {
                // `Previous` sources read committed state and add no
                // dependency; their initial sources do.
                let dependencies = &waits_for[current];
                if next_input < dependencies.len() {
                    stack.last_mut().expect("stack is non-empty").1 += 1;
                    let dependency = dependencies[next_input];
                    match marks[dependency] {
                        Mark::None => {
                            marks[dependency] = Mark::Active;
                            stack.push((dependency, 0));
                        }
                        Mark::Active => {
                            let start = stack
                                .iter()
                                .position(|(index, _)| *index == dependency)
                                .unwrap_or(0);
                            let cycle = stack[start..]
                                .iter()
                                .map(|(index, _)| self.nodes[*index].id.clone())
                                .chain(std::iter::once(self.nodes[dependency].id.clone()))
                                .collect();
                            return Err(GraphError::Cycle(cycle));
                        }
                        Mark::Done => {}
                    }
                } else {
                    marks[current] = Mark::Done;
                    order.push(current);
                    stack.pop();
                }
            }
        }
        Ok(order)
    }

    /// Execution schedule over the validated graph for device backends:
    /// validates via [`Graph::order`] and applies [`Graph::schedule_for_device`].
    pub fn execution_order(&self) -> Result<Vec<usize>, GraphError> {
        let canonical = self.order()?;
        Ok(self.schedule_for_device(&canonical))
    }

    /// Reorders a validated canonical topological `canonical` order for a
    /// device backend when the graph contains dynamic `domain = value(port)`
    /// readbacks: count-producing chains run first (priority 2, triggering
    /// async readback prefetch before heavy work), independent GPU passes run
    /// in the middle (priority 1, hiding readback latency), and `value(port)`
    /// consumers run last (priority 0). Graphs without `value(...)` domains
    /// return `canonical` unchanged.
    pub fn schedule_for_device(&self, canonical: &[usize]) -> Vec<usize> {
        self.schedule_for_device_with(canonical, |_, _| {})
    }

    /// Like [`Graph::schedule_for_device`], additionally hoisting producers of
    /// any input ports reported by `host_read_ports` (inputs a device backend
    /// reads in Host memory) to priority 2 and deferring their consumers to
    /// priority 0 so async readback overlaps behind independent GPU work.
    pub fn schedule_for_device_with(
        &self,
        canonical: &[usize],
        mut host_read_ports: impl FnMut(&Node, &mut dyn FnMut(&str)),
    ) -> Vec<usize> {
        let n = self.nodes.len();
        let index = self.index();
        let producer = |source: &Source| match source {
            Source::Node { node, .. } => index.get(node).copied(),
            Source::External(name) => match self.fallback(name) {
                Some(Source::Node { node, .. }) => index.get(node).copied(),
                _ => None,
            },
        };
        let mut is_value_consumer = vec![false; n];
        let mut feeds_value = vec![false; n];
        let mut any_value_domain = false;
        for (u, node) in self.nodes.iter().enumerate() {
            if let Some(DomainSpec::Expr(expr)) = &node.domain {
                let reads = expr.values_read();
                if !reads.is_empty() {
                    any_value_domain = true;
                    is_value_consumer[u] = true;
                    for (port, _) in reads {
                        if let Some(Binding::Now(source)) = node.inputs.get(&port)
                            && let Some(src_idx) = producer(source)
                        {
                            feeds_value[src_idx] = true;
                        }
                    }
                }
            }
            let mut hoisted = false;
            host_read_ports(node, &mut |port| {
                if let Some(Binding::Now(source)) = node.inputs.get(port)
                    && let Some(src_idx) = producer(source)
                {
                    feeds_value[src_idx] = true;
                    hoisted = true;
                }
            });
            if hoisted {
                any_value_domain = true;
                is_value_consumer[u] = true;
            }
        }
        if !any_value_domain {
            return canonical.to_vec();
        }
        let waits_for: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|node| {
                node.inputs
                    .values()
                    .filter_map(|binding| match binding {
                        Binding::Now(source)
                        | Binding::Previous {
                            initial: source, ..
                        } => producer(source),
                    })
                    .collect()
            })
            .collect();
        // Propagate `feeds_value` backward through all transitive dependencies.
        let mut rev_stack: Vec<usize> = (0..n).filter(|&u| feeds_value[u]).collect();
        while let Some(u) = rev_stack.pop() {
            for &dep in &waits_for[u] {
                if !feeds_value[dep] {
                    feeds_value[dep] = true;
                    rev_stack.push(dep);
                }
            }
        }
        // Build deduplicated forward adjacency and in-degrees.
        let mut dfs_rank = vec![0usize; n];
        for (pos, &node_idx) in canonical.iter().enumerate() {
            dfs_rank[node_idx] = pos;
        }
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_deg = vec![0usize; n];
        for (u, deps) in waits_for.iter().enumerate() {
            let mut seen_deps: Vec<usize> = deps.clone();
            seen_deps.sort_unstable();
            seen_deps.dedup();
            in_deg[u] = seen_deps.len();
            for dep in seen_deps {
                consumers[dep].push(u);
            }
        }
        let priority_of = |u: usize| -> u8 {
            if feeds_value[u] {
                2
            } else if !is_value_consumer[u] {
                1
            } else {
                0
            }
        };
        let mut ready = std::collections::BinaryHeap::new();
        for u in 0..n {
            if in_deg[u] == 0 {
                ready.push((priority_of(u), std::cmp::Reverse(dfs_rank[u]), u));
            }
        }
        let mut scheduled = Vec::with_capacity(n);
        while let Some((_, _, u)) = ready.pop() {
            scheduled.push(u);
            for &v in &consumers[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.push((priority_of(v), std::cmp::Reverse(dfs_rank[v]), v));
                }
            }
        }
        debug_assert_eq!(scheduled.len(), n);
        scheduled
    }
}
