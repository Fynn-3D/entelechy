//! Why an evaluation stopped, as data naming the node, port and Kernel.

use super::*;

/// Why evaluation stopped. Nodes evaluated before the failure keep their
/// new results, the failing node its last one; no state is committed.
#[derive(Clone, Debug, PartialEq)]
pub enum EvaluateError {
    /// The graph is malformed.
    Graph(GraphError),
    /// A node binds a Kernel that is not published.
    UnknownKernel {
        /// The node.
        node: NodeId,
        /// The missing Kernel.
        kernel: KernelId,
        /// The published id it was probably meant to be.
        near: Option<String>,
        /// Why its document was refused, when its caller knows: what a
        /// session says of the Kernel it could not publish.
        refused: Option<String>,
    },
    /// The caller did not supply a declared external image.
    MissingExternal {
        /// The node that needs it.
        node: NodeId,
        /// The external name.
        name: String,
    },
    /// A manifest input has no binding.
    UnboundInput {
        /// The node.
        node: NodeId,
        /// The port.
        port: String,
    },
    /// A binding or parameter names something the manifest does not have.
    UnknownPort {
        /// The node.
        node: NodeId,
        /// The port or parameter.
        port: String,
        /// The port or parameter it was probably meant to be.
        near: Option<String>,
    },
    /// A parameter override has the wrong type.
    ParamType {
        /// The node.
        node: NodeId,
        /// The parameter.
        name: String,
        /// Declared type, as the Kernel names it.
        expected: String,
        /// The value given.
        actual: String,
    },
    /// A source refers to an output port the producer does not declare.
    UnknownOutput {
        /// The producer.
        node: NodeId,
        /// The port.
        port: String,
        /// The output it was probably meant to be.
        near: Option<String>,
    },
    /// A node has no image inputs and no explicit domain.
    NoDomain(NodeId),
    /// A node reads outputs let go to make room in the Host, and they were
    /// let go again as soon as they were made.
    NoRoomToMakeAgain(NodeId),
    /// The Kernel failed while executing.
    Execution {
        /// The node.
        node: NodeId,
        /// The failure.
        error: ExecutionError,
    },
    /// A reduction node was given a `domain`.
    ReduceDomain(NodeId),
    /// A node's `domain` expression could not be resolved.
    Domain {
        /// The node.
        node: NodeId,
        /// What is wrong.
        message: String,
    },
    /// A write or a reset named an output no `<~` binding reads.
    NotState {
        /// The producer.
        node: NodeId,
        /// The port.
        port: String,
    },
    /// A write supplied the wrong number of words for the port.
    WordCount {
        /// The producer.
        node: NodeId,
        /// The port.
        port: String,
        /// Words the port holds.
        expected: usize,
        /// Words supplied.
        found: usize,
    },
    /// A port is bound to a resource of the other kind, or to a Field with
    /// a different element layout.
    PortKind {
        /// The node.
        node: NodeId,
        /// The port.
        port: String,
        /// What is wrong.
        message: String,
    },
    /// A `<~` port's migration Kernel could not carry its state over.
    Migration {
        /// The node reading the state.
        node: NodeId,
        /// The port.
        port: String,
        /// The migration Kernel.
        kernel: KernelId,
        /// What went wrong.
        message: String,
    },
    /// A fused group could not be prepared by the backend.
    Fusion {
        /// The consuming node.
        node: NodeId,
        /// The failure.
        message: String,
    },
    /// A requirement of the graph does not hold; nothing ran.
    Requirement(String),
    /// Synthesizing or expanding an in-graph `grad` node failed.
    Adjoint {
        /// The `grad` node (or offending upstream node).
        node: NodeId,
        /// What went wrong.
        message: String,
    },
    /// The Host rejected a resource operation.
    Host(HostError),
}

impl EvaluateError {
    /// The node the failure belongs to, if any.
    pub fn node(&self) -> Option<&NodeId> {
        match self {
            Self::UnknownKernel { node, .. }
            | Self::MissingExternal { node, .. }
            | Self::UnboundInput { node, .. }
            | Self::UnknownPort { node, .. }
            | Self::ParamType { node, .. }
            | Self::UnknownOutput { node, .. }
            | Self::NoDomain(node)
            | Self::NoRoomToMakeAgain(node)
            | Self::Execution { node, .. }
            | Self::Domain { node, .. }
            | Self::NotState { node, .. }
            | Self::WordCount { node, .. }
            | Self::Fusion { node, .. }
            | Self::ReduceDomain(node)
            | Self::PortKind { node, .. }
            | Self::Migration { node, .. }
            | Self::Adjoint { node, .. } => Some(node),
            Self::Graph(_) | Self::Requirement(_) | Self::Host(_) => None,
        }
    }
}

impl fmt::Display for EvaluateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "{error}"),
            Self::Requirement(message) => write!(f, "the graph's requirement {message}"),
            Self::UnknownKernel {
                node,
                kernel,
                near,
                refused: Some(why),
            } => write!(
                f,
                "node `{node}` binds `{kernel}`, which is not published: its document was refused: {why}{}",
                suggest(near)
            ),
            Self::UnknownKernel {
                node,
                kernel,
                near,
                refused: None,
            } => write!(
                f,
                "node `{node}` binds `{kernel}`, which is not published{}",
                suggest(near)
            ),
            Self::MissingExternal { node, name } => write!(
                f,
                "node `{node}` needs external image `{name}`, which was not supplied"
            ),
            Self::UnboundInput { node, port } => {
                write!(f, "node `{node}` does not bind input `{port}`")
            }
            Self::UnknownPort { node, port, near } => write!(
                f,
                "node `{node}` refers to `{port}`, which its kernel does not declare{}",
                suggest(near)
            ),
            Self::ParamType {
                node,
                name,
                expected,
                actual,
            } => write!(
                f,
                "node `{node}` sets `{name}` to {actual}, but the kernel expects {expected}"
            ),
            Self::UnknownOutput { node, port, near } => {
                write!(f, "node `{node}` has no output `{port}`{}", suggest(near))
            }
            Self::NoRoomToMakeAgain(node) => write!(
                f,
                "node `{node}` reads outputs let go to make room in the Host, and the Host has no room to make them again; give the scene a larger `--memory`"
            ),
            Self::NoDomain(node) => write!(
                f,
                "node `{node}` has no image inputs; add `domain = vec2(width, height);`"
            ),
            Self::Execution { node, error } => write!(f, "node `{node}` failed: {error}"),
            Self::Fusion { node, message } => {
                write!(f, "fused group at `{node}` was rejected: {message}")
            }
            Self::Domain { node, message } => write!(f, "node `{node}`: {message}"),
            Self::NotState { node, port } => {
                write!(f, "`{node}.{port}` is not state: no `<~` binding reads it")
            }
            Self::WordCount {
                node,
                port,
                expected,
                found,
            } => write!(
                f,
                "`{node}.{port}` holds {expected} words; {found} were written"
            ),
            Self::ReduceDomain(node) => write!(
                f,
                "node `{node}` is a reduction, which produces one element; remove its `domain`"
            ),
            Self::PortKind {
                node,
                port,
                message,
            } => write!(f, "node `{node}` port `{port}`: {message}"),
            Self::Migration {
                node,
                port,
                kernel,
                message,
            } => write!(
                f,
                "node `{node}` port `{port}`: its state migration `{kernel}` {message}; the state stays as it was"
            ),
            Self::Adjoint { node, message } => write!(f, "grad node `{node}`: {message}"),
            Self::Host(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for EvaluateError {}

impl From<GraphError> for EvaluateError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<HostError> for EvaluateError {
    fn from(error: HostError) -> Self {
        Self::Host(error)
    }
}
