//! Public evaluation reports, placement summaries, plan entries, and handle
//! holdings returned by [`super::Evaluator`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use entelechy_abi::{Domain, Handle};
use entelechy_kernel::KernelId;

use crate::{Binding, NodeId};

/// The nodes an evaluation reused: those of its plan it reached, in order,
/// but the ones it ran or left running off the frame. The plan's names are
/// shared, so a frame that reuses most of a large graph lists them without
/// copying them.
#[derive(Clone)]
pub struct Reused {
    names: Arc<Vec<NodeId>>,
    /// Places in `names` not reused, in order.
    absent: Vec<u32>,
}

impl Reused {
    pub(super) fn new(names: Arc<Vec<NodeId>>, absent: Vec<u32>) -> Self {
        Self { names, absent }
    }

    /// How many nodes were reused.
    pub fn len(&self) -> usize {
        self.names.len() - self.absent.len()
    }

    /// Whether none was.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The nodes reused, in evaluation order.
    pub fn iter(&self) -> impl Iterator<Item = &NodeId> + '_ {
        let mut absent = self.absent.iter().copied().peekable();
        self.names.iter().enumerate().filter_map(move |(at, id)| {
            if absent.peek() == Some(&(at as u32)) {
                absent.next();
                None
            } else {
                Some(id)
            }
        })
    }

    /// Whether `id` was reused.
    pub fn contains(&self, id: &NodeId) -> bool {
        self.iter().any(|node| node == id)
    }

    /// The nodes reused, as a list of their own.
    pub fn to_vec(&self) -> Vec<NodeId> {
        self.iter().cloned().collect()
    }
}

impl fmt::Debug for Reused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for Reused {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for Reused {}

impl PartialEq<Vec<NodeId>> for Reused {
    fn eq(&self, other: &Vec<NodeId>) -> bool {
        self.iter().eq(other.iter())
    }
}

/// The groups that ran as one Kernel, each the executing node and the nodes
/// it absorbed: the plan's, shared, read as a slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fusions(pub(super) Arc<Vec<(NodeId, Vec<NodeId>)>>);

impl std::ops::Deref for Fusions {
    type Target = [(NodeId, Vec<NodeId>)];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl PartialEq<Vec<(NodeId, Vec<NodeId>)>> for Fusions {
    fn eq(&self, other: &Vec<(NodeId, Vec<NodeId>)>) -> bool {
        *self.0 == *other
    }
}

/// What one evaluation did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// The graph output image, owned by the evaluator's cache.
    pub output: Handle,
    /// Nodes that executed, in evaluation order.
    pub executed: Vec<NodeId>,
    /// Nodes whose cached outputs were reused.
    pub reused: Reused,
    /// How many groups the evaluation bound to find their keys: every group
    /// it reached, or, on a frame that leans on the last, those that move
    /// and those that read an output changed on this frame.
    pub bound: usize,
    /// Sources whose state advanced in this evaluation's commit.
    pub committed: Vec<(NodeId, String)>,
    /// Every declared output by name.
    pub outputs: Vec<(String, Handle)>,
    /// Groups that ran as one Kernel: the executing node and the nodes it
    /// absorbed.
    pub fused: Fusions,
    /// Each executed node's Kernel time, in evaluation order: the execute
    /// call (a GPU submission), or the device clock under a measured
    /// profile.
    pub timings: Vec<(NodeId, std::time::Duration)>,
    /// Each node that kept the frame's thread waiting for the device, and
    /// for how long, in evaluation order: binding it (a `value` it reads)
    /// or running it (an input brought from the device, a producer made
    /// again). What waits besides, at the frame's end, is no node's.
    pub waits: Vec<(NodeId, std::time::Duration)>,
    /// Each executed node's runs in the clocked frame, in evaluation order:
    /// those the device was given between its marks
    /// ([`entelechy_kernel::Runtime::clock_mark`]), which the frame's clock
    /// times once the device has done them.
    pub clocked: Vec<(NodeId, std::ops::Range<usize>)>,
    /// Where each executed node ran, in evaluation order.
    pub placements: Vec<Placed>,
    /// State ports carried into a new layout by their migration Kernel.
    pub migrated: Migrated,
    /// State ports whose layout changed with no migration, restarted from
    /// the initial source, with why.
    pub reset: Reset,
    /// `async` nodes with a run in flight; their readers took the last
    /// output.
    pub pending: Vec<NodeId>,
    /// `async` nodes whose run landed before this evaluation's nodes ran.
    pub landed: Vec<NodeId>,
    /// Groups a backend refused to run fused, found since the last
    /// report: they run apart until one of their Kernels changes.
    pub refused: Vec<Refused>,
    /// Nodes whose cached outputs were let go to make room in the Host:
    /// a later frame that asks for one runs it again. Above zero frame
    /// after frame, the scene holds more than the Host's budget.
    pub let_go: usize,
}

/// Summary of one headless causal state step ([`super::Evaluator::evaluate_state`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateStep {
    /// Nodes that executed, in evaluation order.
    pub executed: Vec<NodeId>,
    /// Nodes whose cached outputs were reused.
    pub reused: Reused,
    /// Sources whose state advanced in this step's commit.
    pub committed: Vec<(NodeId, String)>,
    /// `async` nodes with a run in flight; their readers took the last output.
    pub pending: Vec<NodeId>,
    /// Nodes whose cached outputs were let go to make room in the Host.
    pub let_go: usize,
}

/// A group a backend took Kernel by Kernel but refused fused: the node
/// it would have run as, the nodes in it, and the backend's reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The node the group would have run as.
    pub node: NodeId,
    /// The group's nodes, the node it would have run as first.
    pub members: Vec<NodeId>,
    /// The backend's reason.
    pub reason: String,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let members = self
            .members
            .iter()
            .map(|node| format!("`{node}`"))
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "fusing {members} into `{}` was refused by the backend, so they run apart until one of their Kernels changes: {}",
            self.node, self.reason
        )
    }
}

/// Where one node ran; see [`Report::placements`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    /// The node.
    pub node: NodeId,
    /// The backend that ran it.
    pub backend: &'static str,
    /// Why the main backend did not run it, if so.
    pub routed: Option<entelechy_kernel::Routed>,
    /// Bytes moved from Host memory to a device.
    pub uploaded: u64,
    /// Bytes moved from a device to Host memory.
    pub downloaded: u64,
    /// Total storage bytes of unique input Fields bound to this run.
    pub read_bytes: u64,
    /// Total storage bytes of output Fields written by this run.
    pub written_bytes: u64,
    /// Elements processed by this run.
    pub elements: u64,
    /// Device-resident input bytes that held a small (`<= 64`-element) run on
    /// the device instead of routing it to the ordered backend; `0` otherwise.
    pub held_on_device: u64,
}

/// State ports carried into a new layout: the reading node, its port,
/// and the Kernel that carried it.
pub type Migrated = Vec<(NodeId, String, KernelId)>;

/// State ports restarted from their initial source: the reading node,
/// its port, and why.
pub type Reset = Vec<(NodeId, String, String)>;

/// A Field the evaluator holds ([`super::Evaluator::holdings`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Holding {
    /// The node whose output or state port holds it.
    pub node: NodeId,
    /// The port.
    pub port: String,
    /// The Field.
    pub handle: Handle,
    /// What it is held as.
    pub held: Held,
}

/// What a Field is held as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Held {
    /// A node's cached output.
    Output,
    /// A port's committed state.
    State,
    /// State the frame in flight replaced, held until it is confirmed.
    Back,
}

/// One executing unit as the planner sees it, for inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanEntry {
    /// The node that executes.
    pub node: NodeId,
    /// The Kernel it runs; a fused group runs a detached fused version.
    pub kernel: KernelId,
    /// Producers inlined into it.
    pub absorbed: Vec<NodeId>,
    /// Producers fused elsewhere whose count or size it reads from the
    /// extent the plan knows, as they are not stored for it.
    pub counted: Vec<NodeId>,
    /// The producers only this group reads that run on their own, each
    /// with why fusion left it apart.
    pub apart: Vec<(NodeId, String)>,
    /// The bindings the group executes with, absorbed producers' inputs
    /// renamed `producer/port`.
    pub inputs: BTreeMap<String, Binding>,
    /// The explicit or planned domain, when known before execution.
    pub domain: Option<Domain>,
}
