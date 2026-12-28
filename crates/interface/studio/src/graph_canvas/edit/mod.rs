//! Interactive Node Graph topology editing engine for Studio (`GRAPH` tab):
//!
//! - Field type normalization, compatibility checks (`Image` <-> `Grid<Vec4>`),
//!   and semantic port socket colors.
//! - Live `.esn` wiring, rewiring, primary output routing, and auto-bypass
//!   node deletion through [`entelechy_session::Session::apply_scene_edits`].
//! - Canvas-local draft nodes for half-wired additions that auto-promote
//!   atomically once every required input port is connected.
//! - Per-scene Undo / Redo snapshot stack backed by validated scene texts.

use std::collections::BTreeMap;
#[cfg(feature = "documents")]
use std::collections::BTreeSet;

#[cfg(feature = "documents")]
use entelechy_graph::{Binding, Graph, Source};
use entelechy_session::Session;

use crate::theme::ThemePalette;

use super::{
    GraphCanvas, GraphEdgeHit, GraphLayoutMode, GraphNodeKind, PortDirection,
    point_to_segment_dist2,
};

#[cfg(feature = "documents")]
const MAX_UNDO_STEPS: usize = 64;

mod batch;
mod source;

#[cfg(feature = "documents")]
pub use source::format_source_expr;
#[cfg(feature = "documents")]
use source::*;
pub(super) use source::{
    describe_domain_schema, format_manifest_port_type, structural_domain_schema_key,
};
pub use source::{field_types_compatible, normalize_field_type};
#[cfg(feature = "documents")]
pub(super) use source::{format_output_stmt, is_conventional_feedback_input};
pub(crate) use source::{port_type_color, spawn_subtitle};

/// Compact specification for spawning a new node from the Node Picker / Catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeSpawnSpec {
    /// True for a preset `.esn` subgraph (`graph "..."`), false for a `.ent` Kernel.
    pub is_graph: bool,
    /// Kernel id (`image.blur@1`) or preset graph path (`pkg.entpkg/graphs/foo.esn`).
    pub id: String,
    /// Owning package short name, or `None` for local project documents.
    pub package: Option<String>,
    /// Optional `use "...";` statement required before referencing this Kernel.
    pub use_stmt: Option<String>,
    /// Leading documentation summary, if any.
    pub doc: Option<String>,
    /// Declared input ports `(name, display_type)`.
    pub inputs: Vec<(String, String)>,
    /// Canonical structural input type keys matching `inputs` by index.
    pub in_norm_tys: Vec<String>,
    /// Declared output ports `(name, display_type)`.
    pub outputs: Vec<(String, String)>,
    /// Canonical structural output type keys matching `outputs` by index.
    pub out_norm_tys: Vec<String>,
    /// Declared parameters `(name, type, default)`.
    pub params: Vec<(String, String, String)>,
    /// Optional `@domain(...)` default `.esn` domain expression.
    pub default_domain: Option<String>,
}

impl NodeSpawnSpec {
    /// Returns the structural normalized type key for input port `idx`.
    pub(super) fn in_norm_ty(&self, idx: usize) -> String {
        self.in_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.inputs[idx].1))
    }

    /// Returns the structural normalized type key for output port `idx`.
    pub(super) fn out_norm_ty(&self, idx: usize) -> String {
        self.out_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.outputs[idx].1))
    }
}

/// Optional wire context carried when the user drags a wire into empty space to
/// open the Node Picker and auto-connect the newly placed node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireSpawnContext {
    /// Visible node id where the wire started (`"sim"`, `"in:tex"`, `"out:result"`, or draft id).
    pub anchor_node: String,
    /// Port name on `anchor_node`.
    pub anchor_port: String,
    /// Declared Field type on `anchor_port`.
    pub anchor_ty: String,
    /// Normalized Field type for compatibility checks.
    pub anchor_norm_ty: String,
    /// Direction of `anchor_port` (`Output` means we need a compatible input on the new node).
    pub anchor_dir: PortDirection,
    /// Whether `anchor_node` is currently an uncommitted canvas draft node.
    pub anchor_is_draft: bool,
}

/// One draft input connection waiting inside an uncommitted canvas [`DraftNode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftBinding {
    /// Producing visible node id (`"init"`, `"in:tex"`, or another draft node id).
    pub src_node: String,
    /// Producing output port name.
    pub src_port: String,
    /// `.esn` source expression (`"init.result"` or `"tex"`).
    pub src_expr: String,
    /// True when this input carries `<~` previous-frame state feedback (e.g. a draft self-loop).
    pub is_state: bool,
    /// Optional explicit `from <init_expr>` initializer captured for `<~` state feedback.
    pub init_expr: Option<String>,
}

/// An uncommitted node staged on the Studio canvas until its required input
/// ports are wired and atomically promoted into `.esn`.
#[derive(Clone, Debug)]
pub struct DraftNode {
    /// Unique `.esn` node identifier allocated when placed.
    pub id: String,
    /// True for a preset `.esn` subgraph (`graph "..."`), false for a `.ent` Kernel.
    pub is_graph: bool,
    /// Kernel id (`image.blur@1`) or preset path (`pkg.entpkg/graphs/foo.esn`).
    pub target_id: String,
    /// Optional `use "...";` statement needed in `scene.esn`.
    pub use_stmt: Option<String>,
    /// Short card subtitle.
    pub sub: String,
    /// Optional leading `///` documentation summary from Catalog/Kernel.
    pub doc: Option<String>,
    /// World-space top-left X coordinate where the user placed this draft.
    pub world_x: f32,
    /// World-space top-left Y coordinate where the user placed this draft.
    pub world_y: f32,
    /// Declared input ports `(name, display_type)`.
    pub in_ports: Vec<(String, String)>,
    /// Canonical structural input type keys matching `in_ports` by index.
    pub in_norm_tys: Vec<String>,
    /// Declared output ports `(name, display_type)`.
    pub out_ports: Vec<(String, String)>,
    /// Canonical structural output type keys matching `out_ports` by index.
    pub out_norm_tys: Vec<String>,
    /// Declared parameters `(name, type, default)`.
    pub params: Vec<(String, String, String)>,
    /// Input port bindings currently attached to this draft.
    pub bound_inputs: BTreeMap<String, DraftBinding>,
    /// Preserved non-input node members (e.g. tuned literal params like `amp = 2.84;`)
    /// carried across live-to-draft demotion and copy/paste.
    pub extra_members: Vec<String>,
    /// Downstream rewires queued to apply atomically when this draft promotes:
    /// `(dst_visible_id, dst_port_name, draft_output_port)`.
    pub deferred_outs: Vec<(String, String, String)>,
}

impl DraftNode {
    /// Returns the structural normalized type key for input port `idx`.
    pub(super) fn in_norm_ty(&self, idx: usize) -> String {
        self.in_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.in_ports[idx].1))
    }

    /// Returns the structural normalized type key for output port `idx`.
    pub(super) fn out_norm_ty(&self, idx: usize) -> String {
        self.out_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.out_ports[idx].1))
    }
}

/// Snapshot pair stored in the Studio graph Undo / Redo stack.
#[derive(Clone, Debug)]
pub(super) struct GraphUndoEntry {
    #[cfg(feature = "documents")]
    pub(super) before: String,
    #[cfg(feature = "documents")]
    pub(super) after: String,
    pub(super) summary: String,
}

/// Input binding entry stored in a copied node, preserving both `<-` and `<~`.
#[cfg(feature = "documents")]
#[derive(Clone, Debug)]
enum ClipboardBinding {
    Now {
        port: String,
        raw_expr: String,
        internal: Option<(String, String)>,
    },
    Previous {
        port: String,
        src_expr: String,
        src_internal: Option<(String, String)>,
        init_expr: String,
        init_internal: Option<(String, String)>,
        migration: Option<String>,
    },
}

/// One node copied into the canvas-local clipboard (`Ctrl+C` / `Ctrl+D`).
#[derive(Clone, Debug)]
pub(super) struct ClipboardNode {
    #[cfg(feature = "documents")]
    orig_id: String,
    #[cfg(feature = "documents")]
    is_draft: bool,
    #[cfg(feature = "documents")]
    is_graph: bool,
    #[cfg(feature = "documents")]
    target_id: String,
    #[cfg(feature = "documents")]
    use_stmt: Option<String>,
    #[cfg(feature = "documents")]
    sub: String,
    #[cfg(feature = "documents")]
    doc: Option<String>,
    #[cfg(feature = "documents")]
    world_x: f32,
    #[cfg(feature = "documents")]
    world_y: f32,
    #[cfg(feature = "documents")]
    in_ports: Vec<(String, String)>,
    #[cfg(feature = "documents")]
    in_norm_tys: Vec<String>,
    #[cfg(feature = "documents")]
    out_ports: Vec<(String, String)>,
    #[cfg(feature = "documents")]
    out_norm_tys: Vec<String>,
    #[cfg(feature = "documents")]
    params: Vec<(String, String, String)>,
    /// Input wiring preserved verbatim (`<-` and `<~` state feedback) with
    /// internal references recorded for clean multi-node remapping.
    #[cfg(feature = "documents")]
    inputs: Vec<ClipboardBinding>,
    /// Extra member lines preserved verbatim from `.esn` (`domain = ...;`, `gain = ...;`, etc.).
    #[cfg(feature = "documents")]
    extra_members: Vec<String>,
    /// Raw `{ ... }` body when duplicating an inline `node x: kernel { ... }` node.
    #[cfg(feature = "documents")]
    inline_kernel_block: Option<String>,
}

/// Outcome of one interactive topology edit performed on [`GraphCanvas`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphEditOutcome {
    /// Scene `.esn` was atomically validated, written, and hot-synced.
    Committed {
        /// Short human-readable summary for toast and `SESSION` timeline.
        summary: String,
        /// Optional node id to select after the edit.
        select: Option<String>,
    },
    /// Canvas-local draft state changed without mutating `.esn` yet.
    DraftUpdated {
        /// Short human-readable guidance for the user toast.
        summary: String,
        /// Optional draft node id to keep selected.
        select: Option<String>,
    },
    /// Edit was rejected cleanly without touching the live running scene.
    Rejected(String),
}

impl GraphCanvas {
    /// Whether the Undo stack holds at least one graph edit.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether the Redo stack holds at least one undone graph edit.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Summary of the next Undo action, if any.
    pub fn undo_summary(&self) -> Option<&str> {
        self.undo_stack.last().map(|e| e.summary.as_str())
    }

    /// Summary of the next Redo action, if any.
    pub fn redo_summary(&self) -> Option<&str> {
        self.redo_stack.last().map(|e| e.summary.as_str())
    }

    /// Active canvas draft nodes awaiting required input wiring.
    pub fn draft_nodes(&self) -> &[DraftNode] {
        &self.draft_nodes
    }

    /// Returns a draft node by visible id, if present.
    pub fn draft_node(&self, id: &str) -> Option<&DraftNode> {
        self.draft_nodes.iter().find(|d| d.id == id)
    }

    /// Ensures the canvas is in an editable card layout (`Flow` or `Seed`),
    /// switching from celestial star views (`Nebula` / `Ring`) to `Flow`
    /// automatically when the user starts adding or wiring nodes.
    pub fn ensure_editable_card_mode(&mut self) {
        if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
            self.set_mode(GraphLayoutMode::Flow);
        }
    }

    #[cfg(feature = "documents")]
    fn push_undo(&mut self, before: String, after: String, summary: String) {
        if before == after {
            return;
        }
        self.undo_stack.push(GraphUndoEntry {
            before,
            after,
            summary,
        });
        if self.undo_stack.len() > MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    #[cfg(feature = "documents")]
    fn record_committed_scene(&mut self, session: &Session, text: String) {
        self.last_observed_rev = session.position().0;
        let uri = session.scene_display_uri();
        let branch = session
            .multiverse_head()
            .and_then(|(b, ..)| b)
            .unwrap_or("main")
            .to_owned();
        self.last_known_scene = Some((uri, branch, text));
    }

    /// Observes `session` in O(1) steady-frame time (`session.position().0` check)
    /// and captures any external or AI Creation Protocol `compose` `.esn` edit
    /// directly into the shared Studio Undo stack so `Ctrl+Z` reverts AI edits too.
    /// Returns `true` when a new external Undo step was recorded.
    #[cfg(feature = "documents")]
    pub fn observe_scene_changes(&mut self, session: &Session) -> bool {
        let rev = session.position().0;
        let branch = session
            .multiverse_head()
            .and_then(|(b, ..)| b)
            .unwrap_or("main");
        if rev == self.last_observed_rev
            && self
                .last_known_scene
                .as_ref()
                .is_some_and(|(_, b, _)| b == branch)
        {
            return false;
        }
        let prev_rev = self.last_observed_rev;
        self.last_observed_rev = rev;
        if !session.scene_is_writable() {
            self.last_known_scene = None;
            return false;
        }
        let Ok(cur_text) = session.scene_text() else {
            return false;
        };
        let uri = session.scene_display_uri();
        let mut recorded = false;
        if let Some((prev_uri, prev_branch, prev_text)) = &self.last_known_scene
            && *prev_uri == uri
            && *prev_branch == branch
            && *prev_text != cur_text
        {
            let summary = summarize_external_scene_change(session, prev_rev, prev_text, &cur_text);
            self.push_undo(prev_text.clone(), cur_text.clone(), summary);
            recorded = true;
        }
        self.last_known_scene = Some((uri, branch.to_owned(), cur_text));
        if recorded {
            self.prune_stale_draft_refs(session);
        }
        recorded
    }

    /// Observes external/AI scene changes (no-op without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn observe_scene_changes(&mut self, _session: &Session) -> bool {
        false
    }

    #[cfg(feature = "documents")]
    fn bump_drafts(&mut self) {
        self.draft_rev = self.draft_rev.wrapping_add(1);
        self.layout_sig = 0;
        self.cached_graph = None;
        self.invalidate_caches();
    }

    /// Connects producing port `(from_node, from_port)` into consuming port
    /// `(to_node, to_port)`, handling live `.esn` rewiring, primary `output`
    /// routing, and canvas draft auto-promotion transparently.
    #[cfg(feature = "documents")]
    pub fn connect_ports(
        &mut self,
        session: &mut Session,
        from_node: &str,
        from_port: &str,
        to_node: &str,
        to_port: &str,
    ) -> GraphEditOutcome {
        if is_placed_subgraph_node(to_node) {
            return GraphEditOutcome::Rejected(format!(
                "`{to_node}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if to_node.starts_with("in:") {
            return GraphEditOutcome::Rejected("target has no editable input ports".to_owned());
        }
        if from_node.starts_with("out:") {
            return GraphEditOutcome::Rejected("source has no output port".to_owned());
        }

        // Validate structural Field type compatibility from cached visible port metadata.
        let src_ty = self.find_port_type(from_node, from_port, PortDirection::Output);
        let dst_ty = self.find_port_type(to_node, to_port, PortDirection::Input);
        let src_norm = self.find_port_norm_type(from_node, from_port, PortDirection::Output);
        let dst_norm = self.find_port_norm_type(to_node, to_port, PortDirection::Input);
        if let (Some(sn), Some(dn)) = (src_norm.as_deref(), dst_norm.as_deref())
            && !field_types_compatible(sn, dn)
        {
            let st = src_ty.as_deref().unwrap_or(sn);
            let dt = dst_ty.as_deref().unwrap_or(dn);
            return GraphEditOutcome::Rejected(format!(
                "type mismatch: `{from_node}.{from_port}` ({st}) cannot feed `{to_node}.{to_port}` ({dt})"
            ));
        }

        let from_is_draft = self.draft_nodes.iter().any(|d| d.id == from_node);
        let to_is_draft = self.draft_nodes.iter().any(|d| d.id == to_node);
        let src_expr = format_source_expr(from_node, from_port);

        // Case 1: Target is an uncommitted canvas draft node (including draft `<~` self-loops!).
        if to_is_draft {
            let is_self_loop = from_node == to_node;
            if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == to_node) {
                if is_self_loop {
                    let existing_init = draft.bound_inputs.get(to_port).and_then(|prev| {
                        if prev.is_state {
                            prev.init_expr.clone()
                        } else {
                            Some(prev.src_expr.clone())
                        }
                    });
                    draft.bound_inputs.insert(
                        to_port.to_owned(),
                        DraftBinding {
                            src_node: from_node.to_owned(),
                            src_port: from_port.to_owned(),
                            src_expr,
                            is_state: true,
                            init_expr: existing_init,
                        },
                    );
                } else if let Some(prev) = draft.bound_inputs.get_mut(to_port)
                    && prev.is_state
                    && prev.init_expr.is_none()
                    && !from_is_draft
                {
                    // Supplying a committed initial seed onto an already self-looped draft port!
                    prev.init_expr = Some(src_expr);
                } else {
                    draft.bound_inputs.insert(
                        to_port.to_owned(),
                        DraftBinding {
                            src_node: from_node.to_owned(),
                            src_port: from_port.to_owned(),
                            src_expr,
                            is_state: false,
                            init_expr: None,
                        },
                    );
                }
            }
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            let remaining = self
                .draft_node(to_node)
                .map(|d| d.in_ports.len().saturating_sub(d.bound_inputs.len()))
                .unwrap_or(0);
            let msg = if is_self_loop {
                if remaining > 0 {
                    format!("looped {to_node}.{to_port} <~ · {remaining} input(s) left")
                } else {
                    format!("looped {to_node}.{to_port} <~ · wire an initial source to activate")
                }
            } else if remaining > 0 {
                format!("wired {to_node}.{to_port} · {remaining} input(s) left")
            } else {
                format!("wired {to_node}.{to_port} · waiting on upstream draft")
            };
            return GraphEditOutcome::DraftUpdated {
                summary: msg,
                select: Some(to_node.to_owned()),
            };
        }

        // Case 2: Source is a draft node feeding a committed live node or output.
        if from_is_draft {
            if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == from_node) {
                draft
                    .deferred_outs
                    .retain(|(dn, dp, _)| !(dn == to_node && dp == to_port));
                draft.deferred_outs.push((
                    to_node.to_owned(),
                    to_port.to_owned(),
                    from_port.to_owned(),
                ));
            }
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            return GraphEditOutcome::DraftUpdated {
                summary: format!(
                    "queued {from_node}.{from_port} -> {to_node}.{to_port} (connect {from_node} inputs to commit)"
                ),
                select: Some(from_node.to_owned()),
            };
        }

        // Case 3: Live -> Live (or External -> Live / Live -> Output) atomic `.esn` edit.
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        // Self-loops (`paint.result -> paint.prev`) and backward graph cycles
        // (`b.out -> a.prev`) automatically upgrade an already-initialized input
        // port into Entelechy's native temporal state feedback (`<~ ... from ...;`).
        let is_feedback_loop = !to_node.starts_with("out:")
            && !to_node.starts_with("grp:")
            && !from_node.starts_with("in:")
            && !from_node.starts_with("grp:")
            && (from_node == to_node
                || session
                    .graph()
                    .is_some_and(|g| would_create_cycle(g, from_node, to_node)));

        let feedback_stmt = if is_feedback_loop {
            let existing = session
                .graph()
                .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == to_node))
                .and_then(|n| n.inputs.get(to_port));
            match existing {
                Some(Binding::Now(init)) => Some((
                    format!("{to_port} <~ {src_expr} from {init};"),
                    format!("state feedback {to_node}.{to_port} <~ {src_expr} from {init}"),
                )),
                Some(Binding::Previous {
                    initial, migration, ..
                }) => {
                    let stmt = if let Some(mig) = migration {
                        format!("{to_port} <~ {src_expr} from {initial} migrate {mig};")
                    } else {
                        format!("{to_port} <~ {src_expr} from {initial};")
                    };
                    Some((
                        stmt,
                        format!("state feedback {to_node}.{to_port} <~ {src_expr} from {initial}"),
                    ))
                }
                None => {
                    return GraphEditOutcome::Rejected(format!(
                        "connect an initial source into `{to_node}.{to_port}` first, then loop `{from_node}.{from_port}` back for `<~` state feedback"
                    ));
                }
            }
        } else {
            None
        };

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let (edits, summary, focus_id) = if let Some(out_name) = to_node.strip_prefix("out:") {
            let edit = Edit {
                target: Target::Statement {
                    kind: StatementKind::Output,
                    name: out_name.to_owned(),
                },
                text: Some(format_output_stmt(&before, out_name, &src_expr)),
            };
            (
                vec![edit],
                format!("output {out_name} <- {src_expr}"),
                to_node.to_owned(),
            )
        } else if let Some((stmt, sum)) = feedback_stmt {
            let edit = Edit {
                target: Target::Member {
                    node: to_node.to_owned(),
                    member: to_port.to_owned(),
                },
                text: Some(stmt),
            };
            (vec![edit], sum, to_node.to_owned())
        } else {
            let esn_to = to_node.strip_prefix("grp:").unwrap_or(to_node);
            let edit = Edit {
                target: Target::Member {
                    node: esn_to.to_owned(),
                    member: to_port.to_owned(),
                },
                text: Some(format!("{to_port} <- {src_expr};")),
            };
            (
                vec![edit],
                format!("wired {esn_to}.{to_port} <- {src_expr}"),
                to_node.to_owned(),
            )
        };

        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.select(Some(focus_id.clone()));
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(focus_id),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Connects producing port `(from_node, from_port)` into consuming port
    /// `(to_node, to_port)` (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn connect_ports(
        &mut self,
        _session: &mut Session,
        _from_node: &str,
        _from_port: &str,
        _to_node: &str,
        _to_port: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Disconnects a bound input port. Draft bindings always detach immediately;
    /// live `.esn` ports detach when optional or report a clear prompt if the
    /// Kernel requires that input.
    #[cfg(feature = "documents")]
    pub fn disconnect_input(
        &mut self,
        session: &mut Session,
        node_id: &str,
        port_name: &str,
    ) -> GraphEditOutcome {
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == node_id) {
            if draft.bound_inputs.remove(port_name).is_some() {
                self.bump_drafts();
                return GraphEditOutcome::DraftUpdated {
                    summary: format!("disconnected draft {node_id}.{port_name}"),
                    select: Some(node_id.to_owned()),
                };
            }
            return GraphEditOutcome::Rejected(format!("{node_id}.{port_name} is not connected"));
        }
        // Check if any draft node has a deferred output targeting `(node_id, port_name)`.
        let mut removed_deferred = false;
        for d in &mut self.draft_nodes {
            let before_len = d.deferred_outs.len();
            d.deferred_outs
                .retain(|(dn, dp, _)| !(dn == node_id && dp == port_name));
            if d.deferred_outs.len() != before_len {
                removed_deferred = true;
            }
        }
        if removed_deferred {
            self.bump_drafts();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("cleared queued wire into {node_id}.{port_name}"),
                select: Some(node_id.to_owned()),
            };
        }

        if node_id.starts_with("out:") {
            return GraphEditOutcome::Rejected(
                "drag another output port onto this output to switch display".to_owned(),
            );
        }
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        // Guard against leaving a required Kernel input unbound in `.esn`, which
        // lowers syntactically but halts `evaluate()` with `MissingInput` and
        // freezes the viewport! Unused/leaf nodes demote cleanly into a DraftNode
        // (preserving tuned params & position); nodes feeding downstream stay safe.
        if let Some(graph) = session.graph().cloned()
            && let Some(node) = graph.nodes.iter().find(|n| &*n.id.0 == node_id)
            && let Some(kv) = session.runtime().kernel(&node.kernel)
            && kv.manifest().inputs.iter().any(|p| p.name == port_name)
        {
            let feeds_live = graph.outputs.iter().any(|(_, src)| {
                matches!(src, Source::Node { node: sn, .. } if &*sn.0 == node_id)
            }) || graph.nodes.iter().any(|other| {
                &*other.id.0 != node_id
                    && other.inputs.values().any(|bind| match bind {
                        Binding::Now(Source::Node { node: sn, .. }) => &*sn.0 == node_id,
                        Binding::Previous {
                            source, initial, ..
                        } => {
                            matches!(source, Source::Node { node: sn, .. } if &*sn.0 == node_id)
                                || matches!(initial, Source::Node { node: sn, .. } if &*sn.0 == node_id)
                        }
                        _ => false,
                    })
            });

            let has_state_input = node
                .inputs
                .iter()
                .any(|(p, b)| p != port_name && matches!(b, Binding::Previous { .. }));
            let decl_src = inspect_node_decl_source(&before, node_id, &node.inputs);
            let is_inline = matches!(decl_src, Some(NodeDeclSource::InlineKernelBlock(_)));

            if feeds_live || has_state_input || is_inline {
                return GraphEditOutcome::Rejected(format!(
                    "`{node_id}.{port_name}` is required by its Kernel · drag a new wire onto it to replace, or Delete `{node_id}` to bypass"
                ));
            }

            let extra_members = match decl_src {
                Some(NodeDeclSource::StandardMembers(m)) => m,
                _ => Vec::new(),
            };
            let (wx, wy) = self
                .items
                .iter()
                .find(|it| it.id == node_id)
                .map(|it| (it.x, it.y))
                .unwrap_or((self.cam_x, self.cam_y));
            let m = kv.manifest();
            let mut in_ports = Vec::with_capacity(m.inputs.len());
            let mut in_norm_tys = Vec::with_capacity(m.inputs.len());
            for (idx, p) in m.inputs.iter().enumerate() {
                let (disp, norm) = format_manifest_port_type(&kv, true, idx);
                in_ports.push((p.name.clone(), disp));
                in_norm_tys.push(norm);
            }
            let mut out_ports = Vec::with_capacity(m.outputs.len());
            let mut out_norm_tys = Vec::with_capacity(m.outputs.len());
            for (idx, p) in m.outputs.iter().enumerate() {
                let (disp, norm) = format_manifest_port_type(&kv, false, idx);
                out_ports.push((p.name.clone(), disp));
                out_norm_tys.push(norm);
            }
            let params: Vec<(String, String, String)> = m
                .params
                .iter()
                .map(|p| (p.name.clone(), p.ty.to_string(), format!("{}", p.default)))
                .collect();
            let mut bound_inputs = BTreeMap::new();
            for (p, bind) in &node.inputs {
                if p == port_name {
                    continue;
                }
                if let Binding::Now(src) = bind {
                    let (src_node, src_port) = match src {
                        Source::Node { node: sn, port: sp } => (sn.to_string(), sp.clone()),
                        Source::External(ext) => (format!("in:{ext}"), ext.clone()),
                    };
                    bound_inputs.insert(
                        p.clone(),
                        DraftBinding {
                            src_node,
                            src_port,
                            src_expr: src.to_string(),
                            is_state: false,
                            init_expr: None,
                        },
                    );
                }
            }
            let kernel_id = node.kernel.to_string();
            let draft = DraftNode {
                id: node_id.to_owned(),
                is_graph: false,
                target_id: kernel_id.clone(),
                use_stmt: None,
                sub: super::layout::short_kernel_name(&kernel_id),
                doc: super::sync::extract_kernel_doc_summary(kv.source()),
                world_x: wx,
                world_y: wy,
                in_ports,
                in_norm_tys,
                out_ports,
                out_norm_tys,
                params,
                bound_inputs,
                extra_members,
                deferred_outs: Vec::new(),
            };
            use entelechy_session::scene_edit::{Edit, StatementKind, Target};
            let edits = vec![Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: node_id.to_owned(),
                },
                text: None,
            }];
            let summary = format!("detached {node_id}.{port_name} (staged as draft)");
            return match session.apply_scene_edits(&edits) {
                Ok(after) => {
                    self.push_undo(before, after.clone(), summary.clone());
                    self.record_committed_scene(session, after);
                    self.draft_nodes.retain(|d| d.id != node_id);
                    self.draft_nodes.push(draft);
                    self.bump_drafts();
                    self.select(Some(node_id.to_owned()));
                    self.layout_sig = 0;
                    self.cached_graph = None;
                    self.invalidate_caches();
                    GraphEditOutcome::Committed {
                        summary,
                        select: Some(node_id.to_owned()),
                    }
                }
                Err(err) => GraphEditOutcome::Rejected(err),
            };
        }

        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: port_name.to_owned(),
            },
            text: None,
        }];
        let summary = format!("disconnected {node_id}.{port_name}");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(_) => GraphEditOutcome::Rejected(format!(
                "`{node_id}.{port_name}` is required by its Kernel · drag a new source onto it to rewire, or Delete node to bypass"
            )),
        }
    }

    /// Disconnects a bound input port (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn disconnect_input(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _port_name: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Routes `(src_node, src_port)` directly to the scene's primary output
    /// (`out:result` or the first declared scene output) — Houdini Display Flag style.
    #[cfg(feature = "documents")]
    pub fn set_as_primary_output(
        &mut self,
        session: &mut Session,
        src_node: &str,
        src_port: &str,
    ) -> GraphEditOutcome {
        let Some(out_name) = session.graph().and_then(|g| {
            g.outputs
                .iter()
                .find(|(n, _)| n == "result")
                .or_else(|| g.primary_output())
                .map(|(n, _)| n.clone())
        }) else {
            return GraphEditOutcome::Rejected("scene declares no output".to_owned());
        };
        let out_id = format!("out:{out_name}");
        self.connect_ports(session, src_node, src_port, &out_id, &out_name)
    }

    /// Routes `(src_node, src_port)` directly to the scene's primary output
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn set_as_primary_output(
        &mut self,
        _session: &mut Session,
        _src_node: &str,
        _src_port: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Places a new node from [`NodeSpawnSpec`] at `world_pos`, optionally
    /// auto-wiring it to `wire_ctx`. Promotes immediately into `.esn` when all
    /// required inputs are satisfied, or stages a live [`DraftNode`] on canvas.
    #[cfg(feature = "documents")]
    pub fn add_catalog_node(
        &mut self,
        session: &mut Session,
        spec: NodeSpawnSpec,
        world_pos: (f32, f32),
        wire_ctx: Option<WireSpawnContext>,
    ) -> GraphEditOutcome {
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let base = base_node_ident(&spec);
        let id = alloc_unique_node_id(&base, session.graph(), &self.draft_nodes);
        let sub = spawn_subtitle(&spec);

        let mut bound_inputs = BTreeMap::new();
        let mut deferred_outs = Vec::new();

        if let Some(ctx) = wire_ctx {
            match ctx.anchor_dir {
                PortDirection::Output => {
                    // Connect upstream output into the first structurally compatible input of the new node.
                    let chosen_in = spec
                        .inputs
                        .iter()
                        .enumerate()
                        .find(|(i, _)| {
                            field_types_compatible(&ctx.anchor_norm_ty, &spec.in_norm_ty(*i))
                        })
                        .or_else(|| spec.inputs.first().map(|p| (0, p)))
                        .map(|(_, (name, _))| name.clone());
                    if let Some(in_port) = chosen_in {
                        bound_inputs.insert(
                            in_port,
                            DraftBinding {
                                src_node: ctx.anchor_node.clone(),
                                src_port: ctx.anchor_port.clone(),
                                src_expr: format_source_expr(&ctx.anchor_node, &ctx.anchor_port),
                                is_state: false,
                                init_expr: None,
                            },
                        );
                    }
                }
                PortDirection::Input => {
                    // Connect first structurally compatible output of the new node into the waiting target input.
                    let chosen_out = spec
                        .outputs
                        .iter()
                        .enumerate()
                        .find(|(i, _)| {
                            field_types_compatible(&spec.out_norm_ty(*i), &ctx.anchor_norm_ty)
                        })
                        .or_else(|| spec.outputs.iter().enumerate().next())
                        .map(|(_, (name, _))| name.clone());
                    if let Some(out_port) = chosen_out {
                        if let Some(dst_draft) = self
                            .draft_nodes
                            .iter_mut()
                            .find(|d| d.id == ctx.anchor_node)
                        {
                            dst_draft.bound_inputs.insert(
                                ctx.anchor_port.clone(),
                                DraftBinding {
                                    src_node: id.clone(),
                                    src_port: out_port.clone(),
                                    src_expr: format!("{id}.{out_port}"),
                                    is_state: false,
                                    init_expr: None,
                                },
                            );
                        } else {
                            deferred_outs.push((ctx.anchor_node, ctx.anchor_port, out_port));
                        }
                    }
                }
            }
        }

        // Auto-pre-loop temporal feedback inputs (`prev`) on newly spawned
        // stateful Kernels (e.g. `pixel.paint@1`, `pixel.trail@1`) so users only
        // wire external inputs (`bg`, `palette`, `tools`) and immediately get
        // working `<~` persistence without an extra hidden step.
        if !spec.is_graph {
            for (in_idx, (in_name, _)) in spec.inputs.iter().enumerate() {
                if bound_inputs.contains_key(in_name) || !is_conventional_feedback_input(in_name) {
                    continue;
                }
                let in_norm = spec.in_norm_ty(in_idx);
                if let Some(out_port) =
                    pick_feedback_output_port(&spec.outputs, &spec.out_norm_tys, &in_norm)
                {
                    bound_inputs.insert(
                        in_name.clone(),
                        DraftBinding {
                            src_node: id.clone(),
                            src_port: out_port.clone(),
                            src_expr: format!("{id}.{out_port}"),
                            is_state: true,
                            init_expr: None,
                        },
                    );
                }
            }
        }

        let mut extra_members = Vec::new();
        if let Some(dom) = spec.default_domain {
            extra_members.push(format!("domain = {dom};"));
        }
        let draft = DraftNode {
            id: id.clone(),
            is_graph: spec.is_graph,
            target_id: spec.id,
            use_stmt: spec.use_stmt,
            sub,
            doc: spec.doc.as_deref().and_then(super::sync::first_doc_line),
            world_x: world_pos.0,
            world_y: world_pos.1,
            in_ports: spec.inputs,
            in_norm_tys: spec.in_norm_tys,
            out_ports: spec.outputs,
            out_norm_tys: spec.out_norm_tys,
            params: spec.params,
            bound_inputs,
            extra_members,
            deferred_outs,
        };
        self.draft_nodes.push(draft);
        self.bump_drafts();

        if let Some(outcome) = self.try_promote_ready_drafts(session) {
            return outcome;
        }

        let remaining = self
            .draft_node(&id)
            .map(|d| d.in_ports.len().saturating_sub(d.bound_inputs.len()))
            .unwrap_or(0);
        self.select(Some(id.clone()));
        GraphEditOutcome::DraftUpdated {
            summary: if remaining > 0 {
                format!("draft {id} · connect {remaining} input(s) to activate")
            } else {
                format!("draft {id} · connect upstream draft to activate")
            },
            select: Some(id),
        }
    }

    /// Places a new node from [`NodeSpawnSpec`] on the canvas
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn add_catalog_node(
        &mut self,
        _session: &mut Session,
        _spec: NodeSpawnSpec,
        _world_pos: (f32, f32),
        _wire_ctx: Option<WireSpawnContext>,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Attempts to promote any canvas draft node whose required inputs are all
    /// bound to committed sources, cascading downstream drafts in topological order.
    #[cfg(feature = "documents")]
    fn try_promote_ready_drafts(&mut self, session: &mut Session) -> Option<GraphEditOutcome> {
        let mut promoted: Vec<String> = Vec::new();
        let mut last_err: Option<String> = None;

        loop {
            let ready_idx = self
                .draft_nodes
                .iter()
                .position(|d| draft_is_ready(d, &self.draft_nodes))?;
            let draft = self.draft_nodes[ready_idx].clone();
            match self.commit_draft_node(session, &draft) {
                Ok(_) => {
                    self.draft_nodes.remove(ready_idx);
                    self.pending_drop_pos
                        .insert(draft.id.clone(), (draft.world_x, draft.world_y));
                    promoted.push(draft.id.clone());
                    self.bump_drafts();
                }
                Err(err) => {
                    last_err = Some(err);
                    break;
                }
            }
            if !self
                .draft_nodes
                .iter()
                .any(|d| draft_is_ready(d, &self.draft_nodes))
            {
                break;
            }
        }

        if let Some(last_id) = promoted.last().cloned() {
            let summary = if promoted.len() == 1 {
                format!("added node {last_id}")
            } else {
                format!(
                    "activated {} nodes ({})",
                    promoted.len(),
                    promoted.join(", ")
                )
            };
            self.select(Some(last_id.clone()));
            return Some(GraphEditOutcome::Committed {
                summary,
                select: Some(last_id),
            });
        }
        last_err.map(|e| GraphEditOutcome::DraftUpdated {
            summary: format!("draft kept: {}", compact_error(&e)),
            select: self.draft_nodes.last().map(|d| d.id.clone()),
        })
    }

    #[cfg(feature = "documents")]
    fn commit_draft_node(
        &mut self,
        session: &mut Session,
        draft: &DraftNode,
    ) -> Result<String, String> {
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let before = session.scene_text().map_err(|e| e.to_string())?;
        let mut base_edits: Vec<Edit> = Vec::new();

        if !draft.is_graph
            && let Some(use_stmt) = &draft.use_stmt
            && let Some(use_path) = parse_use_path(use_stmt)
            && !scene_has_use(&before, &use_path)
        {
            base_edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Use,
                    name: use_path,
                },
                text: Some(use_stmt.clone()),
            });
        }

        let build_edits = |extra_domain_window: bool| -> Vec<Edit> {
            let mut edits = base_edits.clone();
            edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: draft.id.clone(),
                },
                text: Some(format_draft_node_decl(draft, extra_domain_window)),
            });
            for (dst_node, dst_port, draft_out) in &draft.deferred_outs {
                let src_expr = format!("{}.{draft_out}", draft.id);
                if let Some(out_name) = dst_node.strip_prefix("out:") {
                    edits.push(Edit {
                        target: Target::Statement {
                            kind: StatementKind::Output,
                            name: out_name.to_owned(),
                        },
                        text: Some(format_output_stmt(&before, out_name, &src_expr)),
                    });
                } else if !self.draft_nodes.iter().any(|d| d.id == *dst_node) {
                    let esn_dst = dst_node.strip_prefix("grp:").unwrap_or(dst_node);
                    edits.push(Edit {
                        target: Target::Member {
                            node: esn_dst.to_owned(),
                            member: dst_port.clone(),
                        },
                        text: Some(format!("{dst_port} <- {src_expr};")),
                    });
                }
            }
            edits
        };

        let needs_domain_fallback = draft.in_ports.is_empty() && !draft.is_graph;
        let first_try = session.apply_scene_edits(&build_edits(false));
        let after = match first_try {
            Ok(text) => text,
            Err(first_err) if needs_domain_fallback => session
                .apply_scene_edits(&build_edits(true))
                .map_err(|_| first_err)?,
            Err(err) => return Err(err),
        };
        let summary = format!("added node {}", draft.id);
        self.push_undo(before, after.clone(), summary);
        self.record_committed_scene(session, after.clone());
        Ok(after)
    }

    /// Deletes a draft node or a committed top-level `.esn` node. When a
    /// committed node still feeds downstream consumers, automatically attempts
    /// a Houdini/Pixel-Composer style bypass splice before deleting it.
    #[cfg(feature = "documents")]
    pub fn delete_node(&mut self, session: &mut Session, node_id: &str) -> GraphEditOutcome {
        // 1. Draft node: remove directly from canvas without touching `.esn`.
        if let Some(pos) = self.draft_nodes.iter().position(|d| d.id == node_id) {
            self.draft_nodes.remove(pos);
            for d in &mut self.draft_nodes {
                d.bound_inputs.retain(|_, b| b.src_node != node_id);
                d.deferred_outs.retain(|(dn, _, _)| dn != node_id);
            }
            if self.selected.as_deref() == Some(node_id) {
                self.selected = None;
            }
            self.bump_drafts();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("deleted draft {node_id}"),
                select: None,
            };
        }

        if node_id.starts_with("in:") {
            return GraphEditOutcome::Rejected(
                "external scene inputs cannot be deleted from canvas".to_owned(),
            );
        }
        if node_id.starts_with("out:") {
            return GraphEditOutcome::Rejected(
                "scene outputs cannot be deleted from canvas".to_owned(),
            );
        }
        if node_id.starts_with("grp:") {
            return GraphEditOutcome::Rejected(
                "double-click subgraph to expand before editing nodes".to_owned(),
            );
        }
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` is inside a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let Some(graph) = session.graph().cloned() else {
            return GraphEditOutcome::Rejected("no graph loaded".to_owned());
        };
        let Some(target_node) = graph.nodes.iter().find(|n| &*n.id.0 == node_id) else {
            return GraphEditOutcome::Rejected(format!("node `{node_id}` not found"));
        };

        // Gather candidate upstream bypass sources on `target_node` (direct `<-` inputs).
        let upstream_sources: Vec<(String, String)> = target_node
            .inputs
            .values()
            .filter_map(|bind| match bind {
                Binding::Now(src) => Some((src.to_string(), resolve_source_type(session, src))),
                Binding::Previous { .. } => None,
            })
            .collect();

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let mut edits: Vec<Edit> = Vec::new();
        let mut blocked_consumers: Vec<String> = Vec::new();
        let mut bypassed = false;

        // Check downstream node inputs referencing `node_id`.
        for consumer in &graph.nodes {
            let cid = consumer.id.to_string();
            if cid == node_id {
                continue;
            }
            for (port, bind) in &consumer.inputs {
                match bind {
                    Binding::Now(Source::Node {
                        node,
                        port: src_port,
                    }) if &*node.0 == node_id => {
                        let expected_ty = resolve_source_type(
                            session,
                            &Source::Node {
                                node: node.clone(),
                                port: src_port.clone(),
                            },
                        );
                        if !is_placed_subgraph_node(&cid)
                            && let Some((bypass_expr, _)) = upstream_sources
                                .iter()
                                .find(|(_, sty)| field_types_compatible(sty, &expected_ty))
                        {
                            edits.push(Edit {
                                target: Target::Member {
                                    node: cid.clone(),
                                    member: port.clone(),
                                },
                                text: Some(format!("{port} <- {bypass_expr};")),
                            });
                            bypassed = true;
                        } else {
                            blocked_consumers.push(format!("{cid}.{port}"));
                        }
                    }
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        let hits_src =
                            matches!(source, Source::Node { node, .. } if &*node.0 == node_id);
                        let hits_init =
                            matches!(initial, Source::Node { node, .. } if &*node.0 == node_id);
                        if hits_src || hits_init {
                            blocked_consumers.push(format!("{cid}.{port} (<~)"));
                        }
                    }
                    _ => {}
                }
            }
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        // Check scene outputs referencing `node_id`.
        for (out_name, src) in &graph.outputs {
            if let Source::Node { node, port } = src
                && &*node.0 == node_id
            {
                let expected_ty = resolve_source_type(
                    session,
                    &Source::Node {
                        node: node.clone(),
                        port: port.clone(),
                    },
                );
                if let Some((bypass_expr, _)) = upstream_sources
                    .iter()
                    .find(|(_, sty)| field_types_compatible(sty, &expected_ty))
                {
                    edits.push(Edit {
                        target: Target::Statement {
                            kind: StatementKind::Output,
                            name: out_name.clone(),
                        },
                        text: Some(format_output_stmt(&before, out_name, bypass_expr)),
                    });
                    bypassed = true;
                } else {
                    blocked_consumers.push(format!("output {out_name}"));
                }
            }
        }

        if !blocked_consumers.is_empty() {
            return GraphEditOutcome::Rejected(format!(
                "cannot delete `{node_id}`: still feeds {}",
                blocked_consumers.join(", ")
            ));
        }

        edits.push(Edit {
            target: Target::Statement {
                kind: StatementKind::Node,
                name: node_id.to_owned(),
            },
            text: None,
        });

        let summary = if bypassed {
            format!("bypassed & deleted {node_id}")
        } else {
            format!("deleted {node_id}")
        };
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                if self.selected.as_deref() == Some(node_id) {
                    self.selected = None;
                }
                self.node_offsets.retain(|(_, id), _| id != node_id);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: None,
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Deletes a draft node or committed node (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn delete_node(&mut self, _session: &mut Session, _node_id: &str) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Undoes the most recent graph topology edit recorded by Studio
    /// (including external/AI protocol `compose` edits captured since baseline).
    #[cfg(feature = "documents")]
    pub fn undo(&mut self, session: &mut Session) -> GraphEditOutcome {
        self.observe_scene_changes(session);
        let Some(entry) = self.undo_stack.pop() else {
            return GraphEditOutcome::Rejected("nothing to undo".to_owned());
        };
        match session.apply_scene_text(&entry.before) {
            Ok(_) => {
                let msg = format!("undo: {}", entry.summary);
                let restored = entry.before.clone();
                self.redo_stack.push(entry);
                self.record_committed_scene(session, restored);
                self.prune_stale_draft_refs(session);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary: msg,
                    select: None,
                }
            }
            Err(err) => {
                self.undo_stack.push(entry);
                GraphEditOutcome::Rejected(err)
            }
        }
    }

    /// Undoes the most recent graph edit (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn undo(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("undo requires a document-backed build".to_owned())
    }

    /// Redoes the most recently undone graph topology edit.
    #[cfg(feature = "documents")]
    pub fn redo(&mut self, session: &mut Session) -> GraphEditOutcome {
        let Some(entry) = self.redo_stack.pop() else {
            return GraphEditOutcome::Rejected("nothing to redo".to_owned());
        };
        match session.apply_scene_text(&entry.after) {
            Ok(_) => {
                let msg = format!("redo: {}", entry.summary);
                let restored = entry.after.clone();
                self.undo_stack.push(entry);
                self.record_committed_scene(session, restored);
                self.prune_stale_draft_refs(session);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary: msg,
                    select: None,
                }
            }
            Err(err) => {
                self.redo_stack.push(entry);
                GraphEditOutcome::Rejected(err)
            }
        }
    }

    /// Drops any draft input bindings or deferred outputs whose peer node no
    /// longer exists in the live scene graph or canvas draft list (e.g. after
    /// Undo/Redo removes a node).
    #[cfg(feature = "documents")]
    fn prune_stale_draft_refs(&mut self, session: &Session) {
        if self.draft_nodes.is_empty() {
            return;
        }
        let mut live_ids: BTreeSet<String> =
            self.draft_nodes.iter().map(|d| d.id.clone()).collect();
        if let Some(g) = session.graph() {
            for ext in &g.externals {
                live_ids.insert(format!("in:{ext}"));
            }
            for n in &g.nodes {
                live_ids.insert(n.id.to_string());
            }
            for (out_name, _) in &g.outputs {
                live_ids.insert(format!("out:{out_name}"));
            }
        }
        let mut changed = false;
        for d in &mut self.draft_nodes {
            let before_in = d.bound_inputs.len();
            d.bound_inputs.retain(|_, b| live_ids.contains(&b.src_node));
            let before_out = d.deferred_outs.len();
            d.deferred_outs.retain(|(dst, _, _)| live_ids.contains(dst));
            if d.bound_inputs.len() != before_in || d.deferred_outs.len() != before_out {
                changed = true;
            }
        }
        if changed {
            self.draft_rev = self.draft_rev.wrapping_add(1);
        }
    }
}
