//! Batch and node-level editing operations on [GraphCanvas]: literal param
//! editing/promotion, edge splicing, multi-selection delete/copy/paste/duplicate,
//! and knife wire-cut gestures.

use super::source::*;
use super::*;

impl GraphCanvas {
    /// Writes a node-local literal parameter value directly into `node <node_id>`
    /// in `.esn` and records a single atomic Undo entry.
    #[cfg(feature = "documents")]
    pub fn set_node_literal_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
        value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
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
        let lit = entelechy_session::scene_literal_text(&value);
        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: param_name.to_owned(),
            },
            text: Some(format!("{param_name} = {lit};")),
        }];
        let summary = format!("{node_id}.{param_name} = {lit}");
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
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Writes a node-local literal parameter value (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn set_node_literal_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
        _value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Removes an explicit node-local parameter override from `.esn`, restoring
    /// the Kernel manifest's declared default value.
    #[cfg(feature = "documents")]
    pub fn reset_node_literal_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
    ) -> GraphEditOutcome {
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

        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: param_name.to_owned(),
            },
            text: None,
        }];
        let summary = format!("reset {node_id}.{param_name} to default");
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
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Removes a node-local parameter override (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn reset_node_literal_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Promotes a node-local Kernel parameter to a live top-level scene
    /// `param <name>: <ty> = <val>;` and binds `<param_name> = <name>;` on the
    /// node in one atomic `.esn` transaction (enabling zero-recompile 60 FPS scrubbing).
    #[cfg(feature = "documents")]
    pub fn promote_node_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
        ty: &str,
        value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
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
        let gp_name = alloc_unique_param_name(node_id, param_name, session.graph());
        let lit = entelechy_session::scene_literal_text(&value);
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let edits = vec![
            Edit {
                target: Target::Statement {
                    kind: StatementKind::Param,
                    name: gp_name.clone(),
                },
                text: Some(format!("param {gp_name}: {ty} = {lit};")),
            },
            Edit {
                target: Target::Member {
                    node: node_id.to_owned(),
                    member: param_name.to_owned(),
                },
                text: Some(format!("{param_name} = {gp_name};")),
            },
        ];
        let summary = format!("promoted {node_id}.{param_name} -> param {gp_name}");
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
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Promotes a node-local Kernel parameter to a scene param (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn promote_node_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
        _ty: &str,
        _value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Redoes the most recently undone graph edit (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn redo(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("redo requires a document-backed build".to_owned())
    }

    #[cfg(feature = "documents")]
    pub(super) fn find_port_type(
        &self,
        node_id: &str,
        port_name: &str,
        direction: PortDirection,
    ) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        let ports = match direction {
            PortDirection::Input => &item.in_ports,
            PortDirection::Output => &item.out_ports,
        };
        ports
            .iter()
            .find(|p| p.name == port_name)
            .map(|p| p.ty.clone())
    }

    #[cfg(feature = "documents")]
    pub(super) fn find_port_norm_type(
        &self,
        node_id: &str,
        port_name: &str,
        direction: PortDirection,
    ) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        let ports = match direction {
            PortDirection::Input => &item.in_ports,
            PortDirection::Output => &item.out_ports,
        };
        ports
            .iter()
            .find(|p| p.name == port_name)
            .map(|p| p.norm_ty.clone())
    }

    /// Suggests a `(from_out_port, to_in_port)` self-feedback loop on `node_id`
    /// when a live or draft node has a non-state input port alongside a
    /// structurally compatible output port (for 1-click context menu and `TOOL`
    /// pane self-feedback activation).
    pub fn suggest_self_loop_ports(
        &self,
        node_id: &str,
        prefer_in_port: Option<&str>,
    ) -> Option<(String, String)> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if !matches!(item.kind, GraphNodeKind::Node | GraphNodeKind::Draft)
            || is_placed_subgraph_node_any(node_id)
        {
            return None;
        }
        let target_in = if let Some(pname) = prefer_in_port {
            item.in_ports.iter().find(|p| {
                p.name == pname && !p.is_state && (item.kind == GraphNodeKind::Draft || p.bound)
            })
        } else {
            item.in_ports.iter().find(|p| {
                !p.is_state
                    && (item.kind == GraphNodeKind::Draft || p.bound)
                    && is_conventional_feedback_input(&p.name)
            })
        }?;
        let out_pairs: Vec<(String, String)> = item
            .out_ports
            .iter()
            .map(|p| (p.name.clone(), p.ty.clone()))
            .collect();
        let out_norms: Vec<String> = item.out_ports.iter().map(|p| p.norm_ty.clone()).collect();
        let out_port = pick_feedback_output_port(&out_pairs, &out_norms, &target_in.norm_ty)?;
        Some((out_port, target_in.name.clone()))
    }

    /// Returns a primary output port name on `node_id` if one is known.
    pub fn primary_output_port(&self, node_id: &str) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if item.kind == GraphNodeKind::Output || item.kind == GraphNodeKind::Subgraph {
            return None;
        }
        item.out_ports.first().map(|p| p.name.clone())
    }

    /// Finds the nearest compatible wire under dragged node `node_id` for
    /// drop-on-wire auto-splice across all 4 layout modes (`Nebula`, `Ring`, `Flow`, `Seed`).
    pub(in crate::graph_canvas) fn find_splice_candidate(
        &self,
        node_id: &str,
    ) -> Option<GraphEdgeHit> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if !matches!(item.kind, GraphNodeKind::Node | GraphNodeKind::Draft)
            || is_placed_subgraph_node_any(node_id)
        {
            return None;
        }
        if item.in_ports.is_empty() || item.out_ports.is_empty() {
            return None;
        }
        let (_, _, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 {
            return None;
        }
        let s = self.static_cache.scale.max(1) as f32;
        let eff = (self.zoom * s).max(super::super::MIN_EFF_SCALE);
        let cx = vw as f32 * 0.5 + (item.x + item.w * 0.5 - self.cam_x) * eff;
        let cy = vh as f32 * 0.5 + (item.y + item.h * 0.5 - self.cam_y) * eff;
        let max_r = (24.0 * s).max((item.h * eff) * 0.65);
        let max_d2 = max_r * max_r;

        let mut best: Option<(f32, &GraphEdgeHit)> = None;
        for edge in &self.static_cache.local_edge_hits {
            if edge.is_state
                || edge.is_draft
                || edge.from_node == node_id
                || edge.to_node == node_id
                || is_placed_subgraph_node_any(&edge.to_node)
                || cx < edge.aabb[0] - max_r
                || cx > edge.aabb[2] + max_r
                || cy < edge.aabb[1] - max_r
                || cy > edge.aabb[3] + max_r
            {
                continue;
            }
            let edge_norm_ty = self
                .items
                .iter()
                .find(|it| it.id == edge.from_node)
                .and_then(|it| it.out_ports.iter().find(|p| p.name == edge.from_port))
                .map(|p| p.norm_ty.as_str())
                .unwrap_or("*");
            let has_in = item
                .in_ports
                .iter()
                .any(|p| field_types_compatible(edge_norm_ty, &p.norm_ty));
            let has_out = item
                .out_ports
                .iter()
                .any(|p| field_types_compatible(&p.norm_ty, edge_norm_ty));
            if !has_in || !has_out {
                continue;
            }
            let mut min_d2 = f32::INFINITY;
            for win in edge.pts.windows(2) {
                let d2 = point_to_segment_dist2(cx, cy, win[0], win[1]);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 <= max_d2 && best.is_none_or(|(bd, _)| min_d2 < bd) {
                best = Some((min_d2, edge));
            }
        }
        best.map(|(_, e)| e.clone())
    }

    /// Inserts `node_id` (live or draft) directly into the middle of `edge`,
    /// rewiring `edge.from -> node_id -> edge.to` in one atomic transaction.
    #[cfg(feature = "documents")]
    pub fn splice_node_onto_edge(
        &mut self,
        session: &mut Session,
        node_id: &str,
        edge: &GraphEdgeHit,
    ) -> GraphEditOutcome {
        let Some(item) = self.items.iter().find(|it| it.id == node_id).cloned() else {
            return GraphEditOutcome::Rejected(format!("node `{node_id}` not found"));
        };
        let edge_ty = self
            .find_port_type(&edge.from_node, &edge.from_port, PortDirection::Output)
            .unwrap_or_else(|| "*".to_owned());
        let edge_norm_ty = self
            .find_port_norm_type(&edge.from_node, &edge.from_port, PortDirection::Output)
            .unwrap_or_else(|| "*".to_owned());
        let Some(in_port) = item
            .in_ports
            .iter()
            .find(|p| field_types_compatible(&edge_norm_ty, &p.norm_ty))
            .map(|p| p.name.clone())
        else {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` has no input port compatible with {edge_ty}"
            ));
        };
        let Some(out_port) = item
            .out_ports
            .iter()
            .find(|p| field_types_compatible(&p.norm_ty, &edge_norm_ty))
            .map(|p| p.name.clone())
        else {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` has no output port compatible with {edge_ty}"
            ));
        };

        let upstream_expr = format_source_expr(&edge.from_node, &edge.from_port);

        // Draft node dropped onto a live wire: bind input + queue downstream splice + auto-promote.
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == node_id) {
            draft.bound_inputs.insert(
                in_port.clone(),
                DraftBinding {
                    src_node: edge.from_node.clone(),
                    src_port: edge.from_port.clone(),
                    src_expr: upstream_expr,
                    is_state: false,
                    init_expr: None,
                },
            );
            draft
                .deferred_outs
                .retain(|(dn, dp, _)| !(dn == &edge.to_node && dp == &edge.to_port));
            draft.deferred_outs.push((
                edge.to_node.clone(),
                edge.to_port.clone(),
                out_port.clone(),
            ));
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            return GraphEditOutcome::DraftUpdated {
                summary: format!(
                    "queued splice {node_id} into {} -> {} (wire remaining inputs)",
                    edge.from_node, edge.to_node
                ),
                select: Some(node_id.to_owned()),
            };
        }

        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        if is_placed_subgraph_node(node_id) || is_placed_subgraph_node(&edge.to_node) {
            return GraphEditOutcome::Rejected(
                "cannot splice inside a placed subgraph; edit its `.esn` directly".to_owned(),
            );
        }
        if let Some(graph) = session.graph()
            && !edge.from_node.starts_with("in:")
            && !edge.from_node.starts_with("grp:")
            && !node_id.starts_with("grp:")
            && would_create_cycle(graph, &edge.from_node, node_id)
        {
            return GraphEditOutcome::Rejected(format!(
                "splicing `{node_id}` here would form a cycle"
            ));
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let esn_self = node_id.strip_prefix("grp:").unwrap_or(node_id);
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let mut edits = vec![Edit {
            target: Target::Member {
                node: esn_self.to_owned(),
                member: in_port.clone(),
            },
            text: Some(format!("{in_port} <- {upstream_expr};")),
        }];
        let node_out_expr = format!("{esn_self}.{out_port}");
        if let Some(out_name) = edge.to_node.strip_prefix("out:") {
            edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Output,
                    name: out_name.to_owned(),
                },
                text: Some(format_output_stmt(&before, out_name, &node_out_expr)),
            });
        } else {
            let esn_to = edge.to_node.strip_prefix("grp:").unwrap_or(&edge.to_node);
            edits.push(Edit {
                target: Target::Member {
                    node: esn_to.to_owned(),
                    member: edge.to_port.clone(),
                },
                text: Some(format!("{} <- {node_out_expr};", edge.to_port)),
            });
        }
        let summary = format!(
            "spliced {node_id} into {} -> {}",
            edge.from_node, edge.to_node
        );
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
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
        }
    }

    /// Inserts `node_id` directly into the middle of `edge`
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn splice_node_onto_edge(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _edge: &GraphEdgeHit,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Deletes every currently selected node (`Delete` / `Backspace`):
    /// single selection uses full auto-bypass delete; multi-selection removes
    /// drafts and commits a single atomic batch delete for selected live nodes.
    #[cfg(feature = "documents")]
    pub fn delete_selected(&mut self, session: &mut Session) -> GraphEditOutcome {
        let targets: Vec<String> = if !self.selected_set.is_empty() {
            self.selected_set.iter().cloned().collect()
        } else if let Some(sel) = &self.selected {
            vec![sel.clone()]
        } else {
            return GraphEditOutcome::Rejected("no node selected".to_owned());
        };
        if targets.len() == 1 {
            return self.delete_node(session, &targets[0]);
        }

        let target_set: BTreeSet<String> = targets.iter().cloned().collect();
        let mut removed_drafts = 0usize;
        let before_drafts = self.draft_nodes.len();
        self.draft_nodes.retain(|d| !target_set.contains(&d.id));
        removed_drafts += before_drafts - self.draft_nodes.len();
        if removed_drafts > 0 {
            for d in &mut self.draft_nodes {
                d.bound_inputs
                    .retain(|_, b| !target_set.contains(&b.src_node));
                d.deferred_outs
                    .retain(|(dn, _, _)| !target_set.contains(dn));
            }
            self.bump_drafts();
        }

        let live_targets: Vec<String> = targets
            .iter()
            .filter(|id| {
                !id.starts_with("in:")
                    && !id.starts_with("out:")
                    && !id.starts_with("grp:")
                    && !is_placed_subgraph_node(id)
                    && session
                        .graph()
                        .is_some_and(|g| g.nodes.iter().any(|n| &*n.id.0 == id.as_str()))
            })
            .cloned()
            .collect();

        if live_targets.is_empty() {
            self.select(None);
            return if removed_drafts > 0 {
                GraphEditOutcome::DraftUpdated {
                    summary: format!("deleted {removed_drafts} draft node(s)"),
                    select: None,
                }
            } else {
                GraphEditOutcome::Rejected("selected items cannot be deleted".to_owned())
            };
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
        let live_set: BTreeSet<&str> = live_targets.iter().map(String::as_str).collect();
        let mut blocked: Vec<String> = Vec::new();
        for consumer in &graph.nodes {
            let cid = consumer.id.to_string();
            if live_set.contains(cid.as_str()) {
                continue;
            }
            for (port, bind) in &consumer.inputs {
                let hits = match bind {
                    Binding::Now(Source::Node { node, .. }) => live_set.contains(&*node.0),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        matches!(source, Source::Node { node, .. } if live_set.contains(&*node.0))
                            || matches!(initial, Source::Node { node, .. } if live_set.contains(&*node.0))
                    }
                    _ => false,
                };
                if hits {
                    blocked.push(format!("{cid}.{port}"));
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            if let Source::Node { node, .. } = src
                && live_set.contains(&*node.0)
            {
                blocked.push(format!("output {out_name}"));
            }
        }
        if !blocked.is_empty() {
            return GraphEditOutcome::Rejected(format!(
                "cannot batch-delete: still feeds {}",
                blocked.into_iter().take(4).collect::<Vec<_>>().join(", ")
            ));
        }

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let edits: Vec<Edit> = live_targets
            .iter()
            .map(|id| Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: id.clone(),
                },
                text: None,
            })
            .collect();
        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let total = live_targets.len() + removed_drafts;
        let summary = format!("deleted {total} node(s)");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.node_offsets
                    .retain(|(_, id), _| !target_set.contains(id));
                self.select(None);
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

    /// Deletes every currently selected node (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn delete_selected(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Copies all currently selected nodes (live & draft) into the canvas clipboard.
    #[cfg(feature = "documents")]
    pub fn copy_selected(&mut self, session: &Session) -> GraphEditOutcome {
        let selected_ids: BTreeSet<String> = if !self.selected_set.is_empty() {
            self.selected_set.clone()
        } else if let Some(s) = &self.selected {
            BTreeSet::from([s.clone()])
        } else {
            BTreeSet::new()
        };
        if selected_ids.is_empty() {
            return GraphEditOutcome::Rejected("select one or more nodes to copy".to_owned());
        }

        let scene_text = session.scene_text().ok();
        let mut copied = Vec::new();
        for id in &selected_ids {
            if let Some(draft) = self.draft_nodes.iter().find(|d| &d.id == id) {
                let inputs = draft
                    .bound_inputs
                    .iter()
                    .map(|(port, bind)| {
                        let internal = selected_ids
                            .contains(&bind.src_node)
                            .then(|| (bind.src_node.clone(), bind.src_port.clone()));
                        ClipboardBinding::Now {
                            port: port.clone(),
                            raw_expr: bind.src_expr.clone(),
                            internal,
                        }
                    })
                    .collect();
                copied.push(ClipboardNode {
                    orig_id: draft.id.clone(),
                    is_draft: true,
                    is_graph: draft.is_graph,
                    target_id: draft.target_id.clone(),
                    use_stmt: draft.use_stmt.clone(),
                    sub: draft.sub.clone(),
                    doc: draft.doc.clone(),
                    world_x: draft.world_x,
                    world_y: draft.world_y,
                    in_ports: draft.in_ports.clone(),
                    in_norm_tys: draft.in_norm_tys.clone(),
                    out_ports: draft.out_ports.clone(),
                    out_norm_tys: draft.out_norm_tys.clone(),
                    params: draft.params.clone(),
                    inputs,
                    extra_members: draft.extra_members.clone(),
                    inline_kernel_block: None,
                });
                continue;
            }
            if id.starts_with("in:")
                || id.starts_with("out:")
                || id.starts_with("grp:")
                || is_placed_subgraph_node(id)
            {
                continue;
            }
            let Some(node) = session
                .graph()
                .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == id.as_str()))
            else {
                continue;
            };
            let (wx, wy) = self
                .items
                .iter()
                .find(|it| &it.id == id)
                .map(|it| (it.x, it.y))
                .unwrap_or((self.cam_x, self.cam_y));
            let internal_ref = |src: &Source| -> Option<(String, String)> {
                match src {
                    Source::Node { node: sn, port: sp } if selected_ids.contains(&*sn.0) => {
                        Some((sn.to_string(), sp.clone()))
                    }
                    _ => None,
                }
            };
            let inputs = node
                .inputs
                .iter()
                .map(|(port, bind)| match bind {
                    Binding::Now(src) => ClipboardBinding::Now {
                        port: port.clone(),
                        raw_expr: src.to_string(),
                        internal: internal_ref(src),
                    },
                    Binding::Previous {
                        source,
                        initial,
                        migration,
                    } => ClipboardBinding::Previous {
                        port: port.clone(),
                        src_expr: source.to_string(),
                        src_internal: internal_ref(source),
                        init_expr: initial.to_string(),
                        init_internal: internal_ref(initial),
                        migration: migration.as_ref().map(|k| k.to_string()),
                    },
                })
                .collect();
            let (inline_kernel_block, extra_members) = match scene_text
                .as_deref()
                .and_then(|t| inspect_node_decl_source(t, id, &node.inputs))
            {
                Some(NodeDeclSource::InlineKernelBlock(block)) => (Some(block), Vec::new()),
                Some(NodeDeclSource::StandardMembers(members)) => (None, members),
                None => (None, Vec::new()),
            };
            copied.push(ClipboardNode {
                orig_id: id.clone(),
                is_draft: false,
                is_graph: false,
                target_id: node.kernel.to_string(),
                use_stmt: None,
                sub: super::super::layout::short_kernel_name(&node.kernel.to_string()),
                doc: None,
                world_x: wx,
                world_y: wy,
                in_ports: Vec::new(),
                in_norm_tys: Vec::new(),
                out_ports: Vec::new(),
                out_norm_tys: Vec::new(),
                params: Vec::new(),
                inputs,
                extra_members,
                inline_kernel_block,
            });
        }

        if copied.is_empty() {
            return GraphEditOutcome::Rejected(
                "only top-level compute or draft nodes can be copied".to_owned(),
            );
        }
        let n = copied.len();
        self.node_clipboard = copied;
        GraphEditOutcome::DraftUpdated {
            summary: format!("copied {n} node(s)"),
            select: None,
        }
    }

    /// Copies selected nodes (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn copy_selected(&mut self, _session: &Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("copy requires a document-backed build".to_owned())
    }

    /// Pastes nodes from the canvas clipboard with unique allocated IDs,
    /// remapped internal wires, and preserved parameters/domains.
    #[cfg(feature = "documents")]
    pub fn paste_clipboard(
        &mut self,
        session: &mut Session,
        target_center: Option<(f32, f32)>,
    ) -> GraphEditOutcome {
        if self.node_clipboard.is_empty() {
            return GraphEditOutcome::Rejected("node clipboard is empty (Ctrl+C first)".to_owned());
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let clip = self.node_clipboard.clone();
        let mean_x = clip.iter().map(|c| c.world_x).sum::<f32>() / clip.len() as f32;
        let mean_y = clip.iter().map(|c| c.world_y).sum::<f32>() / clip.len() as f32;
        let (dx, dy) = match target_center {
            Some((tx, ty)) => (tx - mean_x, ty - mean_y),
            None => (34.0, 26.0),
        };

        // Pre-allocate unique new IDs for every copied node so internal wires remap cleanly.
        let mut id_map: BTreeMap<String, String> = BTreeMap::new();
        let mut synthetic_drafts = self.draft_nodes.clone();
        for c in &clip {
            let new_id = alloc_unique_node_id(&c.orig_id, session.graph(), &synthetic_drafts);
            synthetic_drafts.push(DraftNode {
                id: new_id.clone(),
                is_graph: c.is_graph,
                target_id: c.target_id.clone(),
                use_stmt: c.use_stmt.clone(),
                sub: c.sub.clone(),
                doc: c.doc.clone(),
                world_x: 0.0,
                world_y: 0.0,
                in_ports: Vec::new(),
                in_norm_tys: Vec::new(),
                out_ports: Vec::new(),
                out_norm_tys: Vec::new(),
                params: Vec::new(),
                bound_inputs: BTreeMap::new(),
                extra_members: Vec::new(),
                deferred_outs: Vec::new(),
            });
            id_map.insert(c.orig_id.clone(), new_id);
        }

        let mut new_drafts = Vec::new();
        let mut new_live_edits = Vec::new();
        let mut new_live_positions = Vec::new();
        let mut new_ids = Vec::new();

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        for c in &clip {
            let new_id = id_map[&c.orig_id].clone();
            let nx = c.world_x + dx;
            let ny = c.world_y + dy;
            new_ids.push(new_id.clone());

            if c.is_draft {
                let mut bound_inputs = BTreeMap::new();
                for binding in &c.inputs {
                    if let ClipboardBinding::Now {
                        port,
                        raw_expr,
                        internal,
                    } = binding
                    {
                        let (src_node, src_port, src_expr) = match internal {
                            Some((orig_src, sp)) => {
                                let mapped = id_map
                                    .get(orig_src)
                                    .cloned()
                                    .unwrap_or_else(|| orig_src.clone());
                                (mapped.clone(), sp.clone(), format!("{mapped}.{sp}"))
                            }
                            None => {
                                if let Some((n, p)) = entelechy_graph::split_port(raw_expr) {
                                    (n.to_string(), p, raw_expr.clone())
                                } else {
                                    (format!("in:{raw_expr}"), raw_expr.clone(), raw_expr.clone())
                                }
                            }
                        };
                        bound_inputs.insert(
                            port.clone(),
                            DraftBinding {
                                src_node,
                                src_port,
                                src_expr,
                                is_state: false,
                                init_expr: None,
                            },
                        );
                    }
                }
                new_drafts.push(DraftNode {
                    id: new_id,
                    is_graph: c.is_graph,
                    target_id: c.target_id.clone(),
                    use_stmt: c.use_stmt.clone(),
                    sub: c.sub.clone(),
                    doc: c.doc.clone(),
                    world_x: nx,
                    world_y: ny,
                    in_ports: c.in_ports.clone(),
                    in_norm_tys: c.in_norm_tys.clone(),
                    out_ports: c.out_ports.clone(),
                    out_norm_tys: c.out_norm_tys.clone(),
                    params: c.params.clone(),
                    bound_inputs,
                    extra_members: c.extra_members.clone(),
                    deferred_outs: Vec::new(),
                });
            } else if let Some(block) = &c.inline_kernel_block {
                let decl = format!("node {new_id}: kernel {block}");
                new_live_edits.push(Edit {
                    target: Target::Statement {
                        kind: StatementKind::Node,
                        name: new_id.clone(),
                    },
                    text: Some(decl),
                });
                new_live_positions.push((new_id, (nx, ny)));
            } else {
                let resolve_expr =
                    |raw_expr: &str, internal: &Option<(String, String)>| -> String {
                        match internal {
                            Some((orig_src, sp)) => {
                                let mapped = id_map
                                    .get(orig_src)
                                    .cloned()
                                    .unwrap_or_else(|| orig_src.clone());
                                format!("{mapped}.{sp}")
                            }
                            None => raw_expr.to_owned(),
                        }
                    };
                let mut lines: Vec<String> = Vec::new();
                for binding in &c.inputs {
                    match binding {
                        ClipboardBinding::Now {
                            port,
                            raw_expr,
                            internal,
                        } => {
                            let expr = resolve_expr(raw_expr, internal);
                            lines.push(format!("    {port} <- {expr};"));
                        }
                        ClipboardBinding::Previous {
                            port,
                            src_expr,
                            src_internal,
                            init_expr,
                            init_internal,
                            migration,
                        } => {
                            let s_expr = resolve_expr(src_expr, src_internal);
                            let i_expr = resolve_expr(init_expr, init_internal);
                            if let Some(mig) = migration {
                                lines.push(format!(
                                    "    {port} <~ {s_expr} from {i_expr} migrate {mig};"
                                ));
                            } else {
                                lines.push(format!("    {port} <~ {s_expr} from {i_expr};"));
                            }
                        }
                    }
                }
                for m in &c.extra_members {
                    lines.push(format!("    {m}"));
                }
                let decl = if lines.is_empty() {
                    format!("node {new_id}: {} {{}}", c.target_id)
                } else {
                    format!(
                        "node {new_id}: {} {{\n{}\n}}",
                        c.target_id,
                        lines.join("\n")
                    )
                };
                new_live_edits.push(Edit {
                    target: Target::Statement {
                        kind: StatementKind::Node,
                        name: new_id.clone(),
                    },
                    text: Some(decl),
                });
                new_live_positions.push((new_id, (nx, ny)));
            }
        }

        if !new_drafts.is_empty() {
            self.draft_nodes.extend(new_drafts);
            self.bump_drafts();
        }

        if new_live_edits.is_empty() {
            self.selected_set = new_ids.iter().cloned().collect();
            self.selected = new_ids.last().cloned();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("pasted {} draft node(s)", new_ids.len()),
                select: self.selected.clone(),
            };
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let summary = format!("duplicated {} node(s)", new_ids.len());
        match session.apply_scene_edits(&new_live_edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                for (id, pos) in new_live_positions {
                    self.pending_drop_pos.insert(id, pos);
                }
                self.selected_set = new_ids.iter().cloned().collect();
                self.selected = new_ids.last().cloned();
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: self.selected.clone(),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Pastes nodes from the canvas clipboard (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn paste_clipboard(
        &mut self,
        _session: &mut Session,
        _target_center: Option<(f32, f32)>,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("paste requires a document-backed build".to_owned())
    }

    /// Duplicates all currently selected nodes in place (`Ctrl+D`).
    pub fn duplicate_selected(&mut self, session: &mut Session) -> GraphEditOutcome {
        match self.copy_selected(session) {
            GraphEditOutcome::Rejected(err) => GraphEditOutcome::Rejected(err),
            _ => self.paste_clipboard(session, None),
        }
    }

    /// Completes an active `Ctrl+Right-Drag` knife wire-cut gesture, disconnecting
    /// every crossed wire (draft wires detach immediately; live wires detach when
    /// optional or report why a required Kernel input cannot be left unbound).
    #[cfg(feature = "documents")]
    pub fn finish_wire_cut(&mut self, session: &mut Session) -> Option<GraphEditOutcome> {
        let crossed = self.wire_cut_intersections();
        self.wire_cut = None;
        if crossed.is_empty() {
            return None;
        }
        let mut draft_cuts = 0usize;
        let mut live_cuts = Vec::new();
        let mut seen_live = BTreeSet::new();

        for edge in crossed {
            if let Some(d) = self.draft_nodes.iter_mut().find(|d| d.id == edge.to_node)
                && d.bound_inputs.remove(&edge.to_port).is_some()
            {
                draft_cuts += 1;
                continue;
            }
            let mut cleared_deferred = false;
            for d in &mut self.draft_nodes {
                let prev = d.deferred_outs.len();
                d.deferred_outs
                    .retain(|(dn, dp, _)| !(dn == &edge.to_node && dp == &edge.to_port));
                if d.deferred_outs.len() != prev {
                    cleared_deferred = true;
                }
            }
            if cleared_deferred {
                draft_cuts += 1;
                continue;
            }
            if !edge.to_node.starts_with("out:")
                && !is_placed_subgraph_node(&edge.to_node)
                && seen_live.insert((edge.to_node.clone(), edge.to_port.clone()))
            {
                live_cuts.push((edge.to_node, edge.to_port));
            }
        }

        if draft_cuts > 0 {
            self.bump_drafts();
        }
        if live_cuts.is_empty() {
            return Some(if draft_cuts > 0 {
                GraphEditOutcome::DraftUpdated {
                    summary: format!("cut {draft_cuts} draft wire(s)"),
                    select: None,
                }
            } else {
                GraphEditOutcome::Rejected(
                    "output wires stay connected · drag a new output onto `out:*` to switch"
                        .to_owned(),
                )
            });
        }

        let mut committed = 0usize;
        let mut required_blocked = 0usize;
        for (node, port) in live_cuts {
            match self.disconnect_input(session, &node, &port) {
                GraphEditOutcome::Committed { .. } => committed += 1,
                GraphEditOutcome::Rejected(_) => required_blocked += 1,
                GraphEditOutcome::DraftUpdated { .. } => draft_cuts += 1,
            }
        }
        if committed > 0 {
            Some(GraphEditOutcome::Committed {
                summary: format!("cut {} wire(s)", committed + draft_cuts),
                select: None,
            })
        } else if draft_cuts > 0 {
            Some(GraphEditOutcome::DraftUpdated {
                summary: format!("cut {draft_cuts} draft wire(s)"),
                select: None,
            })
        } else if required_blocked > 0 {
            Some(GraphEditOutcome::Rejected(format!(
                "{required_blocked} crossed wire(s) feed required Kernel inputs · rewire or Delete node to bypass"
            )))
        } else {
            None
        }
    }

    /// Completes an active knife wire-cut gesture (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn finish_wire_cut(&mut self, _session: &mut Session) -> Option<GraphEditOutcome> {
        self.wire_cut = None;
        None
    }
}
