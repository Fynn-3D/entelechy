//! Ephemeral 60 FPS live runtime state transitions and world-state
//! installation for the Multiverse Runtime.
//!
//! Keeps high-frequency frame evaluation and tile focus switches strictly
//! separate from the persistent [`super::UniverseNode`] DAG history: switching
//! live branches overwrites `live_states[branch]` in place and immediately
//! releases superseded frame Handles, while explicit persistent operations
//! (`commit`, `fork`, `checkout`, `step`, `diff`, `merge`, `isolate`) flush a
//! branch's parked live state into a single DAG node on demand.

use std::collections::BTreeMap;
use std::sync::Arc;

use entelechy_graph::NodeId;
use entelechy_kernel::{Context, Handle, KernelId, KernelVersion, Value};

use crate::Session;
use crate::session::Backing;

use super::{DEFAULT_BRANCH, LiveBranchState, UniverseId, UniverseNode};

impl Session {
    /// Bootstraps the multiverse DAG with root node `u0` on branch `"main"` if
    /// not yet active.
    pub(crate) fn ensure_multiverse(&mut self) -> Result<(), String> {
        if self.multiverse.is_active() {
            return Ok(());
        }
        if self.graph().is_none() {
            return Err("no scene is loaded".into());
        }
        if matches!(self.backing, crate::session::Backing::Bundled(_)) {
            return Err(
                "running a read-only compiled capsule; run `:fork [name]` first to edit or branch"
                    .into(),
            );
        }
        self.multiverse.active_workspace = DEFAULT_BRANCH.to_owned();
        self.multiverse
            .workspaces
            .entry(DEFAULT_BRANCH.to_owned())
            .or_default();
        let root_id = self.capture_live_as_node(None, None, Some("root".to_owned()))?;
        self.multiverse
            .branches
            .insert(DEFAULT_BRANCH.to_owned(), root_id);
        self.multiverse.head_branch = Some(DEFAULT_BRANCH.to_owned());
        self.multiverse.head_node = Some(root_id);
        Ok(())
    }

    /// Switches to `branch`'s live runtime state **without creating a new DAG
    /// history node**, parking the current `HEAD` branch's live state in place
    /// and releasing superseded frame Handles immediately.
    ///
    /// Used by the 60 FPS Multiverse Stage and non-mutating scoped `"universe"`
    /// queries so live playback keeps DAG node count and GPU memory strictly
    /// bounded at `O(active branches)` forever.
    pub(super) fn switch_branch_live(&mut self, branch: &str) -> Result<(), String> {
        let Some(&target_tip) = self.multiverse.branches.get(branch) else {
            let known = self.multiverse.branch_names();
            return Err(format!(
                "unknown universe `{branch}`; live branches are [{}]",
                known.join(", ")
            ));
        };
        if self.multiverse.head_branch.as_deref() == Some(branch) {
            return Ok(());
        }

        // Park current HEAD ephemerally in place (0 DAG nodes created).
        if let Some(prev_branch) = self.multiverse.head_branch.clone() {
            self.park_live_head_ephemeral(&prev_branch)?;
        }

        // Install target branch's latest live runtime state if it has one, else
        // its persistent DAG tip node.
        if let Some(live) = self.multiverse.live_states.remove(branch) {
            let res = self.install_world_state(
                &live.workspace,
                &live.kernels,
                &live.params,
                &live.states,
                live.frame,
                live.context,
            );
            // Release the parked Handles (the live Evaluator now holds its own
            // refs after `install_committed_handles`).
            for handle in live.states.into_values() {
                let _ = self.runtime.release(handle);
            }
            res?;
        } else {
            self.install_universe_node(target_tip)?;
        }

        self.multiverse.head_branch = Some(branch.to_owned());
        self.multiverse.head_node = Some(target_tip);
        Ok(())
    }

    /// Captures the currently active live session into `live_states[branch]`,
    /// immediately releasing any Handles held by the previous parked frame.
    pub(super) fn park_live_head_ephemeral(&mut self, branch: &str) -> Result<(), String> {
        let states = self
            .evaluator
            .capture_committed_handles(&mut self.runtime)
            .map_err(|e| e.to_string())?;
        let kernels: BTreeMap<KernelId, Arc<KernelVersion>> = self
            .runtime
            .kernels()
            .filter(|v| v.native().is_none())
            .map(|v| (v.id().clone(), Arc::clone(v)))
            .collect();
        let params = self.params().clone();
        let frame = self.eval_frames;
        let context = self.last_context;
        let workspace = if self.multiverse.active_workspace.is_empty() {
            DEFAULT_BRANCH.to_owned()
        } else {
            self.multiverse.active_workspace.clone()
        };
        let graph_hash = self.current_graph_hash();
        let scene_root = self.current_scene_root();
        let overlay_docs = self.capture_active_overlay_docs();

        let prev = self.multiverse.live_states.insert(
            branch.to_owned(),
            LiveBranchState {
                workspace,
                kernels,
                params,
                states,
                frame,
                context,
                graph_hash,
                scene_root,
                overlay_docs,
            },
        );
        if let Some(old) = prev {
            for handle in old.states.into_values() {
                let _ = self.runtime.release(handle);
            }
        }
        Ok(())
    }

    /// Drops any ephemeral live state parked for `branch` and releases its
    /// retained Handles immediately.
    pub(super) fn drop_branch_live_state(&mut self, branch: &str) {
        if let Some(old) = self.multiverse.live_states.remove(branch) {
            for handle in old.states.into_values() {
                let _ = self.runtime.release(handle);
            }
        }
    }

    /// Promotes `branch`'s ephemeral `live_states` entry (if any) into a single
    /// persistent [`UniverseNode`] on `branch` by transferring Handle ownership
    /// directly (zero extra retain/release). Called before persistent timeline
    /// operations (`fork`, `checkout`, `step`, `diff`, `merge`, `isolate`).
    pub(super) fn flush_branch_live_to_dag(&mut self, branch: &str) -> Result<(), String> {
        let Some(live) = self.multiverse.live_states.remove(branch) else {
            return Ok(());
        };
        let Some(&tip_id) = self.multiverse.branches.get(branch) else {
            for h in live.states.into_values() {
                let _ = self.runtime.release(h);
            }
            return Ok(());
        };
        let unchanged = self.multiverse.nodes.get(&tip_id).is_some_and(|node| {
            node.frame == live.frame
                && node.context.time.to_bits() == live.context.time.to_bits()
                && node.params == live.params
                && node.workspace == live.workspace
                && node.graph_hash == live.graph_hash
                && node.states == live.states
                && node.kernels.len() == live.kernels.len()
                && node
                    .kernels
                    .iter()
                    .all(|(k, v)| live.kernels.get(k).is_some_and(|lv| Arc::ptr_eq(v, lv)))
        });
        if unchanged {
            for h in live.states.into_values() {
                let _ = self.runtime.release(h);
            }
            return Ok(());
        }
        let world_hash = self.compute_world_hash(
            live.frame,
            live.context,
            &live.kernels,
            &live.params,
            &live.states,
        );
        let new_id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            new_id,
            UniverseNode {
                id: new_id,
                parent: Some(tip_id),
                merged_from: None,
                label: None,
                world_hash,
                frame: live.frame,
                context: live.context,
                kernels: live.kernels,
                params: live.params,
                states: live.states,
                workspace: live.workspace,
                graph_hash: live.graph_hash,
                scene_root: live.scene_root,
                overlay_docs: live.overlay_docs,
            },
        );
        self.multiverse.branches.insert(branch.to_owned(), new_id);
        if self.multiverse.head_branch.as_deref() == Some(branch) {
            self.multiverse.head_node = Some(new_id);
        }
        Ok(())
    }

    /// Commits live session state onto `HEAD` if live state diverged from
    /// `head_node`.
    pub(super) fn sync_head_if_dirty(&mut self) -> Result<UniverseId, String> {
        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        if !self.is_live_dirty_against(head_id) {
            return Ok(head_id);
        }
        self.commit_live_head(None, false)
    }

    pub(super) fn commit_live_head(
        &mut self,
        label: Option<String>,
        force_new: bool,
    ) -> Result<UniverseId, String> {
        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        if !force_new && label.is_none() && !self.is_live_dirty_against(head_id) {
            return Ok(head_id);
        }
        let new_id = self.capture_live_as_node(Some(head_id), None, label)?;
        if let Some(branch) = self.multiverse.head_branch.clone() {
            self.drop_branch_live_state(&branch);
            self.multiverse.branches.insert(branch, new_id);
        }
        self.multiverse.head_node = Some(new_id);
        Ok(new_id)
    }

    pub(super) fn is_live_dirty_against(&self, id: UniverseId) -> bool {
        let Some(node) = self.multiverse.nodes.get(&id) else {
            return true;
        };
        if self.eval_frames != node.frame
            || self.last_context.time.to_bits() != node.context.time.to_bits()
            || self.params() != &node.params
            || self.multiverse.active_workspace != node.workspace
            || self.current_graph_hash() != node.graph_hash
        {
            return true;
        }
        let mut live_count = 0usize;
        for version in self.runtime.kernels() {
            if version.native().is_some() {
                continue;
            }
            live_count += 1;
            match node.kernels.get(version.id()) {
                Some(saved) if Arc::ptr_eq(saved, version) => {}
                _ => return true,
            }
        }
        if live_count != node.kernels.len() {
            return true;
        }
        let live_states = self.evaluator.committed_states();
        if live_states.len() != node.states.len() {
            return true;
        }
        for (n, p, h) in live_states {
            if node.states.get(&(n, p)) != Some(&h) {
                return true;
            }
        }
        false
    }

    pub(super) fn capture_live_as_node(
        &mut self,
        parent: Option<UniverseId>,
        merged_from: Option<UniverseId>,
        label: Option<String>,
    ) -> Result<UniverseId, String> {
        let states = self
            .evaluator
            .capture_committed_handles(&mut self.runtime)
            .map_err(|e| e.to_string())?;
        let kernels: BTreeMap<KernelId, Arc<KernelVersion>> = self
            .runtime
            .kernels()
            .filter(|v| v.native().is_none())
            .map(|v| (v.id().clone(), Arc::clone(v)))
            .collect();
        let params = self.params().clone();
        let frame = self.eval_frames;
        let context = self.last_context;
        let workspace = if self.multiverse.active_workspace.is_empty() {
            DEFAULT_BRANCH.to_owned()
        } else {
            self.multiverse.active_workspace.clone()
        };
        let graph_hash = self.current_graph_hash();
        let scene_root = self.current_scene_root();
        let overlay_docs = self.capture_active_overlay_docs();
        let world_hash = self.compute_world_hash(frame, context, &kernels, &params, &states);
        let id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            id,
            UniverseNode {
                id,
                parent,
                merged_from,
                label,
                world_hash,
                frame,
                context,
                kernels,
                params,
                states,
                workspace,
                graph_hash,
                scene_root,
                overlay_docs,
            },
        );
        Ok(id)
    }

    pub(super) fn install_universe_node(&mut self, id: UniverseId) -> Result<(), String> {
        let (target_workspace, target_kernels, target_params, target_states, frame, context) = {
            let node = self
                .multiverse
                .nodes
                .get(&id)
                .ok_or_else(|| format!("universe `{id}` does not exist"))?;
            (
                node.workspace.clone(),
                node.kernels.clone(),
                node.params.clone(),
                node.states.clone(),
                node.frame,
                node.context,
            )
        };
        self.install_world_state(
            &target_workspace,
            &target_kernels,
            &target_params,
            &target_states,
            frame,
            context,
        )
    }

    pub(super) fn install_world_state(
        &mut self,
        target_workspace: &str,
        target_kernels: &BTreeMap<KernelId, Arc<KernelVersion>>,
        target_params: &BTreeMap<String, Value>,
        target_states: &BTreeMap<(NodeId, String), Handle>,
        frame: u64,
        context: Context,
    ) -> Result<(), String> {
        if !target_workspace.is_empty() && self.multiverse.active_workspace != target_workspace {
            self.switch_workspace_to(target_workspace)?;
        }

        // 1. Restore committed `<~` handles first (validates all handles atomically
        //    before mutating laws or params).
        self.evaluator
            .install_committed_handles(target_states, &mut self.runtime)
            .map_err(|e| e.to_string())?;

        // 2. Reinstate only changed Kernel versions so shared laws never bump
        //    `runtime.revision()` or invalidate compiled plans.
        let mut reinstate_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = Vec::new();
        for live in self.runtime.kernels() {
            if live.native().is_some() {
                continue;
            }
            if !target_kernels.contains_key(live.id()) {
                reinstate_diff.push((live.id().clone(), None));
            }
        }
        for (kid, wanted) in target_kernels {
            let same = self
                .runtime
                .kernel(kid)
                .is_some_and(|live| Arc::ptr_eq(&live, wanted));
            if !same {
                reinstate_diff.push((kid.clone(), Some(Arc::clone(wanted))));
            }
        }
        if !reinstate_diff.is_empty() {
            self.runtime.reinstate(reinstate_diff);
        }

        // 3. Restore parameter overrides only if they differ.
        if self.params() != target_params {
            self.replace_params_direct(target_params)?;
        }

        self.eval_frames = frame;
        self.last_context = context;
        self.has_evaluated = frame > 0 || !target_states.is_empty();
        self.last_report = None;
        self.failing = None;
        self.state_epoch = self.state_epoch.wrapping_add(1);
        Ok(())
    }

    pub(super) fn validate_param_overrides(
        &self,
        overrides: &BTreeMap<String, Value>,
    ) -> Result<BTreeMap<String, Value>, String> {
        let mut out = BTreeMap::new();
        let graph = self.graph();
        for (name, value) in overrides {
            let coerced = match graph.and_then(|g| g.params.iter().find(|p| &p.name == name)) {
                Some(param) => value.shaped_like(&param.default).ok_or_else(|| {
                    format!(
                        "param `{name}` is of type {}; `{value}` is not one",
                        param.ty
                    )
                })?,
                None => {
                    if let Some(g) = graph {
                        let known: Vec<&str> = g.params.iter().map(|p| p.name.as_str()).collect();
                        return Err(format!(
                            "unknown param `{name}`; declared params are [{}]",
                            known.join(", ")
                        ));
                    }
                    value.clone()
                }
            };
            out.insert(name.clone(), coerced);
        }
        Ok(out)
    }

    pub(crate) fn apply_param_direct(&mut self, name: &str, value: Value) -> Result<(), String> {
        match &mut self.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {
                self.settle_lowering();
                self.backing.docs_mut().scene.set_param(name, value)?;
                Ok(())
            }
            Backing::Bundled(b) => {
                b.params.insert(name.to_owned(), value);
                Ok(())
            }
        }
    }

    pub(crate) fn replace_params_direct(
        &mut self,
        params: &BTreeMap<String, Value>,
    ) -> Result<(), String> {
        match &mut self.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {
                self.settle_lowering();
                let docs = self.backing.docs_mut();
                docs.scene.clear_params();
                for (name, value) in params {
                    docs.scene.set_param(name, value.clone())?;
                }
                Ok(())
            }
            Backing::Bundled(b) => {
                b.params = params.clone();
                Ok(())
            }
        }
    }
}
