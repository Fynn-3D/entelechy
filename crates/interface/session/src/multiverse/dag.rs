//! Core persistent DAG operations (`status`, `tree`, `commit`, `fork`,
//! `checkout`, `step`, `drop`), ephemeral 60 FPS live state parking/switching,
//! and solver multiverse helpers.

use std::collections::BTreeMap;

use entelechy_graph::NodeId;
use entelechy_kernel::{Handle, Value};

use crate::Session;

use super::diff::validate_branch_name;
use super::stage::StageConfig;
use super::{
    MultiverseSharing, MultiverseStatus, MultiverseTree, UniverseDropResult, UniverseId,
    UniverseNode, UniverseStepResult, UniverseSummary,
};

impl Session {
    /// Whether this session has initialized a multiverse DAG.
    pub fn multiverse_active(&self) -> bool {
        self.multiverse.is_active()
    }

    /// Releases every Host/GPU handle retained by the multiverse DAG, live
    /// branch states, and stage tile caches, resetting it to empty. Called
    /// automatically when [`Session`] drops.
    pub fn multiverse_clear(&mut self) {
        let (handles, mut evaluators) = self.multiverse.take_all_resources();
        for ev in &mut evaluators {
            ev.clear(&mut self.runtime);
        }
        for handle in handles {
            let _ = self.runtime.release(handle);
        }
    }

    /// Retains `handle` as the cached primary picture output of `branch` for
    /// zero-readback Multiverse Stage presentation, releasing any prior handle.
    pub(crate) fn multiverse_cache_tile_output(&mut self, branch: &str, handle: Handle) {
        if self
            .multiverse
            .tile_cache
            .get(branch)
            .and_then(|tc| tc.last_output)
            == Some(handle)
        {
            return;
        }
        if self.runtime.retain(handle).is_err() {
            return;
        }
        let old = self
            .multiverse
            .tile_cache
            .entry(branch.to_owned())
            .or_default()
            .last_output
            .replace(handle);
        if let Some(prev) = old {
            let _ = self.runtime.release(prev);
        }
    }

    /// Invalidates the cached Multiverse Stage output of `branch` so even a
    /// `Frozen` background tile refreshes cleanly after an AI mutation.
    pub(crate) fn multiverse_invalidate_tile_output(&mut self, branch: &str) {
        let old = self
            .multiverse
            .tile_cache
            .get_mut(branch)
            .and_then(|tc| tc.last_output.take());
        if let Some(prev) = old {
            let _ = self.runtime.release(prev);
        }
    }

    /// Returns multiverse overview, bootstrapping `u0` on `main` if not yet
    /// initialized. Does not auto-commit live uncommitted edits so status stays
    /// read-only once active.
    pub fn universe_status(&mut self) -> Result<MultiverseStatus, String> {
        self.ensure_multiverse()?;
        let head_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let head_world_hash = self.multiverse.nodes[&head_node].world_hash;
        let head_dirty = self.is_live_dirty_against(head_node);
        let branches: BTreeMap<String, UniverseSummary> = self
            .multiverse
            .branches
            .iter()
            .map(|(name, &id)| {
                let summary = self.multiverse.summary(&self.multiverse.nodes[&id]);
                (name.clone(), summary)
            })
            .collect();
        Ok(MultiverseStatus {
            head_branch: self.multiverse.head_branch.clone(),
            head_node,
            head_world_hash,
            head_dirty,
            node_count: self.multiverse.nodes.len(),
            branches,
            sharing: self.compute_sharing(),
            prepared_cache: self.runtime.prepared_cache_stats(),
        })
    }

    /// Returns the complete multiverse DAG (`op: "universe", action: "tree"`).
    pub fn universe_tree(&mut self) -> Result<MultiverseTree, String> {
        self.ensure_multiverse()?;
        let head_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let head_dirty = self.is_live_dirty_against(head_node);
        let nodes = self
            .multiverse
            .nodes
            .values()
            .map(|node| self.multiverse.summary(node))
            .collect();
        Ok(MultiverseTree {
            head_branch: self.multiverse.head_branch.clone(),
            head_node,
            head_dirty,
            branches: self.multiverse.branches.clone(),
            nodes,
            sharing: self.compute_sharing(),
        })
    }

    /// Commits the live session state onto the active branch (or detached HEAD)
    /// as a new immutable [`UniverseNode`] if anything changed, or updates the
    /// checkpoint if already clean. Zero Field copies and zero GPU downloads.
    pub fn universe_commit(&mut self, label: Option<String>) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        let id = self.commit_live_head(label, false)?;
        Ok(self.multiverse.summary(&self.multiverse.nodes[&id]))
    }

    /// Forks a new named universe branch `name` from `from` (branch name or
    /// `uN`; defaults to current `HEAD`) with zero Field copies.
    pub fn universe_fork(
        &mut self,
        name: &str,
        from: Option<&str>,
        label: Option<String>,
        params: Option<&BTreeMap<String, Value>>,
        checkout: bool,
    ) -> Result<UniverseSummary, String> {
        self.universe_fork_ext(name, from, label, params, checkout, false, false)
    }

    /// Forks a new named universe branch with optional private CoW document
    /// isolation (`isolate: true`, so subsequent `.esn`/`.ent` edits never
    /// touch disk or sibling branches) and optional Multiverse Stage mounting
    /// (`stage: true`).
    #[allow(clippy::too_many_arguments)]
    pub fn universe_fork_ext(
        &mut self,
        name: &str,
        from: Option<&str>,
        label: Option<String>,
        params: Option<&BTreeMap<String, Value>>,
        checkout: bool,
        isolate: bool,
        stage: bool,
    ) -> Result<UniverseSummary, String> {
        validate_branch_name(name)?;
        self.ensure_multiverse()?;
        if self.multiverse.branches.contains_key(name) {
            return Err(format!("branch `{name}` already exists"));
        }
        // Auto-commit any uncommitted live progress on HEAD (and `from` if it
        // has ephemeral live stage ticks) before branching so forking captures
        // what the caller sees right now.
        self.sync_head_if_dirty()?;
        if let Some(src_branch) = from
            && self.multiverse.branches.contains_key(src_branch)
        {
            self.flush_branch_live_to_dag(src_branch)?;
        }

        let base_id = match from {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => self
                .multiverse
                .head_node
                .ok_or_else(|| "multiverse has no active HEAD".to_owned())?,
        };

        let validated_overrides = match params {
            Some(overrides) if !overrides.is_empty() => {
                Some(self.validate_param_overrides(overrides)?)
            }
            _ => None,
        };

        let tip_id = if validated_overrides.is_some() || label.is_some() {
            let base = &self.multiverse.nodes[&base_id];
            let mut next_params = base.params.clone();
            if let Some(overrides) = validated_overrides {
                for (k, v) in overrides {
                    next_params.insert(k, v);
                }
            }
            let next_kernels = base.kernels.clone();
            let frame = base.frame;
            let context = base.context;
            let workspace = base.workspace.clone();
            let graph_hash = base.graph_hash;
            let scene_root = base.scene_root.clone();
            let overlay_docs = base.overlay_docs.clone();
            let base_states: Vec<((NodeId, String), Handle)> =
                base.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

            // Retain every committed state handle zero-copy; roll back on error.
            let mut retained = Vec::with_capacity(base_states.len());
            let mut next_states = BTreeMap::new();
            for (key, handle) in base_states {
                if let Err(err) = self.runtime.retain(handle) {
                    for h in retained {
                        let _ = self.runtime.release(h);
                    }
                    return Err(format!("failed to retain state handle: {err}"));
                }
                retained.push(handle);
                next_states.insert(key, handle);
            }

            let world_hash =
                self.compute_world_hash(frame, context, &next_kernels, &next_params, &next_states);
            let new_id = self.multiverse.alloc_id();
            self.multiverse.nodes.insert(
                new_id,
                UniverseNode {
                    id: new_id,
                    parent: Some(base_id),
                    merged_from: None,
                    label,
                    world_hash,
                    frame,
                    context,
                    kernels: next_kernels,
                    params: next_params,
                    states: next_states,
                    workspace,
                    graph_hash,
                    scene_root,
                    overlay_docs,
                },
            );
            new_id
        } else {
            base_id
        };

        self.multiverse.branches.insert(name.to_owned(), tip_id);
        if isolate {
            self.isolate_branch_workspace(name)?;
        }
        let final_tip = self.multiverse.branches[name];
        if checkout {
            self.install_universe_node(final_tip)?;
            self.multiverse.head_branch = Some(name.to_owned());
            self.multiverse.head_node = Some(final_tip);
        }
        if stage {
            let _ = self.universe_stage(StageConfig {
                add: Some(name.to_owned()),
                ..StageConfig::default()
            });
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&final_tip]))
    }

    /// Switches the live session to `target` (branch name or `uN` node id) in
    /// `O(|changed laws| + |params| + |<~ ports|)` with zero Field copies and
    /// zero GPU→CPU downloads.
    ///
    /// When `discard` is `false`, any uncommitted live progress on the current
    /// branch is saved first; when `discard` is `true`, uncommitted progress is
    /// discarded.
    pub fn universe_checkout(
        &mut self,
        target: &str,
        discard: bool,
    ) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        if discard {
            if let Some(head_branch) = self.multiverse.head_branch.clone() {
                self.drop_branch_live_state(&head_branch);
            }
        } else {
            self.sync_head_if_dirty()?;
        }
        if self.multiverse.branches.contains_key(target) {
            self.flush_branch_live_to_dag(target)?;
        }
        let (branch, target_id) = self.multiverse.resolve_target(target)?;
        self.install_universe_node(target_id)?;
        self.multiverse.head_branch = branch;
        self.multiverse.head_node = Some(target_id);
        Ok(self.multiverse.summary(&self.multiverse.nodes[&target_id]))
    }

    /// Advances `target` (branch name; defaults to current `HEAD` branch) by
    /// `steps` frames (`1..=1000`), commits the resulting state onto `target`
    /// with zero Field copies, and restores the previous `HEAD` unless `target`
    /// is already `HEAD` or `checkout` is `true`.
    #[allow(clippy::too_many_arguments)]
    pub fn universe_step(
        &mut self,
        target: Option<&str>,
        steps: u64,
        dt: Option<f64>,
        time: Option<f64>,
        params: Option<&BTreeMap<String, Value>>,
        label: Option<String>,
        checkout: bool,
    ) -> Result<UniverseStepResult, String> {
        if steps == 0 || steps > 1000 {
            return Err(format!("`steps` must be between 1 and 1000, got {steps}"));
        }
        let dt_val = dt.unwrap_or(1.0 / 60.0);
        if !dt_val.is_finite() {
            return Err("`dt` must be a finite number".into());
        }
        if let Some(t) = time
            && !t.is_finite()
        {
            return Err("`time` must be a finite number".into());
        }
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        let target_branch = match target {
            Some(name) => {
                if !self.multiverse.branches.contains_key(name) {
                    return Err(format!(
                        "`step` requires a branch name; `{name}` is not a live branch"
                    ));
                }
                name.to_owned()
            }
            None => prev_branch.clone().ok_or_else(|| {
                "detached HEAD: pass a branch `target` or checkout a branch first".to_owned()
            })?,
        };
        self.flush_branch_live_to_dag(&target_branch)?;
        let target_tip = self.multiverse.branches[&target_branch];
        let switching =
            prev_branch.as_deref() != Some(target_branch.as_str()) || prev_node != target_tip;

        let validated_overrides = match params {
            Some(overrides) if !overrides.is_empty() => {
                Some(self.validate_param_overrides(overrides)?)
            }
            _ => None,
        };

        if switching {
            self.install_universe_node(target_tip)?;
        }

        // Execute stepping; on any failure roll the live session back to `prev_node`.
        let stepped = (|| -> Result<UniverseId, String> {
            if let Some(overrides) = validated_overrides {
                for (k, v) in overrides {
                    self.apply_param_direct(&k, v)?;
                }
            }
            for idx in 0..steps {
                let mut ctx = self.last_context;
                if let Some(start_t) = time {
                    ctx.time = start_t + (idx as f64) * dt_val;
                } else if self.has_evaluated || idx > 0 {
                    ctx.time += dt_val;
                }
                self.evaluate(&ctx).map_err(|e| e.to_string())?;
            }
            // Capture the stepped state as a new child of `target_tip`.
            let new_id = self.capture_live_as_node(Some(target_tip), None, label)?;
            self.multiverse
                .branches
                .insert(target_branch.clone(), new_id);
            Ok(new_id)
        })();

        match stepped {
            Ok(new_id) => {
                self.drop_branch_live_state(&target_branch);
                let restored_head = if switching && !checkout {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch.clone();
                    self.multiverse.head_node = Some(prev_node);
                    prev_branch
                } else {
                    self.multiverse.head_branch = Some(target_branch.clone());
                    self.multiverse.head_node = Some(new_id);
                    None
                };
                let summary = self.multiverse.summary(&self.multiverse.nodes[&new_id]);
                Ok(UniverseStepResult {
                    branch: target_branch,
                    node: summary,
                    steps_ran: steps,
                    restored_head,
                    sharing: self.compute_sharing(),
                })
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                Err(err)
            }
        }
    }

    /// Drops branch `branch` and immediately garbage-collects every
    /// [`UniverseNode`], ephemeral live state, tile cache, and workspace no
    /// longer reachable from any remaining branch or `HEAD`, releasing their
    /// retained Host/GPU handles.
    pub fn universe_drop(&mut self, branch: &str) -> Result<UniverseDropResult, String> {
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            return Err(format!("branch `{branch}` does not exist"));
        }
        if self.multiverse.head_branch.as_deref() == Some(branch) {
            return Err(format!(
                "cannot drop active branch `{branch}`; checkout another branch first"
            ));
        }
        if self.multiverse.branches.len() <= 1 {
            return Err("cannot drop the last remaining branch".into());
        }
        self.multiverse.stage.remove_branch(branch);
        self.multiverse.branches.remove(branch);
        let (freed_nodes, to_release, mut evaluators) = self.multiverse.gc();
        for ev in &mut evaluators {
            ev.clear(&mut self.runtime);
        }
        let released_handles = to_release.len();
        for handle in to_release {
            let _ = self.runtime.release(handle);
        }
        Ok(UniverseDropResult {
            dropped_branch: branch.to_owned(),
            freed_nodes,
            released_handles,
            sharing: self.compute_sharing(),
        })
    }

    /// Bootstraps the multiverse if needed, commits any dirty live HEAD state,
    /// and returns `(head_branch, head_node)` for hybrid multiverse solving.
    pub(crate) fn multiverse_ensure_and_sync(
        &mut self,
    ) -> Result<(Option<String>, UniverseId), String> {
        self.ensure_multiverse()?;
        let head_node = self.sync_head_if_dirty()?;
        Ok((self.multiverse.head_branch.clone(), head_node))
    }

    /// Resolves a branch name or `uN` universe id inside the active multiverse.
    pub(crate) fn multiverse_resolve_target(
        &self,
        target: &str,
    ) -> Result<(Option<String>, UniverseId), String> {
        self.multiverse.resolve_target(target)
    }

    /// Returns a clone of the parameter overrides stored on universe node `id`.
    pub(crate) fn multiverse_node_params(&self, id: UniverseId) -> Option<BTreeMap<String, Value>> {
        self.multiverse.nodes.get(&id).map(|n| n.params.clone())
    }

    /// Installs `id`'s laws, params, and committed `<~` handles into the live
    /// session zero-copy without moving `HEAD` pointers.
    pub(crate) fn multiverse_install_node(&mut self, id: UniverseId) -> Result<(), String> {
        self.install_universe_node(id)
    }

    /// Restores the live session and multiverse `HEAD` pointers back to
    /// `(branch, node)` cleanly.
    pub(crate) fn multiverse_restore_head(
        &mut self,
        branch: Option<String>,
        node: UniverseId,
    ) -> Result<(), String> {
        self.install_universe_node(node)?;
        self.multiverse.head_branch = branch;
        self.multiverse.head_node = Some(node);
        Ok(())
    }

    /// Returns the next unused `solve/N` branch prefix so repeated
    /// `keep_branches: true` solves never collide with earlier branches.
    pub(crate) fn multiverse_next_solve_prefix(&self) -> String {
        let mut run = 1u64;
        loop {
            let prefix = format!("solve/{run}/");
            if !self
                .multiverse
                .branches
                .keys()
                .any(|k| k.starts_with(&prefix))
            {
                return format!("solve/{run}");
            }
            run += 1;
        }
    }

    /// Current CoW structural-sharing telemetry across the multiverse DAG.
    pub(crate) fn multiverse_sharing(&self) -> MultiverseSharing {
        self.compute_sharing()
    }

    /// Creates an immutable zero-copy CoW child node of `base_id` with
    /// `overrides` overlaid on `base_id`'s parameters, optionally attaching
    /// branch name `branch_name` to the new node.
    pub(crate) fn multiverse_commit_solution_child(
        &mut self,
        base_id: UniverseId,
        branch_name: Option<&str>,
        label: String,
        overrides: &BTreeMap<String, Value>,
    ) -> Result<UniverseSummary, String> {
        if let Some(name) = branch_name {
            validate_branch_name(name)?;
            if self.multiverse.branches.contains_key(name) {
                return Err(format!("branch `{name}` already exists"));
            }
        }
        let validated = if overrides.is_empty() {
            BTreeMap::new()
        } else {
            self.validate_param_overrides(overrides)?
        };
        let base = self
            .multiverse
            .nodes
            .get(&base_id)
            .ok_or_else(|| format!("universe `{base_id}` does not exist"))?;
        let mut next_params = base.params.clone();
        for (k, v) in validated {
            next_params.insert(k, v);
        }
        let next_kernels = base.kernels.clone();
        let frame = base.frame;
        let context = base.context;
        let workspace = base.workspace.clone();
        let graph_hash = base.graph_hash;
        let scene_root = base.scene_root.clone();
        let overlay_docs = base.overlay_docs.clone();
        let base_states: Vec<((NodeId, String), Handle)> =
            base.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

        let mut retained = Vec::with_capacity(base_states.len());
        let mut next_states = BTreeMap::new();
        for (key, handle) in base_states {
            if let Err(err) = self.runtime.retain(handle) {
                for h in retained {
                    let _ = self.runtime.release(h);
                }
                return Err(format!("failed to retain state handle: {err}"));
            }
            retained.push(handle);
            next_states.insert(key, handle);
        }

        let world_hash =
            self.compute_world_hash(frame, context, &next_kernels, &next_params, &next_states);
        let new_id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            new_id,
            UniverseNode {
                id: new_id,
                parent: Some(base_id),
                merged_from: None,
                label: Some(label),
                world_hash,
                frame,
                context,
                kernels: next_kernels,
                params: next_params,
                states: next_states,
                workspace,
                graph_hash,
                scene_root,
                overlay_docs,
            },
        );
        if let Some(name) = branch_name {
            self.multiverse.branches.insert(name.to_owned(), new_id);
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&new_id]))
    }
}
