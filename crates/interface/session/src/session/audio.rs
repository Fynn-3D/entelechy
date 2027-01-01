//! Audio-exclusive DAG slicing, offload control, and live audio snapshot capture.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use entelechy_kernel::Handle;

use super::Session;

impl Session {
    /// Extracts an audio-exclusive DAG slice for independent real-time sound
    /// evaluation, respecting both session pins and any `extra_pinned` nodes
    /// (such as a live preview node).
    pub fn audio_slice(
        &self,
        extra_pinned: &[entelechy_graph::NodeId],
    ) -> Option<crate::audio_slice::AudioSlice> {
        let graph = self.world.backing.graph()?;
        let sound_output = self.sound_output_name()?;
        let mut pinned = self.pins.clone();
        pinned.extend(extra_pinned.iter().cloned());
        crate::audio_slice::AudioSlice::extract(graph, sound_output, &self.runtime, &pinned)
    }

    /// Enables or disables skipping the audio-private cone during
    /// [`Session::evaluate`] while an external real-time sound worker owns
    /// `slice`. Automatically disengages if the loaded graph changes.
    pub fn set_audio_offload(&mut self, slice: Option<&crate::audio_slice::AudioSlice>) {
        self.audio_offload = slice.and_then(|slice| {
            let current = self.world.backing.shared_graph()?.clone();
            Some((current, Arc::clone(&slice.main_graph)))
        });
        if self.audio_offload.is_none() {
            self.audio_boundary_fetches.clear();
            self.audio_boundary_cache.clear();
        }
        self.repin_at = None;
    }

    /// Whether [`Session::evaluate`] currently skips an offloaded audio cone
    /// for the active graph.
    pub fn is_audio_offloaded(&self) -> bool {
        matches!(
            (&self.audio_offload, self.world.backing.shared_graph()),
            (Some((for_graph, _)), Some(current)) if Arc::ptr_eq(for_graph, current)
        )
    }

    /// Whether `node` exists in the active scene graph but is currently skipped
    /// by the offloaded audio-worker `main_graph`.
    pub fn is_offloaded_node(&self, node: &entelechy_graph::NodeId) -> bool {
        matches!(
            (&self.audio_offload, self.world.backing.shared_graph()),
            (Some((for_graph, main_graph)), Some(current))
                if Arc::ptr_eq(for_graph, current)
                    && current.nodes.iter().any(|n| n.id == *node)
                    && !main_graph.nodes.iter().any(|n| n.id == *node)
        )
    }

    /// The nodes in the active scene graph currently skipped by the offloaded
    /// audio-worker `main_graph`.
    pub fn offloaded_nodes(&self) -> BTreeSet<entelechy_graph::NodeId> {
        let Some((for_graph, main_graph)) = &self.audio_offload else {
            return BTreeSet::new();
        };
        let Some(current) = self.world.backing.shared_graph() else {
            return BTreeSet::new();
        };
        if !Arc::ptr_eq(for_graph, current) {
            return BTreeSet::new();
        }
        let main_ids: BTreeSet<&entelechy_graph::NodeId> =
            main_graph.nodes.iter().map(|n| &n.id).collect();
        current
            .nodes
            .iter()
            .filter(|n| !main_ids.contains(&n.id))
            .map(|n| n.id.clone())
            .collect()
    }

    /// Collects the validated IR modules, generations, and sources for every
    /// Kernel referenced by `slice`.
    pub fn audio_modules(
        &self,
        slice: &crate::audio_slice::AudioSlice,
    ) -> Option<Vec<crate::audio_slice::AudioModule>> {
        let mut modules = Vec::with_capacity(slice.kernels.len());
        for id in &slice.kernels {
            let version = self.runtime.kernel(id)?;
            let module = version.module()?.clone();
            modules.push(crate::audio_slice::AudioModule {
                id: id.clone(),
                generation: version.generation(),
                module,
                source: version.source().to_owned(),
            });
        }
        Some(modules)
    }

    /// Captures a lightweight Host-memory snapshot of all boundary outputs
    /// from `main_graph`, changed scene externals, and graph parameters for
    /// `slice`. Returns `None` if any required boundary Field is missing,
    /// device-only, or exceeds [`crate::audio_slice::MAX_BOUNDARY_BYTES`].
    pub fn capture_audio_snapshot(
        &self,
        slice: &crate::audio_slice::AudioSlice,
        known_externals: &BTreeMap<String, Handle>,
    ) -> Option<crate::audio_slice::AudioSnapshot> {
        let host = self.runtime.host();
        let mut boundaries = Vec::with_capacity(slice.boundaries.len());
        let mut boundary_bytes = 0usize;
        for boundary in &slice.boundaries {
            let handle = self.cached(&boundary.node, &boundary.port)?;
            let data = host.data(handle).ok()?;
            boundary_bytes = boundary_bytes.saturating_add(data.values().len() * 4);
            if boundary_bytes > crate::audio_slice::MAX_BOUNDARY_BYTES {
                return None;
            }
            boundaries.push((boundary.external.clone(), data.clone()));
        }

        let handles = self.world.backing.handles();
        let mut changed_externals = Vec::new();
        let mut ext_bytes = 0usize;
        for name in &slice.externals {
            let Some(&handle) = handles.get(name) else {
                continue;
            };
            if known_externals.get(name) == Some(&handle) {
                continue;
            }
            let data = host.data(handle).ok()?;
            ext_bytes = ext_bytes.saturating_add(data.values().len() * 4);
            if ext_bytes > crate::audio_slice::MAX_EXTERNAL_BYTES {
                return None;
            }
            changed_externals.push((name.clone(), handle, data.clone()));
        }

        Some(crate::audio_slice::AudioSnapshot {
            boundaries,
            changed_externals,
            params: self.world.backing.params().clone(),
        })
    }

    /// Captures an [`crate::audio_slice::AudioSnapshot`] for a live sound
    /// worker, transparently pipelining device-resident boundary Fields (such
    /// as GPU-computed neural loss scalars) across frames via non-blocking
    /// [`entelechy_kernel::Fetch`] readbacks so GPU-only training loops keep
    /// the dedicated real-time sound worker alive without pipeline stalls.
    pub fn capture_audio_snapshot_live(
        &mut self,
        slice: &crate::audio_slice::AudioSlice,
        known_externals: &BTreeMap<String, Handle>,
        block_first: bool,
    ) -> Option<crate::audio_slice::AudioSnapshot> {
        let mut boundaries = Vec::with_capacity(slice.boundaries.len());
        let mut boundary_bytes = 0usize;
        for boundary in &slice.boundaries {
            let key = (boundary.node.clone(), boundary.port.clone());
            let handle = self.cached(&boundary.node, &boundary.port)?;
            let data = if let Ok(data) = self.runtime.host().data(handle) {
                self.audio_boundary_fetches.remove(&key);
                let cloned = data.clone();
                // Keep the latest Host value cached so if this producer
                // promotes onto the GPU on a later frame, the audio worker
                // transitions seamlessly into 1-frame overlapped async fetches
                // with zero stall and never drops out of dedicated audio mode.
                self.audio_boundary_cache.insert(key, cloned.clone());
                cloned
            } else {
                let bytes = {
                    let host = self.runtime.host();
                    let schema = host.schema(handle).ok()?;
                    let domain = host.domain(handle).ok()?;
                    schema.storage_words(domain.count()).saturating_mul(4)
                };
                if boundary_bytes.saturating_add(bytes) > crate::audio_slice::MAX_BOUNDARY_BYTES {
                    return None;
                }
                // Redeem the previous frame's overlapped async fetch (already
                // completed behind the frame in flight) before queuing this
                // frame's handle.
                if let Some((_, pending)) = self.audio_boundary_fetches.remove(&key)
                    && let Ok(landed) = pending.take()
                {
                    self.audio_boundary_cache.insert(key.clone(), landed);
                }
                if let Some(cached) = self.audio_boundary_cache.get(&key).cloned() {
                    if let Ok(next) = self.fetch(handle) {
                        self.audio_boundary_fetches.insert(key, (handle, next));
                    }
                    cached
                } else {
                    // First observation of a device-resident boundary (startup
                    // or hot-reload): seed once so subsequent frames stay
                    // 1-frame overlapped without stalling or dropping offload.
                    let _ = block_first;
                    let landed = self.fetch(handle).ok()?.take().ok()?;
                    self.audio_boundary_cache.insert(key, landed.clone());
                    landed
                }
            };
            boundary_bytes = boundary_bytes.saturating_add(data.values().len() * 4);
            if boundary_bytes > crate::audio_slice::MAX_BOUNDARY_BYTES {
                return None;
            }
            boundaries.push((boundary.external.clone(), data));
        }

        let handles = self.world.backing.handles();
        let host = self.runtime.host();
        let mut changed_externals = Vec::new();
        let mut ext_bytes = 0usize;
        for name in &slice.externals {
            let Some(&handle) = handles.get(name) else {
                continue;
            };
            if known_externals.get(name) == Some(&handle) {
                continue;
            }
            let data = host.data(handle).ok()?;
            ext_bytes = ext_bytes.saturating_add(data.values().len() * 4);
            if ext_bytes > crate::audio_slice::MAX_EXTERNAL_BYTES {
                return None;
            }
            changed_externals.push((name.clone(), handle, data.clone()));
        }

        Some(crate::audio_slice::AudioSnapshot {
            boundaries,
            changed_externals,
            params: self.world.backing.params().clone(),
        })
    }
}
