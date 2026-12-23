//! Audio stream pause synchronization and offloaded sound-worker lifecycle.

use std::collections::BTreeMap;
use std::sync::Arc;

use entelechy_graph::{Graph, NodeId};
use entelechy_session::audio_slice::AudioSlice;
use entelechy_session::play::View;

use crate::audio::Audio;
use crate::sound_worker::PreparedWorker;

use super::{WindowHooks, WindowRunner};

impl<H: WindowHooks> WindowRunner<H> {
    /// Synchronizes hardware audio stream pause and any offloaded sound
    /// worker's clock with `self.play.paused()`.
    pub fn sync_audio_pause(&mut self) {
        let paused = self.play.paused();
        if let Some(audio) = &mut self.audio {
            audio.set_paused(paused);
        }
        if let Some(worker) = &self.sound_worker {
            worker.sync_clock(
                self.play.time(),
                paused,
                self.play.held_input(),
                self.session.state_epoch(),
            );
        }
    }

    /// Stops any offloaded background audio worker and detaches session offload.
    pub fn stop_sound_worker(&mut self) {
        if let Some(mut worker) = self.sound_worker.take() {
            worker.stop();
        }
        self.pending_audio_slice = None;
        self.session.set_audio_offload(None);
    }

    fn extra_pinned(&self) -> Vec<NodeId> {
        self.play.preview_node().cloned().into_iter().collect()
    }

    pub(super) fn reconcile_audio_before_frame(&mut self) {
        if !self.audio_allowed || self.audio_failed || self.play.replaying() {
            if self.sound_worker.is_some() || self.pending_audio_slice.is_some() {
                self.stop_sound_worker();
            }
            return;
        }
        let Some(current) = self.session.shared_graph() else {
            return;
        };
        let preview = self.play.preview_node().cloned();

        if let Some(worker) = &self.sound_worker {
            if let Some(error) = worker.take_error() {
                eprintln!("audio worker fallback: {error}");
                self.stop_sound_worker();
                self.offload_checked = Some((current, preview));
                return;
            }
            if preview
                .as_ref()
                .is_some_and(|node| worker.slice().private_nodes.contains(node))
            {
                self.stop_sound_worker();
                return;
            }
            if !Arc::ptr_eq(worker.source_graph(), &current) {
                let extra = self.extra_pinned();
                if let Some(slice) = self.session.audio_slice(&extra)
                    && let Some(modules) = self.session.audio_modules(&slice)
                {
                    self.session.set_audio_offload(Some(&slice));
                    if let Some(worker) = &mut self.sound_worker {
                        worker.hot_reload(Some(current), Some(slice), modules);
                    }
                } else {
                    self.stop_sound_worker();
                    self.offload_checked = Some((current, preview));
                }
            }
            self.sync_audio_pause();
            return;
        }

        if let Some((for_graph, _)) = &self.pending_audio_slice
            && !Arc::ptr_eq(for_graph, &current)
        {
            self.pending_audio_slice = None;
            self.session.set_audio_offload(None);
        }

        if self.pending_audio_slice.is_none() {
            let already_checked = self
                .offload_checked
                .as_ref()
                .is_some_and(|(g, p)| Arc::ptr_eq(g, &current) && *p == preview);
            if !already_checked {
                let extra = self.extra_pinned();
                if let Some(slice) = self.session.audio_slice(&extra) {
                    self.session.set_audio_offload(Some(&slice));
                    self.pending_audio_slice = Some((current, slice));
                } else {
                    self.offload_checked = Some((current, preview));
                }
            }
        }
    }

    pub(super) fn sync_audio_after_frame(
        &mut self,
        view: View,
        sound: Option<entelechy_kernel::Handle>,
    ) {
        if !self.audio_allowed || self.audio_failed {
            return;
        }
        if self.play.replaying() {
            self.sound(sound);
            return;
        }

        if let Some((for_graph, slice)) = self.pending_audio_slice.take() {
            let current = self.session.shared_graph();
            let same_graph = current.as_ref().is_some_and(|g| Arc::ptr_eq(g, &for_graph));
            if same_graph && self.start_sound_worker(for_graph.clone(), slice, view) {
                return;
            }
            self.session.set_audio_offload(None);
            self.offload_checked = Some((for_graph, self.play.preview_node().cloned()));
            if sound.is_some() {
                self.sound(sound);
            }
            return;
        }

        if self.sound_worker.is_some() {
            self.update_sound_worker(view);
            return;
        }

        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(sound);
    }

    fn start_sound_worker(
        &mut self,
        source_graph: Arc<Graph>,
        slice: AudioSlice,
        view: View,
    ) -> bool {
        let Some(modules) = self.session.audio_modules(&slice) else {
            return false;
        };
        let empty = BTreeMap::new();
        let Some(snapshot) = self
            .session
            .capture_audio_snapshot_live(&slice, &empty, true)
        else {
            return false;
        };
        let mut known_externals = BTreeMap::new();
        for (name, handle, _) in &snapshot.changed_externals {
            known_externals.insert(name.clone(), *handle);
        }
        let initial_rate = self
            .audio
            .as_ref()
            .map_or(48_000.0, |audio| audio.rate() as f32);
        let Ok((prepared, primed)) = PreparedWorker::prepare(
            slice,
            modules,
            snapshot,
            self.play.held_input(),
            view.window,
            view.scale,
            self.play.time(),
            self.play.paused(),
            self.session.state_epoch(),
            initial_rate,
        ) else {
            return false;
        };

        // Reopen primed on fresh first-block geometry so the ring opens with
        // real PCM queued before playback begins.
        self.audio = None;
        let audio = match Audio::open_primed(primed.frames, &primed.words, primed.channels) {
            Ok(mut audio) => {
                audio.set_paused(self.play.paused());
                let desc = audio.describe();
                eprintln!("audio: {desc} (dedicated audio clock)");
                self.play.sound_opened(desc);
                audio
            }
            Err(error) => {
                eprintln!("audio unavailable: {error}");
                self.audio_failed = true;
                return false;
            }
        };
        let feeder = audio.feeder();
        match prepared.spawn(source_graph, known_externals, feeder) {
            Ok(worker) => {
                self.audio = Some(audio);
                self.sound_worker = Some(worker);
                true
            }
            Err(error) => {
                eprintln!("audio worker unavailable: {error}");
                false
            }
        }
    }

    fn update_sound_worker(&mut self, view: View) {
        let Some(current) = self.session.shared_graph() else {
            self.stop_sound_worker();
            return;
        };
        let (graph_changed, kernels_changed) = {
            let Some(worker) = &self.sound_worker else {
                return;
            };
            let graph_changed = !Arc::ptr_eq(worker.source_graph(), &current);
            let kernels_changed = worker.slice().kernels.iter().any(|id| {
                self.session.runtime().kernel(id).map(|v| v.generation())
                    != worker.generations().get(id).copied()
            });
            (graph_changed, kernels_changed)
        };

        if graph_changed {
            let extra = self.extra_pinned();
            if let Some(slice) = self.session.audio_slice(&extra)
                && let Some(modules) = self.session.audio_modules(&slice)
            {
                self.session.set_audio_offload(Some(&slice));
                if let Some(worker) = &mut self.sound_worker {
                    worker.hot_reload(Some(current), Some(slice), modules);
                }
            } else {
                self.stop_sound_worker();
                self.offload_checked = Some((current, self.play.preview_node().cloned()));
                return;
            }
        } else if kernels_changed {
            let modules = self
                .sound_worker
                .as_ref()
                .and_then(|worker| self.session.audio_modules(worker.slice()));
            if let Some(modules) = modules {
                if let Some(worker) = &mut self.sound_worker {
                    worker.hot_reload(None, None, modules);
                }
            } else {
                self.stop_sound_worker();
                self.offload_checked = Some((current, self.play.preview_node().cloned()));
                return;
            }
        }

        let snapshot = self.sound_worker.as_ref().and_then(|worker| {
            self.session.capture_audio_snapshot_live(
                worker.slice(),
                worker.known_externals(),
                false,
            )
        });
        let Some(snapshot) = snapshot else {
            self.stop_sound_worker();
            if let Some(g) = self.session.shared_graph() {
                self.offload_checked = Some((g, self.play.preview_node().cloned()));
            }
            return;
        };
        let paused = self.play.paused();
        if let Some(audio) = &mut self.audio {
            audio.set_paused(paused);
        }
        if let Some(worker) = &mut self.sound_worker {
            worker.publish_frame(
                Some(snapshot),
                self.play.held_input(),
                view.window,
                view.scale,
                self.play.time(),
                paused,
                self.session.state_epoch(),
            );
        }
    }
    pub(super) fn sound(&mut self, sound: Option<entelechy_kernel::Handle>) {
        if !self.audio_allowed || self.audio_failed {
            return;
        }
        let Some(handle) = sound else {
            return;
        };
        let (frames, words_per_frame) = {
            let host = self.session.runtime().host();
            (
                host.domain(handle).map(|d| d.count()).unwrap_or(0),
                host.schema(handle).map(|s| s.value_words()).unwrap_or(0),
            )
        };
        if self.audio.is_none() {
            match Audio::open(frames) {
                Ok(audio) => {
                    eprintln!("audio: {}", audio.describe());
                    self.play.sound_opened(audio.describe());
                    self.audio = Some(audio);
                }
                Err(error) => {
                    eprintln!("audio unavailable: {error}");
                    self.audio_failed = true;
                    return;
                }
            }
        }
        let Some(words) = self.play.heard(&mut self.session, handle) else {
            return;
        };
        if let Some(audio) = &mut self.audio {
            audio.push(&words, words_per_frame);
        }
    }
}
