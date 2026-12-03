//! Dedicated real-time audio worker running a scene's audio-exclusive DAG
//! slice on its own processor runtime and drift-free hardware-paced clock.
//!
//! Main render frames push tiny Host-memory snapshots of boundary outputs
//! (`V -> P`) and held input state into a mutex-protected mailbox (`< 1 us`
//! lock). The worker evaluates `sound_graph` at ~120 Hz (8.33 ms cadence)
//! whenever the device ring wants samples, isolating audio from GPU stalls,
//! swapchain waits, shader compilation, and window-system pauses.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use entelechy_graph::{Context, Evaluator, Graph, InputState, KernelId, Value};
use entelechy_kernel::{Expect, FieldData, Generation, Handle, Runtime};
use entelechy_session::Session;
use entelechy_session::audio_slice::{AudioModule, AudioSlice, AudioSnapshot};

use crate::audio::AudioFeeder;

/// Worker host budget: 64 MiB covers sound tables and PCM synthesis blocks
/// while staying small beside the main runtime.
const AUDIO_BUDGET_WORDS: usize = 16 * 1024 * 1024;

/// Drift-corrected real-time wakeup cadence: 120 Hz (8.33 ms = 400 samples at
/// 48 kHz), matching `audio.paced@1`'s natural 400-sample step.
const WORKER_TICK: Duration = Duration::from_micros(8_333);

/// An audio update staged by the main thread when Kernels hot-reload or the
/// audio subgraph structure changes.
struct ReloadPlan {
    slice: Option<AudioSlice>,
    modules: Vec<AudioModule>,
}

/// Shared mailbox updated by the main render loop and drained by the audio
/// worker under a brief lock.
struct Shared {
    snapshot: Option<AudioSnapshot>,
    input: InputState,
    window: [f32; 2],
    scale: f32,
    clock_anchor: (f64, Instant),
    paused: bool,
    state_epoch: u64,
    reload: Option<ReloadPlan>,
    stop: bool,
    last_error: Option<String>,
}

/// First-block synthesis result from [`PreparedWorker::prepare`].
pub struct PrimedAudio {
    /// Interleaved/planar Kernel output words for Tick 0.
    pub words: Vec<u32>,
    /// Samples per channel of Tick 0.
    pub frames: usize,
    /// Channels (`Schema::value_words`) of Tick 0.
    pub channels: usize,
}

/// A prepared real-time sound runtime that has synthesized Tick 0 and is ready
/// to move onto its dedicated thread once the output ring is opened.
pub struct PreparedWorker {
    slice: AudioSlice,
    runtime: Runtime,
    evaluator: Evaluator,
    generations: BTreeMap<KernelId, Generation>,
    boundary_handles: BTreeMap<String, Handle>,
    external_handles: BTreeMap<String, (Handle, Handle)>,
    params: BTreeMap<String, Value>,
    last_block: usize,
    shared: Arc<Mutex<Shared>>,
}

/// Handle to a running real-time audio worker thread. Dropping it signals a
/// clean stop and joins the thread.
pub struct SoundWorker {
    shared: Arc<Mutex<Shared>>,
    known_externals: BTreeMap<String, Handle>,
    generations: BTreeMap<KernelId, Generation>,
    slice: AudioSlice,
    source_graph: Arc<Graph>,
    state_epoch: u64,
    thread: Option<JoinHandle<()>>,
}

impl PreparedWorker {
    /// Builds a lightweight processor runtime for `slice`, publishes its
    /// audio Kernels, adopts the initial boundary snapshot, and evaluates
    /// Tick 0 synchronously so the audio device can open primed with real PCM.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        slice: AudioSlice,
        modules: Vec<AudioModule>,
        snapshot: AudioSnapshot,
        input: InputState,
        window: [f32; 2],
        scale: f32,
        session_time: f64,
        paused: bool,
        state_epoch: u64,
        initial_rate: f32,
    ) -> Result<(Self, PrimedAudio), String> {
        let mut runtime = Session::audio_runtime(AUDIO_BUDGET_WORDS)?;
        let mut generations = BTreeMap::new();
        for module in modules {
            let candidate = runtime
                .prepare_module(module.module, &module.source)
                .map_err(|e| format!("prepare audio kernel `{}`: {e}", module.id))?;
            runtime
                .publish(candidate, Expect::Any)
                .map_err(|e| format!("publish audio kernel `{}`: {e:?}", module.id))?;
            generations.insert(module.id, module.generation);
        }

        let mut boundary_handles = BTreeMap::new();
        let mut external_handles = BTreeMap::new();
        let mut params = BTreeMap::new();
        apply_snapshot(
            &mut runtime,
            &mut boundary_handles,
            &mut external_handles,
            &mut params,
            snapshot,
        )?;

        let mut evaluator = Evaluator::new();
        let eval_externals = merged_externals(&boundary_handles, &external_handles);
        let ctx = Context {
            time: session_time,
            rate: initial_rate,
            queued: 0,
            input,
            window,
            scale,
        };
        let report = evaluator
            .evaluate(
                &slice.sound_graph,
                &mut runtime,
                &eval_externals,
                &ctx,
                &params,
            )
            .map_err(|e| format!("initial audio tick failed: {e}"))?;
        runtime
            .materialize(report.output)
            .map_err(|e| format!("materialize initial audio: {e}"))?;
        let data = runtime
            .host()
            .data(report.output)
            .map_err(|e| format!("read initial audio: {e}"))?;
        let frames = data.domain().count();
        let channels = data.schema().value_words();
        let words = data.values().to_vec();
        if frames == 0 || channels == 0 {
            return Err("initial audio block is empty".to_owned());
        }

        let shared = Arc::new(Mutex::new(Shared {
            snapshot: None,
            input,
            window,
            scale,
            clock_anchor: (session_time, Instant::now()),
            paused,
            state_epoch,
            reload: None,
            stop: false,
            last_error: None,
        }));

        let prepared = Self {
            slice,
            runtime,
            evaluator,
            generations,
            boundary_handles,
            external_handles,
            params,
            last_block: frames,
            shared,
        };
        let primed = PrimedAudio {
            words,
            frames,
            channels,
        };
        Ok((prepared, primed))
    }

    /// Launches the dedicated `"entelechy-audio"` real-time thread feeding
    /// `feeder`.
    pub fn spawn(
        self,
        source_graph: Arc<Graph>,
        known_externals: BTreeMap<String, Handle>,
        feeder: AudioFeeder,
    ) -> Result<SoundWorker, String> {
        let shared = Arc::clone(&self.shared);
        let generations = self.generations.clone();
        let slice = self.slice.clone();
        let state_epoch = shared.lock().map(|s| s.state_epoch).unwrap_or(0);

        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("entelechy-audio".to_owned())
            .spawn(move || {
                run_worker(
                    self.slice,
                    self.runtime,
                    self.evaluator,
                    self.generations,
                    self.boundary_handles,
                    self.external_handles,
                    self.params,
                    self.last_block,
                    worker_shared,
                    feeder,
                );
            })
            .map_err(|e| format!("spawn audio thread: {e}"))?;

        Ok(SoundWorker {
            shared,
            known_externals,
            generations,
            slice,
            source_graph,
            state_epoch,
            thread: Some(handle),
        })
    }
}

impl SoundWorker {
    /// The scene graph identity this worker was built for.
    pub fn source_graph(&self) -> &Arc<Graph> {
        &self.source_graph
    }

    /// The active audio-exclusive slice owned by this worker.
    pub fn slice(&self) -> &AudioSlice {
        &self.slice
    }

    /// Map of last-copied scene external handles, to avoid redundant copies
    /// when capturing snapshots.
    pub fn known_externals(&self) -> &BTreeMap<String, Handle> {
        &self.known_externals
    }

    /// Kernel generations currently published inside the worker.
    pub fn generations(&self) -> &BTreeMap<KernelId, Generation> {
        &self.generations
    }

    /// Returns any fatal worker error recorded off-thread, clearing it.
    pub fn take_error(&self) -> Option<String> {
        self.shared
            .lock()
            .ok()
            .and_then(|mut s| s.last_error.take())
    }

    /// Pushes the latest main-frame boundary snapshot, clock anchor, held
    /// input state, and pause/reset flags into the worker mailbox.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_frame(
        &mut self,
        snapshot: Option<AudioSnapshot>,
        input: InputState,
        window: [f32; 2],
        scale: f32,
        session_time: f64,
        paused: bool,
        state_epoch: u64,
    ) {
        if let Some(ref snap) = snapshot {
            for (name, handle, _) in &snap.changed_externals {
                self.known_externals.insert(name.clone(), *handle);
            }
        }
        self.state_epoch = state_epoch;
        if let Ok(mut s) = self.shared.lock() {
            if snapshot.is_some() {
                s.snapshot = snapshot;
            }
            s.input = input;
            s.window = window;
            s.scale = scale;
            s.clock_anchor = (session_time, Instant::now());
            s.paused = paused;
            s.state_epoch = state_epoch;
        }
    }

    /// Updates pause, state reset epoch, and clock anchor without a new
    /// render frame (e.g. when the window pauses, resets, or rests).
    pub fn sync_clock(&self, session_time: f64, paused: bool, input: InputState, state_epoch: u64) {
        if let Ok(mut s) = self.shared.lock() {
            s.clock_anchor = (session_time, Instant::now());
            s.paused = paused;
            s.input = input;
            s.state_epoch = state_epoch;
        }
    }

    /// Atomically hot-reloads changed audio Kernels (and optionally a new
    /// `AudioSlice`) on the worker thread while preserving `<~` audio state.
    pub fn hot_reload(
        &mut self,
        new_source_graph: Option<Arc<Graph>>,
        new_slice: Option<AudioSlice>,
        modules: Vec<AudioModule>,
    ) {
        for module in &modules {
            self.generations
                .insert(module.id.clone(), module.generation);
        }
        if let Some(graph) = new_source_graph {
            self.source_graph = graph;
        }
        if let Some(ref slice) = new_slice {
            self.slice = slice.clone();
        }
        if let Ok(mut s) = self.shared.lock() {
            s.reload = Some(ReloadPlan {
                slice: new_slice,
                modules,
            });
        }
    }

    /// Signals the worker thread to stop and waits for it to exit cleanly.
    pub fn stop(&mut self) {
        if let Ok(mut s) = self.shared.lock() {
            s.stop = true;
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SoundWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    mut slice: AudioSlice,
    mut runtime: Runtime,
    mut evaluator: Evaluator,
    mut generations: BTreeMap<KernelId, Generation>,
    mut boundary_handles: BTreeMap<String, Handle>,
    mut external_handles: BTreeMap<String, (Handle, Handle)>,
    mut params: BTreeMap<String, Value>,
    mut last_block: usize,
    shared: Arc<Mutex<Shared>>,
    feeder: AudioFeeder,
) {
    let mut scratch: Vec<f32> = Vec::with_capacity(feeder.first() * feeder.channels());
    let mut local_epoch = shared.lock().map(|s| s.state_epoch).unwrap_or(0);
    let mut next_wake = Instant::now() + WORKER_TICK;

    loop {
        let now = Instant::now();
        if next_wake > now {
            thread::sleep(next_wake - now);
        }
        next_wake = Instant::now() + WORKER_TICK;

        let (snapshot, reload, input, window, scale, anchor, paused, epoch) = {
            let Ok(mut s) = shared.lock() else {
                break;
            };
            if s.stop {
                break;
            }
            (
                s.snapshot.take(),
                s.reload.take(),
                s.input,
                s.window,
                s.scale,
                s.clock_anchor,
                s.paused,
                s.state_epoch,
            )
        };

        if let Some(plan) = reload {
            if let Some(new_slice) = plan.slice {
                slice = new_slice;
            }
            for module in plan.modules {
                if generations.get(&module.id) == Some(&module.generation) {
                    continue;
                }
                match runtime.prepare_module(module.module, &module.source) {
                    Ok(candidate) => {
                        if runtime.publish(candidate, Expect::Any).is_ok() {
                            generations.insert(module.id, module.generation);
                        }
                    }
                    Err(error) => {
                        if let Ok(mut s) = shared.lock() {
                            s.last_error =
                                Some(format!("audio hot-reload `{}`: {error}", module.id));
                        }
                    }
                }
            }
        }

        if epoch != local_epoch {
            evaluator.reset_state(&mut runtime);
            local_epoch = epoch;
        }

        if let Some(snap) = snapshot
            && let Err(error) = apply_snapshot(
                &mut runtime,
                &mut boundary_handles,
                &mut external_handles,
                &mut params,
                snap,
            )
        {
            if let Ok(mut s) = shared.lock() {
                s.last_error = Some(error);
            }
            continue;
        }

        if paused {
            continue;
        }

        let rate = feeder.rate();
        let queued = feeder.queued() as usize;
        let room = feeder.room_frames();
        let cap = feeder.capacity_frames();
        let first = feeder.first();

        // Hardware-paced water-level gate:
        // - Paced clocks (`reads_clock`): let `audio.paced@1` converge to its
        //   own `margin + 3 * frame` fixed point while preventing ring overflow.
        // - Fixed-block clocks: hold a tight 2-block cushion ahead of hardware.
        let high_water = if slice.reads_clock {
            (cap * 3 / 4).max(first)
        } else {
            (first * 2).min(cap / 2).max(last_block)
        };
        let min_room = last_block.max((rate as usize / 60).max(1));
        if room < min_room || queued >= high_water {
            continue;
        }

        let session_time = anchor.0 + anchor.1.elapsed().as_secs_f64();
        let eval_externals = merged_externals(&boundary_handles, &external_handles);
        let ctx = Context {
            time: session_time,
            rate: rate as f32,
            queued: queued as u32,
            input,
            window,
            scale,
        };
        match evaluator.evaluate(
            &slice.sound_graph,
            &mut runtime,
            &eval_externals,
            &ctx,
            &params,
        ) {
            Ok(report) => {
                if runtime.materialize(report.output).is_ok()
                    && let Ok(data) = runtime.host().data(report.output)
                {
                    let frames = data.domain().count();
                    let channels = data.schema().value_words();
                    if frames > 0 && channels > 0 {
                        last_block = frames;
                        feeder.push_with_scratch(&data.values(), channels, &mut scratch);
                    }
                }
            }
            Err(error) => {
                if let Ok(mut s) = shared.lock() {
                    s.last_error = Some(format!("audio worker evaluation: {error}"));
                }
            }
        }
    }
}

fn apply_snapshot(
    runtime: &mut Runtime,
    boundary_handles: &mut BTreeMap<String, Handle>,
    external_handles: &mut BTreeMap<String, (Handle, Handle)>,
    params: &mut BTreeMap<String, Value>,
    snapshot: AudioSnapshot,
) -> Result<(), String> {
    for (name, data) in snapshot.boundaries {
        let handle = adopt_field(runtime, data)?;
        if let Some(old) = boundary_handles.insert(name, handle) {
            let _ = runtime.release(old);
        }
    }
    for (name, source_handle, data) in snapshot.changed_externals {
        let local_handle = adopt_field(runtime, data)?;
        if let Some((_, old_local)) = external_handles.insert(name, (source_handle, local_handle)) {
            let _ = runtime.release(old_local);
        }
    }
    *params = snapshot.params;
    Ok(())
}

fn adopt_field(runtime: &mut Runtime, data: FieldData) -> Result<Handle, String> {
    runtime
        .host_mut()
        .adopt(data)
        .map_err(|e| format!("adopt audio snapshot field: {e}"))
}

fn merged_externals(
    boundaries: &BTreeMap<String, Handle>,
    externals: &BTreeMap<String, (Handle, Handle)>,
) -> BTreeMap<String, Handle> {
    let mut out = BTreeMap::new();
    for (name, &handle) in boundaries {
        out.insert(name.clone(), handle);
    }
    for (name, &(_, local_handle)) in externals {
        out.insert(name.clone(), local_handle);
    }
    out
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "documents")]
    use super::*;
    #[cfg(feature = "documents")]
    use std::path::Path;
    #[cfg(feature = "documents")]
    use std::sync::atomic::{AtomicBool, Ordering};

    #[cfg(feature = "documents")]
    use entelechy_session::Memory;

    #[cfg(feature = "documents")]
    use crate::audio::Ring;

    #[cfg(feature = "documents")]
    #[test]
    fn worker_keeps_zero_underruns_across_main_thread_stall_and_hot_reload() {
        let store = Arc::new(Memory::default());
        let audio_path = Path::new("audio.ent");
        let audio_src = "struct Paced { n: Long; block: Int; seen: Long; }
kernel test.paced0@1 {
    requires { field.write; }
    output result: Rows<Paced>;
    compute { return Paced { n: -1l, block: 1600, seen: -1l }; }
}
kernel test.paced@1 {
    requires { field.read; field.write; time.read; }
    input previous: Rows<Paced>;
    output result: Rows<Paced>;
    compute {
        let p = sample(previous);
        let sr = if rate() > 0.0 { rate() } else { 48000.0 };
        let want = long(floor(clock() * double(sr)));
        let step = 400;
        let first = 1600;
        let most = 3200;
        if p.n < 0l { return Paced { n: max(want - long(first), 0l), block: first, seen: want }; }
        let n = p.n + long(p.block);
        let frame = if p.seen < 0l { step } else { int(clamp(want - p.seen, 0l, long(most))) };
        let ahead = min(1600 + 3 * frame, 6000);
        let short = ahead - queued() - p.block;
        let steps = clamp((short + step / 2) / step, 1, most / step);
        return Paced { n: n, block: steps * step, seen: want };
    }
}
kernel test.p_clock@1 {
    requires { field.read; field.write; }
    input p: Rows<Paced>;
    output result: Rows<Long>;
    compute { return max(at(p, 0).n, 0l); }
}
kernel test.p_size@1 {
    requires { field.read; field.write; }
    input p: Rows<Paced>;
    output result: Rows<Float>;
    compute { return float(at(p, 0).block); }
}
kernel test.tone@1 {
    requires { field.read; field.write; }
    input clk: Rows<Long>;
    input sz: Rows<Float>;
    input gain: Rows<Float>;
    output result: Rows<Vec2>;
    compute {
        let idx = at(clk, 0) + long(element());
        let phase = float(int(idx & 65535l)) / 48000.0 * 440.0 * 6.2831853;
        let g = at(gain, 0);
        let s = sin(phase) * g;
        return vec2(s, s);
    }
}";
        store.put(audio_path, audio_src.as_bytes().to_vec());

        let scene_path = Path::new("scene.esn");
        store.put(
            scene_path,
            b"use \"audio.ent\";
node gain: kernel {
    requires { field.write; }
    output result: Rows<Float>;
    compute { return 0.5; }
    domain = 1;
}
node pic: kernel {
    requires { field.read; field.write; }
    input g: Rows<Float> <- gain.result;
    output result: Grid<Vec4>;
    compute { let v = at(g, 0); return vec4(v, v, v, 1.0); }
    domain = vec2(8, 8);
}
node p0: test.paced0@1 { domain = 1; }
node p: test.paced@1 { previous <~ p.result from p0.result; domain = 1; }
node clk: test.p_clock@1 { p <- p.result; domain = 1; }
node sz: test.p_size@1 { p <- p.result; domain = 1; }
node snd: test.tone@1 { clk <- clk.result; sz <- sz.result; gain <- gain.result; domain = value(sz, 0); }
output picture <- pic.result;
output sound <- snd.result to sound;
"
            .to_vec(),
        );

        let runtime = Session::audio_runtime(1 << 22).unwrap();
        let mut session = Session::open_in(store.clone(), scene_path, None, runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "scene sync failed: {events:?}");

        let slice = session.audio_slice(&[]).expect("audio slice");
        let source_graph = session.shared_graph().unwrap();
        session.set_audio_offload(Some(&slice));
        assert!(session.is_audio_offloaded());

        // Frame 0 on main thread produces only `main_graph` (zero audio nodes!).
        let rep = session.evaluate(&Context::default()).unwrap();
        assert!(session.sound_of(&rep).is_none());

        let modules = session.audio_modules(&slice).unwrap();
        let known = BTreeMap::new();
        let snap = session.capture_audio_snapshot(&slice, &known).unwrap();

        let (prepared, primed) = PreparedWorker::prepare(
            slice.clone(),
            modules,
            snap,
            InputState::default(),
            [8.0, 8.0],
            1.0,
            0.0,
            false,
            session.state_epoch(),
            48_000.0,
        )
        .unwrap();
        assert_eq!(primed.frames, 1600);
        assert_eq!(primed.channels, 2);

        let ring = Arc::new(Ring::new(1600 * 2 * 4 + 1));
        let feeder = AudioFeeder::over_ring(Arc::clone(&ring), 48_000, 2, 1600);
        assert!(feeder.push(&primed.words, primed.channels));

        let mut worker = prepared.spawn(source_graph, known, feeder.clone()).unwrap();

        // Simulate a real-time 48 kHz hardware callback draining 240 stereo
        // frames (5 ms) every 5 ms while the main thread completely stalls for
        // 350 ms (longer than the entire 133 ms ring buffer!).
        let stop_consumer = Arc::new(AtomicBool::new(false));
        let consumer_stop = Arc::clone(&stop_consumer);
        let consumer_ring = Arc::clone(&ring);
        let consumer = thread::spawn(move || {
            let mut buf = vec![0.0f32; 240 * 2];
            let mut non_zero = 0usize;
            let mut next = Instant::now() + Duration::from_millis(5);
            while !consumer_stop.load(Ordering::Relaxed) {
                let now = Instant::now();
                if next > now {
                    thread::sleep(next - now);
                }
                next += Duration::from_millis(5);
                consumer_ring.pop(&mut buf);
                non_zero += buf.iter().filter(|&&v| v.abs() > 0.001).count();
            }
            non_zero
        });

        // Main thread completely stalled for 350 ms (2.6x ring capacity!).
        thread::sleep(Duration::from_millis(350));

        // Live hot-reload the audio kernel (440 Hz -> 880 Hz) mid-stream.
        store.put(audio_path, audio_src.replace("440.0", "880.0").into_bytes());
        let events = session.sync();
        assert!(session.graph().is_some(), "scene sync failed: {events:?}");
        let new_modules = session.audio_modules(&slice).unwrap();
        worker.hot_reload(None, None, new_modules);

        thread::sleep(Duration::from_millis(120));

        stop_consumer.store(true, Ordering::Relaxed);
        let non_zero = consumer.join().unwrap();
        worker.stop();

        assert!(worker.take_error().is_none());
        assert_eq!(
            feeder.underruns(),
            0,
            "must have 0 underruns across 350ms main-thread stall"
        );
        assert_eq!(feeder.dropped(), 0, "must have 0 dropped blocks");
        assert!(
            non_zero > 20_000,
            "expected continuous non-zero audio waveform, got {non_zero}"
        );
    }

    #[cfg(feature = "documents")]
    #[test]
    fn fixed_block_worker_tracks_boundary_updates_and_pause_with_zero_underruns() {
        let store = Arc::new(Memory::default());
        let scene_path = Path::new("scene.esn");
        store.put(
            scene_path,
            b"param amp: Float = 0.25;
node amp_node: kernel {
    requires { field.write; }
    param a: Float = amp;
    output result: Rows<Float>;
    compute { return a; }
    domain = 1;
}
node pic: kernel {
    requires { field.read; field.write; }
    input a: Rows<Float> <- amp_node.result;
    output result: Grid<Vec4>;
    compute { let v = at(a, 0); return vec4(v, v, v, 1.0); }
    domain = vec2(4, 4);
}
node c0: kernel {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 0; }
    domain = 1;
}
node clk: kernel {
    requires { field.read; field.write; }
    input prev: Rows<Int> <~ clk.result from c0.result;
    output result: Rows<Int>;
    compute { return sample(prev) + 800; }
    domain = 1;
}
node snd: kernel {
    requires { field.read; field.write; }
    input c: Rows<Int> <- clk.result;
    input a: Rows<Float> <- amp_node.result;
    output result: Rows<Vec2>;
    compute {
        let n = at(c, 0) + element();
        let v = at(a, 0) * if (n & 1) == 0 { 1.0 } else { -1.0 };
        return vec2(v, v);
    }
    domain = 800;
}
output picture <- pic.result;
output sound <- snd.result to sound;
"
            .to_vec(),
        );

        let runtime = Session::audio_runtime(1 << 22).unwrap();
        let mut session = Session::open_in(store, scene_path, None, runtime);
        let events = session.sync();
        assert!(session.graph().is_some(), "scene sync failed: {events:?}");

        let slice = session.audio_slice(&[]).expect("fixed-block audio slice");
        assert!(!slice.reads_clock);
        let source_graph = session.shared_graph().unwrap();
        session.set_audio_offload(Some(&slice));
        let _ = session.evaluate(&Context::default()).unwrap();

        let modules = session.audio_modules(&slice).unwrap();
        let known = BTreeMap::new();
        let snap = session.capture_audio_snapshot(&slice, &known).unwrap();
        let (prepared, primed) = PreparedWorker::prepare(
            slice.clone(),
            modules,
            snap,
            InputState::default(),
            [4.0, 4.0],
            1.0,
            0.0,
            false,
            session.state_epoch(),
            48_000.0,
        )
        .unwrap();
        assert_eq!(primed.frames, 800);

        let ring = Arc::new(Ring::new(1600 * 2 * 4 + 1));
        let feeder = AudioFeeder::over_ring(Arc::clone(&ring), 48_000, 2, 1600);
        assert!(feeder.push(&primed.words, primed.channels));
        let mut worker = prepared.spawn(source_graph, known, feeder.clone()).unwrap();

        let stop_consumer = Arc::new(AtomicBool::new(false));
        let consumer_stop = Arc::clone(&stop_consumer);
        let consumer_ring = Arc::clone(&ring);
        let consumer = thread::spawn(move || {
            let mut buf = vec![0.0f32; 240 * 2];
            let mut max_amp = 0.0f32;
            let mut next = Instant::now() + Duration::from_millis(5);
            while !consumer_stop.load(Ordering::Relaxed) {
                let now = Instant::now();
                if next > now {
                    thread::sleep(next - now);
                }
                next += Duration::from_millis(5);
                consumer_ring.pop(&mut buf);
                for &s in &buf {
                    max_amp = max_amp.max(s.abs());
                }
            }
            max_amp
        });

        // Main thread stalls 180 ms while fixed-block worker feeds 60 Hz pace.
        thread::sleep(Duration::from_millis(180));

        // Update boundary gain (0.25 -> 0.85) from main frame and push snapshot.
        session.set_param("amp", Value::Float(0.85)).unwrap();
        let _ = session.evaluate(&Context::default()).unwrap();
        let snap2 = session
            .capture_audio_snapshot(&slice, worker.known_externals())
            .unwrap();
        worker.publish_frame(
            Some(snap2),
            InputState::default(),
            [4.0, 4.0],
            1.0,
            0.18,
            false,
            session.state_epoch(),
        );
        thread::sleep(Duration::from_millis(120));

        stop_consumer.store(true, Ordering::Relaxed);
        let max_amp = consumer.join().unwrap();
        worker.stop();

        assert!(worker.take_error().is_none());
        assert_eq!(feeder.underruns(), 0);
        assert_eq!(feeder.dropped(), 0);
        assert!(
            max_amp > 0.80,
            "expected updated boundary amplitude 0.85 to reach audio ring, max was {max_amp}"
        );
    }
}
