//! Smoothed frame timing and device-hotspot telemetry for F10 and `DEBUG`.

use std::time::Duration;

/// Smoothed frame times.
#[derive(Debug)]
pub struct Stats {
    last_start: Option<f64>,
    /// Smoothed milliseconds: frame interval; the processor's work on a
    /// frame, its waits left out; its waits for the device; the device's
    /// busy time on one by its own clock (`None` without one); presenting
    /// (including vsync).
    interval: f64,
    cpu: f64,
    wait: f64,
    gpu: Option<f64>,
    present: f64,
    /// Each node's device milliseconds, and those between nodes, as
    /// shown: averaged over the last [`SHOWN_EVERY`] clocked frames told
    /// ([`Stats::told`]) and held until the next as many.
    nodes: Vec<(String, f64)>,
    between: f64,
    /// What the clocked frames told since the last shown add up to, and
    /// how many they are.
    summed: Vec<(String, f64)>,
    summed_between: f64,
    summed_frames: u32,
    /// Each node's waits for the device a frame, as shown: averaged over
    /// the last [`SHOWN_EVERY`] frames ([`Stats::waited`]), and the waits
    /// at the frame's end besides; then what those frames add up to.
    waits: Vec<(String, f64)>,
    wait_after: f64,
    summed_waits: Vec<(String, f64)>,
    summed_wait_after: f64,
    summed_wait_frames: u32,
    /// The latest clocked frame told.
    told: Option<u64>,
    /// The latest frame's start, and the lines shown since `held_at`:
    /// numbers that change every frame cannot be read, so the lines are
    /// made again [`HELD_FOR`] seconds apart.
    now: f64,
    held: Vec<String>,
    held_at: f64,
    /// The most columns a shown line has taken: the panel is never
    /// narrower, so it does not twitch as a line comes and goes.
    widest: usize,
}

/// Seconds the shown lines are held before they are made again.
pub const HELD_FOR: f64 = 0.25;

/// Groups laid left to right, ` | ` between them, a line taking as many
/// as fit in `columns`; a group is never broken.
pub fn flow(groups: &[String], columns: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for group in groups.iter().filter(|g| !g.is_empty()) {
        match lines.last_mut() {
            Some(line) if line.chars().count() + 3 + group.chars().count() <= columns => {
                line.push_str(" | ");
                line.push_str(group);
            }
            _ => lines.push(group.clone()),
        }
    }
    lines
}

/// The clocked frames each shown line of nodes averages, about half a
/// second: a line that changes every frame cannot be read.
pub(super) const SHOWN_EVERY: u32 = 30;

impl Default for Stats {
    fn default() -> Self {
        Self {
            last_start: None,
            interval: 0.0,
            cpu: 0.0,
            wait: 0.0,
            gpu: None,
            present: 0.0,
            nodes: Vec::new(),
            between: 0.0,
            summed: Vec::new(),
            summed_between: 0.0,
            summed_frames: 0,
            waits: Vec::new(),
            wait_after: 0.0,
            summed_waits: Vec::new(),
            summed_wait_after: 0.0,
            summed_wait_frames: 0,
            told: None,
            now: 0.0,
            held: Vec::new(),
            held_at: f64::NEG_INFINITY,
            widest: 0,
        }
    }
}

/// An exponential moving average, weight 0.1 per sample.
fn smooth(average: &mut f64, sample: Duration) {
    let millis = sample.as_secs_f64() * 1000.0;
    *average = if *average == 0.0 {
        millis
    } else {
        *average * 0.9 + millis * 0.1
    };
}

/// Per-frame execution, resolution, budget, and offload telemetry captured
/// alongside [`Stats`] when F10 / Inspector `DEBUG` telemetry is active.
#[derive(Clone, Debug, Default)]
pub struct FrameTelemetry {
    /// Scene simulation clock in seconds (`context.time`, pauses on `F8`, steps on `F7`/`F9`).
    pub scene_time_s: f64,
    /// Monotonic evaluated frame / tick counter (`session.eval_frames`).
    pub frame_count: u64,
    /// Scene viewport dimensions `(width, height)` passed to `window()` in physical pixels.
    pub window_size: (u32, u32),
    /// Window DPI scale factor (`1`, `2`, ...).
    pub window_scale: u32,
    /// Rendered output (or previewed node) image dimensions `(width, height)`.
    pub output_size: (u32, u32),
    /// Nodes actually evaluated this frame.
    pub ran_nodes: usize,
    /// Nodes reused from cache this frame.
    pub reused_nodes: usize,
    /// Nodes absorbed by kernel fusion this frame.
    pub fused_nodes: usize,
    /// Pending asynchronous GPU/compute nodes.
    pub async_pending: usize,
    /// Fields evicted to stay inside Host memory budget this frame.
    pub let_go: usize,
    /// Number of nodes routed off the primary backend (e.g. GPU -> CPU).
    pub routed_count: usize,
    /// Name of the offloaded backend when `routed_count > 0`.
    pub routed_backend: String,
    /// Total upload + download transfer bytes for routed nodes this frame.
    pub routed_bytes: u64,
    /// Host pool bytes currently in use (`used_words * 4`).
    pub mem_used_bytes: u64,
    /// Configured Host pool budget in bytes (`budget_words * 4`).
    pub mem_budget_bytes: u64,
    /// Total GPU-to-CPU picture readbacks (`0` on zero-copy device presentation).
    pub downloads: u64,
    /// Short presentation path description (`presented on the device`, `downloaded and blitted`, ...).
    pub present_path: String,
    /// Opened hardware audio device description, when sound output is active.
    pub sound_desc: Option<String>,
}

/// Structured snapshot of [`Stats`] for the native Studio Inspector `DEBUG` tab.
#[derive(Clone, Debug, Default)]
pub struct StatsSnapshot {
    /// Smoothed frame-to-frame interval in milliseconds.
    pub interval_ms: f64,
    /// Instantaneous FPS derived from `interval_ms`.
    pub fps: f64,
    /// Smoothed CPU evaluation time (excluding device waits) in milliseconds.
    pub cpu_ms: f64,
    /// Smoothed CPU-side wait for the device in milliseconds.
    pub wait_ms: f64,
    /// Smoothed GPU busy time from hardware timestamps, when clocked.
    pub gpu_ms: Option<f64>,
    /// Smoothed presentation + vsync time in milliseconds.
    pub present_ms: f64,
    /// Average time spent on the device between nodes in milliseconds.
    pub between_ms: f64,
    /// Busiest GPU nodes sorted descending by average milliseconds.
    pub busiest_nodes: Vec<(String, f64)>,
    /// Nodes that waited longest for the device, sorted descending.
    pub wait_nodes: Vec<(String, f64)>,
    /// Wait time at the end of the frame not attributable to a single node.
    pub wait_after_ms: f64,
    /// Per-frame clock/tick, resolution, scheduler, offload, budget, and audio telemetry.
    pub frame: FrameTelemetry,
}

impl Stats {
    /// Returns a structured telemetry snapshot for visual debugging panels.
    pub fn snapshot(&self) -> StatsSnapshot {
        let mut busiest_nodes = self.nodes.clone();
        busiest_nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut wait_nodes = self.waits.clone();
        wait_nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let fps = if self.interval > 0.01 {
            1000.0 / self.interval
        } else {
            0.0
        };
        StatsSnapshot {
            interval_ms: self.interval,
            fps,
            cpu_ms: self.cpu,
            wait_ms: self.wait,
            gpu_ms: self.gpu,
            present_ms: self.present,
            between_ms: self.between,
            busiest_nodes,
            wait_nodes,
            wait_after_ms: self.wait_after,
            frame: FrameTelemetry::default(),
        }
    }

    /// Marks a frame's start; the time since the last one is its interval.
    pub fn begin(&mut self, now: f64) {
        self.now = now;
        if let Some(last) = self.last_start.replace(now) {
            smooth(
                &mut self.interval,
                Duration::from_secs_f64((now - last).max(0.0)),
            );
        }
    }

    /// Records a frame's processor time and the device's busy time on the
    /// latest frame it has done.
    pub fn record(&mut self, cpu: Duration, gpu: Option<Duration>) {
        smooth(&mut self.cpu, cpu);
        match gpu {
            Some(gpu) => smooth(self.gpu.get_or_insert(0.0), gpu),
            None => self.gpu = None,
        }
    }

    /// Records how long a frame's thread waited for the device in all, and
    /// which nodes waited ([`entelechy_graph::Report::waits`]); what no
    /// node waited is the frame's end. Shown as [`Stats::told`] shows.
    pub fn waited(&mut self, total: Duration, by: &[(entelechy_graph::NodeId, Duration)]) {
        smooth(&mut self.wait, total);
        let mut nodes = 0.0;
        for (node, spent) in by {
            let name = node.to_string();
            let millis = spent.as_secs_f64() * 1000.0;
            nodes += millis;
            match self.summed_waits.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sum)) => *sum += millis,
                None => self.summed_waits.push((name, millis)),
            }
        }
        self.summed_wait_after += (total.as_secs_f64() * 1000.0 - nodes).max(0.0);
        self.summed_wait_frames += 1;
        if self.summed_wait_frames >= SHOWN_EVERY {
            let frames = f64::from(self.summed_wait_frames);
            self.waits = std::mem::take(&mut self.summed_waits)
                .into_iter()
                .map(|(name, sum)| (name, sum / frames))
                .filter(|(_, average)| *average >= 0.005)
                .collect();
            self.wait_after = self.summed_wait_after / frames;
            self.summed_wait_after = 0.0;
            self.summed_wait_frames = 0;
        }
    }

    /// The nodes that kept the frame's thread waiting longest for the
    /// device, `most` of them, then the waits at the frame's end; the
    /// first headed `waited for the device:`. None while nothing waits.
    pub fn waiting(&self, most: usize) -> Vec<String> {
        if self.waits.is_empty() && self.wait_after < 0.005 {
            return Vec::new();
        }
        let mut nodes = self.waits.clone();
        nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        nodes.truncate(most);
        let mut said: Vec<String> = nodes
            .iter()
            .map(|(name, ms)| format!("{name} {ms:>6.2}"))
            .collect();
        said.push(format!("frame's end {:>6.2}", self.wait_after));
        said[0] = format!("waited for the device: {}", said[0]);
        said
    }

    /// Records a clocked frame's device time node by node, once a frame:
    /// a node not in it is taken as idle. The first frame is shown at
    /// once, then each [`SHOWN_EVERY`] frames' average.
    pub fn told(&mut self, times: &entelechy_session::DeviceTimes) {
        if self.told == Some(times.frame) {
            return;
        }
        let first = self.told.is_none();
        self.told = Some(times.frame);
        for (node, busy) in &times.nodes {
            let name = node.to_string();
            let millis = busy.as_secs_f64() * 1000.0;
            match self.summed.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sum)) => *sum += millis,
                None => self.summed.push((name, millis)),
            }
        }
        self.summed_between += times.between.as_secs_f64() * 1000.0;
        self.summed_frames += 1;
        if first || self.summed_frames >= SHOWN_EVERY {
            let frames = f64::from(self.summed_frames);
            self.nodes = std::mem::take(&mut self.summed)
                .into_iter()
                .map(|(name, sum)| (name, sum / frames))
                .filter(|(_, average)| *average >= 0.005)
                .collect();
            self.between = self.summed_between / frames;
            self.summed_between = 0.0;
            self.summed_frames = 0;
        }
    }

    /// The nodes that kept the device busiest, `most` of them, each
    /// `name ms` with its milliseconds in a fixed width, then what ran
    /// between nodes; the first headed `gpu by node:`.
    pub fn busiest(&self, most: usize) -> Vec<String> {
        if self.told.is_none() {
            return Vec::new();
        }
        let mut nodes = self.nodes.clone();
        nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        nodes.truncate(most);
        let mut said: Vec<String> = nodes
            .iter()
            .map(|(name, ms)| format!("{name} {ms:>6.2}"))
            .collect();
        match said.first_mut() {
            Some(first) => *first = format!("gpu by node: {first}"),
            None => said.push("gpu by node:".into()),
        }
        said.push(format!("between nodes {:>6.2}", self.between));
        said
    }

    /// `make`'s lines, made again only [`HELD_FOR`] seconds after the
    /// last were.
    pub fn held(&mut self, make: impl FnOnce(&Self) -> Vec<String>) -> Vec<String> {
        if self.held.is_empty() || self.now - self.held_at >= HELD_FOR || self.now < self.held_at {
            self.held = make(self);
            self.held_at = self.now;
            let longest = self
                .held
                .iter()
                .map(|l| l.chars().count())
                .max()
                .unwrap_or(0);
            self.widest = self.widest.max(longest);
        }
        self.held.clone()
    }

    /// The most columns a shown line has taken.
    pub fn widest(&self) -> usize {
        self.widest
    }

    /// Records this frame's presenting time.
    pub fn presented(&mut self, present: Duration) {
        smooth(&mut self.present, present);
    }

    /// The smoothed times, each number in a fixed width.
    pub fn times(&self) -> String {
        let fps = if self.interval > 0.0 {
            1000.0 / self.interval
        } else {
            0.0
        };
        let gpu = match self.gpu {
            Some(gpu) => format!("gpu {gpu:>6.2} ms | "),
            None => String::new(),
        };
        // A backend with a device of its own may be waited for.
        let wait = if self.gpu.is_some() || self.wait > 0.0 {
            format!("wait {:>6.2} ms | ", self.wait)
        } else {
            String::new()
        };
        format!(
            "frame {:>6.1} ms ({fps:>3.0} fps) | cpu {:>6.2} ms | {wait}{gpu}present {:>6.2} ms",
            self.interval, self.cpu, self.present
        )
    }
}
