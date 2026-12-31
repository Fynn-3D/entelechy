//! Smoothed frame timing and device-hotspot telemetry for the F10 HUD.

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

impl Stats {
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

    /// Drops the previous frame-start anchor so resuming after a long pause
    /// does not fold the paused wall-clock gap into the smoothed FPS interval.
    pub fn reset_interval(&mut self) {
        self.last_start = None;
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

    /// Smoothed presentation frame rate in frames per second, or `0.0` before
    /// the second frame.
    pub fn fps(&self) -> f32 {
        if self.interval > 0.0 {
            (1000.0 / self.interval) as f32
        } else {
            0.0
        }
    }

    /// Smoothed evaluation time in milliseconds (GPU busy time when clocked,
    /// otherwise CPU frame work).
    pub fn frame_ms(&self) -> f32 {
        self.gpu.unwrap_or(self.cpu) as f32
    }

    /// Smoothed CPU evaluation work in milliseconds (device waits excluded).
    pub fn cpu_ms(&self) -> f32 {
        self.cpu as f32
    }

    /// Smoothed GPU hardware execution time in milliseconds when timestamp
    /// clocking is active, or `None` on unclocked/CPU backends.
    pub fn gpu_ms(&self) -> Option<f32> {
        self.gpu.map(|g| g as f32)
    }

    /// Smoothed CPU-waiting-on-device stall time in milliseconds.
    pub fn wait_ms(&self) -> f32 {
        self.wait as f32
    }

    /// Smoothed swapchain presentation time in milliseconds (including VSync).
    pub fn present_ms(&self) -> f32 {
        self.present as f32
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
