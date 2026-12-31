//! Smoothed frame timing telemetry for live sessions and mounted Shells.

use std::time::Duration;

/// Smoothed frame times (exponential moving average, weight 0.1 per sample).
#[derive(Debug, Default)]
pub struct Stats {
    last_start: Option<f64>,
    /// Smoothed milliseconds: frame interval; CPU work on a frame (device waits
    /// excluded); CPU wait for the device; GPU hardware busy time when clocked
    /// (`None` when unclocked); swapchain presenting (including VSync).
    interval: f64,
    cpu: f64,
    wait: f64,
    gpu: Option<f64>,
    present: f64,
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

    /// Records how long a frame's thread waited for the device in total.
    pub fn waited(&mut self, total: Duration) {
        smooth(&mut self.wait, total);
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
}
