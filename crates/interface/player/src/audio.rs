//! The sound card as a device adapter: each evaluation's block of rows
//! of one or two floats goes into a ring the real-time callback drains.
//! The callback never waits on the Graph, the GPU, or an allocation; on
//! an empty ring it plays silence and counts an underrun. Sample rate
//! and block size are reported; signal models are Kernels.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// A lock-free single-producer, single-consumer (device callback) ring of
/// interleaved samples: float bits in atomic slots, indices published with
/// release/acquire ordering.
pub struct Ring {
    samples: Box<[AtomicU32]>,
    /// Next sample to read; advanced by the consumer.
    head: AtomicUsize,
    /// Next sample to write; advanced by the producer.
    tail: AtomicUsize,
    underruns: AtomicUsize,
}

impl Ring {
    /// A ring holding `capacity` samples.
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: (0..capacity.max(2))
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            underruns: AtomicUsize::new(0),
        }
    }

    /// Samples waiting to be played.
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        (tail + self.samples.len() - head) % self.samples.len()
    }

    /// Whether nothing is waiting.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Samples that can still be written.
    pub fn room(&self) -> usize {
        self.samples.len() - 1 - self.len()
    }

    /// Total writable sample capacity of the ring.
    pub fn capacity(&self) -> usize {
        self.samples.len() - 1
    }

    /// Writes as many of `block` as fit and returns how many; check
    /// [`Ring::room`] first for all-or-nothing.
    pub fn push(&self, block: &[f32]) -> usize {
        let capacity = self.samples.len();
        let count = block.len().min(self.room());
        let tail = self.tail.load(Ordering::Relaxed);
        for (offset, sample) in block[..count].iter().enumerate() {
            self.samples[(tail + offset) % capacity].store(sample.to_bits(), Ordering::Relaxed);
        }
        self.tail
            .store((tail + count) % capacity, Ordering::Release);
        count
    }

    /// Fills `out` from the ring, silence where it runs dry; returns the
    /// number of real samples.
    pub fn pop(&self, out: &mut [f32]) -> usize {
        let capacity = self.samples.len();
        let count = out.len().min(self.len());
        let head = self.head.load(Ordering::Relaxed);
        for (offset, slot) in out[..count].iter_mut().enumerate() {
            *slot =
                f32::from_bits(self.samples[(head + offset) % capacity].load(Ordering::Relaxed));
        }
        for slot in &mut out[count..] {
            *slot = 0.0;
        }
        self.head
            .store((head + count) % capacity, Ordering::Release);
        if count < out.len() {
            self.underruns.fetch_add(1, Ordering::Relaxed);
        }
        count
    }

    /// Callbacks that found the ring short.
    pub fn underruns(&self) -> usize {
        self.underruns.load(Ordering::Relaxed)
    }
}

/// How many blocks the ring holds ahead of the device.
const BLOCKS_AHEAD: usize = 4;

/// The block a ring is sized by: the first, and at least two frames' worth
/// at 60 Hz, so a first block that came short (the time since a frame
/// that was quick) leaves room for the frames after it.
fn sized(first: usize, rate: u32) -> usize {
    first.max(rate as usize / 30).max(64)
}

/// Thread-safe handle to feed PCM blocks into an opened [`Audio`] device's
/// lock-free [`Ring`] while the `cpal::Stream` stays pinned to its owning
/// thread.
#[derive(Clone)]
pub struct AudioFeeder {
    ring: Arc<Ring>,
    rate: u32,
    channels: usize,
    first: usize,
    dropped: Arc<AtomicUsize>,
}

impl AudioFeeder {
    /// Wraps an existing [`Ring`] with explicit device geometry (for headless
    /// real-time worker tests without requiring hardware audio output).
    pub fn over_ring(ring: Arc<Ring>, rate: u32, channels: usize, first: usize) -> Self {
        Self {
            ring,
            rate,
            channels: channels.max(1),
            first: first.max(1),
            dropped: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// The device's sample rate in Hz.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// The device's output channel count (1 mono, 2 stereo).
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Samples per channel of the initial block that sized the ring.
    pub fn first(&self) -> usize {
        self.first
    }

    /// Total writable frames (samples per channel) the ring can hold.
    pub fn capacity_frames(&self) -> usize {
        self.ring.capacity() / self.channels.max(1)
    }

    /// Samples per channel currently waiting in the ring to be played.
    pub fn queued(&self) -> u32 {
        (self.ring.len() / self.channels.max(1)) as u32
    }

    /// Free frames (samples per channel) that can be pushed without dropping.
    pub fn room_frames(&self) -> usize {
        self.ring.room() / self.channels.max(1)
    }

    /// Whether the ring has room for at least one 60 Hz frame of sound.
    pub fn has_room(&self) -> bool {
        self.ring.room() >= (self.rate as usize / 60).max(1) * self.channels
    }

    /// Callbacks that found the ring short.
    pub fn underruns(&self) -> usize {
        self.ring.underruns()
    }

    /// Blocks dropped because the ring lacked room.
    pub fn dropped(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Queues one block of frames of `words_per_frame` floats (1 mono,
    /// 2 stereo) using a caller-owned scratch buffer to avoid per-block heap
    /// allocations. A block that does not fit is dropped whole.
    pub fn push_with_scratch(
        &self,
        words: &[u32],
        words_per_frame: usize,
        scratch: &mut Vec<f32>,
    ) -> bool {
        if words_per_frame == 0 {
            return false;
        }
        let frames = words.len() / words_per_frame;
        if frames == 0 {
            return false;
        }
        scratch.clear();
        scratch.reserve(frames * self.channels);
        for frame in words.chunks_exact(words_per_frame) {
            for channel in 0..self.channels {
                let word = frame[channel.min(words_per_frame - 1)];
                scratch.push(f32::from_bits(word).clamp(-1.0, 1.0));
            }
        }
        if self.ring.room() < scratch.len() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.ring.push(scratch);
        true
    }

    /// Queues one block of frames of `words_per_frame` floats (1 mono,
    /// 2 stereo), spreading mono to every channel. A block that does not
    /// fit is dropped whole.
    pub fn push(&self, words: &[u32], words_per_frame: usize) -> bool {
        let mut scratch = Vec::new();
        self.push_with_scratch(words, words_per_frame, &mut scratch)
    }
}

/// An open output device fed from a lock-free ring.
pub struct Audio {
    stream: cpal::Stream,
    feeder: AudioFeeder,
    started: bool,
    paused: bool,
}

impl Audio {
    /// Opens the default output device, preferring 48 kHz stereo floats.
    /// `block`, the frames one evaluation produces, sizes the ring. Playback
    /// starts once the first real audio block is pushed so startup compilation
    /// or pipeline warmup never drains the ring into cold-start underruns.
    pub fn open(block: usize) -> Result<Self, String> {
        Self::open_inner(block, None)
    }

    /// Opens the default output device, primes its ring with `initial_words`
    /// (`words_per_frame` floats per frame), and starts hardware playback
    /// immediately with real samples already queued.
    pub fn open_primed(
        block: usize,
        initial_words: &[u32],
        words_per_frame: usize,
    ) -> Result<Self, String> {
        Self::open_inner(block, Some((initial_words, words_per_frame)))
    }

    fn open_inner(block: usize, prime: Option<(&[u32], usize)>) -> Result<Self, String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "no output device".to_string())?;
        let default = device
            .default_output_config()
            .map_err(|e| format!("no output config: {e}"))?;
        let mut rate = default.sample_rate();
        let mut channels = default.channels().max(1);
        if let Ok(configs) = device.supported_output_configs() {
            for range in configs {
                if range.sample_format() == cpal::SampleFormat::F32
                    && range.channels() >= 2
                    && (range.min_sample_rate()..=range.max_sample_rate()).contains(&48_000)
                {
                    rate = 48_000;
                    channels = range.channels();
                    break;
                }
            }
        }
        let channels = channels.min(2) as usize;
        let config = cpal::StreamConfig {
            channels: channels as u16,
            sample_rate: rate,
            buffer_size: cpal::BufferSize::Default,
        };
        let first = sized(block, rate);
        // Reserve one extra slot so the circular buffer holds `BLOCKS_AHEAD`
        // full blocks without off-by-one truncation.
        let ring = Arc::new(Ring::new(first * channels * BLOCKS_AHEAD + 1));
        let consumer = Arc::clone(&ring);
        let stream = device
            .build_output_stream(
                config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    consumer.pop(out);
                },
                |error| eprintln!("audio stream error: {error}"),
                None,
            )
            .map_err(|e| format!("cannot open the output stream: {e}"))?;
        let feeder = AudioFeeder {
            ring,
            rate,
            channels,
            first,
            dropped: Arc::new(AtomicUsize::new(0)),
        };
        let mut audio = Self {
            stream,
            feeder,
            started: false,
            paused: false,
        };
        if let Some((words, words_per_frame)) = prime {
            audio.push(words, words_per_frame);
        }
        Ok(audio)
    }

    /// A cloneable, thread-safe feeder handle for an off-thread real-time
    /// audio worker.
    pub fn feeder(&self) -> AudioFeeder {
        self.feeder.clone()
    }

    /// The device's sample rate.
    pub fn rate(&self) -> u32 {
        self.feeder.rate()
    }

    /// The samples per channel the device holds and has not yet played.
    pub fn queued(&self) -> u32 {
        self.feeder.queued()
    }

    /// Whether the ring has room for a frame's worth of sound at 60 Hz, so
    /// a frame may make another block. A frame's worth, not room for a
    /// block the size of the last: a sound whose blocks are as long as the
    /// time since the frame before (`synth.paced`) would otherwise keep,
    /// after a stall, the long blocks and slow frames it left. Frames that
    /// each make one block of a fixed size are held to the device's pace.
    pub fn has_room(&self) -> bool {
        self.feeder.has_room()
    }

    /// Pauses or resumes hardware playback so holding the scene's clock still
    /// does not drain the ring into false underruns.
    pub fn set_paused(&mut self, paused: bool) {
        if self.paused == paused {
            return;
        }
        self.paused = paused;
        if !self.started {
            return;
        }
        if paused {
            let _ = self.stream.pause();
        } else {
            let _ = self.stream.play();
        }
    }

    /// Queues one block of frames of `words_per_frame` floats (1 mono,
    /// 2 stereo), spreading mono to every channel. Starts playback once the
    /// first real block lands in the ring. A block that does not fit is
    /// dropped whole.
    pub fn push(&mut self, words: &[u32], words_per_frame: usize) -> bool {
        let pushed = self.feeder.push(words, words_per_frame);
        if pushed && !self.started {
            self.started = true;
            if !self.paused {
                let _ = self.stream.play();
            }
        }
        pushed
    }

    /// A short description for the title.
    pub fn describe(&self) -> String {
        format!(
            "audio {} Hz {} ch, block {}, {} underruns, {} dropped",
            self.feeder.rate(),
            self.feeder.channels(),
            self.feeder.first(),
            self.feeder.underruns(),
            self.feeder.dropped(),
        )
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        eprintln!("audio closed: {}", self.describe());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_plays_what_was_pushed_and_silence_when_dry() {
        let ring = Ring::new(8);
        assert_eq!(ring.room(), 7);
        assert_eq!(ring.push(&[1.0, 2.0, 3.0]), 3);
        assert_eq!(ring.len(), 3);
        let mut out = [9.0; 5];
        assert_eq!(ring.pop(&mut out), 3);
        assert_eq!(out, [1.0, 2.0, 3.0, 0.0, 0.0]);
        assert_eq!(ring.underruns(), 1);
    }

    #[test]
    fn feeder_reuses_scratch_and_spreads_mono_to_stereo() {
        let ring = Arc::new(Ring::new(17));
        let feeder = AudioFeeder::over_ring(Arc::clone(&ring), 48_000, 2, 4);
        let words = [0.25f32.to_bits(), (-0.5f32).to_bits()];
        let mut scratch = Vec::new();
        assert!(feeder.push_with_scratch(&words, 1, &mut scratch));
        assert_eq!(feeder.queued(), 2);
        let mut out = [0.0f32; 4];
        assert_eq!(ring.pop(&mut out), 4);
        assert_eq!(out, [0.25, 0.25, -0.5, -0.5]);
        assert_eq!(feeder.underruns(), 0);
        assert_eq!(feeder.dropped(), 0);
    }
}
