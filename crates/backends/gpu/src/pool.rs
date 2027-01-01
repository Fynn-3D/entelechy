//! Device memory kept between runs: bounded piles of buffers and textures,
//! and the image a run left resident.

use super::*;
use std::ops::Range;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);

/// A resident image: either a storage buffer (with an optional lazily-populated
/// 2D/3D hardware texture mirror) or a hardware block-compressed 2D/2D-array
/// texture (`compressed`, with zero uncompressed storage buffer until a buffer
/// consumer asks for one).
pub(crate) struct DeviceImage {
    /// Monotonic unique identity for this immutable resident Field, preventing
    /// stale cache hits when a recycled buffer from [`Spare`] backs a new Field.
    pub(crate) id: u64,
    /// Monotonic identity of the [`WgpuBackend`] / `wgpu::Device` that created
    /// this image, preventing foreign-device buffers from crossing devices.
    pub(crate) device_id: u64,
    /// Evaluation generation in which this resident Field was adopted, letting
    /// the GPU backend distinguish static `ONCE` textures from dynamic
    /// per-frame Grids without extra buffer-to-texture mirror copies.
    pub(crate) created_eval: u64,
    pub(crate) buffer: Option<wgpu::Buffer>,
    /// Set when a sole-consumer scatter moves `buffer` in place to its output
    /// Field, so dropping this image does not return the live buffer to [`Spare`].
    pub(crate) moved: AtomicBool,
    /// Where the buffer goes when its Field is released, for the next output
    /// of its size. `None` when the buffer is not the backend's to keep.
    pub(crate) spare: Option<Spare>,
    /// The words the buffer holds when it was uploaded from the Host,
    /// which it is kept marked with when its Field is released.
    pub(crate) holds: Option<Held>,
    /// Lazily populated hardware 2D/3D texture mirror (`TYPED-FIELD-ARCHITECTURE.md` §2).
    pub(crate) mirror: Mutex<Option<crate::texture::TextureMirror>>,
    /// Lazily populated conservative MIN/MAX alpha pyramid for immutable cutout
    /// masks, enabling opaque Early-Z Phase-1 occluders and transparent triangle
    /// culling in [`crate::raster`].
    pub(crate) alpha_minmax: Mutex<Option<crate::raster_hiz::AlphaMinMaxPyramid>>,
    /// Direct hardware block-compressed texture (`BC1`/`BC4`/`BC5`/`BC7`), when
    /// resident without an uncompressed storage buffer.
    pub(crate) compressed: Option<crate::texture::CompressedTexture>,
    /// Lazily unpacked `unorm8` buffer for a compressed texture when downloaded,
    /// presented, or read via a non-textured storage binding.
    pub(crate) unpacked: Mutex<Option<wgpu::Buffer>>,
}

impl DeviceImage {
    pub(crate) fn new(
        device_id: u64,
        buffer: wgpu::Buffer,
        spare: Option<Spare>,
        holds: Option<Held>,
    ) -> Self {
        let created_eval = spare.as_ref().map_or(0, Spare::current_eval);
        Self {
            id: NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed),
            device_id,
            created_eval,
            buffer: Some(buffer),
            moved: AtomicBool::new(false),
            spare,
            holds,
            mirror: Mutex::new(None),
            alpha_minmax: Mutex::new(None),
            compressed: None,
            unpacked: Mutex::new(None),
        }
    }

    pub(crate) fn compressed(
        device_id: u64,
        texture: crate::texture::CompressedTexture,
        spare: Option<Spare>,
    ) -> Self {
        let created_eval = spare.as_ref().map_or(0, Spare::current_eval);
        Self {
            id: NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed),
            device_id,
            created_eval,
            buffer: None,
            moved: AtomicBool::new(false),
            spare,
            holds: None,
            mirror: Mutex::new(None),
            alpha_minmax: Mutex::new(None),
            compressed: Some(texture),
            unpacked: Mutex::new(None),
        }
    }
}

/// A buffer on the pile, what it holds where that is known, and the
/// evaluation it was kept in ([`Spare::evaluation_begun`]).
pub(crate) type Kept = (wgpu::Buffer, Option<Held>, u64);

/// What an uploaded buffer holds: a Field's words, and, where that Field
/// was made from other words, those and the storage words it may differ
/// from them on.
#[derive(Clone)]
pub(crate) struct Held {
    pub(crate) words: Version,
    pub(crate) made: Vec<MadeFrom>,
}

/// Buffers released Fields left behind, by size, for the next outputs of
/// those sizes, oldest first; one uploaded from the Host is marked with
/// the words it still holds.
#[derive(Clone, Default)]
pub(crate) struct Spare {
    pub(crate) held: Arc<Mutex<Vec<Kept>>>,
    /// Dedicated pool of zero-initialized storage buffers reserved exclusively
    /// for self-zeroing `Combine::Last` winner tables (every winning gather
    /// thread resets its slot back to `0u`, avoiding full-target `clear_buffer`).
    zeroed: Arc<Mutex<Vec<(wgpu::Buffer, u64)>>>,
    /// The evaluations begun, by which what the pile keeps is aged.
    evaluations: Arc<std::sync::atomic::AtomicU64>,
    /// Buffers let go, let go of once the next run is given to the device
    /// ([`Spare::bury`]): a command of a run being made may still bind
    /// one. A page's are destroyed, not dropped: its device frees a buffer
    /// dropped only once the page's collector finds its object, which it
    /// may not look for in a long while ([`crate::wait::discard`]).
    gone: Arc<Mutex<Vec<wgpu::Buffer>>>,
}

/// How many buffers the pile holds, and how many bytes; beyond that they
/// return to the driver. Native holds a frame of ten million triangles drawn
/// at 4K; a page stays tighter to respect the browser GPU process working set
/// while comfortably fitting a full 3A world plus a self-hosted Shell overlay.
pub(crate) const SPARE_BUFFERS: usize = if crate::PAGE { 192 } else { 384 };

/// Evaluations a recycled buffer or texture mirror survives untouched before
/// aging out: matches [`BIND_GROUP_MAX_AGE`] and [`PACK_MAX_AGE`] (`7`) so
/// multiple sessions sharing one GPU device (World + self-hosted Shell, or
/// Multiverse Stage tiles) never ping-pong evict each other's working sets
/// between half-frames while stale resize/hot-swap allocations still release
/// promptly.
pub(crate) const SPARE_MAX_AGE: u64 = 7;

pub(crate) const SPARE_BYTES: u64 = if crate::PAGE {
    384 * 1024 * 1024
} else {
    1024 * 1024 * 1024
};

const SPARE_ZEROED_BYTES: u64 = if crate::PAGE {
    128 * 1024 * 1024
} else {
    SPARE_BYTES
};

/// The targets a rasterizer draws into, kept by shape between calls. Each
/// belongs to one call and comes back at its end.
#[derive(Clone, Default)]
pub(crate) struct SpareTextures {
    pub(crate) held: Arc<Mutex<Vec<wgpu::Texture>>>,
    /// Targets let go, let go of as [`Spare`]'s buffers are.
    gone: Arc<Mutex<Vec<wgpu::Texture>>>,
}

/// How many targets the pile holds, and how many bytes: three per shape
/// (places, depth, and optional mipmapped Hi-Z pyramid), for several shapes.
pub(crate) const SPARE_TEXTURES: usize = if crate::PAGE { 16 } else { 32 };

pub(crate) const SPARE_TEXTURE_BYTES: u64 = if crate::PAGE {
    128 * 1024 * 1024
} else {
    512 * 1024 * 1024
};

impl SpareTextures {
    /// A target of exactly this shape, from the pile or from the device.
    pub(crate) fn take(
        &self,
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.take_mipmapped(device, label, width, height, 1, format, usage)
    }

    /// A mipmapped target of exactly this shape, from the pile or from the device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn take_mipmapped(
        &self,
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        mip_level_count: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(index) = held.iter().position(|texture| {
            texture.width() == width
                && texture.height() == height
                && texture.mip_level_count() == mip_level_count
                && texture.format() == format
                && texture.usage() == usage
        }) {
            return held.swap_remove(index);
        }
        drop(held);
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    /// Keeps a target the call is done with, while the pile has room.
    pub(crate) fn keep(&self, texture: wgpu::Texture) {
        let bytes = |texture: &wgpu::Texture| -> u64 {
            let size = texture.format().target_pixel_byte_cost().unwrap_or(16) as u64;
            let base = u64::from(texture.width()) * u64::from(texture.height()) * size;
            if texture.mip_level_count() > 1 {
                base + base / 2
            } else {
                base
            }
        };
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let held_bytes: u64 = held.iter().map(bytes).sum();
        if held.len() < SPARE_TEXTURES && held_bytes + bytes(&texture) <= SPARE_TEXTURE_BYTES {
            held.push(texture);
        } else {
            lock_gone(&self.gone).push(texture);
        }
    }

    /// The bytes of the targets kept.
    pub(crate) fn bytes(&self) -> u64 {
        let held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        held.iter()
            .map(|texture| {
                let size = texture.format().target_pixel_byte_cost().unwrap_or(16) as u64;
                let base = u64::from(texture.width()) * u64::from(texture.height()) * size;
                if texture.mip_level_count() > 1 {
                    base + base / 2
                } else {
                    base
                }
            })
            .sum()
    }

    /// Lets go of the targets let go: called once a run is given to the
    /// device, which frees them when the work before has run
    /// ([`crate::wait::discard_texture`]).
    pub(crate) fn bury(&self) {
        for texture in lock_gone(&self.gone).drain(..) {
            crate::wait::discard_texture(texture);
        }
    }
}

fn lock_gone<T>(gone: &Mutex<Vec<T>>) -> std::sync::MutexGuard<'_, Vec<T>> {
    gone.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Spare {
    /// The current evaluation counter (bumped at each [`Spare::evaluation_begun`]).
    pub(crate) fn current_eval(&self) -> u64 {
        self.evaluations.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A buffer at least this size, from the pile or from the device: the
    /// smallest that fits, at most twice the size. Shaders read only up to the
    /// element count the uniform gives, so a larger buffer's tail is never
    /// touched, and Fields whose size varies between frames reuse buffers.
    pub(crate) fn take(
        &self,
        device: &wgpu::Device,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let max_storage = if usage.contains(wgpu::BufferUsages::STORAGE)
            && size <= device.limits().max_storage_buffer_binding_size
        {
            device.limits().max_storage_buffer_binding_size
        } else {
            u64::MAX
        };
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let fits = |buffer: &wgpu::Buffer| {
            buffer.usage() == usage
                && buffer.size() >= size
                && buffer.size() <= size.saturating_mul(2).max(256).min(max_storage)
        };
        // An unmarked buffer first, so marked ones wait for the Fields made
        // from theirs; of equals the last kept, so the few a frame needs at
        // once go round and the rest age out ([`Spare::evaluation_begun`]).
        if let Some(index) = held
            .iter()
            .enumerate()
            .filter(|(_, (buffer, _, _))| fits(buffer))
            .min_by_key(|(index, (buffer, holds, _))| {
                (holds.is_some(), buffer.size(), std::cmp::Reverse(*index))
            })
            .map(|(index, _)| index)
        {
            return held.remove(index).0;
        }
        drop(held);
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Keeps a buffer its Field released, marked with the Field whose
    /// words it holds where it was uploaded; the oldest beyond the pile's
    /// bounds go.
    /// What goes is let go ([`Spare::let_go`]).
    pub(crate) fn keep(&self, buffer: wgpu::Buffer, holds: Option<Held>) {
        if buffer.size() > SPARE_BYTES {
            self.let_go(buffer);
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let now = self.evaluations.load(std::sync::atomic::Ordering::Relaxed);
        held.push((buffer, holds, now));
        let mut bytes: u64 = held.iter().map(|(buffer, _, _)| buffer.size()).sum();
        while held.len() > SPARE_BUFFERS || bytes > SPARE_BYTES {
            let (gone, _, _) = held.remove(0);
            bytes -= gone.size();
            lock_gone(&self.gone).push(gone);
        }
    }

    /// Takes a zero-initialized `STORAGE` buffer of at least `size` bytes from
    /// the dedicated self-zeroing pool, or allocates a fresh zeroed one from
    /// `device`. Callers MUST return it to [`Spare::keep_zeroed`] only after
    /// restoring every touched word to zero.
    pub(crate) fn take_zeroed(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        let size = size.max(16).div_ceil(16) * 16;
        let mut zeroed = self.zeroed.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(index) = zeroed
            .iter()
            .enumerate()
            .filter(|(_, (buf, _))| {
                buf.size() >= size && buf.size() <= size.saturating_mul(2).max(256)
            })
            .min_by_key(|(index, (buf, _))| (buf.size(), std::cmp::Reverse(*index)))
            .map(|(index, _)| index)
        {
            return zeroed.remove(index).0;
        }
        drop(zeroed);
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter winner (zeroed)"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    /// Returns a self-zeroed winner buffer to the dedicated zeroed pool.
    pub(crate) fn keep_zeroed(&self, buffer: wgpu::Buffer) {
        if buffer.size() > SPARE_ZEROED_BYTES {
            self.let_go(buffer);
            return;
        }
        let mut zeroed = self.zeroed.lock().unwrap_or_else(|p| p.into_inner());
        let now = self.evaluations.load(std::sync::atomic::Ordering::Relaxed);
        zeroed.push((buffer, now));
        let mut bytes: u64 = zeroed.iter().map(|(buf, _)| buf.size()).sum();
        while zeroed.len() > SPARE_BUFFERS || bytes > SPARE_ZEROED_BYTES {
            let (gone, _) = zeroed.remove(0);
            bytes -= gone.size();
            lock_gone(&self.gone).push(gone);
        }
    }

    /// The bytes of the buffers kept.
    pub(crate) fn bytes(&self) -> u64 {
        let held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let zeroed = self.zeroed.lock().unwrap_or_else(|p| p.into_inner());
        held.iter().map(|(buffer, _, _)| buffer.size()).sum::<u64>()
            + zeroed.iter().map(|(buffer, _)| buffer.size()).sum::<u64>()
    }

    /// An evaluation begins: what was kept more than [`SPARE_MAX_AGE`]
    /// evaluations ago and went untaken through them is let go
    /// ([`Spare::let_go`]), preserving shared working sets across multi-session
    /// frames (e.g. World + Shell or Multiverse tiles) while aging out stale
    /// allocations promptly.
    pub(crate) fn evaluation_begun(&self) {
        let now = self
            .evaluations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let mut zeroed = self.zeroed.lock().unwrap_or_else(|p| p.into_inner());
        let mut gone = lock_gone(&self.gone);
        held.retain(|(buffer, _, kept)| {
            let fresh = kept + SPARE_MAX_AGE >= now;
            if !fresh {
                gone.push(buffer.clone());
            }
            fresh
        });
        zeroed.retain(|(buffer, kept)| {
            let fresh = kept + SPARE_MAX_AGE >= now;
            if !fresh {
                gone.push(buffer.clone());
            }
            fresh
        });
    }

    /// A buffer nothing reads after the run being made: let go once that
    /// run is given to the device ([`Spare::bury`]).
    pub(crate) fn let_go(&self, buffer: wgpu::Buffer) {
        lock_gone(&self.gone).push(buffer);
    }

    /// Lets go of the buffers let go: called once a run is given to the
    /// device, which frees them when the work before has run
    /// ([`crate::wait::discard`]).
    pub(crate) fn bury(&self) {
        for buffer in lock_gone(&self.gone).drain(..) {
            crate::wait::discard(buffer);
        }
    }

    /// A buffer of `size` bytes or more holding words a Field made as
    /// `made` says differs from on the returned storage words alone: one
    /// holding words it was made from, written on the words it differs
    /// from them on; else one uploaded from a Field made from words it was
    /// made from too, written on the words either differs on. Of those,
    /// the one written on fewest words.
    pub(crate) fn take_made(
        &self,
        made: &[MadeFrom],
        size: u64,
    ) -> Option<(wgpu::Buffer, Vec<Range<usize>>)> {
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        let spans_for = |holds: &Held| -> Option<Vec<Range<usize>>> {
            if let Some(mine) = made.iter().find(|mine| mine.words == holds.words) {
                return Some(mine.changed.clone());
            }
            made.iter().find_map(|mine| {
                let theirs = holds
                    .made
                    .iter()
                    .find(|theirs| theirs.words == mine.words)?;
                let mut spans: Vec<Range<usize>> = mine
                    .changed
                    .iter()
                    .chain(&theirs.changed)
                    .cloned()
                    .collect();
                spans.sort_by_key(|span| (span.start, span.end));
                spans.dedup();
                Some(spans)
            })
        };
        let (index, spans) = held
            .iter()
            .enumerate()
            .filter(|(_, (buffer, _, _))| buffer.size() >= size)
            .filter_map(|(index, (_, holds, _))| Some((index, spans_for(holds.as_ref()?)?)))
            .min_by_key(|(_, spans)| spans.iter().map(ExactSizeIterator::len).sum::<usize>())?;
        Some((held.remove(index).0, spans))
    }
}

impl Drop for DeviceImage {
    fn drop(&mut self) {
        // The Field is gone, so nothing in the scene refers to the buffer; a
        // command that reads it was submitted before whatever writes it next,
        // and one queue runs in order.
        if let Some(spare) = self.spare.take() {
            if let Some(buffer) = self.buffer.take()
                && !self.moved.load(Ordering::Acquire)
            {
                spare.keep(buffer, self.holds.take());
            }
            if let Some(unpacked) = self
                .unpacked
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take()
            {
                spare.keep(unpacked, None);
            }
        }
    }
}

/// Maximum bind groups kept alive in [`BindGroupCache`].
const MAX_CACHED_BIND_GROUPS: usize = 512;
/// Evaluations a cached bind group survives without being used: `7` covers
/// `lcm(2, 3) = 6` when 2-frame overlap rotates across the 3-slot batch ring,
/// while evicting unused resize/hot-swap entries promptly.
const BIND_GROUP_MAX_AGE: u64 = 7;

/// Resource identity key for a `Pipeline.main` bind group whose uniform and
/// failure offsets are passed dynamically at `set_bind_group`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct BindGroupKey {
    pub(crate) pipeline_id: u64,
    pub(crate) ctx_size: u64,
    pub(crate) params_size: u64,
    pub(crate) buffers: Vec<wgpu::Buffer>,
    pub(crate) views: Vec<wgpu::TextureView>,
}

/// Bounded, evaluation-aged cache of `wgpu::BindGroup` objects keyed by
/// pipeline and bound resources, eliminating steady-state per-node bind group
/// descriptor allocation and driver validation.
#[derive(Default)]
pub(crate) struct BindGroupCache {
    entries: Mutex<std::collections::HashMap<BindGroupKey, (wgpu::BindGroup, u64)>>,
    evaluations: AtomicU64,
}

impl BindGroupCache {
    /// Returns a cached bind group for `key`, or creates and inserts one via
    /// `build` on a miss.
    pub(crate) fn get_or_create(
        &self,
        key: BindGroupKey,
        build: impl FnOnce() -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        let now = self.evaluations.load(Ordering::Relaxed);
        {
            let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((group, last_eval)) = map.get_mut(&key) {
                *last_eval = now;
                return group.clone();
            }
        }
        let group = build();
        let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if map.len() >= MAX_CACHED_BIND_GROUPS {
            map.retain(|_, (_, last_eval)| *last_eval + 2 >= now);
            if map.len() >= MAX_CACHED_BIND_GROUPS
                && let Some(oldest_key) = map
                    .iter()
                    .min_by_key(|(_, (_, last_eval))| *last_eval)
                    .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            }
        }
        map.insert(key, (group.clone(), now));
        group
    }

    /// Ages cached bind groups at the start of an evaluation, releasing any
    /// entries untouched for more than [`BIND_GROUP_MAX_AGE`] frames.
    pub(crate) fn evaluation_begun(&self) {
        let now = self.evaluations.fetch_add(1, Ordering::Relaxed) + 1;
        let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, (_, last_eval)| *last_eval + BIND_GROUP_MAX_AGE >= now);
    }
}

/// Maximum number of immutable packed input buffers retained in [`PackCache`].
const MAX_CACHED_PACKS: usize = 64;
/// Maximum combined byte budget for [`PackCache`] (`256 MiB`).
pub(crate) const MAX_PACK_CACHE_BYTES: u64 = 256 * 1024 * 1024;
/// Evaluations a cached packed input buffer survives without being used.
const PACK_MAX_AGE: u64 = 7;

/// Content-addressed identity key for a packed read-only input group: the exact
/// ordered sequence of immutable `(DeviceImage.id, byte_len)` slices.
pub(crate) type PackKey = Vec<(u64, u64)>;

/// Bounded, evaluation-aged cache of packed read-only input buffers keyed by
/// immutable [`DeviceImage::id`] sequences, avoiding per-frame GPU
/// `copy_buffer_to_buffer` traffic and [`BindGroupCache`] misses on static
/// packed inputs.
#[derive(Default)]
pub(crate) struct PackCache {
    entries: Mutex<std::collections::HashMap<PackKey, (wgpu::Buffer, u64)>>,
    evaluations: AtomicU64,
}

impl PackCache {
    /// Returns a cached packed buffer matching `key` and refreshes its age.
    pub(crate) fn get(&self, key: &[(u64, u64)]) -> Option<wgpu::Buffer> {
        let now = self.evaluations.load(Ordering::Relaxed);
        let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((buffer, last_eval)) = map.get_mut(key) {
            *last_eval = now;
            return Some(buffer.clone());
        }
        None
    }

    /// Inserts an immutable packed buffer populated for `key`, retiring evicted
    /// entries via [`Spare::let_go`] so in-flight GPU passes remain safe.
    pub(crate) fn insert(&self, key: PackKey, buffer: wgpu::Buffer, spare: &Spare) {
        let size = buffer.size();
        if size > MAX_PACK_CACHE_BYTES / 2 {
            spare.let_go(buffer);
            return;
        }
        let now = self.evaluations.load(Ordering::Relaxed);
        let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((old, _)) = map.insert(key, (buffer, now)) {
            spare.let_go(old);
        }
        let mut total_bytes: u64 = map.values().map(|(b, _)| b.size()).sum();
        while map.len() > MAX_CACHED_PACKS || total_bytes > MAX_PACK_CACHE_BYTES {
            let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, (_, last_eval))| *last_eval)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some((gone, _)) = map.remove(&oldest_key) {
                total_bytes = total_bytes.saturating_sub(gone.size());
                spare.let_go(gone);
            }
        }
    }

    /// Ages cached packed buffers at the start of an evaluation, retiring any
    /// untouched for more than [`PACK_MAX_AGE`] frames via [`Spare::let_go`].
    pub(crate) fn evaluation_begun(&self, spare: &Spare) {
        let now = self.evaluations.fetch_add(1, Ordering::Relaxed) + 1;
        let mut map = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, (buffer, last_eval)| {
            let keep = *last_eval + PACK_MAX_AGE >= now;
            if !keep {
                spare.let_go(buffer.clone());
            }
            keep
        });
    }

    /// Combined size in bytes of all cached packed input buffers.
    pub(crate) fn bytes(&self) -> u64 {
        self.entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .map(|(b, _)| b.size())
            .sum()
    }
}

impl WgpuBackend {
    /// The pile of released Fields' buffers, for the parts of the backend that
    /// make their own outputs.
    pub(crate) fn spare(&self) -> Spare {
        self.spare.clone()
    }

    /// The pile of rasterizer targets.
    pub(crate) fn targets(&self) -> SpareTextures {
        self.targets.clone()
    }

    /// A buffer of this many bytes, rounded up, with nothing in it.
    pub(crate) fn empty(&self, label: &str, len: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (len.max(16) as u64).div_ceil(16) * 16,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn buffer(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let size = (contents.len().max(16) as u64).div_ceil(16) * 16;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !contents.is_empty() {
            self.queue.write_buffer(&buffer, 0, contents);
        }
        buffer
    }

    /// [`GpuBackend::buffer`] read by the run being made alone: destroyed
    /// once that run is given to the device ([`Spare::let_go`]). Made while
    /// the run holds the backend's lock, so no other run's submission
    /// destroys it first.
    #[allow(dead_code)]
    pub(crate) fn run_buffer(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = self.buffer(label, contents, usage);
        self.spare.let_go(buffer.clone());
        buffer
    }

    /// A uniform buffer taken from [`Spare`] and filled with `contents`; the
    /// caller returns it to [`Spare::keep`] once every pass of the submission
    /// has taken its own buffer.
    pub(crate) fn take_uniform(&self, contents: &[u8]) -> wgpu::Buffer {
        let size = (contents.len().max(16) as u64).div_ceil(16) * 16;
        let buffer = self.spare.take(
            &self.device,
            size,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        if !contents.is_empty() {
            self.queue.write_buffer(&buffer, 0, contents);
        }
        buffer
    }

    /// A scatter's target, `count` elements of `words` words, from the pile:
    /// it is copied over whole before anything reads it.
    pub(crate) fn target_buffer(&self, count: usize, words: usize) -> wgpu::Buffer {
        let size = (count * words * 4) as u64;
        self.spare.take(
            &self.device,
            size.max(16).div_ceil(16) * 16,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
    }
}
