//! Persistent on-disk GPU driver pipeline cache (`wgpu::PipelineCache`).
//!
//! Stores driver-compiled native ISA binaries returned by
//! [`wgpu::PipelineCache::get_data`] in the user's OS cache directory, keyed by
//! [`wgpu::util::pipeline_cache_key`] so cold launches of multi-Kernel scenes
//! reuse compiled hardware pipelines across runs. The driver validates its own
//! UUID/version header and `fallback: true` guarantees safe recovery from stale,
//! truncated, or corrupt files.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// Upper bound on cache files read from disk (64 MiB) so a corrupted or
    /// misplaced file cannot exhaust Host memory during startup.
    const MAX_CACHE_BYTES: u64 = 64 * 1024 * 1024;

    /// Check for opportunistic mid-session persistence every this many compiled
    /// pipelines, gated by [`FLUSH_INTERVAL`] so startup bursts never stall on
    /// repeated `get_data()` serialization.
    const FLUSH_STRIDE: u64 = 16;

    /// Minimum interval between opportunistic mid-session flushes. Short runs
    /// and startup bursts flush once on drop instead of serializing the whole
    /// driver cache repeatedly mid-load.
    const FLUSH_INTERVAL: Duration = Duration::from_secs(30);

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Persistent `wgpu::PipelineCache` backed by one atomic file per adapter.
    pub(crate) struct DiskPipelineCache {
        cache: wgpu::PipelineCache,
        path: PathBuf,
        key: String,
        compiled: AtomicU64,
        flushed: AtomicU64,
        last_bytes: AtomicU64,
        last_flush: Mutex<Instant>,
    }

    impl DiskPipelineCache {
        /// Opens or creates the adapter's persistent pipeline cache when the
        /// device enabled [`wgpu::Features::PIPELINE_CACHE`] and caching is not
        /// disabled via `ENTELECHY_PIPELINE_CACHE=0`.
        pub(crate) fn open(
            device: &wgpu::Device,
            adapter_info: &wgpu::AdapterInfo,
            supported: bool,
        ) -> Option<Self> {
            if !supported {
                return None;
            }
            let dir = cache_dir()?;
            let key = wgpu::util::pipeline_cache_key(adapter_info)?;
            let path = dir.join(format!("{key}.bin"));
            Self::open_at(device, path, key)
        }

        /// Opens or creates a persistent pipeline cache at an explicit file
        /// path bound to `key` (the adapter pipeline cache key).
        pub(crate) fn open_at(device: &wgpu::Device, path: PathBuf, key: String) -> Option<Self> {
            let initial = read_existing(&path, &key);
            let initial_len = initial.as_ref().map_or(0, Vec::len) as u64;
            // SAFETY: `fallback: true` instructs `wgpu` and the underlying
            // Vulkan/driver loader to validate the embedded header/UUID and
            // fall back cleanly to an empty cache if the data is stale,
            // truncated, or came from a different driver version.
            #[allow(unsafe_code)]
            let cache = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("entelechy.pipeline_cache"),
                    data: initial.as_deref(),
                    fallback: true,
                })
            };
            Some(Self {
                cache,
                path,
                key,
                compiled: AtomicU64::new(0),
                flushed: AtomicU64::new(0),
                last_bytes: AtomicU64::new(initial_len),
                last_flush: Mutex::new(Instant::now()),
            })
        }

        /// Underlying wgpu handle to pass in `*PipelineDescriptor::cache`.
        pub(crate) fn handle(&self) -> &wgpu::PipelineCache {
            &self.cache
        }

        /// Records that one pipeline was created against this cache, flushing
        /// opportunistically during long-running sessions without stalling
        /// startup bursts.
        pub(crate) fn note_compiled(&self) {
            let count = self.compiled.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_multiple_of(FLUSH_STRIDE) {
                let Ok(mut last) = self.last_flush.try_lock() else {
                    return;
                };
                if last.elapsed() >= FLUSH_INTERVAL {
                    self.flush_locked(&mut last);
                }
            }
        }

        /// Persists the driver's serialized cache bytes atomically when new
        /// pipelines have been compiled since the last save.
        pub(crate) fn flush(&self) {
            let compiled = self.compiled.load(Ordering::Relaxed);
            let flushed = self.flushed.load(Ordering::Relaxed);
            if compiled == flushed {
                return;
            }
            let Ok(mut last) = self.last_flush.try_lock() else {
                return;
            };
            self.flush_locked(&mut last);
        }

        fn flush_locked(&self, last: &mut Instant) {
            let compiled_now = self.compiled.load(Ordering::Relaxed);
            if compiled_now == self.flushed.load(Ordering::Relaxed) {
                return;
            }
            *last = Instant::now();
            let Some(data) = self.cache.get_data() else {
                self.flushed.store(compiled_now, Ordering::Relaxed);
                return;
            };
            if data.is_empty() {
                self.flushed.store(compiled_now, Ordering::Relaxed);
                return;
            }
            // Skip redundant disk churn on warm runs when the driver reports an
            // identical byte size and the cache file already exists on disk.
            let len = data.len() as u64;
            if len == self.last_bytes.load(Ordering::Relaxed) && self.path.is_file() {
                self.flushed.store(compiled_now, Ordering::Relaxed);
                return;
            }
            if write_atomic(&self.path, &self.key, &data).is_ok() {
                self.last_bytes.store(len, Ordering::Relaxed);
            }
            self.flushed.store(compiled_now, Ordering::Relaxed);
        }
    }

    impl Drop for DiskPipelineCache {
        fn drop(&mut self) {
            let compiled = *self.compiled.get_mut();
            let flushed = *self.flushed.get_mut();
            if compiled == flushed {
                return;
            }
            let Some(data) = self.cache.get_data() else {
                return;
            };
            if data.is_empty() {
                return;
            }
            let len = data.len() as u64;
            if len == *self.last_bytes.get_mut() && self.path.is_file() {
                return;
            }
            let _ = write_atomic(&self.path, &self.key, &data);
        }
    }

    fn cache_dir() -> Option<PathBuf> {
        if let Some(raw) = std::env::var_os("ENTELECHY_PIPELINE_CACHE") {
            let text = raw.to_string_lossy();
            let trimmed = text.trim();
            if trimmed.is_empty()
                || trimmed == "0"
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
            {
                return None;
            }
            return Some(PathBuf::from(raw));
        }
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("LOCALAPPDATA")
                .map(|base| PathBuf::from(base).join("entelechy").join("pipeline-cache"))
        }
        #[cfg(target_os = "macos")]
        {
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home)
                    .join("Library")
                    .join("Caches")
                    .join("entelechy")
                    .join("pipeline-cache")
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
                && !xdg.is_empty()
            {
                return Some(PathBuf::from(xdg).join("entelechy").join("pipeline-cache"));
            }
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home)
                    .join(".cache")
                    .join("entelechy")
                    .join("pipeline-cache")
            })
        }
    }

    /// Envelope layout: `ENTPCAC1` (8B) || `payload_len` (u64 LE, 8B) ||
    /// `sha256(key_len_u64_le || key_bytes || payload_len_u64_le || payload)` (32B) || `payload`.
    const CACHE_MAGIC: &[u8; 8] = b"ENTPCAC1";
    const CACHE_HEADER_LEN: usize = 8 + 8 + 32;

    fn envelope_digest(key: &str, payload: &[u8]) -> [u8; 32] {
        let mut h = entelechy_ir::Sha256::new();
        h.update(&(key.len() as u64).to_le_bytes());
        h.update(key.as_bytes());
        h.update(&(payload.len() as u64).to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    fn read_existing(path: &Path, key: &str) -> Option<Vec<u8>> {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file()
            || meta.len() <= CACHE_HEADER_LEN as u64
            || meta.len() > MAX_CACHE_BYTES + CACHE_HEADER_LEN as u64
        {
            return None;
        }
        let raw = std::fs::read(path).ok()?;
        if raw.len() <= CACHE_HEADER_LEN || &raw[..8] != CACHE_MAGIC {
            return None;
        }
        let declared_len = u64::from_le_bytes(raw[8..16].try_into().ok()?);
        if declared_len == 0 || declared_len > MAX_CACHE_BYTES {
            return None;
        }
        let payload = &raw[CACHE_HEADER_LEN..];
        if payload.len() as u64 != declared_len {
            return None;
        }
        let digest = envelope_digest(key, payload);
        if &raw[16..CACHE_HEADER_LEN] != digest.as_slice() {
            return None;
        }
        Some(payload.to_vec())
    }

    fn write_atomic(path: &Path, key: &str, data: &[u8]) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let digest = envelope_digest(key, data);
        let mut envelope = Vec::with_capacity(CACHE_HEADER_LEN + data.len());
        envelope.extend_from_slice(CACHE_MAGIC);
        envelope.extend_from_slice(&(data.len() as u64).to_le_bytes());
        envelope.extend_from_slice(&digest);
        envelope.extend_from_slice(data);
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pipeline_cache");
        let tmp = path.with_file_name(format!("{file_name}.{pid}.{seq}.tmp"));
        if let Err(err) = std::fs::write(&tmp, &envelope) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(_) => {
                // On Windows, replacing an existing file via `rename` can fail
                // when another process briefly held it; remove and retry once.
                let _ = std::fs::remove_file(path);
                if let Err(err) = std::fs::rename(&tmp, path) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(err);
                }
                Ok(())
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn atomic_write_replaces_existing_and_recovers_corrupt_cache() {
            let dir = std::env::temp_dir().join(format!(
                "entelechy_pcache_test_{}_{}",
                std::process::id(),
                TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let path = dir.join("cache.bin");
            let key = "adapter-metal-m3-v1";
            write_atomic(&path, key, b"corrupt-truncated-header").expect("initial atomic write");
            assert_eq!(
                read_existing(&path, key).as_deref(),
                Some(&b"corrupt-truncated-header"[..])
            );
            write_atomic(&path, key, b"updated-payload").expect("overwrite atomic write");
            assert_eq!(
                read_existing(&path, key).as_deref(),
                Some(&b"updated-payload"[..])
            );
            // Swapping the adapter key must fail digest verification.
            assert_eq!(read_existing(&path, "adapter-vulkan-other-v2"), None);

            // Truncating or appending trailing bytes must fail length verification.
            let valid = std::fs::read(&path).expect("read valid envelope");
            std::fs::write(&path, &valid[..valid.len() - 1]).expect("write truncated");
            assert_eq!(read_existing(&path, key), None);
            let mut extended = valid.clone();
            extended.push(0x00);
            std::fs::write(&path, &extended).expect("write extended");
            assert_eq!(read_existing(&path, key), None);

            // Tampering with even one payload byte or feeding an unenveloped raw blob
            // must be rejected before bytes ever reach the driver.
            let mut tampered = valid;
            let last = tampered.len() - 1;
            tampered[last] ^= 0x01;
            std::fs::write(&path, &tampered).expect("write tampered");
            assert_eq!(read_existing(&path, key), None);
            std::fs::write(&path, b"raw-unauthenticated-vulkan-blob").expect("write raw");
            assert_eq!(read_existing(&path, key), None);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn gpu_pipeline_cache_persists_and_reloads_cleanly() {
            let Ok(backend) = crate::GpuBackend::new() else {
                return;
            };
            if !backend.pipeline_cache_enabled() {
                return;
            }
            let dir = std::env::temp_dir().join(format!(
                "entelechy_pcache_gpu_{}_{}",
                std::process::id(),
                TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let path = dir.join("test_adapter.bin");
            let key = "test_adapter_key".to_owned();
            // Seed with garbage first to verify `fallback: true` never panics.
            write_atomic(&path, &key, b"not-a-valid-wgpu-cache").expect("seed corrupt file");
            let cache = DiskPipelineCache::open_at(backend.device(), path.clone(), key.clone())
                .expect("open cache");
            let shader = backend
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("pcache_test"),
                    source: wgpu::ShaderSource::Wgsl(
                        "@compute @workgroup_size(1) fn main() {}".into(),
                    ),
                });
            let _pipeline =
                backend
                    .device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("pcache_test"),
                        layout: None,
                        module: &shader,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: Some(cache.handle()),
                    });
            cache.note_compiled();
            cache.flush();
            drop(cache);
            // Reload from the freshly written file and build again.
            let reloaded = DiskPipelineCache::open_at(backend.device(), path.clone(), key)
                .expect("reload cache");
            let _pipeline2 =
                backend
                    .device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("pcache_test_2"),
                        layout: None,
                        module: &shader,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: Some(reloaded.handle()),
                    });
            drop(reloaded);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod native {
    /// No-op placeholder on WebAssembly, where browsers manage shader caches.
    pub(crate) struct DiskPipelineCache;

    impl DiskPipelineCache {
        pub(crate) fn open(
            _device: &wgpu::Device,
            _adapter_info: &wgpu::AdapterInfo,
            _supported: bool,
        ) -> Option<Self> {
            None
        }

        pub(crate) fn handle(&self) -> &wgpu::PipelineCache {
            unreachable!("DiskPipelineCache is never constructed on wasm32")
        }

        pub(crate) fn note_compiled(&self) {}

        pub(crate) fn flush(&self) {}
    }
}

pub(crate) use native::DiskPipelineCache;
