//! Turning a validated module into what the device runs: its WGSL,
//! pipelines and binding layouts, or why it cannot run here.

use super::*;

static NEXT_PIPELINE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// What the device runs for a Kernel, its passes `P` built ([`Pass`]),
/// or validated and waiting for the device's compiler ([`Shader`]).
pub(crate) struct Pipeline<P = Pass> {
    /// Monotonic unique identity for keying cached [`wgpu::BindGroup`]s.
    pub(crate) id: u64,
    /// The map, or a mode's entry.
    pub(crate) main: P,
    /// The fold of a reduce module, run level by level after the map.
    pub(crate) reduce: Option<P>,
    /// Elements folded into one per reduce pass (`256` for workgroup/subgroup
    /// parallel reduce, `entelechy_rules::reduce::FOLD` for giant-struct fallback).
    pub(crate) reduce_fold: usize,
    /// The combine of a scatter module, run after the map.
    pub(crate) scatter: Option<Scatter<P>>,
    /// The fold of a prefix module, run over the map's output in place.
    pub(crate) prefix: Option<Prefix<P>>,
    /// Whether the module's arithmetic can fail, so its map and fold
    /// passes record their first failure; see [`wgsl::can_fail`].
    pub(crate) fails: bool,
    /// Whether a scatter's entry emits pairs, combining them into the
    /// target as it runs: the target is then ready before the entry.
    pub(crate) emits: bool,
    /// Whether a scatter's entry (or any helper it calls) reads elements of
    /// its `base` input storage buffer (`sample`/`at`/`at_linear`/`at_filtered`/`part`/`put`).
    /// When false, an emitting scatter may safely consume a unique sole-consumer
    /// `base` buffer in place without allocating or copying a second target.
    pub(crate) reads_scatter_base: bool,
    /// The input groups its passes read from packed storage buffers, copied
    /// there before they run, where binding each would exceed the device's
    /// limit; see [`wgsl::packed_input_groups`].
    pub(crate) packed: Vec<Vec<usize>>,
    /// The read-only `Grid`/`Volume` input indices bound as hardware 2D/3D
    /// sampled textures (`texture_2d<f32>` / `texture_3d<f32>`).
    pub(crate) textured: Vec<usize>,
    /// Inputs requiring full hardware mipmap chains (`lod` or `grad`).
    pub(crate) mipmapped: Vec<usize>,
    /// `Volume` inputs sampled with 2D gradients, bound as `texture_2d_array`.
    pub(crate) grad_volumes: Vec<usize>,
    /// Hardware samplers declared and bound by `main`.
    pub(crate) samplers: wgsl::SamplerSet,
}

/// A hierarchical prefix fold's two passes: per-block parallel scan (used
/// recursively up the block-total levels) and block-offset propagation back
/// down to level 0.
pub(crate) struct Prefix<P = Pass> {
    pub(crate) blocks: P,
    pub(crate) offsets: P,
    /// Whether it sums whole ([`wgsl::sums_whole`]): high words beside
    /// the output and the totals, and a failure record.
    pub(crate) whole: bool,
}

/// One compute pipeline with its bind group layout.
pub(crate) type Pass = (wgpu::ComputePipeline, wgpu::BindGroupLayout);

/// The key transform's two passes: in place, and from the base.
pub(crate) struct Keys<P = Pass> {
    pub(crate) in_place: P,
    pub(crate) from_base: P,
}

/// A whole sum's two passes around the parallel apply: the high words
/// set from the base, and the totals checked once every value is in.
pub(crate) struct Totals<P = Pass> {
    pub(crate) from_base: P,
    pub(crate) check: P,
}

/// A scatter's combine as pipelines, by its plan.
pub(crate) enum Scatter<P = Pass> {
    /// A float sum: sort keys, the sort's step, and the fold, which with
    /// `whole` also folds integers whole and records a total that does
    /// not fit.
    Sorted {
        keys: P,
        step: P,
        fold: P,
        whole: bool,
    },
    /// An order-free rule: the parallel apply; the gather after `last`; for
    /// `min` and `max` over floats and longs, the key transform in place
    /// after, and before from the base into the target, sparing a base copy;
    /// Longs in pairs of words landed a half at a time.
    Parallel {
        apply: P,
        gather: Option<P>,
        keys: Option<Keys<P>>,
        totals: Option<Totals<P>>,
        halves: Option<Halves<P>>,
    },
}

/// The landing of a scatter's Longs' low words, after the apply (or the
/// emitting entry) landed the high ones ([`wgsl::Half`]): the low words
/// set aside where their high word moved, then the returned pairs' low
/// words, or the emitting entry run again landing its own.
pub(crate) struct Halves<P = Pass> {
    pub(crate) lows: P,
    pub(crate) apply: P,
    pub(crate) entry: Option<P>,
}

/// A built compute pipeline kept alive while any [`Lazy`] holds it, so
/// identical WGSL passes across fused sub-graphs or Kernels compile once.
pub(crate) struct CachedPass {
    _source: Arc<str>,
    built: OnceLock<Result<Pass, Unbuilt>>,
}

type PassKey = (Arc<str>, Box<[wgpu::BindGroupLayoutEntry]>);

/// Weakly held validated WGSL sources, shared bind group layouts, and live
/// built compute pipelines on one device, backed by an optional persistent
/// on-disk [`wgpu::PipelineCache`].
#[derive(Default)]
pub(crate) struct PassCache {
    validated: Mutex<std::collections::HashMap<u64, Vec<std::sync::Weak<str>>>>,
    layouts:
        Mutex<std::collections::HashMap<Box<[wgpu::BindGroupLayoutEntry]>, wgpu::BindGroupLayout>>,
    passes: Mutex<std::collections::HashMap<PassKey, std::sync::Weak<CachedPass>>>,
    disk_cache: Option<Arc<crate::pipeline_cache::DiskPipelineCache>>,
}

impl PassCache {
    pub(crate) fn new(disk_cache: Option<Arc<crate::pipeline_cache::DiskPipelineCache>>) -> Self {
        Self {
            disk_cache,
            ..Self::default()
        }
    }

    pub(crate) fn has_disk_cache(&self) -> bool {
        self.disk_cache.is_some()
    }

    pub(crate) fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.disk_cache.as_deref().map(|c| c.handle())
    }

    pub(crate) fn note_pipeline_compiled(&self) {
        if let Some(cache) = &self.disk_cache {
            cache.note_compiled();
        }
    }

    pub(crate) fn flush_pipeline_cache(&self) {
        if let Some(cache) = &self.disk_cache {
            cache.flush();
        }
    }

    fn source_hash(source: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut hasher);
        hasher.finish()
    }

    fn known_source(&self, pruned: &str) -> Option<Arc<str>> {
        let hash = Self::source_hash(pruned);
        let mut validated = self
            .validated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bucket = validated.get_mut(&hash)?;
        bucket.retain(|weak| weak.strong_count() > 0);
        bucket
            .iter()
            .find_map(|weak| weak.upgrade().filter(|seen| seen.as_ref() == pruned))
    }

    fn remember_source(&self, pruned: String) -> Arc<str> {
        let hash = Self::source_hash(&pruned);
        let shared: Arc<str> = pruned.into();
        let mut validated = self
            .validated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bucket = validated.entry(hash).or_default();
        bucket.retain(|weak| weak.strong_count() > 0);
        if let Some(existing) = bucket.iter().find_map(|weak| {
            weak.upgrade()
                .filter(|seen| seen.as_ref() == shared.as_ref())
        }) {
            return existing;
        }
        bucket.push(Arc::downgrade(&shared));
        if validated.len() > 256 {
            validated.retain(|_, entries| {
                entries.retain(|weak| weak.strong_count() > 0);
                !entries.is_empty()
            });
        }
        shared
    }

    fn layout(
        &self,
        device: &wgpu::Device,
        label: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> wgpu::BindGroupLayout {
        let mut layouts = self
            .layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = layouts.get(entries) {
            return existing.clone();
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        });
        layouts.insert(entries.into(), layout.clone());
        layout
    }

    fn slot(&self, source: &Arc<str>, entries: &[wgpu::BindGroupLayoutEntry]) -> Arc<CachedPass> {
        let key: PassKey = (Arc::clone(source), entries.into());
        let mut passes = self
            .passes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = passes.get(&key).and_then(std::sync::Weak::upgrade) {
            return existing;
        }
        let slot = Arc::new(CachedPass {
            _source: Arc::clone(source),
            built: OnceLock::new(),
        });
        passes.insert(key, Arc::downgrade(&slot));
        if passes.len() > 256 {
            passes.retain(|_, weak| weak.strong_count() > 0);
        }
        slot
    }
}

/// A pass validated as the device takes it, its pipeline not yet built:
/// its source and its bindings. The shader module the device made of the
/// source to validate it is not kept: a module holds the device's whole
/// reading of its shader, many times the source, and a scene prepares
/// many Kernels it runs late, rarely or only fused into others. One is
/// made again for the pipeline, and let go once it is built.
pub(crate) struct Shader {
    label: String,
    source: Arc<str>,
    entries: Box<[wgpu::BindGroupLayoutEntry]>,
    layout: wgpu::BindGroupLayout,
}

impl Shader {
    /// Starts compiling this pass asynchronously in a page's browser, if
    /// it is not already cached.
    fn warm(&self, device: &wgpu::Device, cache: &PassCache) {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let _ = (device, cache);
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            let slot = cache.slot(&self.source, &self.entries);
            if slot.built.get().is_none() {
                crate::page::ask_ahead(device, &self.label, &self.source, &self.entries);
            }
        }
    }

    /// The pipeline, from the device's own compiler (or shared with a live
    /// pass of the same WGSL and bindings): the long part of preparing, and
    /// the part a device's compiler can fail in.
    fn built(
        self,
        device: &wgpu::Device,
        wait: Wait,
        cache: &PassCache,
        kept: &mut Vec<Arc<CachedPass>>,
    ) -> Result<Pass, Unbuilt> {
        let slot = cache.slot(&self.source, &self.entries);
        let result = slot
            .built
            .get_or_init(|| {
                // A page's browser compiles it first, beside the thread that
                // answers the device; elsewhere the device does by itself.
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                if let Err(error) = crate::page::compile_beside(
                    device,
                    wait,
                    &self.label,
                    &self.source,
                    &self.entries,
                ) {
                    return Err(match error {
                        crate::page::CompileError::Bridge(msg) => Unbuilt::Ours(msg),
                        crate::page::CompileError::Device(msg) => Unbuilt::Device(msg),
                    });
                }
                let scopes = Scopes::push(device);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&self.label),
                    source: wgpu::ShaderSource::Wgsl((&*self.source).into()),
                });
                let pipeline_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(&self.label),
                        bind_group_layouts: &[Some(&self.layout)],
                        immediate_size: 0,
                    });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&self.label),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: cache.pipeline_cache(),
                });
                scopes.pop(wait, &self.source)?;
                cache.note_pipeline_compiled();
                Ok((pipeline, self.layout))
            })
            .clone();
        if result.is_ok() {
            kept.push(slot);
        }
        result
    }
}

/// Each pass of a [`Pipeline`] and its parts, made into another, in order.
type Make<'a, P, Q> = &'a mut dyn FnMut(P) -> Result<Q, Unbuilt>;

impl<P> Pipeline<P> {
    fn visit(&self, visit: &mut dyn FnMut(&P)) {
        visit(&self.main);
        if let Some(reduce) = &self.reduce {
            visit(reduce);
        }
        if let Some(scatter) = &self.scatter {
            match scatter {
                Scatter::Sorted {
                    keys, step, fold, ..
                } => {
                    visit(keys);
                    visit(step);
                    visit(fold);
                }
                Scatter::Parallel {
                    apply,
                    gather,
                    keys,
                    totals,
                    halves,
                } => {
                    visit(apply);
                    if let Some(gather) = gather {
                        visit(gather);
                    }
                    if let Some(keys) = keys {
                        visit(&keys.in_place);
                        visit(&keys.from_base);
                    }
                    if let Some(totals) = totals {
                        visit(&totals.from_base);
                        visit(&totals.check);
                    }
                    if let Some(halves) = halves {
                        visit(&halves.lows);
                        visit(&halves.apply);
                        if let Some(entry) = &halves.entry {
                            visit(entry);
                        }
                    }
                }
            }
        }
        if let Some(prefix) = &self.prefix {
            visit(&prefix.blocks);
            visit(&prefix.offsets);
        }
    }

    fn made<Q>(self, make: Make<'_, P, Q>) -> Result<Pipeline<Q>, Unbuilt> {
        Ok(Pipeline {
            id: NEXT_PIPELINE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            main: make(self.main)?,
            reduce: self.reduce.map(&mut *make).transpose()?,
            reduce_fold: self.reduce_fold,
            scatter: self.scatter.map(|s| s.made(make)).transpose()?,
            prefix: self.prefix.map(|p| p.made(make)).transpose()?,
            fails: self.fails,
            emits: self.emits,
            reads_scatter_base: self.reads_scatter_base,
            packed: self.packed,
            textured: self.textured,
            mipmapped: self.mipmapped,
            grad_volumes: self.grad_volumes,
            samplers: self.samplers,
        })
    }
}

impl<P> Prefix<P> {
    fn made<Q>(self, make: Make<'_, P, Q>) -> Result<Prefix<Q>, Unbuilt> {
        Ok(Prefix {
            blocks: make(self.blocks)?,
            offsets: make(self.offsets)?,
            whole: self.whole,
        })
    }
}

impl<P> Scatter<P> {
    fn made<Q>(self, make: Make<'_, P, Q>) -> Result<Scatter<Q>, Unbuilt> {
        Ok(match self {
            Self::Sorted {
                keys,
                step,
                fold,
                whole,
            } => Scatter::Sorted {
                keys: make(keys)?,
                step: make(step)?,
                fold: make(fold)?,
                whole,
            },
            Self::Parallel {
                apply,
                gather,
                keys,
                totals,
                halves,
            } => Scatter::Parallel {
                apply: make(apply)?,
                gather: gather.map(&mut *make).transpose()?,
                keys: keys
                    .map(|k| -> Result<Keys<Q>, Unbuilt> {
                        Ok(Keys {
                            in_place: make(k.in_place)?,
                            from_base: make(k.from_base)?,
                        })
                    })
                    .transpose()?,
                totals: totals
                    .map(|t| -> Result<Totals<Q>, Unbuilt> {
                        Ok(Totals {
                            from_base: make(t.from_base)?,
                            check: make(t.check)?,
                        })
                    })
                    .transpose()?,
                halves: halves
                    .map(|h| -> Result<Halves<Q>, Unbuilt> {
                        Ok(Halves {
                            lows: make(h.lows)?,
                            apply: make(h.apply)?,
                            entry: h.entry.map(&mut *make).transpose()?,
                        })
                    })
                    .transpose()?,
            },
        })
    }
}

/// A Kernel as the device prepared it: checked against device limits, its WGSL
/// emitted and pipelines built the first time a run needs them (or when
/// [`Backend::warm`] / [`Backend::finish`] asks); once built, kept. A device's
/// compiler that fails on it then is remembered ([`GpuBackend::declines`]), so
/// a runtime with another backend runs it there.
type BuiltPipeline = (Pipeline, Vec<Arc<CachedPass>>);

/// Device codegen capabilities captured by [`Lazy`] so WGSL emission can be
/// deferred until the Kernel actually warms or executes on the GPU.
#[derive(Clone, Copy)]
pub(crate) struct ShaderCaps {
    pub(crate) int64: bool,
    pub(crate) int64_atomics: bool,
    pub(crate) float32_filterable: bool,
    pub(crate) subgroups: wgsl::SubgroupCaps,
    pub(crate) shader_f16: bool,
}

impl ShaderCaps {
    pub(crate) fn longs(self, module: &Validated) -> wgsl::Longs {
        if self.int64 && (self.int64_atomics || !wgsl::long_extremes(module)) {
            wgsl::Longs::Native
        } else {
            wgsl::Longs::Pairs
        }
    }
}

/// Cached per-element effective operation count used only for browser WebGPU
/// page TDR pacing (`wait.parks_with_host()`), initialized lazily on first use.
struct PageWork {
    worst_heavy: bool,
    static_typical: Option<u64>,
    last_params: Mutex<Option<(Vec<Value>, u64)>>,
}

impl PageWork {
    fn new(module: &Validated) -> Self {
        let worst_heavy = module.worst_work() >= 1_000_000_000;
        let static_typical = (!module.typical_reads_params()).then(|| {
            let typical = module.typical_work().max(1);
            if worst_heavy {
                typical.saturating_mul(6)
            } else {
                typical
            }
        });
        Self {
            worst_heavy,
            static_typical,
            last_params: Mutex::new(None),
        }
    }

    fn unit_ops(&self, module: &Validated, params: &[Value]) -> u64 {
        if let Some(ops) = self.static_typical {
            return ops;
        }
        let mut last = self
            .last_params
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((seen, ops)) = last.as_ref()
            && seen.as_slice() == params
        {
            return *ops;
        }
        let typical = module.typical_work_given(params).max(1);
        let ops = if self.worst_heavy {
            typical.saturating_mul(6)
        } else {
            typical
        };
        *last = Some((params.to_vec(), ops));
        ops
    }
}

pub(crate) struct Lazy {
    id: String,
    module: Validated,
    caps: ShaderCaps,
    /// Whether this kernel's arithmetic/budget can fail (`wgsl::can_fail`),
    /// precomputed once at `prepare` time so hot runtime paths (`execute_repeated`)
    /// never recompute static safety analysis per frame.
    pub(crate) fails: bool,
    /// Its input groups packed into storage buffers, known before it is built.
    pub(crate) packed: Vec<Vec<usize>>,
    /// Its inputs mirrored into hardware 2D/3D textures, known before it is built.
    pub(crate) textured: Vec<usize>,
    /// Subset of `textured` that are plain non-mipmapped 2D Grids read outside
    /// loops, eligible for zero-copy storage binding when dynamically generated
    /// every frame.
    plain_2d_linear: Vec<usize>,
    /// Its inputs requiring full hardware mipmap chains, known before it is built.
    pub(crate) mipmapped: Vec<usize>,
    /// Its `Volume` inputs bound as 2D texture arrays for 2D gradient sampling.
    pub(crate) grad_volumes: Vec<usize>,
    device: wgpu::Device,
    wait: Wait,
    passes: Arc<PassCache>,
    notes: Arc<GpuNoteLog>,
    unbuilt: Arc<Mutex<Vec<(Validated, String)>>>,
    heard: Arc<Mutex<Vec<String>>>,
    device_lost: Arc<std::sync::atomic::AtomicBool>,
    shaders: Mutex<Option<Pipeline<Shader>>>,
    built: OnceLock<Result<BuiltPipeline, String>>,
    /// Lazily built storage-buffer fallback used only when a runtime input's
    /// extent exceeds the device's `max_texture_dimension_2d` / `3d`.
    untextured: OnceLock<Result<BuiltPipeline, String>>,
    /// Lazily built variant omitting per-frame dynamic plain-2D-linear Grid
    /// mirrors while keeping all static/mipmapped/volume hardware textures.
    dynamic: OnceLock<Result<(Vec<usize>, BuiltPipeline), String>>,
    /// First `spare.current_eval()` on which this kernel ran, so a shell or
    /// late-attached graph mounted after eval 0 does not misclassify its own
    /// ONCE-baked atlases (`created_eval == first_eval`) as per-frame dynamic.
    first_eval: std::sync::atomic::AtomicU64,
    /// Lazily computed page-pacing unit work (never touched on native devices).
    page_work: OnceLock<PageWork>,
}

impl Lazy {
    /// Cached effective operations per element for browser page pacing.
    pub(crate) fn effective_page_unit_ops(&self, params: &[Value]) -> u64 {
        self.page_work
            .get_or_init(|| PageWork::new(&self.module))
            .unit_ops(&self.module, params)
    }

    /// Whether the pipelines are built, or failed to be: a run would wait
    /// for nothing.
    pub(crate) fn is_built(&self) -> bool {
        self.built.get().is_some()
    }

    /// Starts asynchronous compilation of every pass in a page's browser.
    pub(crate) fn warm(&self) {
        if self.is_built() || self.device_lost.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut guard = self
            .shaders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let shaders = guard.get_or_insert_with(|| {
            emit_shaders(
                &self.device,
                &self.passes,
                Some(&self.notes),
                self.caps,
                &self.module,
                self.textured.clone(),
                self.packed.clone(),
            )
        });
        shaders.visit(&mut |shader: &Shader| shader.warm(&self.device, &self.passes));
    }

    /// The pipelines, built now if they are not yet; a second caller waits
    /// for the first.
    pub(crate) fn built(&self) -> Result<&Pipeline, ExecutionError> {
        self.built
            .get_or_init(|| {
                if self.device_lost.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = self
                        .shaders
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    return Err(format!(
                        "the device's own compiler could not build `{}`: {}",
                        self.id,
                        crate::told(&self.heard, "the device was lost".to_owned())
                    ));
                }
                let shaders = self
                    .shaders
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .unwrap_or_else(|| {
                        emit_shaders(
                            &self.device,
                            &self.passes,
                            Some(&self.notes),
                            self.caps,
                            &self.module,
                            self.textured.clone(),
                            self.packed.clone(),
                        )
                    });
                let device = &self.device;
                let wait = self.wait;
                let passes = &self.passes;
                shaders.visit(&mut |shader: &Shader| shader.warm(device, passes));
                let mut kept = Vec::new();
                match shaders
                    .made(&mut |shader: Shader| shader.built(device, wait, passes, &mut kept))
                {
                    Ok(pipeline) => Ok((pipeline, kept)),
                    Err(Unbuilt::Ours(error)) => Err(crate::told(&self.heard, error)),
                    Err(Unbuilt::Device(error)) => {
                        let had_device_loss = self.heard.lock().is_ok_and(|h| !h.is_empty())
                            || error.contains("device was lost")
                            || error.contains("Instance reference no longer exists");
                        if had_device_loss {
                            self.device_lost
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let error = crate::told(&self.heard, error);
                        // Do not silently route heavy compute Kernels onto the
                        // page's single-threaded ordered backend, or record a
                        // dead device as a per-Kernel compiler refusal.
                        let too_heavy_for_page_cpu =
                            self.wait.parks_with_host() && self.module.typical_work() > 6_000;
                        if !had_device_loss && !too_heavy_for_page_cpu {
                            let last = error
                                .lines()
                                .rev()
                                .find(|line| !line.trim().is_empty())
                                .unwrap_or("")
                                .trim();
                            let short: String = last.chars().take(160).collect();
                            let mut unbuilt = self
                                .unbuilt
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if !unbuilt.iter().any(|(seen, _)| seen == &self.module) {
                                unbuilt.push((self.module.clone(), short));
                            }
                        }
                        Err(format!(
                            "the device's own compiler could not build `{}`: {error}",
                            self.id
                        ))
                    }
                }
            })
            .as_ref()
            .map(|(pipeline, _)| pipeline)
            .map_err(|error| ExecutionError::Device(error.clone()))
    }

    /// Lazily builds the storage-buffer variant (no hardware textures) for the
    /// rare runtime invocation whose input extent exceeds hardware texture
    /// dimension limits.
    pub(crate) fn built_untextured(
        &self,
        backend: &WgpuBackend,
    ) -> Result<&Pipeline, ExecutionError> {
        self.untextured
            .get_or_init(|| {
                let shaders = backend
                    .shaders_with_textures(&self.module, Vec::new())
                    .map_err(Unbuilt::said)?;
                let mut kept = Vec::new();
                shaders
                    .made(&mut |shader: Shader| {
                        shader.built(&self.device, self.wait, &self.passes, &mut kept)
                    })
                    .map(|pipeline| (pipeline, kept))
                    .map_err(|error| crate::told(&self.heard, error.said()))
            })
            .as_ref()
            .map(|(pipeline, _)| pipeline)
            .map_err(|error| ExecutionError::Device(error.clone()))
    }
    /// Lazily builds a variant whose hardware-textured set is `textured`
    /// (dropping per-frame dynamic plain-2D-linear Grids while retaining all
    /// static/mipmapped/volume hardware textures). Returns `None` if an earlier
    /// invocation already locked `dynamic` to a different textured subset.
    pub(crate) fn built_dynamic(
        &self,
        backend: &WgpuBackend,
        textured: Vec<usize>,
    ) -> Option<Result<&Pipeline, ExecutionError>> {
        let slot = self.dynamic.get_or_init(|| {
            let shaders = backend
                .shaders_with_textures(&self.module, textured.clone())
                .map_err(Unbuilt::said)?;
            let mut kept = Vec::new();
            shaders
                .made(&mut |shader: Shader| {
                    shader.built(&self.device, self.wait, &self.passes, &mut kept)
                })
                .map(|pipeline| (textured.clone(), (pipeline, kept)))
                .map_err(|error| crate::told(&self.heard, error.said()))
        });
        match slot {
            Ok((built_textured, (pipeline, _))) if *built_textured == textured => {
                Some(Ok(pipeline))
            }
            Ok(_) => None,
            Err(error) => Some(Err(ExecutionError::Device(error.clone()))),
        }
    }
}

impl WgpuBackend {
    /// Returns the built pipeline for `invocation`: the hardware-textured
    /// pipeline whenever all textured input extents fit the device's 2D/3D
    /// texture dimension limits, a dynamic zero-copy storage-buffer variant for
    /// per-frame dynamic plain-2D-linear Grids, or a lazily compiled untextured
    /// fallback if an extent exceeds hardware texture limits.
    pub(crate) fn built_for<'a>(
        &self,
        prepared: &'a dyn Prepared,
        module: &Validated,
        invocation: &Invocation,
        scope: &Scope<'_>,
    ) -> Result<&'a Pipeline, ExecutionError> {
        let lazy = prepared.as_any().downcast_ref::<Lazy>().ok_or_else(|| {
            ExecutionError::Device("kernel was prepared by a different backend".into())
        })?;
        if !lazy.textured.is_empty() {
            let limits = self.device.limits();
            let mut fits = true;
            for &index in &lazy.textured {
                let extent = scope.size(invocation.inputs[index])?;
                let port = &module.manifest.inputs[index];
                let enc = port
                    .ty
                    .schema
                    .uniform_encoding()
                    .unwrap_or(entelechy_abi::Encoding::Word);
                let is_2d_array = port.shape() == entelechy_ir::Shape::Volume
                    && (enc == entelechy_abi::Encoding::Unorm8
                        || lazy.grad_volumes.contains(&index));
                let ok = match port.shape() {
                    entelechy_ir::Shape::Grid => {
                        extent.width() <= limits.max_texture_dimension_2d
                            && extent.height() <= limits.max_texture_dimension_2d
                    }
                    entelechy_ir::Shape::Volume if is_2d_array => {
                        extent.width() <= limits.max_texture_dimension_2d
                            && extent.height() <= limits.max_texture_dimension_2d
                            && extent.depth() <= limits.max_texture_array_layers
                    }
                    entelechy_ir::Shape::Volume => {
                        extent.width() <= limits.max_texture_dimension_3d
                            && extent.height() <= limits.max_texture_dimension_3d
                            && extent.depth() <= limits.max_texture_dimension_3d
                    }
                    entelechy_ir::Shape::Rows => false,
                };
                if !ok {
                    fits = false;
                    break;
                }
            }
            if !fits {
                if !lazy.mipmapped.is_empty() {
                    return Err(ExecutionError::Device(format!(
                        "`{}` samples mipmaps on an input exceeding hardware texture limits",
                        module.manifest.id
                    )));
                }
                return lazy.built_untextured(self);
            }
            // After this kernel's own first eval, detect plain non-mipmapped,
            // non-loop 2D Grids that are freshly generated on the GPU every frame
            // (`created_eval == now`), and keep them as zero-copy L2-cached storage
            // buffers instead of paying `RowPad + copy_buffer_to_texture` mirrors.
            // On browser WebGPU pages (`wait.parks_with_host()`), skip synchronous
            // mid-frame dynamic recompilation so asynchronously pre-warmed pipelines
            // never stall the page with serial DXC rebuilds.
            let now = self.spare.current_eval();
            let first = match lazy.first_eval.compare_exchange(
                u64::MAX,
                now,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => now,
                Err(existing) => existing,
            };
            if !self.wait.parks_with_host() && now > first && !lazy.plain_2d_linear.is_empty() {
                let is_dynamic_plain = |index: usize| -> bool {
                    let handle = invocation.inputs[index];
                    scope.resident(handle).ok().flatten().is_some_and(|dev| {
                        dev.downcast_ref::<DeviceImage>().is_some_and(|img| {
                            img.holds.is_none()
                                && img.compressed.is_none()
                                && img.created_eval == now
                                && img
                                    .mirror
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .is_none()
                        })
                    })
                };
                if lazy.plain_2d_linear.iter().copied().any(is_dynamic_plain) {
                    if let Some(slot) = lazy.dynamic.get() {
                        match slot {
                            Ok((built_textured, (pipeline, _))) => {
                                let matches = lazy
                                    .textured
                                    .iter()
                                    .copied()
                                    .filter(|idx| {
                                        !lazy.plain_2d_linear.contains(idx)
                                            || !is_dynamic_plain(*idx)
                                    })
                                    .eq(built_textured.iter().copied());
                                if matches {
                                    return Ok(pipeline);
                                }
                            }
                            Err(error) => return Err(ExecutionError::Device(error.clone())),
                        }
                    } else {
                        let desired: Vec<usize> = lazy
                            .textured
                            .iter()
                            .copied()
                            .filter(|idx| {
                                !lazy.plain_2d_linear.contains(idx) || !is_dynamic_plain(*idx)
                            })
                            .collect();
                        let desired_packed = self.packing(module, &desired);
                        let lazy_packed_inputs: usize = lazy.packed.iter().map(Vec::len).sum();
                        let desired_packed_inputs: usize =
                            desired_packed.iter().map(Vec::len).sum();
                        if desired_packed.len() <= lazy.packed.len()
                            && desired_packed_inputs <= lazy_packed_inputs
                            && let Some(result) = lazy.built_dynamic(self, desired)
                        {
                            return result;
                        }
                    }
                }
            }
        }
        lazy.built()
    }
}

impl Prepared for Lazy {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A uniform binding read at a dynamic offset, one record per dispatch.
pub(crate) fn dynamic_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A storage binding read/written at a dynamic offset, one slot per dispatch.
pub(crate) fn dynamic_storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn texture_entry(
    binding: u32,
    view_dimension: wgpu::TextureViewDimension,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

impl WgpuBackend {
    pub(crate) fn shader_caps(&self) -> ShaderCaps {
        ShaderCaps {
            int64: self.int64,
            int64_atomics: self.int64_atomics,
            float32_filterable: self.float32_filterable,
            subgroups: self.subgroups,
            shader_f16: self.shader_f16,
        }
    }

    /// Why this device does not run `module`, if it does not: more
    /// buffers than it binds at once, a `Double` it has no arithmetic for,
    /// or a `Long` where the device has none or the mode folds words it
    /// would have to fold in pairs.
    pub(crate) fn refusal(&self, module: &Validated) -> Option<String> {
        let textured = self.textured_inputs(module);
        let packed = self.packing(module, &textured);
        let filtered = wgsl::filtered_uses(module);
        self.refusal_with(module, &textured, &packed, &filtered)
    }

    fn refusal_with(
        &self,
        module: &Validated,
        textured: &[usize],
        packed: &[Vec<usize>],
        filtered: &wgsl::FilteredUses,
    ) -> Option<String> {
        if let Some(why) = self.wider_than_device_with(module, textured, packed) {
            return Some(why);
        }
        let braces = wgsl::brace_depth(module);
        if braces > wgsl::BRACE_LIMIT {
            return Some(format!(
                "its branches and loops nest {braces} deep, and a shader nests at most {}",
                wgsl::BRACE_LIMIT
            ));
        }
        if module.holds(entelechy_abi::Type::Double) {
            return Some("it holds a Double, which the device does not compute".to_owned());
        }
        if !filtered.mipmapped.is_empty()
            && filtered.mipmapped.iter().any(|idx| !textured.contains(idx))
        {
            return Some(
                "it samples mipmaps on an input that cannot bind as a hardware texture".to_owned(),
            );
        }
        // Workgroup shared memory: a `group N`'s exchange arrays (unless
        // register-only via `subgroupShuffle`), or a tiled stencil map's caches.
        let memory = wgsl::group_memory_for(module, self.subgroups);
        let most = u64::from(self.device.limits().max_compute_workgroup_storage_size);
        if memory > most {
            return Some(format!(
                "its workgroup needs {memory} bytes of shared memory, and the device's workgroups hold {most}"
            ));
        }
        if !module.holds(entelechy_abi::Type::Long) {
            return None;
        }
        if self.longs(module) == wgsl::Longs::Pairs {
            // Without the device's own, a Long is a pair of words where the
            // module allows it.
            return (!wgsl::pairs_take(module)).then(|| {
                "it holds a Long the device, which has no 64-bit integers, computes only as scalars in a map, a group, a reduction, or a scatter of Longs under min or max"
                    .to_owned()
            });
        }
        match module.manifest.mode {
            entelechy_ir::Mode::Map
            | entelechy_ir::Mode::Group { .. }
            | entelechy_ir::Mode::Reduce => None,
            entelechy_ir::Mode::Scatter { .. } if wgsl::long_extremes(module) => None,
            _ => Some(
                "it holds a Long, which the device computes in a map, a group, a reduction, or a scatter of Longs under min or max only"
                    .to_owned(),
            ),
        }
    }

    /// The read-only `Grid`/`Volume` inputs mirrored as hardware textures on
    /// this device.
    pub(crate) fn textured_inputs(&self, module: &Validated) -> Vec<usize> {
        let limits = self.device.limits();
        wgsl::textured_inputs_for_limits(
            module,
            limits.max_sampled_textures_per_shader_stage as usize,
            limits.max_buffers_and_acceleration_structures_per_shader_stage as usize,
            limits.max_storage_buffers_per_shader_stage as usize,
        )
    }

    /// The input groups `module` packs into storage buffers on this device.
    pub(crate) fn packing(&self, module: &Validated, textured: &[usize]) -> Vec<Vec<usize>> {
        let limits = self.device.limits();
        wgsl::packed_input_groups_with_textures(
            module,
            limits.max_buffers_and_acceleration_structures_per_shader_stage as usize,
            limits.max_storage_buffers_per_shader_stage as usize,
            textured,
        )
    }

    fn wider_than_device_with(
        &self,
        module: &Validated,
        textured: &[usize],
        groups: &[Vec<usize>],
    ) -> Option<String> {
        let (uniforms, unpacked_total) = wgsl::bindings(module);
        let unpacked = unpacked_total.saturating_sub(textured.len());
        let inputs = module.manifest.inputs.len();
        let written = wgsl::written_outputs(module);
        let failure = usize::from(wgsl::can_fail(module));
        let emitting = usize::from(!wgsl::emitted_pairs(module).is_empty())
            * (1 + usize::from(wgsl::highs_beside(module)));
        let packed_count: usize = groups.iter().map(Vec::len).sum();
        let storage = unpacked - packed_count + groups.len();
        let limits = self.device.limits();
        let most_storage = limits.max_storage_buffers_per_shader_stage as usize;
        let most_uniform = limits.max_uniform_buffers_per_shader_stage as usize;
        let most = limits.max_buffers_and_acceleration_structures_per_shader_stage as usize;
        let spelled = format!(
            "{inputs} input(s), {written} output(s){}{} and {uniforms} uniforms",
            if failure > 0 {
                ", a failure record"
            } else {
                ""
            },
            if emitting > 0 {
                ", an emitting target"
            } else {
                ""
            },
        );
        if storage > most_storage {
            return Some(format!(
                "it binds {storage} storage buffers at once ({spelled}) and the device binds at most {most_storage}"
            ));
        }
        if uniforms > most_uniform {
            return Some(format!(
                "it binds {uniforms} uniform buffers and the device binds at most {most_uniform}"
            ));
        }
        if storage + uniforms > most {
            return Some(format!(
                "it binds {} buffers at once ({spelled}) and the device binds at most {most}",
                storage + uniforms
            ));
        }
        None
    }

    fn check_prepare_limits(
        &self,
        module: &Validated,
        textured: &[usize],
        packed: &[Vec<usize>],
        filtered: &wgsl::FilteredUses,
    ) -> Result<(), Unbuilt> {
        if let Some(reason) = self.refusal_with(module, textured, packed, filtered) {
            return Err((format!(
                "`{}`: {reason}; a session with an ordered backend runs it there",
                module.manifest.id
            ))
            .into());
        }
        // A port keeps every scalar one way, and only a map or a scan
        // writes an output narrow: the other modes fold into their
        // output in place, at full width.
        let manifest = &module.manifest;
        for port in manifest.inputs.iter().chain(&manifest.outputs) {
            if port.ty.schema.uniform_encoding().is_none() && !port.ty.schema.is_wide() {
                return Err((format!(
                    "`{}` keeps its scalars in more than one encoding ({}); a port keeps them one way",
                    port.name, port.ty.schema
                ))
                .into());
            }
        }
        if !matches!(
            manifest.mode,
            entelechy_ir::Mode::Map | entelechy_ir::Mode::Group { .. } | entelechy_ir::Mode::Scan
        ) && manifest
            .outputs
            .iter()
            .any(|port| !port.ty.schema.is_wide())
        {
            return Err((format!(
                "`{}` is a {} and writes a narrow output; it folds at full width",
                manifest.id,
                manifest.mode.name()
            ))
            .into());
        }
        Ok(())
    }

    /// `module` checked against device limits, ready to emit WGSL and compile
    /// its pipelines lazily when first warmed, finished, or run on the GPU.
    pub(crate) fn prepare_kernel(&self, module: &Validated) -> Result<Lazy, Unbuilt> {
        // A long builder holding a loop counted at run time runs as a loop
        // carrying its array: as a builder's loop, Chrome's WebGPU (its
        // robustness on) computes it wrong; taken back once it does not
        // (docs/DECISIONS.md).
        let carried = entelechy_ir::carried_builders(module)
            .map(entelechy_ir::validate)
            .transpose()
            .map_err(|error| Unbuilt::from(format!("`{}`: {error}", module.manifest.id)))?;
        let module = carried.as_ref().unwrap_or(module);
        let textured = self.textured_inputs(module);
        let packed = self.packing(module, &textured);
        let filtered = wgsl::filtered_uses(module);
        self.check_prepare_limits(module, &textured, &packed, &filtered)?;
        let plain_2d_linear = if textured.is_empty() {
            Vec::new()
        } else {
            wgsl::plain_2d_linear_inputs(module, &textured)
        };
        let fails = wgsl::can_fail(module);
        Ok(Lazy {
            id: module.manifest.id.to_string(),
            module: module.clone(),
            caps: self.shader_caps(),
            fails,
            packed,
            textured,
            plain_2d_linear,
            mipmapped: filtered.mipmapped,
            grad_volumes: filtered.grad_volumes,
            device: self.device.clone(),
            wait: self.wait,
            passes: Arc::clone(&self.passes),
            notes: Arc::clone(&self.notes),
            unbuilt: Arc::clone(&self.unbuilt),
            heard: Arc::clone(&self.heard),
            device_lost: Arc::clone(&self.device_lost),
            shaders: Mutex::new(None),
            built: OnceLock::new(),
            untextured: OnceLock::new(),
            dynamic: OnceLock::new(),
            first_eval: std::sync::atomic::AtomicU64::new(u64::MAX),
            page_work: OnceLock::new(),
        })
    }

    /// `module`'s passes emitted with the given `textured` input indices.
    pub(crate) fn shaders_with_textures(
        &self,
        module: &Validated,
        textured: Vec<usize>,
    ) -> Result<Pipeline<Shader>, Unbuilt> {
        let packed = self.packing(module, &textured);
        let filtered = wgsl::filtered_uses(module);
        self.check_prepare_limits(module, &textured, &packed, &filtered)?;
        Ok(emit_shaders(
            &self.device,
            &self.passes,
            Some(&self.notes),
            self.shader_caps(),
            module,
            textured,
            packed,
        ))
    }
}

/// Prunes and interns WGSL source plus its shared bind group layout without
/// invoking a redundant throwaway `create_shader_module`; [`Shader::built`]
/// compiles and validates the shader once when the pipeline is actually built.
fn make_shader_pass(
    device: &wgpu::Device,
    passes: &PassCache,
    label: &str,
    source: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> Shader {
    // Only what the entry point reaches goes to the device.
    let pruned = wgsl::pruned(source);
    let shared = passes
        .known_source(&pruned)
        .unwrap_or_else(|| passes.remember_source(pruned));
    let layout = passes.layout(device, label, entries);
    Shader {
        label: label.to_owned(),
        source: shared,
        entries: entries.into(),
        layout,
    }
}

/// Emits every WGSL pass of `module` for the given `textured` and `packed`
/// input layout, ready for [`Shader::warm`] or [`Shader::built`].
fn emit_shaders(
    device: &wgpu::Device,
    passes: &PassCache,
    notes: Option<&GpuNoteLog>,
    caps: ShaderCaps,
    module: &Validated,
    textured: Vec<usize>,
    packed: Vec<Vec<usize>>,
) -> Pipeline<Shader> {
    let pass = |label: &str, source: &str, entries: &[wgpu::BindGroupLayoutEntry]| -> Shader {
        make_shader_pass(device, passes, label, source, entries)
    };
    let written = wgsl::written_outputs(module);
    let is_packed = |index: usize| packed.iter().any(|group| group.contains(&index));
    let longs = caps.longs(module);
    let filtered = wgsl::filtered_uses(module);
    let samplers = wgsl::samplers_for(module, &textured, caps.float32_filterable);
    let (source, report) = wgsl::emit_full_with_caps_report(
        module,
        &packed,
        &textured,
        longs,
        wgsl::first_half(module, longs),
        caps.float32_filterable,
        caps.subgroups,
        caps.shader_f16,
    );
    if let Some(log) = notes {
        record_gpu_note(log, module, &report, &textured, &packed);
    }
    let mut entries = vec![
        dynamic_uniform_entry(wgsl::CONTEXT_BINDING),
        dynamic_uniform_entry(wgsl::PARAMS_BINDING),
        storage_entry(wgsl::OUTPUT_BINDING, false),
    ];
    for (index, port) in module.manifest.inputs.iter().enumerate() {
        if is_packed(index) {
            continue;
        }
        if textured.contains(&index) {
            let force_2d_array = filtered.grad_volumes.contains(&index);
            let (_, view_dim, _) = crate::texture::format_for(port, force_2d_array)
                .expect("textured input has a hardware texture format");
            let filterable = wgsl::input_is_filterable(module, index, caps.float32_filterable);
            entries.push(texture_entry(
                wgsl::INPUT_BINDING + index as u32,
                view_dim,
                filterable,
            ));
            continue;
        }
        let memory = module.manifest.memories.contains(&port.name);
        entries.push(storage_entry(wgsl::INPUT_BINDING + index as u32, !memory));
    }
    if samplers.clamp {
        entries.push(sampler_entry(wgsl::SAMPLER_CLAMP_BINDING));
    }
    if samplers.repeat {
        entries.push(sampler_entry(wgsl::SAMPLER_REPEAT_BINDING));
    }
    if samplers.aniso_clamp {
        entries.push(sampler_entry(wgsl::SAMPLER_ANISO_CLAMP_BINDING));
    }
    if samplers.aniso_repeat {
        entries.push(sampler_entry(wgsl::SAMPLER_ANISO_REPEAT_BINDING));
    }
    for pack_idx in 0..packed.len() {
        entries.push(storage_entry(wgsl::packed_binding(pack_idx), true));
    }
    for k in 1..written {
        entries.push(storage_entry(wgsl::output_binding(module, k), false));
    }
    let fails = report.can_fail;
    if fails {
        entries.push(dynamic_storage_entry(wgsl::FAILURE_BINDING, false));
    }
    let emits = !wgsl::emitted_pairs(module).is_empty();
    if emits {
        entries.push(storage_entry(wgsl::EMIT_BINDING, false));
        if wgsl::highs_beside(module) {
            entries.push(storage_entry(wgsl::EMIT_HIGHS_BINDING, false));
        }
    }
    let main = pass(&module.manifest.id.to_string(), &source, &entries);
    let (reduce, reduce_fold) = if module.manifest.mode == entelechy_ir::Mode::Reduce {
        let max_wg = u64::from(device.limits().max_compute_workgroup_storage_size);
        let strategy = wgsl::reduce_strategy(module, caps.subgroups, max_wg);
        let reduce_source = wgsl::emit_reduce_with_caps(
            module,
            &packed,
            longs,
            strategy,
            caps.subgroups,
            caps.shader_f16,
        );
        // The map pass's bindings, then the fold's own.
        let (count_binding, in_binding, out_binding) = wgsl::reduce_bindings(module);
        let mut entries = vec![
            uniform_entry(wgsl::CONTEXT_BINDING),
            uniform_entry(wgsl::PARAMS_BINDING),
        ];
        for index in 0..module.manifest.inputs.len() {
            if !is_packed(index) {
                entries.push(storage_entry(wgsl::INPUT_BINDING + index as u32, true));
            }
        }
        for pack_idx in 0..packed.len() {
            entries.push(storage_entry(wgsl::packed_binding(pack_idx), true));
        }
        entries.extend([
            uniform_entry(count_binding),
            storage_entry(in_binding, true),
            storage_entry(out_binding, false),
        ]);
        if fails {
            entries.push(storage_entry(wgsl::FAILURE_BINDING, false));
        }
        (
            Some(pass("reduce", &reduce_source, &entries)),
            strategy.fold_factor(),
        )
    } else {
        (None, entelechy_rules::reduce::FOLD)
    };
    let prefix = if matches!(module.manifest.mode, entelechy_ir::Mode::Prefix { .. }) {
        let mut entries = vec![
            uniform_entry(wgsl::PREFIX_PLAN_BINDING),
            storage_entry(wgsl::PREFIX_OUT_BINDING, false),
            storage_entry(wgsl::PREFIX_SUMS_BINDING, false),
        ];
        // A whole sum's high words, and where its first total that
        // does not fit is recorded.
        if wgsl::sums_whole(module) {
            entries.extend([
                storage_entry(wgsl::PREFIX_OUT_HIGHS_BINDING, false),
                storage_entry(wgsl::PREFIX_SUMS_HIGHS_BINDING, false),
                storage_entry(wgsl::FAILURE_BINDING, false),
            ]);
        }
        Some(Prefix {
            blocks: pass(
                "prefix blocks",
                &wgsl::emit_prefix_with_subgroups(module, wgsl::PrefixPass::Blocks, caps.subgroups),
                &entries,
            ),
            offsets: pass(
                "prefix offsets",
                &wgsl::emit_prefix_with_subgroups(
                    module,
                    wgsl::PrefixPass::Offsets,
                    caps.subgroups,
                ),
                &entries,
            ),
            whole: wgsl::sums_whole(module),
        })
    } else {
        None
    };
    let scatter = if matches!(module.manifest.mode, entelechy_ir::Mode::Scatter { .. }) {
        let apply_entries: Vec<wgpu::BindGroupLayoutEntry> = [
            uniform_entry(wgsl::CONTEXT_BINDING),
            storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
            storage_entry(wgsl::SCATTER_OUT_BINDING, false),
            storage_entry(wgsl::SCATTER_WINNER_BINDING, false),
        ]
        .into_iter()
        .chain(wgsl::sums_whole(module).then(|| storage_entry(wgsl::SCATTER_HIGHS_BINDING, false)))
        .collect();
        let scatter = match wgsl::scatter_plan(module) {
            wgsl::ScatterPlan::Sorted => Scatter::Sorted {
                keys: pass(
                    "scatter sort keys",
                    &wgsl::emit_scatter_sort_keys(module),
                    &[
                        uniform_entry(wgsl::CONTEXT_BINDING),
                        storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                        storage_entry(wgsl::SCATTER_SORT_KEYS_BINDING, false),
                        storage_entry(wgsl::SCATTER_SORT_ORDER_BINDING, false),
                        dynamic_uniform_entry(wgsl::SCATTER_SORT_PARAMS_BINDING),
                    ],
                ),
                step: pass(
                    "scatter sort step",
                    &wgsl::emit_scatter_sort_step(),
                    &[
                        storage_entry(wgsl::SCATTER_SORT_KEYS_BINDING, false),
                        storage_entry(wgsl::SCATTER_SORT_ORDER_BINDING, false),
                        dynamic_uniform_entry(wgsl::SCATTER_SORT_PARAMS_BINDING),
                    ],
                ),
                fold: pass(
                    "scatter fold",
                    &wgsl::emit_scatter_fold(module),
                    &[
                        uniform_entry(wgsl::CONTEXT_BINDING),
                        storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                        storage_entry(wgsl::SCATTER_OUT_BINDING, false),
                        storage_entry(wgsl::SCATTER_SORT_KEYS_BINDING, true),
                        storage_entry(wgsl::SCATTER_SORT_ORDER_BINDING, true),
                        dynamic_uniform_entry(wgsl::SCATTER_SORT_PARAMS_BINDING),
                    ]
                    .into_iter()
                    // Where it folds integers whole, the first total
                    // that does not fit is recorded.
                    .chain(
                        wgsl::sums_whole(module)
                            .then(|| storage_entry(wgsl::FAILURE_BINDING, false)),
                    )
                    .collect::<Vec<_>>(),
                ),
                whole: wgsl::sums_whole(module),
            },
            wgsl::ScatterPlan::Parallel { last, keys } => Scatter::Parallel {
                apply: pass(
                    "scatter apply",
                    &wgsl::emit_scatter_half(module, wgsl::first_half(module, longs)),
                    &apply_entries,
                ),
                halves: wgsl::by_halves(module, longs).then(|| Halves {
                    lows: pass(
                        "scatter lows",
                        &wgsl::emit_scatter_lows(module),
                        &[
                            uniform_entry(wgsl::CONTEXT_BINDING),
                            storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                            storage_entry(wgsl::SCATTER_OUT_BINDING, false),
                        ],
                    ),
                    apply: pass(
                        "scatter apply lows",
                        &wgsl::emit_scatter_half(module, wgsl::Half::Low),
                        &apply_entries,
                    ),
                    entry: emits.then(|| {
                        pass(
                            &format!("{} lows", module.manifest.id),
                            &wgsl::emit_full_with_caps(
                                module,
                                &packed,
                                &textured,
                                longs,
                                wgsl::Half::Low,
                                caps.float32_filterable,
                                caps.subgroups,
                                caps.shader_f16,
                            ),
                            &entries,
                        )
                    }),
                }),
                totals: wgsl::sums_whole(module).then(|| Totals {
                    from_base: pass(
                        "scatter highs from the base",
                        &wgsl::emit_scatter_highs(module),
                        &[
                            uniform_entry(wgsl::CONTEXT_BINDING),
                            storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                            storage_entry(wgsl::SCATTER_HIGHS_BINDING, false),
                        ],
                    ),
                    check: pass(
                        "scatter totals",
                        &wgsl::emit_scatter_totals(module),
                        &[
                            uniform_entry(wgsl::CONTEXT_BINDING),
                            storage_entry(wgsl::SCATTER_OUT_BINDING, true),
                            storage_entry(wgsl::SCATTER_HIGHS_BINDING, true),
                            storage_entry(wgsl::FAILURE_BINDING, false),
                        ],
                    ),
                }),
                gather: last.then(|| {
                    pass(
                        "scatter gather",
                        &wgsl::emit_scatter_gather(module),
                        &[
                            uniform_entry(wgsl::CONTEXT_BINDING),
                            storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                            storage_entry(wgsl::SCATTER_OUT_BINDING, false),
                            storage_entry(wgsl::SCATTER_WINNER_BINDING, false),
                        ],
                    )
                }),
                // Halves compare words in their own order, kept as they are.
                keys: (keys && !wgsl::by_halves(module, longs)).then(|| {
                    let entries = [
                        uniform_entry(wgsl::CONTEXT_BINDING),
                        storage_entry(wgsl::SCATTER_PAIRS_BINDING, true),
                        storage_entry(wgsl::SCATTER_OUT_BINDING, false),
                    ];
                    Keys {
                        in_place: pass(
                            "scatter keys",
                            &wgsl::emit_scatter_keys(module, false),
                            &entries,
                        ),
                        from_base: pass(
                            "scatter keys from the base",
                            &wgsl::emit_scatter_keys(module, true),
                            &entries,
                        ),
                    }
                }),
            },
        };
        Some(scatter)
    } else {
        None
    };
    let reads_scatter_base = match module.manifest.mode {
        entelechy_ir::Mode::Scatter { base, .. } => module_accesses_input_storage(module, base),
        _ => false,
    };
    Pipeline {
        id: NEXT_PIPELINE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        main,
        reduce,
        reduce_fold,
        scatter,
        prefix,
        fails,
        emits,
        reads_scatter_base,
        packed,
        textured,
        mipmapped: filtered.mipmapped,
        grad_volumes: filtered.grad_volumes,
        samplers,
    }
}

/// Returns true if any instruction in `module`'s entry or helper functions
/// reads or writes element storage of input port `input` (ignoring metadata-only
/// `Op::Count` and `Op::Size`, which read only the uniform context).
fn module_accesses_input_storage(module: &entelechy_ir::Module, input: u32) -> bool {
    fn body_accesses(body: &[entelechy_ir::Instruction], input: u32) -> bool {
        body.iter().any(|inst| {
            let direct = match &inst.op {
                entelechy_ir::Op::Sample(i)
                | entelechy_ir::Op::At(i, _)
                | entelechy_ir::Op::AtLinear(i, _)
                | entelechy_ir::Op::AtFiltered { input: i, .. }
                | entelechy_ir::Op::Part { input: i, .. }
                | entelechy_ir::Op::Put(i, _, _) => *i == input,
                _ => false,
            };
            direct
                || inst
                    .op
                    .blocks()
                    .iter()
                    .any(|block| body_accesses(&block.body, input))
        })
    }
    std::iter::once(&module.entry)
        .chain(&module.functions)
        .any(|func| body_accesses(&func.body, input))
}
