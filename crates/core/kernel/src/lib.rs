#![warn(missing_docs)]
//! Kernel Runtime (L4).
//!
//! The runtime owns the Host, the backend it is given, and the registry
//! of published Kernel versions. It takes validated IR; every backend
//! implements the [`Backend`] contract from `entelechy-rules`. A published
//! version is immutable. [`Runtime::prepare_module`] builds a
//! [`Candidate`] outside the registry; [`Runtime::publish`] swaps it in
//! atomically when the caller's expected generation still holds. A failed
//! preparation leaves the running Kernel untouched, and holders of an
//! `Arc<KernelVersion>` keep executing the version they pinned.
//!
//! [`Runtime::prepare_later`] hands preparation to a worker and returns a
//! [`Ticket`]; [`Runtime::poll`] collects the [`Candidate`]. Without a
//! worker the same calls prepare inline, deterministically.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub use entelechy_abi::pad;
pub use entelechy_abi::{
    ABI_VERSION, BlockFormat, Capabilities, Capability, Census, CompressedBlocks, Context, Domain,
    Encoding, FieldBytes, FieldData, Handle, Host, HostError, Image, InputState, Invocation,
    Number, Pixel, Scalar, Schema, Scope, Shape, Value,
};
pub use entelechy_abi::{DEFAULT_WORK, MAX_WORK, TYPED, encoding};
pub use entelechy_ir::{IrHash, KernelId, Manifest, Validated};
pub use entelechy_rules::{
    Backend, Check, ClockedFrame, CompileNote, Downloading, ExecutionError, Extent, IndirectCount,
    NativeOp, Prepared, check_domain_shape, check_input_types, extent, input_type_fault,
};

mod cache;
pub mod clock;
mod hash;
mod later;
mod placement;
mod prepare;
pub mod progress;
mod types;

pub use cache::PreparedCacheStats;
pub use later::Run;
pub use placement::{
    DEFAULT_SMALL, DEVICE_PROMOTE_BYTES, FEW_ELEMENTS, FEW_FRESH_BYTES, FEW_LONG_WORK,
    GPU_BATCH_FRESH_BYTES, GPU_BATCH_MIN_ELEMENTS, HOST_BOUND_ELEMENTS, HOST_BOUND_WORK,
    MAX_SPARED_MULTIPLE, Placement, Routed, STATIC_PROMOTE_BYTES,
};
pub use progress::{Preparing, Progress, Seed, Stage};
pub use types::{
    Candidate, Expect, Fetch, Generation, KernelVersion, LoadError, Moved, PrepareError, Preparer,
    StaleCandidate, Ticket,
};

use placement::{Placer, Why};
use types::{Ahead, Body, Telemetry, granted_by, prepare_finished, prepare_on};

/// The Kernel Runtime.
pub struct Runtime {
    host: Host,
    backend: Arc<dyn Backend>,
    /// The backend for ordered work (a scan) when the main one hands it off,
    /// as a GPU runtime does to the JIT. Its inputs are brought into Host
    /// memory; its outputs are Host Fields the main backend uploads.
    ordered: Option<Arc<dyn Backend>>,
    kernels: BTreeMap<KernelId, Arc<KernelVersion>>,
    /// Internal synthesized Kernels (such as IR-generated adjoint VJPs and
    /// helpers) reachable by id for graph execution without polluting the
    /// user-published Kernel registry or revision counter.
    synthesized: BTreeMap<KernelId, Arc<KernelVersion>>,
    next_generation: u64,
    /// Moved by every change to what is published.
    revision: u64,
    /// Kernels being prepared, on a worker or inline.
    preparer: prepare::Preparer,
    /// What preparing is doing ([`Runtime::progress`]).
    progress: Progress,
    /// Content-addressed compiled pipeline cache keyed by semantic [`IrHash`].
    prepared_cache: cache::PreparedCache,
    /// What executions answered besides their outputs.
    telemetry: Telemetry,
    runs: later::Runs,
    /// The capabilities a Kernel may be given; all of them unless set by
    /// [`Runtime::set_grants`]. A Kernel is prepared only when its
    /// requirements are granted, and runs with exactly those.
    grants: Capabilities,
    /// Dual-backend placement and Field residency state machine.
    placer: Placer,
    /// Resident Fields whose readback was queued when they were made
    /// ([`Runtime::prefetch`]), redeemed by [`Runtime::bring_home`].
    coming: hash::QuickMap<Handle, (usize, Box<dyn Downloading>)>,
    /// Optional sole-consumer input handle authorized by the graph evaluator
    /// for an in-place device storage move during the next execution.
    consumable: Option<Handle>,
}

impl Runtime {
    /// Creates a runtime over the given backend.
    pub fn with_backend(budget_words: usize, backend: Box<dyn Backend>) -> Self {
        Self::with_backends(budget_words, backend, None)
    }

    /// Creates a runtime over `backend`, with `ordered` running the scans
    /// when given; see [`Runtime::executes_on`].
    pub fn with_backends(
        budget_words: usize,
        backend: Box<dyn Backend>,
        ordered: Option<Box<dyn Backend>>,
    ) -> Self {
        let mut runtime = Self {
            host: Host::new(budget_words),
            backend: Arc::from(backend),
            ordered: ordered.map(Arc::from),
            kernels: BTreeMap::new(),
            synthesized: BTreeMap::new(),
            next_generation: 1,
            revision: 0,
            preparer: prepare::Preparer::default(),
            progress: Progress::default(),
            prepared_cache: cache::PreparedCache::default(),
            telemetry: Telemetry::default(),
            runs: later::Runs::new(),
            grants: Capability::ALL.into_iter().collect(),
            placer: Placer::default(),
            coming: hash::QuickMap::default(),
            consumable: None,
        };
        // Native operations are published at generation zero, so graphs
        // bind to them like any Kernel.
        for op in NativeOp::ALL {
            runtime.kernels.insert(
                op.id(),
                Arc::new(KernelVersion {
                    id: Arc::new(op.id()),
                    generation: Generation(0),
                    manifest: op.manifest(),
                    source: op.source().to_owned(),
                    body: Body::Native(op),
                }),
            );
        }
        runtime
    }

    /// Starts or stops the preparation worker. With a worker,
    /// [`Runtime::prepare_later`] returns before the backend builds; without
    /// one (or where no thread can start) it prepares inline. Stopping waits
    /// for jobs in flight and keeps their results for [`Runtime::poll`].
    pub fn set_background(&mut self, enabled: bool) {
        if enabled == self.preparer.running() {
            return;
        }
        if enabled {
            self.preparer.start(
                Arc::clone(&self.backend),
                self.ordered.clone(),
                self.progress.clone(),
                self.prepared_cache.clone(),
            );
        } else {
            self.preparer.stop();
        }
    }

    /// Whether a preparation worker is running.
    pub fn background(&self) -> bool {
        self.preparer.running()
    }

    /// Where no thread can start, prepares at most `most` of the queued
    /// modules; elsewhere the workers do and this does nothing. The modules
    /// still waiting.
    pub fn prepare_turn(&mut self, most: usize) -> usize {
        self.preparer.turn(most)
    }

    /// Prepares in turns ([`Runtime::prepare_turn`]) instead of on workers,
    /// as where no thread can start: what a page does, for a test.
    pub fn prepare_in_turns(&mut self) {
        self.preparer.start_turns(
            Arc::clone(&self.backend),
            self.ordered.clone(),
            self.progress.clone(),
            self.prepared_cache.clone(),
        );
    }

    /// Whether it prepares in turns ([`Runtime::prepare_turn`]): where no
    /// thread can start, a new Kernel too waits its turn rather than holding
    /// the sync that found it.
    pub fn prepares_in_turns(&self) -> bool {
        self.preparer.in_turns()
    }

    /// The modules waiting their turn ([`Runtime::prepare_turn`]).
    pub fn prepare_queued(&self) -> usize {
        self.preparer.queued()
    }

    /// Hands a validated module to the worker, or prepares it now when
    /// there is none. `source` is kept for inspection. A replacement is
    /// made ready where the version it replaces ran: finished on the main
    /// backend ([`Backend::finish`]), prepared on the ordered one for runs
    /// the size sends there; so the runs after it takes that version's
    /// place do not wait for it.
    pub fn prepare_later(&mut self, module: Validated, source: String) -> Ticket {
        let ahead = self
            .kernels
            .get(&module.manifest.id)
            .map(|running| {
                let mut ahead = running.ahead();
                if let Body::Kernel {
                    prepared,
                    routed: Some(_),
                    ..
                } = &running.body
                    && let Some(ordered) = self.ordered.as_deref()
                {
                    ahead.ordered |= ordered.finished(prepared.as_ref());
                }
                ahead
            })
            .unwrap_or_default();
        self.prepare_later_ahead(module, source, ahead)
    }

    /// Prepares `module` as [`Runtime::prepare_later`] does, to run in
    /// `beside`'s place (a fused group in its consumer's): made ready on
    /// the main backend where `beside` ran there or was built there, so
    /// its first run waits for no compiler; on the ordered one where
    /// `beside` ran there or was built there.
    pub fn prepare_later_beside(
        &mut self,
        module: Validated,
        source: String,
        beside: &KernelVersion,
    ) -> Ticket {
        let mut ahead = beside.ahead();
        match &beside.body {
            Body::Kernel {
                prepared,
                routed: None,
                ..
            } => {
                ahead.main |= self.backend.finished(prepared.as_ref());
            }
            Body::Kernel {
                prepared,
                routed: Some(_),
                ..
            } => {
                if let Some(ordered) = self.ordered.as_deref() {
                    ahead.ordered |= ordered.finished(prepared.as_ref());
                }
            }
            Body::Native(_) => {}
        }
        self.prepare_later_ahead(module, source, ahead)
    }

    fn prepare_later_ahead(&mut self, module: Validated, source: String, ahead: Ahead) -> Ticket {
        let ticket = self.preparer.ticket();
        if let Err(refused) = self.granted(&module) {
            self.preparer.finish(ticket, Err(refused));
            return ticket;
        }
        self.progress.expect([&module.manifest.id]);
        if let Some((module, source)) = self.preparer.send(ticket, module, source, ahead) {
            let result = prepare_finished(
                self.backend.as_ref(),
                self.ordered.as_deref(),
                module,
                source,
                ahead,
                &self.progress,
                &self.prepared_cache,
            );
            self.preparer.finish(ticket, result);
        }
        ticket
    }

    /// Takes a finished preparation, or `None` while it runs. A ticket is
    /// redeemed once.
    pub fn poll(&mut self, ticket: Ticket) -> Option<Result<Candidate, PrepareError>> {
        self.preparer.poll(ticket)
    }

    /// Uncollected preparations, finished or forgotten. Each holds a module
    /// and its prepared backend state; a session that publishes and evaluates
    /// in step leaves none.
    pub fn uncollected(&self) -> usize {
        self.preparer.uncollected()
    }

    /// Forgets a preparation whose result is unwanted.
    pub fn discard(&mut self, ticket: Ticket) {
        self.preparer.discard(ticket);
    }

    /// Turns a candidate into an unregistered version under the given id,
    /// executable like any pinned version.
    pub fn detach(&mut self, candidate: Candidate, id: KernelId) -> Arc<KernelVersion> {
        let generation = Generation(self.next_generation);
        self.next_generation += 1;
        Arc::new(candidate.into_version(id, generation))
    }

    /// Name of the backend executing Kernels.
    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Whether the main backend executes general compute and native
    /// rasterization on a GPU device (`true` on `wgpu`, `false` on WebGL2 or
    /// processor backends).
    pub fn has_compute_device(&self) -> bool {
        self.backend.has_compute_device()
    }

    /// Input slots of `op` that the main backend reads in Host memory rather
    /// than on the device ([`Backend::native_host_inputs`]).
    pub fn native_host_inputs(&self, op: NativeOp) -> &'static [usize] {
        self.backend.native_host_inputs(op)
    }

    /// Waits for the backend's device to finish what it was given. See
    /// [`Backend::settle_device`].
    pub fn settle_device(&self) {
        self.backend().settle_device();
    }

    /// How long callers have been blocked on the main backend's device in
    /// all ([`Backend::waited`]).
    pub fn device_waited(&self) -> std::time::Duration {
        self.backend.waited()
    }

    /// A mark of every run submitted so far ([`Backend::submitted`]).
    pub fn submitted(&self) -> Option<Box<dyn Check>> {
        self.backend().submitted()
    }

    /// Whether frames are clocked on the device ([`Backend::set_clocked`]).
    pub fn set_clocked(&self, on: bool) {
        self.backend().set_clocked(on);
    }

    /// Whether asynchronous device frame clocking is active
    /// ([`Backend::is_clocked`]).
    pub fn is_clocked(&self) -> bool {
        self.backend().is_clocked()
    }

    /// Clock source backing asynchronous device timings
    /// ([`Backend::device_clock_source`]).
    pub fn device_clock_source(&self) -> Option<&'static str> {
        self.backend().device_clock_source()
    }

    /// How many runs the open clocked frame has been given
    /// ([`Backend::clock_mark`]).
    pub fn clock_mark(&self) -> usize {
        self.backend().clock_mark()
    }

    /// Ends a clocked frame, answering its number ([`Backend::end_frame`]).
    pub fn end_frame(&self) -> Option<u64> {
        self.backend().end_frame()
    }

    /// The latest clocked frame the device has done
    /// ([`Backend::clocked_frame`]).
    pub fn clocked_frame(&self) -> Option<ClockedFrame> {
        self.backend().clocked_frame()
    }

    /// Recent clocked frames the device has done, oldest to newest
    /// ([`Backend::clocked_frames`]).
    pub fn clocked_frames(&self) -> Vec<ClockedFrame> {
        self.backend().clocked_frames()
    }

    /// What the backends hold of their own between runs
    /// ([`Backend::memory`]): each part named after its backend, in bytes.
    pub fn backend_memory(&self) -> Vec<(String, u64)> {
        std::iter::once(&self.backend)
            .chain(self.ordered.as_ref())
            .flat_map(|backend| {
                let name = backend.name();
                backend
                    .memory()
                    .into_iter()
                    .map(move |(part, bytes)| (format!("{name} {part}"), bytes))
            })
            .collect()
    }

    /// The device's busy time for the latest clocked frame it has done.
    pub fn frame_device_time(&self) -> Option<std::time::Duration> {
        self.clocked_frame().map(|frame| frame.busy())
    }

    /// Whether the backend's device work is done only when
    /// [`Runtime::settle_device`] returns, not when `execute` does.
    pub fn has_device(&self) -> bool {
        self.backend().has_device()
    }

    /// The backend executing Kernels.
    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    /// Structured compilation diagnostics from the main and ordered backends
    /// (JIT SIMD acceptance/fallbacks, adaptive retries, and check elisions).
    pub fn compile_notes(&self) -> Vec<CompileNote> {
        let mut out: Vec<CompileNote> = std::iter::once(&self.backend)
            .chain(self.ordered.as_ref())
            .flat_map(|backend| backend.compile_notes())
            .collect();
        out.sort_by(|a, b| a.kernel.cmp(&b.kernel).then_with(|| a.path.cmp(&b.path)));
        out
    }

    /// The Host, for interfaces that import and export resources.
    pub fn host(&self) -> &Host {
        &self.host
    }

    /// Brings a resident Field back into Host memory through its owning
    /// backend; a Field in memory stays as it is.
    pub fn materialize(&mut self, handle: Handle) -> Result<(), ExecutionError> {
        self.bring_home(handle).map(|_| ())
    }

    /// Gives a Field a copy on the main backend's device ahead of the runs
    /// that read it ([`Backend::upload`]); answers whether it is there.
    pub fn upload(&mut self, handle: Handle) -> Result<bool, ExecutionError> {
        let backend = Arc::clone(&self.backend);
        let before = backend.uploaded();
        let granted = [Capability::FieldRead].into_iter().collect();
        let uploaded = backend.upload(handle, &mut Scope::new(&mut self.host, granted));
        self.telemetry.carried(backend.as_ref(), before);
        uploaded
    }

    /// A new Field of the elements of `parts`, each a Field's range of
    /// elements kept as `schema` keeps them, one part's after another's,
    /// as `Rows`: joined on the main backend's device where it has one and
    /// an element is whole words ([`Backend::join`]), else in Host memory,
    /// each part brought home.
    pub fn join(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
    ) -> Result<Handle, ExecutionError> {
        self.join_consumable(parts, schema, None)
    }

    /// Like [`Runtime::join`], authorizing `consumable` for zero-allocation
    /// in-place GPU slab patching when uniquely owned and unaliased.
    pub fn join_consumable(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
        consumable: Option<Handle>,
    ) -> Result<Handle, ExecutionError> {
        let count: usize = parts.iter().map(|(_, range)| range.len()).sum();
        // More rows than a `Rows` counts are more than any budget holds.
        let domain = Domain::Rows(u32::try_from(count).unwrap_or(u32::MAX));
        self.join_domain_consumable(parts, schema, domain, consumable)
    }

    /// Like [`Runtime::join`], joining `parts` into a Field over an explicit
    /// `domain` (`Rows` or `Volume` of 2D texture layers).
    ///
    /// When joining whole layers of identical block-compressed textures into a
    /// `Volume`, concatenates compressed blocks directly (GPU-to-GPU via
    /// `copy_texture_to_texture` on a GPU backend, or raw compressed blocks on
    /// CPU/JIT) without decompressing pixels.
    pub fn join_domain(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
        domain: Domain,
    ) -> Result<Handle, ExecutionError> {
        self.join_domain_consumable(parts, schema, domain, None)
    }

    /// Like [`Runtime::join_domain`], authorizing `consumable` (when uniquely
    /// owned and purely device-resident) for zero-allocation in-place GPU
    /// buffer or `Texture2DArray` layer patching so streaming single chunks
    /// copies only the dirty slices instead of the entire slab.
    pub fn join_domain_consumable(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
        domain: Domain,
        consumable: Option<Handle>,
    ) -> Result<Handle, ExecutionError> {
        let abi = |e: HostError| ExecutionError::Abi(e.into());
        let mut count = 0usize;
        for (part, range) in parts {
            if self.host.schema(*part).map_err(abi)? != schema {
                return Err(ExecutionError::Device(format!(
                    "a part joined is not kept as {schema}"
                )));
            }
            let has = self.host.domain(*part).map_err(abi)?.count();
            if range.start > range.end || range.end > has {
                return Err(ExecutionError::Device(format!(
                    "a part joined has {has} elements, not {range:?}"
                )));
            }
            count += range.len();
        }
        if count != domain.count() {
            return Err(ExecutionError::Device(format!(
                "the parts joined hold {count} elements, where {domain} takes {}",
                domain.count()
            )));
        }
        let whole_words = schema.element_bytes().is_multiple_of(4);
        if (whole_words || domain.shape() == Shape::Volume)
            && !parts.is_empty()
            && self.backend.has_device()
        {
            let backend = Arc::clone(&self.backend);
            let before = backend.uploaded();
            let granted = [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect();
            let joined = backend.join(
                parts,
                schema,
                domain,
                &mut Scope::with_consumable(&mut self.host, granted, consumable),
            );
            self.telemetry.carried(backend.as_ref(), before);
            if let Some(handle) = joined? {
                return Ok(handle);
            }
        }
        // Zero-decompression Host block concatenation when every part holds
        // whole layers of the same BlockFormat for a Volume array.
        if let Domain::Volume(w, h, _total_layers) = domain
            && !parts.is_empty()
            && let Some(layer_elems) = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)
        {
            let mut common_format: Option<BlockFormat> = None;
            let mut common_mips = u32::MAX;
            let mut all_compressed = true;
            for (part, range) in parts {
                if range.is_empty()
                    || !range.start.is_multiple_of(layer_elems)
                    || !range.len().is_multiple_of(layer_elems)
                {
                    all_compressed = false;
                    break;
                }
                let Ok(data) = self.host.data(*part) else {
                    all_compressed = false;
                    break;
                };
                let pd = data.domain();
                let Some(blocks) = data.blocks() else {
                    all_compressed = false;
                    break;
                };
                if pd.width() != w
                    || pd.height() != h
                    || !matches!(pd.shape(), Shape::Grid | Shape::Volume)
                {
                    all_compressed = false;
                    break;
                }
                match common_format {
                    Some(prev) if prev != blocks.format() => {
                        all_compressed = false;
                        break;
                    }
                    None => common_format = Some(blocks.format()),
                    _ => {}
                }
                common_mips = common_mips.min(blocks.mip_count());
            }
            if all_compressed
                && let Some(format) = common_format
                && common_mips >= 1
                && let Some(total_bytes) = format.mip_chain_byte_len(domain, common_mips)
            {
                let mut joined_bytes = Vec::with_capacity(total_bytes);
                for mip in 0..common_mips {
                    let mip_layer_dom = entelechy_abi::block::mip_domain(Domain::Grid(w, h), mip);
                    let mip_layer_bytes = format.byte_len(mip_layer_dom).expect("valid mip");
                    for (part, range) in parts {
                        let data = self.host.data(*part).map_err(abi)?;
                        let blocks = data.blocks().expect("verified compressed");
                        let mip_slice = blocks.mip_bytes(data.domain(), mip);
                        let src_layer = range.start / layer_elems;
                        let layers = range.len() / layer_elems;
                        let byte_start = src_layer * mip_layer_bytes;
                        let byte_end = (src_layer + layers) * mip_layer_bytes;
                        joined_bytes.extend_from_slice(&mip_slice[byte_start..byte_end]);
                    }
                }
                let blocks =
                    CompressedBlocks::new_with_mips(format, domain, common_mips, joined_bytes)
                        .map_err(abi)?;
                let data = FieldData::from_blocks(domain, blocks).map_err(abi)?;
                return self.host.adopt(data).map_err(abi);
            }
        }
        for (part, _) in parts {
            self.bring_home(*part)?;
        }
        let handle = self
            .host
            .create_for_fill(schema.clone(), domain)
            .map_err(abi)?;
        let mut words = Vec::new();
        if !whole_words {
            let each = schema.value_words();
            for (part, range) in parts {
                let values = self.host.data(*part).map_err(abi)?.values();
                words.extend_from_slice(&values[range.start * each..range.end * each]);
            }
            self.host.write_values(handle, &words).map_err(abi)?;
            return Ok(handle);
        }
        // A part's words at a time: the Host lends one Field's at once.
        let each = schema.element_bytes() / 4;
        let mut at = 0;
        for (part, range) in parts {
            words.clear();
            words.extend_from_slice(
                &self.host.data(*part).map_err(abi)?.storage()
                    [range.start * each..range.end * each],
            );
            self.host.storage_mut(handle).map_err(abi)?[at..at + words.len()]
                .copy_from_slice(&words);
            at += words.len();
        }
        Ok(handle)
    }

    /// Whether two Fields hold the same words: compared in Host memory
    /// when both are there, on the device when both are resident on it, or
    /// across Host and device when one lives on each (so a small node moving
    /// between backends keeps its cache epoch when its output words match).
    /// Fields of different extents or layouts are not.
    pub fn same_words(&self, a: Handle, b: Handle) -> bool {
        if a == b {
            return true;
        }
        let host = &self.host;
        if let (Ok(x), Ok(y)) = (host.data(a), host.data(b)) {
            return x == y;
        }
        let (Ok(domain), Ok(other), Ok(schema), Ok(layout)) = (
            host.domain(a),
            host.domain(b),
            host.schema(a),
            host.schema(b),
        ) else {
            return false;
        };
        if domain != other || schema != layout {
            return false;
        }
        let byte_len = schema.storage_words(domain.count()) * 4;
        if let (Ok(Some(x)), Ok(Some(y))) = (host.resident(a), host.resident(b)) {
            return self.backend.same_resident(x, y, byte_len).unwrap_or(false);
        }
        if host.is_block_compressed(a) || host.is_block_compressed(b) {
            return false;
        }
        let (host_data, device) = match (
            host.data(a),
            host.resident(b),
            host.data(b),
            host.resident(a),
        ) {
            (Ok(h), Ok(Some(d)), _, _) | (_, _, Ok(h), Ok(Some(d))) => (h, d),
            _ => return false,
        };
        self.backend
            .download(device, byte_len)
            .ok()
            .is_some_and(|words| words.as_slice() == host_data.storage())
    }

    /// A Field's words taken later ([`Fetch::take`]): from Host memory
    /// now, or from the device once the work submitted before this call
    /// has run, not waiting for what is submitted since. The Field may be
    /// released meanwhile.
    pub fn fetch(&self, handle: Handle) -> Result<Fetch, ExecutionError> {
        if let Ok(data) = self.host.data(handle) {
            return Ok(Fetch::Here(data.clone()));
        }
        let host = |e: entelechy_abi::HostError| ExecutionError::Abi(e.into());
        let device = self
            .host
            .resident(handle)
            .map_err(host)?
            .ok_or_else(|| ExecutionError::Device("the Field holds no words".into()))?;
        let domain = self.host.domain(handle).map_err(host)?;
        let schema = self.host.schema(handle).map_err(host)?.clone();
        let byte_len = schema.storage_words(domain.count()) * 4;
        let coming = self
            .backend
            .download_later(device, byte_len)
            .map_err(ExecutionError::Device)?;
        Ok(Fetch::Coming {
            schema,
            domain,
            coming,
        })
    }

    /// Queues a resident Field's readback behind the work submitted so far
    /// ([`Backend::download_later`]), so a later [`Runtime::materialize`] or
    /// ordered execution waits only up to this submission, not for device
    /// work submitted after it.
    pub fn prefetch(&mut self, handle: Handle) {
        if self.coming.len() > 64 {
            self.coming
                .retain(|held, _| self.host.domain(*held).is_ok());
        }
        if self.coming.contains_key(&handle) || self.host.data(handle).is_ok() {
            return;
        }
        let (Ok(Some(device)), Ok(domain), Ok(schema)) = (
            self.host.resident(handle),
            self.host.domain(handle),
            self.host.schema(handle),
        ) else {
            return;
        };
        let byte_len = schema.storage_words(domain.count()) * 4;
        if let Ok(coming) = self.backend.download_later(device, byte_len) {
            self.coming.insert(handle, (byte_len, coming));
        }
    }

    /// Retains another reference to a live Field without copying its storage
    /// or device residency.
    pub fn retain(&mut self, handle: Handle) -> Result<(), HostError> {
        self.host.retain(handle)
    }

    /// Releases one reference to a Field from the Host, dropping any queued
    /// readback when the final reference is released.
    pub fn release(&mut self, handle: Handle) -> Result<(), HostError> {
        if self.host.release_and_check(handle)? {
            self.coming.remove(&handle);
        }
        Ok(())
    }

    /// Brings a resident Field's words into Host memory and answers the
    /// bytes moved.
    fn bring_home(&mut self, handle: Handle) -> Result<u64, ExecutionError> {
        // Words kept in memory beside the device's need no trip.
        if self.host.data(handle).is_ok() {
            self.coming.remove(&handle);
            return Ok(0);
        }
        if let Some((byte_len, coming)) = self.coming.remove(&handle) {
            if self
                .host
                .resident(handle)
                .map_err(|e| ExecutionError::Abi(e.into()))?
                .is_none()
            {
                return Ok(0);
            }
            let words = coming.take().map_err(ExecutionError::Device)?;
            self.host
                .materialize(handle, words)
                .map_err(|e| ExecutionError::Abi(e.into()))?;
            self.placer.on_materialized(handle);
            return Ok(byte_len as u64);
        }
        let Some(device) = self
            .host
            .resident(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?
        else {
            return Ok(0);
        };
        let domain = self
            .host
            .domain(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?;
        // The memory as kept: packed when narrow.
        let byte_len = self
            .host
            .schema(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?
            .storage_words(domain.count())
            * 4;
        let words = self
            .backend
            .download(device, byte_len)
            .map_err(ExecutionError::Device)?;
        self.host
            .materialize(handle, words)
            .map_err(|e| ExecutionError::Abi(e.into()))?;
        self.placer.on_materialized(handle);
        Ok(byte_len as u64)
    }

    /// The image view of a Field of pixels, materialized if resident: an
    /// observation boundary, where device work is waited for.
    pub fn image(&mut self, handle: Handle) -> Result<Image, ExecutionError> {
        self.materialize(handle)?;
        self.host
            .image(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))
    }

    /// Mutable Host access, for interfaces that import and release resources.
    pub fn host_mut(&mut self) -> &mut Host {
        &mut self.host
    }

    /// Backend-prepares a compiled, validated module; `source` is kept for
    /// inspection.
    pub fn prepare_module(
        &self,
        module: Validated,
        source: &str,
    ) -> Result<Candidate, PrepareError> {
        self.granted(&module)?;
        prepare_on(
            self.backend.as_ref(),
            self.ordered.as_deref(),
            module,
            source.to_owned(),
            &self.progress,
            &self.prepared_cache,
        )
    }

    /// Telemetry for the content-addressed compiled pipeline cache keyed by
    /// semantic [`IrHash`].
    pub fn prepared_cache_stats(&self) -> PreparedCacheStats {
        self.prepared_cache.stats()
    }

    /// Looks up a published Kernel version whose semantic IR identity matches
    /// `hash`, if one is currently published in this runtime.
    pub fn kernel_by_hash(&self, hash: IrHash) -> Option<Arc<KernelVersion>> {
        self.kernels
            .values()
            .find(|v| v.semantic_hash() == Some(hash))
            .cloned()
    }

    /// Sets the capabilities a Kernel may be given, by whoever runs the
    /// session. A Kernel requiring more is refused at preparation, before any
    /// swap; a published one runs with only what is granted of what it
    /// requires.
    pub fn set_grants(&mut self, grants: Capabilities) {
        self.grants = grants;
    }

    /// The capabilities a Kernel may be given.
    pub fn grants(&self) -> &Capabilities {
        &self.grants
    }

    /// Whether every capability `module` requires is granted: checked first
    /// by preparation, and asked by callers before committing to a module.
    pub fn granted(&self, module: &Validated) -> Result<(), PrepareError> {
        granted_by(&self.grants, module)
    }

    /// What prepares modules as [`Runtime::prepare_module`] does, from any
    /// thread: this runtime's backends and grants, as they are now.
    pub fn preparer(&self) -> Preparer {
        Preparer {
            backend: Arc::clone(&self.backend),
            ordered: self.ordered.clone(),
            grants: self.grants,
            progress: self.progress.clone(),
            cache: self.prepared_cache.clone(),
        }
    }

    /// What preparing is doing, readable from any thread while it runs.
    pub fn progress(&self) -> Progress {
        self.progress.clone()
    }

    /// What a version runs with: what it requires, of what is granted.
    pub(crate) fn scope_grants(&self, version: &KernelVersion) -> Capabilities {
        version
            .manifest()
            .requires
            .iter()
            .filter(|capability| self.grants.contains(*capability))
            .collect()
    }

    /// The device's own time for the last execution, when the backend
    /// measured it (a GPU under a profile); else `None`.
    pub fn last_measured(&self) -> Option<std::time::Duration> {
        self.telemetry.last_measured
    }

    /// What measuring one node costs before the node does anything; see
    /// [`Backend::measurement_floor`].
    pub fn measurement_floor(&self) -> std::time::Duration {
        self.backend.measurement_floor()
    }

    /// The name of the backend a version executes on.
    pub fn executes_on(&self, version: &KernelVersion) -> &'static str {
        self.placement(version).backend
    }

    /// Where a version executes and, off the main backend, why: shown beside
    /// each node in a report.
    pub fn placement(&self, version: &KernelVersion) -> Placement {
        if let (Body::Kernel { prepared, .. }, Some(ordered), None) =
            (&version.body, &self.ordered, version.routed())
            && let Some(why) =
                self.placer
                    .building(self.backend.as_ref(), true, version, prepared.as_ref())
        {
            return Placement {
                backend: ordered.name(),
                routed: Some(Routed::new(why)),
            };
        }
        match (version.routed(), &self.ordered) {
            (Some(why), Some(ordered)) => Placement {
                backend: ordered.name(),
                routed: Some(Routed::new(Why::Declined {
                    main: self.backend.name(),
                    why: Arc::clone(why),
                })),
            },
            _ => Placement {
                backend: self.backend.name(),
                routed: None,
            },
        }
    }

    /// Whether a run of [`FEW_ELEMENTS`] or fewer that reads nothing the
    /// device made in its evaluation goes to the ordered backend: there is
    /// one beside a device, and sizing is on.
    pub fn routes_few(&self) -> bool {
        self.placer.small() != 0 && self.ordered.is_some() && self.backend.has_device()
    }

    /// Sets the most operations a run may take and go to the ordered
    /// backend (see [`DEFAULT_SMALL`]); zero keeps every run on the main one.
    pub fn set_small(&mut self, operations: u64) {
        self.placer.set_small(operations);
    }

    /// The operation budget below which pure Host-input runs route to the
    /// ordered backend ([`Runtime::set_small`]).
    pub fn small_budget(&self) -> u64 {
        self.placer.small()
    }

    /// Sets the Kernels whose runs go to the ordered backend while the
    /// main one has not finished them ([`Backend::finished`]), and to the
    /// main one from the run after it has: what a device's compiler still
    /// builds is shown from the processor meanwhile. Which backend runs one
    /// then depends on how long the compiler takes, so only Kernels whose
    /// outputs no state and no written file reads belong here.
    pub fn set_shown_while_building(&mut self, ids: BTreeSet<KernelId>) {
        self.placer.set_shown_while_building(ids);
    }

    /// Starts an evaluation: rotates previous device outputs into in-flight
    /// tracking and settles per-run spared budgets from the previous frame.
    pub fn begin_evaluation(&mut self) {
        self.placer.begin_evaluation();
        self.consumable = None;
        self.telemetry.consumed_base = false;
        self.backend.evaluation_begun();
        if let Some(ordered) = &self.ordered {
            ordered.evaluation_begun();
        }
    }

    /// Where the last execution ran, and why when off the main backend.
    pub fn last_placement(&self) -> Option<&Placement> {
        self.placer.last_placement()
    }

    /// Device-resident input bytes that kept the last `<= FEW_ELEMENTS` run on
    /// the device instead of routing it to the ordered backend; `0` otherwise.
    pub fn last_held_on_device(&self) -> u64 {
        self.telemetry.held_on_device
    }

    /// Whether the backend the last execution ran on writes the same words
    /// for the same run every time ([`Backend::repeats_exactly`]).
    pub fn last_repeats_exactly(&self) -> bool {
        let Some(placement) = self.placer.last_placement() else {
            return false;
        };
        let mut ran = std::iter::once(&self.backend)
            .chain(self.ordered.as_ref())
            .filter(|backend| backend.name() == placement.backend)
            .peekable();
        ran.peek().is_some() && ran.all(|backend| backend.repeats_exactly())
    }

    /// Total device-only bytes across `handles` that keep a run on the device
    /// under `max_promote_bytes` (enforced both per Field and across distinct
    /// promotable static Fields); `None` when every handle is off the device
    /// or promotable within the cap.
    pub fn device_inputs_bytes(
        &self,
        handles: impl IntoIterator<Item = Handle>,
        max_promote_bytes: u64,
    ) -> Option<u64> {
        self.placer
            .device_inputs_bytes(&self.host, &self.coming, handles, max_promote_bytes)
    }

    /// Maximum bytes of settled static device-only Fields a single
    /// `<= FEW_ELEMENTS` run may promote once into Host memory.
    pub fn static_promote_cap(&self) -> u64 {
        self.placer.static_promote_cap(&self.host)
    }

    /// The checks executions answered since the last call, in run order.
    /// Device runs are not waited for; a check reports failure when waited
    /// on. A caller that commits only after waiting on every check matches
    /// the reference's failures exactly.
    pub fn take_checks(&mut self) -> Vec<Box<dyn Check>> {
        std::mem::take(&mut self.telemetry.checks)
    }

    /// The bytes moved between Host memory and a device since the last call;
    /// taken around one node's run, its traffic.
    pub fn take_moved(&mut self) -> Moved {
        std::mem::take(&mut self.telemetry.moved)
    }

    /// Authorizes the next main-backend execution to move `handle`'s purely
    /// device-resident storage in place into its output Field instead of
    /// copying, provided `handle` has a single owner. Cleared automatically
    /// after the execution consumes it.
    pub fn set_consumable(&mut self, handle: Option<Handle>) {
        self.consumable = handle.filter(|&h| self.host.is_unique(h).unwrap_or(false));
    }

    /// Whether the last execution moved its authorized consumable input's
    /// device storage in place into its output Field.
    pub fn take_consumed_base(&mut self) -> bool {
        std::mem::take(&mut self.telemetry.consumed_base)
    }

    /// The ordered backend's name, when it is not the main one.
    pub fn ordered_backend_name(&self) -> Option<&'static str> {
        self.ordered.as_ref().map(|backend| backend.name())
    }

    /// Atomically publishes a candidate if `expect` matches the registry.
    /// Existing `Arc<KernelVersion>` holders keep their pinned version.
    pub fn publish(
        &mut self,
        candidate: Candidate,
        expect: Expect,
    ) -> Result<Arc<KernelVersion>, StaleCandidate> {
        self.expected(candidate.id(), expect)?;
        Ok(self.swap_in(candidate))
    }

    /// Publishes several candidates as one change: every expectation is
    /// checked before any swap, so all are published or none. For Kernels
    /// that must change together, such as two sides of one interface.
    pub fn publish_all(
        &mut self,
        candidates: Vec<(Candidate, Expect)>,
    ) -> Result<Vec<Arc<KernelVersion>>, StaleCandidate> {
        let mut seen = BTreeSet::new();
        for (candidate, expect) in &candidates {
            self.expected(candidate.id(), *expect)?;
            // One change publishes an id once.
            if !seen.insert(candidate.id().clone()) {
                return Err(StaleCandidate {
                    id: candidate.id().clone(),
                    expected: *expect,
                    actual: None,
                });
            }
        }
        Ok(candidates
            .into_iter()
            .map(|(candidate, _)| self.swap_in(candidate))
            .collect())
    }

    /// Restores exactly these versions and generations, or no version where
    /// an id had none: the undo of a [`Runtime::publish_all`] whose change
    /// was refused. An agent's expectation of what runs holds again.
    pub fn reinstate(&mut self, versions: Vec<(KernelId, Option<Arc<KernelVersion>>)>) {
        self.revision += 1;
        for (id, version) in versions {
            match version {
                Some(version) => {
                    self.kernels.insert(id, version);
                }
                None => {
                    self.kernels.remove(&id);
                }
            }
        }
    }

    /// Whether `expect` holds for `id` now and `id` is not a native
    /// operation.
    fn expected(&self, id: &KernelId, expect: Expect) -> Result<(), StaleCandidate> {
        let actual = self.kernels.get(id).map(|version| version.generation);
        let native = self.kernels.get(id).is_some_and(|v| v.native().is_some());
        let matches = match expect {
            Expect::Absent => actual.is_none(),
            Expect::Generation(generation) => actual == Some(generation),
            Expect::Any => true,
        };
        if native || !matches {
            return Err(StaleCandidate {
                id: id.clone(),
                expected: expect,
                actual,
            });
        }
        Ok(())
    }

    /// Swaps a checked candidate in as the id's next generation.
    fn swap_in(&mut self, candidate: Candidate) -> Arc<KernelVersion> {
        let id = candidate.id().clone();
        let generation = Generation(self.next_generation);
        self.next_generation += 1;
        let version = Arc::new(candidate.into_version(id.clone(), generation));
        self.kernels.insert(id, Arc::clone(&version));
        self.revision += 1;
        version
    }

    /// Prepares and publishes in one step, replacing any current version.
    /// `source` is kept for inspection.
    pub fn load(
        &mut self,
        module: Validated,
        source: &str,
    ) -> Result<Arc<KernelVersion>, LoadError> {
        let candidate = self
            .prepare_module(module, source)
            .map_err(LoadError::Prepare)?;
        self.publish(candidate, Expect::Any)
            .map_err(LoadError::Stale)
    }

    /// Registers a detached synthesized [`KernelVersion`] in the internal
    /// lookup table so graphs referencing its [`KernelId`] execute it natively
    /// without altering published [`Runtime::kernels`] or [`Runtime::revision`].
    pub fn register_synthesized(&mut self, version: Arc<KernelVersion>) {
        self.synthesized.insert(version.id().clone(), version);
    }

    /// The current version of a Kernel.
    pub fn kernel(&self, id: &KernelId) -> Option<Arc<KernelVersion>> {
        self.kernels
            .get(id)
            .or_else(|| self.synthesized.get(id))
            .cloned()
    }

    /// All current versions in id order.
    pub fn kernels(&self) -> impl Iterator<Item = &Arc<KernelVersion>> {
        self.kernels.values()
    }

    /// Removes a Kernel from the registry; pinned versions stay executable.
    /// A native operation stays and answers `None`.
    pub fn retire(&mut self, id: &KernelId) -> Option<Arc<KernelVersion>> {
        // A native operation is the Host's own and is never replaced.
        if self
            .kernels
            .get(id)
            .is_some_and(|version| version.native().is_some())
        {
            return None;
        }
        self.revision += 1;
        self.kernels.remove(id)
    }

    /// What every change to the published Kernels moves: the same revision,
    /// the same Kernels.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Executes one Kernel `repeat` times, each time reading input `input`
    /// from the previous time's output `output`: a node placed several times
    /// over its own output. The Fields between runs are made and released
    /// here, visible to nothing else.
    pub fn execute_repeated(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        repeat: u32,
        chain: (usize, usize),
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.consumable = None;
        self.telemetry.consumed_base = false;
        // A backend that runs every time itself keeps the Fields between.
        if let Body::Kernel {
            run,
            prepared,
            typical,
            ran_main,
            ..
        } = &version.body
            && version.routed().is_none()
            && self
                .placer
                .building(
                    self.backend.as_ref(),
                    self.ordered.is_some(),
                    version,
                    prepared.as_ref(),
                )
                .is_none()
        {
            let key = self.placer.run_key(version, invocation);
            let sized = self.placer.sized_off(
                &self.host,
                &self.coming,
                self.backend.has_device(),
                self.ordered.is_some(),
                &key,
                run,
                typical,
                invocation,
                false,
            );
            if sized.why.is_none() {
                self.placer.spare(&key, invocation, sized.spare);
                let granted = self.scope_grants(version);
                let backend = Arc::clone(&self.backend);
                let before = backend.uploaded();
                let answered = {
                    let mut scope = Scope::new(&mut self.host, granted);
                    backend.execute_repeated(
                        prepared.as_ref(),
                        run,
                        invocation,
                        &mut scope,
                        repeat,
                        chain,
                    )
                };
                self.telemetry.carried(backend.as_ref(), before);
                // The main backend could not build it as the runs needed it: they
                // are made one by one where it now goes.
                let left = matches!(answered, Some(Err(_)))
                    && self.ordered.is_some()
                    && version.leaves(backend.as_ref());
                if let Some(outputs) = answered.filter(|_| !left) {
                    self.telemetry.measured(backend.as_ref());
                    self.telemetry.held_on_device = sized.held_on_device;
                    if outputs.is_ok() {
                        ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.placer.set_last_placement(Placement {
                        backend: backend.name(),
                        routed: None,
                    });
                    let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                    self.placer.note_device_reads(&key, invocation);
                    self.placer.record_fresh(&outputs);
                    self.placer.made_by(key, invocation, &outputs, &self.host);
                    return Ok(outputs);
                }
            }
        }
        let (input, output) = chain;
        let mut invocation = invocation.clone();
        let mut held: Option<Vec<Handle>> = None;
        for _ in 0..repeat.max(1) {
            let outputs = match self.execute(version, &invocation) {
                Ok(outputs) => outputs,
                Err(error) => {
                    for handle in held.into_iter().flatten() {
                        let _ = self.host.release(handle);
                    }
                    return Err(error);
                }
            };
            invocation.inputs[input] = outputs[output];
            // The previous output has one reader, so it goes once read.
            if let Some(gone) = held.replace(outputs) {
                for handle in gone {
                    let _ = self.host.release(handle);
                }
            }
        }
        Ok(held.expect("a run of at least one"))
    }

    /// Whether `version` can execute on the main backend as a GPU-driven
    /// indirect scatter driven by a device-resident count (zero GPU->CPU readback).
    pub fn supports_indirect_scatter(&self, version: &KernelVersion, bounded: bool) -> bool {
        let Body::Kernel { run, prepared, .. } = &version.body else {
            return false;
        };
        version.routed().is_none()
            && self
                .placer
                .building(
                    self.backend.as_ref(),
                    self.ordered.is_some(),
                    version,
                    prepared.as_ref(),
                )
                .is_none()
            && self
                .backend
                .supports_indirect_scatter(prepared.as_ref(), run, bounded)
    }

    /// Executes a `Mode::Scatter` whose 1D execution count stays on the device
    /// (`indirect`), avoiding a GPU->CPU readback stall. Returns `None` if the
    /// backend declines indirect dispatch for this call.
    pub fn execute_indirect_scatter(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        indirect: IndirectCount,
    ) -> Option<Result<Vec<Handle>, ExecutionError>> {
        let Body::Kernel {
            run,
            prepared,
            ran_main,
            ..
        } = &version.body
        else {
            return None;
        };
        if version.routed().is_some()
            || self
                .placer
                .building(
                    self.backend.as_ref(),
                    self.ordered.is_some(),
                    version,
                    prepared.as_ref(),
                )
                .is_some()
        {
            return None;
        }
        let granted = self.scope_grants(version);
        self.telemetry.last_measured = None;
        self.telemetry.held_on_device = 0;
        self.telemetry.consumed_base = false;
        let consumable = self
            .consumable
            .take()
            .filter(|&h| self.host.is_unique(h).unwrap_or(false));
        let backend = Arc::clone(&self.backend);
        let before = backend.uploaded();
        let (answered, consumed) = {
            let mut scope = Scope::with_consumable(&mut self.host, granted, consumable);
            let answered = backend.execute_indirect_scatter(
                prepared.as_ref(),
                run,
                invocation,
                &mut scope,
                indirect,
            );
            (answered, scope.was_consumed())
        };
        self.telemetry.consumed_base = consumed;
        let Some(answered) = answered else {
            if !consumed {
                self.consumable = consumable;
            }
            return None;
        };
        self.telemetry.carried(backend.as_ref(), before);
        self.telemetry.measured(backend.as_ref());
        let outputs = answered.map(|(outputs, check)| {
            self.telemetry.checks.extend(check);
            outputs
        });
        if outputs.is_ok() {
            ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.placer.set_last_placement(Placement {
            backend: backend.name(),
            routed: None,
        });
        let key = self.placer.run_key(version, invocation);
        let result = held_to(version.manifest(), &mut self.host, outputs);
        if let Ok(ref handles) = result {
            self.placer.note_device_reads(&key, invocation);
            self.placer.record_fresh(handles);
            self.placer.made_by(key, invocation, handles, &self.host);
        }
        Some(result)
    }

    /// Executes a pinned version, with the Host scoped to exactly the
    /// capabilities the manifest declares.
    pub fn execute(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.execute_inner(version, invocation, false)
    }

    /// Executes like [`Runtime::execute`], hinting that a downstream operation
    /// must read the output in Host memory, so modest pure host-input producers
    /// prefer the ordered (CPU/JIT) backend over a GPU round-trip.
    pub fn execute_for_host(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.execute_inner(version, invocation, true)
    }

    fn execute_inner(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        prefer_host: bool,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let granted = self.scope_grants(version);
        // Cleared per execution: a backend that does not measure this one
        // answers `None`.
        self.telemetry.last_measured = None;
        self.telemetry.held_on_device = 0;
        self.telemetry.consumed_base = false;
        let consumable = self
            .consumable
            .take()
            .filter(|&h| self.host.is_unique(h).unwrap_or(false));
        match &version.body {
            Body::Kernel {
                run,
                prepared,
                typical,
                ran_main,
                ..
            } => {
                let key = self.placer.run_key(version, invocation);
                // The ordered backend, when the main one left the Kernel to
                // it or the run is small enough; the main one otherwise.
                let mut held_on_device = 0u64;
                let sized = match version.routed() {
                    Some(_) => None,
                    None => match self.placer.building(
                        self.backend.as_ref(),
                        self.ordered.is_some(),
                        version,
                        prepared.as_ref(),
                    ) {
                        Some(why) => Some(why),
                        None => {
                            let decided = self.placer.sized_off(
                                &self.host,
                                &self.coming,
                                self.backend.has_device(),
                                self.ordered.is_some(),
                                &key,
                                run,
                                typical,
                                invocation,
                                prefer_host,
                            );
                            self.placer.spare(&key, invocation, decided.spare);
                            held_on_device = decided.held_on_device;
                            decided.why
                        }
                    },
                };
                let off: Option<(Arc<dyn Backend>, &dyn Prepared, Why)> =
                    match (&self.ordered, version.routed(), sized) {
                        (Some(ordered), Some(why), _) => version
                            .on_ordered_cached(ordered.as_ref(), Some(&self.prepared_cache))
                            .map(|on| {
                                (
                                    Arc::clone(ordered),
                                    on,
                                    Why::Declined {
                                        main: self.backend.name(),
                                        why: Arc::clone(why),
                                    },
                                )
                            }),
                        (Some(ordered), None, Some(why)) => version
                            .on_ordered_cached(ordered.as_ref(), Some(&self.prepared_cache))
                            .map(|on| (Arc::clone(ordered), on, why)),
                        _ => None,
                    };
                if off.is_none() {
                    self.telemetry.held_on_device = held_on_device;
                }
                let host_forced = prefer_host
                    || matches!(
                        off.as_ref().map(|(_, _, why)| why),
                        Some(
                            Why::Declined { .. }
                                | Why::Building { .. }
                                | Why::Few { long: true, .. }
                        )
                    );
                if off.is_some() {
                    // The ordered backend reads Host memory, so resident
                    // Fields come back first.
                    for handle in &invocation.inputs {
                        let brought = self.bring_home(*handle)?;
                        self.telemetry.moved.downloaded += brought;
                    }
                }
                let (backend, prepared, placement) = match off {
                    Some((backend, on, why)) => {
                        let name = backend.name();
                        (
                            backend,
                            on,
                            Placement {
                                backend: name,
                                routed: Some(Routed::new(why)),
                            },
                        )
                    }
                    None => (
                        Arc::clone(&self.backend),
                        prepared.as_ref(),
                        Placement {
                            backend: self.backend.name(),
                            routed: None,
                        },
                    ),
                };
                let before = backend.uploaded();
                let main_consumable = placement.routed.is_none().then_some(consumable).flatten();
                let (outputs, consumed) = {
                    let mut scope =
                        Scope::with_consumable(&mut self.host, granted, main_consumable);
                    let outputs = backend.execute_checked(prepared, run, invocation, &mut scope);
                    (outputs, scope.was_consumed())
                };
                self.telemetry.consumed_base = consumed;
                self.telemetry.carried(backend.as_ref(), before);
                self.telemetry.measured(backend.as_ref());
                let outputs = outputs.map(|(outputs, check)| {
                    self.telemetry.checks.extend(check);
                    outputs
                });
                let main = placement.routed.is_none();
                if main {
                    // The main backend could not build it as this run needed
                    // it: the run is made again where it now goes.
                    if outputs.is_err()
                        && self.ordered.is_some()
                        && version.leaves(self.backend.as_ref())
                    {
                        return self.execute_inner(version, invocation, prefer_host);
                    }
                    if outputs.is_ok() {
                        ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                self.placer.set_last_placement(placement);
                let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                if main {
                    self.placer.note_device_reads(&key, invocation);
                    self.placer.record_fresh(&outputs);
                } else {
                    if host_forced {
                        self.placer.note_host_needs(&key, invocation);
                    }
                    self.placer
                        .record_ordered(&key, invocation, &outputs, &self.host);
                }
                self.placer.made_by(key, invocation, &outputs, &self.host);
                Ok(outputs)
            }
            Body::Native(op) => {
                // Redeem any already-queued async prefetch for native inputs
                // this backend reads in Host memory so execution avoids a
                // redundant synchronous download.
                for &slot in self.backend.native_host_inputs(*op) {
                    if let Some(&handle) = invocation.inputs.get(slot)
                        && self.coming.contains_key(&handle)
                    {
                        let brought = self.bring_home(handle)?;
                        self.telemetry.moved.downloaded += brought;
                    }
                }
                self.placer.set_last_placement(Placement {
                    backend: self.backend.name(),
                    routed: None,
                });
                let backend = Arc::clone(&self.backend);
                let before = backend.uploaded();
                let outputs = {
                    let mut scope = Scope::new(&mut self.host, granted);
                    backend.execute_native(*op, invocation, &mut scope)
                };
                self.telemetry.carried(backend.as_ref(), before);
                self.telemetry.measured(backend.as_ref());
                let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                self.placer.record_fresh(&outputs);
                Ok(outputs)
            }
        }
    }
}

/// What a backend handed back, held to the manifest: one Field per
/// declared output, in order. Another count is a broken contract: what
/// it made is released and the execution fails.
pub(crate) fn held_to(
    manifest: &Manifest,
    host: &mut Host,
    outputs: Result<Vec<Handle>, ExecutionError>,
) -> Result<Vec<Handle>, ExecutionError> {
    let outputs = outputs?;
    if outputs.len() == manifest.outputs.len() {
        return Ok(outputs);
    }
    for handle in &outputs {
        let _ = host.release(*handle);
    }
    Err(ExecutionError::Device(format!(
        "the backend gave {} Field(s) for `{}`, which declares {} output(s)",
        outputs.len(),
        manifest.id,
        manifest.outputs.len()
    )))
}
