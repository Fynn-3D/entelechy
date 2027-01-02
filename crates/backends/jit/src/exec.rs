//! Multi-threaded execution drivers for compiled JIT and AOT Kernels.
//!
//! Prepares read-only [`View`] descriptors and [`Ctx`] execution templates,
//! dispatches `Map`, `Group`, `Scan`, `Reduce`, `Prefix`, and `Scatter` modes
//! across the resident work-stealing thread pool, and commits dirty pages back
//! to the Host scope.

use entelechy_abi::{Domain, Handle, Invocation, Scope};
use entelechy_ir::{Combine, Validated};
use entelechy_rules::{ArithmeticError, ExecutionError, NativeOp};

use crate::{Changed, Ctx, Entry, Init, Merge, ScanEntry, SimdEntry, View, failure, pool};

/// Executes a Host-provided native operation (`native.rasterize`, `native.trace`,
/// `native.cover`, `native.veil`), shared by both [`crate::JitBackend`] and [`crate::aot::AotBackend`].
pub(crate) fn execute_native_op(
    op: NativeOp,
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    match op {
        NativeOp::Rasterize => entelechy_rules::raster::rasterize(invocation, scope),
        NativeOp::RasterizeCutout => entelechy_rules::raster::rasterize_cutout(invocation, scope),
        NativeOp::Cover => entelechy_rules::raster::cover(invocation, scope),
        NativeOp::RasterizeCanvas => entelechy_rules::raster::rasterize_canvas(invocation, scope),
        NativeOp::RasterizeCutoutCanvas => {
            entelechy_rules::raster::rasterize_cutout_canvas(invocation, scope)
        }
        NativeOp::Trace => entelechy_rules::trace::trace(invocation, scope),
        NativeOp::TraceInstances => entelechy_rules::trace::trace_instances(invocation, scope),
        NativeOp::Veil => entelechy_rules::veil::veil(invocation, scope),
        NativeOp::VeilTextured => entelechy_rules::veil::veil_textured(invocation, scope),
    }
}

const INLINE_VIEWS: usize = 8;
const INLINE_PARAMS: usize = 32;

const EMPTY_VIEW: View = View {
    words: std::ptr::null(),
    width: 0,
    height: 0,
    depth: 0,
    count: 0,
    stride: 0,
    bytes: 0,
    len: 0,
    schema: std::ptr::null(),
    changed: std::ptr::null_mut(),
    changed_bits: std::ptr::null_mut(),
    pyramid: std::ptr::null(),
    shape: 0,
};

#[allow(clippy::large_enum_variant)]
enum InlineViews {
    Inline([View; INLINE_VIEWS]),
    Heap(Vec<View>),
}

impl InlineViews {
    fn as_ptr(&self) -> *const View {
        match self {
            Self::Inline(buf) => buf.as_ptr(),
            Self::Heap(v) => v.as_ptr(),
        }
    }
}

enum InlineParams {
    Inline([u32; INLINE_PARAMS]),
    Heap(Vec<u32>),
}

impl InlineParams {
    fn as_ptr(&self) -> *const u32 {
        match self {
            Self::Inline(buf) => buf.as_ptr(),
            Self::Heap(v) => v.as_ptr(),
        }
    }
}

/// Read-only data the threads' contexts point into, and the context
/// fields they start from. Kept stationary on the caller's stack while
/// worker threads read through pointers returned by [`Shared::fresh_ctx`].
#[allow(dead_code)]
pub(crate) struct Shared {
    views: InlineViews,
    params: InlineParams,
    /// The memories' working copies and what the run changed of them, by
    /// input index; views point here. Boxed so a view's pointer stays good.
    #[allow(clippy::type_complexity)]
    memories: Vec<(usize, Vec<u32>, Box<Changed>)>,
    /// The layouts of the inputs kept narrow; the views point at them. The
    /// vector holds room for every narrow input from the start, so it never
    /// moves what it holds.
    schemas: Vec<entelechy_abi::Schema>,
    template: Ctx,
    /// The loop iterations an element may run, for naming a failure.
    pub(crate) budget: u32,
    /// The run's total, stored inline to avoid per-invocation heap allocation.
    pub(crate) run: entelechy_rules::Run,
    /// The run's hold beyond its Fields against the Host's room, stored inline.
    pub(crate) held: entelechy_rules::Held,
    /// Per-thread mutable scratch size required by WebAssembly compiled code.
    #[cfg(target_arch = "wasm32")]
    scratch_bytes: usize,
}

impl Shared {
    /// A context for a thread's run bound to this stationary [`Shared`]:
    /// nothing failed, nothing counted, nothing emitted.
    #[inline]
    fn fresh_ctx(&self) -> Ctx {
        let t = &self.template;
        Ctx {
            views: self.views.as_ptr(),
            params: self.params.as_ptr(),
            clock: t.clock,
            time: t.time,
            rate: t.rate,
            queued: t.queued,
            pointer: t.pointer,
            wheel: t.wheel,
            sticks: t.sticks,
            pads: t.pads,
            window: t.window,
            scale: t.scale,
            buttons: t.buttons,
            keys: t.keys,
            typed: t.typed,
            width: t.width,
            height: t.height,
            depth: t.depth,
            error: 0,
            work: 0,
            looked: 0,
            run_blocks: self.run.blocks(),
            run_limit: self.run.limit(),
            left: 0,
            error_at: 0,
            emitted: std::ptr::null_mut(),
            held: &self.held,
            #[cfg(target_arch = "wasm32")]
            scratch: std::ptr::null_mut(),
        }
    }
}

// The views point into the scope's Fields, borrowed for the run, and the
// params are this run's; both are read-only.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// Precomputes which input ports `module` samples with explicit `lod` or
/// `grad`, so `shared()` checks each input in O(1) without walking the IR.
pub(crate) fn collect_mipmapped_inputs(module: &Validated) -> Box<[bool]> {
    let mut flags = vec![false; module.manifest.inputs.len()];
    if flags.is_empty() {
        return flags.into_boxed_slice();
    }
    fn walk(body: &[entelechy_ir::Instruction], flags: &mut [bool]) {
        for instr in body {
            if let entelechy_ir::Op::AtFiltered {
                input,
                lod: Some(_),
                ..
            }
            | entelechy_ir::Op::AtFiltered {
                input,
                grad: Some(_),
                ..
            } = instr.op
                && let Some(slot) = flags.get_mut(input as usize)
            {
                *slot = true;
            }
            for block in instr.op.blocks() {
                walk(&block.body, flags);
            }
        }
    }
    for func in module
        .functions
        .iter()
        .chain([&module.entry])
        .chain(module.merge.iter())
        .chain(module.init.iter())
    {
        walk(&func.body, &mut flags);
    }
    flags.into_boxed_slice()
}

/// The inputs' views and their context for a run over `domain`. Named
/// memories get working copies the views point at, so steps read their
/// own writes and the inputs stay intact.
fn shared(
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    domain: Domain,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
) -> Result<Shared, ExecutionError> {
    let input_count = invocation.inputs.len();
    let mut views_inline = [EMPTY_VIEW; INLINE_VIEWS];
    let mut views_heap = if input_count > INLINE_VIEWS {
        Vec::with_capacity(input_count)
    } else {
        Vec::new()
    };
    let mut memories = Vec::new();
    let mut schemas = Vec::new();
    let mut narrow_indices: Vec<usize> = Vec::new();
    for (index, handle) in invocation.inputs.iter().enumerate() {
        let port = &module.manifest.inputs[index];
        let extent = scope.size(*handle)?;
        let layout = scope.schema(*handle)?;
        let stride = layout.value_words() as u32;
        let bytes = layout.element_bytes() as u32;
        let (words, len, changed, changed_bits, pyramid) =
            if module.manifest.memories.contains(&port.name) {
                // A working copy the steps write: the bound Field stays as it is.
                let mut copy = scope.working(*handle)?;
                let len = copy.len();
                let pointer = copy.as_mut_ptr();
                let num_pages = len.div_ceil(entelechy_abi::PAGE_WORDS);
                let page_bits = vec![0u64; num_pages.div_ceil(64)];
                let mut changed = Box::new(Changed {
                    pages: entelechy_abi::Pages::new(),
                    page_bits,
                    known: true,
                });
                let changed_bits = if !changed.page_bits.is_empty() {
                    changed.page_bits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let changed_at: *mut Changed = &mut *changed;
                memories.push((index, copy, changed));
                (
                    pointer.cast_const(),
                    len,
                    changed_at,
                    changed_bits,
                    std::ptr::null(),
                )
            } else {
                let pyramid_ptr = if mipmapped_inputs.get(index).copied().unwrap_or(false) {
                    scope
                        .field_data(*handle)?
                        .mip_pyramid()
                        .map_or(std::ptr::null(), |p| p as *const entelechy_abi::MipPyramid)
                } else {
                    std::ptr::null()
                };
                let words = scope.storage(*handle)?;
                (
                    words.as_ptr(),
                    words.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    pyramid_ptr,
                )
            };
        let shape = match extent.shape() {
            entelechy_abi::Shape::Rows => 0,
            entelechy_abi::Shape::Grid => 1,
            entelechy_abi::Shape::Volume => 2,
        };
        if !layout.is_wide() {
            schemas.push(layout);
            narrow_indices.push(index);
        }
        let width = extent.width();
        let height = extent.height();
        let depth = extent.depth();
        let view = View {
            words,
            width,
            height,
            depth,
            count: width.wrapping_mul(height).wrapping_mul(depth),
            stride,
            bytes,
            len,
            schema: std::ptr::null(),
            changed,
            changed_bits,
            pyramid,
            shape,
        };
        if input_count <= INLINE_VIEWS {
            views_inline[index] = view;
        } else {
            views_heap.push(view);
        }
    }
    // Fix up narrow-schema pointers once `schemas` has reached its final address.
    for (slot, &view_idx) in narrow_indices.iter().enumerate() {
        let ptr: *const entelechy_abi::Schema = &schemas[slot];
        if input_count <= INLINE_VIEWS {
            views_inline[view_idx].schema = ptr;
        } else {
            views_heap[view_idx].schema = ptr;
        }
    }
    let views = if input_count <= INLINE_VIEWS {
        InlineViews::Inline(views_inline)
    } else {
        InlineViews::Heap(views_heap)
    };
    let mut param_inline = [0u32; INLINE_PARAMS];
    let mut param_len = 0usize;
    let mut param_heap: Option<Vec<u32>> = None;
    for value in &invocation.params {
        if let Some(vec) = &mut param_heap {
            value.push_words(vec);
            continue;
        }
        let mut tmp = [0u32; 16];
        let mut tmp_vec;
        let words: &[u32] = match value {
            entelechy_abi::Value::Float(f) => {
                tmp[0] = f.to_bits();
                &tmp[..1]
            }
            entelechy_abi::Value::Int(i) => {
                tmp[0] = *i as u32;
                &tmp[..1]
            }
            entelechy_abi::Value::Bool(b) => {
                tmp[0] = u32::from(*b);
                &tmp[..1]
            }
            entelechy_abi::Value::Vec2(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                &tmp[..2]
            }
            entelechy_abi::Value::Vec3(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                tmp[2] = a[2].to_bits();
                &tmp[..3]
            }
            entelechy_abi::Value::Vec4(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                tmp[2] = a[2].to_bits();
                tmp[3] = a[3].to_bits();
                &tmp[..4]
            }
            entelechy_abi::Value::IVec2(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                &tmp[..2]
            }
            entelechy_abi::Value::IVec3(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                tmp[2] = a[2] as u32;
                &tmp[..3]
            }
            entelechy_abi::Value::IVec4(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                tmp[2] = a[2] as u32;
                tmp[3] = a[3] as u32;
                &tmp[..4]
            }
            _ => {
                tmp_vec = Vec::with_capacity(16);
                value.push_words(&mut tmp_vec);
                tmp_vec.as_slice()
            }
        };
        if param_len + words.len() <= INLINE_PARAMS {
            param_inline[param_len..param_len + words.len()].copy_from_slice(words);
            param_len += words.len();
        } else {
            let mut vec = Vec::with_capacity(param_len + words.len() + 16);
            vec.extend_from_slice(&param_inline[..param_len]);
            vec.extend_from_slice(words);
            param_heap = Some(vec);
        }
    }
    let params = match param_heap {
        Some(v) => InlineParams::Heap(v),
        None => InlineParams::Inline(param_inline),
    };
    let input = &invocation.context.input;
    let run = entelechy_rules::Run::new(scope.work());
    let held = entelechy_rules::Held::new(scope.room());
    // Pointer fields (`views`, `params`, `run_blocks`, `held`) are bound in
    // `Shared::fresh_ctx` once `Shared` sits stationary on the caller's stack.
    let template = Ctx {
        views: std::ptr::null(),
        params: std::ptr::null(),
        clock: invocation.context.time,
        time: invocation.context.float_time(),
        rate: invocation.context.rate,
        queued: invocation.context.queued.min(i32::MAX as u32),
        pointer: input.pointer,
        wheel: input.wheel,
        sticks: input.sticks,
        pads: input.pads,
        window: invocation.context.window,
        scale: invocation.context.scale,
        buttons: input.button_bits(),
        keys: input.key_words(),
        typed: input.typed_words(),
        width: domain.width(),
        height: domain.height(),
        depth: domain.depth(),
        error: 0,
        work: 0,
        looked: 0,
        run_blocks: std::ptr::null(),
        run_limit: run.limit(),
        left: 0,
        error_at: 0,
        emitted: std::ptr::null_mut(),
        held: std::ptr::null(),
        #[cfg(target_arch = "wasm32")]
        scratch: std::ptr::null_mut(),
    };
    Ok(Shared {
        views,
        params,
        memories,
        schemas,
        template,
        budget: module.manifest.budget,
        run,
        held,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    })
}

/// Runs the entry over every element of `domain` and returns `stride`
/// words per element, in element order (rows of every layer in turn).
fn compute(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
) -> Result<Vec<u32>, ExecutionError> {
    let mut results = vec![0u32; domain.count() * stride];
    compute_map_into(entry, entry_simd, shared, domain, stride, &mut results)?;
    Ok(results)
}

/// The same, with a scatter's emitted pairs as [`Emitted`] runs, in
/// order.
fn compute_emitting(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
) -> Result<(Vec<u32>, Vec<Emitted>), ExecutionError> {
    let mut results = vec![0u32; domain.count() * stride];
    let emitted = compute_into(entry, entry_simd, shared, domain, stride, &mut results)?;
    Ok((results, emitted))
}

/// A run of elements' first element, the element after its last, and
/// the pairs its elements emitted, each after the element it came from.
type Emitted = (usize, usize, Pieces);

/// Records of words kept in blocks of a bounded size, each record whole
/// in one block: what a scatter's elements emit, however many, kept
/// without being copied as it grows or held in one piece.
#[derive(Default)]
pub(crate) struct Pieces {
    blocks: Vec<Vec<u32>>,
    words: usize,
}

impl Pieces {
    /// The words a block is made for.
    const BLOCK: usize = 1 << 16;

    /// Keeps a record: `first`, then `rest`.
    pub(crate) fn push(&mut self, first: u32, rest: &[u32]) {
        let n = rest.len() + 1;
        if self
            .blocks
            .last()
            .is_none_or(|block| block.capacity() - block.len() < n)
        {
            self.blocks.push(Vec::with_capacity(Self::BLOCK.max(n)));
        }
        let block = self.blocks.last_mut().expect("a block with room");
        block.push(first);
        block.extend_from_slice(rest);
        self.words += n;
    }

    /// The words kept.
    fn len(&self) -> usize {
        self.words
    }

    /// The records in order, each `n` words.
    fn records(&self, n: usize) -> impl Iterator<Item = &[u32]> {
        self.blocks
            .iter()
            .flat_map(move |block| block.chunks_exact(n))
    }
}

/// Allocates a thread-local 16-byte-aligned scratch buffer and binds it to
/// `ctx.scratch` for the duration of a worker's execution on WebAssembly.
#[cfg(target_arch = "wasm32")]
fn bind_wasm_scratch(ctx: &mut Ctx, bytes: usize) -> Vec<u128> {
    let mut buf = vec![0u128; bytes.div_ceil(16).max(1)];
    ctx.scratch = buf.as_mut_ptr().cast::<u8>();
    buf
}

/// The place of element `element` in `domain`, `x` fastest; past the end
/// the place whose linear index is that element.
fn place(element: usize, domain: Domain) -> (u32, u32, u32) {
    let width = (domain.width() as usize).max(1);
    let height = (domain.height() as usize).max(1);
    let row = element / width;
    (
        (element % width) as u32,
        (row % height) as u32,
        (row / height) as u32,
    )
}

/// A group Kernel's elements into `results`, `strides` words an output,
/// a group of `size` at a time, its entry running the group's lanes
/// ([`entelechy_ir::lanes`]) and giving each output's array of lanes. A
/// group past the domain's end runs whole; its lanes past the end write
/// nothing. A failure names the element the entry wrote.
fn compute_group_into(
    entry: Entry,
    shared: &Shared,
    domain: Domain,
    strides: &[usize],
    size: usize,
    results: &mut [u32],
) -> Result<(), ExecutionError> {
    let stride: usize = strides.iter().sum();
    let count = domain.count();
    let groups = count.div_ceil(size);
    let threads = pool::jit_workers(count, 512);
    let per_thread = groups.div_ceil(threads).max(1);
    let run_groups = |first: usize, chunk: &mut [u32]| -> Result<(), ExecutionError> {
        let mut ctx = shared.fresh_ctx();
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let mut lanes = vec![0u32; size * stride.max(1)];
        let group_words = size * stride.max(1);
        for (offset, at) in (0..chunk.len()).step_by(group_words).enumerate() {
            let (x, y, z) = place((first + offset) * size, domain);
            // The entry writes each output's array of lanes at `lanes`,
            // reads the inputs through the views, and writes nothing else.
            unsafe { entry(&mut ctx, x, y, z, 1, lanes.as_mut_ptr()) };
            if ctx.error != 0 {
                let (x, y, z) = place(ctx.error_at as usize, domain);
                return Err(failure::failure(
                    ctx.error,
                    x,
                    z * domain.height() + y,
                    shared,
                ));
            }
            lay_lanes(&lanes, strides, size, &mut chunk[at..]);
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
        }
        hand_left(&mut ctx, shared, 1)
    };
    let chunk_len = per_thread * size * stride.max(1);
    if threads == 1 || stride == 0 {
        return run_groups(0, results);
    }
    let outcomes: Vec<Result<(), ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_groups(index * per_thread, chunk)
        });
    outcomes.into_iter().collect()
}

/// A group's outputs, each its array of lanes one after another in
/// `lanes`, laid element after element into `out`, as far as it reaches.
fn lay_lanes(lanes: &[u32], strides: &[usize], size: usize, out: &mut [u32]) {
    let stride: usize = strides.iter().sum();
    if let [_] = strides {
        let n = out.len().min(lanes.len());
        out[..n].copy_from_slice(&lanes[..n]);
        return;
    }
    let mut base = 0;
    let mut within = 0;
    for words in strides {
        for lane in 0..size {
            let to = lane * stride + within;
            if to + words > out.len() {
                break;
            }
            let from = base + lane * words;
            out[to..to + words].copy_from_slice(&lanes[from..from + words]);
        }
        base += size * words;
        within += words;
    }
}

/// Fast zero-alloc map execution into caller-owned output words with L1-cache-
/// aware 2D strip tiling and 4-wide SPMD SIMD dispatch.
fn compute_map_into(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
    results: &mut [u32],
) -> Result<(), ExecutionError> {
    let width = domain.width() as usize;
    let height = domain.height();
    let rows = height as usize * domain.depth() as usize;
    let element_count = width * rows;
    let threads = pool::jit_workers(element_count, 512);
    let run_elements = |first: usize, chunk: &mut [u32]| -> Result<(), ExecutionError> {
        let mut ctx = shared.fresh_ctx();
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let elements = chunk.len() / stride.max(1);
        let mut done = 0usize;
        while done < elements {
            let element = first + done;
            let x = (element % width.max(1)) as u32;
            let row = (element / width.max(1)) as u32;
            let (y, z) = (row % height, row / height);
            let run = (width.max(1) - x as usize).min(elements - done);
            let mut simd_done = 0usize;
            if let Some(simd_fn) = entry_simd
                && run >= 4
            {
                simd_done = unsafe {
                    simd_fn(
                        &mut ctx,
                        x,
                        y,
                        z,
                        run as u32,
                        chunk[done * stride.max(1)..].as_mut_ptr(),
                    )
                } as usize;
            }
            if simd_done < run {
                unsafe {
                    entry(
                        &mut ctx,
                        x + simd_done as u32,
                        y,
                        z,
                        (run - simd_done) as u32,
                        chunk[(done + simd_done) * stride.max(1)..].as_mut_ptr(),
                    )
                };
                if ctx.error != 0 {
                    return Err(failure::failure(
                        ctx.error,
                        ctx.error_at,
                        z * height + y,
                        shared,
                    ));
                }
            }
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
            done += run;
        }
        hand_left(&mut ctx, shared, 1)
    };
    if threads == 1 || stride == 0 {
        return run_elements(0, results);
    }
    // Target ~48 KiB per 2D horizontal strip tile (rounded up to whole rows)
    // so 3-row stencil windows stay L1D-warm with clean row alignment and no
    // tiny uneven tail strips.
    let target_l1_elems = (48 * 1024) / (stride * 4).max(4);
    let min_tasks = (threads * 4).min(element_count.div_ceil(256)).max(threads);
    let mut per_task = element_count
        .div_ceil(min_tasks)
        .min(target_l1_elems.max(256))
        .max(1);
    if width > 0 && rows > 1 && per_task >= width {
        per_task = per_task.div_ceil(width) * width;
    } else {
        per_task = per_task.next_multiple_of(4);
    }
    let chunk_len = per_task * stride;
    let outcomes: Vec<Result<(), ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_elements(index * per_task, chunk)
        });
    outcomes.into_iter().collect()
}

/// The same, into words the caller owns, such as a new Field's.
fn compute_into(
    entry: Entry,
    entry_simd: Option<SimdEntry>,
    shared: &Shared,
    domain: Domain,
    stride: usize,
    results: &mut [u32],
) -> Result<Vec<Emitted>, ExecutionError> {
    let width = domain.width() as usize;
    let height = domain.height();
    let rows = height as usize * domain.depth() as usize;
    let element_count = width * rows;
    // Split by elements using the resident work-stealing pool with fine-grained
    // chunks so uneven workloads (raymarching sky vs geometry) balance evenly.
    let threads = pool::jit_workers(element_count, 512);
    // One call per run of elements sharing a row.
    let run_elements = |first: usize, chunk: &mut [u32]| -> Result<Emitted, ExecutionError> {
        let mut ctx = shared.fresh_ctx();
        #[cfg(target_arch = "wasm32")]
        let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
        let mut emitted = Pieces::default();
        ctx.emitted = &mut emitted;
        let elements = chunk.len() / stride.max(1);
        let mut done = 0usize;
        while done < elements {
            let element = first + done;
            let x = (element % width.max(1)) as u32;
            let row = (element / width.max(1)) as u32;
            let (y, z) = (row % height, row / height);
            let run = (width.max(1) - x as usize).min(elements - done);
            let mut simd_done = 0usize;
            if let Some(simd_fn) = entry_simd
                && run >= 4
            {
                simd_done = unsafe {
                    simd_fn(
                        &mut ctx,
                        x,
                        y,
                        z,
                        run as u32,
                        chunk[done * stride.max(1)..].as_mut_ptr(),
                    )
                } as usize;
            }
            if simd_done < run {
                // The entry writes exactly `stride` words an element at
                // `out`, element after element, reads the inputs through the
                // views, and writes nothing else.
                unsafe {
                    entry(
                        &mut ctx,
                        x + simd_done as u32,
                        y,
                        z,
                        (run - simd_done) as u32,
                        chunk[(done + simd_done) * stride.max(1)..].as_mut_ptr(),
                    )
                };
                if ctx.error != 0 {
                    return Err(failure::failure(
                        ctx.error,
                        ctx.error_at,
                        z * height + y,
                        shared,
                    ));
                }
            }
            hand_left(&mut ctx, shared, entelechy_rules::Run::LEFT_HANDED)?;
            done += run;
        }
        hand_left(&mut ctx, shared, 1)?;
        Ok((first, first + elements, emitted))
    };
    if threads == 1 || stride == 0 {
        return Ok(vec![run_elements(0, results)?]);
    }
    let tasks = (threads * 4).min(element_count.div_ceil(256)).max(threads);
    let mut per_task = element_count.div_ceil(tasks).max(1);
    if width > 0 && rows > 1 && per_task >= width {
        per_task = per_task.div_ceil(width) * width;
    } else {
        per_task = per_task.next_multiple_of(4);
    }
    let chunk_len = per_task * stride;
    let outcomes: Vec<Result<Emitted, ExecutionError>> =
        pool::parallel_chunks_mut(results, chunk_len, threads, |index, chunk| {
            run_elements(index * per_task, chunk)
        });
    outcomes.into_iter().collect()
}

/// A map: the entry over the invocation's domain, its words split into
/// the outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    entry: usize,
    entry_simd: Option<usize>,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    group: Option<u32>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let entry_simd: Option<SimdEntry> =
        entry_simd.map(|addr| unsafe { std::mem::transmute::<usize, SimdEntry>(addr) });
    let domain = invocation.domain;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let strides: Vec<usize> = module
        .manifest
        .outputs
        .iter()
        .map(|port| port.ty.schema.value_words())
        .collect();
    let stride: usize = strides.iter().sum();
    let count = domain.count();
    // A single output is written straight into its Field. The views
    // made earlier stay valid because each Field's words are their own
    // allocation, which creating another Field leaves in place.
    if let [port] = &module.manifest.outputs[..]
        && port.ty.schema.is_wide()
    {
        let handle = scope.create_for_fill(port.ty.schema.clone(), domain)?;
        let outcome = scope
            .storage_mut(handle)
            .map_err(ExecutionError::from)
            .and_then(|words| match group {
                Some(size) => {
                    compute_group_into(entry, &shared, domain, &strides, size as usize, words)
                }
                None => compute_map_into(entry, entry_simd, &shared, domain, stride, words),
            })
            .and_then(|_| shared.run.outcome());
        return match outcome {
            Ok(()) => Ok(vec![handle]),
            Err(error) => {
                let _ = scope.release(handle);
                Err(error)
            }
        };
    }
    entelechy_rules::outputs_fit_words(module, domain, scope)?;
    let results = match group {
        Some(size) => {
            let mut results = vec![0u32; domain.count() * stride];
            compute_group_into(
                entry,
                &shared,
                domain,
                &strides,
                size as usize,
                &mut results,
            )?;
            results
        }
        None => compute(entry, entry_simd, &shared, domain, stride)?,
    };
    shared.run.outcome()?;
    let mut outputs = Vec::with_capacity(module.manifest.outputs.len());
    let mut offset = 0;
    for (port, words) in module.manifest.outputs.iter().zip(&strides) {
        let mut own: Vec<u32> = Vec::with_capacity(count * words);
        for element in 0..count {
            let base = element * stride + offset;
            own.extend_from_slice(&results[base..base + words]);
        }
        offset += words;
        let created = scope
            .create(port.ty.schema.clone(), domain)
            .and_then(|handle| scope.write_values(handle, &own).map(|()| handle));
        match created {
            Ok(handle) => outputs.push(handle),
            Err(error) => {
                for output in outputs {
                    let _ = scope.release(output);
                }
                return Err(error.into());
            }
        }
    }
    Ok(outputs)
}

/// A reduction: the entry over the first input's domain, then a
/// pairwise fold with `merge` in the CPU's fixed tree, so the result is
/// thread-count independent. One `Rows` element.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_reduce(
    entry: usize,
    entry_simd: Option<usize>,
    merge: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let entry_simd: Option<SimdEntry> =
        entry_simd.map(|addr| unsafe { std::mem::transmute::<usize, SimdEntry>(addr) });
    let merge: Merge = unsafe { std::mem::transmute::<usize, Merge>(merge) };
    let domain = scope.size(invocation.inputs[0])?;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let count = domain.count();
    if !shared
        .held
        .take(entelechy_rules::held_values(true, count, stride))
    {
        return Err(shared.held.over());
    }
    let mut level = compute(entry, entry_simd, &shared, domain, stride)?;
    let mut count = count;
    // Reuse one ping-pong buffer across tree levels instead of allocating per level.
    let mut next = if count > 1 {
        vec![0u32; count.div_ceil(2) * stride]
    } else {
        Vec::new()
    };
    // The tree is fixed, level by level; a level's pairs are split among
    // workers, and the reported failure is the earliest pair's.
    while count > 1 {
        let pairs = count / 2;
        let next_count = count.div_ceil(2);
        let per = pairs.div_ceil(entelechy_rules::workers(pairs)).max(1);
        let merge_run = |first: usize, outs: &mut [u32]| -> Result<(), (usize, ExecutionError)> {
            let mut ctx = shared.fresh_ctx();
            #[cfg(target_arch = "wasm32")]
            let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
            for (k, out) in outs.chunks_exact_mut(stride).enumerate() {
                let pair = first + k;
                let a = level[2 * pair * stride..].as_ptr();
                let b = level[(2 * pair + 1) * stride..].as_ptr();
                // `merge` reads `stride` words at `a` and `b` and writes
                // `stride` words at `out`.
                ctx.work = 0;
                unsafe { merge(&mut ctx, a, b, out.as_mut_ptr()) };
                if ctx.error != 0 {
                    return Err((pair, failure::failure(ctx.error, 0, 0, &shared)));
                }
                keep_left(&mut ctx, &shared).map_err(|error| (pair, error))?;
            }
            hand_left(&mut ctx, &shared, 1).map_err(|error| (first, error))
        };
        let merged = &mut next[..pairs * stride];
        let reduce_threads = pool::jit_workers(pairs, 512);
        let outcomes: Vec<Result<(), (usize, ExecutionError)>> = if per >= pairs {
            vec![merge_run(0, merged)]
        } else {
            pool::parallel_chunks_mut(merged, per * stride, reduce_threads, |run, outs| {
                merge_run(run * per, outs)
            })
        };
        if let Some((_, error)) = outcomes
            .into_iter()
            .filter_map(Result::err)
            .min_by_key(|(pair, _)| *pair)
        {
            return Err(error);
        }
        if count % 2 == 1 {
            next[pairs * stride..next_count * stride]
                .copy_from_slice(&level[(count - 1) * stride..count * stride]);
        }
        std::mem::swap(&mut level, &mut next);
        count = next_count;
    }
    shared.run.outcome()?;
    let output = scope.create(port.ty.schema.clone(), Domain::Rows(1))?;
    if let Err(error) = scope.write_values(output, &level[..stride]) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// A prefix: the entry over every element of the first input, then
/// each element folded with all before it, by the CPU's rule. The rule
/// is associative, so any grouping gives the reference's words.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prefix(
    entry: usize,
    entry_simd: Option<usize>,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let entry_simd: Option<SimdEntry> =
        entry_simd.map(|addr| unsafe { std::mem::transmute::<usize, SimdEntry>(addr) });
    let domain = scope.size(invocation.inputs[0])?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    if !shared
        .held
        .take(entelechy_rules::held_values(false, domain.count(), stride))
    {
        return Err(shared.held.over());
    }
    let mut values = compute(entry, entry_simd, &shared, domain, stride)?;
    shared.run.outcome()?;
    drop(shared);
    let scalars = port.ty.schema.scalars();
    // Single-`Int` prefix runs hardware SIMD intra-register scan (NEON / SSE4.1)
    // with exact checked overflow parity; anything else uses the shared rule.
    let folded = match (scalars, combine) {
        ([entelechy_abi::Scalar::Int], Combine::Sum | Combine::Min | Combine::Max) => {
            fold_prefix_int(&mut values, combine)
        }
        _ => fold_prefix(&mut values, stride, |running, value| {
            entelechy_rules::combine_words(combine, scalars, running, value)
        }),
    };
    folded.map_err(|(element, error)| ExecutionError::Arithmetic {
        x: element as u32,
        y: 0,
        error,
    })?;
    let schema = port.ty.schema.clone();
    if schema.is_wide() {
        return Ok(vec![scope.adopt_storage(schema, domain, values)?]);
    }
    let output = scope.create(schema, domain)?;
    if let Err(error) = scope.write_values(output, &values) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// Hardware-accelerated parallel inclusive prefix scan for single-`Int` rows
/// (`Combine::Sum`, `Combine::Min`, `Combine::Max`) with bit-identical signed
/// 32-bit overflow semantics and exact earliest-failure element reporting.
fn fold_prefix_int(values: &mut [u32], combine: Combine) -> Result<(), (usize, ArithmeticError)> {
    let count = values.len();
    if count <= 1 {
        return Ok(());
    }
    let prefix_threads = pool::jit_workers(count, 1024);
    let per = count.div_ceil(prefix_threads).max(1);
    if per >= count {
        return scan_int_chunk(values, None, 0, combine);
    }

    match combine {
        Combine::Sum => {
            // Pass 1: exact i64 chunk totals (never overflows intermediate sums).
            let totals: Vec<i64> =
                pool::parallel_chunks(values, per, prefix_threads, |_, run| total_sum_i64(run));
            let mut starts: Vec<i32> = Vec::with_capacity(totals.len());
            let mut acc: i64 = 0;
            for t in totals {
                acc = acc.saturating_add(t);
                if acc < i64::from(i32::MIN) || acc > i64::from(i32::MAX) {
                    // At least one prefix sum overflows i32: fall back to exact
                    // sequential walk to locate the exact earliest failing index.
                    return scan_int_chunk(values, None, 0, Combine::Sum);
                }
                starts.push(acc as i32);
            }
            // Pass 2: parallel exact checked inclusive scan from each chunk's carry.
            let outcomes: Vec<Result<(), (usize, ArithmeticError)>> =
                pool::parallel_chunks_mut(values, per, prefix_threads, |run, slice| {
                    let start = run.checked_sub(1).map(|before| starts[before]);
                    scan_int_chunk(slice, start, run * per, Combine::Sum)
                });
            match outcomes
                .into_iter()
                .filter_map(Result::err)
                .min_by_key(|(element, _)| *element)
            {
                Some(failure) => Err(failure),
                None => Ok(()),
            }
        }
        Combine::Min | Combine::Max => {
            let is_min = combine == Combine::Min;
            let totals: Vec<i32> = pool::parallel_chunks(values, per, prefix_threads, |_, run| {
                total_minmax_i32(run, is_min)
            });
            let mut starts: Vec<i32> = Vec::with_capacity(totals.len());
            let mut acc = totals[0];
            starts.push(acc);
            for &t in &totals[1..] {
                acc = if is_min { acc.min(t) } else { acc.max(t) };
                starts.push(acc);
            }
            let _ = pool::parallel_chunks_mut(values, per, prefix_threads, |run, slice| {
                let start = run.checked_sub(1).map(|before| starts[before]);
                let _ = scan_int_chunk(slice, start, run * per, combine);
            });
            Ok(())
        }
        Combine::Last => unreachable!("prefix only supports sum/min/max"),
    }
}

fn total_sum_i64(slice: &[u32]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { total_sum_i64_neon(slice) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return unsafe { total_sum_i64_sse41(slice) };
        }
    }
    #[allow(unreachable_code)]
    slice.iter().map(|&w| i64::from(w as i32)).sum()
}

fn total_minmax_i32(slice: &[u32], is_min: bool) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { total_minmax_i32_neon(slice, is_min) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return unsafe { total_minmax_i32_sse41(slice, is_min) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut acc = slice[0] as i32;
        if is_min {
            for &w in &slice[1..] {
                acc = acc.min(w as i32);
            }
        } else {
            for &w in &slice[1..] {
                acc = acc.max(w as i32);
            }
        }
        acc
    }
}

fn scan_int_chunk(
    slice: &mut [u32],
    start: Option<i32>,
    first: usize,
    combine: Combine,
) -> Result<(), (usize, ArithmeticError)> {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { scan_int_chunk_neon(slice, start, first, combine) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return unsafe { scan_int_chunk_sse41(slice, start, first, combine) };
        }
    }
    #[allow(unreachable_code)]
    scan_int_chunk_scalar(slice, start, first, combine)
}

fn scan_int_chunk_scalar(
    slice: &mut [u32],
    start: Option<i32>,
    first: usize,
    combine: Combine,
) -> Result<(), (usize, ArithmeticError)> {
    if slice.is_empty() {
        return Ok(());
    }
    let (mut running, skip) = match start {
        Some(s) => (s, 0usize),
        None => (slice[0] as i32, 1usize),
    };
    match combine {
        Combine::Sum => {
            for (k, slot) in slice.iter_mut().enumerate().skip(skip) {
                running = running
                    .checked_add(*slot as i32)
                    .ok_or((first + k, ArithmeticError::Overflow))?;
                *slot = running as u32;
            }
        }
        Combine::Min => {
            for slot in slice.iter_mut().skip(skip) {
                running = running.min(*slot as i32);
                *slot = running as u32;
            }
        }
        Combine::Max => {
            for slot in slice.iter_mut().skip(skip) {
                running = running.max(*slot as i32);
                *slot = running as u32;
            }
        }
        Combine::Last => unreachable!("prefix only supports sum/min/max"),
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn total_sum_i64_neon(slice: &[u32]) -> i64 {
    use std::arch::aarch64::*;
    let n = slice.len();
    let ptr = slice.as_ptr().cast::<i32>();
    let mut acc = vdupq_n_s64(0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = unsafe { vld1q_s32(ptr.add(i)) };
        acc = vpadalq_s32(acc, v);
        i += 4;
    }
    let mut sum = vgetq_lane_s64::<0>(acc) + vgetq_lane_s64::<1>(acc);
    while i < n {
        sum += i64::from(slice[i] as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn total_minmax_i32_neon(slice: &[u32], is_min: bool) -> i32 {
    use std::arch::aarch64::*;
    let n = slice.len();
    let ptr = slice.as_ptr().cast::<i32>();
    let mut i = 0usize;
    let mut acc = if is_min {
        vdupq_n_s32(i32::MAX)
    } else {
        vdupq_n_s32(i32::MIN)
    };
    while i + 4 <= n {
        let v = unsafe { vld1q_s32(ptr.add(i)) };
        acc = if is_min {
            vminq_s32(acc, v)
        } else {
            vmaxq_s32(acc, v)
        };
        i += 4;
    }
    let mut best = if is_min {
        vminvq_s32(acc)
    } else {
        vmaxvq_s32(acc)
    };
    while i < n {
        let x = slice[i] as i32;
        best = if is_min { best.min(x) } else { best.max(x) };
        i += 1;
    }
    best
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_int_chunk_neon(
    slice: &mut [u32],
    start: Option<i32>,
    first: usize,
    combine: Combine,
) -> Result<(), (usize, ArithmeticError)> {
    use std::arch::aarch64::*;
    let n = slice.len();
    if n < 4 {
        return scan_int_chunk_scalar(slice, start, first, combine);
    }
    let ptr = slice.as_mut_ptr().cast::<i32>();
    let mut i = 0usize;
    match combine {
        Combine::Sum => {
            let mut carry: i64 = i64::from(start.unwrap_or(0));
            let zero64 = vdupq_n_s64(0);
            while i + 4 <= n {
                let v = unsafe { vld1q_s32(ptr.add(i)) };
                let lo = vmovl_s32(vget_low_s32(v));
                let hi = vmovl_s32(vget_high_s32(v));
                let lo_pre = vaddq_s64(lo, vextq_s64::<1>(zero64, lo));
                let lo_scan = vaddq_s64(lo_pre, vdupq_n_s64(carry));
                let hi_pre = vaddq_s64(hi, vextq_s64::<1>(zero64, hi));
                let hi_scan = vaddq_s64(hi_pre, vdupq_laneq_s64::<1>(lo_scan));
                let raw = vcombine_s32(vmovn_s64(lo_scan), vmovn_s64(hi_scan));
                let sat = vcombine_s32(vqmovn_s64(lo_scan), vqmovn_s64(hi_scan));
                let diff = veorq_u32(vreinterpretq_u32_s32(raw), vreinterpretq_u32_s32(sat));
                if vmaxvq_u32(diff) != 0 {
                    let scalar_start = if i == 0 { start } else { Some(carry as i32) };
                    return scan_int_chunk_scalar(
                        &mut slice[i..],
                        scalar_start,
                        first + i,
                        Combine::Sum,
                    );
                }
                unsafe { vst1q_s32(ptr.add(i), raw) };
                carry = vgetq_lane_s64::<1>(hi_scan);
                i += 4;
            }
            if i < n {
                let scalar_start = if i == 0 { start } else { Some(carry as i32) };
                scan_int_chunk_scalar(&mut slice[i..], scalar_start, first + i, Combine::Sum)?;
            }
            Ok(())
        }
        Combine::Min | Combine::Max => {
            let is_min = combine == Combine::Min;
            let ident_val = if is_min { i32::MAX } else { i32::MIN };
            let ident = vdupq_n_s32(ident_val);
            let mut carry_vec = vdupq_n_s32(start.unwrap_or(ident_val));
            while i + 4 <= n {
                let mut v = unsafe { vld1q_s32(ptr.add(i)) };
                let s1 = vextq_s32::<3>(ident, v);
                v = if is_min {
                    vminq_s32(v, s1)
                } else {
                    vmaxq_s32(v, s1)
                };
                let s2 = vextq_s32::<2>(ident, v);
                v = if is_min {
                    vminq_s32(v, s2)
                } else {
                    vmaxq_s32(v, s2)
                };
                v = if is_min {
                    vminq_s32(v, carry_vec)
                } else {
                    vmaxq_s32(v, carry_vec)
                };
                unsafe { vst1q_s32(ptr.add(i), v) };
                carry_vec = vdupq_laneq_s32::<3>(v);
                i += 4;
            }
            if i < n {
                let tail_start = Some(vgetq_lane_s32::<0>(carry_vec));
                scan_int_chunk_scalar(&mut slice[i..], tail_start, first + i, combine)?;
            }
            Ok(())
        }
        Combine::Last => unreachable!("prefix only supports sum/min/max"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn total_sum_i64_sse41(slice: &[u32]) -> i64 {
    use std::arch::x86_64::*;
    let n = slice.len();
    let ptr = slice.as_ptr().cast::<__m128i>();
    let mut acc = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 4 <= n {
        let v = unsafe { _mm_loadu_si128(ptr.add(i / 4)) };
        let lo = _mm_cvtepi32_epi64(v);
        let hi = _mm_cvtepi32_epi64(_mm_srli_si128::<8>(v));
        acc = _mm_add_epi64(acc, _mm_add_epi64(lo, hi));
        i += 4;
    }
    let mut lanes = [0i64; 2];
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
    let mut sum = lanes[0] + lanes[1];
    while i < n {
        sum += i64::from(slice[i] as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn total_minmax_i32_sse41(slice: &[u32], is_min: bool) -> i32 {
    use std::arch::x86_64::*;
    let n = slice.len();
    let ptr = slice.as_ptr().cast::<__m128i>();
    let mut acc = _mm_set1_epi32(if is_min { i32::MAX } else { i32::MIN });
    let mut i = 0usize;
    while i + 4 <= n {
        let v = unsafe { _mm_loadu_si128(ptr.add(i / 4)) };
        acc = if is_min {
            _mm_min_epi32(acc, v)
        } else {
            _mm_max_epi32(acc, v)
        };
        i += 4;
    }
    let mut lanes = [0i32; 4];
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
    let mut best = lanes[0];
    for &x in &lanes[1..] {
        best = if is_min { best.min(x) } else { best.max(x) };
    }
    while i < n {
        let x = slice[i] as i32;
        best = if is_min { best.min(x) } else { best.max(x) };
        i += 1;
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn scan_int_chunk_sse41(
    slice: &mut [u32],
    start: Option<i32>,
    first: usize,
    combine: Combine,
) -> Result<(), (usize, ArithmeticError)> {
    use std::arch::x86_64::*;
    let n = slice.len();
    if n < 4 {
        return scan_int_chunk_scalar(slice, start, first, combine);
    }
    let mut i = 0usize;
    match combine {
        Combine::Sum => {
            let mut carry: i64 = i64::from(start.unwrap_or(0));
            let min32 = i64::from(i32::MIN);
            let max32 = i64::from(i32::MAX);
            while i + 4 <= n {
                let ptr = unsafe { slice.as_mut_ptr().add(i).cast::<__m128i>() };
                let v = unsafe { _mm_loadu_si128(ptr) };
                let lo = _mm_cvtepi32_epi64(v);
                let hi = _mm_cvtepi32_epi64(_mm_srli_si128::<8>(v));
                let lo_pre = _mm_add_epi64(lo, _mm_slli_si128::<8>(lo));
                let lo_scan = _mm_add_epi64(lo_pre, _mm_set1_epi64x(carry));
                let hi_pre = _mm_add_epi64(hi, _mm_slli_si128::<8>(hi));
                let mid = _mm_unpackhi_epi64(lo_scan, lo_scan);
                let hi_scan = _mm_add_epi64(hi_pre, mid);
                let mut l = [0i64; 2];
                let mut h = [0i64; 2];
                unsafe {
                    _mm_storeu_si128(l.as_mut_ptr().cast::<__m128i>(), lo_scan);
                    _mm_storeu_si128(h.as_mut_ptr().cast::<__m128i>(), hi_scan);
                }
                if l[0] < min32
                    || l[0] > max32
                    || l[1] < min32
                    || l[1] > max32
                    || h[0] < min32
                    || h[0] > max32
                    || h[1] < min32
                    || h[1] > max32
                {
                    let scalar_start = if i == 0 { start } else { Some(carry as i32) };
                    return scan_int_chunk_scalar(
                        &mut slice[i..],
                        scalar_start,
                        first + i,
                        Combine::Sum,
                    );
                }
                slice[i] = (l[0] as i32) as u32;
                slice[i + 1] = (l[1] as i32) as u32;
                slice[i + 2] = (h[0] as i32) as u32;
                slice[i + 3] = (h[1] as i32) as u32;
                carry = h[1];
                i += 4;
            }
            if i < n {
                let scalar_start = if i == 0 { start } else { Some(carry as i32) };
                scan_int_chunk_scalar(&mut slice[i..], scalar_start, first + i, Combine::Sum)?;
            }
            Ok(())
        }
        Combine::Min | Combine::Max => {
            let is_min = combine == Combine::Min;
            let ident_val = if is_min { i32::MAX } else { i32::MIN };
            let mut carry_vec = _mm_set1_epi32(start.unwrap_or(ident_val));
            while i + 4 <= n {
                let ptr = unsafe { slice.as_mut_ptr().add(i).cast::<__m128i>() };
                let mut v = unsafe { _mm_loadu_si128(ptr) };
                let s1 = _mm_insert_epi32::<0>(_mm_slli_si128::<4>(v), ident_val);
                v = if is_min {
                    _mm_min_epi32(v, s1)
                } else {
                    _mm_max_epi32(v, s1)
                };
                let s2 = _mm_insert_epi32::<1>(
                    _mm_insert_epi32::<0>(_mm_slli_si128::<8>(v), ident_val),
                    ident_val,
                );
                v = if is_min {
                    _mm_min_epi32(v, s2)
                } else {
                    _mm_max_epi32(v, s2)
                };
                v = if is_min {
                    _mm_min_epi32(v, carry_vec)
                } else {
                    _mm_max_epi32(v, carry_vec)
                };
                unsafe { _mm_storeu_si128(ptr, v) };
                carry_vec = _mm_shuffle_epi32::<0xFF>(v);
                i += 4;
            }
            if i < n {
                let tail_start = Some(_mm_cvtsi128_si32(carry_vec));
                scan_int_chunk_scalar(&mut slice[i..], tail_start, first + i, combine)?;
            }
            Ok(())
        }
        Combine::Last => unreachable!("prefix only supports sum/min/max"),
    }
}

/// Folds each element of `values` (`stride` words each) with all
/// before it, in place, failing where an in-order walk first fails.
/// In parallel: each run's total, the totals folded into each run's
/// start, then each run walked from its start. A failure in the totals
/// hands the whole to the sequential walk, which names the true one.
fn fold_prefix<E: Send>(
    values: &mut [u32],
    stride: usize,
    combine: impl Fn(&mut [u32], &[u32]) -> Result<(), E> + Sync,
) -> Result<(), (usize, E)> {
    let count = values.len() / stride.max(1);
    let walk = |values: &mut [u32], start: Option<&[u32]>, first: usize| {
        let mut running = match start {
            Some(start) => start.to_vec(),
            None => values[..stride].to_vec(),
        };
        let from = usize::from(start.is_none());
        for (k, value) in values.chunks_exact_mut(stride).enumerate().skip(from) {
            combine(&mut running, value).map_err(|error| (first + k, error))?;
            value.copy_from_slice(&running);
        }
        Ok(())
    };
    let prefix_threads = pool::jit_workers(count, 1024);
    let per = count.div_ceil(prefix_threads).max(1);
    if count <= 1 || per >= count {
        return walk(values, None, 0);
    }
    // Each run's total, from its own first element.
    let totals: Vec<Result<Vec<u32>, E>> =
        pool::parallel_chunks(values, per * stride, prefix_threads, |_, run| {
            let mut total = run[..stride].to_vec();
            for value in run.chunks_exact(stride).skip(1) {
                combine(&mut total, value)?;
            }
            Ok(total)
        });
    // Where each run after the first starts: the totals before it.
    let mut starts: Vec<Vec<u32>> = Vec::with_capacity(totals.len());
    let mut running: Option<Vec<u32>> = None;
    for total in totals {
        let Ok(total) = total else {
            return walk(values, None, 0);
        };
        running = Some(match running {
            None => total,
            Some(mut sum) => {
                if combine(&mut sum, &total).is_err() {
                    return walk(values, None, 0);
                }
                sum
            }
        });
        starts.push(running.clone().expect("set above"));
    }
    let outcomes: Vec<Result<(), (usize, E)>> =
        pool::parallel_chunks_mut(values, per * stride, prefix_threads, |run, slice| {
            let start = run.checked_sub(1).map(|before| &starts[before][..]);
            walk(slice, start, run * per)
        });
    // With the walk's starts, every run folds the walk's words up to its
    // first failure; the earliest is the walk's.
    match outcomes
        .into_iter()
        .filter_map(Result::err)
        .min_by_key(|(element, _)| *element)
    {
        Some(failure) => Err(failure),
        None => Ok(()),
    }
}

/// A scatter: the entry over the first input into address-value pairs,
/// applied to a copy of the target in element order by the CPU's rule.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scatter(
    entry: usize,
    entry_simd: Option<usize>,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    base: usize,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
    let entry_simd: Option<SimdEntry> =
        entry_simd.map(|addr| unsafe { std::mem::transmute::<usize, SimdEntry>(addr) });
    let target = entelechy_rules::check_scatter(invocation, scope, base)?;
    let sources = invocation.domain;
    let address = entelechy_rules::address_words(target);
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        sources,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let pair_words = address + stride;
    // Held against the Host's room: the returned pairs (one an element)
    // before the run, emitted pairs as they come, and the parts' copies
    // of landing pairs before sorting.
    if !shared.held.take(sources.count() * pair_words) {
        return Err(shared.held.over());
    }
    let (pairs, runs) = compute_emitting(entry, entry_simd, &shared, sources, pair_words)?;
    shared.run.outcome()?;
    let mut words = scope.values(invocation.inputs[base])?.into_owned();
    let scalars = port.ty.schema.scalars();
    // The target is cut into one part a worker. Each run sorts its pairs
    // in element order (emitted before returned, as the interpreter does)
    // into the part each lands in. Each part takes its pairs run by run,
    // so every target element sees the sequential order and has one
    // writer.
    let count = target.count();
    let pair_count = pairs.len() / pair_words.max(1)
        + runs
            .iter()
            .map(|(_, _, emitted)| emitted.len() / (pair_words + 1))
            .sum::<usize>();
    let parts = entelechy_rules::workers(pair_count).min(count.max(1));
    let span = count.div_ceil(parts).max(1);
    // A record: where the pair lands, the element it came from, the value.
    let record = stride + 2;
    if !shared.held.take(pair_count * record) {
        return Err(shared.held.over());
    }
    // A sum's whole totals, one a target integer, held too.
    let summed = combine == Combine::Sum;
    if summed
        && !shared
            .held
            .take(entelechy_rules::Sums::held_words(scalars, count))
    {
        return Err(shared.held.over());
    }
    drop(shared);
    // Each pair of a run where it lands, in element order (emitted before
    // returned, as the interpreter does): the target element, the source
    // element and the value. A pair landing outside is dropped.
    type Landed<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<(), (usize, ArithmeticError)> + 'a;
    let landed = |(first, end, emitted): &Emitted, put: &mut Landed<'_>| {
        let mut land = |pair: &[u32], index: usize| match entelechy_rules::scatter_index(
            target,
            &pair[..address],
        ) {
            Some(at) => put(at, index, &pair[address..]),
            None => Ok(()),
        };
        let mut kept = emitted.records(pair_words + 1).peekable();
        for index in *first..*end {
            while let Some(emitted) = kept.next_if(|emitted| emitted[0] as usize == index) {
                land(&emitted[1..], index)?;
            }
            land(&pairs[index * pair_words..(index + 1) * pair_words], index)?;
        }
        Ok(())
    };
    // One part takes each run's pairs where they land, the copies of
    // them kept for sorting made only where there are parts to sort for.
    if parts == 1 {
        let outcome = if summed {
            let mut sums = entelechy_rules::Sums::new(scalars, &words);
            runs.iter()
                .try_for_each(|run| {
                    landed(run, &mut |at, _, value| {
                        sums.add(&mut words, at, value);
                        Ok(())
                    })
                })
                .and_then(|()| sums.finish(&mut words))
        } else {
            runs.iter().try_for_each(|run| {
                landed(run, &mut |at, index, value| {
                    entelechy_rules::combine_words(
                        combine,
                        scalars,
                        &mut words[at * stride..(at + 1) * stride],
                        value,
                    )
                    .map_err(|error| (index, error))
                })
            })
        };
        return scattered(scope, port, target, sources, summed, words, outcome.err());
    }
    let sort = |run: &Emitted| -> Vec<Vec<u32>> {
        // Made at their size, a part's share of the run's records.
        let records = (run.1 - run.0 + run.2.len() / (pair_words + 1)) * record;
        let mut buckets: Vec<Vec<u32>> = (0..parts)
            .map(|_| Vec::with_capacity(records.div_ceil(parts)))
            .collect();
        let _ = landed(run, &mut |at, index, value| {
            let bucket = &mut buckets[at / span];
            bucket.push(at as u32);
            bucket.push(index as u32);
            bucket.extend_from_slice(value);
            Ok(())
        });
        buckets
    };
    let sorted: Vec<Vec<Vec<u32>>> = if runs.len() == 1 {
        vec![sort(&runs[0])]
    } else {
        pool::parallel_for(runs.len(), entelechy_rules::cores(), |idx| sort(&runs[idx]))
    };
    let apply = |part: usize, slice: &mut [u32]| -> Result<(), (usize, ArithmeticError)> {
        // A sum is each element's whole total; the failure is the first
        // target element whose total overflows.
        if summed {
            let mut sums = entelechy_rules::Sums::new(scalars, slice);
            for run in &sorted {
                for pair in run[part].chunks_exact(record) {
                    sums.add(slice, pair[0] as usize - part * span, &pair[2..]);
                }
            }
            return sums
                .finish(slice)
                .map_err(|(element, error)| (part * span + element, error));
        }
        for run in &sorted {
            for pair in run[part].chunks_exact(record) {
                let at = pair[0] as usize - part * span;
                entelechy_rules::combine_words(
                    combine,
                    scalars,
                    &mut slice[at * stride..(at + 1) * stride],
                    &pair[2..],
                )
                .map_err(|error| (pair[1] as usize, error))?;
            }
        }
        Ok(())
    };
    let outcomes: Vec<Result<(), (usize, ArithmeticError)>> =
        pool::parallel_chunks_mut(&mut words, span * stride, parts, |part, slice| {
            apply(part, slice)
        });
    // The failure is the one the sequential order meets first: the
    // earliest source element's, or under a sum the target's.
    let failure = outcomes
        .into_iter()
        .filter_map(Result::err)
        .min_by_key(|(index, _)| *index);
    scattered(scope, port, target, sources, summed, words, failure)
}

/// A scatter's end: its first failure in the sequential order, or the
/// target as written, kept as its own words where they are kept whole.
fn scattered(
    scope: &mut Scope<'_>,
    port: &entelechy_ir::Port,
    target: Domain,
    sources: Domain,
    summed: bool,
    words: Vec<u32>,
    failure: Option<(usize, ArithmeticError)>,
) -> Result<Vec<Handle>, ExecutionError> {
    if let Some((index, error)) = failure {
        let width = if summed {
            target.width()
        } else {
            sources.width()
        } as usize;
        return Err(ExecutionError::Arithmetic {
            x: (index % width) as u32,
            y: (index / width) as u32,
            error,
        });
    }
    let schema = port.ty.schema.clone();
    if schema.is_wide() {
        return Ok(vec![scope.adopt_storage(schema, target, words)?]);
    }
    let output = scope.create(schema, target)?;
    if let Err(error) = scope.write_values(output, &words) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// Hands a context's held partial-block work to the run once it is
/// `at_least`; fails once the run is past its total.
fn hand_left(ctx: &mut Ctx, shared: &Shared, at_least: u64) -> Result<(), ExecutionError> {
    if ctx.left < at_least.max(1) {
        return Ok(());
    }
    match shared.run.settle(std::mem::take(&mut ctx.left)) {
        true => Err(shared.run.overrun()),
        false => Ok(()),
    }
}

/// Holds the partial block of a merge, step or `init`, as the map's code
/// does for its elements, and resets the work count.
fn keep_left(ctx: &mut Ctx, shared: &Shared) -> Result<(), ExecutionError> {
    ctx.left += u64::from(ctx.work % entelechy_ir::WORK_BLOCK);
    ctx.work = 0;
    ctx.looked = 0;
    hand_left(ctx, shared, entelechy_rules::Run::LEFT_HANDED)
}

/// Runs a scan on one thread: `init` for the first carried words, then
/// the entry once per element of the first input in order, each step
/// reading the previous result. Returns the output and the memories, in
/// the manifest's order.
pub(crate) fn run_scan(
    entry: usize,
    init: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: ScanEntry = unsafe { std::mem::transmute::<usize, ScanEntry>(entry) };
    let init: Init = unsafe { std::mem::transmute::<usize, Init>(init) };
    let domain = entelechy_rules::check_scan(invocation, scope)?;
    let shared = shared(
        module,
        mipmapped_inputs,
        invocation,
        scope,
        domain,
        #[cfg(target_arch = "wasm32")]
        scratch_bytes,
    )?;
    let port = &module.manifest.outputs[0];
    let stride = port.ty.schema.value_words();
    let count = domain.count();
    let mut ctx = shared.fresh_ctx();
    #[cfg(target_arch = "wasm32")]
    let _scratch = bind_wasm_scratch(&mut ctx, shared.scratch_bytes);
    let mut carried = vec![0u32; stride];
    let failure = |ctx: &Ctx, index: u32| -> Result<(), ExecutionError> {
        if ctx.error == 0 {
            return Ok(());
        }
        Err(failure::failure(ctx.error, index, 0, &shared))
    };
    // `init` writes exactly `stride` words; each step reads `stride` words
    // of the carried value and writes `stride` words of the next.
    ctx.work = 0;
    unsafe { init(&mut ctx, carried.as_mut_ptr()) };
    failure(&ctx, 0)?;
    keep_left(&mut ctx, &shared)?;
    let mut words = vec![0u32; count * stride];
    for index in 0..count {
        let out = &mut words[index * stride..(index + 1) * stride];
        ctx.work = 0;
        unsafe { entry(&mut ctx, index as u32, carried.as_ptr(), out.as_mut_ptr()) };
        failure(&ctx, index as u32)?;
        keep_left(&mut ctx, &shared)?;
        carried.copy_from_slice(out);
    }
    hand_left(&mut ctx, &shared, 1)?;
    shared.run.outcome()?;
    let output = scope.create(port.ty.schema.clone(), domain)?;
    if let Err(error) = scope.write_values(output, &words) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    let mut outputs = vec![output];
    // Each memory as the steps left it, given to the Host as made from the
    // bound Field but on the pages they changed, where those are known.
    let Shared { memories, .. } = shared;
    for (input, words, mut changed) in memories {
        if changed.known && !changed.page_bits.is_empty() {
            for (word_idx, &bits) in changed.page_bits.iter().enumerate() {
                let mut b = bits;
                while b != 0 {
                    let tz = b.trailing_zeros() as usize;
                    let page = word_idx * 64 + tz;
                    changed.pages.mark(page * entelechy_abi::PAGE_WORDS);
                    b &= b - 1;
                }
            }
        }
        let port = &module.manifest.inputs[input];
        let base = invocation.inputs[input];
        let schema = port.ty.schema.clone();
        let created = scope.size(base).and_then(|extent| {
            if changed.known {
                scope.adopt_derived(schema, extent, words, base, changed.pages)
            } else {
                scope.adopt_storage(schema, extent, words)
            }
        });
        match created {
            Ok(handle) => outputs.push(handle),
            Err(error) => {
                for output in outputs {
                    let _ = scope.release(output);
                }
                return Err(error.into());
            }
        }
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_prefix_int(
        input: &[i32],
        combine: Combine,
    ) -> Result<Vec<i32>, (usize, ArithmeticError)> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(input.len());
        let mut acc = input[0];
        out.push(acc);
        for (i, &x) in input.iter().enumerate().skip(1) {
            acc = match combine {
                Combine::Sum => acc.checked_add(x).ok_or((i, ArithmeticError::Overflow))?,
                Combine::Min => acc.min(x),
                Combine::Max => acc.max(x),
                Combine::Last => unreachable!(),
            };
            out.push(acc);
        }
        Ok(out)
    }

    #[test]
    fn fold_prefix_int_matches_scalar_reference_across_sizes_and_overflow_edges() {
        // Test every SIMD/tail/multi-thread boundary size.
        for n in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 4097,
        ] {
            let input: Vec<i32> = (0..n)
                .map(|i| {
                    let v = ((i as i32).wrapping_mul(37).wrapping_add(13)) % 200 - 100;
                    if i == 0 && n > 10 { i32::MIN / 4 } else { v }
                })
                .collect();
            for combine in [Combine::Sum, Combine::Min, Combine::Max] {
                let mut words: Vec<u32> = input.iter().map(|&v| v as u32).collect();
                let got = fold_prefix_int(&mut words, combine);
                let want = ref_prefix_int(&input, combine);
                assert_eq!(got.is_ok(), want.is_ok(), "n={n} combine={combine:?}");
                if let Ok(expected) = want {
                    let got_i32: Vec<i32> = words.into_iter().map(|w| w as i32).collect();
                    assert_eq!(got_i32, expected, "n={n} combine={combine:?}");
                }
            }
        }

        // Exact earliest-index overflow cases, including chunk-0 internal overflow whose
        // chunk total returns into i32 range, per-lane overflows, tail overflow, underflow,
        // and multi-chunk simultaneous overflow.
        let mut hidden_chunk0 = vec![0i32; 4097];
        hidden_chunk0[5] = i32::MAX;
        hidden_chunk0[6] = 1;
        hidden_chunk0[7] = -100;
        hidden_chunk0[3000] = i32::MAX;
        hidden_chunk0[3001] = 10;

        let mut multi_chunk_both = vec![0i32; 4097];
        multi_chunk_both[1500] = i32::MAX;
        multi_chunk_both[1501] = 1;
        multi_chunk_both[1502] = -50;
        multi_chunk_both[3500] = i32::MAX;
        multi_chunk_both[3501] = 1;

        let mut underflow_tail = vec![0i32; 9];
        underflow_tail[7] = i32::MIN;
        underflow_tail[8] = -1;

        let mut carry_overflow = vec![0i32; 4097];
        carry_overflow[0] = 1_500_000_000;
        carry_overflow[2048] = 1_500_000_000;

        let overflow_cases: Vec<Vec<i32>> = vec![
            vec![i32::MAX, 1, 0, 0],
            vec![0, i32::MAX, 1, 0],
            vec![0, 0, i32::MAX, 1],
            vec![0, 0, 0, i32::MAX, 1],
            hidden_chunk0,
            multi_chunk_both,
            underflow_tail,
            carry_overflow,
        ];

        for (idx, input) in overflow_cases.iter().enumerate() {
            let mut words: Vec<u32> = input.iter().map(|&v| v as u32).collect();
            let got = fold_prefix_int(&mut words, Combine::Sum);
            let want = ref_prefix_int(input, Combine::Sum);
            assert_eq!(got, want.map(|_| ()), "overflow case {idx}");
        }
    }
}
