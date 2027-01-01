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
    shared: &Shared,
    domain: Domain,
    stride: usize,
) -> Result<(Vec<u32>, Vec<Emitted>), ExecutionError> {
    let mut results = vec![0u32; domain.count() * stride];
    let emitted = compute_into(entry, None, shared, domain, stride, &mut results)?;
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
pub(crate) fn run_reduce(
    entry: usize,
    merge: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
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
    let mut level = compute(entry, None, &shared, domain, stride)?;
    let mut count = count;
    // The tree is fixed, level by level; a level's pairs are split among
    // workers, and the reported failure is the earliest pair's.
    while count > 1 {
        let pairs = count / 2;
        let mut next = vec![0u32; count.div_ceil(2) * stride];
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
            next[pairs * stride..].copy_from_slice(&level[(count - 1) * stride..count * stride]);
        }
        level = next;
        count = count.div_ceil(2);
    }
    shared.run.outcome()?;
    let output = scope.create(port.ty.schema.clone(), Domain::Rows(1))?;
    if let Err(error) = scope.write_values(output, &level) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
}

/// A prefix: the entry over every element of the first input, then
/// each element folded with all before it, by the CPU's rule. The rule
/// is associative, so any grouping gives the reference's words.
pub(crate) fn run_prefix(
    entry: usize,
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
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
    let mut values = compute(entry, None, &shared, domain, stride)?;
    shared.run.outcome()?;
    drop(shared);
    let scalars = port.ty.schema.scalars();
    // One `Int` an element folds on the words directly, anything else by
    // the CPU's rule; both are the same arithmetic, overflow included.
    let int = |f: fn(i32, i32) -> Option<i32>| {
        move |running: &mut [u32], value: &[u32]| -> Result<(), ArithmeticError> {
            let folded = f(running[0] as i32, value[0] as i32).ok_or(ArithmeticError::Overflow)?;
            running[0] = folded as u32;
            Ok(())
        }
    };
    let folded = match (scalars, combine) {
        ([entelechy_abi::Scalar::Int], Combine::Sum) => {
            fold_prefix(&mut values, stride, int(i32::checked_add))
        }
        ([entelechy_abi::Scalar::Int], Combine::Min) => {
            fold_prefix(&mut values, stride, int(|a, b| Some(a.min(b))))
        }
        ([entelechy_abi::Scalar::Int], Combine::Max) => {
            fold_prefix(&mut values, stride, int(|a, b| Some(a.max(b))))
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
    let output = scope.create(port.ty.schema.clone(), domain)?;
    if let Err(error) = scope.write_values(output, &values) {
        let _ = scope.release(output);
        return Err(error.into());
    }
    Ok(vec![output])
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
    #[cfg(target_arch = "wasm32")] scratch_bytes: usize,
    module: &Validated,
    mipmapped_inputs: &[bool],
    invocation: &Invocation,
    scope: &mut Scope<'_>,
    base: usize,
    combine: Combine,
) -> Result<Vec<Handle>, ExecutionError> {
    let entry: Entry = unsafe { std::mem::transmute::<usize, Entry>(entry) };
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
    let (pairs, runs) = compute_emitting(entry, &shared, sources, pair_words)?;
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
